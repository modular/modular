# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from std.collections import OptionalReg
from std.collections.string.string_span import _get_kgen_string
from std.pathlib import Path
from std.sys import llvm_intrinsic, size_of
from std.sys._assembly import inlined_assembly
from std.sys.info import CompilationTarget

from max.gpu.globals import WARP_SIZE
from max.gpu.host.compile import _compile_code
from max.gpu.primitives.grid_controls import _GridDependencyPluginHookFnType
from max.gpu.memory.memory import (
    _AsyncCopyGroupPluginHookFnType,
    _AsyncCopyWaitGroupPluginHookFnType,
)
from max.gpu.sync.sync import (
    _BarrierPluginHookFnType,
    _SyncwarpPluginHookFnType,
)

from .._dumper import _dump_llvm, _no_dump_code, _write_dump
from .._shuffle import shuffle_words
from .._trait import MaxPlugin, MaxPluginHooks
from ._toolkit import _ptxas_compile, _to_sass
from max._driver.max_license.hal.extensions.cuda import CUDAHALExtensions
from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
    _to_gpu_execution_config,
)
from max._driver.max_license.hal.kernel_args import (
    HalKernelArgs,
    UntypedKernelArgsSpan,
)
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import HALError
from max.gpu.host import (
    ExecutionConfig,
    GridBlockExecutionConfig,
    LaunchAttribute,
)


@inline(.always)
def _barrier():
    _ = __mlir_op.`nvvm.barrier`[
        _properties=__mlir_attr.`{operandSegmentSizes = array<i32: 0, 0>}`,
    ]()


@inline(.always)
def _syncwarp(mask: Int):
    __mlir_op.`nvvm.bar.warp.sync`(
        __mlir_op.`index.casts`[_type=__mlir_type.i32](mask.__mlir_index__())
    )


@inline(.always)
def _async_copy_commit_group():
    llvm_intrinsic["llvm.nvvm.cp.async.commit.group", NoneType]()


@inline(.always)
def _async_copy_wait_group(n: Int32):
    llvm_intrinsic["llvm.nvvm.cp.async.wait.group", NoneType](n)


@inline(.always)
def _async_copy_wait_all():
    llvm_intrinsic["llvm.nvvm.cp.async.wait.all", NoneType]()


@inline(.always)
def _launch_dependent_grids():
    comptime kind_attr = __mlir_attr.`#nvvm.grid_dep_action<launch_dependents>`
    __mlir_op.`nvvm.griddepcontrol`[kind=kind_attr, _type=None]()


@inline(.never)
def _wait_on_dependent_grids():
    """Issues `griddepcontrol.wait` from a function `ptxas` does not inline.

    `ptxas` treats `ld.global.nc` data as invariant, so it schedules those
    loads (`LDG.E.CONSTANT`) above an inlined `griddepcontrol.wait`
    (`ACQBULK`), where they read what the predecessor grid has not written yet.
    A CTA barrier or a fence after the wait does not reliably stop that.
    `ptxas` does not move them above a call, so the loads on a path through
    this call stay below the wait. That is observed `ptxas` behaviour, not a
    documented guarantee; `test_pdl_wait_sass.mojo` checks it in the SASS.
    """
    comptime kind_attr = __mlir_attr.`#nvvm.grid_dep_action<wait>`
    __mlir_op.`nvvm.griddepcontrol`[kind=kind_attr, _type=None]()


# TODO (#24457): support shuffles with width != 32
comptime _WIDTH_MASK = WARP_SIZE - 1

# shfl.sync.up.b32 prepares this mask differently from other shuffle intrinsics
comptime _WIDTH_MASK_SHUFFLE_UP = 0


@inline(.always)
def _shuffle_word[
    mnemonic: StaticString, width_mask: Int32
](mask: UInt, word: UInt32, offset: UInt32) -> UInt32:
    return llvm_intrinsic["llvm.nvvm.shfl.sync." + mnemonic + ".i32", UInt32](
        Int32(mask), word, offset, width_mask
    )


struct CudaMaxPlugin(MaxPlugin):
    """Provides default MAX behavior for CUDA targets."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["cuda"]()
    comptime HookFor[target: CompilationTarget] = CudaMaxPluginHooks[target]


def _strip_inline_asm_markers(ptx: StringSpan) -> String:
    """Returns `ptx` without the comment lines the NVPTX backend puts around
    each inline assembly block."""
    return (
        String(ptx)
        .replace("\t// begin inline asm\n", "")
        .replace("\t// end inline asm\n", "")
    )


struct CudaMaxPluginHooks[hooks_target: CompilationTarget](MaxPluginHooks):
    comptime warp_size = 32

    comptime ExecutionConfigType = GPUExecutionConfiguration[
        has_cluster_dim=_supports_cluster_launch[Self.hooks_target](),
        has_launch_attributes=True,
        has_constant_memory=True,
    ]
    comptime extensions = CUDAHALExtensions

    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = _barrier
    comptime syncwarp_fn: OptionalReg[_SyncwarpPluginHookFnType] = _syncwarp
    comptime launch_dependent_grids_fn: OptionalReg[
        _GridDependencyPluginHookFnType
    ] = (
        _launch_dependent_grids if _supports_pdl[Self.hooks_target]() else None
    )
    comptime wait_on_dependent_grids_fn: OptionalReg[
        _GridDependencyPluginHookFnType
    ] = (
        _wait_on_dependent_grids if _supports_pdl[Self.hooks_target]() else None
    )
    comptime async_copy_commit_group_fn: OptionalReg[
        _AsyncCopyGroupPluginHookFnType
    ] = _async_copy_commit_group
    comptime async_copy_wait_group_fn: OptionalReg[
        _AsyncCopyWaitGroupPluginHookFnType
    ] = _async_copy_wait_group
    comptime async_copy_wait_all_fn: OptionalReg[
        _AsyncCopyGroupPluginHookFnType
    ] = _async_copy_wait_all

    comptime dump_form_names: StaticString = (
        "asm,vendor_ir,llvm,cuda.ptxas_info"
    )

    @staticmethod
    def dump_form[
        func_type: TrivialRegisterPassable,
        //,
        func: func_type,
        *,
        form: StaticString,
        target: CompilationTarget,
        compile_options: StaticString,
        link_options: StaticString,
    ](stem: Optional[Path]) raises:
        """Writes the SASS to `<stem>.sass` for `asm`, the PTX to
        `<stem>.ptx` for `vendor_ir`, the optimized LLVM IR to `<stem>.ll`
        for `llvm`, or the `ptxas -v` report to `<stem>.ptxas` for
        `cuda.ptxas_info`.

        The SASS and the `ptxas -v` report need the CUDA toolkit.

        Parameters:
            func_type: The type of `func` (inferred).
            func: The function to dump, as a launch compiles it.
            form: The form to dump.
            target: The NVIDIA target `func` is compiled for.
            compile_options: The compile options `func` is compiled with.
            link_options: The link options `func` is compiled with.

        Args:
            stem: The path to write the form to, with its file extension
                appended; with none, the form prints.

        Raises:
            If the dump can't be written, or a CUDA toolkit tool fails.
        """
        comptime if form == "llvm":
            _dump_llvm[
                func,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ](stem)
        else:
            var ptx = _strip_inline_asm_markers(
                _compile_code[
                    func,
                    target=target,
                    compile_options=compile_options,
                    link_options=link_options,
                ]().asm
            )
            comptime if form == "vendor_ir":
                _write_dump(ptx, stem, ".ptx")
            elif form == "cuda.ptxas_info":
                _write_dump(
                    _ptxas_compile[target](ptx, options="-v"), stem, ".ptxas"
                )
            else:
                comptime assert form == "asm", _no_dump_code(form)
                var sass: String
                try:
                    sass = _to_sass[target](ptx)
                except e:
                    raise Error(
                        (
                            "the SASS dump needs the CUDA toolkit (`asm` in"
                            " DUMP_ACCEL_FORMS dumps SASS on NVIDIA GPUs; use"
                            " `vendor_ir` for PTX): "
                        ),
                        e,
                    )
                _write_dump(sass, stem, ".sass")

    @inline(.always)
    @staticmethod
    def _normalize_config[
        ExecutionConfigType: ExecutionConfig,
        o: ImmOrigin,
        //,
    ](
        config: ExecutionConfigType,
        attributes: Span[LaunchAttribute, o],
    ) raises HALError -> Self.ExecutionConfigType:
        """Converts a grid/block config to this target's config type."""
        comptime assert conforms_to(
            ExecutionConfigType, GridBlockExecutionConfig
        ), "this target only launches grid/block configs"
        return _to_gpu_execution_config[
            has_cluster_dim=_supports_cluster_launch[Self.hooks_target](),
            has_launch_attributes=True,
            has_constant_memory=True,
        ](config, attributes=Optional(attributes))

    @staticmethod
    def enqueue[
        target: CompilationTarget,
        Args: HalKernelArgs,
        //,
    ](
        queue: Queue[target],
        func: FunctionHandle,
        args: Args,
        execution_config: Self.ExecutionConfigType,
    ) raises HALError:
        """Launches `func` as a grid/block kernel."""
        var slots = args.slots()
        queue.execute_grid_block(
            func,
            execution_config,
            args=UntypedKernelArgsSpan(
                slots.addrs.unsafe_ptr(),
                slots.sizes.unsafe_ptr(),
                UInt32(args.num_slots()),
            ),
        )

    @staticmethod
    def shuffle_idx_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return shuffle_words[_shuffle_word["idx", Int32(_WIDTH_MASK)]](
            mask, val, offset
        )

    @inline(.always)
    @staticmethod
    def shuffle_up_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return shuffle_words[_shuffle_word["up", _WIDTH_MASK_SHUFFLE_UP]](
            mask, val, offset
        )

    @inline(.always)
    @staticmethod
    def shuffle_down_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return shuffle_words[_shuffle_word["down", Int32(_WIDTH_MASK)]](
            mask, val, offset
        )

    @inline(.always)
    @staticmethod
    def shuffle_xor_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return shuffle_words[_shuffle_word["bfly", Int32(_WIDTH_MASK)]](
            mask, val, offset
        )

    @inline(.always)
    @staticmethod
    def vote_fn[ret_type: DType](val: Bool) -> Scalar[ret_type]:
        comptime assert ret_type == .uint32, "Unsupported return type"
        return rebind[Scalar[ret_type]](
            llvm_intrinsic[
                "llvm.nvvm.vote.ballot.sync",
                UInt32,
                UInt32,
                Bool,
                has_side_effect=False,
            ](0xFFFFFFFF, val).cast[.uint32]()
        )

    @inline(.always)
    @staticmethod
    def match_any_fn[
        dtype: DType, //, mask_type: DType
    ](bits: Scalar[dtype]) -> Scalar[mask_type]:
        comptime assert (
            mask_type == .uint32
        ), "NVIDIA match_any returns a 32-bit mask (mask_type == DType.uint32)"
        comptime if size_of[dtype]() == 4:
            return rebind[Scalar[mask_type]](
                inlined_assembly[
                    "match.any.sync.b32 $0, $1, $2;",
                    UInt32,
                    constraints="=r,r,r",
                    has_side_effect=False,
                ](bits, UInt32(0xFFFFFFFF))
            )
        else:
            return rebind[Scalar[mask_type]](
                inlined_assembly[
                    "match.any.sync.b64 $0, $1, $2;",
                    UInt32,
                    constraints="=r,l,r",
                    has_side_effect=False,
                ](bits, UInt32(0xFFFFFFFF))
            )

    @inline(.always)
    @staticmethod
    def match_all_fn[
        dtype: DType, //, mask_type: DType
    ](bits: Scalar[dtype]) -> Scalar[mask_type]:
        comptime assert (
            mask_type == .uint32
        ), "NVIDIA match_all returns a 32-bit mask (mask_type == DType.uint32)"
        # `match.all.sync` writes the membermask (all agree) or 0 into `$0` and
        # the agreement into a predicate `p` we do not need (the mask already
        # encodes it as non-zero / zero).
        comptime if size_of[dtype]() == 4:
            return rebind[Scalar[mask_type]](
                inlined_assembly[
                    "{ .reg .pred p; match.all.sync.b32 $0|p, $1, $2; }",
                    UInt32,
                    constraints="=r,r,r",
                    has_side_effect=False,
                ](bits, UInt32(0xFFFFFFFF))
            )
        else:
            return rebind[Scalar[mask_type]](
                inlined_assembly[
                    "{ .reg .pred p; match.all.sync.b64 $0|p, $1, $2; }",
                    UInt32,
                    constraints="=r,l,r",
                    has_side_effect=False,
                ](bits, UInt32(0xFFFFFFFF))
            )


# ===-----------------------------------------------------------------------===#
# Helpers
# ===-----------------------------------------------------------------------===#


def _supports_cluster_launch[target: CompilationTarget]() -> Bool:
    """Returns whether a target can launch thread block clusters.

    True on sm_90, sm_100, sm_101, sm_103, sm_107 and sm_110, with or without
    the `a` suffix.

    sm_120 and sm_121 can launch clusters but have no multicast, which cluster
    kernels rely on, so they are left out.

    Parameters:
        target: The compilation target to check.

    Returns:
        True if `target` supports cluster launch.
    """
    return (
        target._is_sm_9x()
        or target._has_blackwell_tcgen05()
        or target._is_sm_110x()
    )


def _oversized_shared_memory_per_block[target: CompilationTarget]() -> Int:
    """Returns the largest dynamic shared memory per block in the oversized
    shared memory mode.

    Only sm_107 (Rubin) has the mode; a launch that sets it elsewhere fails.

    Parameters:
        target: The compilation target to check.

    Returns:
        The limit in bytes, or 0 if `target` has no oversized mode.
    """
    return 327 * 1024 if target._is_sm_107x() else 0


def _supports_pdl[target: CompilationTarget]() -> Bool:
    """Returns whether a target supports programmatic dependent launch (PDL).

    True on sm_90 and newer.

    Parameters:
        target: The compilation target to check.

    Returns:
        True if `target` supports PDL.
    """
    return target._is_sm_9x_or_newer()
