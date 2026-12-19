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

from std.atomic import Ordering, fence
from std.collections import OptionalReg
from std.collections.string.string_span import _get_kgen_string
from std.pathlib import Path
from std.sys import bit_width_of, llvm_intrinsic
from std.sys.defines import get_defined_bool
from std.sys.info import CompilationTarget

from max.gpu.host.compile import _compile_code
from max.gpu.intrinsics import readfirstlane
from max.gpu.sync.sync import (
    _BarrierPluginHookFnType,
    _SyncwarpPluginHookFnType,
)

from .._dumper import _dump_llvm, _no_dump_code, _write_dump
from .._shuffle import shuffle_words
from .._trait import MaxPlugin, MaxPluginHooks
from max._driver.max_license.hal.extensions.hip import HIPHALExtensions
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

comptime _USE_EXPERIMENTAL_AMD_BLOCK_SYNC_LDS_WITHOUT_SYNC_VMEM = get_defined_bool[
    "USE_EXPERIMENTAL_AMD_BLOCK_SYNC_LDS_WITHOUT_SYNC_VMEM", False
]()


@inline(.always)
def _barrier():
    comptime if _USE_EXPERIMENTAL_AMD_BLOCK_SYNC_LDS_WITHOUT_SYNC_VMEM:
        llvm_intrinsic["llvm.amdgcn.s.waitcnt", NoneType](Int32(0xC07F))
        llvm_intrinsic["llvm.amdgcn.s.barrier", NoneType]()
    else:
        fence[Ordering.release, scope="workgroup"]()
        llvm_intrinsic["llvm.amdgcn.s.barrier", NoneType]()
        fence[Ordering.acquire, scope="workgroup"]()


@inline(.always)
def _syncwarp(mask: Int):
    llvm_intrinsic["llvm.amdgcn.wave.barrier", NoneType]()


@inline(.always)
def _shuffle_word(mask: UInt, word: UInt32, offset: UInt32) -> UInt32:
    # FIXME: Set the EXECute mask register to the mask
    return llvm_intrinsic["llvm.amdgcn.ds.bpermute", UInt32](offset * 4, word)


struct HipMaxPlugin(MaxPlugin):
    """Provides default MAX behavior for HIP targets."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["hip"]()
    comptime HookFor = HipMaxPluginHooks[_]


def _strip_inline_asm_markers(asm: StringSpan) -> String:
    """Returns `asm` without the comment lines the AMDGPU backend puts around
    each inline assembly block."""
    return (
        String(asm).replace("\t;;#ASMSTART\n", "").replace("\t;;#ASMEND\n", "")
    )


struct HipMaxPluginHooks[hooks_target: CompilationTarget](MaxPluginHooks):
    # gfx9 (GCN and CDNA 2 through 4) runs wave64; gfx10 and later, RDNA and
    # CDNA 5, run wave32.
    comptime warp_size = 64 if Self.hooks_target._arch().startswith(
        "gfx9"
    ) else 32

    comptime ExecutionConfigType = GPUExecutionConfiguration[
        has_constant_memory=True, has_asm=True
    ]
    comptime extensions = HIPHALExtensions
    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = _barrier
    comptime syncwarp_fn: OptionalReg[_SyncwarpPluginHookFnType] = _syncwarp

    comptime dump_form_names: StaticString = "asm,llvm"
    """AMD GPUs have no vendor IR, so `vendor_ir` is skipped."""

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
        """Writes the AMDGCN assembly to `<stem>.s` for `asm`, or the
        optimized LLVM IR to `<stem>.ll` for `llvm`.

        Parameters:
            func_type: The type of `func` (inferred).
            func: The function to dump, as a launch compiles it.
            form: The form to dump.
            target: The AMD target `func` is compiled for.
            compile_options: The compile options `func` is compiled with.
            link_options: The link options `func` is compiled with.

        Args:
            stem: The path to write the form to, with its file extension
                appended; with none, the form prints.

        Raises:
            If the dump can't be written.
        """
        comptime if form == "asm":
            var asm = _compile_code[
                func,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ]().asm
            _write_dump(_strip_inline_asm_markers(asm), stem, ".s")
        else:
            comptime assert form == "llvm", _no_dump_code(form)
            _dump_llvm[
                func,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ](stem)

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
        return _to_gpu_execution_config[has_constant_memory=True, has_asm=True](
            config, attributes=Optional(attributes)
        )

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
        return shuffle_words[_shuffle_word](mask, val, offset)

    @inline(.always)
    @staticmethod
    def vote_fn[ret_type: DType](val: Bool) -> Scalar[ret_type]:
        comptime instruction = String(
            "llvm.amdgcn.ballot.i", bit_width_of[ret_type]()
        )
        return llvm_intrinsic[
            instruction,
            Scalar[ret_type],
            has_side_effect=False,
        ](val)

    @inline(.always)
    @staticmethod
    def match_any_fn[
        dtype: DType, //, mask_type: DType
    ](bits: Scalar[dtype]) -> Scalar[mask_type]:
        # CDNA has no match op, so fold with ROCm's `__match_any` idiom
        # (amd_warp_sync_functions.h): loop while any lane is still unmatched;
        # each round the lowest unmatched lane broadcasts its bits via
        # `readfirstlane` and a ballot over the unmatched lanes picks out the
        # ones that match -- their group -- which then drop out.  (ROCm reads
        # the group off `__activemask()` under branch divergence; a converged
        # ballot of the match predicate is the same set and survives the Mojo ->
        # LLVM lowering.)  O(distinct values), far below `WARP_SIZE` for the few
        # distinct keys a warp usually holds.
        var done = False
        var result = Scalar[mask_type](0)
        while Self.vote_fn[mask_type](not done) != Scalar[mask_type](0):
            if not done:
                var matches = readfirstlane(bits) == bits
                var group = Self.vote_fn[mask_type](matches)
                if matches:
                    result = group
                    done = True
        return result

    @inline(.always)
    @staticmethod
    def match_all_fn[
        dtype: DType, //, mask_type: DType
    ](bits: Scalar[dtype]) -> Scalar[mask_type]:
        # All lanes agree iff the lanes matching the lowest lane's bits
        # (`readfirstlane`) are exactly the active lanes.
        var chosen = readfirstlane(bits)
        var matched = Self.vote_fn[mask_type](bits == chosen)
        var active = Self.vote_fn[mask_type](True)
        return matched if matched == active else Scalar[mask_type](0)
