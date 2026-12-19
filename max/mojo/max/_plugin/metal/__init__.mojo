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
from std.memory import bitcast
from std.pathlib import Path
from std.sys import bit_width_of, llvm_intrinsic
from std.sys.info import CompilationTarget

from max.gpu.host.compile import _compile_code
from max.gpu.sync.sync import (
    _BarrierPluginHookFnType,
    _SyncwarpPluginHookFnType,
)

from .._dumper import _dump_llvm, _no_dump_code, _write_dump
from .._trait import MaxPlugin, MaxPluginHooks
from max._driver.max_license.hal.extensions.metal import MetalHALExtensions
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
    # threadgroup_barrier(mem_flags::mem_threadgroup)
    llvm_intrinsic["llvm.air.wg.barrier", NoneType](Int32(2), Int32(1))


@inline(.always)
def _syncwarp(mask: Int):
    # simdgroup_barrier(mem_flags::mem_none)
    llvm_intrinsic["llvm.air.simdgroup.barrier", NoneType](Int32(0), Int32(4))


@inline(.always)
def _shuffle_apple_helper[
    op: StringSpan, dtype: DType, simd_width: SIMDLength
](
    mask: UInt,  # Ignored, for API parity
    val: SIMD[dtype, simd_width],
    offset: UInt32,
) -> SIMD[dtype, simd_width]:
    """
    Mapping from Metal stdlib to AIR (LLVM) intrinsics:
      Metal                         → AIR intrinsic stem
      ----------------------------------------------------------
      simd_shuffle                  → llvm.air.simd_shuffle
      simd_shuffle_down             → llvm.air.simd_shuffle_down
      simd_shuffle_up               → llvm.air.simd_shuffle_up
      simd_shuffle_xor              → llvm.air.simd_shuffle_xor
    """

    comptime assert (
        dtype.is_half_float() or simd_width == 1
    ), "Unsupported simd_width"

    var arg = UInt16(offset)  # AIR intrinsics use 16-bit offsets

    comptime if dtype.is_integral() and bit_width_of[dtype]() == 64:
        var bits = bitcast[.uint32, simd_width * 2](val)
        var half1, half2 = bits.deinterleave()

        var half1_n = rebind[SIMD[.uint32, simd_width]](half1)
        var half2_n = rebind[SIMD[.uint32, simd_width]](half2)
        var s1 = _shuffle_apple_helper[op, DType.uint32, simd_width](
            mask, half1_n, offset
        )
        var s2 = _shuffle_apple_helper[op, DType.uint32, simd_width](
            mask, half2_n, offset
        )

        var merged = s1.interleave(s2)
        return bitcast[dtype, simd_width](merged)
    elif dtype == .bool:
        var val1 = rebind[Int32](val.cast[.int32]())
        var tmp = _shuffle_apple_helper[op, DType.int32, 1](mask, val1, offset)
        return tmp.cast[dtype]()
    elif (
        dtype == .bfloat16
    ):  # bfloat16 is declared in MSL but actually causes a backend error.
        comptime if simd_width == 1:
            var pair = SIMD[dtype, 2](val._refine[new_size=1]())
            var pair_i32 = bitcast[.int32, 1](pair)
            var y_i32 = _shuffle_apple_helper[op, DType.int32, 1](
                mask, pair_i32, offset
            )
            return bitcast[dtype, 2](y_i32)[0]
        else:
            var packed = bitcast[.int32, simd_width // 2](val)
            var packed_shuf = _shuffle_apple_helper[
                op, DType.int32, simd_width // 2
            ](mask, packed, offset)
            return bitcast[dtype, simd_width](packed_shuf)
    else:
        comptime name = "llvm.air.simd_shuffle" + (
            "" if op == "indexed" else "_" + op
        )
        return llvm_intrinsic[name, SIMD[dtype, simd_width]](val, arg)


struct MetalMaxPlugin(MaxPlugin):
    """Provides default MAX behavior for Metal targets."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["metal"]()
    comptime HookFor[target: CompilationTarget] = MetalMaxPluginHooks


struct MetalMaxPluginHooks(MaxPluginHooks):
    comptime warp_size = 32

    comptime ExecutionConfigType = GPUExecutionConfiguration[
        has_constant_memory=True, has_vendor_ir=True
    ]
    comptime extensions = MetalHALExtensions
    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = _barrier
    comptime syncwarp_fn: OptionalReg[_SyncwarpPluginHookFnType] = _syncwarp

    comptime dump_form_names: StaticString = "vendor_ir,llvm"
    """Apple GPUs have no assembly form, so `asm` is skipped."""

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
        """Writes the AIR, Apple's IR for Metal, to `<stem>.air` for
        `vendor_ir`, or the optimized LLVM IR to `<stem>.ll` for `llvm`.

        Parameters:
            func_type: The type of `func` (inferred).
            func: The function to dump, as a launch compiles it.
            form: The form to dump.
            target: The Apple target `func` is compiled for.
            compile_options: The compile options `func` is compiled with.
            link_options: The link options `func` is compiled with.

        Args:
            stem: The path to write the form to, with its file extension
                appended; with none, the form prints.

        Raises:
            If the dump can't be written.
        """
        # The compiler's assembly emission on Apple GPUs is the AIR.
        comptime if form == "vendor_ir":
            var air = _compile_code[
                func,
                target=target,
                compile_options=compile_options,
                link_options=link_options,
            ]().asm
            _write_dump(air, stem, ".air")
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
        return _to_gpu_execution_config[
            has_constant_memory=True, has_vendor_ir=True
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
        return _shuffle_apple_helper["indexed", dtype, simd_width](
            mask, val, offset
        )

    @inline(.always)
    @staticmethod
    def shuffle_up_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return _shuffle_apple_helper["up", dtype, simd_width](mask, val, offset)

    @inline(.always)
    @staticmethod
    def shuffle_down_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return _shuffle_apple_helper["down", dtype, simd_width](
            mask, val, offset
        )

    @inline(.always)
    @staticmethod
    def shuffle_xor_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return _shuffle_apple_helper["xor", dtype, simd_width](
            mask, val, offset
        )

    @inline(.always)
    @staticmethod
    def vote_fn[ret_type: DType](val: Bool) -> Scalar[ret_type]:
        # AIR has a dedicated 32-bit ballot intrinsic; narrowing the 64-bit
        # `simd_ballot`/`simd_vote` form instead crashes the Metal shader
        # compiler at pipeline-state creation.
        var mask32 = llvm_intrinsic["llvm.air.simd_ballot.i32", UInt32](val)
        return mask32.cast[ret_type]()
