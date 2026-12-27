# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Standard library hooks for Vulkan compute (logical SPIR-V) targets.

Execution indices and sizes read the SPIR-V builtins through LLVM's
`llvm.spv.*` intrinsics. A Mojo warp is one hardware subgroup: the build's
target arch picks the subgroup size (64 lanes for `rdna`, 8 for `lavapipe`),
and the driver pins the pipeline to it. The stdlib's GPU paths therefore see
`lane_id` as the subgroup-local invocation id.

Adapted from adityaGoCT/modular's `adreno-spirv-target` prototype.
"""

from std.atomic import Ordering
from std.collections import OptionalReg
from std.collections.string.string_span import _get_kgen_string
from std.io.file_descriptor import RawFileDescriptor
from std.io.io import _PrintfEmitPluginHookFnType
from std.math.math import _UnaryMathOp, _UnaryMathPluginHookFnType
from std.reflection import SourceLocation
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget
from std.sys.intrinsics import PrefetchOptions, _PrefetchPluginHookFnType

from std._gpu.primitives.id import _GPUIdPluginHookFnType, _is_cluster_id
from std._plugin._trait import PluginHooks, StdPlugin, TargetDeviceKind


def _spv_dim_index[dim: StaticString]() -> Int32:
    comptime if dim == "x":
        return 0
    elif dim == "y":
        return 1
    else:
        comptime assert dim == "z", "unknown GPU dimension"
        return 2


@inline(.always)
def _spv_read[intrinsic: StaticString, dim: StaticString]() -> Int:
    return Int(
        llvm_intrinsic[intrinsic, UInt32, has_side_effect=False](
            _spv_dim_index[dim]()
        )
    )


def _spv_gpu_id_fn[
    name: StaticString, dim: StaticString
]() -> OptionalReg[_GPUIdPluginHookFnType]:
    """Returns the SPIR-V builtin read for `name`, or `None` for a thread
    block cluster id, which Vulkan compute shaders do not expose."""
    comptime if _is_cluster_id(name):
        return None
    else:
        return comptime (
            OptionalReg[_GPUIdPluginHookFnType](_spv_gpu_id[name, dim])
        )


@inline(.always)
def _spv_gpu_id[name: StaticString, dim: StaticString]() -> Int:
    comptime if name == "lane_id":
        return Int(
            llvm_intrinsic[
                "llvm.spv.subgroup.local.invocation.id",
                UInt32,
                has_side_effect=False,
            ]()
        )
    elif name == "thread_idx":
        return _spv_read["llvm.spv.thread.id.in.group", dim]()
    elif name == "block_idx":
        return _spv_read["llvm.spv.group.id", dim]()
    elif name == "block_dim":
        # Vulkan fixes the workgroup size in the shader or at pipeline
        # creation; the backend folds this read into that value.
        return _spv_read["llvm.spv.workgroup.size", dim]()
    else:
        comptime assert name == "grid_dim", "unknown GPU id"
        return _spv_read["llvm.spv.num.workgroups", dim]()


comptime _MathFn = OptionalReg[_UnaryMathPluginHookFnType]


def _spv_unary_math_fn[op: _UnaryMathOp, dtype: DType]() -> _MathFn:
    """Returns the lowering of the `std.math` function `op` to an LLVM math
    intrinsic that the SPIR-V backend emits as a GLSL.std.450 instruction, or
    `None` to keep the stdlib's own lowering. GLSL.std.450 has 16- and 32-bit
    float overloads only."""
    comptime if dtype not in (DType.float16, DType.float32):
        return None
    comptime match op:
        case .exp2:
            return comptime (_MathFn(_spv_unary_math[name="llvm.exp2"]))
        case .exp:
            return comptime (_MathFn(_spv_unary_math[name="llvm.exp"]))
        case .log:
            return comptime (_MathFn(_spv_unary_math[name="llvm.log"]))
        case .log2:
            return comptime (_MathFn(_spv_unary_math[name="llvm.log2"]))
        case .sqrt:
            return comptime (_MathFn(_spv_unary_math[name="llvm.sqrt"]))
        case .rsqrt:
            return comptime (_MathFn(_spv_unary_math[name="llvm.spv.rsqrt"]))
        case .sin:
            return comptime (_MathFn(_spv_unary_math[name="llvm.sin"]))
        case .cos:
            return comptime (_MathFn(_spv_unary_math[name="llvm.cos"]))
        case .recip | .tanh | .round:
            return None


def _spv_unary_math[
    dtype: DType, width: SIMDLength, //, name: StaticString
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return llvm_intrinsic[name, type_of(x), has_side_effect=False](x)


@inline(.always)
def _drop_prefetch[
    address_space: AddressSpace
](addr: Pointer[NoneType, ImmUntrackedOrigin, address_space=address_space]):
    # SPIR-V has no prefetch instruction; dropping a hint keeps the program
    # correct.
    pass


def _drop_printf[
    fmt: StaticString, *Ts: AnyType
](*args: *Ts, file: RawFileDescriptor):
    """Drops a stdlib `_printf` message.

    Vulkan compute shaders have no `printf` (only `debugPrintfEXT` under the
    validation layers), so assertion messages are dropped; a failing
    `debug_assert` still reaches the trap lowering, which the kernel ABI pass
    turns into a return.
    """
    pass


struct VulkanPlugin(StdPlugin):
    """`PluginHooks` implementation for Vulkan compute (SPIR-V) targets."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["vulkan"]()
    comptime HookFor[target: CompilationTarget] = VulkanPluginHooks[target]


struct VulkanPluginHooks[target: CompilationTarget](PluginHooks):
    comptime device_kind = TargetDeviceKind.gpu()

    comptime gpu_id_fn[name: StaticString, dim: StaticString]: OptionalReg[
        _GPUIdPluginHookFnType
    ] = _spv_gpu_id_fn[name, dim]()

    comptime unary_math_fn[
        op: _UnaryMathOp, dtype: DType, width: Int
    ]: OptionalReg[_UnaryMathPluginHookFnType] = _spv_unary_math_fn[
        op, dtype
    ]()

    comptime printf_emit_fn[fmt: StaticString, *Ts: AnyType]: OptionalReg[
        _PrintfEmitPluginHookFnType[*Ts]
    ] = _drop_printf[fmt, *Ts]

    # The generic failed-assertion path formats through `_printf`, which
    # recurses into `debug_assert`; owning the emission avoids that. The
    # message is dropped and a failing `debug_assert` returns from the kernel
    # after the ABI pass lowers `llvm.trap`.
    comptime _handles_debug_assert: Bool = True

    @staticmethod
    def debug_assert_emit_fn[
        O: Origin
    ](message: Pointer[Byte, O], length: Int, loc: SourceLocation):
        pass

    # Vulkan shaders have no core float64 arithmetic.
    comptime supports_float64: Bool = False

    # Logical SPIR-V has no generic address space: a pointer rebuilt from an
    # integer cannot reach a storage buffer or Workgroup memory.
    comptime has_generic_address_space: Bool = False

    comptime prefetch_fn[
        address_space: AddressSpace, params: PrefetchOptions
    ]: OptionalReg[_PrefetchPluginHookFnType[address_space]] = _drop_prefetch[
        address_space
    ]

    # The Vulkan memory model is not assumed; relaxed atomics lower to the
    # backend's GLSL450-compatible forms.
    comptime default_atomic_ordering: Ordering = Ordering.RELAXED
