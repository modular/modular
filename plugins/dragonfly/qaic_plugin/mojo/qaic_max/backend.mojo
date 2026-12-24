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
"""QAIC vendor backend.

Implements the `PluginHooks` trait for Qualcomm Cloud AI (Hexagon/HVX)
targets. The stdlib dispatch sites consult `std._plugin.CurrentPlugin`; every
hook that `QAICBackend` populates with a concrete callable replaces the stdlib
default when it is the active plugin.
"""

from std.collections import OptionalReg
from std.collections.string.string_span import (
    _get_kgen_string,
)
from std.sys.info import CompilationTarget
from std.reflection import SourceLocation
from std.ffi import external_call
from std.sys import llvm_intrinsic, size_of, stderr
from std.sys.info import CompilationTarget
from std.ffi import CStringSpan
from std.math.math import _UnaryMathOp

from .algorithm_backend import _reduce_generator_npu
from . import hvx_math
from .target import HVX_VECTOR_SIZE, _qaic_unwind_slot
from .qshim import (
    LOG_MASK_ERROR,
    LOG_MASK_FATAL,
    LOG_MASK_INFO,
    qshim_log,
)

from std._plugin._trait import (
    PluginHooks,
    StdPlugin,
    TargetDeviceKind,
    _ReduceGeneratorPluginHookFnType,
    _PrintEmitPluginHookFnType,
    _UnaryMathPluginHookFnType,
)

# ===-----------------------------------------------------------------------===#
# QAICBackend
# ===-----------------------------------------------------------------------===#


def _is_qaic[target: CompilationTarget = CompilationTarget.current()]() -> Bool:
    """Returns True if the provided target is supported by the QAIC plugin."""
    return target.is_triple["hexagon-unknown-linux-musl"]()


def _llvm_exp(x: SIMD) -> type_of(x):
    return llvm_intrinsic["llvm.exp", type_of(x), has_side_effect=False](x)


@inline(.always)
def _hvx_exp_per_register(x: SIMD) -> type_of(x):
    """Runs `hvx_math.exp` on one HVX register at a time.

    A wider vector reaches this hook when a kernel widens fp16 to fp32, as
    `silu` does; `llvm.exp` would run it one element at a time.
    """
    comptime if Int(x.length) == HVX_VECTOR_SIZE // size_of[x.dtype]():
        return hvx_math.exp(x)
    else:
        comptime half = Int(x.length) // 2
        var lo = _hvx_exp_per_register(x.slice[half]())
        var hi = _hvx_exp_per_register(x.slice[half, offset=half]())
        return rebind[type_of(x)](lo.join(hi))


@inline(.always)
def _bf16_via_fp32[op: _UnaryMathPluginHookFnType](x: SIMD) -> type_of(x):
    """Runs a float32 hook on a bfloat16 vector.

    HVX has no bfloat16 arithmetic, so the math runs in float32 and the
    result rounds back to bfloat16.
    """
    return op(x.cast[.float32]()).cast[x.dtype]()


def _stack_allocation[
    count: Int,
    T: AnyType,
    /,
    name: Optional[StaticString],
    alignment: Int,
    address_space: AddressSpace,
]() -> Pointer[T, MutUnsafeUntrackedOrigin, address_space=address_space]:
    comptime assert (
        address_space == AddressSpace.shared
    ), "QAIC Backend only handles SHARED address space stack allocation"
    # On Hexagon/QAIC, the SHARED address space maps to VTCM (Vector
    # Tightly Coupled Memory). The mojo compiler assigns each allocation a
    # unique byte offset within the shared VTCM region at module scope
    # and lowers the allocation to a runtime call to
    # qshimGetBaseVtcmAddr() + the pre-computed offset.
    comptime global_name = name.or_else("_global_alloc")
    return {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string[global_name](),
            count=count.__mlir_index__(),
            memoryType=__mlir_attr.`#pop.global_alloc_addr_space<gpu_shared>`,
            _type=Pointer[
                T, MutUnsafeUntrackedOrigin, address_space=address_space
            ]._mlir_kgen_pointer_type,
            alignment=alignment.__mlir_index__(),
        ]()
    }


@inline(.always)
def _qshim_mask_for(file: RawFileDescriptor) -> UInt32:
    """Maps `stderr` to ERROR and everything else to INFO, so
    `print(..., file=stderr)` lands as an Error-tagged ULog record."""
    return LOG_MASK_ERROR if file._raw() == stderr._raw() else LOG_MASK_INFO


def _print_emit[O: Origin](cstr: CStringSpan[O], file: RawFileDescriptor):
    """QAIC `print()` byte emitter — routes through `qshim_log`. The
    explicit `length` argument is unused because `qshim_log` takes a
    nul-terminated buffer; it's part of the hook signature for backends
    that need it."""
    qshim_log(_qshim_mask_for(file), cstr.ptr().unsafe_bitcast[UInt8]())


def _abort():
    """`abort()` override: longjmp back to the wrapper's `setjmp`, making
    the kernel return `JIT_DEV_ERROR_FATAL`. If no kernel is in flight
    the per-thread slot is null and we return so `abort()` falls through
    to its default trap."""
    var addr = Int(_qaic_unwind_slot()[])
    if addr != 0:
        # `abort()` calls this hook, so it can't use the checking
        # constructor, whose own null check calls `abort()`.
        var buf = Pointer(to=addr).unsafe_bitcast[
            Pointer[Int32, MutUnsafeAnyOrigin]
        ]()[]
        __mlir_op.`pop.external_call`[
            func=__mlir_attr[`"longjmp" : !kgen.string`],
            funcAttrs=__mlir_attr.`["noreturn"]`,
            _type=None,
        ](buf, Int32(1))


def _debug_assert_emit[
    O: Origin
](message: Pointer[Byte, O], length: Int, loc: SourceLocation) -> None:
    """Emits assertion message via `qshim_log`. Body must not call any code
    that uses `debug_assert` (`_FixedWriteBuffer`, `_libc.malloc`,
    `Int.write_to`, ...) — those re-enter this function and deadlock the
    compiler. Until we have a `debug_assert`-free formatter (e.g. a C
    `snprintf` + `qshimLog` wrapper), the file:line:col prefix is dropped.
    """
    _ = length
    _ = loc
    # NB: QShim mirrors `LOG_MASK_FATAL` records (the host trace shows two
    # entries per call). This is QAIC SDK behavior, not a bug here.
    qshim_log(LOG_MASK_FATAL, message)


struct QAICBackend(StdPlugin):
    """`PluginHooks` implementation for Qualcomm QAIC (Hexagon) targets."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["qaic"]()
    comptime HookFor = QAICBackendHooks[_]


comptime _MathFn = OptionalReg[_UnaryMathPluginHookFnType]


def _qaic_unary_math_fn[
    op: _UnaryMathOp, dtype: DType, width: Int
]() -> _MathFn:
    # The HVX implementations handle one full vector register.
    comptime hvx = (dtype == .float32 and width == 32) or (
        dtype == .float16 and width == 64
    )
    comptime hvx_registers = (dtype == .float32 and width % 32 == 0) or (
        dtype == .float16 and width % 64 == 0
    )
    comptime bf16_registers = (dtype == .bfloat16 and width % 32 == 0)
    comptime floating = dtype.is_floating_point()
    comptime match op:
        case .tanh:
            return comptime (_MathFn(hvx_math.tanh) if hvx else _MathFn(None))
        case .exp:
            comptime if hvx_registers:
                return comptime (_MathFn(_hvx_exp_per_register))
            elif bf16_registers:
                return comptime (_MathFn(_bf16_via_fp32[_hvx_exp_per_register]))
            else:
                return comptime (_MathFn(_llvm_exp))
        case .round:
            return comptime (
                _MathFn(hvx_math.round) if floating else _MathFn(None)
            )
        case .exp2 | .log | .log2 | .sqrt | .rsqrt | .recip | .sin | .cos:
            return None


struct QAICBackendHooks[target: CompilationTarget](PluginHooks):
    comptime device_kind = TargetDeviceKind.other("qaic", True)

    comptime unary_math_fn[
        op: _UnaryMathOp, dtype: DType, width: Int
    ]: OptionalReg[_UnaryMathPluginHookFnType] = _qaic_unary_math_fn[
        op, dtype, width
    ]()

    comptime stack_allocation_fn[address_space: AddressSpace]: OptionalReg[
        def[
            count: Int,
            T: AnyType,
            /,
            name: Optional[StaticString],
            alignment: Int,
        ]() thin -> Pointer[
            T, MutUnsafeUntrackedOrigin, address_space=address_space
        ]
    ] = _stack_allocation[
        address_space=address_space, ...
    ] if address_space == AddressSpace.shared else None

    comptime address_space_fn[name: StaticString]: OptionalReg[
        AddressSpace
    ] = None

    comptime print_emit_fn: OptionalReg[
        _PrintEmitPluginHookFnType
    ] = _print_emit

    comptime reduce_generator_fn: OptionalReg[
        _ReduceGeneratorPluginHookFnType
    ] = _reduce_generator_npu

    @staticmethod
    def abort_fn():
        _abort()

    @staticmethod
    def debug_assert_emit_fn[
        O: Origin
    ](message: Pointer[Byte, O], length: Int, loc: SourceLocation):
        _debug_assert_emit(message, length, loc)

    comptime _handles_debug_assert: Bool = True
