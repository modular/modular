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
"""QAIC (Qualcomm AI) compilation target definitions for Mojo.

This module provides target definitions for compiling Mojo code to run on
Qualcomm AI accelerators.
"""

from std.reflection import reflect, get_function_name, get_linkage_name
from std.reflection.reflect import _field_types_of
from std.collections import Array
from std.collections.string.string_span import _get_kgen_string
from std.ffi import external_call
from std.memory import stack_allocation, unsafe_memcpy
from std.sys import align_of, size_of
from std.sys.info import (
    CompilationTarget,
    _accelerator_arch,
)

from std.builtin.variadics import _call_with_dynamic_pack_pointers

from qaic_max import qshim
from std.math import align_up, ceildiv, max
from std._gpu.host.info import TargetAccelerator
from std.compile import CompiledFunctionInfo, EmissionKind, compile_info

from ._qaic_target_info import (
    QualcommTargetCollection,
    default_qaic_accelerator,
    default_qaic_gpu_info,
)


from qaic_sdk.device.jit_dev_exe_function import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
)

# ===-----------------------------------------------------------------------===#
# QAIC kernel-side unwinding (setjmp/longjmp)
# ===-----------------------------------------------------------------------===#
#
# Hexagon `llvm.intr.trap` hangs the device until the QAIC watchdog fires
# (~hours), so a fatal kernel must instead return non-zero. The wrapper does
# `setjmp` before invoking the user kernel and `abort()` does `longjmp` back.
#
# Hexagon `setjmp` saves 15 ints (r16-r27, r29-r31 = 60 bytes); 64 ints
# allocated for padding.

comptime _QAIC_JMP_BUF_INTS = 64


# AI200 has up to 11 hardware threads (10 usable).
comptime _QAIC_MAX_THREADS = 16


@inline(.never)
def _qaic_unwind_slots() -> (
    Pointer[SIMD[DType.uint32, _QAIC_MAX_THREADS], MutUnsafeUntrackedOrigin]
):
    """Returns the per-thread table of active `jmp_buf` addresses.

    Every `pop.global_alloc` op lowers to its own global, even under a
    shared name, so this must stay out of line and non-parametric for `set`
    and `get` to share one table. The
    `._aic_syncpoint` suffix keeps the global from anchoring module splits.
    Indexing on the thread id is mandatory: a cross-thread `longjmp` would
    resume one thread's `setjmp` on another thread's stack.
    """
    return {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string["qaic_unwind._aic_syncpoint"](),
            count=Int(1).__mlir_index__(),
            _type=Pointer[
                SIMD[DType.uint32, _QAIC_MAX_THREADS], MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=Int(64).__mlir_index__(),
            initializer=SIMD[DType.uint32, _QAIC_MAX_THREADS](0),
        ]()
    }


@inline(.always)
def _qaic_unwind_slot() -> Pointer[UInt32, MutUnsafeUntrackedOrigin]:
    return (
        _qaic_unwind_slots()
        .unsafe_bitcast[UInt32]()
        .unsafe_offset(Int(qshim.qshim_get_thread_id()))
    )


struct QaicUnwindGuard:
    """Context manager for QAIC kernel-side setjmp/longjmp error handling.

    Arms a per-thread setjmp trap before the user kernel runs and
    auto-disarms on scope exit regardless of how the scope is left.

    `__enter__` MUST be `@inline(.always)` so that the `setjmp` instruction
    is emitted inside the wrapper's own stack frame.  If it were in a
    separate (non-inlined) callee, the callee's frame would be gone by the
    time `longjmp` fires and the jump would land in a dead frame.

    When `longjmp` fires the CPU jumps back to the `setjmp` instruction
    (which is inlined into the `with` preamble).  `setjmp` returns non-zero,
    `__enter__` returns True if `longjmp` fired (kernel aborted), which the
    caller uses to return `JIT_DEV_ERROR_FATAL`.

    Usage:
        with QaicUnwindGuard() as tripped:
            if tripped:
                # JIT_DEV_ERROR_FATAL: host surfaces this on `synchronize()`.
                return 14
            user_kernel(...)
        return 0
    """

    var _jmpbuf: Array[Int32, _QAIC_JMP_BUF_INTS]

    def __init__(out self):
        self._jmpbuf = Array[Int32, _QAIC_JMP_BUF_INTS](fill=0)

    @inline(.always)
    def __enter__(mut self) -> Bool:
        _qaic_unwind_slot()[] = UInt32(Int(self._jmpbuf.ptr()))
        var rc = __mlir_op.`pop.external_call`[
            func=__mlir_attr[`"setjmp" : !kgen.string`],
            funcAttrs=__mlir_attr.`["returns_twice"]`,
            _type=Int32,
        ](self._jmpbuf.ptr())
        return rc != 0

    @inline(.always)
    def __exit__(mut self):
        _qaic_unwind_slot()[] = 0


@inline(.nodebug)
def _is_npu_target[target: CompilationTarget]() -> Bool:
    """Returns True if the target is a QAIC (Qualcomm NPU) target.

    QAIC targets use the Hexagon triple, distinguishing them from CPU and
    other GPU targets at compile time. This predicate is the dispatch hook
    for unified APIs (`compile_function`, `enqueue_function`) that take an
    NPU branch when `target` is a QAIC target.

    Parameters:
        target: The target to check.

    Returns:
        True if `target` targets the QAIC NPU.
    """
    return target.is_triple["hexagon-unknown-linux-musl"]()


# ===-----------------------------------------------------------------------===#
# QAIC JIT Entry Point Types
# ===-----------------------------------------------------------------------===#
#
# `AicJitEntryPointConfig` and `AicJitPointerArray` mirror the SDK's
# jit_dev_exe_function.h and live in `qaic_sdk.device`. `AicJitPointerArray`
# ends in a flexible array of 64-bit `AicJitPtr` words stored inline after its
# 8-byte header, not a pointer to a separate array: pointer `i` is word `i + 1`
# of `pointer_array.unsafe_bitcast[UInt64]()`. On the 32-bit NSP the device
# address is in the low 32 bits of each word.
#
# AI 100 runs 1-16 cores (core_id 0-15) with 1-5 threads each (thread_id 0-4).


@fieldwise_init
struct NpuGridConfig(TrivialRegisterPassable):
    """Logical launch parameters carried at FAM slot 0 of closure kernels.

    The closure launch path (`enqueue_function` with a `ClosureType`
    kernel) always reserves FAM slot 0 for this struct: the host
    writes it at enqueue time and the device wrapper reads it, letting
    a closure body derive logical work partitioning from values that
    are independent of the physical hardware launch dimensions.

    The QAIC hardware is always launched at full capacity regardless of
    these values. The kernel combines NpuGridConfig with entry_config
    (core_id, thread_id) to map hardware threads onto logical elements.

    NpuGridConfig occupies FAM slot 0; the closure blob follows at
    slot 1, capture pointers at slots 2..N.

    Example:
        ```mojo
        # slot 0 → grid config (closure launches)
        var cfg        = npu_get_grid_config(pointer_array)
        # slots 1..N → closure blob + capture buffers
        var input      = npu_get_buffer[Float32](pointer_array, 2)

        var block_idx  = Int(entry_config[].core_id)
        var thread_idx = Int(entry_config[].thread_id)
        var num_cores  = Int(entry_config[].num_cores)

        # block-stride loop: each core handles every num_cores-th block
        for b in range(block_idx, Int(cfg.num_blocks), num_cores):
            var i = b * Int(cfg.block_dim) + thread_idx
            if i < Int(cfg.grid_dim):
                input[i] = compute(input[i])
        ```

    Attributes:
        grid_dim:   Total number of elements in the problem (e.g. 1024).
        block_dim:  Logical block size requested by the caller (e.g. 5).
        num_blocks: ceil(grid_dim / block_dim), precomputed on the host.
    """

    var grid_dim: UInt32
    var block_dim: UInt32
    var num_blocks: UInt32


# ===-----------------------------------------------------------------------===#
# QAIC Kernel Function Type
# ===-----------------------------------------------------------------------===#

# The expected signature for QAIC JIT kernel entry points:
# def(entry_config: Pointer[AicJitEntryPointConfig],
#    pointer_array: Pointer[AicJitPointerArray]) -> UInt32
#
# Return value: 0 for success, non-zero for error


# ===-----------------------------------------------------------------------===#
# QAIC JIT Runtime Libraries
# ===-----------------------------------------------------------------------===#
#
# The QAIC JIT compiler automatically links the Hexagon runtime libraries
# (libgcc.a and libc.a) from the Qualcomm SDK when producing shared objects.
# This provides full support for:
#
#   Division operations:
#     - Integer division (//), modulo (%), etc.
#     - Implemented via __hexagon_divsi3, __hexagon_udivsi3, etc.
#
#   Math functions (from libc.a):
#     - Trigonometric: cosf, sinf, tanf, asinf, acosf, atanf
#     - Exponential: expf, logf, powf
#     - Other: sqrtf, fmodf, floorf, ceilf
#
# The libraries are found automatically based on the hexagon-link location
# in the Qualcomm SDK (typically /opt/qti-aic/dev/hexagon_tools-*/target/
# hexagon/lib/v68/G0/pic/).
#
# Performance note: Division by compile-time CONSTANTS is highly optimized.
# The compiler transforms `x // 7` into multiplication by magic constants,
# which is faster than calling the division helper.


# ===-----------------------------------------------------------------------===#
# QAIC JIT Tips - Power-of-2 Division
# ===-----------------------------------------------------------------------===#
#
# While integer division is now fully supported, using bit-shifting for
# power-of-2 divisors is still faster (single instruction vs function call).
#
# Example - Multi-threaded work distribution:
#     ```mojo
#     # Define thread count as power of 2
#     comptime LOG2_THREADS: Int = 2  # 4 threads
#     comptime NUM_THREADS: Int = 1 << LOG2_THREADS  # 4
#
#     def my_kernel(...) -> UInt32:
#         var thread_id = Int(config.thread_id)
#         var size = Int(size_ptr[])
#
#         # Use bit shift for power-of-2 division (faster)
#         var chunk_size = size >> LOG2_THREADS  # size / 4
#         var start = thread_id * chunk_size
#         var end = start + chunk_size
#         if thread_id == NUM_THREADS - 1:
#             end = size  # Last thread handles remainder
#
#         for i in range(start, end):
#             # ... process elements ...
#     ```
#
# For non-power-of-2 divisors, regular division (//) works fine:
#     var chunk_size = size // num_threads  # Works!


# ===-----------------------------------------------------------------------===#
# HVX Constants
# ===-----------------------------------------------------------------------===#

comptime HVX_VECTOR_SIZE: Int = 128
"""Size of an HVX vector in bytes (1024 bits)."""

comptime FLOAT32_PER_HVX: Int = 32
"""Number of float32 elements per HVX vector."""

comptime FLOAT16_PER_HVX: Int = 64
"""Number of float16 elements per HVX vector."""

comptime INT32_PER_HVX: Int = 32
"""Number of int32 elements per HVX vector."""

comptime INT16_PER_HVX: Int = 64
"""Number of int16 elements per HVX vector."""

comptime INT8_PER_HVX: Int = 128
"""Number of int8 elements per HVX vector."""


# ===-----------------------------------------------------------------------===#
# NSP Info
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def is_aic100[target_arch: StaticString = _accelerator_arch()]() -> Bool:
    return "aic100" in target_arch or "aic080" in target_arch


@inline(.nodebug)
def is_aic200[target_arch: StaticString = _accelerator_arch()]() -> Bool:
    return "aic200" in target_arch


@inline(.nodebug)
def is_qaic[target_arch: StaticString = _accelerator_arch()]() -> Bool:
    return is_aic100[target_arch]() or is_aic200[target_arch]()


@inline(.nodebug)
def num_hvx_threads[target_arch: StaticString = _accelerator_arch()]() -> Int:
    comptime if is_aic100[target_arch]():
        return 4
    elif is_aic200[target_arch]():
        return 8
    else:
        comptime assert False, "unknown target for hvx threads"


@inline(.nodebug)
def is_hvx[
    target_arch: StaticString = _accelerator_arch()
](thread_id: Int) -> Bool:
    return thread_id < num_hvx_threads[target_arch]()


@inline(.nodebug)
def is_hmx[
    target_arch: StaticString = _accelerator_arch()
](thread_id: Int) -> Bool:
    return thread_id == num_hvx_threads[target_arch]()


@inline(.nodebug)
def hmx_thread_id[target_arch: StaticString = _accelerator_arch()]() -> Int:
    comptime if is_aic100[target_arch]():
        return 4
    elif is_aic200[target_arch]():
        return 8
    else:
        comptime assert False, "unknown target for hmx thread id"


@inline(.nodebug)
def hmx_mask[target_arch: StaticString = _accelerator_arch()]() -> Int:
    """Returns the thread mask containing only the HMX thread."""
    return 1 << hmx_thread_id[target_arch]()


@inline(.nodebug)
def dma_thread_id[target_arch: StaticString = _accelerator_arch()]() -> Int:
    comptime if is_aic100[target_arch]():
        return 4
    elif is_aic200[target_arch]():
        return 9
    else:
        comptime assert False, "unknown target for dma thread id"


@inline(.nodebug)
def is_hmx_dtype[
    target_arch: StaticString = _accelerator_arch(), //, dtype: DType
]() -> Bool:
    comptime if is_aic100[target_arch]():
        return dtype in (DType.float16, DType.int8)

    elif is_aic200[target_arch]():
        return dtype in (
            DType.float16,
            DType.int8,
            DType.bfloat16,
            DType.float8_e4m3fn,
        )
    else:
        comptime assert False, "unknown target for hmx dtype"


@inline(.nodebug)
def hvx_mask[target_arch: StaticString = _accelerator_arch()]() -> Int:
    return (1 << num_hvx_threads[target_arch]()) - 1


@inline(.nodebug)
def hvx_and_dma_mask[target_arch: StaticString = _accelerator_arch()]() -> Int:
    return hvx_mask[target_arch]() | (1 << dma_thread_id[target_arch]())


@inline(.nodebug)
def hvx_and_hmx_mask[target_arch: StaticString = _accelerator_arch()]() -> Int:
    return hvx_mask[target_arch]() | hmx_mask[target_arch]()


@inline(.nodebug)
def hmx_and_dma_mask[target_arch: StaticString = _accelerator_arch()]() -> Int:
    return hmx_mask[target_arch]() | (1 << dma_thread_id[target_arch]())


# ===-----------------------------------------------------------------------===#
# NPU Buffer Helpers - Simplify pointer_array access
# ===-----------------------------------------------------------------------===#


@inline(.always)
def npu_get_buffer[
    T: AnyType
](
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin], index: Int
) -> Pointer[T, MutAnyOrigin]:
    """Extracts a typed buffer pointer from the pointer_array.

    This helper simplifies the FAM (Flexible Array Member) access pattern
    for QAIC kernels.

    Safety:
        This function performs a debug assertion that `index` is within bounds
        of the pointer array. In release builds, no bounds checking is performed
        and callers must ensure `index < pointer_array[].num_pointers`.

    Parameters:
        T: The element type of the buffer.

    Args:
        pointer_array: The pointer_array passed to the kernel.
        index: The buffer index (0-based). Must be less than num_pointers.

    Returns:
        A typed pointer to the buffer data.

    Example:
        ```mojo
        def my_kernel(
            entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
            pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
        ) -> UInt32:
            var input = npu_get_buffer[Float32](pointer_array, 0)
            var output = npu_get_buffer[Float32](pointer_array, 1)
            # ... use input and output ...
            return 0
        ```
    """
    debug_assert(
        index >= 0 and index < Int(pointer_array[].num_pointers),
        "npu_get_buffer: index out of bounds",
    )
    var base = pointer_array.unsafe_bitcast[UInt64]()
    var ptr_addr = base.unsafe_offset(_npu_fam_word(index))[]
    return Pointer[T, MutAnyOrigin](unsafe_from_address=Int(ptr_addr))


@inline(.always)
def npu_get_grid_config(
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
) -> NpuGridConfig:
    """Returns the logical launch parameters at FAM slot 0.

    NpuGridConfig is stored at FAM slot 0 by the closure launch path.
    The closure blob follows at slot 1 and capture pointers at slots
    2..N, so capture buffers must be read with `npu_get_buffer`
    counting from slot 2. Calling this from a kernel whose launch path
    does not place an `NpuGridConfig` at slot 0 is undefined
    behaviour.

    Args:
        pointer_array: The pointer_array received by the kernel entry point.

    Returns:
        The NpuGridConfig holding grid_dim, block_dim, and num_blocks.
    """
    return npu_get_buffer[NpuGridConfig](pointer_array, 0)[]


# ===-----------------------------------------------------------------------===#
# Type Detection Helpers
# ===-----------------------------------------------------------------------===#


def looks_like_pointer[T: AnyType]() -> Bool:
    """Returns whether `T` is a Pointer type, by its base name.

    Parameters:
        T: The type to check.

    Returns:
        True if T is an Pointer type.
    """
    comptime base_name = reflect[T].base_name()
    return base_name == "Pointer"


def looks_like_tile_tensor[T: AnyType]() -> Bool:
    """Returns whether `T` is a TileTensor type, by its base name.

    Parameters:
        T: The type to check.

    Returns:
        True if T is a TileTensor type.
    """
    comptime base_name = reflect[T].base_name()
    return base_name == "TileTensor"


comptime _static_tile_tensor_size_matches[T: AnyType] = (
    looks_like_tile_tensor[T]()
    and size_of[T]() == size_of[Pointer[NoneType, MutAnyOrigin]]()
)
"""True when T is a TileTensor whose struct is exactly one pointer in size.

On host (64-bit):   size_of[T]() == 8 (one 64-bit pointer, zero layout bytes)
On Hexagon (32-bit): size_of[T]() == 4 (one 32-bit pointer, zero layout bytes)
"""


def looks_like_deferred_buffer[T: AnyType]() -> Bool:
    """Returns whether `T` is a `DeferredBuffer` type, by its base name.

    Parameters:
        T: The type to check.

    Returns:
        True if T is a `DeferredBuffer` type.
    """
    comptime base_name = reflect[T].base_name()
    return base_name == "DeferredBuffer"


def looks_like_static_tile_tensor[T: AnyType]() -> Bool:
    """Detects TileTensor types whose struct is pointer-only (all-static
    layout).

    A static TileTensor has all ComptimeInt layout dimensions, so no runtime
    layout bytes are stored.  Its struct is exactly one pointer in size:
      - On the host (64-bit):    size_of[T]() == 8
      - On Hexagon (32-bit):     size_of[T]() == 4

    The comparison against `size_of[Pointer[NoneType, MutAnyOrigin]]()`
    is target-aware, so this function returns the correct answer whether it is
    evaluated on the host or inside Hexagon-compiled code.

    Parameters:
        T: The type to check.

    Returns:
        True if T is a TileTensor with a zero-sized (all compile-time) layout.
    """
    return _static_tile_tensor_size_matches[T]


def looks_like_dma_pointer[T: AnyType]() -> Bool:
    """Detects `DMAPointer` types by their base type name, since the `dma`
    module that defines them imports this one.

    Parameters:
        T: The type to check.

    Returns:
        True if T is a `DMAPointer` type.
    """
    comptime base_name = reflect[T].base_name()
    return base_name == "DMAPointer"


def _is_npu_capture_leaf[T: AnyType]() -> Bool:
    """True if `T` is a pointer-like capture leaf consuming one FAM slot:
    an `Pointer` or a (static or dynamic) `TileTensor`."""
    return (
        looks_like_static_tile_tensor[T]()
        or looks_like_tile_tensor[T]()
        or looks_like_pointer[T]()
    )


enum NpuArgKind(ImplicitlyCopyable):
    """How a declared kernel-argument type maps onto QAIC FAM slots.

    The single classification site for both FAM-slot counting
    (`npu_slot_count`) and host-side packing
    (`DragonflyKernelArgs`); the two must never drift apart.
    """

    case static_tensor
    """All-static-layout TileTensor: 1 FAM slot, no metadata buffer."""

    case dynamic_tensor
    """Runtime-layout TileTensor: 2 FAM slots (data + metadata)."""

    case deferred_buffer
    """`DeferredBuffer`: 2 FAM slots (buffer handle + the struct's bytes)."""

    case pointer_like
    """`Pointer` or `DMAPointer` (host value may also be
    `List[QAicBufferDescriptor]`): 1 FAM slot."""

    case scalar
    """Anything else, passed by value: 1 FAM slot of inline bytes in the
    device layout (local storage), then 1 slot per nested `Pointer` or
    `TileTensor`, whose addresses the device wrapper writes into the
    bytes."""

    def __eq__(self, other: Self) -> Bool:
        # Deriving `__eq__` is not yet supported for enums; payload-less
        # kinds are equal iff their discriminants match.
        return self._get_enum_discriminant() == other._get_enum_discriminant()


def npu_arg_kind[T: AnyType]() -> NpuArgKind:
    """Classifies a declared kernel-argument type by its FAM-slot shape.

    The single source of truth for argument-kind classification; slot
    counting and host-side packing both dispatch on its result so the
    two can never disagree.

    Parameters:
        T: The declared argument type to classify.

    Returns:
        The `NpuArgKind` for `T`.
    """
    comptime if looks_like_static_tile_tensor[T]():
        return .static_tensor
    elif looks_like_tile_tensor[T]():
        return .dynamic_tensor
    elif looks_like_deferred_buffer[T]():
        return .deferred_buffer
    elif looks_like_pointer[T]() or looks_like_dma_pointer[T]():
        return .pointer_like
    else:
        return .scalar


# ===-----------------------------------------------------------------------===#
# NPU Closure Serialization
# ===-----------------------------------------------------------------------===#


def _serialize_npu_tuple_payload[
    elem_types: TypeList[Trait=AnyType, ...],
    target: CompilationTarget,
](src: ImmPointer[UInt8, _], dest: MutPointer[UInt8, _]) raises:
    """Walks the underlying mlir-struct payload of a `Coord`'s `Tuple`
    storage by iterating the wrapped element types directly.

    `Tuple<*element_types>` stores its values in a single
    `_mlir_value: !kgen.struct<element_types>` field whose
    interior `reflect.is_struct()` rejects. This helper sidesteps that
    by taking the element type list as a `TypeList` (obtained via
    `_field_types_of` on the mlir struct) and walking the bytes
    sequentially with target-aware sizing.

    Padding: contiguous `Int` / `Int32` / `ComptimeInt` elements have
    matching alignment on both targets, so cumulative-size offset
    arithmetic is correct for those cases — which covers every
    `CoordLike` element type currently used by `Layout`.

    Parameters:
        elem_types: The mlir struct's field types (one entry per
            `Tuple` element).
        target: The target to serialize the tuple for.

    Args:
        src: Pointer to the host bytes at the start of the
            `Tuple`'s mlir-struct payload.
        dest: Pointer to the device-target buffer at the corresponding
            position.
    """
    var host_off: Int = 0
    var dev_off: Int = 0
    comptime host_int_sz = size_of[Int]()
    comptime dev_int_sz = size_of[Int, target=target]()
    comptime for i in range(elem_types.length):
        comptime ElemType = elem_types[i]
        comptime host_sz = size_of[ElemType]()
        comptime dev_sz = size_of[ElemType, target=target]()

        # We can't directly compare `ElemType` against Mojo's `Int` because
        # `_field_types_of` on a `!kgen.struct<>` reports the underlying
        # `!pop.scalar<index>` mlir element type rather than the user-facing
        # `Int` struct that wraps it. Fall back to size-based dispatch,
        # which covers every `CoordLike` element shape `Layout` currently
        # produces: `Int` (8B → 4B), `ComptimeInt[*]` (0B → 0B), and
        # fixed-width scalars (`Int32` etc., NB → NB).
        comptime if host_sz == 0 and dev_sz == 0:
            # Static / zero-sized element — skip.
            pass
        elif host_sz == host_int_sz and dev_sz == dev_int_sz:
            # `Int`-shaped: 64-bit host → 32-bit device, range-checked.
            var v = src.unsafe_offset(host_off).unsafe_bitcast[Int]()[]
            if v != Int(Int32(v)):
                raise "TileTensor dim does not fit in Int32."
            dest.unsafe_offset(dev_off).unsafe_bitcast[Int32]()[] = Int32(v)
        elif host_sz == dev_sz:
            # Same size on both targets — copy verbatim.
            unsafe_memcpy(
                dest=dest.unsafe_offset(dev_off),
                src=src.unsafe_offset(host_off),
                count=host_sz,
            )
        else:
            comptime assert (
                False
            ), "unsupported `Tuple` element type for NPU serialization"

        host_off += host_sz
        dev_off += dev_sz


def _serialize_npu_struct[
    T: AnyType,
    target: CompilationTarget,
](src: ImmPointer[UInt8, _], dest: MutPointer[UInt8, _]) raises:
    """Serializes a value of `T` into its device-target layout at `dest`.

    - Same host/device size: copied verbatim.
    - Pointer: left zeroed; device wrapper patches via FAM.
    - Int: truncated to Int32 with a runtime range check.
    - `Coord`: its `Tuple` storage is dispatched to
      `_serialize_npu_tuple_payload`, which walks the wrapped mlir-struct
      elements directly. (Generic recursion through `reflect.is_struct()`
      rejects mlir struct types.)
    - Struct: each field recursively, at its target offset.

    Parameters:
        T: The type to serialize.
        target: The target to serialize the value for.

    Args:
        src: Pointer to the host-side value bytes.
        dest: Pointer to the zeroed device-target buffer to write into.
    """
    comptime if size_of[T, target=target]() == size_of[T]():
        unsafe_memcpy(dest=dest, src=src, count=size_of[T]())
    elif looks_like_pointer[T]():
        pass
    elif T == Int:
        var host_int = src.unsafe_bitcast[Int]()[]
        if host_int != Int(Int32(host_int)):
            raise "`Int` value passed to an NPU kernel does not fit in `Int32`."
        dest.unsafe_bitcast[Int32]()[] = Int32(host_int)
    elif reflect[T].base_name() == "Coord":
        # A `Coord`'s only field is a `Tuple` of `CoordLike` values, whose
        # `_mlir_value` is an opaque `!kgen.struct<>` that
        # `reflect.is_struct()` rejects. Both sit at offset 0, so walk the
        # element types directly. Any other `Tuple` is rejected below,
        # since its elements may not be `CoordLike`.
        comptime Storage = reflect[T].field_types()[0]
        _serialize_npu_tuple_payload[
            _field_types_of[reflect[Storage].field_types()[0]](), target
        ](src, dest)
    elif reflect[T].base_name() == "Tuple":
        comptime assert False, (
            "an NPU closure capture or kernel argument cannot hold a `Tuple`"
            " outside a `Coord`: its elements may not serialize as `CoordLike`"
            " values"
        )
    elif reflect[T].base_name() == "_PointerNicheStorage":
        # TODO(HWB-232): Handle this properly, currently only used by
        # `mo.gather`, to pass an optional pointer for CPU devices so it's
        # safe to skip here.
        pass
    elif reflect[T].is_struct():
        comptime r = reflect[T]
        comptime for i in range(r.field_count()):
            _serialize_npu_struct[r.field_types()[i], target](
                src.unsafe_offset(r.field_offset[index=i]()),
                dest.unsafe_offset(r.field_offset[index=i, target=target]()),
            )
    else:
        comptime assert False, String(
            t"value has different size on host and device; wrap pointers as"
            t" Pointer or restructure the type\nType:"
            t" {reflect[T].base_name()}"
        )


def _build_npu_closure_bytes[
    ClosureType: AnyType,
    //,
    target: CompilationTarget,
](closure: ClosureType) raises -> List[UInt8]:
    """Serializes a closure into a host buffer sized for the NPU device target.

    Allocates a zeroed host buffer equal to the closure's device-target
    footprint, then delegates field serialization to `_serialize_npu_struct`,
    which recurses into nested structs.

    Host and device offsets are computed independently to handle layout
    differences (4-byte pointers, Hexagon alignment) — they diverge whenever
    the captures struct has internal padding holes.

    The whole struct is serialized from offset 0: `_serialize_npu_struct`
    recurses into a compiler closure's field-0 captures sub-struct and a
    named register-passable adapter's own capture fields alike.

    Parameters:
        ClosureType: The closure type whose captures to serialize.
        target: The target to serialize the closure for.

    Args:
        closure: The closure instance to serialize.

    Returns:
        A list of `size_of[ClosureType, target=target]()` bytes containing
        the serialized capture data.
    """
    comptime r = reflect[ClosureType]
    comptime dev_sz = size_of[ClosureType, target=target]()
    var dev_closure_bytes = List[UInt8](length=dev_sz, fill=0)

    # An empty-captures `RegisterPassable` closure can reflect as a
    # non-struct or as a struct with no fields. Nothing to walk in either
    # case — return the zeroed device blob.
    comptime if not r.is_struct() or r.field_count() < 1:
        return dev_closure_bytes^

    var closure_host_ptr = Pointer(to=closure).unsafe_bitcast[UInt8]()
    _serialize_npu_struct[ClosureType, target](
        closure_host_ptr, dev_closure_bytes.unsafe_ptr()
    )

    return dev_closure_bytes^


# ===-----------------------------------------------------------------------===#
# NPU Tensor Metadata
# ===-----------------------------------------------------------------------===#
#
# When a dynamic TileTensor is passed to an NPU kernel, it occupies two FAM
# slots:
#   Slot N:   data buffer (device address of tensor data)
#   Slot N+1: metadata buffer, patched on device
#
# The metadata buffer's byte-layout matches the tensor struct on 32-bit Hexagon:
#   TileTensor:   [ptr:4][layout bytes]
#
# The ptr field is set to 0 on the host and patched on device with the
# actual data buffer address from slot N.
#
# Static TileTensors (all ComptimeInt layout dims) are a special case: their
# struct on 32-bit Hexagon is just a 4-byte pointer — identical to the data
# address already in FAM slot N.  For these tensors no metadata buffer is
# needed; they use a single FAM slot like an Pointer.


# ===-----------------------------------------------------------------------===#
# NPU FAM Slot ABI Constants
# ===-----------------------------------------------------------------------===#
#
# The QAIC pointer array (SDK 1.23) is a UInt64 array: the first 8-byte word
# is the header (numPointers + reserved), followed by one 8-byte `AicJitPtr`
# word per FAM slot. Slot 0 is the grid-config buffer, slot 1 the serialized
# closure blob. Pointer/tile captures occupy the slots after the reserved
# ones. Reads go through `pointer_array.unsafe_bitcast[UInt64]()`.

comptime _NPU_FAM_HEADER_WORDS: Int = 1
"""Leading header word (numPointers + reserved) preceding slot 0, as a UInt64
word in the pointer array."""

comptime _NPU_FAM_GRID_SLOT: Int = 0
"""FAM slot holding the `NpuGridConfig` buffer."""

comptime _NPU_FAM_BLOB_SLOT: Int = 1
"""FAM slot holding the serialized closure blob."""


def _npu_fam_word(slot: Int) -> Int:
    """Word offset of FAM `slot` in the pointer array, past the header word."""
    return slot + _NPU_FAM_HEADER_WORDS


def _npu_capture_base_slot() -> Int:
    """First FAM slot for pointer/tile captures."""
    return _NPU_FAM_BLOB_SLOT + 1


# ===-----------------------------------------------------------------------===#
# NPU FAM Slot Helpers
# ===-----------------------------------------------------------------------===#
#
# Dynamic TileTensor arguments occupy 2 FAM slots (data + metadata).  Static
# TileTensors and all other argument types occupy 1 slot.  These compile-time
# helpers compute the FAM slot count for each kernel argument.


def npu_slot_count[T: AnyType]() -> Int:
    """Number of FAM slots required for argument type T.

    Dispatches on `npu_arg_kind[T]()` — the shared classification —
    so slot counting and host-side packing stay in lockstep:
    - Dynamic TileTensor (runtime layout dims): 2 slots (data + metadata).
    - DeferredBuffer: 2 slots (buffer handle + the struct's bytes).
    - Static TileTensor (all compile-time layout dims): 1 slot.
      The Hexagon struct is pointer-only, so the data FAM slot is sufficient.
    - Pointer: 1 slot.
    - Scalar or struct: 1 slot, plus 1 per nested `Pointer` or `TileTensor`.

    Parameters:
        T: The argument type to check.

    Returns:
        The FAM slot count for `T`.
    """
    comptime match npu_arg_kind[T]():
        case .dynamic_tensor | .deferred_buffer:
            return 2
        case .static_tensor | .pointer_like:
            return 1
        case .scalar:
            return 1 + _npu_capture_leaf_count[T]()


def _npu_reads_inline[T: AnyType]() -> Bool:
    """Returns whether `make_npu_wrapper` reads an argument of type `T`
    from an inline slot in local storage: a scalar's value, a dynamic
    TileTensor's metadata, or a `DeferredBuffer`'s words."""
    comptime kind = npu_arg_kind[T]()
    return (
        kind == NpuArgKind.scalar
        or kind == NpuArgKind.dynamic_tensor
        or kind == NpuArgKind.deferred_buffer
    )


def _npu_inline_offset[
    declared_arg_types: TypeList[Trait=AnyType, ...], arg: Int
]() -> Int:
    """Returns the byte offset of argument `arg`'s aligned copy of its inline
    slot in `make_npu_wrapper`'s scratch, or the scratch's size when `arg` is
    `declared_arg_types.length`.

    Parameters:
        declared_arg_types: The kernel's argument types.
        arg: The argument index.

    Returns:
        The byte offset.
    """
    var offset = 0
    comptime for i in range(arg + 1):
        comptime if i < declared_arg_types.length:
            comptime T = declared_arg_types[i]
            comptime if _npu_reads_inline[T]():
                offset = align_up(offset, align_of[T]())
                comptime if i < arg:
                    offset += size_of[T]()
    return offset


def _npu_inline_alignment[
    declared_arg_types: TypeList[Trait=AnyType, ...],
]() -> Int:
    """Returns the alignment of `make_npu_wrapper`'s inline-slot scratch: the
    largest of the arguments' it copies.

    Parameters:
        declared_arg_types: The kernel's argument types.

    Returns:
        The alignment in bytes.
    """
    var alignment = 1
    comptime for i in range(declared_arg_types.length):
        comptime T = declared_arg_types[i]
        comptime if _npu_reads_inline[T]():
            alignment = max(alignment, align_of[T]())
    return alignment


# ===-----------------------------------------------------------------------===#
# NPU Wrapper Generator
# ===-----------------------------------------------------------------------===#
#
# Generates a QAIC-compliant wrapper around a user-friendly kernel function.
# Users write clean kernels with typed parameters (Pointer, TileTensor,
# or scalars) and make_npu_wrapper automatically handles the
# (entry_config, pointer_array) -> UInt32 boilerplate.
#
# The variadic version replaces the previous 9 manual overloads (0-8 args)
# with a single function that handles any number of arguments of any type.
#
# Example with Pointer args:
#     def vector_add(
#         a: Pointer[Float32, MutAnyOrigin],
#         b: Pointer[Float32, MutAnyOrigin],
#         result: Pointer[Float32, MutAnyOrigin],
#     ):
#         result[0] = a[0] + b[0]
#
#     var kernel = ctx.compile_function[vector_add]()
#
# Example with TileTensor args:
#     def matmul(A: TileTensor[...], B: TileTensor[...], C: TileTensor[...]):
#         ...
#
#     var kernel = ctx.compile_function[matmul]()


comptime _RUNTIME_SHORT_NAME_LENGTH = 25
"""The length of `_mojo_fn_<16 hex digits>`, the name both runtimes write over
a kernel's entry name when they load it (`shortFunctionName` and
`shortenSymbol`). They keep an entry name shorter than this, so that name does
not tell kernels with different code apart on the device."""


def _npu_entry_prefix[kernel_name: StaticString]() -> StaticString:
    """Returns the prefix of the entry name `make_npu_wrapper` gives a kernel,
    long enough for the runtimes to rename it.

    Parameters:
        kernel_name: The kernel's source name.

    Returns:
        The prefix.
    """
    # `__npuw_` and the `_<8 hex digits>` that `@__name` appends.
    if kernel_name.byte_length() + 16 < _RUNTIME_SHORT_NAME_LENGTH:
        return "__npuw_kernel_entry_"
    return "__npuw_"


@__name(
    t"{_npu_entry_prefix[get_function_name[user_def]()]()}{get_function_name[user_def]()}"
)
def make_npu_wrapper[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    user_def: def(*args: *declared_arg_types) thin -> ret_type,
](
    entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
) -> UInt32:
    """Generates a QAIC-compliant wrapper for a variadic NPU kernel.

    Handles any combination of Pointer, TileTensor, and scalar
    argument types by extracting each from the QAIC FAM pointer array
    using type-appropriate marshalling:

    - **Pointer**: 1 FAM slot. Contains the 32-bit device address
      (the pointer value). Points into the FAM slot so dereferencing
      reads the Pointer value.
    - **Static TileTensor**: 1 FAM slot. The Hexagon struct is pointer-only;
      the FAM slot itself holds the device address.
    - **Dynamic TileTensor**: 2 FAM slots. Slot N contains the data buffer
      device address, slot N+1 contains the metadata buffer address. The
      wrapper patches the metadata buffer's ptr_placeholder with the data
      address, producing a valid tensor struct in device memory.
    - **DeferredBuffer**: 2 FAM slots. Slot N holds the deferred-map buffer
      handle, slot N+1 the address of the struct's bytes; the wrapper writes
      the handle into the struct's first word.
    - **Scalar/struct**: 1 FAM slot. Contains a pointer to the value, which
      the wrapper copies to aligned scratch before the call, then 1 FAM slot
      per nested `Pointer` / `TileTensor`, patched into the copy.

    Parameters:
        ret_type: The user kernel's return type, which is discarded.
        declared_arg_types: The argument types of the user kernel (inferred).
        user_def: The user's kernel function with typed parameters.

    Args:
        entry_config: QAIC entry point configuration (unused, for signature
            compliance).
        pointer_array: QAIC pointer array containing buffer addresses.

    Returns:
        0 on success, or `JIT_DEV_ERROR_FATAL` (14) if the kernel called
        `abort()` (which longjmps back here on QAIC).
    """
    comptime assert (
        get_linkage_name[make_npu_wrapper[user_def]]().byte_length()
        >= _RUNTIME_SHORT_NAME_LENGTH
    ), "the entry name is too short for the runtimes to rename"
    _ = entry_config

    var base = pointer_array.unsafe_bitcast[UInt64]()
    var fam_idx: Int = 0
    # The runtime packs inline slots back to back in local storage at 4-byte
    # granularity with no 8-byte alignment, even for the first slot, so an
    # 8-byte scalar can sit at an address a plain load of it faults on.
    # Each scalar, each dynamic TileTensor's metadata, and each
    # `DeferredBuffer`'s words, are read from an aligned copy instead.
    comptime inline_bytes = _npu_inline_offset[
        declared_arg_types, declared_arg_types.length
    ]()
    var inline_copies = stack_allocation[
        max(inline_bytes, 1),
        UInt8,
        alignment=_npu_inline_alignment[declared_arg_types](),
    ]()

    @__allow_legacy_any_origin_fields
    def make_elem[
        i: Int
    ](out result: Pointer[declared_arg_types[i], MutAnyOrigin]) {
        mut fam_idx, imm base, imm inline_copies
    }:
        comptime ArgType = declared_arg_types[i]
        comptime ArgPtrType = Pointer[ArgType, MutAnyOrigin]

        comptime match npu_arg_kind[ArgType]():
            case .static_tensor:
                # Static TileTensor: 1 FAM slot.
                #
                # The Hexagon struct for a static TileTensor is just a
                # 4-byte pointer. The 8-byte FAM slot holds the device
                # address in its low 32 bits (little-endian), which IS the
                # complete struct. We point this argument at the FAM slot
                # so the kernel reads the 4-byte pointer from the slot's
                # low word, same as for Pointer args — no metadata buffer
                # or patching needed.
                result = rebind[ArgPtrType](
                    base.unsafe_offset(_npu_fam_word(fam_idx))
                )
                fam_idx += 1
            case .dynamic_tensor:
                # Dynamic TileTensor: 2 FAM slots
                #   Slot fam_idx:     data buffer device address
                #   Slot fam_idx + 1: metadata in local storage
                #
                # The metadata is the serialized tensor struct with a zeroed
                # 4-byte ptr_placeholder first. It is copied to aligned
                # scratch, since its inline slot may not be, and the copy's
                # placeholder is patched with the data address, which makes
                # it a valid tensor struct on 32-bit Hexagon.
                #
                # FAM slots are 8-byte AicJitPtr words (SDK 1.23); the
                # device address is in the low 32 bits, so truncate to
                # UInt32 for the 4-byte placeholder.
                var data_addr = base.unsafe_offset(_npu_fam_word(fam_idx))[]
                var meta_addr = base.unsafe_offset(_npu_fam_word(fam_idx + 1))[]
                var copy = inline_copies.unsafe_offset(
                    _npu_inline_offset[declared_arg_types, i]()
                )
                unsafe_memcpy(
                    dest=copy,
                    src=Pointer[UInt8, MutAnyOrigin](
                        unsafe_from_address=Int(meta_addr)
                    ),
                    count=size_of[ArgType](),
                )
                copy.unsafe_bitcast[UInt32]()[] = UInt32(data_addr)
                result = rebind[ArgPtrType](
                    Pointer[NoneType, MutAnyOrigin](
                        unsafe_from_address=Int(copy)
                    )
                )
                fam_idx += 2
            case .deferred_buffer:
                # DeferredBuffer: 2 FAM slots
                #   Slot fam_idx:     deferred-map buffer handle
                #   Slot fam_idx + 1: address of the struct's bytes
                #
                # The host bytes carry the device pointer in words 0-1; the
                # copy in local storage replaces it with the 32-bit handle
                # the kernel maps through. The struct's fields are 32-bit
                # words; store them as such.
                var handle = base.unsafe_offset(_npu_fam_word(fam_idx))[]
                var struct_addr = base.unsafe_offset(
                    _npu_fam_word(fam_idx + 1)
                )[]
                var copy = inline_copies.unsafe_offset(
                    _npu_inline_offset[declared_arg_types, i]()
                )
                unsafe_memcpy(
                    dest=copy,
                    src=Pointer[UInt8, MutAnyOrigin](
                        unsafe_from_address=Int(struct_addr)
                    ),
                    count=size_of[ArgType](),
                )
                var words = copy.unsafe_bitcast[UInt32]()
                words.unsafe_offset(0)[] = UInt32(handle)
                words.unsafe_offset(1)[] = 0
                result = rebind[ArgPtrType](
                    Pointer[NoneType, MutAnyOrigin](
                        unsafe_from_address=Int(copy)
                    )
                )
                fam_idx += 2
            case .pointer_like:
                # 8-byte FAM slot holding the 32-bit device address in its
                # low word.  Point into the FAM slot itself; the kernel reads
                # the 4-byte Pointer value from the slot's low word. A
                # `DMAPointer` is the whole 8-byte slot, so it keeps an HSV39
                # address.
                result = rebind[ArgPtrType](
                    base.unsafe_offset(_npu_fam_word(fam_idx))
                )
                fam_idx += 1
            case .scalar:
                # FAM slot → pointer to the value's bytes in local storage.
                var addr = base.unsafe_offset(_npu_fam_word(fam_idx))[]
                fam_idx += 1
                var copy = inline_copies.unsafe_offset(
                    _npu_inline_offset[declared_arg_types, i]()
                )
                unsafe_memcpy(
                    dest=copy,
                    src=Pointer[UInt8, MutAnyOrigin](
                        unsafe_from_address=Int(addr)
                    ),
                    count=size_of[ArgType](),
                )
                _patch_npu_capture_pointers[ArgType](copy, base, 0, fam_idx)
                result = rebind[ArgPtrType](
                    Pointer[NoneType, MutAnyOrigin](
                        unsafe_from_address=Int(copy)
                    )
                )

    with QaicUnwindGuard() as tripped:
        if tripped:
            # JIT_DEV_ERROR_FATAL: host surfaces this on `synchronize()`.
            return 14

        # `ret_type` is only `AnyType`, so it can't be dropped implicitly;
        # NPU kernels return `None`, which the rebind enforces.
        _ = rebind_var[NoneType](
            _call_with_dynamic_pack_pointers[user_def](make_elem)
        )
    return 0


# ===-----------------------------------------------------------------------===#
# NPU Closure Capture Pointer Walker
# ===-----------------------------------------------------------------------===#
#
# Every device-side closure wrapper has to patch the FAM-slot addresses for
# pointer-like captures back into the device closure blob before invoking the
# closure. A capture is "pointer-like" when its leaf is an `Pointer` or a
# `TileTensor` (whose first field is the data pointer). Captures can be
# arbitrarily nested through plain structs and nested RegisterPassable
# closures (e.g. `foreach`'s RegisterPassable wrapper captures a
# `TileTensor`).
#
# The walk has no depth cap: it stops at pointer-like leaves and bottoms out
# on the finite acyclic by-value field tree, reaching exactly the leaves
# `_serialize_npu_struct` lays out. The count/fill/patch walks have to stay
# slot-for-slot consistent with that serializer, so they recurse the same way.


trait NpuCaptureLeafVisitor(Copyable, Movable):
    """Per-leaf policy for `_walk_npu_capture_leaves`.

    The walker handles the (shared) field traversal and recursion; the
    visitor handles the per-pointer-leaf action (count, fill a FAM slot,
    or patch a device pointer).
    """

    def visit_leaf(mut self, field_off: Int):
        """Called once per pointer-like leaf, at the leaf's byte offset
        (host offset on the host, device offset on the device — set by the
        compile target)."""
        ...


def _npu_walk_skips[T: AnyType]() -> Bool:
    """Returns whether the capture walk skips `T` without looking inside.

    A `Coord` holds only `CoordLike` indices, so it has no pointer leaves,
    and its `Tuple` storage has no field offsets to walk.
    `_PointerNicheStorage` does not reflect either.
    """
    comptime name = reflect[T].base_name()
    return name == "Coord" or name == "_PointerNicheStorage"


def _walk_npu_capture_leaves[
    T: AnyType,
    V: NpuCaptureLeafVisitor,
](mut visitor: V, base_off: Int):
    """Walks struct `T`'s pointer-like capture leaves, invoking `visitor`.

    The single traversal shared by the FAM count, fill, and device-patch
    walks. Visits every `Pointer` / `TileTensor` leaf in field order,
    descending into nested RegisterPassable closures (field-0 captures) and
    plain structs down to the genuine pointer leaves. `field_offset` is
    ambient: the same call resolves to host offsets on the host and device
    offsets on the device, so FAM slot N maps to the same leaf on both sides.

    Parameters:
        T: The struct type to walk.
        V: The leaf-visitor policy.

    Args:
        visitor: The leaf policy; mutated as leaves are visited.
        base_off: Byte offset of `T` within the enclosing buffer/value.
    """
    comptime r = reflect[T]
    comptime if not r.is_struct() or _npu_walk_skips[T]():
        return
    comptime assert r.base_name() != "Tuple", (
        "an NPU closure capture or kernel argument cannot hold a `Tuple`"
        " outside a `Coord`: the walk cannot find pointers inside it"
    )
    comptime for i in range(r.field_count()):
        comptime FieldType = r.field_types()[i]
        comptime rel_off = r.field_offset[index=i]()
        var field_off = base_off + rel_off
        comptime assert not looks_like_deferred_buffer[FieldType](), (
            "a DeferredBuffer must be a kernel parameter; closure captures"
            " are not recorded as deferred-map descriptors"
        )

        comptime if _is_npu_capture_leaf[FieldType]():
            visitor.visit_leaf(field_off)
        elif _npu_walk_skips[FieldType]():
            pass
        elif reflect[FieldType].is_struct():
            # Struct, could be a regular struct or a closure.
            _walk_npu_capture_leaves[FieldType, V](visitor, field_off)
        # else: scalar / opaque — no leaf, no recursion.


@fieldwise_init
struct _NpuLeafCounter(NpuCaptureLeafVisitor):
    var n: Int

    def visit_leaf(mut self, field_off: Int):
        self.n += 1


def _npu_capture_leaf_count[T: AnyType]() -> Int:
    """Number of pointer-like leaves in `T`, each taking its own FAM slot."""
    var visitor = _NpuLeafCounter(0)
    _walk_npu_capture_leaves[T, _NpuLeafCounter](visitor, 0)
    return visitor.n


@fieldwise_init
struct _NpuPointerPatcher(NpuCaptureLeafVisitor):
    """Device-side leaf visitor: write each FAM slot's 32-bit device address
    into the zeroed 4-byte field at the leaf's (device) offset."""

    var blob_base: Pointer[UInt8, MutUnsafeUntrackedOrigin]
    var fam_base: Pointer[UInt64, MutUnsafeUntrackedOrigin]
    var fam_idx: Int

    def visit_leaf(mut self, field_off: Int):
        # FAM slots are 8-byte AicJitPtr words (SDK 1.23); the blob's pointer
        # field is a 4-byte device pointer, so truncate to the low 32 bits.
        self.blob_base.unsafe_offset(field_off).unsafe_bitcast[
            UInt32
        ]()[] = UInt32(
            self.fam_base.unsafe_offset(_npu_fam_word(self.fam_idx))[]
        )
        self.fam_idx += 1


def _patch_npu_capture_pointers[
    T: AnyType,
](
    blob_base: Pointer[UInt8, MutAnyOrigin],
    fam_base: Pointer[UInt64, MutAnyOrigin],
    base_off: Int,
    mut fam_idx: Int,
):
    """Walks struct `T` and patches device-side closure-blob pointer fields.

    Walks every field of struct `T` starting at `base_off` bytes into the
    device closure blob. At each pointer-like leaf (`Pointer` or
    `TileTensor`) the next FAM slot's 32-bit device address is written
    into the corresponding 4-byte field; `fam_idx` is advanced. Non-leaf
    structs (plain structs and nested RegisterPassable closures whose
    first field is the captures sub-struct) are descended into down to the
    genuine pointer leaves. Scalar fields are left as serialized.

    Field-order parity with the host-side count/fill visitors is
    guaranteed by the shared `_walk_npu_capture_leaves`, so FAM slot N
    corresponds to the same leaf pointer on both sides.

    Parameters:
        T: The struct type whose pointer-like fields to patch.

    Args:
        blob_base: Base pointer of the device closure blob.
        fam_base: Base pointer of the FAM `UInt64` array.
        base_off: Byte offset of `T` inside the closure blob.
        fam_idx: In/out FAM slot index. Each pointer-like leaf consumes
            one slot.
    """
    var visitor = _NpuPointerPatcher(
        blob_base.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        fam_base.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        fam_idx,
    )
    _walk_npu_capture_leaves[T, _NpuPointerPatcher](visitor, base_off)
    fam_idx = visitor.fam_idx


def make_npu_wrapper_closure[
    ClosureType: RegisterPassable & def() -> None,
](
    entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
) -> UInt32:
    """Generates a QAIC-compliant device-side wrapper for a zero-parameter closure kernel.

    The closure captures all runtime state it needs. FAM slot 0 holds the
    `NpuGridConfig` buffer used by the QAIC runtime to dispatch threads
    and cores; slot 1 holds the serialized closure struct (scalar
    captures embedded). Subsequent FAM slots hold device addresses for
    pointer/tensor captures, which are patched back into the closure
    before invocation.

    Type-based FAM slot assignment for captures:

    - **Scalar/struct**: embedded in the closure blob, no extra FAM slot.
    - **Pointer**: 1 extra FAM slot. Contains the 32-bit device address,
      which is written directly into the closure's pointer field.
    - **Static TileTensor**: 1 extra FAM slot. Device address written into the
      closure's tensor field (struct is pointer-sized on 32-bit Hexagon).
    - **Dynamic TileTensor**: 1 extra FAM slot. Data address written directly
      into the closure's ptr field; the layout bytes are already inline in the
      closure blob.

    Parameters:
        ClosureType: A `RegisterPassable` callable with no parameters that
            captures all needed state.

    Args:
        entry_config: Unused; present for QAIC signature compliance.
        pointer_array: FAM pointer array. Slot 0 = NpuGridConfig buffer;
            slot 1 = closure blob; slots 2..N = device addresses for
            pointer/tensor captures, in the order they appear in the
            closure's capture list.

    Returns:
        Always returns 0 (success).
    """
    _ = entry_config
    # Copy the closure blob out of JIT local storage (which is not aligned to
    # the closure's required alignment) into a correctly-aligned stack buffer,
    # then patch + execute from the copy.
    comptime _blob_sz = size_of[ClosureType]()
    var _blob_aligned = stack_allocation[
        _blob_sz, UInt8, alignment=align_of[ClosureType]()
    ]()
    unsafe_memcpy(
        dest=_blob_aligned,
        src=npu_get_buffer[UInt8](pointer_array, 1),
        count=_blob_sz,
    )
    var closure_ptr = _blob_aligned.unsafe_bitcast[ClosureType]()
    var base = pointer_array.unsafe_bitcast[UInt64]()
    # Slots 0 and 1 are reserved for grid config and the closure blob;
    # pointer/tensor captures start at slot 2.
    var fam_idx: Int = _npu_capture_base_slot()

    _patch_npu_capture_pointers[ClosureType](
        closure_ptr.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        base,
        0,
        fam_idx,
    )

    with QaicUnwindGuard() as tripped:
        if tripped:
            # JIT_DEV_ERROR_FATAL: host surfaces this on `synchronize()`.
            return 14
        closure_ptr[]()
    return 0


# ===-----------------------------------------------------------------------===#
# compile_info_npu: Auto-wrapping compile_info for NPU kernels
# ===-----------------------------------------------------------------------===#

# The wrapped kernel function type used by all make_npu_wrapper overloads.
comptime _NpuWrappedKernelType = def(
    entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
) thin -> UInt32


# ===-----------------------------------------------------------------------===#
# NPU Barrier Synchronization
# ===-----------------------------------------------------------------------===#


@inline(.always)
def npu_barrier(
    sync_point: MutPointer[qshim.QShimThreadSyncStruct, _],
) -> UInt32:
    """Synchronizes all HVX threads within an NPU core (like GPU barrier()).

    This function synchronizes all threads specified in the sync_point's
    thread_mask. All threads block until all participating threads reach
    this barrier.

    Args:
        sync_point: Pointer to a shared QShimThreadSyncStruct in global memory.
            Must be initialized with thread_mask before first use.

    Returns:
        0 on success, non-zero on error.

    Example:
        ```mojo
        # Global sync point (passed via buffer)
        var sync = npu_get_buffer[QShimThreadSyncStruct](pointer_array, 3)
        sync[].thread_mask = 0x1F  # Sync all 5 threads
        sync[].data = 0

        # In kernel loop:
        npu_barrier(sync)  # All threads sync here
        ```
    """
    var thread_id = UInt32(npu_thread_idx())
    return qshim.qshim_sync_threads(thread_id, sync_point)


# ===-----------------------------------------------------------------------===#
# NPU Thread Context Primitives
# ===-----------------------------------------------------------------------===#
#
# These functions use qshim runtime calls internally, eliminating
# the need for kernels to receive and pass entry_config explicitly.
#
# This enables user-friendly kernel signatures:
#     def my_kernel(input: TileTensor[...], output: TileTensor[...]):
#         var idx = npu_global_idx()  # No entry_config needed!
#         ...
#
# The qshim functions (qshim_get_thread_id, qshim_get_core_id, etc.) are
# external calls to the QAIC runtime that work without parameters - similar
# to how GPU uses LLVM intrinsics for block/thread IDs.


@inline(.always)
def npu_core_idx() -> Int:
    """Returns the NSP core index (equivalent to block_idx.x on GPU).

    This parameterless version uses qshim runtime calls internally,
    allowing use in user-friendly kernel signatures without entry_config.

    Returns:
        The core index (0 to num_cores-1).
    """
    return Int(qshim.qshim_get_core_id())


@inline(.always)
def npu_thread_idx() -> Int:
    """Returns the HVX thread index within the core (equivalent to thread_idx.x on GPU).

    This parameterless version uses qshim runtime calls internally.

    Returns:
        The thread index (0 to num_threads-1).
    """
    return Int(qshim.qshim_get_thread_id())


@inline(.always)
def npu_num_cores() -> Int:
    """Returns the total number of NSP cores (equivalent to grid_dim.x on GPU).

    This parameterless version uses qshim runtime calls internally.

    Returns:
        The number of cores.
    """
    return Int(qshim.qshim_get_num_cores())


@inline(.always)
def npu_num_threads() -> Int:
    """Returns the number of HVX threads per core (equivalent to block_dim.x on GPU).

    This parameterless version uses qshim runtime calls internally.

    Returns:
        The number of threads per core.
    """
    return Int(qshim.qshim_get_num_threads())


@inline(.always)
def npu_global_idx() -> Int:
    """Returns the global worker ID (equivalent to global_idx.x on GPU).

    Computes: core_id * num_threads + thread_id

    This parameterless version uses qshim runtime calls internally,
    allowing use in user-friendly kernel signatures without entry_config.

    Returns:
        The global worker index.
    """
    var core_id = Int(qshim.qshim_get_core_id())
    var thread_id = Int(qshim.qshim_get_thread_id())
    var num_threads = Int(qshim.qshim_get_num_threads())
    return core_id * num_threads + thread_id


@inline(.always)
def npu_num_workers() -> Int:
    """Returns the total number of workers (equivalent to grid_dim.x * block_dim.x on GPU).

    Computes: num_cores * num_threads

    This parameterless version uses qshim runtime calls internally.

    Returns:
        The total number of workers.
    """
    var num_cores = Int(qshim.qshim_get_num_cores())
    var num_threads = Int(qshim.qshim_get_num_threads())
    return num_cores * num_threads


# ===-----------------------------------------------------------------------===#
# GPU-like Aliases for NPU Programming
# ===-----------------------------------------------------------------------===#
#
# These aliases provide familiar GPU naming for developers transitioning from
# GPU to NPU programming. The underlying concepts map as follows:
#
#   GPU block ↔ NPU core (NSP)
#   GPU thread ↔ NPU thread (HVX)
#   GPU grid ↔ NPU cores array
#   GPU block_dim ↔ NPU threads_per_core


@inline(.always)
def npu_block_idx() -> Int:
    """Returns the core index (GPU-like alias for npu_core_idx).

    Parameterless version using qshim runtime calls.

    Returns:
        The core index (0 to num_cores-1).
    """
    return npu_core_idx()


@inline(.always)
def npu_grid_dim() -> Int:
    """Returns the number of cores (GPU-like alias for npu_num_cores).

    Parameterless version using qshim runtime calls.

    Returns:
        The number of cores.
    """
    return npu_num_cores()


@inline(.always)
def npu_block_dim() -> Int:
    """Returns threads per core (GPU-like alias for npu_num_threads).

    Parameterless version using qshim runtime calls.

    Returns:
        The number of threads per core.
    """
    return npu_num_threads()


# ===-----------------------------------------------------------------------===#
# NPU 2D Indexing and Work Range Helpers
# ===-----------------------------------------------------------------------===#
#
# These helpers provide 2D indexing similar to GPU's global_idx.x/y pattern.
# Since NPU only has a linear worker index, 2D coordinates must be computed
# from the linear index and grid dimensions.


@inline(.always)
def npu_global_idx_2d(width: Int) -> Tuple[Int, Int]:
    """Returns 2D global indices (x, y) for 2D grid computations.

    Computes x = worker_id % width, y = worker_id // width, similar to
    GPU's global_idx.x and global_idx.y but computed from linear worker index.

    Note: Unlike GPU where each thread typically processes one element, NPU
    workers usually need to process multiple elements. Use npu_work_range_2d()
    for typical NPU work distribution patterns.

    Args:
        width: The width of the 2D grid (number of columns).

    Returns:
        A tuple (x, y) where x is the column index and y is the row index.

    Example:
        ```mojo
        def my_kernel(input: ..., output: ...):
            var (x, y) = npu_global_idx_2d(WIDTH)
            if x < WIDTH and y < HEIGHT:
                output[y * WIDTH + x] = compute(x, y)
        ```
    """
    return divmod(npu_global_idx(), width)


@inline(.always)
def npu_work_range(total_size: Int) -> Tuple[Int, Int]:
    """Returns the (start, end) range of work for this worker.

    This is the standard NPU work distribution pattern where each worker
    processes a contiguous chunk of elements. The last worker handles
    any remainder.

    Args:
        total_size: Total number of elements to process.

    Returns:
        A tuple (start, end) representing the half-open range [start, end)
        that this worker should process.

    Example:
        ```mojo
        def my_kernel(input: ..., output: ...):
            var (start, end) = npu_work_range(VECTOR_SIZE)
            for i in range(start, end):
                output[i] = input[i] * 2.0
        ```
    """
    var worker_id = Int(npu_global_idx())
    var total_workers = Int(npu_num_workers())

    # Compute chunk size, rounding up to ensure all elements are covered
    var chunk_size = ceildiv(total_size, total_workers)
    var start = worker_id * chunk_size
    var end = min(start + chunk_size, total_size)

    return (start, end)


@inline(.always)
def npu_work_range_2d(width: Int, height: Int) -> Tuple[Int, Int]:
    """Returns the (start, end) range of linear indices for 2D work distribution.

    For 2D grids, this distributes work by linearizing the 2D indices.
    Workers process contiguous chunks of the linearized space.
    Convert linear indices to 2D using: row = idx // width, col = idx % width.

    Args:
        width: The width of the 2D grid (number of columns).
        height: The height of the 2D grid (number of rows).

    Returns:
        A tuple (start, end) of linear indices to process.

    Example:
        ```mojo
        def my_kernel(input: ..., output: ...):
            var (start, end) = npu_work_range_2d(WIDTH, HEIGHT)
            for idx in range(start, end):
                var row, col = divmod(idx, WIDTH)
                output[row, col] = process(input[row, col])
        ```
    """
    return npu_work_range(width * height)


# ===-----------------------------------------------------------------------===#
# NPU Worker Context - Convenient struct for kernel initialization
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct NPUWorkerContext(Copyable, Movable):
    """Convenient container for NPU worker information.

    This struct captures all the commonly needed worker context at kernel
    start, reducing boilerplate code. It provides both linear and optional
    2D indexing.

    Example:
        ```mojo
        def my_kernel(
            entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
            pointer_array: Pointer[AicJitPointerArray, MutAnyOrigin],
        ) -> UInt32:
            var ctx = NPUWorkerContext(entry_config)
            var (start, end) = ctx.work_range(VECTOR_SIZE)

            for i in range(start, end):
                # Process element i
                pass

            return 0
        ```
    """

    var worker_id: Int
    """Global worker ID (0 to total_workers-1)."""

    var total_workers: Int
    """Total number of workers (num_cores * num_threads)."""

    var core_id: Int
    """NSP core ID (0 to num_cores-1)."""

    var thread_id: Int
    """HVX thread ID within core (0 to num_threads-1)."""

    var num_cores: Int
    """Number of NSP cores."""

    var num_threads: Int
    """Number of HVX threads per core."""

    def __init__(
        out self,
        entry_config: Pointer[AicJitEntryPointConfig, MutAnyOrigin],
    ):
        """Initializes worker context from entry_config.

        Args:
            entry_config: The entry_config pointer passed to the kernel.
        """
        var config = entry_config[]
        self.core_id = Int(config.core_id)
        self.thread_id = Int(config.thread_id)
        self.num_cores = Int(config.num_cores)
        self.num_threads = Int(config.num_threads)
        self.worker_id = self.core_id * self.num_threads + self.thread_id
        self.total_workers = self.num_cores * self.num_threads

    def work_range(self, total_size: Int) -> Tuple[Int, Int]:
        """Returns the (start, end) range of work for this worker.

        Args:
            total_size: Total number of elements to process.

        Returns:
            A tuple (start, end) representing the half-open range [start, end).
        """
        var chunk_size = (
            total_size + self.total_workers - 1
        ) // self.total_workers
        var start = self.worker_id * chunk_size
        var end = min(start + chunk_size, total_size)
        return (start, end)


comptime NPU_NUM_THREADS: Int = default_qaic_gpu_info().threads_per_multiprocessor
"""Number of hardware threads per NSP core on the configured accelerator."""


comptime NPU_NUM_CORES: Int = default_qaic_gpu_info().sm_count
"""Number of NSP cores on the configured accelerator."""


comptime NPU_ALL_THREADS: Int = (1 << NPU_NUM_THREADS) - 1
"""Thread bitmask selecting every thread of an NSP core.

Hardware dispatch takes a per-core thread bitmask, not a thread count, so
"all threads" is the low `NPU_NUM_THREADS` bits set (`0x1F` on aic100).
"""


@inline(.nodebug)
def num_threads[target_arch: StaticString = _accelerator_arch()]() -> Int:
    comptime Q_TARGETS = TypeList.Of[QualcommTargetCollection]()

    comptime result = TargetAccelerator.FromArch[target_arch, Q_TARGETS]
    comptime value = result.gpu_info.threads_per_multiprocessor
    return value


@inline(.nodebug)
def nsp_mask(num_cores: Int = npu_num_cores()) -> Int:
    debug_assert(
        num_cores <= NPU_NUM_CORES,
        "nsp_mask: num_cores exceeds the NSP count of this accelerator",
    )
    return (1 << num_cores) - 1


@inline(.nodebug)
def thread_mask[
    target_arch: StaticString = _accelerator_arch(),
]() -> Int:
    return (1 << num_threads[target_arch]()) - 1


@inline(.always)
def compile_info_npu[
    kernel: _NpuWrappedKernelType,
    /,
    *,
    emission_kind: EmissionKind = .object,
    compile_options: StaticString = default_qaic_accelerator().default_compile_options(),
    link_options: StaticString = "",
]() -> CompiledFunctionInfo[
    _NpuWrappedKernelType, kernel, default_qaic_accelerator()
]:
    """Compiles a raw QAIC kernel (no wrapping needed).

    Parameters:
        kernel: A kernel with the raw QAIC signature.
        emission_kind: The output format. Defaults to object code.
        compile_options: Additional compiler flags and options as a string.
        link_options: Additional linker flags and options as a string.

    Returns:
        A CompiledFunctionInfo with the compiled ELF, function name, etc.
    """
    return compile_info[
        kernel,
        emission_kind=emission_kind,
        target=default_qaic_accelerator(),
        compile_options=compile_options,
        link_options=link_options,
    ]()


@inline(.always)
def compile_info_npu[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    user_def: def(*args: *declared_arg_types) thin -> None,
    /,
    *,
    emission_kind: EmissionKind = .object,
    compile_options: StaticString = default_qaic_accelerator().default_compile_options(),
    link_options: StaticString = "",
]() -> CompiledFunctionInfo[
    _NpuWrappedKernelType,
    make_npu_wrapper[user_def],
    default_qaic_accelerator(),
]:
    """Compiles a variadic NPU kernel, auto-wrapping with make_npu_wrapper.

    Accepts kernels with any combination of Pointer, TileTensor,
    and scalar argument types. The compiler infers declared_arg_types
    from the user_def signature.

    Parameters:
        declared_arg_types: The argument types of the user kernel (inferred).
        user_def: The user's kernel function with typed parameters.
        emission_kind: The output format. Defaults to object code.
        compile_options: Additional compiler flags and options as a string.
        link_options: Additional linker flags and options as a comma separated string.

    Returns:
        A CompiledFunctionInfo with the compiled ELF, function name, etc.
    """
    return compile_info_npu[
        make_npu_wrapper[user_def],
        emission_kind=emission_kind,
        compile_options=compile_options,
        link_options=link_options,
    ]()
