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
"""Defines functions for memory manipulations.

You can import these APIs from the `memory` package. For example:

```mojo
from std.memory import unsafe_memcmp
```
"""

from std.bit import byte_swap
from std.math import iota
from std.traits import (
    is_trivially_copyable,
    is_trivially_deinitable,
    is_trivially_movable,
)
from std.sys import _libc as libc
from std.ffi import external_call
from std.sys import (
    align_of,
    codegen_unreachable,
    Endian,
    get_defined_string,
    is_gpu,
    llvm_intrinsic,
    simd_byte_width,
    simd_width_of,
    size_of,
)

from std.algorithm import vectorize
from std.memory.alloc import Layout, alloc, dealloc

# ===-----------------------------------------------------------------------===#
# memcmp
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _memcmp_impl_unconstrained[
    dtype: DType, //
](
    s1: ImmPointer[Scalar[dtype], ...],
    s2: ImmPointer[Scalar[dtype], ...],
    count: Int,
) -> Int:
    for i in range(count):
        var s1i = s1.unsafe_offset(i)[]
        var s2i = s2.unsafe_offset(i)[]
        if s1i != s2i:
            return 1 if s1i > s2i else -1
    return 0


@inline(.always)
def _memcmp_scalar_window[
    word: DType
](s1: ImmPointer[Byte, ...], s2: ImmPointer[Byte, ...], offset: Int) -> Int:
    var a = (
        s1.unsafe_offset(offset)
        .unsafe_bitcast[Scalar[word]]()
        .unsafe_load[alignment=1]()
    )
    var b = (
        s2.unsafe_offset(offset)
        .unsafe_bitcast[Scalar[word]]()
        .unsafe_load[alignment=1]()
    )
    if a == b:
        return 0
    # After a byte swap, the first differing byte is the most significant
    # one, so a single integer comparison orders the windows.
    comptime if Endian.native() != .big:
        a = byte_swap(a)
        b = byte_swap(b)
    return -1 if a < b else 1


@inline(.always)
def _memcmp_vector_window[
    dtype: DType, //, width: Int
](
    s1: ImmPointer[Scalar[dtype], ...],
    s2: ImmPointer[Scalar[dtype], ...],
    offset: Int,
) -> Int:
    var s1i = s1.unsafe_load[width=width](offset)
    var s2i = s2.unsafe_load[width=width](offset)
    var diff = s1i.ne(s2i)
    if any(diff):
        var index = Int(
            diff.select(
                iota[.uint8, width](), SIMD[.uint8, width](255)
            ).reduce_min()
        )
        return -1 if s1i[index] < s2i[index] else 1
    return 0


# The two helpers below compare `count` bytes, at least one window and less
# than two, with one window at each end. When the first window matches, the
# bytes the windows share are equal, so the second window still finds the
# first difference.
@inline(.always)
def _memcmp_scalar_windows[
    word: DType
](s1: ImmPointer[Byte, ...], s2: ImmPointer[Byte, ...], count: Int) -> Int:
    var result = _memcmp_scalar_window[word](s1, s2, 0)
    if result != 0:
        return result
    return _memcmp_scalar_window[word](s1, s2, count - size_of[Scalar[word]]())


@inline(.always)
def _memcmp_vector_windows[
    width: Int
](s1: ImmPointer[Byte, ...], s2: ImmPointer[Byte, ...], count: Int) -> Int:
    var result = _memcmp_vector_window[width](s1, s2, 0)
    if result != 0:
        return result
    return _memcmp_vector_window[width](s1, s2, count - width)


# Compares `4 <= count < limit` bytes with the widest windows that fit.
# Below 16 bytes the windows are plain integers, since a narrow vector costs
# more to search for the differing lane.
@inline(.always)
def _memcmp_short_bytes[
    limit: Int
](s1: ImmPointer[Byte, ...], s2: ImmPointer[Byte, ...], count: Int) -> Int:
    if count < 8:
        return _memcmp_scalar_windows[.uint32](s1, s2, count)
    if count < 16:
        return _memcmp_scalar_windows[.uint64](s1, s2, count)
    comptime assert limit <= 64, "add a window width for wider vectors"
    comptime if limit > 32:
        if count >= 32:
            return _memcmp_vector_windows[32](s1, s2, count)
    comptime if limit > 16:
        return _memcmp_vector_windows[16](s1, s2, count)
    return 0


@inline(.always)
def _memcmp_opt_impl_unconstrained[
    dtype: DType, //
](
    s1: ImmPointer[Scalar[dtype], ...],
    s2: ImmPointer[Scalar[dtype], ...],
    count: Int,
) -> Int:
    comptime simd_width = simd_width_of[dtype]()
    if count < simd_width:
        # The byte path, which strings take, compares 4 or more bytes in
        # windows. It is only measured on CPUs with vectors up to 64 bytes,
        # so GPUs and wider targets such as Hexagon HVX keep the loop.
        comptime if dtype == .uint8 and not is_gpu() and simd_width <= 64:
            if count >= 4:
                return _memcmp_short_bytes[simd_width](
                    s1.unsafe_bitcast[Byte](), s2.unsafe_bitcast[Byte](), count
                )
        for i in range(count):
            var s1i = s1.unsafe_offset(i)[]
            var s2i = s2.unsafe_offset(i)[]
            if s1i != s2i:
                return 1 if s1i > s2i else -1
        return 0

    var last = count - simd_width

    for i in range(0, last, simd_width):
        var result = _memcmp_vector_window[simd_width](s1, s2, i)
        if result != 0:
            return result

    return _memcmp_vector_window[simd_width](s1, s2, last)


@inline(.always)
def _memcmp_impl[
    dtype: DType
](
    s1: ImmPointer[Scalar[dtype], ...],
    s2: ImmPointer[Scalar[dtype], ...],
    count: Int,
) -> Int where dtype.is_integral():
    if __is_run_in_comptime_interpreter:
        return _memcmp_impl_unconstrained(s1, s2, count)
    else:
        return _memcmp_opt_impl_unconstrained(s1, s2, count)


@inline(.always)
def unsafe_memcmp[
    T: AnyType, address_space: AddressSpace
](
    s1: ImmPointer[T, _, address_space=address_space],
    s2: ImmPointer[T, _, address_space=address_space],
    count: Int,
) -> Int:
    """Compares two buffers. Both strings are assumed to be of the same length.

    Parameters:
        T: The element type.
        address_space: The address space of the pointer.

    Args:
        s1: The first buffer address.
        s2: The second buffer address.
        count: The number of elements in the buffers.

    Returns:
        Returns 0 if the bytes strings are identical, 1 if s1 > s2, and -1 if
        s1 < s2. The comparison is performed by the first different byte in the
        byte strings.
    """
    var byte_count = count * size_of[T]()

    comptime if size_of[T]() % size_of[UInt32]() == 0:
        return _memcmp_impl(
            s1.unsafe_bitcast[UInt32](),
            s2.unsafe_bitcast[UInt32](),
            byte_count // size_of[UInt32](),
        )

    return _memcmp_impl(
        s1.unsafe_bitcast[Byte](), s2.unsafe_bitcast[Byte](), byte_count
    )


# ===-----------------------------------------------------------------------===#
# memcpy
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _memcpy_impl(
    dest_data: MutPointer[Byte, ...],
    src_data: ImmPointer[Byte, ...],
    n: Int,
):
    """Copies a memory area.

    Args:
        dest_data: The destination pointer.
        src_data: The source pointer.
        n: The number of bytes to copy.
    """

    def copy[width: Int](offset: Int) {imm}:
        dest_data.unsafe_store(
            offset, src_data.unsafe_load[width=width](offset)
        )

    comptime if is_gpu():
        vectorize[simd_byte_width()](n, copy)

        return

    if n < 5:
        if n == 0:
            return
        dest_data.unsafe_offset(0)[] = src_data.unsafe_offset(0)[]
        dest_data.unsafe_offset(n - 1)[] = src_data.unsafe_offset(n - 1)[]
        if n <= 2:
            return
        dest_data.unsafe_offset(1)[] = src_data.unsafe_offset(1)[]
        dest_data.unsafe_offset(n - 2)[] = src_data.unsafe_offset(n - 2)[]
        return

    if n <= 16:
        if n >= 8:
            var ui64_size = size_of[UInt64]()
            dest_data.unsafe_bitcast[UInt64]().unsafe_store[alignment=1](
                0, src_data.unsafe_bitcast[UInt64]().unsafe_load[alignment=1](0)
            )
            dest_data.unsafe_offset(n - ui64_size).unsafe_bitcast[
                UInt64
            ]().unsafe_store[alignment=1](
                0,
                src_data.unsafe_offset(n - ui64_size)
                .unsafe_bitcast[UInt64]()
                .unsafe_load[alignment=1](0),
            )
            return

        var ui32_size = size_of[UInt32]()
        dest_data.unsafe_bitcast[UInt32]().unsafe_store[alignment=1](
            0, src_data.unsafe_bitcast[UInt32]().unsafe_load[alignment=1](0)
        )
        dest_data.unsafe_offset(n - ui32_size).unsafe_bitcast[
            UInt32
        ]().unsafe_store[alignment=1](
            0,
            src_data.unsafe_offset(n - ui32_size)
            .unsafe_bitcast[UInt32]()
            .unsafe_load[alignment=1](0),
        )
        return

    # TODO (#10566): This branch appears to cause a 12% regression in BERT by
    # slowing down broadcast ops
    # if n <= 32:
    #    alias simd_16xui8_size = 16 * size_of[Int8]()
    #    dest_data.store[width=16](src_data.load[width=16]())
    #    # note that some of these bytes may have already been written by the
    #    # previous simd_store
    #    dest_data.store[width=16](
    #        n - simd_16xui8_size, src_data.load[width=16](n - simd_16xui8_size)
    #    )
    #    return

    # Copy in 32-byte chunks.
    vectorize[32](n, copy)


@inline(.always)
def unsafe_memcpy[
    T: AnyType
](*, dest: MutPointer[T, _], src: Pointer[T, _], count: Int,):
    """Copies `count * size_of[T]()` bytes from src to dest.

    The dest and src memory must **not** overlap. For potentially
    overlapping memory regions, use `unsafe_memmove`.

    Parameters:
        T: The element type.

    Args:
        dest: The destination pointer.
        src: The source pointer.
        count: The number of elements to copy.

    Safety:
        `dest` and `src` must be valid for at least `count * size_of[T]()`
        bytes.
    """
    if count == 0:
        return

    var n = count * size_of[T]()

    var dest_bytes = dest.unsafe_bitcast[Byte]()
    var src_bytes = src.unsafe_bitcast[Byte]()

    if __is_run_in_comptime_interpreter:
        llvm_intrinsic["llvm.memcpy", NoneType](
            dest_bytes, src_bytes, n.__mlir_index__()
        )
    else:
        _memcpy_impl(dest_bytes, src_bytes, n)


# ===-----------------------------------------------------------------------===#
# memmove
# ===-----------------------------------------------------------------------===#


@inline(.always)
def unsafe_memmove[
    T: AnyType
](*, dest: MutPointer[T, _], src: ImmPointer[T, _], count: Int,):
    """Copies `count * size_of[T]()` bytes from src to dest.

    Unlike `unsafe_memcpy`, the memory regions are allowed to overlap.

    Parameters:
        T: The element type.

    Args:
        dest: The destination pointer.
        src: The source pointer.
        count: The number of elements to copy.
    """
    var n = count * size_of[T]()
    # The interpreter cannot evaluate `llvm.memmove`, but it runs
    # `llvm.memcpy` natively. A copy through a temporary buffer takes two
    # calls for any overlap. A chunked copy takes one call per
    # `dest - src` bytes, which is slow for small shifts.
    if __is_run_in_comptime_interpreter:
        if n == 0 or Int(dest) == Int(src):
            return
        var tmp = alloc(Layout[Byte](length=n))
        unsafe_memcpy(
            dest=tmp.unsafe_ptr(), src=src.unsafe_bitcast[Byte](), count=n
        )
        unsafe_memcpy(
            dest=dest.unsafe_bitcast[Byte](), src=tmp.unsafe_ptr(), count=n
        )
        dealloc(tmp^)
    else:
        llvm_intrinsic["llvm.memmove", NoneType](
            # <dest>, <src>, <len>, <isvolatile>
            dest.unsafe_bitcast[Byte](),
            src.unsafe_bitcast[Byte](),
            n,
            False,
        )


# ===-----------------------------------------------------------------------===#
# memset
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def _memset_impl(ptr: MutPointer[Byte, ...], value: Byte, count: Int):
    # On the CPU, `llvm.memset` becomes the libc `memset`, which fills whole
    # vectors for any length. A vector loop of our own leaves scalar stores
    # for the tail and is not recognized as a `memset`. The comptime
    # interpreter cannot evaluate `llvm.memset`, and GPUs keep the vector
    # loop, as `_memcpy_impl` does.
    comptime if not is_gpu():
        if not __is_run_in_comptime_interpreter:
            llvm_intrinsic["llvm.memset", NoneType](ptr, value, count, False)
            return

    def fill[width: Int](offset: Int) {imm}:
        ptr.unsafe_store(offset, SIMD[.uint8, width](value))

    comptime simd_width = simd_width_of[Byte]()
    vectorize[simd_width](count, fill)


@inline(.always)
def unsafe_memset(ptr: MutPointer[...], value: Byte, count: Int):
    """Fills memory with the given value.

    Prefer the safe, bounds-carrying `Span.fill()` (for example,
    `my_span.fill(value)` on a `Span[Byte]`), which works in every address
    space. This raw entry point fills at byte granularity, so unlike
    `Span.fill()` it applies to elements of any type, including types that
    cannot cross an address-space boundary as a value.

    Args:
        ptr: Pointer to the beginning of the memory block to fill.
        value: The value to fill with.
        count: Number of elements to fill (in elements, not bytes).
    """
    _memset_impl(ptr.unsafe_bitcast[Byte](), value, count * size_of[ptr.T]())


# ===-----------------------------------------------------------------------===#
# memset_zero
# ===-----------------------------------------------------------------------===#


@inline(.always)
def unsafe_memset_zero(ptr: MutPointer[...], count: Int):
    """Fills memory with zeros.

    Prefer the safe, bounds-carrying `Span.fill(0)`, which works in every
    address space. This raw entry point fills at byte granularity, so unlike
    `Span.fill()` it applies to elements of any type, including types that
    cannot cross an address-space boundary as a value.

    Args:
        ptr: Pointer to the beginning of the memory block to fill.
        count: Number of elements to fill (in elements, not bytes).
    """
    unsafe_memset(ptr, 0, count)


@inline(.always)
def unsafe_memset_zero[
    dtype: DType, //, *, count: Int
](ptr: MutPointer[Scalar[dtype], ...]):
    """Fills memory with zeros.

    Parameters:
        dtype: The element type.
        count: Number of elements to fill (in elements, not bytes).

    Args:
        ptr: Pointer to the beginning of the memory block to fill.
    """

    comptime if count > 128:
        return unsafe_memset_zero(ptr, count)

    def fill[width: Int](offset: Int) {imm}:
        ptr.unsafe_store(offset, SIMD[dtype, width](0))

    vectorize[simd_width_of[dtype]()](count, fill)


# ===-----------------------------------------------------------------------===#
# malloc
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _malloc[
    T: AnyType,
    /,
](
    size: Int,
    /,
    *,
    alignment: Int = align_of[T](),
    out result: Optional[
        Pointer[T, MutUnsafeUntrackedOrigin, address_space=.generic]
    ],
):
    comptime MlirPointerType = type_of(result).T._mlir_kgen_pointer_type
    var mlir_pointer: MlirPointerType

    comptime if is_gpu():
        comptime enable_gpu_malloc = get_defined_string[
            "ENABLE_GPU_MALLOC", "true"
        ]()
        # no runtime allocation on GPU
        codegen_unreachable[
            enable_gpu_malloc != "true",
            "runtime allocation on GPU not allowed",
        ]()

        mlir_pointer = external_call["malloc", MlirPointerType](size)
    else:
        mlir_pointer = __mlir_op.`pop.aligned_alloc`[_type=MlirPointerType](
            alignment._mlir_value, size._mlir_value
        )

    # SAFETY: Due to the niche optimization, `Optional[Pointer]` is
    # represented exactly as the `MlirPointerType` so we can do a bit-cast.
    result = Pointer(to=mlir_pointer).unsafe_bitcast[type_of(result)]()[]


# ===-----------------------------------------------------------------------===#
# aligned_free
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _free(ptr: MutPointer[...]):
    comptime if is_gpu():
        libc.free(ptr.unsafe_bitcast[NoneType]())
    else:
        __mlir_op.`pop.aligned_free`(ptr._get_kgen_pointer())


@inline(.always)
def _free(ptr: Optional[MutPointer[...]]):
    comptime if is_gpu():
        # SAFETY: `Optional[Pointer]`'s niche layout is identical regardless of
        # pointee type, so reinterpret to the erased type `libc.free` expects.
        libc.free(
            Pointer(to=ptr).unsafe_bitcast[
                Optional[MutPointer[NoneType, MutAnyOrigin]]
            ]()[]
        )
    else:
        comptime KgenPointerType = type_of(ptr).T._mlir_kgen_pointer_type
        # SAFETY: Due to the niche optimization, `Optional[Pointer]` is
        # represented exactly as the `KgenPointerType` so we can do a bit-cast.
        var kgen_pointer = Pointer(to=ptr).unsafe_bitcast[KgenPointerType]()[]
        __mlir_op.`pop.aligned_free`(kgen_pointer)


# ===-----------------------------------------------------------------------===#
# Uninitialized Memory Ops
# ===-----------------------------------------------------------------------===#


@inline(.always)
def unsafe_uninit_move_n[
    T: Movable,
    //,
    *,
    overlapping: Bool,
](*, dest: MutPointer[T, _], src: MutPointer[T, _], count: Int,):
    """Moves `count` values from `src` into memory at `dest`.

    This function transfers ownership of `count` values from the source memory
    to the destination memory. After this call, the source values should be
    treated as uninitialized, and the destination values are valid and
    initialized.

    For types with trivial move constructors, this is optimized to a single
    `unsafe_memcpy` (or `unsafe_memmove` when `overlapping=True`) operation.
    Otherwise, it manually moves each element.

    The destination memory is treated as a raw span of bits to write to. Any
    existing values at `dest` are silently overwritten without being destroyed.
    For types with non-trivial destructors, this can cause memory leaks. Call
    `unsafe_destroy_n()` on the destination region first if it contains
    initialized values that need cleanup. For trivial types like `Int`, this is
    not a concern.

    Parameters:
        T: The type of values to move, which must be `Movable`.
        overlapping: If False, the function assumes `src` and `dest` do not
            overlap and uses `unsafe_memcpy`. If True, the function handles an
            overlap safely, walking the elements back-to-front when `dest` sits
            above `src`.

    Args:
        dest: Pointer to the destination memory region.
        src: Pointer to the source memory region. Must point to initialized
            values.
        count: The number of elements to move.

    Safety:

    - `dest` must point to a valid memory region with space for at least
        `count` elements of type `T`.
    - `src` must point to a valid memory region containing at least `count`
        **initialized** elements of type `T`.
    - If `overlapping=False`, the `src` and `dest` memory regions must **not**
        overlap. Overlapping regions with `overlapping=False` is undefined
        behavior.
    """

    comptime if is_trivially_movable[T]:
        comptime if overlapping:
            unsafe_memmove(dest=dest, src=src, count=count)
        else:
            unsafe_memcpy(dest=dest, src=src, count=count)
    else:
        if overlapping and Int(dest) > Int(src):
            for i in reversed(range(count)):
                dest.unsafe_offset(i).unsafe_write_move_from(
                    src.unsafe_offset(i)
                )
        else:
            for i in range(count):
                dest.unsafe_offset(i).unsafe_write_move_from(
                    src.unsafe_offset(i)
                )


@inline(.always)
def unsafe_uninit_copy_n[
    T: Copyable,
    //,
    *,
    overlapping: Bool,
](*, dest: MutPointer[T, _], src: ImmPointer[T, _], count: Int,):
    """Copies `count` values from `src` into memory at `dest`.

    This function creates copies of `count` values from the source memory in the
    destination memory. After this call, both source and destination values are
    valid and initialized.

    For types with trivial copy constructors, this is optimized to a single
    `unsafe_memcpy` (or `unsafe_memmove` when `overlapping=True`) operation.
    Otherwise, it calls `unsafe_write()` on each element.

    The destination memory is treated as a raw span of bits to write to. Any
    existing values at `dest` are silently overwritten without being destroyed.
    For types with non-trivial destructors, this can cause memory leaks. Call
    `unsafe_destroy_n()` on the destination region first if it contains
    initialized values that need cleanup. For trivial types like `Int`, this is
    not a concern.

    Parameters:
        T: The type of values to copy, which must be `Copyable`.
        overlapping: If False, the function assumes `src` and `dest` do not
            overlap and uses `unsafe_memcpy`. If True, the function handles an
            overlap safely, walking the elements back-to-front when `dest` sits
            above `src`.

    Args:
        dest: Pointer to the destination memory region.
        src: Pointer to the source memory region. Must point to initialized
            values.
        count: The number of elements to copy.

    Safety:

    - `dest` must point to a valid memory region with space for at least
        `count` elements of type `T`.
    - `src` must point to a valid memory region containing at least `count`
        **initialized** elements of type `T`.
    - If `overlapping=False`, the `src` and `dest` memory regions must **not**
        overlap. Overlapping regions with `overlapping=False` is undefined
        behavior.
    """

    comptime if is_trivially_copyable[T]:
        comptime if overlapping:
            unsafe_memmove(dest=dest, src=src, count=count)
        else:
            unsafe_memcpy(dest=dest, src=src, count=count)
    else:
        if overlapping and Int(dest) > Int(src):
            for i in reversed(range(count)):
                dest.unsafe_offset(i).unsafe_write(copy=src.unsafe_offset(i)[])
        else:
            for i in range(count):
                dest.unsafe_offset(i).unsafe_write(copy=src.unsafe_offset(i)[])


@inline(.always)
def unsafe_destroy_n[T: Deinitable](pointer: MutPointer[T, _], count: Int):
    """Destroys `count` initialized values at `pointer`.

    This function runs the destructor for each of the `count` values, leaving
    the memory uninitialized.

    For types with trivial destructors, this is a no-op and generates no code.
    Otherwise, it calls `unsafe_deinit_pointee()` on each element.

    Parameters:
        T: The type of values to destroy, which must be `Deinitable`.

    Args:
        pointer: Pointer to the memory region containing values to destroy.
        count: The number of elements to destroy.

    Safety:

    - `pointer` must point to a valid memory region containing at least `count`
        **initialized** elements of type `T`.
    - After this call, the values at `pointer[0:count]` are uninitialized and
        must not be read or destroyed again until re-initialized.
    """

    comptime if is_trivially_deinitable[T]:
        # Trivial destructors don't need to be called!
        pass
    else:
        for i in range(count):
            pointer.unsafe_offset(i).unsafe_deinit_pointee()


# ===-----------------------------------------------------------------------===#
# Ownership Ops
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def unsafe_forget_deinit[T: AnyType](var value: T):
    """Takes ownership of a value and ends its lifetime without running any
    deinitializer.

    This is a low-level operation, and should not be used unless necessary.
    Consider if refactoring to avoid needing this function would be more
    appropriate.

    Note: Take care to use `^` to transfer when passing `ImplicitlyCopyable`
    values to `unsafe_forget_deinit()`, to avoid forgetting a copy instead of
    the original value.

    Parameters:
        T: The type of the value to discard without running a deinitializer.

    Args:
        value: The value to discard without running a deinitializer.

    Safety:

    - If `T` is `Deinitable`, its `__deinit__()` does not run, so any memory
        or other resource that the value owns leaks.
    - If `T` is not `Deinitable`, none of its named deinitializers run. Such
        a type relies on one of them to keep its invariants, for example to
        release a lock or to commit or roll back a transaction. The caller
        must uphold those invariants itself.

    Example:

    ```mojo
    from std.memory import unsafe_forget_deinit

    @fieldwise_init
    struct Noisy:
        def __deinit__(deinit self):
            print("@ Noisy.__deinit__: Noisy is being deleted!")

    def main():
        var noisy = Noisy()

        # No deletion message is printed
        unsafe_forget_deinit(noisy^)
    ```

    This will skip the destructor for the "root" `value` object and all of
    its fields, recursively. Example:

    ```mojo
    from std.memory import unsafe_forget_deinit

    @fieldwise_init
    struct Parent:
        var child: Child

        def __deinit__(deinit self):
            print("@ Parent.__deinit__")

    @fieldwise_init
    struct Child(Movable):
        def __deinit__(deinit self):
            print("@ Child.__deinit__")

    def main():
        var parent = Parent(Child())

        # Neither Parent.__deinit__ nor Child.__deinit__ is called.
        unsafe_forget_deinit(parent^)
    ```
    """
    __mlir_op.`lit.ownership.mark_destroyed`(__get_mvalue_as_litref(value))


@deprecated(use=unsafe_forget_deinit)
@inline(.nodebug)
def forget_deinit[T: AnyType](var value: T):
    """Deprecated: The former name of `unsafe_forget_deinit()`.

    Parameters:
        T: The type of the value to discard without running a deinitializer.

    Args:
        value: The value to discard without running a deinitializer.
    """
    __mlir_op.`lit.ownership.mark_destroyed`(__get_mvalue_as_litref(value))
