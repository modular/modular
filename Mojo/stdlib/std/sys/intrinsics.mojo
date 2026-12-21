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
"""Defines intrinsics.

You can import these APIs from the `sys` package. For example:

```mojo
from std.sys import PrefetchLocality
```
"""

import std.math
from std.collections.string.string_span import _get_kgen_string
from std.memory._poison import _check_not_poison_masked
from std.sys.info import is_gpu
from std.traits import is_trivially_copyable, is_trivially_deinitable
from std._plugin import CurrentPlugin


from .info import size_of


# ===-----------------------------------------------------------------------===#
# llvm_intrinsic
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def llvm_intrinsic[
    intrin: StaticString,
    ReturnType: RegisterPassable,
    *Ts: AnyType,
    has_side_effect: Bool = True,
](*args: *Ts) -> ReturnType:
    """Calls an LLVM intrinsic with the name `intrin` and return type
    `ReturnType`.

    Parameters:
        intrin: The name of the llvm intrinsic.
        ReturnType: The return type of the intrinsic.
        Ts: The argument types for the function.
        has_side_effect: If `True` the intrinsic will have side effects,
            otherwise its pure.

    Args:
        args: The arguments to the function.

    Returns:
        The result of calling the llvm intrinsic with no arguments.
    """

    var loaded_pack = args.get_loaded_kgen_pack()

    comptime intrin_kgen_string = _get_kgen_string[intrin]()

    comptime if ReturnType == NoneType:
        __mlir_op.`pop.call_llvm_intrinsic`[
            intrin=intrin_kgen_string,
            _type=None,
            hasSideEffects=has_side_effect.__mlir_i1__(),
            expandPackOperandIdx=__mlir_attr.`0 : index`,
        ](loaded_pack)
        return rebind_var[ReturnType](None)

    else:
        return __mlir_op.`pop.call_llvm_intrinsic`[
            intrin=intrin_kgen_string,
            _type=ReturnType,
            hasSideEffects=has_side_effect.__mlir_i1__(),
            expandPackOperandIdx=__mlir_attr.`0 : index`,
        ](loaded_pack)


# ===-----------------------------------------------------------------------===#
# _gather
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def gather[
    dtype: DType,
    size: SIMDLength,
    //,
    *,
    invariant: Bool = False,
    alignment: Int = 0,
](
    var base: SIMD[.int, size],
    mask: SIMD[.bool, size],
    passthrough: SIMD[dtype, size],
) -> SIMD[dtype, size]:
    """Reads scalar values from a SIMD vector, and gathers them into one vector.

    The gather function reads scalar values from a SIMD vector of memory
    locations and gathers them into one vector. The memory locations are
    provided in the vector of pointers `base` as addresses. The memory is
    accessed according to the provided mask. The mask holds a bit for each
    vector lane, and is used to prevent memory accesses to the masked-off
    lanes. The masked-off lanes in the result vector are taken from the
    corresponding lanes of the `passthrough` operand.

    In general, for some vector of pointers `base`, mask `mask`, and passthrough
    `passthrough` a call of the form:

    ```text
    from std.sys.intrinsics import gather

    result = gather(base, mask, passthrough)
    ```

    is equivalent to the following sequence of scalar loads in C++:

    ```cpp
    for (int i = 0; i < N; i++)
      result[i] = mask[i] ? *base[i] : passthrough[i];
    ```

    Parameters:
      dtype: DType of the return SIMD buffer.
      size: Size of the return SIMD buffer.
      invariant: Whether the memory is load invariant.
      alignment: The alignment of the source addresses. Must be 0 or a power
        of two constant integer value.

    Args:
      base: The vector containing memory addresses that gather will access.
      mask: A binary vector which prevents memory access to certain lanes of
        the base vector.
      passthrough: In the result vector, the masked-off lanes are replaced
        with the passthrough vector.

    Returns:
      A SIMD[dtype, size] containing the result of the gather operation.
    """

    comptime if size == 1:
        return Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(base[0])
        ).unsafe_load[invariant=invariant]() if mask else SIMD[dtype, size](
            passthrough[0]
        )

    comptime if is_gpu() and invariant:
        var result = SIMD[dtype, size]()

        comptime for i in range(size):
            result[i] = Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(base[i])
            ).unsafe_load[invariant=invariant]() if mask[i] else Scalar[dtype](
                passthrough[i]
            )
        return result

    var result = llvm_intrinsic[
        "llvm.masked.gather",
        SIMD[dtype, size]._mlir_type,
    ](
        Pointer(to=base).unsafe_bitcast[
            __mlir_type[`!kgen.simd<`, size._mlir_value, `, address>`],
        ]()[],
        Int32(alignment),
        mask,
        passthrough,
    )
    _ = base
    var loaded = SIMD[dtype, size](mlir_value=result)
    comptime if dtype.is_floating_point():
        _check_not_poison_masked[dtype, size](loaded, mask)
    return loaded


# ===-----------------------------------------------------------------------===#
# _scatter
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def scatter[
    dtype: DType,
    size: SIMDLength,
    //,
    alignment: Int = 0,
](
    value: SIMD[dtype, size],
    var base: SIMD[.int, size],
    mask: SIMD[.bool, size],
):
    """Takes scalar values from a SIMD vector and `scatters` them into a
    vector of pointers.

    The scatter operation stores scalar values from a SIMD vector of memory
    locations and scatters them into a vector of pointers. The memory locations
    are provided in the vector of pointers `base` as addresses. The memory is
    stored according to the provided mask. The mask holds a bit for each vector
    lane, and is used to prevent memory accesses to the masked-off lanes.

    The `value` operand is a vector value to be written to memory. The `base`
    operand is a vector of pointers, pointing to where the value elements
    should be stored. It has the same underlying type as the value operand. The
    `mask` operand, mask, is a vector of boolean values. The types of the
    `mask` and the `value` operand must have the same number of vector
    elements.

    Scatter with overlapping addresses is guaranteed to be ordered from
    least-significant to most-significant element.

    In general, for some vector `value`, vector of pointers `base`, and mask
    `mask` a call of the form:

    ```text
    from std.sys.intrinsics import scatter

    scatter(value, base, mask)
    ```

    is equivalent to the following sequence of scalar stores in C++:

    ```cpp
    for (int i = 0; i < N; i++)
      if (mask[i])
        base[i] = value[i];
    ```

    Parameters:
      dtype: DType of `value`, the result SIMD buffer.
      size: Size of `value`, the result SIMD buffer.
      alignment: The alignment of the source addresses. Must be 0 or a power
        of two constant integer value.

    Args:
      value: The vector that will contain the result of the scatter operation.
      base: The vector containing memory addresses that scatter will access.
      mask: A binary vector which prevents memory access to certain lanes of
        the base vector.
    """

    comptime if size == 1:
        if mask:
            var ptr = Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(base[0])
            )
            ptr.unsafe_store(value[0])
        return
    llvm_intrinsic["llvm.masked.scatter", NoneType](
        value,
        Pointer(to=base).unsafe_bitcast[
            __mlir_type[`!kgen.simd<`, size._mlir_value, `, address>`],
        ]()[],
        Int32(alignment),
        mask,
    )
    _ = base


# ===-----------------------------------------------------------------------===#
# prefetch
# ===-----------------------------------------------------------------------===#


comptime _PrefetchPluginHookFnType[address_space: AddressSpace] = def(
    Pointer[NoneType, ImmUnsafeUntrackedOrigin, address_space=address_space]
) thin -> None
"""Plugin-hook signature for `PluginHooks.prefetch_fn`; keep in sync with `prefetch`."""


struct PrefetchLocality(TrivialRegisterPassable):
    """The prefetch locality.

    The locality, rw, and cache type correspond to LLVM prefetch intrinsic's
    inputs (see
    [LLVM prefetch locality](https://llvm.org/docs/LangRef.html#llvm-prefetch-intrinsic))
    """

    var value: Int32
    """The prefetch locality to use. It should be a value in [0, 3]."""
    comptime none = PrefetchLocality(0)
    """No locality."""
    comptime low = PrefetchLocality(1)
    """Low locality."""
    comptime medium = PrefetchLocality(2)
    """Medium locality."""
    comptime high = PrefetchLocality(3)
    """Extremely local locality (keep in cache)."""

    @deprecated(use=none)
    comptime NONE = Self.none
    """Deprecated: The former name of `none`."""

    @deprecated(use=low)
    comptime LOW = Self.low
    """Deprecated: The former name of `low`."""

    @deprecated(use=medium)
    comptime MEDIUM = Self.medium
    """Deprecated: The former name of `medium`."""

    @deprecated(use=high)
    comptime HIGH = Self.high
    """Deprecated: The former name of `high`."""

    @inline(.nodebug)
    def __init__(out self, value: Int):
        """Constructs a prefetch locality option.

        Args:
            value: An integer value representing the locality. Should be a value
                   in the range `[0, 3]`.
        """
        self.value = Int32(value)


struct PrefetchRW(TrivialRegisterPassable):
    """Prefetch read or write."""

    var value: Int32
    """The read-write prefetch. It should be in [0, 1]."""
    comptime read = PrefetchRW(0)
    """Read prefetch."""
    comptime write = PrefetchRW(1)
    """Write prefetch."""

    @deprecated(use=read)
    comptime READ = Self.read
    """Deprecated: The former name of `read`."""

    @deprecated(use=write)
    comptime WRITE = Self.write
    """Deprecated: The former name of `write`."""

    @inline(.nodebug)
    def __init__(out self, value: Int):
        """Constructs a prefetch read-write option.

        Args:
            value: An integer value representing the prefetch read-write option
                   to be used. Should be a value in the range `[0, 1]`.
        """
        self.value = Int32(value)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        """Checks if two prefetch read-write options are equal.

        Args:
            other: The option to compare with.

        Returns:
            True if the two prefetch read-write options are equal and False otherwise.
        """
        return self.value == other.value


# LLVM prefetch cache type
struct PrefetchCache(TrivialRegisterPassable):
    """Prefetch cache type."""

    var value: Int32
    """The cache prefetch. It should be in [0, 1]."""
    comptime instruction = PrefetchCache(0)
    """The instruction prefetching option."""
    comptime data = PrefetchCache(1)
    """The data prefetching option."""

    @deprecated(use=instruction)
    comptime INSTRUCTION = Self.instruction
    """Deprecated: The former name of `instruction`."""

    @deprecated(use=data)
    comptime DATA = Self.data
    """Deprecated: The former name of `data`."""

    @inline(.nodebug)
    def __init__(out self, value: Int):
        """Constructs a prefetch option.

        Args:
            value: An integer value representing the prefetch cache option to be
                   used. Should be a value in the range `[0, 1]`.
        """
        self.value = Int32(value)


struct PrefetchOptions(Defaultable, TrivialRegisterPassable):
    """Collection of configuration parameters for a prefetch intrinsic call.

    The op configuration follows similar interface as LLVM intrinsic prefetch
    op, with a "locality" attribute that specifies the level of temporal locality
    in the application, that is, how soon would the same data be visited again.
    Possible locality values are: `NONE`, `LOW`, `MEDIUM`, and `HIGH`.

    The op also takes a "cache tag" attribute giving hints on how the
    prefetched data will be used. Possible tags are: `ReadICache`, `ReadDCache`
    and `WriteDCache`.

    Note: the actual behavior of the prefetch op and concrete interpretation of
    these attributes are target-dependent.
    """

    var rw: PrefetchRW
    """Indicates prefetching for read or write."""
    var locality: PrefetchLocality
    """Indicates locality level."""
    var cache: PrefetchCache
    """Indicates i-cache or d-cache prefetching."""

    @inline(.nodebug)
    def __init__(out self):
        """Constructs an instance of PrefetchOptions with default params."""
        self.rw = .read
        self.locality = .high
        self.cache = .data

    @inline(.nodebug)
    def for_read(self) -> Self:
        """
        Sets the prefetch purpose to read.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.rw = .read
        return updated

    @inline(.nodebug)
    def for_write(self) -> Self:
        """
        Sets the prefetch purpose to write.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.rw = .write
        return updated

    @inline(.nodebug)
    def no_locality(self) -> Self:
        """
        Sets the prefetch locality to none.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.locality = .none
        return updated

    @inline(.nodebug)
    def low_locality(self) -> Self:
        """
        Sets the prefetch locality to low.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.locality = .low
        return updated

    @inline(.nodebug)
    def medium_locality(self) -> Self:
        """
        Sets the prefetch locality to medium.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.locality = .medium
        return updated

    @inline(.nodebug)
    def high_locality(self) -> Self:
        """
        Sets the prefetch locality to high.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.locality = .high
        return updated

    @inline(.nodebug)
    def to_data_cache(self) -> Self:
        """
        Sets the prefetch target to data cache.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.cache = .data
        return updated

    @inline(.nodebug)
    def to_instruction_cache(self) -> Self:
        """
        Sets the prefetch target to instruction cache.

        Returns:
            The updated prefetch parameter.
        """
        var updated = self
        updated.cache = .instruction
        return updated


@inline(.nodebug)
def prefetch[
    dtype: DType, //, params: PrefetchOptions = PrefetchOptions()
](addr: Pointer[Scalar[dtype], ...]):
    """Prefetches an instruction or data into cache before it is used.

    The prefetch function provides prefetching hints for the target
    to prefetch instruction or data into cache before they are used.

    Parameters:
      dtype: The DType of value stored in addr.
      params: Configuration options for the prefect intrinsic.

    Args:
      addr: The data pointer to prefetch.
    """

    comptime assert (
        params.rw == .read or type_of(addr).mut == True
    ), "prefetch pointer mutability must match the prefetch read-write option"

    comptime if case .some(_prefetch) = CurrentPlugin.prefetch_fn[
        type_of(addr).address_space, params
    ]:
        _prefetch(
            addr.unsafe_bitcast[NoneType]()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
    else:
        llvm_intrinsic["llvm.prefetch", NoneType](
            addr.unsafe_bitcast[NoneType](),
            params.rw.value,
            params.locality.value,
            params.cache.value,
        )


# ===-----------------------------------------------------------------------===#
# masked load
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def masked_load[
    dtype: DType,
    //,
    size: SIMDLength,
    alignment: Int = 1,
](
    addr: ImmPointer[Scalar[dtype], ...],
    mask: SIMD[.bool, size],
    passthrough: SIMD[dtype, size],
) -> SIMD[dtype, size]:
    """Loads data from memory and return it, replacing masked lanes with values
    from the passthrough vector.

    Parameters:
      dtype: DType of the return SIMD buffer.
      size: Size of the return SIMD buffer.
      alignment: The alignment of the destination locations. Must be 0 or a
        power of two constant integer value. Default is 1.

    Args:
      addr: The base pointer for the load.
      mask: A binary vector which prevents memory access to certain lanes of
        the memory stored at addr.
      passthrough: In the result vector, the masked-off lanes are replaced
        with the passthrough vector.

    Returns:
      The loaded memory stored in a vector of type SIMD[dtype, size].
    """
    comptime if size == 1:
        return addr.unsafe_load() if mask else SIMD[dtype, size](passthrough[0])

    var result = llvm_intrinsic["llvm.masked.load", SIMD[dtype, size]](
        addr.unsafe_bitcast[NoneType](),
        Int32(alignment),
        mask,
        passthrough,
    )
    comptime if dtype.is_floating_point():
        _check_not_poison_masked[dtype, size](result, mask)
    return result


# ===-----------------------------------------------------------------------===#
# masked store
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def masked_store[
    size: SIMDLength,
    alignment: Int = 1,
](
    value: SIMD,
    addr: MutPointer[Scalar[value.dtype], ...],
    mask: SIMD[.bool, size],
):
    """Stores a value at a memory location, skipping masked lanes.

    Parameters:
      size: Size of `value`, the data to store.
      alignment: The alignment of the destination locations. Must be 0 or a
        power of two constant integer value. Default is 1.

    Args:
      value: The vector containing data to store.
      addr: A vector of memory location to store data at.
      mask: A binary vector which prevents memory access to certain lanes of
        `value`.
    """
    comptime if size == 1:
        if mask:
            addr.unsafe_store(value[0])
        return

    llvm_intrinsic["llvm.masked.store", NoneType](
        value,
        addr.unsafe_bitcast[NoneType](),
        Int32(alignment),
        mask,
    )


# ===-----------------------------------------------------------------------===#
# compressed store
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def compressed_store[
    dtype: DType, size: SIMDLength
](
    value: SIMD[dtype, size],
    addr: MutPointer[Scalar[dtype], ...],
    mask: SIMD[.bool, size],
):
    """Compresses the lanes of `value`, skipping `mask` lanes, and stores
    at `addr`.

    Parameters:
      dtype: DType of `value`, the value to store.
      size: Size of `value`, the value to store.

    Args:
      value: The vector containing data to store.
      addr: The memory location to store the compressed data.
      mask: A binary vector which prevents memory access to certain lanes of
        `value`.
    """
    comptime if size == 1:
        if mask:
            addr.unsafe_store(value[0])
        return

    llvm_intrinsic["llvm.masked.compressstore", NoneType](
        value,
        addr.unsafe_bitcast[NoneType](),
        mask,
    )


# ===-----------------------------------------------------------------------===#
# strided load
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def strided_load[
    dtype: DType, //, simd_width: SIMDLength, *, invariant: Bool = False
](
    addr: ImmPointer[Scalar[dtype], ...],
    stride: Int,
    mask: SIMD[.bool, simd_width] = SIMD[.bool, simd_width](fill=True),
) -> SIMD[dtype, simd_width]:
    """Loads values from addr according to a specific stride.

    Parameters:
      dtype: DType of `value`, the value to store.
      simd_width: The width of the SIMD vectors.
      invariant: Whether the memory is load invariant.

    Args:
      addr: The memory location to load data from.
      stride: How many lanes to skip before loading again.
      mask: A binary vector which prevents memory access to certain lanes of
        `value`.

    Returns:
      A vector containing the loaded data.
    """
    comptime if simd_width == 1:
        return addr.unsafe_load[invariant=invariant]() if mask else Scalar[
            dtype
        ]()

    comptime if not CurrentPlugin.has_generic_address_space or (
        type_of(addr).address_space != .generic
        and type_of(addr).address_space != .global
    ):
        # The `gather` path below rebuilds lane pointers from `Int(addr)`,
        # which loses the address space, so load through `addr` instead.
        var result = SIMD[dtype, simd_width]()
        comptime for i in range(simd_width):
            if mask[i]:
                result[i] = addr.unsafe_offset(i * stride).unsafe_load[
                    invariant=invariant
                ]()
        return result

    var offset = (
        SIMD[.int, simd_width](Int(addr))
        + SIMD[.int, simd_width](stride * size_of[dtype]())
        * std.math.iota[.int, simd_width]()
    )
    var passthrough = SIMD[dtype, simd_width]()
    return gather[invariant=invariant](offset, mask, passthrough)


# ===-----------------------------------------------------------------------===#
# strided store
# ===-----------------------------------------------------------------------===#


@inline(.nodebug)
def strided_store[
    dtype: DType, //, simd_width: SIMDLength
](
    value: SIMD[dtype, simd_width],
    addr: MutPointer[Scalar[dtype], ...],
    stride: Int,
    mask: SIMD[.bool, simd_width] = SIMD[.bool, simd_width](fill=True),
):
    """Stores values to addr according to a specific stride.

    Parameters:
      dtype: DType of `value`, the value to store.
      simd_width: The width of the SIMD vectors.

    Args:
      value: The values to store.
      addr: The location to store values at.
      stride: How many lanes to skip before storing again.
      mask: A binary vector which prevents memory access to certain lanes of
        `value`.
    """
    comptime if simd_width == 1:
        if mask:
            addr.unsafe_store(value[0])
        return

    comptime if not CurrentPlugin.has_generic_address_space or (
        type_of(addr).address_space != .generic
        and type_of(addr).address_space != .global
    ):
        # The `scatter` path below rebuilds lane pointers from `Int(addr)`,
        # which loses the address space, so store through `addr` instead.
        comptime for i in range(simd_width):
            if mask[i]:
                addr.unsafe_offset(i * stride).unsafe_store(value[i])
        return

    var offset = (
        SIMD[.int, simd_width](Int(addr))
        + SIMD[.int, simd_width](stride * size_of[dtype]())
        * std.math.iota[.int, simd_width]()
    )
    scatter(value, offset, mask)


# ===----------------------------------------------------------------------=== #
# Transitional type used for llvm_intrinsic
# ===----------------------------------------------------------------------=== #


comptime _is_trivial_register_value[
    T: ImplicitlyCopyable & Deinitable & RegisterPassable
] = is_trivially_copyable[T] and is_trivially_deinitable[T]


@__transparent_wrapper
struct _RegisterPackType[
    *Ts: ImplicitlyCopyable & Deinitable & RegisterPassable
](TrivialRegisterPassable) where Ts.all[_is_trivial_register_value]():
    comptime _mlir_type = __mlir_type[`!kgen.struct<`, ~Self.Ts.values, `>`]

    var _mlir_value: Self._mlir_type

    @inline(.nodebug)
    def __getitem_param__[i: Int](self) -> Self.Ts[i]:
        """Gets the element.

        Parameters:
            i: The element index.

        Returns:
            The tuple element at the requested index.
        """
        return __mlir_op.`kgen.struct.extract`[
            indices=__mlir_attr[`[`, i.__mlir_index__(), `]`]
        ](self._mlir_value)


# ===----------------------------------------------------------------------=== #
# expect
# ===----------------------------------------------------------------------=== #


@inline(.nodebug)
def expect[
    T: ImplicitlyCopyable & Deinitable & RegisterPassable, //, expected_val: T
](val: T) -> T where _is_trivial_register_value[T]:
    """Provides information about expected (the most probable) value of `val`,
    which can be used by optimizers.

    Parameters:
        T: The type of the input value.
        expected_val: The expected value of `val`.

    Args:
        val: The input value.

    Returns:
        The input value.

    Notes:
        Only works with integer/boolean types.
    """
    if __is_run_in_comptime_interpreter:
        return val
    return llvm_intrinsic["llvm.expect", T, has_side_effect=False](
        val, expected_val
    )


# ===----------------------------------------------------------------------=== #
# likely
# ===----------------------------------------------------------------------=== #


@inline(.nodebug)
def likely(val: Bool) -> Bool:
    """Provides information that the most probable value of `val` is going to be
    `True`. This information can be used by optimizers.

    Args:
        val: The input value which is likely to be `True` most of the time.

    Returns:
        The input value.
    """
    return expect[True](val)


# ===----------------------------------------------------------------------=== #
# unlikely
# ===----------------------------------------------------------------------=== #


@inline(.nodebug)
def unlikely(val: Bool) -> Bool:
    """Provides information that the most probable value of `val` is going to be
    `False`. This information can be used by optimizers.

    Args:
        val: The input value which is likely to be `False` most of the time.

    Returns:
        The input value.
    """
    return expect[False](val)


# ===----------------------------------------------------------------------=== #
# assume
# ===----------------------------------------------------------------------=== #


@inline(.nodebug)
def assume(val: Bool):
    """Signals to the optimizer that the condition is always true. This allows
    the optimizer to optimize the code.

    Args:
      val: The input value which is assumed to be `True`.
    """
    if __is_run_in_comptime_interpreter:
        return
    llvm_intrinsic["llvm.assume", NoneType](val)
