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
"""On-demand mapping of kernel buffer arguments into an NSP's address window.

A pointer kernel argument is mapped by the runtime for the whole life of the
command buffer, so the sum of a dispatch's pointer arguments must fit one
NSP's 32-bit window. A `DeferredBuffer` argument is passed unmapped instead:
the kernel maps the regions it needs, when it needs them, and releases each
one before mapping the next.

- `DeferredBuffer.map` returns a single-thread `MappedSpan` that unmaps on
  destruction. Views taken from it carry its origin, so the mapping outlives
  every use and a use after an explicit `unmap` fails to compile.
- `core_map` maps one region shared by a group of threads on the same NSP.
  Its scope is an explicit `with` block rather than a destructor, because the
  release is a barrier and an implicit barrier deadlocks divergent threads.

Example:

    ```mojo
    def kernel(weights: DeferredBuffer[DType.float16]):
        for layer in range(num_layers):
            var w = weights.map(
                UInt64(layer) * layer_elems, layer_elems
            )
            use(w.unsafe_ptr())
            # `w` is unmapped here, after its last use.
    ```
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.collections import Span
from std.collections.string.string_span import _get_kgen_string
from std.memory import MutOpaquePointer
from std.os import abort
from std.sys import size_of

from .qshim import LOG_MASK_ERROR, qshim_log, qshim_mmap, qshim_unmap
from .sync import _sync_threads
from .target import hvx_mask, npu_thread_idx


struct DeferredBuffer[dtype: DType](
    DevicePassable, Sized, TrivialRegisterPassable
):
    """A kernel argument whose buffer the runtime does not map.

    Built on the host from a device pointer and element count, and passed to
    `enqueue_function` like a pointer. The dispatch carries the buffer as a
    deferred-map descriptor, so it consumes no address window until the
    kernel maps a region of it. There is no pointer accessor: the only way to
    reach the data is `map` or `core_map`.

    The fields are 32-bit words, so the host bytes are the device bytes.
    Words 0-1 hold the device pointer on the host (the runtime reads it from
    the first 8 bytes of the argument); before the kernel runs, word 0 is
    overwritten with the runtime's buffer handle and word 1 with 0.

    Parameters:
        dtype: The element type of the buffer.
    """

    comptime device_type = Self
    """The device layout is the host layout: four 32-bit words."""

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        """Encodes the struct to the device by a bit-copy of its words."""
        encoder.encode(self, target)

    var _handle_lo: UInt32
    var _handle_hi: UInt32
    var _count_lo: UInt32
    var _count_hi: UInt32

    def __init__(
        out self,
        *,
        unsafe_device_ptr: Pointer[Scalar[Self.dtype], _],
        count: Int,
    ):
        """Wraps a region of a device allocation for deferred mapping.

        Args:
            unsafe_device_ptr: A pointer into a device allocation, such as
                `DeviceBuffer.unsafe_ptr()` or a graph op's buffer. Map
                offsets count from it.
            count: Number of elements the kernel may map, at most the
                elements from `unsafe_device_ptr` to the end of the
                allocation.
        """
        var addr = UInt64(Int(unsafe_device_ptr))
        self._handle_lo = UInt32(addr)
        self._handle_hi = UInt32(addr >> 32)
        var n = UInt64(count)
        self._count_lo = UInt32(n)
        self._count_hi = UInt32(n >> 32)

    @staticmethod
    def with_count64(
        unsafe_device_ptr: Pointer[Scalar[Self.dtype], _], count: UInt64
    ) -> Self:
        """Wraps a region whose element count may pass 2^31.

        The `count` argument of `__init__` is a device `Int`, 32 bits wide.

        Args:
            unsafe_device_ptr: A pointer into a device allocation.
            count: Number of elements the kernel may map.

        Returns:
            The deferred buffer.
        """
        var buf = Self(unsafe_device_ptr=unsafe_device_ptr, count=0)
        buf._count_lo = UInt32(count)
        buf._count_hi = UInt32(count >> 32)
        return buf

    def __len__(self) -> Int:
        """Returns the number of mappable elements.

        On the device `Int` is 32 bits, so the count holds only below 2^31
        elements.

        Returns:
            The element count.
        """
        return Int(self.count64())

    def count64(self) -> UInt64:
        """Returns the number of mappable elements as a full 64-bit count.

        Returns:
            The element count.
        """
        return (UInt64(self._count_hi) << 32) | UInt64(self._count_lo)

    def _handle_ptr(self) -> Pointer[UInt8, MutAnyOrigin]:
        return Pointer[UInt8, MutAnyOrigin](
            unsafe_from_address=Int(self._handle_lo)
        )

    def map(self, offset: UInt64, count: Int) -> MappedSpan[Self.dtype]:
        """Maps `count` elements starting at element `offset`.

        Aborts the kernel if the runtime cannot map the region: a count of
        zero, one past the buffer's end, or one whose bytes do not fit the
        map size, or a full NSP window. The offset is a full 64-bit element
        count, so a buffer larger than 2^32 elements maps the right region
        past that point. A count past the device `Int` range is refused
        rather than read as its `UInt32` bit pattern.

        Args:
            offset: First element to map.
            count: Number of elements to map.

        Returns:
            A span that owns the mapping and releases it on destruction.
        """
        return MappedSpan[Self.dtype](
            unsafe_mapped=_map_or_null[Self.dtype](
                self, offset, count
            ).or_abort(),
            count=count,
        )

    def unsafe_map(
        self, offset: UInt64, count: Int
    ) -> Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]:
        """Maps `count` elements starting at element `offset`, unmanaged.

        Like `map`, aborts the kernel if the runtime cannot map the region,
        but returns the mapped region's start instead of a span that owns
        the mapping: the caller must unmap the returned pointer exactly
        once, with `unsafe_unmap`. A caller that holds a fixed table of
        slots keeps several regions mapped at once and releases each one in
        an order of its own.

        Args:
            offset: First element to map.
            count: Number of elements to map.

        Returns:
            The start of the mapped region.
        """
        return _map_or_null[Self.dtype](self, offset, count).or_abort()


def unsafe_unmap[
    dtype: DType
](va: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin]):
    """Unmaps a region `DeferredBuffer.unsafe_map` returned.

    Unmap each address exactly once.

    Args:
        va: The pointer `unsafe_map` returned.
    """
    qshim_unmap(va.unsafe_bitcast[UInt8]().as_unsafe_any_origin())


@fieldwise_init
struct _MapResult[dtype: DType](TrivialRegisterPassable):
    var va: Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]
    var status: UInt32

    def or_abort(self) -> Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]:
        if self.status != 0:
            # Only the argument-free log form: `debug_assert` emits it too,
            # and a second variadic signature fails to link.
            comptime msg = (
                "DeferredBuffer.map: region out of bounds or mmap failed"
            )
            qshim_log(LOG_MASK_ERROR, msg.ptr())
            abort()
        return self.va


comptime MAP_ALIGN: UInt64 = UInt64(1 << 16)
"""Granule a mapping starts on, within the descriptor's range (`qshim_mmap`
offsets count from the descriptor's start)."""


@inline(.always)
def map_bounds_hold(
    elems: UInt64, offset: UInt64, n: UInt32, shift: Int
) -> Bool:
    """Returns whether `qshim_mmap` can name `[offset, offset + n)`.

    The map size is a 32-bit parameter, so a region whose byte size does
    not fit fails rather than wrapping to a smaller mapping. The bounds
    sum and the offset's byte shift are checked without wrapping, and a
    count past the device `Int` range is refused rather than read as its
    `UInt32` bit pattern.

    Args:
        elems: The buffer's element count.
        offset: The first element to map.
        n: The number of elements to map, as the device reads it.
        shift: The element size's power-of-two byte shift.
    """
    return not (
        n == 0
        or n > UInt32(Int.max)
        or offset > elems
        or UInt64(n) > elems - offset
        or UInt64(n) << UInt64(shift) > UInt64(UInt32.max)
        or offset > (UInt64.max >> UInt64(shift))
    )


@inline(.always)
def _map_or_null[
    dtype: DType
](buf: DeferredBuffer[dtype], offset: UInt64, count: Int) -> _MapResult[dtype]:
    comptime shift = _lowest_set_bit(size_of[Scalar[dtype]]())
    var n = UInt32(count)
    var elems = buf.count64()
    if not map_bounds_hold(elems, offset, n, shift):
        return _MapResult[dtype](
            Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin].unsafe_dangling(),
            UInt32.max,
        )
    # The mapping starts on a granule of `MAP_ALIGN` bytes; the bytes at
    # `offset` sit the skew in, so the size grows by it and the pointer
    # advances past it.
    var byte_off = offset << UInt64(shift)
    var base = byte_off // MAP_ALIGN * MAP_ALIGN
    var skew = byte_off - base
    var bytes = (UInt64(n) << UInt64(shift)) + skew
    if bytes > UInt64(UInt32.max):
        return _MapResult[dtype](
            Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin].unsafe_dangling(),
            UInt32.max,
        )
    var status: UInt32 = 0
    var mapped = qshim_mmap(
        buf._handle_ptr(),
        base,
        UInt32(bytes),
        0,
        Pointer(to=status),
    )
    if case .some(va) = mapped:
        return _MapResult[dtype](
            Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(va) + Int(skew)
            ),
            status,
        )
    # The shim reported no mapping; status says why, or nothing does.
    if status == 0:
        status = UInt32.max
    return _MapResult[dtype](
        Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin].unsafe_dangling(),
        status,
    )


struct MappedSpan[dtype: DType](Movable, Sized):
    """A region of a `DeferredBuffer` mapped into the calling thread's NSP.

    Owns the mapping: destruction unmaps it. Not copyable, so a mapping is
    released exactly once. Pointers and spans taken from it carry its origin,
    which keeps it alive through their last use.

    Parameters:
        dtype: The element type of the region.
    """

    var _ptr: Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]
    var _count: Int

    def __init__(
        out self,
        *,
        unsafe_mapped: Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin],
        count: Int,
    ):
        """Takes ownership of a mapping `DeferredBuffer.unsafe_map` made.

        Args:
            unsafe_mapped: The mapped region's start.
            count: The number of elements mapped.
        """
        self._ptr = unsafe_mapped
        self._count = count

    def __deinit__(deinit self):
        """Unmaps the region."""
        qshim_unmap(self._ptr.unsafe_bitcast[UInt8]().as_unsafe_any_origin())

    def unmap(deinit self):
        """Unmaps the region immediately. Any view taken from it becomes
        unusable."""
        qshim_unmap(self._ptr.unsafe_bitcast[UInt8]().as_unsafe_any_origin())

    def __len__(self) -> Int:
        """Returns the number of mapped elements.

        Returns:
            The element count.
        """
        return self._count

    def unsafe_ptr[
        origin: Origin, //
    ](ref[origin] self) -> Pointer[Scalar[Self.dtype], origin]:
        """Returns the start of the mapped region.

        Parameters:
            origin: The origin of the span; the pointer keeps it alive.

        Returns:
            The mapped address, valid while the span lives.
        """
        return self._ptr.unsafe_mut_cast[origin.mut]().unsafe_origin_cast[
            origin
        ]()

    def as_span[
        origin: Origin, //
    ](ref[origin] self) -> Span[Scalar[Self.dtype], origin]:
        """Returns a bounds-checked view of the mapped region.

        Parameters:
            origin: The origin of the span; the view keeps it alive.

        Returns:
            A view valid while the span lives.
        """
        return Span[Scalar[Self.dtype], origin](
            unsafe_ptr=self.unsafe_ptr(), length=self._count
        )


@inline(.always)
def _core_map_slot[
    name: StaticString,
]() -> Pointer[UInt64, MutUnsafeUntrackedOrigin]:
    return {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string[name, "._aic_core_map_slot"](),
            count=Int(1).__mlir_index__(),
            _type=Pointer[
                UInt64, MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=Int(128).__mlir_index__(),
            initializer=UInt64(0),
        ]()
    }


struct CoreMapping[
    dtype: DType,
    mask: Int,
    name: StaticString,
]:
    """A region mapped once per NSP and shared by the threads in `mask`.

    Use through `core_map`. Every thread in `mask` must enter and leave the
    same `with` block; threads outside `mask` must not. A thread that aborts
    inside the `with` body leaves the other threads waiting at the exit
    barrier.

    Parameters:
        dtype: The element type of the region.
        mask: The participating threads on each NSP.
        name: Symbol prefix for the barrier and the address slot.
    """

    comptime _leader = UInt32(_lowest_set_bit(Self.mask))
    comptime _sync_name = Self.name + "_core_map_sync"

    var _va: UInt64
    var _count: Int
    var _thread: UInt32

    def __init__(
        out self, buf: DeferredBuffer[Self.dtype], offset: UInt64, count: Int
    ):
        """Maps the region on the lowest thread in `mask` and publishes it.

        Aborts on every participating thread if the map fails, so no thread
        is left waiting at a barrier.

        Args:
            buf: The buffer to map from.
            offset: First element to map.
            count: Number of elements to map.
        """
        self._thread = UInt32(npu_thread_idx())
        self._count = count
        var slot = _core_map_slot[Self.name]()
        if self._thread == Self._leader:
            var r = _map_or_null[Self.dtype](buf, offset, count)
            slot[] = UInt64(0) if r.status != 0 else UInt64(Int(r.va))
        _sync_threads[name=Self._sync_name, mask=Self.mask, long_pause=True](
            self._thread
        )
        self._va = slot[]
        # Every thread reads the slot before the leader can reuse it for the
        # next mapping.
        _sync_threads[name=Self._sync_name, mask=Self.mask, long_pause=True](
            self._thread
        )
        if self._va == 0:
            comptime msg = "core_map: region out of bounds or mmap failed"
            qshim_log(LOG_MASK_ERROR, msg.ptr())
            abort()

    def __enter__[
        origin: Origin, //
    ](ref[origin] self) -> Span[Scalar[Self.dtype], origin]:
        """Returns the shared view of the mapped region.

        Parameters:
            origin: The origin of the mapping.

        Returns:
            A view valid until the `with` block exits.
        """
        return Span[Scalar[Self.dtype], origin](
            unsafe_ptr=Pointer[Scalar[Self.dtype], origin](
                unsafe_from_address=Int(self._va)
            ),
            length=self._count,
        )

    def __exit__(self):
        """Waits for every participant, then unmaps on the leader."""
        _sync_threads[name=Self._sync_name, mask=Self.mask, long_pause=True](
            self._thread
        )
        if self._thread == Self._leader:
            qshim_unmap(
                Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(self._va))
            )


def _lowest_set_bit(mask: Int) -> Int:
    var i = 0
    while (mask >> i) & 1 == 0:
        i += 1
    return i


@inline(.always)
def core_map[
    dtype: DType,
    //,
    mask: Int = hvx_mask(),
    name: StaticString = "core_map",
](buf: DeferredBuffer[dtype], offset: UInt64, count: Int) -> CoreMapping[
    dtype, mask, name
]:
    """Maps a region once per NSP for the threads in `mask`.

    Every thread in `mask` must call this with the same arguments. The
    offset is a full 64-bit element count, like `DeferredBuffer.map`'s.
    Distinct thread sets need distinct `name`s, as with `sync_threads`, and
    so do kernels compiled into one program: the address slot is a named
    global, and a name shared by two kernels leaves the second one
    uncompiled.

    Example:

        ```mojo
        with core_map(
            weights, UInt64(layer) * layer_elems, layer_elems
        ) as w:
            gemv_slice(w.unsafe_ptr(), npu_thread_idx())
        ```

    Parameters:
        dtype: The element type of the region.
        mask: The participating threads on each NSP.
        name: Symbol prefix for the barrier and the address slot.

    Args:
        buf: The buffer to map from.
        offset: First element to map.
        count: Number of elements to map.

    Returns:
        The mapping, for use in a `with` statement.
    """
    comptime assert mask != 0, "core_map: the thread mask is empty"
    return CoreMapping[dtype, mask, name](buf, offset, count)
