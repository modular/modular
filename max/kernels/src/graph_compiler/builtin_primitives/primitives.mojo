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

from std.logger import Logger
from std.bit import bit_width
from std.math import align_up, gcd
from std.ffi import external_call, c_size_t
from std.sys import size_of, align_of
from std.sys.info import CompilationTarget
from std.sys.intrinsics import unlikely

from max.algorithm.functional import elementwise
from algorithm.reduce_op import ReduceOp
from algorithm.cpu.rowwise import CPU_WIDE_ACCUMULATOR_FACTOR
from algorithm.rowwise import Row, launch, pick_simd_width
from algorithm.rowwise_types import ContextParams, RowBody

from extensibility import (
    ComputeOutputFusionTile,
    OutputFusionTile,
)
from std.collections import Array
from max.gpu.primitives.grid_controls import PDLLevel
from max.gpu import block_idx
from max.gpu.host import DeviceContext, DeviceBuffer, default_accelerator
from max.gpu.host import Dim, GridBlockExecutionConfig, GridBlockLaunchConfig
from max.gpu.host import (
    DeviceGraph,
    DeviceGraphBuilder,
    DeviceGraphCache,
    DeviceGraphInput,
    DeviceGraphInputKind,
    StableAddr,
)
from max.gpu.host import _DeviceContextPtr

from max.gpu.host.info import is_accelerator, is_cpu, is_gpu
from std.memory import OwnedPointer, alloc, OpaquePointer
from std.builtin.device_passable import DevicePassable
from std.os import abort
from layout import (
    Coord,
    CoordLike,
    Idx,
    TensorLayout,
    TileTensor,
    row_major,
    coord_to_index_list,
)
from extensibility.tile_compute import (
    TileCompute,
    TileOperand,
)
from layout._plugin import (
    DeviceGlobalAddressSpace,
    DeviceTensorEngine,
    LayoutPluginForTarget,
    LayoutPluginHooks,
)
from layout.coord import ComptimeInt, DynamicCoord
from layout.owned_tensor import OwnedTensor as _OwnedTile
from std.memory import AddressSpace, unsafe_memcpy

from nn.concat import concat
from nn.reshape import reshape
from nn.slice import _normalize_and_clamp_dim, slice_as_view
from layout.layout import Layout
from extensibility import register_internal
from extensibility import (
    _CoordShapeIndexListStridesToTileLayout,
    _index_list_to_static_coord,
    _RowMajorCoordTileLayout,
    _shape_types_compatible,
    get_kernel_simd_width,
    simd_load_from_tile,
    simd_store_into_tile,
)

from std.utils import Index, IndexList, StaticTuple

from max.runtime.async_value import AnyAsyncValueRef, _AsyncValuePtr
from max._plugin import CurrentMaxPlugin, MaxPluginForTarget

from .buffer_plan import BufferPlanState

comptime _DynamicLayout[rank: Int] = Layout[
    shape_types=TypeList.Splat[Trait=CoordLike, count=rank, T=Int](),
    stride_types=TypeList.Splat[Trait=CoordLike, count=rank, T=Int](),
]
comptime _DynamicTile[dtype: DType, rank: Int] = TileTensor[
    dtype, _DynamicLayout[rank], MutUnsafeUntrackedOrigin
]
"""A row-major tensor whose shape is known only at run time."""
comptime MutByteBuffer = _DynamicTile[.int8, 1]


@inline(.always)
def _dynamic_tile[
    dtype: DType, rank: Int
](
    ptr: Pointer[mut=True, Scalar[dtype], _], shape: IndexList[rank]
) -> _DynamicTile[dtype, rank]:
    """Returns the row-major tensor of `shape` at `ptr`."""
    comptime LayoutType = _DynamicLayout[rank]
    return {
        ptr.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        LayoutType(
            _index_list_to_static_coord[LayoutType._shape_types](shape),
            _index_list_to_static_coord[LayoutType._stride_types](
                shape.get_row_major_strides()
            ),
        ),
    }


@inline(.always)
def _dynamic_tile_shape(
    tile: TileTensor,
) -> IndexList[type_of(tile).LayoutType.rank]:
    """Returns the shape of `tile`."""
    return rebind[IndexList[type_of(tile).LayoutType.rank]](
        coord_to_index_list(tile.layout.shape_coord())
    )


comptime logger = Logger()

# ===-----------------------------------------------------------------------===#
# Async Packing/Unpacking functions
# ===-----------------------------------------------------------------------===#


def create_index_async_value(value: Int) -> AnyAsyncValueRef:
    var handle = external_call[
        "MGP_RT_CreateAsync_ssizet", _AsyncValuePtr[mut=True]
    ](value)
    return AnyAsyncValueRef(handle)


def create_si64_async_value(value: Int64) -> AnyAsyncValueRef:
    var handle = external_call[
        "MGP_RT_CreateAsync_int64t", _AsyncValuePtr[mut=True]
    ](value)
    return AnyAsyncValueRef(handle)


def create_i1_async_value(value: Bool) -> AnyAsyncValueRef:
    var handle = external_call[
        "MGP_RT_CreateAsync_bool", _AsyncValuePtr[mut=True]
    ](value)
    return AnyAsyncValueRef(handle)


def create_tensor_spec_async_value[
    spec_rank: Int
](spec: IndexList[spec_rank]) -> AnyAsyncValueRef:
    var storage = Array[Int, spec_rank](fill_with=lambda i {imm spec}: spec[i])
    var handle = external_call[
        "MGP_RT_CreateAsyncTensorShape", _AsyncValuePtr[mut=True]
    ](storage.unsafe_ptr(), spec_rank)
    return AnyAsyncValueRef(handle)


struct OwnedByteBuffer(DeviceGraphInput, ImplicitlyCopyable, Movable):
    """Owning composite for an `mgp.buffer` value: a non-owning `MutByteBuffer`
    view (precomputed pointer + shape) plus an `AnyAsyncValueRef` storage handle
    that keeps the backing memory alive.

    Structurally mirrors the C++ `TensorBufferRef` (`{data, size, storageRef}`).
    Copying shares the backing memory (retains the storage); at the pack site the
    storage is surrendered net-zero into a real `TensorBufferRef`.
    """

    var view: MutByteBuffer
    var storage: AnyAsyncValueRef

    def __init__(out self, view: MutByteBuffer, var storage: AnyAsyncValueRef):
        """Builds the composite from a view and its storage handle.

        Args:
            view: A non-owning `MutByteBuffer` over the memory.
            storage: The owning storage handle that keeps the memory alive.
        """
        self.view = view
        self.storage = storage^

    def __init__(out self, var buffer: DeviceBuffer[.int8]):
        """Builds the composite from a DeviceBuffer.

        Args:
            buffer: A DeviceBuffer which owns the underlying memory.
        """
        var shape = Index(len(buffer))

        var view = _dynamic_tile(buffer.unsafe_ptr(), shape)
        var storage = AnyAsyncValueRef(storage_buf=buffer^)

        self = Self(view, storage^)

    def unsafe_ptr(self) -> Pointer[Int8, MutAnyOrigin]:
        """Returns the view's raw device data pointer.

        Returns:
            The non-owning device data pointer of the view.
        """
        return self.view.unsafe_ptr()

    def size(self) -> Int:
        """Returns the view's size in bytes.

        Returns:
            The byte size of the view.
        """
        return _dynamic_tile_shape(self.view)[0]

    def take_storage(deinit self) -> AnyAsyncValueRef:
        """Hands the owning storage handle to the pack site, consuming self.

        Returns:
            The storage handle moved out of the composite.
        """
        return self.storage^

    def async_pack(self) -> AnyAsyncValueRef:
        """Packs the buffer into a freshly allocated `AsyncValue`.

        Unlike `mogg.async.pack`, which fills a runtime-provided async slot, this
        builds a brand-new `AsyncValue` holding a `TensorBufferRef` over the same
        backing memory -- used to register a device-graph output. The storage
        handle is copied (retained), so the borrowed composite stays valid.

        Returns:
            An owning reference to the new `AsyncValue`.
        """
        var ptr = self.unsafe_ptr()
        var n = self.size()
        var storage = AnyAsyncValueRef(copy=self.storage)
        # AsyncValue *MGP_RT_CreateBufferRefAsyncValue(
        #     AsyncValue *storage, void *data, size_t size)
        var handle = external_call[
            "MGP_RT_CreateBufferRefAsyncValue", _AsyncValuePtr[mut=True]
        ](storage^.take_handle(), ptr, n)
        return AnyAsyncValueRef(handle)

    def to_device_buffer(
        self, ctx: DeviceContext
    ) raises -> DeviceBuffer[.int8]:
        """Wraps the view's memory in a non-owning `DeviceBuffer` for a copy.

        A zero-byte view returns `DeviceBuffer.empty`, because its data
        pointer may be dangling and the driver must not wrap it.

        Args:
            ctx: The device context the buffer is associated with.

        Returns:
            A non-owning `DeviceBuffer` over the view's memory.

        Raises:
            If the driver refuses to wrap the view's memory.
        """
        var size = self.size()
        if size == 0:
            return DeviceBuffer[.int8].empty(ctx)
        return DeviceBuffer[.int8](ctx, self.unsafe_ptr(), size, owning=False)

    def write_graph_key(self, mut writer: Some[Writer]):
        writer.write(t"Buffer({self.size()})")

    def allocate_stable(self, mut builder: DeviceGraphBuilder) raises -> Self:
        # An `mgp.buffer` graph input is a mutable buffer the graph writes in
        # place (a KV cache, say), so giving it a private stable location would
        # silently discard those writes.
        #
        # Mutability now survives lowering: `!mo.buffer` lowers to a
        # mut-marked `!mgp.tensor`, and `OwnedTensor[.., kind=.mutable]`
        # handles the in-place registration (`register_in_place_input` +
        # address-in-key). A raw `!mgp.buffer` reaching `add_input` therefore
        # indicates a lowering bug, not a missing feature; if a legitimate
        # buffer-typed graph input ever appears, implement it the same way
        # the mutable OwnedTensor path does.
        abort("device graph inputs of buffer type indicate a lowering bug")


struct OwnedTensor[
    dtype: DType,
    rank: Int,
    kind: DeviceGraphInputKind = DeviceGraphInputKind.data,
](DeviceGraphInput, ImplicitlyCopyable, Movable):
    """Owning composite for an `mgp.tensor` value: a non-owning row-major
    view (precomputed pointer + shape) plus an `AnyAsyncValueRef` storage handle
    that keeps the backing memory alive.

    The tensor-typed analogue of `OwnedByteBuffer`. Copying shares the backing
    memory (retains the storage); at the pack site the storage is surrendered
    net-zero into a real tensor `TensorBufferRef`.

    Parameters:
        dtype: The element dtype of the tensor view.
        rank: The rank of the tensor view.
        kind: How the tensor participates as a device-graph input; see
            `DeviceGraphInputKind`. `mutable` is the lowered form of
            `!mo.buffer` (a KV cache the model writes in place), `host` a
            cpu-placed `!mgp.tensor` (dispatch metadata read at enqueue time),
            and `shape_only` a tensor the graph reads only for its shape. The
            kind is fixed when the tensor is unpacked; `with_kind` rebinds it
            for one graph's `add_input`.
    """

    var tensor: _DynamicTile[Self.dtype, Self.rank]
    var storage: AnyAsyncValueRef

    def __init__(
        out self,
        tensor: _DynamicTile[Self.dtype, Self.rank],
        var storage: AnyAsyncValueRef,
    ):
        """Builds the composite from a tensor view and its storage handle.

        Args:
            tensor: A non-owning tensor over the memory.
            storage: The owning storage handle that keeps the memory alive.
        """
        self.tensor = tensor
        self.storage = storage^

    @staticmethod
    def shape_only() -> Bool:
        return Self.kind == DeviceGraphInputKind.shape_only

    def unsafe_ptr(
        self,
    ) -> Pointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]:
        """Returns the view's raw device data pointer.

        Returns:
            The non-owning device data pointer of the view.
        """
        return self.tensor.unsafe_ptr()

    def shape(self) -> IndexList[Self.rank]:
        """Returns the tensor view's shape.

        Returns:
            The shape of the tensor view.
        """
        return rebind[IndexList[Self.rank]](_dynamic_tile_shape(self.tensor))

    def bytecount(self) -> Int:
        """Returns the tensor view's size in bytes.

        Returns:
            The byte size of the tensor view.
        """
        return self.shape().flattened_length() * size_of[Self.dtype]()

    def take_storage(deinit self) -> AnyAsyncValueRef:
        """Hands the owning storage handle to the pack site, consuming self.

        Returns:
            The storage handle moved out of the composite.
        """
        return self.storage^

    def async_pack(self) -> AnyAsyncValueRef:
        """Packs the tensor into a freshly allocated `AsyncValue`.

        The tensor analogue of `OwnedByteBuffer.async_pack`: builds a new
        `AsyncValue` holding a tensor `TensorBufferRef` (view + spec) over the
        same backing memory, for registering a device-graph output. The storage
        handle is copied (retained), so the borrowed composite stays valid.

        Returns:
            An owning reference to the new `AsyncValue`.
        """
        var shape = self.shape()
        var ptr = self.unsafe_ptr()
        var n = self.bytecount()
        var storage = AnyAsyncValueRef(copy=self.storage)
        # AsyncValue *MGP_RT_CreateTensorRefAsyncValue(
        #     AsyncValue *storage, void *data, size_t size, size_t rank,
        #     const size_t *shape, DType dtype)
        var handle = external_call[
            "MGP_RT_CreateTensorRefAsyncValue", _AsyncValuePtr[mut=True]
        ](
            storage^.take_handle(),
            ptr.unsafe_bitcast[NoneType](),
            n,
            Self.rank,
            Pointer(to=shape.data),
            self.dtype,
        )
        return AnyAsyncValueRef(handle)

    def with_kind[
        new_kind: DeviceGraphInputKind
    ](self) -> OwnedTensor[Self.dtype, Self.rank, new_kind]:
        """Returns the same tensor viewed with another input kind.

        A tensor is unpacked once per kernel with the kind its type implies,
        but a collective's graphs may treat it differently: the graph on the
        device that owns it reads its data, while a peer device's graph may
        read only its shape. Rebinding the kind shares the view and retains
        the storage; nothing is copied.

        Parameters:
            new_kind: The kind the returned tensor participates as.

        Returns:
            The same view and storage under `new_kind`.
        """
        return {self.tensor, self.storage}

    def write_graph_key(self, mut writer: Some[Writer]):
        comptime match Self.kind:
            case DeviceGraphInputKind.mutable:
                # A mutable input is recorded at its live address (no stable twin),
                # so the address is part of what distinguishes graphs: a moved
                # buffer must miss the cache and rebuild rather than replay stale
                # addresses.
                writer.write(
                    t"MutTensor({self.dtype}, {self.shape()}, "
                    t"{Int(self.unsafe_ptr())})"
                )
            case DeviceGraphInputKind.host:
                # Recorded ops read host values at enqueue time, so replay is
                # only sound for the exact bytes that were recorded: the full
                # contents join the key, and changed bytes re-record. Bytes
                # are written as decimal integers so the contribution cannot
                # contain the cache's `|` framing byte.
                writer.write(t"HostTensor({self.dtype}, {self.shape()}, ")
                var raw = self.unsafe_ptr().unsafe_bitcast[UInt8]()
                for i in range(self.bytecount()):
                    writer.write(Int(raw.unsafe_offset(i)[]), ",")
                writer.write(")")
            case _:
                # `data` and `shape_only` both key on the shape alone. A shape-only
                # input is recorded at its live address like a mutable one, but the
                # graph baked nothing but its shape, so a same-shape tensor at any
                # address may replay it and the address must stay out of the key.
                writer.write(t"Tensor({self.dtype}, {self.shape()})")

    def allocate_stable(self, mut builder: DeviceGraphBuilder) raises -> Self:
        comptime match Self.kind:
            case .mutable | .shape_only:
                # A mutable tensor (the lowered form of !mo.buffer, e.g. a KV
                # cache) is written in place by the graph: a graph-private stable
                # copy would silently discard those writes. Register an in-place
                # marker so the replay copy skips this position, and record
                # against the caller's live buffer. `write_graph_key` puts the
                # address in the cache key, which is what makes replaying the
                # recorded address sound.
                #
                # A shape-only tensor takes the same path for the opposite reason:
                # the graph reads only its shape, so there is nothing to copy and
                # the address is irrelevant; the shape in the key is what keeps
                # replay correct.
                #
                # This is not the storage-pinning trap the immutable path's
                # comment warns about: the returned copy retains `self.storage`
                # only for the build closure's lifetime -- the graph itself
                # retains nothing. Address stability across replays is the
                # buffer owner's property (e.g. the KV manager's block pool),
                # policed by address-in-key.
                builder.register_in_place_input()
                return self
            case _:
                comptime is_host = Self.kind == DeviceGraphInputKind.host
                var shape = self.shape()

                # The stable twin lives where the input's data lives: recorded
                # kernels read device inputs where they run, and recorded enqueues
                # (dispatch reads, HtoD copy nodes) bake the *host* address of a
                # host input, so both need a graph-stable location.
                var buffer = builder.create_input_buffer[Self.dtype](
                    shape.flattened_length(), is_host=is_host
                )

                var view = _dynamic_tile[Self.dtype](buffer.unsafe_ptr(), shape)

                comptime if is_host:
                    # Host values are read at enqueue time while the build closure
                    # records, so the stable buffer must hold the caller's bytes
                    # *before* any op is recorded against it.
                    var src = self.unsafe_ptr().unsafe_bitcast[UInt8]()
                    var dst = view.unsafe_ptr().unsafe_bitcast[UInt8]()
                    for i in range(self.bytecount()):
                        dst.unsafe_offset(i)[] = src.unsafe_offset(i)[]

                # Storage is the pool buffer, never `self.storage` -- retaining
                # the caller's handle would pin its memory for the graph's
                # lifetime.
                return Self(view, AnyAsyncValueRef(storage_buf=buffer^))


@inline(.never)
def unpack_state_ctx(
    async_ref: AnyAsyncValueRef,
) -> StateContext:
    var ptr = external_call[
        "MGP_RT_UnpackStateContext",
        StateContextRef,
    ](async_ref.get_handle())

    return StateContext(ptr)


@inline(.never)
def unpack_device_ctx[
    device_kind: StaticString,
    target: CompilationTarget = CompilationTarget[
        _mlir_value=(
            CompilationTarget.current()._mlir_value if device_kind
            == "cpu" else default_accelerator()._mlir_value
        )
    ](),
](async_ref: AnyAsyncValueRef, out result: DeviceContext[target],):
    """Unpacks the runtime's device context as a `DeviceContext` whose static
    target matches the graph's device.

    Parameters:
        device_kind: The device kind of the graph value, either "cpu" or "gpu".
        target: The compilation target of the graph's device. The graph
            compiler passes the target that the device's driver plugin names,
            so that the result type does not depend on `default_accelerator()`.
            By default it is the host for "cpu" and the default accelerator
            otherwise.

    Args:
        async_ref: The async value holding the runtime's device context.

    Returns:
        A non-owning `DeviceContext` for the runtime's context.
    """
    comptime assert device_kind == "cpu" or device_kind == "gpu", String(
        "unsupported device kind '", device_kind, "', expected 'cpu' or 'gpu'"
    )
    var ptr = external_call[
        "MGP_RT_UnpackDeviceContext",
        _DeviceContextPtr[mut=True],
    ](async_ref.get_handle())

    result = type_of(result)(ptr)

    # The static target comes from the graph's IR while the context comes from
    # the runtime, so check that the two agree.
    debug_assert[assert_mode="safe"](
        (result.api() == "cpu") == (device_kind == "cpu"),
        "graph expects a '",
        device_kind,
        "' DeviceContext but the runtime provided api '",
        result.api(),
        "'",
    )


@inline(.never)
def unpack_buffer_ref(
    async_ref: AnyAsyncValueRef,
) -> OwnedByteBuffer:
    var value = async_ref.get_handle()
    var size: UInt64 = 0
    var data_ptr = external_call[
        "MGP_RT_GetDataFromBuffer",
        OpaquePointer[MutUnsafeUntrackedOrigin],
    ](value, Pointer(to=size))
    var shape = IndexList[1](Int(size))
    var view = _dynamic_tile(data_ptr.unsafe_bitcast[Int8](), shape)
    # Retain the backing storage of the source async value so this composite
    # keeps the memory alive if it (or a derivative) is re-packed as an output.
    return OwnedByteBuffer(view, AnyAsyncValueRef(retained_storage_of=value))


@inline(.never)
def unpack_tensor[
    buffer_rank: Int,
    tensor_rank: Int,
    dtype: DType,
    kind: DeviceGraphInputKind = DeviceGraphInputKind.data,
](async_ref: AnyAsyncValueRef) -> OwnedTensor[dtype, buffer_rank, kind]:
    # Tensor and the underlying buffer must have the same rank, unless it is a
    # scalar tensor stored with a rank-1 tensor of one element
    comptime assert tensor_rank == buffer_rank or (
        tensor_rank == 0 and buffer_rank == 1
    )
    var value = async_ref.get_handle()
    var shapes = IndexList[buffer_rank]()
    var buffer_ptr = external_call[
        "MGP_RT_GetShapeAndDataFromTensor",
        OpaquePointer[MutUnsafeUntrackedOrigin],
    ](Pointer(to=shapes.data), value)

    comptime if tensor_rank == 0:
        shapes[0] = 1

    var view = _dynamic_tile(buffer_ptr.unsafe_bitcast[Scalar[dtype]](), shapes)
    # Retain the backing storage of the source async value so this composite
    # keeps the memory alive if it (or a derivative) is re-packed as an output.
    return {view, AnyAsyncValueRef(retained_storage_of=value)}


@inline(.never)
def unpack_tensor_spec[
    spec_rank: Int
](async_ref: AnyAsyncValueRef) -> IndexList[spec_rank]:
    var storage = Array[Int, spec_rank](fill=0)
    external_call[
        "MGP_RT_GetTensorShapeFromAsync",
        NoneType,
    ](storage.unsafe_ptr(), spec_rank, async_ref.get_handle())
    var shape = IndexList[spec_rank]()

    comptime for i in range(spec_rank):
        shape[i] = storage[i]

    return shape


# ===-----------------------------------------------------------------------===#
# MGP Tensor Primitives
# ===-----------------------------------------------------------------------===#


@register_internal("mgp.tensor.create")
@inline(.never)
def mgp_tensor_create[
    spec_rank: Int,
    buffer_rank: Int,
    dtype: DType,
    kind: DeviceGraphInputKind = DeviceGraphInputKind.data,
](
    buffer: OwnedByteBuffer,
    spec: IndexList[spec_rank],
) -> OwnedTensor[
    dtype, buffer_rank, kind
]:
    # The tensor shares the buffer's backing memory, so it retains the buffer's
    # storage handle (copy) to keep it alive independently.
    var storage = AnyAsyncValueRef(copy=buffer.storage)
    comptime if spec_rank == 0:
        # We promote scalar tensor to tensor<[1]>
        comptime assert buffer_rank == 1
        var view = _dynamic_tile(
            buffer.unsafe_ptr().unsafe_bitcast[Scalar[dtype]](),
            rebind[IndexList[buffer_rank]](IndexList[1](1)),
        )
        return {view, storage^}
    else:
        comptime assert spec_rank == buffer_rank
        var view = _dynamic_tile(
            buffer.unsafe_ptr().unsafe_bitcast[Scalar[dtype]](),
            rebind[IndexList[buffer_rank]](spec),
        )
        return {view, storage^}


@register_internal("mgp.device_graph.stable.tensor")
@inline(.never)
def mgp_device_graph_stable_tensor[
    spec_rank: Int,
    buffer_rank: Int,
    dtype: DType,
    kind: DeviceGraphInputKind = DeviceGraphInputKind.data,
](
    addr: StableAddr,
    spec: IndexList[spec_rank],
) -> OwnedTensor[
    dtype, buffer_rank, kind
]:
    """Views a stable address slot as the tensor it stands for.

    The view's data pointer is the slot's address, not the pointer the slot
    holds, so a kernel recorded against the tensor dereferences the slot at
    replay. The slot belongs to the `DeviceGraphCache` for the model's
    lifetime, so the tensor carries no storage handle.
    """
    var ptr = (
        addr.ptr.unsafe_bitcast[Scalar[dtype]]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_mut_cast[True]()
    )
    comptime if spec_rank == 0:
        # We promote scalar tensor to tensor<[1]>
        comptime assert buffer_rank == 1
        var view = _dynamic_tile(
            ptr, rebind[IndexList[buffer_rank]](IndexList[1](1))
        )
        return {view, AnyAsyncValueRef()}
    else:
        comptime assert spec_rank == buffer_rank
        var view = _dynamic_tile(ptr, rebind[IndexList[buffer_rank]](spec))
        return {view, AnyAsyncValueRef()}


@register_internal("mgp.tensor.extract.tensor_spec")
@inline(.never)
def mgp_tensor_extract_tensor_spec[
    tensor_rank: Int,
    buffer_rank: Int,
    dtype: DType,
](tensor: OwnedTensor[dtype, buffer_rank, _]) -> IndexList[tensor_rank]:
    comptime if tensor_rank == 0:
        comptime assert buffer_rank == 1
        return rebind[IndexList[tensor_rank]](IndexList[0]())
    else:
        comptime assert buffer_rank == tensor_rank
        return rebind[IndexList[tensor_rank]](tensor.shape().canonicalize())


@register_internal("mgp.tensor.extract.buffer")
@inline(.never)
def mgp_tensor_extract_buffer[
    buffer_rank: Int,
    dtype: DType,
](tensor: OwnedTensor[dtype, buffer_rank, _]) -> OwnedByteBuffer:
    comptime assert not tensor.shape_only()

    # Unwrap the tensor into a size-less buffer view, retaining the tensor's
    # storage so the buffer keeps the backing memory alive independently.
    var view = _dynamic_tile(
        tensor.unsafe_ptr().unsafe_bitcast[Int8](),
        IndexList[1](tensor.bytecount()),
    )
    return OwnedByteBuffer(view, AnyAsyncValueRef(copy=tensor.storage))


# ===-----------------------------------------------------------------------===#
# MGP Buffer Primitives
# ===-----------------------------------------------------------------------===#


@register_internal("mgp.buffer.alloc")
@inline(.never)
def mgp_buffer_alloc(
    byte_size: Int, dev_context: DeviceContext
) raises -> OwnedByteBuffer:
    # Default to alignment of 0 which means kPreferredMemoryAlignment if cRawAlign is kUnknownSize (SizeUtils.h).
    # alias alignment = 0 if bRawAlign == UInt64.max else Int(bRawAlign)

    # This primitive has a byte-size input, so always assume a byte format
    return {dev_context.enqueue_create_buffer[.int8](byte_size)}


@register_internal("mgp.device_graph.alloc")
@inline(.never)
def mgp_device_graph_alloc[
    is_host: Bool
](byte_size: Int, mut builder: DeviceGraphBuilder) raises -> OwnedByteBuffer:
    return {builder.create_buffer[.int8](byte_size, is_host=is_host)}


@register_internal("mgp.buffer.constant")
@export
def mgp_buffer_constant(
    resource_ptr: OpaquePointer[MutAnyOrigin],
    resource_bytecount: Int,
) abi(.mojo) -> OwnedByteBuffer:
    # Should we keep the alignment? It seems that the static alignment is
    # dropped in the kernels anyway.
    # Constant memory is owned by the resource system, not refcounted, so the
    # storage handle is the empty (non-tracked) reference.
    var view = _dynamic_tile(
        resource_ptr.unsafe_bitcast[Int8](), IndexList[1](resource_bytecount)
    )
    return OwnedByteBuffer(view, AnyAsyncValueRef())


@inline(.always)
def mgp_empty_buffer() -> OwnedByteBuffer:
    """Returns a buffer of zero bytes that owns no memory.

    Returns:
        A zero-byte buffer with a dangling data pointer.
    """
    var view = _dynamic_tile(
        Pointer[Int8, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        IndexList[1](0),
    )
    return OwnedByteBuffer(view, AnyAsyncValueRef())


@inline(.never)
def fill_buffer[dtype: DType](buf: MutByteBuffer, *vals: Int):
    var ptr = buf.unsafe_ptr().unsafe_bitcast[Scalar[dtype]]()
    var offset: Int = 0
    for val in vals:
        ptr.unsafe_store(offset, Scalar[dtype](val))
        offset += 1


@register_internal("mgp.buffer.set_with_index")
@inline(.never)
def mgp_buffer_set_with_index[
    bDevice: StaticString
](buffer: OwnedByteBuffer, *vals: Int) raises:
    assert is_cpu[bDevice](), "set_with_index can only work on cpu buffers"
    var bufSize = buffer.size()
    var numArgs = len(vals)
    assert (
        bufSize % numArgs == 0
    ), "buffer size not divisible by number of index args"

    var elSize = bufSize // numArgs
    if elSize == 4:
        fill_buffer[.int32](buffer.view, *vals)
    elif elSize == 8:
        fill_buffer[.int64](buffer.view, *vals)
    else:
        raise Error("unsupported element size")


@register_internal("mgp.buffer.to_bool")
@inline(.never)
def mgp_buffer_to_bool[bDevice: StaticString](buffer: OwnedByteBuffer) -> Bool:
    assert is_cpu[bDevice](), "to_bool can only work on cpu buffers"
    var bufSize = buffer.size()
    assert bufSize == 1, "buffer size must be a size of 1"
    return buffer.unsafe_ptr().unsafe_offset(0)[] != 0


@register_internal("mgp.buffer.to_index")
@inline(.never)
def mgp_buffer_to_index(
    buffer: OwnedByteBuffer,
) raises -> Int:
    var bufSize = buffer.size()
    if bufSize == 4:
        return Int(
            buffer.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_offset(0)[]
        )
    if bufSize == 8:
        return Int(
            buffer.unsafe_ptr().unsafe_bitcast[Int64]().unsafe_offset(0)[]
        )

    raise Error(
        "mgp.buffer.to_index must be called on either a 4- or 8-byte buffer"
    )


@register_internal("mgp.buffer.slice")
@inline(.never)
def mgp_buffer_slice(
    buffer: OwnedByteBuffer, offset: Int, size: Int, dev_context: DeviceContext
) raises -> OwnedByteBuffer:
    """Returns a sub-buffer view of `buffer` at byte `offset` for `size` bytes.

    The slice goes through `DeviceBuffer.create_sub_buffer` so backends whose
    runtime only accepts registered pointers register it.
    On other devices the returned address is simply `buffer + offset`.
    The parent's storage handle is retained to keep the backing memory alive.

    Args:
        buffer: The parent buffer to slice.
        offset: Byte offset of the slice within the parent.
        size: Byte size of the slice.
        dev_context: The device context the buffer is associated with.

    Returns:
        An `OwnedByteBuffer` viewing the sliced region and retaining the parent's
        backing storage.

    Raises:
        If `[offset, offset + size)` does not fit within the parent buffer.
    """
    var parent = buffer.to_device_buffer(dev_context)
    var sub = parent.create_sub_buffer[.int8](offset, size)
    var view = _dynamic_tile(sub.unsafe_ptr(), Index(size))
    return OwnedByteBuffer(view, AnyAsyncValueRef(copy=buffer.storage))


@register_internal("mgp.buffer.bulk_slice")
@inline(.never)
def mgp_buffer_bulk_slice[
    N: Int,
    //,
](
    base: OwnedByteBuffer,
    offsets: Array[Int, N],
    sizes: Array[Int, N],
    dev_context: DeviceContext,
) raises -> Array[OwnedByteBuffer, N]:
    """Bulk slice: produce N non-overlapping sub-buffers from a pool buffer.

    Parameters:
        N: Number of slices.

    Args:
        base: The pool buffer.
        offsets: Byte offset of each slice within the pool.
        sizes: Byte size of each slice.
        dev_context: The device context the pool buffer is associated with.

    Returns:
        An Array of N OwnedByteBuffer slices into the pool, each retaining
        the pool's backing storage.

    Raises:
        If any slice does not fit within the pool buffer.
    """

    def make_slice(i: Int) raises {imm} -> OwnedByteBuffer:
        return mgp_buffer_slice(base, offsets[i], sizes[i], dev_context)

    # On a raise, the constructor destroys the slices it already created.
    return Array[OwnedByteBuffer, N](fill_with=make_slice)


@register_internal("mgp.buffer.plan")
@inline(.never)
def mgp_buffer_plan[
    num_static: Int,
    num_allocs: Int,
    //,
    alignments: Array[Int, num_allocs],
    can_share: StaticString,
    static_offsets: Array[Int, num_static],
    static_size: Int,
](sizes: Array[Int, num_allocs]) -> Tuple[
    Int, Array[Int, num_static + num_allocs]
]:
    """Runtime memory planning for buffers.

    Given runtime sizes and a sharing matrix for allocations, returns the high
    watermark size and offsets for each allocation. Allocations planned at
    compile time occupy the first `static_size` bytes of the pool; the runtime
    allocations are placed after them.

    can_share is a string of NxN '0'/'1' digits in row-major order, where
    N = num_allocs and digit i*N+j is 1 iff runtime allocations i and j have
    non-overlapping lifetimes and can therefore occupy the same memory slot.

    Parameters:
        num_static: Number of allocations planned at compile time.
        num_allocs: Number of allocations planned at runtime.
        alignments: Alignment requirements for each runtime allocation.
        can_share: NxN sharing matrix (row-major, 0/1 values) as a digit string.
        static_offsets: Offsets of the allocations planned at compile time.
        static_size: Bytes used by the allocations planned at compile time.

    Args:
        sizes: Size of each runtime allocation in bytes.

    Returns:
        A tuple containing:
        - highWatermark: Total memory required.
        - offsets: The static offsets, then one offset per runtime allocation.
    """
    comptime if num_allocs == 0:
        return static_size, rebind_var[Array[Int, num_static + num_allocs]](
            materialize[static_offsets]()
        )
    else:
        var state = BufferPlanState[alignments, can_share]()
        state.allocate_greedy(sizes)
        logger.debug(state.stats())

        var base = align_up(static_size, state.max_alignment)
        var planned = state^.take_results()
        var offsets = Array[Int, num_static + num_allocs](fill=0)
        var precomputed = materialize[static_offsets]()
        for i in range(num_static):
            offsets[i] = precomputed[i]
        for i in range(num_allocs):
            offsets[num_static + i] = base + planned[1][i]
        return base + planned[0], offsets^


@register_internal("mgp.buffer.concat")
@inline(.never)
def mgp_buffer_concat[
    bDevice: StaticString
](
    output: OwnedByteBuffer,
    inputs: Array[OwnedByteBuffer, ...],
    call_ctx: DeviceContext,
) raises:
    var output_lt = output.view
    var input_tensors = StaticTuple[_, inputs.length](inputs[0].view.as_imm())
    for i in range(1, len(inputs)):
        input_tensors[i] = inputs[i].view.as_imm()
    concat[.int8](output_lt, 0, input_tensors, context=call_ctx)


@register_internal("mgp.buffer.device_to_host")
@inline(.never)
def mgp_buffer_device_to_host[
    cOtherDevice: StaticString,
    dHostDevice: StaticString,
](
    dev_buf: OwnedByteBuffer,
    host_buf: OwnedByteBuffer,
    dev_ctx: DeviceContext,
) raises:
    comptime if is_cpu[dHostDevice]() and is_accelerator[cOtherDevice]():
        dev_ctx.enqueue_copy[.int8](
            host_buf.unsafe_ptr(),
            dev_buf.to_device_buffer(dev_ctx),
        )
    else:
        raise Error(
            "mgp.buffer.device_to_host must be scheduled on an accelerator"
            " device"
        )


@register_internal("mgp.buffer.device_to_device")
@inline(.never)
def mgp_buffer_device_to_device[
    cSrcDevice: StaticString,
    dDstDevice: StaticString,
](
    src_buf: OwnedByteBuffer,
    dst_buf: OwnedByteBuffer,
    src_dev_ctx: DeviceContext,
    dst_dev_ctx: DeviceContext,
) raises:
    if dst_buf.size() == 0:
        return
    comptime if is_gpu[cSrcDevice]() and is_gpu[dDstDevice]():
        # The graph emits explicit mgp.device_wait ops around this copy to
        # synchronize the source and destination streams, so the driver must
        # not insert its own cross-stream synchronization here.
        dst_dev_ctx.enqueue_copy_no_cross_stream_sync[.int8](
            dst_buf.to_device_buffer(dst_dev_ctx),
            src_buf.to_device_buffer(src_dev_ctx),
        )
    elif is_cpu[cSrcDevice]() and is_cpu[dDstDevice]():
        unsafe_memcpy(
            dest=dst_buf.unsafe_ptr(),
            src=src_buf.unsafe_ptr(),
            count=src_buf.size(),
        )
    else:
        raise Error(
            "mgp.buffer.device_to_device can be scheduled between same device"
            " dtypes (cpu-cpu) or (gpu-gpu)"
        )


@inline(.never)
def _memset_buffer[
    dtype: DType, bDevice: StaticString
](
    buffer: OwnedByteBuffer, val: Scalar[dtype], dev_context: DeviceContext
) raises:
    """Fills every `dtype`-sized element of `buffer` with `val`.

    Dispatches to the device memset on an accelerator, and to a direct host
    store loop on cpu (the AsyncRT memset external is device-only).

    Parameters:
        dtype: The unsigned integer element type whose width matches the
            element byte size.
        bDevice: The device the buffer lives on (`cpu` or `gpu`).

    Args:
        buffer: The buffer whose elements are set.
        val: The element value replicated across the buffer.
        dev_context: The device context the buffer is associated with.
    """
    var count = buffer.size() // size_of[dtype]()
    comptime if is_accelerator[bDevice]():
        # Wrap the existing device memory in a non-owning typed DeviceBuffer
        # (no allocation), then memset it -- mirrors `to_device_buffer`.
        var dev_buf = DeviceBuffer[dtype](
            dev_context,
            buffer.unsafe_ptr().unsafe_bitcast[Scalar[dtype]](),
            count,
            owning=False,
        )
        dev_context.enqueue_memset[dtype](dev_buf, val)
    else:
        # cpu: fill the raw bytes directly via a typed store loop.
        var ptr = buffer.unsafe_ptr().unsafe_bitcast[Scalar[dtype]]()
        for i in range(count):
            ptr.unsafe_store(i, val)


@register_internal("mgp.buffer.memset")
@inline(.never)
def mgp_buffer_memset[
    bDevice: StaticString
](
    buffer: OwnedByteBuffer,
    value_bits: UInt64,
    elem_size: Int,
    dev_context: DeviceContext,
) raises:
    """Sets every `elem_size`-byte element of `buffer` to a scalar pattern.

    The scalar is the little-endian byte pattern formed by the low `elem_size`
    bytes of `value_bits`. Reinterpreting those bytes as an unsigned integer of
    the matching width and filling with it is bit-exact for the buffer's
    originating dtype, so one primitive memsets any element type. Works
    uniformly for `bDevice` == cpu and gpu.

    Parameters:
        bDevice: The device the buffer lives on (`cpu` or `gpu`).

    Args:
        buffer: The buffer to fill.
        value_bits: The scalar byte pattern; only the low `elem_size` bytes are
            used.
        elem_size: The element size in bytes, one of {1, 2, 4, 8}.
        dev_context: The device context the buffer is associated with.

    Raises:
        If `elem_size` is not one of {1, 2, 4, 8}.
    """
    # `cast` to the matching-width unsigned int truncates to the low N bits,
    # which is exactly the little-endian low-byte pattern.
    match elem_size:
        case 1:
            _memset_buffer[.uint8, bDevice](
                buffer, value_bits.cast[.uint8](), dev_context
            )
        case 2:
            _memset_buffer[.uint16, bDevice](
                buffer, value_bits.cast[.uint16](), dev_context
            )
        case 4:
            _memset_buffer[.uint32, bDevice](
                buffer, value_bits.cast[.uint32](), dev_context
            )
        case 8:
            _memset_buffer[.uint64, bDevice](buffer, value_bits, dev_context)
        case _:
            raise Error(
                "mgp.buffer.memset: elem_size must be one of {1, 2, 4, 8}"
            )


@register_internal("mgp.buffer.host_to_device")
@inline(.never)
def mgp_buffer_host_to_device[
    cHostDevice: StaticString,
    dOtherDevice: StaticString,
](
    host_buf: OwnedByteBuffer,
    dev_buf: OwnedByteBuffer,
    dev_ctx: DeviceContext,
) raises:
    comptime if is_accelerator[dOtherDevice]() and is_cpu[cHostDevice]():
        dev_ctx.enqueue_copy[.int8](
            dev_buf.to_device_buffer(dev_ctx),
            host_buf.unsafe_ptr(),
        )
    else:
        raise Error(
            "mgp.buffer.host_to_device must be scheduled on an accelerator"
            " device"
        )


@register_internal("mgp.int.cache")
@inline(.never)
def mgp_int_cache[bIntSlot: UInt64](ctx: StateContext, value: Int):
    ctx.cache_int(Int(bIntSlot), value)


@register_internal("mgp.int.get_cached")
@inline(.never)
def mgp_int_get_cached(ctx: StateContext, buffer_slot: Int) -> Int:
    return ctx.get_cached_int(buffer_slot)


@register_internal("mgp.buffer.get_size")
@inline(.never)
def mgp_buffer_get_size(
    buf: OwnedByteBuffer,
) -> Int:
    return buf.size()


# ===-----------------------------------------------------------------------===#
# MGP Tensor Spec Primitives
# ===-----------------------------------------------------------------------===#


@register_internal("mgp.tensor_spec.create")
@inline(.never)
def mgp_tensor_spec_create[
    aRawDimsRank: Int,
](dims: Coord[...], *runtimeDims: Int) -> IndexList[aRawDimsRank]:
    var shape = IndexList[aRawDimsRank]()
    var runtimeIndex = 0
    # Update Shape with runtime elements. The raw-dims encoding uses -1 for
    # a dynamic dim, whose real value arrives in `runtimeDims`.
    comptime for i in range(aRawDimsRank):
        comptime dim = dims.Ts[i].static_value
        if dim >= 0:
            shape[i] = dim
        else:
            shape[i] = runtimeDims[runtimeIndex]
            runtimeIndex += 1
    return shape


@register_internal("mgp.tensor_spec.get_dim")
@inline(.never)
def mgp_tensor_spec_get_dim[
    spec_rank: Int, axis: UInt64
](spec: IndexList[spec_rank]) -> Int:
    comptime assert axis < UInt64(
        spec_rank
    ), "axis for get_dim must be less than rank of TensorSpec"
    return spec[Int(axis)]


# ===-----------------------------------------------------------------------===#
# MGP Device Context Primitives
# ===-----------------------------------------------------------------------===#


@register_internal("mgp.device.enable_peer_access")
@inline(.never)
def mgp_device_enable_peer_access():
    # A host without peer access still runs collectives: the kernels check
    # it at run time and fall back to slower paths.
    try:
        DeviceContext.enable_all_peer_access()
    except e:
        logger.warning(
            (
                "Failed to enable peer-to-peer GPU access. Collective"
                " operations will fall back to slower paths:"
            ),
            e,
        )


@register_internal("mgp.sync")
@inline(.never)
def mgp_sync(ctx: StateContext, dev_ctx: DeviceContext) raises:
    dev_ctx.synchronize()


@register_internal("mgp.device_wait")
@inline(.never)
def mgp_device_wait(
    ctx: StateContext,
    waiting_dev_ctx: DeviceContext,
    signaling_dev_ctx: DeviceContext,
) raises:
    # Enqueue a one-directional cross-stream dependency: the waiting context's
    # stream waits for the work already enqueued on the signaling context's
    # stream. Non-blocking on the host (unlike mgp.sync).
    waiting_dev_ctx.enqueue_wait_for(signaling_dev_ctx)


@register_internal("mgp.debug.print")
@inline(.never)
def mgp_debug_print[
    aDebugString: StaticString,
    bLabel: StaticString,
](ctx: StateContext) raises:
    var prefix = String()
    if bLabel:
        prefix = String(t"[{bLabel}] ")
    print(t"{prefix}{aDebugString}")


@register_internal("mgp.debug.print.int")
@inline(.never)
def mgp_debug_print_int[
    aLabel: StaticString,
](ctx: StateContext, value: Int):
    var prefix = String()
    if aLabel:
        prefix = String(t"[{aLabel}] ")
    print(t"{prefix}{value}")


@register_internal("mgp.debug.tensor.print")
@inline(.never)
def mgp_debug_tensor_print[
    spec_rank: Int,
    dtype: DType,
](
    buffer: OwnedByteBuffer,
    shape: IndexList[spec_rank],
    label_ptr: Pointer[mut=False, Byte, _],
    label_len: Int,
) raises:
    external_call["MGP_RT_DebugTensorPrint", NoneType](
        label_ptr,
        c_size_t(label_len),
        dtype,
        Pointer(to=shape.data),
        spec_rank,
        buffer.unsafe_ptr(),
        buffer.size(),
    )


# ===----------------------------------------------------------------------===#
# Additional expected primitives
# ===-----------------------------------------------------------------------===#


@inline(.always)
def get_simd_width_for_dtypes[
    dtypes: StaticTuple[DType, _], target: CompilationTarget
]() -> Int:
    comptime assert dtypes.size > 0

    var width = get_kernel_simd_width[dtypes[0], target]()

    comptime for i in range(dtypes.size - 1):
        width = max(get_kernel_simd_width[dtypes[i + 1], target](), width)

    return width


# ===-----------------------------------------------------------------------===#
# Mojo-C++ interop aliases
# ===-----------------------------------------------------------------------===#

# The purpose of these aliases is to make it easier to visually parse the
# interop. There is only one rule: Do not use types, always use OpaquePointer.
# This saves us from having to statically assert that a certain type has a
# specific byte size.

# AnyAsyncValueRef is a C++ struct. The runtime passes a reference to it.
# Therefore, we alias it to OpaquePointer which will have the same bitwidth as
# C++'s pointers.
comptime AnyAsyncValueRefPtr = OpaquePointer[MutAnyOrigin]


# Opaque stand-in for the C++ `M::MLRT::StateContext` type. Mojo never sees the
# layout of the C++ struct; this only gives the C pointer a distinct pointee
# type, mirroring how `DeviceContext` uses `_DeviceContextCpp`.
struct _StateContextCpp:
    pass


# Typed C pointer to the C++ state context. The default `UnsafeUntrackedOrigin`
# marks the pointee as living outside the Mojo program (its lifetime is managed
# by the C++ runtime), mirroring `_DeviceContextPtr`.
comptime _StateContextPtr[
    mut: Bool,
    //,
    origin: Origin[mut=mut] = UnsafeUntrackedOrigin[mut=mut],
] = Optional[Pointer[_StateContextCpp, origin]]

# `StateContextRef` is the pointer representation passed across the FFI boundary;
# Mojo never dereferences it directly.
comptime StateContextRef = _StateContextPtr[mut=True]


struct StateContext(ImplicitlyCopyable, RegisterPassable):
    """A Mojo handle to the C++ `M::MLRT::StateContext`.

    Wraps a C pointer to the C++ state context, mirroring how `DeviceContext`
    wraps a `_DeviceContextPtr`. Mojo never dereferences the pointer directly;
    all state-context operations are performed through external calls into the
    runtime.
    """

    var _handle: StateContextRef

    @inline(.always)
    def __init__(out self, handle: StateContextRef):
        """Builds the handle from the underlying C pointer.

        Args:
            handle: The C pointer to the C++ state context.
        """
        self._handle = handle

    @inline(.always)
    def cache_int(self, slot: Int, value: Int):
        """Caches an integer value in the state slot at the given index.

        Args:
            slot: The index of the state slot to write.
            value: The integer value to cache.
        """
        external_call["MGP_RT_SetCachedInt", NoneType](
            slot, self._handle, value
        )

    @inline(.always)
    def get_cached_int(self, slot: Int) -> Int:
        """Returns the integer value cached in the state slot at the given index.

        Args:
            slot: The index of the state slot to read.

        Returns:
            The cached integer value.
        """
        return external_call["MGP_RT_GetCachedInt", Int](slot, self._handle)

    @inline(.always)
    def get_cached_buffer(
        self, slot: Int
    ) -> Tuple[MutByteBuffer, AnyAsyncValueRef]:
        """Returns a reference to the buffer cached in the given state slot.

        Args:
            slot: The index of the state slot to read.

        Returns:
            A tuple of the buffer view and an owning `AsyncValue*` handle to the
            cached `TensorBufferRef`'s backing storage. The caller takes ownership
            of this reference.
        """
        var buffer_size: UInt64 = 0
        var buffer_data = Optional[OpaquePointer[MutUnsafeUntrackedOrigin]]()

        var async_value = external_call[
            "MGP_RT_GetCachedBuffer", _AsyncValuePtr[mut=True]
        ](
            slot,
            self._handle,
            Pointer(to=buffer_size),
            Pointer(to=buffer_data),
        )

        var buffer = _dynamic_tile(
            buffer_data.unsafe_value().unsafe_bitcast[Int8](),
            Index(Int(buffer_size)),
        )

        return {buffer, AnyAsyncValueRef(handle=async_value)}

    @inline(.always)
    def get_device_graph_cache(
        self,
    ) -> ref[MutUnsafeUntrackedOrigin] DeviceGraphCache:
        """Returns the device graph cache, creating it on first use.

        Unlike the state slots, the cache is not indexed: there is a single
        device graph cache per model. The state context holds it and outlives
        every execution, so the returned reference is untracked.

        Returns:
            A mutable reference to the model's device graph cache.
        """

        # Allocating and initializing in one step keeps creation indivisible, so
        # the state context can never publish storage that is not yet a usable
        # `DeviceGraphCache`.
        def create() -> Pointer[DeviceGraphCache, MutUnsafeUntrackedOrigin]:
            # Leaked because the state context takes over ownership; `destroy`
            # below pairs the pointer back up with this layout to release it.
            var cache = OwnedPointer(DeviceGraphCache())
            return cache^.unsafe_take_allocation().unsafe_leak()

        # The corresponding desructor function. Convert the raw pointer back to
        # an OwnedPointer for destruction.
        def destroy(cache: Pointer[DeviceGraphCache, MutUnsafeUntrackedOrigin]):
            _ = OwnedPointer(unsafe_from_raw_pointer=cache)

        return external_call[
            "MGP_RT_GetOrCreateDeviceGraphCache",
            Pointer[DeviceGraphCache, MutUnsafeUntrackedOrigin],
        ](self._handle, create, destroy)[]


# ===-----------------------------------------------------------------------===#
# MOGG primitives
# ===-----------------------------------------------------------------------===#


@always_inline
def mogg_launch_declarative[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *declared_arg_types) thin -> None,
    *Ts: DevicePassable,
](
    ctx: DeviceContext, config: Some[GridBlockExecutionConfig], *args: *Ts
) raises:
    """Compiles a declarative kernel's device function and launches it with
    the grid and block dims of `config`.

    Parameters:
        declared_arg_types: The argument types the device function declares.
        func: The device function.
        Ts: The types of the arguments the launch passes.

    Args:
        ctx: The device context to launch on.
        config: The kernel's launch configuration.
        args: The arguments the launch passes to the device function.

    Raises:
        If compiling or enqueuing the device function fails.
    """
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        compiled,
        *args,
        grid_dim=config.get_grid_dim(),
        block_dim=config.get_block_dim(),
    )


@register_internal("mogg.as_scalar")
@inline(.always)
def mogg_as_scalar(tensor: TileTensor) -> Scalar[tensor.dtype]:
    # Assumes that tensor is on the host!
    return tensor.unsafe_ptr().unsafe_load()


@register_internal("mogg.async.unpack")
@inline(.never)
def mogg_async_unpack[
    T: TrivialRegisterPassable
](async_ref: AnyAsyncValueRef) -> T:
    """
    Returns the value stored in the AnyAsyncValueRef.
    """
    var ptr = external_call[
        "MGP_RT_GetValueFromAsync", OpaquePointer[MutUnsafeUntrackedOrigin]
    ](async_ref.get_handle()).unsafe_bitcast[T]()

    return ptr[]


# ===-----------------------------------------------------------------------===#
# Value-returning async pack / ready / error primitives
# ===-----------------------------------------------------------------------===#


def mogg_async_pack_value(data: Int) -> AnyAsyncValueRef:
    """Packs an `Int` into a fresh async value."""
    return create_index_async_value(data)


def mogg_async_pack_value(data: Int64) -> AnyAsyncValueRef:
    """Packs an `Int64` into a fresh async value."""
    return create_si64_async_value(data)


def mogg_async_pack_value(data: Bool) -> AnyAsyncValueRef:
    """Packs a `Bool` into a fresh async value."""
    return create_i1_async_value(data)


def mogg_async_pack_value[
    spec_rank: Int
](data: IndexList[spec_rank]) -> AnyAsyncValueRef:
    """Packs an `IndexList` into a fresh async value."""
    return create_tensor_spec_async_value(data)


def mogg_async_pack_value(var data: OwnedByteBuffer) -> AnyAsyncValueRef:
    """Packs an `OwnedByteBuffer` into a fresh `AsyncValue[TensorBufferRef]`."""
    var ptr = data.unsafe_ptr()
    var n = data.size()

    # Transfer storage ownership to the newly constructed TensorBufferRef async
    # value.
    var storage = data^.take_storage()
    # AsyncValue *MGP_RT_CreateBufferRefAsyncValue(
    #     AsyncValue *storage, void *data, size_t size)
    var handle = external_call[
        "MGP_RT_CreateBufferRefAsyncValue", _AsyncValuePtr[mut=True]
    ](storage^.take_handle(), ptr, n)
    return AnyAsyncValueRef(handle=handle)


def mogg_async_pack_owned_tensor_value[
    spec_rank: Int,
](var data: OwnedTensor) -> AnyAsyncValueRef:
    """Packs an `OwnedTensor` into a fresh `AsyncValue[Tensor]`."""
    var shape = data.shape()
    var ptr = data.unsafe_ptr()
    var n = data.bytecount()

    # Transfer storage ownership to the newly constructed Tensor async value.
    var storage = data^.take_storage()
    # AsyncValue *MGP_RT_CreateTensorRefAsyncValue(
    #     AsyncValue *storage, void *data, size_t size, size_t rank,
    #     const size_t *shape, DType dtype)
    var handle = external_call[
        "MGP_RT_CreateTensorRefAsyncValue", _AsyncValuePtr[mut=True]
    ](
        storage^.take_handle(),
        ptr.unsafe_bitcast[NoneType](),
        n,
        spec_rank,
        Pointer(to=shape.data),
        data.dtype,
    )
    return AnyAsyncValueRef(handle=handle)


def mogg_async_pack_value(var data: DeviceGraph) -> AnyAsyncValueRef:
    """Packs a `DeviceGraph` into a fresh `AsyncValue[DeviceGraphRef]`."""
    # AsyncValue *MGP_RT_CreateAsyncDeviceGraphRefByTakingHandle(
    #     DeviceGraph *handle)
    var handle = external_call[
        "MGP_RT_CreateAsyncDeviceGraphRefByTakingHandle",
        _AsyncValuePtr[mut=True],
    ](data^.take_handle())
    return AnyAsyncValueRef(handle=handle)


def mogg_async_pack_value(
    var data: Some[Movable & Deinitable],
) -> AnyAsyncValueRef:
    """Packs a generic Mojo value into a fresh `AsyncValue[MojoValue]`.

    Uses `Some[Movable & Deinitable]` rather than an explicit type parameter so
    that non-copyable opaque values are accepted without an implicit copy and
    can be consumed with `data^`.
    """
    comptime Type = type_of(data)

    @inline(.nodebug)
    def erased_destructor(ptr: Pointer[UInt8, MutUnsafeUntrackedOrigin]):
        ptr.unsafe_bitcast[Type]().unsafe_deinit_pointee()

    var dst_ptr = external_call[
        "MGP_RT_MojoValueAllocateBuffer",
        Pointer[UInt8, MutUnsafeUntrackedOrigin],
    ](size_of[Type](), align_of[Type]())

    dst_ptr.unsafe_bitcast[Type]().unsafe_write(data^)

    # AsyncValue *MGP_RT_CreateOwnedAsyncMojoValue(
    #     void *data, void (*destructorFn)(void *))
    var handle = external_call[
        "MGP_RT_CreateOwnedAsyncMojoValue", _AsyncValuePtr[mut=True]
    ](dst_ptr, erased_destructor)
    return AnyAsyncValueRef(handle=handle)


def mogg_async_ready_value() -> AnyAsyncValueRef:
    """Returns a fresh chain `AsyncValue`."""
    var handle = external_call[
        "MGP_RT_CreateAsync_chain", _AsyncValuePtr[mut=True]
    ]()
    return AnyAsyncValueRef(handle=handle)


def mogg_async_error_value(
    err: Error, source_notes: String = ""
) -> AnyAsyncValueRef:
    """Returns a fresh error `AsyncValue`."""
    var error_message = String(err)
    if source_notes:
        error_message = String(t"\n{source_notes}\n\n{error_message}")
    var handle = external_call[
        "MGP_RT_AsyncRT_CreateAsync_Error", _AsyncValuePtr[mut=True]
    ](
        error_message.as_c_string_span(),
        error_message.byte_length(),
    )
    return AnyAsyncValueRef(handle=handle)


def mogg_assign_async_value(
    slot: AnyAsyncValueRefPtr, var value: AnyAsyncValueRef
):
    """Assigns `value` to the async output slot."""
    # void MGP_RT_AssignAsyncValue(AnyAsyncValueRef *slot, AsyncValue *src)
    external_call["MGP_RT_AssignAsyncValue", NoneType](
        slot, value.take_handle()
    )


@register_internal("mogg.tensor.__init__")
@inline(.always)
def mogg_tensor_init[
    LayoutType: TensorLayout,
    //,
    dtype: DType,
](
    bytes: MutByteBuffer,
    layout: LayoutType,
) -> TileTensor[
    dtype,
    LayoutType,
    MutUnsafeUntrackedOrigin,
]:
    """Returns the tensor of `dtype` elements in `bytes` with `layout`.

    Parameters:
        LayoutType: The layout type of the tensor.
        dtype: The element type of the tensor.

    Args:
        bytes: The tensor's storage.
        layout: The tensor's layout.

    Returns:
        The tensor.
    """
    debug_assert(
        bytes.num_elements() >= Int(layout.size()) * size_of[dtype](),
        "tensor bytes are smaller than the tensor's layout",
    )
    return bytes.bitcast[dtype]().reshape(layout)


@inline(.always)
def mogg_tensor_bytes(
    tensor: TileTensor[mut=True, address_space=.generic, ...]
) -> MutByteBuffer:
    """Returns the storage of the dense tensor `tensor` as bytes.

    Args:
        tensor: The tensor.

    Returns:
        The bytes of the tensor's elements.
    """
    return _dynamic_tile(
        tensor.unsafe_ptr().unsafe_bitcast[Int8](),
        IndexList[1](Int(tensor.layout.size()) * size_of[tensor.dtype]()),
    )


@inline(.always)
def _mogg_view[
    dtype: DType,
    shape_types: TypeList[Trait=CoordLike, ...],
    stride_types: TypeList[Trait=CoordLike, ...],
](
    ptr: Pointer[mut=True, Scalar[dtype], _],
    shape: IndexList,
    strides: IndexList,
) -> TileTensor[
    dtype,
    Layout[shape_types=shape_types, stride_types=stride_types],
    MutUnsafeUntrackedOrigin,
]:
    """Returns a view of `ptr` with the given layout types. Static dims keep
    their compile-time values, and dynamic dims come from `shape` and
    `strides`."""
    comptime ViewLayout = Layout[
        shape_types=shape_types, stride_types=stride_types
    ]
    return TileTensor[dtype, ViewLayout, MutUnsafeUntrackedOrigin](
        ptr=ptr.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        layout=ViewLayout(
            _index_list_to_static_coord[shape_types](shape),
            _index_list_to_static_coord[stride_types](strides),
        ),
    )


@inline(.always)
def _mogg_shape_and_strides(
    tensor: TileTensor,
) -> Tuple[
    IndexList[type_of(tensor).LayoutType.rank],
    IndexList[type_of(tensor).LayoutType.rank],
]:
    """Returns the runtime shape and strides of `tensor`."""
    comptime rank = type_of(tensor).LayoutType.rank
    var shape = IndexList[rank]()
    var strides = IndexList[rank]()
    comptime for d in range(rank):
        shape[d] = Int(tensor.layout.shape[d]())
        strides[d] = Int(tensor.layout.stride[d]())
    return (shape, strides)


@register_internal("mogg.async.join")
@inline(.never)
def mogg_async_check_task_error(mut error: Optional[Error]) raises:
    """Raises the captured error from an async task, if present.

    Raises:
        If an error was captured from the async task.
    """
    if error:
        raise error.take()


# Starts every error `mogg_format_kernel_error` formats.
comptime _KERNEL_ERROR_HEADER = 'An error occurred in kernel named "'


@register_internal("mogg.raise")
@inline(.never)
def mogg_format_kernel_error(
    kernel_name: String,
    error: Error,
    fusion_info: String = "",
    traceback: String = "",
) -> Error:
    """Format a kernel error with context (name, fusion info, source traceback).

    Called from MOGG ABI stub except handlers. The formatted error is re-raised
    and eventually caught by the outer MGP region's except handler.
    """
    var msg = (
        String(_KERNEL_ERROR_HEADER) + kernel_name + '":\n' + String(error)
    )
    if fusion_info:
        msg += String(t"\n\nFusion info:\n{fusion_info}")
    if traceback:
        msg += String(t"\n\nSource Traceback:\n{traceback}")
    return Error(msg)


@register_internal("mogg.format_region_error")
@inline(.never)
def mogg_format_region_error(
    region_name: String,
    error: Error,
) -> Error:
    """Format a region error with the entry point name prefix.

    Called from MGP ABI stub except handlers after catching a kernel error.
    A kernel error already names its kernel, so it passes through as is.
    """
    var message = String(error)
    if message.startswith(_KERNEL_ERROR_HEADER):
        return Error(message^)
    return Error(
        String('An error occurred in kernel entry point named "')
        + region_name
        + '":\n'
        + message
    )


# ===-----------------------------------------------------------------------===#
# MGP primitives
# ===-----------------------------------------------------------------------===#


@register_internal("mgp.buffer.get_cached")
@inline(.never)
def mgp_buffer_get_cached(
    ctx: StateContext,
    buffer_slot: Int,
) -> OwnedByteBuffer:
    """
    Get a reference to the cached buffer, retaining its backing storage.
    """
    var ptr, storage = ctx.get_cached_buffer(buffer_slot)
    # cached is (view, mem_handle); fold the cached buffer's memory handle into
    # the composite's storage by retaining it.
    return OwnedByteBuffer(ptr, storage^)


@register_internal("mgp.assert")
@inline(.never)
def mgp_assert(cond: Bool, msg: String) raises:
    """
    Raises an error when the input condition is not true.
    """
    if unlikely(not cond):
        raise Error(msg)


def all_zeros(indices: IndexList) -> Bool:
    comptime for i in range(indices.size):
        if indices[i] != 0:
            return False
    return True


# ===----------------------------------------------------------------------===#
# Affine view kernels
# ===----------------------------------------------------------------------===#

comptime _CoordDimValue[t: CoordLike]: Int = (
    t.static_value
) if t.is_static_value else -1
"""A dim type as a plain `Int`, `-1` where the dim is dynamic."""


comptime _CoordTypesEqual[
    a: TypeList[Trait=CoordLike, ...], b: TypeList[Trait=CoordLike, ...]
]: Bool = a.reduce_idx[a.length == b.length, _CoordTypesEqualReducer[b, ...]]
"""Replaces equality on the old sentinel-encoded shapes: two Coords'
element types match iff each component pair is both-static-and-equal
or both-dynamic."""


comptime _CoordTypesEqualReducer[
    b: TypeList[Trait=CoordLike, ...], Prev: Bool, Element: CoordLike, idx: Int
]: Bool = Prev and (
    Element.is_static_value == b[idx].is_static_value
    and (
        not Element.is_static_value
        or Element.static_value == b[idx].static_value
    )
)


def _reshape_types_sentinels[
    rank: Int, shape: TypeList[Trait=CoordLike, ...]
]() -> IndexList[rank]:
    # The shape's dim types as a runtime `IndexList` (a dynamic dim becomes
    # -1, the old sentinel encoding), so the helpers below can run the same
    # plain comparisons they always did; constant-folded at comptime calls.
    var result = IndexList[rank]()
    comptime for i in range(rank):
        comptime if shape[i].is_static_value:
            result[i] = shape[i].static_value
        else:
            result[i] = -1
    return result


def _reshape_num_dynamic_non_ones[
    shape: TypeList[Trait=CoordLike, ...]
]() -> Int:
    # Count of dynamic dims among the non-1 dims.
    var n = 0
    comptime for i in range(shape.length):
        comptime if not shape[i].is_static_value:
            n += 1
    return n


def _reshape_common_prefix[
    a: TypeList[Trait=CoordLike, ...], b: TypeList[Trait=CoordLike, ...]
]() -> Int:
    # Length of the leading run of dims STATICALLY equal in both shapes. A
    # dynamic dim never matches -- two distinct dynamic dims are not known
    # equal -- so it ends the run.
    comptime rank = min(a.length, b.length)
    comptime av = _reshape_types_sentinels[rank, a]()
    comptime bv = _reshape_types_sentinels[rank, b]()
    var n = 0
    for i in range(rank):
        if av[i] < 0 or bv[i] < 0 or av[i] != bv[i]:
            break
        n += 1
    return n


def _reshape_common_suffix[
    a: TypeList[Trait=CoordLike, ...],
    b: TypeList[Trait=CoordLike, ...],
    avoid: Int,
]() -> Int:
    # Length of the trailing run of dims statically equal in both shapes, not
    # overlapping the `avoid` dims already claimed as a common prefix.
    comptime la = a.length
    comptime lb = b.length
    comptime av = _reshape_types_sentinels[la, a]()
    comptime bv = _reshape_types_sentinels[lb, b]()
    var m = (la if la < lb else lb) - avoid
    var n = 0
    for i in range(m):
        var v1 = av[la - 1 - i]
        var v2 = bv[lb - 1 - i]
        if v1 < 0 or v2 < 0 or v1 != v2:
            break
        n += 1
    return n


def _reshape_same_dropping_ones[
    a: TypeList[Trait=CoordLike, ...], b: TypeList[Trait=CoordLike, ...]
]() -> Bool:
    # True iff a and b have identical non-(-1) dims in the same order, i.e.
    # the reshape only inserts/removes size-1 dims. Bounded loop
    # (comptime-safe): each iteration consumes at least one non-1 dim from
    # each side.
    comptime av = _reshape_types_sentinels[a.length, a]()
    comptime bv = _reshape_types_sentinels[b.length, b]()
    var ai = 0
    var bi = 0
    for _iter in range(a.length + b.length + 1):
        while ai < a.length and av[ai] == 1:
            ai += 1
        while bi < b.length and bv[bi] == 1:
            bi += 1
        if ai >= a.length or bi >= b.length:
            return ai >= a.length and bi >= b.length
        if av[ai] != bv[bi]:
            return False
        ai += 1
        bi += 1
    return True


def _reshape_num_non_ones[
    shape: TypeList[Trait=CoordLike, ...], upto: Int
]() -> Int:
    # Count of non-1 dims in shape[0:upto]. A dynamic dim is never statically
    # known to be 1, so it counts as non-1.
    comptime sv = _reshape_types_sentinels[shape.length, shape]()
    var n = 0
    for i in range(min(upto, shape.length)):
        if sv[i] != 1:
            n += 1
    return n


def _reshape_nth_non_one_pos[
    shape: TypeList[Trait=CoordLike, ...], k: Int
]() -> Int:
    # Position of the k-th (0-indexed) non-1 dim in `shape`, or `shape.length`
    # when there is none. A dynamic dim counts as non-1.
    comptime sv = _reshape_types_sentinels[shape.length, shape]()
    var count = 0
    for i in range(shape.length):
        if sv[i] != 1:
            if count == k:
                return i
            count += 1
    return shape.length


@register_internal("mogg.index.reshape")
@inline(.always)
def mogg_index_reshape[
    to_rank: Int,
](
    index: Coord,
    from_shape: Coord[...],
    to_shape: Coord[...],
) -> DynamicCoord[
    DType.int, to_rank
]:
    # Reindex `index` (a point in the from-shape) to the point in the to-shape
    # with the same row-major linear offset. Backs `mogg.index.reshape`: the
    # per-index (store-side) counterpart of the whole-tensor
    # `mogg.tensor.create.reshape` view, used for a reshape fused into an
    # epilogue's store. `from_shape`/`to_shape` carry each dim twice: its
    # static-vs-dynamic split in the Coord's element types, and its runtime
    # value in the component itself (a static dim's folds to a constant).
    #
    # A single primitive serves both the static and dynamic reshape: a comptime
    # check picks the cheapest reindexing the static dims allow, and any path
    # they fully determine reads no runtime extent, so the backend DCEs them
    # down to exactly the static code -- there is no separate primitive.
    comptime from_rank = type_of(index).rank
    comptime assert (
        from_rank == type_of(from_shape).rank
    ), "index must have from_shape's rank"
    comptime assert (
        to_rank == type_of(to_shape).rank
    ), "to_rank must be to_shape's rank"
    comptime from_types = type_of(from_shape).Ts
    comptime to_types = type_of(to_shape).Ts
    var out = DynamicCoord[DType.int, to_rank]()

    # Fast path: identity -- no remap. Guarded like the unit-shuffle path below:
    # with two or more dynamic non-1 dims, equal STATIC shapes don't imply equal
    # runtime shapes (`[A, B]` and `[B, A]` both read as `[-1, -1]`), so a
    # reorder would be mistaken for a no-op. With at most one, the static dims
    # match and element-count forces the lone dynamic dim equal, so it is a true
    # identity.
    comptime if _CoordTypesEqual[from_types, to_types] and (
        _reshape_num_dynamic_non_ones[from_types]() <= 1
    ):
        comptime for i in range(to_rank):
            out.replace_dynamic[i](Scalar[DType.int](Int(index[i])))
        return out

    # Fast path: from and to differ only by inserted/removed size-1 dims -- a
    # pure positional remap (the k-th non-1 dim of `to` takes the k-th non-1 dim
    # of `from`; every size-1 dim of `to` is index 0), with none of the
    # (de)linearize arithmetic below and no shape extents read at all. Guarded to
    # at most one dynamic non-1 dim: two or more distinct dynamic dims are
    # indistinguishable in the static shape, so a genuine
    # reorder like [A, B] -> [B, A] would be misread as a no-op; those fall
    # through to the general path, which relinearizes them correctly.
    comptime if _reshape_same_dropping_ones[from_types, to_types]() and (
        _reshape_num_dynamic_non_ones[from_types]() <= 1
    ):
        comptime for j in range(to_rank):
            comptime if not (
                to_types[j].is_static_value and to_types[j].static_value == 1
            ):
                comptime k = _reshape_num_non_ones[to_types, j]()
                comptime fp = _reshape_nth_non_one_pos[from_types, k]()
                out.replace_dynamic[j](Scalar[DType.int](Int(index[fp])))
        return out

    # General case, restricted to the DIFFERING middle: a collapse (merge) or
    # expand (split) touches only a contiguous run of dims, so a leading and
    # trailing run of statically-identical dims passes straight through and only
    # the merged/split dims are (de)linearized. Each extent uses the static dim
    # where known (comptime, so it folds) and the runtime dim only where it is
    # dynamic; a fully static -- or outermost-only-dynamic -- reshape reads no
    # runtime extent, so the backend drops the runtime reads.
    comptime p = _reshape_common_prefix[from_types, to_types]()
    comptime s = _reshape_common_suffix[from_types, to_types, p]()

    comptime for i in range(p):
        out.replace_dynamic[i](Scalar[DType.int](Int(index[i])))
    comptime for i in range(s):
        out.replace_dynamic[to_rank - 1 - i](
            Scalar[DType.int](Int(index[from_rank - 1 - i]))
        )

    # The prefix and suffix can cover all of one side, as in [4, D] -> [4] with
    # D == 1 at runtime. The other side's middle dims then all have extent 1:
    # with no `to` middle there is nothing left to write, and with no `from`
    # middle the linear offset is 0.
    comptime if p + s < to_rank:
        # Ravel the middle `from` dims to their shared row-major linear
        # offset. The inner dims scale the stride (static extent where known,
        # else the runtime one); the outermost middle dim only contributes its
        # index, so its extent -- even if dynamic -- is never read.
        var linear: Int = 0
        comptime if p + s < from_rank:
            var from_stride: Int = 1
            comptime for i in range(from_rank - s - 1, p, -1):
                linear += Int(index[i]) * from_stride
                comptime if from_types[i].is_static_value:
                    from_stride *= from_types[i].static_value
                else:
                    from_stride *= Int(from_shape[i])
            linear += Int(index[p]) * from_stride

        # Unravel onto the middle `to` dims; the outermost takes the remaining
        # quotient with no (redundant) modulo, so its extent is never read.
        var to_stride: Int = 1
        comptime for j in range(to_rank - s - 1, p, -1):
            comptime if to_types[j].is_static_value:
                comptime sd = to_types[j].static_value
                out.replace_dynamic[j](
                    Scalar[DType.int]((linear // to_stride) % sd)
                )
                to_stride *= sd
            else:
                out.replace_dynamic[j](
                    Scalar[DType.int]((linear // to_stride) % Int(to_shape[j]))
                )
                to_stride *= Int(to_shape[j])
        out.replace_dynamic[p](Scalar[DType.int](linear // to_stride))
    return out


@register_internal("mogg.index.slice.select")
@inline(.always)
def mogg_index_slice_select[
    static_starts: Coord,
    static_steps: Coord,
](
    index: Coord,
    in_shape: Coord[...],
    out_shape: Coord[...],
) -> Tuple[
    DynamicCoord[DType.int, type_of(index).rank], Bool
]:
    """Maps an index into a slice's input to the index into its output.

    Backs `mogg.index.slice.select`, whose body runs at the returned index
    only where the slice selects `index`. The slice follows `mo.slice`: a
    start resolves against its input dim the numpy way, and the output shape
    bounds the slice, so stops are never read. `in_shape`/`out_shape` carry
    each dim's static-vs-dynamic split in their element types and its runtime
    value in the component itself; a dim the static bounds and shapes prove
    unsliced costs nothing.

    Parameters:
        static_starts: The slice's start per dim, as written.
        static_steps: The slice's positive step per dim.

    Args:
        index: An index into the slice's input.
        in_shape: The slice's input shape.
        out_shape: The slice's output shape.

    Returns:
        The index into the slice's output, and whether the slice selects
        `index` at all. The index means nothing where it does not.
    """
    comptime rank = type_of(index).rank
    comptime assert (
        type_of(in_shape).rank == rank and type_of(out_shape).rank == rank
    ), "index, in_shape and out_shape must have the same rank"
    comptime in_types = type_of(in_shape).Ts
    comptime out_types = type_of(out_shape).Ts
    var result = rebind[DynamicCoord[DType.int, rank]](
        index.make_dynamic[DType.int]()
    )
    var in_slice = True
    comptime for d in range(rank):
        comptime start = (
            Int(static_starts[d]) if static_starts.Ts[d].is_static_value else -1
        )
        comptime step = Int(static_steps[d])
        comptime n_in = _CoordDimValue[in_types[d]]
        comptime n_out = _CoordDimValue[out_types[d]]
        comptime unsliced = start == 0 and step == 1 and n_in != -1 and (
            n_in == n_out
        )
        comptime if not unsliced:
            var in_dim: Int
            comptime if n_in != -1:
                in_dim = n_in
            else:
                in_dim = Int(in_shape[d])
            var out_dim: Int
            comptime if n_out != -1:
                out_dim = n_out
            else:
                out_dim = Int(out_shape[d])
            # Numpy's start resolution, which `MOToMAP` already applied where
            # the dim is static: from the end if negative, then clamped to 0.
            # A start past the end needs no clamp, since `out_dim` is then 0.
            # Nor does a negative start whose clamp a static `n_out` rules
            # out: it fires only on an input dim too short to hold `n_out`
            # elements `step` apart, and the bound check below trusts `n_out`
            # already.
            var s = start
            comptime if start < 0:
                comptime clamp_needed = (
                    n_out == -1 or (n_out - 1) * step + 1 < -start
                )
                comptime if clamp_needed:
                    s = max(start + in_dim, 0)
                else:
                    s = start + in_dim
            var offset = Int(index[d]) - s
            comptime if step != 1:
                in_slice = in_slice and offset % step == 0
            var j = offset // step
            # Unsigned, a negative index wraps past `out_dim`: one compare.
            in_slice = in_slice and UInt(j) < UInt(out_dim)
            result.replace_dynamic[d](Scalar[DType.int](j))
    return (result, in_slice)


@register_internal("mogg.index.concat.select")
@inline(.always)
def mogg_index_concat_select[
    dtype: DType,
    width: Int,
    axis: Int,
    InputsFnType: ImplicitlyCopyable
    & def[input_index: Int](Coord) -> SIMD[dtype, width],
](index: Coord, inputs_fn: InputsFnType, sizes: Coord) -> SIMD[dtype, width]:
    """Returns the `width` lanes of a concat at `index`, read from its inputs.

    Backs `mogg.index.concat.select`: picks the input holding `index`, as the
    fused concat kernel does, and reads it there through
    `inputs_fn[r]` at the index rebased into input `r`. The vector must stay
    inside that input, which the kernel launch guarantees along the
    innermost axis by running only widths that divide every input's
    extent.

    Parameters:
        dtype: The element type the inputs yield.
        width: The number of lanes read.
        axis: The concat axis, normalized.
        InputsFnType: The type of `inputs_fn`.

    Args:
        index: An index into the concat's output.
        inputs_fn: Reads `width` lanes of input `input_index` at an index
            into that input.
        sizes: The axis extent of every input, static where known.

    Returns:
        The concat's `width` lanes at `index`.
    """
    comptime rank = type_of(index).rank
    comptime num_inputs = type_of(sizes).rank
    comptime assert 0 <= axis < rank, "axis must be a dim of index"
    # Along the innermost axis a vector's lanes run along the concat axis, so
    # all of them must stay inside the input read; along an outer axis they
    # share the coordinate there.
    comptime lanes = width if axis == rank - 1 else 1
    var k = Int(index[axis])
    var offset = 0
    comptime for r in range(num_inputs - 1):
        var size = Int(sizes[r])
        if k - offset < size:
            _assert_inside_concat_input[lanes](k - offset, size, r)
            return inputs_fn[r](
                index.replace[axis](Scalar[DType.int](k - offset))
            )
        offset += size
    # The last input holds whatever the others leave.
    comptime last = num_inputs - 1
    _assert_inside_concat_input[lanes](k - offset, Int(sizes[last]), last)
    return inputs_fn[last](index.replace[axis](Scalar[DType.int](k - offset)))


@always_inline
def _assert_inside_concat_input[lanes: Int](k: Int, size: Int, input: Int):
    debug_assert(
        k + lanes <= size,
        "concat select reads past the end of input ",
        input,
    )


# ===----------------------------------------------------------------------===#
# POP operations
# ===----------------------------------------------------------------------===#


@register_internal("pop.select")
@inline(.always)
def select[
    T: TrivialRegisterPassable
](cond: Bool, true_case: T, false_case: T) -> T:
    if cond:
        return true_case

    return false_case


@register_internal("pop.simd.select")
@inline(.always)
def simd_select[
    T: TrivialRegisterPassable
](cond: Bool, true_case: T, false_case: T) -> T:
    return select(cond, true_case, false_case)


# ===-----------------------------------------------------------------------===#
# MOGG elementwise / view primitives
# ===-----------------------------------------------------------------------===#


@register_internal("mogg.call.foreach")
def _foreach[
    Lambda: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    MaxSimdWidth: CoordLike = ComptimeInt[0],
    //,
    *,
    simd_width: Int,
    _trace_name: StaticString = "mogg.foreach",
](
    shape: Coord,
    lambda_: Lambda,
    ctx: DeviceContext,
    max_simd_width: MaxSimdWidth = MaxSimdWidth(),
) raises:
    """Call `lambda_` once per index in `shape`; `lambda_` does its own store.

    Unlike `foreach_fusion`, this forwards straight to `elementwise[...]`
    with no intermediate adapter: the closure already captures its own
    tensors and does its own load-compute-store round trip.

    The width must divide `max_simd_width`. A static limit caps
    `simd_width` at compile time to its largest power-of-two
    divisor. A run-time one picks, at launch, the widest of
    `simd_width`, half of it, and so on down to 1, that divides
    it: one kernel per step, compiled only when the limit is dynamic.

    Parameters:
        Lambda: The per-index closure's concrete type.
        MaxSimdWidth: The type of `max_simd_width`, static (`Idx[n]`) or
            dynamic (`Scalar[DType.int]`).
        simd_width: The SIMD width to use when the limit allows it.
        _trace_name: Name of the executed operation displayed in the trace.

    Args:
        shape: The iteration domain; `lambda_` is called once per index.
        lambda_: The per-index closure, capturing its own input/output
            tensors.
        ctx: The call context (forward this from the custom operation).
        max_simd_width: A number every width must divide; 0, the default,
            allows any width.
    """
    # `min(simd_width, limit & -limit)` divides the limit only when both are
    # powers of two.
    comptime assert (
        simd_width & (simd_width - 1) == 0
    ), "simd_width must be a power of two"
    # TODO(GEX-4610): `_graph_blob_foreach` copies this width selection; share
    # it.
    comptime if MaxSimdWidth.is_static_value:
        comptime limit = MaxSimdWidth.static_value
        comptime width = simd_width if limit == 0 else min(
            simd_width, limit & -limit
        )
        elementwise[
            simd_width=width,
            _trace_description=_trace_name,
            pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
        ](lambda_, shape, ctx)
    else:
        var limit = Int(max_simd_width.value())
        comptime steps = Int(bit_width(Scalar[DType.int](simd_width)))
        comptime for step in range(steps):
            comptime width = simd_width >> step
            comptime if width == 1:
                elementwise[
                    simd_width=1,
                    _trace_description=_trace_name,
                    pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
                ](lambda_, shape, ctx)
            else:
                if limit % width == 0:
                    elementwise[
                        simd_width=width,
                        _trace_description=_trace_name,
                        pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
                    ](lambda_, shape, ctx)
                    return


# A graph blob runs the device code of several calls as one launch on every
# thread of the device. Its kernel runs each call only on the threads that
# `_graph_blob_is_thread_active` accepts, and every thread waits at a
# `_graph_blob_barrier` between calls. Each target implements these primitives
# through its MAX plugin. On a target that doesn't, the host primitive is a
# compile-time error, and so are the device primitives on a GPU; elsewhere,
# such as in a kernel body elaborated for the host, the device primitives
# abort.
comptime _NO_GRAPH_BLOBS = (
    "graph blobs are not supported on this target; leave"
    " max-debug.graph-blob-max-calls unset or 0"
)


@register_internal("mogg.graph_blob.launch_config")
def _graph_blob_launch_config(ctx: DeviceContext) -> GridBlockLaunchConfig:
    """Returns the launch configuration for a graph blob on `ctx`'s device:
    launch on every thread of every core.

    Args:
        ctx: The device context the blob launches on.

    Returns:
        The blob's launch configuration.
    """
    comptime plugin = MaxPluginForTarget[ctx.target]
    comptime assert plugin._handles_graph_blobs, _NO_GRAPH_BLOBS
    return plugin.whole_device_launch_config()


# TODO(GEX-4497): Once a call can run on blocks with gaps between them, or on
# some of each block's threads, the encoding depends on the target. Take it
# from the calls' configuration type, which knows its target, rather than
# from a lookup of the accelerator at run time.
@register_internal("mogg.graph_blob.active_threads")
def _graph_blob_active_threads(
    grid_dim: Dim, block_dim: Dim, launch_grid_dim: Dim, launch_block_dim: Dim
) raises -> Int32:
    """Returns what a graph blob's kernel needs to know about a call
    launched on `grid_dim` and `block_dim`, as a kernel argument.

    The host computes it, where the device's MAX plugin doesn't apply. For
    now every target encodes it the same way, because a call runs on the
    first blocks of the launch, as many as its own grid has, and on all
    threads of each.

    Args:
        grid_dim: The grid of the call's own launch configuration.
        block_dim: The block dims of the call's own launch configuration.
        launch_grid_dim: The grid of the blob's launch.
        launch_block_dim: The block dims of the blob's launch.

    Returns:
        The number of blocks the call runs on.

    Raises:
        If the call's grid isn't one-dimensional or has more blocks than the
        launch, or if its block dims aren't the launch's.
    """
    if grid_dim.y() * grid_dim.z() != 1:
        raise Error(
            "an op in a graph blob runs on a one-dimensional grid, but got ",
            grid_dim,
        )
    if grid_dim.x() > launch_grid_dim.x():
        raise Error(
            "an op in a graph blob runs on at most ",
            launch_grid_dim.x(),
            " blocks, but got ",
            grid_dim.x(),
        )
    if (
        block_dim.x() != launch_block_dim.x()
        or block_dim.y() != launch_block_dim.y()
        or block_dim.z() != launch_block_dim.z()
    ):
        raise Error(
            "an op in a graph blob runs every thread of its blocks, ",
            launch_block_dim,
            ", but got ",
            block_dim,
        )
    return Int32(grid_dim.x())


# TODO(GEX-4497): A call runs on the first blocks of the launch, as many as
# its own grid has, with every thread of each, so a block count describes it.
# Pass each call's own thread mask instead once an op needs a core set with
# gaps or only some of a core's threads, as NeoDriver's configurations can
# describe.
@register_internal("mogg.graph_blob.is_thread_active")
@always_inline
def _graph_blob_is_thread_active(active: Int32) -> Bool:
    """Returns whether the calling thread runs the call with `active`.

    Args:
        active: The call's `_graph_blob_active_threads`: the number of blocks
            it runs on, from the start of the launch's grid.

    Returns:
        Whether the calling thread's block is one the call runs on.
    """
    comptime if CurrentMaxPlugin._handles_graph_blobs:
        return CurrentMaxPlugin.graph_blob_is_thread_active(active)
    else:
        comptime assert not CompilationTarget().is_gpu(), _NO_GRAPH_BLOBS
        abort(_NO_GRAPH_BLOBS)


@register_internal("mogg.graph_blob.barrier")
@always_inline
def _graph_blob_barrier():
    """Waits until every thread of every block in the launch reaches it.

    Writes made before the barrier are visible to every thread after it. Every
    thread the launch runs must call it, so it can't sit under a condition
    that some threads skip.
    """
    comptime if CurrentMaxPlugin._handles_graph_blobs:
        CurrentMaxPlugin.graph_blob_barrier()
    else:
        comptime assert not CompilationTarget().is_gpu(), _NO_GRAPH_BLOBS
        abort(_NO_GRAPH_BLOBS)


@register_internal("mogg.graph_blob.foreach")
@always_inline
def _graph_blob_foreach[
    MaxSimdWidth: CoordLike = ComptimeInt[0],
    //,
    dtypes: StaticTuple[DType, _],
](
    shape: Coord,
    func: Some[def[width: Int, alignment: Int = 1](Coord) -> None],
    max_simd_width: MaxSimdWidth = MaxSimdWidth(),
):
    """Calls `func` on every index of `shape`, as a generated elementwise
    kernel in a graph blob does.

    Every thread of the launch calls it and runs its own share of the indices
    through the target's MAX plugin; a thread with no share returns at once.
    It doesn't wait for the other threads, so a call that reads what `func`
    writes runs after a barrier.

    The full SIMD width is that of `dtypes` on the target the kernel compiles
    for, and must divide `max_simd_width`, as for `_foreach`. A static limit
    caps the width at compile time to its largest power-of-two divisor. A
    run-time one picks the widest of the full width, half of it, and so on
    down to 1, that divides it.

    Parameters:
        MaxSimdWidth: The type of `max_simd_width`, static (`Idx[n]`) or
            dynamic (`Scalar[DType.int]`).
        dtypes: Every dtype the body touches.

    Args:
        shape: The indices to run `func` on.
        func: The body, called with the index of the first element it covers,
            at `width` elements of one row.
        max_simd_width: A number every width must divide; 0, the default,
            allows any width.
    """
    comptime if not CurrentMaxPlugin._handles_graph_blobs:
        comptime assert not CompilationTarget().is_gpu(), _NO_GRAPH_BLOBS
        abort(_NO_GRAPH_BLOBS)

    comptime simd_width = get_simd_width_for_dtypes[
        dtypes, CompilationTarget()
    ]()
    # `min(simd_width, limit & -limit)` divides the limit only when both are
    # powers of two.
    comptime assert (
        simd_width & (simd_width - 1) == 0
    ), "simd_width must be a power of two"
    # TODO(GEX-4610): A copy of `_foreach`'s width selection; share it.
    comptime if MaxSimdWidth.is_static_value:
        comptime limit = MaxSimdWidth.static_value
        comptime width = simd_width if limit == 0 else min(
            simd_width, limit & -limit
        )
        CurrentMaxPlugin.elementwise_device_fn[width](func, shape)
    else:
        var limit = Int(max_simd_width.value())
        comptime steps = Int(bit_width(Scalar[DType.int](simd_width)))
        comptime for step in range(steps):
            comptime width = simd_width >> step
            if width == 1 or limit % width == 0:
                CurrentMaxPlugin.elementwise_device_fn[width](func, shape)
                return


@inline(.always)
def pow2_divisor_of_dims(dims: Coord) -> Int:
    """Returns the largest power of two dividing every dim in `dims`.

    It is the lowest set bit of the dims' OR, which is also that of their
    GCD, without computing the GCD.

    Args:
        dims: The dims, read at run time.

    Returns:
        The power of two, or 0 when every dim is 0, which no width limits.
    """
    var bits = 0
    comptime for i in range(type_of(dims).rank):
        bits |= Int(dims[i])
    return bits & -bits


@register_internal("mogg.call.rowwise")
def _rowwise[
    Body: RowBody,
    MaxSimdWidth: CoordLike = ComptimeInt[0],
    //,
    SimdMonoid: ReduceOp,
    dtype: DType,
    accum: DType,
    *,
    axis: Int,
    num_phases: Int,
    computationally_expensive: Bool,
    dtype_size: Int,
](
    body: Body,
    shape: Coord,
    ctx: DeviceContext,
    max_simd_width: MaxSimdWidth = MaxSimdWidth(),
) raises:
    """Runs a Row API body once per row of `shape` along `axis`.

    The width must divide `max_simd_width`, as for `_foreach`: a static
    limit caps it at compile time, a run-time one picks it at launch.

    Parameters:
        Body: The body's concrete type.
        SimdMonoid: The fold monoid whose state, at width 1, and
            `_simd_budget_hint` pick the SIMD width.
        dtype: The element type of the input the folds walk.
        accum: The type the folds' contributions are computed in.
        axis: The reduced axis.
        num_phases: 1 for a reduce-shaped body, which writes one value per
            row; for a normalize-shaped body, which writes every element,
            one per fold plus one for the write.
        computationally_expensive: Whether the body's per-element work is
            expensive enough to change the GPU block tier's threshold:
            always for a normalize-shaped body, as every hand-written
            normalization sets it; for a reduce-shaped body, when its
            per-element cost reaches the compiler's threshold or a fold
            keeps several fields (as argmax).
        dtype_size: For a normalize-shaped body whose folds each keep one
            field (as rms_norm and softmax), the byte size of `dtype`,
            which lets a long row split across blocks; else 0 (as
            layer_norm, and every reduce-shaped body).

    Args:
        body: The per-row body.
        shape: The iteration domain.
        ctx: The call context (forward this from the custom operation).
        max_simd_width: A number every width must divide; 0, the default,
            allows any width.
    """
    comptime simd_width = pick_simd_width[
        SimdMonoid, ctx.target, SimdMonoid._simd_budget_hint, dtype, accum
    ]()
    comptime if MaxSimdWidth.is_static_value:
        comptime limit = MaxSimdWidth.static_value
        comptime width = simd_width if limit == 0 else min(
            simd_width, limit & -limit
        )
        launch[
            axis=axis,
            simd_width=width,
            num_phases=num_phases,
            computationally_expensive=computationally_expensive,
            dtype_size=dtype_size,
            # The widest power of two the limit allows, which may exceed
            # `width`: the CPU path widens its accumulator up to it.
            max_simd_width=0 if limit == 0 else limit & -limit,
        ](body, shape, ctx)
    else:
        var limit = Int(max_simd_width.value())
        comptime steps = Int(bit_width(Scalar[DType.int](simd_width)))
        comptime for step in range(steps):
            comptime width = simd_width >> step
            # On CPU, a limit that allows the widened accumulator too (0, or
            # a multiple of it) launches uncapped, as no limit does. A limit
            # between the two keeps `width` as its cap.
            comptime if step == 0 and ctx.target.is_cpu():
                if (
                    limit == 0
                    or limit % (width * CPU_WIDE_ACCUMULATOR_FACTOR) == 0
                ):
                    launch[
                        axis=axis,
                        simd_width=width,
                        num_phases=num_phases,
                        computationally_expensive=computationally_expensive,
                        dtype_size=dtype_size,
                    ](body, shape, ctx)
                    return
            if width == 1 or limit % width == 0:
                launch[
                    axis=axis,
                    simd_width=width,
                    num_phases=num_phases,
                    computationally_expensive=computationally_expensive,
                    dtype_size=dtype_size,
                    max_simd_width=width,
                ](body, shape, ctx)
                return


@register_internal("mogg.rowwise.splat_lane")
@inline(.always)
def _rowwise_splat_lane[
    params: ContextParams,
    accum: DType,
    dtype: DType,
    axis: Int,
    rank: Int,
    AxisSize: CoordLike,
    keep_tile: Bool,
    value_dtype: DType,
    //,
](
    row: Row[params, accum, dtype, axis, rank, AxisSize, keep_tile],
    value: SIMD[value_dtype, params.emit_tile_width],
) -> SIMD[value_dtype, params.simd_width]:
    """Spreads a per-row value over the width of the row's folds.

    Parameters:
        params: The launch's context parameters.
        accum: The type the row's folds accumulate in.
        dtype: The row's element type.
        axis: The reduced axis.
        rank: The rank of the iteration domain.
        AxisSize: The reduced-axis length's type.
        keep_tile: Whether the Row keeps its tile in registers between phases.
        value_dtype: The value's element type.

    Args:
        row: The row the value belongs to.
        value: The per-row value, one lane per row.

    Returns:
        The value at the folds' width.
    """
    return row.splat_lane(value)


comptime _MoggSliceStrideTypesTabulator[
    input_stride_types: TypeList[Trait=CoordLike, ...],
    step_types: TypeList[Trait=CoordLike, ...],
    idx: Int,
]: CoordLike = ComptimeInt[
    input_stride_types[idx].static_value * step_types[idx].static_value
] if input_stride_types[
    idx
].is_static_value and step_types[
    idx
].is_static_value else Scalar[
    DType.int
]

comptime _MoggSliceStrideTypes[
    rank: Int,
    input_stride_types: TypeList[Trait=CoordLike, ...],
    step_types: TypeList[Trait=CoordLike, ...],
] = TypeList.Tabulate[
    rank, _MoggSliceStrideTypesTabulator[input_stride_types, step_types, _]
]()


def _dense_row_major_anchor_stride[
    rank: Int,
    shape: TypeList[Trait=CoordLike, ...],
    strides: TypeList[Trait=CoordLike, ...],
]() -> Int:
    """Returns a stride that every dynamic stride of this layout is a whole
    multiple of, or 0 when no such stride can be established.

    Walks outward from the innermost dimension for as long as
    `stride[k] == shape[k + 1] * stride[k + 1]` holds with every term static,
    and returns the outermost stride of that run. Strides reaching a kernel are
    dense row-major strides, possibly permuted by a transpose or scaled by a
    slice step, and all three keep every outer stride a whole multiple of the
    innermost dense-chain stride. A layout that is broadcast, permuted or
    step-scaled across the run fails the equality and yields 0.
    """
    comptime sv = _reshape_types_sentinels[rank, shape]()
    comptime tv = _reshape_types_sentinels[rank, strides]()
    if rank < 2 or tv[rank - 1] != 1:
        return 0

    var anchor = 0
    for k in range(rank - 2, -1, -1):
        var stride = tv[k]
        var inner_shape = sv[k + 1]
        var inner_stride = tv[k + 1]
        if (
            stride < 0
            or inner_shape < 0
            or inner_stride < 0
            or stride != inner_shape * inner_stride
        ):
            break
        anchor = stride
    return anchor


def _mogg_slice_view_alignment[
    rank: Int,
    dtype: DType,
    input_shape: TypeList[Trait=CoordLike, ...],
    input_strides: TypeList[Trait=CoordLike, ...],
    static_starts: Coord,
    static_steps: Coord,
](input_alignment: Int) -> Int:
    """The alignment a `mo.slice` view can promise for itself: every address
    it can produce is a multiple of the result. A stride that is only known
    at runtime still moves the pointer by a whole multiple of a dense
    row-major anchor stride, so that anchor bounds the alignment the same
    way a static stride does; 0 when nothing can be established.
    """
    comptime stride_types = input_strides
    comptime start_types = static_starts.Ts
    comptime step_types = static_steps.Ts
    comptime anchor = _dense_row_major_anchor_stride[
        rank, input_shape, input_strides
    ]()

    var alignment = input_alignment
    comptime for i in range(rank):
        comptime if not step_types[i].is_static_value or step_types[
            i
        ].static_value < 0:
            return 1
        # A negative start counts from the end of its dimension, so its offset
        # isn't known here.
        comptime if not start_types[i].is_static_value or start_types[
            i
        ].static_value < 0:
            return 1
        comptime if start_types[i].static_value != 0:
            comptime if stride_types[i].is_static_value:
                alignment = gcd(
                    alignment,
                    start_types[i].static_value
                    * stride_types[i].static_value
                    * align_of[dtype](),
                )
            else:
                comptime if anchor == 0:
                    return 1
                alignment = gcd(
                    alignment,
                    start_types[i].static_value * anchor * align_of[dtype](),
                )

        # Iterating a non-innermost dim advances the pointer by
        # `step[i] * strides[i]` elements per step, so that stride bounds the
        # view's alignment too -- e.g. a slice that keeps the parent's row
        # stride (not a multiple of the vector width) leaves each row start
        # under-aligned. Omitting this rule made a strided view over-report
        # its alignment and emit a misaligned (faulting) vector load on GPU.
        comptime if i != rank - 1:
            comptime if stride_types[i].is_static_value:
                alignment = gcd(
                    alignment,
                    step_types[i].static_value
                    * stride_types[i].static_value
                    * align_of[dtype](),
                )
            else:
                comptime if anchor == 0:
                    return 1
                alignment = gcd(
                    alignment,
                    step_types[i].static_value * anchor * align_of[dtype](),
                )
    return alignment


def mogg_slice_view_alignment[
    dtype: DType,
    InputLayout: TensorLayout,
    static_starts: Coord,
    static_steps: Coord,
](input_alignment: Int) -> Int:
    """Returns the alignment of the view `mogg.tensor.create.slice` builds.

    The graph compiler calls this to track each view's alignment.

    Parameters:
        dtype: The element type of the sliced tensor.
        InputLayout: The layout of the sliced tensor.
        static_starts: The view's starting indices, where known at compile
            time.
        static_steps: The view's strides, where known at compile time.

    Args:
        input_alignment: The alignment of the sliced tensor, in bytes.

    Returns:
        The alignment of the view, in bytes.
    """
    return _mogg_slice_view_alignment[
        InputLayout.rank,
        dtype,
        InputLayout._shape_types,
        InputLayout._stride_types,
        static_starts,
        static_steps,
    ](input_alignment)


@register_internal("mogg.tensor.create.slice")
def mogg_tensor_create_slice[
    dtype: DType,
    InputLayout: TensorLayout,
    start_type: DType,
    stop_type: DType,
    step_type: DType,
    //,
    output_static_shape: Coord,
    static_starts: Coord,
    static_steps: Coord,
](
    input: TileTensor[mut=True, dtype, InputLayout, _],
    starts: TileTensor[start_type, ...],
    stops: TileTensor[stop_type, ...],
    steps: TileTensor[step_type, ...],
) -> TileTensor[
    dtype,
    Layout[
        shape_types=output_static_shape.Ts,
        stride_types=_MoggSliceStrideTypes[
            InputLayout.rank,
            InputLayout._stride_types,
            static_steps.Ts,
        ],
    ],
    MutUnsafeUntrackedOrigin,
]:
    """Backing primitive for `mogg.tensor.create.slice`: a zero-copy strided
    view of `input`, offset and re-strided per `starts`/`stops`/`steps`.
    `output_static_shape`/`static_starts`/`static_steps` carry whatever is
    known about the view's shape and bounds at compile time, letting the
    result keep a static layout instead of falling back to a fully dynamic
    one.

    Parameters:
        dtype: The element type of `input`.
        InputLayout: The layout of `input`.
        start_type: The element type of `starts`.
        stop_type: The element type of `stops`.
        step_type: The element type of `steps`.
        output_static_shape: The view's shape, where known at compile time.
        static_starts: The view's starting indices, where known at compile
            time.
        static_steps: The view's strides, where known at compile time.

    Args:
        input: The tensor to slice.
        starts: One-dimensional tensor of starting indices, one per rank.
        stops: One-dimensional tensor of stopping indices (exclusive), one
            per rank.
        steps: One-dimensional tensor of strides, one per rank.
    """
    comptime rank = InputLayout.rank
    var view = slice_as_view(input, starts, stops, steps)
    return _mogg_view[
        dtype,
        output_static_shape.Ts,
        _MoggSliceStrideTypes[rank, InputLayout._stride_types, static_steps.Ts],
    ](
        view.unsafe_ptr(),
        rebind[IndexList[rank]](coord_to_index_list(view.layout.shape_coord())),
        rebind[IndexList[rank]](
            coord_to_index_list(view.layout.stride_coord())
        ),
    )


@register_internal("mogg.tensor.create.static_slice")
def mogg_tensor_create_static_slice[
    dtype: DType,
    InputLayout: TensorLayout,
    //,
    output_static_shape: Coord,
    static_starts: Coord,
    static_steps: Coord,
](
    input: TileTensor[mut=True, dtype, InputLayout, _],
    output_shape: Coord,
) -> TileTensor[
    dtype,
    Layout[
        shape_types=output_static_shape.Ts,
        stride_types=_MoggSliceStrideTypes[
            InputLayout.rank,
            InputLayout._stride_types,
            static_steps.Ts,
        ],
    ],
    MutUnsafeUntrackedOrigin,
]:
    """Backing primitive for `mogg.tensor.create.static_slice`: a zero-copy
    strided view of `input` whose starts and steps are all known at compile
    time. It takes no `starts`, `stops` or `steps` operand, so it can run
    where the host's tensors aren't readable.

    Parameters:
        dtype: The element type of `input`.
        InputLayout: The layout of `input`.
        output_static_shape: The view's shape, where known at compile time.
        static_starts: The view's starting indices. Every entry is static,
            and a negative one counts from the end of its dimension.
        static_steps: The view's strides. Every entry is static.

    Args:
        input: The tensor to slice.
        output_shape: The view's shape at runtime.
    """
    comptime rank = InputLayout.rank
    comptime assert (
        type_of(output_shape).rank == rank
    ), "output_shape must have input's rank"
    var offset = 0
    var new_strides = IndexList[rank]()
    comptime for i in range(rank):
        comptime step = static_steps.Ts[i].static_value
        var stride = Int(input.layout.stride[i]())
        var start = _normalize_and_clamp_dim(
            static_starts.Ts[i].static_value,
            step,
            Int(input.layout.shape[i]()),
        )
        offset += start * stride
        new_strides[i] = stride * step
    return _mogg_view[
        dtype,
        output_static_shape.Ts,
        _MoggSliceStrideTypes[rank, InputLayout._stride_types, static_steps.Ts],
    ](
        input.unsafe_ptr().unsafe_offset(offset),
        rebind[IndexList[rank]](coord_to_index_list(output_shape)),
        new_strides,
    )


def _mogg_broadcast_view_strides[
    out_rank: Int,
    in_rank: Int,
    input_shape: TypeList[Trait=CoordLike, ...],
    input_strides: TypeList[Trait=CoordLike, ...],
]() -> IndexList[out_rank]:
    """The view strides of a broadcast: an axis the input doesn't have, or an
    aligned dimension where the input's size is 1, gets stride 0. A dynamic
    dimension -- whose stride isn't statically known -- becomes a -1 entry,
    so `with_coord_layout` falls back to a dynamic entry for it.
    """
    var new_strides = IndexList[out_rank]()
    comptime delta = out_rank - in_rank
    comptime for i in range(out_rank):
        comptime if i < delta:
            new_strides[i] = 0
        else:
            if not input_shape[i - delta].is_static_value:
                new_strides[i] = -1
            elif input_shape[i - delta].static_value <= 1:
                new_strides[i] = 0
            else:
                new_strides[i] = (
                    input_strides[i - delta]
                    .static_value if input_strides[i - delta]
                    .is_static_value else -1
                )
    return new_strides


@register_internal("mogg.tensor.create.broadcast")
def mogg_tensor_create_broadcast[
    dtype: DType,
    InputLayout: TensorLayout,
    //,
    output_static_shape: Coord,
](
    input: TileTensor[mut=True, dtype, InputLayout, _],
    output_shape: Coord,
) -> TileTensor[
    dtype,
    _CoordShapeIndexListStridesToTileLayout[
        output_static_shape,
        _mogg_broadcast_view_strides[
            output_static_shape.rank,
            InputLayout.rank,
            InputLayout._shape_types,
            InputLayout._stride_types,
        ](),
    ],
    MutUnsafeUntrackedOrigin,
]:
    """Backing primitive for `mogg.tensor.create.broadcast`: a zero-copy
    reindexed view of `input` that replicates it (numpy broadcasting
    semantics) up to `output_shape` -- a leading dimension `input` doesn't
    have, or an aligned dimension where `input`'s size is 1, gets stride 0.
    Preserves whatever static shape/stride information is known at compile
    time.

    Parameters:
        dtype: The element type of `input`.
        InputLayout: The layout of `input`.
        output_static_shape: The view's shape, where known at compile time.

    Args:
        input: The tensor to broadcast.
        output_shape: The view's shape at runtime. A symbolic dim, such as
            the rows of `[r, 1] -> [r, 4096]`, is known only here, and a view
            composed on top (a slice) clamps its bounds against it.
    """
    comptime out_rank = output_static_shape.rank
    comptime assert (
        type_of(output_shape).rank == out_rank
    ), "output_shape must have output_static_shape's rank"
    comptime delta = out_rank - InputLayout.rank
    comptime ViewLayout = _CoordShapeIndexListStridesToTileLayout[
        output_static_shape,
        _mogg_broadcast_view_strides[
            out_rank,
            InputLayout.rank,
            InputLayout._shape_types,
            InputLayout._stride_types,
        ](),
    ]
    var new_strides = IndexList[out_rank]()
    comptime for i in range(out_rank):
        comptime if i < delta:
            new_strides[i] = 0
        else:
            if Int(input.layout.shape[i - delta]()) <= 1:
                new_strides[i] = 0
            else:
                new_strides[i] = Int(input.layout.stride[i - delta]())
    return _mogg_view[dtype, ViewLayout._shape_types, ViewLayout._stride_types](
        input.unsafe_ptr(),
        rebind[IndexList[out_rank]](coord_to_index_list(output_shape)),
        new_strides,
    )


def _mogg_collapse_group_start[groups: Coord, g: Int]() -> Int:
    """Returns the input dim where group `g` of a collapse view starts."""
    var start = 0
    comptime for i in range(g):
        start += groups.Ts[i].static_value
    return start


def _mogg_collapse_view_strides[
    out_rank: Int,
    groups: Coord,
    input_strides: TypeList[Trait=CoordLike, ...],
]() -> IndexList[out_rank]:
    """Each group's stride is its innermost input dim's, -1 where that isn't
    known at compile time."""
    comptime tv = _reshape_types_sentinels[
        input_strides.length, input_strides
    ]()
    var strides = IndexList[out_rank]()
    comptime for g in range(out_rank):
        strides[g] = tv[
            _mogg_collapse_group_start[groups, g]()
            + groups.Ts[g].static_value
            - 1
        ]
    return strides


@register_internal("mogg.tensor.create.collapse")
def mogg_tensor_create_collapse[
    dtype: DType,
    InputLayout: TensorLayout,
    //,
    output_static_shape: Coord,
    groups: Coord,
    out_rank: Int = output_static_shape.rank,
](
    input: TileTensor[mut=True, dtype, InputLayout, _],
) -> TileTensor[
    dtype,
    _CoordShapeIndexListStridesToTileLayout[
        output_static_shape,
        _mogg_collapse_view_strides[
            out_rank, groups, InputLayout._stride_types
        ](),
    ],
    MutUnsafeUntrackedOrigin,
]:
    """Backing primitive for `mogg.tensor.create.collapse`: a zero-copy view
    of `input` whose dim `g` merges `groups[g]` consecutive dims of `input`.
    Its extent is their product and its stride the group's innermost stride,
    which is only right when, within each group, each dim's stride is the
    next one's times its extent, or both are 0 (a broadcast). The graph
    compiler only builds such views; this checks it, at compile time where
    the strides are static.

    Parameters:
        dtype: The element type of `input`.
        InputLayout: The layout of `input`.
        output_static_shape: The view's shape, where known at compile time.
        groups: The number of `input` dims each view dim merges, in order.
        out_rank: The view's rank. The graph compiler passes it as a literal:
            a rank the parser can't fold, like one read off
            `output_static_shape`,
            doesn't unify with the same rank written elsewhere, as when a
            variadic's views and a kernel's other tensors bind one `rank`.

    Args:
        input: The tensor to view.
    """
    comptime in_rank = InputLayout.rank
    comptime sv = _reshape_types_sentinels[in_rank, InputLayout._shape_types]()
    comptime tv = _reshape_types_sentinels[in_rank, InputLayout._stride_types]()
    comptime ViewLayout = _CoordShapeIndexListStridesToTileLayout[
        output_static_shape,
        _mogg_collapse_view_strides[
            out_rank, groups, InputLayout._stride_types
        ](),
    ]
    var in_shape, in_strides = _mogg_shape_and_strides(input)
    var new_shape = IndexList[out_rank]()
    var new_strides = IndexList[out_rank]()
    comptime for g in range(out_rank):
        comptime first = _mogg_collapse_group_start[groups, g]()
        comptime last = first + groups.Ts[g].static_value - 1
        comptime for d in range(first, last):
            comptime stride = tv[d]
            comptime next_stride = tv[d + 1]
            comptime next_dim = sv[d + 1]
            comptime if stride != -1 and next_stride != -1 and next_dim != -1:
                comptime assert stride == next_stride * next_dim or (
                    stride == 0 and next_stride == 0
                ), "a collapse group's dims must lie one row after the other"
            else:
                debug_assert[assert_mode="safe"](
                    in_strides[d] == in_strides[d + 1] * in_shape[d + 1]
                    or (in_strides[d] == 0 and in_strides[d + 1] == 0),
                    "a collapse group's dims must lie one row after the other",
                )
        var extent = 1
        comptime for d in range(first, last + 1):
            extent *= in_shape[d]
        new_shape[g] = extent
        new_strides[g] = in_strides[last]
    return _mogg_view[dtype, ViewLayout._shape_types, ViewLayout._stride_types](
        input.unsafe_ptr(), new_shape, new_strides
    )


@register_internal("mogg.tensor.create.reshape")
def mogg_tensor_create_reshape[
    dtype: DType,
    InputLayout: TensorLayout,
    //,
    output_static_shape: Coord,
](
    input: TileTensor[mut=True, dtype, InputLayout, _],
    output_shape: Coord,
) -> TileTensor[
    dtype,
    _RowMajorCoordTileLayout[output_static_shape],
    MutUnsafeUntrackedOrigin,
]:
    """Backing primitive for `mogg.tensor.create.reshape`: a zero-copy view
    of `input` reinterpreted under `output_shape` -- valid only because
    `input` is contiguous, so de-linearizing/re-linearizing through one
    shared flat index produces row-major strides for the new shape.
    `output_static_shape` still types the return value's static layout with
    whatever dims ARE known at compile time, but `output_shape` -- not a cast of
    `output_static_shape` -- is what this op actually reshapes into: unlike
    broadcast/transpose, this op's own stride is a row-major
    de-linearization of the *output* shape's own values, with no input
    stride to fall back on, so any dim not statically known has to be an
    honest runtime value here or every row past the first comes out wrong.

    Parameters:
        dtype: The element type of `input`.
        InputLayout: The layout of `input`.
        output_static_shape: The view's shape, where known at compile time
            (a `dyn` placeholder elsewhere); see the op's own MOGG tablegen
            doc for why a dynamic dim can't just be read off this alone.

    Args:
        input: The tensor to reshape.
        output_shape: The view's shape at runtime -- authoritative for every
            dim, not just the ones `output_static_shape` doesn't know.
    """
    comptime out_rank = output_static_shape.rank
    comptime assert (
        type_of(output_shape).rank == out_rank
    ), "output_shape must have output_static_shape's rank"
    comptime ViewLayout = _RowMajorCoordTileLayout[output_static_shape]
    var view = reshape(input, output_shape)
    return _mogg_view[dtype, ViewLayout._shape_types, ViewLayout._stride_types](
        view.unsafe_ptr(),
        rebind[IndexList[out_rank]](
            coord_to_index_list(view.layout.shape_coord())
        ),
        rebind[IndexList[out_rank]](
            coord_to_index_list(view.layout.stride_coord())
        ),
    )


comptime _MoggTransposeStrideTypesTabulator[
    permutations: Coord,
    input_stride_types: TypeList[Trait=CoordLike, ...],
    idx: Int,
]: CoordLike = Scalar[DType.int] if not permutations.Ts[
    idx
].is_static_value else input_stride_types[
    permutations.Ts[idx].static_value
]


comptime _MoggTransposeStrideTypes[
    rank: Int,
    permutations: Coord,
    input_stride_types: TypeList[Trait=CoordLike, ...],
] = TypeList.Tabulate[
    rank,
    _MoggTransposeStrideTypesTabulator[permutations, input_stride_types, _],
]()


comptime _MoggTransposeLayout[
    rank: Int,
    output_static_shape: Coord,
    static_permutations: Coord,
    input_stride_types: TypeList[Trait=CoordLike, ...],
] = Layout[
    shape_types=output_static_shape.Ts,
    stride_types=_MoggTransposeStrideTypes[
        rank, static_permutations, input_stride_types
    ],
]


@register_internal("mogg.tensor.create.transpose")
def mogg_tensor_create_transpose[
    dtype: DType,
    InputLayout: TensorLayout,
    perm_type: DType,
    //,
    output_static_shape: Coord,
    static_permutations: Coord,
](
    input: TileTensor[mut=True, dtype, InputLayout, _],
    permutations: TileTensor[perm_type, ...],
) -> TileTensor[
    dtype,
    _MoggTransposeLayout[
        InputLayout.rank,
        output_static_shape,
        static_permutations,
        InputLayout._stride_types,
    ],
    MutUnsafeUntrackedOrigin,
]:
    """Backing primitive for `mogg.tensor.create.transpose`: a zero-copy
    reindexed view of `input` that reorders its dimensions -- the view's
    dimension `i` comes from `input`'s dimension `perm[i]`. `perm` is known
    per dimension either at compile time (an entry of `static_permutations`)
    or, where that entry is dynamic, at runtime (the matching entry
    of the `permutations` operand). Preserves whatever static shape/stride
    information is known at compile time.

    Parameters:
        dtype: The element type of `input`.
        InputLayout: The layout of `input`. Transpose never changes rank.
        perm_type: The element type of `permutations`.
        output_static_shape: The view's shape, where known at compile time.
        static_permutations: The permutation applied to `input`'s
            dimensions to produce the view, where known at compile time
            (a dynamic entry for a dimension whose source is only known at
            runtime, e.g. the eager interpreter's one-graph-per-op transpose).

    Args:
        input: The tensor to transpose.
        permutations: One-dimensional tensor giving `input`'s source
            dimension for each view dimension. Read only for the dimensions
            `static_permutations` leaves dynamic.
    """
    comptime rank = InputLayout.rank
    comptime ViewLayout = _MoggTransposeLayout[
        rank,
        output_static_shape,
        static_permutations,
        InputLayout._stride_types,
    ]
    var in_shape, in_strides = _mogg_shape_and_strides(input)
    var new_shape = IndexList[rank]()
    var new_strides = IndexList[rank]()
    comptime for i in range(rank):
        comptime if not static_permutations.Ts[i].is_static_value:
            var src = Int(permutations[i])
            new_shape[i] = in_shape[src]
            new_strides[i] = in_strides[src]
        else:
            comptime src = static_permutations.Ts[i].static_value
            new_shape[i] = in_shape[src]
            new_strides[i] = in_strides[src]
    return _mogg_view[dtype, ViewLayout._shape_types, ViewLayout._stride_types](
        input.unsafe_ptr(), new_shape, new_strides
    )


def mogg_tensor_create_transpose[
    dtype: DType,
    InputLayout: TensorLayout,
    //,
    output_static_shape: Coord,
    static_permutations: Coord,
](input: TileTensor[mut=True, dtype, InputLayout, _]) -> TileTensor[
    dtype,
    _MoggTransposeLayout[
        InputLayout.rank,
        output_static_shape,
        static_permutations,
        InputLayout._stride_types,
    ],
    MutUnsafeUntrackedOrigin,
]:
    """Backing primitive for a `mogg.tensor.create.transpose` whose
    permutation is fully known at compile time, so it takes no `permutations`
    operand. A graph blob launch builds this view inside its kernel, where the
    host's permutation tensor isn't readable.

    Parameters:
        dtype: The element type of `input`.
        InputLayout: The layout of `input`.
        output_static_shape: The view's shape, where known at compile time.
        static_permutations: The `input` dimension for each view dimension.
            Every entry is static.

    Args:
        input: The tensor to transpose.
    """
    comptime rank = InputLayout.rank
    comptime ViewLayout = _MoggTransposeLayout[
        rank,
        output_static_shape,
        static_permutations,
        InputLayout._stride_types,
    ]
    var new_shape = IndexList[rank]()
    var new_strides = IndexList[rank]()
    comptime for i in range(rank):
        comptime src = static_permutations.Ts[i].static_value
        new_shape[i] = Int(input.layout.shape[src]())
        new_strides[i] = Int(input.layout.stride[src]())
    return _mogg_view[dtype, ViewLayout._shape_types, ViewLayout._stride_types](
        input.unsafe_ptr(), new_shape, new_strides
    )


comptime _StageLayout[shape: Tuple[Int, Int]] = type_of(
    row_major[shape[0], shape[1]]()
)

comptime _slot_dtype[
    dtype: DType,
    Ops: TypeList[Trait=TileOperand, ...],
    scratch_dtypes: ParameterList[T=DType, ...],
    slot: Int,
]: DType = dtype if slot == 0 else (
    Ops[slot - 1]._dtype if (slot <= Ops.length) else scratch_dtypes[
        slot - 1 - Ops.length
    ]
)
"""The dtype of `slot`. Slot 0 is `dst`, in the output dtype. Slots 1 to N
hold the operands, each in its own dtype. Later slots are scratch tiles, each in
its dtype from `scratch_dtypes`."""

comptime _StageEngine[
    Plugin: LayoutPluginHooks, shape: Tuple[Int, Int], space: AddressSpace
] = Plugin.OwnedEngineFor[_StageLayout[shape], space]

comptime _StageOwnedTile[
    Plugin: LayoutPluginHooks,
    dtype: DType,
    space: AddressSpace,
    shape: Tuple[Int, Int],
] = _OwnedTile[
    dtype, space, _StageLayout[shape], Engine=_StageEngine[Plugin, shape, space]
]

comptime _StageTile[
    Plugin: LayoutPluginHooks,
    dtype: DType,
    space: AddressSpace,
    shape: Tuple[Int, Int],
] = TileTensor[
    dtype,
    _StageLayout[shape],
    MutAnyOrigin,
    Engine=_StageEngine[Plugin, shape, space].ViewEngine,
    address_space=space,
]

comptime _StageOwnedTileAt[
    Plugin: LayoutPluginHooks,
    dtype: DType,
    Ops: TypeList[Trait=TileOperand, ...],
    scratch_dtypes: ParameterList[T=DType, ...],
    space: AddressSpace,
    shape: Tuple[Int, Int],
    slot: Int,
]: Defaultable & Deinitable = _StageOwnedTile[
    Plugin, _slot_dtype[dtype, Ops, scratch_dtypes, slot], space, shape
]
"""The owner type of the stage tile in `slot`, for `TypeList.Tabulate`."""

comptime _StageTileAt[
    Plugin: LayoutPluginHooks,
    dtype: DType,
    Ops: TypeList[Trait=TileOperand, ...],
    scratch_dtypes: ParameterList[T=DType, ...],
    space: AddressSpace,
    shape: Tuple[Int, Int],
    staged_index: Int,
]: TileOperand = _StageTile[
    Plugin,
    _slot_dtype[dtype, Ops, scratch_dtypes, staged_index + 1],
    space,
    shape,
]
"""The view type of the stage tile in slot `staged_index + 1`, for
`TypeList.Tabulate`: the staged operands and scratch tiles, without `dst`."""


def _widest_bytes[
    dtype: DType,
    Ops: TypeList[Trait=TileOperand, ...],
    scratch_dtypes: ParameterList[T=DType, ...],
]() -> Int:
    """The element size of the widest tile: the output, an operand or a
    scratch tile."""
    var widest = size_of[dtype]()
    comptime for operand_index in range(Ops.length):
        widest = max(widest, size_of[Ops[operand_index]._dtype]())
    comptime for scratch_index in range(scratch_dtypes.length):
        widest = max(widest, size_of[scratch_dtypes[scratch_index]]())
    return widest


comptime _DeviceTile[
    dtype: DType, LayoutType: TensorLayout, address_space: AddressSpace
] = TileTensor[
    dtype,
    LayoutType,
    MutUnsafeUntrackedOrigin,
    Engine=DeviceTensorEngine[LayoutType, DeviceGlobalAddressSpace],
    address_space=address_space,
]
"""How a fusion kernel sees a view of layout `LayoutType` in device global
memory, typed in the `address_space` that its copier reads or writes."""

comptime _KernelArg[
    dtype: DType,
    LayoutType: TensorLayout,
    Ops: TypeList[Trait=TileOperand, ...],
    out_space: AddressSpace,
    in_space: AddressSpace,
    arg_index: Int,
]: AnyType = _DeviceTile[
    dtype, LayoutType, out_space
] if arg_index == 0 else _DeviceTile[
    Ops[arg_index - 1]._dtype, Ops[arg_index - 1]._LayoutType, in_space
]

comptime _KernelArgTypes[
    dtype: DType,
    LayoutType: TensorLayout,
    Ops: TypeList[Trait=TileOperand, ...],
    out_space: AddressSpace,
    in_space: AddressSpace,
] = TypeList.Tabulate[
    1 + Ops.length,
    _KernelArg[dtype, LayoutType, Ops, out_space, in_space, _],
]()
"""A fusion kernel's argument types: the output view in `out_space`, then one
view per operand in `in_space`, as the kernel sees them."""


comptime _Rank2Layout[
    LayoutType: TensorLayout, rows: Int
]: TensorLayout = type_of(
    Layout(
        Coord(Idx[rows], Idx[LayoutType.static_shape[0] // rows]),
        Coord(
            Idx[
                LayoutType.static_stride[0]
                * (LayoutType.static_shape[0] // rows)
            ],
            Idx[LayoutType.static_stride[0]],
        ),
    )
) if LayoutType.flat_rank == 1 else LayoutType
"""The rank-2 layout through which the tile loop reads a view of layout
`LayoutType`: a rank-1 view of `N` elements with stride `s` as
`[rows, N / rows]` with strides `[s * N / rows, s]`, and a rank-2 view as it
is. Other ranks pass through, and `foreach_fusion_tile` rejects them."""


def _rank1_rows[
    Plugin: LayoutPluginHooks, LayoutType: TensorLayout, elem_bytes: Int
]() -> Int:
    """The `rows` of `_Rank2Layout` for an output of layout `LayoutType`.

    For a rank-1 output of `N` elements, `rows` is the tile height that
    `Plugin` picks for the column `[N, 1]` (see
    `LayoutPluginHooks.tile_shape`). A tile of `[rows, N / rows]` can then
    use that full height and the plugin's full width. A tile of the column
    is one element wide. For an output of another rank, `rows` is 1, and
    `_Rank2Layout` does not use it.
    """
    comptime if LayoutType.flat_rank == 1:
        comptime assert (
            LayoutType.all_dims_known
        ), "a rank-1 view needs a static layout"
        return Plugin.tile_shape[
            type_of(row_major[LayoutType.static_shape[0], 1]()), elem_bytes
        ]()[0]
    else:
        return 1


@always_inline
def _tile_view[
    dtype: DType,
    LayoutType: TensorLayout,
    address_space: AddressSpace,
    rows: Int,
](
    view: TileTensor[
        dtype,
        LayoutType,
        _,
        Engine=DeviceTensorEngine[LayoutType, DeviceGlobalAddressSpace],
        address_space=address_space,
    ]
) -> type_of(view).ViewType[_Rank2Layout[LayoutType, rows]]:
    """Returns `view` through `_Rank2Layout`: a rank-1 view of `N` elements
    with stride `s` as `[rows, N / rows]` with strides `[s * N / rows, s]`,
    and any other view as it is."""
    # The compiler does not reduce `_Rank2Layout` in generic code, so each
    # branch rebinds to `View`. The types are equal at instantiation.
    comptime View = type_of(view).ViewType[_Rank2Layout[LayoutType, rows]]
    comptime if LayoutType.flat_rank == 1:
        comptime size = LayoutType.static_shape[0]
        comptime stride = LayoutType.static_stride[0]
        comptime assert (
            LayoutType.all_dims_known and size % rows == 0
        ), "a rank-1 view needs a static layout that `rows` divides"
        return rebind[View](
            view.reshape(
                Layout(
                    Coord(Idx[rows], Idx[size // rows]),
                    Coord(Idx[stride * (size // rows)], Idx[stride]),
                )
            )
        )
    else:
        return rebind[View](view)


def _tile_compute_kernel[
    Plugin: LayoutPluginHooks,
    compute: TileCompute,
    dtype: DType,
    OutLayout: TensorLayout,
    HostOps: TypeList[Trait=TileOperand, ...],
    scratch_dtypes: ParameterList[T=DType, ...],
    result_slot: Int,
    tile_shape: Tuple[Int, Int],
    rank1_rows: Int,
    ArgTypes: TypeList[Trait=AnyType, ...],
](*args: *ArgTypes):
    """The kernel of `foreach_fusion_tile`.

    It allocates one stage for `dst`, one for each operand and one for each
    scratch tile, for each tile that `Plugin.iterate_tiles` gives it. For each
    such tile, it loads each operand's tile into its stage, calls `compute`,
    and stores the stage in slot `result_slot` to the output.

    Parameters:
        Plugin: The layout plugin of the target.
        compute: The generated expression.
        dtype: The output's dtype.
        OutLayout: The output's layout.
        HostOps: The operand views' types, in capture order.
        scratch_dtypes: The dtype of each scratch tile `compute` needs.
        result_slot: The slot that holds the result after `compute`.
        tile_shape: The `(rows, cols)` shape of one output tile.
        rank1_rows: The `rows` of `_Rank2Layout`, from `_rank1_rows`.
        ArgTypes: The kernel's argument types.

    Args:
        args: The output view, then one view per operand.
    """
    comptime tile_rows = tile_shape[0]
    comptime tile_cols = tile_shape[1]
    # The part of the tile that one thread stages and computes. By default it
    # is (1, 1): one block computes one tile, with one thread for each element.
    comptime stage = Plugin.stage_shape[tile_shape]
    comptime Load = Plugin.LoadCopier[tile_shape]
    comptime Store = Plugin.StoreCopier[tile_shape]
    comptime space = Load.dst_address_space
    comptime assert (
        space == Store.src_address_space
    ), "the load copier must stage where the store copier reads"
    comptime num_operands = HostOps.length
    comptime num_slots = 1 + num_operands + scratch_dtypes.length
    comptime assert (
        result_slot < num_slots
        and _slot_dtype[dtype, HostOps, scratch_dtypes, result_slot] == dtype
    ), "`result_slot` must name a slot in the output's dtype"
    comptime StageOwnedTiles = Tuple[
        *TypeList.Tabulate[
            num_slots,
            _StageOwnedTileAt[
                Plugin, dtype, HostOps, scratch_dtypes, space, stage, _
            ],
        ]()
    ]
    comptime StagedTypes = TypeList.Tabulate[
        num_slots - 1,
        _StageTileAt[Plugin, dtype, HostOps, scratch_dtypes, space, stage, _],
    ]()

    # Computes the output tile at `idx`: loads each operand's tile into
    # its stage, calls `compute`, and stores the result's stage to the output.
    # `Plugin.iterate_tiles` calls it for each tile of this launch.
    @always_inline
    def compute_tile(idx: Coord[...]) {imm}:
        # Each tile gets its own stages, so a plugin that computes more
        # than one tile in a block can overlap them.
        var stage_owned_tiles = StageOwnedTiles()

        # `staged_at[i]` returns a view of `stage_owned_tiles[i + 1]`, which
        # `compute` gets as `operands[i]`. `stage_owned_tiles[0]` holds `dst`.
        # `StageOwnedTiles` holds each owner as `Defaultable & Deinitable`, so
        # the owner is cast back to its concrete type first.
        def staged_at[
            staged_index: Int
        ]() {mut stage_owned_tiles} -> StagedTypes[staged_index]:
            comptime stage_dtype = _slot_dtype[
                dtype, HostOps, scratch_dtypes, staged_index + 1
            ]
            comptime Owner = _StageOwnedTile[Plugin, stage_dtype, space, stage]
            ref owner = Pointer(
                to=stage_owned_tiles[staged_index + 1]
            ).unsafe_bitcast[Owner]()[]
            return rebind[StagedTypes[staged_index]](TileTensor(owner))

        comptime for operand_index in range(num_operands):
            comptime HostOp = HostOps[operand_index]
            comptime stage_dtype = _slot_dtype[
                dtype, HostOps, scratch_dtypes, operand_index + 1
            ]
            var operand = _tile_view[
                HostOp._dtype,
                HostOp._LayoutType,
                Load.src_address_space,
                rank1_rows,
            ](
                rebind[
                    _DeviceTile[
                        HostOp._dtype,
                        HostOp._LayoutType,
                        Load.src_address_space,
                    ]
                ](args[operand_index + 1])
            )
            var load = Load()
            load.copy(
                rebind[_StageTile[Plugin, stage_dtype, space, stage]](
                    staged_at[operand_index]()
                ),
                operand.tile[tile_rows, tile_cols](idx),
            )

        comptime DstOwner = _StageOwnedTile[
            Plugin, dtype, Store.src_address_space, stage
        ]
        ref dst_owner = Pointer(to=stage_owned_tiles[0]).unsafe_bitcast[
            DstOwner
        ]()[]
        var dst = TileTensor(dst_owner)
        compute(idx, dst, Tuple[*StagedTypes](init_with=staged_at))
        var out = _tile_view[
            dtype, OutLayout, Store.dst_address_space, rank1_rows
        ](
            rebind[_DeviceTile[dtype, OutLayout, Store.dst_address_space]](
                args[0]
            )
        )
        var store = Store()
        # The stage that holds the result, in the output's dtype.
        var result = rebind[
            _StageTile[Plugin, dtype, Store.src_address_space, stage]
        ](dst)
        comptime if result_slot != 0:
            result = rebind[
                _StageTile[Plugin, dtype, Store.src_address_space, stage]
            ](staged_at[result_slot - 1]())
        store.copy(out.tile[tile_rows, tile_cols](idx), result)

    Plugin.iterate_tiles[_Rank2Layout[OutLayout, rank1_rows], tile_shape](
        compute_tile
    )


@register_internal("mogg.call.foreach.tile")
@inline(.never)
def foreach_fusion_tile[
    ctx_target: CompilationTarget,
    dtype: DType,
    OutLayout: TensorLayout,
    //,
    compute: TileCompute,
    *Ops: TileOperand,
    scratch_dtypes: ParameterList[T=DType, ...] = ParameterList.Of[T=DType](),
    result_slot: Int = 0,
    _trace_name: StaticString = "mogg.for_each_tile",
](
    output: TileTensor[mut=True, dtype, OutLayout, _],
    *operands: *Ops,
    ctx: DeviceContext[ctx_target],
) raises:
    """Runs a standalone tile fusion: stages one tile of each operand, calls
    `compute`, and stores the result into the output.

    The target's layout plugin gives the tile shape, the launch, the walk over
    the tiles, the stages and the copiers. The kernel reads a rank-1 view of
    `N` elements as `[R, N / R]`, where `R` is the tile height that the plugin
    picks for the column `[N, 1]` (see `_rank1_rows`).

    Parameters:
        ctx_target: The compilation target of `ctx` (inferred).
        dtype: The output's dtype (inferred).
        OutLayout: The output's layout (inferred).
        compute: The generated expression.
        Ops: The operand views' types, in capture order (inferred).
        scratch_dtypes: The dtype of each scratch tile `compute` needs.
        result_slot: The slot that holds the result after `compute`: 0 for
            `dst`, `i + 1` for its staged tile `operands[i]`. The slot must
            have the output's dtype.
        _trace_name: Name of the executed operation displayed in the trace.

    Args:
        output: The output view.
        operands: The operand views, in capture order.
        ctx: The call context (forward this from the custom operation).

    Constraints:
        Requires an accelerator target and a rank-1 or rank-2 output. The
        layout plugin's `tile_shape` must divide the output's rank-2 view
        evenly. A rank-1 view must be static. The plugin can require more,
        for example static shapes.
    """
    comptime assert (
        ctx.target.is_accelerator()
    ), "foreach_fusion_tile supports accelerator targets only"
    comptime Plugin = LayoutPluginForTarget[ctx_target._mlir_value]
    comptime elem_bytes = _widest_bytes[dtype, Ops, scratch_dtypes]()
    comptime rank1_rows = _rank1_rows[Plugin, OutLayout, elem_bytes]()
    comptime TileLayout = _Rank2Layout[OutLayout, rank1_rows]
    comptime assert (
        TileLayout.rank == 2
    ), "foreach_fusion_tile supports rank-1 and rank-2 views only"
    comptime tile_shape = Plugin.tile_shape[TileLayout, elem_bytes]()
    comptime tile_rows = tile_shape[0]
    comptime tile_cols = tile_shape[1]
    var rows: Int
    var cols: Int
    comptime if OutLayout.rank == 2:
        rows = Int(output.dim[0]())
        cols = Int(output.dim[1]())
    else:
        rows = TileLayout.static_shape[0]
        cols = TileLayout.static_shape[1]
    debug_assert(
        rows % tile_rows == 0 and cols % tile_cols == 0,
        "foreach_fusion_tile requires tile-divisible shapes",
    )

    ctx.enqueue_function[
        _tile_compute_kernel[
            Plugin,
            compute,
            dtype,
            OutLayout,
            Ops,
            scratch_dtypes,
            result_slot,
            tile_shape,
            rank1_rows,
            _KernelArgTypes[
                dtype,
                OutLayout,
                Ops,
                Plugin.StoreCopier[tile_shape].dst_address_space,
                Plugin.LoadCopier[tile_shape].src_address_space,
            ],
        ]
    ](
        output,
        *operands,
        execution_config=Plugin.launch_config[tile_shape](
            rows // tile_rows, cols // tile_cols
        ),
    )


# TensorCopy intrinsic used by the view ops (slice, reshape, transpose, ...).
# z is a kernel output, and x a view of the input. The alignments are each
# tensor's static alignment in bytes, as the graph compiler tracks it.
@doc_hidden
@register_internal("mogg.call.view_copy")
@inline(.never)
def view_copy_impl[
    ctx_target: CompilationTarget,
    //,
    *,
    z_alignment: Int,
    x_alignment: Int,
    _trace_name: StaticString = "mogg.view_copy_impl",
](
    z: TileTensor[mut=True, ...],
    x: TileTensor[z.dtype, ...],
    ctx: DeviceContext[ctx_target],
) raises:
    comptime rank = type_of(z).LayoutType.rank
    comptime assert type_of(x).LayoutType.rank == rank, "ranks not compatible"
    comptime assert _shape_types_compatible[
        type_of(x).LayoutType._shape_types,
        type_of(z).LayoutType._shape_types,
        rank,
    ](), "static shapes not compatible"
    assert rebind[IndexList[rank]](
        coord_to_index_list(x.layout.shape_coord())
    ) == rebind[IndexList[rank]](
        coord_to_index_list(z.layout.shape_coord())
    ), "runtime shapes not compatible"

    @inline(.always)
    def func[
        width: Int, element_alignment: Int = 1
    ](index: Coord) {var x, var z}:
        simd_store_into_tile[
            alignment=z_alignment, element_alignment=element_alignment
        ](
            z,
            index,
            simd_load_from_tile[
                alignment=x_alignment,
                simd_width=width,
                element_alignment=element_alignment,
            ](x, index),
        )

    elementwise[
        simd_width=get_kernel_simd_width[z.dtype, ctx_target](),
        _trace_description=_trace_name,
    ](func, z.layout.shape_coord(), ctx)


@inline(.always)
def shape_func_result(
    shape: Coord,
) -> DynamicCoord[DType.int, type_of(shape).rank]:
    """Returns a shape function's output shape as the graph compiler holds it.

    The compiler types a shape function's result by its rank alone, so static
    dims become runtime dims. The compiler takes the static dims from the
    graph's own tensor types, not from this result.

    Args:
        shape: The shape the shape function returned.

    Returns:
        The dims of `shape`, each a runtime `Scalar[DType.int]`.
    """
    return rebind[DynamicCoord[DType.int, type_of(shape).rank]](
        shape.make_dynamic[DType.int]()
    )
