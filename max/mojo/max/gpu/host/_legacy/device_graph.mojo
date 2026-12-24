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

"""This module provides functionality for building and replaying device graphs.
A device graph captures a sequence of GPU operations (such as kernel launches,
memory copies, and memsets) as a reusable graph that can be replayed at a lower
overhead than re-enqueueing each operation individually. The main entry point
is [`DeviceGraph.create()`](/api/mojo/max/gpu/host/device_graph/DeviceGraph/#create),
which hands a [`DeviceGraphBuilder`](/api/mojo/max/gpu/host/device_graph/DeviceGraphBuilder/)
to a scoped callback.

Graph capture is currently implemented for CUDA and HIP devices only.
Creating a graph on any other device, such as an Apple GPU or a CPU, raises."""

from .constant_memory_mapping import ConstantMemoryMapping
from .dim import Dim
from .func_attribute import FuncAttribute
from .launch_attribute import LaunchAttribute

from max._driver.max_license.hal.plugins import (
    M_driver_dim,
    M_driver_queue_execute_config_gpu,
)

from std.collections.optional import OptionalReg
from std.ffi import c_size_t, external_call
from std.logger import Logger
from std.sys import size_of
from std.memory.unsafe import bitcast
from std.reflection import call_location, SourceLocation
from std.utils.lock import BlockingScopedLock, BlockingSpinLock
from std.builtin.device_passable import DevicePassable
from std.memory import OpaquePointer

from max._driver.max_license.device_context_dispatch.device_buffer import (
    DeviceBuffer,
    DeviceContext,
    HostBuffer,
)
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max._driver.max_license.device_context_dispatch.device_function import (
    DeviceExternalFunction,
    DeviceFunction,
)
from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)
from max.runtime.async_value import AnyAsyncValueRef

from .device_context import (
    LegacyDeviceBuffer,
    LegacyDeviceContext,
    LegacyDeviceExternalFunction,
    LegacyDeviceFunction,
    LegacyHostBuffer,
    _FunctionEnqueuer,
)
from max.gpu.host._driver_common import (
    _check_dim_in_range,
    _checked,
)
from max.gpu.host._driver_handles import (
    _CString,
    _DeviceBufferPtr,
    _DeviceContextPtr,
    _DeviceFunctionPtr,
)
from max.gpu.host._driver_handles import (
    _DeviceContextPtr,
    _DeviceBufferPtr,
    _DeviceFunctionPtr,
    _DeviceGraphBuilderPtr,
    _DeviceGraphPtr,
    _CString,
)
from max.gpu.host._driver_common import (
    _checked,
    _check_dim_in_range,
)

comptime _logger = Logger()


struct _DeviceGraphMemoryPoolCpp:
    pass


comptime _DeviceGraphMemoryPoolPtr[
    mut: Bool,
    //,
    origin: Origin[mut=mut] = UnsafeUntrackedOrigin[mut=mut],
] = Optional[Pointer[_DeviceGraphMemoryPoolCpp, origin]]


struct _SMPartitionCpp:
    pass


comptime _SMPartitionPtr[
    mut: Bool,
    //,
    origin: Origin[mut=mut] = UnsafeUntrackedOrigin[mut=mut],
] = Optional[Pointer[_SMPartitionCpp, origin]]


@fieldwise_init
struct LegacyDeviceGraphNode[arena_origin: ImmOrigin](
    TrivialRegisterPassable, Writable
):
    """A handle to a node in an under-construction device graph.

    Returned by node-adding methods on `DeviceGraphBuilder` such as
    `add_function`, `add_copy`, and `add_memset`. The handle can be used to
    refer to the node from later API calls (for example, when expressing
    explicit dependency edges).

    Parameters:
        arena_origin: Origin of the `DeviceGraph.create` scope that produced
            this handle. Branding ties the handle's usability to that scope,
            so a node cannot be used outside the builder callback or mixed
            into a different graph.
    """

    var id: Int32
    """Opaque integer identifier of the node within its graph builder."""

    @inline(.always)
    def write_to(self, mut writer: Some[Writer]):
        """Writes a human-readable representation of this node handle.

        Args:
            writer: The writer to output to.
        """
        writer.write("DeviceGraphNode(id=", self.id, ")")


@doc_hidden
@fieldwise_init
struct _GraphDepArgs[origin: ImmOrigin](TrivialRegisterPassable):
    """C ABI representation of the dependency list passed to the
    `AsyncRT_DeviceGraphBuilder_add*` exports.

    `count` is the (non-negative) number of `Int32` node ids that `ids`
    points to. When `count == 0`, `ids` may be a dangling pointer (the C
    side never dereferences it).
    """

    var ids: ImmPointer[Int32, Self.origin]
    var count: Int64


@doc_hidden
@inline(.always)
def _pack_dep_args[
    o: ImmOrigin
](deps: Span[LegacyDeviceGraphNode[o], _]) -> _GraphDepArgs[deps.origin]:
    """Packs an explicit dependency list into the (ids, count) pair used by
    the AsyncRT_DeviceGraphBuilder_add* C ABI exports.

    `DeviceGraphNode` is a single-Int32 struct, so `Span.unsafe_ptr()` can
    be bitcast directly to `Pointer[Int32]`. The matching C++ side
    static_asserts this layout invariant in MojoBindings.cpp.

    The returned `_GraphDepArgs` carries `deps.origin`, so the borrow
    checker keeps `deps` alive for as long as the packed `ids` pointer is
    in use.
    """
    return _GraphDepArgs[deps.origin](
        ids=deps.unsafe_ptr().unsafe_bitcast[Int32](),
        count=Int64(len(deps)),
    )


@doc_hidden
struct LegacyDeviceGraphMemoryPool(Equatable, ImplicitlyCopyable, Writable):
    """Owning handle to a device graph memory pool shared across graphs.

    Every allocation a device graph records must stay reserved for the graph's
    lifetime, since the graph bakes raw addresses into its nodes. By default
    each builder creates a private pool, so graphs never share activation
    memory; handing the same pool to several builders (via
    `DeviceGraphCache.get_or_create_pool()`) lets their graphs reuse one
    another's transient allocations instead.

    Sharing is sound only while the graphs sharing a pool replay serially in
    recording order and do not rely on transient allocations persisting across
    replays.

    Not re-exported from `max.gpu.host`: the HAL build shares that package's
    `__init__.mojo` but swaps this module for a stub without this type.
    """

    var _handle: _DeviceGraphMemoryPoolPtr[mut=True]
    var _ctx: LegacyDeviceContext[]

    def __init__(out self, ctx: DeviceContext[]):
        """Creates a fresh pool bound to the context's device.

        Args:
            ctx: The device context whose device the pool allocates from.
        """
        var legacy_ctx = ctx.unwrap_legacy()
        # DeviceGraphMemoryPool *AsyncRT_DeviceContext_createGraphMemoryPool(
        #     DeviceContext *ctx)
        self._handle = external_call[
            "AsyncRT_DeviceContext_createGraphMemoryPool",
            _DeviceGraphMemoryPoolPtr[mut=True],
            _DeviceContextPtr[mut=True],
        ](legacy_ctx._handle)
        self._ctx = legacy_ctx

    def __init__(out self, *, copy: Self):
        """Creates a copy of an existing pool handle by incrementing its
        reference count.

        Args:
            copy: The pool handle to copy.
        """
        # void AsyncRT_DeviceGraphMemoryPool_retain(DeviceGraphMemoryPool *pool)
        external_call[
            "AsyncRT_DeviceGraphMemoryPool_retain",
            NoneType,
            _DeviceGraphMemoryPoolPtr[mut=True],
        ](copy._handle)
        self._handle = copy._handle
        self._ctx = copy._ctx

    def __deinit__(deinit self):
        """Releases this reference to the pool."""
        # void AsyncRT_DeviceGraphMemoryPool_release(DeviceGraphMemoryPool *pool)
        external_call[
            "AsyncRT_DeviceGraphMemoryPool_release",
            NoneType,
            _DeviceGraphMemoryPoolPtr[mut=True],
        ](self._handle)

    def __eq__(self, other: LegacyDeviceGraphMemoryPool) -> Bool:
        return self._handle == other._handle

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "DeviceGraphCache(", self._handle, ", ", self._ctx.api(), ")"
        )


struct LegacySMPartition(ImplicitlyCopyable):
    """Owning handle to SMs that device graph nodes can be confined to.

    One thread at a time may use it. Not re-exported from `max.gpu.host`, like
    `LegacyDeviceGraphMemoryPool`.
    """

    var _handle: _SMPartitionPtr[mut=True]

    @doc_hidden
    def __init__(out self, *, owned_handle: _SMPartitionPtr[mut=True]):
        self._handle = owned_handle

    def __init__(out self, *, copy: Self):
        """Copies the handle and retains the partition.

        Args:
            copy: The handle to copy.
        """
        # void AsyncRT_SMPartition_retain(SMPartition *partition)
        external_call[
            "AsyncRT_SMPartition_retain",
            NoneType,
            _SMPartitionPtr[mut=True],
        ](copy._handle)
        self._handle = copy._handle

    def __deinit__(deinit self):
        """Releases this reference to the partition."""
        # void AsyncRT_SMPartition_release(SMPartition *partition)
        external_call[
            "AsyncRT_SMPartition_release",
            NoneType,
            _SMPartitionPtr[mut=True],
        ](self._handle)

    def sm_count(self) -> Int:
        """Returns the partition's SM count, after the driver's rounding.

        Returns:
            The SM count.
        """
        # uint32_t AsyncRT_SMPartition_smCount(SMPartition *partition)
        return Int(
            external_call[
                "AsyncRT_SMPartition_smCount",
                UInt32,
                _SMPartitionPtr[mut=True],
            ](self._handle)
        )


@fieldwise_init
struct LegacySMPartitionSplit(Copyable, Movable):
    """The result of `DeviceGraphBuilder.split_sms()`."""

    var partition: LegacySMPartition
    """The requested SMs."""

    var remainder: Optional[LegacySMPartition]
    """The other SMs, if any. They have weaker co-scheduling guarantees."""


@fieldwise_init
struct LegacyStableAddr(TrivialRegisterPassable):
    """Identifies a stable address slot.

    A slot is a graph-lifetime location in device memory holding one device data
    pointer. The slot's own address never changes, so a recorded graph may bake
    it in; its contents are the value the graph most recently replayed through
    `DeviceGraph.replay_collective()` published with
    `DeviceGraphBuilder.place_stable()`. A view over a slot must therefore read
    the data pointer when it is used rather than when it is constructed; see
    `stable_tile_tensor()` in the `extensibility` package.

    Both pointer layers are device addresses. The slot lives in device memory
    so that graphs on other devices can read it, and it holds a device data
    pointer. Neither layer may be dereferenced on the host.
    """

    var ptr: Pointer[
        Pointer[NoneType, MutUnsafeUntrackedOrigin], ImmUnsafeUntrackedOrigin
    ]
    """Device address of the slot; the slot holds the device data pointer."""


struct LegacyDeviceGraphCache(Movable):
    """Holds the device graphs a model has already built, keyed for reuse.

    A graph is expensive to record and instantiate, so
    [`DeviceGraph.create()`](/api/mojo/max/gpu/host/device_graph/DeviceGraph/#create)
    consults a cache before doing either. The key is derived from the graph's
    inputs, so a later call with equivalent inputs replays the graph the first
    call built.

    Each individual operation is safe to call concurrently. A miss is not
    exclusive, though: callers that miss together will each build a graph and the
    last one to `add()` wins, so concurrent first use of one key costs duplicated
    recording rather than a single shared graph.
    """

    var _cache: Dict[String, LegacyDeviceGraph]
    var _pools: Dict[Int, LegacyDeviceGraphMemoryPool]
    """Shared memory pools, one per device context the cache has seen, keyed
    by the context's pointer identity. Each pool retains its C++ context, so a
    key's referent stays alive for as long as its entry does."""

    var _stable: Dict[String, List[LegacyDeviceBuffer[DType.uint64]]]
    """Stable address slots, one list per collective keyed by the collective's
    identity. Each slot is a one-pointer device buffer; the cache owns them so
    they outlive every graph variant that bakes in their addresses."""

    var _lock: BlockingSpinLock
    """Lock used to allow safe mutation of this structure in a concurrent
    context. The general assumption this type makes is that locks are held for
    a very short duration."""

    def __init__(out self):
        """Creates an empty cache."""
        self._cache = {}
        self._pools = {}
        self._stable = {}
        self._lock = BlockingSpinLock()

    @staticmethod
    def make_key[
        *Ts: LegacyDeviceGraphInput
    ](
        build: Some[def[o: ImmOrigin](mut LegacyDeviceGraphBuilder[o]) raises],
        *inputs: *Ts,
    ) -> String:
        """Derives the cache key for a graph built from the given inputs.

        Two calls agree on a key exactly when they pass the same work function
        and their inputs write the same contributions in the same order.

        Parameters:
            Ts: Types of the device graph inputs.

        Args:
            build: The work function that records the graph. Its type is what
                identifies the graph independently of its inputs; the function
                is never called here.
            inputs: The inputs whose contributions distinguish this graph.

        Returns:
            The cache key.
        """
        return Self._make_key(build, inputs)

    @staticmethod
    def make_key[
        *Ts: LegacyDeviceGraphInput
    ](*inputs: *Ts,) -> String:
        """Derives the input-only cache key for a graph.

        The returned key covers only the inputs; the caller is responsible for
        combining it with any closure/work-function identity. This is useful
        when the closure identity is handled separately, e.g. by
        `DeviceGraph.create_collective`.

        Parameters:
            Ts: Types of the device graph inputs.

        Args:
            inputs: The inputs whose contributions distinguish this graph.

        Returns:
            The cache key.
        """
        var key = String()

        comptime for i in range(len(Ts)):
            if i > 0:
                key.write("|")
            inputs[i].write_graph_key(key)

        return key^

    @staticmethod
    def _closure_key(func: Some[AnyType]) -> String:
        comptime name = reflect[type_of(func)].name()
        return String(name)

    # Takes the pack itself so a variadic caller can forward its own inputs,
    # which the variadic spelling above cannot express.
    @staticmethod
    def _make_key[
        origin: ImmOrigin, //, *Ts: LegacyDeviceGraphInput
    ](
        build: Some[def[o: ImmOrigin](mut LegacyDeviceGraphBuilder[o]) raises],
        inputs: VariadicPack[
            origin=origin, element_trait=LegacyDeviceGraphInput, False, *Ts
        ],
    ) -> String:
        var key = Self._closure_key(build)

        # if case .some(ctx) = ctx:
        #     key.write(t"Device({ctx.device().id})", "|")

        # Every contribution is separated, so no set of inputs can spell the
        # same key as a different set by running together -- inputs writing
        # `1` then `23` must not collide with `12` then `3`. Framing the key
        # here rather than in `write_graph_key` keeps that guarantee
        # independent of how each input chooses to describe itself.
        comptime for i in range(len(Ts)):
            key.write("|")
            inputs[i].write_graph_key(key)

        return key^

    def lookup(mut self, key: String) -> Optional[LegacyDeviceGraph]:
        """Returns the graph stored under a key, if there is one.

        Args:
            key: The cache key to look up.

        Returns:
            The cached graph, or `None` on a miss.
        """
        with BlockingScopedLock(self._lock):
            # A copy, so it stays valid once another thread may replace the
            # entry.
            return self._cache.find(key)

    def cache(
        mut self, var key: String, var graph: LegacyDeviceGraph
    ) -> LegacyDeviceGraph:
        """Interns the device graph identified by the given key.

        If there is already a graph identified by the given key, that graph is
        returned. Otherwise, the supplied graph is inserted into the cache and
        returned.

        Args:
            key: The cache key to store the graph under.
            graph: The graph to store.

        Returns:
            The canonicalized graph in the cache.
        """
        with BlockingScopedLock(self._lock):
            var result = self._cache.find(key)
            if result:
                return result.take()

            self._cache[key^] = graph
            return graph^

    @doc_hidden
    def get_or_create_pool(
        mut self, ctx: DeviceContext[]
    ) -> LegacyDeviceGraphMemoryPool:
        """Returns the shared memory pool for a device context, creating it on
        first use.

        Graphs built through this cache allocate from one pool per context, so
        they share activation memory instead of each reserving its own. The
        graphs a model caches replay serially in recording order, which is
        what makes the sharing sound (see `DeviceGraphMemoryPool`).

        Args:
            ctx: The device context whose pool to return.

        Returns:
            The pool shared by every graph this cache builds against `ctx`.
        """
        var key = Int(ctx.unwrap_legacy()._handle.unsafe_value())
        # This is its own `_lock` acquisition: the lock is not reentrant, so
        # this method must never be called from inside `lookup` or `cache`.
        with BlockingScopedLock(self._lock):
            var found = self._pools.find(key)
            if found:
                return found.take()

            var pool = LegacyDeviceGraphMemoryPool(ctx)
            self._pools[key] = pool
            return pool^

    @doc_hidden
    def get_or_create_stable_slots[
        N: Int
    ](
        mut self,
        key: String,
        ctxs: Array[DeviceContext[], N],
        devices: List[Int],
    ) raises -> List[LegacyStableAddr]:
        """Returns the stable address slots of a collective, allocating them on
        first use.

        Every graph variant of one collective must agree on its slots: a graph
        on one device bakes in the addresses of slots that graphs on other
        devices publish into, whichever variant of those graphs happens to
        run. The table is therefore keyed by the collective's identity rather
        than by its inputs, and lives as long as the cache.

        Parameters:
            N: Number of device contexts in the collective.

        Args:
            key: Identity of the collective.
            ctxs: The collective's device contexts.
            devices: For each slot, the index into `ctxs` of the device whose
                memory holds it.

        Returns:
            One slot per entry of `devices`.

        Raises:
            If a device index is out of range or allocating a slot fails.
        """
        with BlockingScopedLock(self._lock):
            var found = self._stable.find(key)
            if found:
                return Self._slots_of(found.take())

        # Allocate outside the lock. A caller that missed at the same time may
        # insert first, in which case its slots win, matching `cache()`.
        var buffers = List[LegacyDeviceBuffer[DType.uint64]]()
        for device in devices:
            if device < 0 or device >= N:
                raise Error(
                    String(
                        t"stable slot device index {device} is out of range"
                        t" for a collective of {N} device(s)"
                    )
                )
            buffers.append(
                ctxs[device]
                .enqueue_create_buffer[DType.uint64](1)
                .unwrap_legacy()
            )

        with BlockingScopedLock(self._lock):
            var existing = self._stable.find(key)
            if existing:
                return Self._slots_of(existing.take())
            var slots = Self._slots_of(buffers)
            self._stable[key] = buffers^
            return slots^

    @staticmethod
    def _slots_of(
        buffers: List[LegacyDeviceBuffer[DType.uint64]],
    ) -> List[LegacyStableAddr]:
        var slots = List[LegacyStableAddr](capacity=len(buffers))
        for i in range(len(buffers)):
            var buffer = buffers[i]
            slots.append(
                LegacyStableAddr(
                    buffer.unsafe_ptr()
                    .unsafe_bitcast[
                        Pointer[NoneType, MutUnsafeUntrackedOrigin]
                    ]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
            )
        return slots^


@doc_hidden
struct LegacyDeviceGraphInputKind(Equatable, TrivialRegisterPassable):
    """How a tensor participates as a device graph input.

    The kind decides two things at once: what `DeviceGraphInput.allocate_stable`
    hands the build closure to record against, and what `write_graph_key`
    contributes to the graph cache key.

    - `data`: a device tensor the graph reads. Copied into a graph-owned
      stable location at each replay; keyed on shape and dtype.
    - `mutable`: a buffer the graph writes in place (a KV cache). Recorded at
      its live address with no copy; keyed on shape, dtype and address, so a
      moved buffer rebuilds instead of replaying a stale address.
    - `host`: a host-resident tensor whose values recorded ops read at enqueue
      time. Copied into a host-pool stable location; keyed on its full
      contents, so changed bytes re-record.
    - `shape_only`: a tensor the graph reads only for its shape, typically a
      peer device's tensor whose dimensions size this device's work. Recorded
      at its live address with no copy, and keyed on shape and dtype alone:
      the graph baked nothing but the shape, so a same-shape tensor at any
      address replays correctly.
    """

    var value: Int

    comptime data = LegacyDeviceGraphInputKind(0)
    comptime mutable = LegacyDeviceGraphInputKind(1)
    comptime host = LegacyDeviceGraphInputKind(2)
    comptime shape_only = LegacyDeviceGraphInputKind(3)

    def __init__(out self, value: Int):
        self.value = value


trait LegacyDeviceGraphInput(ImplicitlyCopyable):
    """A device graph input that contributes to the graph's cache key."""

    def write_graph_key(self, mut writer: Some[Writer]):
        """Writes this input's contribution to a graph's cache key.

        Write whatever distinguishes graphs that must not be shared: two inputs
        that write the same bytes are treated as interchangeable. Contributions
        are separated from each other by
        [`DeviceGraphCache.make_key()`](/api/mojo/max/gpu/host/device_graph/DeviceGraphCache/#make_key),
        so there is no need to delimit or tag the output for that purpose.

        Args:
            writer: The writer accumulating the cache key.
        """
        ...

    def allocate_stable(
        self, mut builder: LegacyDeviceGraphBuilder
    ) raises -> Self:
        """Returns a graph-owned value of this type for the graph to record.

        Allocate through
        [`DeviceGraphBuilder.create_input_buffer()`](/api/mojo/max/gpu/host/device_graph/DeviceGraphBuilder/#create_input_buffer),
        which reserves the address for the graph's lifetime and registers it, and
        describe the result with the same shape and dtype as `self`.

        Read only `self`'s shape, unless the input's data is host-resident,
        in which case also copy `self`'s contents into the stable allocation
        before returning. Recorded ops read host values at enqueue time, so
        the stable location must already hold the caller's bytes while the
        build closure records.

        A *mutable* input the graph writes in place (a KV cache, for example)
        must instead call
        [`DeviceGraphBuilder.register_in_place_input()`](/api/mojo/max/gpu/host/device_graph/DeviceGraphBuilder/#register_in_place_input)
        and return a value aliasing `self`: a private stable copy would
        silently discard the graph's writes. Such an implementation must
        include the input's address in `write_graph_key`, so a moved buffer
        misses the cache and forces a rebuild instead of replaying stale
        addresses.

        Args:
            builder: The builder for the graph under construction.

        Returns:
            A value of the same type backed by the graph's memory pool, or —
            for a mutable in-place input — a value aliasing `self`.

        Raises:
            If allocating from the graph's memory pool fails.
        """
        ...


struct LegacyDeviceGraph(ImplicitlyCopyable, Writable):
    """Represents an instantiated device graph that can be replayed.

    A `DeviceGraph` captures a sequence of GPU operations (such as kernel
    launches) as a reusable graph. Once instantiated from a
    `DeviceGraphBuilder`, the graph can be replayed multiple times at a
    lower overhead than re-enqueueing each operation individually.

    To obtain a `DeviceGraph`, use
    [`DeviceGraph.create()`](/api/mojo/max/gpu/host/device_graph/DeviceGraph/#create).

    Graph capture is currently implemented for CUDA and HIP devices only.
    Creating a graph on any other device, such as an Apple GPU or a CPU, raises.
    """

    var _handle: _DeviceGraphPtr[mut=True]

    @doc_hidden
    def __init__(out self, handle: _DeviceGraphPtr[mut=True]):
        self._handle = handle

    def __init__(out self, *, copy: Self):
        """Creates a copy of an existing device graph by incrementing its
        reference count.

        Args:
            copy: The device graph to copy.
        """
        # void AsyncRT_DeviceGraph_retain(DeviceGraph *graph)
        external_call[
            "AsyncRT_DeviceGraph_retain",
            NoneType,
            _DeviceGraphPtr[mut=True],
        ](copy._handle)
        self._handle = copy._handle

    def __deinit__(deinit self):
        """Releases resources associated with this device graph."""
        # void AsyncRT_DeviceGraph_release(DeviceGraph *graph)
        external_call[
            "AsyncRT_DeviceGraph_release",
            NoneType,
            _DeviceGraphPtr[mut=True],
        ](self._handle)

    @doc_hidden
    def take_handle(deinit self) -> _DeviceGraphPtr[mut=True]:
        """Surrenders the owning handle net-zero, suppressing the destructor.

        Returns:
            The owning `DeviceGraph*`; the caller must hand it to a runtime owner
            that adopts it without an extra reference.
        """
        return self._handle

    def replay(self) raises:
        """Replays the captured sequence of GPU operations.

        Submits the pre-captured sequence of operations for execution on the
        device. This is more efficient than re-enqueueing each operation
        individually because the graph has already been compiled and
        instantiated by the driver.

        Raises:
            If replay fails.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext, DeviceGraph, DeviceGraphBuilder

        def kernel():
            print("replaying")

        with DeviceContext() as ctx:
            var compiled_fn = ctx.compile_function[kernel]()

            def build(mut builder: DeviceGraphBuilder) raises {imm}:
                _ = builder.add_function(
                    compiled_fn, grid_dim=1, block_dim=1, dependencies=[]
                )

            var graph = DeviceGraph.create(ctx, build)
            graph.replay()
            graph.replay()  # replay as many times as needed
            ctx.synchronize()
        ```
        """
        comptime guard not HAL_DEVICE_CONTEXT else:
            raise Error(
                "device graphs are unsupported by the HAL DeviceContext"
            )
        # const char *AsyncRT_DeviceGraph_replay(DeviceGraph *graph)
        _checked(
            external_call[
                "AsyncRT_DeviceGraph_replay",
                _CString[],
                _DeviceGraphPtr[mut=True],
            ](self._handle)
        )

    @staticmethod
    def replay_collective[
        N: Int
    ](
        graphs: Array[LegacyDeviceGraph, N],
        ctxs: Array[DeviceContext[], N],
    ) raises:
        """Replays the graphs of a collective, publishing their stable
        addresses first.

        Every graph's `DeviceGraphBuilder.place_stable()` values are written
        into their slots, each device's stream is made to wait on every other
        device's writes, and then every graph is replayed. The waits are
        device-side events rather than host synchronization, so the publishes
        overlap with each other. The call returns only after every context
        has finished its replay, unlike `replay()`, which is asynchronous.

        This mirrors the MGP `mgp_device_graph_collective_execute` primitive
        implemented in C++, which host-synchronizes between the publishes and
        the replays instead.

        Parameters:
            N: Number of graphs in the collective.

        Args:
            graphs: The graphs `DeviceGraph.create_collective()` returned, in
                the order it returned them.
            ctxs: The device contexts the graphs were created on, in the same
                order.

        Raises:
            If publishing a slot, enqueuing a wait, replaying a graph, or
            synchronizing a context fails.
        """
        comptime guard not HAL_DEVICE_CONTEXT else:
            raise Error(
                "device graphs are unsupported by the HAL DeviceContext"
            )
        for graph in graphs:
            graph._patch_stable_addresses()

        # Each device must wait for all other devices to complete the
        # address patching process.
        for i in range(N):
            for j in range(N):
                if i != j:
                    ctxs[i].enqueue_wait_for(ctxs[j])

        for graph in graphs:
            graph.replay()

        for ctx in ctxs:
            ctx.synchronize()

    def _patch_stable_addresses(self) raises:
        """Enqueues the writes that publish this graph's
        [`DeviceGraphBuilder.place_stable()`](/api/mojo/max/gpu/host/device_graph/DeviceGraphBuilder/#place_stable)
        values into their stable address slots.

        The writes are asynchronous on this graph's device context. Because a
        graph on another device may read a slot as soon as it launches, call
        this for every graph of a collective and synchronize the contexts that
        published before replaying any of them. A graph that publishes nothing
        does nothing here.

        Raises:
            If a slot write cannot be enqueued.
        """
        # const char *AsyncRT_DeviceGraph_patchStableAddresses(
        #     DeviceGraph *graph)
        _checked(
            external_call[
                "AsyncRT_DeviceGraph_patchStableAddresses",
                _CString[],
                _DeviceGraphPtr[mut=True],
            ](self._handle)
        )

    @staticmethod
    def create_collective[
        N: Int,
        //,
    ](
        ctxs: Array[DeviceContext[], N],
        build_for: Some[def[n: Int](mut LegacyDeviceGraphBuilder[_]) raises],
        key_for: Some[def[n: Int]() raises -> String],
        cache: Pointer[mut=True, LegacyDeviceGraphCache, _],
        *,
        stable_devices: List[Int] = [],
    ) raises -> Array[LegacyDeviceGraph, N]:
        """Builds a `DeviceGraph` for every device in `ctxs` against a shared
        cache.

        For each device `i` in `range(N)`, instantiates a graph from
        `build_for[i]` on `ctxs[i]` and consults `cache` for a matching entry.
        On a hit the cached graph is returned and `build_for[i]` is never
        called.

        The graphs exchange values through stable address slots, which the cache
        owns and every variant of the collective shares (see
        `DeviceGraphCache.get_or_create_stable_slots()`). The slots are
        installed on each builder before `build_for[i]` runs, so the callback
        may reach them with `DeviceGraphBuilder.get_stable()` and
        `DeviceGraphBuilder.place_stable()`. Replay the returned graphs with
        `DeviceGraph.replay_collective()`, which publishes every slot's value
        and orders the publishes ahead of every graph's launch.

        Parameters:
            N: Number of device contexts, and the resulting graph count.

        Args:
            ctxs: The device contexts to build graphs for.
            build_for: Per-device callback, indexed by the device ordinal,
                that adds nodes to the supplied builder. Invoked only on a
                cache miss for that device.
            key_for: Per-device function returning the runtime portion of the
                cache key. This function is generated by the graph compiler
                based on the computed interface of the device graph.
            cache: The cache to consult and store newly built graphs in.
            stable_devices: For each stable address slot the graphs may
                reference by index, the index into `ctxs` of the device whose
                memory holds it. Empty when the collective uses no slots.

        Returns:
            One instantiated `DeviceGraph` per entry of `ctxs`, in the same
            order.

        Raises:
            If any device in `ctxs` lacks graph support, or if `build_for[i]`,
            `key_for[i]`, graph builder creation, or instantiation fails.

        Example:

        ```mojo
        from max.gpu.host import (
            DeviceContext, DeviceGraph, DeviceGraphBuilder, DeviceGraphCache
        )

        def kernel_a():
            print("a")

        def kernel_b():
            print("b")

        with DeviceContext() as ctx:
            var f0 = ctx.compile_function[kernel_a]()
            var f1 = ctx.compile_function[kernel_b]()
            var contexts: Array[DeviceContext[], 2] = [ctx, ctx]
            var cache = DeviceGraphCache()

            def build_for[n: Int](mut b: DeviceGraphBuilder[_]) raises {imm}:
                comptime if n == 0:
                    _ = b.add_function(f0, grid_dim=1, block_dim=1, dependencies=[])
                else:
                    _ = b.add_function(f1, grid_dim=1, block_dim=1, dependencies=[])

            def key_for[n: Int]() {imm} -> String:
                comptime if n == 0:
                    return "graph_a"
                else:
                    return "graph_b"

            var graphs = DeviceGraph.create_collective(
                contexts,
                build_for,
                key_for,
                cache=Pointer(to=cache),
            )
            graphs[0].replay()
            graphs[1].replay()
            ctx.synchronize()
        ```
        """
        comptime guard not HAL_DEVICE_CONTEXT else:
            raise Error(
                "device graphs are unsupported by the HAL DeviceContext"
            )
        var result = Array[Optional[LegacyDeviceGraph], N]()

        # Slots are keyed by the collective alone: every device's graph, in
        # every variant, must see the same addresses.
        var slots = List[LegacyStableAddr]()
        if len(stable_devices) > 0:
            slots = cache[].get_or_create_stable_slots(
                LegacyDeviceGraphCache._closure_key(build_for),
                ctxs,
                stable_devices,
            )

        comptime for i in range(N):
            var ctx = ctxs[i]
            var key = LegacyDeviceGraphCache._closure_key(build_for)
            key.write(t"|Device({ctx.device().id})|")
            key.write(key_for[i]())

            def build(mut b: LegacyDeviceGraphBuilder[_]) raises {imm}:
                b._set_stable_slots(slots.copy())
                build_for[i](b)

            # Caching of command buffers can easily exceed the maximum number of
            # supported command buffers. For now, restrict caching to genuine device
            # graph implementations.
            if ctx.api() not in ("cuda", "hip"):
                result[i] = Self.create(ctx, build)
                continue

            var found = cache[].lookup(key)
            if found:
                _logger.info("found existing device graph for key", key)
                result[i] = found.take()
                continue

            _logger.info("recording new device graph for key", key)

            # Graphs built through the cache draw from one pool per device
            # context, so they share activation memory. Cached graphs replay
            # serially in recording order, which is what makes sharing sound.
            var graph = Self._create(
                ctxs[i], build, cache[].get_or_create_pool(ctxs[i])
            )
            result[i] = cache[].cache(key^, graph^)

        return Array[LegacyDeviceGraph, N](
            fill_with=lambda i {mut result}: result[i].take()
        )

    @staticmethod
    def create[
        *Ts: LegacyDeviceGraphInput,
    ](
        ctx: DeviceContext,
        build: Some[def[o: ImmOrigin](mut LegacyDeviceGraphBuilder[o]) raises],
        *inputs: *Ts,
        cache: Pointer[mut=True, LegacyDeviceGraphCache, _],
    ) raises -> LegacyDeviceGraph:
        """Builds and instantiates a device graph, reusing a cached one if it
        can.

        Behaves like the uncached overload, except that a graph an earlier call
        built from equivalent `inputs` is returned as-is and `build` is never
        called.

        Parameters:
            Ts: Types of the device graph inputs.

        Args:
            ctx: Device context for the target device.
            build: Callback that adds nodes to the supplied builder, called only
                on a cache miss.
            inputs: The device graph inputs the cache key is derived from.
            cache: The cache to consult, and to store a newly built graph in.

        Returns:
            The instantiated device graph, which may be one a previous call
            built.

        Raises:
            If `ctx` is on a device without graph support, or if graph builder
            creation, `build`, or instantiation fails.

        Example:

        ```mojo
        from max.gpu.host import (
            DeviceContext, DeviceGraph, DeviceGraphBuilder, DeviceGraphCache
        )

        def kernel():
            print("replaying")

        with DeviceContext() as ctx:
            var compiled_fn = ctx.compile_function[kernel]()
            var cache = DeviceGraphCache()

            def build(mut builder: DeviceGraphBuilder) raises {imm}:
                _ = builder.add_function(
                    compiled_fn, grid_dim=1, block_dim=1, dependencies=[]
                )

            # The second call reuses the graph the first one built.
            var graph = DeviceGraph.create(ctx, build, cache=Pointer(to=cache))
            var same = DeviceGraph.create(ctx, build, cache=Pointer(to=cache))
            ctx.synchronize()
        ```
        """
        comptime guard not HAL_DEVICE_CONTEXT else:
            raise Error(
                "device graphs are unsupported by the HAL DeviceContext"
            )
        var ctxs: Array[DeviceContext[], 1] = [ctx.assert_default_target()]

        def collective_key[n: Int]() {imm} -> String:
            comptime assert n == 0
            return LegacyDeviceGraphCache._make_key(build, inputs)

        def collective_build[
            n: Int
        ](mut builder: LegacyDeviceGraphBuilder[_]) raises {imm}:
            comptime assert n == 0
            build(builder)

        var graphs = Self.create_collective(
            ctxs,
            collective_build,
            collective_key,
            cache,
        )

        return graphs[0]

    @staticmethod
    def create(
        ctx: DeviceContext,
        build: Some[def[o: ImmOrigin](mut LegacyDeviceGraphBuilder[o]) raises],
    ) raises -> LegacyDeviceGraph:
        """Builds and instantiates a device graph within a scoped callback.

        Calls `build` with a fresh `DeviceGraphBuilder`, then instantiates the
        result into a replayable `DeviceGraph`. The builder, and any
        `DeviceGraphNode` handles obtained from it, are valid only for the
        duration of `build`: their origin is scoped to this call and cannot
        escape it, so a node handle cannot be stored beyond the callback or
        used with a different graph.

        Pass a `cache` to the overload above to reuse a previously built graph
        instead of recording one on every call.

        Graph capture is currently implemented for CUDA and HIP devices only.
        On any other device, such as an Apple GPU or a CPU, this raises before
        `build` runs.

        Args:
            ctx: Device context for the target device.
            build: Callback that adds nodes to the supplied builder. It
                receives the builder by mutable reference and therefore
                cannot instantiate it directly; instantiation happens here
                once the callback returns.

        Returns:
            The instantiated device graph.

        Raises:
            If `ctx` is on a device without graph support, or if graph builder
            creation, `build`, or instantiation fails.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext, DeviceGraph, DeviceGraphBuilder

        def kernel(x: Int):
            print("Value:", x)

        with DeviceContext() as ctx:
            var compiled_fn = ctx.compile_function[kernel]()

            def build(mut builder: DeviceGraphBuilder) raises {imm}:
                _ = builder.add_function(
                    compiled_fn, 42, grid_dim=1, block_dim=1, dependencies=[]
                )

            var graph = DeviceGraph.create(ctx, build)
            graph.replay()
            ctx.synchronize()
        ```
        """
        comptime guard not HAL_DEVICE_CONTEXT else:
            raise Error(
                "device graphs are unsupported by the HAL DeviceContext"
            )
        var result: _DeviceGraphBuilderPtr[mut=True] = {}

        # const char *AsyncRT_DeviceContext_createGraphBuilder(
        #     DeviceGraphBuilder **result, DeviceContext *ctx)
        _checked(
            external_call[
                "AsyncRT_DeviceContext_createGraphBuilder",
                _CString[],
                Pointer[_DeviceGraphBuilderPtr[mut=True], origin_of(result)],
                _DeviceContextPtr[mut=True],
            ](
                Pointer(to=result),
                ctx.assert_default_target().unwrap_legacy()._handle,
            )
        )
        var arena: Int = 0
        var builder = LegacyDeviceGraphBuilder[origin_of(arena)](
            result, ctx.assert_default_target()
        )
        build(builder)

        return builder^.instantiate()

    @staticmethod
    def _create(
        ctx: DeviceContext[],
        build: Some[def[o: ImmOrigin](mut LegacyDeviceGraphBuilder[o]) raises],
        pool: LegacyDeviceGraphMemoryPool,
    ) raises -> LegacyDeviceGraph:
        """Builds and instantiates a device graph that allocates from a shared
        memory pool.

        Behaves like the public uncached overload, except the builder draws
        its allocations from `pool` instead of a builder-private one, so the
        resulting graph shares activation memory with every other graph built
        against the same pool. Graphs sharing a pool must replay serially in
        recording order (see `DeviceGraphMemoryPool`).

        Args:
            ctx: Device context for the target device.
            build: Callback that adds nodes to the supplied builder.
            pool: The shared memory pool to allocate from; must belong to
                `ctx`'s device.

        Returns:
            The instantiated device graph.

        Raises:
            If graph builder creation, `build`, or instantiation fails.
        """
        var result: _DeviceGraphBuilderPtr[mut=True] = {}

        # const char *AsyncRT_DeviceContext_createGraphBuilderWithPool(
        #     DeviceGraphBuilder **result, DeviceContext *ctx,
        #     DeviceGraphMemoryPool *pool)
        _checked(
            external_call[
                "AsyncRT_DeviceContext_createGraphBuilderWithPool",
                _CString[],
                Pointer[_DeviceGraphBuilderPtr[mut=True], origin_of(result)],
                _DeviceContextPtr[mut=True],
                _DeviceGraphMemoryPoolPtr[mut=True],
            ](
                Pointer(to=result),
                ctx.unwrap_legacy()._handle,
                pool._handle,
            )
        )
        var arena: Int = 0
        var builder = LegacyDeviceGraphBuilder[origin_of(arena)](result, ctx)
        build(builder)

        return builder^.instantiate()


struct LegacyDeviceGraphBuilder[arena_origin: ImmOrigin](Movable):
    """Builder for explicit device graph construction.

    A `DeviceGraphBuilder` is handed to the callback passed to
    [`DeviceGraph.create()`](/api/mojo/max/gpu/host/device_graph/DeviceGraph/#create).
    Callers add kernel nodes via `add_function()` from within that callback,
    which then instantiates a reusable `DeviceGraph`.

    The builder, and any `DeviceGraphNode` handles it produces, are valid only
    for the duration of the callback: their origin is scoped to the
    `DeviceGraph.create` call and cannot escape it.

    Parameters:
        arena_origin: Origin of the enclosing `DeviceGraph.create` scope.

    Example:

    ```mojo
    from max.gpu.host import DeviceContext, DeviceGraph, DeviceGraphBuilder

    def kernel(x: Int):
        print("Value:", x)

    with DeviceContext() as ctx:
        var compiled_fn = ctx.compile_function[kernel]()

        def build(mut builder: DeviceGraphBuilder) raises {imm}:
            _ = builder.add_function(
                compiled_fn, 42, grid_dim=1, block_dim=1, dependencies=[]
            )

        var graph = DeviceGraph.create(ctx, build)
        graph.replay()
        ctx.synchronize()
    ```
    """

    comptime Node = LegacyDeviceGraphNode[Self.arena_origin]
    """Node handle type produced by this builder, branded with the builder's
    `DeviceGraph.create` scope origin."""

    var _handle: _DeviceGraphBuilderPtr[mut=True]
    """Handle to the underlying ref-counted driver builder."""

    var _ctx: LegacyDeviceContext[]
    """The backing device context used to create the builder."""

    var _implicit_deps: List[Self.Node]
    """Predecessor edges the innermost active `region` scope injects into the
    *first* node added within it.

    Outside such a scope this is empty and node-adding methods behave exactly
    as their `dependencies` argument specifies. While a scope is active,
    `region` pushes the scope's predecessor handles here so the scope's first
    `add_*` call unions them into its own `dependencies`. Later nodes in the
    scope chain after their predecessor instead (see `_region_floor`), which
    already covers these edges transitively.
    """

    var _region_floor: Optional[Int32]
    """Id of the last node added before the innermost active `region` scope
    began, or `None` when no scope is active.

    A node whose id exceeds the floor was added by the active scope, so it is
    the chain predecessor of the next node the scope adds. `-1` is the floor
    for a scope entered before any node exists, matching the sentinel
    `AsyncRT_DeviceGraphBuilder_lastNodeIdOrNone` returns for an empty graph.
    """

    var _stable: List[LegacyStableAddr]
    """The stable address slots this graph may reference by index; installed
    by `DeviceGraph.create_collective()` before the build callback runs."""

    var _pinned_allocations: List[AnyAsyncValueRef]
    """One owning reference per `create_buffer` allocation, held for the whole
    build and dropped at `instantiate()`.

    This is to prevent Mojo's ASAP finalization from freeing memory early.
    This is a temporary measure until the graph compiler generated code threads
    lifetimes through all the APIs properly, after which memory will be kept
    live for all users."""

    var _recording_ctx: LegacyDeviceContext[]
    """The one recording context this builder hands out. The emitted kernel
    wrappers request a context per kernel, but builds are sequential and only
    one is ever live, so `recording_context()` reseats this context's chain
    root instead of constructing a fresh one each call."""

    @doc_hidden
    def __init__(
        out self,
        handle: _DeviceGraphBuilderPtr[mut=True],
        ctx: DeviceContext[],
    ) raises:
        self._handle = handle
        self._ctx = ctx.unwrap_legacy()
        self._implicit_deps = []
        self._region_floor = None
        self._stable = []
        self._pinned_allocations = []

        # The sentinel seed is never read: `recording_context()` reseats the
        # chain root before every hand-out.
        var result: _DeviceContextPtr[mut=True] = {}
        # const char *AsyncRT_DeviceGraphBuilder_recordingContext(
        #     DeviceContext **result, DeviceGraphBuilder *builder,
        #     int32_t seedNodeId)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_recordingContext",
                _CString[],
                Pointer[_DeviceContextPtr[mut=True], origin_of(result)],
                _DeviceGraphBuilderPtr[mut=True],
                Int32,
            ](
                Pointer(to=result),
                handle,
                Int32(-1),
            )
        )
        # `checkRef` transferred ownership of the fresh reference to us, so the
        # stored context must release it on destruction.
        self._recording_ctx = LegacyDeviceContext(ctx_ptr=result)
        self._recording_ctx._owning = True

    @doc_hidden
    def _set_stable_slots(mut self, var slots: List[LegacyStableAddr]):
        self._stable = slots^

    @inline(.always)
    def context(self) -> DeviceContext[]:
        """Returns the device context this builder records against.

        Unlike the `context()` accessors on buffer types, this is a non-raising
        read of the builder's stored device context (the `def` declares no
        `raises`).

        Returns:
            The `DeviceContext` backing this builder.
        """
        return DeviceContext[](
            _impl=rebind_var[DeviceContext[]._Impl](self._ctx)
        )

    @inline(.never)
    def recording_context(self) raises -> DeviceContext[]:
        """Returns a `DeviceContext` view that records into this builder.

        Operations enqueued through the returned context (kernel launches,
        copies, memsets) are recorded as graph nodes in enqueue order,
        simulating stream ordering, instead of executing eagerly. This lets
        code written against `DeviceContext` — the bulk of the standard library
        and kernels — record into a device graph without modification.

        Setup and query calls (buffer allocation, function loading, attribute
        queries) forward to the builder's backing context. Host-visible waits
        (`synchronize()`, events, timers) raise, because they observe a
        device-side result that does not exist until replay.

        Returns:
            A `DeviceContext` that records into this builder.

        Raises:
            If adding the seed node or reseating the recording context's chain
            root fails.
        """
        # Dependency tracking lives on the Mojo builder (`_implicit_deps` and
        # `region` scopes); the C++ builder does not model it. Hand the current
        # implicit predecessor across the boundary as a single "seed" node.
        # Operations recorded through the returned context chain after the
        # seed, so they respect whatever `region` scope is active when
        # `recording_context` is called. Those recorded nodes land in the same
        # id space, so the last of them becomes the chain predecessor a later
        # `add_*` in the same scope picks up, which keeps the scope serial
        # across the boundary.
        #
        # A single predecessor is the seed directly; only a predecessor set
        # that is empty or fans in from several nodes needs an empty node to
        # collapse it. The common case — the next kernel wrapper inside a
        # region — chains straight after the previous node, so a build is not
        # littered with one empty node per wrapper.
        #
        # The context itself is memoized on the builder: every call reseats the
        # chain root of the one stored recording context rather than
        # constructing a fresh one, so two hand-outs never chain after each
        # other's nodes by accident.
        var deps = self._merge_implicit([])
        var seed: Self.Node
        if len(deps) == 1:
            seed = deps[0]
        else:
            seed = self.add_empty()
        # const char *AsyncRT_DeviceContext_reseedRecording(
        #     DeviceContext *ctx, int32_t seedNodeId)
        _checked(
            external_call[
                "AsyncRT_DeviceContext_reseedRecording",
                _CString[],
                _DeviceContextPtr[mut=True],
                Int32,
            ](
                self._recording_ctx._handle,
                seed.id,
            )
        )
        return DeviceContext[](
            _impl=rebind_var[DeviceContext[]._Impl](self._recording_ctx)
        )

    def supports_sm_partitions(self) -> Bool:
        """Returns whether the backend and driver provide SM partitions.

        Returns:
            True when SM partitions are supported.
        """
        # bool AsyncRT_DeviceGraphBuilder_supportsSMPartitions(
        #     DeviceGraphBuilder *builder)
        return external_call[
            "AsyncRT_DeviceGraphBuilder_supportsSMPartitions",
            Bool,
            _DeviceGraphBuilderPtr[mut=True],
        ](self._handle)

    def split_sms(self, sm_count: Int) raises -> LegacySMPartitionSplit:
        """Splits off at least `sm_count` SMs from the device.

        Each call creates new partitions, so split once and share them.

        Args:
            sm_count: The minimum number of SMs in the partition.

        Returns:
            The partition and the remainder.

        Raises:
            If the device has no SM partitions or fewer than `sm_count` SMs.
        """
        var partition: _SMPartitionPtr[mut=True] = {}
        var remainder: _SMPartitionPtr[mut=True] = {}
        # const char *AsyncRT_DeviceGraphBuilder_splitSMs(
        #     SMPartition **partition, SMPartition **remainder,
        #     DeviceGraphBuilder *builder, uint32_t smCount)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_splitSMs",
                _CString[],
                Pointer[_SMPartitionPtr[mut=True], origin_of(partition)],
                Pointer[_SMPartitionPtr[mut=True], origin_of(remainder)],
                _DeviceGraphBuilderPtr[mut=True],
                UInt32,
            ](
                Pointer(to=partition),
                Pointer(to=remainder),
                self._handle,
                UInt32(sm_count),
            )
        )
        var rest: Optional[LegacySMPartition] = None
        if remainder:
            rest = LegacySMPartition(owned_handle=remainder)
        return LegacySMPartitionSplit(
            partition=LegacySMPartition(owned_handle=partition), remainder=rest
        )

    def set_partition(self, partition: Optional[LegacySMPartition]) raises:
        """Sets the partition for the nodes added after this call.

        Args:
            partition: The partition, or `None` for the whole device.

        Raises:
            If the partition belongs to another device, or the current
            partition's recording stream holds work not yet added to the graph.
        """
        var handle: _SMPartitionPtr[mut=True] = None
        if case .some(p) = partition:
            handle = p._handle
        # const char *AsyncRT_DeviceGraphBuilder_setPartition(
        #     DeviceGraphBuilder *builder, SMPartition *partition)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_setPartition",
                _CString[],
                _DeviceGraphBuilderPtr[mut=True],
                _SMPartitionPtr[mut=True],
            ](self._handle, handle)
        )

    @doc_hidden
    @inline(.always)
    def _merge_implicit(
        self, var dependencies: List[Self.Node]
    ) -> List[Self.Node]:
        """Unions the active scope's implicit predecessor into `dependencies`.

        Returns `dependencies` unchanged when no `region` scope is active, so
        node-adding outside a scope is unaffected.

        Within a scope, a node depends on the node the scope added before it,
        which serializes the scope's nodes; the scope's incoming predecessors
        go to the first node only, since the chain covers them transitively
        from there. "The node added before it" is read from the builder rather
        than tracked here so that nodes recorded through a
        `recording_context()` — added by the C++ builder, never through this
        method — still chain correctly.

        The edge is unioned in (order is irrelevant: the dependency list is an
        unordered predecessor set).
        """
        if case .some(floor) = self._region_floor:
            match self._last_node_id():
                case .some(last) if last > floor:
                    # If the lst dependency is named in the dependencies list,
                    # then we don't need to merge. Merging would produce
                    # duplicated dependencies which some graph APIs reject.
                    for dep in dependencies:
                        if dep.id == last:
                            return dependencies^
                    dependencies.append(Self.Node(last))
                case _:
                    dependencies.extend(Span(self._implicit_deps))
        return dependencies^

    def __deinit__(deinit self):
        """Releases resources associated with this graph builder."""
        # void AsyncRT_DeviceGraphBuilder_release(DeviceGraphBuilder *builder)
        external_call[
            "AsyncRT_DeviceGraphBuilder_release",
            NoneType,
            _DeviceGraphBuilderPtr[mut=True],
        ](self._handle)

    @doc_hidden
    def _last_node_id(self) -> Optional[Int32]:
        """Returns the id of the most recently added node, or None if no
        nodes have been added yet.

        Cannot fail. Used by `_last_node` and `region`
        to query the builder's current state.
        """
        # int32_t AsyncRT_DeviceGraphBuilder_lastNodeIdOrNone(
        #     DeviceGraphBuilder *builder)
        var id = external_call[
            "AsyncRT_DeviceGraphBuilder_lastNodeIdOrNone",
            Int32,
            _DeviceGraphBuilderPtr[mut=True],
        ](self._handle)

        if id < 0:
            return None
        return id

    @doc_hidden
    def _last_node(self) -> Optional[Self.Node]:
        """Returns a handle to the most recently added node, or `None`
        if no nodes have been added yet.

        Used internally by the public `add_*` methods to retrieve the
        handle of a node they just added; those call sites always expect
        a `some` result and unwrap via `.value()`. The handle is branded
        with the builder's `arena_origin` (a stable struct parameter), so it
        ties to the enclosing `DeviceGraph.create` scope.
        """
        var id = self._last_node_id()
        if case .some(id) = id:
            return Self.Node(id)
        return None

    @inline(.always)
    def add_function[
        *Ts: DevicePassable
    ](
        self,
        f: DeviceFunction,
        *args: *Ts,
        grid_dim: Dim,
        block_dim: Dim,
        var dependencies: List[Self.Node] = [],
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        location: Optional[SourceLocation] = None,
    ) raises -> Self.Node:
        """Adds a type-checked compiled kernel function as a node in this graph.

        Parameters:
            Ts: Argument types (must be `DevicePassable`).

        Args:
            f: The type-checked compiled function to add. Must have been
                compiled via `DeviceContext.compile_function()`.
            args: Arguments to pass to the kernel.
            grid_dim: Dimensions of the compute grid.
            block_dim: Dimensions of each thread block.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.
            cluster_dim: Cluster dimensions (optional).
            shared_mem_bytes: Amount of dynamic shared memory per block.
            attributes: Launch attributes.
            constant_memory: Constant memory mappings.
            location: Source location for the function call.

        Returns:
            A handle to the newly added kernel-dispatch node.

        Raises:
            If adding the node fails.
        """
        var grid = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "grid_dim"
        ](grid_dim, location=call_location())
        var block = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "block_dim"
        ](block_dim, location=call_location())
        dependencies = self._merge_implicit(dependencies^)
        # Build a transient enqueuer that pairs the builder handle with the
        # caller-supplied deps. It implements `_FunctionEnqueuer` so the
        # trait machinery in `_legacy_call_with_pack_checked` routes the call into
        # our C ABI, deps and all. (`_DeviceGraphBuilderEnqueuer` is defined
        # below `DeviceGraphBuilder` because it borrows `Self`.)
        var enqueuer = _DeviceGraphBuilderEnqueuer(self, dependencies^)
        var config = M_driver_queue_execute_config_gpu(
            grid=grid,
            block=block,
            shared_mem_bytes=UInt32(shared_mem_bytes.or_else(0)),
            attributes_list=attributes,
            cluster_dim=cluster_dim,
        )
        f.unwrap_legacy()._legacy_call_with_pack_checked(
            enqueuer,
            *args,
            config=config,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )
        return self._last_node().value()

    @inline(.always)
    def add_function[
        *Ts: AnyType
    ](
        self,
        f: DeviceExternalFunction,
        *args: *Ts,
        grid_dim: Dim,
        block_dim: Dim,
        var dependencies: List[Self.Node] = [],
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        location: Optional[SourceLocation] = None,
    ) raises -> Self.Node:
        """Adds an external device function as a node in this graph.

        This overload accepts a `DeviceExternalFunction` that was loaded from
        assembly code (PTX/SASS) via `DeviceContext.load_function()`. Because
        the function was not compiled from Mojo source, its arguments cannot
        be type-checked against a declared signature.

        Parameters:
            Ts: Argument types to pass to the external function.

        Args:
            f: The external device function to add.
            args: Arguments to pass to the function.
            grid_dim: Dimensions of the compute grid.
            block_dim: Dimensions of each thread block.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.
            cluster_dim: Cluster dimensions (optional).
            shared_mem_bytes: Amount of dynamic shared memory per block.
            attributes: Launch attributes.
            constant_memory: Constant memory mappings.
            location: Source location for the function call.

        Returns:
            A handle to the newly added kernel-dispatch node.

        Raises:
            If adding the node fails.
        """
        comptime assert use_legacy_backend(), (
            "DeviceGraphBuilder.add_function with an external function is only"
            " available on the legacy DeviceContext"
        )
        var grid = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "grid_dim"
        ](grid_dim, location=call_location())
        var block = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "block_dim"
        ](block_dim, location=call_location())
        dependencies = self._merge_implicit(dependencies^)
        # Build a transient enqueuer that pairs the builder handle with the
        # caller-supplied deps. It implements `_FunctionEnqueuer` so the
        # trait machinery in `_legacy_external_call_with_pack` routes the call into our
        # C ABI, deps and all. (`_DeviceGraphBuilderEnqueuer` is defined
        # below `DeviceGraphBuilder` because it borrows `Self`.)
        var enqueuer = _DeviceGraphBuilderEnqueuer(self, dependencies^)
        var config = M_driver_queue_execute_config_gpu(
            grid=grid,
            block=block,
            shared_mem_bytes=UInt32(shared_mem_bytes.or_else(0)),
            attributes_list=attributes,
            cluster_dim=cluster_dim,
        )
        f._impl._legacy_external_call_with_pack(
            enqueuer,
            *args,
            config=config,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )
        return self._last_node().value()

    @inline(.always)
    def add_function[
        declared_arg_types: TypeList[Trait=AnyType, ...],
        //,
        func: def(*args: *declared_arg_types) thin -> None,
        *actual_arg_types: DevicePassable,
        link_options: StaticString = "",
    ](
        self,
        *args: *actual_arg_types,
        grid_dim: Dim,
        block_dim: Dim,
        var dependencies: List[Self.Node] = [],
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        func_attribute: OptionalReg[FuncAttribute] = None,
        location: Optional[SourceLocation] = None,
    ) raises -> Self.Node:
        """Compiles a thin kernel and adds it as a node in this graph.

        Takes the kernel as a compile-time function pointer (`thin`) and
        compiles it with the `DeviceContext` that created this builder. This
        is the same identity as `DeviceContext.compile_function[kernel]()`.
        Capturing closures (unified closures with a `{}` capture list) use
        the `DevicePassable`- and `RegisterPassable`-constrained `add_function`
        overloads below.

        Parameters:
            declared_arg_types: Types of the arguments to pass to the device
                function.
            func: The thin kernel to compile and add as a graph node.
            actual_arg_types: The types of the arguments being passed to the
                function.
            link_options: Additional linker flags and options as a string.

        Args:
            args: Variadic arguments which are passed to the `func`.
            grid_dim: Dimensions of the compute grid.
            block_dim: Dimensions of each thread block.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.
            cluster_dim: Cluster dimensions (optional).
            shared_mem_bytes: Amount of dynamic shared memory per block.
            attributes: Launch attributes.
            constant_memory: Constant memory mappings.
            func_attribute: `CUfunction_attribute` enum.
            location: Source location for the function call.

        Returns:
            A handle to the newly added kernel-dispatch node.

        Raises:
            If adding the node fails.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext, DeviceGraph, DeviceGraphBuilder

        def kernel(x: Int):
            print("Value:", x)

        with DeviceContext() as ctx:
            def build(mut builder: DeviceGraphBuilder) raises {imm}:
                _ = builder.add_function[kernel](
                    42, grid_dim=1, block_dim=1, dependencies=[]
                )

            var graph = DeviceGraph.create(ctx, build)
            graph.replay()
            ctx.synchronize()
        ```
        """
        _check_dim_in_range["DeviceGraphBuilder.add_function", "grid_dim"](
            grid_dim, location=call_location()
        )
        _check_dim_in_range["DeviceGraphBuilder.add_function", "block_dim"](
            block_dim, location=call_location()
        )

        var gpu_kernel = self.context().compile_function[
            func, link_options=link_options
        ](func_attribute=func_attribute)

        return self.add_function(
            gpu_kernel,
            *args,
            grid_dim=grid_dim,
            block_dim=block_dim,
            dependencies=dependencies^,
            cluster_dim=cluster_dim,
            shared_mem_bytes=shared_mem_bytes,
            attributes=attributes^,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )

    @inline(.never)
    def add_function[
        FuncType: DevicePassable & def() -> None,
        //,
    ](
        self,
        func: FuncType,
        grid_dim: Dim,
        block_dim: Dim,
        var dependencies: List[Self.Node] = [],
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        func_attribute: OptionalReg[FuncAttribute] = None,
        location: Optional[SourceLocation] = None,
    ) raises -> Self.Node:
        """Compiles a `DevicePassable` capturing closure and adds it as a node.

        This overload is for closures that conform to `DevicePassable`: the
        closure (a unified closure with a `{}` capture list) is encoded via
        its `device_type` so host handles such as `DevicePointer` become
        device addresses, and `FuncType.__call__` is compiled as the kernel.
        The encoded closure is the single launch argument. Captures flow from
        the host scope into the kernel through the `DevicePassable` encoding
        rather than through explicit positional arguments.

        Parameters:
            FuncType: The closure type (usually inferred). Must conform to
                `DevicePassable` and be callable with no arguments.

        Args:
            func: The capturing closure to compile and add as a graph node.
            grid_dim: Dimensions of the compute grid.
            block_dim: Dimensions of each thread block.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.
            cluster_dim: Cluster dimensions (optional).
            shared_mem_bytes: Amount of dynamic shared memory per block.
            attributes: Launch attributes.
            constant_memory: Constant memory mappings.
            func_attribute: `CUfunction_attribute` enum.
            location: Source location for the function call.

        Returns:
            A handle to the newly added kernel-dispatch node.

        Raises:
            If compiling the closure or adding the node fails.
        """
        var grid = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "grid_dim"
        ](grid_dim, location=call_location())
        var block = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "block_dim"
        ](block_dim, location=call_location())
        dependencies = self._merge_implicit(dependencies^)

        comptime launch_target = LegacyDeviceContext[].target

        var gpu_kernel = LegacyDeviceFunction[
            FuncType.__call__, target=launch_target
        ](self._ctx, func_attribute=func_attribute)
        gpu_kernel._dump()

        # Build a transient enqueuer that pairs the builder handle with the
        # caller-supplied deps; see the other `add_function` overloads.
        var enqueuer = _DeviceGraphBuilderEnqueuer(self, dependencies^)
        var config = M_driver_queue_execute_config_gpu(
            grid=grid,
            block=block,
            shared_mem_bytes=UInt32(shared_mem_bytes.or_else(0)),
            attributes_list=attributes,
            cluster_dim=cluster_dim,
        )
        gpu_kernel._legacy_call_with_pack_checked(
            enqueuer,
            func,
            config=config,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )
        return self._last_node().value()

    @inline(.never)
    def add_function[
        FuncType: ImplicitlyCopyable & RegisterPassable & def() -> None,
        //,
    ](
        self,
        func: FuncType,
        grid_dim: Dim,
        block_dim: Dim,
        var dependencies: List[Self.Node] = [],
        cluster_dim: Optional[Dim] = None,
        shared_mem_bytes: OptionalReg[Int] = None,
        var attributes: List[LaunchAttribute] = [],
        var constant_memory: List[ConstantMemoryMapping] = [],
        func_attribute: OptionalReg[FuncAttribute] = None,
        location: Optional[SourceLocation] = None,
    ) raises -> Self.Node where not conforms_to(FuncType, DevicePassable):
        """Adds a register-passable capturing closure as a node.

        Callable values parameterized by a capturing function type cannot
        implement `DevicePassable` (that bound makes every method `capturing
        thin`). This overload is for such closures: it compiles
        `FuncType.__call__` and passes `func` by its host layout as the single
        argument. Capturing closures that do conform to `DevicePassable` use
        the encoding overload above instead.

        Parameters:
            FuncType: The closure type (usually inferred). Must conform to
                `ImplicitlyCopyable` and `RegisterPassable` and be callable
                with no arguments, and must not conform to `DevicePassable`.

        Args:
            func: The register-passable capturing closure to compile and add
                as a graph node.
            grid_dim: Dimensions of the compute grid.
            block_dim: Dimensions of each thread block.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.
            cluster_dim: Cluster dimensions (optional).
            shared_mem_bytes: Amount of dynamic shared memory per block.
            attributes: Launch attributes.
            constant_memory: Constant memory mappings.
            func_attribute: `CUfunction_attribute` enum.
            location: Source location for the function call.

        Returns:
            A handle to the newly added kernel-dispatch node.

        Raises:
            If compiling the closure or adding the node fails.
        """
        var grid = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "grid_dim"
        ](grid_dim, location=call_location())
        var block = M_driver_dim.checked[
            "DeviceGraphBuilder.add_function", "block_dim"
        ](block_dim, location=call_location())
        dependencies = self._merge_implicit(dependencies^)

        comptime launch_target = LegacyDeviceContext[].target

        var gpu_kernel = LegacyDeviceFunction[
            FuncType.__call__, target=launch_target
        ](self._ctx, func_attribute=func_attribute)
        gpu_kernel._dump()

        # Build a transient enqueuer that pairs the builder handle with the
        # caller-supplied deps; see the other `add_function` overloads.
        var enqueuer = _DeviceGraphBuilderEnqueuer(self, dependencies^)
        var config = M_driver_queue_execute_config_gpu(
            grid=grid,
            block=block,
            shared_mem_bytes=UInt32(shared_mem_bytes.or_else(0)),
            attributes_list=attributes,
            cluster_dim=cluster_dim,
        )
        gpu_kernel._legacy_call_with_pack_checked(
            enqueuer,
            host_args=(func,),
            config=config,
            constant_memory=constant_memory^,
            location=location.or_else(call_location()),
        )
        return self._last_node().value()

    @inline(.never)
    def add_copy[
        dtype: DType
    ](
        self,
        dst_buf: DeviceBuffer[dtype, ...],
        src_buf: HostBuffer[dtype, ...],
        *,
        var dependencies: List[Self.Node] = [],
    ) raises -> Self.Node:
        """Adds a host-to-device memcpy node to the graph.

        The number of bytes copied is determined by the size of the device
        buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_buf: Host buffer to copy from.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.

        Returns:
            A handle to the newly added memcpy node.

        Raises:
            If adding the node fails.
        """
        dependencies = self._merge_implicit(dependencies^)
        var dep_args = _pack_dep_args(dependencies)
        # const char *AsyncRT_DeviceGraphBuilder_addCopyHostToDevice(
        #     DeviceGraphBuilder *builder, DeviceBuffer *dst, const void *src,
        #     const int32_t *depIds, int64_t numDeps)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_addCopyHostToDevice",
                _CString[],
            ](
                self._handle,
                dst_buf.unwrap_legacy()._handle,
                src_buf.unwrap_legacy()._host_ptr,
                dep_args.ids,
                dep_args.count,
            )
        )
        return self._last_node().value()

    @inline(.never)
    def add_copy[
        dtype: DType
    ](
        self,
        dst_buf: HostBuffer[dtype, ...],
        src_buf: DeviceBuffer[dtype, ...],
        *,
        var dependencies: List[Self.Node] = [],
    ) raises -> Self.Node:
        """Adds a device-to-host memcpy node to the graph.

        The number of bytes copied is determined by the size of the device
        buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Host buffer to copy to.
            src_buf: Device buffer to copy from.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.

        Returns:
            A handle to the newly added memcpy node.

        Raises:
            If adding the node fails.
        """
        dependencies = self._merge_implicit(dependencies^)
        var dep_args = _pack_dep_args(dependencies)
        # const char *AsyncRT_DeviceGraphBuilder_addCopyDeviceToHost(
        #     DeviceGraphBuilder *builder, void *dst, DeviceBuffer *src,
        #     const int32_t *depIds, int64_t numDeps)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_addCopyDeviceToHost",
                _CString[],
            ](
                self._handle,
                dst_buf.unwrap_legacy()._host_ptr,
                src_buf.unwrap_legacy()._handle,
                dep_args.ids,
                dep_args.count,
            )
        )
        return self._last_node().value()

    @inline(.never)
    def add_copy[
        dtype: DType
    ](
        self,
        dst_buf: DeviceBuffer[dtype, ...],
        src_buf: DeviceBuffer[dtype, ...],
        *,
        var dependencies: List[Self.Node] = [],
    ) raises -> Self.Node:
        """Adds a device-to-device memcpy node to the graph.

        Both buffers must belong to the same context as this builder;
        cross-context copies are not supported in graphs. The number of bytes
        copied is determined by the size of the source buffer.

        Parameters:
            dtype: Type of the data being copied.

        Args:
            dst_buf: Device buffer to copy to.
            src_buf: Device buffer to copy from. Must be the same size as
                `dst_buf`.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.

        Returns:
            A handle to the newly added memcpy node.

        Raises:
            If adding the node fails.
        """
        dependencies = self._merge_implicit(dependencies^)
        var dep_args = _pack_dep_args(dependencies)
        # const char *AsyncRT_DeviceGraphBuilder_addCopyDeviceToDevice(
        #     DeviceGraphBuilder *builder, DeviceBuffer *dst, DeviceBuffer *src,
        #     const int32_t *depIds, int64_t numDeps)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_addCopyDeviceToDevice",
                _CString[],
            ](
                self._handle,
                dst_buf.unwrap_legacy()._handle,
                src_buf.unwrap_legacy()._handle,
                dep_args.ids,
                dep_args.count,
            )
        )
        return self._last_node().value()

    @inline(.never)
    def add_memset[
        dtype: DType
    ](
        self,
        dst: DeviceBuffer[dtype, ...],
        val: Scalar[dtype],
        *,
        var dependencies: List[Self.Node] = [],
    ) raises -> Self.Node:
        """Adds a memset node to the graph that sets all elements of `dst` to
        `val`.

        Parameters:
            dtype: Type of the data stored in the buffer.

        Args:
            dst: Destination buffer.
            val: Value to set all elements of `dst` to.
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.

        Returns:
            A handle to the newly added memset node.

        Raises:
            If adding the node fails. The underlying graph APIs cannot express
            an 8-byte memset whose high and low 32-bit halves differ as a
            single node, so such patterns will return an error.
        """
        comptime bitwidth = 8 * size_of[dtype]()
        comptime assert (
            bitwidth == 8 or bitwidth == 16 or bitwidth == 32 or bitwidth == 64
        ), "bitwidth of memset dtype must be one of [8,16,32,64]"
        var value: UInt64

        comptime match bitwidth:
            case 8:
                comptime if dtype == .bool:
                    value = UInt64(val.cast[.uint8]())
                else:
                    value = UInt64(Int(bitcast[.uint8, 1](val)))
            case 16:
                value = UInt64(Int(bitcast[.uint16, 1](val)))
            case 32:
                value = UInt64(bitcast[.uint32, 1](val))
            case _:
                value = bitcast[.uint64, 1](val)

        dependencies = self._merge_implicit(dependencies^)
        var dep_args = _pack_dep_args(dependencies)
        # const char *AsyncRT_DeviceGraphBuilder_addSetMemory(
        #     DeviceGraphBuilder *builder, DeviceBuffer *dst, uint64_t val,
        #     size_t valSize, const int32_t *depIds, int64_t numDeps)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_addSetMemory",
                _CString[],
                _DeviceGraphBuilderPtr[mut=True],
                _DeviceBufferPtr[mut=True],
                UInt64,
                c_size_t,
                Pointer[Int32, ImmAnyOrigin],
                Int64,
            ](
                self._handle,
                dst.unwrap_legacy()._handle,
                value,
                c_size_t(size_of[dtype]()),
                dep_args.ids.as_unsafe_any_origin(),
                dep_args.count,
            )
        )
        return self._last_node().value()

    @inline(.never)
    def add_empty(
        self,
        *,
        var dependencies: List[Self.Node] = [],
    ) raises -> Self.Node:
        """Adds an empty (no-op) node to the graph.

        Empty nodes perform no work at execution time. They are used purely
        for transitive ordering: a single empty node fanned in from `m`
        predecessors and out to `n` successors expresses an `m`-to-`n`
        barrier using `m + n` edges instead of `m * n`, and serves as a
        stable handle for "the completion of this phase" when the producer
        set is not visible to the consumer.

        Args:
            dependencies: Explicit list of predecessor node handles, unioned
                with the implicit predecessor of the enclosing `region` scope
                if there is one. Outside such a scope an empty list makes the
                new node a graph root with no predecessors.

        Returns:
            A handle to the newly added empty node.

        Raises:
            If adding the node fails.
        """
        dependencies = self._merge_implicit(dependencies^)
        var dep_args = _pack_dep_args(dependencies)
        # const char *AsyncRT_DeviceGraphBuilder_addEmpty(
        #     DeviceGraphBuilder *builder, const int32_t *depIds,
        #     int64_t numDeps)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_addEmpty",
                _CString[],
                _DeviceGraphBuilderPtr[mut=True],
                Pointer[Int32, ImmAnyOrigin],
                Int64,
            ](self._handle, dep_args.ids.as_unsafe_any_origin(), dep_args.count)
        )
        return self._last_node().value()

    @inline(.never)
    def region(
        mut self,
        work: Some[def[o: ImmOrigin](mut LegacyDeviceGraphBuilder[o]) raises],
        *,
        var dependencies: List[Self.Node] = [],
    ) raises -> Self.Node:
        """Runs `work` with its nodes chained in the order they were added,
        and returns the last of them.

        Each node `work` adds depends on the node `work` added before it, so
        the region's nodes execute in the order the closure recorded them.
        That makes the last node the region's sole sink, and the returned
        handle is suitable as a one-element `dependencies=` entry on a
        downstream `add_*` call: depending on it means depending on
        everything the region recorded.

        The predecessors named in `dependencies` gate the *first* node `work`
        adds, so the whole region runs after them without the closure having
        to thread the handles through to every `add_*` call. With the default
        (empty) `dependencies`, the region's nodes are unconstrained relative
        to earlier work.

        Chaining is what lets two regions in a linear dependency relationship
        be fused into one: concatenating their bodies preserves the ordering
        the dependency edge expressed. It also means a region cannot express
        two mutually independent nodes — record those in separate regions.

        Args:
            work: Closure whose effects on this builder are captured. The
                builder is passed as `work`'s sole argument; the closure
                must not capture the same builder, since doing so would
                alias with this method's receiver. The closure may add
                any number of nodes (zero or more) via any of the
                `add_*` methods.
            dependencies: Predecessor node handles the first node added by
                `work` should depend on, and therefore — through the chain —
                every node it adds. Defaults to empty (no added predecessors).

        Returns:
            A handle that successors can depend on to run after everything
            `work` added: the last node it added, or — when it added none — a
            fresh empty node depending on `dependencies`, so the region still
            chains correctly.

        Raises:
            Anything `work` itself raises, or anything raised while
            adding the fallback empty node.

        Example:

        ```mojo
        from max.gpu.host import DeviceContext, DeviceGraph, DeviceGraphBuilder

        with DeviceContext() as ctx:
            var buf_a = ctx.enqueue_create_buffer[.uint8](100)
            var buf_b = ctx.enqueue_create_buffer[.uint8](100)
            var host_src = ctx.enqueue_create_host_buffer[.uint8](100)

            def build(mut builder: DeviceGraphBuilder) raises {imm}:
                # The copy is chained after the memset, so it wins.
                def stage(mut b: DeviceGraphBuilder) raises {imm} -> None:
                    _ = b.add_memset(buf_a, UInt8(1))
                    _ = b.add_copy(buf_a, host_src)

                var staged = builder.region(stage)
                _ = builder.add_copy(buf_b, buf_a, dependencies=[staged])

            var graph = DeviceGraph.create(ctx, build)
            graph.replay()
        ```
        """
        # Resolve the incoming set in the *enclosing* scope, so a nested
        # region's first node still chains after whatever the enclosing region
        # added before it.
        var incoming = self._merge_implicit(dependencies^)

        var saved_deps = self._implicit_deps^
        var saved_floor = self._region_floor
        self._implicit_deps = incoming^
        var floor = self._last_node_id().or_else(-1)
        self._region_floor = Optional(floor)

        var result: Self.Node
        try:
            work(self)

            # Chaining makes the last node the region's sole sink, so it needs
            # no join node. A region that added nothing falls back to an empty
            # node carrying the incoming predecessors, so a downstream consumer
            # still waits for them.
            match self._last_node_id():
                case .some(last) if last > floor:
                    result = Self.Node(last)
                case _:
                    result = self.add_empty()
        finally:
            self._implicit_deps = saved_deps^
            self._region_floor = saved_floor

        return result

    @inline(.never)
    def add_output(self, var output: AnyAsyncValueRef):
        """Adds a value as an output for the resulting device graph.

        The graph keeps the output's address but not its memory: the block
        returns to the graph memory pool for other graphs to reuse, so a
        replay's outputs are valid only until the next replay of any graph
        that shares the pool. Ownership of the async value is transferred to
        the builder.

        Args:
            output: The async value to register as a graph output.
        """
        # void AsyncRT_DeviceGraphBuilder_addOutput(
        #     DeviceGraphBuilder *builder, AsyncValue *output)
        external_call[
            "AsyncRT_DeviceGraphBuilder_addOutput",
            NoneType,
        ](self._handle, output^.take_handle())

    @inline(.never)
    def num_outputs(self) -> Int:
        """Returns the number of outputs registered on the device graph.

        Returns:
            The number of outputs added via `add_output`.
        """
        # int64_t AsyncRT_DeviceGraphBuilder_numOutputs(
        #     DeviceGraphBuilder *builder)
        return Int(
            external_call[
                "AsyncRT_DeviceGraphBuilder_numOutputs",
                Int64,
                _DeviceGraphBuilderPtr[mut=True],
            ](self._handle)
        )

    @inline(.never)
    def add_input[T: LegacyDeviceGraphInput](mut self, input: T) raises -> T:
        """Gives an input a stable location the graph can record against.

        A recorded graph bakes in the addresses it was built with, so it cannot
        read a caller's buffer directly if it is to be replayed later. This
        allocates a graph-owned twin of `input` and registers it, so replay can
        be fed by copying the live input into that fixed location. Record the
        body against the returned value, not against `input`.

        Inputs must be added in graph-signature order.

        Parameters:
            T: The device graph input type.

        Args:
            input: The input to allocate a stable location for. Only its shape
                is read; its storage is not retained.

        Returns:
            A graph-owned value of the same type, backed by the graph's memory
            pool.

        Raises:
            If allocating the stable buffer fails.
        """
        return input.allocate_stable(self)

    @inline(.never)
    def num_inputs(self) -> Int:
        """Returns the number of stable inputs registered on the device graph.

        Returns:
            The number of inputs added via `add_input`, including in-place
            markers registered via `register_in_place_input`.
        """
        # int64_t AsyncRT_DeviceGraphBuilder_numInputs(
        #     DeviceGraphBuilder *builder)
        return Int(
            external_call[
                "AsyncRT_DeviceGraphBuilder_numInputs",
                Int64,
                _DeviceGraphBuilderPtr[mut=True],
            ](self._handle)
        )

    @inline(.never)
    def register_in_place_input(mut self):
        """Registers an in-place input marker at the current input position.

        Used by `DeviceGraphInput.allocate_stable` implementations for mutable
        inputs the graph writes in place (a KV cache, for example): the graph
        records the caller's live address directly and replay must not copy
        into that position, so no stable twin is allocated. Such an input must
        contribute its address to the graph cache key, so a moved buffer
        forces a rebuild instead of replaying stale addresses.

        Like `add_input`, markers must be registered in graph-signature order.
        """
        # void AsyncRT_DeviceGraphBuilder_addInPlaceInput(
        #     DeviceGraphBuilder *builder)
        external_call[
            "AsyncRT_DeviceGraphBuilder_addInPlaceInput",
            NoneType,
        ](self._handle)

    @doc_hidden
    @inline(.never)
    def instantiate(var self) raises -> LegacyDeviceGraph:
        """Instantiates the constructed graph into an executable device graph.

        Finalizes the graph construction and produces a `DeviceGraph` that
        can be replayed multiple times. Called by
        `DeviceGraph.create` once the builder callback returns;
        not part of the user-facing API (the callback receives the builder by
        reference and so cannot consume it to call this directly).

        Returns:
            The instantiated device graph.

        Raises:
            If instantiation fails.
        """
        var result: _DeviceGraphPtr[mut=True] = {}
        # const char *AsyncRT_DeviceGraphBuilder_instantiate(
        #     DeviceGraph **result, DeviceGraphBuilder *builder)
        _checked(
            external_call[
                "AsyncRT_DeviceGraphBuilder_instantiate",
                _CString[],
                Pointer[_DeviceGraphPtr[mut=True], origin_of(result)],
                _DeviceGraphBuilderPtr[mut=True],
            ](
                Pointer(to=result),
                self._handle,
            )
        )
        return LegacyDeviceGraph(result)

    @inline(.never)
    def create_buffer[
        dtype: DType
    ](
        mut self,
        size: Int,
        is_host: Bool,
        out result: DeviceBuffer[dtype],
    ) raises:
        """Allocates a buffer for use in the current device graph.

        Device graph allocations have lifetimes tied to the device graph that
        creates this. All allocations created for a device graph should go
        through this method rather than `DeviceContext.enqueue_create_buffer`.

        The builder pins an owning reference to the allocation (see
        `_pinned_allocations`) so it survives until `instantiate()` even after
        the returned handle is freed mid-build; recorded nodes bake in its
        address, so the block must not return to the pool before the graph is
        built.

        Parameters:
            dtype: The element type of the resulting buffer.

        Args:
            size: The number of elements to allocate for the buffer.
            is_host: Allocate host-addressable memory instead of device memory.

        Returns:
            The newly allocated DeviceBuffer.

        Raises:
            If memory allocation fails.
        """

        comptime elem_size = size_of[dtype]()

        var cpp_handle: _DeviceBufferPtr[mut=True] = {}
        var device_ptr: Optional[LegacyDeviceBuffer[dtype]._DevicePtr] = {}

        # const char * AsyncRT_DeviceGraph_createBuffer(DeviceBuffer **result, void **devicePtr, DeviceGraphBuilder *builder, size_t len, size_t elemSize, bool isHost)
        _checked(
            external_call[
                "AsyncRT_DeviceGraph_createBuffer",
                _CString[],
            ](
                Pointer(to=cpp_handle),
                Pointer(to=device_ptr),
                self._handle,
                c_size_t(size),
                c_size_t(elem_size),
                is_host,
            ),
            location=call_location(),
        )

        var legacy: LegacyDeviceBuffer[dtype] = {cpp_handle, device_ptr.value()}

        # Retain a second owning reference to the block for the build's lifetime,
        # dropped in `instantiate()`.
        self._pinned_allocations.append(
            AnyAsyncValueRef(
                storage_buf=DeviceBuffer[dtype](
                    _impl=rebind_var[DeviceBuffer[dtype]._Impl](legacy.copy())
                )
            )
        )
        result = DeviceBuffer[dtype](
            _impl=rebind_var[DeviceBuffer[dtype]._Impl](legacy^)
        )

    @inline(.never)
    def create_input_buffer[
        dtype: DType
    ](
        mut self,
        size: Int,
        is_host: Bool,
        out result: DeviceBuffer[dtype],
    ) raises:
        """Allocates a buffer and registers it as a stable graph input.

        Allocation and registration are one step so a `DeviceGraphInput` cannot
        allocate a stable location without the graph learning about it, which
        would leave replay with nothing to copy into.

        Parameters:
            dtype: The element type of the resulting buffer.

        Args:
            size: The number of elements to allocate for the buffer.
            is_host: Allocate host-addressable memory instead of device memory.

        Returns:
            The newly allocated buffer, already registered with the graph.

        Raises:
            If memory allocation fails.
        """
        result = self.create_buffer[dtype](size, is_host=is_host)

        # void AsyncRT_DeviceGraphBuilder_addInput(
        #     DeviceGraphBuilder *builder, DeviceBuffer *input)
        #
        # The handle is borrowed rather than surrendered: the graph retains its
        # own reference so the pool cannot reissue this address, and the caller
        # keeps using the buffer as the input it records against.
        external_call[
            "AsyncRT_DeviceGraphBuilder_addInput",
            NoneType,
        ](self._handle, result.unwrap_legacy()._handle)

    def get_stable(mut self, index: Int) raises -> LegacyStableAddr:
        """Returns stable address slot `index` of this graph's collective.

        Args:
            index: Position of the slot in the collective's slot table.

        Returns:
            The slot, for the graph body to build views over.

        Raises:
            If `index` is out of range of the installed slot table.
        """
        self._check_stable_index(index)
        return self._stable[index]

    def place_stable(
        mut self,
        index: Int,
        source: Pointer[mut=True, NoneType, _],
    ) raises -> LegacyStableAddr:
        """Records that this graph publishes `source` into stable address slot
        `index`.

        The publish is not a node of the graph. It is a device write the
        instantiated graph issues when the collective is replayed through
        `DeviceGraph.replay_collective()`, which orders every publish ahead of
        every graph's launch; a graph on another device may read the slot as
        soon as it launches. Inside a device graph `source` is graph-stable
        (an `add_input` twin or a pool allocation), so the published value is
        fixed once recorded.

        Args:
            index: Position of the slot in the collective's slot table.
            source: The device data pointer to publish.

        Returns:
            The slot.

        Raises:
            If `index` is out of range of the installed slot table.
        """
        self._check_stable_index(index)
        var slot = self._stable[index]
        # void AsyncRT_DeviceGraphBuilder_addStableAssignment(
        #     DeviceGraphBuilder *builder, void **stableAddress, void *ptr)
        external_call[
            "AsyncRT_DeviceGraphBuilder_addStableAssignment", NoneType
        ](self._handle, slot.ptr, source)
        return slot

    def _check_stable_index(self, index: Int) raises:
        if index < 0 or index >= len(self._stable):
            raise Error(
                String(
                    t"stable slot index {index} is out of range; the graph"
                    t" has {len(self._stable)} slot(s)"
                )
            )


@doc_hidden
struct _DeviceGraphBuilderEnqueuer[
    arena_origin: ImmOrigin,
    builder_origin: ImmOrigin,
](_FunctionEnqueuer):
    """Transient `_FunctionEnqueuer` pairing a `DeviceGraphBuilder` borrow
    with the dependency list for a single node addition.

    Constructed locally inside `DeviceGraphBuilder.add_function` and passed
    to `LegacyDeviceFunction._legacy_call_with_pack_checked` or
    `LegacyDeviceExternalFunction._legacy_external_call_with_pack` so the explicit
    dependency list can flow through the trait machinery into the C ABI
    without becoming part of the trait surface or requiring mutable state
    on `DeviceGraphBuilder` itself.

    Parameters:
        arena_origin: Origin of the enclosing `DeviceGraph.create` scope,
            shared by the borrowed builder and the dependency handles.
        builder_origin: The origin of the borrow on the parent
            `DeviceGraphBuilder`. The borrow checker enforces that this
            enqueuer cannot outlive the originating builder.
    """

    comptime Node = LegacyDeviceGraphNode[Self.arena_origin]
    """Node handle type for this enqueuer's scope origin."""

    var _builder: Pointer[
        LegacyDeviceGraphBuilder[Self.arena_origin], Self.builder_origin
    ]
    """Borrowed reference to the parent graph builder. The Mojo borrow
    checker uses `builder_origin` to ensure this enqueuer cannot outlive
    the borrow."""

    var _dependencies: List[Self.Node]
    """Explicit dependency list for the node being added. An empty list
    creates a graph root; a non-empty list specifies exact predecessor
    edges."""

    @inline(.always)
    def __init__(
        out self,
        ref[Self.builder_origin] builder: LegacyDeviceGraphBuilder[
            Self.arena_origin
        ],
        var dependencies: List[Self.Node],
    ):
        """Initializes the transient enqueuer with a borrowed builder and
        the dependency list to apply to the next node addition.

        Args:
            builder: The parent `DeviceGraphBuilder` whose handle is used
                for the C ABI call. Borrowed for the lifetime of this
                enqueuer.
            dependencies: Explicit dependency list for the node about to
                be added. See the field docstring on `_dependencies` for
                the meaning of each value.
        """
        self._builder = Pointer(to=builder)
        self._dependencies = dependencies^

    @inline(.always)
    def _legacy_enqueue[
        args_origin: ImmOrigin, attr_origin: ImmOrigin, //
    ](
        self,
        func_handle: _DeviceFunctionPtr[mut=True],
        config: M_driver_queue_execute_config_gpu[attr_origin],
        args: Pointer[mut=True, OpaquePointer[args_origin], _],
        arg_count: UInt32,
        arg_sizes: Optional[MutPointer[UInt64, _]],
    ) -> _CString[]:
        """Adds a kernel-dispatch node to the borrowed graph builder.

        Forwards to `AsyncRT_DeviceGraphBuilder_addFunctionDirect`,
        attaching the dependency list captured at construction time so it
        is applied to the node being added. See
        `_FunctionEnqueuer` for the full contract.

        Args:
            func_handle: Handle to the compiled `DeviceFunction` to launch.
            config: The grid and block dimensions, the dynamic shared memory
                size in bytes, and the launch attributes.
            args: Pointer to the array of argument value pointers.
            arg_count: Number of entries in `args`.
            arg_sizes: Optional pointer to the per-argument sizes in bytes.

        Returns:
            A C-string carrying an error message on failure, or an empty
            string on success.
        """
        var dep_args = _pack_dep_args(self._dependencies)
        return external_call[
            "AsyncRT_DeviceGraphBuilder_addFunctionDirect", _CString[]
        ](
            self._builder[]._handle,
            func_handle,
            config.grid.x,
            config.grid.y,
            config.grid.z,
            config.block.x,
            config.block.y,
            config.block.z,
            config.shared_mem_bytes,
            config.attributes,
            config.num_attributes,
            # TODO(MSTDL-1904): Do backends really need these to be mutable? I
            #   hope none are mutating kernel arguments. For each backend, none
            #   specifically say they mutate these, and the API docs frequently
            #   imply they simply copy these values, but the C function
            #   signatures also don't specifically *promise* they're `const`.
            args.unsafe_mut_cast[True](),
            arg_count,
            arg_sizes,
            dep_args.ids,
            dep_args.count,
        )
