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

"""Implementations of various realization strategies.

**"Eager" execution**: tensors are realized as soon as the realization context
exits. This is the default behavior.

This has a huge concrete advantage over eagerly executing one operation
at a time: by controlling the boundary of where the eager context starts
and ends, we can give advanced users a tool to *enable fine-grained
bounds for automatic fusion*.

In practice the easiest way to do this is to mark a function as
`F.functional`. This function is then assumed to be "atomic" for the
purposes of eager execution. All ops within the function execute as
part of the same graph, meaning the compiler is free to fuse operations
and generate fused kernels within this region.

**"Lazy" execution**: tensors are realized only when code later tries to use
them.

This enables a class of interface design common in the ML world, in
which layers are constructed with randomized weights which are never
used. Lazy execution neatly allows constructing entire models,
only performing the weight initialization and allocating memory for
them if and when those weights are actually used.

**Graph compilation**: tensors must never be realized.

This allows tensor operations to be composed with direct usage of
the Graph API, for instance `Module.compile`, or using `F.*` operations
in another Graph API usage.
"""

from __future__ import annotations

import contextlib
import functools
import weakref
from collections.abc import Callable, Generator
from types import TracebackType
from typing import TYPE_CHECKING, Any, TypeVar, cast

from max import _core, driver
from max._core.dialects import builtin
from max._mlir_context import in_default_mlir_context
from max.driver._hazard import (
    render_producer_error,
    stamp_device_write,
)
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    Value,
    ops,
)
from max.tensor import _passes
from max.tensor._executor import (
    CompilingExecutor,
    Executor,
    InterpreterExecutor,
    UnsupportedGraphError,
    default_executor,
)
from max.tensor.support import (
    SetterContext,
    driver_tensor_type,
)
from max.tensor.tensor import (
    GraphValue,
    RealizationContext,
    RealizationState,
    Tensor,
    current_realization_context,
    realization_context,
)

if TYPE_CHECKING:
    from max.tensor.sharding import DeviceMapping, DeviceMesh

Ex = TypeVar("Ex", bound=BaseException)

_SEED: Tensor | None = None


def seed() -> Tensor:
    """Gets the global random seed tensor used in eager execution mode."""
    global _SEED
    if _SEED is None:
        seed_type = ops.random.SeedType(DeviceRef.CPU())
        shape = [int(d) for d in seed_type.shape]
        seed_data = driver.Buffer(
            seed_type.dtype, shape, seed_type.device.to_device()
        )
        _SEED = Tensor(storage=seed_data)
    return _SEED


def set_seed(value: int) -> None:
    """Sets the global random seed value.

    Updates the global random seed to the specified value. This affects all
    subsequent random number generation in eager execution mode.

    Args:
        value: The integer seed value to set.
    """
    seed().driver_tensor[0] = value


# ─── Shared signal-buffer cache (allocated once per device set) ──────────


def _signal_bytes() -> int:
    """Returns the size in bytes of one signal buffer."""
    # Imported here because ``max.nn.legacy`` depends on this package.
    from max.nn.legacy.comm.allreduce import (  # type: ignore[import-not-found]
        Signals,
    )

    return Signals.NUM_BYTES


def _allocate_signals(devices: tuple[DeviceRef, ...]) -> list[driver.Buffer]:
    """Allocates and initializes one signal buffer per device."""
    from max.nn.legacy.comm.allreduce import Signals

    return Signals.allocate([driver.Accelerator(id=d.id) for d in devices])


def _signal_buffer_types(devices: tuple[DeviceRef, ...]) -> list[BufferType]:
    """Returns the graph input types of the signal buffers of ``devices``.

    This allocates nothing. A graph declares the signal buffers as inputs
    when it is built, which may happen on a machine without the devices.
    """
    return [
        BufferType(dtype=DType.uint8, shape=(_signal_bytes(),), device=device)
        for device in devices
    ]


# One entry per set of devices. Most programs use one set; tests may use a
# few. An evicted entry is allocated again on the next call.
@functools.lru_cache(maxsize=4)
def _cached_signal_buffers(
    devices: tuple[DeviceRef, ...],
) -> tuple[list[driver.Buffer], list[BufferType]]:
    """Returns the signal buffers and their types for the given devices.

    Signal buffers are large, so they are allocated once per set of devices
    and shared by every graph that runs on those devices.
    """
    return _allocate_signals(devices), _signal_buffer_types(devices)


def _make_unrealized(
    ctx: RealizationContext,
    values: tuple[GraphValue, ...],
    mapping: DeviceMapping | None,
) -> Tensor:
    """Wraps graph values into a Tensor, dispatching to sharded constructor if needed."""
    state = RealizationState(values, ctx)
    if mapping is not None and mapping.mesh.num_devices > 1:
        return Tensor._from_unrealized_shards(state, mapping)
    return Tensor(state=state)


class EagerRealizationContext(RealizationContext):
    """Computation graph for managing tensor operations.

    This class manages the directed acyclic graph (DAG) of tensor operations
    for lazy evaluation and optimization. It tracks both realized tensors
    (with concrete data in memory) and unrealized tensors (pending computations)
    to enable efficient batch compilation and execution.
    """

    graph: Graph
    #: Keeps a strong reference to tensor data that we need to compute graph values
    sources: dict[_core.Value[Any], Tensor]
    #: Reverse map of sources (TensorValue for read-only, BufferValue for mutable)
    source_values: dict[int, Value[Any]]
    #: Unrealized values
    unrealized: list[weakref.ref[Tensor]]
    #: Signal buffer graph values for multi-device collectives (lazily created).
    signal_buffers: list[BufferValue] | None

    def __init__(
        self,
        executor: Executor | None = None,
        *,
        use_interpreter: bool | None = None,
    ):
        """Initializes the context.

        Args:
            executor: Object used to run the finalized graph.  ``None`` uses
                the current process-wide default. Set
                ``MAX_EAGER_EXECUTOR`` before importing MAX to choose the
                initial default.
            use_interpreter: Deprecated.  Selects an executor for backward
                compatibility when ``executor`` is not given: ``True`` forces
                the interpreter for any graph the interpreter accepts (runtime
                errors propagate), ``False`` forces compilation, and ``None``
                uses the default executor.
        """
        if executor is not None:
            self._executor: Executor = executor
        elif use_interpreter is None:
            self._executor = default_executor()
        elif use_interpreter:
            self._executor = InterpreterExecutor(max_ops=None)
        else:
            self._executor = CompilingExecutor()
        self.sources = {}
        self.source_values = {}
        self.unrealized = []
        self.signal_buffers = None
        self._failure: str | None = None

        # Inherits process-global default custom extensions (see
        # max.graph.default_custom_extensions), so a backend's kernel overlays
        # are reachable by ops staged for eager realization.
        self.graph = Graph("main", input_types=[])

        with realization_context(self), self.graph:
            ops.random.set_seed(seed())

    def finalize_graph(self) -> tuple[list[Tensor], Graph]:
        """Finalizes the computation graph for execution.

        Prepares the graph for execution by setting outputs, lowering RMO
        ops, and removing dead code and unused arguments.

        Returns:
            tuple[list[Tensor], Graph]: A tuple containing the list of output
                tensors (including the seed) and the finalized graph.
        """
        with realization_context(self), self.graph:
            # peek rather than next! If compilation or execute fails
            # the seed should remain the same.
            # Built directly rather than with ``Tensor.from_graph_value``,
            # which would register the seed in ``unrealized``: a retry would
            # then stage the failed attempt's seed as an extra output.
            outputs = [
                _make_unrealized(self, (ops.random._peek_seed(),), None),
                *(
                    tensor
                    for ref in self.unrealized
                    if (tensor := ref()) is not None
                ),
            ]
            flat_values = [
                s._graph_value for t in outputs for s in t.local_shards
            ]
            self.graph.output(*flat_values)
        _core.lower(self.graph._module, [builtin.passes.RemoveDeadValuesPass()])
        # The graph symbol is public, so RemoveDeadValues won't remove
        # unused arguments. Do that explicitly.
        # An argument removed here takes its cached graph value with it, so
        # extending the graph later cannot build on a freed value.
        stale = [value for value in self.sources if not value.num_uses]
        _passes.remove_unused_arguments(self.graph)
        pruned = [
            source
            for value in stale
            if (source := self.sources.pop(value, None)) is not None
        ]
        for source in pruned:
            self.source_values.pop(id(source.storage), None)
        # A tensor a surviving entry still maps keeps its pending state: the
        # read-only argument pruned here can sit beside the mutable input a
        # pending store targets, and the store has yet to run.
        live = {id(source) for source in self.sources.values()}
        for source in pruned:
            # A mutable source whose only uses were removed is realized again:
            # the argument that stood in for it is gone.
            if (
                id(source) not in live
                and source._state is not None
                and source._state.ctx is self
            ):
                source._state = None
        if self.signal_buffers is not None and any(
            buffer._mlir_value in stale for buffer in self.signal_buffers
        ):
            # Signal buffers are inputs too, so a collective re-adds them if
            # one is gone. Only one of their own values being pruned justifies
            # the reset: for any other argument it would add a second set of
            # mutable inputs for the same driver buffers.
            self.signal_buffers = None
        return outputs, self.graph

    # Lazy realize fires after the surrounding `with` exits — re-enter on bg threads.
    @in_default_mlir_context
    async def realize_all(self) -> list[Tensor]:
        """Compiles and executes the computation graph, realizing all tensors.

        Finalizes the computation graph, hands it to the executor the
        context was constructed with, and applies the results to produce
        concrete values for all pending (unrealized) tensors.

        Returns:
            list[Tensor]: The tensors this call realized, excluding the
                internal seed tensor. A retry after a failure realizes, and
                returns, only what the failed attempt left pending.

        Raises:
            TypeError: If called while still inside this realization context.
            RuntimeError: If an earlier attempt failed after the executor
                began running a graph with mutable inputs, which a retry
                would run a second time. The tensors it was going to mutate
                cannot be recovered.
        """
        if current_realization_context(None) is self:
            raise TypeError(
                "Can't realize tensor before realization context is completed."
            )
        if self._failure is not None:
            raise RuntimeError(
                "Can't retry a realization that failed after execution began:"
                " it may already have applied its in-place buffer mutations."
                " The tensors it was going to mutate can't be recovered, so"
                " recreate them rather than reading them, and build a new"
                " context for further work.\n" + self._failure
            )

        applied: list[driver.Buffer] = []
        input_buffers: list[driver.Buffer] = []
        mutated_inputs: list[driver.Buffer] = []
        # Set before the executor is handed the graph, and cleared only when
        # it refuses the graph before running anything.
        executed = False
        # Set once the executor returns; its writes are then in flight.
        completed = False
        try:
            outputs, graph = self.finalize_graph()

            # All graph inputs (tensor data + signal buffers) go through
            # self.sources — signal buffers are registered there by
            # ensure_signal_buffers().
            # graph.inputs excludes what remove_unused_arguments dropped.
            for inp in graph.inputs:
                buffer = self.sources[inp._mlir_value].driver_tensor
                input_buffers.append(buffer)
                if isinstance(inp, BufferValue):
                    mutated_inputs.append(buffer)

            executed = True
            try:
                results = self._executor.execute(graph, input_buffers)
            except UnsupportedGraphError:
                # Nothing was enqueued, so nothing needs poisoning.
                executed = False
                raise
            except BaseException as executor_error:
                # Enqueued work can still land in a mutated source.
                stamp_device_write(
                    mutated_inputs,
                    error=render_producer_error(executor_error),
                )
                raise
            completed = True

            # Nothing is applied until every result checks out, so a failure
            # never leaves the graph's outputs half realized.
            storages: list[driver.Buffer] = []
            for result in results:
                if not isinstance(result, driver.Buffer):
                    raise TypeError(
                        "Expected all results to be driver.Buffer, got: "
                        + str([type(r).__name__ for r in results])
                    )
                storages.append(result)

            # Update tensors to realized.
            # Each tensor consumes num_shards consecutive results (1 for
            # unsharded, N for sharded).
            result_idx = 0
            for tensor in outputs:
                n = tensor.num_shards
                tensor._storages = tuple(storages[result_idx : result_idx + n])
                tensor._state = None
                result_idx += n
                applied.extend(tensor._storages)
            # Everything pending is real now, so a later realization must not
            # stage their graph values again.
            self.unrealized = []

            # Update mutated buffer inputs to realized
            for source in self.sources.values():
                # This was set by calling `__buffervalue__` on the source.
                # Mark the tensor as realized again.
                if source._state and source._state.ctx is self:
                    source._state = None

            # Must precede the seed read below, which is a host read of one of
            # these buffers.
            stamp_device_write([*mutated_inputs, *applied], input_buffers)

            new_seed, *outputs = outputs
            set_seed(new_seed.item())

            return outputs
        except BaseException as error:
            if executed and mutated_inputs:
                # The graph's in-place stores may already have run, so a retry
                # would apply them to the same buffers a second time.
                self._failure = render_producer_error(error)
            else:
                # Unfinished realization must not leave a terminator behind:
                # the next op, and any retry, would be inserted after
                # `mo.output`.
                self.graph._erase_output_if_present()
            if completed:
                # The submission's writes to mutated inputs and to applied
                # outputs are in flight, so a host read of them must wait on
                # it. Best effort, so a driver error cannot replace the
                # failure being raised.
                try:
                    stamp_device_write(
                        [*mutated_inputs, *applied], input_buffers
                    )
                except Exception:
                    pass
            raise

    def add_source(self, tensor: Tensor) -> RealizationState:
        """Adds a realized tensor as an input source to the computation graph.

        Registers a realized tensor as a graph input, allowing it to be used
        in subsequent graph operations. The tensor's data will be passed to
        the compiled graph during execution. This operation is idempotent;
        adding the same tensor multiple times returns the same state.

        Args:
            tensor: A realized tensor to add as a graph input source.

        Returns:
            RealizationState: The state associating the tensor with its graph
                value and this context.

        Raises:
            TypeError: If the tensor is not realized (has no concrete data).
        """
        if not tensor.real:
            raise TypeError("Only realized tensors may be graph sources.")

        return self._add_source(tensor, mutable=False)

    def add_mutable_source(self, tensor: Tensor) -> RealizationState:
        """Adds a realized tensor as a mutable graph input.

        Like :meth:`add_source` but creates a ``BufferType`` (mutable) input
        so the tensor can be mutated in-place by ``buffer_store``.
        """
        return self._add_source(tensor, mutable=True)

    def _add_source(self, tensor: Tensor, *, mutable: bool) -> RealizationState:
        if not tensor.real:
            raise TypeError("Only realized tensors may be graph sources.")

        # Safe to use IDs because self.sources keeps references alive.
        # If already added, return the cached value — but upgrade to
        # mutable if requested and not already mutable.
        if (cached := self.source_values.get(id(tensor.storage))) is not None:
            if mutable and not isinstance(cached, BufferValue):
                # Need to upgrade: remove old read-only input, add mutable.
                pass  # Fall through to create a new mutable input.
            else:
                return RealizationState((cast(GraphValue, cached),), self)

        assert tensor.storage
        src_type = driver_tensor_type(tensor.storage)
        input_type = src_type.as_buffer() if mutable else src_type
        value = _passes.add_input(self.graph, input_type)
        if mutable:
            assert isinstance(value, BufferValue)
        self.sources[value._mlir_value] = tensor
        self.source_values[id(tensor.storage)] = value
        return RealizationState((cast(GraphValue, value),), self)

    def create_unrealized(
        self,
        values: tuple[GraphValue, ...],
        *,
        mapping: DeviceMapping | None = None,
    ) -> Tensor:
        """Creates an unrealized tensor backed by graph value(s)."""
        tensor = _make_unrealized(self, values, mapping)
        self.unrealized.append(weakref.ref(tensor))
        return tensor

    def ensure_signal_buffers(
        self, mesh: DeviceMesh
    ) -> list[BufferValue] | None:
        """Lazily creates signal buffers for multi-device collectives on *mesh*.

        Called by collective ops when they detect a multi-GPU mesh.  On the
        first call, this adds ``BufferType`` graph inputs and caches the
        resulting ``BufferValue`` list so subsequent collectives in the
        same graph reuse the same buffers.

        The runtime ``driver.Buffer`` objects (1025 MB each) are allocated
        once per device set via :func:`_cached_signal_buffers` and shared
        across all eager contexts to avoid repeated allocation.

        Returns ``None`` for single-device or CPU-only meshes.
        """
        if self.signal_buffers is not None:
            return self.signal_buffers

        from max.driver import Accelerator as _Acc

        devices = tuple(
            dict.fromkeys(
                DeviceRef.from_device(dev)
                for dev in mesh.devices
                if isinstance(dev, _Acc)
            )
        )

        if len(devices) < 2:
            return None

        # Compile-only: a virtual device allocates nothing, so the graph
        # declares its signal inputs but has no storage to bind them to.
        virtual = driver.is_virtual_device_mode()
        if virtual:
            runtime_bufs: list[driver.Buffer] = []
            buf_types = _signal_buffer_types(devices)
        else:
            # Get or allocate shared runtime buffers (expensive — 1+256 MB each).
            runtime_bufs, buf_types = _cached_signal_buffers(devices)

        # Add signal buffer types as new graph inputs (per-graph, cheap).
        # Register them in self.sources so the execution loop picks them
        # up naturally alongside tensor data — no special-casing needed.
        buf_values: list[BufferValue] = []
        for i, bt in enumerate(buf_types):
            value = _passes.add_input(self.graph, bt)
            assert isinstance(value, BufferValue)
            buf_values.append(value)
            if not virtual:
                self.sources[value._mlir_value] = Tensor(
                    storage=runtime_bufs[i]
                )

        self.signal_buffers = buf_values
        return self.signal_buffers

    def __enter__(self):
        self.graph.__enter__()
        return self

    def __exit__(
        self,
        exception_type: type[Ex] | None,
        exception: Ex | None,
        traceback: TracebackType | None,
    ):
        self.graph.__exit__(exception_type, exception, traceback)
        if not exception:
            from max import functional as F

            F._run(self.realize_all())


class LazyRealizationContext(EagerRealizationContext):
    """A realization context that defers execution until explicitly requested.

    Unlike :class:`~max.tensor.realization_context.EagerRealizationContext`, this context does not automatically
    execute the computation graph when the context exits. Tensors remain
    unrealized until explicitly awaited via ``await tensor.realize``.

    This is useful for batching many operations together before execution,
    improving performance by reducing compilation overhead.

    Example::

        with F.lazy():
            a = Tensor.zeros([5, 5])
            b = a + 1
            c = b * 2
        # No execution yet - all tensors are unrealized
        assert not c.real

        await c.realize  # Now compile and execute
        assert c.real
    """

    #: Subgraph dedup table; armed per instance by ``lazy()``.
    subgraph_cache: dict[Any, Any] | None = None
    #: Output tree structure per keyed subgraph (see
    #: :attr:`GraphRealizationContext.subgraph_out_defs`).
    subgraph_out_defs: dict[str, Any] = {}

    def __exit__(
        self,
        exception_type: type[Ex] | None,
        exception: Ex | None,
        traceback: TracebackType | None,
    ):
        self.graph.__exit__(exception_type, exception, traceback)


class GraphRealizationContext(RealizationContext):
    """A realization context for ahead-of-time graph compilation.

    This context is used when building computation graphs that will be compiled
    and executed later (such as during :meth:`~max.nn.Module.compile`). Tensors in this
    context remain as symbolic graph values and cannot be realized.

    Unlike eager contexts, this context does not support executing operations
    immediately. Attempting to realize tensors will raise a TypeError.

    Example::

        graph = Graph("my_model", input_types=[TensorType(...)])
        with GraphRealizationContext(graph) as ctx:
            x = Tensor.from_graph_value(graph.inputs[0])
            y = x + 1  # Creates graph operation, not computation
            graph.output(y)
        # Graph can now be compiled and executed separately
    """

    graph: Graph
    """The graph being constructed in this context."""
    signal_buffers: list[BufferValue] | None
    #: Subgraph dedup table; armed by the root trace, ``None`` inlines.
    subgraph_cache: dict[Any, Any] | None
    #: Output tree structure per keyed subgraph, so a caller that reuses a
    #: cached subgraph (skipping its body trace) can still rebuild the call's
    #: results. Keyed by the same dedup key as :attr:`subgraph_cache`.
    subgraph_out_defs: dict[str, Any]
    #: What names here are relative to: the enclosing call's prefix, or ``""``.
    prefix: str

    def __init__(
        self,
        graph: Graph,
        signal_buffers: list[BufferValue] | None = None,
        prefix: str = "",
    ):
        """Initializes the graph realization context.

        Args:
            graph: The graph to construct operations in.
            signal_buffers: GPU signal buffer graph values for
                multi-device collective ops.
            prefix: What names recorded in this graph are relative to.
        """
        self.graph = graph
        self.signal_buffers = signal_buffers
        self.subgraph_cache = None
        self.subgraph_out_defs = {}
        self.prefix = prefix

    async def realize_all(self) -> list[Tensor]:
        """Raises TypeError - graph contexts cannot realize tensors.

        Raises:
            TypeError: Always raised, as graph contexts are for symbolic
                graph construction only.
        """
        raise TypeError("Can't realize from a graph context.")

    def add_source(self, tensor: Tensor) -> RealizationState:
        """Adds a tensor as a constant in the graph.

        In graph context, source tensors become constant values embedded
        in the graph rather than graph inputs.

        Args:
            tensor: The tensor to embed as a constant.

        Returns:
            RealizationState: The state with the constant graph value.
        """
        return RealizationState((ops.constant(tensor),), self)

    def add_mutable_source(self, tensor: Tensor) -> RealizationState:
        """In graph context, same as add_source (constants are immutable)."""
        return self.add_source(tensor)

    def create_unrealized(
        self,
        values: tuple[GraphValue, ...],
        *,
        mapping: DeviceMapping | None = None,
    ) -> Tensor:
        """Creates a tensor backed by graph value(s)."""
        return _make_unrealized(self, values, mapping)

    def __enter__(self):
        self.graph.__enter__()
        return self

    def __exit__(
        self,
        exception_type: type[Ex] | None,
        exception: Ex | None,
        traceback: TracebackType | None,
    ):
        self.graph.__exit__(exception_type, exception, traceback)


def in_graph_context() -> bool:
    """Returns ``True`` when executing inside a :class:`~max.graph.Graph` context."""
    try:
        _ = Graph.current
    except LookupError:
        return False
    return True


_DEFAULT_REALIZATION_CONTEXT: Callable[[], RealizationContext] = (
    EagerRealizationContext
)


def default_realization_context() -> RealizationContext:
    """Constructs a context for ops realized outside any explicit context."""
    return _DEFAULT_REALIZATION_CONTEXT()


def _set_default_realization_context_raw(
    fn: Callable[[], RealizationContext],
) -> None:
    global _DEFAULT_REALIZATION_CONTEXT
    _DEFAULT_REALIZATION_CONTEXT = fn


def set_default_realization_context(
    fn: Callable[[], RealizationContext],
) -> SetterContext[Callable[[], RealizationContext]]:
    """Sets the constructor used by :func:`default_realization_context`.

    The set takes effect immediately. The returned
    :class:`~max.tensor.support.SetterContext` may be used as a
    context manager to restore the previous constructor on exit, or
    discarded to keep the new one.

    Args:
        fn: A zero-argument callable returning a new realization context,
            invoked each time an op realizes outside any explicit context.

    Returns:
        An undo handle restoring the previously installed constructor.
    """
    previous = _DEFAULT_REALIZATION_CONTEXT
    _set_default_realization_context_raw(fn)
    return SetterContext(fn, previous, _set_default_realization_context_raw)


@contextlib.contextmanager
def ensure_context() -> Generator[None]:
    """Opens a realization context for the block when none is active.

    Inside an active context, the block uses that context. Otherwise, inside
    a :class:`~max.graph.Graph`, the block's ops add nodes to that graph, and
    outside one, MAX runs the block's ops when the block exits. Wrap calls
    to graph ops in it, as :func:`~max.functional.custom` does, so that the
    same function works on tensors and while building a graph.
    """
    if current_realization_context(None) is not None:
        yield
        return
    ctx: RealizationContext = (
        GraphRealizationContext(Graph.current)
        if in_graph_context()
        else default_realization_context()
    )
    with ctx, realization_context(ctx):
        yield


@contextlib.contextmanager
def lazy() -> Generator[None]:
    """Defers running the ops called in a block until you read a result.

    The ops you call inside the block build one graph, and the tensors they
    return stay unrealized after the block exits. MAX compiles and runs the
    graph the first time you read one of those tensors, for example with
    :meth:`~max.tensor.Tensor.to_numpy`. Printing an unrealized tensor shows
    its shape, dtype, and device without running the graph.

    .. code-block:: python

        from max import functional as F
        from max.driver import CPU

        with F.lazy():
            x = F.ones([2], device=CPU())
            y = F.mul(x, 3.0)
        # y.real is False: nothing has run yet.
        values = y.to_numpy()  # Runs the graph: values is [3.0, 3.0].

    .. invisible-code-block: python

        import numpy as np

        assert y.real
        np.testing.assert_allclose(values, [3.0, 3.0])
    """
    with LazyRealizationContext() as ctx, realization_context(ctx):
        # Arm subgraph dedup: a lazy block builds one graph, like compile.
        ctx.subgraph_cache = {}
        ctx.subgraph_out_defs = {}
        yield


def subgraph_context() -> (
    GraphRealizationContext | LazyRealizationContext | None
):
    """The context a subgraph would be defined on here, or what inlines instead.

    Returns:
        The root trace context when one is capturing and armed for
        deduplication, and :obj:`None` when a body belongs inline.
    """
    ctx = current_realization_context(None)
    if (
        isinstance(ctx, (GraphRealizationContext, LazyRealizationContext))
        and ctx.subgraph_cache is not None
    ):
        return ctx
    return None


__all__ = [
    "EagerRealizationContext",
    "GraphRealizationContext",
    "LazyRealizationContext",
    "default_realization_context",
    "ensure_context",
    "in_graph_context",
    "lazy",
    "seed",
    "set_default_realization_context",
    "set_seed",
]
