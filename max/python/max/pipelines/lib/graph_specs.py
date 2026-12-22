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
"""Compiles a pipeline's graphs by role.

A pipeline describes each graph it runs as a :class:`GraphSpec` under a role
key, such as ``"decoder"`` or ``"sampler"``. The keys are whatever the
pipeline's task defines; :class:`GraphRole` holds MAX's built-in ones.
:func:`compile_and_init_graphs` compiles and initializes the graphs,
returning one :class:`~max.tensor.compilation.CompiledCallable` per
role.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

from max import tree
from max._artifact.value_types import ArtifactError, treedef_to_json
from max.driver import Buffer, DLPackArray
from max.engine import CompiledModel, InferenceSession, Model
from max.graph import Graph, Type
from max.graph import Module as GraphModule
from max.nn import Module as ModuleV3
from max.nn.legacy.graph_groups import HiddenStates, Logits, TPSignals
from max.nn.module import InputType
from max.pipelines.modeling.eager_validation import eager_validator
from max.tensor import Tensor
from max.tensor.compilation import (
    CompiledCallable,
    LayoutTree,
    Signature,
    StagedGraph,
)
from max.tensor.sharding import BufferLayout, TensorLayout
from max.tensor.sharding.types import as_layout


class _GraphTracer(Protocol):
    """Traces a graph that is not a module's.

    :class:`~max.nn.ep.init.EPInitGraph` is one, and so is a
    :class:`~max.nn.legacy.Module`.
    """

    def trace(
        self,
        *input_types: Type[Any],
        name: str | None = None,
        module: GraphModule | None = None,
        custom_extensions: Iterable[Path] = (),
        is_device_graph: bool = False,
    ) -> Graph:
        """Traces the graph over ``input_types``."""
        ...

    def state_dict(self) -> Mapping[str, DLPackArray]:
        """Returns the graph's weights, keyed by name."""
        ...


class GraphRole(str, Enum):
    """The roles of the graphs MAX's pipelines run."""

    DECODER = "decoder"
    """The forward pass: tokens and KV cache to logits."""

    DRAFT = "draft"
    """A speculative proposal model, composed with a target decoder."""

    SAMPLER = "sampler"
    """Samples the next token from the decoder's logits."""

    SAMPLER_BITMASK = "sampler_bitmask"
    """Samples the next token, masked by a structured-output bitmask."""

    VISION = "vision"
    """The vision encoder: image patches to soft-token embeddings."""

    VISION_PREPROCESS = "vision_preprocess"
    """One image's preprocessing, on the CPU: decoded pixels and the size to
    resize them to, to the vision encoder's inputs for that image. Only
    ``max export`` builds it, for a serving engine; MAX serve preprocesses in
    its tokenizers."""

    VISION_PREPROCESS_VIDEO = "vision_preprocess_video"
    """One encoder attention segment of a video clip's preprocessing, on the
    CPU: the segment's decoded frames and the sizes to resize them to, to the
    vision encoder's inputs for that segment. Only ``max export`` builds it,
    for a model whose segment is not a one-frame image."""

    ENCODER = "encoder"
    """The single forward pass of a model without a KV cache, such as an
    embedding model: inputs to embeddings or hidden states."""

    BLOCK_DIFFUSION = "block_diffusion"
    """One block-diffusion denoise step: canvas tokens and the paged KV
    cache to the processed self-conditioning logits and the step's sampling
    statistics.

    A registration that adds it serves through
    :class:`~max.pipelines.lib.pipeline_variants.block_diffusion_text_generation.BlockDiffusionTextGenerationPipeline`."""

    STATIC_INIT = "static_init"
    """Initializes immutable deployment buffers once before any decoder step."""

    EP_INIT = "ep_init"
    """The one-time expert-parallel setup graph run at engine startup."""

    COLLECTIVE_INIT = "collective_init"
    """Sets up a collective group once at engine startup and returns each
    device's region addresses and sizes, which the engine binds as the
    decoder's :class:`~max.nn.legacy.graph_groups.CollectiveRegions`
    inputs."""

    SPEC_DECODER = "spec_decoder"
    """One speculative-decoding step, the target and draft models fused:
    tokens, the previous drafts and KV cache to the accepted tokens and the
    next drafts."""


@dataclass(frozen=True)
class GraphSpec:
    """A graph a pipeline compiles, as the module that traces it.

    A :class:`~max.nn.Module` (ModuleV3) graph traces its
    ``forward`` through :meth:`~max.nn.Module.stage` and
    compiles on its own.

    Args:
        module: The module whose ``__call__`` (``forward`` for a ModuleV3
            module) the graph traces, or an object with a ``trace`` method,
            such as :class:`~max.nn.ep.init.EPInitGraph`.
        name: The graph's name. Graphs in one group need distinct names.
        input_types: The graph's input types: a sequence, or a named tree
            such as a module's ``input_tree`` whose leaves are the inputs in
            order. A ModuleV3 graph takes a sequence, one type or tree of
            types per argument of its ``forward``.
        weights: The weight values, keyed by name. Defaults to the module's
            :meth:`~max.nn.legacy.Module.state_dict` once traced, or a ModuleV3
            module's own parameters.
        group: Roles with the same group compile into one model, which
            holds each role's graph as a named submodel. ``None`` compiles
            the role on its own. A ModuleV3 graph takes no group.
        custom_extensions: Paths to custom kernel libraries the graph uses.
        is_device_graph: Whether to build a device graph.
        auto_cast: Whether a ModuleV3 graph casts a ``float32`` or
            ``bfloat16`` weight to the dtype its parameter declares.
        signal_buffer_index: Where a ModuleV3 graph takes its signal
            buffers among its inputs, to match an existing graph's calling
            convention. ``None`` puts them after the last input, and only on
            a graph that runs on several devices.
    """

    module: _GraphTracer | ModuleV3[..., Any]
    name: str
    input_types: Sequence[tree.Tree[InputType]] | Mapping[str, object]
    weights: Mapping[str, DLPackArray] | None = None
    group: str | None = None
    custom_extensions: Sequence[Path] = ()
    is_device_graph: bool = False
    auto_cast: bool = False
    signal_buffer_index: int | None = None

    def trace(self, module: GraphModule | None = None) -> Graph:
        """Traces the graph, into ``module`` if given.

        Raises:
            ValueError: If ``module`` is given for a ModuleV3 graph.
        """
        if isinstance(self.module, ModuleV3):
            if module is not None:
                raise ValueError(
                    f"ModuleV3 graph {self.name!r} cannot trace into a shared"
                    " module; give its spec no group"
                )
            return self._staged[0].graph
        return self.module.trace(
            *tree.leaves(self.input_types),
            name=self.name,
            module=module,
            custom_extensions=self.custom_extensions,
            is_device_graph=self.is_device_graph,
        )

    def weights_registry(self) -> Mapping[str, DLPackArray]:
        """Returns the weight values the graph binds, keyed by name."""
        if isinstance(self.module, ModuleV3):
            return self._staged[1]
        if self.weights is not None:
            return self.weights
        return self.module.state_dict()

    @cached_property
    def _staged(self) -> tuple[StagedGraph[..., Any], dict[str, Tensor]]:
        # A ModuleV3 graph and its registry come from one trace, which
        # records the layout each checkpoint entry arrives in.
        assert isinstance(self.module, ModuleV3)
        assert isinstance(self.input_types, Sequence)
        return self.module.stage(
            *self.input_types,
            weights=self.weights,
            name=self.name,
            custom_extensions=self.custom_extensions,
            auto_cast=self.auto_cast,
            is_device_graph=self.is_device_graph,
            signal_buffer_index=self.signal_buffer_index,
        )


# A context variable rather than a config field: only the export entry point
# sets it, around the pipeline build, and no pipeline option should.
# TODO(MXSERV-765): Export builds and initializes the whole pipeline through
# PIPELINE_REGISTRY.retrieve only to compile its graphs; replace this with a
# compile-only export path that compiles each role directly.
_compile_roles_separately: ContextVar[bool] = ContextVar(
    "compile_roles_separately", default=False
)


@contextmanager
def compile_roles_separately() -> Generator[None]:
    """Compiles each role's graph on its own while active, ignoring groups.

    A pipeline artifact stores one MEF per role, so ``max export`` builds
    the pipeline inside this. Serving keeps the groups.
    """
    token = _compile_roles_separately.set(True)
    try:
        yield
    finally:
        _compile_roles_separately.reset(token)


def roles_compile_separately() -> bool:
    """Whether groups are being ignored, so every role compiles on its own.

    A caller that names a group needs this to know whether the group will
    actually form, since a name only has to be unique inside one that does.

    Returns:
        True while :func:`compile_roles_separately` is active.
    """
    return _compile_roles_separately.get()


def compile_and_init_graphs(
    session: InferenceSession,
    specs: Mapping[str, GraphSpec],
    *,
    tile_based_fusion: bool = False,
    k_major_matmul_weights: bool = True,
) -> dict[str, CompiledCallable[..., Any]]:
    """Compiles and initializes each role's graph.

    Roles that share a group trace into one :class:`~max.graph.Module`,
    compile once, and initialize once with the weights of all of them; each
    role's callable then holds the same compiled model. Each compiles through
    :meth:`~max.engine.InferenceSession.compile_reusing_mefs`, so an ungrouped
    role reuses the session's precompiled or exported MEFs. A group compiles
    every time, as any module of several graphs does. Inside
    :func:`compile_roles_separately`, groups are ignored.

    Each callable is called with one argument per input type, positionally,
    or with the named input tree as its one argument, and returns the graph's
    outputs in the tree its ``forward`` returned. It keeps no weight registry,
    so the host weights can be released after initialization. A ModuleV3
    role's callable instead takes and returns what the module's ``forward``
    does, adds the signal buffers a multi-device graph takes, and keeps its
    weight registry. Its exported signature names the signal buffers as a
    :class:`~max.nn.legacy.graph_groups.TPSignals` group.

    Args:
        session: The session that compiles and initializes the graphs.
        specs: The graphs to compile, keyed by role.
        tile_based_fusion: Whether to compile under the tile-based
            programming model, for backends whose elementwise kernels lower
            only under it. Defaults to ``False``.
        k_major_matmul_weights: Whether fusion may store constant matmul
            weights on accelerators as ``[N, K]``. Set ``False`` for backends
            whose matmul kernels read ``[K, N]`` faster. Defaults to ``True``.

    Returns:
        Each role's compiled, initialized graph.

    Raises:
        ValueError: If two roles in one group share a graph name, or bind
            different values to one weight name.
    """
    separately = _compile_roles_separately.get()
    groups: dict[str, list[str]] = {}
    for role, spec in specs.items():
        # Ungrouped roles compile alone, so each gets its own key.
        key = (
            spec.group
            if spec.group is not None and not separately
            else f"\0{role}"
        )
        groups.setdefault(key, []).append(role)

    callables: dict[str, CompiledCallable[..., Any]] = {}
    for members in groups.values():
        names = [specs[role].name for role in members]
        if len(set(names)) != len(names):
            raise ValueError(
                f"roles {members} share a group but not distinct graph names:"
                f" {names}"
            )
        traced_graph: Graph | GraphModule
        if len(members) == 1:
            graphs = {members[0]: specs[members[0]].trace()}
            traced_graph = graphs[members[0]]
            extensions = None
        else:
            traced_graph = GraphModule()
            graphs = {role: specs[role].trace(traced_graph) for role in members}
            # A graph carries its own extensions; a module of graphs does not.
            # Deduplicated because members commonly share one: the compile and
            # the digest taken for it both read this list, and neither drops a
            # repeat.
            extensions = list(
                dict.fromkeys(
                    path
                    for role in members
                    for path in specs[role].custom_extensions
                )
            )
        output_trees = {
            role: graph.output_tree for role, graph in graphs.items()
        }
        # Not session.load_all, which drops the compiled model a callable
        # keeps to export its MEF.
        compiled = session.compile_reusing_mefs(
            traced_graph,
            custom_extensions=extensions,
            tile_based_fusion=tile_based_fusion,
            k_major_matmul_weights=k_major_matmul_weights,
        )

        weights: dict[str, DLPackArray] = {}
        for role in members:
            for name, value in specs[role].weights_registry().items():
                if weights.setdefault(name, value) is not value:
                    raise ValueError(
                        f"weight {name!r} has two different values"
                    )
        by_name = session.init_all(compiled, weights_registry=weights)
        for role in members:
            if len(by_name) == 1:
                # The session can hand back a cached MEF compiled from an
                # identical graph under another name, so don't look it up by
                # this spec's name.
                (model,) = by_name.values()
            else:
                model = by_name[specs[role].name]
            spec = specs[role]
            if isinstance(spec.module, ModuleV3):
                # The trace's own signature, so the callable takes and
                # returns what ``forward`` does and adds any signal buffers.
                staged, registry = spec._staged
                callables[role] = CompiledCallable(
                    staged.signature,
                    compiled,
                    model,
                    registry,
                    signals_group=tp_signals,
                )
            else:
                callables[role] = graph_callable(
                    compiled, model, spec.input_types, output_trees[role]
                )
                _check_inputs(role, callables[role].in_tree)
                _check_outputs(role, callables[role].out_tree)
    return callables


def tp_signals(
    signals: tuple[BufferLayout, ...],
) -> TPSignals[tuple[BufferLayout, ...]]:
    """Returns the signal buffers as a ``TPSignals`` group.

    Pass it as a :class:`~max.tensor.compilation.CompiledCallable`'s
    ``signals_group``.

    Args:
        signals: The signal buffers' layouts, one per device.
    """
    return TPSignals(signal=signals)


class _EagerCallable:
    """Runs a ModuleV3 role's module op by op instead of a compiled graph.

    It takes the buffers the role's compiled graph would, in graph order, and
    returns what the module's ``forward`` does, with real tensors. So a
    debugger stopped inside ``forward`` sees real values. Like a
    :class:`~max.tensor.compilation.CompiledCallable`, it also runs on flat
    buffers with :meth:`execute_raw`.

    Args:
        spec: The role's graph. Its weights are loaded into the module's
            parameters.

    Raises:
        TypeError: If the spec's module is not a ModuleV3 module.
    """

    #: The structure and layouts of the last :meth:`execute_raw` call's
    #: outputs, as a compiled callable describes its graph's outputs.
    out_tree: tree.TreeDef
    out_layouts: list[TensorLayout]

    def __init__(self, spec: GraphSpec) -> None:
        if not isinstance(spec.module, ModuleV3):
            raise TypeError(
                f"eager runs ModuleV3 decoders, and the {spec.name} graph is"
                " built with the graph API. The checkpoint may use an encoding"
                " the architecture's ModuleV3 version doesn't support."
            )
        if spec.weights is not None:
            with eager_validator.allow_eager(reason="eager weight loading"):
                # Not strict, as the compiled graph ignores checkpoint
                # weights the module doesn't declare.
                spec.module.load_state_dict(
                    spec.weights, strict=False, auto_cast=spec.auto_cast
                )
        self.module = spec.module
        _, self.in_tree = _input_signature(spec.input_types)
        # The module's parameters now hold the weights, so a trace reads
        # them instead of the checkpoint.
        self._spec = replace(spec, weights=None)

    @cached_property
    def signature(self) -> Signature:
        """The calling convention the role's compiled graph would have.

        Reading it traces the module once, without compiling it.
        """
        return self._spec._staged[0].signature

    def __call__(self, *buffers: Buffer) -> Any:
        """Runs the module on one buffer per graph input, in graph order."""
        args, kwargs = tree.unflatten(
            self.in_tree, [Tensor(storage=buffer) for buffer in buffers]
        )
        with (
            eager_validator.allow_eager(reason="an eager role"),
            eager_validator.allow_device_transfer(
                reason="inspecting an eager role's values"
            ),
        ):
            return self.module(*args, **kwargs)

    def execute_raw(self, *buffers: Buffer) -> list[Buffer]:
        """Runs the module on buffers and returns its outputs' buffers.

        Args:
            buffers: The graph's input buffers, in graph order.

        Returns:
            One buffer per output shard, in output order. :attr:`out_tree`
            and :attr:`out_layouts` describe them.
        """
        outputs, self.out_tree = tree.flatten(self(*buffers), leaf=Tensor)
        self.out_layouts = [output.layout for output in outputs]
        return [buffer for output in outputs for buffer in output.buffers]


def _check_inputs(role: str, in_tree: tree.TreeDef) -> None:
    """Fails a load whose graph names inputs a serving engine can't place.

    A graph that names its inputs, rather than passing them positionally,
    has a serving engine find each one by its group's kind, so every input
    must sit inside a kinded group.

    Raises:
        ValueError: If a named input is outside every kinded group.
    """
    args = in_tree.children[0]
    if all(arg.kind == "leaf" for arg in args.children):
        return
    unkinded = [
        path
        for path, kinded in zip(
            args.leaf_paths, _leaves_in_kinded_groups(args), strict=True
        )
        if not kinded
    ]
    if unkinded:
        raise ValueError(
            f"the {role} graph's inputs "
            + ", ".join(unkinded)
            + " are in no kinded group: build them with a"
            " max.nn.legacy.graph_groups group or a kinded KV cache input"
        )


def _leaves_in_kinded_groups(
    treedef: tree.TreeDef, inside: bool = False
) -> Iterator[bool]:
    """Yields, per leaf in order, whether a kinded node encloses it."""
    inside = inside or (
        treedef.kind == "node" and tree.kind_of(treedef.meta[0]) is not None
    )
    if treedef.kind == "leaf":
        yield inside
    for child in treedef.children:
        yield from _leaves_in_kinded_groups(child, inside)


def _check_outputs(role: str, out_tree: tree.TreeDef) -> None:
    """Fails a load whose outputs an exported artifact could not name.

    Raises:
        ArtifactError: If the output structure can't be serialized.
        ValueError: If a decoder has neither a ``logits`` group nor, as a
            pipeline stage before the last, ``hidden_states``.
    """
    try:
        treedef_to_json(out_tree)
    except ArtifactError as e:
        raise ArtifactError(f"{role} graph outputs: {e}") from e
    # A pipeline stage before the last hands on hidden states, not logits.
    # TODO(MXSERV-682): ModuleV3 decoders still return positional outputs.
    if role == GraphRole.DECODER and not (
        _has_kind(out_tree, Logits) or _has_kind(out_tree, HiddenStates)
    ):
        raise ValueError(
            "the decoder graph's outputs have no logits group: return"
            " max.nn.legacy.transformer.logits_outputs(...) or a DecoderOutputs"
            " with a Logits group"
        )


def _has_kind(treedef: tree.TreeDef, cls: type) -> bool:
    if treedef.kind == "node" and treedef.meta[0] is cls:
        return True
    return any(_has_kind(child, cls) for child in treedef.children)


def _input_signature(
    input_types: Sequence[tree.Tree[InputType]] | Mapping[str, object],
) -> tuple[list[TensorLayout], tree.TreeDef]:
    """Returns the input layouts and call structure of a role's callable.

    A sequence of input types is called positionally. A named tree, such as
    a module's ``input_tree``, is the one argument, so its names and group
    kinds reach the artifact.

    Args:
        input_types: A :class:`GraphSpec`'s input types.

    Returns:
        The layouts in graph order, and the structure of ``(args, kwargs)``.
    """
    args = (
        (input_types,)
        if isinstance(input_types, Mapping)
        else tuple(input_types)
    )
    # TODO(MXSERV-766): as_layout opens each GPU DeviceRef as a device
    # (DeviceRef.to_device), so building a layout needs the physical GPU.
    return tree.flatten((tree.map(as_layout, args), {}), leaf=TensorLayout)


def graph_callable(
    compiled: CompiledModel,
    model: Model,
    input_types: Sequence[tree.Tree[InputType]] | Mapping[str, object],
    output_types: tree.Tree[Type[Any]],
) -> CompiledCallable[..., Any]:
    """Wraps a graph compiled and initialized elsewhere as a callable.

    A sequence of input types is called positionally, and a named input tree
    is the callable's one argument. The callable returns the outputs in the
    tree ``output_types`` holds them in.

    Args:
        compiled: The compiled graph, which the callable exports.
        model: The model initialized from ``compiled``.
        input_types: The graph's input types, in order, or its named input
            tree.
        output_types: The graph's output types, as its
            :attr:`~max.graph.Graph.output_tree` nests them.

    Returns:
        The callable that runs ``model``.
    """
    in_layouts, in_tree = _input_signature(input_types)
    out_layouts, out_tree = tree.flatten(
        tree.map(as_layout, output_types), leaf=TensorLayout
    )
    signature = Signature(
        LayoutTree(tuple(in_layouts), in_tree),
        LayoutTree(tuple(out_layouts), out_tree),
    )
    return CompiledCallable(signature, compiled, model)
