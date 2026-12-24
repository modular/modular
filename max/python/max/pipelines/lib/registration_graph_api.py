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
"""Serves architectures that register a graph-API module by role.

A graph-API (:class:`~max.nn.legacy.Module`) ``DECODER`` registers like a
ModuleV3 one: :func:`registered_pipeline_model` builds the pipeline model,
which finalizes the config, constructs the decoder as ``decoder_cls(config)``,
loads the checkpoint with :meth:`~max.nn.legacy.Module.load_state_dict`,
builds the graph from :func:`graph_api_decoder_input_types`, and batches and
executes it. The decoder's ``__call__`` takes
:class:`~max.pipelines.lib.role_contracts.DecoderInputs` of graph values and
returns :class:`~max.pipelines.lib.role_contracts.DecoderOutputs`.

A registered graph-API decoder class can also set:

- ``graph_name``, the name its graph compiles under (:func:`graph_name`),
  which an instance may also set from its config;
- ``supports_data_parallel``, when it runs one replica per device and reads
  :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.data_parallel_splits`;
- ``data_parallel_batch_inputs``, the
  :class:`~max.pipelines.lib.role_contracts.DecoderInputs` batch fields its
  data-parallel graph takes, in that graph's order, when they differ from
  the canonical ones (:func:`graph_api_decoder_input_types`);
- ``always_signal_buffers``, when it takes allreduce signal buffers even on
  one device;
- ``supports_pure_collectives``, when every collective it builds has a pure
  form, so it takes no signal buffers while
  ``MODULAR_MAX_ENABLE_PURE_DISTRIBUTED_OPS`` is ``1``;
- ``strict_state_dict_loading``, ``False`` when the checkpoint may hold
  weights the decoder doesn't read;
- ``override_quantization_encoding``, when the checkpoint's quantization
  encoding overrides the one a weight declares;
- ``build_module(context, config_cls)``, a classmethod that builds the
  module a speculative-decoding graph calls as its target. The pipeline
  model then exposes it as its own ``build_module``;
- ``state_store(config, *, max_batch_size, devices)``, a classmethod that
  returns the store of the per-request state it carries between steps (see
  :mod:`~max.pipelines.lib.request_state`). Its batch processor must be a
  :class:`~max.pipelines.lib.module_registration.DecoderBatchProcessor`,
  which feeds the state.
"""

from __future__ import annotations

import copyreg
from abc import ABCMeta
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

from max import tree
from max.driver import Buffer, Device
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    Type,
    Value,
)
from max.graph import Module as GraphModule
from max.graph.ops._pure_collectives import use_pure_collectives
from max.graph.weights import Weights, WeightsAdapter
from max.nn.kv_cache import KVCacheInputs, KVCacheParamInterface
from max.nn.legacy.comm.ep import EPCommInitializer
from max.nn.legacy.graph_groups import BatchContext, HiddenStates, Logits
from max.nn.legacy.graph_groups import DecoderOutputs as GroupedDecoderOutputs
from max.nn.legacy.layer import Module as GraphApiModule
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import TextContext
from max.pipelines.kv_cache.config import KVCacheConfig
from max.pipelines.modeling.types import PipelineTask
from transformers import PreTrainedConfig

from .graph_specs import GraphRole, GraphSpec
from .input_binding import _flatten_role_inputs
from .interfaces.arch_config import ArchConfig, ModelOutputConfig
from .interfaces.batch_processor import (
    BatchProcessor,
    ragged_batch_inputs,
    signal_inputs,
)
from .interfaces.pipeline_model import (
    AlwaysSignalBuffersMixin,
    ModelInputs,
    ModelLoadContext,
    ModelOutputs,
    PipelineModelWithKVCache,
)
from .log_probabilities import LogProbabilitiesMixin
from .module_registration import (
    DecoderBatchProcessor,
    DecoderModelInputs,
    bind_state_store,
    device_mesh,
    finalize_config,
    module_pipeline_model,
)
from .registration_encoder import encoder_pipeline_model
from .registration_runtime import (
    DeploymentConfig,
    ExpertParallelDeploymentConfig,
    ExpertParallelExchange,
    ModuleRuntime,
    batch_context_length_types,
    ep_input_tree,
    initialize_ep_comm_buffers,
)
from .request_state import (
    RequestStateGroup,
    RequestStateMixin,
    RequestStateStore,
    split_state_outputs,
)
from .role_contracts import DecoderInputs, DecoderOutputs, VisionInputs
from .weight_transform import CheckpointRole, WeightEntry, WeightTransform

if TYPE_CHECKING:
    from .arch_lookup import SupportedArchitecture
    from .config import PipelineConfig
    from .memory_plan import MemoryPlan

__all__ = [
    "GraphApiDecoderBatchProcessor",
    "GraphApiDecoderModelInputs",
    "GraphApiDecoderPipelineModel",
    "decoder_outputs",
    "graph_api_decoder_input_types",
    "graph_api_pipeline_model",
    "is_graph_api_module",
    "load_graph_api_module",
    "registered_pipeline_model",
]

# The DecoderInputs field each input of the ``batch`` group fills.
_BATCH_FIELDS = {
    "tokens": "tokens",
    "row_offsets": "input_row_offsets",
    "host_row_offsets": "host_input_row_offsets",
    "return_n_logits": "return_n_logits",
    "data_parallel_splits": "data_parallel_splits",
}
_BATCH_INPUTS = {field: name for name, field in _BATCH_FIELDS.items()}

_BATCH = ("tokens", "input_row_offsets", "return_n_logits")
_DATA_PARALLEL_BATCH = (*_BATCH, "data_parallel_splits")


def is_graph_api_module(module_cls: object) -> bool:
    """Returns whether ``module_cls`` is a graph-API module class."""
    return isinstance(module_cls, type) and issubclass(
        module_cls, GraphApiModule
    )


def load_graph_api_module(
    module_cls: type[GraphApiModule],
    config: object,
    state_dict: Mapping[str, Any],
    *,
    strict: bool | None = None,
) -> GraphApiModule:
    """Constructs a registered module as ``module_cls(config)`` and loads it.

    The class's ``override_quantization_encoding`` and
    ``strict_state_dict_loading`` say how ``state_dict`` loads; ``strict``
    overrides the latter.
    """
    # A registered module takes its config, which type[Module] can't say.
    constructor: Any = module_cls
    module = constructor(config)
    assert isinstance(module, GraphApiModule)
    module.load_state_dict(
        state_dict,
        override_quantization_encoding=bool(
            getattr(module_cls, "override_quantization_encoding", False)
        ),
        weight_alignment=1,
        strict=(
            getattr(module_cls, "strict_state_dict_loading", True)
            if strict is None
            else strict
        ),
    )
    return module


def graph_name(module: type[GraphApiModule] | GraphApiModule) -> str:
    """Returns the name a registered graph-API module's graph compiles under.

    The name is part of the precompiled MEF key, so a module whose graph
    predates registration sets ``graph_name`` to keep it. A module whose old
    name depended on the deployment sets it on the instance.
    """
    module_cls = module if isinstance(module, type) else type(module)
    return getattr(module, "graph_name", module_cls.__qualname__)


def supports_data_parallel(module_cls: type[GraphApiModule]) -> bool:
    """Returns whether a registered graph-API module runs data-parallel.

    A module that sets ``supports_data_parallel`` reads
    :attr:`~max.pipelines.lib.role_contracts.DecoderInputs.data_parallel_splits`
    and runs one replica per device.
    """
    return bool(getattr(module_cls, "supports_data_parallel", False))


def _takes_signals(
    module_cls: type[GraphApiModule],
    devices: Sequence[object],
    data_parallel_degree: int,
) -> bool:
    # The graph compiler allocates the buffers for the pure collectives, so a
    # second set would only take memory from the KV cache.
    # TODO(GEX-4624): Skipping the buffers also skips the NVLS multicast pool,
    # which is allocated with them. Allocate it on its own before a kernel
    # reads it (MulticastPool.ENABLED).
    if use_pure_collectives() and getattr(
        module_cls, "supports_pure_collectives", False
    ):
        return False
    # Data-parallel replicas don't communicate, so only tensor parallelism
    # needs the buffers.
    tensor_parallel = len(devices) > 1 and data_parallel_degree == 1
    return tensor_parallel or bool(
        getattr(module_cls, "always_signal_buffers", False)
    )


def graph_api_decoder_input_types(
    kv_params: KVCacheParamInterface,
    device_refs: Sequence[DeviceRef],
    *,
    signals: bool = False,
    data_parallel_degree: int = 1,
    data_parallel_batch: Sequence[str] = _DATA_PARALLEL_BATCH,
    batch_context_lengths: Sequence[TensorType] | None = None,
    ep: object | None = None,
    state: Sequence[Any] = (),
) -> OrderedDict[str, object]:
    """Returns a graph-API ``DECODER`` graph's input types.

    A serving engine places a named decoder input by the kind of the group
    that holds it, so the inputs sit in kinded groups: ``batch`` (tokens, row
    offsets, the logit count and, under data parallelism, each replica's
    first sequence), then ``signals`` and ``kv``, followed by any context
    lengths, expert-parallel exchange and per-request state. Their leaves
    are the graph's inputs, in the canonical order of
    :class:`~max.pipelines.lib.role_contracts.DecoderInputs`. The row offsets
    are one input on the first device, as for a ModuleV3 decoder; a decoder
    that needs them on every device copies them inside its graph.

    Args:
        kv_params: The KV cache parameters that supply the ``kv`` subtree.
        device_refs: The devices the decoder runs on; the first holds the
            tokens.
        signals: Whether the graph takes one allreduce signal buffer per
            device.
        data_parallel_degree: The number of replicas. Above one, the batch
            takes ``data_parallel_batch``.
        data_parallel_batch: The
            :class:`~max.pipelines.lib.role_contracts.DecoderInputs` fields
            the batch takes under data parallelism, in graph order. By
            default the canonical ones, ending with
            ``data_parallel_splits``; a graph that predates the contract may
            also take ``host_input_row_offsets`` or another order.
        batch_context_lengths: The host context-length types, when the
            decoder uses them to size its kernels.
        ep: The expert-parallel exchange's input tree, when enabled.
        state: The input types of the decoder's per-request state.
    """
    fields = [
        _BATCH_INPUTS[field]
        for field in (
            data_parallel_batch if data_parallel_degree > 1 else _BATCH
        )
    ]
    types: OrderedDict[str, object] = OrderedDict(
        batch=ragged_batch_inputs(
            device_refs[0],
            fields,
            data_parallel_degree=data_parallel_degree,
        )
    )
    if signals:
        types["signals"] = signal_inputs(list(device_refs))
    types["kv"] = kv_params.get_symbolic_inputs()
    if batch_context_lengths is not None:
        types["batch_context_lengths"] = BatchContext(
            length=tuple(batch_context_lengths)
        )
    if ep is not None:
        types["ep"] = ep
    if state:
        types["state"] = RequestStateGroup(state=tuple(state))
    return types


def decoder_outputs(
    outputs: GroupedDecoderOutputs,
    *,
    state: Sequence[TensorValue] = (),
) -> DecoderOutputs[TensorValue]:
    """Returns a graph-API text model's grouped outputs as the role's.

    A graph-API text model names its outputs by group, as
    :func:`~max.nn.legacy.transformer.logits_outputs` does; a registered
    decoder that delegates to one returns them through this.

    Args:
        outputs: The model's grouped outputs.
        state: The per-request state the decoder returns for its next step,
            in the order its store declares.

    Raises:
        ValueError: If the outputs hold more than one hidden state.
    """
    logits = outputs.logits
    hidden_states = None
    if "hidden_states" in outputs:
        states = outputs.hidden_states.tensors()
        if len(states) != 1:
            raise ValueError(
                f"a decoder returns one hidden state, not {len(states)}"
            )
        (hidden_states,) = states
    return DecoderOutputs(
        next_token_logits=logits["next_token_logits"],
        logits=logits.get("logits"),
        logit_offsets=logits.get("logit_offsets"),
        hidden_states=hidden_states,
        state=tuple(state) or None,
    )


def _graph_outputs(
    outputs: DecoderOutputs[TensorValue],
    taps: tuple[TapSpec, ...],
) -> GroupedDecoderOutputs | tuple[GroupedDecoderOutputs, RequestStateGroup]:
    """Names a decoder's outputs as an exported graph's outputs.

    An exported graph names its outputs by group, and every decoder's graph
    carries one shape: the row logits take the ``logits`` group's one
    entry -- the last-token logits when the decoder returns no rows -- and
    its hidden states take their declared tap's entry, keyed by the tap's
    declaration. The next-token and offset values the role still holds never
    reach the tree; the host builds the offsets. The decoder's per-request
    ``state`` follows the groups, in a
    :class:`~max.pipelines.lib.request_state.RequestStateGroup`.

    Raises:
        TypeError: If the decoder returned something other than
            :class:`DecoderOutputs`.
        ValueError: If the decoder returns hidden states with other than one
            declared tap.
    """
    if not isinstance(outputs, DecoderOutputs):
        raise TypeError(
            "a registered decoder returns DecoderOutputs, not "
            f"{type(outputs).__qualname__}"
        )
    logits = (
        outputs.logits
        if outputs.logits is not None
        else outputs.next_token_logits
    )
    grouped = GroupedDecoderOutputs(logits=Logits(logits=logits))
    if outputs.hidden_states is not None:
        if len(taps) != 1:
            raise ValueError(
                "a graph-API decoder returns one hidden state, which needs one"
                f" declared tap, not {len(taps)}"
            )
        (tap,) = taps
        grouped["hidden_states"] = HiddenStates(
            {tap.name: (outputs.hidden_states,)}
        )
    if not outputs.state:
        return grouped
    return grouped, RequestStateGroup(state=tuple(outputs.state))


def _decoder_input_fields(
    input_types: Mapping[str, object],
) -> OrderedDict[str, object]:
    """Maps graph-API export groups to the shared semantic input fields."""
    fields: OrderedDict[str, object] = OrderedDict()
    for name, group in input_types.items():
        if name == "batch":
            assert isinstance(group, Mapping)
            fields.update(
                (_BATCH_FIELDS[key], value) for key, value in group.items()
            )
        elif name == "vision":
            assert isinstance(group, Mapping)
            fields[name] = VisionInputs(
                embeddings=group["image_embeddings"],
                scatter_indices=group["image_token_indices"],
            )
        elif name in ("signals", "state", "batch_context_lengths"):
            fields[name] = tuple(tree.leaves(group))
        else:
            fields[name] = group
    return fields


def _decoder_graph_value(
    field: str, expected: object, value: Value[Any]
) -> object:
    """Lowers a flat graph input to the value the role field consumes."""
    if field == "kv":
        return value
    if field == "state":
        return value if isinstance(value, BufferValue) else value.tensor
    if field == "signals" or isinstance(expected, BufferType):
        return value.buffer
    return value.tensor


class _DecoderGraph(GraphApiModule):
    """Traces a decoder with :class:`DecoderInputs` built from graph inputs.

    The graph takes the leaves of :func:`graph_api_decoder_input_types` in
    order. Its weights keep the names the decoder's own
    :meth:`~max.nn.legacy.Module.load_state_dict` gave them, so tracing
    through this module doesn't nest them.
    """

    def __init__(
        self,
        decoder: GraphApiModule,
        input_types: Mapping[str, object],
        taps: tuple[TapSpec, ...] = (),
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.taps = taps
        fields = _decoder_input_fields(input_types)
        self._input_types, self._input_tree_def = tree.flatten(fields)
        self._leaf_fields = tuple(
            name
            for name, field_types in fields.items()
            for _ in tree.leaves(field_types)
        )

    def _unflatten_inputs(
        self, values: Sequence[Value[Any]]
    ) -> DecoderInputs[Any]:
        """Restores the shared role tree from the graph's flat inputs."""
        converted = [
            _decoder_graph_value(name, expected, value)
            for name, expected, value in zip(
                self._leaf_fields, self._input_types, values, strict=True
            )
        ]
        return DecoderInputs(**tree.unflatten(self._input_tree_def, converted))

    def __call__(
        self, *values: Value[Any]
    ) -> (
        GroupedDecoderOutputs | tuple[GroupedDecoderOutputs, RequestStateGroup]
    ):
        """Runs the decoder on the graph's flat inputs.

        Returns:
            The decoder's outputs, named by group, then any state.
        """
        return _graph_outputs(
            self.decoder(self._unflatten_inputs(values)), self.taps
        )

    def trace(
        self,
        *input_types: Type[Any],
        name: str | None = None,
        module: GraphModule | None = None,
        custom_extensions: Iterable[Path] = (),
        is_device_graph: bool = False,
    ) -> Graph:
        """Traces the decoder over the graph's flat inputs.

        It overrides :meth:`~max.nn.legacy.Module.trace` only to name the
        graph: the base names it after this wrapper class, while a registered
        decoder's graph compiles under the decoder's :func:`graph_name`,
        which keys its precompiled MEFs.

        Args:
            *input_types: The leaves of the decoder's input types.
            name: The graph's name, by default the decoder's
                :func:`graph_name`.
            module: The MLIR module to add the graph to.
            custom_extensions: Paths to custom kernel libraries.
            is_device_graph: Whether to build a device graph.

        Returns:
            The traced graph.
        """
        return Graph(
            graph_name(self.decoder) if name is None else name,
            self,
            input_types=input_types,
            custom_extensions=list(custom_extensions),
            module=module,
            is_device_graph=is_device_graph,
        )


@dataclass(kw_only=True)
class GraphApiDecoderModelInputs(DecoderModelInputs):
    """The prepared inputs of a registered graph-API ``DECODER``."""

    batch_fields: tuple[str, ...] = _BATCH
    """The batch fields the graph takes, in its order."""

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """The step's buffers, in the graph's input order."""
        fields = self.input_fields()
        structure = self.input_tree_def
        if structure is None:
            order = (
                *self.batch_fields,
                "signals",
                "kv",
                "batch_context_lengths",
                "ep",
                "state",
            )
            _, structure = tree.flatten(
                OrderedDict(
                    (name, getattr(fields, name))
                    for name in order
                    if getattr(fields, name) is not None
                )
            )
        return cast(
            tuple[Buffer, ...],
            _flatten_role_inputs(
                structure, fields, flat_fields=("ep",), strict=True
            ),
        )


class GraphApiDecoderBatchProcessor(DecoderBatchProcessor):
    """Batches ragged text for a registered graph-API ``DECODER``.

    It feeds the fields of the input tree the pipeline model binds, so it
    adds signal buffers only when the graph takes them.
    """

    def bind_input_tree(self, input_tree: OrderedDict[str, object]) -> None:
        """Binds export metadata and the shared role's semantic input order."""
        super().bind_input_tree(input_tree)
        _, self._input_tree_def = tree.flatten(
            _decoder_input_fields(input_tree)
        )

    def get_symbolic_inputs(
        self,
        *,
        kv_params: KVCacheParamInterface,
        device_refs: list[DeviceRef],
    ) -> list[Any]:
        """Returns the bound graph's input types, in order."""
        del kv_params, device_refs
        assert self.input_tree is not None, "bind the graph's input tree first"
        return tree.leaves(self.input_tree)

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> GraphApiDecoderModelInputs:
        """Packs the replicas' contexts into one ragged batch."""
        inputs = super().prepare_initial_token_inputs(
            replica_batches, kv_cache_inputs, return_n_logits
        )
        input_tree = self.input_tree
        assert input_tree is not None, "bind the graph's input tree first"
        batch = input_tree["batch"]
        assert isinstance(batch, Mapping)
        signals: tuple[Buffer, ...] = ()
        if "signals" in input_tree:
            signals = tuple(self.runtime.signal_buffers)
        return GraphApiDecoderModelInputs(
            tokens=inputs.tokens,
            input_row_offsets=inputs.input_row_offsets,
            host_input_row_offsets=inputs.host_input_row_offsets,
            return_n_logits=inputs.return_n_logits,
            data_parallel_splits=inputs.data_parallel_splits,
            signal_buffers=signals,
            batch_fields=tuple(_BATCH_FIELDS[name] for name in batch),
            kv_cache_inputs=inputs.kv_cache_inputs,
            batch_context_lengths=inputs.batch_context_lengths,
            ep_inputs=inputs.ep_inputs,
            state=inputs.state,
            request_ids=inputs.request_ids,
            input_tree_def=inputs.input_tree_def,
        )


class _GraphApiPipelineModelMeta(ABCMeta):
    """Lets a pipeline model built from a registration be pickled.

    Serving pickles the pipeline model class into the model worker. A class
    :func:`graph_api_pipeline_model` builds has no importable name, so it
    pickles as the registration that rebuilds it.
    """


def _reduce_graph_api_pipeline_model(
    cls: _GraphApiPipelineModelMeta,
) -> str | tuple[Any, ...]:
    registration = cls.__dict__.get("_registration")
    if registration is None:
        return cls.__qualname__
    return graph_api_pipeline_model, registration


copyreg.pickle(_GraphApiPipelineModelMeta, _reduce_graph_api_pipeline_model)


class GraphApiDecoderPipelineModel(
    LogProbabilitiesMixin,
    PipelineModelWithKVCache[TextContext, Any, Model],
    metaclass=_GraphApiPipelineModelMeta,
):
    """Serves a registered graph-API ``DECODER`` module.

    :func:`graph_api_pipeline_model` subclasses it for each registration.
    The decoder is constructed as ``decoder_cls(config)`` from the finalized
    config, completed with the deployment and expert-parallel runtime before
    construction.
    """

    decoder_cls: ClassVar[type[GraphApiModule]]
    """The registered ``DECODER`` class."""

    batch_processor_cls: ClassVar[type[BatchProcessor[Any, Any]] | None] = (
        GraphApiDecoderBatchProcessor
    )

    _state_store: RequestStateStore | None = None
    _runtime: ModuleRuntime
    _session: InferenceSession
    ep_comm_initializer: ExpertParallelExchange | None = None

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        session: InferenceSession,
        devices: list[Device],
        kv_cache_config: KVCacheConfig,
        weights: Weights,
        adapter: WeightsAdapter | None = None,
        logit_row_kind: LogitRows = LogitRows.LAST,
        *,
        memory_plan: MemoryPlan,
        taps: tuple[TapSpec, ...] = (),
        max_batch_size: int = 1,
    ) -> None:
        """Builds, compiles and initializes the decoder graph.

        Raises:
            ValueError: If data parallelism is on and the decoder doesn't
                support it, or doesn't give each device its own replica.
        """
        decoder_cls = type(self).decoder_cls
        data_parallel_degree = pipeline_config.model.data_parallel_degree
        if data_parallel_degree > 1:
            if not supports_data_parallel(decoder_cls):
                raise ValueError(
                    f"{decoder_cls.__qualname__} doesn't support data "
                    "parallelism"
                )
            if data_parallel_degree != len(devices):
                raise ValueError(
                    "data parallelism needs one replica per device, got "
                    f"{data_parallel_degree} replicas over {len(devices)} "
                    "devices"
                )
        super().__init__(
            pipeline_config,
            session,
            devices,
            kv_cache_config,
            weights,
            adapter,
            logit_row_kind,
            memory_plan=memory_plan,
            taps=taps,
            max_batch_size=max_batch_size,
        )
        self._checkpoint: dict[str, Any] = {}
        self._models = self.load_graphs(session)

    @property
    def model(self) -> Model:
        """The compiled and initialized decoder."""
        return self._models[GraphRole.DECODER]

    def _hf_config_for_weights(self) -> PreTrainedConfig | None:
        return self.huggingface_config

    @classmethod
    def names_decoder_weights(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> bool:
        """Returns whether the checkpoint loads through rules.

        :meth:`_load_state_dict` names the decoder's weights only then.
        """
        adapter = arch.artifact_adapter(config.model.huggingface_config)
        return isinstance(adapter, WeightTransform)

    def _load_state_dict(self) -> dict[str, Any]:
        """Loads the checkpoint through the architecture's adapter.

        A checkpoint that loads through rules names the decoder's weights.
        """
        if isinstance(self.adapter, WeightTransform):
            self.weight_naming = {
                GraphRole.DECODER: (
                    WeightEntry(CheckpointRole.TARGET, self.adapter),
                )
            }
        return super()._load_state_dict()

    def load_graphs(self, session: InferenceSession) -> dict[str, Model]:
        """Loads the graphs with the session used to initialize EP first."""
        self._session = session
        return super().load_graphs(session)

    def _create_model_config(self, state_dict: dict[str, Any]) -> Any:
        # graph_specs loads these into the decoder it constructs.
        self._checkpoint = state_dict
        config = finalize_config(
            self.arch_config,
            self.huggingface_config,
            state_dict,
            ModelOutputConfig(
                logit_row_kind=self.logit_row_kind, taps=self.taps
            ),
        )
        settings = self.pipeline_config.runtime
        runtime = ModuleRuntime(
            mesh=device_mesh(
                self.devices, self.pipeline_config.model.data_parallel_degree
            ),
            data_parallel_degree=self.pipeline_config.model.data_parallel_degree,
            max_batch_input_tokens=settings.max_batch_input_tokens,
            max_batch_total_tokens=self.planned_max_batch_total_tokens,
            ep_size=settings.ep_size,
            ep_use_allreduce=settings.ep_use_allreduce,
            max_batch_size=self.max_batch_size,
        )
        if runtime.ep_size > 1:
            if not isinstance(config, ExpertParallelDeploymentConfig):
                raise ValueError(
                    f"{type(config).__qualname__} doesn't support expert "
                    "parallelism"
                )
            runtime, self.ep_comm_initializer, ep_init = (
                initialize_ep_comm_buffers(
                    config, runtime, self._session, EPCommInitializer
                )
            )
            self.compiled_modules = {**self.compiled_modules, **ep_init}
        self._runtime = runtime
        if isinstance(config, DeploymentConfig):
            return config.apply_runtime(runtime)
        return config

    def graph_specs(self, model_config: Any) -> dict[str, GraphSpec]:
        """Returns the decoder graph, with the checkpoint loaded into it."""
        decoder_cls = type(self).decoder_cls
        decoder = load_graph_api_module(
            decoder_cls, model_config, self._checkpoint
        )
        # The graph's weights registry holds what it binds; drop the rest.
        self._checkpoint = {}
        self._state_store = bind_state_store(
            decoder_cls,
            model_config,
            self._batch_processor,
            max_batch_size=self.max_batch_size,
            devices=self.devices,
        )
        data_parallel_degree = self.pipeline_config.model.data_parallel_degree
        input_types = self._bind_graph_inputs(
            OrderedDict[str, object](
                graph_api_decoder_input_types(
                    self.kv_params,
                    self.device_refs,
                    signals=_takes_signals(
                        decoder_cls, self.device_refs, data_parallel_degree
                    ),
                    data_parallel_degree=data_parallel_degree,
                    data_parallel_batch=getattr(
                        decoder_cls,
                        "data_parallel_batch_inputs",
                        _DATA_PARALLEL_BATCH,
                    ),
                    batch_context_lengths=(
                        batch_context_length_types(data_parallel_degree)
                        if isinstance(model_config, DeploymentConfig)
                        and model_config.takes_batch_context_lengths
                        else None
                    ),
                    ep=(
                        ep_input_tree(model_config, self._runtime.ep)
                        if isinstance(
                            model_config, ExpertParallelDeploymentConfig
                        )
                        and self._runtime.ep is not None
                        else None
                    ),
                    state=(
                        self._state_store.input_types()
                        if self._state_store is not None
                        else ()
                    ),
                )
            )
        )
        return {
            GraphRole.DECODER: GraphSpec(
                _DecoderGraph(decoder, input_types, self.taps),
                graph_name(decoder),
                input_types,
                weights=decoder.state_dict(auto_initialize=False),
            )
        }

    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        """Runs the decoder on the prepared batch."""
        assert isinstance(model_inputs, GraphApiDecoderModelInputs)
        assert self.batch_processor is not None
        outputs = self.model.execute(*model_inputs.buffers)
        if self._state_store is None:
            return self.batch_processor.process_outputs(outputs)
        role_outputs, state = split_state_outputs(outputs, self.taps)
        state_outputs: list[Buffer] = []
        for output in state:
            assert isinstance(output, Buffer)
            state_outputs.append(output)
        self._state_store.update(model_inputs.request_ids, state_outputs)
        return self.batch_processor.process_outputs(role_outputs)


def _build_target_module(
    cls: type[GraphApiDecoderPipelineModel], context: ModelLoadContext
) -> tuple[Any, Any]:
    # TODO(kathywu): Remove once speculative decoding composes the
    # registered decoder itself (stage 5 of the PipelineModel removal).
    decoder_cls: Any = cls.decoder_cls
    return decoder_cls.build_module(context, cls.model_config_cls)


_PIPELINE_MODELS: dict[
    tuple[type[ArchConfig], tuple[tuple[str, type[Any]], ...], Any],
    type[GraphApiDecoderPipelineModel],
] = {}


def graph_api_pipeline_model(
    config: type[ArchConfig],
    modules: tuple[tuple[str, type[Any]], ...],
    batching: type[Any] | None,
) -> type[GraphApiDecoderPipelineModel]:
    """Returns the pipeline model that serves a graph-API registration.

    One registration always returns the same class.

    Args:
        config: The registered config class.
        modules: The registered module class of each role, as items.
        batching: The registered batch processor, or ``None`` for
            :class:`GraphApiDecoderBatchProcessor`.

    Raises:
        ValueError: If the registration has no ``DECODER``.
        NotImplementedError: If it registers a role other than ``DECODER``.
        TypeError: If the ``DECODER`` isn't a graph-API module class.
    """
    registration = (config, modules, batching)
    if (cached := _PIPELINE_MODELS.get(registration)) is not None:
        return cached
    by_role = dict(modules)
    if GraphRole.DECODER not in by_role:
        raise ValueError("a module registration needs a DECODER module")
    if unsupported := sorted(set(by_role) - {GraphRole.DECODER}):
        raise NotImplementedError(
            f"registered graph-API modules can't fill {unsupported} yet"
        )
    decoder_cls = by_role[GraphRole.DECODER]
    if not is_graph_api_module(decoder_cls):
        raise TypeError(
            "the DECODER module must be a max.nn.legacy.Module class"
        )
    bases: tuple[type, ...] = (GraphApiDecoderPipelineModel,)
    if getattr(decoder_cls, "always_signal_buffers", False):
        bases = (AlwaysSignalBuffersMixin, *bases)
    # Only a decoder with state gets the release hooks, which serving
    # detects by their presence.
    if hasattr(decoder_cls, "state_store"):
        bases = (RequestStateMixin, *bases)
    name = f"{decoder_cls.__name__}PipelineModel"
    namespace: dict[str, Any] = {
        "__module__": __name__,
        "__qualname__": name,
        "_registration": registration,
        "decoder_cls": decoder_cls,
        "supports_pure_collectives": getattr(
            decoder_cls, "supports_pure_collectives", False
        ),
        "model_config_cls": config,
        "batch_processor_cls": batching or GraphApiDecoderBatchProcessor,
    }
    # Only a decoder class that defines the builder itself, so a subclass
    # registered by another architecture doesn't become a target too.
    if "build_module" in vars(decoder_cls):
        namespace["build_module"] = classmethod(_build_target_module)
    model = _GraphApiPipelineModelMeta(name, bases, namespace)
    assert issubclass(model, GraphApiDecoderPipelineModel)
    _PIPELINE_MODELS[registration] = model
    return model


def registered_pipeline_model(
    task: PipelineTask,
    config: type[ArchConfig],
    modules: tuple[tuple[str, type[Any]], ...],
    batching: type[Any] | None,
) -> type[GraphApiDecoderPipelineModel | Any]:
    """Returns the pipeline model that serves a module registration.

    The task picks the pipeline model, since each task prepares its inputs
    differently; every registration of a task shares it. An
    embeddings-generation registration gets
    :func:`~max.pipelines.lib.registration_encoder.encoder_pipeline_model`'s.
    A text-generation registration whose ``DECODER`` is a graph-API module
    gets
    :func:`graph_api_pipeline_model`'s; any other gets
    :func:`~max.pipelines.lib.module_registration.module_pipeline_model`'s.

    Raises:
        NotImplementedError: If the task is neither text nor embeddings
            generation, which is all registered modules serve so far.
    """
    if task == PipelineTask.EMBEDDINGS_GENERATION:
        return encoder_pipeline_model(config, modules, batching)
    if task != PipelineTask.TEXT_GENERATION:
        raise NotImplementedError(
            f"registered modules can't serve {task.value} yet"
        )
    decoder_cls = dict(modules).get(GraphRole.DECODER)
    if is_graph_api_module(decoder_cls):
        return graph_api_pipeline_model(config, modules, batching)
    module_items: Any = modules
    return module_pipeline_model(config, module_items, batching)
