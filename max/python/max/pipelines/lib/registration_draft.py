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
"""Builds registered draft components for the shared speculative pipeline."""

from __future__ import annotations

import dataclasses
import functools
import logging
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from max import functional as F
from max.driver import Buffer
from max.dtype import DType
from max.graph import DeviceRef, Shape
from max.graph.weights import WeightData
from max.nn import Linear
from max.nn import Module as ModuleV3
from max.nn._weight_utils import declaring_parameters
from max.nn.kv_cache import (
    CacheLeafParamInterface,
    KVCacheParamInterface,
    KVCacheParams,
    MultiKVCacheParams,
)
from max.nn.legacy.layer import Module as GraphApiModule
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.kv_cache.config import KVCacheConfig
from max.pipelines.speculative import (
    DraftAliases,
    SpeculativeConfig,
    SpeculativeMethod,
    proposers,
    validate_draft_state_dict,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh
from transformers import AutoConfig

from .arch_lookup import ARCH_LOOKUP, SupportedArchitecture
from .graph_specs import GraphRole
from .interfaces.pipeline_model import _cast_to_parameter_dtypes
from .module_registration import (
    ModuleV3DecoderPipelineModel,
    construct_module,
    device_mesh,
    writes_draft_context,
)
from .registration_graph_api import load_graph_api_module
from .utils import parse_state_dict_from_weights
from .weight_transform import CheckpointRole, WeightEntry, WeightTransform

if TYPE_CHECKING:
    from max.pipelines.speculative.block_driver import BlockProposer
    from max.pipelines.speculative.driver import SequentialProposer

    from .config import PipelineConfig
    from .interfaces.pipeline_model import ModelLoadContext

__all__ = [
    "ConfigAwareDraftProposerFactory",
    "DraftProposerFactory",
    "DraftRegistration",
    "RegisteredDraftBuilder",
    "TargetHiddenStates",
    "WritesContext",
    "default_target_hidden_states",
    "draft_context_architecture",
    "draft_context_kv_params",
    "draft_context_pipeline_model",
    "method_has_separate_checkpoint_drafter",
    "method_requires_checkpoint_width",
    "method_state_pool_dtype",
    "registered_draft",
]

_logger = logging.getLogger("max.pipelines")

_ModuleT = TypeVar("_ModuleT")
_ConfigT = TypeVar("_ConfigT")
_ModuleT_contra = TypeVar("_ModuleT_contra", contravariant=True)
_ConfigT_contra = TypeVar("_ConfigT_contra", contravariant=True)


class DraftProposerFactory(Protocol[_ModuleT_contra, _ConfigT_contra]):
    """Returns the proposer that drives a registered draft."""

    def __call__(
        self,
        module: _ModuleT_contra,
        config: _ConfigT_contra,
        *,
        speculative: SpeculativeConfig,
        takes_distributed_inputs: bool,
        target_text_config: AutoConfig,
    ) -> SequentialProposer[Any, Any, Any, Any] | BlockProposer[Any, Any]:
        """Returns the proposer for ``module``, built from ``config``.

        Args:
            module: The constructed draft module.
            config: The config its registration finalized.
            speculative: The speculative config.
            takes_distributed_inputs: Whether the target's verify takes the
                distributed signature, as every DeepSeek-family target's
                does, so the proposer must too.
            target_text_config: The target's text config, whose logit and
                embedding scales a draft that projects through the
                target's head applies.
        """
        ...


class ConfigAwareDraftProposerFactory(
    Protocol[_ModuleT_contra, _ConfigT_contra]
):
    """Returns the proposer, reading the target's top-level config."""

    def __call__(
        self,
        module: _ModuleT_contra,
        config: _ConfigT_contra,
        *,
        speculative: SpeculativeConfig,
        takes_distributed_inputs: bool,
        target_text_config: AutoConfig,
        huggingface_config: AutoConfig,
    ) -> SequentialProposer[Any, Any, Any, Any] | BlockProposer[Any, Any]:
        """Returns what :class:`DraftProposerFactory` documents.

        Adds ``huggingface_config``, the target's top-level config.
        """
        ...


@dataclass(frozen=True)
class TargetHiddenStates:
    """The hidden states a draft reads off its target."""

    mode: ReturnHiddenStates
    """What the target returns."""
    layer_ids: tuple[int, ...] = ()
    """The target layers it captures, as MAX indices, for
    :attr:`~max.nn.legacy.transformer.ReturnHiddenStates.SELECTED_LAYERS`."""


def default_target_hidden_states(
    speculative: SpeculativeConfig, draft_config: object
) -> TargetHiddenStates:
    """Returns the target hidden states the method's own helpers select.

    A draft whose config names ``target_layer_ids`` reads those layers;
    any other reads the target's last normalized layer.
    """
    return TargetHiddenStates(
        mode=proposers.target_hidden_states(speculative, draft_config),
        layer_ids=proposers.capture_layers(speculative, draft_config),
    )


@runtime_checkable
class WritesContext(Protocol):
    """A draft module that writes its KV from its projected context."""

    def write_context(
        self, context: Tensor, input_row_offsets: Tensor, kv: object
    ) -> None:
        """Stores each layer's keys and values of ``context`` in ``kv``.

        Args:
            context: The projection of the joined taps, or the sum of its terms.
            input_row_offsets: Each sequence's start in ``context``.
            kv: The draft's cache inputs.
        """


class _Projection(ModuleV3[..., None]):
    """Holds a draft's projection under the draft's name for it."""

    def __init__(self, name: str, layer: Linear) -> None:
        super().__init__()
        setattr(self, name, layer)


class _ContextStage(ModuleV3[..., None]):
    """What one pipeline stage builds to write its share of a draft's context.

    The stage's taps give one term each, from their column blocks of the
    draft's projection. The last stage holds the whole draft.
    """

    def __init__(
        self, draft: object, projection: str, columns: tuple[int, ...]
    ) -> None:
        super().__init__()
        assert isinstance(draft, ModuleV3)
        draft.name_transparent = True
        self.draft = draft
        self.projection = projection
        self.columns = columns

    def terms(self, captures: Tensor) -> Tensor:
        """Returns the terms of the stage's taps, from their joined captures."""
        found: object = self.draft
        for name in (*self.projection.split("."), "weight"):
            found = getattr(found, name)
        assert isinstance(found, Tensor)
        weight = found
        width = int(weight.shape[0])
        if self.columns != tuple(range(int(weight.shape[1]) // width)):
            weight = F.concat(
                [weight[:, c * width : (c + 1) * width] for c in self.columns],
                axis=1,
            )
        return captures.to(weight.mapping) @ weight.T

    def write(
        self, context: Tensor, kv: object, input_row_offsets: Tensor
    ) -> None:
        """Writes the draft's KV from the running sum on the last stage."""
        assert isinstance(self.draft, WritesContext)
        self.draft.write_context(context, input_row_offsets, kv)


@dataclass(frozen=True)
class DraftRegistration(Generic[_ModuleT, _ConfigT]):
    """The construction and proposer contract of a draft.

    The config factory only finalizes configuration. The framework loads the
    checkpoint, constructs the registered module and drives it through its
    proposer with the method's driver. Other drafts retain their existing
    builders until migrated.
    """

    method: SpeculativeMethod
    configure: Callable[[ModelLoadContext, Mapping[str, WeightData]], _ConfigT]
    """Finalizes the draft's config from its checkpoint, before the module
    is constructed."""
    create_proposer: DraftProposerFactory[_ModuleT, _ConfigT] | None = None
    """The target adapter takes precedence, followed by
    ``create_config_aware_proposer``, ``create_proposer``, then the method's own."""
    target_hidden_states: Callable[
        [SpeculativeConfig, _ConfigT], TargetHiddenStates
    ] = default_target_hidden_states
    """Returns the hidden states the target returns for the draft, and the
    layers it captures for them."""
    shared_modules: tuple[Literal["embed_tokens", "lm_head"], ...] = ()
    optional_weights: frozenset[str] = frozenset()
    drafter_export: Callable[[ModelLoadContext, _ConfigT], object] | None = None
    """Describes what the graph bakes in of the draft, for an export's
    sidecar."""
    context_projection: str | None = None
    """The name of the draft module's projection without bias over the joined
    taps. ``None`` means that the draft writes no context on pipeline stages.
    A draft that sets it implements :class:`WritesContext`."""

    zeros_without_weights: bool = False
    """Whether a checkpoint that ships none of the draft's own weights loads
    a ModuleV3 draft as zeros, in each parameter's dtype and shape.

    The verify then rejects every draft, so the output is the target's. The
    draft names no checkpoint weights, so an export refuses it.
    """

    strict_weights: bool = True
    """Rejects unexpected owned checkpoint weights as well as missing ones.

    Missing required weights are always rejected. Shared target modules and
    absent optional weights remain valid. Set this to ``False`` only when
    the draft intentionally accepts unused checkpoint weights; those keys
    are logged as warnings instead.
    """

    pairs_with: Callable[[SupportedArchitecture], bool] | None = None
    """Whether the draft accepts a target. ``None`` accepts every target
    with a matching module API."""

    create_config_aware_proposer: (
        ConfigAwareDraftProposerFactory[_ModuleT, _ConfigT] | None
    ) = None
    """Returns the draft's proposer, given the target's top-level config
    beside its text config. Mutually exclusive with ``create_proposer``."""

    export_requires_checkpoint_width: bool = False
    """Whether the draft refuses any export width but its checkpoint's."""

    registered_only: bool = False
    """Whether only this registration serves the draft's method, which then
    sits in ``REGISTERED_DRAFT_METHODS``."""
    state_pool_dtype: DType | None = None
    """The recurrent-state pool dtype this pairing requires, knob aside.

    ``None`` leaves the model's own default. A pairing whose recurrence
    rounds to the pool at a call boundary names the dtype that keeps its
    state trajectory independent of the draft's chunking.
    """

    separate_checkpoint_drafter: bool = False
    """Whether the drafter ships as its own checkpoint, whose files an
    export records in its sidecar."""

    def __post_init__(self) -> None:
        """Refuses a registration that names two proposer factories.

        Raises:
            ValueError: If both ``create_proposer`` and
                ``create_config_aware_proposer`` are set.
        """
        if (
            self.create_proposer is not None
            and self.create_config_aware_proposer is not None
        ):
            raise ValueError(
                "DraftRegistration takes at most one proposer factory: "
                "set create_proposer or create_config_aware_proposer."
            )

    def bind_shared_modules(self, target: object, draft: object) -> None:
        """Aliases declared target modules onto the draft before tracing.

        Raises:
            ValueError: If either component lacks a declared module.
        """
        bindings: list[tuple[str, object]] = []
        for name in self.shared_modules:
            source = getattr(target, name, None)
            destination = getattr(draft, name, None)
            if not isinstance(
                source, (GraphApiModule, ModuleV3)
            ) or not isinstance(destination, (GraphApiModule, ModuleV3)):
                raise ValueError(
                    f"target and draft must expose shared module {name!r}"
                )
            bindings.append((name, source))
        for slot, source in bindings:
            setattr(draft, slot, source)


def _method_drafts(
    method: SpeculativeMethod | None,
) -> list[DraftRegistration[object, object]]:
    """Returns the drafts registered so far that serve ``method``."""
    if method is None:
        return []
    return [
        arch.draft
        for arch in ARCH_LOOKUP.architectures.values()
        if arch.draft is not None and arch.draft.method == method
    ]


def registered_draft(
    method: SpeculativeMethod | None,
) -> DraftRegistration[Any, Any] | None:
    """Returns the registered draft that serves ``method``, if any.

    Reads the architectures registered so far; several drafts may serve one
    method, and the first registered answers.
    """
    drafts = _method_drafts(method)
    return drafts[0] if drafts else None


def method_requires_checkpoint_width(
    method: SpeculativeMethod | None,
) -> bool:
    """Returns whether ``method`` has a checkpoint-width draft registered.

    A registry walk alone: no target architecture resolves, so no
    checkpoint read pays for it. Methods with no such registration cannot
    pair a checkpoint-width draft, whatever their target.
    """
    return any(
        draft.export_requires_checkpoint_width
        for draft in _method_drafts(method)
    )


def method_has_separate_checkpoint_drafter(
    method: SpeculativeMethod | None,
) -> bool:
    """Returns whether a draft registered for ``method`` has its own checkpoint.

    The method-level answer assumes its registrations agree on ownership.
    """
    return any(
        draft.separate_checkpoint_drafter for draft in _method_drafts(method)
    )


def method_state_pool_dtype(method: SpeculativeMethod | None) -> DType | None:
    """Returns the state-pool dtype the drafts serving ``method`` require.

    Raises:
        ValueError: If registrations disagree on the dtype.
    """
    dtypes = {draft.state_pool_dtype for draft in _method_drafts(method)}
    if len(dtypes) > 1:
        raise ValueError(
            f"The drafts registered for {method!r} disagree on the"
            f" state-pool dtype: {sorted(map(str, dtypes))}."
        )
    return next(iter(dtypes), None)


def _owned(
    registration: DraftRegistration[Any, Any],
    state_dict: Mapping[str, WeightData],
) -> dict[str, WeightData]:
    """Returns the checkpoint weights that the draft owns.

    They are all but those of the target's modules that it shares.
    """
    shared = tuple(f"{name}." for name in registration.shared_modules)
    return {
        name: value
        for name, value in state_dict.items()
        if not name.startswith(shared)
    }


def _zero_weights(module: ModuleV3[..., Any]) -> dict[str, WeightData]:
    """Returns zeros for each of ``module``'s parameters.

    Each takes its parameter's dtype and shape.
    """
    weights = {}
    for name, parameter in module.parameters:
        shape = [int(d) for d in parameter.shape]
        weights[name] = WeightData(
            Buffer.zeros(shape=shape, dtype=parameter.dtype),
            name,
            parameter.dtype,
            Shape(shape),
        )
    return weights


@dataclass
class RegisteredDraftBuilder:
    """Constructs a registered draft without a pipeline model.

    A graph-API draft loads its checkpoint as a registered decoder does. A
    ModuleV3 draft holds no weights: it compiles with those
    :meth:`checkpoint_weights` returns.
    """

    architecture: SupportedArchitecture
    _weights: dict[str, Any] = field(default_factory=dict, init=False)
    _zeros: bool = field(default=False, init=False)

    def build_module(
        self, context: ModelLoadContext
    ) -> tuple[GraphApiModule | ModuleV3[..., Any], object]:
        """Loads the draft checkpoint and constructs its registered module.

        Raises:
            ValueError: If the requested method differs from the
                registration, or the checkpoint lacks a weight the draft
                owns, or strict loading finds unexpected owned weights, or
                an export would take a draft of zeros.
        """
        registration = self.architecture.draft
        assert registration is not None
        pipeline_config = context.pipeline_config
        speculative = pipeline_config.speculative
        if (
            speculative is None
            or speculative.speculative_method != registration.method
        ):
            raise ValueError(
                f"{self.architecture.name} requires speculative method "
                f"{registration.method!r}"
            )
        state_dict, config = self._configured(context)
        mesh = None
        if not issubclass(
            self.architecture.modules[GraphRole.DRAFT], GraphApiModule
        ):
            assert context.kv_params is not None
            devices = [ref.to_device() for ref in context.kv_params.devices]
            mesh = device_mesh(
                devices, pipeline_config.model.data_parallel_degree
            )
        zeros = (
            mesh is not None
            and registration.zeros_without_weights
            and not _owned(registration, state_dict)
        )
        if zeros and pipeline_config.artifact_export:
            raise ValueError(
                f"Exporting {self.architecture.name} needs a checkpoint that"
                " ships its weights: an artifact names only a checkpoint's"
                " weights, so an engine can't rebuild a draft of zeros."
            )
        return self._construct(state_dict, config, mesh, zeros=zeros), config

    def _configured(
        self, context: ModelLoadContext
    ) -> tuple[Mapping[str, WeightData], object]:
        """Returns the draft checkpoint's state dict, and the config it gives."""
        registration = self.architecture.draft
        assert registration is not None
        pipeline_config = context.pipeline_config
        checkpoint = pipeline_config.draft_model or pipeline_config.model
        state_dict = parse_state_dict_from_weights(
            pipeline_config,
            context.weights,
            context.adapter,
            hf_config=checkpoint.huggingface_config,
            model_config=checkpoint,
        )
        return state_dict, registration.configure(context, state_dict)

    def _construct(
        self,
        state_dict: Mapping[str, WeightData],
        config: object,
        mesh: DeviceMesh | None,
        *,
        zeros: bool = False,
    ) -> GraphApiModule | ModuleV3[..., Any]:
        """Constructs the registered module and checks its own weights.

        With ``zeros``, a ModuleV3 module takes zeros for them.
        """
        registration = self.architecture.draft
        assert registration is not None
        module_cls = self.architecture.modules[GraphRole.DRAFT]
        shared = tuple(f"{name}." for name in registration.shared_modules)
        owned = _owned(registration, state_dict)
        module: GraphApiModule | ModuleV3[..., Any]
        if issubclass(module_cls, GraphApiModule):
            # validate_draft_state_dict checks what the draft owns: shared
            # weights load with the target.
            module = load_graph_api_module(
                module_cls, config, owned, strict=False
            )
            names = list(module.raw_state_dict())
        else:
            assert mesh is not None
            with F.lazy():
                module = construct_module(module_cls, config, mesh)
            names = [name for name, _ in module.parameters]
            if zeros:
                owned = _owned(registration, _zero_weights(module))
                _logger.warning(
                    "The checkpoint ships none of the %s draft's weights:"
                    " %d zero weights stand in, so the verify rejects its"
                    " drafts and the output is the target's.",
                    self.architecture.name,
                    len(owned),
                )
            self._weights = _cast_to_parameter_dtypes(module, owned)
            self._zeros = zeros
        if registration.strict_weights:
            unexpected = set(owned) - set(names)
            if unexpected:
                raise ValueError(
                    f"Draft state_dict has unexpected weights: {sorted(unexpected)}"
                )
        validate_draft_state_dict(
            (
                name
                for name in names
                if name not in registration.optional_weights
                or name in state_dict
            ),
            state_dict.keys() | owned.keys(),
            DraftAliases(always=shared),
        )
        return module

    def build_context_stage(
        self,
        context: ModelLoadContext,
        layers: range,
        is_last: bool,
        mesh: DeviceMesh,
    ) -> tuple[_ContextStage, tuple[int, ...]]:
        """Builds what a stage writes on ``mesh``, and the taps that it holds.

        The last stage builds the whole draft. Another stage keeps only the
        draft's projection. :meth:`checkpoint_weights` returns the weights.

        Raises:
            ValueError: If the projection carries a bias, which the stage's
                terms don't add.
        """
        registration = self.architecture.draft
        assert registration is not None
        projection = registration.context_projection
        assert projection is not None
        assert context.pipeline_config.draft_model is not None
        state_dict, config = self._configured(context)
        if f"{projection}.bias" in state_dict:
            raise ValueError(
                f"The {projection!r} projection carries a bias, which a"
                " stage's terms don't add"
            )
        taps = registration.target_hidden_states(
            SpeculativeConfig(speculative_method=registration.method), config
        ).layer_ids
        held = tuple(i for i in taps if i in layers)
        columns = tuple(taps.index(i) for i in held)
        draft: object
        if is_last:
            draft = self._construct(state_dict, config, mesh)
        else:
            name = f"{projection}.weight"
            weight = state_dict[name]
            with (
                F.lazy(),
                default_device(mesh),
                default_dtype(weight.dtype),
                declaring_parameters(),
            ):
                draft = _Projection(
                    projection,
                    Linear(
                        int(weight.shape[1]), int(weight.shape[0]), bias=False
                    ),
                )
            self._weights = _cast_to_parameter_dtypes(draft, {name: weight})
        return _ContextStage(draft, projection, columns), held

    def checkpoint_weights(
        self, context: ModelLoadContext, config: object
    ) -> dict[str, Any]:
        """Returns the weights a ModuleV3 draft compiles with.

        They are the checkpoint's, named as the module names them, without
        the shared ones its target holds.
        """
        del context, config
        weights, self._weights = self._weights, {}
        return weights

    def weight_entries(
        self, context: ModelLoadContext, config: object
    ) -> list[WeightEntry]:
        """Returns the entry that names the draft's weights.

        Empty unless its checkpoint loads through rules, which then name the
        draft's own weights and leave out those it shares with its target.
        Empty for a draft of zeros, whose checkpoint names none of them.
        """
        del config
        if self._zeros or not isinstance(context.adapter, WeightTransform):
            return []
        return [WeightEntry(CheckpointRole.DRAFT, context.adapter)]


def _context_draft_builder(
    pipeline_config: PipelineConfig,
) -> RegisteredDraftBuilder | None:
    """Returns a builder of the draft whose context a pipeline stage writes.

    Raises:
        ValueError: If the draft's config names no architecture, or if its
            registration writes no context on pipeline stages.
    """
    if not writes_draft_context(pipeline_config):
        return None
    draft = pipeline_config.draft_model
    assert draft is not None
    architectures = draft.huggingface_config.architectures
    if not architectures:
        raise ValueError(
            "The draft model's HuggingFace config names no architecture, so"
            " its context can't be written on pipeline stages."
        )
    name = architectures[0]
    arch = ARCH_LOOKUP.find(name, prefer_module_v3=True)
    if (
        arch is None
        or arch.draft is None
        or arch.draft.context_projection is None
    ):
        raise ValueError(
            f"The {name} draft doesn't write its context on pipeline stages."
        )
    return RegisteredDraftBuilder(arch)


def _first_leaf(params: CacheLeafParamInterface) -> KVCacheParams:
    """The first leaf of a KV params tree, which carries pool-wide fields."""
    while isinstance(params, MultiKVCacheParams):
        params = next(iter(params.children.values()))
    assert isinstance(params, KVCacheParams)
    return params


def draft_context_kv_params(
    pipeline_config: PipelineConfig, target: KVCacheParamInterface
) -> KVCacheParamInterface:
    """Returns the target's caches, then the draft's cache on the last stage."""
    builder = _context_draft_builder(pipeline_config)
    stage = pipeline_config.model.pipeline_stage
    if builder is None or stage is None or not stage.is_last:
        return target
    draft = pipeline_config.draft_model
    assert draft is not None
    config_cls = builder.architecture.config
    assert issubclass(config_cls, _ConstructsKVParams)
    return MultiKVCacheParams.from_params(
        {
            "target": target,
            "draft": config_cls.construct_kv_params(
                draft.huggingface_config,
                pipeline_config,
                list(target.devices),
                pipeline_config.model.kv_cache,
                _first_leaf(target).dtype,
            ),
        }
    )


@runtime_checkable
class _ConstructsKVParams(Protocol):
    """An architecture config that constructs its own cache."""

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParamInterface: ...


class _WritesDraftContext(ModuleV3DecoderPipelineModel):
    """Writes a registered draft's context on a decoder's pipeline stages."""

    @classmethod
    def draft_context_builder(
        cls, pipeline_config: PipelineConfig
    ) -> RegisteredDraftBuilder | None:
        """Returns a new builder of the draft whose context a stage writes."""
        return _context_draft_builder(pipeline_config)


@functools.cache
def draft_context_pipeline_model(
    target_cls: type[ModuleV3DecoderPipelineModel],
) -> type[ModuleV3DecoderPipelineModel]:
    """Returns a cached ``target_cls`` subclass that writes a draft's context.

    The subclass keeps the name of ``target_cls`` and pickles as the call that
    rebuilds it.
    """
    model = types.new_class(
        target_cls.__name__,
        (_WritesDraftContext, target_cls),
        exec_body=lambda namespace: namespace.update(
            __module__=target_cls.__module__,
            __qualname__=target_cls.__qualname__,
            _rebuild=(draft_context_pipeline_model, (target_cls,)),
        ),
    )
    assert issubclass(model, ModuleV3DecoderPipelineModel)
    return model


def draft_context_architecture(
    arch: SupportedArchitecture, pipeline_config: PipelineConfig
) -> SupportedArchitecture:
    """Returns the architecture that serves ``pipeline_config``'s stage.

    A registered decoder's stage that writes a draft's context gets
    :func:`draft_context_pipeline_model`. Any other config keeps ``arch``.
    """
    model = arch.pipeline_model
    if not (
        isinstance(model, type)
        and issubclass(model, ModuleV3DecoderPipelineModel)
        and writes_draft_context(pipeline_config)
    ):
        return arch
    return dataclasses.replace(
        arch, pipeline_model=draft_context_pipeline_model(model)
    )
