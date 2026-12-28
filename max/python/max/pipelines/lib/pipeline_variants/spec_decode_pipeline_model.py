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
"""Spec-decode pipeline models whose one graph runs the target and the draft.

:class:`SpecDecodePipelineModel` serves every pairing whose target and draft
are both registered architectures. Each builds its module with its own
pipeline model's
:meth:`~max.pipelines.lib.PipelineModel.build_module`, the
configured speculative method picks the proposer the draft runs through, and
a driver fuses the three into one graph. Neither pipeline model is
constructed, so nothing about how either compiles or executes reaches the
fused graph. A target and draft that build ModuleV3 modules fuse into one
ModuleV3 module, which compiles with ``Module.compile``.

``_UnifiedSpecDecodeModelMixin`` is what the per-pairing unified packages
share, until each moves onto :class:`SpecDecodePipelineModel`.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from max import tree
from max._artifact.vision import VisionMetadata
from max.driver import CPU, Buffer, Device, is_virtual_device_mode
from max.dtype import DType
from max.engine import CompiledModel, InferenceSession, Model
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
)
from max.graph import Module as GraphModule
from max.graph.weights import (
    Weights,
    WeightsAdapter,
    load_weights,
    weights_format,
)
from max.nn import Module as ModuleV3
from max.nn._graph_group import DebugOutputs, debug_outputs
from max.nn._graph_ops.sampling import LogitPenalties
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import (
    CacheLeafParamInterface,
    KVCacheInputs,
    KVCacheInputsPerDevice,
    KVCacheParamInterface,
    KVCacheParams,
    MultiKVCacheParams,
    RecurrentStateInputsPerDevice,
)
from max.nn.legacy.comm import Signals
from max.nn.legacy.comm.ep import EPCommInitializer
from max.nn.legacy.graph_groups import (
    DecoderGraphInputs,
    SpecDecodeOutputs,
    StageBoundary,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import (
    ImageMetadata,
    TextAndVisionContext,
    TextContext,
)
from max.pipelines.context.context_validators import validate_no_images
from max.pipelines.modeling.types import InputModality, RequestID
from max.pipelines.speculative import proposers, spec_adapters
from max.pipelines.speculative._tensor_compat import (
    as_graph_values,
    as_tensors,
)
from max.pipelines.speculative.block_driver import BlockDriver
from max.pipelines.speculative.config import (
    SpeculativeConfig,
    SpeculativeMethod,
)
from max.pipelines.speculative.driver import SequentialDriver
from max.pipelines.speculative.spec_adapters import (
    HISPARSE_INPUTS,
    STAGE_BOUNDARY,
)
from max.pipelines.speculative.spec_adapters.target_adapter import (
    ReplayBatching,
)
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeInputTypeSpec,
    spec_decode_outputs,
)
from max.profiler import traced
from max.tensor import Tensor
from max.tensor.compilation import CompiledCallable
from max.tensor.realization_context import current_realization_context
from max.tensor.sharding import DeviceMesh
from transformers import PreTrainedConfig

from ..arch_lookup import ARCH_LOOKUP, SupportedArchitecture
from ..graph_specs import (
    GraphRole,
    GraphSpec,
    compile_and_init_graphs,
    graph_callable,
    tp_signals,
)
from ..interfaces.arch_config import (
    ArchConfigWithVisionCache,
    TapLayers,
    served_tap_layers,
)
from ..interfaces.batch_processor import (
    BatchProcessorRuntime,
    UnifiedSpecDecodeBatchProcessor,
)
from ..interfaces.pipeline_model import (
    AlwaysSignalBuffersMixin,
    ModelInputs,
    ModelLoadContext,
    ModuleV3MultiGraphPipelineModelWithKVCache,
    ModuleV3PipelineModelWithKVCache,
    PipelineModel,
    PipelineModelWithKVCache,
    UnifiedEagleOutputs,
    UnifiedSpecDecodeInputs,
    WeightLoad,
    _cast_to_parameter_dtypes,
    compile_ep_init,
    init_ep_comm,
)
from ..memory_plan import MemoryPlan
from ..module_registration import (
    ModuleV3DecoderPipelineModel,
    RegisteredDecoderBuilder,
)
from ..pipeline_parallel import PipelinedModel
from ..pipeline_stage import PipelineStage
from ..registration_dfly import NoOwnKvDraftConfig
from ..registration_draft import (
    DraftRegistration,
    RegisteredDraftBuilder,
    _first_leaf,
    default_target_hidden_states,
)
from ..registration_runtime import (
    BatchContextLengths,
    ConstantInputs,
    ExpertParallelExchange,
    ExpertParallelInputs,
    initialize_static_inputs,
)
from ..shape_dispatch import StepLimits
from ..utils import CompilationTimer, start_checkpoint_prefetch
from ..vision_encoder_cache import (
    SupportsPooledVisionMetrics,
    SupportsVisionEncoding,
    VideoEncoderMetrics,
    VisionEncodeResult,
    VisionEncoderMetrics,
)
from ..weight_transform import (
    CheckpointRole,
    WeightEntry,
    WeightTransform,
    apply_weight_entries,
)

if TYPE_CHECKING:
    from ..config import KVCacheConfig, MAXModelConfig, PipelineConfig

__all__ = [
    "TARGET_KV",
    "SpecDecodeArchConfig",
    "SpecDecodePipelineModel",
    "SpecGraph",
    "_UnifiedSpecDecodeModelMixin",
    "build_spec_graph",
    "extra_output_count",
    "pairing_draft_architecture_name",
    "route_per_row_verify_layout_error",
    "route_verifies_per_row",
    "route_wires_head_score",
    "spec_decode_architecture",
    "spec_decode_module",
]

logger = logging.getLogger("max.pipelines")

TARGET_KV = "target"
"""The key a spec decoding KV tree holds the target's caches under. A draft
with caches of its own holds them beside it, under ``draft``."""


def extra_output_count(pipeline_config: PipelineConfig) -> int:
    """Counts the outputs the graph emits before the distributions.

    A per-row verify adds ``next_draft_scores`` and ``verify_lengths``
    (``spec_decode_outputs`` names both); skipping them keeps the
    distribution probe from reading the scores' trailing ``K`` as a
    vocabulary.
    """
    speculative = pipeline_config.speculative
    if speculative is None:
        return 0
    return 2 * int(speculative.per_row_verify)


class _UnifiedSpecDecodeModelMixin:
    """Shared execute / _next_seed for unified spec-decode models."""

    # Provided by the concrete PipelineModel this mixin is combined with.
    model: Model
    devices: list[Device]
    pipeline_config: PipelineConfig

    # Dflash-style block drafters derive the draft width from the draft
    # checkpoint at model construction and expose it here instead of
    # rewriting SpeculativeConfig; None means the config already carries
    # the value.
    resolved_num_speculative_tokens: int | None = None

    @property
    def _spec_decode_model(self) -> Model:
        # self.model by default; Kimi wrappers override to self.language_model.
        return self.model

    @property
    def sampled_draft_vocab_size(self) -> int | None:
        """The vocabulary the draft's proposal distributions span.

        ``None`` when the compiled graph drafts by argmax. The vocabulary
        is read off the graph's ``next_draft_probs_full`` output, past the
        per-row verify's outputs, so the pipeline binds
        ``draft_probs_full`` exactly when the graph declares it.
        """
        outputs = self._spec_decode_model.output_metadata
        skip = extra_output_count(self.pipeline_config)
        # One distribution, or one per data-parallel replica.
        if len(outputs) < 4 + skip:
            return None
        shape = outputs[3 + skip].shape
        assert shape is not None and isinstance(shape[-1], int), (
            f"next_draft_probs_full needs a static vocab dim, got {shape}"
        )
        return shape[-1]

    @property
    def num_draft_distributions(self) -> int:
        """Distribution outputs: 0 (argmax), 1, or one per replica."""
        return max(
            0,
            len(self._spec_decode_model.output_metadata)
            - 3
            - extra_output_count(self.pipeline_config),
        )

    @property
    def next_draft_tokens_dtype(self) -> DType:
        """The dtype the compiled graph emits ``next_draft_tokens`` at."""
        return self._spec_decode_model.output_metadata[2].dtype

    def execute(self, model_inputs: ModelInputs) -> UnifiedEagleOutputs:
        model_outputs = self._spec_decode_model.execute(*model_inputs.buffers)
        return UnifiedEagleOutputs.from_buffers(
            model_outputs, skip=extra_output_count(self.pipeline_config)
        )

    def _next_seed(self) -> Buffer:
        self._seed_counter = getattr(self, "_seed_counter", 0) + 1
        return Buffer.from_numpy(
            np.array([self._seed_counter], dtype=np.uint64)
        ).to(self.devices[0])


def _registered_decoder(arch: SupportedArchitecture) -> bool:
    """Returns whether ``arch`` registers a ModuleV3 ``DECODER``."""
    model = arch.pipeline_model
    return model is not None and issubclass(model, ModuleV3DecoderPipelineModel)


def _builds_module(
    arch: SupportedArchitecture, role: GraphRole = GraphRole.DECODER
) -> bool:
    """Returns whether ``arch`` supplies a module for the requested role.

    A registered draft declares its factory. A registered ModuleV3 decoder
    is built by the framework, wherever spec decoding holds a call under its
    architecture's own name. Legacy components implement ``build_module`` on
    their pipeline model or draft config class.

    This is what tells a pairing that runs through the unified model from
    one that still runs its own spec-decode package. An inherited
    ``build_module`` doesn't count: a subclass may build a different module,
    and a legacy spec-decode model can subclass its target's pipeline model.
    """
    if role == GraphRole.DRAFT and arch.draft is not None:
        return True
    if role == GraphRole.DECODER and _registered_decoder(arch):
        return spec_adapters.has_adapter(_adapter_arch(arch.name, arch))
    builder = _module_builder(arch, role)
    return (
        arch.pipeline_model is None or issubclass(builder, PipelineModel)
    ) and ("build_module" in vars(builder))


def _k3_variant_mismatches_draft(
    arch_name: str, draft_arch: str | None
) -> bool:
    """Returns whether a Kimi K3 variant cannot pair with ``draft_arch``.

    The ModuleV3 K3 target pairs with the ``K3DSparkModel`` drafter alone.
    """
    if draft_arch is None:
        return False
    if arch_name == "KimiK3ForConditionalGeneration_ModuleV3":
        return draft_arch != "K3DSparkModel"
    return False


def _target_architecture(
    name: str, prefer_module_v3: bool = False, draft_arch: str | None = None
) -> SupportedArchitecture | None:
    """Returns the variant of the named target that builds its module.

    That is the one a lookup with ``prefer_module_v3`` finds, or else its
    other variant, as a lookup falls back to the only variant registered:
    Nemotron-H builds its module only as ModuleV3.
    """
    for prefer in (prefer_module_v3, not prefer_module_v3):
        arch = ARCH_LOOKUP.find(name, prefer_module_v3=prefer)
        if arch is not None and arch.pipeline_model is not None:
            if _k3_variant_mismatches_draft(arch.name, draft_arch):
                continue
            if _builds_module(arch):
                return arch
    return None


def _builds_modulev3(arch: SupportedArchitecture) -> bool:
    """Returns whether ``arch``'s pipeline model builds a ModuleV3 module."""
    return issubclass(
        _pipeline_model(arch),
        (
            ModuleV3PipelineModelWithKVCache,
            ModuleV3MultiGraphPipelineModelWithKVCache,
        ),
    )


_EPStarted = tuple[
    EPConfig,
    ExpertParallelExchange | None,
    dict[str, CompiledCallable[..., Any]],
]


def _start_graph_api_ep(
    session: InferenceSession, ep_config: EPConfig, mesh: DeviceMesh
) -> _EPStarted:
    """Starts a graph-API target's exchange.

    It sets ``ep_config``'s node ID in place.
    """
    del mesh
    if is_virtual_device_mode():
        # An export still records the init graph, which nothing can run.
        _, modules = compile_ep_init(session, ep_config, EPCommInitializer)
        return ep_config, None, modules
    initializer, modules = init_ep_comm(session, ep_config, EPCommInitializer)
    return initializer.config, initializer, modules


_EP_STARTS: dict[
    bool, Callable[[InferenceSession, EPConfig, DeviceMesh], _EPStarted]
] = {
    True: ExpertParallelInputs().initialize,
    False: _start_graph_api_ep,
}
"""Starts the exchange, keyed by whether the target builds a ModuleV3
module (:func:`_builds_modulev3`)."""


def pairing_draft_architecture_name(
    target: SupportedArchitecture, method: str, draft_arch: str | None
) -> str | None:
    """Selects the draft architecture name for a target and method.

    Args:
        target: The selected target variant.
        method: The speculative decoding method.
        draft_arch: The architecture named by a separate draft checkpoint, if any.

    Returns:
        The explicit name, the target's default for the method, or ``None``
        if neither is available.
    """
    return draft_arch or target.checkpoint_drafts.get(method)


def _draft_architecture(
    target: SupportedArchitecture, method: str, draft_arch: str
) -> SupportedArchitecture | None:
    """Returns the registered architecture of a target's draft.

    A ModuleV3 target takes its draft's ModuleV3 variant, where it has one.
    """
    return ARCH_LOOKUP.find(
        target.draft_architecture(method, draft_arch),
        prefer_module_v3=_builds_modulev3(target),
    )


def _takes_images(target: SupportedArchitecture) -> bool:
    """Returns whether a pairing of ``target`` takes images.

    It does when the target takes images and can encode them for the
    pairing: it builds its vision graph, as its registration's ``VISION``
    module or through its own pipeline model's vision hooks, and its
    batching binds the compiled graph. A hook the pipeline model inherits
    doesn't count, as for :func:`_builds_module`. A ModuleV3 target encodes
    only through the vision cache. The draft has no say: the fused graph
    passes the image rows to the target alone.
    """
    model = target.pipeline_model
    if model is None:
        return False
    if issubclass(model, ModuleV3DecoderPipelineModel):
        builds_vision = model.vision_cls is not None
    else:
        hooks = vars(model)
        builds_vision = "build_vision_spec" in hooks or (
            "build_vision_graph" in hooks
        )
    if not builds_vision or InputModality.IMAGE not in target.input_modalities:
        return False
    batching = _batching(target)
    if _builds_modulev3(target) and not issubclass(
        batching, SupportsVisionEncoding
    ):
        return False
    return hasattr(batching, "bind_vision_encoder")


def _batching(arch: SupportedArchitecture) -> type[Any]:
    """Returns the batch processor ``arch``'s pipeline model batches with."""
    batching = arch.batching or _pipeline_model(arch).batch_processor_cls
    assert batching is not None
    return batching


def _encodes_in_batching(target: SupportedArchitecture) -> bool:
    """Returns whether a pairing's target encodes images in its batching.

    It does so in its own batch processor rather than through the pipeline's
    vision cache, and that batch processor then prepares each batch of the
    pairing.
    """
    return _takes_images(target) and not issubclass(
        _batching(target), SupportsVisionEncoding
    )


def _missing_draft_error(method: SpeculativeMethod, target: str) -> ValueError:
    # The flag that names the draft differs per surface, so the message
    # names the checkpoint, not the flag.
    return ValueError(
        f"Speculative method {method!r} requires a draft model checkpoint"
        f" for target {target}."
    )


def _draft_method_mismatch_error(
    draft_name: str, registered: SpeculativeMethod, requested: SpeculativeMethod
) -> ValueError:
    return ValueError(
        f"Draft {draft_name} is registered for {registered!r},"
        f" but you requested {requested!r}."
    )


def _unsupported_target_error(
    method: SpeculativeMethod, target: str
) -> ValueError:
    return ValueError(
        f"Target {target} does not build a fused module for {method!r}."
    )


def spec_decode_architecture(
    target: str,
    method: SpeculativeMethod | None,
    draft_arch: str | None,
    prefer_module_v3: bool = False,
) -> SupportedArchitecture | None:
    """Returns the fused architecture for a target and draft, if they pair.

    Pairing requires a proposer for the method, compatible module builders
    and a target the draft registration accepts. With no explicit draft, the
    target checkpoint's draft for the method is used, if present.
    Methods in
    :data:`~max.pipelines.speculative.proposers.REGISTERED_DRAFT_METHODS`
    require a serving target that can pair and a checkpoint that builds a
    draft module. Such a checkpoint pairs only under its registered method.
    Other methods without a draft return ``None`` to the legacy override chain.

    The fused architecture is the target's own, changed only where the
    unified graph differs: it takes images only where its target encodes
    them for a pairing, and refuses them otherwise, sizes one KV tree for the
    target and the draft, and uses the draft's width resolver when supplied.
    It counts both architectures' weights and runs on multiple devices only
    when both architectures support them. The draft determines whether the
    fused graph supports device graph capture. A target that
    checkpoints a recurrent state serves with prefix caching off: the state
    checkpoints only at a page boundary, which a step's accepted drafts move
    past. A target that builds a ModuleV3 module pairs with a ModuleV3 draft
    in one compiled module, which ``prefer_module_v3`` prefers where the
    target builds both, and takes images only through the vision cache. A
    batch's resident context is capped where either architecture requires
    it.

    Raises:
        ValueError: If a required draft or fused target is unavailable, the
            draft and target are incompatible, or the requested and registered
            methods differ while either requires a registered draft.
    """
    if (
        method is None
        or method not in proposers.SEQUENTIAL_METHODS | proposers.BLOCK_METHODS
    ):
        return None
    requires_registered_draft = method in proposers.REGISTERED_DRAFT_METHODS
    base = _target_architecture(target, prefer_module_v3, draft_arch)
    can_build_pair = base is not None
    if base is None:
        # A missing verify adapter must not hide an incompatible draft.
        selected = ARCH_LOOKUP.find(target, prefer_module_v3=prefer_module_v3)
        if selected is not None and _registered_decoder(selected):
            base = selected
    # A registered decoder pairs only as the variant serving selects: its
    # graph-API twin keeps its own speculative architectures until it pairs
    # too.
    elif _registered_decoder(base) and base is not ARCH_LOOKUP.find(
        target, prefer_module_v3=prefer_module_v3
    ):
        base = None
    if base is None:
        if requires_registered_draft:
            if draft_arch is None:
                raise _missing_draft_error(method, target)
            raise _unsupported_target_error(method, target)
        if draft_arch is not None:
            draft = ARCH_LOOKUP.find(draft_arch)
            if (
                draft is not None
                and draft.draft is not None
                and draft.draft.method in proposers.REGISTERED_DRAFT_METHODS
            ):
                raise _draft_method_mismatch_error(
                    draft.name, draft.draft.method, method
                )
        return None
    draft_arch = pairing_draft_architecture_name(base, method, draft_arch)
    if draft_arch is None:
        if requires_registered_draft:
            raise _missing_draft_error(method, base.name)
        return None
    draft = _draft_architecture(base, method, draft_arch)
    if draft is None or not _builds_module(draft, GraphRole.DRAFT):
        if requires_registered_draft:
            raise ValueError(
                f"Draft {draft_arch!r} is not a draft model for method"
                f" {method!r}."
            )
        return None
    if requires_registered_draft and draft.draft is None:
        raise ValueError(
            f"Draft {draft.name} is not registered for method {method!r}."
        )
    if draft.draft is not None and draft.draft.method != method:
        if (
            requires_registered_draft
            or draft.draft.method in proposers.REGISTERED_DRAFT_METHODS
        ):
            raise _draft_method_mismatch_error(
                draft.name, draft.draft.method, method
            )
        return None
    modulev3 = _builds_modulev3(base)
    if isinstance(draft.draft, DraftRegistration):
        draft_modulev3 = issubclass(draft.modules[GraphRole.DRAFT], ModuleV3)
        if draft_modulev3 != modulev3:
            if not can_build_pair:
                if requires_registered_draft:
                    raise _unsupported_target_error(method, target)
                return None
            if draft.draft.pairs_with is None:
                # A registration that names its targets reports the
                # mismatch; the rest fall back to the legacy chain.
                return None
            api = "ModuleV3" if draft_modulev3 else "graph-API"
            raise ValueError(
                f"Draft {draft.name} cannot pair with target variant"
                f" {base.name}. Select a {api} target."
            )
        if draft.draft.pairs_with is not None and not draft.draft.pairs_with(
            base
        ):
            raise ValueError(
                f"Draft {draft.name} does not pair with target {base.name}. "
                "Select a target the draft registration accepts."
            )
    if not can_build_pair:
        if requires_registered_draft:
            raise _unsupported_target_error(method, target)
        return None
    vision = _takes_images(base)
    # A target that encodes its images in its own batching reserves no
    # vision cache.
    vision_cache = vision and not _encodes_in_batching(base)
    return replace(
        base,
        name=f"{base.name}+{method}",
        pipeline_model=(
            _SpecDecodeModuleV3VisionCachePipelineModel
            if modulev3 and vision_cache
            else _SpecDecodeModuleV3PipelineModel
            if modulev3
            else _SpecDecodeVisionCachePipelineModel
            if vision_cache
            else _SpecDecodeVisionPipelineModel
            if vision
            else SpecDecodePipelineModel
        ),
        batching=_BatchProcessor,
        supports_device_graph_capture=draft.supports_device_graph_capture,
        # Recurrent ModuleV3 targets keep prefix caching on, as their fused
        # pairings did, unless they opt out.
        # TODO(MXSERV-698): Check that their checkpoints land at the accepted
        # depth, or turn it off here too.
        required_arguments=(
            {**base.required_arguments, "enable_prefix_caching": False}
            if base.checkpoints_recurrent_state
            and (not modulev3 or not base.prefix_caching_under_spec)
            else base.required_arguments
        ),
        config=(
            _SpecDecodeVisionArchConfig
            if vision_cache
            else SpecDecodeArchConfig
        ),
        requires_max_batch_context_length=(
            base.requires_max_batch_context_length
            or draft.requires_max_batch_context_length
        ),
        context_type=base.context_type if vision else TextContext,
        input_modalities=(
            base.input_modalities if vision else {InputModality.TEXT}
        ),
        # A text-only pairing of an image-taking target keeps its vision
        # tokenizer, so an image request would reach the fused graph with no
        # image rows. Refusing the images at admission fails that request
        # alone.
        context_validators=(
            [*base.context_validators, validate_no_images]
            if not vision and InputModality.IMAGE in base.input_modalities
            else base.context_validators
        ),
        multi_gpu_supported=(
            base.multi_gpu_supported and draft.multi_gpu_supported
        ),
        checkpoint_draft_width=draft.checkpoint_draft_width,
        # The block driver commits per row, so a prefill row riding a decode
        # batch commits its whole chunk.
        supports_spec_decode_mixed_batches=(
            method in proposers.BLOCK_METHODS
            and base.supports_spec_decode_mixed_batches
        ),
    )


@dataclass(frozen=True)
class _Pairing:
    """The target and draft architectures a resolved config pairs."""

    target_arch: str
    target: SupportedArchitecture
    draft: SupportedArchitecture

    @classmethod
    def from_pipeline_config(cls, pipeline_config: PipelineConfig) -> _Pairing:
        target_arch = pipeline_config.models.main_architecture_name
        speculative = pipeline_config.speculative
        draft_model = pipeline_config.draft_model
        assert speculative is not None
        method = speculative.speculative_method
        assert method is not None
        draft_arch = (
            draft_model.huggingface_config.architectures[0]
            if draft_model is not None
            else None
        )
        target = _target_architecture(
            target_arch, pipeline_config.runtime.prefer_module_v3, draft_arch
        )
        assert target is not None
        draft_arch = pairing_draft_architecture_name(target, method, draft_arch)
        assert draft_arch is not None
        draft = _draft_architecture(target, method, draft_arch)
        assert draft is not None
        return cls(target_arch, target, draft)

    @property
    def host_token_domain(self) -> bool:
        """Whether the fused graph takes its tokens on the host.

        The target's adapter declares it. Sampling parameters go with them.
        """
        return spec_adapters.host_token_domain(self.adapter_arch)

    @property
    def adapter_arch(self) -> str:
        """The name spec decoding finds the target's call under."""
        return _adapter_arch(self.target_arch, self.target)


def _adapter_arch(target_arch: str, target: SupportedArchitecture) -> str:
    """Returns the name spec decoding finds the target's call under.

    A ModuleV3 target's is its variant's name, since its module calls
    unlike its graph twin's. A registered decoder whose class has a call of
    its own is found by the class's name: architectures of one name can
    register different decoders.
    """
    if not _builds_modulev3(target):
        return target_arch
    decoder = target.modules.get(GraphRole.DECODER)
    if decoder is not None and spec_adapters.has_adapter(decoder.__name__):
        return decoder.__name__
    return target.name


def _route_adapter_arch(
    target_arch: str, draft_arch: str | None, *, prefer_module_v3: bool
) -> str:
    """Resolves the adapter name before the export builds the pipeline."""
    target = _target_architecture(target_arch, prefer_module_v3, draft_arch)
    return target_arch if target is None else _adapter_arch(target_arch, target)


def route_verifies_per_row(
    target_arch: str,
    method: str,
    *,
    prefer_module_v3: bool,
    draft_arch: str | None = None,
    data_parallel_degree: int = 1,
    hisparse: bool = False,
    decode_context_parallel_degree: int = 1,
    n_devices: int = 1,
) -> bool:
    """Returns whether the route an export resolves verifies per row.

    It answers before the pipeline is built, from the target variant the
    build would pick; a target with no buildable variant wires none. The
    layout arguments are the export's, and an adapter with no layout rule
    serves every layout its method does.
    """
    return spec_adapters.verifies_per_row(
        _route_adapter_arch(
            target_arch, draft_arch, prefer_module_v3=prefer_module_v3
        ),
        method,
        data_parallel_degree=data_parallel_degree,
        hisparse=hisparse,
        decode_context_parallel_degree=decode_context_parallel_degree,
        n_devices=n_devices,
    )


def route_per_row_verify_layout_error(
    target_arch: str,
    method: str,
    *,
    prefer_module_v3: bool,
    draft_arch: str | None = None,
    data_parallel_degree: int,
    hisparse: bool,
    decode_context_parallel_degree: int,
    n_devices: int,
) -> str | None:
    """Returns why the route's layout cannot serve a per-row verify.

    It answers before the pipeline is built, from the target variant the
    build would pick; a route with no adapter, or whose adapter declares
    no layout rule, serves every layout. The answer comes from the
    method's own adapter, not the trunk's.
    """
    return spec_adapters.per_row_verify_layout_error(
        _route_adapter_arch(
            target_arch, draft_arch, prefer_module_v3=prefer_module_v3
        ),
        method,
        data_parallel_degree=data_parallel_degree,
        hisparse=hisparse,
        decode_context_parallel_degree=decode_context_parallel_degree,
        n_devices=n_devices,
    )


def route_wires_head_score(
    target_arch: str, method: str, *, prefer_module_v3: bool
) -> bool:
    """Returns whether the route an export resolves wires a confidence head.

    It answers before the pipeline is built, from the target variant the
    build would pick; a target with no buildable variant wires none.
    """
    target = _target_architecture(target_arch, prefer_module_v3)
    return target is not None and spec_adapters.wires_head_score(
        _adapter_arch(target_arch, target), method
    )


def _takes_distributed_inputs(*parts: object) -> bool:
    """Returns whether the verify or proposer reads the distributed inputs."""
    return any(getattr(p, "takes_distributed_inputs", False) for p in parts)


def _graph_name(pairing: _Pairing, method: str) -> str:
    """Returns the fused graph's name.

    A target whose engine finds its graph by name keeps that name, under the
    draft's architecture where two drafts of one method differ, or under the
    method.
    """
    names = pairing.target.spec_decode_graph_names
    return names.get(pairing.draft.name) or names.get(
        method, f"unified_{method}"
    )


def _draft_checkpoint(pipeline_config: PipelineConfig) -> MAXModelConfig:
    """Returns the draft's own checkpoint, or the target's that ships it."""
    return pipeline_config.draft_model or pipeline_config.model


def _pipeline_model(
    arch: SupportedArchitecture,
) -> type[PipelineModel[Any]]:
    model = arch.pipeline_model
    assert model is not None and issubclass(model, PipelineModel)
    return model


def _module_builder(
    arch: SupportedArchitecture, role: GraphRole = GraphRole.DECODER
) -> Any:
    """Returns what builds ``arch``'s requested module role.

    Registered drafts and ModuleV3 decoders use the shared builders. Legacy
    components use their pipeline model, or their config class for a draft
    that has none.
    """
    if role == GraphRole.DRAFT and arch.draft is not None:
        return RegisteredDraftBuilder(arch)
    if role == GraphRole.DECODER and _registered_decoder(arch):
        model = arch.pipeline_model
        assert model is not None and issubclass(
            model, ModuleV3DecoderPipelineModel
        )
        return RegisteredDecoderBuilder(model)
    return arch.pipeline_model or arch.config


def _weight_entries(
    builder: Any, context: ModelLoadContext, config: Any
) -> list[WeightEntry]:
    """Returns the entries that name ``builder``'s module's weights.

    Empty for a builder whose naming isn't rules yet.
    """
    weight_entries = getattr(builder, "weight_entries", None)
    return [] if weight_entries is None else weight_entries(context, config)


def _names_draft_weights(
    pipeline_config: PipelineConfig, draft: SupportedArchitecture
) -> bool:
    """Returns whether the draft's builder names its module's weights.

    It answers before the draft is built, as :func:`_weight_entries` would
    after. A registered draft names them when its checkpoint loads through
    rules, and a legacy draft when its builder implements ``weight_entries``.
    """
    if draft.draft is not None:
        adapter = draft.artifact_adapter(
            _draft_checkpoint(pipeline_config).huggingface_config
        )
        return isinstance(adapter, WeightTransform)
    return hasattr(_module_builder(draft, GraphRole.DRAFT), "weight_entries")


def _config_cls(arch: SupportedArchitecture) -> type[Any]:
    """Returns the arch config class ``arch`` builds its module from."""
    if arch.pipeline_model is None:
        return arch.config
    config_cls = _pipeline_model(arch).model_config_cls
    assert config_cls is not None
    return config_cls


def _draft_width(pipeline_config: PipelineConfig) -> int:
    assert pipeline_config.speculative is not None
    return pipeline_config.speculative.draft_width


def _with_num_draft_tokens(
    params: CacheLeafParamInterface, num_draft_tokens: int
) -> CacheLeafParamInterface:
    """Stamps ``num_draft_tokens`` on every attention leaf of a KV params tree.

    A recurrent state has no draft slots.
    """
    if isinstance(params, KVCacheParams):
        return replace(params, num_draft_tokens=num_draft_tokens)
    if not isinstance(params, MultiKVCacheParams):
        return params
    return MultiKVCacheParams.from_params(
        {
            name: _with_num_draft_tokens(child, num_draft_tokens)
            for name, child in params.children.items()
        }
    )


def _replayed_windows(
    params: CacheLeafParamInterface,
) -> CacheLeafParamInterface:
    """Marks every window cache of a draft's KV params tree replayed.

    See :attr:`~max.nn.kv_cache.cache_params.KVCacheParams.replayed_window`.
    """
    if isinstance(params, KVCacheParams):
        if params.window_size is None or params.request_private:
            return params
        return replace(params, replayed_window=True)
    if not isinstance(params, MultiKVCacheParams):
        return params
    return MultiKVCacheParams.from_params(
        {
            name: _replayed_windows(child)
            for name, child in params.children.items()
        }
    )


def _kv_tree(
    pipeline_config: PipelineConfig,
    pairing: _Pairing,
    target_kv: CacheLeafParamInterface,
) -> MultiKVCacheParams:
    """Returns the KV tree the target and the draft share.

    The draft's params are its own config's, on the target's devices, page
    size and cache dtype, which the shared pool requires. A draft whose
    config has none reads and writes the target's leaves, so the tree has
    no draft child. A block draft writes its KV at a position from the
    target's state there and reads its window only from the prompt end on,
    so an artifact records its window caches replayed; MAX Serve's KV
    manager shares every window.
    """
    pool = _first_leaf(target_kv)
    config_cls = _config_cls(pairing.draft)
    draft_kv = (
        None
        if issubclass(config_cls, NoOwnKvDraftConfig)
        else config_cls.construct_kv_params(
            _draft_checkpoint(pipeline_config).huggingface_config,
            pipeline_config,
            list(pool.devices),
            # Only the target's latent offloads to a HiSparse host mirror; the
            # draft's cache stays resident.
            pipeline_config.model.kv_cache.model_copy(
                update={
                    "kv_cache_page_size": pool.page_size,
                    "hisparse_offload": False,
                }
            ),
            pool.dtype,
        )
    )
    # Every leaf is stamped with the draft width; the pool adds a block
    # draft's extra slot itself. A draft whose block outgrows the width it
    # verifies stamps its own leaf with the wider count it writes.
    width = _draft_width(pipeline_config)
    if draft_kv is None:
        return MultiKVCacheParams.from_params(
            {TARGET_KV: _with_num_draft_tokens(target_kv, width)}
        )
    width = max(width, _first_leaf(draft_kv).num_draft_tokens)
    speculative = pipeline_config.speculative
    assert speculative is not None
    if pipeline_config.artifact_export and speculative.is_block_draft():
        draft_kv = _replayed_windows(draft_kv)
    return MultiKVCacheParams.from_params(
        {
            TARGET_KV: _with_num_draft_tokens(target_kv, width),
            "draft": _with_num_draft_tokens(draft_kv, width),
        }
    )


def _check_pairing(
    speculative: SpeculativeConfig,
    draft_config: Any,
    target_config: Any,
    layers: Sequence[int] | None = None,
) -> None:
    """Raises if the draft can't run beside the target.

    A draft embeds the target's tokens and drafts in the target's hidden
    space. A block draft also reads the target layers its config names, off
    a target as deep as the one it was trained against when its config says,
    and fills its block with a mask token from the target's vocabulary. A
    draft that embeds and projects only through its target's has no
    vocabulary of its own to check.

    Args:
        speculative: The speculative config.
        draft_config: The config the draft's pipeline model built it from.
        target_config: The target's HuggingFace text config.
        layers: The target layers the draft reads, which default to those
            its config names.
    """
    method = speculative.speculative_method
    num_layers = target_config.num_hidden_layers
    if layers is None:
        layers = proposers.capture_layers(speculative, draft_config)
    if any(not 0 <= i < num_layers for i in layers):
        raise ValueError(
            f"The {method} draft's target_layer_ids must index the target's"
            f" layers, [0, {num_layers}). Got {list(layers)}."
        )
    # The tap ids stay in range whenever the target is deep enough, so a
    # draft trained on another depth would read the same indices off a
    # different residual stream.
    trained_on = getattr(draft_config, "num_target_layers", None)
    if trained_on is not None and trained_on != num_layers:
        raise ValueError(
            f"The {method} draft was trained against a target of"
            f" {trained_on} layers, but this target has {num_layers}."
        )
    if draft_config.hidden_size != target_config.hidden_size:
        raise ValueError(
            f"The {method} draft's hidden_size must match the target's. Got"
            f" draft={draft_config.hidden_size}"
            f" target={target_config.hidden_size}."
        )
    vocab_size = target_config.vocab_size
    draft_vocab_size = getattr(draft_config, "vocab_size", vocab_size)
    if draft_vocab_size != vocab_size:
        raise ValueError(
            f"The {method} draft's vocab_size must match the target's. Got"
            f" draft={draft_vocab_size} target={vocab_size}."
        )
    if speculative.is_block_draft() and not (
        0 <= draft_config.mask_token_id < vocab_size
    ):
        raise ValueError(
            f"The {method} draft's mask_token_id must be in [0, {vocab_size})."
            f" Got {draft_config.mask_token_id}."
        )


def _pairing_stage_error(pipeline_config: PipelineConfig) -> str | None:
    """Returns why the configured pairing can't speculate on a pipeline stage.

    Returns ``None`` if it can. Its target must build stages, and its target
    adapter must verify from a previous stage's hidden states with a draft
    that reads only what the last stage holds. No stage binds a text
    watermark's inputs.
    """
    pairing = _Pairing.from_pipeline_config(pipeline_config)
    speculative = pipeline_config.speculative
    assert speculative is not None
    method = speculative.speculative_method
    assert method is not None
    if speculative.watermark:
        return (
            "A watermarked fused graph does not speculate on a pipeline stage"
        )
    if issubclass(
        _pipeline_model(pairing.target), PipelinedModel
    ) and spec_adapters.speculates_on_last_stage(pairing.adapter_arch, method):
        return None
    return (
        f"A {pairing.target_arch} target does not speculate with {method} on"
        " a pipeline stage"
    )


def _stage_error(pipeline_config: PipelineConfig) -> str | None:
    """Returns why the fused graph can't build its config's pipeline stage.

    Returns ``None`` if it can, or if the config builds the whole model. The
    draft reads what only the last stage holds, and the previous stage
    hands on the merged window's hidden states, so only the last of two or
    more stages speculates.
    """
    stage = pipeline_config.model.pipeline_stage
    if stage is None:
        return None
    if stage.is_first or not stage.is_last:
        return (
            "A fused speculative graph builds only the last of two or more"
            f" pipeline stages, not stage {stage.index} of {stage.num_stages}"
        )
    return _pairing_stage_error(pipeline_config)


def _stage_boundary_input_types(
    stage: PipelineStage | None,
) -> list[TensorType]:
    """Returns a later pipeline stage's boundary inputs.

    They are the hidden states the previous stage returns, which cover the
    merged verify window: earlier stages compute a row's drafts as tokens. The
    previous stage traced them over its own tokens' dim, so they take the dim
    the merge gives the window here.
    """
    if stage is None or stage.boundary_types is None:
        return []
    return [
        TensorType(leaf.dtype, ["merged_seq_len", *leaf.shape[1:]], leaf.device)
        for leaf in tree.leaves(stage.boundary_types)
    ]


@dataclass(kw_only=True)
class SpecDecodeArchConfig:
    """The target config and the KV tree the target and draft share.

    This is the arch config the KV cache and batch processor read, so the KV
    params it reports cover the draft as well as the target.
    """

    target: Any
    draft_architecture: SupportedArchitecture
    kv_params: MultiKVCacheParams
    input_spec: SpecDecodeInputTypeSpec | None = None
    """The graph's signature, set once the graph is built."""

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> SpecDecodeArchConfig:
        """Builds the target config and the KV tree it shares with the draft."""
        del model_config
        pairing = _Pairing.from_pipeline_config(pipeline_config)
        target = _config_cls(pairing.target).initialize(
            pipeline_config, max_seq_len=max_seq_len
        )
        return cls(
            target=target,
            draft_architecture=pairing.draft,
            kv_params=_kv_tree(
                pipeline_config, pairing, target.get_kv_params()
            ),
        )

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> MultiKVCacheParams:
        """Derives the KV tree from the target and draft configs' own params."""
        pairing = _Pairing.from_pipeline_config(pipeline_config)
        target = _pipeline_model(pairing.target)
        assert issubclass(target, PipelineModelWithKVCache)
        return _kv_tree(
            pipeline_config,
            pairing,
            target.get_kv_params(
                huggingface_config,
                pipeline_config,
                devices,
                kv_cache_config,
                cache_dtype,
            ),
        )

    def get_kv_params(self) -> KVCacheParamInterface:
        """Returns the KV tree covering the target and the draft."""
        return self.kv_params

    def get_max_seq_len(self) -> int:
        """Returns the target's maximum sequence length."""
        return self.target.get_max_seq_len()

    @property
    def devices(self) -> list[DeviceRef]:
        """Returns the target's devices."""
        return list(self.target.devices)

    @classmethod
    def calculate_max_seq_len(
        cls, huggingface_config: Any, model_config: MAXModelConfig
    ) -> int:
        """Returns the target architecture's maximum sequence length."""
        return _target_config_cls(huggingface_config).calculate_max_seq_len(
            huggingface_config, model_config
        )


class _SpecDecodeVisionArchConfig(SpecDecodeArchConfig):
    """The config of a pairing whose images go through the vision cache.

    It reports the target's vision-cache facts, so the memory planner
    reserves the cache. Any other pairing reports none, whatever its target
    encodes alone.
    """

    @classmethod
    def estimate_vision_cache_entry_bytes(
        cls, huggingface_config: PreTrainedConfig
    ) -> int:
        """Returns the target's vision cache entry size, or ``0`` if none."""
        target = _target_config_cls(huggingface_config)
        if not issubclass(target, ArchConfigWithVisionCache):
            return 0
        return target.estimate_vision_cache_entry_bytes(huggingface_config)

    @classmethod
    def get_vision_cache_row_spec(
        cls, huggingface_config: PreTrainedConfig
    ) -> tuple[int, DType] | None:
        """Returns the target's vision cache row, or ``None`` if none."""
        target = _target_config_cls(huggingface_config)
        if not issubclass(target, ArchConfigWithVisionCache):
            return None
        return target.get_vision_cache_row_spec(huggingface_config)


def _target_config_cls(huggingface_config: Any) -> type[Any]:
    """Returns the arch config class of the named target."""
    target = _target_architecture(huggingface_config.architectures[0])
    assert target is not None
    return _config_cls(target)


@dataclass
class _Inputs(UnifiedSpecDecodeInputs):
    """Host inputs, packed in the order the graph's signature declares them."""

    tokens: Buffer
    input_row_offsets: Buffer
    return_n_logits: Buffer
    signal_buffers: list[Buffer] = field(default_factory=list)
    host_input_row_offsets: Buffer | None = None
    """The row offsets on the host, under a distributed signature."""
    data_parallel_splits: Buffer | None = None
    """Each replica's first row, under a distributed signature."""
    batch_context_lengths: list[Buffer] = field(default_factory=list)
    """Each device's context length, under a distributed signature."""
    ep_inputs: tuple[Buffer, ...] = ()
    """Expert parallelism's buffers: beside the distributed inputs, or past
    the tail of a signature that isn't distributed."""
    trailing: list[Buffer] = field(default_factory=list)
    """Host inputs the target's call takes past the canonical tail."""
    replay_trailing: list[Buffer] = field(default_factory=list)
    """The inputs only the replay graph takes, last of all. A batch that
    carries none runs the full graph."""
    target_inputs: Any = None
    """The target's own prepared inputs, kept only where its batching takes
    part in replay; ``None`` otherwise."""

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """Returns the buffers in the order the graph's signature declares.

        A graph traced by ``Module.compile`` declares no signal buffers and
        takes them after every declared input, or where its spec places them.
        """
        spec = self.spec
        assert spec is not None
        buffers = self._spec_decode_buffers(
            tokens=self.tokens,
            input_row_offsets=self.input_row_offsets,
            return_n_logits=self.return_n_logits,
            host_input_row_offsets=self.host_input_row_offsets,
            data_parallel_splits=self.data_parallel_splits,
            signal_buffers=self.signal_buffers,
            batch_context_lengths=self.batch_context_lengths,
            ep_inputs=self.ep_inputs,
            trailing=(*self.trailing, *self.replay_trailing),
        )
        if not spec.trace_owns_signal_buffers:
            return buffers
        at = (
            len(buffers)
            if spec.signal_buffer_index is None
            else spec.signal_buffer_index
        )
        return (*buffers[:at], *self.signal_buffers, *buffers[at:])

    def buffer_positions(self, declared: frozenset[int]) -> frozenset[int]:
        """Maps positions among the declared inputs to :attr:`buffers`.

        The signal buffers a trace inserts move every later input along.
        """
        spec = self.spec
        assert spec is not None
        at = spec.signal_buffer_index
        if not spec.trace_owns_signal_buffers or at is None:
            return declared
        shift = len(self.signal_buffers)
        return frozenset(i + shift if i >= at else i for i in declared)


class _BatchProcessor(UnifiedSpecDecodeBatchProcessor[_Inputs]):
    """Ragged batching against the unified graph's built signature.

    Under a distributed signature the target batches the inputs ahead of the
    spec-decode tail itself, since its row offsets on the host,
    data-parallel splits, context lengths and expert-parallel buffers are
    its own to compute. A target that encodes its images in its own batching,
    or whose adapter asks for it, prepares the whole batch, the inputs its
    call takes past the tail included.
    """

    dim_names: Mapping[str, str] = MappingProxyType({})
    """The driver's dim each symbolic dim of a graph the target traced
    itself stands for, where the trace renamed it."""

    def __init__(
        self, config: SpecDecodeArchConfig, runtime: BatchProcessorRuntime
    ) -> None:
        super().__init__(config, runtime)
        self.spec_config = config
        speculative = runtime.pipeline_config.speculative
        assert speculative is not None
        assert speculative.speculative_method is not None
        self._method = speculative.speculative_method
        self._pairing = _Pairing.from_pipeline_config(runtime.pipeline_config)
        target = self._pairing.target
        self._takes_images = _takes_images(
            target
        ) and spec_adapters.takes_vision_inputs(
            self._pairing.adapter_arch, self._method, config.target
        )
        self._prepares_batches = _encodes_in_batching(
            target
        ) or spec_adapters.prepares_every_batch(self._pairing.adapter_arch)
        self._ep_comm_initializer: ExpertParallelExchange | None = None
        self._constant_inputs: ConstantInputs | None = None

    def max_dims(
        self, dims: Iterable[str], kv_params: KVCacheParamInterface
    ) -> dict[str, int]:
        """Combines canonical speculative bounds with the target's own bounds.

        A dim a target's own trace renamed is bounded as the driver's dim it
        stands for.
        """
        bounds: dict[str, int] = {}
        for dim in dims:
            name = self.dim_names.get(dim, dim)
            try:
                bounds[dim] = super().max_dims([name], kv_params)[name]
            except ValueError:
                target = self._target_batching
                if target is None:
                    raise
                bounds[dim] = target.max_dims([name], kv_params)[name]
        return bounds

    @property
    def _target_prepares_inputs(self) -> bool:
        """Whether the target's batching prepares the batches' inputs."""
        spec = self.spec_config.input_spec
        assert spec is not None, "the graph has not been built"
        # An EP target at one attention replica takes the collective buffers
        # its own batching allocates, so it needs that batching however few
        # replicas it runs.
        return spec.distributed or spec.ep_tail or self._prepares_batches

    @cached_property
    def _target_batching(self) -> Any:
        """The target's batching, where it prepares or encodes any batches."""
        config = self.spec_config
        if (
            self._constant_inputs is not None
            and not self._target_prepares_inputs
        ):
            raise ValueError(
                "the target takes constant inputs, which only its own batching "
                "passes, but its batching does not prepare the batches"
            )
        if not (self._target_prepares_inputs or self._takes_images):
            return None
        batching = _batching(self._pairing.target)(config.target, self.runtime)
        if isinstance(batching, ReplayBatching):
            batching.bind_kv_params(config.kv_params)
        if self._constant_inputs is not None:
            batching.constant_inputs = self._constant_inputs
        return batching

    def bind_constant_inputs(self, constants: ConstantInputs) -> None:
        """Hands the target's constant inputs to the target's batching.

        The pipeline model built and initialized them; the target's batching
        passes those same buffers every step, as standalone serving does.
        """
        self._constant_inputs = constants

    def bind_ep_comm_initializer(
        self, initializer: ExpertParallelExchange | None
    ) -> None:
        """Hands expert parallelism's buffers to the target's batching.

        Only a target whose batching takes them, as the pipeline model's own
        wiring does. A signature that isn't distributed takes them from here.
        """
        self._ep_comm_initializer = initializer
        bind = getattr(self._target_batching, "bind_ep_comm_initializer", None)
        if bind is not None:
            bind(initializer)

    def bind_vision_encoder(
        self,
        vision_model: Model | CompiledCallable[Any, Any],
        session: InferenceSession,
    ) -> None:
        """Hands the compiled vision graph to the target's batching.

        A registered target's batching takes the compiled callable, as it
        does serving alone. A batching that encodes with the target's whole
        config, as Kimi K2.5's does, gets it too: the pairing keeps only the
        finalized language config, which has no vision half.
        """
        bind_config = getattr(self._target_batching, "bind_model_config", None)
        if bind_config is not None:
            bind_config(
                _config_cls(self._pairing.target).initialize(
                    self.runtime.pipeline_config,
                    max_seq_len=self.runtime.max_seq_len,
                )
            )
        self._target_batching.bind_vision_encoder(
            vision_model=vision_model, session=session
        )

    @property
    def vision(self) -> SupportsVisionEncoding[Any]:
        """Returns the target's batching, which encodes a batch's images."""
        assert isinstance(self._target_batching, SupportsVisionEncoding)
        return self._target_batching

    def pop_vision_metrics(self) -> VisionEncoderMetrics | None:
        """Returns and clears the target batching's image encoder metrics.

        ``None`` when the target's batching counts none.
        """
        batching = self._target_batching
        if isinstance(batching, SupportsPooledVisionMetrics):
            return batching.pop_vision_metrics()
        return None

    def pop_video_metrics(self) -> VideoEncoderMetrics | None:
        """Returns and clears the target batching's video encoder metrics.

        ``None`` when the target's batching counts none.
        """
        batching = self._target_batching
        if isinstance(batching, SupportsPooledVisionMetrics):
            return batching.pop_video_metrics()
        return None

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> _Inputs:
        """Prepares the ragged inputs, and any the target's call adds.

        Raises:
            ValueError: If a text-only pairing's batch carries images.
        """
        config = self.spec_config
        arch, target = self._pairing.adapter_arch, config.target
        assert config.input_spec is not None
        # Any image in context, not only one still to encode: a later
        # prefill chunk of an image prompt encodes nothing.
        # TODO(kevinbi): this error ends the model worker instead of failing
        # one request, because `SchedulerResult.failed` does not cover batch
        # preparation.
        if not self._takes_images and any(
            isinstance(ctx, TextAndVisionContext) and ctx.images
            for batch in replica_batches
            for ctx in batch
        ):
            raise ValueError(
                "This speculative pairing serves text only: its fused graph"
                " encodes no images. Drop --speculative-method to serve"
                " images."
            )
        if not self._target_prepares_inputs:
            inputs = super().prepare_initial_token_inputs(
                replica_batches, kv_cache_inputs, return_n_logits
            )
        elif (
            self._prepares_batches or config.input_spec.ep_tail
        ) and not config.input_spec.distributed:
            inputs = self._target_inputs(
                replica_batches, kv_cache_inputs, return_n_logits
            )
        else:
            inputs = self._distributed_inputs(
                replica_batches, kv_cache_inputs, return_n_logits
            )
        inputs.trailing += spec_adapters.trailing_buffers(
            arch,
            self._method,
            target,
            [ctx for batch in replica_batches for ctx in batch],
            self.runtime.devices,
        )
        initializer = self._ep_comm_initializer
        if initializer is not None and not config.input_spec.distributed:
            inputs.ep_inputs = tuple(initializer.model_inputs())
        return inputs

    def _target_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None,
        return_n_logits: int,
    ) -> _Inputs:
        config = self.spec_config
        spec = config.input_spec
        assert spec is not None, "the unified graph has not been built"
        target = self._target_batching.prepare_initial_token_inputs(
            replica_batches, kv_cache_inputs, return_n_logits
        )
        # An EP target at one attention replica takes its collective buffers on
        # this signature too; they are the same buffers the target's own
        # batching prepared for the base graph. A batch that stages more or
        # fewer of them than the graph declares shifts every later slot: the
        # counters and pointer tables land on each other, and the sampling run
        # after them reads collective state as its own scalars. The width is
        # the one the graph recorded when it was declared -- the built module
        # is not in hand here, and no adapter can be asked to count it again --
        # so the failure names the batch.
        ep_inputs: tuple[Buffer, ...] = ()
        if spec.ep_tail:
            _, prepared = spec_adapters.batch_distributed_buffers(
                self._pairing.adapter_arch, target
            )
            ep_inputs = tuple(prepared)
            if len(ep_inputs) != spec.ep_tail_arity:
                raise ValueError(
                    f"this batch staged {len(ep_inputs)} expert-parallel"
                    f" buffers, but the fused graph declares"
                    f" {spec.ep_tail_arity}: the target's batching did not bind"
                    " its EP initializer"
                )
        # A ModuleV3 target's batching holds no signal buffers, which its
        # module's trace appends itself; a target that declares none at all
        # takes the pairing's.
        signals = getattr(target, "signal_buffers", ()) or (
            self.runtime.signal_buffers
        )
        return _Inputs(
            tokens=target.tokens,
            input_row_offsets=target.input_row_offsets,
            return_n_logits=target.return_n_logits,
            signal_buffers=list(signals),
            kv_cache_inputs=target.kv_cache_inputs,
            ep_inputs=ep_inputs,
            seed=self._next_seed(self.runtime.devices[0]),
            spec=spec,
            trailing=spec_adapters.batch_trailing_buffers(
                self._pairing.adapter_arch,
                self._method,
                target,
            ),
            replay_trailing=spec_adapters.batch_replay_buffers(
                self._pairing.adapter_arch,
                self._method,
                target,
            ),
            target_inputs=target if self._replay_hooks is not None else None,
        )

    def _distributed_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None,
        return_n_logits: int,
    ) -> _Inputs:
        spec = self.spec_config.input_spec
        assert spec is not None, "the unified graph has not been built"
        target = self._target_batching.prepare_initial_token_inputs(
            replica_batches, kv_cache_inputs, return_n_logits
        )
        context_lengths, ep_inputs = spec_adapters.batch_distributed_buffers(
            self._pairing.adapter_arch, target
        )
        # Under one replica a target's batch processor may take none of the
        # distributed inputs, as Gemma 4's doesn't, or only some.
        lengths = [
            ctx.tokens.active_length for b in replica_batches for ctx in b
        ]
        host_offsets = getattr(target, "host_input_row_offsets", None)
        if host_offsets is None:
            host_offsets = Buffer.from_numpy(
                np.cumsum([0, *lengths], dtype=np.uint32)
            )
        splits = getattr(target, "data_parallel_splits", None)
        if splits is None:
            splits = Buffer.from_numpy(
                np.array([0, len(lengths)], dtype=np.int64)
            )
        if context_lengths is None:
            context_lengths = self._context_lengths.update(replica_batches)
        return _Inputs(
            tokens=target.tokens,
            input_row_offsets=target.input_row_offsets,
            return_n_logits=target.return_n_logits,
            signal_buffers=list(self.runtime.signal_buffers),
            host_input_row_offsets=host_offsets,
            data_parallel_splits=splits,
            batch_context_lengths=list(context_lengths),
            ep_inputs=tuple(ep_inputs),
            kv_cache_inputs=target.kv_cache_inputs,
            seed=self._next_seed(self.runtime.devices[0]),
            spec=spec,
            trailing=spec_adapters.batch_trailing_buffers(
                self._pairing.adapter_arch,
                self._method,
                target,
            ),
            replay_trailing=spec_adapters.batch_replay_buffers(
                self._pairing.adapter_arch,
                self._method,
                target,
            ),
            target_inputs=target if self._replay_hooks is not None else None,
        )

    @cached_property
    def _context_lengths(self) -> BatchContextLengths:
        """Each device's context length, for a target's batching without them.

        A registered decoder's batching keeps one per replica, and only for
        the graph it serves alone. Each replica's length fills its devices,
        which sit in a row on the mesh, and takes the dtype the graph declares
        it in.
        """
        spec = self.spec_config.input_spec
        assert spec is not None, "the unified graph has not been built"
        model = self.runtime.pipeline_config.model
        replicas = max(1, model.data_parallel_degree)
        return BatchContextLengths(
            replicas,
            model.kv_cache.kv_cache_page_size,
            devices_per_replica=len(self.runtime.devices) // replicas,
            dtype=DType.uint32 if spec.total_context_length else DType.int32,
        )

    @cached_property
    def _replay_hooks(self) -> ReplayBatching | None:
        """The target's batching, if it takes part in replay."""
        target = self._target_batching
        return target if isinstance(target, ReplayBatching) else None

    def settle_replay(self, inputs: _Inputs) -> bool:
        """Returns whether the replay graph runs ``inputs``.

        The target's batching decides, since the replay inputs and the KV
        write coverage they come with are its own. A batch it declines runs
        the full graph, which takes none of the replay inputs.
        """
        hooks = self._replay_hooks
        replay = False
        if hooks is not None and inputs.target_inputs is not None:
            draft = inputs.draft_tokens
            replay = hooks.settle_replay(
                inputs.target_inputs, None if draft is None else draft.shape[1]
            )
        if not replay:
            inputs.replay_trailing = []
        return replay

    def record_submission(self, inputs: _Inputs) -> None:
        """Records the KV writes of the graph that just returned."""
        hooks = self._replay_hooks
        if hooks is not None and inputs.target_inputs is not None:
            hooks.record_submission(inputs.target_inputs)

    def begin_captured_submission(self, inputs: _Inputs) -> None:
        """Resets the target's write record before a captured submission."""
        hooks = self._replay_hooks
        if hooks is not None and inputs.target_inputs is not None:
            hooks.begin_captured_submission(inputs.target_inputs)

    def on_captured_submission_success(self, inputs: _Inputs) -> None:
        """Records the KV writes of a captured submission that returned."""
        hooks = self._replay_hooks
        if hooks is not None and inputs.target_inputs is not None:
            draft = inputs.draft_tokens
            hooks.on_captured_submission_success(
                inputs.target_inputs, None if draft is None else draft.shape[1]
            )

    def finalize_kv_cache_writes(self, contexts: Sequence[TextContext]) -> None:
        """Publishes the KV writes the target's batching saw submitted."""
        hooks = self._replay_hooks
        if hooks is not None:
            hooks.finalize_kv_cache_writes(contexts)

    def release(self, request_id: RequestID) -> None:
        """Frees what the target's batching holds for a finished request."""
        release = getattr(self._target_batching, "release", None)
        if release is not None:
            release(request_id)

    def release_warmup_state(self, request_ids: list[RequestID]) -> None:
        """Frees what the target's batching claimed for a capture probe."""
        release = getattr(self._target_batching, "release_warmup_state", None)
        if release is not None:
            release(request_ids)

    def _make_inputs(
        self,
        *,
        tokens: Buffer,
        input_row_offsets: Buffer,
        return_n_logits: Buffer,
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None,
        seed: Buffer,
        structured_output: bool,
    ) -> _Inputs:
        spec = self.spec_config.input_spec
        assert spec is not None, "the unified graph has not been built"
        return _Inputs(
            tokens=tokens,
            input_row_offsets=input_row_offsets,
            return_n_logits=return_n_logits,
            signal_buffers=list(self.runtime.signal_buffers),
            kv_cache_inputs=kv_cache_inputs,
            seed=seed,
            spec=spec,
        )


class SpecDecodePipelineModel(
    PipelinedModel[TextContext], PipelineModelWithKVCache[TextContext]
):
    """Serves one fused speculative graph for any paired target and draft.

    A pairing whose target adapter speculates on a pipeline stage also
    builds as the last of several stages.
    """

    model_config_cls: ClassVar[type[Any]] = SpecDecodeArchConfig
    batch_processor_cls: ClassVar[type[Any]] = _BatchProcessor

    model: Model
    ep_comm_initializer: ExpertParallelExchange | None = None
    """Expert parallelism's runtime, which the target and the draft share."""

    @classmethod
    def registers_decoder_graph(cls) -> bool:
        """Returns ``True``: loading registers the fused ``spec_decoder``."""
        return True

    @classmethod
    def names_decoder_weights(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> bool:
        """Returns whether the target and the draft both name their weights.

        Loading names the fused ``spec_decoder`` only then.
        """
        del arch
        pairing = _Pairing.from_pipeline_config(config)
        target = _pipeline_model(pairing.target)
        return target.names_decoder_weights(
            config, pairing.target
        ) and _names_draft_weights(config, pairing.draft)

    @classmethod
    def deployment_architecture(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> SupportedArchitecture:
        """Returns the target, whose config sets the pairing's parallelism."""
        del arch
        return _Pairing.from_pipeline_config(config).target

    export_synthetic_acceptance_length: float | None = None
    """The mean accepted length a synthetic verdict targets, or ``None`` when
    the fused graph verifies for real; the export records it."""
    replay_model: Model | None = None
    """The replay graph, compiled beside :attr:`model` and sharing its
    weights, when the target's adapter enables one."""
    _weight_loads: list[WeightLoad]
    """The weight loads the modules deferred to the compile."""
    _host_inputs: frozenset[int] = frozenset()
    """The inputs a graph the target traces itself takes on the host."""

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        session: InferenceSession,
        devices: list[Device],
        kv_cache_config: KVCacheConfig,
        weights: Weights,
        *,
        memory_plan: MemoryPlan,
        adapter: WeightsAdapter | None = None,
        logit_row_kind: LogitRows = LogitRows.LAST,
        taps: tuple[TapSpec, ...] = (),
        max_batch_size: int = 1,
    ) -> None:
        super().__init__(
            pipeline_config,
            session,
            devices,
            kv_cache_config,
            weights,
            adapter=adapter,
            logit_row_kind=logit_row_kind,
            taps=taps,
            max_batch_size=max_batch_size,
            memory_plan=memory_plan,
        )
        # Serve the tree the memory planner sized the cache from, not the
        # constructor's second derivation of it.
        self.kv_params = self.arch_config_as(SpecDecodeArchConfig).kv_params
        self.model = self.load_model(session)

    @classmethod
    def stage_speculation_error(
        cls, pipeline_config: PipelineConfig
    ) -> str | None:
        """Returns why the configured pairing can't speculate on a stage.

        Returns ``None`` if it can.
        """
        return _pairing_stage_error(pipeline_config)

    @property
    def sampled_draft_vocab_size(self) -> int | None:
        """The vocabulary the draft's proposal distributions span.

        ``None`` when the compiled graph drafts by argmax. The vocabulary
        is read off the graph's ``next_draft_probs_full`` output, past the
        per-row verify's outputs, so the pipeline binds
        ``draft_probs_full`` exactly when the graph declares it.
        """
        outputs = self.model.output_metadata
        skip = extra_output_count(self.pipeline_config)
        # One distribution, or one per data-parallel replica.
        if len(outputs) < 4 + skip:
            return None
        shape = outputs[3 + skip].shape
        assert shape is not None and isinstance(shape[-1], int), (
            f"next_draft_probs_full needs a static vocab dim, got {shape}"
        )
        return shape[-1]

    @property
    def num_draft_distributions(self) -> int:
        """Distribution outputs: 0 (argmax), 1, or one per replica."""
        return max(
            0,
            len(self.model.output_metadata)
            - 3
            - extra_output_count(self.pipeline_config),
        )

    @property
    def next_draft_tokens_dtype(self) -> DType:
        """The dtype the compiled graph emits ``next_draft_tokens`` at."""
        return self.model.output_metadata[2].dtype

    def execute(self, model_inputs: ModelInputs) -> UnifiedEagleOutputs:
        """Runs the fused graph and names its outputs.

        A batch the target's batching sends to the replay graph runs it
        instead of the full one.
        """
        model = self.model
        if (
            self.replay_model is None
            and isinstance(model_inputs, _Inputs)
            and model_inputs.replay_trailing
        ):
            raise RuntimeError(
                "The batch carries replay inputs but no replay graph was "
                "compiled: the target's batching and its adapter disagree on "
                "whether replay is enabled"
            )
        replay = (
            self.replay_model is not None
            and isinstance(model_inputs, _Inputs)
            and self._batching.settle_replay(model_inputs)
        )
        if replay:
            assert self.replay_model is not None
            model = self.replay_model
        buffers = model_inputs.buffers
        if self._host_inputs:
            # Only a traced graph takes host inputs, and its batching builds
            # _Inputs.
            assert isinstance(model_inputs, _Inputs)
            host = model_inputs.buffer_positions(self._host_inputs)
            buffers = tuple(
                buffer.to(CPU()) if i in host else buffer
                for i, buffer in enumerate(buffers)
            )
        model_outputs = model.execute(*buffers)
        outputs = UnifiedEagleOutputs.from_buffers(
            model_outputs, skip=extra_output_count(self.pipeline_config)
        )
        if self.replay_model is not None and isinstance(model_inputs, _Inputs):
            self._batching.record_submission(model_inputs)
        return outputs

    @property
    def routed_expert_row_bound(self) -> int | None:
        """Returns the target's compiled routed-expert row grid, if any."""
        compiled = getattr(self, "_compiled_routed_expert_row_bound", None)
        if compiled is not None:
            return compiled
        config = self.arch_config_as(SpecDecodeArchConfig)
        bound = getattr(config.target, "routed_expert_row_bound", None)
        return (
            bound
            if isinstance(bound, int) and not isinstance(bound, bool)
            else None
        )

    def release(self, request_id: RequestID) -> None:
        """Frees what the target's batching holds for a finished request."""
        self._batching.release(request_id)

    def release_warmup_state(self, request_ids: list[RequestID]) -> None:
        """Frees what the target's batching claimed for a capture probe."""
        self._batching.release_warmup_state(request_ids)

    def begin_captured_submission(self, model_inputs: ModelInputs) -> None:
        """Lets the target's batching reset before a captured submission."""
        if isinstance(model_inputs, _Inputs):
            self._batching.begin_captured_submission(model_inputs)

    def on_captured_submission_success(self, model_inputs: ModelInputs) -> None:
        """Lets the target's batching record a captured submission."""
        if isinstance(model_inputs, _Inputs):
            self._batching.on_captured_submission_success(model_inputs)

    def finalize_kv_cache_writes(self, contexts: Sequence[TextContext]) -> None:
        """Lets the target's batching publish its submitted KV writes."""
        self._batching.finalize_kv_cache_writes(contexts)

    @property
    def _batching(self) -> _BatchProcessor:
        assert isinstance(self._batch_processor, _BatchProcessor)
        return self._batch_processor

    @cached_property
    def pairing(self) -> _Pairing:
        """Returns the target and draft architectures this config pairs."""
        return _Pairing.from_pipeline_config(self.pipeline_config)

    @property
    def verify_commits_long_rows(self) -> bool:
        """Whether the verify commits a long row in every recurrent leaf.

        A long row is longer than the verify window. The export records this.
        """
        speculative = self.pipeline_config.speculative
        assert speculative is not None
        assert speculative.speculative_method is not None
        return spec_adapters.verify_commits_long_rows(
            self.pairing.adapter_arch, speculative.speculative_method
        )

    @property
    def verify_takes_prefill_rows(self) -> bool:
        """Whether the verify commits a prefill row riding a verify step.

        An export's ``engine_config`` carries this, so an engine may mix a
        prompt row into the step.
        """
        speculative = self.pipeline_config.speculative
        assert speculative is not None
        assert speculative.speculative_method is not None
        return spec_adapters.verify_takes_prefill_rows(
            self.pairing.adapter_arch,
            speculative.speculative_method,
            self.arch_config_as(SpecDecodeArchConfig).target,
        )

    @property
    def successor_replay(self) -> bool:
        """Whether an engine replays a cached prompt row's boundary token.

        The draft head reads the successor; an export's ``engine_config``
        carries this.
        """
        speculative = self.pipeline_config.speculative
        assert speculative is not None
        assert speculative.speculative_method is not None
        return spec_adapters.successor_replay(
            self.pairing.adapter_arch, speculative.speculative_method
        )

    @property
    def watermark_profile(self) -> str | None:
        """The watermark profile the fused graph applies, or ``None``.

        An export's ``engine_config`` records it, and an engine serving the
        artifact runs that profile.
        """
        speculative = self.pipeline_config.speculative
        assert speculative is not None
        assert speculative.speculative_method is not None
        if not speculative.watermark:
            return None
        watermark = spec_adapters.watermark(
            self.pairing.adapter_arch, speculative.speculative_method
        )
        assert watermark is not None, "the block driver refuses this export"
        return watermark.profile

    @property
    def watermark_dims(self) -> Mapping[str, int]:
        """The artifact dims the fused graph's watermark records, if any.

        A watermark whose state layout depends on an export-time size names
        it here, through an optional ``artifact_dims()``, so the engine can
        lay the state out; the export adds it to the per-step dims.
        """
        speculative = self.pipeline_config.speculative
        if speculative is None or not speculative.watermark:
            return {}
        assert speculative.speculative_method is not None
        watermark = spec_adapters.watermark(
            self.pairing.adapter_arch, speculative.speculative_method
        )
        artifact_dims = getattr(watermark, "artifact_dims", None)
        return dict(artifact_dims()) if callable(artifact_dims) else {}

    @cached_property
    def takes_signal_buffers(self) -> bool:
        """Returns whether the graph takes signal buffers.

        The graph's signature depends on this, not on :attr:`signal_buffers`,
        which is empty under virtual devices.
        """
        return _takes_signal_buffers(self.pairing, len(self.devices))

    @cached_property
    def signal_buffers(self) -> list[Buffer]:
        """Returns the signal buffers the target's collectives need."""
        if not self.takes_signal_buffers:
            return []
        return Signals.allocate(self.devices)

    @traced
    def load_model(self, session: InferenceSession) -> Model:
        """Builds the draft and the target, then compiles the fused graph."""
        if error := _stage_error(self.pipeline_config):
            raise ValueError(error)
        start_checkpoint_prefetch(
            self.pipeline_config.model, self.pipeline_config.draft_model
        )
        config = self.arch_config_as(SpecDecodeArchConfig)
        modules = self._build_modules(session)
        target, draft = modules.target, modules.draft
        self._compiled_routed_expert_row_bound = next(
            (
                layer.ffn.max_tokens_per_expert
                for layer in getattr(target, "layers", ())
                if getattr(getattr(layer, "ffn", None), "amd_tp_w4a8", False)
            ),
            None,
        )
        # A draft without its own embedding or head reads the target's, so
        # those weights load once. Drafts declare it as vLLM's do.
        registration = self.pairing.draft.draft
        if registration is not None:
            registration.bind_shared_modules(target, draft)
        shared = (
            registration.shared_modules
            if registration is not None
            else tuple(
                slot
                for slot in ("embed_tokens", "lm_head")
                if not getattr(draft, f"has_own_{slot}", False)
            )
        )
        draft_weights = {
            name: value
            for name, value in draft.state_dict().items()
            if not name.startswith(tuple(f"{slot}." for slot in shared))
        }
        # A target that names its embedding and head otherwise hands them to
        # its draft's proposer instead.
        for slot in shared:
            if registration is None and hasattr(target, slot):
                setattr(draft, slot, getattr(target, slot))

        # Only a pairing whose target asks for it traces a second graph, and
        # then both compile as one module so they share one set of weights.
        speculative = self.pipeline_config.speculative
        assert speculative is not None
        assert speculative.speculative_method is not None
        replay = spec_adapters.replay_enabled(
            self.pairing.adapter_arch,
            speculative.speculative_method,
            self.pipeline_config,
            modules.target_config,
        )
        build = partial(
            build_spec_graph,
            self.pipeline_config,
            config.kv_params,
            self.device_refs,
            include_signal_buffers=self.takes_signal_buffers,
            target=target,
            target_config=modules.target_config,
            draft=draft,
            draft_config=modules.draft_config,
            tap=modules.tap,
            draft_weights=draft_weights,
            module=GraphModule() if replay else None,
        )
        with CompilationTimer("model") as timer:
            spec = build()
            replay_spec = None
            if replay:
                logger.info("Tracing the replay graph beside the full graph")
                _forget_traced_weights(target, draft)
                replay_spec = build(replay=True)
            timer.mark_build_complete()
            compiled = None
            if replay_spec is None:
                model, compiled = self._compile_and_init(
                    session, spec.graph, spec.weights_registry
                )
            else:
                model, self.replay_model = self._compile_with_replay(
                    session,
                    spec.graph,
                    replay_spec.graph,
                    spec.weights_registry,
                )
        # A replay pairing's MEF holds two graphs, which no artifact role takes.
        if compiled is not None:
            self.compiled_modules = {
                **self.compiled_modules,
                GraphRole.SPEC_DECODER: _graph_callable(
                    spec.graph, compiled, model, spec.input_tree
                ),
            }
        if spec.input_tree is not None:
            self._batching.bind_input_tree(spec.input_tree)
        config.input_spec = spec.input_spec
        self.export_synthetic_acceptance_length = (
            spec.synthetic_acceptance_length
        )

        self._maybe_release_host_weights(
            *(m for m in (model, self.replay_model) if m is not None)
        )
        self._wire_batch_processor(model, config)
        return model

    def _compile_and_init(
        self,
        session: InferenceSession,
        graph: Graph,
        weights_registry: dict[str, Any],
    ) -> tuple[Model, CompiledModel]:
        """Compiles the graph while the modules' deferred weight loads run.

        The compile waits for the loads that can't overlap it, and the graph
        initializes once every load has filled the registry. Returns the model
        and the compiled graph it was initialized from.
        """
        loads, self._weight_loads = self._weight_loads, []
        compiled = (
            self._compile_with_loads(session, graph, loads, weights_registry)
            if loads
            else session.compile_reusing_mefs(graph)
        )
        model = session.init(compiled, weights_registry=weights_registry)
        return model, compiled

    def _compile_with_replay(
        self,
        session: InferenceSession,
        graph: Graph,
        replay_graph: Graph,
        weights_registry: dict[str, Any],
    ) -> tuple[Model, Model]:
        """Compiles the full and the replay graph as one module.

        Like :meth:`_compile_and_init`, the compile overlaps the deferred
        weight loads; both graphs then initialize from the same weights.
        """
        loads, self._weight_loads = self._weight_loads, []
        compiled = self._compile_with_loads(
            session, graph.module, loads, weights_registry
        )
        models = session.init_all(compiled, weights_registry=weights_registry)
        return models[graph.name], models[replay_graph.name]

    def _compile_with_loads(
        self,
        session: InferenceSession,
        graph: Graph | GraphModule,
        loads: Sequence[WeightLoad],
        weights_registry: dict[str, Any],
    ) -> CompiledModel:
        """Compiles ``graph`` while ``loads`` fill the weights registry."""
        if not loads:
            return session.compile(graph)
        with ThreadPoolExecutor(len(loads)) as pool:
            running = [
                (pool.submit(load.load, weights_registry), load)
                for load in loads
            ]
            for future, load in running:
                if not load.overlaps_compile:
                    future.result()
            compiled = session.compile(graph)
            for future, _ in running:
                future.result()
        return compiled

    def _build_modules(self, session: InferenceSession) -> _Modules:
        """Builds the draft, then the target, each as its own architecture."""
        config = self.arch_config_as(SpecDecodeArchConfig)
        speculative = self.pipeline_config.speculative
        assert speculative is not None
        pairing = self.pairing

        ep = _EPRuntime(
            session,
            lambda: DeviceMesh(
                tuple(self.devices), (len(self.devices),), ("ep",)
            ),
            _EP_STARTS[_builds_modulev3(pairing.target)],
        )
        self._weight_loads = []
        context = replace(
            ModelLoadContext.from_pipeline_model(self),
            ep_runtime=ep.start,
            # A ModuleV3 pairing compiles with its weights, so it defers none.
            weight_loads=(
                None if _builds_modulev3(pairing.target) else self._weight_loads
            ),
        )
        draft_checkpoint = _draft_checkpoint(self.pipeline_config)
        draft_paths = draft_checkpoint.resolved_weight_paths()
        draft_context = replace(
            context,
            weights=load_weights(draft_paths),
            adapter=pairing.draft.checkpoint_adapters(
                draft_checkpoint.huggingface_config,
                artifact_export=self.pipeline_config.artifact_export,
            ).get(weights_format(draft_paths)),
            # A draft without a leaf of its own runs on the target's.
            kv_params=config.kv_params.children.get(
                "draft", config.kv_params.children[TARGET_KV]
            ),
        )
        draft_builder = _module_builder(pairing.draft, GraphRole.DRAFT)
        draft, draft_config = draft_builder.build_module(draft_context)
        registration = pairing.draft.draft
        reads = (
            registration.target_hidden_states(speculative, draft_config)
            if registration is not None
            else default_target_hidden_states(speculative, draft_config)
        )
        _check_pairing(
            speculative,
            draft_config,
            self.huggingface_config.get_text_config(),
            reads.layer_ids,
        )
        # The target verifies every row the driver scores, and returns the
        # hidden states the draft reads.
        tap = reads.tap
        target_builder = _module_builder(pairing.target)
        target_context = replace(
            context,
            logit_row_kind=LogitRows.VERIFY,
            taps=_declared_target_taps(_config_cls(pairing.target), tap),
            target_layer_ids=reads.layer_ids,
            kv_params=config.kv_params.children[TARGET_KV],
            encodes_images=_takes_images(pairing.target),
        )
        target, target_config = target_builder.build_module(target_context)
        # A draft without a registration shows its module API only once
        # built.
        if isinstance(draft, ModuleV3) != isinstance(target, ModuleV3):
            raise ValueError(
                f"The {pairing.draft.name} draft and the"
                f" {pairing.target.name} target build modules of different"
                " APIs, which one fused graph can't hold."
            )
        # The planner sized the cache from this config before finalizing.
        config.target = target_config
        constant_provider = getattr(type(target), "constant_inputs", None)
        constants = (
            constant_provider(target_config, devices=self.devices)
            if constant_provider is not None
            else None
        )
        static_modules = initialize_static_inputs(session, constants)
        if constants is not None:
            assert isinstance(constants, ConstantInputs)
            # Serving reads the buffers the initializer just filled.
            self._batching.bind_constant_inputs(constants)
        self.ep_comm_initializer = ep.exchange
        self.compiled_modules = {
            **self.compiled_modules,
            **ep.modules,
            **static_modules,
        }
        # Each module's entries go under its name in the fused graph. A module
        # whose naming isn't rules yet compiles with its checkpoint_weights,
        # and leaves the graph unnamed.
        entries: list[WeightEntry] = []
        weights: dict[str, Any] = {}
        named = True
        for name, builder, ctx, module_config in (
            ("target", target_builder, target_context, target_config),
            ("draft", draft_builder, draft_context, draft_config),
        ):
            module_entries = _weight_entries(builder, ctx, module_config)
            entries += (
                entry.with_prefix(f"{name}.") for entry in module_entries
            )
            named = named and bool(module_entries)
            if isinstance(target, ModuleV3) and not module_entries:
                checkpoint = builder.checkpoint_weights(ctx, module_config)
                weights.update(
                    (f"{name}.{key}", value)
                    for key, value in checkpoint.items()
                )
        if isinstance(target, ModuleV3) and entries:
            checkpoints = {
                CheckpointRole.TARGET: dict(target_context.weights.items()),
                CheckpointRole.DRAFT: dict(draft_context.weights.items()),
            }
            weights.update(apply_weight_entries(entries, checkpoints))
        self.weight_naming = (
            {GraphRole.SPEC_DECODER: tuple(entries)} if named else {}
        )
        if (
            isinstance(constants, ConstantInputs)
            and constants.initializer is not None
        ):
            self.weight_naming = {
                **self.weight_naming,
                GraphRole.STATIC_INIT: tuple(
                    _weight_entries(
                        target_builder, target_context, target_config
                    )
                ),
            }
        return _Modules(
            target, target_config, draft, draft_config, tap, weights
        )


def _declared_target_taps(
    config_cls: type | None, tap: TapSpec
) -> tuple[TapSpec, ...]:
    """Returns the taps a pairing declares to its target.

    The draft reads them off the target module's own forward, so a decoder
    that serves none, or only the final layer when the tap names another,
    gets none declared; its adapter reads those layers itself.
    """
    served = served_tap_layers(config_cls)
    if served is TapLayers.NONE:
        return ()
    if served is TapLayers.FINAL and tap.layers != (-1,):
        return ()
    return (tap,)


@dataclass(frozen=True)
class _Modules:
    """A pairing's built target and draft, and what the target returns."""

    target: Any
    target_config: Any
    draft: Any
    draft_config: Any
    tap: TapSpec
    weights: dict[str, Any]
    """What ModuleV3 modules compile with, under ``target.`` and ``draft.``.
    Empty for graph modules, which hold their weights."""

    def custom_extensions(
        self, driver: SequentialDriver[Any] | BlockDriver[Any, Any]
    ) -> list[Path]:
        """Loads the same kernel packages for traced and direct compilation."""
        return [
            *getattr(self.target, "custom_extensions", ()),
            *getattr(self.draft, "custom_extensions", ()),
            *getattr(driver, "custom_extensions", ()),
        ]


def _forget_traced_weights(*modules: Any) -> None:
    """Drops each weight's value in the graph that was just traced.

    A weight caches its graph value, so a second trace over the same modules
    would use values defined in the first graph, which the verifier rejects.
    """
    for module in modules:
        for weight in module.raw_state_dict().values():
            weight.__dict__.pop("_mlir_value", None)


def _graph_callable(
    graph: Graph,
    compiled: CompiledModel,
    model: Model,
    input_tree: Mapping[str, object] | None = None,
) -> CompiledCallable[..., Any]:
    """Wraps the compiled ``graph`` as the callable an artifact exports.

    The callable takes ``input_tree``, the graph's inputs named by group,
    when there is one, and the graph's inputs in order otherwise.
    """
    input_types = [value.type for value in graph.inputs]
    return graph_callable(
        compiled,
        model,
        input_types if input_tree is None else input_tree,
        graph.output_tree,
    )


@dataclass(frozen=True)
class SpecGraph:
    """A fused spec-decode graph and what its export records."""

    graph: Graph
    weights_registry: dict[str, Any]
    """The loaded weights, empty for a graph built without them."""
    input_spec: SpecDecodeInputTypeSpec
    synthetic_acceptance_length: float | None
    """The mean accepted length the driver's synthetic verdict targets, or
    ``None`` when it verifies for real."""
    input_tree: DecoderGraphInputs | None
    """The graph's inputs named by group, or ``None`` for a signature with
    inputs no group names."""


def build_spec_graph(
    pipeline_config: PipelineConfig,
    kv_params: MultiKVCacheParams,
    devices: Sequence[DeviceRef],
    *,
    include_signal_buffers: bool,
    target: Any,
    target_config: Any,
    draft: Any,
    draft_config: Any,
    tap: TapSpec,
    draft_weights: Mapping[str, Any] | None,
    replay: bool = False,
    module: GraphModule | None = None,
) -> SpecGraph:
    """Fuses the target, the draft and a driver into one graph.

    Args:
        pipeline_config: The pipeline config the two were built from.
        kv_params: The KV tree the target and the draft share.
        devices: The devices the target runs on.
        include_signal_buffers: Whether the graph takes signal buffers.
        target: The target's built module.
        target_config: The config it was built from.
        draft: The draft's built module.
        draft_config: The config it was built from.
        tap: The hidden-state tap the target returns.
        draft_weights: The draft's weights, which load beside the target's.
            ``None`` names every weight without loading any, for a graph
            whose weights stay unbound.
        replay: Builds the replay graph, which takes the target's replay
            inputs after every input of the full graph.
        module: The graph module to add the graph to, for a replay graph that
            compiles with the full one and shares its weights.
    """
    pairing = _Pairing.from_pipeline_config(pipeline_config)
    speculative = pipeline_config.speculative
    assert speculative is not None
    assert speculative.speculative_method is not None
    call = _driver_call(
        pipeline_config,
        kv_params,
        devices,
        include_signal_buffers=include_signal_buffers,
        target=target,
        target_config=target_config,
        draft=draft,
        draft_config=draft_config,
        tap=tap,
        replay=replay,
    )
    nn_model = call.driver

    weights_registry: dict[str, Any] = {}
    if draft_weights is None:
        for name, weight in nn_model.raw_state_dict().items():
            weight.name = name
    else:
        # The graph names its weights under ``target.`` and ``draft.``, which
        # Mach binds an exported spec MEF's weights by. The draft loads
        # through the driver, apart from the target's names.
        draft_registry = {f"draft.{k}": v for k, v in draft_weights.items()}
        nn_model.load_state_dict(
            draft_registry,
            override_quantization_encoding=True,
            weight_alignment=1,
            strict=False,
        )
        target_registry = {
            f"target.{k}": v for k, v in target.state_dict().items()
        }
        for name, weight in target.raw_state_dict().items():
            weight.name = f"target.{name}"
        weights_registry = {**target_registry, **draft_registry}

    name = _graph_name(pairing, speculative.speculative_method)
    with Graph(
        f"{name}_replay" if replay else name,
        input_types=call.input_types,
        module=module,
    ) as graph:
        graph.output(
            call.named_outputs(
                call(nn_model.decode_inputs(graph.inputs, call.kv_params))
            )
        )

    return SpecGraph(
        graph=graph,
        weights_registry=weights_registry,
        input_spec=nn_model.input_spec,
        synthetic_acceptance_length=call.synthetic_acceptance_length,
        input_tree=call.input_tree,
    )


@dataclass(frozen=True)
class _DriverCall:
    """A pairing's driver, the inputs its graph declares, and its call."""

    driver: SequentialDriver[Any] | BlockDriver[Any, Any]
    target_arch: str
    method: str
    target_config: Any
    kv_params: MultiKVCacheParams
    """The KV tree the graph declares among its KV inputs."""
    primary: str
    """The target's KV leaf the driver dispatches over."""
    penalties: Sequence[TensorType | BufferType]
    """The logit-penalty inputs, which end the graph's inputs."""
    input_types: Sequence[TensorType | BufferType]
    boundary_types: Sequence[TensorType]
    """A later pipeline stage's boundary inputs, the trailing inputs before
    the replay graph's own."""
    synthetic_acceptance_length: float | None = None
    """The mean accepted length the driver's synthetic verdict targets, or
    ``None`` when it verifies for real."""
    replay_count: int = 0
    """How many of the trailing inputs are the replay graph's own, which come
    after everything else."""
    ep_tree: object | None = None
    """The group that names the target's expert-parallel inputs, if one
    does."""

    @cached_property
    def input_tree(self) -> DecoderGraphInputs | None:
        """The graph's inputs named by group.

        Its leaves are :attr:`input_types`. A later stage's boundary is a
        ``stage_boundary`` group after the target's trailing groups. It is
        ``None`` for a signature with inputs no group names: penalties, the
        replay graph's own inputs, a target's unnamed trailing inputs,
        HiSparse inputs and expert-parallel inputs without :attr:`ep_tree`
        among them.
        """
        if self.penalties or self.replay_count:
            return None
        trailing = spec_adapters.trailing_input_tree(
            self.target_arch, self.method, self.target_config
        )
        if self.boundary_types:
            if trailing is None and spec_adapters.trailing_input_types(
                self.target_arch, self.method, self.target_config
            ):
                return None
            # A plain dict flattens in sorted key order, which would move
            # the boundary off the end of the graph's inputs.
            trailing = OrderedDict(
                [
                    *(trailing or {}).items(),
                    (
                        "stage_boundary",
                        StageBoundary(values=tuple(self.boundary_types)),
                    ),
                ]
            )
        return self.driver.input_tree(
            self.kv_params, ep=self.ep_tree, trailing=trailing
        )

    @property
    def arguments(self) -> tuple[Any, ...]:
        """What the fused module's ``forward`` takes.

        That is the named inputs as one argument, so an export records their
        names, or else each input.
        """
        if self.input_tree is None:
            return tuple(self.input_types)
        return (self.input_tree,)

    def named_outputs(
        self, outputs: Sequence[TensorValue]
    ) -> OrderedDict[
        str, SpecDecodeOutputs[TensorValue] | DebugOutputs[TensorValue]
    ]:
        """Names the driver's outputs in a ``spec`` group.

        A per-row verify's driver emits the drafts' scores and each row's
        verify length after the drafts, and a watermark its state last. The
        drivers emit the drafts as int32. A ``debug`` group follows when debug
        outputs were added while the graph was built.
        """
        per_row = self.driver.input_spec.include_per_row_verify
        named = spec_decode_outputs(
            outputs,
            scores=per_row,
            verify_lengths=per_row,
            watermark_states=self.driver.watermark_states
            if isinstance(self.driver, BlockDriver)
            else 0,
        )
        debug = debug_outputs()
        return OrderedDict(
            [*named.items(), *([] if debug is None else [("debug", debug)])]
        )

    def __call__(
        self,
        graph_inputs: Any,
        signal_buffers: Sequence[BufferValue] | None = None,
    ) -> Sequence[TensorValue]:
        """Runs the driver on the graph's decoded inputs.

        ``signal_buffers`` stands in for the declared ones, for a graph whose
        trace appends its own.
        """
        trailing = list(graph_inputs.trailing)
        split = len(trailing) - self.replay_count
        replay, trailing = trailing[split:], trailing[:split]
        split = len(trailing) - len(self.boundary_types)
        boundary, trailing = trailing[split:], trailing[:split]
        extra = spec_adapters.extra(
            self.target_arch, self.method, self.target_config, trailing
        )
        # The HiSparse inputs sit inside the canonical signature, so they
        # reach the target's call through the batch's ``extra`` like the
        # trailing ones do.
        if graph_inputs.hisparse:
            extra[HISPARSE_INPUTS] = [
                value.tensor for value in graph_inputs.hisparse
            ]
        if replay:
            extra.update(
                spec_adapters.replay_extra(
                    self.target_arch, self.method, self.target_config, replay
                )
            )
        if boundary:
            extra[STAGE_BOUNDARY] = [value.tensor for value in boundary]
        kv_tree = graph_inputs.kv_tree
        assert isinstance(kv_tree, Mapping)
        passthrough = _named_leaves(kv_tree[TARGET_KV])
        primary_leaf = passthrough.pop(self.primary)
        # A draft without a leaf of its own reads the target's. A draft
        # with several drives the one the target's primary is named for,
        # or its first, and reads the rest under ``draft_``.
        draft_leaf = primary_leaf
        if "draft" in kv_tree:
            draft_leaves = _named_leaves(kv_tree["draft"])
            draft_leaf = draft_leaves.pop(
                self.primary
                if self.primary in draft_leaves
                else next(iter(draft_leaves))
            )
            passthrough.update(
                (f"draft_{name}", leaves)
                for name, leaves in draft_leaves.items()
            )
        call_kwargs: dict[str, Any] = dict(
            tokens=graph_inputs.tokens,
            input_row_offsets=graph_inputs.input_row_offsets,
            draft_tokens=graph_inputs.draft_tokens,
            kv_collections=primary_leaf,
            draft_kv_collections=draft_leaf,
            passthrough_kv=passthrough,
            return_n_logits=graph_inputs.return_n_logits,
            signal_buffers=(
                graph_inputs.signal_buffers
                if signal_buffers is None
                else list(signal_buffers)
            ),
            host_input_row_offsets=graph_inputs.host_input_row_offsets,
            data_parallel_splits=graph_inputs.data_parallel_splits,
            batch_context_lengths=graph_inputs.batch_context_lengths,
            ep_inputs=graph_inputs.ep_inputs or None,
            seed=graph_inputs.seed,
            temperature=graph_inputs.temperature,
            top_k=graph_inputs.top_k,
            max_k=graph_inputs.max_k,
            top_p=graph_inputs.top_p,
            min_top_p=graph_inputs.min_top_p,
            in_thinking_phase=graph_inputs.in_thinking_phase,
            pinned_bitmask=graph_inputs.pinned_bitmask,
            wait_payload=graph_inputs.wait_payload,
            device_bitmask_scratch=graph_inputs.device_bitmask_scratch,
            vision_embeddings=graph_inputs.vision_embeddings,
            vision_scatter_indices=graph_inputs.vision_scatter_indices,
            extra=extra,
        )
        if graph_inputs.draft_probs_full is not None:
            call_kwargs["draft_probs_full"] = graph_inputs.draft_probs_full
        if graph_inputs.draft_probs_replicas is not None:
            call_kwargs["draft_probs_replicas"] = (
                graph_inputs.draft_probs_replicas
            )
        if self.penalties:
            call_kwargs["penalties"] = LogitPenalties.from_inputs(
                [v.tensor for v in trailing[-len(self.penalties) :]]
            )
        return self.driver(**call_kwargs)


def _proposer(
    target_arch: str,
    draft_arch: SupportedArchitecture,
    verify: Any,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
    huggingface_config: PreTrainedConfig,
) -> Any:
    """Returns what drives the draft, one token a step or a block at a time.

    A target adapter's proposer runs the draft on the target's own state, so
    it outranks a registered draft's proposer factory
    (``create_proposer`` or ``create_config_aware_proposer``), which is only a
    fallback for a target without one. The method's own proposer runs when
    neither does.
    """
    distributed = _takes_distributed_inputs(verify)
    proposer: Any
    if speculative.is_block_draft():
        proposer = spec_adapters.block_proposer(
            target_arch, verify, draft, draft_config, speculative
        )
    else:
        proposer = spec_adapters.sequential_proposer(
            target_arch, verify, draft, draft_config, speculative
        )
    # TODO(kathywu): Separate binding a draft to its target from selecting
    # its proposer, so a target adapter can't silently replace a registered
    # draft's.
    registration = draft_arch.draft
    if proposer is None and registration is not None:
        if registration.create_config_aware_proposer is not None:
            proposer = registration.create_config_aware_proposer(
                draft,
                draft_config,
                speculative=speculative,
                takes_distributed_inputs=distributed,
                target_text_config=huggingface_config.get_text_config(),
                huggingface_config=huggingface_config,
            )
        elif registration.create_proposer is not None:
            proposer = registration.create_proposer(
                draft,
                draft_config,
                speculative=speculative,
                takes_distributed_inputs=distributed,
                target_text_config=huggingface_config.get_text_config(),
            )
    if proposer is not None:
        return proposer
    if speculative.is_block_draft():
        return proposers.block_proposer(
            speculative,
            draft,
            draft_config,
            huggingface_config,
            distributed=distributed,
        )
    return proposers.sequential_proposer(
        speculative,
        draft,
        draft_config,
        huggingface_config,
        distributed=distributed,
    )


def _input_type_spec(
    pipeline_config: PipelineConfig,
    devices: Sequence[DeviceRef],
    target_arch: str,
    target: Any,
    *,
    distributed: bool,
    include_signal_buffers: bool,
    trace_owns_signal_buffers: bool,
    signal_buffer_index: int | None,
    thinking: bool,
    vision: bool,
    ep_tail_arity: int = 0,
) -> SpecDecodeInputTypeSpec:
    """Returns a fused graph's signature variation points.

    Two of them are the target *adapter's* to declare rather than the
    caller's: where its trace places the signal buffers, and whether it
    declares the expert-parallel collectives on an undistributed signature
    (an EP target at one attention replica). A registered decoder that takes
    each device's total context length, as it declares serving alone, takes
    it in the fused graph too. A spec built anywhere else has to go through
    this, or it can silently disagree with the graph the driver declares.

    Args:
        pipeline_config: The pipeline's config, for the data-parallel degree and
            the vision cache's width.
        devices: The graph's devices, in signature order.
        target_arch: The target's adapter architecture name.
        target: The built target module, which the adapter reads.
        distributed: Whether the signature is a data-parallel one.
        include_signal_buffers: Whether the graph takes the mesh's signals.
        trace_owns_signal_buffers: Whether a ``Module.compile`` trace appends
            them itself.
        signal_buffer_index: Where that trace inserts them, if not last.
        thinking: Whether the acceptance relaxes into a reasoning phase.
        vision: Whether the graph takes the vision cache's inputs.
        ep_tail_arity: How many inputs the target's collective tail declares,
            which the caller counts off the module it built. Recorded only for
            a tail that is actually declared.

    Returns:
        The spec the signature is declared from.
    """
    if signal_buffer_index is not None:
        # An adapter names the slot in an undistributed, text-only signature.
        # A distributed one declares the host offsets and the batch splits
        # ahead of it, and one that takes images each device's image rows.
        if distributed:
            signal_buffer_index += 2
        if vision:
            signal_buffer_index += 2 * len(devices)
    # The target's own collective tail, for an expert-parallel target at one
    # attention replica: it declares the buffers its forward reads without any
    # of the data-parallel scaffolding.
    ep_tail = not distributed and spec_adapters.ep_tail(target_arch, target)
    return SpecDecodeInputTypeSpec(
        devices=list(devices),
        distributed=distributed,
        data_parallel_degree=(
            pipeline_config.model.data_parallel_degree if distributed else 1
        ),
        include_signal_buffers=include_signal_buffers,
        trace_owns_signal_buffers=trace_owns_signal_buffers,
        signal_buffer_index=signal_buffer_index,
        include_in_thinking_phase=thinking,
        host_token_domain=spec_adapters.host_token_domain(target_arch),
        enable_vision=vision,
        vision_hidden_size=(
            pipeline_config.model.huggingface_config.get_text_config().hidden_size
            if vision
            else None
        ),
        ep_tail=ep_tail,
        ep_tail_arity=ep_tail_arity if ep_tail else 0,
        total_context_length=getattr(
            type(target), "takes_total_context_length", False
        ),
    )


def _driver_call(
    pipeline_config: PipelineConfig,
    kv_params: MultiKVCacheParams,
    devices: Sequence[DeviceRef],
    *,
    include_signal_buffers: bool,
    target: Any,
    target_config: Any,
    draft: Any,
    draft_config: Any,
    tap: TapSpec,
    trace_owns_signal_buffers: bool = False,
    signal_buffer_index: int | None = None,
    replay: bool = False,
) -> _DriverCall:
    """Builds the driver over the target and the draft, and its call.

    The arguments are :func:`build_spec_graph`'s. With
    ``trace_owns_signal_buffers`` the graph declares no signal buffers, for
    a module whose trace inserts its own, at ``signal_buffer_index`` or
    after every input. With ``replay`` the graph also takes the target's
    replay inputs, last of all.
    """
    pairing = _Pairing.from_pipeline_config(pipeline_config)
    target_arch = pairing.adapter_arch
    speculative = pipeline_config.speculative
    assert speculative is not None
    method = speculative.speculative_method
    assert method is not None
    structured_output = pipeline_config.needs_bitmask_constraints
    if structured_output and speculative.synthetic_acceptance_rate is not None:
        raise ValueError(
            "synthetic_acceptance_rate is incompatible with structured"
            " output: the synthetic acceptance path ignores token"
            " bitmasks. Pass --tool-parser none and leave"
            " --enable-structured-output off to benchmark it."
        )
    spec_adapters.check(target_arch, speculative, structured_output)
    if error := _stage_error(pipeline_config):
        raise ValueError(error)
    boundary_types = _stage_boundary_input_types(
        pipeline_config.model.pipeline_stage
    )
    # A reasoning model's drafts may be accepted under the relaxed
    # in-thinking rule.
    thinking = pipeline_config.runtime.reasoning_parser is not None and (
        spec_adapters.relaxed_thinking_acceptance(target_arch)
    )
    # A target that encodes its images in its own batching passes them
    # past the tail, so only one that encodes through the vision cache
    # takes the pipeline's vision inputs.
    vision = (
        _takes_images(pairing.target)
        and not _encodes_in_batching(pairing.target)
        and spec_adapters.takes_vision_inputs(
            target_arch, method, target_config
        )
    )
    huggingface_config = pipeline_config.model.huggingface_config
    verify = spec_adapters.verify_for(
        target_arch,
        target,
        target_config,
        tap,
        draft_config,
        method,
    )
    proposer = _proposer(
        target_arch,
        pairing.draft,
        verify,
        draft,
        draft_config,
        speculative,
        huggingface_config,
    )
    distributed = _takes_distributed_inputs(verify, proposer)
    # The target's collectives, whose width the spec records: this is the one
    # place the built module is in hand, and the signature's EP tail is
    # exactly these inputs.
    ep_input_types = spec_adapters.ep_input_types(target_arch, target)
    ep_tree = spec_adapters.ep_input_tree(target_arch, target)
    input_spec = _input_type_spec(
        pipeline_config,
        devices,
        target_arch,
        target,
        distributed=distributed,
        include_signal_buffers=include_signal_buffers,
        trace_owns_signal_buffers=trace_owns_signal_buffers,
        signal_buffer_index=signal_buffer_index,
        thinking=thinking,
        vision=vision,
        ep_tail_arity=len(ep_input_types),
    )
    # Last of all, so an export without them keeps every slot above.
    penalties = (
        LogitPenalties.input_types(devices[0])
        if speculative.logit_penalties
        else []
    )
    if penalties and speculative.is_block_draft():
        raise ValueError(
            "Logit penalties apply only to the verify of a draft that"
            f" proposes one token a step, and {method} drafts a block."
        )
    replay_types = (
        spec_adapters.replay_input_types(target_arch, method, target_config)
        if replay
        else []
    )
    driver_kwargs: dict[str, Any] = dict(
        target_model=target,
        draft_model=draft,
        input_spec=input_spec,
        speculative_config=speculative,
        enable_structured_output=structured_output,
        use_greedy_acceptance=speculative.use_greedy_acceptance,
        # Sizes the draft distributions under draft_proposal="sampled".
        vocab_size=huggingface_config.get_text_config().vocab_size,
        # The target's adapter opts its accept path into the folded index
        # glue; every target without the opt-in keeps the op chains.
        fold_index_glue=spec_adapters.fold_index_glue(target_arch),
        ep_input_types=ep_input_types,
        # The target's HiSparse tables follow the EP inputs, so an export
        # without them keeps every slot above and below.
        hisparse_input_types=spec_adapters.hisparse_input_types(
            target_arch, method, target_config
        ),
        # A later pipeline stage's boundary comes after the whole signature
        # the model takes unstaged.
        trailing_input_types=[
            *spec_adapters.trailing_input_types(
                target_arch, method, target_config
            ),
            *penalties,
            *boundary_types,
            *replay_types,
        ],
    )
    nn_model: SequentialDriver[Any] | BlockDriver[Any, Any]
    if speculative.is_block_draft():
        nn_model = BlockDriver(
            verify,
            proposer,
            relaxed_acceptance=thinking,
            # A block may hold more proposals than a step verifies.
            num_speculative_tokens=speculative.draft_width,
            ctx_at_draft_cache_length=getattr(
                proposer, "ctx_at_draft_cache_length", False
            ),
            # The target's adapter opts its per-row block verify into the
            # merged-rows host marker; the driver declares it only then.
            merged_rows_marker=spec_adapters.merged_rows_marker(
                target_arch, method
            ),
            watermark=spec_adapters.watermark(target_arch, method),
            **driver_kwargs,
        )
    else:
        nn_model = SequentialDriver(verify, proposer, **driver_kwargs)

    input_types = nn_model.input_types(kv_params)
    return _DriverCall(
        driver=nn_model,
        target_arch=target_arch,
        method=method,
        target_config=target_config,
        kv_params=kv_params,
        primary=spec_adapters.primary_kv(target_arch, method),
        penalties=penalties,
        input_types=input_types,
        boundary_types=boundary_types,
        synthetic_acceptance_length=(
            nn_model.acceptance_sampler.synthetic_acceptance_length
        ),
        replay_count=len(replay_types),
        ep_tree=ep_tree,
    )


class _SpecDecodeVisionPipelineModel(SpecDecodePipelineModel):
    """Serves the fused graph of a target that encodes images.

    The target builds its vision graph, which compiles beside the fused
    graph, and the target's batching runs it on each batch's new images, as
    it does when the target serves alone.
    """

    vision_model: Model

    def vision_metadata(self) -> VisionMetadata | None:
        """Returns the target's vision metadata.

        The fused graph takes the target's images. The target's hooks read
        the config it was built with, so they answer once the model loads.
        """
        target = _pipeline_model(self.pairing.target)
        config = self.arch_config_as(SpecDecodeArchConfig)
        return target.vision_metadata_for(self.pipeline_config, config.target)

    def vision_preprocess_spec(self) -> GraphSpec | None:
        """Returns the target's image preprocessing graph."""
        target = _pipeline_model(self.pairing.target)
        config = self.arch_config_as(SpecDecodeArchConfig)
        return target.vision_preprocess_spec_for(
            self.pipeline_config, config.target
        )

    def vision_preprocess_video_spec(self) -> GraphSpec | None:
        """Returns the target's video preprocessing graph."""
        target = _pipeline_model(self.pairing.target)
        config = self.arch_config_as(SpecDecodeArchConfig)
        return target.vision_preprocess_video_spec_for(
            self.pipeline_config, config.target
        )

    def pop_vision_metrics(self) -> VisionEncoderMetrics | None:
        """Returns and clears the target's image encoder metrics."""
        return self._batching.pop_vision_metrics()

    def pop_video_metrics(self) -> VideoEncoderMetrics | None:
        """Returns and clears the target's video encoder metrics.

        The pipeline reads video metrics only from its model.
        """
        return self._batching.pop_video_metrics()

    @traced
    def load_model(self, session: InferenceSession) -> Model:
        """Compiles the fused graph, then the target's vision graph.

        A pipeline stage serves text only, since the first stage merges the
        images into the hidden states it hands on, so it compiles no vision
        graph.
        """
        model = super().load_model(session)
        if self.pipeline_config.model.pipeline_stage is not None:
            return model
        context = ModelLoadContext.from_pipeline_model(self)
        builder = _module_builder(self.pairing.target)
        if isinstance(builder, RegisteredDecoderBuilder):
            self._load_registered_vision(builder, context, session)
            return model
        target = _pipeline_model(self.pairing.target)
        with CompilationTimer("vision model") as timer:
            # A target that names its vision graph's inputs exports them
            # named, so a serving engine binds them by group.
            spec = target.build_vision_spec(context)
            input_tree: Mapping[str, object] | None = None
            if spec is None:
                graph, weights_registry = target.build_vision_graph(context)
            else:
                graph = spec.trace()
                weights_registry = dict(spec.weights_registry())
                assert isinstance(spec.input_types, Mapping)
                input_tree = spec.input_types
            timer.mark_build_complete()
            compiled = session.compile_reusing_mefs(graph)
            self.vision_model = session.init(
                compiled, weights_registry=weights_registry
            )
        self.compiled_modules = {
            **self.compiled_modules,
            GraphRole.VISION: _graph_callable(
                graph, compiled, self.vision_model, input_tree
            ),
        }
        # The target's rules name its whole checkpoint, vision tower included.
        vision_entries = _weight_entries(
            target, context, self.arch_config_as(SpecDecodeArchConfig).target
        )
        if vision_entries:
            self.weight_naming = {
                **self.weight_naming,
                GraphRole.VISION: tuple(vision_entries),
            }
        self._batching.bind_vision_encoder(self.vision_model, session)
        return model

    def _load_registered_vision(
        self,
        builder: RegisteredDecoderBuilder,
        context: ModelLoadContext,
        session: InferenceSession,
    ) -> None:
        """Compiles a registered target's ``VISION`` module.

        It compiles as it does when the target serves alone, and its
        callable binds to the target's batching. A target whose ``VISION``
        module is turned off encodes no images, and its batching refuses
        them. A checkpoint that loads through rules names its weights.
        """
        with CompilationTimer("vision model"):
            spec = builder.build_vision(
                context,
                self.arch_config_as(SpecDecodeArchConfig).target,
                self.devices[0],
            )
            if spec is None:
                return
            roles = compile_and_init_graphs(session, {GraphRole.VISION: spec})
        vision = roles[GraphRole.VISION]
        self.vision_model = vision.engine_model
        self.compiled_modules = {
            **self.compiled_modules,
            GraphRole.VISION: vision,
        }
        if vision_entries := builder.vision_weight_entries(context):
            self.weight_naming = {
                **self.weight_naming,
                GraphRole.VISION: tuple(vision_entries),
            }
        self._batching.bind_vision_encoder(vision, session)


class _SpecDecodeVisionCachePipelineModel(_SpecDecodeVisionPipelineModel):
    """Serves a fused graph whose images go through the vision cache.

    The pipeline's vision cache encodes them with the target's batching.
    """

    model_config_cls: ClassVar[type[Any]] = _SpecDecodeVisionArchConfig

    @property
    def vision_encoding(self) -> SupportsVisionEncoding[Any] | None:
        """Returns the encoder when this speculative deployment takes images."""
        return self if self._batching._takes_images else None

    def pack_vision_inputs(
        self,
        selection: Sequence[tuple[Any, Sequence[ImageMetadata]]],
        devices: list[Device],
    ) -> object | None:
        """Packs the selected images as the target's batching does."""
        return self._batching.vision.pack_vision_inputs(selection, devices)

    def vision_execute(
        self,
        selection: Sequence[tuple[Any, Sequence[ImageMetadata]]],
        devices: list[Device],
        packed: object | None,
    ) -> VisionEncodeResult:
        """Encodes the selected images as the target's batching does."""
        return self._batching.vision.vision_execute(selection, devices, packed)

    def empty_vision_embeddings(self, devices: list[Device]) -> list[Buffer]:
        """Returns the target's embeddings for a batch with no new images."""
        return self._batching.vision.empty_vision_embeddings(devices)


class _SpecDecodeModuleV3PipelineModel(SpecDecodePipelineModel):
    """Serves the fused module of a target and draft that are ModuleV3.

    Both build their modules without weights, and one module that holds the
    two and runs the driver compiles with ``Module.compile`` and their
    checkpoints.
    """

    module_impl: ClassVar[str] = "modulev3"
    """What an exporter records as having built the graph. The pairing
    exists only when the target builds a ModuleV3 module, so the fused
    model is ModuleV3 by construction."""

    @traced
    def load_model(self, session: InferenceSession) -> Model:
        """Builds the draft and the target, then compiles the fused module."""
        start_checkpoint_prefetch(
            self.pipeline_config.model, self.pipeline_config.draft_model
        )
        config = self.arch_config_as(SpecDecodeArchConfig)
        modules = self._build_modules(session)
        _share_target_slots(modules)
        module = spec_decode_module(
            self.pipeline_config,
            config.kv_params,
            self.device_refs,
            target=modules.target,
            target_config=modules.target_config,
            draft=modules.draft,
            draft_config=modules.draft_config,
            tap=modules.tap,
        )
        trace = spec_adapters.graph_trace(
            self.pairing.adapter_arch, self.pipeline_config, self.max_batch_size
        )
        if trace is not None:
            model = self._load_traced(session, modules, module, trace)
            self._wire_batch_processor(model, config)
            return model
        call = module.driver_call()
        # Weights that weight entries name come from the checkpoints uncast.
        compiled = module.compile(
            *call.arguments,
            weights=_cast_to_parameter_dtypes(module, modules.weights),
            name=_graph_name(self.pairing, call.method),
            signal_buffer_index=call.driver.input_spec.signal_buffer_index,
            signals_group=tp_signals,
            custom_extensions=modules.custom_extensions(call.driver),
        )
        if call.input_tree is not None:
            self._batching.bind_input_tree(call.input_tree)
        config.input_spec = call.driver.input_spec
        self.export_synthetic_acceptance_length = (
            call.synthetic_acceptance_length
        )
        self.compiled_modules = {
            **self.compiled_modules,
            GraphRole.SPEC_DECODER: compiled,
        }
        model = compiled.engine_model
        self._wire_batch_processor(model, config)
        return model

    def _load_traced(
        self,
        session: InferenceSession,
        modules: _Modules,
        module: _SpecDecodeModule,
        trace: spec_adapters.SpecGraphTrace,
    ) -> Model:
        """Compiles the fused module as the target's adapter traces it.

        The graph takes its inputs and returns its outputs by group, so an
        export names them.

        Raises:
            ValueError: If the pairing's graph takes inputs no group names.
        """
        config = self.arch_config_as(SpecDecodeArchConfig)
        with trace.context():
            call = module.driver_call()
            input_tree = call.input_tree
            if input_tree is None:
                raise ValueError(
                    f"{self.pairing.adapter_arch} traces its fused graph"
                    " itself, which needs every input named by group"
                )
            traced = trace.trace(module, input_tree)
            # The traced module takes the named tree as its one argument.
            arguments: tuple[Any, ...] = (traced.input_tree,)
            spec = GraphSpec(
                traced.module,
                _graph_name(self.pairing, call.method),
                arguments,
                weights=_cast_to_parameter_dtypes(module, modules.weights),
                custom_extensions=modules.custom_extensions(call.driver),
                signal_buffer_index=call.driver.input_spec.signal_buffer_index,
            )
            compiled = compile_and_init_graphs(
                session,
                {GraphRole.SPEC_DECODER: spec},
                tile_based_fusion=trace.tile_based_fusion,
                k_major_matmul_weights=trace.k_major_matmul_weights,
            )[GraphRole.SPEC_DECODER]
            self.compiled_modules = {
                **self.compiled_modules,
                GraphRole.SPEC_DECODER: compiled,
            }
        config.input_spec = call.driver.input_spec
        limits = traced.step_limits
        assert limits is None or isinstance(limits, StepLimits)
        self.step_limits = limits
        self._host_inputs = traced.host_inputs
        # An export bounds the graph's per-step inputs through the batching.
        self._batching.bind_input_tree(OrderedDict(traced.input_tree))
        self._batching.dim_names = traced.dim_names
        return compiled.engine_model


class _SpecDecodeModuleV3VisionCachePipelineModel(
    _SpecDecodeVisionCachePipelineModel, _SpecDecodeModuleV3PipelineModel
):
    """Serves the fused module of a ModuleV3 pairing that takes images.

    The fused module compiles as any ModuleV3 pairing's does, and the
    target's vision graph beside it, whose images go through the vision
    cache.
    """


def _share_target_slots(modules: _Modules) -> None:
    """Shares the target's embedding and head onto a draft that reads them.

    A ModuleV3 draft that declares a slot without its own weights for it
    takes the target's module, which the fused module's state then yields
    under both names, so the draft's name binds the target's weight too.
    """
    target, draft = modules.target, modules.draft
    for slot in ("embed_tokens", "lm_head"):
        if getattr(draft, f"has_own_{slot}", False):
            continue
        if getattr(draft, slot, None) is None:
            continue
        found = _target_slot(target, slot)
        if found is None:
            continue
        path, module = found
        setattr(draft, slot, module)
        prefix = f"target.{path}."
        modules.weights.update(
            (f"draft.{slot}.{name.removeprefix(prefix)}", value)
            for name, value in list(modules.weights.items())
            if name.startswith(prefix)
        )


def _target_slot(target: Any, slot: str) -> tuple[str, Any] | None:
    """Returns the target's module for ``slot``, and its path.

    That is the target's own attribute, or else its one descendant of that
    name, as a registered decoder that wraps its language model holds it.
    """
    # TODO(kathywu): Replace the descendant search with a shared-slot
    # contract the registered decoder declares.
    if hasattr(target, slot):
        module = getattr(target, slot)
        return None if module is None else (slot, module)
    found = [
        (path, module)
        for path, module in target.descendants
        if path.rpartition(".")[2] == slot
    ]
    return found[0] if len(found) == 1 else None


class _SpecDecodeModule(ModuleV3[..., Mapping[str, Any]]):
    """The target, the draft and the driver, as the one module that compiles.

    Its weights are ``target.*`` and ``draft.*``. It takes the inputs its
    driver declares, as :attr:`_DriverCall.arguments` passes them; the
    traced graph appends the signal buffers of its mesh, which the
    realization context holds. It returns the driver's outputs in one
    ``spec`` group, as the graph API's fused graph does.
    """

    def __init__(
        self,
        target: ModuleV3[..., Any],
        draft: ModuleV3[..., Any],
        driver_call: Callable[..., _DriverCall],
    ) -> None:
        super().__init__()
        self.target = target
        self.draft = draft
        self._driver_call = driver_call

    def driver_call(self) -> _DriverCall:
        """Builds the driver over this module's target and draft.

        Built per trace rather than held, because compiling traces a copy of
        this module whose parameters are the graph's weights, and the driver
        must call that copy's layers.
        """
        return self._driver_call(target=self.target, draft=self.draft)

    def forward(self, *inputs: tree.Tree[Tensor]) -> Mapping[str, Any]:
        call = self.driver_call()
        graph_inputs = call.driver.decode_inputs(
            as_graph_values(tree.leaves(inputs, leaf=Tensor)), call.kv_params
        )
        signals = getattr(
            current_realization_context(None), "signal_buffers", None
        )
        outputs = call(
            graph_inputs, signal_buffers=list(signals) if signals else None
        )
        result: Mapping[str, Any] = as_tensors(call.named_outputs(outputs))
        return result


def spec_decode_module(
    pipeline_config: PipelineConfig,
    kv_params: MultiKVCacheParams,
    devices: Sequence[DeviceRef],
    *,
    target: ModuleV3[..., Any],
    target_config: Any,
    draft: ModuleV3[..., Any],
    draft_config: Any,
    tap: TapSpec,
) -> _SpecDecodeModule:
    """Holds a ModuleV3 target, its draft and their driver as one module.

    This is the module a ModuleV3 pairing compiles, with the signal
    buffers its graph takes on ``devices``.

    Args:
        pipeline_config: The pipeline config the two were built from.
        kv_params: The KV tree the target and the draft share.
        devices: The devices the target runs on.
        target: The target's built module.
        target_config: The config it was built from.
        draft: The draft's built module.
        draft_config: The config it was built from.
        tap: The hidden-state tap the target returns.
    """
    pairing = _Pairing.from_pipeline_config(pipeline_config)
    index = spec_adapters.signal_buffer_index(pairing.adapter_arch)
    # A one-device trace takes no signal buffers, so a graph that takes
    # them on every device count declares its own.
    declared = index is not None and len(devices) == 1
    return _SpecDecodeModule(
        target,
        draft,
        partial(
            _driver_call,
            pipeline_config,
            kv_params,
            devices,
            include_signal_buffers=_takes_signal_buffers(pairing, len(devices)),
            target_config=target_config,
            draft_config=draft_config,
            tap=tap,
            trace_owns_signal_buffers=not declared,
            signal_buffer_index=None if declared else index,
        ),
    )


def _takes_signal_buffers(pairing: _Pairing, n_devices: int) -> bool:
    model = pairing.target.pipeline_model
    always = (
        model is not None and issubclass(model, AlwaysSignalBuffersMixin)
    ) or spec_adapters.signal_buffer_index(pairing.adapter_arch) is not None
    return n_devices > 1 or always


@dataclass
class _EPRuntime:
    """Expert parallelism's runtime, which the target and the draft share.

    The first module to start it sizes its buffers. The draft builds first,
    and one that dispatches its own experts through them dispatches at
    least as wide as a quantized target. In virtual device mode, where
    NVSHMEM can't link, it only compiles the init graph.
    """

    session: InferenceSession
    mesh: Callable[[], DeviceMesh]
    """Returns the mesh of the pipeline's devices."""
    start_exchange: Callable[
        [InferenceSession, EPConfig, DeviceMesh], _EPStarted
    ]
    """Starts the exchange of the target's module API."""
    config: EPConfig | None = None
    """The config the exchange started with."""
    exchange: ExpertParallelExchange | None = None
    modules: dict[str, CompiledCallable[..., Any]] = field(default_factory=dict)
    """The init graph, by role, for ``compiled_modules``."""

    def start(self, ep_config: EPConfig) -> EPConfig:
        """Starts the runtime once, and gives ``ep_config`` its node ID."""
        if self.config is None:
            self.config, self.exchange, self.modules = self.start_exchange(
                self.session, ep_config, self.mesh()
            )
            return self.config
        ep_config.node_id = self.config.node_id
        return ep_config


def _named_leaves(node: Any) -> dict[str, list[Any]]:
    """A KV subtree's per-device leaves, keyed by their name in it."""
    leaf = (KVCacheInputsPerDevice, RecurrentStateInputsPerDevice)
    if not isinstance(node, Mapping):
        return {"": list(tree.leaves(node, leaf=leaf))}
    return {
        name: list(tree.leaves(child, leaf=leaf))
        for name, child in node.items()
    }
