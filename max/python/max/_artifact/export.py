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
"""Exports a pipeline to a ``.m`` pipeline artifact."""

from __future__ import annotations

import importlib
import json
import logging
import multiprocessing
import os
import signal
import tempfile
import time
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.context import SpawnProcess
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import huggingface_hub
from max import _core
from max._kv_cache_ops import (
    ATTN_DISPATCH_UNSET,
    AttnDispatchDesc,
    MLASparseKVForm,
)
from max.driver import CPU, Device, load_devices
from max.dtype import DType
from max.engine import InferenceSession, MefStore
from max.graph import SymbolicDim
from max.nn import kv_cache as nn_kv_cache
from max.nn.common_layers.context_parallel import (
    PCP_MAX_BATCH_CONTEXT,
    PCP_MIN_ROWS_PER_REQUEST,
    PCP_MIN_STEP_TOKENS,
)
from max.nn.kv_cache import (
    CacheLeafParamInterface,
    KVCacheParams,
    KVLeafRegion,
    MHAKVCacheParams,
    MLAKVCacheParams,
    MSAIndexKVCacheParams,
    MSAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
)
from max.pipelines.context import SamplingParams, SamplingParamsInput
from max.pipelines.kv_cache import PagedKVCacheManagerInterface
from max.pipelines.lib import SupportedArchitecture, memory_ledger
from max.pipelines.lib.arch_lookup import checkpoint_format_spec
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.graph_specs import (
    GraphRole,
    GraphSpec,
    compile_and_init_graphs,
    compile_roles_separately,
)
from max.pipelines.lib.interfaces import (
    PipelineModel,
    PipelineModelWithKVCache,
)
from max.pipelines.lib.interfaces.pipeline_model import _deployment_config
from max.pipelines.lib.memory_plan import MemoryPlan
from max.pipelines.lib.pipeline_args import PipelineArgs
from max.pipelines.lib.pipeline_parallel.build import (
    POSITIONAL_ROLES,
    plan_stages,
)
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    TARGET_KV,
    SpecDecodeArchConfig,
    SpecDecodePipelineModel,
    route_per_row_verify_layout_error,
    route_verifies_per_row,
    route_wires_head_score,
)
from max.pipelines.lib.pipeline_variants.text_generation import (
    TextGenerationPipelineInterface,
    scores_labels,
)
from max.pipelines.lib.registration_draft import (
    method_has_separate_checkpoint_drafter,
)
from max.pipelines.lib.registration_runtime import DeploymentConfig
from max.pipelines.lib.registry import PIPELINE_REGISTRY
from max.pipelines.lib.shape_dispatch import StepLimits
from max.pipelines.lib.tokenizer import resolve_token_id_bound
from max.pipelines.lib.weight_transform import (
    CheckpointRole,
    WeightEntry,
    WeightNaming,
)
from max.pipelines.modeling.types import (
    InputModality,
    PipelineTask,
    PipelineTokenizer,
)
from max.pipelines.speculative.config import (
    SpeculativeConfig,
    SpeculativeMethod,
)
from max.pipelines.speculative.decoder_replay import (
    checkpoint_decoder_replay,
    per_row_verify_replay_refusal,
)
from max.pipelines.speculative.spec_adapters import (
    draft_score_source_route_error,
    per_row_verify_route_error,
)
from max.pipelines.speculative.spec_width_policy import SpecWidthPolicy
from max.pipelines.weights.hf_utils import HuggingFaceRepo
from max.tensor.compilation import CompiledCallable
from max.tensor.compile_pool import _CompileTarget, _enter_worker
from max.tensor.sharding import BufferLayout, TensorLayout

from .batch_processor import BatchProcessorDims
from .block_diffusion import BlockDiffusionMetadata
from .engine_config import (
    CapturedHostInput,
    EngineCaptureConfig,
    EngineConfig,
    EngineParallelConfig,
    EnginePrefillContextParallel,
    EngineSamplingConfig,
    EngineSpeculativeConfig,
    EngineStepLimits,
    EngineWatermarkConfig,
    SpecGraphFacts,
)
from .format_spec import FormatSpec
from .kv_cache import (
    CacheDispatch,
    CheckpointEmptyAtPageBoundary,
    CheckpointNone,
    CheckpointWritten,
    ContextParallel,
    KVCache,
    KVCacheLayout,
    KVCacheQuantization,
    KVPoolLeaf,
    MHAKVCache,
    MLAKVCache,
    MSAIndexKVCache,
    MSAKVCache,
    RecurrentStateCache,
    RegionCheckpoint,
    SparseKVForm,
    StateRegion,
)
from .metadata import ARTIFACT_VERSION
from .model_artifact import ModelArtifact
from .overlap_helpers import (
    SpecFeed,
    artifact_helper_builds,
    attention_cache_count,
    compile_helpers,
    feed_signal_bytes,
)
from .pipeline_modules import PipelineModules
from .sampling_defaults import SamplingDefaults
from .serialization import artifact_path, read_metadata, serialize
from .tokenizer import Tokenizer
from .value_types import (
    ArtifactError,
    HuggingFaceRef,
    JsonValue,
    json_changes,
    treedef_to_json,
)
from .weight_census import CheckpointCensus, WeightCensus

logger = logging.getLogger("max.pipelines")


class _Vocabulary(Protocol):
    """A Hugging Face tokenizer's token ids."""

    def __len__(self) -> int: ...

    def get_vocab(self) -> dict[str, int]: ...


@runtime_checkable
class SupportsCompiledModules(Protocol):
    """A pipeline that keeps each role's compiled graph.

    The text-generation pipelines work this way.
    """

    @property
    def compiled_modules(self) -> Mapping[str, CompiledCallable[..., Any]]:
        """Each role's compiled graph, keyed by role."""
        ...


@runtime_checkable
class SupportsKVManager(Protocol):
    """A pipeline with a KV cache, as the text-generation pipelines have."""

    @property
    def kv_manager(self) -> PagedKVCacheManagerInterface:
        """The manager of the pipeline's KV cache."""
        ...


@runtime_checkable
class SupportsWeightNaming(Protocol):
    """A pipeline whose graphs' weights may be named by rules.

    The text-generation pipelines expose their model's
    :class:`~max.pipelines.lib.WeightEntry` lists this way.
    """

    @property
    def weight_naming(self) -> Mapping[str, Sequence[WeightEntry]]:
        """The entries that name each graph's weights, by role."""
        ...


def pipeline_modules(
    pipeline: SupportsCompiledModules, architecture: str
) -> PipelineModules:
    """Describes a built pipeline's compiled graphs, keyed by role.

    The graphs are the pipeline's ``compiled_modules``: a text-generation
    pipeline's model's ``graph_specs`` roles and its samplers.

    Args:
        pipeline: The built pipeline.
        architecture: The pipeline's architecture, named in errors.

    Returns:
        The graphs, ready to store as the artifact's ``model`` component.

    Raises:
        ArtifactError: If the pipeline registers no ``decoder`` or
            ``spec_decoder`` graph, which is the case until its pipeline
            model implements ``graph_specs``.
    """
    modules = pipeline.compiled_modules
    if not (GraphRole.DECODER in modules or GraphRole.SPEC_DECODER in modules):
        raise ArtifactError(
            f"{architecture} registers no decoder graph by role; its pipeline"
            " model must implement graph_specs before it can be exported"
        )
    # A GraphRole formats as its member name, so key by its value.
    return PipelineModules(
        {
            role.value if isinstance(role, GraphRole) else role: module
            for role, module in modules.items()
        }
    )


def vision_preprocess_modules(
    model: PipelineModel[Any, Any, Any],
) -> dict[str, CompiledCallable[..., Any]]:
    """Compiles a model's image and video preprocessing graphs, keyed by role.

    Serving never builds the graphs, so export compiles them on their own,
    for the CPU, after the pipeline.

    Args:
        model: The built pipeline model.

    Returns:
        The ``vision_preprocess`` and ``vision_preprocess_video`` graphs the
        model has, which may be none.
    """
    specs: dict[str, GraphSpec] = {
        role: spec
        for role, spec in (
            (GraphRole.VISION_PREPROCESS, model.vision_preprocess_spec()),
            (
                GraphRole.VISION_PREPROCESS_VIDEO,
                model.vision_preprocess_video_spec(),
            ),
        )
        if spec is not None
    }
    if not specs:
        return {}
    compiled = compile_and_init_graphs(InferenceSession(devices=[CPU()]), specs)
    return {GraphRole(role).value: compiled[role] for role in specs}


def model_artifact(
    modules: PipelineModules,
    pipeline_model: PipelineModel[Any, Any, Any] | None,
    batch_processor: BatchProcessorDims | None,
    *,
    engine_config: EngineConfig | None = None,
    kv_cache: KVCacheLayout | None = None,
    format_spec: FormatSpec | None = None,
    tokenizer: Tokenizer | None = None,
    sampling_defaults: SamplingDefaults | None = None,
    weight_loader: WeightNaming | None = None,
    weight_census: WeightCensus | None = None,
) -> ModelArtifact:
    """Assembles the artifact of a built pipeline's graphs.

    A pipeline with a ``vision`` graph also carries its model's vision
    metadata and its image and video preprocessing graphs, which a serving
    engine needs to lay out and preprocess media for that graph.

    Args:
        modules: The pipeline's graphs, keyed by role.
        pipeline_model: The text-generation pipeline's model, or ``None``
            for another pipeline.
        batch_processor: The bounds of the decoder's per-step dims.
        engine_config: The settings the pipeline is built with.
        kv_cache: The layout of the pipeline's KV cache, if it has one.
        format_spec: The FormatSpec document of the checkpoint it serves.
        tokenizer: The tokenizer the checkpoint is served with.
        sampling_defaults: The sampling a request that sets none gets.
        weight_loader: The entries that name each graph's weights.
        weight_census: The census of each checkpoint those entries name.

    Returns:
        The artifact to serialize.

    Raises:
        ArtifactError: If the model declares only one of its vision metadata
            and its image preprocessing graph, since a serving engine needs
            both to serve the ``vision`` graph.
    """
    vision = None
    if pipeline_model is not None and GraphRole.VISION in modules.roles:
        preprocess = vision_preprocess_modules(pipeline_model)
        vision = pipeline_model.vision_metadata()
        has_preprocess = GraphRole.VISION_PREPROCESS.value in preprocess
        if has_preprocess != (vision is not None):
            missing = (
                "vision metadata"
                if has_preprocess
                else "vision_preprocess graph"
            )
            raise ArtifactError(
                f"{type(pipeline_model).__qualname__} exports a vision graph"
                f" with no {missing}; a serving engine needs both to serve it"
            )
        modules = PipelineModules(
            {**modules.roles, **preprocess}, modules.stage_graphs
        )
    block_diffusion = None
    if pipeline_model is not None and "block_diffusion" in modules.roles:
        metadata = pipeline_model.block_diffusion_metadata()
        if metadata is None:
            raise ArtifactError(
                f"{type(pipeline_model).__qualname__} exports a"
                " block_diffusion graph but records no block-diffusion"
                " contract; a serving engine cannot run its denoise loop"
            )
        block_diffusion = BlockDiffusionMetadata.from_config(**metadata)

    return ModelArtifact(
        model=modules,
        tokenizer=tokenizer,
        format_spec=format_spec,
        engine_config=engine_config,
        kv_cache=kv_cache,
        batch_processor=batch_processor,
        weight_loader=weight_loader,
        weight_census=weight_census,
        vision=vision,
        sampling_defaults=sampling_defaults,
        block_diffusion=block_diffusion,
    )


def ships_overlap_helpers(
    devices: Sequence[Device], step_limits: StepLimits | None
) -> bool:
    """Returns whether an export onto ``devices`` ships the overlap helpers.

    Overlap scheduling runs only on accelerators, so a host-only artifact
    could never load the helpers. The engine refuses overlap for a graph
    that declares step limits, so such an artifact could never load them
    either.

    Args:
        devices: The devices the exported pipeline runs on.
        step_limits: The steps the pipeline's graph runs, or ``None`` when
            it runs any step.

    Returns:
        ``True`` if any device is an accelerator and the graph declares no
        step limits.
    """
    if step_limits is not None:
        return False
    return not all(device.is_host for device in devices)


def _takes_mrope_positions(graph: CompiledCallable[..., Any]) -> bool:
    """Returns whether ``graph`` takes 3-axis (M-RoPE) positions.

    Its input tree names them with an ``mrope_positions`` node, the group
    the serving engine stages them by.
    """

    def holds(node: object) -> bool:
        if isinstance(node, Mapping):
            if node.get("type") == "mrope_positions":
                return True
            return any(holds(child) for child in node.get("children", ()))
        return False

    return holds(treedef_to_json(graph.graph_signature()[1]))


_SHAPE = CapturedHostInput("shape")

CAPTURED_HOST_INPUTS: Mapping[str, CapturedHostInput] = {
    # The KV cache's host scalars and dispatch records, which MAX's KV
    # manager stages from the aligned batch characteristics
    # (``runtime_inputs(batch_characteristics=...)``).
    **{
        f"paged_kv.{name}": _SHAPE
        for name in (
            "max_prompt_length",
            "max_cache_length",
            "page_stride",
            "scales_page_stride",
            "attention_dispatch_metadata",
            "draft_attention_dispatch_metadata",
            "mla_num_partitions",
            "draft_mla_num_partitions",
            "mixed_step_split",
        )
    },
    # Summed context bounds, every row at the aligned cache length.
    "batch_context.length": _SHAPE,
    "batch_context.total_length": _SHAPE,
    # Uniform once every replica is padded to the captured rows.
    "ragged_batch.data_parallel_splits": _SHAPE,
    "ragged_batch.host_row_offsets": _SHAPE,
    "ragged_batch.host_input_row_offsets": _SHAPE,
    "ragged_batch.return_n_logits": _SHAPE,
    "ragged_batch.logit_rows": _SHAPE,
    # The graph waits on the handshake, then copies the bitmask from its
    # page-locked buffer.
    "token_bitmask.pinned_bitmask": CapturedHostInput("staged"),
    # The fused sampler's batch bounds, pinned at MAX's overlap pipeline's
    # capture values. max_k -1 is the whole vocabulary, the k a row asking for
    # none falls back to; the GPU kernel reads each row's top_p from the
    # device and never min_top_p, so 1.0 drops no row's top-p.
    "spec_decode.max_k": CapturedHostInput("pinned", -1),
    "spec_decode.min_top_p": CapturedHostInput("pinned", 1.0),
}
"""How a replay gets each host input of a group kind a graph may take,
keyed ``<group kind>.<field>``."""

_ROOT_LEAF_KINDS: Mapping[str, str] = {"decoder_inputs": "ragged_batch"}
"""The group kind the serving engine gives the leaves directly under a root of
each kind here. A decoder that takes ``DecoderGraphInputs`` holds ``tokens``
and ``return_n_logits`` as direct leaves, which the engine reads as
``ragged_batch`` fields (``input_tree`` in ``engine-batch``)."""


def serves_prefix_caching(arch: SupportedArchitecture | None) -> bool:
    """Whether an engine may serve ``arch`` with prefix caching.

    False only where the architecture itself requires prefix caching off,
    unless it serves prefix caching in artifacts anyway
    (``prefix_caching_in_artifacts``). A
    speculative pairing of a recurrent target turns it off for MAX Serve,
    whose pipeline checkpoints the recurrent state at page boundaries only;
    a serving engine that keeps its own checkpoints under speculation serves
    the prefix cache the checkpoint's architecture allows, so the pairing's
    requirement is not recorded.

    Args:
        arch: The checkpoint's architecture, or ``None`` when it is not
            registered.

    Returns:
        Whether the exported artifact records prefix caching as served.
    """
    return (
        arch is None
        or arch.prefix_caching_in_artifacts
        or arch.required_arguments.get("enable_prefix_caching") is not False
    )


def captured_host_inputs(
    graphs: Iterable[CompiledCallable[..., Any]],
) -> dict[str, CapturedHostInput]:
    """Returns how a replay gets the host inputs of ``graphs``' groups.

    Args:
        graphs: The graphs a serving engine captures.

    Returns:
        The entries of :data:`CAPTURED_HOST_INPUTS` whose group kind one of
        the graphs' input trees holds, the kind a root gives its direct
        leaves (:data:`_ROOT_LEAF_KINDS`) included.
    """
    kinds: set[str] = set()

    def collect(node: object) -> None:
        if isinstance(node, Mapping):
            if isinstance(kind := node.get("type"), str):
                kinds.add(kind)
                if leaf_kind := _ROOT_LEAF_KINDS.get(kind):
                    kinds.add(leaf_kind)
            for child in node.get("children", ()):
                collect(child)

    for graph in graphs:
        collect(treedef_to_json(graph.graph_signature()[1]))
    return {
        name: how
        for name, how in CAPTURED_HOST_INPUTS.items()
        if name.partition(".")[0] in kinds
    }


_SPEC_FEED_SOURCES: tuple[tuple[str, DType], ...] = (
    ("num_accepted", DType.int64),
    ("next_tokens", DType.int32),
    ("next_draft_tokens", DType.int32),
)
"""The name and dtype of each ``spec_decoder`` output the spec feeds read,
in output order."""


def pipeline_overlap_helpers(
    pipeline_config: PipelineConfig,
    pipeline_model: PipelineModel[Any, Any, Any],
    modules: PipelineModules,
    kv_params: CacheLeafParamInterface | None,
) -> dict[str, CompiledCallable[..., Any]]:
    """Compiles the overlap feed a serving engine loads, by role.

    The feed is sized from the pipeline's devices, its data-parallel
    degree, the attention caches in its KV tree, whether its forward
    takes 3-axis positions, and the signal buffers its ``spec_decoder``
    graph takes, which the feed broadcasts over. A speculative pipeline's feed also lands the
    int32 drafts its ``spec_decoder`` graph returns and, when it verifies a
    per-row prefix, their scores; a sampled decoder's lands tokens only.

    Args:
        pipeline_config: The pipeline's configuration.
        pipeline_model: The built pipeline model, whose devices the feed
            compiles for.
        modules: The pipeline's graphs, keyed by role.
        kv_params: The pipeline's KV cache parameters, if it has a cache.

    Returns:
        The feed's graph, keyed by its
        :class:`~.overlap_helpers.HelperRole`, to store beside the
        pipeline's own roles.
    """
    spec_decoder = modules.roles.get(GraphRole.SPEC_DECODER.value)
    forward = spec_decoder or modules.roles[GraphRole.DECODER.value]
    outputs = forward.out_layouts
    # The spec feeds read a speculative graph's first three outputs at
    # these dtypes.
    if spec_decoder is not None:
        for slot, (name, dtype) in enumerate(_SPEC_FEED_SOURCES):
            if slot < len(outputs) and outputs[slot].dtype != dtype:
                raise ArtifactError(
                    f"the spec_decoder graph returns {name} as"
                    f" {outputs[slot].dtype.name}, but the artifact's spec"
                    f" feeds read {dtype.name}"
                )
    feed = SpecFeed(
        tp=len(pipeline_model.devices),
        kv_groups=attention_cache_count(kv_params)
        if kv_params is not None
        else 0,
        dp=pipeline_config.model.data_parallel_degree,
        positions=_takes_mrope_positions(forward),
        drafts=spec_decoder is not None,
        signal_bytes=feed_signal_bytes(
            spec_decoder, len(pipeline_model.devices)
        )
        if spec_decoder is not None
        else 0,
    )
    return compile_helpers(
        pipeline_model.devices,
        artifact_helper_builds(
            feed,
            per_row_verify=(
                pipeline_config.speculative is not None
                and pipeline_config.speculative.per_row_verify
            ),
        ),
    )


def batch_processor_dims(
    model: PipelineModelWithKVCache[Any], decoder: CompiledCallable[..., Any]
) -> BatchProcessorDims | None:
    """Bounds each symbolic dim of the decoder's per-step inputs.

    Buffers are the inputs an owner allocates once for the model's lifetime,
    such as KV pages or a state pool, and sizes itself. Every other input is
    staged each step, so the serving engine needs the largest size of its
    dims, which :func:`per_step_dims` lists.

    Args:
        model: The built pipeline model.
        decoder: Its compiled decoder.

    Returns:
        The bounds, or ``None`` when the model has not named its graph
        inputs to its batch processor.
    """
    processor = model.batch_processor
    if processor is None or processor.input_tree is None:
        return None
    dims = [
        dim
        for dim in per_step_dims(decoder.in_layouts)
        if dim not in _BOOT_BOUND_DIMS
    ]
    bounds = dict(processor.max_dims(dims, model.kv_params))
    # A text watermark whose state layout depends on an export-time size
    # names that size, which the engine reads to lay the state out.
    bounds.update(getattr(model, "watermark_dims", None) or {})
    return BatchProcessorDims(bounds, processor.runtime.logit_row_kind)


# The engine binds the HiSparse host mirror once at boot, at the size
# --hisparse-host-gb asks for, so its dim has no per-step maximum.
_BOOT_BOUND_DIMS = frozenset({"hisparse_mirror_bytes"})


def per_step_dims(layouts: Sequence[TensorLayout]) -> list[str]:
    """Returns each symbolic dim of a non-buffer input, in first use."""
    return list(
        {
            dim.name: None
            for layout in layouts
            if not isinstance(layout, BufferLayout)
            for dim in layout.shape
            if isinstance(dim, SymbolicDim)
        }
    )


def _verify_facts(
    pipeline: object,
    kv_cache: KVCacheLayout | None = None,
    speculative_method: SpeculativeMethod | None = None,
) -> SpecGraphFacts | None:
    """Returns the fused graph's verify facts off the built pipeline model.

    A fused spec-decode model built outside ``SpecDecodePipelineModel``
    (MiniMax-M3 with its DSpark draft) states them as
    ``export_verify_facts``. ``None`` for a pipeline whose model is not a
    fused spec-decode one, or one that states none.
    """
    if not isinstance(pipeline, TextGenerationPipelineInterface):
        return None
    model = pipeline._pipeline_model
    if not isinstance(model, SpecDecodePipelineModel):
        facts = getattr(model, "export_verify_facts", None)
        return facts if isinstance(facts, SpecGraphFacts) else None
    draft_query_len = None
    if kv_cache is not None and any(
        type(cache) is MHAKVCache and cache.num_q_heads is not None
        for cache in kv_cache.caches
    ):
        signature = model.arch_config_as(SpecDecodeArchConfig).input_spec
        if signature is None:
            raise ArtifactError(
                "the fused graph has no built input specification"
            )
        draft_query_len = signature.draft_query_len
    # The model's own config names the method; a spec'd test double or a
    # model without one falls back to the caller's.
    speculative = getattr(model, "pipeline_config", None)
    method = (
        speculative.speculative.speculative_method
        if speculative is not None and speculative.speculative is not None
        else speculative_method
    )
    return SpecGraphFacts(
        verify_takes_prefill_rows=model.verify_takes_prefill_rows,
        verify_commits_long_rows=model.verify_commits_long_rows,
        successor_replay=model.successor_replay,
        draft_query_len=draft_query_len,
        drafter_checkpoint=method_has_separate_checkpoint_drafter(method),
        synthetic_acceptance_length=model.export_synthetic_acceptance_length,
        watermark_profile=model.watermark_profile,
    )


def pipeline_parallel_config(
    pipeline_config: PipelineConfig,
    num_devices: int,
    context_parallel: ContextParallel | None = None,
    prefill_context_parallel: bool = False,
) -> EngineParallelConfig:
    """Returns how a pipeline splits its work across its devices.

    The decode context degree and interleave are the caches' split, not the
    configuration's flags: an architecture that builds no DCP caches serves
    every position on every rank whatever the flags ask.

    Args:
        pipeline_config: The pipeline's configuration.
        num_devices: The devices the pipeline runs on.
        context_parallel: How the caches split token positions, or ``None``
            when none splits them.
        prefill_context_parallel: Whether prefill steps split their rows
            over the decode context ranks.

    Returns:
        The engine config's ``parallel`` section.

    Raises:
        ArtifactError: If the replicas don't divide the devices, or the
            degrees don't fit together.
    """
    model = pipeline_config.model
    dp = model.data_parallel_degree
    if dp < 1 or num_devices % dp:
        raise ArtifactError(
            f"{dp} data-parallel replicas do not divide {num_devices} devices"
        )
    dcp = 1 if context_parallel is None else context_parallel.degree
    return EngineParallelConfig(
        dp=dp,
        tp=num_devices // dp,
        ep=pipeline_config.runtime.ep_size,
        dcp=dcp,
        pcp=dcp if prefill_context_parallel else 1,
        dcp_interleave=1
        if context_parallel is None
        else context_parallel.interleave,
    )


def pipeline_speculative_config(
    pipeline_config: PipelineConfig,
    max_batch_size: int,
    verify_facts: SpecGraphFacts | None = None,
) -> EngineSpeculativeConfig | None:
    """Returns a pipeline's speculative-decoding facts.

    The verify widths are the ones the pipeline's width policy can produce;
    a decode step's width of 0, which skips the drafter, is one of them; a
    mixed step's 0, which verifies nothing, is recorded only as its
    ``mixed_verify_width``. A width policy that declares adaptive widths
    also records its ladder and the batch size it waits for.

    Args:
        pipeline_config: The pipeline's configuration.
        max_batch_size: The planned batch size per replica, which the width
            schedule covers.
        verify_facts: The fused graph's verify facts, read off the built
            spec-decode pipeline model; ``None`` for a pipeline without one.

    Returns:
        The engine config's ``speculative`` section, or ``None`` for a
        pipeline that doesn't decode speculatively.

    Raises:
        ArtifactError: If the configuration asks for a synthetic verdict
            the built graph does not record, or the reverse.
    """
    speculative = pipeline_config.speculative
    if speculative is None:
        return None
    # The config keeps a speculative section only when a method is set.
    assert speculative.speculative_method is not None
    facts = (
        SpecGraphFacts(False, False, False)
        if verify_facts is None
        else verify_facts
    )
    # A serving engine refuses a synthetic graph unless its operator passes
    # the recorded length, so the record must describe the built graph.
    if (speculative.synthetic_acceptance_rate is None) != (
        facts.synthetic_acceptance_length is None
    ):
        rate = speculative.synthetic_acceptance_rate
        if rate is not None:
            raise ArtifactError(
                f"--synthetic-acceptance-rate {rate} needs a graph with a"
                " synthetic verdict, but this architecture's graph records"
                " no synthetic acceptance length"
            )
        raise ArtifactError(
            "the built graph's synthetic acceptance length"
            f" {facts.synthetic_acceptance_length} has no"
            " --synthetic-acceptance-rate to match"
        )
    depth = speculative.draft_width
    # A graph that verifies beside prefill rows records its mixed width: the
    # serving engine decides at boot whether to serve mixed steps, and a
    # recorded width of 0 would rule them out for it.
    policy = SpecWidthPolicy.from_config(
        speculative,
        depth,
        max_batch_size,
        mixed_steps_verify=facts.verify_takes_prefill_rows,
    )
    block = speculative.is_block_draft()
    draft_query_len = facts.draft_query_len
    if draft_query_len is None:
        draft_query_len = depth if block else 1
    return EngineSpeculativeConfig(
        speculative_method=speculative.speculative_method,
        num_speculative_tokens=depth,
        draft_proposal=speculative.draft_proposal,
        acceptance_mode=(
            "greedy" if speculative.use_greedy_acceptance else "stochastic"
        ),
        reasoning_parser=pipeline_config.runtime.reasoning_parser,
        draft_query_len=draft_query_len,
        proposer="block" if block else "sequential",
        verify_widths=tuple(
            sorted(
                {
                    *policy.decode_widths(max_batch_size),
                    *([policy.mixed] if policy.mixed else []),
                }
            )
        ),
        mixed_verify_width=(
            policy.max_mixed_width if facts.verify_takes_prefill_rows else None
        ),
        verify_takes_prefill_rows=facts.verify_takes_prefill_rows,
        verify_commits_long_rows=facts.verify_commits_long_rows,
        successor_replay=facts.successor_replay,
        per_row_verify=speculative.per_row_verify,
        # The ladder the runtime controller chooses among, with the batch
        # size it waits for; a static width policy records neither.
        adaptive_verify_widths=(
            None if policy.adaptive is None else tuple(policy.adaptive)
        ),
        # A floor of 1 is no floor, so the sidecar records none.
        adaptive_verify_min_batch_size=(
            None
            if policy.adaptive is None or policy.adaptive_min_batch_size <= 1
            else policy.adaptive_min_batch_size
        ),
        drafter_checkpoint=facts.drafter_checkpoint,
        synthetic_acceptance_length=facts.synthetic_acceptance_length,
    )


def verify_step_prefill_budget(
    max_batch_input_tokens: int,
    max_batch_size: int,
    num_speculative_tokens: int,
) -> int:
    """The prefill tokens a speculative step leaves room for, per replica.

    The serving engine fills its prefill budget with prompt tokens alone;
    each decode row of a verify step then adds its anchor token and its
    ``num_speculative_tokens`` drafts on top. A step therefore holds the
    budget plus ``max_batch_size * (num_speculative_tokens + 1)`` rows, and
    an expert-parallel graph sizes its dispatch at the compiled capacity, so
    the budget is what the capacity leaves after a full batch of those rows.

    Raises:
        ArtifactError: If the capacity does not hold a full batch of them.
    """
    budget = max_batch_input_tokens - max_batch_size * (
        num_speculative_tokens + 1
    )
    if budget <= 0:
        raise ArtifactError(
            f"the compiled input capacity {max_batch_input_tokens} does not"
            f" hold {max_batch_size} verify rows of"
            f" {num_speculative_tokens + 1} tokens"
        )
    return budget


def _whole_page_prefill_tokens(prefill_tokens: int, page_size: int) -> int:
    """Returns the prefill tokens of a step rounded down to whole KV pages.

    The serving engine starts each prefill chunk where the last one ended,
    so chunks of whole pages start every chunk on a page.

    Raises:
        ArtifactError: If the tokens are less than one page.
    """
    rounded = prefill_tokens // page_size * page_size
    if rounded == 0:
        raise ArtifactError(
            "the architecture sets prefill_chunks_start_on_pages, so a step"
            f" must take at least one {page_size}-token KV page of prefill"
            f" tokens, not {prefill_tokens}. Raise --prefill-token-budget or"
            f" --max-batch-input-tokens to at least {page_size}"
        )
    logger.warning(
        "Rounding the prefill token budget from %d down to %d, a whole"
        " number of %d-token KV pages, since the architecture starts every"
        " prefill chunk on a page",
        prefill_tokens,
        rounded,
        page_size,
    )
    return rounded


def exchanges_experts(
    config: PipelineConfig, arch: SupportedArchitecture | None
) -> bool:
    """Returns whether *arch*'s expert parallelism exchanges tokens.

    The exchange dispatches tokens between devices at run time. A
    deployment config that turns ``expert_parallel_communication`` off
    keeps every token on every device and holds whole experts on each, so
    no step dispatches tokens. A speculative pairing runs its target's
    expert parallelism.

    Args:
        config: The config *arch* is built with.
        arch: The architecture built, or ``None`` when unknown, which counts
            as exchanging.
    """
    if arch is None:
        return True
    model_config = _deployment_config(config, arch)
    return not (
        isinstance(model_config, type)
        and issubclass(model_config, DeploymentConfig)
        and not model_config.expert_parallel_communication
    )


def pipeline_engine_config(
    pipeline_config: PipelineConfig,
    memory_plan: MemoryPlan,
    *,
    verify_facts: SpecGraphFacts | None = None,
    prefix_caching: bool = True,
    prefill_token_budget: int | None = None,
    prefill_capture_tokens: int = 0,
    context_parallel: ContextParallel | None = None,
    prefill_context_parallel: EnginePrefillContextParallel | None = None,
    host_inputs: Mapping[str, CapturedHostInput] | None = None,
    pipeline_partition: Sequence[int] | None = None,
    step_limits: StepLimits | None = None,
    label_scores: bool = False,
    prefill_chunks_start_on_pages: bool = False,
    expert_exchange: bool = True,
) -> EngineConfig:
    """Returns the settings a pipeline is built with, for its artifact.

    The batch size, maximum length, batch token cap and devices come from the
    memory plan the pipeline is built with: the configuration holds only what
    was asked for, which planning resolves or lowers.

    Graphs without step limits capture every decode batch size up to the
    planned one, for every architecture: MAX Serve's
    ``supports_device_graph_capture`` is its own serving policy, and the
    engine serving the artifact decides which steps it can capture.

    Args:
        pipeline_config: The pipeline's configuration.
        memory_plan: The memory plan the pipeline is built with.
        verify_facts: The fused graph's verify facts, read off the built
            spec-decode pipeline model; ``None`` for a pipeline without one.
        prefix_caching: Whether the architecture serves prefix caching;
            ``False`` where its ``required_arguments`` turn it off.
        prefill_token_budget: The scheduler's prefill tokens per replica,
            excluding draft rows; ``None`` derives them from the compiled
            input capacity: all of it, or for a speculative expert-parallel
            pipeline with an expert exchange what
            :func:`verify_step_prefill_budget` leaves. It doesn't change that
            capacity.
        prefill_capture_tokens: The most tokens a captured prefill step
            holds, capped at the prefill tokens a step takes; 0 captures
            no prefill step.
        context_parallel: How the caches split token positions across a
            decode context parallel group, or ``None`` when no cache splits
            them. It sets ``parallel.dcp`` and ``parallel.dcp_interleave``.
        prefill_context_parallel: When a prefill step takes the PCP path,
            or ``None`` for graphs without one. With it, ``parallel.pcp`` is
            the decode context degree.
        host_inputs: How a replay gets each host input the captured graphs
            read (:func:`captured_host_inputs`).
        pipeline_partition: Each stage's decoder layer count, for a decoder
            cut into pipeline stages, or ``None`` for the whole decoder.
        step_limits: The steps the pipeline model's graphs run, as its
            ``step_limits`` declares, or ``None`` for graphs that run any
            step. A graph with step limits captures nothing.
        label_scores: Whether the pipeline's sampler role scores labels
            (:func:`scores_labels`) instead of sampling tokens.
        prefill_chunks_start_on_pages: Whether the architecture starts
            every prefill chunk on a KV page. The prefill tokens a step
            takes are then rounded down to whole pages and recorded as the
            budget.
        expert_exchange: Whether expert parallelism exchanges tokens
            between devices at run time (:func:`exchanges_experts`). Only
            an exchange sizes its dispatch at the compiled capacity.

    Returns:
        The artifact's ``engine_config`` component.

    Raises:
        ArtifactError: If the plan has no maximum length, as for a pipeline
            with no language model, or the settings don't fit together.
    """
    max_length = memory_plan.planned_max_length
    if max_length is None:
        raise ArtifactError("the memory plan sets no maximum length")
    runtime = pipeline_config.runtime
    devices = memory_plan.require_device_specs()
    max_batch_size = memory_plan.planned_max_batch_size
    capacity = runtime.max_batch_input_tokens
    parallel = pipeline_parallel_config(
        pipeline_config,
        len(devices),
        context_parallel,
        prefill_context_parallel is not None,
    )
    speculative = pipeline_config.speculative
    if (
        prefill_token_budget is None
        and speculative is not None
        and speculative.speculative_method is not None
        and parallel.ep > 1
        and expert_exchange
    ):
        prefill_token_budget = verify_step_prefill_budget(
            capacity, max_batch_size, speculative.draft_width
        )
    prefill_tokens = (
        capacity if prefill_token_budget is None else prefill_token_budget
    )
    if prefill_chunks_start_on_pages:
        page_size = pipeline_config.model.kv_cache.kv_cache_page_size
        if prefill_tokens % page_size:
            prefill_tokens = _whole_page_prefill_tokens(
                prefill_tokens, page_size
            )
            prefill_token_budget = prefill_tokens
    return EngineConfig(
        max_batch_size=max_batch_size,
        max_length=max_length,
        max_batch_input_tokens=capacity,
        prefill_token_budget=prefill_token_budget,
        max_batch_total_tokens=memory_plan.planned_max_batch_total_tokens,
        devices=devices,
        parallel=parallel,
        capture=EngineCaptureConfig(
            prefill_max_tokens=0
            if step_limits is not None
            else min(prefill_capture_tokens, prefill_tokens),
            host_inputs=dict(host_inputs or {}),
        ),
        sampling=_engine_sampling(pipeline_config, label_scores),
        prefix_caching=prefix_caching,
        speculative=pipeline_speculative_config(
            pipeline_config, max_batch_size, verify_facts
        ),
        prefill_context_parallel=prefill_context_parallel,
        pipeline_partition=tuple(pipeline_partition)
        if pipeline_partition is not None
        else None,
        step_limits=None
        if step_limits is None
        else engine_step_limits(step_limits),
        watermark=None
        if verify_facts is None or verify_facts.watermark_profile is None
        else EngineWatermarkConfig(profile=verify_facts.watermark_profile),
    )


def _engine_sampling(
    pipeline_config: PipelineConfig, label_scores: bool
) -> EngineSamplingConfig:
    """Returns the optional inputs the pipeline's sampling graphs take.

    A label-scoring sampler (``label_scores``) takes none of a token
    sampler's.
    """
    if label_scores:
        return EngineSamplingConfig(
            needs_bitmask_constraints=False,
            enable_variable_logits=False,
            enable_penalties=False,
            enable_min_tokens=False,
            label_scores=True,
        )
    sampling = pipeline_config.sampling
    return EngineSamplingConfig(
        needs_bitmask_constraints=pipeline_config.needs_bitmask_constraints,
        enable_variable_logits=sampling.enable_variable_logits,
        enable_penalties=sampling.enable_penalties,
        enable_min_tokens=sampling.enable_min_tokens,
    )


def _position_split(kv_cache: KVCacheLayout | None) -> ContextParallel | None:
    """Returns how the attention caches split token positions across ranks.

    ``None`` when none splits them. Every attention cache splits them alike,
    which a serving engine checks against ``parallel`` when it loads.
    """
    if kv_cache is None:
        return None
    return next(
        (
            cache.context_parallel
            for cache in kv_cache.caches
            if isinstance(cache, MHAKVCache | MLAKVCache)
            and cache.context_parallel is not None
        ),
        None,
    )


def _splits_positions(kv_cache: KVCacheLayout | None) -> bool:
    """Returns whether any cache splits token positions across ranks."""
    return _position_split(kv_cache) is not None


def _warn_unhonored_context_parallel(
    pipeline_config: PipelineConfig,
    architecture: str,
    kv_cache: KVCacheLayout | None,
) -> None:
    """Warns when the export asks for context parallelism its caches lack.

    Only an architecture that builds DCP caches reads the flags; any other
    exports unsplit caches, which a serving engine serves unsplit.
    """
    model = pipeline_config.model
    if (
        model.decode_context_parallel_degree > 1
        or model.prefill_context_parallel
    ) and not _splits_positions(kv_cache):
        logger.warning(
            "%s does not split its KV cache by token position, so its"
            " artifact ignores the context parallel flags and serves every"
            " position on every rank.",
            architecture,
        )


def _check_hisparse_offload(
    pipeline_config: PipelineConfig,
    architecture: str,
    kv_cache: KVCacheLayout | None,
) -> None:
    """Refuses a HiSparse export whose architecture built no host mirror.

    An architecture that doesn't read ``hisparse_offload`` builds its usual
    graphs, which a serving engine would boot without the mirror asked for.
    """
    offloaded = [
        leaf.leaf_id
        for cache in (kv_cache.caches if kv_cache is not None else ())
        for leaf in cache.leaves
        if leaf.sparse_offload
    ]
    assert len(offloaded) <= 1, f"more than one sparse leaf: {offloaded}"
    if pipeline_config.model.kv_cache.hisparse_offload and not offloaded:
        raise ArtifactError(
            f"--hisparse-offload asks for a host mirror, but {architecture}"
            " builds no sparse latent cache that offloads to one. Only the"
            " GLM-5.x and DeepSeek-V3.2 ModuleV3 architectures do: export"
            " with --prefer-module-v3, or leave --hisparse-offload off."
        )


def _prefill_context_parallel(
    pipeline_config: PipelineConfig, kv_cache: KVCacheLayout | None
) -> EnginePrefillContextParallel | None:
    """Returns when a prefill step takes the PCP path, for its artifact.

    ``None`` unless the export asks for PCP and its caches split positions:
    PCP splits prefill rows over DCP groups, and only an architecture that
    builds DCP caches builds the PCP path.
    """
    if not pipeline_config.model.prefill_context_parallel:
        return None
    if not _splits_positions(kv_cache):
        return None
    return EnginePrefillContextParallel(
        min_step_tokens=PCP_MIN_STEP_TOKENS,
        min_rows_per_request=PCP_MIN_ROWS_PER_REQUEST,
        max_batch_context=PCP_MAX_BATCH_CONTEXT,
    )


def engine_step_limits(limits: StepLimits) -> EngineStepLimits:
    """Returns the step limits an artifact records for ``limits``.

    The batch caps are the rows and tokens of the largest step the limits
    hold.

    Raises:
        ArtifactError: If the limits hold no step, or rows of more than one
            token, which Mach's scheduler does not run.
    """
    if any(n != 1 for n in limits.rows_by_row_tokens):
        raise ArtifactError(
            f"step_limits rows_by_row_tokens {dict(limits.rows_by_row_tokens)}"
            " must hold only one-token rows"
        )
    rows = max(
        limits.rows_by_row_tokens.get(1, 0), int(limits.one_row_tokens > 0)
    )
    if rows == 0:
        raise ArtifactError("the graph's step limits hold no step")
    tokens = max(rows, limits.one_row_tokens)
    return EngineStepLimits(
        one_row_tokens=limits.one_row_tokens,
        rows_by_row_tokens=dict(limits.rows_by_row_tokens),
        max_batch_size=rows,
        max_batch_input_tokens=tokens,
    )


_SPARSE_KV_FORMS: dict[MLASparseKVForm, SparseKVForm] = {
    MLASparseKVForm.PLAIN: "plain",
    MLASparseKVForm.SCALED_FP8: "scaled_fp8",
    MLASparseKVForm.NVFP4: "nvfp4",
}


def pipeline_kv_cache(params: CacheLeafParamInterface) -> KVCacheLayout:
    """Returns the KV cache a pipeline's graphs are built for, for its artifact.

    Each cache in the tree is recorded with every parameter its graphs are
    built with and the pool leaves it occupies, in the order the graphs take
    the caches as inputs and named by its path in the tree. A pool leaf is
    named by the cache it holds, not by where the graph takes it, so every
    artifact that holds a cache names its leaves alike: a spec decoding
    tree's target caches, under :data:`TARGET_KV`, record the leaf ids the
    target's own tree gives them.

    Args:
        params: The pipeline's KV cache parameters.

    Returns:
        The artifact's ``kv_cache`` component.

    Raises:
        ArtifactError: If the tree holds a cache of a type the component
            doesn't record.
    """
    caches = tuple(_caches(params, "", ""))
    recorded = [leaf.leaf_id for cache in caches for leaf in cache.leaves]
    tree = {
        leaf_id.removeprefix(f"{TARGET_KV}.") for leaf_id in params.leaves()
    }
    assert len(set(recorded)) == len(recorded) and set(recorded) == tree, (
        "each cache's pool leaves must be the tree's, each named once"
    )
    return KVCacheLayout(page_size=params.page_size, caches=caches)


def _dispatch(desc: AttnDispatchDesc) -> CacheDispatch:
    def field(value: int) -> int | None:
        return None if value == ATTN_DISPATCH_UNSET else int(value)

    return CacheDispatch(
        kind=desc.kind,
        num_q_heads=field(desc.num_q_heads),
        num_kv_heads=field(desc.num_kv_heads),
        head_dim=field(desc.head_dim),
        page_size=field(desc.page_size),
        window_size=field(desc.window_size),
        sparse_indices_stride=field(desc.sparse_indices_stride),
        kv_dtype=field(desc.kv_dtype),
        kv_form=field(desc.kv_form),
        flags=int(desc.flags),
    )


_MHA_RECORDS: dict[type[CacheLeafParamInterface], type[MHAKVCache]] = {
    MHAKVCacheParams: MHAKVCache,
    MSAKVCacheParams: MSAKVCache,
    MSAIndexKVCacheParams: MSAIndexKVCache,
}


def _caches(
    params: CacheLeafParamInterface, path: str, leaf_prefix: str
) -> Iterator[KVCache]:
    if isinstance(params, MultiKVCacheParams):
        for key, child in params.children.items():
            # A tree passes each child its path as the prefix of its leaf
            # ids, except a spec decoding tree's target, whose leaves keep
            # the target's own ids.
            target = not path and key == TARGET_KV
            yield from _caches(
                child,
                f"{path}.{key}" if path else key,
                leaf_prefix if target else f"{leaf_prefix}{key}.",
            )
        return
    request_private = (
        isinstance(params, KVCacheParams) and params.request_private
    )
    replayed_window = (
        isinstance(params, KVCacheParams) and params.replayed_window
    )
    # The host mirror holds the latent's value pages; a scales leaf stays
    # resident.
    offloaded = (
        params.leaf_id(leaf_prefix)
        if isinstance(params, MLAKVCacheParams) and params.sparse_offload
        else None
    )
    leaves = tuple(
        _pool_leaf(
            region,
            request_private=request_private,
            replayed_window=replayed_window,
            sparse_offload=region.leaf_id == offloaded,
        )
        for region in params.leaves(leaf_prefix).values()
    )
    # Exact types: MSA subclasses MHA, and a subclass this function doesn't
    # know may carry parameters the component doesn't record.
    if (cls := _MHA_RECORDS.get(type(params))) is not None:
        assert isinstance(params, MHAKVCacheParams)
        yield cls(
            name=path,
            dtype=params.dtype,
            num_layers=params.num_layers,
            n_kv_heads=params.n_kv_heads,
            num_q_heads=params.num_q_heads,
            attention_mask_window=params.attention_mask_window,
            head_dim=params.head_dim,
            v_head_dim=params.v_head_dim,
            window_size=params.window_size,
            allow_kv_head_replication=params.allow_kv_head_replication,
            slots_per_page=_slots_per_page(params),
            stride_alignment=params.stride_alignment,
            scratch=params.scratch,
            kvcache_quant_config=_quantization(params),
            speculative_method=params.speculative_method,
            num_draft_tokens=params.num_draft_tokens,
            leaves=leaves,
            context_parallel=_context_parallel(params),
            dispatch=_dispatch(params.dispatch_desc),
            held_layers=params.held_layers,
        )
    elif type(params) is MLAKVCacheParams:
        assert isinstance(params, MLAKVCacheParams)
        yield MLAKVCache(
            name=path,
            dtype=params.dtype,
            num_layers=params.num_layers,
            num_q_heads=params.num_q_heads,
            head_dim=params.head_dim,
            v_head_dim=params.v_head_dim,
            window_size=params.window_size,
            slots_per_page=_slots_per_page(params),
            sparse_indices_stride=params.sparse_indices_stride,
            stride_alignment=params.stride_alignment,
            scratch=params.scratch,
            kvcache_quant_config=_quantization(params),
            speculative_method=params.speculative_method,
            num_draft_tokens=params.num_draft_tokens,
            leaves=leaves,
            sparse_kv_form=None
            if params.sparse_indices_stride is None
            else _SPARSE_KV_FORMS[params.resolved_sparse_kv_form],
            context_parallel=_context_parallel(params),
            dispatch=_dispatch(params.dispatch_desc),
            held_layers=params.held_layers,
        )
    elif type(params) is RecurrentStateParams:
        assert isinstance(params, RecurrentStateParams)
        yield RecurrentStateCache(
            name=path,
            regions=tuple(
                StateRegion(
                    leaf_id=region.leaf_id,
                    num_layers=region.num_layers,
                    row_shape=tuple(region.row_shape),
                    dtype=region.dtype,
                    scratch=region.scratch,
                    checkpoint=_region_checkpoint(region.checkpoint),
                    held_layers=region.held_layers,
                )
                for region in params.regions
            ),
            leaves=leaves,
            checkpoint_slots=params.checkpoint_slots,
        )
    else:
        raise ArtifactError(
            f"cannot record the {path!r} KV cache: the kv_cache component"
            f" has no kind for a {type(params).__name__}"
        )


def _region_checkpoint(
    checkpoint: nn_kv_cache.RegionCheckpoint,
) -> RegionCheckpoint:
    match checkpoint:
        case nn_kv_cache.CheckpointNone():
            return CheckpointNone()
        case nn_kv_cache.CheckpointEmptyAtPageBoundary():
            return CheckpointEmptyAtPageBoundary()
        case nn_kv_cache.CheckpointWritten(granularity=granularity):
            return CheckpointWritten(granularity=granularity)


def _pool_leaf(
    region: KVLeafRegion,
    *,
    request_private: bool,
    replayed_window: bool,
    sparse_offload: bool,
) -> KVPoolLeaf:
    group = region.group_id
    window = group.is_sliding_window()
    return KVPoolLeaf(
        leaf_id=region.leaf_id,
        group=group.type,
        window_size=group.window_size if window else None,
        bytes_per_page=region.bytes_per_page,
        stride_alignment=region.stride_alignment,
        # Only window pages can rebuild by replaying the window.
        request_private=request_private and window,
        replayed_window=replayed_window and window,
        sparse_offload=sparse_offload,
    )


def _slots_per_page(params: KVCacheParams) -> int:
    # Construction resolves an unset slot count to the page size.
    assert params.slots_per_page is not None
    return params.slots_per_page


def _context_parallel(params: KVCacheParams) -> ContextParallel | None:
    split = params.context_parallel
    if split is None:
        return None
    return ContextParallel(degree=split.degree, interleave=split.interleave)


def _quantization(params: KVCacheParams) -> KVCacheQuantization | None:
    config = params.kvcache_quant_config
    if config is None:
        return None
    return KVCacheQuantization(
        scale_dtype=config.scale_dtype,
        quantization_granularity=config.quantization_granularity,
        fp8_tail_dim=config.fp8_tail_dim,
    )


def pipeline_sampling_defaults(
    pipeline_config: PipelineConfig,
) -> SamplingDefaults:
    """Returns the sampling MAX Serve gives a request that sets none.

    It resolves them with MAX Serve's own call: the server's ``--temperature``
    and ``--top-k``, then the checkpoint's ``generation_config.json``, then
    :class:`~max.pipelines.context.SamplingParams`'s defaults.

    Args:
        pipeline_config: The pipeline's configuration.

    Returns:
        The artifact's ``sampling_defaults`` component.
    """
    runtime = pipeline_config.runtime
    sampling_params_defaults = pipeline_config.model.sampling_params_defaults
    params = SamplingParams.from_input_and_generation_config(
        SamplingParamsInput(
            temperature=runtime.temperature, top_k=runtime.top_k
        ),
        sampling_params_defaults=sampling_params_defaults,
    )
    # Not params.top_k: SamplingParams turns it into 1 at temperature 0, which
    # would give a request that sets a temperature a top-k of 1.
    top_k = (
        runtime.top_k
        if runtime.top_k is not None
        else sampling_params_defaults.top_k
    )
    return SamplingDefaults(
        temperature=float(params.temperature),
        # MAX spells "no top-k limit" as a non-positive top_k.
        top_k=top_k if top_k is not None and top_k > 0 else None,
        top_p=float(params.top_p),
        repetition_penalty=float(params.repetition_penalty),
        min_new_tokens=params.min_new_tokens,
        # The top-k above is the --top-k flag's or the checkpoint's, never one
        # this export made up, so the engine keeps it, even a 1 beside a
        # temperature of 0.
        top_k_synthesized=False,
    )


def checkpoint_tokenizer(
    arch: SupportedArchitecture | None,
    repo: HuggingFaceRepo,
    tokenizer: PipelineTokenizer[Any, Any, Any],
    pipeline_config: PipelineConfig | None,
) -> Tokenizer | None:
    """Returns the checkpoint's tokenizer files and the ids it is served with.

    The files are the checkpoint's own, at its revision. The chat templates
    are the ones the pipeline's tokenizer renders, including a
    ``--chat-template`` override.

    Args:
        arch: The pipeline's architecture, which names the tokenizer family.
        repo: The checkpoint.
        tokenizer: The pipeline's tokenizer.
        pipeline_config: The pipeline's configuration, which the vocab size
            and EOS ids are read from.

    Returns:
        The component, or ``None`` for a tokenizer with no Hugging Face
        ``delegate``.
    """
    delegate = getattr(tokenizer, "delegate", None)
    if delegate is None:
        return None
    files: dict[str, HuggingFaceRef] = {}
    on_disk: dict[str, Path] = {}
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "tiktoken.model",
    ):
        if repo.repo_type == "local":
            if Path(repo.local_path, name).is_file():
                on_disk[name] = Path(repo.local_path, name)
                # A Hub repo read from a local snapshot keeps its Hub
                # identity, pinned at the snapshot's commit rather than the
                # requested branch. Only a plain local directory is
                # referenced by its path.
                revision = (
                    repo.revision
                    if repo.local_path == repo.repo_id
                    else Path(repo.local_path).name
                )
                files[name] = HuggingFaceRef(repo.repo_id, revision, name)
            continue
        cached = huggingface_hub.try_to_load_from_cache(
            repo.repo_id, name, revision=repo.revision
        )
        if isinstance(cached, str):
            path = cached
        else:
            try:
                path = huggingface_hub.hf_hub_download(
                    repo.repo_id, name, revision=repo.revision
                )
            except huggingface_hub.errors.EntryNotFoundError:
                continue
        # The cache keeps each file at snapshots/<commit>/<name>, which pins
        # the reference to the commit the weights resolved to.
        files[name] = HuggingFaceRef(repo.repo_id, Path(path).parent.name, name)
        on_disk[name] = Path(path)
    template = delegate.chat_template
    templates: dict[str, str | Path] = (
        {"default": template}
        if isinstance(template, str)
        else dict(template or {})
    )
    named = arch.tokenizer_family if arch is not None else None
    if callable(named):
        named = named(repo)
    family, flavor = named or (None, None)
    vocab_size, sampleable = _vocab_bounds(delegate, pipeline_config)
    start = getattr(tokenizer, "reasoning_start_token_id", None)
    end = getattr(tokenizer, "reasoning_end_token_id", None)
    return Tokenizer(
        family=family,
        flavor=flavor,
        files=files,
        chat_templates=_patch_templates(
            repo.repo_id, family, flavor, templates
        ),
        vocab_size=vocab_size,
        sampleable_vocab_size=sampleable,
        eos_token_ids=tuple(sorted(tokenizer.eos_token_ids)),
        tables=_compile_tables(repo.repo_id, family, flavor, on_disk),
        descriptor=_family_descriptor(repo.repo_id, family, flavor),
        reasoning_token_ids=None
        if start is None or end is None or start < 0 or end < 0
        else (start, end),
    )


def _patch_templates(
    model: str,
    family: str | None,
    flavor: str | None,
    templates: Mapping[str, str | Path],
) -> dict[str, str | Path]:
    """Returns the chat templates with the fast tokenizer family's patches.

    The artifact then carries the template that is served. The patches are
    idempotent, so the reader patching it again changes nothing. A build
    without the fast tokenizer writes the templates unchanged, and so does a
    template the family's patches do not fit: the reader decides how to serve
    it, as it does for a template that diverges from the family's own.
    """
    patch = _fast_tokenizer_function("patch_chat_template")
    if patch is None:
        return dict(templates)
    patched: dict[str, str | Path] = {}
    for name, template in templates.items():
        text = template.read_text() if isinstance(template, Path) else template
        try:
            out = patch(model, text, family=family, flavor=flavor)
        except ValueError as e:
            logger.warning("Chat template %r left unpatched: %s", name, e)
            patched[name] = template
            continue
        assert isinstance(out, str)
        patched[name] = template if out == text else out
    return patched


def _family_descriptor(
    model: str, family: str | None, flavor: str | None
) -> str | None:
    """Returns the descriptor of a tokenizer family registered at run time.

    Returns ``None`` for a built-in family and for a build without the fast
    tokenizer.
    """
    descriptor = _fast_tokenizer_function("family_descriptor")
    if descriptor is None:
        return None
    out = descriptor(model, family=family, flavor=flavor)
    assert out is None or isinstance(out, str)
    return out


def _compile_tables(
    model: str,
    family: str | None,
    flavor: str | None,
    files: Mapping[str, Path],
) -> bytes | None:
    """Returns the fast tokenizer's tables compiled from the checkpoint's files.

    Returns ``None``, and logs why, for a family with no tables (Universal),
    a build without the fast tokenizer, or a checkpoint whose files the
    family's recipe refuses. Serving then compiles them into the tables
    cache, or uses Universal.
    """
    compile_tables = _fast_tokenizer_function("compile_tables")
    if compile_tables is None:
        logger.info(
            "No tokenizer tables in the artifact: this build does not ship"
            " the fast tokenizer."
        )
        return None
    try:
        tables = compile_tables(
            model,
            {name: str(path) for name, path in files.items()},
            family=family,
            flavor=flavor,
        )
    except RuntimeError as e:
        logger.warning("No tokenizer tables in the artifact: %s", e)
        return None
    assert tables is None or isinstance(tables, bytes)
    if tables is None:
        logger.info(
            "No tokenizer tables in the artifact: %s uses the universal"
            " tokenizer.",
            model,
        )
    return tables


def _fast_tokenizer_function(name: str) -> Callable[..., object] | None:
    """Returns the fast tokenizer's function *name*.

    Returns ``None`` in a build that does not ship the fast tokenizer.
    """
    try:
        module = importlib.import_module("max.serve.fast_tokenizer")
    except ModuleNotFoundError as e:
        # A missing dependency inside the shipped module is a broken build;
        # a missing package on its own path means the build doesn't ship it.
        if e.name is None or not "max.serve.fast_tokenizer.".startswith(
            e.name + "."
        ):
            raise
        return None
    return getattr(module, name, None)


def _vocab_bounds(
    delegate: _Vocabulary, pipeline_config: PipelineConfig | None
) -> tuple[int, int]:
    """Returns the model's token id bound and the ids the tokenizer defines.

    The second value is less than the first when ``lm_head`` has padding rows.
    """
    vocab_size = resolve_token_id_bound(delegate, pipeline_config)
    return vocab_size, min(max(delegate.get_vocab().values()) + 1, vocab_size)


def _with_padding_masked(
    pipeline_config: PipelineConfig, task: PipelineTask
) -> PipelineConfig:
    """Returns the config with the bitmask graphs if ``lm_head`` is padded.

    Mach keeps the sampler off the padding rows through the bitmask input,
    and refuses an artifact whose sampler has none.
    """
    if (
        task is not PipelineTask.TEXT_GENERATION
        or pipeline_config.needs_bitmask_constraints
    ):
        return pipeline_config
    tokenizer = PIPELINE_REGISTRY.retrieve_tokenizer(pipeline_config, task=task)
    delegate = getattr(tokenizer, "delegate", None)
    if delegate is None:
        return pipeline_config
    vocab_size, sampleable = _vocab_bounds(delegate, pipeline_config)
    if sampleable == vocab_size:
        return pipeline_config
    logger.info(
        "lm_head has %d padding rows past the tokenizer's %d ids, so the"
        " export compiles the structured-output bitmask that masks them.",
        vocab_size - sampleable,
        sampleable,
    )
    sampling = pipeline_config.sampling.model_copy(
        update={"enable_structured_output": True}
    )
    return pipeline_config.model_copy(update={"sampling": sampling})


def _check_label_scoring(pipeline_config: PipelineConfig) -> None:
    """Refuses a decider export whose graphs return no logits row to score.

    A decider checkpoint's artifact scores labels in its sampler role
    (:func:`scores_labels`), which reads each request's last logits row.

    Raises:
        ArtifactError: If the decider is exported with speculative decoding,
            cut into pipeline stages, with variable logits, or to sample on
            the host, which would copy the whole logits there.
    """
    model = pipeline_config.model
    speculative = pipeline_config.speculative
    sampling = pipeline_config.sampling
    if (
        (speculative is not None and speculative.speculative_method is not None)
        or model.pipeline_stage is not None
        or sampling.enable_variable_logits
        or sampling.sample_on_host
    ):
        raise ArtifactError(
            f"{model.model_path} ships decider_config.json, so its artifact"
            " scores each request's last logits row on the decoder's device,"
            " which an export with speculative decoding, pipeline stages,"
            " variable logits or sampling on the host does not allow"
        )
    logger.info(
        "%s ships decider_config.json, so the artifact's sampler scores"
        " candidate labels instead of sampling tokens.",
        model.model_path,
    )


def pipeline_weight_census(
    pipeline_config: PipelineConfig,
    naming: WeightNaming,
    served_checkpoint: Path | None = None,
) -> WeightCensus | None:
    """Returns the census of each checkpoint the artifact's weights come from.

    The target is the pipeline's model, or ``served_checkpoint`` when the
    serving engine loads another checkpoint than the one the pipeline was
    built from. The draft is the speculative-decoding draft model's own
    checkpoint, when an entry names the draft and its files are not the
    target's. Only the safetensors headers are read, and only of the files
    directly in the checkpoint's directory: a serving engine loads no file
    from its subdirectories, such as a drafter's or an audio tokenizer's,
    which MAX's weight discovery also finds. A checkpoint that is not all
    safetensors files is left out, since a serving engine loads none other;
    with none left there is no census, and the engine serves the artifact
    unchecked.

    Args:
        pipeline_config: The pipeline's configuration, its weights resolved.
        naming: The entries that name each graph's weights.
        served_checkpoint: The directory of the target checkpoint a serving
            engine loads, when the pipeline was built from another one, such
            as the source of an offline weight conversion.

    Returns:
        The census, or ``None`` when no checkpoint can be recorded.

    Raises:
        ArtifactError: If a checkpoint's headers cannot be read, or
            ``served_checkpoint`` is given but no entry names the target or
            it holds no safetensors file.
    """
    named = naming.checkpoints()
    if served_checkpoint is not None and CheckpointRole.TARGET not in named:
        raise ArtifactError(
            f"the served checkpoint {served_checkpoint} has no census to"
            " replace: no weight entry names the target checkpoint"
        )
    sources: dict[CheckpointRole, list[Path]] = {}
    built_from: list[Path] = []
    if CheckpointRole.TARGET in named:
        built_from = pipeline_config.model.resolved_weight_paths()
        sources[CheckpointRole.TARGET] = built_from
        if served_checkpoint is not None:
            served = sorted(served_checkpoint.glob("*.safetensors"))
            if not served:
                raise ArtifactError(
                    f"the served checkpoint {served_checkpoint} holds no"
                    " safetensors file"
                )
            sources[CheckpointRole.TARGET] = served
    draft = pipeline_config.draft_model
    if draft is not None and CheckpointRole.DRAFT in named:
        paths = draft.resolved_weight_paths()
        # A drafter inside the files the pipeline was built from has no
        # checkpoint of its own.
        if paths and sorted(paths) != sorted(built_from):
            sources[CheckpointRole.DRAFT] = paths
    checkpoints: dict[CheckpointRole, CheckpointCensus] = {}
    for role, paths in sources.items():
        if not paths or any(p.suffix != ".safetensors" for p in paths):
            logger.warning(
                "The %s checkpoint is not all safetensors files, so the"
                " artifact records no census of it and a serving engine does"
                " not check the checkpoint it serves against it.",
                role.value,
            )
            continue
        top = min((p.parent for p in paths), key=lambda d: len(d.parts))
        checkpoints[role] = CheckpointCensus.from_safetensors(
            p for p in paths if p.parent == top
        )
    return WeightCensus(checkpoints) if checkpoints else None


def _check_batch_context_window(
    memory_plan: MemoryPlan, page_size: int
) -> None:
    """Raises unless the batch context window holds a request at max length.

    A serving engine charges each request's context against
    ``max_batch_total_tokens`` in whole KV pages, so a window whose
    page-aligned floor is below ``max_length`` never admits a request that
    long.

    Raises:
        ArtifactError: If the window cannot hold one request at the planned
            maximum length.
    """
    window = memory_plan.planned_max_batch_total_tokens
    max_length = memory_plan.planned_max_length
    if window is None or max_length is None:
        return
    if window // page_size * page_size < max_length:
        needed = (max_length + page_size - 1) // page_size * page_size
        raise ArtifactError(
            f"max_batch_total_tokens {window} cannot hold one request at"
            f" max_length {max_length} in whole {page_size}-token KV pages;"
            f" set it to at least {needed}"
        )


def export_input_changes(
    path: str | os.PathLike[str], inputs: Mapping[str, JsonValue]
) -> list[str]:
    """Lists how the artifact at ``path`` differs from an export of ``inputs``.

    Another MAX version, or no recorded settings, also counts as a difference.

    Args:
        path: An existing artifact directory.
        inputs: The settings of the new export, as its artifact records them.

    Returns:
        The differences, empty when the export would build the same artifact.

    Raises:
        ArtifactError: If ``path`` is not an artifact.
    """
    metadata = read_metadata(path)
    changes = []
    if metadata.max_version != _core.__version__:
        changes.append(
            f"MAX version: {metadata.max_version} -> {_core.__version__}"
        )
    if metadata.export_inputs is None:
        changes.append("it has no record of its settings")
        return changes
    changes.extend(
        line.removeprefix("pipeline.")
        for line in json_changes(
            dict(metadata.export_inputs), json.loads(json.dumps(inputs))
        )
    )
    return changes


def _narrows_below_draft_width(
    speculative: SpeculativeConfig, num_speculative_tokens: int
) -> bool:
    """Whether a width source the config carries narrows.

    The engine boot's ``narrows_decode_verify`` reads the same two sources
    (``engine_core::verify_width::narrows_below_k``): the batch-size
    schedule narrows when any of its counts is below the drafts a step
    carries, and the adaptive ladder when its smallest width is.
    """
    schedule = speculative.num_speculative_tokens_per_batch_size
    if schedule is not None and any(
        entry.num_tokens < num_speculative_tokens for entry in schedule
    ):
        return True
    ladder = speculative.adaptive_verify_widths
    return ladder is not None and ladder[0] < num_speculative_tokens


def _check_per_row_verify(pipeline_config: PipelineConfig) -> None:
    """Refuses, before the build, the per-row combinations no boot serves.

    A per-row export needs a route whose verify wires per-row prefix
    selection and, for the ``head`` score source, a drafter that wires a
    checkpoint confidence head. It also needs a layout the target's
    adapter serves, no decoder-replay kept-row inputs from its checkpoint,
    and a width below its drafts in effect for the engine boot. All are
    checked here, before a build that can take minutes, so a bad export
    fails in seconds.

    Raises:
        ArtifactError: If the configuration asks for a per-row verify no
            boot serves.
    """
    speculative = pipeline_config.speculative
    if speculative is None or not speculative.per_row_verify:
        return
    # The replay resolves the same way the architecture's own config path
    # resolves it; only a per-row export pays the checkpoint lookup.
    arch = PIPELINE_REGISTRY.retrieve_architecture(
        pipeline_config.models.main_architecture_name,
        prefer_module_v3=pipeline_config.runtime.prefer_module_v3,
    )
    model = pipeline_config.models["main"]
    target_arch = pipeline_config.models.main_architecture_name
    method = speculative.speculative_method or ""
    prefer_module_v3 = pipeline_config.runtime.prefer_module_v3
    route_error = per_row_verify_route_error(
        wired_per_row=route_verifies_per_row(
            target_arch,
            method,
            prefer_module_v3=prefer_module_v3,
            data_parallel_degree=model.data_parallel_degree,
            hisparse=model.kv_cache.hisparse_offload,
            decode_context_parallel_degree=model.decode_context_parallel_degree,
            n_devices=len(model.device_specs),
        ),
        per_row_verify=True,
        layout_error=route_per_row_verify_layout_error(
            target_arch,
            method,
            prefer_module_v3=prefer_module_v3,
            data_parallel_degree=model.data_parallel_degree,
            hisparse=model.kv_cache.hisparse_offload,
            decode_context_parallel_degree=model.decode_context_parallel_degree,
            n_devices=len(model.device_specs),
        ),
    ) or draft_score_source_route_error(
        wired_head=route_wires_head_score(
            target_arch, method, prefer_module_v3=prefer_module_v3
        ),
        score_source=speculative.draft_score_source,
    )
    if route_error is not None:
        raise ArtifactError(route_error)
    if arch is not None and checkpoint_decoder_replay(
        pipeline_config.models["main"].huggingface_config,
        artifact_export=pipeline_config.artifact_export,
        arch_plans_replay=arch.plans_decoder_replay,
    ):
        raise ArtifactError(
            per_row_verify_replay_refusal(
                ", or omits the key, which an artifact export resolves on"
            )
        )
    # A block draft's width is resolved from its checkpoint at build, so
    # the narrowing check reads it only once it is known.
    k = speculative.num_speculative_tokens
    if k is not None and not _narrows_below_draft_width(speculative, k):
        raise ArtifactError(
            f"--per-row-verify is exported with no width below its"
            f" num_speculative_tokens {k} in effect, so its per-row graph"
            " would run at full budget on every step; re-export it without"
            " per-row verify, or pass --num-speculative-tokens-per-batch-size"
            " or a width list in --num-speculative-tokens that narrows"
        )


def export_pipeline(
    pipeline_config: PipelineConfig,
    path: str | os.PathLike[str],
    format_spec: Path | None = None,
    *,
    prefill_token_budget: int | None = None,
    prefill_capture_tokens: int = 0,
    inputs: Mapping[str, JsonValue] | None = None,
    overwrite: bool = False,
    served_checkpoint: Path | None = None,
) -> Path:
    """Builds the pipeline for a config and writes it as a ``.m`` artifact.

    Builds the pipeline the same way serving does, so the artifact holds the
    graphs a served pipeline compiles, the settings it is built with, the
    FormatSpec document and tokenizer of the checkpoint it serves, the
    sampling MAX Serve gives a request that sets none, the entries that
    name each graph's weights if its naming is rules, and the overlap helper
    graphs a serving engine may load, as roles beside the pipeline's.

    With ``pipeline_config.quant_config`` (``source=QUANTIZE``), each
    targeted linear is wrapped in an on-the-fly quantizer before those
    graphs compile. The MEFs still bind the checkpoint's unquantized
    weights; the quantizers are ops in the graph. When that config sets
    ``error_report_dir``, those quantizers also print their error against
    the native-precision weight.

    Args:
        pipeline_config: The pipeline's configuration.
        path: Where to write the artifact. ``.m`` is appended unless present.
        format_spec: The FormatSpec document to store, in place of the one
            the architecture names for the checkpoint.
        prefill_token_budget: The scheduler's prefill tokens per replica,
            excluding draft rows; ``None`` derives them from the compiled
            input capacity, which it doesn't change.
        prefill_capture_tokens: The most tokens a captured prefill step
            holds, capped at the prefill tokens a step takes; 0 captures no
            prefill step.
        inputs: The settings the export runs with, recorded as given in
            the artifact's metadata.
        overwrite: Whether to replace an artifact at ``path``.
        served_checkpoint: The directory of the target checkpoint a serving
            engine loads, when it is not the one the pipeline is built from,
            such as an offline conversion of it. The weight census records
            this checkpoint.

    Returns:
        The path of the written artifact.

    Raises:
        ArtifactError: If the pipeline cannot be exported, the
            destination exists and ``overwrite`` is unset or it is not an
            artifact, or the configuration asks for a synthetic verdict
            beside a grammar or an adaptive width list.
    """
    dest = _destination(path, overwrite)
    # An architecture whose artifact graphs differ from MAX Serve's reads
    # this when it initializes its config; the caller's config is unchanged.
    pipeline_config = pipeline_config.model_copy(
        update={"artifact_export": True}
    )
    artifact = _assemble(
        [_build(pipeline_config)],
        format_spec,
        prefill_token_budget=prefill_token_budget,
        prefill_capture_tokens=prefill_capture_tokens,
        served_checkpoint=served_checkpoint,
    )
    written = serialize(
        artifact, dest, export_inputs=inputs, overwrite=overwrite
    )
    assert artifact.model is not None
    logger.info(
        "Exported graphs %s to %s", sorted(artifact.model.roles), written
    )
    return written


def _destination(path: str | os.PathLike[str], overwrite: bool) -> Path:
    """Returns the artifact path for ``path``, with ``.m`` appended.

    Raises:
        ArtifactError: If it exists and ``overwrite`` is unset or it is not
            an artifact, before a build that can take minutes;
            :func:`serialize` checks again.
    """
    dest = artifact_path(path)
    if dest.exists():
        if not overwrite:
            raise ArtifactError(f"artifact destination {dest} already exists")
        read_metadata(dest)
    return dest


@dataclass(frozen=True)
class _Build:
    """One pipeline build: what only the build knows of its artifact.

    Args:
        config: The config it built, with the export's settings.
        arch: The architecture it built.
        checkpoint_arch: The architecture its checkpoint names.
        pipeline_model: The text-generation pipeline's model, or ``None``
            for another pipeline.
        tokenizer: The tokenizer it was built with.
        memory_plan: The memory plan it was built with.
        graphs: Its graphs, keyed by role: those its pipeline stage runs.
        kv_cache: The layout of its KV cache, if it has one.
        dims: The bounds of its decoder's per-step dims and the rows its head
            gathers, or ``None`` when its model has not named its graph
            inputs to its batch processor.
        naming: The entries that name its graphs' weights, by role.
        verify_facts: Its fused spec-decode graph's verify facts, if it
            builds one that states them.
        label_scores: Whether its sampler role scores labels
            (:func:`scores_labels`).
    """

    config: PipelineConfig
    arch: SupportedArchitecture | None
    checkpoint_arch: SupportedArchitecture | None
    pipeline_model: PipelineModel[Any, Any, Any] | None
    tokenizer: PipelineTokenizer[Any, Any, Any]
    memory_plan: MemoryPlan
    graphs: PipelineModules
    kv_cache: KVCacheLayout | None
    dims: BatchProcessorDims | None
    naming: Mapping[str, Sequence[WeightEntry]]
    verify_facts: SpecGraphFacts | None
    label_scores: bool


def _build(pipeline_config: PipelineConfig) -> _Build:
    """Builds the pipeline for a config with the export's settings.

    Raises:
        ArtifactError: If the pipeline cannot be exported, or the
            configuration asks for a per-row verify no boot serves.
    """
    # The per-row combinations no boot serves refuse here too, before the
    # build; the check reads the artifact config, as the build does.
    _check_per_row_verify(pipeline_config)
    architecture = pipeline_config.models.main_architecture_name
    task = PIPELINE_REGISTRY.retrieve_pipeline_task(architecture)
    label_scores = scores_labels(pipeline_config)
    if label_scores:
        # The label-gather graph masks the lm_head padding rows itself.
        _check_label_scoring(pipeline_config)
    else:
        pipeline_config = _with_padding_masked(pipeline_config, task)
    spec = pipeline_config.speculative
    if spec is not None and spec.synthetic_acceptance_rate is not None:
        if spec.adaptive_verify_widths is not None:
            raise ArtifactError(
                "--synthetic-acceptance-rate draws for every draft position,"
                " so it cannot serve an adaptive --num-speculative-tokens"
                " width list; pass a single width"
            )
        # After the padding mask, which turns the bitmask on for a padded
        # lm_head.
        if pipeline_config.needs_bitmask_constraints:
            raise ArtifactError(
                "--synthetic-acceptance-rate ignores the grammar bitmask, so"
                " it cannot serve structured output, tool-call grammars or an"
                " lm_head with padding rows: drop --enable-structured-output"
                " and --tool-parser, or pass --tool-call-policy"
                " force_unconstrained. A padded lm_head cannot export a"
                " synthetic verdict."
            )
    arch = PIPELINE_REGISTRY.architecture_for_config(pipeline_config, task)
    # Export records graphs; probing would load and warm the model twice.
    with compile_roles_separately(), memory_ledger.measuring_off():
        retrieved = PIPELINE_REGISTRY.retrieve_factory(
            pipeline_config, task=task
        )
        _check_batch_context_window(
            retrieved.memory_plan,
            pipeline_config.model.kv_cache.kv_cache_page_size,
        )
        pipeline = retrieved.factory()
    if not isinstance(pipeline, SupportsCompiledModules):
        raise ArtifactError(
            f"{architecture} builds a {type(pipeline).__name__}, which does"
            " not record its compiled graphs by role"
        )
    graphs = pipeline_modules(pipeline, architecture)
    stage = pipeline_config.model.pipeline_stage
    # TODO(MAX-1033): A graph API model can build its vision graph on every
    # stage, so this filter drops it after the first. ModuleV3 models build
    # only the graphs a stage runs. Remove the filter when no graph API model
    # builds stages.
    if stage is not None and not stage.is_first:
        graphs = PipelineModules(
            {
                role: graph
                for role, graph in graphs.roles.items()
                if role != GraphRole.VISION
            }
        )
    checkpoint_arch = PIPELINE_REGISTRY.retrieve_architecture(
        architecture_name=architecture,
        prefer_module_v3=pipeline_config.runtime.prefer_module_v3,
        task=task,
    )
    # A pipeline stage after the first holds no vision graph by design.
    if (
        checkpoint_arch is not None
        and InputModality.IMAGE in checkpoint_arch.input_modalities
        and GraphRole.VISION not in graphs.roles
        and (stage is None or stage.is_first)
    ):
        logger.warning(
            "%s takes images, but its artifact holds no vision graph, so a"
            " serving engine serves it text only.",
            architecture,
        )
    pipeline_model = (
        pipeline._pipeline_model
        if isinstance(pipeline, TextGenerationPipelineInterface)
        else None
    )
    decoder = graphs.roles.get("decoder") or graphs.roles.get("spec_decoder")
    dims = (
        batch_processor_dims(pipeline._pipeline_model, decoder)
        if isinstance(pipeline, TextGenerationPipelineInterface)
        and decoder is not None
        else None
    )
    naming = (
        pipeline.weight_naming
        if isinstance(pipeline, SupportsWeightNaming)
        else {}
    )
    kv_params = (
        pipeline.kv_manager.params
        if isinstance(pipeline, SupportsKVManager)
        else None
    )
    # A pipeline stage overlaps its steps by microbatches, which take no
    # helper graph.
    if (
        pipeline_model is not None
        and stage is None
        and ships_overlap_helpers(
            pipeline_model.devices, pipeline_model.step_limits
        )
    ):
        started = time.monotonic()
        helpers = pipeline_overlap_helpers(
            pipeline_config, pipeline_model, graphs, kv_params
        )
        if clash := sorted(set(helpers) & set(graphs.roles)):
            raise ArtifactError(
                f"{architecture} registers graphs under the overlap helper"
                f" roles {clash}"
            )
        logger.info(
            "Compiled overlap helpers %s in %.1f s",
            sorted(helpers),
            time.monotonic() - started,
        )
        graphs = PipelineModules({**graphs.roles, **helpers})
    kv_cache = pipeline_kv_cache(kv_params) if kv_params is not None else None
    _warn_unhonored_context_parallel(pipeline_config, architecture, kv_cache)
    _check_hisparse_offload(pipeline_config, architecture, kv_cache)
    return _Build(
        config=pipeline_config,
        arch=arch,
        checkpoint_arch=checkpoint_arch,
        pipeline_model=pipeline_model,
        tokenizer=retrieved.tokenizer,
        memory_plan=retrieved.memory_plan,
        graphs=graphs,
        kv_cache=kv_cache,
        dims=dims,
        # Only the graphs the artifact holds are named.
        naming={
            role: entries
            for role, entries in naming.items()
            if role in graphs.roles
        },
        verify_facts=_verify_facts(
            pipeline,
            kv_cache,
            pipeline_config.speculative.speculative_method
            if pipeline_config.speculative is not None
            else None,
        ),
        label_scores=label_scores,
    )


def _merged_dims(builds: Sequence[_Build]) -> BatchProcessorDims | None:
    """Returns the per-step dims of every build's graphs.

    A per-step input is sized for the largest step any graph that reads it
    takes. Only the last build projects logits, so its head's row kind is
    the artifact's.

    Args:
        builds: The builds, in stage order.

    Returns:
        The dims, or ``None`` when no build bounds its inputs.
    """
    if all(build.dims is None for build in builds):
        return None
    dims: dict[str, int] = {}
    for build in builds:
        if build.dims is not None:
            for dim, size in build.dims.dims.items():
                dims[dim] = max(dims.get(dim, size), size)
    last = builds[-1].dims
    return BatchProcessorDims(
        dims, None if last is None else last.logit_row_kind
    )


def _assemble(
    builds: Sequence[_Build],
    format_spec: Path | None,
    *,
    prefill_token_budget: int | None,
    prefill_capture_tokens: int,
    partition: Sequence[int] | None = None,
    served_checkpoint: Path | None = None,
) -> ModelArtifact:
    """Returns the artifact of one build, or of a decoder cut into stages.

    A decoder cut into pipeline stages has one build per stage, in stage
    order, and ``partition``. Its artifact is laid out as one of the whole
    decoder, except that each stage's own graphs and KV caches are listed per
    stage. The graphs a stage runs by its position
    (:data:`~max.pipelines.lib.pipeline_parallel.build.POSITIONAL_ROLES`)
    are listed once, and the first stage's model, which runs the vision
    graphs, gives their media layout. The per-step dims, the weight entries
    (:func:`_weight_naming`) and the captured host inputs cover every
    build's graphs. The tokenizer,
    format spec and sampling defaults come from the first build, and the
    engine config from the last, which speculates.

    Args:
        builds: The builds, in stage order.
        format_spec: As for :func:`export_pipeline`.
        prefill_token_budget: As for :func:`export_pipeline`.
        prefill_capture_tokens: As for :func:`export_pipeline`.
        partition: Each stage's decoder layer count, in stage order, or
            ``None`` for the build of the whole decoder.
        served_checkpoint: As for :func:`export_pipeline`.
    """
    first, last = builds[0], builds[-1]
    if partition is None:
        graphs, kv_cache = first.graphs, first.kv_cache
    else:
        roles: dict[str, CompiledCallable[..., Any]] = {}
        stage_graphs: dict[str, list[CompiledCallable[..., Any] | None]] = {}
        for index, build in enumerate(builds):
            for role, graph in build.graphs.roles.items():
                if role in POSITIONAL_ROLES:
                    roles[role] = graph
                else:
                    held = stage_graphs.setdefault(role, [None] * len(builds))
                    held[index] = graph
        graphs = PipelineModules(
            roles, {role: tuple(held) for role, held in stage_graphs.items()}
        )
        caches = []
        for build in builds:
            assert build.kv_cache is not None
            caches.append(build.kv_cache.caches)
        assert first.kv_cache is not None
        kv_cache = KVCacheLayout(
            first.kv_cache.page_size, caches=(), stage_caches=tuple(caches)
        )
    naming = _weight_naming(builds)
    if naming is None and served_checkpoint is not None:
        raise ArtifactError(
            f"the served checkpoint {served_checkpoint} has no census to"
            " replace: the pipeline names none of its graphs' weights"
        )
    repo = first.config.model.huggingface_model_repo
    if format_spec is None:
        format_spec = checkpoint_format_spec(first.arch, repo)
    engine_config = pipeline_engine_config(
        last.config,
        last.memory_plan,
        verify_facts=last.verify_facts,
        prefix_caching=serves_prefix_caching(last.checkpoint_arch),
        prefill_token_budget=prefill_token_budget,
        prefill_capture_tokens=prefill_capture_tokens,
        context_parallel=_position_split(last.kv_cache),
        prefill_context_parallel=_prefill_context_parallel(
            last.config, last.kv_cache
        ),
        host_inputs=captured_host_inputs(
            graph
            for build in builds
            for role, graph in build.graphs.roles.items()
            if role in (GraphRole.DECODER.value, GraphRole.SPEC_DECODER.value)
        ),
        pipeline_partition=partition,
        expert_exchange=exchanges_experts(last.config, last.arch),
        step_limits=None
        if last.pipeline_model is None
        else last.pipeline_model.step_limits,
        label_scores=last.label_scores,
        prefill_chunks_start_on_pages=any(
            build.arch is not None and build.arch.prefill_chunks_start_on_pages
            for build in builds
        ),
    )
    return model_artifact(
        graphs,
        first.pipeline_model,
        _merged_dims(builds),
        engine_config=engine_config,
        kv_cache=kv_cache,
        format_spec=FormatSpec(format_spec)
        if format_spec is not None
        else None,
        tokenizer=checkpoint_tokenizer(
            first.arch, repo, first.tokenizer, first.config
        ),
        sampling_defaults=pipeline_sampling_defaults(first.config),
        weight_loader=naming,
        weight_census=pipeline_weight_census(
            last.config, naming, served_checkpoint
        )
        if naming is not None
        else None,
    )


def _weight_naming(builds: Sequence[_Build]) -> WeightNaming | None:
    """Returns the entries that name the builds' graphs, or ``None``.

    A role that every build running it names the same way is named once. A
    role whose builds name it differently, as pipeline stages that name their
    layers from zero do, is named per stage.
    """
    stages: dict[str, list[tuple[WeightEntry, ...] | None]] = {}
    for index, build in enumerate(builds):
        for role, entries in build.naming.items():
            held = stages.setdefault(role, [None] * len(builds))
            held[index] = tuple(entries)
    graphs: dict[str, tuple[WeightEntry, ...]] = {}
    stage_graphs: dict[str, list[tuple[WeightEntry, ...] | None]] = {}
    for role, held in stages.items():
        named = [entries for entries in held if entries is not None]
        if all(entries == named[0] for entries in named):
            graphs[role] = named[0]
        else:
            stage_graphs[role] = held
    if not graphs and not stage_graphs:
        return None
    return WeightNaming(graphs, stage_graphs)


def _compile_stage(
    config: PipelineConfig, cache: str, target: _CompileTarget
) -> None:
    """Builds one pipeline stage in a helper process, for its compiled graphs.

    The build compiles through the MEF cache the exporting process reads, so
    the rest of the build is discarded.
    """
    _enter_worker(target)
    PIPELINE_REGISTRY._import_custom_architectures(
        config.runtime.custom_architectures
    )
    InferenceSession.default_mef_store = MefStore.for_cache(cache)
    _build(config)


@contextmanager
def _compiling_stages_alongside(
    configs: Iterable[PipelineConfig],
) -> Generator[tuple[list[PipelineConfig], Path]]:
    """Compiles pipeline stages in helper processes while this one builds them.

    Each stage gets a helper process that builds it, started as soon as the
    stage's config is known. Inside the block, every session compiles
    through a MEF cache that this process shares with the helpers. The
    process that claims a program first compiles it, and the others read it.
    So the stages compile at the same time, and stages whose graphs compile
    to the same program compile it once.

    Only an export for a ``--target`` starts helpers and installs the cache.
    The cache gives every session that compiles a program the same compiled
    artifact, which only sessions that never initialize one can share, as in
    virtual-device mode. On real devices, where each helper would also load
    its stage's weights on the device, the stages build one after another as
    they do without helpers.

    A stage whose sessions keep their own MEF store (``--export-mefs`` or
    ``--precompiled-mefs``) gets no helper either. Such a session never reads
    the cache, so a helper would only repeat the build and race this
    process's writes to the store's directory.

    Args:
        configs: Each stage's config, in stage order.

    Yields:
        The configs, and the cache's directory, which holds one MEF per
        program.
    """
    target = _CompileTarget.of_this_process()
    with tempfile.TemporaryDirectory(prefix="max-export-stages-") as cache:
        spawn = multiprocessing.get_context("spawn")
        helpers: list[SpawnProcess] = []
        staged: list[PipelineConfig] = []
        previous = InferenceSession.default_mef_store
        if target is not None:
            InferenceSession.default_mef_store = MefStore.for_cache(cache)
        try:
            for stage, config in enumerate(configs):
                staged.append(config)
                runtime = config.runtime
                if target is None or (
                    runtime.export_mefs is not None
                    or runtime.precompiled_mefs is not None
                ):
                    continue
                helper = spawn.Process(
                    target=_compile_stage,
                    args=(config, cache, target),
                    name=f"max-export-stage-{stage}",
                )
                helper.start()
                helpers.append(helper)
            yield staged, Path(cache)
        finally:
            InferenceSession.default_mef_store = previous
            # When the block ends, this process has read every program a
            # helper compiled, so the rest of a helper's build is not needed.
            for helper in helpers:
                if helper.exitcode is None:
                    helper.terminate()
                helper.join()
            for helper in helpers:
                if helper.exitcode not in (0, -signal.SIGTERM):
                    logger.warning(
                        "%s exited with code %s; the export compiled its"
                        " graphs itself",
                        helper.name,
                        helper.exitcode,
                    )


def export_pipeline_parallel(
    pipeline_config: PipelineConfig,
    target_config: PipelineConfig | None,
    path: str | os.PathLike[str],
    partition: Sequence[int],
    format_spec: Path | None = None,
    *,
    prefill_token_budget: int | None = None,
    prefill_capture_tokens: int = 0,
    inputs: Mapping[str, JsonValue] | None = None,
    overwrite: bool = False,
    served_checkpoint: Path | None = None,
) -> Path:
    """Builds a pipeline's decoder cut into stages and writes one artifact.

    :func:`~max.pipelines.lib.pipeline_parallel.build.plan_stages` plans
    the stages and gives each stage's config, and each stage builds as
    :func:`export_pipeline` builds a pipeline, while helper processes compile
    the stages at the same time (:func:`_compiling_stages_alongside`). The
    artifact holds every stage (:func:`_assemble`).

    Args:
        pipeline_config: The pipeline's configuration, for the whole model.
        target_config: With a draft model, ``pipeline_config`` validated
            without its speculative decoding or draft model, so the target
            keeps its own architecture, which a stage that does not
            speculate builds. ``None`` without one.
        path: Where to write the artifact. ``.m`` is appended unless present.
        partition: Each stage's decoder layer count, in stage order.
        format_spec: As for :func:`export_pipeline`.
        prefill_token_budget: As for :func:`export_pipeline`.
        prefill_capture_tokens: As for :func:`export_pipeline`.
        inputs: As for :func:`export_pipeline`.
        overwrite: As for :func:`export_pipeline`.
        served_checkpoint: As for :func:`export_pipeline`.

    Returns:
        The path of the written artifact.

    Raises:
        ArtifactError: If the destination exists and ``overwrite`` is unset
            or it is not an artifact, or
            :func:`~max.pipelines.lib.pipeline_parallel.build.plan_stages`
            refuses the partition or the draft.
    """
    dest = _destination(path, overwrite)
    # A stage's trace builds from these configs too, so it builds the graphs
    # the export does.
    pipeline_config = pipeline_config.model_copy(
        update={"artifact_export": True}
    )
    if target_config is not None:
        target_config = target_config.model_copy(
            update={"artifact_export": True}
        )
    try:
        plan = plan_stages(pipeline_config, target_config, partition)
    except (TypeError, ValueError) as e:
        raise ArtifactError(str(e)) from e
    started = time.monotonic()
    with _compiling_stages_alongside(plan.configs()) as (configs, cache):
        builds = [_build(config) for config in configs]
        programs = len(list(cache.glob("*.mef")))
    logger.info(
        "Built %d pipeline stages in %.1f s; the shared MEF cache holds %d"
        " programs",
        len(builds),
        time.monotonic() - started,
        programs,
    )
    artifact = _assemble(
        builds,
        format_spec,
        prefill_token_budget=prefill_token_budget,
        prefill_capture_tokens=prefill_capture_tokens,
        partition=plan.partition,
        served_checkpoint=served_checkpoint,
    )
    written = serialize(
        artifact, dest, export_inputs=inputs, overwrite=overwrite
    )
    logger.info("Exported %d pipeline stages to %s", len(builds), written)
    return written


def _export_for_serve(args: PipelineArgs, destination: str) -> None:
    """Exports *args*'s artifact to *destination*, in a child process."""
    PIPELINE_REGISTRY._import_custom_architectures(
        args.runtime.custom_architectures
    )
    export_pipeline(PipelineConfig.from_args(args), destination)


class SubprocessExporter:
    """Exports ``max serve``'s pipeline artifact in a child process.

    The export compiles and initializes graphs on every device. Running it
    in a child that exits leaves the serving process with no buffers, so
    whichever server ``max serve`` then starts plans its memory as it would
    without the export.
    """

    format_version = str(ARTIFACT_VERSION)
    """The artifact format version, part of the cache key."""

    def __call__(self, args: PipelineArgs, destination: Path) -> None:
        """Exports *args*'s pipeline artifact to *destination*.

        Raises:
            RuntimeError: If the export fails. The child logs its traceback.
        """
        process = multiprocessing.get_context("spawn").Process(
            target=_export_for_serve,
            args=(args, str(destination)),
            name="max-serve-export",
        )
        # Each device's memory manager takes its budget from the memory free
        # when its context opens, once. Opened after the child exits, it
        # would count what the driver has yet to free (amdgpu frees an
        # exited process's memory seconds later), so open them first.
        load_devices(args.device_specs)
        logger.info("Exporting the pipeline artifact to %s", destination)
        started = time.monotonic()
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(
                f"max export exited with code {process.exitcode}"
            )
        logger.info(
            "Exported the pipeline artifact in %.1f s",
            time.monotonic() - started,
        )
