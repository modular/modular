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
"""MAX pipeline for model inference and generation (Text Generation variant)."""

from __future__ import annotations

import dataclasses
import functools
import gc
import json
import logging
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from os import environ
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic

import numpy as np
import numpy.typing as npt
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import (
    EntryNotFoundError,
    HFValidationError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)
from max.driver import (
    CPU,
    Buffer,
    Device,
    Usage,
    is_virtual_device_mode,
    load_devices,
)
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef
from max.graph.weights import (
    WeightsAdapter,
    WeightsFormat,
    load_weights,
    weights_format,
)
from max.nn.outputs import LogitRows
from max.pipelines.context import (
    BatchLogitsProcessor,
    LogProbabilities,
    TextAndVisionContext,
    TextGenerationContextType,
    TextGenerationOutput,
)
from max.pipelines.context.exceptions import (  # noqa: F401 (for docstring)
    InputError,
)
from max.pipelines.kv_cache import (
    NullKVCache,
    PagedKVCacheManagerInterface,
    load_kv_manager,
)
from max.pipelines.lib.vision_encoder_cache import (
    SupportsPooledVisionMetrics,
    VisionEncoderCache,
    as_vision_context_batches,
    vision_encoding,
)
from max.pipelines.modeling.eager_validation import (
    eager_usage_validator,
)
from max.pipelines.modeling.types import (
    Pipeline,
    PipelineOutputsDict,
    PipelineTokenizer,
    RequestID,
    TextGenerationInputs,
    TextGenerationRequest,
)
from max.profiler import Tracer, traced
from max.support.algorithm import flatten2d
from max.tensor.compilation import CompiledCallable

from ._label_scoring import BatchLabelScorer
from .utils import StructuredOutputHelper, update_context_and_prepare_responses

if TYPE_CHECKING:
    from ..config import MAXModelConfig, PipelineConfig

from max.pipelines.sampling import (
    FusedSamplingProcessor,
    LabelScoringGraph,
    TopKSampler,
    apply_logits_processors,
)
from max.pipelines.sampling.sampling_logits_processor import (
    sample_logits_rows,
    sampler_rows,
)

from .. import memory_ledger
from ..graph_specs import (
    GraphRole,
    GraphSpec,
    _EagerCallable,
    compile_and_init_graphs,
    roles_compile_separately,
)
from ..interfaces import (
    ModelInputs,
    ModelOutputs,
    PipelineModel,
    PipelineModelWithKVCache,
)
from ..memory_plan import MemoryPlan
from ..utils import CompilationTimer
from ..vision_encoder_cache import VideoEncoderMetrics, VisionEncoderMetrics
from ..weight_transform import WeightEntry

logger = logging.getLogger("max.pipelines")


def load_sampler_graphs(
    session: InferenceSession,
    pipeline_config: PipelineConfig,
    device: DeviceRef,
    vocab_size: int | None,
    custom_extensions: Sequence[Path] = (),
) -> dict[str, CompiledCallable[..., Any]]:
    """Compiles the sampler, and the bitmask sampler if constraints may fire.

    The bitmask sampler compiles when ``needs_bitmask_constraints`` is set.
    Where nothing would be reused or recorded the two compile as one module,
    which skips the session's MEF store and gives the bitmask sampler a
    distinct graph name; see :func:`sampler_specs`. A pipeline stage before
    the last compiles neither, since it hands on hidden states, not logits.
    A pipeline that scores labels (:func:`scores_labels`) compiles the
    label-gather graph as its only sampler.

    Args:
        session: The session that compiles and initializes the samplers.
        pipeline_config: The pipeline's configuration.
        device: The device the samplers run on.
        vocab_size: The tokenizer's token count, which bounds the ids the
            samplers produce, or ``None`` for no bound.
        custom_extensions: Paths to custom kernel libraries the samplers use.

    Returns:
        The compiled, initialized samplers keyed by role: the
        :attr:`GraphRole.SAMPLER` role, and the
        :attr:`GraphRole.SAMPLER_BITMASK` role if compiled. Empty for a
        pipeline stage before the last.
    """
    stage = pipeline_config.model.pipeline_stage
    if stage is not None and not stage.is_last:
        return {}
    with CompilationTimer("sampler") as sampler_timer:
        specs = sampler_specs(
            pipeline_config, device, vocab_size, custom_extensions
        )
        sampler_timer.mark_build_complete()
        return compile_and_init_graphs(session, specs)


_DECIDER_CONFIG = "decider_config.json"


def scores_labels(pipeline_config: PipelineConfig) -> bool:
    """Returns whether the pipeline's sampler scores labels, not tokens.

    An artifact export of a decider checkpoint does: the checkpoint ships
    ``decider_config.json``, the file MAX Serve's decisions route reads, and
    a decider answers each decision from the log-probabilities of its option
    tokens without generating text. MAX Serve keeps the token sampler for a
    decider and scores its labels beside it.

    Args:
        pipeline_config: The pipeline's configuration.

    Returns:
        Whether the :attr:`GraphRole.SAMPLER` role is the label-gather graph.
    """
    if not pipeline_config.artifact_export:
        return False
    model = pipeline_config.model
    return _ships_decider_config(
        model.model_path, model.huggingface_model_revision
    )


@functools.cache
def _ships_decider_config(model_path: str, revision: str) -> bool:
    """Whether the checkpoint ships ``decider_config.json``.

    Asked once per process, from the Hub cache first, so a cached checkpoint
    needs no network. A Hub that cannot be asked, offline or unreachable,
    about a file the cache lacks leaves the answer unknown: that counts as
    no, and the log says why.
    """
    if Path(model_path).is_dir():
        return Path(model_path, _DECIDER_CONFIG).is_file()
    try:
        cached = try_to_load_from_cache(
            model_path, _DECIDER_CONFIG, revision=revision
        )
        if cached is None:
            hf_hub_download(model_path, _DECIDER_CONFIG, revision=revision)
        elif not isinstance(cached, str):
            # The cache recorded that the Hub has no such file.
            return False
    except LocalEntryNotFoundError:
        logger.info(
            "Could not ask the Hub whether %s ships %s, and the cache does"
            " not have it, so the export builds a token sampler.",
            model_path,
            _DECIDER_CONFIG,
        )
        return False
    except (EntryNotFoundError, HFValidationError, RepositoryNotFoundError):
        return False
    return True


def sampler_specs(
    pipeline_config: PipelineConfig,
    device: DeviceRef,
    vocab_size: int | None,
    custom_extensions: Sequence[Path] = (),
) -> dict[str, GraphSpec]:
    """Builds the sampler specs, grouped when nothing would be reused.

    Separate from compiling them because the grouping decision and the names
    that follow from it are a pure function of the configuration, which is
    what makes them testable without a compile.

    Args:
        pipeline_config: The pipeline's configuration.
        device: The device the samplers run on.
        vocab_size: The tokenizer's token count, which bounds the ids the
            samplers produce, or ``None`` for no bound.
        custom_extensions: Paths to custom kernel libraries the samplers use.

    Returns:
        One spec per role, carrying a group only when the group will form.
        A pipeline that scores labels (:func:`scores_labels`) gets the
        label-gather graph as its :attr:`GraphRole.SAMPLER` role, and no
        other.

    Raises:
        ValueError: If the pipeline scores labels and ``vocab_size`` is
            ``None``.
    """
    if scores_labels(pipeline_config):
        if vocab_size is None:
            raise ValueError(
                "a label-scoring sampler needs the tokenizer's token count"
            )
        scorer = LabelScoringGraph(
            device, pipeline_config.sampling.in_dtype, vocab_size
        )
        return {
            GraphRole.SAMPLER: GraphSpec(
                scorer,
                LabelScoringGraph.GRAPH_NAME,
                scorer.input_types,
                custom_extensions=custom_extensions,
            )
        }
    # Compiling a graph costs around ten seconds before its own ops are
    # reached, so the two samplers compile as one module. Only when nothing
    # would be reused or recorded: a module of several graphs does not consult
    # the session's MEF store, and reusing an artifact beats sharing the cost.
    # `roles_compile_separately` is in the same condition so that a group here
    # means a group forms, which is what the naming below relies on.
    grouped = not (
        roles_compile_separately()
        or pipeline_config.runtime.precompiled_mefs is not None
        or pipeline_config.runtime.export_mefs is not None
        or InferenceSession.default_mef_store is not None
    )
    specs: dict[str, GraphSpec] = {}
    variants = [(GraphRole.SAMPLER, False)]
    if pipeline_config.needs_bitmask_constraints:
        variants.insert(0, (GraphRole.SAMPLER_BITMASK, True))
    for role, needs_bitmask in variants:
        sampler = TopKSampler(
            pipeline_config.sampling,
            device=device,
            needs_bitmask_input=needs_bitmask,
            unpadded_vocab_size=vocab_size,
            deterministic=pipeline_config.model.deterministic,
        )
        # Graphs in one group need distinct names, and a name a store recorded
        # an artifact under must not move, so the suffix appears only where
        # the group actually forms.
        name = TopKSampler.GRAPH_NAME
        if grouped and needs_bitmask:
            name = f"{name}_bitmask"
        specs[role] = GraphSpec(
            sampler,
            name,
            sampler.input_types,
            custom_extensions=custom_extensions,
            group="sampler" if grouped else None,
        )
    return specs


@dataclasses.dataclass
class BatchInfo:
    """Information about a batch of requests passed to the pipeline."""

    past_seq_lens: list[int]
    """Coordinated list of past sequence lengths (i.e. context lengths)"""

    seq_lens: list[int]
    """Coordinated list of sequence lengths, i.e. prompt_len or 1"""


class TextGenerationPipelineInterface(
    Pipeline[
        TextGenerationInputs[TextGenerationContextType], TextGenerationOutput
    ],
    Generic[TextGenerationContextType],
):
    """Interface for text generation pipelines."""

    # TODO: Get rid of these fields
    _devices: list[Device]
    _pipeline_model: PipelineModelWithKVCache[TextGenerationContextType]

    compiled_modules: Mapping[str, CompiledCallable[..., Any]]
    """The graphs this pipeline compiled, by role, for export: the model's,
    then the sampler's."""

    @property
    def weight_naming(self) -> Mapping[str, Sequence[WeightEntry]]:
        """The entries that name each of the model's graphs' weights, by role."""
        return self._pipeline_model.weight_naming

    @property
    @abstractmethod
    def kv_manager(self) -> PagedKVCacheManagerInterface:
        """Returns the KV cache managers for this pipeline."""
        ...

    @property
    @abstractmethod
    def pipeline_config(self) -> PipelineConfig:
        """Returns the pipeline configuration."""
        ...

    @property
    @abstractmethod
    def tokenizer(
        self,
    ) -> PipelineTokenizer[
        TextGenerationContextType,
        npt.NDArray[np.integer[Any]],
        TextGenerationRequest,
    ]:
        """Returns the tokenizer for this pipeline."""
        ...


class TextGenerationPipeline(
    TextGenerationPipelineInterface[TextGenerationContextType],
    Generic[TextGenerationContextType],
):
    """Generalized token generator pipeline."""

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        pipeline_model: type[PipelineModel[TextGenerationContextType]],
        weight_adapters: dict[WeightsFormat, WeightsAdapter],
        tokenizer: PipelineTokenizer[
            TextGenerationContextType,
            npt.NDArray[np.integer[Any]],
            TextGenerationRequest,
        ],
        memory_plan: MemoryPlan,
    ) -> None:
        """Initialize a text generation pipeline instance.

        This sets up devices, the inference session, tokenizer, KV-cache manager,
        sampling kernel, and loads model weights and adapters.

        Args:
            pipeline_config: Configuration for the pipeline and runtime behavior.
            pipeline_model: Concrete model implementation to use for execution.
            weight_adapters: Mapping from weights format to adapter implementation.
            tokenizer: Tokenizer implementation used to build contexts and decode.
            memory_plan: Memory plan from the registry containing max_batch_size
                and other resolved memory parameters.

        Raises:
            ValueError: If ``quantization_encoding`` is not configured in
                ``pipeline_config.model`` or if structured output is
                requested without a valid tokenizer delegate.
        """
        self._pipeline_config = pipeline_config
        self._max_batch_size = memory_plan.planned_max_batch_size
        max_batch_size = memory_plan.planned_max_batch_size
        model_config: MAXModelConfig = pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                f"Text generation pipeline requires a HuggingFace config for '{model_config.model_path}', "
                "but config could not be loaded. "
                "Please ensure the model repository contains a valid config.json file."
            )

        self._devices = load_devices(list(memory_plan.require_device_specs()))
        self._tokenizer = tokenizer

        self.batch_info_output_fname = environ.get(
            "MAX_BATCH_INFO_FILENAME", None
        )
        self.batch_infos: list[BatchInfo] = []

        # Initialize structured output helper for constrained decoding.
        # The helper's ``enable_response_format_schema`` mirrors the user
        # flag and gates user-supplied JSON schemas; the bitmask-in-the-graph
        # decisions below are gated separately on
        # ``pipeline_config.needs_bitmask_constraints``.
        # structured_output_backend is None only on an unresolved config;
        # from_tokenizer falls back to "xgrammar" in that case.
        self._structured_output = StructuredOutputHelper.from_tokenizer(
            self.tokenizer,
            pipeline_config.sampling.enable_structured_output,
            pipeline_config.runtime.tool_parser,
            pipeline_config.sampling.structured_output_backend,
            pipeline_config.sampling.structured_output_any_whitespace,
        )
        self.vocab_size = self._structured_output.vocab_size

        # Initialize Session.
        session = InferenceSession(
            devices=[*self._devices],
            precompiled_mefs=pipeline_config.runtime.precompiled_mefs,
            export_mefs=pipeline_config.runtime.export_mefs,
            verify_body=pipeline_config.runtime.precompiled_mefs_verify_body,
        )
        self.session = session
        self._label_scorer = BatchLabelScorer(
            session,
            self._devices[0],
            pipeline_config.sampling.in_dtype,
            self.vocab_size,
        )

        # Configure session with pipeline settings.
        self._pipeline_config.configure_session(session)

        # Load model.
        # Retrieve the weights repo id (falls back to model_path when unset).
        weight_paths: list[Path] = model_config.resolved_weight_paths()

        if not issubclass(pipeline_model, PipelineModelWithKVCache):
            raise ValueError(
                f"TextGenerationPipeline requires a model with KV cache support, found {pipeline_model.__name__}"
            )
        self._request_validator = eager_usage_validator(
            pipeline_config.runtime.eager_usage_validator, "execution"
        )
        with eager_usage_validator(
            pipeline_config.runtime.eager_usage_validator, "initialization"
        ):
            self._pipeline_model = pipeline_model(
                pipeline_config=self._pipeline_config,
                session=session,
                devices=self._devices,
                kv_cache_config=model_config.kv_cache,
                weights=load_weights(weight_paths),
                adapter=weight_adapters.get(weights_format(weight_paths)),
                logit_row_kind=LogitRows.ALL
                if self._pipeline_config.model.enable_echo
                else LogitRows.LAST,
                max_batch_size=max_batch_size,
                memory_plan=memory_plan,
            )
        # Quantized export builds the model and writes its weights. The KV
        # cache, sampler, and warmup measurement are for generation.
        if pipeline_config.export_only:
            return
        if pipeline_config.runtime.eager and not isinstance(
            self._pipeline_model.compiled_modules.get(GraphRole.DECODER),
            _EagerCallable,
        ):
            raise ValueError(
                f"eager can't run {type(self._pipeline_model).__qualname__},"
                " which compiles its decoder itself"
            )

        kv_params = self._pipeline_model.kv_params
        self.memory_plan = memory_plan
        """The plan the pipeline runs with, its KV budget filled in."""
        self.memory_ledger: memory_ledger.Ledger | None = None
        """The warmups' measurement, once :meth:`size_kv_cache` ran."""
        # With no budget planned, the pipeline builds against the null page
        # and memory_ledger.size_kv_cache swaps the real cache in once the
        # weights are resident (and the warmups measured, when they run).
        measuring = (
            memory_plan.available_cache_memory is None
            and memory_ledger.sizes_after_load(self._devices)
        )
        self._kv_manager: PagedKVCacheManagerInterface = (
            NullKVCache(
                params=kv_params,
                max_batch_size=max_batch_size,
                max_seq_len=self._pipeline_model.max_seq_len,
                max_num_input_tokens=pipeline_config.runtime.max_num_input_tokens,
            )
            if measuring
            else load_kv_manager(
                params=kv_params,
                max_batch_size=max_batch_size,
                max_seq_len=self._pipeline_model.max_seq_len,
                session=session,
                available_cache_memory=memory_plan.available_cache_memory,
                model_name=pipeline_config.model.model_name,
                max_num_input_tokens=pipeline_config.runtime.max_num_input_tokens,
            )
        )

        self._encoder_cache: VisionEncoderCache[TextAndVisionContext] | None = (
            None
        )
        self._vision_encoding = vision_encoding(self._pipeline_model)
        if self._vision_encoding is not None:
            # A block reservation is carved from the measured budget, so
            # the warmups run with the entry-count cache, which reserves
            # nothing.
            self._encoder_cache = VisionEncoderCache[TextAndVisionContext](
                plan=None if measuring else memory_plan.vision_cache_plan,
                devices=self._devices,
            )

        # Device the sampler runs on. ``sample_on_host`` routes sampling to the
        # host CPU.
        self._sampler_device: Device = (
            CPU()
            if pipeline_config.sampling.sample_on_host
            else self._devices[0]
        )
        sampler_device_ref = DeviceRef.from_device(self._sampler_device)
        sampler_extensions = (
            ()
            if self._sampler_device.is_host
            else self._pipeline_model.sampler_custom_extensions
        )

        samplers = load_sampler_graphs(
            session,
            pipeline_config,
            sampler_device_ref,
            self.vocab_size,
            custom_extensions=sampler_extensions,
        )
        bitmask_sampler = samplers.get(GraphRole.SAMPLER_BITMASK)
        self._sampler_with_bitmask: Model | None = (
            bitmask_sampler.engine_model if bitmask_sampler else None
        )
        sampler = samplers.get(GraphRole.SAMPLER)
        self._sampler_without_bitmask: Model | None = (
            sampler.engine_model if sampler else None
        )
        self.compiled_modules = {
            **self._pipeline_model.compiled_graphs,
            **samplers,
        }

        # Pre-allocate pinned buffer for D2H token copies only when the
        # bitmask path is wired in. This buffer is used for async token
        # transfers in the guided decoding path. Allocated once and reused
        # across batches. Skip in virtual device mode (compile-only) since
        # VirtualDevice does not support memory allocation.
        self._pinned_new_tokens: Buffer | None = None
        if (
            pipeline_config.needs_bitmask_constraints
            and not self._sampler_device.is_host
            and not is_virtual_device_mode()
        ):
            self._pinned_new_tokens = Buffer(
                shape=(max_batch_size,),
                dtype=DType.int32,
                device=self._sampler_device,
                usage=Usage.STAGING | Usage.UNTRACKED,
            )

        if measuring:
            memory_ledger.size_kv_cache(self, memory_plan)

    def install_kv_manager(
        self,
        kv_manager: PagedKVCacheManagerInterface | None,
        memory_plan: MemoryPlan,
    ) -> None:
        """Replaces the KV cache the pipeline runs against.

        :func:`~max.pipelines.lib.memory_ledger.size_kv_cache` swaps the
        null cache the warmups ran against for the real one, passing
        ``None`` first so the null cache is gone before the real one
        claims its memory.

        Args:
            kv_manager: The cache, or ``None`` to drop the current one.
            memory_plan: The plan the cache was sized with.
        """
        self._kv_manager = kv_manager  # type: ignore[assignment]
        self._max_batch_size = memory_plan.planned_max_batch_size
        self.memory_plan = memory_plan
        if kv_manager is None:
            gc.collect()
        elif (
            self._vision_encoding is not None
            and memory_plan.vision_cache_plan is not None
        ):
            self._encoder_cache = VisionEncoderCache[TextAndVisionContext](
                plan=memory_plan.vision_cache_plan,
                devices=self._devices,
            )

    @property
    def max_batch_size(self) -> int:
        """Maximum number of requests that can be processed in a single batch."""
        return self._max_batch_size

    @property
    def pipeline_config(self) -> PipelineConfig:
        """Return the pipeline configuration."""
        return self._pipeline_config

    @property
    def tokenizer(
        self,
    ) -> PipelineTokenizer[
        TextGenerationContextType,
        npt.NDArray[np.integer[Any]],
        TextGenerationRequest,
    ]:
        """Return the tokenizer used for building contexts and decoding."""
        return self._tokenizer

    def update_for_structured_output(
        self,
        context: TextGenerationContextType,
        bitmask: npt.NDArray[np.int32],
        index: int,
    ) -> None:
        """Update context and logits bitmask for structured output.

        If a ``json_schema`` is present and no matcher is set, this compiles a
        grammar matcher and installs it on the context. It may also jump ahead in
        generation and fills the per-request token bitmask used to constrain the
        next-token distribution.

        Args:
            context: Request context to update.
            bitmask: Optional preallocated bitmask buffer; updated in-place.
            index: Global position into the bitmask for this request.

        Raises:
            InputError: If a JSON schema is provided but structured output is not
                enabled via sampling configuration.
        """
        self._structured_output.update_context(context, bitmask, index)

    def initialize_bitmask(
        self, batch: list[TextGenerationContextType]
    ) -> npt.NDArray[np.int32] | None:
        """Allocates a per-request token bitmask for structured decoding.

        Args:
            batch: The generation contexts for the batch.

        Returns:
            A bitmask array of shape [batch_size, vocab_size] if constrained
            decoding can fire for this worker; otherwise ``None``.
        """
        # The helper is enabled whenever the tokenizer can build an FSM, but
        # the bitmask-aware sampler is only compiled when constrained decoding
        # can actually fire. Allocating a bitmask without it would bind an
        # input the graph does not have, and would push a request the worker
        # cannot honor into ``update_context``.
        if not self._pipeline_config.needs_bitmask_constraints:
            return None

        if not self._structured_output.enabled:
            return None

        if all(
            context.json_schema is None and context.grammar is None
            for context in batch
        ):
            return None

        return self._structured_output.allocate_bitmask(len(batch))

    @traced
    def prepare_batch(
        self,
        batches: list[list[TextGenerationContextType]],
    ) -> tuple[
        Any,
        npt.NDArray[np.int32] | None,
        list[TextGenerationContextType],
    ]:
        """Prepare model inputs and ancillary state for execution.

        This flattens replica batches, optionally initializes constrained
        decoding bitmasks, ensures KV-cache reservations, and builds
        initial model inputs.

        Args:
            batches: Per-replica list of contexts.

        Returns:
            A tuple of:
                - ModelInputs: Prepared inputs for the step.
                - Optional[np.ndarray]: The structured decoding bitmask or None.
                - list[TextGenerationContextType]: The flattened context batch.
        """
        replica_batches: list[list[TextGenerationContextType]] = [
            self._maybe_sort_loras(batch) for batch in batches
        ]
        flat_batch = flatten2d(replica_batches)

        # Initialize a bitmask for structured output.
        bitmask = self.initialize_bitmask(flat_batch)

        # Keep a global index for bitmask indexing.
        for i, context in enumerate(flat_batch):
            # Update state for structured output. Initialize a matcher if needed, this includes:
            # - Initializing a matcher if needed [once per request]
            # - Jumping ahead in generation if possible
            # - Updating the bitmask for the context.
            if bitmask is not None:
                self.update_for_structured_output(context, bitmask, i)

        # Retrieve the KV Cache Inputs.
        kv_cache_inputs = self._kv_manager.runtime_inputs(replica_batches)

        # Log batch details
        if self.batch_info_output_fname is not None:
            self._record_batch_info(flat_batch)

        model_inputs = self._pipeline_model.prepare_initial_token_inputs(
            replica_batches=replica_batches,
            kv_cache_inputs=kv_cache_inputs,
        )

        if self._encoder_cache is not None:
            assert self._vision_encoding is not None
            vision_result = self._encoder_cache.run_vision_encode(
                self._vision_encoding,
                as_vision_context_batches(replica_batches),
                self._devices,
            )
            self._encoder_cache.finalize_vision_inputs(
                self._vision_encoding,
                model_inputs,
                self._devices,
                vision_result,
            )

        return (model_inputs, bitmask, flat_batch)

    @traced
    def _maybe_sort_loras(
        self, batch: list[TextGenerationContextType]
    ) -> list[TextGenerationContextType]:
        """Optionally sorts the batch by LoRA IDs.

        Requests that use the same LoRA are placed adjacent to each other.
        """
        if self._pipeline_model._lora_manager is None:
            return batch

        return self._pipeline_model._lora_manager.sort_lora_batch(batch)

    def _record_batch_info(self, contexts: Any) -> None:
        """Record per-step batch statistics for diagnostics.

        Args:
            contexts: Contexts in the step, providing ``start_idx`` and
                ``active_length``.

        Side Effects:
            Appends a ``BatchInfo`` entry to ``self.batch_infos``.
        """
        self.batch_infos.append(
            BatchInfo(
                past_seq_lens=[x.tokens.processed_length for x in contexts],
                seq_lens=[x.tokens.active_length for x in contexts],
            )
        )

    def __del__(self) -> None:
        """Flush recorded batch information to disk if configured.

        When ``MAX_BATCH_INFO_FILENAME`` is set, this writes a JSON file
        containing per-step batch statistics collected during execution.
        """
        if (
            hasattr(self, "batch_info_output_fname")
            and self.batch_info_output_fname is not None
        ):
            output = {
                "batch_data": [dataclasses.asdict(x) for x in self.batch_infos]
            }
            with open(self.batch_info_output_fname, "w") as f:
                json.dump(output, f, indent=2)
                f.flush()  # Refer to MAXSERV-893

    @traced
    def execute(
        self,
        inputs: TextGenerationInputs[TextGenerationContextType],
    ) -> PipelineOutputsDict[TextGenerationOutput]:
        """Processes the batch and returns decoded tokens.

        Executes the graph for a single decode step, samples the next token,
        then decodes and returns the generated tokens.
        """
        with self._request_validator:
            return self._execute(inputs)

    def _execute(
        self,
        inputs: TextGenerationInputs[TextGenerationContextType],
    ) -> PipelineOutputsDict[TextGenerationOutput]:
        # Prepare the batch.
        model_inputs, bitmask, flat_batch = self.prepare_batch(inputs.batches)

        curr_step_inputs = model_inputs
        batch_log_probabilities: list[list[LogProbabilities | None]] = []
        # Launch the forward pass before building the sampling processor so
        # its host-side setup overlaps the device forward, and so a model that
        # returns `next_tokens` skips the sampler entirely.
        model_outputs = self._launch_forward_pass(
            curr_step_inputs, flat_batch, step=0
        )

        # An internal check that the model is implemented correctly: a
        # variable-logits deployment needs rows beyond each request's last.
        row_indices = sampler_rows(
            flat_batch,
            self._pipeline_model.logit_row_kind,
            int(model_outputs.logits.shape[0]),
        )
        if (
            self._pipeline_config.sampling.enable_variable_logits
            and self._pipeline_model.logit_row_kind is LogitRows.LAST
        ):
            raise ValueError(
                "Model must return more than each request's last row when"
                " enable_variable_logits is True."
            )

        # Return early if the batch is empty.
        if len(flat_batch) == 0:
            return {}

        # Scoring precedes sampling: the sampler's penalty and min-token
        # processors edit the logits buffer in place.
        label_log_probabilities = self._label_scorer.score(
            model_outputs, flat_batch, row_indices
        )

        if model_outputs.next_tokens is not None:
            if bitmask is not None:
                raise AssertionError(
                    "Model returned next_tokens for a batch with a "
                    "structured-output bitmask."
                )
            next_tokens = model_outputs.next_tokens
            # [B] -> [B, 1]
            generated_tokens_device = next_tokens.view(
                dtype=next_tokens.dtype, shape=(next_tokens.shape[0], 1)
            )
        else:
            generated_tokens_device = self._sample(
                inputs,
                flat_batch,
                bitmask,
                curr_step_inputs,
                model_outputs,
                batch_log_probabilities,
                row_indices,
            )

        # Do the copy to host for each token generated. The tokens live on
        # whichever device produced them (the model device, or the host CPU
        # when ``sample_on_host`` is set), so stage the D2H copy from there.
        sampler_device = generated_tokens_device.device
        with Tracer("d2h_generated_tokens"):
            # Staging memory keeps the d2h transfer async on accelerators.
            # Left tracked (no UNTRACKED) so to_numpy() waits for the copy.
            generated_tokens_host = Buffer(
                shape=generated_tokens_device.shape,
                dtype=generated_tokens_device.dtype,
                device=sampler_device,
                usage=Usage.STAGING,
            )
            generated_tokens_host.inplace_copy_from(generated_tokens_device)
            generated_tokens_np = generated_tokens_host.to_numpy()

        res = update_context_and_prepare_responses(
            generated_tokens_np,
            flat_batch,
            batch_log_probabilities=batch_log_probabilities,
            enable_log_probs=inputs.enable_log_probs,
        )
        # A chunked-prefill step emits no output for its request, so its
        # scores wait for the step that finishes the prompt.
        for request_id, scores in label_log_probabilities.items():
            if request_id in res:
                res[request_id].label_log_probabilities = scores

        # Update the cache lengths in our kv_cache manager.
        # This should be done after the contexts are updated.
        self._pipeline_model.finalize_kv_cache_writes(inputs.flat_batch)
        for ctx in inputs.flat_batch:
            self._kv_manager.step(ctx)

        return res

    def _sample(
        self,
        inputs: TextGenerationInputs[TextGenerationContextType],
        flat_batch: list[TextGenerationContextType],
        bitmask: npt.NDArray[np.int32] | None,
        curr_step_inputs: ModelInputs,
        model_outputs: ModelOutputs,
        batch_log_probabilities: list[list[LogProbabilities | None]],
        row_indices: npt.NDArray[np.int64] | None,
    ) -> Buffer:
        """Runs the sampler graph over the step's logits.

        Appends this step's log probabilities to `batch_log_probabilities`
        when the batch requests them, and returns the ``[B, 1]`` generated
        tokens on the sampler device.
        """
        # If structured output is present in the batch, use the sampler with bitmask.
        sampler: Model
        if bitmask is not None:
            assert self._sampler_with_bitmask is not None, (
                "Sampler must be built with bitmask sampling"
            )
            sampler = self._sampler_with_bitmask
        else:
            assert self._sampler_without_bitmask is not None
            sampler = self._sampler_without_bitmask

        with Tracer("FusedSamplingProcessor"):
            sampling_processor = FusedSamplingProcessor(
                sampler=sampler,
                pipeline_config=self._pipeline_config,
                context_batch=flat_batch,
                device=self._sampler_device,
                pinned_new_tokens=self._pinned_new_tokens,
                bitmask=bitmask,
                vocab_size=self.vocab_size,
            )
        batch_processors: list[BatchLogitsProcessor] = [sampling_processor]

        # Sample next token.
        with Tracer("sample_next_token"):
            sample_logits = sample_logits_rows(
                model_outputs.logits,
                model_outputs.next_token_logits,
                row_indices,
                inputs.enable_log_probs,
            )
            apply_logits_processors(
                context_batch=flat_batch,
                batch_logits=sample_logits,
                batch_processors=batch_processors,
            )
            new_tokens = sampling_processor.new_tokens
            assert new_tokens is not None

        if inputs.enable_log_probs:
            # Log probabilities read the rows the processors edited, under
            # every row kind, not a fresh copy of the raw logits.
            model_outputs = dataclasses.replace(
                model_outputs, next_token_logits=sample_logits
            )
            with Tracer("compute_log_probabilities"):
                try:
                    batch_log_probabilities.append(
                        self._pipeline_model.compute_log_probabilities(
                            self.session,
                            curr_step_inputs,
                            model_outputs,
                            new_tokens,
                            inputs.batch_top_log_probs,
                            inputs.batch_echo,
                        )
                    )
                except NotImplementedError:
                    logger.warning(
                        "Unable to compute log probabilities for"
                        f" {self._pipeline_config.model.model_path}"
                    )
                    batch_log_probabilities.append([None for _ in flat_batch])

        return sampling_processor.generated_tokens

    def _launch_forward_pass(
        self,
        curr_step_inputs: ModelInputs,
        flat_batch: list[TextGenerationContextType],
        step: int,
    ) -> ModelOutputs:
        with Tracer(f"forward_pass_step_{step}"):
            try:
                model_outputs = self._pipeline_model.execute(
                    model_inputs=curr_step_inputs
                )
                return model_outputs
            except Exception:
                batch_size = len(flat_batch)
                cache_tokens = sum(
                    ctx.tokens.processed_length for ctx in flat_batch
                )
                input_tokens = sum(
                    ctx.tokens.active_length for ctx in flat_batch
                )
                logger.error(
                    "Encountered an exception while executing batch: "
                    f"{batch_size=:}, {cache_tokens=:}, {input_tokens=:}"
                )
                raise  # re-raise the original exception

    def release(self, request_id: RequestID) -> None:
        """Release model-specific resources for a completed request.

        Primary and extra KV cache lifecycle is managed by the batch
        constructor.  This method drops the request's vision-encoder-cache
        references and any model-specific state.
        """
        if self._encoder_cache is not None:
            self._encoder_cache.release_request(request_id)
        if hasattr(self._pipeline_model, "release"):
            self._pipeline_model.release(request_id)

    @property
    def kv_manager(self) -> PagedKVCacheManagerInterface:
        """Returns the KV cache manager for this pipeline."""
        return self._kv_manager

    def batch_vision_metrics(self) -> VisionEncoderMetrics | None:
        """Returns vision encoder metrics for the most recent batch.

        Returns ``None`` for text-only models and for batches that did no
        vision encoding (such as decode steps). The metrics come from the
        pipeline-owned :class:`VisionEncoderCache`, if this pipeline has one;
        otherwise, for a model that owns its encoder cache internally, from
        :class:`SupportsPooledVisionMetrics`.
        """
        if self._encoder_cache is not None:
            return self._encoder_cache.pop_metrics()
        if isinstance(self._pipeline_model, SupportsPooledVisionMetrics):
            return self._pipeline_model.pop_vision_metrics()
        return None

    def batch_video_metrics(self) -> VideoEncoderMetrics | None:
        """Returns video encoder metrics for the most recent batch.

        Returns ``None`` for models with no video support and for batches
        that did no video encoding. Video encoding has no pipeline-owned
        cache equivalent to :class:`VisionEncoderCache`, so this only ever
        comes from a model implementing :class:`SupportsPooledVisionMetrics`.
        """
        if isinstance(self._pipeline_model, SupportsPooledVisionMetrics):
            return self._pipeline_model.pop_video_metrics()
        return None
