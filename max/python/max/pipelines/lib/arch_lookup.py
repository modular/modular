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

"""Architecture registration and lookup tables.

This module is a leaf: it is importable by the config layer
(``max.pipelines.lib.config``), so it must not import ``registry.py`` or the
config layer at runtime. Heavyweight types referenced by
:class:`SupportedArchitecture` fields are gated under ``TYPE_CHECKING``.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

from max.graph.weights import WeightsFormat
from max.nn import Module
from max.nn.legacy.layer import Module as GraphApiModule
from max.pipelines.modeling.types import InputModality, PipelineTask

from .graph_specs import GraphRole
from .interfaces.pipeline_model import PipelineModel
from .pipeline_executor import PipelineExecutor
from .registration_graph_api import registered_pipeline_model
from .tokenizer import TextTokenizer
from .weight_transform import WeightRule, WeightTransform

if TYPE_CHECKING:
    from max.graph.weights import WeightsAdapter
    from max.pipelines.context import (
        AudioContext,
        PixelContext,
        TextAndVisionContext,
        TextContext,
    )
    from max.pipelines.diffusion.config import TaylorSeerDefaults
    from max.pipelines.modeling.config_enums import SupportedEncoding
    from max.pipelines.modeling.types import (
        EmbeddingsContext,
        PipelineTokenizer,
    )
    from max.pipelines.speculative import SpeculativeConfig
    from max.pipelines.weights.hf_utils import HuggingFaceRepo
    from transformers import PreTrainedConfig

    from .config import PipelineConfig
    from .interfaces import ArchConfig
    from .registration_draft import DraftRegistration

logger = logging.getLogger("max.pipelines")

__all__ = [
    "ArchitectureTaskMismatch",
    "PipelineModelType",
    "SupportedArchitecture",
    "find_architecture_task",
]

PipelineModelType: TypeAlias = type[
    PipelineModel[Any] | PipelineExecutor[Any, Any, Any] | Module[Any, Any]
]
"""The class of a model implementation that an architecture registers. A
:class:`PipelineModel`, a :class:`PipelineExecutor`, or a
:class:`~max.nn.Module`.
"""


class TokenizerModelConfig(Protocol):
    """The identity fields a tokenizer's repo and revision come from.

    ``MAXModelConfig`` satisfies this as written.
    """

    @property
    def model_path(self) -> str:
        """The Hugging Face repo id or local model directory."""

    @property
    def huggingface_model_revision(self) -> str:
        """The revision the checkpoint was requested at."""


_TOKENIZER_FILE_NAMES = ("tokenizer.json", "tokenizer_config.json")
"""The files a checkpoint's own directory must hold to own its tokenizer."""

_COMMUNITY_TEXT_ARCHITECTURES: dict[str, str] = {
    "Gemma3ForCausalLM": "max[contrib]",
    "Gemma3ForConditionalGeneration": "max[contrib]",
    "Qwen3ForCausalLM": "max[contrib]",
    "Qwen3MoeForCausalLM": "max[contrib]",
}
"""Architecture names whose text generation ships in an optional extra.

The built-in tree may declare the same name for another task: Qwen3's
embeddings architecture holds ``Qwen3ForCausalLM``. Resolving a text request to
that declaration would serve the wrong pipeline, so a lookup that finds only
another task's declaration says which extra provides the text one.
"""


class ArchitectureTaskMismatch(ValueError):
    """A name is registered, but not for the requested task.

    Raised by :meth:`ArchLookup.resolve` so a caller never runs another task's
    implementation, such as a text-generation request answered by an
    embeddings declaration that holds the same architecture name.
    """

    def __init__(
        self,
        name: str,
        task: PipelineTask,
        registered_task: PipelineTask,
        *,
        community_extra: str | None = None,
    ) -> None:
        """Records the requested name and task beside the registered task.

        Args:
            name: The architecture name the caller looked up.
            task: The task the caller requested.
            registered_task: The task the name is registered for.
            community_extra: The extra that provides ``task`` for ``name`` when
                it is not part of this installation.
        """
        message = (
            f"Architecture '{name}' does not support the '{task.value}' task:"
            f" it is registered for '{registered_task.value}'."
        )
        if community_extra is not None:
            message += (
                f" Its '{task.value}' implementation ships in the"
                f" '{community_extra}' extra; install it with"
                f' `pip install "{community_extra}"`.'
                f" To serve the '{registered_task.value}' task instead,"
                f" pass `--task {registered_task.value}`."
            )
        super().__init__(message)
        self.name = name
        """The architecture name the caller looked up."""
        self.task = task
        """The task the caller requested."""
        self.registered_task = registered_task
        """The task the name is registered for."""
        self.community_extra = community_extra
        """The extra providing ``task`` for ``name``, or ``None``."""


@dataclass(frozen=False)
class SupportedArchitecture:
    """Represents a model architecture configuration for MAX pipelines.

    Defines the components and settings required to
    support a specific model architecture within the MAX pipeline system.
    Each `SupportedArchitecture` instance encapsulates the model implementation,
    tokenizer, supported encodings, and other architecture-specific configuration.

    New architectures should be registered into the :obj:`PipelineRegistry`
    using the :obj:`~PipelineRegistry.register()` method.

    For example, define the components of a custom architecture:

    .. code-block:: python

        from max.graph.weights import WeightsFormat
        from max.pipelines.context import TextContext
        from max.pipelines.lib.interfaces.pipeline_model import (
            ModelOutputs,
            PipelineModel,
        )
        from max.pipelines.lib.registry import SupportedArchitecture
        from max.pipelines.lib.tokenizer import TextTokenizer
        from max.pipelines.modeling.types import PipelineTask

        # A concrete PipelineModel subclass. Registration stores the class
        # itself, so it is never instantiated here.
        class MyModel(PipelineModel[TextContext]):
            def execute(self, model_inputs) -> ModelOutputs:
                raise NotImplementedError

        class MyModelConfig:
            pass

        my_architecture = SupportedArchitecture(
            name="MyModelForCausalLM",  # Must match your Hugging Face model class name
            example_repo_ids=[
                "your-org/your-model-name",  # Add example model repository IDs
            ],
            default_encoding="q4_k",
            supported_encodings={
                "q4_k",
                "bfloat16",
                # Add other encodings your model supports
            },
            pipeline_model=MyModel,
            tokenizer=TextTokenizer,
            context_type=TextContext,
            config=MyModelConfig,  # Architecture-specific config class
            default_weights_format=WeightsFormat.safetensors,
            multi_gpu_supported=True,  # Set based on your implementation capabilities
            required_arguments={"some_arg": True},
            task=PipelineTask.TEXT_GENERATION,
        )
    """

    name: str
    """The name of the model architecture that must match the Hugging Face model class name."""

    example_repo_ids: list[str]
    """A list of Hugging Face repository IDs that use this architecture for testing and validation purposes."""

    default_encoding: SupportedEncoding
    """The default quantization encoding to use when no specific encoding is requested."""

    # TODO: This should be a set[SupportedEncoding] once we remove the sentinel None value.
    supported_encodings: set[SupportedEncoding]
    """A dictionary of supported quantization encodings."""

    pipeline_model: PipelineModelType | None = field(default=None, kw_only=True)
    """The model class that defines the graph structure and execution logic.

    Accepts either a :class:`PipelineModel` subclass (for LLM and other
    token-generation architectures) or a :class:`PipelineExecutor` subclass
    (for newer executor-based architectures such as diffusion pipelines).
    ``None`` for a draft architecture that only runs beside a target, inside
    a unified spec-decode graph: it registers for config resolution, and
    builds its module through its config class.

    An architecture that registers :attr:`modules` leaves this unset, and
    the framework builds it from the registration.
    """

    modules: Mapping[str, type[Module[..., Any] | GraphApiModule]] = field(
        default_factory=dict, kw_only=True
    )
    """The module class of each role the architecture fills, keyed by
    :class:`~max.pipelines.lib.graph_specs.GraphRole`.

    The framework constructs each as ``module_cls(config)`` from the
    finalized :attr:`config`, and its ``forward`` (``__call__`` for a
    graph-API :class:`~max.nn.legacy.Module`) takes and returns the role's
    contract from :mod:`max.pipelines.lib.role_contracts`. A ``DRAFT`` is a
    component of a speculative pairing, constructed through :attr:`draft`,
    and has no standalone serving pipeline.
    """

    draft: DraftRegistration[Any, Any] | None = field(
        default=None, kw_only=True
    )
    """The registered draft's construction and proposer contract.

    A draft-only architecture has no standalone pipeline model. An architecture
    with both roles serves its decoder normally until speculation is requested.
    """

    task: PipelineTask
    """The pipeline task type that this architecture supports."""

    tokenizer: Callable[..., PipelineTokenizer[Any, Any, Any]]
    """A callable that returns a `PipelineTokenizer` instance for preprocessing model inputs."""

    default_weights_format: WeightsFormat
    """The weights format expected by the `pipeline_model`."""

    context_type: type[
        TextContext | EmbeddingsContext | PixelContext | AudioContext
    ]
    """The context class type that this architecture uses for managing request state and inputs.

    This should be a class (not an instance) carrying the state and inputs of
    one request, in whichever form the architecture's task calls for: a
    `TextContext` or `EmbeddingsContext` protocol implementation for token and
    embedding models, or a `PixelContext` or `AudioContext` subclass for the
    media tasks.
    """

    config: type[ArchConfig]
    """The architecture-specific configuration class for the model.

    This class must implement the :obj:`ArchConfig` protocol, providing an
    :obj:`initialize` method that creates a configuration instance from a
    :obj:`PipelineConfig`. For models with KV cache, this should be a class
    implementing :obj:`ArchConfigWithKVCache` to enable KV cache memory estimation.
    """

    weight_adapters: dict[WeightsFormat, WeightsAdapter] = field(
        default_factory=dict
    )
    """A dictionary of weight format adapters for converting checkpoints from different formats to the default format."""

    weight_rules: Callable[[PreTrainedConfig], Sequence[WeightRule]] | None = (
        None
    )
    """Returns the rules that map a checkpoint in :attr:`default_weights_format`
    onto the graph's weights, given the checkpoint's Hugging Face config.

    The pipeline builds one :class:`~max.pipelines.lib.WeightTransform` from the
    rules, loads the checkpoint through it, and exports it with the pipeline.
    Checkpoints in other formats keep their :attr:`weight_adapters`.
    """

    tokenizer_artifacts: Callable[[], tuple[str, str | None]] | None = None
    """The repo and revision this architecture's tokenizer files load from.

    ``None``, the default, loads them from the checkpoint's own repo at the
    configured revision. A release that ships weights and metadata only names
    the sibling repo its ``tokenizer.json``, ``tokenizer_config.json`` and chat
    template come from, at the revision they are pinned to: the returned
    revision, or the configured one when it is empty, so a deployment boots
    one tokenizer whatever the checkpoint's ``main`` moves to.
    """

    def tokenizer_source(
        self, model_config: TokenizerModelConfig
    ) -> tuple[str, str]:
        """The ``(repo_id, revision)`` this architecture's tokenizer loads from.

        Args:
            model_config: The model config whose checkpoint is being served.

        Returns:
            The repo and revision to load ``tokenizer.json``,
            ``tokenizer_config.json`` and the chat template from.
        """
        if self.tokenizer_artifacts is None:
            return (
                model_config.model_path,
                model_config.huggingface_model_revision,
            )
        # A checkpoint served from a local directory keeps its own tokenizer
        # files when it has them: the pinned sibling repo exists for a release
        # that ships weights and metadata only, and a localized or patched
        # tokenizer in that directory must not be overruled by it.
        local = Path(model_config.model_path)
        if local.is_dir() and any(
            (local / name).is_file() for name in _TOKENIZER_FILE_NAMES
        ):
            return (
                model_config.model_path,
                model_config.huggingface_model_revision,
            )
        repo_id, revision = self.tokenizer_artifacts()
        if not revision:
            return repo_id, model_config.huggingface_model_revision
        requested = model_config.huggingface_model_revision
        # A pin is a deliberate answer, but a caller who asked for another
        # revision of the tokenizer files should see that it was overruled
        # rather than wonder why its flag did nothing. The default (`main`) is
        # not a request for a revision, so it is not reported.
        if requested and requested not in ("main", revision):
            logger.info(
                "%s pins its tokenizer artifacts to %s; the requested revision"
                " %s is not used for them.",
                repo_id,
                revision,
                requested,
            )
        return repo_id, revision

    use_weight_rules: bool = False
    """Whether the pipeline loads the checkpoint through :attr:`weight_rules`
    rather than :attr:`weight_adapters`."""

    weight_rules_for_artifacts_only: bool = False
    """Whether :attr:`use_weight_rules` applies only to a pipeline artifact
    export (``PipelineConfig.artifact_export``). Every other load, serving
    and bare MEF exports included, keeps :attr:`weight_adapters` and the
    weight and graph contract they produce, while an architecture migrates
    to its artifact."""

    prefix_caching_in_artifacts: bool = False
    """Whether a pipeline artifact serves prefix caching that
    :attr:`required_arguments` turns off for MAX Serve. Set by an
    architecture whose request-private window caches
    (:attr:`~max.nn.kv_cache.KVCacheParams.request_private`) only the
    artifact's engine rebuilds on a prefix hit."""

    prefill_chunks_start_on_pages: bool = False
    """Whether every prefill chunk must start on a KV page. A pipeline
    artifact export then rounds the prefill tokens a step takes down to a
    whole number of pages."""

    multi_gpu_supported: bool = False
    """Whether the architecture supports multi-GPU execution."""

    input_modalities: set[InputModality] = field(
        default_factory=lambda: {InputModality.TEXT}
    )
    """The set of input modalities this architecture accepts.

    Defaults to text-only. Multimodal architectures should declare all
    supported input types explicitly, such as
    ``{InputModality.TEXT, InputModality.IMAGE}`` for vision-language models.
    """

    required_arguments: dict[str, bool | int | float] = field(
        default_factory=dict
    )
    """A dictionary specifying required values for PipelineConfig options."""

    checkpoints_recurrent_state: bool = False
    """Whether this architecture carries recurrent state a prefix hit must resume.

    A prefix hit is safe only where the state that consumed exactly that
    prefix is restored with it."""

    prefix_caching_under_spec: bool = True
    """Whether a ModuleV3 pairing that speculates over this recurrent target
    keeps prefix caching on.

    Read only when :attr:`checkpoints_recurrent_state` is set: a graph-API
    recurrent target always turns it off under speculation."""

    plans_decoder_replay: bool = False
    """Whether the architecture's decoder plans a host-planned kept-row
    replay at all.

    Only an architecture that plans one resolves a missing
    ``decoder_replay`` key on under a pipeline artifact export; one
    without the mechanism serves and exports with no replay, so its
    per-row verify exports refuse on no replay ground."""

    context_validators: list[
        Callable[[TextContext | TextAndVisionContext | PixelContext], None]
    ] = field(default_factory=list)
    """A list of callable validators that verify context inputs before model execution.

    These validators are called during context creation to ensure inputs meet
    model-specific requirements. Validators should raise `InputError` for invalid
    inputs, providing early error detection before expensive model operations.

    .. code-block:: python

        from max.pipelines.context import TextAndVisionContext, TextContext
        from max.pipelines.context.exceptions import InputError

        def validate_single_image(context: TextContext | TextAndVisionContext) -> None:
            if isinstance(context, TextAndVisionContext):
                if context.pixel_values and len(context.pixel_values) > 1:
                    raise InputError(f"Model supports only 1 image, got {len(context.pixel_values)}")

        # Pass ``context_validators=[validate_single_image]`` to
        # ``SupportedArchitecture`` when registering the architecture.
        validators = [validate_single_image]
    """

    supports_empty_batches: bool = False
    """Whether the architecture can handle empty batches during inference.

    When set to True, the pipeline can process requests with zero-sized batches
    without errors. This is useful for certain execution modes and expert parallelism.
    Most architectures do not require empty batch support and should leave this as False.
    """

    requires_max_batch_context_length: bool = False
    """Whether the architecture requires a max batch context length to be specified.

    If True and max_batch_context_length is not specified, we will default to
    the max sequence length of the model.
    """

    tool_parser: str | Callable[[HuggingFaceRepo], str] | None = None
    """Optional default tool parser for this architecture.

    Either a registered parser name (str), or a callable that takes the
    model's :class:`HuggingFaceRepo` handle (carrying ``repo_id``,
    ``revision``, ``subfolder``, and ``trust_remote_code``) and returns a
    registered parser name. Use the callable form when one architecture
    name covers multiple checkpoint revisions with different tool-call
    grammars (for example, DeepSeek V3 vs V3.1). The callable is invoked
    once during pipeline config resolution and the resulting string is
    stored on ``runtime.tool_parser``.

    The returned name must correspond to a parser registered via
    :func:`max.pipelines.lib.tool_parsing.register`. When set, the
    pipeline config falls back to this value for ``runtime.tool_parser``
    if the user did not explicitly configure one.

    If None, no tool parser is enabled by default and the serving layer
    falls back to its baseline parser.
    """

    format_spec: Path | Callable[[HuggingFaceRepo], Path | None] | None = None
    """Optional FormatSpec document for this architecture's checkpoints.

    The path of the JSON document describing the tool-call and reasoning
    format a checkpoint was trained with, or a callable that takes the
    model's :class:`HuggingFaceRepo` handle and returns that path, or
    ``None`` when the checkpoint has none. Use the callable form when one
    architecture serves checkpoints with different formats. ``max export``
    copies the document into the pipeline artifact.

    If None, the artifact carries no FormatSpec and tool calls are served
    unconstrained.
    """

    mach_only: bool = False
    """Whether only Mach serves this architecture: the Python engine can't.

    ``max serve`` serves every text-generation architecture on Mach unless
    the config hits a gap the Mach worker can't serve, which falls back to
    the Python engine. A Mach-only architecture has no fallback: a gap fails
    startup, and ``max serve --legacy`` refuses it. See
    :func:`max.pipelines.lib.serve_engine.select_engine`.
    """

    tokenizer_family: (
        tuple[str, str | None]
        | Callable[[HuggingFaceRepo], tuple[str, str | None] | None]
        | None
    ) = None
    """Optional orchestrator tokenizer family for this architecture's checkpoints.

    The family and flavor the orchestrator builds its fast-path tokenizer
    from, such as ``("gemma4", "thinking")`` or ``("llama3", None)`` for a
    family with one flavor, or a callable that takes the model's
    :class:`HuggingFaceRepo` handle and returns them, or ``None`` for a
    checkpoint with no family code. ``max export`` records them in the
    pipeline artifact's ``tokenizer`` section.

    If None, the artifact names no family, and the orchestrator picks it by
    model name as it does without an artifact.
    """

    batching: type[Any] | None = None
    """Optional batch processor for input/output handling.

    When set, must be a :class:`~max.pipelines.lib.interfaces.batch_processor.BatchProcessor`
    subclass. The processor class is applied to :attr:`pipeline_model` at
    registration time via :attr:`~max.pipelines.lib.interfaces.pipeline_model.PipelineModel.batch_processor_cls`.
    Ragged text models should subclass
    :class:`~max.pipelines.lib.interfaces.batch_processor.RaggedBatchProcessor`.

    Every token-generation model needs a batch processor. It's easiest to
    use or subclass an existing one (for example,
    ``batching=Llama3BatchProcessor``).

    .. code-block:: python

        from max.pipelines.lib.interfaces.batch_processor import (
            SingleReplicaRaggedBatchProcessor,
        )

        class MyBatchProcessor(SingleReplicaRaggedBatchProcessor):
            def _make_inputs(
                self,
                *,
                tokens,
                input_row_offsets,
                return_n_logits,
                kv_cache_inputs,
                signal_buffers,
            ):
                ...  # Build the ModelInputs.

        # Pass ``batching=MyBatchProcessor`` to ``SupportedArchitecture``
        # when registering the architecture.

    .. invisible-code-block: python

        from max.pipelines.lib.interfaces.batch_processor import (
            BatchProcessor,
        )

        assert issubclass(MyBatchProcessor, BatchProcessor)
    """

    reasoning_parser: str | None = None
    """Optional default reasoning parser name for this architecture.

    The name must correspond to a parser registered via
    :func:`max.pipelines.lib.reasoning.register`. When set, the pipeline
    config will fall back to this value for ``runtime.reasoning_parser`` if
    the user did not explicitly configure one. Different model architectures
    emit reasoning content in different formats (for example, Kimi K2.5 wraps
    reasoning in ``<think>...</think>``), so the appropriate default is
    architecture-specific.

    If None, no reasoning parser is enabled by default and the user must
    opt in by setting ``runtime.reasoning_parser`` explicitly.
    """

    default_structured_output_backend: str | None = None
    """Optional default structured output backend for this architecture.

    When set to ``"xgrammar"``, the pipeline config
    will use this value for ``sampling.structured_output_backend`` if the
    user did not explicitly configure one. This allows architectures that
    work better with a specific backend to override the global default.

    If None, the global default from ``SamplingConfig`` is used.
    """

    default_structured_output_any_whitespace: bool | None = None
    """Optional default for whitespace-tolerant structured-output grammars.

    When set, the pipeline config will use this value for
    ``sampling.structured_output_any_whitespace`` if the user did not
    explicitly configure one. ``False`` constrains ``response_format``
    generation to compact JSON (the runaway-generation mitigation);
    ``True`` lets the grammar accept whitespace between JSON tokens, which
    some models need at structural boundaries.

    If None, the global default (compact JSON) is used.
    """

    denoising_cache_defaults: TaylorSeerDefaults | None = None
    """TaylorSeer tuning for this architecture. User-set fields always win."""

    checkpoint_draft_width: (
        Callable[[SpeculativeConfig, Any, Any], int] | None
    ) = None
    """Returns the draft width this checkpoint was trained for.

    Set it when the checkpoint fixes the width rather than the user.
    """

    draft_architectures: Mapping[str, Mapping[str, str]] = field(
        default_factory=dict
    )
    """The draft architecture registered for a draft checkpoint served beside
    this target, by speculative method and then by the architecture name the
    checkpoint declares.

    A checkpoint may declare a name several drafts share, so the target picks
    the draft whose module it can call. A name not listed stands for itself.
    """

    checkpoint_drafts: Mapping[str, str] = field(default_factory=dict)
    """The draft architecture this target's own checkpoint ships, by
    speculative method, as vLLM's ``hf_config_override`` names an MTP draft
    from its target's model type."""

    spec_decode_graph_names: Mapping[str, str] = field(default_factory=dict)
    """The names an engine looks the fused graph up by, under the draft's
    architecture name or the speculative method. A pairing not listed is named
    ``unified_{method}``."""

    supports_overlap_scheduler: bool = True
    """Whether this architecture supports auto-enabling the overlap scheduler.

    When ``False``, the overlap scheduler is not auto-enabled for this
    architecture even when otherwise eligible. Users can still enable it
    via ``--enable-overlap-scheduler``.
    """

    supports_nvfp4_kv_cache: bool = False
    """Whether this architecture implements ``kv_cache_format="float4_e2m1fn"``.

    An NVFP4 cache stores packed values with scales that only an
    architecture's own writer and attention ops know how to handle, so the
    format is rejected at config time for every architecture that does not
    opt in.
    """

    supports_device_graph_capture: bool = True
    """Whether this architecture supports auto-enabling device graph capture.

    When ``False``, device graph capture is not auto-enabled for this
    architecture even when otherwise eligible. Users can still force-enable
    via ``--device-graph-capture --force``.
    """

    supports_spec_decode_mixed_batches: bool = False
    """Whether this architecture's speculative graph is per-row correct on
    mixed prefill+decode verify batches.

    When ``False``, the Python engine refuses speculative decoding with
    ``--enable-in-flight-batching`` on this architecture.
    """

    cascade_pipeline_factory: Callable[[PipelineConfig], object] | None = None
    """Optional cascade pipeline factory for a task other than text generation.

    A ``CascadePipeline`` subclass (from ``max.experimental.cascade``) that
    accepts a :class:`PipelineConfig` in its constructor. The cascade server
    constructs ``cascade_pipeline_factory(config)`` for the architecture, such
    as an image-generation pipeline. Text generation needs none: cascade
    serves it through its common text-generation pipeline.

    The return is annotated ``object`` rather than ``CascadePipeline`` because
    the cascade layer sits *above* :mod:`max.pipelines`; importing the base
    class here to tighten the annotation would invert that dependency (the
    cascade server narrows the constructed value back to ``CascadePipeline``).
    ``None`` serves the architecture through the standard server's request
    handling, or the common text-generation pipeline on Mach.
    """

    pipeline_cls: type | None = None
    """Optional pipeline class overriding the task-based default from
    :func:`get_pipeline_for_task`.

    Most architectures leave this ``None`` and are driven by the standard
    task pipelines. Set it when an architecture needs a bespoke generation
    loop that the stock one-token-per-step
    :class:`~max.pipelines.lib.pipeline_variants.text_generation.TextGenerationPipeline`
    cannot express — for example block-diffusion text generation, which runs
    an encoder pass plus an inner denoising loop and emits a whole token
    block per scheduler step. The value must be a
    :class:`~max.pipelines.lib.pipeline_variants.text_generation.TextGenerationPipeline`
    subclass (or compatible) selected in ``retrieve_factory``.
    """

    def __post_init__(self) -> None:
        draft_cls = self.modules.get(GraphRole.DRAFT)
        if (draft_cls is None) != (self.draft is None):
            raise ValueError(
                "DRAFT modules and draft registration must be declared together"
            )
        if draft_cls is not None and not issubclass(
            draft_cls, (Module, GraphApiModule)
        ):
            raise TypeError("a registered draft must be a module class")
        serving = tuple(
            (role, module)
            for role, module in self.modules.items()
            if role != GraphRole.DRAFT
        )
        # A derived architecture, such as a speculative pairing, keeps the
        # pipeline model it sets.
        if serving and self.pipeline_model is None:
            self.pipeline_model = registered_pipeline_model(
                self.task,
                self.config,
                serving,
                self.batching,
            )

    def checkpoint_adapters(
        self, huggingface_config: PreTrainedConfig, *, artifact_export: bool
    ) -> dict[WeightsFormat, WeightsAdapter]:
        """Returns the adapters a pipeline loads the checkpoint through.

        Args:
            huggingface_config: The checkpoint's config, which
                :attr:`weight_rules` reads.
            artifact_export: Whether the pipeline is built for a pipeline
                artifact (``PipelineConfig.artifact_export``), which
                :attr:`weight_rules_for_artifacts_only` reads.

        Raises:
            ValueError: If :attr:`use_weight_rules` is set without
                :attr:`weight_rules`.
        """
        if not self.use_weight_rules or (
            self.weight_rules_for_artifacts_only and not artifact_export
        ):
            return self.weight_adapters
        if self.weight_rules is None:
            raise ValueError(
                f"{self.name} sets use_weight_rules but has no weight_rules"
            )
        transform = WeightTransform(self.weight_rules(huggingface_config))
        # Checkpoints in other formats, such as GGUF, keep their adapters.
        return {**self.weight_adapters, self.default_weights_format: transform}

    def artifact_adapter(
        self, huggingface_config: PreTrainedConfig
    ) -> WeightsAdapter | None:
        """Returns the adapter a pipeline artifact loads its checkpoint through.

        An engine that boots the artifact loads safetensors checkpoints only.

        Args:
            huggingface_config: The checkpoint's config, which
                :attr:`weight_rules` reads.
        """
        return self.checkpoint_adapters(
            huggingface_config, artifact_export=True
        ).get(WeightsFormat.safetensors)

    def draft_architecture(self, method: str, checkpoint_name: str) -> str:
        """Returns the registered draft architecture of a draft checkpoint.

        Args:
            method: The speculative method.
            checkpoint_name: The architecture name the checkpoint declares.
        """
        return self.draft_architectures.get(method, {}).get(
            checkpoint_name, checkpoint_name
        )

    @property
    def tokenizer_cls(self) -> type[PipelineTokenizer[Any, Any, Any]]:
        """Returns the tokenizer class for this architecture."""
        if isinstance(self.tokenizer, type):
            return self.tokenizer
        # Otherwise fall back to PipelineTokenizer.
        return TextTokenizer


def checkpoint_format_spec(
    arch: SupportedArchitecture | None, repo: HuggingFaceRepo
) -> Path | None:
    """Returns the FormatSpec document the architecture names for a checkpoint.

    Args:
        arch: The pipeline's architecture.
        repo: The checkpoint.

    Returns:
        The document's path, or ``None`` when the architecture names none.
    """
    if arch is None or arch.format_spec is None:
        return None
    if callable(arch.format_spec):
        return arch.format_spec(repo)
    return arch.format_spec


def _other_variant(name: str) -> str:
    """Returns the other ``_ModuleV3`` variant name of ``name``."""
    if name.endswith("_ModuleV3"):
        return name.removesuffix("_ModuleV3")
    return name + "_ModuleV3"


class ArchLookup:
    """Architecture tables plus registration and selection logic.

    Owns the tables behind architecture lookup: the primary name table, the
    ``(name, task)`` disambiguation table, and the lazy-registration table.
    :class:`~max.pipelines.lib.registry.PipelineRegistry` delegates its
    architecture concerns here; the global registry shares :obj:`ARCH_LOOKUP`
    so config-layer lookups hit the same table.
    """

    def __init__(self) -> None:
        # Primary lookup by architecture name
        self.architectures: dict[str, SupportedArchitecture] = {}
        # Secondary lookup for architectures with duplicate names, keyed by (name, task)
        self._architectures_by_task: dict[
            tuple[str, PipelineTask], SupportedArchitecture
        ] = {}
        # Deferred registrations: architecture name -> list of (module, symbol,
        # package) describing *how* to import the SupportedArchitecture. The
        # module is imported lazily the first time the name is looked up (see
        # register_lazy / materialize). A name maps to a list because
        # several modules may register the same name under different tasks.
        self._lazy_architectures: dict[
            str, list[tuple[str, str, str | None]]
        ] = {}
        # Already-imported module specs; repeated calls must not re-register.
        self._imported_custom_arch_specs: set[str] = set()
        # Names registered with _register_builtin_lazy: the ones MAX ships.
        self._builtin_names: set[str] = set()
        # Names a custom module registered, possibly over a built-in name.
        self._custom_names: set[str] = set()

    def _bind_batch_processor(
        self, architecture: SupportedArchitecture
    ) -> None:
        """Binds a declared batch processor onto its pipeline model."""
        if architecture.batching is None:
            return
        from .interfaces.pipeline_model import PipelineModel

        pipeline_model_cls = architecture.pipeline_model
        if not isinstance(pipeline_model_cls, type) or not issubclass(
            pipeline_model_cls, PipelineModel
        ):
            raise TypeError(
                f"Architecture '{architecture.name}' sets batching= but "
                f"pipeline_model {pipeline_model_cls!r} is not a PipelineModel "
                "subclass."
            )
        pipeline_model_cls.batch_processor_cls = architecture.batching

    def register(
        self,
        architecture: SupportedArchitecture,
        *,
        allow_override: bool = False,
    ) -> None:
        """Adds a new architecture to the lookup tables.

        If multiple architectures share the same name but have different tasks,
        they are registered in a secondary lookup table keyed by (name, task).
        """
        self._bind_batch_processor(architecture)

        task_key = (architecture.name, architecture.task)

        if architecture.name in self.architectures:
            existing_arch = self.architectures[architecture.name]

            # If same task, this is a true conflict
            if existing_arch.task == architecture.task:
                if not allow_override:
                    raise ValueError(
                        f"Refusing to override existing architecture for '{architecture.name}' "
                        f"with task {architecture.task}"
                    )
                logger.warning(
                    f"Overriding existing architecture for '{architecture.name}' with task {architecture.task}"
                )
                self.architectures[architecture.name] = architecture
                self._architectures_by_task[task_key] = architecture
            else:
                # Different tasks - store both, using task-based lookup
                logger.info(
                    f"Registering multiple architectures with name '{architecture.name}': "
                    f"{existing_arch.task} and {architecture.task}"
                )
                # Move existing arch to task-based lookup if not already there
                existing_key = (existing_arch.name, existing_arch.task)
                if existing_key not in self._architectures_by_task:
                    self._architectures_by_task[existing_key] = existing_arch
                # Add new arch to task-based lookup
                self._architectures_by_task[task_key] = architecture
        else:
            # First registration of this name
            self.architectures[architecture.name] = architecture
            self._architectures_by_task[task_key] = architecture

    def register_lazy(
        self,
        name: str,
        module: str,
        symbol: str,
        *,
        package: str | None = None,
    ) -> None:
        """Records *how* to import an architecture without importing it yet.

        The real :class:`SupportedArchitecture` is imported and registered the
        first time ``name`` is looked up; see :meth:`materialize`.

        Args:
            name: Architecture name to register under.
            module: Module the symbol lives in.
            symbol: Attribute on ``module`` holding the declaration.
            package: Anchor for a ``.``-relative ``module``.
        """
        self._lazy_architectures.setdefault(name, []).append(
            (module, symbol, package)
        )

    def _register_builtin_lazy(
        self,
        name: str,
        module: str,
        symbol: str,
        *,
        package: str | None = None,
    ) -> None:
        """Records a lazy arch that MAX ships; see :meth:`is_builtin`."""
        self.register_lazy(name, module, symbol, package=package)
        self._builtin_names.add(name)

    def materialize(self, name: str) -> None:
        """Imports and registers any architectures deferred under ``name``.

        No-op when ``name`` has no pending lazy registrations. The entries are
        removed before importing so a failed or repeated lookup does not retry
        the import.
        """
        entries = self._lazy_architectures.pop(name, None)
        if not entries:
            return
        for module, symbol, package in entries:
            imported = importlib.import_module(module, package)
            declaration = getattr(imported, symbol)
            existing = self.architectures.get(declaration.name)
            if existing is not None and existing.task == declaration.task:
                # An architecture registered eagerly under this name (e.g. via
                # --custom-architectures) takes precedence over the deferred
                # built-in.
                logger.debug(
                    "Skipping lazy registration of built-in architecture "
                    "'%s': an architecture with that name is already "
                    "registered.",
                    declaration.name,
                )
                continue
            self.register(declaration)

    def import_custom_architectures(
        self, custom_architectures: list[str]
    ) -> None:
        """Imports custom model modules and registers their architectures.

        Each spec is either a module path or ``directory:module_name``. The
        module must expose an ``ARCHITECTURES`` list of
        :class:`SupportedArchitecture`. Idempotent per spec: an
        already-imported spec is skipped.
        """
        for module_spec in custom_architectures:
            if module_spec in self._imported_custom_arch_specs:
                continue
            module_parts = module_spec.split(":")
            if len(module_parts) > 2:
                raise ValueError(
                    f"Custom module spec contains too many colons: {module_spec}"
                )
            elif len(module_parts) == 2:
                module_path, module_name = module_parts
            else:
                module_path = os.path.dirname(module_parts[0])
                module_name = os.path.basename(module_parts[0])
            sys.path.append(module_path)
            try:
                module = importlib.import_module(module_name)
            except Exception as e:
                raise ValueError(
                    f"Failed to import custom model from: {module_spec}"
                ) from e

            if not module.ARCHITECTURES or not isinstance(
                module.ARCHITECTURES, list
            ):
                raise ValueError(
                    f"Custom model imported, but did not expose an `ARCHITECTURES` list. Module: {module_spec}"
                )

            for arch in module.ARCHITECTURES:
                self.register(arch, allow_override=True)
                self._custom_names.add(arch.name)
            self._imported_custom_arch_specs.add(module_spec)

    def is_builtin(self, name: str) -> bool:
        """Returns whether ``name`` is a lazily registered built-in arch.

        False for names that a custom module registered, including one that
        overrides a built-in name, and for built-ins registered eagerly.
        """
        return name in self._builtin_names and name not in self._custom_names

    def all_architectures(self) -> list[SupportedArchitecture]:
        """Returns every registered architecture, importing any deferred ones."""
        for name in list(self._lazy_architectures):
            self.materialize(name)
        return list(self.architectures.values())

    def tasks_for(
        self, name: str, *, other_variant: bool = False
    ) -> list[PipelineTask]:
        """Returns the tasks registered under ``name``.

        Args:
            name: The architecture name to look up.
            other_variant: Read ``name``'s other ``_ModuleV3`` variant when
                ``name`` registers no task. The other variant is only a
                fallback: a name that registers a task answers for itself.
        """
        tasks = self._tasks_registered_as(name)
        if tasks or not other_variant:
            return tasks
        return self._tasks_registered_as(_other_variant(name))

    def _tasks_registered_as(self, name: str) -> list[PipelineTask]:
        """Materializes ``name`` and returns the tasks registered under it."""
        if name in self._lazy_architectures:
            self.materialize(name)
        return [
            task
            for arch_name, task in self._architectures_by_task
            if arch_name == name
        ]

    def _community_extra_for_task(
        self, name: str, task: PipelineTask
    ) -> str | None:
        """Returns the extra providing ``task`` for ``name``, when it is absent."""
        if task is not PipelineTask.TEXT_GENERATION:
            return None
        extra = _COMMUNITY_TEXT_ARCHITECTURES.get(name)
        if extra is None:
            return None
        if PipelineTask.TEXT_GENERATION in self._tasks_registered_as(name):
            return None
        return extra

    def check_community_text_task(
        self, name: str, tasks: Sequence[PipelineTask]
    ) -> None:
        """Raises when ``name``'s text model needs an extra to register.

        An unset ``--task`` takes the task a checkpoint's architecture
        registers. When a name in :data:`_COMMUNITY_TEXT_ARCHITECTURES` has
        only another task's declaration in this installation, taking that task
        would serve the other pipeline, so this reports the missing extra
        instead.

        Args:
            name: The architecture name the caller asked for.
            tasks: The tasks registered under ``name``.

        Raises:
            ArchitectureTaskMismatch: If ``name`` is a community text
                architecture, ``tasks`` holds a registration, and none of them
                is text generation.
        """
        if not tasks or PipelineTask.TEXT_GENERATION in tasks:
            return
        extra = _COMMUNITY_TEXT_ARCHITECTURES.get(name)
        if extra is None:
            return
        raise ArchitectureTaskMismatch(
            name,
            PipelineTask.TEXT_GENERATION,
            tasks[0],
            community_extra=extra,
        )

    def find_architecture_task(
        self, name: str | None, *, prefer_module_v3: bool = False
    ) -> PipelineTask | None:
        """Returns the task an architecture name registers, and ``None`` if none.

        Used when a caller did not state a task, such as ``--task`` left unset,
        so architecture lookups constrain by the task the checkpoint actually
        serves instead of guessing text generation. Reads ``name`` first and
        then its other ``_ModuleV3`` variant. With ``prefer_module_v3``, reads
        the ``_ModuleV3`` variant first.

        Args:
            name: The architecture name to look up.
            prefer_module_v3: Read the ``_ModuleV3`` variant of ``name``
                before ``name``.

        Returns:
            The task registered under ``name``, text generation when several
            include it, or ``None`` when nothing is registered.

        Raises:
            ArchitectureTaskMismatch: If ``name``'s text-generation
                implementation needs an extra that is not installed, and only
                another task's declaration is registered.
        """
        if name is None:
            return None
        tasks: list[PipelineTask] = []
        if prefer_module_v3:
            tasks = self._tasks_registered_as(
                name if name.endswith("_ModuleV3") else name + "_ModuleV3"
            )
        if not tasks:
            tasks = self.tasks_for(name, other_variant=True)
        self.check_community_text_task(name, tasks)
        if len(tasks) == 1:
            return tasks[0]
        if PipelineTask.TEXT_GENERATION in tasks:
            return PipelineTask.TEXT_GENERATION
        return None

    def resolve(
        self, name: str, task: PipelineTask | None = None
    ) -> SupportedArchitecture | None:
        """Looks up an architecture by exact name, optionally by task.

        Args:
            name: The architecture name to look up.
            task: The task the caller needs, or ``None`` for any declaration
                registered under ``name``.

        Returns:
            The matching architecture, or ``None`` when nothing is registered
            under ``name``.

        Raises:
            ArchitectureTaskMismatch: If ``name`` is registered, but only for
                another task.
        """
        # Import any architecture deferred under this name before looking it up.
        if name in self._lazy_architectures:
            self.materialize(name)
        registered = self.architectures.get(name)
        if task is not None:
            if (task_key := (name, task)) in self._architectures_by_task:
                return self._architectures_by_task[task_key]
            if registered is not None and registered.task != task:
                raise ArchitectureTaskMismatch(
                    name,
                    task,
                    registered.task,
                    community_extra=self._community_extra_for_task(name, task),
                )
        return registered

    def find(
        self,
        architecture_name: str | None,
        prefer_module_v3: bool = False,
        task: PipelineTask | None = None,
        *,
        tolerate_other_task: bool = False,
    ) -> SupportedArchitecture | None:
        """Finds a registered architecture by name.

        Applies the full selection semantics: ``_ModuleV3`` suffix preference
        via ``prefer_module_v3``, fallback to the other variant, and task
        disambiguation. The variant that supports ``task`` wins; when neither
        does, the mismatch names ``architecture_name``, the architecture the
        caller asked for.

        Args:
            architecture_name: The architecture name to look up.
            prefer_module_v3: Whether to try the ``_ModuleV3`` name first.
            task: The task the caller needs, or ``None`` for any declaration.
            tolerate_other_task: Return ``None`` instead of raising when only
                another task's registration exists, without importing the
                other variant. For a caller that probes whether a model serves
                a task before requesting it.

        Returns:
            The matching SupportedArchitecture or None if no match found.

        Raises:
            ArchitectureTaskMismatch: If the registrations under
                ``architecture_name`` and its other variant serve other tasks,
                unless ``tolerate_other_task`` is set.
        """
        if architecture_name is None:
            return None
        lookup_name = (
            architecture_name + "_ModuleV3"
            if prefer_module_v3
            else architecture_name
        )
        fallback_name = (
            architecture_name + "_ModuleV3"
            if not prefer_module_v3
            else architecture_name
        )

        mismatch: ArchitectureTaskMismatch | None = None
        try:
            arch = self.resolve(lookup_name, task)
        except ArchitectureTaskMismatch as error:
            if tolerate_other_task:
                # The preferred name is registered for another task, so the
                # probe's answer is no. Importing the other variant only to
                # reject it would cost the caller a model import.
                return None
            mismatch = error
        else:
            if arch:
                return arch

        try:
            arch = self.resolve(fallback_name, task)
        except ArchitectureTaskMismatch as error:
            if tolerate_other_task:
                return None
            preferred = mismatch or error
            raise ArchitectureTaskMismatch(
                architecture_name,
                preferred.task,
                preferred.registered_task,
                community_extra=(
                    preferred.community_extra
                    or self._community_extra_for_task(
                        architecture_name, preferred.task
                    )
                ),
            ) from error
        if arch:
            logger.debug(
                "Falling back from '%s' to '%s' (only one variant registered)",
                lookup_name,
                fallback_name,
            )
            return arch

        if mismatch is not None:
            # The preferred variant serves another task and the other variant
            # is unregistered.
            if not tolerate_other_task:
                raise ArchitectureTaskMismatch(
                    architecture_name,
                    mismatch.task,
                    mismatch.registered_task,
                    community_extra=(
                        mismatch.community_extra
                        or self._community_extra_for_task(
                            architecture_name, mismatch.task
                        )
                    ),
                )

        logger.debug(
            "optimized architecture not available for '%s' in MAX REGISTRY",
            architecture_name,
        )
        return None

    def reset(self) -> None:
        """Clears all registered architectures (mainly for tests)."""
        self.architectures.clear()
        self._architectures_by_task.clear()
        self._lazy_architectures.clear()
        self._imported_custom_arch_specs.clear()
        self._builtin_names.clear()
        self._custom_names.clear()


ARCH_LOOKUP = ArchLookup()
"""Global architecture lookup table.

The global :obj:`~max.pipelines.lib.registry.PIPELINE_REGISTRY` is constructed
around this instance, so registry lookups and config-layer lookups share one
table.
"""


def find_architecture(
    name: str | None,
    prefer_module_v3: bool = False,
    task: PipelineTask | None = None,
) -> SupportedArchitecture | None:
    """Finds an architecture in the global :obj:`ARCH_LOOKUP` table.

    Args:
        name: The architecture class name to look up
            (such as ``"LlamaForCausalLM"`` or ``"FluxPipeline"``).
        prefer_module_v3: Whether to use the ModuleV3 architecture variant.
            When ``False`` (default), uses the standard graph API architecture name.
            When ``True``, appends the ``_ModuleV3`` suffix to look up the
            ModuleV3 architecture.
        task: Optional task to disambiguate when multiple architectures
            share the same name.

    Returns:
        The matching SupportedArchitecture or None if no match found.

    Raises:
        ArchitectureTaskMismatch: If the architecture is registered, but only
            for another task.
    """
    return ARCH_LOOKUP.find(name, prefer_module_v3=prefer_module_v3, task=task)


def find_architecture_task(
    name: str | None, *, prefer_module_v3: bool = False
) -> PipelineTask | None:
    """Returns the task an architecture name registers, and ``None`` if none.

    Used when a caller did not state a task, such as ``--task`` left unset, so
    architecture lookups constrain by the task the checkpoint actually serves
    instead of guessing text generation. Reads ``name`` first and then its
    other ``_ModuleV3`` variant. With ``prefer_module_v3``, reads the
    ``_ModuleV3`` variant first.

    Args:
        name: The architecture name to look up.
        prefer_module_v3: Read the ``_ModuleV3`` variant of ``name`` before
            ``name``.

    Returns:
        The task registered under ``name``, text generation when several
        include it, or ``None`` when nothing is registered.

    Raises:
        ArchitectureTaskMismatch: If ``name``'s text-generation implementation
            needs an extra that is not installed, and only another task's
            declaration is registered.
    """
    return ARCH_LOOKUP.find_architecture_task(
        name, prefer_module_v3=prefer_module_v3
    )


def import_custom_architectures(custom_architectures: list[str]) -> None:
    """Imports custom architectures into the global :obj:`ARCH_LOOKUP` table.

    Idempotent per module spec.
    """
    ARCH_LOOKUP.import_custom_architectures(custom_architectures)
