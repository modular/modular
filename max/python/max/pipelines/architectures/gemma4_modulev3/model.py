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
"""Gemma4 ModuleV3 pipeline model (text + vision)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from max import functional as F
from max import tree
from max.driver import Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType
from max.graph.weights import Weights, WeightsAdapter
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import ImageMetadata
from max.pipelines.lib import (
    CheckpointRole,
    GraphRole,
    GraphSpec,
    KVCacheConfig,
    ModelInputs,
    ModelOutputs,
    ModuleV3MultiGraphPipelineModelWithKVCache,
    PipelineConfig,
    SupportedArchitecture,
    WeightEntry,
    apply_weight_entries,
)
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.interfaces.pipeline_model import (
    ModelLoadContext,
    next_token_logits_for,
)
from max.pipelines.lib.log_probabilities import LogProbabilitiesMixin
from max.pipelines.lib.memory_plan import MemoryPlan
from max.pipelines.lib.module_registration import finalize_config
from max.pipelines.lib.output_tail import (
    rows_arguments,
    without_last_rows_input,
)
from max.pipelines.lib.vision_encoder_cache import VisionEncodeResult
from max.tensor import default_device, default_dtype
from max.tensor.compilation import CompiledCallable
from max.tensor.sharding import DeviceMesh
from transformers import PreTrainedConfig

from .batch_processor import Gemma4ModuleV3BatchProcessor
from .batch_vision_inputs import VisionRawInputs
from .context import Gemma4Context
from .gemma4 import Gemma4, Gemma4TextModel
from .inputs import Gemma4Inputs
from .model_config import Gemma4ForConditionalGenerationConfig
from .vision_model.vision_model import Gemma4VisionModel
from .weight_adapters import gemma4_weight_entry


def _language_dtype(config: Gemma4ForConditionalGenerationConfig) -> DType:
    """Returns the dtype the language tower's leaves build in.

    Under NVFP4 the checkpoint's model dtype is packed uint8, which only the
    quantized linears consume; every unquantized leaf (norms, embeddings,
    layer_scalar, BF16 attention) builds in the checkpoint's unquantized
    dtype instead, matching the graph arch's ``unquantized_dtype`` handling.
    """
    if config.text_config.quant_config is not None:
        return config.unquantized_dtype
    return config.dtype


class Gemma4Model(
    LogProbabilitiesMixin,
    ModuleV3MultiGraphPipelineModelWithKVCache[Gemma4Context],
):
    """A Gemma4 pipeline model (ModuleV3): eager language + vision towers.

    Vision is driven by the pipeline's ``VisionEncoderCache`` through the
    :class:`SupportsVisionEncoding` protocol. Text-only checkpoints
    (``model_type`` ``gemma4_unified``, so ``vision_config is None``) compile
    the language tower only and take the empty-embeddings path.
    """

    model_config_cls: ClassVar[type[Any]] = Gemma4ForConditionalGenerationConfig
    batch_processor_cls: ClassVar[type[Gemma4ModuleV3BatchProcessor]] = (
        Gemma4ModuleV3BatchProcessor
    )

    language_model: Callable[..., Any]
    """The compiled eager language tower."""

    vision_model: Callable[..., Any] | None
    """The compiled eager vision tower, or ``None`` for text-only
    checkpoints."""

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
        self.vision_model, self.language_model = self._load_towers(session)
        self._batching.bind_model_state(config=self.config)
        if self.vision_model is not None:
            assert isinstance(self.vision_model, CompiledCallable)
            self._batching.bind_vision_encoder(
                vision_model=self.vision_model.engine_model, session=session
            )

    @classmethod
    def get_num_layers(cls, huggingface_config: PreTrainedConfig) -> int:
        """The language model's hidden layer count."""
        return huggingface_config.text_config.num_hidden_layers

    def _hf_config_for_weights(self) -> PreTrainedConfig | None:
        return self.huggingface_config.text_config

    @classmethod
    def names_decoder_weights(
        cls, config: PipelineConfig, arch: SupportedArchitecture
    ) -> bool:
        """Returns ``True``: the checkpoint always loads through rules."""
        del config, arch
        return True

    def _load_state_dict(self) -> dict[str, Any]:
        weights_dict = dict(self.weights.items())
        entry = gemma4_weight_entry(self.adapter)
        # The full model nests the language model under ``language_model.``.
        self.weight_naming = {
            GraphRole.DECODER: (entry.with_prefix("language_model."),),
            GraphRole.VISION: (entry,),
        }
        checkpoints = {CheckpointRole.TARGET: weights_dict}
        self._language_weights_dict = apply_weight_entries(
            self.weight_naming[GraphRole.DECODER], checkpoints
        )
        self._vision_weights_dict = apply_weight_entries(
            self.weight_naming[GraphRole.VISION], checkpoints
        )
        return {k: v.data() for k, v in weights_dict.items()}

    @classmethod
    def build_module(
        cls, context: ModelLoadContext
    ) -> tuple[Gemma4TextModel, Gemma4ForConditionalGenerationConfig]:
        """Builds the language model, without its vision tower.

        The module holds no weights: it compiles with the weights
        :meth:`weight_entries` names. A caller that sized the cache passes its
        KV params.
        """
        config = cls._finalized_config(
            context.pipeline_config,
            context.huggingface_config,
            {name: value.data() for name, value in context.weights.items()},
            max_seq_len=context.max_seq_len,
            outputs=ModelOutputConfig(
                logit_row_kind=context.logit_row_kind, taps=context.taps
            ),
        )
        if context.kv_params is not None:
            assert isinstance(context.kv_params, MultiKVCacheParams)
            config.kv_params = context.kv_params
        devices = [ref.to_device() for ref in config.devices]
        mesh = DeviceMesh(tuple(devices), (len(devices),), ("tp",))
        with (
            F.lazy(),
            default_dtype(_language_dtype(config)),
            default_device(mesh),
        ):
            module = Gemma4TextModel(config, mesh)
        return module, config

    @classmethod
    def weight_entries(
        cls,
        context: ModelLoadContext,
        config: Gemma4ForConditionalGenerationConfig,
    ) -> list[WeightEntry]:
        """Returns the entry that names the built language model's weights.

        Its rules name the whole checkpoint, and the module binds the
        language weights.
        """
        del config
        return [gemma4_weight_entry(context.adapter)]

    @classmethod
    def build_vision_graph(
        cls, context: ModelLoadContext
    ) -> tuple[Graph, dict[str, Any]]:
        """Builds the vision tower's graph.

        Raises:
            ValueError: If the checkpoint has no vision tower.
        """
        weights = dict(context.weights.items())
        config = cls._finalized_config(
            context.pipeline_config,
            context.huggingface_config,
            {name: value.data() for name, value in weights.items()},
            max_seq_len=context.max_seq_len,
            outputs=ModelOutputConfig(
                logit_row_kind=context.logit_row_kind, taps=context.taps
            ),
        )
        vision_weights = gemma4_weight_entry(context.adapter).transform(weights)
        spec = cls._vision_tower_spec(
            config, vision_weights, config.devices[0].to_device()
        )
        if spec is None:
            raise ValueError("This Gemma 4 checkpoint has no vision tower.")
        return spec.trace(), dict(spec.weights_registry())

    @classmethod
    def _finalized_config(
        cls,
        pipeline_config: PipelineConfig,
        huggingface_config: PreTrainedConfig,
        state_dict: dict[str, Any],
        *,
        max_seq_len: int,
        outputs: ModelOutputConfig,
    ) -> Gemma4ForConditionalGenerationConfig:
        model_config = finalize_config(
            Gemma4ForConditionalGenerationConfig.initialize_from_config(
                pipeline_config, huggingface_config, max_seq_len=max_seq_len
            ),
            huggingface_config,
            state_dict,
            outputs,
        )
        assert isinstance(model_config, Gemma4ForConditionalGenerationConfig)
        n_devices = len(model_config.devices)
        text_config = model_config.text_config
        if n_devices > 1 and any(
            heads % n_devices and n_devices % heads
            for heads in (
                text_config.num_key_value_heads,
                text_config.num_global_key_value_heads,
            )
        ):
            raise ValueError(
                "Gemma4 ModuleV3 tensor parallelism requires the device"
                f" count ({n_devices}) to divide, or be a multiple of, both"
                " num_key_value_heads"
                f" ({text_config.num_key_value_heads}) and"
                " num_global_key_value_heads"
                f" ({text_config.num_global_key_value_heads})."
            )
        return model_config

    def _create_model_config(
        self, state_dict: dict[str, Any]
    ) -> Gemma4ForConditionalGenerationConfig:
        model_config = self._finalized_config(
            self.pipeline_config,
            self.huggingface_config,
            state_dict,
            max_seq_len=self.max_seq_len,
            outputs=ModelOutputConfig(
                logit_row_kind=self.logit_row_kind, taps=self.taps
            ),
        )
        self.config = model_config
        return model_config

    def _vision_spec(
        self,
        model_config: Gemma4ForConditionalGenerationConfig,
        state_dict: dict[str, Any],
    ) -> GraphSpec | None:
        """Builds the vision tower, or returns ``None`` when text-only."""
        return self._vision_tower_spec(
            model_config, state_dict, self.devices[0]
        )

    @classmethod
    def _vision_tower_spec(
        cls,
        model_config: Gemma4ForConditionalGenerationConfig,
        state_dict: dict[str, Any],
        device: Device,
    ) -> GraphSpec | None:
        """Builds the vision tower on ``device``, or ``None`` when text-only.

        The multi-graph base does not open the ``F.lazy()`` /
        ``default_dtype`` build context that the single-graph base does, so
        each spec hook owns it.
        """
        if model_config.vision_config is None:
            return None

        # The vision tower is never quantized (modelopt ignore-lists it);
        # always build it in the unquantized (BF16) dtype so its leaves
        # match the checkpoint storage even under NVFP4.
        device_ref = DeviceRef.from_device(device)
        with F.lazy(), default_dtype(model_config.unquantized_dtype):
            vision_nn = Gemma4VisionModel(model_config)
            vision_nn.to(device)

        patch_dim = 3 * model_config.vision_config.patch_size**2
        input_types = (
            TensorType(
                model_config.unquantized_dtype,
                shape=["total_patches", patch_dim],
                device=device_ref,
            ),
            TensorType(
                DType.int32, shape=["total_patches", 2], device=device_ref
            ),
            TensorType(
                DType.uint32, shape=["num_images_plus_1"], device=device_ref
            ),
            TensorType(
                DType.int32,
                shape=["num_pooled_tokens", "max_pool_patches"],
                device=device_ref,
            ),
            TensorType(DType.uint32, shape=[], device=DeviceRef.CPU()),
        )
        return GraphSpec(
            vision_nn,
            type(vision_nn).__qualname__,
            input_types,
            weights=state_dict,
        )

    def _language_spec(
        self,
        model_config: Gemma4ForConditionalGenerationConfig,
        state_dict: dict[str, Any],
    ) -> GraphSpec:
        n_devices = len(self.devices)
        mesh = DeviceMesh(tuple(self.devices), (n_devices,), ("tp",))
        with (
            F.lazy(),
            default_dtype(_language_dtype(model_config)),
            default_device(mesh),
        ):
            language_nn = Gemma4(model_config, self.kv_params, mesh)

        assert isinstance(self._batch_processor, Gemma4ModuleV3BatchProcessor)
        input_types = self._batch_processor.get_language_symbolic_inputs(
            kv_params=self.kv_params,
            device_ref=DeviceRef.from_device(self.devices[0]),
            hidden_size=model_config.text_config.hidden_size,
            # Must match the vision tower's output dtype, which is also what
            # empty_vision_embeddings() allocates.
            embedding_dtype=model_config.unquantized_dtype,
        )
        module, input_types = without_last_rows_input(
            language_nn, input_types, self.logit_row_kind
        )
        return GraphSpec(
            module,
            type(language_nn).__qualname__,
            input_types,
            weights=state_dict,
        )

    # --- SupportsVisionEncoding ---

    @property
    def _batching(self) -> Gemma4ModuleV3BatchProcessor:
        assert isinstance(self._batch_processor, Gemma4ModuleV3BatchProcessor)
        return self._batch_processor

    def pack_vision_inputs(
        self,
        selection: Sequence[tuple[Gemma4Context, Sequence[ImageMetadata]]],
        devices: list[Device],
    ) -> VisionRawInputs | None:
        """Packs the selected images, as the batch processor does."""
        return self._batching.pack_vision_inputs(selection, devices)

    def vision_execute(
        self,
        selection: Sequence[tuple[Gemma4Context, Sequence[ImageMetadata]]],
        devices: list[Device],
        packed: VisionRawInputs | None,
    ) -> VisionEncodeResult:
        """Encodes the selected images, as the batch processor does."""
        return self._batching.vision_execute(selection, devices, packed)

    def empty_vision_embeddings(self, devices: list[Device]) -> list[Buffer]:
        """Returns the batch processor's embeddings for a batch with no new images."""
        return self._batching.empty_vision_embeddings(devices)

    # --- execute ---

    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        """Executes the Gemma4 language tower with the prepared inputs."""
        assert isinstance(model_inputs, Gemma4Inputs)
        kv_cache_inputs = model_inputs.kv_cache_inputs
        assert kv_cache_inputs is not None
        assert len(model_inputs.vision_embeddings) == len(self.devices)
        assert len(model_inputs.vision_scatter_indices) == len(self.devices)

        model_outputs = self.language_model(
            model_inputs.tokens,
            *rows_arguments(model_inputs.logit_rows),
            model_inputs.input_row_offsets,
            model_inputs.vision_embeddings[0],
            model_inputs.vision_scatter_indices[0],
            *tree.leaves(kv_cache_inputs),
        )
        # The tail returns one logits tensor; the host row builder owns
        # the rows, so no offsets buffer rides beside it.
        logits = model_outputs.logits.driver_tensor
        return ModelOutputs(
            logits=logits,
            next_token_logits=next_token_logits_for(
                logits, None, self.logit_row_kind
            ),
            hidden_states=tuple(
                buffer
                for tap in model_outputs.hidden_states
                for buffer in tap.buffers
            ),
        )
