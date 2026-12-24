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
"""Gemma 4 configuration."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import KVCacheParamInterface, MultiKVCacheParams
from max.nn.outputs import TapSpec
from max.nn.quant_config import QuantConfig
from max.nn.rope_scaling import ProportionalScalingParams
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import (
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
)
from max.pipelines.lib.config.model_config import (
    _interleaved_rope_weights,
    _select_quantization_encoding,
)
from max.pipelines.lib.graph_specs import GraphRole
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
    ArchConfigWithVisionCache,
    LogitRowsConfig,
    ModelOutputConfig,
    TapLayers,
)
from max.pipelines.lib.pipeline_parallel import (
    PartitionSpec,
    stage_layers,
)
from max.pipelines.lib.registration_runtime import (
    DeploymentConfig,
    ModuleRuntime,
)
from max.pipelines.lib.weight_transform import (
    CheckpointRole,
    WeightEntry,
    WeightTransform,
)
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from max.pipelines.weights.quant import parse_quant_config
from transformers import PreTrainedConfig
from typing_extensions import Self, override

from .kv_cache_params import hybrid_swa_full_kv_params
from .weight_adapters import GEMMA4_VISION_PREFIXES, GEMMA4_WEIGHT_RULES

_HIDDEN_ACTIVATION_MAP = {
    "gelu_pytorch_tanh": "gelu_tanh",
    "swish": "silu",
}


MAX_IMAGES_PER_REQUEST = "max_images_per_request"
"""The one ``--vision-config-overrides`` key Gemma 4 reads."""


def max_images_per_request(pipeline_config: PipelineConfig) -> int | None:
    """Returns the per-request image cap, ``None`` for no cap.

    Set with ``--vision-config-overrides '{"max_images_per_request": N}'``,
    as vLLM's ``--limit-mm-per-prompt``. ``0`` serves text only: the vision
    tower is not built, and the router rejects any request with an image or
    a video, since both go through that tower.

    Raises:
        ValueError: On any other override key, or a cap that is not a
            non-negative integer.
    """
    overrides = dict(pipeline_config.model.vision_config_overrides)
    unknown = sorted(overrides.keys() - {MAX_IMAGES_PER_REQUEST})
    if unknown:
        raise ValueError(
            f"Gemma 4 vision_config_overrides accepts only "
            f"{MAX_IMAGES_PER_REQUEST!r}, got {unknown}"
        )
    cap = overrides.get(MAX_IMAGES_PER_REQUEST)
    if cap is not None and (
        isinstance(cap, bool) or not isinstance(cap, int) or cap < 0
    ):
        raise ValueError(
            f"{MAX_IMAGES_PER_REQUEST} must be a non-negative integer, "
            f"got {cap!r}"
        )
    return cap


def _resolve_num_global_kv_heads(text_config: PreTrainedConfig) -> int:
    """Returns the number of KV heads used by full-attention layers.

    The Gemma 4 E*B checkpoints ship ``"num_global_key_value_heads": null``;
    the transformers ``configuration_gemma4.py`` docstring defines null/absent
    as "defaults to ``num_key_value_heads``". Note transformers never applies
    that fallback in code -- its modeling only consults the field when
    ``attention_k_eq_v`` is true (false on E*B), so resolving here matches the
    HF runtime behavior.
    """
    num_global_kv_heads = getattr(
        text_config, "num_global_key_value_heads", None
    )
    if num_global_kv_heads is None:
        return text_config.num_key_value_heads
    return num_global_kv_heads


def _resolve_head_dims(huggingface_config: PreTrainedConfig) -> tuple[int, int]:
    """Resolves the (sliding, full-attention) head widths of a Gemma 4 config.

    transformers >= 5.20 makes ``head_dim`` a per-layer attribute: the global
    read raises and ``global_head_dim`` is folded into the per-layer
    overrides. The HF modeling code reads the width off the layer's own
    config, so read it the same way. Older transformers keep the config
    homogeneous and expose both widths as plain attributes.
    """
    layer_types = getattr(huggingface_config, "layer_types", None) or []
    per_layer = getattr(huggingface_config, "per_layer_config", None)
    if per_layer is None or not layer_types:
        return (
            int(huggingface_config.head_dim),
            int(huggingface_config.global_head_dim),
        )

    widths: dict[str, int] = {}
    for idx, layer_type in enumerate(layer_types):
        try:
            width = int(per_layer[idx].head_dim)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ValueError(
                "cannot resolve the head width of the Gemma 4 config "
                f"(layer {idx}, type {layer_type!r})"
            ) from exc
        kind = "full" if "full" in str(layer_type) else "local"
        widths.setdefault(kind, width)

    local = widths.get("local")
    if local is None:
        raise ValueError(
            "cannot resolve the sliding-window head width of the Gemma 4 "
            "config: no sliding-attention layer"
        )
    return local, widths.get("full", local)


def video_token_id(huggingface_config: PreTrainedConfig) -> int:
    """Returns the video placeholder id a Gemma 4 config states.

    Returns 262144 for a config that predates the field.
    """
    return getattr(huggingface_config, "video_token_id", 262_144)


@dataclass(kw_only=True)
class Gemma4TextConfig(
    LogitRowsConfig, ArchConfigWithStoredKVParams, ArchConfigWithKVCache
):
    """Text configuration for Gemma 4 models.

    Defaults are from gemma-4-31b-it.

    The following parameters are ignored:
      - routed_layer_pattern
      - stream_and_decode_in_f32
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {"bfloat16"}

    # Text fields.
    vocab_size: int
    """Vocabulary size of the Gemma4 text model."""

    hidden_size: int
    """Dimension of the hidden representations."""

    intermediate_size: int
    """Dimension of the MLP representations."""

    num_hidden_layers: int
    """Number of hidden layers in the Transformer decoder."""

    num_attention_heads: int
    """Number of attention heads for each attention layer."""

    num_key_value_heads: int
    """Number of key/value heads, for grouped-query attention."""

    head_dim: int
    """The sliding-attention head dimension."""

    hidden_activation: str
    """The non-linear activation function (function or string) in the decoder."""

    max_position_embeddings: int
    """The maximum sequence length that this model might ever be used with."""

    rms_norm_eps: float
    """The epsilon used by the rms normalization layers."""

    attention_bias: bool
    """Whether the attention projections carry a bias."""

    sliding_window: int
    """The sliding window size of the sliding-attention layers."""

    final_logit_softcapping: float | None
    """Scaling factor when applying tanh softcapping on the logits."""

    rope_local_base_freq: float
    """The base period of the RoPE embeddings for local attention."""

    rope_theta: float = -1.0
    """Unused: Gemma 4 selects a rope theta per attention type, through
    ``global_rope_theta`` and ``sliding_window_rope_theta``."""

    rope_scaling: ProportionalScalingParams | None = None
    """Unused: Gemma 4 selects rope scaling per attention type, through
    ``global_rope_scaling``."""

    sliding_window_pattern: int
    """Pattern for the sliding window attention. Unused by Gemma 4, whose
    HuggingFace config lists the attention type per layer."""

    dtype: DType
    """DType of the model weights and input."""

    devices: list[DeviceRef]
    """Devices to run the model with."""

    interleaved_rope_weights: bool
    """True if the rope weights are in interleaved complex format."""

    kv_params: KVCacheParamInterface
    """KV cache parameters."""

    tie_word_embeddings: bool = False
    """Whether to tie weight embeddings."""

    quant_config: QuantConfig | None = None
    """Scaled quantization configuration."""

    # Gemma 4 fields.
    num_global_key_value_heads: int = 4
    """Number of key value heads used in full attention layers."""

    global_head_dim: int = 512
    """Head dimension used in full attention layers."""

    attention_k_eq_v: bool = True
    """If the key and value projections are the same.

    When true, the checkpoint will not contain `v_proj` and `v_norm` weights.
    """

    enable_moe_block: bool = False
    """If the model uses MOE."""

    num_experts: int = 0
    """Total number of MoE experts."""

    top_k_experts: int = 0
    """Number of experts selected per token by the router."""

    moe_intermediate_size: int = 0
    """Hidden dimension of each MoE expert's feed-forward block."""

    global_rope_scaling: ProportionalScalingParams | None = None
    """Scaling configuration for the RoPE embeddings used in global attention."""

    global_rope_theta: float = 1000000.0
    """Rope theta used for the RoPE embeddings used in global attention."""

    sliding_window_rope_theta: float = 10000.0
    """Rope theta used for the RoPE embeddings used in sliding window attention."""

    ffn_fp16_loss_scale: float = 256.0
    """Divisor the dense MLP applies to its up projection when activations are
    float16, keeping the gated product and the down projection within float16
    range. The post-feedforward norm cancels it. Use a power of two so the
    division is exact; 1.0 disables it."""

    taps: tuple[TapSpec, ...] = ()
    """The hidden-state taps the text model returns, one output each."""

    layer_types: list[str]

    max_seq_len: int
    """actual max seq length determined by calculate_max_seq_len"""

    # Removed from HF config
    query_pre_attn_scalar: float | None = None
    attn_logit_softcapping: int | None = None

    def get_max_seq_len(self) -> int:
        """The maximum sequence length the config allows."""
        return self.max_seq_len

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """The checkpoint's ``max_position_embeddings``."""
        return ArchConfigWithStoredKVParams.calculate_max_seq_len(
            huggingface_config, model_config
        )

    @override
    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
        *,
        allow_kv_head_replication: bool = False,
    ) -> MultiKVCacheParams:
        """Constructor for hybrid sliding + full KV tree.

        Gemma 4 HF text configs list attention type per layer and may use a
        wider full-attention head (``global_head_dim``,
        ``num_global_key_value_heads``) than the sliding-window leaf. A
        pipeline stage caches only its own layers.
        """
        layer_types = list(huggingface_config.layer_types)
        layers = stage_layers(pipeline_config, len(layer_types))
        layer_types = layer_types[layers.start : layers.stop]
        local_head_dim, full_head_dim = _resolve_head_dims(huggingface_config)
        return hybrid_swa_full_kv_params(
            layer_types=layer_types,
            sliding_window=huggingface_config.sliding_window,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
            n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=local_head_dim,
            allow_kv_head_replication=allow_kv_head_replication,
            full_n_kv_heads=_resolve_num_global_kv_heads(huggingface_config),
            full_head_dim=full_head_dim,
        )

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes the text config from a pipeline configuration.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            model_config: The model configuration, or none to read it from
                ``pipeline_config.model``.
            max_seq_len: The maximum sequence length the config allows.

        Returns:
            An initialized Gemma4TextConfig instance.
        """
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                f"HuggingFace config is required for '{model_config.model_path}', "
                "but config could not be loaded. "
                "Please ensure the model repository contains a valid config.json file."
            )
        # A multimodal checkpoint nests the text config under ``text_config``.
        if hasattr(huggingface_config, "text_config"):
            huggingface_config = huggingface_config.text_config
        return cls.initialize_from_config(
            pipeline_config,
            huggingface_config,
            max_seq_len=max_seq_len,
        )

    @classmethod
    def initialize_from_config(
        cls,
        pipeline_config: PipelineConfig,
        huggingface_config: PreTrainedConfig,
        *,
        max_seq_len: int,
        allow_kv_head_replication: bool = False,
    ) -> Self:
        """Builds the text config from the pipeline and HuggingFace configs.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            huggingface_config: HuggingFace text model configuration.
            max_seq_len: The maximum sequence length the config allows.
            allow_kv_head_replication: Whether the KV cache may repeat each
                KV head on a group of devices when there are more devices
                than heads.

        Returns:
            An initialized Gemma4TextConfig instance.
        """
        kv_cache_config = pipeline_config.model.kv_cache
        quantization_encoding = _select_quantization_encoding(
            pipeline_config.model, cls.DEFAULT_ENCODING
        )
        dtype = supported_encoding_dtype(quantization_encoding)
        cache_dtype = cache_dtype_for_encoding(
            quantization_encoding,
            pipeline_config.model.kv_cache.kv_cache_format,
        )

        interleaved_rope_weights = _interleaved_rope_weights(
            pipeline_config.model
        )
        local_head_dim, full_head_dim = _resolve_head_dims(huggingface_config)
        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in pipeline_config.model.device_specs
        ]

        # Extract global rope scaling parameters.
        global_rope_params = huggingface_config.rope_parameters[
            "full_attention"
        ]
        global_rope_type = global_rope_params.get("rope_type")
        if global_rope_type != "proportional":
            raise ValueError(
                f"Global rope type {global_rope_type} not supported"
            )
        partial_rotary_factor = global_rope_params.get("partial_rotary_factor")
        global_rope_scaling = ProportionalScalingParams(
            partial_rotary_factor=partial_rotary_factor,
        )
        global_rope_theta = global_rope_params["rope_theta"]

        # Extract sliding window rope scaling parameters.
        sliding_window_rope_params = huggingface_config.rope_parameters[
            "sliding_attention"
        ]
        sliding_window_rope_type = sliding_window_rope_params.get("rope_type")
        if sliding_window_rope_type != "default":
            raise ValueError(
                f"Sliding window rope type {sliding_window_rope_type} not supported"
            )
        sliding_window_rope_theta = sliding_window_rope_params["rope_theta"]

        hidden_activation = _HIDDEN_ACTIVATION_MAP.get(
            huggingface_config.hidden_activation,
            huggingface_config.hidden_activation,
        )

        return cls(
            vocab_size=huggingface_config.vocab_size,
            hidden_size=huggingface_config.hidden_size,
            intermediate_size=huggingface_config.intermediate_size,
            num_hidden_layers=huggingface_config.num_hidden_layers,
            num_attention_heads=huggingface_config.num_attention_heads,
            num_key_value_heads=huggingface_config.num_key_value_heads,
            head_dim=local_head_dim,
            hidden_activation=hidden_activation,
            max_position_embeddings=huggingface_config.max_position_embeddings,
            max_seq_len=max_seq_len,
            rms_norm_eps=huggingface_config.rms_norm_eps,
            attention_bias=huggingface_config.attention_bias,
            sliding_window=huggingface_config.sliding_window,
            final_logit_softcapping=huggingface_config.final_logit_softcapping,
            rope_local_base_freq=sliding_window_rope_theta,
            sliding_window_pattern=-1,  # unused in Gemma4.
            dtype=dtype,
            devices=device_refs,
            interleaved_rope_weights=interleaved_rope_weights,
            kv_params=cls.construct_kv_params(
                huggingface_config=huggingface_config,
                pipeline_config=pipeline_config,
                devices=device_refs,
                kv_cache_config=kv_cache_config,
                cache_dtype=cache_dtype,
                allow_kv_head_replication=allow_kv_head_replication,
            ),
            # Gemma4-specific fields
            num_global_key_value_heads=_resolve_num_global_kv_heads(
                huggingface_config
            ),
            global_head_dim=full_head_dim,
            attention_k_eq_v=huggingface_config.attention_k_eq_v,
            enable_moe_block=huggingface_config.enable_moe_block,
            num_experts=huggingface_config.num_experts or 0,
            top_k_experts=huggingface_config.top_k_experts or 0,
            moe_intermediate_size=getattr(
                huggingface_config, "moe_intermediate_size", 0
            ),
            global_rope_scaling=global_rope_scaling,
            global_rope_theta=global_rope_theta,
            sliding_window_rope_theta=sliding_window_rope_theta,
            layer_types=huggingface_config.layer_types,
        )

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, WeightData],
        outputs: ModelOutputConfig,
        quant_config: QuantConfig | None = None,
    ) -> None:
        """Define parameters that can't be determined just from the pipeline config.

        Args:
            huggingface_config: The HuggingFace text model configuration.
            state_dict: The model's state dictionary containing weights.
            outputs: The outputs the pipeline requires.
            quant_config: Scaled quantization configuration (optional).
        """
        # When tie_word_embeddings=True, the embedding weights are shared with
        # the output weights.
        tie_word_embeddings = (
            getattr(huggingface_config, "tie_word_embeddings", False)
            or "language_model.lm_head.weight" not in state_dict
        )

        self.tie_word_embeddings = tie_word_embeddings
        self.quant_config = quant_config
        self.logit_row_kind = outputs.logit_row_kind
        self.taps = outputs.taps


@dataclass
class Gemma4VisionConfig:
    """Vision-specific configuration for Gemma 4 models."""

    hidden_size: int
    """Dimensionality of the encoder layers."""

    intermediate_size: int
    """Dimension of the MLP representations."""

    num_hidden_layers: int
    """Number of hidden layers in the vision Transformer encoder."""

    num_attention_heads: int
    """Number of attention heads for each attention layer."""

    num_key_value_heads: int
    """Number of key-value heads for grouped-query attention."""

    head_dim: int
    """Dimension of each attention head."""

    hidden_activation: str
    """The non-linear activation function in the encoder."""

    rms_norm_eps: float
    """The epsilon used by the RMS normalization layers."""

    max_position_embeddings: int
    """The maximum sequence length supported by position embeddings."""

    patch_size: int
    """The size (resolution) of each patch."""

    position_embedding_size: int
    """Size of the position embedding table."""

    pooling_kernel_size: int
    """Kernel size for spatial pooling."""

    standardize: bool = False
    """Whether to standardize the image features."""

    attention_bias: bool = False
    """Whether to use bias in attention projection layers."""

    rope_theta: float = 100.0

    @classmethod
    def initialize_from_config(
        cls, hf_vision_config: PreTrainedConfig
    ) -> Gemma4VisionConfig:
        """Initialize Gemma4VisionConfig from a HuggingFace vision config.

        Args:
            hf_vision_config: The HuggingFace vision configuration object.

        Returns:
            An initialized Gemma4VisionConfig instance.
        """
        hidden_activation = _HIDDEN_ACTIVATION_MAP.get(
            hf_vision_config.hidden_activation,
            hf_vision_config.hidden_activation,
        )

        rope_parameters = hf_vision_config.rope_parameters
        if "rope_theta" in rope_parameters:
            rope_theta = rope_parameters["rope_theta"]
        elif "full_attention" in rope_parameters:
            rope_theta = rope_parameters["full_attention"]["rope_theta"]
        else:
            raise ValueError(f"Unknown rope parameters: {rope_parameters}")

        return cls(
            hidden_size=hf_vision_config.hidden_size,
            intermediate_size=hf_vision_config.intermediate_size,
            num_hidden_layers=hf_vision_config.num_hidden_layers,
            num_attention_heads=hf_vision_config.num_attention_heads,
            num_key_value_heads=hf_vision_config.num_key_value_heads,
            head_dim=hf_vision_config.head_dim,
            hidden_activation=hidden_activation,
            rms_norm_eps=hf_vision_config.rms_norm_eps,
            max_position_embeddings=hf_vision_config.max_position_embeddings,
            patch_size=hf_vision_config.patch_size,
            position_embedding_size=hf_vision_config.position_embedding_size,
            pooling_kernel_size=hf_vision_config.pooling_kernel_size,
            standardize=getattr(hf_vision_config, "standardize", False),
            attention_bias=getattr(hf_vision_config, "attention_bias", False),
            rope_theta=rope_theta,
        )


@dataclass(kw_only=True)
class Gemma4ForConditionalGenerationConfig(
    ArchConfigWithKVCache,
    ArchConfigWithVisionCache,
):
    """Base configuration for Gemma 4 multimodal models.

    This is the top-level config that composes text and vision sub-configs.
    Model-specific parameters live in the respective sub-configs.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float16",
        "float4_e2m1fnx2",
    }
    tap_layers: ClassVar[TapLayers] = TapLayers.ANY
    ALLOW_KV_HEAD_REPLICATION: ClassVar[bool] = False
    """Whether the attention repeats each KV head on a group of devices when
    there are more devices than heads."""

    devices: list[DeviceRef]
    """Devices to run the model with."""

    dtype: DType
    """DType of the model weights and input."""

    unquantized_dtype: DType = DType.bfloat16
    """DType of unquantized weights."""

    kv_params: MultiKVCacheParams
    """KV cache parameters."""

    image_token_index: int
    """The image token index to encode the image prompt."""

    text_config: Gemma4TextConfig
    """The config object of the text backbone."""

    vision_config: Gemma4VisionConfig | None
    """The config object of the vision encoder, or ``None`` for checkpoints
    served text-only (the ``gemma4_unified`` line)."""

    tie_word_embeddings: bool = False
    """Whether to tie weight embeddings. When true, the output linear layer
    uses the same weight as the embedding layer."""

    layer_ids: range
    """The decoder layers this config builds, a pipeline stage's."""

    def get_kv_params(self) -> MultiKVCacheParams:
        """Returns the KV cache parameters."""
        return self.kv_params

    def get_max_seq_len(self) -> int:
        """Returns the maximum sequence length from the embedded text config."""
        return self.text_config.get_max_seq_len()

    @classmethod
    def construct_partition_spec(
        cls, huggingface_config: PreTrainedConfig
    ) -> PartitionSpec:
        """Returns where the decoder, nested under ``text_config``, may be cut.

        Every stage holds sliding and full attention layers in the model's
        proportion, which the split checks against ``layer_types``.
        """
        text_config = huggingface_config.text_config
        return PartitionSpec(
            num_layers=int(text_config.num_hidden_layers),
            layer_kinds=tuple(getattr(text_config, "layer_types", None) or ()),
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
        """Constructs KV cache parameters from the top-level HuggingFace config.

        Args:
            huggingface_config: The top-level HuggingFace config (with ``text_config``).
            pipeline_config: The MAX Engine pipeline configuration.
            devices: Target devices for the model.
            kv_cache_config: KV cache configuration settings.
            cache_dtype: Data type for the KV cache.

        Returns:
            Configured KV cache parameters.
        """
        return Gemma4TextConfig.construct_kv_params(
            huggingface_config=huggingface_config.text_config,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
            allow_kv_head_replication=cls.ALLOW_KV_HEAD_REPLICATION,
        )

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """Calculates the maximum sequence length for the Gemma 4 model."""
        return Gemma4TextConfig.calculate_max_seq_len(
            huggingface_config.text_config, model_config
        )

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes from pipeline configuration.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            model_config: Optional model config override.
            max_seq_len: The maximum sequence length the config allows.

        Returns:
            An initialized config instance.
        """
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                "HuggingFace config is required for"
                f" '{model_config.model_path}', but config could not be loaded."
                " Please ensure the model repository contains a valid"
                " config.json file."
            )
        return cls.initialize_from_config(
            pipeline_config, huggingface_config, max_seq_len=max_seq_len
        )

    @classmethod
    def initialize_from_config(
        cls,
        pipeline_config: PipelineConfig,
        huggingface_config: PreTrainedConfig,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes from pipeline and HuggingFace configs.

        Fields that depend on the state_dict should be set via ``finalize()``.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            huggingface_config: Top-level HuggingFace model configuration.
            max_seq_len: The maximum sequence length the config allows.

        Returns:
            A config instance ready for finalization.
        """
        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in pipeline_config.model.device_specs
        ]

        quantization_encoding = _select_quantization_encoding(
            pipeline_config.model, cls.DEFAULT_ENCODING
        )
        dtype = supported_encoding_dtype(quantization_encoding)
        cache_dtype = cache_dtype_for_encoding(
            quantization_encoding,
            pipeline_config.model.kv_cache.kv_cache_format,
        )

        tie_word_embeddings = getattr(
            huggingface_config, "tie_word_embeddings", False
        )

        hf_vision_config = getattr(huggingface_config, "vision_config", None)
        if hf_vision_config is None:
            raise ValueError("vision_config not found in huggingface_config")
        vision_config: Gemma4VisionConfig | None
        if getattr(huggingface_config, "model_type", None) == "gemma4_unified":
            # These checkpoints (e.g. google/gemma-4-12B-it) carry a
            # lightweight vision_embedder with a different schema that is not
            # implemented yet; serve text-only. Keyed on model_type so a
            # genuinely malformed full-vision config fails loudly below
            # instead of silently degrading to text-only.
            vision_config = None
        elif max_images_per_request(pipeline_config) == 0:
            vision_config = None
        else:
            vision_config = Gemma4VisionConfig.initialize_from_config(
                hf_vision_config
            )

        hf_text_config = getattr(huggingface_config, "text_config", None)
        if hf_text_config is None:
            raise ValueError("text_config not found in huggingface_config")
        text_config = Gemma4TextConfig.initialize_from_config(
            pipeline_config=pipeline_config,
            huggingface_config=hf_text_config,
            max_seq_len=max_seq_len,
            allow_kv_head_replication=cls.ALLOW_KV_HEAD_REPLICATION,
        )

        kv_params = cls.construct_kv_params(
            huggingface_config=huggingface_config,
            pipeline_config=pipeline_config,
            devices=device_refs,
            kv_cache_config=pipeline_config.model.kv_cache,
            cache_dtype=cache_dtype,
        )

        return cls(
            tie_word_embeddings=tie_word_embeddings,
            dtype=dtype,
            devices=device_refs,
            kv_params=kv_params,
            vision_config=vision_config,
            text_config=text_config,
            image_token_index=huggingface_config.image_token_id,
            layer_ids=stage_layers(
                pipeline_config, int(hf_text_config.num_hidden_layers)
            ),
        )

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: dict[str, WeightData],
        outputs: ModelOutputConfig,
    ) -> None:
        """Finalize with state_dict-dependent fields.

        Parses quantization config from the weights and finalizes the text
        sub-config.

        Args:
            huggingface_config: HuggingFace model configuration.
            state_dict: Model weights dictionary.
            outputs: The outputs the pipeline requires.
        """
        hf_text_config = getattr(huggingface_config, "text_config", None)
        if hf_text_config is None:
            raise ValueError("text_config not found in huggingface_config")

        quant_config = parse_quant_config(
            huggingface_config,
            state_dict,
            self.dtype,
            # Gemma 4 checkpoints nest the language tower under
            # "model.language_model."; without these prefixes the per-layer
            # quantized/ignored classification looks up "model.layers.*"
            # keys that never exist, so ignore-listed (BF16) attention in
            # modelopt 12B quants was never recognized as ignored.
            state_dict_name_prefix="model.language_model.",
            ignored_modules_prefix="model.language_model.",
        )

        for k, v in state_dict.items():
            if k.endswith("layers.0.input_layernorm.weight"):
                self.unquantized_dtype = v.dtype
                break

        self.text_config.finalize(
            huggingface_config=hf_text_config,
            state_dict=state_dict,
            outputs=outputs,
            quant_config=quant_config,
        )

    @classmethod
    def estimate_vision_cache_entry_bytes(
        cls,
        huggingface_config: PreTrainedConfig,
    ) -> int:
        """Estimates per-entry bytes for the Gemma4 vision encoder cache.

        Worst-case tokens per image is
        ``position_embedding_size / pooling_kernel_size²``, stored at the text
        hidden size in bfloat16.

        Args:
            huggingface_config: HuggingFace model configuration.

        Returns:
            Estimated bytes per vision cache entry.

        Raises:
            ValueError: If the required vision or text config is absent.
        """
        vision_config = getattr(huggingface_config, "vision_config", None)
        if vision_config is None:
            raise ValueError(
                "Gemma4 requires a vision_config in the HuggingFace config"
            )
        text_config = getattr(huggingface_config, "text_config", None)
        if text_config is None:
            raise ValueError(
                "Gemma4 requires a text_config in the HuggingFace config"
            )
        if getattr(huggingface_config, "model_type", None) == "gemma4_unified":
            # These checkpoints are served text-only (different vision
            # schema); no vision cache is needed.
            return 0
        k = vision_config.pooling_kernel_size
        max_tokens = vision_config.position_embedding_size // (k * k)
        spec = cls.get_vision_cache_row_spec(huggingface_config)
        if spec is None:
            return 0
        hidden, dtype = spec
        return max_tokens * hidden * dtype.size_in_bytes

    @classmethod
    def get_vision_cache_row_spec(
        cls,
        huggingface_config: PreTrainedConfig,
    ) -> tuple[int, DType] | None:
        """One embedding row per merged vision token: text hidden, bfloat16.

        ``None`` for the text-only ``gemma4_unified`` checkpoints, which
        have no vision cache.
        """
        if getattr(huggingface_config, "model_type", None) == "gemma4_unified":
            return None
        text_config = getattr(huggingface_config, "text_config", None)
        if text_config is None:
            raise ValueError(
                "Gemma4 requires a text_config in the HuggingFace config"
            )
        return (text_config.hidden_size, DType.bfloat16)


def check_moe_tensor_parallel_split(
    text: Gemma4TextConfig, n_devices: int
) -> None:
    """Raises if the routed experts can't split evenly over ``n_devices``.

    Each device takes a whole number of every expert's NVFP4 scale blocks.
    BF16 experts run as ``moe.expert.ffn``, whose stock GPU kernel reads each
    device's ``moe_dim`` in 8-element vectors.

    Args:
        text: The text model's configuration.
        n_devices: The number of tensor-parallel devices.

    Raises:
        ValueError: If ``moe_intermediate_size`` doesn't split into whole
            blocks per device.
    """
    if not text.enable_moe_block:
        return
    block = 1
    quant_config = text.quant_config
    if quant_config is None:
        block = 8
    elif quant_config.is_nvfp4:
        block_size = quant_config.weight_scale.block_size
        assert block_size is not None
        block = block_size[1]
    if text.moe_intermediate_size % (n_devices * block):
        raise ValueError(
            f"Gemma4 ModuleV3 tensor parallelism over {n_devices} devices"
            f" requires moe_intermediate_size"
            f" ({text.moe_intermediate_size}) to split into multiples of"
            f" {block} per device"
        )


@dataclass(kw_only=True)
class Gemma4Config(Gemma4ForConditionalGenerationConfig, DeploymentConfig):
    """Keeps raw keys for quantization, then assigns weights to their roles."""

    preserve_checkpoint_keys: ClassVar[bool] = True
    ALLOW_KV_HEAD_REPLICATION: ClassVar[bool] = True
    weight_prefixes: ClassVar[Mapping[str, str]] = {
        GraphRole.DECODER: "decoder.",
        GraphRole.VISION: "vision.",
    }
    runtime: ModuleRuntime | None = None

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, Any],
        outputs: ModelOutputConfig,
    ) -> None:
        """Preserves raw checkpoint names while parsing quantization."""
        # Finalizes a copy so the planning config stays unchanged.
        self.text_config = copy.copy(self.text_config)
        super().finalize(huggingface_config, dict(state_dict), outputs)
        self.text_config.taps = outputs.taps
        text = self.text_config
        n_devices = len(self.devices)
        if n_devices > 1 and any(
            heads % n_devices and n_devices % heads
            for heads in (
                text.num_key_value_heads,
                text.num_global_key_value_heads,
            )
        ):
            raise ValueError(
                "Gemma4 ModuleV3 tensor parallelism requires the device count "
                "to divide, or be a multiple of, both local and global KV "
                "head counts"
            )
        check_moe_tensor_parallel_split(text, n_devices)

    def apply_runtime(self, runtime: ModuleRuntime) -> Self:
        """Binds the deployment mesh used to construct the decoder."""
        return replace(self, runtime=runtime)

    @classmethod
    def weight_entries(cls) -> dict[str, tuple[WeightEntry, ...]]:
        """Names each role's weights, which :meth:`prepare_weights` applies."""
        entry = WeightEntry(
            CheckpointRole.TARGET, WeightTransform(GEMMA4_WEIGHT_RULES)
        )
        return {
            GraphRole.DECODER: (entry.with_prefix("language_model."),),
            GraphRole.VISION: (entry,),
        }

    def prepare_weights(
        self, state_dict: Mapping[str, WeightData]
    ) -> dict[str, WeightData]:
        """Names each role's share of the checkpoint as its weight entry does.

        ``VISION`` takes the vision tower's weights and ``DECODER`` the rest,
        each under its prefix in :attr:`weight_prefixes`.
        """
        entries = self.weight_entries()
        prepared: dict[str, WeightData] = {}
        for role, prefix in self.weight_prefixes.items():
            vision = role == GraphRole.VISION
            weights = {
                name: value
                for name, value in state_dict.items()
                if name.startswith(GEMMA4_VISION_PREFIXES) == vision
            }
            for entry in entries[role]:
                named = entry.transform.apply_data(weights)
                prepared.update(
                    {prefix + name: value for name, value in named.items()}
                )
        return prepared
