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
"""Config for Qwen3 models.

The Qwen3 config is the Llama 3 checkpoint's Llama3 fields plus Qwen3's
MoE parameters and its head-dim attention multiplier. It owns the
checkpoint-dependent ``finalize`` the Qwen3 decoder tree needs; ``max[contrib]``
provides the decoder that consumes it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.quantization import QuantizationConfig, QuantizationEncoding
from max.graph.weights import WeightData
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import KVCacheParams
from max.nn.legacy.outputs import (
    ReturnHiddenStates,
    ReturnLogits,
    legacy_modes,
)
from max.nn.legacy.rotary_embedding import (
    Llama3RotaryEmbedding,
    LongRoPERotaryEmbedding,
    RotaryEmbedding,
)
from max.nn.quant_config import QuantConfig
from max.nn.rope_scaling import Llama3RopeScalingParams, LongRoPEScalingParams
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import (
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
    parse_quant_config,
)
from max.pipelines.lib.config.model_config import (
    _interleaved_rope_weights,
    _select_quantization_encoding,
)
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
    ModelOutputConfig,
)
from max.pipelines.lib.pipeline_variants.utils import get_rope_theta
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
    supported_encoding_quantization,
)
from max.pipelines.weights import gptq_quant_config
from transformers import PreTrainedConfig
from typing_extensions import Self, override


def create_qwen3_rope_embedding(
    hidden_size: int,
    num_attention_heads: int,
    rope_theta: float,
    max_seq_len: int,
    interleaved_rope_weights: bool,
    rope_scaling_params: Llama3RopeScalingParams | None,
    longrope_scaling_params: LongRoPEScalingParams | None,
    device: DeviceRef,
) -> RotaryEmbedding:
    """Create appropriate RoPE embedding based on scaling parameters.

    Args:
        hidden_size: Model hidden dimension
        num_attention_heads: Number of attention heads
        rope_theta: RoPE theta parameter (typically 10000.0)
        max_seq_len: Maximum sequence length
        interleaved_rope_weights: Whether to use interleaved RoPE weights
        rope_scaling_params: Llama3 RoPE scaling parameters (if any)
        longrope_scaling_params: LongRoPE scaling parameters (if any)
        device: Device to place tensors on

    Returns:
        Configured RoPE embedding instance
    """
    if longrope_scaling_params is not None:
        return LongRoPERotaryEmbedding(
            dim=hidden_size,
            n_heads=num_attention_heads,
            theta=rope_theta,
            max_seq_len=max_seq_len,
            interleaved=interleaved_rope_weights,
            scaling_params=longrope_scaling_params,
        )
    else:
        return Llama3RotaryEmbedding(
            dim=hidden_size,
            n_heads=num_attention_heads,
            theta=rope_theta,
            max_seq_len=max_seq_len,
            interleaved=interleaved_rope_weights,
            scaling_params=rope_scaling_params,
        )


@dataclass(kw_only=True)
class _Llama3Config(ArchConfigWithStoredKVParams, ArchConfigWithKVCache):
    """The Llama 3 fields and checkpoint handling the Qwen3 config builds on.

    Mirrors ``llama3_common.model_config.Llama3CommonConfig``, the shared
    graph-API Llama 3 config the Qwen3 config previously extended, plus the
    decoder-facing ``finalize``. It is private: only :class:`Qwen3Config`
    consumes it.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "q4_k"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "gptq",
        "q4_k",
        "q4_0",
        "q6_k",
        "float32",
        "bfloat16",
        "float8_e4m3fn",
        "float4_e2m1fnx2",
    }

    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    rope_theta: float
    rope_scaling_params: Llama3RopeScalingParams | None
    max_seq_len: int
    intermediate_size: int
    interleaved_rope_weights: bool
    vocab_size: int
    dtype: DType
    model_quantization_encoding: QuantizationEncoding | None
    quantization_config: QuantizationConfig | None
    kv_params: KVCacheParams
    return_logits: ReturnLogits = ReturnLogits.LAST_TOKEN
    norm_method: Literal["rms_norm", "layer_norm"] = "rms_norm"
    norm_dtype: DType | None = None
    attention_bias: bool = False
    rms_norm_eps: float | None = None
    tie_word_embeddings: bool = False
    stacked_mlp: bool = False
    stacked_qkv: bool = False
    attention_multiplier: float
    embedding_multiplier: float
    residual_multiplier: float
    devices: list[DeviceRef]
    clip_qkv: float | None
    quant_config: QuantConfig | None = None
    longrope_scaling_params: LongRoPEScalingParams | None = None
    logits_scaling: float = 1.0
    return_hidden_states: ReturnHiddenStates = ReturnHiddenStates.NONE
    target_layer_ids: list[int] | None = None
    use_subgraphs: bool = True
    data_parallel_degree: int = 1
    sliding_window: int | None = None
    quantization_encoding: SupportedEncoding | None = None

    @staticmethod
    def calculate_attention_multiplier(
        huggingface_config: PreTrainedConfig,
    ) -> float:
        """The attention multiplier is a scalar that scales the attention scores.

        It is used to control the variance of the attention scores.

        This function is used to get the attention multiplier from the
        huggingface config. If the attention multiplier is not set, it will be
        calculated as the square root of 1.0 divided by the head dimension.
        """
        # Base attention multiplier
        base_multiplier = getattr(
            huggingface_config,
            "attention_multiplier",
            math.sqrt(
                1.0 / float(_Llama3Config.get_head_dim(huggingface_config))
            ),
        )
        # TODO(zheng): Figure out a scalable abstract method for all MAXModelConfigs.

        return base_multiplier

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
    ) -> KVCacheParams:
        """Grouped-attention KV with EAGLE draft-token count when speculative is on.

        ``allow_kv_head_replication`` lets subclasses with fewer KV heads
        than the tensor-parallel width replicate each head across a device
        group.
        """
        return kv_cache_config.to_params(
            dtype=cache_dtype,
            allow_kv_head_replication=allow_kv_head_replication,
            n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=cls.get_head_dim(huggingface_config),
            num_layers=cls.get_num_layers(huggingface_config),
            devices=devices,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            speculative_method=pipeline_config.speculative.speculative_method
            if pipeline_config.speculative
            else None,
            num_draft_tokens=(
                pipeline_config.speculative.num_speculative_tokens or 0
            )
            if pipeline_config.speculative
            else 0,
        )

    @staticmethod
    def get_num_layers(huggingface_config: PreTrainedConfig) -> int:
        """The checkpoint's hidden layer count."""
        return huggingface_config.num_hidden_layers

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                f"HuggingFace config is required for '{model_config.model_path}', "
                "but config could not be loaded. "
                "Please ensure the model repository contains a valid config.json file."
            )
        return cls.initialize_from_config(
            pipeline_config,
            huggingface_config,
            model_config,
            max_seq_len=max_seq_len,
        )

    @classmethod
    def initialize_from_config(
        cls,
        pipeline_config: PipelineConfig,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Builds the config from the pipeline and HF configs."""
        model_config = model_config or pipeline_config.model
        kv_cache_config = model_config.kv_cache
        quantization_encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        dtype = supported_encoding_dtype(quantization_encoding)
        cache_dtype = cache_dtype_for_encoding(
            quantization_encoding, model_config.kv_cache.kv_cache_format
        )
        device_specs = model_config.device_specs
        n_devices = len(device_specs)

        interleaved_rope_weights = _interleaved_rope_weights(model_config)

        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in device_specs[:n_devices]
        ]

        embedding_multiplier = getattr(
            huggingface_config, "embedding_multiplier", 1.0
        )
        residual_multiplier = getattr(
            huggingface_config, "residual_multiplier", 1.0
        )
        rope_scaling_params: Llama3RopeScalingParams | None = None
        longrope_scaling_params: LongRoPEScalingParams | None = None
        rope_scaling = getattr(huggingface_config, "rope_scaling", None)

        if rope_scaling is not None:
            # Only the *flat* HuggingFace rope_scaling shape is supported
            # here, with either "type" or "rope_type" as the discriminator
            # (e.g. {"rope_type": "llama3", "factor": 8.0, ...}). The
            # nested per-layer-type shape used by some modern HF configs —
            # where `rope_parameters` is keyed by layer type such as
            # "full_attention" or "sliding_attention" — is not handled
            # here. Architectures using that shape need a config subclass
            # that pre-flattens the dominant layer-type's parameters
            # before delegating to this method.
            # Since "rope_type" huggingface config is not standardized, we need
            # to check for both "type" and "rope_type" keys.
            # TODO: A better solution would be for those family of models to
            # create their own subclass of MAXModelConfig or Llama3Config, then
            # parts of it like rope_scaling to account for such differences.
            rope_type = rope_scaling.get("type")
            rope_type_alt = rope_scaling.get("rope_type")
            if rope_type is None and rope_type_alt is None:
                raise ValueError(
                    "Neither 'type' nor 'rope_type' found in rope_scaling huggingface config"
                )
            if rope_type == "llama3" or rope_type_alt == "llama3":
                rope_scaling_params = Llama3RopeScalingParams(
                    factor=rope_scaling["factor"],
                    low_freq_factor=rope_scaling["low_freq_factor"],
                    high_freq_factor=rope_scaling["high_freq_factor"],
                    orig_max_position=rope_scaling[
                        "original_max_position_embeddings"
                    ],
                )
            elif rope_type == "longrope" or rope_type_alt == "longrope":
                longrope_scaling_params = LongRoPEScalingParams(
                    short_factor=rope_scaling["short_factor"],
                    long_factor=rope_scaling["long_factor"],
                    original_max_position=huggingface_config.original_max_position_embeddings,
                    max_position_embeddings=huggingface_config.max_position_embeddings,
                )
                rope_scaling_params = None

        # Calculate base attention multiplier
        base_attention_multiplier = (
            _Llama3Config.calculate_attention_multiplier(huggingface_config)
        )

        # Apply LongRoPE attention scaling if needed
        attention_multiplier = base_attention_multiplier
        if longrope_scaling_params is not None:
            # Create temporary RoPE embedding to get proper attention scale
            rope_embedding = create_qwen3_rope_embedding(
                hidden_size=huggingface_config.hidden_size,
                num_attention_heads=huggingface_config.num_attention_heads,
                rope_theta=get_rope_theta(huggingface_config),
                max_seq_len=max_seq_len,
                interleaved_rope_weights=interleaved_rope_weights,
                rope_scaling_params=rope_scaling_params,
                longrope_scaling_params=longrope_scaling_params,
                device=DeviceRef.CPU(),  # temporary device, not used for scale computation
            )
            attention_multiplier = rope_embedding.compute_scale()

        return cls(
            hidden_size=huggingface_config.hidden_size,
            num_attention_heads=huggingface_config.num_attention_heads,
            num_key_value_heads=huggingface_config.num_key_value_heads,
            num_hidden_layers=huggingface_config.num_hidden_layers,
            rope_theta=get_rope_theta(huggingface_config),
            rope_scaling_params=rope_scaling_params,
            longrope_scaling_params=longrope_scaling_params,
            max_seq_len=max_seq_len,
            intermediate_size=huggingface_config.intermediate_size,
            interleaved_rope_weights=interleaved_rope_weights,
            vocab_size=huggingface_config.vocab_size,
            dtype=dtype,
            model_quantization_encoding=supported_encoding_quantization(
                quantization_encoding
            ),
            quantization_config=gptq_quant_config(
                quantization_encoding,
                pipeline_config.model.huggingface_config,
            ),
            kv_params=cls.construct_kv_params(
                huggingface_config=huggingface_config,
                pipeline_config=pipeline_config,
                devices=device_refs,
                kv_cache_config=kv_cache_config,
                cache_dtype=cache_dtype,
            ),
            attention_multiplier=attention_multiplier,
            embedding_multiplier=embedding_multiplier,
            residual_multiplier=residual_multiplier,
            devices=device_refs,
            clip_qkv=getattr(huggingface_config, "clip_qkv", None),
            use_subgraphs=pipeline_config.model.use_subgraphs,
            logits_scaling=getattr(huggingface_config, "logits_scaling", 1.0),
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
            quantization_encoding=quantization_encoding,
        )

    def _parse_quant_config(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, WeightData],
    ) -> QuantConfig | None:
        """Parses the checkpoint's quantization config during ``finalize``.

        An extension point for architectures whose quantization metadata
        ``parse_quant_config`` cannot read: it is a single uniform format keyed
        off one ``quant_algo``, resolved against the config object handed to
        ``finalize``. Qwen3.5 overrides this because its checkpoint mixes NVFP4
        and FP8 and keeps ``quantization_config`` beside ``text_config``.
        """
        return parse_quant_config(huggingface_config, state_dict, self.dtype)

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: dict[str, WeightData],
        return_logits: ReturnLogits,
        return_hidden_states: ReturnHiddenStates = ReturnHiddenStates.NONE,
        norm_method: Literal["rms_norm", "layer_norm"] = "rms_norm",
        attention_bias: bool = False,
    ) -> None:
        """Define parameters that can't be determined just from the pipeline config."""

        # Normalize the LLM state dict so downstream introspection sees canonical
        # Llama-style keys (no "language_model." or "model." prefix). This keeps
        # float8 parsing and feature detection resilient to pack variations.
        def _strip_prefix(s: str, prefix: str) -> str:
            return s.removeprefix(prefix)

        has_lm_prefix = any(k.startswith("language_model.") for k in state_dict)
        has_model_prefix = any(k.startswith("model.") for k in state_dict)

        if has_lm_prefix:
            normalized_state_dict: dict[str, WeightData] = {
                _strip_prefix(k, "language_model."): v
                for k, v in state_dict.items()
                if k.startswith("language_model.")
            }
        elif has_model_prefix:
            normalized_state_dict = {
                _strip_prefix(k, "model."): v
                for k, v in state_dict.items()
                if k.startswith("model.")
            }
        else:
            normalized_state_dict = dict(state_dict)

        quant_config = self._parse_quant_config(
            huggingface_config, normalized_state_dict
        )

        # Determine norm_dtype.
        # Note: due to automatic weight dtype casting, norm dtype is not always
        # correct. To avoid any issue, only set norm_dtype for float8 models
        # for now.
        norm_dtype = None
        if "layers.0.input_layernorm.weight" in normalized_state_dict:
            norm_dtype = normalized_state_dict[
                "layers.0.input_layernorm.weight"
            ].dtype

        # When tie_word_embeddings=True, the embedding weights are shared with
        # the output weights.
        if "tie_word_embeddings" in huggingface_config:
            tie_word_embeddings = huggingface_config.tie_word_embeddings
        else:
            tie_word_embeddings = (
                getattr(huggingface_config, "tie_word_embeddings", False)
                or "lm_head.weight" not in normalized_state_dict
            )

        rms_norm_eps = None
        if norm_method == "rms_norm":
            rms_norm_eps = huggingface_config.rms_norm_eps

        self.norm_method = norm_method
        self.norm_dtype = norm_dtype
        self.rms_norm_eps = rms_norm_eps
        self.tie_word_embeddings = tie_word_embeddings
        self.quant_config = quant_config
        self.stacked_mlp = (
            "layers.0.mlp.gate_up_proj.weight" in normalized_state_dict
        )
        self.stacked_qkv = (
            "layers.0.self_attn.qkv_proj.weight" in normalized_state_dict
        )

        self.attention_bias = attention_bias
        self.return_logits = return_logits
        self.return_hidden_states = return_hidden_states


@dataclass(kw_only=True)
class Qwen3Config(_Llama3Config):
    """Qwen3 configuration."""

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float32",
        "float8_e4m3fn",
    }

    # MoE parameters - these are optional and only used for Qwen3-MOE models
    num_experts: int = 0
    """Number of experts in the MoE layer. 0 means dense model (no MoE)."""

    num_experts_per_tok: int = 1
    """Number of experts per token in the MoE layer."""

    moe_intermediate_size: int = 0
    """Intermediate size in the MoE layer. If 0, uses intermediate_size."""

    mlp_only_layers: list[int] = field(default_factory=list)
    """List of layer indices that use MLP instead of MoE."""

    norm_topk_prob: bool = False
    """Whether to use top-k probability normalization in the MoE layer."""

    decoder_sparse_step: int = 1
    """Sparse step for the decoder. Controls which layers use MoE."""

    ep_config: EPConfig | None = None
    """Expert parallelism configuration. None means no EP."""

    huggingface_model_type: str = "llama3"
    """The checkpoint config's ``model_type``, which names the
    tensor-parallel graph."""

    @override
    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, WeightData],
        return_logits: ReturnLogits | ModelOutputConfig,
        return_hidden_states: ReturnHiddenStates = ReturnHiddenStates.NONE,
        norm_method: Literal["rms_norm", "layer_norm"] = "rms_norm",
        attention_bias: bool = False,
    ) -> None:
        """Completes the config in place with checkpoint-dependent fields."""
        if isinstance(return_logits, ModelOutputConfig):
            return_logits, return_hidden_states = legacy_modes(
                return_logits.logit_row_kind, return_logits.taps
            )
        self.huggingface_model_type = getattr(
            huggingface_config, "model_type", "llama3"
        )
        super().finalize(
            huggingface_config=huggingface_config,
            state_dict=dict(state_dict),
            return_logits=return_logits,
            return_hidden_states=return_hidden_states,
            norm_method=norm_method,
            attention_bias=attention_bias,
        )

    @staticmethod
    def calculate_attention_multiplier(
        huggingface_config: PreTrainedConfig,
    ) -> float:
        """The attention multiplier for Qwen3 models.

        Uses the explicit head_dim from the config instead of calculating it.

        Args:
            huggingface_config: The HuggingFace configuration object.

        Returns:
            The attention multiplier value.
        """
        return getattr(
            huggingface_config,
            "attention_multiplier",
            math.sqrt(1.0 / float(huggingface_config.head_dim)),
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
        """Initializes a Qwen3Config instance from pipeline configuration.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            model_config: The MAX model configuration, or none to read it
                from ``pipeline_config.model``.
            max_seq_len: The maximum sequence length the config allows.

        Returns:
            An initialized Qwen3Config instance.
        """
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                f"HuggingFace config is required for '{model_config.model_path}', "
                "but config could not be loaded. "
                "Please ensure the model repository contains a valid config.json file."
            )
        return cls.initialize_from_config(
            pipeline_config, huggingface_config, max_seq_len=max_seq_len
        )

    @override
    @classmethod
    def initialize_from_config(
        cls,
        pipeline_config: PipelineConfig,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes a Qwen3Config instance from pipeline and HuggingFace configs.

        This method creates a config instance with all fields that can be determined
        from the pipeline configuration, without needing the state_dict.

        Args:
            pipeline_config: The MAX Engine pipeline configuration.
            huggingface_config: The HuggingFace model configuration.
            model_config: The MAX model configuration, or none to read it
                from ``pipeline_config.model``.
            max_seq_len: The maximum sequence length the config allows.
            model_config: The MAX Engine model configuration.

        Returns:
            An initialized Qwen3Config instance.
        """
        # Get base config from Llama3Config
        base_config = _Llama3Config.initialize_from_config(
            pipeline_config,
            huggingface_config,
            model_config,
            max_seq_len=max_seq_len,
        )

        kv_cache_config = pipeline_config.model.kv_cache
        cache_dtype = cache_dtype_for_encoding(
            base_config.quantization_encoding,
            pipeline_config.model.kv_cache.kv_cache_format,
        )
        n_devices = len(pipeline_config.model.device_specs)

        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in pipeline_config.model.device_specs[:n_devices]
        ]

        # Override the KV parameters and attention multiplier with Qwen3-specific calculations
        qwen3_kv_params = Qwen3Config.construct_kv_params(
            huggingface_config=huggingface_config,
            pipeline_config=pipeline_config,
            devices=device_refs,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
        )

        qwen3_attention_multiplier = Qwen3Config.calculate_attention_multiplier(
            huggingface_config=huggingface_config,
        )

        # Handle both MoE (e.g., Qwen3-30B-A3B) and dense (e.g., Qwen3-8B) variants.
        # For dense models, num_experts=0 ensures the decoder always uses MLP layers
        num_experts = getattr(huggingface_config, "num_experts", 0)
        num_experts_per_tok = getattr(
            huggingface_config, "num_experts_per_tok", 1
        )
        moe_intermediate_size = getattr(
            huggingface_config,
            "moe_intermediate_size",
            base_config.intermediate_size,
        )
        mlp_only_layers = getattr(huggingface_config, "mlp_only_layers", [])
        norm_topk_prob = getattr(huggingface_config, "norm_topk_prob", False)
        decoder_sparse_step = getattr(
            huggingface_config, "decoder_sparse_step", 1
        )

        # Return a new Qwen3Config with the corrected parameters
        return cls(
            hidden_size=base_config.hidden_size,
            num_attention_heads=base_config.num_attention_heads,
            num_key_value_heads=base_config.num_key_value_heads,
            num_hidden_layers=base_config.num_hidden_layers,
            rope_theta=base_config.rope_theta,
            rope_scaling_params=base_config.rope_scaling_params,
            rms_norm_eps=base_config.rms_norm_eps,
            intermediate_size=base_config.intermediate_size,
            interleaved_rope_weights=base_config.interleaved_rope_weights,
            vocab_size=base_config.vocab_size,
            dtype=base_config.dtype,
            model_quantization_encoding=base_config.model_quantization_encoding,
            quantization_config=base_config.quantization_config,
            max_seq_len=base_config.max_seq_len,
            kv_params=qwen3_kv_params,
            attention_multiplier=qwen3_attention_multiplier,
            embedding_multiplier=base_config.embedding_multiplier,
            residual_multiplier=base_config.residual_multiplier,
            devices=base_config.devices,
            clip_qkv=base_config.clip_qkv,
            use_subgraphs=base_config.use_subgraphs,
            data_parallel_degree=base_config.data_parallel_degree,
            quantization_encoding=base_config.quantization_encoding,
            # MoE parameters
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            mlp_only_layers=mlp_only_layers,
            norm_topk_prob=norm_topk_prob,
            decoder_sparse_step=decoder_sparse_step,
        )
