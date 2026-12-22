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
"""Config for Gemma4 Assistant (Multi-Token Prediction draft) models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.nn.legacy.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.gemma4.layers.rotary_embedding import (
    ProportionalScalingParams,
)
from max.pipelines.architectures.gemma_common.model_config import (
    _HIDDEN_ACTIVATION_MAP,
)
from max.pipelines.lib import (
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
)
from max.pipelines.modeling.config_enums import SupportedEncoding
from transformers import AutoConfig, PreTrainedConfig
from typing_extensions import Self

# Use the native config if available once transformers ships support,
# otherwise fall back to our shim for older versions.
try:
    from transformers import Gemma4AssistantConfig as Gemma4AssistantHFConfig
except ImportError:

    class Gemma4AssistantHFConfig(PreTrainedConfig):  # type: ignore[no-redef]
        """Fallback config for when ``transformers`` ships none."""

        model_type = "gemma4_assistant"

    try:
        AutoConfig.register("gemma4_assistant", Gemma4AssistantHFConfig)
    except ValueError:
        pass


@dataclass
class Gemma4AssistantConfig:
    """Configuration for the Gemma4 Assistant draft model.

    The assistant model is a lightweight decoder that performs cross-attention
    against the target (backbone) model's KV cache. It has no K/V projection
    weights of its own.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float16",
    }

    backbone_hidden_size: int = 5376
    """Hidden dimension of the target (backbone) model."""

    hidden_size: int = 1024
    """Hidden dimension of the assistant model."""

    num_hidden_layers: int = 4
    """Number of decoder layers in the assistant model."""

    num_attention_heads: int = 32
    """Number of query attention heads."""

    num_key_value_heads: int = 16
    """Number of key/value heads for sliding window attention in the target."""

    num_global_key_value_heads: int = 4
    """Number of key/value heads for global attention in the target."""

    head_dim: int = 256
    """Per-head dimension for sliding window attention."""

    global_head_dim: int = 512
    """Per-head dimension for global attention."""

    intermediate_size: int = 8192
    """Feed-forward intermediate dimension."""

    vocab_size: int = 262144
    """Vocabulary size."""

    rms_norm_eps: float = 1e-6
    """Epsilon for RMS normalization."""

    hidden_activation: str = "gelu_pytorch_tanh"
    """Activation function for the MLP."""

    layer_types: list[str] = field(
        default_factory=lambda: [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
    )
    """Per-layer attention type specification."""

    sliding_window: int = 1024
    """Sliding window size for local attention layers."""

    sliding_window_rope_theta: float = 10000.0
    """RoPE theta for sliding window attention."""

    global_rope_theta: float = 1000000.0
    """RoPE theta for global attention."""

    global_rope_scaling: ProportionalScalingParams | None = None
    """Proportional scaling config for global RoPE."""

    attention_k_eq_v: bool = True
    """Whether K and V projections are shared in the target model."""

    num_kv_shared_layers: int = 4
    """Number of KV-shared layers."""

    max_position_embeddings: int = 262144
    """Maximum sequence length supported by position embeddings."""

    devices: list[DeviceRef] = field(default_factory=lambda: [DeviceRef.GPU()])
    """Devices to place weights and run computation on."""

    dtype: DType = DType.bfloat16
    """Data type for model weights and activations."""

    return_logits: ReturnLogits = ReturnLogits.LAST_TOKEN
    """Which logits to return from the model."""

    return_hidden_states: ReturnHiddenStates = ReturnHiddenStates.NONE
    """Which hidden states to return from the model."""

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Builds the config from the pipeline configuration."""
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                "HuggingFace config is required for Gemma4AssistantConfig"
            )
        text_config = getattr(
            huggingface_config, "text_config", huggingface_config
        )
        if isinstance(text_config, dict):
            max_pos = text_config["max_position_embeddings"]
        else:
            max_pos = text_config.max_position_embeddings
        return cls(max_position_embeddings=max_pos)

    @classmethod
    def from_huggingface_config(
        cls,
        huggingface_config: PreTrainedConfig,
        *,
        backbone_hidden_size: int,
        devices: list[DeviceRef],
        dtype: DType,
    ) -> Self:
        """Builds the assistant's config from its checkpoint's.

        Args:
            huggingface_config: The assistant checkpoint's config.
            backbone_hidden_size: The target's hidden size.
            devices: The target's devices, which the assistant runs on.
            dtype: The dtype of the assistant's weights and activations.
        """
        text_config = getattr(
            huggingface_config, "text_config", huggingface_config
        )
        # The HF shim may store it as a dict or a sub-config object.
        tc: dict[str, Any] = (
            text_config if isinstance(text_config, dict) else vars(text_config)
        )
        global_rope_scaling = None
        full_attention = (tc.get("rope_parameters") or {}).get("full_attention")
        if full_attention is not None:
            partial_rotary_factor = full_attention.get("partial_rotary_factor")
            if partial_rotary_factor is not None:
                global_rope_scaling = ProportionalScalingParams(
                    partial_rotary_factor=partial_rotary_factor,
                )
        num_hidden_layers = tc["num_hidden_layers"]
        hidden_activation = tc.get("hidden_activation", "gelu_pytorch_tanh")
        return cls(
            devices=devices,
            dtype=dtype,
            backbone_hidden_size=backbone_hidden_size,
            hidden_size=tc["hidden_size"],
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=tc["num_key_value_heads"],
            num_global_key_value_heads=tc.get("num_global_key_value_heads", 4),
            head_dim=tc["head_dim"],
            global_head_dim=tc.get("global_head_dim", 512),
            intermediate_size=tc["intermediate_size"],
            vocab_size=tc["vocab_size"],
            rms_norm_eps=tc["rms_norm_eps"],
            hidden_activation=_HIDDEN_ACTIVATION_MAP.get(
                hidden_activation, hidden_activation
            ),
            layer_types=tc.get(
                "layer_types",
                ["sliding_attention"] * (num_hidden_layers - 1)
                + ["full_attention"],
            ),
            sliding_window=tc.get("sliding_window", 1024),
            sliding_window_rope_theta=tc.get(
                "sliding_window_rope_theta", 10000.0
            ),
            global_rope_theta=tc.get("global_rope_theta", 1000000.0),
            global_rope_scaling=global_rope_scaling,
            attention_k_eq_v=tc.get("attention_k_eq_v", True),
            num_kv_shared_layers=tc.get("num_kv_shared_layers", 4),
            max_position_embeddings=tc.get("max_position_embeddings", 262144),
        )

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> None:
        """Returns ``None``: the assistant attends into the target's cache."""
        del huggingface_config, pipeline_config, devices
        del kv_cache_config, cache_dtype

    def get_max_seq_len(self) -> int:
        """The maximum sequence length the config allows."""
        return self.max_position_embeddings

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """Returns the checkpoint's ``max_position_embeddings``."""
        del model_config
        text_config = getattr(
            huggingface_config, "text_config", huggingface_config
        )
        if isinstance(text_config, dict):
            return int(text_config["max_position_embeddings"])
        return int(text_config.max_position_embeddings)
