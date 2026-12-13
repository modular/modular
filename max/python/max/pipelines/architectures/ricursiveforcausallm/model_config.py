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
"""ModuleV3 configuration for Ripple's hybrid PeriNorm decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.legacy.quant_config import QuantConfig
from max.nn.legacy.transformer import ReturnHiddenStates, ReturnLogits
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import _select_quantization_encoding
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
    ModelOutputConfig,
)
from max.pipelines.lib.utils import upper_bounded_default
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from transformers import AutoConfig
from typing_extensions import Self, override

from .layers.hybrid_kv_cache import (
    FULL,
    SLIDING,
    hybrid_swa_full_kv_params,
    normalize_layer_types,
)
from .layers.quantization import parse_ripple_quant_config
from .layers.tied_embeddings import resolve_tie_word_embeddings


@dataclass(kw_only=True)
class RicursiveConfig(ArchConfigWithStoredKVParams, ArchConfigWithKVCache):
    """Arch config: geometry, quant layout, and the hybrid KV tree."""

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float32",
        "float4_e2m1fnx2",
    }

    dtype: DType
    kv_params: MultiKVCacheParams
    devices: list[DeviceRef]
    quantization_encoding: SupportedEncoding | None = None
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    checkpoint_n_kv_heads: int
    head_dim: int
    layer_types: list[str]
    sliding_window: int
    rope_theta: float
    max_position_embeddings: int
    rms_norm_eps: float
    embed_scale: float
    ffn_clamp_threshold: float
    gate_full_precision: bool
    use_valres: bool
    use_gated_attention: bool
    max_seq_len: int
    mlp_quant_config: QuantConfig | None = None
    tie_word_embeddings: bool = False
    return_logits: ReturnLogits = ReturnLogits.LAST_TOKEN
    return_hidden_states: ReturnHiddenStates = ReturnHiddenStates.NONE

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must cover every decoder layer")
        if set(self.layer_types) - {SLIDING, FULL}:
            raise ValueError(f"unsupported layer types: {self.layer_types}")
        if self.head_dim * self.num_attention_heads <= 0:
            raise ValueError("attention dimensions must be positive")

    def get_kv_params(self) -> MultiKVCacheParams:
        """Returns the stored sliding/full KV parameter tree."""
        return self.kv_params

    def get_max_seq_len(self) -> int:
        """Returns the clamped sequence-length ceiling."""
        return self.max_seq_len

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: AutoConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """Clamps the model length to the checkpoint's position budget."""
        return upper_bounded_default(
            upper_bound=huggingface_config.max_position_embeddings,
            default=model_config.max_length,
        )

    @staticmethod
    def effective_n_kv_heads(huggingface_config: AutoConfig) -> int:
        """Picks a KV head count the engine's replication supports."""
        n_heads = huggingface_config.num_attention_heads
        n_kv = huggingface_config.num_key_value_heads
        if n_heads % n_kv:
            raise ValueError("query heads must divide evenly across KV heads")
        group = n_heads // n_kv
        for replication in range(1, group + 1):
            if group % replication == 0 and group // replication <= 8:
                return n_kv * replication
        raise ValueError(f"no exact KV replication for group size {group}")

    @staticmethod
    def construct_kv_params(
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
        *,
        allow_kv_head_replication: bool = False,
    ) -> MultiKVCacheParams:
        """Builds the sliding/full cache tree with the effective head count."""
        return hybrid_swa_full_kv_params(
            layer_types=normalize_layer_types(huggingface_config),
            sliding_window=huggingface_config.sliding_window,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=kv_cache_config,
            cache_dtype=cache_dtype,
            n_kv_heads=RicursiveConfig.effective_n_kv_heads(huggingface_config),
            head_dim=huggingface_config.head_dim,
            allow_kv_head_replication=allow_kv_head_replication,
        )

    @staticmethod
    def get_num_layers(huggingface_config: AutoConfig) -> int:
        """Returns the decoder's layer count."""
        return huggingface_config.num_hidden_layers

    @staticmethod
    def get_head_dim(huggingface_config: AutoConfig) -> int:
        """Returns the attention head width."""
        return huggingface_config.head_dim

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Builds the config from the pipeline and the checkpoint's HF config."""
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError("a Hugging Face config is required for Ripple")
        quantization_encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        dtype = (
            DType.bfloat16
            if quantization_encoding == "float4_e2m1fnx2"
            else supported_encoding_dtype(quantization_encoding)
        )
        cache_dtype = cache_dtype_for_encoding(
            quantization_encoding, model_config.kv_cache.kv_cache_format
        )
        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs
        ]
        return cls(
            dtype=dtype,
            kv_params=cls.construct_kv_params(
                huggingface_config=huggingface_config,
                pipeline_config=pipeline_config,
                devices=device_refs,
                kv_cache_config=model_config.kv_cache,
                cache_dtype=cache_dtype,
            ),
            devices=device_refs,
            quantization_encoding=quantization_encoding,
            vocab_size=huggingface_config.vocab_size,
            hidden_size=huggingface_config.hidden_size,
            intermediate_size=huggingface_config.intermediate_size,
            num_hidden_layers=huggingface_config.num_hidden_layers,
            num_attention_heads=huggingface_config.num_attention_heads,
            num_key_value_heads=cls.effective_n_kv_heads(huggingface_config),
            checkpoint_n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=huggingface_config.head_dim,
            layer_types=normalize_layer_types(huggingface_config),
            sliding_window=huggingface_config.sliding_window,
            rope_theta=huggingface_config.rope_theta,
            max_position_embeddings=huggingface_config.max_position_embeddings,
            max_seq_len=max_seq_len,
            rms_norm_eps=huggingface_config.rms_norm_eps,
            embed_scale=huggingface_config.embed_scale,
            ffn_clamp_threshold=huggingface_config.ffn_clamp_threshold,
            gate_full_precision=huggingface_config.gate_full_precision,
            use_valres=huggingface_config.use_valres,
            use_gated_attention=huggingface_config.use_gated_attention,
            tie_word_embeddings=huggingface_config.tie_word_embeddings,
        )

    def finalize(
        self,
        huggingface_config: AutoConfig,
        state_dict: dict[str, WeightData],
        outputs: ModelOutputConfig,
    ) -> None:
        """Resolves ties, quant layout, and the return modes."""
        if outputs.return_hidden_states != ReturnHiddenStates.NONE:
            # The network returns no hidden states, so accepting a
            # request for them would configure successfully and then
            # return nothing.
            raise ValueError(
                "this architecture does not return hidden states; got"
                f" {outputs.return_hidden_states}"
            )
        self.tie_word_embeddings = resolve_tie_word_embeddings(
            huggingface_config, state_dict
        )
        self.return_logits = outputs.return_logits
        self.return_hidden_states = outputs.return_hidden_states
        self.mlp_quant_config = parse_ripple_quant_config(
            huggingface_config,
            state_dict,
            self.num_hidden_layers,
            self.dtype,
        )
