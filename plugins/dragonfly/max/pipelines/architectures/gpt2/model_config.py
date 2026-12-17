# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""GPT-2 architecture config for the Dragonfly serving path.

GPT-2 is plain multi-head attention with learned absolute position embeddings
(no GQA, no RoPE). HuggingFace's ``GPT2Config`` exposes ``n_embd``/``n_head``/
``n_layer``/``n_positions`` through transformers' attribute map as
``hidden_size``/``num_attention_heads``/``num_hidden_layers``/
``max_position_embeddings``; it has no ``num_key_value_heads`` or ``head_dim``,
so KV params derive both from the attention-head count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import KVCacheParams
from max.nn.outputs import ReturnLogits
from max.pipelines.kv_cache.config import (
    KVCacheConfig,
    cache_dtype_for_encoding,
)
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.config.model_config import (
    MAXModelConfig,
    _select_quantization_encoding,
)
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
)
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from transformers import AutoConfig
from typing_extensions import Self, override


@dataclass(kw_only=True)
class GPT2Config(ArchConfigWithStoredKVParams, ArchConfigWithKVCache):
    """Graph-construction config for GPT-2 on Dragonfly."""

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "float16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {"float16"}

    hidden_size: int
    num_attention_heads: int
    num_hidden_layers: int
    vocab_size: int
    max_position_embeddings: int
    intermediate_size: int
    layer_norm_eps: float
    head_dim: int
    dtype: DType
    kv_params: KVCacheParams
    devices: list[DeviceRef]
    max_seq_len: int
    tie_word_embeddings: bool = True
    return_logits: ReturnLogits = ReturnLogits.LAST_TOKEN
    quantization_encoding: SupportedEncoding | None = None
    # Graph blobs need the declarative forms of the RoPE store and attention.
    declarative_kv_ops: bool = True

    @staticmethod
    @override
    def get_num_layers(huggingface_config: AutoConfig) -> int:
        return int(huggingface_config.num_hidden_layers)

    @classmethod
    @override
    def construct_kv_params(
        cls,
        huggingface_config: AutoConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> KVCacheParams:
        # GPT-2 has no GQA: KV heads == attention heads, head_dim from hidden.
        n_heads = int(huggingface_config.num_attention_heads)
        return kv_cache_config.to_params(
            dtype=cache_dtype,
            n_kv_heads=n_heads,
            head_dim=cls.get_head_dim(huggingface_config),
            num_layers=cls.get_num_layers(huggingface_config),
            devices=devices,
            data_parallel_degree=pipeline_config.model.data_parallel_degree,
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
        model_config = model_config or pipeline_config.model
        hf = model_config.huggingface_config
        if hf is None:
            raise ValueError(
                "HuggingFace config is required for GPT-2 but could not be "
                f"loaded for '{model_config.model_path}'."
            )
        quantization_encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        dtype = supported_encoding_dtype(quantization_encoding)
        cache_dtype = (
            cache_dtype_for_encoding(
                quantization_encoding,
                model_config.kv_cache.kv_cache_format,
            )
            or dtype
        )
        devices = [
            DeviceRef(device_type=d.device_type, id=d.id)
            for d in model_config.device_specs
        ]
        kv_params = cls.construct_kv_params(
            huggingface_config=hf,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=model_config.kv_cache,
            cache_dtype=cache_dtype,
        )
        n_inner = getattr(hf, "n_inner", None)
        intermediate_size = int(n_inner) if n_inner else 4 * int(hf.hidden_size)
        return cls(
            hidden_size=int(hf.hidden_size),
            num_attention_heads=int(hf.num_attention_heads),
            num_hidden_layers=int(hf.num_hidden_layers),
            vocab_size=int(hf.vocab_size),
            max_position_embeddings=int(hf.max_position_embeddings),
            intermediate_size=intermediate_size,
            layer_norm_eps=float(hf.layer_norm_epsilon),
            head_dim=cls.get_head_dim(hf),
            dtype=dtype,
            kv_params=kv_params,
            devices=devices,
            max_seq_len=max_seq_len,
            tie_word_embeddings=bool(getattr(hf, "tie_word_embeddings", True)),
            quantization_encoding=quantization_encoding,
        )
