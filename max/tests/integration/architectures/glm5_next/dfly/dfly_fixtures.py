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
"""Synthetic configs the GLM-5.3-Flash DFly2 unit tests share."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.glm5_next import hybrid_layout
from max.pipelines.architectures.glm5_next.dfly import Glm5NextDFlyCorrection
from max.pipelines.architectures.glm5_next.model_config import (
    Glm5NextConfig,
    Glm5NextDFlyConfig,
)
from max.pipelines.architectures.glm5_next.quantization import (
    Glm5NextQuantScheme,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.tensor import default_dtype

HID = 64
HEADS = 2
Q_LORA = 32
KV_LORA = 16
NOPE = 8
V_DIM = 8
MID = 16
WIDTH = 3

CORRECTION_WEIGHT_NAMES = (
    "gate_proj",
    "up_proj",
    "down_proj",
    "q_in",
    "q_b_proj",
    "kv_b_proj",
    "o_proj",
    "kv_in",
    "block_gate",
)


def correction_config(
    *,
    hidden_size: int = HID,
    block_size: int = WIDTH,
    num_heads: int = HEADS,
    kv_lora_rank: int = KV_LORA,
    qk_nope_head_dim: int = NOPE,
    v_head_dim: int = V_DIM,
    mla_latent_pad_to: int = KV_LORA,
) -> Glm5NextConfig:
    """Returns the fields the correction head reads, at fixture widths."""
    return cast(
        "Glm5NextConfig",
        SimpleNamespace(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            q_lora_rank=Q_LORA,
            kv_lora_rank=kv_lora_rank,
            mla_latent_pad_to=mla_latent_pad_to,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=0,
            v_head_dim=v_head_dim,
            rms_norm_eps=1e-6,
            dfly=SimpleNamespace(
                block_size=block_size,
                hidden_correction_intermediate_size=MID,
                block_bias_width=None,
            ),
        ),
    )


def correction_weights(
    rng: np.random.Generator, config: Glm5NextConfig
) -> dict[str, np.ndarray]:
    """Draws one float32 weight per correction projection."""
    with F.lazy(), default_dtype(DType.float32):
        probe = Glm5NextDFlyCorrection(config)
    return {
        name: rng.standard_normal(
            tuple(int(d) for d in getattr(probe, name).weight.shape)
        ).astype(np.float32)
        for name in CORRECTION_WEIGHT_NAMES
    }


LAYER_TYPES = [
    "linear_attention",
    "linear_attention",
    "linear_attention",
    "deepseek_sparse_attention",
]
NUM_LAYERS = len(LAYER_TYPES)
ALL_LAYERS = frozenset(range(NUM_LAYERS))
SPARSE = frozenset(
    i for i, k in enumerate(LAYER_TYPES) if k != "linear_attention"
)


def _kv_params() -> MultiKVCacheParams:
    hf = SimpleNamespace(
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        index_head_dim=128,
        index_kpool=4,
        index_topk=64,
        layer_types=list(LAYER_TYPES),
        linear_attn_config={
            "num_heads": 2,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
        },
    )
    pipeline = SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=1),
        speculative=None,
    )
    params = hybrid_layout.construct_kv_params(
        huggingface_config=hf,
        pipeline_config=cast("PipelineConfig", pipeline),
        devices=[DeviceRef.GPU()],
        kv_cache_config=KVCacheConfig(
            kv_cache_page_size=128, state_pool_dtype="float32"
        ),
        cache_dtype=DType.bfloat16,
    )
    assert isinstance(params, MultiKVCacheParams)
    return params


def target_config() -> Glm5NextConfig:
    quant = QuantConfig.blockscaled_fp8(
        mlp_quantized_layers=ALL_LAYERS,
        attn_quantized_layers=frozenset(SPARSE),
        embedding_output_dtype=DType.bfloat16,
    )
    return Glm5NextConfig(
        dtype=DType.bfloat16,
        kv_params=_kv_params(),
        devices=[DeviceRef.GPU()],
        max_seq_len=256,
        max_position_embeddings=256,
        vocab_size=512,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=8,
        routed_scaling_factor=1.0,
        num_experts_per_tok=2,
        correction_bias_dtype=DType.float32,
        first_k_dense_replace=0,
        kv_lora_rank=512,
        q_lora_rank=128,
        qk_rope_head_dim=0,
        qk_nope_head_dim=128,
        v_head_dim=128,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=64,
        layer_types=list(LAYER_TYPES),
        linear_num_heads=2,
        linear_head_dim=128,
        linear_conv_kernel_dim=4,
        mla_latent_pad_to=576,
        declared_dtype=DType.bfloat16,
        quant_config=quant,
        quant_scheme=Glm5NextQuantScheme(
            config=quant,
            mlp_layers=ALL_LAYERS,
            attn_layers=frozenset(SPARSE),
            compute_dtype=DType.bfloat16,
            moe_layers=frozenset(range(1, NUM_LAYERS)),
        ),
        dfly=Glm5NextDFlyConfig(
            num_hidden_layers=3,
            block_size=6,
            mask_token_id=511,
            target_index_topk=64,
            target_kv_layers=[3],
            hidden_correction_intermediate_size=64,
            mtp_fusion="slot0",
            causal=True,
        ),
    )
