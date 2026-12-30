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
"""The synthetic Hy4 VL configs the DFly2 tests share.

One tiny target and its drafter, the checkpoint's ``dfly_*`` keys, and the
cache leaves a dfly verify runs on, so the contract, the op-golden and the
registration tests build the same pairing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MultiKVCacheParams
from max.pipelines.architectures.hy_v4.model_config import (
    HYV4DFlyConfig,
    HYV4VLConfig,
    HYV4VLVisionConfig,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig

TARGET_ARCH = "HYV4VLForConditionalGeneration"
"""The checkpoint's architecture name, as a served config resolves it."""

LAYERS = 4
"""A full layer, a shared layer, a full layer and a sparse-MLP layer, so
both indexer kinds and both MLP kinds appear in the pinned graph."""

INDEXER_TYPES = ["full", "shared", "full", "full"]
MLP_TYPES = ["dense", "dense", "dense", "sparse"]
HEADS = 4
HIDDEN = 256
Q_LORA_RANK = 128
KV_LORA_RANK = 128
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 128
INDEX_HEAD_DIM = 128
INDEX_N_HEADS = 2
INDEX_TOPK = 64
PAGE_SIZE = 128
EXPERTS = 4
SHARED_EXPERTS = 1
INTERMEDIATE = 512
MOE_INTERMEDIATE = 128
VOCAB = 512
MAX_SEQ_LEN = 256
NUM_DRAFTS = 5
"""The recipe's draft width: five masks beside the bonus token."""

BLOCK = NUM_DRAFTS + 1
DFLY_LAYERS = 2
"""Two drafter layers, each reading a target layer's top-k and cache."""

DFLY_KV_LAYERS = [2, 3]
"""The drafter's target layers, inside the four staged target layers."""


def vision_config() -> HYV4VLVisionConfig:
    return HYV4VLVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_channels=3,
        patch_size=14,
        spatial_merge_size=2,
        out_hidden_size=HIDDEN,
        max_image_size=64,
        interpolate_mode="bilinear",
        hidden_act="gelu",
        rms_norm_eps=1e-5,
    )


def dfly_config() -> HYV4DFlyConfig:
    return HYV4DFlyConfig(
        num_hidden_layers=DFLY_LAYERS,
        block_size=BLOCK,
        mask_token_id=VOCAB - 1,
        target_index_topk=INDEX_TOPK,
        target_index_layer=DFLY_KV_LAYERS,
        target_kv_layers=DFLY_KV_LAYERS,
    )


def dfly_hf_config() -> SimpleNamespace:
    """The checkpoint's ``dfly_*`` keys, as the refusal reads them."""
    return SimpleNamespace(
        dfly_mtp_fusion="slot0",
        dfly_enable_hidden_correction=True,
        dfly_enable_ihc=False,
        dfly_mlp_type="dense",
        dfly_attn_causal=True,
        dfly_context_local_window=None,
    )


def kv_params(devices: list[DeviceRef]) -> MultiKVCacheParams:
    """The mla and indexer leaves the dfly verify runs on."""
    hf = SimpleNamespace(
        kv_lora_rank=KV_LORA_RANK,
        qk_rope_head_dim=QK_ROPE_HEAD_DIM,
        index_head_dim=INDEX_HEAD_DIM,
        num_attention_heads=HEADS,
        num_hidden_layers=LAYERS,
        indexer_types=INDEXER_TYPES,
    )
    hf.get_text_config = lambda: hf
    pipeline = SimpleNamespace(
        model=SimpleNamespace(data_parallel_degree=1),
        speculative=SimpleNamespace(
            speculative_method="dfly",
            num_speculative_tokens=NUM_DRAFTS,
        ),
    )
    return HYV4VLConfig.construct_kv_params(
        huggingface_config=hf,
        pipeline_config=cast("PipelineConfig", pipeline),
        devices=devices,
        kv_cache_config=KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
        cache_dtype=DType.bfloat16,
    )


def tiny_config(devices: list[DeviceRef]) -> HYV4VLConfig:
    """A tiny Hy4 VL config, placed on ``devices``."""
    return HYV4VLConfig(
        dtype=DType.bfloat16,
        kv_params=kv_params(devices),
        devices=devices,
        max_seq_len=MAX_SEQ_LEN,
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        moe_intermediate_size=MOE_INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        n_shared_experts=SHARED_EXPERTS,
        n_routed_experts=EXPERTS,
        num_experts_per_tok=2,
        routed_scaling_factor=1.0,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        swiglu_limit=10.0,
        q_lora_rank=Q_LORA_RANK,
        kv_lora_rank=KV_LORA_RANK,
        qk_nope_head_dim=QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=QK_ROPE_HEAD_DIM,
        v_head_dim=V_HEAD_DIM,
        index_n_heads=INDEX_N_HEADS,
        index_head_dim=INDEX_HEAD_DIM,
        index_topk=INDEX_TOPK,
        indexer_types=list(INDEXER_TYPES),
        mlp_layer_types=list(MLP_TYPES),
        hc_mult=4,
        hc_magnitude=2.0,
        hc_eps=1e-6,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        max_position_embeddings=MAX_SEQ_LEN,
        num_nextn_predict_layers=0,
        mrope_section=[16, 8, 8],
        mrope_interleaved=False,
        vision=vision_config(),
        dfly=dfly_config(),
    )
