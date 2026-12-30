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
"""Fixtures shared by the DeepSeek-V4.1 DFly2 test files."""

from __future__ import annotations

from dataclasses import dataclass

from max.dtype import DType
from max.graph import BufferValue, DeviceRef, TensorValue, ops
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.pipelines.architectures.deepseekV41.dfly import (
    V41DFlyAttentiveCorrection,
    V41DFlyConfig,
    V41DFlyHiddenCorrection,
)
from max.pipelines.architectures.deepseekV41.interface import (
    PAGE_SIZE,
    V41Config,
    build_kv_params,
)
from max.pipelines.architectures.deepseekV41.layers.rope import RopeParams
from max.pipelines.architectures.deepseekV41.model_config import (
    DeepseekV41Config,
)
from max.pipelines.lib import KVCacheConfig

_ROPE_SCALING = {
    "rope_type": "yarn",
    "factor": 16.0,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "original_max_position_embeddings": 65536,
}


def dfly_config(
    *,
    width: int,
    layers: list[int],
    experts: int,
    top_k: int,
    table_cols: int = 16,
    intermediate_size: int = 32,
    mask_token_id: int = 97,
) -> V41DFlyConfig:
    """The shipped drafter's block at a fixture's widths."""
    return V41DFlyConfig(
        block_size=width,
        target_kv_layers=layers,
        target_index_layers=layers,
        index_topk=512,
        mask_token_id=mask_token_id,
        hidden_correction=V41DFlyHiddenCorrection(
            intermediate_size=intermediate_size,
            attentive=V41DFlyAttentiveCorrection(max_block_slots=table_cols),
        ),
        dense_dtype=DType.bfloat16,
        routed_experts=experts,
        num_experts_per_tok=top_k,
    )


@dataclass(frozen=True)
class FixtureWidths:
    """A drafter fixture's widths; each test file picks its own."""

    hidden: int
    heads: int
    q_lora: int
    o_groups: int
    o_lora: int
    head_dim: int = 512
    moe: int = 64
    experts: int = 4
    top_k: int = 3
    width: int = 6
    table_cols: int = 16
    layers: tuple[int, ...] = (0, 1, 2)
    leaf_heads: int | None = None
    """The heads the KV leaves size from, when the module keeps fewer."""

    def text(self) -> dict[str, object]:
        """A text config whose KV leaves the interface sizes."""
        return {
            "text_config": {
                "vocab_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": self.leaf_heads or self.heads,
                "head_dim": self.head_dim,
                "sliding_window": 128,
                "compress_ratios": [0, 1, 1, 0],
                "kv_source_layer_ids": [1],
                "index_head_dim": 128,
                "engram_num_embeddings": [2],
                "engram_head_dim": 256,
                "dspark_target_layer_ids": [1, 2, 3],
                "hidden_size": self.hidden,
                "moe_intermediate_size": self.moe,
                "q_lora_rank": self.q_lora,
                "o_lora_rank": self.o_lora,
                "o_groups": self.o_groups,
                "n_routed_experts": self.experts,
                "index_source_layer_ids": [1],
                "candidate_source_layer_id": 1,
                "index_n_heads": 4,
                "index_topk": 512,
                "candidate_topk_blocks": 4,
                "hc_mult": 2,
                "engram_layer_ids": [0],
            }
        }

    def target_config(self) -> DeepseekV41Config:
        """The target config the drafter narrows, at these widths."""
        layers = list(self.layers)
        return DeepseekV41Config(
            dtype=DType.bfloat16,
            kv_params=build_kv_params(
                V41Config.from_hf(self.text()),
                KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
                [DeviceRef.CPU()],
            ),
            devices=[DeviceRef.CPU()],
            max_seq_len=1024,
            hidden_size=self.hidden,
            num_hidden_layers=len(layers),
            num_attention_heads=self.heads,
            head_dim=self.head_dim,
            q_lora_rank=self.q_lora,
            o_groups=self.o_groups,
            o_lora_rank=self.o_lora,
            hc_mult=2,
            moe_intermediate_size=self.moe,
            n_routed_experts=self.experts,
            num_experts_per_tok=self.top_k,
            dspark_n_routed_experts=self.experts,
            dspark_num_experts_per_tok=self.top_k,
            compress_ratios=[1] * len(layers),
            kv_source_layer_ids=layers,
            index_source_layer_ids=layers,
            raw_checkpoint_weights=True,
            index_topk=512,
            compress_rope_theta=160000.0,
            rope_scaling=dict(_ROPE_SCALING),
        )

    def dfly_config(self) -> V41DFlyConfig:
        """The shipped drafter's block at these widths."""
        return dfly_config(
            width=self.width,
            layers=list(self.layers),
            experts=self.experts,
            top_k=self.top_k,
            table_cols=self.table_cols,
        )


def rope(rope_head_dim: int) -> RopeParams:
    """The card's rope schedule, as the checkpoint declares it."""
    return RopeParams(
        rope_head_dim=rope_head_dim,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
        yarn_original_max_position=65536,
    )


def paged_leaf(
    blocks: BufferValue,
    lengths: TensorValue,
    table: TensorValue,
    prompt: TensorValue,
    cache: TensorValue,
    stride: TensorValue,
) -> KVCacheInputsPerDevice[TensorValue, BufferValue]:
    """One device's cache leaf, the shape ``from_upstream`` reads."""
    return KVCacheInputsPerDevice[TensorValue, BufferValue](
        kv_blocks=blocks,
        cache_lengths=lengths,
        lookup_table=table,
        max_prompt_length=prompt,
        max_cache_length=cache,
        page_stride=stride,
    )


def cached_leaf(
    blocks: BufferValue,
    lengths: TensorValue,
    table: TensorValue,
    cpu: DeviceRef,
) -> KVCacheInputsPerDevice[TensorValue, BufferValue]:
    """A cache leaf over ``table`` with unit length bounds."""
    return paged_leaf(
        blocks,
        lengths,
        table,
        ops.constant(1, DType.int64, cpu),
        ops.constant(1, DType.int64, cpu),
        ops.constant([-1], DType.int64, cpu),
    )
