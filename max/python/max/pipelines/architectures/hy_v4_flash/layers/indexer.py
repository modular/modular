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
"""The compressed indexer of Hy4-flash.

Every ``index_kpool`` consecutive tokens pool into one group key. A query
keeps the ``index_topk // index_kpool - 1`` best-scoring groups that closed
before the query's own group, plus the own group, so it attends to at most
``index_topk`` tokens. The pooling is a softmax over the group's members, per
channel, of fp32 value projections of the normalized token keys, weighted by
fp32 gate projections plus a position bias, then a norm and a rope at the
group's first token.

One kernel pools and caches the groups a step closes, as FP8 keys with one
scale each. The FP8 scorer ranks them and a second kernel expands the
selection to token positions.
"""

from __future__ import annotations

from max import functional as F
from max import tree
from max.dtype import DType
from max.nn import Linear, Module
from max.nn._graph_ops import _is_sm10x_gpu
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kernels import (
    indexer_q_rope_weights_quantize,
    mla_fp8_index_top_k,
    mla_kpool_expand_topk,
    mla_kpool_pool_store,
    quantize_dynamic_scaled_float8,
)
from max.nn.norm import RMSNorm
from max.nn.quant_config import (
    InputScaleSpec,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)
from max.tensor import Tensor, default_dtype

from ..model_config import HYV4FlashConfig

__all__ = ["HYV4FlashIndexer", "IndexCaches", "ragged_positions"]

# TODO(abduld): The FP8 scorer takes 32 index heads and the checkpoint has
# 16, so the heads are repeated with a zero weight until the 16-head scorer
# kernel (K1) lands.
_SCORER_HEADS = 32
# TODO(abduld): Under tensor parallelism every device runs the whole indexer
# and Engram block, so their cost does not shrink with the device count. The
# upgrade is a head-split indexer whose per-device scores one all-reduce sums
# before the top-k; take it when a TP profile shows the indexer near the
# attention's share of the step.

# One scale per head row, as the pooled cache keeps one per key.
_INPUT_SPEC = InputScaleSpec(
    granularity=ScaleGranularity.BLOCK,
    origin=ScaleOrigin.DYNAMIC,
    dtype=DType.float32,
    block_size=(1, 128),
)
_WEIGHT_SPEC = WeightScaleSpec(
    granularity=ScaleGranularity.BLOCK,
    dtype=DType.float32,
    block_size=(128, 128),
)


@tree.dataclass(frozen=True)
class IndexCaches:
    """The indexer's two cache leaves."""

    token_key: PagedCacheValues
    """The few newest bfloat16 token keys, which finish the filling group."""
    pool: PagedCacheValues
    """The FP8 pooled keys of the closed groups, with their scales."""


def ragged_positions(
    x: Tensor, row_offsets: Tensor, cache_lengths: Tensor
) -> tuple[Tensor, Tensor]:
    """Returns each ragged row's request and absolute position.

    Args:
        x: The ragged rows, whose first axis is the token count.
        row_offsets: ``[batch + 1]`` uint32 row offsets.
        cache_lengths: ``[batch]`` uint32 tokens cached before this step.

    Returns:
        ``(batch_idx, position)``, both int32 and ``[tokens]``.
    """
    rows = F.arange(
        0,
        F.shape_to_tensor(x.shape)[0],
        out_dim=x.shape[0],
        dtype=DType.int32,
        device=x.mesh,
    )
    starts = row_offsets[:-1].cast(DType.int32)
    # The first start is zero, so every row has at least one start at or
    # before it.
    batch_idx = (
        F.sum(
            F.cast(rows.unsqueeze(1) >= starts.unsqueeze(0), DType.int32),
            axis=1,
        ).squeeze(1)
        - 1
    )
    position = (
        F.gather(cache_lengths.cast(DType.int32), batch_idx, axis=0)
        + rows
        - F.gather(starts, batch_idx, axis=0)
    )
    return batch_idx, position


def rope_interleaved(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotates the trailing ``2 * cos.shape[-1]`` channels of ``x``.

    Channels pair up as ``(x[2i], x[2i + 1])``, and the rotation runs in
    float32 with the cos and sin as given.

    Args:
        x: ``[rows, heads, head_dim]``.
        cos: ``[rows, rotary_dim // 2]`` float32.
        sin: ``[rows, rotary_dim // 2]`` float32.
    """
    half = int(cos.shape[-1])
    nope, rope = x.split([int(x.shape[-1]) - 2 * half, 2 * half], axis=-1)
    pairs = rope.cast(DType.float32).reshape([x.shape[0], x.shape[1], half, 2])
    even, odd = pairs[..., 0], pairs[..., 1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotated = F.stack([even * cos - odd * sin, odd * cos + even * sin], axis=-1)
    rotated = rotated.reshape([x.shape[0], x.shape[1], 2 * half])
    return F.concat([nope, rotated.cast(x.dtype)], axis=-1)


def _cos_sin(freqs_cis: Tensor, position: Tensor) -> tuple[Tensor, Tensor]:
    """Returns the float32 cos and sin rows of ``position``."""
    rows = F.gather(freqs_cis, position, axis=0)
    half = int(rows.shape[-1]) // 2
    pairs = rows.reshape([rows.shape[0], half, 2])
    return pairs[..., 0], pairs[..., 1]


def _quantize_rows(x: Tensor) -> tuple[Tensor, Tensor]:
    """Quantizes each last-axis row to E4M3 with one power-of-two scale."""
    rows = x.reshape([-1, x.shape[-1]])
    data, scales = quantize_dynamic_scaled_float8(
        rows,
        _INPUT_SPEC,
        _WEIGHT_SPEC,
        group_size_or_per_token=int(x.shape[-1]),
        scales_type=DType.float8_e8m0fnu,
        out_type=DType.float8_e4m3fn,
    )
    # The scale row is padded for TMA alignment.
    scales = F.cast(scales[0, : rows.shape[0]], DType.float32)
    return data.reshape(x.shape), scales.reshape(x.shape[:-1])


class HYV4FlashIndexer(Module[..., Tensor]):
    """Selects the token positions an indexed layer's sparse MLA reads."""

    def __init__(self, config: HYV4FlashConfig) -> None:
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.kpool = config.index_kpool
        self.pools_selected = config.index_topk // config.index_kpool - 1
        self.eps = config.rms_norm_eps

        self.query_projection = Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.head_weight_projection = Linear(
            config.hidden_size, self.n_heads, bias=False
        )
        self.token_key_projection = Linear(
            config.hidden_size, self.head_dim, bias=False
        )
        self.token_key_norm = RMSNorm(self.head_dim, eps=self.eps)
        # The pooling weights are float32 in the checkpoint.
        with default_dtype(DType.float32):
            self.key_value_projection = Linear(
                self.head_dim, self.head_dim, bias=False
            )
            self.key_gate_projection = Linear(
                self.head_dim, self.head_dim, bias=False
            )
            self.key_norm = RMSNorm(self.head_dim, eps=self.eps)
            self.intra_group_ape = Tensor.zeros([self.kpool, self.head_dim])

    def forward(
        self,
        x: Tensor,
        q_resid: Tensor,
        freqs_cis: Tensor,
        row_offsets: Tensor,
        caches: IndexCaches,
        index_slot: Tensor,
        position: Tensor,
        cache_lengths: Tensor,
    ) -> Tensor:
        """Returns ``[tokens, index_topk]`` int32 logical positions.

        A row holds the selected groups' positions, then the query's own
        group, then ``-1``.

        Args:
            x: ``[tokens, hidden_size]`` normalized hidden states.
            q_resid: ``[tokens, q_lora_rank]`` output of ``q_a_layernorm``.
            freqs_cis: The ``index_head_dim`` rotary table of the indexed
                layers.
            row_offsets: ``[batch + 1]`` uint32 ragged row offsets.
            caches: The indexer's cache leaves.
            index_slot: ``[]`` uint32 host scalar, this layer's slot in them.
            position: ``[tokens]`` int32, each row's absolute position.
            cache_lengths: ``[batch]`` uint32 tokens cached before this step,
                the ones ``position`` counts from.
        """
        # One GEMM gives the token key and the scoring weights.
        stacked = F.concat(
            [
                self.token_key_projection.weight,
                self.head_weight_projection.weight,
            ]
        )
        key, head_weights = (x @ stacked.T).split(
            [self.head_dim, self.n_heads], axis=-1
        )
        key = self.token_key_norm(key)

        # The reference loads this norm's gamma as bfloat16 although the
        # checkpoint stores float32.
        gamma = self.key_norm.weight.cast(DType.bfloat16).cast(DType.float32)
        mla_kpool_pool_store(
            key,
            self.key_value_projection.weight,
            self.key_gate_projection.weight,
            self.intra_group_ape,
            gamma,
            freqs_cis,
            row_offsets,
            caches.token_key,
            index_slot,
            caches.pool,
            index_slot,
            self.kpool,
            self.head_dim,
            self.eps,
        )

        query = self.query_projection(q_resid).reshape(
            [x.shape[0], self.n_heads, self.head_dim]
        )
        weight_scale = self.n_heads**-0.5 * self.head_dim**-0.5
        if _is_sm10x_gpu():
            # One launch for the rope, the quantization and the weights,
            # rounding where the chain below rounds. Gated like the MoE
            # kernels: only SM100 GPUs have run it.
            q_fp8, weights = indexer_q_rope_weights_quantize(
                query,
                head_weights,
                freqs_cis,
                row_offsets,
                cache_lengths,
                weight_scale=weight_scale,
                rope_dim=int(freqs_cis.shape[-1]),
                rope_tail=True,
                scorer_heads=_SCORER_HEADS,
            )
            q_fp8 = q_fp8.rebind_mapping(x.mapping)
            weights = weights.rebind_mapping(x.mapping)
        else:
            cos, sin = _cos_sin(freqs_cis, position)
            query = rope_interleaved(query, cos, sin)
            weights = head_weights.cast(DType.float32) * weight_scale
            # Copies of the real heads take a zero weight, so the sum over
            # the scorer's heads is the sum over the real ones.
            copies = _SCORER_HEADS // self.n_heads
            q_fp8, q_scale = _quantize_rows(F.concat([query] * copies, axis=1))
            weights = (
                F.concat([weights] + [weights * 0.0] * (copies - 1), axis=1)
                * q_scale
            )

        pool_ids = mla_fp8_index_top_k(
            q_fp8,
            weights,
            row_offsets,
            caches.pool,
            index_slot,
            self.pools_selected,
            self.head_dim,
            MHAMaskVariant.CAUSAL_MASK,
            kpool=self.kpool,
            # The sparse attention reduces over a row's columns in order, so
            # the column order has to repeat from one launch to the next.
            deterministic=True,
            own_group=True,
        )
        return mla_kpool_expand_topk(
            pool_ids,
            row_offsets,
            caches.pool.cache_lengths,
            self.kpool,
            True,
            own_group=True,
        ).rebind_mapping(x.mapping)
