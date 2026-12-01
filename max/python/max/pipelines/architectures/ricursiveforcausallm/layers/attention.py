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
"""Ripple attention with value residuals, Q/K norms, and output gating."""

from __future__ import annotations

import math

from max import functional as F
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.kernels import (
    flash_attention_ragged,
    rope_split_store_ragged,
)
from max.nn.kv_cache import KVCacheParams
from max.tensor import Tensor

from .rms_norm import RicursiveRMSNorm


class RicursiveAttention(Module[..., Tensor]):
    """One decoder layer's attention, with its own q/k norms and gate."""

    def __init__(
        self,
        *,
        rope: RotaryEmbedding,
        num_attention_heads: int,
        num_key_value_heads: int,
        checkpoint_n_kv_heads: int,
        hidden_size: int,
        kv_params: KVCacheParams,
        is_sliding: bool,
        rms_norm_eps: float,
        sliding_window: int,
        use_valres: bool,
        use_gated_attention: bool,
        gate_full_precision: bool,
    ) -> None:
        super().__init__()
        self.rope = rope
        self.n_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.checkpoint_n_kv_heads = checkpoint_n_kv_heads
        self.kv_replication = num_key_value_heads // checkpoint_n_kv_heads
        self.kv_params = kv_params
        self.is_sliding = is_sliding
        self.sliding_window = sliding_window
        self.use_valres = use_valres
        self.use_gated_attention = use_gated_attention
        self.gate_full_precision = gate_full_precision
        self.mask_variant = (
            MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
            if is_sliding
            else MHAMaskVariant.CAUSAL_MASK
        )
        self.head_dim = kv_params.head_dim
        self.scale = math.sqrt(1.0 / self.head_dim)
        self.q_weight_dim = self.head_dim * num_attention_heads
        self.kv_weight_dim = self.head_dim * num_key_value_heads
        kv_projection_dim = self.head_dim * checkpoint_n_kv_heads

        self.q_proj = Linear(hidden_size, self.q_weight_dim, bias=False)
        self.k_proj = Linear(hidden_size, kv_projection_dim, bias=False)
        self.v_proj = Linear(hidden_size, kv_projection_dim, bias=False)
        self.o_proj = Linear(self.q_weight_dim, hidden_size, bias=False)
        self.q_norm = RicursiveRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RicursiveRMSNorm(self.head_dim, eps=rms_norm_eps)
        if use_valres:
            self.value_res_lambda = Tensor.zeros([1])
        if use_gated_attention:
            self.g_proj = Linear(hidden_size, self.q_weight_dim, bias=False)

    def _replicate_kv_heads(self, x: Tensor) -> Tensor:
        """Repeats checkpoint KV heads to the cache's head count."""
        if self.kv_replication > 1:
            x = F.repeat_interleave(x, repeats=self.kv_replication, axis=1)
        return x.reshape((-1, self.kv_weight_dim))

    def forward(
        self,
        layer_idx: Tensor,
        x: Tensor,
        kv_collection: PagedCacheValues,
        *,
        value_residual: Tensor | None,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the qkv projections, RoPE, attention, and the output gate."""
        total_seq_len = x.shape[0]
        head_dim = self.head_dim
        q_dim = self.q_weight_dim

        value_states = x
        if self.use_valres:
            if value_residual is None:
                raise ValueError(
                    "use_valres requires the scaled embedding residual"
                )
            blend = F.sigmoid(self.value_res_lambda[0]).cast(x.dtype)
            # Native torch.lerp interpolates in FP32 before the BF16 cast.
            residual_fp32 = value_residual.cast(DType.float32)
            x_fp32 = x.cast(DType.float32)
            value_states = (
                residual_fp32
                + blend.cast(DType.float32) * (x_fp32 - residual_fp32)
            ).cast(x.dtype)

        x_q = self.q_proj(x)
        x_k = self.k_proj(x).reshape((-1, self.checkpoint_n_kv_heads, head_dim))
        x_v = self.v_proj(value_states).reshape(
            (-1, self.checkpoint_n_kv_heads, head_dim)
        )
        x_q = self.q_norm(x_q.reshape((-1, self.n_heads, head_dim))).reshape(
            (-1, q_dim)
        )
        x_k = self._replicate_kv_heads(self.k_norm(x_k))
        x_v = self._replicate_kv_heads(x_v)

        qkv = F.concat([x_q, x_k, x_v], axis=-1)
        # Native CUDA RoPE keeps its cache and interpolation in FP32.
        freqs_cis = self.rope.freqs_cis.to(qkv.device)
        xq = rope_split_store_ragged(
            kv_params=self.kv_params,
            qkv=qkv,
            input_row_offsets=input_row_offsets,
            freqs_cis=freqs_cis,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            n_heads=self.n_heads,
            interleaved=self.rope.interleaved,
            # The cache stores K/V in its own dtype; Q must match it.
            q_out_dtype=self.kv_params.dtype,
        ).rebind_mapping(qkv.mapping)
        xq = xq.reshape((-1, self.n_heads, head_dim))

        attn_out = flash_attention_ragged(
            self.kv_params,
            input=xq,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            input_row_offsets=input_row_offsets,
            mask_variant=self.mask_variant,
            scale=self.scale,
            local_window_size=self.sliding_window if self.is_sliding else -1,
            # Q rides the cache dtype, but the block computes in the QKV
            # dtype: without this, a quantized cache yields quantized
            # activations downstream.
            output_dtype=qkv.dtype,
        ).rebind_mapping(xq.mapping)
        attn_out = attn_out.reshape((total_seq_len, self.q_weight_dim))

        if self.use_gated_attention:
            gate = self.g_proj(x)
            gate = (
                F.sigmoid(gate.cast(DType.float32)).cast(attn_out.dtype)
                if self.gate_full_precision
                else F.sigmoid(gate)
            )
            attn_out = attn_out * gate
        return self.o_proj(attn_out)
