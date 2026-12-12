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
"""Ergo decoder block."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheParams
from max.tensor import Tensor

from ..model_config import ErgoConfig
from .attention import ErgoAttention
from .moe import ErgoMLP, ErgoMoE, replicated
from .norm import ErgoRMSNorm


class ErgoResidualGate(Module[[Tensor, Tensor], Tensor]):
    """Joins a branch to the residual stream with a learned weight per dim.

    With ``s = sigmoid(scale)``, returns
    ``s * branch + sqrt(1 + s) * exp(-softplus(scale) / 2) * residual``,
    all in float32. This is ``sqrt(1 - s**2)`` for the residual's weight,
    written so that it does not cancel to zero where ``s`` rounds to one.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = Tensor.zeros([dim], dtype=DType.float32)

    def forward(self, branch: Tensor, residual: Tensor) -> Tensor:
        """Returns the gated sum of float32 ``branch`` and ``residual``."""
        w = self.scale
        branch_gate = F.sigmoid(w)
        softplus = F.relu(w) + F.log1p(F.exp(-F.abs(w)))
        residual_gate = F.sqrt(1.0 + branch_gate) * F.exp(-0.5 * softplus)
        return branch_gate * branch + residual_gate * residual


class ErgoTransformerBlock(Module[..., Tensor]):
    """Ergo decoder block: sandwich-normed attention, then MLP or MoE.

    The residual stream stays float32; each branch reads it normed and
    rounded to bfloat16, and its output is normed in float32 before the
    residual gate adds it back.

    Args:
        config: The Ergo config.
        layer_idx: The layer's index in the model.
        kv_params: The cache leaf this layer addresses.
    """

    def __init__(
        self, config: ErgoConfig, layer_idx: int, kv_params: KVCacheParams
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.attention = ErgoAttention(
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            hidden_size=hidden,
            kv_params=kv_params,
            is_sliding=config.layer_types[layer_idx] == "sliding_attention",
            sliding_window=config.sliding_window,
            rms_norm_eps=eps,
        )
        self.feed_forward: Module[[Tensor], Tensor]
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.feed_forward = ErgoMoE(config)
        else:
            self.feed_forward = ErgoMLP(hidden, config.dense_intermediate_size)
        self.attention_norm = ErgoRMSNorm(hidden, eps)
        self.post_attention_norm = ErgoRMSNorm(hidden, eps)
        self.post_attention_residual = ErgoResidualGate(hidden)
        self.ffn_norm = ErgoRMSNorm(hidden, eps)
        self.post_ffn_norm = ErgoRMSNorm(hidden, eps)
        self.post_ffn_residual = ErgoResidualGate(hidden)

    def forward(
        self,
        cache_layer_idx: Tensor,
        x: Tensor,
        wqkv: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the decoder block.

        Args:
            cache_layer_idx: The layer's index within its cache leaf.
            x: The float32 residual stream, ``[total_seq_len, hidden_size]``.
            wqkv: The attention's QKV weight, sharded by heads.
            kv_collection: The cache leaf this layer addresses.
            freqs_cis: The float32 RoPE table.
            input_row_offsets: Ragged row offsets.

        Returns:
            The block's output residual stream.
        """
        attn = self.attention(
            self.attention_norm(x).cast(DType.bfloat16),
            wqkv,
            cache_layer_idx,
            kv_collection,
            freqs_cis,
            input_row_offsets,
        )
        h = self.post_attention_residual(
            self.post_attention_norm(replicated(attn).cast(DType.float32)), x
        )
        ffn = self.feed_forward(self.ffn_norm(h).cast(DType.bfloat16))
        h = self.post_ffn_residual(
            self.post_ffn_norm(replicated(ffn).cast(DType.float32)), h
        )
        return F.rebind(h, x.shape)
