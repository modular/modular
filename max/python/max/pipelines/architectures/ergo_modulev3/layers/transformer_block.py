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
from .moe import ErgoMLP, ErgoMoE, MoEBranch, replicated
from .norm import ErgoRMSNorm, post_norm_gated_residual_rms_norm


class ErgoResidualGate(Module[[], None]):
    """The learned weight per dim that joins a branch to the residual stream.

    With ``s = sigmoid(scale)`` and ``n`` the branch's post-norm, the new
    stream is ``s * n + sqrt(1 + s) * exp(-softplus(scale) / 2) * residual``,
    all in float32. This is ``sqrt(1 - s**2)`` for the residual's weight,
    written so that it does not cancel to zero where ``s`` rounds to one.
    ``post_norm_gated_residual_rms_norm`` applies it, in one kernel with the
    post-norm and the norm of the next branch.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = Tensor.zeros([dim], dtype=DType.float32)


class ErgoTransformerBlock(
    Module[
        [
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            PagedCacheValues,
            Tensor,
            Tensor,
            Tensor | None,
        ],
        tuple[Tensor, Tensor | None],
    ]
):
    """Ergo decoder block: sandwich-normed attention, then MLP or MoE.

    The residual stream stays float32; each branch reads it normed and
    rounded to bfloat16, and its output is normed in float32 before the
    residual gate adds it back. Each join also norms the new stream for the
    branch after it, so the block takes its input already normed and
    returns the next block's input normed.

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
        self.feed_forward: ErgoMoE | ErgoMLP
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
        self.eps = eps

    def forward(
        self,
        cache_layer_idx: Tensor,
        x: Tensor,
        x_normed: Tensor,
        wqkv: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
        next_weight: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Runs the decoder block.

        Args:
            cache_layer_idx: The layer's index within its cache leaf.
            x: The float32 residual stream, ``[total_seq_len, hidden_size]``.
            x_normed: ``x`` after this block's attention norm, in bfloat16.
            wqkv: The attention's QKV weight, sharded by heads.
            kv_collection: The cache leaf this layer addresses.
            freqs_cis: The float32 RoPE table.
            input_row_offsets: Ragged row offsets.
            next_weight: The weight of the next block's attention norm, or
                ``None`` for the last block.

        Returns:
            The block's output residual stream and, given ``next_weight``,
            the stream after that norm in bfloat16.
        """
        attn = self.attention(
            x_normed,
            wqkv,
            cache_layer_idx,
            kv_collection,
            freqs_cis,
            input_row_offsets,
        )
        h, ffn_in = post_norm_gated_residual_rms_norm(
            replicated(attn),
            x,
            self.post_attention_norm.weight,
            self.post_attention_residual.scale,
            self.ffn_norm.weight,
            self.eps,
        )
        ffn = self.feed_forward(ffn_in)
        shared: Tensor | None = None
        shared_weight: Tensor | None = None
        if isinstance(ffn, MoEBranch):
            branch = ffn.routed
            shared = ffn.shared
            shared_weight = ffn.shared_weight
        else:
            branch = replicated(ffn)
        h, normed = post_norm_gated_residual_rms_norm(
            branch,
            h,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.scale,
            next_weight,
            self.eps,
            shared=shared,
            shared_weight=shared_weight,
        )
        return F.rebind(h, x.shape), normed
