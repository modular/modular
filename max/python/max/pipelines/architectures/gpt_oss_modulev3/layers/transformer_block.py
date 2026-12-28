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

"""Implements the GPT OSS transformer block."""

from __future__ import annotations

from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.norm import RMSNorm
from max.tensor import Tensor

from .attention import GptOssAttention
from .moe import GptOssMoE


class GptOssTransformerBlock(Module[..., Tensor]):
    """Stack of Attention, MoE, and RMSNorm layers for GPT OSS.

    This is a distributed transformer block that uses a Mixture of Experts (MoE)
    layer instead of a standard feedforward network.
    Block's attention type (full or window) is specified in the model config.

    The residual stream carries ``residual_scale`` times its true value, so
    each sublayer output is scaled before its residual add. Both norms must
    be built with their epsilon multiplied by the square of the scale.
    """

    def __init__(
        self,
        attention: GptOssAttention,
        mlp: GptOssMoE,
        input_layernorm: RMSNorm,
        post_attention_layernorm: RMSNorm,
        residual_scale: float,
    ) -> None:
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp

        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm
        self.residual_scale = residual_scale

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        **kwargs,
    ) -> Tensor:
        """Runs the block's attention, then its MLP."""
        residual = x
        norm_xs = self.input_layernorm(x)
        attn_out = self.self_attn(
            norm_xs,
            kv_collection,
            input_row_offsets=input_row_offsets,
            **kwargs,
        )

        if self.residual_scale != 1.0:
            attn_out = attn_out * self.residual_scale

        # Add residual connection after attention
        hidden_states = residual + attn_out

        # Apply post-attention layer norm and then MoE
        residual = hidden_states
        norm_xs = self.post_attention_layernorm(hidden_states)

        # Apply MoE - it returns (output, router_logits)
        mlp_outputs = self.mlp(norm_xs)

        if self.residual_scale != 1.0:
            mlp_outputs = mlp_outputs * self.residual_scale

        # Add residual connection
        hidden_states = residual + mlp_outputs
        return hidden_states
