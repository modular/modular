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
"""Ripple PeriNorm decoder block."""

from __future__ import annotations

from max import functional as F
from max.nn import Module
from max.nn.kv_cache import PagedCacheValues
from max.tensor import Tensor

from .rms_norm import RicursiveRMSNorm


class RicursiveTransformerBlock(Module[..., Tensor]):
    """One decoder block: PeriNorm attention and MLP with the valres blend."""

    def __init__(
        self,
        attention: Module[..., Tensor],
        mlp: Module[[Tensor], Tensor],
        hidden_size: int,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = RicursiveRMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RicursiveRMSNorm(
            hidden_size, eps=rms_norm_eps
        )
        self.pre_feedforward_layernorm = RicursiveRMSNorm(
            hidden_size, eps=rms_norm_eps
        )
        self.post_feedforward_layernorm = RicursiveRMSNorm(
            hidden_size, eps=rms_norm_eps
        )

    def forward(
        self,
        layer_idx: Tensor,
        x: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        *,
        value_residual: Tensor | None = None,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Runs the block's attention and MLP with the residual path."""
        attn_out = self.self_attn(
            layer_idx,
            self.input_layernorm(x),
            kv_collection,
            freqs_cis,
            value_residual=value_residual,
            input_row_offsets=input_row_offsets,
        )
        h = x + self.post_attention_layernorm(attn_out)
        mlp_out = self.mlp(self.pre_feedforward_layernorm(h))
        return F.rebind(h + self.post_feedforward_layernorm(mlp_out), x.shape)
