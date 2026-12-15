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
"""Reference solution for exercise 4."""

from __future__ import annotations

import math
from dataclasses import dataclass

import max.functional as F
from max.driver import Device
from max.dtype import DType
from max.graph import DimLike
from max.nn import LayerNorm, Linear, Module
from max.tensor import Tensor


@dataclass
class GPT2Config:
    """GPT-2 hyperparameters. The defaults are GPT-2 small."""

    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_epsilon: float = 1e-5


@F.functional
def causal_mask(seq_len: DimLike, *, dtype: DType, device: Device) -> Tensor:
    """Returns a `[seq_len, seq_len]` additive mask: 0 on and below the
    diagonal, -inf above it."""
    mask = Tensor(float("-inf"), dtype=dtype, device=device)
    mask = F.broadcast_to(mask, shape=(seq_len, seq_len))
    return F.band_part(mask, num_lower=None, num_upper=0, exclude=True)


class GPT2MLP(Module):  # type: ignore[type-arg]
    """`c_proj(gelu_tanh(c_fc(x)))`."""

    def __init__(self, config: GPT2Config) -> None:
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=True)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class GPT2Attention(Module):  # type: ignore[type-arg]
    """Causal multi-head self-attention over `[batch, seq, n_embd]`."""

    def __init__(self, config: GPT2Config) -> None:
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = Linear(self.n_embd, 3 * self.n_embd, bias=True)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=True)

    def _split_heads(self, t: Tensor) -> Tensor:
        # [B, S, E] -> [B, H, S, D]
        shape = [*t.shape[:-1], self.n_head, self.head_dim]
        return t.reshape(shape).transpose(-3, -2)

    def _merge_heads(self, t: Tensor) -> Tensor:
        # [B, H, S, D] -> [B, S, E]
        t = t.transpose(-3, -2)
        return t.reshape([*t.shape[:-2], self.n_embd])

    def forward(self, x: Tensor) -> Tensor:
        e = self.n_embd
        q, k, v = F.split(self.c_attn(x), [e, e, e], axis=-1)
        q, k, v = (
            self._split_heads(q),
            self._split_heads(k),
            self._split_heads(v),
        )

        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        scores = scores + causal_mask(
            q.shape[-2], dtype=q.dtype, device=q.device
        )
        out = F.softmax(scores) @ v
        return self.c_proj(self._merge_heads(out))


class GPT2Block(Module):  # type: ignore[type-arg]
    """Pre-norm transformer block."""

    def __init__(self, config: GPT2Config) -> None:
        self.ln_1 = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config)
        self.ln_2 = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = GPT2MLP(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))
