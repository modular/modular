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
"""Exercise 4: a GPT-2 block as modules. Instructions: ex4_transformer_block.md.

Run: ./bazelw test //plugins/dragonfly/examples/max-exercises:test_ex4_transformer_block

The attribute names in each `__init__` are the weight names exercise 5 loads,
so keep them.
"""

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
        # TODO(ex4.1)
        raise NotImplementedError("ex4.1: GPT2MLP.forward")


class GPT2Attention(Module):  # type: ignore[type-arg]
    """Causal multi-head self-attention over `[batch, seq, n_embd]`."""

    def __init__(self, config: GPT2Config) -> None:
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        # Q, K, and V projections fused into one matmul: [..., 3 * n_embd].
        self.c_attn = Linear(self.n_embd, 3 * self.n_embd, bias=True)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        # TODO(ex4.2): c_attn -> split Q/K/V -> split heads ->
        # softmax(Q @ K^T / sqrt(head_dim) + causal_mask) @ V -> merge heads ->
        # c_proj.
        raise NotImplementedError("ex4.2: GPT2Attention.forward")


class GPT2Block(Module):  # type: ignore[type-arg]
    """Pre-norm transformer block."""

    def __init__(self, config: GPT2Config) -> None:
        self.ln_1 = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config)
        self.ln_2 = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = GPT2MLP(config)

    def forward(self, x: Tensor) -> Tensor:
        # TODO(ex4.3): x + attn(ln_1(x)), then + mlp(ln_2(.)).
        raise NotImplementedError("ex4.3: GPT2Block.forward")


# Unused until you fill in the TODOs; listed so the imports you need are here.
_ = math
