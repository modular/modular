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
"""Reference solution for exercise 5."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import max.functional as F
import numpy as np
from max.driver import CPU, Device
from max.dtype import DType
from max.nn import Embedding, LayerNorm, Linear, Module, Sequential
from max.tensor.tensor import (
    Tensor,
    TensorType,
    default_device,
    default_dtype,
)

from .ex4_transformer_block import GPT2Block, GPT2Config

# Hugging Face stores these as `Conv1D` weights, `[in, out]`; `Linear` wants
# `[out, in]`.
_CONV1D_SUFFIXES = (
    ".attn.c_attn.weight",
    ".attn.c_proj.weight",
    ".mlp.c_fc.weight",
    ".mlp.c_proj.weight",
)


class GPT2(Module):  # type: ignore[type-arg]
    """Token ids `[batch, seq]` (int64) to logits `[batch, seq, vocab]`."""

    def __init__(self, config: GPT2Config) -> None:
        self.wte = Embedding(config.vocab_size, dim=config.n_embd)
        self.wpe = Embedding(config.n_positions, dim=config.n_embd)
        self.h = Sequential(*(GPT2Block(config) for _ in range(config.n_layer)))
        self.ln_f = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, input_ids: Tensor) -> Tensor:
        _, seq_len = input_ids.shape
        positions = Tensor.arange(
            seq_len, dtype=input_ids.dtype, device=input_ids.device
        )
        x = self.wte(input_ids) + self.wpe(positions)
        return self.lm_head(self.ln_f(self.h(x)))


def adapt_hf_weights(
    hf_state: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Converts a Hugging Face GPT-2 state dict into this module's."""
    state = {
        name: np.ascontiguousarray(w.T)
        if name.endswith(_CONV1D_SUFFIXES)
        else w
        for name, w in hf_state.items()
    }
    # GPT-2 ties the output projection to the token embedding.
    state["lm_head.weight"] = hf_state["wte.weight"]
    return state


def build_gpt2(
    config: GPT2Config, device: Device, weights: Mapping[str, np.ndarray]
) -> GPT2:
    """Constructs GPT-2 for `device` in fp16 and loads `weights` into it."""
    with F.lazy(), default_device(device), default_dtype(DType.float16):
        model = GPT2(config)
    model.load_state_dict(weights)
    model.to(device)
    return model


def compile_gpt2(model: GPT2, device: Device) -> Callable[[Tensor], Tensor]:
    """Compiles `model` for any batch size and sequence length."""
    return model.compile(
        TensorType(DType.int64, ("batch", "seq_len"), device=device),
    )


def generate(
    compiled: Callable[[Tensor], Tensor],
    device: Device,
    prompt: list[int],
    num_tokens: int,
) -> list[int]:
    """Greedily decodes `num_tokens` tokens after `prompt`."""
    tokens = np.array([prompt], dtype=np.int64)
    generated: list[int] = []
    for _ in range(num_tokens):
        logits = compiled(Tensor.from_dlpack(tokens).to(device))
        next_token = int(np.argmax(np.from_dlpack(logits.to(CPU()))[0, -1]))
        generated.append(next_token)
        tokens = np.concatenate([tokens, [[next_token]]], axis=1)
    return generated
