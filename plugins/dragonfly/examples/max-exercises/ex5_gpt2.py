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
"""Exercise 5: GPT-2 end to end. Instructions: ex5_gpt2.md.

Run: ./bazelw test //plugins/dragonfly/examples/max-exercises:test_ex5_gpt2

Builds on your exercise 4 block.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import max.functional as F
import numpy as np
from ex4_transformer_block import GPT2Block, GPT2Config
from max.driver import CPU, Device
from max.dtype import DType
from max.nn import Embedding, LayerNorm, Linear, Module, Sequential
from max.tensor.tensor import (
    Tensor,
    TensorType,
    default_device,
    default_dtype,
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
        # TODO(ex5.1): token + position embeddings -> blocks -> ln_f -> lm_head.
        raise NotImplementedError("ex5.1: GPT2.forward")


def adapt_hf_weights(
    hf_state: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Converts a Hugging Face GPT-2 state dict (see `common.load_gpt2_bin`)
    into this module's state dict."""
    # TODO(ex5.2)
    raise NotImplementedError("ex5.2: adapt_hf_weights")


def build_gpt2(
    config: GPT2Config, device: Device, weights: Mapping[str, np.ndarray]
) -> GPT2:
    """Constructs GPT-2 for `device` in fp16 and loads `weights` into it."""
    # TODO(ex5.3)
    raise NotImplementedError("ex5.3: build_gpt2")


def compile_gpt2(model: GPT2, device: Device) -> Callable[[Tensor], Tensor]:
    """Compiles `model` for any batch size and sequence length."""
    # TODO(ex5.4)
    raise NotImplementedError("ex5.4: compile_gpt2")


def generate(
    compiled: Callable[[Tensor], Tensor],
    device: Device,
    prompt: list[int],
    num_tokens: int,
) -> list[int]:
    """Greedily decodes `num_tokens` tokens after `prompt`; returns only the
    new tokens."""
    # TODO(ex5.5)
    raise NotImplementedError("ex5.5: generate")


# Unused until you fill in the TODOs; listed so the imports you need are here.
_ = (F, CPU, DType, TensorType, default_device, default_dtype)
