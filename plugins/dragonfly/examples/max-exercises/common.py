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
"""Helpers shared by the MAX-on-dragonfly exercises and their tests."""

from __future__ import annotations

import importlib
import math
import os
import struct
from pathlib import Path
from types import ModuleType

import numpy as np
from max.driver import Buffer
from max.engine import Model

# "The capital of France is" in GPT-2 BPE tokens, and the 20-token greedy
# completion the fp16 torch reference produces for GPT-2 small.
PROMPT_TOKENS = [464, 3139, 286, 4881, 318]
EXPECTED_GREEDY_TOKENS = [
    262, 3139, 286, 262, 4141, 2066, 11, 290, 262, 3139,
    286, 262, 4141, 2066, 318, 262, 3139, 286, 262, 4141,
]  # fmt: skip


def load_impl(name: str) -> ModuleType:
    """Imports exercise module `name`, or its reference solution when
    `MAX_EXERCISES_SOLUTIONS` is set."""
    if os.environ.get("MAX_EXERCISES_SOLUTIONS"):
        return importlib.import_module(f"solutions.{name}")
    return importlib.import_module(name)


def run_model(model: Model, *inputs: np.ndarray) -> list[np.ndarray]:
    """Copies `inputs` to the model's input devices, runs, and returns numpy."""
    buffers = [
        Buffer.from_numpy(x).to(dev)
        for x, dev in zip(inputs, model.input_devices, strict=True)
    ]
    return [out.to_numpy() for out in model.execute(*buffers)]


def gelu_tanh_reference(x: np.ndarray) -> np.ndarray:
    """GELU with the tanh approximation, computed in fp32."""
    x32 = x.astype(np.float32)
    inner = np.sqrt(2.0 / np.pi) * (x32 + 0.044715 * x32**3)
    return 0.5 * x32 * (1.0 + np.tanh(inner))


def layer_norm_reference(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """LayerNorm over the last axis, computed in fp32."""
    x32 = x.astype(np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = x32.var(axis=-1, keepdims=True)
    return (x32 - mean) / np.sqrt(var + eps) * gamma.astype(
        np.float32
    ) + beta.astype(np.float32)


def xavier_fp16(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Random fp16 weights scaled by 1/sqrt(fan_in) for rank-2 shapes.

    Unit-variance weights saturate softmax and blow up fp16 activations; this
    keeps every layer's output near unit scale.
    """
    w = rng.standard_normal(shape).astype(np.float32)
    if len(shape) == 2:
        w /= math.sqrt(shape[1])
    return w.astype(np.float16)


def load_gpt2_bin(path: Path) -> dict[str, np.ndarray]:
    """Reads the fp16 GPT-2 export into a Hugging Face-style state dict.

    Keys and layouts match `transformers.GPT2Model.state_dict()`: `wte.weight`,
    `wpe.weight`, `h.{i}.ln_1.weight`, `h.{i}.attn.c_attn.weight`, ...,
    `ln_f.bias`. The attention and MLP projections are Hugging Face `Conv1D`
    weights, stored `[in_features, out_features]`. There is no `lm_head`; GPT-2
    ties it to `wte`.

    File layout: five int32s (`n_embd, n_layer, n_head, vocab_size,
    n_positions`), then the fp16 tensors in the order read below.
    """
    state: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        n_embd, n_layer, _n_head, vocab_size, n_positions = struct.unpack(
            "iiiii", f.read(20)
        )
        inner = 4 * n_embd

        def read(*shape: int) -> np.ndarray:
            count = math.prod(shape)
            data = np.frombuffer(f.read(count * 2), dtype=np.float16)
            return data.reshape(shape).copy()

        state["wte.weight"] = read(vocab_size, n_embd)
        state["wpe.weight"] = read(n_positions, n_embd)
        for i in range(n_layer):
            p = f"h.{i}"
            state[f"{p}.ln_1.weight"] = read(n_embd)
            state[f"{p}.ln_1.bias"] = read(n_embd)
            state[f"{p}.attn.c_attn.weight"] = read(n_embd, 3 * n_embd)
            state[f"{p}.attn.c_attn.bias"] = read(3 * n_embd)
            state[f"{p}.attn.c_proj.weight"] = read(n_embd, n_embd)
            state[f"{p}.attn.c_proj.bias"] = read(n_embd)
            state[f"{p}.ln_2.weight"] = read(n_embd)
            state[f"{p}.ln_2.bias"] = read(n_embd)
            state[f"{p}.mlp.c_fc.weight"] = read(n_embd, inner)
            state[f"{p}.mlp.c_fc.bias"] = read(inner)
            state[f"{p}.mlp.c_proj.weight"] = read(inner, n_embd)
            state[f"{p}.mlp.c_proj.bias"] = read(n_embd)
        state["ln_f.weight"] = read(n_embd)
        state["ln_f.bias"] = read(n_embd)
    return state


def gpt2_bin_path() -> Path:
    """Location of the GPT-2 small fp16 export (pinned by the Bazel target)."""
    path = os.environ.get("GPT2_BIN_PATH")
    if not path:
        raise RuntimeError(
            "GPT2_BIN_PATH is unset; run through the Bazel target, which pins "
            "it to @gpt2-weights-fp16"
        )
    return Path(path)
