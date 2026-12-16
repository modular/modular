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
"""Checks for exercise 4: each module against a numpy reference."""

from collections.abc import Callable, Mapping

import max.functional as F
import numpy as np
import pytest
from common import (
    gelu_tanh_reference,
    layer_norm_reference,
    load_impl,
    xavier_fp16,
)
from max.driver import CPU, Accelerator
from max.dtype import DType
from max.nn import Module
from max.tensor.tensor import (
    Tensor,
    TensorType,
    default_device,
    default_dtype,
)

ex4 = load_impl("ex4_transformer_block")
CONFIG = ex4.GPT2Config()

State = Mapping[str, np.ndarray]


def _linear(x: np.ndarray, state: State, name: str) -> np.ndarray:
    return x @ state[f"{name}.weight"].T + state[f"{name}.bias"]


def mlp_reference(x: np.ndarray, state: State) -> np.ndarray:
    return _linear(
        gelu_tanh_reference(_linear(x, state, "c_fc")), state, "c_proj"
    )


def attention_reference(x: np.ndarray, state: State) -> np.ndarray:
    b, s, e = x.shape
    h = CONFIG.n_head
    d = e // h

    def heads(t: np.ndarray) -> np.ndarray:
        return t.reshape(b, s, h, d).transpose(0, 2, 1, 3)

    q, k, v = map(heads, np.split(_linear(x, state, "c_attn"), 3, axis=-1))
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d)
    scores += np.triu(np.full((s, s), -np.inf, dtype=np.float32), k=1)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    out = (probs @ v).transpose(0, 2, 1, 3).reshape(b, s, e)
    return _linear(out, state, "c_proj")


def block_reference(x: np.ndarray, state: State) -> np.ndarray:
    def sub(prefix: str) -> dict[str, np.ndarray]:
        return {
            k[len(prefix) :]: v
            for k, v in state.items()
            if k.startswith(prefix)
        }

    eps = CONFIG.layer_norm_epsilon
    h = layer_norm_reference(x, state["ln_1.weight"], state["ln_1.bias"], eps)
    x = x + attention_reference(h, sub("attn."))
    h = layer_norm_reference(x, state["ln_2.weight"], state["ln_2.bias"], eps)
    return x + mlp_reference(h, sub("mlp."))


def _random_state(
    module: Module, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    # Near-trained magnitudes: gamma around 1, small biases; unit-variance
    # weights would saturate fp16 (see `xavier_fp16`).
    state = {}
    for name, param in module.parameters:
        shape = tuple(int(d) for d in param.shape)
        if name.endswith("bias"):
            state[name] = (0.1 * rng.standard_normal(shape)).astype(np.float16)
        elif len(shape) == 1:  # LayerNorm gamma
            state[name] = (1 + 0.1 * rng.standard_normal(shape)).astype(
                np.float16
            )
        else:
            state[name] = xavier_fp16(rng, shape)
    return state


@pytest.mark.parametrize(
    "factory,reference",
    [
        pytest.param(ex4.GPT2MLP, mlp_reference, id="mlp"),
        pytest.param(ex4.GPT2Attention, attention_reference, id="attention"),
        pytest.param(ex4.GPT2Block, block_reference, id="block"),
    ],
)
def test_module(
    factory: Callable[[object], Module],
    reference: Callable[[np.ndarray, State], np.ndarray],
) -> None:
    dev = Accelerator(0)
    rng = np.random.default_rng(0)

    # F.lazy() keeps construction symbolic, so the only graph built is the one
    # compile() makes, which carries the dragonfly kernel library.
    with F.lazy(), default_device(dev), default_dtype(DType.float16):
        module = factory(CONFIG)
        state = _random_state(module, rng)
        module.load_state_dict(state)
        module.to(dev)

    compiled = module.compile(
        TensorType(
            DType.float16, ("batch", "seq_len", CONFIG.n_embd), device=dev
        ),
    )

    state32 = {k: v.astype(np.float32) for k, v in state.items()}
    for seq_len in (5, 16):
        x = rng.standard_normal((1, seq_len, CONFIG.n_embd)).astype(np.float16)
        out = np.from_dlpack(compiled(Tensor.from_dlpack(x).to(dev)).to(CPU()))
        assert out.shape == x.shape
        assert np.isfinite(out).all(), "non-finite output"
        expected = reference(x.astype(np.float32), state32)
        # Loose: fp16 end to end through a full block, and attention
        # accumulates the error.
        np.testing.assert_allclose(out, expected, rtol=5e-2, atol=1e-1)
