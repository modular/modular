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
"""Checks for exercise 5: GPT-2 small greedy decode on dragonfly."""

import time

import max.functional as F
import numpy as np
import pytest
from common import (
    EXPECTED_GREEDY_TOKENS,
    PROMPT_TOKENS,
    gpt2_bin_path,
    load_gpt2_bin,
    load_impl,
)
from max.driver import Accelerator
from max.dtype import DType
from max.tensor import Tensor, default_device, default_dtype

ex5 = load_impl("ex5_gpt2")
ex4 = load_impl("ex4_transformer_block")


@pytest.fixture(scope="module")
def hf_state() -> dict[str, np.ndarray]:
    return load_gpt2_bin(gpt2_bin_path())


def test_adapt_hf_weights(hf_state: dict[str, np.ndarray]) -> None:
    state = ex5.adapt_hf_weights(hf_state)

    with F.lazy(), default_device(Accelerator(0)), default_dtype(DType.float16):
        model = ex5.GPT2(ex4.GPT2Config())
    expected = {
        name: tuple(int(d) for d in p.shape) for name, p in model.parameters
    }
    assert set(state) == set(expected), (
        f"missing: {sorted(set(expected) - set(state))[:5]}, "
        f"unexpected: {sorted(set(state) - set(expected))[:5]}"
    )
    for name, shape in expected.items():
        assert state[name].shape == shape, (
            f"{name}: {state[name].shape} != {shape}"
        )
    np.testing.assert_array_equal(
        state["h.0.attn.c_attn.weight"], hf_state["h.0.attn.c_attn.weight"].T
    )
    np.testing.assert_array_equal(
        state["lm_head.weight"], hf_state["wte.weight"]
    )


def test_greedy_decode(hf_state: dict[str, np.ndarray]) -> None:
    dev = Accelerator(0)
    model = ex5.build_gpt2(
        ex4.GPT2Config(), dev, ex5.adapt_hf_weights(hf_state)
    )

    start = time.perf_counter()
    compiled = ex5.compile_gpt2(model, dev)
    compile_ms = (time.perf_counter() - start) * 1e3

    # Untimed warmup: the first call loads every kernel onto the device.
    compiled(
        Tensor.from_dlpack(np.array([PROMPT_TOKENS], dtype=np.int64)).to(dev)
    )

    num_tokens = len(EXPECTED_GREEDY_TOKENS)
    start = time.perf_counter()
    generated = ex5.generate(compiled, dev, PROMPT_TOKENS, num_tokens)
    gen_ms = (time.perf_counter() - start) * 1e3

    print(f"\ncompile: {compile_ms / 1e3:.1f} s")
    print(f"generate: {gen_ms:.0f} ms for {num_tokens} tokens")
    print(f"tokens: {generated}")
    assert generated == EXPECTED_GREEDY_TOKENS
