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
"""Tests the ModuleV3 Laguna RoPE tables against the transformers reference.

The reference is the pinned transformers' own ``laguna`` rotary embedding,
driven from the committed ``testdata/s21_config.json`` -- not a hand port,
which would only prove the port and the architecture agree. The full-attention
table is where a value check matters: YaRN over a partial rotary dim, widened
with identity pairs. A wrong theta, YaRN ramp, attention factor or partial
rotary split moves the real lanes; the identity check alone catches none of
it.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import torch
from max.driver import CPU
from max.nn import Module
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.pipelines.architectures.hf_config_shims import LagunaHFConfig
from max.pipelines.architectures.laguna_modulev3.laguna import build_rope
from max.pipelines.architectures.laguna_modulev3.layers.rotary_embedding import (
    LagunaYarnPartialRotaryEmbedding,
)
from max.pipelines.architectures.laguna_modulev3.model_config import (
    read_layer_schedule,
)
from max.tensor import Tensor
from transformers.models.laguna.configuration_laguna import (
    LagunaConfig as HFLagunaConfig,
)
from transformers.models.laguna.modeling_laguna import (
    LagunaRotaryEmbedding as HFLagunaRotaryEmbedding,
)

TESTDATA = Path(__file__).parent / "testdata"
HEAD_DIM = 128
MAX_SEQ_LEN = 64


class _V3Table(Module[[], Tensor]):
    def __init__(self, rope: RotaryEmbedding) -> None:
        self.rope = rope

    def forward(self) -> Tensor:
        return self.rope.freqs_cis


def _config(layer_type: str) -> tuple[Any, dict[str, Any]]:
    with (TESTDATA / "s21_config.json").open() as f:
        hf_config = LagunaHFConfig(**json.load(f))
    schedule = read_layer_schedule(hf_config)
    params = (
        schedule.full_rope
        if layer_type == "full_attention"
        else schedule.sliding_rope
    )
    assert params is not None
    config = Mock(
        hidden_size=hf_config.hidden_size,
        num_attention_heads=hf_config.num_attention_heads,
        max_seq_len=MAX_SEQ_LEN,
    )
    return config, dict(params)


@functools.cache
def _v3_table(layer_type: str) -> tuple[RotaryEmbedding, np.ndarray]:
    config, params = _config(layer_type)
    rope = build_rope(config, params, HEAD_DIM, CPU())
    # Compile the table as one graph, matching production model compilation,
    # instead of realizing each float64 op eagerly via fallback compiles.
    table = _V3Table(rope).compile()().to_numpy()
    return rope, table


def _hf_table(layer_type: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns the reference cos/sin at positions ``[0, MAX_SEQ_LEN)``."""
    with (TESTDATA / "s21_config.json").open() as f:
        hf_config = HFLagunaConfig(**json.load(f))
    rotary = HFLagunaRotaryEmbedding(hf_config)
    positions = torch.arange(MAX_SEQ_LEN, dtype=torch.long)[None, :]
    activations = torch.zeros(
        (1, 1, MAX_SEQ_LEN, HEAD_DIM), dtype=torch.float32
    )
    cos, sin = rotary(activations, positions, layer_type=layer_type)
    return cos[0].float().numpy(), sin[0].float().numpy()


def test_full_attention_table_matches_the_reference() -> None:
    rope, table = _v3_table("full_attention")
    assert isinstance(rope, LagunaYarnPartialRotaryEmbedding)
    assert rope.rope_dim == HEAD_DIM // 2

    table = table.reshape(MAX_SEQ_LEN, HEAD_DIM // 2, 2)
    cos, sin = _hf_table("full_attention")
    real = rope.rope_dim // 2
    np.testing.assert_allclose(
        table[:MAX_SEQ_LEN, :real, 0], cos[:MAX_SEQ_LEN, :real], atol=1e-4
    )
    np.testing.assert_allclose(
        table[:MAX_SEQ_LEN, :real, 1], sin[:MAX_SEQ_LEN, :real], atol=1e-4
    )


def test_full_attention_table_is_partial_rotary_yarn() -> None:
    rope, table = _v3_table("full_attention")
    assert isinstance(rope, LagunaYarnPartialRotaryEmbedding)
    assert rope.rope_dim == HEAD_DIM // 2

    # The pass-through lanes hold identity pairs at every position.
    table = table.reshape(MAX_SEQ_LEN, HEAD_DIM // 2, 2)
    passed = table[:, rope.rope_dim // 2 :, :]
    np.testing.assert_array_equal(passed[..., 0], 1.0)
    np.testing.assert_array_equal(passed[..., 1], 0.0)


def test_sliding_table_matches_the_reference() -> None:
    _, table = _v3_table("sliding_attention")
    # The plain table spans 2 * max_seq_len positions, so the first
    # max_seq_len rows are what a sliding layer reads.
    cos, sin = _hf_table("sliding_attention")
    np.testing.assert_allclose(
        table[:MAX_SEQ_LEN, 0::2], cos[:MAX_SEQ_LEN, : HEAD_DIM // 2], atol=1e-4
    )
    np.testing.assert_allclose(
        table[:MAX_SEQ_LEN, 1::2], sin[:MAX_SEQ_LEN, : HEAD_DIM // 2], atol=1e-4
    )
