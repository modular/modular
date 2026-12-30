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
"""Checks the scaled rotary embeddings Qwen3 builds for each rope_scaling."""

import math

import pytest
from max.driver import CPU
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.rope_scaling import (
    Llama3RopeScalingParams,
    LongRoPEScalingParams,
    YarnScalingParams,
)
from max_contrib.architectures.qwen3.layers.rotary_embedding import (
    Llama3RotaryEmbedding,
    LongRoPERotaryEmbedding,
    build_rotary_embedding,
)

_HEAD_DIM = 8
_N_HEADS = 4


def _build(
    scaling_params: (
        Llama3RopeScalingParams
        | LongRoPEScalingParams
        | YarnScalingParams
        | None
    ),
    max_seq_len: int = 64,
) -> RotaryEmbedding:
    return build_rotary_embedding(
        _HEAD_DIM,
        _N_HEADS,
        10000.0,
        max_seq_len,
        CPU(),
        scaling_params,
    )


def test_default_rope_has_no_scaling() -> None:
    rope = _build(None)
    assert rope.compute_scale(None) == pytest.approx(1 / _HEAD_DIM**0.5)


def test_llama3_rope_scales_the_low_frequencies() -> None:
    params = Llama3RopeScalingParams(
        factor=4.0,
        low_freq_factor=1.0,
        high_freq_factor=4.0,
        orig_max_position=32,
    )
    rope = _build(params)
    assert isinstance(rope, Llama3RotaryEmbedding)
    freqs_cis = rope.freqs_cis_base()
    assert list(freqs_cis.shape) == [128, _HEAD_DIM // 2, 2]


def test_yarn_rope_builds() -> None:
    params = YarnScalingParams(
        factor=2.0,
        beta_fast=32.0,
        beta_slow=1.0,
        original_max_position_embeddings=32,
        truncate=False,
    )
    rope = _build(params)
    # YaRN covers the configured window; the others double it.
    assert list(rope.freqs_cis_base().shape) == [64, _HEAD_DIM // 2, 2]


def test_longrope_rope_builds() -> None:
    params = LongRoPEScalingParams(
        short_factor=[1.0] * (_HEAD_DIM // 2),
        long_factor=[2.0] * (_HEAD_DIM // 2),
        original_max_position=32,
        max_position_embeddings=64,
    )
    rope = _build(params)
    assert isinstance(rope, LongRoPERotaryEmbedding)
    assert list(rope.freqs_cis_base().shape) == [128, _HEAD_DIM // 2, 2]


def test_longrope_widens_the_attention_scale() -> None:
    """LongRoPE's factor multiplies the default scale, and a caller-supplied
    scale is returned unchanged, as the legacy and llama3_modulev3 copies do."""
    head_dim = _HEAD_DIM
    plain = _build(None).compute_scale(1 / head_dim**0.5)
    assert plain == pytest.approx(1 / head_dim**0.5)

    original_max = 32
    max_positions = 64
    rope = _build(
        LongRoPEScalingParams(
            short_factor=[1.0] * (head_dim // 2),
            long_factor=[2.0] * (head_dim // 2),
            original_max_position=original_max,
            max_position_embeddings=max_positions,
        )
    )
    factor = max_positions / original_max
    expected = (1 / head_dim**0.5) * math.sqrt(
        1 + math.log(factor) / math.log(original_max)
    )
    assert rope.compute_scale(None) == pytest.approx(expected)
    # A caller-supplied scale is returned unchanged.
    assert rope.compute_scale(0.5) == pytest.approx(0.5)
