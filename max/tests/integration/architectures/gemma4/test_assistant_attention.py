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
"""The dtype of the Gemma 4 assistant attention weights."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from max.dtype import DType
from max.graph import DeviceRef
from max.pipelines.architectures.gemma4_assistant.gemma4_assistant import (
    Gemma4AssistantAttention,
)


@pytest.mark.parametrize("dtype", [DType.bfloat16, DType.float16])
def test_every_weight_takes_the_assistant_dtype(dtype: DType) -> None:
    attention = Gemma4AssistantAttention(
        # Only the forward pass reads these two.
        rope=MagicMock(),
        kv_params=MagicMock(),
        num_attention_heads=2,
        hidden_size=16,
        head_dim=8,
        target_layer_idx_in_cache=0,
        is_sliding=True,
        dtype=dtype,
        devices=[DeviceRef.CPU()],
    )
    weights = attention.raw_state_dict()
    assert sorted(weights) == [
        "o_proj.weight",
        "q_norm.weight",
        "q_proj.weight",
    ]
    assert {name: w.dtype for name, w in weights.items()} == dict.fromkeys(
        weights, dtype
    )
