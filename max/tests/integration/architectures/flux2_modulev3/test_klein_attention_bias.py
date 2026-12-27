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
"""CPU tests for the FLUX.2-Klein text encoder's attention bias."""

from __future__ import annotations

import numpy as np
import pytest
from max.pipelines.architectures.flux2_modulev3.flux2_klein_executor import (
    Flux2KleinExecutor,
)


def test_bias_is_causal_without_a_mask() -> None:
    tokens = np.arange(4, dtype=np.int64)
    bias = np.from_dlpack(
        Flux2KleinExecutor._build_attention_bias(None, tokens)
    )
    assert bias.shape == (1, 1, 4, 4)
    assert bias.dtype == np.float32
    visible = bias[0, 0] == 0
    np.testing.assert_array_equal(visible, np.tril(np.ones((4, 4), dtype=bool)))


def test_bias_hides_padding_columns() -> None:
    tokens = np.arange(4, dtype=np.int64)
    mask = np.array([True, True, True, False])
    bias = np.from_dlpack(
        Flux2KleinExecutor._build_attention_bias(mask, tokens)
    )
    visible = bias[0, 0] == 0
    expected = np.tril(np.ones((4, 4), dtype=bool))
    expected[:, 3] = False
    np.testing.assert_array_equal(visible, expected)


def test_bias_rejects_a_mask_of_another_length() -> None:
    tokens = np.arange(4, dtype=np.int64)
    with pytest.raises(ValueError, match="token length 4"):
        Flux2KleinExecutor._build_attention_bias(np.ones(3, dtype=bool), tokens)
