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
"""Checks which verify steps take the chunked long-row branch."""

from __future__ import annotations

import numpy as np
from max import functional as F
from max.dtype import DType
from max.pipelines.architectures.qwen3_5_modulev3.layers import gated_deltanet
from max.tensor import Tensor

NUM_DRAFTS = 3


def _long_row_branch(lengths: list[int], chunk: bool | None) -> bool:
    tokens = Tensor.from_dlpack(np.zeros((sum(lengths), 1), dtype=np.float32))
    offsets = Tensor.from_dlpack(np.zeros(len(lengths) + 1, dtype=np.uint32))
    verify_width = Tensor.from_dlpack(np.zeros(NUM_DRAFTS, dtype=np.int64))
    total = F.shape_to_tensor(tokens.shape)[0]
    batch = F.shape_to_tensor(offsets.shape)[0] - 1
    prefill_case = gated_deltanet._prefill_case(verify_width, total > batch)
    flag = None if chunk is None else Tensor.from_dlpack(np.array(chunk))
    predicate = gated_deltanet._mixed_case_predicate(
        verify_width, prefill_case, total, batch, flag
    )
    assert predicate.dtype == DType.bool
    return bool(np.from_dlpack(predicate))


def test_a_ragged_step_with_a_long_row_takes_the_branch() -> None:
    """Narrow decode rows offset a prompt row, under or exactly at B*(K+1)."""
    lengths = [NUM_DRAFTS + 2, NUM_DRAFTS - 1, NUM_DRAFTS - 1]
    assert sum(lengths) < len(lengths) * (NUM_DRAFTS + 1)
    assert _long_row_branch(lengths, chunk=True)
    assert _long_row_branch([NUM_DRAFTS + 3, 2, NUM_DRAFTS + 1], True)


def test_a_narrowed_decode_step_stays_on_the_ring() -> None:
    """Without prompt tokens no row is long, whatever the widths."""
    assert not _long_row_branch([NUM_DRAFTS + 1, 2, 2], chunk=False)


def test_the_token_count_misses_that_long_row() -> None:
    """Documents why a ragged graph cannot use the count."""
    lengths = [NUM_DRAFTS + 2, NUM_DRAFTS - 1, NUM_DRAFTS - 1]
    assert not _long_row_branch(lengths, chunk=None)


def test_a_full_window_step_keeps_the_count_rule() -> None:
    """Without ragged rows the predicate is main's, unchanged."""
    window = NUM_DRAFTS + 1
    assert not _long_row_branch([window] * 3, chunk=None)
    assert _long_row_branch([window + 2, window, window], chunk=None)
