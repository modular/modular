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
"""The per-row verify rows, against a numpy reference on CPU.

Row r's slot t reads merged row ``end_r - (k_r + 1) + min(t, k_r)``;
slots past ``k_r`` repeat the row's last real row.
"""

from __future__ import annotations

import numpy as np
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.pipelines.speculative.draft_prefix import verify_rows
from max.tensor import Tensor, compilation
from max.tensor.sharding import TensorLayout

_K = 5
_PROMPT_LENGTHS = (1, 4, 1)
_VERIFY_LENGTHS = (5, 0, 2)
_HIDDEN = 8


def _staged_with_lengths() -> compilation.CompiledCallable[
    [Tensor, Tensor, Tensor, Tensor], Tensor
]:
    def gather(
        h: Tensor,
        input_row_offsets: Tensor,
        verify_lengths: Tensor,
        return_n_logits: Tensor,
    ) -> Tensor:
        rows = verify_rows(
            input_row_offsets, return_n_logits, lengths=verify_lengths
        )
        return F.gather(h, rows, axis=0)

    return compilation.compile(gather)(
        TensorLayout(DType.float32, ["rows", _HIDDEN], CPU()),
        TensorLayout(DType.uint32, [len(_PROMPT_LENGTHS) + 1], CPU()),
        TensorLayout(DType.int32, [len(_PROMPT_LENGTHS)], CPU()),
        TensorLayout(DType.int64, [1], CPU()),
    )


def _fixture() -> tuple[np.ndarray, np.ndarray]:
    """Returns the merged window's offsets and a row-id-valued ``h``."""
    # The merged window holds each request's prompt plus its K drafts.
    offsets = np.cumsum(
        np.concatenate(([0], np.array(_PROMPT_LENGTHS, dtype=np.int64) + _K))
    )
    total_rows = int(offsets[-1])
    h = np.repeat(np.arange(total_rows, dtype=np.float32), _HIDDEN).reshape(
        total_rows, _HIDDEN
    )
    return offsets, h


def test_prefix_rows_match_the_reference() -> None:
    run = _staged_with_lengths()

    offsets, h = _fixture()
    lengths = np.array(_VERIFY_LENGTHS, dtype=np.int64)

    rows = run(
        Tensor.from_dlpack(h),
        Tensor.from_dlpack(offsets.astype(np.uint32)),
        Tensor.from_dlpack(lengths.astype(np.int32)),
        Tensor.from_dlpack(np.array([_K + 1], dtype=np.int64)),
    ).to_numpy()

    n = _K + 1
    ends = offsets[1:]
    t = np.arange(n)
    expected = (
        ends[:, None]
        - (lengths[:, None] + 1)
        + np.minimum(t[None, :], lengths[:, None])
    )
    assert rows.shape == (len(_PROMPT_LENGTHS) * n, _HIDDEN)
    np.testing.assert_array_equal(
        rows[:, 0].reshape(len(_PROMPT_LENGTHS), n), expected
    )
