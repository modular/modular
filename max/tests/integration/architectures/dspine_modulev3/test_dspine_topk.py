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
"""Checks the draft head's whole-row top-k against the staged contract.

The staged path chunks a 248k-wide row into tie-span stages, one warp
kernel per row-chunk. The whole-row op selects in one block-level
kernel. Both must pick the same ids: descending score, ties to the
lower id, NaN scores below every finite score. The op is GPU-only, so
these tests run on a GPU.
"""

import numpy as np
import torch
from max.driver import CPU, Accelerator
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.pipelines.architectures.dspine_modulev3.ops import topk_row_ids
from max.pipelines.architectures.dspine_modulev3.selection import candidate_ids
from max.tensor import Tensor

ROWS = 8
ROWS_SERVED = 256
VOCAB = 248320
K = 16
DRAFTS = 2
SLOTS = 3


def _logits_with_planted_ties(
    rng: np.random.Generator, rows: int
) -> np.ndarray:
    """Returns fp32 scores with ties inside and across tie-span stages.

    The tie at ids 5 and 1945 lands in different chunks of the staged
    path, so a selection that reorders ties picks the wrong id.
    """
    logits = rng.standard_normal((rows, VOCAB)).astype(np.float32)
    logits[:, 5] = 30.0
    logits[:, 1945] = 30.0
    logits[:, 3880] = 29.5
    logits[:, VOCAB - 1] = 29.0
    return logits


class _TopkRowIds(Module[..., Tensor]):
    def __init__(self, k: int) -> None:
        self.k = k

    def forward(self, logits: Tensor) -> Tensor:
        return topk_row_ids(logits, self.k)


class _CandidateIds(Module[..., Tensor]):
    def __init__(self, k: int) -> None:
        self.k = k

    def forward(self, logits: Tensor) -> Tensor:
        return candidate_ids(logits, self.k)


def _ids(logits: torch.Tensor, dtype: DType, device: DeviceRef) -> np.ndarray:
    run = _TopkRowIds(K).compile(TensorType(dtype, ["rows", VOCAB], device))
    out = run(Tensor.from_dlpack(logits).to(device.to_device()))
    return np.from_dlpack(out.to(CPU()))


def _expected_descending(row: np.ndarray) -> np.ndarray:
    """The op's contract: descending score, ties to the lower id."""
    order = np.argsort(-row, kind="stable")
    return order[:K]


def _expected_ascending(row: np.ndarray) -> np.ndarray:
    """The staged contract: the top-k ids sorted ascending."""
    return np.sort(_expected_descending(row))


def test_topk_row_ids_pick_planted_ties_on_gpu() -> None:
    """The GPU kernel picks the planted ties with the staged order.

    The 256-row case fills the GPU, so the served dispatch instantiation
    runs, not just the under-filled branch. Bfloat16 scores rank as their
    float32 copies, and their rounding adds ties among the normal scores.
    """
    device = DeviceRef.from_device(Accelerator())
    for dtype, torch_dtype in (
        (DType.float32, torch.float32),
        (DType.bfloat16, torch.bfloat16),
    ):
        for rows in (ROWS, ROWS_SERVED):
            logits = torch.from_numpy(
                _logits_with_planted_ties(np.random.default_rng(3), rows)
            ).to(torch_dtype)
            ids = _ids(logits, dtype, device)
            scores = logits.float().numpy()
            for row in range(rows):
                np.testing.assert_array_equal(
                    ids[row], _expected_descending(scores[row])
                )
                assert 5 in ids[row] and 1945 in ids[row]


def test_candidate_ids_serve_a_rank3_head_on_gpu() -> None:
    """The served rank-3 head reaches the whole-row op, not the staged topk.

    The head rebinds its logits to ``[drafts, slots, vocab]``, so a rank
    gate on the op would silently keep the chunked staged path on every
    served call. The graph must carry the op; the ids must match.
    """
    device = DeviceRef.from_device(Accelerator())
    staged, _ = _CandidateIds(K).stage(
        TensorType(DType.float32, [DRAFTS, SLOTS, VOCAB], device)
    )
    assert "reduction.top_k.row_ids" in str(staged)
    rng = np.random.default_rng(5)
    logits = _logits_with_planted_ties(rng, DRAFTS * SLOTS).reshape(
        DRAFTS, SLOTS, VOCAB
    )
    run = _CandidateIds(K).compile(
        TensorType(DType.float32, [DRAFTS, SLOTS, VOCAB], device)
    )
    ids = np.from_dlpack(
        run(
            Tensor.from_dlpack(torch.from_numpy(logits)).to(device.to_device())
        ).to(CPU())
    )
    assert ids.shape == (DRAFTS, SLOTS, K)
    for d in range(DRAFTS):
        for s in range(SLOTS):
            np.testing.assert_array_equal(
                ids[d, s], _expected_ascending(logits[d, s])
            )


def test_candidate_ids_rank_nan_below_finite_scores() -> None:
    """NaN scores rank below every finite score, as the staged path does.

    The NaN mapping is ``candidate_ids``' contract, so the test feeds
    raw NaN scores through it.
    """
    logits = _logits_with_planted_ties(np.random.default_rng(4), ROWS)
    logits[0, :100] = np.nan
    device = DeviceRef.from_device(Accelerator())
    run = _CandidateIds(K).compile(
        TensorType(DType.float32, ["rows", VOCAB], device)
    )
    ids = np.from_dlpack(
        run(
            Tensor.from_dlpack(torch.from_numpy(logits)).to(device.to_device())
        ).to(CPU())
    )
    row = np.nan_to_num(logits[0], nan=-np.inf)
    np.testing.assert_array_equal(ids[0], _expected_ascending(row))
