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
"""Checks M-RoPE positions laid onto a per-row draft-prefix merge."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.speculative.draft_prefix import merge_draft_prefixes
from max.pipelines.speculative.merged_positions import (
    per_row_merged_positions,
)
from ragged_prefix_checks import prefix_input_types

# Prompt lengths, kept draft counts, the static K, the per-row width,
# and the replica splits (None for the compacted layout).
Case = tuple[list[int], list[int], int, int, list[int] | None]
Run = Callable[[Case, np.ndarray], tuple[np.ndarray, np.ndarray]]


def _uniform_positions(
    prompt_lengths: list[int], width: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Returns prompt positions and their uniform verify window.

    Mirrors the engine's staging: each row's positions, then ``width``
    drafts at its last position plus ``1..=width`` on every axis. The
    axes differ, as an image span leaves them.
    """
    prompt = np.cumsum(
        rng.integers(1, 4, size=(3, sum(prompt_lengths))), axis=1
    ) + np.array([[0], [50], [900]])
    rows = []
    at = 0
    for n in prompt_lengths:
        row = prompt[:, at : at + n]
        rows.append(row)
        rows.append(row[:, -1:] + np.arange(1, width + 1))
        at += n
    return prompt, np.concatenate(rows, axis=1).astype(np.int64)


def _expected(
    prompt: np.ndarray,
    prompt_lengths: list[int],
    merged_offsets: np.ndarray,
) -> np.ndarray:
    """Returns each merged row's own positions, drafts after its last."""
    rows = []
    at = 0
    for r, n in enumerate(prompt_lengths):
        span = int(merged_offsets[r + 1] - merged_offsets[r])
        row = prompt[:, at : at + n]
        rows.append(row)
        rows.append(row[:, -1:] + np.arange(1, span - n + 1))
        at += n
    return np.concatenate(rows, axis=1)


@pytest.fixture(scope="module")
def run() -> Run:
    """Returns a runner that merges a case and lays its positions."""
    device = DeviceRef.CPU()
    models: dict[int, Model] = {}

    def build(splits_len: int) -> Model:
        splits_type = (
            [TensorType(DType.int64, [splits_len], device=device)]
            if splits_len
            else []
        )
        with Graph(
            "per_row_merged_positions",
            input_types=(
                *prefix_input_types(device),
                TensorType(DType.int64, [3, "merged_len"], device=device),
                TensorType(DType.uint8, ["packed_length"], device=device),
                *splits_type,
            ),
        ) as graph:
            prompt, offsets, drafts, lengths, positions, packed, *splits = (
                v.tensor for v in graph.inputs
            )
            _, merged_offsets, _ = merge_draft_prefixes(
                prompt,
                offsets,
                drafts,
                lengths,
                packed.shape[0],
                data_parallel_splits=splits[0] if splits else None,
            )
            graph.output(
                per_row_merged_positions(positions, offsets, merged_offsets),
                merged_offsets,
            )
        return InferenceSession(devices=[CPU()]).load(graph)

    def execute(
        case: Case, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        prompt_lengths, verify_lengths, k, width, splits = case
        splits_len = len(splits) if splits else 0
        if splits_len not in models:
            models[splits_len] = build(splits_len)
        batch = len(prompt_lengths)
        arrays: list[npt.NDArray[np.generic]] = [
            np.arange(sum(prompt_lengths), dtype=np.int64),
            np.array(np.cumsum([0, *prompt_lengths]), dtype=np.uint32),
            np.arange(batch * k, dtype=np.int64).reshape(batch, k) + 1000,
            np.array(verify_lengths, dtype=np.int32),
            positions,
            np.empty(batch * width, dtype=np.uint8),
        ]
        if splits:
            arrays.append(np.array(splits, dtype=np.int64))
        got, merged_offsets = models[splits_len].execute(
            *(Buffer.from_numpy(a) for a in arrays)
        )
        assert isinstance(got, Buffer)
        assert isinstance(merged_offsets, Buffer)
        return got.to_numpy(), merged_offsets.to_numpy()

    return execute


@pytest.mark.parametrize(
    "case",
    [
        # Compacted: a row keeps both drafts, one keeps none.
        ([1, 3, 1], [2, 0, 1], 2, 1, None),
        # Compacted with a prefill row keeping more than the width.
        ([2, 1], [3, 1], 3, 2, None),
        # Anchored: each replica pads its earliest rows with filler.
        ([1, 1, 2, 1], [1, 2, 0, 1], 3, 2, [0, 2, 4]),
    ],
)
def test_positions_follow_the_merged_rows(run: Run, case: Case) -> None:
    prompt_lengths, verify_lengths, _, width, splits = case
    prompt, uniform = _uniform_positions(
        prompt_lengths, width, np.random.default_rng(0)
    )
    got, merged_offsets = run(case, uniform)
    if splits is None:
        spans = np.add(prompt_lengths, verify_lengths)
        np.testing.assert_array_equal(merged_offsets, np.cumsum([0, *spans]))
    np.testing.assert_array_equal(
        got, _expected(prompt, prompt_lengths, merged_offsets)
    )


def test_full_width_rows_keep_the_uniform_window(run: Run) -> None:
    case: Case = ([2, 1, 3], [2, 2, 2], 3, 2, None)
    _, uniform = _uniform_positions([2, 1, 3], 2, np.random.default_rng(1))
    got, _ = run(case, uniform)
    np.testing.assert_array_equal(got, uniform)
