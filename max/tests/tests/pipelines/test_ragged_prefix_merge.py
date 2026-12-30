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
"""Checks per-row draft-prefix merging with a symbolic packed extent."""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.speculative.draft_prefix import merge_draft_prefixes
from max.pipelines.speculative.ragged_token_merger import RaggedTokenMerger
from max.pipelines.speculative.unified_graph_ops import shift_corrected_tokens
from ragged_prefix_checks import (
    AnchoredMergePrefixes,
    MergePrefixes,
    check_anchored_dead_leading_rows,
    check_anchored_full_rows_match_existing_merger,
    check_anchored_offsets_meet_the_mirror,
    check_anchored_one_row_without_proposal,
    check_decode_rows_with_zero_and_partial_lengths,
    check_empty_first_row_full_second_row,
    check_mixed_prefill_rows,
    check_seeded_random_lengths,
    check_single_row,
    check_uniform_lengths_match_existing_merger,
    merge_outputs,
    prefix_input_types,
)


@pytest.fixture(scope="module")
def prefix_merge() -> MergePrefixes:
    """Returns a merge runner whose packed extent is bound by an input."""
    device = DeviceRef.CPU()
    with Graph(
        "merge_draft_prefixes",
        input_types=(
            *prefix_input_types(device),
            TensorType(DType.uint8, ["packed_length"], device=device),
        ),
    ) as graph:
        prompt, offsets, drafts, lengths, packed = (
            v.tensor for v in graph.inputs
        )
        merged_tokens, merged_offsets, _ = merge_draft_prefixes(
            prompt, offsets, drafts, lengths, packed.shape[0]
        )
        graph.output(merged_tokens, merged_offsets)
    model = InferenceSession(devices=[CPU()]).load(graph)

    def merge(
        prompt: np.ndarray,
        offsets: np.ndarray,
        drafts: np.ndarray,
        lengths: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        packed = np.empty(int(lengths.sum()), dtype=np.uint8)
        return merge_outputs(model, prompt, offsets, drafts, lengths, packed)

    return merge


def test_decode_rows_with_zero_and_partial_lengths(
    prefix_merge: MergePrefixes,
) -> None:
    check_decode_rows_with_zero_and_partial_lengths(prefix_merge)


def test_mixed_prefill_rows(prefix_merge: MergePrefixes) -> None:
    check_mixed_prefill_rows(prefix_merge)


def test_uniform_lengths_match_existing_merger(
    prefix_merge: MergePrefixes,
) -> None:
    check_uniform_lengths_match_existing_merger(prefix_merge)


def test_single_row(prefix_merge: MergePrefixes) -> None:
    check_single_row(prefix_merge)


def test_empty_first_row_full_second_row(prefix_merge: MergePrefixes) -> None:
    check_empty_first_row_full_second_row(prefix_merge)


def test_seeded_random_lengths(prefix_merge: MergePrefixes) -> None:
    check_seeded_random_lengths(prefix_merge)


@pytest.fixture(scope="module")
def anchored_prefix_merge() -> AnchoredMergePrefixes:
    """Returns an anchored merge runner, one model per split count.

    The replica boundaries are static per capture, so the splits input
    carries a static length and the runner builds a model per distinct
    split count, as the driver builds one per data-parallel degree.
    """
    device = DeviceRef.CPU()
    models: dict[int, Model] = {}

    def merge(
        prompt: np.ndarray,
        offsets: np.ndarray,
        drafts: np.ndarray,
        lengths: np.ndarray,
        splits: np.ndarray,
        width: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        splits_len = len(splits)
        model = models.get(splits_len)
        if model is None:
            with Graph(
                "merge_draft_prefixes_anchored",
                input_types=(
                    *prefix_input_types(device),
                    TensorType(
                        DType.int64, [splits_len], device=DeviceRef.CPU()
                    ),
                    TensorType(DType.uint8, ["packed_length"], device=device),
                ),
            ) as graph:
                prompt_t, offsets_t, drafts_t, lengths_t, splits_t, packed = (
                    v.tensor for v in graph.inputs
                )
                graph.output(
                    *merge_draft_prefixes(
                        prompt_t,
                        offsets_t,
                        drafts_t,
                        lengths_t,
                        packed.shape[0],
                        data_parallel_splits=splits_t,
                    )
                )
            model = InferenceSession(devices=[CPU()]).load(graph)
            models[splits_len] = model
        packed_input = np.empty(len(lengths) * width, dtype=np.uint8)
        tokens, merged_offsets, live_ends = model.execute(
            *(
                Buffer.from_numpy(array)
                for array in (
                    prompt,
                    offsets,
                    drafts,
                    lengths,
                    splits,
                    packed_input,
                )
            )
        )
        assert isinstance(tokens, Buffer)
        assert isinstance(merged_offsets, Buffer)
        assert isinstance(live_ends, Buffer)
        return (
            tokens.to_numpy(),
            merged_offsets.to_numpy(),
            live_ends.to_numpy(),
        )

    return merge


def test_anchored_dead_leading_rows(
    anchored_prefix_merge: AnchoredMergePrefixes,
) -> None:
    check_anchored_dead_leading_rows(anchored_prefix_merge)


@pytest.mark.parametrize("verify_lengths", [[0, 3], [3, 0]])
def test_anchored_one_row_without_proposal(
    anchored_prefix_merge: AnchoredMergePrefixes, verify_lengths: list[int]
) -> None:
    check_anchored_one_row_without_proposal(
        anchored_prefix_merge, verify_lengths
    )


def test_anchored_full_rows_match_existing_merger(
    anchored_prefix_merge: AnchoredMergePrefixes,
) -> None:
    check_anchored_full_rows_match_existing_merger(anchored_prefix_merge)


def test_anchored_offsets_meet_the_mirror(
    anchored_prefix_merge: AnchoredMergePrefixes,
) -> None:
    check_anchored_offsets_meet_the_mirror(anchored_prefix_merge)


_MAGIC = 999


def _merge_and_shift(
    lengths: list[int], packed: int, splits: list[int] | None
) -> tuple[np.ndarray, ...]:
    """Runs the sequential driver's merge and its corrected shift on CPU.

    Each row holds one prompt token and two drafts. Row 1 proposes
    nothing, so its drafts are the placeholder.
    """
    device = DeviceRef.CPU()
    input_types = [
        *prefix_input_types(device),
        TensorType(DType.int64, ["batch_size", "draft_len"], device=device),
        TensorType(DType.int64, ["batch_size", 1], device=device),
        TensorType(DType.uint8, ["packed_length"], device=device),
    ]
    if splits is not None:
        input_types.append(TensorType(DType.int64, [len(splits)], device))
    with Graph("merge_and_shift", input_types=input_types) as graph:
        (
            prompt_t,
            offsets_t,
            drafts_t,
            lengths_t,
            recovered_t,
            bonus_t,
            *rest,
        ) = (v.tensor for v in graph.inputs)
        budget, anchor = rest[0], (rest[1] if len(rest) > 1 else None)
        merged, merged_offsets, live_ends = merge_draft_prefixes(
            prompt_t, offsets_t, drafts_t, lengths_t, budget.shape[0], anchor
        )
        shifted = shift_corrected_tokens(
            RaggedTokenMerger(device),
            prompt_t,
            offsets_t,
            recovered_t,
            bonus_t,
            verify_lengths=lengths_t,
            packed=budget.shape[0],
            data_parallel_splits=anchor,
        )
        graph.output(merged, merged_offsets, live_ends, shifted)
    batch = len(lengths)
    drafts = np.array(
        [[100 + 10 * r, 101 + 10 * r] for r in range(batch)], dtype=np.int64
    )
    drafts[1] = _MAGIC
    recovered = drafts.copy()
    recovered[1] = [150, 151]
    arrays = [
        np.arange(10, 10 + batch, dtype=np.int64),
        np.arange(batch + 1, dtype=np.uint32),
        drafts,
        np.array(lengths, dtype=np.int32),
        recovered,
        np.arange(190, 190 + batch, dtype=np.int64).reshape(batch, 1),
        np.empty(packed, dtype=np.uint8),
    ]
    if splits is not None:
        arrays.append(np.array(splits, dtype=np.int64))
    model = InferenceSession(devices=[CPU()]).load(graph)
    outputs = model.execute(*(Buffer.from_numpy(a) for a in arrays))
    return tuple(
        output.to_numpy() for output in outputs if isinstance(output, Buffer)
    )


def test_a_replica_with_an_empty_row_anchors_the_next_replica() -> None:
    merged, offsets, live_ends, shifted = _merge_and_shift(
        [2, 0, 2, 2], packed=8, splits=[0, 2, 4]
    )
    # Replica 1 starts at its mirror slot: prompt offset 2 plus 2 * w.
    assert offsets[2] == 2 + 4
    # Row 1 keeps its prompt token alone; its span's filler sits behind.
    np.testing.assert_array_equal(offsets, [0, 3, 6, 9, 12])
    np.testing.assert_array_equal(live_ends, [3, 4, 9, 12])
    live_rows = {
        0: [10, 100, 101],
        1: [11],
        2: [12, 120, 121],
        3: [13, 130, 131],
    }
    for row, tokens in live_rows.items():
        np.testing.assert_array_equal(
            merged[offsets[row] : live_ends[row]], tokens
        )
    # Each row's next token lands at its live end, ahead of any filler.
    next_tokens = {0: 190, 1: 150, 2: 192, 3: 193}
    for row, token in next_tokens.items():
        live = merged[offsets[row] + 1 : live_ends[row]]
        np.testing.assert_array_equal(
            shifted[offsets[row] : live_ends[row]], [*live, token]
        )


def test_one_replica_leaves_its_unspent_budget_as_a_tail() -> None:
    merged, offsets, live_ends, shifted = _merge_and_shift(
        [2, 0, 2], packed=6, splits=None
    )
    np.testing.assert_array_equal(offsets, [0, 3, 4, 7])
    np.testing.assert_array_equal(live_ends, [3, 4, 7])
    assert merged.shape[0] == 3 + 6
    np.testing.assert_array_equal(merged[:7], [10, 100, 101, 11, 12, 120, 121])
    np.testing.assert_array_equal(
        shifted[:7], [100, 101, 190, 150, 120, 121, 192]
    )
