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
from ragged_prefix_checks import (
    AnchoredMergePrefixes,
    MergePrefixes,
    check_anchored_dead_leading_rows,
    check_anchored_full_rows_match_existing_merger,
    check_anchored_offsets_meet_the_mirror,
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


def test_anchored_full_rows_match_existing_merger(
    anchored_prefix_merge: AnchoredMergePrefixes,
) -> None:
    check_anchored_full_rows_match_existing_merger(anchored_prefix_merge)


def test_anchored_offsets_meet_the_mirror(
    anchored_prefix_merge: AnchoredMergePrefixes,
) -> None:
    check_anchored_offsets_meet_the_mirror(anchored_prefix_merge)
