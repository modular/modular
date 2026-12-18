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
"""Checks that sampled draft distributions widen to the target's vocabulary.

Inkling 2 Small's drafter covers its 200,058 real tokens, and its target pads
the logits to 201,024, so the block driver's ``[rows, n, vocab]`` output only
lines up once the distributions are widened.
"""

from __future__ import annotations

import pytest
from max.dtype import DType
from max.graph import DeviceRef, Dim, Graph, TensorType
from max.pipelines.speculative.block_driver import _pad_draft_vocab

DRAFTER_VOCAB = 200_058
TARGET_VOCAB = 201_024


def _dists(width: int | str) -> TensorType:
    return TensorType(
        DType.float32, [Dim("rows"), 7, width], device=DeviceRef.CPU()
    )


def test_a_narrower_drafter_vocab_pads_to_the_target() -> None:
    with Graph("pad_draft_vocab", input_types=[_dists(DRAFTER_VOCAB)]) as graph:
        padded = _pad_draft_vocab(graph.inputs[0].tensor, TARGET_VOCAB)
        assert list(padded.shape) == [Dim("rows"), Dim(7), Dim(TARGET_VOCAB)]
        assert padded.dtype == DType.float32


def test_a_matching_vocab_is_left_alone() -> None:
    with Graph(
        "pad_draft_vocab_same", input_types=[_dists(TARGET_VOCAB)]
    ) as graph:
        dists = graph.inputs[0].tensor
        assert _pad_draft_vocab(dists, TARGET_VOCAB) is dists


@pytest.mark.parametrize(
    ("width", "match"),
    [("drafter_vocab", "static vocabulary width"), (TARGET_VOCAB + 1, "wider")],
    ids=["symbolic", "wider"],
)
def test_a_width_it_cannot_pad_is_refused(width: int | str, match: str) -> None:
    """The caller labels the result at the target's width, so a tensor this
    cannot pad must fail here rather than pass through mislabeled."""
    with Graph("pad_draft_vocab_refused", input_types=[_dists(width)]) as graph:
        with pytest.raises(ValueError, match=match):
            _pad_draft_vocab(graph.inputs[0].tensor, TARGET_VOCAB)
