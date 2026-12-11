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

from __future__ import annotations

import pytest
from max.benchmark.benchmark_shared.ratio_split import RatioSplit
from max.benchmark.benchmark_shared.seeds import Seeds


def _split(ratios: list[float], root: int = 0) -> RatioSplit:
    return RatioSplit(ratios, order=Seeds(root).lora_order)


@pytest.mark.parametrize(
    "ratios", [[0.068, 0.932], [0.25] * 4, [0.5, 0.3, 0.2], [0.9, 0.1]]
)
def test_every_prefix_holds_each_share_to_within_a_block(
    ratios: list[float],
) -> None:
    """The first n conversations hold each share for every n, not just all."""
    for root in range(20):
        split = _split(ratios, root)
        counts = [0] * len(ratios)
        for n in range(1, 300):
            counts[split.category(n - 1)] += 1
            for count, ratio in zip(counts, ratios, strict=True):
                assert abs(count - ratio * n) < 1 + ratio * split.block_size


def test_equal_shares_use_each_category_once_per_block() -> None:
    split = _split([0.25] * 4)
    assert split.block_size == 4
    blocks = [
        tuple(split.category(b * 4 + slot) for slot in range(4))
        for b in range(10)
    ]
    assert all(sorted(block) == [0, 1, 2, 3] for block in blocks)
    # Each block is shuffled on its own rather than repeating one order.
    assert len(set(blocks)) > 1


def test_a_share_within_float_error_of_zero_counts_as_zero() -> None:
    """Ten ratios of 0.1 leave a base share of about 1e-16, not a category."""
    ratios = [0.1] * 10
    split = _split([1.0 - sum(ratios), *ratios])
    assert split.block_size == 10
    assert 0 not in {split.category(i) for i in range(100)}


def test_a_category_does_not_depend_on_how_many_conversations_follow() -> None:
    def taken(num_conversations: int) -> list[int]:
        selection = _split([0.3, 0.7]).select(
            0, num_conversations, lambda _: True
        )
        return sorted(selection.taken)

    split = _split([0.3, 0.7])
    assert taken(7) == [c for c in taken(50) if c < 7]
    assert taken(50) == [c for c in range(50) if split.category(c) == 0]


def test_a_refused_conversation_passes_its_place_on() -> None:
    """A conversation that cannot join a category leaves its share intact."""
    for root in range(20):
        selection = _split([0.5, 0.5], root).select(0, 20, lambda c: c != 0)
        assert 0 not in selection.taken
        assert len(selection.taken) == 10


def test_a_selection_reports_the_conversations_it_refused() -> None:
    accepted = set(range(1, 20))
    for root in range(20):
        selection = _split([0.5, 0.5], root).select(
            0, 20, accepted.__contains__
        )
        assert set(selection.refused) <= {0}
        assert set(selection.taken) <= accepted


def test_a_refusal_near_the_end_still_passes_its_place_on() -> None:
    """A refused pick's place goes to a conversation that exists, even when
    the slots after it lie past the last conversation."""
    for root in range(20):
        for num_conversations in range(5, 40):
            split = _split([0.3, 0.7], root)
            picks = [
                c for c in range(num_conversations) if split.category(c) == 0
            ]
            accepted = set(range(num_conversations)) - {picks[-1]}
            selection = _split([0.3, 0.7], root).select(
                0, num_conversations, accepted.__contains__
            )
            assert len(selection.taken) == len(picks)
            assert picks[-1] not in selection.taken
