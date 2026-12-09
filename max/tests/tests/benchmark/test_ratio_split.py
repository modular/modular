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
