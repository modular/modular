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

"""Splits a run of conversations among categories in fixed proportions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .seeds import Seed


class Selection(NamedTuple):
    """The conversations a category took, and those it tried and refused."""

    taken: list[int]
    refused: list[int]


class RatioSplit:
    """Splits conversations ``0, 1, 2, ...`` among categories by ratio.

    Conversations are grouped in blocks of ``ceil(1 / r)`` conversations, where
    ``r`` is the smallest nonzero ratio, so the rarest category gets about one
    conversation per block. A running count decides how many conversations of
    each block go to each category, and keeps every category within about one
    conversation of its share at every block boundary. Each block places its
    categories in its own seeded order. So the first ``n`` conversations hold
    each category's share of ``n`` to within about one block, a category's
    conversations are spread out rather than bunched, and conversation ``i``'s
    category does not depend on how many conversations there are.
    """

    def __init__(
        self, ratios: Sequence[float], order: Callable[[int], Seed]
    ) -> None:
        """Initializes the split.

        Args:
            ratios: Each category's share of the conversations. They must be
                non-negative and sum to one.
            order: Seeds the order of the slots in each block.
        """
        if any(r < 0 for r in ratios) or not math.isclose(sum(ratios), 1.0):
            raise ValueError(
                f"ratios must be non-negative and sum to 1, got {ratios}"
            )
        # A share within float error of zero, such as the remainder of ten
        # ratios of 0.1, counts as zero so it cannot set the block size.
        self._ratios = tuple(
            0.0 if math.isclose(r, 0.0, abs_tol=1e-9) else r for r in ratios
        )
        self._order = order
        smallest = min(r for r in self._ratios if r > 0)
        # Rounded first, so a ratio like 0.1 gives a block of 10 rather than
        # 11 when its inverse lands just above a whole number.
        self.block_size = math.ceil(round(1 / smallest, 9))
        self._credits = [0.0] * len(self._ratios)
        self._quotas: list[tuple[int, ...]] = []
        self._orders: dict[int, npt.NDArray[np.int64]] = {}

    def quotas(self, block: int) -> tuple[int, ...]:
        """Returns how many conversations of ``block`` go to each category."""
        while len(self._quotas) <= block:
            counts = [0] * len(self._ratios)
            for _ in range(self.block_size):
                # Each conversation goes to the category furthest below its
                # share so far.
                for k, ratio in enumerate(self._ratios):
                    self._credits[k] += ratio
                pick = max(
                    range(len(self._credits)), key=self._credits.__getitem__
                )
                self._credits[pick] -= 1.0
                counts[pick] += 1
            self._quotas.append(tuple(counts))
        return self._quotas[block]

    def order(self, block: int) -> npt.NDArray[np.int64]:
        """Returns the slots of ``block`` in the order categories fill them."""
        if block not in self._orders:
            self._orders[block] = (
                self._order(block).stream().permutation(self.block_size)
            )
        return self._orders[block]

    def category(self, conversation: int) -> int:
        """Returns the category of conversation ``conversation``."""
        block, slot = divmod(conversation, self.block_size)
        rank = int(np.flatnonzero(self.order(block) == slot)[0])
        return int(
            np.searchsorted(np.cumsum(self.quotas(block)), rank, "right")
        )

    def select(
        self,
        category: int,
        num_conversations: int,
        accepts: Callable[[int], bool],
    ) -> Selection:
        """Picks ``category``'s share of ``num_conversations`` conversations.

        Walks each block's slots in order. The first slots, as many as the
        block's quota for ``category``, are the block's own picks, and each
        is taken if ``accepts`` it. A slot at or past ``num_conversations``
        stands in for its own pick, so whether a conversation is taken does
        not depend on how many follow it. A refused pick passes its place to
        the next untried conversation: later in its block, in a later block,
        or, past the last block, from the last block back. So a refusal costs
        the category nothing while any conversation can take its place, and
        only a refusal can make a result depend on how many conversations
        follow.

        Args:
            category: The category to pick for.
            num_conversations: How many conversations exist.
            accepts: Whether a conversation can join ``category``.

        Returns:
            The conversations taken and those refused, each in the order
            tried.
        """
        taken: list[int] = []
        refused: list[int] = []
        tried: set[int] = set()

        def attempt(conversation: int) -> bool:
            tried.add(conversation)
            if accepts(conversation):
                taken.append(conversation)
                return True
            refused.append(conversation)
            return False

        passed = 0
        num_blocks = -(-num_conversations // self.block_size)
        for block in range(num_blocks):
            quota = self.quotas(block)[category]
            for rank, slot in enumerate(self.order(block)):
                if rank >= quota and passed == 0:
                    break
                conversation = block * self.block_size + int(slot)
                if conversation >= num_conversations:
                    continue
                if rank < quota:
                    if not attempt(conversation):
                        passed += 1
                elif attempt(conversation):
                    passed -= 1
        for block in reversed(range(num_blocks)):
            for slot in self.order(block):
                if passed == 0:
                    return Selection(taken, refused)
                conversation = block * self.block_size + int(slot)
                if (
                    conversation < num_conversations
                    and conversation not in tried
                    and attempt(conversation)
                ):
                    passed -= 1
        return Selection(taken, refused)
