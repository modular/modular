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

"""Provides the seeds that every random draw in a benchmark comes from.

A draw's seed depends only on the root seed, the draw's purpose and the ids of
the entity it belongs to, such as a conversation's position in the sampled
workload. So a draw does not depend on draw order, task scheduling, or how
many other draws a run makes, and every run of a sweep sees the same values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, TypeAlias, TypeVar

import numpy as np

Stream: TypeAlias = np.random.RandomState
"""A random stream built from one :class:`Seed`."""

_T = TypeVar("_T")


@dataclass(frozen=True)
class Seed:
    """Seeds one random stream; only :class:`Seeds` builds one."""

    root: int
    path: tuple[int, ...]

    def stream(self) -> Stream:
        """Returns a new stream that starts at this seed."""
        return np.random.RandomState(
            np.random.MT19937(
                np.random.SeedSequence(self.root, spawn_key=self.path)
            )
        )

    def shuffled(self, items: Sequence[_T]) -> list[_T]:
        """Returns ``items`` in an order drawn from this seed's stream."""
        return [items[j] for j in self.stream().permutation(len(items))]


@dataclass(frozen=True)
class Seeds:
    """Builds the seed of every random draw in a benchmark from one root."""

    root: int

    _PURPOSES: ClassVar[tuple[str, ...]] = (
        "warmup",
        "arrival",
        "first_submit",
        "lora_order",
        "row_order",
        "stream_row",
        "conversation",
        "system_prompt",
        "tools",
        "response_format",
        "images",
        "constant_delay",
        "task_order",
        "image_order",
        "image_pixels",
        "image_reuse_order",
        "image_reuse",
        "image_pool",
    )
    _NUMBERS: ClassVar[Mapping[str, int]] = {
        purpose: number for number, purpose in enumerate(_PURPOSES)
    }

    def _seed(self, purpose: str, *ids: int) -> Seed:
        return Seed(self.root, (self._NUMBERS[purpose], *ids))

    def warmup(self, conversation: int) -> Seed:
        """Seeds whether, and how deep, a conversation is pre-warmed."""
        return self._seed("warmup", conversation)

    def arrival(self, k: int) -> Seed:
        """Seeds the gap before the ``k``-th paced launch."""
        return self._seed("arrival", k)

    def first_submit(self, conversation: int) -> Seed:
        """Seeds when a pre-warmed conversation sends its first turn."""
        return self._seed("first_submit", conversation)

    def lora_order(self, block: int) -> Seed:
        """Seeds which adapter each conversation of one block is sent to."""
        return self._seed("lora_order", block)

    def row_order(self) -> Seed:
        """Seeds the order of a dataset's rows, or of texts taken from them."""
        return self._seed("row_order")

    def stream_row(self, row: int) -> Seed:
        """Seeds whether a dataset read as a stream keeps its ``row``-th row."""
        return self._seed("stream_row", row)

    def conversation(self, conversation: int) -> Seed:
        """Seeds everything a sampler draws to build a conversation.

        A single-turn request is a conversation with one turn.
        """
        return self._seed("conversation", conversation)

    def system_prompt(self, variant: int) -> Seed:
        """Seeds the text of one shared system prompt."""
        return self._seed("system_prompt", variant)

    def tools(self, conversation: int) -> Seed:
        """Seeds whether, and how, a conversation carries tools."""
        return self._seed("tools", conversation)

    def response_format(self, conversation: int) -> Seed:
        """Seeds whether, and where, a conversation is constrained."""
        return self._seed("response_format", conversation)

    def images(self, conversation: int) -> Seed:
        """Seeds how many images a conversation carries, and their sizes."""
        return self._seed("images", conversation)

    def image_pixels(self, conversation: int) -> Seed:
        """Seeds the pixels of a conversation's images."""
        return self._seed("image_pixels", conversation)

    def constant_delay(self) -> Seed:
        """Seeds the one delay every turn of a workload shares."""
        return self._seed("constant_delay")

    def task_order(self, block: int) -> Seed:
        """Seeds which task each request of one block of consecutive ones takes."""
        return self._seed("task_order", block)

    def image_order(self, block: int) -> Seed:
        """Seeds which conversations of one block of consecutive ones carry images."""
        return self._seed("image_order", block)

    def image_reuse_order(self, block: int) -> Seed:
        """Seeds which image conversations of one block reuse pooled images."""
        return self._seed("image_reuse_order", block)

    def image_reuse(self, conversation: int) -> Seed:
        """Seeds which pooled images a conversation reuses."""
        return self._seed("image_reuse", conversation)

    def image_pool(self, entry: int) -> Seed:
        """Seeds the size and pixels of one image in the shared pool."""
        return self._seed("image_pool", entry)


def draw_seed() -> int:
    """Draws a fresh root seed from OS entropy."""
    return int(np.random.default_rng().integers(0, 10000))
