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

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, TypeAlias

import numpy as np

Stream: TypeAlias = np.random.RandomState
"""A random stream built from one :class:`Seed`."""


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


@dataclass(frozen=True)
class Seeds:
    """Builds the seed of every random draw in a benchmark from one root."""

    root: int

    _PURPOSES: ClassVar[tuple[str, ...]] = (
        "warmup",
        "arrival",
        "first_submit",
        "lora_order",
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


def draw_seed() -> int:
    """Draws a fresh root seed from OS entropy."""
    return int(np.random.default_rng().integers(0, 10000))
