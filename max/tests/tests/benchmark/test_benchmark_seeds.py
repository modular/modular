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
"""Tests for benchmark_shared.seeds and the draws keyed by it."""

from __future__ import annotations

import pytest
from max.benchmark.benchmark_shared.lora_benchmark_manager import (
    LoRATrafficSelector,
)
from max.benchmark.benchmark_shared.multi_turn import _poisson_interval
from max.benchmark.benchmark_shared.seeds import Seeds

_ADAPTERS = {"a": "/adapters/a", "b": "/adapters/b"}


def test_seed_paths_are_pinned() -> None:
    """A purpose keeps its number, so a seed's workload never changes."""
    seeds = Seeds(0)
    paths = {
        "warmup": seeds.warmup(9).path,
        "arrival": seeds.arrival(9).path,
        "first_submit": seeds.first_submit(9).path,
        "lora_order": seeds.lora_order(9).path,
    }
    assert paths == {
        "warmup": (0, 9),
        "arrival": (1, 9),
        "first_submit": (2, 9),
        "lora_order": (3, 9),
    }


def test_seed_streams_are_pinned() -> None:
    """A seed builds the same stream in every release."""
    seeds = Seeds(0)
    draws = [
        seeds.arrival(0).stream().random(),
        seeds.first_submit(3).stream().random(),
        seeds.lora_order(7).stream().random(),
        seeds.warmup(2).stream().random(),
    ]
    assert draws == pytest.approx(
        [
            0.6041430279209223,
            0.23406878145926757,
            0.7889939978063085,
            0.9727429284772525,
        ],
        rel=1e-12,
    )


def test_a_seed_differs_by_root() -> None:
    assert (
        Seeds(0).lora_order(0).stream().random()
        != Seeds(1).lora_order(0).stream().random()
    )


@pytest.mark.parametrize(
    "selector",
    [
        LoRATrafficSelector(_ADAPTERS, Seeds(0), uniform_ratio=0.5),
        LoRATrafficSelector(_ADAPTERS, Seeds(0), traffic_ratios=[0.25, 0.5]),
    ],
)
def test_lora_pick_depends_only_on_the_conversation(
    selector: LoRATrafficSelector,
) -> None:
    """Asking in any order, or for more conversations, keeps every pick."""
    forward = [selector.get_lora_id(i) for i in range(400)]
    backward = [selector.get_lora_id(i) for i in reversed(range(800))]
    assert backward[::-1][:400] == forward


def test_lora_ratios_hold_in_every_prefix() -> None:
    """Every sweep level sends each adapter its share, not only the sample."""
    selector = LoRATrafficSelector(
        _ADAPTERS, Seeds(0), traffic_ratios=[0.25, 0.5]
    )
    shares = {"a": 0.25, "b": 0.5, None: 0.25}
    counts = dict.fromkeys(shares, 0)
    for sent in range(1, 400):
        counts[selector.get_lora_id(sent - 1)] += 1
        for name, share in shares.items():
            assert abs(counts[name] - share * sent) < 3


def test_arrivals_at_another_rate_are_the_same_sequence_rescaled() -> None:
    """Every rate in a sweep paces the same arrivals, scaled in time."""
    seeds = Seeds(0)
    for k in range(20):
        slow = _poisson_interval(seeds.arrival(k), 2.0, burstiness=0.5)
        fast = _poisson_interval(seeds.arrival(k), 8.0, burstiness=0.5)
        assert fast == pytest.approx(slow / 4)
