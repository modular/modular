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
"""Tests for the synthetic speculative-acceptance schedules."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest
from max.dtype import DType
from max.graph import DeviceRef, Dim, Graph, TensorType, ops
from max.nn._graph_ops.sampling import (
    AcceptanceSampler,
    synthetic_acceptance_rates_for_length,
)


def _expected_length(rates: list[float]) -> float:
    """The mean accepted length, bonus token included, of conditional rates
    under cascading rejection."""
    return 1.0 + sum(np.cumprod(rates)) if rates else 1.0


def _simulated_lengths(
    rates: list[float], rows: int, rng: np.random.Generator
) -> np.ndarray:
    """Accepted lengths of ``rows`` steps that reject from the first draw at
    or above its position's rate, as the graph's verdict does."""
    draws = rng.random((rows, len(rates)))
    rejected = draws >= np.asarray(rates)
    first_rejected = np.where(
        rejected.any(axis=1), rejected.argmax(axis=1), len(rates)
    )
    return first_rejected + 1


def test_golden_length_matches_vllm_schedule() -> None:
    """DeepSeek-V4.1-Flash's golden length at K = 5 accepts two drafts
    always and a third half the time, as vLLM's schedule does."""
    rates = synthetic_acceptance_rates_for_length(3.51, 5)
    np.testing.assert_allclose(rates, [1.0, 1.0, 0.51, 0.0, 0.0])


@pytest.mark.parametrize("num_draft_steps", [1, 3, 5, 7])
@pytest.mark.parametrize("fraction", [0.0, 0.13, 0.5, 0.99, 1.0])
def test_rates_reach_the_target_mean(
    num_draft_steps: int, fraction: float
) -> None:
    """Every length in range maps to rates whose expected length is it."""
    length = 1.0 + fraction * num_draft_steps
    rates = synthetic_acceptance_rates_for_length(length, num_draft_steps)
    assert len(rates) == num_draft_steps
    assert all(0.0 <= rate <= 1.0 for rate in rates)
    assert math.isclose(_expected_length(rates), length, abs_tol=1e-9)


def test_simulated_mean_converges_with_minimum_variance() -> None:
    """Sampled lengths average to the target, and each step accepts one of
    the two lengths around it, never a wider spread."""
    rates = synthetic_acceptance_rates_for_length(3.51, 5)
    lengths = _simulated_lengths(rates, 200_000, np.random.default_rng(0))
    assert abs(lengths.mean() - 3.51) < 0.01
    assert set(np.unique(lengths)) == {3, 4}


def test_narrow_verify_reads_the_leading_rates() -> None:
    """A step that verifies two drafts at K = 5 caps the length at three."""
    rates = synthetic_acceptance_rates_for_length(3.51, 5)[:2]
    lengths = _simulated_lengths(rates, 1_000, np.random.default_rng(1))
    assert set(np.unique(lengths)) == {3}


@pytest.mark.parametrize(
    ("length", "rates"),
    [(1.0, [0.0, 0.0, 0.0]), (4.0, [1.0, 1.0, 1.0])],
    ids=["no_drafts", "every_draft"],
)
def test_range_endpoints(length: float, rates: list[float]) -> None:
    assert synthetic_acceptance_rates_for_length(length, 3) == rates


@pytest.mark.parametrize("length", [0.99, 4.01, -1.0])
def test_lengths_outside_the_range_raise(length: float) -> None:
    with pytest.raises(ValueError, match=r"\[1, 4\]"):
        synthetic_acceptance_rates_for_length(length, 3)


@pytest.mark.parametrize("schedule", ["geometric", "minimum_variance"])
def test_sampler_reports_the_length_it_targets(
    schedule: Literal["geometric", "minimum_variance"],
) -> None:
    """Both schedules spell the same mean length off one rate."""
    sampler = AcceptanceSampler(
        synthetic_acceptance_rate=0.502,
        num_draft_steps=5,
        use_stochastic=True,
        synthetic_acceptance_schedule=schedule,
    )
    assert sampler.acceptance_rule == "synthetic"
    assert sampler.synthetic_acceptance_length is not None
    assert math.isclose(sampler.synthetic_acceptance_length, 3.51)


def test_real_verdict_reports_no_length() -> None:
    sampler = AcceptanceSampler(num_draft_steps=5, use_stochastic=True)
    assert sampler.acceptance_rule == "stochastic"
    assert sampler.synthetic_acceptance_length is None


def test_synthetic_verdict_judges_a_replica_slice() -> None:
    """A data-parallel replica verifies only its own rows, so the synthetic
    verdict keeps the slice's row dimension and keys its draws per row
    rather than off the graph's single seed stream."""
    device = DeviceRef.GPU(0)
    rows = "replica_rows"

    def per_row(dtype: DType) -> TensorType:
        return TensorType(dtype, [rows], device)

    with Graph(
        "synthetic_replica_slice",
        input_types=[
            TensorType(DType.int64, [rows, "num_steps"], device),
            TensorType(
                DType.float32, ["total_output_len", "vocab_size"], device
            ),
            per_row(DType.uint64),
            per_row(DType.float32),
            per_row(DType.int64),
            per_row(DType.float32),
        ],
    ) as graph:
        drafts, logits, seed, temperature, top_k, top_p = (
            value.tensor for value in graph.inputs
        )
        sampler = AcceptanceSampler(
            synthetic_acceptance_rate=0.502,
            num_draft_steps=5,
            use_stochastic=True,
            synthetic_acceptance_schedule="minimum_variance",
        )
        first_rejected, recovered, bonus = sampler(
            drafts,
            logits,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
            max_k=ops.constant(-1, DType.int64, DeviceRef.CPU()),
            top_p=top_p,
            min_top_p=ops.constant(1.0, DType.float32, DeviceRef.CPU()),
            rows=rows,
        )
        graph.output(first_rejected, recovered, bonus)

    assert first_rejected.shape == [Dim(rows)]
    assert recovered.shape == [Dim(rows), Dim("num_steps")]
    assert bonus.shape == [Dim(rows), 1]
    assert "sampler.keyed_uniform" in str(graph)


def test_greedy_verdict_refuses_a_replica_slice() -> None:
    device = DeviceRef.GPU(0)
    with Graph(
        "greedy_replica_slice",
        input_types=[
            TensorType(DType.int64, ["replica_rows", "num_steps"], device),
            TensorType(
                DType.float32, ["total_output_len", "vocab_size"], device
            ),
        ],
    ) as graph:
        drafts, logits = (value.tensor for value in graph.inputs)
        sampler = AcceptanceSampler(num_draft_steps=5, use_stochastic=False)
        with pytest.raises(ValueError, match="named row dimension"):
            sampler(drafts, logits, rows="replica_rows")
        graph.output()
