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
"""A target's own greedy verdict in place of the acceptance sampler's."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from max.dtype import DType
from max.graph import DeviceRef, Graph, StaticDim, TensorValue, ops
from max.nn._graph_ops.sampling import AcceptanceSampler
from max.pipelines.speculative.driver import SequentialDriver

ROWS, STEPS = 3, 2


def _driver(sampler: AcceptanceSampler) -> SequentialDriver[Any]:
    driver: SequentialDriver[Any] = SequentialDriver.__new__(SequentialDriver)
    vars(driver).update(acceptance_sampler=sampler)
    return driver


def _verdict() -> tuple[TensorValue, TensorValue, TensorValue]:
    cpu = DeviceRef.CPU()
    return (
        ops.constant(np.array([0, 1, 2], np.int64), DType.int64, device=cpu),
        ops.constant(
            np.zeros((ROWS, STEPS), np.int64), DType.int64, device=cpu
        ),
        ops.constant(np.zeros((ROWS, 1), np.int64), DType.int64, device=cpu),
    )


def test_the_verdict_picks_each_rows_next_token() -> None:
    driver = _driver(AcceptanceSampler(num_draft_steps=STEPS))
    with Graph("verdict", input_types=[]):
        num_accepted, recovered, bonus, next_tokens = (
            driver._take_target_verdict(_verdict(), constrained=False)
        )
        assert [int(d) for d in recovered.shape] == [ROWS, STEPS]
        assert [int(d) for d in bonus.shape] == [ROWS, 1]
        assert next_tokens.dtype == DType.int64
        assert next_tokens.shape[0] == StaticDim(ROWS)
        assert num_accepted.device == DeviceRef.CPU()


@pytest.mark.parametrize(
    "sampler, constrained",
    [
        (AcceptanceSampler(num_draft_steps=STEPS, use_stochastic=True), False),
        (AcceptanceSampler(num_draft_steps=STEPS), True),
    ],
)
def test_the_verdict_refuses_all_but_unconstrained_greedy(
    sampler: AcceptanceSampler, constrained: bool
) -> None:
    driver = _driver(sampler)
    with Graph("verdict", input_types=[]):
        verdict = _verdict()
        with pytest.raises(ValueError, match="greedily"):
            driver._take_target_verdict(verdict, constrained=constrained)
