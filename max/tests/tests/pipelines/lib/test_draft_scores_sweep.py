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
"""Tests the draft score across more shapes."""

from __future__ import annotations

import numpy as np
import pytest
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.speculative.draft_scores import top_token_logit
from speculative_test_helpers import cpu_session as cpu_session
from speculative_test_helpers import reference_scores
from top_token_helpers import run_model


def _score_model(session: InferenceSession, shape: tuple[int, ...]) -> Model:
    input_type = TensorType(DType.float32, shape, DeviceRef.CPU())
    with Graph("top_token_logit", input_types=[input_type]) as graph:
        graph.output(top_token_logit(graph.inputs[0].tensor))
    return session.load(graph)


@pytest.mark.parametrize("seed, shape", [(0, (3, 5, 17)), (1, (17,))])
def test_score_matches_float64(
    session: InferenceSession, seed: int, shape: tuple[int, ...]
) -> None:
    logits = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    scores = run_model(_score_model(session, shape), logits)
    assert scores.shape == shape[:-1]
    np.testing.assert_allclose(
        scores, reference_scores(logits), rtol=1e-5, atol=1e-5
    )


def test_peaked_and_flat_positions(session: InferenceSession) -> None:
    peaked = np.full((1, 2, 8), -15.0, dtype=np.float32)
    peaked[:, :, 0] = 0.0
    flat = np.zeros_like(peaked)
    model = _score_model(session, peaked.shape)
    assert (run_model(model, peaked)[0] > 10.0).all()
    assert np.allclose(run_model(model, flat)[0], np.log(1.0 / 7.0), atol=1e-4)
