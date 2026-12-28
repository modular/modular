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
"""The head-free draft score: the graph output against a float64 reference."""

from __future__ import annotations

import numpy as np
from max import mlir
from max.driver import Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.speculative.draft_scores import top_token_logit
from speculative_test_helpers import cpu_session as cpu_session
from speculative_test_helpers import reference_scores


def test_the_score_matches_the_reference(
    session: InferenceSession,
) -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(2, 3, 17)).astype(np.float32)
    logits[0, 1] = 0.0
    logits[1, 0] = -15.0
    logits[1, 0, 0] = 0.0
    logits[1, 1, [4, 9]] = 6.0
    device = DeviceRef.CPU()
    input_type = TensorType(DType.float32, list(logits.shape), device)
    with Graph("score", input_types=[input_type]) as graph:
        graph.output(top_token_logit(graph.inputs[0].tensor))
    (score_buf,) = session.load(graph).execute(Buffer.from_numpy(logits))
    scores = score_buf.to_numpy()
    assert scores.shape == logits.shape[:-1]
    np.testing.assert_allclose(
        scores, reference_scores(logits), rtol=1e-5, atol=1e-5
    )
    assert scores[1, 0] > 10.0
    np.testing.assert_allclose(
        scores[0, 1], -np.log(logits.shape[-1] - 1), atol=1e-4
    )


def test_hyper_peaked_logits_keep_the_deficit(
    session: InferenceSession,
) -> None:
    two = np.array([[[0.0, -16.4]], [[0.0, -17.0]]], dtype=np.float32)
    vector = np.array([0.0, -0.5, -1.0], dtype=np.float32)
    device = DeviceRef.CPU()
    with Graph(
        "two_token_scores",
        input_types=[
            TensorType(DType.float32, list(two.shape), device),
            TensorType(DType.float32, list(vector.shape), device),
        ],
    ) as graph:
        graph.output(*(top_token_logit(value.tensor) for value in graph.inputs))
    rows, scalar = session.load(graph).execute(
        Buffer.from_numpy(two), Buffer.from_numpy(vector)
    )
    np.testing.assert_allclose(rows.to_numpy()[:, 0], [16.4, 17.0], atol=1e-3)
    assert scalar.to_numpy().shape == ()
    np.testing.assert_allclose(
        scalar.to_numpy(), reference_scores(vector), rtol=1e-5, atol=1e-5
    )


def test_the_score_builds_the_fused_op() -> None:
    # The score must run through the one fused kernel, not the old
    # three-reduction body.
    device = DeviceRef.CPU()
    input_type = TensorType(DType.float32, [2, 3, 8], device)
    with Graph("top_token_logit", input_types=[input_type]) as graph:
        graph.output(top_token_logit(graph.inputs[0].tensor))
    symbols = [
        mlir.StringAttr(op.attributes["symbol"]).value
        for op in graph._mlir_op.regions[0].blocks[0].operations
        if op.name == "mo.custom"
    ]
    assert "spec.top_token_logit" in symbols, symbols
