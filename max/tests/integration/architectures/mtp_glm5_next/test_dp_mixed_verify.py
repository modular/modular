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
"""A two-replica data-parallel verify keeps every replica's rows local.

At data parallelism each device runs one replica of the merged window: it
folds its own replica's accept, and a replica whose requests are all decode
rows must not read another replica's prompt row and take the chunk route.
The wiring's host slices run on a CPU graph, apart from the GPU-gated layer
tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn._graph_ops.state_space import kimi_delta
from max.pipelines.architectures.glm5_next.layers.kda import carries_prompt_row
from max.pipelines.speculative.gated_delta_rollback import (
    replica_accept_inputs,
)
from max.tensor.realization_context import ensure_context

DP = 2
DRAFTS = 5
WINDOW = DRAFTS + 1
PROMPT_TOKENS = 40
"""The prompt row's real tokens, before its drafts."""
HEAD_DIM = 128


def _patched_gfx950(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: "hip")
    monkeypatch.setattr(
        kimi_delta, "accelerator_architecture_name", lambda: "gfx950"
    )


def test_a_decode_only_replica_keeps_its_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replica 0 folds one decode request; replica 1 carries the prompt row.

    The batch's merged offsets are the whole window's, one copy per device.
    Each replica slices its own requests out of them, rebases them to its
    first row, and reads its prompt-row flag off its own token and row
    counts alone.
    """
    _patched_gfx950(monkeypatch)
    assert kimi_delta.kda_verify_commits_prompt_rows(
        HEAD_DIM, "safe", DType.float32
    )

    # Request 0 (replica 0) and 1 (replica 1) are decode rows: one token and
    # its drafts each. Request 2 (replica 1) is the prompt row.
    prompt_rows = PROMPT_TOKENS + DRAFTS
    merged = np.array(
        [0, WINDOW, 2 * WINDOW, 2 * WINDOW + prompt_rows], dtype=np.uint32
    )
    splits = np.array([0, 1, 3], dtype=np.int64)
    accepted = np.array([2, 0, 4], dtype=np.int64)

    cpu = DeviceRef.CPU()
    with (
        Graph(
            "dp_mixed_verify_replica_rows",
            input_types=[
                TensorType(DType.uint32, ["merged_len"], device=cpu),
                TensorType(DType.int64, [DP + 1], device=cpu),
                TensorType(DType.int64, ["batch_size"], device=cpu),
                # Each replica's token count, carried by the tensor's dim.
                TensorType(DType.uint32, ["tokens_0"], device=cpu),
                TensorType(DType.uint32, ["tokens_1"], device=cpu),
            ],
        ) as graph,
        ensure_context(),
    ):
        offsets, splits_in, accepted_in, tokens_0, tokens_1 = (
            inp.tensor for inp in graph.inputs
        )
        # One copy per device, as the DP verify stages them.
        width = ops.constant(DRAFTS, DType.int64, cpu)
        replicas = replica_accept_inputs(
            [offsets, offsets],
            [accepted_in, accepted_in],
            [width, width],
            splits_in,
            prefix="dp_mixed",
        )
        outputs: list[TensorValue] = []
        for replica, rows in enumerate(replicas):
            tokens = (tokens_0, tokens_1)[replica]
            outputs.append(rows.merged_offsets)
            outputs.append(rows.num_accepted)
            outputs.append(
                TensorValue(
                    carries_prompt_row(DRAFTS, tokens.shape[0], rows.batch_dim)
                )
            )
        graph.output(*outputs)

    # Only the values tell replica 0's decode-only rows from replica 1's
    # prompt row; the emitted slicing ops are the same either way.
    model = InferenceSession(devices=[CPU()]).load(graph)
    results = model.execute(
        _buffer(merged),
        _buffer(splits),
        _buffer(accepted),
        _buffer(np.zeros(WINDOW, dtype=np.uint32)),
        _buffer(np.zeros(WINDOW + prompt_rows, dtype=np.uint32)),
    )

    # Replica 0: its own request alone, rebased to row 0, and no prompt row.
    np.testing.assert_array_equal(_values(results[0]), [0, WINDOW])
    np.testing.assert_array_equal(_values(results[1]), accepted[0:1])
    assert not bool(_values(results[2])[0])

    # Replica 1: both of its requests, rebased to its first row, and the
    # prompt row past the decode width of two requests.
    np.testing.assert_array_equal(
        _values(results[3]), [0, WINDOW, WINDOW + prompt_rows]
    )
    np.testing.assert_array_equal(_values(results[4]), accepted[1:3])
    assert bool(_values(results[5])[0])


def _buffer(value: np.ndarray) -> Buffer:
    return Buffer.from_numpy(np.ascontiguousarray(value))


def _values(buffer: Buffer) -> np.ndarray:
    """The buffer's values, at least one-dimensional, so a flag reads alike."""
    return np.atleast_1d(np.asarray(buffer.to_numpy()))
