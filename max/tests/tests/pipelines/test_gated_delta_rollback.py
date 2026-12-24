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
"""The data-parallel accept cut, one replica's share per device.

A per-row GLM-5.3-Flash rollback cuts a verify's batch-wide accept at the
host splits, so each replica plans its own rows in its own frame. The cut
only builds graph values, so the cases trace it without a compile; the
state rollback the cut feeds has its own GPU tests under
``mtp_glm5_next``.
"""

from __future__ import annotations

import pytest
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.speculative.gated_delta_rollback import (
    replica_accept_inputs,
)

_CPU = DeviceRef.CPU()
_REPLICAS = 2
_BATCH = 4


def test_a_replica_cut_slices_its_own_share_and_batch_dim() -> None:
    """Two replicas cut at different splits: each gets its own merged
    draft slice under its own batch dim, on its own device."""
    with Graph(
        "replica_accept_inputs",
        input_types=[
            *(TensorType(DType.int64, [_BATCH + 1], _CPU) for _ in range(2)),
            *(TensorType(DType.int64, [_BATCH], _CPU) for _ in range(2)),
            *(TensorType(DType.int64, [], _CPU) for _ in range(2)),
            *(TensorType(DType.int64, [_BATCH], _CPU) for _ in range(2)),
            TensorType(DType.int64, [_REPLICAS + 1], _CPU),
        ],
    ) as graph:
        tensors = [value.tensor for value in graph.inputs]
        offsets = tensors[0:2]
        accepted = tensors[2:4]
        drafts = tensors[4:6]
        merged = tensors[6:8]
        splits = tensors[8]
        got = replica_accept_inputs(
            offsets,
            accepted,
            drafts,
            splits,
            prefix="rollback",
            merged_drafts_per_dev=merged,
        )
        graph.output()
    assert [str(replica.batch_dim) for replica in got] == [
        f"rollback_batch_{index}" for index in range(_REPLICAS)
    ]
    for index, replica in enumerate(got):
        assert replica.device == _CPU
        assert [str(dim) for dim in replica.merged_offsets.shape] == [
            f"rollback_offsets_{index}"
        ]
        assert replica.num_accepted.shape == [replica.batch_dim]
        assert replica.num_draft_tokens.shape == []
        assert replica.merged_drafts is not None
        assert replica.merged_drafts.shape == [replica.batch_dim]


def test_a_replica_cut_refuses_mismatched_device_counts() -> None:
    """A per-device list of another length names every list's count."""
    with Graph(
        "replica_accept_inputs_bad_lengths",
        input_types=[
            TensorType(DType.int64, [_BATCH + 1], _CPU),
            TensorType(DType.int64, [_BATCH], _CPU),
            TensorType(DType.int64, [], _CPU),
            TensorType(DType.int64, [_REPLICAS + 1], _CPU),
        ],
    ) as graph:
        offsets, accepted, drafts, splits = (
            value.tensor for value in graph.inputs
        )
        with pytest.raises(ValueError, match="one value per device"):
            replica_accept_inputs(
                [offsets, offsets], [accepted], [drafts], splits
            )
