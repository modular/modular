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
"""Tests the overlap helper graphs an export builds: their positional ABI,
their names, and what they write when executed on CPU."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
from max._artifact.overlap_helpers import (
    _build_realize_future_tokens_inplace,
    _build_spec_realize_inplace_dp,
    spec_realize_mixed_inplace_graph_name,
)
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferValue, DeviceRef


def test_helper_graphs_compile_and_export() -> None:
    device = CPU()
    device_ref = DeviceRef.from_device(device)
    session = InferenceSession(devices=[device])

    graph = _build_realize_future_tokens_inplace(device_ref)
    compiled = session.compile(graph)
    with tempfile.NamedTemporaryFile(suffix=".mef") as mef_file:
        compiled.export_mef(mef_file.name)
        assert os.path.getsize(mef_file.name) > 0, (
            f"{graph.name} exported an empty MEF"
        )


def test_helper_graph_abi_is_stable() -> None:
    """Pin the producer↔consumer ABI (the engine consumer wires to exactly this
    signature). int64 throughout, 1D scalar-per-row for plain decode. A change
    here is a deliberate ABI break that must be coordinated with the engine-rt
    consumer."""
    device_ref = DeviceRef.from_device(CPU())

    # (dest_tokens[curr_batch], prev_generated_tokens[prev_batch],
    #  prev_to_curr_map[prev_batch]), all int64, rank 1. The destination buffer
    # is also the base and there is no tensor output, so slot 0 is a buffer.
    # The engine wires slot 0 to the persistent token buffer the forward reads.
    inplace = _build_realize_future_tokens_inplace(device_ref)
    assert inplace.name == "realize_future_tokens_inplace"
    assert len(inplace.inputs) == 3
    assert inplace.inputs[0].buffer.dtype == DType.int64
    assert inplace.inputs[0].buffer.rank == 1
    for inp in inplace.inputs[1:]:
        assert inp.tensor.dtype == DType.int64
        assert inp.tensor.rank == 1


# Tests that compile the same graphs share a shard group, so each graph
# compiles in one shard only.
@pytest.mark.shard_group("spec_dp")
@pytest.mark.parametrize(
    "counts",
    [
        (3,),
        (2, 1),
        (0, 3),
        (3, 0),
        (1, 0, 2, 0),
        (0, 0, 0, 3),
        (1, 0, 0, 1, 0, 0, 1, 0),
        (0, 0, 0, 0, 0, 0, 0, 3),
        (3, 0, 0, 0, 0, 0, 0, 0),
    ],
)
def test_spec_realize_inplace_dp_bumps_each_replicas_rows_only(
    counts: tuple[int, ...],
) -> None:
    """One global increment, sliced per replica onto every group's device.

    The block adapter's destinations stay per group and per device, so all
    groups of one device must share the same rows-portion — and no replica
    may see another's rows, including when it is empty.
    """
    dp = len(counts)
    per_replica = 8 // dp
    device = CPU()
    graph = _build_spec_realize_inplace_dp(
        [DeviceRef.from_device(device)] * 8, dp, kv_groups=2
    )
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(graph))
    tokens = np.zeros(3, dtype=np.int64)
    drafts = np.zeros((3, 3), dtype=np.int64)
    # Destinations are group-major, device-minor: entry g * 8 + d is device
    # d's, replica (d // per_replica)'s rows.
    caches = [
        np.full(counts[(i % 8) // per_replica], 10, dtype=np.uint32)
        for i in range(16)
    ]
    accepted = np.array([0, 2, 3, 1], dtype=np.int64)
    next_tokens = np.array([11, 12, 13, 14], dtype=np.int64)
    next_drafts = np.arange(12, dtype=np.int64).reshape(4, 3)
    mapping = np.array([2, 0, 3, 1], dtype=np.int64)
    splits = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    model.execute(
        Buffer.from_numpy(tokens),
        Buffer.from_numpy(drafts),
        *[Buffer.from_numpy(value) for value in caches],
        Buffer.from_numpy(accepted),
        Buffer.from_numpy(next_tokens),
        Buffer.from_numpy(next_drafts),
        Buffer.from_numpy(mapping),
        # A decode step's token offsets are its row indices.
        Buffer.from_numpy(mapping),
        Buffer.from_numpy(splits),
    )
    expected = np.array([13, 12, 11], dtype=np.uint32)
    for i, cache in enumerate(caches):
        replica = (i % 8) // per_replica
        np.testing.assert_array_equal(
            cache, expected[splits[replica] : splits[replica + 1]]
        )


@pytest.mark.shard_group("spec_dp")
def test_spec_realize_inplace_dp_places_a_mixed_step_token_by_offset() -> None:
    """Place a mixed step's bonus token where the packed token input holds it.

    Row 0 is a two-token prompt chunk, so the two decode rows after it start at
    offsets 2 and 3 rather than at their row indices. The drafts and the
    per-replica cache bump stay row-indexed, and a previous row the map dropped
    writes nothing.
    """
    dp = 2
    device = CPU()
    graph = _build_spec_realize_inplace_dp(
        [DeviceRef.from_device(device)] * 4,
        dp,
        kv_groups=1,
        next_draft_dtype=DType.int32,
    )
    assert graph.name == spec_realize_mixed_inplace_graph_name(dp, 1)
    # 2 dev0 destinations + 1 group * 4 devices + 4 prev inputs + the offsets
    # + the CPU replica bounds.
    assert len(graph.inputs) == 2 + 4 + 4 + 1 + 1
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(graph))
    tokens = np.array([100, 101, 200, 300], dtype=np.int64)
    drafts = np.zeros((3, 3), dtype=np.int64)
    # Replica 0 holds rows 0 and 1, replica 1 holds row 2.
    splits = np.array([0, 2, 3], dtype=np.int64)
    caches = [np.full(rows, 10, dtype=np.uint32) for rows in (2, 2, 1, 1)]
    accepted = np.array([0, 2, 1], dtype=np.int64)
    next_tokens = np.array([41, 42, 43], dtype=np.int64)
    next_drafts = np.arange(12, dtype=np.int32).reshape(4, 3)[:3]
    # Previous row 0 left the batch; rows 1 and 2 are current rows 1 and 2.
    mapping = np.array([3, 1, 2], dtype=np.int64)
    offsets = np.array([len(tokens), 2, 3], dtype=np.int64)
    model.execute(
        Buffer.from_numpy(tokens),
        Buffer.from_numpy(drafts),
        *[Buffer.from_numpy(cache) for cache in caches],
        Buffer.from_numpy(accepted),
        Buffer.from_numpy(next_tokens),
        Buffer.from_numpy(next_drafts),
        Buffer.from_numpy(mapping),
        Buffer.from_numpy(offsets),
        Buffer.from_numpy(splits),
    )
    assert list(tokens) == [100, 101, 42, 43]
    np.testing.assert_array_equal(drafts[1], [3, 4, 5])
    np.testing.assert_array_equal(drafts[2], [6, 7, 8])
    np.testing.assert_array_equal(drafts[0], [0, 0, 0])
    # Rows 1 and 2 take their own acceptance increment, sliced per replica.
    np.testing.assert_array_equal(caches[0], [10, 13])
    np.testing.assert_array_equal(caches[2], [12])


@pytest.mark.shard_group("spec_dp")
def test_spec_realize_mixed_inplace_scores_scatter_the_prev_rows_scores() -> (
    None
):
    """The `_scores` build scatters the scores the drafts' way.

    Row 0 is a two-token prompt chunk, so the decode rows after it start
    at offsets 2 and 3. The scores stay row-indexed like the drafts:
    rows 1 and 2 moved, and the prompt row keeps its base value. The
    previous step proposed four scores per row, the current step's
    destination holds three.
    """
    dp = 2
    device = CPU()
    graph = _build_spec_realize_inplace_dp(
        [DeviceRef.from_device(device)] * 4,
        dp,
        kv_groups=1,
        next_draft_dtype=DType.int32,
        draft_scores=True,
    )
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(graph))
    tokens = np.array([100, 101, 200, 300], dtype=np.int64)
    drafts = np.zeros((3, 3), dtype=np.int64)
    scores = np.full(9, -1.0, dtype=np.float32)
    # Replica 0 holds rows 0 and 1, replica 1 holds row 2.
    splits = np.array([0, 2, 3], dtype=np.int64)
    caches = [np.full(rows, 10, dtype=np.uint32) for rows in (2, 2, 1, 1)]
    accepted = np.array([0, 2, 1], dtype=np.int64)
    next_tokens = np.array([41, 42, 43], dtype=np.int64)
    next_drafts = np.arange(12, dtype=np.int32).reshape(3, 4)
    prev_scores = np.add.outer(
        np.arange(3, dtype=np.float32) * 10.0,
        np.arange(4, dtype=np.float32),
    )
    mapping = np.array([3, 1, 2], dtype=np.int64)
    offsets = np.array([len(tokens), 2, 3], dtype=np.int64)
    model.execute(
        Buffer.from_numpy(tokens),
        Buffer.from_numpy(drafts),
        Buffer.from_numpy(scores),
        *[Buffer.from_numpy(cache) for cache in caches],
        Buffer.from_numpy(accepted),
        Buffer.from_numpy(next_tokens),
        Buffer.from_numpy(next_drafts),
        Buffer.from_numpy(prev_scores),
        Buffer.from_numpy(mapping),
        Buffer.from_numpy(offsets),
        Buffer.from_numpy(splits),
    )
    # The prompt row keeps its base; the decode rows carry the leading
    # three scores of the mapped previous rows.
    rows = scores.reshape(3, 3)
    np.testing.assert_array_equal(rows[0], [-1.0, -1.0, -1.0])
    np.testing.assert_array_equal(rows[1], [10.0, 11.0, 12.0])
    np.testing.assert_array_equal(rows[2], [20.0, 21.0, 22.0])


def test_spec_realize_mixed_inplace_scores_abi_is_stable() -> None:
    """Pin the `_scores` build's positional ABI.

    The scores destination sits right after the drafts destination and the
    scores source right after the drafts source, so the engine's wiring table
    stays the drafts' with one insert per side.
    """
    devs = [DeviceRef.from_device(CPU())] * 4
    graph = _build_spec_realize_inplace_dp(
        devs,
        2,
        kv_groups=1,
        next_draft_dtype=DType.int32,
        draft_scores=True,
    )
    assert graph.name == "spec_realize_mixed_inplace_dp2_kv1_i32drafts_scores"
    # 3 dev0 destinations + 1 group * 4 devices + 5 prev inputs + the
    # offsets + the CPU replica bounds.
    assert len(graph.inputs) == 3 + 4 + 5 + 1 + 1
    assert graph.inputs[2].buffer.dtype == DType.float32
    assert len(graph.inputs[2].buffer.shape) == 1
    offsets = graph.inputs[12]
    assert offsets.tensor.dtype == DType.int64
    session = InferenceSession(devices=[CPU()])
    session.compile(graph)


def test_spec_realize_inplace_dp_without_scores_builds_the_base_graph() -> None:
    """Flag off costs nothing: the build declares no float32 pair, and its
    drafts scatter is pinned to the row map, not the offsets, by execution.
    A boot without per-row verify loads the same feed it always did.
    """
    devs = [DeviceRef.from_device(CPU())] * 4
    mixed_default = _build_spec_realize_inplace_dp(
        devs,
        2,
        kv_groups=1,
        next_draft_dtype=DType.int32,
        draft_scores=False,
    )
    assert mixed_default.name == "spec_realize_mixed_inplace_dp2_kv1_i32drafts"
    # 2 dev0 destinations + 1 group * 4 devices + 4 prev inputs + the
    # offsets + the CPU replica bounds.
    assert len(mixed_default.inputs) == 2 + 4 + 4 + 1 + 1
    assert not any(
        (inp.buffer if isinstance(inp, BufferValue) else inp.tensor).dtype
        == DType.float32
        for inp in mixed_default.inputs
    ), "the flag-off mixed build declares no float32 input"
    # The drafts scatter reads the row map, not the offsets: the map's
    # rows land where the map names them, wherever the offsets point.
    device = CPU()
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(mixed_default))
    tokens = np.array([100, 101, 200, 300], dtype=np.int64)
    drafts = np.zeros((3, 3), dtype=np.int64)
    row_splits = np.array([0, 2, 3], dtype=np.int64)
    caches = [np.full(rows, 10, dtype=np.uint32) for rows in (2, 2, 1, 1)]
    accepted = np.array([0, 2, 1], dtype=np.int64)
    bonus_tokens = np.array([41, 42, 43], dtype=np.int64)
    next_drafts = np.arange(12, dtype=np.int32).reshape(3, 4)[:3]
    mapping = np.array([3, 1, 2], dtype=np.int64)
    offsets = np.array([len(tokens), 2, 3], dtype=np.int64)
    model.execute(
        Buffer.from_numpy(tokens),
        Buffer.from_numpy(drafts),
        *[Buffer.from_numpy(cache) for cache in caches],
        Buffer.from_numpy(accepted),
        Buffer.from_numpy(bonus_tokens),
        Buffer.from_numpy(next_drafts),
        Buffer.from_numpy(mapping),
        Buffer.from_numpy(offsets),
        Buffer.from_numpy(row_splits),
    )
    np.testing.assert_array_equal(drafts[1], [4, 5, 6])
    np.testing.assert_array_equal(drafts[2], [8, 9, 10])
    np.testing.assert_array_equal(drafts[0], [0, 0, 0])
