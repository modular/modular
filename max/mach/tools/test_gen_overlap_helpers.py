# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Smoke test for the overlap decode-feedback helper graph builders.

Verifies that `realize_future_tokens_inplace` compiles and exports to a non-empty MEF. Runs on CPU so it needs no accelerator.
Guards against graph ABI drift in the producer (DISTINF-146/138); the GPU load +
execution path is covered by the engine-benchmark integration run.
"""

from __future__ import annotations

import os
import tempfile
import unittest.mock
from collections.abc import Callable, Sequence
from pathlib import Path

import GenOverlapHelpers
import numpy as np
import pytest
from GenOverlapHelpers import (
    export_beside,
    export_spec_feeds,
    shared_cache_feed,
)
from max._artifact.overlap_helpers import (
    SpecFeed,
    _build_realize_future_tokens_inplace,
    _build_spec_realize_inplace,
    _build_spec_realize_inplace_dp,
    spec_realize_inplace_dp_graph_name,
    spec_realize_inplace_graph_name,
    spec_realize_mixed_inplace_graph_name,
)
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferValue, DeviceRef, Graph
from max.nn.kv_cache import MLAKVCacheParams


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


def test_spec_realize_inplace_abi_is_stable() -> None:
    """Pin the fused spec feed's positional ABI.

    ``engine-rt`` wires this map by index — destinations first (tokens, drafts,
    then ``cache_lengths`` group-major and device-minor), then the previous
    step's three outputs and the row remap. Getting the order wrong scatters a
    bonus token into a cache-length buffer, which is silent, so the order is
    pinned here rather than left to the two sides to agree on.
    """
    device_ref = DeviceRef.from_device(CPU())
    graph = _build_spec_realize_inplace([device_ref], kv_groups=2)
    assert graph.name == "spec_realize_inplace_tp1_kv2_narrow"
    # 2 dev0 destinations + 2 groups * 1 device + 4 prev inputs.
    assert len(graph.inputs) == 2 + 2 + 4
    assert graph.inputs[0].buffer.dtype == DType.int64  # tokens
    assert graph.inputs[0].buffer.rank == 1
    assert graph.inputs[1].buffer.dtype == DType.int64  # draft tokens
    assert graph.inputs[1].buffer.rank == 2
    for cache in graph.inputs[2:4]:
        assert cache.buffer.dtype == DType.uint32
        assert cache.buffer.rank == 1
    num_accepted, next_tokens, next_draft, prev_to_curr = graph.inputs[4:]
    assert num_accepted.tensor.dtype == DType.int64
    assert num_accepted.tensor.rank == 1
    assert next_tokens.tensor.rank == 1
    assert next_draft.tensor.rank == 2
    # The previous step proposed K; this one may verify fewer.
    assert str(next_draft.tensor.shape[1]) == "prev_k"
    assert str(graph.inputs[1].buffer.shape[1]) == "k"
    assert prev_to_curr.tensor.rank == 1


@pytest.mark.parametrize("k", [2, 4])
def test_spec_realize_inplace_feeds_the_leading_drafts(k: int) -> None:
    """A step verifying ``k`` of the previous step's 4 proposals takes the
    leading ``k`` of each, row-mapped; at ``k == 4`` it takes them all.
    """
    device = CPU()
    graph = _build_spec_realize_inplace(
        [DeviceRef.from_device(device)], kv_groups=1
    )
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(graph))
    tokens = np.zeros(2, dtype=np.int64)
    drafts = np.zeros((2, k), dtype=np.int64)
    cache = np.full(2, 10, dtype=np.uint32)
    next_drafts = np.arange(8, dtype=np.int64).reshape(2, 4)
    model.execute(
        Buffer.from_numpy(tokens),
        Buffer.from_numpy(drafts),
        Buffer.from_numpy(cache),
        Buffer.from_numpy(np.array([1, 3], dtype=np.int64)),
        Buffer.from_numpy(np.array([20, 21], dtype=np.int64)),
        Buffer.from_numpy(next_drafts),
        Buffer.from_numpy(np.array([1, 0], dtype=np.int64)),
    )
    np.testing.assert_array_equal(tokens, [21, 20])
    np.testing.assert_array_equal(drafts, next_drafts[[1, 0], :k])
    np.testing.assert_array_equal(cache, [14, 12])


def test_spec_realize_inplace_advances_each_rows_positions() -> None:
    """The positions build shifts every axis of a row's window by the tokens
    the previous step committed for it; a row with no previous match stays.
    """
    device = CPU()
    graph = _build_spec_realize_inplace(
        [DeviceRef.from_device(device)], kv_groups=1, positions=True
    )
    assert graph.name == "spec_realize_inplace_tp1_kv1_positions_narrow"
    assert len(graph.inputs) == 2 + 1 + 1 + 4
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(graph))
    k = 2
    tokens = np.zeros(3, dtype=np.int64)
    drafts = np.zeros((3, k), dtype=np.int64)
    cache = np.full(3, 10, dtype=np.uint32)
    positions = np.tile(np.arange(3 * (k + 1), dtype=np.int64), (3, 1))
    expected = positions.copy()
    model.execute(
        Buffer.from_numpy(tokens),
        Buffer.from_numpy(drafts),
        Buffer.from_numpy(cache),
        Buffer.from_numpy(positions),
        Buffer.from_numpy(np.array([1, 2], dtype=np.int64)),
        Buffer.from_numpy(np.array([20, 21], dtype=np.int64)),
        Buffer.from_numpy(np.zeros((2, k), dtype=np.int64)),
        # Previous rows 0 and 1 are current rows 2 and 0; row 1 is new.
        Buffer.from_numpy(np.array([2, 0], dtype=np.int64)),
    )
    expected[:, 0 : k + 1] += 3
    expected[:, 2 * (k + 1) :] += 2
    np.testing.assert_array_equal(positions, expected)
    np.testing.assert_array_equal(cache, [13, 10, 12])


def test_spec_realize_inplace_scales_destinations_with_tp() -> None:
    """Every shard's `cache_lengths` replica is a destination.

    Feeding device 0 alone is what kept spec overlap off tensor parallelism: the
    other shards' caches would stay at the host's unbumped value while the
    scheduler, which stops bumping them once overlap is active, expects this
    graph to do it.
    """
    dev0 = DeviceRef.GPU(0)
    dev1 = DeviceRef.GPU(1)
    tp1 = _build_spec_realize_inplace([dev0], kv_groups=2)
    tp2 = _build_spec_realize_inplace([dev0, dev1], kv_groups=2)
    assert len(tp2.inputs) - len(tp1.inputs) == 2  # one extra replica per group
    # Group-major, device-minor: g0d0, g0d1, g1d0, g1d1.
    devices = [tp2.inputs[2 + i].buffer.device for i in range(4)]
    assert devices == [dev0, dev1, dev0, dev1]


def test_spec_realize_inplace_name_separates_tp_from_kv_groups() -> None:
    """The name is the geometry check; the input count cannot be.

    TP and the KV-group count reach the input list only as a product, so a
    ``--tp 2 --kv-groups 1`` helper declares exactly the inputs a TP1/two-group
    model expects while placing its two cache destinations on different devices.
    ``engine-rt`` rebuilds this name from the geometry it serves and requires the
    MEF to declare it, so the two must not collide.
    """
    dev0 = DeviceRef.GPU(0)
    dev1 = DeviceRef.GPU(1)
    tp2_kv1 = _build_spec_realize_inplace([dev0, dev1], kv_groups=1)
    tp1_kv2 = _build_spec_realize_inplace([dev0], kv_groups=2)

    assert len(tp2_kv1.inputs) == len(tp1_kv2.inputs)
    assert tp2_kv1.name != tp1_kv2.name
    assert tp2_kv1.name == spec_realize_inplace_graph_name(2, 1)
    assert tp1_kv2.name == spec_realize_inplace_graph_name(1, 2)
    # And the placement the shared arity hides: replicas across shards for TP2,
    # both on device 0 for the two-group single-shard build.
    assert [inp.buffer.device for inp in tp2_kv1.inputs[2:4]] == [dev0, dev1]
    assert [inp.buffer.device for inp in tp1_kv2.inputs[2:4]] == [dev0, dev0]


def test_spec_realize_inplace_name_survives_mef_export() -> None:
    """The exported MEF must declare the geometry name, not just the graph.

    ``engine-rt``'s startup check reaches the submodel by name through
    ``findModelByName``, and fails closed when it is absent — so a name that
    did not survive export would stop every valid configuration from booting,
    not just the mismatched ones this guards against.
    """
    device = CPU()
    session = InferenceSession(devices=[device])
    graph = _build_spec_realize_inplace(
        [DeviceRef.from_device(device)], kv_groups=2
    )
    with tempfile.NamedTemporaryFile(suffix=".mef") as mef_file:
        session.compile(graph).export_mef(mef_file.name)
        reloaded = session.compile(mef_file.name)
        assert set(session.init_all(reloaded)) == {
            spec_realize_inplace_graph_name(1, 2)
        }


# Tests that compile the same graphs share a shard group, so each graph
# compiles in one shard only.
@pytest.mark.shard_group("m3_dp")
@pytest.mark.parametrize("dp", [1, 2, 4, 8])
def test_m3_dp_feedback_uses_unique_replica_local_destinations(dp: int) -> None:
    device = DeviceRef.from_device(CPU())
    graph = shared_cache_feed(8, dp).build()([device] * 8)
    assert graph.name == f"m3_dp{dp}_spec_realize_inplace"
    assert len(graph.inputs) == 15
    for i in range(8):
        cache = graph.inputs[2 + i].buffer
        assert cache.dtype == DType.uint32
        assert str(cache.shape[0]) == f"replica_{i // (8 // dp)}_batch"
    assert graph.inputs[14].tensor.shape[0] == dp + 1
    session = InferenceSession(devices=[CPU()])
    session.compile(graph)


@pytest.mark.shard_group("m3_dp")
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
def test_m3_dp_feedback_remaps_across_replicas_and_handles_empty_replicas(
    counts: tuple[int, ...],
) -> None:
    dp = len(counts)
    per_replica = 8 // dp
    device = CPU()
    graph = shared_cache_feed(8, dp).build()(
        [DeviceRef.from_device(device)] * 8
    )
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(graph))
    tokens = np.zeros(3, dtype=np.int64)
    drafts = np.zeros((3, 3), dtype=np.int64)
    caches = [
        np.full(counts[i // per_replica], 10, dtype=np.uint32) for i in range(8)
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
        Buffer.from_numpy(splits),
    )
    np.testing.assert_array_equal(tokens, [12, 14, 11])
    np.testing.assert_array_equal(drafts, next_drafts[[1, 3, 0]])
    expected = np.array([13, 12, 11], dtype=np.uint32)
    for i, cache in enumerate(caches):
        replica = i // per_replica
        np.testing.assert_array_equal(
            cache, expected[splits[replica] : splits[replica + 1]]
        )


@pytest.mark.shard_group("m3_dp")
def test_m3_dp_scores_abi_is_stable() -> None:
    """Pin the shared-cache `_scores` build's positional ABI.

    The scores destination sits right after the drafts destination and
    the scores source right after the drafts source, the same inserts the
    block DP build takes, so the engine's wiring table stays the drafts'
    with one insert per side; the name carries the ``_scores`` suffix
    because the two extra inputs are the only arity a per-row boot adds.
    """
    device = DeviceRef.from_device(CPU())
    graph = shared_cache_feed(8, 2, draft_scores=True).build()([device] * 8)
    assert graph.name == "m3_dp2_spec_realize_inplace_scores"
    # 3 dev0 destinations + 8 cache buffers + 5 prev inputs + splits.
    assert len(graph.inputs) == 17
    assert graph.inputs[2].buffer.dtype == DType.float32
    # Flat: a 2-D f32 store vectorizes to 32-byte accesses at a k*4-byte
    # row stride, which misaligns when k is not a multiple of eight.
    assert len(graph.inputs[2].buffer.shape) == 1
    for i in range(8):
        cache = graph.inputs[3 + i].buffer
        assert cache.dtype == DType.uint32
    (
        num_accepted,
        _next_tokens,
        _next_drafts,
        prev_scores,
        _prev_to_curr,
        splits,
    ) = graph.inputs[11:]
    assert num_accepted.tensor.dtype == DType.int64
    assert prev_scores.tensor.dtype == DType.float32
    assert str(prev_scores.tensor.shape[1]) == "prev_k"
    assert splits.tensor.shape[0] == 3
    session = InferenceSession(devices=[CPU()])
    session.compile(graph)


@pytest.mark.shard_group("m3_dp")
def test_m3_dp_scores_scatter_the_prev_rows_scores() -> None:
    """The scores scatter flat by the same row map and the same skip.

    The fused graph this feed serves proposes as many drafts as it
    verifies, so the previous step's scores are k-wide like its drafts.
    Row 1 moved to current row 0, row 2 moved to row 1; row 0 left the
    batch. A scatter that pairs scores with the wrong rows fails on the
    values.
    """
    device = CPU()
    graph = shared_cache_feed(8, 2, draft_scores=True).build()(
        [DeviceRef.from_device(device)] * 8
    )
    session = InferenceSession(devices=[device])
    model = session.init(session.compile(graph))
    tokens = np.zeros(3, dtype=np.int64)
    drafts = np.zeros((3, 3), dtype=np.int64)
    scores = np.full(9, -1.0, dtype=np.float32)
    caches = [
        np.full(rows, 10, dtype=np.uint32) for rows in (2, 2, 2, 2, 1, 1, 1, 1)
    ]
    accepted = np.array([0, 2, 1], dtype=np.int64)
    next_tokens = np.array([41, 42, 43], dtype=np.int64)
    next_drafts = np.arange(9, dtype=np.int64).reshape(3, 3)
    prev_scores = np.add.outer(
        np.arange(3, dtype=np.float32) * 10.0,
        np.arange(3, dtype=np.float32),
    )
    mapping = np.array([3, 0, 1], dtype=np.int64)
    splits = np.array([0, 2, 3], dtype=np.int64)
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
        Buffer.from_numpy(splits),
    )
    # Row 0 left the batch, so current row 2 keeps its base; rows 0 and 1
    # carry the scores of the mapped previous rows.
    rows = scores.reshape(3, 3)
    np.testing.assert_array_equal(rows[0], [10.0, 11.0, 12.0])
    np.testing.assert_array_equal(rows[1], [20.0, 21.0, 22.0])
    np.testing.assert_array_equal(rows[2], [-1.0, -1.0, -1.0])


def test_m3_dp_without_scores_builds_the_base_graph() -> None:
    """Flag off costs nothing: the default build is the base graph, exactly.

    The input list is pinned as the base build's — the same count, the
    same dtypes and shapes in the same order, and no float32 pair — so a
    boot without per-row verify loads the same helper it always did.
    """
    device = DeviceRef.from_device(CPU())
    default = shared_cache_feed(8, 2).build()([device] * 8)
    assert default.name == "m3_dp2_spec_realize_inplace"
    assert len(default.inputs) == 15
    assert not any(
        (inp.buffer if isinstance(inp, BufferValue) else inp.tensor).dtype
        == DType.float32
        for inp in default.inputs
    ), "the flag-off build declares no float32 input"


def test_a_per_row_export_arms_the_dp_feed_with_scores() -> None:
    """A per-row DP block export's engine reads the scores from its own
    feed, so the export arms that feed rather than only the shared one."""
    feed, shared = export_spec_feeds(
        unittest.mock.MagicMock(spec=MLAKVCacheParams),
        n_devices=8,
        data_parallel_degree=8,
        next_draft_dtype=DType.int32,
        may_share_cache_lengths=False,
        kv_groups=6,
        per_row_verify=True,
    )
    assert feed == SpecFeed(
        tp=8,
        kv_groups=6,
        dp=8,
        next_draft_dtype=DType.int32,
        draft_scores=True,
    )
    assert shared is None
    devices = [DeviceRef.CPU()] * 8
    assert feed.build()(devices).name == spec_realize_inplace_dp_graph_name(
        8, 6, DType.int32, draft_scores=True
    )


def test_a_per_row_tensor_parallel_export_scores_only_the_shared_feed() -> None:
    """The tensor-parallel feed has no scores destination and its engine
    loads it without them, so a per-row export at one replica arms the
    scores on the shared-cache feed alone."""
    feed, shared = export_spec_feeds(
        unittest.mock.MagicMock(spec=MLAKVCacheParams),
        n_devices=8,
        data_parallel_degree=1,
        next_draft_dtype=DType.int64,
        may_share_cache_lengths=True,
        kv_groups=1,
        per_row_verify=True,
    )
    assert feed == SpecFeed(tp=8, kv_groups=1)
    assert shared == shared_cache_feed(8, 1, draft_scores=True)
    devices = [DeviceRef.CPU()] * 8
    assert feed.build()(devices).name == spec_realize_inplace_graph_name(8, 1)


def test_spec_realize_inplace_dp_abi_is_stable() -> None:
    """Pin the DP fused spec feed's positional ABI.

    The destination order is the TP build's unchanged — tokens, drafts, then
    each group's cache lengths group-major and device-minor — so the engine's
    wiring table is shared. What differs is the cache destinations' shape
    (one replica's rows, not the global batch) and the one extra input after
    the row remap: the CPU replica bounds the increments are sliced by.
    """
    device = DeviceRef.from_device(CPU())
    graph = _build_spec_realize_inplace_dp([device] * 8, 8, kv_groups=3)
    assert graph.name == spec_realize_inplace_dp_graph_name(8, 3)
    assert graph.name == "spec_realize_inplace_dp8_kv3_narrow"
    # 2 dev0 destinations + 3 groups * 8 devices + 4 prev inputs + splits.
    assert len(graph.inputs) == 2 + 3 * 8 + 4 + 1
    assert graph.inputs[0].buffer.dtype == DType.int64  # tokens
    assert graph.inputs[0].buffer.rank == 1
    assert graph.inputs[1].buffer.dtype == DType.int64  # draft tokens
    assert graph.inputs[1].buffer.rank == 2
    for i, cache in enumerate(graph.inputs[2 : 2 + 3 * 8]):
        assert cache.buffer.dtype == DType.uint32
        assert cache.buffer.rank == 1
        # Group-major, device-minor, each destination shaped by its device's
        # replica's rows: one device per replica at dp 8.
        assert str(cache.buffer.shape[0]) == f"replica_{i % 8}_batch"
    num_accepted, next_tokens, next_draft, prev_to_curr, splits = graph.inputs[
        26:
    ]
    for inp in (num_accepted, next_tokens, next_draft, prev_to_curr, splits):
        assert inp.tensor.dtype == DType.int64
    assert splits.tensor.rank == 1
    assert splits.tensor.shape[0] == 9
    session = InferenceSession(devices=[CPU()])
    session.compile(graph)


def test_spec_realize_inplace_dp_name_separates_from_the_tp_build() -> None:
    """A DP8 build declares the TP8 build's arity at a different geometry.

    ``--dp 8 --kv-groups 1`` and a TP8/one-group helper both declare ten
    cache destinations, but the DP build's hold one replica's rows and take
    a splits input. Only the name can tell the engine it was handed the
    wrong one, so the two builds at the same device count must not collide.
    """
    devs = [DeviceRef.GPU(i) for i in range(8)]
    dp = _build_spec_realize_inplace_dp(devs, 8, kv_groups=1)
    tp = _build_spec_realize_inplace(devs, kv_groups=1)
    assert dp.name != tp.name
    assert len(dp.inputs) == len(tp.inputs) + 1
    assert dp.name == spec_realize_inplace_dp_graph_name(8, 1)
    assert tp.name == spec_realize_inplace_graph_name(8, 1)
    # The DP build's cache destinations are shaped by their replica's rows.
    assert str(dp.inputs[2].buffer.shape[0]) == "replica_0_batch"
    assert str(tp.inputs[2].buffer.shape[0]) == "curr_batch"
    assert _build_spec_realize_inplace_dp(devs, 4, kv_groups=1).name == (
        spec_realize_inplace_dp_graph_name(4, 1)
    )
    assert (
        str(
            _build_spec_realize_inplace_dp(devs, 4, kv_groups=1)
            .inputs[2]
            .buffer.shape[0]
        )
        == "replica_0_batch"
    )


def test_spec_realize_inplace_dp_int32_drafts_widen_at_the_scatter() -> None:
    """DeepSeek-V4.1's feed takes int32 drafts and lands them int64.

    The fused V4.1 graph emits ``next_draft_tokens`` (output2) as int32
    while its ``draft_tokens`` input slot is int64 like every engine's, so
    the helper's draft source widens and nothing else moves: the same
    arity, the same int64 destinations. The name is the one thing that
    changes, because the arity cannot tell an int32-draft helper from an
    int64 one and a mismatched build must fail at boot, not in the feed.
    """
    devs = [DeviceRef.from_device(CPU())] * 4
    default = _build_spec_realize_inplace_dp(devs, 4, kv_groups=6)
    i32 = _build_spec_realize_inplace_dp(
        devs, 4, kv_groups=6, next_draft_dtype=DType.int32
    )
    assert default.name == "spec_realize_inplace_dp4_kv6_narrow"
    assert i32.name == "spec_realize_inplace_dp4_kv6_i32drafts_narrow"
    assert len(i32.inputs) == len(default.inputs)
    # The destinations are the engine's own draft input: int64 either way.
    assert i32.inputs[1].buffer.dtype == DType.int64
    # The draft source is the one input that moved (destination inputs run
    # 0..25 at dp4/kv6, then num_accepted, next_tokens, drafts); the token
    # source and the row map stay the engine's int64.
    assert i32.inputs[28].tensor.dtype == DType.int32
    assert i32.inputs[26].tensor.dtype == DType.int64
    assert i32.inputs[27].tensor.dtype == DType.int64
    session = InferenceSession(devices=[CPU()])
    session.compile(i32)


def test_spec_realize_inplace_dp_default_builds_the_int64_feed() -> None:
    """The default draft dtype is the engine's token dtype, unchanged.

    ``--next-draft-dtype`` exists for V4.1's int32 output; a build that
    passes nothing must produce the int64 feed every current model loads,
    byte for byte.
    """
    devs = [DeviceRef.from_device(CPU())] * 4
    default = _build_spec_realize_inplace_dp(devs, 4, kv_groups=6)
    explicit = _build_spec_realize_inplace_dp(
        devs, 4, kv_groups=6, next_draft_dtype=DType.int64
    )
    assert str(default) == str(explicit)
    assert default.inputs[28].tensor.dtype == DType.int64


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
        packed_token_offsets=True,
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


_GENERIC_NAMES = [
    "overlap-realize-future-tokens-inplace.mef",
    "overlap-realize-draft-tokens.mef",
    "overlap-update-cache-lengths.mef",
    "overlap-realize-spec-next-tokens.mef",
]


def _recorded_export_beside(
    monkeypatch: pytest.MonkeyPatch,
    model: Path,
    spec_feed: SpecFeed | None,
    shared_feed: SpecFeed | None = None,
    device_ids: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7),
    alone: bool = True,
) -> dict[str, tuple[int, Callable[[list[DeviceRef]], Graph]]]:
    """Runs ``export_beside`` with the compile stubbed out, and returns each
    file it wrote with the device count and builder it compiled it with. Every
    helper must compile on the first of ``device_ids`` it spans."""
    calls: dict[str, tuple[int, Callable[[list[DeviceRef]], Graph]]] = {}

    def record(
        device: str,
        ids: Sequence[int],
        build: Callable[[list[DeviceRef]], Graph],
        path: Path,
    ) -> None:
        assert device == "gpu"
        assert list(ids) == list(device_ids[: len(ids)]), ids
        path.write_bytes(b"mef")
        calls[path.name] = (len(ids), build)

    monkeypatch.setattr(GenOverlapHelpers, "_export", record)
    written = export_beside(
        model,
        device="gpu",
        device_ids=device_ids,
        spec_feed=spec_feed,
        shared_feed=shared_feed,
    )
    assert all(path.parent == model.parent for path in written)
    assert not alone or sorted(
        path.name for path in model.parent.iterdir()
    ) == sorted(path.name for path in written), (
        "every helper lands under its own name, with no temporary file left"
    )
    # Each helper is compiled to a temporary name and renamed into place.
    return {
        path.name: calls.pop(f".{path.name}.{os.getpid()}.tmp")
        for path in written
    }


def _generic(stem: str) -> list[str]:
    return [f"{stem}.{name}" for name in _GENERIC_NAMES]


def test_export_beside_writes_each_export_its_own_generic_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _recorded_export_beside(monkeypatch, tmp_path / "g31.mef", None)
    assert list(calls) == _generic("g31")
    assert {n_devices for n_devices, _ in calls.values()} == {1}


def test_export_beside_leaves_another_exports_helpers_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _recorded_export_beside(monkeypatch, tmp_path / "gpu.mef", None)
    (tmp_path / _generic("gpu")[0]).write_bytes(b"gpu build")
    calls = _recorded_export_beside(
        monkeypatch, tmp_path / "other.mef", None, alone=False
    )
    assert (tmp_path / _generic("gpu")[0]).read_bytes() == b"gpu build"
    assert not (tmp_path / _GENERIC_NAMES[0]).exists()
    assert list(calls) == _generic("other")


def test_export_beside_compiles_on_the_exports_own_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `_recorded_export_beside` asserts that each helper's devices are the
    # first of the pinned ids it spans: single-device helpers on GPU 4, the
    # TP2 feed on GPUs 4 and 5, never on GPUs 0 and 1.
    calls = _recorded_export_beside(
        monkeypatch,
        tmp_path / "pinned.mef",
        SpecFeed(tp=2, kv_groups=2),
        device_ids=(4, 5),
    )
    assert calls["pinned.overlap-spec-realize-inplace.mef"][0] == 2
    assert calls["pinned.overlap-realize-future-tokens-inplace.mef"][0] == 1


def test_export_beside_sizes_the_spec_feed_from_the_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _recorded_export_beside(
        monkeypatch, tmp_path / "g31-spec.mef", SpecFeed(tp=2, kv_groups=2)
    )
    feed = "g31-spec.overlap-spec-realize-inplace.mef"
    assert list(calls) == [*_generic("g31-spec"), feed]
    n_devices, build = calls[feed]
    assert n_devices == 2
    graph = build([DeviceRef.GPU(0), DeviceRef.GPU(1)])
    assert graph.name == spec_realize_inplace_graph_name(2, 2)


def test_export_beside_adds_the_shared_cache_feed_beside_the_spec_feed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _recorded_export_beside(
        monkeypatch,
        tmp_path / "glm.mef",
        SpecFeed(tp=8, kv_groups=1),
        shared_cache_feed(8, 1),
    )
    n_devices, build = calls["glm.overlap-spec-realize-shared-inplace.mef"]
    assert n_devices == 8
    assert (
        build([DeviceRef.GPU(i) for i in range(8)]).name
        == "m3_dp1_spec_realize_inplace"
    )
    assert "glm.overlap-spec-realize-inplace.mef" in calls


def test_export_beside_adds_the_mixed_feed_for_int32_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _recorded_export_beside(
        monkeypatch,
        tmp_path / "v41.mef",
        SpecFeed(tp=8, kv_groups=6, dp=8, next_draft_dtype=DType.int32),
    )
    devices = [DeviceRef.GPU(i) for i in range(8)]
    n_devices, build = calls["v41.overlap-spec-realize-inplace.mef"]
    assert n_devices == 8
    assert build(devices).name == spec_realize_inplace_dp_graph_name(
        8, 6, DType.int32
    )
    n_devices, mixed = calls["v41.overlap-spec-realize-mixed-inplace.mef"]
    assert n_devices == 8
    assert mixed(devices).name == spec_realize_mixed_inplace_graph_name(8, 6)


@pytest.mark.parametrize(
    "feed, name",
    [
        (SpecFeed(tp=2, kv_groups=3), spec_realize_inplace_graph_name(2, 3)),
        (
            SpecFeed(tp=8, kv_groups=3, dp=8),
            spec_realize_inplace_dp_graph_name(8, 3),
        ),
        (
            shared_cache_feed(8, 2),
            "m3_dp2_spec_realize_inplace",
        ),
    ],
)
def test_spec_feed_builds_the_graph_its_geometry_names(
    feed: SpecFeed, name: str
) -> None:
    devices = [DeviceRef.GPU(i) for i in range(feed.tp)]
    assert feed.build()(devices).name == name
    assert feed.mixed_build() is None


@pytest.mark.shard_group("spec_dp")
def test_spec_realize_inplace_dp_scores_scatter_the_prev_rows_scores() -> None:
    """The scores take the drafts' path: same row map, same trim, same skip.

    Row 1 moved to current row 0, row 2 moved to row 1; row 0 left the
    batch. The previous step proposed four scores per row, the current
    step's destination holds three. A scatter that pairs scores with the
    wrong rows, or trims at the wrong width, fails on the values.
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
    scores = np.full(9, -1.0, dtype=np.float32)
    tokens = np.zeros(3, dtype=np.int64)
    drafts = np.zeros((3, 3), dtype=np.int64)
    caches = [np.full(rows, 10, dtype=np.uint32) for rows in (2, 2, 1, 1)]
    accepted = np.array([0, 2, 1], dtype=np.int64)
    next_tokens = np.array([41, 42, 43], dtype=np.int64)
    next_drafts = np.arange(12, dtype=np.int32).reshape(3, 4)
    prev_scores = np.add.outer(
        np.arange(3, dtype=np.float32) * 10.0,
        np.arange(4, dtype=np.float32),
    )
    mapping = np.array([3, 0, 1], dtype=np.int64)
    splits = np.array([0, 2, 3], dtype=np.int64)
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
        Buffer.from_numpy(splits),
    )
    # Row 0 left the batch, so current row 2 keeps its base; rows 0 and 1
    # carry the leading three scores of the mapped previous rows.
    rows = scores.reshape(3, 3)
    np.testing.assert_array_equal(rows[0], [10.0, 11.0, 12.0])
    np.testing.assert_array_equal(rows[1], [20.0, 21.0, 22.0])
    np.testing.assert_array_equal(rows[2], [-1.0, -1.0, -1.0])


@pytest.mark.shard_group("spec_dp")
def test_spec_realize_mixed_inplace_scores_scatter_the_prev_rows_scores() -> (
    None
):
    """The packed (mixed) `_scores` build scatters the scores the same way.

    Row 0 is a two-token prompt chunk, so the decode rows after it start
    at offsets 2 and 3. The scores stay row-indexed like the drafts:
    rows 1 and 2 moved, and the prompt row keeps its base value.
    """
    dp = 2
    device = CPU()
    graph = _build_spec_realize_inplace_dp(
        [DeviceRef.from_device(device)] * 4,
        dp,
        kv_groups=1,
        next_draft_dtype=DType.int32,
        packed_token_offsets=True,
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


def test_spec_realize_inplace_dp_scores_abi_is_stable() -> None:
    """Pin the `_scores` build's positional ABI.

    The scores destination sits right after the drafts destination and the
    scores source right after the drafts source, so the engine's wiring table
    stays the drafts' with one insert per side; the name carries the
    ``_scores`` suffix because the two extra inputs are the only arity a
    per-row boot adds.
    """
    devs = [DeviceRef.from_device(CPU())] * 4
    graph = _build_spec_realize_inplace_dp(
        devs, 4, kv_groups=6, next_draft_dtype=DType.int32, draft_scores=True
    )
    assert graph.name == "spec_realize_inplace_dp4_kv6_i32drafts_scores_narrow"
    # 3 dev0 destinations + 6 groups * 4 devices + 5 prev inputs + splits.
    assert len(graph.inputs) == 3 + 6 * 4 + 5 + 1
    assert graph.inputs[1].buffer.dtype == DType.int64  # draft tokens
    assert graph.inputs[2].buffer.dtype == DType.float32  # draft scores
    # Flat: the helper's store vectorizes, and a k*4-byte row stride
    # misaligns its vectors when k is not a multiple of the width.
    assert len(graph.inputs[2].buffer.shape) == 1
    for cache in graph.inputs[3 : 3 + 6 * 4]:
        assert cache.buffer.dtype == DType.uint32
    (
        num_accepted,
        _next_tokens,
        next_draft,
        prev_scores,
        prev_to_curr,
        splits,
    ) = graph.inputs[27:]
    assert num_accepted.tensor.dtype == DType.int64
    assert next_draft.tensor.dtype == DType.int32
    assert prev_scores.tensor.dtype == DType.float32
    assert str(prev_scores.tensor.shape[1]) == "prev_k"
    assert prev_to_curr.tensor.dtype == DType.int64
    assert splits.tensor.shape[0] == 5
    session = InferenceSession(devices=[CPU()])
    session.compile(graph)


def test_spec_realize_mixed_inplace_scores_abi_is_stable() -> None:
    """The mixed `_scores` build keeps the mixed ABI with the pair inserted."""
    devs = [DeviceRef.from_device(CPU())] * 4
    graph = _build_spec_realize_inplace_dp(
        devs,
        2,
        kv_groups=1,
        next_draft_dtype=DType.int32,
        packed_token_offsets=True,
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
    """Flag off costs nothing: the default build is the base graph, exactly.

    The input list is pinned as the base build's — the same count, the
    same dtypes and shapes in the same order, and no float32 pair — and
    the mixed build's drafts scatter is pinned to the row map, not the
    offsets, by execution. A boot without per-row verify loads the same
    helper it always did.
    """
    devs = [DeviceRef.from_device(CPU())] * 4
    default = _build_spec_realize_inplace_dp(
        devs, 4, kv_groups=6, next_draft_dtype=DType.int32, draft_scores=False
    )
    assert default.name == "spec_realize_inplace_dp4_kv6_i32drafts_narrow"
    # 2 dev0 destinations + 6 groups * 4 devices + 4 prev inputs + splits.
    assert len(default.inputs) == 2 + 6 * 4 + 4 + 1
    assert default.inputs[0].buffer.dtype == DType.int64  # tokens
    assert default.inputs[1].buffer.dtype == DType.int64  # draft tokens
    for cache in default.inputs[2:26]:
        assert cache.buffer.dtype == DType.uint32
    num_accepted, next_tokens, next_draft, prev_to_curr, splits = (
        default.inputs[26:]
    )
    assert num_accepted.tensor.dtype == DType.int64
    assert next_tokens.tensor.dtype == DType.int64
    assert next_draft.tensor.dtype == DType.int32
    assert str(next_draft.tensor.shape[1]) == "prev_k"
    assert prev_to_curr.tensor.dtype == DType.int64
    assert splits.tensor.dtype == DType.int64
    assert splits.tensor.shape[0] == 5
    assert not any(
        (inp.buffer if isinstance(inp, BufferValue) else inp.tensor).dtype
        == DType.float32
        for inp in default.inputs
    ), "the flag-off build declares no float32 input"

    mixed_default = _build_spec_realize_inplace_dp(
        devs,
        2,
        kv_groups=1,
        next_draft_dtype=DType.int32,
        packed_token_offsets=True,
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


def _run_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *flags: str
) -> list[Path]:
    """Runs the generator's CLI with the compile stubbed out, and returns
    the paths it handed the (fake) pool."""
    written: list[Path] = []

    class FakeFuture:
        def result(self) -> None:
            pass

    class FakePool:
        def __init__(self, workers: int, mp_context: object = None) -> None:
            pass

        def __enter__(self) -> FakePool:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def submit(
            self,
            export: object,
            device: str,
            ids: Sequence[int],
            build: object,
            path: Path,
        ) -> FakeFuture:
            written.append(path)
            return FakeFuture()

    monkeypatch.setattr(GenOverlapHelpers, "accelerator_count", lambda: 8)
    monkeypatch.setattr(GenOverlapHelpers, "ProcessPoolExecutor", FakePool)
    GenOverlapHelpers.main(["--mefs-dir", str(tmp_path), "--tp", "8", *flags])
    return written


def test_the_cli_names_the_m3_scores_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--m3-dp --draft-scores` is accepted and the shared feed's file gains
    the `-scores-` infix, so a per-row boot's helper cannot be loaded by a
    boot that verifies the whole proposal."""
    written = _run_main(monkeypatch, tmp_path, "--m3-dp", "2", "--draft-scores")
    assert tmp_path / "overlap-m3-dp2-spec-realize-inplace-scores.mef" in (
        written
    )


def test_the_cli_still_refuses_draft_scores_without_a_scores_feed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--draft-scores` names no build on its own: the tensor-parallel feed
    scatters no scores, so the flag without `--dp` or `--m3-dp` is refused."""
    with pytest.raises(SystemExit) as refused:
        _run_main(monkeypatch, tmp_path, "--draft-scores")
    assert refused.value.code == 2
