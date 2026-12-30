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
"""CPU mesh fixtures for speculative decoding contracts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, TensorValue
from max.nn.common_layers.mesh_axis import DP, TP
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.nn.kv_cache.cache_params import MLAKVCacheParams
from max.pipelines.architectures.glm5_1_modulev3 import spec_adapters
from max.pipelines.architectures.glm5_1_modulev3.glm5_1 import Glm5_1Decoder
from max.pipelines.architectures.glm5_1_modulev3.layers.sparse_mla import (
    Selection,
)
from max.pipelines.architectures.glm5_1_modulev3.model_config import (
    Glm5_1Config,
)
from max.pipelines.architectures.glm5_1_modulev3.nextn import (
    Glm5_1NextN,
)
from max.pipelines.architectures.glm5_1_modulev3.text_model import (
    Glm5_1TextModel,
    Glm5_1Trunk,
)
from max.pipelines.lib.output_tail import TailOutputs, gather_per_shard
from max.pipelines.speculative import draft_prefix
from max.pipelines.speculative.draft_prefix import merged_live_ends
from max.pipelines.speculative.driver import (
    DistributedInputs,
    SequentialBatch,
)
from max.tensor import default_device
from max.tensor import realization_context as rc
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    Sharded,
)
from max.tensor.tensor import Tensor, realization_context

_PENDING: list[tuple[Tensor, Tensor | object]] = []


def expect_values(actual: Tensor, expected: Tensor | object) -> None:
    """Checks ``actual`` against ``expected`` once the test's graph realizes.

    Values realize only when the realization context closes, after the code
    under test has run, so value checks queue here; placements are checked
    where they are built.
    """
    _PENDING.append((actual, expected))


@pytest.fixture(autouse=True)
def realize_contract() -> Iterator[None]:
    """Builds each test in one eager graph on the CPU, which the simulated
    mesh is all of, even on a GPU host, then runs its queued value checks."""
    _PENDING.clear()
    with (
        default_device(CPU()),
        rc.EagerRealizationContext() as ctx,
        realization_context(ctx),
    ):
        yield
    for actual, expected in _PENDING:
        if isinstance(expected, Tensor):
            expected = expected.to_numpy()
        np.testing.assert_array_equal(actual.to_numpy(), expected)
    _PENDING.clear()


def cpu_mesh(dp: int) -> DeviceMesh:
    """Builds a one-axis CPU mesh for the requested replica count."""
    return DeviceMesh((CPU(),) * dp, (dp,), ("dp" if dp > 1 else "tp",))


def dp_tp_mesh(dp: int, tp: int) -> DeviceMesh:
    """Groups consecutive CPU devices into tensor-parallel replicas."""
    return DeviceMesh((CPU(),) * (dp * tp), (dp, tp), ("dp", "tp"))


def batch_shards(values: list[list[list[float]]], mesh: DeviceMesh) -> Tensor:
    """Builds a batch tensor from per-device float32 values.

    Args:
        values: The rows on each device in mesh order.
        mesh: The mesh on which to place the shards.

    Returns:
        The tensor sharded on the data-parallel axis and replicated elsewhere.
    """
    mapping = DeviceMapping(
        mesh,
        tuple(
            Sharded(0)
            if name == "dp" and mesh.num_devices > 1
            else Replicated()
            for name in mesh.axis_names
        ),
    )
    return Tensor.from_shard_values(
        [Tensor(v, dtype=DType.float32) for v in values], mapping
    )


def _replicas(mesh: DeviceMesh) -> int:
    """Returns the number of data-parallel replicas."""
    if "dp" in mesh.axis_names:
        return mesh.axis_size("dp")
    return mesh.num_devices


def cpu_config(mesh: DeviceMesh) -> Glm5_1Config:
    """Builds a decoder configuration with MLA caches on the given mesh."""
    devices = [DeviceRef.CPU()] * mesh.num_devices
    return Glm5_1Config(
        dtype=DType.float32,
        # MLA params because the target's caches are MLA; the concrete type
        # also satisfies the abstract hooks the base class declares.
        kv_params=MLAKVCacheParams(
            dtype=DType.float32,
            head_dim=1,
            num_layers=1,
            devices=devices,
            # Every simulated device needs a whole number of query heads.
            num_q_heads=64,
        ),
        devices=devices,
        mesh=mesh,
        data_parallel_degree=_replicas(mesh),
        hidden_size=1,
        max_seq_len=128,
    )


def text_model(mesh: DeviceMesh) -> Glm5_1TextModel:
    """Builds the decoder state needed by the adapter and projection checks."""
    model = object.__new__(Glm5_1TextModel)
    model.mesh = mesh
    model.config = cpu_config(mesh)
    model.ep_config = None
    model.taps = model.config.taps
    return model


def _cache(rank: int, count: int) -> KVCacheInputsPerDevice[Tensor, Tensor]:
    return KVCacheInputsPerDevice(
        kv_blocks=Tensor([float(rank)]),
        cache_lengths=Tensor([rank + 3] * count, dtype=DType.uint32),
        lookup_table=Tensor(np.full((count, 1), rank, dtype=np.uint32)),
        max_prompt_length=Tensor([2], dtype=DType.uint32),
        max_cache_length=Tensor([rank + 5], dtype=DType.uint32),
        page_stride=Tensor([1], dtype=DType.int64),
    )


def make_batch(
    mesh: DeviceMesh, counts: list[int], width: int = 2
) -> SequentialBatch[Tensor, Tensor, Tensor]:
    """Builds a batch with the requested row count per replica and tokens per row."""
    dp = _replicas(mesh)
    devices_per_replica = mesh.num_devices // dp
    tokens = Tensor(list(range(width * sum(counts))), dtype=DType.int64)
    offsets = Tensor(
        list(range(0, width * sum(counts) + 1, width)), dtype=DType.uint32
    )
    splits = Tensor(np.cumsum([0] + counts).astype(np.int64))
    # Every device of a replica holds that replica's cache, as the paged
    # caches' placement declares.
    caches = [
        _cache(rank, counts[rank // devices_per_replica])
        for rank in range(mesh.num_devices)
    ]
    # One context length per replica, or on a ``(dp, tp)`` mesh one per
    # device, each its replica's, as the decoder's inputs declare them.
    lengths_per_replica = (
        devices_per_replica
        if DP in mesh.axis_names and TP in mesh.axis_names
        else 1
    )
    return SequentialBatch(
        tokens=tokens,
        input_row_offsets=offsets,
        draft_tokens=tokens,
        signal_buffers=[],
        kv_collections=caches,
        draft_kv_collections=caches,
        passthrough_kv={"indexer": caches, "draft_indexer": caches},
        draft_cache_lengths=[kv.cache_lengths for kv in caches],
        return_n_logits=Tensor([1], dtype=DType.int64),
        distributed=DistributedInputs(offsets, offsets, offsets, splits)
        if dp > 1
        else None,
        batch_context_lengths=[
            Tensor([rank // lengths_per_replica + 3], dtype=DType.int64)
            for rank in range(dp * lengths_per_replica)
        ],
        ep_inputs=None,
        devices=[DeviceRef.CPU()] * mesh.num_devices,
        data_parallel_degree=dp,
        vision_embeddings=[],
        vision_scatter_indices=[],
        merged_tokens=tokens,
        merged_offsets=offsets,
        merged_offsets_per_dev=[offsets] * mesh.num_devices,
        query_offsets_per_dev=[offsets] * mesh.num_devices,
        extra={},
        num_accepted=None,
    )


def _prefix_fixture(
    mesh: DeviceMesh, k: int
) -> tuple[Tensor, Tensor, Tensor, list[list[float]], list[int]]:
    """Builds one request per replica.

    Args:
        mesh: The simulated CPU mesh.
        k: The number of draft positions.

    Returns:
        Per-replica hidden rows, local query offsets, global verify lengths,
        expected gathered rows in global order, and request counts per replica.
    """
    dp = _replicas(mesh)
    devices_per_replica = mesh.num_devices // dp
    counts = [1] * dp
    rows = []
    offsets = []
    lengths: list[int] = []
    expected: list[list[float]] = []
    for rank in range(dp):
        # One prompt row plus K draft rows per request; the window the
        # per-row merge leaves holds only the first k_r of the drafts.
        values = [[float(rank * 100 + i)] for i in range(1 + k)]
        # Unequal k_r across the batch: 0, K, and spread between.
        k_r = _verified_count(rank, dp, k)
        for _ in range(devices_per_replica):
            rows.append(Tensor(np.array(values, dtype=np.float32)))
            offsets.append(Tensor([0, 1 + k_r], dtype=DType.uint32))
        lengths.append(k_r)
        for t in range(k + 1):
            # The gathered rows keep h's column shape.
            expected.append([values[min(t, k_r)][0]])
    mapping = DeviceMapping(
        mesh,
        tuple(
            Sharded(0) if name == "dp" and dp > 1 else Replicated()
            for name in mesh.axis_names
        ),
    )
    h = Tensor.from_shard_values(rows, mapping)
    query = Tensor.from_shard_values(offsets, mapping)
    verify_lengths = Tensor(
        np.array(lengths, dtype=np.int32), dtype=DType.int32
    )
    return h, query, verify_lengths, expected, counts


def _verified_count(rank: int, dp: int, k: int) -> int:
    """Returns the verified draft count of replica ``rank``'s request."""
    return [0, k, k // 2, max(k // 3, 1)][rank % 4] if dp > 1 else k // 2


@contextmanager
def _placed_lengths(mesh: DeviceMesh) -> Iterator[list[Tensor]]:
    """Records the verify lengths the shared builder places on ``mesh``.

    A simulated CPU mesh cannot reject a host tensor itself, so the check
    reads the placement the real GPU failure turns on.
    """
    placed: list[Tensor] = []
    real = draft_prefix.place_on_mesh

    def spy(tensor: Tensor, target: DeviceMesh) -> Tensor:
        result = real(tensor, target)
        if tensor.dtype == DType.int32:
            placed.append(result)
        return result

    with patch.object(draft_prefix, "place_on_mesh", spy):
        yield placed
    if mesh.num_devices == 1:
        return
    assert placed, "the shared builder placed no lengths"
    for lengths in placed:
        assert lengths.mapping.mesh.devices == mesh.devices
        assert lengths.is_distributed


def _check_hidden_shards(shards: list[Tensor], expected: Tensor) -> None:
    """Checks that the hidden shards retain their per-device graph values.

    Args:
        shards: The hidden tensors passed through the adapter.
        expected: The distributed tensor supplying the shards in mesh order.
    """
    expected_shards = expected.local_shards
    assert len(shards) == len(expected_shards)
    for shard, want in zip(shards, expected_shards, strict=True):
        assert shard.graph_values[0] is want.graph_values[0]


def check_verified_prefix(
    dp: int,
    tp: int,
    k: int,
    *,
    target_hidden_rows: list[list[list[float]]] | None = None,
) -> None:
    """Checks target and draft prefix rows on the requested mesh.

    Args:
        dp: The number of data-parallel replicas.
        tp: The number of devices per replica.
        k: The number of draft positions.
        target_hidden_rows: The decoder stub's rows per device. Defaults to
            the draft fixture's hidden rows.
    """
    mesh = dp_tp_mesh(dp, tp) if tp > 1 else cpu_mesh(dp)
    h, query, verify_lengths, expected, counts = _prefix_fixture(mesh, k)
    base_batch = make_batch(mesh, counts, width=1 + k)
    # The anchored merge parks unspent budget behind each row's live end,
    # built as the driver builds it so the dims match the real flow.
    live_ends = (
        Tensor.from_graph_value(
            merged_live_ends(
                TensorValue(base_batch.merged_offsets),
                # One prompt row per request, the layout the merge anchors.
                TensorValue(Tensor(list(range(dp + 1)), dtype=DType.uint32)),
                TensorValue(verify_lengths),
            )
        )
        if dp > 1
        else None
    )
    batch = replace(
        base_batch,
        verify_lengths=verify_lengths,
        return_n_logits=Tensor([k + 1], dtype=DType.int64),
        merged_live_ends=live_ends,
    )
    if dp == 1:
        # One replica's merge compacts: each request spans its prompt row
        # and the drafts it keeps, so the span end is the live end.
        compact = Tensor([0, 1 + _verified_count(0, dp, k)], dtype=DType.uint32)
        batch = replace(
            batch,
            merged_offsets=compact,
            merged_offsets_per_dev=[compact] * mesh.num_devices,
            query_offsets_per_dev=[compact] * mesh.num_devices,
        )
    target_hidden = (
        batch_shards(target_hidden_rows, mesh)
        if target_hidden_rows is not None
        else h
    )
    language_model = text_model(mesh)

    def check_every_shard(rows: Tensor) -> None:
        # Each device of a replica holds that replica's rows, so a wrong
        # non-leader shard fails here and not only the leader's.
        per_replica = mesh.num_devices // dp
        for device, shard in enumerate(rows.local_shards):
            replica = device // per_replica
            expect_values(
                shard, expected[replica * (k + 1) : (replica + 1) * (k + 1)]
            )

    def trunk(*args: object, **kwargs: object) -> Glm5_1Trunk:
        assert args[8] is None  # no HiSparse tables
        assert kwargs["boundary"] is None
        return Glm5_1Trunk(h, query)

    def tail(
        run_h: Tensor, logit_rows: Tensor, row_offsets: Tensor
    ) -> TailOutputs:
        assert run_h is h and row_offsets is query

        def project(selected: Tensor) -> Tensor:
            assert all(p == Replicated() for p in selected.mapping.placements)
            return selected.local_shards[0]

        rows = gather_per_shard(h, logit_rows, degree=dp)
        check_every_shard(rows)
        if dp > 1:
            heads = language_model._replica_logits(rows)
            return TailOutputs(
                heads[0], (target_hidden,), replica_logits=tuple(heads)
            )
        return TailOutputs(project(rows), (target_hidden,))

    def decode(
        batch: SequentialBatch[Tensor, Tensor, Tensor],
        tokens: Tensor,
        hidden: list[Tensor] | Tensor,
        reuse: list[Tensor] | None,
        selection_lag: int = 0,
        split_prefix: str = "mtp",
        prefill_context_parallel: bool = False,
    ) -> tuple[Tensor, Selection, Tensor]:
        assert isinstance(hidden, list)
        _check_hidden_shards(hidden, h)
        return h, h, query

    def project_draft(rows: Tensor) -> Tensor:
        check_every_shard(rows)
        return rows.local_shards[0]

    def leaders(rows: Tensor, *_args: object) -> list[Tensor]:
        check_every_shard(rows)
        # Each replica's rows, as its first device holds them.
        return list(rows.local_shards[:: mesh.num_devices // dp])

    target = object.__new__(Glm5_1Decoder)
    target.language_model = language_model
    target.ep_config = None
    proposer = object.__new__(spec_adapters.Glm5_1MTPProposer)
    proposer.mesh = mesh
    proposer.reuse = None
    with (
        patch.object(language_model, "trunk", side_effect=trunk),
        patch.object(language_model, "tail", side_effect=tail),
        patch.object(proposer, "_decode", side_effect=decode),
        patch.object(proposer, "_project", side_effect=project_draft),
        patch.object(proposer, "_replica_project", side_effect=leaders),
        patch.object(language_model, "_replica_logits", side_effect=leaders),
    ):
        with _placed_lengths(mesh):
            verified = spec_adapters.Glm5_1Target(target)._verify(batch)
            draft_hidden = verified.hidden
            if target_hidden_rows is not None:
                _check_hidden_shards(verified.hidden, target_hidden)
                draft_hidden = list(h.local_shards)
            result = proposer.prefill(batch, batch.merged_tokens, draft_hidden)
    if dp == 1:
        expect_values(verified.logits, expected)
        assert result.logits is not None
        expect_values(result.logits, expected)
        return
    # Each replica's rows reach the head unjoined, one request a replica.
    per_replica = [
        expected[replica * (k + 1) : (replica + 1) * (k + 1)]
        for replica in range(dp)
    ]
    for replica_rows in (verified.replica_logits, result.replica_logits):
        assert replica_rows is not None
        for got, want in zip(replica_rows, per_replica, strict=True):
            expect_values(got, want)


def check_decode_replica_rows(dp: int, tp: int) -> None:
    """Checks the decoded embedding rows on every device in each replica."""
    mesh = dp_tp_mesh(dp, tp)
    counts = [2, 1]
    boundaries = np.cumsum([0] + counts).tolist()
    tokens = Tensor(list(range(2 * sum(counts))), dtype=DType.int64)
    hidden = [
        Tensor(np.zeros((2 * sum(counts), 1), dtype=np.float32))
        for _ in range(mesh.num_devices)
    ]
    attention = SimpleNamespace(
        graph_mode="prefill",
        create_mla_prefill_metadata=Mock(
            return_value=SimpleNamespace(buffer_lengths=None)
        ),
    )

    def decode(
        embedded: Tensor,
        carried: Tensor,
        kv: object,
        indexer: object,
        query: Tensor,
        freqs: Tensor,
        plan: object,
        ep: object,
        prev: Tensor | None,
        reuse: bool,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor]:
        for rank in range(mesh.num_devices):
            replica = rank // tp
            start, end = boundaries[replica], boundaries[replica + 1]
            expect_values(
                embedded.local_shards[rank],
                np.arange(2 * start, 2 * end, dtype=np.float32).reshape(-1, 1),
            )
        # Every device's prefill plan reads its replica's context length.
        assert isinstance(plan, SimpleNamespace)
        for rank, length in enumerate(plan.buffer_lengths.local_shards):
            expect_values(length, [rank // tp + 3])
        return carried, carried

    proposer = object.__new__(spec_adapters.Glm5_1MTPProposer)
    proposer.mesh = mesh
    proposer.language_model = text_model(mesh)
    proposer.draft = object.__new__(Glm5_1NextN)
    proposer.draft.config = cpu_config(mesh)
    proposer.draft.ep_config = None
    with (
        patch.object(
            proposer.language_model,
            "embed_tokens",
            side_effect=lambda t: t.cast(DType.float32).reshape((-1, 1)),
            create=True,
        ),
        patch.object(
            proposer.language_model,
            "rope",
            SimpleNamespace(freqs_cis=Tensor([[1.0]])),
            create=True,
        ),
        patch.object(
            proposer.draft,
            "decoder_layer",
            SimpleNamespace(self_attn=attention),
            create=True,
        ),
        patch.object(proposer.draft, "forward", side_effect=decode),
    ):
        proposer._decode(make_batch(mesh, counts), tokens, hidden, None)
