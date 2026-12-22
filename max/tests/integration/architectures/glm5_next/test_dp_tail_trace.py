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
"""GLM Next's data-parallel tail, traced on a two-replica CPU mesh.

Nothing compiles or runs. The real `Glm5NextTextModel.logits_head` runs through
the shared tail with the vocabulary split over the replicas. The replicas get
their own symbolic row counts, and one case gives a replica no request. Main
served LAST and ALL by joining the rows, projecting once and gathering the
vocabulary, and scored a verify per replica with `replica_logits`.
"""

from __future__ import annotations

from collections import Counter
from types import MethodType, SimpleNamespace

import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.common_layers.lm_head import replica_logits
from max.nn.outputs import LogitRows
from max.pipelines.architectures.glm5_next.glm5_next import Glm5NextTextModel
from max.pipelines.lib.output_tail import (
    AllRows,
    LastRows,
    LogitsHead,
    TailRows,
    TapRecorder,
    gather_per_shard,
    no_norm,
    unified_tail,
)
from max.pipelines.speculative.draft_prefix import verify_rows
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_WIDTH = 4
_VOCAB = 8
_MESH = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
_ROWS = DeviceMapping(_MESH, (Sharded(0),))
_WEIGHT = DeviceMapping(_MESH, (Sharded(0),))


def _names(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _gathers(names: list[str]) -> int:
    # A CPU trace lowers an allgather to a concat.
    return sum("allgather" in n or "concat" in n for n in names)


def _collectives(names: list[str]) -> Counter[str]:
    return Counter(
        n
        for n in names
        if "distributed" in n or "allgather" in n or "concat" in n
    )


def _dims(x: Tensor) -> list[str]:
    return [str(d) for d in x.shape]


def _head(weight: Tensor, replica: bool = False) -> LogitsHead:
    def project(rows: Tensor) -> Tensor:
        return rows @ weight.T

    def replica_rows(rows: Tensor) -> list[Tensor]:
        return replica_logits(rows, weight)

    stand_in = SimpleNamespace(
        norm=no_norm,
        lm_head=project,
        config=SimpleNamespace(vocab_size=_VOCAB),
    )
    stand_in.lm_head.weight = weight
    build = MethodType(Glm5NextTextModel.logits_head, stand_in)
    if replica:
        return build(replica=replica_rows)
    return build()


def _types(
    token_dims: list[int | str], offset_dims: list[int | str]
) -> list[TensorType]:
    return [
        *(TensorType(DType.bfloat16, [d, _WIDTH], _CPU) for d in token_dims),
        *(TensorType(DType.uint32, [d], _CPU) for d in offset_dims),
        *(TensorType(DType.bfloat16, [_VOCAB // 2, _WIDTH], _CPU),) * 2,
        TensorType(DType.int64, [3], _CPU),
    ]


def _tail(
    kind: LogitRows,
    token_dims: list[int | str],
    offset_dims: list[int | str],
    marker: str,
    replica: bool = False,
) -> tuple[Graph, Tensor, tuple[Tensor, ...]]:
    graph = Graph("glm_dp_tail", input_types=_types(token_dims, offset_dims))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        v = [Tensor.from_graph_value(x.tensor) for x in graph.inputs]
        h = Tensor.from_shard_values(v[0:2], _ROWS)
        offsets = Tensor.from_shard_values(v[2:4], _ROWS)
        weight = Tensor.from_shard_values(v[4:6], _WEIGHT)
        rows: LastRows | AllRows = (
            LastRows(offsets) if marker == "last" else AllRows()
        )
        out = unified_tail(
            h,
            rows,
            TapRecorder(()),
            _head(weight, replica),
            rows=TailRows(kind, 2),
            input_row_offsets=offsets,
        )
    return graph, out.logits, tuple(out.replica_logits)


@pytest.mark.parametrize(
    "kind, marker",
    [(LogitRows.LAST, "last"), (LogitRows.ALL, "all")],
)
@pytest.mark.parametrize(
    "tokens, offsets",
    [(["t0", "t1"], ["o0", "o1"]), ([3, 0], [3, 1])],
    ids=["uneven", "empty_replica"],
)
def test_the_rows_join_once_and_the_vocabulary_gathers_once(
    kind: LogitRows,
    marker: str,
    tokens: list[int | str],
    offsets: list[int | str],
) -> None:
    """Matches main: one row join, one projection, one vocabulary gather."""
    graph, logits, replicas = _tail(kind, tokens, offsets, marker)
    names = _names(graph)
    assert not replicas
    assert logits.dtype == DType.bfloat16
    assert not logits.is_distributed
    assert _dims(logits)[-1] == str(_VOCAB)
    # Row join plus vocabulary gather; the frame cut reads no collective.
    assert _gathers(names) == 2, Counter(names)
    # The head keeps the projection's dtype, so nothing casts.
    assert not [n for n in names if "cast" in n]
    # The only vocabulary-size dim is the final one, so no vocabulary row sits
    # on the replicas' joined rows twice.
    assert all("nonzero" not in n.lower().replace("_", "") for n in names)


def test_a_data_parallel_verify_refuses_a_row_marker() -> None:
    """Matches main, which built the replica frame itself; a marker is refused."""
    for marker in ("last", "all"):
        with pytest.raises(ValueError, match="verify_rows builds"):
            _tail(LogitRows.VERIFY, ["t0", "t1"], ["o0", "o1"], marker)


def test_the_verify_scores_each_replica_with_the_replica_logits() -> None:
    """Matches main: each replica's own verify rows scored by `replica_logits`."""
    graph = Graph(
        "glm_dp_verify", input_types=_types(["t0", "t1"], ["o0", "o1"])
    )
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        v = [Tensor.from_graph_value(x.tensor) for x in graph.inputs]
        h = Tensor.from_shard_values(v[0:2], _ROWS)
        local = Tensor.from_shard_values(v[2:4], _ROWS)
        weight = Tensor.from_shard_values(v[4:6], _WEIGHT)
        splits = v[6]
        batch = Tensor.from_shard_values(
            [v[2], v[3]], DeviceMapping(_MESH, (Replicated(),))
        )
        frames = verify_rows(
            batch,
            3,
            splits=splits,
            degree=2,
            mesh=_MESH,
            local_offsets=local,
            broadcast_range=True,
        )
        start = len(_names(graph))
        out = unified_tail(
            h,
            frames,
            TapRecorder(()),
            _head(weight, replica=True),
            rows=TailRows(LogitRows.VERIFY, 2),
            input_row_offsets=local,
        )
        middle = len(_names(graph))
        expected = replica_logits(gather_per_shard(h, frames, degree=2), weight)
        names = _names(graph)
    assert len(out.replica_logits) == 2
    assert [_dims(t) for t in out.replica_logits] == [
        _dims(t) for t in expected
    ]
    for tensor in out.replica_logits:
        assert tensor.dtype == DType.bfloat16
        assert tensor.mesh.num_devices == 1 or not tensor.is_distributed
    assert _collectives(names[start:middle]) == _collectives(names[middle:])
    assert sum(_collectives(names[start:middle]).values()) > 0
