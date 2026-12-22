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
"""GLM-5.x's data-parallel tail, traced on CPU meshes of one and two devices
per replica.

Nothing compiles or runs. The real `Glm5_1TextModel.tail` runs over stand-in
hidden rows with the vocabulary split over every device. Each replica gets its
own symbolic row count, and one case gives a replica no request. Main cut each
replica's last rows on its own shard, joined the replicas' rows, then normed,
projected and gathered the vocabulary; it served no ALL step and refused a
marker for a verify.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn.common_layers.lm_head import (
    gather_replica_rows,
    masked_logits,
    replica_logits,
)
from max.nn.outputs import LogitRows
from max.pipelines.architectures.glm5_1_modulev3.text_model import (
    Glm5_1TextModel,
)
from max.pipelines.lib.output_tail import (
    AllRows,
    LastRows,
    LogitRowsArg,
    TailOutputs,
    gather_per_shard,
    gather_vocabulary,
    no_norm,
)
from max.pipelines.speculative.draft_prefix import verify_rows
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_WIDTH = 4
_VOCAB = 8
_LAYOUTS = {"dp2": (2, 1), "dp2_tp2": (2, 2)}


def _names(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _collectives(names: list[str]) -> Counter[str]:
    # A CPU trace may lower an allgather to a concat.
    return Counter(
        n
        for n in names
        if "distributed" in n or "allgather" in n or "concat" in n
    )


def _dims(x: Tensor) -> list[str]:
    return [str(d) for d in x.shape]


def _last_token_rows(h: Tensor, offsets: Tensor) -> Tensor:
    """Main's `gather_last_tokens`: each device's own last rows."""

    def body(rows: TensorValue, row_offsets: TensorValue) -> TensorValue:
        return ops.gather(rows, row_offsets[1:] - 1, axis=0)

    return F.functional(body)(h, offsets).rebind_mapping(h.mapping)


class _Head:
    """The vocabulary-split LM head over a weight."""

    def __init__(self, weight: Tensor) -> None:
        self.weight = weight

    def __call__(self, rows: Tensor) -> Tensor:
        return rows @ self.weight.T


@dataclass
class _Traced:
    """The placed inputs of one traced graph, and the real model over them."""

    graph: Graph
    model: Glm5_1TextModel
    h: Tensor
    offsets: Tensor
    weight: Tensor
    splits: Tensor
    mesh: DeviceMesh
    dp: int

    def tail(self, kind: LogitRows, rows: LogitRowsArg) -> TailOutputs:
        self.model.config.logit_row_kind = kind
        return self.model.tail(self.h, rows, self.offsets)


@contextmanager
def _trace(
    layout: str, tokens: list[int | str], offsets: list[int | str]
) -> Iterator[_Traced]:
    dp, tp = _LAYOUTS[layout]
    devices = dp * tp
    axes = (dp,) if tp == 1 else (dp, tp)
    mesh = DeviceMesh(
        (CPU(),) * devices, axes, ("dp",) if tp == 1 else ("dp", "tp")
    )
    rows = DeviceMapping(
        mesh, (Sharded(0),) if tp == 1 else (Sharded(0), Replicated())
    )
    vocab = DeviceMapping(mesh, (Sharded(0),) * len(axes))
    types = [
        *(
            TensorType(DType.bfloat16, [tokens[d // tp], _WIDTH], _CPU)
            for d in range(devices)
        ),
        *(
            TensorType(DType.uint32, [offsets[d // tp]], _CPU)
            for d in range(devices)
        ),
        *(TensorType(DType.bfloat16, [_VOCAB // devices, _WIDTH], _CPU),)
        * devices,
        TensorType(DType.int64, [dp + 1], _CPU),
    ]
    graph = Graph("glm5_1_dp_tail", input_types=types)
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        v = [Tensor.from_graph_value(x.tensor) for x in graph.inputs]
        weight = Tensor.from_shard_values(v[2 * devices : 3 * devices], vocab)
        model = object.__new__(Glm5_1TextModel)
        head = _Head(weight)
        for name, value in {
            "config": SimpleNamespace(
                data_parallel_degree=dp,
                logit_row_kind=LogitRows.LAST,
                vocab_size=_VOCAB,
                unpadded_vocab_size=None,
            ),
            "taps": (),
            "norm": no_norm,
            "lm_head": head,
        }.items():
            setattr(model, name, value)
        yield _Traced(
            graph,
            model,
            Tensor.from_shard_values(v[:devices], rows),
            Tensor.from_shard_values(v[devices : 2 * devices], rows),
            weight,
            v[3 * devices],
            mesh,
            dp,
        )


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
@pytest.mark.parametrize(
    "tokens, offsets",
    [(["t0", "t1"], ["o0", "o1"]), ([3, 0], [3, 1])],
    ids=["uneven", "empty_replica"],
)
def test_the_last_rows_tail_matches_mains_collectives(
    layout: str, tokens: list[int | str], offsets: list[int | str]
) -> None:
    """Matches main: each replica's last rows, joined, normed, projected."""
    with _trace(layout, tokens, offsets) as t:
        before = len(_names(t.graph))
        out = t.tail(LogitRows.LAST, LastRows(t.offsets))
        new_ops = _names(t.graph)[before:]
        middle = len(_names(t.graph))
        joined = gather_replica_rows(_last_token_rows(t.h, t.offsets))
        main = masked_logits(
            gather_vocabulary(t.model.lm_head(t.model.norm(joined))),
            _VOCAB,
            None,
        )
        main_ops = _names(t.graph)[middle:]
    assert out.logits.dtype == main.dtype == DType.bfloat16
    assert not out.logits.is_distributed
    assert _dims(out.logits) == _dims(main)
    assert _collectives(new_ops) == _collectives(main_ops)
    assert sum(_collectives(new_ops).values()) > 0


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_the_all_rows_tail_joins_every_row_and_gathers_the_vocabulary(
    layout: str,
) -> None:
    """Main served no ALL step; ALL joins the same way LAST does."""
    with _trace(layout, ["t0", "t1"], ["o0", "o1"]) as t:
        before = len(_names(t.graph))
        last = t.tail(LogitRows.LAST, LastRows(t.offsets))
        middle = len(_names(t.graph))
        every = t.tail(LogitRows.ALL, AllRows())
        names = _names(t.graph)
    assert every.logits.dtype == DType.bfloat16
    assert not every.logits.is_distributed
    assert _dims(every.logits)[-1] == _dims(last.logits)[-1] == str(_VOCAB)
    assert _collectives(names[middle:]) == _collectives(names[before:middle])


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
@pytest.mark.parametrize("marker", ["last", "all"])
def test_a_data_parallel_verify_refuses_a_row_marker(
    layout: str, marker: str
) -> None:
    """Matches main, which built the replica frame itself."""
    with _trace(layout, ["t0", "t1"], ["o0", "o1"]) as t:
        rows: LastRows | AllRows = (
            LastRows(t.offsets) if marker == "last" else AllRows()
        )
        with pytest.raises(ValueError, match="verify_rows builds"):
            t.tail(LogitRows.VERIFY, rows)


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_the_verify_scores_each_replicas_rows_with_the_replica_logits(
    layout: str,
) -> None:
    """Matches main: each replica's own verify rows, scored by replica_logits."""
    with _trace(layout, ["t0", "t1"], ["o0", "o1"]) as t:
        frames = verify_rows(
            t.offsets,
            3,
            splits=t.splits,
            degree=t.dp,
            mesh=t.mesh,
            local_offsets=t.offsets,
            broadcast_range=True,
        )
        start = len(_names(t.graph))
        out = t.tail(LogitRows.VERIFY, frames)
        middle = len(_names(t.graph))
        expected = replica_logits(
            gather_per_shard(t.h, frames, degree=t.dp), t.weight
        )
        names = _names(t.graph)
    assert len(out.replica_logits) == t.dp
    assert [_dims(x) for x in out.replica_logits] == [
        _dims(x) for x in expected
    ]
    assert all(x.dtype == DType.bfloat16 for x in out.replica_logits)
    assert _collectives(names[start:middle]) == _collectives(names[middle:])
    assert sum(_collectives(names[start:middle]).values()) > 0
