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
"""Traces Gemma 4's real logits head, tied and untied, on one device and TP.

Nothing compiles or runs. The model's own `_compute_logits` and `head` run
over a stand-in for the model. An untied TP head gathers the vocabulary, then
casts to float32, then applies the softcap; tied and single-device heads keep
main's operations.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import MethodType, SimpleNamespace

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.outputs import LogitRows
from max.pipelines.architectures.gemma4_modulev3.gemma4 import Gemma4TextModel
from max.pipelines.lib.output_tail import (
    LastRows,
    TailRows,
    TapRecorder,
    VerifyRows,
    no_norm,
    unified_tail,
)
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_VOCAB = 8
_WIDTH = 4
_CAP = 30.0


@contextmanager
def _trace(*types: TensorType) -> Iterator[tuple[Graph, list[Tensor]]]:
    graph = Graph("gemma4_head", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield graph, [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _ops(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _first(names: list[str], part: str) -> int:
    for i, name in enumerate(names):
        if part in name:
            return i
    raise AssertionError(f"no {part} op in {names}")


def _stand_in(
    tied: bool, table: Tensor | None, project: Callable[[Tensor], Tensor]
) -> SimpleNamespace:
    model = SimpleNamespace(
        tie_word_embeddings=tied,
        lm_head=project,
        embed_tokens=SimpleNamespace(weight=table),
        logit_softcapping=_CAP,
        norm=no_norm,
    )
    model._compute_logits = MethodType(Gemma4TextModel._compute_logits, model)
    return model


def _tp_inputs() -> tuple[DeviceMesh, list[TensorType]]:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    hidden = TensorType(DType.bfloat16, ["rows", _WIDTH], _CPU)
    shard = TensorType(DType.bfloat16, [_VOCAB // 2, _WIDTH], _CPU)
    return mesh, [hidden, hidden, shard, shard]


def _tp_logits(tied: bool) -> tuple[list[str], Tensor]:
    mesh, types = _tp_inputs()
    with _trace(*types) as (graph, values):
        h = Tensor.from_shard_values(
            values[:2], DeviceMapping(mesh, (Replicated(),))
        )
        table = Tensor.from_shard_values(
            values[2:], DeviceMapping(mesh, (Sharded(0),))
        )
        # An untied lm_head is a column-parallel matmul over the same
        # vocabulary-sharded weight.

        def project(rows: Tensor) -> Tensor:
            return rows @ table.T

        model = _stand_in(tied, table, project)
        out = model._compute_logits(h)
        return _ops(graph), out


@pytest.mark.parametrize("tied", [True, False])
def test_the_tp_head_gathers_then_casts_then_caps(tied: bool) -> None:
    names, out = _tp_logits(tied)
    assert out.mapping.is_fully_replicated
    assert [str(d) for d in out.local_shards[0].shape] == ["rows", str(_VOCAB)]
    assert out.dtype == DType.float32
    assert names.count("rmo.concat") == 1, names
    gather = _first(names, "concat")
    cast = _first(names, "cast")
    cap = _first(names, "tanh")
    # The gather moves bf16 shards; the cast and the cap act on the full row.
    assert gather < cast < cap, names


def test_the_tied_tp_head_has_the_ops_main_runs() -> None:
    # Main: matmul with the tied table, allgather, cast, tanh softcap.
    mesh, types = _tp_inputs()
    with _trace(*types) as (graph, values):
        h = Tensor.from_shard_values(
            values[:2], DeviceMapping(mesh, (Replicated(),))
        )
        table = Tensor.from_shard_values(
            values[2:], DeviceMapping(mesh, (Sharded(0),))
        )
        outputs = F.allgather(h @ table.T, tensor_axis=-1)
        outputs = outputs.cast(DType.float32)
        F.tanh(outputs / _CAP) * _CAP
        main = _ops(graph)
    assert _tp_logits(True)[0] == main


def test_the_untied_one_device_head_gathers_nothing() -> None:
    with _trace(
        TensorType(DType.bfloat16, ["rows", _VOCAB], _CPU),
    ) as (graph, (x,)):
        model = _stand_in(False, None, no_norm)
        out = model._compute_logits(x)
        names = _ops(graph)
        assert out.dtype == DType.float32
    assert "rmo.concat" not in names, names
    assert _first(names, "cast") < _first(names, "tanh")


def test_decode_and_verify_tails_share_the_head() -> None:
    mesh, types = _tp_inputs()
    offsets = TensorType(DType.uint32, [2], _CPU)
    count = TensorType(DType.int64, [1], _CPU)
    for kind in (LogitRows.LAST, LogitRows.VERIFY):
        with _trace(*types, offsets, offsets, count) as (graph, values):
            table = Tensor.from_shard_values(
                values[2:4], DeviceMapping(mesh, (Sharded(0),))
            )
            hidden = Tensor.from_shard_values(
                values[:2], DeviceMapping(mesh, (Replicated(),))
            )
            offs = Tensor.from_shard_values(
                values[4:6], DeviceMapping(mesh, (Replicated(),))
            )

            def project(rows: Tensor, table: Tensor = table) -> Tensor:
                return rows @ table.T

            model = _stand_in(False, table, project)
            head = MethodType(Gemma4TextModel.head, model)()
            out = unified_tail(
                hidden,
                LastRows(offs)
                if kind is LogitRows.LAST
                else VerifyRows(offs, values[6]),
                TapRecorder(()),
                head,
                rows=TailRows(kind, 1),
                input_row_offsets=offs,
            )
            names = _ops(graph)
        assert not out.logits.is_distributed
        assert out.logits.dtype == DType.float32
        assert [str(d) for d in out.logits.shape][-1] == str(_VOCAB)
        assert names.count("rmo.concat") == 1, (kind, names)
        # The verify rows cast their own indices first; the logits' cast and
        # the softcap come after the gather.
        after = names[_first(names, "concat") :]
        assert any("cast" in n for n in after), kind
        assert any("tanh" in n for n in after), kind
