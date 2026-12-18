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
"""Traces Gemma 3's real logits head: vocabulary gather and one cast.

Nothing compiles or runs. The model's own `_compute_logits` and `logits_head`
run over a stand-in for the model, so the ops are the production ones.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace

from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.lib.output_tail import no_norm
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded
from max_contrib.architectures.gemma3.gemma3 import Gemma3TextModel

_CPU = DeviceRef.CPU()
_VOCAB = 8


@contextmanager
def _trace(*types: TensorType) -> Iterator[tuple[Graph, list[Tensor]]]:
    graph = Graph("gemma3_head", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield graph, [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _ops(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _identity(rows: Tensor) -> Tensor:
    return rows


def _constant(value: Tensor) -> Callable[[Tensor], Tensor]:
    def project(_rows: Tensor) -> Tensor:
        return value

    return project


def _model(
    tied: bool,
    project: Callable[[Tensor], Tensor],
    table: Tensor | None = None,
) -> Gemma3TextModel:
    """A real text model with only the head's attributes set."""
    model = object.__new__(Gemma3TextModel)
    attributes = {
        "tie_word_embeddings": tied,
        "lm_head": project,
        "embed_tokens": SimpleNamespace(weight=table),
        "norm": no_norm,
    }
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


def _tp_logits() -> tuple[DeviceMesh, list[TensorType]]:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    shard = TensorType(DType.bfloat16, ["rows", _VOCAB // 2], _CPU)
    return mesh, [shard, shard]


def test_untied_head_on_several_devices_gathers_the_vocabulary_once() -> None:
    mesh, types = _tp_logits()
    with _trace(*types) as (graph, (a, b)):
        split = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Sharded(1),))
        )
        model = _model(False, _constant(split))
        out = model._compute_logits(split)
        names = _ops(graph)
        assert out.mapping.is_fully_replicated
        assert [str(d) for d in out.local_shards[0].shape] == ["rows", "8"]
        assert out.dtype == DType.bfloat16
    assert names.count("rmo.concat") == 1, names


def test_the_head_converts_the_gathered_logits_once() -> None:
    mesh, types = _tp_logits()
    with _trace(*types) as (graph, (a, b)):
        split = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Sharded(1),))
        )
        model = _model(False, _constant(split))
        head = model.logits_head()
        logits = head.finish(head(split))
        names = _ops(graph)
        assert not logits.is_distributed
        assert logits.dtype == DType.float32
    assert names.count("rmo.concat") == 1, names
    casts = [n for n in names if "cast" in n]
    assert len(casts) == 1, names
    # The cast converts the selected copy, after the gather.
    assert names.index("rmo.concat") < names.index(casts[0])


def test_untied_head_on_one_device_adds_no_collective() -> None:
    with _trace(TensorType(DType.bfloat16, ["rows", _VOCAB], _CPU)) as (
        graph,
        (x,),
    ):
        before = _ops(graph)
        model = _model(False, _identity)
        out = model._compute_logits(x)
        assert _ops(graph) == before
        assert out is x
    assert "rmo.concat" not in before


def test_the_tied_head_on_several_devices_keeps_its_one_allgather() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    hidden = TensorType(DType.bfloat16, ["rows", 4], _CPU)
    weight = TensorType(DType.bfloat16, [_VOCAB // 2, 4], _CPU)
    with _trace(hidden, hidden, weight, weight) as (graph, values):
        h = Tensor.from_shard_values(
            values[:2], DeviceMapping(mesh, (Replicated(),))
        )
        table = Tensor.from_shard_values(
            values[2:], DeviceMapping(mesh, (Sharded(0),))
        )
        model = _model(True, _identity, table)
        out = model._compute_logits(h)
        names = _ops(graph)
        assert out.mapping.is_fully_replicated
        assert [str(d) for d in out.local_shards[0].shape] == ["rows", "8"]
    assert names.count("rmo.concat") == 1, names
