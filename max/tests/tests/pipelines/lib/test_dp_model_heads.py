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
"""Traces real model heads through the data-parallel tail, replica by replica.

Nothing compiles or runs. Each replica's hidden states carry their own
symbolic row count, so a dim such as `o0 + -1` names the rows a replica's own
offsets give it, and a replica holding no request has a zero-row frame. The
heads are the models' own `logits_head`, run over a stand-in for the model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType, SimpleNamespace
from typing import TypeVar

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn import Module
from max.nn.kv_cache import MHAKVCacheParams
from max.nn.outputs import LogitRows
from max.pipelines.architectures.deepseekV3_2_modulev3.deepseekV3_2 import (
    DeepseekV3_2TextModel,
)
from max.pipelines.architectures.deepseekV3_2_modulev3.model import (
    DeepseekV3_2Model,
)
from max.pipelines.architectures.deepseekV3_modulev3.batch_processor import (
    DeepseekV3ModuleV3BatchProcessor,
)
from max.pipelines.architectures.deepseekV3_modulev3.deepseekV3 import (
    DeepseekV3TextModel,
)
from max.pipelines.architectures.deepseekV3_modulev3.model import (
    DeepseekV3Model,
)
from max.pipelines.context import TextContext, TokenBuffer
from max.pipelines.lib.output_tail import (
    AllRows,
    Join,
    LastRows,
    LogitsHead,
    TailRows,
    TapRecorder,
    no_norm,
    unified_tail,
    without_last_rows_input,
)
from max.pipelines.modeling.types import RequestID
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_WIDTH = 4
_VOCAB = 8
_UNPADDED = 6
_M = TypeVar("_M")


@contextmanager
def _trace(*types: TensorType) -> Iterator[tuple[Graph, list[Tensor]]]:
    graph = Graph("dp_model_head", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield graph, [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _ops(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _dims(x: Tensor) -> list[str]:
    return [str(d) for d in x.shape]


def _v3_head() -> LogitsHead:
    model = SimpleNamespace(norm=no_norm, lm_head=no_norm)
    model._project = MethodType(DeepseekV3TextModel._project, model)
    return MethodType(DeepseekV3TextModel.logits_head, model)()


_HEADS: dict[str, Callable[[], LogitsHead]] = {"deepseek_v3_and_kimi": _v3_head}


@pytest.mark.parametrize("name", sorted(_HEADS))
@pytest.mark.parametrize(
    "kind, frames",
    [
        (LogitRows.LAST, [["o0 + -1", "4"], ["o1 + -1", "4"]]),
        (LogitRows.ALL, [["t0", "4"], ["t1", "4"]]),
    ],
)
def test_each_replica_projects_its_own_rows_then_the_rows_join(
    name: str, kind: LogitRows, frames: list[list[str]]
) -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    mapping = DeviceMapping(mesh, (Sharded(0),))
    types = [
        TensorType(DType.bfloat16, ["t0", _WIDTH], _CPU),
        TensorType(DType.bfloat16, ["t1", _WIDTH], _CPU),
        TensorType(DType.uint32, ["o0"], _CPU),
        TensorType(DType.uint32, ["o1"], _CPU),
    ]
    seen: list[Tensor] = []
    base = _HEADS[name]()

    def project(rows: Tensor) -> Tensor:
        seen.append(rows)
        return base.project(rows)

    head = LogitsHead(
        norm=base.norm,
        project=project,
        join=base.join,
        convert=base.convert,
        scaling=base.scaling,
    )
    with _trace(*types) as (graph, (h0, h1, o0, o1)):
        rows = (
            AllRows()
            if kind is LogitRows.ALL
            else Tensor.from_dlpack(np.zeros(2, np.int32))
        )
        out = unified_tail(
            Tensor.from_shard_values([h0, h1], mapping),
            rows,
            TapRecorder(()),
            head,
            rows=TailRows(kind, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], mapping),
        )
        names = _ops(graph)
    # A ROWS head projects once, over the rows of every replica joined on
    # each device, so the replicas' rows are summed before the projection.
    assert len(seen) == 1
    assert out.logits.dtype == DType.float32
    assert not out.logits.is_distributed
    assert all("nonzero" not in n.lower().replace("_", "") for n in names)
    joined = [_dims(shard) for shard in seen[0].local_shards]
    assert len(joined) == 2
    assert joined[0] == joined[1]
    total = joined[0][0]
    for frame in frames:
        assert frame[0].split(" ")[0] in total, (total, frame)
    # The conversion follows the first-copy pick: one cast to float32.
    assert [n for n in names if "cast" in n]


def _model_of(cls: type[_M], **attributes: object) -> _M:
    """A real ``cls`` instance with only the given attributes set."""
    model = object.__new__(cls)
    for name, value in attributes.items():
        setattr(model, name, value)
    return model


@dataclass
class _Traced:
    ops: list[tuple[str, list[str]]]
    dtype: DType
    distributed: bool
    dims: list[str]

    def names(self) -> list[str]:
        return [name for name, _ in self.ops]

    def conversion(self) -> int:
        """The index of the cast of the bf16 logits to float32."""
        return next(
            i
            for i, (name, operands) in enumerate(self.ops)
            if "cast" in name and "bf16" in operands[0]
        )

    def collectives(self) -> list[tuple[str, list[str]]]:
        return [
            (name, operands)
            for name, operands in self.ops
            if "concat" in name or "allgather" in name
        ]


def _record(graph: Graph, out: Tensor) -> _Traced:
    block = graph._mlir_op.regions[0].blocks[0]
    ops = [
        (op.name, [str(operand.type) for operand in op.operands])
        for op in block.operations
    ]
    return _Traced(ops, out.dtype, out.is_distributed, _dims(out))


def _vocab_trace(
    devices: int, build: Callable[[Tensor, DeviceMesh], Tensor]
) -> _Traced:
    """Traces ``build`` over bf16 logits split over the vocabulary."""
    mesh = DeviceMesh((CPU(),) * devices, (devices,), ("tp",))
    shard = TensorType(DType.bfloat16, ["rows", _VOCAB // devices], _CPU)
    with _trace(*([shard] * devices)) as (graph, shards):
        split = Tensor.from_shard_values(
            shards, DeviceMapping(mesh, (Sharded(1),))
        )
        return _record(graph, build(split, mesh))


@pytest.mark.parametrize("devices", [1, 2])
def test_the_v3_head_gathers_the_vocabulary_natively_then_casts(
    devices: int,
) -> None:
    """Main gathered with `.to(devices[0])` then cast; the gather count and
    operand dtype are main's."""
    model = _model_of(DeepseekV3TextModel, norm=no_norm, lm_head=no_norm)
    head = model.logits_head()
    branch = _vocab_trace(devices, lambda split, _: head.finish(head(split)))
    main = _vocab_trace(
        devices,
        lambda split, mesh: F.cast(split.to(mesh.devices[0]), DType.float32),
    )
    assert branch.collectives() == main.collectives()
    assert len(branch.collectives()) == (1 if devices > 1 else 0)
    for _, operands in branch.collectives():
        assert "bf16" in operands[0], operands
    names = branch.names()
    assert len([n for n in names if "cast" in n]) == (1)
    cast = branch.conversion()
    assert all(i < cast for i, n in enumerate(names) if "concat" in n)
    assert branch.dtype == DType.float32
    assert not branch.distributed
    assert branch.dims[-1] == str(_VOCAB)


def _dp_trace(
    head: LogitsHead,
    kind: LogitRows,
    rows: tuple[str, str],
    width: int,
    devices_per_replica: int = 1,
) -> _Traced:
    """Traces ``head`` through the DP2 tail over each replica's own rows."""
    count = 2 * devices_per_replica
    shape = (2, devices_per_replica) if devices_per_replica > 1 else (2,)
    names = ("dp", "tp") if devices_per_replica > 1 else ("dp",)
    mesh = DeviceMesh((CPU(),) * count, shape, names)
    placements = (
        (Sharded(0), Replicated()) if devices_per_replica > 1 else (Sharded(0),)
    )
    mapping = DeviceMapping(mesh, placements)
    types = [
        TensorType(
            DType.bfloat16, [rows[i // devices_per_replica], width], _CPU
        )
        for i in range(count)
    ]
    offsets = [
        TensorType(DType.uint32, [f"o{i // devices_per_replica}"], _CPU)
        for i in range(count)
    ]
    with _trace(*types, *offsets) as (graph, values):
        offsets_tensor = Tensor.from_shard_values(values[count:], mapping)
        marker = (
            LastRows(offsets_tensor) if kind is LogitRows.LAST else AllRows()
        )
        out = unified_tail(
            Tensor.from_shard_values(values[:count], mapping),
            marker,
            TapRecorder(()),
            head,
            rows=TailRows(kind, 2),
            input_row_offsets=offsets_tensor,
        )
        return _record(graph, out.logits)


def _vocab_sharded(mesh_devices: int) -> Callable[[Tensor], Tensor]:
    """Relabels each device's rows as its share of a split vocabulary."""
    mesh = DeviceMesh((CPU(),) * mesh_devices, (mesh_devices,), ("dp",))
    mapping = DeviceMapping(mesh, (Sharded(1),))

    def relabel(rows: Tensor) -> Tensor:
        return Tensor.from_shard_values(list(rows.local_shards), mapping)

    return relabel


_KINDS = [
    (LogitRows.LAST, ("o0", "o1")),
    (LogitRows.ALL, ("t0", "t1")),
]


@pytest.mark.parametrize("kind, extents", _KINDS)
def test_the_v3_dp_head_adds_one_vocabulary_gather_and_one_cast(
    kind: LogitRows, extents: tuple[str, str]
) -> None:
    """Main served DP LAST with one `.to(devices[0])` gather; ALL is new."""
    rows = ("t0", "t1")
    whole = _dp_trace(
        _model_of(
            DeepseekV3TextModel,
            norm=no_norm,
            lm_head=no_norm,
        ).logits_head(),
        kind,
        rows,
        _VOCAB // 2,
    )
    split = _dp_trace(
        _model_of(
            DeepseekV3TextModel,
            norm=no_norm,
            lm_head=_vocab_sharded(2),
        ).logits_head(),
        kind,
        rows,
        _VOCAB // 2,
    )
    assert len(split.collectives()) == len(whole.collectives()) + 1
    assert [op for op in split.collectives() if "bf16" not in op[1][0]] == []
    assert split.dims[-1] == str(_VOCAB)
    assert whole.dims[-1] == str(_VOCAB // 2)
    assert split.dtype == DType.float32
    assert not split.distributed
    # The joined rows hold both replicas' own extents.
    for extent in extents:
        assert extent in split.dims[0], (extent, split.dims)
    converted = [
        op for op in split.ops if "cast" in op[0] and "bf16" in op[1][0]
    ]
    assert len(converted) == 1


def _v32_head(
    mesh: DeviceMesh, lm_head: Callable[[Tensor], Tensor]
) -> LogitsHead:
    model = _model_of(
        DeepseekV3_2TextModel,
        norm=no_norm,
        lm_head=lm_head,
        mesh=mesh,
        config=SimpleNamespace(
            vocab_size=_VOCAB, unpadded_vocab_size=_UNPADDED
        ),
    )
    return model._head()


@pytest.mark.parametrize("kind, extents", _KINDS)
def test_the_v3_2_wide_replicas_gather_tp_then_join_then_convert(
    kind: LogitRows, extents: tuple[str, str]
) -> None:
    """Main took LAST (and VARIABLE) here; ALL on the registered decoder is
    new. The head is the one both entry points build."""
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("dp", "tp"))
    head = _v32_head(mesh, no_norm)
    assert head.join is Join.LOGITS
    traced = _dp_trace(head, kind, ("t0", "t1"), _VOCAB // 2, 2)
    names = traced.names()
    cast = traced.conversion()
    assert [n for n in names[:cast] if "concat" in n] == ["rmo.concat"] * 3
    assert "rmo.add" in names[cast:]
    assert traced.dtype == DType.float32
    assert not traced.distributed
    assert traced.dims[-1] == str(_VOCAB)
    for extent in extents:
        assert extent in traced.dims[0], (extent, traced.dims)


@pytest.mark.parametrize("kind, extents", _KINDS)
def test_the_v3_2_narrow_replicas_join_rows_and_gather_the_vocabulary(
    kind: LogitRows, extents: tuple[str, str]
) -> None:
    """Main served narrow LAST by `.to(devices[0])`; the vocabulary gather
    is the one added over a whole-vocabulary head."""
    mesh = DeviceMesh((CPU(),) * 2, (2,), ("dp",))
    whole_head = _v32_head(mesh, no_norm)
    split_head = _v32_head(mesh, _vocab_sharded(2))
    assert split_head.join is Join.ROWS
    whole = _dp_trace(whole_head, kind, ("t0", "t1"), _VOCAB)
    split = _dp_trace(split_head, kind, ("t0", "t1"), _VOCAB // 2)
    assert len(split.collectives()) == len(whole.collectives()) + 1
    names = split.names()
    cast = split.conversion()
    gathers = [
        i
        for i, (n, operands) in enumerate(split.ops)
        if "concat" in n and "bf16" in operands[0]
    ]
    assert gathers and all(i < cast for i in gathers)
    assert "rmo.add" in names[cast:]
    assert split.dims[-1] == str(_VOCAB)
    for extent in extents:
        assert extent in split.dims[0], (extent, split.dims)


def test_the_positional_v3_2_runs_a_flat_replica_mesh() -> None:
    """Main's positional V3 mesh was already flat; V3.2 inherits it, so its
    replicas are narrow (row join) and a wide layout is registered only."""
    assert DeepseekV3_2Model._module_runtime is DeepseekV3Model._module_runtime
    stand_in = _model_of(
        DeepseekV3_2Model,
        pipeline_config=SimpleNamespace(
            runtime=SimpleNamespace(
                max_batch_input_tokens=8, ep_size=1, ep_use_allreduce=False
            ),
            model=SimpleNamespace(data_parallel_degree=2),
        ),
        devices=[CPU(), CPU()],
        memory_plan=SimpleNamespace(planned_max_batch_total_tokens=None),
    )
    mesh = stand_in._module_runtime().mesh
    assert mesh.mesh_shape == (2,)
    assert mesh.axis_names == ("dp",)
    assert _v32_head(mesh, no_norm).join is Join.ROWS


def _context(length: int) -> TextContext:
    return TextContext(
        request_id=RequestID(),
        max_length=32,
        tokens=TokenBuffer(np.ones(length, dtype=np.int64)),
    )


def _processor(
    kind: LogitRows, degree: int
) -> DeepseekV3ModuleV3BatchProcessor:
    runtime = SimpleNamespace(
        devices=[CPU()],
        logit_row_kind=kind,
        pipeline_config=SimpleNamespace(
            model=SimpleNamespace(data_parallel_degree=degree)
        ),
    )
    return _model_of(
        DeepseekV3ModuleV3BatchProcessor,
        runtime=runtime,
        _batch_context_lengths=[
            Buffer.zeros(shape=[1], dtype=DType.int32)
            for _ in range(max(1, degree))
        ],
        _kv_cache_page_size=128,
        _ep_comm_initializer=None,
    )


class _Echo(Module[..., tuple[Tensor, ...]]):
    def forward(self, *args: Tensor) -> tuple[Tensor, ...]:
        return args


def _signature(
    processor: DeepseekV3ModuleV3BatchProcessor, kind: LogitRows, degree: int
) -> Sequence[DType]:
    """The dtypes of the graph inputs the positional decoder compiles with."""
    devices = [DeviceRef.GPU(i) for i in range(degree)]
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=degree,
        head_dim=8,
        num_layers=1,
        devices=devices,
        page_size=128,
    )
    types = processor.get_symbolic_inputs(kv_params=kv, device_refs=devices)
    _, kept = without_last_rows_input(_Echo(), types, kind)
    return [t.dtype for t in kept]


@pytest.mark.parametrize("kind", [LogitRows.LAST, LogitRows.ALL])
@pytest.mark.parametrize(
    "replicas, splits",
    [([1, 2], [0, 1, 3]), ([0, 2], [0, 0, 2])],
)
def test_the_positional_v3_dp_batch_carries_no_rows_buffer(
    kind: LogitRows, replicas: list[int], splits: list[int]
) -> None:
    """Main staged no rows for DP LAST and refused DP ALL; the batch and the
    compiled signature agree that neither takes a rows input."""
    processor = _processor(kind, 2)
    batches = [[_context(3)] * n for n in replicas]
    inputs = processor.prepare_initial_token_inputs(batches, (), 1)
    assert inputs.logit_rows is None
    buffers = inputs.buffers
    # tokens, offsets, two context lengths, splits and int64 offsets.
    assert [b.dtype for b in buffers] == [
        DType.int64,
        DType.uint32,
        DType.int32,
        DType.int32,
        DType.int64,
        DType.int64,
    ]
    assert inputs.data_parallel_splits is not None
    assert inputs.data_parallel_splits.to_numpy().tolist() == splits
    signature = _signature(processor, kind, 2)
    assert list(signature[: len(buffers)]) == [b.dtype for b in buffers]


@pytest.mark.parametrize(
    "kind, count, expected",
    [
        (LogitRows.VERIFY, 2, [0, 1, 2, 2]),
    ],
)
def test_the_single_replica_batch_stages_its_rows_after_the_tokens(
    kind: LogitRows, count: int, expected: list[int]
) -> None:
    """Main staged a one-element row-count buffer in this slot; the rows
    buffer replaces it, ahead of the offsets."""
    processor = _processor(kind, 1)
    inputs = processor.prepare_initial_token_inputs(
        [[_context(2), _context(1)]], (), count
    )
    assert inputs.logit_rows is not None
    buffers = inputs.buffers
    assert buffers[1] is inputs.logit_rows
    assert buffers[1].dtype == DType.int32
    assert buffers[1].to_numpy().tolist() == expected
    assert buffers[2] is inputs.input_row_offsets
    signature = _signature(processor, kind, 1)
    assert list(signature[: len(buffers)]) == [b.dtype for b in buffers]


@pytest.mark.parametrize("kind", [LogitRows.LAST, LogitRows.ALL])
def test_the_single_replica_derived_batch_stages_no_rows(
    kind: LogitRows,
) -> None:
    """LAST and ALL derive their rows, so the batch stages none."""
    processor = _processor(kind, 1)
    inputs = processor.prepare_initial_token_inputs(
        [[_context(2), _context(1)]], (), 1
    )
    assert inputs.logit_rows is None
    signature = _signature(processor, kind, 1)
    assert list(signature[: len(inputs.buffers)]) == [
        b.dtype for b in inputs.buffers
    ]
