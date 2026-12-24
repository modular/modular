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
"""Pins the shared output tail's host rows and the graph it traces.

The host builders run on numpy. The in-graph helpers are traced, not
compiled or run, so these check their shapes, placements and ops.
"""

import math
import re
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from unittest.mock import NonCallableMock

import max.pipelines.lib.output_tail as output_tail_module
import numpy as np
import pytest
from max import functional as F
from max import tree
from max.driver import (
    CPU,
    Device,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn import Module
from max.nn.common_layers.lm_head import masked_logits
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import TextContext, TokenBuffer
from max.pipelines.lib.output_tail import (
    AllRows,
    Join,
    LastRows,
    LogitsHead,
    TailOutputs,
    TailRows,
    TapRecorder,
    VerifyRows,
    _check_offsets_placement,
    _check_rows_placement,
    build_logit_rows,
    finish_logits,
    gather_per_shard,
    gather_vocabulary,
    host_logit_rows,
    join_replica_logits,
    no_norm,
    replica_last_rows,
    resolve_logit_rows,
    rows_tensor,
    stage_tail_rows,
    unified_tail,
    without_last_rows_input,
)
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.pipelines.modeling.types import RequestID
from max.pipelines.sampling.sampling_logits_processor import (
    last_logit_rows,
    sampler_rows,
)
from max.pipelines.speculative.draft_prefix import (
    plain_verify_rows,
    replica_axis,
    replica_frame_mapping,
)
from max.pipelines.speculative.draft_prefix import (
    verify_rows as graph_verify_rows,
)
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Placement,
    Replicated,
    Sharded,
    Unknown,
)

_CPU = DeviceRef.CPU()
_ROWS = TensorType(DType.int32, ["logit_rows"], _CPU)
_OFFSETS = TensorType(DType.uint32, ["offsets"], _CPU)
_COUNT = TensorType(DType.int64, [1], _CPU)


def _hidden(width: int = 4, rows: str = "tokens") -> TensorType:
    return TensorType(DType.float32, [rows, width], _CPU)


@contextmanager
def _trace(*types: TensorType) -> Iterator[tuple[Graph, list[Tensor]]]:
    """Traces into a graph that takes ``types``; nothing compiles or runs."""
    graph = Graph("output_tail", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield graph, [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _ops(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _dims(x: Tensor) -> list[str]:
    return [str(dim) for dim in x.shape]


def _t(values: np.ndarray) -> Tensor:
    return Tensor.from_dlpack(np.ascontiguousarray(values))


def _project(h: Tensor) -> Tensor:
    return h * 2


@pytest.fixture
def _virtual_gpu() -> Iterator[None]:
    """One virtual B200, so the trace needs no accelerator."""
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(1)
    try:
        yield
    finally:
        set_virtual_device_count(0)


def _context(length: int) -> TextContext:
    return TextContext(
        request_id=RequestID(),
        max_length=32,
        tokens=TokenBuffer(np.ones(length, dtype=np.int64)),
    )


def _last_rows(
    offsets: np.ndarray, kind: LogitRows, count: int = 1
) -> np.ndarray:
    """The sampler's last rows over the logits the head projects."""
    batch = len(offsets) - 1
    # The logits hold only the real rows: the consumer cuts each frame's
    # padding.
    projected = {
        LogitRows.LAST: batch,
        LogitRows.VERIFY: batch * count,
        LogitRows.ALL: int(offsets[-1]),
    }[kind]
    return last_logit_rows(kind, projected, batch, offsets[1:].astype(np.int64))


def test_logit_rows() -> None:
    offsets = np.array([0, 2, 5], np.uint32)

    last = build_logit_rows(offsets, LogitRows.LAST)
    np.testing.assert_array_equal(last, [1, 4])
    assert last.dtype == np.int32
    # LAST projects one row per request, so each request's last row is
    # its own index in the logits.
    np.testing.assert_array_equal(_last_rows(offsets, LogitRows.LAST), [0, 1])

    verify = build_logit_rows(offsets, LogitRows.VERIFY, count=2)
    np.testing.assert_array_equal(verify, [0, 1, 3, 4])
    # Each request's two slots end at 1 and 3 in the logits.
    np.testing.assert_array_equal(
        _last_rows(offsets, LogitRows.VERIFY, 2), [1, 3]
    )

    every = build_logit_rows(offsets, LogitRows.ALL)
    np.testing.assert_array_equal(every, [0, 1, 2, 3, 4])
    # ALL rows are token-indexed, so the last rows are the hidden rows.
    np.testing.assert_array_equal(_last_rows(offsets, LogitRows.ALL), [1, 4])

    # A request shorter than the width repeats its own last row.
    short_offsets = np.array([0, 1, 3], np.uint32)
    short = build_logit_rows(short_offsets, LogitRows.VERIFY, count=2)
    np.testing.assert_array_equal(short, [0, 0, 1, 2])
    np.testing.assert_array_equal(
        _last_rows(short_offsets, LogitRows.VERIFY, 2), [1, 3]
    )

    # A later short request repeats its own last row, not the previous one's.
    later = build_logit_rows(
        np.array([0, 3, 4], np.uint32), LogitRows.VERIFY, count=2
    )
    np.testing.assert_array_equal(later, [1, 2, 3, 3])


def test_unified_tail_projects_the_rows_once() -> None:
    projected: list[Tensor] = []

    def project(x: Tensor) -> Tensor:
        projected.append(x)
        return _project(x)

    with _trace(_hidden(), _ROWS) as (_, (h, rows)):
        outputs = unified_tail(
            h, rows, TapRecorder(()), LogitsHead(None, project)
        )

    assert isinstance(outputs, TailOutputs)
    (gathered,) = projected
    assert _dims(gathered) == ["logit_rows", "4"]
    assert _dims(outputs.logits) == ["logit_rows", "4"]
    assert outputs.logits.dtype == DType.float32
    assert outputs.hidden_states == ()
    assert outputs.state == ()


def test_unified_tail_returns_each_tap_in_declared_order() -> None:
    """The last-row tap gathers one row per request, and the multi-layer
    tap concatenates its captures."""
    taps = (
        TapSpec((1,), rows=LogitRows.LAST),
        TapSpec((2, 3), False, LogitRows.ALL),
    )
    with _trace(_hidden(), _ROWS, _OFFSETS, _hidden(width=2)) as (
        _,
        (h, rows, offsets, part),
    ):
        recorder = TapRecorder(taps)
        recorder(1, part)
        recorder(2, part)
        recorder(3, h)
        outputs = unified_tail(
            h,
            rows,
            recorder,
            LogitsHead(None, _project),
            input_row_offsets=offsets,
        )
        last, joined = outputs.hidden_states
        assert last.shape[0] == offsets[1:].shape[0]

    assert _dims(last)[1] == "2"
    assert _dims(joined) == ["tokens", "6"]


@pytest.mark.parametrize("per_device", [True, False])
def test_a_tap_keeps_every_shard_only_when_per_device(
    per_device: bool,
) -> None:
    """The default collapses to the first shard, which the sampler and the
    echo path read."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    tap = TapSpec((0,), per_device=per_device, rows=LogitRows.ALL)
    with _trace(_hidden(), _ROWS, _hidden(), _hidden()) as (
        _,
        (h, rows, first, second),
    ):
        replicated = Tensor.from_shard_values(
            [first, second], DeviceMapping(mesh, (Replicated(),))
        )
        recorder = TapRecorder((tap,))
        recorder(0, replicated)
        (hidden,) = unified_tail(
            h, rows, recorder, LogitsHead(None, _project)
        ).hidden_states

    assert hidden.is_distributed is per_device
    if per_device:
        assert len(hidden.local_shards) == 2


def test_tap_recorder_orders_the_recorded_layers_per_tap() -> None:
    """A model hands the layers its stack loop recorded; the recorder orders
    them per tap, and a final-layer tap reads the last hidden state."""
    h, first, third = (_t(np.zeros((1, 1), np.float32)) for _ in range(3))
    taps = (
        TapSpec((3, 1), rows=LogitRows.ALL),
        TapSpec((-1,), rows=LogitRows.LAST),
    )
    recorder = TapRecorder(taps)
    assert recorder.layers == (1, 3)
    recorder(1, first)
    recorder(3, third)
    captures = recorder.captures(h)
    assert [id(c) for c in captures] == [id(third), id(first), id(h)]
    other = _t(np.ones((1, 1), np.float32))
    explicit = TapRecorder(taps, final=other)
    explicit(1, first)
    explicit(3, third)
    assert explicit.captures(h)[2] is other


def test_gather_per_shard_keeps_the_hidden_states_placement() -> None:
    """Each device gathers by its own indices, and the result is placed as
    the rows it gathers from."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    sharded = DeviceMapping(mesh, (Sharded(0),))
    index = TensorType(DType.int32, ["i"], _CPU)
    with _trace(_hidden(rows="t0"), _hidden(rows="t1"), index, index) as (
        _,
        (h0, h1, i0, i1),
    ):
        h = Tensor.from_shard_values([h0, h1], sharded)
        indices = Tensor.from_shard_values([i0, i1], sharded)
        kept = gather_per_shard(h, indices, degree=2)

    assert kept.mapping == sharded
    assert [_dims(shard) for shard in kept.local_shards] == [
        ["i", "4"],
        ["i", "4"],
    ]


def test_verify_rows_take_the_offsets_placement() -> None:
    """A TP verify replicates the offsets on every device, so each device
    builds the batch's rows."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    with _trace(_OFFSETS, _COUNT) as (_, (offsets, count)):
        rows = graph_verify_rows(offsets, count)
        named = graph_verify_rows(offsets, count, name="second_frame")
        replicated = graph_verify_rows(
            Tensor.from_shard_values(
                [offsets, offsets], DeviceMapping(mesh, (Replicated(),))
            ),
            count,
        )

    assert rows.dtype == DType.int64
    assert _dims(rows) == ["verify_rows_flat"]
    assert _dims(named) == ["second_frame"]
    assert not rows.is_distributed
    assert replicated.is_distributed
    assert len(replicated.local_shards) == 2


def test_flag_off_verify_rows_stage_no_clamp_and_no_cast() -> None:
    """Without per-row counts the rows are the trailing range of each
    request, as the decoders gathered them."""
    with _trace(_OFFSETS) as (graph, (offsets,)):
        graph_verify_rows(offsets, 3)
        squashed = [op.lower().replace("_", "") for op in _ops(graph)]

    assert not any("select" in op or "greaterequal" in op for op in squashed)


def test_flag_off_data_parallel_verify_rows_come_from_each_replicas_offsets() -> (
    None
):
    """Each replica builds its trailing rows from its own offsets, with no
    clamp and no cast, as the decoders' trailing gather did."""
    _mesh, sharded, types = _dp_hidden()
    with _trace(*types[2:]) as (graph, (o0, o1)):
        local = Tensor.from_shard_values([o0, o1], sharded)
        rows = graph_verify_rows(local, 3, degree=2, local_offsets=local)
        squashed = [op.lower().replace("_", "") for op in _ops(graph)]

    assert len(rows.local_shards) == 2
    assert all(r.dtype == DType.int64 for r in rows.local_shards)
    assert not any("select" in op or "greaterequal" in op for op in squashed)


def test_a_one_replica_last_tail_derives_its_rows_without_a_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``LastRows`` tells the tail to derive the rows from the offsets."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    replicated = DeviceMapping(mesh, (Replicated(),))

    def refuse(value: Tensor, mesh: DeviceMesh) -> Tensor:
        raise AssertionError("a LAST tail broadcasts nothing")

    monkeypatch.setattr(F, "distributed_broadcast", refuse)
    with _trace(_hidden(), _hidden(), _OFFSETS, _OFFSETS, _OFFSETS) as (
        _,
        (h0, h1, o0, o1, rows_offsets),
    ):
        unified_tail(
            Tensor.from_shard_values([h0, h1], replicated),
            LastRows(rows_offsets),
            TapRecorder(()),
            LogitsHead(norm=no_norm, project=_project),
            rows=TailRows(LogitRows.LAST, 1),
            input_row_offsets=Tensor.from_shard_values([o0, o1], replicated),
        )


def test_explicit_rows_win_over_a_last_row_kind() -> None:
    """A caller's own rows are gathered, not replaced by each request's last
    row."""
    with _trace(_hidden(), _ROWS, _OFFSETS) as (graph, (h, rows, offsets)):
        unified_tail(
            h,
            rows,
            TapRecorder(()),
            LogitsHead(norm=None, project=_project),
            rows=TailRows(LogitRows.LAST, 1),
            input_row_offsets=offsets,
        )
        squashed = [op.lower() for op in _ops(graph)]
    assert not any(op.endswith(".sub") for op in squashed)


@pytest.mark.parametrize(
    "indices",
    [
        pytest.param([0, 1, 2, 3], id="identity"),
        pytest.param([2, 0], id="subset"),
        pytest.param([2, 2, 0], id="repeated"),
    ],
)
def test_all_rows_project_the_callers_explicit_rows(
    indices: list[int],
) -> None:
    """Explicit rows stay authoritative for ALL logits and a VERIFY tap."""
    rows_type = TensorType(DType.int32, [len(indices)], _CPU)
    with _trace(_hidden(), rows_type, _hidden()) as (graph, (h, rows, capture)):
        recorder = TapRecorder((TapSpec((0,), rows=LogitRows.VERIFY),))
        recorder(0, capture)
        outputs = unified_tail(
            h,
            rows,
            recorder,
            LogitsHead(norm=None, project=_project),
            rows=TailRows(LogitRows.ALL, 1),
        )
        block = graph._mlir_op.regions[0].blocks[0]
        gathers = [op for op in block.operations if "gather" in op.name.lower()]
        supplied = block.arguments[1]
        width = str(len(indices))
    assert _dims(outputs.logits) == [width, "4"]
    assert _dims(outputs.hidden_states[0]) == [width, "4"]
    assert len(gathers) == 2
    assert all(op.operands[1] == supplied for op in gathers)


def test_all_rows_marker_projects_every_row_without_a_gather() -> None:
    """AllRows is the identity selection, with no gather for logits or taps."""
    with _trace(_hidden(), _hidden()) as (graph, (h, capture)):
        recorder = TapRecorder((TapSpec((0,), rows=LogitRows.VERIFY),))
        recorder(0, capture)
        outputs = unified_tail(
            h,
            AllRows(),
            recorder,
            LogitsHead(norm=None, project=_project),
            rows=TailRows(LogitRows.ALL, 1),
        )
        ops = _ops(graph)
    assert _dims(outputs.logits) == ["tokens", "4"]
    assert _dims(outputs.hidden_states[0]) == ["tokens", "4"]
    assert not any("gather" in op.lower() for op in ops)


@pytest.mark.parametrize("marker", ["last", "verify"])
def test_a_row_marker_on_a_mesh_refuses_missing_device_offsets(
    marker: str,
) -> None:
    """A marker on a mesh needs the caller's per-device offsets: without them
    the tail would broadcast rows the decoder derived per device."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    replicated = DeviceMapping(mesh, (Replicated(),))
    with _trace(_hidden(), _hidden(), _OFFSETS, _OFFSETS, _COUNT) as (
        _,
        (h0, h1, o0, o1, count),
    ):
        offsets = Tensor.from_shard_values([o0, o1], replicated)
        rows = (
            LastRows(offsets)
            if marker == "last"
            else VerifyRows(offsets, count)
        )
        with pytest.raises(ValueError, match="input_row_offsets"):
            unified_tail(
                Tensor.from_shard_values([h0, h1], replicated),
                rows,
                TapRecorder(()),
                LogitsHead(norm=no_norm, project=_project),
            )


@pytest.mark.parametrize(
    "pass_offsets", [True, False], ids=["with_offsets", "marker_only"]
)
def test_row_markers_refuse_offsets_on_another_device(
    pass_offsets: bool, _virtual_gpu: None
) -> None:
    """LastRows and VerifyRows reject offsets not on the hidden device."""
    gpu_hidden = TensorType(DType.float32, ["tokens", 4], DeviceRef.GPU(0))
    with _trace(gpu_hidden, _OFFSETS, _COUNT) as (_, (h, offsets, count)):
        head = LogitsHead(norm=None, project=_project)
        for marker in (LastRows(offsets), VerifyRows(offsets, count)):
            if pass_offsets:
                with pytest.raises(ValueError, match="row offsets"):
                    unified_tail(
                        h,
                        marker,
                        TapRecorder(()),
                        head,
                        input_row_offsets=offsets,
                    )
            else:
                with pytest.raises(ValueError, match="row offsets"):
                    unified_tail(h, marker, TapRecorder(()), head)


def test_last_rows_on_the_hidden_device_are_accepted(
    _virtual_gpu: None,
) -> None:
    """A LAST marker whose offsets sit on the hidden device traces cleanly."""
    gpu = DeviceRef.GPU(0)
    gpu_hidden = TensorType(DType.float32, ["tokens", 4], gpu)
    gpu_offsets = TensorType(DType.uint32, ["offsets"], gpu)
    with _trace(gpu_hidden, gpu_offsets) as (_, (h, offsets)):
        unified_tail(
            h,
            LastRows(offsets),
            TapRecorder(()),
            LogitsHead(norm=None, project=_project),
            rows=TailRows(LogitRows.LAST, 1),
            input_row_offsets=offsets,
        )


def test_explicit_logit_rows_still_validate_last_tap_offsets(
    _virtual_gpu: None,
) -> None:
    """A LAST tap reads offsets even when logits use explicit rows."""
    gpu_hidden = TensorType(DType.float32, ["tokens", 4], DeviceRef.GPU(0))
    gpu_rows = TensorType(DType.int32, ["logit_rows"], DeviceRef.GPU(0))
    with _trace(gpu_hidden, gpu_rows, _OFFSETS) as (_, (h, rows, offsets)):
        recorder = TapRecorder((TapSpec((-1,), rows=LogitRows.LAST),))
        with pytest.raises(ValueError, match="row offsets"):
            unified_tail(
                h,
                rows,
                recorder,
                LogitsHead(norm=None, project=_project),
                rows=TailRows(LogitRows.LAST, 1),
                input_row_offsets=offsets,
            )


def test_explicit_logit_rows_accept_last_tap_offsets_on_the_hidden_device() -> (
    None
):
    """A LAST tap with offsets on the hidden device gathers cleanly."""
    with _trace(_hidden(), _ROWS, _OFFSETS) as (_, (h, rows, offsets)):
        recorder = TapRecorder((TapSpec((-1,), rows=LogitRows.LAST),))
        outputs = unified_tail(
            h,
            rows,
            recorder,
            LogitsHead(norm=None, project=_project),
            rows=TailRows(LogitRows.LAST, 1),
            input_row_offsets=offsets,
        )
    assert len(outputs.hidden_states) == 1


def test_verify_rows_place_the_count_with_the_offsets(
    _virtual_gpu: None,
) -> None:
    # A spec verify runs on the accelerator while the count is a host input,
    # so the arithmetic must carry the count to the offsets' device.
    offsets = TensorType(DType.uint32, ["batch"], DeviceRef.GPU(0))
    with _trace(offsets, _COUNT) as (graph, (offsets_value, count)):
        graph.output(graph_verify_rows(offsets_value, count))


@pytest.mark.parametrize(
    ("taps", "recorded", "match"),
    [
        ((TapSpec((2, 3), rows=LogitRows.ALL),), (2,), "one capture per layer"),
        ((TapSpec((2,), rows=LogitRows.ALL),), (), "one capture per layer"),
        ((TapSpec((-1,), rows=LogitRows.LAST),), (), "input_row_offsets"),
        (
            (TapSpec((-1,), final_norm=True, rows=LogitRows.ALL),),
            (),
            "the model's norm",
        ),
    ],
)
def test_unified_tail_refuses_before_staging(
    taps: tuple[TapSpec, ...], recorded: tuple[int, ...], match: str
) -> None:
    """Every refusal raises before the tail stages an op."""
    with _trace(_hidden(), _ROWS) as (graph, (h, rows)):
        before = _ops(graph)
        recorder = TapRecorder(taps)
        for layer in recorded:
            recorder(layer, h)
        with pytest.raises(ValueError, match=match):
            unified_tail(h, rows, recorder, LogitsHead(None, _project))
        assert _ops(graph) == before


def test_head_scaling_divides_the_projected_logits() -> None:
    """A scaled head divides the float32 logits; an unscaled one divides
    nothing."""
    divides = {}
    for scaling in (1.0, 2.0):
        with _trace(_hidden(), _ROWS) as (graph, (h, rows)):
            head = LogitsHead(None, _project, scaling=scaling)
            unified_tail(h, rows, TapRecorder(()), head)
            divides[scaling] = [
                op
                for op in graph._mlir_op.regions[0].blocks[0].operations
                if op.name.endswith(".div")
            ]
    assert divides[1.0] == []
    (divide,) = divides[2.0]
    assert "f32" in str(divide.operands[0].type)


def test_a_mesh_verify_tail_broadcasts_nothing_main_did_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``VerifyRows`` carries the width, so each device builds its rows and
    its range from the offsets it holds, as the trailing gather on main did.
    Nothing is broadcast."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    replicated = DeviceMapping(mesh, (Replicated(),))
    broadcast = F.distributed_broadcast
    seen: list[tuple[DType, int]] = []

    def record(value: Tensor, target: DeviceMesh) -> Tensor:
        seen.append((value.dtype, value.rank))
        return broadcast(value, target)

    monkeypatch.setattr(F, "distributed_broadcast", record)
    with _trace(_hidden(), _hidden(), _OFFSETS, _OFFSETS, _COUNT) as (
        _,
        (h0, h1, o0, o1, count),
    ):
        offsets = Tensor.from_shard_values([o0, o1], replicated)
        unified_tail(
            Tensor.from_shard_values([h0, h1], replicated),
            VerifyRows(offsets, count),
            TapRecorder(()),
            LogitsHead(norm=no_norm, project=_project),
            input_row_offsets=offsets,
        )

    assert seen == []


def test_verify_rows_placed_on_a_mesh_broadcast_the_range_like_the_driver_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offsets on one device, placed on a mesh here, take the device-0 range
    plus one broadcast, as the driver's gathers did on main."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    broadcast = F.distributed_broadcast
    seen: list[tuple[DType, int]] = []

    def record(value: Tensor, target: DeviceMesh) -> Tensor:
        seen.append((value.dtype, value.rank))
        return broadcast(value, target)

    monkeypatch.setattr(F, "distributed_broadcast", record)
    with _trace(_OFFSETS, _COUNT) as (_, (offsets, count)):
        graph_verify_rows(offsets, count, mesh=mesh, broadcast_range=True)

    assert (DType.int64, 1) in seen
    assert len(seen) == 2


def test_a_verify_marker_carries_the_range_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decoder whose gather built one range and broadcast it says so on
    the marker; the tail then broadcasts the range and nothing else."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    replicated = DeviceMapping(mesh, (Replicated(),))
    seen = _record_broadcasts(monkeypatch)
    with _trace(_hidden(), _hidden(), _OFFSETS, _OFFSETS, _COUNT) as (
        _,
        (h0, h1, o0, o1, count),
    ):
        offsets = Tensor.from_shard_values([o0, o1], replicated)
        unified_tail(
            Tensor.from_shard_values([h0, h1], replicated),
            VerifyRows(offsets, count, broadcast_range=True),
            TapRecorder(()),
            LogitsHead(norm=no_norm, project=_project),
            input_row_offsets=offsets,
        )
    assert seen == [(DType.int64, 1)]


@pytest.mark.parametrize(
    ("offsets", "count", "expected"),
    [
        ([0, 3, 4], 2, [1, 2, 3, 3]),
        ([0, 1, 3], 2, [0, 0, 1, 2]),
        ([0, 2], 3, [1, 0, 1]),
        ([0], 2, []),
    ],
)
def test_plain_verify_rows_follow_the_host_padding(
    offsets: list[int], count: int, expected: list[int]
) -> None:
    """The host builder pads a request shorter than the width with its own
    last row. The graph builder's trace holds the same clamp, a select over
    the live ends in ``int64``; the values are checked on the host builder
    and the graph's own arithmetic is covered by the Mojo op tests."""
    host = build_logit_rows(np.array(offsets), LogitRows.VERIFY, count=count)
    assert host.tolist() == expected

    with _trace(_OFFSETS) as (graph, (graph_offsets,)):
        rows = plain_verify_rows(graph_offsets, count)
        text = str(graph)
    assert rows.dtype == DType.int64
    lines = text.splitlines()
    (select,) = [line for line in lines if ".select" in line]
    condition, kept, fallback = re.findall(
        r"%[\w.#]+", select.split("=", 1)[1]
    )[:3]

    def defining(value: str) -> str:
        (line,) = [x for x in lines if x.strip().startswith(f"{value} =")]
        return line

    # The clamp keeps a row at or after the request's start, else its last.
    assert "greater" in defining(condition).lower()
    assert "sub" in defining(kept).lower()
    assert "sub" in defining(fallback).lower()


def test_last_rows_stage_nothing_on_the_host() -> None:
    """A decode-only step stages no rows, and the sampler reads the logits in
    place."""
    offsets = np.array([0, 3, 4], np.uint32)
    assert host_logit_rows(LogitRows.LAST, offsets, CPU()) is None
    batch = [_context(3), _context(1)]
    assert sampler_rows(batch, LogitRows.LAST, 2) is None
    with pytest.raises(AssertionError, match="batch size"):
        sampler_rows(batch, LogitRows.LAST, 3)


def test_host_logit_rows_upload_verify_rows() -> None:
    offsets = np.array([0, 3, 4], np.uint32)
    staged = host_logit_rows(LogitRows.VERIFY, offsets, CPU(), count=2)
    assert staged is not None
    assert staged.dtype == DType.int32
    np.testing.assert_array_equal(staged.to_numpy(), [1, 2, 3, 3])


class _Echo(Module[..., tuple[Tensor, ...]]):
    def forward(self, *args: Tensor) -> tuple[Tensor, ...]:
        return args


def test_without_last_rows_input_drops_the_rows_of_a_derived_graph(
    _virtual_gpu: None,
) -> None:
    device_offsets = TensorType(
        DType.uint32, ["input_row_offsets_len"], DeviceRef.GPU(0)
    )
    types = [_hidden(), _ROWS, device_offsets]
    module = _Echo()

    wrapped, kept = without_last_rows_input(module, types, LogitRows.LAST)
    assert wrapped is not module
    assert list(kept) == [types[0], device_offsets]
    # The wrapped graph hands the module the last rows at the dropped slot.
    with _trace(_hidden(), device_offsets) as (_, (hidden, offsets)):
        received = wrapped(hidden, offsets)
        assert len(received) == 3
        assert received[0] is hidden
        assert received[2] is offsets
        assert isinstance(received[1], LastRows)
        assert received[1].offsets is offsets

    every, every_kept = without_last_rows_input(module, types, LogitRows.ALL)
    assert every is not module
    assert list(every_kept) == [types[0], device_offsets]
    with _trace(_hidden(), device_offsets) as (_, (hidden, offsets)):
        received = every(hidden, offsets)
        assert len(received) == 3
        assert received[0] is hidden
        assert received[2] is offsets
        assert isinstance(received[1], AllRows)

    same, unchanged = without_last_rows_input(module, types, LogitRows.VERIFY)
    assert same is module
    assert unchanged == list(types)

    with pytest.raises(ValueError, match="device"):
        without_last_rows_input(module, [_hidden(), _ROWS], LogitRows.LAST)


def _dp_hidden() -> tuple[DeviceMesh, DeviceMapping, list[TensorType]]:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    types = [
        _hidden(rows="t0"),
        _hidden(rows="t1"),
        TensorType(DType.uint32, ["o0"], _CPU),
        TensorType(DType.uint32, ["o1"], _CPU),
    ]
    return mesh, DeviceMapping(mesh, (Sharded(0),)), types


@pytest.mark.parametrize(
    ("kind", "frame"),
    [(LogitRows.LAST, "frame"), (LogitRows.ALL, "t")],
)
def test_data_parallel_tail_gathers_each_replica_its_rows(
    kind: LogitRows, frame: str
) -> None:
    """Each replica projects its own rows; an ALL step projects every hidden
    row as it is, so the graph has no range, gather, nonzero or host read."""
    _mesh, sharded, types = _dp_hidden()
    seen: list[Tensor] = []

    def project(rows: Tensor) -> Tensor:
        seen.append(rows)
        return rows

    head = LogitsHead(norm=no_norm, project=project, join=Join.LOGITS)
    with _trace(*types) as (graph, (h0, h1, o0, o1)):
        out = unified_tail(
            Tensor.from_shard_values([h0, h1], sharded),
            AllRows() if kind is LogitRows.ALL else _t(np.zeros(2, np.int32)),
            TapRecorder(()),
            head,
            rows=TailRows(kind, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], sharded),
        )
        ops = _ops(graph)

    assert len(seen) == 1
    assert seen[0].is_distributed
    assert out.logits.dtype == DType.float32
    assert all("nonzero" not in op.lower().replace("_", "") for op in ops)
    if kind is LogitRows.LAST:
        assert [_dims(r) for r in seen[0].local_shards] == [
            ["o0 + -1", "4"],
            ["o1 + -1", "4"],
        ]
    else:
        assert [_dims(r) for r in seen[0].local_shards] == [
            ["t0", "4"],
            ["t1", "4"],
        ]
        assert not any(
            word in op.lower() for op in ops for word in ("range", "gather")
        )


def test_data_parallel_all_tail_gathers_explicit_rows() -> None:
    """An ALL step under data parallelism gathers the caller's rows."""
    _mesh, sharded, types = _dp_hidden()
    frame_types = [TensorType(DType.int32, [f"r{i}"], _CPU) for i in range(2)]
    seen: list[Tensor] = []

    def project(rows: Tensor) -> Tensor:
        seen.append(rows)
        return rows

    head = LogitsHead(norm=no_norm, project=project, join=Join.LOGITS)
    with _trace(*types, *frame_types) as (graph, (h0, h1, o0, o1, r0, r1)):
        out = unified_tail(
            Tensor.from_shard_values([h0, h1], sharded),
            Tensor.from_shard_values([r0, r1], sharded),
            TapRecorder(()),
            head,
            rows=TailRows(LogitRows.ALL, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], sharded),
        )
        block = graph._mlir_op.regions[0].blocks[0]
        gathers = [op for op in block.operations if "gather" in op.name.lower()]
        supplied = [block.arguments[4], block.arguments[5]]
    assert len(seen) == 1
    assert [_dims(shard) for shard in seen[0].local_shards] == [
        ["r0", "4"],
        ["r1", "4"],
    ]
    assert [op.operands[1] for op in gathers] == supplied
    assert out.logits.dtype == DType.float32


def test_join_replica_logits_concatenates_the_replicas_in_order() -> None:
    """The joined logits hold every replica's rows on one device, replica 0
    first, with no collective."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    sharded = DeviceMapping(mesh, (Sharded(0),))
    with _trace(_hidden(rows="ra"), _hidden(rows="rb")) as (graph, (a, b)):
        joined = join_replica_logits(
            Tensor.from_shard_values([a, b], sharded), 2
        )
        ops = _ops(graph)
        concat = [
            op
            for op in graph._mlir_op.regions[0].blocks[0].operations
            if "concat" in op.name.lower()
        ]

    assert [_dims(joined)[1]] == ["4"]
    assert "ra" in _dims(joined)[0] and "rb" in _dims(joined)[0]
    assert len(concat) == 1
    operand_types = [str(operand.type) for operand in concat[0].operands]
    assert "ra" in operand_types[0] and "rb" in operand_types[1]
    assert not any("allgather" in op.lower() for op in ops)


def test_logits_join_concatenates_each_replicas_logits_in_replica_order() -> (
    None
):
    """Join.LOGITS returns one logits tensor on the first device holding
    replica 0's rows, then replica 1's, and no allgather joins them."""
    _mesh, sharded, types = _dp_hidden()
    head = LogitsHead(norm=no_norm, project=_project, join=Join.LOGITS)
    with _trace(*types) as (graph, (h0, h1, o0, o1)):
        out = unified_tail(
            Tensor.from_shard_values([h0, h1], sharded),
            _t(np.zeros(2, np.int32)),
            TapRecorder(()),
            head,
            rows=TailRows(LogitRows.LAST, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], sharded),
        )
        ops = _ops(graph)
        concat = [
            op
            for op in graph._mlir_op.regions[0].blocks[0].operations
            if "concat" in op.name.lower()
        ]

    assert not out.logits.is_distributed
    assert _dims(out.logits)[1] == "4"
    assert len(concat) == 1
    operand_types = [str(operand.type) for operand in concat[0].operands]
    assert "add(o0, -1)" in operand_types[0]
    assert "add(o1, -1)" in operand_types[1]
    assert not any("allgather" in op.lower() for op in ops)


@pytest.mark.parametrize("kind", [LogitRows.LAST, LogitRows.VERIFY])
def test_one_replica_decode_and_verify_tails_read_nothing_on_the_host(
    kind: LogitRows,
) -> None:
    """The captured decode and verify graphs hold no nonzero and no host
    read, since a graph capture can't record either."""
    with _trace(_hidden(), _OFFSETS) as (graph, (h, offsets)):
        rows = (
            LastRows(offsets)
            if kind is LogitRows.LAST
            else graph_verify_rows(offsets, 3)
        )
        unified_tail(
            h,
            rows,
            TapRecorder(()),
            LogitsHead(norm=no_norm, project=_project),
            rows=TailRows(kind, 1),
            input_row_offsets=offsets,
        )
        ops = _ops(graph)

    squashed = [op.lower().replace("_", "") for op in ops]
    assert not any("nonzero" in op or "tohost" in op for op in squashed), ops


def test_data_parallel_tail_refuses_a_missing_frame_source() -> None:
    _mesh, sharded, types = _dp_hidden()
    head = LogitsHead(norm=no_norm, project=no_norm)
    with _trace(*types) as (_, (h0, h1, _o0, _o1)):
        with pytest.raises(ValueError, match="replica row offsets"):
            unified_tail(
                Tensor.from_shard_values([h0, h1], sharded),
                _t(np.zeros(2, np.int32)),
                TapRecorder(()),
                head,
                rows=TailRows(LogitRows.LAST, 2),
            )


def test_logits_head_applies_norm_then_project() -> None:
    calls: list[str] = []

    def norm(x: Tensor) -> Tensor:
        calls.append("norm")
        return x

    def project(x: Tensor) -> Tensor:
        calls.append("project")
        return x

    head = LogitsHead(norm=norm, project=project, scaling=2.0)
    with _trace(_hidden()) as (_, (h,)):
        logits = head(h)

    assert calls == ["norm", "project"]
    assert _dims(logits) == ["tokens", "4"]


def test_the_default_head_keeps_the_projection_dtype() -> None:
    """The head adds no cast, so the samplers read the projection's dtype.

    Scaling divides in float32, casting the selected rows.
    """

    def tail_ops(scaling: float) -> tuple[list[str], DType]:
        with _trace(TensorType(DType.bfloat16, ["tokens", 4], _CPU), _ROWS) as (
            graph,
            (h, rows),
        ):
            outputs = unified_tail(
                h,
                rows,
                TapRecorder(()),
                LogitsHead(None, no_norm, scaling=scaling),
            )
            return _ops(graph), outputs.logits.dtype

    unscaled, unscaled_dtype = tail_ops(1.0)
    assert unscaled_dtype == DType.bfloat16
    assert not [name for name in unscaled if "cast" in name], unscaled

    scaled, scaled_dtype = tail_ops(2.0)
    casts = [i for i, name in enumerate(scaled) if "cast" in name]
    gathers = [i for i, name in enumerate(scaled) if "gather" in name]
    assert scaled_dtype == DType.float32
    assert len(casts) == 1 and gathers and gathers[-1] < casts[0], scaled


def test_head_built_in_forward_projects_with_the_copies_weights() -> None:
    """A head holds no weights of its own, so a module copied after a tree
    map builds its head from the copy's weights."""

    class _Tail(Module[[Tensor], Tensor]):
        def __init__(self) -> None:
            super().__init__()
            self.weight = Tensor.from_dlpack(np.ones((4, 4), np.float32))
            self.used: list[Tensor] = []

        def forward(self, h: Tensor) -> Tensor:
            head = LogitsHead(norm=no_norm, project=self._project)
            return head(h)

        def _project(self, x: Tensor) -> Tensor:
            self.used.append(self.weight)
            return x @ self.weight

    module = _Tail()
    copy = tree.map(
        lambda leaf: Tensor.from_dlpack(np.full((4, 4), 2, np.float32)),
        module,
        leaf=Tensor,
    )
    assert copy.weight is not module.weight
    with _trace(_hidden()) as (_, (h,)):
        copy(h)
    assert copy.used == [copy.weight]
    assert module.used == []


def test_graph_verify_rows_data_parallel_needs_splits_and_a_mesh() -> None:
    with _trace(_OFFSETS) as (_, (offsets,)):
        with pytest.raises(ValueError, match="splits"):
            graph_verify_rows(offsets, 3, degree=2)


def test_row_decoder_inputs_require_the_rows() -> None:
    fields = {"tokens": None, "input_row_offsets": None, "kv": None}
    with pytest.raises(TypeError, match="logit_rows"):
        RowDecoderInputs(**fields)
    assert RowDecoderInputs(logit_rows=None, **fields).logit_rows is None


def test_tap_recorder_never_calls_final_without_a_tap_that_reads_it() -> None:
    calls: list[str] = []

    def final() -> Tensor:
        calls.append("final")
        raise AssertionError("final must stay lazy")

    with _trace(_hidden()) as (_, (h,)):
        assert TapRecorder((), final=final).captures(h) == ()
        recorder = TapRecorder((TapSpec(layers=(1,)),), final=final)
        recorder(1, h)
        assert recorder.captures(h) == (h,)
    assert calls == []


def test_data_parallel_tail_gathers_the_rows_before_a_rows_join() -> None:
    """Join.ROWS hands the head every replica's rows, allgathered once."""
    _mesh, sharded, types = _dp_hidden()
    seen: list[Tensor] = []

    def project(rows: Tensor) -> Tensor:
        seen.append(rows)
        return rows

    head = LogitsHead(norm=no_norm, project=project, join=Join.ROWS)
    with _trace(*types) as (_, (h0, h1, o0, o1)):
        out = unified_tail(
            Tensor.from_shard_values([h0, h1], sharded),
            _t(np.zeros(2, np.int32)),
            TapRecorder(()),
            head,
            rows=TailRows(LogitRows.LAST, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], sharded),
        )

    assert len(seen) == 1
    assert seen[0].is_distributed
    assert seen[0].mapping.is_fully_replicated
    assert not out.logits.is_distributed
    assert out.logits.dtype == DType.float32


def test_local_frame_verify_rows_broadcast_only_the_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With each replica's own offsets and live ends, the per-row frames come
    from them directly: one frame per replica. Only the width's range and the
    per-request lengths are broadcast, never the live ends or the offsets."""
    broadcast = F.distributed_broadcast
    seen: list[DType] = []

    def record(value: Tensor, target: DeviceMesh) -> Tensor:
        seen.append(value.dtype)
        return broadcast(value, target)

    monkeypatch.setattr(F, "distributed_broadcast", record)
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    sharded = DeviceMapping(mesh, (Sharded(0),))
    lengths = TensorType(DType.int32, ["requests"], _CPU)
    splits = TensorType(DType.int64, [3], _CPU)
    types = [
        TensorType(DType.uint32, ["o0"], _CPU),
        TensorType(DType.uint32, ["o1"], _CPU),
        TensorType(DType.int64, ["e0"], _CPU),
        TensorType(DType.int64, ["e1"], _CPU),
        lengths,
        splits,
    ]
    with _trace(*types) as (_, (o0, o1, e0, e1, k, cuts)):
        local = Tensor.from_shard_values([o0, o1], sharded)
        frames = graph_verify_rows(
            local,
            3,
            lengths=k,
            live_ends=Tensor.from_shard_values([e0, e1], sharded),
            splits=cuts,
            degree=2,
            mesh=mesh,
            local_offsets=local,
            local_frame=True,
            broadcast_range=True,
        )

    assert frames.is_distributed
    assert len(frames.local_shards) == 2
    assert all(shard.dtype == DType.int64 for shard in frames.local_shards)
    assert sorted(seen, key=str) == [DType.int32, DType.int64]


def test_graph_verify_rows_gives_each_replica_its_own_frame() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    lengths = TensorType(DType.int32, ["requests"], _CPU)
    live = TensorType(DType.int64, ["requests"], _CPU)
    splits = TensorType(DType.int64, [3], _CPU)
    with _trace(_OFFSETS, lengths, live, splits) as (
        _,
        (offsets, k, ends, cuts),
    ):
        frames = graph_verify_rows(
            offsets,
            3,
            lengths=k,
            live_ends=ends,
            splits=cuts,
            degree=2,
            mesh=mesh,
        )

    assert frames.is_distributed
    assert not frames.mapping.is_fully_replicated
    assert len(frames.local_shards) == 2
    for shard in frames.local_shards:
        assert shard.dtype == DType.int64
        assert shard.device == CPU()
        assert len(shard.shape) == 1


def _record_broadcasts(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[DType, int]]:
    broadcast = F.distributed_broadcast
    seen: list[tuple[DType, int]] = []

    def record(value: Tensor, target: DeviceMesh) -> Tensor:
        seen.append((value.dtype, value.rank))
        return broadcast(value, target)

    monkeypatch.setattr(F, "distributed_broadcast", record)
    return seen


@pytest.mark.parametrize("adaptive", [False, True])
def test_the_range_choice_is_the_callers_for_distributed_offsets(
    monkeypatch: pytest.MonkeyPatch, adaptive: bool
) -> None:
    """With offsets already on the mesh, ``broadcast_range`` alone decides
    whether the width's range is built once and broadcast, as the driver's
    gathers did, or on every device, as a model's own trailing gather did."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    replicated = DeviceMapping(mesh, (Replicated(),))
    lengths = TensorType(DType.int32, ["requests"], _CPU)
    counts = []
    for broadcast_range in (False, True):
        seen = _record_broadcasts(monkeypatch)
        with _trace(_OFFSETS, _OFFSETS, _COUNT, lengths) as (
            _,
            (o0, o1, count, k),
        ):
            graph_verify_rows(
                Tensor.from_shard_values([o0, o1], replicated),
                count,
                lengths=k if adaptive else None,
                broadcast_range=broadcast_range,
            )
        counts.append(list(seen))
    unbroadcast, broadcast = counts
    assert (DType.int64, 1) not in unbroadcast
    assert broadcast.count((DType.int64, 1)) == 1
    assert len(broadcast) == len(unbroadcast) + 1


def test_a_fixed_data_parallel_frame_builds_its_range_on_the_mesh_by_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixed-width data-parallel rows from each replica's own offsets take
    one broadcast of the range only when the caller asks for it."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    sharded = DeviceMapping(mesh, (Sharded(0),))
    splits = TensorType(DType.int64, [3], _CPU)
    seen_by_choice = []
    for broadcast_range in (False, True):
        seen = _record_broadcasts(monkeypatch)
        with _trace(_OFFSETS, _OFFSETS, splits) as (_, (o0, o1, cuts)):
            local = Tensor.from_shard_values([o0, o1], sharded)
            graph_verify_rows(
                local,
                3,
                splits=cuts,
                degree=2,
                mesh=mesh,
                local_offsets=local,
                broadcast_range=broadcast_range,
            )
        seen_by_choice.append(list(seen))
    assert seen_by_choice == [[], [(DType.int64, 1)]]


def test_adaptive_data_parallel_rows_widen_only_the_local_slice() -> None:
    """Each replica rebases its slice in the batch's own dtype and widens the
    result, so no whole-batch ``int64`` copy is built on every device."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    lengths = TensorType(DType.int32, ["requests"], _CPU)
    live = TensorType(DType.uint32, ["live"], _CPU)
    splits = TensorType(DType.int64, [3], _CPU)
    with _trace(_OFFSETS, lengths, live, splits) as (
        graph,
        (offsets, k, ends, cuts),
    ):
        graph_verify_rows(
            offsets,
            3,
            lengths=k,
            live_ends=ends,
            splits=cuts,
            degree=2,
            mesh=mesh,
        )
        text = str(graph)
    casts = [line for line in text.splitlines() if "cast" in line]
    assert casts, "the widening casts are in the trace"
    assert not [line for line in casts if "[live]" in line]
    assert not [line for line in casts if "[offsets]" in line]


def test_a_data_parallel_frame_must_split_along_the_replica_axis_only() -> None:
    """On a two-by-two mesh, rows split along the tensor-parallel axis pair
    different requests inside one replica, so the check refuses them."""
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("dp", "tp"))
    types = [TensorType(DType.int64, [f"r{i}"], _CPU) for i in range(4)]
    hidden_types = [_hidden(rows=f"t{i}") for i in range(4)]
    with _trace(*hidden_types, *types) as (_, values):
        h = Tensor.from_shard_values(
            values[:4], DeviceMapping(mesh, (Unknown(), Replicated()))
        )

        def rows(*placements: Unknown | Replicated) -> Tensor:
            return Tensor.from_shard_values(
                values[4:], DeviceMapping(mesh, placements)
            )

        _check_rows_placement(
            h, rows(Unknown(), Replicated()), per_replica=True, degree=2
        )
        for wrong in (
            rows(Replicated(), Unknown()),
            rows(Unknown(), Unknown()),
        ):
            with pytest.raises(ValueError, match="own frame"):
                _check_rows_placement(h, wrong, per_replica=True, degree=2)
        with pytest.raises(ValueError, match="own frame"):
            _check_rows_placement(
                h,
                rows(Replicated(), Replicated()),
                per_replica=True,
                degree=2,
            )
        with pytest.raises(ValueError, match="whole batch on every device"):
            _check_rows_placement(
                h, rows(Unknown(), Replicated()), per_replica=False
            )


def test_the_frame_builder_keeps_the_replica_grouping_in_its_mapping() -> None:
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("dp", "tp"))
    assert replica_axis(mesh, 2) == 0
    assert replica_frame_mapping(mesh, 2).placements == (
        Unknown(),
        Replicated(),
    )
    levels = DeviceMesh((CPU(),) * 4, (2, 2, 1), ("dp", "l1", "l2"))
    assert replica_axis(levels, 2) == 0
    flat = DeviceMesh((CPU(),) * 2, (2,), ("dp",))
    assert replica_axis(flat, 2) is None


def test_a_mesh_without_the_leading_replica_axis_is_refused() -> None:
    """Frames and the logits join take the replicas as consecutive device
    groups, so a swapped or ambiguous mesh fails with a clear error."""
    for shape, names in (
        ((2, 2), ("tp", "dp")),
        ((2, 2), ("a", "dp")),
        ((4, 2), ("a", "b")),
        ((2, 2), ("a", "b")),
        ((2, 2, 1), ("a", "dp", "c")),
    ):
        mesh = DeviceMesh((CPU(),) * math.prod(shape), shape, names)
        with pytest.raises(ValueError, match="leading axis"):
            replica_axis(mesh, 2)
    flat = DeviceMesh((CPU(),) * 4, (4,), ("dp",))
    with pytest.raises(ValueError, match="one device per replica"):
        replica_axis(flat, 2)
    unnamed = DeviceMesh((CPU(),) * 6, (2, 1, 3), ("a", "b", "c"))
    assert replica_axis(unnamed, 2) == 0


def test_the_builder_and_the_check_agree_on_the_accepted_mesh() -> None:
    """The frames the builder returns for a leading-replica mesh pass the
    gather's placement check against hidden states placed the same way, and
    a swapped mesh is refused before any frame is built."""
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("dp", "tp"))
    types = [TensorType(DType.uint32, [f"o{i}"], _CPU) for i in range(4)]
    splits = TensorType(DType.int64, [3], _CPU)
    hidden = [_hidden(rows=f"t{i}") for i in range(4)]
    with _trace(*types, splits, *hidden) as (_, values):
        local = Tensor.from_shard_values(
            values[:4], replica_frame_mapping(mesh, 2)
        )
        frames = graph_verify_rows(
            local,
            3,
            splits=values[4],
            degree=2,
            mesh=mesh,
            local_offsets=local,
        )
        h = Tensor.from_shard_values(values[5:], replica_frame_mapping(mesh, 2))
        assert len(frames.local_shards) == 4
        assert frames.mapping.placements == (Unknown(), Replicated())
        _check_rows_placement(h, frames, per_replica=True, degree=2)

        swapped = DeviceMesh((CPU(),) * 4, (2, 2), ("tp", "dp"))
        bad = Tensor.from_shard_values(
            values[:4], DeviceMapping(swapped, (Replicated(), Unknown()))
        )
        with pytest.raises(ValueError, match="leading axis"):
            graph_verify_rows(
                bad,
                3,
                splits=values[4],
                degree=2,
                mesh=swapped,
                local_offsets=bad,
            )


def _device() -> Device:
    return NonCallableMock(spec=Device)


def _placed_like(
    devices: tuple[Device, ...], *, replicated: bool, shape: tuple[int, ...]
) -> Tensor:
    """A distributed stand-in that carries only a mesh and a partition."""
    mesh = DeviceMesh(devices, shape, ("a", "b")[: len(shape)])
    return NonCallableMock(
        spec=Tensor,
        is_distributed=True,
        mapping=NonCallableMock(
            mesh=mesh, placements=(), is_fully_replicated=replicated
        ),
    )


def test_staged_rows_must_sit_on_the_hidden_states_mesh_and_order() -> None:
    """Every gather checks the rows' mesh, device order and partition before
    it pairs shards, so a mismatch fails here and not as a misread."""
    first, second, third = _device(), _device(), _device()
    h = _placed_like((first, second), replicated=False, shape=(2,))

    same = _placed_like((first, second), replicated=True, shape=(2,))
    assert stage_tail_rows(h, same) is same

    reversed_order = _placed_like((second, first), replicated=True, shape=(2,))
    with pytest.raises(ValueError, match="another mesh or device order"):
        stage_tail_rows(h, reversed_order)

    other_mesh = _placed_like((first, third), replicated=True, shape=(2,))
    with pytest.raises(ValueError, match="another mesh or device order"):
        stage_tail_rows(h, other_mesh)

    other_shape = _placed_like((first, second), replicated=True, shape=(1, 2))
    with pytest.raises(ValueError, match="another mesh or device order"):
        stage_tail_rows(h, other_shape)

    per_replica = _placed_like((first, second), replicated=False, shape=(2,))
    with pytest.raises(ValueError, match="whole batch on every device"):
        stage_tail_rows(h, per_replica)


def test_offsets_must_sit_on_the_hidden_states_device_or_mesh() -> None:
    """Offsets on another device, mesh or order fail before derivation."""
    first, second, third = _device(), _device(), _device()
    h = _placed_like((first, second), replicated=False, shape=(2,))
    same = _placed_like((first, second), replicated=True, shape=(2,))
    _check_offsets_placement(h, same)
    reversed_order = _placed_like((second, first), replicated=True, shape=(2,))
    with pytest.raises(ValueError, match="another mesh or device order"):
        _check_offsets_placement(h, reversed_order)
    other_mesh = _placed_like((first, third), replicated=True, shape=(2,))
    with pytest.raises(ValueError, match="another mesh or device order"):
        _check_offsets_placement(h, other_mesh)
    single_offsets = NonCallableMock(spec=Tensor, is_distributed=False)
    with pytest.raises(ValueError, match="distributed"):
        _check_offsets_placement(h, single_offsets)
    single_h = NonCallableMock(spec=Tensor, is_distributed=False, device=first)
    wrong = NonCallableMock(spec=Tensor, is_distributed=False, device=second)
    with pytest.raises(ValueError, match="another device"):
        _check_offsets_placement(single_h, wrong)
    same_device = NonCallableMock(
        spec=Tensor, is_distributed=False, device=first
    )
    _check_offsets_placement(single_h, same_device)


def test_distributed_rows_refuse_single_device_hidden_states() -> None:
    rows = _placed_like((_device(), _device()), replicated=True, shape=(2,))
    with _trace(_hidden()) as (_, (h,)):
        with pytest.raises(ValueError, match="single-device"):
            stage_tail_rows(h, rows)


def test_a_data_parallel_verify_frame_must_be_each_replicas_own() -> None:
    """A replicated frame, or one on another mesh, fails before the gather
    pairs shards with frames."""
    mesh, sharded, types = _dp_hidden()
    replicated = DeviceMapping(mesh, (Replicated(),))
    other = DeviceMesh((CPU(), CPU(), CPU()), (3,), ("dp",))
    frame_types = [TensorType(DType.int64, [f"f{i}"], _CPU) for i in range(2)]
    with _trace(*types, *frame_types) as (_, (h0, h1, o0, o1, r0, r1)):
        h = Tensor.from_shard_values([h0, h1], sharded)
        offsets = Tensor.from_shard_values([o0, o1], sharded)
        head = LogitsHead(norm=None, project=_project)
        rows = TailRows(LogitRows.VERIFY, 2)
        for frames, match in (
            (Tensor.from_shard_values([r0, r1], replicated), "own frame"),
            (
                Tensor.from_shard_values(
                    [r0, r1, r0], DeviceMapping(other, (Sharded(0),))
                ),
                "another mesh or device order",
            ),
        ):
            with pytest.raises(ValueError, match=match):
                unified_tail(
                    h,
                    frames,
                    TapRecorder(()),
                    head,
                    rows=rows,
                    input_row_offsets=offsets,
                )


def test_data_parallel_last_offsets_must_sit_on_the_hidden_states_mesh() -> (
    None
):
    _, sharded, types = _dp_hidden()
    other = DeviceMesh((CPU(), CPU(), CPU()), (3,), ("dp",))
    with _trace(*types, TensorType(DType.uint32, ["o2"], _CPU)) as (
        _,
        (h0, h1, o0, o1, o2),
    ):
        h = Tensor.from_shard_values([h0, h1], sharded)
        offsets = Tensor.from_shard_values(
            [o0, o1, o2], DeviceMapping(other, (Sharded(0),))
        )
        with pytest.raises(ValueError, match="another mesh or device order"):
            unified_tail(
                h,
                LastRows(offsets),
                TapRecorder(()),
                LogitsHead(norm=None, project=_project),
                rows=TailRows(LogitRows.LAST, 2),
                input_row_offsets=offsets,
            )


def test_a_marker_derives_its_rows_in_one_place() -> None:
    """``rows_tensor`` and the tail share one derivation."""
    with _trace(_OFFSETS, _COUNT, _hidden()) as (_, (offsets, count, h)):
        assert rows_tensor(LastRows(offsets)).dtype == DType.uint32
        assert rows_tensor(VerifyRows(offsets, count)).dtype == DType.int64
        with pytest.raises(ValueError, match="every hidden row"):
            rows_tensor(AllRows())
        with pytest.raises(ValueError, match="every hidden row"):
            resolve_logit_rows(h, AllRows(), None)


def test_finish_logits_selects_then_converts_then_scales() -> None:
    order: list[str] = []

    def convert(x: Tensor) -> Tensor:
        order.append("convert")
        return x.cast(DType.float32)

    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [TensorType(DType.bfloat16, ["rows", 4], _CPU)] * 2
    with _trace(*types) as (graph, (a, b)):
        replicated = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Replicated(),))
        )
        out = finish_logits(replicated, convert=convert, scaling=2.0)
        ops = _ops(graph)

    assert order == ["convert"]
    assert not out.is_distributed
    assert out.dtype == DType.float32
    assert ops.index(next(o for o in ops if o.endswith(".cast"))) < ops.index(
        next(o for o in ops if o.endswith(".div"))
    )


def test_finish_logits_refuses_logits_that_are_not_replicated() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [TensorType(DType.float32, ["rows", 4], _CPU)] * 2
    with _trace(*types) as (_, (a, b)):
        split = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Sharded(1),))
        )
        with pytest.raises(ValueError, match="gather the vocabulary"):
            finish_logits(split)


def test_finish_logits_without_scaling_or_convert_adds_no_op() -> None:
    with _trace(_hidden()) as (graph, (x,)):
        before = _ops(graph)
        assert finish_logits(x) is x
        assert _ops(graph) == before


def test_gather_vocabulary_replicates_only_the_vocabulary_shards() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [TensorType(DType.float32, ["rows", 4], _CPU)] * 2
    with _trace(*types) as (_, (a, b)):
        split = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Sharded(1),))
        )
        gathered = gather_vocabulary(split)
        assert gathered.mapping.is_fully_replicated
        assert [_dims(s) for s in gathered.local_shards] == [["rows", "8"]] * 2
        # Nothing to gather: the same tensor comes back.
        replicated = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Replicated(),))
        )
        assert gather_vocabulary(replicated) is replicated
        rows = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Sharded(0),))
        )
        assert gather_vocabulary(rows) is rows


def test_gather_vocabulary_leaves_a_single_device_logits_alone() -> None:
    with _trace(_hidden()) as (graph, (x,)):
        before = _ops(graph)
        assert gather_vocabulary(x) is x
        assert _ops(graph) == before


def test_gather_vocabulary_keeps_the_replica_axis_of_a_data_parallel_mesh() -> (
    None
):
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("dp", "tp"))
    types = [
        TensorType(DType.float32, [f"r{i // 2}", 4], _CPU) for i in range(4)
    ]
    with _trace(*types) as (_, values):
        split = Tensor.from_shard_values(
            values, DeviceMapping(mesh, (Unknown(), Sharded(1)))
        )
        gathered = gather_vocabulary(split)
    assert gathered.mapping.placements == (Unknown(), Replicated())


def test_place_rows_replaces_the_row_join_of_a_rows_head() -> None:
    _mesh, sharded, types = _dp_hidden()
    placed: list[Tensor] = []
    chosen: list[Tensor] = []
    seen: list[Tensor] = []

    def place(rows: Tensor) -> Tensor:
        placed.append(rows)
        chosen.append(rows.local_shards[0])
        return chosen[0]

    def project(rows: Tensor) -> Tensor:
        seen.append(rows)
        return rows

    head = LogitsHead(
        norm=no_norm, project=project, join=Join.ROWS, place_rows=place
    )
    with _trace(*types) as (_, (h0, h1, o0, o1)):
        out = unified_tail(
            Tensor.from_shard_values([h0, h1], sharded),
            _t(np.zeros(2, np.int32)),
            TapRecorder(()),
            head,
            rows=TailRows(LogitRows.LAST, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], sharded),
        )

    assert len(placed) == 1 and placed[0].is_distributed
    assert len(seen) == 1 and seen[0] is chosen[0]
    assert not out.logits.is_distributed


def test_place_rows_needs_a_rows_join() -> None:
    with pytest.raises(ValueError, match="place_rows"):
        LogitsHead(None, _project, join=Join.LOGITS, place_rows=_project)


def test_replica_last_rows_come_from_each_replicas_own_offsets() -> None:
    mesh, sharded, types = _dp_hidden()
    with _trace(*types) as (graph, (_h0, _h1, o0, o1)):
        offsets = Tensor.from_shard_values([o0, o1], sharded)
        frames = replica_last_rows(offsets, mesh, 2)
        ops = _ops(graph)
    assert frames.mapping.placements == (Unknown(),)
    assert len(frames.local_shards) == 2
    assert not any("rebind" in op for op in ops)


def test_replica_last_rows_refuse_offsets_that_are_not_per_replica() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    types = [TensorType(DType.uint32, [f"o{i}"], _CPU) for i in range(2)]
    with _trace(*types) as (_, (o0, o1)):
        same = Tensor.from_shard_values(
            [o0, o1], DeviceMapping(mesh, (Replicated(),))
        )
        with pytest.raises(ValueError, match="own frame"):
            replica_last_rows(same, mesh, 2)
        with pytest.raises(ValueError, match="distributed"):
            replica_last_rows(o0, mesh, 2)


def test_gather_per_shard_validates_indices_when_given_a_degree() -> None:
    mesh, sharded, types = _dp_hidden()
    with _trace(*types) as (_, (h0, h1, o0, o1)):
        h = Tensor.from_shard_values([h0, h1], sharded)
        replicated = Tensor.from_shard_values(
            [o0, o1], DeviceMapping(mesh, (Replicated(),))
        )
        with pytest.raises(ValueError, match="own frame"):
            gather_per_shard(h, replicated, degree=2)
        with pytest.raises(ValueError, match="distributed indices"):
            gather_per_shard(h, o0, degree=2)


def test_host_logit_rows_stage_nothing_for_all() -> None:
    offsets = np.array([0, 3, 5], dtype=np.uint32)
    assert host_logit_rows(LogitRows.ALL, offsets, CPU()) is None


def _dp_last_taps(
    distinct: bool, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Tensor], int]:
    """Runs a data-parallel LAST step with a joined and a per-device tap,
    and counts the allgathers it issues."""
    allgather = F.allgather
    calls: list[Tensor] = []

    def record(
        value: Tensor,
        tensor_axis: int = 0,
        mesh_axis: int | str | Sequence[int | str] = 0,
    ) -> Tensor:
        calls.append(value)
        return allgather(value, tensor_axis, mesh_axis)

    monkeypatch.setattr(F, "allgather", record)
    _mesh, sharded, types = _dp_hidden()
    taps = (
        TapSpec((-1,), rows=LogitRows.LAST),
        TapSpec(
            (0,) if distinct else (-1,), rows=LogitRows.LAST, per_device=True
        ),
    )
    head = LogitsHead(None, _project, join=Join.LOGITS)
    with _trace(*types, _hidden(rows="c0"), _hidden(rows="c1")) as (
        _,
        (h0, h1, o0, o1, c0, c1),
    ):
        recorder = TapRecorder(taps)
        recorder(0, Tensor.from_shard_values([c0, c1], sharded))
        hidden = unified_tail(
            Tensor.from_shard_values([h0, h1], sharded),
            _t(np.zeros(2, np.int32)),
            recorder,
            head,
            rows=TailRows(LogitRows.LAST, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], sharded),
        ).hidden_states
    return list(hidden), len(calls)


@pytest.mark.parametrize(("distinct", "gathers"), [(False, 1), (True, 2)])
def test_data_parallel_last_taps_keep_the_whole_batch_on_every_device(
    distinct: bool, gathers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A per-device LAST tap holds every replica's rows on each device, as
    main's whole-batch copy did, and one allgather serves a capture however
    the taps read it."""
    (joined, everywhere), count = _dp_last_taps(distinct, monkeypatch)
    assert not joined.is_distributed
    assert everywhere.is_distributed
    assert everywhere.mapping.is_fully_replicated
    assert count == gathers


@pytest.mark.parametrize(
    ("rows", "per_device", "final_norm"),
    [
        pytest.param(LogitRows.LAST, True, False, id="last_per_device"),
        pytest.param(LogitRows.ALL, False, False, id="joined_all"),
        pytest.param(LogitRows.LAST, True, True, id="normalized_last"),
        pytest.param(LogitRows.ALL, False, True, id="normalized_all"),
    ],
)
def test_data_parallel_multilayer_taps_each_read_their_own_rows(
    rows: LogitRows,
    per_device: bool,
    final_norm: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Taps read their own rows however the temporaries' ids fall: the
    tail's caches keep every earlier source alive."""
    sources: list[weakref.ref[Tensor]] = []
    widths: list[int] = []
    gather = output_tail_module.gather_per_shard
    gather_all = output_tail_module.gather_replica_rows

    def record(tensor: Tensor) -> None:
        assert all(source() is not None for source in sources)
        sources.append(weakref.ref(tensor))
        widths.append(int(tensor.shape[-1]))

    def spy_gather(tensor: Tensor, indices: Tensor, *, degree: int) -> Tensor:
        record(tensor)
        return gather(tensor, indices, degree=degree)

    def spy_gather_all(rows: Tensor) -> Tensor:
        record(rows)
        return gather_all(rows)

    monkeypatch.setattr(output_tail_module, "gather_per_shard", spy_gather)
    monkeypatch.setattr(
        output_tail_module, "gather_replica_rows", spy_gather_all
    )
    _mesh, sharded, types = _dp_hidden()
    # A final norm reads one layer's rows, so those taps take a layer each.
    layer_sets = ((1,), (3,), (5,)) if final_norm else ((0, 1), (2, 3), (4, 5))
    expected = [sum(2 + layer for layer in tap) for tap in layer_sets]
    taps = tuple(
        TapSpec(p, final_norm=final_norm, rows=rows, per_device=per_device)
        for p in layer_sets
    )
    head = LogitsHead(_project, _project)
    layer_types = [
        _hidden(2 + layer, rows=f"c{r}") for layer in range(6) for r in (0, 1)
    ]
    with _trace(*types, *layer_types) as (_, values):
        h0, h1, o0, o1, *layers = values
        recorder = TapRecorder(taps)
        for layer in range(6):
            recorder(
                layer,
                Tensor.from_shard_values(
                    layers[2 * layer : 2 * layer + 2], sharded
                ),
            )
        hidden = unified_tail(
            Tensor.from_shard_values([h0, h1], sharded),
            _t(np.zeros(2, np.int32)),
            recorder,
            head,
            rows=TailRows(LogitRows.LAST, 2),
            input_row_offsets=Tensor.from_shard_values([o0, o1], sharded),
        ).hidden_states

    # Each tap's gather reads that tap's own width, in tap order.
    assert [w for w in dict.fromkeys(widths) if w in expected] == expected
    assert [
        int((out.local_shards[0] if out.is_distributed else out).shape[-1])
        for out in hidden
    ] == expected


def test_unplaced_offsets_refuse_distributed_lengths_and_live_ends() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    replicated = DeviceMapping(mesh, (Replicated(),))
    types = [TensorType(DType.uint32, ["o"], _CPU)]
    types += [TensorType(DType.int64, [f"e{i}"], _CPU) for i in range(2)]
    with _trace(*types) as (_, (offsets, e0, e1)):
        placed = Tensor.from_shard_values([e0, e1], replicated)
        with pytest.raises(ValueError, match="distributed but the offsets"):
            graph_verify_rows(offsets, 3, lengths=placed)
        with pytest.raises(ValueError, match="distributed but the offsets"):
            graph_verify_rows(offsets, 3, live_ends=placed)


def test_gather_per_shard_refuses_single_device_inputs_on_two_devices(
    _virtual_gpu: None,
) -> None:
    types = [_hidden(), TensorType(DType.int32, ["i"], DeviceRef.GPU(0))]
    with _trace(*types) as (_, (rows, indices)):
        with pytest.raises(ValueError, match="different devices"):
            gather_per_shard(rows, indices, degree=1)


def test_a_single_replica_tail_refuses_captures_on_other_devices(
    _virtual_gpu: None,
) -> None:
    gpu = TensorType(DType.float32, ["c", 4], DeviceRef.GPU(0))
    with _trace(_hidden(), gpu) as (_, (h, capture)):
        with pytest.raises(ValueError, match="other devices"):
            _single_replica_tail(h, capture)


def test_a_single_replica_tail_refuses_a_single_device_capture_on_a_mesh() -> (
    None
):
    """Distributed hidden states refuse a capture sitting on one device."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [_hidden(rows=f"t{i}") for i in range(2)] + [_hidden(rows="c")]
    with _trace(*types) as (_, (h0, h1, capture)):
        h = Tensor.from_shard_values(
            [h0, h1], DeviceMapping(mesh, (Replicated(),))
        )
        with pytest.raises(ValueError, match="other devices"):
            _single_replica_tail(h, capture)


def _single_replica_tail(h: Tensor, capture: Tensor) -> None:
    recorder = TapRecorder((TapSpec((0,), rows=LogitRows.ALL),))
    recorder(0, capture)
    unified_tail(
        h, _t(np.zeros(2, np.int32)), recorder, LogitsHead(None, _project)
    )


@pytest.mark.parametrize(
    "placement", [Partial(), Sharded(-1), Sharded(0)], ids=str
)
@pytest.mark.parametrize("single_device_h", [True, False])
def test_a_single_replica_tail_refuses_split_captures_on_matching_devices(
    placement: Placement, single_device_h: bool
) -> None:
    """Partial sums, feature shards and a row split are not whole rows, even
    on the hidden states' own device."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [_hidden(rows=f"t{i}") for i in range(2)]
    types += [_hidden(rows=f"c{i}") for i in range(2)]
    with _trace(*types) as (_, (h0, h1, c0, c1)):
        h = (
            h0
            if single_device_h
            else Tensor.from_shard_values(
                [h0, h1], DeviceMapping(mesh, (Replicated(),))
            )
        )
        capture = Tensor.from_shard_values(
            [c0, c1], DeviceMapping(mesh, (placement,))
        )
        with pytest.raises(ValueError, match=r"whole rows|replica axis only"):
            _single_replica_tail(h, capture)


def test_a_single_replica_tail_refuses_split_hidden_states() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [_hidden(rows=f"t{i}") for i in range(2)]
    types += [_hidden(rows=f"c{i}") for i in range(2)]
    with _trace(*types) as (_, (h0, h1, c0, c1)):
        sharded = DeviceMapping(mesh, (Sharded(0),))
        whole = DeviceMapping(mesh, (Replicated(),))
        h = Tensor.from_shard_values([h0, h1], sharded)
        capture = Tensor.from_shard_values([c0, c1], whole)
        with pytest.raises(ValueError, match="whole rows"):
            _single_replica_tail(h, capture)


def test_a_single_replica_tail_takes_a_replicated_capture_for_one_device() -> (
    None
):
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [_hidden(rows="t"), _hidden(rows="c0"), _hidden(rows="c1")]
    with _trace(*types) as (_, (h, c0, c1)):
        capture = Tensor.from_shard_values(
            [c0, c1], DeviceMapping(mesh, (Replicated(),))
        )
        _single_replica_tail(h, capture)


def test_local_frame_verify_rows_refuse_inputs_in_the_wrong_place() -> None:
    """A renamed mesh, a distinct global offsets tensor that is not
    replicated, and live ends off the mesh each fail before any frame."""
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    renamed = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    sharded = DeviceMapping(mesh, (Sharded(0),))
    types = [TensorType(DType.uint32, [f"o{i}"], _CPU) for i in range(2)]
    types += [TensorType(DType.int64, [f"e{i}"], _CPU) for i in range(2)]
    types += [TensorType(DType.uint32, [f"g{i}"], _CPU) for i in range(2)]
    types += [TensorType(DType.int64, [3], _CPU)]
    with _trace(*types) as (_, (o0, o1, e0, e1, g0, g1, cuts)):
        local = Tensor.from_shard_values([o0, o1], sharded)
        ends = Tensor.from_shard_values([e0, e1], sharded)

        def build(offsets: Tensor, on: DeviceMesh, live_ends: Tensor) -> Tensor:
            return graph_verify_rows(
                offsets,
                3,
                live_ends=live_ends,
                splits=cuts,
                degree=2,
                mesh=on,
                local_offsets=local,
                local_frame=True,
            )

        with pytest.raises(ValueError, match="devices, order or axes"):
            build(local, renamed, ends)
        distinct = Tensor.from_shard_values([g0, g1], sharded)
        with pytest.raises(ValueError, match="whole batch"):
            build(distinct, mesh, ends)
        with pytest.raises(ValueError, match="must be distributed"):
            build(local, mesh, e0)


def test_a_data_parallel_tail_checks_its_hidden_states_and_offsets() -> None:
    """Hidden states split along a feature axis, replicated across the
    replica axis, or offsets that are not each replica's own, fail before a
    gather even without a LAST tap."""
    mesh, sharded, types = _dp_hidden()
    head = LogitsHead(None, _project)
    rows = TailRows(LogitRows.ALL, 2)
    with _trace(*types) as (_, (h0, h1, o0, o1)):
        replicated = DeviceMapping(mesh, (Replicated(),))
        offsets = Tensor.from_shard_values([o0, o1], sharded)
        with pytest.raises(ValueError, match="replica axis only"):
            unified_tail(
                Tensor.from_shard_values([h0, h1], replicated),
                AllRows(),
                TapRecorder(()),
                head,
                rows=rows,
                input_row_offsets=offsets,
            )
        with pytest.raises(ValueError, match="own frame"):
            unified_tail(
                Tensor.from_shard_values([h0, h1], sharded),
                AllRows(),
                TapRecorder(()),
                head,
                rows=rows,
                input_row_offsets=Tensor.from_shard_values(
                    [o0, o1], replicated
                ),
            )


def test_the_replicas_logits_must_sit_on_the_rows_mesh_before_the_join() -> (
    None
):
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    other = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    types = [TensorType(DType.float32, [f"r{i}", 4], _CPU) for i in range(4)]
    with _trace(*types) as (_, (a, b, c, d)):
        source = Tensor.from_shard_values(
            [a, b], DeviceMapping(mesh, (Sharded(0),))
        )
        logits = Tensor.from_shard_values(
            [c, d], DeviceMapping(other, (Sharded(0),))
        )
        with pytest.raises(ValueError, match="another mesh or device order"):
            join_replica_logits(logits, 2, source=source)
        with pytest.raises(ValueError, match="distributed"):
            join_replica_logits(a, 2)


def test_no_norm_and_masked_logits_add_only_what_they_name() -> None:
    types = TensorType(DType.bfloat16, ["rows", 8], _CPU)
    with _trace(types) as (graph, (x,)):
        assert no_norm(x) is x
        before = _ops(graph)
        plain = masked_logits(x, 8, None)
        assert plain.dtype == DType.bfloat16
        assert _ops(graph) == before
        assert masked_logits(x, 8, None, DType.float32).dtype == DType.float32
        masked = masked_logits(x, 8, 6)
        assert _dims(masked) == ["rows", "8"]
        assert len(_ops(graph)) > len(before)
