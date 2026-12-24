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
"""A data-parallel Llama 3 step cuts each replica's rows, then joins in order.

The decoder is traced with two replicas on CPU; nothing compiles or runs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import NonCallableMock, patch

import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.llama3_modulev3 import llama3
from max.pipelines.architectures.llama3_modulev3.llama3 import Llama3Decoder
from max.pipelines.lib.output_tail import AllRows, LogitRowsArg, TailOutputs
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMesh

_CPU = DeviceRef.CPU()


@contextmanager
def _trace(*types: TensorType) -> Iterator[list[Tensor]]:
    graph = Graph("llama3_dp_rows", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _dims(x: Tensor) -> list[str]:
    return [str(dim) for dim in x.shape]


class _Replica:
    """Stands in for one replica's text model and records its rows."""

    def __init__(self, logits: Tensor, tap: Tensor) -> None:
        self.logits = logits
        self.tap = tap
        self.rows: LogitRowsArg | None = None

    def __call__(
        self,
        tokens: Tensor,
        kv: object,
        rows: LogitRowsArg,
        offsets: Tensor,
    ) -> TailOutputs:
        self.rows = rows
        return TailOutputs(logits=self.logits, hidden_states=(self.tap,))


def _decode(
    kind: LogitRows, taps: tuple[TapSpec, ...] = ()
) -> tuple[list[_Replica], list[list[Tensor]]]:
    """Runs the decoder's data-parallel path; returns the replicas and joins."""
    types = [
        TensorType(DType.int64, ["t0"], _CPU),
        TensorType(DType.int64, ["t1"], _CPU),
        TensorType(DType.uint32, ["o0"], _CPU),
        TensorType(DType.uint32, ["o1"], _CPU),
        TensorType(DType.float32, ["l0", 4], _CPU),
        TensorType(DType.float32, ["l1", 4], _CPU),
        TensorType(DType.float32, ["h0", 4], _CPU),
        TensorType(DType.float32, ["h1", 4], _CPU),
        TensorType(DType.uint32, ["logit_rows_frame_0"], _CPU),
        TensorType(DType.uint32, ["logit_rows_frame_1"], _CPU),
        TensorType(DType.uint32, ["whole_offsets"], _CPU),
    ]
    joins: list[list[Tensor]] = []

    def last_rows(got: Tensor, mesh: object, degree: int) -> SimpleNamespace:
        # The real rows are built per replica from the whole offsets.
        assert got is offsets and degree == 2
        return SimpleNamespace(local_shards=[f0, f1])

    def join(devices: object, tensors: list[Tensor]) -> Tensor:
        joins.append(list(tensors))
        return tensors[0]

    with _trace(*types) as (t0, t1, o0, o1, l0, l1, h0, h1, f0, f1, offsets):
        replicas = [_Replica(l0, h0), _Replica(l1, h1)]
        target = NonCallableMock(spec=Llama3Decoder)
        target.language_model = SimpleNamespace(taps=taps)
        target.kv_params = object()
        target.logit_row_kind = kind
        target.devices = [_CPU, _CPU]
        inputs = NonCallableMock(
            spec=RowDecoderInputs,
            kv=(),
            data_parallel_splits=object(),
            logit_rows=None,
        )
        with (
            patch.object(llama3, "per_device_caches", lambda *_: [None, None]),
            patch.object(
                llama3,
                "_split_batch",
                lambda *_: ([(t0, o0), (t1, o1)], offsets),
            ),
            patch.object(llama3, "_replica", lambda _, i: replicas[i]),
            patch.object(llama3, "_join_logits", join),
            patch.object(llama3, "_dp_mesh", _mesh),
            patch.object(llama3, "replica_last_rows", last_rows),
        ):
            outputs = Llama3Decoder.forward(target, inputs)
        assert outputs.logits is l0
    return replicas, joins


def _mesh(_: object) -> object:
    return DeviceMesh((CPU(), CPU()), (2,), ("dp",))


def test_last_rows_are_cut_to_each_replicas_requests() -> None:
    replicas, _ = _decode(LogitRows.LAST)

    assert [_dims(r.rows) for r in replicas if isinstance(r.rows, Tensor)] == [
        ["logit_rows_frame_0"],
        ["logit_rows_frame_1"],
    ]
    for replica in replicas:
        assert isinstance(replica.rows, Tensor)
        # The rows keep the offsets' dtype, with no cast to int32.
        assert replica.rows.dtype == DType.uint32
        assert replica.rows.device == CPU()


def test_all_rows_pass_the_marker_to_each_replica() -> None:
    replicas, _ = _decode(LogitRows.ALL)

    assert [isinstance(r.rows, AllRows) for r in replicas] == [True, True]


@pytest.mark.parametrize("kind", [LogitRows.LAST, LogitRows.ALL])
def test_logits_and_taps_join_in_replica_order(kind: LogitRows) -> None:
    taps = (TapSpec((1,), rows=LogitRows.ALL),)
    replicas, joins = _decode(kind, taps)

    # Each join takes replica 0 first. The decoder joins the taps before the
    # logits, which is not a contract, so each join is found by its contents.
    # Tensor equality builds a graph op, so tensors are compared by identity.
    want = [
        [replicas[0].logits, replicas[1].logits],
        [replicas[0].tap, replicas[1].tap],
    ]
    assert len(joins) == len(want)
    for expected in want:
        assert (
            sum(
                len(joined) == len(expected)
                and all(a is b for a, b in zip(joined, expected, strict=True))
                for joined in joins
            )
            == 1
        )


def test_a_per_device_tap_is_refused() -> None:
    taps = (TapSpec((1,), rows=LogitRows.ALL, per_device=True),)
    with pytest.raises(ValueError, match="per-device tap"):
        _decode(LogitRows.LAST, taps)
