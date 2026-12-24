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
"""Llama 3's data-parallel tail, traced through the real split and join.

Nothing compiles or runs. The decoder's own batch split, frame building and
logits join run on a two-device CPU mesh; each replica is a stand-in text
model that runs the real `Llama3TextModel._head` through the shared tail. The
split gives each replica its own symbolic row count, so the two replicas'
dims differ and a replica with no request is a zero-row frame. Main served
only LAST under data parallelism, with scaling inside each replica; ALL and
the joined taps are new, and the scaling still applies once per replica,
never after the join.
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from unittest.mock import NonCallableMock, patch

import pytest
from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.llama3_modulev3 import llama3
from max.pipelines.architectures.llama3_modulev3.llama3 import (
    Llama3Decoder,
    Llama3TextModel,
)
from max.pipelines.lib.output_tail import (
    AllRows,
    LastRows,
    LogitRowsArg,
    TailOutputs,
    TapRecorder,
    no_norm,
    unified_tail,
)
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.tensor import Tensor
from max.tensor import realization_context as rc

_CPU = DeviceRef.CPU()
_WIDTH = 4


class _Replica:
    """One replica's text model: the real head over stand-in hidden rows."""

    def __init__(self, scaling: float, taps: tuple[TapSpec, ...]) -> None:
        self.scaling = scaling
        self.taps = taps
        self.tokens: Tensor | None = None
        self.offsets: Tensor | None = None
        self.frames: LogitRowsArg | None = None

    def __call__(
        self, tokens: Tensor, kv: object, frames: LogitRowsArg, offsets: Tensor
    ) -> TailOutputs:
        self.tokens, self.offsets, self.frames = tokens, offsets, frames
        stand_in = SimpleNamespace(
            norm=no_norm,
            _compute_logits=lambda rows: F.cast(rows, DType.float32),
            logits_scaling=self.scaling,
        )
        head = MethodType(Llama3TextModel._head, stand_in)()
        h = F.broadcast_to(
            F.cast(F.reshape(tokens, [-1, 1]), DType.float32),
            [tokens.shape[0], _WIDTH],
        )
        recorder = TapRecorder(self.taps)
        for layer in recorder.layers:
            recorder(layer, h)
        return unified_tail(
            h, frames, recorder, head, input_row_offsets=offsets
        )


def _decode(
    kind: LogitRows, scaling: float, taps: tuple[TapSpec, ...] = ()
) -> tuple[list[_Replica], list[str]]:
    types = [
        TensorType(DType.int64, ["tokens"], _CPU),
        TensorType(DType.uint32, ["offsets"], _CPU),
        TensorType(DType.uint32, ["offsets"], _CPU),
        TensorType(DType.int64, [3], _CPU),
    ]
    graph = Graph("llama3_dp_tail", input_types=types)
    replicas = [_Replica(scaling, taps), _Replica(scaling, taps)]
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        tokens, offsets, host, splits = (
            Tensor.from_graph_value(v.tensor) for v in graph.inputs
        )
        target = NonCallableMock(spec=Llama3Decoder)
        target.language_model = SimpleNamespace(taps=taps)
        target.kv_params = object()
        target.logit_row_kind = kind
        target.devices = [_CPU, _CPU]
        inputs = NonCallableMock(
            spec=RowDecoderInputs,
            tokens=tokens,
            input_row_offsets=offsets,
            host_input_row_offsets=host,
            data_parallel_splits=splits,
            kv=(),
            logit_rows=None,
        )
        with (
            patch.object(llama3, "per_device_caches", lambda *_: [None, None]),
            patch.object(llama3, "_replica", lambda _, i: replicas[i]),
        ):
            out = Llama3Decoder.forward(target, inputs)
        assert out.logits.dtype == DType.float32
        assert not out.logits.is_distributed
        assert len(out.hidden_states) == len(taps)
        names = [
            op.name for op in graph._mlir_op.regions[0].blocks[0].operations
        ]
    return replicas, names


def _dims(x: Tensor | LogitRowsArg | None) -> list[str]:
    assert isinstance(x, Tensor)
    return [str(d) for d in x.shape]


def _scaling_ops(names: list[str]) -> int:
    return sum("div" in n or "mul" in n for n in names)


@pytest.mark.parametrize("kind", [LogitRows.LAST, LogitRows.ALL])
def test_each_replica_cuts_its_own_frame(kind: LogitRows) -> None:
    """Each replica's frame is its last rows, or ALL for every row."""
    replicas, _ = _decode(kind, 1.0)
    a, b = replicas
    assert _dims(a.tokens) != _dims(b.tokens)
    for replica in replicas:
        if kind is LogitRows.ALL:
            assert isinstance(replica.frames, AllRows)
        else:
            assert replica.offsets is not None
            assert _dims(replica.frames) == [str(replica.offsets.shape[0] - 1)]


@pytest.mark.parametrize("kind", [LogitRows.LAST, LogitRows.ALL])
def test_scaling_applies_once_per_replica_and_not_to_the_join_or_taps(
    kind: LogitRows,
) -> None:
    """Matches main's per-replica scaling: two replicas add two scalings."""
    taps = (TapSpec((1,), rows=LogitRows.ALL),)
    _, plain = _decode(kind, 1.0, taps)
    _, scaled = _decode(kind, 2.0, taps)
    assert _scaling_ops(scaled) - _scaling_ops(plain) == 2


def test_single_device_scaling_applies_once() -> None:
    """A single-device tail, as a speculative verify runs it, scales once."""

    def trace(scaling: float) -> list[str]:
        graph = Graph(
            "llama3_single",
            input_types=[
                TensorType(DType.int64, ["tokens"], _CPU),
                TensorType(DType.uint32, ["offsets"], _CPU),
            ],
        )
        with (
            rc.GraphRealizationContext(graph) as context,
            rc.realization_context(context),
        ):
            tokens, offsets = (
                Tensor.from_graph_value(v.tensor) for v in graph.inputs
            )
            _Replica(scaling, ())(tokens, None, LastRows(offsets), offsets)
            return [
                op.name for op in graph._mlir_op.regions[0].blocks[0].operations
            ]

    assert _scaling_ops(trace(2.0)) - _scaling_ops(trace(1.0)) == 1
