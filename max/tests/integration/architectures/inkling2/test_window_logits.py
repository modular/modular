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
"""Surface checks for the Inkling 2 window logits that compile no graph.

The graph is traced, never compiled or run, so the checks cover shapes,
dtypes and which ops the path stages. The row values belong to the
verify_rows tests.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.architectures.inkling2.inkling2 import (
    Inkling2,
    LayerOutputs,
)
from max.pipelines.lib.output_tail import (
    AllRows,
    LastRows,
    LogitRowsArg,
    VerifyRows,
)
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated

HIDDEN = 4
_CPU = DeviceRef.CPU()
_OFFSETS = TensorType(DType.uint32, ["offsets"], _CPU)
_COUNT = TensorType(DType.int64, [1], _CPU)


def _hidden() -> TensorType:
    return TensorType(DType.float32, ["tokens", HIDDEN], _CPU)


@contextmanager
def _trace(*types: TensorType) -> Iterator[tuple[Graph, list[Tensor]]]:
    graph = Graph("window_logits", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield graph, [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _ops(graph: Graph) -> list[str]:
    return [op.name for op in graph._mlir_op.regions[0].blocks[0].operations]


def _gather_indices(graph: Graph) -> tuple[list[str], list[str]]:
    """The index operands of the block gathers and of the head gathers.

    The stack below builds its blocks with a multiply, so a gather whose
    source comes from one tells the block's gathers from the head's. Each
    list is in device order.
    """
    blocks: list[str] = []
    head: list[str] = []
    for op in graph._mlir_op.regions[0].blocks[0].operations:
        if op.name != "mo.gather":
            continue
        is_block = "mo.mul" in str(op.operands[0])
        (blocks if is_block else head).append(str(op.operands[1]))
    return blocks, head


class _Host(Inkling2):
    """An Inkling2 whose two projections are elementwise, without weights."""

    def __init__(self) -> None:
        # No weights or config: only the window logits' wiring is traced.
        pass

    def _lm_head(self, blocks: list[Tensor], h: Tensor) -> Tensor:
        return h * 2

    def _head_logits(self, hidden: Tensor) -> Tensor:
        return hidden * 2

    def _convert_logits(self, logits: Tensor) -> Tensor:
        # The real conversion casts, softcaps and masks, and needs a config.
        # These checks read the dtype only.
        return logits.cast(DType.float32)


@pytest.mark.parametrize("with_final_hidden", [False, True])
def test_window_logits_are_flat_float32_rows(with_final_hidden: bool) -> None:
    with _trace(_hidden(), _hidden(), _OFFSETS, _COUNT, _hidden()) as (
        _,
        (h, block, offsets, count, final_hidden),
    ):
        logits = _Host().window_logits(
            [block],
            h,
            offsets,
            count,
            final_hidden=final_hidden if with_final_hidden else None,
        )

    assert logits.dtype == DType.float32
    assert [str(d) for d in logits.shape] == ["verify_rows_flat", str(HIDDEN)]


def test_the_window_reads_each_requests_trailing_rows_without_a_clamp() -> None:
    """Every request holds at least ``count`` rows, since the merge appends
    its drafts, so the window is the trailing range with no clamp."""
    with _trace(_hidden(), _hidden(), _OFFSETS, _COUNT) as (
        graph,
        (h, block, offsets, count),
    ):
        before = len(_ops(graph))
        _Host().window_logits([block], h, offsets, count)
        ops = _ops(graph)[before:]

    assert not any("select" in op or "greaterequal" in op for op in ops)
    assert ops.count("mo.gather") >= 2


class _TwoDeviceStack(_Host):
    """A stack that leaves one completed block on a two-device mesh."""

    def run_layers(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        vision: object,
        kv: object,
        taps: Sequence[int] = (),
    ) -> LayerOutputs:
        mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
        replicated = DeviceMapping(mesh, (Replicated(),))

        def spread(t: Tensor) -> Tensor:
            return Tensor.from_shard_values([t, t], replicated)

        return LayerOutputs(
            blocks=[spread(tokens * 2)],
            h=spread(tokens),
            input_row_offsets=spread(input_row_offsets),
            taps=[],
        )


@pytest.mark.parametrize("kind", ["last", "verify", "given"])
def test_the_registered_forward_reads_the_blocks_on_the_stack_mesh(
    kind: str,
) -> None:
    """The completed blocks and the head read one set of row indices that
    lives on the layers' mesh, whether the rows are derived or uploaded."""
    rows = TensorType(DType.int32, ["logit_rows"], _CPU)
    with _trace(_hidden(), _OFFSETS, rows, _COUNT) as (
        graph,
        (tokens, offsets, given, count),
    ):
        arg: LogitRowsArg
        if kind == "last":
            arg = LastRows(offsets)
        elif kind == "verify":
            arg = VerifyRows(offsets, count)
        else:
            arg = given
        out = _TwoDeviceStack().forward(tokens, offsets, arg, None, None)

    assert out.logits.dtype == DType.float32
    assert not out.logits.is_distributed
    # Rows derived or uploaded once serve the block and the head on every
    # device: device by device they read the same index, so swapped devices
    # or separately derived rows differ.
    block_indices, head_indices = _gather_indices(graph)
    assert len(block_indices) == len(head_indices) == 2
    assert block_indices == head_indices, (block_indices, head_indices)


def test_the_registered_forward_projects_every_row_for_all_rows() -> None:
    """AllRows skips row resolution and projects every hidden row."""
    with _trace(_hidden(), _OFFSETS) as (graph, (tokens, offsets)):
        out = _TwoDeviceStack().forward(tokens, offsets, AllRows(), None, None)
        ops = _ops(graph)
    assert out.logits.dtype == DType.float32
    assert [str(d) for d in out.logits.shape] == ["tokens", str(HIDDEN)]
    assert not any("gather" in op for op in ops)
