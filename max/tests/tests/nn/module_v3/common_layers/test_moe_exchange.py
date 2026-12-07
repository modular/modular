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
"""``moe_forward`` on simulated meshes of four CPUs.

Every case traces the movement without compiling or running it. The
data-parallel replicas hold different row counts, so each output shard must
take its own replica's row count.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU
from max.nn import Module
from max.nn.common_layers.moe_exchange import moe_forward
from max.nn.common_layers.quant_moe import (
    ExpertParallelMoE,
    QuantizedMoE,
    TensorParallelMoE,
)
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Placement,
    Replicated,
    Sharded,
)

DEVICES = 4
HIDDEN = 3
REPLICA_ROWS = [8, 4, 2, 6]
TOTAL_ROWS = sum(REPLICA_ROWS)


def _mesh(axis: str) -> DeviceMesh:
    return DeviceMesh(tuple(CPU() for _ in range(DEVICES)), (DEVICES,), (axis,))


def _on_mesh(
    mesh: DeviceMesh, rows: list[int], placements: tuple[Placement, ...]
) -> Tensor:
    """Places ``rows[i]`` zero rows on device ``i`` under ``placements``."""
    shards = []
    for count, device in zip(rows, mesh.devices, strict=True):
        t = Tensor(np.zeros((count, HIDDEN), np.float32))
        if t.device != device:
            t = Tensor(storage=t.driver_tensor.to(device))
        shards.append(t.driver_tensor)
    return Tensor._from_shards(tuple(shards), DeviceMapping(mesh, placements))


def _replica_rows() -> Tensor:
    return _on_mesh(_mesh("dp"), REPLICA_ROWS, (Sharded(0),))


def _replicated_rows() -> Tensor:
    return _on_mesh(_mesh("tp"), [TOTAL_ROWS] * DEVICES, (Replicated(),))


class _Block(Module[..., Tensor]):
    """A feed-forward stand-in that records how its input lay on the mesh."""

    def __init__(self) -> None:
        self.seen: Tensor | None = None
        self.extra: tuple[Any, ...] = ()

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        self.seen = x
        self.extra = (*args, *kwargs.items())
        return x * 2.0

    def shard_rows(self) -> list[int]:
        assert self.seen is not None
        return [int(shard.shape[0]) for shard in self.seen.local_shards]


class _SummingBlock(_Block):
    """A stand-in whose devices each return a partial sum of every row."""

    completed = 0

    @property
    def needs_every_row(self) -> bool:
        return True

    def complete_rows(self, y: Tensor) -> Tensor:
        self.completed += 1
        return F.allreduce_sum(y)


class _UndeclaredSummingBlock(_Block):
    """A stand-in that returns partial sums without declaring it."""

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        y = super().forward(x, *args, **kwargs)
        return y.rebind_mapping(DeviceMapping(y.mesh, (Partial(),)))


def _assert_placed_as(out: Tensor, h: Tensor) -> None:
    assert not out.real
    assert out.placements == h.placements
    for out_shard, h_shard in zip(
        out.local_shards, h.local_shards, strict=True
    ):
        assert out_shard.shape == h_shard.shape
        assert out_shard.dtype == h_shard.dtype


def test_replica_rows_reach_a_per_row_block_as_they_are() -> None:
    h, block = _replica_rows(), _Block()
    with F.lazy():
        out = moe_forward(block, h, ep="buffers")
    assert block.seen is h
    assert block.extra == (("ep", "buffers"),)
    _assert_placed_as(out, h)


def test_replica_rows_are_gathered_for_a_summing_block_and_cut_back() -> None:
    h, block = _replica_rows(), _SummingBlock()
    with F.lazy():
        out = moe_forward(block, h)
    assert block.seen is not None
    assert block.seen.placements == (Replicated(),)
    assert block.shard_rows() == [TOTAL_ROWS] * DEVICES
    assert block.completed == 1
    _assert_placed_as(out, h)


def test_replicated_rows_are_shared_out_for_a_per_row_block() -> None:
    h, block = _replicated_rows(), _Block()
    with F.lazy():
        out = moe_forward(block, h)
    assert block.seen is not None
    assert block.seen.placements == (Sharded(0),)
    assert block.shard_rows() == [TOTAL_ROWS // DEVICES] * DEVICES
    _assert_placed_as(out, h)


def test_replicated_rows_reach_a_summing_block_as_they_are() -> None:
    h, block = _replicated_rows(), _SummingBlock()
    with F.lazy():
        out = moe_forward(block, h)
    assert block.seen is h
    assert block.completed == 1
    _assert_placed_as(out, h)


def test_replicated_rows_that_do_not_divide_evenly_come_back_whole() -> None:
    rows = TOTAL_ROWS + 2
    h = _on_mesh(_mesh("tp"), [rows] * DEVICES, (Replicated(),))
    block = _Block()
    with F.lazy():
        out = moe_forward(block, h)
    assert sum(block.shard_rows()) == rows
    _assert_placed_as(out, h)


def test_call_runs_in_place_of_the_block_it_declares_for() -> None:
    h, block, runner = _replica_rows(), _SummingBlock(), _Block()
    with F.lazy():
        out = moe_forward(block, h, "arg", call=runner)
    assert block.seen is None
    assert runner.seen is not None
    assert runner.seen.placements == (Replicated(),)
    assert runner.extra == ("arg",)
    assert block.completed == 1
    _assert_placed_as(out, h)


@pytest.mark.parametrize("rows", [_replica_rows, _replicated_rows])
def test_a_block_that_returns_undeclared_partials_is_refused(
    rows: Callable[[], Tensor],
) -> None:
    h = rows()
    with F.lazy(), pytest.raises(TypeError, match="SumsOverDevices"):
        moe_forward(_UndeclaredSummingBlock(), h)


def test_a_summing_block_is_refused_on_a_two_axis_mesh() -> None:
    mesh = DeviceMesh(
        tuple(CPU() for _ in range(DEVICES)), (2, 2), ("dp", "tp")
    )
    h = _on_mesh(mesh, [8] * DEVICES, (Replicated(), Replicated()))
    with F.lazy(), pytest.raises(NotImplementedError, match="one-axis mesh"):
        moe_forward(_SummingBlock(), h)


@pytest.mark.parametrize("block_type", [_Block, _SummingBlock])
def test_rows_do_not_move_on_a_two_axis_mesh(block_type: type[_Block]) -> None:
    mesh = DeviceMesh(
        tuple(CPU() for _ in range(DEVICES)), (2, 2), ("dp", "tp")
    )
    rows = [8, 8, 4, 4]
    summing = block_type is _SummingBlock
    # The layouts that need a movement: replica rows into a summing block,
    # and replicated rows into a per-row block.
    placements: tuple[Placement, ...] = (
        (Sharded(0), Replicated()) if summing else (Replicated(), Replicated())
    )
    h = _on_mesh(mesh, rows if summing else [8] * DEVICES, placements)
    with F.lazy(), pytest.raises(NotImplementedError, match="one-axis mesh"):
        moe_forward(block_type(), h)


def test_the_shared_moe_layers_declare_the_rows_they_need() -> None:
    def needs(layer_type: type[QuantizedMoE], use_allreduce: bool) -> bool:
        layer = SimpleNamespace(
            ep_config=SimpleNamespace(use_allreduce=use_allreduce)
        )
        return bool(vars(layer_type)["needs_every_row"].fget(layer))

    assert not needs(QuantizedMoE, False)
    assert needs(TensorParallelMoE, False)
    assert not needs(ExpertParallelMoE, False)
    assert needs(ExpertParallelMoE, True)
