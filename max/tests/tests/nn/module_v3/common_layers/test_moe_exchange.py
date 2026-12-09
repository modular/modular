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

The data-parallel replicas hold different row counts, so each output
shard must take its own replica's row count.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest
from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.functional import collective_ops
from max.nn import Module
from max.nn.common_layers._layer_distribution import select_input_mapping
from max.nn.common_layers.linear import col_parallel
from max.nn.common_layers.moe_exchange import SupportsInputMapping, moe_forward
from max.nn.common_layers.quant_linear import QuantizedMLP
from max.nn.common_layers.quant_moe import (
    ExpertParallelMoE,
    QuantizedMoE,
    TensorParallelMoE,
)
from max.nn.common_layers.quant_tensor import FP8BlockTensor, MXFP8Quantizer
from max.nn.ep_config import EPConfig
from max.tensor import Tensor, default_device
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
    mesh: DeviceMesh,
    rows: list[int],
    placements: tuple[Placement, ...],
    dtype: DType = DType.float32,
) -> Tensor:
    """Places ``rows[i]`` zero rows on device ``i`` under ``placements``."""
    shards = tuple(
        Buffer.zeros((count, HIDDEN), dtype, device)
        for count, device in zip(rows, mesh.devices, strict=True)
    )
    return Tensor._from_shards(shards, DeviceMapping(mesh, placements))


def _replica_rows() -> Tensor:
    return _on_mesh(_mesh("dp"), REPLICA_ROWS, (Sharded(0),))


def _replicated_rows() -> Tensor:
    return _on_mesh(_mesh("tp"), [TOTAL_ROWS] * DEVICES, (Replicated(),))


class _Block(Module[..., Tensor]):
    """A feed-forward stand-in that records how its input lay on the mesh."""

    def __init__(self) -> None:
        self.seen: Tensor | None = None
        self.extra: tuple[Any, ...] = ()

    def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
        return all(p in (Replicated(), Sharded(0)) for p in mapping.placements)

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        self.seen = x
        self.extra = (*args, *kwargs.items())
        return x * 2.0

    def shard_rows(self) -> list[int]:
        assert self.seen is not None
        return [int(shard.shape[0]) for shard in self.seen.local_shards]


class _PartialOutputBlock(_Block):
    """Simulates weights that give each rank a contribution to the same tokens."""

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        y = super().forward(x, *args, **kwargs)
        return y.rebind_mapping(DeviceMapping(y.mesh, (Partial(),)))


class _SummingBlock(_PartialOutputBlock):
    def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
        return mapping.is_fully_replicated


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
    with (
        F.lazy(),
        patch.object(
            collective_ops, "allreduce_sum", wraps=F.allreduce_sum
        ) as reduce,
        patch.object(F, "rebind", wraps=F.rebind) as rebind,
    ):
        out = moe_forward(block, h)
    assert block.seen is not None
    assert block.seen.placements == (Replicated(),)
    assert block.shard_rows() == [TOTAL_ROWS] * DEVICES
    reduce.assert_called_once()
    rebind.assert_not_called()
    _assert_placed_as(out, h)


def test_replicated_rows_are_shared_out_for_a_per_row_block() -> None:
    h, block = _replicated_rows(), _Block()
    with F.lazy(), patch.object(F, "rebind", wraps=F.rebind) as rebind:
        out = moe_forward(block, h)
    rebind.assert_called_once()
    assert block.seen is not None
    assert block.seen.placements == (Sharded(0),)
    assert block.shard_rows() == [TOTAL_ROWS // DEVICES] * DEVICES
    _assert_placed_as(out, h)


def test_replicated_rows_reach_a_summing_block_as_they_are() -> None:
    h, block = _replicated_rows(), _SummingBlock()
    with (
        F.lazy(),
        patch.object(
            collective_ops, "allreduce_sum", wraps=F.allreduce_sum
        ) as reduce,
        patch.object(F, "rebind", wraps=F.rebind) as rebind,
    ):
        out = moe_forward(block, h)
    assert block.seen is h
    reduce.assert_called_once()
    rebind.assert_not_called()
    _assert_placed_as(out, h)


def test_replicated_rows_that_do_not_divide_evenly_come_back_whole() -> None:
    rows = TOTAL_ROWS + 2
    h = _on_mesh(_mesh("tp"), [rows] * DEVICES, (Replicated(),))
    block = _Block()
    with F.lazy():
        out = moe_forward(block, h)
    assert sum(block.shard_rows()) == rows
    _assert_placed_as(out, h)


@pytest.mark.parametrize("runner_returns_partials", [False, True])
def test_call_runs_in_place_of_the_block_it_declares_for(
    runner_returns_partials: bool,
) -> None:
    h, block = _replica_rows(), _SummingBlock()
    runner = _PartialOutputBlock() if runner_returns_partials else _Block()
    with (
        F.lazy(),
        patch.object(
            collective_ops, "allreduce_sum", wraps=F.allreduce_sum
        ) as reduce,
    ):
        out = moe_forward(block, h, "arg", call=runner)
    assert block.seen is None
    assert runner.seen is not None
    assert runner.seen.placements == (Replicated(),)
    assert runner.extra == ("arg",)
    assert reduce.call_count == int(runner_returns_partials)
    _assert_placed_as(out, h)


@pytest.mark.parametrize("rows", [_replica_rows, _replicated_rows])
def test_partials_over_different_input_tokens_are_refused(
    rows: Callable[[], Tensor],
) -> None:
    h = rows()
    with (
        F.lazy(),
        pytest.raises(
            TypeError, match="Partial outputs require replicated inputs"
        ),
    ):
        moe_forward(_PartialOutputBlock(), h)


@pytest.mark.parametrize("dp", [Sharded(0), Replicated()])
def test_multi_axis_local_experts_keep_their_input(dp: Placement) -> None:
    mesh = DeviceMesh((CPU(),) * DEVICES, (2, 2), ("dp", "tp"))
    rows = [8, 8, 4, 4] if dp == Sharded(0) else [8] * DEVICES
    h = _on_mesh(mesh, rows, (dp, Replicated()))
    experts = object.__new__(QuantizedMoE)
    experts.mesh = mesh
    run = _Block()
    with (
        F.lazy(),
        patch.object(collective_ops, "allgather", wraps=F.allgather) as gather,
    ):
        out = moe_forward(experts, h, call=run)
    assert run.seen is h
    gather.assert_not_called()
    _assert_placed_as(out, h)


@pytest.mark.parametrize("dp", [Sharded(0), Replicated()])
def test_multi_axis_peer_exchange_shards_and_restores_tokens(
    dp: Placement,
) -> None:
    mesh = DeviceMesh(
        tuple(CPU() for _ in range(DEVICES)), (2, 2), ("dp", "tp")
    )
    rows = [8, 8, 4, 4] if dp == Sharded(0) else [8] * DEVICES
    h = _on_mesh(mesh, rows, (dp, Replicated()))
    block = _Block()
    with F.lazy():
        out = moe_forward(_expert_exchange(False, mesh), h, call=block)
    assert block.seen is not None
    assert block.seen.placements == (Sharded(0), Sharded(0))
    _assert_placed_as(out, h)


def test_restoring_a_gathered_replica_partition_still_requires_one_axis() -> (
    None
):
    mesh = DeviceMesh(
        tuple(CPU() for _ in range(DEVICES)), (2, 2), ("dp", "tp")
    )
    h = _on_mesh(mesh, [8, 8, 4, 4], (Sharded(0), Replicated()))
    with F.lazy(), pytest.raises(NotImplementedError, match="one-axis mesh"):
        moe_forward(_SummingBlock(), h)


def _expert_exchange(
    use_allreduce: bool, mesh: DeviceMesh
) -> ExpertParallelMoE:
    layer = object.__new__(ExpertParallelMoE)
    layer.mesh = mesh
    layer.ep_config = EPConfig(
        dispatch_dtype=DType.bfloat16,
        combine_dtype=DType.bfloat16,
        hidden_size=HIDDEN,
        top_k=1,
        n_experts=DEVICES,
        max_tokens_per_rank=8,
        n_gpus_per_node=DEVICES,
        n_nodes=1,
        use_allreduce=use_allreduce,
    )
    return layer


@pytest.mark.parametrize(
    ("placement", "local_ok", "tp_ok", "peer_ok"),
    [
        (Replicated(), True, True, False),
        (Sharded(0), True, False, True),
        (Sharded(1), False, False, False),
        (Partial(), False, False, False),
    ],
)
def test_experts_accept_complete_input_mappings(
    placement: Placement, local_ok: bool, tp_ok: bool, peer_ok: bool
) -> None:
    mesh = _mesh("workers")
    local = object.__new__(QuantizedMoE)
    local.mesh = mesh
    tp = object.__new__(TensorParallelMoE)
    tp.mesh = mesh
    candidate = DeviceMapping(mesh, (placement,))
    assert local.accepts_input_mapping(candidate) == local_ok
    assert tp.accepts_input_mapping(candidate) == tp_ok
    assert (
        _expert_exchange(False, mesh).accepts_input_mapping(candidate)
        == peer_ok
    )
    assert (
        _expert_exchange(True, mesh).accepts_input_mapping(candidate) == tp_ok
    )
    assert not local.accepts_input_mapping(
        DeviceMapping(_mesh("dp"), (placement,))
    )


def test_mapping_choice_supports_coupled_mesh_axes() -> None:
    mesh = DeviceMesh(tuple(CPU() for _ in range(4)), (2, 2), ("dp", "tp"))
    current_input = DeviceMapping.replicated(mesh)

    class OneShardedAxis(_Block):
        def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
            return mapping.placements.count(Sharded(0)) == 1

    # The layer accepts either single split and rejects a split over both axes.
    mapping = select_input_mapping(OneShardedAxis(), current_input)
    assert mapping.placements.count(Sharded(0)) == 1
    assert mapping.placements.count(Replicated()) == 1

    class HiddenSharded(_Block):
        def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
            return Sharded(1) in mapping.placements

    with pytest.raises(ValueError, match="HiddenSharded accepts none"):
        select_input_mapping(HiddenSharded(), current_input)


def test_only_the_tensor_parallel_axis_reduces() -> None:
    mesh = DeviceMesh(tuple(CPU() for _ in range(4)), (2, 2), ("dp", "tp"))
    h = _on_mesh(mesh, [8, 8, 4, 4], (Sharded(0), Replicated()))

    class TensorParallelBlock(_Block):
        def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
            return mapping == h.mapping

        def forward(self, x: Tensor) -> Tensor:
            return x.rebind_mapping(
                DeviceMapping(x.mesh, (Sharded(0), Partial()))
            )

    with (
        F.lazy(),
        patch.object(
            collective_ops, "allreduce_sum", wraps=F.allreduce_sum
        ) as reduce,
    ):
        result = moe_forward(TensorParallelBlock(), h)
    reduce.assert_called_once()
    assert tuple(reduce.call_args.args[1]) == (mesh.axis_names.index("tp"),)
    _assert_placed_as(result, h)


def test_selector_prefers_a_mapping_that_preserves_uneven_splits() -> None:
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("tp", "dp"))
    current_input = DeviceMapping(mesh, (Partial(), Sharded(0)))

    # Splitting TP before the existing DP split would gather the DP groups
    # and repartition them evenly. The layer can keep DP and reduce TP instead.
    assert select_input_mapping(_Block(), current_input).placements == (
        Replicated(),
        Sharded(0),
    )


@pytest.mark.parametrize("weight_format", ["plain", "fp8", "quantize_on_load"])
def test_dense_input_follows_direct_projection_sharding(
    weight_format: str,
) -> None:
    mesh = DeviceMesh((CPU(),) * 4, (2, 2), ("replicas", "features"))
    tokens = DeviceMapping(mesh, (Sharded(0), Sharded(0)))
    with F.lazy(), default_device(mesh):
        mlp = QuantizedMLP(32, 32)
        if weight_format == "fp8":
            mlp.gate_proj.weight = FP8BlockTensor.zeros(
                (32, 32), block_size=(1, 32)
            )
        elif weight_format == "quantize_on_load":
            mlp.gate_proj.weight = MXFP8Quantizer(Tensor.zeros((32, 32)))
        assert mlp.accepts_input_mapping(tokens)
        col_parallel(mlp.gate_proj, "features", mesh=mesh)  # type: ignore[type-var]
        assert not mlp.accepts_input_mapping(tokens)
        assert mlp.accepts_input_mapping(
            DeviceMapping(mesh, (Sharded(0), Replicated()))
        )
        if isinstance(mlp.gate_proj.weight, MXFP8Quantizer):
            assert "quant_tensor" not in vars(mlp.gate_proj.weight)
        mlp.gate_proj.to(DeviceMapping(mesh, (Replicated(), Replicated())))
        assert mlp.accepts_input_mapping(tokens)


def test_moe_forward_reports_a_missing_layer_contract() -> None:
    class OnlyPredicate:
        def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
            return True

    for layer in (lambda x: x, OnlyPredicate()):
        assert not isinstance(layer, SupportsInputMapping)
        with pytest.raises(
            TypeError,
            match="must be callable and implement accepts_input_mapping",
        ):
            moe_forward(layer, _replicated_rows())  # type: ignore[arg-type]
