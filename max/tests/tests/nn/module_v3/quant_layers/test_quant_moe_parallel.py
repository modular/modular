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

"""Lazy-trace tests for TensorParallelMoE and ExpertParallelMoE."""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
from max import functional as F
from max.driver import CPU, Device
from max.dtype import DType
from max.graph import DeviceRef, Graph, KernelLibrary
from max.nn import ep as nn_ep
from max.nn.common_layers import quant_moe, quant_ops
from max.nn.common_layers.mesh_axis import DP, TP
from max.nn.common_layers.quant_linear import QuantizedMLP
from max.nn.common_layers.quant_moe import (
    ExpertParallelMoE,
    QuantizedMoE,
    TensorParallelMoE,
    _shared_expert_overlap,
)
from max.nn.common_layers.quant_tensor import (
    FP8BlockActivation,
    FP8BlockTensor,
    MXFP8Tensor,
    NVFP4Tensor,
    QuantAwareTensor,
)
from max.nn.common_layers.stacked_quant_moe import StackedExpertParallelMoE
from max.nn.ep.init import payload_buffers, payload_types
from max.nn.ep_config import EPConfig
from max.nn.kernels import moe_create_indices
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.deepseekV3_2_modulev3.layers.mlp import (
    DeepseekV3_2MLP,
)
from max.pipelines.architectures.deepseekV3_2_modulev3.layers.moe import (
    DeepseekV3_2LocalExpertsMoE,
    DeepseekV3_2MoE,
    DeepseekV3_2TensorParallelMoE,
)
from max.pipelines.architectures.deepseekV3_2_modulev3.layers.moe_gate import (
    DeepseekV3_2TopKRouter,
)
from max.pipelines.architectures.deepseekV3_2_modulev3.layers.transformer_block import (
    _get_mlp,
)
from max.pipelines.architectures.deepseekV3_2_modulev3.model_config import (
    DeepseekV3_2Config,
)
from max.pipelines.architectures.deepseekV3_modulev3.layers.transformer_block import (
    ParallelismMode,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Replicated,
    Sharded,
    ShardingError,
)


@pytest.fixture(autouse=True)
def _clear_ambient_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The overlap knob comes from the test, never from the job's environment.

    A CI job that exports ``MODULAR_OVERLAP_SHARED_EXPERT=0`` would otherwise
    change which arm of the shared expert the staging helpers reach.
    """
    monkeypatch.delenv("MODULAR_OVERLAP_SHARED_EXPERT", raising=False)
    monkeypatch.delenv("MODULAR_MEGA_MOE_TP", raising=False)


_HIDDEN_DIM = 256
_MOE_DIM = 128
_NUM_EXPERTS = 4
_NUM_EXPERTS_PER_TOKEN = 2
_SEQ_LEN = 4

# FP8 block-scaled multi-device dims chosen so the (128, 128) weight-scale grid
# divides evenly across 2 devices on every sharded axis.
_FP8_HIDDEN_DIM = 256
_FP8_MOE_DIM = 512

_MEGA_FFN_OP = "moe.grouped.ffn.blockwise.fp8.amd"


def _stack_blockwise_mega_ffn_b(
    projections: list[Tensor], n_experts: int, device: DeviceRef
) -> Tensor:
    # The real op is registered only by the closed-source kernel library, so
    # a source-only build cannot build it. This keeps its shape contract.
    per_expert = len(projections) // n_experts
    joined = [
        F.concat(projections[e * per_expert : (e + 1) * per_expert], axis=0)
        for e in range(n_experts)
    ]
    return F.stack(joined, axis=0).to(device.to_device())


# --------------------------------------------------------------------------- #
# Distributed dispatch of the MoE index kernel
# --------------------------------------------------------------------------- #


def test_moe_create_indices_forwards_keyword_only_args(
    mock_accelerator: MagicMock,
) -> None:
    """The NVFP4 scale-offset output survives the per-shard dispatch.

    ``needs_scales_offset`` is keyword-only, so the sharded-call path has to
    forward non-tensor keyword arguments to every per-device call; dropping
    them would silently cost the NVFP4 MoE its sixth index output.
    """
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))
        topk_ids = Tensor.zeros(
            [_SEQ_LEN * _NUM_EXPERTS_PER_TOKEN],
            dtype=DType.int32,
            device=replicated,
        )

        assert len(moe_create_indices(topk_ids, _NUM_EXPERTS)) == 5

        with_offsets = moe_create_indices(
            topk_ids, _NUM_EXPERTS, needs_scales_offset=True
        )
        assert len(with_offsets) == 6
        assert with_offsets[-1].mapping.mesh == mesh


@pytest.mark.parametrize("layer_cls", [QuantizedMoE, TensorParallelMoE])
def test_single_device_layer_accepts_its_traced_input(
    mock_accelerator: MagicMock, layer_cls: type[QuantizedMoE]
) -> None:
    gpu = mock_accelerator(0)
    named = DeviceMesh((gpu,), (1,), (TP,))
    local = DeviceMesh.single(gpu)
    other = DeviceMesh.single(mock_accelerator(1))
    with F.lazy(), default_device(named):
        layer = layer_cls(
            hidden_dim=_HIDDEN_DIM,
            num_experts=_NUM_EXPERTS,
            num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
            moe_dim=_MOE_DIM,
        )

    assert layer.accepts_input_mapping(DeviceMapping.replicated(local))
    assert not layer.accepts_input_mapping(DeviceMapping.replicated(other))
    assert not layer.accepts_input_mapping(DeviceMapping(local, (Sharded(1),)))


# --------------------------------------------------------------------------- #
# TensorParallelMoE
# --------------------------------------------------------------------------- #


def test_tensor_parallel_moe_bf16(mock_accelerator: MagicMock) -> None:
    """TP shards every expert's moe_dim; forward returns a Partial sum."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        with default_dtype(DType.bfloat16):
            with default_device(mesh):
                layer = TensorParallelMoE(
                    hidden_dim=_HIDDEN_DIM,
                    num_experts=_NUM_EXPERTS,
                    num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                    moe_dim=_MOE_DIM,
                )

            gate_up = layer.gate_up_proj
            assert len(gate_up) == num_devices
            for i, shard in enumerate(gate_up):
                assert isinstance(shard, Tensor)
                assert list(shard.shape) == [
                    _NUM_EXPERTS,
                    2 * _MOE_DIM // num_devices,
                    _HIDDEN_DIM,
                ]
                assert shard.device == devices[i]

            down = layer.down_proj
            assert len(down) == num_devices
            for shard in down:
                assert isinstance(shard, Tensor)
                assert list(shard.shape) == [
                    _NUM_EXPERTS,
                    _HIDDEN_DIM,
                    _MOE_DIM // num_devices,
                ]

            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            out = layer(x)

        assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
        assert out.mapping.mesh == mesh
        # forward returns each device's partial sum; the single all-reduce that
        # resolves it lives in the transformer block after the MoE layer.
        assert out.mapping.placements == (Partial(),)


def test_tensor_parallel_moe_bf16_shared_experts(
    mock_accelerator: MagicMock,
) -> None:
    """Routed + shared experts fold into one Partial sum (single all-reduce)."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        with default_dtype(DType.bfloat16):
            with default_device(mesh):
                layer = TensorParallelMoE(
                    hidden_dim=_HIDDEN_DIM,
                    num_experts=_NUM_EXPERTS,
                    num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                    moe_dim=_MOE_DIM,
                    has_shared_experts=True,
                    shared_experts_dim=_MOE_DIM,
                )

            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            out = layer(x)

        assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
        assert out.mapping.mesh == mesh
        # The shared expert is computed inside the per-device local_map and
        # summed with the routed experts, so the layer output is a single
        # Partial sum (one all-reduce resolves both, in the transformer block).
        assert out.mapping.placements == (Partial(),)


def test_tensor_parallel_moe_float32_combine_is_refused(
    mock_accelerator: MagicMock,
) -> None:
    """A float32 combine would round each device's partial sum before the
    caller's all-reduce sums them, so casting the partial sum raises."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        with default_dtype(DType.bfloat16):
            with default_device(mesh):
                layer = DeepseekV3_2TensorParallelMoE(
                    hidden_dim=_HIDDEN_DIM,
                    num_experts=_NUM_EXPERTS,
                    num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                    moe_dim=_MOE_DIM,
                )
            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            with pytest.raises(ShardingError):
                layer(x)


def test_tensor_parallel_moe_fp8_weights(
    mock_accelerator: MagicMock, fp8_quant_config: QuantConfig
) -> None:
    """FP8 TP shards both the packed data and the block-scale grid."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        with default_device(mesh):
            layer = TensorParallelMoE(
                hidden_dim=_FP8_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_FP8_MOE_DIM,
                quant_config=fp8_quant_config,
            )

        gate_up = layer.gate_up_proj
        assert isinstance(gate_up, list)
        assert isinstance(gate_up[0], FP8BlockTensor)
        assert list(gate_up[0].weight.shape) == [
            _NUM_EXPERTS,
            2 * _FP8_MOE_DIM // num_devices,
            _FP8_HIDDEN_DIM,
        ]
        # Scale grid is the (128, 128)-block count of the sharded data.
        assert list(gate_up[0].weight_scale_inv.shape) == [
            _NUM_EXPERTS,
            2 * _FP8_MOE_DIM // num_devices // 128,
            _FP8_HIDDEN_DIM // 128,
        ]

        down = layer.down_proj
        assert isinstance(down, list)
        assert isinstance(down[0], FP8BlockTensor)
        assert list(down[0].weight.shape) == [
            _NUM_EXPERTS,
            _FP8_HIDDEN_DIM,
            _FP8_MOE_DIM // num_devices,
        ]
        assert list(down[0].weight_scale_inv.shape) == [
            _NUM_EXPERTS,
            _FP8_HIDDEN_DIM // 128,
            _FP8_MOE_DIM // num_devices // 128,
        ]

        x = Tensor.zeros(
            [_SEQ_LEN, _FP8_HIDDEN_DIM],
            dtype=DType.bfloat16,
            device=replicated,
        )
        out = layer(x)

    assert list(out.shape) == [_SEQ_LEN, _FP8_HIDDEN_DIM]
    assert out.mapping.mesh == mesh
    # The FP8 grouped matmul runs on each device's slice of moe_dim (see
    # quant_moe.TensorParallelMoE.forward), so the layer returns a Partial sum
    # for the caller to all-reduce.
    assert out.mapping.placements == (Partial(),)


# --------------------------------------------------------------------------- #
# ExpertParallelMoE
# --------------------------------------------------------------------------- #


def _placeholder_ep_buffers(
    config: EPConfig, mesh: DeviceMesh
) -> nn_ep.EPBuffers:
    """Returns zero tensors for the EP inputs, read as buffers.

    They let the EP forward trace under :func:`F.lazy` without wiring up
    real graph inputs.
    """
    devices = {
        DeviceRef.CPU(): CPU(),
        **{DeviceRef.GPU(i): d for i, d in enumerate(mesh.devices)},
    }
    payload = {
        name: [
            Tensor.zeros(t.shape, dtype=t.dtype, device=devices[t.device])
            for t in types
        ]
        for name, types in payload_types(config).items()
    }
    return payload_buffers(payload, mesh)


def _ep_config(dispatch_dtype: DType, num_devices: int, **kwargs) -> EPConfig:
    return EPConfig(
        dispatch_dtype=dispatch_dtype,
        combine_dtype=DType.bfloat16,
        hidden_size=_HIDDEN_DIM,
        top_k=_NUM_EXPERTS_PER_TOKEN,
        n_experts=_NUM_EXPERTS,
        max_tokens_per_rank=_SEQ_LEN,
        n_gpus_per_node=num_devices,
        n_nodes=1,
        **kwargs,
    )


def test_expert_parallel_moe_bf16(mock_accelerator: MagicMock) -> None:
    """EP distributes whole experts; weights keep full moe_dim per device."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        num_local_experts = _NUM_EXPERTS // num_devices
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        config = _ep_config(DType.bfloat16, num_devices)
        ep = _placeholder_ep_buffers(config, mesh)

        with default_dtype(DType.bfloat16):
            with default_device(mesh):
                layer = ExpertParallelMoE(
                    hidden_dim=_HIDDEN_DIM,
                    num_experts=_NUM_EXPERTS,
                    num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                    moe_dim=_MOE_DIM,
                    ep_config=config,
                )

            gate_up = layer.gate_up_proj
            assert len(gate_up) == num_devices
            for i, shard in enumerate(gate_up):
                assert isinstance(shard, Tensor)
                assert list(shard.shape) == [
                    num_local_experts,
                    2 * _MOE_DIM,
                    _HIDDEN_DIM,
                ]
                assert shard.device == devices[i]

            down = layer.down_proj
            assert len(down) == num_devices
            for shard in down:
                assert isinstance(shard, Tensor)
                assert list(shard.shape) == [
                    num_local_experts,
                    _HIDDEN_DIM,
                    _MOE_DIM,
                ]

            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            out = layer(x, ep=ep)

        assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
        assert out.mapping.mesh == mesh


def _trace_ep_moe_ir(
    mock_accelerator: MagicMock, count_expert_load: bool, pass_layer: bool
) -> str:
    """Traces one ExpertParallelMoE forward and returns the graph's IR."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))
        config = _ep_config(
            DType.bfloat16,
            len(devices),
            eplb_count_expert_load=count_expert_load,
            num_moe_layers=2,
        )
        ep = _placeholder_ep_buffers(config, mesh)
        with default_dtype(DType.bfloat16), default_device(mesh):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                ep_config=config,
            )
            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM], dtype=DType.bfloat16, device=replicated
            )
            layer_idx = (
                Tensor.zeros([1], dtype=DType.int32, device=replicated)
                if pass_layer
                else None
            )
            layer(x, layer_idx, ep=ep)
            return str(Graph.current._mlir_op)


def test_expert_parallel_moe_counts_expert_load_per_device(
    mock_accelerator: MagicMock,
) -> None:
    """Counting dispatches through each device's `.expert_load` op.

    The multi-device dispatch op has no expert-load form, so a counted
    dispatch runs the per-device fused op once per device instead.
    """
    ir = _trace_ep_moe_ir(mock_accelerator, True, pass_layer=True)
    assert ir.count('"ep.dispatch.expert_load"') == 2
    assert "mo.distributed.ep.dispatch" not in ir


def test_expert_parallel_moe_counting_needs_the_layer_index(
    mock_accelerator: MagicMock,
) -> None:
    with pytest.raises(ValueError, match="layer index"):
        _trace_ep_moe_ir(mock_accelerator, True, pass_layer=False)


def test_expert_parallel_moe_without_counting_is_unchanged(
    mock_accelerator: MagicMock,
) -> None:
    ir = _trace_ep_moe_ir(mock_accelerator, False, pass_layer=True)
    assert ".expert_load" not in ir
    assert "mo.distributed.ep.dispatch" in ir


def test_expert_parallel_moe_on_a_dp_tp_mesh(
    mock_accelerator: MagicMock,
) -> None:
    """EP spans every device of a ``(dp, tp)`` mesh of attention replicas.

    After attention reduce-scatters each replica's tokens over its ``tp``
    axis, every device dispatches its own rows; the output keeps that
    placement.
    """
    with F.lazy():
        devices = [mock_accelerator(i) for i in range(8)]
        mesh = DeviceMesh(tuple(devices), (2, 4), (DP, TP))
        num_experts = 8
        config = EPConfig(
            dispatch_dtype=DType.bfloat16,
            combine_dtype=DType.bfloat16,
            hidden_size=_HIDDEN_DIM,
            top_k=_NUM_EXPERTS_PER_TOKEN,
            n_experts=num_experts,
            max_tokens_per_rank=_SEQ_LEN,
            n_gpus_per_node=len(devices),
            n_nodes=1,
        )
        ep = _placeholder_ep_buffers(config, mesh)
        with default_dtype(DType.bfloat16), default_device(mesh):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=num_experts,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                ep_config=config,
            )
            assert len(layer.gate_up_proj) == len(devices)
            sequence_parallel = DeviceMapping(mesh, (Sharded(0), Sharded(0)))
            x = Tensor.zeros(
                [2 * len(devices), _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=sequence_parallel,
            )
            out = layer(x, ep=ep)

        assert out.mapping == sequence_parallel
        assert [int(shard.shape[0]) for shard in out.local_shards] == [2] * 8


def test_expert_parallel_moe_allreduce_shared_expert_on_side_stream(
    mock_accelerator: MagicMock,
) -> None:
    """Under allreduce the shared expert runs on rank 0, on a side stream.

    It is the only extra work that rank carries, so on the default stream it
    lands directly on rank 0's critical path and every other rank spins in the
    post-MoE Lamport allreduce waiting for it.
    """
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        config = _ep_config(DType.bfloat16, num_devices, use_allreduce=True)
        ep = _placeholder_ep_buffers(config, mesh)

        with default_device(mesh), default_dtype(DType.bfloat16):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                has_shared_experts=True,
                shared_experts_dim=_MOE_DIM,
                ep_config=config,
            )

            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            out = layer(x, ep=ep)
            ir = str(Graph.current._mlir_op)

    assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
    assert out.placements == (Partial(),)
    # One region, fed by exactly one shard. The MOGG->MGP lowering derives its
    # side-stream views from the region's operands and results, so a single
    # rank-0 operand keeps it to one view instead of one per device.
    assert ir.count('"mo.sequence"') == 1
    assert re.search(r'"mo\.sequence"\(%\w+\) <\{streamId = 1 : ui64\}>', ir)


@pytest.mark.parametrize("overlap_env", ["0", "1"])
def test_expert_parallel_moe_shared_expert_between_dispatch_launch_and_wait(
    mock_accelerator: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    overlap_env: str,
) -> None:
    """Peer-to-peer EP runs the shared expert between dispatch launch and wait.

    This matches the graph-API EP path for any ``MODULAR_OVERLAP_SHARED_EXPERT``
    value: the blocking multi-device dispatch would serialize the shared expert
    behind the EP communication. Only the dispatch splits; the combine is fused,
    because nothing runs between its launch and its wait.
    """
    monkeypatch.setenv("MODULAR_OVERLAP_SHARED_EXPERT", overlap_env)
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        config = _ep_config(DType.bfloat16, num_devices)
        ep = _placeholder_ep_buffers(config, mesh)

        with default_device(mesh), default_dtype(DType.bfloat16):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                has_shared_experts=True,
                shared_experts_dim=_MOE_DIM,
                ep_config=config,
            )

            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            out = layer(x, ep=ep)
            ir = str(Graph.current._mlir_op)

    assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
    for op in ("dispatch_async", "dispatch_wait"):
        assert ir.count(f'"ep.{op}') == num_devices, op
    # One fused multi-device combine op, not a per-device launch + wait pair:
    # nothing runs between a combine launch and its wait, so the pair is one
    # extra launch per device per layer.
    assert '"ep.combine_async' not in ir
    assert '"ep.combine_wait' not in ir
    assert ir.count('"mo.distributed.ep.combine"') == 1
    last_launch = ir.rindex('"ep.dispatch_async')
    first_wait = ir.index('"ep.dispatch_wait')
    # The shared expert's gate/up matmul is the only matmul in between: the
    # router runs before the launch and the routed experts after the wait.
    between = ir[last_launch:first_wait]
    assert "matmul" in between
    assert ('"mo.sequence"' in between) == (overlap_env == "1")


def test_expert_parallel_moe_fp8_weights(
    mock_accelerator: MagicMock, fp8_quant_config: QuantConfig
) -> None:
    """FP8 EP stacks per-device FP8 expert weights (data + scale)."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        num_local_experts = _NUM_EXPERTS // num_devices
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))

        config = _ep_config(
            DType.float8_e4m3fn,
            num_devices,
            dispatch_quant_config=fp8_quant_config,
        )

        with default_device(mesh):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=fp8_quant_config,
                ep_config=config,
            )

        gate_up = layer.gate_up_proj
        assert len(gate_up) == num_devices
        for i, shard in enumerate(gate_up):
            assert isinstance(shard, FP8BlockTensor)
            assert list(shard.weight.shape) == [
                num_local_experts,
                2 * _MOE_DIM,
                _HIDDEN_DIM,
            ]
            assert shard.weight.device == devices[i]

        down = layer.down_proj
        assert len(down) == num_devices
        for shard in down:
            assert isinstance(shard, FP8BlockTensor)
            assert list(shard.weight.shape) == [
                num_local_experts,
                _HIDDEN_DIM,
                _MOE_DIM,
            ]


def test_expert_parallel_moe_runs_blockwise_mega_ffn(
    mock_accelerator: MagicMock,
    fp8_quant_config: QuantConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An eligible layer hands each device's experts to the MegaFFN op, with
    the decode band of its slot count and the row bound of that band."""
    calls: list[tuple[int, tuple[object, ...], dict[str, object]]] = []

    def fake_mega_ffn(
        tokens: FP8BlockActivation,
        gate_up: FP8BlockTensor,
        down: FP8BlockTensor,
        *args: object,
        **kwargs: object,
    ) -> Tensor:
        calls.append((int(gate_up.weight.shape[0]), args, kwargs))
        return Tensor.zeros(
            [tokens.data.shape[0], _HIDDEN_DIM],
            dtype=DType.bfloat16,
            device=tokens.data.device,
        )

    monkeypatch.setattr(
        quant_ops, "grouped_ffn_blockwise_fp8_amd_ep", fake_mega_ffn
    )
    monkeypatch.setattr(
        ExpertParallelMoE, "_blockwise_mega_ffn_amd_eligible", lambda _: True
    )
    monkeypatch.setattr(
        quant_ops, "stack_blockwise_mega_ffn_b", _stack_blockwise_mega_ffn_b
    )
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))
        config = _ep_config(
            DType.float8_e4m3fn,
            len(devices),
            dispatch_quant_config=fp8_quant_config,
        )
        ep = _placeholder_ep_buffers(config, mesh)
        with default_device(mesh), default_dtype(DType.bfloat16):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=fp8_quant_config,
                ep_config=config,
            )
            layer(
                Tensor.zeros(
                    [_SEQ_LEN, _HIDDEN_DIM],
                    dtype=DType.bfloat16,
                    device=replicated,
                ),
                ep=ep,
            )

    assert len(calls) == len(devices)
    for slots, args, kwargs in calls:
        band = quant_ops.amd_blockwise_mega_band_m(slots)
        assert args[-2:] == (
            band,
            quant_ops.amd_blockwise_mega_max_rows(
                band, len(devices), _NUM_EXPERTS_PER_TOKEN
            ),
        )
        assert kwargs["activation_fp32"] is False
        assert kwargs["swiglu_limit"] == 0.0


@pytest.mark.parametrize("registered", [False, True])
def test_expert_parallel_moe_blockwise_mega_ffn_needs_registered_op(
    mock_accelerator: MagicMock,
    fp8_quant_config: QuantConfig,
    monkeypatch: pytest.MonkeyPatch,
    registered: bool,
) -> None:
    """The MegaFFN runs only where the kernel library registers its op.

    Elsewhere an otherwise eligible layer stacks its experts row-major and
    runs the grouped-matmul chain, as a source-only build must.
    """
    calls: list[int] = []
    stacked: list[int] = []
    stack_blockwise_mega_ffn = quant_ops.stack_blockwise_mega_ffn

    def spy_stack(
        experts: Sequence[Sequence[QuantAwareTensor]], device: Device
    ) -> FP8BlockTensor:
        stacked.append(len(experts))
        return stack_blockwise_mega_ffn(experts, device)

    def fake_mega_ffn(
        tokens: FP8BlockActivation,
        gate_up: FP8BlockTensor,
        down: FP8BlockTensor,
        *args: object,
        **kwargs: object,
    ) -> Tensor:
        calls.append(int(gate_up.weight.shape[0]))
        return Tensor.zeros(
            [tokens.data.shape[0], _HIDDEN_DIM],
            dtype=DType.bfloat16,
            device=tokens.data.device,
        )

    contains = KernelLibrary.__contains__

    def library_contains(library: KernelLibrary, kernel: str) -> bool:
        if kernel == _MEGA_FFN_OP:
            return registered
        return contains(library, kernel)

    monkeypatch.setattr(KernelLibrary, "__contains__", library_contains)
    monkeypatch.setattr(
        quant_ops, "grouped_ffn_blockwise_fp8_amd_ep", fake_mega_ffn
    )
    monkeypatch.setattr(
        quant_ops, "stack_blockwise_mega_ffn_b", _stack_blockwise_mega_ffn_b
    )
    monkeypatch.setattr(quant_ops, "stack_blockwise_mega_ffn", spy_stack)
    monkeypatch.setattr(quant_moe, "accelerator_api", lambda: "hip")
    monkeypatch.setattr(
        quant_moe, "accelerator_architecture_name", lambda: "gfx950"
    )
    monkeypatch.setattr(
        quant_moe,
        "_AMD_BLOCKWISE_MEGA_FFN_SHAPES",
        frozenset({(_HIDDEN_DIM, _MOE_DIM)}),
    )
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))
        config = _ep_config(
            DType.float8_e4m3fn,
            len(devices),
            dispatch_quant_config=fp8_quant_config,
        )
        ep = _placeholder_ep_buffers(config, mesh)
        with default_device(mesh), default_dtype(DType.bfloat16):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=fp8_quant_config,
                ep_config=config,
            )
            layer(
                Tensor.zeros(
                    [_SEQ_LEN, _HIDDEN_DIM],
                    dtype=DType.bfloat16,
                    device=replicated,
                ),
                ep=ep,
            )
            ir = str(Graph.current._mlir_op)

    local_experts = _NUM_EXPERTS // len(devices)
    assert f'"{_MEGA_FFN_OP}"' not in ir
    if registered:
        # One preshuffled gate/up stack and one down stack per device.
        assert stacked == [local_experts] * 2 * len(devices)
        assert calls == [local_experts] * len(devices)
        assert "matmul.grouped" not in ir
    else:
        assert stacked == []
        assert calls == []
        assert ir.count('"matmul.grouped.dynamic.scaled.fp8"') == (
            2 * len(devices)
        )


def test_tensor_parallel_moe_nvfp4_weights(
    mock_accelerator: MagicMock, nvfp4_quant_config: QuantConfig
) -> None:
    """NVFP4 TP co-shards the packed data and the 16-element block scales."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))

        with default_device(mesh):
            layer = TensorParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=nvfp4_quant_config,
            )

        gate_up = layer.gate_up_proj
        assert len(gate_up) == num_devices
        assert isinstance(gate_up[0], NVFP4Tensor)
        assert list(gate_up[0].weight.shape) == [
            _NUM_EXPERTS,
            2 * _MOE_DIM // num_devices,
            _HIDDEN_DIM // 2,
        ]
        assert list(gate_up[0].weight_scale.shape) == [
            _NUM_EXPERTS,
            2 * _MOE_DIM // num_devices,
            _HIDDEN_DIM // 16,
        ]
        # gate and up share one global scale, so the fused bundle keeps one
        # entry per expert even though it stacks 2 * num_experts weights.
        assert list(gate_up[0].weight_scale_2.shape) == [_NUM_EXPERTS]
        assert list(gate_up[0].input_scale.shape) == [_NUM_EXPERTS]

        down = layer.down_proj
        assert len(down) == num_devices
        assert isinstance(down[0], NVFP4Tensor)
        assert list(down[0].weight.shape) == [
            _NUM_EXPERTS,
            _HIDDEN_DIM,
            _MOE_DIM // 2 // num_devices,
        ]
        assert list(down[0].weight_scale.shape) == [
            _NUM_EXPERTS,
            _HIDDEN_DIM,
            _MOE_DIM // 16 // num_devices,
        ]
        # The per-tensor scales are replicated, not sharded.
        assert list(down[0].weight_scale_2.shape) == [_NUM_EXPERTS]
        assert list(down[0].input_scale.shape) == [_NUM_EXPERTS]


def test_tensor_parallel_moe_nvfp4_forward(
    mock_accelerator: MagicMock,
    nvfp4_quant_config: QuantConfig,
    sm100_arch: None,
) -> None:
    """NVFP4 TP forward returns a Partial sum for the caller to all-reduce."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        with default_device(mesh):
            layer = TensorParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=nvfp4_quant_config,
            )

        x = Tensor.zeros(
            [_SEQ_LEN, _HIDDEN_DIM],
            dtype=DType.bfloat16,
            device=replicated,
        )
        out = layer(x)

    assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
    assert out.mapping.mesh == mesh
    assert out.mapping.placements == (Partial(),)


def test_expert_parallel_moe_nvfp4_weights(
    mock_accelerator: MagicMock, nvfp4_quant_config: QuantConfig
) -> None:
    """EP keeps whole NVFP4 experts per device, one global scale pair each."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        num_local_experts = _NUM_EXPERTS // num_devices
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))

        config = _ep_config(
            DType.uint8,
            num_devices,
            dispatch_quant_config=nvfp4_quant_config,
        )

        with default_device(mesh):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=nvfp4_quant_config,
                ep_config=config,
            )

        gate_up = layer.gate_up_proj
        assert len(gate_up) == num_devices
        for i, shard in enumerate(gate_up):
            assert isinstance(shard, NVFP4Tensor)
            assert list(shard.weight.shape) == [
                num_local_experts,
                2 * _MOE_DIM,
                _HIDDEN_DIM // 2,
            ]
            assert list(shard.weight_scale.shape) == [
                num_local_experts,
                2 * _MOE_DIM,
                _HIDDEN_DIM // 16,
            ]
            # gate and up share one global scale per expert.
            assert list(shard.weight_scale_2.shape) == [num_local_experts]
            assert shard.weight.device == devices[i]

        down = layer.down_proj
        assert len(down) == num_devices
        for shard in down:
            assert isinstance(shard, NVFP4Tensor)
            assert list(shard.weight.shape) == [
                num_local_experts,
                _HIDDEN_DIM,
                _MOE_DIM // 2,
            ]
            assert list(shard.weight_scale_2.shape) == [num_local_experts]


def test_expert_parallel_moe_nvfp4_fused_swiglu_permutes_gate_up(
    mock_accelerator: MagicMock, nvfp4_quant_config: QuantConfig
) -> None:
    """The fused SwiGLU kernel gets row-interleaved gate/up weights.

    The permutation itself is shape-preserving (and value-checked in
    ``test_quant_ops``); what matters here is that the config flag reaches the
    weight property.
    """
    fused = dataclasses.replace(nvfp4_quant_config, can_use_fused_swiglu=True)
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        num_local_experts = _NUM_EXPERTS // num_devices
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))

        def _build(
            quant_config: QuantConfig, swiglu_limit: float = 0.0
        ) -> ExpertParallelMoE:
            config = _ep_config(
                DType.uint8,
                num_devices,
                dispatch_quant_config=quant_config,
            )
            with default_device(mesh):
                return ExpertParallelMoE(
                    hidden_dim=_HIDDEN_DIM,
                    num_experts=_NUM_EXPERTS,
                    num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                    moe_dim=_MOE_DIM,
                    quant_config=quant_config,
                    ep_config=config,
                    swiglu_limit=swiglu_limit,
                )

        chained = _build(nvfp4_quant_config)
        assert not chained._uses_fused_swiglu

        # The fused NVFP4 kernel takes the clamp as its activation's limit, so
        # a SwiGLU limit keeps the fused path and its permuted weights.
        clamped = _build(fused, swiglu_limit=10.0)
        assert clamped._uses_fused_swiglu

        layer = _build(fused)
        assert layer._uses_fused_swiglu

        gate_up = layer.gate_up_proj
        for shard in gate_up:
            assert isinstance(shard, NVFP4Tensor)
            assert list(shard.weight.shape) == [
                num_local_experts,
                2 * _MOE_DIM,
                _HIDDEN_DIM // 2,
            ]
            assert list(shard.weight_scale.shape) == [
                num_local_experts,
                2 * _MOE_DIM,
                _HIDDEN_DIM // 16,
            ]


def _nvfp4_ep_forward_reductions(
    mock_accelerator: MagicMock,
    nvfp4_quant_config: QuantConfig,
    prebuilt_stacks: bool,
) -> int:
    """Counts the max reductions one NVFP4 EP forward traces."""
    # The NVFP4 dispatch layout is NVIDIA's; the fake devices report none.
    with (
        patch("max.nn._graph_ops.ep.accelerator_api", return_value="cuda"),
        F.lazy(),
    ):
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))
        config = _ep_config(
            DType.uint8,
            len(devices),
            dispatch_quant_config=nvfp4_quant_config,
        )
        ep = _placeholder_ep_buffers(config, mesh)
        with default_dtype(DType.bfloat16), default_device(mesh):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=nvfp4_quant_config,
                ep_config=config,
            )
            stacks = layer.expert_stacks() if prebuilt_stacks else None
            before = str(Graph.current._mlir_op).count("mo.reduce.max")
            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM], dtype=DType.bfloat16, device=replicated
            )
            layer(x, stacks=stacks, ep=ep)
            return str(Graph.current._mlir_op).count("mo.reduce.max") - before


def test_expert_parallel_moe_nvfp4_reads_the_stacks_global_scale(
    mock_accelerator: MagicMock,
    nvfp4_quant_config: QuantConfig,
    sm100_arch: None,
) -> None:
    """Forward takes the dispatch scale from prebuilt stacks.

    Stacks built outside a cond already hold it on every device, so a
    branch that recomputed it would reduce the experts' host scalars again
    on every step.
    """
    own = _nvfp4_ep_forward_reductions(
        mock_accelerator, nvfp4_quant_config, prebuilt_stacks=False
    )
    reused = _nvfp4_ep_forward_reductions(
        mock_accelerator, nvfp4_quant_config, prebuilt_stacks=True
    )
    assert own == reused + 1


# --------------------------------------------------------------------------- #
# GLM-5.x router
# --------------------------------------------------------------------------- #


def test_glm_router_outputs_keep_input_placement(
    mock_accelerator: MagicMock,
) -> None:
    """The DeepSeek-V3.2 router claims its top-k outputs' placement.

    ``moe_router_group_limited`` has no sharding rule, so its outputs are
    ``Unknown`` until claimed, and the expert-parallel MoE casts them next.
    """
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))

        with default_dtype(DType.bfloat16), default_device(mesh):
            router = DeepseekV3_2TopKRouter(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                routed_scaling_factor=1.0,
                scoring_func="sigmoid",
                topk_method="noaux_tc",
                n_group=2,
                topk_group=1,
                norm_topk_prob=True,
                correction_bias_dtype=DType.float32,
            )
            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            topk_idx, topk_weight = router(x)
            topk_idx = topk_idx.cast(DType.int32)

        assert topk_idx.mapping == replicated
        assert topk_weight.mapping == replicated


def _glm_moe_layer(
    mock_accelerator: MagicMock,
    quant_config: QuantConfig,
    dispatch: DType | None = None,
) -> QuantizedMoE:
    """Builds the GLM-5.x MoE layer for ``quant_config``.

    With a ``dispatch`` dtype, two devices run it expert-parallel. Without
    one, a single device holds every expert, as a pipeline stage does.
    """
    devices = [mock_accelerator(i) for i in range(1 if dispatch is None else 2)]
    mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
    ep_config = None
    mode = ParallelismMode.TP_TP
    if dispatch is not None:
        ep_config = _ep_config(
            dispatch, len(devices), dispatch_quant_config=quant_config
        )
        mode = ParallelismMode.TP_EP
    config = SimpleNamespace(
        quant_config=quant_config,
        n_routed_experts=_NUM_EXPERTS,
        first_k_dense_replace=0,
        moe_layer_freq=1,
        routed_scaling_factor=1.0,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        correction_bias_dtype=DType.float32,
        hidden_size=_HIDDEN_DIM,
        num_experts_per_tok=_NUM_EXPERTS_PER_TOKEN,
        moe_intermediate_size=_MOE_DIM,
        n_shared_experts=1,
        mesh=mesh,
    )
    with default_dtype(DType.bfloat16), default_device(mesh):
        layer = _get_mlp(cast(DeepseekV3_2Config, config), mode, 0, ep_config)
    assert isinstance(layer, QuantizedMoE)
    return layer


def test_glm_nvfp4_ep_router_and_shared_expert_in_bfloat16(
    mock_accelerator: MagicMock, nvfp4_quant_config: QuantConfig
) -> None:
    """NVFP4 EP matches the graph-API model's sharded router and shared expert.

    Those run the gate GEMM and the shared-expert SwiGLU in bfloat16; other
    quantizations keep the float32 variants.
    """
    with F.lazy():
        layer = _glm_moe_layer(
            mock_accelerator, nvfp4_quant_config, DType.uint8
        )
    assert not isinstance(layer.gate, DeepseekV3_2TopKRouter)
    assert type(layer.shared_experts) is QuantizedMLP


def test_glm_fp8_ep_router_and_shared_expert_in_float32(
    mock_accelerator: MagicMock, fp8_quant_config: QuantConfig
) -> None:
    with F.lazy():
        layer = _glm_moe_layer(
            mock_accelerator, fp8_quant_config, DType.float8_e4m3fn
        )
    assert isinstance(layer.gate, DeepseekV3_2TopKRouter)
    assert isinstance(layer.shared_experts, DeepseekV3_2MLP)


def test_glm_nvfp4_one_device_runs_the_experts_without_an_exchange(
    mock_accelerator: MagicMock,
    nvfp4_quant_config: QuantConfig,
    sm100_arch: None,
) -> None:
    """One device holding every NVFP4 expert takes the EP numerics.

    A pipeline stage has no token exchange, so it runs the expert-parallel
    path's local kernels, with its bfloat16 router and shared expert, and
    traces no dispatch or combine.
    """
    with F.lazy():
        layer = _glm_moe_layer(mock_accelerator, nvfp4_quant_config)
        assert isinstance(layer, DeepseekV3_2LocalExpertsMoE)
        assert not isinstance(layer.gate, DeepseekV3_2TopKRouter)
        assert type(layer.shared_experts) is QuantizedMLP
        with default_dtype(DType.bfloat16), default_device(layer.mesh):
            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=DeviceMapping(layer.mesh, (Replicated(),)),
            )
            out = layer(x)
        graph = str(Graph.current._mlir_op)
    assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
    assert out.dtype == DType.bfloat16
    assert "ep.dispatch" not in graph and "ep.combine" not in graph
    # Each token row quantizes once for all of its experts.
    assert "quantize.dynamic.block.scaled.from_sources" in graph


def test_glm_fp8_one_device_keeps_the_float32_moe(
    mock_accelerator: MagicMock, fp8_quant_config: QuantConfig
) -> None:
    with F.lazy():
        layer = _glm_moe_layer(mock_accelerator, fp8_quant_config)
    assert type(layer) is DeepseekV3_2MoE
    assert isinstance(layer.gate, DeepseekV3_2TopKRouter)
    assert isinstance(layer.shared_experts, DeepseekV3_2MLP)


def test_glm_local_experts_moe_rejects_a_multi_device_mesh(
    mock_accelerator: MagicMock, nvfp4_quant_config: QuantConfig
) -> None:
    devices = (mock_accelerator(0), mock_accelerator(1))
    mesh = DeviceMesh(devices, (len(devices),), (TP,))
    with (
        F.lazy(),
        default_dtype(DType.bfloat16),
        default_device(mesh),
        pytest.raises(ValueError, match="one device"),
    ):
        DeepseekV3_2LocalExpertsMoE(
            hidden_dim=_HIDDEN_DIM,
            num_experts=_NUM_EXPERTS,
            num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
            moe_dim=_MOE_DIM,
            quant_config=nvfp4_quant_config,
        )


# --------------------------------------------------------------------------- #
# MXFP8
# --------------------------------------------------------------------------- #


def _mxfp8_tp_moe(
    devices: list[Device], quant_config: QuantConfig
) -> TensorParallelMoE:
    mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
    with default_device(mesh):
        return TensorParallelMoE(
            hidden_dim=_HIDDEN_DIM,
            num_experts=_NUM_EXPERTS,
            num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
            moe_dim=_MOE_DIM,
            quant_config=quant_config,
        )


def test_tensor_parallel_moe_mxfp8_weights(
    mock_accelerator: MagicMock, mxfp8_quant_config: QuantConfig
) -> None:
    """MXFP8 TP co-shards the data and the 32-element block scales."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        n = len(devices)
        layer = _mxfp8_tp_moe(devices, mxfp8_quant_config)

        gate_up = layer.gate_up_proj
        assert len(gate_up) == n
        assert isinstance(gate_up[0], MXFP8Tensor)
        assert list(gate_up[0].weight.shape) == [
            _NUM_EXPERTS,
            2 * _MOE_DIM // n,
            _HIDDEN_DIM,
        ]
        assert list(gate_up[0].weight_scale.shape) == [
            _NUM_EXPERTS,
            2 * _MOE_DIM // n,
            _HIDDEN_DIM // 32,
        ]

        down = layer.down_proj
        assert len(down) == n
        assert isinstance(down[0], MXFP8Tensor)
        assert list(down[0].weight.shape) == [
            _NUM_EXPERTS,
            _HIDDEN_DIM,
            _MOE_DIM // n,
        ]
        assert list(down[0].weight_scale.shape) == [
            _NUM_EXPERTS,
            _HIDDEN_DIM,
            _MOE_DIM // 32 // n,
        ]


def test_tensor_parallel_moe_mxfp8_forward(
    mock_accelerator: MagicMock,
    mxfp8_quant_config: QuantConfig,
    sm100_arch: None,
) -> None:
    """MXFP8 TP forward returns a Partial sum for the caller to all-reduce."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        layer = _mxfp8_tp_moe(devices, mxfp8_quant_config)
        mesh = layer.mesh
        x = Tensor.zeros(
            [_SEQ_LEN, _HIDDEN_DIM],
            dtype=DType.bfloat16,
            device=DeviceMapping(mesh, (Replicated(),)),
        )
        out = layer(x)

    assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]
    assert out.mapping.placements == (Partial(),)


@pytest.mark.parametrize(
    ("quant_config_name", "moe_dim"),
    [
        # 176 columns per device: 5.5 MXFP8 blocks of 32.
        ("mxfp8_quant_config", 1408),
        # 24 columns per device: 1.5 NVFP4 blocks of 16.
        ("nvfp4_quant_config", 192),
    ],
)
def test_tensor_parallel_moe_rejects_split_scale_block(
    mock_accelerator: MagicMock,
    request: pytest.FixtureRequest,
    quant_config_name: str,
    moe_dim: int,
) -> None:
    """A TP slice of moe_dim that cuts a scale block would misalign the scales."""
    quant_config = request.getfixturevalue(quant_config_name)
    with F.lazy():
        devices = [mock_accelerator(i) for i in range(8)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        with (
            default_device(mesh),
            pytest.raises(ValueError, match="multiple of the weight scale"),
        ):
            TensorParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=moe_dim,
                quant_config=quant_config,
            )


def test_expert_parallel_moe_needs_the_ep_buffers(
    mock_accelerator: MagicMock,
) -> None:
    """The layer refuses a forward without the exchange's buffers."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        with default_device(mesh), default_dtype(DType.bfloat16):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                ep_config=_ep_config(DType.bfloat16, len(devices)),
            )
        x = Tensor.zeros(
            [_SEQ_LEN, _HIDDEN_DIM],
            dtype=DType.bfloat16,
            device=DeviceMapping(mesh, (Replicated(),)),
        )
        with pytest.raises(ValueError, match="needs the ep buffers"):
            layer(x)


def test_stacked_expert_parallel_moe_from_ep_config_refuses_fused_shared(
    mock_accelerator: MagicMock,
) -> None:
    """The stacked layer checks the EPConfig it is built from."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        config = dataclasses.replace(
            _ep_config(DType.bfloat16, len(devices)), fused_shared_expert=True
        )
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        with (
            default_device(mesh),
            pytest.raises(ValueError, match="fused shared expert"),
        ):
            StackedExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                ep_config=config,
            )


def test_expert_parallel_moe_rejects_mxfp8(
    mock_accelerator: MagicMock, mxfp8_quant_config: QuantConfig
) -> None:
    """The EP dispatch has no MXFP8 path, so construction says so."""
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        mesh = DeviceMesh(tuple(devices), (len(devices),), (TP,))
        config = _ep_config(DType.bfloat16, len(devices))
        with default_device(mesh), pytest.raises(ValueError, match="MXFP8"):
            ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                quant_config=mxfp8_quant_config,
                ep_config=config,
            )


# --------------------------------------------------------------------------- #
# The shared-expert helpers' home
# --------------------------------------------------------------------------- #

_SHARED_EXPERT_HELPERS = ("_shared_experts_inline", "_compute_shared_experts")


@contextmanager
def _helpers_on_the_expert_parallel_class() -> Iterator[None]:
    """Puts the two shared-expert helpers back where they were defined.

    They moved from ``ExpertParallelMoE`` up to ``QuantizedMoE`` so a
    tensor-parallel layer could reach them. The functions are the same objects
    either way; what this restores is the subclass's own definition, which is
    the tree before the move.
    """
    helpers = {
        name: QuantizedMoE.__dict__[name] for name in _SHARED_EXPERT_HELPERS
    }
    for name, helper in helpers.items():
        setattr(ExpertParallelMoE, name, helper)
        delattr(QuantizedMoE, name)
    try:
        yield
    finally:
        for name, helper in helpers.items():
            delattr(ExpertParallelMoE, name)
            setattr(QuantizedMoE, name, helper)


_SEED = re.compile(r"#M\.dense_array<\d+> : tensor<ui64>")
"""A random draw's seed, which one process hands out from a counter: two builds
of the same layer in one process draw different ones, and they are not part of
the graph the layer describes."""


def _stage_expert_parallel_moe(mock_accelerator: MagicMock) -> str:
    """Stages DeepSeek's expert-parallel MoE layer and returns its IR.

    The layer is the one ``deepseekV3_modulev3``'s and
    ``deepseekV3_2_modulev3``'s transformer blocks build for their
    expert-parallel arm: the framework's own ``ExpertParallelMoE``, off its own
    gate and shared expert, with no ML4-specific subclass in the way.
    """
    with F.lazy():
        devices = [mock_accelerator(0), mock_accelerator(1)]
        num_devices = len(devices)
        mesh = DeviceMesh(tuple(devices), (num_devices,), (TP,))
        replicated = DeviceMapping(mesh, (Replicated(),))
        config = _ep_config(DType.bfloat16, num_devices)
        ep = _placeholder_ep_buffers(config, mesh)
        with default_device(mesh), default_dtype(DType.bfloat16):
            layer = ExpertParallelMoE(
                hidden_dim=_HIDDEN_DIM,
                num_experts=_NUM_EXPERTS,
                num_experts_per_token=_NUM_EXPERTS_PER_TOKEN,
                moe_dim=_MOE_DIM,
                has_shared_experts=True,
                shared_experts_dim=_MOE_DIM,
                ep_config=config,
            )
            x = Tensor.zeros(
                [_SEQ_LEN, _HIDDEN_DIM],
                dtype=DType.bfloat16,
                device=replicated,
            )
            layer(x, ep=ep)
            return _SEED.sub(
                "#M.dense_array<seed> : tensor<ui64>",
                str(Graph.current._mlir_op),
            )


def test_another_models_expert_parallel_moe_is_unchanged(
    mock_accelerator: MagicMock,
) -> None:
    """Moving the helpers up a class leaves every expert-parallel model alone.

    Three architectures reach these helpers through ``ExpertParallelMoE.forward``
    -- DeepSeek-V3, DeepSeek-V3.2 and GLM-5.Next -- so the move has to be a move
    and nothing else. (MiMo-V2 is not one of them: its expert-parallel layer is
    hand-rolled and never calls either helper.) The comparison arm defines the
    helpers on the subclass again, which is where they were; what this shows is
    that the attribute lookup resolves to the same function either way, so the
    ops the layer runs, and their order, do not notice the move. The bodies
    themselves are the branch's own objects on both sides, so a change inside one
    cannot show up here; they were compared with ``892ce9e0e38`` when this
    landed and differ only in a docstring.
    """
    graph = _stage_expert_parallel_moe(mock_accelerator)
    assert '"mo.sequence"' in graph, (
        "the layer stages no side-stream region, so it never reaches the"
        " helpers this test is about"
    )
    with _helpers_on_the_expert_parallel_class():
        before = _stage_expert_parallel_moe(mock_accelerator)
    assert graph == before, "the move changed another model's MoE graph"


def test_the_comparison_above_can_fail(mock_accelerator: MagicMock) -> None:
    """Control: the knob really does move the shared expert.

    ``MODULAR_OVERLAP_SHARED_EXPERT=0`` runs the shared expert inline instead of
    in the region, so a comparison that could not see that difference could not
    see anything. What it does not show is the move: both arms reach the branch's
    own helper objects, so this proves the variable discriminates, not that the
    relocation is transparent.
    """
    graph = _stage_expert_parallel_moe(mock_accelerator)
    with patch.dict(os.environ, {"MODULAR_OVERLAP_SHARED_EXPERT": "0"}):
        inline = _stage_expert_parallel_moe(mock_accelerator)
    assert '"mo.sequence"' not in inline
    assert graph != inline


@pytest.mark.parametrize(
    "raw, default, expected",
    [
        (None, True, True),
        (None, False, False),
        ("0", True, False),
        ("0", False, False),
        ("1", True, True),
        ("1", False, True),
    ],
)
def test_the_overlap_knob_parses_0_and_1_the_same_way(
    monkeypatch: pytest.MonkeyPatch,
    raw: str | None,
    default: bool,
    expected: bool,
) -> None:
    """Unset keeps the caller's default; ``0`` and ``1`` override it anywhere.

    The variable has two rules in the tree today -- the legacy expert-parallel
    forward keeps its own -- but every reader this branch touches goes through
    this predicate, so there ``0`` and ``1`` mean the same thing whatever the
    layer's default is, and its two defaults are the two layouts' shipped
    schedules: on for the expert-parallel layers, off for Mistral Large 4's.
    """
    monkeypatch.delenv("MODULAR_OVERLAP_SHARED_EXPERT", raising=False)
    if raw is not None:
        monkeypatch.setenv("MODULAR_OVERLAP_SHARED_EXPERT", raw)
    assert _shared_expert_overlap(default=default) is expected


def test_the_overlap_knob_reads_every_other_value_as_on() -> None:
    """A value that is not ``0`` means on, as it always has for every model.

    The rule predates this predicate: the expert-parallel forward ran the
    shared expert on a side stream unless the variable read exactly ``0``. So
    ``true``, the empty string and a stray number keep meaning on, whatever
    the layer's own default is, and Mistral Large 4 is the only layout whose
    unset behaviour differs from the expert-parallel layers'.
    """
    for raw in ("true", "", "2", "yes"):
        with patch.dict(os.environ, {"MODULAR_OVERLAP_SHARED_EXPERT": raw}):
            assert _shared_expert_overlap(default=True)
            assert _shared_expert_overlap(default=False)
