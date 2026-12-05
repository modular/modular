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

"""Checks for the MoE layers that bind a checkpoint's whole expert stacks."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from max import functional as F
from max.dtype import DType
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.quant_tensor import FP8BlockTensor, NVFP4Tensor
from max.nn.common_layers.stacked_quant_moe import (
    StackedExperts,
    StackedQuantizedMoE,
)
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor, default_device
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded

_HIDDEN_DIM = 256
_MOE_DIM = 128
_NUM_EXPERTS = 4
_SEQ_LEN = 4


def _layer(quant_config: QuantConfig | None = None) -> StackedQuantizedMoE:
    return StackedQuantizedMoE(
        hidden_dim=_HIDDEN_DIM,
        num_experts=_NUM_EXPERTS,
        num_experts_per_token=2,
        moe_dim=_MOE_DIM,
        quant_config=quant_config,
    )


def test_stacked_bf16_binds_one_weight_per_projection(
    mock_accelerator: MagicMock,
) -> None:
    with F.lazy():
        layer = _layer().to(mock_accelerator())
        names = {name for name, _ in layer.parameters}
        assert names == {
            "gate.gate_score.weight",
            "experts.gate_up_proj",
            "experts.down_proj",
        }
        gate_up = layer.gate_up_proj[0]
        assert isinstance(gate_up, Tensor)
        assert list(gate_up.shape) == [
            _NUM_EXPERTS,
            2 * _MOE_DIM,
            _HIDDEN_DIM,
        ]


def test_stacked_nvfp4_takes_the_checkpoint_names_and_gate_scales(
    mock_accelerator: MagicMock, nvfp4_quant_config: QuantConfig
) -> None:
    """The fused gate/up stack keeps (gate, up) scales; the layer reads the
    gate's, one per expert."""
    with F.lazy():
        layer = _layer(nvfp4_quant_config).to(mock_accelerator())
        names = {name for name, _ in layer.parameters}
        assert names == {"gate.gate_score.weight"} | {
            f"experts.{proj}.{leaf}"
            for proj in ("gate_up_proj", "down_proj")
            for leaf in (
                "weight",
                "weight_scale",
                "weight_scale_2",
                "input_scale",
            )
        }
        stack = layer.experts.gate_up_proj
        assert isinstance(stack, NVFP4Tensor)
        assert list(stack.weight_scale_2.shape) == [_NUM_EXPERTS, 2]
        gate_up, down = layer.gate_up_proj[0], layer.down_proj[0]
        assert isinstance(gate_up, NVFP4Tensor)
        assert isinstance(down, NVFP4Tensor)
        assert list(gate_up.weight_scale_2.shape) == [_NUM_EXPERTS]
        assert list(down.input_scale.shape) == [_NUM_EXPERTS]


def test_stacked_nvfp4_forward(
    mock_accelerator: MagicMock,
    nvfp4_quant_config: QuantConfig,
    sm100_arch: None,
) -> None:
    device = mock_accelerator()
    # Built under the device, as a model builds it.
    with F.lazy(), default_device(device):
        layer = _layer(nvfp4_quant_config)
        x = Tensor.zeros(
            [_SEQ_LEN, _HIDDEN_DIM], dtype=DType.bfloat16, device=device
        )
        out = layer(x)
        assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]


def _experts(
    quant_config: QuantConfig | None,
    device: DeviceMapping | None = None,
    scale_storage_dtype: DType | None = None,
) -> StackedExperts:
    return StackedExperts(
        _NUM_EXPERTS,
        _HIDDEN_DIM,
        _MOE_DIM,
        quant_config,
        device,
        scale_storage_dtype=scale_storage_dtype,
    )


def test_stacked_fp8_declares_the_checkpoint_layout(
    mock_accelerator: MagicMock, fp8_quant_config: QuantConfig
) -> None:
    """One data stack and one scale grid per expert. A checkpoint that stores
    bfloat16 scales is read as it is; the matmul gets them as float32."""
    with F.lazy():
        experts = _experts(fp8_quant_config).to(mock_accelerator())
        declared = {
            name: (list(weight.shape), weight.dtype)
            for name, weight in experts.parameters
        }
        assert declared == {
            "gate_up_proj.weight": (
                [_NUM_EXPERTS, 2 * _MOE_DIM, _HIDDEN_DIM],
                DType.float8_e4m3fn,
            ),
            "gate_up_proj.weight_scale_inv": (
                [_NUM_EXPERTS, 2 * _MOE_DIM // 128, _HIDDEN_DIM // 128],
                DType.float32,
            ),
            "down_proj.weight": (
                [_NUM_EXPERTS, _HIDDEN_DIM, _MOE_DIM],
                DType.float8_e4m3fn,
            ),
            "down_proj.weight_scale_inv": (
                [_NUM_EXPERTS, _HIDDEN_DIM // 128, _MOE_DIM // 128],
                DType.float32,
            ),
        }

        stored = _experts(
            fp8_quant_config, scale_storage_dtype=DType.bfloat16
        ).to(mock_accelerator())
        scales = {
            name: weight.dtype
            for name, weight in stored.parameters
            if name.endswith("weight_scale_inv")
        }
        assert set(scales.values()) == {DType.bfloat16}
        for read in (stored.gate_up(), stored.down()):
            assert isinstance(read, FP8BlockTensor)
            assert read.weight_scale_inv.dtype == DType.float32


def test_stacked_fp8_forward(
    mock_accelerator: MagicMock, fp8_quant_config: QuantConfig
) -> None:
    """The stacks reach the block-scaled grouped matmul."""
    device = mock_accelerator()
    with F.lazy(), default_device(device):
        layer = _layer(fp8_quant_config)
        x = Tensor.zeros(
            [_SEQ_LEN, _HIDDEN_DIM], dtype=DType.bfloat16, device=device
        )
        out = layer(x)
        assert list(out.shape) == [_SEQ_LEN, _HIDDEN_DIM]


def test_stacked_experts_refuse_what_would_pair_the_wrong_scales(
    mock_accelerator: MagicMock,
    fp8_quant_config: QuantConfig,
    nvfp4_quant_config: QuantConfig,
) -> None:
    """A split of a stack's width would pair a device's rows with the wrong
    scale rows, and a storage dtype means nothing off block-scaled FP8."""
    devices = (mock_accelerator(0), mock_accelerator(1))
    mesh = DeviceMesh(devices, (len(devices),), (TP,))
    with pytest.raises(ValueError, match="expert axis"):
        _experts(fp8_quant_config, DeviceMapping(mesh, (Sharded(axis=1),)))
    for quant_config in (None, nvfp4_quant_config):
        with pytest.raises(ValueError, match="block-scaled FP8"):
            _experts(quant_config, scale_storage_dtype=DType.bfloat16)
