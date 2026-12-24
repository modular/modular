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
"""`QuantizedMoE` routes its FP8 experts without a host sync on SM100.

The non-expert-parallel MoE derives the FP8 grouped matmul's host usage stats
from shapes instead of copying the device-resident ones from
`moe_create_indices`. On SM100 that must give the result the host copy gives,
with no device-to-host copy enqueued, and the copy must remain elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch
from max import driver
from max import functional as F
from max.driver import Accelerator, LaunchTraceEntry
from max.driver.driver import accelerator_architecture_name
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.nn import _graph_ops as kernels
from max.nn.common_layers.quant_moe import QuantizedMoE
from max.nn.common_layers.quant_tensor import FP8BlockTensor
from max.nn.quant_config import (
    InputScaleSpec,
    QuantConfig,
    QuantFormat,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)
from max.tensor import Tensor

_E = 4
_TOP_K = 2
_HIDDEN = 256
_MOE_DIM = 128
_BLOCK = 128
# 8 tokens x top-2 = 16 routed rows; 7 tokens = 14, which is not a multiple of
# the quantize op's 4-row scale padding.
_TOKENS = [8, 7]


pytestmark = pytest.mark.skipif(
    not driver.accelerator_count()
    or not accelerator_architecture_name().startswith("sm_10"),
    reason="requires an SM100-class (Blackwell datacenter) GPU",
)


def _fp8_config() -> QuantConfig:
    return QuantConfig(
        input_scale=InputScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            origin=ScaleOrigin.DYNAMIC,
            dtype=DType.float32,
            block_size=(1, _BLOCK),
        ),
        weight_scale=WeightScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            dtype=DType.float32,
            block_size=(_BLOCK, _BLOCK),
        ),
        mlp_quantized_layers=set(),
        attn_quantized_layers=set(),
        embedding_output_dtype=None,
        format=QuantFormat.BLOCKSCALED_FP8,
    )


def _compile() -> Callable[..., Tensor]:
    with F.lazy():
        moe = QuantizedMoE(
            hidden_dim=_HIDDEN,
            num_experts=_E,
            num_experts_per_token=_TOP_K,
            moe_dim=_MOE_DIM,
            quant_config=_fp8_config(),
        )

    class _RoutedExperts(Module[..., Tensor]):
        def forward(
            self,
            x: Tensor,
            router_idx: Tensor,
            router_weight: Tensor,
            gate_up_weight: Tensor,
            gate_up_scale: Tensor,
            down_weight: Tensor,
            down_scale: Tensor,
        ) -> Tensor:
            gate_up = FP8BlockTensor(
                weight=gate_up_weight,
                weight_scale_inv=gate_up_scale,
                block_size=(_BLOCK, _BLOCK),
            )
            down = FP8BlockTensor(
                weight=down_weight,
                weight_scale_inv=down_scale,
                block_size=(_BLOCK, _BLOCK),
            )
            return moe._routed_experts(
                x, router_idx, router_weight, gate_up, down
            )

    gpu = DeviceRef.GPU()
    return _RoutedExperts().compile(
        TensorType(DType.bfloat16, ["tokens", _HIDDEN], gpu),
        TensorType(DType.int32, ["tokens", _TOP_K], gpu),
        TensorType(DType.float32, ["tokens", _TOP_K], gpu),
        TensorType(DType.float8_e4m3fn, [_E, 2 * _MOE_DIM, _HIDDEN], gpu),
        TensorType(
            DType.float32,
            [_E, 2 * _MOE_DIM // _BLOCK, _HIDDEN // _BLOCK],
            gpu,
        ),
        TensorType(DType.float8_e4m3fn, [_E, _HIDDEN, _MOE_DIM], gpu),
        TensorType(
            DType.float32,
            [_E, _HIDDEN // _BLOCK, _MOE_DIM // _BLOCK],
            gpu,
        ),
    )


@pytest.fixture(scope="session")
def compiled_models() -> tuple[Callable[..., Tensor], Callable[..., Tensor]]:
    """Compiles both SM100 and host-copy control graphs up front on CPU."""
    sm10x_model = _compile()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kernels, "_is_sm10x_gpu", lambda: False)
        control_model = _compile()
    return sm10x_model, control_model


def _stacked(
    generator: torch.Generator, n: int, k: int
) -> tuple[Tensor, Tensor]:
    weight = (torch.randn(_E, n, k, generator=generator) * 0.2).to(
        torch.float8_e4m3fn
    )
    scale = (
        torch.rand(_E, n // _BLOCK, k // _BLOCK, generator=generator) * 0.02
        + 0.005
    )
    return Tensor.from_dlpack(weight.cuda()), Tensor.from_dlpack(scale.cuda())


@pytest.mark.parametrize("tokens", _TOKENS)
def test_routed_experts_match_the_host_copy_without_a_d2h_copy(
    tokens: int,
    compiled_models: tuple[Callable[..., Tensor], Callable[..., Tensor]],
) -> None:
    sm10x_model, control_model = compiled_models
    device = Accelerator()
    generator = torch.Generator().manual_seed(5)
    gate_up_w, gate_up_s = _stacked(generator, 2 * _MOE_DIM, _HIDDEN)
    down_w, down_s = _stacked(generator, _HIDDEN, _MOE_DIM)
    x = Tensor.from_dlpack(
        torch.randn(tokens, _HIDDEN, generator=generator)
        .to(torch.bfloat16)
        .cuda()
    )
    router_idx = Tensor.from_dlpack(
        (np.arange(tokens * _TOP_K, dtype=np.int32) % _E).reshape(
            tokens, _TOP_K
        )
    ).to(device)
    router_weight = Tensor.from_dlpack(
        torch.rand(tokens, _TOP_K, generator=generator).cuda()
    )
    args = (x, router_idx, router_weight, gate_up_w, gate_up_s, down_w, down_s)

    def run(model: Callable[..., Tensor]) -> tuple[torch.Tensor, list[str]]:
        model(*args)
        with driver.launch_trace() as entries:
            out = model(*args)
            assert out.real
        d2h = [
            e.name
            for e in entries
            if e.kind == LaunchTraceEntry.OperationKind.MEMCPY
            and e.memcpy_kind == LaunchTraceEntry.MemcpyKind.DTOH
        ]
        return torch.from_dlpack(out).cpu().clone(), d2h

    got, copies = run(sm10x_model)
    assert copies == []

    # The control: without the SM100 path the stats are copied back.
    want, control_copies = run(control_model)
    assert control_copies != []
    assert torch.equal(got, want)
