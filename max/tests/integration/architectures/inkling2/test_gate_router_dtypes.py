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
"""Which dtypes the Inkling 2 gate hands the fused router, tracing nothing.

The router op runs its gate GEMV on tensor cores only for a bfloat16 gate
with float32 scores. A gate widened to float32 first still routes correctly,
on the slower CUDA-core GEMV, so nothing but this check notices. Where the op
has no tensor-core GEMV the gate stays widened, as before.
"""

from __future__ import annotations

from typing import Any

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn._graph_ops import (
    _is_amd_gpu,
    _is_apple_gpu,
    moe_sigmoid_gemv_router_supports,
)
from max.pipelines.architectures.inkling2.layers import moe as moe_mod
from max.pipelines.architectures.inkling2.layers.moe import Inkling2Gate
from max.tensor import Tensor, default_device, default_dtype

HIDDEN = 64
EXPERTS = 32
TOKENS = 4


class _Routed(Exception):
    """Ends the forward once the router call is recorded."""


@pytest.mark.parametrize(
    ("stored", "tensor_cores", "expected_gate"),
    [
        (DType.bfloat16, True, DType.bfloat16),
        (DType.bfloat16, False, DType.float32),
        (DType.float32, True, DType.float32),
    ],
)
def test_gate_keeps_bfloat16_for_the_tensor_core_router(
    monkeypatch: pytest.MonkeyPatch,
    stored: DType,
    tensor_cores: bool,
    expected_gate: DType,
) -> None:
    seen: dict[str, Any] = {}

    def record(x: Tensor, gate: Tensor, bias: Tensor, **kwargs: Any) -> None:
        seen["gate"] = gate.dtype
        seen["scores"] = kwargs.get("scores_dtype")
        raise _Routed

    monkeypatch.setattr(moe_mod, "moe_sigmoid_gemv_router", record)
    monkeypatch.setattr(
        moe_mod,
        "moe_sigmoid_gemv_router_supports",
        lambda *args, **kwargs: tensor_cores,
    )
    monkeypatch.setattr(moe_mod, "_is_sm10x_gpu", lambda: True)
    with F.lazy(), default_device(CPU()), default_dtype(stored):
        gate = Inkling2Gate(
            hidden_size=HIDDEN,
            num_experts=EXPERTS,
            top_k=2,
            route_scale=1.0,
            device=DeviceRef.GPU(),
        )
        assert gate.fused
        with pytest.raises(_Routed):
            gate.forward(Tensor.zeros([TOKENS, HIDDEN], dtype=DType.bfloat16))

    assert seen == {"gate": expected_gate, "scores": DType.float32}


@pytest.mark.skipif(
    _is_amd_gpu() or _is_apple_gpu(),
    reason="the tensor-core router is NVIDIA only",
)
def test_small_gate_shape_has_a_tensor_core_router() -> None:
    assert moe_sigmoid_gemv_router_supports(
        384,
        8,
        4608,
        hidden_dtype=DType.bfloat16,
        weight_dtype=DType.bfloat16,
        scores_dtype=DType.float32,
        tensor_cores=True,
    )
