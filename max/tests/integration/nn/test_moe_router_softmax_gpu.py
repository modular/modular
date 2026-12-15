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
"""The fused softmax router is the softmax and the router, bit for bit."""

from __future__ import annotations

import pytest
import torch
from max.driver import accelerator_api
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import (
    moe_router_group_limited,
    moe_router_softmax_single_group,
)
from torch.utils.dlpack import from_dlpack

N_EXPERTS = 128
TOPK = 4


def _build_graph(planted_fault: bool = False) -> Graph:
    with Graph(
        "moe_router_softmax",
        input_types=(
            TensorType(
                DType.float32,
                ["num_tokens", N_EXPERTS],
                device=DeviceRef.GPU(),
            ),
            TensorType(DType.float32, [N_EXPERTS], device=DeviceRef.GPU()),
        ),
    ) as graph:
        logits, bias = (v.tensor for v in graph.inputs)
        ids, weights = moe_router_softmax_single_group(
            logits, bias, N_EXPERTS, TOPK, True, 1.0
        )
        # A planted fault nudges the reference's logits, which the comparison
        # below must then see.
        reference = logits * 1.0001 if planted_fault else logits
        want_ids, want_weights = moe_router_group_limited(
            ops.softmax(reference),
            bias,
            n_routed_experts=N_EXPERTS,
            n_experts_per_tok=TOPK,
            n_groups=1,
            topk_group=1,
            norm_weights=True,
            routed_scaling_factor=1.0,
        )
        graph.output(ids, weights, want_ids, want_weights)
    return graph


@pytest.mark.skipif(
    accelerator_api() != "cuda",
    reason="the fused router is tested on NVIDIA GPUs only",
)
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 32, 64, 257, 1003])
@pytest.mark.parametrize("spread", [0.1, 3.0, 40.0])
@pytest.mark.parametrize("zero_bias", [True, False])
def test_fused_softmax_router_matches_softmax_then_router(
    gpu_session: InferenceSession,
    num_tokens: int,
    spread: float,
    zero_bias: bool,
) -> None:
    compiled = gpu_session.load(_build_graph())
    torch.manual_seed(num_tokens)
    logits = spread * torch.randn(num_tokens, N_EXPERTS, device="cuda")
    # A tied pair, so the lower expert wins on both paths.
    logits[:, 5] = logits[:, 77]
    bias = (
        torch.zeros(N_EXPERTS, device="cuda")
        if zero_bias
        else 0.1 * torch.randn(N_EXPERTS, device="cuda")
    )
    ids, weights, want_ids, want_weights = (
        from_dlpack(t).cpu() for t in compiled.execute(logits, bias)
    )

    assert torch.equal(ids, want_ids)
    assert torch.equal(weights, want_weights)


@pytest.mark.skipif(
    accelerator_api() != "cuda",
    reason="the fused router is tested on NVIDIA GPUs only",
)
def test_the_comparison_sees_a_planted_fault(
    gpu_session: InferenceSession,
) -> None:
    compiled = gpu_session.load(_build_graph(planted_fault=True))
    torch.manual_seed(0)
    logits = 3.0 * torch.randn(64, N_EXPERTS, device="cuda")
    bias = torch.zeros(N_EXPERTS, device="cuda")
    _, weights, _, want_weights = (
        from_dlpack(t).cpu() for t in compiled.execute(logits, bias)
    )

    assert not torch.equal(weights, want_weights)
