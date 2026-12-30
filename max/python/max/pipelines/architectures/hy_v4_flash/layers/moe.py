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
"""Hy4-flash latent mixture of experts.

The router and the shared expert read the hidden state. The routed experts
run in a narrower latent space: ``routed_expert_down_proj`` takes the hidden
state into it, the experts weigh and sum there, and ``routed_expert_up_proj``
takes the sum back. The checkpoint names the two projections for their
weight shapes, so the entry is the "down" one. The block closes with a
sandwich norm over the sum of both branches.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType, TensorValue, ops
from max.nn import Linear, Module
from max.nn._graph_ops import (
    _is_sm10x_gpu,
    moe_sigmoid_gemv_router_supports,
    routed_experts_tp,
    routed_experts_tp_workspace_bytes,
)
from max.nn.common_layers import quant_ops
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.quant_tensor import FP8BlockTensor
from max.nn.common_layers.stacked_quant_moe import StackedExperts
from max.nn.kernels import (
    moe_create_indices,
    moe_finalize,
    moe_fp8_host_usage_stats,
    moe_router_group_limited,
    moe_sigmoid_gemv_router,
)
from max.nn.norm import RMSNorm
from max.tensor import Tensor, default_device, defaults
from max.tensor.sharding import DeviceMapping, NamedMapping, Partial

from ..model_config import HYV4FlashConfig
from .mlp import HYV4FlashMLP

__all__ = ["HYV4FlashMoE"]

# The routed-expert decode op sorts at most 1024 slots, 64 tokens at top-16.
_DECODE_MAX_TOKENS = 64


def _routed_decode_graph(
    x: TensorValue,
    topk_ids: TensorValue,
    w_gate_up: TensorValue,
    w_down: TensorValue,
    swiglu_limit: float,
) -> TensorValue:
    """Runs :func:`routed_experts_tp` with a scratch workspace of its own."""
    num_experts, n1, _ = (int(d) for d in w_gate_up.shape)
    top_k = int(topk_ids.shape[1])
    size = routed_experts_tp_workspace_bytes(
        _DECODE_MAX_TOKENS, num_experts=num_experts, top_k=top_k, inter=n1 // 2
    )
    workspace = ops.buffer_create(BufferType(DType.uint8, [size], x.device))
    return routed_experts_tp(
        x,
        topk_ids,
        w_gate_up,
        w_down,
        workspace,
        max_tokens=_DECODE_MAX_TOKENS,
        swiglu_limit=swiglu_limit,
    )


_routed_decode = F.functional(_routed_decode_graph)


class HYV4FlashRouter(Module[[Tensor], tuple[Tensor, Tensor]]):
    """Sigmoid router with a learned selection bias, scored in float32.

    The reference casts the hidden state and the bfloat16 gate weight to
    float32 before the matmul. Their products are exact in float32, so the
    bfloat16 matmul with a float32 accumulator gives the same logits. On
    SM100 one op computes that GEMV on tensor cores, the sigmoid, the bias
    and the top-k; elsewhere a float32-out matmul feeds the router op.
    """

    def __init__(self, config: HYV4FlashConfig) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = Tensor.zeros([self.num_experts, config.hidden_size])
        self.e_score_correction_bias = Tensor.zeros(
            [self.num_experts], dtype=DType.float32
        )

    def _fused(self, x: Tensor) -> bool:
        return (
            self.n_group == 1
            and not any(device.is_host for device in x.mesh.devices)
            and _is_sm10x_gpu()
            and moe_sigmoid_gemv_router_supports(
                self.num_experts,
                self.top_k,
                int(x.shape[1]),
                hidden_dtype=x.dtype,
                weight_dtype=self.weight.dtype,
                scores_dtype=DType.float32,
                tensor_cores=True,
            )
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the chosen experts and their scaled weights, per token."""
        if self._fused(x):
            return moe_sigmoid_gemv_router(
                x,
                self.weight,
                self.e_score_correction_bias,
                self.top_k,
                norm_weights=True,
                routed_scaling_factor=self.routed_scaling_factor,
                scores_dtype=DType.float32,
            )
        logits = F.matmul(x, self.weight.T, out_dtype=DType.float32)
        scores = F.sigmoid(logits)
        idx, weight = moe_router_group_limited(
            scores,
            self.e_score_correction_bias,
            self.num_experts,
            self.top_k,
            self.n_group,
            self.topk_group,
            True,
            self.routed_scaling_factor,
        )
        return (
            idx.rebind_mapping(scores.mapping),
            weight.rebind_mapping(scores.mapping),
        )


def _each_field(
    stack: quant_ops.QuantAwareTensor, fn: Callable[[Tensor], Tensor]
) -> quant_ops.QuantAwareTensor:
    """Applies ``fn`` to an expert stack and to its FP8 scale grid alike.

    A grid has one row and one column per 128 of the weight's, so a reshape
    or an even split by width keeps each scale with its block as long as
    every share is whole blocks, which ``apply_runtime`` checks.
    """
    if isinstance(stack, FP8BlockTensor):
        return FP8BlockTensor(
            weight=fn(stack.weight),
            weight_scale_inv=fn(stack.weight_scale_inv),
            block_size=stack.block_size,
        )
    assert isinstance(stack, Tensor)
    return fn(stack)


class HYV4FlashMoE(Module[[Tensor], Tensor]):
    """The routed and shared experts of one decoder layer.

    On several devices every device holds all routed experts at a slice of
    their intermediate width, and the block ends in one all-reduce.
    """

    def __init__(self, config: HYV4FlashConfig) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.swiglu_limit = config.swiglu_limit
        self.gate = HYV4FlashRouter(config)
        self.routed_expert_down_proj = Linear(
            config.hidden_size, config.routed_expert_hidden_size, bias=False
        )
        quant = config.quant
        _, mesh = defaults()
        # On several devices the stacks load on the host. A split of the
        # fused gate/up axis would give a device gate rows without their up
        # rows, so each device takes its rows of both halves in the graph.
        with (
            default_device(CPU())
            if mesh.num_devices > 1
            else contextlib.nullcontext()
        ):
            self.experts = StackedExperts(
                config.n_routed_experts,
                config.routed_expert_hidden_size,
                config.moe_intermediate_size,
                quant.experts if quant is not None else None,
                scale_storage_dtype=quant.scale_dtype
                if quant is not None
                else None,
            )
        self.routed_expert_up_proj = Linear(
            config.routed_expert_hidden_size, config.hidden_size, bias=False
        )
        self.shared_experts = HYV4FlashMLP(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
        )
        self.combine_output_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def shard(self) -> None:
        """Splits the shared expert by width.

        The routed experts split in :meth:`forward`, from the host stacks.
        The router, the latent projections and the norm stay replicated.
        """
        self.shared_experts.shard()

    def _routed(
        self,
        latent: Tensor,
        idx: Tensor,
        weight: Tensor,
        gate_up: quant_ops.QuantAwareTensor,
        down: quant_ops.QuantAwareTensor,
    ) -> Tensor:
        """Sums the chosen experts' outputs per token, weighted, in latent."""
        order, start, restore, expert_ids, usage = moe_create_indices(
            F.cast(F.reshape(idx, [-1]), DType.int32), self.num_experts
        )
        if isinstance(gate_up, FP8BlockTensor):
            # The FP8 grouped matmul takes the stats on the host. A copy from
            # the device would break device graph capture.
            usage = moe_fp8_host_usage_stats(
                usage, order.shape[0], expert_ids.shape[0]
            )
        permuted = F.gather(
            latent, F.cast(order // self.top_k, DType.int32), axis=0
        )
        hidden = quant_ops.grouped_matmul_silu(
            permuted,
            gate_up,
            down,
            start,
            expert_ids,
            usage,
            None,
            swiglu_limit=self.swiglu_limit,
        )
        down_out = quant_ops.grouped_matmul(
            hidden, down, start, expert_ids, usage
        )
        return moe_finalize(down_out, restore, weight, latent.dtype)

    def _routed_slice(
        self,
        latent: Tensor,
        idx: Tensor,
        weight: Tensor,
        halves: quant_ops.QuantAwareTensor,
        down: quant_ops.QuantAwareTensor,
        up_proj: Tensor,
    ) -> Tensor:
        """Returns one device's share of the routed output, in hidden.

        ``halves`` holds the device's gate and up rows, ``[experts, 2,
        moe_dim / devices, latent]``, and ``down`` the matching columns.
        Both projections back to hidden are linear, so the shares add up.
        """
        gate_up = _each_field(
            halves, lambda t: t.reshape([self.num_experts, -1, t.shape[-1]])
        )
        # routed_experts_tp takes bf16 weights and runs only on SM100, and
        # F.cond compiles both arms.
        if isinstance(gate_up, FP8BlockTensor) or not _is_sm10x_gpu():
            return self._routed(latent, idx, weight, gate_up, down) @ up_proj.T

        def decode() -> Tensor:
            # Rows come back in slot order t * top_k + k, so the finalize
            # reads them in place.
            slots = _routed_decode(
                latent,
                F.cast(idx, DType.int32),
                gate_up,
                down,
                self.swiglu_limit,
            )
            n = F.shape_to_tensor(slots.shape)[0]
            order = F.range(
                0,
                n,
                1,
                out_dim=slots.shape[0],
                dtype=DType.uint32,
                device=latent.device,
            )
            return moe_finalize(slots, order, weight, latent.dtype)

        tokens = F.shape_to_tensor(latent.shape)[0]
        (routed,) = F.cond(
            tokens <= _DECODE_MAX_TOKENS,
            [
                TensorType(
                    latent.dtype,
                    latent.shape,
                    DeviceRef.from_device(latent.device),
                )
            ],
            lambda: [decode()],
            lambda: [self._routed(latent, idx, weight, gate_up, down)],
        )
        return routed @ up_proj.T

    def forward(self, x: Tensor) -> Tensor:
        """Runs the routed and shared experts over ``x``."""
        idx, weight = self.gate(x)
        latent = self.routed_expert_down_proj(x)
        mesh = x.mesh
        if mesh.num_devices == 1:
            experts = self.experts
            routed = self.routed_expert_up_proj(
                self._routed(
                    latent, idx, weight, experts.gate_up(), experts.down()
                )
            )
            return self.combine_output_norm(routed + self.shared_experts(x))

        halves = _each_field(
            self.experts.gate_up(),
            lambda t: t.reshape([self.num_experts, 2, -1, t.shape[-1]]).to(
                NamedMapping(mesh, (None, None, TP, None))
            ),
        )
        down = _each_field(
            self.experts.down(),
            lambda t: t.to(NamedMapping(mesh, (None, None, TP))),
        )
        routed = F.call_on_mesh(
            self._routed_slice,
            mesh,
            out_specs=DeviceMapping(mesh, (Partial(),)),
        )(latent, idx, weight, halves, down, self.routed_expert_up_proj.weight)
        shared = self.shared_experts.partial(x)
        # Adding per device keeps the generic add from reducing each term:
        # one all-reduce carries both.
        total = F.call_on_mesh(F.add, mesh, out_specs=routed.mapping)(
            routed, shared
        )
        return self.combine_output_norm(F.allreduce_sum(total))
