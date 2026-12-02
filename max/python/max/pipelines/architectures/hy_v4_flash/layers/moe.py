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

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.common_layers import quant_ops
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.stacked_quant_moe import StackedExperts
from max.nn.kernels import (
    moe_create_indices,
    moe_finalize,
    moe_router_group_limited,
)
from max.nn.norm import RMSNorm
from max.tensor import Tensor, default_device, defaults
from max.tensor.sharding import DeviceMapping, NamedMapping, Partial

from ..model_config import HYV4FlashConfig
from .mlp import HYV4FlashMLP

__all__ = ["HYV4FlashMoE"]


class HYV4FlashRouter(Module[[Tensor], tuple[Tensor, Tensor]]):
    """Sigmoid router with a learned selection bias, scored in float32.

    The reference casts the hidden state and the bfloat16 gate weight to
    float32 before the matmul. Their products are exact in float32, so the
    bfloat16 matmul with a float32 accumulator gives the same logits.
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

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the chosen experts and their scaled weights, per token."""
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
        self.latent_dim = config.routed_expert_hidden_size
        self.moe_dim = config.moe_intermediate_size
        self.gate = HYV4FlashRouter(config)
        self.routed_expert_down_proj = Linear(
            config.hidden_size, config.routed_expert_hidden_size, bias=False
        )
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
                None,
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
        halves: Tensor,
        down: Tensor,
        up_proj: Tensor,
    ) -> Tensor:
        """Returns one device's share of the routed output, in hidden.

        ``halves`` holds the device's gate and up rows, ``[experts, 2,
        moe_dim / devices, latent]``, and ``down`` the matching columns.
        Both projections back to hidden are linear, so the shares add up.
        """
        gate_up = halves.reshape([self.num_experts, -1, self.latent_dim])
        return self._routed(latent, idx, weight, gate_up, down) @ up_proj.T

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

        gate_up, down = self.experts.gate_up_proj, self.experts.down_proj
        assert isinstance(gate_up, Tensor) and isinstance(down, Tensor)
        halves = gate_up.reshape(
            [self.num_experts, 2, self.moe_dim, self.latent_dim]
        ).to(NamedMapping(mesh, (None, None, TP, None)))
        down = down.to(NamedMapping(mesh, (None, None, TP)))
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
