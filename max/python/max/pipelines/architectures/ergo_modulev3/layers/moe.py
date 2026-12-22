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
"""Ergo's MLPs: the dense MLP and the MoE with W4A8 routed experts.

Under tensor parallelism each device holds a run of whole routed experts and
runs them over every token; their float32 partial sums are all-reduced. The
dense MLP and the shared expert are column- then row-parallel.
"""

from __future__ import annotations

from dataclasses import dataclass

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers import quant_ops
from max.nn.common_layers.linear import ColumnParallelLinear, RowParallelLinear
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.quant_tensor import MXFP4Tensor
from max.nn.kernels import moe_create_indices, moe_sigmoid_gemv_router
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, NamedMapping, Partial
from max.tensor.sharding.action import PerShard

from ..model_config import ErgoConfig
from .norm import ErgoRMSNorm, expert_norm_combine

# One float8_e8m0fnu scale per this many values along K, in the packed E2M1
# weights and in their MXFP8 activations alike.
MXFP4_BLOCK = 32


def relu2(x: Tensor) -> Tensor:
    """``relu(x) ** 2``, rounded to ``x``'s dtype."""
    x = F.relu(x)
    return x * x


def replicated(x: Tensor) -> Tensor:
    """Returns ``x`` whole on every device, reducing a partial sum."""
    return F.transfer_to(x, DeviceMapping.replicated(x.mesh))


class ErgoMLP(Module[[Tensor], Tensor]):
    """The dense relu² MLP of the leading layers; returns a partial sum."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(
            hidden_size, intermediate_size, bias=False
        )
        self.down = RowParallelLinear(
            intermediate_size, hidden_size, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        """Applies the MLP to ``[T, hidden]`` bfloat16 tokens."""
        return self.down(relu2(self.up(x)))


def _routed(
    x: Tensor,
    ids: Tensor,
    weights: Tensor,
    up: Tensor,
    up_scale: Tensor,
    down: Tensor,
    down_scale: Tensor,
    norm_weight: Tensor,
    first: int,
    eps: float,
) -> Tensor:
    """Sums each token's slots routed to the experts held on this device.

    Each grouped matmul quantizes its input rows to MXFP8 and runs W4A8
    against the packed experts; the first reads each slot's token row from
    ``x`` through the slot order. Each slot's down output is RMS-normed with
    its expert's float32 scale and rounded to bfloat16, then weighted by its
    bfloat16 routing weight in ``weights``.

    Returns:
        Float32 ``[T, hidden]``. Slots routed to another device's experts
        add zero.
    """
    n = int(up.shape[0])
    topk = int(ids.shape[1])
    slots = ids.reshape([-1])
    is_local = (slots >= first) & (slots < first + n)
    local = F.where(is_local, slots - first, n).cast(DType.int32)
    # Nonlocal slots form a trailing group that no matmul covers, so the
    # restore order still has an entry for them.
    order, starts, restore, expert_ids, _, offsets = moe_create_indices(
        local, n + 1, needs_scales_offset=True
    )
    starts, expert_ids, offsets = starts[: n + 1], expert_ids[:n], offsets[:n]

    def grouped(
        h: Tensor,
        weight: Tensor,
        scale: Tensor,
        indices: Tensor | None = None,
    ) -> Tensor:
        return quant_ops.grouped_matmul(
            h,
            MXFP4Tensor(weight=weight, weight_scale=scale),
            starts,
            expert_ids,
            None,
            scales_offset=offsets,
            indices=indices,
            indices_divisor=topk,
        )

    out = grouped(relu2(grouped(x, up, up_scale, order)), down, down_scale)
    return expert_norm_combine(out, norm_weight, restore, local, weights, eps)


class ExpertOutputNorm(Module[[], None]):
    """The routed experts' float32 output-norm scales, one row per expert."""

    def __init__(self, n_experts: int, hidden_size: int) -> None:
        super().__init__()
        self.weight = Tensor.ones([n_experts, hidden_size], dtype=DType.float32)


@dataclass
class MoEBranch:
    """The MoE's output before the shared expert's norm joins the routed sum.

    The residual join takes both, so that one kernel runs the shared
    expert's norm and the branch's post-norm.
    """

    routed: Tensor
    """The routed experts' replicated float32 sum."""
    shared: Tensor
    """The shared expert's replicated bfloat16 output."""
    shared_weight: Tensor
    """The float32 weight of the shared expert's output norm."""


class ErgoMoE(Module[[Tensor], MoEBranch]):
    """Sigmoid top-k routed experts plus one shared expert.

    The routed experts are MXFP4, ``[E, N, K / 2]`` packed E2M1 with
    ``[E, N, K / 32]`` E8M0 scales, and run W4A8. Each expert's output is
    RMS-normed with its own float32 scale before its routing weight applies.
    The shared expert is a bfloat16 relu² MLP followed by its own RMSNorm.
    """

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        inter = config.moe_intermediate_size
        shared = config.shared_intermediate_size
        n_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.eps = config.rms_norm_eps

        # Stored [in, out].
        self.gate_kernel = Tensor.zeros([hidden, n_experts])
        self.router_bias = Tensor.zeros([n_experts], dtype=DType.float32)

        self.up_proj = Tensor.zeros(
            [n_experts, inter, hidden // 2], dtype=DType.uint8
        )
        self.up_proj_scale = Tensor.zeros(
            [n_experts, inter, hidden // MXFP4_BLOCK],
            dtype=DType.float8_e8m0fnu,
        )
        self.down_proj = Tensor.zeros(
            [n_experts, hidden, inter // 2], dtype=DType.uint8
        )
        self.down_proj_scale = Tensor.zeros(
            [n_experts, hidden, inter // MXFP4_BLOCK],
            dtype=DType.float8_e8m0fnu,
        )
        self.expert_output_norm = ExpertOutputNorm(n_experts, hidden)
        mesh = self.up_proj.mesh
        whole_experts = NamedMapping(mesh, (TP, None, None))
        self.up_proj = self.up_proj.to(whole_experts)
        self.up_proj_scale = self.up_proj_scale.to(whole_experts)
        self.down_proj = self.down_proj.to(whole_experts)
        self.down_proj_scale = self.down_proj_scale.to(whole_experts)
        norm = self.expert_output_norm
        norm.weight = norm.weight.to(NamedMapping(mesh, (TP, None)))

        # Stored [in, out]: up is split by columns, down by rows.
        self.shared_up_proj = Tensor.zeros([hidden, shared]).to(
            NamedMapping(mesh, (None, TP))
        )
        self.shared_down_proj = Tensor.zeros([shared, hidden]).to(
            NamedMapping(mesh, (TP, None))
        )
        self.shared_expert_output_norm = ErgoRMSNorm(hidden, self.eps)

    def forward(self, x: Tensor) -> MoEBranch:
        """Applies the MoE to ``[T, hidden]`` bfloat16 tokens.

        Returns:
            The routed sum and the shared expert's output, each whole on
            every device, not a partial sum as :class:`ErgoMLP` returns: the
            shared expert's norm needs the reduced sum.
        """
        ids, weights = moe_sigmoid_gemv_router(
            x,
            self.gate_kernel.T,
            self.router_bias,
            self.top_k,
            norm_weights=True,
            routed_scaling_factor=self.routed_scaling_factor,
            scores_dtype=DType.float32,
        )
        # The reference rounds the routing weights to bfloat16.
        weights = weights.cast(DType.bfloat16)

        mesh = self.up_proj.mesh
        local = int(self.up_proj.shape[0]) // mesh.num_devices
        routed = F.call_on_mesh(
            _routed, mesh, out_specs=DeviceMapping(mesh, (Partial(),))
        )(
            x,
            ids,
            weights,
            self.up_proj,
            self.up_proj_scale,
            self.down_proj,
            self.down_proj_scale,
            self.expert_output_norm.weight,
            PerShard(range(0, int(self.up_proj.shape[0]), local)),
            self.eps,
        )
        shared = replicated(
            relu2(x @ self.shared_up_proj) @ self.shared_down_proj
        )
        return MoEBranch(
            replicated(routed), shared, self.shared_expert_output_norm.weight
        )
