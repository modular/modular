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

"""GPT OSS Mixture of Experts Layer."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Linear
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.moe import MoEGate
from max.nn.kernels import (
    grouped_matmul_ragged,
    moe_create_indices,
    moe_finalize,
    moe_topk_router,
)
from max.nn.module import Module
from max.nn.sequential import ModuleList
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, NamedMapping

from ..model_config import GptOssConfig


class GptOssMoEGate(MoEGate):
    """GptOss-style Gate module for MoE with bias support.

    Routing runs in the ``moe.topk.router`` op, which a backend can replace
    with its own kernel.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        num_experts_per_token: int,
    ) -> None:
        """Initializes the gate.

        Args:
            hidden_dim: The dimension of the hidden state.
            num_experts: The number of experts.
            num_experts_per_token: The number of experts per token.
        """
        # Initialize parent class
        super().__init__(
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            num_experts_per_token=num_experts_per_token,
        )

        # Override gate_score with bias-enabled Linear layer
        self.gate_score = Linear(
            in_dim=hidden_dim,
            out_dim=num_experts,
            bias=True,
        )

    def forward(self, hidden_state: Tensor) -> tuple[Tensor, Tensor]:
        """Scores each token's experts and returns the top-k picks.

        Args:
            hidden_state: The hidden state of the model.

        Returns:
            A tuple of the top-k expert indices and their weights, a softmax
            over the top-k logits.
        """
        # A softmax over all experts, renormalized over the top k, equals
        # GptOss's softmax over the top-k logits.
        return moe_topk_router(
            self.gate_score(hidden_state),
            self.num_experts_per_token,
            scoring="softmax",
            norm_weights=True,
        )


class GptOssMoE(Module[[Tensor], Tensor]):
    """GptOss-style MoE implementation with custom activation and biases.

    Under tensor parallelism every device holds all experts, each split along
    ``moe_dim``. The input must be replicated, and the output is replicated.
    """

    def __init__(self, config: GptOssConfig):
        """Args: config: The configuration for the GPT OSS Model."""
        self.config = config

        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_local_experts
        self.num_experts_per_token = config.num_experts_per_tok
        self.gate = GptOssMoEGate(
            hidden_dim=config.hidden_size,
            num_experts=config.num_local_experts,
            num_experts_per_token=config.num_experts_per_tok,
        )
        self.moe_dim = config.intermediate_size

        self.alpha = 1.702
        self.limit = config.swiglu_limit

        self._init_experts()

    def _init_experts(self) -> None:
        # Instead of creating individual MLP experts, we'll use combined weight tensors
        # This matches how the weights are stored in the checkpoint
        self.experts = ModuleList([])  # Empty list to maintain compatibility

        # Create combined weight tensors for all experts. The gate and up
        # columns interleave, so an even split of the last axis keeps each
        # gate/up pair on one device and lines it up with the rows of the down
        # projection that device holds.
        self._experts_gate_up_proj_weight = _shard(
            Tensor.zeros(
                shape=[self.num_experts, self.hidden_dim, 2 * self.moe_dim],
            ),
            (None, None, TP),
        )
        self._experts_down_proj_weight = _shard(
            Tensor.zeros(
                shape=[self.num_experts, self.moe_dim, self.hidden_dim],
            ),
            (None, TP, None),
        )
        self._experts_gate_up_proj_bias = _shard(
            Tensor.zeros(shape=[self.num_experts, 2 * self.moe_dim]),
            (None, TP),
        )
        self._experts_down_proj_bias = Tensor.zeros(
            shape=[self.num_experts, self.hidden_dim],
        )

    @property
    def gate_up_proj(self) -> Tensor:
        """The gate and up projections, stacked for the grouped matmul."""
        # Return the combined gate_up projection weights, transposed for grouped_matmul_ragged
        # grouped_matmul_ragged expects shape [num_experts, out_features, in_features]
        return self._experts_gate_up_proj_weight.transpose(1, 2)

    @property
    def down_proj(self) -> Tensor:
        """The down projection, stacked for the grouped matmul."""
        # Return the combined down projection weights, transposed for grouped_matmul_ragged
        # grouped_matmul_ragged expects shape [num_experts, out_features, in_features]
        return self._experts_down_proj_weight.transpose(1, 2)

    @property
    def gate_up_proj_bias_stacked(self) -> Tensor:
        """The gate and up projections' biases, stacked per expert."""
        # Return the combined gate_up projection biases
        return self._experts_gate_up_proj_bias

    @property
    def down_proj_bias_stacked(self) -> Tensor:
        """The down projection's biases, stacked per expert."""
        # Return the combined down projection biases
        return self._experts_down_proj_bias

    def forward(self, x: Tensor) -> Tensor:
        """Runs the routed experts over ``x``.

        Args:
            x: (seq_len, hidden_dim).

        Returns:
            (seq_len, hidden_dim)
        """
        # Get the topk experts per token and their weights
        router_idx, router_weight = self.gate(x)
        router_idx = F.reshape(
            router_idx, [-1]
        )  # (seq_len * n_expert_per_token,)

        (
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
        ) = moe_create_indices(router_idx, self.num_experts)

        permutated_states = F.gather(
            x,
            F.cast(
                token_expert_order // self.num_experts_per_token, DType.int32
            ),
            axis=0,
        )

        # Apply gate_up projection with bias
        gate_up_output = grouped_matmul_ragged(
            permutated_states,
            self.gate_up_proj,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
        )

        # Apply bias based on expert assignment
        # We need to gather the bias for each token based on which expert it was routed to
        # router_idx contains the expert assignment for each token
        expert_assignments = F.gather(router_idx, token_expert_order, axis=0)
        bias_per_token = F.gather(
            self.gate_up_proj_bias_stacked, expert_assignments, axis=0
        )
        gate_up_output += bias_per_token

        # Split the interleaved gate and up columns. A strided slice of the
        # sharded axis would gather it, but a reshape keeps it sharded.
        gate_up_pairs = gate_up_output.reshape([-1, self.moe_dim, 2])
        gate = gate_up_pairs[:, :, 0]
        up = gate_up_pairs[:, :, 1]

        # Apply clamping (NOTE: This is specific to GptOss)
        gate = F.min(gate, self.limit)
        up = up.clip(min=-self.limit, max=self.limit)

        # GptOss-style activation: gate * sigmoid(gate * alpha) * (up + 1)
        glu = gate * F.sigmoid(gate * self.alpha)
        gated_output = (up + 1.0) * glu

        # Apply down projection
        down_output = grouped_matmul_ragged(
            gated_output,
            self.down_proj,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
        )

        # The down projection is a partial sum under tensor parallelism. The
        # bias goes through its own finalize so that only the final
        # [seq_len, hidden_dim] output is all-reduced, before the bias is added.
        down_bias_per_token = F.gather(
            self.down_proj_bias_stacked, expert_assignments, axis=0
        )
        routed_out = moe_finalize(
            down_output, restore_token_order, router_weight, x.dtype
        )
        routed_out = F.transfer_to(
            routed_out, DeviceMapping.replicated(routed_out.mesh)
        )
        routed_bias = moe_finalize(
            down_bias_per_token, restore_token_order, router_weight, x.dtype
        )
        return routed_out + routed_bias


def _shard(weight: Tensor, axes: tuple[str | None, ...]) -> Tensor:
    return weight.to(NamedMapping(weight.mesh, axes))
