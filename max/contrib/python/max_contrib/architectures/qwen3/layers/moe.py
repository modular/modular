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
"""Qwen3 mixture of experts: the checkpoint's router over tensor-parallel
experts.

Qwen3 scores every expert with a softmax over the full expert set, keeps the
top-k, then renormalizes those k weights to sum to one. The gate reads the
checkpoint's own ``mlp.gate.gate_score`` projection, as the legacy graph did.
"""

from __future__ import annotations

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.common_layers import quant_ops
from max.nn.common_layers.moe import MoEGate
from max.nn.common_layers.quant_linear import QuantizedMLP
from max.nn.common_layers.quant_moe import TensorParallelMoE
from max.nn.common_layers.quant_tensor import QuantAwareTensor
from max.nn.quant_config import QuantConfig
from max.nn.sequential import ModuleList
from max.tensor import Tensor, default_device, default_dtype, defaults


class Qwen3Router(MoEGate):
    """Softmax top-k routing, renormalized over the chosen experts."""

    def forward(self, hidden_state: Tensor) -> tuple[Tensor, Tensor]:
        """Returns each token's top-k experts and their weights."""
        logits = self.gate_score(hidden_state).cast(DType.float32)
        weights, idx = F.top_k(
            F.softmax(logits, axis=-1), k=self.num_experts_per_token, axis=-1
        )
        weights = weights / (F.sum(weights, axis=-1) + 1e-20)
        return idx, weights.cast(hidden_state.dtype)


class Qwen3MoE(TensorParallelMoE):
    """The routed experts, tensor-parallel over the mesh's ``tp`` axis.

    The experts are built on the host and stacked before they reach the mesh,
    as the shipped Qwen3-VL MoE decoder does. Placing each expert's three
    projections on the mesh on its own transfers every weight separately -
    twelve thousand transfers for the 235B checkpoint - where stacking them
    first transfers each layer's experts in one collective.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_experts: int,
        num_experts_per_token: int,
        moe_dim: int,
        quant_config: QuantConfig | None,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            num_experts_per_token=num_experts_per_token,
            moe_dim=moe_dim,
            gate_cls=Qwen3Router,
            quant_config=quant_config,
        )
        # The router's projection is the one layer the FP8 checkpoints keep in
        # bfloat16, so it is rebuilt under that dtype, not the model's.
        with default_dtype(DType.bfloat16):
            self.gate = Qwen3Router(
                hidden_dim=hidden_dim,
                num_experts=num_experts,
                num_experts_per_token=num_experts_per_token,
            )

    def _init_experts(self) -> ModuleList[QuantizedMLP]:
        """Builds the experts on the host, so they reach the mesh stacked.

        ``TensorParallelMoE`` builds the experts on the default device, which
        places each of their projections on the mesh as it is built and
        transfers every weight on its own. The graph-API decoder this
        replaces built them on the host and stacked them there, so one
        collective moved a whole layer's experts.
        """
        dtype, _ = defaults()
        with default_device(CPU()), default_dtype(dtype):
            return super(TensorParallelMoE, self)._init_experts()

    @property
    def gate_up_proj(self) -> list[QuantAwareTensor]:
        """The layer's gate/up bundle, one stack for all of its experts.

        The base class concatenates each expert's gate and up before it
        stacks them, which leaves one concat per expert in the graph. The
        graph-API decoder this replaces stacked the experts' halves in one
        op, so the bundle is built the same way here.
        """
        interleaved: list[QuantAwareTensor] = []
        gates: list[QuantAwareTensor] = []
        for expert in self.experts:
            assert isinstance(expert, QuantizedMLP)
            interleaved.extend((expert.gate_proj.weight, expert.up_proj.weight))
            gates.append(expert.gate_proj.weight)

        def _combine(tensors: list[Tensor]) -> list[Tensor]:
            return self._shard_stack_tensors(
                tensors,
                axis=0,
                shard_shape=[self.num_experts, -1, tensors[0].shape[-1]],
            )

        return quant_ops.combine_quant_per_device(
            interleaved, _combine, global_scale_items=gates
        )

    @property
    def down_proj(self) -> list[QuantAwareTensor]:
        """The layer's down-projection bundle, one stack for all experts.

        The down weight keeps the checkpoint's ``[hidden, moe_dim]`` layout, as
        the core's tensor-parallel MoE does and as the graph-API decoder this
        replaces did.
        """
        down_list: list[QuantAwareTensor] = []
        for expert in self.experts:
            assert isinstance(expert, QuantizedMLP)
            down_list.append(expert.down_proj.weight)

        return quant_ops.combine_quant_per_device(
            down_list,
            lambda tensors: self._shard_stack_tensors(tensors, axis=-1),
        )
