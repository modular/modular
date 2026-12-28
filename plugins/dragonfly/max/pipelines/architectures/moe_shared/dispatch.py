# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""MoE routed-expert dispatch helpers shared across Dragonfly architectures."""

from __future__ import annotations

from typing import TypeVar

from max.dtype import DType
from max.graph import DeviceRef, TensorType, TensorValue, ops
from max.nn.legacy.moe.moe import MoE


def permute_to_expert_order(
    x: TensorValue,
    token_expert_order: TensorValue,
    *,
    num_experts_per_token: int,
) -> TensorValue:
    """Gathers ``x``'s rows into expert-contiguous order."""
    return ops.gather(
        x,
        ops.cast(
            ops.floor_div(token_expert_order, num_experts_per_token),
            DType.int32,
        ),
        axis=0,
    )


def unpermute_and_combine(
    expert_out: TensorValue,
    restore_token_order: TensorValue,
    router_weight: TensorValue,
    *,
    num_experts_per_token: int,
    hidden_dim: int,
) -> TensorValue:
    """Un-permutes expert-contiguous ``expert_out`` to token-major order and
    applies the router weights with ``moe.combine``."""
    seq_len = router_weight.shape[0]
    expert_out = ops.gather(expert_out, restore_token_order, axis=0).reshape(
        [seq_len, num_experts_per_token, hidden_dim]
    )
    return ops.custom(
        "moe.combine",
        values=[expert_out, router_weight],
        out_types=[
            TensorType(
                expert_out.dtype,
                [seq_len, hidden_dim],
                device=expert_out.device,
            ),
        ],
        device=expert_out.device,
    )[0].tensor


_MoE = TypeVar("_MoE", bound=MoE)


def build_empty_shard(
    moe: _MoE, device: DeviceRef, moe_dim: int, shared_experts_dim: int
) -> _MoE:
    """Builds one device's shard of ``moe``'s own class with no experts; the
    caller assigns the gate, norm, and expert shards."""
    sharded = moe.__class__(
        devices=[device],
        hidden_dim=moe.hidden_dim,
        num_experts=moe.num_experts,
        num_experts_per_token=moe.num_experts_per_token,
        num_logical_experts=moe.num_logical_experts,
        moe_dim=moe_dim,
        gate_cls=moe.gate_cls,
        mlp_cls=moe.mlp_cls,
        shared_mlp_cls=moe.shared_mlp_cls,
        has_shared_experts=moe.has_shared_experts,
        shared_experts_dim=shared_experts_dim,
        ep_size=moe.ep_size,
        dtype=moe.dtype,
        activation=moe.activation,
        pre_expert_norm_cls=moe.pre_expert_norm_cls,
        quant_config=moe.quant_config,
        shared_experts_dtype=moe.shared_experts_dtype,
        shared_experts_quant_config=moe.shared_experts_quant_config,
        is_sharding=True,
    )
    sharded._all_experts = moe._all_experts
    sharded.layer_idx = moe.layer_idx
    return sharded
