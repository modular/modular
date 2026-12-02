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
# Copied from max/python/max/pipelines/architectures/deepseekV3_modulev3/layers/transformer_block.py at main 501e4d9deb4.
"""DeepSeek-V3 Transformer block (ModuleV3)."""

from __future__ import annotations

import enum

from max import functional as F
from max.nn.common_layers.mesh_axis import TP
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Partial

from ..base_config import DeepseekV3Config


class ParallelismMode(enum.Enum):
    """Parallelism strategy for a DeepseekV3 decoder layer.

    Each mode determines which attention/MoE implementations are used and which
    collective communication ops run after attention and after the MoE/MLP.
    """

    DP_EP = "dp_ep"
    """DP attention + EP MoE.  No inter-device collectives in the residual path."""

    TP_EP = "tp_ep"
    """TP attention (skip allreduce) + EP MoE.  Reduce-scatter after attention
    puts hidden states in sequence-parallel ``[S/P, H]`` form; allgather after
    MoE restores ``[S, H]``."""

    TP_TP = "tp_tp"
    """TP attention (with allreduce) + TP MoE.  Standard allreduce after MoE."""


def attention_tp_axis(mesh: DeviceMesh) -> int:
    """Returns the mesh axis attention is tensor-parallel over.

    It is the ``tp`` axis of a ``(dp, tp)`` mesh of data-parallel replicas,
    whose residual collectives run within each replica, or the only axis of
    a one-axis mesh.
    """
    if TP in mesh.axis_names:
        return mesh.axis_names.index(TP)
    if mesh.ndim != 1:
        raise ValueError(f"expected a {TP!r} axis on {mesh}")
    return 0


def residual_partial_sum(x: Tensor, attn_out: Tensor) -> Tensor:
    """Returns ``x + attn_out`` as a Partial sum of the per-device partials.

    Each device holds its partial sum of ``attn_out`` (the allreduce was
    skipped). The residual ``x`` is added on the first device of each
    tensor-parallel group only, so that it isn't counted once per device
    after the reduction. Other mesh axes (data-parallel replicas) keep
    ``x``'s placements.
    """

    def add_residual_once(
        partial_sums: list[Tensor], residuals: list[Tensor]
    ) -> list[Tensor]:
        return [
            residuals[0] + partial_sums[0],
            *partial_sums[1:],
        ]

    mesh = x.mesh
    axis = attention_tp_axis(mesh)
    placements = list(x.placements)
    placements[axis] = Partial()
    return F.call_on_mesh(
        add_residual_once,
        mesh,
        (axis,),
        out_specs=DeviceMapping(mesh, tuple(placements)),
    )(attn_out, x)


def post_attention(
    mode: ParallelismMode,
    config: DeepseekV3Config,
    x: Tensor,
    attn_out: Tensor,
) -> Tensor:
    """Residual connection and collective after attention.

    The collectives run over the attention TP axis (:func:`attention_tp_axis`),
    so on a ``(dp, tp)`` mesh each replica reduces only its own devices.
    """
    match mode:
        case ParallelismMode.TP_EP:
            assert config.ep_config is not None
            axis = attention_tp_axis(x.mesh)
            if config.ep_config.use_allreduce:
                attn_out = F.allreduce_sum(attn_out, mesh_axis=axis)
                return x + attn_out
            else:
                # Partial -> Sharded(0): real reduce-scatter collective.
                return F.reduce_scatter(
                    residual_partial_sum(x, attn_out),
                    scatter_axis=0,
                    mesh_axis=axis,
                )
        case ParallelismMode.TP_TP:
            attn_out = F.allreduce_sum(
                attn_out, mesh_axis=attention_tp_axis(x.mesh)
            )
            return x + attn_out
        case ParallelismMode.DP_EP:
            return x + attn_out
        case _:
            raise ValueError(f"Unsupported parallelism mode: {mode}")


def post_mlp(
    mode: ParallelismMode,
    config: DeepseekV3Config,
    h: Tensor,
    mlp_out: Tensor,
) -> Tensor:
    """Collective after MoE/MLP to restore the expected hidden-state layout.

    Like :func:`post_attention`, it runs over the attention TP axis.
    """
    match mode:
        case ParallelismMode.TP_EP:
            assert config.ep_config is not None
            axis = attention_tp_axis(h.mesh)
            if config.ep_config.use_allreduce:
                mlp_out = F.allreduce_sum(mlp_out, mesh_axis=axis)
                return h + mlp_out
            else:
                h = h + mlp_out
                return F.allgather(h, tensor_axis=0, mesh_axis=axis)
        case ParallelismMode.TP_TP:
            # Both the TP MoE (routed + shared) and the plain TP MLP return
            # each device's partial sum; one all-reduce after the layer
            # resolves it (matches the V2 ``nn.moe`` single-all-reduce
            # layout, where the shared expert is summed before this
            # collective).
            mlp_out = F.allreduce_sum(
                mlp_out, mesh_axis=attention_tp_axis(h.mesh)
            )
            return h + mlp_out
        case ParallelismMode.DP_EP:
            return h + mlp_out
        case _:
            raise ValueError(f"Unsupported parallelism mode: {mode}")
