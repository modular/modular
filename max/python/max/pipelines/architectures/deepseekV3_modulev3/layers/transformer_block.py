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
"""DeepSeek-V3 Transformer block (ModuleV3)."""

from __future__ import annotations

import enum
import functools
from collections.abc import Callable
from typing import Any

from max import functional as F
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.moe_exchange import moe_forward
from max.nn.common_layers.multi_latent_attention import (
    MLAPrefillMetadata,
)
from max.nn.common_layers.quant_linear import (
    QuantizedMLP,
    tensor_parallel_mlp,
)
from max.nn.common_layers.quant_mla import (
    QuantizedLatentAttentionWithRope,
    tensor_parallel_latent_attention_with_rope,
)
from max.nn.common_layers.quant_moe import (
    ExpertParallelMoE,
    QuantizedMoE,
    TensorParallelMoE,
)
from max.nn.ep import EPBuffers
from max.nn.norm import RMSNorm
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Partial

from ..model_config import DeepseekV3Config
from .moe_gate import DeepseekV3TopKRouter


def _get_mlp(
    config: DeepseekV3Config,
    mode: ParallelismMode,
    layer_idx: int,
) -> QuantizedMLP | QuantizedMoE:
    """Returns either an MoE or MLP module for the given layer index.

    The MoE variant is selected by the parallelism strategy: expert
    parallelism (``config.ep_config`` set) → :class:`ExpertParallelMoE`;
    multi-device tensor parallelism → :class:`TensorParallelMoE`; single
    device → :class:`QuantizedMoE`.
    """
    use_moe = (
        config.n_routed_experts is not None
        and layer_idx >= config.first_k_dense_replace
        and layer_idx % config.moe_layer_freq == 0
    )
    gate_cls = functools.partial(
        DeepseekV3TopKRouter,
        routed_scaling_factor=config.routed_scaling_factor,
        scoring_func=config.scoring_func,
        topk_method=config.topk_method,
        n_group=config.n_group,
        topk_group=config.topk_group,
        norm_topk_prob=config.norm_topk_prob,
        correction_bias_dtype=config.correction_bias_dtype,
    )
    if use_moe:
        moe_kwargs: dict[str, Any] = dict(
            hidden_dim=config.hidden_size,
            num_experts=config.n_routed_experts,
            num_experts_per_token=config.num_experts_per_tok,
            moe_dim=config.moe_intermediate_size,
            gate_cls=gate_cls,
            has_shared_experts=True,
            shared_experts_dim=config.n_shared_experts
            * config.moe_intermediate_size,
            quant_config=config.quant_config,
        )
        if config.ep_config is not None:
            return ExpertParallelMoE(**moe_kwargs, ep_config=config.ep_config)
        if (
            mode is not ParallelismMode.DP_EP
            and config.mesh is not None
            and config.mesh.num_devices > 1
        ):
            return TensorParallelMoE(**moe_kwargs)
        # Single device or pure data parallelism: replicated expert set.
        return QuantizedMoE(**moe_kwargs)
    mlp = QuantizedMLP(
        hidden_dim=config.hidden_size,
        feed_forward_length=config.intermediate_size,
        quant_config=(
            None
            if layer_idx in config.dense_mlp_layers_without_quant
            else config.quant_config
        ),
    )
    if mode == ParallelismMode.TP_TP or (
        config.ep_config is not None and config.ep_config.use_allreduce
    ):
        return tensor_parallel_mlp(mlp)
    return mlp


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


class DeepseekV3TransformerBlock(Module[..., Tensor]):
    """Stack of MLA attention, MoE/MLP, and RMSNorm for DeepSeek V3."""

    def __init__(
        self,
        config: DeepseekV3Config,
        layer_idx: int,
        attention_scale: float,
    ) -> None:
        self.config = config
        num_devices = len(config.devices)

        if num_devices <= 1:
            self.mode = ParallelismMode.TP_TP
        elif config.ep_config is not None:
            if config.data_parallel_degree == 1:
                self.mode = ParallelismMode.TP_EP
            else:
                self.mode = ParallelismMode.DP_EP
        elif config.data_parallel_degree == num_devices:
            # Pure data parallelism needs no residual collectives -- exactly
            # the DP_EP arms of the hooks below.
            self.mode = ParallelismMode.DP_EP
        else:
            self.mode = ParallelismMode.TP_TP

        self.self_attn = QuantizedLatentAttentionWithRope(
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            hidden_size=config.hidden_size,
            kv_params=config.kv_params,
            layer_idx=layer_idx,
            scale=attention_scale,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            graph_mode=config.graph_mode,
            buffer_size=config.max_batch_context_length,
            quant_config=config.quant_config,
            quantize_o_proj=config.mla_o_proj_quantized,
        )
        tensor_parallel_latent_attention_with_rope(self.self_attn)
        self.mlp = _get_mlp(config, self.mode, layer_idx)
        self.input_layernorm = RMSNorm(
            dim=config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            dim=config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        layer_idx: Tensor,
        x: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
        mla_prefill_metadata: MLAPrefillMetadata | None = None,
        ep: EPBuffers | None = None,
    ) -> Tensor:
        """Runs one decoder block over ``x``."""
        residual = x
        norm_x = self.input_layernorm(x)
        attn_out = self.self_attn(
            norm_x,
            kv_collection,
            freqs_cis,
            layer_idx,
            input_row_offsets,
            mla_prefill_metadata,
        )

        hidden_states = self._post_attention(residual, attn_out)
        norm_h = self.post_attention_layernorm(hidden_states)
        # Only data-parallel replicas route through moe_forward: the
        # tensor-parallel modes complete the feed-forward in post_mlp.
        mlp: Callable[..., Tensor] = (
            functools.partial(moe_forward, self.mlp)
            if self.mode is ParallelismMode.DP_EP
            else self.mlp
        )
        if isinstance(self.mlp, ExpertParallelMoE):
            mlp_out = mlp(norm_h, ep=ep)
        else:
            mlp_out = mlp(norm_h)
        hidden_states = self._post_mlp(hidden_states, mlp_out)
        return F.rebind(hidden_states, x.shape)

    def _post_attention(
        self,
        x: Tensor,
        attn_out: Tensor,
    ) -> Tensor:
        """Residual connection and collective after attention."""
        return post_attention(self.mode, self.config, x, attn_out)

    def _post_mlp(
        self,
        h: Tensor,
        mlp_out: Tensor,
    ) -> Tensor:
        """Collective after MoE/MLP to restore the expected hidden-state layout."""
        return post_mlp(self.mode, self.config, h, mlp_out)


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
