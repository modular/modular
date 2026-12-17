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
"""Mistral Large 4 transformer block (ModuleV3)."""

from __future__ import annotations

from typing import Any

from max import functional as F
from max.nn import Module
from max.nn.common_layers import quant_ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.quant_tensor import (
    FP8BlockActivation,
    FP8BlockTensor,
)
from max.nn.ep import EPBuffers
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import KVCacheParams
from max.nn.legacy.quant_config import QuantConfig
from max.nn.norm import RMSNorm
from max.nn.parallelism import ParallelismMode
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, NamedMapping, Partial

from ..config import MistralLarge4Config
from .add_norm_quant import (
    add_rms_norm_quantize_fp8_block,
    fuses_add_norm_quant,
)
from .mlp import MistralLarge4MLP
from .moe import (
    MistralLarge4ExpertParallelMoE,
    MistralLarge4MoE,
    MistralLarge4TensorParallelMoE,
)
from .sparse_mla import (
    MistralLarge4SparseMLA,
    tensor_parallel_sparse_mla,
)


def residual_allreduce(
    mode: ParallelismMode, config: MistralLarge4Config, partial: Tensor
) -> Tensor:
    """Completes a ``TP_TP`` block's partial sum without adding the residual.

    The all-reduce :func:`post_attention` runs before its add, for a block
    whose add moves into the fused norm after it.
    """
    assert mode is ParallelismMode.TP_TP, mode
    return F.allreduce_sum(partial, mesh_axis=attention_tp_axis(partial.mesh))


def _normed_query_input(
    x: Tensor, norm: RMSNorm, weight: object
) -> tuple[Tensor, FP8BlockActivation | None]:
    """Returns the attention input norm, and its FP8 quantized form if fused.

    The norm's only other readers are BF16, so the FP8 quantize ``wq`` needs
    can ride the norm in one launch
    (:func:`~max.nn.common_layers.quant_ops.rms_norm_quantize_fp8_block`);
    a BF16 ``wq`` needs no quantize and keeps the norm on its own.

    Only a plain :class:`~max.nn.norm.RMSNorm` fuses: the fused op hardcodes
    ``weight_offset=0`` and ``multiply_before_cast=False``, while a
    ``GemmaRMSNorm`` sets those in an overridden ``forward``, so fusing one
    would compute a different normalization with no error.

    Args:
        x: ``[tokens, hidden]`` the previous layer produced.
        norm: The block's input norm.
        weight: ``wq``'s weight, which sets the quantize's block size.

    Returns:
        The normalized row, and the quantized activation when it was fused.
    """
    if isinstance(weight, FP8BlockTensor) and type(norm) is RMSNorm:
        return quant_ops.rms_norm_quantize_fp8_block(
            x, weight, norm.weight, norm.eps
        )
    return norm(x), None


def _parallelism_mode(config: MistralLarge4Config) -> ParallelismMode:
    """Resolves the layer's parallelism strategy from the config.

    Mistral Large 4's 128 NVFP4 experts fit on one device or split over the
    ranks two ways: the FFN width of every expert (``TP_TP``), or whole experts
    per rank beside TP attention (``TP_EP``). Only an ``ep_config`` with more
    than one device selects the latter; a multi-device export without an
    ``ep_size`` lands on ``TP_TP``. Attention is never data parallel: the
    decoder declares no ``supports_data_parallel``, so the pipeline refuses
    ``data_parallel_degree > 1`` before it builds the decoder.
    """
    if len(config.devices) > 1 and config.ep_config is not None:
        return ParallelismMode.TP_EP
    return ParallelismMode.TP_TP


def _shards_dense_ffn(
    mode: ParallelismMode, use_allreduce: bool | None
) -> bool:
    """Whether the dense layer-0 FFN may be tensor-parallel sharded.

    ``w2`` is row parallel, so its output is a partial sum: the split is legal
    only where every rank holds every token -- under ``TP_TP``, or under TP
    attention beside EP's allreduce backend. Under EP's reduce-scatter backend
    each rank holds a disjoint row subset, so nothing later completes the sum.

    Args:
        mode: The layer's parallelism strategy.
        use_allreduce: The EP backend's allreduce setting, when EP is on.

    Returns:
        Whether the dense FFN's projections split along the tensor-parallel
        axis.
    """
    if mode is ParallelismMode.TP_TP:
        return True
    return mode is ParallelismMode.TP_EP and use_allreduce is True


class MistralLarge4TransformerBlock(
    Module[..., tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None]]
):
    """Sparse MLA, MoE or dense MLP, and the two RMSNorms around them.

    Differs from the DeepSeek-V3.2 block in that attention takes the row
    positions (SSMax) and can read another layer's latent, so ``forward``
    threads those through and returns the latent a later reader may reuse.
    """

    self_attn: MistralLarge4SparseMLA
    mlp: (
        MistralLarge4MoE
        | MistralLarge4TensorParallelMoE
        | MistralLarge4ExpertParallelMoE
        | MistralLarge4MLP
    )

    def __init__(
        self,
        *,
        config: MistralLarge4Config,
        layer_idx: int,
        hidden_size: int,
        num_attention_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        kv_lora_rank: int,
        v_head_dim: int,
        attention_scale: float,
        rms_norm_eps: float,
        kv_params: KVCacheParams,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        owns_indexer: bool,
        owns_kv: bool,
        is_moe: bool,
        moe_intermediate_size: int,
        dense_intermediate_size: int,
        num_experts: int,
        num_experts_per_token: int,
        attention_quant_config: QuantConfig,
        expert_quant_config: QuantConfig,
        graph_mode: str,
        buffer_size: int,
        rope_interleaved: bool = True,
        ep_config: EPConfig | None = None,
        index_norm_eps: float = 1e-6,
        row_invariant_decode: bool = False,
        fused_add_norm_quant: bool = False,
    ) -> None:
        """Builds one layer from the resolved schedule.

        Args:
            config: The model config, read for the parallelism strategy the
                residual collectives follow.
            layer_idx: This layer's index.
            hidden_size: Width of the hidden state.
            num_attention_heads: Query heads.
            qk_nope_head_dim: Content dims per head; this layer's own width,
                128 on a NoPE layer.
            qk_rope_head_dim: Rope dims per head; 0 on a NoPE layer.
            kv_lora_rank: Latent width.
            v_head_dim: Value dims per head.
            attention_scale: The explicit softmax scale.
            rms_norm_eps: Epsilon of the block's two norms.
            kv_params: The MLA cache leaf this layer's group uses.
            index_n_heads: Index heads.
            index_head_dim: Width of an index head.
            index_topk: Keys the indexer keeps.
            owns_indexer: Whether this layer runs its own indexer.
            owns_kv: Whether this layer owns its latent cache rows.
            is_moe: Whether the layer is sparse (MoE) rather than dense.
            moe_intermediate_size: Expert hidden width.
            dense_intermediate_size: Dense FFN hidden width.
            num_experts: Routed experts.
            num_experts_per_token: Experts a token takes.
            attention_quant_config: FP8 block config for ``wq``/``wo``/``wq_b``.
            expert_quant_config: NVFP4 config for the routed experts.
            graph_mode: ``"prefill"``, ``"decode"`` or ``"auto"``.
            buffer_size: Dense prefill buffer size the sparse plan ignores.
            rope_interleaved: Whether both ropes are GPT-J interleaved.
            ep_config: The expert-parallel configuration, when EP is on.
            index_norm_eps: Epsilon of the indexer's two LayerNorms.
            row_invariant_decode: Whether the decode step takes the DSpark
                verify's kernels; see
                :func:`~..config.row_invariant_decode_blocker`.
            fused_add_norm_quant: Whether a ``TP_TP`` block runs its attention
                residual add in the post-attention norm; see
                :attr:`fused_add_norm_quant`. The expert-parallel layouts
                ignore it.

        Raises:
            ValueError: If ``fused_add_norm_quant`` is set on a ``TP_TP``
                block whose norm or FFN input projection the fused op does not
                fit.
        """
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.mode = _parallelism_mode(config)
        num_devices = len(config.devices)
        self.self_attn = MistralLarge4SparseMLA(
            num_attention_heads=num_attention_heads,
            hidden_size=hidden_size,
            layer_idx=layer_idx,
            kv_params=kv_params,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            kv_lora_rank=kv_lora_rank,
            v_head_dim=v_head_dim,
            scale=attention_scale,
            graph_mode=graph_mode,
            buffer_size=buffer_size,
            quant_config=attention_quant_config,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            owns_indexer=owns_indexer,
            owns_kv=owns_kv,
            rope_interleaved=rope_interleaved,
            norm_eps=rms_norm_eps,
            index_norm_eps=index_norm_eps,
            row_invariant_decode=row_invariant_decode,
            deterministic=config.deterministic,
        )
        tensor_parallel_sparse_mla(self.self_attn)
        self.mlp: (
            MistralLarge4MoE
            | MistralLarge4TensorParallelMoE
            | MistralLarge4ExpertParallelMoE
            | MistralLarge4MLP
        )
        if is_moe:
            if ep_config is not None:
                self.mlp = MistralLarge4ExpertParallelMoE(
                    hidden_dim=hidden_size,
                    num_experts=num_experts,
                    num_experts_per_token=num_experts_per_token,
                    moe_dim=moe_intermediate_size,
                    expert_quant_config=expert_quant_config,
                    shared_expert_quant_config=attention_quant_config,
                    ep_config=ep_config,
                )
            elif num_devices == 1:
                self.mlp = MistralLarge4MoE(
                    hidden_dim=hidden_size,
                    num_experts=num_experts,
                    num_experts_per_token=num_experts_per_token,
                    moe_dim=moe_intermediate_size,
                    expert_quant_config=expert_quant_config,
                    shared_expert_quant_config=attention_quant_config,
                )
            else:
                self.mlp = MistralLarge4TensorParallelMoE(
                    hidden_dim=hidden_size,
                    num_experts=num_experts,
                    num_experts_per_token=num_experts_per_token,
                    moe_dim=moe_intermediate_size,
                    expert_quant_config=expert_quant_config,
                    shared_expert_quant_config=attention_quant_config,
                    graph_mode=graph_mode,
                )
        else:
            dense = MistralLarge4MLP(
                hidden_size,
                dense_intermediate_size,
                quant_config=attention_quant_config,
            )
            # Layer 0's FFN is the only dense one, so it is the only place a
            # TP split shows up outside attention.
            if _shards_dense_ffn(
                self.mode,
                None
                if self.config.ep_config is None
                else self.config.ep_config.use_allreduce,
            ):
                # Gate and up shard on their output axis, down on its input
                # axis, which is the head-in/out mirror of the attention
                # projections' TP split.
                for gate_or_up in (dense.w1, dense.w3):
                    gate_or_up.weight = gate_or_up.weight.to(
                        NamedMapping(gate_or_up.weight.mesh, (TP, None))
                    )
                dense.w2.weight = dense.w2.weight.to(
                    NamedMapping(dense.w2.weight.mesh, (None, TP))
                )
            self.mlp = dense
        self.input_layernorm = RMSNorm(dim=hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            dim=hidden_size, eps=rms_norm_eps
        )
        self.graph_mode = graph_mode
        self.buffer_size = buffer_size
        self.fused_add_norm_quant = (
            fused_add_norm_quant and self.mode is ParallelismMode.TP_TP
        )
        """Whether the attention residual add runs in the post-attention norm,
        fused with the norm and the FP8 quantize of the FFN's input projection
        (:func:`~.add_norm_quant.add_rms_norm_quantize_fp8_block`): the shared
        expert's, or layer 0's dense FFN's.

        The MLP residual add stays where it is: its all-reduce absorbs it as an
        epilogue, so the next block's input norm reads one tensor."""
        if self.fused_add_norm_quant and not fuses_add_norm_quant(
            self.post_attention_layernorm, self._ffn_input_weight()
        ):
            raise ValueError(
                f"layer {layer_idx} cannot fuse its attention residual add into"
                " its post-attention norm: that needs a plain RMSNorm over a"
                " 6144-wide stream and an FP8 block FFN input projection with"
                " 128-column blocks"
            )

    def _ffn_input_weight(self) -> object:
        """Returns the FP8 weight of the FFN's input projection."""
        if isinstance(self.mlp, MistralLarge4MLP):
            return self.mlp.w1.weight
        assert not isinstance(self.mlp, MistralLarge4ExpertParallelMoE)
        return self.mlp.shared_experts.w1.weight

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        indexer_k_collection: PagedCacheValues | None,
        freqs_cis: Tensor,
        positions: Tensor,
        input_row_offsets: Tensor,
        layer_idx: Tensor,
        indexer_layer_idx: Tensor,
        quant_config: Any,
        prev_topk_indices: Tensor | None = None,
        reuse_prev_topk: bool = False,
        shared_kv: tuple[Tensor, Tensor] | None = None,
        ep: EPBuffers | None = None,
        *,
        mla_prefill_metadata: tuple[Tensor, Tensor, Tensor] | None = None,
        ssmax_log_positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None]:
        """Returns the block output, its top-k selection and its latent.

        Args:
            x: ``[tokens, hidden]`` input activations.
            kv_collection: This layer's MLA cache leaf.
            indexer_k_collection: The indexer key cache, or ``None`` when the
                layer carries the previous full layer's selection forward.
            freqs_cis: The rotary table.
            positions: ``[tokens]`` absolute 0-based positions.
            input_row_offsets: ``[batch + 1]`` ragged row offsets.
            layer_idx: This layer's slot in its MLA leaf.
            indexer_layer_idx: This layer's slot in the indexer cache.
            quant_config: FP8 block config the indexer scores with.
            prev_topk_indices: The most recent full layer's selection.
            reuse_prev_topk: Whether to carry ``prev_topk_indices`` forward.
            shared_kv: The source layer's ``(projection, norm_gamma)`` when this
                layer reads another layer's cache rows.
            ep: The exchange's buffers, when EP is on.
            mla_prefill_metadata: The prefill plan, built once for the batch.
            ssmax_log_positions: The rows' SSMax logs, built once for the
                batch; ``None`` derives them from ``positions`` in the layer.
        """
        residual = x
        norm_x, query_activation = _normed_query_input(
            x, self.input_layernorm, self.self_attn.wq.weight
        )
        attn_out, topk_indices, carried = self.self_attn(
            norm_x,
            kv_collection,
            indexer_k_collection,
            freqs_cis,
            positions,
            layer_idx,
            indexer_layer_idx,
            input_row_offsets,
            quant_config,
            prev_topk_indices,
            reuse_prev_topk,
            shared_kv,
            query_activation=query_activation,
            mla_prefill_metadata=mla_prefill_metadata,
            ssmax_log_positions=ssmax_log_positions,
        )
        if self.fused_add_norm_quant:
            ffn_weight = self._ffn_input_weight()
            assert isinstance(ffn_weight, FP8BlockTensor)
            assert not isinstance(self.mlp, MistralLarge4ExpertParallelMoE)
            hidden_states, norm_h, ffn_activation = (
                add_rms_norm_quantize_fp8_block(
                    residual,
                    residual_allreduce(self.mode, self.config, attn_out),
                    self.post_attention_layernorm,
                    ffn_weight,
                )
            )
            mlp_out = self.mlp(norm_h, ffn_activation)
        else:
            hidden_states = post_attention(
                self.mode, self.config, residual, attn_out
            )
            norm_h = self.post_attention_layernorm(hidden_states)
            if isinstance(self.mlp, MistralLarge4ExpertParallelMoE):
                mlp_out = self.mlp(norm_h, ep=ep)
            else:
                mlp_out = self.mlp(norm_h)
        return (
            post_mlp(self.mode, self.config, hidden_states, mlp_out),
            topk_indices,
            carried,
        )


def attention_tp_axis(mesh: DeviceMesh) -> int:
    """Returns the mesh axis attention is tensor-parallel over.

    It is the ``tp`` axis when the mesh has one, or the only axis of a
    one-axis mesh.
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
    after the reduction.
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
    config: MistralLarge4Config,
    x: Tensor,
    attn_out: Tensor,
) -> Tensor:
    """Residual connection and collective after attention.

    The collectives run over the attention TP axis (:func:`attention_tp_axis`).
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
        case _:
            raise ValueError(f"Unsupported parallelism mode: {mode}")


def post_mlp(
    mode: ParallelismMode,
    config: MistralLarge4Config,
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
            # resolves it, with the shared expert summed before this
            # collective.
            mlp_out = F.allreduce_sum(
                mlp_out, mesh_axis=attention_tp_axis(h.mesh)
            )
            return h + mlp_out
        case _:
            raise ValueError(f"Unsupported parallelism mode: {mode}")
