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
"""One Kimi K3 decoder layer (ModuleV3), batch-size-1 scope.

This file's job is ONLY the assembly order, which this model gets uniquely
wrong if copied from a plain transformer: there is no additive residual (see
``attn_residual.py``), and each layer's sublayer type (KDA vs MLA, dense MLP
vs MoE) is a config-time choice, not a runtime branch.

MLA runs one of three forms, selected by what the caller passes: padded
(no ``kv_collection``, ``[batch, seq_len, hidden]``, reshaped at the call
site to share KDA's ragged ``[total_seq_len, hidden]``), ragged over a
decompressed cache, or ragged over a compressed latent cache -- the latter
two take a ``kv_collection`` and ``input_row_offsets``, and which runs is
read off ``self.attention.kv_params``'s type (an ``MLAKVCacheParams`` means
latent) rather than threaded as a separate flag. The latent form additionally
needs ``mla_prefill_plan``/``mla_freqs_cis``, shared across every MLA layer
this step -- see ``mla_attention.py``'s ``kimi_k3_mla_prefill_plan`` and
``kimi_k3_nope_freqs_cis``.

A K3.1 gated DSA layer is an MLA layer that runs its indexer first, so
its serving form takes the indexer's own K cache
(``indexer_kv_collection``) and no decompression plan -- see
``dsa_attention.py``'s ``forward_sparse_latent_ragged``.

Under tensor parallelism both attention forms and the dense MLP return
partial sums, which ``forward`` reduces. ``KimiK3LatentMoE`` reduces
internally, so its output is used as is. Under expert parallelism,
``forward`` takes the exchange's buffers and passes them to the FFN; nothing
else in the layer changes.
"""

from __future__ import annotations

from collections.abc import Sequence

from max import functional as F
from max.dtype import DType
from max.graph import BufferValue, TensorType
from max.nn import Module, as_subgraph
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.multi_latent_attention import (
    MLAPrefillMetadata,
)
from max.nn.ep import EPBuffers
from max.nn.kv_cache import MLAKVCacheParams
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh, NamedMapping, Partial

from .attn_residual import (
    PendingAttnResStream,
    kimi_k3_attn_res_post_attention,
    kimi_k3_attn_res_pre_attention,
)
from .dsa_attention import KimiK3DSAAttention, tensor_parallel_dsa_attention
from .fused_decode_moe import (
    FusedMoEHeaps,
    FusedMoEWeights,
    fused_moe_cond,
    fused_moe_layer,
    fused_moe_layer_weights,
    fused_moe_supported,
    fused_moe_weights,
)
from .kda_attention import (
    KdaLayerCheckpoints,
    KimiK3KDAAttention,
    tensor_parallel_kda_attention,
)
from .mla_attention import KimiK3MLAAttention, tensor_parallel_mla_attention
from .mlp import KimiK3DenseMLP, tensor_parallel_dense_mlp
from .moe_latent import (
    KimiK3LatentMoE,
    expert_parallel_latent_moe,
    shared_megaffn_workspaces,
    tensor_parallel_latent_moe,
)
from .norm import KIMI_RMS_NORM_EPS


def _tp_active(mesh: DeviceMesh) -> bool:
    """Whether ``mesh`` actually shards along ``tp``.

    A mesh can span several devices for another reason, such as expert
    parallelism, and a pure-EP mesh has no ``tp`` axis at all.
    """
    return TP in mesh.axis_names and mesh.axis_size(TP) > 1


class KimiK3DecoderLayer(
    Module[..., tuple[Tensor | PendingAttnResStream, list[Tensor]]]
):
    """One decoder layer: residual mixture, attention, residual mixture, FFN."""

    def __init__(
        self,
        *,
        layer_idx: int,
        attn_res_block_size: int,
        is_kda: bool,
        is_dense: bool,
        hidden_size: int,
        attention: KimiK3KDAAttention | KimiK3MLAAttention,
        ffn: KimiK3DenseMLP | KimiK3LatentMoE,
        rms_norm_eps: float = KIMI_RMS_NORM_EPS,
        fold_pending_ffn: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_res_block_size = attn_res_block_size
        self.is_kda = is_kda
        self.is_dense = is_dense
        self.rms_norm_eps = rms_norm_eps
        self.attention = attention
        self.ffn = ffn
        # Defer the layer-end residual add to the next layer's mix op,
        # which folds it into its last candidate's load. The fold is the
        # latent MoE's -- a dense layer keeps the standalone add -- and is
        # per layer, off on the feature-tap layers, whose stream the
        # drafter reads eagerly.
        self.fold_pending_ffn = fold_pending_ffn

        self.input_layernorm_weight = Tensor.ones([hidden_size])
        self.post_attention_layernorm_weight = Tensor.ones([hidden_size])
        self.self_attention_res_proj_weight = Tensor.zeros([1, hidden_size])
        self.self_attention_res_norm_weight = Tensor.ones([hidden_size])
        self.mlp_res_proj_weight = Tensor.zeros([1, hidden_size])
        self.mlp_res_norm_weight = Tensor.ones([hidden_size])

    def forward(
        self,
        hidden_states: Tensor | PendingAttnResStream,
        block_residual: list[Tensor],
        *,
        conv_pool: Tensor | None = None,
        conv_row_id: Tensor | None = None,
        state_pool: Tensor | None = None,
        recurrent_row_id: Tensor | None = None,
        kda_checkpoints: KdaLayerCheckpoints | None = None,
        input_row_offsets: Tensor | None = None,
        ep: EPBuffers | None = None,
        kv_collection: PagedCacheValues | None = None,
        mla_prefill_plan: MLAPrefillMetadata | None = None,
        mla_freqs_cis: Tensor | None = None,
        indexer_kv_collection: PagedCacheValues | None = None,
        fused_moe_heaps: FusedMoEHeaps | None = None,
    ) -> tuple[Tensor | PendingAttnResStream, list[Tensor]]:
        """Runs the layer over the batch's tokens.

        Args:
            hidden_states: ``[total_seq_len, hidden]`` ragged (batch size 1
            at this scope, so ``total_seq_len == seq_len``), or the previous
            layer's :class:`PendingAttnResStream` when the residual add is
            folded into the next layer's mix.
            block_residual: The candidate stack entering this layer.
            conv_pool: KDA's conv-history pool, mutated in place at
            ``conv_row_id``; required when ``is_kda``.
            conv_row_id: The conv-pool row of each sequence.
            state_pool: KDA's recurrent-state pool, mutated in place at
            ``recurrent_row_id``; required when ``is_kda``.
            recurrent_row_id: The recurrent-state row of each sequence.
            kda_checkpoints: KDA's in-forward checkpoint operands, when the
            cache declares its leaves written; KDA layers only.
            input_row_offsets: The batch's ragged metadata. An MLA layer
            reads only this, and only when serving over ``kv_collection``.
            ep: The exchange's buffers when the FFN is an expert-parallel
            ``KimiK3LatentMoE``, unused otherwise.
            kv_collection: An MLA layer's paged cache handle for this batch.
            ``None`` runs the padded/parity form instead -- unused for KDA.
            mla_prefill_plan: The compressed latent cache's prefill plan,
            required with ``kv_collection`` when
            ``self.attention.kv_params`` is an ``MLAKVCacheParams``.
            mla_freqs_cis: The rotary frequencies that go with
            ``mla_prefill_plan``.
            indexer_kv_collection: A DSA layer's indexer K cache handle for
            this batch -- one cache slot per DSA layer, FP8 keys plus their
            scales.
            Required by, and only read by, a
            :class:`~.dsa_attention.KimiK3DSAAttention` layer.
            fused_moe_heaps: The fused MoE's per-device heaps; ``None`` runs the
            production chain (see ``fused_decode_moe``).
        """
        normed, prefix_sum, stack = kimi_k3_attn_res_pre_attention(
            hidden_states,
            block_residual,
            self.layer_idx,
            self.attn_res_block_size,
            self.self_attention_res_proj_weight,
            self.self_attention_res_norm_weight,
            self.input_layernorm_weight,
            self.rms_norm_eps,
        )

        if isinstance(self.attention, KimiK3KDAAttention):
            assert (
                conv_pool is not None
                and conv_row_id is not None
                and state_pool is not None
                and recurrent_row_id is not None
                and input_row_offsets is not None
            )
            attn_out = self.attention(
                normed,
                conv_pool,
                conv_row_id,
                state_pool,
                recurrent_row_id,
                input_row_offsets,
                checkpoints=kda_checkpoints,
            )
        elif kv_collection is not None:
            assert isinstance(self.attention, KimiK3MLAAttention)
            assert input_row_offsets is not None
            if isinstance(self.attention, KimiK3DSAAttention):
                # The DSA layer runs the indexer first and selects, so it
                # needs its own K cache beside the MLA latent's and no
                # decompression plan (it gathers physical rows in prefill too).
                if indexer_kv_collection is None:
                    raise ValueError(
                        "Kimi K3.1's gated DSA layers need"
                        " indexer_kv_collection: pass the cache tree's"
                        " 'indexer' leaf with the step's inputs."
                    )
                assert mla_freqs_cis is not None
                attn_out = self.attention.forward_sparse_latent_ragged(
                    normed,
                    kv_collection,
                    input_row_offsets,
                    mla_freqs_cis,
                    indexer_kv_collection,
                )
            elif isinstance(self.attention.kv_params, MLAKVCacheParams):
                assert (
                    mla_prefill_plan is not None and mla_freqs_cis is not None
                )
                attn_out = self.attention.forward_latent_ragged(
                    normed,
                    kv_collection,
                    input_row_offsets,
                    mla_prefill_plan,
                    mla_freqs_cis,
                )
            else:
                attn_out = self.attention.forward_ragged(
                    normed, kv_collection, input_row_offsets
                )
        else:
            total_seq_len = normed.shape[0]
            hidden = normed.shape[1]
            padded = F.reshape(normed, [1, total_seq_len, hidden])
            attn_out = F.reshape(
                self.attention(padded), [total_seq_len, hidden]
            )
        if (
            fused_moe_heaps is not None
            and isinstance(self.ffn, KimiK3LatentMoE)
            and ep is None
            and fused_moe_supported(self.ffn, self.rms_norm_eps)
            # The op all-reduces per-rank o_proj partials itself.
            and attn_out.is_distributed
            and isinstance(attn_out.placements[0], Partial)
        ):
            ffn_out, prefix = self._fused_moe_or_chain(
                prefix_sum, attn_out, stack, fused_moe_heaps
            )
            if self.fold_pending_ffn:
                return PendingAttnResStream(prefix, ffn_out), stack
            return prefix + ffn_out, stack
        if _tp_active(self.attention.o_proj.weight.mesh):
            attn_out = F.allreduce_sum(attn_out, mesh_axis=TP)

        normed2, prefix = kimi_k3_attn_res_post_attention(
            prefix_sum,
            attn_out,
            stack,
            self.mlp_res_proj_weight,
            self.mlp_res_norm_weight,
            self.post_attention_layernorm_weight,
            self.rms_norm_eps,
        )
        if isinstance(self.ffn, KimiK3LatentMoE):
            # Every MoE block shares one subgraph, so its per-expert weight
            # stacking compiles once rather than once per layer.
            ffn_out = as_subgraph(self.ffn, name="moe_block")(normed2, ep)
        else:
            ffn_out = self.ffn(normed2)
            if isinstance(self.ffn, KimiK3DenseMLP) and _tp_active(
                self.ffn.down_proj.weight.mesh
            ):
                ffn_out = F.allreduce_sum(ffn_out, mesh_axis=TP)
        assert isinstance(ffn_out, Tensor)
        if self.fold_pending_ffn and isinstance(self.ffn, KimiK3LatentMoE):
            return PendingAttnResStream(prefix, ffn_out), stack
        return prefix + ffn_out, stack

    def _fused_moe_or_chain(
        self,
        prefix_sum: Tensor | None,
        attn_partial: Tensor,
        stack: list[Tensor],
        heaps: FusedMoEHeaps,
    ) -> tuple[Tensor, Tensor]:
        """Returns the MoE output and the running stream.

        Runs ``kimi_k3.fused_decode_moe`` on a row count it serves and the
        production chain otherwise (see ``fused_decode_moe``).

        ``attn_partial`` is the attention output before its all-reduce.
        """
        # One subgraph per (stack depth, prefix form), shared by every MoE
        # layer as the production `moe_block` is: both branches read the
        # stacked expert weights built once in the body, and the chain branch
        # keeps the production block's single MegaFFN call site.
        assert isinstance(self.ffn, KimiK3LatentMoE)
        layer_weights = fused_moe_layer_weights(
            self.mlp_res_proj_weight,
            self.mlp_res_norm_weight,
            self.post_attention_layernorm_weight,
            self.ffn,
        )
        out = as_subgraph(_FusedMoEBlock(self), name="fused_moe_block")(
            attn_partial,
            prefix_sum,
            stack,
            layer_weights,
            heaps.heaps,
            heaps.table,
        )
        return out[0], out[1]


class _FusedMoEBlock(Module[..., tuple[Tensor, Tensor]]):
    """A layer's fused-or-chain MoE block, shared by every MoE layer.

    It holds the layer's weights under the layer's own attribute names, so
    ``as_subgraph`` reads each layer's position from their names and traces
    one body for all of them, as the production ``moe_block`` does.
    """

    def __init__(self, layer: KimiK3DecoderLayer) -> None:
        super().__init__()
        self.ffn = layer.ffn
        self.mlp_res_proj_weight = layer.mlp_res_proj_weight
        self.mlp_res_norm_weight = layer.mlp_res_norm_weight
        self.post_attention_layernorm_weight = (
            layer.post_attention_layernorm_weight
        )
        self.rms_norm_eps = layer.rms_norm_eps

    def forward(
        self,
        attn_partial: Tensor,
        prefix_sum: Tensor | None,
        stack: list[Tensor],
        layer_weights: list[Tensor],
        heaps: Tensor,
        table: Tensor,
    ) -> tuple[Tensor, Tensor]:
        assert isinstance(self.ffn, KimiK3LatentMoE)
        ffn = self.ffn
        buffers = [shard.__buffervalue__() for shard in heaps.local_shards]
        # The chain's MegaFFN workspace is minted here, outside the cond: a
        # buffer created inside a branch is allocated when the branch runs,
        # which breaks graph capture.
        with (
            ffn.shared_expert_stacks(),
            shared_megaffn_workspaces(ffn, [b.device for b in buffers]),
        ):
            return self._fused_moe_or_chain_staged(
                ffn,
                prefix_sum,
                attn_partial,
                stack,
                fused_moe_weights(layer_weights, ffn),
                buffers,
                table,
            )

    def _fused_moe_or_chain_staged(
        self,
        ffn: KimiK3LatentMoE,
        prefix_sum: Tensor | None,
        attn_partial: Tensor,
        stack: list[Tensor],
        weights: FusedMoEWeights,
        heaps: Sequence[BufferValue],
        table: Tensor,
    ) -> tuple[Tensor, Tensor]:

        def chain() -> list[Tensor]:
            attn_out = F.allreduce_sum(attn_partial, mesh_axis=TP)
            normed2, prefix = kimi_k3_attn_res_post_attention(
                prefix_sum,
                attn_out,
                stack,
                self.mlp_res_proj_weight,
                self.mlp_res_norm_weight,
                self.post_attention_layernorm_weight,
                self.rms_norm_eps,
            )
            # Inline, not the shared `moe_block` subgraph: the block reads
            # the same stacked expert weights the fused MoE branch does.
            ffn_out = ffn(normed2)
            return [ffn_out, prefix]

        def fused_moe() -> list[Tensor]:
            ffn_out, summed = fused_moe_layer(
                attn_partial, prefix_sum, stack, weights, heaps, table
            )
            return [ffn_out, summed]

        mesh = attn_partial.mesh
        types = [
            TensorType(DType.bfloat16, shard.shape, shard.device)
            for shard in attn_partial.local_shards
        ]
        replicated = NamedMapping(mesh, (None, None))
        ffn_out, prefix = fused_moe_cond(
            F.shape_to_tensor([attn_partial.shape[0]])[0],
            [(replicated, types), (replicated, types)],
            fused_moe,
            chain,
            [
                self.mlp_res_proj_weight,
                self.mlp_res_norm_weight,
                self.post_attention_layernorm_weight,
                *weights,
                # The chain's MoE weights and its merged entry weight too: a
                # weight first read or derived inside a branch is transferred
                # or rebuilt every time the branch runs.
                *(w for _, w in ffn.parameters),
                ffn.merged_entry_weight()[0],
                *stack,
                *([prefix_sum] if prefix_sum is not None else []),
            ],
        )
        return ffn_out, prefix


def tensor_parallel_decoder_layer(
    layer: KimiK3DecoderLayer, mesh: DeviceMesh
) -> KimiK3DecoderLayer:
    """Shards a decoder layer's sublayers along the ``tp`` mesh axis.

    The layer's weights must already be on ``mesh``. The norm and
    residual-mixture weights work at the full hidden width and stay
    replicated.
    """
    if isinstance(layer.attention, KimiK3KDAAttention):
        tensor_parallel_kda_attention(layer.attention, mesh)
    elif isinstance(layer.attention, KimiK3DSAAttention):
        tensor_parallel_dsa_attention(layer.attention, mesh)
    else:
        tensor_parallel_mla_attention(layer.attention, mesh)
    if isinstance(layer.ffn, KimiK3DenseMLP):
        tensor_parallel_dense_mlp(layer.ffn, mesh)
    else:
        tensor_parallel_latent_moe(layer.ffn, mesh)
    return layer


def expert_parallel_decoder_layer(
    layer: KimiK3DecoderLayer, mesh: DeviceMesh
) -> KimiK3DecoderLayer:
    """Shards a decoder layer's MoE FFN across ``mesh``, expert by expert.

    A dense layer's MLP stays replicated. Call
    :meth:`KimiK3DecoderLayer.forward` with this layer's
    ``ep`` to use the sharded experts.
    """
    if isinstance(layer.ffn, KimiK3LatentMoE):
        expert_parallel_latent_moe(layer.ffn, mesh)
    return layer
