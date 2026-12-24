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
"""The GLM-5.3-Flash DFly2 drafter (ModuleV3).

One parallel pass over the block ``[bonus, mask x N]`` of each request,
then N serial hidden-correction and ``lm_head`` steps. The drafter has
no cache of its own: layer ``i`` reads and writes the MLA cache of the
paired target sparse-MLA layer and attends to that layer's k-pooled
selection, followed by the block. The selection arrives as logical token
positions from the verify's tap; the row builder resolves it to physical
cache rows, because the kernel's k-pool masking derives a row's valid
length from the reading token's visible count, which no anchor-made
selection plus block rows spells.
"""

from __future__ import annotations

from dataclasses import replace

from max import functional as F
from max.dtype import DType
from max.graph import Dim, DimLike
from max.nn import Linear, Module, RMSNorm
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.hyper_connection import identity_pre_mix, mhc_final_collapse
from max.nn.kernels import mla_decode_graph
from max.nn.kv_cache import KVCacheParams
from max.nn.sequential import ModuleList
from max.pipelines.lib.data_parallel import is_data_parallel
from max.pipelines.speculative.dfly import (
    AttentiveCorrection,
    DFlySupport,
    MTPFusion,
    block_sparse_rows,
    layer_slot,
    narrow_draft_config,
    on_replicas,
    refuse_unsupported_dfly_keys,
    resolve_block_rows,
)
from max.tensor import Tensor, default_dtype

from .hybrid_layout import SPARSE_ATTENTION, sparse_cache_indices
from .layers.decoder import Glm5NextDecoderLayer, write_back
from .layers.mlp import build_mlp
from .layers.sparse_mla import Glm5NextLatentAttention, nope_decode_operands
from .model_config import Glm5NextConfig

__all__ = [
    "Glm5NextDFlyAttention",
    "Glm5NextDFlyCorrection",
    "Glm5NextDFlyDrafter",
    "draft_config",
    "glm5_next_dfly_support",
]


def glm5_next_dfly_support() -> DFlySupport:
    """The ``dfly_*`` values GLM-5.3-Flash's drafter graph bakes.

    The pinned checkpoint's ``dflash_config`` block ships the fusion
    mode and the causal flag and no local window, so the declaration
    states those: the fusion runs at slot 0, the attention is causal and
    the context read has no window band. A block key the declaration
    leaves out, or one that disagrees, is refused when present.
    """
    return DFlySupport(
        mtp_fusion="slot0", attn_causal=True, context_local_window=0
    )


def draft_config(
    config: Glm5NextConfig, num_draft_tokens: int
) -> Glm5NextConfig:
    """Returns the target config narrowed to the drafter at the served width.

    The shared narrowing computes the block size and the sparse-row width
    from the ``dflash_config`` fields; this applies them to the model's
    own config. The drafter is BF16: its experts load
    unquantized, so the narrowed config carries no quant scheme.

    Args:
        config: The target's config.
        num_draft_tokens: The served number of draft tokens.

    Raises:
        ValueError: If the checkpoint carries no ``dflash_config``
            block, a checked key disagrees with what the drafter's
            graph bakes, or the served width, the bonus token plus
            ``num_draft_tokens``, passes the trained block.
    """
    dfly = config.dfly
    if dfly is None:
        raise ValueError(
            "a dfly draft needs its dflash_config block: the checkpoint"
            " ships none, so its config carries no drafter fields"
        )
    refuse_unsupported_dfly_keys(
        _dfly_checkpoint_fields(config), glm5_next_dfly_support()
    )
    plan = narrow_draft_config(
        block_size=dfly.block_size,
        target_index_topk=dfly.target_index_topk,
        num_draft_tokens=num_draft_tokens,
    )
    # Resolve the paired slots before the narrowing replaces the schedule.
    kv_layers = sparse_cache_indices(config.layer_types, dfly.target_kv_layers)
    return replace(
        config,
        quant_config=None,
        quant_scheme=None,
        num_hidden_layers=dfly.num_hidden_layers,
        # The drafter's layers are all sparse-MLA family; the target's
        # hybrid schedule does not describe them.
        layer_types=[SPARSE_ATTENTION] * dfly.num_hidden_layers,
        # The drafter is never a pipeline stage: its layers are its own.
        layer_ids=None,
        index_topk=plan.index_topk,
        dfly=replace(dfly, block_size=plan.block_size, kv_layers=kv_layers),
        dfly_draft=True,
    )


def _dfly_checkpoint_fields(config: Glm5NextConfig) -> dict[str, object]:
    """The checkpoint's checked keys, by the shared refusal's name.

    GLM's drafter checkpoint spells its block ``dflash_config``, whose
    keys carry no ``dfly_`` prefix; each key the block ships maps onto
    its shared name.
    """
    dfly = config.dfly
    assert dfly is not None
    fields: dict[str, object] = {}
    if dfly.context_local_window is not None:
        fields["context_local_window"] = dfly.context_local_window
    if dfly.mtp_fusion is not None:
        fields["mtp_fusion"] = dfly.mtp_fusion
    if dfly.causal is not None:
        fields["attn_causal"] = dfly.causal
    return fields


class Glm5NextDFlyAttention(Glm5NextLatentAttention):
    """The drafter's MLA: the target block's weights, no indexer.

    Holds the same projections as the target's sparse MLA, but the
    drafter runs no scoring pass, so it declares no indexer weights and
    takes its rows pre-built, as physical cache rows.
    """

    def __init__(self, config: Glm5NextConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx, None)
        self.index_topk = config.index_topk

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        layer_idx: Tensor,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
        rows: Tensor,
    ) -> Tensor:
        """Runs the absorbed attention over pre-built physical ``rows``.

        Args:
            x: The layer's input rows.
            kv_collection: The target's latent cache, which the drafter
                writes its own block rows into.
            layer_idx: This layer's slot in the cache.
            input_row_offsets: Offsets of each request's rows.
            freqs_cis: The target's zero rope table.
            rows: ``[batch * width, index_topk]`` physical cache rows
                from :func:`block_sparse_rows`.
        """
        return self.attend_core(
            x,
            kv_collection,
            layer_idx,
            input_row_offsets,
            freqs_cis,
            rows=rows,
            physical_indices=True,
            sparse_indices_stride=self.index_topk,
        )


class Glm5NextDFlyCorrection(AttentiveCorrection):
    """The intra-block correction: the SwiGLU term plus the attentive one.

    The SwiGLU term and the gated block read are the shared base's; the
    model supplies the attentive term's query, latent and output
    projections. The output projection starts at zero, so a fresh
    drafter corrects by the SwiGLU term alone.
    """

    def __init__(self, config: Glm5NextConfig) -> None:
        hidden = config.hidden_size
        heads = config.num_attention_heads
        dfly = config.dfly
        assert dfly is not None
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.scale = self.qk_head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps
        self.num_heads = heads
        self.hidden_size = hidden
        self.block_size = dfly.block_size
        # The gated block read's key width is the latent rank.
        self.key_width = self.kv_lora_rank
        # The cache row is padded to the kernel floor; the context
        # read slices the true latent columns back out.
        self.latent_pad = config.mla_latent_pad_to - config.kv_lora_rank
        super().__init__(
            hidden_size=hidden,
            intermediate_size=dfly.hidden_correction_intermediate_size,
            rms_norm_eps=config.rms_norm_eps,
            norm_factory=RMSNorm,
            quant_config=None,
        )
        # The attentive term's query path: q_in reads the same pair the
        # SwiGLU does, then the MLA query ladder.
        self.q_in = Linear(2 * hidden, self.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.q_b_proj = Linear(
            self.q_lora_rank, heads * self.qk_head_dim, bias=False
        )
        self.kv_b_proj = Linear(
            self.kv_lora_rank,
            heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = Linear(heads * self.v_head_dim, hidden, bias=False)
        # The block read's own latents: kv_in projects each slot's pair.
        self.kv_in = Linear(2 * hidden, self.kv_lora_rank, bias=False)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        # The gated block read: a per-head gate from the pair.
        self.block_gate = Linear(2 * hidden, heads, bias=False)
        # The trained tables ship wider than the served
        # block size; the reads stay within the served width
        # on any wider table.
        table_width = dfly.block_bias_width or self.block_size
        self.block_gate_bias = Tensor.zeros([heads, table_width])
        self.block_rel_bias = Tensor.zeros([heads, table_width])
        self.block_sink = Tensor.zeros([heads])

    def _pair(self, hidden: Tensor, embeds: Tensor) -> Tensor:
        """The normalized pair every term of the correction reads."""
        return F.concat(
            [self.hidden_norm(hidden), self.embed_norm(embeds)], axis=-1
        )

    def _w_uk(self) -> Tensor:
        """The key half of the absorbed KV projection, ``[heads, rank, nope]``."""
        return self.kv_b_proj.weight.T.reshape(
            [self.kv_lora_rank, self.num_heads, -1]
        )[..., : self.qk_nope_head_dim].transpose(0, 1)

    def _w_uv(self) -> Tensor:
        """The value half, ``[heads, v, rank]``."""
        return self.kv_b_proj.weight.T.reshape(
            [self.kv_lora_rank, self.num_heads, -1]
        )[..., self.qk_nope_head_dim :].permute([1, 2, 0])

    def _query(self, pair: Tensor) -> Tensor:
        """The attentive term's query, ``[rows, heads, qk_head_dim]``."""
        q = self.q_b_proj(self.q_a_layernorm(self.q_in(pair)))
        return q.reshape([-1, self.num_heads, self.qk_head_dim])

    def _block_latent(self, pair: Tensor) -> Tensor:
        """The block read's latent for one slot, ``[rows, kv_lora_rank]``."""
        return self.kv_a_layernorm(self.kv_in(pair))

    def _project_query(self, query: Tensor) -> Tensor:
        """Projects a query's nope half into the latent space, per head.

        An einsum ``rows,heads,rank = rows,heads,nope . heads,nope,rank``;
        a broadcast-multiply-sum because matmul does not broadcast the
        rows axis against the heads one.
        """
        w = self._w_uk().permute([0, 2, 1])  # [heads, nope, rank]
        return F.sum(query.unsqueeze(-1) * w.unsqueeze(0), axis=-2).squeeze(-2)

    def read_context_host(
        self, query: Tensor, keys: Tensor, rows: Tensor
    ) -> Tensor:
        """The context read as eager float32 math, for host graphs.

        Args:
            query: ``[rows, heads, qk_nope]`` the slots' queries.
            keys: ``[rows, index_topk, head]`` the paired layer's
                latents at the rows the selection names, pre-gathered
                by the proposer.
            rows: ``[rows, index_topk]`` physical cache rows, ``-1``
                where unused.
        """
        n = rows.shape[0]
        topk = rows.shape[1]
        # The cache row is padded to the kernel floor; slice the true
        # latent columns (the drafter attention's own form).
        keys = keys[..., : self.kv_lora_rank] if self.latent_pad else keys
        q = self._project_query(query)  # [rows, heads, rank]
        q_b = q.unsqueeze(2).broadcast_to(
            [n, self.num_heads, topk, self.kv_lora_rank]
        )
        k_b = keys.unsqueeze(1).broadcast_to(
            [n, self.num_heads, topk, self.kv_lora_rank]
        )
        logits = F.sum(q_b * k_b, axis=-1).squeeze(-1) * self.scale
        # A -1 row entry scores nothing: the gather read a real latent,
        # so mask by the row's own padding.
        pad = (rows < 0).unsqueeze(1)
        logits = F.where(
            pad,
            F.full(
                [1],
                float("-inf"),
                dtype=logits.dtype,
                device=logits.mapping,
            ),
            logits,
        )
        probs = F.softmax(logits.cast(DType.float32), axis=-1)
        # [rows, heads, rank]: each head's weighted read, an einsum
        # ``rows,heads,rank = rows,heads,topk . rows,topk,rank``.
        p_b = probs.unsqueeze(-1).broadcast_to(
            [n, self.num_heads, topk, self.kv_lora_rank]
        )
        k_b = (
            keys.cast(DType.float32)
            .unsqueeze(1)
            .broadcast_to([n, self.num_heads, topk, self.kv_lora_rank])
        )
        read = F.sum(p_b * k_b, axis=2).squeeze(2)
        # [rows, heads, v]: the value projection, an einsum
        # ``rows,heads,v = rows,heads,rank . heads,v,rank``.
        w_uv = self._w_uv().cast(DType.float32)  # [heads, v, rank]
        out = F.sum(
            read.unsqueeze(-1) * w_uv.permute([0, 2, 1]).unsqueeze(0),
            axis=-2,
        ).squeeze(-2)
        return out.reshape([n, self.num_heads * self.v_head_dim])

    def read_context_fused(
        self,
        query: Tensor,
        kv_collection: PagedCacheValues,
        kv_params: KVCacheParams,
        layer_idx: Tensor,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
        rows: Tensor,
    ) -> Tensor:
        """The context read through the fused sparse MLA decode op.

        The op also stores one latent row per query. With one query per
        request that row is the block's first uncommitted slot, which
        the next verify rewrites before any read, so the store leaves
        no live state.

        The rows carry the kernel's packed ``-1`` tail, and the AMD arm
        of the sparse decode refuses to run without each row's count, so
        the read passes the number of valid entries as its lengths.
        """
        assert kv_collection.attention_dispatch_metadata is not None
        assert kv_collection.mla_num_partitions is not None
        # The op stores a dummy row from this operand; its value is read
        # by nothing, so zeros are enough.
        dummy = F.zeros(
            [query.shape[0], self.kv_lora_rank],
            dtype=query.dtype,
            device=query.mapping,
        )
        # Each row's valid prefix: the packed rows hold no other holes.
        # ``sum`` keeps its axis, so the count lands one per row.
        lengths = F.sum((rows >= 0).cast(DType.int32), axis=1).squeeze(1)
        query, dummy, nope_inputs = nope_decode_operands(
            query, dummy, self.latent_pad
        )
        read = mla_decode_graph(
            q=query,
            kv=dummy,
            input_row_offsets=input_row_offsets,
            freqs_cis=freqs_cis.cast(query.dtype),
            kv_norm_gamma=self.kv_a_layernorm.weight,
            w_uk=self._w_uk(),
            w_uv=self._w_uv(),
            kv_params=kv_params,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            mask_variant=MHAMaskVariant.CAUSAL_MASK,
            scale=self.scale,
            epsilon=self.rms_norm_eps,
            v_head_dim=self.v_head_dim,
            scalar_args=kv_collection.attention_dispatch_metadata,
            num_partitions_scalar=kv_collection.mla_num_partitions,
            sparse_indices=rows,
            sparse_indices_stride=int(rows.shape[1]),
            sparse_topk_lengths=lengths,
            physical_indices=True,
            nope_inputs=nope_inputs,
        ).rebind_mapping(query.mapping)
        return read.reshape([-1, self.num_heads * self.v_head_dim])

    def correct_slot(
        self,
        hidden: Tensor,
        pair: Tensor,
        query: Tensor,
        context_read: Tensor,
        block_latents: Tensor,
        slot: int,
    ) -> Tensor:
        """Returns one slot's ``hidden`` with both correction terms.

        The block read gathers each request's own slots ``0 .. slot``
        out of ``block_latents``, so a multi-request batch reads its
        own latents per request.

        Args:
            hidden: ``[batch, hidden]`` the slot's hidden states.
            pair: ``[batch, 2 * hidden]`` the slot's normalized pair.
            query: ``[batch, heads, qk_head_dim]`` the attentive query
                of ``pair``.
            context_read: ``[batch, heads * v]`` the attentive context
                read of the slot's query.
            block_latents: ``[batch * (slot + 1), kv_lora_rank]`` every
                request's block latents gathered so far, request-major.
            slot: Which block slot this call corrects.
        """
        block_read = self._gated_block_read(
            self._project_query(query),
            block_latents,
            pair,
            slot,
        )
        w_uv = self._w_uv().cast(DType.float32)  # [heads, v, rank]
        block_out = (
            F.sum(
                block_read.unsqueeze(-1) * w_uv.permute([0, 2, 1]).unsqueeze(0),
                axis=-2,
            )
            .squeeze(-2)
            .reshape([-1, self.num_heads * self.v_head_dim])
        )
        attentive = self.o_proj(
            (context_read.cast(DType.float32) + block_out).cast(
                self.o_proj.weight.dtype
            )
        )
        return hidden + self(pair) + attentive


class Glm5NextDFlyDrafter(Module[..., Tensor]):
    """The DFly2 drafter: sparse-attention layers with no indexer.

    Each layer's MLP follows the drafter's own dense or MoE split.

    ``embed_tokens`` and ``lm_head`` are the target's; :meth:`propose`
    takes them. Each layer writes into the paired target sparse-MLA
    layer's cache slot and attends to that layer's captured selection
    plus the block, as physical rows. The layers run the delayed mHC
    schedule: each site collapses with the previous site's ``pre`` and
    the final stream is weighted by the last feed-forward site's.
    """

    def __init__(self, config: Glm5NextConfig) -> None:
        super().__init__()
        assert config.dfly_draft
        mla = config.mla_kv_params
        dfly = config.dfly
        assert dfly is not None
        self.page_size = mla.page_size
        self.width = dfly.block_size
        self.mask_token_id = dfly.mask_token_id
        self.kv_layers = dfly.kv_layers
        self.source_layer = dfly.source_layer
        self.index_topk = config.index_topk
        with default_dtype(DType.bfloat16):
            self.layers = ModuleList(
                Glm5NextDecoderLayer(
                    config,
                    self_attn=Glm5NextDFlyAttention(config, i),
                    mlp=build_mlp(config, i, None),
                )
                for i in range(dfly.num_hidden_layers)
            )
            self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.mtp_fusion = MTPFusion(
                hidden_size=config.hidden_size,
                rms_norm_eps=config.rms_norm_eps,
                norm_factory=RMSNorm,
            )
            self.hidden_correction = Glm5NextDFlyCorrection(config)

    def forward(
        self,
        embeds: Tensor,
        target_selections: list[Tensor],
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Returns the final-normalized ``[batch * W, hidden]`` block states.

        Args:
            embeds: ``[batch * W, hidden]`` block embeddings, slot 0 fused.
            target_selections: One ``[batch, selection_width]`` int32
                tensor of logical positions per drafter layer, as the tap
                records them. They stay separate tensors: a slice of a
                stacked ``[layers, ...]`` tensor can start off the 32-byte
                alignment the row math's vector loads assume.
            kv_collection: The target's MLA cache.
            freqs_cis: The target's zero rope table.
            input_row_offsets: ``[batch + 1]`` row offsets, W apart.
        """
        hidden_size = embeds.shape[1]
        data_parallel = embeds.is_distributed and is_data_parallel(embeds.mesh)
        if data_parallel:
            # Each replica holds its own request count, so each device sizes
            # its own rows.
            streams, pre_mix = F.call_on_mesh(
                lambda rows: self._start(rows, hidden_size),
                embeds.mesh,
                out_specs=[embeds.mapping, embeds.mapping],
            )(embeds)
        else:
            batch = target_selections[0].shape[0]
            rows_count = batch * self.width
            streams = (
                embeds.reshape([batch, self.width, hidden_size])
                .reshape([rows_count, 1, hidden_size])
                .broadcast_to([rows_count, self.hc_mult, hidden_size])
            )
            # The first collapse copies stream 0: every stream holds the
            # same broadcast embedding (vLLM's pre_mix=None site).
            pre_mix = identity_pre_mix(rows_count, self.hc_mult, streams)
        pending = None
        for i, layer in enumerate(self.layers):
            if data_parallel:
                rows = on_replicas(
                    self._block_rows, kv_collection, target_selections[i]
                )
            else:
                rows = self._block_rows(
                    kv_collection, target_selections[i], batch
                )
            streams, pending, pre_mix = layer.forward_delayed(
                streams,
                (
                    kv_collection,
                    layer_slot(self.kv_layers[i]),
                    input_row_offsets,
                    freqs_cis,
                    rows,
                ),
                None,
                pending,
                pre_mix,
            )
        assert pending is not None, "a drafter with no layers writes nothing"
        streams = write_back(streams, *pending)
        # The final collapse weights the streams by the last feed-forward
        # site's ``pre`` (vLLM: sum(pre_mix * residual), no mean).
        return self.final_norm(mhc_final_collapse(streams, pre_mix))

    def _start(
        self, embeds: Tensor, hidden_size: DimLike
    ) -> tuple[Tensor, Tensor]:
        """Returns one replica's broadcast streams and their first pre-mix."""
        rows_count = embeds.shape[0]
        streams = embeds.reshape([rows_count, 1, hidden_size]).broadcast_to(
            [rows_count, self.hc_mult, hidden_size]
        )
        return streams, identity_pre_mix(rows_count, self.hc_mult, streams)

    def _block_rows(
        self,
        kv_collection: PagedCacheValues,
        selection: Tensor,
        batch: DimLike | None = None,
    ) -> Tensor:
        """Returns the layer's ``[batch * W, index_topk]`` physical rows."""
        count = Dim(selection.shape[0] if batch is None else batch)
        return F.rebind(
            block_sparse_rows(
                resolve_block_rows(
                    selection,
                    kv_collection,
                    batch=count,
                    page_size=self.page_size,
                ),
                kv_collection,
                width=self.width,
                index_topk=self.index_topk,
                page_size=self.page_size,
            ),
            [count * self.width, self.index_topk],
        )

    @property
    def context_layer(self) -> int:
        """The paired cache slot the correction's context read uses."""
        return self.kv_layers[self.source_layer]

    @property
    def hc_mult(self) -> int:
        """The streams the drafter's mHC sites mix."""
        return self.layers[0].hc_attn.hc_mult
