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
"""Kimi K3.1's gated DSA layer: K3's gated NoPE MLA over a selected top-k set.

K3.1 keeps K3's full-attention layer -- NoPE multi-latent attention with an
output gate -- and adds a lightning indexer to each one, so the layer attends
over the ``index_topk`` latent rows that indexer picks instead of over the whole
context. Everything except the selection is K3's, so this subclasses
:class:`~.mla_attention.KimiK3MLAAttention` and overrides one entry point,
:meth:`KimiK3DSAAttention.forward_sparse_latent_ragged` -- the serving form. It
is built only when the checkpoint declares ``dsa_config``, so K3's own dense
path is untouched.

Both new pieces are reused rather than rewritten: the indexer is
``deepseekV3_2_modulev3``'s, the one DeepSeek-V3.2 and GLM-5.3 serve, and the
attention call is K3's own ``mla_decode_graph`` with ``sparse_indices``.

Prefill selects too. Every step -- an 8192-token prompt as much as a decode
token -- scores with the indexer and attends its selection through the sparse
row-gather arm, which gathers each token's rows in place and so carries no
one-query-per-sequence constraint. The reference engine takes the other policy
on a pure prefill: it skips indexer scoring and runs dense MHA over the whole
context, while still writing the indexer's K cache. We select for three
reasons. The selection is the trained function, and a dense prefill is the
shortcut past it. At a 1M context it reads ``index_topk`` latent rows per query
instead of every key before it. And the reference's split keys off the main
attention's own device-side prefill/decode classification, which a host-side
branch would have to read back and which would break graph capture, whereas one
path per layer stays capture-safe. Below ``index_topk`` visible positions the
indexer selects every position, so the two policies coincide there and a
short-context logit gate is path-independent; past it they do not, so an
8k-plus prefill comparison between the engines measures that policy difference
on top of any defect -- compare decode steps, where both engines select.
"""

from __future__ import annotations

import logging
import os

from max import functional as F
from max.driver import CPU, accelerator_architecture_name, accelerator_count
from max.dtype import DType
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.context_parallel import (
    combine_partial_attention,
    dcp_group_heads,
    dcp_ranks,
    dcp_view,
    split_selection,
    to_dcp_mesh,
)
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.multi_latent_attention import MLAPrefillMetadata
from max.nn.kernels import mla_decode_graph, mla_decode_graph_cp
from max.nn.kv_cache import KVCacheParams, MLAKVCacheParams
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh, NamedMapping

from ...deepseekV3_2_modulev3.layers.indexer import Indexer
from ...deepseekV3_2_modulev3.layers.sparse_mla import (
    _sparse_prefill_head_count_supported,
)
from ...deepseekV3_2_modulev3.model_config import sparse_selection_width
from .mla_attention import (
    _FUSED_MLA_GATE_ARCH,
    _KIMI_QKV_A_LAYERNORM_EPS,
    KimiK3MLAAttention,
    _folds_output_gate,
    _require_mla_cache_field,
    tensor_parallel_mla_attention,
)

_FOLDS_CP_OUTPUT_GATE = (
    os.environ.get("MAX_KIMI_K3_FOLD_CP_OUTPUT_GATE", "1") != "0"
)
"""Whether the DCP merge applies the layer's output gate.

On by default, where the target and the merge kernel support it: the fold is
one launch per layer saved, and the decode step it lands in is the one place
it shows up. ``MAX_KIMI_K3_FOLD_CP_OUTPUT_GATE=0`` opts out.
"""

logger = logging.getLogger(__name__)

_SAID_WHY_THE_GATE_FOLD_FELL_BACK = False
"""Whether this process has already reported a gate fold that did not arm."""


def _say_why_the_gate_fold_fell_back() -> None:
    """Reports, once per process, why the DCP merge is not folding the gate.

    The fold is on by default, and a process whose accelerator is not the
    validated target runs the gate's own ``sigmoid`` pass instead, the launch
    the fold was meant to remove. Say so once, with what the process saw, so
    the box's log answers what the trace shows.
    """
    global _SAID_WHY_THE_GATE_FOLD_FELL_BACK
    if _SAID_WHY_THE_GATE_FOLD_FELL_BACK:
        return
    _SAID_WHY_THE_GATE_FOLD_FELL_BACK = True
    seen = (
        accelerator_architecture_name()
        if accelerator_count() > 0
        else "no accelerator"
    )
    logger.warning(
        "MAX_KIMI_K3_FOLD_CP_OUTPUT_GATE asks the DCP merge to apply the"
        " output gate, but it cannot arm: the fold is enabled on %s only and"
        " this process sees %s. Every layer runs the gate's own sigmoid pass"
        " instead.",
        _FUSED_MLA_GATE_ARCH,
        seen,
    )


class KimiK3DSAAttention(KimiK3MLAAttention):
    """One K3.1 detected-sparse-attention layer: K3's gated NoPE MLA, sparse.

    The projections and the output gate are :class:`KimiK3MLAAttention`'s; the
    indexer and the sparse attention call are this class's, in
    :meth:`forward_sparse_latent_ragged`.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        kv_params: KVCacheParams | None = None,
        layer_idx: int = 0,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        index_rope_dim: int,
        indexer_quant_config: QuantConfig | None,
        dcp_size: int = 1,
        dcp_interleave: int = 1,
        dcp_q_replicate: bool = True,
        deterministic: bool = True,
    ) -> None:
        """Builds the gated DSA layer.

        The first ten arguments are :class:`KimiK3MLAAttention`'s and are
        forwarded to it unchanged; see that class for their meaning. The last
        four are the indexer's, from the parsed ``dsa_config`` block.

        Args:
            hidden_size: ``config.hidden_size`` -- the MLA input width, and
                also the width the indexer reads.
            num_heads: ``config.num_attention_heads``, 96 here and global:
                the fused input projection carries every head's gate rows.
            qk_nope_head_dim: ``config.qk_nope_head_dim``, the un-encoded
                query/key width per head.
            qk_rope_head_dim: ``config.qk_rope_head_dim``, the width of the
                MQA-shared slice this model caches unrotated.
            v_head_dim: ``config.v_head_dim``.
            q_lora_rank: ``config.q_lora_rank``, the latent the indexer's
                query also reads.
            kv_lora_rank: ``config.kv_lora_rank``, the latent width of the
                compressed key/value.
            kv_params: This layer's MLA cache leaf. Required: the sparse op
                gathers physical rows of it, and its sparse dispatch fields
                size the split-K count every step passes to the kernel.
            layer_idx: This layer's position among the full-attention layers,
                which is also its slot in the indexer's K cache because every
                full-attention layer here runs an indexer.
            index_n_heads: ``dsa_config.index_num_heads`` -- 32 here, the
                indexer's own head count, unrelated to the MLA head count.
            index_head_dim: ``dsa_config.index_head_dim`` -- 128, and the
                indexer's quantization block, so one FP8 scale per token.
            index_topk: ``dsa_config.index_topk`` -- the rows each query
                attends to, 2048 here.
            index_rope_dim: ``dsa_config.index_rope_dim``, the indexer's
                rotated width (0 for this checkpoint, which the config parse
                enforces).
            indexer_quant_config: The language model's :class:`QuantConfig`,
                or ``None`` when the build has no quantized weights -- a bf16
                checkpoint, or an expert-parallel build. Either way the
                indexer dynamically quantizes its own query and keys to FP8 in
                128-element blocks; the config only decides whether its
                weights are FP8 too.
            dcp_size: Decode context-parallel group size: attention ranks
                that split each request's cache positions (1 = off). Every
                rank of a group then attends all its replica's heads over
                its own share of the keys and the partial results merge by
                their log-sum-exp. See
                :meth:`~.dsa_attention.KimiK3DSAAttention.forward_sparse_latent_ragged`.
            dcp_interleave: Consecutive positions a rank owns before the next
                rank's turn: 1 stripes tokens, the page size stripes whole
                pages.
            dcp_q_replicate: Whether every rank computes all its group's
                query heads itself. Only ``True`` is implemented -- see
                :meth:`_check_dcp`.
            deterministic: Whether the indexer's selection returns the same
                rows in the same columns on every launch. ``False`` lets
                greedy decode vary run to run.

        Raises:
            ValueError: If the layer has no cache parameters to serve over, or
                if ``kv_params`` describes a dense MLA cache (its sparse
                dispatch fields unset), or if a DCP layer's cache does not
                shard positions the way this layer attends them.
            NotImplementedError: If the MLA head count is one the sparse MLA
                *prefill* kernel binds -- see :meth:`_reject_prefill_arm` -- or
                if DCP asks for the one query layout this layer does not
                build.
        """
        super().__init__(
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            kv_params=kv_params,
            layer_idx=layer_idx,
        )
        if kv_params is None:
            raise ValueError(
                "Kimi K3.1's gated DSA layer serves only over a paged latent"
                " cache and an indexer K cache, so it needs kv_params."
            )
        if not isinstance(kv_params, MLAKVCacheParams):
            raise ValueError(
                "Kimi K3.1's gated DSA layer needs an MLA latent cache; got"
                f" {type(kv_params).__name__}."
            )
        self.index_topk = index_topk
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim

        # The sparse attention op reads physical rows, so the MLA leaf's
        # dispatch key has to be the sparse one: it is what sizes the split-K
        # partition count this layer passes to the kernel every step.
        index_stride = sparse_selection_width(kv_params, index_topk)
        if (
            kv_params.sparse_indices_stride != index_stride
            or not kv_params.resolved_sparse_physical_indices
        ):
            raise ValueError(
                "Kimi K3.1's MLA cache is not keyed for sparse attention:"
                f" sparse_indices_stride is {kv_params.sparse_indices_stride}"
                f" (expected {index_stride}) and sparse_physical_indices is"
                f" {kv_params.sparse_physical_indices}. Build it with"
                " `sparse_indices_stride=sparse_selection_width(...)` and"
                " `sparse_physical_indices=True`, as DeepSeek-V3.2's sparse"
                " config does."
            )
        self._reject_prefill_arm(kv_params)
        self._check_dcp(kv_params, dcp_size, dcp_interleave, dcp_q_replicate)

        self.indexer = Indexer(
            dim=hidden_size,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            qk_rope_head_dim=index_rope_dim,
            index_topk=index_topk,
            q_lora_rank=q_lora_rank,
            quant_config=indexer_quant_config,
            # K3.1 rounds the head-count-scaled scoring weights back into the
            # projection dtype; DeepSeek-V3.2 and GLM-5.x keep that product
            # in float32.
            index_weights_in_projection_dtype=True,
            # Under DCP each rank stores the indexer keys of the positions it
            # owns and scores only those, then the group merges the top-k.
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
            deterministic=deterministic,
        )

    def _check_dcp(
        self,
        kv_params: KVCacheParams,
        dcp_size: int,
        dcp_interleave: int,
        dcp_q_replicate: bool,
    ) -> None:
        """Records this layer's decode context-parallel geometry, or refuses it.

        The layer and its cache must agree about the split: a rank that
        attends only its own positions while the cache stores every position
        would silently attend each key ``dcp_size`` times over in the wrong
        slots, so the leaf's own ``context_parallel`` is checked against what
        the layer was built with rather than trusted to match.

        Raises:
            ValueError: If the degree is not positive, if the cache does not
                shard positions by the same degree and interleave, or if the
                interleave does not divide the cache's page size.
            NotImplementedError: If DCP asks for a gathered (not replicated)
                query, which this layer does not build.
        """
        if dcp_size < 1:
            raise ValueError(f"dcp_size must be positive (got {dcp_size}).")
        self.dcp_size = dcp_size
        self.dcp_interleave = dcp_interleave
        self.dcp_q_replicate = dcp_q_replicate
        if dcp_size == 1:
            return
        if not dcp_q_replicate:
            raise NotImplementedError(
                "Kimi K3.1's gated DSA layer builds the replicated-query"
                " decode context-parallel path only (dcp_q_replicate=True):"
                " a gathered query needs the absorbed latent query the"
                " non-replicated arm forms, which this layer does not build."
            )
        leaf = kv_params.context_parallel
        if leaf is None or (
            leaf.degree != dcp_size or leaf.interleave != dcp_interleave
        ):
            raise ValueError(
                "Kimi K3.1's gated DSA layer attends its own positions when"
                f" dcp_size={dcp_size} with interleave {dcp_interleave}, but"
                f" its MLA cache leaf carries context_parallel={leaf}. Build"
                " the cache tree with the same DCP degree and interleave."
            )
        if kv_params.page_size % dcp_interleave:
            raise ValueError(
                f"dcp_interleave={dcp_interleave} must divide the MLA cache's"
                f" page size ({kv_params.page_size}): a logical page then"
                " lands in one physical page on every rank."
            )

    def _reject_prefill_arm(self, kv_params: KVCacheParams) -> None:
        """Refuses a head count that would route prefill to the combined op.

        This layer builds the sparse *decode* op for every step, and the AMD
        sparse rows arm behind it serves a multi-row step by gathering each
        token's rows (see the module docstring). The combined prefill/decode
        op would be the alternative, and its sparse prefill arm only binds
        64 or 128 heads, or 8, 16 or 32 over a BF16 or FP8 cache, per rank.
        No degree K3.1 can be sharded to lands in that set -- 96 heads is
        96, 48, 24, 12 or 6 per rank at TP1-TP16 -- so the choice cannot
        arise at K3.1's shapes, and this guard exists only so a future head
        count that *would* want the combined op fails by name instead of
        sitting on an untested arm.

        Raises:
            NotImplementedError: If the MLA head count is one the sparse
                prefill kernel binds.
        """
        if _sparse_prefill_head_count_supported(
            self.num_heads, kv_params.dtype
        ):
            raise NotImplementedError(
                "Kimi K3.1's gated DSA layer builds the sparse decode op for"
                f" every step, but {self.num_heads} query heads is a count the"
                " sparse MLA prefill kernel binds, so the combined"
                " prefill/decode op would be the wanted path. Add that arm"
                " before serving this head count."
            )

    def forward(self, x: Tensor) -> Tensor:
        """Unsupported: DSA needs the paged caches to select keys.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Kimi K3.1's gated DSA layer has no padded/parity form: the"
            " indexer selects cache rows, so it needs"
            " forward_sparse_latent_ragged's paged MLA and indexer caches."
        )

    def forward_ragged(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
    ) -> Tensor:
        """Unsupported: the decompressed cache has no sparse path.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Kimi K3.1's gated DSA layer serves over the compressed latent"
            " cache only (forward_sparse_latent_ragged): the sparse attention op"
            " gathers latent rows, which the decompressed per-head cache does"
            " not hold."
        )

    def forward_latent_ragged(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        prefill_plan: MLAPrefillMetadata,
        freqs_cis: Tensor,
    ) -> Tensor:
        """Unsupported: the dense latent form would skip the selection.

        A DSA layer's own serving entry point is
        :meth:`forward_sparse_latent_ragged`; this override exists so a caller
        that reaches for the dense form fails here instead of silently
        attending the whole context.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Kimi K3.1's gated DSA layer serves through"
            " forward_sparse_latent_ragged: the dense latent form attends every"
            " key and would skip the indexer's selection."
        )

    def forward_sparse_latent_ragged(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
        indexer_kv_collection: PagedCacheValues,
    ) -> Tensor:
        """Runs the indexer, then K3's latent attention over its selection.

        Args:
            x: ``[total_seq_len, hidden]`` ragged layer input -- also the
                indexer's key and scoring-weight source.
            kv_collection: The MLA latent cache handle for this batch
                (``n_kv_heads`` 1, ``head_dim`` ``kv_lora_rank +
                qk_rope_head_dim``).
            input_row_offsets: ``[batch_size + 1]`` exclusive prefix sums.
            freqs_cis: The identity rotation -- see
                :func:`~.mla_attention.kimi_k3_nope_freqs_cis`.
            indexer_kv_collection: This layer's indexer K cache handle: FP8
                keys ``index_head_dim`` wide, one fp32 scale per token.

        Returns:
            ``[total_seq_len, hidden]``.
        """
        assert self.kv_params is not None  # enforced in __init__
        total_seq_len = x.shape[0]
        layer_idx = F.constant(self.layer_idx, DType.uint32, device=CPU())
        # `kv` stays UNNORMALIZED, as on K3's dense path: the kernel
        # normalizes the latent half in place in the cache after storing it.
        q_a, kv, gate_pre, fused = self.input_projections(x)
        fuse_output_gate = self._folds_cp_output_gate()

        q_lat = self.q_a_layernorm(q_a)
        # Under decode context parallelism with a replicated query, ``q_b``
        # shards by DCP group on the mesh's DCP view, where each device
        # computes its group's heads; back on the model mesh they are
        # ``Unknown`` unless one group spans TP. Without DCP the projection's
        # mesh is the model mesh, so both moves are no-ops.
        q_b_mesh = self.q_b_proj.weight.mesh
        query = to_dcp_mesh(
            self.q_b_proj(to_dcp_mesh(q_lat, q_b_mesh)), q_lat.mesh
        )
        num_heads = self.num_heads
        if self.dcp_size > 1:
            num_heads = dcp_group_heads(
                query.mesh, self.num_heads, self.dcp_size
            )
        query = F.reshape(query, [total_seq_len, num_heads, self.q_head_dim])

        # The indexer runs first -- it scores this step's keys too, which it
        # writes to its own cache -- and hands the attention the rows to read.
        # Every step takes this path, prefill included: see the module
        # docstring's "Prefill selects too" on why that is deliberate and
        # what it means for the 8k-plus logit gates.
        selection = self.indexer(
            x,
            q_lat,
            freqs_cis,
            input_row_offsets,
            indexer_kv_collection,
            layer_idx,
            kv_collection,
            MHAMaskVariant.CAUSAL_MASK,
            None,
        )

        kv_b = self.kv_b_by_head()
        nope = self.qk_nope_head_dim
        if self.dcp_size > 1:
            attn = self._dcp_attention(
                query=query,
                kv=kv,
                kv_collection=kv_collection,
                input_row_offsets=input_row_offsets,
                freqs_cis=freqs_cis,
                layer_idx=layer_idx,
                selection=selection,
                kv_b=kv_b,
                # Folded by the DCP merge on the accelerators that do; see
                # `_folds_cp_output_gate` for why the operand is the whole
                # fused projection rather than the gate's column slice of it.
                output_gate=fused if fuse_output_gate else None,
            )
            return self.gate_and_project(
                attn, gate_pre, gate_folded=fuse_output_gate
            )
        selection_width = sparse_selection_width(
            self.kv_params, self.index_topk
        )
        attn = mla_decode_graph(
            q=query,
            kv=kv,
            input_row_offsets=input_row_offsets,
            freqs_cis=F.cast(freqs_cis, query.dtype),
            kv_norm_gamma=self.kv_a_layernorm.weight,
            # `kv_b_proj`'s rows split per head: `[heads, qk_nope, rank]` for
            # decode's absorbed query and `[heads, v, rank]` for its output.
            w_uk=F.transpose(kv_b[:, :, :nope], 0, 1),
            w_uv=F.permute(kv_b[:, :, nope:], [1, 2, 0]),
            kv_params=self.kv_params,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            mask_variant=MHAMaskVariant.CAUSAL_MASK,
            scale=float(self.q_head_dim**-0.5),
            epsilon=_KIMI_QKV_A_LAYERNORM_EPS,
            v_head_dim=self.v_head_dim,
            scalar_args=_require_mla_cache_field(
                kv_collection.attention_dispatch_metadata,
                "attention_dispatch_metadata",
            ),
            num_partitions_scalar=_require_mla_cache_field(
                kv_collection.mla_num_partitions, "mla_num_partitions"
            ),
            # Physical rows: the indexer returns `block * page_size + offset`
            # into this layer's MLA cache, `-1` past a token's candidates.
            sparse_indices=selection,
            physical_indices=True,
            sparse_indices_stride=selection_width,
            # Every row carries the full selection width: slots past a token's
            # candidates are `-1` and the kernel masks them from this count,
            # which the AMD sparse arm requires to be present.
            sparse_topk_lengths=F.full(
                [query.shape[0]],
                selection_width,
                dtype=DType.int32,
                device=selection.mapping,
            ),
            # The op always passes a no-op sink; the AMD sparse arms reject
            # one unless its producer declares it inert.
            sparse_attn_sink_inert=True,
        )
        return self.gate_and_project(attn, gate_pre)

    def _folds_cp_output_gate(self) -> bool:
        """Whether the DCP merge applies this layer's output gate.

        The merge kernel's fold is target-generic; only gfx950 enables it
        because that is where it is validated and measured, as the MLA
        kernel's own gate fold is (:func:`~.mla_attention._folds_output_gate`).
        Beside it the layer runs no ``attn * sigmoid(gate)`` of its own, and
        saves that launch per layer per step -- the gate is one
        ``[total_seq_len, heads * v_head_dim]`` elementwise pass.

        The gate operand is the fused input projection itself, not the
        gate's column slice of it: the slice is a strided view, and codegen
        materializes it in a copy kernel ahead of the merge, a launch that
        cancels the sigmoid this saves. The kernel reads the projection's
        row suffix -- its last ``h * D`` columns -- so the contiguous
        operand needs no copy.

        Only decode context parallelism folds it: the merged output is the
        first point where this rank holds exactly its own heads' gate
        columns, the shape the gate operand has.

        Returns:
            Whether the DCP branch folds the gate into the merge.
        """
        if not (_FOLDS_CP_OUTPUT_GATE and self.dcp_size > 1):
            return False
        if not _folds_output_gate():
            _say_why_the_gate_fold_fell_back()
            return False
        return True

    def _dcp_attention(
        self,
        *,
        query: Tensor,
        kv: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
        layer_idx: Tensor,
        selection: Tensor,
        kv_b: Tensor,
        output_gate: Tensor | None = None,
    ) -> Tensor:
        """Attends this rank's share of the selected keys and merges the group.

        Each rank of a DCP group holds only its own positions of the latent
        cache (the fused store in the op keeps that true) and of the indexer's
        K cache (the indexer's own stores), and ``selection`` packs the rows
        this rank owns of the group-wide top-k with their count, so the split
        here is what makes the selection exact.

        The attention itself is K3's decode op with the CP latent store and,
        per head, the same ``q_nope @ w_uk`` absorption and ``w_uv``
        projection: every rank attends all of its group's heads over its own
        rows and returns partial outputs with their per-head log-sum-exp, which
        :func:`~max.nn.common_layers.context_parallel.combine_partial_attention`
        merges in one packed all-to-all. The merge leaves each rank its
        tensor-parallel heads, exactly the heads its ``o_proj`` rows cover, so
        the layer's allreduce and output gate are unchanged.

        Args:
            query: ``[total_seq_len, group heads, q_head_dim]``, this rank's
                group's heads on the model mesh.
            kv: The unnormalized latent projection, every position on every
                rank; the op stores its own.
            kv_collection: The MLA latent cache handle for this batch.
            input_row_offsets: ``[batch_size + 1]`` exclusive prefix sums.
            freqs_cis: The identity rotation.
            layer_idx: This layer's cache slot.
            selection: The merged top-k, packed: this rank's rows then their
                count.
            kv_b: ``kv_b_proj``'s rows per head, ``[heads, nope + v, rank]``,
                head-sharded on the mesh's DCP view.
            output_gate: The output gate logits the merge applies, or
                ``None``.

        Returns:
            ``[total_seq_len, group heads / dcp, v_head_dim]`` -- this rank's
            tensor-parallel heads of every token.
        """
        assert self.kv_params is not None  # enforced in __init__
        width = sparse_selection_width(self.kv_params, self.index_topk)
        rows, lengths = split_selection(selection, width)
        nope = self.qk_nope_head_dim
        # The decode op runs on the model mesh with the caches, where a
        # replicated query's weights are ``Unknown``: each device's shard is
        # its group's heads, which is what the query's own shard is too.
        out, lse = mla_decode_graph_cp(
            q=query,
            kv=kv,
            input_row_offsets=input_row_offsets,
            freqs_cis=F.cast(freqs_cis, query.dtype),
            kv_norm_gamma=self.kv_a_layernorm.weight,
            w_uk=to_dcp_mesh(F.transpose(kv_b[:, :, :nope], 0, 1), query.mesh),
            w_uv=to_dcp_mesh(
                F.permute(kv_b[:, :, nope:], [1, 2, 0]), query.mesh
            ),
            kv_params=self.kv_params,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            mask_variant=MHAMaskVariant.CAUSAL_MASK,
            scale=float(self.q_head_dim**-0.5),
            epsilon=_KIMI_QKV_A_LAYERNORM_EPS,
            v_head_dim=self.v_head_dim,
            scalar_args=_require_mla_cache_field(
                kv_collection.attention_dispatch_metadata,
                "attention_dispatch_metadata",
            ),
            sparse_indices=rows,
            sparse_lengths=lengths,
            sparse_indices_stride=width,
            # Each rank holds about 1/dcp of the selected rows; the split-K
            # grid only needs a bound, correctness comes from the lengths.
            split_len_bound=-(-self.index_topk // self.dcp_size) + 16,
            # Physical rows: a rank stores a position at its local slot, so a
            # logical position would read another position's row.
            physical_indices=True,
            dcp_size=self.dcp_size,
            dcp_interleave=self.dcp_interleave,
            dcp_rank=dcp_ranks(query.mesh, self.dcp_size),
            q_absorbed=False,
            latent_output=False,
        )
        merged = combine_partial_attention(out, lse, self.dcp_size, output_gate)
        return merged


def tensor_parallel_dsa_attention(
    layer: KimiK3DSAAttention, mesh: DeviceMesh
) -> KimiK3DSAAttention:
    """Shards a gated DSA layer's MLA weights, as TP shards K3's MLA.

    The indexer stays replicated on every attention rank, the way
    ``deepseekV3_2_modulev3``'s sparse layer shards: each rank holds every
    indexer weight, so no rank needs another's scores to compute its own
    share of the selection. Only the MLA weights move (the input
    projections, ``q_b_proj``, ``kv_b_proj`` by head, ``o_proj`` on its input
    axis), so this is :func:`tensor_parallel_mla_attention` with that
    invariant written down.

    Under decode context parallelism with a replicated query the two head
    projections shard by DCP group instead: every rank of a group computes
    all of the group's queries, so it holds the group's rows of
    ``q_b_proj`` and ``kv_b_proj`` -- replicated within the group, sharded
    across groups along the ``tp`` axis of the mesh's DCP view, the way
    DeepSeek-V3.2's ``tensor_parallel_sparse_latent_attention_with_rope``
    places them. With one group spanning TP they stay whole. The merge hands
    each rank back its tensor-parallel heads, so the gate and ``o_proj`` keep
    their ordinary TP split.
    """
    if layer.dcp_size > 1:
        view = dcp_view(mesh, layer.dcp_size)
        tensor_parallel_mla_attention(
            layer, mesh, projection_mapping=NamedMapping(view, (TP, None))
        )
        return layer
    tensor_parallel_mla_attention(layer, mesh)
    return layer
