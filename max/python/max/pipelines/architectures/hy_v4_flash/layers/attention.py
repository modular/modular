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
"""Gated sparse MLA with learnable sinks for Hy4-flash (ModuleV3).

Both layer types are MLA over one 576-wide latent per token. An indexed layer
has 32 heads and reads the positions its compressed indexer selects. A
sliding-window layer has 64 heads and reads the last ``sliding_window``
positions, counting its own. Each head carries a learned softmax logit that
takes probability mass and contributes no value (the kernels'
``sparse_attn_sink``), the output is gated elementwise by
``sigmoid(linear_gate(x))``, and ``o_proj`` is followed by a sandwich norm.

Only the sparse kernels run, since the dense MLA prefill takes no sink.
"""

from __future__ import annotations

import math
from typing import Protocol

from max import functional as F
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import TP
from max.nn.kernels import mla_prefill_decode_graph
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.nn.norm import RMSNorm
from max.tensor import Tensor
from max.tensor.sharding import NamedMapping

from ..model_config import DSA, HYV4FlashConfig
from ..quant import FP8BlockLinear, shard_projection
from .indexer import HYV4FlashIndexer, IndexCaches

__all__ = [
    "AttentionWidths",
    "HYV4FlashAttention",
    "window_indices",
    "window_lengths",
]


def window_indices(position: Tensor, window: int) -> Tensor:
    """Returns the ``[tokens, window]`` positions a windowed query reads.

    The window counts the query, so a query at ``p`` reads ``p - window + 1``
    through ``p``. The sparse kernels bound their scan by the first ``-1``,
    so the positions come first, oldest to newest, and ``-1`` pads the rest.
    """
    start = F.elementwise_max(position - (window - 1), 0).unsqueeze(1)
    indices = start + F.arange(
        0, window, dtype=DType.int32, device=position.mesh
    ).unsqueeze(0)
    return F.where(indices <= position.unsqueeze(1), indices, -1)


def window_lengths(
    selected: Tensor,
    row_offsets: Tensor,
    batch_idx: Tensor,
    cache_lengths: Tensor,
) -> Tensor:
    """Returns each window row's valid count, for the decode kernel.

    A decode step's kernel stops at the row's valid entries, which is why
    they come first. A step with several rows per request reads one length
    per request, so those rows keep the full width, and the kernel masks
    the `-1` suffix itself.
    """
    valid = F.sum((selected >= 0).cast(DType.int32), axis=-1).squeeze(1)
    tokens = F.rebind(
        (row_offsets[1:] - row_offsets[:-1]).cast(DType.int32),
        cache_lengths.shape,
    )
    lengths = F.where(
        F.gather(tokens, batch_idx, axis=0) == 1,
        valid,
        int(selected.shape[1]),
    )
    return lengths.rebind_mapping(selected.mapping)


class AttentionWidths(Protocol):
    """The widths :class:`HYV4FlashAttention` reads off its model's config."""

    @property
    def hidden_size(self) -> int:
        """The width of a token's hidden state."""
        ...

    @property
    def q_lora_rank(self) -> int:
        """The width of the query's low-rank projection."""
        ...

    @property
    def kv_lora_rank(self) -> int:
        """The width of a cached latent."""
        ...

    @property
    def qk_nope_head_dim(self) -> int:
        """The query and key width per head without rope."""
        ...

    @property
    def qk_head_dim(self) -> int:
        """The query and key width per head."""
        ...

    @property
    def v_head_dim(self) -> int:
        """The value width per head."""
        ...

    @property
    def cache_head_dim(self) -> int:
        """The width of a cached latent row, rope included."""
        ...

    @property
    def rms_norm_eps(self) -> float:
        """The epsilon of the block's norms."""
        ...


class HYV4FlashAttention(Module[..., tuple[Tensor, Tensor]]):
    """Gated sparse MLA with a learnable sink, over one latent leaf.

    :meth:`for_layer` builds a decoder layer's block. A caller with no indexer
    of its own builds one directly and reads the positions it selects through
    :meth:`forward_selected`.

    Args:
        config: The widths of the model the block belongs to.
        kv_params: The latent leaf the block reads and writes.
        n_heads: The block's query heads.
        indexer: The compressed indexer that selects an indexed layer's
            positions, ``None`` for a block without one.
        sink_dtype: The dtype the checkpoint stores the sinks in.
        fp8_scale_dtype: The scale dtype of the block's FP8 projections,
            ``None`` when they are bfloat16.
    """

    def __init__(
        self,
        config: AttentionWidths,
        kv_params: KVCacheParams,
        n_heads: int,
        *,
        indexer: HYV4FlashIndexer | None = None,
        sink_dtype: DType = DType.float32,
        fp8_scale_dtype: DType | None = None,
    ) -> None:
        super().__init__()
        self.indexed = indexer is not None
        self.kv_params = kv_params
        self.n_heads = n_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.cache_head_dim = config.cache_head_dim
        self.eps = config.rms_norm_eps
        self.scale = 1.0 / math.sqrt(self.qk_head_dim)

        hidden = config.hidden_size
        o_dim = self.n_heads * self.v_head_dim

        def projection(in_dim: int, out_dim: int) -> Linear | FP8BlockLinear:
            """Declares the checkpoint's FP8 projection or the bf16 one."""
            if fp8_scale_dtype is None:
                return Linear(in_dim, out_dim, bias=False)
            return FP8BlockLinear(in_dim, out_dim, fp8_scale_dtype)

        self.q_a_proj = Linear(hidden, self.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=self.eps)
        self.q_b_proj = projection(
            self.q_lora_rank, self.n_heads * self.qk_head_dim
        )
        self.kv_a_proj_with_mqa = Linear(
            hidden, self.cache_head_dim, bias=False
        )
        # The kernel applies this norm to the latent as it caches it.
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=self.eps)
        self.kv_b_proj = Linear(
            self.kv_lora_rank,
            self.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.linear_gate = projection(hidden, o_dim)
        self.o_proj = projection(o_dim, hidden)
        self.post_proj_norm = RMSNorm(hidden, eps=self.eps)
        self.learnable_sink_param = Tensor.zeros(
            [self.n_heads], dtype=sink_dtype
        )
        self.compressed_indexer = indexer

    @classmethod
    def for_layer(
        cls, config: HYV4FlashConfig, layer_idx: int
    ) -> HYV4FlashAttention:
        """Returns the attention block of decoder layer ``layer_idx``.

        The layer's type picks its latent leaf, its head count and whether
        it has an indexer, and the FP8 checkpoint which of its projections
        are FP8.
        """
        assert isinstance(config.kv_params, MultiKVCacheParams)
        indexed = config.layer_types[layer_idx] == DSA
        kv_params = config.kv_params.children[
            "dsa_latent" if indexed else "swa_latent"
        ]
        assert isinstance(kv_params, KVCacheParams)
        quant = config.quant
        return cls(
            config,
            kv_params,
            config.num_heads(layer_idx),
            indexer=HYV4FlashIndexer(config) if indexed else None,
            fp8_scale_dtype=quant.scale_dtype
            if quant is not None and layer_idx in quant.attention_layers
            else None,
        )

    def shard_heads(self) -> None:
        """Splits the heads over the mesh (tensor parallelism).

        ``q_b_proj``, ``kv_b_proj``, ``linear_gate`` and the sinks split by
        head and ``o_proj`` along its input. The down-projections, the norms
        and the indexer stay replicated: every device caches the whole latent
        and reads the whole selection.
        """
        for linear in (self.q_b_proj, self.kv_b_proj, self.linear_gate):
            shard_projection(linear, axis=0)
        shard_projection(self.o_proj, axis=1)
        self.learnable_sink_param = self.learnable_sink_param.to(
            NamedMapping(self.learnable_sink_param.mesh, (TP,))
        )

    # The absorbed kv_b_proj views, as the latent attention builds them.
    @property
    def _kv_b(self) -> Tensor:
        return self.kv_b_proj.weight.T.reshape(
            [self.kv_lora_rank, self.n_heads, -1]
        )

    @property
    def w_uk(self) -> Tensor:
        """``[heads, kv_lora_rank, qk_nope]``."""
        return self._kv_b[..., : self.qk_nope_head_dim].transpose(0, 1)

    @property
    def w_uv(self) -> Tensor:
        """``[heads, v_head, kv_lora_rank]``."""
        return self._kv_b[..., self.qk_nope_head_dim :].permute([1, 2, 0])

    @property
    def w_k(self) -> Tensor:
        """``[heads * qk_nope, kv_lora_rank]``."""
        return (
            self._kv_b[..., : self.qk_nope_head_dim]
            .permute([1, 2, 0])
            .reshape([-1, self.kv_lora_rank])
        )

    def forward(
        self,
        x: Tensor,
        layer_slot: Tensor,
        index_slot: Tensor,
        kv_collection: PagedCacheValues,
        index_caches: IndexCaches | None,
        freqs_cis: Tensor,
        row_offsets: Tensor,
        buffer_length: Tensor,
        window: tuple[Tensor, Tensor] | None,
        position: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Returns the block output, normed, before the residual write.

        Args:
            x: ``[tokens, hidden_size]`` normalized hidden states.
            layer_slot: ``[]`` uint32 host scalar, the layer's slot in its
                latent leaf. An input rather than a constant, so layers of a
                kind share one subgraph.
            index_slot: The same for the indexer's leaves; a
                sliding-window layer does not read it.
            kv_collection: The latent leaf of the layer's type.
            index_caches: The indexer's leaves, for an indexed layer.
            freqs_cis: ``[positions, qk_rope_head_dim]`` interleaved cos/sin.
            row_offsets: ``[batch + 1]`` uint32 ragged row offsets.
            buffer_length: ``[1]`` int32 on the host, the batch's prefill
                buffer length. The sparse kernels do not read it; the op
                takes it.
            window: For a sliding-window layer, the step's
                :func:`window_indices` and :func:`window_lengths`, which
                every such layer shares.
            position: ``[tokens]`` int32, each row's absolute position.

        Returns:
            The output, and the ``[tokens, width]`` int32 positions the block
            read, valid entries first, then ``-1``.
        """
        q, kv, q_resid = self._project(x)
        if self.compressed_indexer is not None:
            assert index_caches is not None
            selected = self.compressed_indexer(
                x,
                q_resid,
                freqs_cis,
                row_offsets,
                index_caches,
                index_slot,
                position,
                kv_collection.cache_lengths,
            )
            topk_lengths = None
            kpool = self.compressed_indexer.kpool
            pool_topk = self.compressed_indexer.pools_selected
        else:
            assert window is not None
            selected, topk_lengths = window
            kpool = 1
            pool_topk = 0
        selected = selected.rebind_mapping(x.mapping)
        out = self._attend(
            x,
            q,
            kv,
            layer_slot,
            kv_collection,
            freqs_cis,
            row_offsets,
            buffer_length,
            selected,
            topk_lengths,
            kpool=kpool,
            pool_topk=pool_topk,
            own_group=self.indexed,
            window=not self.indexed,
        )
        return out, selected

    def forward_selected(
        self,
        x: Tensor,
        layer_slot: Tensor,
        kv_collection: PagedCacheValues,
        selected: Tensor,
        lengths: Tensor,
        freqs_cis: Tensor,
        row_offsets: Tensor,
        buffer_length: Tensor,
    ) -> Tensor:
        """Returns the block output over positions the caller selected.

        The block runs no indexer: it reads ``selected`` as plain top-k rows,
        valid entries first.

        Args:
            x: ``[tokens, hidden_size]`` normalized hidden states.
            layer_slot: ``[]`` uint32 host scalar, the slot it reads in
                ``kv_collection``.
            kv_collection: The latent leaf it reads and writes.
            selected: ``[tokens, width]`` int32 positions each row reads.
            lengths: The kernel's ``sparse_topk_lengths``: each request's
                slot bound in a decode step, each row's in a prefill.
            freqs_cis: ``[positions, qk_rope_head_dim]`` interleaved cos/sin.
            row_offsets: ``[batch + 1]`` uint32 ragged row offsets.
            buffer_length: ``[1]`` int32 on the host, which the op takes.
        """
        q, kv, _ = self._project(x)
        return self._attend(
            x,
            q,
            kv,
            layer_slot,
            kv_collection,
            freqs_cis,
            row_offsets,
            buffer_length,
            selected.rebind_mapping(x.mapping),
            lengths.rebind_mapping(x.mapping),
            kpool=1,
            pool_topk=0,
            own_group=False,
            window=False,
        )

    def _project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Returns the queries, the latent row to cache and ``q_resid``."""
        qkv_a = (
            x
            @ F.concat([self.q_a_proj.weight, self.kv_a_proj_with_mqa.weight]).T
        )
        q_a, kv = qkv_a.split([self.q_lora_rank, self.cache_head_dim], axis=-1)
        q_resid = self.q_a_layernorm(q_a)
        q = self.q_b_proj(q_resid).reshape(
            [x.shape[0], self.n_heads, self.qk_head_dim]
        )
        return q, kv, q_resid

    def _attend(
        self,
        x: Tensor,
        q: Tensor,
        kv: Tensor,
        layer_slot: Tensor,
        kv_collection: PagedCacheValues,
        freqs_cis: Tensor,
        row_offsets: Tensor,
        buffer_length: Tensor,
        selected: Tensor,
        topk_lengths: Tensor | None,
        *,
        kpool: int,
        pool_topk: int,
        own_group: bool,
        window: bool,
    ) -> Tensor:
        """Runs the sparse kernel over ``selected``, then gate and o_proj.

        ``window`` marks rows that are each token's causal window, which the
        packed prefill kernel reads.
        """
        assert kv_collection.attention_dispatch_metadata is not None
        assert kv_collection.mla_num_partitions is not None
        # The kernel reads a float32 sink.
        sink = self.learnable_sink_param
        if sink.dtype != DType.float32:
            sink = sink.cast(DType.float32)
        # Only the dense prefill branch reads these operands, and every layer
        # here runs the sparse one, so a view of the row offsets fills them in
        # place of a per-layer plan launch.
        unused_offsets = row_offsets.reshape([1, -1])
        attn = mla_prefill_decode_graph(
            q=q,
            kv=kv,
            input_row_offsets=row_offsets,
            freqs_cis=freqs_cis,
            kv_norm_gamma=self.kv_a_layernorm.weight,
            w_uk=self.w_uk,
            w_uv=self.w_uv,
            kv_params=self.kv_params,
            kv_collection=kv_collection,
            layer_idx=layer_slot,
            mask_variant=MHAMaskVariant.CAUSAL_MASK,
            scale=self.scale,
            epsilon=self.eps,
            v_head_dim=self.v_head_dim,
            scalar_args=kv_collection.attention_dispatch_metadata,
            num_partitions_scalar=kv_collection.mla_num_partitions,
            sparse_indices=selected,
            sparse_topk_lengths=topk_lengths,
            physical_indices=False,
            sparse_attn_sink=sink,
            sparse_indices_stride=int(selected.shape[1]),
            index_kpool=kpool,
            index_pool_topk=pool_topk,
            index_kpool_select_tail=True,
            index_kpool_own_group=own_group,
            sparse_indices_window=window,
            buffer_row_offsets=unused_offsets,
            cache_offsets=unused_offsets,
            buffer_length=buffer_length,
            w_k=self.w_k,
        )
        # The kernels run per device on its heads.
        attn = attn.rebind_mapping(q.mapping)
        attn = attn.reshape([attn.shape[0], self.n_heads * self.v_head_dim])
        out = self.o_proj(attn * F.sigmoid(self.linear_gate(x)))
        if out.mesh.num_devices > 1:
            out = F.allreduce_sum(out)
        return self.post_proj_norm(out)
