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
"""NoPE sparse MLA for GLM-5.3-Flash's 11 sparse layers, on ModuleV3.

GLM-5.2's block with two changes:

* **NoPE.** The latent is 512 wide, but every MLA kernel compiles against 576,
  so the query and the latent are zero-padded to that geometry on the way into
  the kernel. That is exact: the padded columns are zero in both operands. On
  SM100 the kernel takes those zeros itself (``nope_inputs``), so neither pad
  runs as a launch of its own.
* **k-pooled indexing.** :class:`~.indexer.PooledIndexer` selects 2051 token
  positions per query, which the kernel reads as logical positions with the
  k-pool layout.

``kv_b_proj`` is BF16 in both checkpoints (the FP8 one quantizes the other
projections, the NVFP4 one none), so the absorbed ``w_uk`` / ``w_uv`` carry
no scales and the kernel takes no quant config. They pair with a BF16 latent
cache or a unit-scale FP8 one.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn._graph_ops import _is_sm10x_gpu
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers import quant_ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.quant_mla import (
    QuantizedLatentAttention,
    tensor_parallel_latent_attention_with_rope,
)
from max.nn.kernels import (
    mla_decode_graph,
)
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor

from ..model_config import Glm5NextConfig
from .indexer import KPoolTail, PooledIndexer

__all__ = [
    "Glm5NextLatentAttention",
    "Glm5NextSparseMLA",
    "nope_decode_operands",
]


def _zero_pad_last(x: Tensor, width: int) -> Tensor:
    """Appends ``width`` zero columns to ``x``'s last axis.

    A concat with a broadcast zero runs as one kernel; a pad fills the
    whole output first, a second launch per pad on every step.
    """
    if width == 0:
        return x
    zeros = F.full([*x.shape[:-1], width], 0, dtype=x.dtype, device=x.mapping)
    return F.concat([x, zeros], axis=-1)


def nope_decode_operands(
    xq: Tensor, kv: Tensor, latent_pad: int
) -> tuple[Tensor, Tensor, bool]:
    """Returns the sparse decode's query and latent, and whether it pads.

    Where the kernel reads the pad columns as zeros itself (SM100) the
    operands pass through narrow and the flag is set; elsewhere both are
    zero-padded to the cache's width. Every caller of the sparse decode
    shares this so no two arms differ by device.

    Args:
        xq: The query, ``[rows, heads, qk_nope]``.
        kv: The latent rows, ``[rows, kv_lora_rank]``.
        latent_pad: The zero columns the cache row adds to the latent.

    Returns:
        The query, the latent and the ``nope_inputs`` flag to pass.
    """
    nope_inputs = (
        latent_pad > 0
        and not any(device.is_host for device in xq.mesh.devices)
        and _is_sm10x_gpu()
    )
    if not nope_inputs:
        xq = _zero_pad_last(xq, latent_pad)
        kv = _zero_pad_last(kv, latent_pad)
    return xq, kv, nope_inputs


class Glm5NextLatentAttention(QuantizedLatentAttention):
    """The absorbed-attend core GLM-5.3-Flash's NoPE MLA layers share.

    Holds the projections and the zero-pad the kernel geometry needs;
    the sparse MLA adds the indexer, and the DFly2 drafter takes its
    rows pre-built as physical cache rows.
    """

    def __init__(
        self,
        config: Glm5NextConfig,
        layer_idx: int,
        quant_config: QuantConfig | None,
    ) -> None:
        super().__init__(
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            hidden_size=config.hidden_size,
            kv_params=config.mla_kv_params,
            layer_idx=layer_idx,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=0,
            v_head_dim=config.v_head_dim,
            graph_mode="decode",
            quant_config=quant_config,
        )
        if self.kv_params.head_dim != config.mla_latent_pad_to:
            raise ValueError(
                f"The 'mla' cache leaf is {self.kv_params.head_dim} wide but "
                f"the padded latent is {config.mla_latent_pad_to}; the kernel "
                "reads both as one geometry."
            )
        self.latent_pad = config.mla_latent_pad_to - config.kv_lora_rank
        # BF16 in the checkpoint even where the layer's other projections
        # are FP8.
        self.kv_b_proj = quant_ops.quantized_weight(
            self.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
            self.kv_lora_rank,
            None,
        )
        tensor_parallel_latent_attention_with_rope(self)

    @property
    def w_uk(self) -> tuple[Tensor, Tensor | None]:
        """The key half of the absorbed KV projection weight."""
        w = self._kv_b_proj_weight[..., : self.qk_nope_head_dim]
        return w.transpose(0, 1), None

    @property
    def w_uv(self) -> tuple[Tensor, Tensor | None]:
        """The value half of the absorbed KV projection weight."""
        w = self._kv_b_proj_weight[..., self.qk_nope_head_dim :]
        return w.permute([1, 2, 0]), None

    def project_latents(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Projects ``x`` to the normed query latent and the latent key rows."""
        assert self.q_lora_rank is not None
        qkv = quant_ops.matmul(x, self.wqkv)
        q_a_out, kv = qkv.split([self.q_lora_rank, self.cache_head_dim], axis=1)
        return self.q_a_layernorm(q_a_out), kv

    def attend_core(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        layer_idx: Tensor,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
        *,
        rows: Tensor,
        physical_indices: bool,
        sparse_indices_stride: int,
        sparse_topk_lengths: Tensor | None = None,
        index_kpool: int = 1,
        index_pool_topk: int = 0,
        index_kpool_select_tail: bool = True,
        selection_lag: int = 0,
        q_a_normed: Tensor | None = None,
        kv: Tensor | None = None,
    ) -> Tensor:
        """Runs the absorbed attention over the given sparse rows.

        Args:
            x: The layer's input rows.
            kv_collection: The latent cache, written in place.
            layer_idx: This layer's slot in the cache.
            input_row_offsets: Offsets of each request's rows.
            freqs_cis: The rotary table.
            rows: The sparse rows each query reads, as the caller's
                ``physical_indices`` names their frame.
            physical_indices: Whether ``rows`` holds physical cache
                rows rather than logical token positions.
            sparse_indices_stride: The row width of ``rows``.
            sparse_topk_lengths: Each row's valid-entry count, or
                ``None`` to read the packed ``-1`` tail.
            index_kpool: The tokens per pooled key, when the rows came
                from a k-pooled indexer.
            index_pool_topk: The most pools the indexer selects.
            index_kpool_select_tail: Whether the indexer appends the
                incomplete trailing pool.
            selection_lag: Positions between the token the rows were
                selected for and this call's token.
            q_a_normed: The normed query latent, when the caller already
                ran the ``wqkv`` projection; passed together with ``kv``.
            kv: The latent key rows from that projection.
        """
        if kv_collection.kv_scales is not None:
            raise ValueError(
                "A latent cache with scales needs a quantized MLA op, which "
                "requires absorbed weight scales this checkpoint does not "
                "ship. Run a BF16 or a unit-scale FP8 latent cache."
            )
        if q_a_normed is None or kv is None:
            q_a_normed, kv = self.project_latents(x)
        xq = quant_ops.matmul(q_a_normed, self.q_b_proj)
        xq = xq.reshape((xq.shape[0], self.n_heads, self.qk_head_dim))
        xq, kv, nope_inputs = nope_decode_operands(xq, kv, self.latent_pad)

        w_uk, _ = self.w_uk
        w_uv, _ = self.w_uv
        assert kv_collection.attention_dispatch_metadata is not None
        assert kv_collection.mla_num_partitions is not None
        attn_out = mla_decode_graph(
            q=xq,
            kv=kv,
            input_row_offsets=input_row_offsets,
            freqs_cis=freqs_cis.cast(xq.dtype),
            kv_norm_gamma=self.kv_a_proj_layernorm,
            w_uk=w_uk,
            w_uv=w_uv,
            kv_params=self.kv_params,
            kv_collection=kv_collection,
            layer_idx=layer_idx,
            mask_variant=MHAMaskVariant.CAUSAL_MASK,
            scale=self.scale,
            epsilon=1e-6,
            v_head_dim=self.v_head_dim,
            scalar_args=kv_collection.attention_dispatch_metadata,
            num_partitions_scalar=kv_collection.mla_num_partitions,
            sparse_indices=rows,
            physical_indices=physical_indices,
            sparse_indices_stride=sparse_indices_stride,
            sparse_topk_lengths=sparse_topk_lengths,
            index_kpool=index_kpool,
            index_pool_topk=index_pool_topk,
            index_kpool_select_tail=index_kpool_select_tail,
            selection_lag=selection_lag,
            nope_inputs=nope_inputs,
        ).rebind_mapping(xq.mapping)
        attn_out = attn_out.reshape(
            (attn_out.shape[0], self.n_heads * self.v_head_dim)
        )
        return self.o_proj(attn_out)


class Glm5NextSparseMLA(Glm5NextLatentAttention):
    """Sparse MLA plus the k-pooled indexer, tensor-parallel over heads.

    Returns ``o_proj``'s partial sums; the decoder layer reduces them.
    """

    def __init__(
        self,
        config: Glm5NextConfig,
        layer_idx: int,
        quant_config: QuantConfig | None,
    ) -> None:
        super().__init__(config, layer_idx, quant_config)
        self.indexer = PooledIndexer(config, config.quant_config)
        self.selection_capture: list[Tensor] | None = None
        """Set by a consumer around a pass that wants this layer's
        selections, else ``None``."""

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        indexer_kv_collection: PagedCacheValues,
        layer_idx: Tensor,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
        tail: KPoolTail,
    ) -> Tensor:
        """Runs the absorbed attention over ``x``."""
        out, _ = self.attend(
            x,
            kv_collection,
            indexer_kv_collection,
            layer_idx,
            input_row_offsets,
            freqs_cis,
            tail,
        )
        return out

    def attend(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        indexer_kv_collection: PagedCacheValues,
        layer_idx: Tensor,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
        tail: KPoolTail,
        prev_selection: Tensor | None = None,
        selection_lag: int = 0,
    ) -> tuple[Tensor, Tensor]:
        """Returns ``o_proj``'s partial sums and the token selection.

        Args:
            x: The layer's input rows.
            kv_collection: The latent cache.
            indexer_kv_collection: The indexer key cache.
            layer_idx: This layer's slot in both caches.
            input_row_offsets: Offsets of each request's rows.
            freqs_cis: The rotary table.
            tail: The k-pool tail ring at this layer.
            prev_selection: A selection to attend over instead of running the
                indexer, for an MTP draft step that reuses its first step's.
            selection_lag: Positions between the token ``prev_selection`` was
                made for and this call's token.
        """
        assert prev_selection is not None or selection_lag == 0, (
            "selection_lag needs a prev_selection to lag"
        )
        q_a_normed: Tensor | None = None
        kv: Tensor | None = None
        if prev_selection is None:
            q_a_normed, kv = self.project_latents(x)
            selection = self.indexer(
                x,
                q_a_normed,
                input_row_offsets,
                indexer_kv_collection,
                layer_idx,
                tail,
            )
        else:
            selection = prev_selection
        width = self.indexer.selection_width
        attn_out = self.attend_core(
            x,
            kv_collection,
            layer_idx,
            input_row_offsets,
            freqs_cis,
            rows=selection,
            physical_indices=False,
            sparse_indices_stride=width,
            sparse_topk_lengths=F.full(
                [x.shape[0]],
                width,
                dtype=DType.int32,
                device=selection.mapping,
            ),
            # A pooled row holds fewer valid entries than its 2051 slots once
            # every pool is selected; the kernel masks the padding from this.
            index_kpool=self.indexer.kpool,
            index_pool_topk=self.indexer.pools_selected,
            index_kpool_select_tail=self.indexer.always_select_tail,
            selection_lag=selection_lag,
            q_a_normed=q_a_normed,
            kv=kv,
        )
        capture = self.selection_capture
        if capture is not None:
            capture.append(selection)
        return attn_out, selection
