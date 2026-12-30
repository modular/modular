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

"""Multi-latent attention kernels as ``Tensor`` ops.

These have no sharding rule: on distributed inputs each runs once per
device.
"""

from typing import TYPE_CHECKING, Any

from max import functional as F
from max.nn._graph_ops import cp_merge_partials as _cp_merge_partials
from max.nn._graph_ops import cp_merge_topk as _cp_merge_topk
from max.nn._graph_ops import cp_pack_partials as _cp_pack_partials
from max.nn._graph_ops import flare_mla_prefill_plan as _flare_mla_prefill_plan
from max.nn._graph_ops import hisparse_gather_group as _hisparse_gather_group
from max.nn._graph_ops import hisparse_resolve as _hisparse_resolve
from max.nn._graph_ops import (
    indexer_k_norm_quant_store as _indexer_k_norm_quant_store,
)
from max.nn._graph_ops import (
    indexer_k_quantize_store as _indexer_k_quantize_store,
)
from max.nn._graph_ops import (
    indexer_q_rope_quantize as _indexer_q_rope_quantize,
)
from max.nn._graph_ops import (
    indexer_q_rope_weights_quantize as _indexer_q_rope_weights_quantize,
)
from max.nn._graph_ops import (
    indexer_q_ssmax_rope_quantize as _indexer_q_ssmax_rope_quantize,
)
from max.nn._graph_ops import (
    indexer_qk_ssmax_rope_quantize_store as _indexer_qk_ssmax_rope_quantize_store,
)
from max.nn._graph_ops import (
    kv_cache_pack_owned_rows as _kv_cache_pack_owned_rows,
)
from max.nn._graph_ops import (
    kv_cache_unpack_prefix_rows as _kv_cache_unpack_prefix_rows,
)
from max.nn._graph_ops import mla_decode_graph as _mla_decode_graph
from max.nn._graph_ops import mla_decode_graph_cp as _mla_decode_graph_cp
from max.nn._graph_ops import mla_fp8_index_top_k as _mla_fp8_index_top_k
from max.nn._graph_ops import (
    mla_fp8_index_top_k_physical as _mla_fp8_index_top_k_physical,
)
from max.nn._graph_ops import (
    mla_fp8_index_top_k_physical_cp as _mla_fp8_index_top_k_physical_cp,
)
from max.nn._graph_ops import (
    mla_fp8_index_top_k_with_physical as _mla_fp8_index_top_k_with_physical,
)
from max.nn._graph_ops import mla_kpool_append as _mla_kpool_append
from max.nn._graph_ops import mla_kpool_compress as _mla_kpool_compress
from max.nn._graph_ops import (
    mla_kpool_expand_topk as _mla_kpool_expand_topk,
)
from max.nn._graph_ops import (
    mla_kpool_pool_store as _mla_kpool_pool_store,
)
from max.nn._graph_ops import mla_kpool_ring_close as _mla_kpool_ring_close
from max.nn._graph_ops import mla_kpool_seed_tail as _mla_kpool_seed_tail
from max.nn._graph_ops import (
    mla_prefill_decode_graph as _mla_prefill_decode_graph,
)
from max.nn._graph_ops import mla_prefill_graph as _mla_prefill_graph
from max.nn._graph_ops import (
    mla_sparse_selection_rows as _mla_sparse_selection_rows,
)
from max.nn._graph_ops import (
    store_mla_latent_ragged as _store_mla_latent_ragged,
)
from max.nn.common_layers.mesh_axis import dcp_axis
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, Unknown

if TYPE_CHECKING:
    from max.nn.common_layers.kv_cache import PagedCacheValues

flare_mla_prefill_plan = F.functional(_flare_mla_prefill_plan)
mla_prefill_graph = F.functional(_mla_prefill_graph)
mla_decode_graph = F.functional(_mla_decode_graph)
hisparse_resolve = F.functional(_hisparse_resolve)
hisparse_gather_group = F.functional(_hisparse_gather_group)
mla_prefill_decode_graph = F.functional(_mla_prefill_decode_graph)
mla_fp8_index_top_k = F.functional(_mla_fp8_index_top_k)
mla_fp8_index_top_k_with_physical = F.functional(
    _mla_fp8_index_top_k_with_physical
)
mla_sparse_selection_rows = F.functional(_mla_sparse_selection_rows)
mla_fp8_index_top_k_physical = F.functional(_mla_fp8_index_top_k_physical)
mla_fp8_index_top_k_physical_cp = F.functional(_mla_fp8_index_top_k_physical_cp)
mla_kpool_append = F.functional(_mla_kpool_append)
mla_kpool_compress = F.functional(_mla_kpool_compress)
mla_kpool_expand_topk = F.functional(_mla_kpool_expand_topk)
mla_kpool_pool_store = F.functional(_mla_kpool_pool_store)
mla_kpool_ring_close = F.functional(_mla_kpool_ring_close)
mla_kpool_seed_tail = F.functional(_mla_kpool_seed_tail)
cp_merge_topk = F.functional(_cp_merge_topk)
cp_pack_partials = F.functional(_cp_pack_partials)
cp_merge_partials = F.functional(_cp_merge_partials)
indexer_k_norm_quant_store = F.functional(_indexer_k_norm_quant_store)
indexer_k_quantize_store = F.functional(_indexer_k_quantize_store)
indexer_q_rope_quantize = F.functional(_indexer_q_rope_quantize)
indexer_q_rope_weights_quantize = F.functional(_indexer_q_rope_weights_quantize)
indexer_q_ssmax_rope_quantize = F.functional(_indexer_q_ssmax_rope_quantize)
indexer_qk_ssmax_rope_quantize_store = F.functional(
    _indexer_qk_ssmax_rope_quantize_store
)
_mla_decode_graph_cp_per_device = F.functional(_mla_decode_graph_cp)


def mla_decode_graph_cp(q: Tensor, **kwargs: Any) -> tuple[Tensor, Tensor]:
    """Computes sparse MLA decode attention for decode context parallelism.

    Under *decode context parallelism*, each rank of a group stores a slice
    of every request's latent cache. Rank
    ``(pos // dcp_interleave) % dcp_size`` stores position ``pos``. The op
    runs sparse :func:`mla_decode_graph` attention once per device of the
    mesh of ``q``. Each rank attends over its own cache rows and returns a
    partial output with its log-sum-exp (LSE).

    Each query token ``t`` attends over the first ``sparse_lengths[t]``
    entries of its ``sparse_indices`` row. A length of ``0`` is allowed. The
    op takes no attention sink, and it requires an NVIDIA SM100 GPU.

    The LSE is per token and head, in base 2:
    ``log2(sum_k exp2(q.k * scale * log2(e)))``. A token with no keys gets an
    LSE of ``-inf`` and an output of zero. Merge the ranks' outputs with
    ``w_r = exp2(lse_r - max_r lse_r)`` and
    ``O = sum_r w_r O_r / sum_r w_r``. When every rank's LSE for a token is
    ``-inf``, that formula gives NaN, so set the token's output to zero.

    The op also stores each new latent row on the rank that owns its
    position, at that rank's local slot. With the default ``dcp_size`` of
    ``1``, it stores every position.

    Args:
        q: The distributed query, ``[total_seq_len, num_heads,
            qk_nope_head_dim + qk_rope_head_dim]``, nope columns first, or the
            absorbed query with ``q_absorbed``.
        **kwargs: The remaining arguments, each passed by keyword and listed
            below.
        kv: The latent rows from the first projection,
            ``[num_tokens, kv_lora_rank + qk_rope_head_dim]``.
        input_row_offsets: The uint32 ragged offsets of each request in
            ``q``, ``[num_batches + 1]``.
        freqs_cis: The RoPE frequencies, ``[max_seq_len, qk_rope_head_dim]``.
        kv_norm_gamma: The RMSNorm gamma for the latent columns of ``kv``,
            ``[kv_lora_rank]``.
        w_uk: The weight that projects the nope query into the latent space,
            ``[num_heads, kv_lora_rank, qk_nope_head_dim]``.
        w_uv: The weight that projects the latent attention output,
            ``[num_heads, v_head_dim, kv_lora_rank]``.
        kv_params: The KV cache parameters, with ``page_size`` set.
        kv_collection: This rank's paged latent cache, written in place, with
            ``mla_num_partitions`` set.
        layer_idx: The uint32 layer index.
        mask_variant: The attention mask variant.
        scale: The attention scale.
        epsilon: The RMSNorm epsilon.
        v_head_dim: The width of each output head.
        scalar_args: The GPU buffer of precomputed scalar arguments.
        sparse_indices: The int32 cache rows each token attends to,
            ``[total_seq_len, sparse_indices_stride]``, valid entries first.
            Over an NVFP4 cache, a row holds the value rows, then the
            scale-pool rows, each half compacted the same way.
        sparse_lengths: The int32 count of valid entries for each token,
            ``[total_seq_len]``, each at most the top-k. Over an NVFP4 cache,
            it counts each half of the row.
        sparse_indices_stride: The row width of ``sparse_indices``. Over an
            NVFP4 cache, it's twice the top-k.
        split_len_bound: The host-side upper bound on ``sparse_lengths``, for
            example ``ceil(top_k / dcp_size)`` plus slack. The op sizes its
            split-K partitions from it. ``0`` or less sizes them from the
            top-k.
        physical_indices: Whether ``sparse_indices`` holds physical cache
            rows. ``False`` means logical token positions. Must be ``True``
            when ``dcp_size`` is greater than 1. Defaults to ``True``.
        w_uk_scale: The FP8 scales of ``w_uk``. Required with
            ``quant_config``.
        w_uv_scale: The FP8 scales of ``w_uv``. Required with
            ``quant_config``.
        quant_config: The FP8 quantization config. Defaults to ``None``,
            which takes BF16 weights.
        scale_granularity_override: The FP8 weight scale granularity to use
            in place of the block size in ``quant_config``.
        dcp_size: The number of ranks in the decode context-parallel group.
            Defaults to ``1``.
        dcp_interleave: The number of consecutive positions a rank owns
            before the next rank's turn. ``1`` stripes tokens, and the page
            size stripes pages. Defaults to ``1``.
        dcp_rank: This device's rank in the group, as a Python int or an
            int32 scalar on the host. Defaults to ``0``.
        q_absorbed: Whether ``q`` is already in the latent space,
            ``[total_seq_len, num_heads, kv_lora_rank + qk_rope_head_dim]``:
            each head's ``q_nope @ w_uk``, then its unrotated rope columns.
            The op then doesn't read ``w_uk``. Requires BF16 weights. Defaults
            to ``False``.
        latent_output: Whether to return the latent attention output,
            ``[total_seq_len, num_heads, kv_lora_rank]``, without applying
            ``w_uv``. Ranks can merge latent outputs with the LSE and then
            each apply ``w_uv`` to its own heads. Requires BF16 weights.
            Defaults to ``False``.

    Returns:
        A tuple of the attention output and its LSE. The output is in the
        dtype of ``q``, ``[total_seq_len, num_heads, v_head_dim]``, or
        ``[total_seq_len, num_heads, kv_lora_rank]`` with ``latent_output``.
        The LSE is float32, ``[total_seq_len, num_heads]``. Both have an
        :class:`~max.tensor.sharding.Unknown` placement on the decode
        context-parallel mesh axis, because each rank holds a different
        partial result. On the other axes they keep the placements of ``q``.

    Raises:
        ValueError: If the cache's key and value head dims differ.
        ValueError: If ``q`` is not rank 3 or ``kv`` is not rank 2.
        ValueError: If ``layer_idx`` or ``input_row_offsets`` is not uint32.
        ValueError: If ``sparse_indices`` is not int32.
        ValueError: If ``sparse_lengths`` is not a rank-1 int32 tensor.
        ValueError: If ``dcp_size`` is greater than 1 and
            ``physical_indices`` is ``False``.
        ValueError: If ``q_absorbed`` or ``latent_output`` is set with
            ``quant_config``.
        ValueError: If ``q_absorbed`` is set and ``q`` is not
            ``kv_lora_rank + qk_rope_head_dim`` wide.
        ValueError: If the cache is NVFP4 and ``quant_config`` is set.
        ValueError: If the cache is NVFP4 and ``physical_indices`` is
            ``False`` or ``sparse_indices_stride`` is odd.
        ValueError: If ``dcp_size`` or ``dcp_interleave`` is less than 1.
        ValueError: If ``dcp_rank`` is outside ``[0, dcp_size)``, or is a
            tensor other than an int32 scalar on the host.
        ValueError: If ``dcp_size`` is 1 and ``dcp_rank`` is not the int
            ``0``.
        NotImplementedError: If the mesh of ``q`` has several axes and none
            is named ``dcp`` or ``tp``.
    """
    axis = dcp_axis(q.mesh)
    partial = DeviceMapping(
        q.mesh,
        tuple(
            Unknown() if i == axis else p for i, p in enumerate(q.placements)
        ),
    )
    return F.call_on_mesh(
        _mla_decode_graph_cp_per_device, q.mesh, out_specs=[partial, partial]
    )(q=q, **kwargs)


store_mla_latent_ragged = F.functional(_store_mla_latent_ragged)
kv_cache_pack_owned_rows = F.functional(_kv_cache_pack_owned_rows)
kv_cache_unpack_prefix_rows = F.functional(_kv_cache_unpack_prefix_rows)


def kv_cache_row_bytes(kv_collection: "PagedCacheValues") -> int:
    """Returns the byte width of one packed cache row and its scales.

    Use it to size the buffers of :func:`kv_cache_pack_owned_rows` and
    :func:`kv_cache_unpack_prefix_rows`. Those ops take a cache with one head
    per row. A row is the last two axes of ``kv_collection.kv_blocks``, heads
    times head dim, in the cache's dtype. When the cache has scales, the row
    also includes the last axis of ``kv_collection.kv_scales`` in the scale
    dtype. The function reads the shapes of the first device's shards.

    Args:
        kv_collection: The paged cache whose ``kv_blocks`` and, when set,
            ``kv_scales`` give the row shape.

    Returns:
        The row width in bytes.
    """
    blocks = kv_collection.kv_blocks.local_shards[0]
    row = int(blocks.shape[-1]) * int(blocks.shape[-2])
    row *= blocks.dtype.size_in_bytes
    if kv_collection.kv_scales is not None:
        scales = kv_collection.kv_scales.local_shards[0]
        row += int(scales.shape[-1]) * scales.dtype.size_in_bytes
    return row


__all__ = [
    "cp_merge_partials",
    "cp_merge_topk",
    "cp_pack_partials",
    "flare_mla_prefill_plan",
    "hisparse_gather_group",
    "hisparse_resolve",
    "kv_cache_pack_owned_rows",
    "kv_cache_row_bytes",
    "kv_cache_unpack_prefix_rows",
    "mla_decode_graph",
    "mla_decode_graph_cp",
    "mla_fp8_index_top_k",
    "mla_fp8_index_top_k_physical",
    "mla_fp8_index_top_k_physical_cp",
    "mla_fp8_index_top_k_with_physical",
    "mla_kpool_append",
    "mla_kpool_compress",
    "mla_kpool_expand_topk",
    "mla_kpool_pool_store",
    "mla_kpool_ring_close",
    "mla_kpool_seed_tail",
    "mla_prefill_decode_graph",
    "mla_prefill_graph",
    "mla_sparse_selection_rows",
    "store_mla_latent_ragged",
]
