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
"""QSA registration boundary and hardware dispatches for the Dragonfly backend.

The operand contracts here intentionally mirror Kernels/lib/graph_compiler/qsa.
The block scorer and compression op dispatch to the Dragonfly HVX/DMA pipelines.
The sparse consumer uses the selected-token specialization of the MSA backend.
"""

import extensibility

from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu.host import DeviceContext

from ..._device import DRAGONFLY
from ...kv_cache.deferred import (
    KVCacheArg,
    deferred_kv_blocks,
)
from .block_score import QSA_SCORE_VECTOR_WIDTH, qsa_block_score_npu_dispatch
from .compress_keys import QSA_VECTOR_WIDTH, qsa_compress_keys_npu_dispatch
from .store_index_key import qsa_store_index_key_npu
from ..msa_prefill import msa_selected_attention_dispatch
from ...utils import require_packed_pages
from qaic_max.mapping import DeferredBuffer


@extensibility.register("qsa_block_score", DRAGONFLY)
struct QaicQsaBlockScore:
    """Registers the QSA indexer block-score contract for Dragonfly."""

    @staticmethod
    def execute[
        num_heads: Int,
        head_dim: Int,
        ratio: Int,
        score_scale: Float32,
    ](
        scores: Some[Output & Tensor],
        q: Some[Input & Tensor],
        block_keys: Some[Input & Tensor],
        query_positions: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(block_keys), TileTensorable)
        comptime assert conforms_to(type_of(query_positions), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert type_of(scores).rank == 2
        comptime assert type_of(scores).dtype == DType.float32
        comptime assert type_of(q).rank == 3
        comptime assert (
            type_of(q).dtype == DType.float16
        ), "qsa_block_score on QAIC requires fp16 q"
        comptime assert type_of(block_keys).rank == 2
        comptime assert (
            type_of(block_keys).dtype == DType.float16
        ), "qsa_block_score on QAIC requires fp16 block_keys"
        comptime assert type_of(query_positions).rank == 1
        comptime assert type_of(query_positions).dtype == DType.int32
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert head_dim % QSA_SCORE_VECTOR_WIDTH == 0, (
            "qsa_block_score on QAIC requires head_dim to be a whole number"
            " of HVX vectors"
        )
        comptime if ctx.target.is_cpu():
            raise Error(
                "qsa_block_score on QAIC: unsupported target ",
                ctx.target.device_kind_label(),
            )

        var num_queries = Int(q.shape()[0].value())
        if (
            Int(q.shape()[1].value()) != num_heads
            or Int(q.shape()[2].value()) != head_dim
        ):
            raise Error(
                "qsa_block_score on QAIC: q shape disagrees with"
                " num_heads/head_dim"
            )
        if Int(block_keys.shape()[1].value()) != head_dim:
            raise Error(
                "qsa_block_score on QAIC: block_keys width disagrees with"
                " head_dim"
            )
        if Int(query_positions.shape()[0].value()) != num_queries:
            raise Error(
                "qsa_block_score on QAIC: query_positions row count"
                " disagrees with q"
            )
        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        if batch_size <= 0:
            raise Error(
                "qsa_block_score on QAIC: input_row_offsets must be [batch + 1]"
            )
        if Int(scores.shape()[0].value()) != num_queries:
            raise Error(
                "qsa_block_score on QAIC: scores row count disagrees with q"
            )
        var key_rows = Int(block_keys.shape()[0].value())
        if key_rows % batch_size != 0:
            raise Error(
                "qsa_block_score on QAIC: block_keys rows must be a whole"
                " multiple of batch size"
            )
        var max_blocks = key_rows // batch_size
        var out_cols = Int(scores.shape()[1].value())
        if out_cols < max_blocks:
            raise Error(
                "qsa_block_score on QAIC: scores width is smaller than"
                " the block stride"
            )
        qsa_block_score_npu_dispatch[num_heads, head_dim, ratio](
            scores.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            q.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            block_keys.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            query_positions.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            out_cols,
            batch_size,
            max_blocks,
            Float32(1.0) / score_scale,
            ctx,
        )


@extensibility.register("attention.qsa.ragged.paged", DRAGONFLY)
struct QaicQsaAttentionRaggedPaged:
    """Registers the canonical sparse paged-attention contract for Dragonfly."""

    @staticmethod
    def execute[
        group: Int,
        warps: Int,
        unroll: Int,
        deferred_kv: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        token_indices: Some[Input & Tensor],
        counts: Some[Input & Tensor],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(token_indices), TileTensorable)
        comptime assert conforms_to(type_of(counts), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert (
            type_of(output).dtype == DType.float16
        ), "attention.qsa.ragged.paged on QAIC requires fp16 output"
        comptime assert type_of(q).rank == 3
        comptime assert (
            type_of(q).dtype == DType.float16
        ), "attention.qsa.ragged.paged on QAIC requires fp16 q"
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert (
            type_of(kv_blocks).dtype == DType.float16
        ), "attention.qsa.ragged.paged on QAIC requires an fp16 KV cache"
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(token_indices).rank == 2
        comptime assert type_of(token_indices).dtype == DType.int32
        comptime assert type_of(counts).rank == 1
        comptime assert type_of(counts).dtype == DType.int32
        comptime if ctx.target.is_cpu():
            raise Error(
                "attention.qsa.ragged.paged on QAIC: unsupported target ",
                ctx.target.device_kind_label(),
            )

        comptime KVTile = type_of(kv_blocks.to_tile_tensor[DType.float16]())
        comptime num_kv_heads = KVTile.static_shape[4]
        comptime head_dim = KVTile.static_shape[5]
        comptime num_q_heads = group * num_kv_heads
        comptime selection_width = type_of(
            token_indices.to_tile_tensor[DType.int32]()
        ).static_shape[1]
        comptime assert group > 0, "QSA query/KV group must be positive"
        comptime assert warps > 0, "QSA warp count must be positive"
        comptime assert unroll > 0, "QSA gather unroll must be positive"
        comptime assert (
            num_kv_heads > 0 and head_dim > 0
        ), "attention.qsa.ragged.paged on QAIC requires a static cache geometry"
        comptime assert (
            selection_width > 0
        ), "QSA token_indices width must be static and positive"

        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "attention.qsa.ragged.paged",
        )
        var total_q = Int(q.shape()[0].value())
        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        if batch_size <= 0:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: input_row_offsets"
                " must be [batch + 1]"
            )
        if Int(output.shape()[0].value()) != total_q:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: output row count"
                " disagrees with q"
            )
        if (
            Int(q.shape()[1].value()) != num_q_heads
            or Int(q.shape()[2].value()) != head_dim
        ):
            raise Error(
                "attention.qsa.ragged.paged on QAIC: q shape disagrees"
                " with the cache's head geometry"
            )
        if (
            Int(output.shape()[1].value()) != num_q_heads
            or Int(output.shape()[2].value()) != head_dim
        ):
            raise Error(
                "attention.qsa.ragged.paged on QAIC: output shape"
                " disagrees with the cache's head geometry"
            )
        if Int(token_indices.shape()[0].value()) != total_q:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: token_indices row"
                " count disagrees with q"
            )
        if Int(counts.shape()[0].value()) != total_q:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: counts row count"
                " disagrees with q"
            )
        if Int(kv_blocks.shape()[1].value()) != 2:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: kv_blocks must have"
                " exactly two K/V planes"
            )
        var num_layers = Int(kv_blocks.shape()[2].value())
        var page_size = Int(kv_blocks.shape()[3].value())
        if page_size <= 0:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: page_size must be positive"
            )
        if Int(kv_lookup_table.shape()[0].value()) != batch_size:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: lookup table batch"
                " dimension disagrees with input_row_offsets"
            )
        var lut_stride = Int(kv_lookup_table.shape()[1].value())
        if lut_stride <= 0:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: lookup table page"
                " dimension must be positive"
            )
        if Int(cache_lengths.shape()[0].value()) != batch_size:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: cache_lengths"
                " batch dimension disagrees with input_row_offsets"
            )
        if Int(max_prompt_length.shape()[0].value()) != 1:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: max_prompt_length"
                " must be a scalar tensor"
            )
        if Int(max_cache_length.shape()[0].value()) != 1:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: max_cache_length"
                " must be a scalar tensor"
            )
        if Int(layer_idx) >= num_layers:
            raise Error(
                "attention.qsa.ragged.paged on QAIC: layer_idx is outside"
                " the KV cache layer dimension"
            )

        # The launch maps every live allocation it is handed, so one of the
        # two pool arguments is a never-read stand-in: the pointer in
        # deferred mode, a zero-count `DeferredBuffer` in pointer mode.
        var blocks_ptr = (
            kv_blocks.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var blocks_arg: Pointer[Float16, MutUnsafeAnyOrigin]
        comptime if deferred_kv:
            blocks_arg = Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling()
        else:
            blocks_arg = blocks_ptr
        var blocks_deferred: DeferredBuffer[DType.float16]
        comptime if deferred_kv:
            blocks_deferred = rebind[DeferredBuffer[DType.float16]](
                deferred_kv_blocks(kv_blocks.to_tile_tensor[DType.float16]())
            )
        else:
            blocks_deferred = DeferredBuffer[DType.float16](
                unsafe_device_ptr=blocks_ptr, count=0
            )
        msa_selected_attention_dispatch[
            num_q_heads,
            num_kv_heads,
            head_dim,
            group,
            selection_width,
            deferred_kv=deferred_kv,
        ](
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            q.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            token_indices.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            counts.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            blocks_arg,
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            total_q,
            batch_size,
            selection_width,
            page_size,
            lut_stride,
            num_layers,
            Int(layer_idx),
            scale,
            ctx,
            blocks_deferred,
        )


@extensibility.register("attention.qsa.compress_keys.paged", DRAGONFLY)
struct QaicQsaCompressKeysPaged:
    """Registers the canonical paged index-key compression contract."""

    @staticmethod
    def execute[
        head_dim: Int,
        rotary_dim: Int,
        ratio: Int,
        eps: Float32,
        deferred_kv: Bool = False,
    ](
        block_keys: Some[Output & Tensor],
        gamma: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        key_counts: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(block_keys), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(key_counts), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(block_keys).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime assert type_of(block_keys).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(gamma).dtype == dtype
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(key_counts).rank == 1
        comptime assert type_of(key_counts).dtype == DType.int32
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == dtype
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert dtype == DType.float16, "QSA compression requires fp16"
        comptime assert (
            freq_dtype == DType.float16 or freq_dtype == DType.float32
        ), "QSA frequencies must be fp16 or fp32"
        comptime if ctx.target.is_cpu():
            raise Error(
                (
                    "attention.qsa.compress_keys.paged on QAIC: unsupported"
                    " target "
                ),
                ctx.target.device_kind_label(),
            )

        comptime KVTile = type_of(kv_blocks.to_tile_tensor[dtype]())
        comptime assert (
            KVTile.static_shape[4] == 1
        ), "QSA compression requires one shared indexer KV head"
        comptime assert (
            KVTile.static_shape[5] == head_dim
        ), "QSA compression head_dim must match the indexer cache"
        comptime assert ratio > 0, "QSA compression ratio must be positive"
        comptime assert rotary_dim > 0, "QSA rotary_dim must be positive"
        comptime assert rotary_dim % 2 == 0, "QSA rotary_dim must be even"
        comptime assert (
            rotary_dim <= head_dim
        ), "QSA rotary_dim must not exceed head_dim"
        comptime assert head_dim % QSA_VECTOR_WIDTH == 0, (
            "QSA compression requires head_dim to be a whole number of HVX"
            " vectors"
        )

        if Int(block_keys.shape()[1].value()) != head_dim:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: block_keys width"
                " disagrees with head_dim"
            )
        if Int(gamma.shape()[0].value()) != head_dim:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: gamma width"
                " disagrees with head_dim"
            )
        if Int(freqs_cis.shape()[1].value()) != rotary_dim:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: freqs_cis width"
                " disagrees with rotary_dim"
            )
        var batch_size = Int(key_counts.shape()[0].value())
        if batch_size <= 0:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: key_counts is empty"
            )
        var key_rows = Int(block_keys.shape()[0].value())
        if key_rows % batch_size != 0:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: block_keys rows"
                " must be a whole multiple of batch size"
            )
        var max_blocks = key_rows // batch_size
        if max_blocks <= 0:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: max_blocks must be"
                " positive"
            )
        var page_size = Int(kv_blocks.shape()[3].value())
        if page_size <= 0:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: page size must be"
                " positive"
            )
        if ratio > page_size:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: ratio must not"
                " exceed page size"
            )
        var num_layers = Int(kv_blocks.shape()[2].value())
        if Int(layer_idx) >= num_layers:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: layer_idx is"
                " outside the KV cache layer dimension"
            )
        if Int(kv_blocks.shape()[1].value()) != 2:
            raise Error(
                "attention.qsa.compress_keys.paged on QAIC: kv_blocks must"
                " have exactly two K/V planes"
            )
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "attention.qsa.compress_keys.paged",
        )
        _ = cache_lengths
        _ = max_prompt_length
        _ = max_cache_length
        # The cache argument: the pool's pointer, or in deferred mode the
        # `DeferredBuffer` covering it, unmapped by the launch.
        var blocks_arg: KVCacheArg[dtype, deferred_kv]
        comptime if deferred_kv:
            blocks_arg = rebind[DeferredBuffer[dtype]](
                deferred_kv_blocks(kv_blocks.to_tile_tensor[dtype]())
            )
        else:
            blocks_arg = (
                kv_blocks.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
        qsa_compress_keys_npu_dispatch[
            dtype,
            freq_dtype,
            head_dim,
            rotary_dim,
            ratio,
            deferred_kv,
        ](
            block_keys.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            gamma.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs_cis.to_tile_tensor[freq_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            key_counts.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            blocks_arg,
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch_size,
            max_blocks,
            page_size,
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            Int(layer_idx),
            eps,
            ctx,
        )


@extensibility.register("attention.qsa.store_index_key.paged", DRAGONFLY)
struct QaicQsaStoreIndexKeyPaged:
    """Registers the write side of the paged QSA raw index-key cache.

    Operands follow `kv_cache.store.paged.ragged` without its key-or-value
    switch: `x_k [total_tokens, 1, head_dim]`, `kv_blocks [pages, 2, layers,
    page_size, 1, head_dim]`, `page_stride`, `cache_lengths [batch]`,
    `kv_lookup_table [batch, pages_per_seq]`, `input_row_offsets
    [batch + 1]`, `max_prompt_length`, `max_cache_length`, and `layer_idx`.
    It has its own name so that a real K/V store on this backend can never
    dispatch here by accident.
    """

    @staticmethod
    def execute[
        head_dim: Int,
        deferred_kv: Bool = False,
    ](
        x_k: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(x_k), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(x_k).dtype
        comptime assert type_of(x_k).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == dtype
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert (
            dtype == DType.float16
        ), "attention.qsa.store_index_key.paged on QAIC requires fp16 keys"
        comptime if ctx.target.is_cpu():
            raise Error(
                (
                    "attention.qsa.store_index_key.paged on QAIC: unsupported"
                    " target "
                ),
                ctx.target.device_kind_label(),
            )

        comptime KVTile = type_of(kv_blocks.to_tile_tensor[dtype]())
        comptime assert (
            KVTile.static_shape[4] == 1
        ), "QSA index-key cache requires one shared indexer KV head"
        comptime assert (
            KVTile.static_shape[5] == head_dim
        ), "QSA index-key store head_dim must match the indexer cache"

        if (
            Int(x_k.shape()[1].value()) != 1
            or Int(x_k.shape()[2].value()) != head_dim
        ):
            raise Error(
                "attention.qsa.store_index_key.paged on QAIC: x_k must be"
                " [total_tokens, 1, head_dim]"
            )
        var total_tokens = Int(x_k.shape()[0].value())
        var batch_size = Int(input_row_offsets.shape()[0].value()) - 1
        if batch_size <= 0:
            raise Error(
                "attention.qsa.store_index_key.paged on QAIC: input_row_offsets"
                " must be [batch + 1]"
            )
        if Int(cache_lengths.shape()[0].value()) != batch_size:
            raise Error(
                "attention.qsa.store_index_key.paged on QAIC: cache_lengths"
                " batch dimension disagrees with input_row_offsets"
            )
        if Int(kv_lookup_table.shape()[0].value()) != batch_size:
            raise Error(
                "attention.qsa.store_index_key.paged on QAIC: lookup table"
                " batch dimension disagrees with input_row_offsets"
            )
        if Int(kv_blocks.shape()[1].value()) != 2:
            raise Error(
                "attention.qsa.store_index_key.paged on QAIC: kv_blocks must"
                " have exactly two K/V planes"
            )
        var page_size = Int(kv_blocks.shape()[3].value())
        if page_size <= 0:
            raise Error(
                "attention.qsa.store_index_key.paged on QAIC: page size must be"
                " positive"
            )
        var num_layers = Int(kv_blocks.shape()[2].value())
        if Int(layer_idx) >= num_layers:
            raise Error(
                "attention.qsa.store_index_key.paged on QAIC: layer_idx is"
                " outside the KV cache layer dimension"
            )
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "attention.qsa.store_index_key.paged",
        )
        _ = max_prompt_length
        _ = max_cache_length

        # The cache argument: the pool's pointer, or in deferred mode the
        # `DeferredBuffer` covering it, unmapped by the launch.
        var blocks_arg: KVCacheArg[dtype, deferred_kv]
        comptime if deferred_kv:
            blocks_arg = rebind[DeferredBuffer[dtype]](
                deferred_kv_blocks(kv_blocks.to_tile_tensor[dtype]())
            )
        else:
            blocks_arg = (
                kv_blocks.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
            )
        qsa_store_index_key_npu[head_dim=head_dim, deferred_kv=deferred_kv](
            blocks_arg,
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            x_k.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch_size,
            total_tokens,
            page_size,
            Int(kv_lookup_table.shape()[1].value()),
            num_layers,
            Int(layer_idx),
            ctx,
        )
