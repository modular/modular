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


# ===-----------------------------------------------------------------------===#
# General imports
# ===-----------------------------------------------------------------------===#

"""Registers KV-cache graph ops backed by the `kv_cache` and `nn.kv_cache` kernels."""

from std.sys.info import size_of
import extensibility

# ===-----------------------------------------------------------------------===#
# Kernel imports
# ===-----------------------------------------------------------------------===#

from max.gpu.host import DeviceContext
from layout.tile_tensor import row_major
from kv_cache.types import KVCacheStaticParams, KVCollectionT
from kv_cache.hisparse import (
    hisparse_gather_group,
    hisparse_resolve,
)
from layout import (
    Coord,
    TileTensor,
    UNKNOWN_VALUE,
    row_major,
)
from internal_utils.fp8_utils import cast_saturating
from nn.indexer_qk_quantize import (
    INDEX_HEAD_DIM,
    indexer_k_quantize_store,
    indexer_qk_ssmax_rope_quantize_store,
    indexer_q_rope_quantize,
    indexer_q_rope_weights_quantize,
    indexer_q_ssmax_rope_quantize,
)
from nn.kv_cache import (
    fused_dual_qk_rms_norm_rope_nvfp4_ragged_paged,
    fused_dual_qk_rms_norm_rope_ragged_paged,
    fused_qk_rms_norm_ragged_paged,
    fused_qk_rms_norm_rope_ragged_paged,
    generic_get_paged_cache,
    generic_get_paged_cache_with_scales,
    rms_norm_kv_cache_ragged_paged,
    rms_norm_value_cache_ragged_paged,
)
from nn.kv_cache_gather import (
    kv_cache_gather_rows_ragged,
    kv_cache_pack_owned_rows,
    kv_cache_unpack_prefix_rows,
)
from nn.kv_cache_ragged import (
    generic_kv_cache_radd_dispatch,
    k_matmul_ragged_paged,
    k_matmul_ragged_paged_scale,
    kv_cache_row_offsets_ragged_paged,
    kv_cache_2m_iadd_dispatch,
    kv_cache_store_ragged,
    kv_cache_store_padded,
    kv_cache_store_scales_ragged,
    kv_matmul_ragged_paged,
)
from extensibility import (
    Fused,
    Input,
    InputTensor,
    Loadable,
    LoadAccess,
    MutableInput,
    Output,
    OutputTensor,
    Tensor,
    TileTensorable,
    unsafe_fused_view,
    UnsafeFusedView,
)
from extensibility import (
    _FusedInputTensor as FusedInputTensor,
)
from extensibility import (
    _MutableInputTensor as MutableInputTensor,
)
from std.logger import Logger

comptime logger = Logger()

# ===-----------------------------------------------------------------------===#


@inline(.always)
def _mut_pointer_tile(
    tile: TileTensor[mut=True, address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, tile.origin]:
    """Rebuilds `tile` as a mutable view over its pointer.

    The scaled paged KV cache collection holds pointer-backed tiles, so a
    projected argument with another storage policy aborts here at run time.
    """
    return {ptr = tile.unsafe_ptr(), layout = tile.layout}


@inline(.always)
def _imm_pointer_tile(
    tile: TileTensor[address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, ImmOrigin(tile.origin)]:
    """Rebuilds `tile` as an immutable view over its pointer.

    The scaled paged KV cache collection holds pointer-backed tiles, so a
    projected argument with another storage policy aborts here at run time.
    """
    return TileTensor[tile.dtype, tile.LayoutType, ImmOrigin(tile.origin)](
        ptr=tile.unsafe_ptr().as_imm(), layout=tile.layout
    )


@extensibility.register("kv_cache.store.paged.ragged")
struct Struct_kv_cache_store_paged:
    """Registers the `kv_cache.store.paged.ragged` graph op with the graph compiler.

    Under decode context parallelism (`dcp_size > 1`) every rank of the
    group receives the same lookup table and global `cache_lengths`; a row is
    stored only on the rank that owns its position
    (`ContextParallelLayout[dcp_size, dcp_interleave]`), at that rank's local
    slot. `dcp_rank` is a host scalar after `layer_idx`; outside a group
    (`dcp_size == 1`) the caller passes 0 and the layout never reads it.
    """

    @inline(.always)
    @staticmethod
    def execute[
        key_or_value: Int,
        v_head_dim: Int = -1,
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
    ](
        inputs: Some[Input & Fused & LoadAccess & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(inputs).dtype
        comptime kv_type = type_of(kv_blocks).dtype
        comptime assert type_of(inputs).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1

        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(inputs), UnsafeFusedView)
        var inputs_view = unsafe_fused_view(inputs)
        comptime assert conforms_to(type_of(inputs_view), Loadable)

        var paged_kv_collection = generic_get_paged_cache[
            v_head_size=v_head_dim
        ](
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime KVCacheT = paged_kv_collection.CacheType
        var cache: KVCacheT

        # A split cache's value lands after the key in the same row.
        comptime kv_params = KVCacheT.kv_params
        comptime head_dim_offset = (
            0 if key_or_value == 0 else kv_params.v_col_base()
        )
        comptime if kv_params.is_split():
            var width = (
                kv_params.k_head_size() if key_or_value
                == 0 else kv_params.v_head_size
            )
            var row_width = Int(inputs.shape()[2].value())
            if row_width != width:
                raise Error(
                    t"a split KV cache stores {width}-wide rows here, got"
                    t" {row_width}"
                )

        comptime if key_or_value == 0:
            cache = paged_kv_collection.get_key_cache(Int(layer_idx))
        else:
            cache = paged_kv_collection.get_value_cache(Int(layer_idx))

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](idx: Coord) {var inputs_view} -> SIMD[kv_type, width]:
            # The value dtype is the producer compute dtype (bf16), which need
            # not match the cache: an FP8 cache saturates on the store rather
            # than emitting NaN for out-of-range values.
            return cast_saturating[kv_type](
                rebind[SIMD[dtype, width]](
                    inputs_view.load[width=width, element_alignment=alignment](
                        idx
                    )
                )
            )

        kv_cache_store_ragged[
            head_dim_offset=head_dim_offset,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
        ](
            cache,
            inputs.shape(),
            input_row_offsets.to_tile_tensor[.uint32](),
            input_fn,
            context,
            Int(dcp_rank),
        )


@extensibility.register("kv_cache.gather_rows.ragged.paged")
struct Struct_kv_cache_gather_rows_ragged_paged:
    """Registers the `kv_cache.gather_rows.ragged.paged` graph op with the graph compiler.

    Copies the key or value rows a per-row slot list names out of one layer
    of a paged cache, one head per slot. See `nn.kv_cache_gather`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        key_or_value: Int,
    ](
        output: Some[Output & Tensor],
        slots: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(slots), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime kv_type = type_of(kv_blocks).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(slots).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var paged_kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime KVCacheT = paged_kv_collection.CacheType
        var cache: KVCacheT

        comptime if key_or_value == 0:
            cache = paged_kv_collection.get_key_cache(Int(layer_idx))
        else:
            cache = paged_kv_collection.get_value_cache(Int(layer_idx))

        kv_cache_gather_rows_ragged(
            output.to_tile_tensor[kv_type](),
            slots.to_tile_tensor[.int32](),
            row_offsets.to_tile_tensor[.uint32](),
            cache,
            context,
        )


@inline(.always)
def _hisparse_page_geometry(
    blocks: TileTensor[...], page_stride: Int, elem_bytes: Int
) -> Tuple[Int, Int]:
    """Returns a cache page's stride and data size in bytes.

    `page_stride` is the runtime input, in elements, or -1 when the pages are
    packed and the view's own stride applies.
    """
    var data = 1
    comptime for d in range(1, 6):
        data *= Int(blocks.dim[d]())
    var stride = page_stride
    if stride < 0:
        stride = Int(blocks.dynamic_stride(0))
    return (stride * elem_bytes, data * elem_bytes)


@extensibility.register("kv_cache.hisparse.resolve.paged")
struct Struct_kv_cache_hisparse_resolve_paged:
    """Registers the `kv_cache.hisparse.resolve.paged` graph op.

    Copies the indexer's physical rows and rewrites the selections on
    host-only pages to hot-buffer rows. See `kv_cache.hisparse`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        hot_pages: Int,
        num_groups: Int,
        max_misses: Int,
        hash_capacity: Int,
    ](
        resolved: Some[Output & Tensor],
        physical: Some[Input & Tensor],
        logical: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        lookup_table: Some[Input & Tensor],
        host_table: Some[Input & Tensor],
        hot_table: Some[Input & Tensor],
        group: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(resolved), TileTensorable)
        comptime assert conforms_to(type_of(physical), TileTensorable)
        comptime assert conforms_to(type_of(logical), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(host_table), TileTensorable)
        comptime assert conforms_to(type_of(hot_table), TileTensorable)
        comptime assert type_of(resolved).rank == 2
        comptime assert type_of(physical).rank == 2
        comptime assert type_of(logical).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(lookup_table).rank == 2
        comptime assert type_of(host_table).rank == 2
        comptime assert type_of(hot_table).rank == 2
        comptime kv_type = type_of(kv_blocks).dtype
        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime assert context.target.is_gpu(), "hisparse runs on the GPU"

        var out_tt = resolved.to_tile_tensor[.int32]()
        var physical_tt = physical.to_tile_tensor[.int32]()
        var logical_tt = logical.to_tile_tensor[.int32]()
        var lut_tt = lookup_table.to_tile_tensor[.uint32]()
        var host_tt = host_table.to_tile_tensor[.int32]()
        var hot_tt = hot_table.to_tile_tensor[.uint32]()
        var blocks_tt = kv_blocks.to_tile_tensor[kv_type]()
        var tokens = Int(physical_tt.dim[0]())
        var top_k = Int(physical_tt.dim[1]())
        if (
            Int(logical_tt.dim[0]()) != tokens
            or Int(logical_tt.dim[1]()) != top_k
            or Int(out_tt.dim[0]()) != tokens
            or Int(out_tt.dim[1]()) != top_k
        ):
            raise Error("hisparse resolve: physical, logical and output differ")
        if Int(hot_tt.dim[1]()) != hot_pages + 1:
            raise Error("hisparse resolve: hot table must have hot_pages + 1")
        if Int(host_tt.dim[1]()) != Int(lut_tt.dim[1]()):
            raise Error("hisparse resolve: host table width differs from LUT")
        var geometry = _hisparse_page_geometry(
            blocks_tt,
            Int(page_stride.to_tile_tensor[.int64]()[0]),
            size_of[Scalar[kv_type]](),
        )
        if tokens > 0:
            context.enqueue_copy(
                out_tt.unsafe_ptr(),
                physical_tt.unsafe_ptr().as_imm(),
                tokens * top_k,
            )
        hisparse_resolve[
            page_size, hot_pages, num_groups, max_misses, hash_capacity
        ](
            out_tt.unsafe_ptr(),
            logical_tt.unsafe_ptr().as_imm(),
            input_row_offsets.to_tile_tensor[.uint32]().unsafe_ptr().as_imm(),
            lut_tt.unsafe_ptr().as_imm(),
            host_tt.unsafe_ptr().as_imm(),
            hot_tt.unsafe_ptr().as_imm(),
            blocks_tt.unsafe_ptr().unsafe_bitcast[UInt8](),
            geometry[0],
            geometry[1],
            Int(hot_tt.dim[0]()),
            Int(lut_tt.dim[1]()),
            top_k,
            Int(group),
            context,
        )


@extensibility.register("kv_cache.hisparse.gather_group.paged")
struct Struct_kv_cache_hisparse_gather_group_paged:
    """Registers the `kv_cache.hisparse.gather_group.paged` graph op.

    Copies the last resolve's misses for consecutive layers that share one
    indexer selection in one launch: the first layer and the ``shared`` layers
    that reuse its top-k. See `kv_cache.hisparse`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        hot_pages: Int,
        num_groups: Int,
        max_misses: Int,
        hash_capacity: Int,
    ](
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        hot_table: Some[Input & Tensor],
        host_mirror: Some[Input & Tensor],
        first_layer_idx: UInt32,
        layer_count: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(hot_table), TileTensorable)
        comptime assert conforms_to(type_of(host_mirror), TileTensorable)
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(hot_table).rank == 2
        comptime assert type_of(host_mirror).rank == 1
        comptime kv_type = type_of(kv_blocks).dtype
        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime assert context.target.is_gpu(), "hisparse runs on the GPU"

        var blocks_tt = kv_blocks.to_tile_tensor[kv_type]()
        var hot_tt = hot_table.to_tile_tensor[.uint32]()
        if Int(blocks_tt.dim[1]()) != 1:
            raise Error("hisparse gather: the cache must hold one plane (MLA)")
        if Int(hot_tt.dim[1]()) != hot_pages + 1:
            raise Error("hisparse gather: hot table must have hot_pages + 1")
        comptime elem_bytes = size_of[Scalar[kv_type]]()
        var geometry = _hisparse_page_geometry(
            blocks_tt,
            Int(page_stride.to_tile_tensor[.int64]()[0]),
            elem_bytes,
        )
        var row_bytes = (
            Int(blocks_tt.dim[4]()) * Int(blocks_tt.dim[5]()) * elem_bytes
        )
        var layer_stride_bytes = Int(blocks_tt.dynamic_stride(2)) * elem_bytes
        hisparse_gather_group[
            page_size, hot_pages, num_groups, max_misses, hash_capacity
        ](
            blocks_tt.unsafe_ptr().unsafe_bitcast[UInt8](),
            host_mirror.to_tile_tensor[.uint8]().unsafe_ptr().as_imm(),
            hot_tt.unsafe_ptr().as_imm(),
            geometry[0],
            geometry[1],
            Int(first_layer_idx) * layer_stride_bytes,
            row_bytes,
            Int(layer_count),
            layer_stride_bytes,
            Int(hot_tt.dim[0]()),
            context,
        )


@extensibility.register("kv_cache.pcp_pack_rows.paged")
struct Struct_kv_cache_pcp_pack_rows_paged:
    """Registers the `kv_cache.pcp_pack_rows.paged` graph op.

    Packs the cached rows one context-parallel rank owns, as raw bytes, into
    a column window of `output`, for an all-gather over the group. See
    `nn.kv_cache_gather.kv_cache_pack_owned_rows`. The `.scaled` variant
    also packs each row's scales.
    """

    @inline(.always)
    @staticmethod
    def execute[
        col_offset: Int,
        dcp_size: Int,
        dcp_interleave: Int,
    ](
        output: Some[MutableInput & Tensor],
        row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        kv_cache_pack_owned_rows[
            scale_row_elems=0,
            col_offset=col_offset,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
        ](
            output.to_tile_tensor[.uint8](),
            row_offsets.to_tile_tensor[.uint32](),
            collection.get_key_cache(Int(layer_idx)),
            Int(dcp_rank),
            context,
        )


@extensibility.register("kv_cache.pcp_pack_rows.paged.scaled")
struct Struct_kv_cache_pcp_pack_rows_paged_scaled:
    """Registers the `kv_cache.pcp_pack_rows.paged.scaled` graph op: the
    `kv_cache.pcp_pack_rows.paged` op over a cache with a scale pool, whose
    operands arrive in the order `flatten_without_attention_dispatch_metadata`
    emits for quantized cache params."""

    @inline(.always)
    @staticmethod
    def execute[
        col_offset: Int,
        dcp_size: Int,
        dcp_interleave: Int,
    ](
        output: Some[MutableInput & Tensor],
        row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(scales_lookup_table), TileTensorable
        )
        comptime assert type_of(output).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(scales_lookup_table).rank == 2
        var collection = generic_get_paged_cache_with_scales(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            kv_scales.to_tile_tensor(),
            scales_page_stride.to_tile_tensor[.int64](),
            scales_lookup_table.to_tile_tensor[.uint32](),
        )
        kv_cache_pack_owned_rows[
            scale_row_elems=type_of(kv_scales)._shape_types[5].static_value,
            col_offset=col_offset,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
        ](
            output.to_tile_tensor[.uint8](),
            row_offsets.to_tile_tensor[.uint32](),
            collection.get_key_cache(Int(layer_idx)),
            Int(dcp_rank),
            context,
        )


@extensibility.register("kv_cache.pcp_unpack_rows.paged")
struct Struct_kv_cache_pcp_unpack_rows_paged:
    """Registers the `kv_cache.pcp_unpack_rows.paged` graph op.

    Writes a context-parallel group's all-gathered packed prefix rows into a
    cache outside any group, each at its global position. See
    `nn.kv_cache_gather.kv_cache_unpack_prefix_rows`. The `.scaled` variant
    also writes each row's scales.
    """

    @inline(.always)
    @staticmethod
    def execute[
        col_offset: Int,
        dcp_size: Int,
        dcp_interleave: Int,
    ](
        gathered: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(gathered), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(gathered).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        kv_cache_unpack_prefix_rows[
            scale_row_elems=0,
            col_offset=col_offset,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
        ](
            gathered.to_tile_tensor[.uint8](),
            row_offsets.to_tile_tensor[.uint32](),
            collection.get_key_cache(Int(layer_idx)),
            context,
        )


@extensibility.register("kv_cache.pcp_unpack_rows.paged.scaled")
struct Struct_kv_cache_pcp_unpack_rows_paged_scaled:
    """Registers the `kv_cache.pcp_unpack_rows.paged.scaled` graph op: the
    `kv_cache.pcp_unpack_rows.paged` op over a cache with a scale pool."""

    @inline(.always)
    @staticmethod
    def execute[
        col_offset: Int,
        dcp_size: Int,
        dcp_interleave: Int,
    ](
        gathered: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(gathered), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(scales_lookup_table), TileTensorable
        )
        comptime assert type_of(gathered).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(scales_lookup_table).rank == 2
        var collection = generic_get_paged_cache_with_scales(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
            kv_scales.to_tile_tensor(),
            scales_page_stride.to_tile_tensor[.int64](),
            scales_lookup_table.to_tile_tensor[.uint32](),
        )
        kv_cache_unpack_prefix_rows[
            scale_row_elems=type_of(kv_scales)._shape_types[5].static_value,
            col_offset=col_offset,
            dcp_size=dcp_size,
            dcp_interleave=dcp_interleave,
        ](
            gathered.to_tile_tensor[.uint8](),
            row_offsets.to_tile_tensor[.uint32](),
            collection.get_key_cache(Int(layer_idx)),
            context,
        )


@extensibility.register("kv_cache.store_k_scales.paged.ragged")
struct Struct_kv_cache_store_k_scales_paged:
    """Registers the `kv_cache.store_k_scales.paged.ragged` graph op with the graph compiler.

    Under decode context parallelism (`dcp_size > 1`) every rank of the
    group receives the same lookup table and global `cache_lengths`; a row is
    stored only on the rank that owns its position
    (`ContextParallelLayout[dcp_size, dcp_interleave]`), at that rank's local
    slot. `dcp_rank` is a host scalar after `layer_idx`; outside a group
    (`dcp_size == 1`) the caller passes 0 and the layout never reads it.
    """

    @inline(.always)
    @staticmethod
    def execute[
        quantization_granularity: Int,
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
    ](
        input_k_scales: Some[Input & Fused & LoadAccess & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        k_scales_blocks: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        # Resolves a request's scale pages. Pass `kv_lookup_table` itself when
        # the scales share the values' block-id space; pass a distinct table
        # when they are paged independently.
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        dcp_rank: Int32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales_blocks), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime scale_dtype = type_of(k_scales_blocks).dtype
        comptime assert type_of(input_k_scales).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(input_k_scales).dtype == scale_dtype
        comptime assert type_of(k_scales_blocks).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2

        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input_k_scales), UnsafeFusedView)
        var input_k_scales_view = unsafe_fused_view(input_k_scales)
        comptime assert conforms_to(type_of(input_k_scales_view), Loadable)

        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime head_dim = type_of(kv_blocks)._shape_types[5].static_value
        comptime num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(kv_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(num_heads, head_dim, is_mla)

        # The builder takes pointer-backed tiles; a non-pointer storage policy
        # aborts here at run time.
        var k_collection = generic_get_paged_cache_with_scales[
            cache_dtype,
            scale_dtype,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(kv_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales_blocks.to_tile_tensor()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](idx: Coord) {var input_k_scales_view} -> SIMD[scale_dtype, width]:
            return rebind[SIMD[scale_dtype, width]](
                input_k_scales_view.load[
                    width=width, element_alignment=alignment
                ](idx)
            )

        kv_cache_store_scales_ragged[
            dcp_size=dcp_size, dcp_interleave=dcp_interleave
        ](
            k_collection.get_key_cache(Int(layer_idx)),
            input_k_scales.shape(),
            input_row_offsets.to_tile_tensor[.uint32](),
            input_fn,
            context,
            Int(dcp_rank),
        )


@extensibility.register("indexer.k.quantize_store.fp8.paged.ragged")
struct Struct_indexer_k_quantize_store_fp8_paged:
    """Registers `indexer.k.quantize_store.fp8.paged.ragged`.

    Normalizes the 128 channels of each raw index key out of the merged
    projection's row (they start at `key_col_offset`) with a biased LayerNorm,
    rotates their leading `rope_dim` columns with interleaved RoPE,
    FP8-quantizes them with one E8M0 scale each, and stores the keys and their
    float32 scales in the paged indexer cache -- the chain
    `composite.reduce.layer_norm`, `rope_ragged`,
    `quantize_dynamic_scaled_float8`, `kv_cache.store.paged.ragged` and
    `kv_cache.store_k_scales.paged.ragged` run, in one launch.
    """

    @inline(.always)
    @staticmethod
    def execute[
        quantization_granularity: Int,
        rope_dim: Int,
        key_col_offset: Int,
    ](
        k: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        k_scales_blocks: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        gamma: Some[Input & Tensor],
        beta: Some[Input & Tensor],
        epsilon: Float32,
        freqs_cis: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert context.target.is_gpu(), "only valid on GPUs"
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales_blocks), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(beta), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert type_of(k).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(k_scales_blocks).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(beta).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(k).dtype == DType.bfloat16
        comptime assert type_of(kv_blocks).dtype == DType.float8_e4m3fn
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime assert type_of(k_scales_blocks).dtype == DType.float32
        comptime assert type_of(scales_page_stride).dtype == DType.int64
        comptime assert type_of(k_scales_lookup_table).dtype == DType.uint32
        comptime assert type_of(freqs_cis).dtype == DType.bfloat16
        comptime assert type_of(start_pos).dtype == DType.uint32
        # The kernel quantizes a whole 128-channel key with one scale and
        # stores it at block 0, so a finer granularity would drop scales.
        comptime assert (
            quantization_granularity == INDEX_HEAD_DIM
        ), "an indexer key takes one scale per 128 channels"
        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime head_dim = type_of(kv_blocks)._shape_types[5].static_value
        comptime num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(kv_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(num_heads, head_dim, is_mla)

        # The builder takes pointer-backed tiles; a non-pointer storage policy
        # aborts here at run time.
        var k_collection = generic_get_paged_cache_with_scales[
            DType.float8_e4m3fn,
            DType.float32,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor[.float8_e4m3fn]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(kv_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales_blocks.to_tile_tensor[.float32]()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )
        indexer_k_quantize_store[
            rope_dim=rope_dim,
            key_col_offset=key_col_offset,
            gamma_dtype=type_of(gamma).dtype,
            beta_dtype=type_of(beta).dtype,
        ](
            k_collection.get_key_cache(Int(layer_idx)),
            k.to_tile_tensor[.bfloat16](),
            gamma.to_tile_tensor(),
            beta.to_tile_tensor(),
            epsilon,
            freqs_cis.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            start_pos.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("indexer.q.ssmax_rope_quantize.fp8")
struct Struct_indexer_q_ssmax_rope_quantize_fp8:
    """Registers `indexer.q.ssmax_rope_quantize.fp8`.

    Applies SSMax to a `[rows, heads, 128]` index query, rotates the leading
    `rope_dim` columns of each head, and FP8-quantizes each head with one
    E8M0 scale, in one launch. See `nn.indexer_qk_quantize`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        rope_dim: Int,
    ](
        q_out: Some[Output & Tensor],
        scale_out: Some[Output & Tensor],
        q: Some[Input & Tensor],
        positions: Some[Input & Tensor],
        ssmax_s: Some[Input & Tensor],
        ssmax_b: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert context.target.is_gpu(), "only valid on GPUs"
        comptime assert conforms_to(type_of(q_out), TileTensorable)
        comptime assert conforms_to(type_of(scale_out), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(positions), TileTensorable)
        comptime assert conforms_to(type_of(ssmax_s), TileTensorable)
        comptime assert conforms_to(type_of(ssmax_b), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert type_of(q_out).rank == 3
        comptime assert type_of(scale_out).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(positions).rank == 1
        comptime assert type_of(ssmax_s).rank == 1
        comptime assert type_of(ssmax_b).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(q_out).dtype == DType.float8_e4m3fn
        comptime assert type_of(scale_out).dtype == DType.float8_e8m0fnu
        comptime assert type_of(q).dtype == DType.bfloat16
        comptime assert type_of(positions).dtype == DType.uint32
        comptime assert type_of(ssmax_s).dtype == DType.bfloat16
        comptime assert type_of(ssmax_b).dtype == DType.bfloat16
        comptime assert type_of(freqs_cis).dtype == DType.bfloat16
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(start_pos).dtype == DType.uint32
        indexer_q_ssmax_rope_quantize[rope_dim](
            q_out.to_tile_tensor[.float8_e4m3fn](),
            scale_out.to_tile_tensor[.float8_e8m0fnu](),
            q.to_tile_tensor[.bfloat16](),
            positions.to_tile_tensor[.uint32](),
            ssmax_s.to_tile_tensor[.bfloat16](),
            ssmax_b.to_tile_tensor[.bfloat16](),
            freqs_cis.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            start_pos.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("indexer.qk.ssmax_rope_quantize_store.fp8.paged.ragged")
struct Struct_indexer_qk_ssmax_rope_quantize_store_fp8_paged:
    """Registers `indexer.qk.ssmax_rope_quantize_store.fp8.paged.ragged`.

    Runs `indexer.q.ssmax_rope_quantize.fp8` and
    `indexer.k.quantize_store.fp8.paged.ragged` on the same rows in one
    launch, bit for bit. See `nn.indexer_qk_quantize`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        quantization_granularity: Int,
        rope_dim: Int,
        key_col_offset: Int,
    ](
        q_out: Some[Output & Tensor],
        scale_out: Some[Output & Tensor],
        q: Some[Input & Tensor],
        positions: Some[Input & Tensor],
        ssmax_s: Some[Input & Tensor],
        ssmax_b: Some[Input & Tensor],
        k: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        k_scales_blocks: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        gamma: Some[Input & Tensor],
        beta: Some[Input & Tensor],
        epsilon: Float32,
        freqs_cis: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert context.target.is_gpu(), "only valid on GPUs"
        comptime assert conforms_to(type_of(q_out), TileTensorable)
        comptime assert conforms_to(type_of(scale_out), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(positions), TileTensorable)
        comptime assert conforms_to(type_of(ssmax_s), TileTensorable)
        comptime assert conforms_to(type_of(ssmax_b), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales_blocks), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(beta), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert type_of(q_out).rank == 3
        comptime assert type_of(scale_out).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(k).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(k_scales_blocks).rank == 6
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(beta).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(kv_blocks).dtype == DType.float8_e4m3fn
        comptime assert type_of(k_scales_blocks).dtype == DType.float32
        comptime assert (
            quantization_granularity == INDEX_HEAD_DIM
        ), "an indexer key takes one scale per 128 channels"
        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime head_dim = type_of(kv_blocks)._shape_types[5].static_value
        comptime num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(kv_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(num_heads, head_dim, is_mla)
        var k_collection = generic_get_paged_cache_with_scales[
            DType.float8_e4m3fn,
            DType.float32,
            kv_params,
            page_size,
            quantization_granularity,
        ](
            _mut_pointer_tile(kv_blocks.to_tile_tensor[.float8_e4m3fn]()),
            _imm_pointer_tile(page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(cache_lengths.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(kv_lookup_table.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_prompt_length.to_tile_tensor[.uint32]()),
            _imm_pointer_tile(max_cache_length.to_tile_tensor[.uint32]()),
            _mut_pointer_tile(k_scales_blocks.to_tile_tensor[.float32]()),
            _imm_pointer_tile(scales_page_stride.to_tile_tensor[.int64]()),
            _imm_pointer_tile(k_scales_lookup_table.to_tile_tensor[.uint32]()),
        )
        indexer_qk_ssmax_rope_quantize_store[
            rope_dim=rope_dim,
            key_col_offset=key_col_offset,
            gamma_dtype=type_of(gamma).dtype,
            beta_dtype=type_of(beta).dtype,
        ](
            q_out.to_tile_tensor[.float8_e4m3fn](),
            scale_out.to_tile_tensor[.float8_e8m0fnu](),
            q.to_tile_tensor[.bfloat16](),
            positions.to_tile_tensor[.uint32](),
            ssmax_s.to_tile_tensor[.bfloat16](),
            ssmax_b.to_tile_tensor[.bfloat16](),
            k_collection.get_key_cache(Int(layer_idx)),
            k.to_tile_tensor[.bfloat16](),
            gamma.to_tile_tensor(),
            beta.to_tile_tensor(),
            epsilon,
            freqs_cis.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            start_pos.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("indexer.q.rope_quantize.fp8")
struct Struct_indexer_q_rope_quantize_fp8:
    """Registers `indexer.q.rope_quantize.fp8`.

    Rotates the leading `rope_dim` columns of each head of a `[rows, heads,
    128]` index query and FP8-quantizes each head, writing its power-of-two
    scale as float32, in one launch: `indexer.q.ssmax_rope_quantize.fp8` for
    an indexer without SSMax. See `nn.indexer_qk_quantize`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        rope_dim: Int,
    ](
        q_out: Some[Output & Tensor],
        scale_out: Some[Output & Tensor],
        q: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert context.target.is_gpu(), "only valid on GPUs"
        comptime assert conforms_to(type_of(q_out), TileTensorable)
        comptime assert conforms_to(type_of(scale_out), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert type_of(q_out).rank == 3
        comptime assert type_of(scale_out).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(q_out).dtype == DType.float8_e4m3fn
        comptime assert type_of(scale_out).dtype == DType.float32
        comptime assert type_of(q).dtype == DType.bfloat16
        comptime assert type_of(freqs_cis).dtype == DType.bfloat16
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(start_pos).dtype == DType.uint32
        indexer_q_rope_quantize[rope_dim](
            q_out.to_tile_tensor[.float8_e4m3fn](),
            scale_out.to_tile_tensor[.float32](),
            q.to_tile_tensor[.bfloat16](),
            freqs_cis.to_tile_tensor[.bfloat16](),
            input_row_offsets.to_tile_tensor[.uint32](),
            start_pos.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("indexer.q.rope_weights_quantize.fp8")
struct Struct_indexer_q_rope_weights_quantize_fp8:
    """Registers `indexer.q.rope_weights_quantize.fp8`.

    Rotates `rope_dim` columns of each head of a `[rows, heads, 128]` index
    query (the trailing ones with `rope_tail`) in the RoPE table's dtype,
    FP8-quantizes each head, and writes each head's scoring weight times its
    scale, in one launch. The FP8 query may repeat the heads to a wider
    scorer, whose extra heads take a zero weight. See
    `nn.indexer_qk_quantize`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        rope_dim: Int,
        rope_tail: Bool,
    ](
        q_out: Some[Output & Tensor],
        weights_out: Some[Output & Tensor],
        q: Some[Input & Tensor],
        head_weights: Some[Input & Tensor],
        weight_scale: Float32,
        freqs_cis: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert context.target.is_gpu(), "only valid on GPUs"
        comptime assert conforms_to(type_of(q_out), TileTensorable)
        comptime assert conforms_to(type_of(weights_out), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(head_weights), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert type_of(q_out).rank == 3
        comptime assert type_of(weights_out).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(head_weights).rank == 2
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(q_out).dtype == DType.float8_e4m3fn
        comptime assert type_of(weights_out).dtype == DType.float32
        comptime assert type_of(q).dtype == DType.bfloat16
        comptime assert type_of(head_weights).dtype == DType.bfloat16
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(start_pos).dtype == DType.uint32
        indexer_q_rope_weights_quantize[rope_dim, rope_tail](
            q_out.to_tile_tensor[.float8_e4m3fn](),
            weights_out.to_tile_tensor[.float32](),
            q.to_tile_tensor[.bfloat16](),
            head_weights.to_tile_tensor[.bfloat16](),
            weight_scale,
            freqs_cis.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            start_pos.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("kv_cache.store.paged.padded")
struct Struct_kv_cache_store_padded:
    """Registers the `kv_cache.store.paged.padded` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        key_or_value: Int
    ](
        inputs: Some[Input & Fused & LoadAccess & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        valid_lengths: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(valid_lengths), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(inputs).rank == 4
        comptime assert type_of(inputs).dtype == dtype
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(valid_lengths).rank == 1
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(inputs), UnsafeFusedView)
        var inputs_view = unsafe_fused_view(inputs)
        comptime assert conforms_to(type_of(inputs_view), Loadable)

        var paged_kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        comptime KVCacheT = paged_kv_collection.CacheType
        var cache: KVCacheT

        comptime if key_or_value == 0:
            cache = paged_kv_collection.get_key_cache(Int(layer_idx))
        else:
            cache = paged_kv_collection.get_value_cache(Int(layer_idx))

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](idx: Coord) {var inputs_view} -> SIMD[dtype, width]:
            comptime assert idx.rank == 4
            return rebind[SIMD[dtype, width]](
                inputs_view.load[width=width, element_alignment=alignment](idx)
            )

        kv_cache_store_padded(
            cache,
            inputs.shape(),
            valid_lengths.to_tile_tensor[.uint32](),
            input_fn,
            context,
        )


@extensibility.register("kv_cache.rms_norm.ragged.paged")
struct Struct_rms_norm_kv_cache_ragged_paged:
    """Registers the `kv_cache.rms_norm.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        multiply_before_cast: Bool,
        per_head_norm: Bool,
        //,
        epsilon: Float32,
        weight_offset: Float32,
    ](
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        layer_idx: UInt32,
        total_seq_len: UInt32,
        input_row_offsets: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        rms_norm_kv_cache_ragged_paged[
            multiply_before_cast=multiply_before_cast,
            per_head_norm=per_head_norm,
            epsilon=epsilon,
            weight_offset=weight_offset,
        ](
            kv_collection,
            gamma.to_tile_tensor(),
            layer_idx,
            total_seq_len,
            input_row_offsets.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("kv_cache.fused_qk_rms_norm.ragged.paged")
struct Struct_fused_qk_rms_norm_ragged_paged:
    """Registers the `kv_cache.fused_qk_rms_norm.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        multiply_before_cast: Bool,
        //,
    ](
        q_output: Some[Output & Tensor],
        q_proj: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        epsilon: Float32,
        layer_idx: UInt32,
        weight_offset: Scalar[dtype=dtype],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_output), TileTensorable)
        comptime assert conforms_to(type_of(q_proj), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert type_of(q_output).rank == 3
        comptime assert type_of(q_proj).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        fused_qk_rms_norm_ragged_paged[
            multiply_before_cast=multiply_before_cast,
        ](
            q_proj.to_tile_tensor[dtype](),
            kv_collection,
            q_gamma.to_tile_tensor[dtype](),
            k_gamma.to_tile_tensor[dtype](),
            epsilon,
            weight_offset,
            layer_idx,
            input_row_offsets.to_tile_tensor[.uint32](),
            q_output.to_tile_tensor[dtype](),
            context,
        )


@extensibility.register("kv_cache.fused_qk_rms_norm_rope.ragged.paged")
struct Struct_fused_qk_rms_norm_rope_ragged_paged[interleaved: Bool]:
    """Registers the `kv_cache.fused_qk_rms_norm_rope.ragged.paged` graph op with the graph compiler.

    Parameters:
        interleaved: When true, RoPE rotates adjacent element pairs; when
            false, rotates pairs separated by half the head dimension.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        multiply_before_cast: Bool,
        //,
    ](
        q_output: Some[Output & Tensor],
        q_proj: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        epsilon: Float32,
        layer_idx: UInt32,
        weight_offset: Scalar[dtype=dtype],
        context: DeviceContext,
    ) raises:
        # `q_proj` is a fused input, so any elementwise/view producer
        # feeding it (e.g. a `slice` + `reshape` that carves Q out of a combined
        # `[Q | IndexQ]` matmul output) is folded into the Q read lambda by the
        # graph compiler's input-prologue fusion. When there is no producer to
        # fuse, the fused load degrades to a plain strided load, so the
        # default rank-3 Q-projection path is unchanged.
        comptime assert conforms_to(type_of(q_output), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert type_of(q_output).rank == 3
        comptime assert type_of(q_proj).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime q_out_dtype = type_of(q_output).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime assert type_of(q_proj).dtype == dtype
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert conforms_to(type_of(q_proj), UnsafeFusedView)
        var q_view = unsafe_fused_view(q_proj)
        comptime assert conforms_to(type_of(q_view), Loadable)

        @inline(.always)
        def q_input_fn[
            width: Int, alignment: Int
        ](token: Int, head: Int, col: Int) {var q_view} -> SIMD[dtype, width]:
            return rebind[SIMD[dtype, width]](
                q_view.load[width=width, element_alignment=alignment](
                    Coord(token, head, col)
                )
            )

        fused_qk_rms_norm_rope_ragged_paged[
            multiply_before_cast=multiply_before_cast,
            interleaved=Self.interleaved,
        ](
            kv_collection,
            q_input_fn,
            q_gamma.to_tile_tensor[dtype](),
            k_gamma.to_tile_tensor[dtype](),
            freqs_cis.to_tile_tensor[freq_dtype](),
            epsilon,
            weight_offset,
            layer_idx,
            input_row_offsets.to_tile_tensor[.uint32](),
            q_output.to_tile_tensor[q_out_dtype](),
            context,
        )


@extensibility.register("kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual")
struct Struct_fused_qk_rms_norm_rope_ragged_paged_dual[interleaved: Bool]:
    """Registers `kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual` with the graph compiler.

    Fuses the two back-to-back `kv_cache.fused_qk_rms_norm_rope.ragged.paged` launches
    that a MiniMax-M3 sparse layer fires (main GQA attention + lightning
    indexer) into one kernel. Both bands read (disjoint) slices of the same
    combined QKV+IndexQ matmul output via their own fused Q read lambda; each band writes its Q to a separate DPS output and its K back into
    its own paged cache.

    Parameters:
        interleaved: When true, RoPE rotates adjacent element pairs; when
            false, rotates pairs separated by half the head dimension. Shared by
            both bands (they use the same rope table).
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        multiply_before_cast: Bool,
        //,
    ](
        q_main_output: Some[Output & Tensor],
        q_index_output: Some[Output & Tensor],
        q_main_proj: Some[Input & Fused & LoadAccess & Tensor],
        q_index_proj: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        main_kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        main_cache_lengths: Some[Input & Tensor],
        main_kv_lookup_table: Some[Input & Tensor],
        main_max_prompt_length: Some[Input & Tensor],
        main_max_cache_length: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        q_main_gamma: Some[Input & Tensor],
        k_main_gamma: Some[Input & Tensor],
        q_index_gamma: Some[Input & Tensor],
        k_index_gamma: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        main_epsilon: Float32,
        index_epsilon: Float32,
        layer_idx: UInt32,
        weight_offset: Scalar[dtype=dtype],
        context: DeviceContext,
    ) raises:
        # `q_main_proj` / `q_index_proj` are fused inputs, so the
        # slice+reshape that carves each band's Q out of the combined
        # `[Q | IndexQ]` matmul output folds into that band's read lambda.
        comptime assert conforms_to(type_of(q_main_output), TileTensorable)
        comptime assert conforms_to(type_of(q_index_output), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(main_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(main_cache_lengths), TileTensorable)
        comptime assert conforms_to(
            type_of(main_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_max_cache_length), TileTensorable
        )
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime assert conforms_to(type_of(q_main_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_main_gamma), TileTensorable)
        comptime assert conforms_to(type_of(q_index_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_index_gamma), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert type_of(q_main_output).rank == 3
        comptime assert type_of(q_index_output).rank == 3
        comptime assert type_of(q_main_proj).rank == 3
        comptime assert type_of(q_index_proj).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(main_kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(main_cache_lengths).rank == 1
        comptime assert type_of(main_kv_lookup_table).rank == 2
        comptime assert type_of(main_max_prompt_length).rank == 1
        comptime assert type_of(main_max_cache_length).rank == 1
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_cache_length).rank == 1
        comptime assert type_of(q_main_gamma).rank == 1
        comptime assert type_of(k_main_gamma).rank == 1
        comptime assert type_of(q_index_gamma).rank == 1
        comptime assert type_of(k_index_gamma).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime q_main_out_dtype = type_of(q_main_output).dtype
        comptime q_index_out_dtype = type_of(q_index_output).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime assert type_of(q_main_proj).dtype == dtype
        comptime assert type_of(q_index_proj).dtype == dtype
        var main_kv_collection = generic_get_paged_cache(
            main_kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            main_cache_lengths.to_tile_tensor[.uint32](),
            main_kv_lookup_table.to_tile_tensor[.uint32](),
            main_max_prompt_length.to_tile_tensor[.uint32](),
            main_max_cache_length.to_tile_tensor[.uint32](),
        )
        var index_kv_collection = generic_get_paged_cache(
            index_kv_blocks.to_tile_tensor(),
            index_page_stride.to_tile_tensor[.int64](),
            index_cache_lengths.to_tile_tensor[.uint32](),
            index_kv_lookup_table.to_tile_tensor[.uint32](),
            index_max_prompt_length.to_tile_tensor[.uint32](),
            index_max_cache_length.to_tile_tensor[.uint32](),
        )

        comptime assert conforms_to(type_of(q_main_proj), UnsafeFusedView)
        var q_main_view = unsafe_fused_view(q_main_proj)
        comptime assert conforms_to(type_of(q_main_view), Loadable)
        comptime assert conforms_to(type_of(q_index_proj), UnsafeFusedView)
        var q_index_view = unsafe_fused_view(q_index_proj)
        comptime assert conforms_to(type_of(q_index_view), Loadable)

        @inline(.always)
        def main_q_input_fn[
            width: Int, alignment: Int
        ](token: Int, head: Int, col: Int) {var q_main_view} -> SIMD[
            dtype, width
        ]:
            return rebind[SIMD[dtype, width]](
                q_main_view.load[width=width, element_alignment=alignment](
                    Coord(token, head, col)
                )
            )

        @inline(.always)
        def index_q_input_fn[
            width: Int, alignment: Int
        ](token: Int, head: Int, col: Int) {var q_index_view} -> SIMD[
            dtype, width
        ]:
            return rebind[SIMD[dtype, width]](
                q_index_view.load[width=width, element_alignment=alignment](
                    Coord(token, head, col)
                )
            )

        fused_dual_qk_rms_norm_rope_ragged_paged[
            multiply_before_cast=multiply_before_cast,
            interleaved=Self.interleaved,
        ](
            main_kv_collection,
            index_kv_collection,
            q_main_gamma.to_tile_tensor[dtype](),
            k_main_gamma.to_tile_tensor[dtype](),
            q_index_gamma.to_tile_tensor[dtype](),
            k_index_gamma.to_tile_tensor[dtype](),
            freqs_cis.to_tile_tensor[freq_dtype](),
            main_epsilon,
            index_epsilon,
            weight_offset,
            layer_idx,
            input_row_offsets.to_tile_tensor[.uint32](),
            main_q_input_fn,
            index_q_input_fn,
            q_main_output.to_tile_tensor[q_main_out_dtype](),
            q_index_output.to_tile_tensor[q_index_out_dtype](),
            context,
        )


@inline(.always)
def load_staged_row[
    width: Int, alignment: Int
](proj: Some[Loadable], token: Int, head: Int, col: Int) -> SIMD[
    type_of(proj).dtype, width
]:
    """Reads `width` elements of one staged `[token, head, col]` row.

    Parameters:
        width: Number of elements to read.
        alignment: Alignment of the read, in elements.

    Args:
        proj: The staged projection's access-enabled fused view.
        token: Ragged token index.
        head: Head index.
        col: First column to read.

    Returns:
        The `width` elements starting at `[token, head, col]`.
    """
    return proj.load[width=width, element_alignment=alignment](
        Coord(token, head, col)
    )


@inline(.always)
def fused_dual_qk_rms_norm_rope_nvfp4_from_graph[
    dtype: DType,
    main_collection_t: KVCollectionT,
    index_collection_t: KVCollectionT,
    //,
    multiply_before_cast: Bool,
    interleaved: Bool,
](
    q_main_output: Some[Output & Tensor],
    q_index_output: Some[Output & Tensor],
    q_main_proj: Some[Input & Fused & LoadAccess & Tensor],
    k_main_proj: Some[Input & Fused & LoadAccess & Tensor],
    v_main_proj: Some[Input & Fused & LoadAccess & Tensor],
    q_index_proj: Some[Input & Fused & LoadAccess & Tensor],
    k_index_proj: Some[Input & Fused & LoadAccess & Tensor],
    input_row_offsets: Some[Input & Tensor],
    main_kv_collection: main_collection_t,
    index_kv_collection: index_collection_t,
    q_main_gamma: Some[Input & Tensor],
    k_main_gamma: Some[Input & Tensor],
    q_index_gamma: Some[Input & Tensor],
    k_index_gamma: Some[Input & Tensor],
    freqs_cis: Some[Input & Tensor],
    main_epsilon: Float32,
    index_epsilon: Float32,
    layer_idx: UInt32,
    weight_offset: Scalar[dtype=dtype],
    context: DeviceContext,
) raises:
    """Runs `fused_dual_qk_rms_norm_rope_nvfp4_ragged_paged` from graph
    operands, once the ops have built their cache collections.

    Parameters:
        dtype: Staging and gamma dtype.
        main_collection_t: Main cache collection type.
        index_collection_t: Index-K cache collection type.
        multiply_before_cast: RMSNorm rounding order.
        interleaved: Whether RoPE rotates adjacent pairs.

    Args:
        q_main_output: Normed and roped main Q.
        q_index_output: Normed and roped IndexQ.
        q_main_proj: Staged main Q.
        k_main_proj: Staged main K.
        v_main_proj: Staged main V.
        q_index_proj: Staged IndexQ.
        k_index_proj: Staged IndexK.
        input_row_offsets: Ragged row offsets.
        main_kv_collection: Main cache.
        index_kv_collection: Index-K cache.
        q_main_gamma: Main Q RMSNorm weight.
        k_main_gamma: Main K RMSNorm weight.
        q_index_gamma: IndexQ RMSNorm weight.
        k_index_gamma: IndexK RMSNorm weight.
        freqs_cis: RoPE table.
        main_epsilon: Main RMSNorm epsilon.
        index_epsilon: Indexer RMSNorm epsilon.
        layer_idx: Layer index.
        weight_offset: RMSNorm weight offset.
        context: Device context.
    """
    comptime assert conforms_to(type_of(q_main_output), TileTensorable)
    comptime assert conforms_to(type_of(q_index_output), TileTensorable)
    comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
    comptime assert conforms_to(type_of(q_main_gamma), TileTensorable)
    comptime assert conforms_to(type_of(k_main_gamma), TileTensorable)
    comptime assert conforms_to(type_of(q_index_gamma), TileTensorable)
    comptime assert conforms_to(type_of(k_index_gamma), TileTensorable)
    comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
    comptime assert type_of(q_main_output).rank == 3
    comptime assert type_of(q_index_output).rank == 3
    comptime assert type_of(q_main_proj).rank == 3
    comptime assert type_of(k_main_proj).rank == 3
    comptime assert type_of(v_main_proj).rank == 3
    comptime assert type_of(q_index_proj).rank == 3
    comptime assert type_of(k_index_proj).rank == 3
    comptime assert type_of(input_row_offsets).rank == 1
    comptime assert type_of(q_main_gamma).rank == 1
    comptime assert type_of(k_main_gamma).rank == 1
    comptime assert type_of(q_index_gamma).rank == 1
    comptime assert type_of(k_index_gamma).rank == 1
    comptime assert type_of(freqs_cis).rank == 2
    comptime q_main_out_dtype = type_of(q_main_output).dtype
    comptime q_index_out_dtype = type_of(q_index_output).dtype
    comptime freq_dtype = type_of(freqs_cis).dtype
    comptime assert type_of(q_main_proj).dtype == dtype
    comptime assert conforms_to(type_of(q_main_proj), UnsafeFusedView)
    var q_main_view = unsafe_fused_view(q_main_proj)
    comptime assert conforms_to(type_of(q_main_view), Loadable)
    comptime assert type_of(k_main_proj).dtype == dtype
    comptime assert conforms_to(type_of(k_main_proj), UnsafeFusedView)
    var k_main_view = unsafe_fused_view(k_main_proj)
    comptime assert conforms_to(type_of(k_main_view), Loadable)
    comptime assert type_of(v_main_proj).dtype == dtype
    comptime assert conforms_to(type_of(v_main_proj), UnsafeFusedView)
    var v_main_view = unsafe_fused_view(v_main_proj)
    comptime assert conforms_to(type_of(v_main_view), Loadable)
    comptime assert type_of(q_index_proj).dtype == dtype
    comptime assert conforms_to(type_of(q_index_proj), UnsafeFusedView)
    var q_index_view = unsafe_fused_view(q_index_proj)
    comptime assert conforms_to(type_of(q_index_view), Loadable)
    comptime assert type_of(k_index_proj).dtype == dtype
    comptime assert conforms_to(type_of(k_index_proj), UnsafeFusedView)
    var k_index_view = unsafe_fused_view(k_index_proj)
    comptime assert conforms_to(type_of(k_index_view), Loadable)

    @inline(.always)
    def q_main_fn[
        width: Int, alignment: Int
    ](token: Int, head: Int, col: Int) {var q_main_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            load_staged_row[width, alignment](q_main_view, token, head, col)
        )

    @inline(.always)
    def k_main_fn[
        width: Int, alignment: Int
    ](token: Int, head: Int, col: Int) {var k_main_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            load_staged_row[width, alignment](k_main_view, token, head, col)
        )

    @inline(.always)
    def v_main_fn[
        width: Int, alignment: Int
    ](token: Int, head: Int, col: Int) {var v_main_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            load_staged_row[width, alignment](v_main_view, token, head, col)
        )

    @inline(.always)
    def q_index_fn[
        width: Int, alignment: Int
    ](token: Int, head: Int, col: Int) {var q_index_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            load_staged_row[width, alignment](q_index_view, token, head, col)
        )

    @inline(.always)
    def k_index_fn[
        width: Int, alignment: Int
    ](token: Int, head: Int, col: Int) {var k_index_view} -> SIMD[dtype, width]:
        return rebind[SIMD[dtype, width]](
            load_staged_row[width, alignment](k_index_view, token, head, col)
        )

    fused_dual_qk_rms_norm_rope_nvfp4_ragged_paged[
        multiply_before_cast=multiply_before_cast,
        interleaved=interleaved,
    ](
        main_kv_collection,
        index_kv_collection,
        q_main_gamma.to_tile_tensor[dtype](),
        k_main_gamma.to_tile_tensor[dtype](),
        q_index_gamma.to_tile_tensor[dtype](),
        k_index_gamma.to_tile_tensor[dtype](),
        freqs_cis.to_tile_tensor[freq_dtype](),
        main_epsilon,
        index_epsilon,
        weight_offset,
        layer_idx,
        input_row_offsets.to_tile_tensor[.uint32](),
        q_main_fn,
        k_main_fn,
        v_main_fn,
        q_index_fn,
        k_index_fn,
        q_main_output.to_tile_tensor[q_main_out_dtype](),
        q_index_output.to_tile_tensor[q_index_out_dtype](),
        context,
    )


@extensibility.register(
    "kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual.nvfp4"
)
struct Struct_fused_qk_rms_norm_rope_ragged_paged_dual_nvfp4[interleaved: Bool]:
    """Registers `kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual.nvfp4` with the graph compiler.

    The dual MiniMax-M3 RMSNorm+RoPE op for a main cache with scales, which
    the projection leaves unwritten. Q, K, V, IndexQ and IndexK all come from
    staging through fused read lambdas. K and V are written to the
    main cache (NVFP4 when its dtype is `uint8`), IndexK to the index cache.
    The main cache's operands are in the order
    `flatten_without_attention_dispatch_metadata` emits for quantized params.

    Parameters:
        interleaved: When true, RoPE rotates adjacent element pairs; when
            false, rotates pairs separated by half the head dimension.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        multiply_before_cast: Bool,
        //,
    ](
        q_main_output: Some[Output & Tensor],
        q_index_output: Some[Output & Tensor],
        q_main_proj: Some[Input & Fused & LoadAccess & Tensor],
        k_main_proj: Some[Input & Fused & LoadAccess & Tensor],
        v_main_proj: Some[Input & Fused & LoadAccess & Tensor],
        q_index_proj: Some[Input & Fused & LoadAccess & Tensor],
        k_index_proj: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        main_kv_blocks: Some[MutableInput & Tensor],
        main_page_stride: Some[Input & Tensor],
        main_cache_lengths: Some[Input & Tensor],
        main_kv_lookup_table: Some[Input & Tensor],
        main_max_prompt_length: Some[Input & Tensor],
        main_max_cache_length: Some[Input & Tensor],
        main_kv_scales: Some[MutableInput & Tensor],
        main_scales_page_stride: Some[Input & Tensor],
        main_scales_lookup_table: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        q_main_gamma: Some[Input & Tensor],
        k_main_gamma: Some[Input & Tensor],
        q_index_gamma: Some[Input & Tensor],
        k_index_gamma: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        main_epsilon: Float32,
        index_epsilon: Float32,
        layer_idx: UInt32,
        weight_offset: Scalar[dtype=dtype],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(main_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(main_page_stride), TileTensorable)
        comptime assert conforms_to(type_of(main_cache_lengths), TileTensorable)
        comptime assert conforms_to(
            type_of(main_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_max_cache_length), TileTensorable
        )
        comptime assert conforms_to(type_of(main_kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(main_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(main_kv_blocks).rank == 6
        comptime assert type_of(main_page_stride).rank == 1
        comptime assert type_of(main_cache_lengths).rank == 1
        comptime assert type_of(main_kv_lookup_table).rank == 2
        comptime assert type_of(main_max_prompt_length).rank == 1
        comptime assert type_of(main_max_cache_length).rank == 1
        comptime assert type_of(main_kv_scales).rank == 6
        comptime assert type_of(main_scales_page_stride).rank == 1
        comptime assert type_of(main_scales_lookup_table).rank == 2
        var main_kv_collection = generic_get_paged_cache_with_scales(
            main_kv_blocks.to_tile_tensor(),
            main_page_stride.to_tile_tensor[.int64](),
            main_cache_lengths.to_tile_tensor[.uint32](),
            main_kv_lookup_table.to_tile_tensor[.uint32](),
            main_max_prompt_length.to_tile_tensor[.uint32](),
            main_max_cache_length.to_tile_tensor[.uint32](),
            main_kv_scales.to_tile_tensor(),
            main_scales_page_stride.to_tile_tensor[.int64](),
            main_scales_lookup_table.to_tile_tensor[.uint32](),
        )
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_cache_length).rank == 1
        var index_kv_collection = generic_get_paged_cache(
            index_kv_blocks.to_tile_tensor(),
            index_page_stride.to_tile_tensor[.int64](),
            index_cache_lengths.to_tile_tensor[.uint32](),
            index_kv_lookup_table.to_tile_tensor[.uint32](),
            index_max_prompt_length.to_tile_tensor[.uint32](),
            index_max_cache_length.to_tile_tensor[.uint32](),
        )

        fused_dual_qk_rms_norm_rope_nvfp4_from_graph[
            multiply_before_cast=multiply_before_cast,
            interleaved=Self.interleaved,
        ](
            q_main_output,
            q_index_output,
            q_main_proj,
            k_main_proj,
            v_main_proj,
            q_index_proj,
            k_index_proj,
            input_row_offsets,
            main_kv_collection,
            index_kv_collection,
            q_main_gamma,
            k_main_gamma,
            q_index_gamma,
            k_index_gamma,
            freqs_cis,
            main_epsilon,
            index_epsilon,
            layer_idx,
            weight_offset,
            context,
        )


@extensibility.register(
    "kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual.nvfp4.nvfp4_index"
)
struct Struct_fused_qk_rms_norm_rope_ragged_paged_dual_nvfp4_nvfp4_index[
    interleaved: Bool
]:
    """Registers `kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual.nvfp4.nvfp4_index` with the graph compiler.

    `kv_cache.fused_qk_rms_norm_rope.ragged.paged.dual.nvfp4` for an index-K cache
    that has scales too: IndexK is written as NVFP4 like the main K.

    The dual MiniMax-M3 RMSNorm+RoPE op for a main cache with scales, which
    the projection leaves unwritten. Q, K, V, IndexQ and IndexK all come from
    staging through fused read lambdas. K and V are written to the
    main cache (NVFP4 when its dtype is `uint8`), IndexK to the index cache.
    The main cache's operands are in the order
    `flatten_without_attention_dispatch_metadata` emits for quantized params.

    Parameters:
        interleaved: When true, RoPE rotates adjacent element pairs; when
            false, rotates pairs separated by half the head dimension.
    """

    @inline(.always)
    @staticmethod
    def execute[
        dtype: DType,
        multiply_before_cast: Bool,
        //,
    ](
        q_main_output: Some[Output & Tensor],
        q_index_output: Some[Output & Tensor],
        q_main_proj: Some[Input & Fused & LoadAccess & Tensor],
        k_main_proj: Some[Input & Fused & LoadAccess & Tensor],
        v_main_proj: Some[Input & Fused & LoadAccess & Tensor],
        q_index_proj: Some[Input & Fused & LoadAccess & Tensor],
        k_index_proj: Some[Input & Fused & LoadAccess & Tensor],
        input_row_offsets: Some[Input & Tensor],
        main_kv_blocks: Some[MutableInput & Tensor],
        main_page_stride: Some[Input & Tensor],
        main_cache_lengths: Some[Input & Tensor],
        main_kv_lookup_table: Some[Input & Tensor],
        main_max_prompt_length: Some[Input & Tensor],
        main_max_cache_length: Some[Input & Tensor],
        main_kv_scales: Some[MutableInput & Tensor],
        main_scales_page_stride: Some[Input & Tensor],
        main_scales_lookup_table: Some[Input & Tensor],
        index_kv_blocks: Some[MutableInput & Tensor],
        index_page_stride: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_kv_lookup_table: Some[Input & Tensor],
        index_max_prompt_length: Some[Input & Tensor],
        index_max_cache_length: Some[Input & Tensor],
        index_kv_scales: Some[MutableInput & Tensor],
        index_scales_page_stride: Some[Input & Tensor],
        index_scales_lookup_table: Some[Input & Tensor],
        q_main_gamma: Some[Input & Tensor],
        k_main_gamma: Some[Input & Tensor],
        q_index_gamma: Some[Input & Tensor],
        k_index_gamma: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        main_epsilon: Float32,
        index_epsilon: Float32,
        layer_idx: UInt32,
        weight_offset: Scalar[dtype=dtype],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(main_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(main_page_stride), TileTensorable)
        comptime assert conforms_to(type_of(main_cache_lengths), TileTensorable)
        comptime assert conforms_to(
            type_of(main_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_max_cache_length), TileTensorable
        )
        comptime assert conforms_to(type_of(main_kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(main_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(main_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(main_kv_blocks).rank == 6
        comptime assert type_of(main_page_stride).rank == 1
        comptime assert type_of(main_cache_lengths).rank == 1
        comptime assert type_of(main_kv_lookup_table).rank == 2
        comptime assert type_of(main_max_prompt_length).rank == 1
        comptime assert type_of(main_max_cache_length).rank == 1
        comptime assert type_of(main_kv_scales).rank == 6
        comptime assert type_of(main_scales_page_stride).rank == 1
        comptime assert type_of(main_scales_lookup_table).rank == 2
        var main_kv_collection = generic_get_paged_cache_with_scales(
            main_kv_blocks.to_tile_tensor(),
            main_page_stride.to_tile_tensor[.int64](),
            main_cache_lengths.to_tile_tensor[.uint32](),
            main_kv_lookup_table.to_tile_tensor[.uint32](),
            main_max_prompt_length.to_tile_tensor[.uint32](),
            main_max_cache_length.to_tile_tensor[.uint32](),
            main_kv_scales.to_tile_tensor(),
            main_scales_page_stride.to_tile_tensor[.int64](),
            main_scales_lookup_table.to_tile_tensor[.uint32](),
        )
        comptime assert conforms_to(type_of(index_kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(index_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(index_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_kv_lookup_table), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_max_cache_length), TileTensorable
        )
        comptime assert conforms_to(type_of(index_kv_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(index_scales_page_stride), TileTensorable
        )
        comptime assert conforms_to(
            type_of(index_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(index_kv_blocks).rank == 6
        comptime assert type_of(index_page_stride).rank == 1
        comptime assert type_of(index_cache_lengths).rank == 1
        comptime assert type_of(index_kv_lookup_table).rank == 2
        comptime assert type_of(index_max_prompt_length).rank == 1
        comptime assert type_of(index_max_cache_length).rank == 1
        comptime assert type_of(index_kv_scales).rank == 6
        comptime assert type_of(index_scales_page_stride).rank == 1
        comptime assert type_of(index_scales_lookup_table).rank == 2
        var index_kv_collection = generic_get_paged_cache_with_scales(
            index_kv_blocks.to_tile_tensor(),
            index_page_stride.to_tile_tensor[.int64](),
            index_cache_lengths.to_tile_tensor[.uint32](),
            index_kv_lookup_table.to_tile_tensor[.uint32](),
            index_max_prompt_length.to_tile_tensor[.uint32](),
            index_max_cache_length.to_tile_tensor[.uint32](),
            index_kv_scales.to_tile_tensor(),
            index_scales_page_stride.to_tile_tensor[.int64](),
            index_scales_lookup_table.to_tile_tensor[.uint32](),
        )

        fused_dual_qk_rms_norm_rope_nvfp4_from_graph[
            multiply_before_cast=multiply_before_cast,
            interleaved=Self.interleaved,
        ](
            q_main_output,
            q_index_output,
            q_main_proj,
            k_main_proj,
            v_main_proj,
            q_index_proj,
            k_index_proj,
            input_row_offsets,
            main_kv_collection,
            index_kv_collection,
            q_main_gamma,
            k_main_gamma,
            q_index_gamma,
            k_index_gamma,
            freqs_cis,
            main_epsilon,
            index_epsilon,
            layer_idx,
            weight_offset,
            context,
        )


@extensibility.register("kv_cache.rms_norm_value_cache.ragged.paged")
struct Struct_rms_norm_value_cache_ragged_paged:
    """Registers the `kv_cache.rms_norm_value_cache.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        multiply_before_cast: Bool,
        per_head_norm: Bool,
        //,
        epsilon: Float32,
        weight_offset: Float32,
    ](
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        layer_idx: UInt32,
        total_seq_len: UInt32,
        input_row_offsets: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        rms_norm_value_cache_ragged_paged[
            multiply_before_cast=multiply_before_cast,
            per_head_norm=per_head_norm,
            epsilon=epsilon,
            weight_offset=weight_offset,
        ](
            kv_collection,
            gamma.to_tile_tensor(),
            layer_idx,
            total_seq_len,
            input_row_offsets.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("kv_cache.kv_matmul.ragged.paged")
struct Struct_kv_matmul_ragged_paged:
    """Registers the `kv_cache.kv_matmul.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        kv_matmul_ragged_paged(
            hidden_state.to_tile_tensor[dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor[dtype](),
            kv_collection,
            layer_idx,
            ctx,
        )


@extensibility.register("kv_cache.k_matmul.ragged.paged")
struct Struct_k_matmul_ragged_paged:
    """Registers the `kv_cache.k_matmul.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        k_matmul_ragged_paged(
            hidden_state.to_tile_tensor[dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor[dtype](),
            kv_collection,
            layer_idx,
            ctx,
        )


@extensibility.register("kv_cache.k_matmul.ragged.paged.scale")
struct Struct_k_matmul_ragged_paged_scale:
    """Registers the `kv_cache.k_matmul.ragged.paged.scale` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
    ](
        hidden_state: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        input_scale: Some[Input & Tensor],
        weight_scale: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(hidden_state), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(input_scale), TileTensorable)
        comptime assert conforms_to(type_of(weight_scale), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime dtype = type_of(hidden_state).dtype
        comptime scale_dtype = type_of(input_scale).dtype
        comptime assert type_of(hidden_state).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(input_scale).rank == 2
        comptime assert type_of(weight_scale).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        k_matmul_ragged_paged_scale[
            scales_granularity_mnk=(
                m_scale_granularity,
                n_scale_granularity,
                k_scale_granularity,
            ),
        ](
            hidden_state.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            weight.to_tile_tensor[dtype](),
            input_scale.to_tile_tensor(),
            weight_scale.to_tile_tensor[scale_dtype](),
            kv_collection,
            layer_idx,
            ctx,
        )


@extensibility.register("kv_cache.row_offsets.ragged.paged")
struct Struct_kv_cache_row_offsets_ragged_paged:
    """Registers the `kv_cache.row_offsets.ragged.paged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        cache_row_offsets: Some[Output & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(cache_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        kv_cache_row_offsets_ragged_paged(
            cache_row_offsets.to_tile_tensor[.uint32](),
            input_row_offsets.to_tile_tensor[.uint32](),
            cache_lengths.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("kv_cache.ragged.paged.radd")
struct Struct_kv_cache_ragged_paged_radd:
    """Registers the `kv_cache.ragged.paged.radd` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        a: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        batch_offset: UInt32,
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(a).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        generic_kv_cache_radd_dispatch(
            a.to_tile_tensor[dtype](),
            kv_collection,
            input_row_offsets.to_tile_tensor[.uint32](),
            batch_offset,
            layer_idx,
            context,
        )


@extensibility.register("kv_cache.ragged.paged.2m_iadd")
struct Struct_kv_cache_ragged_paged_2m_iadd:
    """Registers the `kv_cache.ragged.paged.2m_iadd` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        kv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        lora_end_idx: Some[Input & Tensor],
        batch_seq_len: Some[Input & Tensor],
        layer_idx: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(lora_end_idx), TileTensorable)
        comptime assert conforms_to(type_of(batch_seq_len), TileTensorable)
        comptime dtype = type_of(kv_blocks).dtype
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(lora_end_idx).rank == 1
        comptime assert type_of(batch_seq_len).rank == 1
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )

        var kv_tensor = kv.to_tile_tensor[dtype]()

        if kv_tensor.dim[0]() == 0:
            return

        kv_cache_2m_iadd_dispatch(
            kv_tensor,
            kv_collection,
            input_row_offsets.to_tile_tensor[.uint32](),
            lora_end_idx.to_tile_tensor[.int64](),
            batch_seq_len.to_tile_tensor[.int64](),
            layer_idx,
            context,
        )
