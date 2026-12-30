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

"""Registers the indexer key norm + quantize + paged store graph op.

One launch replaces the four the unfused chain spends on the same rows:
`layer_norm` (biased, `keep_dtype=False`), `quantize_dynamic_scaled_float8`
(one E8M0 scale per key), `kv_cache.store.paged.ragged` of the FP8 key and
`kv_cache.store_k_scales.paged.ragged` of its scale widened to float32.

The statistics half is not restated here: `layer_norm_quantize_dynamic_scaled_
fp8` is the kernel `mo.layer_norm_quantize_dynamic_scaled_float8` already uses,
and its contract is that its Welford tree, its rounding point and its scale and
byte functions are the unfused pair's own on every target. That is what makes
this op bit-exact on a 64-lane AMD wavefront as well, where restating the
reduction by hand would have to reproduce a different tree.
"""

import extensibility
from extensibility import (
    Fused,
    Input,
    Loadable,
    LoadAccess,
    MutableInput,
    Tensor,
    TileTensorable,
    unsafe_fused_view,
    UnsafeFusedView,
)

# ===-----------------------------------------------------------------------===#
# Kernel imports
# ===-----------------------------------------------------------------------===#

from std.utils.coord import ComptimeInt
from max.gpu.host import DeviceContext
from kv_cache.context_parallel import ContextParallelLayout
from kv_cache.types import KVCacheStaticParams
from layout import (
    Coord,
    TileTensor,
    UNKNOWN_VALUE,
)
from builtin_kernels.rowwise_normalization import (
    layer_norm_quantize_dynamic_scaled_fp8,
)
from nn._ragged_utils import get_batch_from_row_offsets
from nn.kv_cache import generic_get_paged_cache_with_scales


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


@extensibility.register("indexer.k.norm_quant_store.fp8.paged.ragged")
struct Struct_indexer_k_norm_quant_store_fp8_paged:
    """Registers the fused `indexer.k.norm_quant_store.fp8.paged.ragged` op.

    It computes:

    ```text
    k_fp8, k_scale = quantize_dynamic_scaled_float8(
        layer_norm(keys, weight, bias, epsilon), group_size=quantization_granularity
    )
    store_k_cache_ragged(collection, k_fp8[:, None, :], row_offsets, layer_idx)
    store_k_scale_cache_ragged(
        collection, cast(k_scale[:, None, :], float32), row_offsets, layer_idx
    )
    ```

    with the same bytes, at one launch instead of four.

    The scale cache is `quantization_granularity == head_dim`, i.e. the row is
    one quantization group: the unfused chain stores one scale per key, so a
    row wider than its group would put the same scale in several slots here and
    the shapes would part.

    Under decode context parallelism (`dcp_size > 1`) every rank of the group
    receives the same global `cache_lengths`; a row is stored only on the rank
    that owns its position (`ContextParallelLayout[dcp_size, dcp_interleave]`),
    at that rank's local slot. `dcp_rank` is a host scalar after `epsilon`;
    outside a group (`dcp_size == 1`) the caller passes 0 and the layout never
    reads it.
    """

    @inline(.always)
    @staticmethod
    def execute[
        quantization_granularity: Int,
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
        scale_ub: Float32 = 1200.0,
    ](
        keys: Some[Input & Fused & LoadAccess & Tensor],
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
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(beta), TileTensorable)

        comptime assert context.target.is_gpu(), "only valid on GPUs"

        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime scale_dtype = type_of(k_scales_blocks).dtype
        comptime key_dtype = type_of(keys).dtype
        comptime gamma_dtype = type_of(gamma).dtype
        comptime beta_dtype = type_of(beta).dtype

        comptime assert type_of(keys).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_scales_blocks).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(beta).rank == 1
        comptime assert (
            cache_dtype.is_float8()
        ), "the indexer key cache holds FP8 keys"
        comptime assert (
            scale_dtype == .float32
        ), "the unfused chain stores the scale widened to float32"

        # `layer_norm_quantize_dynamic_scaled_fp8` stages the row in shared
        # memory and tiles it into scale groups, both from the compile-time
        # row width.
        comptime num_cols = type_of(keys)._shape_types[1].static_value
        comptime assert (
            num_cols != UNKNOWN_VALUE
        ), "the indexer key width must be static"
        comptime assert (
            num_cols == quantization_granularity
        ), "one quantization group per key, as the unfused chain stores"

        comptime page_size = type_of(kv_blocks)._shape_types[3].static_value
        comptime head_dim = type_of(kv_blocks)._shape_types[5].static_value
        comptime num_heads = type_of(kv_blocks)._shape_types[4].static_value
        comptime is_mla = type_of(kv_blocks)._shape_types[1].static_value == 1
        comptime kv_params = KVCacheStaticParams(num_heads, head_dim, is_mla)
        comptime assert (
            head_dim == num_cols
        ), "an index key fills the cache's head dimension"

        comptime if dcp_size > 1:
            if dcp_rank < 0 or Int(dcp_rank) >= dcp_size:
                raise Error(
                    t"dcp_rank {dcp_rank} is outside a group of {dcp_size}"
                )

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(keys), UnsafeFusedView)
        var keys_view = unsafe_fused_view(keys)
        comptime assert conforms_to(type_of(keys_view), Loadable)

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
        var k_cache = k_collection.get_key_cache(Int(layer_idx))
        var offsets = input_row_offsets.to_tile_tensor[.uint32]()
        var num_offsets = offsets.num_elements()
        var cp = ContextParallelLayout[dcp_size, dcp_interleave](Int(dcp_rank))

        @inline(.always)
        def input_fn[
            width: Int, alignment: Int
        ](coords: Coord) {var keys_view} -> SIMD[.float32, width]:
            return rebind[SIMD[key_dtype, width]](
                keys_view.load[width=width, element_alignment=alignment](coords)
            ).cast[.float32]()

        @inline(.always)
        def fp8_fn[
            width: SIMDLength, alignment: Int
        ](coords: Coord, val: SIMD[cache_dtype, width]) {
            var k_cache, var offsets, var num_offsets, var cp
        }:
            var row = Int(coords[0])
            # A row past the last offset belongs to no request; the batch
            # search below would otherwise read one past the batch.
            if row >= Int(offsets[num_offsets - 1]):
                return
            var batch = get_batch_from_row_offsets(offsets, row)
            var token = Int(UInt32(row) - offsets[batch])
            var pos = k_cache.cache_length(batch) + token
            if not cp.owns(pos):
                return
            k_cache.store(batch, 0, cp.local_slot(pos), Int(coords[1]), val)

        @inline(.always)
        def scale_fn(
            coords: Coord, val: Scalar[scale_dtype]
        ) {var k_cache, var offsets, var num_offsets, var cp}:
            var row = Int(coords[1])
            if row >= Int(offsets[num_offsets - 1]):
                return
            var batch = get_batch_from_row_offsets(offsets, row)
            var token = Int(UInt32(row) - offsets[batch])
            var pos = k_cache.cache_length(batch) + token
            if not cp.owns(pos):
                return
            # The store divides this back down to a scale-group index, so the
            # group's first column is the operand either way. The scale cache
            # is float32, and the kernel hands over the UE8M0 scale widened to
            # it, which is the value the cache's reader decodes from the bytes
            # the unfused chain stores.
            k_cache.store_scale(
                batch,
                0,
                cp.local_slot(pos),
                Int(coords[0]) * quantization_granularity,
                val,
            )

        layer_norm_quantize_dynamic_scaled_fp8[
            .float32,
            key_dtype,
            gamma_dtype,
            beta_dtype,
            cache_dtype,
            scale_dtype,
            2,
            group_size=quantization_granularity,
            num_cols=num_cols,
            pow2_scales=True,
        ](
            input_fn,
            fp8_fn,
            scale_fn,
            keys.shape().flatten(),
            ComptimeInt[num_cols](),
            gamma.to_tile_tensor[gamma_dtype](),
            beta.to_tile_tensor[beta_dtype](),
            epsilon,
            scale_ub,
            context,
        )
