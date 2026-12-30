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
"""The stock sparse MLA op of the GPU layer,
`attention.mla.graph.decode.paged.sparse`, for GLM-5.3-Flash in fp16.

Target: AI100 (aic100).
`glm53_mla_sparse_stock` runs the op as launches of the parts in `mla.mojo`
and of the weight products in `absorb.mojo`.
The rows of `q`, `kv`, and the cache keep the 64 zero columns the GPU pads with.

Known limits:

- The attention drops keys that score about 10 below the maximum of the row,
  since its fp16 `exp` flushes them to zero.
- At 64 heads the weight products stay on HVX at any row count,
  which is slow for a prefill step.
- A step takes at most 32 sequences of 129,024 cached tokens each.
  The page table has room for 1024 pages,
  and the cache manager pads it by at least 16.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from .._device import DRAGONFLY
from ..attention.mha_ragged_paged import (
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
)
from ..utils import DRAGONFLY_NUM_CORES, require_packed_pages
from .absorb import (
    GLM53_ABSORB_HMX_MIN_ROWS,
    check_absorb_rows_dims,
    glm53_absorb_rows,
)
from .mhc import _tensor_ptr
from .mla import (
    GLM53_MLA_LATENT_DIM,
    GLM53_MLA_PAGE,
    GLM53_MLA_SELECTION_WIDTH,
    mla_rope_q,
    mla_sparse_attention,
    mla_store_latent_rope,
)

comptime GLM53_MLA_STOCK_ROPE_DIM: Int = 64
"""Rope columns at the end of the rows of `q`, `kv`, and the cache.
They hold zeros for GLM-5.3-Flash, which has no rope."""


def glm53_mla_sparse_stock[
    num_heads: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    hmx_min_rows: Int = GLM53_ABSORB_HMX_MIN_ROWS,
](
    ctx: DeviceContext,
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    w_uk: Pointer[Float16, MutUnsafeAnyOrigin],
    w_uv: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_rows: Int,
    qk: Int,
    v: Int,
    scale: Float32,
    epsilon: Float32,
) raises:
    """The stock sparse MLA op: latent store, absorbed query,
    attention over the selected keys, and output projection.

    With `R` = 64 rope columns after the leading ones of a row,
    the operands are `output [T, H, v]`, `q [T, H, qk + R]`, `kv [T, 512 + R]`,
    `freqs [positions, R]`, `gamma [512]`, `w_uk [H, 512, qk]`,
    `w_uv [H, v, 512]`, and `kv_blocks [blocks, 1, layers, 128, 1, 512 + R]`,
    all fp16, and `selection [T, 2051]` as `mla_sparse_attention` takes it.

    Every limit is checked before the first launch,
    so a step over one leaves the cache as it was.
    Launches run in the order they are enqueued,
    which is what lets each read the output of the one before.
    `hmx_min_rows` is the row count
    from which the two weight products use HMX."""
    comptime D = GLM53_MLA_LATENT_DIM
    comptime R = GLM53_MLA_STOCK_ROPE_DIM
    comptime name = "attention.mla.graph.decode.paged.sparse on QAIC"
    if total_rows == 0:
        return
    if batch <= 0 or batch > _FA_PAGED_MAX_BATCH:
        raise Error(
            name,
            ": batch ",
            batch,
            " is outside 1..",
            _FA_PAGED_MAX_BATCH,
        )
    if (
        max_pages_per_seq <= 0
        or max_pages_per_seq > _FA_PAGED_MAX_LUT_PAGES_PER_SEQ
    ):
        raise Error(
            name,
            ": ",
            max_pages_per_seq,
            " pages per sequence is outside 1..",
            _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        )
    check_absorb_rows_dims(num_heads, qk, D)
    check_absorb_rows_dims(num_heads, D, v)

    var q_latent = ctx.enqueue_create_buffer[.float16](
        total_rows * num_heads * (D + R)
    )
    var o_latent = ctx.enqueue_create_buffer[.float16](
        total_rows * num_heads * D
    )
    var q_latent_ptr = q_latent.unsafe_ptr().as_unsafe_any_origin()
    var o_latent_ptr = o_latent.unsafe_ptr().as_unsafe_any_origin()

    mla_store_latent_rope[R, num_cores](
        kv,
        gamma,
        kv_blocks,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        total_rows,
        D,
        epsilon,
        freqs,
        ctx,
    )
    mla_rope_q[R, num_cores](
        q,
        q_latent_ptr,
        freqs,
        row_offsets,
        cache_lengths,
        total_rows,
        num_heads,
        qk + R,
        D,
        ctx,
    )
    glm53_absorb_rows[
        x_pad=R, out_pad=R, num_cores=num_cores, hmx_min_rows=hmx_min_rows
    ](ctx, q, w_uk, q_latent_ptr, total_rows, num_heads, qk, D)
    mla_sparse_attention[num_heads, num_cores, rope_dim=R](
        ctx,
        q_latent_ptr,
        kv_blocks,
        o_latent_ptr,
        row_offsets,
        cache_lengths,
        lookup_table,
        selection,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch,
        total_rows,
        scale.cast[DType.float16](),
    )
    glm53_absorb_rows[num_cores=num_cores, hmx_min_rows=hmx_min_rows](
        ctx, o_latent_ptr, w_uv, output, total_rows, num_heads, D, v
    )
    # The launches hold untracked pointers into both buffers.
    _ = q_latent^
    _ = o_latent^


# ===----------------------------------------------------------------------=== #
# Registration.
# ===----------------------------------------------------------------------=== #


@extensibility.register("attention.mla.graph.decode.paged.sparse", DRAGONFLY)
struct MlaDecodeGraphPagedSparse:
    """The stock `attention.mla.graph.decode.paged.sparse` op,
    on `glm53_mla_sparse_stock`.

    The operands are those of the GPU op, with every float tensor in fp16.
    Only the form GLM-5.3-Flash runs is supported:
    a causal mask, and the k-pooled indexer's rows of 2051 logical positions
    (512 pools of 4 tokens, then the incomplete pool, then -1).
    `selection_lag` must be 0.

    `kv` is a plain input, so the graph compiler writes it to memory
    instead of fusing its producer into the op.
    `topk_lengths` is not used,
    because the attention stops at the first -1 of a row.
    The GPU op also cuts a row at a shorter length,
    which the stock layer never passes.
    A step may have fewer rows than sequences.
    `scalar_args`, `num_partitions_scalar`, `mixed_step_split`,
    `max_prompt_length`, and `max_cache_length` only steer the GPU launches.
    They are ignored, as are the placeholders of `attn_sink` and `dcp_rank`.
    """

    @staticmethod
    def execute[
        mask_str: StaticString,
        indices_stride: Int,
        physical_indices: Bool,
        index_kpool: Int = 1,
        index_pool_topk: Int = 0,
        index_kpool_select_tail: Bool = True,
        index_kpool_own_group: Bool = False,
        has_topk_lengths: Bool = True,
        has_attn_sink: Bool = True,
        dcp_size: Int = 1,
        dcp_interleave: Int = 1,
        nope_inputs: Bool = False,
        kv_norm_multiply_before_cast: Bool = False,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_norm_gamma: Some[Input & Tensor],
        w_uk: Some[Input & Tensor],
        w_uv: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        epsilon: Float32,
        scalar_args: Some[Input & Tensor],
        sparse_indices: Some[Input & Tensor],
        topk_lengths: Some[Input & Tensor],
        attn_sink: Some[Input & Tensor],
        num_partitions_scalar: Some[Input & Tensor],
        mixed_step_split: Some[Input & Tensor],
        selection_lag: Int32,
        dcp_rank: Int32,
        ctx: DeviceContext,
    ) raises:
        comptime assert mask_str == "causal", (
            t"attention.mla.graph.decode.paged.sparse on QAIC: only mask_str"
            t" 'causal' is compiled, got {mask_str}"
        )
        comptime assert not physical_indices, (
            "attention.mla.graph.decode.paged.sparse on QAIC: only logical"
            " token positions are compiled, not physical_indices"
        )
        comptime assert (
            indices_stride == GLM53_MLA_SELECTION_WIDTH
            and index_kpool == 4
            and index_pool_topk == 512
            and index_kpool_select_tail
            and not index_kpool_own_group
        ), (
            "attention.mla.graph.decode.paged.sparse on QAIC: only rows of"
            " 2051 positions are compiled, from index_kpool 4 and"
            " index_pool_topk 512 with the tail and without own_group"
        )
        comptime assert not has_attn_sink, (
            "attention.mla.graph.decode.paged.sparse on QAIC: attn_sink is"
            " not supported"
        )
        comptime assert dcp_size == 1, (
            "attention.mla.graph.decode.paged.sparse on QAIC: only dcp_size 1"
            " is compiled"
        )
        comptime assert not nope_inputs, (
            "attention.mla.graph.decode.paged.sparse on QAIC: q and kv need"
            " their rope columns, so nope_inputs is not supported"
        )
        comptime assert not kv_norm_multiply_before_cast, (
            "attention.mla.graph.decode.paged.sparse on QAIC:"
            " kv_norm_multiply_before_cast is not supported"
        )
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_norm_gamma), TileTensorable)
        comptime assert conforms_to(type_of(w_uk), TileTensorable)
        comptime assert conforms_to(type_of(w_uv), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(sparse_indices), TileTensorable)
        comptime assert conforms_to(type_of(topk_lengths), TileTensorable)
        comptime assert (
            type_of(output).dtype == .float16
            and type_of(q).dtype == .float16
            and type_of(kv).dtype == .float16
            and type_of(freqs_cis).dtype == .float16
            and type_of(kv_norm_gamma).dtype == .float16
            and type_of(w_uk).dtype == .float16
            and type_of(w_uv).dtype == .float16
            and type_of(kv_blocks).dtype == .float16
        ), "attention.mla.graph.decode.paged.sparse on QAIC: fp16 only"
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(page_stride).dtype == .int64
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(sparse_indices).dtype == .int32
        comptime assert type_of(topk_lengths).dtype == .int32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_norm_gamma).rank == 1
        comptime assert type_of(w_uk).rank == 3
        comptime assert type_of(w_uv).rank == 3
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(scalar_args).rank == 1
        comptime assert type_of(sparse_indices).rank == 2
        comptime assert type_of(topk_lengths).rank == 1
        comptime assert type_of(attn_sink).rank == 1
        comptime assert type_of(num_partitions_scalar).rank == 1
        comptime assert type_of(mixed_step_split).rank == 1
        comptime name = "attention.mla.graph.decode.paged.sparse on QAIC"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime num_heads = type_of(w_uk)._shape_types[0].static_value
        comptime assert num_heads > 0, (
            "attention.mla.graph.decode.paged.sparse on QAIC: the head count"
            " of w_uk must be static"
        )
        comptime D = GLM53_MLA_LATENT_DIM
        comptime R = GLM53_MLA_STOCK_ROPE_DIM
        require_packed_pages(
            page_stride.to_tile_tensor[.int64](),
            "attention.mla.graph.decode.paged.sparse",
        )
        if selection_lag != 0:
            raise Error(name, ": selection_lag must be 0, got ", selection_lag)
        var batch = Int(cache_lengths.shape()[0].value())
        var total_rows = Int(q.shape()[0].value())
        var qk = Int(w_uk.shape()[2].value())
        var v = Int(w_uv.shape()[1].value())
        if Int(w_uk.shape()[1].value()) != D:
            raise Error(name, ": w_uk must be [H, 512, qk]")
        if (
            Int(w_uv.shape()[0].value()) != num_heads
            or Int(w_uv.shape()[2].value()) != D
        ):
            raise Error(name, ": w_uv must be [", num_heads, ", v, 512]")
        if (
            Int(q.shape()[1].value()) != num_heads
            or Int(q.shape()[2].value()) != qk + R
        ):
            raise Error(name, ": q must be [T, ", num_heads, ", ", qk + R, "]")
        if (
            Int(output.shape()[0].value()) != total_rows
            or Int(output.shape()[1].value()) != num_heads
            or Int(output.shape()[2].value()) != v
        ):
            raise Error(name, ": output must be [T, ", num_heads, ", ", v, "]")
        if (
            Int(kv.shape()[0].value()) != total_rows
            or Int(kv.shape()[1].value()) != D + R
        ):
            raise Error(name, ": kv must be [T, ", D + R, "]")
        if Int(kv_norm_gamma.shape()[0].value()) != D:
            raise Error(name, ": kv_norm_gamma must be [512]")
        if Int(freqs_cis.shape()[1].value()) != R:
            raise Error(name, ": freqs_cis must be [positions, 64]")
        if (
            Int(kv_blocks.shape()[1].value()) != 1
            or Int(kv_blocks.shape()[3].value()) != GLM53_MLA_PAGE
            or Int(kv_blocks.shape()[4].value()) != 1
            or Int(kv_blocks.shape()[5].value()) != D + R
        ):
            raise Error(
                name,
                ": kv_blocks must be [blocks, 1, layers, 128, 1, ",
                D + R,
                "]",
            )
        if Int(layer_idx) >= Int(kv_blocks.shape()[2].value()):
            raise Error(name, ": layer_idx is past the cache's layers")
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(kv_lookup_table.shape()[0].value()) != batch:
            raise Error(name, ": kv_lookup_table must be [batch, pages]")
        if (
            Int(sparse_indices.shape()[0].value()) != total_rows
            or Int(sparse_indices.shape()[1].value()) != indices_stride
        ):
            raise Error(
                name, ": sparse_indices must be [T, ", indices_stride, "]"
            )
        glm53_mla_sparse_stock[num_heads](
            ctx,
            _tensor_ptr[.float16, 3](output),
            _tensor_ptr[.float16, 3](q),
            _tensor_ptr[.float16, 2](kv),
            _tensor_ptr[.uint32, 1](input_row_offsets),
            _tensor_ptr[.float16, 2](freqs_cis),
            _tensor_ptr[.float16, 1](kv_norm_gamma),
            _tensor_ptr[.float16, 3](w_uk),
            _tensor_ptr[.float16, 3](w_uv),
            _tensor_ptr[.float16, 6](kv_blocks),
            _tensor_ptr[.uint32, 1](cache_lengths),
            _tensor_ptr[.uint32, 2](kv_lookup_table),
            _tensor_ptr[.int32, 2](sparse_indices),
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            Int(layer_idx),
            batch,
            total_rows,
            qk,
            v,
            scale,
            epsilon,
        )
