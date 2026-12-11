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
"""Muse Spark's attention prologue and epilogue norms as graph ops.

`kv_cache.qk_rms_norm_rope_split_store.ragged.paged`: of the `[q | k | v | ...]`
projection, a weightless per-head qk-norm, a Q pre-scale, RoPE and the KV
store in one launch:

    q = rope(rms_norm(q) * q_scale)     -> output
    k = rope(rms_norm(k))               -> key cache
    v                                   -> value cache

`norm.head_rms_norm_sigmoid_gate`: `rms_norm(x) * sigmoid(gate)` per head,
with the gate the projection's last columns.

Both run `nn.head_rms_norm_rope` (the prologue below SM-count tokens runs a
`rowwise` kernel) and match the unfused ops bit for bit.
"""

from std.math import rsqrt
from std.sys import size_of
from std.utils.coord import ComptimeInt, Coord, DynamicCoord
from std.utils.numerics import get_accum_type

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)
from layout import TileTensor
from internal_utils.fp8_utils import cast_saturating
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_gpu

from algorithm import rowwise
from algorithm.rowwise_types import at_axis
from kv_cache.types import KVCacheT
from nn._ragged_utils import get_batch_and_token_idx_from_row_offsets
from nn.fused_qk_rope import rope_value
from nn.head_rms_norm_rope import (
    HEAD_DIM,
    GateArgs,
    In,
    Out,
    QkArgs,
    head_norm_gate,
    qk_norm_rope_store,
)
from nn.kv_cache import generic_get_paged_cache

from builtin_kernels.monoids import ReduceSum


@always_inline
def _in[T: DType, U: DType](t: Some[Input & Tensor]) -> In[U]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[T]()
        .unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
        .unsafe_bitcast[Scalar[U]]()
    )


@always_inline
def _out[T: DType](t: Some[Output & Tensor]) -> Out[DType.bfloat16]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[T]()
        .unsafe_ptr()
        .unsafe_origin_cast[MutUntrackedOrigin]()
        .unsafe_bitcast[BFloat16]()
    )


@extensibility.register("kv_cache.qk_rms_norm_rope_split_store.ragged.paged")
struct QKRMSNormRopeSplitStore:
    """Registers the `kv_cache.qk_rms_norm_rope_split_store.ragged.paged` graph op.
    """

    @staticmethod
    def execute[
        n_q_heads: Int,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        epsilon: Float32,
        q_scale: Float32,
        ctx: DeviceContext,
    ) raises:
        """Writes the roped Q and stores the roped K and the V to the cache.

        Parameters:
            n_q_heads: Query heads in `qkv` (this device's).

        Args:
            output: The roped Q `[tokens, n_q_heads * head_dim]`.
            qkv: The projection `[tokens, q_dim + 2 * kv_dim + ...]`.
            input_row_offsets: Ragged offsets `[batch + 1]`.
            freqs_cis: Interleaved (cos, sin) pairs `[positions, head_dim]`,
                applied to rotate-half (safetensors) heads.
            kv_blocks: The paged KV cache blocks.
            page_stride: The paged cache's page stride.
            cache_lengths: Each sequence's cached length.
            kv_lookup_table: The paged cache's page table.
            max_prompt_length: The batch's longest prompt.
            max_cache_length: The batch's longest cache.
            layer_idx: The cache layer to store into.
            epsilon: The norm's epsilon.
            q_scale: The factor on the normed Q, rounded to the Q dtype
                first.
            ctx: Device context.

        Raises:
            Error: If the launch fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "mo.qk_rms_norm_rope_split_store is GPU only"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime dtype = type_of(output).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime cache_dtype = type_of(kv_blocks).dtype
        comptime assert type_of(qkv).dtype == dtype
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        var k_cache = kv_collection.get_key_cache(Int(layer_idx))
        var v_cache = kv_collection.get_value_cache(Int(layer_idx))
        comptime n_kv = type_of(k_cache).kv_params.num_heads
        comptime assert (
            type_of(qkv)._shape_types[1].is_static_value
        ), "the qkv width must be static"
        comptime width = type_of(qkv)._shape_types[1].static_value
        comptime assert (
            width >= (n_q_heads + 2 * n_kv) * HEAD_DIM
        ), "qkv is not [q | k | v | ...]"
        comptime assert (
            type_of(k_cache).kv_params.head_size == HEAD_DIM
        ), "64-channel heads only"
        comptime assert dtype == DType.bfloat16
        var qkv_tt = qkv.to_tile_tensor[dtype]()
        var tokens = Int(qkv_tt.dim[0]())
        if tokens < ctx.default_device_info.sm_count:
            comptime accum = get_accum_type[dtype]()
            var scale = q_scale.cast[dtype]().cast[accum]()

            @inline(.always)
            def scale_q[
                width: Int
            ](x: SIMD[accum, width], is_q: Bool, d: Int) {var scale} -> SIMD[
                dtype, width
            ]:
                var n = x.cast[dtype]()
                if is_q:
                    n = (n.cast[accum]() * scale).cast[dtype]()
                return n

            _rowwise_prologue[
                n_q_heads,
                type_of(output).alignment,
                type_of(qkv).alignment,
                "qk_rms_norm_rope_split_store",
            ](
                output.to_tile_tensor[dtype](),
                qkv_tt,
                input_row_offsets.to_tile_tensor[.uint32](),
                freqs_cis.to_tile_tensor[freq_dtype](),
                k_cache,
                v_cache,
                epsilon,
                scale_q,
                ctx,
            )
            return
        qk_norm_rope_store[n_q_heads, n_kv, type_of(k_cache).page_size](
            QkArgs[cache_dtype, freq_dtype](
                _in[dtype, DType.bfloat16](qkv),
                _out[dtype](output),
                _in[freq_dtype, freq_dtype](freqs_cis),
                _in[DType.uint32, DType.uint32](input_row_offsets),
                _in[DType.uint32, DType.uint32](cache_lengths),
                _in[DType.uint32, DType.uint32](kv_lookup_table),
                k_cache.blocks.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                v_cache.blocks.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                Int64(Int(qkv_tt.layout.stride_coord()[0])),
                Int64(tokens),
                Int64(input_row_offsets.shape()[0].value() - 1),
                Int64(kv_lookup_table.shape()[1].value()),
                Int64(k_cache._stride()),
                epsilon,
                q_scale.cast[dtype]().cast[DType.float32](),
            ),
            ctx,
        )


@extensibility.register("norm.head_rms_norm_sigmoid_gate")
struct HeadRMSNormSigmoidGate:
    """Registers the `norm.head_rms_norm_sigmoid_gate` graph op."""

    @staticmethod
    def execute[
        n_heads: Int,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        qkvg: Some[Input & Tensor],
        epsilon: Float32,
        ctx: DeviceContext,
    ) raises:
        """Writes `rms_norm(x) * sigmoid(gate)` per 64-channel head, with the
        gate the last `n_heads * 64` columns of `qkvg`.

        Parameters:
            n_heads: Heads in `x` (this device's).

        Args:
            output: `[tokens, n_heads * 64]`.
            x: The attention output `[tokens, n_heads * 64]`.
            qkvg: The `[q | k | v | gate]` projection.
            epsilon: The norm's epsilon.
            ctx: Device context.

        Raises:
            Error: If the launch fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "norm.head_rms_norm_sigmoid_gate is GPU only"
        comptime width = n_heads * HEAD_DIM
        comptime assert conforms_to(type_of(qkvg), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(x).rank == 2
        comptime assert type_of(qkvg).rank == 2
        comptime dtype = type_of(output).dtype
        comptime assert type_of(x).dtype == dtype
        comptime assert type_of(qkvg).dtype == dtype
        comptime qkvg_width = type_of(qkvg)._shape_types[1].static_value
        comptime assert qkvg_width >= width, "qkvg has no gate"
        comptime assert dtype == DType.bfloat16
        var qkvg_tt = qkvg.to_tile_tensor[dtype]()
        head_norm_gate[n_heads](
            GateArgs(
                _in[dtype, DType.bfloat16](x),
                _in[dtype, DType.bfloat16](qkvg).unsafe_offset(
                    qkvg_width - width
                ),
                _out[dtype](output),
                Int64(Int(qkvg_tt.layout.stride_coord()[0])),
                Int64(x.shape()[0].value()),
                epsilon,
            ),
            ctx,
        )


def _rowwise_prologue[
    dtype: DType,
    out_dtype: DType,
    freq_dtype: DType,
    cache_t: KVCacheT,
    WeightFn: ImplicitlyCopyable
    & RegisterPassable
    & (
        def[
            width: Int
        ](SIMD[get_accum_type[dtype](), width], Bool, Int) -> SIMD[dtype, width]
    ),
    //,
    n_q_heads: Int,
    output_alignment: Int,
    qkv_alignment: Int,
    name: StaticString,
](
    output: TileTensor[mut=True, out_dtype, ...],
    qkv: TileTensor[mut=False, dtype, ...],
    offsets: TileTensor[mut=False, DType.uint32, ...],
    freqs_cis: TileTensor[mut=False, freq_dtype, ...],
    k_cache: cache_t,
    v_cache: cache_t,
    epsilon: Float32,
    weight_fn: WeightFn,
    ctx: DeviceContext,
) raises:
    """The prologue as one `rowwise` kernel, a warp per (token, head) row:
    below SM-count tokens it beats `nn.head_rms_norm_rope`'s lane kernel.

    `weight_fn(x, is_q, d)` applies the op's norm weight (a Q pre-scale or
    a learned per-channel gamma) to a Q or K tile of normed channels `x`,
    starting at channel `d`, and rounds it to `dtype`.
    """
    comptime cache_dtype = cache_t.dtype
    comptime head_dim = cache_t.kv_params.head_size
    comptime n_kv_heads = cache_t.kv_params.num_heads
    comptime half = head_dim // 2
    comptime heads = n_q_heads + 2 * n_kv_heads
    comptime accum = get_accum_type[dtype]()
    comptime simd_width = rowwise.pick_simd_width[
        ReduceSum[accum, 1], ctx.target, 64, dtype, accum
    ]()
    # A tile must sit wholly in one half of the head to find its partner.
    comptime assert half % simd_width == 0, "head_dim / 2 % simd width"

    var axis_size_accum = Scalar[accum](head_dim)
    comptime assert output.rank == 2
    comptime assert qkv.rank == 2
    comptime assert offsets.rank == 1
    comptime assert freqs_cis.rank == 2

    @inline(.always)
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
        var qkv,
        var output,
        var freqs_cis,
        var k_cache,
        var v_cache,
        var offsets,
        var axis_size_accum,
        var epsilon,
        var weight_fn,
    }:
        comptime row_rank = row_coords.rank
        var head = Int(row_coords[1])
        var bi, tok_in_seq = get_batch_and_token_idx_from_row_offsets(
            offsets, Int(row_coords[0])
        )
        var pos = k_cache.cache_length(bi) + tok_in_seq

        @inline(.always)
        def load[
            width: Int, alignment: Int
        ](idx: DynamicCoord[DType.int, row_rank]) {var qkv} -> SIMD[
            dtype, width
        ]:
            return qkv.load[
                width=width,
                alignment=min(qkv_alignment, alignment * size_of[dtype]()),
            ](
                Coord(
                    Int(idx[0]),
                    Int(idx[1]) * head_dim + Int(idx[2]),
                )
            )

        var row = rowwise.Row[
            params, accum, dtype, 2, row_rank, keep_tile=True
        ](row_coords, ComptimeInt[head_dim](), ctx_p, load)

        @inline(.always)
        def square[
            width: Int
        ](
            tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]
        ) {} -> SIMD[accum, width]:
            var t = tile.cast[accum]()
            return t * t

        # V rows reduce too, so every row's participants run the same
        # collectives; their result is unused.
        var ssq = row.reduce[ReduceSum[accum, params.simd_width]](
            square, load
        ).acc
        var inv_rms = rsqrt(ssq / axis_size_accum + epsilon.cast[accum]())

        @inline(.always)
        def normed_tile[
            width: Int
        ](tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]) {
            var inv_rms, var weight_fn, var head
        } -> SIMD[dtype, width]:
            if head >= n_q_heads + n_kv_heads:
                return tile
            return weight_fn[width](
                tile.cast[accum]() * inv_rms.slice[width](),
                head < n_q_heads,
                Int(idx[2]),
            )

        var normed = row.cache[dtype, shared=True](normed_tile)

        @inline(.always)
        def write[
            width: Int
        ](nc: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]) {
            var normed,
            var load,
            var normed_tile,
            var freqs_cis,
            var output,
            var k_cache,
            var v_cache,
            var head,
            var bi,
            var pos,
            var ctx_p,
        }:
            var d = Int(idx[2])
            if head >= n_q_heads + n_kv_heads:
                v_cache.store(
                    bi,
                    head - n_q_heads - n_kv_heads,
                    pos,
                    d,
                    cast_saturating[cache_dtype](nc),
                )
                return
            # Rope the tile's pairs with their rotate-half partners, as
            # `rope_split_store` does, and keep this tile's half.
            var lo = d < half
            var partner = normed.load[width](
                at_axis[2](idx, d + half if lo else d - half),
                load,
                normed_tile,
            )
            var re = nc if lo else partner
            var im = partner if lo else nc
            var freq = freqs_cis.load[
                width=width * 2, alignment=size_of[freq_dtype]()
            ](Coord(pos, 2 * (d % half)))
            var r = rope_value(re.interleave(im), freq)
            var r_re, r_im = r.deinterleave()
            var roped = rebind[SIMD[dtype, width]](r_re if lo else r_im)
            if head < n_q_heads:
                comptime alignment = ctx_p.element_alignment[out_dtype, width]()
                output.store[
                    width=width,
                    alignment=min(
                        output_alignment, alignment * size_of[out_dtype]()
                    ),
                ](
                    Coord(Int(idx[0]), head * head_dim + d),
                    cast_saturating[out_dtype](roped),
                )
            else:
                k_cache.store(
                    bi,
                    head - n_q_heads,
                    pos,
                    d,
                    cast_saturating[cache_dtype](roped),
                )

        row.elementwise(normed, write, load, normed_tile)

    rowwise.launch[
        axis=2,
        simd_width=simd_width,
        num_phases=2,
        computationally_expensive=True,
        name=name,
    ](
        body,
        Coord(
            Int(qkv.dim[0]()),
            ComptimeInt[heads](),
            ComptimeInt[head_dim](),
        ),
        ctx,
    )


@extensibility.register(
    "kv_cache.qk_gamma_rms_norm_rope_split_store.ragged.paged"
)
struct QKGammaRMSNormRopeSplitStore:
    """Registers the `kv_cache.qk_gamma_rms_norm_rope_split_store.ragged.paged`
    graph op."""

    @staticmethod
    def execute[
        n_q_heads: Int,
    ](
        output: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        epsilon: Float32,
        ctx: DeviceContext,
    ) raises:
        """Writes the roped Q and stores the roped K and the V to the cache,
        with a learned per-channel weight on each of the Q and K norms.

        Matches `rms_norm(q, q_gamma)`, `rms_norm(k, k_gamma)` (float32
        products, one rounding) and `rope_split_store` with a rotate-half
        head layout, bit for bit up to the reduction order.

        Parameters:
            n_q_heads: Query heads in `qkv` (this device's).

        Args:
            output: The roped Q `[tokens, n_q_heads * head_dim]`, in the
                `qkv` dtype or a float8 type (rounded through the `qkv`
                dtype).
            qkv: The projection `[tokens, q_dim + 2 * kv_dim + ...]`.
            input_row_offsets: Ragged offsets `[batch + 1]`.
            freqs_cis: Interleaved (cos, sin) pairs `[positions, head_dim]`.
            q_gamma: The Q norm weight `[head_dim]`.
            k_gamma: The K norm weight `[head_dim]`.
            kv_blocks: The paged KV cache blocks.
            page_stride: The paged cache's page stride.
            cache_lengths: Each sequence's cached length.
            kv_lookup_table: The paged cache's page table.
            max_prompt_length: The batch's longest prompt.
            max_cache_length: The batch's longest cache.
            layer_idx: The cache layer to store into.
            epsilon: The norms' epsilon.
            ctx: Device context.

        Raises:
            Error: If the launch fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "mo.qk_gamma_rms_norm_rope_split_store is GPU only"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime dtype = type_of(qkv).dtype
        comptime out_dtype = type_of(output).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime assert type_of(q_gamma).dtype == dtype
        comptime assert type_of(k_gamma).dtype == dtype
        comptime assert (
            out_dtype == dtype or out_dtype.is_float8()
        ), "Q is the qkv dtype or float8"
        var kv_collection = generic_get_paged_cache(
            kv_blocks.to_tile_tensor(),
            page_stride.to_tile_tensor[.int64](),
            cache_lengths.to_tile_tensor[.uint32](),
            kv_lookup_table.to_tile_tensor[.uint32](),
            max_prompt_length.to_tile_tensor[.uint32](),
            max_cache_length.to_tile_tensor[.uint32](),
        )
        var k_cache = kv_collection.get_key_cache(Int(layer_idx))
        var v_cache = kv_collection.get_value_cache(Int(layer_idx))
        comptime n_kv = type_of(k_cache).kv_params.num_heads
        comptime head_dim = type_of(k_cache).kv_params.head_size
        comptime assert (
            type_of(qkv)._shape_types[1].is_static_value
        ), "the qkv width must be static"
        comptime width = type_of(qkv)._shape_types[1].static_value
        comptime assert (
            width >= (n_q_heads + 2 * n_kv) * head_dim
        ), "qkv is not [q | k | v | ...]"
        comptime accum = get_accum_type[dtype]()
        var q_gamma_tt = q_gamma.to_tile_tensor[dtype]()
        var k_gamma_tt = k_gamma.to_tile_tensor[dtype]()

        @inline(.always)
        def apply_gamma[
            width: Int
        ](x: SIMD[accum, width], is_q: Bool, d: Int) {
            var q_gamma_tt, var k_gamma_tt
        } -> SIMD[dtype, width]:
            var g = (
                q_gamma_tt.load[width=width, alignment=size_of[dtype]()](
                    Coord(d)
                )
                if is_q
                else k_gamma_tt.load[width=width, alignment=size_of[dtype]()](
                    Coord(d)
                )
            )
            return (x * g.cast[accum]()).cast[dtype]()

        _rowwise_prologue[
            n_q_heads,
            type_of(output).alignment,
            type_of(qkv).alignment,
            "qk_gamma_rms_norm_rope_split_store",
        ](
            output.to_tile_tensor[out_dtype](),
            qkv.to_tile_tensor[dtype](),
            input_row_offsets.to_tile_tensor[.uint32](),
            freqs_cis.to_tile_tensor[freq_dtype](),
            k_cache,
            v_cache,
            epsilon,
            apply_gamma,
            ctx,
        )
