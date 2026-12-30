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
"""Routed-row RMS norms of EP expert outputs, alone and fused into the combine.

`norm.routed_rows_rms_norm` is an input-scaled norm:

    out = rms_norm(x * (1 + weight))          # weightless norm

The EP dispatch packs a device's routed rows from row 0, and the last
expert offset counts them. That count lives on the device, so the launch
covers the whole static buffer and every row past it returns at once; rows
past it are left unwritten. The body is `rms_norm`'s, on the same launch, so
the routed rows match `mo.composite.reduce.rms_norm` of the scaled input bit
for bit.

`norm.routed_rows_rms_norm_finalize` folds that norm into `moe.finalize`
(`nn.routed_rows_finalize`): each token sums its routed rows' norms by router
weight, and a slot whose row is past the routed count adds nothing.

`norm.routed_rows_expert_rms_norm_finalize` is the combine of a device that
holds a run of whole experts, each with its own output norm weight:

    out[t] = sum_k [slot k is local] * w[t, k]
                   * bf16(rms_norm(x_k) * gamma[expert_k])     # float32 norm

summed in float32, k in order, with `w` in bf16. Its body,
`routed_rows_expert_rms_norm_finalize`, runs each slot's sum of squares as
`rms_norm` does, on the norm's own launch shape. For rows below the
per-element-output split-K tier, it is the unfused chain bit for bit.
"""

from std.math import rsqrt
from std.sys import size_of
from std.utils.coord import ComptimeInt, Coord, DynamicCoord
from std.utils.numerics import get_accum_type
from std.utils.static_tuple import StaticTuple

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from layout import ImmTileTensor, MutTileTensor
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_gpu

from algorithm import rowwise

# Private, but imported rather than copied, so the assert on it follows the
# tier if rowwise retunes its floor.
from algorithm.gpu.rowwise import _SPLITK_MIN_ROW_BYTES
from nn.routed_rows_finalize import (
    HIDDEN,
    In,
    RoutedRowsFinalizeArgs,
    routed_rows_finalize,
)

from builtin_kernels.monoids import ReduceSum


@extensibility.register("norm.routed_rows_rms_norm")
struct RoutedRowsRMSNorm:
    """Registers the `norm.routed_rows_rms_norm` graph op."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        expert_offsets: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        """Normalizes the rows below the last expert offset.

        Args:
            output: The normalized rows `[rows, hidden]`.
            input: The expert outputs `[rows, hidden]`.
            weight: The input scale weight `[hidden]`.
            expert_offsets: The dispatch's per-expert row offsets; the last
                one is the routed row count.
            eps: The norm's epsilon.
            ctx: Device context.

        Raises:
            Error: If the launch fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "norm.routed_rows_rms_norm is GPU only"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(expert_offsets), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(weight).rank == 1
        comptime assert type_of(expert_offsets).rank == 1
        comptime dtype = type_of(output).dtype
        comptime assert type_of(input).dtype == dtype
        comptime assert type_of(weight).dtype == dtype
        comptime assert (
            type_of(input)._shape_types[1].is_static_value
        ), "the hidden size must be static"
        comptime cols = type_of(input)._shape_types[1].static_value
        var output_tt = output.to_tile_tensor[dtype]()
        var input_tt = input.to_tile_tensor[dtype]()
        var weight_tt = weight.to_tile_tensor[dtype]()
        var offsets_tt = expert_offsets.to_tile_tensor[DType.uint32]()
        comptime input_alignment = type_of(input).alignment
        comptime weight_alignment = type_of(weight).alignment
        comptime output_alignment = type_of(output).alignment
        comptime accum = get_accum_type[dtype]()
        comptime simd_width = rowwise.pick_simd_width[
            ReduceSum[accum, 1],
            ctx.target,
            64,
            dtype,
            accum,
        ]()
        var axis_size_accum = Scalar[accum](cols)
        var last_offset = Int(expert_offsets.shape()[0].value()) - 1

        @inline(.always)
        def body[
            params: rowwise.ContextParams
        ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
            var input_tt,
            var weight_tt,
            var offsets_tt,
            var output_tt,
            var axis_size_accum,
            var last_offset,
            var eps,
        }:
            # Uniform over the threads sharing a row, so no tier's barrier
            # is split.
            if UInt32(Int(row_coords[0])) >= offsets_tt.load[width=1](
                Coord(last_offset)
            ):
                return

            comptime row_rank = row_coords.rank

            @inline(.always)
            def load[
                width: Int, alignment: Int
            ](idx: DynamicCoord[DType.int, row_rank]) {
                var input_tt, var weight_tt
            } -> SIMD[dtype, width]:
                comptime byte_alignment = alignment * size_of[dtype]()
                return input_tt.load[
                    width=width,
                    alignment=min(input_alignment, byte_alignment),
                ](idx) * (
                    1
                    + weight_tt.load[
                        width=width,
                        alignment=min(weight_alignment, byte_alignment),
                    ](Coord(Int(idx[1])))
                )

            var row = rowwise.Row[
                params, accum, dtype, 1, row_rank, keep_tile=True
            ](row_coords, ComptimeInt[cols](), ctx_p, load)

            @inline(.always)
            def square[
                width: Int
            ](
                tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]
            ) {} -> SIMD[accum, width]:
                var t = tile.cast[accum]()
                return t * t

            var ssq = row.reduce[ReduceSum[accum, params.simd_width]](
                square, load
            ).acc
            var inv_rms = rsqrt(ssq / axis_size_accum + eps.cast[accum]())

            @inline(.always)
            def write[
                width: Int
            ](
                tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]
            ) {var inv_rms, var output_tt, var ctx_p}:
                comptime alignment = ctx_p.element_alignment[dtype, width]()
                output_tt.store[
                    width=width,
                    alignment=min(
                        output_alignment, alignment * size_of[dtype]()
                    ),
                ](
                    idx,
                    (tile.cast[accum]() * inv_rms.slice[width]()).cast[dtype](),
                )

            row.elementwise(write, load)

        rowwise.launch[
            axis=1,
            simd_width=simd_width,
            num_phases=2,
            dtype_size=size_of[dtype](),
            computationally_expensive=True,
        ](body, input.shape(), ctx)


@always_inline
def _in[T: DType](t: Some[Input & Tensor]) -> In[T]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[T]()
        .unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )


@extensibility.register("norm.routed_rows_rms_norm_finalize")
struct RoutedRowsRMSNormFinalize:
    """Registers the `norm.routed_rows_rms_norm_finalize` graph op."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        expert_offsets: Some[Input & Tensor],
        restore_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        """Sums each token's normalized routed rows by router weight.

        Args:
            output: One row per token `[tokens, hidden]`, float32 or bf16
                (rounded once from the float32 sum).
            input: The expert outputs in expert order `[tokens * top_k,
                hidden]`.
            weight: The norm's input scale weight `[hidden]`.
            expert_offsets: Per-group row offsets; the last one is the
                routed row count.
            restore_order: Each `token * top_k + k` slot's row in `input`.
            router_weight: Each slot's weight `[tokens, top_k]`.
            eps: The norm's epsilon.
            ctx: Device context.

        Raises:
            Error: If the launch fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "norm.routed_rows_rms_norm_finalize is GPU only"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(input).rank == 2
        comptime assert type_of(weight).rank == 1
        comptime assert type_of(expert_offsets).rank == 1
        comptime assert type_of(restore_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        comptime out_dtype = type_of(output).dtype
        comptime assert (
            type_of(input)._shape_types[1].static_value == HIDDEN
        ), "the hidden size must be 4096"
        comptime assert out_dtype in (
            DType.float32,
            DType.bfloat16,
        ), "the output must be float32 or bf16"
        comptime assert (
            type_of(router_weight)._shape_types[1].is_static_value
        ), "top_k must be static"
        comptime top_k = type_of(router_weight)._shape_types[1].static_value
        routed_rows_finalize[top_k](
            RoutedRowsFinalizeArgs(
                _in[DType.bfloat16](input),
                _in[DType.bfloat16](weight),
                _in[DType.uint32](expert_offsets),
                _in[DType.uint32](restore_order),
                _in[DType.float32](router_weight),
                output.to_tile_tensor[out_dtype]()
                .unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                Int64(output.shape()[0].value()),
                Int64(expert_offsets.shape()[0].value() - 1),
                eps,
            ),
            ctx,
        )


comptime expert_norm_poisons = 5
"""Planted faults in `routed_rows_expert_rms_norm_finalize`, `poison` 1
through 5, each of which a test must catch: 1 adds another device's slots
with expert 0's weight, 2 launches over the tokens instead of the slots, 3
skips the last token, 4 skips the per-slot bf16 round, 5 adds the slots in
reverse order."""


def routed_rows_expert_rms_norm_finalize[
    *,
    input_alignment: Int = 16,
    weight_alignment: Int = 16,
    output_alignment: Int = 16,
    poison: Int = 0,
](
    output: MutTileTensor[DType.float32, ...],
    input: ImmTileTensor[DType.bfloat16, ...],
    weight: ImmTileTensor[DType.float32, ...],
    restore_order: ImmTileTensor[DType.uint32, ...],
    slot_expert: ImmTileTensor[DType.int32, ...],
    router_weight: ImmTileTensor[DType.bfloat16, ...],
    eps: Float32,
    ctx: DeviceContext,
) raises:
    """Sums each token's local slots, each normed with its expert's weight.

    Slot `s = token * top_k + k` reads row `restore_order[s]` of `input`
    and row `slot_expert[s]` of `weight`. A slot whose expert is `weight`'s
    row count or more is another device's: it adds zero and its row, which
    may hold NaN, is never read. A token with no local slot gets +0.0.

    The launch takes the unfused norm's shape, `[tokens * top_k, hidden]`,
    and its parameters as `mogg.call.rowwise` lowers a float32 `rms_norm` of
    bf16 rows, so each slot's sum of squares adds in that norm's order. The
    router weights are bf16, so each slot's product with its weight is exact
    in float32, and contracting the sum into FMAs cannot change it. The
    output is then the unfused chain bit for bit when two conditions hold: a
    row is below the per-element-output split-K tier (asserted), and
    `mogg.call.rowwise` keeps those parameters (the routed-rows GPU graph
    test checks it).

    Parameters:
        input_alignment: The byte alignment `input`'s storage keeps.
        weight_alignment: The byte alignment `weight`'s storage keeps.
        output_alignment: The byte alignment `output`'s storage keeps.
        poison: Test only: a fault to plant (see `expert_norm_poisons`), or
            0 for none.

    Args:
        output: One float32 row per token `[tokens, hidden]`.
        input: The bf16 expert outputs in expert order
            `[tokens * top_k, hidden]`.
        weight: Each local expert's float32 norm weight `[experts, hidden]`.
        restore_order: Each slot's row in `input` `[tokens * top_k]`.
        slot_expert: Each slot's local expert `[tokens * top_k]`.
        router_weight: Each slot's bf16 weight `[tokens, top_k]`.
        eps: The norm's epsilon.
        ctx: Device context.

    Constraints:
        The hidden size and `top_k` are static. A row is at least one
        warp's span at the norm's SIMD width, and below the
        per-element-output split-K tier's floor in float32.

    Raises:
        Error: If the launch fails.
    """
    comptime dtype = DType.bfloat16
    comptime accum = DType.float32
    comptime assert type_of(output).rank == 2
    comptime assert type_of(input).rank == 2
    comptime assert type_of(weight).rank == 2
    comptime assert type_of(restore_order).rank == 1
    comptime assert type_of(slot_expert).rank == 1
    comptime assert type_of(router_weight).rank == 2
    comptime assert (
        type_of(input).LayoutType._shape_types[1].is_static_value
    ), "the hidden size must be static"
    comptime cols = type_of(input).LayoutType._shape_types[1].static_value
    comptime assert (
        type_of(router_weight).LayoutType._shape_types[1].is_static_value
    ), "top_k must be static"
    comptime top_k = type_of(router_weight).LayoutType._shape_types[
        1
    ].static_value
    comptime simd_width = rowwise.pick_simd_width[
        ReduceSum[accum, 1],
        ctx.target,
        ReduceSum[accum, 1]._simd_budget_hint,
        dtype,
        accum,
    ]()
    # A narrower row shares a warp with other rows, and then the branches
    # on a slot below are not uniform around the reduction's shuffles.
    comptime assert (
        cols >= ctx.default_device_info.warp_size * simd_width
    ), "a row must span at least one warp"
    # The unfused norm splits a row this long over blocks when there are
    # few rows; the launch below never does (see its comment).
    comptime assert (
        cols * size_of[accum]() < _SPLITK_MIN_ROW_BYTES
    ), "a row must be below the per-element-output split-K tier"
    var axis_size_accum = Scalar[accum](cols)
    var tokens = Int(output.dim[0]()) - Int(poison == 3)
    var num_experts = Int(weight.dim[0]())

    @inline(.always)
    def body[
        params: rowwise.ContextParams
    ](row_coords: Coord, mut ctx_p: rowwise.Context[params]) {
        var input,
        var weight,
        var restore_order,
        var slot_expert,
        var router_weight,
        var output,
        var axis_size_accum,
        var tokens,
        var num_experts,
        var eps,
    }:
        # Launch row t combines token t. The other rows only give the
        # launch the unfused norm's shape, and with it the norm's tier.
        var t = Int(row_coords[0])
        if t >= tokens:
            return

        comptime row_rank = row_coords.rank

        @inline(.always)
        def square[
            width: Int
        ](
            tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]
        ) {} -> SIMD[accum, width]:
            var f = tile.cast[accum]()
            return f * f

        # `StaticTuple`, not `Array`, so `write` can capture them by copy, and
        # not `SIMD`, whose 8-lane state ptxas miscompiles in this body.
        var row_index = StaticTuple[UInt32, top_k](fill=0)
        var expert = StaticTuple[Int32, top_k](fill=0)
        var inv_rms = StaticTuple[Scalar[accum], top_k](fill=0)
        comptime for k in range(top_k):
            var slot = t * top_k + k
            expert[k] = slot_expert.load[width=1](Coord(slot))[0]
            comptime if poison == 1:
                if Int(expert[k]) >= num_experts:
                    expert[k] = 0
            # Uniform over the threads sharing a row (see the row-width
            # assert), so no tier's barrier or shuffle is split.
            if Int(expert[k]) < num_experts:
                row_index[k] = restore_order.load[width=1](Coord(slot))[0]
                var r = Int(row_index[k])

                @inline(.always)
                def load[
                    width: Int, alignment: Int
                ](idx: DynamicCoord[DType.int, row_rank]) {
                    var input, var r
                } -> SIMD[dtype, width]:
                    return input.load[
                        width=width,
                        alignment=min(
                            input_alignment, alignment * size_of[dtype]()
                        ),
                    ](Coord(r, Int(idx[1])))

                var slot_row = rowwise.Row[
                    params, accum, dtype, 1, row_rank, keep_tile=True
                ](row_coords, ComptimeInt[cols](), ctx_p, load)
                var ssq = slot_row.reduce[ReduceSum[accum, params.simd_width]](
                    square, load
                ).acc[0]
                inv_rms[k] = rsqrt(ssq / axis_size_accum + eps)

        @inline(.always)
        def no_load[
            width: Int, alignment: Int
        ](idx: DynamicCoord[DType.int, row_rank]) {} -> SIMD[dtype, width]:
            return 0

        @inline(.always)
        def write[
            width: Int
        ](tile: SIMD[dtype, width], idx: DynamicCoord[DType.int, row_rank]) {
            var input,
            var weight,
            var router_weight,
            var output,
            var row_index,
            var expert,
            var inv_rms,
            var num_experts,
            var t,
            var ctx_p,
        }:
            var col = Int(idx[1])
            comptime in_bytes = ctx_p.element_alignment[
                dtype, width
            ]() * size_of[dtype]()
            comptime accum_bytes = ctx_p.element_alignment[
                accum, width
            ]() * size_of[accum]()
            var acc = SIMD[accum, width](0)
            comptime for i in range(top_k):
                comptime k = top_k - 1 - i if poison == 5 else i
                var term = SIMD[accum, width](0)
                if Int(expert[k]) < num_experts:
                    var normed = (
                        input.load[
                            width=width,
                            alignment=min(input_alignment, in_bytes),
                        ](Coord(Int(row_index[k]), col)).cast[accum]()
                        * inv_rms[k]
                    )
                    var gamma = weight.load[
                        width=width,
                        alignment=min(weight_alignment, accum_bytes),
                    ](Coord(Int(expert[k]), col))
                    var w = router_weight.load[width=1](Coord(t, k)).cast[
                        accum
                    ]()
                    # Both factors of `* w` are bf16 values, so the product
                    # is exact in float32, and contracting `acc += term` into
                    # an FMA cannot change the sum.
                    comptime if poison == 4:
                        term = normed * gamma * w
                    else:
                        term = (normed * gamma).cast[dtype]().cast[accum]() * w
                acc += term
            output.store[
                width=width,
                alignment=min(output_alignment, accum_bytes),
            ](Coord(t, col), acc)

        var out_row = rowwise.Row[
            params, accum, dtype, 1, row_rank, keep_tile=False
        ](row_coords, ComptimeInt[cols](), ctx_p, no_load)
        out_row.elementwise(write, no_load)

    # The norm's launch parameters, so each slot reduces as it does, except
    # `dtype_size`. Left 0, it keeps this launch off the per-element-output
    # split-K tier: that tier runs one reduce per launch, and this body runs
    # one per local slot. The row-width assert above keeps the norm off it
    # too. Both pass `num_phases=2`, which keeps them off the reduce split-K
    # tier.
    var shape = input.layout.shape_coord()
    comptime if poison == 2:
        shape = rebind[type_of(shape)](output.layout.shape_coord())
    rowwise.launch[
        axis=1,
        simd_width=simd_width,
        num_phases=2,
        computationally_expensive=True,
        name="routed_rows_expert_rms_norm_finalize",
    ](body, shape, ctx)


@extensibility.register("norm.routed_rows_expert_rms_norm_finalize")
struct RoutedRowsExpertRMSNormFinalize:
    """Registers the `norm.routed_rows_expert_rms_norm_finalize` graph op."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        restore_order: Some[Input & Tensor],
        slot_expert: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        eps: Float32,
        ctx: DeviceContext,
    ) raises:
        """Sums each token's local slots, each normed with its expert's weight.

        Runs `routed_rows_expert_rms_norm_finalize`, which gives the slots,
        the bit-for-bit conditions and the row-width bounds.

        Args:
            output: One float32 row per token `[tokens, hidden]`.
            input: The bf16 expert outputs in expert order
                `[tokens * top_k, hidden]`.
            weight: Each local expert's float32 norm weight
                `[experts, hidden]`.
            restore_order: Each slot's row in `input`, uint32.
            slot_expert: Each slot's local expert, int32; `weight`'s row
                count or more for another device's.
            router_weight: Each slot's bf16 weight `[tokens, top_k]`.
            eps: The norm's epsilon.
            ctx: Device context.

        Constraints:
            Runs on GPU only. `input` and `router_weight` are bf16; `output`
            and `weight` are float32. The hidden size and `top_k` are
            static, and the hidden size meets
            `routed_rows_expert_rms_norm_finalize`'s bounds.

        Raises:
            Error: If the launch fails.
        """
        comptime assert (
            ctx.target.is_gpu()
        ), "norm.routed_rows_expert_rms_norm_finalize is GPU only"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(restore_order), TileTensorable)
        comptime assert conforms_to(type_of(slot_expert), TileTensorable)
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime dtype = type_of(input).dtype
        comptime assert dtype == DType.bfloat16, "the expert rows must be bf16"
        comptime accum = get_accum_type[dtype]()
        comptime assert type_of(output).dtype == accum
        comptime assert type_of(weight).dtype == accum
        comptime assert (
            type_of(router_weight).dtype == dtype
        ), "the router weights must be bf16"
        routed_rows_expert_rms_norm_finalize[
            input_alignment=type_of(input).alignment,
            weight_alignment=type_of(weight).alignment,
            output_alignment=type_of(output).alignment,
        ](
            output.to_tile_tensor[DType.float32](),
            input.to_tile_tensor[DType.bfloat16](),
            weight.to_tile_tensor[DType.float32](),
            restore_order.to_tile_tensor[DType.uint32](),
            slot_expert.to_tile_tensor[DType.int32](),
            router_weight.to_tile_tensor[DType.bfloat16](),
            eps,
            ctx,
        )
