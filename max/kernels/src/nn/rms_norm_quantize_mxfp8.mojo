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
"""RMSNorm and MXFP8 block quantize of a decode-sized row, in one launch.

Target: SM100 (B200). `rms_norm_quantize_mxfp8` writes the E4M3 codes and the
E8M0 scale per 32 columns, in the rank-5 interleaved scale layout the
block-scaled matmul reads, of `rms_norm(x)`. `rms_norm_quantize_mxfp8_dual`
does that for two inputs that share a weight, in one launch.

A CTA per row, 256 threads; thread `t` owns the 8-column pieces that start at
`(p * 256 + t) * 8`, so a warp's loads of one piece are contiguous and a
scale block is four adjacent lanes.

The sum of squares follows the rowwise RMSNorm the graph compiler builds for
the unfused chain. Each thread adds its pieces' squares lane by lane into one
8-wide accumulator and reduces it once. The graph picks its reduction from the
row width (bfloat16, width 8, 4-warp blocks for the warp tier, 256 threads for
the block tier), and this kernel reproduces the two tiers it can run on:

- A row of up to 2048 columns is one warp's in the graph (the warp tier): each
  lane adds its chunks in order and the warp sums its lanes with a butterfly,
  which here warp 0 does after the warps trade their squares through shared
  memory.
- A row of more than 2048 and under 8192 columns is a block's, 256 threads
  (`rowwise_block_*_w8_bs256` in a profile): each warp sums its threads with a
  butterfly and every warp folds the warp partials with a second butterfly, as
  `block.sum` does.

From 8192 columns the graph runs a block of 1024 threads when it has fewer rows
than the device has SMs, a different summation order, so the kernel refuses
those widths. The production widths 7168 (block) and 2048 (warp) are covered.
The mean is the sum divided by the width. The normalized value is rounded to
bfloat16 where `rms_norm` rounds it, and the scale and codes come from
`compute_mxfp8_block_scale` as `quantize_dynamic_scaled_fp4fp8` takes them, so
for the widths above the codes and scales equal the unfused norm and quantize
bit for bit.

The gamma form is the Gemma one (`multiply_before_cast=True`): the weight
offset is added to gamma and multiplies the normalized row in float32 before
the cast. Blocks past the last row zero the scales of the padding rows, which
the tensor cores read.
"""

from std.math import align_up, ceildiv, fma, rsqrt
from std.memory import stack_allocation
from std.utils.index import StaticTuple
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    block_idx,
    lane_id,
    thread_idx,
)
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.primitives.grid_controls import PDL, PDLLevel, pdl_launch_config
from max.gpu.primitives.warp import lane_group_max
from max.gpu.sync import barrier
from layout import Coord, TileTensor
from layout.layout import TensorLayout
from linalg.block_scaled_utils import compute_mxfp8_block_scale
from linalg.fp4_utils import (
    MXFP8_SF_DTYPE,
    MXFP8_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
    SF_MN_GROUP_SIZE,
)

comptime _W = 8
"""Columns one thread owns per piece."""
comptime _THREADS = 256
comptime _WARPS = _THREADS // WARP_SIZE
comptime _LANES_PER_BLOCK = MXFP8_SF_VECTOR_SIZE // _W
comptime _OUT_DTYPE = DType.float8_e4m3fn
comptime _IN_DTYPE = DType.bfloat16
comptime _Piece = SIMD[DType.bfloat16, _W]


@always_inline
def _divide_by_width[width: Float32](x: Float32) -> Float32:
    """Returns `x / width`, rounded as the division is.

    The graph's `rms_norm` divides the sum of squares by the width, and a
    multiply by the reciprocal differs in the last bit for widths that are not
    powers of two. Here the reciprocal's product is corrected with its exact
    remainder, which is the same bits as the divide for every float from 2^-72
    up to infinity and avoids the slow divide sequence. Below that the mean
    is under the epsilon's last bit.
    """
    comptime reciprocal = Float32(1) / width
    var quotient = x * reciprocal
    var remainder = fma(-quotient, width, x)
    # An infinite sum makes the remainder NaN.
    return quotient if quotient > Float32.max_finite else fma(
        remainder, reciprocal, quotient
    )


# Hand-written because the sum of squares must match the graph compiler's
# `ops.rms_norm` bit for bit, a numeric constraint beyond the schedule that a
# Moka port would have to reproduce.
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_THREADS))
)
@__name("rms_norm_quantize_mxfp8_kernel")
def _rms_norm_quantize_mxfp8_kernel[
    scales_layout: TensorLayout,
    *,
    cols: Int,
    weight_offset: Float32,
](
    x0: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    x1: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    gamma: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    out0: MutPointer[Scalar[_OUT_DTYPE], MutUnsafeUntrackedOrigin],
    out1: MutPointer[Scalar[_OUT_DTYPE], MutUnsafeUntrackedOrigin],
    scales0: TileTensor[MXFP8_SF_DTYPE, scales_layout, MutAnyOrigin],
    scales1: MutPointer[Scalar[MXFP8_SF_DTYPE], MutUnsafeUntrackedOrigin],
    epsilon: Float32,
    rows: Int32,
):
    comptime pieces = ceildiv(cols // _W, _THREADS)
    # Threads past this index own no column in the last piece. A whole number
    # of warps, so the group max below stays warp uniform.
    comptime last_piece_threads = cols // _W - (pieces - 1) * _THREADS
    comptime sf_cols = cols // MXFP8_SF_VECTOR_SIZE
    # The graph's rowwise launch gives a row of up to 32 lanes * 8 columns * 8
    # chunks to one warp, and longer rows to the block tier.
    comptime warp_tier = cols <= WARP_SIZE * _W * 8
    comptime assert cols < 1024 * _W, (
        "from 8192 columns the graph's rms_norm may run a 1024-thread block,"
        " whose summation order this kernel does not reproduce"
    )
    comptime assert cols % (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K) == 0, (
        "the row must be whole scale atoms, or the scales past it would need"
        " zeroing"
    )
    comptime assert last_piece_threads % WARP_SIZE == 0, (
        "the last piece must cover whole warps: the block-scale max is a warp"
        " shuffle"
    )
    comptime assert (
        sf_cols <= _THREADS
    ), "a padding row's scales are zeroed one per thread"

    var row = block_idx.x
    var second = block_idx.y == 1
    var t = thread_idx.x
    var x = x1 if second else x0
    var out = out1 if second else out0
    var scale_ptr = (
        scales1 if second else scales0.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
    )
    var red = stack_allocation[
        _WARPS, Float32, address_space=AddressSpace.shared
    ]()

    with PDL[overlap_at_beginning=True]():
        if row >= Int(rows):
            # Tensor cores read the scales of padding rows, so they must be 0.
            if t < sf_cols:
                var pad_offset = scales0.layout[linear_idx_type=.uint32](
                    Coord(
                        row // SF_MN_GROUP_SIZE,
                        t // SF_ATOM_K,
                        row % SF_ATOM_M[0],
                        row % SF_MN_GROUP_SIZE // SF_ATOM_M[0],
                        t % SF_ATOM_K,
                    )
                )
                scale_ptr.unsafe_offset(Int(pad_offset))[] = Scalar[
                    MXFP8_SF_DTYPE
                ](0.0)
            return

        var base = row * cols
        var pieces_x = Array[_Piece, pieces](fill=_Piece(0))
        var squares = SIMD[.float32, _W](0)
        comptime for p in range(pieces):
            var col = (p * _THREADS + t) * _W
            comptime if p == pieces - 1 and last_piece_threads < _THREADS:
                if t < last_piece_threads:
                    var xv = x.unsafe_load[width=_W, alignment=_W * 2](
                        base + col
                    )
                    pieces_x[p] = xv
                    var v = xv.cast[.float32]()
                    squares += v * v
            else:
                var xv = x.unsafe_load[width=_W, alignment=_W * 2](base + col)
                pieces_x[p] = xv
                var v = xv.cast[.float32]()
                squares += v * v

        var ssq: Float32
        comptime if warp_tier:
            # One warp per row in the graph: lane `l` adds the squares of its
            # chunk-`c` pieces in chunk order, then the warp sums the lanes.
            # Warp `c` here holds chunk `c`, so warp 0 folds the chunks from
            # shared memory. Each half of a thread's squares is a plane, so a
            # warp's 16-byte accesses are contiguous.
            var chunk_squares = stack_allocation[
                _THREADS * _W,
                Float32,
                alignment=16,
                address_space=AddressSpace.shared,
            ]()
            comptime half = _W // 2
            chunk_squares.unsafe_store[alignment=16](
                t * half, squares.slice[half, offset=0]()
            )
            chunk_squares.unsafe_store[alignment=16](
                (_THREADS + t) * half, squares.slice[half, offset=half]()
            )
            barrier()
            if t < WARP_SIZE:
                var lane_squares = SIMD[.float32, _W](0)
                comptime for c in range(cols // (WARP_SIZE * _W)):
                    var chunk = c * WARP_SIZE + t
                    lane_squares += chunk_squares.unsafe_load[
                        width=half, alignment=16
                    ](chunk * half).join(
                        chunk_squares.unsafe_load[width=half, alignment=16](
                            (_THREADS + chunk) * half
                        )
                    )
                var total = warp.lane_group_sum[num_lanes=WARP_SIZE](
                    lane_squares.reduce_add()
                )
                if t == 0:
                    red.unsafe_offset(0)[] = total
            barrier()
            ssq = red.unsafe_offset(0)[]
        else:
            var part = warp.lane_group_sum[num_lanes=WARP_SIZE](
                squares.reduce_add()
            )
            if lane_id() == 0:
                red.unsafe_offset(t // WARP_SIZE)[] = part
            barrier()
            # `block.sum` folds the warp partials this way.
            var mine = Float32(0)
            if Int(lane_id()) < _WARPS:
                mine = red.unsafe_offset(Int(lane_id()))[]
            ssq = warp.lane_group_sum[num_lanes=WARP_SIZE](mine)
        var inv = rsqrt(_divide_by_width[Float32(cols)](ssq) + epsilon)

        comptime for p in range(pieces):
            var col = (p * _THREADS + t) * _W
            var owns_piece = True
            comptime if p == pieces - 1:
                owns_piece = t < last_piece_threads
            if owns_piece:
                var g = gamma.unsafe_load[width=_W, alignment=_W * 2](col)
                var normed = (
                    (pieces_x[p].cast[.float32]() * SIMD[.float32, _W](inv))
                    * (
                        g.cast[.float32]()
                        + SIMD[.float32, _W](
                            weight_offset.cast[DType.bfloat16]().cast[
                                .float32
                            ]()
                        )
                    )
                ).cast[.bfloat16]()
                var group_max = lane_group_max[num_lanes=_LANES_PER_BLOCK](
                    abs(normed).reduce_max()
                ).cast[.float32]()
                var e8m0_scale: Scalar[MXFP8_SF_DTYPE]
                var out_scale: Float32
                var block_is_dead: Bool
                e8m0_scale, out_scale, block_is_dead = (
                    compute_mxfp8_block_scale[MXFP8_SF_DTYPE](group_max)
                )
                var quantized = (normed.cast[.float32]() * out_scale).cast[
                    _OUT_DTYPE
                ]()
                # A dead block's multiplier is 0; store zeros, not inf * 0.
                if block_is_dead:
                    quantized = type_of(quantized)(0)
                out.unsafe_store[alignment=_W](base + col, quantized)
                if col % MXFP8_SF_VECTOR_SIZE == 0:
                    var sf_offset = scales0.layout[linear_idx_type=.uint32](
                        Coord(
                            row // SF_MN_GROUP_SIZE,
                            col // (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K),
                            row % SF_ATOM_M[0],
                            row % SF_MN_GROUP_SIZE // SF_ATOM_M[0],
                            col // MXFP8_SF_VECTOR_SIZE % SF_ATOM_K,
                        )
                    )
                    scale_ptr.unsafe_offset(Int(sf_offset))[] = e8m0_scale


def _check_row_operand[
    dtype: DType, //
](
    name: StaticString, tensor: TileTensor[dtype, ...], rows: Int, cols: Int
) raises:
    """Refuses an operand that is not a contiguous `[rows, cols]` tensor, since
    the kernel addresses each row at `row * cols`."""
    comptime assert tensor.flat_rank == 2, "a row operand is rank 2"
    if (
        Int(tensor.dim[0]()) != rows
        or Int(tensor.dim[1]()) != cols
        or Int(tensor.dynamic_stride(1)) != 1
        or Int(tensor.dynamic_stride(0)) != cols
    ):
        raise Error(
            "rms_norm_quantize_mxfp8: ",
            name,
            " must be a contiguous [",
            rows,
            ", ",
            cols,
            "] tensor",
        )


def _launch[
    weight_offset: Float32,
    *,
    dual: Bool,
](
    out0: TileTensor[mut=True, _OUT_DTYPE, address_space=.generic, ...],
    scales0: TileTensor[mut=True, MXFP8_SF_DTYPE, address_space=.generic, ...],
    x0: TileTensor[_IN_DTYPE, address_space=.generic, ...],
    gamma: TileTensor[_IN_DTYPE, address_space=.generic, ...],
    epsilon: Float32,
    ctx: DeviceContext,
    x1: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    out1: MutPointer[Scalar[_OUT_DTYPE], MutUnsafeUntrackedOrigin],
    scales1: MutPointer[Scalar[MXFP8_SF_DTYPE], MutUnsafeUntrackedOrigin],
) raises:
    comptime assert gamma.flat_rank == 1, "gamma is [cols]"
    comptime assert x0.flat_rank == 2 and out0.flat_rank == 2
    comptime assert scales0.flat_rank == 5, "the scales are rank 5"
    comptime cols = x0.static_shape[1]
    comptime assert cols > 0, "the row width must be static"
    var rows = Int(x0.dim[0]())
    _check_row_operand("x", x0, rows, cols)
    _check_row_operand("out", out0, rows, cols)
    if Int(gamma.dim[0]()) != cols or Int(gamma.dynamic_stride(0)) != 1:
        raise Error(
            "rms_norm_quantize_mxfp8: gamma must be ",
            cols,
            " contiguous elements",
        )
    if Int(scales0.dim[0]()) != ceildiv(rows, SF_MN_GROUP_SIZE) or Int(
        scales0.dim[1]()
    ) != cols // (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K):
        raise Error(
            "rms_norm_quantize_mxfp8: scales must have ceildiv(rows, ",
            SF_MN_GROUP_SIZE,
            ") row groups and ",
            cols // (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K),
            " column groups",
        )
    if rows == 0:
        return
    comptime kernel = _rms_norm_quantize_mxfp8_kernel[
        scales0.LayoutType, cols=cols, weight_offset=weight_offset
    ]
    ctx.enqueue_function[kernel](
        x0.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        x1,
        gamma.unsafe_ptr()
        .as_imm()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        out0.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        out1,
        scales0.as_unsafe_any_origin(),
        scales1,
        epsilon,
        Int32(rows),
        execution_config=pdl_launch_config(
            grid_dim=(align_up(rows, SF_MN_GROUP_SIZE), 2 if dual else 1),
            block_dim=_THREADS,
            pdl_level=PDLLevel.ON,
        ),
    )


def rms_norm_quantize_mxfp8[
    weight_offset: Float32 = 1.0
](
    output: TileTensor[mut=True, _OUT_DTYPE, address_space=.generic, ...],
    scales: TileTensor[mut=True, MXFP8_SF_DTYPE, address_space=.generic, ...],
    x: TileTensor[_IN_DTYPE, address_space=.generic, ...],
    gamma: TileTensor[_IN_DTYPE, address_space=.generic, ...],
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    """Writes the MXFP8 form of `rms_norm(x, gamma)` in one launch.

    The norm is `bf16((x * inv_rms) * (gamma + weight_offset))`, the Gemma form
    with `multiply_before_cast=True`. The codes and scales equal that
    `rms_norm` followed by `quantize_dynamic_block_scaled` bit for bit.

    Parameters:
        weight_offset: Constant added to `gamma`.

    Args:
        output: `[rows, cols]` E4M3 codes.
        scales: E8M0 scales in the rank-5 interleaved layout,
            `[ceildiv(rows, 128), cols / 128, 32, 4, 4]`.
        x: `[rows, cols]` bfloat16, rows contiguous.
        gamma: `[cols]` bfloat16 RMSNorm weight.
        epsilon: Added to each mean square, as float32.
        ctx: The device context.

    Raises:
        Error: If an operand is not contiguous, `gamma` is not `cols` long, the
            scales do not cover `rows` and `cols`, or if the launch fails.
    """
    _launch[weight_offset, dual=False](
        output,
        scales,
        x,
        gamma,
        epsilon,
        ctx,
        x.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        output.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        scales.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )


def rms_norm_quantize_mxfp8_dual[
    weight_offset: Float32 = 1.0
](
    output0: TileTensor[mut=True, _OUT_DTYPE, address_space=.generic, ...],
    scales0: TileTensor[mut=True, MXFP8_SF_DTYPE, address_space=.generic, ...],
    x0: TileTensor[_IN_DTYPE, address_space=.generic, ...],
    output1: TileTensor[mut=True, _OUT_DTYPE, address_space=.generic, ...],
    scales1: TileTensor[mut=True, MXFP8_SF_DTYPE, address_space=.generic, ...],
    x1: TileTensor[_IN_DTYPE, address_space=.generic, ...],
    gamma: TileTensor[_IN_DTYPE, address_space=.generic, ...],
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    """Writes the MXFP8 form of `rms_norm(x0, gamma)` and `rms_norm(x1, gamma)`
    in one launch.

    Each input equals what `rms_norm_quantize_mxfp8` writes for it alone.

    Parameters:
        weight_offset: Constant added to `gamma`.

    Args:
        output0: `[rows, cols]` E4M3 codes of the first input.
        scales0: Its interleaved E8M0 scales.
        x0: `[rows, cols]` bfloat16, the first input.
        output1: `[rows, cols]` E4M3 codes of the second input.
        scales1: Its interleaved E8M0 scales, laid out as `scales0` is.
        x1: `[rows, cols]` bfloat16, the second input.
        gamma: `[cols]` bfloat16 RMSNorm weight both inputs share.
        epsilon: Added to each mean square, as float32.
        ctx: The device context.

    Raises:
        Error: If an operand is not contiguous, `gamma` is not `cols` long, the
            scales do not cover `rows` and `cols`, or if the launch fails.
    """
    comptime cols = x0.static_shape[1]
    var rows = Int(x0.dim[0]())
    _check_row_operand("x1", x1, rows, cols)
    _check_row_operand("output1", output1, rows, cols)
    comptime assert scales1.flat_rank == 5, "the scales are rank 5"
    comptime for i in range(5):
        if Int(scales1.dim[i]()) != Int(scales0.dim[i]()) or Int(
            scales1.dynamic_stride(i)
        ) != Int(scales0.dynamic_stride(i)):
            raise Error(
                "rms_norm_quantize_mxfp8_dual: scales1 must be laid out as"
                " scales0 is"
            )
    _launch[weight_offset, dual=True](
        output0,
        scales0,
        x0,
        gamma,
        epsilon,
        ctx,
        x1.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        output1.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        scales1.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
