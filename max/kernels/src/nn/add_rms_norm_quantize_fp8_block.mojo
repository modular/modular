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
"""Residual add, RMSNorm and FP8 block quantize of a 6144-wide row, in one
launch.

`add_rms_norm_quantize_fp8_block` writes `sum = bf16(x + y)`, the row's
RMS-normalized form `bf16(bf16(sum * inv_rms) * gamma)`, that row in FP8 E4M3,
and one float32 scale per 128 columns in the group-major layout the FP8 block
matmul reads (`[48, rows padded]`). A CTA per row, 256 threads; thread `t`
owns the three 8-channel pieces that start at `(p * 256 + t) * 8`, so a warp's
loads of one piece are contiguous.

The sum of squares follows the rowwise RMSNorm the graph compiler builds for
the unfused chain (the block tier at width 8 and 256 threads): each thread
adds its pieces' squares lane by lane into one 8-wide accumulator and reduces
it once, each warp sums its threads with a butterfly, and every warp folds the
eight warp partials with a second butterfly, as `block.sum` does. So the sum,
the normalized row, the FP8 bytes and the scales equal the unfused add, norm
and quantize bit for bit.

The kernel is the port of the Moka component
`Kernels/moka/kernels/moka_normq/add_normq_plan.mojo` (with
`TRANSPOSED_SCALES=1`, the default `PIECES=3` and `STORE_NORMED=1`), and
matches it bit for bit.
"""

from std.math import rsqrt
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
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    pdl_launch_attributes,
)
from max.gpu.sync import barrier
from internal_utils.fp8_utils import compute_dynamic_fp8_scale, fp8_quantize
from layout import TileTensor

comptime ADD_NORMQ_COLS = 6144
"""Channels per row: Mistral Large 4's hidden width."""
comptime ADD_NORMQ_GROUP = 128
"""Columns per FP8 block scale."""
comptime ADD_NORMQ_GROUPS = ADD_NORMQ_COLS // ADD_NORMQ_GROUP
comptime _W = 8
comptime _PIECES = 3
comptime _THREADS = ADD_NORMQ_COLS // (_W * _PIECES)
comptime _WARPS = _THREADS // WARP_SIZE
comptime _LANES_PER_GROUP = ADD_NORMQ_GROUP // _W
comptime _SCALE_UB = Float32(1200.0)
"""The dynamic scale's upper bound, as the chain's quantize takes it."""
comptime _Piece = SIMD[DType.bfloat16, _W]


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_THREADS))
)
@__name("add_rms_norm_quantize_fp8_block_6144")
def _add_normq_kernel(
    x: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    y: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    gamma: ImmPointer[BFloat16, ImmUnsafeUntrackedOrigin],
    sum_out: MutPointer[BFloat16, MutUnsafeUntrackedOrigin],
    normed_out: MutPointer[BFloat16, MutUnsafeUntrackedOrigin],
    fp8_out: MutPointer[Scalar[.float8_e4m3fn], MutUnsafeUntrackedOrigin],
    scales: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    epsilon: Float32,
    mpad: Int32,
):
    var row = block_idx.x
    var t = thread_idx.x
    var red = stack_allocation[
        _WARPS, Float32, address_space=AddressSpace.shared
    ]()
    with PDL():
        var base = row * ADD_NORMQ_COLS
        var sums = Array[_Piece, _PIECES](fill=_Piece(0))
        var squares = SIMD[.float32, _W](0)
        comptime for p in range(_PIECES):
            var col = (p * _THREADS + t) * _W
            var xv = x.unsafe_load[width=_W, alignment=_W * 2](base + col)
            var yv = y.unsafe_load[width=_W, alignment=_W * 2](base + col)
            var s = (xv.cast[.float32]() + yv.cast[.float32]()).cast[
                .bfloat16
            ]()
            sum_out.unsafe_store[alignment=_W * 2](base + col, s)
            sums[p] = s
            var v = s.cast[.float32]()
            squares += v * v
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
        var ssq = warp.lane_group_sum[num_lanes=WARP_SIZE](mine)
        var inv = rsqrt(ssq / Float32(ADD_NORMQ_COLS) + epsilon)

        comptime for p in range(_PIECES):
            var col = (p * _THREADS + t) * _W
            var group = col // ADD_NORMQ_GROUP
            var g = gamma.unsafe_load[width=_W, alignment=_W * 2](col)
            var piece = (
                sums[p].cast[.float32]() * SIMD[.float32, _W](inv)
            ).cast[.bfloat16]() * g
            var values = piece.cast[.float32]()
            var group_max = warp.lane_group_max[num_lanes=_LANES_PER_GROUP](
                abs(values).reduce_max()
            )
            var scale, recip = compute_dynamic_fp8_scale[.float8_e4m3fn](
                group_max, _SCALE_UB
            )
            normed_out.unsafe_store[alignment=_W * 2](base + col, piece)
            fp8_out.unsafe_store[alignment=_W](
                base + col, fp8_quantize[.float8_e4m3fn](values, recip)
            )
            if t % _LANES_PER_GROUP == 0:
                scales.unsafe_offset(group * Int(mpad) + row)[] = scale


def _check_rows[
    dtype: DType, //
](name: StaticString, tensor: TileTensor[dtype, ...], rows: Int) raises:
    """Refuses a row operand that is not a contiguous `[rows, 6144]` tensor,
    since the kernel addresses each row at `row * 6144`."""
    comptime assert tensor.flat_rank == 2, "a row operand is rank 2"
    if (
        Int(tensor.dim[0]()) != rows
        or Int(tensor.dim[1]()) != ADD_NORMQ_COLS
        or Int(tensor.dynamic_stride(1)) != 1
        or Int(tensor.dynamic_stride(0)) != ADD_NORMQ_COLS
    ):
        raise Error(
            "add_rms_norm_quantize_fp8_block: ",
            name,
            " must be a contiguous [rows, ",
            ADD_NORMQ_COLS,
            "] tensor",
        )


def add_rms_norm_quantize_fp8_block(
    sum_out: TileTensor[mut=True, .bfloat16, ...],
    normed_out: TileTensor[mut=True, .bfloat16, ...],
    fp8_out: TileTensor[mut=True, .float8_e4m3fn, ...],
    scales: TileTensor[mut=True, .float32, ...],
    x: TileTensor[.bfloat16, ...],
    y: TileTensor[.bfloat16, ...],
    gamma: TileTensor[.bfloat16, ...],
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    """Writes `bf16(x + y)`, its RMSNorm, the norm's FP8 form and the FP8
    block scales, in one launch.

    Args:
        sum_out: `[rows, 6144]` `bf16(x + y)`, the next residual.
        normed_out: `[rows, 6144]` RMS-normalized sum.
        fp8_out: `[rows, 6144]` the normalized row in FP8 E4M3.
        scales: `[48, rows padded]` float32 scales, one per 128 columns of a
            row, group-major.
        x: `[rows, 6144]` the residual, rows contiguous.
        y: `[rows, 6144]` the branch output, rows contiguous.
        gamma: `[6144]` the RMSNorm weight.
        epsilon: The RMSNorm epsilon.
        ctx: The device context.

    Raises:
        Error: If `x`, `y`, `sum_out`, `normed_out` or `fp8_out` is not a
            contiguous `[rows, 6144]` tensor, if `gamma` is not 6144
            contiguous elements, if `scales` is not a row-major
            `[48, rows padded]` tensor, or if the launch fails.
    """
    comptime assert gamma.flat_rank == 1, "gamma is [6144]"
    comptime assert scales.flat_rank == 2
    comptime assert x.flat_rank == 2
    var rows = Int(x.dim[0]())
    _check_rows("x", x, rows)
    _check_rows("y", y, rows)
    _check_rows("sum_out", sum_out, rows)
    _check_rows("normed_out", normed_out, rows)
    _check_rows("fp8_out", fp8_out, rows)
    if (
        Int(gamma.dim[0]()) != ADD_NORMQ_COLS
        or Int(gamma.dynamic_stride(0)) != 1
    ):
        raise Error(
            "add_rms_norm_quantize_fp8_block: gamma must be ",
            ADD_NORMQ_COLS,
            " contiguous elements",
        )
    var mpad = Int(scales.dim[1]())
    if (
        Int(scales.dim[0]()) != ADD_NORMQ_GROUPS
        or mpad < rows
        or Int(scales.dynamic_stride(1)) != 1
        or Int(scales.dynamic_stride(0)) != mpad
    ):
        raise Error(
            "add_rms_norm_quantize_fp8_block: the scales must be [",
            ADD_NORMQ_GROUPS,
            ", rows padded], one per ",
            ADD_NORMQ_GROUP,
            " columns",
        )
    if rows == 0:
        return
    ctx.enqueue_function[_add_normq_kernel](
        x.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        y.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        gamma.unsafe_ptr()
        .as_imm()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        sum_out.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        normed_out.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        fp8_out.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        scales.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        epsilon,
        Int32(mpad),
        grid_dim=rows,
        block_dim=_THREADS,
        attributes=pdl_launch_attributes(PDLLevel.ON),
    )
