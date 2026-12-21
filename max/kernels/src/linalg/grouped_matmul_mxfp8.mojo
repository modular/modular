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
"""Grouped MXFP8 weight matmul for mixture-of-experts without tensor cores.

A checkpoint can mix formats layer by layer: the Inkling 2 Mini stack is
NVFP4 for its first twenty layers and MXFP8 for its last four. The
block-scaled grouped matmul feeds its scales to the SM100 scale-factor path,
so the MXFP8 layers of a device without it fall back to dequantizing every
expert to bfloat16, which keeps a stack four times the packed size resident
and reads it as dense rows.

This kernel reads the `float8_e4m3fn` weights and their `float8_e8m0fnu`
block scales in place instead. One CTA owns a tile of weight rows of one
expert and applies it to a block of activation rows before reloading, so a
group of a few hundred rows does not re-read every weight once per row.
"""

import max.gpu.primitives.warp as warp
from layout import (
    Coord,
    TensorLayout,
    TileTensor,
    row_major,
    stack_allocation,
)
from max.gpu import WARP_SIZE, block_idx, thread_idx
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.sync import barrier
from std.math import ceildiv
from std.utils.numerics import get_accum_type
from std.utils.static_tuple import StaticTuple

comptime MXFP8_TILE_N = 4
comptime MXFP8_ROW_BLOCK = 4
comptime MXFP8_NUM_THREADS = 128
# K elements one weight load covers, which is also one block scale's span.
comptime MXFP8_K_PER_LOAD = 32


@always_inline
def _e8m0_scale(exponent: Scalar[.float8_e8m0fnu]) -> Scalar[.float32]:
    """Decodes one E8M0 block scale to float32.

    The format stores a biased exponent and no mantissa, and its own
    conversion already maps the two special bytes the way CUTLASS does: `0`
    is `2^-127`, the smallest float32 subnormal, and `255` is NaN rather than
    infinity.
    """
    return exponent.cast[.float32]()


@always_inline
def _block_dot32[
    a_type: DType,
](a: SIMD[a_type, 32], b: SIMD[.float32, 32]) -> Scalar[.float32]:
    """Dots one 32-element scale block, the width of one MXFP8 block scale."""
    return (a.cast[.float32]() * b).reduce_add()


@__name(
    t"mxfp8_grouped_prefill_{c_type}_{a_type}_{MXFP8_TILE_N}_{MXFP8_ROW_BLOCK}"
)
def mxfp8_grouped_prefill_kernel[
    c_type: DType,
    a_type: DType,
    CLayout: TensorLayout,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    BScalesLayout: TensorLayout,
    AOffsetsLayout: TensorLayout,
    ExpertIdsLayout: TensorLayout,
](
    c: TileTensor[mut=True, c_type, CLayout, MutUnsafeUntrackedOrigin],
    a: TileTensor[mut=False, a_type, ALayout, ImmUnsafeUntrackedOrigin],
    b: TileTensor[mut=False, .float8_e4m3fn, BLayout, ImmUnsafeUntrackedOrigin],
    b_scales: TileTensor[
        mut=False, .float8_e8m0fnu, BScalesLayout, ImmUnsafeUntrackedOrigin
    ],
    a_offsets: TileTensor[
        mut=False, .uint32, AOffsetsLayout, ImmUnsafeUntrackedOrigin
    ],
    expert_ids: TileTensor[
        mut=False, .int32, ExpertIdsLayout, ImmUnsafeUntrackedOrigin
    ],
):
    """Computes one `tile_n`-wide block of one active expert's rows in row blocks.

    Grid `(ceildiv(n, tile_n), 1, num_active_experts)`. Each pass holds the
    tile's weight rows in registers and dots them against `row_block`
    activation rows, so the weight traffic is paid once per pass rather than
    once per row. A slot whose id is negative was routed to another device and
    its rows are zeroed, so the combining sum sees nothing from it.

    Parameters:
        c_type: Output element type.
        a_type: Activation element type.
        CLayout: Output layout.
        ALayout: Activation layout.
        BLayout: Weight layout, `(experts, n, k)`.
        BScalesLayout: Weight block-scale layout, `(experts, n, k / 32)`.
        AOffsetsLayout: Group offset layout.
        ExpertIdsLayout: Expert id layout.

    Args:
        c: Output tensor, `(total_tokens, n)`.
        a: Activation tensor, `(total_tokens, k)`, unpacked.
        b: Expert weights, `(num_experts, n, k)`.
        b_scales: Weight block scales, `(num_experts, n, k / 32)`.
        a_offsets: Per-group row offsets into `a`, one more than the groups.
        expert_ids: Expert id per group.
    """
    comptime tile_n = MXFP8_TILE_N
    comptime row_block = MXFP8_ROW_BLOCK
    comptime num_threads = MXFP8_NUM_THREADS
    comptime num_warps = num_threads // WARP_SIZE
    comptime k_step = MXFP8_K_PER_LOAD
    comptime accum_type = get_accum_type[a_type]()
    comptime assert (
        num_threads % WARP_SIZE == 0
    ), "threads per CTA must be whole warps"

    var N = Int(b.dim[1]())
    var K = Int(b.dim[2]())

    var slot = block_idx.z
    var expert = Int(expert_ids.load((slot,)))
    var start = Int(a_offsets.load((slot,)))
    var stop = Int(a_offsets.load((slot + 1,)))
    var n0 = block_idx.x * tile_n
    var tid = thread_idx.x

    if n0 >= N or start >= stop:
        return

    var rows = stop - start
    var cols = min(tile_n, N - n0)

    if expert < 0:
        if tid < cols:
            for r in range(rows):
                c.store(Coord(start + r, n0 + tid), Scalar[c_type](0))
        return

    var shmem = stack_allocation[accum_type, address_space=.shared](
        row_major[1, num_warps * row_block * tile_n]()
    )
    var lane = tid % WARP_SIZE
    var warp_slot = tid // WARP_SIZE
    var acc = SIMD[accum_type, row_block * tile_n](0)

    for r0 in range(0, rows, row_block):
        comptime for i in range(row_block * tile_n):
            acc[i] = 0
        for k0 in range(tid * k_step, K, num_threads * k_step):
            # One weight row of the tile and its scale, held in registers for
            # the whole row block.
            var w = StaticTuple[SIMD[.float8_e4m3fn, 32], tile_n]()
            var s = StaticTuple[Scalar[.float32], tile_n]()
            var k_scale = k0 // MXFP8_K_PER_LOAD
            comptime for j in range(tile_n):
                var n = min(n0 + j, N - 1)
                w[j] = b.load[width=32](Coord(expert, n, k0))
                s[j] = _e8m0_scale(b_scales.load((expert, n, k_scale)))
            comptime for r in range(row_block):
                if r0 + r < rows:
                    var av = a.load[width=32](Coord(start + r0 + r, k0))
                    comptime for j in range(tile_n):
                        acc[r * tile_n + j] += Scalar[accum_type](
                            _block_dot32(av, w[j].cast[.float32]()) * s[j]
                        )

        comptime for i in range(row_block * tile_n):
            var partial = warp.sum(acc[i])
            if lane == 0:
                shmem[0, warp_slot * row_block * tile_n + i] = partial
        barrier()

        if tid < row_block * tile_n:
            var r_out = tid // tile_n
            var j_out = tid % tile_n
            if r0 + r_out < rows and j_out < cols:
                var total = Scalar[accum_type](0)
                for w in range(num_warps):
                    total += shmem[0, w * row_block * tile_n + tid]
                c.store(
                    Coord(start + r0 + r_out, n0 + j_out),
                    Scalar[c_type](total),
                )
        barrier()


def grouped_matmul_mxfp8(
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[mut=False, address_space=.generic, ...],
    b: TileTensor[mut=False, .float8_e4m3fn, address_space=.generic, ...],
    b_scales: TileTensor[
        mut=False, .float8_e8m0fnu, address_space=.generic, ...
    ],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """Runs the grouped MXFP8 weight matmul with one launch over all experts.

    Args:
        c: Output tensor, `(total_tokens, n)`.
        a: Activation tensor, `(total_tokens, k)`, unpacked.
        b: Expert weights, `(num_experts, n, k)`.
        b_scales: Weight block scales, `(num_experts, n, k / 32)`.
        a_offsets: Per-group row offsets into `a`, one more than the groups.
        expert_ids: Expert id per group.
        num_active_experts: Number of groups the grid covers.
        ctx: Device context.

    Raises:
        Error: If K is not a whole number of 32-element load steps.
    """
    comptime num_threads = MXFP8_NUM_THREADS
    comptime k_step = MXFP8_K_PER_LOAD
    var k = Int(b.dim[2]())
    var n = Int(c.dim[1]())
    if k % k_step != 0:
        raise Error(
            t"grouped MXFP8 matmul needs K a multiple of {k_step}, got {k}"
        )

    comptime kernel = mxfp8_grouped_prefill_kernel[
        c.dtype,
        a.dtype,
        type_of(c).LayoutType,
        type_of(a).LayoutType,
        type_of(b).LayoutType,
        type_of(b_scales).LayoutType,
        type_of(a_offsets).LayoutType,
        type_of(expert_ids).LayoutType,
    ]
    ctx.enqueue_function[kernel](
        c,
        a.as_imm(),
        b.as_imm(),
        b_scales.as_imm(),
        a_offsets.as_imm(),
        expert_ids.as_imm(),
        execution_config=GridBlockLaunchConfig(
            grid_dim=(ceildiv(n, MXFP8_TILE_N), 1, num_active_experts),
            block_dim=(num_threads, 1, 1),
        ),
    )
