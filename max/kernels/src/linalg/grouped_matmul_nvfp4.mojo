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
"""Grouped NVFP4 weight matmul for mixture-of-experts without tensor cores.

The block-scaled grouped matmul in `matmul.grouped.block_scaled` feeds its
scales to the tensor-core scale-factor path, which only SM100 has. A device
without it can still read the checkpoint's packed weights directly: unpack the
E2M1 nibbles in registers and apply the `float8_e4m3fn` block scale and the
per-expert outer scale by hand. That halves the weight bytes of a bfloat16
copy and drops the dequantized stack a bring-up would otherwise keep resident.

Two kernels share the unpack and dot helpers. The decode kernel puts the
expert on the grid, gives one CTA `NVFP4_GEMV_TILE_N` weight rows of that
expert, and splits K across the CTA's warps, so a decode step's group of a few
rows streams each weight row once. The prefill kernel trades weight-row width
for row height: one CTA takes `NVFP4_PREFILL_TILE_N` weight rows, holds them in
registers, and applies them to a block of `NVFP4_PREFILL_ROW_BLOCK` activation
rows before reloading. That reuse is what a prefill group needs, since a group
of a few hundred rows would otherwise re-read every expert weight once per row.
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

from .fp4_utils import decode_e2m1_to_f16

# Weight rows one decode CTA owns. Narrow wins: the kernel is
# parallelism-starved rather than bandwidth-starved, and 8 rows was the fastest
# of 32, 16, 8 and 4 when swept at concurrency eight.
comptime NVFP4_GEMV_TILE_N = 8
# Four warps split K per CTA. Eight measured slower at both concurrencies: the
# wider split costs more in the cross-warp reduction and in resident CTAs than
# it saves in chain length.
comptime NVFP4_GEMV_NUM_THREADS = 128
# Rows per group at or below which the decode kernel applies, and the row count
# its shared reduction buffer is sized for.
comptime NVFP4_GEMV_MAX_ROWS = 8
# Prefill geometry: one CTA holds this many weight rows in registers, reusing
# them across this many activation rows. A row block of 16 halves the passes
# that re-read an expert's weights and still loses: 23.93 and 73.02 output
# tokens per second against 24.46 and 74.18, so occupancy binds before reuse.
comptime NVFP4_PREFILL_TILE_N = 4
comptime NVFP4_PREFILL_ROW_BLOCK = 8
# Elements each block scale covers, matching the checkpoint's NVFP4 group.
comptime NVFP4_SF_BLOCK = 16
# K elements one weight load covers: 16 packed bytes hold 32 E2M1 values.
comptime NVFP4_K_PER_LOAD = 32


@always_inline
def _unpack16(packed: SIMD[.uint8, 8]) -> SIMD[.float16, 16]:
    """Unpacks 8 bytes of E2M1 pairs into 16 float16 values, low nibble first.
    """
    var wide = packed.cast[.uint16]()
    var nibbles = SIMD[.uint16, 16]()
    comptime for i in range(8):
        nibbles[2 * i] = wide[i] & 0xF
        nibbles[2 * i + 1] = (wide[i] >> 4) & 0xF
    return decode_e2m1_to_f16(nibbles)


@always_inline
def _block_dot16[
    a_type: DType,
](a: SIMD[a_type, 16], b: SIMD[.float16, 16]) -> Scalar[.float32]:
    """Dots one 16-element scale block, the width of one block scale.

    The products go through a vector multiply and a horizontal reduce, which
    is fewer instructions than a scalar FMA chain at this width and does not
    need a register per element.
    """
    return (a.cast[.float32]() * b.cast[.float32]()).reduce_add()


@__name(
    t"nvfp4_grouped_prefill_{c_type}_{a_type}_{NVFP4_PREFILL_TILE_N}"
    t"_{NVFP4_PREFILL_ROW_BLOCK}"
)
def nvfp4_grouped_prefill_kernel[
    c_type: DType,
    a_type: DType,
    CLayout: TensorLayout,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    BScalesLayout: TensorLayout,
    AOffsetsLayout: TensorLayout,
    ExpertIdsLayout: TensorLayout,
    ExpertScalesLayout: TensorLayout,
](
    c: TileTensor[mut=True, c_type, CLayout, MutUnsafeUntrackedOrigin],
    a: TileTensor[mut=False, a_type, ALayout, ImmUnsafeUntrackedOrigin],
    b: TileTensor[mut=False, .uint8, BLayout, ImmUnsafeUntrackedOrigin],
    b_scales: TileTensor[
        mut=False, .float8_e4m3fn, BScalesLayout, ImmUnsafeUntrackedOrigin
    ],
    a_offsets: TileTensor[
        mut=False, .uint32, AOffsetsLayout, ImmUnsafeUntrackedOrigin
    ],
    expert_ids: TileTensor[
        mut=False, .int32, ExpertIdsLayout, ImmUnsafeUntrackedOrigin
    ],
    expert_scales: TileTensor[
        mut=False, .float32, ExpertScalesLayout, ImmUnsafeUntrackedOrigin
    ],
):
    """Computes one `tile_n`-wide block of one active expert's rows in row blocks.

    Grid `(ceildiv(n, tile_n), 1, num_active_experts)`. Each pass decodes the
    tile's weight rows once and dots them against `row_block` activation rows,
    which is the reuse a prefill group needs: the decode kernel's row passes
    reload the whole tile per row, so a group of a few hundred rows would read
    every expert weight a few hundred times.

    Parameters:
        c_type: Output element type.
        a_type: Activation element type.
        CLayout: Output layout.
        ALayout: Activation layout.
        BLayout: Packed weight layout, `(experts, n, k / 2)`.
        BScalesLayout: Weight block-scale layout, `(experts, n, k / 16)`.
        AOffsetsLayout: Group offset layout.
        ExpertIdsLayout: Expert id layout.
        ExpertScalesLayout: Per-expert outer scale layout.

    Args:
        c: Output tensor, `(total_tokens, n)`.
        a: Activation tensor, `(total_tokens, k)`, unpacked.
        b: Packed expert weights, `(num_experts, n, k / 2)`.
        b_scales: Weight block scales, `(num_experts, n, k / 16)`.
        a_offsets: Per-group row offsets into `a`, one more than the groups.
        expert_ids: Expert id per group.
        expert_scales: Per-expert outer scale, `(num_experts,)`.
    """
    comptime tile_n = NVFP4_PREFILL_TILE_N
    comptime row_block = NVFP4_PREFILL_ROW_BLOCK
    comptime num_threads = NVFP4_GEMV_NUM_THREADS
    comptime num_warps = num_threads // WARP_SIZE
    comptime k_step = NVFP4_K_PER_LOAD
    comptime accum_type = get_accum_type[a_type]()
    comptime assert (
        num_threads % WARP_SIZE == 0
    ), "threads per CTA must be whole warps"

    var N = Int(b.dim[1]())
    var K = Int(b.dim[2]()) * 2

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

    var outer = expert_scales.load((expert,))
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
            var w_lo = StaticTuple[SIMD[.float16, 16], tile_n]()
            var w_hi = StaticTuple[SIMD[.float16, 16], tile_n]()
            var s_lo = StaticTuple[Scalar[.float32], tile_n]()
            var s_hi = StaticTuple[Scalar[.float32], tile_n]()
            comptime for j in range(tile_n):
                var n = min(n0 + j, N - 1)
                w_lo[j] = _unpack16(b.load[width=8](Coord(expert, n, k0 // 2)))
                w_hi[j] = _unpack16(
                    b.load[width=8](Coord(expert, n, (k0 + 16) // 2))
                )
                var pair = b_scales.load[width=2](
                    Coord(expert, n, k0 // NVFP4_SF_BLOCK)
                ).cast[.float32]()
                s_lo[j] = pair[0]
                s_hi[j] = pair[1]
            comptime for r in range(row_block):
                if r0 + r < rows:
                    var a_row = start + r0 + r
                    var av0 = a.load[width=16](Coord(a_row, k0))
                    var av1 = a.load[width=16](Coord(a_row, k0 + 16))
                    comptime for j in range(tile_n):
                        acc[r * tile_n + j] += Scalar[accum_type](
                            _block_dot16(av0, w_lo[j]) * s_lo[j]
                            + _block_dot16(av1, w_hi[j]) * s_hi[j]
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
                    Scalar[c_type](Float32(total) * outer),
                )
        barrier()


@__name(
    t"nvfp4_grouped_gemv_decode_{c_type}_{a_type}_{NVFP4_GEMV_TILE_N}"
    t"_{NVFP4_GEMV_NUM_THREADS}"
)
def nvfp4_gemv_decode_kernel[
    c_type: DType,
    a_type: DType,
    CLayout: TensorLayout,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    BScalesLayout: TensorLayout,
    AOffsetsLayout: TensorLayout,
    ExpertIdsLayout: TensorLayout,
    ExpertScalesLayout: TensorLayout,
](
    c: TileTensor[mut=True, c_type, CLayout, MutUnsafeUntrackedOrigin],
    a: TileTensor[mut=False, a_type, ALayout, ImmUnsafeUntrackedOrigin],
    b: TileTensor[mut=False, .uint8, BLayout, ImmUnsafeUntrackedOrigin],
    b_scales: TileTensor[
        mut=False, .float8_e4m3fn, BScalesLayout, ImmUnsafeUntrackedOrigin
    ],
    a_offsets: TileTensor[
        mut=False, .uint32, AOffsetsLayout, ImmUnsafeUntrackedOrigin
    ],
    expert_ids: TileTensor[
        mut=False, .int32, ExpertIdsLayout, ImmUnsafeUntrackedOrigin
    ],
    expert_scales: TileTensor[
        mut=False, .float32, ExpertScalesLayout, ImmUnsafeUntrackedOrigin
    ],
):
    """Computes one `tile_n`-wide block of one active expert's output rows.

    Grid `(ceildiv(n, tile_n), 1, num_active_experts)`: block `x` is the
    weight-row tile, block `z` the expert slot. A slot whose id is negative
    was routed to another device, and its rows are zeroed so the combining sum
    sees nothing from it.

    Parameters:
        c_type: Output element type.
        a_type: Activation element type.
        CLayout: Output layout.
        ALayout: Activation layout.
        BLayout: Packed weight layout, `(experts, n, k / 2)`.
        BScalesLayout: Weight block-scale layout, `(experts, n, k / 16)`.
        AOffsetsLayout: Group offset layout.
        ExpertIdsLayout: Expert id layout.
        ExpertScalesLayout: Per-expert outer scale layout.

    Args:
        c: Output tensor, `(total_tokens, n)`.
        a: Activation tensor, `(total_tokens, k)`, unpacked.
        b: Packed expert weights, `(num_experts, n, k / 2)`.
        b_scales: Weight block scales, `(num_experts, n, k / 16)`.
        a_offsets: Per-group row offsets into `a`, one more than the groups.
        expert_ids: Expert id per group.
        expert_scales: Per-expert outer scale, `(num_experts,)`.
    """
    comptime tile_n = NVFP4_GEMV_TILE_N
    comptime num_threads = NVFP4_GEMV_NUM_THREADS
    comptime max_rows = NVFP4_GEMV_MAX_ROWS
    comptime k_step = NVFP4_K_PER_LOAD
    comptime accum_type = get_accum_type[a_type]()
    comptime num_warps = num_threads // WARP_SIZE
    comptime assert (
        num_threads % WARP_SIZE == 0
    ), "threads per CTA must be whole warps"

    var N = Int(c.dim[1]())
    # A weight row packs two values per byte, so the walked K is twice the
    # stored row width.
    var K = Int(b.dim[2]()) * 2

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

    var outer = expert_scales.load((expert,))
    var shmem = stack_allocation[accum_type, address_space=.shared](
        row_major[1, num_warps * max_rows * tile_n]()
    )
    var lane = tid % WARP_SIZE
    var warp_slot = tid // WARP_SIZE
    var acc = SIMD[accum_type, tile_n](0)

    # A group taller than the buffer runs in row passes; each pass reduces and
    # stores before the next one reuses the shared buffer.
    for pass_start in range(0, rows, max_rows):
        var pass_rows = min(max_rows, rows - pass_start)
        for r_local in range(pass_rows):
            comptime for j in range(tile_n):
                acc[j] = 0
            var a_row = start + pass_start + r_local
            for k0 in range(tid * k_step, K, num_threads * k_step):
                var av0 = a.load[width=16](Coord(a_row, k0))
                var av1 = a.load[width=16](Coord(a_row, k0 + 16))
                comptime for j in range(tile_n):
                    var n = min(n0 + j, N - 1)
                    var p0 = b.load[width=8](Coord(expert, n, k0 // 2))
                    var p1 = b.load[width=8](Coord(expert, n, (k0 + 16) // 2))
                    var pair = b_scales.load[width=2](
                        Coord(expert, n, k0 // NVFP4_SF_BLOCK)
                    ).cast[.float32]()
                    acc[j] += Scalar[accum_type](
                        _block_dot16(av0, _unpack16(p0)) * pair[0]
                        + _block_dot16(av1, _unpack16(p1)) * pair[1]
                    )
            comptime for j in range(tile_n):
                var partial = warp.sum(acc[j])
                if lane == 0:
                    shmem[
                        0, (warp_slot * max_rows + r_local) * tile_n + j
                    ] = partial
        barrier()

        if tid < cols:
            for r_local in range(pass_rows):
                var total = Scalar[accum_type](0)
                for w in range(num_warps):
                    total += shmem[0, (w * max_rows + r_local) * tile_n + tid]
                c.store(
                    Coord(start + pass_start + r_local, n0 + tid),
                    Scalar[c_type](Float32(total) * outer),
                )
        barrier()


def grouped_matmul_nvfp4(
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[mut=False, address_space=.generic, ...],
    b: TileTensor[mut=False, .uint8, address_space=.generic, ...],
    b_scales: TileTensor[
        mut=False, .float8_e4m3fn, address_space=.generic, ...
    ],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    expert_scales: TileTensor[mut=False, .float32, address_space=.generic, ...],
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """Runs the grouped NVFP4 weight matmul with one launch over all experts.

    Args:
        c: Output tensor, `(total_tokens, n)`.
        a: Activation tensor, `(total_tokens, k)`, unpacked.
        b: Packed expert weights, `(num_experts, n, k / 2)`.
        b_scales: Weight block scales, `(num_experts, n, k / 16)`.
        a_offsets: Per-group row offsets into `a`, one more than the groups.
        expert_ids: Expert id per group.
        expert_scales: Per-expert outer scale, `(num_experts,)`.
        num_active_experts: Number of groups the grid covers.
        ctx: Device context.

    Raises:
        Error: If K is not a whole number of 32-element load steps.
    """
    comptime num_threads = NVFP4_GEMV_NUM_THREADS
    comptime k_step = NVFP4_K_PER_LOAD
    var k = Int(b.dim[2]()) * 2
    var n = Int(c.dim[1]())
    if k % k_step != 0:
        raise Error(
            t"grouped NVFP4 matmul needs K a multiple of {k_step}, got {k}"
        )

    var rows_per_group = ceildiv(Int(a.dim[0]()), num_active_experts)
    if rows_per_group > NVFP4_GEMV_MAX_ROWS:
        comptime prefill = nvfp4_grouped_prefill_kernel[
            c.dtype,
            a.dtype,
            type_of(c).LayoutType,
            type_of(a).LayoutType,
            type_of(b).LayoutType,
            type_of(b_scales).LayoutType,
            type_of(a_offsets).LayoutType,
            type_of(expert_ids).LayoutType,
            type_of(expert_scales).LayoutType,
        ]
        ctx.enqueue_function[prefill](
            c,
            a.as_imm(),
            b.as_imm(),
            b_scales.as_imm(),
            a_offsets.as_imm(),
            expert_ids.as_imm(),
            expert_scales.as_imm(),
            execution_config=GridBlockLaunchConfig(
                grid_dim=(
                    ceildiv(n, NVFP4_PREFILL_TILE_N),
                    1,
                    num_active_experts,
                ),
                block_dim=(num_threads, 1, 1),
            ),
        )
        return

    comptime kernel = nvfp4_gemv_decode_kernel[
        c.dtype,
        a.dtype,
        type_of(c).LayoutType,
        type_of(a).LayoutType,
        type_of(b).LayoutType,
        type_of(b_scales).LayoutType,
        type_of(a_offsets).LayoutType,
        type_of(expert_ids).LayoutType,
        type_of(expert_scales).LayoutType,
    ]
    ctx.enqueue_function[kernel](
        c,
        a.as_imm(),
        b.as_imm(),
        b_scales.as_imm(),
        a_offsets.as_imm(),
        expert_ids.as_imm(),
        expert_scales.as_imm(),
        execution_config=GridBlockLaunchConfig(
            grid_dim=(ceildiv(n, NVFP4_GEMV_TILE_N), 1, num_active_experts),
            block_dim=(num_threads, 1, 1),
        ),
    )
