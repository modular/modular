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
"""Grouped decode GEMV for mixture-of-experts on parts without a grouped kernel.

A device with no grouped matmul issues one dense matmul, or one GEMV, per
active expert. A decode step then pays a launch and a teardown for every
expert of every projection, and each launch reads a single expert's weight
panel while the rest of the device idles.

This kernel puts the expert on the grid instead: one launch covers every
active expert, and one CTA covers `GROUPED_GEMV_TILE_N` weight rows of one
expert. Within a CTA a thread owns a strided slice of K for all of its rows
and columns, so each warp reads 16-byte vectors of one weight row. The CTAs
that share an expert read its activation rows from cache.

The grid is `(ceildiv(n, tile_n), 1, num_active_experts)`, so the CTA count is
the active experts times the weight-row tiles, which is what keeps a decode
step busy on a small device.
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
from std.sys import size_of
from std.utils.numerics import get_accum_type

comptime GROUPED_GEMV_TILE_N = 32
comptime GROUPED_GEMV_NUM_THREADS = 128
# Rows per group at or below which a decode step runs this kernel: past this a
# group fills a dense matmul tile. Also the row count the shared reduction
# buffer is sized for.
comptime GROUPED_GEMV_MAX_ROWS = 8


@always_inline
def _dot[
    a_type: DType,
    b_type: DType,
    accum_type: DType,
    width: Int,
](x: SIMD[a_type, width], y: SIMD[b_type, width]) -> Scalar[accum_type]:
    """Adds `width` products in `accum_type`.

    A sequential FMA chain rather than a horizontal reduce, which builds wider
    intermediates on NVIDIA.
    """
    var total = Scalar[accum_type](0)
    var xc = x.cast[accum_type]()
    var yc = y.cast[accum_type]()
    comptime for i in range(width):
        total += xc[i] * yc[i]
    return total


@__name(
    t"grouped_gemv_decode_{c_type}_{a_type}_{b_type}_{GROUPED_GEMV_TILE_N}"
    t"_{GROUPED_GEMV_NUM_THREADS}"
)
def grouped_gemv_decode_kernel[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    CLayout: TensorLayout,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    AOffsetsLayout: TensorLayout,
    ExpertIdsLayout: TensorLayout,
](
    c: TileTensor[mut=True, c_type, CLayout, MutUnsafeUntrackedOrigin],
    a: TileTensor[mut=False, a_type, ALayout, ImmUnsafeUntrackedOrigin],
    b: TileTensor[mut=False, b_type, BLayout, ImmUnsafeUntrackedOrigin],
    a_offsets: TileTensor[
        mut=False, .uint32, AOffsetsLayout, ImmUnsafeUntrackedOrigin
    ],
    expert_ids: TileTensor[
        mut=False, .int32, ExpertIdsLayout, ImmUnsafeUntrackedOrigin
    ],
):
    """Computes one `tile_n`-wide block of one expert's output rows.

    Grid `(ceildiv(n, tile_n), 1, num_active_experts)`: block `z` is the expert
    slot, block `x` the weight-row tile. A slot whose id is negative was routed
    to another device, and its rows are zeroed so the combining sum sees
    nothing from it.

    Parameters:
        c_type: Output element type.
        a_type: Activation element type.
        b_type: Weight element type.
        CLayout: Output layout.
        ALayout: Activation layout.
        BLayout: Weight layout.
        AOffsetsLayout: Group offset layout.
        ExpertIdsLayout: Expert id layout.
    """
    comptime tile_n = GROUPED_GEMV_TILE_N
    comptime num_threads = GROUPED_GEMV_NUM_THREADS
    comptime max_rows = GROUPED_GEMV_MAX_ROWS
    comptime VEC = 16 // size_of[a_type]()
    comptime accum_type = get_accum_type[a_type]()
    comptime num_warps = num_threads // WARP_SIZE
    comptime assert (
        num_threads % WARP_SIZE == 0
    ), "threads per CTA must be whole warps"

    var N = Int(c.dim[1]())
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
        row_major[1, num_warps * max_rows * tile_n]()
    )
    var lane = tid % WARP_SIZE
    var warp_slot = tid // WARP_SIZE
    # The column loop is comptime so the sums stay in registers rather than an
    # array a runtime index would spill.
    var acc = SIMD[accum_type, tile_n](0)

    var k_vec = K - (K % VEC)
    for r in range(rows):
        comptime for j in range(tile_n):
            acc[j] = 0
        var a_row = start + r
        for k0 in range(tid * VEC, k_vec, num_threads * VEC):
            var av = a.load[width=VEC, alignment=VEC](Coord(a_row, k0))
            comptime for j in range(tile_n):
                var bv = b.load[width=VEC, alignment=VEC](
                    Coord(expert, min(n0 + j, N - 1), k0)
                )
                acc[j] += _dot[a_type, b_type, accum_type, VEC](av, bv)
        # K tail shorter than one vector, spread over the threads.
        for k0 in range(k_vec, K):
            if (k0 - k_vec) % num_threads == tid:
                var av = rebind[Scalar[a_type]](a.load(Coord(a_row, k0))).cast[
                    accum_type
                ]()
                comptime for j in range(tile_n):
                    var bv = rebind[Scalar[b_type]](
                        b.load(Coord(expert, min(n0 + j, N - 1), k0))
                    ).cast[accum_type]()
                    acc[j] += av * bv
        comptime for j in range(tile_n):
            var partial = warp.sum(acc[j])
            if lane == 0:
                shmem[0, (warp_slot * max_rows + r) * tile_n + j] = partial
    barrier()

    if tid < cols:
        for r in range(rows):
            var total = Scalar[accum_type](0)
            for w in range(num_warps):
                total += shmem[0, (w * max_rows + r) * tile_n + tid]
            c.store(Coord(start + r, n0 + tid), total.cast[c_type]())


def grouped_gemv_decode(
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[mut=False, address_space=.generic, ...],
    b: TileTensor[mut=False, address_space=.generic, ...],
    a_offsets: TileTensor[mut=False, .uint32, address_space=.generic, ...],
    expert_ids: TileTensor[mut=False, .int32, address_space=.generic, ...],
    max_rows_per_group: Int,
    num_active_experts: Int,
    ctx: DeviceContext,
) raises:
    """Launches one grouped GEMV covering every active expert's rows.

    Args:
        c: Output tensor, `(total_tokens, n)`.
        a: Activation tensor, `(total_tokens, k)`.
        b: Expert weights, `(num_experts, n, k)`, K-major rows.
        a_offsets: Per-group row offsets into `a`, one more than the groups.
        expert_ids: Expert id per group.
        max_rows_per_group: The largest group's row count. The kernel stages
            one row set per warp in a fixed `GROUPED_GEMV_MAX_ROWS` slab, so a
            larger group would index past it.
        num_active_experts: Number of groups the grid covers.
        ctx: Device context.

    Raises:
        Error: If a group holds more rows than the kernel stages.
    """
    if max_rows_per_group > GROUPED_GEMV_MAX_ROWS:
        raise Error(
            t"grouped GEMV stages at most {GROUPED_GEMV_MAX_ROWS} rows per"
            t" group, got {max_rows_per_group}"
        )
    comptime kernel = grouped_gemv_decode_kernel[
        c.dtype,
        a.dtype,
        b.dtype,
        type_of(c).LayoutType,
        type_of(a).LayoutType,
        type_of(b).LayoutType,
        type_of(a_offsets).LayoutType,
        type_of(expert_ids).LayoutType,
    ]
    ctx.enqueue_function[kernel](
        c,
        a.as_imm(),
        b.as_imm(),
        a_offsets.as_imm(),
        expert_ids.as_imm(),
        execution_config=GridBlockLaunchConfig(
            grid_dim=(
                ceildiv(Int(c.dim[1]()), GROUPED_GEMV_TILE_N),
                1,
                num_active_experts,
            ),
            block_dim=(GROUPED_GEMV_NUM_THREADS, 1, 1),
        ),
    )
