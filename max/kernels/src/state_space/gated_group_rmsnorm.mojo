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
"""Fused gated group-RMSNorm for the Mamba-2 mixer (`norm_before_gate=False`).

Portable GPU/CPU kernel; the immediate target is Apple M5 Metal
(`compute_capability >= 5`) batch-1 decode. Collapses the four-op decode-graph
chain that HF `Zamba2RMSNormGated` lowers to -- `cast(y -> f32)`,
`silu(gate) * y`, group `rms_norm` (a reduction, a hard dispatch boundary), and
`* norm_weight` + cast -- into ONE kernel dispatch per Mamba layer. On the
Nemotron-H decode graph that reduction cannot fold into the surrounding
elementwise ops, so the chain is ~3-4 serial dispatches x 21 layers; the win is
removing those launches, not FLOPs (decode processes 1 x 7680 elements).

Math is the `norm_before_gate=False` branch of the dense combined scan
(`selective_scan.mojo:2643-2648`), ported to a standalone varlen op. For a row
`n` and group `g` over `group_size`-wide contiguous groups of the intermediate
axis, with `col = g * group_size + j`:

    gated = f32(y[n, col]) * silu(f32(gate[n, col]))          # f32
    m2    = sum_j gated^2                                     # f32, over group
    nf    = rsqrt(m2 / group_size + eps)                      # matches ops.rms_norm
    out[n, col] = cast(f32(norm_weight[col]) * f32(cast(gated * nf, y.dtype)),
                       out.dtype)

The intermediate `cast(gated * nf, y.dtype)` before the fp32 `norm_weight`
multiply reproduces the reference exactly: `w * ops.cast(yf, input_dtype)` then a
final cast to the model dtype (`nemotron_h.py::_gated_group_rmsnorm` + the
`out_proj` cast). `norm_weight` is fp32; the product is fp32; this op returns the
model dtype so the downstream `out_proj` cast is a no-op.

Parallelization (Apple-M5 idiom -- mirrors `apple/fa_prefill`, `apple/fp4_gemv`):
one warp (simdgroup) owns one `(row, group)` reduction; its lanes stride the
group by `WARP_SIZE`, accumulate a partial sum-of-squares in fp32, and one
`warp.sum` reduces to the group `m2`. No shared memory, no `barrier()` -- the two
levers Apple silicon is most sensitive to (KB `kernels/apple-m5-fa-prefill`,
`patterns/apple-m5-gpu-performance-considerations`). A `group_size` that is not a
multiple of `WARP_SIZE` is handled by the strided while-loop (idle lanes add 0),
so no divisibility constraint is needed. All memory access is through TileTensor
indexing (`.load`/`.store` with `Coord`) -- no raw pointer arithmetic -- so a
strided `y`/`gate`/`output` view (a split of the fused in-proj) is read correctly
with no host-side stride plumbing.

On NVIDIA and AMD the launcher takes a vectorized single-pass path when `y`,
`weight` and `output` are 16-byte aligned and `group_size` is a multiple of the
vector width (the gate's loads claim only the alignment its input fusion
proves):
each lane loads `y`, `gate` and `weight` vectors once, keeps the gated values in
registers, and reuses them after the group reduction. The vector width is chosen
so the wider of `y` and `gate` is 16 bytes. The fp32 sum of squares is
accumulated per lane in a different order than the scalar path, so `nf` can
differ in the last ulp; the formulas are otherwise identical.
"""

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    WARP_SIZE,
    global_idx,
    lane_id,
)
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
)
from std.algorithm import vectorize
from std.math import ceildiv, rsqrt
from std.collections import Array
from std.sys import simd_width_of, size_of
from std.utils.index import StaticTuple
from std.utils.numerics import get_accum_type
import max.gpu.primitives.warp as warp

from layout import Coord, TensorLayout, TensorEngine, TileTensor

from nn.activations import silu
from state_space.pdl_wait import wait_on_producers


# ===----------------------------------------------------------------------=== #
# GPU kernel: one warp per (row, group)
# ===----------------------------------------------------------------------=== #


@__name(t"gated_group_rmsnorm_{dtype}_{gate_dtype}")
def gated_group_rmsnorm_kernel[
    dtype: DType,
    gate_dtype: DType,
    OutLayout: TensorLayout,
    YLayout: TensorLayout,
    WeightLayout: TensorLayout,
    OutEngine: TensorEngine,
    YEngine: TensorEngine,
    WeightEngine: TensorEngine,
    GateFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int) -> SIMD[gate_dtype, width],
    pdl_level: PDLLevel = PDLLevel(),
](
    output: TileTensor[dtype, OutLayout, MutAnyOrigin, Engine=OutEngine],
    y: TileTensor[dtype, YLayout, ImmAnyOrigin, Engine=YEngine],
    weight: TileTensor[
        .float32, WeightLayout, ImmAnyOrigin, Engine=WeightEngine
    ],
    n_rows_dev: Int32,
    num_groups_dev: Int32,
    group_size_dev: Int32,
    eps: Float32,
    gate_fn: GateFn,
):
    var n_rows = Int(n_rows_dev)
    var num_groups = Int(num_groups_dev)
    var group_size = Int(group_size_dev)
    comptime assert output.flat_rank == 2 and y.flat_rank == 2
    comptime assert weight.flat_rank == 1

    # Every CTA waits before any early exit so this grid cannot finish ahead
    # of its predecessor. Releasing the dependents here is safe: their own wait
    # still blocks until this grid completes.
    # One warp owns one (row, group). All 32 lanes share `group_flat` (it is
    # `global_idx.x // WARP_SIZE`, constant within a simdgroup), so the early
    # return is warp-uniform -- safe before the `warp.sum` collective below.
    var group_flat = global_idx.x // WARP_SIZE
    comptime if pdl_level != PDLLevel.OFF:
        wait_on_producers()
        comptime if pdl_level == PDLLevel.OVERLAP_AT_BEGINNING:
            launch_dependent_grids()

    if group_flat >= n_rows * num_groups:
        return
    var n = group_flat // num_groups
    var base = (group_flat % num_groups) * group_size
    var lane = Int(lane_id())

    # Pass 1: group sum-of-squares of the silu-gated value (fp32 accumulate).
    var acc = Float32(0)
    var j = lane
    while j < group_size:
        var col = base + j
        var yv = y.load[width=1]((n, col)).cast[.float32]()
        var gv = gate_fn[1, 1](n, col).cast[.float32]()
        var gated = yv * silu(gv)
        acc += gated * gated
        j += WARP_SIZE
    var m2 = warp.sum(acc)
    var nf = rsqrt(m2 / Float32(group_size) + eps)

    # Pass 2: normalize, cast to input dtype, scale by fp32 weight, cast out.
    # Re-loading y/gate (instead of caching pass-1 `gated` in registers) is
    # acceptable: at decode this op is launch-bound (a single 1 x 7680 row),
    # so the extra loads are free. A prefill-scale reuse would want to cache
    # pass-1 `gated` in registers, but a static register array is blocked today
    # by the runtime `group_size` (not a comptime bound).
    var jj = lane
    while jj < group_size:
        var col = base + jj
        var yv = y.load[width=1]((n, col)).cast[.float32]()
        var gv = gate_fn[1, 1](n, col).cast[.float32]()
        var gated = yv * silu(gv)
        var t_in = (gated * nf).cast[dtype]()
        var w = weight.load[width=1]((col,)).cast[.float32]()
        var prod = w * t_in.cast[.float32]()
        output.store((n, col), prod.cast[dtype]())
        jj += WARP_SIZE

    comptime if (
        pdl_level != PDLLevel.OFF and pdl_level != PDLLevel.OVERLAP_AT_BEGINNING
    ):
        launch_dependent_grids()


# ===----------------------------------------------------------------------=== #
# NVIDIA/AMD GPU kernel: one warp per (row, group), vectorized, single pass
# ===----------------------------------------------------------------------=== #


comptime VEC_BLK = 128


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(VEC_BLK))
)
@__name(t"gated_group_rmsnorm_vec_{dtype}_{gate_dtype}")
def gated_group_rmsnorm_vec_kernel[
    dtype: DType,
    gate_dtype: DType,
    group_size: Int,
    width: Int,
    OutLayout: TensorLayout,
    YLayout: TensorLayout,
    WeightLayout: TensorLayout,
    OutEngine: TensorEngine,
    YEngine: TensorEngine,
    WeightEngine: TensorEngine,
    GateFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int) -> SIMD[gate_dtype, width],
    pdl_level: PDLLevel = PDLLevel(),
](
    output: TileTensor[dtype, OutLayout, MutAnyOrigin, Engine=OutEngine],
    y: TileTensor[dtype, YLayout, ImmAnyOrigin, Engine=YEngine],
    weight: TileTensor[
        .float32, WeightLayout, ImmAnyOrigin, Engine=WeightEngine
    ],
    n_rows_dev: Int32,
    num_groups_dev: Int32,
    eps: Float32,
    gate_fn: GateFn,
):
    comptime assert output.flat_rank == 2 and y.flat_rank == 2
    comptime assert weight.flat_rank == 1
    comptime num_vecs = group_size // width
    comptime iters = ceildiv(num_vecs, WARP_SIZE)
    comptime has_tail = num_vecs % WARP_SIZE != 0
    comptime accum_type = get_accum_type[dtype]()
    comptime Vec = SIMD[accum_type, width]
    comptime y_align = min(16, width * size_of[dtype]())
    comptime gate_align = min(16, width * size_of[gate_dtype]())
    comptime w_align = min(16, width * size_of[DType.float32]())

    var num_groups = Int(num_groups_dev)
    var group_flat = global_idx.x // WARP_SIZE
    var lane = lane_id()
    var base = (group_flat % num_groups) * group_size

    # `y`, the gate and the weight (the graph casts it per call) are produced
    # by earlier grids. Every CTA waits before any early exit so this grid
    # cannot finish ahead of its predecessor. Releasing the dependents here is
    # safe: their own wait still blocks until this grid completes.
    comptime if pdl_level != PDLLevel.OFF:
        wait_on_producers()
        comptime if pdl_level == PDLLevel.OVERLAP_AT_BEGINNING:
            launch_dependent_grids()

    if group_flat >= Int(n_rows_dev) * num_groups:
        return
    var n = group_flat // num_groups

    var gated = Array[Vec, iters](uninitialized=True)
    var w = Array[Vec, iters](uninitialized=True)
    var acc = Scalar[accum_type](0)
    comptime for k in range(iters):
        var col = base + (lane + k * WARP_SIZE) * width
        comptime if has_tail:
            if lane + k * WARP_SIZE >= num_vecs:
                gated[k] = Vec(0)
                w[k] = Vec(0)
                continue
        var yv = y.load[width=width, alignment=y_align]((n, col))
        var gv = gate_fn[width, gate_align // size_of[gate_dtype]()](n, col)
        w[k] = weight.load[width=width, alignment=w_align]((col,)).cast[
            accum_type
        ]()
        gated[k] = yv.cast[accum_type]() * silu(gv.cast[accum_type]())

    comptime for k in range(iters):
        acc += (gated[k] * gated[k]).reduce_add()
    var m2 = warp.sum(acc)
    var nf = rsqrt(m2 / Scalar[accum_type](group_size) + eps.cast[accum_type]())

    comptime for k in range(iters):
        comptime if has_tail:
            if lane + k * WARP_SIZE >= num_vecs:
                continue
        var col = base + (lane + k * WARP_SIZE) * width
        var t_in = (gated[k] * nf).cast[dtype]()
        var prod = w[k] * t_in.cast[accum_type]()
        output.store[alignment=y_align]((n, col), prod.cast[dtype]())

    comptime if (
        pdl_level != PDLLevel.OFF and pdl_level != PDLLevel.OVERLAP_AT_BEGINNING
    ):
        launch_dependent_grids()


@inline(.always)
def _is_vec_ok(t: TileTensor) -> Bool:
    """Returns whether `t` can be read as aligned 16-byte vectors along rows."""
    comptime rank = t.flat_rank
    var row_ok = True
    comptime if rank > 1:
        row_ok = Int(t.dynamic_stride(0)) * size_of[t.dtype]() % 16 == 0
    return (
        t.unsafe_ptr().is_aligned_to[.of_bytes[16]()]()
        and Int(t.dynamic_stride(rank - 1)) == 1
        and row_ok
    )


@inline(.always)
def gated_group_rmsnorm_gpu[
    dtype: DType,
    gate_dtype: DType,
    group_size: Int,
    GateFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int) -> SIMD[gate_dtype, width],
](
    output: TileTensor[mut=True, dtype, ...],
    y: TileTensor[dtype, ...],
    gate_fn: GateFn,
    weight: TileTensor[.float32, ...],
    n_rows: Int,
    num_groups: Int,
    eps: Float32,
    ctx: DeviceContext,
) raises:
    """Enqueues the fused gated group-RMSNorm; one warp per `(row, group)`.

    Parameters:
        dtype: Element type of `y` and `output`.
        gate_dtype: Element type of `gate`.
        group_size: Width of each independently normalized group.
        GateFn: Reads the gate projection `[n_rows, num_groups * group_size]`,
            claiming `alignment` elements of alignment.

    Args:
        output: The `[n_rows, num_groups * group_size]` result.
        y: The `[n_rows, num_groups * group_size]` SSD scan output.
        gate_fn: Reads the gate projection.
        weight: The fp32 RMSNorm weight.
        n_rows: Number of rows.
        num_groups: Number of groups per row.
        eps: Epsilon inside `rsqrt(mean_sq + eps)`.
        ctx: Device context to enqueue on.
    """

    var total_warps = n_rows * num_groups
    comptime warp_size = ctx.default_device_info.warp_size

    comptime vec_width = 16 // max(size_of[dtype](), size_of[gate_dtype]())
    comptime if (
        ctx.target.is_nvidia_gpu() or ctx.target.is_amd_gpu()
    ) and group_size % vec_width == 0:
        # Vector loads read contiguous elements, so each tensor operand needs
        # a unit inner stride as well as 16-byte aligned rows.
        if _is_vec_ok(output) and _is_vec_ok(y) and _is_vec_ok(weight):
            comptime vec_kernel = gated_group_rmsnorm_vec_kernel[
                dtype,
                gate_dtype,
                group_size,
                vec_width,
                type_of(output).LayoutType,
                type_of(y).LayoutType,
                type_of(weight).LayoutType,
                type_of(output).Engine,
                type_of(y).Engine,
                type_of(weight).Engine,
                GateFn,
                # Wait on the predecessor grid, then release dependents right
                # after the wait: a following GEMM overlaps its prologue with
                # the norm, and its own wait still blocks until the norm
                # completes.
                PDLLevel.OVERLAP_AT_BEGINNING,
            ]
            ctx.enqueue_function[vec_kernel](
                output,
                y,
                weight,
                Int32(n_rows),
                Int32(num_groups),
                eps,
                execution_config=pdl_launch_config(
                    grid_dim=ceildiv(total_warps * warp_size, VEC_BLK),
                    block_dim=VEC_BLK,
                    pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
                ),
                host_args=(gate_fn,),
            )
            return

    comptime BLK = 256  # 8 warps / threadgroup
    var grid = ceildiv(total_warps * warp_size, BLK)

    comptime kernel = gated_group_rmsnorm_kernel[
        dtype,
        gate_dtype,
        type_of(output).LayoutType,
        type_of(y).LayoutType,
        type_of(weight).LayoutType,
        type_of(output).Engine,
        type_of(y).Engine,
        type_of(weight).Engine,
        GateFn,
        # Wait on the predecessor grid, then release dependents right after
        # the wait: a following GEMM overlaps its prologue with the norm, and
        # its own wait still blocks until the norm completes.
        PDLLevel.OVERLAP_AT_BEGINNING,
    ]
    ctx.enqueue_function[kernel](
        output,
        y,
        weight,
        Int32(n_rows),
        Int32(num_groups),
        Int32(group_size),
        eps,
        execution_config=pdl_launch_config(
            grid_dim=grid,
            block_dim=BLK,
            pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
        ),
        host_args=(gate_fn,),
    )


# ===----------------------------------------------------------------------=== #
# CPU reference (device-complete op; matches the GPU math element-for-element)
# ===----------------------------------------------------------------------=== #


def gated_group_rmsnorm_cpu[
    dtype: DType,
    gate_dtype: DType,
    GateFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int) -> SIMD[gate_dtype, width],
](
    output: TileTensor[mut=True, dtype, ...],
    y: TileTensor[dtype, ...],
    gate_fn: GateFn,
    weight: TileTensor[.float32, ...],
    n_rows: Int,
    num_groups: Int,
    group_size: Int,
    eps: Float32,
):
    comptime assert output.flat_rank == 2 and y.flat_rank == 2
    comptime assert weight.flat_rank == 1

    for n in range(n_rows):
        for g in range(num_groups):
            var base = g * group_size
            var m2 = Float32(0)
            for j in range(group_size):
                var col = base + j
                var yv = y.load[width=1]((n, col)).cast[.float32]()
                var gv = gate_fn[1, 1](n, col).cast[.float32]()
                var gated = yv * silu(gv)
                m2 += gated * gated
            var nf = rsqrt(m2 / Float32(group_size) + eps)

            def normalize[width: Int](j: Int) {imm}:
                var col = base + j
                var yv = y.load[width=width]((n, col)).cast[.float32]()
                var gv = gate_fn[width, 1](n, col).cast[.float32]()
                var gated = yv * silu(gv)
                var t_in = (gated * nf).cast[dtype]()
                var w = weight.load[width=width]((col,))
                var prod = w * t_in.cast[.float32]()
                output.store((n, col), prod.cast[dtype]())

            if (
                Int(y.layout.stride_coord().flatten()[1]) == 1
                and Int(output.layout.stride_coord().flatten()[1]) == 1
                and Int(weight.layout.stride_coord().flatten()[0]) == 1
            ):
                vectorize[simd_width_of[DType.float32]()](group_size, normalize)
            else:
                vectorize[1](group_size, normalize)
