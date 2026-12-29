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
"""One-pass `moe_impl=1` MoE half on 1 to `QWEN4_EXP_MOE_MAX_ROWS` rows:
bit-equal to row-group launches (row-independent sum order), close to the
`moe_impl=0` GEMV arm. `mx` cases: MXFP4 experts and an MXFP8 shared expert."""

from std.math import abs, align_up, ceildiv
from std.sys import exit

from max.gpu.host import DeviceBuffer, DeviceContext
from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.ffn_mega_moe.ffn_layer_gemv import (
    FFN_W_MXFP4,
    FFN_W_MXFP6,
)
from builtin_kernels.qaic.glm53.layer_trace import (
    DRAGONFLY_LAYER_STAMP,
    GLM53_TRACE_BYTES,
)
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qwen4_exp.moe_layer import (
    QWEN4_EXP_MOE_MAX_ROWS,
    MoeLayerScratch,
    qwen4_exp_moe_layer_shared_mxfp6_kernel,
    qwen4_exp_moe_max_rows,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime TOP_K: Int = 10
comptime HIDDEN: Int = 256
comptime E: Int = 16
comptime MOE_DIM: Int = 64
comptime SHARED_DIM: Int = 64
comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125
comptime GROUP: Int = qwen4_exp_moe_max_rows[TOP_K]

comptime REL_TOL: Float64 = 3e-2
"""MXFP6: `max |a - b| / (|a| + REL_FLOOR)` over the output."""
comptime REL_FLOOR: Float64 = 5e-2
comptime MX_TOL: Float64 = 5e-3
"""MX formats: `|a - b| <= MX_TOL * max|a| + MX_ELEM_RTOL * |a|` per element."""
comptime MX_ELEM_RTOL: Float64 = 2e-2


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _uniform(mut rng: UInt32, scale: Float32) -> Float16:
    var u = Float32(Int(_next_rand(rng) % 65536)) / 65536.0 - 0.5
    return (u * scale).cast[DType.float16]()


def _chunk_bytes(bits: Int) -> Int:
    if bits == 4:
        return 2176
    if bits == 8:
        return 4224
    return 3200


def _grid_bytes(N: Int, K: Int, bits: Int) -> Int:
    return ceildiv(N, TILE_ROWS) * ceildiv(K, CHUNK_K) * _chunk_bytes(bits)


def _build_grid(
    mut rng: UInt32, grid: MutPointer[UInt8, _], N: Int, K: Int, bits: Int
):
    """A `[ceildiv(N, 32)] x [ceildiv(K, 128)]` chunk grid of random, validly
    encoded codes and scale bytes in the `bits`-per-element format."""
    var cb = _chunk_bytes(bits)
    var cpt = ceildiv(K, CHUNK_K)
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for t in range(ceildiv(N, TILE_ROWS)):
        for ci in range(cpt):
            var base = (t * cpt + ci) * cb
            for s in range(CHUNK_SCALES):
                grid.unsafe_offset(base + s)[] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            var body = grid.unsafe_offset(base + CHUNK_SCALES)
            if bits == 4:
                # Any nibble is an E2M1 code.
                for p in range(CHUNK_ELEMS // 2):
                    body.unsafe_offset(p)[] = UInt8(_next_rand(rng) & 255)
            elif bits == 8:
                # E4M3 with a biased exponent in 1..8: normal, no NaN, small.
                for p in range(CHUNK_ELEMS):
                    var r = _next_rand(rng)
                    body.unsafe_offset(p)[] = (
                        UInt8(r & 0x80)
                        | UInt8((1 + Int((r >> 8) % 8)) << 3)
                        | UInt8((r >> 16) & 7)
                    )
            else:
                for p in range(CHUNK_ELEMS):
                    e2m3[p] = UInt8(_next_rand(rng) & 63) << 2
                pack_mxfp6_elements[CHUNK_ELEMS](e2m3.unsafe_ptr(), body)


@fieldwise_init
struct _Operands(Movable):
    var x: DeviceBuffer[.float16]
    var router_w: DeviceBuffer[.float16]
    var sh_scale: DeviceBuffer[.float16]
    var sh_gu: DeviceBuffer[.uint8]
    var sh_up_off: Int
    var sh_down: DeviceBuffer[.uint8]
    var gate_up: DeviceBuffer[.uint8]
    var down: DeviceBuffer[.uint8]


def _operands[
    mx: Bool
](ctx: DeviceContext, rows: Int, seed: Int) raises -> _Operands:
    comptime sb = 8 if mx else 6
    comptime eb = 4 if mx else 6
    var rng = UInt32(seed) * 2654435761 + 1
    var x_h = List(length=rows * HIDDEN, fill=Float16(0))
    for i in range(rows * HIDDEN):
        x_h[i] = _uniform(rng, 1.0)
    var rw_h = List(length=E * HIDDEN, fill=Float16(0))
    for i in range(E * HIDDEN):
        rw_h[i] = _uniform(rng, 0.4)
    var sc_h = List(length=HIDDEN, fill=Float16(0))
    for i in range(HIDDEN):
        sc_h[i] = _uniform(rng, 0.4)
    # The shared gate grid then its up grid in one buffer: `moe_impl=1` reads
    # it as the combined grid, `moe_impl=0` as two halves.
    var sh_half = _grid_bytes(SHARED_DIM, HIDDEN, sb)
    var sgu_h = List(length=2 * sh_half, fill=UInt8(0))
    _build_grid(rng, sgu_h.unsafe_ptr(), 2 * SHARED_DIM, HIDDEN, sb)
    var sdn_bytes = _grid_bytes(HIDDEN, SHARED_DIM, sb)
    var sdn_h = List(length=sdn_bytes, fill=UInt8(0))
    _build_grid(rng, sdn_h.unsafe_ptr(), HIDDEN, SHARED_DIM, sb)
    var leg = align_up(MOE_DIM, TILE_ROWS)
    var egu_unit = _grid_bytes(2 * leg, HIDDEN, eb)
    var egu_h = List(length=E * egu_unit, fill=UInt8(0))
    var edn_unit = _grid_bytes(HIDDEN, MOE_DIM, eb)
    var edn_h = List(length=E * edn_unit, fill=UInt8(0))
    for e in range(E):
        _build_grid(
            rng,
            egu_h.unsafe_ptr().unsafe_offset(e * egu_unit),
            2 * leg,
            HIDDEN,
            eb,
        )
        _build_grid(
            rng,
            edn_h.unsafe_ptr().unsafe_offset(e * edn_unit),
            HIDDEN,
            MOE_DIM,
            eb,
        )
    var ops = _Operands(
        ctx.enqueue_create_buffer[.float16](rows * HIDDEN),
        ctx.enqueue_create_buffer[.float16](E * HIDDEN),
        ctx.enqueue_create_buffer[.float16](HIDDEN),
        ctx.enqueue_create_buffer[.uint8](2 * sh_half),
        sh_half,
        ctx.enqueue_create_buffer[.uint8](sdn_bytes),
        ctx.enqueue_create_buffer[.uint8](E * egu_unit),
        ctx.enqueue_create_buffer[.uint8](E * edn_unit),
    )
    ctx.enqueue_copy(ops.x, x_h)
    ctx.enqueue_copy(ops.router_w, rw_h)
    ctx.enqueue_copy(ops.sh_scale, sc_h)
    ctx.enqueue_copy(ops.sh_gu, sgu_h)
    ctx.enqueue_copy(ops.sh_down, sdn_h)
    ctx.enqueue_copy(ops.gate_up, egu_h)
    ctx.enqueue_copy(ops.down, edn_h)
    ctx.synchronize()
    # The copies above read the host lists; keep them alive past the sync.
    _ = x_h^
    _ = rw_h^
    _ = sc_h^
    _ = sgu_h^
    _ = sdn_h^
    _ = egu_h^
    _ = edn_h^
    return ops^


def _launch[
    mx: Bool, moe_impl: Int
](
    ctx: DeviceContext,
    ops: _Operands,
    row0: Int,
    rows: Int,
    mut out_h: List[Float16],
    mut idx_h: List[Int32],
) raises:
    """One launch over rows `row0 .. row0 + rows` of `ops.x`; the output and
    the routing land in `out_h` and `idx_h`."""
    var out_d = ctx.enqueue_create_buffer[.float16](rows * HIDDEN)
    var idx_d = ctx.enqueue_create_buffer[.int32](rows * TOP_K)
    var arena_d = ctx.enqueue_create_buffer[.uint8](
        MoeLayerScratch(
            GROUP, TOP_K, HIDDEN, E, MOE_DIM, SHARED_DIM, True, moe_impl == 1
        ).total
        + (GLM53_TRACE_BYTES if DRAGONFLY_LAYER_STAMP else 0)
    )
    # One rank: the collective is skipped and never reads these.
    var dummy_d = ctx.enqueue_create_buffer[.uint8](64)
    var signals_d = ctx.enqueue_create_buffer[.uint32](16)
    comptime kernel = qwen4_exp_moe_layer_shared_mxfp6_kernel[
        DRAGONFLY_NUM_CORES,
        TOP_K,
        moe_impl,
        w_e=FFN_W_MXFP4 if mx else FFN_W_MXFP6,
        shared_mx8=mx,
    ]
    var compiled = ctx.compile_function[kernel]()
    var sh_gu = ops.sh_gu.unsafe_ptr().as_unsafe_any_origin()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        idx_d.unsafe_ptr().as_unsafe_any_origin(),
        arena_d.unsafe_ptr().as_unsafe_any_origin(),
        ops.x.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(row0 * HIDDEN),
        ops.router_w.unsafe_ptr().as_unsafe_any_origin(),
        sh_gu,
        sh_gu.unsafe_offset(ops.sh_up_off),
        ops.sh_down.unsafe_ptr().as_unsafe_any_origin(),
        ops.sh_scale.unsafe_ptr().as_unsafe_any_origin(),
        ops.gate_up.unsafe_ptr().as_unsafe_any_origin(),
        ops.down.unsafe_ptr().as_unsafe_any_origin(),
        sh_gu,
        rows,
        HIDDEN,
        E,
        MOE_DIM,
        SHARED_DIM,
        1,
        dummy_d.unsafe_ptr().as_unsafe_any_origin(),
        dummy_d.unsafe_ptr().as_unsafe_any_origin(),
        signals_d.unsafe_ptr().as_unsafe_any_origin(),
    )
    ctx.enqueue_copy(out_h, out_d)
    ctx.enqueue_copy(idx_h, idx_d)
    ctx.synchronize()
    _ = arena_d^
    _ = dummy_d^
    _ = signals_d^


def _run_case[mx: Bool](ctx: DeviceContext, rows: Int) raises -> Bool:
    var ops = _operands[mx](ctx, rows, rows + (100 if mx else 0))
    var one = List(length=rows * HIDDEN, fill=Float16(0))
    var one_idx = List(length=rows * TOP_K, fill=Int32(0))
    _launch[mx, 1](ctx, ops, 0, rows, one, one_idx)
    var arm = List(length=rows * HIDDEN, fill=Float16(0))
    var arm_idx = List(length=rows * TOP_K, fill=Int32(0))
    _launch[mx, 0](ctx, ops, 0, rows, arm, arm_idx)

    var group_bits = True
    for r0 in range(0, rows, GROUP):
        var n = min(GROUP, rows - r0)
        var g = List(length=n * HIDDEN, fill=Float16(0))
        var g_idx = List(length=n * TOP_K, fill=Int32(0))
        _launch[mx, 1](ctx, ops, r0, n, g, g_idx)
        for i in range(n * HIDDEN):
            if g[i].to_bits() != one[r0 * HIDDEN + i].to_bits():
                group_bits = False
        for i in range(n * TOP_K):
            if g_idx[i] != one_idx[r0 * TOP_K + i]:
                group_bits = False

    var same_route = True
    for i in range(rows * TOP_K):
        if arm_idx[i] != one_idx[i]:
            same_route = False
    var peak = 0.0
    for i in range(rows * HIDDEN):
        peak = max(peak, abs(Float64(arm[i])))
    var worst = 0.0
    var within = True
    for i in range(rows * HIDDEN):
        var a = Float64(arm[i])
        var d = abs(a - Float64(one[i]))
        comptime if mx:
            worst = max(worst, d / max(peak, 1e-30))
            if d > MX_TOL * peak + MX_ELEM_RTOL * abs(a):
                within = False
        else:
            worst = max(worst, d / (abs(a) + REL_FLOOR))
    comptime if not mx:
        within = worst < REL_TOL
    var ok = group_bits and same_route and within
    print(
        "  mx=",
        mx,
        " rows=",
        rows,
        " groups_bit_equal=",
        group_bits,
        " route_equal=",
        same_route,
        " rel_vs_arm=",
        worst,
        " PASS" if ok else " FAIL",
    )
    return ok


def main() raises:
    print("== test_qwen4_exp_moe_layer_one_pass ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        for rows in [1, GROUP, 12, 13, QWEN4_EXP_MOE_MAX_ROWS]:
            ok &= _run_case[True](ctx, rows)
        for rows in [1, 13, QWEN4_EXP_MOE_MAX_ROWS]:
            ok &= _run_case[False](ctx, rows)
    print("test_qwen4_exp_moe_layer_one_pass:", "PASS" if ok else "FAIL")
    if not ok:
        exit(1)
