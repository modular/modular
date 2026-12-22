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
"""Times the fused RMSNorm + MXFP8 quantize against the unfused chain (SM100).

The unfused chain is the graph's: the Gemma-style RMSNorm (`weight_offset=1`,
`multiply_before_cast=True`) as the rowwise reduction `rms_norm` runs, then the
production `quantize_dynamic_block_scaled` (32-column blocks, E8M0 scales in
the interleaved layout). Hidden width is 7168.

| `--variant`      | Launches | What runs                                      |
|------------------|----------|------------------------------------------------|
| `norm`           | 1        | the rowwise RMSNorm alone                      |
| `quant`          | 1        | the production quantize alone                  |
| `unfused`        | 2        | norm, then quantize                            |
| `fused`          | 1        | `rms_norm_quantize_mxfp8`                      |
| `unfused_dual`   | 4        | norm and quantize of two inputs                |
| `fused_dual`     | 1        | `rms_norm_quantize_mxfp8_dual`                 |

Timing records `GRAPH_CALLS` back-to-back copies of one variant in a device
graph and replays it, so host launch cost is out of the number, as it is in a
captured decode step. Each replay is one sample.

    ./bazelw run //max/kernels/benchmarks:gpu/nn/bench_rms_norm_quantize_mxfp8 \
        -- --M=64
"""

from std.builtin.sort import sort
from std.math import ceildiv
from std.sys import get_defined_int
from std.time import perf_counter_ns

from builtin_kernels.rowwise_normalization import rms_norm_residual_add
from internal_utils import arg_parse
from layout import Coord, Idx, TileTensor, row_major
from linalg.block_scaled_quantization import quantize_dynamic_block_scaled
from linalg.fp4_utils import (
    MXFP8_SF_DTYPE,
    MXFP8_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
    SF_MN_GROUP_SIZE,
)
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
)
from nn.rms_norm_quantize_mxfp8 import (
    rms_norm_quantize_mxfp8,
    rms_norm_quantize_mxfp8_dual,
)

comptime COLS = 7168
comptime SF_COLS = COLS // (MXFP8_SF_VECTOR_SIZE * SF_ATOM_K)
comptime EPS = Float32(1e-6)
comptime GRAPH_CALLS = get_defined_int["GRAPH_CALLS", 100]()


def _mix(i: Int) -> Float32:
    var h = UInt64(i) * 0x9E3779B97F4A7C15
    h ^= h >> 29
    h *= 0xBF58476D1CE4E5B9
    h ^= h >> 32
    return Float32(Int(h % 20001) - 10000) / 10000


struct Operand(Movable):
    """One input row set and the buffers every variant writes."""

    var x: DeviceBuffer[DType.bfloat16]
    var normed: DeviceBuffer[DType.bfloat16]
    var codes: DeviceBuffer[DType.uint8]
    var scales: DeviceBuffer[DType.uint8]

    def __init__(out self, ctx: DeviceContext, rows: Int, salt: Int) raises:
        var host = ctx.enqueue_create_host_buffer[.bfloat16](rows * COLS)
        for i in range(rows * COLS):
            host[i] = (_mix(i + salt) * Float32(1 + (i // COLS) % 7) * 3).cast[
                .bfloat16
            ]()
        self.x = ctx.enqueue_create_buffer[.bfloat16](rows * COLS)
        ctx.enqueue_copy(self.x, host)
        self.normed = ctx.enqueue_create_buffer[.bfloat16](rows * COLS)
        self.codes = ctx.enqueue_create_buffer[.uint8](rows * COLS)
        self.scales = ctx.enqueue_create_buffer[.uint8](
            ceildiv(rows, SF_MN_GROUP_SIZE) * SF_COLS * 128 * SF_ATOM_K
        )


def _norm(
    ctx: DeviceContext,
    rows: Int,
    x_buf: DeviceBuffer[DType.bfloat16],
    mut normed_buf: DeviceBuffer[DType.bfloat16],
    gamma: TileTensor[mut=False, .bfloat16, address_space=.generic, ...],
) raises:
    var x = TileTensor[mut=False](x_buf, row_major(rows, Idx[COLS]))
    var normed = TileTensor(normed_buf, row_major(rows, Idx[COLS]))

    @inline(.always)
    def in_x[
        width: Int, alignment: Int
    ](coords: Coord) {var x} -> SIMD[.bfloat16, width]:
        return x.load[width=width](coords)

    @inline(.always)
    def in_zero[
        width: Int, alignment: Int
    ](coords: Coord) -> SIMD[.bfloat16, width]:
        return SIMD[.bfloat16, width](0)

    @inline(.always)
    def out_normed[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.bfloat16, width]) {var normed} -> None:
        normed.store[alignment=alignment](coords, val)

    @inline(.always)
    def out_drop[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.bfloat16, width]) -> None:
        pass

    # The graph's `rms_norm` is this reduction without the residual operand.
    rms_norm_residual_add[
        DType.bfloat16,
        2,
        epsilon=EPS,
        weight_offset=Float32(1),
        multiply_before_cast=True,
    ](
        in_x,
        in_zero,
        out_normed,
        out_drop,
        Coord(rows, Idx[COLS]),
        Idx[COLS],
        gamma,
        ctx,
    )


def _quant(ctx: DeviceContext, rows: Int, mut o: Operand) raises:
    var scales_layout = row_major(
        ceildiv(rows, SF_MN_GROUP_SIZE),
        Idx[SF_COLS],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    quantize_dynamic_block_scaled[SF_VECTOR_SIZE=MXFP8_SF_VECTOR_SIZE](
        TileTensor(
            o.codes.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[COLS]),
        ),
        TileTensor(
            o.scales.unsafe_ptr().unsafe_bitcast[Scalar[MXFP8_SF_DTYPE]](),
            scales_layout,
        ),
        TileTensor(o.normed, row_major(rows, Idx[COLS])).as_imm(),
        Float32(1.0),
        ctx,
    )


def _fused(
    ctx: DeviceContext,
    rows: Int,
    mut o: Operand,
    gamma: TileTensor[mut=False, .bfloat16, address_space=.generic, ...],
) raises:
    var scales_layout = row_major(
        ceildiv(rows, SF_MN_GROUP_SIZE),
        Idx[SF_COLS],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    rms_norm_quantize_mxfp8(
        TileTensor(
            o.codes.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[COLS]),
        ),
        TileTensor(
            o.scales.unsafe_ptr().unsafe_bitcast[Scalar[MXFP8_SF_DTYPE]](),
            scales_layout,
        ),
        TileTensor[mut=False](o.x, row_major(rows, Idx[COLS])),
        gamma,
        EPS,
        ctx,
    )


def _fused_dual(
    ctx: DeviceContext,
    rows: Int,
    mut a: Operand,
    mut b: Operand,
    gamma: TileTensor[mut=False, .bfloat16, address_space=.generic, ...],
) raises:
    var scales_layout = row_major(
        ceildiv(rows, SF_MN_GROUP_SIZE),
        Idx[SF_COLS],
        Idx[SF_ATOM_M[0]],
        Idx[SF_ATOM_M[1]],
        Idx[SF_ATOM_K],
    )
    rms_norm_quantize_mxfp8_dual(
        TileTensor(
            a.codes.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[COLS]),
        ),
        TileTensor(
            a.scales.unsafe_ptr().unsafe_bitcast[Scalar[MXFP8_SF_DTYPE]](),
            scales_layout,
        ),
        TileTensor[mut=False](a.x, row_major(rows, Idx[COLS])),
        TileTensor(
            b.codes.unsafe_ptr().unsafe_bitcast[Scalar[.float8_e4m3fn]](),
            row_major(rows, Idx[COLS]),
        ),
        TileTensor(
            b.scales.unsafe_ptr().unsafe_bitcast[Scalar[MXFP8_SF_DTYPE]](),
            scales_layout,
        ),
        TileTensor[mut=False](b.x, row_major(rows, Idx[COLS])),
        gamma,
        EPS,
        ctx,
    )


def _time[
    F: def(DeviceContext[]) raises -> None
](ctx: DeviceContext[], launch: F, name: String, rows: Int, reps: Int) raises:
    """Times `launch` inside a device graph of `GRAPH_CALLS` copies."""

    def build(mut builder: DeviceGraphBuilder[_]) raises {imm}:
        var rec = builder.recording_context()
        for _ in range(GRAPH_CALLS):
            launch(rec)

    var graph = DeviceGraph.create(ctx, build)
    graph.replay()
    ctx.synchronize()
    var samples = List[Float64]()
    for _ in range(reps):
        var t0 = perf_counter_ns()
        graph.replay()
        ctx.synchronize()
        samples.append(
            Float64(Int(perf_counter_ns() - t0)) / 1e3 / Float64(GRAPH_CALLS)
        )
    # Median and best, in us per call.
    sort(samples)
    print(
        t"RESULT"
        t" {name} M={rows} us_per_call_median={samples[len(samples) // 2]}"
        t" best={samples[0]} n={reps} graph_calls={GRAPH_CALLS}"
    )
    _ = graph^


def main() raises:
    var rows = Int(arg_parse("M", 64))
    var reps = Int(arg_parse("reps", 200))
    with DeviceContext() as ctx:
        var gh = ctx.enqueue_create_host_buffer[.bfloat16](COLS)
        for c in range(COLS):
            gh[c] = (_mix(7 * COLS + c) * 0.6).cast[.bfloat16]()
        var gd = ctx.enqueue_create_buffer[.bfloat16](COLS)
        ctx.enqueue_copy(gd, gh)
        var gamma = TileTensor[mut=False](gd, row_major(Idx[COLS]))
        var a = Operand(ctx, rows, 0)
        var b = Operand(ctx, rows, 999)
        ctx.synchronize()

        def run_norm(c: DeviceContext[]) raises {mut a, imm}:
            _norm(c, rows, a.x, a.normed, gamma)

        def run_quant(c: DeviceContext[]) raises {mut a, imm}:
            _quant(c, rows, a)

        def run_unfused(c: DeviceContext[]) raises {mut a, imm}:
            _norm(c, rows, a.x, a.normed, gamma)
            _quant(c, rows, a)

        def run_fused(c: DeviceContext[]) raises {mut a, imm}:
            _fused(c, rows, a, gamma)

        def run_unfused_dual(
            c: DeviceContext[],
        ) raises {mut a, mut b, imm}:
            _norm(c, rows, a.x, a.normed, gamma)
            _norm(c, rows, b.x, b.normed, gamma)
            _quant(c, rows, a)
            _quant(c, rows, b)

        def run_fused_dual(c: DeviceContext[]) raises {mut a, mut b, imm}:
            _fused_dual(c, rows, a, b, gamma)

        _time(ctx, run_norm, "norm", rows, reps)
        _time(ctx, run_quant, "quant", rows, reps)
        _time(ctx, run_unfused, "unfused", rows, reps)
        _time(ctx, run_fused, "fused", rows, reps)
        _time(ctx, run_unfused_dual, "unfused_dual", rows, reps)
        _time(ctx, run_fused_dual, "fused_dual", rows, reps)
