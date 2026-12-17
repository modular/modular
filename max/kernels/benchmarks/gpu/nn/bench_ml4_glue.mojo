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
"""Times Mistral Large 4's decode glue kernels at their TP8 per-rank shapes.

Each op is the graph op the ML4 decode graph lowers to, called the way its
registration calls it, at `[M, cols]` with `M` the decode rows of one rank
(DSpark depth 3 puts 4 rows per request: M = 4, 8, 32 for B1, B2, B8):

| `--op`         | Graph op                                          | Kernel (nsys)                      | Shape            |
|----------------|---------------------------------------------------|------------------------------------|------------------|
| `rms_normq`    | `mo.rms_norm_quantize_dynamic_scaled_float8.dual` | `rms_norm_quantize_block_*`        | `[M, 6144]`      |
| `fp8_quant_o`  | `mo.composite.quantize_dynamic_scaled_fp8`        | `fp8_quantize_*` (grid y 8)        | `[M, 1024]`      |
| `fp8_quant_se` | `mo.composite.quantize_dynamic_scaled_fp8`        | `fp8_quantize_*` (grid y 6)        | `[M, 768]`       |
| `ln_quant`     | `mo.layer_norm_quantize_dynamic_scaled_float8`    | `layer_norm_quantize_block_*`      | `[M, 6144]`      |

Every quantize uses 128-column groups and group-major `[cols / 128, M pad 4]`
float32 scales, as the graph does.

Timing records `GRAPH_CALLS` back-to-back launches of one op in a device
graph and replays it, so host launch cost is out of the number, as it is in a
captured decode step. Each replay is one sample; the report gives the mean,
the standard deviation and the sample count per call.

`-D cand=True` adds a candidate arm: `candidate_<op>` below is timed beside
the production call on the same inputs, and its outputs are compared bit for
bit with production's. The candidates call the production kernel until a
kernel lane replaces one, so their timings and `CHECK ... PASS` lines mean
nothing before that.

    ./bazelw run //max/kernels/benchmarks:gpu/nn/bench_ml4_glue -- --op=all --M=4
"""

from std.math import align_up
from std.memory import bitcast
from std.sys import get_defined_bool, get_defined_int
from std.time import perf_counter_ns

from std.benchmark import Bench, BenchConfig, Bencher, BenchId
from builtin_kernels.rowwise_normalization import (
    layer_norm_quantize_dynamic_scaled_fp8,
    rms_norm_quantize_dynamic_scaled_fp8_dual,
)
from internal_utils import arg_parse
from layout import (
    ComptimeInt,
    Coord,
    Idx,
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    row_major,
)
from linalg.fp8_quantization import quantize_dynamic_scaled_fp8
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
)

comptime HIDDEN = 6144
comptime GROUP = 128
comptime EPS = Float32(1e-5)
comptime LN_EPS = Float32(1e-6)
comptime SCALE_UB = Float32(1200.0)
comptime GRAPH_CALLS = get_defined_int["GRAPH_CALLS", 100]()
comptime CAND = get_defined_bool["cand", False]()


# ===----------------------------------------------------------------------=== #
# Timing and checking
# ===----------------------------------------------------------------------=== #


def _mix(i: Int) -> Float32:
    var h = UInt64(i) * 0x9E3779B97F4A7C15
    h ^= h >> 29
    h *= 0xBF58476D1CE4E5B9
    h ^= h >> 32
    return Float32(Int(h % 20001) - 10000) / 10000


def _fill_bf16(
    ctx: DeviceContext,
    buf: DeviceBuffer[.bfloat16],
    n: Int,
    salt: Int,
    mag: Float32,
) raises:
    var h = ctx.enqueue_create_host_buffer[.bfloat16](n)
    for i in range(n):
        h[i] = (_mix(i * 7 + salt) * mag).cast[.bfloat16]()
    ctx.enqueue_copy(buf, h)


def _count_differ[
    dt: DType, bits: DType
](
    ctx: DeviceContext, a: DeviceBuffer[dt], b: DeviceBuffer[dt], n: Int
) raises -> Int:
    var ha = ctx.enqueue_create_host_buffer[dt](n)
    var hb = ctx.enqueue_create_host_buffer[dt](n)
    ctx.enqueue_copy(ha, a)
    ctx.enqueue_copy(hb, b)
    ctx.synchronize()
    var bad = 0
    for i in range(n):
        if bitcast[bits](ha[i]) != bitcast[bits](hb[i]):
            bad += 1
    return bad


def time_in_graph[
    F: def(DeviceContext[]) raises -> None
](
    ctx: DeviceContext[],
    mut bench: Bench,
    launch: F,
    name: String,
    input_id: String,
    reps: Int,
) raises:
    """Times `launch` inside a device graph of `GRAPH_CALLS` copies.

    Prints one `RESULT` line (mean and sd of the per-call time over `reps`
    replays) and registers the same measurement with `bench` for kbench.
    """

    def build(mut builder: DeviceGraphBuilder[_]) raises {imm}:
        var rec = builder.recording_context()
        for _ in range(GRAPH_CALLS):
            launch(rec)

    var graph = DeviceGraph.create(ctx, build)
    graph.replay()
    ctx.synchronize()

    var total = 0.0
    var total_sq = 0.0
    for _ in range(reps):
        var t0 = perf_counter_ns()
        graph.replay()
        ctx.synchronize()
        var us = (
            Float64(Int(perf_counter_ns() - t0)) / 1e3 / Float64(GRAPH_CALLS)
        )
        total += us
        total_sq += us * us
    var mean = total / Float64(reps)
    var var_ = max(total_sq / Float64(reps) - mean * mean, 0.0)
    var sd = var_**0.5
    print(
        t"RESULT {name} {input_id} us_per_call={mean} sd={sd} n={reps}"
        t" graph_calls={GRAPH_CALLS}"
    )

    var replay_failed = False

    @inline(.always)
    def per_iter(num_iters: Int) {mut replay_failed, imm} -> Int:
        try:
            var t0 = perf_counter_ns()
            for _ in range(num_iters):
                graph.replay()
            ctx.synchronize()
            return Int(perf_counter_ns() - t0) // GRAPH_CALLS
        except e:
            print(e)
            replay_failed = True
            return 0

    @inline(.always)
    def bench_fn(mut b: Bencher) raises {imm}:
        b.iter_custom(per_iter)

    bench.bench_function(bench_fn, BenchId(name, input_id=input_id))
    _ = graph^
    if replay_failed:
        raise Error("graph replay failed for ", name, " ", input_id)


def _report_check(name: String, m: Int, diffs: List[Int]) raises:
    var total = 0
    for d in diffs:
        total += d
    var verdict = "PASS" if total == 0 else "FAIL"
    print(t"CHECK {name} M={m} differing_elements={total} {verdict}")
    if total != 0:
        raise Error("candidate differs from production for ", name)


# ===----------------------------------------------------------------------=== #
# Candidates: a kernel lane swaps its kernel in here. Each one must write the
# same outputs as the production call next to it.
# ===----------------------------------------------------------------------=== #


def candidate_rms_normq(
    normed: MutTileTensor[.bfloat16, ...],
    fp8: MutTileTensor[.float8_e4m3fn, ...],
    scales: MutTileTensor[.float32, ...],
    x: ImmTileTensor[.bfloat16, ...],
    gamma: ImmTileTensor[.bfloat16, ...],
    ctx: DeviceContext,
) raises:
    production_rms_normq(normed, fp8, scales, x, gamma, ctx)


def candidate_fp8_quant[
    cols: Int
](
    fp8: MutTileTensor[.float8_e4m3fn, ...],
    scales: MutTileTensor[.float32, ...],
    x: ImmTileTensor[.bfloat16, ...],
    rows: Int,
    ctx: DeviceContext,
) raises:
    production_fp8_quant[cols](fp8, scales, x, rows, ctx)


def candidate_ln_quant(
    fp8: MutTileTensor[.float8_e4m3fn, ...],
    scales: MutTileTensor[.float32, ...],
    x: ImmTileTensor[.bfloat16, ...],
    gamma: ImmTileTensor[.bfloat16, ...],
    beta: ImmTileTensor[.bfloat16, ...],
    ctx: DeviceContext,
) raises:
    production_ln_quant(fp8, scales, x, gamma, beta, ctx)


# ===----------------------------------------------------------------------=== #
# Production calls, as the graph op registrations make them
# ===----------------------------------------------------------------------=== #


def production_rms_normq(
    normed: MutTileTensor[.bfloat16, ...],
    fp8: MutTileTensor[.float8_e4m3fn, ...],
    scales: MutTileTensor[.float32, ...],
    x: ImmTileTensor[.bfloat16, ...],
    gamma: ImmTileTensor[.bfloat16, ...],
    ctx: DeviceContext,
) raises:
    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](coords: Coord) {var x} -> SIMD[.bfloat16, width]:
        return x.load[width=width](coords)

    @inline(.always)
    def normed_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.bfloat16, width]) {var normed}:
        normed.store[alignment=alignment](coords, val)

    @inline(.always)
    def fp8_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.float8_e4m3fn, width]) {var fp8}:
        fp8.store[alignment=alignment](coords, val)

    @inline(.always)
    def scale_fn(coords: Coord, val: Scalar[.float32]) {var scales}:
        scales.store[width=1, alignment=1](coords, val)

    rms_norm_quantize_dynamic_scaled_fp8_dual[
        .bfloat16,
        .bfloat16,
        .bfloat16,
        .float8_e4m3fn,
        .float32,
        2,
        group_size=GROUP,
        num_cols=HIDDEN,
        weight_offset=0.0,
        multiply_before_cast=False,
    ](
        input_fn,
        normed_fn,
        fp8_fn,
        scale_fn,
        Coord(Int(x.dim[0]()), Idx[HIDDEN]),
        ComptimeInt[HIDDEN](),
        gamma,
        EPS,
        SCALE_UB,
        ctx,
    )


def production_fp8_quant[
    cols: Int
](
    fp8: MutTileTensor[.float8_e4m3fn, ...],
    scales: MutTileTensor[.float32, ...],
    x: ImmTileTensor[.bfloat16, ...],
    rows: Int,
    ctx: DeviceContext,
) raises:
    @inline(.always)
    def quant_in[
        width: Int, alignment: Int
    ](row: Int, col: Int) {var x} -> SIMD[.bfloat16, width]:
        return x.load[width=width](Coord(row, col))

    quantize_dynamic_scaled_fp8[group_size_or_per_token=GROUP, num_cols=cols](
        quant_in, fp8, scales, SCALE_UB, ctx, rows
    )


def production_ln_quant(
    fp8: MutTileTensor[.float8_e4m3fn, ...],
    scales: MutTileTensor[.float32, ...],
    x: ImmTileTensor[.bfloat16, ...],
    gamma: ImmTileTensor[.bfloat16, ...],
    beta: ImmTileTensor[.bfloat16, ...],
    ctx: DeviceContext,
) raises:
    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](coords: Coord) {var x} -> SIMD[.float32, width]:
        return x.load[width=width](coords).cast[.float32]()

    @inline(.always)
    def fp8_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[.float8_e4m3fn, width]) {var fp8}:
        fp8.store[alignment=alignment](coords, val)

    @inline(.always)
    def scale_fn(coords: Coord, val: Scalar[.float32]) {var scales}:
        scales.store[width=1, alignment=1](coords, val)

    layer_norm_quantize_dynamic_scaled_fp8[
        .float32,
        .bfloat16,
        .bfloat16,
        .bfloat16,
        .float8_e4m3fn,
        .float32,
        2,
        group_size=GROUP,
        num_cols=HIDDEN,
    ](
        input_fn,
        fp8_fn,
        scale_fn,
        Coord(Int(x.dim[0]()), Idx[HIDDEN]),
        ComptimeInt[HIDDEN](),
        gamma,
        beta,
        LN_EPS,
        SCALE_UB,
        ctx,
    )


# ===----------------------------------------------------------------------=== #
# Per-op drivers
# ===----------------------------------------------------------------------=== #


def bench_rms_normq(
    ctx: DeviceContext[], mut bench: Bench, m: Int, reps: Int
) raises:
    var n = m * HIDDEN
    var mpad = align_up(m, 4)
    comptime groups = HIDDEN // GROUP
    var xd = ctx.enqueue_create_buffer[.bfloat16](n)
    var gd = ctx.enqueue_create_buffer[.bfloat16](HIDDEN)
    _fill_bf16(ctx, xd, n, 1, 4.0)
    _fill_bf16(ctx, gd, HIDDEN, 2, 0.25)
    var normed = List[DeviceBuffer[.bfloat16]]()
    var fp8 = List[DeviceBuffer[.float8_e4m3fn]]()
    var sc = List[DeviceBuffer[.float32]]()
    for _ in range(2):
        normed.append(ctx.enqueue_create_buffer[.bfloat16](n))
        fp8.append(ctx.enqueue_create_buffer[.float8_e4m3fn](n))
        sc.append(ctx.enqueue_create_buffer[.float32](groups * mpad))
        sc[len(sc) - 1].enqueue_fill(0)
    var x = TileTensor[mut=False](xd, row_major(m, Idx[HIDDEN]))
    var gamma = TileTensor[mut=False](gd, row_major(Idx[HIDDEN]))
    var no = TileTensor(normed[0], row_major(m, Idx[HIDDEN]))
    var fo = TileTensor(fp8[0], row_major(m, Idx[HIDDEN]))
    var so = TileTensor(sc[0], row_major(Idx[groups], mpad))
    var nc = TileTensor(normed[1], row_major(m, Idx[HIDDEN]))
    var fc = TileTensor(fp8[1], row_major(m, Idx[HIDDEN]))
    var scc = TileTensor(sc[1], row_major(Idx[groups], mpad))
    var id = String("M=", m, "/cols=", HIDDEN)

    def prod(c: DeviceContext[]) raises {imm}:
        production_rms_normq(no, fo, so, x, gamma, c)

    time_in_graph(ctx, bench, prod, "ml4_rms_normq/prod", id, reps)
    comptime if CAND:

        def cand(c: DeviceContext[]) raises {imm}:
            candidate_rms_normq(nc, fc, scc, x, gamma, c)

        time_in_graph(ctx, bench, cand, "ml4_rms_normq/cand", id, reps)
        ctx.synchronize()
        _report_check(
            "ml4_rms_normq",
            m,
            [
                _count_differ[.bfloat16, .uint16](ctx, normed[0], normed[1], n),
                _count_differ[.float8_e4m3fn, .uint8](ctx, fp8[0], fp8[1], n),
                _count_differ[.float32, .uint32](
                    ctx, sc[0], sc[1], groups * mpad
                ),
            ],
        )
    ctx.synchronize()
    _ = xd^
    _ = gd^
    _ = normed^
    _ = fp8^
    _ = sc^


def bench_fp8_quant[
    cols: Int
](
    ctx: DeviceContext[], mut bench: Bench, m: Int, reps: Int, label: String
) raises:
    var n = m * cols
    var mpad = align_up(m, 4)
    comptime groups = cols // GROUP
    var xd = ctx.enqueue_create_buffer[.bfloat16](n)
    _fill_bf16(ctx, xd, n, 6, 3.0)
    var fp8 = List[DeviceBuffer[.float8_e4m3fn]]()
    var sc = List[DeviceBuffer[.float32]]()
    for _ in range(2):
        fp8.append(ctx.enqueue_create_buffer[.float8_e4m3fn](n))
        sc.append(ctx.enqueue_create_buffer[.float32](groups * mpad))
        sc[len(sc) - 1].enqueue_fill(0)
    var x = TileTensor[mut=False](xd, row_major(m, Idx[cols]))
    var f0 = TileTensor(fp8[0], row_major(m, Idx[cols]))
    var c0 = TileTensor(sc[0], row_major(Idx[groups], mpad))
    var f1 = TileTensor(fp8[1], row_major(m, Idx[cols]))
    var c1 = TileTensor(sc[1], row_major(Idx[groups], mpad))
    var id = String("M=", m, "/cols=", cols)

    def prod(c: DeviceContext[]) raises {imm}:
        production_fp8_quant[cols](f0, c0, x, m, c)

    time_in_graph(ctx, bench, prod, label + "/prod", id, reps)
    comptime if CAND:

        def cand(c: DeviceContext[]) raises {imm}:
            candidate_fp8_quant[cols](f1, c1, x, m, c)

        time_in_graph(ctx, bench, cand, label + "/cand", id, reps)
        ctx.synchronize()
        _report_check(
            label,
            m,
            [
                _count_differ[.float8_e4m3fn, .uint8](ctx, fp8[0], fp8[1], n),
                _count_differ[.float32, .uint32](
                    ctx, sc[0], sc[1], groups * mpad
                ),
            ],
        )
    ctx.synchronize()
    _ = xd^
    _ = fp8^
    _ = sc^


def bench_ln_quant(
    ctx: DeviceContext[], mut bench: Bench, m: Int, reps: Int
) raises:
    var n = m * HIDDEN
    var mpad = align_up(m, 4)
    comptime groups = HIDDEN // GROUP
    var xd = ctx.enqueue_create_buffer[.bfloat16](n)
    var gd = ctx.enqueue_create_buffer[.bfloat16](HIDDEN)
    var bd = ctx.enqueue_create_buffer[.bfloat16](HIDDEN)
    _fill_bf16(ctx, xd, n, 7, 4.0)
    _fill_bf16(ctx, gd, HIDDEN, 8, 0.25)
    _fill_bf16(ctx, bd, HIDDEN, 9, 0.1)
    var fp8 = List[DeviceBuffer[.float8_e4m3fn]]()
    var sc = List[DeviceBuffer[.float32]]()
    for _ in range(2):
        fp8.append(ctx.enqueue_create_buffer[.float8_e4m3fn](n))
        sc.append(ctx.enqueue_create_buffer[.float32](groups * mpad))
        sc[len(sc) - 1].enqueue_fill(0)
    var x = TileTensor[mut=False](xd, row_major(m, Idx[HIDDEN]))
    var gamma = TileTensor[mut=False](gd, row_major(Idx[HIDDEN]))
    var beta = TileTensor[mut=False](bd, row_major(Idx[HIDDEN]))
    var f0 = TileTensor(fp8[0], row_major(m, Idx[HIDDEN]))
    var c0 = TileTensor(sc[0], row_major(Idx[groups], mpad))
    var f1 = TileTensor(fp8[1], row_major(m, Idx[HIDDEN]))
    var c1 = TileTensor(sc[1], row_major(Idx[groups], mpad))
    var id = String("M=", m, "/cols=", HIDDEN)

    def prod(c: DeviceContext[]) raises {imm}:
        production_ln_quant(f0, c0, x, gamma, beta, c)

    time_in_graph(ctx, bench, prod, "ml4_ln_quant/prod", id, reps)
    comptime if CAND:

        def cand(c: DeviceContext[]) raises {imm}:
            candidate_ln_quant(f1, c1, x, gamma, beta, c)

        time_in_graph(ctx, bench, cand, "ml4_ln_quant/cand", id, reps)
        ctx.synchronize()
        _report_check(
            "ml4_ln_quant",
            m,
            [
                _count_differ[.float8_e4m3fn, .uint8](ctx, fp8[0], fp8[1], n),
                _count_differ[.float32, .uint32](
                    ctx, sc[0], sc[1], groups * mpad
                ),
            ],
        )
    ctx.synchronize()
    _ = xd^
    _ = gd^
    _ = bd^
    _ = fp8^
    _ = sc^


def main() raises:
    var op = String(arg_parse("op", "all"))
    if (
        op != "all"
        and op != "rms_normq"
        and op != "fp8_quant_o"
        and op != "fp8_quant_se"
        and op != "ln_quant"
    ):
        raise Error(
            "unknown --op=",
            op,
            "; expected all, rms_normq, fp8_quant_o, fp8_quant_se or ln_quant",
        )
    var m = Int(arg_parse("M", 4))
    var reps = Int(arg_parse("reps", 200))
    var bench = Bench(BenchConfig(max_iters=1000))
    with DeviceContext() as ctx:
        if op == "all" or op == "rms_normq":
            bench_rms_normq(ctx, bench, m, reps)
        if op == "all" or op == "fp8_quant_o":
            bench_fp8_quant[1024](ctx, bench, m, reps, "ml4_fp8_quant_o")
        if op == "all" or op == "fp8_quant_se":
            bench_fp8_quant[768](ctx, bench, m, reps, "ml4_fp8_quant_se")
        if op == "all" or op == "ln_quant":
            bench_ln_quant(ctx, bench, m, reps)
    bench.dump_report()
