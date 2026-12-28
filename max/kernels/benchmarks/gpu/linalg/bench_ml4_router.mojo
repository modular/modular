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
"""Times Mistral Large 4's decode router and GEMV kernels at TP8 shapes.

| `--op`        | Graph op / call                          | Kernel (nsys)                        | Shape                                     |
|---------------|------------------------------------------|--------------------------------------|-------------------------------------------|
| `gate`        | `moe.router.gate.mixed.gemv`             | `gemv_split_k_float32_bfloat16_*`    | `[M, 6144] bf16 x [128, 6144] f32 -> f32` |
| `idx_weights` | `mo.mixed.gemv.epilogue` (plain store)   | `gemv_split_k_epilogue_fn_*`         | `[M, 6144] bf16 x [32, 6144] f32 -> f32`  |
| `select`      | `moe.single.group.router.softmax`        | `single_group_router_float32_t128`   | top-4 of 128 softmax scores, `[M, 128]`   |
| `lm_head`     | drafter vocab-parallel logits (matmul)   | `gemv_kernel_vector_multirow_*`      | `[R, 6144] bf16 x [25600, 6144] bf16`     |

`M` is the rank's decode rows (4 per request with DSpark depth 3); `R` for
`lm_head` is one row per request, since each drafter step proposes one token.

`idx_weights` runs `router_gate_mixed_gemv` with `N = 32`: the graph op stores
through its fused epilogue, but the launch is the same split-K GEMV.

The `gate` and `idx_weights` graphs cycle through `--layers` weight copies (72
by default, one per decoder layer) so every launch reads a weight its
predecessors evicted from L2, as a decode step does. `select` has no weights,
and `lm_head` replays one weight. Timing records `GRAPH_CALLS` launches in a
device graph and replays it; each replay is one sample.

`-D cand=True` adds the `candidate_*` arms, compared bit for bit with the
production outputs. They call the production kernels until a lane swaps one,
so their timings and `CHECK ... PASS` lines mean nothing before that.
"""

from std.memory import bitcast
from std.random import randn, random_float64, seed
from std.sys import get_defined_bool, get_defined_int
from std.time import perf_counter_ns

from std.benchmark import Bench, BenchConfig, Bencher, BenchId
from internal_utils import arg_parse
from layout import (
    Coord,
    Idx,
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    row_major,
)
from linalg.gemv import router_gate_mixed_gemv
from linalg.matmul import matmul
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
)
from nn.moe import single_group_router

comptime HIDDEN = 6144
comptime N_EXPERTS = 128
comptime TOPK = 4
comptime IDX_HEADS = 32
comptime VOCAB_SHARD = 25600
comptime GRAPH_CALLS = get_defined_int["GRAPH_CALLS", 144]()
comptime CAND = get_defined_bool["cand", False]()


def time_in_graph[
    F: def(DeviceContext[], Int) raises -> None
](
    ctx: DeviceContext[],
    mut bench: Bench,
    launch: F,
    name: String,
    input_id: String,
    reps: Int,
) raises:
    """Times `launch(ctx, i)` for `i` in `[0, GRAPH_CALLS)` inside one graph."""

    def build(mut builder: DeviceGraphBuilder[_]) raises {imm}:
        var rec = builder.recording_context()
        for i in range(GRAPH_CALLS):
            launch(rec, i)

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


def _check(name: String, m: Int, bad: Int) raises:
    var verdict = "PASS" if bad == 0 else "FAIL"
    print(t"CHECK {name} M={m} differing_elements={bad} {verdict}")
    if bad != 0:
        raise Error("candidate differs from production for ", name)


# ===----------------------------------------------------------------------=== #
# Candidates: a kernel lane swaps its kernel in here.
# ===----------------------------------------------------------------------=== #


def candidate_mixed_gemv[
    n: Int
](
    var c: DeviceBuffer[.float32],
    var a: DeviceBuffer[.bfloat16],
    var b: DeviceBuffer[.float32],
    m: Int,
    ctx: DeviceContext,
) raises:
    router_gate_mixed_gemv[DType.float32, n](
        TileTensor(c, row_major(m, Idx[n])),
        TileTensor(a, row_major(m, Idx[HIDDEN])).as_imm(),
        TileTensor(b, row_major(Idx[n], Idx[HIDDEN])).as_imm(),
        m,
        n,
        HIDDEN,
        ctx,
    )


def candidate_select(
    indices: MutTileTensor[.int32, ...],
    weights: MutTileTensor[.float32, ...],
    scores: ImmTileTensor[.float32, ...],
    bias: ImmTileTensor[.float32, ...],
    ctx: DeviceContext,
) raises:
    production_select(indices, weights, scores, bias, ctx)


def production_select(
    indices: MutTileTensor[.int32, ...],
    weights: MutTileTensor[.float32, ...],
    scores: ImmTileTensor[.float32, ...],
    bias: ImmTileTensor[.float32, ...],
    ctx: DeviceContext,
) raises:
    @inline(.always)
    def load_scores[
        width: Int
    ](coords: Coord) {var scores} -> SIMD[.float32, width]:
        return scores.load[width=width](coords)

    single_group_router[
        N_EXPERTS, TOPK, norm_weights=True, softmax_scores=True
    ](
        indices,
        weights,
        scores.layout,
        load_scores,
        bias,
        Float32(1.0),
        ctx,
    )


# ===----------------------------------------------------------------------=== #
# Drivers
# ===----------------------------------------------------------------------=== #


def bench_mixed_gemv[
    n: Int
](
    ctx: DeviceContext[],
    mut bench: Bench,
    m: Int,
    layers: Int,
    reps: Int,
    label: String,
) raises:
    var weights = List[DeviceBuffer[.float32]]()
    var w_host = ctx.enqueue_create_host_buffer[.float32](n * HIDDEN)
    seed(7)
    for _ in range(layers):
        randn(w_host.unsafe_ptr(), n * HIDDEN)
        var w = ctx.enqueue_create_buffer[.float32](n * HIDDEN)
        ctx.enqueue_copy(w, w_host)
        weights.append(w)
    var a_d = ctx.enqueue_create_buffer[.bfloat16](m * HIDDEN)
    var a_host = ctx.enqueue_create_host_buffer[.bfloat16](m * HIDDEN)
    for i in range(m * HIDDEN):
        a_host[i] = random_float64(min=-1.0, max=1.0).cast[.bfloat16]()
    ctx.enqueue_copy(a_d, a_host)
    var c0 = ctx.enqueue_create_buffer[.float32](m * n)
    var c1 = ctx.enqueue_create_buffer[.float32](m * n)
    ctx.synchronize()
    var a = TileTensor(a_d, row_major(m, Idx[HIDDEN])).as_imm()
    var ct0 = TileTensor(c0, row_major(m, Idx[n]))
    var id = String("M=", m, "/N=", n, "/K=", HIDDEN, "/layers=", layers)

    def prod(c: DeviceContext[], i: Int) raises {imm}:
        var b = TileTensor(
            weights[i % layers], row_major(Idx[n], Idx[HIDDEN])
        ).as_imm()
        router_gate_mixed_gemv[DType.float32, n](ct0, a, b, m, n, HIDDEN, c)

    time_in_graph(ctx, bench, prod, label + "/prod", id, reps)
    comptime if CAND:

        def cand(c: DeviceContext[], i: Int) raises {imm}:
            candidate_mixed_gemv[n](c1, a_d, weights[i % layers], m, c)

        time_in_graph(ctx, bench, cand, label + "/cand", id, reps)
        _check(label, m, _count_differ[.float32, .uint32](ctx, c0, c1, m * n))
    ctx.synchronize()
    _ = weights^
    _ = a_d^
    _ = c0^
    _ = c1^


def bench_select(
    ctx: DeviceContext[], mut bench: Bench, m: Int, reps: Int
) raises:
    var s_host = ctx.enqueue_create_host_buffer[.float32](m * N_EXPERTS)
    var b_host = ctx.enqueue_create_host_buffer[.float32](N_EXPERTS)
    seed(11)
    randn(s_host.unsafe_ptr(), m * N_EXPERTS)
    for i in range(N_EXPERTS):
        b_host[i] = 0
    var s_d = ctx.enqueue_create_buffer[.float32](m * N_EXPERTS)
    var b_d = ctx.enqueue_create_buffer[.float32](N_EXPERTS)
    ctx.enqueue_copy(s_d, s_host)
    ctx.enqueue_copy(b_d, b_host)
    var idx = List[DeviceBuffer[.int32]]()
    var wts = List[DeviceBuffer[.float32]]()
    for _ in range(2):
        idx.append(ctx.enqueue_create_buffer[.int32](m * TOPK))
        wts.append(ctx.enqueue_create_buffer[.float32](m * TOPK))
    var scores = TileTensor[mut=False](s_d, row_major(m, Idx[N_EXPERTS]))
    var bias = TileTensor[mut=False](b_d, row_major(Idx[N_EXPERTS]))
    var i0 = TileTensor(idx[0], row_major(m, Idx[TOPK]))
    var w0 = TileTensor(wts[0], row_major(m, Idx[TOPK]))
    var i1 = TileTensor(idx[1], row_major(m, Idx[TOPK]))
    var w1 = TileTensor(wts[1], row_major(m, Idx[TOPK]))
    var id = String("M=", m, "/experts=", N_EXPERTS, "/topk=", TOPK)

    def prod(c: DeviceContext[], i: Int) raises {imm}:
        production_select(i0, w0, scores, bias, c)

    time_in_graph(ctx, bench, prod, "ml4_router_select/prod", id, reps)
    comptime if CAND:

        def cand(c: DeviceContext[], i: Int) raises {imm}:
            candidate_select(i1, w1, scores, bias, c)

        time_in_graph(ctx, bench, cand, "ml4_router_select/cand", id, reps)
        _check(
            "ml4_router_select",
            m,
            _count_differ[.int32, .int32](ctx, idx[0], idx[1], m * TOPK)
            + _count_differ[.float32, .uint32](ctx, wts[0], wts[1], m * TOPK),
        )
    ctx.synchronize()
    _ = s_d^
    _ = b_d^
    _ = idx^
    _ = wts^


def bench_lm_head(
    ctx: DeviceContext[], mut bench: Bench, r: Int, reps: Int
) raises:
    var w_d = ctx.enqueue_create_buffer[.bfloat16](VOCAB_SHARD * HIDDEN)
    var a_d = ctx.enqueue_create_buffer[.bfloat16](r * HIDDEN)
    var w_host = ctx.enqueue_create_host_buffer[.bfloat16](VOCAB_SHARD * HIDDEN)
    for i in range(VOCAB_SHARD * HIDDEN):
        w_host[i] = (
            Float32(Int(i * 2654435761 % 2001) - 1000).cast[.bfloat16]() * 1e-3
        )
    var a_host = ctx.enqueue_create_host_buffer[.bfloat16](r * HIDDEN)
    for i in range(r * HIDDEN):
        a_host[i] = random_float64(min=-1.0, max=1.0).cast[.bfloat16]()
    ctx.enqueue_copy(w_d, w_host)
    ctx.enqueue_copy(a_d, a_host)
    var c_d = ctx.enqueue_create_buffer[.bfloat16](r * VOCAB_SHARD)
    ctx.synchronize()
    var a = TileTensor(a_d, row_major(r, Idx[HIDDEN])).as_imm()
    var w = TileTensor(w_d, row_major(Idx[VOCAB_SHARD], Idx[HIDDEN])).as_imm()
    var c_t = TileTensor(c_d, row_major(r, Idx[VOCAB_SHARD]))
    var id = String("R=", r, "/N=", VOCAB_SHARD, "/K=", HIDDEN)

    def prod(c: DeviceContext[], i: Int) raises {imm}:
        matmul[transpose_b=True](c_t, a, w, c)

    time_in_graph(ctx, bench, prod, "ml4_drafter_lm_head/prod", id, reps)
    ctx.synchronize()
    _ = w_d^
    _ = a_d^
    _ = c_d^


def main() raises:
    var op = String(arg_parse("op", "all"))
    if (
        op != "all"
        and op != "gate"
        and op != "idx_weights"
        and op != "select"
        and op != "lm_head"
    ):
        raise Error(
            "unknown --op=",
            op,
            "; expected all, gate, idx_weights, select or lm_head",
        )
    var m = Int(arg_parse("M", 4))
    var r = Int(arg_parse("R", 1))
    var layers = Int(arg_parse("layers", 72))
    var reps = Int(arg_parse("reps", 200))
    var bench = Bench(BenchConfig(max_iters=1000))
    with DeviceContext() as ctx:
        if op == "all" or op == "gate":
            bench_mixed_gemv[N_EXPERTS](
                ctx, bench, m, layers, reps, "ml4_router_gate"
            )
        if op == "all" or op == "idx_weights":
            bench_mixed_gemv[IDX_HEADS](
                ctx, bench, m, layers, reps, "ml4_indexer_weights_gemv"
            )
        if op == "all" or op == "select":
            bench_select(ctx, bench, m, reps)
        if op == "all" or op == "lm_head":
            bench_lm_head(ctx, bench, r, reps)
    bench.dump_report()
