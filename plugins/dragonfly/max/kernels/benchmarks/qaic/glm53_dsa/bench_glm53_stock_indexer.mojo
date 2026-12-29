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
"""Wall-clock per-call time of the stock indexer ops of GLM-5.3-Flash,
the sparse attention over their selection, and the whole layer.

Target: AI100 (aic100), on the launchers of the registered ops,
at the per-device shape of four devices.
A decode step has one new token for each sequence,
and a prefill step 128 or 2048 tokens of one sequence.
Each step ends at a context of `GLM53_DSA_CONTEXTS` tokens (comma separated).
A context is a multiple of 4 and at least 2048,
so that every step completes a pool.
The tail seed's steps end one token earlier, so that a pool is open,
and need a longer context than the step.
Decode steps also time the append one token earlier, where it stores nothing.
The caches hold one layer, so their pages are closer together than the model's.

`stock_*` rows time one op.
`ab_*` rows time two kernels in alternating windows of one run.
Each row is `RUNS` timed windows after an untimed one.
A window enqueues `launches` calls and synchronizes once.

```text
DSABENCH,<row>,<shape>,median_us=..,mean_us=..,min_us=..,max_us=..,n=..,launches=..
```
"""

from std.math import ceildiv, max, min
from std.os import getenv
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import DeviceContext as _QaicDeviceContext

from builtin_kernels.qaic.glm53.absorb import glm53_absorb_rows
from builtin_kernels.qaic.glm53.dsa_prefill import glm53_kpool_append
from builtin_kernels.qaic.glm53.indexer import (
    GLM53_INDEX_DIM,
    GLM53_INDEX_HEADS,
    GLM53_INDEX_KPOOL,
    GLM53_INDEX_PAGE,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_ROW,
    GLM53_INDEX_SELECTION_WIDTH,
    glm53_index_mnp,
    glm53_index_score_topk_fp8,
    glm53_index_scores,
    glm53_index_scores_fp8,
    glm53_kpool_expand_topk,
    glm53_kpool_seed_tail,
)
from builtin_kernels.qaic.glm53.mla import (
    GLM53_MLA_LATENT_DIM,
    GLM53_MLA_PAGE,
)
from builtin_kernels.qaic.glm53.stock_mla import (
    GLM53_MLA_STOCK_ROPE_DIM,
    glm53_mla_sparse_stock,
)
from builtin_kernels.qaic.quantize_fp8 import quantize_fp8_rows

comptime RUNS: Int = 10
comptime MAX_ROWS: Int = 2048
"""New tokens of the longest prefill step."""
comptime MLA_HEADS: Int = 16
"""MLA heads of one of four devices (64 / 4)."""
comptime MLA_QK: Int = 256
comptime MLA_V: Int = 256


def _report(row: String, shape: String, times_us: List[Float64], launches: Int):
    var total = Float64(0)
    var low = times_us[0]
    var high = times_us[0]
    for t in times_us:
        total += t
        low = min(low, t)
        high = max(high, t)
    var sorted_us = times_us.copy()
    sort(sorted_us)
    var mid = len(sorted_us) // 2
    var median = sorted_us[mid]
    if len(sorted_us) % 2 == 0:
        median = (sorted_us[mid - 1] + median) / 2
    print(
        "DSABENCH,",
        row,
        ",",
        shape,
        ",median_us=",
        median,
        ",mean_us=",
        total / Float64(len(times_us)),
        ",min_us=",
        low,
        ",max_us=",
        high,
        ",n=",
        len(times_us),
        ",launches=",
        launches,
        sep="",
    )


def _random_buffer[
    dtype: DType
](
    ctx: DeviceContext,
    count: Int,
    mut seed: UInt32,
    low: Float32,
    high: Float32,
) raises -> DeviceBuffer[dtype]:
    """A device buffer of `count` values drawn from `[low, high]`."""
    var host = ctx.enqueue_create_host_buffer[dtype](count)
    ctx.synchronize()
    for i in range(count):
        seed = seed * 1103515245 + 12345
        var unit = Float32(Int(seed >> 8) % 1000001) * 1e-6
        host[i] = (low + (high - low) * unit).cast[dtype]()
    var device = ctx.enqueue_create_buffer[dtype](count)
    ctx.enqueue_copy(device, host)
    ctx.synchronize()
    return device^


def _index_buffer(
    ctx: DeviceContext, values: ImmSpan[Int, _]
) raises -> DeviceBuffer[.uint32]:
    var host = ctx.enqueue_create_host_buffer[.uint32](len(values))
    ctx.synchronize()
    for i, value in enumerate(values):
        host[i] = UInt32(value)
    var device = ctx.enqueue_create_buffer[.uint32](len(values))
    ctx.enqueue_copy(device, host)
    ctx.synchronize()
    return device^


struct StockStep:
    """The operands of one step: `batch` sequences of `rows` new tokens each,
    which end at `context` tokens."""

    var batch: Int
    var rows: Int
    var context: Int
    var total: Int
    var max_pages: Int
    var mnp: Int
    var shape: String
    # The queries of the scorer.
    var q: DeviceBuffer[.float16]
    var q_codes: DeviceBuffer[.uint8]
    var q_scales: DeviceBuffer[.uint8]
    # The key pool and its tail ring.
    var k: DeviceBuffer[.float16]
    var gate: DeviceBuffer[.float16]
    var ape: DeviceBuffer[.float32]
    var tail: DeviceBuffer[.float16]
    var codes: DeviceBuffer[.uint8]
    var scales: DeviceBuffer[.float32]
    var row_offsets: DeviceBuffer[.uint32]
    var cache_lengths: DeviceBuffer[.uint32]
    var lut: DeviceBuffer[.uint32]
    var slots: DeviceBuffer[.uint32]
    # The scorer, with int8 keys for the fused layers' kernel.
    var qs: DeviceBuffer[.float32]
    var int8_codes: DeviceBuffer[.int8]
    var int8_scales: DeviceBuffer[.float16]
    var scores: DeviceBuffer[.float32]
    var pool_ids: DeviceBuffer[.int32]
    var selection: DeviceBuffer[.int32]
    # The sparse attention.
    var mla_q: DeviceBuffer[.float16]
    var kv: DeviceBuffer[.float16]
    var gamma: DeviceBuffer[.float16]
    var freqs: DeviceBuffer[.float16]
    var w_uk: DeviceBuffer[.float16]
    var w_uv: DeviceBuffer[.float16]
    var latent_cache: DeviceBuffer[.float16]
    var latent: DeviceBuffer[.float16]
    var attended: DeviceBuffer[.float16]
    var output: DeviceBuffer[.float16]

    def __init__(
        out self, ctx: DeviceContext, batch: Int, rows: Int, context: Int
    ) raises:
        comptime H = GLM53_INDEX_HEADS
        comptime D = GLM53_INDEX_DIM
        self.batch = batch
        self.rows = rows
        self.context = context
        self.total = batch * rows
        self.shape = String("b", batch, "_rows", rows, "_ctx", context)
        var seed = UInt32(20261222 + batch * 131 + rows * 7 + context)
        self.q = _random_buffer[.float16](ctx, self.total * H * D, seed, -1, 1)
        # E4M3 codes below 0x40 are values below 2, so no score overflows.
        self.q_codes = _random_buffer[.uint8](
            ctx, self.total * H * D, seed, 0, 64
        )
        self.q_scales = ctx.enqueue_create_buffer[.uint8](self.total * H)

        comptime KP = GLM53_INDEX_KPOOL
        self.max_pages = ceildiv(context, GLM53_INDEX_PAGE)
        var keys = batch * self.max_pages * GLM53_INDEX_PAGE
        self.k = _random_buffer[.float16](ctx, self.total * D, seed, -1, 1)
        self.gate = _random_buffer[.float16](ctx, self.total * D, seed, -2, 2)
        self.ape = _random_buffer[.float32](ctx, KP * D, seed, -0.5, 0.5)
        self.tail = _random_buffer[.float16](
            ctx, (batch + 1) * 2 * KP * D, seed, -1, 1
        )
        self.codes = _random_buffer[.uint8](
            ctx, keys * GLM53_INDEX_ROW, seed, 0, 64
        )
        self.scales = _random_buffer[.float32](ctx, keys, seed, 0.005, 0.02)
        var offsets = List[Int]()
        var lengths = List[Int]()
        var slots = List[Int]()
        var table = List[Int]()
        for b in range(batch + 1):
            offsets.append(b * rows)
        for b in range(batch):
            lengths.append(context - rows)
            slots.append((b * 5 + 3) % (batch + 1))
            # The pages alternate between the sequences, last page first.
            for i in range(self.max_pages):
                table.append((self.max_pages - 1 - i) * batch + b)
        self.row_offsets = _index_buffer(ctx, offsets)
        self.cache_lengths = _index_buffer(ctx, lengths)
        self.lut = _index_buffer(ctx, table)
        self.slots = _index_buffer(ctx, slots)

        self.mnp = glm53_index_mnp(context // KP)
        self.qs = _random_buffer[.float32](ctx, self.total * H, seed, -0.2, 0.2)
        self.int8_codes = _random_buffer[.int8](
            ctx, keys * GLM53_INDEX_ROW, seed, -127, 128
        )
        self.int8_scales = _random_buffer[.float16](
            ctx, keys, seed, 0.005, 0.02
        )
        self.scores = ctx.enqueue_create_buffer[.float32](self.total * self.mnp)
        self.pool_ids = ctx.enqueue_create_buffer[.int32](
            self.total * GLM53_INDEX_POOL_TOPK
        )
        self.selection = ctx.enqueue_create_buffer[.int32](
            self.total * GLM53_INDEX_SELECTION_WIDTH
        )

        comptime L = GLM53_MLA_LATENT_DIM
        comptime R = GLM53_MLA_STOCK_ROPE_DIM
        self.mla_q = _random_buffer[.float16](
            ctx, self.total * MLA_HEADS * (MLA_QK + R), seed, -1, 1
        )
        self.kv = _random_buffer[.float16](
            ctx, self.total * (L + R), seed, -2, 2
        )
        self.gamma = _random_buffer[.float16](ctx, L, seed, 0.5, 1.5)
        self.freqs = _random_buffer[.float16](
            ctx, (context + 1) * R, seed, -1, 1
        )
        self.w_uk = _random_buffer[.float16](
            ctx, MLA_HEADS * L * MLA_QK, seed, -0.1, 0.1
        )
        self.w_uv = _random_buffer[.float16](
            ctx, MLA_HEADS * MLA_V * L, seed, -0.1, 0.1
        )
        self.latent_cache = _random_buffer[.float16](
            ctx,
            batch * self.max_pages * GLM53_MLA_PAGE * (L + R),
            seed,
            -1,
            1,
        )
        self.latent = ctx.enqueue_create_buffer[.float16](
            self.total * MLA_HEADS * (L + R)
        )
        self.attended = _random_buffer[.float16](
            ctx, self.total * MLA_HEADS * L, seed, -1, 1
        )
        self.output = ctx.enqueue_create_buffer[.float16](
            self.total * MLA_HEADS * MLA_V
        )

    def quantize(mut self, ctx: DeviceContext) raises:
        quantize_fp8_rows(
            ctx,
            self.q.unsafe_ptr(),
            self.q_codes.unsafe_ptr(),
            self.q_scales.unsafe_ptr(),
            self.total * GLM53_INDEX_HEADS,
            self.total * GLM53_INDEX_HEADS,
        )

    def append(mut self, ctx: DeviceContext) raises:
        # SAFETY: the step owns every buffer, sized for its rows and pages,
        # and `_window` synchronizes before it returns.
        glm53_kpool_append(
            ctx,
            self.k.unsafe_ptr(),
            self.gate.unsafe_ptr(),
            self.ape.unsafe_ptr(),
            self.tail.unsafe_ptr(),
            self.slots.unsafe_ptr(),
            self.cache_lengths.unsafe_ptr(),
            self.row_offsets.unsafe_ptr(),
            self.codes.unsafe_ptr(),
            self.scales.unsafe_ptr(),
            self.lut.unsafe_ptr(),
            self.lut.unsafe_ptr(),
            scale_ub=1200,
            batch=self.batch,
            max_pages=self.max_pages,
            scales_max_pages=self.max_pages,
            num_layers=1,
            layer_idx=0,
            num_pages=self.batch * self.max_pages,
            scales_num_pages=self.batch * self.max_pages,
        )

    def seed_tail(mut self, ctx: DeviceContext) raises:
        # SAFETY: as in `append`.
        glm53_kpool_seed_tail(
            ctx,
            self.tail.unsafe_ptr(),
            self.k.unsafe_ptr(),
            self.gate.unsafe_ptr(),
            self.row_offsets.unsafe_ptr(),
            self.cache_lengths.unsafe_ptr(),
            self.slots.unsafe_ptr(),
            self.batch,
        )

    def score_topk(mut self, ctx: DeviceContext) raises:
        glm53_index_score_topk_fp8(
            ctx,
            self.pool_ids.unsafe_ptr().as_unsafe_any_origin(),
            self.q_codes.unsafe_ptr().as_unsafe_any_origin(),
            self.qs.unsafe_ptr().as_unsafe_any_origin(),
            self.codes.unsafe_ptr().as_unsafe_any_origin(),
            self.scales.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            batch=self.batch,
            total_q=self.total,
            max_seqlen_q=self.rows,
            max_cache_length=self.context - self.rows,
            max_pages=self.max_pages,
            scales_max_pages=self.max_pages,
            num_layers=1,
            layer_idx=0,
        )

    def expand(mut self, ctx: DeviceContext) raises:
        glm53_kpool_expand_topk(
            ctx,
            self.selection.unsafe_ptr().as_unsafe_any_origin(),
            self.pool_ids.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.batch,
            self.total,
        )

    def scores_int8[N: Int](mut self, ctx: DeviceContext) raises:
        glm53_index_scores[N](
            ctx,
            self.scores.unsafe_ptr().as_unsafe_any_origin(),
            self.mnp,
            self.q.unsafe_ptr().as_unsafe_any_origin(),
            self.qs.unsafe_ptr().as_unsafe_any_origin(),
            self.int8_codes.unsafe_ptr().as_unsafe_any_origin(),
            self.int8_scales.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            batch=self.batch,
            max_seqlen_q=self.rows,
            max_pages=self.max_pages,
            num_layers=1,
            layer_idx=0,
            max_pools=self.context // GLM53_INDEX_KPOOL,
        )

    def scores_e4m3[N: Int](mut self, ctx: DeviceContext) raises:
        glm53_index_scores_fp8[N](
            ctx,
            self.scores.unsafe_ptr().as_unsafe_any_origin(),
            self.mnp,
            self.q_codes.unsafe_ptr().as_unsafe_any_origin(),
            self.qs.unsafe_ptr().as_unsafe_any_origin(),
            self.codes.unsafe_ptr().as_unsafe_any_origin(),
            self.scales.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            batch=self.batch,
            max_seqlen_q=self.rows,
            max_pages=self.max_pages,
            scales_max_pages=self.max_pages,
            num_layers=1,
            layer_idx=0,
            max_pools=self.context // GLM53_INDEX_KPOOL,
        )

    def sparse_mla(mut self, ctx: DeviceContext) raises:
        glm53_mla_sparse_stock[MLA_HEADS](
            ctx,
            output=self.output.unsafe_ptr().as_unsafe_any_origin(),
            q=self.mla_q.unsafe_ptr().as_unsafe_any_origin(),
            kv=self.kv.unsafe_ptr().as_unsafe_any_origin(),
            row_offsets=self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            freqs=self.freqs.unsafe_ptr().as_unsafe_any_origin(),
            gamma=self.gamma.unsafe_ptr().as_unsafe_any_origin(),
            w_uk=self.w_uk.unsafe_ptr().as_unsafe_any_origin(),
            w_uv=self.w_uv.unsafe_ptr().as_unsafe_any_origin(),
            kv_blocks=self.latent_cache.unsafe_ptr().as_unsafe_any_origin(),
            cache_lengths=self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            lookup_table=self.lut.unsafe_ptr().as_unsafe_any_origin(),
            selection=self.selection.unsafe_ptr().as_unsafe_any_origin(),
            max_pages_per_seq=self.max_pages,
            num_layers=1,
            layer_idx=0,
            batch=self.batch,
            total_rows=self.total,
            qk=MLA_QK,
            v=MLA_V,
            scale=0.0625,
            epsilon=1e-6,
        )

    def layer(mut self, ctx: DeviceContext) raises:
        """The six ops back to back, in the order of the layer."""
        self.quantize(ctx)
        self.append(ctx)
        self.seed_tail(ctx)
        self.score_topk(ctx)
        self.expand(ctx)
        self.sparse_mla(ctx)

    def absorb[hmx_min_rows: Int](mut self, ctx: DeviceContext) raises:
        """The two weight products of the sparse attention,
        on HMX from `hmx_min_rows` rows."""
        comptime L = GLM53_MLA_LATENT_DIM
        comptime R = GLM53_MLA_STOCK_ROPE_DIM
        glm53_absorb_rows[x_pad=R, out_pad=R, hmx_min_rows=hmx_min_rows](
            ctx,
            self.mla_q.unsafe_ptr(),
            self.w_uk.unsafe_ptr(),
            self.latent.unsafe_ptr(),
            self.total,
            MLA_HEADS,
            MLA_QK,
            L,
        )
        glm53_absorb_rows[hmx_min_rows=hmx_min_rows](
            ctx,
            self.attended.unsafe_ptr(),
            self.w_uv.unsafe_ptr(),
            self.output.unsafe_ptr(),
            self.total,
            MLA_HEADS,
            L,
            MLA_V,
        )


comptime _Launch = def(mut StockStep, DeviceContext) raises thin -> None


def _window[
    launch: _Launch
](mut step: StockStep, ctx: DeviceContext, launches: Int) raises -> Float64:
    """The time of one launch in microseconds, over a window of `launches`."""
    var start = perf_counter_ns()
    for _ in range(launches):
        launch(step, ctx)
    ctx.synchronize()
    var end = perf_counter_ns()
    return Float64(end - start) / (Float64(launches) * 1000.0)


def _time[
    launch: _Launch
](row: String, mut step: StockStep, ctx: DeviceContext, launches: Int) raises:
    var times_us = List[Float64]()
    for run in range(RUNS + 1):
        var us = _window[launch](step, ctx, launches)
        if run > 0:
            times_us.append(us)
    _report(row, step.shape, times_us, launches)


def _ab[
    a: _Launch, b: _Launch
](
    row_a: String,
    row_b: String,
    mut step: StockStep,
    ctx: DeviceContext,
    launches: Int,
) raises:
    var a_us = List[Float64]()
    var b_us = List[Float64]()
    for run in range(RUNS + 1):
        var a_time = _window[a](step, ctx, launches)
        var b_time = _window[b](step, ctx, launches)
        if run > 0:
            a_us.append(a_time)
            b_us.append(b_time)
    _report(row_a, step.shape, a_us, launches)
    _report(row_b, step.shape, b_us, launches)


def _bench_step(ctx: DeviceContext, batch: Int, rows: Int, context: Int) raises:
    var step = StockStep(ctx, batch, rows, context)
    var launches = 10 if rows == 1 else 2
    _time[StockStep.append]("stock_append", step, ctx, launches)
    if context > rows:
        # The seed copies only the tokens of an open pool.
        var open_step = StockStep(ctx, batch, rows, context - 1)
        if rows == 1:
            # No pool closes, but the model still launches the append.
            _time[StockStep.append]("stock_append", open_step, ctx, launches)
        _time[StockStep.seed_tail]("stock_seed_tail", open_step, ctx, launches)
    _time[StockStep.score_topk]("stock_score_topk", step, ctx, launches)
    _time[StockStep.expand]("stock_expand_topk", step, ctx, launches)
    # The scorer's unit width follows the rows, as in the op.
    if rows >= 16:
        _ab[StockStep.scores_int8[512], StockStep.scores_e4m3[512]](
            "ab_scores_int8", "ab_scores_e4m3", step, ctx, launches
        )
    else:
        _ab[StockStep.scores_int8[32], StockStep.scores_e4m3[32]](
            "ab_scores_int8", "ab_scores_e4m3", step, ctx, launches
        )
    _time[StockStep.sparse_mla]("stock_sparse_mla", step, ctx, launches)
    _time[StockStep.layer]("stock_layer", step, ctx, launches)


def _bench_absorb(ctx: DeviceContext) raises:
    """Both paths of the weight products around the row count that switches
    between them."""
    for rows in [8, 16, 24, 32, 64, 128, 2048]:
        var step = StockStep(ctx, 1, rows, 4096)
        _ab[StockStep.absorb[1 << 30], StockStep.absorb[1]](
            "ab_absorb_hvx", "ab_absorb_hmx", step, ctx, 2
        )


def main() raises:
    var contexts = List[Int]()
    for part in getenv("GLM53_DSA_CONTEXTS", "4096,16384,65536").split(","):
        var context = Int(String(part))
        if context < MAX_ROWS or context % GLM53_INDEX_KPOOL != 0:
            raise Error(
                t"GLM53_DSA_CONTEXTS: a context must be a multiple of"
                t" {GLM53_INDEX_KPOOL} and at least {MAX_ROWS}, got {context}"
            )
        contexts.append(context)
    with DeviceContext.qaic() as ctx:
        for context in contexts:
            _bench_step(ctx, 1, 1, context)
            _bench_step(ctx, 8, 1, context)
            _bench_step(ctx, 1, 128, context)
            _bench_step(ctx, 1, MAX_ROWS, context)
        _bench_absorb(ctx)
