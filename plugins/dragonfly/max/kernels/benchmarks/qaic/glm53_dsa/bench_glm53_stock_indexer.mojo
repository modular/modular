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
"""Wall-clock per-call time of the stock indexer ops of GLM-5.3-Flash.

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

from builtin_kernels.qaic.glm53.dsa_prefill import glm53_kpool_append
from builtin_kernels.qaic.glm53.indexer import (
    GLM53_INDEX_DIM,
    GLM53_INDEX_KPOOL,
    GLM53_INDEX_PAGE,
    GLM53_INDEX_ROW,
    glm53_kpool_seed_tail,
)

comptime RUNS: Int = 10
comptime MAX_ROWS: Int = 2048
"""New tokens of the longest prefill step."""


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
    var shape: String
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

    def __init__(
        out self, ctx: DeviceContext, batch: Int, rows: Int, context: Int
    ) raises:
        comptime D = GLM53_INDEX_DIM
        self.batch = batch
        self.rows = rows
        self.context = context
        self.total = batch * rows
        self.shape = String("b", batch, "_rows", rows, "_ctx", context)
        var seed = UInt32(20261222 + batch * 131 + rows * 7 + context)
        comptime KP = GLM53_INDEX_KPOOL
        self.max_pages = ceildiv(context, GLM53_INDEX_PAGE)
        var keys = batch * self.max_pages * GLM53_INDEX_PAGE
        self.k = _random_buffer[.float16](ctx, self.total * D, seed, -1, 1)
        self.gate = _random_buffer[.float16](ctx, self.total * D, seed, -2, 2)
        self.ape = _random_buffer[.float32](ctx, KP * D, seed, -0.5, 0.5)
        self.tail = _random_buffer[.float16](
            ctx, (batch + 1) * 2 * KP * D, seed, -1, 1
        )
        self.codes = ctx.enqueue_create_buffer[.uint8](keys * GLM53_INDEX_ROW)
        self.scales = ctx.enqueue_create_buffer[.float32](keys)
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
