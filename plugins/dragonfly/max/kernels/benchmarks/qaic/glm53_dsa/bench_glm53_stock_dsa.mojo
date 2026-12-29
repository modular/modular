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
"""Wall-clock per-call time of the stock FP8 quantize of GLM-5.3-Flash.

Target: AI100 (aic100), on the launcher of the registered op,
at the per-device shape of four devices.
A decode step has one new token for each sequence,
and a prefill step 128 or 2048 tokens of one sequence.

Each row is `RUNS` timed windows after an untimed one.
A window enqueues `launches` calls and synchronizes once.

```text
DSABENCH,<row>,<shape>,median_us=..,mean_us=..,min_us=..,max_us=..,n=..,launches=..
```
"""

from std.math import max, min
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import DeviceContext as _QaicDeviceContext

from builtin_kernels.qaic.glm53.indexer import (
    GLM53_INDEX_DIM,
    GLM53_INDEX_HEADS,
)
from builtin_kernels.qaic.quantize_fp8 import quantize_fp8_rows

comptime RUNS: Int = 10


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


struct StockStep:
    """The operands of one step: `batch` sequences of `rows` new tokens each."""

    var total: Int
    var shape: String
    var q: DeviceBuffer[.float16]
    var q_codes: DeviceBuffer[.uint8]
    var q_scales: DeviceBuffer[.uint8]

    def __init__(out self, ctx: DeviceContext, batch: Int, rows: Int) raises:
        comptime H = GLM53_INDEX_HEADS
        comptime D = GLM53_INDEX_DIM
        self.total = batch * rows
        self.shape = String("b", batch, "_rows", rows)
        var seed = UInt32(20261222 + batch * 131 + rows * 7)
        self.q = _random_buffer[.float16](ctx, self.total * H * D, seed, -1, 1)
        self.q_codes = ctx.enqueue_create_buffer[.uint8](self.total * H * D)
        self.q_scales = ctx.enqueue_create_buffer[.uint8](self.total * H)

    def quantize(mut self, ctx: DeviceContext) raises:
        quantize_fp8_rows(
            ctx,
            self.q.unsafe_ptr(),
            self.q_codes.unsafe_ptr(),
            self.q_scales.unsafe_ptr(),
            self.total * GLM53_INDEX_HEADS,
            self.total * GLM53_INDEX_HEADS,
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


def _bench_step(ctx: DeviceContext, batch: Int, rows: Int) raises:
    var step = StockStep(ctx, batch, rows)
    var launches = 10 if rows == 1 else 2
    _time[StockStep.quantize]("stock_quantize", step, ctx, launches)


def main() raises:
    with DeviceContext.qaic() as ctx:
        _bench_step(ctx, 1, 1)
        _bench_step(ctx, 8, 1)
        _bench_step(ctx, 1, 128)
        _bench_step(ctx, 1, 2048)
