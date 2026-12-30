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
# Host wall time of the gated KV compressor (`compress_store`) on one SoC at
# DeepSeek-V4.1-Flash shapes: decode steps of 1, 8 and 64 requests (one row
# each, at an odd position, so ratio 2 reads its carried mate) and prefill
# chunks of 2048 and 8192 rows from position 0, at ratio 1 and 2. Each shape
# runs 2 warm-up launches, then 10 timed ones, each synchronized; min and
# mean in microseconds, launch overhead included.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_csa_compress_store.mojo.test

from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.qsa.compress_store import compress_store

comptime _PAGE = 128
comptime _RING = 2


def _fill[
    dtype: DType
](ctx: DeviceContext, count: Int, seed: Int) raises -> DeviceBuffer[dtype]:
    var host = ctx.enqueue_create_host_buffer[dtype](count)
    ctx.synchronize()
    var x = UInt64(seed) * 0x9E3779B97F4A7C15 + 1
    for i in range(count):
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        host[i] = Scalar[dtype](Float32(Int(x % 2000)) / 1000.0 - 1.0)
    var dev = ctx.enqueue_create_buffer[dtype](count)
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev^


def _bench[
    ratio: Int
](ctx: DeviceContext, batch: Int, rows: Int, start: Int) raises:
    var total = batch * rows
    var positions = start + rows + 8
    var pages = (positions // ratio) // _PAGE + 1
    var raw = _fill[.float16](ctx, total * 512 * ratio, 1)
    var latent = ctx.enqueue_create_buffer[.float16](total * 512)
    var weight = _fill[.float16](ctx, 512, 2)
    var freqs = _fill[.float32](ctx, positions * 64, 3)
    var comp = ctx.enqueue_create_buffer[.float16](batch * pages * _PAGE * 512)
    var state = _fill[.float16](ctx, batch * _RING * 1024, 4)
    var off_h = ctx.enqueue_create_host_buffer[.uint32](batch + 1)
    var cl_h = ctx.enqueue_create_host_buffer[.uint32](batch)
    var lut_h = ctx.enqueue_create_host_buffer[.uint32](batch * pages)
    var slut_h = ctx.enqueue_create_host_buffer[.uint32](batch)
    ctx.synchronize()
    for b in range(batch + 1):
        off_h[b] = UInt32(b * rows)
    for b in range(batch):
        cl_h[b] = UInt32(start)
        slut_h[b] = UInt32(b)
        for p in range(pages):
            lut_h[b * pages + p] = UInt32(b * pages + p)
    var off = ctx.enqueue_create_buffer[.uint32](batch + 1)
    var cl = ctx.enqueue_create_buffer[.uint32](batch)
    var lut = ctx.enqueue_create_buffer[.uint32](batch * pages)
    var slut = ctx.enqueue_create_buffer[.uint32](batch)
    ctx.enqueue_copy(off, off_h)
    ctx.enqueue_copy(cl, cl_h)
    ctx.enqueue_copy(lut, lut_h)
    ctx.enqueue_copy(slut, slut_h)
    ctx.synchronize()
    var best = Float64(1e30)
    var sum = Float64(0)
    for it in range(12):
        var t0 = perf_counter_ns()
        compress_store[ratio](
            ctx,
            latent.unsafe_ptr().as_unsafe_any_origin(),
            raw.unsafe_ptr().as_unsafe_any_origin(),
            off.unsafe_ptr().as_unsafe_any_origin(),
            cl.unsafe_ptr().as_unsafe_any_origin(),
            weight.unsafe_ptr().as_unsafe_any_origin(),
            freqs.unsafe_ptr().as_unsafe_any_origin(),
            comp.unsafe_ptr().as_unsafe_any_origin(),
            lut.unsafe_ptr().as_unsafe_any_origin(),
            pages,
            _PAGE,
            1,
            state.unsafe_ptr().as_unsafe_any_origin(),
            slut.unsafe_ptr().as_unsafe_any_origin(),
            1,
            1,
            _RING,
            0,
            batch,
            Float32(1e-20),
        )
        ctx.synchronize()
        var us = Float64(perf_counter_ns() - t0) / 1000.0
        if it >= 2:
            best = min(best, us)
            sum += us
    print(
        "ratio",
        ratio,
        "batch",
        batch,
        "rows",
        rows,
        "start",
        start,
        "| min us",
        best,
        "mean us",
        sum / 10.0,
    )


def main() raises:
    with DeviceContext.qaic() as ctx:
        comptime for ratio in range(1, 3):
            _bench[ratio](ctx, 1, 1, 4097)
            _bench[ratio](ctx, 8, 1, 4097)
            _bench[ratio](ctx, 64, 1, 4097)
            _bench[ratio](ctx, 1, 2048, 0)
            _bench[ratio](ctx, 1, 8192, 0)
