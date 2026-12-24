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
# Host wall time of the compressed-key indexer on one SoC at
# DeepSeek-V4.1-Flash shapes (32 index heads of 128, top 512): one step is
# its launches in model order (key store, query prep, score and select) on a
# cache whose earlier keys the host filled. Decode of one request at 2048,
# 16384 and 65536 cached tokens, and a 2048-row prefill chunk from 0, at
# ratio 1 and 2. Each shape runs 2 warm-up steps, then 10 timed ones, each
# synchronized; min and mean in microseconds, launch overheads included.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_csa_indexer.mojo.test

from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.indexer import (
    csa_index_key_store,
    csa_index_q_prepare,
    csa_index_score_topk,
)

comptime _PAGE = 128


def _fill[
    dtype: DType
](ctx: DeviceContext, count: Int, seed: Int, span: Int) raises -> DeviceBuffer[
    dtype
]:
    var host = ctx.enqueue_create_host_buffer[dtype](count)
    ctx.synchronize()
    var x = UInt64(seed) * 0x9E3779B97F4A7C15 + 1
    for i in range(count):
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        comptime if dtype == DType.int8:
            host[i] = Scalar[dtype](Int(x % 255) - 127)
        else:
            host[i] = Scalar[dtype](
                Float32(Int(x % UInt64(2 * span))) / Float32(span) - 1.0
            )
    var dev = ctx.enqueue_create_buffer[dtype](count)
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev^


def _u32(ctx: DeviceContext, values: List[Int]) raises -> DeviceBuffer[.uint32]:
    var host = ctx.enqueue_create_host_buffer[.uint32](len(values))
    ctx.synchronize()
    for i in range(len(values)):
        host[i] = UInt32(values[i])
    var dev = ctx.enqueue_create_buffer[.uint32](len(values))
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev^


def _bench[ratio: Int](ctx: DeviceContext, cache: Int, rows: Int) raises:
    var keys = (cache + rows) // ratio
    var pages = keys // _PAGE + 1
    var positions = cache + rows + 8
    var codes = _fill[.int8](ctx, pages * _PAGE * 128, 1, 127)
    var scales = _fill[.float16](ctx, pages * _PAGE, 2, 1000)
    var lut_v = List[Int]()
    for p in range(pages):
        lut_v.append(p)
    var lut = _u32(ctx, lut_v)
    var iro = _u32(ctx, [0, rows])
    var cl = _u32(ctx, [cache])
    var latent = _fill[.float16](ctx, rows * 512, 3, 1000)
    var wk = _fill[.float16](ctx, 128 * 512, 4, 1000)
    var norm = _fill[.float16](ctx, 128, 5, 1000)
    var freqs = _fill[.float32](ctx, positions * 64, 6, 1000)
    var q = _fill[.float16](ctx, rows * 4096, 7, 1000)
    var w = _fill[.float16](ctx, rows * 32, 8, 1000)
    var q_rot = ctx.enqueue_create_buffer[.float16](rows * 4096)
    var qs = ctx.enqueue_create_buffer[.float32](rows * 32)
    var sel = ctx.enqueue_create_buffer[.int32](rows * 512)
    ctx.synchronize()
    var best = Float64(1e30)
    var sum = Float64(0)
    for it in range(12):
        var t0 = perf_counter_ns()
        csa_index_key_store[ratio](
            ctx,
            latent.unsafe_ptr().as_unsafe_any_origin(),
            wk.unsafe_ptr().as_unsafe_any_origin(),
            norm.unsafe_ptr().as_unsafe_any_origin(),
            freqs.unsafe_ptr().as_unsafe_any_origin(),
            iro.unsafe_ptr().as_unsafe_any_origin(),
            cl.unsafe_ptr().as_unsafe_any_origin(),
            codes.unsafe_ptr().as_unsafe_any_origin(),
            scales.unsafe_ptr().as_unsafe_any_origin(),
            lut.unsafe_ptr().as_unsafe_any_origin(),
            1,
            pages,
            1,
            0,
            Float32(1e-20),
        )
        csa_index_q_prepare(
            ctx,
            q_rot.unsafe_ptr().as_unsafe_any_origin(),
            qs.unsafe_ptr().as_unsafe_any_origin(),
            q.unsafe_ptr().as_unsafe_any_origin(),
            w.unsafe_ptr().as_unsafe_any_origin(),
            freqs.unsafe_ptr().as_unsafe_any_origin(),
            iro.unsafe_ptr().as_unsafe_any_origin(),
            cl.unsafe_ptr().as_unsafe_any_origin(),
            1,
        )
        csa_index_score_topk[ratio](
            ctx,
            sel.unsafe_ptr().as_unsafe_any_origin(),
            q_rot.unsafe_ptr().as_unsafe_any_origin(),
            qs.unsafe_ptr().as_unsafe_any_origin(),
            codes.unsafe_ptr().as_unsafe_any_origin(),
            scales.unsafe_ptr().as_unsafe_any_origin(),
            lut.unsafe_ptr().as_unsafe_any_origin(),
            iro.unsafe_ptr().as_unsafe_any_origin(),
            cl.unsafe_ptr().as_unsafe_any_origin(),
            1,
            rows,
            rows,
            cache,
            pages,
            1,
            0,
        )
        ctx.synchronize()
        var us = Float64(perf_counter_ns() - t0) / 1000.0
        if it >= 2:
            best = min(best, us)
            sum += us
    print(
        "ratio",
        ratio,
        "cache",
        cache,
        "rows",
        rows,
        "keys",
        keys,
        "| min us",
        best,
        "mean us",
        sum / 10.0,
    )


def main() raises:
    with DeviceContext.qaic() as ctx:
        comptime for ratio in range(1, 3):
            _bench[ratio](ctx, 2047, 1)
            _bench[ratio](ctx, 16383, 1)
            _bench[ratio](ctx, 65535, 1)
            _bench[ratio](ctx, 0, 2048)
