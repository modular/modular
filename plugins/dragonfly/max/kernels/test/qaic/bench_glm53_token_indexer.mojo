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
# Device time of the token-level DSA indexer (`kpool` 1) on one SoC at the
# GLM 744B per-device shapes (32 index heads of 128, top 2048): a decode step
# of one request at each context of GLM53_BENCH_CONTEXTS (default 2048,
# 16384, 131072, 524288, 1048576 keys) and a prefill chunk of
# GLM53_BENCH_PREFILL_ROWS rows (default 2048) after GLM53_BENCH_PREFILL_CACHE
# cached tokens (default 16384).
#
# A step is the indexer's launches in model order, the key store then the
# scorer, the select and (past 524288 keys) the merge, on a cache whose keys
# the host filled; each shape runs GLM53_BENCH_WARMUP (default 2) steps, then
# GLM53_BENCH_ITERS (default 10) timed ones. With GLM53_BENCH_PROFILE_DIR set,
# the timed steps run under the QAIC JIT profiler, whose device trace gives
# each launch's device time; the host wall time of each step is printed too.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_glm53_token_indexer.mojo.test

from std.math import ceildiv
from std.os import getenv
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host._qaic_profiling import (
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
    qaic_start_profiling,
    qaic_stop_profiling,
)

from builtin_kernels.qaic.glm53.indexer import (
    GLM53_INDEX_DIM,
    GLM53_INDEX_HEADS,
    GLM53_INDEX_PAGE,
    GLM53_INDEX_ROPE_DIM,
    GLM53_INDEX_TOKEN_SEL_MAXC,
    GLM53_INDEX_TOPK,
    glm53_index_rope_store,
    glm53_index_score_topk,
)
from builtin_kernels.qaic.glm53.mla import GLM53_MLA_PAGE


struct _Rng:
    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed * 0x9E3779B97F4A7C15 + 1

    def next(mut self) -> UInt64:
        self.state ^= self.state << 13
        self.state ^= self.state >> 7
        self.state ^= self.state << 17
        return self.state

    def unit(mut self) -> Float32:
        """Uniform in [-1, 1)."""
        return Float32(Int(self.next() >> 40)) / Float32(1 << 23) - 1.0


def _device[
    dtype: DType
](
    ctx: DeviceContext, host: ImmPointer[Scalar[dtype], _], n: Int
) raises -> DeviceBuffer[dtype]:
    var buf = ctx.enqueue_create_buffer[dtype](max(n, 1))
    ctx.enqueue_copy(buf, host)
    ctx.synchronize()
    return buf^


def _ints(text: String) raises -> List[Int]:
    var out = List[Int]()
    for part in text.split(","):
        out.append(Int(String(part)))
    return out^


def _bench_shape[
    rope_dim: Int = GLM53_INDEX_ROPE_DIM
](
    ctx: DeviceContext,
    name: String,
    cache_length: Int,
    rows: Int,
    warmup: Int,
    iters: Int,
    profile_dir: String,
) raises:
    """One request: `rows` new tokens after `cache_length` cached ones."""
    comptime H = GLM53_INDEX_HEADS
    comptime D = GLM53_INDEX_DIM
    var keys = cache_length + rows
    var pages = ceildiv(keys, GLM53_INDEX_PAGE)
    var mla_pages = ceildiv(keys, GLM53_MLA_PAGE)
    var rng = _Rng(UInt64(keys))

    var codes = List(length=pages * GLM53_INDEX_PAGE * D, fill=Int8(0))
    for i in range(pages * GLM53_INDEX_PAGE * D):
        codes[i] = Int8(Int(rng.next() % 255) - 127)
    var scales = List(length=pages * GLM53_INDEX_PAGE, fill=Float16(0))
    for i in range(pages * GLM53_INDEX_PAGE):
        scales[i] = Float16(0.01 + 0.005 * rng.unit())
    var q = List(length=rows * H * D, fill=Float16(0))
    for i in range(rows * H * D):
        q[i] = Float16(5.7 * rng.unit())
    var k = List(length=rows * D, fill=Float16(0))
    for i in range(rows * D):
        k[i] = Float16(1.4 * rng.unit())
    var qs = List(length=rows * H, fill=Float32(0))
    for i in range(rows * H):
        qs[i] = 0.04 * rng.unit()
    var freqs = List(length=keys * GLM53_INDEX_ROPE_DIM, fill=Float16(0))
    for i in range(keys * GLM53_INDEX_ROPE_DIM):
        freqs[i] = Float16(rng.unit())
    # Both page tables shuffled, the MLA one apart from the index-K one.
    var lut = List(length=pages, fill_with=lambda (i: Int) -> UInt32: UInt32(i))
    var mla_lut = List(
        length=mla_pages, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
    )
    for i in range(pages - 1, 0, -1):
        var j = Int(rng.next() % UInt64(i + 1))
        var t = lut[i]
        lut[i] = lut[j]
        lut[j] = t
    for i in range(mla_pages - 1, 0, -1):
        var j = Int(rng.next() % UInt64(i + 1))
        var t = mla_lut[i]
        mla_lut[i] = mla_lut[j]
        mla_lut[j] = t
    var iro: List[UInt32] = [0, UInt32(rows)]
    var cl: List[UInt32] = [UInt32(cache_length)]

    var codes_d = _device[DType.int8](
        ctx, codes.unsafe_ptr(), pages * GLM53_INDEX_PAGE * D
    )
    var scales_d = _device[DType.float16](
        ctx, scales.unsafe_ptr(), pages * GLM53_INDEX_PAGE
    )
    var q_d = _device[DType.float16](ctx, q.unsafe_ptr(), rows * H * D)
    var k_d = _device[DType.float16](ctx, k.unsafe_ptr(), rows * D)
    var qs_d = _device[DType.float32](ctx, qs.unsafe_ptr(), rows * H)
    var freqs_d = _device[DType.float16](
        ctx, freqs.unsafe_ptr(), keys * GLM53_INDEX_ROPE_DIM
    )
    var lut_d = _device[DType.uint32](ctx, lut.unsafe_ptr(), pages)
    var mla_lut_d = _device[DType.uint32](ctx, mla_lut.unsafe_ptr(), mla_pages)
    var iro_d = _device[DType.uint32](ctx, iro.unsafe_ptr(), 2)
    var cl_d = _device[DType.uint32](ctx, cl.unsafe_ptr(), 1)
    var sel_d = ctx.enqueue_create_buffer[DType.int32](rows * GLM53_INDEX_TOPK)

    def step() raises {
        mut q_d,
        mut k_d,
        mut freqs_d,
        mut iro_d,
        mut cl_d,
        mut codes_d,
        mut scales_d,
        mut lut_d,
        mut qs_d,
        mut mla_lut_d,
        mut sel_d,
        imm,
    }:
        glm53_index_rope_store[rope_dim](
            ctx,
            q_d.unsafe_ptr().as_unsafe_any_origin(),
            k_d.unsafe_ptr().as_unsafe_any_origin(),
            freqs_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            codes_d.unsafe_ptr().as_unsafe_any_origin(),
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            1,
            rows,
            pages,
            1,
            0,
        )
        glm53_index_score_topk[GLM53_INDEX_TOKEN_SEL_MAXC, 1](
            ctx,
            sel_d.unsafe_ptr().as_unsafe_any_origin(),
            q_d.unsafe_ptr().as_unsafe_any_origin(),
            qs_d.unsafe_ptr().as_unsafe_any_origin(),
            codes_d.unsafe_ptr().as_unsafe_any_origin(),
            scales_d.unsafe_ptr().as_unsafe_any_origin(),
            lut_d.unsafe_ptr().as_unsafe_any_origin(),
            iro_d.unsafe_ptr().as_unsafe_any_origin(),
            cl_d.unsafe_ptr().as_unsafe_any_origin(),
            1,
            rows,
            rows,
            cache_length,
            pages,
            1,
            0,
            mla_lut=mla_lut_d.unsafe_ptr().as_unsafe_any_origin(),
            mla_lut_stride=mla_pages,
            mla_blocks=mla_pages,
        )
        ctx.synchronize()

    for _ in range(warmup):
        step()
    if profile_dir:
        qaic_start_profiling(
            ctx,
            profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
            file_name_prefix=name,
            profiling_dir=profile_dir,
        )
    var wall = List[Float64]()
    for _ in range(iters):
        var t0 = perf_counter_ns()
        step()
        wall.append(Float64(perf_counter_ns() - t0) * 1e-3)
    if profile_dir:
        qaic_stop_profiling(ctx)
    var lo = wall[0]
    var total = 0.0
    for w in wall:
        lo = min(lo, w)
        total += w
    print(
        "shape",
        name,
        "rope_dim",
        rope_dim,
        "cache",
        cache_length,
        "rows",
        rows,
        "iters",
        iters,
        "host_wall_us min",
        lo,
        "mean",
        total / Float64(iters),
    )


def main() raises:
    var contexts = _ints(
        getenv("GLM53_BENCH_CONTEXTS", "2048,16384,131072,524288,1048576")
    )
    var prefill_rows = Int(getenv("GLM53_BENCH_PREFILL_ROWS", "2048"))
    var prefill_cache = Int(getenv("GLM53_BENCH_PREFILL_CACHE", "16384"))
    var warmup = Int(getenv("GLM53_BENCH_WARMUP", "2"))
    var iters = Int(getenv("GLM53_BENCH_ITERS", "10"))
    var profile_dir = getenv("GLM53_BENCH_PROFILE_DIR", "")
    # GLM53_BENCH_ROPE_ABA=1 runs each shape with the 64-wide rope, none
    # (Mistral Large 4's NoPE layers) and the 64-wide one again.
    var aba = getenv("GLM53_BENCH_ROPE_ABA", "0") == "1"
    with DeviceContext.qaic() as ctx:
        for keys in contexts:
            var name = String("decode_", keys)
            _bench_shape(ctx, name, keys - 1, 1, warmup, iters, profile_dir)
            if aba:
                _bench_shape[0](
                    ctx, name, keys - 1, 1, warmup, iters, profile_dir
                )
                _bench_shape(ctx, name, keys - 1, 1, warmup, iters, profile_dir)
        if prefill_rows > 0:
            var name = String("prefill_", prefill_rows, "_at_", prefill_cache)
            _bench_shape(
                ctx,
                name,
                prefill_cache,
                prefill_rows,
                warmup,
                iters,
                profile_dir,
            )
            if aba:
                _bench_shape[0](
                    ctx,
                    name,
                    prefill_cache,
                    prefill_rows,
                    warmup,
                    iters,
                    profile_dir,
                )
                _bench_shape(
                    ctx,
                    name,
                    prefill_cache,
                    prefill_rows,
                    warmup,
                    iters,
                    profile_dir,
                )
