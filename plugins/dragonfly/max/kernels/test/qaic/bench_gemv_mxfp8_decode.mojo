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
"""Device time of the one-row MXFP8 GEMV launch, on one SoC.

Arm A is `gemv_mxfp8_kernel` as a stage of a larger launch instantiates it;
arm B adds `standalone`, as the `matmul.mxfp8` decode path launches it. The
shapes are the DeepSeek-V4.1-Flash TP8 decode projections (`wq_a`, `wq_b`,
`wkv`, `wo_a`, `wo_b`). The arms alternate in one process; each launch is
wrapped in the layer stamps (built with `-D GLM53_LAYER_STAMP=True`), and its
device time is the span from the first thread's entry to the last thread's
exit on the UTIMER every core shares.

Arm A's first output is checked against a host decode of the grid. Before
every B launch its output is poisoned, and it must equal arm A's bit for bit.
The last launch's slot regions go to `TEST_UNDECLARED_OUTPUTS_DIR`
(`<shape>_<a|b>.slots.bin`).

Environment: `GEMV_BENCH_LAUNCHES` (pairs per shape; default 40, the first 2
are not counted).
"""

from std.os import getenv
from std.python import Python, PythonObject

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.layer_trace import (
    GLM53_LAYER_STAMP,
    GLM53_TRACE_BYTES,
    GLM53_TRACE_MAGIC,
    GLM53_TRACE_SLOT_WORDS,
    glm53_stamp_close,
    glm53_stamp_open,
)
from builtin_kernels.qaic.gemv_mxfp8 import gemv_mxfp8_kernel
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _UTIMER_MHZ = 19.2
comptime _WARMUP = 2
comptime _TOL = 0.05

# A random fixed MXFP8 grid `[tiles, chunks, 4224]`: scale bytes in
# [112, 121], finite E4M3 codes (never 0x7F or 0xFF).
comptime _GRID = (
    "lambda np, N, K, seed: (lambda rng, T, C:"
    " np.concatenate([rng.integers(112, 122, (T, C, 128), dtype=np.uint8),"
    " rng.integers(0, 0x7F, (T, C, 4096), dtype=np.uint8) | (rng.integers(0, 2,"
    " (T, C, 4096), dtype=np.uint8) << 7)],"
    " axis=2))(np.random.default_rng(seed), -(-N // 32), -(-K // 128))"
)
# `A @ dequant(grid).T` in float64 from `qaic/mxfp8.mojo`'s layout contract:
# code `v` of a chunk is `(row, k)` with `v = 64 * (k // 2) + 2 * row + k % 2`,
# scale byte `s` is row `s % 32` of K-group `s // 32`.
comptime _REFERENCE = (
    "lambda np, g, a, N, K: (lambda T, C: (lambda c, sc: (np.where(c >> 7 == 1,"
    " -1.0, 1.0) * np.where(((c >> 3) & 15) == 0, (c & 7) / 8.0 * 2.0 ** -6,"
    " (1.0 + (c & 7) / 8.0) * 2.0 ** (((c >> 3) & 15).astype(np.float64) - 7))"
    " * np.repeat(sc, 16, axis=2)[..., None]).transpose(0, 3, 1, 2,"
    " 4).reshape(T * 32, C * 128)[:N, :K] @ a.astype(np.float64))(g[...,"
    " 128:].astype(np.int64).reshape(T, C, 64, 32, 2), 2.0 ** (g[...,"
    " :128].astype(np.float64).reshape(T, C, 4, 32) - 127)))(g.shape[0],"
    " g.shape[1])"
)

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]


def _a_kernel(tail: U8Ptr, C: F16Ptr, A: F16Ptr, B: U8Ptr, K: Int, N: Int):
    glm53_stamp_open(tail)
    gemv_mxfp8_kernel[DRAGONFLY_NUM_CORES](C, A, B, K, N)
    glm53_stamp_close()


def _b_kernel(tail: U8Ptr, C: F16Ptr, A: F16Ptr, B: U8Ptr, K: Int, N: Int):
    glm53_stamp_open(tail)
    gemv_mxfp8_kernel[DRAGONFLY_NUM_CORES, standalone=True](C, A, B, K, N)
    glm53_stamp_close()


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _p[
    dtype: DType
](mut buffer: DeviceBuffer[dtype]) -> Pointer[
    Scalar[dtype], MutUnsafeAnyOrigin
]:
    return buffer.unsafe_ptr().as_unsafe_any_origin()


def _host[
    dtype: DType
](
    ctx: DeviceContext, np: PythonObject, buf: DeviceBuffer[dtype], n: Int
) raises -> PythonObject:
    var out = np.empty(Python.list(n), String(dtype))
    ctx.enqueue_copy(out.ctypes.data.unsafe_get_as_pointer[dtype](), buf)
    ctx.synchronize()
    return out


def _span_us(
    ctx: DeviceContext, np: PythonObject, slots: DeviceBuffer[DType.uint64]
) raises -> Float64:
    """First entry to last exit over the stamped threads, in microseconds."""
    var words = _host(ctx, np, slots, GLM53_TRACE_BYTES // 8).reshape(
        Python.list(-1, GLM53_TRACE_SLOT_WORDS)
    )
    var live = np.equal(np.take(words, 4, 1), Int(GLM53_TRACE_MAGIC))
    var entry = np.compress(live, np.take(words, 5, 1))
    var leave = np.compress(live, np.take(words, 6, 1))
    return Float64(py=(leave.max() - entry.min()).astype("float64")) / (
        _UTIMER_MHZ
    )


def _dump_slots(
    ctx: DeviceContext,
    np: PythonObject,
    slots: DeviceBuffer[DType.uint64],
    name: String,
) raises:
    var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")
    _ = _host(ctx, np, slots, GLM53_TRACE_BYTES // 8).tofile(
        String(outputs, "/", name, ".slots.bin")
    )


def _bench_shape(
    ctx: DeviceContext,
    np: PythonObject,
    name: String,
    N: Int,
    K: Int,
    launches: Int,
) raises -> Bool:
    var rng = np.random.default_rng(N + K)
    var a_host = (rng.standard_normal(K) * 0.5).astype("float16")
    var grid = Python.evaluate(_GRID)(np, N, K, N * 7 + K)
    var a = _to_device[.float16](ctx, a_host)
    var b = _to_device[.uint8](ctx, grid.reshape(-1))
    var ca = ctx.enqueue_create_buffer[.float16](N)
    var cb = ctx.enqueue_create_buffer[.float16](N)
    var slots = ctx.enqueue_create_buffer[.uint64](GLM53_TRACE_BYTES // 8)
    ctx.synchronize()
    var a_fn = ctx.compile_function[_a_kernel]()
    var b_fn = ctx.compile_function[_b_kernel]()
    var a_sum = 0.0
    var b_sum = 0.0
    var a_min = 1e9
    var b_min = 1e9
    var n = 0
    var ok = True
    for launch in range(launches):
        ctx.enqueue_memset(slots, 0)
        ctx.synchronize()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            a_fn,
            _p(slots).unsafe_bitcast[UInt8](),
            _p(ca),
            _p(a),
            _p(b),
            K,
            N,
        )
        ctx.synchronize()
        var a_us = _span_us(ctx, np, slots)
        if launch == launches - 1:
            _dump_slots(ctx, np, slots, String(name, "_a"))

        ctx.enqueue_memset(slots, 0)
        ctx.enqueue_memset(cb, Float16.max)
        ctx.synchronize()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            b_fn,
            _p(slots).unsafe_bitcast[UInt8](),
            _p(cb),
            _p(a),
            _p(b),
            K,
            N,
        )
        ctx.synchronize()
        var b_us = _span_us(ctx, np, slots)
        if launch == launches - 1:
            _dump_slots(ctx, np, slots, String(name, "_b"))

        var oa = _host(ctx, np, ca, N)
        var ob = _host(ctx, np, cb, N)
        if launch == 0:
            var host = Python.evaluate(_REFERENCE)(np, grid, a_host, N, K)
            var err = np.abs(oa.astype("float64") - host).max()
            print("CHECK ", name, " A max_abs_vs_host=", err, sep="")
            ok = ok and Float64(py=err) <= _TOL
        ok = (
            ok
            and np.array_equal(oa.view("uint16"), ob.view("uint16")).__bool__()
        )
        if launch < _WARMUP:
            continue
        a_sum += a_us
        b_sum += b_us
        a_min = min(a_min, a_us)
        b_min = min(b_min, b_us)
        n += 1
    print(
        "BENCH ",
        name,
        " N=",
        N,
        " K=",
        K,
        " A min_us=",
        a_min,
        " mean_us=",
        a_sum / Float64(n),
        " | B standalone min_us=",
        b_min,
        " mean_us=",
        b_sum / Float64(n),
        " | ok=",
        ok,
        sep="",
    )
    return ok


def main() raises:
    comptime assert GLM53_LAYER_STAMP, "build with -D GLM53_LAYER_STAMP=True"
    var launches = Int(getenv("GEMV_BENCH_LAUNCHES", "40"))
    var np = Python.import_module("numpy")
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok = _bench_shape(ctx, np, "wq_a", 1280, 5120, launches) and ok
        ok = _bench_shape(ctx, np, "wq_b", 4096, 1280, launches) and ok
        ok = _bench_shape(ctx, np, "wkv", 512, 5120, launches) and ok
        ok = _bench_shape(ctx, np, "wo_a", 1024, 4096, launches) and ok
        ok = _bench_shape(ctx, np, "wo_b", 5120, 1024, launches) and ok
    if not ok:
        raise Error("gemv_mxfp8 bench: arm B differs from arm A or the host")
