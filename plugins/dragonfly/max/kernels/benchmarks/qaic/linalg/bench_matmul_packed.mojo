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
"""Times `matmul.packed`'s kernel against the unpacked fp16 matmul.

For each shape, it times `C = A @ B.T` twice on the same random inputs: with
`B` packed on the host into `matmul.packed`'s tile grid (`b_packed=True`), and
with the plain `[N, K]` weight that the matmul converts on every call. The
shapes are FLUX.2's single-block linears after the TP split.

Runtime parameters:
  --kc=<int>, --nc=<int>   packed tile size (default 1024 and 256)
  --bench-num-warmup-iters, --bench-num-repetitions, …   harness knobs
"""

from max.benchmark import bencher_iter_custom
from std.benchmark import (
    Bench,
    BenchConfig,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
)

from internal_utils import arg_parse, update_bench_config_args

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.matmul import matmul
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime DTYPE = DType.float16


def _fill_random(mut values: List[Scalar[DTYPE]], seed: UInt32, scale: Float32):
    """Fills `values` with xorshift values in `[-scale, scale)`."""
    var s = seed
    for i in range(len(values)):
        s ^= s << 13
        s ^= s >> 17
        s ^= s << 5
        values[i] = Scalar[DTYPE](
            (Float32(Int(s & 0xFFFF)) / 32768.0 - 1.0) * scale
        )


def _pack_b(
    b: List[Scalar[DTYPE]], N: Int, K: Int, kc: Int, nc: Int
) -> List[Scalar[DTYPE]]:
    """Packs the `[N, K]` weight `b` into `matmul.packed`'s tile grid.

    A copy of the packer in `test_matmul_packed`, which checks this layout
    against the kernel. Benchmarks don't depend on test libraries, so a change
    to the layout must change both copies.
    """
    var packed = List(length=N * K, fill=Scalar[DTYPE](0))
    var num_n_tiles = N // nc
    for n in range(N):
        var j = n // nc
        var nl = n % nc
        for k in range(K):
            var p = k // kc
            var kl = k % kc
            var off = (
                (p * num_n_tiles + j) * kc * nc
                + (nl // 32) * (kc // 32) * 1024
                + (kl // 32) * 1024
                + ((kl % 32) // 2) * 64
                + (nl % 32) * 2
                + kl % 2
            )
            packed[off] = b[n * K + k]
    return packed^


def _bench_shape(
    ctx: DeviceContext[default_qaic_accelerator()],
    mut bench: Bench,
    M: Int,
    N: Int,
    K: Int,
    kc: Int,
    nc: Int,
) raises:
    """Times the packed and the unpacked matmul at one shape."""
    var a_h = List(length=M * K, fill=Scalar[DTYPE](0))
    var b_h = List(length=N * K, fill=Scalar[DTYPE](0))
    # Random values: a constant or periodic pattern draws less power, and the
    # clock runs faster than on real weights.
    _fill_random(a_h, 1, 1.0)
    _fill_random(b_h, 2, 0.05)
    var bp_h = _pack_b(b_h, N, K, kc, nc)

    var a_d = ctx.enqueue_create_buffer[DTYPE](M * K)
    var b_d = ctx.enqueue_create_buffer[DTYPE](N * K)
    var bp_d = ctx.enqueue_create_buffer[DTYPE](N * K)
    var c_d = ctx.enqueue_create_buffer[DTYPE](M * N)
    ctx.enqueue_copy(a_d, a_h)
    ctx.enqueue_copy(b_d, b_h)
    ctx.enqueue_copy(bp_d, bp_h)
    ctx.synchronize()

    var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
    var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
    var bp_p = bp_d.unsafe_ptr().as_unsafe_any_origin()
    var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()
    var shape = String("/m=", M, "/n=", N, "/k=", K)
    var flops = ThroughputMeasure(BenchMetric.flops, 2 * M * N * K)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_packed(
        ctx: DeviceContext[default_qaic_accelerator()], iteration: Int
    ) raises {var a_p, var bp_p, var c_p, imm}:
        matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=True, b_packed=True](
            c_p,
            a_p,
            bp_p,
            Int32(M),
            Int32(K),
            Int32(N),
            ctx,
            packed_kc=kc,
            packed_nc=nc,
        )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_unpacked(
        ctx: DeviceContext[default_qaic_accelerator()], iteration: Int
    ) raises {var a_p, var b_p, var c_p, imm}:
        matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=True](
            c_p, a_p, b_p, Int32(M), Int32(K), Int32(N), ctx
        )

    @inline(.always)
    def bench_packed(mut b: Bencher) raises {imm}:
        bencher_iter_custom(b, launch_packed, ctx)

    @inline(.always)
    def bench_unpacked(mut b: Bencher) raises {imm}:
        bencher_iter_custom(b, launch_unpacked, ctx)

    bench.bench_function(
        bench_packed,
        BenchId(String("qaic_matmul_packed", shape, "/kc=", kc, "/nc=", nc)),
        [flops],
    )
    bench.bench_function(
        bench_unpacked, BenchId(String("qaic_matmul", shape)), [flops]
    )

    # The launches capture raw pointers, so keep the buffers alive past them.
    ctx.synchronize()
    _ = a_d^
    _ = b_d^
    _ = bp_d^
    _ = c_d^


def main() raises:
    var kc = Int(arg_parse("kc", 1024))
    var nc = Int(arg_parse("nc", 256))
    var bench = Bench(BenchConfig(num_warmup_iters=3, num_repetitions=5))
    update_bench_config_args(bench)

    with DeviceContext.qaic(device_id=0) as ctx:
        # (M, N, K): linear1 and linear2 at 1024² TP8, then at 512² TP4.
        _bench_shape(ctx, bench, 4608, 6912, 6144, kc, nc)
        _bench_shape(ctx, bench, 4608, 6144, 3072, kc, nc)
        _bench_shape(ctx, bench, 1536, 13824, 6144, kc, nc)
        _bench_shape(ctx, bench, 1536, 6144, 6144, kc, nc)

    bench.dump_report()
