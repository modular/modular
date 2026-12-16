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
"""FLUX.2 attention through the production dense FA launch.

FLUX.2's `flash_attention_gpu` call with a null mask is the
`attention.mha.no_cache` op, which runs
`flash_attention_dispatch[causal=False]`: it compiles `flash_attention` and
launches it once per batch on `FA_NUM_CORES` cores. This launches the same
kernel with the same arguments at the FLUX.2-dev shapes on one device:
batch 1, `H` heads (12 = 48 over TP=4 by default; `-D FA_HEADS=6` for
TP=8), head_dim 128, fp16, and q = k = v length
1536 (512x512) and 4608 (1024x1024).

Per length: `BURST` launches back to back with one synchronize (the per-call
time once the queue is full), and `SYNCED` launches each followed by a
synchronize. FLOP = 4 * heads * S^2 * head_dim. Before timing, `CHECK_ROWS`
query rows on every head are compared with an fp32 host reference.

The K/V tile rows, Q pack, softmax schedule and HVX thread count default to
the dispatcher's choice. `-D FA_BN=<rows>`, `-D FA_NQ=<pack>`,
`-D FA_INTERLEAVED=0` and `-D FA_NUM_HVX=<threads>` override them for sweeps.

The text encoder and the VAE mid-block call the same dispatcher at other
shapes. `-D FA_HEAD_DIM=<d>`, `-D FA_CAUSAL=1` and `-D FA_SEQ=<length>` (one
length in place of the two defaults) select them.
"""

from std.builtin.sort import sort
from std.math import exp as std_exp, sqrt as std_sqrt
from std.memory.alloc import unsafe_alloc
from std.sys.defines import get_defined_int
from std.time import perf_counter_ns

from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.target import NPU_ALL_THREADS

from builtin_kernels.qaic.attention._mha_per_tile import (
    FA_NUM_CORES,
    FA_PREFILL_NUM_HVX,
)
from builtin_kernels.qaic.attention.mha import (
    _FA_VTCM_CAP,
    _fa_dispatch_bn,
    _fa_q_tile_for,
    _fa_vtcm_bytes,
    flash_attention,
)

comptime H: Int = get_defined_int["FA_HEADS", 12]()
comptime D: Int = get_defined_int["FA_HEAD_DIM", 128]()
comptime CAUSAL: Bool = get_defined_int["FA_CAUSAL", 0]() != 0
comptime SEQ: Int = get_defined_int["FA_SEQ", 0]()
comptime BN_DEFINE: Int = get_defined_int["FA_BN", 0]()
comptime BN: Int = (
    BN_DEFINE if BN_DEFINE != 0 else _fa_dispatch_bn[.float16, D, CAUSAL]()
)
comptime NQ_DEFINE: Int = get_defined_int["FA_NQ", 0]()
comptime NQ: Int = (
    NQ_DEFINE if NQ_DEFINE != 0 else _fa_q_tile_for[.float16, D, BN]()
)
comptime INTERLEAVED: Bool = get_defined_int["FA_INTERLEAVED", 1]() != 0
comptime NUM_HVX: Int = get_defined_int["FA_NUM_HVX", FA_PREFILL_NUM_HVX]()
comptime WARMUP: Int = 3
comptime BURST: Int = 10
comptime SYNCED: Int = 5
comptime CHECK_ROWS: Int = 4
comptime MAX_ABS_ERROR: Float32 = 2.0e-3


@fieldwise_init
struct Rng(Copyable, Movable):
    var state: UInt32

    def next_u32(mut self) -> UInt32:
        self.state ^= self.state << 13
        self.state ^= self.state >> 17
        self.state ^= self.state << 5
        return self.state

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def _row_error(
    q: ImmSpan[Float16, _],
    k: ImmSpan[Float16, _],
    v: ImmSpan[Float16, _],
    o: ImmSpan[Float16, _],
    s: Int,
    row: Int,
) -> Float32:
    """Max abs error of output row `row` over every head and channel."""
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(D))
    var scores = List(length=s, fill=Float32(0.0))
    var worst = Float32(0.0)
    # q and k have the same length, so the causal mask is `key <= row`.
    var n_keys = row + 1 if CAUSAL else s
    for h in range(H):
        var max_score = Float32(-1.0e30)
        for c in range(n_keys):
            var acc = Float32(0.0)
            for d in range(D):
                acc += (
                    q[row * H * D + h * D + d].cast[.float32]()
                    * k[c * H * D + h * D + d].cast[.float32]()
                )
            scores[c] = acc * inv_sqrt_d
            max_score = max(max_score, scores[c])
        var total = Float32(0.0)
        for c in range(n_keys):
            scores[c] = std_exp(scores[c] - max_score)
            total += scores[c]
        for d in range(D):
            var want = Float32(0.0)
            for c in range(n_keys):
                want += scores[c] * v[c * H * D + h * D + d].cast[.float32]()
            want /= total
            var got = o[row * H * D + h * D + d].cast[.float32]()
            worst = max(worst, abs(got - want))
    return worst


def main() raises:
    comptime kernel = flash_attention[
        dtype=DType.float16,
        num_cores=FA_NUM_CORES,
        n_heads=H,
        head_dim=D,
        seq_len=128,
        n_kv_heads=H,
        local_window=0,
        causal=CAUSAL,
        interleaved_softmax=INTERLEAVED,
        n_q_tile=NQ,
        bn_override=BN,
        num_hvx=NUM_HVX,
    ]
    var scale = Float16(Float32(1.0) / std_sqrt(Float32(D)))
    var failed = False

    with DeviceContext.qaic() as ctx:
        var compiled = ctx.compile_function[kernel]()
        var seqs = List[Int]()
        comptime if SEQ != 0:
            seqs.append(SEQ)
        else:
            seqs.append(1536)
            seqs.append(4608)
        for s in seqs:
            var n = s * H * D
            var q_host = List(length=n, fill=Float16(0.0))
            var k_host = List(length=n, fill=Float16(0.0))
            var v_host = List(length=n, fill=Float16(0.0))
            var o_host = List(length=n, fill=Float16(0.0))
            var rng = Rng(state=UInt32(0xF1A5 + s))
            for i in range(n):
                q_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)
                k_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)
                v_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)

            var q_dev = ctx.enqueue_create_buffer[.float16](n)
            var k_dev = ctx.enqueue_create_buffer[.float16](n)
            var v_dev = ctx.enqueue_create_buffer[.float16](n)
            var o_dev = ctx.enqueue_create_buffer[.float16](n)
            ctx.enqueue_copy(q_dev, q_host)
            ctx.enqueue_copy(k_dev, k_host)
            ctx.enqueue_copy(v_dev, v_host)
            ctx.enqueue_copy(o_dev, o_host)
            ctx.synchronize()

            for _ in range(WARMUP):
                ctx.enqueue_function(
                    compiled,
                    q_dev,
                    k_dev,
                    v_dev,
                    o_dev,
                    s,
                    s,
                    0,
                    scale,
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    grid_dim=Dim(FA_NUM_CORES),
                    block_dim=Dim(NPU_ALL_THREADS),
                )
            ctx.synchronize()

            ctx.enqueue_copy(o_host, o_dev)
            ctx.synchronize()
            var error = Float32(0.0)
            for r in range(CHECK_ROWS):
                var row = (r * (s - 1)) // (CHECK_ROWS - 1)
                error = max(
                    error,
                    _row_error(q_host, k_host, v_host, o_host, s, row),
                )
            if error > MAX_ABS_ERROR:
                failed = True

            var t0 = perf_counter_ns()
            for _ in range(BURST):
                ctx.enqueue_function(
                    compiled,
                    q_dev,
                    k_dev,
                    v_dev,
                    o_dev,
                    s,
                    s,
                    0,
                    scale,
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    grid_dim=Dim(FA_NUM_CORES),
                    block_dim=Dim(NPU_ALL_THREADS),
                )
            ctx.synchronize()
            var burst_ms = (
                Float64(Int(perf_counter_ns() - t0)) / Float64(BURST) / 1.0e6
            )

            var synced = List[Float64]()
            for _ in range(SYNCED):
                var t1 = perf_counter_ns()
                ctx.enqueue_function(
                    compiled,
                    q_dev,
                    k_dev,
                    v_dev,
                    o_dev,
                    s,
                    s,
                    0,
                    scale,
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    grid_dim=Dim(FA_NUM_CORES),
                    block_dim=Dim(NPU_ALL_THREADS),
                )
                ctx.synchronize()
                synced.append(Float64(Int(perf_counter_ns() - t1)) / 1.0e6)
            sort(synced)

            var flop = Float64(4 * H * D) * Float64(s) * Float64(s)
            # Mirrors the kernel's own bulk-residency test.
            var bulk_bytes = ((s + BN - 1) // BN) * BN * D * 2
            var bulk = (
                _fa_vtcm_bytes[.float16, D, NQ](BN, bulk_bytes) <= _FA_VTCM_CAP
            )
            print(
                "FA_FLUX2 S=",
                s,
                "H=",
                H,
                "D=",
                D,
                "num_cores=",
                FA_NUM_CORES,
                "num_hvx=",
                NUM_HVX,
                "BN=",
                BN,
                "NQ=",
                NQ,
                "interleaved=",
                INTERLEAVED,
                "path=",
                "bulk" if bulk else "tile",
                "causal=",
                CAUSAL,
                "back_to_back_ms=",
                burst_ms,
                "synced_min_ms=",
                synced[0],
                "synced_median_ms=",
                synced[len(synced) // 2],
                "tflops_back_to_back=",
                flop / (burst_ms * 1.0e-3) / 1.0e12,
                "tflops_synced_min=",
                flop / (synced[0] * 1.0e-3) / 1.0e12,
                "check_rows=",
                CHECK_ROWS,
                "max_abs_err=",
                error,
                "PASS" if error <= MAX_ABS_ERROR else "FAIL",
            )

            _ = q_dev^
            _ = k_dev^
            _ = v_dev^
            _ = o_dev^
    if failed:
        raise Error("FA result check failed")
