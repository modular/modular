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
# `matmul_mxfp6_device`, launched on every thread with a `plain_store` output,
# must give the same bits as `matmul[b_mxfp6=True]`, the production launch of
# `matmul.mxfp6`, on every shape: the two run the same body, the GEMV for one
# row, the batched GEMV in its band and the generic backend's fixed-grid read
# otherwise. Neither may leave an output unwritten or write past the output. A
# sample of each result is also checked against an exact host product of the
# dequantized grid.
#
# The kernel runs with the shape known only at run time, which chooses the body
# on the device, and with some or all of M, K and N known at compile time, which
# leaves out the bodies no shape with those dims can choose.

from max.gpu.host import DeviceContext
from std.math import ceildiv, exp2
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv_mxfp6 import MXFP6_GEMV_WIN_CHUNKS, gemv_mxfp6
from builtin_kernels.qaic.matmul.adapter import (
    _GEMV_MXFP6_BATCH_M_MAX,
    _gemv_mxfp6_applies,
    gemv_mxfp6_batch_band_applies,
    matmul,
    matmul_mxfp6_device,
)
from builtin_kernels.qaic.matmul.epilogue import plain_store
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import compile_info_npu


comptime HalfPtr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime BytePtr = Pointer[UInt8, MutUnsafeAnyOrigin]
comptime TILE_ROWS = 32
comptime CHUNK_K = 128
comptime CHUNK_ELEMS = TILE_ROWS * CHUNK_K
comptime CHUNK_SCALES = 128
comptime CHUNK_BYTES = 3200
# E8M0 scale bytes, so weights stay within a few times 1.
comptime SCALE_LO = 112
comptime SCALE_HI = 125
# Elements past the output that must stay unwritten: one HVX vector.
comptime GUARD = 64
# Outputs sampled for the host check.
comptime HOST_SAMPLES = 512


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s


def _e2m3(code: Int) -> Float64:
    """Returns the E2M3 value of a 6-bit code."""
    var e = (code >> 3) & 3
    var m = code & 7
    var v = Float64(m) / 8.0 if e == 0 else exp2(Float64(e - 1)) * (
        1.0 + Float64(m) / 8.0
    )
    return -v if code >> 5 != 0 else v


struct Grid(Movable):
    """A random fixed MXFP6 grid for an `[N, K]` weight, with its codes and
    scales kept on the host for the reference.

    Codes past K are zero, as the checkpoint converter pads them.
    """

    var bytes: List[UInt8]
    var num_bytes: Int
    var codes: List[UInt8]
    var scales: List[UInt8]
    var k_pad: Int

    def __init__(out self, K: Int, N: Int, mut rng: Rng):
        var num_tiles = ceildiv(N, TILE_ROWS)
        var chunks = ceildiv(K, CHUNK_K)
        self.k_pad = chunks * CHUNK_K
        self.num_bytes = num_tiles * chunks * CHUNK_BYTES
        self.bytes = List(length=self.num_bytes, fill=UInt8(0))
        self.codes = List(
            length=num_tiles * TILE_ROWS * self.k_pad, fill=UInt8(0)
        )
        self.scales = List(
            length=num_tiles * TILE_ROWS * (self.k_pad // 32), fill=UInt8(0)
        )
        var chunk_codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
        for t in range(num_tiles):
            for ci in range(chunks):
                var base = (t * chunks + ci) * CHUNK_BYTES
                for s in range(CHUNK_SCALES):
                    self.bytes[base + s] = UInt8(
                        SCALE_LO
                        + Int(rng.next_u32() % UInt32(SCALE_HI - SCALE_LO + 1))
                    )
                for row in range(TILE_ROWS):
                    var n = t * TILE_ROWS + row
                    for kl in range(CHUNK_K):
                        var k = ci * CHUNK_K + kl
                        var code = UInt8(
                            rng.next_u32() & 63
                        ) if k < K else UInt8(0)
                        self.codes[n * self.k_pad + k] = code
                        chunk_codes[64 * (kl // 2) + 2 * row + (kl % 2)] = (
                            code << 2
                        )
                    for blk in range(CHUNK_K // 32):
                        self.scales[
                            n * (self.k_pad // 32) + ci * (CHUNK_K // 32) + blk
                        ] = self.bytes[base + 32 * blk + row]
                pack_mxfp6_elements[CHUNK_ELEMS](
                    chunk_codes.unsafe_ptr(),
                    self.bytes.unsafe_ptr().unsafe_offset(base + CHUNK_SCALES),
                )

    def weight(self, n: Int, k: Int) -> Float64:
        """Returns the dequantized weight at `(n, k)`."""
        var code = Int(self.codes[n * self.k_pad + k])
        var scale = Int(self.scales[n * (self.k_pad // 32) + k // 32])
        return _e2m3(code) * exp2(Float64(scale - 127))


def _branch[win_chunks: Int](M: Int, K: Int, N: Int) -> String:
    """Names the body `matmul[b_mxfp6=True]` launches for this shape."""
    if _gemv_mxfp6_applies[win_chunks](M, K):
        return "gemv"
    if gemv_mxfp6_batch_band_applies(M, K, N):
        return "batched gemv"
    return "generic"


def _plain_kernel[
    win_chunks: Int, static_M: Int, static_K: Int, static_N: Int
](c: HalfPtr, a: HalfPtr, b: BytePtr, M: Int, K: Int, N: Int):
    """Runs `matmul_mxfp6_device` with a store that writes `c` unchanged."""
    matmul_mxfp6_device[
        num_cores=DRAGONFLY_NUM_CORES,
        gemv_win_chunks=win_chunks,
        static_M=static_M,
        static_K=static_K,
        static_N=static_N,
    ](plain_store(c, M, N), a, b, M, K, N)


def _defines(asm: String, body: StaticString) -> Int:
    """Counts the instances of the function `body` that `asm` defines."""
    return asm.count(String('.type\t"', body, "["))


def _bodies(asm: String) -> String:
    """Counts the GEMV, batched GEMV and generic bodies `asm` defines, as
    `gemv/batched/generic`."""
    return String(
        _defines(
            asm, "builtin_kernels::qaic::gemv_mxfp6::gemv_mxfp6_store_kernel"
        ),
        "/",
        _defines(
            asm,
            "builtin_kernels::qaic::gemv_mxfp6::gemv_mxfp6_batched_store_kernel",
        ),
        "/",
        _defines(
            asm,
            "builtin_kernels::qaic::matmul::adapter::matmul_universal_combined_kernel",
        ),
    )


def _guard_writes(
    c: ImmPointer[Float16, _], c_elems: Int, unwritten: Float16
) -> Int:
    """Counts the `GUARD` elements past the output that a launch wrote."""
    var written = 0
    for i in range(c_elems, c_elems + GUARD):
        if c.unsafe_offset(i)[].to_bits() != unwritten.to_bits():
            written += 1
    return written


def run_case[
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    static_M: Int = -1,
    static_K: Int = -1,
    static_N: Int = -1,
](
    ctx: DeviceContext, M: Int, K: Int, N: Int, bodies: String, seed: UInt32
) raises -> Bool:
    """Runs `C = A @ dequant(B).T` with the production launch and with
    `matmul_mxfp6_device` and compares the bits of C, then checks a sample
    against the host and the bodies the kernel holds against `bodies`.

    With a `win_chunks` other than the default, the production launch is
    `gemv_mxfp6` with that window, which `matmul.mxfp6` runs for one row.
    """
    var branch = _branch[win_chunks](M, K, N)
    var rng = Rng(seed)
    var grid = Grid(K, N, rng)
    var a_elems = M * K
    var c_elems = M * N
    # Far past any output, so an output never takes its bits.
    var unwritten = Float16(-32768.0)
    var a_h = List(length=a_elems, fill=Float16(0))
    var c_init = List(length=c_elems + GUARD, fill=unwritten)
    var c_ref = List(length=c_elems + GUARD, fill=Float16(0))
    var c_h = List(length=c_elems + GUARD, fill=Float16(0))
    for i in range(a_elems):
        a_h[i] = Float16(Float64(Int(rng.next_u32() & 0x3FF)) / 1024.0 - 0.5)

    var a_d = ctx.enqueue_create_buffer[.float16](a_elems)
    var b_d = ctx.enqueue_create_buffer[.uint8](grid.num_bytes)
    var c_d = ctx.enqueue_create_buffer[.float16](c_elems + GUARD)
    ctx.enqueue_copy(a_d, a_h)
    ctx.enqueue_copy(b_d, grid.bytes)
    var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
    var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
    var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

    ctx.enqueue_copy(c_d, c_init)
    comptime if win_chunks == MXFP6_GEMV_WIN_CHUNKS:
        matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=True, b_mxfp6=True](
            c_p,
            a_p,
            b_p.unsafe_bitcast[Float16](),
            Int32(M),
            Int32(K),
            Int32(N),
            ctx,
        )
    else:
        gemv_mxfp6[num_cores=DRAGONFLY_NUM_CORES, win_chunks=win_chunks](
            c_p, a_p, b_p, K, N, ctx
        )
    ctx.enqueue_copy(c_ref, c_d)
    ctx.synchronize()

    ctx.enqueue_copy(c_d, c_init)
    comptime kernel = _plain_kernel[win_chunks, static_M, static_K, static_N]
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        ctx.compile_function[kernel](),
        c_p,
        a_p,
        b_p,
        M,
        K,
        N,
    )
    ctx.enqueue_copy(c_h, c_d)
    ctx.synchronize()

    var mismatches = 0
    var ref_unwritten = 0
    for i in range(c_elems):
        if c_h[i].to_bits() != c_ref[i].to_bits():
            mismatches += 1
        if c_ref[i].to_bits() == unwritten.to_bits():
            ref_unwritten += 1
    var overwritten = _guard_writes(
        c_ref.unsafe_ptr(), c_elems, unwritten
    ) + _guard_writes(c_h.unsafe_ptr(), c_elems, unwritten)

    # The output is fp16, so the bound on the host check is its rounding at
    # the largest output; a wrong lane, scale or tile lands far above it.
    var max_want: Float64 = 0.0
    var host_diff: Float64 = 0.0
    for _ in range(HOST_SAMPLES):
        var i = Int(rng.next_u32()) % c_elems
        var row = i // N
        var col = i % N
        var want: Float64 = 0.0
        for k in range(K):
            want += Float64(a_h[row * K + k]) * grid.weight(col, k)
        max_want = max(max_want, abs(want))
        host_diff = max(host_diff, abs(Float64(c_ref[i]) - want))
    var host_tol = max(max_want, 1.0) * 0.01

    var counts = _bodies(compile_info_npu[kernel, emission_kind="asm"]().asm)
    var passed = (
        mismatches == 0
        and ref_unwritten == 0
        and overwritten == 0
        and host_diff <= host_tol
        and counts == bodies
    )
    print(
        "   static=(",
        static_M,
        ",",
        static_K,
        ",",
        static_N,
        ") win=",
        win_chunks,
        " M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " [",
        branch,
        "] bodies=",
        counts,
        " (expected ",
        bodies,
        ") mismatches=",
        mismatches,
        " ref_unwritten=",
        ref_unwritten,
        " overwritten=",
        overwritten,
        " host_diff=",
        host_diff,
        " (tol ",
        host_tol,
        ") ->",
        "PASS" if passed else "FAIL",
    )

    # These buffers' last use is async work; keep them alive past the sync.
    _ = c_init^
    _ = a_d^
    _ = b_d^
    _ = c_d^
    return passed


def main() raises:
    print("== test_matmul_mxfp6_device ==")
    # With M dynamic the kernel holds the GEMV, one batched GEMV for each row
    # count in the band, and the generic backend.
    var every_body = String("1/", _GEMV_MXFP6_BATCH_M_MAX - 1, "/1")
    var all_passed = True
    with DeviceContext.qaic() as ctx:
        # Gemma4 26B-A4B's projections at four-way tensor parallelism: K=2816
        # in, and K=528 out of the shared MLP, which ends mid-chunk. One row,
        # few rows, past the band's rows, past its N, and prefill; N=1000
        # leaves a ragged row-tile.
        all_passed &= run_case(ctx, 1, 2816, 2048, every_body, 0x11)
        all_passed &= run_case(ctx, 1, 528, 2816, every_body, 0x12)
        all_passed &= run_case(ctx, 1, 2816, 1000, every_body, 0x13)
        all_passed &= run_case(ctx, 2, 2816, 528, every_body, 0x14)
        all_passed &= run_case(ctx, 5, 528, 2816, every_body, 0x15)
        all_passed &= run_case(ctx, 3, 2816, 1000, every_body, 0x16)
        all_passed &= run_case(ctx, 6, 2816, 2048, every_body, 0x17)
        all_passed &= run_case(ctx, 4, 2816, 10752, every_body, 0x18)
        all_passed &= run_case(ctx, 37, 528, 2816, every_body, 0x19)
        all_passed &= run_case(ctx, 37, 2816, 1000, every_body, 0x1A)
        all_passed &= run_case(ctx, 256, 2816, 2048, every_body, 0x1B)

        # The 31B dense model's gate/up and down projections at four-way
        # tensor parallelism: hidden_size=5376 and intermediate_size/4=5376
        # coincide, so both land on K=5376, N=5376.
        all_passed &= run_case(ctx, 1, 5376, 5376, every_body, 0x1C)

        # The whole shape at compile time holds only the chosen body.
        all_passed &= run_case[static_M=1, static_K=528, static_N=2816](
            ctx, 1, 528, 2816, "1/0/0", 0x21
        )
        all_passed &= run_case[static_M=5, static_K=528, static_N=2816](
            ctx, 5, 528, 2816, "0/1/0", 0x22
        )
        all_passed &= run_case[static_M=37, static_K=528, static_N=2816](
            ctx, 37, 528, 2816, "0/0/1", 0x23
        )
        # K and N alone, as a model's weights give them, leave out the band
        # when N is past it, and nothing when it isn't.
        all_passed &= run_case[static_K=2816, static_N=10752](
            ctx, 1, 2816, 10752, "1/0/1", 0x24
        )
        all_passed &= run_case[static_K=2816, static_N=10752](
            ctx, 4, 2816, 10752, "1/0/1", 0x25
        )
        all_passed &= run_case[static_K=2816, static_N=2048](
            ctx, 3, 2816, 2048, every_body, 0x26
        )
        # M alone: one row holds the GEMV and, in case K is too long for it,
        # the generic backend.
        all_passed &= run_case[static_M=1](ctx, 1, 2816, 2048, "1/0/1", 0x27)

        # A vocabulary projection's GEMV window, as `matmul.mxfp6` takes it.
        all_passed &= run_case[win_chunks=22](
            ctx, 1, 2816, 4096, every_body, 0x31
        )

        # The real LM head: hidden_size=5376 in, vocab_size=262144 sharded
        # four ways out. `Mxfp6VocabProjection` derives its window from
        # hidden_size (`ceildiv(5376, 128) = 42`), one whole-tile DMA, to
        # skip the default window's per-request overhead at this K.
        all_passed &= run_case[win_chunks=42](
            ctx, 1, 5376, 65536, every_body, 0x32
        )
    if not all_passed:
        print("FAIL")
        exit(1)
    print("PASS")
