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
"""Device correctness for the `matmul.mxfp8` dispatch (the MXFP8
pointwise matmul, deliverable 5 of the lane C plan).

Every case dispatches through `qaic.matmul.adapter.matmul[b_transposed=True,
b_mxfp8=True]` -- the exact entry point `matmul.mxfp8` (registrations.mojo)
calls -- so the coverage exercises the op's real routing: M=1 and the
few-row band land in the HVX GEMV (`gemv_mxfp8.mojo`), everything larger in
the tiled fixed-grid decompress (`b_mxfp8` through `matmul_universal_impl.
mojo`). Invoking the registered op itself needs the graph runtime and is
covered by the lane's single-layer FFN test.

B fixtures are the checkpoint's fixed MXFP8 grid (`qaic.mxfp8`'s layout
contract), built host-side: the raw [N, K] fp16 B in the crouton ("D32
weights") order, then one `compress_fp16_d32_weights_tensor_to_mxfp8` call --
identical to the documented contract the lane B checkpoint converter must
produce (that converter does not exist yet; nothing here can drift from a
contract the codec tests pin).

Cases:

1. The six MiniMax-M3.1-Flash per-SoC (TP=8) MXFP8 decode (M=1) projection
   shapes: Q 6144x1024, O 1024x6144, shared-expert gate/up 6144x384 and down
   384x6144, dense gate/up 6144x1536 and down 1536x6144.
2. The few-row band (M=4, plus its ceiling M=8 with the M=9 decline pinned)
   and prefill (M=512) at the dense-MLP shapes, plus assertions on
   `gemv_mxfp8_batch_band_applies` pinning which arm each shape takes.
3. Ragged tails (K=96 pads inside one 128-wide chunk, N=150 leaves a partial
   row-tile) on all three arms: M=1, M=4 (band), M=16 (tiled).
4. Exhaustive decode coverage: hand-built grids whose 128 scale slots sweep
   the codec's whole valid E8M0 byte range (95..134, subnormal folded scales
   to the fp16-fitting top -- the packer itself never emits below 103 or
   above 134 at real weight magnitudes) and whose code bytes sweep every
   E4M3 pattern, including the NaN-slot codes 0x7F/0xFF the format contract
   defines as +-480. Diffed against a Float64 dequant of the exact bytes, so
   the tolerance carries only fp16/fp32 arithmetic, not quantization.
5. The adapter's `has_epilogue` wiring for the mxfp8 GEMV fast paths
   (`_matmul_impl_inner` directly, mirroring `test_matmul_mxfp6.mojo`'s
   check 4), at M=1 and inside the band.

Tolerance for the packer-built cases is the MXFP6 test's `K * 0.01`,
unchanged: E4M3 has the same 3-bit mantissa as E2M3, and its `get_scale`
keeps a block's largest element in [128, 256) where MXFP6's keeps it in
[2, 4) -- the same one-binade-below-max normalization, so the worst-case
per-element quantization error (half the top binade's grid step: 8*scale
against 0.125*scale, at a 64x-smaller scale) is the same fraction of the
block magnitude, and the per-term error it contributes to the output is
identical to MXFP6's.

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_matmul_mxfp8.mojo.test
"""

from std.math import ceildiv, exp2
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.matmul.adapter import (
    _matmul_impl_inner,
    gemv_mxfp8_batch_band_applies,
    matmul as dragonfly_matmul_device,
)
from builtin_kernels.qaic.mxfp8 import (
    MXFP8_NUM_BYTES_PER_CHUNK,
    MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK,
    compress_fp16_d32_weights_tensor_to_mxfp8,
    get_compressed_tensor_size,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _NUM_CORES: Int = DRAGONFLY_NUM_CORES
# The codec's documented valid scale-byte range (`mxfp8.mojo`): the whole
# range folds in one fp16 multiply, and the hand-built grids sweep it end to
# end -- including the bytes below the packer's own floor (103) that only a
# hand-built chunk can produce.
comptime _SCALE_LO: Int = 95
comptime _SCALE_RANGE: Int = 40


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _rand_fp16(mut rng: UInt32) -> Float16:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return Float16(Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0) * 0.5


def run_max_matmul_bT(
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[Float16, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    M: Int,
    N: Int,
    K: Int,
) raises:
    """CPU reference: C[M,N] = A[M,K] @ B[N,K]^T (the b_transposed=True view).
    """
    max_matmul[transpose_b=True](
        TileTensor(C, row_major(M, N)),
        TileTensor(A, row_major(M, K)),
        TileTensor(B, row_major(N, K)),
    )


def _e4m3_value(code: Int) -> Float64:
    """An E4M3 byte's finite value by Float64 arithmetic on its bits, the
    NaN-slot codes included (e=15, m=7 -> 480, the documented decode)."""
    var sign = -1.0 if code >= 128 else 1.0
    var e = (code >> 3) & 15
    var m = code & 7
    var mag = Float64(m) * exp2(Float64(-9)) if e == 0 else exp2(
        Float64(e - 7)
    ) * (1.0 + Float64(m) / 8.0)
    return sign * mag


def _dequant_elem[
    o: MutOrigin
](grid: Pointer[UInt8, o], chunk_base: Int, v: Int) -> Float16:
    """Scalar dequant of one hand-built chunk value, in the decode's own fp16
    semantics (one rounding of `value * 2**(byte - 127)`; products below
    fp16's subnormal floor flush to zero on device and here alike)."""
    var row = (v % 64) // 2
    var k2 = 2 * (v // 64) + v % 2
    var scale_byte = Int(
        grid.unsafe_offset(chunk_base + row + 32 * (k2 // 32))[]
    )
    var code = Int(grid.unsafe_offset(chunk_base + 128 + v)[])
    return Float16(_e4m3_value(code) * exp2(Float64(scale_byte - 127)))


# ===----------------------------------------------------------------------=== #
# Packer-built-grid cases: random weights, raw-fp16-B reference, K * 0.01.
# ===----------------------------------------------------------------------=== #


def _matmul_mxfp8_case[
    M: Int, K: Int, N: Int
](label: String, tol: Float64, weight_scale: Float64 = 0.1) raises:
    """One `[M, K] @ [N, K]^T` case through the real `matmul.mxfp8`
    dispatch, against a raw-fp16-B CPU reference."""
    comptime N_D32 = ceildiv(N, 32)
    comptime K_D32 = K * 32
    # Per-fiber scale count, `get_num_scales_per_k_d32(N, K)`'s formula with
    # its `min(N, 32)` resolved: every N here is at least 32.
    comptime assert N >= 32
    comptime num_scales_per_k_d32 = 32 * ceildiv(K, 32)
    comptime grid_bytes = get_compressed_tensor_size(1, N, K)

    var A = List(length=M * K, fill=Float16(0))
    var B = List(length=N * K, fill=Float16(0))
    var C_ref = List(length=M * N, fill=Float16(0))
    var C_dev = List(length=M * N, fill=Float16(0))

    var rng = UInt32(0x5EED_0008)
    for i in range(M * K):
        A[i] = _rand_fp16(rng)
    for i in range(N * K):
        B[i] = Float16(Float64(_rand_fp16(rng)) * weight_scale)

    run_max_matmul_bT(
        A.unsafe_ptr(),
        B.unsafe_ptr(),
        C_ref.unsafe_ptr(),
        M,
        N,
        K,
    )

    # The fixed grid: the [N, K] tensor's crouton ("D32 weights") order --
    # chunk value index v = 64 * (k // 2) + 2 * row + (k % 2), rows past N
    # padded with zeros -- compressed fiber-by-fiber.
    var crouton = List(length=N_D32 * K_D32, fill=Float16(0))
    for f in range(N_D32):
        for v in range(K_D32):
            var row = (v % 64) // 2
            var k = 2 * (v // 64) + v % 2
            var n = f * 32 + row
            crouton[f * K_D32 + v] = B[n * K + k] if n < N else Float16(0)
    var grid = List(length=grid_bytes, fill=UInt8(0))
    compress_fp16_d32_weights_tensor_to_mxfp8[
        1, N_D32, K_D32, num_scales_per_k_d32
    ](grid.unsafe_ptr(), crouton.unsafe_ptr())

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](grid_bytes)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(a_d, A)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        var a_ptr = a_d.unsafe_ptr().as_unsafe_any_origin()
        var c_ptr = c_d.unsafe_ptr().as_unsafe_any_origin()
        var b_ptr = (
            b_d.unsafe_ptr()
            .unsafe_bitcast[Scalar[DType.float16]]()
            .as_unsafe_any_origin()
        )

        dragonfly_matmul_device[
            num_cores=_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp8=True,
        ](c_ptr, a_ptr, b_ptr, Int32(M), Int32(K), Int32(N), ctx)
        ctx.synchronize()
        ctx.enqueue_copy(C_dev, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var max_abs: Float64 = 0.0
    for i in range(M * N):
        var d = abs(Float64(C_dev[i]) - Float64(C_ref[i]))
        if d > max_abs:
            max_abs = d
    print(
        label,
        "M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " max_abs=",
        max_abs,
        " tol=",
        tol,
    )
    if max_abs > tol:
        raise Error(label + ": mxfp8 matmul diverges from raw-B reference")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A^
    _ = grid^


# ===----------------------------------------------------------------------=== #
# Hand-built-grid cases: every scale byte in [95, 134], every E4M3 code.
# ===----------------------------------------------------------------------=== #


def _fill_sweep_chunk[
    o: MutOrigin
](grid: Pointer[UInt8, o], chunk_base: Int, salt: Int):
    """One chunk of the exhaustive-sweep grid: 128 scale slots cycling the
    codec's whole valid byte range and 4096 code bytes cycling every E4M3
    pattern (NaN slots included). `salt` varies the phase per chunk so
    neighboring blocks do not repeat the same (code, scale) pairs."""
    for s in range(128):
        grid.unsafe_offset(chunk_base + s)[] = UInt8(
            _SCALE_LO + (s + 7 * salt) % _SCALE_RANGE
        )
    for p in range(MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK):
        grid.unsafe_offset(chunk_base + 128 + p)[] = UInt8(
            (p + 37 * salt) % 256
        )


def _matmul_mxfp8_sweep_case[
    M: Int, K: Int, N: Int
](label: String, tol: Float64, act_scale: Float64 = 1.0 / 4096.0) raises:
    """The exhaustive-decode case at `[M, K] @ [N, K]^T`, against a Float64
    dequant of the exact grid bytes (codes and scales are known, so the
    tolerance carries arithmetic error only -- the fp16 output-store rounding
    for the GEMV arms, plus the tiled arm's HMX accumulation).

    `act_scale` keeps the largest possible term (480 * 2**7 from scale byte
    134 times the activation) and the row sums inside fp16's range, so an
    overflow would be a real bug rather than a fixture artifact.
    """
    comptime T = ceildiv(N, 32)
    comptime CPT = ceildiv(K, 128)
    comptime assert K % 128 == 0, "the sweep grid needs chunk-exact K"
    comptime GRID_BYTES = T * CPT * MXFP8_NUM_BYTES_PER_CHUNK

    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var salt = 0
    for t in range(T):
        for c in range(CPT):
            _fill_sweep_chunk(
                grid.unsafe_ptr(),
                (t * CPT + c) * MXFP8_NUM_BYTES_PER_CHUNK,
                salt,
            )
            salt += 1

    var A = List(length=M * K, fill=Float16(0))
    var rng = UInt32(0x5CA1E50C)
    for i in range(M * K):
        A[i] = Float16(
            (Float64(Int(_next_rand(rng) & 0xFFF)) / 4096.0 - 0.5) * act_scale
        )

    # Row-major dequant of the swept grid, for the reference.
    var W = List(length=N * K, fill=Float64(0))
    for t in range(T):
        for c in range(CPT):
            var base = (t * CPT + c) * MXFP8_NUM_BYTES_PER_CHUNK
            for v in range(MXFP8_NUM_ELEMENT_BYTES_PER_CHUNK):
                var row = (v % 64) // 2
                var k2 = 2 * (v // 64) + v % 2
                W[(t * 32 + row) * K + c * 128 + k2] = Float64(
                    _dequant_elem(grid.unsafe_ptr(), base, v)
                )

    var C_dev = List(length=M * N, fill=Float16(0))
    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(a_d, A)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        var a_ptr = a_d.unsafe_ptr().as_unsafe_any_origin()
        var c_ptr = c_d.unsafe_ptr().as_unsafe_any_origin()
        var b_ptr = (
            b_d.unsafe_ptr()
            .unsafe_bitcast[Scalar[DType.float16]]()
            .as_unsafe_any_origin()
        )

        dragonfly_matmul_device[
            num_cores=_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp8=True,
        ](c_ptr, a_ptr, b_ptr, Int32(M), Int32(K), Int32(N), ctx)
        ctx.synchronize()
        ctx.enqueue_copy(C_dev, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var max_abs: Float64 = 0.0
    for m in range(M):
        for n in range(N):
            var want: Float64 = 0.0
            for k in range(K):
                want += Float64(A[m * K + k]) * W[n * K + k]
            var d = abs(Float64(C_dev[m * N + n]) - want)
            if d > max_abs:
                max_abs = d
    print(
        label,
        "M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " max_abs=",
        max_abs,
        " tol=",
        tol,
    )
    if max_abs > tol:
        raise Error(label + ": mxfp8 decode sweep diverges from dequant ref")

    # This list's last use is an async copy; keep it alive past the sync.
    _ = grid^


# ===----------------------------------------------------------------------=== #
# The adapter's has_epilogue wiring for the mxfp8 GEMV fast paths.
# ===----------------------------------------------------------------------=== #


def _matmul_mxfp8_epilogue_case[M: Int, K: Int, N: Int](seed: UInt32) raises:
    """`_matmul_impl_inner[b_mxfp8=True, has_epilogue=True]` vs. the plain
    dispatch plus a per-column bias added on the host. The public `matmul()`
    epilogue overload does not forward `b_mxfp8`, so `_matmul_impl_inner` is
    called directly, mirroring `test_matmul_mxfp6.mojo`'s check 4. Uses the
    sweep grid so the fused path decodes the same byte range the plain sweep
    cases cover."""
    comptime T = ceildiv(N, 32)
    comptime CPT = ceildiv(K, 128)
    comptime GRID_BYTES = T * CPT * MXFP8_NUM_BYTES_PER_CHUNK

    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var salt = 0
    for t in range(T):
        for c in range(CPT):
            _fill_sweep_chunk(
                grid.unsafe_ptr(),
                (t * CPT + c) * MXFP8_NUM_BYTES_PER_CHUNK,
                salt,
            )
            salt += 1

    var A = List(length=M * K, fill=Float16(0))
    var bias = List(length=N, fill=Float16(0))
    var c_plain = List(length=M * N, fill=Float16(0))
    var c_epi = List(length=M * N, fill=Float16(0))
    var rng = seed
    for i in range(M * K):
        A[i] = Float16(
            (Float64(Int(_next_rand(rng) & 0xFFF)) / 4096.0 - 0.5)
            * (1.0 / 4096.0)
        )
    for n in range(N):
        bias[n] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 0.2 - 0.1
        )

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var bias_d = ctx.enqueue_create_buffer[.float16](N)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(a_d, A)
        ctx.enqueue_copy(b_d, grid)
        ctx.enqueue_copy(bias_d, bias)
        ctx.synchronize()

        var a_ptr = a_d.unsafe_ptr().as_unsafe_any_origin()
        var c_ptr = c_d.unsafe_ptr().as_unsafe_any_origin()
        var b_ptr = (
            b_d.unsafe_ptr()
            .unsafe_bitcast[Scalar[DType.float16]]()
            .as_unsafe_any_origin()
        )
        var bias_p = bias_d.unsafe_ptr()

        dragonfly_matmul_device[
            num_cores=_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp8=True,
        ](c_ptr, a_ptr, b_ptr, Int32(M), Int32(K), Int32(N), ctx)
        ctx.synchronize()
        ctx.enqueue_copy(c_plain, c_d)
        ctx.synchronize()

        ctx.enqueue_copy(c_d, c_epi)
        ctx.synchronize()

        def bias_epilogue[
            w: SIMDLength, ot: DType
        ](row: Int, col: Int, val: SIMD[ot, w]) {var bias_p} -> SIMD[ot, w]:
            var bp = bias_p.unsafe_bitcast[Scalar[ot]]()
            return val + bp.unsafe_load[width=w](col)

        _matmul_impl_inner[DType.float16, _NUM_CORES, True, True, b_mxfp8=True](
            c_ptr, a_ptr, b_ptr, M, K, N, bias_epilogue, ctx
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_epi, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = bias_d^
        _ = c_d^

    var max_abs: Float64 = 0.0
    for m in range(M):
        for n in range(N):
            var want = Float64(c_plain[m * N + n]) + Float64(bias[n])
            var d = abs(Float64(c_epi[m * N + n]) - want)
            if d > max_abs:
                max_abs = d
    var tol = Float64(0.01)
    print(
        "matmul_mxfp8_epilogue_case M=",
        M,
        " K=",
        K,
        " N=",
        N,
        " max_abs=",
        max_abs,
        " tol=",
        tol,
    )
    if max_abs > tol:
        raise Error(
            "_matmul_impl_inner[b_mxfp8=True, has_epilogue=True] diverges"
            " from the plain dispatch plus host bias beyond fp16 rounding"
            " tolerance"
        )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = grid^
    _ = A^


# ===----------------------------------------------------------------------=== #
# The M3.1 per-SoC MXFP8 linear dims (TP=8), all chunk-exact.
# ===----------------------------------------------------------------------=== #


def test_decode_q_projection() raises:
    _matmul_mxfp8_case[1, 6144, 1024]("mxfp8 decode Q proj", 61.44)


def test_decode_o_projection() raises:
    _matmul_mxfp8_case[1, 1024, 6144]("mxfp8 decode O proj", 10.24)


def test_decode_shared_gate_up() raises:
    _matmul_mxfp8_case[1, 6144, 384]("mxfp8 decode shared gate/up", 61.44)


def test_decode_shared_down() raises:
    _matmul_mxfp8_case[1, 384, 6144]("mxfp8 decode shared down", 3.84)


def test_decode_dense_gate_up() raises:
    _matmul_mxfp8_case[1, 6144, 1536]("mxfp8 decode dense gate/up", 61.44)


def test_decode_dense_down() raises:
    _matmul_mxfp8_case[1, 1536, 6144]("mxfp8 decode dense down", 15.36)


def test_band_dense_gate_up() raises:
    """M=4 inside the batched-GEMV band at a real dense shape; the assertion
    pins that this case actually exercises the batched kernel."""
    if not gemv_mxfp8_batch_band_applies(4, 6144, 1536):
        raise Error("M=4 at K=6144 N=1536 should sit inside the mxfp8 band")
    _matmul_mxfp8_case[4, 6144, 1536]("mxfp8 band dense gate/up", 61.44)


def test_band_ceiling_dense_gate_up() raises:
    """M=8, the band's ceiling and the router's widest decode row count, on
    the batched kernel's top comptime specialization; M=9 must decline."""
    if not gemv_mxfp8_batch_band_applies(8, 6144, 1536):
        raise Error("M=8 at K=6144 N=1536 should sit inside the mxfp8 band")
    if gemv_mxfp8_batch_band_applies(9, 6144, 1536):
        raise Error("M=9 should decline the mxfp8 band to the tiled path")
    _matmul_mxfp8_case[8, 6144, 1536]("mxfp8 band ceiling dense gate/up", 61.44)


def test_prefill_dense_gate_up() raises:
    """Prefill chunk M: past the band, so the tiled fixed-grid arm runs."""
    if gemv_mxfp8_batch_band_applies(512, 6144, 1536):
        raise Error("M=512 should decline the mxfp8 band to the tiled path")
    _matmul_mxfp8_case[512, 6144, 1536]("mxfp8 prefill dense gate/up", 61.44)


def test_prefill_dense_down() raises:
    """The down-shape prefill: a single-K-tile tiled solve (K=1536 divides no
    128-multiple KC under the cap other than itself)."""
    if gemv_mxfp8_batch_band_applies(512, 1536, 6144):
        raise Error("M=512 should decline the mxfp8 band to the tiled path")
    _matmul_mxfp8_case[512, 1536, 6144]("mxfp8 prefill dense down", 15.36)


def test_ragged_tails_gemv() raises:
    """K=96 pads inside one 128-wide chunk (the chunk's unused scale slots
    hold the decodable filler), N=150 leaves a partial row-tile -- through
    the M=1 GEMV."""
    _matmul_mxfp8_case[1, 96, 150]("mxfp8 ragged tails gemv", 0.96)


def test_ragged_tails_band() raises:
    if not gemv_mxfp8_batch_band_applies(4, 96, 150):
        raise Error("M=4 at K=96 N=150 should sit inside the mxfp8 band")
    _matmul_mxfp8_case[4, 96, 150]("mxfp8 ragged tails band", 0.96)


def test_ragged_tails_tiled() raises:
    """The same ragged geometry past the band, so the tiled arm eats the
    ragged N (partial last row-tile) and ragged K (partial-chunk decode)."""
    if gemv_mxfp8_batch_band_applies(16, 96, 150):
        raise Error("M=16 should decline the mxfp8 band to the tiled path")
    _matmul_mxfp8_case[16, 96, 150]("mxfp8 ragged tails tiled", 0.96)


def test_scale_sweep_gemv() raises:
    _matmul_mxfp8_sweep_case[1, 1024, 1024]("mxfp8 scale sweep gemv", 0.25)


def test_scale_sweep_band() raises:
    if not gemv_mxfp8_batch_band_applies(4, 1024, 1024):
        raise Error("M=4 at K=1024 N=1024 should sit inside the mxfp8 band")
    _matmul_mxfp8_sweep_case[4, 1024, 1024]("mxfp8 scale sweep band", 0.25)


def test_scale_sweep_tiled() raises:
    """Past the band at the swept grid. Looser than the GEMV arms: the tiled
    backend's HMX crouton accumulate adds rounding the fp32 GEMV does not."""
    if gemv_mxfp8_batch_band_applies(16, 1024, 1024):
        raise Error("M=16 should decline the mxfp8 band to the tiled path")
    _matmul_mxfp8_sweep_case[16, 1024, 1024]("mxfp8 scale sweep tiled", 1.0)


def test_mxfp8_epilogue_single_row() raises:
    _matmul_mxfp8_epilogue_case[1, 256, 256](0xB1450001)


def test_mxfp8_epilogue_batched() raises:
    """M=4 sits inside the mxfp8 band, so this exercises the batched-epilogue
    wiring through `_matmul_impl_inner`."""
    _matmul_mxfp8_epilogue_case[4, 256, 256](0xB1450004)


def main() raises:
    test_decode_q_projection()
    test_decode_o_projection()
    test_decode_shared_gate_up()
    test_decode_shared_down()
    test_decode_dense_gate_up()
    test_decode_dense_down()
    test_band_dense_gate_up()
    test_band_ceiling_dense_gate_up()
    test_prefill_dense_gate_up()
    test_prefill_dense_down()
    test_ragged_tails_gemv()
    test_ragged_tails_band()
    test_ragged_tails_tiled()
    test_scale_sweep_gemv()
    test_scale_sweep_band()
    test_scale_sweep_tiled()
    test_mxfp8_epilogue_single_row()
    test_mxfp8_epilogue_batched()
    print("All matmul.mxfp8 dispatch tests passed.")
