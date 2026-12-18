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
"""`gemv_mxfp6_kernel` against an exact CPU reference.

The grid is assembled from 6-bit codes and E8M0 scale bytes written straight
into the positions the format defines, so the reference weight
`grid(code) * 2 ** (scale_byte - 127)` owes nothing to the device's decode
path: a wrong lane order, a wrong scale-to-row mapping, or a wrong row-tile
placement all fail here rather than cancelling out.

Shapes cover a ragged N (a row-tile whose top rows are past the real N), a K
that does not fill its last chunk (so the kernel's zeroing of the staged
activation tail is what keeps the grid's filler out of the result), and enough
row-tiles that every NSP and every HVX thread gets work.
"""

from std.math import ceildiv, exp2
from std.memory import bitcast
from std.testing import TestSuite, assert_false, assert_true
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.elemwise import gelu_gate_up_prod
from builtin_kernels.qaic.gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_batched_kernel,
    gemv_mxfp6_early_kernel,
    gemv_mxfp6_gelu_gate_up,
    gemv_mxfp6_issue_first,
    gemv_mxfp6_kernel,
)
from builtin_kernels.qaic.matmul.adapter import (
    gemv_mxfp6_batch_band_applies,
    matmul,
)
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from qaic_max.qshim import INVALID_UDMA_HANDLE

comptime NUM_CORES: Int = 16
comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125
comptime LOSS_SCALE_RECIP: Int = 256
comptime GELU_SCALE: Float64 = 1.0 / Float64(LOSS_SCALE_RECIP)


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _grid_times_pow2(code: Int, e2: Int) -> Float16:
    """E2M3 grid value of `code` times `2 ** e2`, rounded once to fp16."""
    var s = code >> 5
    var e = (code >> 3) & 3
    var m = code & 7
    var v: Float32
    if e == 0:
        v = Float32(m) / 8.0
    else:
        v = exp2(Float32(e - 1)) * (1.0 + Float32(m) / 8.0)
    if s != 0:
        v = -v
    return Float16(v * exp2(Float32(e2)))


@inline(.never)
def _early_gemv_kernel[
    num_cores: Int, win_chunks: Int, issue: Bool
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
):
    var first = INVALID_UDMA_HANDLE
    comptime if issue:
        first = gemv_mxfp6_issue_first[num_cores, win_chunks](B, K, N)
    gemv_mxfp6_early_kernel[num_cores, win_chunks](C, A, B, K, N, first)


def _check[
    K: Int, N: Int, win_chunks: Int, early: Int = 0
](seed: UInt32) raises:
    """`early` 1 runs the early-round dealing with each worker issuing its
    own early window, 2 with `gemv_mxfp6_issue_first` issuing it first; both
    must match the plain kernel to the bit."""
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    var a_host = List(length=K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var want = List(length=N, fill=Float32(0))
    var got = List(length=N, fill=Float16(0))
    var got_plain = List(length=N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng = seed
    for k in range(K):
        a_host[k] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )

    for t in range(T):
        for ci in range(CPT):
            var base = t * TILE_BYTES + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for row in range(TILE_ROWS):
                for kl in range(CHUNK_K):
                    codes[64 * (kl // 2) + 2 * row + (kl % 2)] = UInt8(
                        _next_rand(rng) & 63
                    )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(CHUNK_SCALES),
            )

            for row in range(TILE_ROWS):
                var n = t * TILE_ROWS + row
                if n >= N:
                    break
                var acc: Float32 = 0.0
                for kl in range(CHUNK_K):
                    var k = ci * CHUNK_K + kl
                    if k >= K:
                        break
                    var pos = 64 * (kl // 2) + 2 * row + (kl % 2)
                    var x = Int(grid[base + 32 * (kl // 32) + row])
                    acc += Float32(a_host[k]) * Float32(
                        _grid_times_pow2(Int(codes[pos]), x - 127)
                    )
                want[n] += acc

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()
        comptime npu_fn = gemv_mxfp6_kernel[
            num_cores=NUM_CORES, win_chunks=win_chunks
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[npu_fn](),
            c_d.unsafe_ptr().as_unsafe_any_origin(),
            a_d.unsafe_ptr().as_unsafe_any_origin(),
            b_d.unsafe_ptr().as_unsafe_any_origin(),
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got_plain, c_d)
        ctx.synchronize()
        comptime if early > 0:
            comptime early_fn = _early_gemv_kernel[
                NUM_CORES, win_chunks, early == 2
            ]
            var poison = List(length=N, fill=Float16(7))
            ctx.enqueue_copy(c_d, poison)
            ctx.synchronize()
            # This list's last use is an async copy; keep it alive past the
            # sync.
            _ = poison^
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                ctx.compile_function[early_fn](),
                c_d.unsafe_ptr().as_unsafe_any_origin(),
                a_d.unsafe_ptr().as_unsafe_any_origin(),
                b_d.unsafe_ptr().as_unsafe_any_origin(),
                K,
                N,
            )
            ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var bits_differ = 0
    for n in range(N):
        if bitcast[DType.uint16, 1](got[n]) != bitcast[DType.uint16, 1](
            got_plain[n]
        ):
            bits_differ += 1

    var max_ref: Float64 = 0.0
    var max_err: Float64 = 0.0
    for n in range(N):
        if abs(Float64(want[n])) > max_ref:
            max_ref = abs(Float64(want[n]))
        var d = abs(Float64(got[n]) - Float64(want[n]))
        if d > max_err:
            max_err = d
    # The output is fp16, so the floor on any comparison is its own rounding;
    # anything structurally wrong lands orders of magnitude above this.
    var tol = max_ref * 0.005
    print(
        "K=",
        K,
        "N=",
        N,
        "early=",
        early,
        "max|out|=",
        max_ref,
        "max_err=",
        max_err,
        "bits_differ=",
        bits_differ,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^
    assert_true(
        max_err <= tol, "gemv_mxfp6 output does not match the reference"
    )
    assert_true(
        bits_differ == 0, "the early-round dealing changes gemv_mxfp6's output"
    )


def test_gelu_gate_up_fold() raises:
    """The folded activation must not change what the K-loop reads.

    `fold_gelu_gate_up` stages `gelu(gate) * (up * scale)` in scratch instead of
    copying a plain activation in. Running the same grid both ways -- folded,
    and unfolded over a `prod` the standalone kernel materialized in DDR --
    isolates exactly that difference, and both share
    `_gelu_gate_up_prod_row`, so agreement has to be bit-for-bit. The unfolded
    path is already checked against an exact CPU reference above.
    """
    comptime K = 1024
    comptime N = 2048
    comptime WIN = 4
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime GRID_BYTES = T * CPT * CHUNK_BYTES

    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var gate_up = List(length=2 * K, fill=Float16(0))
    var c_fold = List(length=N, fill=Float16(0))
    var c_ref = List(length=N, fill=Float16(0))

    var rng: UInt32 = 0x5A5A5A5
    # Gate half spans the sign change so the activation is actually exercised.
    for k in range(K):
        gate_up[k] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 6.0 - 3.0
        )
        gate_up[K + k] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 4.0 - 2.0
        )
    for t in range(T):
        for ci in range(CPT):
            var base = t * CPT * CHUNK_BYTES + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                codes[p] = UInt8(_next_rand(rng) & 63)
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(CHUNK_SCALES),
            )

    with DeviceContext.qaic() as ctx:
        var gu_d = ctx.enqueue_create_buffer[.float16](2 * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](N)
        var prod_d = ctx.enqueue_create_buffer[.float16](K)
        ctx.enqueue_copy(gu_d, gate_up)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

        # Through the same launcher `matmul.mxfp6` uses when folding, so
        # the wrapper's own launch geometry is covered too.
        gemv_mxfp6_gelu_gate_up[
            num_cores=NUM_CORES, gelu_scale=GELU_SCALE, win_chunks=WIN
        ](
            c_p,
            gu_d.unsafe_ptr().as_unsafe_any_origin(),
            b_p,
            K,
            N,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_fold, c_d)
        ctx.synchronize()

        gelu_gate_up_prod[num_cores=NUM_CORES, gelu_scale=GELU_SCALE](
            prod_d.unsafe_ptr().as_unsafe_any_origin(),
            gu_d.unsafe_ptr().as_unsafe_any_origin(),
            1,
            K,
            ctx,
        )
        ctx.synchronize()
        comptime plain = gemv_mxfp6_kernel[num_cores=NUM_CORES, win_chunks=WIN]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[plain](),
            c_p,
            prod_d.unsafe_ptr().as_unsafe_any_origin(),
            b_p,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_ref, c_d)
        ctx.synchronize()
        _ = gu_d^
        _ = b_d^
        _ = c_d^
        _ = prod_d^

    var differing = 0
    var nonzero = 0
    for n in range(N):
        if c_fold[n] != c_ref[n]:
            differing += 1
        if c_ref[n] != Float16(0):
            nonzero += 1
    print("fold vs materialized prod: differing", differing, "nonzero", nonzero)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = grid^
    _ = gate_up^
    assert_true(nonzero > N // 2, "reference output is mostly zero")
    assert_true(differing == 0, "folded activation changed the gemv result")


def _check_batched[
    K: Int, N: Int, M: Int, win_chunks: Int
](seed: UInt32) raises:
    """`gemv_mxfp6_batched_kernel` at `M` rows: exact reference, then identity.

    Two claims, and the second is the one speculative decode rests on. Against
    the CPU reference the batched kernel has to be as accurate as the M=1 one.
    Against `M` separate M=1 launches it has to be *equal*, element for
    element: a verify forward that disagreed with what sequential decode would
    have produced would stop the speculation being lossless, and sharing the
    weight stream across rows is exactly the kind of change that could perturb
    an accumulation order.
    """
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    var a_host = List(length=M * K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var want = List(length=M * N, fill=Float32(0))
    var got = List(length=M * N, fill=Float16(0))
    var got_seq = List(length=M * N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng = seed
    for i in range(M * K):
        a_host[i] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )

    for t in range(T):
        for ci in range(CPT):
            var base = t * TILE_BYTES + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for row in range(TILE_ROWS):
                for kl in range(CHUNK_K):
                    codes[64 * (kl // 2) + 2 * row + (kl % 2)] = UInt8(
                        _next_rand(rng) & 63
                    )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(CHUNK_SCALES),
            )

            for row in range(TILE_ROWS):
                var n = t * TILE_ROWS + row
                if n >= N:
                    break
                for m in range(M):
                    var acc: Float32 = 0.0
                    for kl in range(CHUNK_K):
                        var k = ci * CHUNK_K + kl
                        if k >= K:
                            break
                        var pos = 64 * (kl // 2) + 2 * row + (kl % 2)
                        var x = Int(grid[base + 32 * (kl // 32) + row])
                        acc += Float32(a_host[m * K + k]) * Float32(
                            _grid_times_pow2(Int(codes[pos]), x - 127)
                        )
                    want[m * N + n] += acc

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

        comptime batched = gemv_mxfp6_batched_kernel[
            num_cores=NUM_CORES, M=M, win_chunks=win_chunks
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[batched](),
            c_p,
            a_p,
            b_p,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()

        # The same weights and the same activation rows, one row per launch.
        comptime single = gemv_mxfp6_kernel[
            num_cores=NUM_CORES, win_chunks=win_chunks
        ]
        var compiled_single = ctx.compile_function[single]()
        for m in range(M):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                compiled_single,
                c_p.unsafe_offset(m * N),
                a_p.unsafe_offset(m * K),
                b_p,
                K,
                N,
            )
        ctx.synchronize()
        ctx.enqueue_copy(got_seq, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var max_ref: Float64 = 0.0
    var max_err: Float64 = 0.0
    var differing = 0
    for i in range(M * N):
        if abs(Float64(want[i])) > max_ref:
            max_ref = abs(Float64(want[i]))
        var d = abs(Float64(got[i]) - Float64(want[i]))
        if d > max_err:
            max_err = d
        if got[i] != got_seq[i]:
            differing += 1
    var tol = max_ref * 0.005
    print(
        "K=",
        K,
        "N=",
        N,
        "M=",
        M,
        "max|out|=",
        max_ref,
        "max_err=",
        max_err,
        "differing from M x M=1 launches=",
        differing,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^
    assert_true(
        max_err <= tol,
        "gemv_mxfp6_batched output does not match the reference",
    )
    assert_true(
        differing == 0,
        "gemv_mxfp6_batched is not bit-identical to M separate M=1 launches",
    )


def test_single_tile_per_thread() raises:
    _check[256, 2048, 2](0x1234567)


def test_ragged_n() raises:
    _check[256, 2000, 2](0x2345678)


def test_partial_last_chunk() raises:
    _check[192, 1024, 2](0x3456789)


def test_multi_window_decode_k() raises:
    _check[5376, 1024, 6](0x456789A)


def test_early_round_fewer_tiles_than_round() raises:
    # 32 tiles, fewer than the 56 of the early round: cores 0 and 15 idle.
    _check[2816, 1024, MXFP6_GEMV_WIN_CHUNKS, 2](0xEA51001)


def test_early_round_sliding_qkv() raises:
    _check[2816, 4096, MXFP6_GEMV_WIN_CHUNKS, 2](0xEA51002)
    _check[2816, 4096, MXFP6_GEMV_WIN_CHUNKS, 1](0xEA51003)


def test_early_round_global_qkv() raises:
    _check[2816, 4608, MXFP6_GEMV_WIN_CHUNKS, 2](0xEA51004)


def test_early_round_ragged_multi_window() raises:
    # Several windows per tile: only window 0 lands in the early slot.
    _check[2816, 2000, 6, 2](0xEA51005)
    _check[2816, 2000, 6, 1](0xEA51006)


def test_batched_one_row() raises:
    """M=1 through the batched body: the two kernels must not have drifted."""
    _check_batched[256, 2048, 1, 2](0x51A0001)


def test_batched_two_rows() raises:
    _check_batched[256, 2048, 2, 2](0x51A0002)


def test_batched_ragged_n() raises:
    _check_batched[256, 2000, 4, 2](0x51A0004)


def test_batched_partial_last_chunk() raises:
    """Each row's staged tail is zeroed separately, so a ragged K needs M rows.
    """
    _check_batched[192, 1024, 4, 2](0x51A0184)


def test_batched_multi_window_decode_k() raises:
    _check_batched[5376, 1024, 8, 6](0x51A0008)


def _check_batched_fold[
    K: Int, N: Int, M: Int, win_chunks: Int
](seed: UInt32) raises:
    """Folded batched GEMV against `M` separate folded M=1 launches.

    The fold is per-row and pointwise, so batching it must not move a single
    bit: both arrangements run `_gelu_gate_up_prod_row` over the same row with
    the same scale and then the same accumulation. Equality is the gate a
    verify forward needs, and the folded path is where it is easiest to lose
    -- the activation each row reduces against is now computed rather than
    copied.
    """
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime GRID_BYTES = T * CPT * CHUNK_BYTES

    var gate_up = List(length=M * 2 * K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var got = List(length=M * N, fill=Float16(0))
    var got_seq = List(length=M * N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng = seed
    # Gate half spans the sign change so the activation is actually exercised.
    for m in range(M):
        for k in range(K):
            gate_up[m * 2 * K + k] = Float16(
                Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 6.0 - 3.0
            )
            gate_up[m * 2 * K + K + k] = Float16(
                Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 4.0 - 2.0
            )
    for t in range(T):
        for ci in range(CPT):
            var base = (t * CPT + ci) * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                codes[p] = UInt8(_next_rand(rng) & 63)
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(CHUNK_SCALES),
            )

    with DeviceContext.qaic() as ctx:
        var gu_d = ctx.enqueue_create_buffer[.float16](M * 2 * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(gu_d, gate_up)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        var gu_p = gu_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

        comptime folded = gemv_mxfp6_batched_kernel[
            num_cores=NUM_CORES,
            M=M,
            win_chunks=win_chunks,
            fold_gelu_gate_up=True,
            gelu_scale=GELU_SCALE,
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[folded](),
            c_p,
            gu_p,
            b_p,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()

        for m in range(M):
            gemv_mxfp6_gelu_gate_up[
                num_cores=NUM_CORES,
                gelu_scale=GELU_SCALE,
                win_chunks=win_chunks,
            ](
                c_p.unsafe_offset(m * N),
                gu_p.unsafe_offset(m * 2 * K),
                b_p,
                K,
                N,
                ctx,
            )
        ctx.synchronize()
        ctx.enqueue_copy(got_seq, c_d)
        ctx.synchronize()
        _ = gu_d^
        _ = b_d^
        _ = c_d^

    var differing = 0
    var nonzero = 0
    for i in range(M * N):
        if got[i] != got_seq[i]:
            differing += 1
        if got_seq[i] != Float16(0):
            nonzero += 1
    print(
        "folded K=",
        K,
        "N=",
        N,
        "M=",
        M,
        ": differing",
        differing,
        "nonzero",
        nonzero,
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = gate_up^
    _ = grid^
    assert_true(nonzero > (M * N) // 2, "reference output is mostly zero")
    assert_true(
        differing == 0,
        "folded batched GEMV is not bit-identical to M folded M=1 launches",
    )


def test_batched_fold_two_rows() raises:
    _check_batched_fold[256, 2048, 2, 2](0xF01D002)


def test_batched_fold_verify_shape() raises:
    """M=4 at the real down-projection K, the shape the band exists for."""
    _check_batched_fold[5376, 1024, 4, 6](0xF01D004)


def test_band_declines_when_scratch_will_not_fit() raises:
    """An over-budget K has to leave the band, not trip an assert inside it.

    The kernel stages `M` activation rows in VTCM, so a K large enough would
    overrun that region -- and silently, since the kernel's own check is a
    `debug_assert` that the default assert level compiles out. The predicate
    is what has to catch it, by declining to the tiled path. No device work
    here: this is the host dispatch decision on its own.
    """
    # A real projection at the top of the band stays in it.
    assert_true(
        gemv_mxfp6_batch_band_applies(5, 5376, 5376),
        "the band must still accept the shapes it was measured on",
    )
    # Same shape, same M, K large enough that the staged rows do not fit.
    assert_false(
        gemv_mxfp6_batch_band_applies(5, 1000000, 5376),
        "an over-budget K must decline to the tiled path",
    )
    # The measured bounds themselves, pinned so they cannot drift silently.
    assert_false(
        gemv_mxfp6_batch_band_applies(6, 5376, 5376), "M=6 is outside the band"
    )
    assert_false(
        gemv_mxfp6_batch_band_applies(4, 5376, 10752),
        "N=10752 is outside the band",
    )
    # The folded variant stages a `2 * K` landing area on top, and its fold
    # helper has no scalar tail, so it carries both a larger budget and a K
    # constraint the unfolded one does not.
    assert_true(
        gemv_mxfp6_batch_band_applies[fold_gelu_gate_up=True](4, 5376, 5376),
        "the folded down projection at the verify shape must be in band",
    )
    assert_false(
        gemv_mxfp6_batch_band_applies[fold_gelu_gate_up=True](
            4, 5376 + 32, 5376
        ),
        "a K the fold cannot vectorize must decline",
    )


@inline(.never)
def gemv_mxfp6_bias_kernel[
    num_cores: Int,
    win_chunks: Int,
](
    C: MutPointer[Float16, MutUnsafeAnyOrigin],
    A: MutPointer[Float16, MutUnsafeAnyOrigin],
    B: MutPointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    bias: MutPointer[Float16, MutUnsafeAnyOrigin],
):
    """`gemv_mxfp6_kernel` with a bias closure that reads `col`, mirroring
    linear.mojo's production bias_epilogue. `_check` and `_check_batched`
    above run only the identity epilogue, so this (and
    `gemv_mxfp6_batched_bias_kernel` below) is the first coverage of that
    path for the MXFP6 GEMV kernels.
    """

    @__allow_legacy_any_origin_fields
    def bias_epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {var bias} -> SIMD[ot, w]:
        return val + bias.unsafe_bitcast[Scalar[ot]]().unsafe_load[width=w](col)

    gemv_mxfp6_kernel[num_cores=num_cores, win_chunks=win_chunks](
        C, A, B, K, N, bias_epilogue
    )


@inline(.never)
def gemv_mxfp6_batched_bias_kernel[
    num_cores: Int,
    M: Int,
    win_chunks: Int,
](
    C: MutPointer[Float16, MutUnsafeAnyOrigin],
    A: MutPointer[Float16, MutUnsafeAnyOrigin],
    B: MutPointer[UInt8, MutUnsafeAnyOrigin],
    K: Int,
    N: Int,
    bias: MutPointer[Float16, MutUnsafeAnyOrigin],
):
    """The batched sibling of `gemv_mxfp6_bias_kernel`. At M > 1 the bias
    closure's `row` argument is nonzero for every row past the first, so --
    unlike the M=1 kernel above -- this alone is sensitive to a row/col
    argument-order bug in the batched epilogue call site.
    """

    @__allow_legacy_any_origin_fields
    def bias_epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {var bias} -> SIMD[ot, w]:
        return val + bias.unsafe_bitcast[Scalar[ot]]().unsafe_load[width=w](col)

    gemv_mxfp6_batched_kernel[num_cores=num_cores, M=M, win_chunks=win_chunks](
        C, A, B, K, N, bias_epilogue
    )


def _check_bias_epilogue[K: Int, N: Int, win_chunks: Int](seed: UInt32) raises:
    """`gemv_mxfp6_kernel` with a bias epilogue (M=1) vs. the plain kernel plus
    a per-column bias added on the host.

    Sidesteps rebuilding the exact CPU MXFP6-decode reference `_check` uses
    (the plain kernel already stands in for it there); comparing the fused
    output to the plain output plus a host-added bias isolates exactly what
    the epilogue adds, which is what this coverage is for.
    """
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    var a_host = List(length=K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var bias_host = List(length=N, fill=Float16(0))
    var c_plain = List(length=N, fill=Float16(0))
    var c_epi = List(length=N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng = seed
    for k in range(K):
        a_host[k] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )
    for n in range(N):
        bias_host[n] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 0.2 - 0.1
        )
    for t in range(T):
        for ci in range(CPT):
            var base = t * TILE_BYTES + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                codes[p] = UInt8(_next_rand(rng) & 63)
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(CHUNK_SCALES),
            )

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var bias_d = ctx.enqueue_create_buffer[.float16](N)
        var c_d = ctx.enqueue_create_buffer[.float16](N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.enqueue_copy(bias_d, bias_host)
        ctx.synchronize()

        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var bias_p = bias_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

        comptime plain = gemv_mxfp6_kernel[
            num_cores=NUM_CORES, win_chunks=win_chunks
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[plain](),
            c_p,
            a_p,
            b_p,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_plain, c_d)
        ctx.synchronize()

        comptime fused = gemv_mxfp6_bias_kernel[
            num_cores=NUM_CORES, win_chunks=win_chunks
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[fused](),
            c_p,
            a_p,
            b_p,
            K,
            N,
            bias_p,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_epi, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = bias_d^
        _ = c_d^

    var max_err: Float64 = 0.0
    for n in range(N):
        var want = Float64(c_plain[n]) + Float64(bias_host[n])
        var d = abs(Float64(c_epi[n]) - want)
        if d > max_err:
            max_err = d
    var tol = Float64(0.01)
    print("K=", K, "N=", N, "bias-epilogue max_err=", max_err)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^
    assert_true(
        max_err <= tol,
        (
            "gemv_mxfp6 bias-epilogue diverges from plain output + bias beyond"
            " fp16 rounding tolerance"
        ),
    )


def _check_batched_bias_epilogue[
    K: Int, N: Int, M: Int, win_chunks: Int
](seed: UInt32) raises:
    """`gemv_mxfp6_batched_kernel` with a bias epilogue at an `M` inside the
    batched band vs. the plain batched kernel plus a per-column bias added on
    the host. Same shortcut as `_check_bias_epilogue`, but at M > 1 -- see
    `gemv_mxfp6_batched_bias_kernel`'s docstring for why that is what actually
    exercises the row/col argument order.
    """
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    var a_host = List(length=M * K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var bias_host = List(length=N, fill=Float16(0))
    var c_plain = List(length=M * N, fill=Float16(0))
    var c_epi = List(length=M * N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng = seed
    for i in range(M * K):
        a_host[i] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )
    for n in range(N):
        bias_host[n] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 0.2 - 0.1
        )
    for t in range(T):
        for ci in range(CPT):
            var base = t * TILE_BYTES + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                codes[p] = UInt8(_next_rand(rng) & 63)
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(CHUNK_SCALES),
            )

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var bias_d = ctx.enqueue_create_buffer[.float16](N)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.enqueue_copy(bias_d, bias_host)
        ctx.synchronize()

        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var bias_p = bias_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

        comptime plain = gemv_mxfp6_batched_kernel[
            num_cores=NUM_CORES, M=M, win_chunks=win_chunks
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[plain](),
            c_p,
            a_p,
            b_p,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_plain, c_d)
        ctx.synchronize()

        comptime fused = gemv_mxfp6_batched_bias_kernel[
            num_cores=NUM_CORES, M=M, win_chunks=win_chunks
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            ctx.compile_function[fused](),
            c_p,
            a_p,
            b_p,
            K,
            N,
            bias_p,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_epi, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = bias_d^
        _ = c_d^

    var max_err: Float64 = 0.0
    for m in range(M):
        for n in range(N):
            var want = Float64(c_plain[m * N + n]) + Float64(bias_host[n])
            var d = abs(Float64(c_epi[m * N + n]) - want)
            if d > max_err:
                max_err = d
    var tol = Float64(0.01)
    print("K=", K, "N=", N, "M=", M, "bias-epilogue max_err=", max_err)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^
    assert_true(
        max_err <= tol,
        (
            "gemv_mxfp6_batched bias-epilogue diverges from plain output + bias"
            " beyond fp16 rounding tolerance"
        ),
    )


def test_bias_epilogue_single_row() raises:
    _check_bias_epilogue[256, 2048, 2](0x51A0B145)


def test_batched_bias_epilogue() raises:
    """M=4 is inside the MXFP6 batched band (`_GEMV_MXFP6_BATCH_M_MAX`=5)."""
    _check_batched_bias_epilogue[256, 2048, 4, 2](0x51A0B146)


def test_dispatch_reaches_batched_gemv() raises:
    """`matmul(b_mxfp6=True)` at a few rows has to land on the batched GEMV.

    Checked by equality rather than by tolerance, and that is what makes it a
    liveness test rather than a second correctness test: only the batched GEMV
    can reproduce `M` separate M=1 launches bit for bit. The tiled backend
    accumulates the same products differently and agrees to a tolerance, not
    exactly, so if the band ever stopped firing this fails.
    """
    comptime K = 256
    comptime N = 2048
    comptime M = 4
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime GRID_BYTES = T * CPT * CHUNK_BYTES

    var a_host = List(length=M * K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var got = List(length=M * N, fill=Float16(0))
    var got_seq = List(length=M * N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng: UInt32 = 0xD15A7C4
    for i in range(M * K):
        a_host[i] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )
    for t in range(T):
        for ci in range(CPT):
            var base = (t * CPT + ci) * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                codes[p] = UInt8(_next_rand(rng) & 63)
                e2m3[p] = codes[p] << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr()
                .unsafe_offset(base)
                .unsafe_offset(CHUNK_SCALES),
            )

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

        matmul[
            num_cores=NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp6=True,
        ](
            c_p,
            a_p,
            b_p.unsafe_bitcast[Float16](),
            Int32(M),
            Int32(K),
            Int32(N),
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()

        comptime single = gemv_mxfp6_kernel[
            num_cores=NUM_CORES, win_chunks=MXFP6_GEMV_WIN_CHUNKS
        ]
        var compiled_single = ctx.compile_function[single]()
        for m in range(M):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                compiled_single,
                c_p.unsafe_offset(m * N),
                a_p.unsafe_offset(m * K),
                b_p,
                K,
                N,
            )
        ctx.synchronize()
        ctx.enqueue_copy(got_seq, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var differing = 0
    var nonzero = 0
    for i in range(M * N):
        if got[i] != got_seq[i]:
            differing += 1
        if got_seq[i] != Float16(0):
            nonzero += 1
    print("dispatch at M=", M, ": differing", differing, "nonzero", nonzero)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^
    assert_true(nonzero > (M * N) // 2, "reference output is mostly zero")
    assert_true(
        differing == 0,
        "matmul(b_mxfp6) at M=4 did not reach the batched GEMV",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
