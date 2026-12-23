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
"""`gemv_mxfp6_kernel` against the tiled MXFP6 matmul at the real decode shapes.

Both read the SAME checkpoint-layout MXFP6 grid, so this is a like-for-like
comparison of two consumers of one buffer, not of two data formats.

The grid is built here from random 6-bit codes and E8M0 scale bytes placed at
the positions the format defines, then bit-packed with the shipped packer. That
makes the CPU reference exact rather than a re-quantization: each weight is
`grid(code) * 2 ** (scale_byte - 127)`, computed independently of anything the
device does, so a wrong lane order or a wrong scale-to-row mapping fails the
comparison outright. Correctness runs at every shape before any timing.

Alongside each measured time is the shape's compressed-byte floor at the
measured DDR read ceiling, so the residual (everything that is not weight
streaming) is visible rather than folded into one number.
"""

from std.math import ceildiv, exp2
from std.memory import bitcast
from std.utils import StaticTuple
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, Dim

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv_mxfp6 import (
    gemv_mxfp6_kernel,
    gemv_mxfp6_vtcm_bytes,
)
from builtin_kernels.qaic.utils import (
    DRAGONFLY_NUM_CORES,
    extract_word,
    splat_word_hf,
)
from builtin_kernels.qaic.matmul.adapter import (
    matmul,
    matmul_universal_combined_kernel,
)
from builtin_kernels.qaic.matmul.epilogue import (
    EpilogueStore,
    matmul_no_epilogue,
)
from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from builtin_kernels.qaic.matmul.matmul_universal import MATMUL_GENERIC_KIND
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from qaic_max.target import (
    npu_thread_idx,
    NPU_ALL_THREADS,
)

# Arch-aware: 16 physical NSPs on aic100, 4 on aic200. A hardcoded 16 on
# aic200 silently drops rows for tiles dealt to a logical-core id beyond the
# 4 that actually run (same failure mode documented in
# test_fa_decode_hvx_ragged_paged.mojo's `DRAGONFLY_NUM_CORES` comment).
comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200

# Measured DDR read ceiling for this part, in bytes per microsecond.
comptime DDR_BYTES_PER_US: Float64 = 108000.0

# E8M0 window the shipped chunk decoder's folded scale conversion covers, and
# which the real checkpoint's bytes sit inside.
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125

comptime NUM_ITERS: Int = 20
comptime NUM_REPS: Int = 7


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


def _median(times: MutPointer[Float64, _], n: Int) -> Float64:
    for i in range(1, n):
        var key = times.unsafe_offset(i)[]
        var j = i - 1
        while j >= 0 and times.unsafe_offset(j)[] > key:
            times.unsafe_offset(j + 1)[] = times.unsafe_offset(j)[]
            j -= 1
        times.unsafe_offset(j + 1)[] = key
    return times.unsafe_offset(n // 2)[]


@inline(.never)
def _kern_word_probe(
    src: Pointer[Int32, MutUnsafeAnyOrigin],
    dst: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """Round-trips `src[i]` through a vector register and the broadcast.

    `dst[i]` is what the inner loop would use as its activation pair for
    position `i`; it must come back equal to `src[i]`.
    """
    if UInt32(npu_thread_idx()) == UInt32(0):
        var v = src.unsafe_load[width=32](0)
        comptime for i in range(32):
            var splat = splat_word_hf(extract_word[i](v))
            dst.unsafe_offset(i)[] = bitcast[.int32, 32](splat)[7]


def _probe_word_path() raises:
    var src = List(
        length=32, fill_with=lambda (i: Int) -> Int32: Int32(0x11110000 + i * 7)
    )
    var got = List(length=32, fill=Int32(0))
    with DeviceContext.qaic() as ctx:
        var s_d = ctx.enqueue_create_buffer[.int32](32)
        var d_d = ctx.enqueue_create_buffer[.int32](32)
        ctx.enqueue_copy(s_d, src)
        ctx.synchronize()
        var s_p = s_d.unsafe_ptr().as_unsafe_any_origin()
        var d_p = d_d.unsafe_ptr().as_unsafe_any_origin()

        @__allow_legacy_any_origin_fields
        def kern() {var s_p, var d_p}:
            _kern_word_probe(s_p, d_p)

        ctx.enqueue_closure(
            ctx.compile_closure[type_of(kern)](),
            kern,
            grid_dim=Dim(1),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, d_d)
        ctx.synchronize()
        _ = s_d^
        _ = d_d^
    var bad = 0
    for i in range(32):
        if got[i] != src[i]:
            bad += 1
    print("word extract+broadcast round trip: mismatches", bad, "of 32")
    if bad != 0:
        for i in range(8):
            print(
                "   i=",
                i,
                " want=",
                src[i],
                " got=",
                got[i],
            )
    if bad != 0:
        raise Error("extract_word/splat_word_hf do not round-trip")


def _bench_one[
    K: Int,
    N: Int,
    win_chunks: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    label: String, epilogue: EpiType, launch_floor: Float64 = 0.0
) raises -> Float64:
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    print("")
    print(
        "=== ",
        label,
        " K=",
        K,
        " N=",
        N,
        " win_chunks=",
        win_chunks,
        " tiles=",
        T,
        " chunks/tile=",
        CPT,
        " grid=",
        GRID_BYTES,
        "B ===",
    )

    var a_host = List(length=K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var want = List(length=N, fill=Float32(0))
    var c_gemv = List(length=N, fill=Float16(0))
    var c_hmx = List(length=N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng: UInt32 = 0xA5C0FFEE
    for k in range(K):
        a_host[k] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )

    # Build the grid chunk by chunk, folding each chunk into the reference as
    # it is generated so the codes never have to be kept for the whole tensor.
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
                    var w = _grid_times_pow2(Int(codes[pos]), x - 127)
                    acc += Float32(a_host[k]) * Float32(w)
                want[n] += acc

    var max_ref: Float32 = 0.0
    for n in range(N):
        if abs(want[n]) > max_ref:
            max_ref = abs(want[n])
    var tol = Float64(max_ref) * 0.005

    var vtcm_needed = gemv_mxfp6_vtcm_bytes[win_chunks](K)
    print("  gemv scratch bytes:", vtcm_needed)

    # ---- GEMV: correctness, then timing ---------------------------------
    var t_gemv: Float64 = 0.0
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
        var compiled = ctx.compile_function[npu_fn]()
        var c_ptr = c_d.unsafe_ptr().as_unsafe_any_origin()
        var a_ptr = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_ptr = b_d.unsafe_ptr().as_unsafe_any_origin()

        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            compiled,
            c_ptr,
            a_ptr,
            b_ptr,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_gemv, c_d)
        ctx.synchronize()

        # Batch the launches and synchronize once: a synchronize per launch
        # charges every iteration the un-amortized host dispatch cost, which
        # is far larger than any of these kernel bodies.
        var times = List(length=NUM_REPS, fill=Float64(0))
        for _ in range(NUM_ITERS):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                compiled,
                c_ptr,
                a_ptr,
                b_ptr,
                K,
                N,
            )
        ctx.synchronize()
        for r in range(NUM_REPS):
            var t0 = perf_counter_ns()
            for _ in range(NUM_ITERS):
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=NUM_CORES),
                    compiled,
                    c_ptr,
                    a_ptr,
                    b_ptr,
                    K,
                    N,
                )
            ctx.synchronize()
            times[r] = (
                Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
            )
        t_gemv = _median(times.unsafe_ptr(), NUM_REPS)
        _ = a_d^
        _ = b_d^
        _ = c_d^

    # ---- Tiled MXFP6 matmul on the same grid ----------------------------
    # Invoked directly rather than through `matmul()`, which now routes M=1
    # to the GEMV -- this has to stay the pre-change baseline.
    var t_hmx: Float64 = 0.0
    with DeviceContext.qaic() as ctx2:
        var a_d = ctx2.enqueue_create_buffer[.float16](K)
        var b_d = ctx2.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx2.enqueue_create_buffer[.float16](N)
        ctx2.enqueue_copy(a_d, a_host)
        ctx2.enqueue_copy(b_d, grid)
        ctx2.synchronize()

        comptime M_PAD = 32
        comptime K_PAD = ceildiv(K, 32) * 32
        comptime N_PAD = ceildiv(N, 32) * 32
        var p = get_matmul_params_generic[.float16](M_PAD, N_PAD, K_PAD)

        var a_u8 = (
            a_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var b_u8 = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_u8 = (
            c_d.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
        )
        var dims = StaticTuple[Int32, 10](
            Int32(1),
            Int32(K),
            Int32(N),
            Int32(M_PAD),
            Int32(K_PAD),
            Int32(N_PAD),
            Int32(p.MC),
            Int32(p.KC),
            Int32(p.NC),
            Int32(NUM_CORES),
        )
        var epi = epilogue

        @__allow_legacy_any_origin_fields
        def kern_tiled() {var a_u8, var b_u8, var c_u8, var dims, var epi}:
            matmul_universal_combined_kernel[
                DType.float16,
                MATMUL_GENERIC_KIND,
                True,  # b_transposed
                False,  # b_packed
                False,  # b_auto_prepack
                True,  # b_mxfp6
                True,  # b_mxfp6_fixed_grid
            ](
                a_u8,
                b_u8,
                EpilogueStore(
                    c_u8.unsafe_bitcast[Scalar[DType.float16]](),
                    Int(dims[0]),
                    Int(dims[2]),
                    epi,
                ),
                dims[0],
                dims[1],
                dims[2],
                dims[3],
                dims[4],
                dims[5],
                dims[6],
                dims[7],
                dims[8],
                dims[9],
                Int32(0),
            )

        var compiled_tiled = ctx2.compile_closure[type_of(kern_tiled)]()
        ctx2.enqueue_closure(
            compiled_tiled,
            kern_tiled,
            grid_dim=Dim(NUM_CORES),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        ctx2.synchronize()
        ctx2.enqueue_copy(c_hmx, c_d)
        ctx2.synchronize()

        var times = List(length=NUM_REPS, fill=Float64(0))
        for _ in range(NUM_ITERS):
            ctx2.enqueue_closure(
                compiled_tiled,
                kern_tiled,
                grid_dim=Dim(NUM_CORES),
                block_dim=Dim(NPU_ALL_THREADS),
            )
        ctx2.synchronize()
        for r in range(NUM_REPS):
            var t0 = perf_counter_ns()
            for _ in range(NUM_ITERS):
                ctx2.enqueue_closure(
                    compiled_tiled,
                    kern_tiled,
                    grid_dim=Dim(NUM_CORES),
                    block_dim=Dim(NPU_ALL_THREADS),
                )
            ctx2.synchronize()
            times[r] = (
                Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
            )
        t_hmx = _median(times.unsafe_ptr(), NUM_REPS)
        _ = a_d^
        _ = b_d^
        _ = c_d^

    # ---- The op-level dispatch, to confirm M=1 now reaches the GEMV -------
    var c_disp = List(length=N, fill=Float16(0))
    var t_disp: Float64 = 0.0
    with DeviceContext.qaic() as ctx3:
        var a_d = ctx3.enqueue_create_buffer[.float16](K)
        var b_d = ctx3.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx3.enqueue_create_buffer[.float16](N)
        ctx3.enqueue_copy(a_d, a_host)
        ctx3.enqueue_copy(b_d, grid)
        ctx3.synchronize()
        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = (
            b_d.unsafe_ptr().unsafe_bitcast[Float16]().as_unsafe_any_origin()
        )
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()
        for _ in range(NUM_ITERS):
            matmul[
                num_cores=NUM_CORES,
                tile_mode=1,
                b_transposed=True,
                b_mxfp6=True,
            ](c_p, a_p, b_p, Int32(1), Int32(K), Int32(N), ctx3)
        ctx3.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(NUM_ITERS):
            matmul[
                num_cores=NUM_CORES,
                tile_mode=1,
                b_transposed=True,
                b_mxfp6=True,
            ](c_p, a_p, b_p, Int32(1), Int32(K), Int32(N), ctx3)
        ctx3.synchronize()
        t_disp = Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
        ctx3.enqueue_copy(c_disp, c_d)
        ctx3.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^
    var disp_differs = 0
    for n in range(N):
        if c_disp[n] != c_gemv[n]:
            disp_differs += 1

    # ---- Correctness ------------------------------------------------------
    var gemv_max: Float64 = 0.0
    var hmx_max: Float64 = 0.0
    for n in range(N):
        var dg = abs(Float64(c_gemv[n]) - Float64(want[n]))
        var dh = abs(Float64(c_hmx[n]) - Float64(want[n]))
        if dg > gemv_max:
            gemv_max = dg
        if dh > hmx_max:
            hmx_max = dh
    print(
        "  correctness vs exact CPU reference (max|out| =",
        max_ref,
        ", atol =",
        tol,
        "):",
    )
    print(
        "    gemv max_abs_err =",
        gemv_max,
        "PASS" if gemv_max <= tol else "FAIL",
    )
    print(
        "    tiled matmul max_abs_err =",
        hmx_max,
        "PASS" if hmx_max <= tol else "FAIL",
    )
    print(
        (
            "  matmul.mxfp6 dispatch at M=1: elements differing from the"
            " direct gemv ="
        ),
        disp_differs,
        " amortized us =",
        t_disp,
    )

    var floor_us = Float64(GRID_BYTES) / DDR_BYTES_PER_US
    var g_dev = t_gemv - launch_floor
    var h_dev = t_hmx - launch_floor
    print(
        "  us amortized (dispatch included): gemv=",
        t_gemv,
        " tiled=",
        t_hmx,
    )
    print(
        "  us less the measured dispatch floor (",
        launch_floor,
        "): gemv=",
        g_dev,
        " tiled=",
        h_dev,
    )
    print(
        "  byte floor=",
        floor_us,
        " | gemv residual=",
        g_dev - floor_us,
        " tiled residual=",
        h_dev - floor_us,
        " | speedup=",
        h_dev / g_dev if g_dev > 0 else 0.0,
        "x",
    )

    if gemv_max > tol:
        # These lists' last use is an async copy; keep them alive past the sync.
        _ = a_host^
        _ = grid^
        raise Error("gemv correctness failed -- timing above is void")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^
    return t_gemv


def _build_grid[
    K: Int, N: Int
](
    a_host: MutPointer[Float16, _],
    grid: MutPointer[UInt8, _],
    want: MutPointer[Float32, _],
) -> Float32:
    """Builds one random MXFP6 grid + exact CPU reference; returns max|out|.

    Factored out of `_bench_one` so a `win_chunks` sweep at a fixed (K, N)
    builds the grid once and reuses it across every candidate -- `win_chunks`
    only changes the DMA windowing inside `gemv_mxfp6_impl`, not the data, so
    rebuilding per candidate would just burn host time for no signal.
    """
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES

    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var rng: UInt32 = 0xA5C0FFEE
    for k in range(K):
        a_host.unsafe_offset(k)[] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )
    for n in range(N):
        want.unsafe_offset(n)[] = 0.0

    for t in range(T):
        for ci in range(CPT):
            var base = t * TILE_BYTES + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid.unsafe_offset(base + s)[] = UInt8(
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
                grid.unsafe_offset(base).unsafe_offset(CHUNK_SCALES),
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
                    var x = Int(
                        grid.unsafe_offset(base + 32 * (kl // 32) + row)[]
                    )
                    var w = _grid_times_pow2(Int(codes[pos]), x - 127)
                    acc += Float32(a_host.unsafe_offset(k)[]) * Float32(w)
                want.unsafe_offset(n)[] += acc

    var max_ref: Float32 = 0.0
    for n in range(N):
        if abs(want.unsafe_offset(n)[]) > max_ref:
            max_ref = abs(want.unsafe_offset(n)[])
    return max_ref


def _time_win_chunks[
    K: Int, N: Int, win_chunks: Int
](
    a_host: ImmPointer[Float16, _],
    grid: ImmPointer[UInt8, _],
    want: ImmPointer[Float32, _],
    tol: Float64,
    label: String,
    launch_floor: Float64 = 0.0,
) raises -> Float64:
    """Times `gemv_mxfp6_kernel` alone at one `win_chunks` value.

    Skips the tiled-matmul and op-dispatch comparisons `_bench_one` also runs
    -- this sweep is only about `win_chunks`' effect on the GEMV's own DMA
    windowing, and those two extra kernels would triple the device time spent
    per candidate for no additional signal.
    """
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    var c_gemv = List(length=N, fill=Float16(0))
    var t_gemv: Float64 = 0.0
    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[DType.float16](K)
        var b_d = ctx.enqueue_create_buffer[DType.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[DType.float16](N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        comptime npu_fn = gemv_mxfp6_kernel[
            num_cores=NUM_CORES, win_chunks=win_chunks
        ]
        var compiled = ctx.compile_function[npu_fn]()
        var c_ptr = c_d.unsafe_ptr().as_unsafe_any_origin()
        var a_ptr = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_ptr = b_d.unsafe_ptr().as_unsafe_any_origin()

        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            compiled,
            c_ptr,
            a_ptr,
            b_ptr,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_gemv, c_d)
        ctx.synchronize()

        var times = List(length=NUM_REPS, fill=Float64(0))
        for _ in range(NUM_ITERS):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                compiled,
                c_ptr,
                a_ptr,
                b_ptr,
                K,
                N,
            )
        ctx.synchronize()
        for r in range(NUM_REPS):
            var t0 = perf_counter_ns()
            for _ in range(NUM_ITERS):
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=NUM_CORES),
                    compiled,
                    c_ptr,
                    a_ptr,
                    b_ptr,
                    K,
                    N,
                )
            ctx.synchronize()
            times[r] = (
                Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
            )
        t_gemv = _median(times.unsafe_ptr(), NUM_REPS)
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var gemv_max: Float64 = 0.0
    for n in range(N):
        var dg = abs(Float64(c_gemv[n]) - Float64(want.unsafe_offset(n)[]))
        if dg > gemv_max:
            gemv_max = dg
    var verified = gemv_max <= tol

    var floor_us = Float64(GRID_BYTES) / DDR_BYTES_PER_US
    var g_dev = t_gemv - launch_floor
    var gbs = Float64(GRID_BYTES) / t_gemv / 1000.0

    print(
        "[VERIFIED]" if verified else "[INVALID]",
        label,
        " win_chunks=",
        win_chunks,
        " us=",
        t_gemv,
        " (less floor=",
        g_dev,
        ")",
        " GB/s=",
        gbs,
        " byte_floor_us=",
        floor_us,
        " max_err=",
        gemv_max,
        " tol=",
        tol,
    )
    if not verified:
        raise Error(
            "win_chunks sweep: gemv correctness failed at win_chunks="
            + String(win_chunks)
        )
    return t_gemv


def _sweep_win_chunks_shape[
    K: Int, N: Int
](label: String, launch_floor: Float64) raises:
    """Sweeps `win_chunks` in {6 (current default), 8, 16, whole-tile} at one
    Gemma4 (K, N) shape, reusing one grid build across all four candidates.

    8 and 16 are exact divisors or near-divisors of every Gemma4
    chunks-per-tile value (42, 64, 128, 168) tested here; the whole-tile value
    (`chunks_per_tile`) is the other extreme -- one DMA per tile, no mid-tile
    pipelining -- bounding how far "bigger" can help before the one-unhidden-
    window cost stops being worth it.
    """
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    print("")
    print(
        "=== win_chunks sweep: ",
        label,
        " K=",
        K,
        " N=",
        N,
        " chunks_per_tile=",
        CPT,
        " grid=",
        GRID_BYTES,
        "B ===",
    )

    var a_host = List(length=K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var want = List(length=N, fill=Float32(0))
    var max_ref = _build_grid[K, N](
        a_host.unsafe_ptr(), grid.unsafe_ptr(), want.unsafe_ptr()
    )
    var tol = Float64(max_ref) * 0.005

    _ = _time_win_chunks[K, N, 6](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, 8](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, 12](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, 16](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, 20](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, 24](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, 32](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, 48](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )
    _ = _time_win_chunks[K, N, CPT](
        a_host.unsafe_ptr(),
        grid.unsafe_ptr(),
        want.unsafe_ptr(),
        tol,
        label,
        launch_floor,
    )


def main() raises:
    print("MXFP6 decode GEMV vs the tiled MXFP6 matmul, M=1, 16 cores")
    _probe_word_path()
    # The smallest shape's kernel body is negligible, so its amortized time IS
    # the per-launch dispatch cost every row below also pays.
    var launch_floor = _bench_one[256, 64, 2](
        "dispatch floor", matmul_no_epilogue
    )
    _ = _bench_one[2048, 5376, 4]("o_proj  ", matmul_no_epilogue, launch_floor)
    _ = _bench_one[5376, 4096, 6]("qkv     ", matmul_no_epilogue, launch_floor)
    _ = _bench_one[5376, 5376, 6]("down    ", matmul_no_epilogue, launch_floor)
    _ = _bench_one[5376, 10752, 6]("gate_up ", matmul_no_epilogue, launch_floor)
    # Window-size sweep on the largest shape: this is the evidence behind
    # `MXFP6_GEMV_WIN_CHUNKS`. Too small and each request carries too much of
    # its own fixed cost; too large and the one unhidden window at the head of
    # the pipeline dominates.
    print("")
    print("--- window-size sweep ---")
    _ = _bench_one[5376, 10752, 3]("gate w3 ", matmul_no_epilogue, launch_floor)
    _ = _bench_one[5376, 10752, 7]("gate w7 ", matmul_no_epilogue, launch_floor)
    _ = _bench_one[5376, 10752, 14](
        "gate w14", matmul_no_epilogue, launch_floor
    )

    # MXFP6_GEMV_WIN_CHUNKS sweep at the Gemma4 dense M=1 decode shapes
    # (embedding/vocab-projection group excluded, same convention as the
    # matmul/gemv unroll benchmarking). Only 4 distinct chunks-per-tile
    # values occur across the 6 Gemma4 dense (K, N) groups (K=5376 -> 42,
    # K=8192 -> 64, K=16384 -> 128, K=21504 -> 168), so one representative
    # shape per chunks-per-tile value covers all 6 -- N only changes the
    # tile *count*, which is a separate (already-ruled-out) work-distribution
    # question, not a `win_chunks` one.
    print("")
    print("--- MXFP6_GEMV_WIN_CHUNKS sweep: Gemma4 dense shapes ---")

    _sweep_win_chunks_shape[2816, 4096]("g4_26b_qkv_tp2", launch_floor)
    _sweep_win_chunks_shape[2816, 16384]("g4_26b_lmhead_slice", launch_floor)
    _sweep_win_chunks_shape[5376, 16384]("g4_qproj_qkv_sliding", launch_floor)
    _sweep_win_chunks_shape[8192, 5376]("g4_oproj_sliding", launch_floor)
    _sweep_win_chunks_shape[16384, 5376]("g4_oproj_full", launch_floor)
    _sweep_win_chunks_shape[21504, 5376]("g4_down_proj", launch_floor)

    print("")
    var launch_floor_end = _bench_one[256, 64, 2](
        "dispatch floor (re-measured)", matmul_no_epilogue
    )
    var drift = launch_floor_end - launch_floor
    var rel = drift / launch_floor if launch_floor > 0 else 1.0
    print("")
    print(
        "dispatch floor: start=",
        launch_floor,
        " end=",
        launch_floor_end,
        " drift=",
        drift,
        "us (",
        rel * 100.0,
        "%) ",
        (
            "STABLE -- derived device times above are usable" if (
                rel < 0.1 and rel > -0.1
            ) else "UNSTABLE -- host load moved during the run, treat every derived device time above as void and re-run on a quiet machine"
        ),
    )
