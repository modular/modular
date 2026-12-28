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
"""Where the batched MXFP6 GEMV stops beating the tiled matmul, in M and in N.

This is the evidence behind `_GEMV_MXFP6_BATCH_M_MAX` and
`_GEMV_MXFP6_BATCH_N_MAX` in `qaic.matmul.adapter`. Both kernels read the SAME
checkpoint-layout grid, so each row of the sweep is two consumers of one
buffer at one shape and one M.

Two crossovers are in play and they are not the same question:

* Against the tiled backend, whose cost is nearly flat in M because it pads M
  up to the 32-row crouton tile. This is what the band bound has to be set
  from -- inside it the GEMV is the cheaper kernel.
* Against the shape's own compressed-byte floor. The GEMV reads exactly the
  same bytes at every M, so its floor does not move; the M at which its
  measured time leaves that floor is the M at which the per-row accumulate
  has stopped hiding behind the weight DMA. That number is a property of the
  kernel rather than of the shape, and it is reported for every point so a
  band bound is never set on a kernel that is off its own floor.

Correctness runs before timing at every point. Row 0 is checked against a CPU
reference built from raw codes and E8M0 bytes, and all M rows against M
separate M=1 launches, which must agree bit for bit -- a speculative-decode
verify forward has to produce what sequential decode would have.
"""

from std.math import ceildiv, exp2
from std.utils import StaticTuple
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, DeviceContext, Dim

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_batched_kernel,
    gemv_mxfp6_kernel,
    gemv_mxfp6_vtcm_bytes,
)
from builtin_kernels.qaic.matmul.adapter import matmul_universal_combined_kernel
from builtin_kernels.qaic.matmul.epilogue import (
    EpilogueStore,
    matmul_no_epilogue,
)
from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic
from builtin_kernels.qaic.matmul.matmul_universal import MATMUL_GENERIC_KIND
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS

comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200

# Measured DDR read ceiling for this part, in bytes per microsecond -- the same
# figure `bench_gemv_mxfp6.mojo` quotes its M=1 residuals against.
comptime DDR_BYTES_PER_US: Float64 = 108000.0

comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125

# Widest M the GEMV sweep uses. It stops here because every shape has already
# lost to the tiled path well below it, and both quantities this kernel scales
# with M -- the staged activation in VTCM and the accumulator count against the
# vector register file -- run out of room not far above it.
comptime SWEEP_M_MAX: Int = 12
# Rows every allocation is sized for. Larger than the GEMV sweep because the
# tiled baseline is also timed at M=32 to show its flatness, and it reads and
# writes all 32 rows.
comptime ALLOC_M: Int = 32

# The window size the adapter's dispatch actually passes, so the band is
# measured on the configuration it will be used in.
comptime WIN: Int = MXFP6_GEMV_WIN_CHUNKS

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


def _run_m[
    K: Int,
    N: Int,
    M: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    c_d: DeviceBuffer[.float16],
    c_p: Pointer[Float16, MutUnsafeAnyOrigin],
    a_p: Pointer[Float16, MutUnsafeAnyOrigin],
    b_p: Pointer[UInt8, MutUnsafeAnyOrigin],
    got: MutPointer[Float16, _],
    got_seq: MutPointer[Float16, _],
    want_row0: ImmPointer[Float32, _],
    tol: Float64,
    floor_us: Float64,
    launch_floor: Float64,
    epilogue: EpiType,
    ctx: DeviceContext,
) raises:
    """Correctness then timing for one (shape, M), against the tiled backend.

    The tiled comparison is re-timed at every M rather than once, because
    "flat in M" is a claim about the baseline that this sweep should be able
    to falsify rather than assume.
    """
    comptime batched = gemv_mxfp6_batched_kernel[
        num_cores=NUM_CORES, M=M, win_chunks=WIN
    ]
    var compiled = ctx.compile_function[batched]()

    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=NUM_CORES),
        compiled,
        c_p,
        a_p,
        b_p,
        K,
        N,
    )
    ctx.synchronize()
    ctx.enqueue_copy(got, c_d)
    ctx.synchronize()

    comptime single = gemv_mxfp6_kernel[num_cores=NUM_CORES, win_chunks=WIN]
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

    var max_err: Float64 = 0.0
    for n in range(N):
        var d = abs(
            Float64(got.unsafe_offset(n)[])
            - Float64(want_row0.unsafe_offset(n)[])
        )
        if d > max_err:
            max_err = d
    var differing = 0
    for i in range(M * N):
        if got.unsafe_offset(i)[] != got_seq.unsafe_offset(i)[]:
            differing += 1

    var times = List(length=NUM_REPS, fill=Float64(0))
    for _ in range(NUM_ITERS):
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NUM_CORES),
            compiled,
            c_p,
            a_p,
            b_p,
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
                c_p,
                a_p,
                b_p,
                K,
                N,
            )
        ctx.synchronize()
        times[r] = Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
    var t_gemv = _median(times.unsafe_ptr(), NUM_REPS)

    var t_tiled = _time_tiled[K, N](M, c_p, a_p, b_p, epilogue, ctx)

    var g_dev = t_gemv - launch_floor
    var h_dev = t_tiled - launch_floor
    print(
        "    M=",
        M,
        " gemv=",
        g_dev,
        "us  over floor=",
        g_dev - floor_us,
        " (",
        (g_dev / floor_us if floor_us > 0 else 0.0),
        "x floor)  tiled=",
        h_dev,
        "us  speedup=",
        (h_dev / g_dev if g_dev > 0 else 0.0),
        "x  | row0 max_abs_err=",
        max_err,
        "PASS" if max_err <= tol else "FAIL",
        " differing from M x M=1=",
        differing,
    )
    if max_err > tol:
        raise Error("batched gemv correctness failed -- timing above is void")
    if differing != 0:
        raise Error(
            "batched gemv is not bit-identical to M separate M=1 launches"
        )


def _time_tiled[
    K: Int,
    N: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    M: Int,
    c_p: Pointer[Float16, MutUnsafeAnyOrigin],
    a_p: Pointer[Float16, MutUnsafeAnyOrigin],
    b_p: Pointer[UInt8, MutUnsafeAnyOrigin],
    epilogue: EpiType,
    ctx: DeviceContext,
) raises -> Float64:
    """The tiled MXFP6 matmul on the same grid, at `M` rows."""
    var M_pad = ceildiv(M, 32) * 32
    comptime K_PAD = ceildiv(K, 32) * 32
    comptime N_PAD = ceildiv(N, 32) * 32
    var p = get_matmul_params_generic[.float16](M_pad, N_PAD, K_PAD)

    var a_u8 = a_p.unsafe_bitcast[UInt8]()
    var b_u8 = b_p
    var c_u8 = c_p.unsafe_bitcast[UInt8]()
    var dims = StaticTuple[Int32, 10](
        Int32(M),
        Int32(K),
        Int32(N),
        Int32(M_pad),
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

    var compiled = ctx.compile_closure[type_of(kern_tiled)]()
    var times = List(length=NUM_REPS, fill=Float64(0))
    for _ in range(NUM_ITERS):
        ctx.enqueue_closure(
            compiled,
            kern_tiled,
            grid_dim=Dim(NUM_CORES),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    ctx.synchronize()
    for r in range(NUM_REPS):
        var t0 = perf_counter_ns()
        for _ in range(NUM_ITERS):
            ctx.enqueue_closure(
                compiled,
                kern_tiled,
                grid_dim=Dim(NUM_CORES),
                block_dim=Dim(NPU_ALL_THREADS),
            )
        ctx.synchronize()
        times[r] = Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
    var t = _median(times.unsafe_ptr(), NUM_REPS)
    return t


def _bench_shape[
    K: Int,
    N: Int,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](label: String, epilogue: EpiType, launch_floor: Float64) raises:
    comptime T = ceildiv(N, TILE_ROWS)
    comptime CPT = ceildiv(K, CHUNK_K)
    comptime TILE_BYTES = CPT * CHUNK_BYTES
    comptime GRID_BYTES = T * TILE_BYTES

    var floor_us = Float64(GRID_BYTES) / DDR_BYTES_PER_US
    print("")
    print(
        "=== ",
        label,
        " K=",
        K,
        " N=",
        N,
        " win_chunks=",
        WIN,
        " grid=",
        GRID_BYTES,
        "B  byte floor=",
        floor_us,
        "us  vtcm(M=1/M=",
        SWEEP_M_MAX,
        ")=",
        gemv_mxfp6_vtcm_bytes[WIN](K),
        "/",
        gemv_mxfp6_vtcm_bytes[WIN](K, rows=SWEEP_M_MAX),
        " ===",
    )

    var a_host = List(length=ALLOC_M * K, fill=Float16(0))
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var want = List(length=N, fill=Float32(0))
    var got = List(length=ALLOC_M * N, fill=Float16(0))
    var got_seq = List(length=ALLOC_M * N, fill=Float16(0))
    var codes = List(length=CHUNK_ELEMS, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))

    var rng: UInt32 = 0xA5C0FFEE
    for i in range(ALLOC_M * K):
        a_host[i] = Float16(
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5
        )

    # Reference for row 0 only: every other row is covered transitively by the
    # bit-identity check against M separate M=1 launches, and the M=1 kernel is
    # itself reference-checked at these shapes by `bench_gemv_mxfp6.mojo`.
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

    var max_ref: Float32 = 0.0
    for n in range(N):
        if abs(want[n]) > max_ref:
            max_ref = abs(want[n])
    var tol = Float64(max_ref) * 0.005

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](ALLOC_M * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](ALLOC_M * N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()

        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()

        comptime for M in range(1, 9):
            _run_m[K, N, M](
                c_d,
                c_p,
                a_p,
                b_p,
                got.unsafe_ptr(),
                got_seq.unsafe_ptr(),
                want.unsafe_ptr(),
                tol,
                floor_us,
                launch_floor,
                epilogue,
                ctx,
            )
        _run_m[K, N, 10](
            c_d,
            c_p,
            a_p,
            b_p,
            got.unsafe_ptr(),
            got_seq.unsafe_ptr(),
            want.unsafe_ptr(),
            tol,
            floor_us,
            launch_floor,
            epilogue,
            ctx,
        )
        _run_m[K, N, 12](
            c_d,
            c_p,
            a_p,
            b_p,
            got.unsafe_ptr(),
            got_seq.unsafe_ptr(),
            want.unsafe_ptr(),
            tol,
            floor_us,
            launch_floor,
            epilogue,
            ctx,
        )

        # The baseline's own flatness in M, which is the whole reason a
        # few-row GEMV can win: if these three are close, an M=4 caller is
        # paying an M=32 price.
        print(
            "    tiled at M=1 / 4 / 32 (us less dispatch): ",
            _time_tiled[K, N](1, c_p, a_p, b_p, epilogue, ctx) - launch_floor,
            " / ",
            _time_tiled[K, N](4, c_p, a_p, b_p, epilogue, ctx) - launch_floor,
            " / ",
            _time_tiled[K, N](32, c_p, a_p, b_p, epilogue, ctx) - launch_floor,
        )
        _ = a_d^
        _ = b_d^
        _ = c_d^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = grid^


def _dispatch_floor() raises -> Float64:
    """Amortized per-launch host dispatch cost, on a body too small to matter.
    """
    comptime K = 256
    comptime N = 64
    comptime GRID_BYTES = ceildiv(N, TILE_ROWS) * ceildiv(
        K, CHUNK_K
    ) * CHUNK_BYTES
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    var t: Float64 = 0.0
    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](N)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()
        comptime single = gemv_mxfp6_kernel[num_cores=NUM_CORES, win_chunks=WIN]
        var compiled = ctx.compile_function[single]()
        var a_p = a_d.unsafe_ptr().as_unsafe_any_origin()
        var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()
        var times = List(length=NUM_REPS, fill=Float64(0))
        for _ in range(NUM_ITERS):
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                compiled,
                c_p,
                a_p,
                b_p,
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
                    c_p,
                    a_p,
                    b_p,
                    K,
                    N,
                )
            ctx.synchronize()
            times[r] = (
                Float64(perf_counter_ns() - t0) / 1000.0 / Float64(NUM_ITERS)
            )
        t = _median(times.unsafe_ptr(), NUM_REPS)
        _ = a_d^
        _ = b_d^
        _ = c_d^
    # This list's last use is an async copy; keep it alive past the sync.
    _ = grid^
    return t


def main() raises:
    print("Batched MXFP6 GEMV vs the tiled MXFP6 matmul, M sweep, 16 cores")
    var launch_floor = _dispatch_floor()
    print("dispatch floor (start) =", launch_floor, "us")

    _bench_shape[2048, 5376]("o_proj  ", matmul_no_epilogue, launch_floor)
    _bench_shape[5376, 4096]("qkv     ", matmul_no_epilogue, launch_floor)
    _bench_shape[5376, 5376]("down    ", matmul_no_epilogue, launch_floor)
    _bench_shape[5376, 10752]("gate_up ", matmul_no_epilogue, launch_floor)

    var launch_floor_end = _dispatch_floor()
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
