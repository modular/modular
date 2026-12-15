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
"""MXFP8 / MXFP4 GEMV fold leaves with scale applied once per block
(`scale_once`) and aligned loads (`aligned`), against the old fold and a host
fp64 reference, on 64 Workers of one SoC."""

from std.memory import bitcast
from std.sys import exit
from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.gemv_mxfp8 import _gemv_accumulate_mxfp8
from builtin_kernels.qaic.grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    _gemv_accumulate_mxfp4,
)
from builtin_kernels.qaic.utils import read_cycle_counter
from qaic_std.dma import DMAOps
from qaic_std.qshim import qshim_get_base_vtcm_addr
from qaic_std.sync import _syncht, sync_hvx_threads
from qaic_std.target import npu_core_idx, npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]

comptime CORES = 16
"""Cores of the SoC (the grid)."""
comptime WORKERS = 4
"""Workers per core that run the fold."""
comptime NW = CORES * WORKERS
"""Independent random grids, one per Worker."""
comptime KC = 6
"""Chunks per grid (one tile, K = 768)."""
comptime K = KC * 128
"""K of every grid."""
comptime B8 = KC * 4224
"""Bytes of one MXFP8 grid."""
comptime B4 = KC * 2176
"""Bytes of one MXFP4 grid."""
comptime XB = KC * 256
"""Bytes of one activation row (K fp16)."""
comptime OUTF = 288
"""The fp32 words of one Worker's result block: 8 arms x 32 rows, then 8 cycle
counts."""
comptime REPS = 5
"""Timed repetitions of one arm; the minimum is reported."""
# Legacy VTCM map offsets: the leaf arms only need non-overlapping windows,
# and these keep the bench comparable with earlier measurements.
comptime V2_RING: Int = 131072
"""VTCM: the Workers' MXFP8 grids, 32 KiB each."""
comptime V2_RING_HI: Int = 2883584
"""VTCM: the Workers' MXFP4 grids, 32 KiB each."""
comptime V2_SCR: Int = 2228224
"""VTCM: the Workers' activations, results and accumulators."""
comptime VX = V2_SCR
"""VTCM: the Workers' activations, `XB` each."""
comptime VOUT = V2_SCR + 131072
"""VTCM: the Workers' result blocks, `OUTF` fp32 each."""
comptime VACC = V2_SCR + 262144
"""VTCM: the Workers' fp32 accumulator slots, 256 B each."""


@always_inline
def _vt(off: Int) -> Int:
    """Absolute VTCM address of the map offset `off`."""
    return Int(qshim_get_base_vtcm_addr()) + off


@always_inline
def core_sync(tid: Int):
    """HVX-only barrier of the four Workers (`sync_hvx_threads`)."""
    sync_hvx_threads(UInt32(tid))


@always_inline
def _stage(tid: Int, src: U8Ptr, dst: U8Ptr, nbytes: Int):
    """DDR <-> VTCM copy by the calling thread, waited."""
    _ = DMAOps.wait(DMAOps.submit_linear_copy(UInt32(tid), src, nbytes, dst, 0))


@inline(.never)
def leaf_kernel(Y: F32Ptr, X: F16Ptr, W8: U8Ptr, W4: U8Ptr):
    """Worker `wk = 4 core + tid` stages its grids, runs the fold `REPS` times
    for each (format, arm), keeps the fastest cycles and last row sums, and DMAs
    them back."""
    var tid = Int(npu_thread_idx())
    if tid >= WORKERS:
        return
    var core = Int(npu_core_idx())
    var wk = core * WORKERS + tid
    var x = U8Ptr(unsafe_from_address=_vt(VX + wk * XB))
    var w8 = U8Ptr(unsafe_from_address=_vt(V2_RING + wk * 32768))
    var w4 = U8Ptr(unsafe_from_address=_vt(V2_RING_HI + wk * 32768))
    _stage(tid, X.unsafe_bitcast[UInt8]().unsafe_offset(wk * XB), x, XB)
    _stage(tid, W8.unsafe_offset(wk * B8), w8, B8)
    _stage(tid, W4.unsafe_offset(wk * B4), w4, B4)
    _syncht()
    core_sync(tid)
    var acc = F32Ptr(unsafe_from_address=_vt(VACC + wk * 256))
    var res = F32Ptr(unsafe_from_address=_vt(VOUT + wk * OUTF * 4))
    var xa = x.unsafe_bitcast[Int32]()
    comptime for v in range(8):
        comptime fmt8 = v < 4
        comptime so = (v & 1) != 0
        comptime al = (v & 2) != 0
        var best = 0x7FFFFFFF
        for rep in range(REPS):
            core_sync(tid)
            acc.unsafe_store[width=64](0, SIMD[DType.float32, 64](0))
            var t0 = read_cycle_counter()
            comptime if fmt8:
                _gemv_accumulate_mxfp8[so, al](acc, w8, xa, KC)
            else:
                _gemv_accumulate_mxfp4[so, al](acc, w4, xa, KC)
            var dt = Int((read_cycle_counter() - t0) & 0xFFFFFFFF)
            best = min(best, dt)
        var halves = acc.unsafe_load[width=64](0).split()
        var rows = rebind[SIMD[DType.float32, 32]](halves[0]) + rebind[
            SIMD[DType.float32, 32]
        ](halves[1])
        res.unsafe_store[width=32](v * 32, rows)
        res.unsafe_offset(256 + v)[] = Float32(best)
    _syncht()
    core_sync(tid)
    _stage(
        tid,
        res.unsafe_bitcast[UInt8](),
        Y.unsafe_bitcast[UInt8]().unsafe_offset(wk * OUTF * 4),
        OUTF * 4,
    )


# ===-----------------------------------------------------------------------===#
# Host side
# ===-----------------------------------------------------------------------===#


def _next(mut rng: UInt32) -> UInt32:
    """xorshift32."""
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _pow2(e: Int) -> Float64:
    """2^e for the integer `e` (exact in float64)."""
    var r = 1.0
    if e >= 0:
        for _ in range(e):
            r *= 2.0
    else:
        for _ in range(-e):
            r *= 0.5
    return r


def _e4m3_f64(code: Int) -> Float64:
    """E4M3 value of `code` (OCP MX `float_e4m3`, bias 7)."""
    var s = -1.0 if ((code >> 7) & 1) == 1 else 1.0
    var e = (code >> 3) & 15
    var m = Float64(code & 7)
    if e == 0:
        return s * (m / 8.0) * _pow2(-6)
    return s * (1.0 + m / 8.0) * _pow2(e - 7)


def _e2m1_f64(code: Int) -> Float64:
    """E2M1 value of the 4-bit `code`: +-{0, .5, 1, 1.5, 2, 3, 4, 6}."""
    var mag = code & 7
    var v: Float64
    if mag == 0:
        v = 0.0
    elif mag == 1:
        v = 0.5
    elif mag == 2:
        v = 1.0
    elif mag == 3:
        v = 1.5
    elif mag == 4:
        v = 2.0
    elif mag == 5:
        v = 3.0
    elif mag == 6:
        v = 4.0
    else:
        v = 6.0
    return -v if (code & 8) != 0 else v


def _scale_byte(
    mode: Int, lo: Int, hi: Int, conv_lo: Int, mut rng: UInt32
) -> Int:
    """A block scale byte of the Worker's distribution `mode` (see the module
    docstring): `lo` / `hi` are the format's decode-range extremes and
    `conv_lo` the low end of its converter range."""
    var r = Int(_next(rng) >> 8)
    if mode == 0:
        return 124 + r % 7
    if mode == 1:
        return lo if (r & 1) == 0 else hi
    if mode == 2:
        return lo + r % (hi - lo + 1)
    if mode == 3:
        return conv_lo + r % (hi - conv_lo + 1)
    if mode == 4:
        return lo
    return hi


struct Fixture(Movable):
    """Host data of all `NW` Workers: packed grids, activations, references."""

    var w8: List[UInt8]
    """`[NW][B8]` MXFP8 grids."""
    var w4: List[UInt8]
    """`[NW][B4]` MXFP4 grids."""
    var x: List[Float16]
    """`[NW][128 KC]` activations."""
    var ref8: List[Float64]
    """`[NW][32]` float64 row dots, MXFP8."""
    var abs8: List[Float64]
    """`[NW][32]` sums of absolute terms, MXFP8."""
    var ref4: List[Float64]
    """`[NW][32]` float64 row dots, MXFP4."""
    var abs4: List[Float64]
    """`[NW][32]` sums of absolute terms, MXFP4."""

    def __init__(out self, seed: UInt32):
        self.w8 = List[UInt8](length=NW * B8, fill=0)
        self.w4 = List[UInt8](length=NW * B4, fill=0)
        self.x = List[Float16](length=NW * K, fill=0)
        self.ref8 = List[Float64](length=NW * 32, fill=0)
        self.abs8 = List[Float64](length=NW * 32, fill=0)
        self.ref4 = List[Float64](length=NW * 32, fill=0)
        self.abs4 = List[Float64](length=NW * 32, fill=0)
        var rng = seed
        for wk in range(NW):
            var mode = wk % 6
            for k in range(K):
                self.x[wk * K + k] = Float16(
                    Float32(_next(rng) & 0xFFFF) / 32768.0 - 1.0
                )
            for c in range(KC):
                # MXFP8 chunk.
                var ch8 = wk * B8 + c * 4224
                for s in range(128):
                    self.w8[ch8 + s] = UInt8(
                        _scale_byte(mode, 95, 134, 103, rng)
                    )
                for v in range(4096):
                    var code = Int(_next(rng) & 0xFF)
                    if (code & 0x7F) == 0x7F:
                        code ^= 1
                    self.w8[ch8 + 128 + v] = UInt8(code)
                    var rr = (v % 64) // 2
                    var kk = 2 * (v // 64) + v % 2
                    var sb = Int(self.w8[ch8 + rr + 32 * (kk // 32)])
                    var t = (
                        _e4m3_f64(code)
                        * _pow2(sb - 127)
                        * Float64(self.x[wk * K + 128 * c + kk])
                    )
                    self.ref8[wk * 32 + rr] += t
                    self.abs8[wk * 32 + rr] += abs(t)
                # MXFP4 chunk.
                var ch4 = wk * B4 + c * 2176
                for s in range(128):
                    self.w4[ch4 + s] = UInt8(
                        _scale_byte(mode, 98, 140, 126, rng)
                    )
                for b in range(2048):
                    var lo = Int(_next(rng) & 0xF)
                    var hi = Int(_next(rng) & 0xF)
                    self.w4[ch4 + 128 + b] = UInt8(lo | (hi << 4))
                    for h in range(2):
                        var v = 2 * b + h
                        var code = lo if h == 0 else hi
                        var rr = (v % 64) // 2
                        var kk = 2 * (v // 64) + v % 2
                        var sb = Int(self.w4[ch4 + rr + 32 * (kk // 32)])
                        var t = (
                            _e2m1_f64(code)
                            * _pow2(sb - 127)
                            * Float64(self.x[wk * K + 128 * c + kk])
                        )
                        self.ref4[wk * 32 + rr] += t
                        self.abs4[wk * 32 + rr] += abs(t)


def _arm_name(a: Int) -> String:
    """Name of arm `a` (bit 0 once, bit 1 aligned)."""
    if a == 0:
        return "old"
    if a == 1:
        return "once"
    if a == 2:
        return "aligned"
    return "once+aligned"


def _check_fmt(
    fmt: String,
    y: List[Float32],
    ref_: List[Float64],
    abs_: List[Float64],
    arm0: Int,
) -> Int:
    """Gates one format (arms `arm0 .. arm0 + 3` of the result blocks); returns
    the number of failed gates."""
    var fails = 0
    # Bit equality: the aligned arms differ from their unaligned twins in
    # the loads only.
    for a in range(2):
        var nbad = 0
        for wk in range(NW):
            for r in range(32):
                var p = y[wk * OUTF + (arm0 + a) * 32 + r]
                var q = y[wk * OUTF + (arm0 + a + 2) * 32 + r]
                if (
                    bitcast[DType.uint32, 1](SIMD[DType.float32, 1](p))[0]
                    != bitcast[DType.uint32, 1](SIMD[DType.float32, 1](q))[0]
                ):
                    nbad += 1
        var ok = nbad == 0
        print(
            "LEAF_GATE fmt=",
            fmt,
            "aligned_bit_equal arm=",
            _arm_name(a),
            "vs",
            _arm_name(a + 2),
            "bit_diff=",
            nbad,
            "PASS" if ok else "FAIL",
        )
        if not ok:
            fails += 1
    for mode in range(6):
        for a in range(4):
            var worst_rel = Float64(0)
            var worst_el = Float64(0)
            var worst_old = Float64(0)
            var bad = 0
            var bad_old = 0
            for wk in range(NW):
                if wk % 6 != mode:
                    continue
                var refmax = Float64(0)
                var emax = Float64(0)
                for r in range(32):
                    refmax = max(refmax, abs(ref_[wk * 32 + r]))
                for r in range(32):
                    var yv = Float64(y[wk * OUTF + (arm0 + a) * 32 + r])
                    var d = abs(yv - ref_[wk * 32 + r])
                    emax = max(emax, d)
                    var bound = 1e-4 * abs_[wk * 32 + r] + 3e-8 * Float64(K)
                    worst_el = max(worst_el, d / bound)
                    if not (d <= bound):
                        bad += 1
                    var o = Float64(y[wk * OUTF + arm0 * 32 + r])
                    var dv = abs(yv - o)
                    var bo = 2e-4 * abs_[wk * 32 + r] + 6e-8 * Float64(K)
                    worst_old = max(worst_old, dv / bo)
                    if not (dv <= bo):
                        bad_old += 1
                worst_rel = max(
                    worst_rel, emax / refmax if refmax > 0 else emax
                )
            # The new arms (1, 3) are gated against fp64 in every mode; old arms
            # (0, 2) are information (they underflow in extreme-low modes); new-
            # vs-old only in modes 0, 3.
            var is_new = (a & 1) == 1
            var ok = worst_rel <= 5e-3 and bad == 0
            var old_gated = is_new and (mode == 0 or mode == 3)
            if old_gated and bad_old != 0:
                ok = False
            var verdict = String("PASS") if ok else String("FAIL")
            if not is_new:
                verdict = String("(info)")
            print(
                "LEAF_GATE fmt=",
                fmt,
                "mode=",
                mode,
                "arm=",
                _arm_name(a),
                "rel=",
                worst_rel,
                "elem_ratio=",
                worst_el,
                "vs_old_ratio=",
                worst_old,
                "vs_old_out_of_bound=",
                bad_old,
                "vs_old_gated=",
                old_gated,
                "out_of_bound=",
                bad,
                verdict,
            )
            if is_new and not ok:
                fails += 1
    return fails


def _report_cycles(fmt: String, y: List[Float32], arm0: Int):
    """Median over Workers of each arm's fold cycles."""
    var med = List[Float64](length=4, fill=0)
    for a in range(4):
        var v = List[Float64](length=NW, fill=0)
        for wk in range(NW):
            v[wk] = Float64(y[wk * OUTF + 256 + arm0 + a])
        for i in range(1, NW):
            var t = v[i]
            var k = i
            while k > 0 and v[k - 1] > t:
                v[k] = v[k - 1]
                k -= 1
            v[k] = t
        med[a] = v[NW // 2]
    for a in range(4):
        print(
            "LEAF_CYC fmt=",
            fmt,
            "arm=",
            _arm_name(a),
            "med_cycles=",
            med[a],
            "per_chunk=",
            med[a] / Float64(KC),
            "vs_old=",
            med[a] / med[0],
        )


def main() raises:
    var ctx = DeviceContext.qaic()
    var fx = Fixture(2026)
    var yd = ctx.enqueue_create_buffer[DType.float32](NW * OUTF)
    var xd = ctx.enqueue_create_buffer[DType.float16](NW * K)
    var w8d = ctx.enqueue_create_buffer[DType.uint8](NW * B8)
    var w4d = ctx.enqueue_create_buffer[DType.uint8](NW * B4)
    yd.enqueue_fill(0)
    ctx.enqueue_copy(xd, fx.x.unsafe_ptr())
    ctx.enqueue_copy(w8d, fx.w8.unsafe_ptr())
    ctx.enqueue_copy(w4d, fx.w4.unsafe_ptr())
    ctx.synchronize()
    var f = ctx.compile_function[leaf_kernel]()
    ctx.enqueue_function(
        f,
        yd,
        xd,
        w8d,
        w4d,
        grid_dim=Dim(CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    var y = List[Float32](length=NW * OUTF, fill=0)
    ctx.enqueue_copy(y.unsafe_ptr(), yd)
    ctx.synchronize()
    var fails = 0
    fails += _check_fmt("mxfp8", y, fx.ref8, fx.abs8, 0)
    fails += _check_fmt("mxfp4", y, fx.ref4, fx.abs4, 4)
    _report_cycles("mxfp8", y, 0)
    _report_cycles("mxfp4", y, 4)
    print(
        "LEAF_RESULT", "PASS" if fails == 0 else "FAIL", "failed_gates=", fails
    )
    if fails != 0:
        exit(1)
