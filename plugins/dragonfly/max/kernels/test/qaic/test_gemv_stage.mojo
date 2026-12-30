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
"""The batched MXFP6 / MXFP8 GEMV folds (stack-staged activation words) against
`M` single-row folds, bit for bit, with NaN guard bands around the accumulator
slots and an odd row stride; 1 SoC, 64 Workers with random grids."""

from std.sys import exit
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv_mxfp6 import (
    _gemv_accumulate,
    _gemv_accumulate_batched,
)
from builtin_kernels.qaic.gemv_mxfp8 import (
    _gemv_accumulate_mxfp8,
    _gemv_accumulate_mxfp8_batched,
)
from builtin_kernels.qaic.mxfp6 import (
    MXFP6_MAX_SCALE_BYTE,
    MXFP6_MIN_FOLDED_SCALE_BYTE,
    MXFP6_NUM_BYTES_PER_CHUNK,
)
from builtin_kernels.qaic.mxfp8 import (
    MXFP8_MAX_SCALE_BYTE,
    MXFP8_MIN_FOLDED_SCALE_BYTE,
    MXFP8_NUM_BYTES_PER_CHUNK,
)
from qaic_max.dma import DMAOps
from qaic_max.qshim import qshim_get_base_vtcm_addr
from qaic_max.sync import _syncht
from qaic_max.target import npu_core_idx, npu_thread_idx

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime U8Ptr = Pointer[UInt8, MutUnsafeAnyOrigin]

comptime CORES = 16
"""Cores of the SoC (the grid)."""
comptime WORKERS = 4
"""Workers per core that run the folds."""
comptime NW = CORES * WORKERS
"""Independent random grids, one per Worker."""
comptime KC = 3
"""Chunks per grid."""
comptime ROW_WORDS = KC * 64
"""Activation pairs (32-bit words) of one row."""
comptime MAX_M = 8
"""Largest batch."""
comptime B6 = KC * Int(MXFP6_NUM_BYTES_PER_CHUNK)
"""Bytes of one MXFP6 grid."""
comptime B8 = KC * Int(MXFP8_NUM_BYTES_PER_CHUNK)
"""Bytes of one MXFP8 grid."""
comptime NAN_BITS = Int32(0x7FC0DEAD)
"""Fill of the guard bands: a NaN the fold cannot produce."""
comptime ACC_WORDS = 64 + MAX_M * 64 + 64
"""The fp32 words of the accumulator region: guard, `MAX_M` slots, guard."""
comptime CASES = 6 * 2 * 2
"""Counter slots per Worker: M index x aligned x odd stride."""
comptime NCNT = 64
"""Int32 words of one Worker's result block."""
comptime CNT_NONFINITE = 2 * CASES
comptime CNT_RUNS = 2 * CASES + 1

comptime WORK_BASE = 131072
"""VTCM: first Worker block."""
comptime WSZ = 49152
"""VTCM: bytes per Worker block."""
comptime O_W = 0
comptime O_XSRC = 16384
comptime O_XS = 24576
comptime O_ACC = 32768
comptime O_SINGLE = 36864
comptime O_REF = 37120
comptime O_INIT = 39168
comptime O_CNT = 41216


@always_inline
def _vt(wk: Int, off: Int) -> Int:
    """Absolute VTCM address of byte `off` of Worker `wk`'s block."""
    return Int(qshim_get_base_vtcm_addr()) + WORK_BASE + wk * WSZ + off


@always_inline
def _stage(tid: Int, src: U8Ptr, dst: U8Ptr, nbytes: Int):
    """DDR <-> VTCM copy by the calling thread, waited."""
    _ = DMAOps.wait(DMAOps.submit_linear_copy(UInt32(tid), src, nbytes, dst, 0))


def _m_index(M: Int) -> Int:
    """Counter index of batch size `M`."""
    if M <= 4:
        return M - 1
    return 4 if M == 6 else 5


@inline(.never)
def _ref_rows[
    fmt: Int, aligned: Bool
](wk: Int, M: Int, stride: Int, w: U8Ptr, xs: I32Ptr):
    """Folds each of the first `M` rows alone from its starting accumulator
    into the Worker's reference slots."""
    var init = F32Ptr(unsafe_from_address=_vt(wk, O_INIT))
    var single = F32Ptr(unsafe_from_address=_vt(wk, O_SINGLE))
    var ref_ = F32Ptr(unsafe_from_address=_vt(wk, O_REF))
    for m in range(M):
        single.unsafe_store(init.unsafe_offset(m * 64).unsafe_load[width=64]())
        comptime if fmt == 0:
            _gemv_accumulate(single, w, xs.unsafe_offset(m * stride), KC)
        else:
            # Not `aligned`: that takes the fold path, so the reference
            # is the per-block arm and the check is fold vs per-block.
            _gemv_accumulate_mxfp8[fmt == 2, False](
                single, w, xs.unsafe_offset(m * stride), KC
            )
        ref_.unsafe_offset(m * 64).unsafe_store(single.unsafe_load[width=64]())


@inline(.never)
def _batched[
    fmt: Int, M: Int, aligned: Bool
](wk: Int, stride: Int, w: U8Ptr, xs: I32Ptr):
    """One batched fold on `M` rows into the guarded accumulator region."""
    var acc = F32Ptr(unsafe_from_address=_vt(wk, O_ACC))
    var slots = acc.unsafe_offset(64)
    comptime if fmt == 0:
        _gemv_accumulate_batched[M](slots, w, xs, stride, KC)
    else:
        _gemv_accumulate_mxfp8_batched[M, scale_once=fmt == 2, aligned=aligned](
            slots, w, xs, stride, KC
        )


@inline(.never)
def _case[fmt: Int, M: Int, aligned: Bool](wk: Int, mi: Int, odd: Int):
    """Runs the batched fold and the `M` single folds at the stride `odd`
    selects, and adds the case's counts to the Worker's result block."""
    var stride = ROW_WORDS + odd
    var w = U8Ptr(unsafe_from_address=_vt(wk, O_W))
    var xsrc = I32Ptr(unsafe_from_address=_vt(wk, O_XSRC))
    var xs = I32Ptr(unsafe_from_address=_vt(wk, O_XS))
    var acc = F32Ptr(unsafe_from_address=_vt(wk, O_ACC))
    var init = F32Ptr(unsafe_from_address=_vt(wk, O_INIT))
    var ref_ = F32Ptr(unsafe_from_address=_vt(wk, O_REF))
    var cnt = I32Ptr(unsafe_from_address=_vt(wk, O_CNT))
    # Rows at `stride`; every word the rows do not own is NaN.
    for i in range(MAX_M * (ROW_WORDS + 1) + 64):
        xs.unsafe_offset(i).unsafe_store(NAN_BITS)
    for r in range(MAX_M):
        for p in range(ROW_WORDS):
            xs.unsafe_offset(r * stride + p).unsafe_store(
                xsrc.unsafe_offset(r * ROW_WORDS + p).unsafe_load()
            )
    _ref_rows[fmt, aligned](wk, M, stride, w, xs)
    var accw = acc.unsafe_bitcast[Int32]()
    for i in range(ACC_WORDS):
        accw.unsafe_offset(i).unsafe_store(NAN_BITS)
    for i in range(M * 64):
        acc.unsafe_offset(64 + i).unsafe_store(
            init.unsafe_offset(i).unsafe_load()
        )
    _syncht()
    _batched[fmt, M, aligned](wk, stride, w, xs)
    _syncht()
    var refw = ref_.unsafe_bitcast[Int32]()
    var mism = 0
    var nonfinite = 0
    for i in range(M * 64):
        var got = accw.unsafe_offset(64 + i).unsafe_load()
        var want = refw.unsafe_offset(i).unsafe_load()
        if got != want:
            mism += 1
        if (want & Int32(0x7F800000)) == Int32(0x7F800000):
            nonfinite += 1
    var n_guard = 0
    for i in range(64):
        if accw.unsafe_offset(i).unsafe_load() != NAN_BITS:
            n_guard += 1
    for i in range(64 + M * 64, ACC_WORDS):
        if accw.unsafe_offset(i).unsafe_load() != NAN_BITS:
            n_guard += 1
    var slot = (mi * 2 + Int(aligned)) * 2 + odd
    var c = cnt.unsafe_offset(2 * slot)
    c.unsafe_store(c.unsafe_load() + Int32(mism))
    c = cnt.unsafe_offset(2 * slot + 1)
    c.unsafe_store(c.unsafe_load() + Int32(n_guard))
    c = cnt.unsafe_offset(CNT_NONFINITE)
    c.unsafe_store(c.unsafe_load() + Int32(nonfinite))
    c = cnt.unsafe_offset(CNT_RUNS)
    c.unsafe_store(c.unsafe_load() + 1)


@inline(.never)
def _all_m[fmt: Int, aligned: Bool](wk: Int):
    """Every batch size of the format at both strides."""
    for odd in range(2):
        _case[fmt, 1, aligned](wk, _m_index(1), odd)
        _case[fmt, 2, aligned](wk, _m_index(2), odd)
        _case[fmt, 3, aligned](wk, _m_index(3), odd)
        comptime if fmt != 2:
            _case[fmt, 4, aligned](wk, _m_index(4), odd)
            _case[fmt, 6, aligned](wk, _m_index(6), odd)
            _case[fmt, 8, aligned](wk, _m_index(8), odd)


@inline(.never)
def gemv_stage_kernel[
    fmt: Int
](Y: I32Ptr, X: F16Ptr, INIT: F32Ptr, W6: U8Ptr, W8: U8Ptr):
    """Worker `wk = 4 core + tid` stages its grid, activations and starting
    accumulators, runs the cases of format `fmt` (0 MXFP6, 1 MXFP8, 2 MXFP8
    scale-once) and DMAs its counts back."""
    var tid = Int(npu_thread_idx())
    if tid >= WORKERS:
        return
    var wk = Int(npu_core_idx()) * WORKERS + tid
    var wdst = U8Ptr(unsafe_from_address=_vt(wk, O_W))
    comptime if fmt == 0:
        _stage(tid, W6.unsafe_offset(wk * B6), wdst, B6)
    else:
        _stage(tid, W8.unsafe_offset(wk * B8), wdst, B8)
    _stage(
        tid,
        X.unsafe_bitcast[UInt8]().unsafe_offset(wk * MAX_M * ROW_WORDS * 4),
        U8Ptr(unsafe_from_address=_vt(wk, O_XSRC)),
        MAX_M * ROW_WORDS * 4,
    )
    _stage(
        tid,
        INIT.unsafe_bitcast[UInt8]().unsafe_offset(wk * MAX_M * 64 * 4),
        U8Ptr(unsafe_from_address=_vt(wk, O_INIT)),
        MAX_M * 64 * 4,
    )
    var cnt = I32Ptr(unsafe_from_address=_vt(wk, O_CNT))
    for i in range(NCNT):
        cnt.unsafe_offset(i).unsafe_store(0)
    _syncht()
    comptime if fmt == 0:
        _all_m[fmt, False](wk)
    else:
        _all_m[fmt, False](wk)
        _all_m[fmt, True](wk)
    _syncht()
    _stage(
        tid,
        cnt.unsafe_bitcast[UInt8](),
        Y.unsafe_bitcast[UInt8]().unsafe_offset(wk * NCNT * 4),
        NCNT * 4,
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


def _scale_byte(mode: Int, lo: Int, hi: Int, mut rng: UInt32) -> UInt8:
    """A block scale byte of the Worker's distribution `mode`: a narrow mid
    range, the two extremes `lo` / `hi` mixed, or the full range."""
    var r = Int(_next(rng) >> 8)
    if mode == 0:
        return UInt8(124 + r % 7)
    if mode == 1:
        return UInt8(lo if (r & 1) == 0 else hi)
    return UInt8(lo + r % (hi - lo + 1))


struct Fixture(Movable):
    """Host data of all `NW` Workers."""

    var w6: List[UInt8]
    """`[NW][B6]` MXFP6 grids."""
    var w8: List[UInt8]
    """`[NW][B8]` MXFP8 grids."""
    var x: List[Float16]
    """`[NW][MAX_M][2 ROW_WORDS]` activation rows."""
    var init: List[Float32]
    """`[NW][MAX_M][64]` starting accumulators."""

    def __init__(out self, seed: UInt32):
        self.w6 = List[UInt8](length=NW * B6, fill=0)
        self.w8 = List[UInt8](length=NW * B8, fill=0)
        self.x = List[Float16](length=NW * MAX_M * ROW_WORDS * 2, fill=0)
        self.init = List[Float32](length=NW * MAX_M * 64, fill=0)
        var rng = seed
        comptime C6 = Int(MXFP6_NUM_BYTES_PER_CHUNK)
        comptime C8 = Int(MXFP8_NUM_BYTES_PER_CHUNK)
        for wk in range(NW):
            var mode = wk % 3
            for c in range(KC):
                for s in range(128):
                    self.w6[wk * B6 + c * C6 + s] = _scale_byte(
                        mode,
                        Int(MXFP6_MIN_FOLDED_SCALE_BYTE),
                        Int(MXFP6_MAX_SCALE_BYTE),
                        rng,
                    )
                    self.w8[wk * B8 + c * C8 + s] = _scale_byte(
                        mode,
                        Int(MXFP8_MIN_FOLDED_SCALE_BYTE),
                        Int(MXFP8_MAX_SCALE_BYTE),
                        rng,
                    )
                for v in range(128, C6):
                    self.w6[wk * B6 + c * C6 + v] = UInt8(_next(rng) & 0xFF)
                for v in range(128, C8):
                    var code = Int(_next(rng) & 0xFF)
                    if (code & 0x7F) == 0x7F:
                        code ^= 1
                    self.w8[wk * B8 + c * C8 + v] = UInt8(code)
            for i in range(MAX_M * ROW_WORDS * 2):
                self.x[wk * MAX_M * ROW_WORDS * 2 + i] = Float16(
                    Float32(_next(rng) & 0xFFFF) / 32768.0 - 1.0
                )
            for i in range(MAX_M * 64):
                self.init[wk * MAX_M * 64 + i] = (
                    Float32(_next(rng) & 0xFFFF) / 32768.0 - 1.0
                )


def _fmt_name(fmt: Int) -> String:
    if fmt == 0:
        return "mxfp6"
    if fmt == 1:
        return "mxfp8"
    return "mxfp8_scale_once"


def _expected_runs(fmt: Int) -> Int:
    """Cases one Worker runs: batch sizes x strides x aligned arms."""
    if fmt == 0:
        return 6 * 2
    if fmt == 1:
        return 6 * 2 * 2
    return 3 * 2 * 2


def _check(fmt: Int, y: List[Int32]) -> Int:
    """Gates one format's counts; returns the number of failed gates."""
    var fails = 0
    var bad_runs = 0
    var nonfinite = 0
    for wk in range(NW):
        if Int(y[wk * NCNT + CNT_RUNS]) != _expected_runs(fmt):
            bad_runs += 1
        nonfinite += Int(y[wk * NCNT + CNT_NONFINITE])
    for slot in range(CASES):
        var mism = 0
        var n_guard = 0
        for wk in range(NW):
            mism += Int(y[wk * NCNT + 2 * slot])
            n_guard += Int(y[wk * NCNT + 2 * slot + 1])
        if mism != 0 or n_guard != 0:
            fails += 1
            print(
                "GEMV_STAGE fmt=",
                _fmt_name(fmt),
                "m_index=",
                slot // 4,
                "aligned=",
                (slot // 2) % 2,
                "odd_stride=",
                slot % 2,
                "mismatch_words=",
                mism,
                "guard_words=",
                n_guard,
                "FAIL",
            )
    var ok = fails == 0 and bad_runs == 0 and nonfinite == 0
    print(
        "GEMV_STAGE fmt=",
        _fmt_name(fmt),
        "failed_cases=",
        fails,
        "workers_with_wrong_run_count=",
        bad_runs,
        "nonfinite_reference_words=",
        nonfinite,
        "PASS" if ok else "FAIL",
    )
    return 0 if ok else 1


def main() raises:
    var ctx = DeviceContext.qaic()
    var fx = Fixture(2026)
    var xd = ctx.enqueue_create_buffer[DType.float16](len(fx.x))
    var initd = ctx.enqueue_create_buffer[DType.float32](len(fx.init))
    var w6d = ctx.enqueue_create_buffer[DType.uint8](NW * B6)
    var w8d = ctx.enqueue_create_buffer[DType.uint8](NW * B8)
    var yd = ctx.enqueue_create_buffer[DType.int32](NW * NCNT)
    yd.enqueue_fill(0)
    ctx.enqueue_copy(xd, fx.x.unsafe_ptr())
    ctx.enqueue_copy(initd, fx.init.unsafe_ptr())
    ctx.enqueue_copy(w6d, fx.w6.unsafe_ptr())
    ctx.enqueue_copy(w8d, fx.w8.unsafe_ptr())
    ctx.synchronize()
    var fails = 0
    comptime for fmt in range(3):
        yd.enqueue_fill(0)
        var f = ctx.compile_function[gemv_stage_kernel[fmt]]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=CORES),
            f,
            yd,
            xd,
            initd,
            w6d,
            w8d,
        )
        ctx.synchronize()
        var y = List[Int32](length=NW * NCNT, fill=0)
        ctx.enqueue_copy(y.unsafe_ptr(), yd)
        ctx.synchronize()
        fails += _check(fmt, y)
    print("GEMV_STAGE_RESULT", "PASS" if fails == 0 else "FAIL")
    if fails != 0:
        exit(1)
