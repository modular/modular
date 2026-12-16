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

# Byte-compare gate for the fused MXINT8 int8 -> HMX crouton builders.
#
# The split-barrier prefill `_convert` fuses the int8 -> fp16 per-block-32 widen
# INTO the crouton pack for both K (`cm`) and V (`rm`), replacing the two-step
# "widen int8 into fp16 K_rm/V_rm, then generic pack". This test builds
# the crouton BOTH ways from the SAME int8 + scale tile and byte-compares the
# full BN*D*2-byte crouton tiles for K and V. The fused path is bit-identical to
# the two-step by construction (same widen+scale math, relocated before the
# crouton shuffle/transpose), so the comparison must be exact (`==` on bytes).
#
# Coverage: D in {256, 512, 576} at mx_block=32, plus 512 and 576 at the
# 64-block the gcd rule selects for MLA's 576-wide row (576 % 128 == 64 also
# exercises the builders' 64-column row tail); kv_rows in {64, 37, 32, 1}
# (full, ragged %32, exact-32-block, extreme) to exercise the partial-tile n/k
# pad on both builders.

from qaic_max import NPUExecutionConfiguration

from qaic_std.hmx import (
    HMX_ALIGNMENT,
    QAicHMXDims,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)
from qaic_std.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_udma_wait,
)
from qaic_std.target import (
    hmx_thread_id,
    npu_thread_idx,
    num_hvx_threads,
)
from max.gpu.host import DeviceContext
from std.memory import AddressSpace
from std.sys import exit, size_of

from qaic_std.dma import DMAOps
from qaic_std.sync import _syncht
from qaic_max.sync import sync_threads
from builtin_kernels.qaic.attention._mha_per_tile_split_barrier import (
    BN,
    FA_NUM_CROUTON_HVX,
    _cm_i8_to_crouton_mxblock,
    _kvshared_i8_to_croutons_mxblock,
    _rm_i8_to_crouton_mxblock,
    _widen_i8_to_f16_mxblock,
)


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s


def _vtcm_align(off: Int, align: Int) -> Int:
    return (off + align - 1) & ~(align - 1)


def _vbump(
    base: Pointer[UInt8, MutUnsafeAnyOrigin],
    mut used: Int,
    size: Int,
    align: Int,
) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    var off = _vtcm_align(used, align)
    used = off + size
    return base.unsafe_offset(off)


@inline(.always)
def _bar(thread_id: UInt32):
    """All-thread barrier. Each thread drains its own stores first: the
    counting barrier fences only its last arriver, so without the drain a
    stage can read another thread's stores before they land."""
    _syncht()
    sync_threads(thread_id)


def bytecmp_kernel[
    D: Int,
    MB: Int,
    KVR: Int,
    SC_HOIST: Bool = True,
    SHARED: Bool = False,
](
    i8k_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    i8v_ddr: Pointer[UInt8, MutUnsafeAnyOrigin],
    sck_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    scv_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    out_k_ref: Pointer[Float16, MutUnsafeAnyOrigin],
    out_k_fused: Pointer[Float16, MutUnsafeAnyOrigin],
    out_v_ref: Pointer[Float16, MutUnsafeAnyOrigin],
    out_v_fused: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Builds K/V croutons two ways (two-step widen+pack vs fused) from the same
    int8 + scale tile and DMAs both out for a host byte-compare."""
    comptime SB = D // MB  # per-token scale-block count (== D/mx_block)
    comptime KV_BYTES = BN * D  # int8, 1 byte/elem
    # Scale tile padded +128B (64 fp16) for the width=64 over-read in the widen.
    comptime SC_ELEMS = BN * SB + 64
    comptime SC_BYTES = SC_ELEMS * size_of[Float16]()
    comptime RM_BYTES = BN * D * size_of[Float16]()
    comptime CR_BYTES = BN * D * size_of[Float16]()

    var thread_id = UInt32(npu_thread_idx())
    var hmx_tid = UInt32(hmx_thread_id())
    var is_hmx = thread_id == hmx_tid
    var is_dma = is_hmx
    var is_hvx = thread_id < UInt32(num_hvx_threads())

    var vtcm = qshim_get_base_vtcm_addr()
    var used = 0
    var i8k = _vbump(vtcm, used, KV_BYTES, HMX_ALIGNMENT)
    var i8v = _vbump(vtcm, used, KV_BYTES, HMX_ALIGNMENT)
    var sck = _vbump(vtcm, used, SC_BYTES, HMX_ALIGNMENT)
    var scv = _vbump(vtcm, used, SC_BYTES, HMX_ALIGNMENT)
    var Krm = _vbump(vtcm, used, RM_BYTES, HMX_ALIGNMENT)
    var Vrm = _vbump(vtcm, used, RM_BYTES, HMX_ALIGNMENT)
    var Kcr_ref = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)
    var Vcr_ref = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)
    var Kcr_fused = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)
    var Vcr_fused = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)

    # cm weight dims for K, rm weight dims for V (match the prod `_convert`).
    var k_wt = QAicHMXDims(
        n_dim=Int32(1),
        x_dim=Int32(D),
        y_dim=Int32(BN),
        d_dim=Int32(0),
        elem_size=Int32(0),
    )
    var v_wt = QAicHMXDims(
        n_dim=Int32(1),
        x_dim=Int32(BN),
        y_dim=Int32(D),
        d_dim=Int32(0),
        elem_size=Int32(0),
    )

    # DMA int8 KV + fp16 scales into VTCM (T4/DMA thread).
    if is_dma:
        var hk = DMAOps.submit_2d_unsafe(
            thread_id,
            i8k_ddr,
            i8k,
            UInt32(BN),
            UInt32(D),
            UInt32(D),
            UInt32(D),
            True,
            0,
        )
        _ = qshim_udma_wait(hk)
        var hv = DMAOps.submit_2d_unsafe(
            thread_id,
            i8v_ddr,
            i8v,
            UInt32(BN),
            UInt32(D),
            UInt32(D),
            UInt32(D),
            True,
            0,
        )
        _ = qshim_udma_wait(hv)
        var hsk = DMAOps.submit_2d_unsafe(
            thread_id,
            sck_ddr.unsafe_bitcast[UInt8](),
            sck,
            UInt32(BN),
            UInt32(SB * 2),
            UInt32(SB * 2),
            UInt32(SB * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(hsk)
        var hsv = DMAOps.submit_2d_unsafe(
            thread_id,
            scv_ddr.unsafe_bitcast[UInt8](),
            scv,
            UInt32(BN),
            UInt32(SB * 2),
            UInt32(SB * 2),
            UInt32(SB * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(hsv)
    _bar(thread_id)

    # ---- Path A: two-step reference (widen int8 -> K_rm/V_rm, then generic
    # pack).
    # Mirrors the `_convert` else-mxblock branch exactly.
    if is_hvx:
        comptime rows_per_hvx = BN // num_hvx_threads()
        var wr0 = Int(thread_id) * rows_per_hvx
        _widen_i8_to_f16_mxblock[D=D, BS=MB](
            Krm.unsafe_bitcast[Float16]().unsafe_offset(wr0 * D),
            i8k.unsafe_offset(wr0 * D),
            sck.unsafe_bitcast[Float16]().unsafe_offset(wr0 * SB),
            rows_per_hvx,
        )
        _widen_i8_to_f16_mxblock[D=D, BS=MB](
            Vrm.unsafe_bitcast[Float16]().unsafe_offset(wr0 * D),
            i8v.unsafe_offset(wr0 * D),
            scv.unsafe_bitcast[Float16]().unsafe_offset(wr0 * SB),
            rows_per_hvx,
        )
        # Zero-pad partial-tile rows (this thread's share), like `_convert`.
        comptime if KVR < BN:
            var zv = SIMD[.float16, 32](0)
            var k_rm_p = Krm.unsafe_bitcast[Float16]()
            var v_rm_p = Vrm.unsafe_bitcast[Float16]()
            for r in range(wr0, wr0 + rows_per_hvx):
                if r >= KVR:
                    comptime for cv in range(D // 32):
                        k_rm_p.unsafe_store[width=32](r * D + cv * 32, zv)
                        v_rm_p.unsafe_store[width=32](r * D + cv * 32, zv)
    _bar(thread_id)

    if is_hvx and thread_id < UInt32(FA_NUM_CROUTON_HVX):
        _ = hmx_cm_matmul_rhs_to_crouton_16b(
            Kcr_ref,
            Krm,
            Pointer(to=k_wt).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
        _ = hmx_rm_matmul_rhs_to_crouton_16b(
            Vcr_ref,
            Vrm,
            Pointer(to=v_wt).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
    _bar(thread_id)

    # ---- Path B: fused int8 -> crouton (the code under test).
    if is_hvx:
        comptime if SHARED:
            # One row serving as K and V (the host made i8v/scv copies of
            # i8k/sck, so the two-step reference is unchanged).
            _kvshared_i8_to_croutons_mxblock[D=D, BS=MB, sc_hoist=SC_HOIST](
                Kcr_fused,
                Vcr_fused,
                i8k,
                sck.unsafe_bitcast[Float16](),
                KVR,
                thread_id,
            )
        else:
            _cm_i8_to_crouton_mxblock[D=D, BS=MB, sc_hoist=SC_HOIST](
                Kcr_fused, i8k, sck.unsafe_bitcast[Float16](), KVR, thread_id
            )
            _rm_i8_to_crouton_mxblock[D=D, BS=MB, sc_hoist=SC_HOIST](
                Vcr_fused, i8v, scv.unsafe_bitcast[Float16](), KVR, thread_id
            )
    _bar(thread_id)

    # ---- DMA all four crouton tiles out (BN rows of D*2 bytes; width < 64 KiB).
    if is_dma:
        var a = DMAOps.submit_2d_unsafe(
            thread_id,
            Kcr_ref,
            out_k_ref.unsafe_bitcast[UInt8](),
            UInt32(BN),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(a)
        var b = DMAOps.submit_2d_unsafe(
            thread_id,
            Kcr_fused,
            out_k_fused.unsafe_bitcast[UInt8](),
            UInt32(BN),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(b)
        var c = DMAOps.submit_2d_unsafe(
            thread_id,
            Vcr_ref,
            out_v_ref.unsafe_bitcast[UInt8](),
            UInt32(BN),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(c)
        var e = DMAOps.submit_2d_unsafe(
            thread_id,
            Vcr_fused,
            out_v_fused.unsafe_bitcast[UInt8](),
            UInt32(BN),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(e)
    _bar(thread_id)


def _first_mismatch(
    refp: Pointer[Float16, MutUnsafeAnyOrigin],
    fused: Pointer[Float16, MutUnsafeAnyOrigin],
    n_elems: Int,
) -> Int:
    """Returns the first fp16-element index where the two crouton tiles differ
    bit-for-bit, or -1 if identical. Compares the raw 16-bit patterns so a NaN
    payload difference also counts as a mismatch."""
    var rp = refp.unsafe_bitcast[UInt16]()
    var fp = fused.unsafe_bitcast[UInt16]()
    for i in range(n_elems):
        if rp.unsafe_offset(i)[] != fp.unsafe_offset(i)[]:
            return i
    return -1


def run_case[
    D: Int,
    MB: Int,
    KVR: Int,
    SC_HOIST: Bool = True,
    SHARED: Bool = False,
](ctx: DeviceContext, seed: UInt32, label: String) raises -> Bool:
    comptime SB = D // MB
    var kv_elems = BN * D
    var sc_elems = BN * SB
    var cr_elems = BN * D

    var i8k_h = List(length=kv_elems, fill=UInt8(0))
    var i8v_h = List(length=kv_elems, fill=UInt8(0))
    var sck_h = List(length=sc_elems, fill=Float16(0))
    var scv_h = List(length=sc_elems, fill=Float16(0))

    var rng = Rng(s=seed)
    # int8 codes in [-127, 127], stored as two's-complement bytes.
    for i in range(kv_elems):
        i8k_h[i] = UInt8(Int(rng.next_u32() % 255) - 127)
        i8v_h[i] = UInt8(Int(rng.next_u32() % 255) - 127)
    # Per-(token, block) fp16 scales in a small positive range so
    # float(int8) * scale stays well inside fp16 finite range.
    for i in range(sc_elems):
        sck_h[i] = Float16(0.02 + Float32(Int(rng.next_u32() % 64)) / 256.0)
        scv_h[i] = Float16(0.02 + Float32(Int(rng.next_u32() % 64)) / 256.0)

    # Shared-row case: the reference packs the same bytes for V as for K.
    comptime if SHARED:
        for i in range(kv_elems):
            i8v_h[i] = i8k_h[i]
        for i in range(sc_elems):
            scv_h[i] = sck_h[i]
    var i8k_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var i8v_d = ctx.enqueue_create_buffer[.uint8](kv_elems)
    var sck_d = ctx.enqueue_create_buffer[.float16](sc_elems)
    var scv_d = ctx.enqueue_create_buffer[.float16](sc_elems)
    var okr_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    var okf_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    var ovr_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    var ovf_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    ctx.enqueue_copy(i8k_d, i8k_h)
    ctx.enqueue_copy(i8v_d, i8v_h)
    ctx.enqueue_copy(sck_d, sck_h)
    ctx.enqueue_copy(scv_d, scv_h)
    ctx.synchronize()

    comptime kernel = bytecmp_kernel[
        D=D, MB=MB, KVR=KVR, SC_HOIST=SC_HOIST, SHARED=SHARED
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=1),
        compiled,
        i8k_d,
        i8v_d,
        sck_d,
        scv_d,
        okr_d,
        okf_d,
        ovr_d,
        ovf_d,
    )
    ctx.synchronize()

    var okr_h = List(length=cr_elems, fill=Float16(0))
    var okf_h = List(length=cr_elems, fill=Float16(0))
    var ovr_h = List(length=cr_elems, fill=Float16(0))
    var ovf_h = List(length=cr_elems, fill=Float16(0))
    ctx.enqueue_copy(okr_h, okr_d)
    ctx.enqueue_copy(okf_h, okf_d)
    ctx.enqueue_copy(ovr_h, ovr_d)
    ctx.enqueue_copy(ovf_h, ovf_d)
    ctx.synchronize()

    var km = _first_mismatch(okr_h.unsafe_ptr(), okf_h.unsafe_ptr(), cr_elems)
    var vm = _first_mismatch(ovr_h.unsafe_ptr(), ovf_h.unsafe_ptr(), cr_elems)
    var passed = km < 0 and vm < 0
    print(
        "  ",
        label,
        " D=",
        D,
        " kv_rows=",
        KVR,
        " K_mismatch@",
        km,
        " V_mismatch@",
        vm,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = i8k_h^
    _ = i8v_h^
    _ = sck_h^
    _ = scv_h^
    return passed


def _run_d[
    D: Int, MB: Int = 32, SC_HOIST: Bool = True, SHARED: Bool = False
](ctx: DeviceContext) raises -> Bool:
    var ok = True
    ok = (
        run_case[D=D, MB=MB, SC_HOIST=SC_HOIST, SHARED=SHARED, KVR=64](
            ctx, UInt32(0x1000 + D), String("full   ")
        )
        and ok
    )
    ok = (
        run_case[D=D, MB=MB, SC_HOIST=SC_HOIST, SHARED=SHARED, KVR=37](
            ctx, UInt32(0x2000 + D), String("ragged ")
        )
        and ok
    )
    ok = (
        run_case[D=D, MB=MB, SC_HOIST=SC_HOIST, SHARED=SHARED, KVR=32](
            ctx, UInt32(0x3000 + D), String("exact32")
        )
        and ok
    )
    ok = (
        run_case[D=D, MB=MB, SC_HOIST=SC_HOIST, SHARED=SHARED, KVR=1](
            ctx, UInt32(0x4000 + D), String("one    ")
        )
        and ok
    )
    return ok


def main() raises:
    print("== test_fa_int8_crouton_bytecmp: fused vs two-step crouton pack ==")
    with DeviceContext.qaic() as ctx:
        var ok256 = _run_d[D=256](ctx)
        var ok512 = _run_d[D=512](ctx)
        var ok576 = _run_d[D=576](ctx)
        var ok512b64 = _run_d[D=512, MB=64](ctx)
        var ok576b64 = _run_d[D=576, MB=64](ctx)
        # The builders with the per-token scale hoist off (the generic
        # converter's loop nest) must produce the same bytes as with it on.
        var ok576b64_nh = _run_d[D=576, MB=64, SC_HOIST=False](ctx)
        var ok512_nh = _run_d[D=512, MB=32, SC_HOIST=False](ctx)
        # Shared-row builder (one widen, both croutons) vs the two-step.
        var ok576_sh = _run_d[D=576, MB=64, SHARED=True](ctx)
        var ok512_sh = _run_d[D=512, MB=32, SHARED=True](ctx)
        print("")
        print("==== summary ====")
        print("  D=256 mb32 : ", "PASS" if ok256 else "FAIL")
        print("  D=512 mb32 : ", "PASS" if ok512 else "FAIL")
        print("  D=576 mb32 : ", "PASS" if ok576 else "FAIL")
        print("  D=512 mb64 : ", "PASS" if ok512b64 else "FAIL")
        print("  D=576 mb64 : ", "PASS" if ok576b64 else "FAIL")
        print("  D=576 mb64 no-hoist : ", "PASS" if ok576b64_nh else "FAIL")
        print("  D=512 mb32 no-hoist : ", "PASS" if ok512_nh else "FAIL")
        print("  D=576 mb64 shared : ", "PASS" if ok576_sh else "FAIL")
        print("  D=512 mb32 shared : ", "PASS" if ok512_sh else "FAIL")
        if not (
            ok256
            and ok512
            and ok576
            and ok512b64
            and ok576b64
            and ok576b64_nh
            and ok512_nh
            and ok576_sh
            and ok512_sh
        ):
            exit(1)
