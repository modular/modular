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

# Byte-compare gate for the M-aware Q croutonizer in the split-barrier FA
# prologue (`_mha_per_tile_split_barrier._m32_croutonize_q`).
#
# The prologue converts the [BM=32, D] Q M-tile from row-major VTCM to the HMX
# crouton layout. The generic converter (`hmx_rm_matmul_lhs_to_crouton_16b`)
# always converts the full zero-padded tile; the M-aware croutonizer converts
# only the real row-pairs (`n_real_pairs = (q_rows+1)//2`) and SKIPS the dead
# crouton region entirely (don't-care: the softmax pair loop breaks at q_rows
# and in-load masks rows >= q_rows to -inf, and the epilogue touches only
# q_rows rows -- see `_m32_croutonize_q`'s containment argument).
#
# This test builds the Q crouton BOTH ways from the SAME Q tile:
#
#   ref : zero-pad Q_rm rows >= q_rows (the legacy prologue behavior), then
#         generic full-tile pack.
#   maw : POISON Q_rm rows >= q_rows (0x7E bytes) and PRE-POISON the output
#         crouton (0xA5 bytes), then `_m32_croutonize_q`.
#
# and asserts, per dtile: (1) real pairs (p < n_real_pairs) bit-identical to
# the generic ref -- incl. the zero-synthesized odd row of a ragged last pair;
# this also proves dead Q_rm rows are never read (0x7E would leak otherwise);
# (2) dead pairs still hold the 0xA5 poison -- proves the skip actually skips
# and nothing writes out of bounds into the dead region.
#
# Comparisons are exact (raw 16-bit patterns), same standard as
# `test_fa_int8_crouton_bytecmp`. Coverage: D in {96, 256, 512, 576} (96 =
# the vision tower, 256/512 = gemma4
# sliding / global head dims, and the 512 + 64 MLA absorbed-decode row),
# q_rows in {1, 2, 5, 8, 31, 32} (decode-as-prefill, spec-verify, odd-pair,
# full-tile).

from qaic_max import NPUExecutionConfiguration

from qaic_std.hmx import (
    HMX_ALIGNMENT,
    hmx_crouton_dims_from_flat,
    hmx_flat_dims_yd,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_rm_matmul_lhs_to_crouton_16b,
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
from std.memory import AddressSpace, bitcast
from std.sys import exit, size_of

from qaic_std.dma import DMAOps
from qaic_max.sync import sync_threads
from builtin_kernels.qaic.attention._mha_per_tile_split_barrier import (
    BM,
    FA_NUM_CROUTON_HVX,
    _m32_croutonize_q,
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


def q_bytecmp_kernel[
    D: Int,
    QR: Int,
](
    q_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    out_ref: Pointer[Float16, MutUnsafeAnyOrigin],
    out_maw: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Builds the Q crouton two ways (legacy zero-pad + generic full-tile pack
    vs M-aware pack with poisoned dead rows) and DMAs both out for a host
    byte-compare."""
    comptime Q_BYTES = BM * D * size_of[Float16]()

    var thread_id = UInt32(npu_thread_idx())
    var hmx_tid = UInt32(hmx_thread_id())
    var is_hmx = thread_id == hmx_tid
    var is_dma = is_hmx
    var is_hvx = thread_id < UInt32(num_hvx_threads())

    var vtcm = qshim_get_base_vtcm_addr()
    var used = 0
    var Qrm = _vbump(vtcm, used, Q_BYTES, HMX_ALIGNMENT)
    var Qcr_ref = _vbump(vtcm, used, Q_BYTES, HMX_ALIGNMENT)
    var Qcr_maw = _vbump(vtcm, used, Q_BYTES, HMX_ALIGNMENT)

    # Same descriptors the production caller builds (mha_ragged_paged).
    var q_flat = hmx_flat_dims_yd(BM, D)
    var q_cr_dims = hmx_crouton_dims_from_flat(q_flat)

    # DMA the full BM-row random Q tile into VTCM (T4/DMA thread).
    if is_dma:
        var hq = DMAOps.submit_2d_unsafe(
            thread_id,
            q_ddr.unsafe_bitcast[UInt8](),
            Qrm,
            UInt32(BM),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(hq)
    sync_threads(thread_id)

    # ---- Path A: legacy reference. Zero-pad rows >= QR (each HVX thread its
    # share, exactly like the old prologue), then generic full-tile pack.
    if is_hvx:
        comptime rows_per_hvx = BM // num_hvx_threads()
        var r0 = Int(thread_id) * rows_per_hvx
        var zv = SIMD[.float16, 32](0)
        var q_rm_p = Qrm.unsafe_bitcast[Float16]()
        for r in range(r0, r0 + rows_per_hvx):
            if r >= QR:
                comptime for cv in range(D // 32):
                    q_rm_p.unsafe_store[width=32](r * D + cv * 32, zv)
    sync_threads(thread_id)

    if is_hvx and thread_id < UInt32(FA_NUM_CROUTON_HVX):
        _ = hmx_rm_matmul_lhs_to_crouton_16b(
            Qcr_ref,
            Qrm,
            Pointer(to=q_cr_dims).unsafe_bitcast[UInt8](),
            Pointer(to=q_flat).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
    sync_threads(thread_id)

    # ---- Poison: dead Q_rm rows get 0x7E bytes (must never be read by the
    # M-aware pack); the output crouton gets 0xA5 bytes (dead region must be
    # explicitly zero-filled, not inherited).
    if is_hvx and thread_id == 0:
        var poison_rm = SIMD[.uint8, 128](0x7E)
        for r in range(QR, BM):
            comptime for cb in range(D * 2 // 128):
                Qrm.unsafe_store[width=128](r * D * 2 + cb * 128, poison_rm)
        var poison_cr = SIMD[.uint8, 128](0xA5)
        comptime for cb in range(Q_BYTES // 128):
            Qcr_maw.unsafe_store[width=128](cb * 128, poison_cr)
    sync_threads(thread_id)

    # ---- Path B: M-aware pack (the code under test), all-HVX dtile split.
    if is_hvx:
        _m32_croutonize_q[.float16, D](Qcr_maw, Qrm, QR, thread_id)
    sync_threads(thread_id)

    # ---- DMA both croutons out (BM rows of D*2 bytes).
    if is_dma:
        var a = DMAOps.submit_2d_unsafe(
            thread_id,
            Qcr_ref,
            out_ref.unsafe_bitcast[UInt8](),
            UInt32(BM),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(a)
        var b = DMAOps.submit_2d_unsafe(
            thread_id,
            Qcr_maw,
            out_maw.unsafe_bitcast[UInt8](),
            UInt32(BM),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(b)
    sync_threads(thread_id)


def _first_real_mismatch[
    D: Int
](
    refp: Pointer[Float16, MutUnsafeAnyOrigin],
    maw: Pointer[Float16, MutUnsafeAnyOrigin],
    q_rows: Int,
) -> Int:
    """Returns the first fp16-element index inside a REAL pair (p <
    n_real_pairs, any dtile) where the two croutons differ bit-for-bit, or
    -1 if all real pairs are identical."""
    var rp = refp.unsafe_bitcast[UInt16]()
    var mp = maw.unsafe_bitcast[UInt16]()
    var n_real_pairs = (q_rows + 1) // 2
    for dt in range(D // 32):
        for p in range(n_real_pairs):
            var base = dt * 1024 + p * 64
            for i in range(64):
                if rp.unsafe_offset(base + i)[] != mp.unsafe_offset(base + i)[]:
                    return base + i
    return -1


def _first_dead_touched[
    D: Int
](maw: Pointer[Float16, MutUnsafeAnyOrigin], q_rows: Int,) -> Int:
    """Returns the first fp16-element index inside a DEAD pair (p >=
    n_real_pairs) that no longer holds the 0xA5A5 poison (i.e. the skip
    version wrote where it must not), or -1 if the dead region is intact."""
    var mp = maw.unsafe_bitcast[UInt16]()
    var n_real_pairs = (q_rows + 1) // 2
    for dt in range(D // 32):
        for p in range(n_real_pairs, 16):
            var base = dt * 1024 + p * 64
            for i in range(64):
                if mp.unsafe_offset(base + i)[] != UInt16(0xA5A5):
                    return base + i
    return -1


def run_case[
    D: Int,
    QR: Int,
](ctx: DeviceContext, seed: UInt32) raises -> Bool:
    var q_elems = BM * D

    var q_h = List(length=q_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(q_elems):
        # Random 16-bit patterns restricted to finite fp16 (any exponent
        # field but the all-ones NaN/inf one) so generic and M-aware paths
        # see arbitrary payload bits.
        var bits = UInt16(rng.next_u32() & 0xFFFF)
        if (bits & 0x7C00) == 0x7C00:
            bits &= 0xBFFF
        q_h[i] = bitcast[.float16, 1](UInt16(bits))[0]

    var q_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var oref_d = ctx.enqueue_create_buffer[.float16](q_elems)
    var omaw_d = ctx.enqueue_create_buffer[.float16](q_elems)
    ctx.enqueue_copy(q_d, q_h)
    ctx.synchronize()

    comptime kernel = q_bytecmp_kernel[D=D, QR=QR]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=1),
        compiled,
        q_d,
        oref_d,
        omaw_d,
    )
    ctx.synchronize()

    var oref_h = List(length=q_elems, fill=Float16(0))
    var omaw_h = List(length=q_elems, fill=Float16(0))
    ctx.enqueue_copy(oref_h, oref_d)
    ctx.enqueue_copy(omaw_h, omaw_d)
    ctx.synchronize()

    var mm = _first_real_mismatch[D](
        oref_h.unsafe_ptr(), omaw_h.unsafe_ptr(), QR
    )
    var dd = _first_dead_touched[D](omaw_h.unsafe_ptr(), QR)
    var passed = mm < 0 and dd < 0
    print(
        "   D=",
        D,
        " q_rows=",
        QR,
        " real_mismatch@",
        mm,
        " dead_touched@",
        dd,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # This list's last use is an async copy; keep it alive past the sync.
    _ = q_h^
    return passed


def _run_d[D: Int](ctx: DeviceContext) raises -> Bool:
    var ok = True
    ok = run_case[D=D, QR=1](ctx, UInt32(0x11 + D)) and ok
    ok = run_case[D=D, QR=2](ctx, UInt32(0x22 + D)) and ok
    ok = run_case[D=D, QR=5](ctx, UInt32(0x33 + D)) and ok
    ok = run_case[D=D, QR=8](ctx, UInt32(0x44 + D)) and ok
    ok = run_case[D=D, QR=31](ctx, UInt32(0x55 + D)) and ok
    ok = run_case[D=D, QR=32](ctx, UInt32(0x66 + D)) and ok
    return ok


def main() raises:
    print("== test_fa_q_croutonize_bytecmp: M-aware vs generic full-tile ==")
    with DeviceContext.qaic() as ctx:
        var ok96 = _run_d[D=96](ctx)
        var ok256 = _run_d[D=256](ctx)
        var ok512 = _run_d[D=512](ctx)
        var ok576 = _run_d[D=576](ctx)
        print("")
        print("==== summary ====")
        print("  D=96  : ", "PASS" if ok96 else "FAIL")
        print("  D=256 : ", "PASS" if ok256 else "FAIL")
        print("  D=512 : ", "PASS" if ok512 else "FAIL")
        print("  D=576 : ", "PASS" if ok576 else "FAIL")
        if not (ok96 and ok256 and ok512 and ok576):
            exit(1)
