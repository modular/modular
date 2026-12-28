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

# Byte-compare gate for our own fp16 -> HMX crouton builders.
#
# The split-barrier prefill `_convert` can build the fp16 K (`cm`) and V (`rm`)
# croutons with `_cm_f16_to_crouton` / `_rm_f16_to_crouton` instead of calling
# the generic `hmx_*_to_crouton_16b` converters. A crouton pack is a pure
# permutation of its input, so the two must agree BIT for BIT -- the builders
# change only how the store addresses are computed (comptime here, computed at
# run time in the generic converters), never the value that lands in any lane.
#
# This builds the crouton BOTH ways from the SAME fp16 K/V tile and compares
# the full BN*D fp16 elements for K and V as raw 16-bit patterns, so a NaN
# payload difference counts too.
#
# Coverage: D in {96, 256, 512, 576} (576 = the MLA absorbed-decode latent row,
# 512 + 64 rope, the first non-power-of-two width), kv_rows in {64, 37, 32, 1}
# (full, ragged %32,
# exact-32-block, extreme) to exercise the partial-tile n/k pad on both
# builders, which is where a transposing pack is most likely to disagree.

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import (
    HMX_ALIGNMENT,
    QAicHMXDims,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)
from qaic_max.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_udma_wait,
)
from qaic_max.target import (
    hmx_thread_id,
    npu_thread_idx,
    num_hvx_threads,
)
from max.gpu.host import DeviceContext
from std.sys import exit, size_of

from qaic_max.dma import DMAOps
from qaic_max.sync import sync_threads
from builtin_kernels.qaic.attention._mha_per_tile_split_barrier import (
    BN,
    FA_NUM_CROUTON_HVX,
    _cm_f16_to_crouton,
    _rm_f16_to_crouton,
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


def bytecmp_kernel[
    D: Int,
    KVR: Int,
](
    k_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    v_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    out_k_ref: Pointer[Float16, MutUnsafeAnyOrigin],
    out_k_own: Pointer[Float16, MutUnsafeAnyOrigin],
    out_v_ref: Pointer[Float16, MutUnsafeAnyOrigin],
    out_v_own: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Builds K/V croutons two ways (generic converters vs our own builders)
    from the same fp16 tile and DMAs both out for a host byte-compare."""
    comptime RM_BYTES = BN * D * size_of[Float16]()
    comptime CR_BYTES = BN * D * size_of[Float16]()

    var thread_id = UInt32(npu_thread_idx())
    var is_dma = thread_id == UInt32(hmx_thread_id())
    var is_hvx = thread_id < UInt32(num_hvx_threads())

    var vtcm = qshim_get_base_vtcm_addr()
    var used = 0
    var Krm = _vbump(vtcm, used, RM_BYTES, HMX_ALIGNMENT)
    var Vrm = _vbump(vtcm, used, RM_BYTES, HMX_ALIGNMENT)
    var Kcr_ref = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)
    var Vcr_ref = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)
    var Kcr_own = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)
    var Vcr_own = _vbump(vtcm, used, CR_BYTES, HMX_ALIGNMENT)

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

    # DMA the fp16 K/V tile into the VTCM rm rings (T4/DMA thread).
    if is_dma:
        var hk = DMAOps.submit_2d_unsafe(
            thread_id,
            k_ddr.unsafe_bitcast[UInt8](),
            Krm,
            UInt32(BN),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(hk)
        var hv = DMAOps.submit_2d_unsafe(
            thread_id,
            v_ddr.unsafe_bitcast[UInt8](),
            Vrm,
            UInt32(BN),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(hv)
    sync_threads(thread_id)

    # Zero-pad partial-tile rows (this thread's share), exactly as `_convert`
    # does before the converter call. Our builders force padding tokens to 0.0
    # themselves, so both paths must see the same padded input to be
    # comparable.
    if is_hvx:
        comptime if KVR < BN:
            comptime rows_per_hvx = BN // num_hvx_threads()
            var r0 = Int(thread_id) * rows_per_hvx
            var zv = SIMD[.float16, 32](0)
            var k_rm_p = Krm.unsafe_bitcast[Float16]()
            var v_rm_p = Vrm.unsafe_bitcast[Float16]()
            for r in range(r0, r0 + rows_per_hvx):
                if r >= KVR:
                    comptime for cv in range(D // 32):
                        k_rm_p.unsafe_store[width=32](r * D + cv * 32, zv)
                        v_rm_p.unsafe_store[width=32](r * D + cv * 32, zv)
    sync_threads(thread_id)

    # ---- Path A: the generic converters (the reference).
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
    sync_threads(thread_id)

    # ---- Path B: our own comptime-address builders (the code under test).
    if is_hvx:
        _cm_f16_to_crouton[D=D](Kcr_own, Krm, KVR, thread_id)
        _rm_f16_to_crouton[D=D](Vcr_own, Vrm, KVR, thread_id)
    sync_threads(thread_id)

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
            Kcr_own,
            out_k_own.unsafe_bitcast[UInt8](),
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
            Vcr_own,
            out_v_own.unsafe_bitcast[UInt8](),
            UInt32(BN),
            UInt32(D * 2),
            UInt32(D * 2),
            UInt32(D * 2),
            True,
            0,
        )
        _ = qshim_udma_wait(e)
    sync_threads(thread_id)


def _first_mismatch(
    refp: Pointer[Float16, MutUnsafeAnyOrigin],
    own: Pointer[Float16, MutUnsafeAnyOrigin],
    n_elems: Int,
) -> Int:
    """Returns the first fp16-element index where the two crouton tiles differ
    bit-for-bit, or -1 if identical. Compares the raw 16-bit patterns so a NaN
    payload difference also counts as a mismatch."""
    var rp = refp.unsafe_bitcast[UInt16]()
    var op = own.unsafe_bitcast[UInt16]()
    for i in range(n_elems):
        if rp.unsafe_offset(i)[] != op.unsafe_offset(i)[]:
            return i
    return -1


def run_case[
    D: Int,
    KVR: Int,
](ctx: DeviceContext, seed: UInt32, label: String) raises -> Bool:
    var kv_elems = BN * D
    var cr_elems = BN * D

    var k_h = List(length=kv_elems, fill=Float16(0))
    var v_h = List(length=kv_elems, fill=Float16(0))
    var rng = Rng(s=seed)
    # Values spread over a wide exponent range, including negatives, so a
    # dropped or misplaced lane cannot coincide with its neighbour.
    for i in range(kv_elems):
        var u = Int(rng.next_u32() % 4096)
        k_h[i] = Float16((Float32(u) - 2048.0) / 64.0)
        var w = Int(rng.next_u32() % 4096)
        v_h[i] = Float16((Float32(w) - 2048.0) / 64.0)

    var k_d = ctx.enqueue_create_buffer[.float16](kv_elems)
    var v_d = ctx.enqueue_create_buffer[.float16](kv_elems)
    var okr_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    var oko_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    var ovr_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    var ovo_d = ctx.enqueue_create_buffer[.float16](cr_elems)
    ctx.enqueue_copy(k_d, k_h)
    ctx.enqueue_copy(v_d, v_h)
    ctx.synchronize()

    comptime kernel = bytecmp_kernel[D=D, KVR=KVR]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=1),
        compiled,
        k_d,
        v_d,
        okr_d,
        oko_d,
        ovr_d,
        ovo_d,
    )
    ctx.synchronize()

    var okr_h = List(length=cr_elems, fill=Float16(0))
    var oko_h = List(length=cr_elems, fill=Float16(0))
    var ovr_h = List(length=cr_elems, fill=Float16(0))
    var ovo_h = List(length=cr_elems, fill=Float16(0))
    ctx.enqueue_copy(okr_h, okr_d)
    ctx.enqueue_copy(oko_h, oko_d)
    ctx.enqueue_copy(ovr_h, ovr_d)
    ctx.enqueue_copy(ovo_h, ovo_d)
    ctx.synchronize()

    var km = _first_mismatch(okr_h.unsafe_ptr(), oko_h.unsafe_ptr(), cr_elems)
    var vm = _first_mismatch(ovr_h.unsafe_ptr(), ovo_h.unsafe_ptr(), cr_elems)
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
    _ = k_h^
    _ = v_h^
    return passed


def _run_d[D: Int](ctx: DeviceContext) raises -> Bool:
    var ok = True
    ok = (
        run_case[D=D, KVR=64](ctx, UInt32(0x1000 + D), String("full   ")) and ok
    )
    ok = (
        run_case[D=D, KVR=37](ctx, UInt32(0x2000 + D), String("ragged ")) and ok
    )
    ok = (
        run_case[D=D, KVR=32](ctx, UInt32(0x3000 + D), String("exact32")) and ok
    )
    ok = run_case[D=D, KVR=1](ctx, UInt32(0x4000 + D), String("one    ")) and ok
    return ok


def main() raises:
    print(
        "== test_fa_f16_crouton_bytecmp: own fp16 builders vs generic pack =="
    )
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
