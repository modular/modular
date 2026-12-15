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

# Smoke test for the bulk K_cr + matmul pattern.
#
# Two K tiles are converted into a single contiguous bulk K_cr array.
# Two ordering modes are exercised:
#   - bulk_first=False (interleaved): convert K[0], matmul Q.K[0], convert K[1], matmul Q.K[1]
#   - bulk_first=True  (bulk-first):  convert K[0], convert K[1], matmul Q.K[0], matmul Q.K[1]
#
# If both modes produce identical S[0] and S[1] matching a CPU fp32 reference,
# the HMX matmul correctly reads K_cr from a bulk offset independent of when
# the matching convert ran. That's the foundation the bulk-K residency path
# relies on.

from qaic_max import NPUExecutionConfiguration

from qaic_std.hmx import (
    HMX_ALIGNMENT,
    HMXMatmulDims,
    hmx_crouton_dims_from_flat,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
    hmx_crouton_matmul_16b,
    hmx_sync_hvx_and_dma_threads,
    hmx_sync_hvx_and_hmx_threads,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_rm_matmul_lhs_to_crouton_16b,
)
from qaic_std.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_udma_wait,
)
from qaic_std.target import (
    hmx_thread_id,
    npu_thread_idx,
)
from max.gpu.host import DeviceContext
from std.math import isnan
from std.memory import AddressSpace
from std.sys import exit, size_of

from qaic_std.dma import DMAOps


comptime BM: Int = 32
comptime BN: Int = 64


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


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


# Same offset math as online_softmax._crouton_pair_offset, inlined for the
# host decode below. Returns the fp16 element index inside a BM x BN_local
# channel-crouton block.
def crouton_elem_offset(r: Int, c: Int, BN_local: Int) -> Int:
    var s_cr, r_in_cr = divmod(r, 32)
    var c_cr, c_in_cr = divmod(c, 32)
    var cr_index = s_cr * (BN_local // 32) + c_cr
    var in_cr = (r_in_cr // 2) * 64 + c_in_cr * 2 + (r_in_cr % 2)
    return cr_index * 1024 + in_cr


def smoke_kernel[
    head_dim: Int,
    bulk_first: Bool,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    s_out: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Q is BM x D; K is (2*BN) x D (two BN-tiles concatenated);
    s_out is 2 * (BM x BN) where each BM x BN block is in channel-crouton."""
    comptime D = head_dim
    comptime DT_BYTES = size_of[Float16]()
    comptime Q_BYTES = BM * D * DT_BYTES
    comptime K_TILE_BYTES = BN * D * DT_BYTES
    comptime S_BYTES = BM * BN * DT_BYTES

    var thread_id = UInt32(npu_thread_idx())
    var hmx_tid = UInt32(hmx_thread_id())
    var is_hmx = thread_id == hmx_tid
    var is_dma = is_hmx
    var is_hvx = not is_hmx

    var vtcm = qshim_get_base_vtcm_addr()
    var used = 0
    var Q_rm = _vbump(vtcm, used, Q_BYTES, HMX_ALIGNMENT)
    var Q_cr = _vbump(vtcm, used, Q_BYTES, HMX_ALIGNMENT)
    var K_rm0 = _vbump(vtcm, used, K_TILE_BYTES, HMX_ALIGNMENT)
    var K_rm1 = _vbump(vtcm, used, K_TILE_BYTES, HMX_ALIGNMENT)
    var K_cr_bulk = _vbump(vtcm, used, 2 * K_TILE_BYTES, HMX_ALIGNMENT)
    var S_cr0 = _vbump(vtcm, used, S_BYTES, HMX_ALIGNMENT)
    var S_cr1 = _vbump(vtcm, used, S_BYTES, HMX_ALIGNMENT)

    if is_hmx:
        _ = hmx_matmul_bias_init_16b()
    hmx_sync_hvx_and_hmx_threads(thread_id)

    var q_flat = hmx_flat_dims_yd(BM, D)
    var dims = HMXMatmulDims(BM, BN, D)

    if is_dma:
        var hq = DMAOps.submit_2d_unsafe(
            thread_id,
            q.unsafe_bitcast[UInt8](),
            Q_rm,
            UInt32(BM),
            UInt32(D * DT_BYTES),
            UInt32(D * DT_BYTES),
            UInt32(D * DT_BYTES),
            True,
            0,
        )
        _ = qshim_udma_wait(hq)
        var hk0 = DMAOps.submit_2d_unsafe(
            thread_id,
            k.unsafe_bitcast[UInt8](),
            K_rm0,
            UInt32(BN),
            UInt32(D * DT_BYTES),
            UInt32(D * DT_BYTES),
            UInt32(D * DT_BYTES),
            True,
            0,
        )
        _ = qshim_udma_wait(hk0)
        var k1_src = k.unsafe_offset(BN * D).unsafe_bitcast[UInt8]()
        var hk1 = DMAOps.submit_2d_unsafe(
            thread_id,
            k1_src,
            K_rm1,
            UInt32(BN),
            UInt32(D * DT_BYTES),
            UInt32(D * DT_BYTES),
            UInt32(D * DT_BYTES),
            True,
            0,
        )
        _ = qshim_udma_wait(hk1)
    hmx_sync_hvx_and_dma_threads(thread_id)

    if is_hvx:
        _ = hmx_rm_matmul_lhs_to_crouton_16b(
            Q_cr,
            Q_rm,
            Pointer(to=dims.lhs_crouton).unsafe_bitcast[UInt8](),
            Pointer(to=q_flat).unsafe_bitcast[UInt8](),
            Int32(thread_id),
        )
    hmx_sync_hvx_and_hmx_threads(thread_id)

    var K_cr0 = K_cr_bulk
    var K_cr1 = K_cr_bulk.unsafe_offset(K_TILE_BYTES)

    comptime if bulk_first:
        # All converts first, then both matmuls.
        if is_hvx:
            _ = hmx_cm_matmul_rhs_to_crouton_16b(
                K_cr0,
                K_rm0,
                Pointer(to=dims.weight).unsafe_bitcast[UInt8](),
                Int32(thread_id),
            )
            _ = hmx_cm_matmul_rhs_to_crouton_16b(
                K_cr1,
                K_rm1,
                Pointer(to=dims.weight).unsafe_bitcast[UInt8](),
                Int32(thread_id),
            )
        hmx_sync_hvx_and_hmx_threads(thread_id)

        if is_hmx:
            _ = hmx_crouton_matmul_16b(
                S_cr0,
                Q_cr.as_imm(),
                K_cr0,
                Pointer(to=dims),
                clear_acc=True,
                write_dst=True,
            )
        hmx_sync_hvx_and_hmx_threads(thread_id)

        if is_hmx:
            _ = hmx_crouton_matmul_16b(
                S_cr1,
                Q_cr.as_imm(),
                K_cr1,
                Pointer(to=dims),
                clear_acc=True,
                write_dst=True,
            )
        hmx_sync_hvx_and_hmx_threads(thread_id)
    else:
        # Interleaved: convert tile 0, matmul tile 0, convert tile 1, matmul tile 1.
        if is_hvx:
            _ = hmx_cm_matmul_rhs_to_crouton_16b(
                K_cr0,
                K_rm0,
                Pointer(to=dims.weight).unsafe_bitcast[UInt8](),
                Int32(thread_id),
            )
        hmx_sync_hvx_and_hmx_threads(thread_id)

        if is_hmx:
            _ = hmx_crouton_matmul_16b(
                S_cr0,
                Q_cr.as_imm(),
                K_cr0,
                Pointer(to=dims),
                clear_acc=True,
                write_dst=True,
            )
        hmx_sync_hvx_and_hmx_threads(thread_id)

        if is_hvx:
            _ = hmx_cm_matmul_rhs_to_crouton_16b(
                K_cr1,
                K_rm1,
                Pointer(to=dims.weight).unsafe_bitcast[UInt8](),
                Int32(thread_id),
            )
        hmx_sync_hvx_and_hmx_threads(thread_id)

        if is_hmx:
            _ = hmx_crouton_matmul_16b(
                S_cr1,
                Q_cr.as_imm(),
                K_cr1,
                Pointer(to=dims),
                clear_acc=True,
                write_dst=True,
            )
        hmx_sync_hvx_and_hmx_threads(thread_id)

    if is_dma:
        var hs0 = DMAOps.submit_2d_unsafe(
            thread_id,
            S_cr0,
            s_out.unsafe_bitcast[UInt8](),
            UInt32(1),
            UInt32(S_BYTES),
            UInt32(S_BYTES),
            UInt32(S_BYTES),
            True,
            0,
        )
        _ = qshim_udma_wait(hs0)
        var s1_dst = s_out.unsafe_offset(BM * BN).unsafe_bitcast[UInt8]()
        var hs1 = DMAOps.submit_2d_unsafe(
            thread_id,
            S_cr1,
            s1_dst,
            UInt32(1),
            UInt32(S_BYTES),
            UInt32(S_BYTES),
            UInt32(S_BYTES),
            True,
            0,
        )
        _ = qshim_udma_wait(hs1)
    hmx_sync_hvx_and_dma_threads(thread_id)


# fp32 reference: S[r, c] = sum_d Q[r, d] * K_tile[c, d]  (one BM x BN block).
def matmul_ref_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k_tile: Pointer[Float16, MutUnsafeAnyOrigin],
    s_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    head_dim: Int,
):
    for r in range(BM):
        for c in range(BN):
            var acc = Float32(0.0)
            for d in range(head_dim):
                var qv = q.unsafe_offset(r * head_dim + d)[].cast[.float32]()
                var kv = k_tile.unsafe_offset(c * head_dim + d)[].cast[
                    .float32
                ]()
                acc += qv * kv
            s_ref.unsafe_offset(r * BN + c)[] = acc


# Decode a BM x BN channel-crouton block from raw fp16 bytes, returning the
# logical (r, c) element. The block lives at `s_cr` and the offset math
# matches online_softmax._crouton_pair_offset.
def crouton_load(
    s_cr: Pointer[Float16, MutUnsafeAnyOrigin],
    r: Int,
    c: Int,
) -> Float32:
    var off = crouton_elem_offset(r, c, BN)
    return s_cr.unsafe_offset(off)[].cast[.float32]()


def max_abs_err_crouton(
    s_cr: Pointer[Float16, MutUnsafeAnyOrigin],
    s_ref: Pointer[Float32, MutUnsafeAnyOrigin],
) -> Float32:
    var err = Float32(0.0)
    for r in range(BM):
        for c in range(BN):
            var got = crouton_load(s_cr, r, c)
            var want = s_ref.unsafe_offset(r * BN + c)[]
            var e = abs(got - want)
            if e > err or isnan(e):
                err = e
    return err


def run_mode[
    head_dim: Int,
    bulk_first: Bool,
](ctx: DeviceContext, seed: UInt32, label: String,) raises -> Bool:
    comptime D = head_dim
    var q_elems = BM * D
    var k_elems = 2 * BN * D
    var s_elems = 2 * BM * BN

    var q_host = List(length=q_elems, fill=Float16(0))
    var k_host = List(length=k_elems, fill=Float16(0))
    var s_host = List(length=s_elems, fill=Float16(0.0))
    var s_ref0 = List(length=BM * BN, fill=Float32(0))
    var s_ref1 = List(length=BM * BN, fill=Float32(0))

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5) * 1.0)
    for i in range(k_elems):
        k_host[i] = Float16((rng.next_unit() - 0.5) * 1.0)

    matmul_ref_fp32(
        q_host.unsafe_ptr(),
        k_host.unsafe_ptr(),
        s_ref0.unsafe_ptr(),
        D,
    )
    var k_tile1 = k_host.unsafe_ptr().unsafe_offset(BN * D)
    matmul_ref_fp32(
        q_host.unsafe_ptr(),
        k_tile1,
        s_ref1.unsafe_ptr(),
        D,
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var k_dev = ctx.enqueue_create_buffer[.float16](k_elems)
    var s_dev = ctx.enqueue_create_buffer[.float16](s_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(s_dev, s_host)
    ctx.synchronize()

    comptime kernel = smoke_kernel[head_dim=D, bulk_first=bulk_first]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=1),
        compiled,
        q_dev,
        k_dev,
        s_dev,
    )
    ctx.synchronize()
    ctx.enqueue_copy(s_host, s_dev)
    ctx.synchronize()

    var s_cr0 = s_host.unsafe_ptr()
    var s_cr1 = s_host.unsafe_ptr().unsafe_offset(BM * BN)
    var err0 = max_abs_err_crouton(s_cr0, s_ref0.unsafe_ptr())
    var err1 = max_abs_err_crouton(s_cr1, s_ref1.unsafe_ptr())

    var tol = Float32(2.0e-3)
    var passed = err0 <= tol and err1 <= tol
    print(
        "  ",
        label,
        " D=",
        D,
        " err0=",
        err0,
        " err1=",
        err1,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = k_host^
    return passed


def main() raises:
    print("== test_fa_smoke_bulk_crouton: bulk K_cr + matmul HW pattern ==")
    with DeviceContext.qaic() as ctx:
        var t_interleaved_64 = run_mode[head_dim=64, bulk_first=False](
            ctx, UInt32(0xB04C0064), String("interleaved D=64 ")
        )
        var t_bulk_first_64 = run_mode[head_dim=64, bulk_first=True](
            ctx, UInt32(0xB04C0064), String("bulk-first  D=64 ")
        )
        var t_interleaved_256 = run_mode[head_dim=256, bulk_first=False](
            ctx, UInt32(0xB04C0256), String("interleaved D=256")
        )
        var t_bulk_first_256 = run_mode[head_dim=256, bulk_first=True](
            ctx, UInt32(0xB04C0256), String("bulk-first  D=256")
        )

        var all_ok = (
            t_interleaved_64
            and t_bulk_first_64
            and t_interleaved_256
            and t_bulk_first_256
        )
        print("")
        print("==== summary ====")
        print("  interleaved D=64  : ", "PASS" if t_interleaved_64 else "FAIL")
        print("  bulk-first  D=64  : ", "PASS" if t_bulk_first_64 else "FAIL")
        print("  interleaved D=256 : ", "PASS" if t_interleaved_256 else "FAIL")
        print("  bulk-first  D=256 : ", "PASS" if t_bulk_first_256 else "FAIL")
        if not all_ok:
            exit(1)
