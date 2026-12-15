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
"""In-house fp16 K/V/Q crouton builders for dense FlashAttention.

D%32 tails use masked 32-wide stores; D96 does not pad to 128.
"""
from qaic_std.target import HVX_VECTOR_SIZE
from std.math import iota
from std.memory import bitcast
from std.sys import masked_load, masked_store, size_of
from std.sys.intrinsics import llvm_intrinsic


@inline(.always)
def _vshuffvdd(
    vu: SIMD[.int32, 32], vv: SIMD[.int32, 32], rt: Int32
) -> SIMD[.int32, 64]:
    """`vshuff(Vu,Vv,Rt)`: element-interleave two vectors into a pair (lo =
    `slice[32, 0]`, hi = `slice[32, 32]`)."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](vu, vv, rt)


@inline(.always)
def _vror(vu: SIMD[.int32, 32], rt: Int32) -> SIMD[.int32, 32]:
    """`vror(Vu, Rt)`: rotate the 128-byte vector so byte `Rt` lands in lane
    0."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vror.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](vu, rt)


@__llvm_metadata(`llvm.hexagon_hvx`)
@inline(.never)
def _cm_f16_to_crouton[
    D: Int,
    _BN: Int,
    NUM_HVX: Int,
](
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Packs a row-major K tile to `cm`; D%32 tails use a masked store."""
    comptime assert D % 32 == 0, "head_dim must be a multiple of 32"
    comptime assert NUM_HVX == 4 or NUM_HVX == 8
    comptime rows = 32 // NUM_HVX
    comptime K_STRIDE = ((D + 3) & ~3) * 32  # align(D,4)*32 crouton k-stride
    comptime LOAD_ALIGN = HVX_VECTOR_SIZE if D % 64 == 0 else 64
    comptime LANE64i = iota[.int32, 64]()
    var k_cr = K_cr.unsafe_bitcast[Float16]()
    var k_rm = K_rm.unsafe_bitcast[Float16]()
    var tid = Int(thread_id)
    var n = tid * rows  # this thread's token-row base within the 32-group

    # Runtime per-thread lane window; bit-precise -> no read-modify-write and
    # disjoint across the HVX threads.
    comptime window_width = rows * 2
    var window = LANE64i.ge(SIMD[.int32, 64](window_width * tid)) & LANE64i.lt(
        SIMD[.int32, 64](window_width * (tid + 1))
    )

    comptime for n32 in range(0, _BN, 32):  # token group
        comptime out_n = (n32 // 32) * K_STRIDE
        comptime for k32 in range(0, D, 64):  # head_dim slab
            comptime valid_cols = min(64, D - k32)
            var n_vals = Array[SIMD[.int32, 32], rows](uninitialized=True)
            comptime for ni in range(rows):
                var token = n32 + n + ni
                var v = SIMD[.int32, 32](0)
                if token < kv_rows:
                    if valid_cols == 64:
                        v = bitcast[.int32, 32](
                            k_rm.unsafe_load[width=64, alignment=LOAD_ALIGN](
                                token * D + k32
                            )
                        )
                    else:
                        v = bitcast[.int32, 32](
                            masked_load[
                                dtype=.float16, size=64, alignment=LOAD_ALIGN
                            ](
                                addr=k_rm.unsafe_offset(token * D + k32),
                                mask=LANE64i.lt(SIMD[.int32, 64](valid_cols)),
                                passthrough=SIMD[.float16, 64](0),
                            )
                        )
                n_vals[ni] = v

            # transposeHMX butterfly, doubling the row group each pass.
            comptime num_transpose_passes = 3 if rows == 8 else 2
            comptime for pshift in range(1, num_transpose_passes + 1):
                comptime p = 1 << pshift
                comptime for bi in range(0, rows, p):
                    comptime for bj in range(p // 2):
                        var res = _vshuffvdd(
                            n_vals[bi + bj + p // 2],
                            n_vals[bi + bj],
                            Int32(p * 2),
                        )
                        n_vals[bi + bj] = res.slice[32, offset=0]()
                        n_vals[bi + bj + p // 2] = res.slice[32, offset=32]()

            comptime for k in range(0, valid_cols, rows * 2):
                comptime store_idx = out_n + (k32 * 32 + k * 32)
                comptime for ki in range(rows):
                    var rotated = _vror(n_vals[ki], Int32((k - n * 2) * 2))
                    masked_store[size=64, alignment=128](
                        value=bitcast[.float16, 64](rotated),
                        addr=k_cr.unsafe_offset(store_idx).unsafe_offset(
                            ki * 64
                        ),
                        mask=window,
                    )


@__llvm_metadata(`llvm.hexagon_hvx`)
@inline(.never)
def _rm_f16_to_crouton[
    D: Int,
    _BN: Int,
    NUM_HVX: Int,
](
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Packs a row-major V tile to `rm`; D%32 tails store only the low group."""
    comptime assert D % 32 == 0, "head_dim must be a multiple of 32"
    comptime assert NUM_HVX == 4 or NUM_HVX == 8
    comptime N_STRIDE = ((_BN + 3) & ~3) * 32  # align(BN,4)*32 n-stride
    comptime LOAD_ALIGN = HVX_VECTOR_SIZE if D % 64 == 0 else 64
    comptime LANE64i = iota[.int32, 64]()
    var v_cr = V_cr.unsafe_bitcast[Float16]()
    var v_rm = V_rm.unsafe_bitcast[Float16]()
    var tid = Int(thread_id)

    comptime for i in range(0, _BN, 32):
        comptime k32 = i  # token-block base
        comptime out_idx = 1024 * (i // 32)
        comptime for n32 in range(0, D, 64):  # head_dim slab
            comptime has_hi = n32 + 64 <= D
            comptime ng_lo = (n32 // 32) * N_STRIDE
            comptime ng_hi = (n32 // 32 + 1) * N_STRIDE
            comptime for m in range(32 // (4 * NUM_HVX)):
                comptime for k2 in range(2):
                    var k_id0 = k32 + 4 * tid + 4 * NUM_HVX * m + 2 * k2
                    var k_id1 = k_id0 + 1
                    var in0 = SIMD[.int32, 32](0)
                    var in1 = SIMD[.int32, 32](0)
                    if has_hi:
                        in0 = bitcast[.int32, 32](
                            v_rm.unsafe_load[width=64, alignment=LOAD_ALIGN](
                                k_id0 * D + n32
                            )
                        )
                        in1 = bitcast[.int32, 32](
                            v_rm.unsafe_load[width=64, alignment=LOAD_ALIGN](
                                k_id1 * D + n32
                            )
                        )
                    else:
                        var tail_mask = LANE64i.lt(SIMD[.int32, 64](32))
                        in0 = bitcast[.int32, 32](
                            masked_load[
                                dtype=.float16, size=64, alignment=LOAD_ALIGN
                            ](
                                addr=v_rm.unsafe_offset(k_id0 * D + n32),
                                mask=tail_mask,
                                passthrough=SIMD[.float16, 64](0),
                            )
                        )
                        in1 = bitcast[.int32, 32](
                            masked_load[
                                dtype=.float16, size=64, alignment=LOAD_ALIGN
                            ](
                                addr=v_rm.unsafe_offset(k_id1 * D + n32),
                                mask=tail_mask,
                                passthrough=SIMD[.float16, 64](0),
                            )
                        )
                    var pair = _vshuffvdd(in1, in0, Int32(-2))
                    var z = out_idx + ((tid + NUM_HVX * m) * 2 + k2) * 64
                    v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                        ng_lo + z,
                        bitcast[.float16, 64](pair.slice[32, offset=0]()),
                    )
                    if has_hi:
                        v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                            ng_hi + z,
                            bitcast[.float16, 64](pair.slice[32, offset=32]()),
                        )


@__llvm_metadata(`llvm.hexagon_hvx`)
@inline(.never)
def _q_rm_to_crouton[
    dtype: DType,
    D: Int,
    BM: Int,
    NUM_HVX: Int,
](
    Q_cr: MutPointer[UInt8, _],
    Q_rm: ImmPointer[UInt8, _],
    q_rows: Int,
    thread_id: UInt32,
):
    """Packs real Q row-pairs to an LHS crouton, matching the vendor pack."""
    comptime assert size_of[Scalar[dtype]]() == 2, "16-bit crouton pack only"
    comptime assert D % 32 == 0, "head_dim must be a multiple of 32"
    comptime n_dtiles = D // 32
    comptime dtile_elems = 32 * 32
    comptime Q_ALIGN = 64  # dtile column base is 64 B (32 fp16), not 128
    var q_rm = Q_rm.unsafe_bitcast[Scalar[dtype]]()
    var q_cr = Q_cr.unsafe_bitcast[Scalar[dtype]]()
    var qr = q_rows
    if qr < 0:
        qr = 0
    if qr > BM:
        qr = BM
    var n_real_pairs = (qr + 1) // 2
    for dt in range(Int(thread_id), n_dtiles, NUM_HVX):
        var elem_base = dt * dtile_elems
        var col_base = dt * 32
        for p in range(n_real_pairs):
            var r_odd = 2 * p + 1
            var ev = q_rm.unsafe_load[width=32, alignment=Q_ALIGN](
                2 * p * D + col_base
            )
            var od = SIMD[dtype, 32](0)
            if r_odd < qr:
                od = q_rm.unsafe_load[width=32, alignment=Q_ALIGN](
                    r_odd * D + col_base
                )
            q_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                elem_base + p * 64, ev.interleave(od)
            )
