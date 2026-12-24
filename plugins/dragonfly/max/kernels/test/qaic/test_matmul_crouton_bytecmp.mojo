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
"""Byte-compare of the HMX matmul's own fp16 crouton packers with the generic
converters they replace.

`_croutonize_a_tile_generic` packs the A tile with `_rm_lhs_f16_to_crouton`
and `_croutonize_b_tile_generic[b_transposed=True]` packs the B tile with
`_cm_rhs_f16_to_crouton` instead of `hmx_rm_matmul_lhs_to_crouton_16b` and
`hmx_cm_matmul_rhs_to_crouton_16b`. A pack is a permutation, so both must
write the same 16-bit patterns: this builds each crouton both ways from the
same random bits (NaN payloads included) and counts differing elements.
Shapes cover the narrowest packed width, the GLM-5.3-Flash prefill tile
widths, one and several 32-row A chunks and B tiles of one to eight 32-row
groups.

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_matmul_crouton_bytecmp.mojo.test
"""

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.hmx import (
    HMX_ALIGNMENT,
    QAicHMXDims,
    hmx_crouton_dims_from_flat,
    hmx_flat_dims_yd,
)
from builtin_kernels.qaic.tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_rm_matmul_lhs_to_crouton_16b,
)
from qaic_max.sync import sync_threads
from qaic_max.target import (
    npu_thread_idx,
    NPU_ALL_THREADS,
)
from qaic_max.vtcm import VTCMAllocator

from builtin_kernels.qaic.matmul.matmul_universal_impl import (
    NUM_HVX,
    NUM_CROUTON_HVX,
    CONVERT_REPLICATION,
    _cm_rhs_f16_to_crouton,
    _rm_lhs_f16_to_crouton,
)

comptime U8P = Pointer[UInt8, MutUnsafeAnyOrigin]


def _fill(dst: U8P, count: Int, seed: Int, tid: Int):
    var p = dst.unsafe_bitcast[UInt16]()
    for i in range(tid, count, NUM_HVX):
        var x = UInt32(i * 2654435761 + seed * 97 + 12345)
        x ^= x >> 15
        x *= 2246822519
        x ^= x >> 13
        p.unsafe_offset(i)[] = UInt16(x & 0xFFFF)


def _diff(a: U8P, b: U8P, count: Int) -> Int:
    var pa = a.unsafe_bitcast[UInt16]()
    var pb = b.unsafe_bitcast[UInt16]()
    var bad = 0
    for i in range(count):
        if pa.unsafe_offset(i)[] != pb.unsafe_offset(i)[]:
            bad += 1
    return bad


@inline(.never)
def _body(
    res: Pointer[Int64, MutUnsafeAnyOrigin], kc: Int, nc: Int, chunks: Int
):
    var tid = UInt32(npu_thread_idx())
    var is_hvx = tid < UInt32(NUM_HVX)
    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    var a_elems = chunks * 32 * kc
    var b_elems = nc * kc
    var a_raw = vtcm.alloc(a_elems * 2)
    var a_ref = vtcm.alloc(a_elems * 2)
    var a_own = vtcm.alloc(a_elems * 2)
    var b_raw = vtcm.alloc(b_elems * 2)
    var b_ref = vtcm.alloc(b_elems * 2)
    var b_own = vtcm.alloc(b_elems * 2)
    if is_hvx:
        _fill(a_raw, a_elems, kc + chunks, Int(tid))
        _fill(b_raw, b_elems, kc + 7 * nc, Int(tid))
    sync_threads(tid)

    var flat = hmx_flat_dims_yd(32, kc)
    var cr = hmx_crouton_dims_from_flat(flat)
    var wt = QAicHMXDims(
        n_dim=Int32(1),
        x_dim=Int32(kc),
        y_dim=Int32(nc),
        d_dim=Int32(0),
        elem_size=Int32(0),
    )
    if tid < UInt32(NUM_CROUTON_HVX):
        for ch in range(chunks):
            var off = ch * 32 * kc * 2
            comptime for rep in range(CONVERT_REPLICATION):
                _ = hmx_rm_matmul_lhs_to_crouton_16b(
                    a_ref.unsafe_offset(off),
                    a_raw.unsafe_offset(off),
                    Pointer(to=cr).unsafe_bitcast[UInt8](),
                    Pointer(to=flat).unsafe_bitcast[UInt8](),
                    Int32(Int(tid) + rep * NUM_CROUTON_HVX),
                )
        comptime for rep in range(CONVERT_REPLICATION):
            _ = hmx_cm_matmul_rhs_to_crouton_16b(
                b_ref,
                b_raw,
                Pointer(to=wt).unsafe_bitcast[UInt8](),
                Int32(Int(tid) + rep * NUM_CROUTON_HVX),
            )
    sync_threads(tid)
    if tid < UInt32(NUM_CROUTON_HVX):
        _rm_lhs_f16_to_crouton(a_own, a_raw, kc, chunks, Int(tid))
        _cm_rhs_f16_to_crouton(b_own, b_raw, kc, nc, Int(tid))
    sync_threads(tid)
    if tid == UInt32(0):
        res[] = Int64(_diff(a_ref, a_own, a_elems))
        res.unsafe_offset(1)[] = Int64(_diff(b_ref, b_own, b_elems))
    sync_threads(tid)


def _case(ctx: DeviceContext, kc: Int, nc: Int, chunks: Int) raises -> Bool:
    var dev = ctx.enqueue_create_buffer[.int64](2)
    var host = ctx.enqueue_create_host_buffer[.int64](2)
    host[0] = -1
    host[1] = -1
    ctx.enqueue_copy(dev, host)
    var r = dev.unsafe_ptr().as_unsafe_any_origin()

    @__allow_legacy_any_origin_fields
    def kern() {var r, var kc, var nc, var chunks}:
        _body(r, kc, nc, chunks)

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kern)](),
        kern,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_copy(host, dev)
    ctx.synchronize()
    var ok = host[0] == 0 and host[1] == 0
    print(
        "PASS" if ok else "FAIL",
        "kc",
        kc,
        "nc",
        nc,
        "A chunks",
        chunks,
        "A differing",
        host[0],
        "B differing",
        host[1],
    )
    return ok


def main() raises:
    with DeviceContext.qaic() as ctx:
        var ok = True
        ok = _case(ctx, 64, 32, 1) and ok
        ok = _case(ctx, 128, 128, 4) and ok
        ok = _case(ctx, 128, 256, 16) and ok
        ok = _case(ctx, 1024, 256, 4) and ok
        ok = _case(ctx, 1536, 256, 2) and ok
        ok = _case(ctx, 2048, 96, 1) and ok
        ok = _case(ctx, 2048, 256, 8) and ok
        if not ok:
            raise Error("own crouton packers differ from the generic pack")
        print("All crouton byte-compare cases passed.")
