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
"""The fused attention + allreduce launch, checked against the unfused chain.

`_attn_mxfp6_decode_fused` hand-builds the explicit-descriptor dispatch for
`fused_attn_mxfp6_decode_allreduce_kernel`: 15 tensor descriptors, 7 inline
scalars, and the three symmetric regions, in kernel-signature order. Nothing
ties that layout to the signature, so this test is the guard: it runs the
fused launch and the unfused chain plus the same 1-stage collective on
identical inputs across four ranks, and requires bit-identical results on
every surface the launch touches -- the reduced output, the qkv and roped-Q
intermediates, the attention heads, and the whole paged KV cache. A reordered
parameter, a changed dtype, or a miscounted argument feeds some descriptor
from the wrong buffer and fails the compare.

The one-row case is bit-exact. Batch cases exercise the HMX/Crouton path
against the staged matmul chain with a small numerical tolerance.

The single-rank cases run each device as its own TP=1 group: the fused
launches take their no-collective kernels and the unfused arm skips the
collective.
"""

from std.math import ceildiv
from std.sys.defines import get_defined_bool

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator


from max.gpu.host import DeviceBuffer, DeviceContextArray

from builtin_kernels.qaic.fused_attn_mxfp6 import (
    _attn_mxfp6_decode_unfused,
    attn_mxfp6_decode,
)
from builtin_kernels.qaic.fused_gemv_allreduce import _allreduce_1stage_rank
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

from qshmem_test_utils import qshmem_test_has_devices

comptime NUM_DEVICES: Int = 4
comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime TILE_ROWS: Int = 32
comptime BATCH2_ONLY = get_defined_bool["BATCH2_ONLY", False]()
# The composed fp16 projection can differ by 0.03 per rank on near-zero
# outputs; the four identical rank results are summed by all-reduce.
comptime ALLREDUCE_ABS_TOL: Float32 = 0.12
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125
comptime PAGE_SIZE: Int = 128
comptime EPS: Float32 = 1.0e-6


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _small_f16(mut rng: UInt32) -> Float16:
    return Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5)


def _fill_grid(
    grid: MutPointer[UInt8, _],
    K: Int,
    N: Int,
    mut rng: UInt32,
):
    """Fills one fixed MXFP6 grid with representative codes and scales."""
    var cpt = ceildiv(K, CHUNK_K)
    var tile_bytes = cpt * CHUNK_BYTES
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for t in range(ceildiv(N, TILE_ROWS)):
        for ci in range(cpt):
            var base = t * tile_bytes + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid.unsafe_offset(base + s)[] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = UInt8((_next_rand(rng) & 63) << 2)
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(), grid.unsafe_offset(base + CHUNK_SCALES)
            )


def _bitdiff(
    a: ImmPointer[Float16, _],
    b: ImmPointer[Float16, _],
    n: Int,
) -> Int:
    # Bit patterns, not fp16 values: `!=` is true for any pair of NaNs.
    var pa = a.unsafe_bitcast[UInt16]()
    var pb = b.unsafe_bitcast[UInt16]()
    var bad = 0
    for i in range(n):
        if pa.unsafe_offset(i)[] != pb.unsafe_offset(i)[]:
            bad += 1
    return bad


def _approx_diff(
    a: ImmPointer[Float16, _],
    b: ImmPointer[Float16, _],
    n: Int,
    absolute_tolerance: Float32 = 0.02,
) -> Int:
    var bad = 0
    for i in range(n):
        var actual = Float32(a.unsafe_offset(i)[])
        var expected = Float32(b.unsafe_offset(i)[])
        var delta = actual - expected
        var magnitude = expected
        if delta < 0:
            delta = -delta
        if magnitude < 0:
            magnitude = -magnitude
        if not (delta <= absolute_tolerance + Float32(0.02) * magnitude):
            bad += 1
    return bad


def _case_diff(
    a: ImmPointer[Float16, _],
    b: ImmPointer[Float16, _],
    n: Int,
    exact: Bool,
    absolute_tolerance: Float32 = 0.02,
) -> Int:
    if exact:
        return _bitdiff(a, b, n)
    return _approx_diff(a, b, n, absolute_tolerance)


comptime _F16Ptrs = Array[Pointer[Float16, MutUnsafeAnyOrigin], NUM_DEVICES]
comptime _U8Ptrs = Array[Pointer[UInt8, MutUnsafeAnyOrigin], NUM_DEVICES]
comptime _U32Ptrs = Array[Pointer[UInt32, MutUnsafeAnyOrigin], NUM_DEVICES]


def _f16_bufs(
    dev_ctxs: DeviceContextArray,
    elems: Int,
    host: ImmPointer[Float16, _],
) raises -> Array[DeviceBuffer[DType.float16], NUM_DEVICES]:
    """One device buffer per rank, each a copy of `host`."""

    def make_buf(i: Int) raises {imm} -> DeviceBuffer[DType.float16]:
        var b = dev_ctxs[i].enqueue_create_buffer[.float16](elems)
        dev_ctxs[i].enqueue_copy(b, host)
        return b^

    var bufs = Array[DeviceBuffer[DType.float16], NUM_DEVICES](
        fill_with=make_buf
    )
    return bufs^


def _f16_out_bufs(
    dev_ctxs: DeviceContextArray, elems: Int
) raises -> Array[DeviceBuffer[DType.float16], NUM_DEVICES]:
    """One device buffer per rank; the launches write every element."""

    def make_buf(i: Int) raises {imm} -> DeviceBuffer[DType.float16]:
        return dev_ctxs[i].enqueue_create_buffer[.float16](elems)

    var bufs = Array[DeviceBuffer[DType.float16], NUM_DEVICES](
        fill_with=make_buf
    )
    return bufs^


def _f16_ptrs(
    mut bufs: Array[DeviceBuffer[DType.float16], NUM_DEVICES]
) -> _F16Ptrs:
    var ptrs = _F16Ptrs(
        fill_with=lambda i {ref}: bufs[i].unsafe_ptr().as_unsafe_any_origin()
    )
    return ptrs^


def _check_case[
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
    ranks: Int = NUM_DEVICES,
](
    name: String,
    rows: Int,
    cache_len: Int,
    dev_ctxs: DeviceContextArray,
    num_layers: Int = 1,
    layer_idx: Int = 0,
    spare_pages: Int = 0,
) raises:
    # The reference arm's collective spans every device.
    comptime assert (
        ranks == 1 or ranks == NUM_DEVICES
    ), "ranks must be 1 or NUM_DEVICES"
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    comptime QKV_BYTES = ceildiv(combined, TILE_ROWS) * ceildiv(
        e, CHUNK_K
    ) * CHUNK_BYTES
    comptime O_BYTES = ceildiv(e, TILE_ROWS) * ceildiv(
        q_dim, CHUNK_K
    ) * CHUNK_BYTES

    var batch_size = rows
    var pos = cache_len  # each batch row contributes one query token
    var used_pages = ceildiv(pos + 1, PAGE_SIZE)
    # Spare table columns past the used pages, as a serving table has.
    var pages_per_seq = used_pages + spare_pages
    var num_blocks = pages_per_seq * batch_size
    var cache_elems = (
        num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * head_dim
    )
    comptime SB = head_dim // mxint8_block[head_dim]()
    var scale_elems = num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * SB
    var max_pos = pos + 1
    var scale = Float16(1.0)

    # Identical on every rank, so each rank's pre-collective values match and
    # both arms' collectives sum the same four contributions.
    var rng = UInt32(0x5EED1234)
    var normed_host = List(length=rows * e, fill=Float16(0))
    var qg_host = List(length=head_dim, fill=Float16(0))
    var kg_host = List(length=head_dim, fill=Float16(0))
    var freqs_host = List(length=max_pos * head_dim, fill=Float16(0))
    var cache_host = List(length=cache_elems, fill=Float16(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    for k in range(rows * e):
        normed_host[k] = _small_f16(rng)
    for k in range(head_dim):
        qg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        kg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    for k in range(max_pos * head_dim):
        freqs_host[k] = _small_f16(rng)
    for k in range(cache_elems):
        cache_host[k] = _small_f16(rng)
    _fill_grid(qkv_grid.unsafe_ptr(), e, combined, rng)
    _fill_grid(o_grid.unsafe_ptr(), q_dim, e, rng)

    var roff_host = List(length=batch_size + 1, fill=UInt32(0))
    var clen_host = List(length=batch_size, fill=UInt32(0))
    var lut_host = List(length=batch_size * pages_per_seq, fill=UInt32(0))
    for b in range(batch_size):
        roff_host[b + 1] = roff_host[b] + UInt32(1)
        clen_host[b] = UInt32(cache_len)
        for p in range(pages_per_seq):
            # Reversed block order, so a request's pages are not its row.
            lut_host[b * pages_per_seq + p] = UInt32(
                num_blocks - 1 - (b * pages_per_seq + p)
            )

    # Shared, read-only inputs (one device copy per rank).
    var normed_bufs = _f16_bufs(dev_ctxs, rows * e, normed_host.unsafe_ptr())
    var qg_bufs = _f16_bufs(dev_ctxs, head_dim, qg_host.unsafe_ptr())
    var kg_bufs = _f16_bufs(dev_ctxs, head_dim, kg_host.unsafe_ptr())
    var freqs_bufs = _f16_bufs(
        dev_ctxs, max_pos * head_dim, freqs_host.unsafe_ptr()
    )
    # Never read on the fp16 cache path but must be a live device pointer.
    var scales_bufs = _f16_out_bufs(dev_ctxs, scale_elems)
    comptime U8Buf = DeviceBuffer[DType.uint8]
    comptime U32Buf = DeviceBuffer[DType.uint32]

    def make_qkvw_buf(i: Int) raises {imm} -> U8Buf:
        var qw = dev_ctxs[i].enqueue_create_buffer[.uint8](QKV_BYTES)
        dev_ctxs[i].enqueue_copy(qw, qkv_grid)
        return qw^

    def make_ow_buf(i: Int) raises {imm} -> U8Buf:
        var ow = dev_ctxs[i].enqueue_create_buffer[.uint8](O_BYTES)
        dev_ctxs[i].enqueue_copy(ow, o_grid)
        return ow^

    def make_roff_buf(i: Int) raises {imm} -> U32Buf:
        var ro = dev_ctxs[i].enqueue_create_buffer[.uint32](batch_size + 1)
        dev_ctxs[i].enqueue_copy(ro, roff_host)
        return ro^

    def make_clen_buf(i: Int) raises {imm} -> U32Buf:
        var cl = dev_ctxs[i].enqueue_create_buffer[.uint32](batch_size)
        dev_ctxs[i].enqueue_copy(cl, clen_host)
        return cl^

    def make_lut_buf(i: Int) raises {imm} -> U32Buf:
        var lu = dev_ctxs[i].enqueue_create_buffer[.uint32](
            batch_size * pages_per_seq
        )
        dev_ctxs[i].enqueue_copy(lu, lut_host)
        return lu^

    var qkvw_bufs = Array[U8Buf, NUM_DEVICES](fill_with=make_qkvw_buf)
    var ow_bufs = Array[U8Buf, NUM_DEVICES](fill_with=make_ow_buf)
    var roff_bufs = Array[U32Buf, NUM_DEVICES](fill_with=make_roff_buf)
    var clen_bufs = Array[U32Buf, NUM_DEVICES](fill_with=make_clen_buf)
    var lut_bufs = Array[U32Buf, NUM_DEVICES](fill_with=make_lut_buf)

    # Per-arm state: separate outputs, intermediates, and KV caches, so the
    # paged store is compared rather than idempotently overwritten.
    var out_f_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var out_u_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var qkv_f_bufs = _f16_out_bufs(dev_ctxs, rows * combined)
    var qkv_u_bufs = _f16_out_bufs(dev_ctxs, rows * combined)
    var xq_f_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var xq_u_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var ho_f_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var ho_u_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var kv_f_bufs = _f16_bufs(dev_ctxs, cache_elems, cache_host.unsafe_ptr())
    var kv_u_bufs = _f16_bufs(dev_ctxs, cache_elems, cache_host.unsafe_ptr())
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    var normed_p = _f16_ptrs(normed_bufs)
    var qg_p = _f16_ptrs(qg_bufs)
    var kg_p = _f16_ptrs(kg_bufs)
    var freqs_p = _f16_ptrs(freqs_bufs)
    var scales_p = _f16_ptrs(scales_bufs)
    var out_f_p = _f16_ptrs(out_f_bufs)
    var out_u_p = _f16_ptrs(out_u_bufs)
    var qkv_f_p = _f16_ptrs(qkv_f_bufs)
    var qkv_u_p = _f16_ptrs(qkv_u_bufs)
    var xq_f_p = _f16_ptrs(xq_f_bufs)
    var xq_u_p = _f16_ptrs(xq_u_bufs)
    var ho_f_p = _f16_ptrs(ho_f_bufs)
    var ho_u_p = _f16_ptrs(ho_u_bufs)
    var kv_f_p = _f16_ptrs(kv_f_bufs)
    var kv_u_p = _f16_ptrs(kv_u_bufs)
    var qkvw_p = _U8Ptrs(
        fill_with=lambda i {ref}: qkvw_bufs[i]
        .unsafe_ptr()
        .as_unsafe_any_origin()
    )
    var ow_p = _U8Ptrs(
        fill_with=lambda i {ref}: ow_bufs[i].unsafe_ptr().as_unsafe_any_origin()
    )
    var roff_p = _U32Ptrs(
        fill_with=lambda i {ref}: roff_bufs[i]
        .unsafe_ptr()
        .as_unsafe_any_origin()
    )
    var clen_p = _U32Ptrs(
        fill_with=lambda i {ref}: clen_bufs[i]
        .unsafe_ptr()
        .as_unsafe_any_origin()
    )
    var lut_p = _U32Ptrs(
        fill_with=lambda i {ref}: lut_bufs[i]
        .unsafe_ptr()
        .as_unsafe_any_origin()
    )

    # Arm 1: the fused single launch, through the production router.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_fused[
        index: Int
    ]() raises {
        imm out_f_p,
        imm qkv_f_p,
        imm xq_f_p,
        imm ho_f_p,
        imm normed_p,
        imm qkvw_p,
        imm ow_p,
        imm freqs_p,
        imm roff_p,
        imm clen_p,
        imm kv_f_p,
        imm lut_p,
        imm qg_p,
        imm kg_p,
        imm scales_p,
        imm dev_ctxs,
        imm pages_per_seq,
        imm batch_size,
        imm rows,
        imm num_layers,
        imm layer_idx,
        imm scale,
    }:
        attn_mxfp6_decode[
            num_cores=NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            interleaved=False,
            k_eq_v=k_eq_v,
            cache_is_int8=False,
        ](
            out_f_p[index],
            qkv_f_p[index],
            xq_f_p[index],
            ho_f_p[index],
            normed_p[index],
            qkvw_p[index],
            ow_p[index],
            freqs_p[index],
            roff_p[index],
            clen_p[index],
            kv_f_p[index],
            lut_p[index],
            qg_p[index],
            kg_p[index],
            scales_p[index],
            rows,
            e,
            batch_size,
            num_layers,
            pages_per_seq,
            layer_idx,
            EPS,
            scale,
            dev_ctxs[index],
            UInt32(index % ranks),
            UInt32(ranks),
        )

    _launch_per_device[NUM_DEVICES](launch_fused, dev_ctxs, "launch_fused")
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    # Arm 2: the unfused chain plus the same collective, as the router's
    # fallback issues them.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_unfused[
        index: Int
    ]() raises {
        imm out_u_p,
        imm qkv_u_p,
        imm xq_u_p,
        imm ho_u_p,
        imm normed_p,
        imm qkvw_p,
        imm ow_p,
        imm freqs_p,
        imm roff_p,
        imm clen_p,
        imm kv_u_p,
        imm lut_p,
        imm qg_p,
        imm kg_p,
        imm scales_p,
        imm dev_ctxs,
        imm pages_per_seq,
        imm batch_size,
        imm rows,
        imm num_layers,
        imm layer_idx,
        imm scale,
    }:
        _attn_mxfp6_decode_unfused[
            num_cores=NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            interleaved=False,
            k_eq_v=k_eq_v,
            cache_is_int8=False,
        ](
            out_u_p[index],
            qkv_u_p[index],
            xq_u_p[index],
            ho_u_p[index],
            normed_p[index],
            qkvw_p[index],
            ow_p[index],
            freqs_p[index],
            roff_p[index],
            clen_p[index],
            kv_u_p[index],
            lut_p[index],
            qg_p[index],
            kg_p[index],
            scales_p[index],
            rows,
            e,
            batch_size,
            num_layers,
            pages_per_seq,
            layer_idx,
            EPS,
            scale,
            dev_ctxs[index],
        )
        comptime if ranks > 1:
            _allreduce_1stage_rank[.float16](
                out_u_p[index].unsafe_bitcast[NoneType](),
                out_u_p[index].unsafe_bitcast[NoneType](),
                rows * e,
                UInt32(index),
                UInt32(ranks),
                dev_ctxs[index],
            )

    _launch_per_device[NUM_DEVICES](launch_unfused, dev_ctxs, "launch_unfused")
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    var got_f = List(length=rows * e, fill=Float16(0))
    var got_u = List(length=rows * e, fill=Float16(0))
    var qkv_f_h = List(length=rows * combined, fill=Float16(0))
    var qkv_u_h = List(length=rows * combined, fill=Float16(0))
    var xq_f_h = List(length=rows * q_dim, fill=Float16(0))
    var xq_u_h = List(length=rows * q_dim, fill=Float16(0))
    var ho_f_h = List(length=rows * q_dim, fill=Float16(0))
    var ho_u_h = List(length=rows * q_dim, fill=Float16(0))
    var kv_f = List(length=cache_elems, fill=Float16(0))
    var kv_u = List(length=cache_elems, fill=Float16(0))
    for i in range(NUM_DEVICES):
        dev_ctxs[i].enqueue_copy(got_f, out_f_bufs[i])
        dev_ctxs[i].enqueue_copy(got_u, out_u_bufs[i])
        dev_ctxs[i].enqueue_copy(kv_f, kv_f_bufs[i])
        dev_ctxs[i].enqueue_copy(kv_u, kv_u_bufs[i])
        dev_ctxs[i].synchronize()
        var bad_out = _case_diff(
            got_f.unsafe_ptr(),
            got_u.unsafe_ptr(),
            rows * e,
            rows == 1,
            ALLREDUCE_ABS_TOL,
        )
        var bad_kv = _case_diff(
            kv_f.unsafe_ptr(), kv_u.unsafe_ptr(), cache_elems, rows == 1
        )
        dev_ctxs[i].enqueue_copy(qkv_f_h, qkv_f_bufs[i])
        dev_ctxs[i].enqueue_copy(qkv_u_h, qkv_u_bufs[i])
        dev_ctxs[i].synchronize()
        var bad_qkv = _case_diff(
            qkv_f_h.unsafe_ptr(),
            qkv_u_h.unsafe_ptr(),
            rows * combined,
            rows == 1,
        )
        dev_ctxs[i].enqueue_copy(xq_f_h, xq_f_bufs[i])
        dev_ctxs[i].enqueue_copy(xq_u_h, xq_u_bufs[i])
        dev_ctxs[i].synchronize()
        var bad_xq = _case_diff(
            xq_f_h.unsafe_ptr(), xq_u_h.unsafe_ptr(), rows * q_dim, rows == 1
        )
        dev_ctxs[i].enqueue_copy(ho_f_h, ho_f_bufs[i])
        dev_ctxs[i].enqueue_copy(ho_u_h, ho_u_bufs[i])
        dev_ctxs[i].synchronize()
        var bad_ho = _case_diff(
            ho_f_h.unsafe_ptr(), ho_u_h.unsafe_ptr(), rows * q_dim, rows == 1
        )
        if bad_out + bad_kv + bad_qkv + bad_xq + bad_ho != 0:
            raise Error(
                name,
                " rank ",
                i,
                ": fused launch differs from the unfused chain: out=",
                bad_out,
                " qkv=",
                bad_qkv,
                " xq=",
                bad_xq,
                " heads=",
                bad_ho,
                " kv_cache=",
                bad_kv,
            )
    print("PASS", name)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = normed_host^
    _ = qg_host^
    _ = kg_host^
    _ = freqs_host^
    _ = cache_host^
    _ = qkv_grid^
    _ = o_grid^
    _ = roff_host^
    _ = clen_host^
    _ = lut_host^
    # The launches read these through raw pointers, so nothing above holds
    # them and Mojo would otherwise free them at their last named use.
    _ = normed_bufs^
    _ = qg_bufs^
    _ = kg_bufs^
    _ = freqs_bufs^
    _ = scales_bufs^
    _ = qkvw_bufs^
    _ = ow_bufs^
    _ = roff_bufs^
    _ = clen_bufs^
    _ = lut_bufs^
    _ = out_f_bufs^
    _ = out_u_bufs^
    _ = qkv_f_bufs^
    _ = qkv_u_bufs^
    _ = xq_f_bufs^
    _ = xq_u_bufs^
    _ = ho_f_bufs^
    _ = ho_u_bufs^
    _ = kv_f_bufs^
    _ = kv_u_bufs^


def main() raises:
    if not qshmem_test_has_devices("fused_attn_mxfp6_allreduce", NUM_DEVICES):
        print("\nALL CASES PASS")
        return

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )

    comptime if BATCH2_ONLY:
        _check_case[5376, 8, 256, 4, False, 1024](
            "dense_sliding_tp4_batch2", 2, 1, dev_ctxs
        )
    else:
        # Gemma4-31B decode, per device at TP=4: the sliding-window and global
        # attention shapes (see bench_fused_attn_mxfp6.mojo).
        _check_case[5376, 8, 256, 4, False, 1024](
            "dense_sliding_tp4_decode", 1, 128, dev_ctxs
        )
        _check_case[5376, 8, 512, 1, True, 0](
            "dense_global_tp4_decode", 1, 128, dev_ctxs
        )
        _check_case[5376, 8, 256, 4, False, 1024](
            "dense_sliding_tp4_batch2", 2, 1, dev_ctxs
        )
        _check_case[5376, 8, 512, 1, True, 0](
            "dense_global_tp4_batch2", 2, 1, dev_ctxs
        )
        _check_case[5376, 8, 256, 4, False, 1024](
            "dense_sliding_tp4_batch32", 32, 1, dev_ctxs
        )
        # Gemma4-26B-A4B (MoE) decode, per device at TP=4, at the batch sizes
        # the layer group serves. A cache longer than one 128-key tile walks
        # the multi-tile path.
        for rows in [2, 16, 32]:
            _check_case[2816, 4, 256, 2, False, 1024](
                String("moe_sliding_tp4_batch", rows), rows, 60, dev_ctxs
            )
            _check_case[2816, 4, 512, 1, True, 0](
                String("moe_global_tp4_batch", rows), rows, 60, dev_ctxs
            )
            _check_case[2816, 4, 256, 2, False, 1024](
                String("moe_sliding_tp4_batch", rows, "_long"),
                rows,
                200,
                dev_ctxs,
            )
            # A later layer of a multi-layer cache, through a wider table.
            _check_case[2816, 4, 256, 2, False, 1024](
                String("moe_sliding_tp4_batch", rows, "_layer3"),
                rows,
                60,
                dev_ctxs,
                num_layers=5,
                layer_idx=3,
                spare_pages=2,
            )
            _check_case[2816, 4, 512, 1, True, 0](
                String("moe_global_tp4_batch", rows, "_layer3"),
                rows,
                60,
                dev_ctxs,
                num_layers=5,
                layer_idx=3,
                spare_pages=2,
            )
        # Gemma4-31B at TP=1: every head on one device.
        _check_case[5376, 32, 256, 16, False, 1024, ranks=1](
            "dense_sliding_tp1_decode", 1, 128, dev_ctxs
        )
        _check_case[5376, 32, 512, 4, True, 0, ranks=1](
            "dense_global_tp1_decode", 1, 128, dev_ctxs
        )
        _check_case[5376, 32, 256, 16, False, 1024, ranks=1](
            "dense_sliding_tp1_batch2", 2, 1, dev_ctxs
        )
        _check_case[5376, 32, 512, 4, True, 0, ranks=1](
            "dense_global_tp1_batch8", 8, 128, dev_ctxs
        )
        _check_case[5376, 32, 256, 16, False, 1024, ranks=1](
            "dense_sliding_tp1_batch32", 32, 1, dev_ctxs
        )
    print("\nALL CASES PASS")
