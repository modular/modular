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
"""The norm chains folded into the fused qshmem launches, checked against the
same launches followed by the norm as its own launch.

`attn_mxfp6_decode_norm`, `ffn_mxfp6_allreduce_rank`, and
`ffn_mxfp6_batch_allreduce_rank` hand-build explicit descriptor layouts in
kernel-signature order. This test ties those layouts to the kernels: each case
runs the folded launch and the production launch plus
`rms_norm_fused_residual_scale_norm` on identical inputs across four ranks,
and compares every surface either touches -- the reduced output, the new
residual, the normed next input, and for attention the whole paged KV cache
(and its scales on the int8 path). Single-row arms use the same kernels and
compare exactly. The batch FFN uses its HMX projections against separate
decode-GEMV stages, so those comparisons use an fp16 tolerance.
"""

from std.math import ceildiv, isfinite

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray

from qaic_max import NPUExecutionConfiguration
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.fused_attn_mxfp6 import (
    attn_mxfp6_decode,
    attn_mxfp6_decode_norm,
)
from builtin_kernels.qaic.fused_gemv_allreduce import (
    ffn_mxfp6_batch_allreduce_rank,
    ffn_mxfp6_allreduce_rank,
    ffn_mxfp6_kernel,
    gemv_allreduce_norm_tail,
    gemv_allreduce_rank,
)
from builtin_kernels.qaic.tile.batch_crouton import BATCH_CROUTON_ROWS
from builtin_kernels.qaic.gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_kernel,
)
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.rms_norm import rms_norm_fused_residual_scale_norm
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

from qshmem_test_utils import qshmem_test_has_devices

comptime NUM_DEVICES: Int = 4
comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125
comptime PAGE_SIZE: Int = 128
comptime EPS: Float32 = 1.0e-6
comptime GELU_SCALE: Float64 = 1.0 / 256.0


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


comptime _F16Bufs = Array[DeviceBuffer[DType.float16], NUM_DEVICES]
comptime _F16Ptrs = Array[Pointer[Float16, MutUnsafeAnyOrigin], NUM_DEVICES]
comptime _U8Ptrs = Array[Pointer[UInt8, MutUnsafeAnyOrigin], NUM_DEVICES]
comptime _U32Ptrs = Array[Pointer[UInt32, MutUnsafeAnyOrigin], NUM_DEVICES]
comptime _VoidPtrs = Array[MutPointer[NoneType, MutAnyOrigin], NUM_DEVICES]


def _f16_bufs(
    dev_ctxs: DeviceContextArray,
    elems: Int,
    host: ImmPointer[Float16, _],
) raises -> _F16Bufs:
    """One device buffer per rank, each a copy of `host`."""

    def make_buf(i: Int) raises {imm} -> DeviceBuffer[DType.float16]:
        var b = dev_ctxs[i].enqueue_create_buffer[.float16](elems)
        dev_ctxs[i].enqueue_copy(b, host)
        return b^

    var bufs = _F16Bufs(fill_with=make_buf)
    return bufs^


def _f16_out_bufs(dev_ctxs: DeviceContextArray, elems: Int) raises -> _F16Bufs:
    """One device buffer per rank; the launches write every element."""

    def make_buf(i: Int) raises {imm} -> DeviceBuffer[DType.float16]:
        return dev_ctxs[i].enqueue_create_buffer[.float16](elems)

    var bufs = _F16Bufs(fill_with=make_buf)
    return bufs^


def _f16_ptrs(mut bufs: _F16Bufs) -> _F16Ptrs:
    var ptrs = _F16Ptrs(
        fill_with=lambda i {ref}: bufs[i].unsafe_ptr().as_unsafe_any_origin()
    )
    return ptrs^


def _void_ptrs(mut bufs: _F16Bufs) -> _VoidPtrs:
    var ptrs = _VoidPtrs(
        fill_with=lambda i {ref}: bufs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    return ptrs^


def _compare(
    name: String,
    what: String,
    dev_ctxs: DeviceContextArray,
    mut a: _F16Bufs,
    mut b: _F16Bufs,
    elems: Int,
    tolerance: Bool = False,
) raises:
    """Raises unless every rank's `a` and `b` agree within the requested bar."""
    var ha = List(length=elems, fill=Float16(0))
    var hb = List(length=elems, fill=Float16(0))
    for i in range(NUM_DEVICES):
        dev_ctxs[i].enqueue_copy(ha, a[i])
        dev_ctxs[i].enqueue_copy(hb, b[i])
        dev_ctxs[i].synchronize()
        var bad = 0
        if tolerance:
            for j in range(elems):
                var actual = Float32(ha[j])
                var expected = Float32(hb[j])
                if not isfinite(actual) or not isfinite(expected):
                    bad += 1
                    continue
                var delta = actual - expected
                var magnitude = expected
                if delta < 0:
                    delta = -delta
                if magnitude < 0:
                    magnitude = -magnitude
                if delta > Float32(0.01) + Float32(0.01) * magnitude:
                    bad += 1
        else:
            bad = _bitdiff(ha.unsafe_ptr(), hb.unsafe_ptr(), elems)
        if bad != 0:
            raise Error(
                name,
                " rank ",
                i,
                ": ",
                what,
                " differs from the separate-stage reference in ",
                bad,
                " of ",
                elems,
                " elements",
            )


def _check_attn[
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
    cache_is_int8: Bool,
    ranks: Int = NUM_DEVICES,
](
    name: String,
    cache_len: Int,
    seq_len: Int,
    dev_ctxs: DeviceContextArray,
    batch: Int = 1,
) raises:
    """`attn_mxfp6_decode_norm` against `attn_mxfp6_decode` plus the norm
    launch, over `batch` sequences of `seq_len` new tokens each."""
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    comptime QKV_BYTES = ceildiv(combined, TILE_ROWS) * ceildiv(
        e, CHUNK_K
    ) * CHUNK_BYTES
    comptime O_BYTES = ceildiv(e, TILE_ROWS) * ceildiv(
        q_dim, CHUNK_K
    ) * CHUNK_BYTES

    var batch_size = batch
    var rows = batch * seq_len
    var num_layers = 1
    var layer_idx = 0
    var max_pos = cache_len + seq_len
    var pages_per_seq = ceildiv(max_pos, PAGE_SIZE)
    var num_blocks = pages_per_seq * batch_size
    var cache_elems = (
        num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * head_dim
    )
    # The int8 cache travels as an fp16 reinterpret: half as many fp16 words.
    var cache_words = cache_elems // 2 if cache_is_int8 else cache_elems
    comptime SB = head_dim // mxint8_block[head_dim]()
    var scale_elems = num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * SB
    var scale = Float16(1.0)

    var rng = UInt32(0x5EED1234)
    var normed_host = List(length=rows * e, fill=Float16(0))
    var res_host = List(length=rows * e, fill=Float16(0))
    var g1_host = List(length=e, fill=Float16(0))
    var g2_host = List(length=e, fill=Float16(0))
    var ls_host = List(length=1, fill=Float16(0))
    var qg_host = List(length=head_dim, fill=Float16(0))
    var kg_host = List(length=head_dim, fill=Float16(0))
    var freqs_host = List(length=max_pos * head_dim, fill=Float16(0))
    var cache_host = List(length=cache_words, fill=Float16(0))
    var scales_host = List(length=scale_elems, fill=Float16(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    for k in range(rows * e):
        normed_host[k] = _small_f16(rng)
        res_host[k] = _small_f16(rng)
    for k in range(e):
        g1_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        g2_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    # The post-attention chain has no layer scalar; the op passes 1.
    ls_host[0] = Float16(1.0)
    for k in range(head_dim):
        qg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        kg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    for k in range(max_pos * head_dim):
        freqs_host[k] = _small_f16(rng)
    for k in range(cache_words):
        cache_host[k] = _small_f16(rng)
    for k in range(scale_elems):
        scales_host[k] = Float16(0.01) + Float16(
            Float64(Int(_next_rand(rng) & 0xFF)) / 8192.0
        )
    _fill_grid(qkv_grid.unsafe_ptr(), e, combined, rng)
    _fill_grid(o_grid.unsafe_ptr(), q_dim, e, rng)

    var roff_host = List(
        length=batch_size + 1,
        fill_with=lambda (i: Int) {imm} -> UInt32: UInt32(i * seq_len),
    )
    var clen_host = List(length=batch_size, fill=UInt32(cache_len))
    var lut_host = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )

    var normed_bufs = _f16_bufs(dev_ctxs, rows * e, normed_host.unsafe_ptr())
    var res_bufs = _f16_bufs(dev_ctxs, rows * e, res_host.unsafe_ptr())
    var g1_bufs = _f16_bufs(dev_ctxs, e, g1_host.unsafe_ptr())
    var g2_bufs = _f16_bufs(dev_ctxs, e, g2_host.unsafe_ptr())
    var ls_bufs = _f16_bufs(dev_ctxs, 1, ls_host.unsafe_ptr())
    var qg_bufs = _f16_bufs(dev_ctxs, head_dim, qg_host.unsafe_ptr())
    var kg_bufs = _f16_bufs(dev_ctxs, head_dim, kg_host.unsafe_ptr())
    var freqs_bufs = _f16_bufs(
        dev_ctxs, max_pos * head_dim, freqs_host.unsafe_ptr()
    )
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

    # Per-arm state, including separate KV caches and scales, so the paged
    # store is compared rather than idempotently overwritten.
    var out_f_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var out_r_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var ro_f_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var ro_r_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var fi_f_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var fi_r_bufs = _f16_out_bufs(dev_ctxs, rows * e)
    var qkv_f_bufs = _f16_out_bufs(dev_ctxs, rows * combined)
    var qkv_r_bufs = _f16_out_bufs(dev_ctxs, rows * combined)
    var xq_f_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var xq_r_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var ho_f_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var ho_r_bufs = _f16_out_bufs(dev_ctxs, rows * q_dim)
    var kv_f_bufs = _f16_bufs(dev_ctxs, cache_words, cache_host.unsafe_ptr())
    var kv_r_bufs = _f16_bufs(dev_ctxs, cache_words, cache_host.unsafe_ptr())
    var sc_f_bufs = _f16_bufs(dev_ctxs, scale_elems, scales_host.unsafe_ptr())
    var sc_r_bufs = _f16_bufs(dev_ctxs, scale_elems, scales_host.unsafe_ptr())
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    var normed_p = _f16_ptrs(normed_bufs)
    var res_p = _f16_ptrs(res_bufs)
    var g1_p = _f16_ptrs(g1_bufs)
    var g2_p = _f16_ptrs(g2_bufs)
    var ls_p = _f16_ptrs(ls_bufs)
    var qg_p = _f16_ptrs(qg_bufs)
    var kg_p = _f16_ptrs(kg_bufs)
    var freqs_p = _f16_ptrs(freqs_bufs)
    var out_f_p = _f16_ptrs(out_f_bufs)
    var out_r_p = _f16_ptrs(out_r_bufs)
    var ro_f_p = _f16_ptrs(ro_f_bufs)
    var ro_r_p = _f16_ptrs(ro_r_bufs)
    var fi_f_p = _f16_ptrs(fi_f_bufs)
    var fi_r_p = _f16_ptrs(fi_r_bufs)
    var qkv_f_p = _f16_ptrs(qkv_f_bufs)
    var qkv_r_p = _f16_ptrs(qkv_r_bufs)
    var xq_f_p = _f16_ptrs(xq_f_bufs)
    var xq_r_p = _f16_ptrs(xq_r_bufs)
    var ho_f_p = _f16_ptrs(ho_f_bufs)
    var ho_r_p = _f16_ptrs(ho_r_bufs)
    var kv_f_p = _f16_ptrs(kv_f_bufs)
    var kv_r_p = _f16_ptrs(kv_r_bufs)
    var sc_f_p = _f16_ptrs(sc_f_bufs)
    var sc_r_p = _f16_ptrs(sc_r_bufs)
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

    # Arm 1: the folded launch, through the production dispatcher.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_folded[
        index: Int
    ]() raises {
        imm ro_f_p,
        imm fi_f_p,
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
        imm sc_f_p,
        imm res_p,
        imm g1_p,
        imm g2_p,
        imm ls_p,
        imm dev_ctxs,
        imm rows,
        imm pages_per_seq,
        imm batch_size,
        imm num_layers,
        imm layer_idx,
        imm scale,
    }:
        attn_mxfp6_decode_norm[
            num_cores=NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            interleaved=False,
            k_eq_v=k_eq_v,
            cache_is_int8=cache_is_int8,
        ](
            ro_f_p[index],
            fi_f_p[index],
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
            sc_f_p[index],
            res_p[index],
            g1_p[index],
            g2_p[index],
            ls_p[index],
            rows,
            e,
            batch_size,
            num_layers,
            pages_per_seq,
            layer_idx,
            EPS,
            scale,
            EPS,
            EPS,
            dev_ctxs[index],
            UInt32(index % ranks),
            UInt32(ranks),
        )

    _launch_per_device[NUM_DEVICES](launch_folded, dev_ctxs, "launch_folded")
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    # Arm 2: the production attention launch, then the norm chain as its own
    # launch on the reduced output.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_separate[
        index: Int
    ]() raises {
        imm ro_r_p,
        imm fi_r_p,
        imm out_r_p,
        imm qkv_r_p,
        imm xq_r_p,
        imm ho_r_p,
        imm normed_p,
        imm qkvw_p,
        imm ow_p,
        imm freqs_p,
        imm roff_p,
        imm clen_p,
        imm kv_r_p,
        imm lut_p,
        imm qg_p,
        imm kg_p,
        imm sc_r_p,
        imm res_p,
        imm g1_p,
        imm g2_p,
        imm ls_p,
        imm dev_ctxs,
        imm rows,
        imm pages_per_seq,
        imm batch_size,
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
            cache_is_int8=cache_is_int8,
        ](
            out_r_p[index],
            qkv_r_p[index],
            xq_r_p[index],
            ho_r_p[index],
            normed_p[index],
            qkvw_p[index],
            ow_p[index],
            freqs_p[index],
            roff_p[index],
            clen_p[index],
            kv_r_p[index],
            lut_p[index],
            qg_p[index],
            kg_p[index],
            sc_r_p[index],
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
        rms_norm_fused_residual_scale_norm[num_cores=NUM_CORES](
            fi_r_p[index],
            ro_r_p[index],
            out_r_p[index],
            res_p[index],
            g1_p[index],
            g2_p[index],
            ls_p[index],
            rows,
            e,
            EPS,
            EPS,
            Float16(0),
            Float16(0),
            dev_ctxs[index],
        )

    _launch_per_device[NUM_DEVICES](
        launch_separate, dev_ctxs, "launch_separate"
    )
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    _compare(
        name, "attention output", dev_ctxs, out_f_bufs, out_r_bufs, rows * e
    )
    _compare(name, "residual", dev_ctxs, ro_f_bufs, ro_r_bufs, rows * e)
    _compare(name, "normed FFN input", dev_ctxs, fi_f_bufs, fi_r_bufs, rows * e)
    _compare(name, "KV cache", dev_ctxs, kv_f_bufs, kv_r_bufs, cache_words)
    comptime if cache_is_int8:
        _compare(name, "KV scales", dev_ctxs, sc_f_bufs, sc_r_bufs, scale_elems)
    print("PASS", name)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = normed_host^
    _ = res_host^
    _ = g1_host^
    _ = g2_host^
    _ = ls_host^
    _ = qg_host^
    _ = kg_host^
    _ = freqs_host^
    _ = cache_host^
    _ = scales_host^
    _ = qkv_grid^
    _ = o_grid^
    _ = roff_host^
    _ = clen_host^
    _ = lut_host^
    # The launches read these through raw pointers, so nothing above holds
    # them and Mojo would otherwise free them at their last named use.
    _ = normed_bufs^
    _ = res_bufs^
    _ = g1_bufs^
    _ = g2_bufs^
    _ = ls_bufs^
    _ = qg_bufs^
    _ = kg_bufs^
    _ = freqs_bufs^
    _ = qkvw_bufs^
    _ = ow_bufs^
    _ = roff_bufs^
    _ = clen_bufs^
    _ = lut_bufs^
    _ = out_f_bufs^
    _ = out_r_bufs^
    _ = ro_f_bufs^
    _ = ro_r_bufs^
    _ = fi_f_bufs^
    _ = fi_r_bufs^
    _ = qkv_f_bufs^
    _ = qkv_r_bufs^
    _ = xq_f_bufs^
    _ = xq_r_bufs^
    _ = ho_f_bufs^
    _ = ho_r_bufs^
    _ = kv_f_bufs^
    _ = kv_r_bufs^
    _ = sc_f_bufs^
    _ = sc_r_bufs^


def _row(
    p: MutPointer[NoneType, MutAnyOrigin], elems: Int
) -> MutPointer[NoneType, MutAnyOrigin]:
    """`p` advanced by `elems` fp16 elements: one row of a row-major buffer."""
    return (
        p.unsafe_bitcast[Float16]()
        .unsafe_offset(elems)
        .unsafe_bitcast[NoneType]()
    )


def _check_ffn[
    hidden: Int, ffl: Int, with_norm: Bool, ROWS: Int, ranks: Int = NUM_DEVICES
](name: String, dev_ctxs: DeviceContextArray) raises:
    """The fused FFN rank launcher against its separate-stage reference.

    Multi-row cases use the batch rank launcher, including its optional norm;
    the reference runs the norm tail over all rows after the per-row FFNs.
    """
    comptime GU_BYTES = ceildiv(2 * ffl, TILE_ROWS) * ceildiv(
        hidden, CHUNK_K
    ) * CHUNK_BYTES
    comptime DN_BYTES = ceildiv(hidden, TILE_ROWS) * ceildiv(
        ffl, CHUNK_K
    ) * CHUNK_BYTES
    var rng = UInt32(0xFEEDF00D)
    var x_host = List(length=ROWS * hidden, fill=Float16(0))
    var res_host = List(length=ROWS * hidden, fill=Float16(0))
    var g1_host = List(length=hidden, fill=Float16(0))
    var g2_host = List(length=hidden, fill=Float16(0))
    var ls_host = List(length=1, fill=Float16(0))
    var gu_grid = List(length=GU_BYTES, fill=UInt8(0))
    var dn_grid = List(length=DN_BYTES, fill=UInt8(0))
    for k in range(ROWS * hidden):
        x_host[k] = _small_f16(rng)
        res_host[k] = _small_f16(rng)
    for k in range(hidden):
        g1_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        g2_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    # Not 1, so a dropped or misplaced layer-scalar slot shows.
    ls_host[0] = Float16(0.75)
    _fill_grid(gu_grid.unsafe_ptr(), hidden, 2 * ffl, rng)
    _fill_grid(dn_grid.unsafe_ptr(), ffl, hidden, rng)

    var x_bufs = _f16_bufs(dev_ctxs, ROWS * hidden, x_host.unsafe_ptr())
    var res_bufs = _f16_bufs(dev_ctxs, ROWS * hidden, res_host.unsafe_ptr())
    var g1_bufs = _f16_bufs(dev_ctxs, hidden, g1_host.unsafe_ptr())
    var g2_bufs = _f16_bufs(dev_ctxs, hidden, g2_host.unsafe_ptr())
    var ls_bufs = _f16_bufs(dev_ctxs, 1, ls_host.unsafe_ptr())
    comptime U8Buf = DeviceBuffer[DType.uint8]

    def make_wgu_buf(i: Int) raises {imm} -> U8Buf:
        var wg = dev_ctxs[i].enqueue_create_buffer[.uint8](GU_BYTES)
        dev_ctxs[i].enqueue_copy(wg, gu_grid)
        return wg^

    def make_wdn_buf(i: Int) raises {imm} -> U8Buf:
        var wd = dev_ctxs[i].enqueue_create_buffer[.uint8](DN_BYTES)
        dev_ctxs[i].enqueue_copy(wd, dn_grid)
        return wd^

    var wgu_bufs = Array[U8Buf, NUM_DEVICES](fill_with=make_wgu_buf)
    var wdn_bufs = Array[U8Buf, NUM_DEVICES](fill_with=make_wdn_buf)
    var out_f_bufs = _f16_out_bufs(dev_ctxs, ROWS * hidden)
    var out_r_bufs = _f16_out_bufs(dev_ctxs, ROWS * hidden)
    var gu_f_bufs = _f16_out_bufs(dev_ctxs, ROWS * 2 * ffl)
    var gu_r_bufs = _f16_out_bufs(dev_ctxs, ROWS * 2 * ffl)
    var ro_f_bufs = _f16_out_bufs(dev_ctxs, ROWS * hidden)
    var ro_r_bufs = _f16_out_bufs(dev_ctxs, ROWS * hidden)
    var no_f_bufs = _f16_out_bufs(dev_ctxs, ROWS * hidden)
    var no_r_bufs = _f16_out_bufs(dev_ctxs, ROWS * hidden)
    comptime WORKSPACE_ELEMS = BATCH_CROUTON_ROWS * (
        max(hidden, ffl) + max(2 * ffl, hidden) + hidden
    )
    var workspace_bufs = _f16_out_bufs(dev_ctxs, WORKSPACE_ELEMS)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    var x_v = _void_ptrs(x_bufs)
    var res_v = _void_ptrs(res_bufs)
    var g1_v = _void_ptrs(g1_bufs)
    var g2_v = _void_ptrs(g2_bufs)
    var ls_v = _void_ptrs(ls_bufs)
    var out_f_v = _void_ptrs(out_f_bufs)
    var out_r_v = _void_ptrs(out_r_bufs)
    var gu_f_v = _void_ptrs(gu_f_bufs)
    var gu_r_v = _void_ptrs(gu_r_bufs)
    var ro_f_v = _void_ptrs(ro_f_bufs)
    var no_f_v = _void_ptrs(no_f_bufs)
    var workspace_v = _void_ptrs(workspace_bufs)
    var x_p = _f16_ptrs(x_bufs)
    var res_p = _f16_ptrs(res_bufs)
    var g1_p = _f16_ptrs(g1_bufs)
    var g2_p = _f16_ptrs(g2_bufs)
    var ls_p = _f16_ptrs(ls_bufs)
    var out_r_p = _f16_ptrs(out_r_bufs)
    var gu_r_p = _f16_ptrs(gu_r_bufs)
    var ro_r_p = _f16_ptrs(ro_r_bufs)
    var no_r_p = _f16_ptrs(no_r_bufs)
    var wgu_v = _VoidPtrs(
        fill_with=lambda i {ref}: wgu_bufs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var wdn_v = _VoidPtrs(
        fill_with=lambda i {ref}: wdn_bufs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var wgu_p = _U8Ptrs(
        fill_with=lambda i {ref}: wgu_bufs[i]
        .unsafe_ptr()
        .as_unsafe_any_origin()
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_merged[
        index: Int
    ]() raises {
        imm out_f_v,
        imm gu_f_v,
        imm x_v,
        imm wgu_v,
        imm wdn_v,
        imm ro_f_v,
        imm no_f_v,
        imm workspace_v,
        imm res_v,
        imm g1_v,
        imm g2_v,
        imm ls_v,
        imm dev_ctxs,
    }:
        comptime if ROWS > 1:
            ffn_mxfp6_batch_allreduce_rank[
                gelu_scale=GELU_SCALE,
                with_norm=with_norm,
                num_cores=NUM_CORES,
            ](
                out_f_v[index],
                gu_f_v[index],
                x_v[index],
                wgu_v[index],
                wdn_v[index],
                ro_f_v[index],
                no_f_v[index],
                res_v[index],
                g1_v[index],
                g2_v[index],
                ls_v[index],
                hidden,
                ffl,
                GU_BYTES,
                DN_BYTES,
                EPS,
                EPS,
                UInt32(index % ranks),
                UInt32(ranks),
                dev_ctxs[index],
                ROWS,
                workspace_v[index],
            )
        else:
            for row in range(ROWS):
                ffn_mxfp6_allreduce_rank[
                    gelu_scale=GELU_SCALE,
                    with_norm=with_norm,
                    num_cores=NUM_CORES,
                ](
                    _row(out_f_v[index], row * hidden),
                    _row(gu_f_v[index], row * 2 * ffl),
                    _row(x_v[index], row * hidden),
                    wgu_v[index],
                    wdn_v[index],
                    _row(ro_f_v[index], row * hidden),
                    _row(no_f_v[index], row * hidden),
                    _row(res_v[index], row * hidden),
                    g1_v[index],
                    g2_v[index],
                    ls_v[index],
                    hidden,
                    ffl,
                    GU_BYTES,
                    DN_BYTES,
                    EPS,
                    EPS,
                    UInt32(index % ranks),
                    UInt32(ranks),
                    dev_ctxs[index],
                )

    _launch_per_device[NUM_DEVICES](launch_merged, dev_ctxs, "launch_merged")
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    comptime gu_fn = gemv_mxfp6_kernel[NUM_CORES, MXFP6_GEMV_WIN_CHUNKS]

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_separate[
        index: Int
    ]() raises {
        imm out_r_v,
        imm gu_r_v,
        imm wdn_v,
        imm gu_r_p,
        imm x_p,
        imm wgu_p,
        imm out_r_p,
        imm ro_r_p,
        imm no_r_p,
        imm res_p,
        imm g1_p,
        imm g2_p,
        imm ls_p,
        imm dev_ctxs,
    }:
        for row in range(ROWS):
            dev_ctxs[index].enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                dev_ctxs[index].compile_function[gu_fn](),
                gu_r_p[index].unsafe_offset(row * 2 * ffl),
                x_p[index].unsafe_offset(row * hidden),
                wgu_p[index],
                hidden,
                2 * ffl,
            )
            gemv_allreduce_rank[
                dtype=DType.float16,
                gelu_scale=GELU_SCALE,
                fold_gelu=True,
                w_mxfp6=True,
                num_cores=NUM_CORES,
            ](
                _row(out_r_v[index], row * hidden),
                _row(gu_r_v[index], row * 2 * ffl),
                wdn_v[index],
                ffl,
                hidden,
                DN_BYTES,
                UInt32(index % ranks),
                UInt32(ranks),
                dev_ctxs[index],
            )
        comptime if with_norm:
            gemv_allreduce_norm_tail(
                no_r_p[index],
                ro_r_p[index],
                out_r_p[index],
                res_p[index],
                g1_p[index],
                g2_p[index],
                ls_p[index],
                ROWS,
                hidden,
                EPS,
                EPS,
                dev_ctxs[index],
            )

    _launch_per_device[NUM_DEVICES](
        launch_separate, dev_ctxs, "launch_separate"
    )
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    _compare(
        name,
        "gate|up row",
        dev_ctxs,
        gu_f_bufs,
        gu_r_bufs,
        ROWS * 2 * ffl,
        tolerance=ROWS > 1,
    )
    _compare(
        name,
        "FFN output",
        dev_ctxs,
        out_f_bufs,
        out_r_bufs,
        ROWS * hidden,
        tolerance=ROWS > 1,
    )
    comptime if with_norm:
        _compare(
            name,
            "residual",
            dev_ctxs,
            ro_f_bufs,
            ro_r_bufs,
            ROWS * hidden,
            tolerance=ROWS > 1,
        )
        _compare(
            name,
            "normed next input",
            dev_ctxs,
            no_f_bufs,
            no_r_bufs,
            ROWS * hidden,
            tolerance=ROWS > 1,
        )
    print("PASS", name)

    # The host lists' last use is an async copy, and the launches read the
    # device buffers through raw pointers that don't keep them alive; keep
    # them all alive past the sync.
    _ = x_host^
    _ = res_host^
    _ = g1_host^
    _ = g2_host^
    _ = ls_host^
    _ = gu_grid^
    _ = dn_grid^
    _ = x_bufs^
    _ = res_bufs^
    _ = g1_bufs^
    _ = g2_bufs^
    _ = ls_bufs^
    _ = workspace_bufs^
    _ = wgu_bufs^
    _ = wdn_bufs^
    _ = out_f_bufs^
    _ = out_r_bufs^
    _ = gu_f_bufs^
    _ = gu_r_bufs^
    _ = ro_f_bufs^
    _ = ro_r_bufs^
    _ = no_f_bufs^
    _ = no_r_bufs^


def _check_ffn_no_collective[
    hidden: Int, ffl: Int
](name: String, dev_ctxs: DeviceContextArray) raises:
    """`ffn_mxfp6_kernel`, the single-launch FFN without a collective, against
    the gate|up gemv and the gelu-folded down gemv as two launches, on one
    device."""
    comptime GU_BYTES = ceildiv(2 * ffl, TILE_ROWS) * ceildiv(
        hidden, CHUNK_K
    ) * CHUNK_BYTES
    comptime DN_BYTES = ceildiv(hidden, TILE_ROWS) * ceildiv(
        ffl, CHUNK_K
    ) * CHUNK_BYTES
    var ctx = dev_ctxs[0]
    var rng = UInt32(0x0DDBA11)
    var x_host = List(length=hidden, fill=Float16(0))
    var gu_grid = List(length=GU_BYTES, fill=UInt8(0))
    var dn_grid = List(length=DN_BYTES, fill=UInt8(0))
    for k in range(hidden):
        x_host[k] = _small_f16(rng)
    _fill_grid(gu_grid.unsafe_ptr(), hidden, 2 * ffl, rng)
    _fill_grid(dn_grid.unsafe_ptr(), ffl, hidden, rng)
    var x = ctx.enqueue_create_buffer[.float16](hidden)
    var wg = ctx.enqueue_create_buffer[.uint8](GU_BYTES)
    var wd = ctx.enqueue_create_buffer[.uint8](DN_BYTES)
    ctx.enqueue_copy(x, x_host)
    ctx.enqueue_copy(wg, gu_grid)
    ctx.enqueue_copy(wd, dn_grid)
    var out_f = ctx.enqueue_create_buffer[.float16](hidden)
    var out_r = ctx.enqueue_create_buffer[.float16](hidden)
    var gu_f = ctx.enqueue_create_buffer[.float16](2 * ffl)
    var gu_r = ctx.enqueue_create_buffer[.float16](2 * ffl)
    ctx.synchronize()

    comptime merged = ffn_mxfp6_kernel[
        num_cores=NUM_CORES, gelu_scale=GELU_SCALE
    ]
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=NUM_CORES),
        ctx.compile_function[merged](),
        out_f.unsafe_ptr().as_unsafe_any_origin(),
        gu_f.unsafe_ptr().as_unsafe_any_origin(),
        x.unsafe_ptr().as_unsafe_any_origin(),
        wg.unsafe_ptr().as_unsafe_any_origin(),
        wd.unsafe_ptr().as_unsafe_any_origin(),
        hidden,
        ffl,
    )
    comptime gu_fn = gemv_mxfp6_kernel[NUM_CORES, MXFP6_GEMV_WIN_CHUNKS]
    comptime dn_fn = gemv_mxfp6_kernel[
        num_cores=NUM_CORES,
        win_chunks=MXFP6_GEMV_WIN_CHUNKS,
        fold_gelu_gate_up=True,
        gelu_scale=GELU_SCALE,
    ]
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=NUM_CORES),
        ctx.compile_function[gu_fn](),
        gu_r.unsafe_ptr().as_unsafe_any_origin(),
        x.unsafe_ptr().as_unsafe_any_origin(),
        wg.unsafe_ptr().as_unsafe_any_origin(),
        hidden,
        2 * ffl,
    )
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=NUM_CORES),
        ctx.compile_function[dn_fn](),
        out_r.unsafe_ptr().as_unsafe_any_origin(),
        gu_r.unsafe_ptr().as_unsafe_any_origin(),
        wd.unsafe_ptr().as_unsafe_any_origin(),
        ffl,
        hidden,
    )
    ctx.synchronize()
    var ha = List(length=2 * ffl, fill=Float16(0))
    var hb = List(length=2 * ffl, fill=Float16(0))
    ctx.enqueue_copy(ha, gu_f)
    ctx.enqueue_copy(hb, gu_r)
    ctx.synchronize()
    var bad_gu = _bitdiff(ha.unsafe_ptr(), hb.unsafe_ptr(), 2 * ffl)
    ctx.enqueue_copy(ha, out_f)
    ctx.enqueue_copy(hb, out_r)
    ctx.synchronize()
    var bad_out = _bitdiff(ha.unsafe_ptr(), hb.unsafe_ptr(), hidden)
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = x_host^
    _ = gu_grid^
    _ = dn_grid^
    if bad_gu + bad_out != 0:
        raise Error(
            name,
            ": single launch differs from two launches: gate|up=",
            bad_gu,
            " out=",
            bad_out,
        )
    print("PASS", name)
    _ = x^
    _ = wg^
    _ = wd^
    _ = out_f^
    _ = out_r^
    _ = gu_f^
    _ = gu_r^


def main() raises:
    if not qshmem_test_has_devices("fused_norm_fold", NUM_DEVICES):
        print("\nALL CASES PASS")
        return

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )

    # Gemma4-31B per device at TP=4 (see test_fused_attn_mxfp6_allreduce.mojo).
    _check_attn[5376, 8, 256, 4, False, 1024, False](
        "attn_sliding_fp16kv_decode", 128, 1, dev_ctxs
    )
    _check_attn[5376, 8, 512, 1, True, 0, False](
        "attn_global_fp16kv_decode", 128, 1, dev_ctxs
    )
    _check_attn[5376, 8, 256, 4, False, 1024, True](
        "attn_sliding_int8kv_decode", 128, 1, dev_ctxs
    )
    _check_attn[5376, 8, 256, 4, False, 1024, False](
        "attn_sliding_fp16kv_prefill4", 128, 4, dev_ctxs
    )
    _check_ffn[5376, 5376, True, 1]("ffn_allreduce_norm_decode", dev_ctxs)
    _check_ffn[5376, 5376, True, 4]("ffn_allreduce_norm_rows4", dev_ctxs)
    _check_ffn[5376, 5376, False, 1]("ffn_allreduce_decode", dev_ctxs)
    _check_ffn_no_collective[5376, 5376]("ffn_no_collective_decode", dev_ctxs)
    # hidden != ffl, as at TP=8: a swapped size, slot or gemv argument shows.
    _check_ffn[5376, 2688, True, 1]("ffn_allreduce_norm_tp8", dev_ctxs)
    _check_ffn[5376, 2688, False, 1]("ffn_allreduce_tp8", dev_ctxs)
    _check_ffn_no_collective[5376, 2688]("ffn_no_collective_tp8", dev_ctxs)
    # Gemma4-31B at TP=1: each device is its own one-rank group, so the
    # launches take their no-collective kernels.
    _check_attn[5376, 32, 256, 16, False, 1024, False, ranks=1](
        "attn_sliding_fp16kv_decode_tp1", 128, 1, dev_ctxs
    )
    _check_attn[5376, 32, 512, 4, True, 0, False, ranks=1](
        "attn_global_fp16kv_decode_tp1", 128, 1, dev_ctxs
    )
    _check_attn[5376, 32, 256, 16, False, 1024, True, ranks=1](
        "attn_sliding_int8kv_batch8_tp1", 128, 1, dev_ctxs, batch=8
    )
    _check_attn[5376, 32, 512, 4, True, 0, False, ranks=1](
        "attn_global_fp16kv_batch32_tp1", 1, 1, dev_ctxs, batch=32
    )
    _check_attn[5376, 8, 256, 4, False, 1024, False](
        "attn_sliding_fp16kv_batch4", 128, 1, dev_ctxs, batch=4
    )
    _check_ffn[5376, 21504, True, 1, ranks=1]("ffn_norm_decode_tp1", dev_ctxs)
    _check_ffn[5376, 21504, True, 8, ranks=1]("ffn_norm_rows8_tp1", dev_ctxs)
    _check_ffn[5376, 21504, False, 1, ranks=1]("ffn_decode_tp1", dev_ctxs)
    print("\nALL CASES PASS")
