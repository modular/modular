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

# Correctness: the fused MXFP6 attention block in its uncapped KV modes vs
# pointer mode, through the op's own host wrapper (`attn_mxfp6_decode`).
#
# Every case runs the SAME inputs through the pointer mode (the launch-mapped
# cache), the deferred mode (the cache as a `DeferredBuffer` the launch maps
# none of) and, on AI200, the DMA-KV mode (the cache as a `DMAPointer` the
# launch maps as HSV39), each over its own copy of the cache, and requires
# bit-identical outputs and identical KV bytes after the store. A
# single-token step takes the one fused launch; a prefill chunk takes the
# unfused chain; a batched decode step of 2 to `BATCH_CROUTON_ROWS` rows
# takes the Crouton batch launch in BOTH modes -- but only at ranks, which the
# batch launch's collective needs: on one device a batched step takes the
# unfused chain in both modes, and the one-device batched case below says so.
# So every dispatch the op runtime-branches on is covered, on sliding and full
# layers, at a nonzero layer index. A scattered page table over more than
# two blocks per sequence makes the deferred read map a run past the first
# `KVPageMap` run.
#
# On AI200 the steps only the DMA-KV caps admit -- more than 32 rows, and
# lookup tables past 32 * 1024 entries -- also run, through the unfused chain.
# Pointer mode, which cannot take them whole, runs the same rows in slices of
# at most 32 over a table of the live pages only, and every row must match it
# bit for bit; the attention heads are also checked against an fp32 host
# reference. Two of them are steps the fused gates must send to the chain.
#
# `DRAGONFLY_DEFERRED_TP4=attn` / `attn_norm` run the four-rank case
# instead: the fused single-row decode launch with the collective inside,
# deferred vs pointer on the same ranks, which is the launch this file's op
# keeps in deferred-KV mode. `attn_b2` / `attn_norm_b2` / `attn_b4` /
# `attn_norm_b4` run the batched decode step, where both modes take the
# Crouton batch launch, compared bit for bit; `attn_b4` also calls
# `_attn_mxfp6_batch_fused_deferred` directly, so the check cannot pass
# vacuously if both arms fell back to the chain. `attn_b4_keqv` /
# `attn_norm_b4_keqv` do the same on a full layer (V reuses K).
# `attn_b4_large` runs the batched step over a pool larger than one launch
# can map, with the live pages scattered through its last blocks: only the
# deferred mode can run it, so the pointer arm runs the same live data over
# a small contiguous pool and the two arms' outputs and stored KV must match
# bit for bit.

from std.math import ceildiv, exp as std_exp
from std.os import getenv
from std.sys import exit
from std.testing import assert_equal

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray

# `DeviceContext.qaic()` is a `qaic_max` extension.
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import qaic_deferred
from qaic_max.mapping import DeferredBuffer
from qaic_max.target import is_aic200

from builtin_kernels.qaic.attention._mha_per_tile import (
    _FA_PAGED_DMA_MAX_BATCH,
    _FA_PAGED_DMA_MAX_LUT_PAGES_PER_SEQ,
)
from builtin_kernels.qaic.fused_attn_mxfp6 import (
    _attn_mxfp6_batch_fused_deferred,
    _fused_decode_table_fits,
    attn_mxfp6_decode,
    attn_mxfp6_decode_norm,
)
from builtin_kernels.qaic.kv_cache.deferred import KVCacheArg
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_SLOTS_OFFSET,
    _qshmem_allreduce_state_for_rank,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.host.qshmem import qshmem_copy, QAIC_COPY_TO_DEVICE
from qshmem_test_utils import qshmem_test_has_devices

comptime TILE_ROWS: Int = 32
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
                e2m3.unsafe_ptr(),
                grid.unsafe_offset(base).unsafe_offset(CHUNK_SCALES),
            )


def _small_f16(mut rng: UInt32) -> Float16:
    return Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5)


comptime ARM_POINTER: Int = 0
comptime ARM_DEFERRED: Int = 1
comptime ARM_DMA: Int = 2


@fieldwise_init
struct _StepBufs(Movable):
    """The device inputs every arm of a `run_case` step reads."""

    var normed: DeviceBuffer[DType.float16]
    var freqs: DeviceBuffer[DType.float16]
    var qg: DeviceBuffer[DType.float16]
    var kg: DeviceBuffer[DType.float16]
    var qkv_w: DeviceBuffer[DType.uint8]
    var o_w: DeviceBuffer[DType.uint8]
    var roff: DeviceBuffer[DType.uint32]
    var clen: DeviceBuffer[DType.uint32]
    var lut: DeviceBuffer[DType.uint32]


@fieldwise_init
struct _ArmOut(Movable):
    """One arm's block output, roped Q, attention heads and paged pool."""

    var out: List[Float16]
    var xq: List[Float16]
    var ho: List[Float16]
    var kv: List[Float16]


@inline(.always)
def _p[
    dtype: DType
](b: DeviceBuffer[dtype]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    """The buffer's device address as a kernel pointer argument."""
    return b.unsafe_ptr().unsafe_mut_cast[True]().as_unsafe_any_origin()


def _kv_arg[
    deferred: Bool
](kv: DeviceBuffer[DType.float16]) -> KVCacheArg[DType.float16, deferred]:
    """The cache as `attn_mxfp6_decode` takes it: unmapped in deferred mode,
    else its address, which the DMA-KV wrapper passes on as a `DMAPointer`.
    """
    comptime if deferred:
        return rebind_var[KVCacheArg[DType.float16, deferred]](
            qaic_deferred(kv)
        )
    else:
        return rebind_var[KVCacheArg[DType.float16, deferred]](_p(kv))


def _run_arm[
    arm: Int,
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
](
    ctx: DeviceContext,
    bufs: _StepBufs,
    cache_host: List[Float16],
    batch_size: Int,
    q_len: Int,
    num_layers: Int,
    pages_per_seq: Int,
    layer_idx: Int,
) raises -> _ArmOut:
    """Runs one step through `attn_mxfp6_decode` in mode `arm`, over a copy
    of the cache of its own so each arm's paged store is compared."""
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    var rows = batch_size * q_len
    var kv_d = ctx.enqueue_create_buffer[.float16](len(cache_host))
    var qkv_d = ctx.enqueue_create_buffer[.float16](rows * combined)
    var xq_d = ctx.enqueue_create_buffer[.float16](rows * q_dim)
    var ho_d = ctx.enqueue_create_buffer[.float16](rows * q_dim)
    var out_d = ctx.enqueue_create_buffer[.float16](rows * e)
    ctx.enqueue_copy(kv_d, cache_host)
    ctx.synchronize()

    var lut_p = _p(bufs.lut)
    attn_mxfp6_decode[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=PAGE_SIZE,
        local_window=local_window,
        interleaved=False,
        k_eq_v=k_eq_v,
        cache_is_int8=False,
        deferred_kv=(arm == ARM_DEFERRED),
        dma_kv=(arm == ARM_DMA),
    ](
        _p(out_d),
        _p(qkv_d),
        _p(xq_d),
        _p(ho_d),
        _p(bufs.normed),
        _p(bufs.qkv_w),
        _p(bufs.o_w),
        _p(bufs.freqs),
        _p(bufs.roff),
        _p(bufs.clen),
        _kv_arg[arm == ARM_DEFERRED](kv_d),
        lut_p,
        _p(bufs.qg),
        _p(bufs.kg),
        # fp16: kv_scales is never read; the small lookup table stands in.
        lut_p.unsafe_bitcast[Float16]().as_unsafe_any_origin(),
        rows,
        e,
        batch_size,
        num_layers,
        pages_per_seq,
        layer_idx,
        EPS,
        Float16(1.0),
        ctx,
    )
    ctx.synchronize()

    var res = _ArmOut(
        List(length=rows * e, fill=Float16(0)),
        List(length=rows * q_dim, fill=Float16(0)),
        List(length=rows * q_dim, fill=Float16(0)),
        List(length=len(cache_host), fill=Float16(0)),
    )
    ctx.enqueue_copy(res.out, out_d)
    ctx.enqueue_copy(res.xq, xq_d)
    ctx.enqueue_copy(res.ho, ho_d)
    ctx.enqueue_copy(res.kv, kv_d)
    ctx.synchronize()
    return res^


def _arm_mismatches(want: _ArmOut, got: _ArmOut) -> Int:
    return (
        _bitdiff16(want.out.unsafe_ptr(), got.out.unsafe_ptr(), len(want.out))
        + _bitdiff16(want.xq.unsafe_ptr(), got.xq.unsafe_ptr(), len(want.xq))
        + _bitdiff16(want.ho.unsafe_ptr(), got.ho.unsafe_ptr(), len(want.ho))
        + _bitdiff16(want.kv.unsafe_ptr(), got.kv.unsafe_ptr(), len(want.kv))
    )


def _report(label: String, mode: StaticString, mismatches: Int) -> Bool:
    var ok = mismatches == 0
    print(
        "  ",
        label,
        " [",
        mode,
        "] bit_mismatches=",
        mismatches,
        " PASS" if ok else " FAIL",
    )
    return ok


def run_case[
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
    scatter_lut: Bool = False,
](
    ctx: DeviceContext,
    label: String,
    seed: UInt32,
    batch_size: Int,
    q_len: Int,
    cache_len: Int,
    num_layers: Int,
    layer_idx: Int,
) raises -> Bool:
    """One attention-block shape in pointer mode and each uncapped mode,
    bit-compared.

    `batch_size` sequences of `q_len` new tokens each, after `cache_len`
    cached ones, run through `attn_mxfp6_decode` with the cache as a
    launch-mapped pointer, as a `DeferredBuffer` and, on AI200, as a
    `DMAPointer`. Each uncapped mode's block output, roped Q, attention heads
    and whole paged pool must match pointer mode's bit for bit.
    """
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    comptime QKV_BYTES = ceildiv(combined, TILE_ROWS) * ceildiv(
        e, CHUNK_K
    ) * CHUNK_BYTES
    comptime O_BYTES = ceildiv(e, TILE_ROWS) * ceildiv(
        q_dim, CHUNK_K
    ) * CHUNK_BYTES

    var total_seq_len = batch_size * q_len
    var max_pos = cache_len + q_len
    var pages_per_seq = ceildiv(max_pos, PAGE_SIZE)
    var num_blocks = batch_size * pages_per_seq
    var cache_elems = (
        num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * head_dim
    )

    var rng = seed
    var normed_host = List(length=total_seq_len * e, fill=Float16(0))
    var freqs_host = List(length=max_pos * head_dim, fill=Float16(0))
    var qg_host = List(length=head_dim, fill=Float16(0))
    var kg_host = List(length=head_dim, fill=Float16(0))
    var cache_host = List(length=cache_elems, fill=Float16(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    for k in range(total_seq_len * e):
        normed_host[k] = _small_f16(rng)
    for k in range(max_pos * head_dim):
        freqs_host[k] = _small_f16(rng)
    for k in range(head_dim):
        qg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        kg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    for k in range(cache_elems):
        cache_host[k] = _small_f16(rng)
    _fill_grid(qkv_grid.unsafe_ptr(), e, combined, rng)
    _fill_grid(o_grid.unsafe_ptr(), q_dim, e, rng)

    var roff_host = List(length=batch_size + 1, fill=UInt32(0))
    for b in range(batch_size):
        roff_host[b + 1] = UInt32((b + 1) * q_len)
    var clen_host = List(length=batch_size, fill=UInt32(cache_len))
    var lut_host = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    comptime if scatter_lut:
        # A reversed page table: no two consecutive pages of a sequence share
        # a run, so the deferred read maps each block as its own run.
        for b in range(batch_size):
            for pg in range(pages_per_seq):
                lut_host[b * pages_per_seq + pg] = UInt32(
                    b * pages_per_seq + (pages_per_seq - 1 - pg)
                )

    var bufs = _StepBufs(
        normed=ctx.enqueue_create_buffer[.float16](total_seq_len * e),
        freqs=ctx.enqueue_create_buffer[.float16](max_pos * head_dim),
        qg=ctx.enqueue_create_buffer[.float16](head_dim),
        kg=ctx.enqueue_create_buffer[.float16](head_dim),
        qkv_w=ctx.enqueue_create_buffer[.uint8](QKV_BYTES),
        o_w=ctx.enqueue_create_buffer[.uint8](O_BYTES),
        roff=ctx.enqueue_create_buffer[.uint32](batch_size + 1),
        clen=ctx.enqueue_create_buffer[.uint32](batch_size),
        lut=ctx.enqueue_create_buffer[.uint32](batch_size * pages_per_seq),
    )
    ctx.enqueue_copy(bufs.normed, normed_host)
    ctx.enqueue_copy(bufs.freqs, freqs_host)
    ctx.enqueue_copy(bufs.qg, qg_host)
    ctx.enqueue_copy(bufs.kg, kg_host)
    ctx.enqueue_copy(bufs.qkv_w, qkv_grid)
    ctx.enqueue_copy(bufs.o_w, o_grid)
    ctx.enqueue_copy(bufs.roff, roff_host)
    ctx.enqueue_copy(bufs.clen, clen_host)
    ctx.enqueue_copy(bufs.lut, lut_host)
    ctx.synchronize()

    var want = _run_arm[
        ARM_POINTER, e, n_heads, head_dim, n_kv_heads, k_eq_v, local_window
    ](
        ctx,
        bufs,
        cache_host,
        batch_size,
        q_len,
        num_layers,
        pages_per_seq,
        layer_idx,
    )
    var got = _run_arm[
        ARM_DEFERRED, e, n_heads, head_dim, n_kv_heads, k_eq_v, local_window
    ](
        ctx,
        bufs,
        cache_host,
        batch_size,
        q_len,
        num_layers,
        pages_per_seq,
        layer_idx,
    )
    var ok = _report(label, "deferred", _arm_mismatches(want, got))
    comptime if is_aic200():
        got = _run_arm[
            ARM_DMA, e, n_heads, head_dim, n_kv_heads, k_eq_v, local_window
        ](
            ctx,
            bufs,
            cache_host,
            batch_size,
            q_len,
            num_layers,
            pages_per_seq,
            layer_idx,
        )
        ok = _report(label, "dma", _arm_mismatches(want, got)) and ok
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = normed_host^
    _ = freqs_host^
    _ = qg_host^
    _ = kg_host^
    _ = qkv_grid^
    _ = o_grid^
    _ = roff_host^
    _ = clen_host^
    _ = lut_host^
    return ok


def run_wide_case[
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
](
    ctx: DeviceContext,
    label: String,
    seed: UInt32,
    batch_size: Int,
    table_width: Int,
    num_layers: Int,
    layer_idx: Int,
    n_ranks: UInt32,
    slice_rows: Int,
) raises -> Bool:
    """One decode step of `batch_size` rows over a `table_width`-page table,
    in DMA-KV mode, checked against pointer mode and a host reference.

    Each row has one or two live pages; the rest of its table names a
    poison block. The DMA arm runs the whole step at `n_ranks` (0 takes the
    unfused chain outright, 1 goes through the fused gates). With
    `slice_rows > 0`, the pointer arm runs the same rows `slice_rows` at a
    time over a table of the live pages, taking the same chain, and the
    output, the roped Q, the attention heads and the paged pool must match
    bit for bit. The DMA arm's heads must also match an fp32 attention over
    its own roped Q and stored cache.
    """
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + 2 * kv_dim
    comptime QKV_BYTES = ceildiv(combined, TILE_ROWS) * ceildiv(
        e, CHUNK_K
    ) * CHUNK_BYTES
    comptime O_BYTES = ceildiv(e, TILE_ROWS) * ceildiv(
        q_dim, CHUNK_K
    ) * CHUNK_BYTES
    comptime row_elems = n_kv_heads * head_dim

    var B = batch_size
    var prior_host = List(length=B, fill=UInt32(0))
    var max_pos = 0
    var live = 1
    for b in range(B):
        prior_host[b] = UInt32(1 + (b * 37) % 200)
        max_pos = max(max_pos, Int(prior_host[b]) + 1)
        live = max(live, ceildiv(Int(prior_host[b]) + 1, PAGE_SIZE))
    if live > table_width:
        raise Error(label, ": a row outgrows its table")
    # Row b's pages are blocks b * live + p; the block after them is poison.
    var num_blocks = B * live + 1
    var poison = B * live
    var block_elems = 2 * num_layers * PAGE_SIZE * row_elems
    var cache_elems = num_blocks * block_elems
    var lut_narrow = List(length=B * live, fill=UInt32(0))
    var lut_wide = List(length=B * table_width, fill=UInt32(poison))
    for b in range(B):
        for p in range(live):
            lut_narrow[b * live + p] = UInt32(b * live + p)
        for p in range(ceildiv(Int(prior_host[b]) + 1, PAGE_SIZE)):
            lut_wide[b * table_width + p] = UInt32(b * live + p)

    var rng = seed
    var normed_host = List(length=B * e, fill=Float16(0))
    var freqs_host = List(length=max_pos * head_dim, fill=Float16(0))
    var qg_host = List(length=head_dim, fill=Float16(0))
    var kg_host = List(length=head_dim, fill=Float16(0))
    var cache_host = List(length=cache_elems, fill=Float16(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    for k in range(B * e):
        normed_host[k] = _small_f16(rng)
    for k in range(max_pos * head_dim):
        freqs_host[k] = _small_f16(rng)
    for k in range(head_dim):
        qg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        kg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    for k in range(cache_elems):
        cache_host[k] = _small_f16(rng)
    for k in range(block_elems):
        cache_host[poison * block_elems + k] = Float16(64.0)
    _fill_grid(qkv_grid.unsafe_ptr(), e, combined, rng)
    _fill_grid(o_grid.unsafe_ptr(), q_dim, e, rng)
    var roff_host = List(
        length=B + 1, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
    )

    var normed_d = ctx.enqueue_create_buffer[.float16](B * e)
    var freqs_d = ctx.enqueue_create_buffer[.float16](max_pos * head_dim)
    var qg_d = ctx.enqueue_create_buffer[.float16](head_dim)
    var kg_d = ctx.enqueue_create_buffer[.float16](head_dim)
    var qkv_w_d = ctx.enqueue_create_buffer[.uint8](QKV_BYTES)
    var o_w_d = ctx.enqueue_create_buffer[.uint8](O_BYTES)
    var roff_d = ctx.enqueue_create_buffer[.uint32](B + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](B)
    var lut_narrow_d = ctx.enqueue_create_buffer[.uint32](B * live)
    var lut_wide_d = ctx.enqueue_create_buffer[.uint32](B * table_width)
    var kv_ptr_d = ctx.enqueue_create_buffer[.float16](cache_elems)
    var kv_dma_d = ctx.enqueue_create_buffer[.float16](cache_elems)
    var qkv_ptr_d = ctx.enqueue_create_buffer[.float16](B * combined)
    var qkv_dma_d = ctx.enqueue_create_buffer[.float16](B * combined)
    var xq_ptr_d = ctx.enqueue_create_buffer[.float16](B * q_dim)
    var xq_dma_d = ctx.enqueue_create_buffer[.float16](B * q_dim)
    var ho_ptr_d = ctx.enqueue_create_buffer[.float16](B * q_dim)
    var ho_dma_d = ctx.enqueue_create_buffer[.float16](B * q_dim)
    var out_ptr_d = ctx.enqueue_create_buffer[.float16](B * e)
    var out_dma_d = ctx.enqueue_create_buffer[.float16](B * e)
    ctx.enqueue_copy(normed_d, normed_host)
    ctx.enqueue_copy(freqs_d, freqs_host)
    ctx.enqueue_copy(qg_d, qg_host)
    ctx.enqueue_copy(kg_d, kg_host)
    ctx.enqueue_copy(qkv_w_d, qkv_grid)
    ctx.enqueue_copy(o_w_d, o_grid)
    ctx.enqueue_copy(roff_d, roff_host)
    ctx.enqueue_copy(clen_d, prior_host)
    ctx.enqueue_copy(lut_narrow_d, lut_narrow)
    ctx.enqueue_copy(lut_wide_d, lut_wide)
    ctx.enqueue_copy(kv_ptr_d, cache_host)
    ctx.enqueue_copy(kv_dma_d, cache_host)
    ctx.synchronize()

    var normed_p = normed_d.unsafe_ptr().as_unsafe_any_origin()
    var freqs_p = freqs_d.unsafe_ptr().as_unsafe_any_origin()
    var clen_p = clen_d.unsafe_ptr().as_unsafe_any_origin()
    var qg_p = qg_d.unsafe_ptr().as_unsafe_any_origin()
    var kg_p = kg_d.unsafe_ptr().as_unsafe_any_origin()
    var qkv_w_p = qkv_w_d.unsafe_ptr().as_unsafe_any_origin()
    var o_w_p = o_w_d.unsafe_ptr().as_unsafe_any_origin()
    var scale = Float16(1.0)

    attn_mxfp6_decode[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=PAGE_SIZE,
        local_window=0,
        interleaved=False,
        k_eq_v=False,
        cache_is_int8=False,
        dma_kv=True,
    ](
        out_dma_d.unsafe_ptr().as_unsafe_any_origin(),
        qkv_dma_d.unsafe_ptr().as_unsafe_any_origin(),
        xq_dma_d.unsafe_ptr().as_unsafe_any_origin(),
        ho_dma_d.unsafe_ptr().as_unsafe_any_origin(),
        normed_p,
        qkv_w_p,
        o_w_p,
        freqs_p,
        roff_d.unsafe_ptr().as_unsafe_any_origin(),
        clen_p,
        kv_dma_d.unsafe_ptr().as_unsafe_any_origin(),
        lut_wide_d.unsafe_ptr().as_unsafe_any_origin(),
        qg_p,
        kg_p,
        # fp16: kv_scales is never read; the lookup table stands in.
        lut_wide_d.unsafe_ptr()
        .unsafe_bitcast[Float16]()
        .as_unsafe_any_origin(),
        B,
        e,
        B,
        num_layers,
        table_width,
        layer_idx,
        EPS,
        scale,
        ctx,
        UInt32(0),
        n_ranks,
    )
    if slice_rows > 0:
        for s0 in range(0, B, slice_rows):
            var n = min(slice_rows, B - s0)
            var roff_s = List(
                length=n + 1, fill_with=lambda (i: Int) -> UInt32: UInt32(i)
            )
            var roff_s_d = ctx.enqueue_create_buffer[.uint32](n + 1)
            ctx.enqueue_copy(roff_s_d, roff_s)
            ctx.synchronize()
            attn_mxfp6_decode[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=0,
                interleaved=False,
                k_eq_v=False,
                cache_is_int8=False,
            ](
                out_ptr_d.unsafe_ptr()
                .as_unsafe_any_origin()
                .unsafe_offset(s0 * e),
                qkv_ptr_d.unsafe_ptr()
                .as_unsafe_any_origin()
                .unsafe_offset(s0 * combined),
                xq_ptr_d.unsafe_ptr()
                .as_unsafe_any_origin()
                .unsafe_offset(s0 * q_dim),
                ho_ptr_d.unsafe_ptr()
                .as_unsafe_any_origin()
                .unsafe_offset(s0 * q_dim),
                normed_p.unsafe_offset(s0 * e),
                qkv_w_p,
                o_w_p,
                freqs_p,
                roff_s_d.unsafe_ptr().as_unsafe_any_origin(),
                clen_p.unsafe_offset(s0),
                kv_ptr_d.unsafe_ptr().as_unsafe_any_origin(),
                lut_narrow_d.unsafe_ptr()
                .as_unsafe_any_origin()
                .unsafe_offset(s0 * live),
                qg_p,
                kg_p,
                lut_narrow_d.unsafe_ptr()
                .unsafe_bitcast[Float16]()
                .as_unsafe_any_origin(),
                n,
                e,
                n,
                num_layers,
                live,
                layer_idx,
                EPS,
                scale,
                ctx,
            )
            ctx.synchronize()
    ctx.synchronize()

    var out_ptr_host = List(length=B * e, fill=Float16(0))
    var out_dma_host = List(length=B * e, fill=Float16(0))
    var xq_ptr_host = List(length=B * q_dim, fill=Float16(0))
    var xq_dma_host = List(length=B * q_dim, fill=Float16(0))
    var ho_ptr_host = List(length=B * q_dim, fill=Float16(0))
    var ho_dma_host = List(length=B * q_dim, fill=Float16(0))
    var kv_ptr_host = List(length=cache_elems, fill=Float16(0))
    var kv_dma_host = List(length=cache_elems, fill=Float16(0))
    ctx.enqueue_copy(out_dma_host, out_dma_d)
    ctx.enqueue_copy(xq_dma_host, xq_dma_d)
    ctx.enqueue_copy(ho_dma_host, ho_dma_d)
    ctx.enqueue_copy(kv_dma_host, kv_dma_d)
    if slice_rows > 0:
        ctx.enqueue_copy(out_ptr_host, out_ptr_d)
        ctx.enqueue_copy(xq_ptr_host, xq_ptr_d)
        ctx.enqueue_copy(ho_ptr_host, ho_ptr_d)
        ctx.enqueue_copy(kv_ptr_host, kv_ptr_d)
    ctx.synchronize()

    var mismatches = 0
    if slice_rows > 0:
        for k in range(B * e):
            if out_ptr_host[k].to_bits() != out_dma_host[k].to_bits():
                mismatches += 1
        for k in range(B * q_dim):
            if xq_ptr_host[k].to_bits() != xq_dma_host[k].to_bits():
                mismatches += 1
            if ho_ptr_host[k].to_bits() != ho_dma_host[k].to_bits():
                mismatches += 1
        for k in range(cache_elems):
            if kv_ptr_host[k].to_bits() != kv_dma_host[k].to_bits():
                mismatches += 1

    # Fp32 attention over the DMA arm's roped Q and stored cache: row b's
    # query at position prior_b sees keys 0 .. prior_b of its own pages.
    comptime group = n_heads // n_kv_heads
    var k_base = layer_idx * PAGE_SIZE * row_elems
    var v_base = (num_layers + layer_idx) * PAGE_SIZE * row_elems
    var max_rel_err = Float32(0)
    for b in range(B):
        var seen = Int(prior_host[b]) + 1
        var scores = List(length=seen, fill=Float32(0))
        for h in range(n_heads):
            var kv_off = (h // group) * head_dim
            var max_s = Float32(-1.0e30)
            for c in range(seen):
                var page, row = divmod(c, PAGE_SIZE)
                var at = (b * live + page) * block_elems + row * row_elems
                var acc = Float32(0)
                for d in range(head_dim):
                    acc += (
                        xq_dma_host[b * q_dim + h * head_dim + d].cast[
                            .float32
                        ]()
                        * kv_dma_host[at + k_base + kv_off + d].cast[.float32]()
                    )
                scores[c] = acc * scale.cast[.float32]()
                max_s = max(max_s, scores[c])
            var ssum = Float32(0)
            for c in range(seen):
                scores[c] = std_exp(scores[c] - max_s)
                ssum += scores[c]
            for d in range(head_dim):
                var want = Float32(0)
                for c in range(seen):
                    var page, row = divmod(c, PAGE_SIZE)
                    var at = (b * live + page) * block_elems + row * row_elems
                    want += (scores[c] / ssum) * kv_dma_host[
                        at + v_base + kv_off + d
                    ].cast[.float32]()
                var got = ho_dma_host[b * q_dim + h * head_dim + d].cast[
                    .float32
                ]()
                var err = Float32(1.0e30) if got != got else abs(
                    got - want
                ) / max(Float32(1), abs(want))
                max_rel_err = max(max_rel_err, err)
    # fp16 heads, relative to the larger of 1 and the value, since the V
    # projection is not normalized. 4e-3 is about 8 fp16 ulps at 1: with Q and
    # K RMS-normed and a scale of 1, as in Gemma 4, logits reach tens and the
    # body's fp16 softmax weights round more than at `test_fa_ragged_paged`'s
    # 1 / sqrt(head_dim) scale.
    var ok = mismatches == 0 and max_rel_err <= Float32(4.0e-3)
    print(
        "  ",
        label,
        " B=",
        B,
        " table=",
        table_width,
        " ranks=",
        n_ranks,
        " bit_mismatches=",
        mismatches,
        " heads_rel_err=",
        max_rel_err,
        " PASS" if ok else " FAIL",
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = out_ptr_host^
    _ = out_dma_host^
    _ = xq_ptr_host^
    _ = xq_dma_host^
    _ = ho_ptr_host^
    _ = ho_dma_host^
    _ = kv_ptr_host^
    _ = kv_dma_host^
    _ = roff_host^
    _ = lut_narrow^
    _ = lut_wide^
    _ = prior_host^
    return ok


def run_wide_cases(ctx: DeviceContext) raises -> Bool:
    """The DMA-KV steps past the shared caps, which only the unfused chain
    takes whole, and the fused gates that must send them there."""
    # The batched fused gate holds to the decode body's 32 x 1024 table,
    # not the DMA-KV ops' wider one.
    var ok = (
        _fused_decode_table_fits(20, 1024)
        and not _fused_decode_table_fits(20, 2056)
        and _fused_decode_table_fits(1, 32 * 1024)
        and not _fused_decode_table_fits(1, 32 * 1024 + 1)
    )
    print("   fused decode gate caps:", " PASS" if ok else " FAIL")

    # The full DMA-KV caps: 128 decode rows over a 2056-page table, the
    # unfused chain.
    comptime W = _FA_PAGED_DMA_MAX_LUT_PAGES_PER_SEQ
    ok = (
        run_wide_case[e=256, n_heads=4, head_dim=128, n_kv_heads=2](
            ctx,
            String("128-row decode, unfused chain"),
            UInt32(0x5EED0102),
            _FA_PAGED_DMA_MAX_BATCH,
            W,
            2,
            1,
            UInt32(0),
            32,
        )
        and ok
    )
    # 20 rows at ranks: the batched gate's row count, but a table its
    # decode body cannot hold, so the gate must send the step to the
    # chain (the fused launch would abort on the device).
    ok = (
        run_wide_case[e=256, n_heads=4, head_dim=128, n_kv_heads=2](
            ctx,
            String("20-row decode at ranks, gate to the chain"),
            UInt32(0x5EED0103),
            20,
            W,
            2,
            1,
            UInt32(1),
            20,
        )
        and ok
    )
    # One row over a 40000-page table at ranks: the single-row fused
    # launch's decode body cannot hold it either. Pointer mode takes one
    # row through that launch, not the chain, so only the host reference
    # checks it.
    ok = (
        run_wide_case[e=256, n_heads=4, head_dim=128, n_kv_heads=2](
            ctx,
            String("1-row decode at ranks, 40000-page table"),
            UInt32(0x5EED0104),
            1,
            40000,
            2,
            1,
            UInt32(1),
            0,
        )
        and ok
    )
    return ok


comptime NUM_RANKS: Int = 4
comptime _F16Bufs = Array[DeviceBuffer[DType.float16], NUM_RANKS]
comptime _U8Bufs = Array[DeviceBuffer[DType.uint8], NUM_RANKS]
comptime _U32Bufs = Array[DeviceBuffer[DType.uint32], NUM_RANKS]
comptime _F16Ptrs = Array[Pointer[Float16, MutUnsafeAnyOrigin], NUM_RANKS]
comptime _U8Ptrs = Array[Pointer[UInt8, MutUnsafeAnyOrigin], NUM_RANKS]
comptime _U32Ptrs = Array[Pointer[UInt32, MutUnsafeAnyOrigin], NUM_RANKS]


def _tp4_f16_copy(
    ctx: DeviceContext, elems: Int, host: ImmPointer[Float16, _]
) raises -> DeviceBuffer[DType.float16]:
    """One device buffer holding a copy of `host`."""
    var b = ctx.enqueue_create_buffer[.float16](elems)
    ctx.enqueue_copy(b, host)
    return b^


def _tp4_u8_copy(
    ctx: DeviceContext, elems: Int, host: ImmPointer[UInt8, _]
) raises -> DeviceBuffer[DType.uint8]:
    """One device buffer holding a copy of `host`."""
    var b = ctx.enqueue_create_buffer[.uint8](elems)
    ctx.enqueue_copy(b, host)
    return b^


def _tp4_u32_copy(
    ctx: DeviceContext, elems: Int, host: ImmPointer[UInt32, _]
) raises -> DeviceBuffer[DType.uint32]:
    """One device buffer holding a copy of `host`."""
    var b = ctx.enqueue_create_buffer[.uint32](elems)
    ctx.enqueue_copy(b, host)
    return b^


def _tp4_f16_out_bufs(
    dev_ctxs: DeviceContextArray, elems: Int
) raises -> _F16Bufs:
    """One device buffer per rank; the launches write every element."""

    def make_buf(i: Int) raises {imm} -> DeviceBuffer[DType.float16]:
        return dev_ctxs[i].enqueue_create_buffer[.float16](elems)

    var bufs = _F16Bufs(fill_with=make_buf)
    return bufs^


def _tp4_f16_ptrs(mut bufs: _F16Bufs) -> _F16Ptrs:
    var ptrs = _F16Ptrs(
        fill_with=lambda i {ref}: bufs[i].unsafe_ptr().as_unsafe_any_origin()
    )
    return ptrs^


def _tp4_zero_ar_slots(dev_ctxs: DeviceContextArray) raises:
    """Zero every rank's DATA contribution slots, leaving the header (the
    call counter and payload size live there), so one arm cannot read the
    other arm's bytes. A `_launch_per_device` phase: the first call builds
    the shared set, which is a rendezvous every rank enters."""

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def zero[index: Int]() raises {imm dev_ctxs}:
        var set = _qshmem_allreduce_state_for_rank(
            dev_ctxs[index], UInt32(index), UInt32(NUM_RANKS)
        )
        var zeros = List[UInt8](
            length=Int(_AR_DATA_BUF_BYTES - _AR_SLOTS_OFFSET), fill=UInt8(0)
        )
        qshmem_copy(
            dev_ctxs[index],
            set[].data_bufs[index],
            zeros.unsafe_ptr(),
            _AR_DATA_BUF_BYTES - _AR_SLOTS_OFFSET,
            QAIC_COPY_TO_DEVICE,
            offset=_AR_SLOTS_OFFSET,
        )
        # The copy is host-synchronous; the list must outlive it.
        _ = zeros^

    _launch_per_device[NUM_RANKS](zero, dev_ctxs, "zero_ar_slots")


def run_tp4_case[
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
    with_norm: Bool = False,
    batch: Int = 1,
    direct_batch: Bool = False,
](name: String, cache_len: Int, dev_ctxs: DeviceContextArray) raises:
    """The fused decode launch with the collective inside, at `NUM_RANKS`
    ranks -- the single-row launch at `batch == 1`, the Crouton batch launch
    at `batch > 1`: the deferred arm first, then the pointer arm, each
    over zeroed DATA slots and its own per-rank seed, so a wrong slot or
    peer cannot pass. Both modes run the same launch, so every compared
    surface must match bit for bit per rank. With `direct_batch` a third
    arm calls `_attn_mxfp6_batch_fused_deferred` itself, so the check cannot
    pass vacuously if both entry points fell back to the chain: the batch
    launch's output differs from the chain's beyond bit equality."""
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
    var num_layers = 2
    var layer_idx = 1
    var pos = cache_len  # one new decode token per row
    var pages_per_seq = ceildiv(pos + 1, PAGE_SIZE)
    var num_blocks = pages_per_seq * batch_size
    var cache_elems = (
        num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * head_dim
    )
    var max_pos = pos + 1
    var scale = Float16(1.0)
    var seed = UInt32(0x5EED4401)

    # Host data, refilled per rank from that rank's seed. The row-count
    # surfaces scale with `batch_size`: every row carries its own token.
    var normed_host = List(length=batch_size * e, fill=Float16(0))
    var qg_host = List(length=head_dim, fill=Float16(0))
    var kg_host = List(length=head_dim, fill=Float16(0))
    var freqs_host = List(length=max_pos * head_dim, fill=Float16(0))
    var cache_host = List(length=cache_elems, fill=Float16(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    var roff_host = List(length=batch_size + 1, fill=UInt32(0))
    var clen_host = List(length=batch_size, fill=UInt32(0))
    var lut_host = List(length=batch_size * pages_per_seq, fill=UInt32(0))
    var rin_host = List(length=batch_size * e, fill=Float16(0))
    var g1_host = List(length=e, fill=Float16(0))
    var g2_host = List(length=e, fill=Float16(0))
    var ls_host = List(length=1, fill=Float16(0))

    # This rank's inputs, from its own seed: one raising generator per
    # array, refilling its host list from that rank's seed and copying it
    # up. The host lists stay in scope past the synchronize below, so the
    # async copies read live memory.
    def make_normed(
        i: Int,
    ) raises {
        mut normed_host, imm dev_ctxs, imm seed, imm batch_size
    } -> DeviceBuffer[DType.float16]:
        var rng = seed + UInt32(i)
        for k in range(batch_size * e):
            normed_host[k] = _small_f16(rng)
        return _tp4_f16_copy(
            dev_ctxs[i], batch_size * e, normed_host.unsafe_ptr()
        )

    def make_qg(
        i: Int,
    ) raises {mut qg_host, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.float16
    ]:
        var rng = seed + UInt32(i)
        for k in range(head_dim):
            qg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        return _tp4_f16_copy(dev_ctxs[i], head_dim, qg_host.unsafe_ptr())

    def make_kg(
        i: Int,
    ) raises {mut kg_host, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.float16
    ]:
        var rng = seed + UInt32(i)
        for k in range(head_dim):
            kg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        return _tp4_f16_copy(dev_ctxs[i], head_dim, kg_host.unsafe_ptr())

    def make_freqs(
        i: Int,
    ) raises {
        mut freqs_host, imm dev_ctxs, imm seed, imm max_pos
    } -> DeviceBuffer[DType.float16]:
        var rng = seed + UInt32(i)
        for k in range(max_pos * head_dim):
            freqs_host[k] = _small_f16(rng)
        return _tp4_f16_copy(
            dev_ctxs[i], max_pos * head_dim, freqs_host.unsafe_ptr()
        )

    def make_qkvw(
        i: Int,
    ) raises {mut qkv_grid, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.uint8
    ]:
        var rng = seed + UInt32(i)
        _fill_grid(qkv_grid.unsafe_ptr(), e, combined, rng)
        return _tp4_u8_copy(dev_ctxs[i], QKV_BYTES, qkv_grid.unsafe_ptr())

    def make_ow(
        i: Int,
    ) raises {mut o_grid, imm dev_ctxs, imm seed} -> DeviceBuffer[DType.uint8]:
        var rng = seed + UInt32(i)
        _fill_grid(o_grid.unsafe_ptr(), q_dim, e, rng)
        return _tp4_u8_copy(dev_ctxs[i], O_BYTES, o_grid.unsafe_ptr())

    def make_roff(
        i: Int,
    ) raises {mut roff_host, imm dev_ctxs, imm batch_size} -> DeviceBuffer[
        DType.uint32
    ]:
        # One new token per row: row b's tokens are [b, b + 1).
        for b in range(batch_size):
            roff_host[b + 1] = UInt32(b + 1)
        return _tp4_u32_copy(
            dev_ctxs[i], batch_size + 1, roff_host.unsafe_ptr()
        )

    def make_clen(
        i: Int,
    ) raises {
        mut clen_host, imm dev_ctxs, imm batch_size, imm cache_len
    } -> DeviceBuffer[DType.uint32]:
        for b in range(batch_size):
            clen_host[b] = UInt32(cache_len)
        return _tp4_u32_copy(dev_ctxs[i], batch_size, clen_host.unsafe_ptr())

    def make_lut(
        i: Int,
    ) raises {
        mut lut_host, imm dev_ctxs, imm pages_per_seq, imm batch_size
    } -> DeviceBuffer[DType.uint32]:
        # Row b's pages are its own: the identity over every row's entries,
        # so a batched step spans `batch_size * pages_per_seq` blocks.
        for k in range(batch_size * pages_per_seq):
            lut_host[k] = UInt32(k)
        return _tp4_u32_copy(
            dev_ctxs[i], batch_size * pages_per_seq, lut_host.unsafe_ptr()
        )

    def make_rin(
        i: Int,
    ) raises {
        mut rin_host, imm dev_ctxs, imm seed, imm batch_size
    } -> DeviceBuffer[DType.float16]:
        var rng = seed + UInt32(i)
        for k in range(batch_size * e):
            rin_host[k] = _small_f16(rng)
        return _tp4_f16_copy(dev_ctxs[i], batch_size * e, rin_host.unsafe_ptr())

    def make_g1(
        i: Int,
    ) raises {mut g1_host, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.float16
    ]:
        var rng = seed + UInt32(i)
        for k in range(e):
            g1_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        return _tp4_f16_copy(dev_ctxs[i], e, g1_host.unsafe_ptr())

    def make_g2(
        i: Int,
    ) raises {mut g2_host, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.float16
    ]:
        var rng = seed + UInt32(i)
        for k in range(e):
            g2_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        return _tp4_f16_copy(dev_ctxs[i], e, g2_host.unsafe_ptr())

    def make_ls(
        i: Int,
    ) raises {mut ls_host, imm dev_ctxs} -> DeviceBuffer[DType.float16]:
        ls_host[0] = Float16(1.0)
        return _tp4_f16_copy(dev_ctxs[i], 1, ls_host.unsafe_ptr())

    def make_cache(
        i: Int,
    ) raises {
        mut cache_host, imm dev_ctxs, imm seed, imm cache_elems
    } -> DeviceBuffer[DType.float16]:
        var rng = seed + UInt32(i)
        for k in range(cache_elems):
            cache_host[k] = _small_f16(rng)
        return _tp4_f16_copy(dev_ctxs[i], cache_elems, cache_host.unsafe_ptr())

    var normed_bufs = _F16Bufs(fill_with=make_normed)
    var qg_bufs = _F16Bufs(fill_with=make_qg)
    var kg_bufs = _F16Bufs(fill_with=make_kg)
    var freqs_bufs = _F16Bufs(fill_with=make_freqs)
    var qkvw_bufs = _U8Bufs(fill_with=make_qkvw)
    var ow_bufs = _U8Bufs(fill_with=make_ow)
    var roff_bufs = _U32Bufs(fill_with=make_roff)
    var clen_bufs = _U32Bufs(fill_with=make_clen)
    var lut_bufs = _U32Bufs(fill_with=make_lut)
    var rin_bufs = _F16Bufs(fill_with=make_rin)
    var g1_bufs = _F16Bufs(fill_with=make_g1)
    var g2_bufs = _F16Bufs(fill_with=make_g2)
    var ls_bufs = _F16Bufs(fill_with=make_ls)
    # Both arms read the same per-rank cache, so a wrong arm cannot pass.
    var kv_p_bufs = _F16Bufs(fill_with=make_cache)
    var kv_d_bufs = _F16Bufs(fill_with=make_cache)
    for i in range(NUM_RANKS):
        dev_ctxs[i].synchronize()

    # Per-arm outputs; the launches write every element. Every surface
    # carries one row per batch entry, so each buffer scales with
    # `batch_size`.
    var out_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var out_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var qkv_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * combined)
    var qkv_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * combined)
    var xq_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var xq_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var ho_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var ho_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var ro_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var ro_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var fi_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var fi_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)

    var normed_p = _tp4_f16_ptrs(normed_bufs)
    var qg_p = _tp4_f16_ptrs(qg_bufs)
    var kg_p = _tp4_f16_ptrs(kg_bufs)
    var freqs_p = _tp4_f16_ptrs(freqs_bufs)
    var out_p_p = _tp4_f16_ptrs(out_p_bufs)
    var out_d_p = _tp4_f16_ptrs(out_d_bufs)
    var qkv_p_p = _tp4_f16_ptrs(qkv_p_bufs)
    var qkv_d_p = _tp4_f16_ptrs(qkv_d_bufs)
    var xq_p_p = _tp4_f16_ptrs(xq_p_bufs)
    var xq_d_p = _tp4_f16_ptrs(xq_d_bufs)
    var ho_p_p = _tp4_f16_ptrs(ho_p_bufs)
    var ho_d_p = _tp4_f16_ptrs(ho_d_bufs)
    var ro_p_p = _tp4_f16_ptrs(ro_p_bufs)
    var ro_d_p = _tp4_f16_ptrs(ro_d_bufs)
    var fi_p_p = _tp4_f16_ptrs(fi_p_bufs)
    var fi_d_p = _tp4_f16_ptrs(fi_d_bufs)
    var kv_p_p = _tp4_f16_ptrs(kv_p_bufs)
    # var kv_d_p = _tp4_f16_ptrs(kv_d_bufs)
    var rin_p = _tp4_f16_ptrs(rin_bufs)
    var g1_p = _tp4_f16_ptrs(g1_bufs)
    var g2_p = _tp4_f16_ptrs(g2_bufs)
    var ls_p = _tp4_f16_ptrs(ls_bufs)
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

    # Arm 1: the deferred-KV fused launch, over zeroed DATA slots.
    _tp4_zero_ar_slots(dev_ctxs)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_deferred[
        index: Int
    ]() raises {
        imm out_d_p,
        imm qkv_d_p,
        imm xq_d_p,
        imm ho_d_p,
        imm ro_d_p,
        imm fi_d_p,
        imm normed_p,
        imm qkvw_p,
        imm ow_p,
        imm freqs_p,
        imm roff_p,
        imm clen_p,
        imm kv_d_bufs,
        imm lut_p,
        imm qg_p,
        imm kg_p,
        imm rin_p,
        imm g1_p,
        imm g2_p,
        imm ls_p,
        imm dev_ctxs,
        imm batch_size,
        imm pages_per_seq,
        imm cache_elems,
        imm num_layers,
        imm layer_idx,
        imm scale,
    }:
        comptime if with_norm:
            attn_mxfp6_decode_norm[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
                deferred_kv=True,
            ](
                ro_d_p[index],
                fi_d_p[index],
                out_d_p[index],
                qkv_d_p[index],
                xq_d_p[index],
                ho_d_p[index],
                normed_p[index],
                qkvw_p[index],
                ow_p[index],
                freqs_p[index],
                roff_p[index],
                clen_p[index],
                # The cache goes to the kernels unmapped; they map each
                # block they touch.
                DeferredBuffer[DType.float16](
                    unsafe_device_ptr=kv_d_bufs[index].unsafe_ptr(),
                    count=cache_elems,
                ),
                lut_p[index],
                qg_p[index],
                kg_p[index],
                # fp16: kv_scales is never read; the small lookup table
                # stands in.
                lut_p[index].unsafe_bitcast[Float16]().as_unsafe_any_origin(),
                rin_p[index],
                g1_p[index],
                g2_p[index],
                ls_p[index],
                batch_size,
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
                UInt32(index),
                UInt32(NUM_RANKS),
            )
        else:
            attn_mxfp6_decode[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
                deferred_kv=True,
            ](
                out_d_p[index],
                qkv_d_p[index],
                xq_d_p[index],
                ho_d_p[index],
                normed_p[index],
                qkvw_p[index],
                ow_p[index],
                freqs_p[index],
                roff_p[index],
                clen_p[index],
                DeferredBuffer[DType.float16](
                    unsafe_device_ptr=kv_d_bufs[index].unsafe_ptr(),
                    count=cache_elems,
                ),
                lut_p[index],
                qg_p[index],
                kg_p[index],
                lut_p[index].unsafe_bitcast[Float16]().as_unsafe_any_origin(),
                batch_size,
                e,
                batch_size,
                num_layers,
                pages_per_seq,
                layer_idx,
                EPS,
                scale,
                dev_ctxs[index],
                UInt32(index),
                UInt32(NUM_RANKS),
            )

    _launch_per_device[NUM_RANKS](launch_deferred, dev_ctxs, "launch_deferred")
    for i in range(NUM_RANKS):
        dev_ctxs[i].synchronize()

    # Arm 2: the pointer-mode fused launch, over zeroed DATA slots.
    _tp4_zero_ar_slots(dev_ctxs)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_pointer[
        index: Int
    ]() raises {
        imm out_p_p,
        imm qkv_p_p,
        imm xq_p_p,
        imm ho_p_p,
        imm ro_p_p,
        imm fi_p_p,
        imm normed_p,
        imm qkvw_p,
        imm ow_p,
        imm freqs_p,
        imm roff_p,
        imm clen_p,
        imm kv_p_p,
        imm lut_p,
        imm qg_p,
        imm kg_p,
        imm rin_p,
        imm g1_p,
        imm g2_p,
        imm ls_p,
        imm dev_ctxs,
        imm batch_size,
        imm pages_per_seq,
        imm num_layers,
        imm layer_idx,
        imm scale,
    }:
        comptime if with_norm:
            attn_mxfp6_decode_norm[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
            ](
                ro_p_p[index],
                fi_p_p[index],
                out_p_p[index],
                qkv_p_p[index],
                xq_p_p[index],
                ho_p_p[index],
                normed_p[index],
                qkvw_p[index],
                ow_p[index],
                freqs_p[index],
                roff_p[index],
                clen_p[index],
                kv_p_p[index],
                lut_p[index],
                qg_p[index],
                kg_p[index],
                lut_p[index].unsafe_bitcast[Float16]().as_unsafe_any_origin(),
                rin_p[index],
                g1_p[index],
                g2_p[index],
                ls_p[index],
                batch_size,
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
                UInt32(index),
                UInt32(NUM_RANKS),
            )
        else:
            attn_mxfp6_decode[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
            ](
                out_p_p[index],
                qkv_p_p[index],
                xq_p_p[index],
                ho_p_p[index],
                normed_p[index],
                qkvw_p[index],
                ow_p[index],
                freqs_p[index],
                roff_p[index],
                clen_p[index],
                kv_p_p[index],
                lut_p[index],
                qg_p[index],
                kg_p[index],
                lut_p[index].unsafe_bitcast[Float16]().as_unsafe_any_origin(),
                batch_size,
                e,
                batch_size,
                num_layers,
                pages_per_seq,
                layer_idx,
                EPS,
                scale,
                dev_ctxs[index],
                UInt32(index),
                UInt32(NUM_RANKS),
            )

    _launch_per_device[NUM_RANKS](launch_pointer, dev_ctxs, "launch_pointer")
    for i in range(NUM_RANKS):
        dev_ctxs[i].synchronize()

    # Arm 3, `direct_batch` only: the deferred batch launch called directly,
    # bypassing the entry point's dispatch. The chain the entry point would
    # fall back to computes a different reduction order, so this arm's
    # output matching the pointer arm's bit for bit proves the batch launch
    # really ran -- for the direct call here and, shared with arms 1 and 2,
    # for the gate the entry points apply. The buffers are tiny and ride
    # along for every case; only `direct_batch` launches them.
    var out_x_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var qkv_x_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * combined)
    var xq_x_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var ho_x_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var out_x_p = _tp4_f16_ptrs(out_x_bufs)
    var qkv_x_p = _tp4_f16_ptrs(qkv_x_bufs)
    var xq_x_p = _tp4_f16_ptrs(xq_x_bufs)
    var ho_x_p = _tp4_f16_ptrs(ho_x_bufs)
    comptime if direct_batch:
        _tp4_zero_ar_slots(dev_ctxs)

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_direct[
            index: Int
        ]() raises {
            imm out_x_p,
            imm qkv_x_p,
            imm xq_x_p,
            imm ho_x_p,
            imm normed_p,
            imm qkvw_p,
            imm ow_p,
            imm freqs_p,
            imm roff_p,
            imm clen_p,
            imm kv_d_bufs,
            imm lut_p,
            imm qg_p,
            imm kg_p,
            imm dev_ctxs,
            imm batch_size,
            imm pages_per_seq,
            imm cache_elems,
            imm num_layers,
            imm layer_idx,
            imm scale,
        }:
            _attn_mxfp6_batch_fused_deferred[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
                with_norm=with_norm,
            ](
                out_x_p[index],
                qkv_x_p[index],
                xq_x_p[index],
                ho_x_p[index],
                normed_p[index],
                qkvw_p[index],
                ow_p[index],
                freqs_p[index],
                roff_p[index],
                clen_p[index],
                # The cache goes to the kernel unmapped; it maps each block
                # it touches.
                DeferredBuffer[DType.float16](
                    unsafe_device_ptr=kv_d_bufs[index].unsafe_ptr(),
                    count=cache_elems,
                ),
                lut_p[index],
                qg_p[index],
                kg_p[index],
                # fp16: kv_scales is never read; the small lookup table
                # stands in.
                lut_p[index].unsafe_bitcast[Float16]().as_unsafe_any_origin(),
                batch_size,
                e,
                batch_size,
                num_layers,
                pages_per_seq,
                layer_idx,
                EPS,
                scale,
                UInt32(index),
                UInt32(NUM_RANKS),
                # The norm slots are placeholders: `direct_batch` runs on
                # the non-norm cases, which never touch them.
                out_x_p[index],
                out_x_p[index],
                out_x_p[index],
                out_x_p[index],
                out_x_p[index],
                out_x_p[index],
                Float32(0),
                Float32(0),
                normed_p[index],
                qg_p[index],
                Float32(0),
                dev_ctxs[index],
            )

        _launch_per_device[NUM_RANKS](launch_direct, dev_ctxs, "launch_direct")
        for i in range(NUM_RANKS):
            dev_ctxs[i].synchronize()

    var out_elems = batch_size * e
    var got_p = List(length=out_elems, fill=Float16(0))
    var got_d = List(length=out_elems, fill=Float16(0))
    var got_x = List(length=out_elems, fill=Float16(0))
    var mid_p = List(length=batch_size * combined, fill=Float16(0))
    var mid_d = List(length=batch_size * combined, fill=Float16(0))
    var kv_p = List(length=cache_elems, fill=Float16(0))
    var kv_d = List(length=cache_elems, fill=Float16(0))
    for i in range(NUM_RANKS):
        dev_ctxs[i].enqueue_copy(got_p, out_p_bufs[i])
        dev_ctxs[i].enqueue_copy(got_d, out_d_bufs[i])
        dev_ctxs[i].synchronize()
        var bad_out = _bitdiff16(
            got_p.unsafe_ptr(), got_d.unsafe_ptr(), out_elems
        )
        comptime if direct_batch:
            dev_ctxs[i].enqueue_copy(got_x, out_x_bufs[i])
            dev_ctxs[i].synchronize()
            # The direct arm's mismatches ride the same count: the batch
            # launch and the entry points' dispatch share one gate.
            bad_out += _bitdiff16(
                got_p.unsafe_ptr(), got_x.unsafe_ptr(), out_elems
            )
        # A batched case runs the same Crouton batch launch in both modes
        # (pointer over the launch-mapped cache, deferred over the
        # `DeferredBuffer`), so every surface must match bit for bit.
        comptime if with_norm:
            dev_ctxs[i].enqueue_copy(mid_p, ro_p_bufs[i])
            dev_ctxs[i].enqueue_copy(mid_d, ro_d_bufs[i])
            dev_ctxs[i].synchronize()
            var bad_ro = _bitdiff16(
                mid_p.unsafe_ptr(), mid_d.unsafe_ptr(), out_elems
            )
            dev_ctxs[i].enqueue_copy(mid_p, fi_p_bufs[i])
            dev_ctxs[i].enqueue_copy(mid_d, fi_d_bufs[i])
            dev_ctxs[i].synchronize()
            var bad_fi = _bitdiff16(
                mid_p.unsafe_ptr(), mid_d.unsafe_ptr(), out_elems
            )
            if bad_out + bad_ro + bad_fi != 0:
                raise Error(
                    name,
                    " rank ",
                    i,
                    ": deferred differs from pointer: out=",
                    bad_out,
                    " residual_out=",
                    bad_ro,
                    " ffn_in=",
                    bad_fi,
                )
        else:
            dev_ctxs[i].enqueue_copy(kv_p, kv_p_bufs[i])
            dev_ctxs[i].enqueue_copy(kv_d, kv_d_bufs[i])
            dev_ctxs[i].synchronize()
            var bad_kv = _bitdiff16(
                kv_p.unsafe_ptr(), kv_d.unsafe_ptr(), cache_elems
            )
            dev_ctxs[i].enqueue_copy(mid_p, qkv_p_bufs[i])
            dev_ctxs[i].enqueue_copy(mid_d, qkv_d_bufs[i])
            dev_ctxs[i].synchronize()
            var bad_qkv = _bitdiff16(
                mid_p.unsafe_ptr(),
                mid_d.unsafe_ptr(),
                batch_size * combined,
            )
            dev_ctxs[i].enqueue_copy(mid_p, xq_p_bufs[i])
            dev_ctxs[i].enqueue_copy(mid_d, xq_d_bufs[i])
            dev_ctxs[i].synchronize()
            var bad_xq = _bitdiff16(
                mid_p.unsafe_ptr(), mid_d.unsafe_ptr(), batch_size * q_dim
            )
            dev_ctxs[i].enqueue_copy(mid_p, ho_p_bufs[i])
            dev_ctxs[i].enqueue_copy(mid_d, ho_d_bufs[i])
            dev_ctxs[i].synchronize()
            var bad_ho = _bitdiff16(
                mid_p.unsafe_ptr(), mid_d.unsafe_ptr(), batch_size * q_dim
            )
            if bad_out + bad_kv + bad_qkv + bad_xq + bad_ho != 0:
                raise Error(
                    name,
                    " rank ",
                    i,
                    ": deferred differs from pointer: out=",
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
    _ = rin_host^
    _ = g1_host^
    _ = g2_host^
    _ = ls_host^
    # The launches read these through raw pointers, so nothing above holds
    # them and Mojo would otherwise free them at their last named use.
    _ = normed_bufs^
    _ = qg_bufs^
    _ = kg_bufs^
    _ = freqs_bufs^
    _ = qkvw_bufs^
    _ = ow_bufs^
    _ = roff_bufs^
    _ = clen_bufs^
    _ = lut_bufs^
    _ = rin_bufs^
    _ = g1_bufs^
    _ = g2_bufs^
    _ = ls_bufs^
    _ = out_p_bufs^
    _ = out_d_bufs^
    _ = out_x_bufs^
    _ = qkv_p_bufs^
    _ = qkv_d_bufs^
    _ = qkv_x_bufs^
    _ = xq_p_bufs^
    _ = xq_d_bufs^
    _ = xq_x_bufs^
    _ = ho_p_bufs^
    _ = ho_d_bufs^
    _ = ho_x_bufs^
    _ = ro_p_bufs^
    _ = ro_d_bufs^
    _ = fi_p_bufs^
    _ = fi_d_bufs^
    _ = kv_p_bufs^
    _ = kv_d_bufs^


def _fill_live_slice(
    base: UInt32,
    j: Int,
    kv: Int,
    elems: Int,
    dst: MutPointer[Float16, _],
):
    """Fills live page `j`'s K-or-V layer slice from its own seed, so the
    small pool's contiguous blocks and the large pool's scattered ones hold
    the same bytes without sharing host state between the two builders."""
    var rng = base + UInt32(0x9E3779B9) * UInt32(2 * j + kv)
    for k in range(elems):
        dst.unsafe_offset(k)[] = _small_f16(rng)


def run_tp4_batch_large_case[
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
    batch: Int,
](name: String, cache_len: Int, dev_ctxs: DeviceContextArray) raises:
    """The Crouton batch launch over a pool larger than one launch can map,
    at `NUM_RANKS` ranks: the live pages sit scattered through the LAST
    blocks of a pool past the 2^31-element mark, no two consecutive, so
    every page is its own `KVPageMap` run and every store maps its own
    block; with more live pages than the page map holds slots, the walk
    also evicts. Only the deferred mode can run that pool, so the pointer
    arm runs the SAME live data over a small contiguous pool; both arms
    take the same batch launch, so the outputs and the stored KV slices of
    every live page must match bit for bit per rank."""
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
    var num_layers = 2
    var layer_idx = 1
    var pages_per_seq = ceildiv(cache_len + 1, PAGE_SIZE)
    var live_pages = batch_size * pages_per_seq
    var layer_stride = PAGE_SIZE * n_kv_heads * head_dim
    var block_elems = 2 * num_layers * layer_stride
    # The deferred pool: enough blocks that it passes what one launch can
    # map, and laid out so the lowest live block starts past the 2^31-
    # element mark, where a 32-bit element offset cannot name it.
    comptime LARGE_BLOCKS: Int = 16416
    var small_blocks = live_pages
    var large_elems = LARGE_BLOCKS * block_elems
    var small_elems = small_blocks * block_elems
    var lowest_live_block = LARGE_BLOCKS - 2 * live_pages + 1
    if lowest_live_block * block_elems < (1 << 31):
        raise Error(
            name,
            ": the lowest live block starts at element ",
            lowest_live_block * block_elems,
            ", short of the 2^31-element mark",
        )
    var max_pos = cache_len + 1
    var scale = Float16(1.0)
    var seed = UInt32(0x5EEDB404)

    # Host data, refilled per rank from that rank's seed.
    var normed_host = List(length=batch_size * e, fill=Float16(0))
    var qg_host = List(length=head_dim, fill=Float16(0))
    var kg_host = List(length=head_dim, fill=Float16(0))
    var freqs_host = List(length=max_pos * head_dim, fill=Float16(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    var roff_host = List(length=batch_size + 1, fill=UInt32(0))
    var clen_host = List(length=batch_size, fill=UInt32(0))
    var lut_small_host = List(length=live_pages, fill=UInt32(0))
    var lut_large_host = List(length=live_pages, fill=UInt32(0))
    var small_fill = List(length=small_elems, fill=Float16(0))

    def make_normed(
        i: Int,
    ) raises {
        mut normed_host, imm dev_ctxs, imm seed, imm batch_size
    } -> DeviceBuffer[DType.float16]:
        var rng = seed + UInt32(i)
        for k in range(batch_size * e):
            normed_host[k] = _small_f16(rng)
        return _tp4_f16_copy(
            dev_ctxs[i], batch_size * e, normed_host.unsafe_ptr()
        )

    def make_qg(
        i: Int,
    ) raises {mut qg_host, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.float16
    ]:
        var rng = seed + UInt32(i)
        for k in range(head_dim):
            qg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        return _tp4_f16_copy(dev_ctxs[i], head_dim, qg_host.unsafe_ptr())

    def make_kg(
        i: Int,
    ) raises {mut kg_host, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.float16
    ]:
        var rng = seed + UInt32(i)
        for k in range(head_dim):
            kg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        return _tp4_f16_copy(dev_ctxs[i], head_dim, kg_host.unsafe_ptr())

    def make_freqs(
        i: Int,
    ) raises {
        mut freqs_host, imm dev_ctxs, imm seed, imm max_pos
    } -> DeviceBuffer[DType.float16]:
        var rng = seed + UInt32(i)
        for k in range(max_pos * head_dim):
            freqs_host[k] = _small_f16(rng)
        return _tp4_f16_copy(
            dev_ctxs[i], max_pos * head_dim, freqs_host.unsafe_ptr()
        )

    def make_qkvw(
        i: Int,
    ) raises {mut qkv_grid, imm dev_ctxs, imm seed} -> DeviceBuffer[
        DType.uint8
    ]:
        var rng = seed + UInt32(i)
        _fill_grid(qkv_grid.unsafe_ptr(), e, combined, rng)
        return _tp4_u8_copy(dev_ctxs[i], QKV_BYTES, qkv_grid.unsafe_ptr())

    def make_ow(
        i: Int,
    ) raises {mut o_grid, imm dev_ctxs, imm seed} -> DeviceBuffer[DType.uint8]:
        var rng = seed + UInt32(i)
        _fill_grid(o_grid.unsafe_ptr(), q_dim, e, rng)
        return _tp4_u8_copy(dev_ctxs[i], O_BYTES, o_grid.unsafe_ptr())

    def make_roff(
        i: Int,
    ) raises {mut roff_host, imm dev_ctxs, imm batch_size} -> DeviceBuffer[
        DType.uint32
    ]:
        for b in range(batch_size):
            roff_host[b + 1] = UInt32(b + 1)
        return _tp4_u32_copy(
            dev_ctxs[i], batch_size + 1, roff_host.unsafe_ptr()
        )

    def make_clen(
        i: Int,
    ) raises {
        mut clen_host, imm dev_ctxs, imm batch_size, imm cache_len
    } -> DeviceBuffer[DType.uint32]:
        for b in range(batch_size):
            clen_host[b] = UInt32(cache_len)
        return _tp4_u32_copy(dev_ctxs[i], batch_size, clen_host.unsafe_ptr())

    def make_lut_small(
        i: Int,
    ) raises {mut lut_small_host, imm dev_ctxs, imm live_pages} -> DeviceBuffer[
        DType.uint32
    ]:
        for k in range(live_pages):
            lut_small_host[k] = UInt32(k)
        return _tp4_u32_copy(
            dev_ctxs[i], live_pages, lut_small_host.unsafe_ptr()
        )

    def make_lut_large(
        i: Int,
    ) raises {
        mut lut_large_host,
        imm dev_ctxs,
        imm live_pages,
    } -> DeviceBuffer[DType.uint32]:
        # Scattered: page j of the batch lives in block
        # `LARGE_BLOCKS - 1 - 2 * j`, so no two consecutive pages of any
        # row (or of the whole batch) share a run, and every live block
        # starts past 2^31 elements.
        for j in range(live_pages):
            lut_large_host[j] = UInt32(LARGE_BLOCKS - 1 - 2 * j)
        return _tp4_u32_copy(
            dev_ctxs[i], live_pages, lut_large_host.unsafe_ptr()
        )

    def make_kv_small(
        i: Int,
    ) raises {
        mut small_fill,
        imm dev_ctxs,
        imm seed,
        imm small_elems,
        imm block_elems,
        imm layer_stride,
        imm num_layers,
        imm layer_idx,
        imm live_pages,
    } -> DeviceBuffer[DType.float16]:
        var rng = seed + UInt32(i)
        for k in range(small_elems):
            small_fill[k] = _small_f16(rng)
        var buf = _tp4_f16_copy(
            dev_ctxs[i], small_elems, small_fill.unsafe_ptr()
        )
        # The live layer slices carry the same bytes in both pools, refilled
        # from the same per-(rank, page, slot) seed.
        var slice_host = List(length=layer_stride, fill=Float16(0))
        for j in range(live_pages):
            for kv in range(2):
                _fill_live_slice(
                    seed + UInt32(i),
                    j,
                    kv,
                    layer_stride,
                    slice_host.unsafe_ptr(),
                )
                var off = (
                    j * block_elems
                    + kv * num_layers * layer_stride
                    + layer_idx * layer_stride
                )
                var view = buf.create_sub_buffer[DType.float16](
                    off, layer_stride
                )
                dev_ctxs[i].enqueue_copy(view, slice_host)
        # The slice's last use is an async copy; keep it alive past the loop.
        _ = slice_host^
        return buf^

    def make_kv_large(
        i: Int,
    ) raises {
        imm dev_ctxs,
        imm seed,
        imm large_elems,
        imm block_elems,
        imm layer_stride,
        imm num_layers,
        imm layer_idx,
        imm live_pages,
    } -> DeviceBuffer[DType.float16]:
        # The pool itself stays unwritten everywhere else: nothing reads
        # past the live pages' layer slices.
        var buf = dev_ctxs[i].enqueue_create_buffer[.float16](large_elems)
        var slice_host = List(length=layer_stride, fill=Float16(0))
        for j in range(live_pages):
            var block = LARGE_BLOCKS - 1 - 2 * j
            for kv in range(2):
                _fill_live_slice(
                    seed + UInt32(i),
                    j,
                    kv,
                    layer_stride,
                    slice_host.unsafe_ptr(),
                )
                var off = (
                    block * block_elems
                    + kv * num_layers * layer_stride
                    + layer_idx * layer_stride
                )
                var view = buf.create_sub_buffer[DType.float16](
                    off, layer_stride
                )
                dev_ctxs[i].enqueue_copy(view, slice_host)
        # The slice's last use is an async copy; keep it alive past the loop.
        _ = slice_host^
        return buf^

    var normed_bufs = _F16Bufs(fill_with=make_normed)
    var qg_bufs = _F16Bufs(fill_with=make_qg)
    var kg_bufs = _F16Bufs(fill_with=make_kg)
    var freqs_bufs = _F16Bufs(fill_with=make_freqs)
    var qkvw_bufs = _U8Bufs(fill_with=make_qkvw)
    var ow_bufs = _U8Bufs(fill_with=make_ow)
    var roff_bufs = _U32Bufs(fill_with=make_roff)
    var clen_bufs = _U32Bufs(fill_with=make_clen)
    var lut_small_bufs = _U32Bufs(fill_with=make_lut_small)
    var lut_large_bufs = _U32Bufs(fill_with=make_lut_large)
    # The pointer arm's small pool and the deferred arm's large one hold
    # the same live bytes, at different blocks.
    var kv_p_bufs = _F16Bufs(fill_with=make_kv_small)
    var kv_d_bufs = _F16Bufs(fill_with=make_kv_large)
    for i in range(NUM_RANKS):
        dev_ctxs[i].synchronize()

    var out_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var out_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * e)
    var qkv_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * combined)
    var qkv_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * combined)
    var xq_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var xq_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var ho_p_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)
    var ho_d_bufs = _tp4_f16_out_bufs(dev_ctxs, batch_size * q_dim)

    var normed_p = _tp4_f16_ptrs(normed_bufs)
    var qg_p = _tp4_f16_ptrs(qg_bufs)
    var kg_p = _tp4_f16_ptrs(kg_bufs)
    var freqs_p = _tp4_f16_ptrs(freqs_bufs)
    var out_p_p = _tp4_f16_ptrs(out_p_bufs)
    var out_d_p = _tp4_f16_ptrs(out_d_bufs)
    var qkv_p_p = _tp4_f16_ptrs(qkv_p_bufs)
    var qkv_d_p = _tp4_f16_ptrs(qkv_d_bufs)
    var xq_p_p = _tp4_f16_ptrs(xq_p_bufs)
    var xq_d_p = _tp4_f16_ptrs(xq_d_bufs)
    var ho_p_p = _tp4_f16_ptrs(ho_p_bufs)
    var ho_d_p = _tp4_f16_ptrs(ho_d_bufs)
    var kv_p_p = _tp4_f16_ptrs(kv_p_bufs)
    # var kv_d_p = _tp4_f16_ptrs(kv_d_bufs)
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
    var lut_small_p = _U32Ptrs(
        fill_with=lambda i {ref}: lut_small_bufs[i]
        .unsafe_ptr()
        .as_unsafe_any_origin()
    )
    var lut_large_p = _U32Ptrs(
        fill_with=lambda i {ref}: lut_large_bufs[i]
        .unsafe_ptr()
        .as_unsafe_any_origin()
    )

    # Arm 1: the deferred-KV batch launch over the large scattered pool.
    _tp4_zero_ar_slots(dev_ctxs)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_deferred[
        index: Int
    ]() raises {
        imm out_d_p,
        imm qkv_d_p,
        imm xq_d_p,
        imm ho_d_p,
        imm normed_p,
        imm qkvw_p,
        imm ow_p,
        imm freqs_p,
        imm roff_p,
        imm clen_p,
        imm kv_d_bufs,
        imm lut_large_p,
        imm qg_p,
        imm kg_p,
        imm dev_ctxs,
        imm batch_size,
        imm pages_per_seq,
        imm large_elems,
        imm num_layers,
        imm layer_idx,
        imm scale,
    }:
        attn_mxfp6_decode[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            interleaved=False,
            k_eq_v=k_eq_v,
            cache_is_int8=False,
            deferred_kv=True,
        ](
            out_d_p[index],
            qkv_d_p[index],
            xq_d_p[index],
            ho_d_p[index],
            normed_p[index],
            qkvw_p[index],
            ow_p[index],
            freqs_p[index],
            roff_p[index],
            clen_p[index],
            # The cache goes to the kernels unmapped; they map each block
            # they touch.
            DeferredBuffer[DType.float16](
                unsafe_device_ptr=kv_d_bufs[index].unsafe_ptr(),
                count=large_elems,
            ),
            lut_large_p[index],
            qg_p[index],
            kg_p[index],
            lut_large_p[index].unsafe_bitcast[Float16]().as_unsafe_any_origin(),
            batch_size,
            e,
            batch_size,
            num_layers,
            pages_per_seq,
            layer_idx,
            EPS,
            scale,
            dev_ctxs[index],
            UInt32(index),
            UInt32(NUM_RANKS),
        )

    _launch_per_device[NUM_RANKS](launch_deferred, dev_ctxs, "launch_deferred")
    for i in range(NUM_RANKS):
        dev_ctxs[i].synchronize()

    # Arm 2: the pointer-mode batch launch over the small contiguous pool,
    # holding the same live bytes.
    _tp4_zero_ar_slots(dev_ctxs)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_pointer[
        index: Int
    ]() raises {
        imm out_p_p,
        imm qkv_p_p,
        imm xq_p_p,
        imm ho_p_p,
        imm normed_p,
        imm qkvw_p,
        imm ow_p,
        imm freqs_p,
        imm roff_p,
        imm clen_p,
        imm kv_p_p,
        imm lut_small_p,
        imm qg_p,
        imm kg_p,
        imm dev_ctxs,
        imm batch_size,
        imm pages_per_seq,
        imm num_layers,
        imm layer_idx,
        imm scale,
    }:
        attn_mxfp6_decode[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            interleaved=False,
            k_eq_v=k_eq_v,
            cache_is_int8=False,
        ](
            out_p_p[index],
            qkv_p_p[index],
            xq_p_p[index],
            ho_p_p[index],
            normed_p[index],
            qkvw_p[index],
            ow_p[index],
            freqs_p[index],
            roff_p[index],
            clen_p[index],
            kv_p_p[index],
            lut_small_p[index],
            qg_p[index],
            kg_p[index],
            lut_small_p[index].unsafe_bitcast[Float16]().as_unsafe_any_origin(),
            batch_size,
            e,
            batch_size,
            num_layers,
            pages_per_seq,
            layer_idx,
            EPS,
            scale,
            dev_ctxs[index],
            UInt32(index),
            UInt32(NUM_RANKS),
        )

    _launch_per_device[NUM_RANKS](launch_pointer, dev_ctxs, "launch_pointer")
    for i in range(NUM_RANKS):
        dev_ctxs[i].synchronize()

    # Compare: the outputs bit for bit, then every live page's stored layer
    # slices, gathered from the small pool's contiguous blocks and the
    # large pool's scattered ones.
    var out_elems = batch_size * e
    var got_p = List(length=out_elems, fill=Float16(0))
    var got_d = List(length=out_elems, fill=Float16(0))
    var sl_p = List(length=layer_stride, fill=Float16(0))
    var sl_d = List(length=layer_stride, fill=Float16(0))
    for i in range(NUM_RANKS):
        dev_ctxs[i].enqueue_copy(got_p, out_p_bufs[i])
        dev_ctxs[i].enqueue_copy(got_d, out_d_bufs[i])
        dev_ctxs[i].synchronize()
        var bad = _bitdiff16(got_p.unsafe_ptr(), got_d.unsafe_ptr(), out_elems)
        for j in range(live_pages):
            for kv in range(2):
                var in_block_off = (
                    kv * num_layers * layer_stride + layer_idx * layer_stride
                )
                var view_p = kv_p_bufs[i].create_sub_buffer[DType.float16](
                    j * block_elems + in_block_off, layer_stride
                )
                var block = LARGE_BLOCKS - 1 - 2 * j
                var view_d = kv_d_bufs[i].create_sub_buffer[DType.float16](
                    block * block_elems + in_block_off, layer_stride
                )
                dev_ctxs[i].enqueue_copy(sl_p, view_p)
                dev_ctxs[i].enqueue_copy(sl_d, view_d)
                dev_ctxs[i].synchronize()
                bad += _bitdiff16(
                    sl_p.unsafe_ptr(), sl_d.unsafe_ptr(), layer_stride
                )
        if bad != 0:
            raise Error(
                name,
                " rank ",
                i,
                ": deferred differs from pointer: mismatches=",
                bad,
            )
    print(
        "PASS",
        name,
        " (pool ",
        large_elems * 2 // (1024 * 1024),
        " MiB, live blocks at ",
        Int(lut_large_host[live_pages - 1]),
        "..",
        Int(lut_large_host[0]),
        ")",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = normed_host^
    _ = qg_host^
    _ = kg_host^
    _ = freqs_host^
    _ = qkv_grid^
    _ = o_grid^
    _ = roff_host^
    _ = clen_host^
    _ = lut_small_host^
    _ = lut_large_host^
    _ = small_fill^
    # The launches read these through raw pointers, so nothing above holds
    # them and Mojo would otherwise free them at their last named use.
    _ = normed_bufs^
    _ = qg_bufs^
    _ = kg_bufs^
    _ = freqs_bufs^
    _ = qkvw_bufs^
    _ = ow_bufs^
    _ = roff_bufs^
    _ = clen_bufs^
    _ = lut_small_bufs^
    _ = lut_large_bufs^
    _ = out_p_bufs^
    _ = out_d_bufs^
    _ = qkv_p_bufs^
    _ = qkv_d_bufs^
    _ = xq_p_bufs^
    _ = xq_d_bufs^
    _ = ho_p_bufs^
    _ = ho_d_bufs^
    _ = kv_p_bufs^
    _ = kv_d_bufs^


def _bitdiff16(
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


def main() raises:
    var tp4 = getenv("DRAGONFLY_DEFERRED_TP4").strip().lower()
    if tp4:
        # The four-rank case: the fused decode launch with the collective
        # inside, deferred vs pointer on the same ranks.
        if not qshmem_test_has_devices(
            "test_fused_attn_mxfp6_deferred_tp4", NUM_RANKS
        ):
            print("\nALL CASES PASS")
            return
        var dev_ctxs = DeviceContextArray[
            NUM_RANKS, default_qaic_accelerator()
        ](
            DeviceContext.qaic(0),
            DeviceContext.qaic(1),
            DeviceContext.qaic(2),
            DeviceContext.qaic(3),
        )
        if tp4 == "attn":
            run_tp4_case[256, 4, 128, 2, False, 1024](
                "attn_fused_tp4", 128, dev_ctxs
            )
        elif tp4 == "attn_norm":
            run_tp4_case[256, 4, 128, 2, False, 1024, True](
                "attn_norm_fused_tp4", 128, dev_ctxs
            )
        elif tp4 == "attn_b2":
            run_tp4_case[256, 4, 128, 2, False, 1024, False, 2](
                "attn_fused_tp4_b2", 128, dev_ctxs
            )
        elif tp4 == "attn_norm_b2":
            run_tp4_case[256, 4, 128, 2, False, 1024, True, 2](
                "attn_norm_fused_tp4_b2", 128, dev_ctxs
            )
        elif tp4 == "attn_b4":
            run_tp4_case[256, 4, 128, 2, False, 1024, False, 4, True](
                "attn_fused_tp4_b4", 128, dev_ctxs
            )
        elif tp4 == "attn_norm_b4":
            run_tp4_case[256, 4, 128, 2, False, 1024, True, 4](
                "attn_norm_fused_tp4_b4", 128, dev_ctxs
            )
        elif tp4 == "attn_b4_keqv":
            run_tp4_case[256, 4, 128, 2, True, 0, False, 4](
                "attn_fused_tp4_b4_keqv", 128, dev_ctxs
            )
        elif tp4 == "attn_norm_b4_keqv":
            run_tp4_case[256, 4, 128, 2, True, 0, True, 4](
                "attn_norm_fused_tp4_b4_keqv", 128, dev_ctxs
            )
        elif tp4 == "attn_b4_large":
            # Three pages per row: the 12 live pages exceed the page map's
            # 8 slots, so the walk evicts, and every live block still
            # starts past 2^31 elements.
            run_tp4_batch_large_case[256, 4, 128, 2, False, 1024, 4](
                "attn_fused_tp4_b4_large", 256, dev_ctxs
            )
        else:
            raise Error("unknown DRAGONFLY_DEFERRED_TP4 case: ", tp4)
        print("\nALL CASES PASS")
        return
    print("== test_fused_attn_mxfp6_deferred: deferred vs pointer ==")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        # Single-token decode, the one fused launch: sliding layer at a
        # nonzero layer index, so the deferred base holds a real in-block
        # offset.
        var ok = run_case[
            e=256,
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](
            ctx,
            String("decode sliding, fused launch"),
            UInt32(0x5EED0001),
            1,
            1,
            128,
            2,
            1,
        )
        all_ok = all_ok and ok

        # Single-token decode on a full layer (V reuses K), the fused launch.
        ok = run_case[
            e=256,
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=True,
            local_window=0,
        ](
            ctx,
            String("decode full k_eq_v, fused launch"),
            UInt32(0x5EED0002),
            1,
            1,
            200,
            1,
            0,
        )
        all_ok = all_ok and ok

        # A prefill chunk: the unfused chain (GEMM + RoPE store + prefill
        # attention + GEMM), sliding layer.
        ok = run_case[
            e=256,
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](
            ctx,
            String("prefill chunk, unfused chain"),
            UInt32(0x5EED0003),
            1,
            96,
            0,
            2,
            1,
        )
        all_ok = all_ok and ok

        # A 2-row batched decode step: the unfused chain again, two rows of
        # one token each over a shared pool.
        ok = run_case[
            e=256,
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=True,
            local_window=0,
        ](
            ctx,
            String("batched decode, unfused chain"),
            UInt32(0x5EED0004),
            2,
            1,
            64,
            2,
            1,
        )
        all_ok = all_ok and ok

        # A scattered page table over four blocks per sequence, the fused
        # launch: no two consecutive pages share a run, so the deferred
        # read maps a run past the first `KVPageMap` run.
        ok = run_case[
            e=256,
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
            scatter_lut=True,
        ](
            ctx,
            String("decode scattered pages, fused launch"),
            UInt32(0x5EED0005),
            1,
            1,
            400,
            2,
            1,
        )
        all_ok = all_ok and ok

        comptime if is_aic200():
            all_ok = run_wide_cases(ctx) and all_ok
    if not all_ok:
        print("FAIL")
        exit(1)
    print("PASS")
