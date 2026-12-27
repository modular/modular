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

# Correctness: the Gemma 4 dense whole-layer ops (`dense.gemma4_dense_layer`
# and `dense.gemma4_dense_layer_group`) in their uncapped KV modes vs pointer
# mode, through the launches the ops' host wrappers make.
#
# Every case runs the SAME inputs through pointer mode (the cache a
# launch-mapped pointer), deferred mode (a `DeferredBuffer` the launch maps
# none of) and, on AI200, DMA-KV mode (a `DMAPointer` the launch maps as
# HSV39, which the kernels reach by DMA), each over its own copy of the
# cache, and requires bit-identical outputs and KV after the store. The
# one-device cases cover the single-layer launch on a sliding layer at a
# nonzero layer index, the same over a scattered page table (no two
# consecutive pages share a run), and the three-layer group launch mixing
# sliding and full layers (V reuses K). Pools past what one launch can map
# are covered by the manual `test_rope_deferred_kv_large` and
# `test_fa_deferred_kv_large`, which run the same store and attention
# bodies in both uncapped modes.
#
# `DRAGONFLY_DENSE_KV_TP4=layer` / `group` / `group_b2` run four-rank cases
# instead: the layer and group launches with the collectives inside, and
# the group at two rows, which takes the batched Crouton kernels.

from std.math import ceildiv
from std.os import getenv
from std.sys import exit
from std.utils import StaticTuple

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray

# `DeviceContext.qaic()` is a `qaic_max` extension.
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import qaic_deferred
from qaic_max.target import is_aic200

from builtin_kernels.qaic.gemma4_dense_layer import (
    _DENSE_NPTR,
    _dense_layer_ptrs,
    _launch_dense_layer,
    _launch_dense_layer_deferred,
    _launch_dense_layer_group,
)
from builtin_kernels.qaic.kv_cache.deferred import KVCacheArg
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_SLOTS_OFFSET,
    _qshmem_allreduce_state_for_rank,
)
from qaic_max.host.qshmem import qshmem_copy, QAIC_COPY_TO_DEVICE
from qshmem_test_utils import qshmem_test_has_devices

comptime NUM_RANKS: Int = 4
comptime ARM_POINTER: Int = 0
comptime ARM_DEFERRED: Int = 1
comptime ARM_DMA: Int = 2

comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 110
comptime SCALE_HI: Int = 118
comptime PAGE_SIZE: Int = 128
comptime EPS: Float32 = 1.0e-6
# Small dims inside the launches' budgets: whole HVX vectors and 64-element
# Crouton columns, so the batched group kernels take them too.
comptime HIDDEN: Int = 256
comptime INTER: Int = 128
comptime N_HEADS: Int = 4
comptime HEAD_DIM: Int = 128
comptime Q_DIM: Int = N_HEADS * HEAD_DIM
# The sliding kind has separate K and V; the full kind reuses K as V.
comptime L_KV_HEADS: Int = 2
comptime G_KV_HEADS: Int = 1
comptime L_WINDOW: Int = 1024
comptime L_QKV: Int = Q_DIM + 2 * L_KV_HEADS * HEAD_DIM
comptime G_QKV: Int = Q_DIM + G_KV_HEADS * HEAD_DIM
# Layers 0 and 1 of the group slide, layer 2 is full.
comptime KINDS: Int = 0b100
comptime L_LAYERS: Int = 2
comptime G_LAYERS: Int = 1
comptime GELU_SCALE: Float64 = 1.0 / 256.0

comptime _Ptrs = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR]


@fieldwise_init
struct _CaseOut(Movable):
    """One arm's outputs, copied back to host."""

    var nn: List[Float16]
    var rn: List[Float16]
    var attn: List[Float16]
    var kvl: List[Float16]
    var kvg: List[Float16]


def _empty_out() -> _CaseOut:
    return _CaseOut(
        List[Float16](),
        List[Float16](),
        List[Float16](),
        List[Float16](),
        List[Float16](),
    )


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _f16_buf(
    ctx: DeviceContext,
    mut rng: UInt32,
    n: Int,
    scale: Float64,
    offset: Float64 = 0.0,
) raises -> DeviceBuffer[DType.float16]:
    """A device buffer of `n` seeded values in `offset +- scale / 2`."""
    var h = List(length=n, fill=Float16(0))
    for i in range(n):
        h[i] = Float16(
            (Float64(Int(_next_rand(rng) & 0xFFFF)) / 65536.0 - 0.5) * scale
            + offset
        )
    var d = ctx.enqueue_create_buffer[.float16](n)
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    _ = h^
    return d^


def _zero_f16(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.float16]:
    var h = List(length=n, fill=Float16(0))
    var d = ctx.enqueue_create_buffer[.float16](n)
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    _ = h^
    return d^


def _u32_buf(
    ctx: DeviceContext, h: List[UInt32]
) raises -> DeviceBuffer[DType.uint32]:
    var d = ctx.enqueue_create_buffer[.uint32](len(h))
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    return d^


def _grid_buf(
    ctx: DeviceContext, mut rng: UInt32, N: Int, K: Int
) raises -> DeviceBuffer[DType.uint8]:
    """A device buffer holding a seeded MXFP6 grid for an `[N, K]` weight."""
    var cpt = ceildiv(K, CHUNK_K)
    var tile_bytes = cpt * CHUNK_BYTES
    var h = List(length=ceildiv(N, TILE_ROWS) * tile_bytes, fill=UInt8(0))
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for t in range(ceildiv(N, TILE_ROWS)):
        for ci in range(cpt):
            var base = t * tile_bytes + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                h[base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = UInt8(_next_rand(rng) & 63) << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                h.unsafe_ptr().unsafe_offset(base + CHUNK_SCALES),
            )
    var d = ctx.enqueue_create_buffer[.uint8](len(h))
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    _ = h^
    return d^


@inline(.always)
def _p[
    dtype: DType
](b: DeviceBuffer[dtype]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    """The buffer's device address as a kernel pointer argument."""
    return b.unsafe_ptr().unsafe_mut_cast[True]().as_unsafe_any_origin()


def _glob(group: Bool, j: Int) -> Bool:
    return group and ((KINDS >> j) & 1) == 1


def _kv_arg[
    deferred: Bool
](kv: DeviceBuffer[DType.float16]) -> KVCacheArg[DType.float16, deferred]:
    """The pool as the group launch takes it: unmapped in deferred mode, else
    its address."""
    comptime if deferred:
        return rebind_var[KVCacheArg[DType.float16, deferred]](
            qaic_deferred(kv)
        )
    else:
        return rebind_var[KVCacheArg[DType.float16, deferred]](_p(kv))


def _launch[
    arm: Int
](
    ctx: DeviceContext,
    group: Bool,
    ptrs: List[_Ptrs],
    ints: List[StaticTuple[Int, 7]],
    f32s: StaticTuple[Float32, 6],
    rank: UInt32,
    ranks: UInt32,
    kvl_d: DeviceBuffer[DType.float16],
    kvg_d: DeviceBuffer[DType.float16],
) raises:
    """Launches the single-layer or group op in mode `arm`."""
    comptime deferred = arm == ARM_DEFERRED
    var scale = Float16(1.0)
    if not group:
        comptime if deferred:
            _launch_dense_layer_deferred[
                n_heads=N_HEADS,
                head_dim=HEAD_DIM,
                n_kv_heads=L_KV_HEADS,
                page_size=PAGE_SIZE,
                local_window=L_WINDOW,
                interleaved=False,
                k_eq_v=False,
                gelu_scale=GELU_SCALE,
            ](
                ctx,
                ptrs[0],
                qaic_deferred(kvl_d),
                ints[0],
                f32s,
                scale,
                rank,
                ranks,
            )
        else:
            _launch_dense_layer[
                n_heads=N_HEADS,
                head_dim=HEAD_DIM,
                n_kv_heads=L_KV_HEADS,
                page_size=PAGE_SIZE,
                local_window=L_WINDOW,
                interleaved=False,
                k_eq_v=False,
                gelu_scale=GELU_SCALE,
                dma_kv=(arm == ARM_DMA),
            ](ctx, ptrs[0], ints[0], f32s, scale, rank, ranks)
        return
    _launch_dense_layer_group[
        kinds=KINDS,
        local_n_heads=N_HEADS,
        local_head_dim=HEAD_DIM,
        local_n_kv_heads=L_KV_HEADS,
        local_window=L_WINDOW,
        local_interleaved=False,
        local_k_eq_v=False,
        global_n_heads=N_HEADS,
        global_head_dim=HEAD_DIM,
        global_n_kv_heads=G_KV_HEADS,
        global_window=0,
        global_interleaved=False,
        global_k_eq_v=True,
        page_size=PAGE_SIZE,
        inter=INTER,
        gelu_scale=GELU_SCALE,
        deferred_kv=deferred,
        dma_kv=(arm == ARM_DMA),
    ](
        ctx,
        StaticTuple[_Ptrs, 3](ptrs[0], ptrs[1], ptrs[2]),
        StaticTuple[StaticTuple[Int, 7], 3](ints[0], ints[1], ints[2]),
        StaticTuple[StaticTuple[Float32, 6], 3](f32s, f32s, f32s),
        StaticTuple[Float16, 3](scale, scale, scale),
        rank,
        ranks,
        _kv_arg[deferred](kvl_d),
        _kv_arg[deferred](kvg_d),
    )


def run_case(
    ctx: DeviceContext,
    seed: UInt32,
    batch_size: Int,
    cache_len: Int,
    group: Bool,
    scatter_lut: Bool,
    arm: Int,
    rank_id: Int = 0,
    num_ranks: Int = 1,
) raises -> _CaseOut:
    """One decode step of `batch_size` rows after `cache_len` cached tokens,
    one arm, through the single-layer launch (a sliding layer at layer index
    1) or, with `group`, the three-layer group launch; its outputs copied
    back to host. The inputs depend only on `seed`, so every arm sees the
    same ones. With `scatter_lut` the page table is reversed."""
    var pages = ceildiv(cache_len + 1, PAGE_SIZE)
    var num_blocks = batch_size * pages
    var kvl_elems = (
        num_blocks * 2 * L_LAYERS * PAGE_SIZE * L_KV_HEADS * HEAD_DIM
    )
    var kvg_elems = (
        num_blocks * 2 * G_LAYERS * PAGE_SIZE * G_KV_HEADS * HEAD_DIM
    )
    var n = batch_size * HIDDEN
    var num_layers = 3 if group else 1
    var rng = seed

    var normed_d = _f16_buf(ctx, rng, n, 1.0)
    var res_d = _f16_buf(ctx, rng, n, 1.0)
    var freqs_d = _f16_buf(ctx, rng, (cache_len + 1) * HEAD_DIM, 0.5)
    var kvl_d = _f16_buf(ctx, rng, kvl_elems, 0.5)
    var kvg_d = _f16_buf(ctx, rng, kvg_elems, 0.5)
    var roff_h = List(
        length=batch_size + 1,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    var clen_h = List(length=batch_size, fill=UInt32(cache_len))
    var lut_h = List(
        length=num_blocks,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    if scatter_lut:
        for b in range(batch_size):
            for pg in range(pages):
                lut_h[b * pages + pg] = UInt32(b * pages + (pages - 1 - pg))
    var roff_d = _u32_buf(ctx, roff_h)
    var clen_d = _u32_buf(ctx, clen_h)
    var lut_d = _u32_buf(ctx, lut_h)

    var qkv_w = List[DeviceBuffer[DType.uint8]]()
    var o_w = List[DeviceBuffer[DType.uint8]]()
    var w_gu = List[DeviceBuffer[DType.uint8]]()
    var w_dn = List[DeviceBuffer[DType.uint8]]()
    var qg = List[DeviceBuffer[DType.float16]]()
    var kg = List[DeviceBuffer[DType.float16]]()
    var g_pa = List[DeviceBuffer[DType.float16]]()
    var g_pf = List[DeviceBuffer[DType.float16]]()
    var g_po = List[DeviceBuffer[DType.float16]]()
    var g_nx = List[DeviceBuffer[DType.float16]]()
    var ls = List[DeviceBuffer[DType.float16]]()
    for j in range(num_layers):
        qkv_w.append(
            _grid_buf(ctx, rng, G_QKV if _glob(group, j) else L_QKV, HIDDEN)
        )
        o_w.append(_grid_buf(ctx, rng, HIDDEN, Q_DIM))
        w_gu.append(_grid_buf(ctx, rng, 2 * INTER, HIDDEN))
        w_dn.append(_grid_buf(ctx, rng, HIDDEN, INTER))
        qg.append(_f16_buf(ctx, rng, HEAD_DIM, 0.1, 1.0))
        kg.append(_f16_buf(ctx, rng, HEAD_DIM, 0.1, 1.0))
        g_pa.append(_f16_buf(ctx, rng, HIDDEN, 0.5, 1.0))
        g_pf.append(_f16_buf(ctx, rng, HIDDEN, 0.5, 1.0))
        g_po.append(_f16_buf(ctx, rng, HIDDEN, 0.5, 1.0))
        g_nx.append(_f16_buf(ctx, rng, HIDDEN, 0.5, 1.0))
        ls.append(_f16_buf(ctx, rng, 1, 0.0, 1.0))

    var attn_d = _zero_f16(ctx, n)
    var qkv_d = _zero_f16(ctx, batch_size * L_QKV)
    var xq_d = _zero_f16(ctx, batch_size * Q_DIM)
    var heads_d = _zero_f16(ctx, batch_size * Q_DIM)
    var ffn_out_d = _zero_f16(ctx, n)
    var gate_up_d = _zero_f16(ctx, batch_size * 2 * INTER)
    var rao_d = _zero_f16(ctx, n)
    var ffn_in_d = _zero_f16(ctx, n)
    var nn_d = _zero_f16(ctx, n)
    var rn_d = _zero_f16(ctx, n)

    # The pool and `kv_scales` slots as the ops' `execute` fills them: the
    # pool in pointer and DMA-KV modes, the lookup table (never read) in
    # deferred mode; the never-read scales are the pool in pointer mode only.
    var lut_f16 = _p(lut_d).unsafe_bitcast[Float16]()
    var kvl_slot = _p(kvl_d)
    var kvg_slot = _p(kvg_d)
    var scl_slot = _p(kvl_d)
    var scg_slot = _p(kvg_d)
    if arm != ARM_POINTER:
        scl_slot = lut_f16
        scg_slot = lut_f16
    if arm == ARM_DEFERRED:
        kvl_slot = lut_f16
        kvg_slot = lut_f16

    var ptrs = List[_Ptrs]()
    var ints = List[StaticTuple[Int, 7]]()
    for j in range(num_layers):
        var glob = _glob(group, j)
        ptrs.append(
            _dense_layer_ptrs(
                _p(attn_d),
                _p(normed_d),
                _p(qkv_w[j]),
                _p(o_w[j]),
                _p(freqs_d),
                _p(roff_d),
                _p(clen_d),
                kvg_slot if glob else kvl_slot,
                _p(lut_d),
                _p(qg[j]),
                _p(kg[j]),
                scg_slot if glob else scl_slot,
                _p(qkv_d),
                _p(xq_d),
                _p(heads_d),
                _p(ffn_out_d),
                _p(gate_up_d),
                _p(res_d),
                _p(rao_d),
                _p(ffn_in_d),
                _p(w_gu[j]),
                _p(w_dn[j]),
                _p(g_pa[j]),
                _p(g_pf[j]),
                _p(g_po[j]),
                _p(g_nx[j]),
                _p(ls[j]),
                _p(nn_d),
                _p(rn_d),
            )
        )
        # The single-layer case runs layer index 1 of the sliding pool; the
        # group's sliding layers are indices 0 and 1, its full layer index 0.
        ints.append(
            StaticTuple[Int, 7](
                HIDDEN,
                batch_size,
                G_LAYERS if glob else L_LAYERS,
                pages,
                (0 if glob else j) if group else 1,
                INTER,
                num_ranks,
            )
        )
    var f32s = StaticTuple[Float32, 6](EPS, EPS, EPS, EPS, EPS, EPS)
    var rank = UInt32(rank_id)
    var ranks = UInt32(num_ranks)
    if arm == ARM_POINTER:
        _launch[ARM_POINTER](
            ctx, group, ptrs, ints, f32s, rank, ranks, kvl_d, kvg_d
        )
    elif arm == ARM_DEFERRED:
        _launch[ARM_DEFERRED](
            ctx, group, ptrs, ints, f32s, rank, ranks, kvl_d, kvg_d
        )
    else:
        comptime if is_aic200():
            _launch[ARM_DMA](
                ctx, group, ptrs, ints, f32s, rank, ranks, kvl_d, kvg_d
            )
    ctx.synchronize()

    var out = _CaseOut(
        List(length=n, fill=Float16(0)),
        List(length=n, fill=Float16(0)),
        List(length=n, fill=Float16(0)),
        List(length=kvl_elems, fill=Float16(0)),
        List(length=kvg_elems, fill=Float16(0)),
    )
    ctx.enqueue_copy(out.nn, nn_d)
    ctx.enqueue_copy(out.rn, rn_d)
    ctx.enqueue_copy(out.attn, attn_d)
    ctx.enqueue_copy(out.kvl, kvl_d)
    ctx.enqueue_copy(out.kvg, kvg_d)
    ctx.synchronize()
    return out^


def _diff(got: List[Float16], want: List[Float16]) -> Int:
    if len(got) != len(want):
        return max(len(got), len(want))
    var bad = 0
    for i in range(len(got)):
        if got[i].to_bits() != want[i].to_bits():
            bad += 1
    return bad


def _check(
    label: String,
    arm: Int,
    want: ImmPointer[_CaseOut, _],
    got: ImmPointer[_CaseOut, _],
) -> Bool:
    """Bit-compares an uncapped arm's outputs with pointer mode's, printing
    the counts. Pointer mode must have produced a nonzero next input, so the
    check cannot pass on two launches that did nothing."""
    var live = 0
    for v in want[].nn:
        if v != 0:
            live += 1
    var bad_nn = _diff(got[].nn, want[].nn)
    var bad_rn = _diff(got[].rn, want[].rn)
    var bad_attn = _diff(got[].attn, want[].attn)
    var bad_kvl = _diff(got[].kvl, want[].kvl)
    var bad_kvg = _diff(got[].kvg, want[].kvg)
    var ok = (
        live > 0
        and bad_nn == 0
        and bad_rn == 0
        and bad_attn == 0
        and bad_kvl == 0
        and bad_kvg == 0
    )
    print(
        "  ",
        label,
        " [",
        "deferred" if arm == ARM_DEFERRED else "dma",
        "] bits_differ: nn ",
        bad_nn,
        " rn ",
        bad_rn,
        " attn ",
        bad_attn,
        " kv_local ",
        bad_kvl,
        " kv_full ",
        bad_kvg,
        " live_nn ",
        live,
        " PASS" if ok else " FAIL",
    )
    return ok


def _uncapped_arms() -> List[Int]:
    """The uncapped modes this part runs: DMA-KV is AI200's."""
    var arms: List[Int] = [ARM_DEFERRED]
    comptime if is_aic200():
        arms.append(ARM_DMA)
    return arms^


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


def _run_tp4(
    dev_ctxs: DeviceContextArray,
    label: String,
    seed: UInt32,
    batch_size: Int,
    group: Bool,
) raises:
    """One case at `NUM_RANKS` ranks with the collectives inside: pointer
    mode first, then each uncapped mode, each over zeroed DATA slots and
    per-rank seeds; every rank's outputs must agree bit for bit."""
    var want = Array[_CaseOut, NUM_RANKS](
        fill_with=lambda (i: Int) {imm}: _empty_out()
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_pointer[
        index: Int
    ]() raises {mut want, imm dev_ctxs, imm seed, imm batch_size, imm group}:
        want.unsafe_ptr().unsafe_offset(index)[] = run_case(
            dev_ctxs[index],
            seed + UInt32(index),
            batch_size,
            128,
            group,
            False,
            ARM_POINTER,
            index,
            NUM_RANKS,
        )

    _tp4_zero_ar_slots(dev_ctxs)
    _launch_per_device[NUM_RANKS](run_pointer, dev_ctxs, "dense_tp4_pointer")

    var arms = _uncapped_arms()
    for k in range(len(arms)):
        var arm = arms[k]

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def run_arm[
            index: Int
        ]() raises {
            mut want,
            imm dev_ctxs,
            imm seed,
            imm batch_size,
            imm group,
            imm arm,
            imm label,
        }:
            var got = run_case(
                dev_ctxs[index],
                seed + UInt32(index),
                batch_size,
                128,
                group,
                False,
                arm,
                index,
                NUM_RANKS,
            )
            if not _check(
                label + String(" rank ") + String(index),
                arm,
                want.unsafe_ptr().unsafe_offset(index),
                Pointer(to=got),
            ):
                raise Error(label, ": rank ", index, " differs")
            # The check reads `got` through the pointer; keep it alive.
            _ = got^

        _tp4_zero_ar_slots(dev_ctxs)
        _launch_per_device[NUM_RANKS](run_arm, dev_ctxs, "dense_tp4_uncapped")


def main() raises:
    var tp4 = getenv("DRAGONFLY_DENSE_KV_TP4").strip().lower()
    if tp4:
        if not qshmem_test_has_devices(
            "test_gemma4_dense_layer_kv_modes_tp4", NUM_RANKS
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
        if tp4 == "layer":
            _run_tp4(dev_ctxs, "layer, tp4", UInt32(0x5EED0D01), 1, False)
        elif tp4 == "group":
            _run_tp4(dev_ctxs, "group, tp4", UInt32(0x5EED0D02), 1, True)
        elif tp4 == "group_b2":
            _run_tp4(dev_ctxs, "group B=2, tp4", UInt32(0x5EED0D03), 2, True)
        else:
            raise Error("unknown DRAGONFLY_DENSE_KV_TP4 case: ", tp4)
        print("\nALL CASES PASS")
        return

    print("== test_gemma4_dense_layer_kv_modes: uncapped vs pointer ==")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var arms = _uncapped_arms()
        # A sliding layer, the same over a scattered page table, then the
        # group mixing kinds.
        for c in range(3):
            var group = c == 2
            var scatter = c == 1
            var label = String(
                "group mixed kinds" if group else (
                    "layer scattered pages" if scatter else "layer sliding"
                )
            )
            var seed = UInt32(0x5EED0D10) + UInt32(c)
            var cache_len = 400 if scatter else 128
            var want = run_case(
                ctx, seed, 1, cache_len, group, scatter, ARM_POINTER
            )
            for k in range(len(arms)):
                var arm = arms[k]
                var got = run_case(ctx, seed, 1, cache_len, group, scatter, arm)
                all_ok = (
                    _check(label, arm, Pointer(to=want), Pointer(to=got))
                    and all_ok
                )
                _ = got^
            _ = want^

    if not all_ok:
        print("FAIL")
        exit(1)
    print("PASS")
