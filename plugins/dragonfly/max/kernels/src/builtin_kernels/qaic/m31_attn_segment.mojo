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
"""MiniMax-M3.1's attention segment megakernel.

The whole chain between two collectives on the attention side as ONE
launch per layer: the stacked `[q | k | v | iq | ik]` projection, the dual
norm/rope/KV-store, the MSA indexer, the block-sparse MSA decode, the
output projection, the attention allreduce, the residual add and the
post-attention norm. The segment ends at the updated residual stream and
the normed hidden.

Every phase is the production body called at the shape the graph launches
it at: the projections are `gemv_mxfp6_kernel` (the `mo.matmul.mxfp6` M=1
dispatch's own kernel) in the decode band and the tiled MXFP6 matmul past
it, the store is `_m31_qkv_store_port_flat_entry` (bit-identical to the
incumbent dual store), the indexer is `msa_indexer.mojo`'s own
`_scorer_kernel`, and the decode is `_msa_decode_mxint8_entry` (the
production dispatch's kernel). The block_indices gather is an in-kernel
pointer view (the same bytes the graph's gather copy produces). The
decode band's tail is `gemv_allreduce_kernel` (o_proj GEMV, then the
qshmem 1-stage allreduce) and `residual_add_rms_norm_kernel`.

The `IDX_MODE`/`IDX_N` comptime parameters carry what
`msa_prefill_dispatch` decides host-side.
"""

from std.math import ceildiv, min

from max.gpu.host import DeviceContext

from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBuf,
    QAicBufferDescriptor,
    qaic_get_jit_buffer,
    qaic_launch,
)

from qaic_std.target import npu_thread_idx

from ._device import DRAGONFLY
from .attention.msa_indexer import (
    MODE_DIRECT,
    MODE_PARTIAL,
    _Args,
    _Tensors,
    KSource,
    _kdt,
    _scorer_kernel,
)
from .attention._mha_per_tile_split_barrier import FA_THREAD_MASK_SB
from .attention.msa_prefill import (
    MSA_DECODE_KEY_SPLIT_ITEMS,
    _msa_decode_mxint8_entry,
)
from .fused_gemv_allreduce import gemv_allreduce_kernel
from .gemv_mxfp6 import MXFP6_GEMV_WIN_CHUNKS, gemv_mxfp6_kernel
from .m31_qkv_store_port import _m31_qkv_store_port_flat_entry
from .matmul.adapter import matmul_universal_combined_kernel
from .matmul.epilogue import plain_store
from .matmul.matmul_hmx import get_matmul_params_generic
from .matmul.matmul_universal import MATMUL_GENERIC_KIND
from .mxfp6 import MXFP6_NUM_BYTES_PER_CHUNK
from .qshmem_allreduce import (
    _AR2_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    qshmem_allreduce_2stage_kernel,
)
from .rms_norm import residual_add_rms_norm_kernel
from .utils import DRAGONFLY_NUM_CORES, global_barrier


@always_inline
def _imm[
    T: AnyType
](p: Pointer[T, MutUnsafeAnyOrigin]) -> ImmPointer[T, ImmUntrackedOrigin]:
    """The read-only untracked view the decode entry takes."""
    return p.as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()


@inline(.never)
def _m31attn_indexer_phase[
    num_cores: Int,
    idx_heads: Int,
    idx_dim: Int,
    block_size: Int,
    idx_n: Int,
    idx_mode: Int,
](
    iq: Pointer[Float16, MutUnsafeAnyOrigin],
    idx_pool: Pointer[Float16, MutUnsafeAnyOrigin],
    idx_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    idx_prefix: Pointer[UInt32, MutUnsafeAnyOrigin],
    score: Pointer[Float32, MutUnsafeAnyOrigin],
    selections: Pointer[Int32, MutUnsafeAnyOrigin],
    pool_bytes: Int,
    idx_layers: Int,
    idx_page: Int,
    lut_cols: Int,
    layer: Int,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_num_blocks: Int,
    topk: Int,
    init_blocks: Int,
    local_blocks: Int,
    idx_scale: Float32,
    num_chunks: Int,
):
    """`_scorer_launch`'s closure body, flattened: the KSource the
    execute builds, the clamps it applies, and the kernel call the
    npu-closure wrapper would have made."""
    comptime assert (
        idx_mode == MODE_DIRECT or idx_mode == MODE_PARTIAL
    ), "m31 attention segment: the indexer runs MODE_DIRECT or MODE_PARTIAL"
    comptime KDT = _kdt[DType.float16, DType.float16]()
    comptime esz = 2
    var k = KSource[.float16].paged(
        idx_pool.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        pool_bytes,
        idx_lut.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        lut_cols,
        idx_layers * idx_page * idx_dim * esz,
        layer * idx_page * idx_dim * esz,
    )
    # The execute's clamps, verbatim.
    var init = min(init_blocks, max_num_blocks)
    var local_ = min(local_blocks, max_num_blocks)
    comptime nq = idx_n // idx_heads
    var q_tiles = ceildiv(max_seqlen_q, nq)
    # fp16 index-K carries no folded scale: `msa_k_scaled` is false.
    var scale = idx_scale

    _scorer_kernel[KDT, idx_heads, idx_dim, block_size, idx_n, idx_mode](
        _Tensors(
            Int(iq.unsafe_bitcast[UInt8]().as_unsafe_any_origin()),
            Int(k.pool),
            Int(k.scales),
            Int(k.rows),
            Int(k.scale_rows),
            Int(row_offsets.unsafe_bitcast[UInt8]().as_unsafe_any_origin()),
            Int(idx_prefix.unsafe_bitcast[UInt8]().as_unsafe_any_origin()),
            Int(score.unsafe_bitcast[UInt8]().as_unsafe_any_origin()),
            Int(selections.unsafe_bitcast[UInt8]().as_unsafe_any_origin()),
        ),
        _Args(
            batch,
            total_q,
            max_num_blocks,
            topk,
            init,
            local_,
            scale,
            num_chunks,
            q_tiles,
            lut_cols,
            k.page_stride,
            k.page_offset,
            k.scale_page_stride,
            k.scale_page_offset,
        ),
        num_cores,
    )


# The params-carrier layout: one Int32 word per runtime scalar, floats
# bit-cast. The host packs the carrier by these indices.
comptime M31ATTN_PAR_KV_HEAD_ROW = 0
comptime M31ATTN_PAR_HIDDEN = 1
comptime M31ATTN_PAR_COMBINED = 2
comptime M31ATTN_PAR_Q_DIM = 3
comptime M31ATTN_PAR_IQ_DIM = 4
comptime M31ATTN_PAR_KV_LAYERS = 5
comptime M31ATTN_PAR_KV_LUT_COLS = 6
comptime M31ATTN_PAR_IDX_LAYERS = 7
comptime M31ATTN_PAR_IDX_LUT_COLS = 8
comptime M31ATTN_PAR_IDX_POOL_BYTES = 9
comptime M31ATTN_PAR_LAYER = 10
comptime M31ATTN_PAR_ROWS = 11
comptime M31ATTN_PAR_BATCH = 12
comptime M31ATTN_PAR_MAX_SEQLEN_Q = 13
comptime M31ATTN_PAR_MAX_NUM_BLOCKS = 14
comptime M31ATTN_PAR_INIT_BLOCKS = 15
comptime M31ATTN_PAR_LOCAL_BLOCKS = 16
comptime M31ATTN_PAR_NUM_CHUNKS = 17
# Unused; kept so the later words keep their indices.
comptime M31ATTN_PAR_RESERVED = 18
comptime M31ATTN_PAR_ATTN_SCALE = 19
comptime M31ATTN_PAR_IDX_SCALE = 20
comptime M31ATTN_PAR_EPS = 21
comptime M31ATTN_PAR_IDX_EPS = 22
comptime M31ATTN_PAR_KV_SCALES_LUT_COLS = 23
comptime M31ATTN_PAR_WORDS = 24

comptime M31ATTN_MAX_BATCH = 512
"""The most sequences one launch serves: MAX's default `max_batch_size`.
The decode sizes two VTCM words per sequence for it."""

# ===----------------------------------------------------------------------=== #
# The row-polymorphic path's tiled frames.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _m31attn_tiled_matmul[
    num_cores: Int,
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[UInt8, MutUnsafeAnyOrigin],
    m: Int,
    k: Int,
    n: Int,
):
    """One production tiled matmul: `mo.matmul.mxfp6`'s M>1 dispatch's
    own kernel (`matmul_universal_combined_kernel` at the fixed MXFP6
    grid), with the tile params `get_matmul_params_generic` picks —
    computed here on device from the same inputs the host adapter
    passes, so the tile traversal (and with it the arithmetic) is the
    production one by construction. The row-polymorphic path's
    projection frame."""
    comptime HMX_M: Int = 32
    var m_pad = ceildiv(m, HMX_M) * HMX_M
    var n_pad = ceildiv(n, HMX_M) * HMX_M
    var k_pad = ceildiv(k, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        m_pad, n_pad, k_pad
    )
    matmul_universal_combined_kernel[
        .float16,
        MATMUL_GENERIC_KIND,
        True,  # b_transposed: B is the [N, K] packed grid
        b_mxfp6=True,
        b_mxfp6_fixed_grid=True,
    ](
        a.unsafe_bitcast[UInt8](),
        b,
        plain_store(c, m, n),
        Int32(m),
        Int32(k),
        Int32(n),
        Int32(m_pad),
        Int32(k_pad),
        Int32(n_pad),
        Int32(p.MC),
        Int32(p.KC),
        Int32(p.NC),
        Int32(num_cores),
        Int32(0),
    )


@inline(.never)
def _m31attn_ar2_chunks(
    seg_out: Pointer[Float16, MutUnsafeAnyOrigin],
    qsh_data2: Pointer[UInt8, MutAnyOrigin],
    qsh_signals: Pointer[UInt32, MutAnyOrigin],
    payload: Int,
):
    """The prefill tail's allreduce: the production 2-stage kernel over
    equal payload chunks — the host wrapper `qshmem_allreduce_2stage`'s
    own chunking, driven from inside the launch. The launch wrapper
    synced the chunk's byte count into the 2-stage DATA header (word 1)
    before the launch; every chunk call reads it there, exactly as the
    standalone kernel does, and the equal-chunk search guarantees the
    last chunk is never short.

    HVX threads only: the host dispatches this kernel at
    `HVX_THREAD_MASK`, and an ungated call would hand the HMX thread a
    worker id that collides with the next core's thread 0 (a real
    double-processing race, not a style choice)."""
    var tid = Int(npu_thread_idx())
    if tid >= _AR_NUM_COMPUTE_THREADS:
        return
    var header2 = qsh_data2.unsafe_bitcast[UInt32]()
    var chunk = Int(header2[1]) // 2
    var done = 0
    while done < payload:
        var cnt = payload - done
        if cnt > chunk:
            cnt = chunk
        qshmem_allreduce_2stage_kernel[.float16](
            seg_out.unsafe_offset(done).as_unsafe_any_origin(),
            seg_out.unsafe_offset(done).as_unsafe_any_origin(),
            qsh_data2,
            qsh_signals,
        )
        done += cnt


# ===----------------------------------------------------------------------=== #
# The megakernel.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def m31_attn_segment_kernel[
    num_cores: Int,
    num_q_heads: Int,
    num_kv_heads: Int,
    num_iq_heads: Int,
    num_ik_heads: Int,
    head_size: Int,
    rope_dim: Int,
    topk: Int,
    idx_n: Int,
    idx_mode: Int,
    kv_page: Int = 128,
    idx_page: Int = 128,
    DECODE_BAND: Int = 1,
    //,
    weight_offset: Float32,
](
    seg_out: Pointer[Float16, MutUnsafeAnyOrigin],
    norm_out: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    oproj_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    iq_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    ik_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    idx_pool: Pointer[Float16, MutUnsafeAnyOrigin],
    idx_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    idx_cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    proj: Pointer[Float16, MutUnsafeAnyOrigin],
    q_out: Pointer[Float16, MutUnsafeAnyOrigin],
    iq_out: Pointer[Float16, MutUnsafeAnyOrigin],
    score: Pointer[Float32, MutUnsafeAnyOrigin],
    selections: Pointer[Int32, MutUnsafeAnyOrigin],
    attn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ri: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    qsh_data: Pointer[UInt8, MutAnyOrigin],
    qsh_tcm: Pointer[UInt8, MutAnyOrigin],
    qsh_signals: Pointer[UInt32, MutAnyOrigin],
    qsh_data2: Pointer[UInt8, MutAnyOrigin],
    par: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """The attention segment as one launch; see the module docstring.

    The runtime scalars -- the geometry, the indexer plan, the scales and
    epsilons (bit-cast floats) and this device's KV head row of the
    selection (carrier word 0) -- ride `par`, one Int32 word each, in the
    unpack order at the kernel's top.

    Row-polymorphic: `rows` past `DECODE_BAND` switches P1 and the tail to
    the TILED frames -- the production M>1 tiled matmul for the
    projections, the in-kernel chunked 2-stage allreduce over
    `[rows, hidden]`, and the production residual+norm at `num_rows=rows` --
    so ONE launch serves any row count. The store, the indexer and the
    decode already stream `rows` and are shared by both bands.

    `DECODE_BAND` defaults to 1: the decode band's per-row GEMV loop races
    on the cross-thread VTCM restage at rows >= 2. Rows >= 2 take the tiled
    path, which is race-free and matches the production M>1 dispatch
    (bitwise at M >= 6; at M in 2..5 production's batched-GEMV band is
    different arithmetic).

    Both bands' post-attention norm takes its epsilon from the carrier's
    `EPS` word, the one the QK norms use.

    Args:
        seg_out: `[rows, hidden]` fp16: the o_proj partial, allreduced and
            residual-added in place, which is the updated residual stream.
        norm_out: `[rows, hidden]` fp16, the post-attention norm of
            `seg_out`.
        a: `[rows, hidden]` fp16, the composite's normed hidden.
        qkv_w: The stacked `[q|k|v|iq|ik]` packed MXFP6 grid.
        oproj_w: The o_proj packed MXFP6 grid.
        freqs: The fp32 RoPE table.
        q_gamma: The query QK-norm gamma.
        k_gamma: The key QK-norm gamma.
        iq_gamma: The index-query norm gamma.
        ik_gamma: The index-key norm gamma.
        kv_blocks: The int8 main KV pool.
        kv_scales: The main pool's scale ring.
        kv_lut: The main pool's page table.
        idx_pool: The fp16 one-plane index pool.
        idx_lut: The index pool's page table.
        cache_lengths: Per-request valid lengths of the main pool.
        idx_cache_lengths: Per-request valid lengths of the index pool.
        row_offsets: Ragged row offsets.
        proj: `[rows, combined]` fp16 scratch.
        q_out: `[rows, q_dim]` fp16 query scratch.
        iq_out: `[rows, iq_dim]` fp16 index-query scratch.
        score: `[num_iq_heads, rows]` f32 indexer scratch, which the
            `MODE_DIRECT` indexer never writes.
        selections: `[num_iq_heads, rows, topk]` int32 selected blocks.
        attn_out: `[rows, num_q_heads * head_size]` attention output.
        ri: `[rows, hidden]` fp16 residual input of the tail's residual add.
        gamma: `[hidden]` fp16 post-attention norm weight.
        kv_scales_lut: The scale ring's own page table (Jenga pages the
            scales apart from the values; the legacy manager repeats
            `kv_lut`'s ids).
        qsh_data: The 1-stage qshmem allreduce's data region.
        qsh_tcm: The 1-stage qshmem allreduce's VTCM scratch.
        qsh_signals: The qshmem allreduce's signal words.
        qsh_data2: The 2-stage allreduce state's data region (unused inside
            the decode band).
        par: The params carrier, one Int32 word per runtime scalar.
    """
    # The runtime scalars ride ONE Int32 buffer: a flat launch hangs the
    # device near 47 args, so the scalar tail never touches the JIT arg
    # path. Floats travel bit-cast.
    var p32 = par.unsafe_bitcast[Int32]()
    var kv_head_row = Int(
        p32.unsafe_offset(M31ATTN_PAR_KV_HEAD_ROW).unsafe_load()
    )
    var hidden = Int(p32.unsafe_offset(M31ATTN_PAR_HIDDEN).unsafe_load())
    var combined = Int(p32.unsafe_offset(M31ATTN_PAR_COMBINED).unsafe_load())
    var q_dim = Int(p32.unsafe_offset(M31ATTN_PAR_Q_DIM).unsafe_load())
    var iq_dim = Int(p32.unsafe_offset(M31ATTN_PAR_IQ_DIM).unsafe_load())
    var kv_layers = Int(p32.unsafe_offset(M31ATTN_PAR_KV_LAYERS).unsafe_load())
    var kv_lut_cols = Int(
        p32.unsafe_offset(M31ATTN_PAR_KV_LUT_COLS).unsafe_load()
    )
    var kv_scales_lut_cols = Int(
        p32.unsafe_offset(M31ATTN_PAR_KV_SCALES_LUT_COLS).unsafe_load()
    )
    var idx_layers = Int(
        p32.unsafe_offset(M31ATTN_PAR_IDX_LAYERS).unsafe_load()
    )
    var idx_lut_cols = Int(
        p32.unsafe_offset(M31ATTN_PAR_IDX_LUT_COLS).unsafe_load()
    )
    var idx_pool_bytes = Int(
        p32.unsafe_offset(M31ATTN_PAR_IDX_POOL_BYTES).unsafe_load()
    )
    var layer = Int(p32.unsafe_offset(M31ATTN_PAR_LAYER).unsafe_load())
    var rows = Int(p32.unsafe_offset(M31ATTN_PAR_ROWS).unsafe_load())
    var batch = Int(p32.unsafe_offset(M31ATTN_PAR_BATCH).unsafe_load())
    var max_seqlen_q = Int(
        p32.unsafe_offset(M31ATTN_PAR_MAX_SEQLEN_Q).unsafe_load()
    )
    var max_num_blocks = Int(
        p32.unsafe_offset(M31ATTN_PAR_MAX_NUM_BLOCKS).unsafe_load()
    )
    var init_blocks = Int(
        p32.unsafe_offset(M31ATTN_PAR_INIT_BLOCKS).unsafe_load()
    )
    var local_blocks = Int(
        p32.unsafe_offset(M31ATTN_PAR_LOCAL_BLOCKS).unsafe_load()
    )
    # The four floats ride the carrier as bit-cast words (the explicit-
    # JIT launch path never exercised float scalar slots -- QS_INVAL --
    # so the kernel reads them through a Float32 view of the carrier,
    # the same one-pass form as the ints above).
    var pf32 = par.unsafe_bitcast[Float32]()
    var attn_scale_l = pf32.unsafe_offset(M31ATTN_PAR_ATTN_SCALE).unsafe_load()
    var idx_scale_l = pf32.unsafe_offset(M31ATTN_PAR_IDX_SCALE).unsafe_load()
    var eps_l = pf32.unsafe_offset(M31ATTN_PAR_EPS).unsafe_load()
    var idx_eps_l = pf32.unsafe_offset(M31ATTN_PAR_IDX_EPS).unsafe_load()
    var num_chunks = Int(
        p32.unsafe_offset(M31ATTN_PAR_NUM_CHUNKS).unsafe_load()
    )
    var n = rows

    # ===== P1: the stacked [q | k | v | iq | ik] projection =====
    if rows <= DECODE_BAND:
        for r in range(rows):
            gemv_mxfp6_kernel[
                num_cores=num_cores, win_chunks=MXFP6_GEMV_WIN_CHUNKS
            ](
                proj.unsafe_offset(r * combined),
                a.unsafe_offset(r * hidden),
                qkv_w,
                hidden,
                combined,
            )
    else:
        # The row-polymorphic band: the production M>1 tiled matmul (the
        # `mo.matmul.mxfp6` dispatch's own kernel at the same tile
        # params), one call for the whole row block.
        _m31attn_tiled_matmul[num_cores](proj, a, qkv_w, rows, hidden, combined)
    global_barrier[num_cores]()

    # ===== P2: the dual norm/rope/KV store =====
    _m31_qkv_store_port_flat_entry[num_q_heads](
        proj,
        freqs,
        q_out,
        iq_out,
        row_offsets,
        cache_lengths,
        kv_blocks.unsafe_bitcast[Float16](),
        kv_lut,
        kv_scales,
        kv_scales_lut,
        idx_cache_lengths,
        idx_pool,
        idx_lut,
        q_gamma,
        k_gamma,
        iq_gamma,
        ik_gamma,
        rows,
        batch,
        kv_layers,
        kv_page,
        kv_lut_cols,
        kv_scales_lut_cols,
        idx_layers,
        idx_page,
        idx_lut_cols,
        layer,
        eps_l,
        idx_eps_l,
        num_cores,
    )
    global_barrier[num_cores]()

    # ===== P3: the MSA indexer =====
    _m31attn_indexer_phase[
        num_cores,
        num_iq_heads,
        head_size,
        kv_page,
        idx_n,
        idx_mode,
    ](
        iq_out,
        idx_pool,
        idx_lut,
        row_offsets,
        idx_cache_lengths,
        score,
        selections,
        idx_pool_bytes,
        idx_layers,
        idx_page,
        idx_lut_cols,
        layer,
        batch,
        rows,
        max_seqlen_q,
        max_num_blocks,
        topk,
        init_blocks,
        local_blocks,
        idx_scale_l,
        num_chunks,
    )
    global_barrier[num_cores]()

    # ===== P4: the block-sparse MSA decode =====
    # The graph's block-indices gather is a one-row view of `selections`
    # at this device's KV head -- the same bytes, no copy.
    var q2k = selections.unsafe_offset(kv_head_row * n * topk)
    # The decode's barriers count the threads of its own launch mask, so a
    # thread outside it (the DMA thread on ai200) skips straight to the
    # phase barrier.
    var in_msa_mask = (FA_THREAD_MASK_SB >> UInt32(npu_thread_idx())) & 1
    if in_msa_mask != 0:
        _msa_decode_mxint8_entry[
            num_cores=num_cores,
            group=num_q_heads // num_kv_heads,
            n_kv_heads=num_kv_heads,
            head_dim=head_size,
            page_size=kv_page,
            topk=topk,
            pipelined=True,
            key_split_max_items=min(num_cores, MSA_DECODE_KEY_SPLIT_ITEMS),
            max_batch=M31ATTN_MAX_BATCH,
        ](
            _imm(q_out),
            _imm(kv_blocks),
            _imm(kv_scales),
            attn_out.unsafe_origin_cast[MutUntrackedOrigin](),
            _imm(row_offsets),
            _imm(cache_lengths),
            _imm(kv_lut),
            _imm(q2k),
            rows,
            kv_lut_cols,
            kv_layers,
            UInt32(layer),
            batch,
            attn_scale_l,
            _imm(kv_scales_lut),
            kv_scales_lut_cols,
        )
    global_barrier[num_cores]()

    # ===== P5: o_proj, the attention allreduce, residual add, norm =====
    if rows <= DECODE_BAND:
        # The o_proj GEMV, then NSP0's qshmem 1-stage allreduce in place
        # on `seg_out`, both between the barriers `gemv_allreduce_kernel`
        # places, then the residual add and the norm.
        gemv_allreduce_kernel[
            num_cores=num_cores,
            gelu_scale=1.0,
            fold_gelu=False,
            w_mxfp6=True,
        ](
            seg_out,
            attn_out,
            oproj_w,
            q_dim,
            hidden,
            qsh_data,
            qsh_tcm,
            qsh_signals,
        )
        residual_add_rms_norm_kernel[dtype=.float16, num_cores=num_cores](
            norm_out,
            seg_out,
            seg_out,
            ri,
            gamma,
            1,
            hidden,
            eps_l,
            Scalar[.float16](weight_offset),
        )
    else:
        # The row-polymorphic tail: the production tiled o_proj, then the
        # in-kernel chunked 2-stage allreduce over [rows, hidden], then the
        # production residual+norm at num_rows=rows. The barriers between
        # the sub-frames are the frame-alias separators (each frame's VTCM
        # allocator restarts at offset 0) and the cross-rank fences the
        # allreduce needs. `rows` rides the carrier, so every core takes
        # the same branch and the barriers stay balanced.
        _m31attn_tiled_matmul[num_cores](
            seg_out, attn_out, oproj_w, rows, q_dim, hidden
        )
        global_barrier[num_cores]()
        _m31attn_ar2_chunks(seg_out, qsh_data2, qsh_signals, rows * hidden)
        global_barrier[num_cores]()
        residual_add_rms_norm_kernel[dtype=.float16, num_cores=num_cores](
            norm_out,
            seg_out,
            seg_out,
            ri,
            gamma,
            rows,
            hidden,
            eps_l,
            Scalar[.float16](weight_offset),
        )


# ===----------------------------------------------------------------------=== #
# The launch wrapper: the explicit JIT-args path (the qshmem symmetric
# regions are raw _QAicBuf pointers outside the JIT buffer map, so the plain
# FAM enqueue cannot carry them).
# ===----------------------------------------------------------------------=== #


from qaic_max.target import NPU_ALL_THREADS

from .qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS,
)


# The shard geometry the segment is compiled for: 8 query heads (M3.1's 64
# at TP8), one KV head, the 4 replicated IndexQ heads and the IndexK head,
# all 128 wide.
# The op's `q_dim`, `iq_dim` and `combined` parameters must agree (checked
# in `execute`), so a shard of another layout fails to compile instead of
# running with the wrong one.
comptime _SEG_KV_HEADS = 1
comptime _SEG_IQ_HEADS = 4
comptime _SEG_IK_HEADS = 1
comptime _SEG_HEAD_SIZE = 128
comptime _SEG_PAGE = 128
comptime _SEG_TOPK = 16

# The kernel's op buffers, then the four qshmem regions and the carrier.
comptime _NOPS = 27
comptime _NARGS = _NOPS + 5


def m31_attn_segment_rank[
    num_q_heads: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    weight_offset: Float32 = 0.0,
](
    ctx: DeviceContext,
    op_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], _NOPS],
    op_bytes: Array[Int, _NOPS],
    par_ptr: MutPointer[NoneType, MutAnyOrigin],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One rank's megakernel launch through the explicit JIT-args path.

    `op_ptrs` are the kernel's 27 op buffers in signature order and
    `op_bytes` each one's size; slot 0 is `seg_out`, whose size is the
    allreduce payload. The symmetric qshmem regions come from the state
    function; the launch syncs their headers, loads the compiled ELF and
    enqueues with per-core descriptors: the op buffers (RESIDENT_CMD_BUF),
    the 4 qshmem regions (the 1-stage DATA/TCM/SIGNAL set
    plus the 2-stage DATA region the row-polymorphic tail's chunked
    allreduce runs on), and the params carrier.

    Raises:
        Error: If an operand's buffer is smaller than its size, the carrier
            is short, no equal 2-stage chunk exists, or the launch fails.
    """
    comptime fn_ = m31_attn_segment_kernel[
        num_cores=num_cores,
        num_q_heads=num_q_heads,
        num_kv_heads=_SEG_KV_HEADS,
        num_iq_heads=_SEG_IQ_HEADS,
        num_ik_heads=_SEG_IK_HEADS,
        head_size=_SEG_HEAD_SIZE,
        rope_dim=64,
        topk=_SEG_TOPK,
        idx_n=128,
        idx_mode=MODE_DIRECT,
        kv_page=_SEG_PAGE,
        idx_page=_SEG_PAGE,
        weight_offset=weight_offset,
    ]
    # Every lookup first: a buffer smaller than its operand fails the
    # descriptor push, and the driver names no slot when it does.
    comptime _JB = Tuple[QAicBuf, UInt64, UInt64]
    var jbs = List[_JB](capacity=_NOPS)
    for i in range(_NOPS):
        var jb = qaic_get_jit_buffer(ctx, op_ptrs[i])
        if UInt64(op_bytes[i]) > jb[2] - jb[1]:
            raise Error(
                "minimax_attn_segment: operand ",
                i,
                " has ",
                op_bytes[i],
                " bytes, its buffer holds ",
                jb[2] - jb[1],
            )
        jbs.append(jb)
    var par_jb = qaic_get_jit_buffer(ctx, par_ptr)
    if UInt64(M31ATTN_PAR_WORDS * 4) > par_jb[2] - par_jb[1]:
        raise Error(
            "minimax_attn_segment: the carrier needs ",
            M31ATTN_PAR_WORDS * 4,
            " bytes, its buffer holds ",
            par_jb[2] - par_jb[1],
        )

    # The row-polymorphic tail's allreduce chunk: the production equal-
    # chunk search (qshmem_allreduce_2stage's own algorithm) over the
    # [rows, hidden] payload -- seg_out's whole fp16 extent. Synced into
    # the 2-stage DATA header (word 1): the 2-stage kernel reads its
    # nbytes there, and equal chunks keep the header constant across the
    # in-kernel chain. The decode band syncs its own payload size and
    # never reads it.
    var n_bytes_out = op_bytes[0]
    var payload_elems = n_bytes_out // 2
    var ar2_chunk = payload_elems
    if payload_elems > QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS:
        var min_chunks = (
            payload_elems + QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS - 1
        ) // QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS
        ar2_chunk = 0
        for n in range(min_chunks, 2 * min_chunks + 1):
            if payload_elems % n == 0:
                ar2_chunk = payload_elems // n
                break
        if ar2_chunk == 0:
            raise Error(
                "minimax_attn_segment: no equal 2-stage chunk for ",
                payload_elems,
                " elements",
            )

    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    var data2_buf = set[].data2_bufs[index]
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(n_bytes_out),
        already_drained=False,
        site="m31_attn_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )
    _ar_sync_header_nbytes(
        ctx,
        data2_buf,
        Pointer(to=set[].header2_nbytes[index]),
        UInt32(ar2_chunk * 2),
        already_drained=False,
        site="m31_attn2_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )

    # No scalar slots: the floats ride the carrier as bit-cast words, so the
    # launch passes no scalar array. The carrier is the last kernel arg.
    var one = List(
        length=_NARGS,
        fill=_ar_desc(
            par_jb[0],
            par_jb[1],
            UInt64(M31ATTN_PAR_WORDS * 4),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
    )
    for i in range(_NOPS):
        one[i] = _ar_desc(
            jbs[i][0],
            jbs[i][1],
            UInt64(op_bytes[i]),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    one[_NOPS] = _ar_desc(
        data_buf,
        UInt64(0),
        UInt64(_AR_DATA_BUF_BYTES),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    one[_NOPS + 1] = _ar_desc(
        tcm_buf,
        UInt64(0),
        UInt64(_AR_TCM_BUF_BYTES),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    one[_NOPS + 2] = _ar_desc(
        signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
    )
    # The decode band maps the 2-stage DATA region but never reads it.
    one[_NOPS + 3] = _ar_desc(
        data2_buf,
        UInt64(0),
        UInt64(_AR2_DATA_BUF_BYTES),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    )
    var descs = List(
        length=_NARGS * num_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % _NARGS
        ],
    )
    qaic_launch[fn_](
        ctx,
        descs.unsafe_ptr(),
        _NARGS,
        num_cores,
        UInt32(NPU_ALL_THREADS),
    )


# ===----------------------------------------------------------------------=== #
# The graph op.
# ===----------------------------------------------------------------------=== #

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)


@always_inline
def _tensor_ptr[
    dtype: DType
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    """Returns the base pointer of a trait-bound tensor operand."""
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


@always_inline
def _vp[dtype: DType](t: Some[Tensor]) -> MutPointer[NoneType, MutAnyOrigin]:
    """Returns a tensor operand's base pointer as the launch's untyped
    pointer."""
    return (
        _tensor_ptr[dtype](t).unsafe_bitcast[NoneType]().as_unsafe_any_origin()
    )


def _elems(t: Some[Tensor]) -> Int:
    """Returns a tensor operand's element count."""
    var n = 1
    comptime for i in range(type_of(t).rank):
        n *= Int(t.shape()[i].value())
    return n


def _require_dim[
    axis: Int
](t: Some[Tensor], want: Int, what: StaticString) raises:
    """Raises unless dimension `axis` of `t` is `want`."""
    var got = Int(t.shape()[axis].value())
    if got != want:
        raise Error(
            "minimax_attn_segment: ", what, " is ", got, ", must be ", want
        )


def _require_elems(t: Some[Tensor], want: Int, what: StaticString) raises:
    """Raises unless `t` holds at least `want` elements."""
    var got = _elems(t)
    if got < want:
        raise Error(
            "minimax_attn_segment: ",
            what,
            " holds ",
            got,
            " elements, needs ",
            want,
        )


@extensibility.register("attention.minimax_attn_segment", DRAGONFLY)
struct MinimaxAttnSegment:
    """The row-polymorphic attention segment as a graph op.

    One execute per device per layer per chunk: the whole attention
    chain -- the fused QKV projection, the dual norm/rope/KV-store, the
    MSA indexer, the MSA decode, the o_proj, the qshmem allreduce, the
    residual add and the norm -- as ONE launch at ANY row count (the
    kernel branches on the carrier's ROWS: the decode band runs the
    per-row GEMV path; larger rows the tiled path). The carrier is a
    runtime graph input the HOST packs per batch (rows, the layer slot,
    the indexer dispatch numbers, the norm epsilons); the op's parameters
    carry only the per-rank identity and the widths.
    """

    @staticmethod
    def execute[
        rank_id: Int,
        num_ranks: Int,
        hidden: Int,
        combined: Int,
        q_dim: Int,
        iq_dim: Int,
        num_cores: Int = DRAGONFLY_NUM_CORES,
        weight_offset: Float32 = 0.0,
    ](
        seg_out: Some[Output & Tensor],
        norm_out: Some[Output & Tensor],
        a: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        oproj_w: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        iq_gamma: Some[Input & Tensor],
        ik_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        kv_lut: Some[Input & Tensor],
        kv_scales_lut: Some[Input & Tensor],
        idx_pool: Some[MutableInput & Tensor],
        idx_lut: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        idx_cache_lengths: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        proj: Some[MutableInput & Tensor],
        q_out: Some[MutableInput & Tensor],
        iq_out: Some[MutableInput & Tensor],
        score: Some[MutableInput & Tensor],
        selections: Some[MutableInput & Tensor],
        attn_out: Some[MutableInput & Tensor],
        ri: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        par: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Validates the operands and launches the segment.

        Raises:
            Error: On a CPU target, on an operand whose shape disagrees with
                the compiled geometry, on a scratch region too small for the
                rows, or if the launch fails.
        """
        comptime assert conforms_to(type_of(seg_out), TileTensorable)
        comptime assert conforms_to(type_of(norm_out), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(oproj_w), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(iq_gamma), TileTensorable)
        comptime assert conforms_to(type_of(ik_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(kv_lut), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales_lut), TileTensorable)
        comptime assert conforms_to(type_of(idx_pool), TileTensorable)
        comptime assert conforms_to(type_of(idx_lut), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(idx_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(proj), TileTensorable)
        comptime assert conforms_to(type_of(q_out), TileTensorable)
        comptime assert conforms_to(type_of(iq_out), TileTensorable)
        comptime assert conforms_to(type_of(score), TileTensorable)
        comptime assert conforms_to(type_of(selections), TileTensorable)
        comptime assert conforms_to(type_of(attn_out), TileTensorable)
        comptime assert conforms_to(type_of(ri), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(par), TileTensorable)
        comptime assert type_of(seg_out).dtype == DType.float16
        comptime assert type_of(seg_out).rank == 2
        comptime assert type_of(norm_out).dtype == DType.float16
        comptime assert type_of(norm_out).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(qkv_w).dtype == DType.uint16
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(oproj_w).dtype == DType.uint16
        comptime assert type_of(oproj_w).rank == 2
        comptime assert type_of(freqs).dtype == DType.float32
        comptime assert type_of(freqs).rank == 2
        comptime assert type_of(q_gamma).dtype == DType.float16
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).dtype == DType.float16
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(iq_gamma).dtype == DType.float16
        comptime assert type_of(iq_gamma).rank == 1
        comptime assert type_of(ik_gamma).dtype == DType.float16
        comptime assert type_of(ik_gamma).rank == 1
        comptime assert type_of(kv_blocks).dtype == DType.int8
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_scales).dtype == DType.float16
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(kv_lut).dtype == DType.uint32
        comptime assert type_of(kv_lut).rank == 2
        comptime assert type_of(kv_scales_lut).dtype == DType.uint32
        comptime assert type_of(kv_scales_lut).rank == 2
        comptime assert type_of(idx_pool).dtype == DType.float16
        comptime assert type_of(idx_pool).rank == 6
        comptime assert type_of(idx_lut).dtype == DType.uint32
        comptime assert type_of(idx_lut).rank == 2
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(idx_cache_lengths).dtype == DType.uint32
        comptime assert type_of(idx_cache_lengths).rank == 1
        comptime assert type_of(row_offsets).dtype == DType.uint32
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(proj).dtype == DType.float16
        comptime assert type_of(proj).rank == 1
        comptime assert type_of(q_out).dtype == DType.float16
        comptime assert type_of(q_out).rank == 1
        comptime assert type_of(iq_out).dtype == DType.float16
        comptime assert type_of(iq_out).rank == 1
        comptime assert type_of(score).dtype == DType.float32
        comptime assert type_of(score).rank == 1
        comptime assert type_of(selections).dtype == DType.uint32
        comptime assert type_of(selections).rank == 1
        comptime assert type_of(attn_out).dtype == DType.float16
        comptime assert type_of(attn_out).rank == 1
        comptime assert type_of(ri).dtype == DType.float16
        comptime assert type_of(ri).rank == 2
        comptime assert type_of(gamma).dtype == DType.float16
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(par).dtype == DType.int32
        comptime assert type_of(par).rank == 1
        comptime num_q_heads = q_dim // _SEG_HEAD_SIZE
        comptime assert (
            q_dim == 8 * _SEG_HEAD_SIZE
        ), "minimax_attn_segment: compiled for 8 query heads"
        comptime assert (
            iq_dim == _SEG_IQ_HEADS * _SEG_HEAD_SIZE
        ), "minimax_attn_segment: compiled for 4 IndexQ heads"
        comptime assert combined == (
            q_dim
            + (2 * _SEG_KV_HEADS + _SEG_IK_HEADS) * _SEG_HEAD_SIZE
            + iq_dim
        ), "minimax_attn_segment: compiled for one KV head per shard"
        comptime if ctx.target.is_cpu():
            raise Error(
                "minimax_attn_segment: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var rows = Int(a.shape()[0].value())
        if rows < 1:
            raise Error("minimax_attn_segment: rows must be positive")
        _require_dim[1](a, hidden, "the hidden width")
        _require_dim[0](seg_out, rows, "seg_out's rows")
        _require_dim[1](seg_out, hidden, "seg_out's width")
        _require_dim[0](norm_out, rows, "norm_out's rows")
        _require_dim[1](norm_out, hidden, "norm_out's width")
        _require_dim[0](ri, rows, "ri's rows")
        _require_dim[1](ri, hidden, "ri's width")
        # The packed MXFP6 grids: `ceildiv(N, 32)` row tiles of
        # `ceildiv(K, 128)` chunks, two bytes a uint16 element.
        comptime _CHUNK_U16 = Int(MXFP6_NUM_BYTES_PER_CHUNK) // 2
        _require_dim[0](qkv_w, ceildiv(combined, 32), "qkv_w's row tiles")
        _require_dim[1](
            qkv_w, ceildiv(hidden, 128) * _CHUNK_U16, "qkv_w's row width"
        )
        _require_dim[0](oproj_w, ceildiv(hidden, 32), "oproj_w's row tiles")
        _require_dim[1](
            oproj_w, ceildiv(q_dim, 128) * _CHUNK_U16, "oproj_w's row width"
        )
        _require_dim[0](q_gamma, _SEG_HEAD_SIZE, "q_gamma's width")
        _require_dim[0](k_gamma, _SEG_HEAD_SIZE, "k_gamma's width")
        _require_dim[0](iq_gamma, _SEG_HEAD_SIZE, "iq_gamma's width")
        _require_dim[0](ik_gamma, _SEG_HEAD_SIZE, "ik_gamma's width")
        _require_dim[0](gamma, hidden, "gamma's width")
        # The pools: [pages, planes, layers, page_size, heads, head_size],
        # the scale ring [pages, 2, layers, page_size, heads, blocks].
        _require_dim[1](kv_blocks, 2, "kv_blocks' plane count")
        _require_dim[3](kv_blocks, _SEG_PAGE, "kv_blocks' page size")
        _require_dim[4](kv_blocks, _SEG_KV_HEADS, "kv_blocks' head count")
        _require_dim[5](kv_blocks, _SEG_HEAD_SIZE, "kv_blocks' head size")
        _require_dim[1](kv_scales, 2, "kv_scales' plane count")
        _require_dim[2](
            kv_scales,
            Int(kv_blocks.shape()[2].value()),
            "kv_scales' layer count",
        )
        _require_dim[3](kv_scales, _SEG_PAGE, "kv_scales' page size")
        _require_dim[4](kv_scales, _SEG_KV_HEADS, "kv_scales' head count")
        _require_dim[1](idx_pool, 1, "idx_pool's plane count")
        _require_dim[3](idx_pool, _SEG_PAGE, "idx_pool's page size")
        _require_dim[4](idx_pool, _SEG_IK_HEADS, "idx_pool's head count")
        _require_dim[5](idx_pool, _SEG_HEAD_SIZE, "idx_pool's head size")
        var batch = Int(cache_lengths.shape()[0].value())
        if batch > M31ATTN_MAX_BATCH:
            raise Error(
                "minimax_attn_segment: batch ",
                batch,
                " exceeds ",
                M31ATTN_MAX_BATCH,
            )
        _require_dim[0](
            idx_cache_lengths, batch, "idx_cache_lengths' batch size"
        )
        _require_dim[0](row_offsets, batch + 1, "row_offsets' length")
        # The scratch regions at this step's rows. `MODE_DIRECT` never
        # writes `score`, so it holds one word per IndexQ head and row.
        _require_elems(proj, rows * combined, "proj")
        _require_elems(q_out, rows * q_dim, "q_out")
        _require_elems(iq_out, rows * iq_dim, "iq_out")
        _require_elems(score, _SEG_IQ_HEADS * rows, "score")
        _require_elems(
            selections, _SEG_IQ_HEADS * rows * _SEG_TOPK, "selections"
        )
        _require_elems(attn_out, rows * q_dim, "attn_out")

        # The 27 op buffers in kernel-arg order, each at its own size.
        var ops: Array[MutPointer[NoneType, MutAnyOrigin], _NOPS] = [
            _vp[DType.float16](seg_out),
            _vp[DType.float16](norm_out),
            _vp[DType.float16](a),
            _vp[DType.uint16](qkv_w),
            _vp[DType.uint16](oproj_w),
            _vp[DType.float32](freqs),
            _vp[DType.float16](q_gamma),
            _vp[DType.float16](k_gamma),
            _vp[DType.float16](iq_gamma),
            _vp[DType.float16](ik_gamma),
            _vp[DType.int8](kv_blocks),
            _vp[DType.float16](kv_scales),
            _vp[DType.uint32](kv_lut),
            _vp[DType.float16](idx_pool),
            _vp[DType.uint32](idx_lut),
            _vp[DType.uint32](cache_lengths),
            _vp[DType.uint32](idx_cache_lengths),
            _vp[DType.uint32](row_offsets),
            _vp[DType.float16](proj),
            _vp[DType.float16](q_out),
            _vp[DType.float16](iq_out),
            _vp[DType.float32](score),
            _vp[DType.uint32](selections),
            _vp[DType.float16](attn_out),
            _vp[DType.float16](ri),
            _vp[DType.float16](gamma),
            _vp[DType.uint32](kv_scales_lut),
        ]
        var nbytes: Array[Int, _NOPS] = [
            _elems(seg_out) * 2,
            _elems(norm_out) * 2,
            _elems(a) * 2,
            _elems(qkv_w) * 2,
            _elems(oproj_w) * 2,
            _elems(freqs) * 4,
            _elems(q_gamma) * 2,
            _elems(k_gamma) * 2,
            _elems(iq_gamma) * 2,
            _elems(ik_gamma) * 2,
            _elems(kv_blocks),
            _elems(kv_scales) * 2,
            _elems(kv_lut) * 4,
            _elems(idx_pool) * 2,
            _elems(idx_lut) * 4,
            _elems(cache_lengths) * 4,
            _elems(idx_cache_lengths) * 4,
            _elems(row_offsets) * 4,
            _elems(proj) * 2,
            _elems(q_out) * 2,
            _elems(iq_out) * 2,
            _elems(score) * 4,
            _elems(selections) * 4,
            _elems(attn_out) * 2,
            _elems(ri) * 2,
            _elems(gamma) * 2,
            _elems(kv_scales_lut) * 4,
        ]

        m31_attn_segment_rank[
            num_q_heads=num_q_heads,
            num_cores=num_cores,
            weight_offset=weight_offset,
        ](
            ctx,
            ops,
            nbytes,
            _vp[DType.int32](par),
            UInt32(rank_id),
            UInt32(num_ranks),
        )
