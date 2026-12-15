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
"""`attention.glm53.dsa`: one step of a GLM-5.3-Flash DSA layer's
attention, a decode step in one launch.

Target: AI100 (aic100) and AI200 (aic200). Cores, the HMX thread and the VTCM
budget come from the target (`DRAGONFLY_NUM_CORES`, `hmx_thread_id`,
`DRAGONFLY_VTCM_BYTES`); the launch takes the sparse MLA kernel's thread set
(`fa_ragged_paged_thread_mask`), so on aic200 the four HVX threads past the
indexer's lanes only meet the barriers until the attention phase.

A decode step (one token per sequence) of a sparse MLA layer between its
projections and the `w_uv` unfold, as the separate ops compute it (a prefill
step launches their kernels, `dsa_prefill_step`):

```text
latent store      `attention.glm53.mla.store_latent`
ring close        `attention.glm53.indexer.kpool_ring_close`, then `store_pooled`
tail seed         `attention.glm53.indexer.kpool_seed_tail`
qs                head_logits * index_heads^-0.5 * index_head_dim^-0.5
score, top-512    `attention.glm53.indexer.score_topk`
expand            `attention.glm53.indexer.kpool_expand_topk`
sparse attention  `attention.glm53.mla.sparse`
```

Every stage computes what the op it replaces computes, in the same order, so
the outputs, the caches and the tail ring are bit-identical to the separate
ops': the latent RMS norm of `mla_store_latent_kernel`, `_pool_channel` and
`_quantize_pool` of the pool ring, the indexer scorer's matrix thread
(`_scorer_matrix`) and its lanes' widening and head sum, `select_row`, and
the sparse MLA kernel of `_mla_sparse_hmx_entry`.

Up to four phases, separated by barriers over every core:

1. Store. The indexer's lanes (threads 0-3) of all cores deal the sequences:
   each normalizes its token's latent into the latent cache, then either
   closes the pending pool (when the token is its fourth member), quantizes
   and stores it into the index cache, or seeds the token into the ring. A
   sequence whose context holds at most 512 pools selects every position it
   sees, in order, so its lane stores that selection here too.
2. Score. A sequence whose context holds more than 512 pools is split into
   page chunks (`_row_chunks`: enough to give every core a chunk, and few
   enough pools a chunk for one select pass); each (sequence, chunk) unit
   runs on one core as the scorer op runs its unit, HMX thread fetching
   pages and multiplying, lanes widening codes and reducing heads, the scores
   staying in VTCM. Lane 0 then stores them in the sequence's row of a merge
   scratch, at their pools; past `_MAXC` pools it stores the chunk's top-512
   instead, with their scores.
3. Select. A lane per such sequence ranks its pools' scores in one pass, as
   the select op does, or merges its chunks' winners into the top-512, then
   expands them and stores the 2051-wide selection.
4. Attend. Sparse absorbed MLA over the selection, the decode HMX kernel the
   separate op launches, with the same cores per unit.

A step whose sequences all hold at most 512 pools runs phases 1 and 4 only.
Ranking a chunk and merging the winners keeps exactly the separate op's
selection and order: each pool of the row's top-512 (by score, ties to the
smaller pool) is in its chunk's top-512, and the merge ranks the winners by
score with ties in (chunk, rank) order, which is pool order.

Cross-core data moves only by DMA (the index-K and latent caches, the merge
scratch, the selection), and every transfer is waited before the barrier
that publishes it.

The body takes the pool size as a comptime parameter, `kpool` (default 4, the
above). At `kpool` 1, the token-level indexer of a DSA model without pooling,
it runs phases 1 to 3 only: phase 1 rotates each token's index key and query
and stores the key (`rope_store_token`), with no pool ring, the select keeps
2048 tokens with no expansion, a select pass ranks up to 32768 keys
(`glm53_index_sel_maxc`), so one merge of 16 chunks covers 524,288 tokens;
a sequence of up to `GLM53_INDEX_TOKEN_MAX_KEYS` (1,048,576) splits into up to
32 chunks, whose winners merge in two levels (`_merge_groups`), and the merge
rows and the cross-core ranking are sized for that (`_Dc`). The selection
holds each kept token's physical row of the latent cache, `block_id *
GLM53_MLA_PAGE + offset` through `latent_lut` (`MlaCacheRows`), -1 on an
unmapped page, as B200's indexer writes it for sparse MLA. The caller stores
the latent row and attends.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.atomic import Atomic
from std.bit import log2_floor
from std.ffi import _get_global_or_null, external_call
from std.math import ceildiv, iota
from std.math import min as vmin
from std.memory import stack_allocation
from std.memory.alloc import Layout, alloc
from std.utils import StaticTuple

from max.gpu.host import DeviceBuffer, DeviceContext, Dim

from qaic_max import NPUExecutionConfiguration

from qaic_std.qshim import qshim_get_base_vtcm_addr
from qaic_std.sync import _syncht
from qaic_max.sync import sync_threads
from qaic_std.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
)

from .._device import DRAGONFLY
from ..attention.mha_ragged_paged import (
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    sparse_decode_cores_per_unit,
)
from ..attention._mha_per_tile import KV_RING_STAGES
from ..attention.msa_indexer import _Ring, _ctr
from ..attention.msa_indexer_ops import (
    F32x32,
    I32x32,
    KDT_F16,
    SEL_MERGE,
    SEL_TOPK,
    msa_sel_bytes,
    q_cvt,
    _vgather,
    select_finish,
    select_rank_row,
    select_row,
)
from ..pipeline import sync_threads_in_mask_all_nsps
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_std.dma import DMAOps
from .common import NUM_COMPUTE_THREADS
from .indexer import (
    F16Ptr,
    F32Ptr,
    GLM53_INDEX_DIM,
    GLM53_INDEX_HEADS,
    GLM53_INDEX_KPOOL,
    GLM53_INDEX_PAGE,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_ROW,
    GLM53_INDEX_SEL_MAXC,
    glm53_index_sel_maxc,
    GLM53_INDEX_SELECTION_WIDTH,
    GLM53_INDEX_TOPK,
    GLM53_INDEX_ROPE_DIM,
    I32Ptr,
    I8Ptr,
    U32Ptr,
    _LANES,
    _LINE,
    _RING_LINES,
    _ScArgs,
    _ScVtcm,
    _pool_channel,
    _quantize_pool,
    _BS,
    _CODE_BYTES,
    _CODE_EXIT,
    _KL,
    _NK,
    _NR,
    _RK_LINE,
    _RR_LINE,
    _RS_LINE,
    _RW_LINE,
    _SC_BYTES,
    _TOK_STAGE,
    _codes_cvt,
    _head_sum,
    _p,
    _scorer_matrix,
    _sync_lines,
    _unit,
    glm53_index_mnp,
    glm53_index_score_topk,
    glm53_kpool_compress,
    glm53_kpool_expand_topk,
    glm53_kpool_ring_close,
    glm53_kpool_seed_tail,
    glm53_store_pooled,
    rope_store_token,
    GLM53_INDEX_LUT_ROW_BYTES,
    GLM53_INDEX_TOKEN_MAX_KEYS,
    MlaCacheRows,
    physical_row,
    short_physical_rows,
)
from .mla import (
    GLM53_MLA_LATENT_DIM,
    GLM53_MLA_PAGE,
    GLM53_MLA_SELECTION_WIDTH,
    _normalize_rows,
    mla_sparse_attention,
    mla_store_latent,
)

comptime _H = GLM53_INDEX_HEADS
comptime _D = GLM53_INDEX_DIM
comptime _KP = GLM53_INDEX_KPOOL
comptime _TOPK = GLM53_INDEX_POOL_TOPK
comptime _PPP = GLM53_INDEX_PAGE // GLM53_INDEX_KPOOL
"""Pools per index page, the scorer's block."""
comptime _LAT = GLM53_MLA_LATENT_DIM
comptime _WIDTH = GLM53_INDEX_SELECTION_WIDTH
comptime _SCORER_N = _H
"""The scorer's unit width at one query per unit: 32 folded rows."""

comptime _MAXC = GLM53_INDEX_SEL_MAXC
"""Pools a chunk holds at most: one select pass ranks them."""
comptime _NCH_MAX = _MAXC // _TOPK
"""Chunks a sequence splits into at most: their winners fit one merge."""
comptime _MERGE_STRIDE = 2 * _NCH_MAX * _TOPK
"""A sequence's merge row, in words: `nch * 512` scores, then as many pool
ids."""

comptime _MASK = fa_ragged_paged_thread_mask[n_kv_heads=1]()
"""The launch's thread set, the sparse MLA kernel's."""
comptime _HMX = Int(hmx_thread_id())
comptime _ATTN_RING = KV_RING_STAGES + 1
"""K/V ring slots of the attention phase; see `dsa_decode_core_body`."""

comptime _F16 = 2
comptime _F32 = 4
comptime _HALF_LANES = 64
"""fp16 lanes of one HVX vector."""


# ===----------------------------------------------------------------------=== #
# VTCM layout, bytes from the base. Each phase reuses it from the start.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _al(x: Int) -> Int:
    return (x + 2047) // 2048 * 2048


comptime _STORE_BASE = 4096
"""Phase 1, a slot per lane: the token's inputs, the ring row, the pool
quantizer's stage."""
comptime _ST_LAT_IN = 0
comptime _ST_LAT_OUT = _ST_LAT_IN + _LAT * _F16
comptime _ST_GAMMA = _ST_LAT_OUT + _LAT * _F16
comptime _ST_K = _ST_GAMMA + _LAT * _F16
comptime _ST_GATE = _ST_K + _D * _F16
comptime _ST_APE = _ST_GATE + _D * _F16
comptime _ST_RING = _ST_APE + _KP * _D * _F32
comptime _ST_RING_BYTES = 2 * _KP * _D * _F16
comptime _ST_QUANT = _ST_RING + _ST_RING_BYTES
"""`_quantize_pool`'s stage: key, codes at +256, scale at +384."""
comptime _ST_SCALES = _ST_QUANT + 512
"""The pool's scale once per member row."""
comptime _ST_SEL = _al(_ST_SCALES + 128)
"""A short row's selection, whole vectors."""
comptime _SEL_VECTORS = ceildiv(_WIDTH, 32)
comptime _ST_SLOT = _al(_ST_SEL + _SEL_VECTORS * 128)

comptime _SC_META = 1024
"""Phase 2: one unit's `input_row_offsets`, `cache_lengths` and `qs`, past
the HMX bias the scorer initializes at the base and below its own layout."""
comptime _SC_IRO = _SC_META
comptime _SC_CL = _SC_META + 128
comptime _SC_QS = _SC_META + 256
comptime _SC_SCORES = _al(_ScVtcm[_SCORER_N].BYTES)
comptime _SC_IDS = _al(_SC_SCORES + _MAXC * _F32)
comptime _SC_CAND = _al(_SC_IDS + _TOPK * _F32)
comptime _SC_WIN = _al(_SC_CAND + msa_sel_bytes(_MAXC))
"""The chunk's winners: 512 scores, then 512 pool ids."""
comptime _SC_END = _al(_SC_WIN + 2 * _TOPK * _F32)

comptime _SE_BASE = 4096
"""Phase 3, a slot per lane: the select's candidates, the merge row, the
pool ids and the selection row."""
comptime _SE_CAND = 0
comptime _SE_ROW = _al(_SE_CAND + msa_sel_bytes(_MAXC))
comptime _SE_IDS = _al(_SE_ROW + _MERGE_STRIDE * _F32)
comptime _SE_SEL = _al(_SE_IDS + _TOPK * _F32)
comptime _SE_SLOT = _al(_SE_SEL + _WIDTH * _F32)
comptime _SE_RK = 5 * _MAXC * _F32
"""Where `select_row`'s ranks lie in its scratch (`_SE_CAND`)."""

comptime _XCHG_WORDS = 2048
"""The merge scratch's tail: the cross-core ranking's exchange. The select's
state and the kept keys (at most 19 vectors) go out in `_XCHG_KS`, the ranks
come back in `_XCHG_RK`."""
comptime _XCHG_RK = 4096
comptime _XCHG_KS_LINES = 20


struct _Dc[kpool: Int]:
    """The sizes and VTCM layout the phases take at pool size `kpool`: at 4
    (GLM-5.3-Flash) the module's constants above, at 1 (the token-level
    indexer, one key a token) a top-2048 selection with no expansion."""

    comptime TOPK = GLM53_INDEX_TOPK // Self.kpool
    """Keys a row keeps: pools, or tokens at `kpool` 1."""
    comptime MAXC = glm53_index_sel_maxc(Self.kpool)
    """Keys a chunk holds at most: one select pass ranks them."""
    comptime WIDTH = GLM53_INDEX_TOPK + Self.kpool - 1
    """The selection's width: the kept pools' positions and the tail."""
    comptime ROW = _D // Self.kpool
    """Index-K cache bytes a page row holds."""
    comptime NCH_MAX = Self.MAXC // Self.TOPK
    comptime MERGE_STRIDE = 2 * Self.NCH_MAX * Self.TOPK
    """Words of one merge: `NCH_MAX` chunks' winners, scores then ids."""
    comptime NCH_LIMIT = Self.NCH_MAX if Self.kpool == _KP else ceildiv(
        GLM53_INDEX_TOKEN_MAX_KEYS, Self.MAXC
    )
    """Chunks a sequence splits into at most. Past `NCH_MAX` (at `kpool` 1)
    the winners of each group of `NCH_MAX` chunks merge first."""
    comptime ROW_WORDS = Self.MERGE_STRIDE if Self.kpool == _KP else (
        2 * Self.NCH_LIMIT * Self.TOPK
        + 2 * ceildiv(Self.NCH_LIMIT, Self.NCH_MAX) * Self.TOPK
    )
    """A sequence's merge row in DDR: its chunks' winners, then (at `kpool`
    1) the groups' winners."""
    comptime ST_SEL = _ST_SEL if Self.kpool == _KP else _al(_TOK_STAGE)
    """Phase 1 at `kpool` 1: `rope_store_token`'s stage, then the row's
    selection."""
    comptime SEL_VECTORS = ceildiv(Self.WIDTH, 32)
    comptime ST_SLOT = _al(Self.ST_SEL + Self.SEL_VECTORS * 128)
    comptime SC_IDS = _al(_SC_SCORES + Self.MAXC * _F32)
    comptime SC_CAND = _al(Self.SC_IDS + Self.TOPK * _F32)
    comptime SC_WIN = _al(Self.SC_CAND + msa_sel_bytes(Self.MAXC))
    comptime SC_END = _al(Self.SC_WIN + 2 * Self.TOPK * _F32)
    comptime SE_ROW = _al(_SE_CAND + msa_sel_bytes(Self.MAXC))
    comptime SE_RK = 5 * Self.MAXC * _F32
    comptime SE_IDS = _al(Self.SE_ROW + Self.MERGE_STRIDE * _F32)
    comptime SE_SEL = _al(Self.SE_IDS + Self.TOPK * _F32)
    comptime SE_LUT = _al(Self.SE_SEL + Self.WIDTH * _F32)
    """At `kpool` 1: the request's MLA page-table row (`physical_row`)."""
    comptime SE_SLOT = (
        Self.SE_LUT if Self.kpool
        == _KP else _al(Self.SE_LUT + GLM53_INDEX_LUT_ROW_BYTES + 128)
    )
    comptime XCHG_KS_LINES = (
        _XCHG_KS_LINES if Self.kpool == _KP else Self.TOPK // 32 + 4
    )
    """The exchange's state line and kept-key vectors: `select_row` keeps at
    most `TOPK + 32` candidates, rounded up to vectors."""
    comptime XCHG_RK = (
        _XCHG_RK if Self.kpool == _KP else Self.XCHG_KS_LINES * 128
    )
    comptime XCHG_WORDS = (
        _XCHG_WORDS if Self.kpool
        == _KP else (Self.XCHG_RK + (Self.XCHG_KS_LINES - 1) * 128) // _F32
    )


@inline(.always)
def _vt(offset: Int) -> Int:
    return Int(qshim_get_base_vtcm_addr()) + offset


@inline(.always)
def _dma(tid: Int, dst: Int, src: Int, size: Int) -> UInt32:
    """Submits a `size`-byte copy from `src` to `dst`; returns its handle."""
    return DMAOps.submit_linear_copy(
        UInt32(tid),
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=src),
        size,
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=dst),
        UInt32(0),
    )


@inline(.always)
def _copy(tid: Int, dst: Int, src: Int, size: Int):
    _ = DMAOps.wait(_dma(tid, dst, src, size))


@inline(.always)
def _core_barrier(tid: Int):
    sync_threads[Int(_MASK)](UInt32(tid))


@inline(.always)
def _grid_barrier[num_cores: Int](tid: Int):
    """Every launched thread of every core; the HMX thread is each core's
    delegate."""
    sync_threads_in_mask_all_nsps[_MASK](
        UInt32(tid), UInt32((1 << num_cores) - 1)
    )


@inline(.always)
def _visible_pools[kpool: Int = _KP](cache_length: Int) -> Int:
    """Pools (keys of `kpool` tokens) a decode token sees: the complete ones
    of its context and itself."""
    return (cache_length + 1) // kpool


@inline(.always)
def _row_chunks[
    kpool: Int = _KP
](pools: Int, long_rows: Int, num_cores: Int) -> Int:
    """Page chunks a sequence of `pools` scored pools splits into: one per
    core its share of the cores gives it, at least enough that a chunk holds
    at most `MAXC` pools, at most one per key block (`_PPP` keys) and
    `NCH_LIMIT`."""
    var pages = ceildiv(pools, _PPP)
    var spread = ceildiv(num_cores, long_rows)
    var needed = ceildiv(pages, _Dc[kpool].MAXC // _PPP)
    return min(max(spread, needed), pages, _Dc[kpool].NCH_LIMIT)


@inline(.always)
def _chunk_pages(pools: Int, chunks: Int, chunk: Int) -> Tuple[Int, Int]:
    """`[first, end)` pages of chunk `chunk`, as the scorer's `_unit` cuts
    them."""
    var pages = ceildiv(pools, _PPP)
    var per = ceildiv(pages, chunks)
    var first = chunk * per
    return (first, min(first + per, pages))


@fieldwise_init
struct DsaDecodeArgs(TrivialRegisterPassable):
    """The step's device addresses and sizes, built on the host."""

    var latent: Int
    """`[B, 512]` fp16: `kv_a_proj_with_mqa`'s output."""
    var gamma: Int
    """`[512]` fp16: `kv_a_layernorm.weight`."""
    var latent_cache: Int
    var latent_lut: Int
    var latent_max_pages: Int
    var latent_layers: Int
    var q_latent: Int
    """`[B, H, 512]` fp16: `q_nope @ w_uk`."""
    var output: Int
    """`[B, H, 512]` fp16: `out_lat`."""
    var index_q: Int
    """`[B, 32, 128]` fp16: `wq_b`'s output."""
    var head_logits: Int
    """`[B, 32]` fp32: `weights_proj`'s output."""
    var k: Int
    """`[B, 128]` fp16: `k_norm(wk(x))`."""
    var gate: Int
    """`[B, 128]` fp16: `index_kpool_compress_gate`'s output."""
    var ape: Int
    """`[4, 128]` fp32; at `kpool` 1 the `[positions, 64]` fp16 RoPE table
    instead (cos/sin pairs), as there is no pool position bias."""
    var tail: Int
    """The pool ring; at `kpool` 1 the latent cache's block count instead
    (`MlaCacheRows`: a page-table entry at or above it is unmapped), as there
    is no ring."""
    var slot_idx: Int
    var codes: Int
    var scales: Int
    var index_lut: Int
    var index_max_pages: Int
    var index_layers: Int
    var row_offsets: Int
    var cache_lengths: Int
    var merge: Int
    var selection: Int
    var layer_idx: Int
    var batch: Int
    var qs_head_scale: Float32
    var qs_dim_scale: Float32
    var epsilon: Float32


# ===----------------------------------------------------------------------=== #
# Phase 1: latent store and pool ring.
# ===----------------------------------------------------------------------=== #


comptime _CLOSE_GROUP = 32
"""Channels `_close_pool` widens at once: one fp32 vector per operand."""


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _close_pool(stage: Int, ape: F32Ptr, tail: F16Ptr, k: F16Ptr, gate: F16Ptr):
    """The closing pool's fp16 key at `stage` (VTCM), as
    `_kpool_ring_close_kernel` computes it: `_pool_channel` per channel over
    the ring's three members, then this token.

    The members' gate logits, keys and `ape` rows move to a stack buffer as
    whole vectors (fp16 widens to fp32 exactly), so the per-channel scalar
    loads hit the data cache instead of costing a VTCM access each. The
    arithmetic is the separate kernel's, on the same values."""
    comptime G = _CLOSE_GROUP
    var buf = stack_allocation[3 * _KP * G, Float32, alignment=128]()
    var keys = stack_allocation[_D, Float16, alignment=128]()
    comptime for g in range(0, _D, G):
        comptime for m in range(_KP):
            buf.unsafe_offset(m * G).unsafe_store[alignment=128](
                ape.unsafe_load[width=G, alignment=128](m * _D + g)
            )
            var logit: F32x32
            var key: F32x32
            comptime if m < _KP - 1:
                logit = tail.unsafe_load[width=G, alignment=64](
                    (_KP + m) * _D + g
                ).cast[DType.float32]()
                key = tail.unsafe_load[width=G, alignment=64](m * _D + g).cast[
                    DType.float32
                ]()
            else:
                logit = gate.unsafe_load[width=G, alignment=64](g).cast[
                    DType.float32
                ]()
                key = k.unsafe_load[width=G, alignment=64](g).cast[
                    DType.float32
                ]()
            buf.unsafe_offset((_KP + m) * G).unsafe_store[alignment=128](logit)
            buf.unsafe_offset((2 * _KP + m) * G).unsafe_store[alignment=128](
                key
            )
        for c in range(G):
            var l = StaticTuple[Float32, _KP](fill=0)
            var v = StaticTuple[Float32, _KP](fill=0)
            comptime for m in range(_KP):
                l[m] = buf.unsafe_load[volatile=True](
                    (_KP + m) * G + c
                ) + buf.unsafe_load[volatile=True](m * G + c)
                v[m] = buf.unsafe_load[volatile=True]((2 * _KP + m) * G + c)
            keys.unsafe_store(
                g + c,
                Float16(
                    _pool_channel(
                        l[0], l[1], l[2], l[3], v[0], v[1], v[2], v[3]
                    )
                ),
            )
    comptime for c in range(0, _D, _HALF_LANES):
        F16Ptr(unsafe_from_address=stage).unsafe_store[alignment=128](
            c, keys.unsafe_load[width=_HALF_LANES, alignment=128](c)
        )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _store_row(a: DsaDecodeArgs, b: Int, lane: Int):
    """Sequence `b`'s token: its normalized latent into the latent cache,
    then its pool ring step, as `mla_store_latent_kernel`,
    `_kpool_ring_close_kernel` with `_store_pooled_kernel`, and
    `_kpool_seed_tail_kernel` do it. A sequence of at most 512 visible pools
    also stores its selection here."""
    var slot = _vt(_STORE_BASE + lane * _ST_SLOT)
    var cache_length = Int(
        U32Ptr(unsafe_from_address=a.cache_lengths).unsafe_load(b)
    )
    var members = cache_length % _KP
    var closes = members == _KP - 1
    var ring = (
        a.tail
        + Int(U32Ptr(unsafe_from_address=a.slot_idx).unsafe_load(b))
        * _ST_RING_BYTES
    )

    var h0 = _dma(
        lane, slot + _ST_LAT_IN, a.latent + b * _LAT * _F16, _LAT * _F16
    )
    var h1 = _dma(lane, slot + _ST_GAMMA, a.gamma, _LAT * _F16)
    var h2 = _dma(lane, slot + _ST_K, a.k + b * _D * _F16, _D * _F16)
    var h3 = _dma(lane, slot + _ST_GATE, a.gate + b * _D * _F16, _D * _F16)
    var h_ape = UInt32(0)
    var h_ring = UInt32(0)
    if closes:
        h_ape = _dma(lane, slot + _ST_APE, a.ape, _KP * _D * _F32)
        h_ring = _dma(lane, slot + _ST_RING, ring, _ST_RING_BYTES)
    # A row of at most 512 pools selects every position it sees, in order
    # (what `_select_row` builds for it), so it needs no select phase.
    var visible = cache_length + 1
    var short = visible // _KP <= _TOPK
    if short:
        var sel = I32Ptr(unsafe_from_address=slot + _ST_SEL)
        comptime for v in range(_SEL_VECTORS):
            var col = iota[DType.int32, 32]() + Int32(v * 32)
            sel.unsafe_store[alignment=128](
                v * 32, col.lt(I32x32(Int32(visible))).select(col, I32x32(-1))
            )
    _ = DMAOps.wait(h0)
    _ = DMAOps.wait(h1)
    _ = DMAOps.wait(h2)
    _ = DMAOps.wait(h3)
    if closes:
        _ = DMAOps.wait(h_ape)
        _ = DMAOps.wait(h_ring)
    var h_sel = UInt32(0)
    if short:
        h_sel = _dma(
            lane,
            a.selection + b * _WIDTH * _F32,
            slot + _ST_SEL,
            _WIDTH * _F32,
        )

    # The latent through `mla_store_latent`'s own row helper. The vector
    # form lowers the gamma product to a qf16 multiply, which can lose fp16
    # subnormal results.
    var lat_in = F16Ptr(unsafe_from_address=slot + _ST_LAT_IN)
    var lat_out = F16Ptr(unsafe_from_address=slot + _ST_LAT_OUT)
    var gamma = F16Ptr(unsafe_from_address=slot + _ST_GAMMA)
    _normalize_rows(lat_in, lat_out, gamma, 0, 1, _LAT, a.epsilon)
    var lut = U32Ptr(unsafe_from_address=a.latent_lut)
    var block = Int(
        lut.unsafe_load(b * a.latent_max_pages + cache_length // GLM53_MLA_PAGE)
    )
    var row = (
        (block * a.latent_layers + a.layer_idx) * GLM53_MLA_PAGE
        + cache_length % GLM53_MLA_PAGE
    ) * _LAT
    var h_lat = _dma(
        lane, a.latent_cache + row * _F16, slot + _ST_LAT_OUT, _LAT * _F16
    )

    var k = F16Ptr(unsafe_from_address=slot + _ST_K)
    var gate = F16Ptr(unsafe_from_address=slot + _ST_GATE)
    if closes:
        var stage = slot + _ST_QUANT
        _close_pool(
            stage,
            F32Ptr(unsafe_from_address=slot + _ST_APE),
            F16Ptr(unsafe_from_address=slot + _ST_RING),
            k,
            gate,
        )
        _quantize_pool(stage)
        var scale = F16Ptr(unsafe_from_address=stage + 384).unsafe_load(0)
        var scales = F16Ptr(unsafe_from_address=slot + _ST_SCALES)
        comptime for m in range(_KP):
            scales.unsafe_store(m, scale)
        var pool = cache_length // _KP
        var page = Int(
            U32Ptr(unsafe_from_address=a.index_lut).unsafe_load(
                b * a.index_max_pages + pool // _PPP
            )
        )
        var code_page = a.index_layers * GLM53_INDEX_PAGE * GLM53_INDEX_ROW
        var scale_page = a.index_layers * GLM53_INDEX_PAGE * _F16
        var hc = _dma(
            lane,
            a.codes
            + page * code_page
            + a.layer_idx * GLM53_INDEX_PAGE * GLM53_INDEX_ROW
            + (pool % _PPP) * _D,
            stage + 256,
            _D,
        )
        _copy(
            lane,
            a.scales
            + page * scale_page
            + a.layer_idx * GLM53_INDEX_PAGE * _F16
            + (pool % _PPP) * _KP * _F16,
            slot + _ST_SCALES,
            _KP * _F16,
        )
        _ = DMAOps.wait(hc)
    else:
        var hk = _dma(lane, ring + members * _D * _F16, slot + _ST_K, _D * _F16)
        _copy(
            lane,
            ring + (_KP + members) * _D * _F16,
            slot + _ST_GATE,
            _D * _F16,
        )
        _ = DMAOps.wait(hk)
    _ = DMAOps.wait(h_lat)
    if short:
        _ = DMAOps.wait(h_sel)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _store_token_row(a: DsaDecodeArgs, b: Int, lane: Int):
    """Sequence `b`'s token at `kpool` 1: RoPE on its index key and query
    heads (the query in place) and the key's int8 row into the index-K cache
    (`rope_store_token`). A sequence of at most 2048 visible tokens selects
    them all, in order, and stores that selection here too. The latent row is
    the caller's (`kpool` 1 runs the indexer phases only). The selection
    holds physical rows of the latent cache (`MlaCacheRows`)."""
    comptime C = _Dc[1]
    var slot = _vt(_STORE_BASE + lane * C.ST_SLOT)
    var pos = Int(U32Ptr(unsafe_from_address=a.cache_lengths).unsafe_load(b))
    var visible = pos + 1
    var short = visible <= C.TOPK
    var h_sel = UInt32(0)
    if short:
        var rows = MlaCacheRows(a.latent_lut, a.latent_max_pages, a.tail)
        short_physical_rows[C.SEL_VECTORS](
            I32Ptr(unsafe_from_address=slot + C.ST_SEL),
            visible,
            rows.page_table(b),
            rows.table_pages(),
            rows.blocks(),
        )
        h_sel = _dma(
            lane,
            a.selection + b * C.WIDTH * _F32,
            slot + C.ST_SEL,
            C.WIDTH * _F32,
        )
    var page = Int(
        U32Ptr(unsafe_from_address=a.index_lut).unsafe_load(
            b * a.index_max_pages + pos // GLM53_INDEX_PAGE
        )
    )
    var at = pos % GLM53_INDEX_PAGE
    rope_store_token(
        lane,
        slot,
        a.index_q + b * _H * _D * _F16,
        a.k + b * _D * _F16,
        a.ape + pos * GLM53_INDEX_ROPE_DIM * _F16,
        a.codes
        + (page * a.index_layers + a.layer_idx) * GLM53_INDEX_PAGE * C.ROW
        + at * C.ROW,
        a.scales
        + ((page * a.index_layers + a.layer_idx) * GLM53_INDEX_PAGE + at)
        * _F16,
    )
    if short:
        _ = DMAOps.wait(h_sel)


# ===----------------------------------------------------------------------=== #
# Phase 2: score each chunk, keep its top-512.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _long_rows[kpool: Int = _KP](a: DsaDecodeArgs) -> Int:
    """Sequences with more than `TOPK` (512 pools, 2048 tokens) visible
    keys."""
    var cl = U32Ptr(unsafe_from_address=a.cache_lengths)
    var count = 0
    for b in range(a.batch):
        if _visible_pools[kpool](Int(cl.unsafe_load(b))) > _Dc[kpool].TOPK:
            count += 1
    return count


@inline(.always)
def _chunk_winners[
    kpool: Int = _KP
](a: DsaDecodeArgs, b: Int, chunk: Int, chunks: Int, pools: Int, tid: Int):
    """The chunk's top `TOPK` by score, ties to the smaller key, from the
    scores in VTCM, into sequence `b`'s merge row (-1 and the lowest score
    past them)."""
    comptime C = _Dc[kpool]
    var span = _chunk_pages(pools, chunks, chunk)
    var first = span[0] * _PPP
    var count = max(0, min(span[1] * _PPP, pools) - first)
    var ids = I32Ptr(unsafe_from_address=_vt(C.SC_IDS))
    var scores = F32Ptr(unsafe_from_address=_vt(_SC_SCORES))
    var win_scores = F32Ptr(unsafe_from_address=_vt(C.SC_WIN))
    var win_ids = I32Ptr(unsafe_from_address=_vt(C.SC_WIN + C.TOPK * _F32))
    if count > 0:
        _ = select_row[SEL_TOPK, C.MAXC](
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=_vt(C.SC_CAND)
            ),
            scores.unsafe_bitcast[Int32](),
            ids,
            count,
            C.TOPK,
        )
    for j in range(C.TOPK):
        var id = Int(ids.unsafe_load(j)) if count > 0 else -1
        if id >= 0:
            win_scores.unsafe_store(j, scores.unsafe_load(id))
            win_ids.unsafe_store(j, Int32(first + id))
        else:
            win_scores.unsafe_store(j, Float32.min)
            win_ids.unsafe_store(j, Int32(-1))
    var row = a.merge + b * C.ROW_WORDS * _F32
    var at_scores = row + chunk * C.TOPK * _F32
    var at_ids = row + (chunks + chunk) * C.TOPK * _F32
    comptime if kpool != _KP:
        # Each group of `NCH_MAX` chunks is its own block, its scores then its
        # ids (`_merge_groups`); a sequence of one group has one block.
        var g = chunk // C.NCH_MAX
        var ng = min(C.NCH_MAX, chunks - g * C.NCH_MAX)
        var block = row + 2 * g * C.NCH_MAX * C.TOPK * _F32
        at_scores = block + (chunk - g * C.NCH_MAX) * C.TOPK * _F32
        at_ids = block + (ng + chunk - g * C.NCH_MAX) * C.TOPK * _F32
    var h = _dma(tid, at_scores, _vt(C.SC_WIN), C.TOPK * _F32)
    _copy(tid, at_ids, _vt(C.SC_WIN + C.TOPK * _F32), C.TOPK * _F32)
    _ = DMAOps.wait(h)


@inline(.always)
def _chunk_scores[
    kpool: Int = _KP
](a: DsaDecodeArgs, b: Int, chunk: Int, chunks: Int, pools: Int, tid: Int):
    """The chunk's scores from VTCM into sequence `b`'s merge row at their
    pools, for a sequence one select pass ranks (at most `MAXC` pools)."""
    var span = _chunk_pages(pools, chunks, chunk)
    var first = span[0] * _PPP
    var count = min(span[1] * _PPP, pools) - first
    if count > 0:
        _copy(
            tid,
            a.merge + (b * _Dc[kpool].ROW_WORDS + first) * _F32,
            _vt(_SC_SCORES),
            count * _F32,
        )


@inline(.always)
def _page_scales_vector[
    kpool: Int = _KP
](raw_scales: Int, valid: Int) -> F32x32:
    """A key block's 32 scales times 2^7, as `_page_scales` makes them: key
    `j`'s is its first row's, `raw_scales[kpool j]`; 0 at or past `valid`."""
    var rows = _p(raw_scales).unsafe_bitcast[Float16]()
    var firsts: SIMD[DType.float16, 32]
    comptime if kpool == _KP:
        var all_rows = rows.unsafe_load[width=128, alignment=128]()
        firsts = all_rows.deinterleave()[0].deinterleave()[0]
    else:
        comptime assert kpool == 1, "a pool of 1 or 4 tokens"
        firsts = rows.unsafe_load[width=32, alignment=64]()
    var lanes = iota[DType.int32, 32]()
    return lanes.lt(I32x32(Int32(valid))).select(
        firsts.cast[DType.float32]() * F32x32(_CODE_EXIT), F32x32(0)
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _decode_scorer_lanes[
    kpool: Int = _KP
](a: _ScArgs, vtcm: Int, sync: Int, lane: Int, chunk: Int, chunks: Int):
    """`_scorer_lanes` for a unit of one query (decode), its scores in VTCM.

    The lanes still widen each page's codes together, but each page's scale
    vector and scores belong to one lane (page `c` of a group to lane
    `c % 4`), and both move as whole vectors: one load of the page's scale
    rows, one store of its 32 scores. The scorer op's lanes all take the
    page, the only lane with a query does all of its emission, and both run
    a scalar VTCM access per pool. Same products, same arithmetic."""
    comptime V = _ScVtcm[_SCORER_N]
    var rw = _Ring[2, _LANES, 1](sync, _RW_LINE)
    var rk = _Ring[_NK, _LANES, 1](sync, _RK_LINE)
    var rs = _Ring[2, 1, _LANES](sync, _RS_LINE)
    var rr = _Ring[_NR, 1, _LANES](sync, _RR_LINE)
    var sc = vtcm + V.LN + lane * V.LN_SLOT + V.LN_SC
    var u = _unit[_SCORER_N, kpool](a, chunk)
    var cs = u[6]
    var ce = u[7]
    if u[0] == 0 or ce <= cs:
        return
    var kend = u[8]
    rw.wait_free()
    q_cvt[KDT_F16, _H, _D, _SCORER_N](
        _p(vtcm + V.WQ + rw.slot() * V.WQ_SLOT),
        _p(a.q),
        _H,
        lane,
        _LANES,
    )
    rw.publish()
    var w = F32Ptr(unsafe_from_address=a.qs).unsafe_load[
        width=_H, alignment=128
    ]()
    var scores = F32Ptr(unsafe_from_address=a.score)
    for gi in range(ceildiv(ce - cs, _KL)):
        var blk0 = cs + gi * _KL
        rr.wait_filled()
        var raw = vtcm + V.RAW + rr.slot() * V.RAW_SLOT
        for c in range(_KL):
            var blk = blk0 + c
            rk.wait_free()
            if blk < ce:
                var valid = min(_BS, kend - blk * _BS)
                _codes_cvt(
                    vtcm + V.K + rk.slot() * V.K_SLOT,
                    raw + c * _CODE_BYTES,
                    valid,
                    lane,
                )
                if c % _LANES == lane:
                    F32Ptr(unsafe_from_address=sc + c * 128).unsafe_store[
                        alignment=128
                    ](
                        _page_scales_vector[kpool](
                            raw + _KL * _CODE_BYTES + c * _SC_BYTES, valid
                        )
                    )
            rk.publish()
        rr.free()
        for c in range(_KL):
            var blk = blk0 + c
            rs.wait_filled()
            if blk < ce and c % _LANES == lane:
                var scale = F32Ptr(
                    unsafe_from_address=sc + c * 128
                ).unsafe_load[width=32, alignment=128]()
                scores.unsafe_store[alignment=128](
                    blk * _BS,
                    _head_sum(vtcm + V.S + rs.slot() * V.S_SLOT, w) * scale,
                )
            rs.free()
    # The matrix thread loads one group past the last.
    rr.wait_filled()
    rr.free()


@inline(.always)
def _score_phase[
    kpool: Int = _KP
](a: DsaDecodeArgs, long_rows: Int, tid: Int, core: Int, num_cores: Int):
    """Phase 2 on this core: its (sequence, chunk) units in turn. Every
    launched thread runs the loop, so the barriers count alike."""
    comptime C = _Dc[kpool]
    var cl = U32Ptr(unsafe_from_address=a.cache_lengths)
    var units = 0
    for b in range(a.batch):
        var pools = _visible_pools[kpool](Int(cl.unsafe_load(b)))
        if pools > C.TOPK:
            units += _row_chunks[kpool](pools, long_rows, num_cores)
    var sync = _sync_lines()
    var code_page = a.index_layers * GLM53_INDEX_PAGE * C.ROW
    var scale_page = a.index_layers * GLM53_INDEX_PAGE * _F16
    for unit in range(core, units, num_cores):
        var b = 0
        var chunk = unit
        var chunks = 1
        var pools = 0
        for r in range(a.batch):
            var p = _visible_pools[kpool](Int(cl.unsafe_load(r)))
            if p <= C.TOPK:
                continue
            var c = _row_chunks[kpool](p, long_rows, num_cores)
            if chunk < c:
                b = r
                chunks = c
                pools = p
                break
            chunk -= c
        var first_page = _chunk_pages(pools, chunks, chunk)[0]
        # The scorer's rings start at zero, and the previous unit's lanes
        # must be done with the scores and winners before they are reused.
        _core_barrier(tid)
        if tid == 0:
            for i in range(_RING_LINES):
                Atomic[UInt32].store(_ctr(sync + i * _LINE), 0)
            var iro = U32Ptr(unsafe_from_address=_vt(_SC_IRO))
            iro.unsafe_store(0, 0)
            iro.unsafe_store(1, 1)
            U32Ptr(unsafe_from_address=_vt(_SC_CL)).unsafe_store(
                0, cl.unsafe_load(b)
            )
            # `qs`, in the graph's order: times `index_heads^-0.5`, then
            # times `index_head_dim^-0.5`, each rounded to fp32.
            var logits = F32Ptr(unsafe_from_address=a.head_logits)
            var qs = F32Ptr(unsafe_from_address=_vt(_SC_QS))
            for h in range(_H):
                qs.unsafe_store(
                    h,
                    logits.unsafe_load(b * _H + h)
                    * a.qs_head_scale
                    * a.qs_dim_scale,
                )
            _syncht()
        _core_barrier(tid)
        # One unit of the scorer: sequence `b` alone, its chunk `chunk` of
        # `chunks`, scores written from the chunk's first pool at
        # `_SC_SCORES` (row stride 0: the unit has one query).
        var args = _ScArgs(
            a.index_q + b * _H * _D * _F16,
            _vt(_SC_QS),
            a.codes,
            a.scales,
            a.index_lut + b * a.index_max_pages * _F32,
            _vt(_SC_IRO),
            _vt(_SC_CL),
            _vt(_SC_SCORES) - first_page * _PPP * _F32,
            1,
            a.index_max_pages,
            code_page,
            a.layer_idx * GLM53_INDEX_PAGE * C.ROW,
            scale_page,
            a.layer_idx * GLM53_INDEX_PAGE * _F16,
            0,
            chunks,
            1,
        )
        var vtcm = _vt(0)
        if tid == _HMX:
            _scorer_matrix[_SCORER_N, kpool](
                args, vtcm, sync, tid, chunk, chunks
            )
        elif tid < _LANES:
            _decode_scorer_lanes[kpool](args, vtcm, sync, tid, chunk, chunks)
        _core_barrier(tid)
        if tid == 0:
            if pools <= C.MAXC:
                _chunk_scores[kpool](a, b, chunk, chunks, pools, tid)
            else:
                _chunk_winners[kpool](a, b, chunk, chunks, pools, tid)


# ===----------------------------------------------------------------------=== #
# Phase 3: merge, expand.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _xchg[kpool: Int = _KP](a: DsaDecodeArgs) -> Int:
    return a.merge + max(a.batch, 1) * _Dc[kpool].ROW_WORDS * _F32


@inline(.always)
def _publish[kpool: Int = _KP](a: DsaDecodeArgs, slot: Int, state: Int):
    """Phase 1's output for every core: the select's `state` and its kept
    keys, from the scratch at `slot`."""
    comptime C = _Dc[kpool]
    var mv = state >> 1
    var keys = slot + _SE_CAND + (2 * C.MAXC * _F32 if state & 1 != 0 else 0)
    I32Ptr(unsafe_from_address=slot + C.SE_SEL).unsafe_store[alignment=128](
        I32x32(Int32(state))
    )
    var h0 = _dma(0, _xchg[kpool](a), slot + C.SE_SEL, 128)
    var h1 = _dma(0, _xchg[kpool](a) + 128, keys, mv * 128)
    _ = DMAOps.wait(h0)
    _ = DMAOps.wait(h1)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _rank_vector[
    num_cores: Int, kpool: Int = _KP
](a: DsaDecodeArgs, core: Int, lane: Int):
    """This lane's vectors of the single sequence's ranking (a vector a lane,
    over every core's lanes; at `kpool` 1, whose 2048 kept keys outnumber the
    lanes, every `num_cores * _LANES`-th vector), into the exchange."""
    comptime C = _Dc[kpool]
    var slot = _vt(_SE_BASE + lane * C.SE_SLOT)
    var keys = slot + C.SE_ROW
    _copy(lane, keys, _xchg[kpool](a), C.XCHG_KS_LINES * 128)
    var state = Int(I32Ptr(unsafe_from_address=keys).unsafe_load(0))
    var out = slot + C.SE_IDS
    comptime if kpool == _KP:
        comptime assert (
            DRAGONFLY_NUM_CORES * _LANES >= _XCHG_KS_LINES - 1
        ), "every kept vector needs a lane to rank it"
        var ia = core * _LANES + lane
        var mv = state >> 1
        if ia < mv:
            select_rank_row(
                I32Ptr(unsafe_from_address=keys + 128),
                I32Ptr(unsafe_from_address=out - ia * 128),
                mv,
                ia,
            )
            _copy(lane, _xchg(a) + _XCHG_RK + ia * 128, out, 128)
    else:
        var mv = state >> 1
        for ia in range(core * _LANES + lane, mv, num_cores * _LANES):
            select_rank_row(
                I32Ptr(unsafe_from_address=keys + 128),
                I32Ptr(unsafe_from_address=out - ia * 128),
                mv,
                ia,
            )
            _copy(lane, _xchg[kpool](a) + C.XCHG_RK + ia * 128, out, 128)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _merge_groups[
    kpool: Int
](a: DsaDecodeArgs, b: Int, chunks: Int, lane: Int) -> Int:
    """The first merge level of sequence `b`'s `chunks > NCH_MAX` chunk
    winners: each group of `NCH_MAX` chunks ranks to its top `TOPK` by score
    (ties to the earlier candidate, the smaller key), whose scores and ids go
    to the merge row past the chunks' blocks, in group order, as the second
    level's candidates. Returns the group count. Uses the lane's select
    scratch, its row, ids, selection and page-table regions."""
    comptime C = _Dc[kpool]
    var slot = _vt(_SE_BASE + lane * C.SE_SLOT)
    var row = a.merge + b * C.ROW_WORDS * _F32
    var groups = ceildiv(chunks, C.NCH_MAX)
    var top = row + 2 * chunks * C.TOPK * _F32
    var cand = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=slot + _SE_CAND
    )
    var src = I32Ptr(unsafe_from_address=slot + C.SE_ROW)
    var at = I32Ptr(unsafe_from_address=slot + C.SE_IDS)
    var scores = I32Ptr(unsafe_from_address=slot + C.SE_SEL)
    var ids = I32Ptr(unsafe_from_address=slot + C.SE_LUT)
    comptime GONE = Int32(-8388608)
    """-inf: padding to the second level, as is its -1 id."""
    for g in range(groups):
        var n = min(C.NCH_MAX, chunks - g * C.NCH_MAX) * C.TOPK
        _copy(
            lane,
            slot + C.SE_ROW,
            row + 2 * g * C.NCH_MAX * C.TOPK * _F32,
            2 * n * _F32,
        )
        _ = select_row[SEL_TOPK, C.MAXC](cand, src, at, n, C.TOPK)
        for j in range(0, C.TOPK, 32):
            var pos = at.unsafe_load[width=32, alignment=128](j)
            # A -1 lane is not gathered; the select writes padding there.
            _vgather(scores.unsafe_offset(j), src, n, pos)
            _vgather(ids.unsafe_offset(j), src.unsafe_offset(n), n, pos)
            var live = pos.ge(I32x32(0))
            scores.unsafe_store[alignment=128](
                j,
                live.select(
                    scores.unsafe_load[width=32, alignment=128](j),
                    I32x32(GONE),
                ),
            )
            ids.unsafe_store[alignment=128](
                j,
                live.select(
                    ids.unsafe_load[width=32, alignment=128](j), I32x32(-1)
                ),
            )
        var h = _dma(lane, top + g * C.TOPK * _F32, Int(scores), C.TOPK * _F32)
        _copy(
            lane,
            top + (groups + g) * C.TOPK * _F32,
            Int(ids),
            C.TOPK * _F32,
        )
        _ = DMAOps.wait(h)
    return groups


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def token_selection(sel: I32Ptr, ids: I32Ptr):
    """A token-level indexer's `[2048]` selection row at `sel` from its
    top-2048 token ids at `ids` (both VTCM): the ids in order, except that
    an id of -1 (a score that cannot rank) moves past the valid ones, so the
    row ends in -1 as the attention reads it."""
    comptime W = GLM53_INDEX_TOPK
    var least = I32x32(Int32.max)
    comptime for j in range(0, W, 32):
        least = vmin(least, ids.unsafe_load[width=32, alignment=128](j))
    if least.reduce_min() >= 0:
        comptime for j in range(0, W, 32):
            sel.unsafe_store[alignment=128](
                j, ids.unsafe_load[width=32, alignment=128](j)
            )
        return
    var col = 0
    for j in range(W):
        var id = ids.unsafe_load(j)
        if id >= 0:
            sel.unsafe_store(col, id)
            col += 1
    for c in range(col, W):
        sel.unsafe_store(c, Int32(-1))


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _select_row[
    phase: Int, kpool: Int = _KP
](
    a: DsaDecodeArgs,
    b: Int,
    long_rows: Int,
    lane: Int,
    num_cores: Int,
    state: Int = 0,
) -> Int:
    """Sequence `b`'s `[2051]` selection when it has more than 512 visible
    pools, as `_select_rows` and `_expand_kernel` build it: the top-512
    pools, each as its 4 positions, the tail, then -1.

    At most `MAXC` pools rank in one select pass over the scores, as the
    select op ranks them; past it the chunks' winners merge.

    Phase 0 does it all on this lane. The single sequence of a decode step
    instead takes phases 1 and 3 on one lane around `_rank_vector` on every
    core (the ranking is most of the work, a vector of kept candidates at a
    time): phase 1 gathers the kept candidates, publishes them in the merge
    scratch and returns the select's state; phase 3, given that state, takes
    the ranks back and writes the selection.

    At `kpool` 1 the keys are tokens: the selection is the top 2048
    (`token_selection`), with no expansion, as their physical rows of the
    latent cache (`MlaCacheRows`)."""
    comptime C = _Dc[kpool]
    var slot = _vt(_SE_BASE + lane * C.SE_SLOT)
    var ids = I32Ptr(unsafe_from_address=slot + C.SE_IDS)
    var cache_length = Int(
        U32Ptr(unsafe_from_address=a.cache_lengths).unsafe_load(b)
    )
    var visible = cache_length + 1
    var pools = visible // kpool
    var row = I32Ptr(unsafe_from_address=slot + C.SE_ROW)
    var cand = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=slot + _SE_CAND
    )
    comptime if phase == 3:
        var mv = state >> 1
        _copy(
            lane,
            slot + _SE_CAND + C.SE_RK,
            _xchg[kpool](a) + C.XCHG_RK,
            mv * 128,
        )
        if pools <= C.MAXC:
            select_finish[SEL_TOPK, C.MAXC](cand, ids, state, C.TOPK)
        else:
            select_finish[SEL_MERGE, C.MAXC](cand, ids, state, C.TOPK)
    else:
        var out = 0
        if pools <= C.MAXC:
            _copy(
                lane,
                slot + C.SE_ROW,
                a.merge + b * C.ROW_WORDS * _F32,
                pools * _F32,
            )
            out = select_row[SEL_TOPK, C.MAXC, phase == 1](
                cand, row, ids, pools, C.TOPK
            )
        else:
            var chunks = _row_chunks[kpool](pools, long_rows, num_cores)
            comptime if kpool == _KP:
                _copy(
                    lane,
                    slot + C.SE_ROW,
                    a.merge + b * C.ROW_WORDS * _F32,
                    2 * chunks * C.TOPK * _F32,
                )
                out = select_row[SEL_MERGE, C.MAXC, phase == 1](
                    cand, row, ids, chunks * C.TOPK, C.TOPK
                )
            else:
                # Past `NCH_MAX` chunks the second level's candidates are the
                # groups' winners (`_merge_groups`).
                var winners = a.merge + b * C.ROW_WORDS * _F32
                var count = chunks * C.TOPK
                if chunks > C.NCH_MAX:
                    var groups = _merge_groups[kpool](a, b, chunks, lane)
                    winners += 2 * chunks * C.TOPK * _F32
                    count = groups * C.TOPK
                _copy(lane, slot + C.SE_ROW, winners, 2 * count * _F32)
                out = select_row[SEL_MERGE, C.MAXC, phase == 1](
                    cand, row, ids, count, C.TOPK
                )
        comptime if phase == 1:
            _publish[kpool](a, slot, out)
            return out
    comptime if kpool != _KP:
        token_selection(I32Ptr(unsafe_from_address=slot + C.SE_SEL), ids)
        physical_row(
            lane,
            MlaCacheRows(a.latent_lut, a.latent_max_pages, a.tail),
            b,
            visible,
            I32Ptr(unsafe_from_address=slot + C.SE_SEL),
            C.TOPK,
            slot + C.SE_LUT,
        )
        _copy(
            lane,
            a.selection + b * C.WIDTH * _F32,
            slot + C.SE_SEL,
            C.WIDTH * _F32,
        )
        return 0
    var sel = I32Ptr(unsafe_from_address=slot + _SE_SEL)
    var tail_count = visible % _KP
    # More than 512 candidates with finite scores fill all 512 slots, so the
    # pools expand in place, 32 ids to 128 positions a step; a slot left at
    # -1 (a score that cannot rank) takes the separate expand's compaction.
    var least = I32x32(Int32.max)
    comptime for j in range(0, _TOPK, 32):
        least = vmin(least, ids.unsafe_load[width=32, alignment=128](j))
    if least.reduce_min() < 0:
        var col = 0
        for j in range(_TOPK):
            var pid = Int(ids.unsafe_load(j))
            if pid >= 0:
                comptime for m in range(_KP):
                    sel.unsafe_store(col + m, Int32(pid * _KP + m))
                col += _KP
        for i in range(tail_count):
            sel.unsafe_store(col + i, Int32(visible - tail_count + i))
        col += tail_count
        for c in range(col, _WIDTH):
            sel.unsafe_store(c, Int32(-1))
    else:
        var member = iota[DType.int32, 4 * 32]() & 3
        comptime for j in range(0, _TOPK, 32):
            var first = ids.unsafe_load[width=32, alignment=128](j) * Int32(_KP)
            var twice = first.interleave(first)
            sel.unsafe_store[alignment=128](
                j * _KP, twice.interleave(twice) + member
            )
        comptime for i in range(_WIDTH - _TOPK * _KP):
            sel.unsafe_store(
                _TOPK * _KP + i,
                Int32(visible - tail_count + i) if i
                < tail_count else Int32(-1),
            )
    _copy(lane, a.selection + b * _WIDTH * _F32, slot + _SE_SEL, _WIDTH * _F32)
    return 0


# ===----------------------------------------------------------------------=== #
# The kernel and its launch.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def dsa_decode_core_body[
    num_cores: Int,
    num_heads: Int,
    unit_cores: Int,
    attn_ring: Int = _ATTN_RING,
    kpool: Int = _KP,
](a: DsaDecodeArgs, scale: Float16):
    """One decode step of a DSA layer; see the module docstring.

    Parameters:
        num_cores: NSPs the launch spans.
        num_heads: MLA heads on this device.
        unit_cores: Cores per sparse MLA unit (0 is every core on one unit).
        attn_ring: K/V ring slots of the attention phase. A kernel that wraps
            this body besides `dsa_decode_core` takes a count of its own.
        kpool: Tokens per index key: 4 is GLM-5.3-Flash's pooled indexer, 1
            the token-level indexer of a DSA layer without pooling, which runs
            phases 1 to 3 only: phase 1 rotates the index key and query
            (`a.ape` holds the RoPE table) and stores the key, with no pool
            ring and no latent row, and phase 3 keeps the top 2048 tokens with
            no expansion, as their physical latent-cache rows. The latent
            store and the attention (with its rope part) are then the
            caller's, which reads `a.selection` (`[batch, 2048]`) after a
            barrier.
    """
    comptime C = _Dc[kpool]
    comptime if kpool != _KP:
        comptime assert kpool == 1, "a pool of 1 or 4 tokens"
        comptime assert (
            C.SC_END <= DRAGONFLY_VTCM_BYTES
            and _SE_BASE + _LANES * C.SE_SLOT <= DRAGONFLY_VTCM_BYTES
            and _STORE_BASE + _LANES * C.ST_SLOT <= DRAGONFLY_VTCM_BYTES
        ), "the phases' VTCM fits"
    var tid = Int(npu_thread_idx())
    # A layer kernel launches more threads than `_MASK`, which the barriers
    # count; the others skip the body.
    if (Int(_MASK) >> tid) & 1 == 0:
        return
    var core = Int(npu_core_idx())
    var workers = num_cores * _LANES
    var long_rows = _long_rows[kpool](a)

    if tid < _LANES:
        for b in range(core * _LANES + tid, a.batch, workers):
            comptime if kpool == _KP:
                _store_row(a, b, tid)
            else:
                _store_token_row(a, b, tid)
    _grid_barrier[num_cores](tid)

    # A step without a sequence past `TOPK` keys has every selection already.
    if long_rows > 0:
        _score_phase[kpool](a, long_rows, tid, core, num_cores)
        _grid_barrier[num_cores](tid)
        if a.batch == 1:
            # One sequence: the select's ranking is the work, so every core
            # ranks a vector of it (`_select_row`).
            var lead = core == 0 and tid == 0
            var state = 0
            if lead:
                state = _select_row[1, kpool](a, 0, long_rows, tid, num_cores)
            _grid_barrier[num_cores](tid)
            if tid < _LANES:
                _rank_vector[num_cores, kpool](a, core, tid)
            _grid_barrier[num_cores](tid)
            if lead:
                _ = _select_row[3, kpool](
                    a, 0, long_rows, tid, num_cores, state
                )
        else:
            if tid < _LANES:
                var cl = U32Ptr(unsafe_from_address=a.cache_lengths)
                for b in range(core * _LANES + tid, a.batch, workers):
                    if _visible_pools[kpool](Int(cl.unsafe_load(b))) > C.TOPK:
                        _ = _select_row[0, kpool](
                            a, b, long_rows, tid, num_cores
                        )
        _grid_barrier[num_cores](tid)

    # At `kpool` 1 the caller attends over the selection (see `kpool`).
    comptime if kpool == _KP:
        # The sparse MLA op's kernel (`_mla_sparse_hmx_entry`) with `attn_ring`
        # K/V ring slots, more than it has, which moves no data and changes no
        # arithmetic: two kernels around one specialization of the attention body
        # fail to offload from one module (the module splitter keeps them in one
        # LLVM module and only one of their kernel ids survives), and a module may
        # hold both ops.
        flash_attention_ragged_paged[
            num_cores=num_cores,
            n_heads=num_heads,
            head_dim=_LAT,
            n_kv_heads=1,
            page_size=GLM53_MLA_PAGE,
            hmx_dec_ring=attn_ring,
            fa_decode_hmx_kv_split=True,
            kv_pair_dim=1,
            out_dim=_LAT,
            hmx_dec_head_groups=0,
            hmx_dec_unit_cores=unit_cores,
            selected_token_count=GLM53_MLA_SELECTION_WIDTH,
        ](
            Pointer[Float16, MutUnsafeAnyOrigin](
                unsafe_from_address=a.q_latent
            ),
            Pointer[Float16, MutUnsafeAnyOrigin](
                unsafe_from_address=a.latent_cache
            ),
            Pointer[Float16, MutUnsafeAnyOrigin](unsafe_from_address=a.output),
            Pointer[UInt32, MutUnsafeAnyOrigin](
                unsafe_from_address=a.row_offsets
            ),
            Pointer[UInt32, MutUnsafeAnyOrigin](
                unsafe_from_address=a.cache_lengths
            ),
            Pointer[UInt32, MutUnsafeAnyOrigin](
                unsafe_from_address=a.latent_lut
            ),
            a.latent_max_pages,
            a.latent_layers,
            UInt32(a.layer_idx),
            a.batch,
            scale,
            selected_tokens=Pointer[Int32, MutUnsafeAnyOrigin](
                unsafe_from_address=a.selection
            ),
        )


def _max_unit_cores(num_cores: Int) -> Int:
    """The most cores per unit a decode launch's sparse attention takes: one
    row walking a full selection."""
    return sparse_decode_cores_per_unit(
        1,
        1,
        ceildiv(GLM53_MLA_SELECTION_WIDTH, GLM53_MLA_PAGE),
        num_cores,
        True,
    )


def dsa_merge_scratch_words[kpool: Int = _KP](batch: Int) -> Int:
    """Words of the merge scratch a launch of `batch` sequences needs at pool
    size `kpool`: a row a sequence, then the exchange of the cross-core
    ranking."""
    comptime C = _Dc[kpool]
    return max(batch, 1) * C.ROW_WORDS + C.XCHG_WORDS


def dsa_decode_core[
    num_heads: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    only_unit_cores: Int = 0,
](
    ctx: DeviceContext,
    latent: F16Ptr,
    gamma: F16Ptr,
    latent_cache: F16Ptr,
    latent_lut: U32Ptr,
    latent_max_pages: Int,
    latent_layers: Int,
    q_latent: F16Ptr,
    output: F16Ptr,
    index_q: F16Ptr,
    head_logits: F32Ptr,
    k: F16Ptr,
    gate: F16Ptr,
    ape: F32Ptr,
    tail: F16Ptr,
    slot_idx: U32Ptr,
    codes: I8Ptr,
    scales: F16Ptr,
    index_lut: U32Ptr,
    index_max_pages: Int,
    index_layers: Int,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    merge: I32Ptr,
    selection: I32Ptr,
    layer_idx: Int,
    batch: Int,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    epsilon: Float32,
    scale: Float16,
) raises:
    """Launches one decode step of a DSA layer over `num_cores` NSPs.

    `merge` must hold `dsa_merge_scratch_words(batch)` int32 words and
    `selection` `[batch, 2051]` int32; both are scratch. The tensors travel
    as pointer captures, which the launch rewrites to device addresses.

    Parameters:
        num_heads: MLA heads on this device.
        num_cores: NSPs the launch spans.
        only_unit_cores: 0 compiles a kernel for every cores-per-unit count
            the attention phase can take at decode; otherwise only that
            count's, and a step needing another raises. A module holding
            several D=512 attention kernels besides this one (a benchmark)
            stays within the offload compiler's capacity this way.
    """
    comptime assert num_cores.is_power_of_two(), "unit sizes are powers of two"
    comptime assert (
        _SC_END <= DRAGONFLY_VTCM_BYTES
        and _SE_BASE + _LANES * _SE_SLOT <= DRAGONFLY_VTCM_BYTES
        and _STORE_BASE + _LANES * _ST_SLOT <= DRAGONFLY_VTCM_BYTES
    ), "the phases' VTCM fits"
    if batch == 0:
        return
    if batch > _FA_PAGED_MAX_BATCH:
        raise Error(
            "attention.glm53.dsa: batch ",
            batch,
            " is above ",
            _FA_PAGED_MAX_BATCH,
        )
    if (
        latent_max_pages <= 0
        or latent_max_pages > _FA_PAGED_MAX_LUT_PAGES_PER_SEQ
    ):
        raise Error(
            "attention.glm53.dsa: max_pages_per_seq ",
            latent_max_pages,
            " is outside 1..",
            _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        )
    var live_blocks = min(
        ceildiv(GLM53_MLA_SELECTION_WIDTH, GLM53_MLA_PAGE), latent_max_pages
    )
    var unit = sparse_decode_cores_per_unit(
        batch, 1, live_blocks, num_cores, True
    )
    comptime max_unit = _max_unit_cores(num_cores)
    comptime for e in range(log2_floor(max_unit) + 1):
        comptime g = 1 << e
        comptime if only_unit_cores == 0 or only_unit_cores == g:
            if unit == g:

                @__allow_legacy_any_origin_fields
                def kernel() {
                    var latent,
                    var gamma,
                    var latent_cache,
                    var latent_lut,
                    var latent_max_pages,
                    var latent_layers,
                    var q_latent,
                    var output,
                    var index_q,
                    var head_logits,
                    var k,
                    var gate,
                    var ape,
                    var tail,
                    var slot_idx,
                    var codes,
                    var scales,
                    var index_lut,
                    var index_max_pages,
                    var index_layers,
                    var row_offsets,
                    var cache_lengths,
                    var merge,
                    var selection,
                    var layer_idx,
                    var batch,
                    var qs_head_scale,
                    var qs_dim_scale,
                    var epsilon,
                    var scale,
                }:
                    # All cores on one unit is the attention kernel's default
                    # distribution (0).
                    dsa_decode_core_body[
                        num_cores, num_heads, 0 if g == num_cores else g
                    ](
                        DsaDecodeArgs(
                            Int(latent),
                            Int(gamma),
                            Int(latent_cache),
                            Int(latent_lut),
                            latent_max_pages,
                            latent_layers,
                            Int(q_latent),
                            Int(output),
                            Int(index_q),
                            Int(head_logits),
                            Int(k),
                            Int(gate),
                            Int(ape),
                            Int(tail),
                            Int(slot_idx),
                            Int(codes),
                            Int(scales),
                            Int(index_lut),
                            index_max_pages,
                            index_layers,
                            Int(row_offsets),
                            Int(cache_lengths),
                            Int(merge),
                            Int(selection),
                            layer_idx,
                            batch,
                            qs_head_scale,
                            qs_dim_scale,
                            epsilon,
                        ),
                        scale,
                    )

                var compiled = ctx.compile_closure[type_of(kernel)]()
                ctx.enqueue_closure(
                    compiled,
                    kernel,
                    grid_dim=Dim(num_cores),
                    block_dim=Dim(Int(_MASK)),
                    thread_mask=Int(_MASK),
                )
                return
    raise Error(
        "attention.glm53.dsa: ", unit, " cores per unit is not compiled"
    )


struct _Scratch(Movable):
    """A device's scratch for `attention.glm53.dsa`, kept for the
    process."""

    var buffer: DeviceBuffer[DType.int32]
    var words: Int

    def __init__(out self, var buffer: DeviceBuffer[DType.int32], words: Int):
        self.buffer = buffer^
        self.words = words


def dsa_scratch(ctx: DeviceContext, words: Int) raises -> I32Ptr:
    """At least `words` int32 of device scratch, the same buffer on every
    call on this device: the decode step's merge rows and selection, or the
    prefill step's intermediates.

    The runtime never returns a freed buffer to the device: it keeps one per
    distinct size for reuse. Intermediates of every prefill chunk length
    therefore stay resident, and when one instance of a size cannot be
    reused before the next is needed, a second one stays too. One
    grow-only scratch, which the stream-ordered launches of every layer and
    step share, keeps none of them. The same buffer on every call also lets
    the launch path replay a recorded command buffer instead of recording a
    new one."""
    var name = String(t"GLM53_DSA_SCRATCH_{Int(ctx.device().id)}")
    var found = _get_global_or_null(name)
    if case .some(found) = found:
        var held = found.unsafe_bitcast[_Scratch]().unsafe_origin_cast[
            MutUnsafeAnyOrigin
        ]()
        if held[].words < words:
            held[].buffer = ctx.enqueue_create_buffer[DType.int32](words)
            held[].words = words
        return held[].buffer.unsafe_ptr().as_unsafe_any_origin()
    var held = (
        alloc(Layout[_Scratch](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
    )
    held.unsafe_write(
        _Scratch(ctx.enqueue_create_buffer[DType.int32](words), words)
    )
    external_call["KGEN_CompilerRT_InsertGlobal", NoneType](
        StringSpan(name), held.unsafe_bitcast[NoneType]()
    )
    return held[].buffer.unsafe_ptr().as_unsafe_any_origin()


# ===----------------------------------------------------------------------=== #
# Prefill: the separate ops' launches.
# ===----------------------------------------------------------------------=== #


comptime _WEIGHT_ROWS = 64
"""Query rows of `qs` one thread scales per pass: 8 KiB of VTCM."""


def _index_weights_kernel(
    qs: F32Ptr,
    head_logits: F32Ptr,
    rows: Int,
    head_scale: Float32,
    dim_scale: Float32,
    num_cores: Int,
):
    """`qs = head_logits * head_scale * dim_scale` over `[rows, 32]` fp32,
    each product rounded to fp32 in that order, as the graph's two
    multiplies compute it. Rows move between DDR and VTCM by DMA."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var workers = num_cores * NUM_COMPUTE_THREADS
    var stage = _vt(4096 + tid * _WEIGHT_ROWS * _H * _F32)
    var row_vector = F32Ptr(unsafe_from_address=stage)
    for chunk in range(worker, ceildiv(rows, _WEIGHT_ROWS), workers):
        var first = chunk * _WEIGHT_ROWS
        var count = min(_WEIGHT_ROWS, rows - first)
        _copy(
            tid, stage, Int(head_logits) + first * _H * _F32, count * _H * _F32
        )
        for r in range(count):
            row_vector.unsafe_store[alignment=128](
                r * _H,
                row_vector.unsafe_load[width=_H, alignment=128](r * _H)
                * F32x32(head_scale)
                * F32x32(dim_scale),
            )
        _copy(tid, Int(qs) + first * _H * _F32, stage, count * _H * _F32)


@inline(.always)
def _words(count: Int) -> Int:
    """`count` int32 words rounded up to whole 128-byte lines."""
    return ceildiv(count, 32) * 32


def dsa_prefill_step[
    num_heads: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    ctx: DeviceContext,
    latent: F16Ptr,
    gamma: F16Ptr,
    latent_cache: F16Ptr,
    latent_lut: U32Ptr,
    latent_max_pages: Int,
    latent_layers: Int,
    latent_cache_lengths: U32Ptr,
    q_latent: F16Ptr,
    output: F16Ptr,
    index_q: F16Ptr,
    head_logits: F32Ptr,
    k: F16Ptr,
    gate: F16Ptr,
    ape: F32Ptr,
    tail: F16Ptr,
    slot_idx: U32Ptr,
    codes: I8Ptr,
    scales: F16Ptr,
    index_lut: U32Ptr,
    index_max_pages: Int,
    index_layers: Int,
    index_cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    pool_row_offsets: U32Ptr,
    ring_row_offsets: U32Ptr,
    first_pool: I32Ptr,
    max_prompt_length: Int,
    max_cache_length: Int,
    layer_idx: Int,
    batch: Int,
    total: Int,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    epsilon: Float32,
    scale: Float16,
) raises:
    """Launches a prefill step of a DSA layer: the kernels of the separate
    ops `layers/mla.py` chained, in its order (ring close, store, compress,
    seed the tail, store, `qs`, score and top-k, expand, latent store,
    sparse MLA), on the same operands, so the outputs and caches are
    theirs. The intermediates live in `dsa_scratch`."""
    var pools = total // _KP
    var max_pools = (max_cache_length + max_prompt_length) // _KP
    var mnp = glm53_index_mnp(max_pools)
    var ring_words = _words(batch * _D // 2)
    var closed_words = _words(batch)
    var pooled_words = _words(max(pools, 1) * _D // 2)
    var qs_words = _words(total * _H)
    var ids_words = _words(total * _TOPK)
    var selection_words = _words(total * _WIDTH)
    var base = dsa_scratch(
        ctx,
        ring_words
        + closed_words
        + pooled_words
        + qs_words
        + ids_words
        + selection_words
        + total * mnp,
    )
    var ring_pooled = base.unsafe_bitcast[Float16]()
    var closed = base.unsafe_offset(ring_words)
    var pooled = closed.unsafe_offset(closed_words).unsafe_bitcast[Float16]()
    var qs = closed.unsafe_offset(closed_words + pooled_words).unsafe_bitcast[
        Float32
    ]()
    var pool_ids = closed.unsafe_offset(closed_words + pooled_words + qs_words)
    var selection = pool_ids.unsafe_offset(ids_words)
    var scores = selection.unsafe_offset(selection_words).unsafe_bitcast[
        Float32
    ]()

    glm53_kpool_ring_close(
        ctx,
        ring_pooled,
        closed,
        tail,
        k,
        gate,
        ape,
        row_offsets,
        index_cache_lengths,
        slot_idx,
        batch,
        num_cores,
    )
    glm53_store_pooled(
        ctx,
        ring_pooled,
        ring_row_offsets,
        closed,
        codes,
        scales,
        index_lut,
        batch,
        index_max_pages,
        index_layers,
        layer_idx,
        num_cores,
    )
    if pools > 0:
        glm53_kpool_compress(
            ctx,
            pooled,
            k,
            gate,
            ape,
            row_offsets,
            pool_row_offsets,
            index_cache_lengths,
            batch,
            num_cores,
        )
    glm53_kpool_seed_tail(
        ctx,
        tail,
        k,
        gate,
        row_offsets,
        index_cache_lengths,
        slot_idx,
        batch,
        num_cores,
    )
    if pools > 0:
        glm53_store_pooled(
            ctx,
            pooled,
            pool_row_offsets,
            first_pool,
            codes,
            scales,
            index_lut,
            batch,
            index_max_pages,
            index_layers,
            layer_idx,
            num_cores,
        )
    var weights = ctx.compile_function[_index_weights_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        weights,
        qs,
        head_logits,
        total,
        qs_head_scale,
        qs_dim_scale,
        num_cores,
    )
    glm53_index_score_topk(
        ctx,
        pool_ids,
        index_q,
        qs,
        codes,
        scales,
        index_lut,
        row_offsets,
        index_cache_lengths,
        batch,
        total,
        max_prompt_length,
        max_cache_length,
        index_max_pages,
        index_layers,
        layer_idx,
        score_rows=scores,
        num_cores=num_cores,
    )
    glm53_kpool_expand_topk(
        ctx,
        selection,
        pool_ids,
        row_offsets,
        index_cache_lengths,
        batch,
        total,
        num_cores,
    )
    mla_store_latent[num_cores](
        latent,
        gamma,
        latent_cache,
        row_offsets,
        latent_cache_lengths,
        latent_lut,
        latent_max_pages,
        latent_layers,
        layer_idx,
        batch,
        total,
        _LAT,
        epsilon,
        ctx,
    )
    mla_sparse_attention[num_heads, num_cores](
        ctx,
        q_latent,
        latent_cache,
        output,
        row_offsets,
        latent_cache_lengths,
        latent_lut,
        selection,
        latent_max_pages,
        latent_layers,
        UInt32(layer_idx),
        batch,
        total,
        scale,
    )


# ===----------------------------------------------------------------------=== #
# Registration.
# ===----------------------------------------------------------------------=== #


@always_inline
def _ptr[
    dtype: DType, rank: Int
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    comptime assert type_of(t).rank == rank
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


@extensibility.register("attention.glm53.dsa", DRAGONFLY)
struct Glm53DsaAttention:
    """One step of a DSA layer's attention, from the projections to
    `out_lat`, prefill or decode.

    A decode step (one token per sequence) is `dsa_decode_core`'s one
    launch; any other step launches the separate ops' kernels
    (`dsa_prefill_step`). One op rather than `ops.cond` over two branches:
    under `ops.cond` no layer's prefill intermediates were reused by the
    next layer, so every layer's set stayed resident.

    Output `out_lat [T, H, 512]` fp16 (before `w_uv`). Values: `latent [T,
    512]` fp16 (`kv_a_proj_with_mqa`), `gamma [512]` fp16
    (`kv_a_layernorm.weight`), `q_latent [T, H, 512]` fp16 (`q_nope @
    w_uk`), `index_q [T, 32, 128]` fp16 (`wq_b`), `head_logits [T, 32]` fp32
    (`weights_proj`), `k [T, 128]` fp16 (`k_norm(wk(x))`), `gate [T, 128]`
    fp16, `ape [4, 128]` fp32, `input_row_offsets [B + 1]` uint32, the
    latent leaf's `kv_blocks [blocks, 1, layers, 128, 1, 512]` fp16
    (mutated), `cache_lengths [B]` and `kv_lookup_table [B, pages]` uint32,
    the `tail_ring [slots, 2, 4, 128]` fp16 (mutated) and `slot_idx [B]`
    uint32, the index leaf's `k_blocks [pages, 1, layers, 128, 1, 32]` int8
    and `k_scales [pages, 1, layers, 128, 1, 1]` fp16 (both mutated), its
    `cache_lengths [B]` and `kv_lookup_table [B, pages]` uint32, the store
    offsets `pool_row_offsets [B + 1]` and `ring_row_offsets [B + 1]` uint32
    and `first_pool [B]` int32, `max_prompt_length [1]` and
    `max_cache_length [1]` uint32 on the host, then `layer_idx`. A decode
    step reads both caches' lengths from the latent leaf's: the two leaves
    advance together. Parameters: `num_heads` and `scale` as on
    `attention.glm53.mla.sparse`, `epsilon` as on `attention.glm53.mla.store_latent`, and
    `qs_head_scale`, `qs_dim_scale`, the two factors `qs` is `head_logits`
    times, in that order.
    """

    @staticmethod
    def execute[
        num_heads: Int,
        scale: Float32,
        epsilon: Float32,
        qs_head_scale: Float32,
        qs_dim_scale: Float32,
    ](
        output: Some[Output & Tensor],
        latent: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        q_latent: Some[Input & Tensor],
        index_q: Some[Input & Tensor],
        head_logits: Some[Input & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        tail_ring: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        k_scales: Some[MutableInput & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        index_lookup_table: Some[Input & Tensor],
        pool_row_offsets: Some[Input & Tensor],
        ring_row_offsets: Some[Input & Tensor],
        first_pool: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.glm53.dsa"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = Int(cache_lengths.shape()[0].value())
        var total = Int(latent.shape()[0].value())
        if (
            Int(q_latent.shape()[0].value()) != total
            or Int(q_latent.shape()[1].value()) != num_heads
            or Int(q_latent.shape()[2].value()) != _LAT
        ):
            raise Error(name, ": q_latent must be [T, num_heads, 512]")
        comptime for i in range(3):
            if Int(output.shape()[i].value()) != Int(
                q_latent.shape()[i].value()
            ):
                raise Error(name, ": output must match q_latent")
        if (
            Int(latent.shape()[1].value()) != _LAT
            or Int(gamma.shape()[0].value()) != _LAT
        ):
            raise Error(name, ": latent must be [T, 512], gamma [512]")
        if (
            Int(index_q.shape()[0].value()) != total
            or Int(index_q.shape()[1].value()) != _H
            or Int(index_q.shape()[2].value()) != _D
            or Int(head_logits.shape()[0].value()) != total
            or Int(head_logits.shape()[1].value()) != _H
            or Int(k.shape()[0].value()) != total
            or Int(k.shape()[1].value()) != _D
            or Int(gate.shape()[0].value()) != total
            or Int(gate.shape()[1].value()) != _D
            or Int(ape.shape()[0].value()) != _KP
            or Int(ape.shape()[1].value()) != _D
        ):
            raise Error(
                name,
                (
                    ": index_q [T, 32, 128], head_logits [T, 32], k and gate"
                    " [T, 128], ape [4, 128] disagree"
                ),
            )
        if (
            Int(input_row_offsets.shape()[0].value()) != batch + 1
            or Int(pool_row_offsets.shape()[0].value()) != batch + 1
            or Int(ring_row_offsets.shape()[0].value()) != batch + 1
            or Int(first_pool.shape()[0].value()) != batch
            or Int(slot_idx.shape()[0].value()) != batch
            or Int(index_cache_lengths.shape()[0].value()) != batch
            or Int(kv_lookup_table.shape()[0].value()) != batch
            or Int(index_lookup_table.shape()[0].value()) != batch
        ):
            raise Error(
                name,
                (
                    ": the row offsets [batch + 1], first_pool, slot_idx and"
                    " cache_lengths [batch] and the lookup tables [batch,"
                    " pages] disagree"
                ),
            )
        if (
            Int(kv_blocks.shape()[1].value()) != 1
            or Int(kv_blocks.shape()[3].value()) != GLM53_MLA_PAGE
            or Int(kv_blocks.shape()[4].value()) != 1
            or Int(kv_blocks.shape()[5].value()) != _LAT
            or Int(k_blocks.shape()[3].value()) != GLM53_INDEX_PAGE
            or Int(k_blocks.shape()[5].value()) != GLM53_INDEX_ROW
            or Int(k_scales.shape()[3].value()) != GLM53_INDEX_PAGE
            or Int(k_scales.shape()[5].value()) != 1
            or Int(tail_ring.shape()[1].value()) != 2
            or Int(tail_ring.shape()[2].value()) != _KP
            or Int(tail_ring.shape()[3].value()) != _D
        ):
            raise Error(
                name,
                (
                    ": kv_blocks [blocks, 1, layers, 128, 1, 512], k_blocks"
                    " [pages, 1, layers, 128, 1, 32], k_scales [pages, 1,"
                    " layers, 128, 1, 1] and tail_ring [slots, 2, 4, 128]"
                    " disagree"
                ),
            )
        if batch == 0 or total == 0:
            return
        if total > batch:
            dsa_prefill_step[num_heads](
                ctx,
                _ptr[.float16, 2](latent),
                _ptr[.float16, 1](gamma),
                _ptr[.float16, 6](kv_blocks),
                _ptr[.uint32, 2](kv_lookup_table),
                Int(kv_lookup_table.shape()[1].value()),
                Int(kv_blocks.shape()[2].value()),
                _ptr[.uint32, 1](cache_lengths),
                _ptr[.float16, 3](q_latent),
                _ptr[.float16, 3](output),
                _ptr[.float16, 3](index_q),
                _ptr[.float32, 2](head_logits),
                _ptr[.float16, 2](k),
                _ptr[.float16, 2](gate),
                _ptr[.float32, 2](ape),
                _ptr[.float16, 4](tail_ring),
                _ptr[.uint32, 1](slot_idx),
                _ptr[.int8, 6](k_blocks),
                _ptr[.float16, 6](k_scales),
                _ptr[.uint32, 2](index_lookup_table),
                Int(index_lookup_table.shape()[1].value()),
                Int(k_blocks.shape()[2].value()),
                _ptr[.uint32, 1](index_cache_lengths),
                _ptr[.uint32, 1](input_row_offsets),
                _ptr[.uint32, 1](pool_row_offsets),
                _ptr[.uint32, 1](ring_row_offsets),
                _ptr[.int32, 1](first_pool),
                Int(_ptr[.uint32, 1](max_prompt_length).unsafe_offset(0)[]),
                Int(_ptr[.uint32, 1](max_cache_length).unsafe_offset(0)[]),
                Int(layer_idx),
                batch,
                total,
                qs_head_scale,
                qs_dim_scale,
                epsilon,
                scale.cast[DType.float16](),
            )
            return
        var merge_words = dsa_merge_scratch_words(batch)
        var merge = dsa_scratch(ctx, merge_words + batch * _WIDTH)
        dsa_decode_core[num_heads](
            ctx,
            _ptr[.float16, 2](latent),
            _ptr[.float16, 1](gamma),
            _ptr[.float16, 6](kv_blocks),
            _ptr[.uint32, 2](kv_lookup_table),
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            _ptr[.float16, 3](q_latent),
            _ptr[.float16, 3](output),
            _ptr[.float16, 3](index_q),
            _ptr[.float32, 2](head_logits),
            _ptr[.float16, 2](k),
            _ptr[.float16, 2](gate),
            _ptr[.float32, 2](ape),
            _ptr[.float16, 4](tail_ring),
            _ptr[.uint32, 1](slot_idx),
            _ptr[.int8, 6](k_blocks),
            _ptr[.float16, 6](k_scales),
            _ptr[.uint32, 2](index_lookup_table),
            Int(index_lookup_table.shape()[1].value()),
            Int(k_blocks.shape()[2].value()),
            _ptr[.uint32, 1](input_row_offsets),
            _ptr[.uint32, 1](cache_lengths),
            merge,
            merge.unsafe_offset(merge_words),
            Int(layer_idx),
            batch,
            qs_head_scale,
            qs_dim_scale,
            epsilon,
            scale.cast[DType.float16](),
        )
