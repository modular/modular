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
"""MSA block-sparse attention prefill: query-chunk-major, block-major inside.

Each query token of kv head `h` attends the `topk` KV blocks its
`q2k[h, token, :]` row selects (batch-local block ids, score order, distinct),
under bottom-right causal masking. A block is exactly one cache page, so a
selected block is one K and one V 2-D descriptor.

The work item is `(batch, kv head, chunk)`, where a chunk is up to `T_c`
consecutive query tokens of one batch. A core keeps the chunk's Q (crouton)
and its output accumulator resident in VTCM, inverts the chunk's slice of the
selection into a block-to-tokens list with a local counting sort, and visits
each selected block once: it gathers the selecting tokens' Q rows into
32-row M tiles, runs QK^T and PV on HMX with a block-local softmax on HVX in
between, and merges each tile into the resident accumulator. The output
leaves VTCM once per chunk. There is no partial output in DDR and no combine
pass.

The accumulator is kept normalized (`O = sum(p * v) / l` for the blocks seen
so far), so the fp16 store is bounded by `max |V|` rather than by `l`, and the
epilogue is a plain layout conversion. A token that selects no visible key
keeps its initial zero row.

The DMA/HMX thread loads and multiplies; the four convert-team HVX threads
invert the selection, convert, gather, softmax and merge. Stages hand off at
all-thread barriers. Work is split across cores by selection edges, so a
causal prefill's light early tokens do not idle the later cores. A launch
with too few tokens to share that way splits each chunk's blocks across the
cores instead and reduces the partial outputs across cores.
The pipelined schedule fetches the next block's K/V under the current one and
runs each tile's matmuls beside the neighboring tiles' HVX work; it keeps the
arithmetic and the merge order of the serialized schedule, so the two are
bit-identical.

Decode and speculative verify — a launch whose every sequence carries at
most 8 query tokens — are the same computation at the smallest chunk sizes:
`msa_decode_ragged_paged_dispatch` instantiates this kernel unchanged, at
its default chunk cap, with the key split's reach keyed on the launch's
item count rather than its token count.
"""

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import (
    HMX_ALIGNMENT,
    HMXMatmulDims,
    hmx_crouton_matmul_16b,
    hmx_matmul_bias_init_16b,
)
from qaic_max.qshim import (
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_udma_wait,
    qshim_wait_on_multicast,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.sync import (
    _syncht,
    sync_threads,
)
from qaic_max.vtcm import VTCMAllocator
from max.gpu.host import DeviceContext
from std.bit import count_trailing_zeros, log2_floor, next_power_of_two
from std.math import ceildiv, iota as std_iota
from std.os import abort
from std.memory import bitcast
from std.sys import size_of
from std.sys.intrinsics import llvm_intrinsic

from algorithm.bisect import bisect_left

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from layout import Coord

from .._device import DRAGONFLY
from ..glm53.layer_trace import glm53_stamp
from ..rope_split_store import (
    mxint8_block,
    mxint8_row_bytes,
    mxint8_row_pitch,
    mxint8_row_stride,
)
from ..softmax.exp import (
    exp_approx_fp16,
    exp_approx_fp32,
    rcp_approx_fp32,
)
from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    read_cycle_counter,
    require_packed_pages,
)
from qaic_max.dma import DMAOps
from qaic_max.mapping import DeferredBuffer
from ..kv_cache.deferred import (
    KV_MAP_GRANULE_BYTES,
    KV_PAGE_MAP_MAX_GRANULES,
    KV_PAGE_MAP_WINDOW_BYTES,
    KVPageMap,
    NoPageMap,
    PageMap,
)
from .online_softmax import _word0_sf
from ._mha_per_tile import BM, _submit_kv_tile_sparse
from ._mha_per_tile_split_barrier import (
    FA_NUM_HVX,
    FA_NUM_HVX_TOTAL,
    FA_THREAD_MASK_SB,
    _cm_f16_to_crouton,
    _cm_i8_to_crouton_mxblock,
    _m32_croutonize_q,
    _rm_f16_to_crouton,
    _rm_i8_to_crouton_mxblock,
    _vror,
)

comptime _MSA_MAX_BATCH: Int = 32
# The widest page table a sequence may carry, which the cache manager pads
# past the logical page count (`padded_lut_cols`: round up to 8, plus 16).
# 8208 is the padded width of 8192 pages, a 1M-token context at page 128.
# Only one sequence's row is resident (the kernel streams it per work item),
# but the inversion tables are indexed by page, so this width still sizes
# them. It also feeds 16-bit DMA width/stride fields, which cap it at 16383
# pages.
comptime _MSA_MAX_PAGES_PER_SEQ: Int = 8208
# Keys per selected-token compute tile: one 32-key HMX group, the smallest
# block the kernel accepts, independent of the cache page size.
comptime MSA_SELECTED_KEY_TILE: Int = 32
# Rows of the row-major staging buffer Q enters through.
comptime _MSA_STAGE_ROWS: Int = 256
# Allocation padding and the small scalars the budget below does not itemize,
# as `mha_ragged_paged` reserves.
comptime _MSA_VTCM_MARGIN: Int = 256 * 1024
# The running max of a token row that has seen no key yet. Finite, because an
# fp16 -inf does not survive the convert to fp32 on this generation.
comptime _MSA_NEG_BIG: Float32 = -1.0e30
# The key split's default reach: a launch whose `total_q * n_kv_heads` is at
# most this many tokens has every core walk every item on a slice of its
# blocks, then reduce the partials across cores.
comptime MSA_KEY_SPLIT_TOKENS: Int = 24
# The widest speculative-verify window the decode arm serves: the graph
# routes a longer `max_q_len` to prefill, and the decode key split fits the
# exchange to it. Mirrors `MAX_SPEC_DRAFT` in the canonical op.
comptime MSA_MAX_SPEC_DRAFT: Int = 8
# Decode splits singleton work-item launches; wider batches use the item
# partition.
comptime MSA_DECODE_KEY_SPLIT_ITEMS: Int = 2
# A selected-token launch of `items` (token, KV head) items, the longest
# selecting `blocks` `MSA_SELECTED_KEY_TILE`-key blocks, splits when the
# unsplit partition's idle cores would cost more than the exchange:
# `blocks * (cores - items) > items * MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS`
# (`bench_qsa_decode_ab`).
comptime MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS: Int = 24
# A listed block's fixed cost (fetch, convert, barriers) in M tiles, for
# splitting a block list across cores.
comptime _MSA_KS_BLOCK_COST: Int = 4
# Positions the selected path's position sort covers (`sort_selection`): a
# bitmap of this many bits in VTCM. An item selecting a position at or past
# it keeps its selection order.
comptime _MSA_SORT_MAX_POS: Int = 32768
comptime _MSA_SORT_WORDS: Int = _MSA_SORT_MAX_POS // 32


def msa_padded_group[group: Int]() -> Int:
    """Returns the rows one token occupies in the resident buffers and the M
    tiles: `group` rounded up to a power of two, at least 2.

    Every HVX stage treats a crouton row pair as one token's, and a power of
    two keeps whole tokens in each `BM`-row tile. The rows past `group` are
    dead: zero on input and never stored.
    """
    return max(2, Int(next_power_of_two(group)))


@inline(.always)
def _msa_log2_pow2[x: Int]() -> Int:
    """`log2(x)` of a power of two, for the comptime shift amounts below.

    The hot helpers' row arithmetic divides by `GP` or `BM`, both powers of
    two, but `//` and `%` on Int lower to signed quotient and remainder
    corrections; shifting by the comptime log keeps them plain shifts and
    masks on indices that are validated nonnegative.
    """
    comptime assert x > 0 and (x & (x - 1)) == 0, "expected a power of two"
    return Int(log2_floor(x))


def msa_chunk_bytes_per_token[group: Int, head_dim: Int, topk: Int]() -> Int:
    """Returns the VTCM bytes each resident chunk token costs."""
    comptime rows = msa_padded_group[group]()
    return (
        2 * rows * head_dim * 2  # Q crouton + O accumulator, fp16
        + rows * 2 * size_of[Float32]()  # running (m, l)
        + 2 * topk * size_of[Int32]()  # q2k slice + inverted token list
    )


def msa_kv_scale_slot_bytes[head_dim: Int, page_size: Int]() -> Int:
    """Returns the bytes of one block's MXINT8 scale slot (K or V).

    The builders load each token's scales as one vector, which reads up to
    a vector past the last token's, so each slot carries a vector of pad.
    """
    return page_size * (head_dim // mxint8_block[head_dim]()) * 2 + 128


def msa_kv_raw_row_bytes[head_dim: Int, kv_int8: Bool, kv_fused: Bool]() -> Int:
    """Returns the VTCM bytes of a raw K or V row: fp16, int8 codes, or a
    fused MXINT8 row (codes then scales) at its aligned pitch."""
    comptime if kv_fused:
        return mxint8_row_pitch[head_dim]()
    return head_dim * (1 if kv_int8 else 2)


def msa_chunk_fixed_bytes[
    head_dim: Int,
    page_size: Int,
    max_batch: Int,
    max_pages_per_seq: Int,
    kv_int8: Bool = False,
    kv_fused: Bool = False,
]() -> Int:
    """Returns the VTCM bytes independent of the chunk length."""
    comptime kv_raw = page_size * msa_kv_raw_row_bytes[
        head_dim, kv_int8, kv_fused
    ]()
    comptime kv_tile = page_size * head_dim * 2
    var scales = 0
    comptime if kv_int8 and not kv_fused:
        # K and V scale rings, 2 slots each, one aligned allocation apiece.
        scales = (
            2
            * ceildiv(
                2 * msa_kv_scale_slot_bytes[head_dim, page_size](),
                HMX_ALIGNMENT,
            )
            * HMX_ALIGNMENT
        )
    return (
        (2 * max_batch + 1) * 4  # q_offsets, cache_lengths
        + 2 * max_pages_per_seq * 4  # the current and the prefetched row
        + 4 * kv_raw  # K/V row-major ring, 2 slots
        + 2 * kv_tile  # K/V crouton
        + scales
        + 4 * BM * head_dim * 2  # Q tile, PV tile (2 slots each)
        + 4 * BM * page_size * 2  # S, P (2 slots each)
        + _MSA_STAGE_ROWS * head_dim * 2
        # Inversion tables: block list and offsets, and a count and a
        # last-token table per HVX thread.
        + ((2 + 2 * FA_NUM_HVX) * max_pages_per_seq + 1) * 4
        + 8 * BM * 4  # block-local (m, l), 4 slots
        + _MSA_VTCM_MARGIN
    )


def msa_chunk_tokens_cap[
    group: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    max_batch: Int = _MSA_MAX_BATCH,
    max_pages_per_seq: Int = _MSA_MAX_PAGES_PER_SEQ,
    kv_int8: Bool = False,
    kv_fused: Bool = False,
]() -> Int:
    """Returns the longest chunk whose resident state fits VTCM.

    Rounded down to whole M tiles (`BM / msa_padded_group` tokens each).
    """
    comptime per_token = msa_chunk_bytes_per_token[group, head_dim, topk]()
    comptime fixed = msa_chunk_fixed_bytes[
        head_dim, page_size, max_batch, max_pages_per_seq, kv_int8, kv_fused
    ]()
    comptime tpt = max(1, BM // msa_padded_group[group]())
    return ((DRAGONFLY_VTCM_BYTES - fixed) // per_token) // tpt * tpt


def msa_selected_chunk_fixed_bytes[
    head_dim: Int,
    page_size: Int,
    topk: Int,
    max_batch: Int,
    num_cores: Int,
    kv_int8: Bool = False,
    kv_fused: Bool = False,
]() -> Int:
    """Returns the `selected_tokens` path's VTCM bytes outside its one
    resident token (`msa_selected_chunk_bytes_per_token`).

    Mirrors `msa_chunk_fixed_bytes`, but for the selected-token layout:
    `lut`/`lut_nxt` are tiny (the caller supplies the real lookup table,
    `kv_lookup_table`, directly), and the inversion-table terms are sized
    by `ceildiv(topk, page_size)` listed blocks rather than
    `max_pages_per_seq` pages.
    """
    comptime kv_raw = page_size * msa_kv_raw_row_bytes[
        head_dim, kv_int8, kv_fused
    ]()
    comptime kv_tile = page_size * head_dim * 2
    comptime mps = ceildiv(topk, page_size)
    var scales = 0
    comptime if kv_int8 and not kv_fused:
        scales = (
            2
            * ceildiv(
                2 * msa_kv_scale_slot_bytes[head_dim, page_size](),
                HMX_ALIGNMENT,
            )
            * HMX_ALIGNMENT
        )
    return (
        (max_batch + 1) * 4
        + max_batch * 4  # q_offsets, cache_lengths
        + 16  # lut, lut_nxt (8 bytes each; unused, the real LUT is passed in)
        + 4 * kv_raw  # K/V row-major ring, 2 slots
        + 2 * kv_tile  # K/V crouton
        + scales
        + 4 * BM * head_dim * 2  # Q tile, PV tile (2 slots each)
        + 4 * BM * page_size * 2  # S, P (2 slots each)
        + _MSA_STAGE_ROWS * head_dim * 2
        + (2 * mps + 1) * 4  # block list and offsets
        + 8  # cursor, last_tok (one element each)
        + 16  # listed-block count and core-slice bounds (4 elements)
        + num_cores * size_of[Pointer[UInt32, MutUnsafeAnyOrigin]]()
        + 4  # key-split destination offset
        + _MSA_VTCM_MARGIN
    )


def msa_selected_chunk_bytes_per_token[head_dim: Int, topk: Int]() -> Int:
    """Returns the VTCM bytes the `selected_tokens` path's one resident
    token costs: it occupies a whole `BM`-row M tile (`GP == BM`), unlike
    the paged path's `msa_padded_group`-sized rows
    (`msa_chunk_bytes_per_token`)."""
    return (
        2 * BM * head_dim * 2  # Q crouton + O accumulator, fp16
        + BM * 2 * size_of[Float32]()  # running (m, l)
        + 2 * topk * size_of[Int32]()  # q2k slice + inverted token list
    )


def msa_selected_tokens_cap[
    head_dim: Int,
    page_size: Int,
    topk: Int,
    max_batch: Int,
    num_cores: Int,
    kv_int8: Bool = False,
    kv_fused: Bool = False,
]() -> Int:
    """Returns the `selected_tokens` path's resident token capacity: 1 when
    one token's state fits VTCM at this `head_dim`/`topk`, else 0.

    `GP == BM` gives each token a whole M tile, so the path never holds more
    than one token and has no chunk length to trade against VTCM, unlike
    `msa_chunk_tokens_cap`.
    """
    comptime fixed = msa_selected_chunk_fixed_bytes[
        head_dim, page_size, topk, max_batch, num_cores, kv_int8, kv_fused
    ]()
    comptime per_token = msa_selected_chunk_bytes_per_token[head_dim, topk]()
    return 1 if fixed + per_token <= DRAGONFLY_VTCM_BYTES else 0


def msa_key_split_partial_bytes[GP: Int, D: Int](n_tok: Int) -> Int:
    """Returns the bytes of one core's key-split partial for an `n_tok`
    item: its accumulator's whole 32-row blocks, then the blocks' running
    `m` and `l`."""
    return ceildiv(n_tok * GP, BM) * BM * (D * 2 + 2 * size_of[Float32]())


def msa_key_split_fit[GP: Int, D: Int](want: Int, space: Int) -> Int:
    """Returns the longest item, at most `want` tokens, whose outgoing and
    incoming partials fit `space` bytes together."""
    var t = want
    while t > 0 and 2 * msa_key_split_partial_bytes[GP, D](t) > space:
        t -= 1
    return t


@inline(.always)
def msa_invert_chunk_selection[
    topk: Int, page_size: Int
](
    q2k_rows: ImmPointer[Int32, _],
    num_tokens: Int,
    first_qpos: Int,
    num_blocks: Int,
    blk_list: MutPointer[Int32, _],
    blk_ptr: MutPointer[Int32, _],
    tok_list: MutPointer[Int32, _],
    cursor: MutPointer[Int32, _],
    last_tok: MutPointer[Int32, _],
) -> Int:
    """Inverts a chunk's token-to-blocks selection into block-to-tokens lists.

    Token `t` of the chunk sits at query position `first_qpos + t` and selects
    `q2k_rows[t * topk : (t + 1) * topk]`. An entry survives when it is a block
    id in `[0, num_blocks)` whose first key is visible to the token, so every
    surviving edge has at least one unmasked key. A repeated id within one
    token's row is attended once.

    Listed block `i` is `blk_list[i]`, ascending; its selecting tokens are
    `tok_list[blk_ptr[i] : blk_ptr[i + 1]]`, ascending. The kernel builds the
    same lists with the sort split by token range across its HVX threads.

    Args:
        q2k_rows: The chunk's selection rows, `num_tokens * topk` entries.
        num_tokens: Tokens in the chunk.
        first_qpos: Causal query position of the chunk's first token.
        num_blocks: Blocks in the batch's key range, `ceil(seqlen_k / BLK)`.
        blk_list: Out: listed blocks, `num_blocks` entries of capacity.
        blk_ptr: Out: exclusive prefix of edges per listed block,
            `num_blocks + 1` entries of capacity.
        tok_list: Out: token slots per listed block, `num_tokens * topk`
            entries of capacity.
        cursor: Scratch, `num_blocks` entries.
        last_tok: Scratch, `num_blocks` entries.

    Returns:
        The number of listed blocks.
    """
    for i in range(num_blocks):
        cursor.unsafe_offset(i)[] = 0
        last_tok.unsafe_offset(i)[] = -1
    for t in range(num_tokens):
        var horizon = (first_qpos + t) // page_size
        for s in range(topk):
            var id = Int(q2k_rows.unsafe_offset(t * topk + s)[])
            if id < 0 or id >= num_blocks or id > horizon:
                continue
            if Int(last_tok.unsafe_offset(id)[]) == t:
                continue
            last_tok.unsafe_offset(id)[] = Int32(t)
            cursor.unsafe_offset(id)[] += 1

    var n_list = 0
    var edges = 0
    for i in range(num_blocks):
        var count = Int(cursor.unsafe_offset(i)[])
        last_tok.unsafe_offset(i)[] = -1
        if count == 0:
            continue
        blk_list.unsafe_offset(n_list)[] = Int32(i)
        blk_ptr.unsafe_offset(n_list)[] = Int32(edges)
        cursor.unsafe_offset(i)[] = Int32(edges)
        edges += count
        n_list += 1
    blk_ptr.unsafe_offset(n_list)[] = Int32(edges)

    for t in range(num_tokens):
        var horizon = (first_qpos + t) // page_size
        for s in range(topk):
            var id = Int(q2k_rows.unsafe_offset(t * topk + s)[])
            if id < 0 or id >= num_blocks or id > horizon:
                continue
            if Int(last_tok.unsafe_offset(id)[]) == t:
                continue
            last_tok.unsafe_offset(id)[] = Int32(t)
            var pos = Int(cursor.unsafe_offset(id)[])
            tok_list.unsafe_offset(pos)[] = Int32(t)
            cursor.unsafe_offset(id)[] = Int32(pos + 1)
    return n_list


@inline(.always)
def _msa_token_range[NT: Int](n_tok: Int, thread_id: UInt32) -> Tuple[Int, Int]:
    var k = Int(thread_id)
    return (n_tok * k // NT, n_tok * (k + 1) // NT)


@inline(.never)
def _msa_invert_count[
    topk: Int, page_size: Int, NT: Int
](
    q2k_rows: ImmPointer[Int32, _],
    n_tok: Int,
    first_qpos: Int,
    num_blocks: Int,
    cnt: MutPointer[Int32, _],
    last: MutPointer[Int32, _],
    thread_id: UInt32,
):
    """Counts this thread's token range's surviving edges per block.

    The edge filter is `msa_invert_chunk_selection`'s. `last` keeps the last
    token that counted each block, for the in-row dedup.
    """
    var t_lo, t_hi = _msa_token_range[NT](n_tok, thread_id)
    for i in range(num_blocks):
        cnt.unsafe_offset(i)[] = 0
        last.unsafe_offset(i)[] = -1
    for t in range(t_lo, t_hi):
        var horizon = (first_qpos + t) // page_size
        for s in range(topk):
            var id = Int(q2k_rows.unsafe_offset(t * topk + s)[])
            if id < 0 or id >= num_blocks or id > horizon:
                continue
            if Int(last.unsafe_offset(id)[]) == t:
                continue
            last.unsafe_offset(id)[] = Int32(t)
            cnt.unsafe_offset(id)[] += 1


@inline(.never)
def _msa_invert_offsets[
    NT: Int, stride: Int
](
    cnt: MutPointer[Int32, _],
    num_blocks: Int,
    blk_list: MutPointer[Int32, _],
    blk_ptr: MutPointer[Int32, _],
) -> Int:
    """Lists the selected blocks and turns each thread's counts into its
    write offsets: thread `k`'s tokens follow thread `k - 1`'s in a block.
    Returns the number of listed blocks."""
    var n_list = 0
    var edges = 0
    for i in range(num_blocks):
        var start = edges
        comptime for k in range(NT):
            var c = Int(cnt.unsafe_offset(k * stride + i)[])
            cnt.unsafe_offset(k * stride + i)[] = Int32(edges)
            edges += c
        if edges == start:
            continue
        blk_list.unsafe_offset(n_list)[] = Int32(i)
        blk_ptr.unsafe_offset(n_list)[] = Int32(start)
        n_list += 1
    blk_ptr.unsafe_offset(n_list)[] = Int32(edges)
    return n_list


@inline(.never)
def _msa_invert_scatter[
    topk: Int, page_size: Int, NT: Int
](
    q2k_rows: ImmPointer[Int32, _],
    n_tok: Int,
    first_qpos: Int,
    num_blocks: Int,
    cursor: MutPointer[Int32, _],
    last: MutPointer[Int32, _],
    tok_list: MutPointer[Int32, _],
    thread_id: UInt32,
):
    """Writes this thread's token range into the block-to-tokens lists.

    The dedup marks a token as `t + n_tok`, which no count-pass mark equals,
    so `last` needs no reset.
    """
    var t_lo, t_hi = _msa_token_range[NT](n_tok, thread_id)
    for t in range(t_lo, t_hi):
        var horizon = (first_qpos + t) // page_size
        for s in range(topk):
            var id = Int(q2k_rows.unsafe_offset(t * topk + s)[])
            if id < 0 or id >= num_blocks or id > horizon:
                continue
            if Int(last.unsafe_offset(id)[]) == t + n_tok:
                continue
            last.unsafe_offset(id)[] = Int32(t + n_tok)
            var pos = Int(cursor.unsafe_offset(id)[])
            tok_list.unsafe_offset(pos)[] = Int32(t)
            cursor.unsafe_offset(id)[] = Int32(pos + 1)


@inline(.always)
def _msa_edges_before[topk: Int, page_size: Int](x: Int) -> Int:
    """Edges of the query positions `[0, x)` under a full selection: position
    `p` can select `min(topk, p / page_size + 1)` blocks at or before its
    own."""
    comptime X0 = (topk - 1) * page_size

    @inline(.always)
    def ramp(y: Int) -> Int:
        var q, r = divmod(y, page_size)
        return page_size * q * (q + 1) // 2 + r * (q + 1)

    if x <= X0:
        return ramp(x)
    return ramp(X0) + topk * (x - X0)


# Work-balance weights: an edge is a tile's share of QK, softmax, PV and merge;
# a token also pays its Q load, its selection scan and its output store.
comptime _MSA_EDGE_COST: Int = 8
comptime _MSA_TOKEN_COST: Int = 3


@inline(.always)
def _msa_cost_before[topk: Int, page_size: Int](x: Int) -> Int64:
    """Work-balance cost of the query positions `[0, x)`, in 64 bits so a
    full batch of long contexts cannot overflow."""
    return Int64(_MSA_EDGE_COST) * Int64(
        _msa_edges_before[topk, page_size](x)
    ) + Int64(_MSA_TOKEN_COST * x)


struct MsaWorkItems[
    topk: Int,
    page_size: Int,
    tpt: Int,
    n_kv_heads: Int,
    q_offs_origin: ImmOrigin,
    c_lens_origin: ImmOrigin,
](Movable):
    """One core's work items, balanced by selection edges across cores.

    The `(batch, kv head)` segments are laid end to end in cost, where a
    token's cost grows with the number of blocks it can select
    (`_msa_cost_before`), so a causal prefill's early tokens weigh less than
    its late ones. Core `k` takes the tokens whose cost falls in
    `[k C / n, (k + 1) C / n)`, cut at whole M tiles; each segment's share is
    split into near-equal items of at most `max_tokens`. Scalar, and
    computable on the host for a model of the same partition.
    """

    var q_offs: ImmPointer[UInt32, Self.q_offs_origin]
    var c_lens: ImmPointer[UInt32, Self.c_lens_origin]
    var batch_size: Int
    var max_tokens: Int
    var lo: Int64
    var hi: Int64
    var seg: Int
    var base: Int64
    var tok: Int
    var tok_end: Int
    var piece: Int
    var b: Int
    var h: Int
    var tok0: Int
    var n_tok: Int

    def __init__(
        out self,
        q_offs: ImmPointer[UInt32, Self.q_offs_origin],
        c_lens: ImmPointer[UInt32, Self.c_lens_origin],
        batch_size: Int,
        n_cores: Int,
        core_id: Int,
        max_tokens: Int,
    ):
        self.q_offs = q_offs
        self.c_lens = c_lens
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.lo = 0
        self.hi = 0
        self.seg = 0
        self.base = 0
        self.tok = 0
        self.tok_end = 0
        self.piece = 0
        self.b = 0
        self.h = 0
        self.tok0 = 0
        self.n_tok = 0
        var total = Int64(0)
        for b in range(batch_size):
            total += Int64(Self.n_kv_heads) * self._seg_cost(b)
        self.lo = total * Int64(core_id) // Int64(n_cores)
        self.hi = total * Int64(core_id + 1) // Int64(n_cores)

    @inline(.always)
    def _seg_cost(self, b: Int) -> Int64:
        var c = Int(self.c_lens.unsafe_offset(b)[])
        var q = Int(self.q_offs.unsafe_offset(b + 1)[]) - Int(
            self.q_offs.unsafe_offset(b)[]
        )
        return _msa_cost_before[Self.topk, Self.page_size](
            c + q
        ) - _msa_cost_before[Self.topk, Self.page_size](c)

    def _token_at(self, b: Int, cost: Int64) -> Int:
        """The first M-tile boundary of batch `b` at or past `cost`."""
        var c = Int(self.c_lens.unsafe_offset(b)[])
        var q = Int(self.q_offs.unsafe_offset(b + 1)[]) - Int(
            self.q_offs.unsafe_offset(b)[]
        )
        var f0 = _msa_cost_before[Self.topk, Self.page_size](c)

        return min(
            q,
            ceildiv(
                bisect_left(
                    q,
                    cost,
                    lambda (offset: Int) {c, f0} -> Int64: _msa_cost_before[
                        Self.topk, Self.page_size
                    ](c + offset)
                    - f0,
                ),
                Self.tpt,
            )
            * Self.tpt,
        )

    def next(mut self) -> Bool:
        """Advances to the next item; False when the core has none left."""
        while self.tok >= self.tok_end:
            if self.seg >= self.batch_size * Self.n_kv_heads:
                return False
            var b = self.seg // Self.n_kv_heads
            var cost = self._seg_cost(b)
            if self.base + cost > self.lo and self.base < self.hi:
                self.b = b
                self.h = self.seg % Self.n_kv_heads
                self.tok = self._token_at(b, max(self.lo - self.base, Int64(0)))
                self.tok_end = self._token_at(b, min(self.hi - self.base, cost))
                var span = self.tok_end - self.tok
                self.piece = (
                    min(
                        self.max_tokens,
                        ceildiv(
                            ceildiv(span, ceildiv(span, self.max_tokens)),
                            Self.tpt,
                        )
                        * Self.tpt,
                    ) if span
                    > 0 else 0
                )
            self.base += cost
            self.seg += 1
        self.tok0 = self.tok
        self.n_tok = min(self.piece, self.tok_end - self.tok)
        self.tok += self.n_tok
        return True


# Profile record: per core, `MSA_PROF_THREADS` threads (the HVX threads, then
# the HMX thread) of `MSA_PROF_SLOTS` UInt64 each. Slots below
# `MSA_PROF_BARS` are cycles spent in that phase; the rest are counts and the
# thread's whole-kernel cycles.
comptime MSA_PROF_SLOTS: Int = 16
comptime MSA_PROF_THREADS: Int = FA_NUM_HVX_TOTAL + 1
comptime MSA_PROF_PROLOGUE: Int = 0
comptime MSA_PROF_Q_LOAD: Int = 1
comptime MSA_PROF_KV_WAIT: Int = 2
comptime MSA_PROF_CONVERT: Int = 3
comptime MSA_PROF_HMX_QK: Int = 4
comptime MSA_PROF_HMX_PV: Int = 5
comptime MSA_PROF_GATHER: Int = 6
comptime MSA_PROF_SOFTMAX: Int = 7
comptime MSA_PROF_MERGE: Int = 8
comptime MSA_PROF_BARRIER: Int = 9
comptime MSA_PROF_EPILOGUE: Int = 10
comptime MSA_PROF_OTHER: Int = 11
comptime MSA_PROF_BARS: Int = 12
comptime MSA_PROF_TILES: Int = 13
comptime MSA_PROF_BLOCKS: Int = 14
comptime MSA_PROF_TOTAL: Int = 15


struct _MsaProf[enabled: Bool](Movable):
    """Per-thread phase clock: each `lap` charges the cycles since the last
    one to a phase, so the phases partition the thread's time."""

    var acc: SIMD[DType.uint64, MSA_PROF_SLOTS]
    var t0: UInt64
    var t: UInt64

    @inline(.always)
    def __init__(out self):
        self.acc = SIMD[DType.uint64, MSA_PROF_SLOTS](0)
        self.t0 = 0
        comptime if Self.enabled:
            self.t0 = read_cycle_counter()
        self.t = self.t0

    @inline(.always)
    def lap[phase: Int](mut self):
        comptime if Self.enabled:
            var now = read_cycle_counter()
            self.acc[phase] += now - self.t
            self.t = now

    @inline(.always)
    def count[slot: Int](mut self, n: Int = 1):
        comptime if Self.enabled:
            self.acc[slot] += UInt64(n)

    @inline(.always)
    def bar(mut self, thread_id: UInt32):
        """`_msa_bar`, charging unlapped work to OTHER and the wait to
        BARRIER."""
        self.lap[MSA_PROF_OTHER]()
        _msa_bar(thread_id)
        self.lap[MSA_PROF_BARRIER]()
        self.count[MSA_PROF_BARS]()

    @inline(.always)
    def store(
        mut self,
        prof: MutPointer[UInt64, _],
        core_id: Int,
        thread_id: UInt32,
    ):
        comptime if Self.enabled:
            self.lap[MSA_PROF_OTHER]()
            self.acc[MSA_PROF_TOTAL] = self.t - self.t0
            var slot = min(Int(thread_id), MSA_PROF_THREADS - 1)
            var dst = prof.unsafe_offset(
                (core_id * MSA_PROF_THREADS + slot) * MSA_PROF_SLOTS
            )
            comptime for i in range(MSA_PROF_SLOTS):
                dst.unsafe_offset(i)[] = self.acc[i]


def msa_check_launch_shapes(
    mode: StaticString,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    topk: Int,
    num_rows: Int,
    q_heads: Int,
    q_dim: Int,
    sel_heads: Int,
    sel_rows: Int,
    sel_topk: Int,
    batch: Int,
    lut_rows: Int,
    lut_cols: Int,
    clen_rows: Int,
) raises:
    """Validates a launch's operand shapes and caps, for the dispatches of
    `attention.msa.ragged.paged` on QAIC: the overlay and any later
    generated one call this, so the two cannot drift apart. The operand
    list itself must keep tracking the canonical
    `Struct_msa_attention_ragged_paged` (MGP matches overlays by arity)."""
    if batch > _MSA_MAX_BATCH:
        raise Error(mode, ": batch exceeds ", _MSA_MAX_BATCH)
    if lut_cols > _MSA_MAX_PAGES_PER_SEQ:
        raise Error(mode, ": page table wider than ", _MSA_MAX_PAGES_PER_SEQ)
    if q_heads != group * n_kv_heads or q_dim != head_dim:
        raise Error(
            mode,
            ": q must be [rows, ",
            group * n_kv_heads,
            ", ",
            head_dim,
            "] (group * n_kv_heads heads); got [rows, ",
            q_heads,
            ", ",
            q_dim,
            "]",
        )
    if sel_heads != n_kv_heads or sel_rows != num_rows or sel_topk != topk:
        raise Error(
            mode,
            ": d_indices must be [",
            n_kv_heads,
            ", ",
            num_rows,
            ", ",
            topk,
            "] (n_kv_heads, rows, topk); got [",
            sel_heads,
            ", ",
            sel_rows,
            ", ",
            sel_topk,
            "]",
        )
    if lut_rows < batch or clen_rows < batch:
        raise Error(
            mode,
            ": ",
            batch,
            " sequences but ",
            lut_rows,
            " page-table rows and ",
            clen_rows,
            " cache lengths",
        )


def msa_prefill_ragged_paged[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    # Tokens per chunk; 0 takes the VTCM cap. Tests pass a small value to
    # reach the multi-chunk paths at small shapes.
    chunk_tokens: Int = 0,
    # Overlap K/V loads and the HMX and HVX stages; False serializes every
    # stage, which is the bit-identity reference and the A/B baseline.
    pipelined: Bool = True,
    # Stamp per-thread phase cycles into `prof` (see `MSA_PROF_SLOTS`). Off,
    # `prof` is never touched and the code is the unprofiled kernel's.
    profile: Bool = False,
    # `int8` reads an MXINT8 cache: int8 codes with one fp16 scale per
    # `mxint8_block[head_dim]()` channels of each row, from `kv_scales`.
    kv_dtype: DType = DType.float16,
    # Launches of at most this many `total_q * n_kv_heads` tokens split each
    # item's blocks across all cores and reduce the partials (see the body);
    # 0 never splits.
    key_split_tokens: Int = MSA_KEY_SPLIT_TOKENS,
    # Decode mode: key the split's reach on the launch's item count
    # (`batch * n_kv_heads`) instead of its
    # token count, and read `key_split_tokens` as the longest item the
    # exchange must fit — the speculative-verify window — rather than the
    # launch's token reach.
    key_split_items: Bool = False,
    # Zero disables the item-count split; a larger reach forces it for A/B.
    key_split_max_items: Int = num_cores,
    max_batch: Int = _MSA_MAX_BATCH,
    max_pages_per_seq_cap: Int = _MSA_MAX_PAGES_PER_SEQ,
](
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Scalar[kv_dtype], _],
    kv_scales: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    prof: MutPointer[UInt64, _],
    scales_lookup_table: ImmPointer[UInt32, _],
    scales_lut_stride: Int,
):
    """Runs page-selected MSA with its existing scheduling and cache layout.

    On int8, `kv_scales` pages through `scales_lookup_table` (row width
    `scales_lut_stride`), so a KV manager may page the scales apart from the
    values, as Jenga does.
    """
    _msa_attention[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        profile=profile,
        kv_dtype=kv_dtype,
        key_split_tokens=key_split_tokens,
        key_split_items=key_split_items,
        key_split_max_items=key_split_max_items,
        max_batch=max_batch,
        max_pages_per_seq_cap=max_pages_per_seq_cap,
    ](
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        prof,
        q2k,
        topk,
        page_size,
        scales_lookup_table,
        scales_lut_stride,
        ImmPointer[Float16, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
    )


def msa_prefill_ragged_paged[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    # Tokens per chunk; 0 takes the VTCM cap. Tests pass a small value to
    # reach the multi-chunk paths at small shapes.
    chunk_tokens: Int = 0,
    # Overlap K/V loads and the HMX and HVX stages; False serializes every
    # stage, which is the bit-identity reference and the A/B baseline.
    pipelined: Bool = True,
    # Stamp per-thread phase cycles into `prof` (see `MSA_PROF_SLOTS`). Off,
    # `prof` is never touched and the code is the unprofiled kernel's.
    profile: Bool = False,
    # `int8` reads an MXINT8 cache: int8 codes with one fp16 scale per
    # `mxint8_block[head_dim]()` channels of each row, from `kv_scales`.
    kv_dtype: DType = DType.float16,
    # Launches of at most this many `total_q * n_kv_heads` tokens split each
    # item's blocks across all cores and reduce the partials (see the body);
    # 0 never splits.
    key_split_tokens: Int = MSA_KEY_SPLIT_TOKENS,
    # Decode mode: key the split's reach on the launch's item count
    # (`batch * n_kv_heads`) instead of its
    # token count, and read `key_split_tokens` as the longest item the
    # exchange must fit — the speculative-verify window — rather than the
    # launch's token reach.
    key_split_items: Bool = False,
    # Zero disables the item-count split; a larger reach forces it for A/B.
    key_split_max_items: Int = num_cores,
    max_batch: Int = _MSA_MAX_BATCH,
    max_pages_per_seq_cap: Int = _MSA_MAX_PAGES_PER_SEQ,
](
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Scalar[kv_dtype], _],
    kv_scales: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    prof: MutPointer[UInt64, _],
):
    """Runs page-selected MSA with `kv_scales` paged by `kv_lookup_table`:
    the layout of a cache that keeps the scales on the value pages."""
    msa_prefill_ragged_paged[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        profile=profile,
        kv_dtype=kv_dtype,
        key_split_tokens=key_split_tokens,
        key_split_items=key_split_items,
        key_split_max_items=key_split_max_items,
        max_batch=max_batch,
        max_pages_per_seq_cap=max_pages_per_seq_cap,
    ](
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        prof,
        kv_lookup_table,
        max_pages_per_seq,
    )


def _msa_attention[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    # Tokens per chunk; 0 takes the VTCM cap. Tests pass a small value to
    # reach the multi-chunk paths at small shapes.
    chunk_tokens: Int = 0,
    # Overlap K/V loads and the HMX and HVX stages; False serializes every
    # stage, which is the bit-identity reference and the A/B baseline.
    pipelined: Bool = True,
    # Stamp per-thread phase cycles into `prof` (see `MSA_PROF_SLOTS`). Off,
    # `prof` is never touched and the code is the unprofiled kernel's.
    profile: Bool = False,
    # `int8` reads an MXINT8 cache: int8 codes with one fp16 scale per
    # `mxint8_block[head_dim]()` channels of each row, from `kv_scales`.
    kv_dtype: DType = DType.float16,
    # With `int8`: each cache row is the codes then their fp16 scales
    # (`mxint8_row_bytes`), and `kv_scales` is not read.
    kv_fused: Bool = False,
    # Launches of at most this many `total_q * n_kv_heads` tokens split each
    # item's blocks across all cores and reduce the partials (see the body);
    # 0 never splits.
    key_split_tokens: Int = MSA_KEY_SPLIT_TOKENS,
    # Decode mode: key the split's reach on the launch's item count
    # (`batch * n_kv_heads`) instead of its
    # token count, and read `key_split_tokens` as the longest item the
    # exchange must fit — the speculative-verify window — rather than the
    # launch's token reach.
    key_split_items: Bool = False,
    # Zero disables the item-count split; a larger reach forces it for A/B.
    key_split_max_items: Int = num_cores,
    max_batch: Int = _MSA_MAX_BATCH,
    max_pages_per_seq_cap: Int = _MSA_MAX_PAGES_PER_SEQ,
    selected_tokens: Bool = False,
    # A selected-token decode split's per-item exchange cost, in blocks; zero
    # splits every launch within `key_split_max_items`.
    selected_key_split_item_blocks: Int = MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
    # Selected tokens only: visit each item's selection in position order
    # instead of the selector's order (`_msa_sort_selection`).
    sort_selection: Bool = False,
    # Layer stamp ids (`glm53_stamp`) for the end of the block loop and the
    # end of the partial reduction of a launch's first item; negative never
    # stamps. Only the fused layer kernels, which open a trace, pass them.
    stamp_blocks: Int = -1,
    stamp_merge: Int = -1,
    # Page-major dense attention (Qwen QSA prefill): every chunk token visits every
    # page at or before its own; `q2k` is not read unless `sub_block_mask`.
    dense_pages: Bool = False,
    # With `dense_pages`: `q2k` is selection bitmaps `[n_kv_heads, total_q, topk]`
    # of UInt32; bit `j` of word `b` selects keys `[page_size*b + 4j, +4)`.
    sub_block_mask: Bool = False,
    # With `dense_pages`: output rows are multiplied by `sigmoid(gate)`;
    # `gate_proj` is the q|gate projection `[total_q, 2 * H, head_dim]`; one kv
    # head only.
    gate_epilogue: Bool = False,
    # Deferred-KV mode (fp16 only): the DMA thread maps the pages its DMAs
    # read through a `KVPageMap` holding at most `kv_map_budget_bytes` of
    # granules; a selected tile that does not fit is waited in pieces.
    deferred_kv: Bool = False,
    kv_map_slots: Int = page_size + 1,
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
](
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Scalar[kv_dtype], _],
    kv_scales: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    prof: MutPointer[UInt64, _],
    selection_counts: ImmPointer[Int32, _],
    selection_width: Int,
    cache_page_size: Int,
    scales_lookup_table: ImmPointer[UInt32, _],
    scales_lut_stride: Int,
    gate_proj: ImmPointer[Float16, _],
    # The pool as a `DeferredBuffer`, read only in deferred mode; pointer
    # mode passes a zero-count stand-in and its launch maps the whole pool.
    kv_deferred: DeferredBuffer[kv_dtype] = DeferredBuffer[kv_dtype](
        unsafe_device_ptr=Pointer[
            Scalar[kv_dtype], MutUnsafeAnyOrigin
        ].unsafe_dangling(),
        count=0,
    ),
):
    """MSA block-sparse prefill over a paged fp16 or MXINT8 cache.

    Layouts: `q` and `output` are `[total_q, n_kv_heads * group, head_dim]`;
    `kv_blocks` is `[num_blocks, 2, num_layers, page_size, n_kv_heads,
    head_dim]`; `q2k` is `[n_kv_heads, total_q, topk]`. On int8, `kv_scales`
    is `kv_blocks`' layout with `head_dim` replaced by its scale count, paged
    by `scales_lookup_table`; on fp16 and on a `kv_fused` cache it and
    `scales_lookup_table` are never read. `cache_lengths[b]` is
    the pre-step length, so batch `b` attends keys `[0, cache_lengths[b] +
    q_len_b)` and its query `i` sits at position `cache_lengths[b] + i`.

    When the launch is too small to fill the cores, every core walks every
    item in lockstep: each inverts the whole selection, runs a contiguous
    slice of the listed blocks by cost, and the partials then reduce over
    decode's binary tree, the top core storing. Prefill mode keys that
    reach on the launch's token count (`key_split_tokens`); decode mode
    (`key_split_items`) on its item count, since a verify step's token
    count overstates its items `q_len`-fold. The tree's exchange buffers
    alias the resident Q, which is dead after the block loop. A split
    result is deterministic but not bit-identical to the unsplit one,
    whose merge order differs.

    The body itself is scalar. Every HVX loop lives in a `hexagon_hvx`
    helper, which cannot be inlined here: HVX code the compiler is free to
    schedule onto the DMA/HMX thread would hold an HVX context there, and the
    threads would then deadlock at the next barrier
    (`test_qaic_hvx_fn_attribute`).
    """
    comptime D = head_dim
    comptime G = group
    comptime HKV = n_kv_heads
    comptime H = G * HKV
    comptime BLK = page_size
    # Rows per token in VTCM; `GP - G` dead rows when G is not a power of two.
    # Selected-token tiles belong to one query; page-selected MSA retains
    # its multi-query tiles and block-to-query reuse.
    comptime GP = BM if selected_tokens else msa_padded_group[G]()
    comptime TPT = BM // GP
    comptime CAP = msa_selected_tokens_cap[
        D, BLK, topk, max_batch, num_cores, KV_I8, kv_fused
    ]() if selected_tokens else msa_chunk_tokens_cap[
        G, D, BLK, topk, max_batch, max_pages_per_seq_cap, KV_I8, kv_fused
    ]()
    comptime KV_SLOTS = 2 if pipelined else 1
    comptime KV_I8 = kv_dtype == DType.int8
    comptime KV_ELEM = size_of[Scalar[kv_dtype]]()
    comptime KV_TILE_BYTES = BLK * D * 2
    # A fused row sits at `RAW_PITCH` bytes in VTCM.
    comptime RAW_PITCH = msa_kv_raw_row_bytes[D, KV_I8, kv_fused]()
    comptime KV_RAW_BYTES = BLK * RAW_PITCH
    # Scales per row; 0 on fp16, where `mxint8_block` need not divide D.
    comptime SBK = D // mxint8_block[D]() if KV_I8 else 0
    comptime SEP_SC = KV_I8 and not kv_fused
    comptime SC_SLOT = msa_kv_scale_slot_bytes[D, BLK]() if SEP_SC else 0
    comptime Q_TILE_BYTES = BM * D * 2
    comptime S_TILE_BYTES = BM * BLK * 2
    comptime T_CAP = chunk_tokens if chunk_tokens > 0 else CAP
    comptime MPS = ceildiv(
        topk, BLK
    ) if selected_tokens else max_pages_per_seq_cap
    comptime ROWS_CAP = ceildiv(T_CAP * GP, BM) * BM
    comptime assert G >= 1 and G <= BM, (
        "msa prefill keeps a token's heads in one 32-row M tile: group must"
        " be in [1, 32]"
    )
    # The Q gather, Q convert and output store stride over `D // 32`
    # croutons, so D is bounded by the VTCM fit (`T_CAP <= CAP`) and the
    # 16-bit DMA stride checks below, not by the HVX thread count.
    comptime assert D % 64 == 0, "msa prefill converts whole channel croutons"
    comptime assert not (selected_tokens and profile), (
        "profiling is not wired for the selected_tokens path: its entry"
        " points pass no profile buffer"
    )
    comptime assert BLK % 32 == 0, "block size must be whole 32-key groups"
    comptime assert not (
        dense_pages and selected_tokens
    ), "dense_pages is the page-selected path's analytic token list"
    comptime assert (
        dense_pages or not sub_block_mask
    ), "sub_block_mask reads the selection bitmap of the dense page walk"
    comptime assert not dense_pages or key_split_tokens == 0, (
        "the dense page walk has no key split: its one chunk per core needs"
        " no cross-core reduction"
    )
    comptime assert not gate_epilogue or (
        dense_pages and HKV == 1
    ), "gate_epilogue is the dense page walk's, one kv head"
    comptime if deferred_kv:
        comptime assert (
            (selected_tokens or dense_pages)
            and kv_dtype == DType.float16
            and not kv_fused
        ), "the deferred-KV MSA body is the selected-token and dense fp16 paths"
    comptime assert (
        not sub_block_mask or BLK == 128
    ), "the sub-block mask maps 4 keys to a bit of a 32-bit page word"
    comptime assert _MSA_STAGE_ROWS % BM == 0 and _MSA_STAGE_ROWS % GP == 0
    comptime assert (
        kv_dtype == DType.float16 or KV_I8
    ), "msa prefill reads an fp16 or MXINT8 cache"
    comptime assert not kv_fused or KV_I8, "a fused row is an int8 cache's"
    comptime assert (
        not kv_fused or D % 128 == 0
    ), "the converters load a row's scales as one 128 B vector at byte D"
    comptime assert (
        H * D * 2 < 65536
        and HKV * (mxint8_row_stride[D]() if kv_fused else D * KV_ELEM) < 65536
    ), "a DMA row stride exceeds the 16-bit descriptor field"
    comptime assert (
        MPS * 4 < 65536
    ), "a page-table row exceeds the 16-bit DMA width field"
    comptime assert T_CAP >= TPT and T_CAP <= CAP, "chunk does not fit VTCM"
    # A selected item's one-tile Q crouton cannot hold both key-split
    # partials (each carries the running `m` and `l` besides the
    # accumulator), so a split-enabled selected launch widens it.
    comptime Q_CR_BYTES = max(
        ROWS_CAP * D * 2, 2 * msa_key_split_partial_bytes[GP, D](T_CAP)
    ) if selected_tokens and key_split_tokens > 0 else ROWS_CAP * D * 2
    comptime SORT_BYTES = _MSA_SORT_WORDS * 4 if sort_selection else 0
    comptime assert (
        selected_tokens or not sort_selection
    ), "sort_selection orders a selected-token item's selection"
    # `msa_selected_tokens_cap` budgets the one-tile Q crouton, so the
    # widening and the sort bitmap must fit the space that budget leaves.
    comptime assert not selected_tokens or (
        msa_selected_chunk_fixed_bytes[
            D, BLK, topk, max_batch, num_cores, KV_I8, kv_fused
        ]()
        + msa_selected_chunk_bytes_per_token[D, topk]()
        + Q_CR_BYTES
        - ROWS_CAP * D * 2
        + SORT_BYTES
        <= DRAGONFLY_VTCM_BYTES
    ), "the selected-token key-split partials do not fit VTCM"
    # The longest key-split item whose outgoing and incoming partials fit
    # the dead Q crouton; 0 disables the split.
    comptime KS_TOK = msa_key_split_fit[GP, D](
        min(key_split_tokens, T_CAP), Q_CR_BYTES
    ) if key_split_tokens > 0 else 0
    comptime KS_HALF = msa_key_split_partial_bytes[GP, D](KS_TOK)

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_dma = thread_id == UInt32(hmx_thread_id())
    var is_hmx = is_dma
    var is_hvx = thread_id < UInt32(FA_NUM_HVX)
    var n_cores = min(num_cores, Int(npu_num_cores()))
    var pf = _MsaProf[profile]()

    if batch_size <= 0 or batch_size > max_batch:
        return
    comptime if not selected_tokens:
        if max_pages_per_seq > max_pages_per_seq_cap:
            return

    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    var qoffs_raw = vtcm.alloc[alignment=8]((max_batch + 1) * 4)
    var clens_raw = vtcm.alloc[alignment=8](max_batch * 4)
    var lut_raw = vtcm.alloc[alignment=8](
        8 if selected_tokens else max_pages_per_seq_cap * 4
    )
    var lut_raw_nxt = vtcm.alloc[alignment=8](
        8 if selected_tokens else max_pages_per_seq_cap * 4
    )
    # The raw K/V ring takes a second slot when pipelined; the budget
    # reserves both either way.
    var K_rm = vtcm.alloc(KV_SLOTS * KV_RAW_BYTES)
    var V_rm = vtcm.alloc(KV_SLOTS * KV_RAW_BYTES)
    var K_cr = vtcm.alloc(KV_TILE_BYTES)
    var V_cr = vtcm.alloc(KV_TILE_BYTES)
    var Q_tile = vtcm.alloc(2 * Q_TILE_BYTES)
    var PV_tile = vtcm.alloc(2 * Q_TILE_BYTES)
    var S_tile = vtcm.alloc(2 * S_TILE_BYTES)
    var P_tile = vtcm.alloc(2 * S_TILE_BYTES)
    var stage = vtcm.alloc(_MSA_STAGE_ROWS * D * 2)
    var Q_cr = vtcm.alloc(Q_CR_BYTES)
    var O_acc = vtcm.alloc(ROWS_CAP * D * 2)
    # Vector-aligned: the merge loads the block-local state a slot at a time
    # and the running state a token's `GP` rows at a time.
    var m_run = vtcm.alloc[Float32, alignment=HVX_VECTOR_SIZE](T_CAP * GP)
    var l_run = vtcm.alloc[Float32, alignment=HVX_VECTOR_SIZE](T_CAP * GP)
    var m_blk = vtcm.alloc[Float32, alignment=HVX_VECTOR_SIZE](4 * BM)
    var l_blk = vtcm.alloc[Float32, alignment=HVX_VECTOR_SIZE](4 * BM)
    var q2k_v = vtcm.alloc[Int32](T_CAP * topk)
    var tok_list = vtcm.alloc[Int32](T_CAP * topk)
    var blk_list = vtcm.alloc[Int32, alignment=8](MPS)
    var blk_ptr = vtcm.alloc[Int32, alignment=8](MPS + 1)
    var cursor = vtcm.alloc[Int32, alignment=8](
        1 if selected_tokens else FA_NUM_HVX * MPS
    )
    var last_tok = vtcm.alloc[Int32, alignment=8](
        1 if selected_tokens else FA_NUM_HVX * MPS
    )
    # Listed blocks, then this core's slice of them `[lo, hi)`.
    var n_list_v = vtcm.alloc[Int32, alignment=8](4 if selected_tokens else 3)
    var mc_offsets = vtcm.alloc[
        Pointer[UInt32, MutUnsafeAnyOrigin], alignment=8
    ](num_cores)
    var ks_dstoff = vtcm.alloc[UInt32, alignment=8](1)
    # Allocated last: every buffer above sits at the same offset for fp16
    # and int8 caches. On fp16 these alias a live scratch and are never read.
    var K_sc = n_list_v.unsafe_bitcast[UInt8]()
    var V_sc = n_list_v.unsafe_bitcast[UInt8]()
    comptime if SEP_SC:
        K_sc = vtcm.alloc(KV_SLOTS * SC_SLOT)
        V_sc = vtcm.alloc(KV_SLOTS * SC_SLOT)
    # Only the sorting instantiation allocates: every other MSA kernel keeps
    # its VTCM layout byte-identical. The alias is never read when off.
    var sort_bits = n_list_v.unsafe_bitcast[UInt32]()
    comptime if sort_selection:
        sort_bits = vtcm.alloc[UInt32, alignment=8](_MSA_SORT_WORDS)

    var q_offs = qoffs_raw.unsafe_bitcast[UInt32]()
    var c_lens = clens_raw.unsafe_bitcast[UInt32]()
    var lut = lut_raw.unsafe_bitcast[UInt32]()
    var lut_nxt = lut_raw_nxt.unsafe_bitcast[UInt32]()
    comptime if selected_tokens:
        # Read only: the selected-token path reads the page table in place.
        lut = kv_lookup_table.unsafe_mut_cast[True]().as_unsafe_any_origin()
    var o_acc_h = O_acc.unsafe_bitcast[Float16]()
    # The chunk's selection bitmap rows (`sub_block_mask`): token `t`'s word of
    # page `b` is `sel_words[t * topk + b]`.
    var sel_words = q2k_v.unsafe_bitcast[UInt32]()

    if is_dma:
        # Must precede the metadata DMAs.
        _ = hmx_matmul_bias_init_16b()
        var qoff_bytes = UInt32((batch_size + 1) * 4)
        var hq = DMAOps.submit_2d_unsafe(
            thread_id,
            q_offsets.unsafe_bitcast[UInt8](),
            qoffs_raw,
            1,
            qoff_bytes,
            qoff_bytes,
            qoff_bytes,
            True,
            0,
        )
        _ = qshim_udma_wait(hq)
        comptime if selected_tokens:
            for b in range(batch_size):
                c_lens.unsafe_offset(b)[] = 0
        else:
            var clen_bytes = UInt32(batch_size * 4)
            var hc = DMAOps.submit_2d_unsafe(
                thread_id,
                cache_lengths.unsafe_bitcast[UInt8](),
                clens_raw,
                1,
                clen_bytes,
                clen_bytes,
                clen_bytes,
                True,
                0,
            )
            _ = qshim_udma_wait(hc)
    comptime if GP != G:
        # The Q DMA writes only each token's `G` live rows, so the dead rows
        # zeroed here stay zero. This precedes the barrier that precedes
        # every Q DMA.
        if is_hvx:
            _msa_zero_stage[D](stage, thread_id)
    pf.lap[MSA_PROF_PROLOGUE]()
    pf.bar(thread_id)

    var qk_dims = HMXMatmulDims(BM, BLK, D)
    var pv_dims = HMXMatmulDims(BM, D, BLK)

    # The DMA thread's in-flight K and V descriptors, then on int8 the K and
    # V scale descriptors.
    comptime N_HANDLES = 1 if selected_tokens or kv_fused else (
        4 if SEP_SC else 2
    )
    var kv_handles = SIMD[DType.uint32, N_HANDLES](0)

    # The tree takes one multicast syncpoint per edge, of 16.
    var tree_ok = (
        n_cores > 1 and (n_cores & (n_cores - 1)) == 0 and n_cores <= 16
    )
    var key_split = False
    comptime if key_split_items and selected_tokens:
        # A selected item is one query token, so a launch holds `total_q *
        # n_kv_heads` items, each within the one-token partial. Every core
        # reads the same counts, so every core decides alike.
        var items = (
            Int(q_offs.unsafe_offset(batch_size)[]) - Int(q_offs[])
        ) * HKV
        var max_blocks = 0
        for row in range(
            Int(q_offs[]), Int(q_offs.unsafe_offset(batch_size)[])
        ):
            var count = min(
                max(Int(selection_counts.unsafe_offset(row)[]), 0),
                selection_width,
            )
            max_blocks = max(max_blocks, ceildiv(count, BLK))
        var split_item_limit = (
            n_cores if key_split_max_items == num_cores else key_split_max_items
        )
        key_split = (
            tree_ok
            and KS_TOK > 0
            and items < split_item_limit
            and max_blocks * (n_cores - items)
            > items * selected_key_split_item_blocks
        )
    elif key_split_items:
        # Decode reach: a verify step's token count overstates its item
        # count `q_len`-fold, so a batch of 8 eight-token drafts would
        # never split on tokens while half the cores idle. The longest
        # sequence bounds every item's partial; `q_offs` is loaded and
        # barriered above, so every core scans the same rows and decides
        # alike, as the tree's barriers require.
        var max_seq_tok = 0
        for b in range(batch_size):
            max_seq_tok = max(
                max_seq_tok,
                Int(q_offs.unsafe_offset(b + 1)[])
                - Int(q_offs.unsafe_offset(b)[]),
            )
        var split_item_limit = (
            n_cores if key_split_max_items == num_cores else key_split_max_items
        )
        key_split = (
            tree_ok
            and KS_TOK > 0
            and batch_size * HKV < split_item_limit
            and max_seq_tok <= KS_TOK
        )
    else:
        var total_tok = Int(q_offs.unsafe_offset(batch_size)[]) - Int(q_offs[])
        key_split = (
            tree_ok
            and KS_TOK > 0
            and total_tok <= KS_TOK
            and total_tok * HKV <= key_split_tokens
        )
    var ks_rounds = Int(log2_floor(n_cores))
    var ks_full_mask = UInt32((1 << n_cores) - 1)
    var ks_root = core_id == n_cores - 1
    var ks_out = Q_cr
    var ks_peer = Q_cr.unsafe_offset(KS_HALF)
    if key_split and is_dma:
        for c in range(n_cores):
            mc_offsets.unsafe_offset(c)[] = Pointer[
                UInt32, MutUnsafeAnyOrigin
            ].unsafe_dangling()
        ks_dstoff[] = UInt32(Int(ks_peer) - Int(vtcm.base))

    # The pool's page map (deferred-KV mode). Every thread builds one, but
    # only the DMA thread forms KV addresses, so only its map is read and
    # released. Pointer mode holds a zero-size `NoPageMap`.
    comptime kv_map_max_run_bytes = kv_map_budget_bytes // kv_map_slots
    comptime kv_map_granules = kv_map_budget_bytes // KV_MAP_GRANULE_BYTES
    # A block walk keeps two blocks in flight. A block under 32 MiB spans at
    # most 3 granules, so 8 holds two with 2 of slack; the abort below checks
    # one block only. `KVPageMap` compiles with at most 64.
    comptime assert (
        not deferred_kv or 8 <= kv_map_granules <= KV_PAGE_MAP_MAX_GRANULES
    ), "msa selected attention: kv_map_budget_bytes must hold 8 to 64 granules"
    comptime MapT = (
        KVPageMap[
            kv_dtype, kv_map_slots, kv_map_max_run_bytes, kv_map_granules
        ] if deferred_kv else NoPageMap
    )
    var kv_page_map: MapT
    comptime if deferred_kv:
        # A block and its boundary crossing must fit the granule cap; the
        # pool's dims are runtime here, so the check is an early abort.
        var block_bytes = (
            2
            * num_layers
            * cache_page_size
            * HKV
            * D
            * size_of[Scalar[kv_dtype]]()
        )
        if block_bytes // KV_MAP_GRANULE_BYTES + 2 > kv_map_granules:
            abort(
                "msa selected attention: one cache page exceeds the map budget"
            )
        kv_page_map = KVPageMap[
            kv_dtype, kv_map_slots, kv_map_max_run_bytes, kv_map_granules
        ](
            kv_deferred,
            2 * num_layers * cache_page_size * HKV * D,
        )
    else:
        kv_page_map = NoPageMap()
    var kv_page_map_ptr = Pointer(to=kv_page_map).as_unsafe_any_origin()

    # The softmax scales its probabilities and block maxima by `scale`
    # rounded to fp16, and rounding is a pair of scalar libcalls on this
    # target (`__truncsfhf2` / `__extendhfsf2`); round once per launch here
    # so no tile pays them, and every block keeps sharing one rounded scale.
    var scale_r = scale.cast[DType.float16]().cast[DType.float32]()
    comptime work_topk = ceildiv(topk, BLK) if selected_tokens else topk
    var items = MsaWorkItems[work_topk, BLK, TPT, HKV](
        q_offs,
        c_lens,
        batch_size,
        1 if key_split else n_cores,
        0 if key_split else core_id,
        T_CAP,
    )
    var lut_b = -1
    # The row of sequence `lut_pf_b` is in flight into `lut_nxt`, or -1.
    var lut_pf_b = -1
    var lut_pf_h = UInt32(0)
    var item_idx = 0
    while items.next():
        item_idx += 1
        var b = items.b
        var h = items.h
        var tok0 = items.tok0
        var n_tok = items.n_tok
        var q0 = Int(q_offs.unsafe_offset(b)[])
        var q_len = Int(q_offs.unsafe_offset(b + 1)[]) - q0
        var n_rows = n_tok * GP
        var cache_len = Int(c_lens.unsafe_offset(b)[])
        var seqlen_k = cache_len + q_len
        # Clamped to the page table's width so a cache longer than the table
        # cannot index the inversion tables or `lut` out of bounds.
        var num_blocks = min(ceildiv(seqlen_k, BLK), max_pages_per_seq)
        # The sequence's live pages, the bound the deferred page map's run
        # extension never reads past.
        var live_pages = min(
            ceildiv(cache_len + q_len, cache_page_size), max_pages_per_seq
        )
        var first_qpos = tok0 + cache_len
        # The chunk's selection bitmap DMA (`sub_block_mask`), waited by the
        # DMA thread once the Q rows are in.
        var sel_h = UInt32(0)
        # The first group of gate rows (`gate_epilogue`), loaded under the
        # block loop.
        var gate_h = UInt32(0)
        pf.lap[MSA_PROF_OTHER]()

        # Prologue: the chunk's selection, inverted as a counting sort split
        # by token range across the HVX threads (the same lists
        # `msa_invert_chunk_selection` builds), with the per-block offsets on
        # the DMA thread.
        if is_dma:
            comptime if not selected_tokens:
                # Only this thread reads the page table. A sequence's items run
                # back to back, so its row loads once, and the next sequence's
                # row loads under this item's work.
                if b != lut_b:
                    if b == lut_pf_b:
                        _ = qshim_udma_wait(lut_pf_h)
                        var t = lut
                        lut = lut_nxt
                        lut_nxt = t
                        lut_pf_b = -1
                    else:
                        var lut_bytes = UInt32(num_blocks * 4)
                        var hl = DMAOps.submit_2d_unsafe(
                            thread_id,
                            (
                                kv_lookup_table.unsafe_offset(
                                    b * max_pages_per_seq
                                )
                            ).unsafe_bitcast[UInt8](),
                            lut.unsafe_bitcast[UInt8](),
                            1,
                            lut_bytes,
                            lut_bytes,
                            lut_bytes,
                            True,
                            0,
                        )
                        _ = qshim_udma_wait(hl)
                    lut_b = b
                    if lut_pf_b >= 0:
                        # A prefetch for a sequence that never came; `lut_nxt`
                        # is free again once it lands.
                        _ = qshim_udma_wait(lut_pf_h)
                        lut_pf_b = -1
                    if b + 1 < batch_size:
                        var nq = Int(q_offs.unsafe_offset(b + 2)[]) - Int(
                            q_offs.unsafe_offset(b + 1)[]
                        )
                        var nblocks = min(
                            ceildiv(
                                Int(c_lens.unsafe_offset(b + 1)[]) + nq, BLK
                            ),
                            max_pages_per_seq,
                        )
                        if nblocks > 0:
                            var nbytes = UInt32(nblocks * 4)
                            lut_pf_h = DMAOps.submit_2d_unsafe(
                                thread_id,
                                (
                                    kv_lookup_table.unsafe_offset(
                                        (b + 1) * max_pages_per_seq
                                    )
                                ).unsafe_bitcast[UInt8](),
                                lut_nxt.unsafe_bitcast[UInt8](),
                                1,
                                nbytes,
                                nbytes,
                                nbytes,
                                True,
                                0,
                            )
                            lut_pf_b = b + 1
            var offset = (h * total_q + q0 + tok0) * topk
            var n_indices = n_tok * topk
            comptime if selected_tokens:
                offset = (q0 + tok0) * selection_width
                n_indices = min(
                    max(Int(selection_counts.unsafe_offset(q0 + tok0)[]), 0),
                    selection_width,
                )
                n_list_v.unsafe_offset(3)[] = Int32(n_indices)
            comptime if not dense_pages or sub_block_mask:
                if not selected_tokens or n_indices > 0:
                    var hs = DMAOps.submit_linear_copy(
                        thread_id,
                        q2k.unsafe_offset(offset).unsafe_bitcast[UInt8](),
                        n_indices * size_of[Int32](),
                        q2k_v.unsafe_bitcast[UInt8](),
                        0,
                    )
                    comptime if sub_block_mask:
                        sel_h = hs
                    else:
                        _ = qshim_udma_wait(hs)
                        comptime if sort_selection:
                            # False (selection untouched, selector order)
                            # past `_MSA_SORT_MAX_POS` positions: the safe
                            # fallback.
                            _ = _msa_sort_selection(q2k_v, n_indices, sort_bits)
        pf.lap[MSA_PROF_PROLOGUE]()
        pf.bar(thread_id)
        comptime if dense_pages:
            # Every page's token list is a contiguous range of this one
            # identity list.
            if is_hvx:
                _msa_fill_identity(tok_list, n_tok, thread_id)
        elif not selected_tokens:
            if is_hvx:
                _msa_invert_count[topk, BLK, FA_NUM_HVX](
                    q2k_v,
                    n_tok,
                    first_qpos,
                    num_blocks,
                    cursor.unsafe_offset(Int(thread_id) * MPS),
                    last_tok.unsafe_offset(Int(thread_id) * MPS),
                    thread_id,
                )
        pf.lap[MSA_PROF_PROLOGUE]()
        pf.bar(thread_id)
        comptime if selected_tokens:
            # The selector already applies causality. In packed coordinates
            # every live token is visible, including a short final tile.
            seqlen_k = Int(n_list_v.unsafe_offset(3)[])
            first_qpos = seqlen_k
        if is_dma:
            var n_listed: Int
            comptime if selected_tokens:
                n_listed = ceildiv(seqlen_k, BLK)
                for block in range(n_listed):
                    blk_list.unsafe_offset(block)[] = Int32(block)
                    blk_ptr.unsafe_offset(block)[] = Int32(block)
                    tok_list.unsafe_offset(block)[] = 0
                blk_ptr.unsafe_offset(n_listed)[] = Int32(n_listed)
            elif dense_pages:
                # Pages 0 through the chunk's last position's page.
                n_listed = min(ceildiv(first_qpos + n_tok, BLK), num_blocks)
            else:
                n_listed = _msa_invert_offsets[FA_NUM_HVX, MPS](
                    cursor, num_blocks, blk_list, blk_ptr
                )
            n_list_v[] = Int32(n_listed)
            var lo_hi = (0, n_listed)
            if key_split:
                lo_hi = msa_key_split_slice[TPT](
                    blk_ptr, n_listed, core_id, n_cores
                )
            n_list_v.unsafe_offset(1)[] = Int32(lo_hi[0])
            n_list_v.unsafe_offset(2)[] = Int32(lo_hi[1])
            comptime if pipelined:
                # The slice's first block loads under the Q load.
                if lo_hi[0] < lo_hi[1]:
                    var blk0 = Int(blk_list.unsafe_offset(lo_hi[0])[])
                    comptime if dense_pages:
                        blk0 = lo_hi[0]
                    comptime if selected_tokens:
                        kv_handles[0] = _msa_submit_selected_tile[
                            D, HKV, kv_fused, deferred_kv, MapT
                        ](
                            thread_id,
                            kv_blocks,
                            lut.unsafe_offset(b * max_pages_per_seq),
                            q2k_v.unsafe_offset(blk0 * BLK),
                            cache_page_size,
                            h,
                            Int(layer_idx),
                            num_layers,
                            min(BLK, seqlen_k - blk0 * BLK),
                            K_rm,
                            V_rm,
                            kv_scales,
                            scales_lookup_table.unsafe_offset(
                                b * scales_lut_stride
                            ),
                            K_sc.unsafe_bitcast[Float16](),
                            V_sc.unsafe_bitcast[Float16](),
                            kv_page_map_ptr,
                            live_pages,
                        )
                    else:
                        var kvp, pg = _msa_block_src[deferred_kv](
                            kv_page_map, kv_blocks, Int(lut), blk0, live_pages
                        )
                        kv_handles = _msa_submit_block[
                            D, BLK, HKV, SBK, N_HANDLES, kv_fused
                        ](
                            thread_id,
                            kvp,
                            kv_scales,
                            pg,
                            _msa_scale_page[SEP_SC](
                                scales_lookup_table,
                                b * scales_lut_stride + blk0,
                            ),
                            h,
                            Int(layer_idx),
                            num_layers,
                            min(BLK, seqlen_k - blk0 * BLK),
                            K_rm,
                            V_rm,
                            K_sc,
                            V_sc,
                        )
        if is_hvx:
            _msa_reset_acc[D](o_acc_h, m_run, l_run, n_rows, thread_id)
        pf.lap[MSA_PROF_PROLOGUE]()
        pf.bar(thread_id)
        comptime if not selected_tokens and not dense_pages:
            if is_hvx:
                _msa_invert_scatter[topk, BLK, FA_NUM_HVX](
                    q2k_v,
                    n_tok,
                    first_qpos,
                    num_blocks,
                    cursor.unsafe_offset(Int(thread_id) * MPS),
                    last_tok.unsafe_offset(Int(thread_id) * MPS),
                    tok_list,
                    thread_id,
                )
        pf.lap[MSA_PROF_PROLOGUE]()

        var li_lo = Int(n_list_v.unsafe_offset(1)[])
        var li_hi = Int(n_list_v.unsafe_offset(2)[])

        # Q enters through the row-major stage and is croutonized once.
        var q_src = q.unsafe_offset(((q0 + tok0) * H + h * G) * D)
        for row0 in range(0, n_rows if li_lo < li_hi else 0, _MSA_STAGE_ROWS):
            var rows = min(_MSA_STAGE_ROWS, n_rows - row0)
            if is_dma:
                _ = qshim_udma_wait(
                    _msa_submit_q_slice[G, GP, H, D](
                        thread_id, q_src, row0, rows, stage
                    )
                )
            pf.lap[MSA_PROF_Q_LOAD]()
            pf.bar(thread_id)
            if is_hvx:
                _msa_croutonize_stage[D](Q_cr, stage, row0, rows, thread_id)
            pf.lap[MSA_PROF_Q_LOAD]()
            pf.bar(thread_id)

        comptime if sub_block_mask:
            # The bitmap rows landed under the Q loads; the softmax of the
            # first block is their first reader, after this barrier.
            if is_dma:
                _ = qshim_udma_wait(sel_h)
            pf.bar(thread_id)

        comptime if gate_epilogue:
            # The Q stage is dead once Q is croutonized: the first gate group
            # lands in its first half under the block loop.
            if is_dma:
                gate_h = _msa_submit_gate_group[G, H, D, MSA_GATE_TOKENS](
                    thread_id,
                    gate_proj,
                    q0 + tok0,
                    min(MSA_GATE_TOKENS, n_tok),
                    stage,
                )

        # A one-token item's every listed block gathers the same M tile
        # (all slots repeat its only token), so fill the pipeline's Q slots
        # once here and skip the per-block gathers. Gated on the item's
        # actual length: speculative verify shares this dispatch and can
        # carry several tokens.
        var q_fixed = n_tok == 1 and li_lo < li_hi
        if is_hvx and q_fixed:
            _msa_gather_q_fixed[GP, D](Q_tile, Q_cr, thread_id)
            pf.lap[MSA_PROF_GATHER]()

        for li in range(li_lo, li_hi):
            var blk = Int(blk_list.unsafe_offset(li)[])
            var e0 = Int(blk_ptr.unsafe_offset(li)[])
            var e_end = Int(blk_ptr.unsafe_offset(li + 1)[])
            comptime if dense_pages:
                # Page `li` is seen by the chunk tokens at or past its first
                # key; they are one contiguous range of the identity list.
                blk = li
                e0 = max(0, li * BLK - first_qpos)
                e_end = n_tok
            var key0 = blk * BLK
            var kv_rows = min(BLK, seqlen_k - key0)
            var slot = (li - li_lo) % KV_SLOTS
            var k_rm = K_rm.unsafe_offset(slot * KV_RAW_BYTES)
            var v_rm = V_rm.unsafe_offset(slot * KV_RAW_BYTES)
            var k_sc = K_sc.unsafe_offset(slot * SC_SLOT)
            var v_sc = V_sc.unsafe_offset(slot * SC_SLOT)

            if is_dma:
                comptime if not pipelined:
                    comptime if selected_tokens:
                        kv_handles[0] = _msa_submit_selected_tile[
                            D, HKV, kv_fused, deferred_kv, MapT
                        ](
                            thread_id,
                            kv_blocks,
                            lut.unsafe_offset(b * max_pages_per_seq),
                            q2k_v.unsafe_offset(key0),
                            cache_page_size,
                            h,
                            Int(layer_idx),
                            num_layers,
                            kv_rows,
                            k_rm,
                            v_rm,
                            kv_scales,
                            scales_lookup_table.unsafe_offset(
                                b * scales_lut_stride
                            ),
                            k_sc.unsafe_bitcast[Float16](),
                            v_sc.unsafe_bitcast[Float16](),
                            kv_page_map_ptr,
                            live_pages,
                        )
                    else:
                        var kvp, pg = _msa_block_src[deferred_kv](
                            kv_page_map, kv_blocks, Int(lut), blk, live_pages
                        )
                        kv_handles = _msa_submit_block[
                            D, BLK, HKV, SBK, N_HANDLES, kv_fused
                        ](
                            thread_id,
                            kvp,
                            kv_scales,
                            pg,
                            _msa_scale_page[SEP_SC](
                                scales_lookup_table,
                                b * scales_lut_stride + blk,
                            ),
                            h,
                            Int(layer_idx),
                            num_layers,
                            kv_rows,
                            k_rm,
                            v_rm,
                            k_sc,
                            v_sc,
                        )
                comptime for i in range(N_HANDLES):
                    _ = qshim_udma_wait(kv_handles[i])
            pf.lap[MSA_PROF_KV_WAIT]()
            pf.count[MSA_PROF_BLOCKS]()
            pf.bar(thread_id)
            # Rows past the cache end are zeroed, never left stale: a NaN in
            # stale VTCM survives the mask in P*V. The int8 builders widen
            # those rows to zero themselves.
            comptime if not KV_I8:
                if kv_rows < BLK:
                    if is_hvx:
                        _msa_zero_tail_rows[D, BLK](
                            k_rm, v_rm, kv_rows, thread_id
                        )
                    pf.lap[MSA_PROF_CONVERT]()
                    pf.bar(thread_id)
            if is_hvx:
                comptime if KV_I8:
                    comptime if kv_fused:
                        # Each row's scales follow its codes.
                        _cm_i8_to_crouton_mxblock[
                            D=D,
                            BS=D // SBK,
                            _BN=BLK,
                            ROW_PITCH=RAW_PITCH,
                            SC_STRIDE=RAW_PITCH // 2,
                        ](
                            K_cr,
                            k_rm,
                            k_rm.unsafe_offset(D).unsafe_bitcast[Float16](),
                            kv_rows,
                            thread_id,
                        )
                        _rm_i8_to_crouton_mxblock[
                            D=D,
                            BS=D // SBK,
                            _BN=BLK,
                            ROW_PITCH=RAW_PITCH,
                            SC_STRIDE=RAW_PITCH // 2,
                        ](
                            V_cr,
                            v_rm,
                            v_rm.unsafe_offset(D).unsafe_bitcast[Float16](),
                            kv_rows,
                            thread_id,
                        )
                    else:
                        _cm_i8_to_crouton_mxblock[D=D, BS=D // SBK, _BN=BLK](
                            K_cr,
                            k_rm,
                            k_sc.unsafe_bitcast[Float16](),
                            kv_rows,
                            thread_id,
                        )
                        _rm_i8_to_crouton_mxblock[D=D, BS=D // SBK, _BN=BLK](
                            V_cr,
                            v_rm,
                            v_sc.unsafe_bitcast[Float16](),
                            kv_rows,
                            thread_id,
                        )
                else:
                    _cm_f16_to_crouton[D=D, _BN=BLK](
                        K_cr, k_rm, kv_rows, thread_id
                    )
                    _rm_f16_to_crouton[D=D, _BN=BLK](
                        V_cr, v_rm, kv_rows, thread_id
                    )
                pf.lap[MSA_PROF_CONVERT]()
                comptime if pipelined:
                    if not q_fixed:
                        _msa_gather_q_tile[GP, D](
                            Q_tile,
                            Q_cr,
                            tok_list.unsafe_offset(e0),
                            min(TPT, e_end - e0),
                            thread_id,
                        )
                        pf.lap[MSA_PROF_GATHER]()
            pf.bar(thread_id)
            # AI200 workaround: a PV matmul on a V tile with zero-padded key
            # rows faults the NSP on AI200, so a partial block's padded rows
            # get finite varied values instead. P is exactly zero in those
            # columns, so the output does not change.
            comptime if is_aic200():
                if kv_rows < BLK:
                    if is_hvx:
                        _msa_fill_v_tail[D, BLK](V_cr, kv_rows, thread_id)
                    pf.lap[MSA_PROF_CONVERT]()
                    pf.bar(thread_id)

            comptime if pipelined:
                # The raw slot just converted is free; fetch the next block
                # under this one's tiles.
                if is_dma and li + 1 < li_hi:
                    var nxt = Int(blk_list.unsafe_offset(li + 1)[])
                    comptime if dense_pages:
                        nxt = li + 1
                    var nxt_slot = (li + 1 - li_lo) % KV_SLOTS
                    comptime if selected_tokens:
                        kv_handles[0] = _msa_submit_selected_tile[
                            D, HKV, kv_fused, deferred_kv, MapT
                        ](
                            thread_id,
                            kv_blocks,
                            lut.unsafe_offset(b * max_pages_per_seq),
                            q2k_v.unsafe_offset(nxt * BLK),
                            cache_page_size,
                            h,
                            Int(layer_idx),
                            num_layers,
                            min(BLK, seqlen_k - nxt * BLK),
                            K_rm.unsafe_offset(nxt_slot * KV_RAW_BYTES),
                            V_rm.unsafe_offset(nxt_slot * KV_RAW_BYTES),
                            kv_scales,
                            scales_lookup_table.unsafe_offset(
                                b * scales_lut_stride
                            ),
                            K_sc.unsafe_offset(
                                nxt_slot * SC_SLOT
                            ).unsafe_bitcast[Float16](),
                            V_sc.unsafe_offset(
                                nxt_slot * SC_SLOT
                            ).unsafe_bitcast[Float16](),
                            kv_page_map_ptr,
                            live_pages,
                        )
                    else:
                        var kvp, pg = _msa_block_src[deferred_kv](
                            kv_page_map, kv_blocks, Int(lut), nxt, live_pages
                        )
                        kv_handles = _msa_submit_block[
                            D, BLK, HKV, SBK, N_HANDLES, kv_fused
                        ](
                            thread_id,
                            kvp,
                            kv_scales,
                            pg,
                            _msa_scale_page[SEP_SC](
                                scales_lookup_table,
                                b * scales_lut_stride + nxt,
                            ),
                            h,
                            Int(layer_idx),
                            num_layers,
                            min(BLK, seqlen_k - nxt * BLK),
                            K_rm.unsafe_offset(nxt_slot * KV_RAW_BYTES),
                            V_rm.unsafe_offset(nxt_slot * KV_RAW_BYTES),
                            K_sc.unsafe_offset(nxt_slot * SC_SLOT),
                            V_sc.unsafe_offset(nxt_slot * SC_SLOT),
                        )
                    pf.lap[MSA_PROF_KV_WAIT]()
                # Step i, one barrier: QK(i) and PV(i-2) on HMX beside
                # gather(i+1), softmax(i-1) and merge(i-3) on HVX. Q, S, P and
                # PV tiles alternate between two slots and the block-local
                # (m, l) rotate through four, so no stage writes a slot the
                # other side reads in the same step. Merges stay in tile
                # order, so the arithmetic matches the serialized loop bit
                # for bit.
                var n_tiles = ceildiv(e_end - e0, TPT)
                pf.count[MSA_PROF_TILES](n_tiles)
                for i in range(n_tiles + 3):
                    if is_hmx:
                        if i < n_tiles:
                            _msa_hmx_matmul(
                                S_tile.unsafe_offset((i % 2) * S_TILE_BYTES),
                                Q_tile.unsafe_offset((i % 2) * Q_TILE_BYTES),
                                K_cr,
                                qk_dims,
                            )
                            pf.lap[MSA_PROF_HMX_QK]()
                        if i >= 2 and i <= n_tiles + 1:
                            _msa_hmx_matmul(
                                PV_tile.unsafe_offset((i % 2) * Q_TILE_BYTES),
                                P_tile.unsafe_offset((i % 2) * S_TILE_BYTES),
                                V_cr,
                                pv_dims,
                            )
                            pf.lap[MSA_PROF_HMX_PV]()
                    if is_hvx:
                        if i + 1 < n_tiles and not q_fixed:
                            var e_g = e0 + (i + 1) * TPT
                            _msa_gather_q_tile[GP, D](
                                Q_tile.unsafe_offset(
                                    ((i + 1) % 2) * Q_TILE_BYTES
                                ),
                                Q_cr,
                                tok_list.unsafe_offset(e_g),
                                min(TPT, e_end - e_g),
                                thread_id,
                            )
                            pf.lap[MSA_PROF_GATHER]()
                        if i >= 1 and i <= n_tiles:
                            var e_s = e0 + (i - 1) * TPT
                            comptime if sub_block_mask:
                                _msa_block_softmax_sub[GP, BLK](
                                    S_tile.unsafe_offset(
                                        ((i - 1) % 2) * S_TILE_BYTES
                                    ),
                                    P_tile.unsafe_offset(
                                        ((i - 1) % 2) * S_TILE_BYTES
                                    ),
                                    m_blk.unsafe_offset(((i - 1) % 4) * BM),
                                    l_blk.unsafe_offset(((i - 1) % 4) * BM),
                                    tok_list.unsafe_offset(e_s),
                                    min(TPT, e_end - e_s),
                                    first_qpos - key0,
                                    seqlen_k - 1 - key0,
                                    scale_r,
                                    sel_words.unsafe_offset(blk),
                                    topk,
                                    thread_id,
                                )
                            else:
                                _msa_block_softmax[GP, BLK, selected_tokens](
                                    S_tile.unsafe_offset(
                                        ((i - 1) % 2) * S_TILE_BYTES
                                    ),
                                    P_tile.unsafe_offset(
                                        ((i - 1) % 2) * S_TILE_BYTES
                                    ),
                                    m_blk.unsafe_offset(((i - 1) % 4) * BM),
                                    l_blk.unsafe_offset(((i - 1) % 4) * BM),
                                    tok_list.unsafe_offset(e_s),
                                    min(TPT, e_end - e_s),
                                    first_qpos - key0,
                                    seqlen_k - 1 - key0,
                                    scale_r,
                                    thread_id,
                                )
                            pf.lap[MSA_PROF_SOFTMAX]()
                        if i >= 3:
                            var e_m = e0 + (i - 3) * TPT
                            _msa_merge_tile[
                                GP, D, selected_tokens, sub_block_mask
                            ](
                                O_acc,
                                PV_tile.unsafe_offset(
                                    ((i - 3) % 2) * Q_TILE_BYTES
                                ),
                                m_run,
                                l_run,
                                m_blk.unsafe_offset(((i - 3) % 4) * BM),
                                l_blk.unsafe_offset(((i - 3) % 4) * BM),
                                tok_list.unsafe_offset(e_m),
                                min(TPT, e_end - e_m),
                                thread_id,
                            )
                            pf.lap[MSA_PROF_MERGE]()
                    pf.bar(thread_id)
            else:
                pf.count[MSA_PROF_TILES](ceildiv(e_end - e0, TPT))
                for e_tile in range(e0, e_end, TPT):
                    var n_tt = min(TPT, e_end - e_tile)

                    if is_hvx and not q_fixed:
                        _msa_gather_q_tile[GP, D](
                            Q_tile,
                            Q_cr,
                            tok_list.unsafe_offset(e_tile),
                            n_tt,
                            thread_id,
                        )
                        pf.lap[MSA_PROF_GATHER]()
                    pf.bar(thread_id)

                    if is_hmx:
                        _msa_hmx_matmul(
                            S_tile,
                            Q_tile,
                            K_cr,
                            qk_dims,
                        )
                        pf.lap[MSA_PROF_HMX_QK]()
                    pf.bar(thread_id)

                    if is_hvx:
                        comptime if sub_block_mask:
                            _msa_block_softmax_sub[GP, BLK](
                                S_tile,
                                P_tile,
                                m_blk,
                                l_blk,
                                tok_list.unsafe_offset(e_tile),
                                n_tt,
                                first_qpos - key0,
                                seqlen_k - 1 - key0,
                                scale_r,
                                sel_words.unsafe_offset(blk),
                                topk,
                                thread_id,
                            )
                        else:
                            _msa_block_softmax[GP, BLK, selected_tokens](
                                S_tile,
                                P_tile,
                                m_blk,
                                l_blk,
                                tok_list.unsafe_offset(e_tile),
                                n_tt,
                                first_qpos - key0,
                                seqlen_k - 1 - key0,
                                scale_r,
                                thread_id,
                            )
                        pf.lap[MSA_PROF_SOFTMAX]()
                    pf.bar(thread_id)

                    if is_hmx:
                        _msa_hmx_matmul(
                            PV_tile,
                            P_tile,
                            V_cr,
                            pv_dims,
                        )
                        pf.lap[MSA_PROF_HMX_PV]()
                    pf.bar(thread_id)

                    if is_hvx:
                        _msa_merge_tile[GP, D, selected_tokens, sub_block_mask](
                            O_acc,
                            PV_tile,
                            m_run,
                            l_run,
                            m_blk,
                            l_blk,
                            tok_list.unsafe_offset(e_tile),
                            n_tt,
                            thread_id,
                        )
                        pf.lap[MSA_PROF_MERGE]()
                    pf.bar(thread_id)

        comptime if stamp_blocks >= 0:
            if item_idx == 1:
                glm53_stamp(stamp_blocks)
        if key_split:
            # Decode's tree over the cores: at round `r` the core whose low
            # `r` bits are set and bit `r` clear sends its partial to `core |
            # bit`, which merges it. One syncpoint per tree edge, and a
            # full-mask core barrier before the first round (the buffers
            # alias every core's Q) and after each (the next round reuses
            # them), every core taking part.
            pf.bar(thread_id)
            if is_dma:
                _ = qshim_sync_nsps(ks_full_mask)
            pf.bar(thread_id)
            for r in range(ks_rounds):
                var bit = 1 << r
                var lowmask = bit - 1
                var in_tree = (core_id & lowmask) == lowmask
                var is_recv = in_tree and (core_id & bit) != 0
                var is_send = in_tree and not is_recv
                var sp_edge = UInt32(
                    n_cores - (n_cores >> r) + (core_id >> (r + 1))
                )
                if is_send and is_hvx:
                    _msa_pack_partial[D](
                        ks_out, O_acc, m_run, l_run, n_rows, thread_id
                    )
                pf.lap[MSA_PROF_EPILOGUE]()
                pf.bar(thread_id)
                if is_dma:
                    if is_send:
                        var dest = core_id | bit
                        mc_offsets.unsafe_offset(dest)[] = ks_dstoff
                        _ = qshim_multicast_xfer(
                            thread_id,
                            ks_out,
                            mc_offsets,
                            UInt32(1) << UInt32(dest),
                            sp_edge,
                            UInt32(msa_key_split_partial_bytes[GP, D](n_tok)),
                        )
                    elif is_recv:
                        _ = qshim_wait_on_multicast(sp_edge)
                pf.lap[MSA_PROF_EPILOGUE]()
                pf.bar(thread_id)
                if is_recv and is_hvx:
                    _msa_merge_partial[D](
                        O_acc, m_run, l_run, ks_peer, n_rows, thread_id
                    )
                pf.lap[MSA_PROF_EPILOGUE]()
                pf.bar(thread_id)
                if is_dma:
                    _ = qshim_sync_nsps(ks_full_mask)
                pf.lap[MSA_PROF_EPILOGUE]()
                pf.bar(thread_id)

        comptime if stamp_merge >= 0:
            if item_idx == 1:
                glm53_stamp(stamp_merge)
        # Epilogue: HVX stores the rows straight to DDR, as the decode
        # kernels do, rather than staging them for a DMA.
        comptime if gate_epilogue:
            # Gate groups alternate between two stage halves: the next group's rows
            # are requested before this group's are waited.
            var n_groups = ceildiv(n_tok, MSA_GATE_TOKENS)
            for g in range(n_groups):
                var g_tok = g * MSA_GATE_TOKENS
                var g_n = min(MSA_GATE_TOKENS, n_tok - g_tok)
                if is_dma:
                    var next_h = UInt32(0)
                    if g + 1 < n_groups:
                        next_h = _msa_submit_gate_group[
                            G, H, D, MSA_GATE_TOKENS
                        ](
                            thread_id,
                            gate_proj,
                            q0 + tok0 + g_tok + MSA_GATE_TOKENS,
                            min(
                                MSA_GATE_TOKENS, n_tok - g_tok - MSA_GATE_TOKENS
                            ),
                            stage.unsafe_offset(
                                ((g + 1) & 1) * MSA_GATE_HALF_BYTES
                            ),
                        )
                    _ = qshim_udma_wait(gate_h)
                    gate_h = next_h
                pf.bar(thread_id)
                if is_hvx:
                    _msa_store_rows_gated[G, GP, H, D](
                        output.unsafe_offset(
                            ((q0 + tok0 + g_tok) * H + h * G) * D
                        ),
                        O_acc,
                        stage.unsafe_offset((g & 1) * MSA_GATE_HALF_BYTES),
                        g_tok * GP,
                        g_n * GP,
                        thread_id,
                    )
                pf.bar(thread_id)
            # The gate rows overwrote the stage's zeroed dead Q rows; the
            # next item's Q DMA writes only the live ones.
            comptime if GP != G:
                if is_hvx:
                    _msa_zero_stage[D](stage, thread_id)
                pf.bar(thread_id)
        else:
            if is_hvx and (ks_root or not key_split):
                _msa_store_rows[G, GP, H, D](
                    output.unsafe_offset(((q0 + tok0) * H + h * G) * D),
                    O_acc,
                    n_rows,
                    thread_id,
                )
        pf.lap[MSA_PROF_EPILOGUE]()
        pf.bar(thread_id)
    if is_dma and lut_pf_b >= 0:
        _ = qshim_udma_wait(lut_pf_h)
    # Deferred-KV mode: the DMA thread has waited every tile's handles inside
    # the loop above, so every K/V DMA reading the pool has completed and the
    # mapped pages can go.
    comptime if deferred_kv:
        if is_dma:
            kv_page_map.release()
    pf.store(prof, core_id, thread_id)


@inline(.always)
def _msa_bar(thread_id: UInt32):
    """Stage barrier over the launch set.

    Each thread drains its own stores before arriving: the counting barrier
    fences only its last arriver, as the pipes' `done()` fences each producer.
    Waits are a stage long, so the spin uses the short pause.
    """
    _syncht()
    sync_threads[Int(FA_THREAD_MASK_SB), long_pause=False](thread_id)


@inline(.always)
def _msa_submit_rows[
    dtype: DType, //, W: Int, HKV: Int, one_row: Bool = False
](
    thread_id: UInt32,
    src: ImmPointer[Scalar[dtype], _],
    rows: Int,
    dst: MutPointer[UInt8, _],
) -> UInt32:
    """Submits `rows` cache rows of one kv head, `W` elements each, packed
    into `dst`; returns the handle. DMA thread.

    `one_row` moves them as one descriptor row, which needs `HKV == 1`; it
    is for rows too narrow to be worth a descriptor row each.
    """
    comptime ROW = W * size_of[Scalar[dtype]]()
    comptime if one_row:
        comptime assert HKV == 1, "only one kv head's rows are contiguous"
        return DMAOps.submit_2d_unsafe(
            thread_id,
            src.unsafe_bitcast[UInt8](),
            dst,
            1,
            UInt32(rows * ROW),
            UInt32(rows * ROW),
            UInt32(rows * ROW),
            True,
            0,
        )
    else:
        return DMAOps.submit_2d_unsafe(
            thread_id,
            src.unsafe_bitcast[UInt8](),
            dst,
            UInt32(rows),
            UInt32(ROW),
            UInt32(ROW),
            UInt32(HKV * ROW),
            True,
            0,
        )


@inline(.never)
def _msa_sort_selection(
    sel: MutPointer[Int32, _], n: Int, bits: MutPointer[UInt32, _]
) -> Bool:
    """Rewrites `sel[0:n]` in ascending position order (so a page's runs coalesce into fewer DMAs) and
    returns True, or False with `sel` untouched if an entry is negative, too large or repeated. Scalar.
    """
    if n <= 0:
        return False
    var hi = 0
    for i in range(n):
        var p = Int(sel.unsafe_offset(i)[])
        if p < 0 or p >= _MSA_SORT_MAX_POS:
            return False
        hi = max(hi, p)
    var words = (hi >> 5) + 1
    for w in range(words):
        bits.unsafe_offset(w)[] = 0
    for i in range(n):
        var p = Int(sel.unsafe_offset(i)[])
        var m = UInt32(1) << UInt32(p & 31)
        var cur = bits.unsafe_offset(p >> 5)[]
        if (cur & m) != 0:
            return False
        bits.unsafe_offset(p >> 5)[] = cur | m
    var out = 0
    for w in range(words):
        var word = bits.unsafe_offset(w)[]
        while word != 0:
            sel.unsafe_offset(out)[] = Int32(
                (w << 5) + Int(count_trailing_zeros(word))
            )
            out += 1
            word &= word - 1
    return True


@inline(.always)
def _msa_token_run(
    tokens: ImmPointer[Int32, _], row: Int, rows: Int, page_size: Int
) -> Int:
    """Returns how many tokens from `row` are consecutive within one page."""
    var token = Int(tokens.unsafe_offset(row)[])
    var limit = min(rows - row, page_size - token % page_size)
    var run = 1
    while run < limit and Int(tokens.unsafe_offset(row + run)[]) == token + run:
        run += 1
    return run


@inline(.always)
def _msa_submit_selected_tile[
    kv_dtype: DType,
    //,
    D: Int,
    HKV: Int,
    FUSED: Bool = False,
    deferred_kv: Bool = False,
    MapT: PageMap = NoPageMap,
](
    thread_id: UInt32,
    kv_blocks: ImmPointer[Scalar[kv_dtype], _],
    page_table: ImmPointer[UInt32, _],
    tokens: ImmPointer[Int32, _],
    page_size: Int,
    h: Int,
    layer_idx: Int,
    num_layers: Int,
    rows: Int,
    k_dst: MutPointer[UInt8, _],
    v_dst: MutPointer[UInt8, _],
    kv_scales: ImmPointer[Float16, _],
    scales_page_table: ImmPointer[UInt32, _],
    k_sc: MutPointer[Float16, _],
    v_sc: MutPointer[Float16, _],
    # The DMA thread's deferred-mapping state and the sequence's live page
    # count; a dangling pointer and 0 in pointer mode, whose launch maps the
    # whole pool.
    kv_map: Pointer[MapT, MutUnsafeAnyOrigin] = Pointer[
        MapT, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    live_pages: Int = 0,
) -> UInt32:
    """Packs selected tokens into one tile, coalescing runs within a page.

    The final V descriptor orders all K/V regions in the tile. Only live
    selection entries are read, so padding never reaches the page table.
    With `FUSED` a cache row is `mxint8_row_bytes` (codes, then scales) and
    lands at the aligned pitch `mxint8_row_pitch` in the tile: a run is one
    K and one V descriptor, and the scale arguments are not read.

    In deferred-KV mode the pool arrives as a `DeferredBuffer` and each
    run's page is mapped through `kv_map` on demand; the in-page offset
    carries the layer and kv-head rows the pointer mode bakes into `k_src`.
    """
    # The cache's row (`SRC`), the tile's (`ROW`), in bytes.
    comptime SRC = mxint8_row_bytes[D]() if FUSED else D * size_of[
        Scalar[kv_dtype]
    ]()
    comptime ROW = mxint8_row_pitch[D]() if FUSED else SRC
    # The cache's row-to-row stride: `SRC` bytes are read, a fused pad is not.
    comptime STRIDE = mxint8_row_stride[D]() if FUSED else SRC
    comptime MX = kv_dtype == .int8 and not FUSED
    comptime SB = D // mxint8_block[D]() if MX else 1
    comptime SCALE_ROW = SB * size_of[Float16]()
    var layer_stride = page_size * HKV * (STRIDE // size_of[Scalar[kv_dtype]]())
    var plane_stride = num_layers * layer_stride
    var row = 0
    var handle = UInt32(0)
    # Deferred, the tile is submitted in pieces whose pages fit the map's
    # granule cap together; each piece but the last is waited here.
    var piece_end = 0 if deferred_kv else rows
    while row < rows:
        comptime if deferred_kv:
            if row == piece_end:
                if row > 0:
                    _ = DMAOps.wait(handle)
                # The caller waited the previous tile before this one.
                kv_map[].fence()
                while piece_end < rows:
                    var next_page = (
                        Int(tokens.unsafe_offset(piece_end)[]) // page_size
                    )
                    if not kv_map[].reserve(
                        Int(page_table.unsafe_offset(next_page)[]),
                        page_table,
                        next_page,
                        live_pages,
                    ):
                        break
                    piece_end += _msa_token_run(
                        tokens, piece_end, rows, page_size
                    )
                if piece_end == row:
                    abort("msa selected attention: a page does not fit the map")
        var token = Int(tokens.unsafe_offset(row)[])
        var page, offset = divmod(token, page_size)
        var run = _msa_token_run(tokens, row, rows, page_size)
        # The run's K rows as bytes: the mapped page's VA plus the in-page
        # offset (layer, kv head, token row) in deferred mode, the pool
        # pointer in pointer mode. The DMA only reads through it.
        var k_src: Pointer[UInt8, MutUnsafeAnyOrigin]
        comptime if deferred_kv:
            var page_va = kv_map[].address(
                Int(page_table.unsafe_offset(page)[]),
                page_table,
                page,
                live_pages,
            )
            k_src = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=page_va
                + (
                    layer_idx * layer_stride
                    + (offset * HKV + h)
                    * (STRIDE // size_of[Scalar[kv_dtype]]())
                )
                * size_of[Scalar[kv_dtype]]()
            )
        else:
            k_src = (
                kv_blocks.unsafe_offset(
                    Int(page_table.unsafe_offset(page)[]) * 2 * plane_stride
                    + layer_idx * layer_stride
                    + (offset * HKV + h)
                    * (STRIDE // size_of[Scalar[kv_dtype]]())
                )
                .unsafe_bitcast[UInt8]()
                .unsafe_mut_cast[True]()
            )
        _ = DMAOps.submit_2d_region(
            thread_id,
            k_src,
            k_dst.unsafe_offset(row * ROW),
            UInt32(run),
            UInt32(SRC),
            UInt32(ROW),
            UInt32(HKV * STRIDE),
            False,
            True,
            0,
        )
        handle = DMAOps.submit_2d_region(
            thread_id,
            k_src.unsafe_offset(plane_stride * size_of[Scalar[kv_dtype]]()),
            v_dst.unsafe_offset(row * ROW),
            UInt32(run),
            UInt32(SRC),
            UInt32(ROW),
            UInt32(HKV * STRIDE),
            not MX and row + run == piece_end,
            True,
            0,
        )
        comptime if MX:
            var scale_layer_stride = page_size * HKV * SB
            var scale_plane_stride = num_layers * scale_layer_stride
            var sk_src = kv_scales.unsafe_offset(
                Int(scales_page_table.unsafe_offset(page)[])
                * 2
                * scale_plane_stride
                + layer_idx * scale_layer_stride
                + (offset * HKV + h) * SB
            )
            _ = DMAOps.submit_2d_region(
                thread_id,
                sk_src.unsafe_bitcast[UInt8](),
                k_sc.unsafe_offset(row * SB).unsafe_bitcast[UInt8](),
                UInt32(run),
                UInt32(SCALE_ROW),
                UInt32(SCALE_ROW),
                UInt32(HKV * SCALE_ROW),
                False,
                True,
                0,
            )
            handle = DMAOps.submit_2d_region(
                thread_id,
                sk_src.unsafe_offset(scale_plane_stride).unsafe_bitcast[
                    UInt8
                ](),
                v_sc.unsafe_offset(row * SB).unsafe_bitcast[UInt8](),
                UInt32(run),
                UInt32(SCALE_ROW),
                UInt32(SCALE_ROW),
                UInt32(HKV * SCALE_ROW),
                row + run == piece_end,
                True,
                0,
            )
        row += run
    return handle


@inline(.always)
def _msa_block_src[
    kv_dtype: DType, MapT: PageMap, //, deferred_kv: Bool
](
    mut page_map: MapT,
    kv_blocks: ImmPointer[Scalar[kv_dtype], _],
    lut: Int,
    idx: Int,
    live_pages: Int,
) -> Tuple[ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin], Int]:
    """Returns the pool pointer and page to read logical page `idx` from.

    In deferred mode the pointer is the mapped block's start and the page is 0.
    """
    var table = Pointer[UInt32, MutUnsafeAnyOrigin](unsafe_from_address=lut)
    comptime if deferred_kv:
        var va = page_map.address(
            Int(table.unsafe_offset(idx)[]), table, idx, live_pages
        )
        return (
            ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin](
                unsafe_from_address=va
            ),
            0,
        )
    return (
        ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(kv_blocks)
        ),
        Int(table.unsafe_offset(idx)[]),
    )


@inline(.always)
def _msa_scale_page[
    enabled: Bool
](scales_lookup_table: ImmPointer[UInt32, _], idx: Int) -> Int:
    """Returns a K/V block's page in the scale ring, read from DDR on the DMA
    thread; 0 when the cache carries no ring."""
    comptime if enabled:
        return Int(scales_lookup_table.unsafe_offset(idx)[])
    return 0


@inline(.always)
def _msa_submit_block[
    dtype: DType, //, D: Int, BLK: Int, HKV: Int
](
    thread_id: UInt32,
    kv_blocks: ImmPointer[Scalar[dtype], _],
    page: Int,
    h: Int,
    layer_idx: Int,
    num_layers: Int,
    rows: Int,
    k_dst: MutPointer[UInt8, _],
    v_dst: MutPointer[UInt8, _],
) -> UInt32:
    """Submits one cache page's K and V rows of kv head `h` as one copy;
    returns its handle. DMA thread."""
    comptime layer_stride = BLK * HKV * D
    var dim1 = num_layers * layer_stride
    var k_src = (
        kv_blocks.unsafe_offset(page * 2 * dim1)
        .unsafe_offset(layer_idx * layer_stride)
        .unsafe_offset(h * D)
    )
    comptime ROW = D * size_of[Scalar[dtype]]()
    return _submit_kv_tile_sparse[
        ROW, ROW, HKV * ROW, ROW, ROW, HKV * ROW, False
    ](
        thread_id,
        k_src.unsafe_bitcast[UInt8](),
        k_dst,
        (k_src.unsafe_offset(dim1)).unsafe_bitcast[UInt8](),
        v_dst,
        rows,
    )


@inline(.always)
def _msa_submit_block[
    dtype: DType,
    //,
    D: Int,
    BLK: Int,
    HKV: Int,
    SBK: Int,
    N: Int,
    FUSED: Bool = False,
](
    thread_id: UInt32,
    kv_blocks: ImmPointer[Scalar[dtype], _],
    kv_scales: ImmPointer[Float16, _],
    page: Int,
    scale_page: Int,
    h: Int,
    layer_idx: Int,
    num_layers: Int,
    rows: Int,
    k_dst: MutPointer[UInt8, _],
    v_dst: MutPointer[UInt8, _],
    ksc_dst: MutPointer[UInt8, _],
    vsc_dst: MutPointer[UInt8, _],
) -> SIMD[DType.uint32, N]:
    """Submits one cache page's K and V rows of kv head `h`, and with `N == 4`
    their scale rows from `scale_page` of the scale ring; returns the
    handles. With `FUSED` the rows carry their scales (`N == 1`, one handle for
    K and V) and land at the aligned pitch `mxint8_row_pitch`. DMA thread."""
    comptime if FUSED:
        comptime SRC = mxint8_row_bytes[D]()
        comptime STRIDE = mxint8_row_stride[D]()
        comptime PITCH = mxint8_row_pitch[D]()
        comptime fused_layer_stride = BLK * HKV * STRIDE
        var fused_dim1 = num_layers * fused_layer_stride
        var fused_k = (
            kv_blocks.unsafe_offset(page * 2 * fused_dim1)
            .unsafe_offset(layer_idx * fused_layer_stride)
            .unsafe_offset(h * STRIDE)
        )
        var fused = SIMD[DType.uint32, N](0)
        fused[0] = _submit_kv_tile_sparse[
            SRC, PITCH, HKV * STRIDE, SRC, PITCH, HKV * STRIDE, False
        ](
            thread_id,
            fused_k.unsafe_bitcast[UInt8](),
            k_dst,
            fused_k.unsafe_offset(fused_dim1).unsafe_bitcast[UInt8](),
            v_dst,
            rows,
        )
        return fused
    comptime layer_stride = BLK * HKV * D
    var dim1 = num_layers * layer_stride
    var k_src = (
        kv_blocks.unsafe_offset(page * 2 * dim1)
        .unsafe_offset(layer_idx * layer_stride)
        .unsafe_offset(h * D)
    )
    var handles = SIMD[DType.uint32, N](0)
    handles[0] = _msa_submit_rows[D, HKV](thread_id, k_src, rows, k_dst)
    handles[1] = _msa_submit_rows[D, HKV](
        thread_id, k_src.unsafe_offset(dim1), rows, v_dst
    )
    comptime if N == 4:
        comptime sc_layer_stride = BLK * HKV * SBK
        var sc_dim1 = num_layers * sc_layer_stride
        var ksc_src = (
            kv_scales.unsafe_offset(scale_page * 2 * sc_dim1)
            .unsafe_offset(layer_idx * sc_layer_stride)
            .unsafe_offset(h * SBK)
        )
        handles[2] = _msa_submit_rows[SBK, HKV, one_row=HKV == 1](
            thread_id, ksc_src, rows, ksc_dst
        )
        handles[3] = _msa_submit_rows[SBK, HKV, one_row=HKV == 1](
            thread_id, ksc_src.unsafe_offset(sc_dim1), rows, vsc_dst
        )
    return handles


@inline(.always)
def _msa_submit_q_slice[
    G: Int, GP: Int, H: Int, D: Int
](
    thread_id: UInt32,
    q_src: ImmPointer[Float16, _],
    row0: Int,
    rows: Int,
    dst: MutPointer[UInt8, _],
) -> UInt32:
    """Submits chunk rows `row0 ..` (whole tokens, `GP` rows each) of Q into
    the stage, writing each token's `G` live rows; returns the handle. DMA
    thread."""
    return DMAOps.submit_2d_unsafe(
        thread_id,
        (q_src.unsafe_offset((row0 // GP) * H * D)).unsafe_bitcast[UInt8](),
        dst,
        UInt32(rows // GP),
        UInt32(G * D * 2),
        UInt32(GP * D * 2),
        UInt32(H * D * 2),
        True,
        0,
    )


@inline(.always)
def _msa_hmx_matmul(
    dst: MutPointer[UInt8, _],
    lhs: ImmPointer[UInt8, _],
    rhs: ImmPointer[UInt8, _],
    dims: HMXMatmulDims,
):
    """One `BM`-row crouton matmul on HMX. HMX thread only."""
    _ = hmx_crouton_matmul_16b(
        dst, lhs, rhs, Pointer(to=dims), clear_acc=True, write_dst=True
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_fill_identity(toks: MutPointer[Int32, _], n: Int, thread_id: UInt32):
    """Writes `toks[t] = t` for `t` in `[0, n)`, strided over the HVX threads:
    the dense page walk's token list, of which every page's list is a
    contiguous range."""
    for t in range(Int(thread_id), n, FA_NUM_HVX):
        toks.unsafe_offset(t)[] = Int32(t)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_reset_acc[
    D: Int
](
    o_acc_h: MutPointer[Float16, _],
    m_run: MutPointer[Float32, _],
    l_run: MutPointer[Float32, _],
    n_rows: Int,
    thread_id: UInt32,
):
    """Zeroes the accumulator's 32-row blocks and resets the running state."""
    _msa_zero_vectors(o_acc_h, ceildiv(n_rows, BM) * BM * D // 64, thread_id)
    for r in range(Int(thread_id), n_rows, FA_NUM_HVX):
        m_run.unsafe_offset(r)[] = _MSA_NEG_BIG
        l_run.unsafe_offset(r)[] = 0


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_croutonize_stage[
    D: Int
](
    Q_cr: MutPointer[UInt8, _],
    stage: ImmPointer[UInt8, _],
    row0: Int,
    rows: Int,
    thread_id: UInt32,
):
    """Croutonizes `rows` staged Q rows into resident rows `row0 ..`."""
    for r32 in range(0, rows, BM):
        _m32_croutonize_q[DType.float16, D](
            Q_cr.unsafe_offset(((row0 + r32) // BM) * BM * D * 2),
            stage.unsafe_offset(r32 * D * 2),
            min(BM, rows - r32),
            thread_id,
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_store_rows[
    G: Int, GP: Int, H: Int, D: Int
](
    o_dst: MutPointer[Float16, _],
    O_acc: ImmPointer[UInt8, _],
    n_rows: Int,
    thread_id: UInt32,
):
    """Stores the chunk's accumulator rows to the `[token, H, D]` output.

    Row `r` is head `r % GP` of chunk token `r / GP`; `o_dst` is the chunk's
    first token at this kv head's first head. Dead rows (head `>= G`) are
    skipped: past the last live head lies the next kv head's output.
    """
    comptime GP_SH = _msa_log2_pow2[GP]()
    var o_acc_h = O_acc.unsafe_bitcast[Float16]()
    for p in range(Int(thread_id), n_rows // 2, FA_NUM_HVX):
        var r = 2 * p
        var hd = r & (GP - 1)
        comptime if GP != G:
            if hd >= G:
                continue
        var dst = o_dst.unsafe_offset(((r >> GP_SH) * H + hd) * D)
        # Whole aligned vectors: two channel croutons make one 64-lane row
        # segment, as the decode kernels store to DDR.
        comptime for cr in range(0, D // 32, 2):
            var lo = o_acc_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[D](r, cr)
            )
            var hi = o_acc_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[D](r, cr + 1)
            )
            var ev_lo, od_lo = lo.deinterleave()
            var ev_hi, od_hi = hi.deinterleave()
            dst.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                cr * 32, ev_lo.join(ev_hi)
            )
            comptime if GP == G:
                dst.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    D + cr * 32, od_lo.join(od_hi)
                )
            else:
                if hd + 1 < G:
                    dst.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                        D + cr * 32, od_lo.join(od_hi)
                    )


comptime MSA_GATE_TOKENS: Int = 32
"""Tokens per gate group of the `gate_epilogue`: 32 tokens x 3 heads x 256
channels of fp16 is 48 KB, one half of the dead Q stage's two."""
comptime MSA_GATE_HALF_BYTES: Int = _MSA_STAGE_ROWS * 256 * 2 // 2
"""Bytes of one half of the Q stage (head_dim 256), a gate group's buffer."""


@inline(.always)
def _msa_submit_gate_group[
    G: Int, H: Int, D: Int, GT: Int
](
    thread_id: UInt32,
    proj: ImmPointer[Float16, _],
    tok_abs: Int,
    n: Int,
    dst: MutPointer[UInt8, _],
) -> UInt32:
    """Requests the gate rows of tokens `tok_abs ..` from the q|gate projection,
    landing packed `[token, head, D]`. Returns the handle. DMA thread."""
    comptime assert G == H and GT * G * D * 2 <= MSA_GATE_HALF_BYTES
    return DMAOps.submit_2d_unsafe(
        thread_id,
        (proj.unsafe_offset(tok_abs * H * 2 * D + D)).unsafe_bitcast[UInt8](),
        dst,
        UInt32(n * H),
        UInt32(D * 2),
        UInt32(D * 2),
        UInt32(2 * D * 2),
        True,
        0,
    )


@inline(.always)
def _msa_gate_mul(
    o: SIMD[DType.float16, 64], g: SIMD[DType.float16, 64]
) -> SIMD[DType.float16, 64]:
    """`o * fp16(sigmoid(g))` in fp32, rounded to fp16 once: `qsa_gate_stage`'s
    arithmetic, on two 32-lane halves."""
    var halves = Array[SIMD[DType.float16, 32], 2](
        fill=SIMD[DType.float16, 32](0)
    )
    comptime for i in range(2):
        var gv = (
            g.slice[32, offset=i * 32]()
            .cast[DType.float32]()
            .clamp(-30.0, 30.0)
        )
        var sg = rcp_approx_fp32(exp_approx_fp32(-gv) + 1.0)
        var sr = sg.cast[DType.float16]().cast[DType.float32]()
        halves[i] = (
            o.slice[32, offset=i * 32]().cast[DType.float32]() * sr
        ).cast[DType.float16]()
    return halves[0].join(halves[1])


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_store_rows_gated[
    G: Int, GP: Int, H: Int, D: Int
](
    o_dst: MutPointer[Float16, _],
    O_acc: ImmPointer[UInt8, _],
    gate: ImmPointer[UInt8, _],
    row0: Int,
    n_rows: Int,
    thread_id: UInt32,
):
    """`_msa_store_rows` for one gate group with the gate applied; `gate` holds
    the group's gate rows packed `[token, head, D]`."""
    comptime GP_SH = _msa_log2_pow2[GP]()
    var o_acc_h = O_acc.unsafe_bitcast[Float16]()
    var gate_h = gate.unsafe_bitcast[Float16]()
    for p in range(Int(thread_id), n_rows // 2, FA_NUM_HVX):
        var r = 2 * p
        var hd = r & (GP - 1)
        comptime if GP != G:
            if hd >= G:
                continue
        var tok = r >> GP_SH
        var dst = o_dst.unsafe_offset((tok * H + hd) * D)
        var g_row = gate_h.unsafe_offset((tok * G + hd) * D)
        comptime for cr in range(0, D // 32, 2):
            var lo = o_acc_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[D](row0 + r, cr)
            )
            var hi = o_acc_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[D](row0 + r, cr + 1)
            )
            var ev_lo, od_lo = lo.deinterleave()
            var ev_hi, od_hi = hi.deinterleave()
            dst.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                cr * 32,
                _msa_gate_mul(
                    ev_lo.join(ev_hi),
                    g_row.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                        cr * 32
                    ),
                ),
            )
            comptime if GP == G:
                dst.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    D + cr * 32,
                    _msa_gate_mul(
                        od_lo.join(od_hi),
                        g_row.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                            D + cr * 32
                        ),
                    ),
                )
            else:
                if hd + 1 < G:
                    dst.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                        D + cr * 32,
                        _msa_gate_mul(
                            od_lo.join(od_hi),
                            g_row.unsafe_load[
                                width=64, alignment=HVX_VECTOR_SIZE
                            ](D + cr * 32),
                        ),
                    )


@inline(.always)
def _msa_zero_vectors(
    dst: MutPointer[Float16, _], n_vec: Int, thread_id: UInt32
):
    """Zeroes `n_vec` whole vectors, strided over the HVX threads.

    HVX stores only: call from `hexagon_hvx` helpers.
    """
    for v in range(Int(thread_id), n_vec, FA_NUM_HVX):
        dst.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            v * 64, SIMD[DType.float16, 64](0)
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_zero_stage[D: Int](stage: MutPointer[UInt8, _], thread_id: UInt32):
    """Zeroes the whole Q stage."""
    _msa_zero_vectors(
        stage.unsafe_bitcast[Float16](), _MSA_STAGE_ROWS * D // 64, thread_id
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_fill_v_tail[
    D: Int, BLK: Int
](V_cr: MutPointer[UInt8, _], kv_rows: Int, thread_id: UInt32):
    """Overwrites the V_cr lanes of keys at or past `kv_rows` with fixed
    finite values, |x| in [0.125, 2), that differ across lanes and vectors.

    An AI200 workaround: with several NSPs running HMX, a PV matmul whose V
    tile has zero-padded key rows makes the NSP fault, and a uniform nonzero
    fill does too. P is exactly 0 in those columns, so any finite values
    leave the output as it was, and finite ones keep it free of NaN.

    Parameters:
        D: The head dimension, a multiple of 32.
        BLK: The keys per block.

    Args:
        V_cr: The converted V tile, in the PV weight layout.
        kv_rows: The valid keys of the block, below `BLK`.
        thread_id: The HVX thread index, below `FA_NUM_HVX`.
    """
    # A 32-output-channel group holds BLK keys, two per vector: key `2 * kv`
    # in the even lanes and `2 * kv + 1` in the odd ones.
    comptime VPG = BLK // 2
    var v_cr = V_cr.unsafe_bitcast[UInt16]()
    var lane = std_iota[DType.uint16, 64]()
    var rows_v = SIMD[DType.uint16, 64](kv_rows)
    var first = kv_rows // 2
    var n_tail = VPG - first
    for i in range(Int(thread_id), (D // 32) * n_tail, FA_NUM_HVX):
        var kv = first + i % n_tail
        var v = (i // n_tail) * VPG + kv
        var h = lane * 40503 + UInt16((v * 2654 + 7919) & 0xFFFF)
        h = h ^ (h >> 7)
        h = h * 0x2C1B
        h = h ^ (h >> 9)
        h = h * 0x9E37
        h = h ^ (h >> 8)
        # Sign, then exponent 12..15 and any mantissa: finite, never zero.
        h = (h & 0x8FFF) | 0x3000
        var key = UInt16(2 * kv) + (lane & 1)
        var old = v_cr.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](v * 64)
        v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            v * 64, key.ge(rows_v).select(h, old)
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_zero_tail_rows[
    D: Int, BLK: Int
](
    K_rm: MutPointer[UInt8, _],
    V_rm: MutPointer[UInt8, _],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Zeroes the K and V rows past the cache end in a partial block."""
    var k_h = K_rm.unsafe_bitcast[Float16]()
    var v_h = V_rm.unsafe_bitcast[Float16]()
    for r in range(kv_rows + Int(thread_id), BLK, FA_NUM_HVX):
        comptime for cv in range(D // 64):
            k_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                r * D + cv * 64, SIMD[DType.float16, 64](0)
            )
            v_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                r * D + cv * 64, SIMD[DType.float16, 64](0)
            )


@inline(.always)
def _msa_pair_offset[BN: Int](row: Int, col_vec: Int) -> Int:
    """`_crouton_pair_offset` for the MSA hot helpers, with the block and
    spatial-pair terms decomposed into shifts and masks on the validated
    nonnegative row. `//` and `%` on Int lower to signed quotient and
    remainder corrections that then survive inlining into the softmax, tile
    merge and row store loops. The FA kernels keep the shared `divmod`
    form: its shift-form block term trips a Hexagon SelectionDAG
    legalization assert at `test_fa_mc_prefill_bitident`'s head_dim=512
    instantiation.
    """
    var cr_index = (row >> 5) * (BN // 32) + col_vec
    var spatial_pair = (row >> 1) & 15
    return cr_index * 1024 + spatial_pair * 64


@inline(.always)
def _msa_copy_q_rows[
    GP: Int
](
    q_tile_h: MutPointer[Float16, _],
    q_cr_h: ImmPointer[Float16, _],
    dst: Int,
    src: Int,
):
    """Copies one token's `GP` rows — `GP/2` whole 64-element crouton
    pairs — from resident-Q element offset `src` to tile offset `dst`.

    HVX vector loads and stores only: call from
    `@__llvm_metadata(`llvm.hexagon_hvx`)` helpers, as the gather does, or
    the compiler is free to schedule this onto the DMA/HMX thread, which
    cannot hold an HVX context.
    """
    comptime for v in range(GP // 2):
        q_tile_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            dst + v * 64,
            q_cr_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                src + v * 64
            ),
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_gather_q_tile[
    GP: Int, D: Int
](
    Q_tile: MutPointer[UInt8, _],
    Q_cr: ImmPointer[UInt8, _],
    toks: ImmPointer[Int32, _],
    n_tt: Int,
    thread_id: UInt32,
):
    """Gathers the tile's tokens from the resident Q into a `BM`-row M tile.

    Token slot `j` takes tile rows `j*GP ..`, `GP` being the padded group.
    In crouton layout a token's rows are `GP/2` whole vectors per channel
    crouton, so the gather is plain vector copies. Pad slots repeat the last
    real token, so every row the HMX reads is finite.

    Rows and croutons are nonnegative, so the source address decomposes
    into shifts and masks (`src_row // BM` blocks, then the row's spatial
    pair) rather than the `//` and `%` whose signed quotient and remainder
    corrections show up in the hot loop.
    """
    comptime TPT = BM // GP
    comptime CR_ELEMS = 1024
    comptime BLOCK_CR_ELEMS = (D // 32) * CR_ELEMS
    comptime BM_SH = _msa_log2_pow2[BM]()
    var q_tile_h = Q_tile.unsafe_bitcast[Float16]()
    var q_cr_h = Q_cr.unsafe_bitcast[Float16]()
    for cr in range(Int(thread_id), D // 32, FA_NUM_HVX):
        comptime for j in range(TPT):
            var src_row = Int(toks.unsafe_offset(min(j, n_tt - 1))[]) * GP
            var src = (
                (src_row >> BM_SH) * BLOCK_CR_ELEMS
                + cr * CR_ELEMS
                + ((src_row & (BM - 1)) >> 1) * 64
            )
            _msa_copy_q_rows[GP](
                q_tile_h,
                q_cr_h,
                cr * CR_ELEMS + (j * GP // 2) * 64,
                src,
            )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_gather_q_fixed[
    GP: Int, D: Int
](Q_tile: MutPointer[UInt8, _], Q_cr: ImmPointer[UInt8, _], thread_id: UInt32,):
    """Fills the M tile with the item's only token, every slot repeating it.

    A one-token item's every listed block gathers the same tile: the token
    selects each block at most once, so each block runs one M tile (`n_tiles
    == 1`) and the pipelined schedule reads `Q_tile`'s slot 0 alone. Its
    rows sit at resident rows `0 ..< GP`.
    """
    comptime TPT = BM // GP
    comptime CR_ELEMS = 1024
    var q_tile_h = Q_tile.unsafe_bitcast[Float16]()
    var q_cr_h = Q_cr.unsafe_bitcast[Float16]()
    for cr in range(Int(thread_id), D // 32, FA_NUM_HVX):
        comptime for j in range(TPT):
            _msa_copy_q_rows[GP](
                q_tile_h,
                q_cr_h,
                cr * CR_ELEMS + (j * GP // 2) * 64,
                cr * CR_ELEMS,
            )


@inline(.always)
def _msa_pair_rot[
    dtype: DType, W: SIMDLength, //, bytes: Int
](v: SIMD[dtype, W]) -> SIMD[dtype, W]:
    """Rotates a one-vector value by `bytes`; an even lane count keeps each
    lane's row parity."""
    comptime assert Int(W) * size_of[Scalar[dtype]]() == HVX_VECTOR_SIZE
    return bitcast[dtype, W](_vror(bitcast[DType.int32, 32](v), Int32(bytes)))


@inline(.always)
def _msa_max_hf(
    x: SIMD[DType.float16, 64], y: SIMD[DType.float16, 64]
) -> SIMD[DType.float16, 64]:
    """`Vd.hf = vmax(Vu.hf, Vv.hf)`: the native FP16 vector maximum.

    `max` on floats is `maxnum`, and Hexagon selection cannot trust the
    hardware maximum with a NaN, so it surrounds this instruction with NaN
    classification, scrubbing and result patches — about nine extra vector
    ops on every maximum. This is the bare instruction, for operands the
    softmax holds NaN-free (see `_msa_block_softmax`), where it equals
    `maxnum` exactly, infinities and signed zero included. A NaN operand is
    not dropped: the backend's own lowering scrubs because the hardware
    "may propagate NaN", so take that reading.
    """
    return bitcast[DType.float16, 64](
        llvm_intrinsic[
            "llvm.hexagon.V6.vfmax.hf.128B",
            SIMD[DType.int32, 32],
            has_side_effect=False,
        ](bitcast[DType.int32, 32](x), bitcast[DType.int32, 32](y))
    )


@inline(.always)
def _msa_max_floor_hf(
    x: SIMD[DType.float16, 64], floor: SIMD[DType.float16, 64]
) -> SIMD[DType.float16, 64]:
    """`max(x, floor)` for the softmax exponent floor, on the one spelling of
    operand that can be NaN.

    The exponent argument `x` is NaN exactly on a +inf score's lane, where
    the row max is +inf and the subtract overflows to `inf - inf`; `maxnum`
    folds it to the floor so the fp16 exp's range reduction sees a defined
    value. Preserve that, without the full fixup: a NaN fp16 has absolute
    bits above +inf's, and the backend selects an integer-halfword compare
    for every fp16 predicate in this kernel, so the classification runs in
    the integer domain. `floor` is a constant, so one scrubbed side is the
    whole `maxnum` contract here.
    """
    var is_nan = (
        bitcast[DType.int16, 64](x) & SIMD[DType.int16, 64](0x7FFF)
    ).gt(SIMD[DType.int16, 64](0x7C00))
    return _msa_max_hf(is_nan.select(floor, x), floor)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_block_softmax[
    GP: Int, BLK: Int, normalized_pv: Bool = False
](
    S_tile: ImmPointer[UInt8, _],
    P_tile: MutPointer[UInt8, _],
    m_blk: MutPointer[Float32, _],
    l_blk: MutPointer[Float32, _],
    toks: ImmPointer[Int32, _],
    n_tt: Int,
    first_qpos_local: Int,
    last_key_local: Int,
    scale: Float32,
    thread_id: UInt32,
):
    """Computes masked, scaled block-local softmax of one `BM x BLK` S tile.

    Writes unnormalized `P = exp(scale * (S - max S))` and each row's
    `(m_b, l_b)`, with `m_b = scale * max S` and `l_b` the fp32 sum of the
    fp16 `P` the PV matmul reads. The selected-token specialization instead
    computes exp and the sum in FP32, and writes normalized FP16 P. Its
    merge restores the row-sum factor. Both use `scale` rounded to fp16 once
    per launch, so probabilities and block maxima share a logit scale.
    Pad rows get `P = 0`. Positions are
    relative to the block's first key. The inversion keeps only edges with a
    visible first key, so every real row has at least one unmasked column.

    The arithmetic stays in the crouton's interleaved row-pair vectors. The
    FP16 max reduction rotates by whole pairs so each lane keeps its row's
    parity. The default specialization widens only the row sums to FP32.

    The row maxima take the native fp16 vector maximum (`_msa_max_hf`):
    S values are finite or +-inf — the HMX output rounds a finite fp32 QK
    accumulation to fp16 — and masked lanes hold the lowest finite fp16, so
    no NaN reaches the reduction and the native instruction matches `maxnum`
    there. A NaN in S propagates to
    `m_b` and leaves the block's rows on their prior running state in the
    merge, where the `maxnum` reduction had ignored it. NaN in S means bad
    input, with one boundary this stack itself can write: an MXINT8 K row
    whose absmax is exactly the fp16 maximum dequantizes one element past
    fp16 range (`127 * 516.5` rounds to inf), and a zero Q channel turns
    that into NaN in the accumulation.
    """
    comptime N_COL = BLK // 32
    comptime GP_SH = _msa_log2_pow2[GP]()
    var s_h = S_tile.unsafe_bitcast[Float16]()
    var p_h = P_tile.unsafe_bitcast[Float16]()
    # `scale` arrives rounded to fp16, once per launch: the vector convert
    # back to fp16 is exact, so the probabilities and the block maxima share
    # the same rounded scale, and no scalar conversion runs per tile.
    var scale_h = SIMD[DType.float32, 64](scale).cast[DType.float16]()
    # A masked lane's exponent argument clamps here, where the fp16 exp
    # already flushes to zero, so an overflowed subtract never reaches it.
    var floor_h = SIMD[DType.float16, 64](-16)
    var lowest_h = SIMD[DType.float16, 64](-65504)
    # Lane `i` of a pair vector holds column `i / 2` of its crouton.
    var col_h = std_iota[DType.int16, 64]() >> 1
    for sp in range(Int(thread_id), BM // 2, FA_NUM_HVX):
        var r = 2 * sp
        var j = r >> GP_SH
        if j >= n_tt:
            comptime for cv in range(N_COL):
                p_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    _msa_pair_offset[BLK](r, cv),
                    SIMD[DType.float16, 64](0),
                )
            continue
        # Both rows of a pair belong to one token, since GP is even.
        var qpos = first_qpos_local + Int(toks.unsafe_offset(j)[])
        var keep = min(qpos, last_key_local) + 1
        var sv = Array[SIMD[DType.float16, 64], N_COL](
            fill=SIMD[DType.float16, 64](0)
        )
        comptime for cv in range(N_COL):
            sv[cv] = s_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[BLK](r, cv)
            )
        if keep < BLK:
            comptime for cv in range(N_COL):
                var vis = col_h.lt(SIMD[DType.int16, 64](keep - cv * 32))
                sv[cv] = vis.select(sv[cv], lowest_h)
        var mx = sv[0]
        comptime for cv in range(1, N_COL):
            mx = _msa_max_hf(mx, sv[cv])
        comptime for k in range(5):
            mx = _msa_max_hf(mx, _msa_pair_rot[4 << k](mx))
        var sum_v = SIMD[DType.float32, 32](0)
        comptime if normalized_pv:
            # Normalize before HMX PV to bound its FP16 output without
            # shrinking single-key outputs. FP32 exp retains small weights
            # that can still matter when multiplied by large values.
            var probs = Array[SIMD[DType.float32, 64], N_COL](
                fill=SIMD[DType.float32, 64](0)
            )
            # The max lane's argument is pinned to 0 rather than subtracted:
            # a +inf max makes it inf - inf, which exp flushes to 0, and the
            # pin keeps each row sum >= 1, the positive normal input
            # rcp_approx_fp32 requires.
            comptime for cv in range(N_COL):
                var x = (
                    sv[cv]
                    .eq(mx)
                    .select(
                        SIMD[DType.float32, 64](0),
                        (
                            sv[cv].cast[DType.float32]()
                            - mx.cast[DType.float32]()
                        )
                        * scale,
                    )
                )
                var p = exp_approx_fp32(x)
                var vis = col_h.lt(SIMD[DType.int16, 64](keep - cv * 32))
                p = vis.select(p, SIMD[DType.float32, 64](0))
                probs[cv] = p
                sum_v += p.slice[32, offset=0]() + p.slice[32, offset=32]()
            comptime for k in range(4):
                sum_v += _msa_pair_rot[8 << k](sum_v)
            var inv = rcp_approx_fp32(sum_v)
            comptime for cv in range(N_COL):
                var p = probs[cv]
                var normalized = (p.slice[32, offset=0]() * inv).join(
                    p.slice[32, offset=32]() * inv
                )
                p_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    _msa_pair_offset[BLK](r, cv),
                    normalized.cast[DType.float16](),
                )
        else:
            comptime for cv in range(N_COL):
                var x = _msa_max_floor_hf((sv[cv] - mx) * scale_h, floor_h)
                var p = exp_approx_fp16(x)
                p_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    _msa_pair_offset[BLK](r, cv), p
                )
                var pf = p.cast[DType.float32]()
                sum_v += pf.slice[32, offset=0]() + pf.slice[32, offset=32]()
            comptime for k in range(4):
                sum_v += _msa_pair_rot[8 << k](sum_v)
        # Rows r and r + 1 hold their block max in fp16 lanes 0 and 1. Read
        # them as scalars: widening the 64 lanes to fp32 gives a qfloat
        # register pair on ai200, and the word extracted from its low half
        # is not the max, which breaks every row whose keys span blocks.
        m_blk.unsafe_offset(r)[] = Float32(mx[0]) * scale
        m_blk.unsafe_offset(r + 1)[] = Float32(mx[1]) * scale
        l_blk.unsafe_offset(r)[] = _word0_sf(sum_v)
        l_blk.unsafe_offset(r + 1)[] = _word0_sf(_msa_pair_rot[4](sum_v))


@inline(.always)
def _msa_live_mask(
    word: Int,
    cv: Int,
    keep: Int,
    col_h: SIMD[DType.int16, 64],
    bit_h: SIMD[DType.int16, 64],
) -> SIMD[DType.bool, 64]:
    """The lanes of key group `cv` (32 keys) that are causally visible and in
    the selected 4-key sub-blocks of the page's `word`."""
    var byte = SIMD[DType.int16, 64]((word >> (8 * cv)) & 255)
    var chosen = (bit_h & byte).ne(SIMD[DType.int16, 64](0))
    var vis = col_h.lt(SIMD[DType.int16, 64](keep - cv * 32))
    return chosen & vis


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_block_softmax_sub[
    GP: Int, BLK: Int
](
    S_tile: ImmPointer[UInt8, _],
    P_tile: MutPointer[UInt8, _],
    m_blk: MutPointer[Float32, _],
    l_blk: MutPointer[Float32, _],
    toks: ImmPointer[Int32, _],
    n_tt: Int,
    first_qpos_local: Int,
    last_key_local: Int,
    scale: Float32,
    words: ImmPointer[UInt32, _],
    words_stride: Int,
    thread_id: UInt32,
):
    """`_msa_block_softmax` with the sub-block mask: a lane is live only if its key is causally visible
    and its selection bit is set; dead lanes get zero P, so a fully dead row adds nothing.
    """
    comptime assert BLK == 128, "one 32-bit word covers one 128-key page"
    comptime N_COL = BLK // 32
    comptime GP_SH = _msa_log2_pow2[GP]()
    var s_h = S_tile.unsafe_bitcast[Float16]()
    var p_h = P_tile.unsafe_bitcast[Float16]()
    var scale_h = SIMD[DType.float32, 64](scale).cast[DType.float16]()
    var floor_h = SIMD[DType.float16, 64](-16)
    var lowest_h = SIMD[DType.float16, 64](-65504)
    var zero_h = SIMD[DType.float16, 64](0)
    var col_h = std_iota[DType.int16, 64]() >> 1
    # Lane `i` selects bit `i / 8` of a byte: the 8 sub-blocks of 32 keys.
    var bit_h = SIMD[DType.int16, 64](1) << (std_iota[DType.int16, 64]() >> 3)
    for sp in range(Int(thread_id), BM // 2, FA_NUM_HVX):
        var r = 2 * sp
        var j = r >> GP_SH
        if j >= n_tt:
            comptime for cv in range(N_COL):
                p_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    _msa_pair_offset[BLK](r, cv), zero_h
                )
            continue
        var tok = Int(toks.unsafe_offset(j)[])
        var qpos = first_qpos_local + tok
        var keep = min(qpos, last_key_local) + 1
        var word = Int(words.unsafe_offset(tok * words_stride)[])
        var sv = Array[SIMD[DType.float16, 64], N_COL](fill=zero_h)
        comptime for cv in range(N_COL):
            var raw = s_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[BLK](r, cv)
            )
            sv[cv] = _msa_live_mask(word, cv, keep, col_h, bit_h).select(
                raw, lowest_h
            )
        var mx = sv[0]
        comptime for cv in range(1, N_COL):
            mx = _msa_max_hf(mx, sv[cv])
        comptime for k in range(5):
            mx = _msa_max_hf(mx, _msa_pair_rot[4 << k](mx))
        var sum_v = SIMD[DType.float32, 32](0)
        comptime for cv in range(N_COL):
            var x = _msa_max_floor_hf((sv[cv] - mx) * scale_h, floor_h)
            var p = _msa_live_mask(word, cv, keep, col_h, bit_h).select(
                exp_approx_fp16(x), zero_h
            )
            p_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[BLK](r, cv), p
            )
            var pf = p.cast[DType.float32]()
            sum_v += pf.slice[32, offset=0]() + pf.slice[32, offset=32]()
        comptime for k in range(4):
            sum_v += _msa_pair_rot[8 << k](sum_v)
        var mx_f = mx.cast[DType.float32]().slice[32, offset=0]()
        m_blk.unsafe_offset(r)[] = _word0_sf(mx_f) * scale
        m_blk.unsafe_offset(r + 1)[] = _word0_sf(_msa_pair_rot[4](mx_f)) * scale
        l_blk.unsafe_offset(r)[] = _word0_sf(sum_v)
        l_blk.unsafe_offset(r + 1)[] = _word0_sf(_msa_pair_rot[4](sum_v))


@inline(.always)
def _msa_lane(v: SIMD[DType.float32, BM], lane: Int) -> Float32:
    """Lane `lane` of a one-vector fp32 value, moved to a general register."""
    return bitcast[DType.float32, 1](
        SIMD[DType.int32, 1](
            llvm_intrinsic[
                "llvm.hexagon.V6.extractw.128B", Int32, has_side_effect=False
            ](bitcast[DType.int32, BM](v), Int32(lane * 4))
        )
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_merge_tile[
    GP: Int, D: Int, normalized_pv: Bool = False, guard_dead_rows: Bool = False
](
    O_acc: MutPointer[UInt8, _],
    PV_tile: ImmPointer[UInt8, _],
    m_run: MutPointer[Float32, _],
    l_run: MutPointer[Float32, _],
    m_blk: ImmPointer[Float32, _],
    l_blk: ImmPointer[Float32, _],
    toks: ImmPointer[Int32, _],
    n_tt: Int,
    thread_id: UInt32,
):
    """Merges a PV tile into the normalized resident accumulator.

    For row `r` of token `t`, with `m' = max(m, m_b)`, `ea = e^(m - m')`,
    `eb = e^(m_b - m')` and `l' = l*ea + l_b*eb`:
    `O = O * (l*ea/l') + PV * (eb/l')`. For normalized PV, its weight
    includes `l_b` to recover the same weighted merge.

    Every thread computes the weights of all `BM` rows in one vector, then
    writes the running state of only the rows it owns. A token appears in at
    most one tile per block, so each destination row has one writer, and a
    thread reads its own rows before it writes them; lanes of other threads'
    rows may see either value and are discarded. Pad lanes read stale
    `(m_b, l_b)` and are never stored.
    """
    comptime TPT = BM // GP
    comptime GP_SH = _msa_log2_pow2[GP]()
    var m_old = SIMD[DType.float32, BM](0)
    var l_old = SIMD[DType.float32, BM](0)
    comptime for j in range(TPT):
        var t = Int(toks.unsafe_offset(min(j, n_tt - 1))[]) * GP
        m_old = m_old.insert[offset=j * GP](
            m_run.unsafe_load[width=GP, alignment=GP * 4](t)
        )
        l_old = l_old.insert[offset=j * GP](
            l_run.unsafe_load[width=GP, alignment=GP * 4](t)
        )
    var mb = m_blk.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](0)
    var lb = l_blk.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](0)
    var m_new = max(m_old, mb)
    var ea = exp_approx_fp32(m_old - m_new)
    var eb = exp_approx_fp32(mb - m_new)
    var l_new = l_old * ea + lb * eb
    comptime if guard_dead_rows:
        # A row with no live key so far sums to zero; the floor keeps the
        # reciprocal finite and the row stays zero until a live block arrives.
        l_new = max(l_new, SIMD[DType.float32, BM](1.0e-30))
    var inv = rcp_approx_fp32(l_new)
    var a = l_old * ea * inv
    var bw = eb * inv
    comptime if normalized_pv:
        bw *= lb

    var o_acc_h = O_acc.unsafe_bitcast[Float16]()
    var pv_h = PV_tile.unsafe_bitcast[Float16]()
    for sp in range(Int(thread_id), BM // 2, FA_NUM_HVX):
        var r = 2 * sp
        var j = r >> GP_SH
        if j >= n_tt:
            continue
        var dst_row = Int(toks.unsafe_offset(j)[]) * GP + (r & (GP - 1))
        comptime for parity in range(2):
            m_run.unsafe_offset(dst_row + parity)[] = _msa_lane(
                m_new, r + parity
            )
            l_run.unsafe_offset(dst_row + parity)[] = _msa_lane(
                l_new, r + parity
            )
        var a_v = SIMD[DType.float32, 32](_msa_lane(a, r)).interleave(
            SIMD[DType.float32, 32](_msa_lane(a, r + 1))
        )
        var b_v = SIMD[DType.float32, 32](_msa_lane(bw, r)).interleave(
            SIMD[DType.float32, 32](_msa_lane(bw, r + 1))
        )
        comptime for cr in range(D // 32):
            var o_off = _msa_pair_offset[D](dst_row, cr)
            var o = o_acc_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                o_off
            )
            var pv = pv_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                _msa_pair_offset[D](r, cr)
            )
            var merged = (
                o.cast[DType.float32]() * a_v + pv.cast[DType.float32]() * b_v
            )
            o_acc_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                o_off, merged.cast[DType.float16]()
            )


@inline(.always)
def _msa_ks_block_cost[TPT: Int](blk_ptr: ImmPointer[Int32, _], i: Int) -> Int:
    return _MSA_KS_BLOCK_COST + ceildiv(
        Int(blk_ptr.unsafe_offset(i + 1)[]) - Int(blk_ptr.unsafe_offset(i)[]),
        TPT,
    )


@inline(.never)
def msa_key_split_slice[
    TPT: Int
](
    blk_ptr: ImmPointer[Int32, _],
    n_list: Int,
    rank: Int,
    n_ranks: Int,
) -> Tuple[Int, Int]:
    """Returns rank `rank`'s contiguous slice `[lo, hi)` of the listed
    blocks: the blocks whose cost prefix falls in its `1 / n_ranks` share,
    a block costing its fixed cost plus its M tiles. Scalar, and identical
    on every rank, so the slices partition the list."""
    var total = 0
    for i in range(n_list):
        total += _msa_ks_block_cost[TPT](blk_ptr, i)
    var lo = n_list
    var hi = n_list
    var prefix = 0
    for i in range(n_list):
        var share = prefix * n_ranks
        if lo == n_list and share >= rank * total:
            lo = i
        if share >= (rank + 1) * total:
            hi = i
            break
        prefix += _msa_ks_block_cost[TPT](blk_ptr, i)
    return (lo, max(lo, hi))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_pack_partial[
    D: Int
](
    dst: MutPointer[UInt8, _],
    O_acc: ImmPointer[UInt8, _],
    m_run: ImmPointer[Float32, _],
    l_run: ImmPointer[Float32, _],
    n_rows: Int,
    thread_id: UInt32,
):
    """Copies the accumulator's 32-row blocks, then their running `m` and
    `l`, into one contiguous key-split partial (the layout
    `msa_key_split_partial_bytes` sizes). Rows past `n_rows` ride along and
    are never merged."""
    var tid = Int(thread_id)
    var n_blk = ceildiv(n_rows, BM)
    var src_h = O_acc.unsafe_bitcast[Float16]()
    var dst_h = dst.unsafe_bitcast[Float16]()
    for v in range(tid, n_blk * BM * D // 64, FA_NUM_HVX):
        dst_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            v * 64,
            src_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](v * 64),
        )
    var dst_m = (dst.unsafe_offset(n_blk * BM * D * 2)).unsafe_bitcast[
        Float32
    ]()
    for k in range(tid, n_blk, FA_NUM_HVX):
        dst_m.unsafe_store[width=BM, alignment=HVX_VECTOR_SIZE](
            k * BM,
            m_run.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](k * BM),
        )
        dst_m.unsafe_store[width=BM, alignment=HVX_VECTOR_SIZE](
            (n_blk + k) * BM,
            l_run.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](k * BM),
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _msa_merge_partial[
    D: Int
](
    O_acc: MutPointer[UInt8, _],
    m_run: MutPointer[Float32, _],
    l_run: MutPointer[Float32, _],
    peer: ImmPointer[UInt8, _],
    n_rows: Int,
    thread_id: UInt32,
):
    """Merges a peer core's key-split partial into the resident one.

    Both are normalized over disjoint key sets. Per row, with `M = max(m_a,
    m_b)`, `w = l * e^(m - M)` and `L = w_a + w_b`: `O = O_a * (w_a / L) +
    O_b * (w_b / L)`. A row neither side saw has `L = 0` and stays zero.
    Each thread computes a block's weights in one vector and writes only its
    own rows, as `_msa_merge_tile` does.
    """
    var n_blk = ceildiv(n_rows, BM)
    var o_h = O_acc.unsafe_bitcast[Float16]()
    var p_h = peer.unsafe_bitcast[Float16]()
    var p_m = (peer.unsafe_offset(n_blk * BM * D * 2)).unsafe_bitcast[Float32]()
    var p_l = p_m.unsafe_offset(n_blk * BM)
    for k in range(n_blk):
        var ma = m_run.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](k * BM)
        var la = l_run.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](k * BM)
        var mb = p_m.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](k * BM)
        var lb = p_l.unsafe_load[width=BM, alignment=HVX_VECTOR_SIZE](k * BM)
        var mx = max(ma, mb)
        var wa = la * exp_approx_fp32(ma - mx)
        var wb = lb * exp_approx_fp32(mb - mx)
        var lsum = wa + wb
        var inv = lsum.gt(SIMD[DType.float32, BM](0)).select(
            rcp_approx_fp32(lsum), SIMD[DType.float32, BM](0)
        )
        var a = wa * inv
        var bw = wb * inv
        for sp in range(Int(thread_id), BM // 2, FA_NUM_HVX):
            var r = k * BM + 2 * sp
            if r >= n_rows:
                break
            comptime for parity in range(2):
                m_run.unsafe_offset(r + parity)[] = _msa_lane(
                    mx, 2 * sp + parity
                )
                l_run.unsafe_offset(r + parity)[] = _msa_lane(
                    lsum, 2 * sp + parity
                )
            var a_v = SIMD[DType.float32, 32](_msa_lane(a, 2 * sp)).interleave(
                SIMD[DType.float32, 32](_msa_lane(a, 2 * sp + 1))
            )
            var b_v = SIMD[DType.float32, 32](_msa_lane(bw, 2 * sp)).interleave(
                SIMD[DType.float32, 32](_msa_lane(bw, 2 * sp + 1))
            )
            comptime for cr in range(D // 32):
                var off = _msa_pair_offset[D](r, cr)
                var o = o_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                    off
                )
                var pv = p_h.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                    off
                )
                o_h.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    off,
                    (
                        o.cast[DType.float32]() * a_v
                        + pv.cast[DType.float32]() * b_v
                    ).cast[DType.float16](),
                )


@always_inline
def _msa_selected_body[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    max_selection_width: Int,
    # Zero keeps the item partition. Otherwise a launch of fewer items may
    # split each item's selected blocks across the cores, as decode does.
    key_split_max_items: Int = 0,
    key_split_item_blocks: Int = MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
    # Visit each item's selection in position order (`_msa_sort_selection`).
    sort_selection: Bool = False,
    # Layer stamps (`_msa_attention`); only a key-split instantiation may
    # set them.
    stamp_blocks: Int = -1,
    stamp_merge: Int = -1,
    # Keys per compute tile (whole 32-key groups). A wider tile pays the
    # per-tile pipeline drain, its barriers and the accumulator merge once
    # per more keys: the Qwen QSA prefill launch passes 128.
    key_tile: Int = MSA_SELECTED_KEY_TILE,
    # `int8` reads an MXINT8 cache of fused rows (codes, then scales).
    kv_dtype: DType = DType.float16,
    # Deferred-KV mode: the pool as a `DeferredBuffer` the launch maps none
    # of (fp16 only), mapped page by page by the DMA thread.
    deferred_kv: Bool = False,
    # The page map's share of the core's mapping window (`_msa_attention`).
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    token_indices: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    counts: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    selection_width: Int,
    page_size: Int,
    # The pool as a `DeferredBuffer`, read only in deferred mode; pointer
    # mode passes a zero-count stand-in.
    kv_deferred: DeferredBuffer[kv_dtype] = DeferredBuffer[kv_dtype](
        unsafe_device_ptr=Pointer[
            Scalar[kv_dtype], MutUnsafeAnyOrigin
        ].unsafe_dangling(),
        count=0,
    ),
):
    """The MSA compute loop for preselected token tiles, shared by the pointer
    and deferred-KV kernel entries below."""
    _msa_attention[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=key_tile,
        topk=max_selection_width,
        key_split_tokens=1 if key_split_max_items > 0 else 0,
        key_split_items=key_split_max_items > 0,
        key_split_max_items=key_split_max_items,
        selected_tokens=True,
        selected_key_split_item_blocks=key_split_item_blocks,
        sort_selection=sort_selection,
        stamp_blocks=stamp_blocks,
        stamp_merge=stamp_merge,
        kv_dtype=kv_dtype,
        kv_fused=kv_dtype == DType.int8,
        deferred_kv=deferred_kv,
        kv_map_budget_bytes=kv_map_budget_bytes,
    ](
        q,
        kv_blocks,
        ImmPointer[Float16, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        output,
        q_offsets,
        ImmPointer[UInt32, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        kv_lookup_table,
        token_indices,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        MutPointer[UInt64, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        counts,
        selection_width,
        page_size,
        ImmPointer[UInt32, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        0,
        ImmPointer[Float16, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        kv_deferred,
    )


def _msa_selected_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    max_selection_width: Int,
    key_split_max_items: Int = 0,
    key_split_item_blocks: Int = MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
    sort_selection: Bool = False,
    stamp_blocks: Int = -1,
    stamp_merge: Int = -1,
    key_tile: Int = MSA_SELECTED_KEY_TILE,
    kv_dtype: DType = DType.float16,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    token_indices: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    counts: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    selection_width: Int,
    page_size: Int,
):
    """Instantiates the MSA compute loop for preselected token tiles, with the
    pool as a launch-mapped pointer (`_msa_selected_body`)."""
    _msa_selected_body[
        num_cores,
        group,
        n_kv_heads,
        head_dim,
        max_selection_width,
        key_split_max_items,
        key_split_item_blocks,
        sort_selection,
        stamp_blocks,
        stamp_merge,
        key_tile,
        kv_dtype,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        kv_lookup_table,
        token_indices,
        counts,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        selection_width,
        page_size,
    )


def _msa_selected_deferred_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    max_selection_width: Int,
    key_split_max_items: Int = 0,
    key_split_item_blocks: Int = MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
    sort_selection: Bool = False,
    stamp_blocks: Int = -1,
    stamp_merge: Int = -1,
    key_tile: Int = MSA_SELECTED_KEY_TILE,
    kv_dtype: DType = DType.float16,
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    token_indices: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    counts: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    selection_width: Int,
    page_size: Int,
    kv_deferred: DeferredBuffer[kv_dtype],
):
    """The deferred-KV entry: the pool arrives as `kv_deferred`, and
    `kv_blocks` is a never-read stand-in. A separate entry, so pointer-mode
    launches carry no `DeferredBuffer` for the runtime to resolve."""
    _msa_selected_body[
        num_cores,
        group,
        n_kv_heads,
        head_dim,
        max_selection_width,
        key_split_max_items,
        key_split_item_blocks,
        sort_selection,
        stamp_blocks,
        stamp_merge,
        key_tile,
        kv_dtype,
        deferred_kv=True,
        kv_map_budget_bytes=kv_map_budget_bytes,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        kv_lookup_table,
        token_indices,
        counts,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        selection_width,
        page_size,
        kv_deferred,
    )


comptime QSA_DENSE_PAGE: Int = 128
"""Keys per page of the QSA dense page walk: one 32-bit bitmap word per page
(`sub_block_mask`), 4 keys per bit."""


@always_inline
def _qsa_msa_dense_body[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    selection_pages: Int,
    sub_block_mask: Bool = True,
    gate_epilogue: Bool = False,
    kv_dtype: DType = DType.float16,
    # Deferred-KV mode (fp16 only): the pool is the `kv_deferred` buffer.
    deferred_kv: Bool = False,
    # The page map's share of the core's mapping window (`_msa_attention`).
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    sel_bits: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    gate_proj: ImmPointer[Float16, ImmUnsafeUntrackedOrigin] = ImmPointer[
        Float16, ImmUnsafeUntrackedOrigin
    ].unsafe_dangling(),
    kv_deferred: DeferredBuffer[kv_dtype] = DeferredBuffer[kv_dtype](
        unsafe_device_ptr=Pointer[
            Scalar[kv_dtype], MutUnsafeAnyOrigin
        ].unsafe_dangling(),
        count=0,
    ),
):
    """The Qwen QSA prefill attention: page-major chunked kernel over every page a
    chunk token sees (`dense_pages`), selection as `sel_bits` bitmaps
    (`sub_block_mask`), optional `sigmoid(gate)` epilogue (`gate_epilogue`)."""
    _msa_attention[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=QSA_DENSE_PAGE,
        topk=selection_pages,
        key_split_tokens=0,
        dense_pages=True,
        sub_block_mask=sub_block_mask,
        gate_epilogue=gate_epilogue,
        kv_dtype=kv_dtype,
        kv_fused=kv_dtype == DType.int8,
        deferred_kv=deferred_kv,
        kv_map_budget_bytes=kv_map_budget_bytes,
    ](
        q,
        kv_blocks,
        ImmPointer[Float16, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        sel_bits.unsafe_bitcast[Int32](),
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        MutPointer[UInt64, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        ImmPointer[Int32, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        selection_pages,
        QSA_DENSE_PAGE,
        ImmPointer[UInt32, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        0,
        gate_proj,
        kv_deferred,
    )


def qsa_msa_dense_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    selection_pages: Int,
    sub_block_mask: Bool = True,
    gate_epilogue: Bool = False,
    kv_dtype: DType = DType.float16,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    sel_bits: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    gate_proj: ImmPointer[Float16, ImmUnsafeUntrackedOrigin] = ImmPointer[
        Float16, ImmUnsafeUntrackedOrigin
    ].unsafe_dangling(),
):
    """The pointer-mode kernel entry of `_qsa_msa_dense_body`; the fused QSA
    layer calls the body inline, deferred or not."""
    _qsa_msa_dense_body[
        num_cores,
        group,
        n_kv_heads,
        head_dim,
        selection_pages,
        sub_block_mask,
        gate_epilogue,
        kv_dtype,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        sel_bits,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        gate_proj,
    )


def _msa_selected_mxint8_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    max_selection_width: Int,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Int8, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_scales: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    scales_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    token_indices: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    counts: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    scales_lut_stride: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    selection_width: Int,
    page_size: Int,
):
    """Instantiates selected-token MSA for the Dragonfly MXINT8 cache layout."""
    _msa_attention[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=MSA_SELECTED_KEY_TILE,
        topk=max_selection_width,
        key_split_tokens=0,
        selected_tokens=True,
        kv_dtype=.int8,
    ](
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        ImmPointer[UInt32, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
        kv_lookup_table,
        token_indices,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        MutPointer[UInt64, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        counts,
        selection_width,
        page_size,
        scales_lookup_table,
        scales_lut_stride,
        ImmPointer[Float16, ImmUnsafeUntrackedOrigin].unsafe_dangling(),
    )


def msa_selected_attention_dispatch[
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    group: Int,
    max_selection_width: Int,
    key_split_max_items: Int = DRAGONFLY_NUM_CORES,
    key_split_item_blocks: Int = MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS,
    sort_selection: Bool = False,
    # Deferred-KV mode: the pool as a `DeferredBuffer` the launch maps none
    # of (fp16 only), so the pool is not bounded by what one launch can map.
    deferred_kv: Bool = False,
    # The page map's share of the core's mapping window (`_msa_attention`).
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
](
    output: MutPointer[Float16, _],
    q: ImmPointer[Float16, _],
    input_row_offsets: ImmPointer[UInt32, _],
    token_indices: ImmPointer[Int32, _],
    counts: ImmPointer[Int32, _],
    kv_blocks: ImmPointer[Float16, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    total_q: Int,
    batch_size: Int,
    selection_width: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    scale: Float32,
    ctx: DeviceContext,
    # The pool as a `DeferredBuffer`, read only in deferred mode; pointer
    # mode passes a zero-count stand-in.
    kv_deferred: DeferredBuffer[DType.float16] = DeferredBuffer[DType.float16](
        unsafe_device_ptr=Pointer[
            Scalar[DType.float16], MutUnsafeAnyOrigin
        ].unsafe_dangling(),
        count=0,
    ),
) raises:
    """Runs QSA's selected tokens through the MSA HMX QK/PV backend.

    Selection is shared across heads and already causal. Cache pages are
    independent of the `MSA_SELECTED_KEY_TILE`-key compute tile. K/V and Q
    are FP16. `max_selection_width` bounds the runtime `selection_width` and
    sizes the kernel's VTCM selection buffers.

    A launch of fewer than `key_split_max_items` items (`total_q *
    num_kv_heads`), such as a small decode batch, may run the decode key
    split: every core walks every item on a slice of its selected blocks and
    the partials reduce across cores. The kernel takes it when the longest
    selection outweighs the exchange (`MSA_SELECTED_KEY_SPLIT_ITEM_BLOCKS`
    blocks per item; `key_split_item_blocks` overrides it for comparisons, and
    zero always splits). Other launches partition the items. A zero
    `key_split_max_items` disables the split. `sort_selection` visits each
    item's selection in position order (`_msa_sort_selection`).
    """
    comptime assert num_q_heads == num_kv_heads * group
    comptime assert num_kv_heads > 0 and 0 < group <= BM
    comptime assert (
        head_dim > 0 and head_dim % 64 == 0
    ), "selected attention converts whole 64-channel vectors"
    comptime assert (
        max_selection_width > 0
    ), "the selection width bound must be positive"
    if batch_size <= 0 or batch_size > _MSA_MAX_BATCH:
        raise Error(
            "msa selected attention: batch must be in [1, ", _MSA_MAX_BATCH, "]"
        )
    if selection_width <= 0 or selection_width > max_selection_width:
        raise Error(
            "msa selected attention: selection width must be in [1, ",
            max_selection_width,
            "]",
        )
    if page_size <= 0 or lut_stride <= 0:
        raise Error(
            "msa selected attention: cache page size and table width must be"
            " positive"
        )
    if layer_idx < 0 or layer_idx >= num_layers:
        raise Error("msa selected attention: layer index outside cache")
    if total_q <= 0:
        return
    if key_split_max_items > 0 and total_q * num_kv_heads < key_split_max_items:
        _msa_selected_launch[
            group,
            num_kv_heads,
            head_dim,
            max_selection_width,
            key_split_max_items,
            key_split_item_blocks,
            sort_selection,
            deferred_kv=deferred_kv,
            kv_map_budget_bytes=kv_map_budget_bytes,
        ](
            output,
            q,
            input_row_offsets,
            token_indices,
            counts,
            kv_blocks,
            kv_lookup_table,
            total_q,
            batch_size,
            selection_width,
            page_size,
            lut_stride,
            num_layers,
            layer_idx,
            scale,
            ctx,
            kv_deferred,
        )
    else:
        _msa_selected_launch[
            group,
            num_kv_heads,
            head_dim,
            max_selection_width,
            0,
            0,
            sort_selection,
            deferred_kv=deferred_kv,
            kv_map_budget_bytes=kv_map_budget_bytes,
        ](
            output,
            q,
            input_row_offsets,
            token_indices,
            counts,
            kv_blocks,
            kv_lookup_table,
            total_q,
            batch_size,
            selection_width,
            page_size,
            lut_stride,
            num_layers,
            layer_idx,
            scale,
            ctx,
            kv_deferred,
        )


def _msa_selected_launch[
    group: Int,
    num_kv_heads: Int,
    head_dim: Int,
    max_selection_width: Int,
    key_split_max_items: Int,
    key_split_item_blocks: Int,
    sort_selection: Bool,
    # `int8` reads an MXINT8 cache of fused rows (`_msa_selected_entry`).
    kv_dtype: DType = DType.float16,
    # Deferred-KV mode: the pool as a `DeferredBuffer` the launch maps none
    # of (fp16 only).
    deferred_kv: Bool = False,
    # The page map's share of the core's mapping window (`_msa_attention`).
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
](
    output: MutPointer[Float16, _],
    q: ImmPointer[Float16, _],
    input_row_offsets: ImmPointer[UInt32, _],
    token_indices: ImmPointer[Int32, _],
    counts: ImmPointer[Int32, _],
    kv_blocks: ImmPointer[Scalar[kv_dtype], _],
    kv_lookup_table: ImmPointer[UInt32, _],
    total_q: Int,
    batch_size: Int,
    selection_width: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    scale: Float32,
    ctx: DeviceContext,
    # The pool as a `DeferredBuffer`, read only in deferred mode; pointer
    # mode passes a zero-count stand-in.
    kv_deferred: DeferredBuffer[kv_dtype] = DeferredBuffer[kv_dtype](
        unsafe_device_ptr=Pointer[
            Scalar[kv_dtype], MutUnsafeAnyOrigin
        ].unsafe_dangling(),
        count=0,
    ),
) raises:
    comptime if deferred_kv:
        comptime kernel = _msa_selected_deferred_entry[
            DRAGONFLY_NUM_CORES,
            group,
            num_kv_heads,
            head_dim,
            max_selection_width,
            key_split_max_items,
            key_split_item_blocks,
            sort_selection,
            kv_dtype=kv_dtype,
            kv_map_budget_bytes=kv_map_budget_bytes,
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(FA_THREAD_MASK_SB),
            ),
            compiled,
            q,
            kv_blocks,
            output,
            input_row_offsets,
            kv_lookup_table,
            token_indices,
            counts,
            total_q,
            lut_stride,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            scale,
            selection_width,
            page_size,
            kv_deferred,
        )
    else:
        comptime kernel = _msa_selected_entry[
            DRAGONFLY_NUM_CORES,
            group,
            num_kv_heads,
            head_dim,
            max_selection_width,
            key_split_max_items,
            key_split_item_blocks,
            sort_selection,
            kv_dtype=kv_dtype,
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(FA_THREAD_MASK_SB),
            ),
            compiled,
            q,
            kv_blocks,
            output,
            input_row_offsets,
            kv_lookup_table,
            token_indices,
            counts,
            total_q,
            lut_stride,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            scale,
            selection_width,
            page_size,
        )


def msa_selected_attention_mxint8_dispatch[
    num_q_heads: Int,
    num_kv_heads: Int,
    head_dim: Int,
    group: Int,
    max_selection_width: Int,
](
    output: MutPointer[Float16, _],
    q: ImmPointer[Float16, _],
    input_row_offsets: ImmPointer[UInt32, _],
    token_indices: ImmPointer[Int32, _],
    counts: ImmPointer[Int32, _],
    kv_blocks: ImmPointer[Int8, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    kv_scales: ImmPointer[Float16, _],
    scales_lookup_table: ImmPointer[UInt32, _],
    total_q: Int,
    batch_size: Int,
    selection_width: Int,
    page_size: Int,
    lut_stride: Int,
    scales_lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    scale: Float32,
    ctx: DeviceContext,
) raises:
    """Runs selected-token MSA over Dragonfly's MXINT8 K/V and FP16 scales."""
    comptime assert num_q_heads == num_kv_heads * group
    comptime assert num_kv_heads > 0 and 0 < group <= BM
    comptime assert (
        head_dim > 0 and head_dim % 64 == 0
    ), "selected attention converts whole 64-channel vectors"
    comptime assert (
        max_selection_width > 0
    ), "the selection width bound must be positive"
    if batch_size <= 0 or batch_size > _MSA_MAX_BATCH:
        raise Error(
            "msa selected MXINT8 attention: batch must be in [1, ",
            _MSA_MAX_BATCH,
            "]",
        )
    if selection_width <= 0 or selection_width > max_selection_width:
        raise Error(
            "msa selected MXINT8 attention: selection width must be in [1, ",
            max_selection_width,
            "]",
        )
    if page_size <= 0 or lut_stride <= 0 or scales_lut_stride <= 0:
        raise Error(
            "msa selected MXINT8 attention: cache geometry must be positive"
        )
    if layer_idx < 0 or layer_idx >= num_layers:
        raise Error("msa selected MXINT8 attention: layer index outside cache")
    if total_q <= 0:
        return
    comptime kernel = _msa_selected_mxint8_entry[
        DRAGONFLY_NUM_CORES,
        group,
        num_kv_heads,
        head_dim,
        max_selection_width,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=DRAGONFLY_NUM_CORES,
            core_thread_mask=UInt32(FA_THREAD_MASK_SB),
        ),
        compiled,
        q,
        kv_blocks,
        output,
        input_row_offsets,
        kv_lookup_table,
        kv_scales,
        scales_lookup_table,
        token_indices,
        counts,
        total_q,
        lut_stride,
        scales_lut_stride,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        scale,
        selection_width,
        page_size,
    )


def _msa_prefill_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    chunk_tokens: Int,
    pipelined: Bool,
    key_split_tokens: Int,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    q2k: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
):
    """Monomorphic entry for `compile_function`."""
    msa_prefill_ragged_paged[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        key_split_tokens=key_split_tokens,
    ](
        q,
        kv_blocks,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        output.unsafe_bitcast[UInt64](),
    )


def _msa_prefill_profiled_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    chunk_tokens: Int,
    pipelined: Bool,
    key_split_tokens: Int,
    key_split_items: Bool,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    q2k: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    prof: MutPointer[UInt64, MutUnsafeUntrackedOrigin],
):
    """Monomorphic profiled entry for `compile_function`."""
    msa_prefill_ragged_paged[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        key_split_tokens=key_split_tokens,
        key_split_items=key_split_items,
        profile=True,
    ](
        q,
        kv_blocks,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        prof,
    )


def msa_prefill_ragged_paged_profiled_dispatch[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    chunk_tokens: Int = 0,
    pipelined: Bool = True,
    key_split_tokens: Int = MSA_KEY_SPLIT_TOKENS,
    key_split_items: Bool = False,
](
    ctx: DeviceContext,
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    prof: MutPointer[UInt64, _],
) raises:
    """`msa_prefill_ragged_paged_dispatch` with per-thread phase cycles.

    `prof` holds `num_cores * MSA_PROF_THREADS * MSA_PROF_SLOTS` UInt64.
    """
    if batch_size > _MSA_MAX_BATCH:
        raise Error("msa prefill: batch exceeds ", _MSA_MAX_BATCH)
    if max_pages_per_seq > _MSA_MAX_PAGES_PER_SEQ:
        raise Error(
            "msa prefill: page table wider than ", _MSA_MAX_PAGES_PER_SEQ
        )
    comptime kernel = _msa_prefill_profiled_entry[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        key_split_tokens=key_split_tokens,
        key_split_items=key_split_items,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_THREAD_MASK_SB)
        ),
        compiled,
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        prof,
    )


def msa_prefill_ragged_paged_dispatch[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    chunk_tokens: Int = 0,
    pipelined: Bool = True,
    key_split_tokens: Int = MSA_KEY_SPLIT_TOKENS,
](
    ctx: DeviceContext,
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
) raises:
    """Launches MSA block-sparse prefill (see `msa_prefill_ragged_paged`).

    The selection must hold distinct block ids per token row; a repeat is
    attended once.
    """
    if batch_size > _MSA_MAX_BATCH:
        raise Error("msa prefill: batch exceeds ", _MSA_MAX_BATCH)
    if max_pages_per_seq > _MSA_MAX_PAGES_PER_SEQ:
        raise Error(
            "msa prefill: page table wider than ", _MSA_MAX_PAGES_PER_SEQ
        )
    comptime kernel = _msa_prefill_entry[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        key_split_tokens=key_split_tokens,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_THREAD_MASK_SB)
        ),
        compiled,
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def _msa_prefill_mxint8_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    chunk_tokens: Int,
    pipelined: Bool,
    key_split_tokens: Int,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Int8, ImmUnsafeUntrackedOrigin],
    kv_scales: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    q2k: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    scales_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    scales_lut_stride: Int,
):
    """Monomorphic MXINT8 entry for `compile_function`."""
    msa_prefill_ragged_paged[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        key_split_tokens=key_split_tokens,
        kv_dtype=DType.int8,
    ](
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        output.unsafe_bitcast[UInt64](),
        scales_lookup_table,
        scales_lut_stride,
    )


def _msa_prefill_mxint8_profiled_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    chunk_tokens: Int,
    pipelined: Bool,
    key_split_tokens: Int,
    key_split_items: Bool,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Int8, ImmUnsafeUntrackedOrigin],
    kv_scales: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    q2k: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    prof: MutPointer[UInt64, MutUnsafeUntrackedOrigin],
):
    """Monomorphic profiled MXINT8 entry for `compile_function`."""
    msa_prefill_ragged_paged[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        key_split_tokens=key_split_tokens,
        key_split_items=key_split_items,
        profile=True,
        kv_dtype=DType.int8,
    ](
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        prof,
    )


def msa_prefill_ragged_paged_mxint8_dispatch[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    chunk_tokens: Int = 0,
    pipelined: Bool = True,
    key_split_tokens: Int = MSA_KEY_SPLIT_TOKENS,
](
    ctx: DeviceContext,
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Int8, _],
    kv_scales: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    scales_lookup_table: ImmPointer[UInt32, _],
    scales_lut_stride: Int,
) raises:
    """Launches MSA block-sparse prefill over an MXINT8 paged cache.

    `kv_blocks` holds the int8 codes and `kv_scales` the fp16 scales, one
    per `mxint8_block[head_dim]()` channels of each row, in the layout the
    MXINT8 cache writer (`rope_split_store`) produces; see
    `msa_prefill_ragged_paged`. The output equals the fp16 kernel's on the
    cache dequantized in fp16.

    `scales_lookup_table` pages `kv_scales`, one row of `scales_lut_stride`
    entries per sequence. A cache that keeps the scales on the value pages
    passes `kv_lookup_table` and `max_pages_per_seq` here.

    No graph op reaches this yet: the canonical `attention.msa.ragged.paged`
    ties `q` and the cache to one dtype and carries no scales.
    """
    if batch_size > _MSA_MAX_BATCH:
        raise Error("msa prefill: batch exceeds ", _MSA_MAX_BATCH)
    if max_pages_per_seq > _MSA_MAX_PAGES_PER_SEQ:
        raise Error(
            "msa prefill: page table wider than ", _MSA_MAX_PAGES_PER_SEQ
        )
    if scales_lut_stride < max_pages_per_seq:
        raise Error(
            "msa prefill: scale page table narrower than the KV page table"
        )
    comptime kernel = _msa_prefill_mxint8_entry[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        chunk_tokens=chunk_tokens,
        pipelined=pipelined,
        key_split_tokens=key_split_tokens,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_THREAD_MASK_SB)
        ),
        compiled,
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        scales_lookup_table,
        scales_lut_stride,
    )


def _msa_decode_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    pipelined: Bool,
    key_split_max_items: Int,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    q2k: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
):
    """Runs the decode entry for `compile_function` with the default chunk
    cap and an item-count split reach.

    Each partial is bounded by the
    speculative-verify window."""
    msa_prefill_ragged_paged[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        pipelined=pipelined,
        key_split_tokens=MSA_MAX_SPEC_DRAFT,
        key_split_items=True,
        key_split_max_items=key_split_max_items,
    ](
        q,
        kv_blocks,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        output.unsafe_bitcast[UInt64](),
    )


def msa_decode_ragged_paged_dispatch[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    # False serializes every stage: the bit-identity reference and the A/B
    # baseline, as for prefill.
    pipelined: Bool = True,
    key_split_max_items: Int = min(num_cores, MSA_DECODE_KEY_SPLIT_ITEMS),
](
    ctx: DeviceContext,
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
) raises:
    """Launches MSA single-token decode and speculative verify.

    The prefill kernel unchanged: `msa_prefill_ragged_paged` at its default
    chunk cap, with the key split's reach keyed on the launch's item count.
    By default, a singleton item splits its blocks across cores and wider
    launches partition items without an exchange. `key_split_max_items`
    overrides that exclusive reach for comparisons; zero disables it.
    The exchange is sized to the speculative-verify window. A
    decode or verify item is at most 8 query tokens, so the cap never binds
    and one instantiation serves every `q_len` in `[1, 8]`; `q_len >= 2`
    is speculative verify, where draft token `t` of batch `b` sits at
    `qpos = cache_lengths[b] + t`. The caller routes on `q_len` — longer
    launches belong to `msa_prefill_ragged_paged_dispatch`.

    The selection must hold distinct block ids per token row; a repeat is
    attended once.
    """
    if batch_size > _MSA_MAX_BATCH:
        raise Error("msa decode: batch exceeds ", _MSA_MAX_BATCH)
    if max_pages_per_seq > _MSA_MAX_PAGES_PER_SEQ:
        raise Error(
            "msa decode: page table wider than ", _MSA_MAX_PAGES_PER_SEQ
        )
    comptime kernel = _msa_decode_entry[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        pipelined=pipelined,
        key_split_max_items=key_split_max_items,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_THREAD_MASK_SB)
        ),
        compiled,
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def _msa_decode_mxint8_entry[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    pipelined: Bool,
    key_split_max_items: Int,
    max_batch: Int = _MSA_MAX_BATCH,
](
    q: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    kv_blocks: ImmPointer[Int8, ImmUnsafeUntrackedOrigin],
    kv_scales: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    q_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    kv_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    q2k: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    scales_lookup_table: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    scales_lut_stride: Int,
):
    """Monomorphic MXINT8 decode entry for `compile_function`: the prefill
    kernel unchanged, default chunk cap, the key split keyed on the
    launch's item count as `_msa_decode_entry` has it. The kernel returns
    without writing for a batch past `max_batch`, so the caller checks it."""
    msa_prefill_ragged_paged[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        pipelined=pipelined,
        key_split_tokens=MSA_MAX_SPEC_DRAFT,
        key_split_items=True,
        key_split_max_items=key_split_max_items,
        kv_dtype=DType.int8,
        max_batch=max_batch,
    ](
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        output.unsafe_bitcast[UInt64](),
        scales_lookup_table,
        scales_lut_stride,
    )


def msa_decode_ragged_paged_mxint8_dispatch[
    num_cores: Int,
    group: Int,
    n_kv_heads: Int,
    head_dim: Int,
    page_size: Int,
    topk: Int,
    # False serializes every stage: the bit-identity reference and the A/B
    # baseline, as for prefill.
    pipelined: Bool = True,
    key_split_max_items: Int = min(num_cores, MSA_DECODE_KEY_SPLIT_ITEMS),
](
    ctx: DeviceContext,
    q: ImmPointer[Float16, _],
    kv_blocks: ImmPointer[Int8, _],
    kv_scales: ImmPointer[Float16, _],
    output: MutPointer[Float16, _],
    q_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    kv_lookup_table: ImmPointer[UInt32, _],
    q2k: ImmPointer[Int32, _],
    total_q: Int,
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float32,
    scales_lookup_table: ImmPointer[UInt32, _],
    scales_lut_stride: Int,
) raises:
    """Launches MSA decode or speculative verify over an MXINT8 paged cache.

    `msa_decode_ragged_paged_dispatch`'s routing and the prefill kernel
    unchanged, reading the cache as
    `msa_prefill_ragged_paged_mxint8_dispatch` does: `kv_blocks` holds the
    int8 codes and `kv_scales` the fp16 scales, one per
    `mxint8_block[head_dim]()` channels of each row, paged by
    `scales_lookup_table`. The output equals the fp16 kernel's on the cache
    dequantized in fp16.
    """
    if batch_size > _MSA_MAX_BATCH:
        raise Error("msa decode: batch exceeds ", _MSA_MAX_BATCH)
    if max_pages_per_seq > _MSA_MAX_PAGES_PER_SEQ:
        raise Error(
            "msa decode: page table wider than ", _MSA_MAX_PAGES_PER_SEQ
        )
    if scales_lut_stride < max_pages_per_seq:
        raise Error(
            "msa decode: scale page table narrower than the KV page table"
        )
    comptime kernel = _msa_decode_mxint8_entry[
        num_cores=num_cores,
        group=group,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        pipelined=pipelined,
        key_split_max_items=key_split_max_items,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(FA_THREAD_MASK_SB)
        ),
        compiled,
        q,
        kv_blocks,
        kv_scales,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        q2k,
        total_q,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        scales_lookup_table,
        scales_lut_stride,
    )


@extensibility.register("attention.msa.ragged.paged", DRAGONFLY)
struct QaicMsaAttentionRaggedPaged:
    """QAIC overlay of `attention.msa.ragged.paged`.

    The operand list must track the canonical `Struct_msa_attention_ragged_paged`
    (`max/kernels/src/graph_compiler/builtin_kernels/msa.mojo`) exactly: MGP
    matches this overlay against it by arity, so an operand added there is
    silent here until the graph fails to compile. fp16 end to end, as the
    QAIC `attention.mha.ragged.paged` overlay is; the canonical op's bf16 output is a
    GPU choice. The LSE the canonical op computes is discarded there, so it is
    not produced here.

    Routes on the runtime `max_prompt_length`, as the GPU dispatch ladder
    (`msa_attention_dispatch`) does: at most 8 query tokens a sequence is
    single-token decode or speculative verify, which
    `msa_decode_ragged_paged_dispatch` runs — this kernel unchanged, with
    the key split keyed on the launch's item count — and longer launches
    are prefill, which `msa_prefill_ragged_paged_dispatch` runs. Both arms
    derive a sequence's key range and its queries' positions from
    `cache_lengths` and the ragged row offsets in-kernel, so
    `cache_row_offsets` and `total_context_length` stay ignored.

    Raises at execute when a step carries more than 32
    sequences, or when the page table is wider than 8208 columns, the padded
    width of a 1M-token context at page 128. Under graph capture that width
    follows the capture's `max_cache_length`, not the request's.
    """

    @staticmethod
    def execute[
        group: Int,
        topk: Int,
        sparse_block_size: Int,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_row_offsets: Some[Input & Tensor],
        total_context_length: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        msa_scalar_args: Some[Input & Tensor],
        layer_idx: UInt32,
        d_indices: Some[Input & Tensor],
        msa_split_args: Some[Input & Tensor],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_row_offsets), TileTensorable)
        comptime assert conforms_to(
            type_of(total_context_length), TileTensorable
        )
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(msa_scalar_args), TileTensorable)
        comptime assert conforms_to(type_of(d_indices), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime kv_type = type_of(q).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(cache_row_offsets).rank == 1
        comptime assert type_of(cache_row_offsets).dtype == DType.uint32
        comptime assert type_of(total_context_length).rank == 1
        comptime assert type_of(total_context_length).dtype == DType.uint32
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == kv_type
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(page_stride).dtype == DType.int64
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_prompt_length).dtype == DType.uint32
        comptime assert type_of(max_cache_length).rank == 1
        comptime assert type_of(max_cache_length).dtype == DType.uint32
        comptime assert type_of(msa_scalar_args).rank == 1
        comptime assert type_of(msa_scalar_args).dtype == DType.int64
        comptime assert type_of(d_indices).rank == 3
        comptime assert type_of(d_indices).dtype == DType.int32
        comptime assert (
            kv_type == .float16 and out_dtype == .float16
        ), "attention.msa.ragged.paged on QAIC: fp16 only"
        var kv_blocks_tt = kv_blocks.to_tile_tensor[kv_type]()
        comptime n_kv_heads = type_of(kv_blocks_tt).static_shape[4]
        comptime head_dim = type_of(kv_blocks_tt).static_shape[5]
        comptime page_size = type_of(kv_blocks_tt).static_shape[3]
        comptime assert (
            sparse_block_size == page_size
        ), "sparse_block_size must equal the KV cache page_size"
        require_packed_pages(
            page_stride.to_tile_tensor[DType.int64](),
            "attention.msa.ragged.paged",
        )
        # The key range is `cache_lengths + q_len` per batch; the valid-cache
        # offsets and totals the GPU plan sizes from are not needed.
        _ = cache_row_offsets
        _ = total_context_length
        _ = max_cache_length
        _ = msa_scalar_args
        # A mixed step's split record: the QAIC routes keep one route per batch.
        _ = msa_split_args

        var num_rows = Int(q.shape()[0].value())
        if num_rows == 0:
            return
        # Host-side scalar, as `generic_get_paged_cache` reads it.
        var max_q_len = Int(
            max_prompt_length.to_tile_tensor[DType.uint32]().load[width=1](
                Coord(0)
            )
        )
        # The kernel strides q by `group * n_kv_heads` heads and the selection
        # by `num_rows` per kv head, and DMAs `batch` page-table and
        # cache-length rows, so a mismatch reads the wrong rows silently.
        var batch = Int(input_row_offsets.shape()[0].value()) - 1
        var lut_cols = Int(kv_lookup_table.shape()[1].value())
        msa_check_launch_shapes(
            "attention.msa.ragged.paged on QAIC",
            group,
            n_kv_heads,
            head_dim,
            topk,
            num_rows,
            Int(q.shape()[1].value()),
            Int(q.shape()[2].value()),
            Int(d_indices.shape()[0].value()),
            Int(d_indices.shape()[1].value()),
            Int(d_indices.shape()[2].value()),
            batch,
            Int(kv_lookup_table.shape()[0].value()),
            lut_cols,
            Int(cache_lengths.shape()[0].value()),
        )

        # Routing on the runtime query length: at most 8 query tokens a
        # sequence is decode or speculative verify, whose items fit the
        # kernel's smallest chunks; longer launches are prefill.
        if max_q_len <= MSA_MAX_SPEC_DRAFT:
            msa_decode_ragged_paged_dispatch[
                num_cores=DRAGONFLY_NUM_CORES,
                group=group,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                page_size=page_size,
                topk=topk,
            ](
                ctx,
                q.to_tile_tensor[kv_type]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Float16](),
                kv_blocks_tt.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[Float16](),
                output.to_tile_tensor[out_dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_bitcast[Float16](),
                input_row_offsets.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                cache_lengths.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                kv_lookup_table.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                d_indices.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                num_rows,
                Int(kv_lookup_table.shape()[1].value()),
                Int(kv_blocks.shape()[2].value()),
                layer_idx,
                batch,
                scale,
            )
            return
        msa_prefill_ragged_paged_dispatch[
            num_cores=DRAGONFLY_NUM_CORES,
            group=group,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            topk=topk,
        ](
            ctx,
            q.to_tile_tensor[kv_type]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Float16](),
            kv_blocks_tt.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            output.to_tile_tensor[out_dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Float16](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            d_indices.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_rows,
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            layer_idx,
            batch,
            scale,
        )
