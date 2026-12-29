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
"""GLM-5.3-Flash's k-pooled DSA indexer on dragonfly (AI100).

Target: AI100 (aic100). Mirrors the B200 op chain glm5_next runs
(`glm5_next/layers/indexer.py`, `PooledIndexer.forward`) op for op, with
the indexer's numerics changed from FP8 to int8 keys and fp16 queries:

```text
B200 op                              here
attention.mla.kpool.ring_close              attention.glm53.indexer.kpool_ring_close
attention.mla.kpool.compress                attention.glm53.indexer.kpool_compress
attention.mla.kpool.seed_tail               attention.glm53.indexer.kpool_seed_tail
quantize + store_k / store_k_scales  attention.glm53.indexer.store_pooled
attention.mla.indexer.ragged.float8.paged   attention.glm53.indexer.score_topk
attention.mla.kpool.expand_topk             attention.glm53.indexer.kpool_expand_topk
```

The pool math (`softmax over the pool's members of gate + ape`, per channel,
weighting their keys) and the ring and expansion rules are the B200 kernels'
(`nn/attention/gpu/mla_index_kpool.mojo`). The differences are numerical:

- A pooled key is stored int8 with gemma4's MXINT8 scheme at block 128
  (`_quant_store_i8_mxblock`, `rope_split_store.mojo`): one fp16 scale
  `absmax / 127` per pool, codes `round(x / scale)` in [-127, 127].
- The query is fp16, not quantized. `qs` is `head_weights * softmax_scale`.
- `score[t, p] = scale[p] * sum_h qs[t, h] * relu(q[t, h] . code[p])`: the dot
  on HMX in fp16 (the codes enter as `code * 2^-7`, exact, so the fp16 dot
  keeps 128x headroom), the per-pool scale times 2^7 after the reduction (it
  is constant over the 128 channels), the head sum and the top-512 in fp32.

The index-K cache is the B200 leaf's geometry, `[pages, 1, layers, 128, 1,
32]` int8: one 128-wide pooled key spread over the 4 token rows its pool
covers, so pool `p` is bytes `128 (p mod 32) ..` of page `lut[p / 32]`'s layer
slice. Its scales are `[pages, 1, layers, 128, 1, 1]` fp16, the pool's scale
in each of its 4 rows, as B200 replicates its pool scale.

The scorer is the QAIC MSA indexer's ring pipeline (`attention/
msa_indexer.mojo`) with GLM's unit and reduction: per unit (query tile,
request, chunk of pages) the matrix thread DMAs pages of codes and scales and
multiplies; the four vector threads build Wq, widen codes into LHS croutons,
and reduce each 32-pool x 32-head product crouton to 32 scores.

The scorer, the select and the merge take the pool size as a comptime
parameter, `kpool` (default 4, the above). At `kpool` 1 the same path is the
token-level indexer of DSA models without pooling (`index_kpool == 1` in
`indexer.py`): `glm53_index_rope_store` rotates the leading 64 channels of
each new token's key and query heads (interleaved RoPE at position
`cache_length + i`) and stores the key as one int8 row (MXINT8, one fp16
scale) of the index-K cache `[pages, 1, layers, 128, 1, 128]`; the scorer
reads a page as four 32-token key blocks; and the select keeps the top 2048
tokens of each row with no expansion and writes each as its physical row of
the MLA latent cache, `block_id * GLM53_MLA_PAGE + offset` through that
cache's page table, -1 past the visible keys (`MlaCacheRows`), as B200's
indexer writes them for sparse MLA (`mla_fp8_index_top_k_physical`).

The stock ops that run on these launches are registered here too,
under their own names. The stock append is in `dsa_prefill.mojo`.
`attention.mla.indexer.ragged.float8.paged` runs the scorer
at `key_dtype` E4M3 (`glm53_index_score_topk_fp8`),
where keys and queries are E4M3 codes with fp32 scales.
Both enter the fp16 dot scaled by 2^-8, exactly, so the largest dot is 392,
and the pool's scale takes the 2^16 back in fp32.
"""

from std.atomic import Atomic
from std.bit import log2_floor
from std.collections.string.string_span import _get_kgen_string
from std.math import align_up, ceildiv, iota, sqrt
from std.memory import bitcast
from std.sys.intrinsics import llvm_intrinsic
from std.utils import StaticTuple

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext, Dim
from nn.attention.mha_mask import MaskName

from qaic_max import NPUExecutionConfiguration

from qaic_max.hmx import hmx_matmul_bias_init_16b
from qaic_max.qshim import qshim_get_base_vtcm_addr
from qaic_max.sync import (
    _syncht,
    sync_threads,
)
from qaic_max.target import (
    hmx_thread_id,
    is_aic200,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
    NPU_ALL_THREADS,
)

from .._device import DRAGONFLY
from ..attention.fa_decode_hvx_ragged_paged_quantised import (
    _vcvt_hf_h,
    _vmpy_hf_hf,
    _vunpackb,
)
from ..attention.msa_indexer import (
    _Ring,
    _al,
    _copy_in,
    _ctr,
    _units,
    _wait_all,
)
from ..attention.msa_indexer_ops import (
    CR,
    F16x64,
    F32x32,
    I32x32,
    KDT_E4M3,
    KDT_F16,
    SEL_MERGE,
    SEL_TOPK,
    UPtr,
    _e4m3_half,
    _f16_to_f32,
    _hmax_f16,
    _vgather,
    _vshuff,
    hmx_mm,
    msa_esz,
    msa_sel_bytes,
    q_cvt,
    select_row,
)
from ..rope_split_store import VW, _quant_store_i8_mxblock, _rope_one_head
from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    HVX_BESIDE_HMX,
    require_packed_pages,
)
from qaic_max.dma import DMAOps
from ..softmax.exp import exp_approx_fp32
from .mla import GLM53_MLA_PAGE

comptime GLM53_INDEX_HEADS: Int = 32
"""`index_n_heads`, every one on every SoC: the indexer is replicated."""
comptime GLM53_INDEX_DIM: Int = 128
"""`index_head_dim`."""
comptime GLM53_INDEX_KPOOL: Int = 4
"""`index_kpool`: tokens per pool."""
comptime GLM53_INDEX_POOL_TOPK: Int = 512
"""`index_topk / index_kpool`: pools each query keeps."""
comptime GLM53_INDEX_TOPK: Int = 2048
"""`index_topk`: the tokens each query keeps; a pooled indexer keeps
`GLM53_INDEX_TOPK // kpool` pools."""
comptime GLM53_INDEX_ROPE_DIM: Int = 64
"""The leading channels of an index query head and key that RoPE rotates
(`qk_rope_head_dim`), interleaved pairs `(2j, 2j + 1)`."""
comptime GLM53_INDEX_SELECTION_WIDTH: Int = 2051
"""`index_topk + index_kpool - 1`: the expanded selection's width."""
comptime GLM53_INDEX_PAGE: Int = 128
"""Tokens per page of the index-K cache."""
comptime GLM53_INDEX_ROW: Int = GLM53_INDEX_DIM // GLM53_INDEX_KPOOL
"""Declared row width of the index-K cache (B200's `pooled_cache_head_dim`)."""
comptime GLM53_INDEX_SEL_MAXC: Int = 16384
"""Pools one select pass ranks (context 65536); past it each row is ranked
in chunks of this many and the chunks' winners merged in a second launch."""
comptime GLM53_INDEX_TOKEN_SEL_MAXC: Int = 32768
"""Keys one select pass ranks at `kpool` 1. Its 16 chunks' top-2048 winners
fill one merge of as many, so one merge level covers 524,288 tokens, and a
row of up to 32768 keys needs no chunk ranking. The select layouts at this
size fit VTCM on aic100 (4 lanes) and aic200 (7 lanes); at 65536 they do
not. Past 524,288 tokens the winners merge in two levels
(`GLM53_INDEX_MERGE_GROUP`)."""
comptime GLM53_INDEX_MERGE_GROUP: Int = (
    GLM53_INDEX_TOKEN_SEL_MAXC // GLM53_INDEX_TOPK
)
"""Chunks whose winners one merge ranks at `kpool` 1. A row of more chunks
merges each group of this many first, then the groups' winners."""


def glm53_index_sel_maxc(kpool: Int) -> Int:
    """Keys one select pass ranks at pool size `kpool`."""
    return (
        GLM53_INDEX_SEL_MAXC if kpool
        == GLM53_INDEX_KPOOL else GLM53_INDEX_TOKEN_SEL_MAXC
    )


comptime GLM53_INDEX_TOKEN_MAX_KEYS: Int = 1048576
"""Longest context the token-level select ranks: B200's
`max_position_embeddings` for GLM 5.1 and later. Two merge levels; the page
table row below bounds it."""
comptime GLM53_INDEX_LUT_ROW_BYTES: Int = (
    ceildiv(GLM53_INDEX_TOKEN_MAX_KEYS, GLM53_MLA_PAGE) * 4
)
"""VTCM a select lane takes for one request's MLA page-table row up to
`GLM53_INDEX_TOKEN_MAX_KEYS` tokens (32 KiB)."""


trait SelectionRows(TrivialRegisterPassable):
    """What a select writes for each key it keeps."""

    comptime physical: Bool
    """True: the key's physical MLA cache row (`MlaCacheRows`); False: its
    request-local position."""

    def page_table(self, batch: Int) -> U32Ptr:
        """Returns request `batch`'s row of the MLA cache's page table (DDR).
        Called only when `physical`.

        Args:
            batch: The request.

        Returns:
            The row's first entry.
        """
        ...

    def table_pages(self) -> Int:
        """Returns the entries of a page-table row. Called only when
        `physical`.

        Returns:
            The row's length.
        """
        ...

    def blocks(self) -> Int:
        """Returns the MLA cache's block count: a page-table entry at or above
        it is an unmapped page. Called only when `physical`.

        Returns:
            The block count.
        """
        ...


struct TokenPositions(SelectionRows):
    """Request-local positions: GLM-5.3-Flash's k-pooled selection, which the
    attention maps through the page table itself."""

    comptime physical = False
    """Positions, not rows."""

    @always_inline
    def __init__(out self):
        """Creates the position output; it holds nothing."""
        pass

    @always_inline
    def page_table(self, batch: Int) -> U32Ptr:
        """Not called: positions need no page table.

        Args:
            batch: Ignored.

        Returns:
            A dangling pointer.
        """
        return U32Ptr.unsafe_dangling()

    @always_inline
    def table_pages(self) -> Int:
        """Not called: positions need no page table.

        Returns:
            0.
        """
        return 0

    @always_inline
    def blocks(self) -> Int:
        """Not called: positions need no page table.

        Returns:
            0.
        """
        return 0


@fieldwise_init
struct MlaCacheRows(SelectionRows):
    """Physical rows of the MLA latent cache, `lut[b, p / GLM53_MLA_PAGE] *
    GLM53_MLA_PAGE + p % GLM53_MLA_PAGE` for position `p` of request `b`: the
    B200 indexer's output with `write_logical=False`. A row names a page and
    an offset, not a layer, so every layer of the cache reads the same
    selection (a shared DSA layer reuses a full layer's). As B200's remap
    (`PagedKVRemap`), a position past the page-table row or on an unmapped
    page (an entry at or above `num_blocks`) is -1, and the row's rows move
    ahead of its -1 entries (`_pack_rows`), as the attention walks a row up
    to its first -1."""

    comptime physical = True
    """Rows, not positions."""

    var lut: Int
    """Address of the MLA cache's page table, `[batch, lut_stride]` uint32."""
    var lut_stride: Int
    """Pages a page-table row holds."""
    var num_blocks: Int
    """Blocks of the MLA cache; an entry at or above it is unmapped."""

    @always_inline
    def page_table(self, batch: Int) -> U32Ptr:
        """Returns request `batch`'s page-table row.

        Args:
            batch: The request.

        Returns:
            The row's first entry.
        """
        return U32Ptr(
            unsafe_from_address=self.lut + batch * self.lut_stride * 4
        )

    @always_inline
    def table_pages(self) -> Int:
        """Returns the entries of a page-table row.

        Returns:
            `lut_stride`.
        """
        return self.lut_stride

    @always_inline
    def blocks(self) -> Int:
        """Returns the MLA cache's block count.

        Returns:
            `num_blocks`.
        """
        return self.num_blocks


@always_inline
def _pack_rows(sel: I32Ptr, count: Int):
    """Moves the rows of `sel[0, count)` (VTCM) ahead of its -1 entries, in
    order. Only a row with a key on an unmapped page takes it."""
    var col = 0
    for j in range(count):
        var row = sel.unsafe_load(j)
        if row >= 0:
            sel.unsafe_store(col, row)
            col += 1
    for j in range(col, count):
        sel.unsafe_store(j, Int32(-1))


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def physical_rows(
    sel: I32Ptr, count: Int, lut: I32Ptr, pages: Int, blocks: Int, stage: Int
):
    """Rewrites `sel[0, count)` from request-local positions to physical MLA
    cache rows in place, -1 kept: per vector, one gather of the positions'
    pages from `lut`, the request's page-table entries of its first `pages`
    pages. A position past them or on a page whose entry is at or above
    `blocks` (unmapped) becomes -1, and then the row's rows move ahead of its
    -1 entries. `sel`, `lut` and the gather's landing vector `stage` are
    VTCM; `count` is whole vectors."""
    comptime assert GLM53_MLA_PAGE.is_power_of_two(), "a page splits by shift"
    comptime SHIFT = log2_floor(GLM53_MLA_PAGE)
    var land = I32Ptr(unsafe_from_address=stage)
    var holes = I32x32(0)
    for j in range(0, count, 32):
        var pos = sel.unsafe_load[width=32, alignment=128](j)
        var page = pos >> I32x32(SHIFT)
        # A -1 names page -1, outside the gather's region: its lane, and one
        # past the region, is not gathered and the select below writes -1.
        _vgather(land, lut, pages, page)
        var block = land.unsafe_load[width=32, alignment=128]()
        var mapped = (
            pos.ge(I32x32(0))
            & page.lt(I32x32(Int32(pages)))
            & bitcast[DType.uint32, 32](block).lt(
                SIMD[DType.uint32, 32](UInt32(blocks))
            )
        )
        sel.unsafe_store[alignment=128](
            j,
            mapped.select(
                (block << I32x32(SHIFT)) + (pos & I32x32(GLM53_MLA_PAGE - 1)),
                I32x32(-1),
            ),
        )
        holes |= (pos.ge(I32x32(0)) & ~mapped).select(I32x32(1), I32x32(0))
    if holes.reduce_max() != 0:
        _pack_rows(sel, count)


@always_inline
def short_physical_rows[
    vectors: Int
](sel: I32Ptr, visible: Int, lut: U32Ptr, pages: Int, blocks: Int):
    """`sel` (VTCM, `vectors` vectors) for a row that keeps all its `visible`
    keys: positions `0 .. visible - 1` in order, each as its physical MLA
    cache row through the request's page-table row `lut` (DDR, `pages`
    entries), then -1. A position past the row or on an unmapped page (an
    entry at or above `blocks`) is -1, behind the rows (`_pack_rows`). A
    vector's 32 positions lie on one page, so it reads one entry."""
    comptime assert GLM53_MLA_PAGE % 32 == 0, "a vector lies on one page"
    var lanes = iota[DType.int32, 32]()
    var holes = False
    for v in range(vectors):
        var row = I32x32(-1)
        var page = v * 32 // GLM53_MLA_PAGE
        holes = holes or (v * 32 < visible and page >= pages)
        if v * 32 < visible and page < pages:
            var entry = lut.unsafe_load(page)
            var col = lanes + Int32(v * 32)
            var block = Int32(entry)
            var live = Int32(visible) if entry < UInt32(blocks) else Int32(0)
            holes = holes or live == 0
            row = col.lt(I32x32(live)).select(
                I32x32(block * Int32(GLM53_MLA_PAGE))
                + (col & I32x32(GLM53_MLA_PAGE - 1)),
                I32x32(-1),
            )
        sel.unsafe_store[alignment=128](v * 32, row)
    if holes:
        _pack_rows(sel, vectors * 32)


@always_inline
def closing_rows[ratio: Int](sel: I32Ptr, count: Int):
    """Rewrites `sel[0, count)` (VTCM, whole vectors) from key ids to the
    position of each key's closing token, `j * ratio + ratio - 1`, -1 kept:
    the selection of a compressed-key indexer (B200's `key_positions`)."""
    for j in range(0, count, 32):
        var key = sel.unsafe_load[width=32, alignment=128](j)
        sel.unsafe_store[alignment=128](
            j,
            key.ge(I32x32(0)).select(
                key * I32x32(ratio) + I32x32(ratio - 1), I32x32(-1)
            ),
        )


@always_inline
def short_closing_rows[ratio: Int, vectors: Int](sel: I32Ptr, visible: Int):
    """`sel` (VTCM, `vectors` vectors) for a row that keeps all its
    `visible` keys: their closing positions in key order, then -1."""
    var lanes = iota[DType.int32, 32]()
    for v in range(vectors):
        var key = lanes + Int32(v * 32)
        sel.unsafe_store[alignment=128](
            v * 32,
            key.lt(I32x32(Int32(visible))).select(
                key * I32x32(ratio) + I32x32(ratio - 1), I32x32(-1)
            ),
        )


comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()
"""Threads that run the scalar kernels: 4 on aic100, 8 on aic200."""

comptime _H = GLM53_INDEX_HEADS
comptime _D = GLM53_INDEX_DIM
comptime _KP = GLM53_INDEX_KPOOL
comptime _TOPK = GLM53_INDEX_POOL_TOPK
comptime _PPP = GLM53_INDEX_PAGE // GLM53_INDEX_KPOOL
"""Pools per page, and the scorer's key block: one page."""
comptime _BS = _PPP
"""The scorer's key block: one product crouton, 32 pools or tokens."""
comptime _KL = 4
"""Pages one group's DMAs move."""
comptime _NK = 3
comptime _NR = 2
comptime _LANES = HVX_BESIDE_HMX
"""Vector threads running the scorer's and select's lanes, threads 0 to
`_LANES - 1`: as many as may run beside the active HMX thread (4 on aic100,
7 on aic200)."""
comptime _SCORER_THREAD_MASK: Int = ((1 << _LANES) - 1) | (1 << hmx_thread_id())
"""The scorer's launched threads, which its barrier counts: the lanes and the
HMX thread. On aic100 that is every thread of the NSP."""
comptime _CODE_BYTES = _PPP * _D
"""One page's codes in a layer: 32 pools x 128 int8."""
comptime _SC_BYTES = GLM53_INDEX_PAGE * 2
"""One page's scale rows in a layer: 128 fp16."""
comptime _CODE_ENTRY = Float16(0.0078125)
"""2^-7: codes enter the fp16 dot scaled by it; exact for |code| <= 127."""
comptime _CODE_EXIT = Float32(128.0)
comptime _CODE_EXIT_E4M3 = Float32(65536.0)
"""2^16: E4M3 keys and queries each enter the fp16 dot scaled by 2^-8."""

comptime _LINE = 128
comptime _RW_LINE = 0
comptime _RK_LINE = _RW_LINE + 2 * 2
comptime _RS_LINE = _RK_LINE + 2 * _NK
comptime _RR_LINE = _RS_LINE + 2 * 2
comptime _RING_LINES = _RR_LINE + 2 * _NR

comptime F16Ptr = Pointer[Float16, MutUnsafeAnyOrigin]
comptime F32Ptr = Pointer[Float32, MutUnsafeAnyOrigin]
comptime U32Ptr = Pointer[UInt32, MutUnsafeAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutUnsafeAnyOrigin]
comptime I8Ptr = Pointer[Int8, MutUnsafeAnyOrigin]


def _scale_bytes(key_dtype: DType) -> Int:
    """Bytes of a key's scale: fp32 beside E4M3 keys, fp16 beside int8."""
    return 4 if key_dtype == .float8_e4m3fn else 2


@inline(.always)
def _p(addr: Int) -> UPtr:
    return UPtr(unsafe_from_address=addr)


@inline(.always)
def _owner(offsets: U32Ptr, batch: Int, row: Int) -> Int:
    """The request whose span of `offsets` holds `row`: the first `b` with
    `row < offsets[b + 1]`, as the B200 kernels find it."""
    for b in range(batch):
        if row < Int(offsets.unsafe_load(b + 1)):
            return b
    return batch - 1


@inline(.always)
def _pool_channel(
    l0: Float32,
    l1: Float32,
    l2: Float32,
    l3: Float32,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
) -> Float32:
    """One pooled channel, as `pool_channel` (`mla_index_kpool.mojo`):
    softmax over the members' logits, weighted sum of their keys."""
    var m = max(max(l0, l1), max(l2, l3))
    var w = exp_approx_fp32(
        SIMD[DType.float32, 4](l0 - m, l1 - m, l2 - m, l3 - m)
    )
    var acc = w[0] * v0
    var den = w[0]
    acc += w[1] * v1
    den += w[1]
    acc += w[2] * v2
    den += w[2]
    acc += w[3] * v3
    den += w[3]
    return acc / den


# ===----------------------------------------------------------------------=== #
# Pool compression, the tail ring, the int8 store
# ===----------------------------------------------------------------------=== #


def _kpool_compress_kernel(
    pooled: F16Ptr,
    k: F16Ptr,
    gate: F16Ptr,
    ape: F32Ptr,
    iro: U32Ptr,
    pro: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    num_cores: Int,
):
    """`kpool_compress_kernel`: output row `r` is the `r - pro[b]`-th pool
    built only from request `b`'s new tokens, the first of which starts past
    the leading tokens the ring owns."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var workers = num_cores * NUM_COMPUTE_THREADS
    var total = Int(pro.unsafe_load(batch))
    for r in range(worker, total, workers):
        var b = _owner(pro, batch, r)
        var cache_len = Int(cache_lengths.unsafe_load(b))
        var align = (_KP - cache_len % _KP) % _KP
        var first = (
            Int(iro.unsafe_load(b))
            + align
            + (r - Int(pro.unsafe_load(b))) * _KP
        )
        for c in range(_D):
            var l = StaticTuple[Float32, _KP](fill=0)
            var v = StaticTuple[Float32, _KP](fill=0)
            comptime for m in range(_KP):
                var at = (first + m) * _D + c
                l[m] = Float32(gate.unsafe_load(at)) + ape.unsafe_load(
                    m * _D + c
                )
                v[m] = Float32(k.unsafe_load(at))
            pooled.unsafe_store(
                r * _D + c,
                Float16(
                    _pool_channel(
                        l[0], l[1], l[2], l[3], v[0], v[1], v[2], v[3]
                    )
                ),
            )


def _kpool_ring_close_kernel(
    pooled: F16Ptr,
    closed_pool: I32Ptr,
    tail: F16Ptr,
    k: F16Ptr,
    gate: F16Ptr,
    ape: F32Ptr,
    iro: U32Ptr,
    cache_lengths: U32Ptr,
    slot_idx: U32Ptr,
    batch: Int,
    num_cores: Int,
):
    """`kpool_ring_close_kernel`: closes each request's pending pool when
    this call brings its missing members; the ring holds the first
    `cache_len % 4` members."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var workers = num_cores * NUM_COMPUTE_THREADS
    for r in range(worker, batch, workers):
        var cache_len = Int(cache_lengths.unsafe_load(r))
        var ring_members = cache_len % _KP
        var row_start = Int(iro.unsafe_load(r))
        var n = Int(iro.unsafe_load(r + 1)) - row_start
        if ring_members == 0 or n < _KP - ring_members:
            closed_pool.unsafe_store(r, Int32(-1))
            continue
        var ring = Int(slot_idx.unsafe_load(r)) * 2 * _KP * _D
        for c in range(_D):
            var l = StaticTuple[Float32, _KP](fill=0)
            var v = StaticTuple[Float32, _KP](fill=0)
            comptime for m in range(_KP):
                var ape_m = ape.unsafe_load(m * _D + c)
                if m < ring_members:
                    l[m] = (
                        Float32(tail.unsafe_load(ring + (_KP + m) * _D + c))
                        + ape_m
                    )
                    v[m] = Float32(tail.unsafe_load(ring + m * _D + c))
                else:
                    var at = (row_start + m - ring_members) * _D + c
                    l[m] = Float32(gate.unsafe_load(at)) + ape_m
                    v[m] = Float32(k.unsafe_load(at))
            pooled.unsafe_store(
                r * _D + c,
                Float16(
                    _pool_channel(
                        l[0], l[1], l[2], l[3], v[0], v[1], v[2], v[3]
                    )
                ),
            )
        closed_pool.unsafe_store(r, Int32(cache_len // _KP))


def _kpool_seed_tail_kernel(
    tail: MutPointer[Float16, MutUnsafeUntrackedOrigin],
    k: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    gate: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    iro: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    slot_idx: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    batch: Int,
    num_cores: Int,
):
    """`kpool_seed_tail_kernel`: this call's positions past its last
    complete pool go to ring slot `position % 4`."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var workers = num_cores * NUM_COMPUTE_THREADS
    for r in range(worker, batch, workers):
        var row_start = Int(iro.unsafe_load(r))
        var n = Int(iro.unsafe_load(r + 1)) - row_start
        var cache_len = Int(cache_lengths.unsafe_load(r))
        var end = cache_len + n
        var ring = Int(slot_idx.unsafe_load(r)) * 2 * _KP * _D
        for pos in range(max((end // _KP) * _KP, cache_len), end):
            var slot = pos % _KP
            var row = row_start + pos - cache_len
            for c in range(_D):
                tail.unsafe_store(
                    ring + slot * _D + c, k.unsafe_load(row * _D + c)
                )
                tail.unsafe_store(
                    ring + (_KP + slot) * _D + c,
                    gate.unsafe_load(row * _D + c),
                )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _quantize_pool(stage: Int):
    """MXINT8 at block 128 of the fp16 key at `stage` into codes at `stage +
    256` and the fp16 scale at `stage + 384`, all VTCM."""
    _quant_store_i8_mxblock[BS=_D](
        F16Ptr(unsafe_from_address=stage),
        0,
        I8Ptr(unsafe_from_address=stage + 256),
        0,
        F16Ptr(unsafe_from_address=stage + 384),
        0,
        _D,
    )


def _store_pooled_kernel(
    pooled: F16Ptr,
    row_offsets: U32Ptr,
    first_pool: I32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    page_stride: Int,
    layer_offset: Int,
    scale_page_stride: Int,
    scale_layer_offset: Int,
    num_cores: Int,
):
    """Quantizes and stores pooled keys: row `r` of request `b` is pool
    `first_pool[b] + r - row_offsets[b]`, skipped where `first_pool[b]` is
    negative. Strides and offsets are bytes."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var workers = num_cores * NUM_COMPUTE_THREADS
    var stage = Int(qshim_get_base_vtcm_addr()) + 4096 + tid * 512
    var src_v = F16Ptr(unsafe_from_address=stage)
    var codes_v = U32Ptr(unsafe_from_address=stage + 256)
    var scale_v = F16Ptr(unsafe_from_address=stage + 384)
    var total = Int(row_offsets.unsafe_load(batch))
    for r in range(worker, total, workers):
        var b = _owner(row_offsets, batch, r)
        var first = Int(first_pool.unsafe_load(b))
        if first < 0:
            continue
        var pool = first + r - Int(row_offsets.unsafe_load(b))
        for c in range(_D):
            src_v.unsafe_store(c, pooled.unsafe_load(r * _D + c))
        _quantize_pool(stage)
        var page = Int(lut.unsafe_load(b * max_pages + pool // _PPP))
        var dst = U32Ptr(
            unsafe_from_address=Int(k_blocks)
            + page * page_stride
            + layer_offset
            + (pool % _PPP) * _D
        )
        for w in range(_D // 4):
            dst.unsafe_store(w, codes_v.unsafe_load(w))
        var sdst = F16Ptr(
            unsafe_from_address=Int(k_scales)
            + page * scale_page_stride
            + scale_layer_offset
            + (pool % _PPP) * _KP * 2
        )
        var s = scale_v.unsafe_load(0)
        comptime for m in range(_KP):
            sdst.unsafe_store(m, s)


comptime _TOK_FREQS = 512
"""`rope_store_token`'s stage: the key at 0, its codes at 256 and scale
at 384 (`_quantize_pool`'s layout), the freqs row here, the query after."""
comptime _TOK_Q = 1024
comptime _TOK_STAGE = _TOK_Q + _H * _D * 2


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _rope_quantize_token[rope_dim: Int = GLM53_INDEX_ROPE_DIM](stage: Int):
    """Rotates the leading `rope_dim` channels of the key and of each query
    head at `stage` in place by the freqs row there (nothing at 0), then
    quantizes the key (MXINT8 at block 128)."""
    var x = F16Ptr(unsafe_from_address=stage)
    comptime if rope_dim > 0:
        var freqs = F16Ptr(unsafe_from_address=stage + _TOK_FREQS)
        _rope_one_head[interleaved=True, W=VW](
            x, 0, x, 0, freqs, 0, rope_dim, rope_dim
        )
        var q = F16Ptr(unsafe_from_address=stage + _TOK_Q)
        for h in range(_H):
            _rope_one_head[interleaved=True, W=VW](
                q,
                h * _D,
                q,
                h * _D,
                freqs,
                0,
                rope_dim,
                rope_dim,
            )
    _quant_store_i8_mxblock[BS=_D](
        x,
        0,
        I8Ptr(unsafe_from_address=stage + 256),
        0,
        F16Ptr(unsafe_from_address=stage + 384),
        0,
        _D,
    )


@inline(.always)
def rope_store_token[
    rope_dim: Int = GLM53_INDEX_ROPE_DIM
](
    tid: Int,
    stage: Int,
    q_row: Int,
    k_row: Int,
    freqs_row: Int,
    code_dst: Int,
    scale_dst: Int,
):
    """One new token through the VTCM `stage` (`_TOK_STAGE` bytes): its key
    `k_row` (`[128]` fp16) and query `q_row` (`[32, 128]` fp16) rotated by the
    freqs row `freqs_row` (`[rope_dim]` fp16), the query back in place, the
    key's int8 codes to `code_dst` and its fp16 scale to `scale_dst`. At
    `rope_dim` 0 (a NoPE layer's indexer) nothing rotates, and neither the
    query nor `freqs_row` is read. Every operand moves by DMA on thread
    `tid`, each transfer waited before return, so a later stage of the same
    launch on another core may read the cache."""
    var hk = DMAOps.submit_linear_copy(
        UInt32(tid), _p(k_row), _D * 2, _p(stage), UInt32(0)
    )
    comptime if rope_dim == 0:
        _ = DMAOps.wait(hk)
        _rope_quantize_token[rope_dim](stage)
        # The vector stores land before the DMA reads them back.
        _syncht()
        var hc0 = DMAOps.submit_linear_copy(
            UInt32(tid), _p(stage + 256), _D, _p(code_dst), UInt32(0)
        )
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(tid), _p(stage + 384), 2, _p(scale_dst), UInt32(0)
            )
        )
        _ = DMAOps.wait(hc0)
        return
    var hf = DMAOps.submit_linear_copy(
        UInt32(tid),
        _p(freqs_row),
        rope_dim * 2,
        _p(stage + _TOK_FREQS),
        UInt32(0),
    )
    var hq = DMAOps.submit_linear_copy(
        UInt32(tid), _p(q_row), _H * _D * 2, _p(stage + _TOK_Q), UInt32(0)
    )
    _ = DMAOps.wait(hk)
    _ = DMAOps.wait(hf)
    _ = DMAOps.wait(hq)
    _rope_quantize_token[rope_dim](stage)
    # The vector stores land before the DMA reads them back.
    _syncht()
    hq = DMAOps.submit_linear_copy(
        UInt32(tid), _p(stage + _TOK_Q), _H * _D * 2, _p(q_row), UInt32(0)
    )
    var hc = DMAOps.submit_linear_copy(
        UInt32(tid), _p(stage + 256), _D, _p(code_dst), UInt32(0)
    )
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            UInt32(tid), _p(stage + 384), 2, _p(scale_dst), UInt32(0)
        )
    )
    _ = DMAOps.wait(hc)
    _ = DMAOps.wait(hq)


@inline(.never)
def glm53_index_rope_store_body[
    rope_dim: Int = GLM53_INDEX_ROPE_DIM
](
    q: F16Ptr,
    k: F16Ptr,
    freqs: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    k_blocks: I8Ptr,
    k_scales: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    page_stride: Int,
    layer_offset: Int,
    scale_page_stride: Int,
    scale_layer_offset: Int,
    num_cores: Int,
):
    """`glm53_index_rope_store`'s work as a stage of a longer launch: per new
    token at position `cache_lengths[b] + i`, RoPE on the leading channels of
    its key and of its query's heads (the query in place), then the key's
    int8 codes and fp16 scale into its row of the paged index-K cache
    (`rope_store_token`; `rope_dim` 0 rotates nothing). Strides and offsets
    are bytes. HVX threads deal the tokens; no barrier inside, so a caller
    orders the readers with its own."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var workers = num_cores * NUM_COMPUTE_THREADS
    var stage = Int(qshim_get_base_vtcm_addr()) + 4096 + tid * _TOK_STAGE
    var total = Int(row_offsets.unsafe_load(batch))
    for r in range(worker, total, workers):
        var b = _owner(row_offsets, batch, r)
        var pos = (
            Int(cache_lengths.unsafe_load(b))
            + r
            - Int(row_offsets.unsafe_load(b))
        )
        var page = Int(lut.unsafe_load(b * max_pages + pos // GLM53_INDEX_PAGE))
        var slot = pos % GLM53_INDEX_PAGE
        rope_store_token[rope_dim](
            tid,
            stage,
            Int(q) + r * _H * _D * 2,
            Int(k) + r * _D * 2,
            Int(freqs) + pos * rope_dim * 2,
            Int(k_blocks) + page * page_stride + layer_offset + slot * _D,
            Int(k_scales)
            + page * scale_page_stride
            + scale_layer_offset
            + slot * 2,
        )


def _store_tokens_kernel[
    rope_dim: Int = GLM53_INDEX_ROPE_DIM
](
    q: F16Ptr,
    k: F16Ptr,
    freqs: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    k_blocks: I8Ptr,
    k_scales: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    page_stride: Int,
    layer_offset: Int,
    scale_page_stride: Int,
    scale_layer_offset: Int,
    num_cores: Int,
):
    """Launches `glm53_index_rope_store_body`."""
    glm53_index_rope_store_body[rope_dim](
        q,
        k,
        freqs,
        row_offsets,
        cache_lengths,
        k_blocks,
        k_scales,
        lut,
        batch,
        max_pages,
        page_stride,
        layer_offset,
        scale_page_stride,
        scale_layer_offset,
        num_cores,
    )


# ===----------------------------------------------------------------------=== #
# Scorer: per (query, pool) scores into a float32 [T, mnp] scratch
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _ScArgs(TrivialRegisterPassable):
    var q: Int
    var qs: Int
    var codes: Int
    var scales: Int
    var lut: Int
    var iro: Int
    var cl: Int
    var score: Int
    var batch: Int
    var max_pages: Int
    var page_stride: Int
    var layer_offset: Int
    var scale_page_stride: Int
    var scale_layer_offset: Int
    var mnp: Int
    """`score`'s row stride, in pools."""
    var nch: Int
    var q_tiles: Int


trait _ScalePages(TrivialRegisterPassable):
    """Finds the cache page that holds a key block's scales."""

    def page(self, b: Int, blk: Int, key_page: Int) -> Int:
        """The page of block `blk` of request `b`,
        whose codes are on page `key_page`."""
        ...


struct _KeyPages(_ScalePages):
    """The scales share the keys' page table.
    It holds nothing, so the kernels that take it get no operand for it."""

    @inline(.always)
    def __init__(out self):
        pass

    @inline(.always)
    def page(self, b: Int, blk: Int, key_page: Int) -> Int:
        return key_page


@fieldwise_init
struct _OwnPages(_ScalePages):
    """The scales have their own page table, `[batch, max_pages]` uint32."""

    var lut: Int
    var max_pages: Int

    @inline(.always)
    def page(self, b: Int, blk: Int, key_page: Int) -> Int:
        # SAFETY: `_unit` keeps `b` below the batch size,
        # and `_k_issue` keeps `blk` below the pages that hold visible pools,
        # which the row of the request in this table covers.
        return Int(
            U32Ptr(unsafe_from_address=self.lut).unsafe_load(
                b * self.max_pages + blk
            )
        )


struct _ScVtcm[N: Int, key_dtype: DType = .int8]:
    """The scorer's VTCM. Starts past the 256 bytes the HMX bias init
    writes at the base."""

    comptime NQ = Self.N // _H
    comptime WQ = 4096
    comptime WQ_SLOT = _D * Self.N * 2
    comptime K = _al(Self.WQ + 2 * Self.WQ_SLOT)
    comptime K_SLOT = _BS * _D * 2
    comptime S = _al(Self.K + _NK * Self.K_SLOT)
    comptime S_SLOT = _BS * Self.N * 2
    comptime RAW = _al(Self.S + 2 * Self.S_SLOT)
    comptime SC_BYTES = GLM53_INDEX_PAGE * _scale_bytes(Self.key_dtype)
    comptime RAW_SLOT = _KL * (_CODE_BYTES + Self.SC_BYTES)
    comptime LN = _al(Self.RAW + _NR * Self.RAW_SLOT)
    comptime LN_W = 0
    """A lane's queries' weights: 32 fp32 each, one vector."""
    comptime LN_SC = Self.NQ * 128
    """The lane's copy of each group page's 32 scales (times the codes'
    exit factor), fp32."""
    comptime LN_STG = Self.LN_SC + _KL * 128
    comptime LN_SLOT = _al(Self.LN_STG + 128)
    comptime BYTES = Self.LN + _LANES * Self.LN_SLOT


@inline(.always)
def _sync_lines() -> Int:
    """The scorer's ring counters, one kernel global the core's threads
    share."""
    comptime Line = SIMD[DType.uint32, _LINE // 4]
    var lines: Pointer[Line, MutUnsafeUntrackedOrigin] = {
        kgen_pointer = __mlir_op.`pop.global_alloc`[
            name=_get_kgen_string["glm53_indexer_sync", "._aic_syncpoint"](),
            count=_RING_LINES.__mlir_index__(),
            _type=Pointer[
                Line, MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=_LINE.__mlir_index__(),
        ]()
    }
    return Int(lines)


@inline(.always)
def _unit[
    N: Int, kpool: Int = _KP, ratio: Int = 1
](a: _ScArgs, ticket: Int) -> StaticTuple[Int, 9]:
    """Ticket `ticket`'s unit: (live, b, i0, u0, nq, pl, cs, ce, kend).
    Query tiles run deepest first; `kend` counts the keys (pools of `kpool`
    tokens, or at `kpool` 1 keys that each close `ratio` tokens) the unit's
    last query sees, `[cs, ce)` its chunk of key blocks."""
    comptime NQ = N // _H
    var iro = U32Ptr(unsafe_from_address=a.iro)
    var cl = U32Ptr(unsafe_from_address=a.cl)
    var per = a.batch * a.nch
    var qr = ticket // per
    var b = (ticket // a.nch) % a.batch
    var z = ticket % a.nch
    var i0 = Int(iro.unsafe_load(b))
    var e = Int(iro.unsafe_load(b + 1)) - i0
    var tiles = (e + NQ - 1) // NQ
    var r = StaticTuple[Int, 9](fill=0)
    if qr >= tiles:
        return r
    var u0 = (tiles - 1 - qr) * NQ
    var nq = min(e - u0, NQ)
    var pl = Int(cl.unsafe_load(b))
    var kend = (pl + u0 + nq) // (kpool * ratio)
    var mb = (kend + _BS - 1) // _BS
    var cb = (mb + a.nch - 1) // a.nch
    var cs = z * cb
    r[0] = 1
    r[1] = b
    r[2] = i0
    r[3] = u0
    r[4] = nq
    r[5] = pl
    r[6] = cs
    r[7] = min(cs + cb, mb)
    r[8] = kend
    return r


@inline(.always)
def _k_issue[
    kpool: Int = _KP,
    key_dtype: DType = .int8,
    S: _ScalePages = _KeyPages,
](
    a: _ScArgs,
    tid: Int,
    b: Int,
    blk0: Int,
    ce: Int,
    kend: Int,
    dst: Int,
    mut hs: StaticTuple[UInt32, 2 * _KL],
    scales: S = _KeyPages(),
) -> Int:
    """DMAs key blocks `blk0 ..` (at most `_KL`, none at or past `ce`) of
    request `b`: block `i`'s codes at `dst + i * _CODE_BYTES`, its scale rows
    after all `_KL` blocks' codes. Returns the handles' count. A block is a
    page of pools (`kpool` 4), or a quarter page of tokens (`kpool` 1).
    `scales` finds a page of pools' scales."""
    comptime BPP = GLM53_INDEX_PAGE // kpool // _BS
    comptime SE = _scale_bytes(key_dtype)
    comptime SB = GLM53_INDEX_PAGE * SE
    var lut = U32Ptr(unsafe_from_address=a.lut)
    var nh = 0
    for i in range(min(_KL, ce - blk0)):
        var blk = blk0 + i
        var valid = min(_BS, kend - blk * _BS)
        var h = UInt32(0)
        comptime if BPP == 1:
            var page = Int(lut.unsafe_load(b * a.max_pages + blk))
            if _copy_in(
                tid,
                _p(dst + i * _CODE_BYTES),
                _p(a.codes + page * a.page_stride + a.layer_offset),
                valid * _D,
                h,
            ):
                hs[nh] = h
                nh += 1
            if _copy_in(
                tid,
                _p(dst + _KL * _CODE_BYTES + i * SB),
                _p(
                    a.scales
                    + scales.page(b, blk, page) * a.scale_page_stride
                    + a.scale_layer_offset
                ),
                valid * _KP * SE,
                h,
            ):
                hs[nh] = h
                nh += 1
        else:
            var page = Int(lut.unsafe_load(b * a.max_pages + blk // BPP))
            var at = blk % BPP
            if _copy_in(
                tid,
                _p(dst + i * _CODE_BYTES),
                _p(
                    a.codes
                    + page * a.page_stride
                    + a.layer_offset
                    + at * _CODE_BYTES
                ),
                valid * _D,
                h,
            ):
                hs[nh] = h
                nh += 1
            # Whole 8-byte words: a short copy moves words, and the scales
            # past `valid` are never read.
            if _copy_in(
                tid,
                _p(dst + _KL * _CODE_BYTES + i * _SC_BYTES),
                _p(
                    a.scales
                    + page * a.scale_page_stride
                    + a.scale_layer_offset
                    + at * _BS * kpool * 2
                ),
                align_up(valid * kpool * 2, 8),
                h,
            ):
                hs[nh] = h
                nh += 1
    return nh


@inline(.never)
def _scorer_matrix[
    N: Int,
    kpool: Int = _KP,
    ratio: Int = 1,
    key_dtype: DType = .int8,
    S: _ScalePages = _KeyPages,
](
    a: _ScArgs,
    vtcm: Int,
    sync: Int,
    tid: Int,
    core: Int,
    ncores: Int,
    scales: S = _KeyPages(),
):
    """The matrix thread: per unit, its key blocks by DMA, a group ahead,
    and each block's product `S [32 keys, N] = codes . Wq`."""
    comptime V = _ScVtcm[N, key_dtype]
    _ = hmx_matmul_bias_init_16b()
    var rw = _Ring[2, _LANES, 1](sync, _RW_LINE)
    var rk = _Ring[_NK, _LANES, 1](sync, _RK_LINE)
    var rs = _Ring[2, 1, _LANES](sync, _RS_LINE)
    var rr = _Ring[_NR, 1, _LANES](sync, _RR_LINE)
    var hs = StaticTuple[UInt32, 2 * _KL](fill=0)
    for it in range(_units(a.q_tiles * a.batch * a.nch, core, ncores)):
        var u = _unit[N, kpool, ratio](a, it * ncores + core)
        var cs = u[6]
        var ce = u[7]
        var T = ce - cs
        if u[0] == 0 or T <= 0:
            continue
        var b = u[1]
        var kend = u[8]
        rr.wait_free()
        var nh = _k_issue[kpool, key_dtype](
            a,
            tid,
            b,
            cs,
            ce,
            kend,
            vtcm + V.RAW + rr.slot() * V.RAW_SLOT,
            hs,
            scales,
        )
        _wait_all(hs, nh)
        rr.publish()
        rw.wait_filled()
        var wq = _p(vtcm + V.WQ + rw.slot() * V.WQ_SLOT)
        for p in range(ceildiv(T, _KL)):
            rr.wait_free()
            nh = _k_issue[kpool, key_dtype](
                a,
                tid,
                b,
                cs + (p + 1) * _KL,
                ce,
                kend,
                vtcm + V.RAW + rr.slot() * V.RAW_SLOT,
                hs,
                scales,
            )
            for c in range(_KL):
                rk.wait_filled()
                rs.wait_free()
                if cs + p * _KL + c < ce:
                    hmx_mm(
                        _p(vtcm + V.S + rs.slot() * V.S_SLOT),
                        _p(vtcm + V.K + rk.slot() * V.K_SLOT),
                        wq,
                        _BS,
                        _D,
                        N,
                    )
                rs.publish()
                rk.free()
            _wait_all(hs, nh)
            rr.publish()
        rw.free()


@inline(.always)
def _widen_half[key_dtype: DType = .int8](v: I32x32, half: Int) -> F16x64:
    """64 of a vector's 128 codes as fp16, exact:
    int8 times 2^-7, E4M3 times 2^-8."""
    comptime if key_dtype == .float8_e4m3fn:
        return bitcast[DType.float16, 64](_e4m3_half(v, half))
    else:
        var hh = _vunpackb(v)
        var h = (
            hh.slice[32, offset=0]() if half == 0 else hh.slice[32, offset=32]()
        )
        return _vmpy_hf_hf(
            bitcast[DType.float16, 64](_vcvt_hf_h(h)), F16x64(_CODE_ENTRY)
        )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _codes_cvt[
    key_dtype: DType = .int8
](klhs: Int, raw: Int, valid: Int, lane: Int):
    """This lane's pool pairs of a page as LHS croutons [32, 128] (the
    `k_cvt` layout); pools at or past `valid` are zero."""
    comptime KB = _D // 32
    for p in range(lane, _BS // 2, _LANES):
        var pv = (p % 16) * 128
        var r0 = _p(raw + 2 * p * _D)
        var ok0 = 2 * p < valid
        var ok1 = 2 * p + 1 < valid
        var v0 = I32x32(0)
        var v1 = I32x32(0)
        if ok0:
            v0 = bitcast[DType.int32, 32](
                r0.unsafe_load[width=128, alignment=128]()
            )
        if ok1:
            v1 = bitcast[DType.int32, 32](
                r0.unsafe_offset(_D).unsafe_load[width=128, alignment=128]()
            )
        comptime for c in range(_D // 64):
            var x = bitcast[DType.int32, 32](_widen_half[key_dtype](v0, c))
            var y = bitcast[DType.int32, 32](_widen_half[key_dtype](v1, c))
            var pr = _vshuff(y, x, Int32(-2))
            _p(klhs + (2 * c) * CR * 2 + pv).unsafe_store[alignment=128](
                bitcast[DType.uint8, 128](pr.slice[32, offset=0]())
            )
            _p(klhs + (2 * c + 1) * CR * 2 + pv).unsafe_store[alignment=128](
                bitcast[DType.uint8, 128](pr.slice[32, offset=32]())
            )


@inline(.always)
def _page_scales[
    kpool: Int = _KP, key_dtype: DType = .int8
](dst: Int, raw_scales: Int, valid: Int):
    """A key block's 32 scales times the codes' exit factor (2^7, or 2^16
    for E4M3) as one fp32 vector at `dst`; the scale of key `j` is its first
    row's, `raw_scales[kpool j]`."""
    var src = F16Ptr(unsafe_from_address=raw_scales)
    var out = F32Ptr(unsafe_from_address=dst)
    for j in range(_BS):
        var s = Float32(0)
        if j < valid:
            comptime if key_dtype == .float8_e4m3fn:
                # SAFETY: `_k_issue` copied `kpool` fp32 scales here
                # for each of the block's `valid` keys.
                s = (
                    F32Ptr(unsafe_from_address=raw_scales).unsafe_load(
                        j * kpool
                    )
                    * _CODE_EXIT_E4M3
                )
            else:
                s = Float32(src.unsafe_load(j * kpool)) * _CODE_EXIT
        out.unsafe_store(j, s)


@inline(.always)
def _comb[E: Int](x: F32x32, y: F32x32) -> F32x32:
    """One level of the head-sum tree: interleaves `x` and `y` in `E`-byte
    elements and adds the halves, so lane `l` keeps `x`'s or `y`'s partial
    sums by `l`'s bit for this level."""
    var pr = _vshuff(
        bitcast[DType.int32, 32](y), bitcast[DType.int32, 32](x), Int32(-E)
    )
    return bitcast[DType.float32, 32](pr.slice[32, offset=0]()) + bitcast[
        DType.float32, 32
    ](pr.slice[32, offset=32]())


@inline(.always)
def _pair(cr: Int, j: Int, w: F32x32) -> F32x32:
    """Crouton vector `j` (pools 2j, 2j + 1 over the 32 heads, lane pair
    interleaved) relu'd, weighted by `w` and combined into one vector."""
    var v = bitcast[DType.float16, 64](
        _p(cr + j * 128).unsafe_load[width=128, alignment=128]()
    )
    v = _hmax_f16(v, F16x64(0))
    var d = v.deinterleave()
    return _comb[4](_f16_to_f32(d[0]) * w, _f16_to_f32(d[1]) * w)


@inline(.always)
def _head_sum(cr: Int, w: F32x32) -> F32x32:
    """Lane `p`: `sum_h w[h] * relu(S[p, h])` for one query's crouton; the
    tree's pairing leaves pool `p` in lane `p`."""
    var u = StaticTuple[F32x32, 4](fill=F32x32(0))
    comptime for q in range(4):
        var t0 = _comb[8](_pair(cr, 4 * q, w), _pair(cr, 4 * q + 1, w))
        var t1 = _comb[8](_pair(cr, 4 * q + 2, w), _pair(cr, 4 * q + 3, w))
        u[q] = _comb[16](t0, t1)
    return _comb[64](_comb[32](u[0], u[1]), _comb[32](u[2], u[3]))


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _emit_scores[
    N: Int, kpool: Int = _KP, ratio: Int = 1
](
    a: _ScArgs,
    ln: Int,
    sp: Int,
    sc: Int,
    blk: Int,
    t0: Int,
    vis0: Int,
    nq: Int,
    lane: Int,
):
    """One key block's scores for this lane's queries: query `g` of the unit
    is row `t0 + g`, sees `(vis0 + g) // (kpool * ratio)` keys, and only
    those are written."""
    comptime NQ = N // _H
    var score = F32Ptr(unsafe_from_address=a.score)
    var stg = F32Ptr(unsafe_from_address=ln + _ScVtcm[N].LN_STG)
    var scv = F32Ptr(unsafe_from_address=sc).unsafe_load[
        width=32, alignment=128
    ]()
    var p0 = blk * _BS
    var i = 0
    for g in range(lane, NQ, _LANES):
        if g < nq:
            var nk = (vis0 + g) // (kpool * ratio)
            if p0 < nk:
                var w = F32Ptr(unsafe_from_address=ln + i * 128).unsafe_load[
                    width=32, alignment=128
                ]()
                var out = _head_sum(sp + g * CR * 2, w) * scv
                stg.unsafe_store[alignment=128](out)
                var row = score.unsafe_offset((t0 + g) * a.mnp + p0)
                for p in range(min(_BS, nk - p0)):
                    row.unsafe_store(
                        p, stg.unsafe_offset(p).unsafe_load[volatile=True]()
                    )
        i += 1


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _scorer_lanes[
    N: Int, kpool: Int = _KP, ratio: Int = 1, key_dtype: DType = .int8
](a: _ScArgs, vtcm: Int, sync: Int, lane: Int, core: Int, ncores: Int):
    """A lane: per unit, its share of Wq and of each key block's crouton
    widening, then its queries' scores of each block.
    E4M3 keys come with E4M3 queries, int8 keys with fp16 ones."""
    comptime V = _ScVtcm[N, key_dtype]
    comptime NQ = N // _H
    comptime E4M3 = key_dtype == .float8_e4m3fn
    comptime QDT = KDT_E4M3 if E4M3 else KDT_F16
    comptime QB = msa_esz(QDT)
    var rw = _Ring[2, _LANES, 1](sync, _RW_LINE)
    var rk = _Ring[_NK, _LANES, 1](sync, _RK_LINE)
    var rs = _Ring[2, 1, _LANES](sync, _RS_LINE)
    var rr = _Ring[_NR, 1, _LANES](sync, _RR_LINE)
    var ln = vtcm + V.LN + lane * V.LN_SLOT
    var qs = F32Ptr(unsafe_from_address=a.qs)
    for it in range(_units(a.q_tiles * a.batch * a.nch, core, ncores)):
        var u = _unit[N, kpool, ratio](a, it * ncores + core)
        var cs = u[6]
        var ce = u[7]
        var T = ce - cs
        if u[0] == 0 or T <= 0:
            continue
        var i0 = u[2]
        var u0 = u[3]
        var nq = u[4]
        var pl = u[5]
        var kend = u[8]
        rw.wait_free()
        # An unscaled E4M3 query against a scaled key reaches 100352,
        # past fp16's range.
        q_cvt[QDT, _H, _D, N, not E4M3](
            _p(vtcm + V.WQ + rw.slot() * V.WQ_SLOT),
            _p(a.q + (i0 + u0) * _H * _D * QB),
            nq * _H,
            lane,
            _LANES,
        )
        rw.publish()
        var i = 0
        for g in range(lane, NQ, _LANES):
            if g < nq:
                var wdst = F32Ptr(unsafe_from_address=ln + i * 128)
                for h in range(_H):
                    wdst.unsafe_store(h, qs.unsafe_load((i0 + u0 + g) * _H + h))
            i += 1
        for gi in range(ceildiv(T, _KL)):
            var blk0 = cs + gi * _KL
            rr.wait_filled()
            var raw = vtcm + V.RAW + rr.slot() * V.RAW_SLOT
            for c in range(_KL):
                var blk = blk0 + c
                rk.wait_free()
                if blk < ce:
                    var valid = min(_BS, kend - blk * _BS)
                    _codes_cvt[key_dtype](
                        vtcm + V.K + rk.slot() * V.K_SLOT,
                        raw + c * _CODE_BYTES,
                        valid,
                        lane,
                    )
                    _page_scales[kpool, key_dtype](
                        ln + V.LN_SC + c * 128,
                        raw + _KL * _CODE_BYTES + c * V.SC_BYTES,
                        valid,
                    )
                rk.publish()
            rr.free()
            for c in range(_KL):
                var blk = blk0 + c
                rs.wait_filled()
                if blk < ce:
                    _emit_scores[N, kpool, ratio](
                        a,
                        ln,
                        vtcm + V.S + rs.slot() * V.S_SLOT,
                        ln + V.LN_SC + c * 128,
                        blk,
                        i0 + u0,
                        pl + u0 + 1,
                        nq,
                        lane,
                    )
                rs.free()
        # The matrix thread loads one group past the last.
        rr.wait_filled()
        rr.free()


@inline(.never)
def _scorer_kernel[
    N: Int,
    kpool: Int = _KP,
    ratio: Int = 1,
    key_dtype: DType = .int8,
    S: _ScalePages = _KeyPages,
](a: _ScArgs, ncores: Int, scales: S = _KeyPages()):
    """The scorer's device body. Thread 0 zeroes the ring counters (they
    persist across launches) before the core's threads meet."""
    comptime assert key_dtype == .int8 or (
        key_dtype == .float8_e4m3fn and kpool == _KP
    ), "keys are int8 codes, or E4M3 codes of pools of 4"
    comptime assert _ScVtcm[N, key_dtype].BYTES <= DRAGONFLY_VTCM_BYTES - (
        256 << 10
    ), "the scorer's VTCM fits"
    var sync = _sync_lines()
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    # A layer kernel launches more threads than the barrier counts; the
    # others skip the scorer.
    if core >= ncores or (_SCORER_THREAD_MASK >> tid) & 1 == 0:
        return
    if tid == 0:
        for i in range(_RING_LINES):
            Atomic[UInt32].store(_ctr(sync + i * _LINE), 0)
        _syncht()
    sync_threads[_SCORER_THREAD_MASK](UInt32(tid))
    var vtcm = Int(qshim_get_base_vtcm_addr())
    if tid == Int(hmx_thread_id()):
        _scorer_matrix[N, kpool, ratio, key_dtype](
            a, vtcm, sync, tid, core, ncores, scales
        )
    elif tid < _LANES:
        _scorer_lanes[N, kpool, ratio, key_dtype](
            a, vtcm, sync, tid, core, ncores
        )


# ===----------------------------------------------------------------------=== #
# Select and expand
# ===----------------------------------------------------------------------=== #


def _phys_bytes[R: SelectionRows]() -> Int:
    """VTCM a select lane takes beyond its scratch to write physical rows: a
    page-table row and a gather's landing vector."""
    return GLM53_INDEX_LUT_ROW_BYTES + 128 if R.physical else 0


@always_inline
def physical_row[
    R: SelectionRows
](lane: Int, rows: R, b: Int, visible: Int, sel: I32Ptr, count: Int, lut: Int):
    """`physical_rows` on a VTCM row of request `b`, which sees `visible`
    keys: the lane copies the page-table entries of those keys' pages (at
    most the row's) to VTCM at `lut` (`GLM53_INDEX_LUT_ROW_BYTES` and a
    vector after it, the gather's landing) and waits, then rewrites the
    row."""
    var pages = min(ceildiv(visible, GLM53_MLA_PAGE), rows.table_pages())
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            UInt32(lane),
            rows.page_table(b).unsafe_bitcast[UInt8](),
            pages * 4,
            UPtr(unsafe_from_address=lut),
            UInt32(0),
        )
    )
    physical_rows(
        sel,
        count,
        I32Ptr(unsafe_from_address=lut),
        pages,
        rows.blocks(),
        lut + GLM53_INDEX_LUT_ROW_BYTES,
    )


@always_inline
def _put_row(lane: Int, dst: I32Ptr, row: I32Ptr, count: Int):
    """Copies a VTCM row of `count` words to `dst` and waits for it."""
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            UInt32(lane),
            row.unsafe_bitcast[UInt8](),
            count * 4,
            dst.unsafe_bitcast[UInt8](),
            UInt32(0),
        )
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _select_rows[
    MAXC: Int,
    kpool: Int = _KP,
    R: SelectionRows = TokenPositions,
    ratio: Int = 1,
    topk: Int = 0,
](
    score: Int,
    pool_ids: Int,
    merge: Int,
    iro: Int,
    cl: Int,
    batch: Int,
    total_q: Int,
    mnp: Int,
    merge_stride: Int,
    lane: Int,
    core: Int,
    ncores: Int,
    rows: R,
):
    """Each row's top `TOPK = GLM53_INDEX_TOPK // kpool` keys (pools, or
    tokens at `kpool` 1) by score, ties to the smaller key. A row of at most
    `TOPK` candidates takes them all in key order; one past `MAXC` leaves
    each chunk's winners (scores, then key ids) in its merge row for
    `_merge_rows`. `rows` says what a kept key is written as: its position,
    or at `kpool` 1 its physical MLA cache row. At `kpool` 1 with positions
    (`TokenPositions`) the keys close `ratio` tokens each: a row sees
    `visible // ratio` of them, keeps `topk`, and writes each kept key as its
    closing token's position (`closing_rows`)."""
    comptime SEL = msa_sel_bytes(MAXC)
    comptime TOPK = topk if topk > 0 else GLM53_INDEX_TOPK // kpool
    comptime TMP = max(4096, TOPK * 4)
    comptime STAGED = kpool == 1
    comptime assert (
        STAGED or not R.physical
    ), "a pool select writes positions, not physical rows"
    comptime assert (
        4096 + _LANES * (SEL + TMP + _phys_bytes[R]()) <= DRAGONFLY_VTCM_BYTES
    ), "the select's VTCM fits"
    var base = Int(qshim_get_base_vtcm_addr()) + 4096
    var cand = _p(base + lane * SEL)
    var tmp = I32Ptr(unsafe_from_address=base + _LANES * SEL + lane * TMP)
    var iro_p = U32Ptr(unsafe_from_address=iro)
    var cl_p = U32Ptr(unsafe_from_address=cl)
    var sc = F32Ptr(unsafe_from_address=score)
    for it in range(_units(ceildiv(total_q, _LANES), core, ncores)):
        var t = (it * ncores + core) * _LANES + lane
        if t >= total_q:
            continue
        var b = _owner(iro_p, batch, t)
        var n = (
            Int(cl_p.unsafe_load(b)) + t - Int(iro_p.unsafe_load(b)) + 1
        ) // (kpool * ratio)
        var out = I32Ptr(unsafe_from_address=pool_ids + t * TOPK * 4)
        var sr = sc.unsafe_offset(t * mnp)
        comptime if STAGED:
            # The row is built in VTCM, `tmp`, and copied out.
            if n <= TOPK:
                comptime if R.physical:
                    short_physical_rows[TOPK // 32](
                        tmp,
                        n,
                        rows.page_table(b),
                        rows.table_pages(),
                        rows.blocks(),
                    )
                else:
                    short_closing_rows[ratio, TOPK // 32](tmp, n)
                _put_row(lane, out, tmp, TOPK)
                continue
            if n <= MAXC:
                _ = select_row[SEL_TOPK, MAXC](
                    cand, sr.unsafe_bitcast[Int32](), tmp, n, TOPK
                )
                comptime if R.physical:
                    physical_row(
                        lane,
                        rows,
                        b,
                        n,
                        tmp,
                        TOPK,
                        base + _LANES * (SEL + TMP) + lane * _phys_bytes[R](),
                    )
                else:
                    closing_rows[ratio](tmp, TOPK)
                _put_row(lane, out, tmp, TOPK)
                continue
        if n <= TOPK:
            for j in range(TOPK):
                out.unsafe_store(j, Int32(j) if j < n else Int32(-1))
        elif n <= MAXC:
            _ = select_row[SEL_TOPK, MAXC](
                cand, sr.unsafe_bitcast[Int32](), out, n, TOPK
            )
        else:
            var nch = ceildiv(n, MAXC)
            var ms = F32Ptr(unsafe_from_address=merge + t * merge_stride * 4)
            var mi = I32Ptr(
                unsafe_from_address=merge
                + t * merge_stride * 4
                + nch * TOPK * 4
            )
            for c in range(nch):
                var nc = min(MAXC, n - c * MAXC)
                _ = select_row[SEL_TOPK, MAXC](
                    cand,
                    sr.unsafe_offset(c * MAXC).unsafe_bitcast[Int32](),
                    tmp,
                    nc,
                    TOPK,
                )
                var cs = ms
                var ci = mi
                comptime if STAGED:
                    # Each group of `MAXC // TOPK` chunks is its own block,
                    # its scores then its ids, which `_merge_rows` ranks
                    # alone past one group (the one block of a shorter row).
                    comptime G = MAXC // TOPK
                    var g = c // G
                    var ng = min(G, nch - g * G)
                    var block = (
                        merge + t * merge_stride * 4 + 2 * g * G * TOPK * 4
                    )
                    cs = F32Ptr(unsafe_from_address=block - g * G * TOPK * 4)
                    ci = I32Ptr(
                        unsafe_from_address=block + (ng - g * G) * TOPK * 4
                    )
                for j in range(TOPK):
                    var id = Int(tmp.unsafe_load(j))
                    var at = c * TOPK + j
                    if id >= 0:
                        cs.unsafe_store(at, sr.unsafe_load(c * MAXC + id))
                        ci.unsafe_store(at, Int32(c * MAXC + id))
                    else:
                        cs.unsafe_store(at, Float32.min)
                        ci.unsafe_store(at, Int32(-1))


def _select_kernel[
    MAXC: Int,
    kpool: Int = _KP,
    R: SelectionRows = TokenPositions,
    ratio: Int = 1,
    topk: Int = 0,
](
    score: Int,
    pool_ids: Int,
    merge: Int,
    iro: Int,
    cl: Int,
    batch: Int,
    total_q: Int,
    mnp: Int,
    merge_stride: Int,
    ncores: Int,
    rows: R,
):
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    if core >= ncores or tid >= _LANES or tid == Int(hmx_thread_id()):
        return
    _select_rows[MAXC, kpool, R, ratio, topk](
        score,
        pool_ids,
        merge,
        iro,
        cl,
        batch,
        total_q,
        mnp,
        merge_stride,
        tid,
        core,
        ncores,
        rows,
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _merge_rows[
    MAXC: Int,
    kpool: Int = _KP,
    R: SelectionRows = TokenPositions,
    ratio: Int = 1,
    topk: Int = 0,
](
    pool_ids: Int,
    merge: Int,
    iro: Int,
    cl: Int,
    batch: Int,
    total_q: Int,
    merge_stride: Int,
    lane: Int,
    core: Int,
    ncores: Int,
    rows: R,
):
    """The top `GLM53_INDEX_TOPK // kpool` of each long row's chunk
    winners, in (chunk, rank) order, so ties still go to the smaller key;
    written as `_select_rows` writes them. At `kpool` 1 a row of more than
    `MAXC // TOPK` chunks (past 524,288 tokens) first takes each group's top
    `TOPK` with their scores, then the top `TOPK` of those in (group, rank)
    order. `ratio` and `topk` as for `_select_rows`."""
    comptime SEL = msa_sel_bytes(MAXC)
    comptime TOPK = topk if topk > 0 else GLM53_INDEX_TOPK // kpool
    comptime TMP = max(4096, TOPK * 4)
    var cand = _p(Int(qshim_get_base_vtcm_addr()) + 4096 + lane * SEL)
    var iro_p = U32Ptr(unsafe_from_address=iro)
    var cl_p = U32Ptr(unsafe_from_address=cl)
    for it in range(_units(ceildiv(total_q, _LANES), core, ncores)):
        var t = (it * ncores + core) * _LANES + lane
        if t >= total_q:
            continue
        var b = _owner(iro_p, batch, t)
        var n = (
            Int(cl_p.unsafe_load(b)) + t - Int(iro_p.unsafe_load(b)) + 1
        ) // (kpool * ratio)
        if n <= MAXC:
            continue
        comptime if kpool == 1:
            # `_select_rows`' row scratch, free in this launch.
            var tmp = I32Ptr(
                unsafe_from_address=Int(qshim_get_base_vtcm_addr())
                + 4096
                + _LANES * SEL
                + lane * TMP
            )
            var row = merge + t * merge_stride * 4
            var nch = ceildiv(n, MAXC)
            var cands = nch * TOPK
            comptime G = MAXC // TOPK
            if nch > G:
                var groups = ceildiv(nch, G)
                var top = row + 2 * nch * TOPK * 4
                var ts = F32Ptr(unsafe_from_address=top)
                var ti = I32Ptr(unsafe_from_address=top + groups * TOPK * 4)
                for g in range(groups):
                    var ng = min(G, nch - g * G)
                    var block = row + 2 * g * G * TOPK * 4
                    # Ranked by score alone, so `tmp` names candidates of the
                    # block, whose scores and ids go up a level.
                    _ = select_row[SEL_TOPK, MAXC](
                        cand,
                        I32Ptr(unsafe_from_address=block),
                        tmp,
                        ng * TOPK,
                        TOPK,
                    )
                    var bs = F32Ptr(unsafe_from_address=block)
                    var bi = I32Ptr(unsafe_from_address=block + ng * TOPK * 4)
                    for j in range(TOPK):
                        var at = Int(tmp.unsafe_load(j))
                        if at >= 0:
                            ts.unsafe_store(g * TOPK + j, bs.unsafe_load(at))
                            ti.unsafe_store(g * TOPK + j, bi.unsafe_load(at))
                        else:
                            ts.unsafe_store(g * TOPK + j, Float32.min)
                            ti.unsafe_store(g * TOPK + j, Int32(-1))
                row = top
                cands = groups * TOPK
            _ = select_row[SEL_MERGE, MAXC](
                cand,
                I32Ptr(unsafe_from_address=row),
                tmp,
                cands,
                TOPK,
            )
            comptime if R.physical:
                physical_row(
                    lane,
                    rows,
                    b,
                    n,
                    tmp,
                    TOPK,
                    Int(qshim_get_base_vtcm_addr())
                    + 4096
                    + _LANES * (SEL + TMP)
                    + lane * _phys_bytes[R](),
                )
            else:
                closing_rows[ratio](tmp, TOPK)
            _put_row(
                lane,
                I32Ptr(unsafe_from_address=pool_ids + t * TOPK * 4),
                tmp,
                TOPK,
            )
            continue
        _ = select_row[SEL_MERGE, MAXC](
            cand,
            I32Ptr(unsafe_from_address=merge + t * merge_stride * 4),
            I32Ptr(unsafe_from_address=pool_ids + t * TOPK * 4),
            ceildiv(n, MAXC) * TOPK,
            TOPK,
        )


def _merge_kernel[
    MAXC: Int,
    kpool: Int = _KP,
    R: SelectionRows = TokenPositions,
    ratio: Int = 1,
    topk: Int = 0,
](
    pool_ids: Int,
    merge: Int,
    iro: Int,
    cl: Int,
    batch: Int,
    total_q: Int,
    merge_stride: Int,
    ncores: Int,
    rows: R,
):
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    if core >= ncores or tid >= _LANES or tid == Int(hmx_thread_id()):
        return
    _merge_rows[MAXC, kpool, R, ratio, topk](
        pool_ids,
        merge,
        iro,
        cl,
        batch,
        total_q,
        merge_stride,
        tid,
        core,
        ncores,
        rows,
    )


def _expand_kernel(
    selection: I32Ptr,
    pool_ids: I32Ptr,
    iro: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    num_cores: Int,
):
    """`kpool_expand_topk_kernel`: the row's valid pools in their order,
    each as its 4 positions, then the `visible % 4` tail positions, then
    -1."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var workers = num_cores * NUM_COMPUTE_THREADS
    for t in range(worker, total_q, workers):
        var b = _owner(iro, batch, t)
        var visible = (
            Int(cache_lengths.unsafe_load(b)) + t - Int(iro.unsafe_load(b)) + 1
        )
        var tail_count = visible % _KP
        var tail_start = visible - tail_count
        var row = selection.unsafe_offset(t * GLM53_INDEX_SELECTION_WIDTH)
        var col = 0
        for j in range(_TOPK):
            var pid = Int(pool_ids.unsafe_load(t * _TOPK + j))
            if pid >= 0:
                comptime for m in range(_KP):
                    row.unsafe_store(col + m, Int32(pid * _KP + m))
                col += _KP
        for i in range(tail_count):
            row.unsafe_store(col + i, Int32(tail_start + i))
        col += tail_count
        for c in range(col, GLM53_INDEX_SELECTION_WIDTH):
            row.unsafe_store(c, Int32(-1))


# ===----------------------------------------------------------------------=== #
# Host launches
# ===----------------------------------------------------------------------=== #


def glm53_kpool_compress(
    ctx: DeviceContext,
    pooled: F16Ptr,
    k: F16Ptr,
    gate: F16Ptr,
    ape: F32Ptr,
    input_row_offsets: U32Ptr,
    pool_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the pool compression (`attention.mla.kpool.compress` semantics).
    """
    if batch == 0:
        return
    var f = ctx.compile_function[_kpool_compress_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        pooled,
        k,
        gate,
        ape,
        input_row_offsets,
        pool_row_offsets,
        cache_lengths,
        batch,
        num_cores,
    )


def glm53_kpool_ring_close(
    ctx: DeviceContext,
    pooled: F16Ptr,
    closed_pool: I32Ptr,
    tail: F16Ptr,
    k: F16Ptr,
    gate: F16Ptr,
    ape: F32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    slot_idx: U32Ptr,
    batch: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the pending-pool close (`attention.mla.kpool.ring_close`)."""
    if batch == 0:
        return
    var f = ctx.compile_function[_kpool_ring_close_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        pooled,
        closed_pool,
        tail,
        k,
        gate,
        ape,
        input_row_offsets,
        cache_lengths,
        slot_idx,
        batch,
        num_cores,
    )


def glm53_kpool_seed_tail(
    ctx: DeviceContext,
    tail: MutPointer[Float16, _],
    k: ImmPointer[Float16, _],
    gate: ImmPointer[Float16, _],
    input_row_offsets: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    slot_idx: ImmPointer[UInt32, _],
    batch: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the tail seed (`attention.mla.kpool.seed_tail`).

    Safety:
        Nothing checks these, so the caller has to ensure them:

        - Every buffer stays alive until the launch completes.
        - There are `batch` cache lengths and `batch` ring slots,
          and each slot is one of `tail` and in use by one sequence only.
        - There are `batch + 1` row offsets, which never decrease,
          and none is past the rows of `k` or `gate`.
          The last one can be less than the rows, and the rest is not read.
        - `k`, `gate`, and `tail` are packed.
    """
    if batch == 0:
        return
    var f = ctx.compile_function[_kpool_seed_tail_kernel]()
    # SAFETY: the casts only drop the origins, and the docstring makes the
    # lifetimes the duty of the caller.
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        tail.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        k.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        gate.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        input_row_offsets.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        cache_lengths.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        slot_idx.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        batch,
        num_cores,
    )


def glm53_store_pooled(
    ctx: DeviceContext,
    pooled: F16Ptr,
    row_offsets: U32Ptr,
    first_pool: I32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the int8 quantize-and-store of pooled keys into the paged
    index cache `[pages, 1, num_layers, 128, 1, 32]` int8 and its scales
    `[pages, 1, num_layers, 128, 1, 1]` fp16."""
    if batch == 0:
        return
    var f = ctx.compile_function[_store_pooled_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        pooled,
        row_offsets,
        first_pool,
        k_blocks,
        k_scales,
        lut,
        batch,
        max_pages,
        num_layers * GLM53_INDEX_PAGE * GLM53_INDEX_ROW,
        layer_idx * GLM53_INDEX_PAGE * GLM53_INDEX_ROW,
        num_layers * GLM53_INDEX_PAGE * 2,
        layer_idx * GLM53_INDEX_PAGE * 2,
        num_cores,
    )


def glm53_index_rope_store[
    rope_dim: Int = GLM53_INDEX_ROPE_DIM
](
    ctx: DeviceContext,
    q: F16Ptr,
    k: F16Ptr,
    freqs: F16Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    k_blocks: I8Ptr,
    k_scales: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    total_tokens: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the token-level indexer's key store (`kpool` 1): RoPE at
    position `cache_lengths[b] + i` on the leading `GLM53_INDEX_ROPE_DIM`
    channels of each new token's key `k [T, 128]` and of each head of its
    query `q [T, 32, 128]` (in place), then the key quantized to int8
    (MXINT8, block 128) into the paged index-K cache `[pages, 1, num_layers,
    128, 1, 128]` int8 with its scale in `[pages, 1, num_layers, 128, 1, 1]`
    fp16, one row a token. `freqs` is `[positions, rope_dim]` fp16,
    interleaved cos/sin pairs. With `rope_dim` 0 (Mistral Large 4's NoPE
    layers, `dsa.match_nope`) nothing rotates and `q` and `freqs` are not
    read. Scoring reads the keys after this launch, so a token sees its own
    key."""
    comptime assert (
        rope_dim == 0 or rope_dim == GLM53_INDEX_ROPE_DIM
    ), "glm53 indexer: the rope tail is 64 channels or none"
    if total_tokens == 0:
        return
    var f = ctx.compile_function[_store_tokens_kernel[rope_dim]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        q,
        k,
        freqs,
        input_row_offsets,
        cache_lengths,
        k_blocks,
        k_scales,
        lut,
        batch,
        max_pages,
        num_layers * GLM53_INDEX_PAGE * _D,
        layer_idx * GLM53_INDEX_PAGE * _D,
        num_layers * GLM53_INDEX_PAGE * 2,
        layer_idx * GLM53_INDEX_PAGE * 2,
        num_cores,
    )


def glm53_index_scores[
    N: Int, kpool: Int = _KP, ratio: Int = 1
](
    ctx: DeviceContext,
    score: F32Ptr,
    mnp: Int,
    q: F16Ptr,
    qs: F32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    lut: U32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    max_seqlen_q: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    max_pools: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the scorer at unit width `N` (folded query x head rows):
    `score[t, p]` for each query and each key (pool of `kpool` tokens) it
    sees, `max_pools` the most keys a row sees. Each request's key blocks
    split into chunks so that every core has about three units.

    The tensors travel as pointer captures, which the launch rewrites to
    device addresses (`msa_indexer.mojo`'s `_scorer_launch`)."""
    comptime NQ = N // _H
    var q_tiles = ceildiv(max_seqlen_q, NQ)
    var nch = max(
        1,
        min(
            max(1, ceildiv(max_pools, _BS)),
            ceildiv(3 * num_cores, q_tiles * batch),
        ),
    )
    comptime ROW = _D // kpool
    var page_stride = num_layers * GLM53_INDEX_PAGE * ROW
    var layer_offset = layer_idx * GLM53_INDEX_PAGE * ROW
    var scale_page_stride = num_layers * GLM53_INDEX_PAGE * 2
    var scale_layer_offset = layer_idx * GLM53_INDEX_PAGE * 2
    var cores = num_cores

    @__allow_legacy_any_origin_fields
    def kernel() {
        var score,
        var q,
        var qs,
        var k_blocks,
        var k_scales,
        var lut,
        var input_row_offsets,
        var cache_lengths,
        var batch,
        var max_pages,
        var page_stride,
        var layer_offset,
        var scale_page_stride,
        var scale_layer_offset,
        var mnp,
        var nch,
        var q_tiles,
        var cores,
    }:
        _scorer_kernel[N, kpool, ratio](
            _ScArgs(
                Int(q),
                Int(qs),
                Int(k_blocks),
                Int(k_scales),
                Int(lut),
                Int(input_row_offsets),
                Int(cache_lengths),
                Int(score),
                batch,
                max_pages,
                page_stride,
                layer_offset,
                scale_page_stride,
                scale_layer_offset,
                mnp,
                nch,
                q_tiles,
            ),
            cores,
        )

    var func = ctx.compile_closure[type_of(kernel)]()
    # A closure launch takes its threads from `thread_mask` (default: all);
    # `block_dim` is only logical.
    ctx.enqueue_closure(
        func,
        kernel,
        grid_dim=Dim(cores),
        block_dim=Dim(_SCORER_THREAD_MASK),
        thread_mask=_SCORER_THREAD_MASK,
    )


def glm53_scorer_units(
    N: Int, max_seqlen_q: Int, max_pools: Int, batch: Int, num_cores: Int
) -> Tuple[Int, Int]:
    """`(nch, q_tiles)` the scorer's launch at unit width `N` uses: the chunks
    each request's pages split into and the query tiles of the longest row
    run (`glm53_index_scores`)."""
    var q_tiles = ceildiv(max_seqlen_q, N // _H)
    var nch = max(
        1,
        min(
            max(1, ceildiv(max_pools, _BS)),
            ceildiv(3 * num_cores, q_tiles * batch),
        ),
    )
    return Tuple[Int, Int](nch, q_tiles)


def glm53_index_scores_fp8[
    N: Int
](
    ctx: DeviceContext,
    score: F32Ptr,
    mnp: Int,
    q: UPtr,
    qs: F32Ptr,
    k_blocks: UPtr,
    k_scales: F32Ptr,
    index_lut: U32Ptr,
    scales_lut: U32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    max_seqlen_q: Int,
    max_pages: Int,
    scales_max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    max_pools: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches `glm53_index_scores` over E4M3 queries and pooled E4M3 keys.

    The keys' fp32 scales have a page table of their own,
    `scales_lut [batch, scales_max_pages]`.
    The int8 launch carries one page table, so this is a separate launch."""
    var units = glm53_scorer_units(N, max_seqlen_q, max_pools, batch, num_cores)
    var nch = units[0]
    var q_tiles = units[1]
    comptime SB = GLM53_INDEX_PAGE * _scale_bytes(DType.float8_e4m3fn)
    var page_stride = num_layers * GLM53_INDEX_PAGE * GLM53_INDEX_ROW
    var layer_offset = layer_idx * GLM53_INDEX_PAGE * GLM53_INDEX_ROW
    var scale_page_stride = num_layers * SB
    var scale_layer_offset = layer_idx * SB
    var cores = num_cores

    @__allow_legacy_any_origin_fields
    def kernel() {
        var score,
        var q,
        var qs,
        var k_blocks,
        var k_scales,
        var index_lut,
        var scales_lut,
        var input_row_offsets,
        var cache_lengths,
        var batch,
        var max_pages,
        var scales_max_pages,
        var page_stride,
        var layer_offset,
        var scale_page_stride,
        var scale_layer_offset,
        var mnp,
        var nch,
        var q_tiles,
        var cores,
    }:
        _scorer_kernel[N, key_dtype=DType.float8_e4m3fn](
            _ScArgs(
                Int(q),
                Int(qs),
                Int(k_blocks),
                Int(k_scales),
                Int(index_lut),
                Int(input_row_offsets),
                Int(cache_lengths),
                Int(score),
                batch,
                max_pages,
                page_stride,
                layer_offset,
                scale_page_stride,
                scale_layer_offset,
                mnp,
                nch,
                q_tiles,
            ),
            cores,
            _OwnPages(Int(scales_lut), scales_max_pages),
        )

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func,
        kernel,
        grid_dim=Dim(cores),
        block_dim=Dim(_SCORER_THREAD_MASK),
        thread_mask=_SCORER_THREAD_MASK,
    )


@inline(.never)
def glm53_index_scorer_body[
    N: Int, kpool: Int = _KP
](
    score: F32Ptr,
    mnp: Int,
    q: F16Ptr,
    qs: F32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    lut: U32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    nch: Int,
    q_tiles: Int,
    cores: Int,
):
    """`glm53_index_scores`'s kernel as a stage of a larger launch, which must
    run `_SCORER_THREAD_MASK`'s threads (`nch` and `q_tiles` from
    `glm53_scorer_units`)."""
    _scorer_kernel[N, kpool](
        _ScArgs(
            Int(q),
            Int(qs),
            Int(k_blocks),
            Int(k_scales),
            Int(lut),
            Int(input_row_offsets),
            Int(cache_lengths),
            Int(score),
            batch,
            max_pages,
            num_layers * GLM53_INDEX_PAGE * (_D // kpool),
            layer_idx * GLM53_INDEX_PAGE * (_D // kpool),
            num_layers * GLM53_INDEX_PAGE * 2,
            layer_idx * GLM53_INDEX_PAGE * 2,
            mnp,
            nch,
            q_tiles,
        ),
        cores,
    )


def glm53_index_select[
    MAXC: Int = GLM53_INDEX_SEL_MAXC, kpool: Int = _KP
](
    ctx: DeviceContext,
    pool_ids: I32Ptr,
    score: F32Ptr,
    mnp: Int,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    max_pools: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    mla_lut: U32Ptr = U32Ptr.unsafe_dangling(),
    mla_lut_stride: Int = 0,
    mla_blocks: Int = 0,
) raises:
    """Launches the top `GLM53_INDEX_TOPK // kpool` select over the score
    rows, then the merge of chunk winners when some row has more than `MAXC`
    keys. At `kpool` 1 the kept tokens are written as physical rows of the
    MLA cache of `mla_blocks` blocks whose page table is `mla_lut [batch,
    mla_lut_stride]` (`MlaCacheRows`)."""
    comptime TOPK = GLM53_INDEX_TOPK // kpool
    comptime if kpool == 1:
        if mla_lut_stride <= 0 or mla_blocks <= 0:
            raise Error(
                "glm53 indexer: the token select needs the MLA page table"
            )
    var merge_stride = 2 * ceildiv(max(max_pools, 1), MAXC) * TOPK
    comptime if kpool == 1:
        # The groups' winners past one merge group (`_merge_rows`).
        var nch = ceildiv(max(max_pools, 1), MAXC)
        if nch > MAXC // TOPK:
            merge_stride += 2 * ceildiv(nch, MAXC // TOPK) * TOPK
    var long_rows = max_pools > MAXC
    var merge_buf = ctx.enqueue_create_buffer[DType.int32](
        total_q * merge_stride if long_rows else 1
    )
    var merge = merge_buf.unsafe_ptr().as_unsafe_any_origin()
    var cores = num_cores
    comptime if kpool == 1:
        # The page table travels as a pointer capture, which the launch
        # rewrites to its device address.
        @__allow_legacy_any_origin_fields
        def select_rows() {
            var score,
            var pool_ids,
            var merge,
            var input_row_offsets,
            var cache_lengths,
            var batch,
            var total_q,
            var mnp,
            var merge_stride,
            var cores,
            var mla_lut,
            var mla_lut_stride,
            var mla_blocks,
        }:
            _select_kernel[MAXC, kpool](
                Int(score),
                Int(pool_ids),
                Int(merge),
                Int(input_row_offsets),
                Int(cache_lengths),
                batch,
                total_q,
                mnp,
                merge_stride,
                cores,
                MlaCacheRows(Int(mla_lut), mla_lut_stride, mla_blocks),
            )

        var fr = ctx.compile_closure[type_of(select_rows)]()
        ctx.enqueue_closure(
            fr, select_rows, grid_dim=Dim(cores), block_dim=Dim(NPU_ALL_THREADS)
        )
        if long_rows:

            @__allow_legacy_any_origin_fields
            def merge_rows() {
                var pool_ids,
                var merge,
                var input_row_offsets,
                var cache_lengths,
                var batch,
                var total_q,
                var merge_stride,
                var cores,
                var mla_lut,
                var mla_lut_stride,
                var mla_blocks,
            }:
                _merge_kernel[MAXC, kpool](
                    Int(pool_ids),
                    Int(merge),
                    Int(input_row_offsets),
                    Int(cache_lengths),
                    batch,
                    total_q,
                    merge_stride,
                    cores,
                    MlaCacheRows(Int(mla_lut), mla_lut_stride, mla_blocks),
                )

            var gr = ctx.compile_closure[type_of(merge_rows)]()
            ctx.enqueue_closure(
                gr,
                merge_rows,
                grid_dim=Dim(cores),
                block_dim=Dim(NPU_ALL_THREADS),
            )
        _ = merge_buf^
        return

    @__allow_legacy_any_origin_fields
    def select() {
        var score,
        var pool_ids,
        var merge,
        var input_row_offsets,
        var cache_lengths,
        var batch,
        var total_q,
        var mnp,
        var merge_stride,
        var cores,
    }:
        _select_kernel[MAXC, kpool](
            Int(score),
            Int(pool_ids),
            Int(merge),
            Int(input_row_offsets),
            Int(cache_lengths),
            batch,
            total_q,
            mnp,
            merge_stride,
            cores,
            TokenPositions(),
        )

    var f = ctx.compile_closure[type_of(select)]()
    ctx.enqueue_closure(
        f, select, grid_dim=Dim(cores), block_dim=Dim(NPU_ALL_THREADS)
    )
    if long_rows:

        @__allow_legacy_any_origin_fields
        def merge_k() {
            var pool_ids,
            var merge,
            var input_row_offsets,
            var cache_lengths,
            var batch,
            var total_q,
            var merge_stride,
            var cores,
        }:
            _merge_kernel[MAXC, kpool](
                Int(pool_ids),
                Int(merge),
                Int(input_row_offsets),
                Int(cache_lengths),
                batch,
                total_q,
                merge_stride,
                cores,
                TokenPositions(),
            )

        var g = ctx.compile_closure[type_of(merge_k)]()
        ctx.enqueue_closure(
            g, merge_k, grid_dim=Dim(cores), block_dim=Dim(NPU_ALL_THREADS)
        )
    _ = merge_buf^


def glm53_index_mnp(max_pools: Int) -> Int:
    """The score rows' stride for `max_pools` pools, in pools."""
    return max(32, ceildiv(max_pools, 32) * 32)


def glm53_index_score_topk[
    MAXC: Int = GLM53_INDEX_SEL_MAXC, kpool: Int = _KP
](
    ctx: DeviceContext,
    pool_ids: I32Ptr,
    q: F16Ptr,
    qs: F32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    lut: U32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_cache_length: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    score_rows: Optional[F32Ptr] = None,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    mla_lut: U32Ptr = U32Ptr.unsafe_dangling(),
    mla_lut_stride: Int = 0,
    mla_blocks: Int = 0,
) raises:
    """Scores and selects (`attention.mla.indexer.ragged.float8.paged` semantics
    under option D numerics) into `pool_ids [total_q, GLM53_INDEX_TOPK //
    kpool]`, -1-padded: pools of `kpool` tokens, or at `kpool` 1 the tokens
    (over the keys `rope_store` wrote) as their physical rows of the MLA
    cache of `mla_blocks` blocks with page table `mla_lut [batch,
    mla_lut_stride]` (`mla_fp8_index_top_k_physical`).

    The score rows are a per-call float32 `[total_q, glm53_index_mnp(...)]`
    scratch unless `score_rows` names one (a test reads it back). Raises
    past the context the merge covers: one level of `(MAXC // TOPK) * MAXC`
    keys at `kpool` 4 (2,097,152 tokens), two at `kpool` 1 up to
    `GLM53_INDEX_TOKEN_MAX_KEYS` (1,048,576 tokens)."""
    comptime TOPK = GLM53_INDEX_TOPK // kpool
    if total_q == 0:
        return
    var max_pools = (max_cache_length + max_seqlen_q) // kpool
    var chunks = ceildiv(max(max_pools, 1), MAXC)
    comptime if kpool == 1:
        if (
            max_pools > GLM53_INDEX_TOKEN_MAX_KEYS
            or ceildiv(chunks, MAXC // TOPK) * TOPK > MAXC
        ):
            raise Error(
                "glm53 indexer: a context of ",
                max_pools,
                " tokens is past ",
                GLM53_INDEX_TOKEN_MAX_KEYS,
            )
    else:
        if chunks * TOPK > MAXC:
            raise Error(
                "glm53 indexer: a context of ",
                max_pools * kpool,
                " tokens needs a second merge level",
            )
    var mnp = glm53_index_mnp(max_pools)
    var scratch = ctx.enqueue_create_buffer[DType.float32](
        1 if score_rows else total_q * mnp
    )
    var score = score_rows.or_else(scratch.unsafe_ptr().as_unsafe_any_origin())
    if max_pools > 0:
        if max_seqlen_q >= 16:
            glm53_index_scores[512, kpool](
                ctx,
                score,
                mnp,
                q,
                qs,
                k_blocks,
                k_scales,
                lut,
                input_row_offsets,
                cache_lengths,
                batch,
                max_seqlen_q,
                max_pages,
                num_layers,
                layer_idx,
                max_pools,
                num_cores,
            )
        else:
            glm53_index_scores[32, kpool](
                ctx,
                score,
                mnp,
                q,
                qs,
                k_blocks,
                k_scales,
                lut,
                input_row_offsets,
                cache_lengths,
                batch,
                max_seqlen_q,
                max_pages,
                num_layers,
                layer_idx,
                max_pools,
                num_cores,
            )
    glm53_index_select[MAXC, kpool](
        ctx,
        pool_ids,
        score,
        mnp,
        input_row_offsets,
        cache_lengths,
        batch,
        total_q,
        max_pools,
        num_cores,
        mla_lut,
        mla_lut_stride,
        mla_blocks,
    )
    _ = scratch^


def glm53_index_score_topk_fp8[
    MAXC: Int = GLM53_INDEX_SEL_MAXC
](
    ctx: DeviceContext,
    pool_ids: I32Ptr,
    q: UPtr,
    qs: F32Ptr,
    k_blocks: UPtr,
    k_scales: F32Ptr,
    index_lut: U32Ptr,
    scales_lut: U32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_cache_length: Int,
    max_pages: Int,
    scales_max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    score_rows: Optional[F32Ptr] = None,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """`glm53_index_score_topk` over E4M3 queries and pooled E4M3 keys.

    `q` is `[total_q, 32, 128]`,
    `k_blocks` is `[pages, 1, num_layers, 128, 1, 32]`,
    and `k_scales` is `[pages, 1, num_layers, 128, 1, 1]` fp32.
    Each cache has its own page table,
    `[batch, max_pages]` and `[batch, scales_max_pages]`.

    `max_seqlen_q` and `max_cache_length` may be upper bounds.
    When no row can see more pools than it keeps,
    nothing is scored unless `score_rows` asks for the scores."""
    if total_q == 0:
        return
    var max_pools = (max_cache_length + max_seqlen_q) // _KP
    if ceildiv(max(max_pools, 1), MAXC) * _TOPK > MAXC:
        raise Error(
            "glm53 indexer: a context of ",
            max_pools * _KP,
            " tokens needs a second merge level",
        )
    var mnp = glm53_index_mnp(max_pools)
    # The select reads no scores of a row that keeps all its pools.
    var scored = max_pools > (0 if score_rows else _TOPK)
    var scratch = ctx.enqueue_create_buffer[DType.float32](
        total_q * mnp if scored and not score_rows else 1
    )
    var score = score_rows.or_else(scratch.unsafe_ptr().as_unsafe_any_origin())
    if scored:
        if max_seqlen_q >= 16:
            glm53_index_scores_fp8[512](
                ctx,
                score,
                mnp,
                q,
                qs,
                k_blocks,
                k_scales,
                index_lut,
                scales_lut,
                input_row_offsets,
                cache_lengths,
                batch,
                max_seqlen_q,
                max_pages,
                scales_max_pages,
                num_layers,
                layer_idx,
                max_pools,
                num_cores,
            )
        else:
            glm53_index_scores_fp8[32](
                ctx,
                score,
                mnp,
                q,
                qs,
                k_blocks,
                k_scales,
                index_lut,
                scales_lut,
                input_row_offsets,
                cache_lengths,
                batch,
                max_seqlen_q,
                max_pages,
                scales_max_pages,
                num_layers,
                layer_idx,
                max_pools,
                num_cores,
            )
    glm53_index_select[MAXC](
        ctx,
        pool_ids,
        score,
        mnp,
        input_row_offsets,
        cache_lengths,
        batch,
        total_q,
        max_pools,
        num_cores,
    )
    _ = scratch^


def glm53_kpool_expand_topk(
    ctx: DeviceContext,
    selection: I32Ptr,
    pool_ids: I32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the expansion to `[total_q, 2051]` token positions
    (`attention.mla.kpool.expand_topk` with the tail always selected)."""
    if total_q == 0:
        return
    var f = ctx.compile_function[_expand_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        selection,
        pool_ids,
        input_row_offsets,
        cache_lengths,
        batch,
        total_q,
        num_cores,
    )


# ===----------------------------------------------------------------------=== #
# Graph ops
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _check_kg(
    name: StaticString,
    k: Some[Tensor],
    gate: Some[Tensor],
    input_row_offsets: Some[Tensor],
    cache_lengths: Some[Tensor],
) raises:
    if (
        Int(k.shape()[1].value()) != _D
        or Int(gate.shape()[1].value()) != _D
        or Int(gate.shape()[0].value()) != Int(k.shape()[0].value())
    ):
        raise Error(name, ": k and gate must be [T, 128]")
    if (
        Int(input_row_offsets.shape()[0].value())
        != Int(cache_lengths.shape()[0].value()) + 1
    ):
        raise Error(name, ": input_row_offsets must be [batch + 1]")


@extensibility.register("attention.glm53.indexer.kpool_compress", DRAGONFLY)
struct Glm53IndexerKpoolCompress:
    """`attention.mla.kpool.compress` for dragonfly, fp16: each pool made only of this
    call's tokens compressed to one key. Output `pooled [T // 4, 128]` fp16
    (an upper bound; `pool_row_offsets[B]` rows are written). Values: `k`,
    `gate [T, 128]` fp16, `ape [4, 128]` f32, `input_row_offsets [B + 1]`,
    `pool_row_offsets [B + 1]`, `cache_lengths [B]`, uint32. Parameters
    `head_dim` (128) and `kpool` (4)."""

    @staticmethod
    def execute[
        head_dim: Int,
        kpool: Int,
    ](
        pooled: Some[Output & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        pool_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(pooled), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(pool_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(pooled).dtype == .float16
        comptime assert type_of(k).dtype == .float16
        comptime assert type_of(gate).dtype == .float16
        comptime assert type_of(ape).dtype == .float32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(pool_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(pooled).rank == 2
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(pool_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime name = "attention.glm53.indexer.kpool_compress"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert head_dim == _D and kpool == _KP, "GLM: 128 and 4"
        _check_kg(name, k, gate, input_row_offsets, cache_lengths)
        if Int(pooled.shape()[0].value()) == 0:
            return
        var pooled_ptr = (
            pooled.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_ptr = (
            k.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var gate_ptr = (
            gate.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var ape_ptr = (
            ape.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var pool_row_offsets_ptr = (
            pool_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        glm53_kpool_compress(
            ctx,
            pooled_ptr,
            k_ptr,
            gate_ptr,
            ape_ptr,
            input_row_offsets_ptr,
            pool_row_offsets_ptr,
            cache_lengths_ptr,
            Int(cache_lengths.shape()[0].value()),
        )


@extensibility.register("attention.glm53.indexer.kpool_seed_tail", DRAGONFLY)
struct Glm53IndexerKpoolSeedTail:
    """`attention.mla.kpool.seed_tail` for dragonfly, fp16. Values: `tail [slots, 2, 4,
    128]` fp16 (mutated), `k`, `gate [T, 128]` fp16, `input_row_offsets
    [B + 1]`, `cache_lengths [B]`, `slot_idx [B]`, uint32. Parameters
    `head_dim`, `kpool`."""

    @staticmethod
    def execute[
        head_dim: Int,
        kpool: Int,
    ](
        tail: Some[MutableInput & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        slot_idx: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(tail), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert type_of(tail).dtype == .float16
        comptime assert type_of(k).dtype == .float16
        comptime assert type_of(gate).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(slot_idx).dtype == .uint32
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(slot_idx).rank == 1
        comptime name = "attention.glm53.indexer.kpool_seed_tail"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert head_dim == _D and kpool == _KP, "GLM: 128 and 4"
        _check_kg(name, k, gate, input_row_offsets, cache_lengths)
        var tail_ptr = (
            tail.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_ptr = (
            k.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var gate_ptr = (
            gate.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var slot_idx_ptr = (
            slot_idx.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        glm53_kpool_seed_tail(
            ctx,
            tail_ptr,
            k_ptr,
            gate_ptr,
            input_row_offsets_ptr,
            cache_lengths_ptr,
            slot_idx_ptr,
            Int(cache_lengths.shape()[0].value()),
        )


@extensibility.register("attention.mla.kpool.seed_tail", DRAGONFLY)
struct MlaKpoolSeedTail:
    """The stock tail seed, in fp16.

    The operands are the mutated `tail [slots, 2, 4, 128]`,
    `k` and `gate [T, 128]`, `input_row_offsets [B + 1]`,
    `cache_lengths [B]`, and `slot_idx [B]`.
    The offsets may cover fewer rows than `k` holds:
    a speculative step passes all zeros to seed nothing.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
    ](
        tail: Some[MutableInput & TileTensorable],
        k: Some[Input & TileTensorable],
        gate: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        cache_lengths: Some[Input & TileTensorable],
        slot_idx: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime assert (
            kpool == _KP
        ), "kpool.seed_tail on QAIC: only kpool 4 is compiled"
        comptime assert (
            head_dim == _D
        ), "kpool.seed_tail on QAIC: only head_dim 128 is compiled"
        comptime assert (
            type_of(k).dtype == .float16 and type_of(gate).dtype == .float16
        ), "kpool.seed_tail on QAIC: only fp16 keys and gates are compiled"
        comptime assert type_of(tail).dtype == type_of(k).dtype, (
            "kpool.seed_tail on QAIC: the tail ring must have the dtype of the"
            " keys"
        )
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(slot_idx).dtype == .uint32
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(slot_idx).rank == 1
        comptime name = "attention.mla.kpool.seed_tail"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                t"{name}: unsupported target {ctx.target.device_kind_label()}"
            )
        _check_kg(name, k, gate, input_row_offsets, cache_lengths)
        if _dim[1](tail) != 2 or _dim[2](tail) != _KP or _dim[3](tail) != _D:
            raise Error(t"{name}: tail must be [slots, 2, 4, 128]")
        if _dim[0](slot_idx) != _dim[0](cache_lengths):
            raise Error(t"{name}: slot_idx must be [batch]")
        if _dim[0](k) == 0:
            # A launch can't map the pointer of an empty buffer.
            return
        # SAFETY: the graph keeps the buffers alive until the launch completes.
        # The caller of the op passes nondecreasing row offsets within `k`,
        # and a ring slot of `tail` for each sequence that no other one uses.
        glm53_kpool_seed_tail(
            ctx,
            tail.to_tile_tensor[.float16]().unsafe_ptr(),
            k.to_tile_tensor[.float16]().unsafe_ptr(),
            gate.to_tile_tensor[.float16]().unsafe_ptr(),
            input_row_offsets.to_tile_tensor[.uint32]().unsafe_ptr(),
            cache_lengths.to_tile_tensor[.uint32]().unsafe_ptr(),
            slot_idx.to_tile_tensor[.uint32]().unsafe_ptr(),
            _dim[0](cache_lengths),
        )


@extensibility.register("attention.glm53.indexer.kpool_ring_close", DRAGONFLY)
struct Glm53IndexerKpoolRingClose:
    """`attention.mla.kpool.ring_close` for dragonfly, fp16. Outputs `pooled [B, 128]`
    fp16 and `closed_pool [B]` int32 (-1 where nothing closed). Values:
    `tail` (read; mutable for ordering against the seed), `k`, `gate`,
    `ape`, `input_row_offsets`, `cache_lengths`, `slot_idx`."""

    @staticmethod
    def execute[
        head_dim: Int,
        kpool: Int,
    ](
        pooled: Some[Output & Tensor],
        closed_pool: Some[Output & Tensor],
        tail: Some[MutableInput & Tensor],
        k: Some[Input & Tensor],
        gate: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        slot_idx: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(pooled), TileTensorable)
        comptime assert conforms_to(type_of(closed_pool), TileTensorable)
        comptime assert conforms_to(type_of(tail), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(gate), TileTensorable)
        comptime assert conforms_to(type_of(ape), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(slot_idx), TileTensorable)
        comptime assert type_of(pooled).dtype == .float16
        comptime assert type_of(closed_pool).dtype == .int32
        comptime assert type_of(tail).dtype == .float16
        comptime assert type_of(k).dtype == .float16
        comptime assert type_of(gate).dtype == .float16
        comptime assert type_of(ape).dtype == .float32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(slot_idx).dtype == .uint32
        comptime assert type_of(pooled).rank == 2
        comptime assert type_of(closed_pool).rank == 1
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(slot_idx).rank == 1
        comptime name = "attention.glm53.indexer.kpool_ring_close"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert head_dim == _D and kpool == _KP, "GLM: 128 and 4"
        _check_kg(name, k, gate, input_row_offsets, cache_lengths)
        var pooled_ptr = (
            pooled.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var closed_pool_ptr = (
            closed_pool.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var tail_ptr = (
            tail.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_ptr = (
            k.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var gate_ptr = (
            gate.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var ape_ptr = (
            ape.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var slot_idx_ptr = (
            slot_idx.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        glm53_kpool_ring_close(
            ctx,
            pooled_ptr,
            closed_pool_ptr,
            tail_ptr,
            k_ptr,
            gate_ptr,
            ape_ptr,
            input_row_offsets_ptr,
            cache_lengths_ptr,
            slot_idx_ptr,
            Int(cache_lengths.shape()[0].value()),
        )


@extensibility.register("attention.glm53.indexer.store_pooled", DRAGONFLY)
struct Glm53IndexerStorePooled:
    """Quantizes pooled keys to int8 (MXINT8, block 128) and stores them in
    the paged index-K cache: the QAIC stand-in for B200's
    `quantize_dynamic_scaled_float8` + `store_k_cache_ragged` +
    `store_k_scale_cache_ragged`. Row `r` of request `b` is pool
    `first_pool[b] + r - row_offsets[b]`; a negative `first_pool[b]` skips the
    request, which takes `attention.glm53.indexer.kpool_ring_close`'s outputs as
    they are (`row_offsets` = 0 .. B, `first_pool` = `closed_pool`), and
    the compressed pools with `row_offsets` = `pool_row_offsets`,
    `first_pool` = `ceil(cache_lengths / 4)`.

    Values: `pooled [N, 128]` fp16, `row_offsets [B + 1]` uint32,
    `first_pool [B]` int32, `k_blocks [pages, 1, layers, 128, 1, 32]` int8
    and `k_scales [pages, 1, layers, 128, 1, 1]` fp16 (both mutated),
    `kv_lookup_table [B, pages]` uint32, then `layer_idx`."""

    @staticmethod
    def execute(
        pooled: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        first_pool: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        k_scales: Some[MutableInput & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(pooled), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(first_pool), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert type_of(pooled).dtype == .float16
        comptime assert type_of(row_offsets).dtype == .uint32
        comptime assert type_of(first_pool).dtype == .int32
        comptime assert type_of(k_blocks).dtype == .int8
        comptime assert type_of(k_scales).dtype == .float16
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(pooled).rank == 2
        comptime assert type_of(row_offsets).rank == 1
        comptime assert type_of(first_pool).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(k_scales).rank == 6
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime name = "attention.glm53.indexer.store_pooled"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = Int(first_pool.shape()[0].value())
        if (
            Int(k_blocks.shape()[3].value()) != GLM53_INDEX_PAGE
            or Int(k_blocks.shape()[5].value()) != GLM53_INDEX_ROW
            or Int(k_scales.shape()[3].value()) != GLM53_INDEX_PAGE
            or Int(k_scales.shape()[5].value()) != 1
        ):
            raise Error(
                name,
                (
                    ": k_blocks must be [pages, 1, layers, 128, 1, 32] and"
                    " k_scales [pages, 1, layers, 128, 1, 1]"
                ),
            )
        if Int(row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": row_offsets must be [batch + 1]")
        if Int(pooled.shape()[0].value()) == 0:
            # A step that closes no pool (a decode step mid-pool) hands over
            # an empty `pooled`, whose pointer the launch cannot map.
            return
        var pooled_ptr = (
            pooled.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var row_offsets_ptr = (
            row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var first_pool_ptr = (
            first_pool.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_blocks_ptr = (
            k_blocks.to_tile_tensor[.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_scales_ptr = (
            k_scales.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_lookup_table_ptr = (
            kv_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        glm53_store_pooled(
            ctx,
            pooled_ptr,
            row_offsets_ptr,
            first_pool_ptr,
            k_blocks_ptr,
            k_scales_ptr,
            kv_lookup_table_ptr,
            batch,
            Int(kv_lookup_table.shape()[1].value()),
            Int(k_blocks.shape()[2].value()),
            Int(layer_idx),
        )


@extensibility.register("attention.glm53.indexer.score_topk", DRAGONFLY)
struct Glm53IndexerScoreTopk:
    """`attention.mla.indexer.ragged.float8.paged` for dragonfly under option D: the
    top-512 pools per query by `scale[p] * sum_h qs[t, h] * relu(q[t, h] .
    code[p])` over the pools each query sees (`(cache_len + i + 1) // 4`),
    descending, ties to the smaller pool, -1 past them.

    Output `pool_ids [T, 512]` int32. Values: `q [T, 32, 128]` fp16, `qs
    [T, 32]` f32 (`head_weights * index_head_dim^-0.5`), `input_row_offsets
    [B + 1]`, `k_blocks` int8 and `k_scales` fp16 (as
    `attention.glm53.indexer.store_pooled`; read only), `cache_lengths [B]`,
    `kv_lookup_table [B, pages]`, `max_prompt_length [1]` and
    `max_cache_length [1]` (uint32, on the host), then `layer_idx`.
    Parameters `num_heads` (32), `depth` (128), `k` (512), `kpool` (4)."""

    @staticmethod
    def execute[
        num_heads: Int,
        depth: Int,
        k: Int,
        kpool: Int,
    ](
        pool_ids: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        k_scales: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(pool_ids), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(pool_ids).dtype == .int32
        comptime assert type_of(q).dtype == .float16
        comptime assert type_of(qs).dtype == .float32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(k_blocks).dtype == .int8
        comptime assert type_of(k_scales).dtype == .float16
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(max_prompt_length).dtype == .uint32
        comptime assert type_of(max_cache_length).dtype == .uint32
        comptime assert type_of(pool_ids).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(k_scales).rank == 6
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime assert type_of(max_cache_length).rank == 1
        comptime name = "attention.glm53.indexer.score_topk"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            num_heads == _H and depth == _D and k == _TOPK and kpool == _KP
        ), "GLM: 32 heads of 128, top-512 pools of 4"
        var total_q = Int(q.shape()[0].value())
        var batch = Int(cache_lengths.shape()[0].value())
        if (
            Int(q.shape()[1].value()) != _H
            or Int(q.shape()[2].value()) != _D
            or Int(qs.shape()[0].value()) != total_q
            or Int(qs.shape()[1].value()) != _H
            or Int(pool_ids.shape()[0].value()) != total_q
            or Int(pool_ids.shape()[1].value()) != _TOPK
            or Int(input_row_offsets.shape()[0].value()) != batch + 1
        ):
            raise Error(
                name,
                (
                    ": q [T, 32, 128], qs [T, 32], pool_ids [T, 512] and"
                    " input_row_offsets [B + 1] disagree"
                ),
            )
        var pool_ids_ptr = (
            pool_ids.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var q_ptr = (
            q.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var qs_ptr = (
            qs.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_blocks_ptr = (
            k_blocks.to_tile_tensor[.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_scales_ptr = (
            k_scales.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_lookup_table_ptr = (
            kv_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var max_prompt_length_ptr = (
            max_prompt_length.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var max_cache_length_ptr = (
            max_cache_length.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        glm53_index_score_topk(
            ctx,
            pool_ids_ptr,
            q_ptr,
            qs_ptr,
            k_blocks_ptr,
            k_scales_ptr,
            kv_lookup_table_ptr,
            input_row_offsets_ptr,
            cache_lengths_ptr,
            batch,
            total_q,
            Int(max_prompt_length_ptr.unsafe_offset(0)[]),
            Int(max_cache_length_ptr.unsafe_offset(0)[]),
            Int(kv_lookup_table.shape()[1].value()),
            Int(k_blocks.shape()[2].value()),
            Int(layer_idx),
        )


@extensibility.register("attention.mla.indexer.ragged.float8.paged", DRAGONFLY)
struct MlaIndexerRaggedFloat8Paged:
    """The stock pooled indexer: the top 512 pools of each query
    by `k_scales[p] * sum_h qs[t, h] * relu(q[t, h] . k[p])`,
    over the complete pools it sees.

    The output `output_indices [T, 512]` holds int32 pool ids
    by descending score, ties to the smaller pool, and -1 past them.
    A row that sees at most 512 pools holds them in order.
    The stock kernel writes the pools of a row in ascending order instead.
    The expansion and the sparse attention take them in any order.

    The operands are `q [T, 32, 128]` E4M3,
    `qs [T, 32]` fp32, the head weight times the query scale,
    `k_blocks [pages, 1, layers, 128, 1, 32]` E4M3,
    and `k_scales [pages, 1, layers, 128, 1, 1]` fp32.
    Both caches are only read, and each has a page table and a page stride,
    which must be packed.

    `deterministic` changes nothing, since the selection always is.
    `mixed_step_split` steers GPU launches and is ignored."""

    @staticmethod
    def execute[
        *,
        num_heads: Int,
        depth: Int,
        k: Int,
        quantization_granularity: Int,
        mask_str: StaticString,
        kpool: Int = 1,
        deterministic: Bool = True,
        own_group: Bool = False,
    ](
        output_indices: Some[Output & Tensor],
        q: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        page_stride: Some[Input & Tensor],
        k_cache_lengths: Some[Input & Tensor],
        k_lookup_table: Some[Input & Tensor],
        k_max_prompt_length: Some[Input & Tensor],
        k_max_cache_length: Some[Input & Tensor],
        k_scales: Some[MutableInput & Tensor],
        scales_page_stride: Some[Input & Tensor],
        k_scales_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        mixed_step_split: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output_indices), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(page_stride), TileTensorable)
        comptime assert conforms_to(type_of(k_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(k_max_prompt_length), TileTensorable
        )
        comptime assert conforms_to(type_of(k_max_cache_length), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(scales_page_stride), TileTensorable)
        comptime assert conforms_to(
            type_of(k_scales_lookup_table), TileTensorable
        )
        comptime assert type_of(output_indices).dtype == .int32
        comptime assert type_of(q).dtype == .float8_e4m3fn
        comptime assert type_of(qs).dtype == .float32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(k_blocks).dtype == .float8_e4m3fn
        comptime assert type_of(page_stride).dtype == .int64
        comptime assert type_of(k_cache_lengths).dtype == .uint32
        comptime assert type_of(k_lookup_table).dtype == .uint32
        comptime assert type_of(k_max_prompt_length).dtype == .uint32
        comptime assert type_of(k_max_cache_length).dtype == .uint32
        comptime assert type_of(k_scales).dtype == .float32
        comptime assert type_of(scales_page_stride).dtype == .int64
        comptime assert type_of(k_scales_lookup_table).dtype == .uint32
        comptime assert type_of(output_indices).rank == 2
        comptime assert type_of(q).rank == 3
        comptime assert type_of(qs).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(k_cache_lengths).rank == 1
        comptime assert type_of(k_lookup_table).rank == 2
        comptime assert type_of(k_max_prompt_length).rank == 1
        comptime assert type_of(k_max_cache_length).rank == 1
        comptime assert type_of(k_scales).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime name = "attention.mla.indexer.ragged.float8.paged"
        comptime scales_name = name + " (scales)"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            num_heads == _H
        ), "indexer.ragged.float8.paged on QAIC: only 32 heads are compiled"
        comptime assert (
            depth == _D
        ), "indexer.ragged.float8.paged on QAIC: only depth 128 is compiled"
        comptime assert (
            k == _TOPK
        ), "indexer.ragged.float8.paged on QAIC: only k 512 is compiled"
        comptime assert (
            kpool == _KP
        ), "indexer.ragged.float8.paged on QAIC: only kpool 4 is compiled"
        comptime assert (
            quantization_granularity >= _D
        ), "indexer.ragged.float8.paged on QAIC: only one scale per pooled key"
        comptime assert mask_str == MaskName.CAUSAL.name, (
            "indexer.ragged.float8.paged on QAIC: only the causal mask is"
            " compiled"
        )
        comptime assert (
            not own_group
        ), "indexer.ragged.float8.paged on QAIC: own_group is not compiled"
        _ = mixed_step_split
        require_packed_pages(page_stride.to_tile_tensor[.int64](), name)
        require_packed_pages(
            scales_page_stride.to_tile_tensor[.int64](), scales_name
        )
        var total_q = _dim[0](q)
        var batch = _dim[0](k_cache_lengths)
        var layers = _dim[2](k_blocks)
        if (
            _dim[1](q) != _H
            or _dim[2](q) != _D
            or _dim[0](qs) != total_q
            or _dim[1](qs) != _H
            or _dim[0](output_indices) != total_q
            or _dim[1](output_indices) != _TOPK
            or _dim[0](input_row_offsets) != batch + 1
        ):
            raise Error(
                name,
                ": q [T, 32, 128], qs [T, 32], output_indices [T, 512] and",
                " input_row_offsets [B + 1] disagree",
            )
        if (
            _dim[1](k_blocks) != 1
            or _dim[3](k_blocks) != GLM53_INDEX_PAGE
            or _dim[4](k_blocks) != 1
            or _dim[5](k_blocks) != GLM53_INDEX_ROW
            or _dim[1](k_scales) != 1
            or _dim[2](k_scales) != layers
            or _dim[3](k_scales) != GLM53_INDEX_PAGE
            or _dim[4](k_scales) != 1
            or _dim[5](k_scales) != 1
            or Int(layer_idx) >= layers
        ):
            raise Error(
                name,
                ": k_blocks must be [pages, 1, layers, 128, 1, 32] and",
                " k_scales [pages, 1, layers, 128, 1, 1], with layer_idx",
                " below layers",
            )
        # SAFETY: both are host tensors of one element.
        var max_prompt = Int(
            k_max_prompt_length.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(0)[]
        )
        var max_cache = Int(
            k_max_cache_length.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(0)[]
        )
        # SAFETY: an E4M3 code is one byte, so the bitcasts of `q` and
        # `k_blocks` keep the element size and count.
        # The launches write only `output_indices`, which is an output,
        # so the other pointers become mutable just to match the signature.
        glm53_index_score_topk_fp8(
            ctx,
            output_indices.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q.to_tile_tensor[.float8_e4m3fn]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .unsafe_mut_cast[True](),
            qs.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_blocks.to_tile_tensor[.float8_e4m3fn]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .unsafe_mut_cast[True](),
            k_scales.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_scales_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            total_q,
            max_prompt,
            max_cache,
            _dim[1](k_lookup_table),
            _dim[1](k_scales_lookup_table),
            layers,
            Int(layer_idx),
        )


@extensibility.register("attention.glm53.indexer.kpool_expand_topk", DRAGONFLY)
struct Glm53IndexerKpoolExpandTopk:
    """`attention.mla.kpool.expand_topk` for dragonfly: output `[T, 2051]` int32, the
    `[T, 2051]` selection `attention.glm53.mla.sparse` consumes. Values:
    `pool_ids [T, 512]` int32, `input_row_offsets [B + 1]`, `cache_lengths
    [B]`. Parameters `kpool` (4), `pool_topk` (512), `always_select_tail`
    (true)."""

    @staticmethod
    def execute[
        kpool: Int,
        pool_topk: Int,
        always_select_tail: Bool,
    ](
        out_indices: Some[Output & Tensor],
        pool_ids: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_indices), TileTensorable)
        comptime assert conforms_to(type_of(pool_ids), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(out_indices).dtype == .int32
        comptime assert type_of(pool_ids).dtype == .int32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(out_indices).rank == 2
        comptime assert type_of(pool_ids).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime name = "attention.glm53.indexer.kpool_expand_topk"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            kpool == _KP and pool_topk == _TOPK and always_select_tail
        ), "GLM: pools of 4, top-512, tail always selected"
        var total_q = Int(pool_ids.shape()[0].value())
        if (
            Int(out_indices.shape()[0].value()) != total_q
            or Int(out_indices.shape()[1].value())
            != GLM53_INDEX_SELECTION_WIDTH
        ):
            raise Error(name, ": out_indices must be [T, 2051]")
        var out_indices_ptr = (
            out_indices.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var pool_ids_ptr = (
            pool_ids.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        glm53_kpool_expand_topk(
            ctx,
            out_indices_ptr,
            pool_ids_ptr,
            input_row_offsets_ptr,
            cache_lengths_ptr,
            Int(cache_lengths.shape()[0].value()),
            total_q,
        )


@extensibility.register("attention.mla.kpool.expand_topk", DRAGONFLY)
struct MlaKpoolExpandTopk:
    """The stock expansion of `pool_ids [T, 512]`
    to `out_indices [T, 2051]` token positions, both int32.

    A row holds its pools in their order,
    then the tail that no complete pool covers, then -1.
    The other operands are `input_row_offsets [B + 1]` and `cache_lengths [B]`.
    """

    @staticmethod
    def execute[
        *,
        kpool: Int,
        pool_topk: Int,
        always_select_tail: Bool,
        own_group: Bool = False,
    ](
        out_indices: Some[Output & Tensor],
        pool_ids: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_indices), TileTensorable)
        comptime assert conforms_to(type_of(pool_ids), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(out_indices).dtype == .int32
        comptime assert type_of(pool_ids).dtype == .int32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(out_indices).rank == 2
        comptime assert type_of(pool_ids).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime name = "attention.mla.kpool.expand_topk"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            kpool == _KP
        ), "kpool.expand_topk on QAIC: only kpool 4 is compiled"
        comptime assert (
            pool_topk == _TOPK
        ), "kpool.expand_topk on QAIC: only pool_topk 512 is compiled"
        comptime assert (
            always_select_tail
        ), "kpool.expand_topk on QAIC: the tail is always selected"
        comptime assert (
            not own_group
        ), "kpool.expand_topk on QAIC: own_group is not compiled"
        var total_q = _dim[0](pool_ids)
        var batch = _dim[0](cache_lengths)
        if (
            _dim[1](pool_ids) != _TOPK
            or _dim[0](out_indices) != total_q
            or _dim[1](out_indices) != GLM53_INDEX_SELECTION_WIDTH
            or _dim[0](input_row_offsets) != batch + 1
        ):
            raise Error(
                name,
                ": pool_ids [T, 512], out_indices [T, 2051] and",
                " input_row_offsets [B + 1] disagree",
            )
        # SAFETY: the launch writes only `out_indices`, which is an output,
        # so the other pointers become mutable just to match its signature.
        glm53_kpool_expand_topk(
            ctx,
            out_indices.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            pool_ids.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            total_q,
        )


# ===----------------------------------------------------------------------=== #
# Compressed-key indexer: keys that each close `ratio` tokens
# ===----------------------------------------------------------------------=== #

comptime CSA_INDEX_TOPK: Int = 512
"""Keys a compressed-key indexer row keeps (DeepSeek-V4.1 `index_topk`)."""
comptime CSA_INDEX_LATENT: Int = 512
"""Width of the compressed latent the key projection reads."""
comptime CSA_INDEX_WINDOW: Int = 32
"""Positions a key-store unit covers, aligned: a power of two that divides a
128-key page at ratio 1 and 2, so a unit's keys lie on one page."""
comptime CSA_INDEX_Q_ROWS: Int = 8
"""Query rows a `q_prepare` unit moves in one transfer each way."""
comptime _CSA_MASK: Int = (1 << _LANES) - 1
"""The vector lanes the compressed-key bodies launch; each moves its own
operands, so no thread waits on another."""
comptime _CSA_WEIGHT_SCALE: Float32 = 0.08838834764831845
"""`index_head_dim ** -0.5`, folded into the head weights."""


@always_inline
def _narrow_f16(x: SIMD[DType.float32, VW]) -> SIMD[DType.float16, VW]:
    """Rounds to fp16 to nearest even, keeping subnormals: on AI200 the
    generic cast runs in qfloat and flushes them, so it uses the IEEE
    convert, which takes the even and the odd lanes as two vectors."""
    comptime if is_aic200():
        var even, odd = x.deinterleave()
        return bitcast[DType.float16, VW](
            llvm_intrinsic[
                "llvm.hexagon.V6.vcvt.hf.sf.128B",
                SIMD[DType.int32, VW // 2],
                has_side_effect=False,
            ](
                bitcast[DType.int32, VW // 2](even),
                bitcast[DType.int32, VW // 2](odd),
            )
        )
    else:
        return x.cast[DType.float16]()


struct _KsLayout:
    """One lane's VTCM slot for the key store (byte offsets)."""

    comptime GROUPS = CSA_INDEX_WINDOW
    comptime WK = 0
    comptime NORM = Self.WK + _D * CSA_INDEX_LATENT * 2
    comptime LAT = Self.NORM + 256
    comptime FREQ = Self.LAT + Self.GROUPS * CSA_INDEX_LATENT * 2
    comptime KEY = Self.FREQ + Self.GROUPS * GLM53_INDEX_ROPE_DIM * 4
    comptime CODE = Self.KEY + Self.GROUPS * _D * 2
    comptime SCALE = Self.CODE + Self.GROUPS * _D
    comptime WIDE = Self.SCALE + 128
    comptime PROJ = Self.WIDE + CSA_INDEX_LATENT * 4
    comptime SLOT = Self.PROJ + _D * 4


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _index_key_row(
    lat: Int,
    wk: Int,
    norm: Int,
    freq: Int,
    key: Int,
    code: Int,
    scale: Int,
    wide: Int,
    proj: Int,
    epsilon: Float32,
):
    """One compressed latent's index key, all VTCM: `wk @ latent` in fp32,
    RMSNorm with the `norm` weight rounded to fp16 at `key`, RoPE on its
    trailing 64 channels by the `freq` row, then MXINT8 codes at `code` and
    the fp16 scale at `scale`."""
    comptime F = SIMD[DType.float32, VW]
    comptime CH = CSA_INDEX_LATENT // VW
    var l16 = F16Ptr(unsafe_from_address=lat)
    var lw = F32Ptr(unsafe_from_address=wide)
    for c in range(CH):
        lw.unsafe_store[alignment=128](
            c * VW,
            l16.unsafe_load[width=VW, alignment=128](c * VW).cast[
                DType.float32
            ](),
        )
    var w = F16Ptr(unsafe_from_address=wk)
    var k = F32Ptr(unsafe_from_address=proj)
    for o in range(_D):
        var acc = F(0)
        for c in range(CH):
            acc += w.unsafe_load[width=VW, alignment=128](
                o * CSA_INDEX_LATENT + c * VW
            ).cast[DType.float32]() * lw.unsafe_load[width=VW, alignment=128](
                c * VW
            )
        k.unsafe_store(o, acc.reduce_add())
    # Scalar stores to VTCM are not ordered with the vector loads below.
    _syncht()
    var sq = F(0)
    for c in range(_D // VW):
        var x = k.unsafe_load[width=VW, alignment=128](c * VW)
        sq += x * x
    var inv = Float32(1.0) / sqrt(sq.reduce_add() / Float32(_D) + epsilon)
    var g = F16Ptr(unsafe_from_address=norm)
    var kh = F16Ptr(unsafe_from_address=key)
    for c in range(_D // VW):
        kh.unsafe_store[alignment=128](
            c * VW,
            _narrow_f16(
                k.unsafe_load[width=VW, alignment=128](c * VW)
                * F(inv)
                * g.unsafe_load[width=VW, alignment=128](c * VW).cast[
                    DType.float32
                ]()
            ),
        )
    _rope_one_head[interleaved=True, W=VW](
        kh,
        _D - GLM53_INDEX_ROPE_DIM,
        kh,
        _D - GLM53_INDEX_ROPE_DIM,
        F32Ptr(unsafe_from_address=freq),
        0,
        GLM53_INDEX_ROPE_DIM,
        GLM53_INDEX_ROPE_DIM,
    )
    _quant_store_i8_mxblock[BS=_D](
        kh,
        0,
        I8Ptr(unsafe_from_address=code),
        0,
        F16Ptr(unsafe_from_address=scale),
        0,
        _D,
    )


@always_inline
def _key_window(
    p0: Int, n: Int, wstart: Int, ratio: Int
) -> StaticTuple[Int, 3]:
    """`(first group, groups, first closing position)` of the groups that
    close in rows `[max(p0, wstart), min(p0 + n, wstart + window))`."""
    var p_first = max(p0, wstart)
    var p_last = min(p0 + n, wstart + CSA_INDEX_WINDOW) - 1
    var g_first = (p_first + ratio) // ratio - 1
    var r = StaticTuple[Int, 3](fill=0)
    r[0] = g_first
    r[1] = (p_last + 1) // ratio - g_first
    r[2] = g_first * ratio + ratio - 1
    return r


def _key_store_kernel[
    ratio: Int
](
    latent: F16Ptr,
    wk: F16Ptr,
    norm: F16Ptr,
    freqs: F32Ptr,
    iro: U32Ptr,
    cl: U32Ptr,
    k_blocks: I8Ptr,
    k_scales: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    page_stride: Int,
    layer_offset: Int,
    scale_page_stride: Int,
    scale_layer_offset: Int,
    epsilon: Float32,
    num_cores: Int,
):
    """Stores the index key of every group closing in this call (see
    `csa_index_key_store`). Lanes of all cores deal the windows of
    `CSA_INDEX_WINDOW` positions round robin; a lane moves its window's
    latents and rope rows in, and its codes and scales out, itself."""
    comptime L = _KsLayout
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    if (_CSA_MASK >> tid) & 1 == 0 or core >= num_cores:
        return
    var worker = core * _LANES + tid
    var workers = num_cores * _LANES
    var slot = Int(qshim_get_base_vtcm_addr()) + tid * L.SLOT
    var utid = UInt32(tid)
    var loaded = False
    var unit = 0
    for b in range(batch):
        var row0 = Int(iro.unsafe_load(b))
        var n = Int(iro.unsafe_load(b + 1)) - row0
        if n <= 0:
            continue
        var p0 = Int(cl.unsafe_load(b))
        var first_w = p0 // CSA_INDEX_WINDOW
        var last_w = (p0 + n - 1) // CSA_INDEX_WINDOW
        for wi in range(first_w, last_w + 1):
            unit += 1
            if (unit - 1) % workers != worker:
                continue
            var kw = _key_window(p0, n, wi * CSA_INDEX_WINDOW, ratio)
            var g_first = kw[0]
            var groups = kw[1]
            if groups <= 0:
                continue
            if not loaded:
                # A requested handle is always waited: an unwaited one slows
                # every later wait and counts against the thread's queue.
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        utid,
                        _p(Int(wk)),
                        _D * CSA_INDEX_LATENT * 2,
                        _p(slot + L.WK),
                        UInt32(1),
                    )
                )
                _ = DMAOps.submit_linear(
                    utid,
                    _p(Int(norm)),
                    UInt32(_D * 2),
                    _p(slot + L.NORM),
                    False,
                    UInt32(1),
                )
                loaded = True
            var t_first = row0 + kw[2] - p0
            _ = DMAOps.submit_2d_region(
                utid,
                _p(Int(latent) + t_first * CSA_INDEX_LATENT * 2),
                _p(slot + L.LAT),
                UInt32(groups),
                UInt32(CSA_INDEX_LATENT * 2),
                UInt32(CSA_INDEX_LATENT * 2),
                UInt32(ratio * CSA_INDEX_LATENT * 2),
                False,
                False,
                UInt32(1),
            )
            _ = DMAOps.wait(
                DMAOps.submit_2d_region(
                    utid,
                    _p(Int(freqs) + g_first * ratio * GLM53_INDEX_ROPE_DIM * 4),
                    _p(slot + L.FREQ),
                    UInt32(groups),
                    UInt32(GLM53_INDEX_ROPE_DIM * 4),
                    UInt32(GLM53_INDEX_ROPE_DIM * 4),
                    UInt32(ratio * GLM53_INDEX_ROPE_DIM * 4),
                    True,
                    False,
                    UInt32(1),
                )
            )
            for gi in range(groups):
                _index_key_row(
                    slot + L.LAT + gi * CSA_INDEX_LATENT * 2,
                    slot + L.WK,
                    slot + L.NORM,
                    slot + L.FREQ + gi * GLM53_INDEX_ROPE_DIM * 4,
                    slot + L.KEY + gi * _D * 2,
                    slot + L.CODE + gi * _D,
                    slot + L.SCALE + gi * 2,
                    slot + L.WIDE,
                    slot + L.PROJ,
                    epsilon,
                )
            # The vector stores land before the DMA reads them.
            _syncht()
            var page = Int(
                lut.unsafe_load(b * max_pages + g_first // GLM53_INDEX_PAGE)
            )
            var at = g_first % GLM53_INDEX_PAGE
            _ = DMAOps.submit_linear(
                utid,
                _p(slot + L.CODE),
                UInt32(groups * _D),
                _p(Int(k_blocks) + page * page_stride + layer_offset + at * _D),
                False,
                UInt32(1),
            )
            _ = DMAOps.wait(
                DMAOps.submit_linear(
                    utid,
                    _p(slot + L.SCALE),
                    UInt32(groups * 2),
                    _p(
                        Int(k_scales)
                        + page * scale_page_stride
                        + scale_layer_offset
                        + at * 2
                    ),
                    True,
                    UInt32(1),
                )
            )


def csa_index_key_store[
    ratio: Int
](
    ctx: DeviceContext,
    latent: F16Ptr,
    wk: F16Ptr,
    norm: F16Ptr,
    freqs: F32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    k_blocks: I8Ptr,
    k_scales: F16Ptr,
    lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    epsilon: Float32,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the compressed-key indexer's key store: for each row `i` of
    request `b` at position `p = cache_lengths[b] + i` that closes a group
    (`(p + 1) % ratio == 0`), key `g = p // ratio` is `wk [128, 512] @
    latent[row]` (fp32), RMSNorm with `norm [128]` rounded to fp16, RoPE on
    channels 64..127 (interleaved pairs, `freqs [positions, 64]` fp32 row `g
    * ratio`), then MXINT8 into row `g % 128` of page `lut[b, g // 128]` of
    the index-K cache `[pages, 1, num_layers, 128, 1, 128]` int8 with its
    scale in `[pages, 1, num_layers, 128, 1, 1]` fp16: the key layout the
    token-level scorer reads (`kpool` 1)."""
    comptime assert ratio == 1 or ratio == 2, "compression ratio 1 or 2"
    comptime assert (
        _LANES * _KsLayout.SLOT <= DRAGONFLY_VTCM_BYTES
    ), "the key store's VTCM fits"
    if batch == 0:
        return
    var f = ctx.compile_function[_key_store_kernel[ratio]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(_CSA_MASK)
        ),
        f,
        latent,
        wk,
        norm,
        freqs,
        input_row_offsets,
        cache_lengths,
        k_blocks,
        k_scales,
        lut,
        batch,
        max_pages,
        num_layers * GLM53_INDEX_PAGE * _D,
        layer_idx * GLM53_INDEX_PAGE * _D,
        num_layers * GLM53_INDEX_PAGE * 2,
        layer_idx * GLM53_INDEX_PAGE * 2,
        epsilon,
        num_cores,
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _q_prepare_rows(q: Int, w: Int, qs: Int, freqs: Int, rows: Int):
    """`rows` query rows at `q` (VTCM, `[rows, 32, 128]` fp16): RoPE in place
    on channels 64..127 of each head by the row's `freqs` row; and each
    row's head weights `w` (fp16) times `index_head_dim ** -0.5` into `qs`
    (fp32)."""
    var qp = F16Ptr(unsafe_from_address=q)
    var fp = F32Ptr(unsafe_from_address=freqs)
    var wp = F16Ptr(unsafe_from_address=w)
    var sp = F32Ptr(unsafe_from_address=qs)
    for r in range(rows):
        for h in range(_H):
            var at = (r * _H + h) * _D + _D - GLM53_INDEX_ROPE_DIM
            _rope_one_head[interleaved=True, W=VW](
                qp,
                at,
                qp,
                at,
                fp,
                r * GLM53_INDEX_ROPE_DIM,
                GLM53_INDEX_ROPE_DIM,
                GLM53_INDEX_ROPE_DIM,
            )
        sp.unsafe_store[alignment=128](
            r * _H,
            wp.unsafe_load[width=_H](r * _H).cast[DType.float32]()
            * SIMD[DType.float32, _H](_CSA_WEIGHT_SCALE),
        )


def _q_prepare_kernel(
    q_rot: F16Ptr,
    qs: F32Ptr,
    q: F16Ptr,
    weights: F16Ptr,
    freqs: F32Ptr,
    iro: U32Ptr,
    cl: U32Ptr,
    batch: Int,
    num_cores: Int,
):
    """Rotates the index queries and scales the head weights (see
    `csa_index_q_prepare`). Lanes of all cores deal runs of
    `CSA_INDEX_Q_ROWS` rows of a request round robin."""
    comptime QB = CSA_INDEX_Q_ROWS * _H * _D * 2
    comptime WB = CSA_INDEX_Q_ROWS * _H * 2
    comptime FB = CSA_INDEX_Q_ROWS * GLM53_INDEX_ROPE_DIM * 4
    comptime SB = CSA_INDEX_Q_ROWS * _H * 4
    comptime SLOT = QB + WB + FB + SB
    var tid = Int(npu_thread_idx())
    var core = Int(npu_core_idx())
    if (_CSA_MASK >> tid) & 1 == 0 or core >= num_cores:
        return
    var worker = core * _LANES + tid
    var workers = num_cores * _LANES
    var slot = Int(qshim_get_base_vtcm_addr()) + tid * SLOT
    var utid = UInt32(tid)
    var unit = 0
    for b in range(batch):
        var row0 = Int(iro.unsafe_load(b))
        var n = Int(iro.unsafe_load(b + 1)) - row0
        var p0 = Int(cl.unsafe_load(b))
        for i0 in range(0, n, CSA_INDEX_Q_ROWS):
            unit += 1
            if (unit - 1) % workers != worker:
                continue
            var rows = min(CSA_INDEX_Q_ROWS, n - i0)
            var t0 = row0 + i0
            var h_q = DMAOps.submit_linear_copy(
                utid,
                _p(Int(q) + t0 * _H * _D * 2),
                rows * _H * _D * 2,
                _p(slot),
                UInt32(1),
            )
            _ = DMAOps.submit_linear(
                utid,
                _p(Int(weights) + t0 * _H * 2),
                UInt32(rows * _H * 2),
                _p(slot + QB),
                False,
                UInt32(1),
            )
            _ = DMAOps.wait(
                DMAOps.submit_linear(
                    utid,
                    _p(Int(freqs) + (p0 + i0) * GLM53_INDEX_ROPE_DIM * 4),
                    UInt32(rows * GLM53_INDEX_ROPE_DIM * 4),
                    _p(slot + QB + WB),
                    True,
                    UInt32(1),
                )
            )
            _ = DMAOps.wait(h_q)
            _q_prepare_rows(
                slot, slot + QB, slot + QB + WB + FB, slot + QB + WB, rows
            )
            _syncht()
            var h_out = DMAOps.submit_linear_copy(
                utid,
                _p(slot),
                rows * _H * _D * 2,
                _p(Int(q_rot) + t0 * _H * _D * 2),
                UInt32(1),
            )
            _ = DMAOps.wait(
                DMAOps.submit_linear(
                    utid,
                    _p(slot + QB + WB + FB),
                    UInt32(rows * _H * 4),
                    _p(Int(qs) + t0 * _H * 4),
                    True,
                    UInt32(1),
                )
            )
            _ = DMAOps.wait(h_out)


def csa_index_q_prepare(
    ctx: DeviceContext,
    q_rot: F16Ptr,
    qs: F32Ptr,
    q: F16Ptr,
    weights: F16Ptr,
    freqs: F32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches the index query preparation: `q_rot [T, 32, 128]` is `q`
    with interleaved RoPE on channels 64..127 of each head at the row's
    position (`freqs [positions, 64]` fp32), and `qs [T, 32]` fp32 the head
    `weights` times `index_head_dim ** -0.5`."""
    if batch == 0:
        return
    var f = ctx.compile_function[_q_prepare_kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(
            num_cores=num_cores, core_thread_mask=UInt32(_CSA_MASK)
        ),
        f,
        q_rot,
        qs,
        q,
        weights,
        freqs,
        input_row_offsets,
        cache_lengths,
        batch,
        num_cores,
    )


def csa_index_score_topk[
    ratio: Int, MAXC: Int = GLM53_INDEX_TOKEN_SEL_MAXC
](
    ctx: DeviceContext,
    selected: I32Ptr,
    q: F16Ptr,
    qs: F32Ptr,
    k_blocks: I8Ptr,
    k_scales: F16Ptr,
    lut: U32Ptr,
    input_row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    max_seqlen_q: Int,
    max_cache_length: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    score_rows: Optional[F32Ptr] = None,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Scores and selects for the compressed-key indexer: row `t` at
    position `p` sees keys `j < (p + 1) // ratio` (the token-level scorer's
    keys, `csa_index_key_store`), scores them as the token-level scorer does
    (`scale[j] * sum_h qs[t, h] * relu(q[t, h] . code[j])`), keeps the top
    `CSA_INDEX_TOPK` (ties to the smaller key), and writes each as its
    closing token's position `j * ratio + ratio - 1` into `selected [total_q,
    512]`, -1 after the kept keys. The score rows are a per-call scratch
    unless `score_rows` names one (a test reads it back)."""
    comptime TOPK = CSA_INDEX_TOPK
    if total_q == 0:
        return
    var max_keys = (max_cache_length + max_seqlen_q) // ratio
    var chunks = ceildiv(max(max_keys, 1), MAXC)
    if chunks * TOPK > MAXC:
        raise Error(
            "csa indexer: ", max_keys, " keys need a second merge level"
        )
    var mnp = glm53_index_mnp(max_keys)
    var scratch = ctx.enqueue_create_buffer[DType.float32](
        1 if score_rows else total_q * mnp
    )
    var score = score_rows.or_else(scratch.unsafe_ptr().as_unsafe_any_origin())
    if max_keys > 0:
        if max_seqlen_q >= 16:
            glm53_index_scores[512, 1, ratio](
                ctx,
                score,
                mnp,
                q,
                qs,
                k_blocks,
                k_scales,
                lut,
                input_row_offsets,
                cache_lengths,
                batch,
                max_seqlen_q,
                max_pages,
                num_layers,
                layer_idx,
                max_keys,
                num_cores,
            )
        else:
            glm53_index_scores[32, 1, ratio](
                ctx,
                score,
                mnp,
                q,
                qs,
                k_blocks,
                k_scales,
                lut,
                input_row_offsets,
                cache_lengths,
                batch,
                max_seqlen_q,
                max_pages,
                num_layers,
                layer_idx,
                max_keys,
                num_cores,
            )
    var merge_stride = 2 * chunks * TOPK
    var long_rows = max_keys > MAXC
    var merge_buf = ctx.enqueue_create_buffer[DType.int32](
        total_q * merge_stride if long_rows else 1
    )
    var merge = merge_buf.unsafe_ptr().as_unsafe_any_origin()
    var cores = num_cores

    @__allow_legacy_any_origin_fields
    def select() {
        var score,
        var selected,
        var merge,
        var input_row_offsets,
        var cache_lengths,
        var batch,
        var total_q,
        var mnp,
        var merge_stride,
        var cores,
    }:
        _select_kernel[MAXC, 1, TokenPositions, ratio, TOPK](
            Int(score),
            Int(selected),
            Int(merge),
            Int(input_row_offsets),
            Int(cache_lengths),
            batch,
            total_q,
            mnp,
            merge_stride,
            cores,
            TokenPositions(),
        )

    var fs = ctx.compile_closure[type_of(select)]()
    ctx.enqueue_closure(
        fs, select, grid_dim=Dim(cores), block_dim=Dim(NPU_ALL_THREADS)
    )
    if long_rows:

        @__allow_legacy_any_origin_fields
        def merge_k() {
            var selected,
            var merge,
            var input_row_offsets,
            var cache_lengths,
            var batch,
            var total_q,
            var merge_stride,
            var cores,
        }:
            _merge_kernel[MAXC, 1, TokenPositions, ratio, TOPK](
                Int(selected),
                Int(merge),
                Int(input_row_offsets),
                Int(cache_lengths),
                batch,
                total_q,
                merge_stride,
                cores,
                TokenPositions(),
            )

        var fm = ctx.compile_closure[type_of(merge_k)]()
        ctx.enqueue_closure(
            fm, merge_k, grid_dim=Dim(cores), block_dim=Dim(NPU_ALL_THREADS)
        )
    _ = merge_buf^
    _ = scratch^


@always_inline
def _dim[axis: Int](t: Some[Tensor]) -> Int:
    return Int(t.shape()[axis].value())


@extensibility.register("attention.csa.indexer.key_store", DRAGONFLY)
struct CsaIndexerKeyStore:
    """Stores the compressed-key indexer's keys (`csa_index_key_store`).

    Values: `latent [T, 512]` fp16 (the compressor's latent, read on the rows
    closing a group), `wk [128, 512]` fp16, `k_norm_weight [128]` fp16,
    `rope_table [positions, 64]` fp32, `input_row_offsets [B + 1]` and
    `cache_lengths [B]` uint32, `k_blocks [pages, 1, layers, 128, 1, 128]`
    int8 and `k_scales [pages, 1, layers, 128, 1, 1]` fp16 (written),
    `index_lut [B, pages]` uint32, then `layer_idx`. Parameters `ratio` (1
    or 2) and `epsilon`."""

    @staticmethod
    def execute[
        ratio: Int, epsilon: Float32
    ](
        latent: Some[Input & Tensor],
        wk: Some[Input & Tensor],
        k_norm_weight: Some[Input & Tensor],
        rope_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        k_scales: Some[MutableInput & Tensor],
        index_lut: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(latent), TileTensorable)
        comptime assert conforms_to(type_of(wk), TileTensorable)
        comptime assert conforms_to(type_of(k_norm_weight), TileTensorable)
        comptime assert conforms_to(type_of(rope_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(index_lut), TileTensorable)
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(index_lut).rank == 2
        comptime name = "attention.csa.indexer.key_store"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = _dim[0](cache_lengths)
        if _dim[0](latent) == 0 or batch == 0:
            return
        if (
            _dim[1](latent) != CSA_INDEX_LATENT
            or _dim[0](wk) != _D
            or _dim[1](wk) != CSA_INDEX_LATENT
            or _dim[0](k_norm_weight) != _D
            or _dim[1](rope_table) != GLM53_INDEX_ROPE_DIM
            or _dim[0](input_row_offsets) != batch + 1
            or _dim[3](k_blocks) != GLM53_INDEX_PAGE
            or _dim[5](k_blocks) != _D
            or Int(layer_idx) >= _dim[2](k_blocks)
        ):
            raise Error(
                name,
                ": latent [T, 512], wk [128, 512], k_norm_weight [128],",
                " rope_table [positions, 64], offsets [B + 1] and k_blocks",
                " [pages, 1, layers, 128, 1, 128] disagree",
            )
        csa_index_key_store[ratio](
            ctx,
            latent.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            wk.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_norm_weight.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            rope_table.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_blocks.to_tile_tensor[.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            k_scales.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            index_lut.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            _dim[1](index_lut),
            _dim[2](k_blocks),
            Int(layer_idx),
            epsilon,
        )


@extensibility.register("attention.csa.indexer.q_prepare", DRAGONFLY)
struct CsaIndexerQPrepare:
    """Rotates the index queries and scales the head weights
    (`csa_index_q_prepare`).

    Outputs `q_rot [T, 32, 128]` fp16 and `qs [T, 32]` fp32. Values: `q [T,
    4096]` fp16, `head_weights [T, 32]` fp16, `rope_table [positions, 64]`
    fp32, `input_row_offsets [B + 1]` and `cache_lengths [B]` uint32."""

    @staticmethod
    def execute(
        q_rot: Some[Output & Tensor],
        qs: Some[Output & Tensor],
        q: Some[Input & Tensor],
        head_weights: Some[Input & Tensor],
        rope_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_rot), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(head_weights), TileTensorable)
        comptime assert conforms_to(type_of(rope_table), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(q_rot).rank == 3
        comptime name = "attention.csa.indexer.q_prepare"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var total = _dim[0](q)
        var batch = _dim[0](cache_lengths)
        if total == 0 or batch == 0:
            return
        if (
            _dim[1](q) != _H * _D
            or _dim[0](q_rot) != total
            or _dim[1](q_rot) != _H
            or _dim[2](q_rot) != _D
            or _dim[0](head_weights) != total
            or _dim[1](head_weights) != _H
            or _dim[0](qs) != total
            or _dim[1](qs) != _H
            or _dim[1](rope_table) != GLM53_INDEX_ROPE_DIM
            or _dim[0](input_row_offsets) != batch + 1
        ):
            raise Error(
                name,
                ": q [T, 4096], head_weights [T, 32], q_rot [T, 32, 128],",
                " qs [T, 32] and offsets [B + 1] disagree",
            )
        csa_index_q_prepare(
            ctx,
            q_rot.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            qs.to_tile_tensor[.float32]().as_unsafe_any_origin().unsafe_ptr(),
            q.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            head_weights.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            rope_table.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
        )


@extensibility.register("attention.csa.indexer.score_topk", DRAGONFLY)
struct CsaIndexerScoreTopk:
    """Scores and selects for the compressed-key indexer
    (`csa_index_score_topk`).

    Output `selected [T, 512]` int32: the kept keys' closing positions, -1
    after them. Values: `q_rot [T, 32, 128]` fp16, `qs [T, 32]` fp32,
    `input_row_offsets [B + 1]` uint32, `k_blocks` int8 and `k_scales` fp16
    (as `attention.csa.indexer.key_store`; read only), `cache_lengths [B]`,
    `index_lut [B, pages]`, `max_prompt_length [1]` and `max_cache_length
    [1]` (uint32, on the host), then `layer_idx`. Parameters `ratio` (1 or
    2) and `top_k` (512)."""

    @staticmethod
    def execute[
        ratio: Int, top_k: Int
    ](
        selected: Some[Output & Tensor],
        q_rot: Some[Input & Tensor],
        qs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        k_scales: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        index_lut: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(selected), TileTensorable)
        comptime assert conforms_to(type_of(q_rot), TileTensorable)
        comptime assert conforms_to(type_of(qs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(k_blocks), TileTensorable)
        comptime assert conforms_to(type_of(k_scales), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(index_lut), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert conforms_to(type_of(max_cache_length), TileTensorable)
        comptime assert type_of(k_blocks).rank == 6
        comptime assert type_of(index_lut).rank == 2
        comptime assert top_k == CSA_INDEX_TOPK, "the select keeps 512 keys"
        comptime assert ratio == 1 or ratio == 2, "compression ratio 1 or 2"
        comptime name = "attention.csa.indexer.score_topk"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var total_q = _dim[0](q_rot)
        var batch = _dim[0](cache_lengths)
        if total_q == 0 or batch == 0:
            return
        if (
            _dim[1](q_rot) != _H
            or _dim[2](q_rot) != _D
            or _dim[0](qs) != total_q
            or _dim[1](qs) != _H
            or _dim[0](selected) != total_q
            or _dim[1](selected) != top_k
            or _dim[0](input_row_offsets) != batch + 1
            or Int(layer_idx) >= _dim[2](k_blocks)
        ):
            raise Error(
                name,
                ": q_rot [T, 32, 128], qs [T, 32], selected [T, 512] and",
                " offsets [B + 1] disagree",
            )
        var max_prompt = Int(
            max_prompt_length.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(0)[]
        )
        var max_cache = Int(
            max_cache_length.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_offset(0)[]
        )
        csa_index_score_topk[ratio](
            ctx,
            selected.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            q_rot.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            qs.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_blocks.to_tile_tensor[.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_scales.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            index_lut.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            total_q,
            max_prompt,
            max_cache,
            _dim[1](index_lut),
            _dim[2](k_blocks),
            Int(layer_idx),
        )
