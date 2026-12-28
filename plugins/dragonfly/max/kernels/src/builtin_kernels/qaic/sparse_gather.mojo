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
"""Sparse row gather: DMA an index-selected tile of rows into a dense tile.

UDMA has no indexed-gather descriptor, so every gathered row costs one
descriptor issued by the DMA thread. When `coalesce` is set, a run of rows
that are adjacent in the source (the 4 tokens of a selected k-pool, or a
dense run of queries) folds into one 2-D descriptor instead. It is off by
default: a token-granular top-k rarely has adjacent rows.

Sentinel indices (< 0) and the tail rows past `num_rows` load `fill_row`
rather than being skipped, so every row of the destination tile holds finite
cache data. Skipping them would leave stale VTCM in the tile, and a NaN there
survives the softmax mask in P*V because 0 * NaN is NaN.
"""

from std.sys import size_of

from algorithm.bisect import bisect_left
from qaic_max.dma import DMAOps


comptime GATHER_ALT_ROW_FLAG: Int = 1 << 30
"""Marks a physical row of a `GatherSource`'s second cache (`two_bases`)."""


struct GatherSource[
    page_size: Int,
    base_origin: ImmOrigin,
    table_origin: ImmOrigin,
    physical: Bool = False,
    two_bases: Bool = False,
](TrivialRegisterPassable):
    """Maps a logical row index to the byte offset of that row in DDR.

    Flat sources (`page_size == 0`) hold row `i` at `i * row_stride_bytes`.
    Paged sources hold it at row `i % page_size` of page
    `page_table[i // page_size]`. `page_size` is comptime because the DMA
    thread splits every gathered row by it. With `physical`, the index is
    already a physical row of the paged cache, `page * page_size + offset`
    (the B200 sparse MLA encoding), so row `i` is row `i % page_size` of page
    `i // page_size` and `page_table` is not read. With `two_bases` (physical
    only), a row with `GATHER_ALT_ROW_FLAG` set is a physical row of a second
    cache of the same layout, `alt_delta_bytes` from `base`, so one key list
    can name rows of two caches.
    """

    comptime paged = Self.page_size > 0

    var base: ImmPointer[UInt8, Self.base_origin]
    var row_stride_bytes: Int

    # Read by the DMA thread on every row, so keep it in VTCM.
    var page_table: ImmPointer[UInt32, Self.table_origin]
    var page_stride_bytes: Int
    # The second cache's byte offset from `base`; read only with `two_bases`.
    var alt_delta_bytes: Int

    @inline(.always)
    def __init__(
        out self,
        base: ImmPointer[UInt8, Self.base_origin],
        row_stride_bytes: Int,
        page_table: ImmPointer[UInt32, Self.table_origin],
        page_stride_bytes: Int,
        alt_delta_bytes: Int = 0,
    ):
        self.base = base
        self.row_stride_bytes = row_stride_bytes
        self.page_table = page_table
        self.page_stride_bytes = page_stride_bytes
        self.alt_delta_bytes = alt_delta_bytes

    @inline(.always)
    def row_offset_bytes(self, row: Int) -> Int:
        comptime assert Self.page_size >= 0, "page_size must be non-negative"
        comptime assert (
            not Self.two_bases or Self.physical
        ), "two_bases names physical rows"
        comptime if Self.paged:
            # Unsigned so a power-of-two page splits by shift and mask with no
            # sign fixup; callers resolve sentinels before reaching here.
            debug_assert(row >= 0, "row must be a resolved logical row")
            comptime if Self.two_bases:
                if row & GATHER_ALT_ROW_FLAG != 0:
                    var page, in_page = divmod(
                        UInt(row & (GATHER_ALT_ROW_FLAG - 1)),
                        UInt(Self.page_size),
                    )
                    return (
                        self.alt_delta_bytes
                        + Int(page) * self.page_stride_bytes
                        + Int(in_page) * self.row_stride_bytes
                    )
            var page, in_page = divmod(UInt(row), UInt(Self.page_size))
            comptime if Self.physical:
                return (
                    Int(page) * self.page_stride_bytes
                    + Int(in_page) * self.row_stride_bytes
                )
            return (
                Int(self.page_table.unsafe_offset(page)[])
                * self.page_stride_bytes
                + Int(in_page) * self.row_stride_bytes
            )
        else:
            return row * self.row_stride_bytes


@inline(.always)
def _src_offset_bytes[
    page_size: Int
](
    src: GatherSource[page_size, ...],
    row_ids: ImmPointer[Int32, _],
    r: Int,
    num_rows: Int,
    fill_off: Int,
) -> Int:
    if r >= num_rows:
        return fill_off
    var id = Int(row_ids.unsafe_offset(r)[])
    return fill_off if id < 0 else src.row_offset_bytes(id)


@inline(.always)
def gather_rows[
    dtype: DType,
    page_size: Int,
    //,
    tile_rows: Int,
    row_elems: Int,
    dst_row_stride_elems: Int = row_elems,
    coalesce: Bool = False,
    load_tail: Bool = True,
](
    thread_id: UInt32,
    src: GatherSource[page_size, ...],
    row_ids: ImmPointer[Int32, _],
    num_rows: Int,
    dst: MutPointer[Scalar[dtype], _],
    fill_row: Int = 0,
) -> UInt32:
    """Submits the DMAs that gather `tile_rows` rows into `dst`.

    Destination row `r` receives source row `row_ids[r]`. Call from the DMA
    thread only. Nothing is waited on here: the final descriptor is an
    ordering point, so waiting on the returned handle covers the whole tile.

    Parameters:
        dtype: Element type of the rows.
        page_size: Rows per page of `src`, or 0 for a flat source.
        tile_rows: Rows in the destination tile.
        row_elems: Elements copied per row.
        dst_row_stride_elems: Elements between destination rows.
        coalesce: Fold source-adjacent runs into one 2-D descriptor.
        load_tail: Load `fill_row` into the rows past `num_rows`. A caller
            that zeroes those rows itself before reading the tile passes
            False, which skips their descriptors; `num_rows` must then be
            positive.

    Args:
        thread_id: The calling (DMA) thread's ID.
        src: Source rows in DDR.
        row_ids: Logical row index per destination row; negative means none.
        num_rows: Valid entries of `row_ids`; later rows load `fill_row`.
        dst: Destination tile, normally in VTCM.
        fill_row: Logical row loaded for sentinel and tail rows; non-negative.

    Returns:
        The handle of the final descriptor.
    """
    comptime assert tile_rows > 0, "tile_rows must be positive"
    comptime assert row_elems <= dst_row_stride_elems, "dst rows overlap"
    comptime elem_bytes = size_of[dtype]()
    comptime row_bytes = row_elems * elem_bytes
    comptime dst_stride_bytes = dst_row_stride_elems * elem_bytes

    var dst_bytes = dst.unsafe_bitcast[UInt8]()
    var handle: UInt32 = 0
    var emitted = False
    var fill_off = src.row_offset_bytes(fill_row)
    var off = _src_offset_bytes(src, row_ids, 0, num_rows, fill_off)
    var rows = tile_rows
    comptime if not load_tail:
        debug_assert(num_rows > 0, "gather_rows: no row to load")
        rows = min(num_rows, tile_rows)
    var r = 0
    while r < rows:
        var run_start = r
        var run_off = off
        r += 1
        while r < rows:
            off = _src_offset_bytes(src, row_ids, r, num_rows, fill_off)
            comptime if not coalesce:
                break
            if off != run_off + (r - run_start) * src.row_stride_bytes:
                break
            r += 1

        var is_final = r == rows
        handle = DMAOps.submit_2d_region(
            thread_id,
            src.base.unsafe_offset(run_off),
            dst_bytes.unsafe_offset(run_start * dst_stride_bytes),
            UInt32(r - run_start),
            UInt32(row_bytes),
            UInt32(dst_stride_bytes),
            UInt32(src.row_stride_bytes),
            is_final,
            emitted,
            0,
        )
        emitted = True
    return handle


@inline(.always)
@__allow_legacy_any_origin_fields
def leading_valid_rows(
    row_ids: Pointer[Int32, MutUnsafeAnyOrigin], count: Int
) -> Int:
    """Returns how many of the first `count` ids precede the first sentinel.

    The k-pooled indexer packs a row's valid positions first and pads with
    -1 (`mla_kpool_expand_topk`), as B200's sparse MLA reads it (its
    `sparse_topk_lengths`), so the row needs no per-entry test and no
    rewrite: a binary search for the first negative id.
    """
    return bisect_left(
        count,
        lambda (i: Int) {row_ids} -> Bool: row_ids.unsafe_offset(i)[] >= 0,
    )


@inline(.always)
def two_cache_rows[
    split: Int, count: Int
](row_ids: Pointer[Int32, MutUnsafeAnyOrigin]) -> Int:
    """Compacts a two-cache row list in place and returns its valid rows.

    Entries `[0, split)` name rows of the first cache and `[split, count)`
    rows of the second, each part with its valid rows first. The second
    part's valid rows move to follow the first part's, flagged with
    `GATHER_ALT_ROW_FLAG` for a `two_bases` `GatherSource`. The caller keeps
    the word before `row_ids` for the second cache's byte offset.

    The first part's rows are reversed: a sliding window lists its rows
    newest first, and ascending rows of one page coalesce into one
    descriptor. The order of the keys does not change the attention.
    """
    var first = leading_valid_rows(row_ids, split)
    var second = leading_valid_rows(row_ids.unsafe_offset(split), count - split)
    for j in range(first // 2):
        var low = row_ids.unsafe_offset(j)[]
        row_ids.unsafe_offset(j)[] = row_ids.unsafe_offset(first - 1 - j)[]
        row_ids.unsafe_offset(first - 1 - j)[] = low
    for j in range(second):
        row_ids.unsafe_offset(first + j)[] = row_ids.unsafe_offset(
            split + j
        )[] | Int32(GATHER_ALT_ROW_FLAG)
    return first + second
