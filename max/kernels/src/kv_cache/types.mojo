# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""
This module contains the types for the key-value cache APIs.

The module includes structs implementing several different types of
KV caches.

This module defines two traits that define the roles of the different structs

- `KVCacheT`: Defines the interface for a single (key or value) cache.
- `KVCollectionT`: Defines the interface for a pair of caches (keys and values).
"""

from std.math import align_up
from max.gpu.host import DeviceContext
from max.gpu.host.nvidia.tma import (
    TensorMapL2Promotion,
    TensorMapSwizzle,
)
from max.gpu.memory import (
    CacheEviction,
    cp_async_bulk_tensor_shared_cluster_global_elect,
)
from layout import (
    DefaultEngine,
    TensorEngine,
    ComptimeInt,
    Coord,
    TensorLayout,
    TileTensor,
    coord,
    row_major,
)
from layout.tma_async import (
    SharedMemBarrier,
    SplitLastDimTMATensorTile,
    TMATensorTile,
    _gather4_box_width,
    create_split_tma,
    create_tensor_tile,
    create_tma_tile_gather4,
)
from layout.layout import RowMajorLayout, Layout as InternalLayout
from layout.coord import Coord, DynamicCoord, Idx

from std.collections import OptionalReg
from std.utils import Index
from std.utils.coord import dyn_coord
from std.sys import size_of
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import ceildiv


@inline(.always)
def swizzle_granularity[dtype: DType, swizzle_mode: TensorMapSwizzle]() -> Int:
    """Returns the TMA swizzle granularity measured in elements of `dtype`.

    The granularity is the swizzle mode's byte width divided by the size of a
    single `dtype` element, yielding the number of contiguous elements that one
    swizzle atom covers.

    Parameters:
        dtype: The element dtype whose byte size scales the swizzle byte width
            into an element count.
        swizzle_mode: The TMA swizzle mode whose byte width determines the
            granularity.
    """
    comptime sg = swizzle_mode.bytes() // size_of[dtype]()
    return sg


@inline(.always)
def scale_align_elems[dtype: DType]() -> Int:
    """Scales per 16-byte unit, and so the granularity a flat scale TMA may
    START a copy at.

    A TMA's global start address must be 16-byte aligned. In a flat `1 x N`
    scale view a key index IS the innermost coordinate, so that requirement
    lands on the key index itself -- unlike a K tile, whose row is a whole
    `depth`-wide key and is therefore always aligned.

    Parameters:
        dtype: Scale element type.

    Returns:
        Number of scales per 16-byte unit.
    """
    return 16 // size_of[Scalar[dtype]]()


@inline(.always)
def flat_scale_window[dtype: DType, TILE: Int]() -> Int:
    """Scales a flat scale TMA box STAGES for a `TILE`-key tile.

    One alignment unit wider than the tile, because a caller whose tile base is
    not 16-byte aligned rounds it down and skips the residual. One unit
    suffices -- the residual is strictly less than one.

    Parameters:
        dtype: Scale element type.
        TILE: Keys per tile.

    Returns:
        Scales staged per box.
    """
    return TILE + scale_align_elems[dtype]()


@inline(.always)
def create_flat_scale_tma_tile[
    dtype: DType, BOX: Int
](
    ctx: DeviceContext,
    ptr: Pointer[Scalar[dtype], _],
    rows: Int,
) raises -> TMATensorTile[dtype, coord[1, BOX]]:
    """Builds a flat `1 x rows` TMA descriptor with a `BOX`-wide box.

    A TMA descriptor's global strides must be 16-byte multiples, which for a
    row-major `1 x rows` view means `rows % 4 == 0` -- not something a
    block-strided pool or a ragged key total guarantees. Pads the OUTER stride
    rather than the extent: a dimension of extent 1 never uses its stride to
    address, so the pad is free, where padding the extent would declare rows
    the allocation does not own and let TMA read past it. The extent stays
    exact, so TMA still zero-fills past the last real scale.

    Parameters:
        dtype: Scale element type.
        BOX: Scales per box.

    Args:
        ctx: Device context used to create the TMA descriptor.
        ptr: Base of the scale pool.
        rows: Exact number of addressable scales.

    Returns:
        The TMA descriptor.
    """
    comptime pad = scale_align_elems[dtype]()
    var scale_tensor = TileTensor(
        ptr,
        InternalLayout(
            Coord(Idx[1], rows), Coord(ceildiv(rows, pad) * pad, Idx[1])
        ),
    )
    return create_tensor_tile[
        coord[1, BOX],
        swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        __desc_shape=coord[1, BOX],
    ](ctx, scale_tensor)


def _check_tma_block_count(total_blocks: Int) raises:
    """Refuses a split descriptor whose block coordinate leaves 32 bits.

    A TMA coordinate is signed 32-bit, and `OOBFill.NONE` turns a negative
    block into a silently zero-filled tile. This is the split descriptors'
    counterpart of the flat one's row span check.

    Args:
        total_blocks: Blocks the descriptor spans.
    """
    if total_blocks >= 1 << 31:
        raise Error(
            t"paged KV pool of {total_blocks} blocks exceeds the signed 32-bit"
            t" TMA block coordinate"
        )


@inline(.always)
def create_paged_scale_tma_tile[
    dtype: DType, BOX: Int
](
    ctx: DeviceContext,
    ptr: Pointer[Scalar[dtype], _],
    total_blocks: Int,
    rows_per_block: Int,
    block_stride: Int,
) raises -> TMATensorTile[dtype, coord[1, BOX]]:
    """Builds a `total_blocks x rows_per_block` scale descriptor.

    The paged counterpart of :func:`create_flat_scale_tma_tile`, and the same
    descriptor type: a tile is one row of one block either way, so only the
    global extents and the coordinate differ.

    Addressed as (block, row-in-block) rather than as one flat run because a
    flat row index is a SIGNED 32-bit TMA coordinate over a span that grows
    with the whole KV slab -- `slab_bytes / size_of[scale]` -- not with this
    leaf's share of it. A shared-slab allocator hands a small-page leaf
    millions of blocks, and that product leaves 32 bits while the slab is still
    an ordinary size. Split, the two coordinates are bounded by the block count
    and by a block's own rows, neither of which tracks total cache memory.

    `rows_per_block` is the page, not the block pitch: only `page_size` of a
    block's `num_layers * page_size` scales belong to this layer, and they are
    contiguous, so the layer rides in `ptr` and the rest is stride. Declaring
    the pitch instead would run the last block's extent past the allocation by
    the layer's own offset.

    Parameters:
        dtype: Scale element type.
        BOX: Scales per box.

    Args:
        ctx: Device context used to create the TMA descriptor.
        ptr: Base of this layer's scales in block 0.
        total_blocks: Blocks the scale pool holds.
        rows_per_block: This layer's scales in one block.
        block_stride: Scales between consecutive blocks.

    Returns:
        The TMA descriptor.
    """
    _check_tma_block_count(total_blocks)
    var scale_tensor = TileTensor(
        ptr,
        InternalLayout(
            Coord(total_blocks, rows_per_block), Coord(block_stride, Idx[1])
        ),
    )
    return create_tensor_tile[
        coord[1, BOX],
        swizzle_mode=TensorMapSwizzle.SWIZZLE_NONE,
        __desc_shape=coord[1, BOX],
    ](ctx, scale_tensor)


@inline(.always)
def create_flat_kv_tma_tile[
    dtype: DType, //, BN: Int, BK: Int, swizzle_mode: TensorMapSwizzle
](
    ctx: DeviceContext,
    ptr: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    rows: Int,
    heads: Int,
    depth: Int,
    out res: SplitLastDimTMATensorTile[
        dtype, coord[1, BN, 1, BK], swizzle_mode
    ],
) raises:
    """Builds the one-block form of the split KV descriptor.

    A contiguous or ragged buffer has no blocks, so it declares a single one
    spanning every row and is addressed at block 0 -- which is what
    `MHAOperand.kv_tma_coords` returns by default. The type matches
    `PagedKVCache.create_paged_tma_tile` so a consumer that takes either needs
    one code path rather than two.

    Parameters:
        dtype: Element type.
        BN: Rows per tile.
        BK: Depth per tile, a multiple of the swizzle granularity.
        swizzle_mode: TMA swizzle for the innermost dimension.

    Args:
        ctx: Device context used to create the TMA descriptor.
        ptr: Base of the buffer.
        rows: Total rows.
        heads: KV heads.
        depth: Head size.

    Returns:
        The TMA descriptor.
    """
    comptime assert (
        BK % swizzle_granularity[dtype, swizzle_mode]()
    ) == 0, "BK must be a multiple of swizzle granularity"
    var kv_tensor = TileTensor(
        ptr,
        InternalLayout(
            Coord(1, rows, heads, depth),
            Coord(rows * heads * depth, heads * depth, depth, Idx[1]),
        ),
    )
    res = create_tensor_tile[
        res.tile_shape,
        swizzle_mode=swizzle_mode,
        __tile_shape=res.tile_shape,
        __desc_shape=res.desc_shape,
    ](ctx, kv_tensor)


@inline(.always)
def padded_depth[
    dtype: DType, swizzle_mode: TensorMapSwizzle, depth: Int
]() -> Int:
    """Aligns `depth` up to the nearest multiple of the swizzle granularity.

    The returned depth is the smallest value greater than or equal to `depth`
    that is evenly divisible by `swizzle_granularity[dtype, swizzle_mode]`,
    ensuring the inner dimension satisfies TMA swizzle alignment requirements.

    Parameters:
        dtype: The element dtype used to convert the swizzle byte width into an
            element-count granularity.
        swizzle_mode: The TMA swizzle mode whose byte width determines the
            alignment granularity.
        depth: The inner-dimension depth in elements to align upward.
    """
    comptime padded_depth = align_up(
        depth, swizzle_mode.bytes() // size_of[dtype]()
    )
    return padded_depth


@inline(.always)
def _kv_cache_out_slot[
    drop_list: Array[Int, _], kv_cache_rank: Int, flat_rank: Int, i: Int
]() -> Int:
    """Returns the output slot that source dimension `i` maps to.

    Source dimensions are visited innermost-first, so `i` lands one slot
    below every kept dimension outside it. `Coord` is heterogeneous and only
    accepts compile-time indices, so this slot has to be a parameter rather
    than a counter carried across loop iterations.

    Parameters:
        drop_list: Source dimensions that are not represented in the output.
        kv_cache_rank: Rank of the output shape.
        flat_rank: Rank of the source tensor.
        i: The source dimension being placed.

    Returns:
        The index into the output shape and strides.
    """
    var kept_outside = 0
    comptime for j in range(i + 1, flat_rank):
        comptime if j not in drop_list:
            kept_outside += 1
    return kv_cache_rank - 1 - kept_outside


@inline(.always)
def _compute_kv_cache_dynamic_shape_strides[
    dtype: DType, //, kv_cache_rank: Int, drop_list: Array[Int, _]
](blocks: TileTensor[dtype, ...], page_stride: Int = -1) -> Tuple[
    DynamicCoord[.int64, kv_cache_rank],
    DynamicCoord[.int64, kv_cache_rank],
]:
    """Collapses `blocks` to the shape and strides one cache view addresses.

    The dropped dimensions (`kv_idx` and `layer_idx`) are folded into the
    pointer offset instead, so they must not appear in the result.

    Parameters:
        dtype: Element type of `blocks`.
        kv_cache_rank: Rank of the cache view being addressed.
        drop_list: Source dimensions folded into the pointer offset.

    Args:
        blocks: The whole block tensor, before any dimension is dropped.
        page_stride: Distance in elements from one page to the next, or -1 for
            the packed distance implied by the dimensions inside a page.

    Returns:
        The shape and strides of the cache view.
    """
    var kv_cache_shape = DynamicCoord[.int64, kv_cache_rank]()
    var kv_cache_strides = DynamicCoord[.int64, kv_cache_rank]()
    var stride = 1
    # Plain `Int`s: a `DynamicCoord` element is not `Intable`, so the asserts
    # below cannot read them back.
    var packed_page_stride = 0
    var row_stride = 0

    comptime for i in reversed(range(blocks.flat_rank)):
        var dim = Int(blocks.dim[i]())

        # Skip dimensions in the drop list (kv_idx and layer_idx).
        comptime if i not in drop_list:
            comptime out_index = _kv_cache_out_slot[
                drop_list, kv_cache_rank, blocks.flat_rank, i
            ]()
            kv_cache_shape[out_index] = rebind[
                kv_cache_shape.element_types[out_index]
            ](Int64(dim))
            kv_cache_strides[out_index] = rebind[
                kv_cache_strides.element_types[out_index]
            ](Int64(stride))
            comptime if out_index == 0:
                packed_page_stride = stride
            comptime if out_index == 1:
                row_stride = stride

        stride *= dim

    # Padding lands in the page stride and nowhere else: no stride within a
    # page moves.
    if page_stride >= 0:
        # `PagedKVCache._stride()` divides this by the row, so it must divide
        # exactly.
        debug_assert(
            row_stride > 0 and page_stride % row_stride == 0,
            "page_stride must be a whole number of rows",
        )
        debug_assert(
            page_stride >= packed_page_stride,
            "page_stride below the packed distance would overlap pages",
        )
        kv_cache_strides[0] = rebind[kv_cache_strides.element_types[0]](
            Int64(page_stride)
        )

    return (kv_cache_shape, kv_cache_strides)


@inline(.always)
def _make_cache_tt[
    dtype: DType,
    ResultLayout: TensorLayout,
    rank: Int,
    Engine: TensorEngine,
](
    ptr: Pointer[Scalar[dtype], _],
    shape: DynamicCoord[.int64, rank],
    strides: DynamicCoord[.int64, rank],
) -> TileTensor[
    dtype,
    InternalLayout[
        shape_types=ResultLayout._shape_types,
        stride_types=ResultLayout._stride_types,
    ],
    ptr.origin,
    Engine=Engine,
]:
    """Construct a TileTensor from a pointer and `Coord` shape/strides.

    Static dims in ResultLayout are left at their compile-time values;
    dynamic dims are filled from the `Coord` arguments.
    """
    comptime ConcLayout = InternalLayout[
        shape_types=ResultLayout._shape_types,
        stride_types=ResultLayout._stride_types,
    ]
    var shape_c = Coord[*ConcLayout.shape_types]()
    var stride_c = Coord[*ConcLayout.stride_types]()
    comptime for i in range(rank):
        comptime if not shape_c.element_types[i].is_static_value:
            shape_c[i] = rebind[shape_c.element_types[i]](
                rebind[Int64](shape[i])
            )
        comptime if not stride_c.element_types[i].is_static_value:
            stride_c[i] = rebind[stride_c.element_types[i]](
                rebind[Int64](strides[i])
            )
    return TileTensor[dtype, ConcLayout, ptr.origin, Engine=Engine](
        ptr=ptr, layout=ConcLayout(shape_c, stride_c)
    )


@inline(.always)
def _as_cache_tt[
    ResultLayout: TensorLayout,
    Engine: TensorEngine,
](tt: TileTensor[address_space=.generic, ...]) -> TileTensor[
    tt.dtype,
    InternalLayout[
        shape_types=ResultLayout._shape_types,
        stride_types=ResultLayout._stride_types,
    ],
    tt.origin,
    Engine=Engine,
]:
    """Views `tt` through a cache field's layout type.

    `ResultLayout`'s runtime dimensions are read from `tt`. Its static
    dimensions and strides are fixed by the cache's parameters, so `tt` must
    already match them; that is checked with `debug_assert`.
    """
    comptime rank = ResultLayout.rank
    comptime assert (
        tt.flat_rank == rank
    ), "tensor rank must match the cache layout's rank"

    var shape = DynamicCoord[.int64, rank]()
    var strides = DynamicCoord[.int64, rank]()
    comptime for i in range(rank):
        var dim = Int64(tt.dim[i]())
        var stride = Int64(tt.dynamic_stride(i))
        comptime if ResultLayout._shape_types[i].is_static_value:
            debug_assert(
                Int(dim) == ResultLayout.static_shape[i],
                "tensor dimension does not match the cache's static shape",
            )
        comptime if ResultLayout._stride_types[i].is_static_value:
            debug_assert(
                Int(stride) == ResultLayout.static_stride[i],
                "tensor stride does not match the cache's static stride",
            )
        shape[i] = rebind[shape.element_types[i]](dim)
        strides[i] = rebind[strides.element_types[i]](stride)

    return _make_cache_tt[tt.dtype, ResultLayout, rank, Engine=Engine](
        tt.ptr, shape, strides
    )


struct KVCacheStaticParams(Equatable, TrivialRegisterPassable):
    """Compile-time shape parameters shared across all layers of a KV cache.

    Groups the attention-head count and per-head size that are fixed for the
    entire model lifetime, along with the Multi-head Latent Attention flag that
    changes the KV layout from two caches (K + V) to one (K only).

    A split cache (`v_head_size > 0`) also has one plane, but each row packs a
    key of `k_head_size()` columns and then a value of `v_head_size` columns.
    `head_size` stays the row pitch, so row arithmetic is unchanged; value
    accesses add `v_col_base()` to the column.
    """

    var num_heads: Int
    var head_size: Int
    var is_mla: Bool
    var fp8_tail_size: Int
    var v_head_size: Int

    def __init__(
        out self,
        num_heads: Int,
        head_size: Int,
        is_mla: Bool = False,
        fp8_tail_size: Int = 0,
        v_head_size: Int = 0,
    ):
        """
        Initialize KVCacheStaticParams.
        Args:
            num_heads (Int): Number of attention heads.
            head_size (Int): Size of each attention head.
            is_mla (Bool, optional): Whether to use Multi-Linear Attention (MLA) mode.
                If true, we only store k cache. If False, we store k and v cache.
                Defaults to False.
            fp8_tail_size (Int, optional): Trailing bytes of a packed NVFP4
                row that hold unscaled FP8 values instead of E2M1 pairs. They
                have no scales, so they do not count towards the scale row.
                Defaults to 0.
            v_head_size (Int, optional): Width of the value packed after the
                key in each row of a split cache, whose `head_size` is the
                key and value widths summed. Defaults to 0, a cache whose key
                and value each fill a `head_size` row of their own plane.
        """
        self.num_heads = num_heads
        self.head_size = head_size
        self.is_mla = is_mla
        self.fp8_tail_size = fp8_tail_size
        self.v_head_size = v_head_size

    def is_split(self) -> Bool:
        """Whether each row packs a key and a value of different widths."""
        return self.v_head_size > 0

    def num_planes(self) -> Int:
        """The planes a block holds: two (K and V), or one for an MLA latent
        or a split cache's packed rows."""
        return 1 if self.is_mla or self.is_split() else 2

    def k_head_size(self) -> Int:
        """The key's width, which is the whole row unless the cache is split."""
        return self.head_size - self.v_head_size

    def v_col_base(self) -> Int:
        """The column the value starts at within a row of its cache view."""
        return self.k_head_size() if self.is_split() else 0

    def nvfp4_row_elems(self) -> Int:
        """The logical elements of a packed NVFP4 row: two per packed byte,
        plus one per FP8 tail byte."""
        return 2 * (self.head_size - self.fp8_tail_size) + self.fp8_tail_size


# Explicit 1D TileTensor layout that lets the compiler prove flat_rank == 1,
# bypassing the typed-layout alias chain where the compiler can't
# simplify TypeList[_Flattened[...]].length to 1.
comptime _1d_tt_layout = InternalLayout[
    shape_types=Coord[Int64].element_types,
    stride_types=Coord[ComptimeInt[1]].element_types,
]

comptime _2d_row_major_tt_layout = InternalLayout[
    shape_types=Coord[Int64, Int64].element_types,
    stride_types=Coord[Int64, ComptimeInt[1]].element_types,
]


# ---- Paged KV cache sub-tile helpers ----------------------------------------


def kv_sub_tile_rows(tile_BN: Int, page_size: Int) -> Int:
    """Sub-tile row count for a TMA load of `tile_BN` rows.

    When `page_size` is zero (non-paged) or at least `tile_BN`, returns
    `tile_BN` (no splitting). Otherwise returns `page_size`, so that each
    sub-tile TMA load stays within one page.

    Args:
        tile_BN: Total number of rows in the tile to copy.
        page_size: KV cache page size in rows; `0` means non-paged.
    """
    if page_size <= 0 or page_size >= tile_BN:
        return tile_BN
    return page_size


def kv_num_sub_tiles(tile_BN: Int, page_size: Int) -> Int:
    """Number of sub-tile TMA copies needed for `tile_BN` rows.

    Args:
        tile_BN: Total number of rows in the V tile to copy.
        page_size: KV cache page size in rows; `0` means non-paged.
    """
    return tile_BN // kv_sub_tile_rows(tile_BN, page_size)


# Swizzle-atom / core-matrix row count. Mirrors `_SWIZZLE_ATOM_ROWS` in
# `layout/tma_async.mojo` and `_CM_NUM_ROWS` in `layout/tensor_core_async.mojo`
# (module-private there): the canonical MMA core matrix is 8 rows tall and the
# SWIZZLE_128B 8-row swizzle tile is exactly one atom. The chunk-inner
# (row-major-atoms) rank-5 fold splits a page's `box_rows` into
# `box_rows / _SWIZZLE_ATOM_ROWS` atom-rows.
comptime _SWIZZLE_ATOM_ROWS = 8


@inline(.always)
def _kv_fold_base_ok(bk: Int, gran: Int, head_size: Int) -> Bool:
    """Shared SM100 depth-chunk-fold geometry gate.

    Single source of truth for the `base_ok` condition used by BOTH
    `kv_tma_fold_chunks` (comptime) and `FA4Config.{k,v}_row_major()` (the
    runtime config accessors). The fold is well-defined only when the contiguous
    depth `bk` is a whole number of swizzle atoms (`gran`), spans at least two of
    them (something to fold), and tiles the full `head_size` exactly (so the
    folded descriptor's `[head_size // gran, gran]` chunk axis is well-formed).

    Takes plain runtime `Int`s (not comptime params) so the runtime accessors
    can call it (a `def` method cannot feed `self.field` into a comptime param);
    when all args are comptime it folds to a comptime `Bool`."""
    return bk % gran == 0 and bk // gran >= 2 and head_size % bk == 0


@inline(.always)
def kv_tma_fold_chunks[
    dtype: DType,
    swizzle_mode: TensorMapSwizzle,
    *,
    BK: Int,
    head_size: Int,
    box_rows: Int,
    smem_BN: Int,
    page_size: Int,
    row_major: Bool = False,
]() -> Int:
    """Single source of truth for the SM100 depth-chunk TMA-fold predicate.

    When a K/V tile's contiguous depth `BK` spans
    `num_chunks = BK // swizzle_granularity >= 2` (e.g. bf16 `BK=128`,
    `SWIZZLE_128B`, `gran=64` -> 2 chunks), the per-chunk TMA loop in
    `PagedRowIndices._tma_copy_kv_impl` can be replaced by ONE rank-4
    `cp.async.bulk.tensor` that folds the depth-chunk dimension into an extra,
    non-innermost box dim. This returns `num_chunks` (the fold factor) when that
    rewrite is byte-equivalent, and `1` (no fold = current per-chunk behavior)
    otherwise.

    The fold is byte-equivalent to the per-chunk loop ONLY when the folded box's
    per-chunk SMEM stride (`box_rows * gran`) equals the producer chunk stride
    (`smem_BN * gran`), i.e. `box_rows == smem_BN`, AND the tile occupies a
    single page (`pages_per_iter == 1`, encoded as `page_size == 0` or
    `page_size >= box_rows`). Both conditions are checked here so a caller cannot
    request an illegal fold. The fold is a pure producer-side instruction-count
    rewrite: it writes byte-identical SMEM to the loop, so it is correct for both
    the K-major (K) and mn-major (V) consumers: the caller just supplies the
    side-correct `smem_BN` (K: `k_rows_per_cta`; V: `tile_rows = BN //
    num_v_sub_tiles`).

    The folded rank-4 descriptor reshapes the full gmem `head_size` into a
    `[head_size // gran, gran]` chunk axis, so the fold requires
    `head_size % BK == 0` (which implies `head_size % gran == 0`, the builder's
    requirement, and that each per-stage `BK`-wide window tiles `head_size`
    exactly). This rejects unaligned head dims (e.g. `head_size=127` padded to
    `BK=128`) where the descriptor's chunk axis would be ill-defined.

    Returning the same comptime value to both the descriptor builder and the issue
    site is what keeps the baked descriptor rank and the issue-time coord rank from
    drifting.

    Parameters:
        dtype: The KV element dtype (drives swizzle granularity).
        swizzle_mode: The TMA swizzle mode (drives swizzle granularity).
        BK: The tile's contiguous depth per stage (K: `BK0`; V: `v_cols_per_cta`).
        head_size: The descriptor's full gmem depth (the cache `head_size`); the
            fold's chunk axis spans this, so it must satisfy `head_size % BK == 0`.
        box_rows: The TMA box's row count (`kv_sub_tile_rows(tile_rows, page_size)`).
        smem_BN: The SMEM depth-chunk stride in rows (K: `smem_BN` arg to
            `tma_copy_k`; V: `tile_rows`).
        page_size: KV cache page size (`0` = non-paged).
        row_major: When `True`, predicate the chunk-inner (row-major-atoms) rank-5
            fold, which lets a tile span MULTIPLE pages (one TMA per page). The
            rank-5 descriptor box sets the chunk/atom-row SMEM strides, so the
            chunk-outer fold's `box_rows == smem_BN` and single-page requirements
            do not apply; instead `box_rows` must split into swizzle-atom rows.
            `False` (default) predicates today's chunk-outer rank-4 fold.

    Returns:
        The fold factor: `num_chunks` when foldable, else `1`.
    """
    comptime gran = swizzle_mode.bytes() // size_of[dtype]()
    comptime num_chunks = BK // gran
    comptime pages_per_iter_is_one = page_size == 0 or page_size >= box_rows
    # Shared geometry gate (single source of truth, also used by
    # `FA4Config.{k,v}_row_major()`): BK % gran == 0, >= 2 chunks, head_size % BK.
    comptime base_ok = _kv_fold_base_ok(BK, gran, head_size)
    # The chunk-inner (row_major) rank-5 fold drops the single-page /
    # `box_rows == smem_BN` requirements (its descriptor box sets the SMEM
    # strides) but needs `box_rows` to split into swizzle-atom rows; the default
    # chunk-outer rank-4 fold needs `box_rows == smem_BN` and a single page.
    comptime geometry_ok = (
        box_rows % _SWIZZLE_ATOM_ROWS
        == 0 if row_major else (box_rows == smem_BN and pages_per_iter_is_one)
    )
    comptime if base_ok and geometry_ok:
        return num_chunks
    else:
        return 1


struct PagedRowIndices[
    BN: Int,
    page_size: Int,
    pair_cta: Bool = False,
    is_leader: Bool = True,
](Copyable):
    """Pre-computed physical row indices for a BN-row range of paged KV cache.

    `BN` is V's tile row count. `MHAOperand.populate` (or its
    `PagedKVCache` override) fills indices for the full `BN` range (so
    V can reuse them); K's TMA (`tma_copy_k`) covers only a subset
    when `pair_cta=True` (the `BN/2` rows owned by this CTA). The K
    half is selected at comptime from `Self.is_leader`: when
    `num_pages >= 2` the peer shifts its index into `rows[]` by
    `num_pages/2`; when `num_pages == 1` (e.g. `page_size >= BN`) the
    peer reuses `rows[0]` but adds `BN/2` to the issued row.

    When `page_size >= BN` (or `page_size == 0` for non-paged), stores a
    single entry: zero overhead compared to a single `row_idx` call.

    Under `pair_cta=True`, K's TMA covers `num_pages // 2` entries
    (the CTA-rank-specific half) when `num_pages >= 2`, or the full
    single entry when `num_pages == 1`; V's TMA covers all `num_pages`.
    Storage is sized to V (`num_pages = BN / eff_page`) regardless of
    `pair_cta`: K populates the full range so V can reuse the rows
    without any lazy LUT lookup.

    Parameters:
        BN: V's tile row count; the total number of rows the V-side TMA covers.
        page_size: KV cache page size in rows; `0` means non-paged.
        pair_cta: When `True`, two CTAs share the K-side TMA work and each
            covers `BN / 2` rows (defaults to `False`).
        is_leader: When `pair_cta` is `True`, selects the first (`True`) or
            second (`False`) half of K rows for this CTA (defaults to `True`).
    """

    comptime eff_page: Int = kv_sub_tile_rows(Self.BN, Self.page_size)
    # One entry per sub-tile page, sized to V's full range so both
    # K and V share the same buffer.
    comptime num_pages: Int = Self.BN // Self.eff_page
    comptime cta_group = 2 if Self.pair_cta else 1

    var rows: Array[UInt32, Self.num_pages]

    @inline(.always)
    def __init__(out self):
        self.rows = Array[UInt32, Self.num_pages](uninitialized=True)

    @inline(.always)
    def get_row(self, offset: UInt32) -> UInt32:
        """Physical row for an arbitrary offset within the BN range.

        For sub-tile loads: `get_row(sub_tile_idx * eff_page)`.
        For depth-512 V: `get_row(pv_stage * BK1)` avoids re-reading the LUT.
        To carve a whole sub-range LUT rather than one row, use `sub_rows`.
        Requires the base `kv_row` that was passed to `populate` to be
        page-aligned (guaranteed by mask alignment).

        Args:
            offset: A row offset within the `BN`-row range, in elements.
        """
        comptime if Self.num_pages == 1:
            return self.rows[0] + offset
        else:
            # Select with a comptime-indexed chain rather than
            # `self.rows[<runtime>]`. A dynamic index into the inline array
            # forces it to addressable memory, which in a warp-specialized
            # kernel materializes as a `.local` stack frame in the load warp
            # (measured: a 32-byte `__local_depot` with 16 `st.local` in the
            # SM100 FA4 shared-key kernels). `num_pages` is `BN / page_size`
            # -- 2 at the shipping `page_size=128` -- so the chain is a couple
            # of `selp`s, and it folds away entirely when the caller's offset
            # is comptime, which every sub-tile call site's is.
            var page = offset // UInt32(Self.eff_page)
            var row = self.rows[0]
            comptime for i in range(1, Self.num_pages):
                row = self.rows[i] if page == UInt32(i) else row
            return row + (offset % UInt32(Self.eff_page))

    @inline(.always)
    def sub_rows[
        SubBN: Int
    ](self, offset: UInt32) -> PagedRowIndices[
        SubBN, Self.page_size, False, True
    ]:
        """A `SubBN`-row sub-range LUT carved from this tile's rows.

        Replaces a second `populate` for any sub-tile the caller already
        covered with one: a global lookup-table read plus, when the sub-range
        base is not page-aligned, the `row_idx` divmod that `populate`'s
        general arm carries.

        The sub-range base need NOT be page-aligned -- `get_row` supplies the
        intra-page `tok_in_block` term itself. The only requirement is the one
        the parent `populate` already ran under: its own base must be
        `eff_page`-aligned, which `base_alignment` promises. That is what makes
        this safe where a fresh `populate` at a `SubBN`-strided base is not:
        such a base inherits no alignment promise from the tile, so it needs a
        `gcd(base_alignment, SubBN)` walk-alignment to stay off `populate`'s
        page-aligned fast arm.

        The result is always single-CTA (`pair_cta=False`): a sub-range is a
        V-side object, and `pair_cta`'s K-half selection belongs to the parent,
        whose `rows[]` already spans V's full `BN` range either way.

        Parameters:
            SubBN: Row count of the sub-range; must divide `BN`.

        Args:
            offset: Row offset of the sub-range within the `BN`-row tile.
        """
        comptime assert (
            Self.BN % SubBN == 0
        ), "sub_rows: SubBN must divide the parent tile's BN"
        comptime Sub = PagedRowIndices[SubBN, Self.page_size, False, True]
        debug_assert(
            Int(offset) + SubBN <= Self.BN,
            "sub_rows: sub-range runs past the parent tile's BN rows",
        )
        var out = Sub()
        comptime for p in range(Sub.num_pages):
            out.rows[p] = self.get_row(offset + UInt32(p * Sub.eff_page))
        return out^

    @inline(.always)
    def _tma_copy_kv_impl[
        dtype: DType,
        tile_shape: Coord,
        desc_shape: Coord,
        //,
        *,
        is_k: Bool,
        needs_partial: Bool,
        num_v_sub_tiles: Int = 1,
        v_sub_tile_idx: Int = 0,
        smem_BN: Int = Self.BN,
        eviction_policy: CacheEviction = CacheEviction.EVICT_NORMAL,
        num_iters: Int = -1,
        oob_fill_pages: Bool = False,
        fold_chunks: Int = 1,
        row_major: Bool = False,
    ](
        self,
        tma_op: TMATensorTile[dtype, tile_shape, desc_shape, True],
        stage_base: MutPointer[Scalar[dtype], _, address_space=.shared],
        ref[AddressSpace.shared] mbar: SharedMemBarrier,
        *,
        kv_head_idx: UInt32,
        elect: Int32,
        valid_pages: UInt32,
        depth_offset: UInt32 = 0,
    ):
        """Shared TMA-issue body for `tma_copy_k` and `tma_copy_v`.

        `is_k=True` emits the K-side subset (pair-CTA-aware index/intra-page
        offsets, `smem_BN` depth-chunk stride); `is_k=False` emits the V-side
        sub-tile defined by `num_v_sub_tiles` / `v_sub_tile_idx`.

        `num_v_sub_tiles` and `v_sub_tile_idx` apply only when `is_k=False`;
        `smem_BN` applies only when `is_k=True`. The wrappers always pass
        `valid_pages` (named `num_valid_pages` for V and `k_num_valid_pages`
        for K in their public signatures); it is only consulted when
        `needs_partial=True`.

        `oob_fill_pages` (only consulted when `needs_partial=True`): when
        True, after dispatching the `valid_pages` valid-block TMAs, also
        dispatch deliberately out-of-bounds TMAs for the remaining
        `[valid_pages, pages_per_iter)` page slots. With `OOBFill.NONE`
        (the default for our descriptors, see
        `max/mojo/max/gpu/host/nvidia/tma.mojo:431`), OOB coordinates
        return 0, so the corresponding SMEM rows are zero-initialized.
        This is required by callers whose downstream MMA reads the full
        `pages_per_iter` row range regardless of mask, e.g. depth-512
        FA4's `O += P * V` reads the full BN V-tile so masked rows must
        contain 0 (not stale `+inf`/`NaN` from prior compute) to avoid
        `0 * non-finite = NaN` propagation. Callers opting in MUST set
        `expect_bytes` to the full (non-partial) byte count, since every
        `pages_per_iter * num_depth_chunks` TMA arrives at the mbar.
        """
        comptime swizzle_gran = desc_shape.element_types[2].static_value
        comptime num_depth_chunks = ceildiv(
            tile_shape.element_types[2].static_value, swizzle_gran
        )

        comptime tile_rows = (
            (Self.BN // 2 if Self.pair_cta else Self.BN) if is_k else (
                Self.BN // num_v_sub_tiles
            )
        )
        comptime tma_per_issue_rows = kv_sub_tile_rows(
            tile_rows, Self.page_size
        )
        comptime pages_per_iter = tile_rows // tma_per_issue_rows
        # Anti-drift: the descriptor's box row count MUST equal the per-issue
        # row count derived here. Each of the `pages_per_iter` issues below
        # transfers the DESCRIPTOR's whole box, so a descriptor built without
        # the paging split paired with a page-split issue loop over-delivers by
        # `pages_per_iter` -- `expect_bytes` then under-counts, the mbarrier
        # transaction count underflows into the next phase, and the consumer's
        # ring accounting desyncs into a hang (SM100 FA4 Layout-E, where the V
        # box row source is a reduction chunk rather than the whole tile).
        comptime assert (
            tile_shape.element_types[0].static_value == tma_per_issue_rows
        ), (
            "kv TMA descriptor box rows must equal the issue-site per-issue"
            " rows; a descriptor whose box was not split by page_size was"
            " paired with a page-split issue loop"
        )
        comptime effective_iters = (
            pages_per_iter if num_iters == -1 else num_iters
        )
        comptime idx_offset_ct: Int = (
            (
                Self.num_pages // 2 if Self.pair_cta
                and not Self.is_leader
                and Self.num_pages >= 2 else 0
            ) if is_k else (
                v_sub_tile_idx * pages_per_iter if Self.num_pages
                >= num_v_sub_tiles else 0
            )
        )
        comptime intra_page_row_ct: Int = (
            (
                Self.BN // 2 if Self.pair_cta
                and not Self.is_leader
                and Self.num_pages == 1 else 0
            ) if is_k else (
                v_sub_tile_idx * tile_rows if Self.num_pages
                < num_v_sub_tiles else 0
            )
        )
        comptime smem_j_stride_rows = smem_BN if is_k else tile_rows
        comptime dispatch_start = 1 if (is_k and Self.is_leader) else 0

        # Depth-chunk TMA fold (SM100 / B200, K-only). When `fold>=2`, one rank-4
        # `cp.async.bulk.tensor` (built with a rank-4 descriptor by the matching
        # `create_split_tma[..., fold_chunks=fold]` call) replaces the per-chunk
        # `for j` loop. The descriptor's box already spans all `fold` chunks with a
        # per-chunk SMEM stride of `tma_per_issue_rows * gran`, so byte-equivalence
        # requires `tma_per_issue_rows == smem_j_stride_rows` and `pages_per_iter==1`.
        # `fold` must also equal `num_depth_chunks` (the box covers every chunk).
        comptime fold = fold_chunks
        comptime assert fold == 1 or (
            fold == num_depth_chunks
            and (
                # Chunk-inner rank-5 fold: the descriptor box sets the
                # chunk/atom-row SMEM strides, so it lifts the chunk-outer
                # fold's `box_rows == smem_j_stride_rows` + single-page
                # requirements; it needs `box_rows` to split into atom-rows.
                (row_major and tma_per_issue_rows % _SWIZZLE_ATOM_ROWS == 0)
                or (
                    not row_major
                    and tma_per_issue_rows == smem_j_stride_rows
                    and pages_per_iter == 1
                )
            )
        ), (
            "kv TMA fold requires fold == num_depth_chunks; the chunk-outer"
            " (rank-4) fold additionally requires box_rows =="
            " smem_j_stride_rows and pages_per_iter == 1 (the chunk-inner"
            " row_major rank-5 fold lifts both but needs box_rows divisible by"
            " the swizzle-atom row count); a folded descriptor was paired with"
            " an unfoldable issue-site geometry"
        )

        var desc_ptr = Pointer(to=tma_op.descriptor).unsafe_bitcast[NoneType]()

        comptime if needs_partial:
            # valid_pages is always in [1, pages_per_iter]; the dispatch loop
            # skips _p == 0 (impossible since valid_pages >= 1) and relies on
            # fall-through for _p == pages_per_iter (full count) so each leaf
            # call is a non-partial, straight-line unroll. K-leader skips _p
            # == 0 explicitly (dispatch_start == 1); V and K-peer rely on the
            # `if` check.
            comptime for _p in range(dispatch_start, pages_per_iter):
                if UInt32(_p) == valid_pages:
                    comptime if _p > 0:
                        self._tma_copy_kv_impl[
                            is_k=is_k,
                            needs_partial=False,
                            num_v_sub_tiles=num_v_sub_tiles,
                            v_sub_tile_idx=v_sub_tile_idx,
                            smem_BN=smem_BN,
                            eviction_policy=eviction_policy,
                            num_iters=_p,
                            fold_chunks=fold_chunks,
                            row_major=row_major,
                        ](
                            tma_op,
                            stage_base,
                            mbar,
                            kv_head_idx=kv_head_idx,
                            elect=elect,
                            valid_pages=valid_pages,
                            depth_offset=depth_offset,
                        )
                    comptime if oob_fill_pages:
                        # Issue OOB TMAs for the remaining `[_p,
                        # pages_per_iter)` page slots. The TMA descriptor
                        # is built with `OOBFill.NONE`, which writes 0
                        # for any OOB coordinate. The row coord is
                        # negative, so the whole box lies before row 0
                        # whatever the tensor's extent. A large positive
                        # coord stops being OOB once the block-row count
                        # passes it: a 725k-page, 6-layer pool has 1.1e9
                        # rows, so row 2^30 is a live page whose bytes
                        # reach P@V. Each OOB TMA still arrives at `mbar`
                        # with its byte count, so the caller's
                        # `expect_bytes` MUST cover the full
                        # `pages_per_iter * num_depth_chunks` issues.
                        comptime _OOB_ROW: Int = -(1 << 30)
                        comptime for _q in range(_p, pages_per_iter):
                            comptime if fold >= 2 and row_major:
                                # One rank-5 chunk-inner TMA per OOB page slot.
                                # Page-outer SMEM base spans the full per-page
                                # chunk-inner block (num_depth_chunks *
                                # tma_per_issue_rows * gran). Coord is fast-first
                                # (gran, in-atom-row, chunk-base, atom_row, head);
                                # atom_row = _OOB_ROW (< 0, so the whole box is
                                # before atom-row 0) and OOBFill.NONE zero-fills
                                # this page slot.
                                comptime smem_off_oob_rm = (
                                    _q
                                    * num_depth_chunks
                                    * tma_per_issue_rows
                                    * swizzle_gran
                                )
                                cp_async_bulk_tensor_shared_cluster_global_elect[
                                    cta_group=Self.cta_group,
                                    eviction_policy=eviction_policy,
                                ](
                                    stage_base.unsafe_offset(smem_off_oob_rm),
                                    desc_ptr,
                                    mbar.unsafe_ptr(),
                                    (
                                        Idx[0],
                                        Idx[0],
                                        Int(depth_offset) // swizzle_gran,
                                        _OOB_ROW,
                                        Int(kv_head_idx),
                                    ),
                                    elect,
                                )
                            elif fold >= 2:
                                # One rank-4 TMA folds all `fold` depth chunks.
                                # SMEM base for this page slot (chunk dim is the
                                # box's slowest dim, stride tma_per_issue_rows*gran
                                # == smem_j_stride_rows*gran). Coord is fast-first
                                # (gran, head, row, chunk); chunk-base =
                                # depth_offset // gran selects this stage's window
                                # over the full-head_size chunk axis, gran coord 0.
                                comptime smem_off_oob_f = (
                                    _q * tma_per_issue_rows * swizzle_gran
                                )
                                cp_async_bulk_tensor_shared_cluster_global_elect[
                                    cta_group=Self.cta_group,
                                    eviction_policy=eviction_policy,
                                ](
                                    stage_base.unsafe_offset(smem_off_oob_f),
                                    desc_ptr,
                                    mbar.unsafe_ptr(),
                                    (
                                        Idx[0],
                                        _OOB_ROW,
                                        Int(depth_offset) // swizzle_gran,
                                        Int(kv_head_idx),
                                    ),
                                    elect,
                                )
                            else:
                                comptime for j in range(num_depth_chunks):
                                    comptime smem_off_oob = (
                                        j * smem_j_stride_rows * swizzle_gran
                                        + _q * tma_per_issue_rows * swizzle_gran
                                    )
                                    cp_async_bulk_tensor_shared_cluster_global_elect[
                                        cta_group=Self.cta_group,
                                        eviction_policy=eviction_policy,
                                    ](
                                        stage_base.unsafe_offset(smem_off_oob),
                                        desc_ptr,
                                        mbar.unsafe_ptr(),
                                        (
                                            Int(depth_offset)
                                            + j * swizzle_gran,
                                            Int(kv_head_idx),
                                            _OOB_ROW,
                                        ),
                                        elect,
                                    )
                    return
        comptime for _p in range(effective_iters):
            comptime src_idx = idx_offset_ct + _p
            comptime if fold >= 2 and row_major:
                # One rank-5 chunk-inner TMA writes this whole multi-atom-row
                # page in chunk-inner SMEM order (off(ar,c) =
                # ar*num_chunks*CM*gran + c*CM*gran). Page-outer SMEM base spans
                # the full per-page chunk-inner block (num_depth_chunks *
                # tma_per_issue_rows * gran). Coord is fast-first
                # (gran, in-atom-row, chunk-base, atom_row, head): atom_row =
                # row // CM (row is CM-aligned by page alignment), the box covers
                # all CM rows of each atom-row and `fold` chunks, and chunk-base =
                # depth_offset // gran selects this stage's window over the
                # full-head_size chunk axis. Validated by
                # test_kv_rowmajor_fold_spike.mojo.
                comptime smem_off_rm = (
                    _p * num_depth_chunks * tma_per_issue_rows * swizzle_gran
                )
                var row_rm = Int(self.rows[src_idx]) + intra_page_row_ct
                debug_assert(
                    row_rm % _SWIZZLE_ATOM_ROWS == 0,
                    (
                        "row_major fold: page row must be swizzle-atom-aligned"
                        " for the rank-5 atom-row coordinate"
                    ),
                )
                cp_async_bulk_tensor_shared_cluster_global_elect[
                    cta_group=Self.cta_group, eviction_policy=eviction_policy
                ](
                    stage_base.unsafe_offset(smem_off_rm),
                    desc_ptr,
                    mbar.unsafe_ptr(),
                    (
                        Idx[0],
                        Idx[0],
                        Int(depth_offset) // swizzle_gran,
                        row_rm // _SWIZZLE_ATOM_ROWS,
                        Int(kv_head_idx),
                    ),
                    elect,
                )
            elif fold >= 2:
                # One rank-4 TMA folds all `fold` depth chunks for this page.
                # SMEM base = _p * tma_per_issue_rows * gran (chunk dim is the
                # box's slowest dim with stride tma_per_issue_rows*gran ==
                # smem_j_stride_rows*gran). Coord is fast-first
                # (gran, head, row, chunk): the descriptor's chunk axis (stride
                # gran) spans the full head_size, so this stage's window is
                # selected by chunk-base = depth_offset // gran while the box
                # covers `fold` chunks; the gran coord is 0.
                comptime smem_off_f = (_p * tma_per_issue_rows * swizzle_gran)
                cp_async_bulk_tensor_shared_cluster_global_elect[
                    cta_group=Self.cta_group, eviction_policy=eviction_policy
                ](
                    stage_base.unsafe_offset(smem_off_f),
                    desc_ptr,
                    mbar.unsafe_ptr(),
                    (
                        Idx[0],
                        Int(self.rows[src_idx]) + intra_page_row_ct,
                        Int(depth_offset) // swizzle_gran,
                        Int(kv_head_idx),
                    ),
                    elect,
                )
            else:
                comptime for j in range(num_depth_chunks):
                    comptime smem_off = (
                        j * smem_j_stride_rows * swizzle_gran
                        + _p * tma_per_issue_rows * swizzle_gran
                    )
                    cp_async_bulk_tensor_shared_cluster_global_elect[
                        cta_group=Self.cta_group,
                        eviction_policy=eviction_policy,
                    ](
                        stage_base.unsafe_offset(smem_off),
                        desc_ptr,
                        mbar.unsafe_ptr(),
                        (
                            Int(depth_offset) + j * swizzle_gran,
                            Int(kv_head_idx),
                            Int(self.rows[src_idx]) + intra_page_row_ct,
                        ),
                        elect,
                    )

    @inline(.always)
    def tma_copy_v[
        dtype: DType,
        tile_shape: Coord,
        desc_shape: Coord,
        //,
        *,
        needs_partial: Bool,
        num_v_sub_tiles: Int = 1,
        v_sub_tile_idx: Int = 0,
        eviction_policy: CacheEviction = CacheEviction.EVICT_NORMAL,
        num_iters: Int = -1,
        oob_fill_pages: Bool = False,
        fold_chunks: Int = 1,
        row_major: Bool = False,
    ](
        self,
        tma_op: TMATensorTile[dtype, tile_shape, desc_shape, True],
        stage_base: MutPointer[Scalar[dtype], _, address_space=.shared],
        ref[AddressSpace.shared] mbar: SharedMemBarrier,
        *,
        kv_head_idx: UInt32,
        elect: Int32,
        num_valid_pages: UInt32 = UInt32(Self.num_pages // num_v_sub_tiles),
        depth_offset: UInt32 = 0,
    ):
        """TMA-copy a V sub-tile, with comptime partial switch.

        Consumes pre-populated rows from an earlier `MHAOperand.populate`
        call. In pair_cta mode, that call populates the full `num_pages`
        range (both CTAs' halves) so V can reuse them directly without
        any lazy LUT lookup.

        `num_v_sub_tiles` / `v_sub_tile_idx` select a row sub-range of
        the BN tile when V is split across multiple SMEM slots (e.g.
        depth512's `num_pv_stages=2` split: `BK1 = BN/2` rows per
        slot). Default `(1, 0)` loads the full `Self.BN` rows into a
        single SMEM slot of row stride `Self.BN`: byte-identical to
        fa4's previous behavior.

        With `num_v_sub_tiles > 1`:
        - `v_rows_per_sub_tile = Self.BN // num_v_sub_tiles` is the
          SMEM depth-chunk stride (rows per slot).
        - `v_tma_tile_rows = kv_sub_tile_rows(v_rows_per_sub_tile,
          Self.page_size)` is the TMA's tile-row count per issue.
        - When `Self.num_pages >= num_v_sub_tiles`: sub-tile `s`
          loads `rows[s * v_pages_per_sub_tile .. )`.
        - When `Self.num_pages == 1 < num_v_sub_tiles` (page covers
          the full BN): all sub-tiles share `rows[0]` and add
          `v_sub_tile_idx * v_rows_per_sub_tile` as intra-page row
          offset.

        `needs_partial=False`: comptime-unrolled over `num_iters`
        sub-tile entries (default `v_pages_per_sub_tile`).

        `needs_partial=True`: comptime-unrolls a runtime dispatch that
        tests `num_valid_pages` against each `_p in [1,
        v_pages_per_sub_tile)` and tail-calls the `needs_partial=False`
        form with `num_iters=_p` so the actual TMA issues always emit
        as a straight-line, fully static unroll of exactly
        `num_valid_pages` issues. Callers must guarantee
        `1 <= num_valid_pages <= v_pages_per_sub_tile`.

        `num_iters` is an internal dispatch knob: `-1` (default) means
        "unroll `v_pages_per_sub_tile` iterations"; any other value
        fully unrolls exactly that many. Only the `needs_partial=True`
        wrapper sets it, when it recurses.

        `oob_fill_pages` (consulted only when `needs_partial=True`):
        when True, after dispatching the `num_valid_pages` valid TMAs,
        also issue OOB TMAs for the remaining
        `[num_valid_pages, v_pages_per_sub_tile)` page slots. The TMA
        descriptor's `OOBFill.NONE` policy zero-fills SMEM for OOB
        coordinates, ensuring the full V-tile region holds finite (0)
        data, required by depth-512 FA4 whose `O += P * V` reads the
        full BN V-tile and would otherwise propagate
        `0 * non-finite = NaN` from uninitialized SMEM (the bug only
        materializes when this is the very first write to the SMEM
        slot, typically `seq_len <= BN` so the only iter is partial).
        Callers opting in MUST predicate `expect_bytes` on the full
        (non-partial) byte count; every
        `v_pages_per_sub_tile * num_depth_chunks` TMA arrives at the
        mbar.

        `fold_chunks` (default `1` = no fold = per-chunk loop) folds the
        `num_depth_chunks` depth columns into ONE rank-4 `cp.async.bulk.tensor`
        when `>= 2`. The caller MUST pass the value returned by
        `kv_tma_fold_chunks` (with V's geometry: `BK=v_cols_per_cta`,
        `box_rows=kv_sub_tile_rows(tile_rows, page_size)`, `smem_BN=tile_rows`
        where `tile_rows = BN // num_v_sub_tiles`) AND build `v_tma_op` with the
        matching `create_split_tma[..., fold_chunks=...]` so the baked descriptor
        rank and the issue-time coord rank agree; a comptime backstop assert in
        `_tma_copy_kv_impl` rejects a fold paired with an unfoldable geometry.
        The fold is a producer-side rewrite that writes byte-identical SMEM, so
        it is correct for V's mn-major consumer.

        `elect` is the raw `Int32` returned by `elect()`. Each
        `cp_async_bulk_tensor_shared_cluster_global_elect` call predicates
        its TMA issue in-PTX on `elect`, so no Mojo-level `if elect != 0:`
        branch is needed here; all lanes follow the same PTX control
        flow and only the elected lane actually issues the TMA.

        Parameters:
            dtype: The KV element dtype.
            tile_shape: The 3D TMA tile shape as a `Coord`.
            desc_shape: The 3D TMA descriptor shape as a `Coord`.
            needs_partial: When `True`, emit a runtime partial-page dispatch
                that tests `num_valid_pages` against each page slot.
            num_v_sub_tiles: Number of V sub-tiles the `BN` tile is split
                across when V spans multiple SMEM slots (defaults to `1`).
            v_sub_tile_idx: Index of the V sub-tile to load, selecting a row
                sub-range of the `BN` tile (defaults to `0`).
            eviction_policy: The L2 cache eviction policy (defaults to
                `CacheEviction.EVICT_NORMAL`).
            num_iters: Internal dispatch knob controlling the unrolled
                iteration count; `-1` means unroll all `v_pages_per_sub_tile`
                entries (defaults to `-1`).
            oob_fill_pages: When `True` with `needs_partial`, issue OOB TMAs
                for the remaining page slots to zero-fill SMEM (defaults to
                `False`).
            fold_chunks: Depth-chunk fold factor; `1` emits a per-chunk loop,
                `>= 2` folds all depth chunks into one rank-4 TMA (defaults to
                `1`).
            row_major: When `True` with `fold_chunks >= 2`, predicates the
                chunk-inner rank-5 fold that spans multiple pages (defaults to
                `False`).

        Args:
            tma_op: The TMA tensor tile descriptor to copy from.
            stage_base: Pointer to the destination SMEM buffer.
            mbar: Shared memory barrier for tracking TMA completion.
            kv_head_idx: The KV cache head index to read from.
            elect: The raw `Int32` from `elect()` used for PTX-level TMA
                issue predication.
            num_valid_pages: Number of valid pages to copy; only consulted
                when `needs_partial` is `True` (defaults to `num_pages //
                num_v_sub_tiles`).
            depth_offset: Offset within the depth dimension, in elements
                (defaults to `0`).
        """
        self._tma_copy_kv_impl[
            is_k=False,
            needs_partial=needs_partial,
            num_v_sub_tiles=num_v_sub_tiles,
            v_sub_tile_idx=v_sub_tile_idx,
            eviction_policy=eviction_policy,
            num_iters=num_iters,
            oob_fill_pages=oob_fill_pages,
            fold_chunks=fold_chunks,
            row_major=row_major,
        ](
            tma_op,
            stage_base,
            mbar,
            kv_head_idx=kv_head_idx,
            elect=elect,
            valid_pages=num_valid_pages,
            depth_offset=depth_offset,
        )

    @inline(.always)
    def tma_copy_k[
        dtype: DType,
        tile_shape: Coord,
        desc_shape: Coord,
        //,
        *,
        needs_partial: Bool,
        smem_BN: Int = Self.BN,
        eviction_policy: CacheEviction = CacheEviction.EVICT_NORMAL,
        num_iters: Int = -1,
        oob_fill_pages: Bool = False,
        fold_chunks: Int = 1,
        row_major: Bool = False,
    ](
        self,
        tma_op: TMATensorTile[dtype, tile_shape, desc_shape, True],
        stage_base: MutPointer[Scalar[dtype], _, address_space=.shared],
        ref[AddressSpace.shared] mbar: SharedMemBarrier,
        *,
        kv_head_idx: UInt32,
        elect: Int32,
        k_num_valid_pages: UInt32 = UInt32(
            Self.num_pages // 2 if Self.pair_cta else Self.num_pages
        ),
        depth_offset: UInt32 = 0,
    ):
        """TMA-copy K-side rows into scattered smem positions.

        K counterpart to `tma_copy_v`. Loops over
        `k_pages_per_cta = num_pages // 2 if pair_cta else num_pages`
        entries, using `self.rows[k_idx_offset_ct + _p_k]` as the source
        row (the index offset is comptime-derived from `Self.is_leader`
        and `Self.pair_cta`). Smem destination packs the K subset into
        the first `k_pages_per_cta` page slots.

        Non-pair-CTA / pair-CTA leader load from entry 0 with no
        intra-page offset; pair-CTA peer with `num_pages >= 2` shifts
        the entry index by `num_pages/2`; pair-CTA peer with
        `num_pages == 1` reuses `rows[0]` but adds `BN/2` to the issued
        row so it covers the second half of the single page.

        `smem_BN` controls the depth-chunk stride: depth-chunk stride
        is `smem_BN * swizzle_gran`. Defaults to `Self.BN` (fa4 layout);
        depth512 passes `Self.BN // 2 = BK1`.

        `fold_chunks` (default `1` = no fold = per-chunk loop) folds the
        `num_depth_chunks` depth chunks into ONE rank-4 `cp.async.bulk.tensor`
        when `>= 2`. The caller MUST pass the value returned by
        `kv_tma_fold_chunks` AND build `k_tma_op` with the matching
        `create_split_tma[..., fold_chunks=...]` so the baked descriptor rank
        and the issue-time coord rank agree; a comptime backstop assert in
        `_tma_copy_kv_impl` rejects a fold paired with an unfoldable geometry.

        `needs_partial=False`: comptime-unrolled over `num_iters`
        entries (default `k_pages_per_cta`); `k_num_valid_pages` is
        unused.

        `needs_partial=True`: comptime-unrolls a runtime dispatch that
        tests `k_num_valid_pages` against each `_p_k in [1,
        k_pages_per_cta)` and tail-calls the `needs_partial=False`
        form with `num_iters=_p_k` so the actual TMA issues always
        emit as a straight-line, fully static unroll of exactly
        `k_num_valid_pages` issues. Callers must guarantee
        `1 <= k_num_valid_pages <= k_pages_per_cta`, or
        `0 <= k_num_valid_pages` when `oob_fill_pages` is set.

        `num_iters` is an internal dispatch knob: `-1` (default) means
        "unroll `k_pages_per_cta` iterations"; any other value fully
        unrolls exactly that many. Only the `needs_partial=True`
        wrapper sets it, when it recurses.

        In non-pair_cta mode, `k_pages_per_cta == num_pages` and the
        comptime offsets are zero: full-range behavior.

        `elect` is the raw `Int32` returned by `elect()`. Each
        `cp_async_bulk_tensor_shared_cluster_global_elect` call predicates
        its TMA issue in-PTX on `elect`, so no Mojo-level `if elect != 0:`
        branch is needed; all lanes follow the same PTX control flow and
        only the elected lane actually issues the TMA.

        Parameters:
            dtype: The KV element dtype.
            tile_shape: The 3D TMA tile shape as a `Coord`.
            desc_shape: The 3D TMA descriptor shape as a `Coord`.
            needs_partial: When `True`, emit a runtime partial-page dispatch
                that tests `k_num_valid_pages` against each page slot.
            smem_BN: The SMEM depth-chunk stride in rows (defaults to `Self.BN`).
            eviction_policy: The L2 cache eviction policy (defaults to
                `CacheEviction.EVICT_NORMAL`).
            num_iters: Internal dispatch knob controlling the unrolled
                iteration count; `-1` means unroll all `k_pages_per_cta`
                entries (defaults to `-1`).
            oob_fill_pages: When `True` with `needs_partial`, also issue
                out-of-bounds (zero-filling) TMAs for the page slots past
                `k_num_valid_pages`, so the copy always delivers the full
                per-CTA byte count. Callers that set it must expect the full
                byte count, and may then pass `k_num_valid_pages == 0`
                (defaults to `False`).
            fold_chunks: Depth-chunk fold factor; `1` emits a per-chunk loop,
                `>= 2` folds all depth chunks into one rank-4 TMA (defaults to
                `1`).
            row_major: When `True` with `fold_chunks >= 2`, predicates the
                chunk-inner rank-5 fold that spans multiple pages (defaults to
                `False`).

        Args:
            tma_op: The TMA tensor tile descriptor to copy from.
            stage_base: Pointer to the destination SMEM buffer.
            mbar: Shared memory barrier for tracking TMA completion.
            kv_head_idx: The KV cache head index to read from.
            elect: The raw `Int32` from `elect()` used for PTX-level TMA
                issue predication.
            k_num_valid_pages: Number of valid pages to copy; only consulted
                when `needs_partial` is `True` (defaults to `num_pages // 2` if
                `pair_cta` else `num_pages`).
            depth_offset: Offset within the depth dimension, in elements
                (defaults to `0`).
        """
        self._tma_copy_kv_impl[
            is_k=True,
            needs_partial=needs_partial,
            smem_BN=smem_BN,
            eviction_policy=eviction_policy,
            num_iters=num_iters,
            oob_fill_pages=oob_fill_pages,
            fold_chunks=fold_chunks,
            row_major=row_major,
        ](
            tma_op,
            stage_base,
            mbar,
            kv_head_idx=kv_head_idx,
            elect=elect,
            valid_pages=k_num_valid_pages,
            depth_offset=depth_offset,
        )


@inline(.always)
def _populate_via_row_idx[
    BN: Int,
    page_size: Int,
    pair_cta: Bool,
    is_leader: Bool,
    FuncType: def(UInt32, UInt32) -> UInt32,
](
    batch_idx: UInt32, base_kv_row: UInt32, row_idx_fn: FuncType
) -> PagedRowIndices[BN, page_size, pair_cta, is_leader]:
    """Scalar-loop fallback shared by `MHAOperand.populate` and
    `KVCacheT.populate`. Calls `row_idx_fn` once per sub-tile page,
    populating the full `num_pages` range so V (and pair-CTA peers) can
    consume it without any lazy LUT lookup. The `PagedKVCache` override
    replaces `populate` with a SIMD LUT load and does not call this
    helper.
    """
    comptime Result = PagedRowIndices[BN, page_size, pair_cta, is_leader]
    var result = Result()
    comptime for i in range(Result.num_pages):
        result.rows[i] = row_idx_fn(
            batch_idx, base_kv_row + UInt32(i * Result.eff_page)
        )
    return result^


trait KVCacheT(DevicePassable, TrivialRegisterPassable):
    """Trait for different KVCache types and implementations.

    Represents a single (key or value) cache.
    """

    comptime dtype: DType
    comptime Engine: TensorEngine
    comptime cache_lengths_engine: TensorEngine
    comptime kv_params: KVCacheStaticParams
    comptime page_size_: Int
    comptime scale_dtype: DType
    comptime quantization_enabled: Bool = False
    comptime quantization_granularity: Int = 1

    @inline(.always)
    def block_paged_storage[
        tile_size: Int,
    ](
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> Self.Engine.StorageType[
        Self.dtype, MutAnyOrigin, AddressSpace.generic
    ]:
        ...

    def cache_lengths_nd(
        self,
    ) -> TileTensor[
        .uint32,
        _1d_tt_layout,
        ImmAnyOrigin,
        Engine=Self.cache_lengths_engine,
    ]:
        """Returns the cache lengths as a TileTensor."""
        ...

    def cache_length(self, batch_idx: Int) -> Int:
        """Returns the length of the cache for a given batch index."""
        ...

    def load[
        width: Int,
        output_dtype: DType = Self.dtype,
    ](self, bs: Int, head_idx: Int, tok_idx: Int, head_dim_idx: Int) -> SIMD[
        output_dtype, width
    ]:
        """Loads an element from the given index."""
        ...

    def store(
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
        val: SIMD[Self.dtype, ...],
    ):
        """Stores an element at the given index."""
        ...

    def store_scale[
        scales_dtype: DType = Self.scale_dtype, width: Int = 1
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
        scales: SIMD[scales_dtype, width],
    ):
        """Stores the quantization scales at the given index."""
        ...

    def load_scale[
        width: Int
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
    ) -> SIMD[
        Self.scale_dtype, width
    ]:
        """Loads the quantization scales from the given index."""
        ...

    def load_quantized[
        width: Int
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
    ) -> SIMD[
        Self.dtype, width
    ]:
        """Loads a quantized element from the given index."""
        ...

    def empty_cache(self) -> Bool:
        """Returns true if the cache_lengths for all requests is 0,
        false otherwise."""
        ...

    def max_prompt_length(self) -> UInt32:
        """Returns the maximum sequence length across all batches of the current
        request."""
        ...

    def max_context_length(self) -> UInt32:
        """Returns the maximum cache length used across all batches of the
        current request."""
        ...

    @inline(.always)
    def block_paged_ptr[
        tile_size: Int
    ](
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Returns a pointer to the KVCache block at the given index.

        Paged KVCache implementations must have a block_size which is a multiple of the
        and greater than the layout's first dimension.
        """
        ...

    @inline(.always)
    def scales_block_paged_ptr(
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> MutPointer[Scalar[Self.scale_dtype], MutAnyOrigin]:
        """Returns a pointer to the scales block at the requested indices."""
        ...

    @inline(.always)
    def scales_raw_ptr(
        self,
    ) -> MutPointer[Scalar[Self.scale_dtype], MutAnyOrigin]:
        """Returns the base pointer to the scales tensor.

        For PagedKVCache with quantization enabled, this returns the raw
        base pointer of the scales TileTensor. For caches without
        quantization, returns a null pointer.
        """
        ...

    @always_inline
    def blocks_raw_ptr(
        self,
    ) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Returns the base pointer to the K/V blocks tensor.

        Combined with `get_tma_row`, this lets a caller address a row
        without a lookup-table indirection: element
        `(virtual_row, head_idx, head_dim_idx)` sits at
        `blocks_raw_ptr() + virtual_row * (kv_params.num_heads *
        kv_params.head_size) + head_idx * kv_params.head_size +
        head_dim_idx`, where `virtual_row = get_tma_row(encoded_index)`.
        """
        ...

    @staticmethod
    def max_tile_size() -> Int:
        """Returns the maximum tile size for the KVCache."""
        ...

    @inline(.always)
    def num_kv_rows(self) -> Int:
        """Returns the total number of virtual rows in this KV cache view.

        For paged caches this accounts for the paging stride:
        ``(total_blocks - 1) * stride + page_size``.
        """
        ...

    @inline(.always)
    def row_idx(self, batch_idx: UInt32, start_tok_idx: UInt32) -> UInt32:
        """Returns the row idx when viewing the memory as a matrix."""
        ...

    @inline(.always)
    def scale_row_idx(self, batch_idx: UInt32, start_tok_idx: UInt32) -> UInt32:
        """Returns the row idx of a token's scale in the SCALE pool.

        Deliberately not derivable from `row_idx`: a paged cache indexes its
        scales through `scales_lookup_table`, a separate member that only
        DEFAULTS to `lookup_table`, and the scale pool carries its own block
        stride. Reusing `row_idx` reads the wrong block whenever a caller
        supplies a distinct scales LUT.
        """
        ...

    @inline(.always)
    def kv_tma_coords(
        self, batch_idx: UInt32, tok_idx: UInt32
    ) -> Tuple[Int32, Int32]:
        """The `(row_in_block, block)` coordinate of a token's KV tile.

        Defaults to the flat form -- the whole pool as one block -- which is
        what a contiguous cache wants. A paged cache overrides it: its pool
        spans the entire KV allocation, so folding the block into the row
        gives a coordinate that grows with total cache memory and leaves the
        signed 32-bit TMA coordinate. Mirrors :meth:`scale_tma_coords`.

        Args:
            batch_idx: Batch entry to address.
            tok_idx: Token within the entry.

        Returns:
            The row within the block, and the block.
        """
        return (Int32(self.row_idx(batch_idx, tok_idx)), Int32(0))

    @inline(.always)
    def scale_tma_coords(
        self, batch_idx: UInt32, start_tok_idx: UInt32
    ) -> Tuple[Int32, Int32]:
        """The `(row, block)` coordinate of a token's scale tile.

        Defaults to the flat form -- the whole pool as one block -- which is
        what a contiguous scale buffer wants. A paged cache overrides it: its
        pool spans the entire KV allocation, so folding the block into the row
        gives a coordinate that grows with total cache memory and leaves the
        signed 32-bit TMA coordinate.

        Args:
            batch_idx: Batch entry to address.
            start_tok_idx: First token of the tile, within the entry.

        Returns:
            The row, and the block.
        """
        comptime align = scale_align_elems[Self.scale_dtype]()
        return (
            Int32(
                self.scale_row_idx(batch_idx, start_tok_idx)
                & ~UInt32(align - 1)
            ),
            Int32(0),
        )

    @inline(.always)
    def populate[
        BN: Int,
        base_alignment: Int,
        pair_cta: Bool = False,
        is_leader: Bool = True,
    ](self, batch_idx: UInt32, base_kv_row: UInt32) -> PagedRowIndices[
        BN, Self.page_size_, pair_cta, is_leader
    ]:
        """Populate a full `PagedRowIndices[BN, ...]` for a BN-row tile.

        `base_alignment` is a comptime promise that
        `base_kv_row % base_alignment == 0` at runtime, typically
        `mask.start_column_alignment[...]()`. The `PagedKVCache`
        override uses it to pick the largest legal SIMD chunk for its
        LUT vector load and to skip the intra-page divmod when
        `base_alignment % page_size == 0`.

        Default: scalar loop over `num_pages` calls to `row_idx`. The
        `PagedKVCache` override replaces this with a single aligned
        SIMD load against the lookup table.
        """

        def _row(batch_idx: UInt32, start_tok_idx: UInt32) {imm} -> UInt32:
            return self.row_idx(batch_idx, start_tok_idx)

        return _populate_via_row_idx[BN, Self.page_size_, pair_cta, is_leader](
            batch_idx, base_kv_row, _row
        )

    @inline(.always)
    def get_tma_row(self, encoded_index: Int32) -> Int32:
        """Convert an encoded sparse index to a physical TMA row.

        For paged caches the encoded index is
        ``physical_block * page_size + offset`` and this method returns
        ``physical_block * stride + offset``. Non-paged caches return
        the encoded index unchanged.
        """
        ...

    @inline(.always)
    def sparse_tma_row(self, batch_idx: UInt32, logical_index: Int32) -> Int32:
        """Returns the TMA row of a sparse selection's logical token, or `-1`.

        Default: `row_idx`, with a negative (unused) slot staying `-1`. The
        `PagedKVCache` override also maps a slot whose page is unallocated to
        `-1`.

        Args:
            batch_idx: Batch entry the selection belongs to.
            logical_index: Token position within the entry, or `-1`.

        Returns:
            The row `get_tma_row` would return for the slot's physical index,
            or `-1`.
        """
        if logical_index < 0:
            return -1
        return Int32(self.row_idx(batch_idx, UInt32(logical_index)))

    @inline(.always)
    def create_paged_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int = padded_depth[
            Self.dtype, swizzle_mode, Self.kv_params.head_size
        ](),
        pool_row_tokens: Int = 1,
    ](self, ctx: DeviceContext) raises -> SplitLastDimTMATensorTile[
        Self.dtype, coord[1, BN, 1, BK], swizzle_mode
    ]:
        """Creates the split `(block, row_in_block)` TMA tile for this cache.

        The counterpart of :meth:`create_tma_tile`, addressed by
        :meth:`kv_tma_coords`. The flat descriptor folds the block into the
        row, and that product spans the whole allocation rather than this
        cache's share of it, so it leaves the signed 32-bit TMA coordinate on
        a large pool.

        Its box is one swizzle span deep, as the flat descriptor's is, so a
        row wider than the swizzle is copied a span at a time.

        `pool_row_tokens > 1` views each run of that many token rows as one
        row, for a key spread over consecutive tokens (GLM-5.3-Flash's
        k-pooled indexer cache). Rows are then keys, not tokens."""
        ...

    @inline(.always)
    def create_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int = padded_depth[
            Self.dtype, swizzle_mode, Self.kv_params.head_size
        ](),
        fold_chunks: Int = 1,
        row_major: Bool = False,
    ](self, ctx: DeviceContext) raises -> SplitLastDimTMATensorTile[
        Self.dtype,
        coord[BN, 1, BK],
        swizzle_mode,
    ]:
        """Creates a TMA tile for this KV cache.
        This is useful for `k-major` MMA operations where we don't
        need to mask any extra rows.

        `fold_chunks >= 2` builds a depth-chunk-folded descriptor (SM100); `1`
        (default) keeps the original 3D descriptor. `row_major=True` (with
        `fold_chunks >= 2`) builds the rank-5 chunk-inner box (one TMA per
        multi-atom-row page); `False` builds the rank-4 chunk-outer box."""
        ...

    @inline(.always)
    def create_index_scale_tma_tile[
        TILE: Int
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        Self.scale_dtype,
        coord[1, flat_scale_window[Self.scale_dtype, TILE]()],
    ]:
        """Creates a flat TMA descriptor over the SCALE pool.

        The box is `TILE` scales plus one 16-byte alignment unit of slack, and
        is only well defined when a token owns exactly one scale --
        implementations assert that. The caller's obligation is that `TILE`
        divides `page_size`, the same one the K descriptor already carries.
        """
        ...

    @inline(.always)
    def create_rope_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int,
        padded_depth: Int,
    ](self, ctx: DeviceContext) raises -> SplitLastDimTMATensorTile[
        .bfloat16,
        coord[BN, 1, BK],
        swizzle_mode,
    ]:
        """Creates a BF16 TMA tile for the rope portion of the KV cache.

        For the per-tensor rope-aware layout, each token row in the KV cache is
        stored as `padded_depth` FP8 bytes (content) followed by `BK` BF16
        elements (rope). This method returns a TMA descriptor that points at
        the rope data starting at byte offset `padded_depth` within each row,
        reinterpreted as BF16.
        """
        ...

    @inline(.always)
    def create_gather4_tma_tile[
        *,
        tile_height: Int = 4,
        tile_width: Int,
        tile_stride: Int = tile_width,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
        tma_dtype: DType = Self.dtype,
        l2_promotion: TensorMapL2Promotion = TensorMapL2Promotion.NONE,
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        tma_dtype,
        tile_shape=coord[
            tile_height,
            _gather4_box_width[tma_dtype, tile_width, swizzle_mode](),
        ],
        desc_shape=coord[
            1,
            _gather4_box_width[tma_dtype, tile_width, swizzle_mode](),
        ],
    ]:
        """Creates a 2D TMA gather4 descriptor for this KV cache.

        The descriptor views the KV cache as a flat 2D matrix of
        ``[num_kv_rows, tile_width]`` and is configured for gather4 operations
        that load 4 non-contiguous rows per TMA instruction. The box width
        is derived from the swizzle mode; for SWIZZLE_NONE it equals
        ``tile_width``.

        The ``tile_height`` parameter records the full tile height (e.g. 64
        rows) in the returned ``TMATensorTile.tile_shape``. The hardware
        descriptor shape stays ``(1, box_width)`` as required by TMA gather4.

        When ``tma_dtype`` differs from ``Self.dtype``, the underlying data
        pointer is bitcast to ``tma_dtype`` at descriptor creation time.
        This allows, for example, creating an INT64/SWIZZLE_NONE descriptor
        over FP8 data for linear SMEM layout.

        Parameters:
            tile_height: Number of rows in the tile. Must be a multiple of 4.
                Defaults to 4 for backward compatibility.
            tile_width: Number of elements per row to load (box width) in
                ``tma_dtype`` elements.
            tile_stride: Row stride in elements in global memory. Defaults to
                ``tile_width``. Use a larger value when the global row is
                wider than the portion to load.
            swizzle_mode: TMA swizzle mode for shared memory access pattern.
                Defaults to SWIZZLE_NONE.
            tma_dtype: The data type used for the TMA descriptor. Defaults to
                ``Self.dtype``. When different, the pointer is bitcast.
            l2_promotion: L2 cache promotion hint for TMA loads. Defaults to
                NONE.

        Args:
            ctx: The CUDA device context used to create the TMA descriptor.

        Returns:
            A TMATensorTile with box width derived from the swizzle mode.
        """
        ...

    @inline(.always)
    def create_rope_gather4_tma_tile[
        *,
        tile_height: Int = 4,
        tile_width: Int,
        padded_depth: Int,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
        l2_promotion: TensorMapL2Promotion = TensorMapL2Promotion.NONE,
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        .bfloat16,
        tile_shape=coord[
            tile_height,
            _gather4_box_width[.bfloat16, tile_width, swizzle_mode](),
        ],
        desc_shape=coord[
            1,
            _gather4_box_width[.bfloat16, tile_width, swizzle_mode](),
        ],
    ]:
        """Creates a BF16 gather4 TMA descriptor for the rope portion of the
        KV cache.

        For the per-tensor rope-aware layout each token row is stored as
        ``padded_depth`` FP8 bytes (content) followed by BF16 rope elements.
        This method offsets the base pointer by ``padded_depth`` bytes,
        reinterprets as BF16, and creates a gather4 TMA descriptor with
        ``tile_width`` BF16 elements per row.

        Parameters:
            tile_height: Number of rows in the tile. Must be a multiple of 4.
            tile_width: Number of BF16 elements per row in global memory.
            padded_depth: Byte offset from row start to the rope data.
            swizzle_mode: TMA swizzle mode for shared memory access pattern.
            l2_promotion: L2 cache promotion hint for TMA loads. Defaults to
                NONE.

        Args:
            ctx: The CUDA device context used to create the TMA descriptor.

        Returns:
            A BF16 TMATensorTile configured for gather4.
        """
        ...


struct ContinuousBatchingKVCache[
    dtype_: DType,
    kv_params_: KVCacheStaticParams,
    blocks_origin: MutOrigin,
    blocks_engine: TensorEngine,
    cache_lengths_origin: ImmOrigin,
    cache_lengths_engine_: TensorEngine,
    lookup_table_origin: ImmOrigin,
    lookup_table_engine: TensorEngine,
](KVCacheT, TrivialRegisterPassable):
    """Wrapper for the ContinuousKVCache of a given layer in the transformer
    model.

    Parameters:
        dtype_: The dtype of the kv-cache.
        kv_params_: The kv-cache static parameters.
        blocks_origin: Origin of the KV cache blocks buffer.
        blocks_engine: Engine policy of the KV cache blocks buffer.
        cache_lengths_origin: Origin of the cache lengths buffer.
        cache_lengths_engine_: Engine policy of the cache lengths buffer.
        lookup_table_origin: Origin of the lookup table buffer.
        lookup_table_engine: Engine policy of the lookup table buffer.

    This abstracts the Pointer indirection for accessing the ContinuousKVCache
    for a given batch entry.

    THIS IS THE TYPE THAT IS PASSED TO KV PROJECTION AND FLASH ATTENTION
    KERNELS.
    """

    comptime dtype = Self.dtype_
    comptime kv_params = Self.kv_params_
    comptime page_size_ = 0
    # Note: quantization not supported for `ContinuousBatchingKVCache`.
    comptime scale_dtype = DType.float32
    comptime quantization_granularity = 1
    # Direct TileTensor layout for the blocks tensor, shaped
    # [num_blocks, max_seq_len, num_heads, head_size] (row-major): the leading
    # two dims are runtime (Int64), the inner dims are static. stride[0] is
    # runtime because it folds in the runtime second dim.
    comptime blocks_tt_layout = InternalLayout[
        shape_types=Coord[
            Int64,
            Int64,
            ComptimeInt[Self.kv_params.num_heads],
            ComptimeInt[Self.kv_params.head_size],
        ].element_types,
        stride_types=Coord[
            Int64,
            ComptimeInt[Self.kv_params.num_heads * Self.kv_params.head_size],
            ComptimeInt[Self.kv_params.head_size],
            ComptimeInt[1],
        ].element_types,
    ]
    comptime blocks_tt_type = TileTensor[
        Self.dtype,
        Self.blocks_tt_layout,
        Self.blocks_origin,
        Engine=Self.blocks_engine,
    ]
    comptime UntrackedOriginType = ContinuousBatchingKVCache[
        Self.dtype,
        Self.kv_params,
        MutUntrackedOrigin,
        Self.blocks_engine,
        Self.cache_lengths_origin,
        Self.cache_lengths_engine,
        Self.lookup_table_origin,
        Self.lookup_table_engine,
    ]
    comptime Engine: TensorEngine = Self.blocks_engine
    comptime cache_lengths_engine: TensorEngine = Self.cache_lengths_engine_

    comptime cache_lengths_tt_layout = _1d_tt_layout
    comptime cache_lengths_tt_type = TileTensor[
        .uint32,
        Self.cache_lengths_tt_layout,
        Self.cache_lengths_origin,
        Engine=Self.cache_lengths_engine,
    ]

    comptime lookup_table_tt_layout = _1d_tt_layout
    comptime lookup_table_tt_type = TileTensor[
        .uint32,
        Self.lookup_table_tt_layout,
        Self.lookup_table_origin,
        Engine=Self.lookup_table_engine,
    ]

    var blocks: Self.blocks_tt_type
    var cache_lengths: Self.cache_lengths_tt_type
    var lookup_table: Self.lookup_table_tt_type

    # The length of the longest sequence in the current request.
    # This length only considers tokens not in the KVCache.
    var max_seq_length: UInt32

    # The length of the longest context in the current request.
    # This is effectively:
    #   max(cache_lengths[i] + prompt_lengths[i] for i in range(batch_size)
    var max_cache_length: UInt32

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)

    @inline(.always)
    def _get_idx_tuple(
        self, block_idx: Int, head_idx: Int, tok_idx: Int, head_dim_idx: Int
    ) -> DynamicCoord[.int64, 4]:
        assert (
            head_idx < Self.kv_params.num_heads
        ), "KVCache head_idx out of range"
        assert (
            head_dim_idx < Self.kv_params.head_size
        ), "KVCache head_dim_idx is out of range"
        assert tok_idx < Int(
            self.blocks.dim[1]()
        ), "KVCache tok_idx out of range"
        return dyn_coord[.int64](
            (
                block_idx,
                tok_idx,
                head_idx,
                head_dim_idx,
            )
        )

    @staticmethod
    def max_tile_size() -> Int:
        """Returns the maximum tile size for the KVCache."""
        return -1

    def __init__(
        out self,
        blocks: TileTensor[
            Self.dtype,
            _,
            Self.blocks_origin,
            Engine=Self.blocks_engine,
            linear_idx_type=_,
        ],
        cache_lengths: TileTensor[
            .uint32,
            _,
            Self.cache_lengths_origin,
            Engine=Self.cache_lengths_engine,
            linear_idx_type=_,
        ],
        lookup_table: TileTensor[
            .uint32,
            _,
            Self.lookup_table_origin,
            Engine=Self.lookup_table_engine,
            linear_idx_type=_,
        ],
        max_seq_length: UInt32,
        max_cache_length: UInt32,
    ):
        """Constructs the cache from tensors of any layout with its shape."""
        comptime assert (
            not self.quantization_enabled
        ), "ContinuousBatchingKVCache does not support quantization"
        assert (
            Int(blocks.dim[2]()) == Self.kv_params.num_heads
        ), "blocks.dim[2]() must be equal to kv_params.num_heads"
        assert (
            Int(blocks.dim[3]()) == Self.kv_params.head_size
        ), "blocks.dim[3]() must be equal to kv_params.head_size"

        self.blocks = _as_cache_tt[Self.blocks_tt_layout, Self.blocks_engine](
            blocks
        )
        self.cache_lengths = _as_cache_tt[
            Self.cache_lengths_tt_layout, Self.cache_lengths_engine
        ](cache_lengths)
        self.lookup_table = _as_cache_tt[
            Self.lookup_table_tt_layout, Self.lookup_table_engine
        ](lookup_table)
        self.max_seq_length = max_seq_length
        self.max_cache_length = max_cache_length

    def unsafe_origin_cast(self) -> Self.UntrackedOriginType:
        """Returns a cache view whose writable buffer has an untracked origin.

        The caller must ensure that accesses through the returned view do not
        violate the lifetime or exclusivity requirements of the original
        cache.
        """
        # FIXME: The cache cannot yet project a replacement origin through its
        # writable nested buffer, so rebuild the view with an untracked origin.
        return Self.UntrackedOriginType(
            self.blocks.unsafe_origin_cast[MutUntrackedOrigin](),
            self.cache_lengths,
            self.lookup_table,
            self.max_seq_length,
            self.max_cache_length,
        )

    @inline(.always)
    def _batch_size(self) -> Int:
        return Int(self.cache_lengths.dim[0]())

    @inline(.always)
    def cache_lengths_nd(self) -> Self.cache_lengths_tt_type:
        return self.cache_lengths

    @inline(.always)
    def cache_length(self, batch_idx: Int) -> Int:
        assert (
            batch_idx < self._batch_size()
        ), "KVCache batch_idx is out of bounds"
        return Int(self.cache_lengths.load((batch_idx,)))

    @inline(.always)
    def load[
        width: Int,
        output_dtype: DType = Self.dtype,
    ](self, bs: Int, head_idx: Int, tok_idx: Int, head_dim_idx: Int) -> SIMD[
        output_dtype, width
    ]:
        assert bs < self._batch_size(), "KVCache::load batch_size out of range"

        var block_idx = self.lookup_table.load((bs,))
        var idx = self._get_idx_tuple(
            Int(block_idx), head_idx, tok_idx, head_dim_idx
        )
        return self.blocks.load[width=width](idx).cast[output_dtype]()

    @inline(.always)
    def store(
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
        val: SIMD[Self.dtype, ...],
    ):
        assert bs < self._batch_size(), "KVCache::store batch_size out of range"
        var block_idx = self.lookup_table.load((bs,))
        var idx = self._get_idx_tuple(
            Int(block_idx), head_idx, tok_idx, head_dim_idx
        )
        self.blocks.store(idx, val)

    @inline(.always)
    def load_scale[
        width: Int
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
    ) -> SIMD[
        Self.scale_dtype, width
    ]:
        """Loads a quantization scale from the given index.

        Note: ContinuousBatchingKVCache does not support KVCache quantization.

        Parameters:
            width: The SIMD vector width in elements.

        Args:
            bs: The batch index selecting which request in the batch.
            head_idx: The attention head index.
            tok_idx: The token index within the sequence.
            head_dim_idx: The element offset within the head dimension.
        """
        return SIMD[Self.scale_dtype, width](0)

    @inline(.always)
    def store_scale[
        scales_dtype: DType = Self.scale_dtype, width: Int = 1
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
        scales: SIMD[scales_dtype, width],
    ):
        """Stores the quantization scales at the given index.

        Note: ContinuousBatchingKVCache does not support KVCache quantization.
        """
        ...

    @inline(.always)
    def load_quantized[
        width: Int
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
    ) -> SIMD[
        Self.dtype, width
    ]:
        """Loads a quantized element from the given index.

        Note: ContinuousBatchingKVCache does not support KVCache quantization.

        Parameters:
            width: The SIMD vector width in elements.

        Args:
            bs: The batch index selecting which request in the batch.
            head_idx: The attention head index.
            tok_idx: The token index within the sequence.
            head_dim_idx: The element offset within the head dimension.
        """
        return SIMD[Self.dtype, width](0)

    def empty_cache(self) -> Bool:
        """Returns true if the cache_lengths for all requests is 0,
        false otherwise."""
        return self.max_cache_length == 0

    def max_prompt_length(self) -> UInt32:
        """Returns the maximum sequence length across all batches of the current
        request."""
        return self.max_seq_length

    def max_context_length(self) -> UInt32:
        """Returns the maximum cache length used across all batches of the
        current request."""
        return self.max_cache_length

    @inline(.always)
    def _stride(self) -> UInt32:
        return UInt32(self.blocks.dynamic_stride(0)) // UInt32(
            self.kv_params.num_heads * self.kv_params.head_size
        )

    @inline(.always)
    def get_tma_row(self, encoded_index: Int32) -> Int32:
        """Convert an encoded sparse index to a physical TMA row.

        For non-paged caches the encoded index is already the row, so
        this is an identity operation.

        Args:
            encoded_index: The encoded sparse index to convert.
        """
        return encoded_index

    @inline(.always)
    def num_kv_rows(self) -> Int:
        """Returns the total number of virtual rows in this KV cache view."""
        var total_blocks = self.blocks.dim[0]()
        # 64-bit: `(blocks - 1) * stride` is a pool-wide product, and a shared
        # slab gives a small-page leaf millions of blocks.
        return Int(total_blocks - 1) * Int(self._stride()) + Int(
            self.blocks.dim[1]()
        )

    @inline(.always)
    def row_idx(self, batch_idx: UInt32, tok_idx: UInt32) -> UInt32:
        """Returns the row idx when viewing the memory as a matrix."""
        var block_idx = self.lookup_table.load((Int(batch_idx),))[0]
        return block_idx * self._stride() + tok_idx

    @inline(.always)
    def kv_tma_coords(
        self, batch_idx: UInt32, tok_idx: UInt32
    ) -> Tuple[Int32, Int32]:
        """The `(row_in_block, block)` coordinate of a token's KV tile.

        What :meth:`create_paged_tma_tile` is addressed by. A batch entry's
        sequence is one whole block, so the row is the token. The trait's
        flat default folds the block into the row, past that descriptor's
        rows for every block but the first.

        Args:
            batch_idx: Batch entry whose lookup table is read.
            tok_idx: Token within the entry.

        Returns:
            The row within the block, and the block.
        """
        return (
            Int32(tok_idx),
            Int32(self.lookup_table.load((Int(batch_idx),))[0]),
        )

    @inline(.always)
    def scale_row_idx(self, batch_idx: UInt32, start_tok_idx: UInt32) -> UInt32:
        """Not supported: this cache carries no quantization scales."""
        comptime assert False, (
            "scale_row_idx requires a quantized cache;"
            " ContinuousBatchingKVCache has no scale pool"
        )

    @inline(.always)
    def create_index_scale_tma_tile[
        TILE: Int
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        Self.scale_dtype,
        coord[1, flat_scale_window[Self.scale_dtype, TILE]()],
    ]:
        """Not supported: this cache carries no quantization scales."""
        comptime assert False, (
            "create_index_scale_tma_tile requires a quantized cache;"
            " ContinuousBatchingKVCache has no scale pool"
        )

    @inline(.always)
    def create_paged_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int = padded_depth[
            Self.dtype, swizzle_mode, Self.kv_params.head_size
        ](),
        pool_row_tokens: Int = 1,
    ](
        self,
        ctx: DeviceContext,
        out res: SplitLastDimTMATensorTile[
            Self.dtype, coord[1, BN, 1, BK], swizzle_mode
        ],
    ) raises:
        """Builds the split descriptor over this cache's blocks.

        The continuous cache is `[num_blocks, num_layers, seq_len, num_heads,
        head_size]`, subset at the layer, so a block's rows are its sequence
        and the pitch is the whole per-block span.

        Parameters:
            swizzle_mode: TMA swizzle for the innermost dimension.
            BN: Rows per tile.
            BK: Depth per tile, padded to the swizzle granularity.
            pool_row_tokens: Must be 1; only a paged cache holds a key spread
                over token rows.

        Args:
            ctx: The CUDA device context used to create the TMA descriptor.

        Returns:
            The TMA descriptor.
        """
        comptime assert (
            BK % swizzle_granularity[Self.dtype, swizzle_mode]()
        ) == 0, "BK must be a multiple of swizzle granularity"
        comptime assert (
            pool_row_tokens == 1
        ), "only a paged cache holds a key spread over token rows"
        var total_blocks = Int(self.blocks.dim[0]())
        var rows_per_block = Int(self.blocks.dim[1]())
        var block_pitch = Int(self.blocks.dynamic_stride(0))
        comptime heads = Self.kv_params.num_heads
        comptime depth = Self.kv_params.head_size
        var kv_tensor = self.blocks.reshape(
            InternalLayout(
                Coord(total_blocks, rows_per_block, heads, depth),
                Coord(block_pitch, heads * depth, depth, Idx[1]),
            ),
        )
        res = create_tensor_tile[
            res.tile_shape,
            swizzle_mode=swizzle_mode,
            __tile_shape=res.tile_shape,
            __desc_shape=res.desc_shape,
        ](ctx, kv_tensor)

    @inline(.always)
    def create_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int = padded_depth[
            Self.dtype, swizzle_mode, Self.kv_params.head_size
        ](),
        fold_chunks: Int = 1,
        row_major: Bool = False,
    ](self, ctx: DeviceContext) raises -> SplitLastDimTMATensorTile[
        Self.dtype,
        coord[BN, 1, BK],
        swizzle_mode,
    ]:
        """Creates a TMA tile for this KV cache.

        Parameters:
            swizzle_mode: TMA swizzle mode for shared memory access pattern.
            BN: Number of rows in the SMEM tile box.
            BK: Contiguous depth of the tile in elements. Defaults to
                `head_size` aligned up to the swizzle granularity.
            fold_chunks: Depth-chunk fold factor. `1` (default) keeps the
                original 3D descriptor; `>= 2` folds the depth chunks into one
                rank-4 `cp.async.bulk.tensor`.
            row_major: When `True` with `fold_chunks >= 2`, builds the rank-5
                chunk-inner box; `False` (default) builds the rank-4 chunk-outer
                box.

        Args:
            ctx: The CUDA device context used to create the TMA descriptor.
        """
        comptime assert (
            BK % swizzle_granularity[Self.dtype, swizzle_mode]()
        ) == 0, "BK must be a multiple of swizzle granularity"
        # The continuous cache is laid out as [num_blocks, num_layers, seq_len, num_heads, head_size]
        # We create a view of the data as a flattened 2D tensor
        var total_blocks = Int(self.blocks.dim[0]())
        # An axis's size is 1 + maximum valid idx
        # Idx calc is:
        # block_idx * self._stride() + tok_idx
        # max values
        # (total_blocks - 1) * self._stride() + self.blocks.dim[1]() - 1
        # yields number of rows:
        # (total_blocks - 1) * self._stride() + self.blocks.dim[1]()
        # 64-bit, as the paged sibling.
        var rows = Int(total_blocks - 1) * Int(self._stride()) + Int(
            self.blocks.dim[1]()
        )

        comptime smem_dim = coord[BN, 1, BK]
        comptime gmem_dim = coord[
            -1, Self.kv_params.num_heads, Self.kv_params.head_size
        ]
        return create_split_tma[
            smem_dim,
            gmem_dim,
            swizzle_mode,
            fold_chunks=fold_chunks,
            row_major=row_major,
        ](ctx, self.blocks.ptr, Int(rows))

    @inline(.always)
    def create_gather4_tma_tile[
        *,
        tile_height: Int = 4,
        tile_width: Int,
        tile_stride: Int = tile_width,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
        tma_dtype: DType = Self.dtype,
        l2_promotion: TensorMapL2Promotion = TensorMapL2Promotion.NONE,
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        tma_dtype,
        tile_shape=coord[
            tile_height,
            _gather4_box_width[tma_dtype, tile_width, swizzle_mode](),
        ],
        desc_shape=coord[
            1,
            _gather4_box_width[tma_dtype, tile_width, swizzle_mode](),
        ],
    ]:
        """Creates a 2D TMA gather4 descriptor for this KV cache.

        The descriptor views the KV cache as a flat 2D matrix of
        ``[num_kv_rows, tile_width]`` and is configured for gather4 operations
        that load 4 non-contiguous rows per TMA instruction. The box width
        is derived from the swizzle mode; for SWIZZLE_NONE it equals
        ``tile_width``.

        When ``tma_dtype`` differs from ``Self.dtype``, the underlying data
        pointer is bitcast to ``tma_dtype`` at descriptor creation time.

        Parameters:
            tile_height: Number of rows in the tile. Must be a multiple of 4.
                Defaults to 4 for backward compatibility.
            tile_width: Number of elements per row to load (box width) in
                ``tma_dtype`` elements.
            tile_stride: Row stride in elements in global memory. Defaults to
                ``tile_width``. Use a larger value when the global row is
                wider than the portion to load.
            swizzle_mode: TMA swizzle mode for shared memory access pattern.
                Defaults to SWIZZLE_NONE.
            tma_dtype: The data type used for the TMA descriptor. Defaults to
                ``Self.dtype``. When different, the pointer is bitcast.
            l2_promotion: L2 cache promotion hint for TMA loads. Defaults to
                NONE.

        Args:
            ctx: The CUDA device context used to create the TMA descriptor.

        Returns:
            A TMATensorTile with box width derived from the swizzle mode.
        """
        return create_tma_tile_gather4[
            tma_dtype,
            tile_height=tile_height,
            tile_width=tile_width,
            tile_stride=tile_stride,
            swizzle_mode=swizzle_mode,
            l2_promotion=l2_promotion,
        ](
            ctx,
            self.blocks.ptr.unsafe_bitcast[Scalar[tma_dtype]](),
            self.num_kv_rows(),
        )

    @inline(.always)
    def create_rope_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int,
        padded_depth: Int,
    ](
        self,
        ctx: DeviceContext,
        out tma: SplitLastDimTMATensorTile[
            .bfloat16,
            coord[BN, 1, BK],
            swizzle_mode,
        ],
    ) raises:
        """Not supported for ContinuousBatchingKVCache.

        Parameters:
            swizzle_mode: TMA swizzle mode for shared memory access pattern.
            BN: Number of rows in the SMEM tile box.
            BK: Number of BF16 rope elements per row (the rope depth).
            padded_depth: Byte offset from row start to the rope data.

        Args:
            ctx: The CUDA device context used to create the TMA descriptor.
        """
        comptime assert (
            False
        ), "create_rope_tma_tile is not supported for ContinuousBatchingKVCache"

    @inline(.always)
    def create_rope_gather4_tma_tile[
        *,
        tile_height: Int = 4,
        tile_width: Int,
        padded_depth: Int,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
        l2_promotion: TensorMapL2Promotion = TensorMapL2Promotion.NONE,
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        .bfloat16,
        tile_shape=coord[
            tile_height,
            _gather4_box_width[.bfloat16, tile_width, swizzle_mode](),
        ],
        desc_shape=coord[
            1,
            _gather4_box_width[.bfloat16, tile_width, swizzle_mode](),
        ],
    ]:
        """Not supported for ContinuousBatchingKVCache."""
        comptime assert False, (
            "create_rope_gather4_tma_tile is not supported for"
            " ContinuousBatchingKVCache"
        )

    @inline(.always)
    def block_paged_ptr[
        tile_size: Int
    ](
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        var block_idx = Int(self.lookup_table.load((batch_idx,)))
        var full_block_idx = self._get_idx_tuple(
            block_idx, head_idx, start_tok_idx, head_dim_idx
        )
        return self.blocks.ptr_at_offset(full_block_idx).as_unsafe_any_origin()

    @inline(.always)
    def block_paged_storage[
        tile_size: Int,
    ](
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> Self.Engine.StorageType[
        Self.dtype, MutAnyOrigin, AddressSpace.generic
    ]:
        """Offsets the blocks handle to a block through the engine.

        Parameters:
            tile_size: Tile size in rows (unused; kept for trait parity).

        Args:
            batch_idx: Batch index of the request.
            start_tok_idx: Starting token index within the batch.
            head_idx: KV head index.
            head_dim_idx: Index along the head dimension (defaults to 0).

        Returns:
            The blocks storage handle advanced to the block.
        """
        var block_idx = Int(self.lookup_table.load((batch_idx,)))
        var full_block_idx = self._get_idx_tuple(
            block_idx, head_idx, start_tok_idx, head_dim_idx
        )
        return rebind[
            Self.Engine.StorageType[
                Self.dtype, MutAnyOrigin, AddressSpace.generic
            ]
        ](
            self.blocks._offset_storage(
                Scalar[Self.blocks_tt_type.linear_idx_type](
                    Int(self.blocks.layout(full_block_idx))
                )
            )
        )

    @inline(.always)
    def scales_block_paged_ptr(
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> MutPointer[Scalar[Self.scale_dtype], MutAnyOrigin]:
        """Returns a pointer to the scales block at the requested indices.

        Note: ContinuousBatchingKVCache does not support KVCache quantization.
        This function returns a dangling pointer.
        """
        # SAFETY: Callers only dereference scales pointers behind comptime
        # `quantization_enabled` guards, which are False for this cache type.
        return MutPointer[
            Scalar[Self.scale_dtype], MutAnyOrigin
        ].unsafe_dangling()

    @inline(.always)
    def scales_raw_ptr(
        self,
    ) -> MutPointer[Scalar[Self.scale_dtype], MutAnyOrigin]:
        """Returns a dangling pointer. ContinuousBatchingKVCache does not support
        quantization."""
        # SAFETY: Callers only dereference scales pointers behind comptime
        # `quantization_enabled` guards, which are False for this cache type.
        return MutPointer[
            Scalar[Self.scale_dtype], MutAnyOrigin
        ].unsafe_dangling()

    @always_inline
    def blocks_raw_ptr(
        self,
    ) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Returns the base pointer to the blocks tensor."""
        return self.blocks.ptr.as_unsafe_any_origin()


struct PagedKVCache[
    dtype_: DType,
    kv_params_: KVCacheStaticParams,
    page_size: Int,
    blocks_origin: MutOrigin,
    blocks_engine: TensorEngine,
    cache_lengths_origin: ImmOrigin,
    cache_lengths_engine_: TensorEngine,
    lookup_table_origin: ImmOrigin,
    lookup_table_engine: TensorEngine,
    scales_origin: MutOrigin,
    scales_engine: TensorEngine = DefaultEngine[element_width=1],
    *,
    scale_dtype_: Optional[DType] = None,
    quantization_granularity_: Int = 1,
](KVCacheT, TrivialRegisterPassable):
    """The PagedKVCache is a wrapper around the KVCache blocks for a given layer.
    It is used to access the KVCache blocks for PagedAttention.

    Note: This struct represents a 4D view of a 6D `PagedKVCacheCollection`
    tensor. The compile-time layout has a dynamic stride[0] because
    the actual stride depends on `num_layers` from the parent tensor, which is
    only known at runtime. This ensures offset calculations use the correct
    runtime strides rather than incorrect compile-time values.

    Parameters:
        dtype_: The dtype of the kv-cache.
        kv_params_: The kv-cache static parameters.
        page_size: The size of the page.
        blocks_origin: Origin of the KV cache blocks buffer.
        blocks_engine: Engine policy of the KV cache blocks buffer.
        cache_lengths_origin: Origin of the cache lengths buffer.
        cache_lengths_engine_: Engine policy of the cache lengths buffer.
        lookup_table_origin: Origin of the lookup table buffer.
        lookup_table_engine: Engine policy of the lookup table buffer.
        scales_origin: Origin of the quantization scales buffer.
        scales_engine: Engine policy of the quantization scales buffer.
        scale_dtype_: Dtype of the quantization scales (if quantization enabled).
        quantization_granularity_:  Block size used for quantization (e.g. 128).
    """

    comptime dtype = Self.dtype_
    comptime kv_params = Self.kv_params_
    comptime page_size_ = Self.page_size
    comptime scale_dtype = Self.scale_dtype_.or_else(Self.dtype_)
    comptime quantization_enabled = Self.scale_dtype_ is not None
    comptime quantization_granularity = Self.quantization_granularity_

    # Shape is [total_num_blocks, page_size, num_heads, head_size].
    # This tensor is a view of a 6D parent tensor with shape
    # [num_blocks, 2, num_layers, page_size, num_heads, head_size].
    # The outer stride depends on num_layers (unknown), so stride[0] is a
    # runtime (Int64) view stride, keeping offset calculations correct.

    # TileTensor layout for the blocks view: the leading dim is a runtime view
    # stride (Int64), the inner dims are static.
    comptime blocks_tt_layout = InternalLayout[
        shape_types=Coord[
            Int64,
            ComptimeInt[Self.page_size],
            ComptimeInt[Self.kv_params.num_heads],
            ComptimeInt[Self.kv_params.head_size],
        ].element_types,
        stride_types=Coord[
            Int64,
            ComptimeInt[Self.kv_params.num_heads * Self.kv_params.head_size],
            ComptimeInt[Self.kv_params.head_size],
            ComptimeInt[1],
        ].element_types,
    ]
    comptime blocks_tt_type = TileTensor[
        Self.dtype,
        Self.blocks_tt_layout,
        Self.blocks_origin,
        Engine=Self.blocks_engine,
    ]
    comptime Engine: TensorEngine = Self.blocks_engine
    comptime cache_lengths_engine: TensorEngine = Self.cache_lengths_engine_

    comptime cache_lengths_tt_layout = _1d_tt_layout
    comptime cache_lengths_tt_type = TileTensor[
        .uint32,
        Self.cache_lengths_tt_layout,
        Self.cache_lengths_origin,
        Engine=Self.cache_lengths_engine,
    ]

    comptime lookup_table_tt_layout = _2d_row_major_tt_layout
    comptime lookup_table_tt_type = TileTensor[
        .uint32,
        Self.lookup_table_tt_layout,
        Self.lookup_table_origin,
        Engine=Self.lookup_table_engine,
    ]

    var blocks: Self.blocks_tt_type
    var cache_lengths: Self.cache_lengths_tt_type
    var lookup_table: Self.lookup_table_tt_type

    # The length of the longest sequence in the current request.
    # This length only considers tokens not in the KVCache.
    var max_seq_length: UInt32

    # The length of the longest context in the current request.
    # This is effectively:
    #   max(cache_lengths[i] + prompt_lengths[i] for i in range(batch_size)
    var max_cache_length: UInt32

    # Number of quantization scale values per token.
    comptime head_dim_granularity = ceildiv(
        Self.kv_params.head_size - Self.kv_params.fp8_tail_size,
        Self.quantization_granularity,
    )
    # Scales layout for a single K-or-V cache view.
    # Shape: [total_num_blocks, page_size, num_heads, head_dim_granularity].
    # stride[0] is Int64 because the parent 6D scales tensor has
    # outer stride = 2 * num_layers * page_size * num_heads * head_dim_gran,
    # which is only known at runtime (num_layers is runtime). Using a
    # comptime-derived stride[0] = page_size * num_heads * head_dim_gran
    # (as RowMajorLayout would produce) silently ignores the kv_idx and
    # num_layers multipliers, causing K-scale writes at block B to alias
    # V-scale writes at block B-1. Making stride[0] explicit Int64 lets
    # _make_cache_tt fill in the correct value from
    # kv_cache_scales_dynamic_strides[0].
    comptime scales_tt_layout = InternalLayout[
        shape_types=Coord[
            Int64,
            ComptimeInt[Self.page_size],
            ComptimeInt[Self.kv_params.num_heads],
            ComptimeInt[Self.head_dim_granularity],
        ].element_types,
        stride_types=Coord[
            Int64,
            ComptimeInt[Self.kv_params.num_heads * Self.head_dim_granularity],
            ComptimeInt[Self.head_dim_granularity],
            ComptimeInt[1],
        ].element_types,
    ]
    comptime scales_tt_type = TileTensor[
        Self.scale_dtype,
        Self.scales_tt_layout,
        Self.scales_origin,
        Engine=Self.scales_engine,
    ]
    comptime UntrackedOriginType = PagedKVCache[
        Self.dtype,
        Self.kv_params,
        Self.page_size,
        MutUntrackedOrigin,
        Self.blocks_engine,
        Self.cache_lengths_origin,
        Self.cache_lengths_engine,
        Self.lookup_table_origin,
        Self.lookup_table_engine,
        MutUntrackedOrigin,
        Self.scales_engine,
        scale_dtype_=Self.scale_dtype_,
        quantization_granularity_=Self.quantization_granularity,
    ]

    # KV Cache quantization scales
    var scales: OptionalReg[Self.scales_tt_type]

    # Lookup table (batch -> page-id) for the quantization scales. Today this
    # is identical to `lookup_table`: values and scales share one block-id
    # space and one LUT. Storing it as a distinct field lets scales resolve
    # their page through an independent LUT, so a scales page pool can have its
    # own lifecycle/placement without touching the values LUT. `page_size`
    # (tokens per page) is still shared, so `_get_scale_idx` keeps using the
    # same `divmod(tok_idx, page_size)` to pick the LUT column.
    var scales_lookup_table: Self.lookup_table_tt_type

    comptime device_type: AnyType = Self

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode_fields[Self](self, target)

    def __init__(
        out self,
        blocks: TileTensor[
            Self.dtype,
            _,
            Self.blocks_origin,
            Engine=Self.blocks_engine,
            linear_idx_type=_,
        ],
        cache_lengths: TileTensor[
            .uint32,
            _,
            Self.cache_lengths_origin,
            Engine=Self.cache_lengths_engine,
            linear_idx_type=_,
        ],
        lookup_table: TileTensor[
            .uint32,
            _,
            Self.lookup_table_origin,
            Engine=Self.lookup_table_engine,
            linear_idx_type=_,
        ],
        max_seq_length: UInt32,
        max_cache_length: UInt32,
        scales: OptionalReg[Self.scales_tt_type] = None,
        # Distinct LUT for scales. Defaults to `lookup_table` (values/scales
        # share one LUT today); pass a separate one to give scales pages an
        # independent block-id space.
        scales_lookup_table: OptionalReg[Self.lookup_table_tt_type] = None,
    ):
        """Constructs the cache from tensors of any layout with its shape."""
        assert (
            Int(blocks.dim[1]()) == Self.page_size
        ), "blocks.dim[1]() must be equal to page_size"
        assert (
            Int(blocks.dim[2]()) == Self.kv_params.num_heads
        ), "blocks.dim[2]() must be equal to kv_params.num_heads"
        assert (
            Int(blocks.dim[3]()) == Self.kv_params.head_size
        ), "blocks.dim[3]() must be equal to kv_params.head_size"

        self.blocks = _as_cache_tt[Self.blocks_tt_layout, Self.blocks_engine](
            blocks
        )
        self.cache_lengths = _as_cache_tt[
            Self.cache_lengths_tt_layout, Self.cache_lengths_engine
        ](cache_lengths)
        self.lookup_table = _as_cache_tt[
            Self.lookup_table_tt_layout, Self.lookup_table_engine
        ](lookup_table)
        self.max_seq_length = max_seq_length
        self.max_cache_length = max_cache_length
        self.scales = scales
        if case .some(scales_lookup_table) = scales_lookup_table:
            self.scales_lookup_table = scales_lookup_table
        else:
            self.scales_lookup_table = self.lookup_table

    def unsafe_origin_cast(self) -> Self.UntrackedOriginType:
        """Returns a cache view whose writable buffers have untracked origins.

        The caller must ensure that accesses through the returned view do not
        violate the lifetime or exclusivity requirements of the original
        cache.
        """
        # FIXME: Origin projection cannot yet rebind both writable nested
        # origins together, so this must rebuild the cache view field by field.
        var scales: OptionalReg[Self.UntrackedOriginType.scales_tt_type] = None
        if case .some(value) = self.scales:
            scales = value.unsafe_origin_cast[MutUntrackedOrigin]()

        return Self.UntrackedOriginType(
            self.blocks.unsafe_origin_cast[MutUntrackedOrigin](),
            self.cache_lengths,
            self.lookup_table,
            self.max_seq_length,
            self.max_cache_length,
            scales=scales,
            scales_lookup_table=OptionalReg[
                Self.UntrackedOriginType.lookup_table_tt_type
            ](self.scales_lookup_table),
        )

    @staticmethod
    def max_tile_size() -> Int:
        """Returns the maximum tile size for the KVCache."""
        return Self.page_size

    @inline(.always)
    def cache_lengths_nd(self) -> Self.cache_lengths_tt_type:
        return self.cache_lengths

    def cache_length(self, batch_idx: Int) -> Int:
        """Returns the length of the cache for a given batch index."""
        return Int(self.cache_lengths.load((batch_idx,)))

    @inline(.always)
    def _stride(self) -> UInt32:
        return UInt32(self.blocks.dynamic_stride(0)) // UInt32(
            self.kv_params.num_heads * self.kv_params.head_size
        )

    @inline(.always)
    def get_tma_row(self, encoded_index: Int32) -> Int32:
        """Convert an encoded sparse index to a physical TMA row.

        The encoded index is ``physical_block * page_size + offset``. This
        method decomposes it and returns
        ``physical_block * stride + offset`` where *stride* is the distance
        (in rows) between consecutive physical blocks in the flattened
        memory view.
        """
        var phys_block, offset = divmod(encoded_index, Int32(Self.page_size))
        var stride = Int32(self._stride())
        return phys_block * stride + offset

    @inline(.always)
    def sparse_tma_row(self, batch_idx: UInt32, logical_index: Int32) -> Int32:
        """Returns the TMA row of a sparse selection's logical token, or `-1`.

        A slot is `-1` when it is unused (negative), when its page lies past
        the lookup table, or when the page's block id lies outside the pool.
        The manager's unassigned-slot fill is not one of those: it stages
        `total_num_pages`, which is the null page `allocate_buffers` appends
        after the pool and so in bounds by design.

        Args:
            batch_idx: Batch entry the selection belongs to.
            logical_index: Token position within the entry, or `-1`.

        Returns:
            `get_tma_row(physical_block * page_size + offset)`, or `-1`.
        """
        # Branch-free: an invalid slot loads entry (0, 0) and is discarded, so
        # a caller converting several slots issues all the table loads before
        # waiting on any. A branch on each loaded block serialized them.
        var lut_rows = Int(self.lookup_table.dim[0]())
        var lut_cols = Int(self.lookup_table.dim[1]())
        debug_assert(
            lut_rows > 0 and lut_cols > 0, "sparse_tma_row: empty lookup table"
        )
        var page, offset = divmod(Int(logical_index), Self.page_size)
        var in_table = (
            logical_index >= 0 and page < lut_cols and Int(batch_idx) < lut_rows
        )
        var block = self.lookup_table.load(
            (Int(batch_idx) if in_table else 0, page if in_table else 0)
        )[0]
        var valid = in_table and Int(block) < Int(self.blocks.dim[0]())
        var row = Int32(block) * Int32(self._stride()) + Int32(offset)
        return row if valid else -1

    @inline(.always)
    def num_kv_rows(self) -> Int:
        """Returns the total number of virtual rows in this KV cache view."""
        var total_blocks = self.blocks.dim[0]()
        # 64-bit: see the note on the other `num_kv_rows`.
        return Int(total_blocks - 1) * Int(self._stride()) + Int(Self.page_size)

    @inline(.always)
    def _scale_stride(self) -> UInt32:
        """Rows between consecutive physical blocks in the SCALE pool.

        Mirrors `_stride()`, but the divisor is the scale pool's own inner
        extent: `stride[0]` on `scales_tt_layout` is a runtime Int64 because
        the parent 6-D scales tensor interleaves kv_idx and layer_idx, so it
        cannot be recomputed from `page_size` alone.
        """
        return UInt32(self.scales.value().dynamic_stride(0)) // UInt32(
            Self.kv_params.num_heads * Self.head_dim_granularity
        )

    @inline(.always)
    def num_scale_rows(self) -> Int:
        """Total virtual rows in the scale pool, as `num_kv_rows` is for values.
        """
        var total_blocks = Int(self.scales.value().dim[0]())
        # 64-bit, and this is the pool that overflowed: a scale page is
        # `num_layers * page_size` scales, so a quantized leaf holds far more
        # blocks than its value sibling and its span clears 2**32 first.
        return Int(total_blocks - 1) * Int(self._scale_stride()) + Int(
            Self.page_size
        )

    @inline(.always)
    def scale_row_idx(self, batch_idx: UInt32, start_tok_idx: UInt32) -> UInt32:
        """Returns the row idx of a token's scale in the scale pool.

        NOT `row_idx`: the block comes from `scales_lookup_table` and the
        stride from the scale pool, both of which may differ from the value
        pool's -- see the `scales_lookup_table` field comment.
        """
        comptime assert (
            Self.quantization_enabled
        ), "scale_row_idx requires quantization to be enabled"
        var lut_block_index, tok_in_block_idx = divmod(
            Int(start_tok_idx), Self.page_size
        )
        assert batch_idx < UInt32(
            self.cache_lengths.num_elements()
        ), "batch_idx is oob"
        debug_assert(
            lut_block_index < Int(self.scales_lookup_table.dim[1]()),
            "lut_block_index is OOB. Attempted to access scales LUT column ",
            lut_block_index,
            " with scales_lookup_table inner dim ",
            Int(self.scales_lookup_table.dim[1]()),
        )
        var block_idx = self.scales_lookup_table.load(
            (Int(batch_idx), lut_block_index)
        )[0]
        return block_idx * self._scale_stride() + UInt32(tok_in_block_idx)

    @inline(.always)
    def scale_tma_coords(
        self, batch_idx: UInt32, start_tok_idx: UInt32
    ) -> Tuple[Int32, Int32]:
        """The `(row_in_block, block)` coordinate of a token's scale tile.

        What :func:`create_paged_scale_tma_tile` is addressed by. Split rather
        than folded into one row index because a fold is bounded by the whole
        pool and a TMA coordinate is signed 32-bit; see that function.

        Args:
            batch_idx: Batch entry whose scales lookup table is read.
            start_tok_idx: First token of the tile, within the entry.

        Returns:
            The row within the block, and the block.
        """
        comptime assert (
            Self.quantization_enabled
        ), "scale_tma_coords requires quantization to be enabled"
        var lut_block_index, tok_in_block_idx = divmod(
            Int(start_tok_idx), Self.page_size
        )
        debug_assert(
            lut_block_index < Int(self.scales_lookup_table.dim[1]()),
            "lut_block_index is OOB. Attempted to access scales LUT column ",
            lut_block_index,
            " with scales_lookup_table inner dim ",
            Int(self.scales_lookup_table.dim[1]()),
        )
        # Rounded down to the 16-byte unit a TMA box must start on, mirroring
        # the flat path. `page_size % TILE == 0` makes this a no-op on every
        # paged operand; it is kept so the two paths round identically.
        return (
            Int32(
                tok_in_block_idx & ~(scale_align_elems[Self.scale_dtype]() - 1)
            ),
            Int32(self.scales_lookup_table[Int(batch_idx), lut_block_index]),
        )

    @inline(.always)
    def kv_tma_coords(
        self, batch_idx: UInt32, tok_idx: UInt32
    ) -> Tuple[Int32, Int32]:
        """The `(row_in_block, block)` coordinate of a token's KV tile.

        What :meth:`create_paged_tma_tile` is addressed by, and the same split
        :meth:`scale_tma_coords` makes for the scale pool. :meth:`row_idx`
        folds these two into `block * stride + row`, and that product is
        bounded by the whole slab rather than by this leaf's share of it: a
        shared-slab allocator hands a small-page leaf millions of blocks, and
        a TMA coordinate is signed 32-bit. Split, each coordinate is bounded
        by something that does not track total cache memory -- the block
        count, and a block's own rows.

        Args:
            batch_idx: Batch entry whose lookup table is read.
            tok_idx: Token within the entry.

        Returns:
            The row within the block, and the block.
        """
        var lut_block_index, tok_in_block_idx = divmod(
            Int(tok_idx), Self.page_size
        )
        debug_assert(
            lut_block_index < Int(self.lookup_table.dim[1]()),
            "lut_block_index is OOB. Attempted to access LUT column ",
            lut_block_index,
            " with lookup_table inner dim ",
            Int(self.lookup_table.dim[1]()),
        )
        return (
            Int32(tok_in_block_idx),
            Int32(self.lookup_table[Int(batch_idx), lut_block_index]),
        )

    @inline(.always)
    def row_idx(self, batch_idx: UInt32, tok_idx: UInt32) -> UInt32:
        """Returns the row idx when viewing the memory as a matrix.

        The fold `block * stride + row` is 32 bits wide, so a leaf MAX does
        not cap at int32 rows (`int32_value_row_ids=False`) must not be
        addressed through it; use :meth:`kv_tma_coords` or a 64-bit offset
        there. Its low bits stay exact, so an alignment residue is safe.
        """
        var lut_block_index, tok_in_block_idx = divmod(
            Int(tok_idx), Self.page_size
        )
        assert tok_in_block_idx < Int(
            self.blocks.dim[1]()
        ), "KVCache tok_idx out of range"

        assert batch_idx < UInt32(
            self.cache_lengths.num_elements()
        ), "batch_idx is oob"
        debug_assert(
            lut_block_index < Int(self.lookup_table.dim[1]()),
            "lut_block_index is OOB. Attempted to access LUT column ",
            lut_block_index,
            " with lookup_table inner dim ",
            Int(self.lookup_table.dim[1]()),
        )
        var block_idx = self.lookup_table.load(
            (Int(batch_idx), lut_block_index)
        )[0]
        # alias row_stride = Int(num_heads * head_size * Self.collection_size)
        return block_idx * self._stride() + UInt32(tok_in_block_idx)

    @inline(.always)
    def populate[
        BN: Int,
        base_alignment: Int,
        pair_cta: Bool = False,
        is_leader: Bool = True,
    ](self, batch_idx: UInt32, base_kv_row: UInt32) -> PagedRowIndices[
        BN, Self.page_size_, pair_cta, is_leader
    ]:
        """SIMD LUT-load the `num_pages` block indices in one shot.

        Computes `result.rows[i] = lookup_table[batch, first_lut_idx+i]
        * stride + tok_in_block` for all `num_pages` entries using one
        (or a small fixed number of) aligned `ld.global.v{N}.u32` loads
        from the lookup table row.

        Invariants:
          - `self.lookup_table.dim[1]` is large enough that a SIMD read
            of `num_pages` uint32s starting at any valid
            `first_lut_idx` stays in bounds (see `PagedKVCacheManager`
            for the allocation-side padding).
          - `base_kv_row % base_alignment == 0` holds at runtime
            (typically `mask.start_column_alignment[...]()`).
            For `num_pages > 1`, `base_alignment` must be at least
            `page_size`, required so `tok_in_block_idx == 0` and the
            SIMD `multiply-add` collapses to a `multiply`. Larger
            `base_alignment` values let us pick a wider SIMD chunk
            (`chunk * page_size` must divide `base_alignment`).

        The per-load width `chunk` is the largest power of two that
        divides both `num_pages` and `base_alignment / page_size`,
        capped at 8. With `base_alignment == BN` (the historical
        contract), this matches the previous behaviour: `chunk =
        min(num_pages & -num_pages, 8)`. With looser alignments
        (e.g. `ChunkedMask` providing only `page_size` alignment when
        `BN > page_size`), the chunk degrades to 1 (scalar loads).

        Parameters:
            BN: Tile row count of the V sub-tile to populate indices for.
            base_alignment: Comptime promise that
                ``base_kv_row % base_alignment == 0`` at runtime; must
                be at least ``page_size`` when ``num_pages > 1``. Larger
                values enable wider SIMD LUT loads.
            pair_cta: Whether this CTA is one of a pair sharing the K
                tile (defaults to `False`).
            is_leader: When ``pair_cta`` is `True`, whether this CTA is
                the leader half (defaults to `True`).

        Args:
            batch_idx: Index of the request in the batch.
            base_kv_row: Base virtual row of the ``BN``-row tile; must
                satisfy ``base_kv_row % base_alignment == 0``.
        """
        comptime Result = PagedRowIndices[
            BN, Self.page_size_, pair_cta, is_leader
        ]
        comptime num_pages = Result.num_pages
        var result = Result()
        comptime if num_pages == 1:
            comptime if base_alignment % Self.page_size == 0:
                # `base_kv_row` is page_size-aligned, so
                # `tok_in_block_idx == 0`: skip the divmod and the
                # `+ tok_in_block` add baked into `row_idx`.
                debug_assert(
                    base_kv_row % UInt32(Self.page_size) == 0,
                    (
                        "PagedKVCache.populate fast path requires"
                        " base_kv_row to be page_size-aligned"
                    ),
                )
                var lut_idx = base_kv_row // UInt32(Self.page_size)
                var block_idx = self.lookup_table.load(
                    (Int(batch_idx), Int(lut_idx))
                )[0]
                result.rows[0] = block_idx * self._stride()
            else:
                result.rows[0] = self.row_idx(batch_idx, base_kv_row)
        else:
            # `chunk` is the largest power of two that
            #   1. divides `num_pages` (so the `comptime for` covers
            #      every LUT entry exactly once), and
            #   2. satisfies `chunk * page_size <= base_alignment` (so
            #      `first_lut_idx = base_kv_row / page_size` is a
            #      multiple of `chunk`, giving the natural
            #      `chunk * 4`-byte alignment the
            #      `ld.global.v{chunk}.u32` emitter needs).
            # Capped at 8 by hardware. With the historical contract of
            # `base_alignment == BN`, `alignment_chunks == num_pages`,
            # and this collapses to `min(num_pages & -num_pages, 8)`.
            comptime num_pages_pow2 = num_pages & -num_pages
            comptime alignment_chunks = base_alignment // Self.page_size
            comptime alignment_chunks_pow2 = (
                alignment_chunks & -alignment_chunks
            )
            comptime chunk = min(min(num_pages_pow2, alignment_chunks_pow2), 8)
            comptime assert (
                chunk >= 1
            ), "base_alignment must be >= page_size when num_pages > 1"
            comptime num_chunks = num_pages // chunk

            var stride = self._stride()
            # `tok_in_block` is zero because `base_alignment` is
            # required to be at least `page_size` whenever
            # `num_pages > 1` (every shipped mask satisfies this; see
            # the chunk derivation above). With
            # `tok_in_block_idx == 0`, `row_idx` collapses to
            # `block_idx * stride`, so the SIMD path emits a plain
            # multiply with no add.
            debug_assert(
                base_kv_row % UInt32(Self.page_size) == 0,
                (
                    "PagedKVCache.populate SIMD path requires"
                    " base_kv_row to be page_size-aligned when"
                    " num_pages > 1"
                ),
            )
            var first_lut_idx = base_kv_row // UInt32(Self.page_size)
            var row_stride = UInt32(self.lookup_table.dynamic_stride(0))
            # The address passed to the `ld.global.v{chunk}.u32`
            # emitter must be naturally aligned to `chunk * 4` bytes
            # AND each `ceildiv(num_pages, chunk)`-width vector load
            # must stay in-bounds of the LUT row. The three runtime
            # invariants below name each independent contract:
            #   1. `row_stride` chunk-aligned — LUT layout contract
            #      (see `_padded_lut_cols` in `cache_manager.py` /
            #      `padded_lut_cols` in `kv_cache_test_utils`).
            #   2. `first_lut_idx` chunk-aligned — mask contract (the
            #      mask's `start_column_alignment` must guarantee
            #      `base_kv_row` is `chunk * page_size`-aligned).
            #   3. `first_lut_idx + num_pages <= row_stride` — LUT
            #      allocation contract (the row has enough columns
            #      for a full SIMD sweep at the rightmost
            #      `first_lut_idx`).
            # Catch any violation under ``MOJO_ASSERT_LEVEL=safe`` so
            # misaligned or OOB vector loads don't silently produce
            # garbage.
            debug_assert(
                row_stride % UInt32(chunk) == 0,
                (
                    "PagedKVCache.populate SIMD path requires the LUT"
                    " row stride (lookup_table.dim[1]) to be"
                    " chunk-aligned. Production allocates via"
                    " `_padded_lut_cols` in cache_manager.py; tests"
                    " should use `padded_lut_cols` from"
                    " kv_cache_test_utils."
                ),
            )
            debug_assert(
                first_lut_idx % UInt32(chunk) == 0,
                (
                    "PagedKVCache.populate SIMD path requires"
                    " first_lut_idx (= base_kv_row / page_size) to be"
                    " chunk-aligned. The mask's"
                    " `start_column_alignment[BM, BN, page_size]()`"
                    " must return a value such that every"
                    " `base_kv_row` is `chunk * page_size`-aligned."
                ),
            )
            debug_assert(
                first_lut_idx + UInt32(num_pages) <= row_stride,
                (
                    "PagedKVCache.populate SIMD path requires the LUT"
                    " row to have at least `first_lut_idx + num_pages`"
                    " columns. Production adds a 16-element tail pad"
                    " in `_padded_lut_cols`."
                ),
            )
            comptime for c in range(num_chunks):
                var simd = self.lookup_table.load[
                    width=chunk, alignment=4 * chunk
                ]((Int(batch_idx), Int(first_lut_idx) + c * chunk))
                var rows_simd = simd * SIMD[.uint32, chunk](stride)
                comptime for i in range(chunk):
                    result.rows[c * chunk + i] = rows_simd[i]
        return result^

    @inline(.always)
    def create_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int = padded_depth[
            Self.dtype, swizzle_mode, Self.kv_params.head_size
        ](),
        fold_chunks: Int = 1,
        row_major: Bool = False,
    ](self, ctx: DeviceContext) raises -> SplitLastDimTMATensorTile[
        Self.dtype,
        coord[BN, 1, BK],
        swizzle_mode,
    ]:
        """Creates a TMA tile for this KV cache.

        A split cache's key and value share one descriptor over the whole
        packed row; a copy selects its columns with a depth offset. The depth
        folds reshape the row into `head_size // gran` chunks, which assumes
        the copy spans the row, so a split cache takes the per-chunk copy.
        """
        comptime assert (
            BK % swizzle_granularity[Self.dtype, swizzle_mode]()
        ) == 0, "BK must be a multiple of swizzle granularity"
        comptime assert not Self.kv_params.is_split() or (
            fold_chunks == 1 and not row_major
        ), "a split KV cache's TMA copies take the per-chunk path"
        # Paged cache collection is (where `$idx` means subsetting that idx):
        # [total_num_blocks, $kv_idx, $layer_idx, page_size, num_heads, head_size]
        #
        # An axis's size is 1 + maximum valid idx
        # Idx calc is:
        # block_idx * self._stride() + tok_in_block_idx
        # max values
        # (total_blocks - 1) * self._stride() + Self.page_size - 1
        # yields number of rows:
        # (total_blocks - 1) * self._stride() + Self.page_size
        #
        # Create a view that accounts for the paged layout
        var total_blocks = Int(self.blocks.dim[0]())
        # 64-bit, as `num_kv_rows` is. The product spans the pool, and a shared
        # slab hands a small-page leaf millions of blocks.
        var rows = Int(total_blocks - 1) * Int(self._stride()) + Int(
            Self.page_size
        )
        # A TMA tile coordinate is SIGNED 32-bit, and the kernels address this
        # descriptor by `row_idx`, whose span tracks total cache memory rather
        # than this leaf's share of it. Refuse here rather than hand a kernel a
        # negative row, which `OOBFill.NONE` turns into a silently zero-filled
        # key tile. The scale pool retired the same ceiling by splitting the
        # coordinate into (block, row_in_block). This descriptor has not yet.
        if rows >= 1 << 31:
            raise Error(
                t"paged KV row span {rows} exceeds the signed 32-bit TMA"
                t" coordinate. Lower --max-batch-size, or split this descriptor"
                t" into (block, row_in_block) as the scale pool already is."
            )
        comptime smem_dim = coord[BN, 1, BK]
        comptime gmem_dim = coord[
            -1, Self.kv_params.num_heads, Self.kv_params.head_size
        ]
        return create_split_tma[
            smem_dim,
            gmem_dim,
            swizzle_mode,
            fold_chunks=fold_chunks,
            row_major=row_major,
        ](ctx, self.blocks.ptr, rows)

    @inline(.always)
    def create_paged_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int = padded_depth[
            Self.dtype, swizzle_mode, Self.kv_params.head_size
        ](),
        pool_row_tokens: Int = 1,
    ](
        self,
        ctx: DeviceContext,
        out res: SplitLastDimTMATensorTile[
            Self.dtype, coord[1, BN, 1, BK], swizzle_mode
        ],
    ) raises:
        """Builds a `total_blocks x page_size x heads x depth` KV descriptor.

        The split counterpart of :meth:`create_tma_tile`, addressed by
        :meth:`kv_tma_coords` rather than by :meth:`row_idx`. The flat
        descriptor folds the block into the row coordinate, and that product
        spans the whole shared slab, so it leaves signed 32 bits while the
        slab is still an ordinary size. Here the block is its own coordinate
        and neither one tracks total cache memory. The scale pool retired the
        same ceiling the same way; see :func:`create_paged_scale_tma_tile`.

        `page_size` is the extent rather than the block pitch: only a page of
        a block's `num_layers * page_size` rows belong to this layer, and they
        are contiguous, so the layer rides in `ptr` and the rest is stride.
        Declaring the pitch instead would run the last block's extent past the
        allocation by the layer's own offset.

        A tile never straddles a block, which is what lets the block be
        constant across one copy: the consumers assert `page_size == 0` or
        `page_size % BN == 0` and route any other page to a scalar kernel.

        Parameters:
            swizzle_mode: TMA swizzle for the innermost dimension.
            BN: Rows per tile.
            BK: Depth per tile, padded to the swizzle granularity.
            pool_row_tokens: Token rows that make up one descriptor row. A
                key spread over that many consecutive tokens is contiguous,
                because a page's rows are, so the descriptor reads it as one
                `pool_row_tokens * head_size`-wide row.

        Args:
            ctx: Device context used to create the TMA descriptor.

        Returns:
            The TMA descriptor.
        """
        comptime assert (
            BK % swizzle_granularity[Self.dtype, swizzle_mode]()
        ) == 0, "BK must be a multiple of swizzle granularity"
        comptime assert Self.page_size > 0, (
            "create_paged_tma_tile requires a paged operand; a ragged one has"
            " no block to split the coordinate on"
        )
        # [total_num_blocks, $kv_idx, $layer_idx, page_size, num_heads,
        # head_size], subset at kv and layer, so `blocks.ptr` already carries
        # this layer's offset and `stride[0]` is the whole per-block pitch.
        comptime assert pool_row_tokens == 1 or (
            Self.kv_params.num_heads == 1
            and Self.page_size % pool_row_tokens == 0
        ), (
            "a pooled row is contiguous only with one head and whole pools per"
            " page"
        )
        var total_blocks = Int(self.blocks.dim[0]())
        _check_tma_block_count(total_blocks)
        var block_pitch = Int(self.blocks.dynamic_stride(0))
        comptime heads = Self.kv_params.num_heads
        comptime depth = Self.kv_params.head_size * pool_row_tokens
        comptime rows = Self.page_size // pool_row_tokens
        var kv_tensor = self.blocks.reshape(
            InternalLayout(
                Coord(total_blocks, rows, heads, depth),
                Coord(block_pitch, heads * depth, depth, Idx[1]),
            ),
        )
        res = create_tensor_tile[
            res.tile_shape,
            swizzle_mode=swizzle_mode,
            __tile_shape=res.tile_shape,
            __desc_shape=res.desc_shape,
        ](ctx, kv_tensor)

    @inline(.always)
    def create_index_scale_tma_tile[
        TILE: Int
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        Self.scale_dtype,
        coord[1, flat_scale_window[Self.scale_dtype, TILE]()],
    ]:
        """Creates a flat TMA descriptor over the scale pool."""
        comptime assert (
            Self.quantization_enabled
        ), "create_index_scale_tma_tile requires quantization to be enabled"
        # A flat 1-D window means consecutive tokens are consecutive elements,
        # which holds only when a token owns exactly one scale: the scale
        # layout's inner extents are [num_heads, head_dim_granularity], so
        # their product is the token-to-token stride.
        comptime assert (
            Self.kv_params.num_heads * Self.head_dim_granularity == 1
        ), (
            "the flat scale window needs exactly one scale per token; this"
            " cache stores num_heads * head_dim_granularity of them"
        )
        # `scale_row_idx` is block-relative, so a box straddles two physical
        # blocks -- which are NOT adjacent in the pool -- unless a page holds a
        # whole number of them. The slack past the tile is staged and discarded,
        # so it may run into the next block; the tile must not.
        comptime assert Self.page_size % TILE == 0, (
            "a scale box's key tile must not straddle a page; page_size must be"
            " a multiple of TILE"
        )
        # The caller reads the base's alignment residual ONCE and reuses it on
        # every tile, which holds only if the per-tile term never shifts it.
        # `tok_in_block` moves in multiples of TILE (aligned by the assert
        # above), so the block stride is the remaining term.
        comptime align = scale_align_elems[Self.scale_dtype]()
        debug_assert(
            self._scale_stride() % UInt32(align) == 0,
            (
                "scale pool block stride must be 16-byte aligned, or a tile's"
                " scale base shifts residue between blocks"
            ),
        )
        # `page_size` rows per block, not `_scale_stride`: the pitch counts
        # every layer's scales, and `scales_raw_ptr` already sits on this
        # layer's, so declaring the pitch would run the last block past the
        # allocation. The other layers are stride.
        return create_paged_scale_tma_tile[
            Self.scale_dtype, flat_scale_window[Self.scale_dtype, TILE]()
        ](
            ctx,
            self.scales_raw_ptr(),
            Int(self.scales.value().dim[0]()),
            Self.page_size,
            Int(self._scale_stride()),
        )

    @inline(.always)
    def create_gather4_tma_tile[
        *,
        tile_height: Int = 4,
        tile_width: Int,
        tile_stride: Int = tile_width,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
        tma_dtype: DType = Self.dtype,
        l2_promotion: TensorMapL2Promotion = TensorMapL2Promotion.NONE,
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        tma_dtype,
        tile_shape=coord[
            tile_height,
            _gather4_box_width[tma_dtype, tile_width, swizzle_mode](),
        ],
        desc_shape=coord[
            1,
            _gather4_box_width[tma_dtype, tile_width, swizzle_mode](),
        ],
    ]:
        """Creates a 2D TMA gather4 descriptor for this KV cache.

        The descriptor views the KV cache as a flat 2D matrix of
        ``[num_kv_rows, tile_width]`` and is configured for gather4 operations
        that load 4 non-contiguous rows per TMA instruction. The box width
        is derived from the swizzle mode; for SWIZZLE_NONE it equals
        ``tile_width``.

        When ``tma_dtype`` differs from ``Self.dtype``, the underlying data
        pointer is bitcast to ``tma_dtype`` at descriptor creation time.

        Parameters:
            tile_height: Number of rows in the tile. Must be a multiple of 4.
                Defaults to 4 for backward compatibility.
            tile_width: Number of elements per row to load (box width) in
                ``tma_dtype`` elements.
            tile_stride: Row stride in elements in global memory. Defaults to
                ``tile_width``. Use a larger value when the global row is
                wider than the portion to load.
            swizzle_mode: TMA swizzle mode for shared memory access pattern.
                Defaults to SWIZZLE_NONE.
            tma_dtype: The data type used for the TMA descriptor. Defaults to
                ``Self.dtype``. When different, the pointer is bitcast.
            l2_promotion: L2 cache promotion hint for TMA loads. Defaults to
                NONE.

        Args:
            ctx: The CUDA device context used to create the TMA descriptor.

        Returns:
            A TMATensorTile with box width derived from the swizzle mode.
        """
        return create_tma_tile_gather4[
            tma_dtype,
            tile_height=tile_height,
            tile_width=tile_width,
            tile_stride=tile_stride,
            swizzle_mode=swizzle_mode,
            l2_promotion=l2_promotion,
        ](
            ctx,
            self.blocks.ptr.unsafe_bitcast[Scalar[tma_dtype]](),
            self.num_kv_rows(),
        )

    @inline(.always)
    def create_rope_tma_tile[
        swizzle_mode: TensorMapSwizzle,
        *,
        BN: Int,
        BK: Int,
        padded_depth: Int,
    ](
        self,
        ctx: DeviceContext,
        out tma: SplitLastDimTMATensorTile[
            .bfloat16,
            coord[BN, 1, BK],
            swizzle_mode,
        ],
    ) raises:
        """Creates a BF16 TMA tile for the rope portion of the per-tensor rope-aware KV cache.

        In the per-tensor rope-aware layout each token row is:
          `padded_depth` FP8 bytes (content) | `BK` BF16 elements (rope)
        Total row bytes = padded_depth + BK * 2.

        The TMA descriptor points at the rope data by offsetting `blocks.ptr`
        by `padded_depth` bytes, then reinterpreting as BF16. The global
        memory stride dimension (last dim of gmem_shape) is the total row size
        expressed in BF16 units: (padded_depth + BK * 2) // 2.
        """
        comptime assert (
            BK % swizzle_granularity[.bfloat16, swizzle_mode]()
        ) == 0, "BK must be a multiple of swizzle granularity for BF16"
        # Compute the total row width in BF16 elements:
        #   padded_depth FP8 bytes + BK BF16 elements
        #   = (padded_depth + BK * 2) bytes total
        #   = (padded_depth + BK * 2) // 2 BF16 elements per row
        comptime bf16_row_stride = (padded_depth + BK * 2) // 2

        var total_blocks = self.blocks.dim[0]()
        # 64-bit, as the non-rope sibling.
        var rows = Int(total_blocks - 1) * Int(self._stride()) + Int(
            Self.page_size
        )
        # Offset past the FP8 content to reach the BF16 rope data,
        # then reinterpret the pointer as BF16.
        var rope_ptr = self.blocks.ptr.unsafe_offset(
            padded_depth
        ).unsafe_bitcast[BFloat16]()
        comptime smem_dim = coord[BN, 1, BK]
        comptime gmem_dim = coord[-1, Self.kv_params.num_heads, bf16_row_stride]
        tma = create_split_tma[smem_dim, gmem_dim, swizzle_mode](
            ctx, rope_ptr, rows
        )

    @inline(.always)
    def create_rope_gather4_tma_tile[
        *,
        tile_height: Int = 4,
        tile_width: Int,
        padded_depth: Int,
        swizzle_mode: TensorMapSwizzle = TensorMapSwizzle.SWIZZLE_NONE,
        l2_promotion: TensorMapL2Promotion = TensorMapL2Promotion.NONE,
    ](self, ctx: DeviceContext) raises -> TMATensorTile[
        .bfloat16,
        tile_shape=coord[
            tile_height,
            _gather4_box_width[.bfloat16, tile_width, swizzle_mode](),
        ],
        desc_shape=coord[
            1,
            _gather4_box_width[.bfloat16, tile_width, swizzle_mode](),
        ],
    ]:
        """Creates a BF16 gather4 TMA descriptor for the rope portion of the
        KV cache.

        For the per-tensor rope-aware layout each token row is stored as
        ``padded_depth`` FP8 bytes (content) followed by BF16 rope elements.
        The total row width in BF16 units is
        ``(padded_depth + tile_width * 2) // 2``.

        This method offsets ``blocks.ptr`` by ``padded_depth`` bytes,
        reinterprets as BF16, and creates a gather4 TMA descriptor whose row
        stride is the full row width in BF16 elements.
        """
        var rope_ptr = self.blocks.ptr.unsafe_offset(
            padded_depth
        ).unsafe_bitcast[BFloat16]()
        return create_tma_tile_gather4[
            .bfloat16,
            tile_height=tile_height,
            tile_width=tile_width,
            swizzle_mode=swizzle_mode,
            l2_promotion=l2_promotion,
        ](ctx, rope_ptr, self.num_kv_rows())

    @inline(.always)
    def _get_idx(
        self, bs: Int, head_idx: Int, tok_idx: Int, head_dim_idx: Int
    ) -> DynamicCoord[.int64, 4]:
        debug_assert(
            head_idx < Self.kv_params.num_heads,
            "KVCache head_idx out of range (",
            head_idx,
            ")",
        )
        assert (
            head_dim_idx < Self.kv_params.head_size
        ), "KVCache head_dim_idx is out of range"

        var lut_block_idx, tok_in_block_idx = divmod(tok_idx, self.page_size)

        assert tok_in_block_idx < Int(
            self.blocks.dim[1]()
        ), "KVCache tok_idx out of range"

        assert bs < self.cache_lengths.num_elements(), "batch_idx is oob"
        debug_assert(
            lut_block_idx < Int(self.lookup_table.dim[1]()),
            "lut_block_idx is OOB. Attempted to access LUT column ",
            lut_block_idx,
            " with lookup_table inner dim ",
            Int(self.lookup_table.dim[1]()),
        )
        var block_idx = Int(self.lookup_table.load((bs, lut_block_idx)))
        return dyn_coord[.int64](
            (
                block_idx,
                tok_in_block_idx,
                head_idx,
                head_dim_idx,
            ),
        )

    @inline(.always)
    def _get_scale_idx(
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
    ) -> DynamicCoord[.int64, 4]:
        debug_assert(
            head_idx < Self.kv_params.num_heads,
            "KVCache head_idx out of range (",
            head_idx,
            ")",
        )
        var lut_block_idx, tok_in_block_idx = divmod(tok_idx, self.page_size)

        assert tok_in_block_idx < Int(
            self.blocks.dim[1]()
        ), "KVCache tok_idx out of range"

        assert bs < self.cache_lengths.num_elements(), "batch_idx is oob"
        debug_assert(
            lut_block_idx < Int(self.scales_lookup_table.dim[1]()),
            "lut_block_idx is OOB. Attempted to access scales LUT column ",
            lut_block_idx,
            " with scales_lookup_table inner dim ",
            Int(self.scales_lookup_table.dim[1]()),
        )
        var block_idx = Int(self.scales_lookup_table[bs, lut_block_idx])
        # floordiv: head_dim_idx is the *start* of the quantization block
        # (e.g. 0, 64, 128, …), so we want which block slot this maps to.
        # ceildiv would be wrong here: ceildiv(64, 64) == 1 (correct for the
        # second block) but ceildiv(0, 64) == 0 (OK), ceildiv(63, 64) == 1
        # (wrong — element 63 is still in block 0). floordiv correctly maps
        # any element at position d to block d // granularity.
        var scale_block_idx = head_dim_idx // Self.quantization_granularity
        return dyn_coord[.int64](
            (
                block_idx,
                tok_in_block_idx,
                head_idx,
                scale_block_idx,
            ),
        )

    @inline(.always)
    def load[
        width: Int,
        output_dtype: DType = Self.dtype,
    ](self, bs: Int, head_idx: Int, tok_idx: Int, head_dim_idx: Int) -> SIMD[
        output_dtype, width
    ]:
        """Loads an element from the given index."""

        comptime if Self.quantization_enabled:
            comptime assert output_dtype != Self.dtype, (
                "Output type should not be FP8 when KVCache quantization is"
                " disabled"
            )

        var idx = self._get_idx(bs, head_idx, tok_idx, head_dim_idx)

        comptime if Self.quantization_enabled:
            var quantized_val = self.blocks.load[width=width](idx)
            var scale = self.load_scale[width=1](
                bs, head_idx, tok_idx, head_dim_idx
            )
            var dequantized = quantized_val.cast[Self.scale_dtype]() * scale
            return dequantized.cast[output_dtype]()
        else:
            return self.blocks.load[width=width](idx).cast[output_dtype]()

    @inline(.always)
    def store(
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
        val: SIMD[Self.dtype, ...],
    ):
        """Stores an element at the given index.

        Silently skips the write when the LUT entry for
        ``(bs, tok_idx // page_size)`` resolves outside the block pool, i.e.
        when ``block_idx`` is not in ``[0, total_num_blocks)``. The table is a
        staged graph input, so a cell no step wrote reads ``0`` (the staging
        arena is zeroed when it is allocated, except on a compile-only virtual
        device, where nothing runs); this guard bounds any other word, which a
        corrupted arena or a caller staging an id outside the pool can produce.

        The cache manager's own unassigned-slot fill does *not* resolve out of
        the pool: it stages ``total_num_pages`` (see ``cache_manager.py``'s
        ``lut_table_np.fill(self._total_num_pages)``), and ``allocate_buffers``
        appends that null page after the pool. That address is in bounds by
        design, so it stores like any other.
        """
        var lut_block_idx, tok_in_block_idx = divmod(tok_idx, self.page_size)
        debug_assert(
            head_idx < Self.kv_params.num_heads,
            "KVCache head_idx out of range (",
            head_idx,
            ")",
        )
        assert (
            head_dim_idx < Self.kv_params.head_size
        ), "KVCache head_dim_idx is out of range"
        assert tok_in_block_idx < Int(
            self.blocks.dim[1]()
        ), "KVCache tok_idx out of range"
        var block_idx = Int(self.lookup_table.load((bs, lut_block_idx)))
        if block_idx >= Int(self.blocks.dim[0]()):
            return
        self.blocks.store(
            (block_idx, tok_in_block_idx, head_idx, head_dim_idx), val
        )

    @inline(.always)
    def load_scale[
        width: Int
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
    ) -> SIMD[
        Self.scale_dtype, width
    ]:
        """Loads a quantization scale from the given index.

        Parameters:
            width: SIMD vector width of the returned scale values in
                elements.

        Args:
            bs: Index of the request in the batch, in
                ``[0, num_requests)``.
            head_idx: Attention head index in
                ``[0, kv_params.num_heads)``.
            tok_idx: Token position within the request's sequence.
            head_dim_idx: Starting element offset within the head
                dimension, in ``[0, kv_params.head_size)``; the scale
                slot is ``head_dim_idx // quantization_granularity``.
        """
        comptime assert (
            Self.quantization_enabled
        ), "Scales only exist for quantized KVCache"
        assert (
            self.scales is not None
        ), "Scales missing, yet KVCache quantization enabled"
        var idx = self._get_scale_idx(bs, head_idx, tok_idx, head_dim_idx)
        return self.scales.value().load[width=width](idx)

    @inline(.always)
    def store_scale[
        scales_dtype: DType = Self.scale_dtype, width: Int = 1
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
        scales: SIMD[scales_dtype, width],
    ):
        """Stores the quantization scales at the given index.

        Silently skips the write when the LUT entry resolves outside the scale
        pool, for the same reason :meth:`store` does.
        """
        # `scales_dtype`/`width` are inferred from the `scales` argument.
        # `scales_dtype` is definitionally equal to `Self.scale_dtype` (the
        # derived `scale_dtype_.or_else(dtype_)` alias) but the compiler cannot
        # fold the derived alias through the arg->param conversion, so the free
        # parameter accepts the caller's SIMD and the body rebinds to the
        # (equal) field element type. Remove once MOCO-4337 is fixed.
        comptime assert (
            scales_dtype == Self.scale_dtype
        ), "scales element dtype must match the cache's scale_dtype"
        var lut_block_idx, tok_in_block_idx = divmod(tok_idx, self.page_size)
        var block_idx = Int(self.scales_lookup_table[bs, lut_block_idx])
        if block_idx >= Int(self.scales.value().dim[0]()):
            return
        var scale_block_idx = head_dim_idx // Self.quantization_granularity
        self.scales.value().store(
            (block_idx, tok_in_block_idx, head_idx, scale_block_idx),
            rebind[SIMD[Self.scale_dtype, width]](scales),
        )

    @inline(.always)
    def load_quantized[
        width: Int
    ](
        self,
        bs: Int,
        head_idx: Int,
        tok_idx: Int,
        head_dim_idx: Int,
    ) -> SIMD[
        Self.dtype, width
    ]:
        """Loads a quantized element from the given index."""
        comptime assert Self.quantization_enabled, (
            "Output type should not be quantized when KVCache quantization is"
            " disabled"
        )
        var idx = self._get_idx(bs, head_idx, tok_idx, head_dim_idx)
        return self.blocks.load[width=width](idx)

    def empty_cache(self) -> Bool:
        """Returns true if the cache_lengths for all requests is 0,
        false otherwise."""
        return self.max_cache_length == 0

    def max_prompt_length(self) -> UInt32:
        """Returns the maximum sequence length across all batches of the current
        request."""
        return self.max_seq_length

    def max_context_length(self) -> UInt32:
        """Returns the maximum cache length used across all batches of the
        current request."""
        return self.max_cache_length

    @inline(.always)
    def block_paged_ptr[
        tile_size: Int
    ](
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        comptime assert (
            tile_size <= Self.page_size and Self.page_size % tile_size == 0
        ), (
            "Invalid tile size for PagedKVCache. tile_size must be less"
            " than or equal to the page size and divisible by the page size"
        )

        var full_block_idx = self._get_idx(
            batch_idx, head_idx, start_tok_idx, head_dim_idx
        )

        return self.blocks.ptr_at_offset(full_block_idx).as_unsafe_any_origin()

    @inline(.always)
    def block_paged_storage[
        tile_size: Int
    ](
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> Self.blocks_engine.StorageType[
        Self.dtype, MutAnyOrigin, AddressSpace.generic
    ]:
        """Offsets the blocks handle to a paged block through the engine.

        The pointer-returning `block_paged_ptr` drops the engine, so callers
        that need an engine-carrying tile take this instead.

        Parameters:
            tile_size: Tile size in rows used to compute the paged block.

        Args:
            batch_idx: Batch index of the request.
            start_tok_idx: Starting token index within the batch.
            head_idx: KV head index.
            head_dim_idx: Index along the head dimension (defaults to 0).

        Returns:
            The blocks storage handle advanced to the paged block.
        """
        comptime assert (
            tile_size <= Self.page_size and Self.page_size % tile_size == 0
        ), (
            "Invalid tile size for PagedKVCache. tile_size must be less"
            " than or equal to the page size and divisible by the page size"
        )

        var full_block_idx = self._get_idx(
            batch_idx, head_idx, start_tok_idx, head_dim_idx
        )
        return rebind[
            Self.blocks_engine.StorageType[
                Self.dtype, MutAnyOrigin, AddressSpace.generic
            ]
        ](
            self.blocks._offset_storage(
                Scalar[Self.blocks_tt_type.linear_idx_type](
                    Int(self.blocks.layout(full_block_idx))
                )
            )
        )

    @inline(.always)
    def scales_block_paged_ptr(
        self,
        batch_idx: Int,
        start_tok_idx: Int,
        head_idx: Int,
        head_dim_idx: Int = 0,
    ) -> MutPointer[Scalar[Self.scale_dtype], MutAnyOrigin]:
        """Returns a pointer to the scales block at the requested indices."""
        comptime assert (
            self.quantization_enabled
        ), "Quantization must be enabled to request scales block"
        var full_scale_block_idx = self._get_scale_idx(
            batch_idx, head_idx, start_tok_idx, head_dim_idx
        )
        assert self.scales is not None, "Quantization scale factors not set."
        var scales_block = self.scales.value()

        var scales_ptr = scales_block.ptr.unsafe_offset(
            Int(scales_block.layout(full_scale_block_idx))
        )
        return scales_ptr.as_unsafe_any_origin()

    @inline(.always)
    def scales_raw_ptr(
        self,
    ) -> MutPointer[Scalar[Self.scale_dtype], MutAnyOrigin]:
        """Returns the base pointer to the scales tensor, or a
        dangling pointer if scales are not set."""

        comptime if Self.quantization_enabled:
            return self.scales.value().ptr.as_unsafe_any_origin()
        # SAFETY: Only reached when quantization is disabled; callers guard
        # scales access behind comptime `quantization_enabled` checks.
        return MutPointer[
            Scalar[Self.scale_dtype], MutAnyOrigin
        ].unsafe_dangling()

    @always_inline
    def blocks_raw_ptr(
        self,
    ) -> MutPointer[Scalar[Self.dtype], MutAnyOrigin]:
        """Returns the base pointer to the blocks tensor."""
        return self.blocks.ptr.as_unsafe_any_origin()


trait KVCollectionT(ImplicitlyCopyable):
    """Trait for a pair of caches (keys and values)."""

    comptime CacheType: KVCacheT
    comptime name_str: StaticString
    comptime dtype: DType
    comptime kv_params: KVCacheStaticParams

    def get_key_cache(self, layer_idx: Int) -> Self.CacheType:
        ...

    def get_value_cache(self, layer_idx: Int) -> Self.CacheType:
        ...

    def cache_length(self, bs_idx: Int) -> Int:
        ...

    def rows_view(
        self,
        first_row: Int,
        num_rows: Int,
        max_seq_length: UInt32,
        max_cache_length: UInt32,
    ) -> Self:
        """Returns this collection restricted to batch rows
        `[first_row, first_row + num_rows)`, with the given max lengths.

        The blocks are shared, not copied.
        """
        ...


struct ContinuousBatchingKVCacheCollection[
    dtype_: DType,
    kv_params_: KVCacheStaticParams,
    blocks_origin: MutOrigin,
    cache_lengths_origin: ImmOrigin,
    lookup_table_origin: ImmOrigin,
](KVCollectionT):
    """This is a "view" of the cache for the given sequences
    in the batch.

    Parameters:
        dtype_: The dtype of the kv-cache.
        kv_params_: The kv-cache static parameters.
        blocks_origin: Origin of the KV cache blocks buffer.
        cache_lengths_origin: Origin of the cache lengths buffer.
        lookup_table_origin: Origin of the lookup table buffer.

    This object does not own the underlying buffers in k_cache and v_cache,
    it's borrowing them from the BlockWrappers in our KVCacheManager.
    """

    comptime name_str = "continuous_batching"
    comptime dtype = Self.dtype_
    comptime kv_params = Self.kv_params_
    # Collections at the MOGG boundary retain raw-pointer-backed DefaultEngine
    # views, not owning DeviceBuffers. The runtime keeps buffers alive externally;
    # those keepalives need not become DevicePassable collection fields.
    comptime CacheType = ContinuousBatchingKVCache[
        Self.dtype,
        Self.kv_params,
        Self.blocks_origin,
        DefaultEngine[element_width=1],
        Self.cache_lengths_origin,
        DefaultEngine[element_width=1],
        Self.lookup_table_origin,
        DefaultEngine[element_width=1],
    ]
    comptime scale_dtype: DType = Self.CacheType.scale_dtype

    # Shape is [num_blocks, 2, num_layers, max_seq_len, num_heads, head_size].
    # Direct row-major TileTensor layout: the four leading dims are runtime
    # (Int64), so every stride that folds one in is also runtime.
    comptime blocks_tt_layout = InternalLayout[
        shape_types=Coord[
            Int64,
            Int64,
            Int64,
            Int64,
            ComptimeInt[Self.kv_params.num_heads],
            ComptimeInt[Self.kv_params.head_size],
        ].element_types,
        stride_types=Coord[
            Int64,
            Int64,
            Int64,
            ComptimeInt[Self.kv_params.num_heads * Self.kv_params.head_size],
            ComptimeInt[Self.kv_params.head_size],
            ComptimeInt[1],
        ].element_types,
    ]
    comptime blocks_tt_type = TileTensor[
        Self.dtype, Self.blocks_tt_layout, Self.blocks_origin
    ]

    var blocks: Self.blocks_tt_type
    var cache_lengths: Self.CacheType.cache_lengths_tt_type
    var lookup_table: Self.CacheType.lookup_table_tt_type
    var max_seq_length: UInt32
    var max_cache_length: UInt32
    var kv_cache_dynamic_shape: DynamicCoord[.int64, 4]
    var kv_cache_dynamic_strides: DynamicCoord[.int64, 4]

    def __init__(
        out self,
        blocks: TileTensor[
            Self.dtype, _, Self.blocks_origin, linear_idx_type=_
        ],
        cache_lengths: TileTensor[
            .uint32, _, Self.cache_lengths_origin, linear_idx_type=_
        ],
        lookup_table: TileTensor[
            .uint32, _, Self.lookup_table_origin, linear_idx_type=_
        ],
        max_seq_length: UInt32,
        max_cache_length: UInt32,
    ):
        """Constructs the collection from tensors of any layout with its
        shape, such as the graph compiler's `to_tile_tensor()` views."""
        self.blocks = _as_cache_tt[
            Self.blocks_tt_layout, Self.blocks_tt_type.Engine
        ](blocks)
        self.cache_lengths = _as_cache_tt[
            Self.CacheType.cache_lengths_tt_layout,
            Self.CacheType.cache_lengths_tt_type.Engine,
        ](cache_lengths)
        self.lookup_table = _as_cache_tt[
            Self.CacheType.lookup_table_tt_layout,
            Self.CacheType.lookup_table_tt_type.Engine,
        ](lookup_table)
        self.max_seq_length = max_seq_length
        self.max_cache_length = max_cache_length
        self.kv_cache_dynamic_shape, self.kv_cache_dynamic_strides = (
            _compute_kv_cache_dynamic_shape_strides[4, [1, 2]](self.blocks)
        )

    @inline(.always)
    def get_key_cache(self, layer_idx: Int) -> Self.CacheType:
        return self._get_cache[0](layer_idx)

    @inline(.always)
    def get_value_cache(self, layer_idx: Int) -> Self.CacheType:
        return self._get_cache[1](layer_idx)

    @inline(.always)
    def _get_cache[kv_idx: Int](self, layer_idx: Int) -> Self.CacheType:
        comptime assert (
            not Self.kv_params.is_split()
        ), "a split KV cache is paged only"
        assert (
            kv_idx == 0 or self.blocks.dim[1]() > 1
        ), "invalid kv_idx for MLA cache"
        var offset = Int(
            self.blocks.layout(
                dyn_coord[.int64](
                    (
                        0,
                        kv_idx,
                        layer_idx,
                        0,
                        0,
                        0,
                    )
                )
            )
        )
        return self.CacheType(
            _make_cache_tt[
                Self.CacheType.dtype,
                Self.CacheType.blocks_tt_layout,
                4,
                Engine=Self.CacheType.blocks_engine,
            ](
                self.blocks.ptr.unsafe_offset(offset),
                self.kv_cache_dynamic_shape,
                self.kv_cache_dynamic_strides,
            ),
            self.cache_lengths,
            self.lookup_table,
            self.max_seq_length,
            self.max_cache_length,
        )

    def cache_length(self, bs_idx: Int) -> Int:
        return Int(self.cache_lengths.load((bs_idx,)))

    def rows_view(
        self,
        first_row: Int,
        num_rows: Int,
        max_seq_length: UInt32,
        max_cache_length: UInt32,
    ) -> Self:
        """Returns this collection restricted to batch rows
        `[first_row, first_row + num_rows)`, with the given max lengths.

        The blocks are shared, not copied.
        """
        # A strided table's rows sit at its row stride, so each table is
        # offset and shaped by its own stride.
        var view = self
        view.cache_lengths = _as_cache_tt[
            Self.CacheType.cache_lengths_tt_layout,
            Self.CacheType.cache_lengths_engine,
        ](
            TileTensor(
                self.cache_lengths.unsafe_ptr().unsafe_offset(
                    first_row
                    * Int(self.cache_lengths.layout.stride[0]().value())
                ),
                InternalLayout(
                    Coord(Int64(num_rows)),
                    Coord(Int64(self.cache_lengths.layout.stride[0]().value())),
                ),
            )
        )
        view.lookup_table = _as_cache_tt[
            Self.CacheType.lookup_table_tt_layout,
            Self.CacheType.lookup_table_engine,
        ](
            TileTensor(
                self.lookup_table.unsafe_ptr().unsafe_offset(
                    first_row
                    * Int(self.lookup_table.layout.stride[0]().value())
                ),
                InternalLayout(
                    Coord(Int64(num_rows)),
                    Coord(Int64(self.lookup_table.layout.stride[0]().value())),
                ),
            )
        )
        view.max_seq_length = max_seq_length
        view.max_cache_length = max_cache_length
        return view


struct PagedKVCacheCollection[
    dtype_: DType,
    kv_params_: KVCacheStaticParams,
    page_size: Int,
    blocks_origin: MutOrigin,
    cache_lengths_origin: ImmOrigin,
    lookup_table_origin: ImmOrigin,
    scales_origin: MutOrigin,
    *,
    scale_dtype_: Optional[DType] = None,
    quantization_granularity_: Int = 1,
](KVCollectionT):
    """Paged pair of key and value caches backed by a block-allocated tensor.

    Stores both the K and V caches in a single 6D block tensor of shape
    `[total_num_blocks, 2, num_layers, page_size, num_heads, head_size]`
    (the `2` collapses to `1` under Multi-head Latent Attention), along with
    per-request cache lengths and a lookup table mapping logical batches to
    physical blocks. Supports optional quantization scales stored in a parallel
    tensor with `head_dim_granularity` as the inner dimension.

    ## Padded pages and `page_stride`

    `page_stride` is the distance in elements from one page to the next; -1
    means the pages are packed and the product of the dimensions inside a page
    is already right. Padding lands entirely in that one stride.

    The tensor passed in still describes packed pages, so a padded
    `page_stride` addresses beyond the extent it declares. The allocator owes
    `total_num_blocks * page_stride` elements behind it.
    """

    comptime name_str = "paged"
    comptime dtype = Self.dtype_
    comptime kv_params = Self.kv_params_
    comptime scale_dtype = Self.scale_dtype_.or_else(Self.dtype_)
    # Collections at the MOGG boundary retain raw-pointer-backed DefaultEngine
    # views, not owning DeviceBuffers. The runtime keeps buffers alive externally;
    # those keepalives need not become DevicePassable collection fields.
    comptime CacheType = PagedKVCache[
        Self.dtype,
        Self.kv_params,
        Self.page_size,
        Self.blocks_origin,
        Self.blocks_tt_type.Engine,
        Self.cache_lengths_origin,
        DefaultEngine[element_width=1],
        Self.lookup_table_origin,
        DefaultEngine[element_width=1],
        Self.scales_origin,
        DefaultEngine[element_width=1],
        scale_dtype_=Self.scale_dtype_,
        quantization_granularity_=Self.quantization_granularity_,
    ]

    # Shape is [total_num_blocks, 2, num_layers, page_size, num_heads, head_size].
    # Matrix view is
    # (total_num_blocks, 2, num_layers, page_size) x (num_heads, head_size)
    # Direct row-major TileTensor layout. dims 0 and 2 (total_num_blocks and
    # num_layers) are runtime, so strides[0..1] that fold them in are runtime.
    comptime blocks_tt_layout = InternalLayout[
        shape_types=Coord[
            Int64,
            ComptimeInt[Self.kv_params.num_planes()],
            Int64,
            ComptimeInt[Self.page_size],
            ComptimeInt[Self.kv_params.num_heads],
            ComptimeInt[Self.kv_params.head_size],
        ].element_types,
        stride_types=Coord[
            Int64,
            Int64,
            ComptimeInt[
                Self.page_size
                * Self.kv_params.num_heads
                * Self.kv_params.head_size
            ],
            ComptimeInt[Self.kv_params.num_heads * Self.kv_params.head_size],
            ComptimeInt[Self.kv_params.head_size],
            ComptimeInt[1],
        ].element_types,
    ]
    comptime blocks_tt_type = TileTensor[
        Self.dtype, Self.blocks_tt_layout, Self.blocks_origin
    ]

    # Match PagedKVCache.head_dim_granularity.
    comptime head_dim_granularity = ceildiv(
        Self.kv_params.head_size - Self.kv_params.fp8_tail_size,
        Self.CacheType.quantization_granularity,
    )
    # Define scales tensor with shape [total_num_blocks, 2, num_layers, page_size, num_heads, granularity]
    # Direct row-major TileTensor layout, mirroring `blocks_tt_layout` but with
    # `head_dim_granularity` as the inner dim. dims 0 and 2 are runtime.
    comptime scales_tt_layout = InternalLayout[
        shape_types=Coord[
            Int64,
            ComptimeInt[Self.kv_params.num_planes()],
            Int64,
            ComptimeInt[Self.page_size],
            ComptimeInt[Self.kv_params.num_heads],
            ComptimeInt[Self.head_dim_granularity],
        ].element_types,
        stride_types=Coord[
            Int64,
            Int64,
            ComptimeInt[
                Self.page_size
                * Self.kv_params.num_heads
                * Self.head_dim_granularity
            ],
            ComptimeInt[Self.kv_params.num_heads * Self.head_dim_granularity],
            ComptimeInt[Self.head_dim_granularity],
            ComptimeInt[1],
        ].element_types,
    ]
    comptime scales_tt_type = TileTensor[
        Self.scale_dtype, Self.scales_tt_layout, Self.scales_origin
    ]

    var scales: OptionalReg[Self.scales_tt_type]
    var kv_cache_scales_dynamic_shape: DynamicCoord[.int64, 4]
    var kv_cache_scales_dynamic_strides: DynamicCoord[.int64, 4]
    var blocks: Self.blocks_tt_type
    var cache_lengths: Self.CacheType.cache_lengths_tt_type
    var lookup_table: Self.CacheType.lookup_table_tt_type
    # Distinct LUT for scales pages. Defaults to `lookup_table` (values and
    # scales share one block-id space today); a separate LUT lets a scales
    # page pool have its own lifecycle. See `PagedKVCache.scales_lookup_table`.
    var scales_lookup_table: Self.CacheType.lookup_table_tt_type
    var max_seq_length: UInt32
    var max_cache_length: UInt32
    var kv_cache_dynamic_shape: DynamicCoord[.int64, 4]
    var kv_cache_dynamic_strides: DynamicCoord[.int64, 4]

    def __init__(
        out self,
        blocks: TileTensor[
            Self.dtype, _, Self.blocks_origin, linear_idx_type=_
        ],
        cache_lengths: TileTensor[
            .uint32, _, Self.cache_lengths_origin, linear_idx_type=_
        ],
        lookup_table: TileTensor[
            .uint32, _, Self.lookup_table_origin, linear_idx_type=_
        ],
        max_seq_length: UInt32,
        max_cache_length: UInt32,
        scales: OptionalReg[Self.scales_tt_type] = None,
        # Distinct LUT for scales pages; defaults to `lookup_table`.
        scales_lookup_table: OptionalReg[
            Self.CacheType.lookup_table_tt_type
        ] = None,
        # Distance in elements from one page to the next, or -1 for the packed
        # distance implied by `blocks`.
        page_stride: Int = -1,
        # The same distance for `scales`, which pads independently.
        scales_page_stride: Int = -1,
    ):
        """Constructs the collection from tensors of any layout with its
        shape, such as the graph compiler's `to_tile_tensor()` views."""
        comptime assert not Self.kv_params.is_split() or (
            not Self.kv_params.is_mla
            and Self.kv_params.v_head_size < Self.kv_params.head_size
            and not Self.CacheType.quantization_enabled
        ), "a split KV cache packs an unquantized key and value per row"
        self.blocks = _as_cache_tt[
            Self.blocks_tt_layout, Self.blocks_tt_type.Engine
        ](blocks)
        self.cache_lengths = _as_cache_tt[
            Self.CacheType.cache_lengths_tt_layout,
            Self.CacheType.cache_lengths_tt_type.Engine,
        ](cache_lengths)
        self.lookup_table = _as_cache_tt[
            Self.CacheType.lookup_table_tt_layout,
            Self.CacheType.lookup_table_tt_type.Engine,
        ](lookup_table)
        if case .some(scales_lookup_table) = scales_lookup_table:
            self.scales_lookup_table = scales_lookup_table
        else:
            self.scales_lookup_table = self.lookup_table
        self.max_seq_length = max_seq_length
        self.max_cache_length = max_cache_length
        self.kv_cache_dynamic_shape, self.kv_cache_dynamic_strides = (
            _compute_kv_cache_dynamic_shape_strides[4, [1, 2]](
                self.blocks, page_stride
            )
        )
        if case .some(scales) = scales:
            self.scales = scales
            self.kv_cache_scales_dynamic_shape, self.kv_cache_scales_dynamic_strides = _compute_kv_cache_dynamic_shape_strides[
                4, [1, 2]
            ](
                scales, scales_page_stride
            )
        else:
            self.scales = None
            self.kv_cache_scales_dynamic_shape = DynamicCoord[.int64, 4]()
            self.kv_cache_scales_dynamic_strides = DynamicCoord[.int64, 4]()

    def __init__[
        scales_dtype: DType = Self.scale_dtype
    ](
        out self,
        blocks: TileTensor[
            Self.dtype, _, Self.blocks_origin, linear_idx_type=_
        ],
        cache_lengths: TileTensor[
            .uint32, _, Self.cache_lengths_origin, linear_idx_type=_
        ],
        lookup_table: TileTensor[
            .uint32, _, Self.lookup_table_origin, linear_idx_type=_
        ],
        max_seq_length: UInt32,
        max_cache_length: UInt32,
        scales: TileTensor[
            scales_dtype, _, Self.scales_origin, linear_idx_type=_
        ],
        scales_lookup_table: TileTensor[
            .uint32, _, Self.lookup_table_origin, linear_idx_type=_
        ],
        page_stride: Int = -1,
        scales_page_stride: Int = -1,
    ):
        """Constructs a quantized collection from tensors of any layout with
        its shape. `scales_lookup_table` is `lookup_table` itself when the
        scales share the values' block-id space."""
        # `scales_dtype` is inferred from `scales` and equals
        # `Self.scale_dtype`, which the compiler cannot fold through the
        # derived alias (MOCO-4337), hence the rebind below.
        comptime assert (
            scales_dtype == Self.scale_dtype
        ), "scales element dtype must match the collection's scale_dtype"
        self = Self(
            blocks,
            cache_lengths,
            lookup_table,
            max_seq_length,
            max_cache_length,
            scales=OptionalReg[Self.scales_tt_type](
                rebind[Self.scales_tt_type](
                    _as_cache_tt[
                        Self.scales_tt_layout, Self.scales_tt_type.Engine
                    ](scales)
                )
            ),
            scales_lookup_table=OptionalReg[
                Self.CacheType.lookup_table_tt_type
            ](
                _as_cache_tt[
                    Self.CacheType.lookup_table_tt_layout,
                    Self.CacheType.lookup_table_tt_type.Engine,
                ](scales_lookup_table)
            ),
            page_stride=page_stride,
            scales_page_stride=scales_page_stride,
        )

    @inline(.always)
    def get_key_cache(self, layer_idx: Int) -> Self.CacheType:
        return self._get_cache[0](layer_idx)

    @inline(.always)
    def get_value_cache(self, layer_idx: Int) -> Self.CacheType:
        """Returns the layer's value view.

        A split cache's value shares its key's plane, so this is the key view;
        callers add `kv_params.v_col_base()` to the column.
        """
        comptime assert (
            not Self.kv_params.is_mla
        ), "Cannot call get_value_cache for MLA cache"
        comptime if Self.kv_params.is_split():
            return self._get_cache[0](layer_idx)
        return self._get_cache[1](layer_idx)

    @inline(.always)
    def _get_cache[kv_idx: Int](self, layer_idx: Int) -> Self.CacheType:
        comptime assert (
            kv_idx >= 0 and kv_idx < 2
        ), "Invalid kv_idx for KV cache"

        var kv_layer_coord = dyn_coord[.int64](
            (
                0,
                kv_idx,
                layer_idx,
                0,
                0,
                0,
            )
        )

        var scales_tt: OptionalReg[Self.CacheType.scales_tt_type] = None
        comptime if Self.CacheType.quantization_enabled:
            if case .some(scales) = self.scales:
                var scale_offset = Int(scales.layout(kv_layer_coord))
                scales_tt = _make_cache_tt[
                    Self.CacheType.scale_dtype,
                    Self.CacheType.scales_tt_layout,
                    4,
                    Engine=Self.CacheType.scales_engine,
                ](
                    scales.ptr.unsafe_offset(scale_offset),
                    self.kv_cache_scales_dynamic_shape,
                    self.kv_cache_scales_dynamic_strides,
                )

        var blocks_offset = Int(self.blocks.layout(kv_layer_coord))
        return self.CacheType(
            _make_cache_tt[
                Self.CacheType.dtype,
                Self.CacheType.blocks_tt_layout,
                4,
                Engine=Self.CacheType.blocks_engine,
            ](
                self.blocks.ptr.unsafe_offset(blocks_offset),
                self.kv_cache_dynamic_shape,
                self.kv_cache_dynamic_strides,
            ),
            self.cache_lengths,
            self.lookup_table,
            self.max_seq_length,
            self.max_cache_length,
            scales_tt,
            self.scales_lookup_table,
        )

    def cache_length(self, bs_idx: Int) -> Int:
        return Int(self.cache_lengths.load((bs_idx,)))

    def rows_view(
        self,
        first_row: Int,
        num_rows: Int,
        max_seq_length: UInt32,
        max_cache_length: UInt32,
    ) -> Self:
        """Returns a view of batch rows `[first_row, first_row + num_rows)`.

        The blocks and the scales are shared with `self`, not copied.

        Args:
            first_row: First batch row the view covers.
            num_rows: Number of batch rows the view covers.
            max_seq_length: Max sequence length the view reports.
            max_cache_length: Max cache length the view reports.

        Returns:
            A view of the collection covering the requested rows only.
        """
        # The lookup tables' rows sit at their row stride, so each table is
        # offset and shaped by its own.
        var view = self.copy()
        view.cache_lengths = _as_cache_tt[
            Self.CacheType.cache_lengths_tt_layout,
            Self.CacheType.cache_lengths_tt_type.Engine,
        ](
            TileTensor(
                self.cache_lengths.unsafe_ptr().unsafe_offset(
                    first_row
                    * Int(self.cache_lengths.layout.stride[0]().value())
                ),
                InternalLayout(
                    Coord(Int64(num_rows)),
                    Coord(Int64(self.cache_lengths.layout.stride[0]().value())),
                ),
            )
        )
        view.lookup_table = _as_cache_tt[
            Self.CacheType.lookup_table_tt_layout,
            Self.CacheType.lookup_table_tt_type.Engine,
        ](
            TileTensor(
                self.lookup_table.unsafe_ptr().unsafe_offset(
                    first_row
                    * Int(self.lookup_table.layout.stride[0]().value())
                ),
                InternalLayout(
                    Coord(Int64(num_rows), Int64(self.lookup_table.dim[1]())),
                    Coord(
                        Int64(self.lookup_table.layout.stride[0]().value()),
                        Idx[1],
                    ),
                ),
            )
        )
        # The scales table may be the values table or a distinct one with
        # its own width and stride, so it is offset by its own stride.
        view.scales_lookup_table = _as_cache_tt[
            Self.CacheType.lookup_table_tt_layout,
            Self.CacheType.lookup_table_tt_type.Engine,
        ](
            TileTensor(
                self.scales_lookup_table.unsafe_ptr().unsafe_offset(
                    first_row
                    * Int(self.scales_lookup_table.layout.stride[0]().value())
                ),
                InternalLayout(
                    Coord(
                        Int64(num_rows),
                        Int64(self.scales_lookup_table.dim[1]()),
                    ),
                    Coord(
                        Int64(
                            self.scales_lookup_table.layout.stride[0]().value()
                        ),
                        Idx[1],
                    ),
                ),
            )
        )
        view.max_seq_length = max_seq_length
        view.max_cache_length = max_cache_length
        return view
