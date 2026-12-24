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

from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from layout import Coord, Idx, RowMajorLayout, TileTensor, row_major
from layout.layout import Layout
from nn.kv_cache import (
    generic_get_paged_cache,
    generic_get_paged_cache_with_scales,
)
from std.testing import assert_equal
from std.utils.coord import DynamicCoord
from std.utils.index import IndexList


def _view[
    dtype: DType, rank: Int, origin: MutOrigin
](ptr: MutPointer[Scalar[dtype], origin], shape: IndexList[rank]) -> TileTensor[
    dtype,
    RowMajorLayout[*DynamicCoord[.int64, rank].Ts],
    origin,
]:
    var coord = DynamicCoord[.int64, rank]()
    comptime for i in range(rank):
        coord[i] = rebind[coord.Ts[i]](Int64(shape[i]))
    return TileTensor(ptr, row_major(coord))


def _check[
    is_mla: Bool, padded: Bool, scaled: Bool, separate_lut: Bool
](
    # `scales` must not alias the collection's storage: pass a copy taken
    # before the collection borrows it.
    collection: PagedKVCacheCollection[DType.float32, ...],
    scales: List[Float32],
) raises -> List[Float32]:
    comptime kv_dim = 1 if is_mla else 2
    comptime value_page = kv_dim * 2 * 2 * 4 + (8 if padded else 0)
    comptime scale_page = kv_dim * 2 * 2 + (4 if padded else 0)
    assert_equal(collection.max_seq_length, UInt32(3))
    assert_equal(collection.max_cache_length, UInt32(4))
    var expected = List(length=4 * value_page, fill=Float32(-77))
    for layer in range(2):
        var key = collection.get_key_cache(layer)
        assert_equal(key.cache_length(0), 1)
        for tok in range(4):
            var physical_page = 2 if tok < 2 else 0
            for d in range(4):
                var value = Float32(1 + layer * 100 + tok * 4 + d)
                key.block_paged_ptr[1](0, tok, 0, d)[] = value
                var offset = (
                    physical_page * value_page + layer * 8 + (tok % 2) * 4 + d
                )
                expected[offset] = value
                comptime if not is_mla:
                    var val_cache = collection.get_value_cache(layer)
                    val_cache.block_paged_ptr[1](0, tok, 0, d)[] = value + 20
                    expected[offset + 16] = value + 20
            comptime if scaled:
                var scale_block = (
                    1 if tok < 2 else 3
                ) if separate_lut else physical_page
                var scale_offset = (
                    scale_block * scale_page + layer * 2 + tok % 2
                )
                assert_equal(
                    Float32(key.load_scale[1](0, 0, tok, 0)),
                    scales[scale_offset],
                )
                comptime if not is_mla:
                    var val_cache = collection.get_value_cache(layer)
                    assert_equal(
                        Float32(val_cache.load_scale[1](0, 0, tok, 0)),
                        scales[scale_offset + 4],
                    )
    return expected^


def _run[
    is_mla: Bool,
    padded: Bool,
    scaled: Bool,
    separate_lut: Bool,
    graph_wrapper: Bool = False,
]() raises:
    comptime params = KVCacheStaticParams(
        num_heads=1, head_size=4, is_mla=is_mla
    )
    comptime kv_dim = 1 if is_mla else 2
    comptime value_page = kv_dim * 16 + (8 if padded else 0)
    comptime scale_page = kv_dim * 4 + (4 if padded else 0)
    var values = List(length=4 * value_page, fill=Float32(-77))
    var scales = List(length=4 * scale_page, fill=Float32(-55))
    for page in range(4):
        for kv in range(kv_dim):
            for layer in range(2):
                for tok in range(2):
                    scales[
                        page * scale_page + kv * 4 + layer * 2 + tok
                    ] = Float32(
                        1000 + page * 100 + kv * 20 + layer * 10 + tok * 2
                    )
    var lens: List[UInt32] = [1]
    # The values' and scales' lookup tables are views into one buffer: the
    # collection's type carries a single lookup-table origin.
    var luts: List[UInt32] = [2, 0, 1, 3]
    var prompt: List[UInt32] = [3]
    var maximum: List[UInt32] = [4]
    var page_stride: List[Int64] = [Int64(value_page if padded else -1)]
    var scales_page_stride: List[Int64] = [Int64(scale_page if padded else -1)]
    var blocks = _view[.float32, 6](
        values.unsafe_ptr(),
        IndexList[6](4, kv_dim, 2, 2, 1, 4),
    )
    var lengths = _view[.uint32, 1](lens.unsafe_ptr(), IndexList[1](1)).as_imm()
    var table = _view[.uint32, 2](
        luts.unsafe_ptr(), IndexList[2](1, 2)
    ).as_imm()
    var max_prompt = _view[.uint32, 1](
        prompt.unsafe_ptr(), IndexList[1](1)
    ).as_imm()
    var max_cache = _view[.uint32, 1](
        maximum.unsafe_ptr(), IndexList[1](1)
    ).as_imm()
    var value_stride = _view[.int64, 1](
        page_stride.unsafe_ptr(), IndexList[1](1)
    ).as_imm()
    var expected: List[Float32]
    comptime if scaled:
        var scales_snapshot = List(copy=scales)
        var scale_blocks = _view[.float32, 6](
            scales.unsafe_ptr(),
            IndexList[6](4, kv_dim, 2, 2, 1, 1),
        )
        var scale_stride = _view[.int64, 1](
            scales_page_stride.unsafe_ptr(),
            IndexList[1](1),
        ).as_imm()
        var scale_table = _view[.uint32, 2](
            luts.unsafe_ptr().unsafe_offset(2), IndexList[2](1, 2)
        ).as_imm()
        # The scales resolve their pages through `table` itself while they
        # share the values' block-id space, and through their own LUT when
        # paged independently.
        var scales_table = scale_table if separate_lut else table
        var collection = generic_get_paged_cache_with_scales[
            .float32, .float32, params, 2, 4
        ](
            blocks,
            value_stride,
            lengths,
            table,
            max_prompt,
            max_cache,
            scale_blocks,
            scale_stride,
            scales_table,
        )
        expected = _check[is_mla, padded, scaled, separate_lut](
            collection, scales_snapshot
        )
    elif graph_wrapper:
        # Graph cache views historically use packed logical shapes even when
        # runtime metadata carries a different physical page pitch.
        var graph_blocks = TileTensor(
            values.unsafe_ptr(),
            Layout(
                Coord(Idx[4], Idx[kv_dim], Idx[2], Idx[2], Idx[1], Idx[4]),
                Coord(value_page, 16, 8, 4, 4, 1),
            ),
        )
        var graph_stride = TileTensor(
            page_stride.unsafe_ptr(),
            row_major[1](),
        )
        var graph_lengths = TileTensor(
            lens.unsafe_ptr(),
            row_major[1](),
        )
        var graph_lookup = TileTensor(
            luts.unsafe_ptr(),
            row_major[1, 2](),
        )
        var graph_prompt = TileTensor(
            prompt.unsafe_ptr(),
            row_major[1](),
        )
        var graph_maximum = TileTensor(
            maximum.unsafe_ptr(),
            row_major[1](),
        )
        var collection = generic_get_paged_cache(
            graph_blocks,
            graph_stride.as_imm(),
            graph_lengths.as_imm(),
            graph_lookup.as_imm(),
            graph_prompt.as_imm(),
            graph_maximum.as_imm(),
        )
        expected = _check[is_mla, padded, scaled, separate_lut](
            collection, scales
        )
    else:
        var collection = generic_get_paged_cache[.float32, params, 2](
            blocks,
            value_stride,
            lengths,
            table,
            max_prompt,
            max_cache,
        )
        expected = _check[is_mla, padded, scaled, separate_lut](
            collection, scales
        )

    # Checks every K/V region, unused page, and physical page padding.
    for i in range(len(values)):
        assert_equal(values[i], expected[i])


def main() raises:
    comptime for mla in range(2):
        comptime for padded in range(2):
            _run[Bool(mla), Bool(padded), False, False]()
            _run[Bool(mla), Bool(padded), False, False, True]()
            _run[Bool(mla), Bool(padded), True, False]()
            _run[Bool(mla), Bool(padded), True, True]()
