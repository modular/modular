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

from std.sys import size_of
from std.testing import TestSuite, assert_equal

from structured_kernels.tile_types import (
    SMemTileArray,
    SMemTileArray2D,
    SMemTileArray2DRowMajor,
    internal_k_major,
)

# The arrays only do pointer arithmetic here, so a fake shared-memory address
# is enough to check offsets on the host.
comptime _BASE_ADDRESS = 4096


def _smem_ptr[
    dtype: DType
]() -> MutPointer[
    Scalar[dtype], MutUnsafeUntrackedOrigin, address_space=.shared
]:
    return {unsafe_from_address = _BASE_ADDRESS}


def test_smem_tile_array_2d_slice_keeps_swizzle_and_alignment() raises:
    comptime Array = SMemTileArray2D[.bfloat16, 64, 64, 4, 64, 256]
    var array = Array(_smem_ptr[.bfloat16]())
    # The declared type fails to compile if `slice` drops either parameter.
    var sliced: SMemTileArray2D[.bfloat16, 64, 64, 2, 64, 256] = array.slice[2](
        1
    )
    assert_equal(
        Int(sliced.ptr),
        _BASE_ADDRESS + Array.tile_size * size_of[DType.bfloat16](),
    )


def test_smem_tile_array_2d_spaces_tiles_by_dims() raises:
    # `internal_k_major` covers only 8 of the 12 rows, but tiles must still
    # be `dim0 * dim1` elements apart.
    comptime Array = SMemTileArray2D[.bfloat16, 12, 64, 4]
    comptime tile_bytes = 12 * 64 * size_of[DType.bfloat16]()
    assert_equal(Array.tile_size, 12 * 64)
    assert_equal(Array.storage_size, 4 * tile_bytes)
    var array = Array(_smem_ptr[.bfloat16]())
    assert_equal(Int(array[3].unsafe_ptr()), _BASE_ADDRESS + 3 * tile_bytes)
    assert_equal(
        Int(array.slice[2](2)[1].unsafe_ptr()), _BASE_ADDRESS + 3 * tile_bytes
    )


def test_smem_tile_array_spaces_tiles_by_layout_size() raises:
    comptime layout = internal_k_major[.bfloat16, 64, 64, 128]
    comptime Array = SMemTileArray[
        .bfloat16, layout.shape_types, layout.stride_types, 4
    ]
    comptime tile_bytes = 64 * 64 * size_of[DType.bfloat16]()
    assert_equal(Array.tile_size, 64 * 64)
    var array = Array(_smem_ptr[.bfloat16]())
    assert_equal(Int(array[2].unsafe_ptr()), _BASE_ADDRESS + 2 * tile_bytes)
    assert_equal(
        Int(array.slice[2](1)[1].unsafe_ptr()), _BASE_ADDRESS + 2 * tile_bytes
    )


def test_smem_tile_array_2d_row_major_spaces_tiles_by_dims() raises:
    comptime Array = SMemTileArray2DRowMajor[.float32, 1, 64, 4]
    comptime tile_bytes = 64 * size_of[DType.float32]()
    var array = Array(_smem_ptr[.float32]())
    assert_equal(Int(array[3].unsafe_ptr()), _BASE_ADDRESS + 3 * tile_bytes)
    assert_equal(
        Int(array.slice[2](1)[1].unsafe_ptr()), _BASE_ADDRESS + 2 * tile_bytes
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
