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

from layout import (
    Coord,
    coord,
    Idx,
    TileTensor,
    row_major,
)
from layout.layout import Layout
from layout.tensor_engine import DevicePointerEngine
from layout.tile_tensor import NullableTileTensor
from std.sys import size_of
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)
from std.utils._nicheable import UnsafeNicheable


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()


def test_cast_from_mutable_tile_tensor() raises:
    """Cast from a mutable TileTensor gives a non-null ptr."""
    var data = Array[Float32, 6](fill={})
    var tile = TileTensor(data, row_major[2, 3]())
    var nullable = NullableTileTensor(tile)
    assert_true(Bool(nullable.ptr))


def test_ptr_none_without_storage() raises:
    """Ptr is None for a tile that carries a layout but no backing memory."""
    var data = Array[Float32, 6](fill={})
    var tile = TileTensor(data, row_major[2, 3]())
    var nullable = NullableTileTensor(tile)
    assert_true(Bool(nullable.ptr))
    assert_false(Bool(type_of(nullable)(None, nullable.layout).ptr))


def test_value_preserves_element_size() raises:
    """Value() keeps the engine, so a vectorized tile stays vectorized."""
    var data = Array[Float32, 16](fill={})
    var tile = TileTensor(data, row_major[4, 4]()).vectorize[1, 4]()
    var restored = NullableTileTensor(tile).value()
    assert_equal(type_of(restored).element_size, 4)
    assert_equal(restored.dim[0](), 4)
    assert_equal(restored.dim[1](), 1)


def test_dim_comptime() raises:
    """Dim[i]() returns the correct shape for each dimension."""
    var data = Array[Int32, 12](fill={})
    var nullable = NullableTileTensor(TileTensor(data, row_major[3, 4]()))
    assert_equal(nullable.dim[0](), 3)
    assert_equal(nullable.dim[1](), 4)


def test_num_elements_nested_layout() raises:
    """Num_elements() counts every leaf of a nested layout."""
    var data = Array[Int32, 1024](fill={})
    var nullable = NullableTileTensor(
        TileTensor(
            data,
            Layout(
                Coord(coord[2, 16], Idx[32]),
                Coord(coord[1, 64], Idx[2]),
            ),
        )
    )
    assert_equal(nullable.num_elements(), 1024)


def test_dim_runtime() raises:
    """Dim(i) with a runtime index returns the same values as dim[i]()."""
    var data = Array[Int32, 20](fill={})
    var nullable = NullableTileTensor(TileTensor(data, row_major[4, 5]()))
    assert_equal(nullable.dim(0), nullable.dim[0]())
    assert_equal(nullable.dim(1), nullable.dim[1]())


def test_dim_3d() raises:
    """Dim queries work on a 3D tensor."""
    var data = Array[Float32, 24](fill={})
    var nullable = NullableTileTensor(TileTensor(data, row_major[2, 3, 4]()))
    assert_equal(nullable.dim[0](), 2)
    assert_equal(nullable.dim[1](), 3)
    assert_equal(nullable.dim[2](), 4)


def test_value_returns_working_tile_tensor() raises:
    """Value() unwraps the pointer and allows element access."""
    var data = Array[Int32, 6](fill_with=lambda i: Int32(i * 10))

    var tile = TileTensor(data, row_major[2, 3]())
    var nullable = NullableTileTensor(tile)

    var unwrapped = nullable.value()
    assert_equal(unwrapped[Idx[0], Idx[0]], 0)
    assert_equal(unwrapped[Idx[0], Idx[1]], 10)
    assert_equal(unwrapped[Idx[1], Idx[2]], 50)


def test_value_shares_memory_with_original() raises:
    """Value() returns a view — writes go to the same backing array."""
    var data = Array[Int32, 4](fill=0)
    var tile = TileTensor(data, row_major[2, 2]())
    var nullable = NullableTileTensor(tile)

    nullable.value()[Coord(Idx[0], Idx[1])] = 99
    assert_equal(tile[Idx[0], Idx[1]], 99)


def test_layout_field_accessible() raises:
    """Layout field is accessible and holds the correct shape/stride info."""
    var data = Array[Float32, 6](fill={})
    var tile = TileTensor(data, row_major[2, 3]())
    var nullable = NullableTileTensor(tile)

    # Shape and stride can be read from the layout field directly
    assert_equal(nullable.layout.shape[0]().value(), 2)
    assert_equal(nullable.layout.shape[1]().value(), 3)
    assert_equal(nullable.layout.stride[0]().value(), 3)
    assert_equal(nullable.layout.stride[1]().value(), 1)


def test_optional_tile_tensor_uses_pointer_niche() raises:
    """A `DefaultEngine` tensor stores `None` in its pointer's null niche."""
    comptime T = TileTensor[
        DType.float32, type_of(row_major[2, 3]()), MutUnsafeUntrackedOrigin
    ]
    assert_true(conforms_to(T, UnsafeNicheable))
    assert_equal(size_of[Optional[T]](), size_of[T]())


def test_optional_tile_tensor_round_trip() raises:
    """An `Optional` tensor reads through to the same memory as the tensor."""
    var data = Array[Int32, 6](fill_with=lambda i: Int32(i))
    var some = Optional(TileTensor(data, row_major[2, 3]()))
    var none: Optional[type_of(TileTensor(data, row_major[2, 3]()))] = None
    assert_false(Bool(none))
    guard case .some(tile) = some else:
        raise Error("expected a tensor")
    assert_equal(tile[Idx[1], Idx[2]], 5)


def test_device_pointer_engine_is_not_nicheable() raises:
    """An engine whose storage handle has no niche leaves the tensor without
    one."""
    comptime T = TileTensor[
        DType.float32,
        type_of(row_major[2, 3]()),
        MutUnsafeUntrackedOrigin,
        Engine=DevicePointerEngine[],
    ]
    assert_false(conforms_to(T, UnsafeNicheable))


def test_optional_tile_tensor_with_null_storage_is_none() raises:
    """A tensor whose storage pointer is null reads back as `None` from an
    `Optional`, since the null address is the `None` niche."""
    comptime P = MutPointer[Int32, MutUnsafeUntrackedOrigin]
    # `Pointer` refuses address 0 on the host, so take the null bits from an
    # empty `Optional[Pointer]`, as an empty device buffer would hand them out.
    var empty: Optional[P] = None
    var null = Pointer(to=empty).unsafe_bitcast[P]()[]
    var tile = TileTensor(null, row_major[2, 3]())
    assert_false(Bool(Optional(tile)))
