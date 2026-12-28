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
"""Pins the view `mogg.tensor.create.static_slice` builds.

The primitive computes the view's offset and strides from its static starts
and steps and the runtime shape of its input, and takes the view's shape from
its caller. Every case slices a row-major `[4, 6]` buffer whose elements hold
their own linear index, so the element at the view's pointer is the view's
offset.
"""

from builtin_primitives.primitives import mogg_tensor_create_static_slice
from layout import Coord, Idx, TileTensor, coord_to_index_list, row_major

from std.testing import TestSuite, assert_equal
from std.utils.index import IndexList

comptime UNIT_STEPS = Coord(Idx[1], Idx[1])


def test_negative_start_counts_from_the_end() raises:
    """`x[:, -2:]`."""
    var data = Array[Float32, 24](fill_with=lambda i: Float32(i))
    var input = TileTensor(data, row_major[4, 6]())
    comptime shape = Coord(Idx[4], Idx[2])
    comptime starts = Coord(Idx[0], Idx[-2])

    var view = mogg_tensor_create_static_slice[
        output_static_shape=shape,
        static_starts=starts,
        static_steps=UNIT_STEPS,
    ](input, Coord(IndexList[2](4, 2)))

    var view_shape = coord_to_index_list(view.layout.shape_coord())
    var strides = coord_to_index_list(view.layout.stride_coord())
    assert_equal(view.unsafe_ptr()[], Float32(4))
    assert_equal(Int(view_shape[0]), 4)
    assert_equal(Int(view_shape[1]), 2)
    assert_equal(Int(strides[0]), 6)
    assert_equal(Int(strides[1]), 1)
    # The view's last element is x[3, 5].
    assert_equal(view.unsafe_ptr().unsafe_offset(3 * 6 + 1)[], Float32(23))
    # The view's origin is untracked, so the buffer must outlive the reads.
    _ = data^


def test_negative_start_reads_the_runtime_dim() raises:
    """`x[:, -2:]` when the input's shape is known only at runtime."""
    var data = Array[Float32, 24](fill_with=lambda i: Float32(i))
    var input = TileTensor(data, row_major(Coord(IndexList[2](4, 6))))
    comptime shape = Coord(Idx[4], Idx[2])
    comptime starts = Coord(Idx[0], Idx[-2])

    var view = mogg_tensor_create_static_slice[
        output_static_shape=shape,
        static_starts=starts,
        static_steps=UNIT_STEPS,
    ](input, Coord(IndexList[2](4, 2)))

    var strides = coord_to_index_list(view.layout.stride_coord())
    assert_equal(view.unsafe_ptr()[], Float32(4))
    assert_equal(Int(strides[0]), 6)
    assert_equal(Int(strides[1]), 1)
    # The view's origin is untracked, so the buffer must outlive the reads.
    _ = data^


def test_step_scales_the_stride() raises:
    """`x[1:3, ::2]`."""
    var data = Array[Float32, 24](fill_with=lambda i: Float32(i))
    var input = TileTensor(data, row_major[4, 6]())
    comptime shape = Coord(Idx[2], Idx[3])
    comptime starts = Coord(Idx[1], Idx[0])
    comptime steps = Coord(Idx[1], Idx[2])

    var view = mogg_tensor_create_static_slice[
        output_static_shape=shape,
        static_starts=starts,
        static_steps=steps,
    ](input, Coord(IndexList[2](2, 3)))

    var view_shape = coord_to_index_list(view.layout.shape_coord())
    var strides = coord_to_index_list(view.layout.stride_coord())
    assert_equal(view.unsafe_ptr()[], Float32(6))
    assert_equal(Int(view_shape[0]), 2)
    assert_equal(Int(view_shape[1]), 3)
    assert_equal(Int(strides[0]), 6)
    assert_equal(Int(strides[1]), 2)
    # The view's last element is x[2, 4].
    assert_equal(view.unsafe_ptr().unsafe_offset(1 * 6 + 2 * 2)[], Float32(16))
    # The view's origin is untracked, so the buffer must outlive the reads.
    _ = data^


def test_negative_step_starts_at_the_last_element() raises:
    """`x[:, ::-1]`."""
    var data = Array[Float32, 24](fill_with=lambda i: Float32(i))
    var input = TileTensor(data, row_major[4, 6]())
    comptime shape = Coord(Idx[4], Idx[6])
    comptime starts = Coord(Idx[0], Idx[-1])
    comptime steps = Coord(Idx[1], Idx[-1])

    var view = mogg_tensor_create_static_slice[
        output_static_shape=shape,
        static_starts=starts,
        static_steps=steps,
    ](input, Coord(IndexList[2](4, 6)))

    var strides = coord_to_index_list(view.layout.stride_coord())
    assert_equal(view.unsafe_ptr()[], Float32(5))
    assert_equal(Int(strides[0]), 6)
    assert_equal(Int(strides[1]), -1)
    # The view's last element is x[3, 0].
    assert_equal(view.unsafe_ptr().unsafe_offset(3 * 6 - 5)[], Float32(18))
    # The view's origin is untracked, so the buffer must outlive the reads.
    _ = data^


def test_start_before_the_dim_clamps_to_its_first_element() raises:
    """`x[:, -9:]` reads the whole dim."""
    var data = Array[Float32, 24](fill_with=lambda i: Float32(i))
    var input = TileTensor(data, row_major[4, 6]())
    comptime shape = Coord(Idx[4], Idx[6])
    comptime starts = Coord(Idx[0], Idx[-9])

    var view = mogg_tensor_create_static_slice[
        output_static_shape=shape,
        static_starts=starts,
        static_steps=UNIT_STEPS,
    ](input, Coord(IndexList[2](4, 6)))

    assert_equal(view.unsafe_ptr()[], Float32(0))
    # The view's origin is untracked, so the buffer must outlive the reads.
    _ = data^


def test_start_past_the_dim_clamps_to_its_size() raises:
    """`x[:, 9:]` is empty and starts one row in."""
    var data = Array[Float32, 24](fill_with=lambda i: Float32(i))
    var input = TileTensor(data, row_major[4, 6]())
    comptime shape = Coord(Idx[4], Idx[0])
    comptime starts = Coord(Idx[0], Idx[9])

    var view = mogg_tensor_create_static_slice[
        output_static_shape=shape,
        static_starts=starts,
        static_steps=UNIT_STEPS,
    ](input, Coord(IndexList[2](4, 0)))

    var view_shape = coord_to_index_list(view.layout.shape_coord())
    assert_equal(view.unsafe_ptr()[], Float32(6))
    assert_equal(Int(view_shape[1]), 0)
    # The view's origin is untracked, so the buffer must outlive the reads.
    _ = data^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
