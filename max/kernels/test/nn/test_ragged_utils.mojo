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

from layout import TileTensor, row_major
from max.gpu.host import DeviceContext
from nn._ragged_utils import get_batch_from_row_offsets, merge_ragged_tensors
from std.testing import assert_equal


def test_get_batch_from_row_offsets() raises:
    comptime batch_size = 9
    var storage = Array[UInt32, batch_size + 1](
        fill_with=lambda (i: Int) -> UInt32: UInt32(i * 100)
    )
    var prefix_sums = TileTensor(storage, row_major[batch_size + 1]())

    assert_equal(
        get_batch_from_row_offsets(prefix_sums, 100),
        1,
    )
    assert_equal(
        get_batch_from_row_offsets(prefix_sums, 0),
        0,
    )
    assert_equal(
        get_batch_from_row_offsets(prefix_sums, 899),
        8,
    )
    assert_equal(
        get_batch_from_row_offsets(prefix_sums, 555),
        5,
    )


def test_merge_ragged_tensors_padded_tail() raises:
    comptime dtype = DType.int32

    # One prompt row per batch.
    var a_stack = Array[Scalar[dtype], 4](fill=0)
    for i in range(4):
        a_stack[i] = Scalar[dtype](10 + i)
    var a = TileTensor(a_stack, row_major[4]())

    var a_offsets_stack = Array[UInt32, 5](fill=0)
    for i in range(5):
        a_offsets_stack[i] = UInt32(i)
    var a_offsets = TileTensor(a_offsets_stack, row_major[5]())

    # Eight draft slots, two live; the caller pads the rest.
    var b_stack = Array[Scalar[dtype], 8](fill=0)
    for i in range(8):
        b_stack[i] = Scalar[dtype](40 + i)
    var b = TileTensor(b_stack, row_major[8]())

    # Both live draft rows belong to batch zero; later batches have none.
    var b_offsets_stack = Array[UInt32, 5](fill=0)
    for i in range(5):
        b_offsets_stack[i] = UInt32(0 if i == 0 else 2)
    var b_offsets = TileTensor(b_offsets_stack, row_major[5]())

    var c_stack = Array[Scalar[dtype], 12](fill=0)
    var c = TileTensor(c_stack, row_major[12]())

    var c_offsets_stack = Array[UInt32, 5](fill=0)
    var c_offsets = TileTensor(c_offsets_stack, row_major[5]())

    merge_ragged_tensors[rank=1, padded_b=True](
        c, c_offsets, a, a_offsets, b, b_offsets, DeviceContext.cpu()
    )

    # Each batch holds its prompt row, then its live draft rows; the tail
    # copies after the last live row.
    var expected_c_stack = Array[Scalar[dtype], 12](fill=0)
    expected_c_stack[0] = Scalar[dtype](10)
    expected_c_stack[1] = Scalar[dtype](40)
    expected_c_stack[2] = Scalar[dtype](41)
    expected_c_stack[3] = Scalar[dtype](11)
    expected_c_stack[4] = Scalar[dtype](12)
    expected_c_stack[5] = Scalar[dtype](13)
    expected_c_stack[6] = Scalar[dtype](42)
    expected_c_stack[7] = Scalar[dtype](43)
    expected_c_stack[8] = Scalar[dtype](44)
    expected_c_stack[9] = Scalar[dtype](45)
    expected_c_stack[10] = Scalar[dtype](46)
    expected_c_stack[11] = Scalar[dtype](47)
    for i in range(12):
        assert_equal(c_stack[i], expected_c_stack[i])

    # Offsets stop at the live total; the padded tail stays outside every
    # batch.
    var expected_c_offsets_stack = Array[UInt32, 5](fill=0)
    expected_c_offsets_stack[0] = UInt32(0)
    expected_c_offsets_stack[1] = UInt32(3)
    expected_c_offsets_stack[2] = UInt32(4)
    expected_c_offsets_stack[3] = UInt32(5)
    expected_c_offsets_stack[4] = UInt32(6)
    for i in range(5):
        assert_equal(c_offsets_stack[i], expected_c_offsets_stack[i])


def test_merge_ragged_tensors_padding_after_live_last_batch() raises:
    comptime dtype = DType.int32

    # One prompt row per batch.
    var a_stack = Array[Scalar[dtype], 2](fill=0)
    for i in range(2):
        a_stack[i] = Scalar[dtype](10 + i)
    var a = TileTensor(a_stack, row_major[2]())

    var a_offsets_stack = Array[UInt32, 3](fill=0)
    for i in range(3):
        a_offsets_stack[i] = UInt32(i)
    var a_offsets = TileTensor(a_offsets_stack, row_major[3]())

    # Six draft slots; the caller pads the three past the live total.
    var b_stack = Array[Scalar[dtype], 6](fill=0)
    for i in range(6):
        b_stack[i] = Scalar[dtype](40 + i)
    var b = TileTensor(b_stack, row_major[6]())

    # Batch zero holds one live draft, the last batch two; the padding
    # rows follow the last batch's live drafts.
    var b_offsets_stack = Array[UInt32, 3](fill=0)
    b_offsets_stack[0] = UInt32(0)
    b_offsets_stack[1] = UInt32(1)
    b_offsets_stack[2] = UInt32(3)
    var b_offsets = TileTensor(b_offsets_stack, row_major[3]())

    var c_stack = Array[Scalar[dtype], 8](fill=0)
    var c = TileTensor(c_stack, row_major[8]())

    var c_offsets_stack = Array[UInt32, 3](fill=0)
    var c_offsets = TileTensor(c_offsets_stack, row_major[3]())

    merge_ragged_tensors[rank=1, padded_b=True](
        c, c_offsets, a, a_offsets, b, b_offsets, DeviceContext.cpu()
    )

    # The last batch holds its prompt row, its two live drafts, then the
    # padding rows copy after them.
    var expected_c_stack = Array[Scalar[dtype], 8](fill=0)
    expected_c_stack[0] = Scalar[dtype](10)
    expected_c_stack[1] = Scalar[dtype](40)
    expected_c_stack[2] = Scalar[dtype](11)
    expected_c_stack[3] = Scalar[dtype](41)
    expected_c_stack[4] = Scalar[dtype](42)
    expected_c_stack[5] = Scalar[dtype](43)
    expected_c_stack[6] = Scalar[dtype](44)
    expected_c_stack[7] = Scalar[dtype](45)
    for i in range(8):
        assert_equal(c_stack[i], expected_c_stack[i])

    # The trailing offset stops at the live total, past neither the last
    # batch's drafts nor the padding.
    var expected_c_offsets_stack = Array[UInt32, 3](fill=0)
    expected_c_offsets_stack[0] = UInt32(0)
    expected_c_offsets_stack[1] = UInt32(2)
    expected_c_offsets_stack[2] = UInt32(5)
    for i in range(3):
        assert_equal(c_offsets_stack[i], expected_c_offsets_stack[i])


def main() raises:
    test_get_batch_from_row_offsets()
    test_merge_ragged_tensors_padding_after_live_last_batch()
    test_merge_ragged_tensors_padded_tail()
