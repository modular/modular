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

from max.gpu import thread_idx
from max.gpu.host import DeviceContext
from layout import TileTensor, row_major
from std.testing import assert_equal

comptime rows = 8
comptime cols = 8
comptime size = rows * cols


def copy_kernel[
    in_origin: MutOrigin, out_origin: MutOrigin
](
    in_ptr: MutPointer[Scalar[DType.bool], in_origin],
    out_ptr: MutPointer[Scalar[DType.bool], out_origin],
):
    var input = TileTensor(in_ptr, row_major[rows, cols]())
    var output = TileTensor(out_ptr, row_major[rows, cols]())
    var row = thread_idx.y
    var col = thread_idx.x
    if row < rows and col < cols:
        output[row, col] = input[row, col]


def expected(i: Int) -> Scalar[DType.bool]:
    return i % 3 == 0


def test_copy_bool_tile_tensor(ctx: DeviceContext) raises:
    var host = List[Scalar[DType.bool]](length=size, fill_with=expected)
    var input_buffer = ctx.enqueue_create_buffer[DType.bool](size)
    var output_buffer = ctx.enqueue_create_buffer[DType.bool](size)
    ctx.enqueue_copy(input_buffer, host)
    output_buffer.enqueue_fill(True)

    with output_buffer.map_to_host() as filled:
        for i in range(size):
            assert_equal(filled[i], True, msg=String("fill index ", i))

    ctx.enqueue_function[
        copy_kernel[
            in_origin=origin_of(input_buffer),
            out_origin=origin_of(output_buffer),
        ]
    ](
        input_buffer,
        output_buffer,
        grid_dim=1,
        block_dim=(cols, rows),
    )
    ctx.synchronize()

    with output_buffer.map_to_host() as out:
        for i in range(size):
            assert_equal(out[i], expected(i), msg=String("index ", i))


def main() raises:
    with DeviceContext() as ctx:
        test_copy_bool_tile_tensor(ctx)
