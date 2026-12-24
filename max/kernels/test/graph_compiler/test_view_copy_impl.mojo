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
"""Checks that `view_copy_impl` copies a strided view into a dense tensor."""

from builtin_primitives.primitives import (
    _dynamic_tile,
    mogg_tensor_create_transpose,
    mogg_tensor_init,
    view_copy_impl,
)
from layout import Coord, Idx, row_major
from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_equal
from std.utils import IndexList


def test_copies_transposed_view() raises:
    var src = List[Float32](
        length=12, fill_with=lambda (i: Int) -> Float32: Float32(i)
    )
    var dst = List[Float32](length=12, fill=-1)
    var input = mogg_tensor_init[DType.float32](
        _dynamic_tile(
            src.unsafe_ptr().unsafe_bitcast[Int8](), IndexList[1](48)
        ),
        row_major(Coord(Idx[3], Idx[4])),
    )
    var output = mogg_tensor_init[DType.float32](
        _dynamic_tile(
            dst.unsafe_ptr().unsafe_bitcast[Int8](), IndexList[1](48)
        ),
        row_major(Coord(Idx[4], Idx[3])),
    )
    comptime output_shape = Coord(Idx[4], Idx[3])
    comptime permutations = Coord(Idx[1], Idx[0])
    var view = mogg_tensor_create_transpose[
        output_static_shape=output_shape, static_permutations=permutations
    ](input)

    with DeviceContext.CPU(api="cpu") as ctx:
        view_copy_impl[z_alignment=4, x_alignment=4](output, view, ctx)

    for i in range(4):
        for j in range(3):
            assert_equal(dst[i * 3 + j], src[j * 4 + i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
