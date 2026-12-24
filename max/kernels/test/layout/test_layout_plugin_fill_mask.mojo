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
"""Tests the default `fill_mask` of `LayoutPluginHooks`."""

from layout import DefaultLayoutPlugin, TileTensor, row_major
from std.testing import TestSuite, assert_equal
from std.utils.numerics import nan

comptime _Mask = Scalar[DefaultLayoutPlugin.MaskDType[DType.float32]]


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()


def test_default_mask_dtype_is_bool() raises:
    assert_equal(DefaultLayoutPlugin.MaskDType[DType.float32], DType.bool)
    assert_equal(DefaultLayoutPlugin.MaskDType[DType.int32], DType.bool)


def test_default_fill_mask_float() raises:
    """A float element is in the mask when it is not zero. NaN is not zero."""
    comptime layout = row_major[2, 2]()
    var values: Array[Float32, 4] = [0.0, 1.0, -2.0, nan[DType.float32]()]
    var mask = Array[_Mask, 4](fill_with=lambda i: _Mask(True))
    var dst = TileTensor(mask, layout)

    DefaultLayoutPlugin.fill_mask[DType.float32](
        dst, TileTensor(values, layout)
    )

    assert_equal(dst.load[width=1]((0, 0)), _Mask(False))
    assert_equal(dst.load[width=1]((0, 1)), _Mask(True))
    assert_equal(dst.load[width=1]((1, 0)), _Mask(True))
    assert_equal(dst.load[width=1]((1, 1)), _Mask(True))


def test_default_fill_mask_int() raises:
    """An integer element is in the mask when it is not zero."""
    comptime layout = row_major[2, 2]()
    var values: Array[Int32, 4] = [0, 3, -1, 0]
    var mask = Array[_Mask, 4](fill_with=lambda i: _Mask(True))
    var dst = TileTensor(mask, layout)

    DefaultLayoutPlugin.fill_mask[DType.int32](dst, TileTensor(values, layout))

    assert_equal(dst.load[width=1]((0, 0)), _Mask(False))
    assert_equal(dst.load[width=1]((0, 1)), _Mask(True))
    assert_equal(dst.load[width=1]((1, 0)), _Mask(True))
    assert_equal(dst.load[width=1]((1, 1)), _Mask(False))
