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

from std.builtin.device_passable import DevicePassable
from std.sys import CompilationTarget, align_of
from std.testing import assert_equal, TestSuite

from max.gpu.host._launch_args import (
    _encoded_args_layout,
    _validate_encodable_arguments,
)


def test_slots_are_aligned_for_the_encoded_type() raises:
    comptime Wide = SIMD[.float32, 32]
    comptime assert align_of[Wide]() == 128
    comptime target = CompilationTarget()
    comptime Ts = TypeList.Of[Trait=DevicePassable, Int64, Wide, Int32]()

    var validated = _validate_encodable_arguments[
        target,
        DeclaredArgTypes=TypeList.Of[Trait=AnyType, Int64, Wide, Int32](),
        ActualArgTypes=Ts,
    ]()
    assert_equal(validated[0], 3)
    assert_equal(validated[1][0], 0)
    assert_equal(validated[1][1], 128)
    assert_equal(validated[1][2], 256)

    comptime layout = _encoded_args_layout[target, Ts]()
    assert_equal(layout.size, 260)
    assert_equal(layout.align, 128)


def test_slots_are_at_least_8_byte_aligned() raises:
    comptime target = CompilationTarget()
    comptime Ts = TypeList.Of[Trait=DevicePassable, Int8, Int32]()

    var validated = _validate_encodable_arguments[
        target,
        DeclaredArgTypes=TypeList.Of[Trait=AnyType, Int8, Int32](),
        ActualArgTypes=Ts,
    ]()
    assert_equal(validated[1][0], 0)
    assert_equal(validated[1][1], 8)

    comptime layout = _encoded_args_layout[target, Ts]()
    assert_equal(layout.size, 12)
    assert_equal(layout.align, 8)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
