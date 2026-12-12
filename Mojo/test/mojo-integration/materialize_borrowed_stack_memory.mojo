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

# RUN: %mojo-build -O0 %s -o %t
# RUN: %t
# RUN: %mojo-build -O3 %s -o %t
# RUN: %t

# `D.values()` evaluated at comptime returns an iterator pointing at the
# interpreter temporary `values()` was called on. The materialized iterator
# must keep reading that temporary after the frame that materialized it
# returns, which is every call at -O0 and a non-inlined function at any level.

from std.testing import assert_equal

comptime D: Dict[Int, List[Int]] = {800: [1], 808: [2, 3]}
comptime ValueIter = type_of(materialize[D.values()]())


@no_inline
def value_iter() -> ValueIter:
    return materialize[D.values()]()


@no_inline
def clobber_stack(n: Int) -> Int:
    var v = SIMD[DType.int64, 64](Int64(n))
    return Int(v.reduce_add())


def test_values() raises:
    var total = 0
    var it = materialize[D.values()]()
    for value in it:
        for x in value:
            total += x
    assert_equal(total, 6)


def test_values_returned_from_function() raises:
    var it = value_iter()
    _ = clobber_stack(7)
    var total = 0
    for value in it:
        for x in value:
            total += x
    assert_equal(total, 6)


def test_keys() raises:
    var total = 0
    var it = materialize[D.keys()]()
    for k in it:
        total += k
    assert_equal(total, 1608)


def main() raises:
    test_values()
    test_values_returned_from_function()
    test_keys()
