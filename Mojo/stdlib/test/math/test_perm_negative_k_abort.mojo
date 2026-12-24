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

from std.math import perm
from std.testing import _assert_aborts, TestSuite


def test_perm_negative_k_aborts() raises:
    # -1 is an ordinary negative k, not a sentinel for an omitted k.
    var k = -1

    def trigger() raises {k} -> None:
        _ = perm(5, k)

    _assert_aborts(trigger, contains="k must be between 0 and n")


def test_perm_negative_k_keyword_aborts() raises:
    var k = -1

    def trigger() raises {k} -> None:
        _ = perm(5, k=k)

    _assert_aborts(trigger, contains="k must be between 0 and n")


def test_perm_k_greater_than_n_aborts() raises:
    var k = 6

    def trigger() raises {k} -> None:
        _ = perm(5, k)

    _assert_aborts(trigger, contains="k must be between 0 and n")


def test_perm_negative_n_aborts() raises:
    var n = -1

    def trigger() raises {n} -> None:
        _ = perm(n)

    _assert_aborts(trigger, contains="n must be non-negative")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
