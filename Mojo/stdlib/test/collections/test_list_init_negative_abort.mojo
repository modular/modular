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
#
# Regression test: `List(length=, fill=)` with a negative `length` used to
# build a list whose `len()` was negative, and the next `append` wrote out of
# bounds. It must now abort instead.
#
# ===----------------------------------------------------------------------=== #

from std.testing import _assert_aborts, TestSuite


def test_list_aborts_on_negative_length() raises:
    def make() raises -> None:
        _ = List[Int](length=-1, fill=0)

    _assert_aborts(
        make, contains="You are calling List.__init__ with a negative length"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
