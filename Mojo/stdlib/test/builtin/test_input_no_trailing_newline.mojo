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
# RUN: printf 'Hello\ncafé' | %mojo %s

from std.testing import testing, TestSuite


def test_input_reads_last_line_without_newline() raises:
    # Regression test for modular/modular#7935: the last line keeps its final
    # character when stdin ends without a newline.
    testing.assert_equal(input(), "Hello")
    testing.assert_equal(input(), "café")
    with testing.assert_raises(contains="EOF"):
        _ = input()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
