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

from std.atomic import Atomic
from std.runtime._asyncrt import _Latch, _async_and_then_call

from std.testing import assert_equal, TestSuite


def test_runs_after_chain_completes() raises:
    var gate = _Latch(1)
    var done = _Latch(1)
    var runs = Atomic[Int](0)

    def body() {mut runs, mut done}:
        _ = runs.fetch_add(1)
        done.count_down()

    _async_and_then_call(body, Pointer(to=gate.chain))
    assert_equal(runs.load(), 0)

    gate.count_down()
    done.wait()
    assert_equal(runs.load(), 1)
    _ = body


def test_runs_when_chain_already_complete() raises:
    var gate = _Latch(0)
    var done = _Latch(1)
    var runs = Atomic[Int](0)

    def body() {mut runs, mut done}:
        _ = runs.fetch_add(1)
        done.count_down()

    _async_and_then_call(body, Pointer(to=gate.chain))
    done.wait()
    assert_equal(runs.load(), 1)
    _ = body


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
