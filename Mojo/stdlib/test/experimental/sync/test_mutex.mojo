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
from std.experimental.sync import Mutex
from std.testing import *
from std.runtime._asyncrt import ForkJoin


def test_mutex_inc() raises:
    comptime N = 1000
    var protected = Mutex[Int](0)

    def inc(_i: Int) {mut protected}:
        var l = protected.lock()
        l[] += 1

    var group = ForkJoin(N, inc)
    for i in range(N):
        group.start(i)
    group.wait()
    var g = protected.lock()
    assert_equal(g[], N)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
