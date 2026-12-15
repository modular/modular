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
from std.runtime._asyncrt import TaskGroup


def test_mutex_inc() raises:
    comptime N = 1000
    var protected = Mutex[Int](0)
    var tg = TaskGroup()

    __async def inc(mut m: Mutex[Int]):
        var l = m.lock()
        l[] += 1

    for _ in range(N):
        tg.create_task(inc(protected))
    tg.wait()
    var g = protected.lock()
    assert_equal(g[], N)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
