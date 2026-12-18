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
from std.runtime import parallelism_level
from std.runtime._asyncrt import Fork, ForkJoin, StaticForkJoin

from std.testing import assert_equal, TestSuite


def _run_counting(count: Int) raises:
    var hits = List[Int](length=count, fill=0)
    var total = Atomic[Int](0)

    def mark(i: Int) {mut} -> None:
        # Each lane writes only its own slot, so the list needs no lock.
        hits[i] += 1
        _ = total.fetch_add(1)

    var num_workers = max(parallelism_level(), 1)
    var group = ForkJoin(count, mark)
    for i in range(count):
        group.start(i, desired_worker_id=i % num_workers)
    group.wait()

    assert_equal(total.load(), count)
    for i in range(count):
        assert_equal(hits[i], 1)


def test_fork_join_zero_lanes() raises:
    _run_counting(0)


def test_fork_join_one_lane() raises:
    _run_counting(1)


def test_fork_join_more_lanes_than_workers() raises:
    _run_counting(4 * max(parallelism_level(), 1) + 3)


def test_fork_join_any_worker() raises:
    comptime count = 16
    var hits = List[Int](length=count, fill=0)

    def mark(i: Int) {mut} -> None:
        hits[i] += 1

    var group = ForkJoin(count, mark)
    for i in range(count):
        group.start(i)
    group.wait()

    for i in range(count):
        assert_equal(hits[i], 1)


def test_fork_join_captures_by_value() raises:
    comptime count = 8
    var out = List[Int](length=count, fill=0)
    var base = 100

    def write(i: Int) {mut out, var base} -> None:
        out[i] = base + i

    var group = ForkJoin(count, write)
    for i in range(count):
        group.start(i)
    group.wait()

    for i in range(count):
        assert_equal(out[i], 100 + i)


def test_static_fork_join_runs_each_instantiation() raises:
    comptime count = 4
    var out = List[Int](length=count, fill=0)

    def write[i: Int]() {mut out}:
        out[i] = i * 10

    var group = StaticForkJoin[count](write)
    comptime for i in range(count):
        group.start[i](desired_worker_id=i % max(parallelism_level(), 1))
    group.wait()

    for i in range(count):
        assert_equal(out[i], i * 10)


def test_fork_runs_once() raises:
    var runs = Atomic[Int](0)

    def body() {mut runs}:
        _ = runs.fetch_add(1)

    var fork = Fork(body)
    fork.start(desired_worker_id=0)
    fork.wait()
    assert_equal(runs.load(), 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
