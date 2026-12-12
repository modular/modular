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
from std.benchmark import Bench, BenchConfig, Bencher, BenchId, keep

from std.runtime._asyncrt import TaskGroup, Task

from std.utils.lock import BlockingScopedLock, BlockingSpinLock

from std.experimental.sync import Mutex


trait LockedCounter(Defaultable, Deinitable):
    def step(mut self):
        ...


struct SpinLockCounter(LockedCounter):
    var lock: BlockingSpinLock
    var counter: Int

    def __init__(out self):
        self.lock = BlockingSpinLock()
        self.counter = 0

    def step(mut self):
        with BlockingScopedLock(self.lock):
            self.counter += 1


struct MutexCounter(LockedCounter):
    var lock: Mutex[Int]

    def __init__(out self):
        self.lock = Mutex[Int](0)

    def step(mut self):
        var g = self.lock.lock()
        g[] += 1
        _ = g^


def bench_single_thread[State: LockedCounter](mut b: Bencher) raises:
    @inline(.always)
    def call_fn():
        var state = State()
        for _ in range(10000):
            for _ in range(100):
                state.step()

    b.iter(call_fn)


def bench_contended[State: LockedCounter](mut b: Bencher):
    @inline(.never)
    __async def do_some_math(mut state: State):
        for _ in range(100):
            state.step()

    @inline(.always)
    def call_fn():
        var state = State()
        var tg = TaskGroup()
        for _ in range(10000):
            tg.create_task(do_some_math(state))
        tg.wait()
        _ = state^

    b.iter(call_fn)


def main() raises:
    var m = Bench(BenchConfig())
    m.bench_function(
        bench_contended[SpinLockCounter], BenchId("bench_contended[SpinLock]")
    )
    m.bench_function(
        bench_single_thread[SpinLockCounter],
        BenchId("bench_single_thread[SpinLock]"),
    )

    m.bench_function(
        bench_contended[MutexCounter], BenchId("bench_contended[MutexCounter]")
    )

    m.bench_function(
        bench_single_thread[MutexCounter],
        BenchId("bench_single_thread[MutexCounter]"),
    )
    m.dump_report()
