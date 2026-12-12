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

from std.runtime._asyncrt import create_task

from std.testing import assert_equal, TestSuite


# CHECK-LABEL: test_runtime_task
def test_runtime_task() raises:
    print("== test_runtime_task")

    __async def test_asyncrt_add[lhs: Int](rhs: Int) -> Int:
        return lhs + rhs

    __async def test_asyncrt_add_two_of_them(a: Int, b: Int) -> Int:
        return __await create_task(
            test_asyncrt_add[1](a)
        ) + __await create_task(test_asyncrt_add[2](b))

    var task = create_task(test_asyncrt_add_two_of_them(10, 20))
    # CHECK: 33
    print(task.wait())


# CHECK-LABEL: test_runtime_taskgroup
def test_runtime_taskgroup() raises:
    print("== test_runtime_taskgroup")

    __async def return_value[value: Int]() -> Int:
        return value

    __async def run_as_group() -> Int:
        var t0 = create_task(return_value[1]())
        var t1 = create_task(return_value[2]())
        return __await t0 + __await t1

    var t0 = create_task(run_as_group())
    var t1 = create_task(run_as_group())
    # CHECK: 6
    print(t0.wait() + t1.wait())


# CHECK-LABEL: test_runtime_unified_async_memory_result
def test_runtime_unified_async_memory_result() raises:
    print("== test_runtime_unified_async_memory_result")
    var prefix = String("hello")

    __async def build_message() {mut prefix} -> String:
        return prefix + String(" world")

    # Awaiting a closure with a memory-only result from inside another async
    # closure is its own lowering path, so keep this second hop rather than
    # awaiting the task directly.
    __async def await_message() {mut prefix, mut build_message} -> String:
        return __await build_message()

    var task = create_task(await_message())
    var result = task.wait()
    # CHECK: hello world
    print(result)
    assert_equal(result, "hello world")


# CHECK-LABEL: test_runtime_async_body_handles_errors
def test_runtime_async_body_handles_errors() raises:
    print("== test_runtime_async_body_handles_errors")

    def possibly_fails(should_fail: Bool) raises -> Int:
        if should_fail:
            raise Error("intentional failure")
        return 42

    # An async body cannot propagate an error once it is a task, so a raising
    # call inside it is only reachable through try/except. This is the shape
    # `device_collective` uses to collect per-device launch errors.
    __async def guarded(should_fail: Bool) -> Int:
        try:
            return possibly_fails(should_fail)
        except:
            return -1

    # CHECK: 42
    print(create_task(guarded(False)).wait())
    # CHECK: -1
    print(create_task(guarded(True)).wait())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
