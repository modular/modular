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

# A forked child that returns from `main` under `mojo run` must exit with the
# program's result. It must not run the compiler's teardown, which joins
# threads that exist only in the parent.
# RUN: %mojo %s | FileCheck %s

from std.ffi import external_call
from std.memory import Pointer
from std.time import perf_counter_ns, sleep

comptime WNOHANG: Int32 = 1
comptime SIGKILL: Int32 = 9


def main():
    var pid = external_call["fork", Int32]()
    if pid == 0:
        # CHECK: child returns
        print("child returns")
        return
    # `waitpid` and `kill` on -1 would act on every child and process.
    if pid < 0:
        print("fork failed")
        return
    var deadline_ns = perf_counter_ns() + 60_000_000_000
    var status = Int32(0)
    var reaped = Int32(0)
    # A child that hangs in the teardown must fail the test, not stall it.
    while reaped == 0:
        if perf_counter_ns() > deadline_ns:
            _ = external_call["kill", Int32](pid, SIGKILL)
            reaped = external_call["waitpid", Int32](
                pid, Pointer(to=status), Int32(0)
            )
            break
        reaped = external_call["waitpid", Int32](
            pid, Pointer(to=status), WNOHANG
        )
        sleep(0.01)
    # CHECK: child reaped: True wait status: 0
    print("child reaped:", reaped == pid, "wait status:", status)
