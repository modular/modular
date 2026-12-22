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

# RUN: %mojo-build %s -o %t
# RUN: %t | FileCheck %s

# Test that we can build executables that rely on AsyncRT and the runtime
# libraries.

from std.runtime._asyncrt import ForkJoin


# CHECK-LABEL: test_runtime_fork_join
def main():
    print("== test_runtime_fork_join")

    var sums = List[Int](length=2, fill=0)

    def add(i: Int) {mut sums}:
        sums[i] = (10 if i == 0 else 20) + i + 1

    var group = ForkJoin(2, add)
    group.start(0)
    group.start(1)
    group.wait()
    # CHECK: 33
    print(sums[0] + sums[1])
