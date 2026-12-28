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

# The outer `&` must preserve the inner guard that skips `boom[0]()`.
# RUN: %mojo %s | FileCheck %s


def boom[n: Int]() -> Bool:
    comptime assert n != 0, "boom evaluated"
    return True


def f[n: Int, x: Bool]():
    comptime if x & (n != 0 and boom[n]()):
        print("taken")
    else:
        print("not taken")


def main():
    # CHECK: not taken
    f[0, True]()
    # CHECK-NEXT: taken
    f[1, True]()
