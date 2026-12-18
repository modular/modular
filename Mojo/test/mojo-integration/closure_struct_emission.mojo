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
# RUN: %mojo --emit-closure-struct %s hello | FileCheck %s
# RUN: %mojo %s hello | FileCheck %s

from std.sys import argv


def use_it[T: def() -> String](s: T):
    print(s())


def use_it_twice[T: def() -> String](s: T):
    print(s())
    print(s())


def copy_capture(s: String):
    def closure() {var s} -> String:
        s = s + "2"
        return s

    # CHECK: hello2
    use_it(closure)
    # CHECK-NEXT: hello
    print(s)


def copy_capture_called_twice(s: String):
    def closure() {var s} -> String:
        s = s + "2"
        return s

    # COM: A write to a `var` capture persists in the closure between calls,
    # COM: also when the caller holds the closure immutably.
    # CHECK-NEXT: hello2
    # CHECK-NEXT: hello22
    use_it_twice(closure)
    # CHECK-NEXT: hello222
    use_it(closure)


def move_capture(var s: String):
    def closure() {var s^} -> String:
        return s + "3"

    # CHECK-NEXT: hello3
    use_it(closure)


def mut_capture(s: String):
    var acc = s

    def closure() {mut acc}:
        acc += "4"

    closure()
    # CHECK-NEXT: hello4
    print(acc)


def imm_capture(s: String):
    def closure() {imm s} -> String:
        return s + "5"

    # CHECK-NEXT: hello5
    use_it(closure)


def main():
    # Read the input at runtime so the captures are not constant-folded.
    var s = String(argv()[1])
    copy_capture(s)
    copy_capture_called_twice(s)
    move_capture(s)
    mut_capture(s)
    imm_capture(s)
