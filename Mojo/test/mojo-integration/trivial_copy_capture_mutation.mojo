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
# RUN: %mojo %s | FileCheck %s

# MOCO-5622: a `{var}` capture of a trivial type owns a mutable copy, so the
# body can assign to it and the parent's value stays untouched.


def mutate_trivial_param(n: Int) -> Int:
    def closure() {var n} -> Int:
        n = n + 1
        return n

    return closure()


def mutate_trivial_local() -> Int:
    var y: Int = 1

    def closure() {var y} -> Int:
        y = y + 1
        return y

    return closure()


def mutate_trivial_default() -> Int:
    var w: Int = 1

    def closure() {var} -> Int:
        w = w + 1
        return w

    return closure()


def main():
    print("param", mutate_trivial_param(1))
    print("local", mutate_trivial_local())
    print("default", mutate_trivial_default())

    var kept: Int = 10

    def bump() {var kept} -> Int:
        kept = kept + 5
        return kept

    print("bump", bump(), "kept", kept)


# CHECK: param 2
# CHECK: local 2
# CHECK: default 2
# CHECK: bump 15 kept 10
