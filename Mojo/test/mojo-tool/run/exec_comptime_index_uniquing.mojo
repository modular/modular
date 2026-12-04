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

# A comptime call and a runtime call of the same function must agree.
#
# `N` and the argument are chosen so that the low 32 bits of the overflowing
# product in `unused` are the argument: folding that comparison normalizes both
# operands to a 32-bit index key, so -3 first reaches the context as a 32-bit
# value. Uniquing ignores the width of index data, so that key must not become
# the attribute a genuine 64-bit -3 resolves to, since the comptime interpreter
# sizes its store from the target's index width.
#
# Every ingredient is load-bearing. With `N = 2` the product is -2 at 64 bits
# as well, so the wide attribute is interned first and nothing goes wrong. And
# `f` has to store through a field of `S`, declared with an explicit
# `__init__`, for the interpreter to write the value to memory at all.

# RUN: %mojo %s | FileCheck %s


struct S(Copyable):
    var x: Int

    def __init__(out self, var x: Int):
        self.x = x


comptime N: Int = 3


def unused() -> Bool:
    return (9223372036854775807 * N) != 11


def f(a: Int) -> Int:
    return S(a).x


def main():
    comptime k = f(-3)
    # CHECK: -3 -3
    print(k, f(-3))
