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

# RUN: %parse-mojo-isolated %s -mlir-print-debuginfo | kgen-opt -lower-semantic-cf -check-lifetimes -verify-parameters -verify-diagnostics

# A struct layout that contains itself by value has no finite size.
# CheckLifetimes computes struct layouts by recursing through field types, so
# it must reject such a layout before it processes any function, with the same
# error LowerLIT reports when it runs the same analysis.

# ===----------------------------------------------------------------------=== #
# Through a generic wrapper that holds its parameter by value.
# ===----------------------------------------------------------------------=== #

struct Inline[T: Deinitable & Movable](Movable):
    var value: Self.T

    def __init__(out self, *, deinit move: Self):
        self.value = move.value^

    def __deinit__(deinit self):
        pass

# expected-error @below {{'Node' must not contain itself by value; store the recursive field behind a pointer}}
struct Node(Movable):
    var kid: Inline[Node]

# Taking the value forces its layout, which is what hangs without the check.
def consume(var n: Node):
    pass

# ===----------------------------------------------------------------------=== #
# Two structs that hold each other by value, through the wrapper.
# ===----------------------------------------------------------------------=== #

# expected-error @below {{'Left' must not contain itself by value; store the recursive field behind a pointer}}
struct Left(Movable):
    var right: Inline[Right]

# expected-note @below {{'Right' holds its parameter by value}}
struct Right(Movable):
    var left: Inline[Left]

# ===----------------------------------------------------------------------=== #
# The same shape through a pointer: the layout is finite, so it must pass.
# ===----------------------------------------------------------------------=== #

struct Indirect[T: AnyType](Movable):
    var value: Pointer[Self.T, UnsafeUntrackedOrigin[mut=True]]

    def __init__(out self, *, deinit move: Self):
        self.value = move.value

    def __deinit__(deinit self):
        pass

struct NodeThroughPointer(Movable):
    var kid: Indirect[NodeThroughPointer]
