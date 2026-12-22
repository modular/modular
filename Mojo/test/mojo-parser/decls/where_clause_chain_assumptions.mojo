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

# RUN: %parse-mojo-isolated -verify-diagnostics %s

##===----------------------------------------------------------------------===##
# Each conjunct becomes a fact. A disjunction remains a single fact.
##===----------------------------------------------------------------------===##


trait E:
    comptime element_size: Int = 1


struct D[w: Int](E):
    comptime element_size = Self.w


# Substituting `D[1]` satisfies the middle constraint. The other two must still
# follow from the enclosing scope.
struct Three[a: E, b: E, c: E](Movable) where (
    a.element_size == 1 and b.element_size == 1 and c.element_size == 1
):
    var x: Int

    def __init__(out self: Three[Self.a, D[1], Self.c], x: Int):
        self.x = x


struct Two[a: E, c: E](Movable) where (
    a.element_size == 1 and c.element_size == 1
):
    var x: Int

    def __init__(out self: Two[Self.a, Self.c], x: Int):
        self.x = x


comptime either[T: AnyType]: Bool = conforms_to(T, Copyable) or conforms_to(
    T, Defaultable
)


struct Restated[T: AnyType](
    Copyable where conforms_to(T, Hashable) and either[T],
    Movable where either[T],
):
    pass


# A type can conform to `Defaultable` without conforming to `Copyable` or
# `Hashable`.
struct NotImplied[T: AnyType](
    # expected-error @+1 {{constraint for 'Copyable' does not imply constraint for ancestor trait 'Movable'}}
    Copyable where either[T],
    Movable where conforms_to(T, Copyable) or conforms_to(T, Hashable),
):
    pass


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'a or b'}}
def needs_two[a: Bool, b: Bool, c: Bool]() where a or b:
    pass


# If only `c` holds, the caller cannot prove `a or b`.
def or_superset[a: Bool, b: Bool, c: Bool]() where a or b or c:
    # expected-error @below {{invalid call to 'needs_two': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_two[a, b, c]()


def needs_not_both[a: Bool, b: Bool, c: Bool]() where not (a and b):
    pass


# `c` drops out of the negated `and`, leaving `not (a and b)`.
def negated_chain_shrinks[
    a: Bool, b: Bool, c: Bool
]() where not (a and b and c) and c:
    needs_not_both[a, b, c]()


def negated_chain_from_operand[a: Bool, b: Bool, c: Bool]() where not a:
    needs_not_both[a, b, c]()


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'not a'}}
def needs_not_a[a: Bool, b: Bool]() where not a:
    pass


def negated_or_chain[a: Bool, b: Bool]() where not (a or b):
    needs_not_a[a, b]()


def negated_operand_unproven[a: Bool, b: Bool]() where not b:
    # expected-error @below {{invalid call to 'needs_not_a': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_not_a[a, b]()
