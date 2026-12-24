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
# Tests which callee constraints a caller's where clause proves, disproves, or
# leaves unproven. Each failing call is the control for the case above it: it
# shows the passing call is discharged by its assumption, not skipped.
##===----------------------------------------------------------------------===##


trait A:
    pass


trait B:
    pass


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'a or b'}}
def needs_either[a: Bool, b: Bool]() where a or b:
    pass


def or_weakening[a: Bool, b: Bool]() where a:
    needs_either[a, b]()


def or_unproven[a: Bool, b: Bool]():
    # expected-error @below {{invalid call to 'needs_either': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_either[a, b]()


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'conforms_to(T, A & B)'}}
def needs_joint[T: AnyType]() where conforms_to(T, A & B):
    pass


# COM: Neither bound alone proves the packed one.
def joint_conformance[
    T: AnyType
]() where conforms_to(T, A) and conforms_to(T, B):
    needs_joint[T]()


def joint_unproven[T: AnyType]() where conforms_to(T, A):
    # expected-error @below {{invalid call to 'needs_joint': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_joint[T]()


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'a and b'}}
def needs_both[a: Bool, b: Bool]() where a and b:
    pass


# COM: Each conjunct of the goal is already known, so the whole goal is.
def restated_conjunction[a: Bool, b: Bool]() where a and b:
    needs_both[a, b]()


def conjunction_unproven[a: Bool, b: Bool]() where a:
    # expected-error @below {{invalid call to 'needs_both': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_both[a, b]()


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for '(N == K)'}}
def needs_equal[N: Int, K: Int]() where N == K:
    pass


def restated_equal[N: Int, K: Int]() where N == K:
    needs_equal[N, K]()


def equal_unproven[N: Int, K: Int]():
    # expected-error @below {{invalid call to 'needs_equal': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_equal[N, K]()


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for '(N != K)'}}
def needs_not_equal[N: Int, K: Int]() where N != K:
    pass


def restated_not_equal[N: Int, K: Int]() where N != K:
    needs_not_equal[N, K]()


def not_equal_unproven[N: Int, K: Int]():
    # expected-error @below {{invalid call to 'needs_not_equal': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_not_equal[N, K]()


# expected-note @below {{function declared here}}
# expected-note @below {{constraint declared here evaluated to False, expected 'not a'}}
def needs_not[a: Bool]() where not a:
    pass


# COM: The assumption contradicts the constraint, which is a harder error than
# COM: the unproven ones above.
def disproved[a: Bool]() where a:
    # expected-error @below {{invalid call to 'needs_not': violated constraint}}
    needs_not[a]()


trait Derived(A):
    pass


comptime guarded[T: AnyType, fallback: Bool] = True if conforms_to(
    T, A
) else fallback


def needs_guarded[T: AnyType, enabled: Bool, fallback: Bool]() where (
    enabled and guarded[T, fallback]
):
    pass


def proves_then_arm[T: AnyType, enabled: Bool, fallback: Bool]() where enabled:
    comptime assert conforms_to(T, Derived)
    needs_guarded[T, enabled, fallback]()


def needs_selected[test: Bool, left: Bool, right: Bool]() where (
    left if test else right
):
    pass


def proves_else_arm[test: Bool, left: Bool, right: Bool]() where (
    not test and right
):
    needs_selected[test, left, right]()


##===----------------------------------------------------------------------===##
# A refuted constraint must produce a violation diagnostic.
##===----------------------------------------------------------------------===##


# expected-note @below {{function declared here}}
# expected-note @below {{constraint declared here evaluated to False, expected 'a or b'}}
def refutable_or[a: Bool, b: Bool]() where a or b:
    pass


def refuted_or[a: Bool, b: Bool]() where not a and not b:
    # expected-error @below {{invalid call to 'refutable_or': violated constraint}}
    refutable_or[a, b]()


# expected-note @below {{function declared here}}
# expected-note @below {{constraint declared here evaluated to False, expected 'left if test else right'}}
def refutable_ternary[test: Bool, left: Bool, right: Bool]() where (
    left if test else right
):
    pass


def refuted_ternary[
    test: Bool, left: Bool, right: Bool
]() where test and not left:
    # expected-error @below {{invalid call to 'refutable_ternary': violated constraint}}
    refutable_ternary[test, left, right]()


# expected-note @below {{function declared here}}
# expected-note @below {{constraint declared here evaluated to False, expected 'a and b'}}
def refutable_and[a: Bool, b: Bool]() where a and b:
    pass


def refuted_and[a: Bool, b: Bool]() where not b:
    # expected-error @below {{invalid call to 'refutable_and': violated constraint}}
    refutable_and[a, b]()


##===----------------------------------------------------------------------===##
# A refuted constraint eliminates an overload. An unproven constraint can still
# block selection.
##===----------------------------------------------------------------------===##


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'a or b'}}
def pick[a: Bool, b: Bool]() where a or b:
    pass


# expected-note @below {{candidate is valid but cannot be selected until other candidates are disproved}}
def pick[a: Bool, b: Bool]() where not a:
    pass


def picks_second[a: Bool, b: Bool]() where not a and not b:
    pick[a, b]()


def pick_ambiguous[a: Bool, b: Bool]() where not a:
    # expected-error @below {{ambiguous call to 'pick': lacking evidence to select candidate}}
    # expected-note @below {{provide evidence for or against the constraints here to aid in candidate selection}}
    pick[a, b]()


# COM: The literal prefers `Int`, so the `Float64` fallback requires proof that
# COM: the `Int` constraint is false.
# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'a or b'}}
def fallback[a: Bool, b: Bool](x: Int) where a or b:
    pass


def fallback[a: Bool, b: Bool](x: Float64):
    pass


def falls_back[a: Bool, b: Bool]() where not a and not b:
    fallback[a, b](1)


def fallback_blocked[a: Bool, b: Bool]() where not a:
    # expected-error @below {{invalid call to 'fallback': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    fallback[a, b](1)
