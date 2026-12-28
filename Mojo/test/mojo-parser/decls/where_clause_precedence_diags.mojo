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
# Diagnostics must preserve grouping with only the parentheses required by
# operator precedence.
##===----------------------------------------------------------------------===##


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for '(a or b) and c'}}
def needs_or_and[a: Bool, b: Bool, c: Bool]() where (a or b) and c:
    pass


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'a or b and c'}}
def needs_and_in_or[a: Bool, b: Bool, c: Bool]() where a or b and c:
    pass


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for '(t if test else e) and c'}}
def needs_ternary_in_and[test: Bool, t: Bool, e: Bool, c: Bool]() where (
    t if test else e
) and c:
    pass


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'not (a and b)'}}
def needs_not_and[a: Bool, b: Bool]() where not (a and b):
    pass


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'not a and b'}}
def needs_not_in_and[a: Bool, b: Bool]() where not a and b:
    pass


# expected-note @below {{cannot prove constraint for candidate}}
# expected-note @below {{constraint declared here needs evidence for 'not (n == Int(4))'}}
def needs_not_eq[n: Int]() where not n == 4:
    pass


def takes_no_evidence[
    a: Bool, b: Bool, c: Bool, test: Bool, t: Bool, e: Bool, n: Int
]():
    # expected-error @below {{invalid call to 'needs_or_and': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_or_and[a, b, c]()
    # expected-error @below {{invalid call to 'needs_and_in_or': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_and_in_or[a, b, c]()
    # expected-error @below {{invalid call to 'needs_ternary_in_and': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_ternary_in_and[test, t, e, c]()
    # expected-error @below {{invalid call to 'needs_not_and': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_not_and[a, b]()
    # expected-error @below {{invalid call to 'needs_not_in_and': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_not_in_and[a, b]()
    # expected-error @below {{invalid call to 'needs_not_eq': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    needs_not_eq[n]()
