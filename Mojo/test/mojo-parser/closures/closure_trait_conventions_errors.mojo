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

# A closure's `self` convention may be spelled `imm`, `mut` or `deinit`, at
# most once. The other declarators `self` accepts are rejected: `var` and
# `ref` are out of scope because a closure's captures are owned.

# The convention is part of the function's type and is inferred at a definition
# site, so spelling it there is an error rather than an unknown effect: the
# spelling is valid, only its location is not.
# expected-error @+2 {{a `self` convention can only be written on a function type; remove 'mut' from the definition}}
# expected-error @+1 {{a `self` convention can only be written on a function type; remove 'imm' from the definition}}
def conventions_are_rejected_on_definitions() mut imm:
    pass


# The same holds for a nested closure, which is where a convention would be
# most tempting to write.
# expected-error @+2 {{a `self` convention can only be written on a function type; remove 'deinit' from the definition}}
def nested_closure_convention_is_rejected():
    def inner() deinit:
        pass

    inner()


# `var` and `ref` are keywords, so they used to reach the generic unknown-effect
# path and assert; they are `self` declarators a closure cannot use.
# expected-error @+1 {{a `self` convention can only be written on a function type; remove 'var' from the definition}}
def var_on_definition_is_rejected() var:
    pass


# expected-error @+1 {{a `self` convention can only be written on a function type; remove 'ref' from the definition}}
def ref_on_definition_is_rejected() ref:
    pass


# expected-error @+1 {{closure convention was already specified; remove the duplicate}}
def duplicate_convention(f: def() mut mut -> None):
    pass


# expected-error @+1 {{a closure's `self` convention is 'imm', 'mut' or 'deinit'; 'var' is not supported for closures}}
def var_convention_is_rejected(f: def() var -> None):
    pass


# expected-error @+1 {{a closure's `self` convention is 'imm', 'mut' or 'deinit'; 'ref' is not supported for closures}}
def ref_convention_is_rejected(f: def() ref -> None):
    pass


# A `thin` function type has no `self`, so there is no convention to spell. The
# check must not depend on the order the two effects are written in.
# expected-error @+1 {{a `thin` function type has no `self` argument, so it has no closure convention}}
def thin_before_convention_is_rejected(f: def() thin imm -> None):
    pass


# expected-error @+1 {{a `thin` function type has no `self` argument, so it has no closure convention}}
def convention_before_thin_is_rejected(f: def() imm thin -> None):
    pass


# A convention is not a thrown type: `raises` must not swallow it. A second
# convention is the duplicate error, not a "use of unknown declaration 'imm'".
# expected-error @+1 {{closure convention was already specified; remove the duplicate}}
def raises_convention_is_rejected(f: def() raises imm mut -> None):
    pass
