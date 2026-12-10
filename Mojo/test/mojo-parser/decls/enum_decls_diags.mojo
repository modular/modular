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
# RUN: not %parse-mojo-isolated --diagnostic-format json --use-mlir-diagnostics=false %s -o /dev/null 2>&1 | FileCheck %s --check-prefix PAYLOAD

# Checks:
# 1. Reject `()` on an enum case without a payload.
# 2. Select enum wording for shared diagnostics.
# 3. Warn on the deprecated `__enum` spelling; an `__enum` type still
#    constructs and matches.
# 4. Accept a case named `enum` (escaped with backticks); it constructs
#    and matches.

enum EmptyParens:
    # PAYLOAD: "fixIts":[],"location":{"column":14,"line":[[#@LINE+3]]}
    # PAYLOAD-SAME: "message":"enum case 'empty' must not have a payload; declare 'EmptyParens' with '__union'"
    # expected-error @+1 {{enum case 'empty' must not have a payload; declare 'EmptyParens' with '__union'}}
    case empty()


enum Payload:
    # expected-error @+1 {{enum case 'data' must not have a payload; declare 'Payload' with '__union'}}
    case data(Int)


enum Malformed:
    case value
    # expected-error @+1 {{enum case must have the form 'case name'}}
    case typed: Int


enum Stateful:
    case value
    # expected-error @+1 {{enums do not support 'var' fields; use '__union' to store case payloads}}
    var x: Int


enum Bodies:
    case value

    def method(self):
        # expected-error @+1 {{enum methods must have a body; '...' is reserved}}
        ...


# expected-error @+1 {{'@fieldwise_init' cannot be applied to an enum}}
@fieldwise_init
enum Fieldwise:
    case value


# expected-error @+1 {{expected ':' in enum definition}}
enum NoColon
    case value


struct OuterStruct:
    # expected-error @+1 {{nested enum not supported here}}
    enum Inner:
        case value


trait OuterTrait:
    # expected-error @+1 {{nested enum in a trait not supported here}}
    enum Inner:
        case value


def outer_function():
    # expected-error @+1 {{enum inside a function not supported here}}
    enum Inner:
        case value


def comptime_enum():
    # expected-error @+1 {{'comptime' cannot be used with 'enum'}}
    comptime enum = 1


enum NotImplicitlyCopyable(not ImplicitlyCopyable):
    case a


def materialize_not_implicitly_copyable() -> NotImplicitlyCopyable:
    # expected-error @+3 {{cannot materialize comptime value of type 'NotImplicitlyCopyable' to runtime because it is not 'ImplicitlyCopyable'}}
    # expected-note @+2 {{use 'materialize' to materialize into a mutable stack object}}
    # expected-note @+1 {{or use 'global_constant' to materialize into global constant memory}}
    return NotImplicitlyCopyable.a


# expected-error @+2 {{trait 'TrivialRegisterPassable' requires ancestor trait 'Deinitable', which is opted out with 'not'; remove one of the entries}}
# expected-note @+1 {{opted out here}}
enum NotDeinitableTrivial(not Deinitable, TrivialRegisterPassable):
    case a


# The fix-it is pinned in mojo-tool/run/mojo_run_fixit.mojo.
# expected-warning @+1 {{'__enum' is deprecated; use 'enum'}}
__enum Deprecated:
    case low
    case high


def use_deprecated(level: Deprecated) -> Int:
    var constructed = Deprecated.low
    var inferred: Deprecated = .low
    if case .low = level:
        return 1
    match level:
        case .low:
            return 0
        case .high:
            return 2
    return 0


enum Escaped:
    case `enum`


def use_escaped(level: Escaped) -> Int:
    var constructed = Escaped.`enum`
    var inferred: Escaped = .`enum`
    if case .`enum` = level:
        return 1
    match level:
        case .`enum`:
            return 0
    return 0


# expected-error @+1 {{expected enum name}}
enum
