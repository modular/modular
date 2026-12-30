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

# RUN: %parse-mojo-isolated %s | FileCheck %s
# RUN: %parse-mojo-isolated %s -mlir-print-debuginfo \
# RUN:   | kgen-opt -lower-semantic-cf -verify-diagnostics

# CHECK-LABEL: lit.fn @"former_guard_keyword
def former_guard_keyword(__guard: Bool) -> Bool:
    return __guard

# Guard bindings are declared before the match so the successful binding remains
# available to the continuation.
# CHECK-LABEL: lit.fn @"guard_binding
# CHECK: [[VALUE:%.*]] = lit.var.decl "value" var
# CHECK: hlcf.match
# CHECK: lit.ref.store %x,
# CHECK: hlcf.match
# CHECK: lit.ref.store %{{.*}}, [[VALUE]]
# CHECK: hlcf.match.complete
# CHECK: ([[VALUE]],
def guard_binding(x: Int):
    guard case var value = x else:
        return  # expected-warning {{unreachable code after match that always completes}}
    value += 1


# Boolean guards retain the normal path in the `then` region.
# CHECK-LABEL: lit.fn @"guard_condition
# CHECK: hlcf.if
# CHECK: lit.return
def guard_condition(condition: Bool) -> Int:
    guard condition else:
        return 0
    return 1


# CHECK-LABEL: lit.fn @"guard_multiple_clauses
# CHECK: %{{.*}} = lit.var.decl "value"
# CHECK: hlcf.match {
# CHECK: hlcf.match.complete
def guard_multiple_clauses(condition: Bool, x: Optional[Int]):
    guard condition;
      case .some(value) = x else:
        return
    _ = value


# A binding into a field of an expression temporary keeps the whole temporary
# alive in the guard continuation.
# CHECK-LABEL: lit.fn @"guard_temporary_field
# CHECK: %[[TEMP:.*]] = lit.var.decl "__call_result_tmp__" synth : !lit.ref<!TemporaryFieldOuter
# CHECK: hlcf.match
@fieldwise_init
struct TemporaryFieldInner(ImplicitlyCopyable):
    var value: Int


@fieldwise_init
struct TemporaryFieldOuter(ImplicitlyCopyable):
    var inner: TemporaryFieldInner


def guard_temporary_field(condition: Bool) -> Int:
    guard condition;
      case TemporaryFieldInner(value=value) = TemporaryFieldOuter(
          TemporaryFieldInner(42)
      ).inner else:
        return -1
    return value


# CHECK-LABEL: lit.fn @"guard_temporary_field_after_pattern
# CHECK: %[[TEMP:.*]] = lit.var.decl "__call_result_tmp__" synth : !lit.ref<!TemporaryFieldOuter
# CHECK: hlcf.match
def guard_temporary_field_after_pattern(optional: Optional[Int]) -> Int:
    guard case .some(_) = optional;
      case TemporaryFieldInner(value=value) = TemporaryFieldOuter(
          TemporaryFieldInner(42)
      ).inner else:
        return -1
    return value


# An irrefutable later pattern does not make the shared failure suite
# unreachable because an earlier Boolean clause can still fail.
# CHECK-LABEL: lit.fn @"guard_condition_then_irrefutable_pattern
# CHECK: hlcf.match
# CHECK: hlcf.if
# CHECK: hlcf.match
# CHECK: hlcf.match.next
def guard_condition_then_irrefutable_pattern(condition: Bool, x: Int) -> Int:
    guard condition; case var value = x else:
        return -1
    return value


def if_condition_then_irrefutable_pattern(condition: Bool, x: Int) -> Int:
    if condition; case var value = x:
        return value
    else:
        return -1


# The failed guard path cannot fall through into the continuation.
# CHECK-LABEL: lit.fn @"guard_no_fallthrough
# CHECK: hlcf.match
# CHECK: else {
# CHECK: hlcf.unreachable <fallthroughError = "guard 'else' block must not fall through">
def guard_no_fallthrough(x: Int):
    guard case 0 = x else:  # expected-error {{guard 'else' block must not fall through}}
        pass
    _ = x


# CHECK-LABEL: lit.fn @"comptime_guard_binding
# CHECK: hlcf.comptime.if
# CHECK: hlcf.comptime.yield
# CHECK: else {
# CHECK: lit.return
# CHECK: }
def comptime_guard_binding[pair: Tuple[Int, Int]]() -> Int:
    comptime guard case (0, value) = pair else:
        return -1
    return value


# CHECK-LABEL: lit.fn @"comptime_guard_condition
# CHECK: hlcf.comptime.if
def comptime_guard_condition[condition: Bool]() -> Int:
    comptime guard condition else:
        return 0
    return 1


# CHECK-LABEL: lit.fn @"comptime_guard_multiple_clauses
# CHECK: hlcf.comptime.if
def comptime_guard_multiple_clauses[T: AnyType, enabled: Bool]() -> Int:
    comptime guard enabled;
      case == Int = T else:
        return 0
    return 1
