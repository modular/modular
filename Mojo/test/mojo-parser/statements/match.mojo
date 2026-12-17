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

# RUN: %parse-mojo-isolated %s -verify-diagnostics | FileCheck %s
# RUN: %parse-mojo-isolated %s -verify-diagnostics | kgen-opt -verify-parameters -lower-semantic-cf -check-lifetimes -verify-parameters

# A function we can call with minimal IR gruff but still verify the right
# code is put out in the right place.
def case_callee[p: Int](): pass

struct InitPattern(ImplicitlyCopyable):
    var value: Int

    def __init__(out self):
        self.value = 0

    def __init__(out self, value: Int, *, offset: Int = 0):
        self.value = value + offset

    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value


# CHECK-LABEL: lit.fn @"match_trivial
def match_trivial(i: Int):
    # Irrefutable `case _` is not a match: the body is emitted inline.
    # CHECK-NEXT:    lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK-NOT:     hlcf.match
    match i:
    case _:
        case_callee[0]()

    # Guarded `case _` is an `hlcf.if` on the guard; failure falls through.
    # CHECK:       [[ZERO:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
    # CHECK:       [[GT:%.*]] = lit.call {{.*}}@"__gt__({{.*}}(%i, [[ZERO]])
    # CHECK:       [[B:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[GT]])
    # CHECK:       hlcf.if [[B]] {
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:         hlcf.yield
    # CHECK:       } else {
    # CHECK:         hlcf.yield
    # CHECK:       }
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match i:
    case _ if i > 0:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_bindings
def match_bindings(i: Int, var s: String):
    # Bare bindings are "imm" bindings: register values become `bound`,
    # memory values become an immutable `ref` (muttoimm).
    # CHECK:       [[BX:%.*]] = lit.var.decl "x" bound
    # CHECK:       lit.ref.store %i, [[BX]]
    # CHECK:       lit.call {{.*}}@"__add__(
    match i:
    case x:
        _ = x+1

    # CHECK:       [[SX:%.*]] = lit.var.decl "x" ref
    # CHECK:       lit.ref.store {{.*}}, [[SX]]
    # CHECK:       lit.ref.load [[SX]]
    # CHECK:       lit.call {{.*}}@"__len__(::String)"{{.*}}muttoimm
    match s:
    case x:
        _ = x.__len__()

    # 'var' bindings make a copy.
    # CHECK:       [[VX:%.*]] = lit.var.decl "x" var
    # CHECK:       lit.ref.store %i, [[VX]]
    # CHECK:       lit.call {{.*}}@"__iadd__({{.*}}([[VX]],
    match i:
    case var x:
        x += 1

    # CHECK:       [[VS:%.*]] = lit.var.decl "x" var
    # CHECK:       lit.call {{.*}}@"__init__(copy:::String)"{{.*}}[[VS]]
    # CHECK:       lit.call {{.*}}@"__iadd__{{.*}}([[VS]],
    match s:
    case var x:
        x += "x"

    # Ref bindings work with mutable references to the original.
    # CHECK:       [[RX:%.*]] = lit.var.decl "x" ref
    # CHECK:       lit.ref.store %s, [[RX]]
    # CHECK:       lit.call {{.*}}@"__iadd__{{.*}}[mut *"s`
    match s:
    case ref x:
        x += "x"


# CHECK-LABEL: lit.fn @"match_same_indent
# `0` and `1` share one equality test; trailing `_` is the exclusive complement
# (elif else), so no outer `hlcf.match` is needed.
# CHECK-NEXT:    [[L0:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK-NEXT:    [[EQ0:%.*]] = lit.call {{.*}}@"__eq__({{.*}}(%x, [[L0]])
# CHECK-NEXT:    [[B0:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[EQ0]])
# CHECK-NEXT:    hlcf.if [[B0]] {
# CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK-NEXT:      hlcf.yield
# CHECK-NEXT:    } else {
# CHECK-NEXT:      [[L1:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 1}>
# CHECK-NEXT:      [[EQ1:%.*]] = lit.call {{.*}}@"__eq__({{.*}}(%x, [[L1]])
# CHECK-NEXT:      [[B1:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[EQ1]])
# CHECK-NEXT:      hlcf.if.elifcond.yield [[B1]]
# CHECK-NEXT:    } then {
# CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK-NEXT:      hlcf.yield
# CHECK-NEXT:    } else {
# CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 2
# CHECK-NEXT:      hlcf.yield
# CHECK-NEXT:    }
def match_same_indent(x: Int):
    match x:
    case 0:
        case_callee[0]()
    case 1:
        case_callee[1]()
    case _:
        case_callee[2]()


# CHECK-LABEL: lit.fn @"match_negative_int
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:       [[NEG_ONE:%.*]] = kgen.param.constant: !Int = <{:scalar<index> -1}>
# CHECK:       lit.call {{.*}}@"__eq__({{.*}}(%x, [[NEG_ONE]])
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 2
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 3
def match_negative_int(x: Int):
    match x:
    case 0:
        case_callee[0]()
    case -0:
        case_callee[1]()
    case -1:
        case_callee[2]()
    case _:
        case_callee[3]()


# CHECK-LABEL: lit.fn @"match_indented_cases
# CHECK:       kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK:       lit.call {{.*}}@"__eq__(
# CHECK:       lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:         hlcf.yield
# CHECK:       }
def match_indented_cases(x: Int):
    match x:
        case 0:
            case_callee[0]()
        case _:
            case_callee[1]()


# CHECK-LABEL: lit.fn @"match_tuple_subject
# CHECK:       hlcf.match {
# CHECK:         lit.call {{.*}}@"__getitem_param__
# CHECK:         lit.ref.load
# CHECK:         lit.call {{.*}}@"__eq__(
# CHECK:         lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         hlcf.match.next
# CHECK:       }
# CHECK:         lit.call {{.*}}@"__getitem_param__
# CHECK:         lit.ref.load
# CHECK:         lit.call {{.*}}@"__eq__(
# CHECK:         lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         hlcf.match.next
# CHECK:       }
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         hlcf.match.complete
# CHECK:       kgen.param.constant: !Int = <{:scalar<index> -1}>
# CHECK:       kgen.param.constant: !Int = <{:scalar<index> -2}>
def match_tuple_subject(point: Tuple[Int, Int]):
    match point:
    case (0, 0):
        case_callee[0]()
    case (-0x1, -2):
        case_callee[2]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_initializer_list
# CHECK:       lit.call {{.*}}@InitPattern::@"__init__()"
# CHECK:       lit.call {{.*}}@"__eq__({{.*}}InitPattern
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:       lit.call {{.*}}@InitPattern::@"__init__(
# CHECK:       lit.call {{.*}}@"__eq__({{.*}}InitPattern
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 1
def match_initializer_list(value: InitPattern):
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match value:
    case == {}:
        case_callee[0]()
    case == {1, offset=2}:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_initializer_fields
# CHECK:       lit.ref.struct.ger {{.*}}[value]
# CHECK:       lit.call {{.*}}@"__eq__(
def match_initializer_fields(value: InitPattern):
    match value:
    case {value=0}:
        case_callee[0]()
    case _:
        case_callee[1]()


# Unparenthesized commas form tuples in both the subject and case patterns.
# CHECK-LABEL: lit.fn @"match_comma_subject
# CHECK:       lit.ref.pack.create
# CHECK:       lit.call {{.*}}@"__init__[LITMutOrigin,::Origin[True, $2]](*$0)"
# CHECK:       hlcf.match {
# CHECK:         lit.call {{.*}}@"__getitem_param__
# CHECK:         lit.call {{.*}}@"__eq__(::Bool,::Bool)"
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 2
def match_comma_subject(a: Bool, b: Bool):
    match a, b:
    case True, True:
        case_callee[0]()
    case False, True:
        case_callee[1]()
    case _, _:
        case_callee[2]()


# CHECK-LABEL: lit.fn @"match_with_guard
# CHECK-NEXT:    hlcf.match {
# CHECK-NEXT:      [[Z0:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK-NEXT:      [[NE0:%.*]] = lit.call {{.*}}@"__ne__({{.*}}(%c, [[Z0]])
# CHECK-NEXT:      [[B0:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[NE0]])
# CHECK-NEXT:      hlcf.if [[B0]] {
# CHECK-NEXT:        hlcf.yield
# CHECK-NEXT:      } else {
# CHECK-NEXT:        hlcf.match.next
# CHECK-NEXT:      }
# CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK-NEXT:      hlcf.match.complete
# CHECK-NEXT:    }
# CHECK-NEXT:    case {
# CHECK-NEXT:      [[L1:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK-NEXT:      [[EQ1:%.*]] = lit.call {{.*}}@"__eq__({{.*}}(%x, [[L1]])
# CHECK-NEXT:      [[B1:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[EQ1]])
# CHECK-NEXT:      hlcf.if [[B1]] {
# CHECK-NEXT:        hlcf.yield
# CHECK-NEXT:      } else {
# CHECK-NEXT:        hlcf.match.next
# CHECK-NEXT:      }
# CHECK-NEXT:      [[Z1:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK-NEXT:      [[NE1:%.*]] = lit.call {{.*}}@"__ne__({{.*}}(%c, [[Z1]])
# CHECK-NEXT:      [[GB1:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[NE1]])
# CHECK-NEXT:      hlcf.if [[GB1]] {
# CHECK-NEXT:        hlcf.yield
# CHECK-NEXT:      } else {
# CHECK-NEXT:        hlcf.match.next
# CHECK-NEXT:      }
# CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK-NEXT:      hlcf.match.complete
# CHECK-NEXT:    } else {
# CHECK-NEXT:      hlcf.yield
# CHECK-NEXT:    }
def match_with_guard(x: Int, c: Int):
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match x:
    case _ if c != 0:
        case_callee[0]()
    case 0 if c != 0:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_guarded_literal_fallback
# CHECK:       [[MODE:%.*]] = lit.var.decl "mode" var
# CHECK:       hlcf.match {
# CHECK:         hlcf.if %{{.*}} {
# CHECK-NEXT:      hlcf.match {
# CHECK:           case {
# CHECK:             lit.ref.store {{.*}}, [[MODE]]
# CHECK-NEXT:        hlcf.match.complete
# CHECK-NEXT:      } else {
# CHECK-NEXT:        hlcf.unreachable
# CHECK-NEXT:      }
# CHECK-NEXT:      hlcf.match.complete
# CHECK-NEXT:    } else {
# CHECK-NEXT:      hlcf.yield
# CHECK-NEXT:    }
# CHECK-NEXT:    hlcf.match.next
# CHECK:         hlcf.match.complete
# CHECK:       [[RESULT:%.*]] = lit.ref.load [[MODE]]
# CHECK-NEXT:  lit.return [[RESULT]]
def match_guarded_literal_fallback(x: Int) -> Int:
    var mode = 0
    match x:
    case 1 if mode == 0:
        mode = 2
    case 1:
        mode = 3
    case _:
        pass
    return mode


# CHECK-LABEL: lit.fn @"match_guarded_literal_fallthrough
# CHECK:       hlcf.match {
# CHECK:         hlcf.if %{{.*}} {
# CHECK-NEXT:      hlcf.match {
# CHECK:             lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK-NEXT:        hlcf.match.complete
# CHECK-NEXT:      } else {
# CHECK-NEXT:        hlcf.match.next
# CHECK-NEXT:      }
# CHECK-NEXT:      hlcf.match.complete
# CHECK-NEXT:    } else {
# CHECK-NEXT:      hlcf.yield
# CHECK-NEXT:    }
# CHECK-NEXT:    hlcf.match.next
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 2
# CHECK-NEXT:    hlcf.match.complete
def match_guarded_literal_fallthrough(x: Int, c: Bool, d: Bool):
    match x:
    case 1 if c:
        case_callee[0]()
    case 1 if d:
        case_callee[1]()
    case _:
        case_callee[2]()


# CHECK-LABEL: lit.fn @"match_case_body
# CHECK:       kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK:       lit.call {{.*}}@"__eq__(
# CHECK:       lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         %inside_case = lit.var.decl "inside_case"
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         hlcf.yield
# CHECK:       }
def match_case_body(x: Int):
    match x:
    case 0:
        var inside_case: Int
    case _:
        case_callee[0]()


# CHECK-LABEL: lit.fn @"match_float
# CHECK:       lit.call {{.*}}@"__eq__(
# CHECK:       lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:         hlcf.yield
# CHECK:       }
def match_float(x: Float64):
    match x:
    case 0.0:
        case_callee[0]()
    case _:
        case_callee[1]()

    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 2
    # CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 3
    match x:
    case -1.5:
        case_callee[2]()
    case _:
        case_callee[3]()


# CHECK-LABEL: lit.fn @"match_string
# CHECK:       lit.call {{.*}}@"__eq__(
# CHECK:       lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:         hlcf.yield
# CHECK:       }
def match_string(x: String):
    match x:
    case "a":
        case_callee[0]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_bool
# `False` then `True` (sorted by spelling); trailing `_` is unreachable once
# both Bool constructors are covered, so the elif else is `hlcf.unreachable`.
# CHECK:       lit.call {{.*}}@"__eq__(
# CHECK:       lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         lit.call {{.*}}@"__eq__(
# CHECK:         lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:         hlcf.if.elifcond.yield
# CHECK:       } then {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         hlcf.unreachable
# CHECK:       }
def match_bool(x: Bool):
    match x:
    case True:
        case_callee[0]()
    case False:
        case_callee[1]()
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        case_callee[2]()


# Enum Color with inferred-member patterns (e.g. `case .red`).
enum Color(ImplicitlyCopyable):
    case red
    case green
    case blue


enum OpenColor(ImplicitlyCopyable):
    case red
    case green
    comptime _enum_is_exhaustive = False


# An open enum requires a catch-all for cases that may be added later.
# CHECK-LABEL: lit.fn @"match_open_enum_partial
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 0
def match_open_enum_partial(color: OpenColor):
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match color:
    case .red:
        case_callee[0]()


# Covering every known case does not make the catch-all unreachable.
# CHECK-LABEL: lit.fn @"match_open_enum_catch_all
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 2
def match_open_enum_catch_all(color: OpenColor):
    match color:
    case .red:
        case_callee[1]()
    case .green:
        case_callee[1]()
    case _:
        case_callee[2]()


# CHECK-LABEL: lit.fn @"match_color
# The three color tags share one discriminant; trailing `_` is unreachable
# after red/green/blue, so the elif else is `hlcf.unreachable`.
# CHECK:       [[DISC:%.*]] = lit.call {{.*}}@"_get_enum_discriminant{{.*}}
# CHECK:       [[TAG0:%.*]] = kgen.rebind [[DISC]]
# CHECK:       lit.call {{.*}}@"__eq__({{.*}}([[TAG0]],
# CHECK:       lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         [[TAG1:%.*]] = kgen.rebind [[DISC]]
# CHECK:         lit.call {{.*}}@"__eq__({{.*}}([[TAG1]],
# CHECK:         lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:         hlcf.if.elifcond.yield
# CHECK:       } then {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         [[TAG2:%.*]] = kgen.rebind [[DISC]]
# CHECK:         lit.call {{.*}}@"__eq__({{.*}}([[TAG2]],
# CHECK:         lit.call {{.*}}@"__mlir_bool__(::Bool)"
# CHECK:         hlcf.if.elifcond.yield
# CHECK:       } then {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 2
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         hlcf.unreachable
# CHECK:       }
def match_color(c: Color):
    match c:
    case Color.red:  # explicit enum case.
        case_callee[0]()
    case .green:     # inferred case.
        case_callee[1]()
    case .blue:     # inferred case.
        case_callee[2]()
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        case_callee[3]()


# CHECK-LABEL: lit.fn @"match_color_complex
# One discriminant for `tc[0]`. Same Color tags are pulled together so `red`
# is tested once; its Int residuals (0 and 4) share a nested elif.
# CHECK:       lit.ref.store %tc,
# CHECK:       lit.call {{.*}}@"__getitem_param__
# CHECK:       [[DISC:%.*]] = lit.call {{.*}}@"_get_enum_discriminant{{.*}}
# CHECK:       [[TAG0:%.*]] = kgen.rebind [[DISC]]
# CHECK:       lit.call {{.*}}@"__eq__({{.*}}([[TAG0]],
# CHECK:       hlcf.if %{{.*}} {
# CHECK:         lit.call {{.*}}@"__getitem_param__
# CHECK:         lit.call {{.*}}@"__eq__(
# CHECK:         hlcf.if %{{.*}} {
# CHECK:           lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK:           hlcf.yield
# CHECK:         } else {
# CHECK:           lit.call {{.*}}@"__eq__(
# CHECK:           hlcf.if.elifcond.yield
# CHECK:         } then {
# CHECK:           lit.call {{.*}}@"case_callee{{.*}}<index> 2
# CHECK:           hlcf.yield
# CHECK:         } else {
# CHECK:           hlcf.yield
# CHECK:         }
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         [[TAG1:%.*]] = kgen.rebind [[DISC]]
# CHECK:         lit.call {{.*}}@"__eq__({{.*}}([[TAG1]],
# CHECK:         hlcf.if.elifcond.yield
# CHECK:       } then {
# CHECK:         hlcf.match {
# CHECK:           lit.call {{.*}}@"__getitem_param__
# CHECK:           lit.call {{.*}}@"__eq__(
# CHECK:           hlcf.if %{{.*}} {
# CHECK:             hlcf.yield
# CHECK:           } else {
# CHECK:             hlcf.match.next
# CHECK:           }
# CHECK:           lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:           hlcf.match.complete
# CHECK:         }
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         [[TAG2:%.*]] = kgen.rebind [[DISC]]
# CHECK:         lit.call {{.*}}@"__eq__({{.*}}([[TAG2]],
# CHECK:         hlcf.if.elifcond.yield
# CHECK:       } then {
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 3
# CHECK:         hlcf.yield
# CHECK:       } else {
# CHECK:         hlcf.yield
# CHECK:       }
def match_color_complex(tc: Tuple[Color, Int]):
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match tc:
    case (Color.red, 0):
        case_callee[0]()
    case (Color.green, 0):
        case_callee[1]()
    case (Color.red, 4):
        case_callee[2]()
    case (Color.blue, _):
        case_callee[3]()

# CHECK-LABEL: lit.fn @"match_var_and_ref_binding
def match_var_and_ref_binding(value: String, mut mutString: String):
    # `var x` copies the borrowed subject into an owned binding that can be mutated.
    # CHECK:       [[X:%.*]] = lit.var.decl "x" var
    # CHECK:       lit.call {{.*}}@"__init__(copy:::String)"{{.*}}(%value, [[X]])
    # CHECK:       lit.call {{.*}}@"__iadd__{{.*}}([[X]],
    # CHECK:       lit.call {{.*}}@"byte_length(
    match value:
    case var x:
        x += "x"
        _ = x.byte_length()

    # `ref y` stores a reference to the subject; no copy.
    # CHECK:       [[Y:%.*]] = lit.var.decl "y" ref
    # CHECK:       lit.ref.store %value, [[Y]]
    # CHECK:       lit.call {{.*}}@"byte_length(
    match value:
    case ref y:
        _ = y.byte_length()

    # `ref z` maintains the mutability of the subject.
    # CHECK:       [[Z:%.*]] = lit.var.decl "z" ref
    # CHECK:       lit.ref.store %mutString, [[Z]]
    # CHECK:       lit.call {{.*}}@"__iadd__{{.*}}(
    match mutString:
    case ref z:
        z += "x"


# Tuple patterns with nested var bindings (from the pattern-matching proposal).
def match_inspect_point(point: Tuple[Int, Int]):
    match point:
    case (0, 0):
        case_callee[0]()
    case (var x, 0):
        case_callee[1]()
    case (0, var y):
        case_callee[2]()
    case (var x, var y):
        case_callee[3]()


# CHECK-LABEL: lit.fn @"match_as_pattern
def match_as_pattern(value: String):
    # `as` binds a ref to the whole subject, never a copy.
    # CHECK:       [[S:%.*]] = lit.var.decl "s" ref
    # CHECK:       lit.ref.store %value, [[S]]
    # CHECK-NOT:   lit.call {{.*}}@"__init__(copy:::String)"
    # CHECK:       lit.call {{.*}}@"byte_length(
    match value:
    case _ as s:
        _ = s.byte_length()

    # Combined with a value pattern: equality runs first; binding is
    # materialized after the pattern succeeds.
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       [[T:%.*]] = lit.var.decl "t" ref
    # CHECK:       lit.ref.store %value, [[T]]
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match value:
    case "hello" as t:
        _ = t.byte_length()

    # Register-passable subjects cannot be `ref`; `as` uses `bind` instead.
    # CHECK:       [[X:%.*]] = lit.var.decl "x" bound
    # CHECK:       lit.ref.store {{.*}}, [[X]]
    # CHECK:       lit.call {{.*}}@"__add__(
    match 42:
    case _ as x:
        _ = x + 1

    # Bindings are materialized after pattern tests in each case region.
    # CHECK:       hlcf.match {
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       [[ORIGIN:%.*]] = lit.var.decl "origin" ref
    # CHECK:       lit.ref.store %point, [[ORIGIN]]
    # CHECK:       case {
    # CHECK:       hlcf.if %{{.*}} {
    # CHECK:       [[P:%.*]] = lit.var.decl "p" ref
    # CHECK:       lit.ref.store %point, [[P]]
    # CHECK:       lit.var.decl "x" var
    var point: Tuple[Int, Int] = (0, 0)
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match point:
    case (0, 0) as origin:
        _ = origin
        case_callee[0]()
    case (var x, 0) as p:
        _ = x
        _ = p
        case_callee[1]()

    # `as` can be combined with a guard. The guard itself can use the binding.
    # CHECK:       [[S:%.*]] = lit.var.decl "s" ref
    # CHECK:       lit.ref.store %value, [[S]]
    # CHECK:       [[GUARD:%.*]] = lit.access.scope readonly
    # CHECK:       [[R:%.*]] = lit.ref.load [[S]]
    # CHECK:       [[L0:%.*]] = lit.call {{.*}}@"byte_length({{.*}}([[R]])
    # CHECK:       [[L1:%.*]] = kgen.rebind [[L0]]
    # CHECK:       [[Z0:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
    # CHECK:       [[NE0:%.*]] = lit.call {{.*}}@"__ne__({{.*}}([[L1]], [[Z0]])
    # CHECK:       [[B0:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[NE0]])
    # CHECK-NEXT:  lit.access.yield [[B0]]
    # CHECK-NEXT:  }
    # CHECK-NEXT:  hlcf.if [[GUARD]] {
    # CHECK:       lit.call {{.*}}@"byte_length(
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match value:
    case _ as s if s.byte_length() != 0:
        _ = s.byte_length()


# CHECK-LABEL: lit.fn @"match_or_pattern_int
# CHECK-NEXT:    hlcf.match {
# CHECK-NEXT:      hlcf.match {
# CHECK-NEXT:        [[L0:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK-NEXT:        [[EQ0:%.*]] = lit.call {{.*}}@"__eq__({{.*}}(%x, [[L0]])
# CHECK-NEXT:        [[B0:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[EQ0]])
# CHECK-NEXT:        hlcf.if [[B0]] {
# CHECK-NEXT:          hlcf.yield
# CHECK-NEXT:        } else {
# CHECK-NEXT:          hlcf.match.next
# CHECK-NEXT:        }
# CHECK-NEXT:        hlcf.match.complete
# CHECK-NEXT:      }
# CHECK-NEXT:      case {
# CHECK-NEXT:        [[L1:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 1}>
# CHECK-NEXT:        [[EQ1:%.*]] = lit.call {{.*}}@"__eq__({{.*}}(%x, [[L1]])
# CHECK-NEXT:        [[B1:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[EQ1]])
# CHECK-NEXT:        hlcf.if [[B1]] {
# CHECK-NEXT:          hlcf.yield
# CHECK-NEXT:        } else {
# CHECK-NEXT:          hlcf.match.next
# CHECK-NEXT:        }
# CHECK-NEXT:        hlcf.match.complete
# CHECK-NEXT:      } else {
# CHECK-NEXT:        hlcf.match.next
# CHECK-NEXT:      }
# CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 0
# CHECK-NEXT:      hlcf.match.complete
# CHECK-NEXT:    }
# CHECK-NEXT:    case {
# Or-alternatives are flattened into one nested match (not recursively nested).
# CHECK:         hlcf.match {
# CHECK:           kgen.param.constant: !Int = <{:scalar<index> 0}>
# CHECK:           hlcf.if %{{.*}} {
# CHECK:             hlcf.yield
# CHECK:           } else {
# CHECK:             hlcf.match.next
# CHECK:           }
# CHECK:           hlcf.match.complete
# CHECK:         case {
# CHECK:           kgen.param.constant: !Int = <{:scalar<index> 1}>
# CHECK:           hlcf.if %{{.*}} {
# CHECK:             hlcf.yield
# CHECK:           } else {
# CHECK:             hlcf.match.next
# CHECK:           }
# CHECK:           hlcf.match.complete
# CHECK:         case {
# CHECK:           kgen.param.constant: !Int = <{:scalar<index> 2}>
# CHECK:           hlcf.if %{{.*}} {
# CHECK:             hlcf.yield
# CHECK:           } else {
# CHECK:             hlcf.match.next
# CHECK:           }
# CHECK:           hlcf.match.complete
# CHECK:         } else {
# CHECK:           hlcf.match.next
# CHECK:         }
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
# CHECK:         hlcf.match.complete
def match_or_pattern_int(x: Int):
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match x:
    case 0 | 1:
        case_callee[0]()
    case 0 | 1 | 2:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_or_pattern_tup
# CHECK:       hlcf.match {
# CHECK:         hlcf.match {
# CHECK:           lit.call {{.*}}@"__getitem_param__
# CHECK:           lit.call {{.*}}@"__eq__(
# CHECK:         hlcf.if %{{.*}} {
# CHECK:           hlcf.yield
# CHECK:         } else {
# CHECK:           hlcf.match.next
# CHECK:         }
# CHECK:           lit.call {{.*}}@"__getitem_param__
# CHECK:           lit.call {{.*}}@"__eq__(
# CHECK:         hlcf.if %{{.*}} {
# CHECK:           hlcf.yield
# CHECK:         } else {
# CHECK:           hlcf.match.next
# CHECK:         }
# CHECK:           hlcf.match.complete
# CHECK:         case {
# CHECK:           lit.call {{.*}}@"__getitem_param__
# CHECK:           lit.call {{.*}}@"__eq__(
# CHECK:         hlcf.if %{{.*}} {
# CHECK:           hlcf.yield
# CHECK:         } else {
# CHECK:           hlcf.match.next
# CHECK:         }
# CHECK:           lit.call {{.*}}@"__getitem_param__
# CHECK:           lit.call {{.*}}@"__eq__(
# CHECK:         hlcf.if %{{.*}} {
# CHECK:           hlcf.yield
# CHECK:         } else {
# CHECK:           hlcf.match.next
# CHECK:         }
# CHECK:           hlcf.match.complete
# CHECK:         } else {
# CHECK:           hlcf.match.next
# CHECK:         }
# CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 2
# CHECK:         hlcf.match.complete
def match_or_pattern_tup(point: Tuple[Int, Int]):
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match point:
    case (0, 0) | (1, 1):
        case_callee[2]()


# CHECK-LABEL: lit.fn @"match_or_pattern_bind
def match_or_pattern_bind(var point: Tuple[Int, Int]):
    # Shared temp VarDecl before the nested or-match; each arm stores into it.
    # CHECK:       [[X:%.*]] = lit.var.decl "x" var
    # CHECK:       hlcf.match {
    # CHECK:       lit.ref.store {{.*}}, [[X]]
    # CHECK:       lit.ref.store {{.*}}, [[X]]
    # CHECK:       lit.var.decl "x" var
    # CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 3
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match point:
    case (0, var x) | (var x, 1):
        _ = x
        case_callee[3]()

    # Same with `ref` bindings.
    # CHECK:       [[RX:%.*]] = lit.var.decl "x" ref
    # CHECK:       hlcf.match {
    # CHECK:       lit.ref.store {{.*}}, [[RX]]
    # CHECK:       lit.ref.store {{.*}}, [[RX]]
    # CHECK:       lit.var.decl "x" ref
    # CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 4
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match point:
    case (2, ref x) | (ref x, 3):
        _ = x
        case_callee[4]()


# CHECK-LABEL: lit.fn @"test_or_MOCO_4953
def test_or_MOCO_4953(var a: Optional[Int]):
    # The subject is materialized once before the alternatives, so both
    # payload references have the same live origin and initialize one binding.
    # CHECK:       [[X:%.*]] = lit.var.decl "x" ref : !lit.ref<!lit.ref<!Int, [[COMMON_ORIGIN:.*]]>, mut
    # CHECK:       lit.ref.store {{.*}}, [[X]] : <!lit.ref<!Int, [[COMMON_ORIGIN]]>, mut
    # CHECK:       lit.ref.store {{.*}}, [[X]] : <!lit.ref<!Int, [[COMMON_ORIGIN]]>, mut
    # CHECK:       lit.var.decl "x" ref
    match (a, a):
    case (.some(x), .none) | (.none, .some(x)):
        _ = x
    case _:
        pass


# CHECK-LABEL: lit.fn @"match_optional_product_concluding
# MOCO-4945
def match_optional_product_concluding(
    a: Tuple[Optional[Int], Optional[Int]]
) -> Int:
    # Covering every constructor pair makes each residual match conclusive.
    # Each dimension only tests `some`; `none` is its exclusive complement.
    # CHECK:       _get_enum_discriminant
    # CHECK:       @"__eq__(::SIMD
    # CHECK:       _get_enum_discriminant
    # CHECK:       @"__eq__(::SIMD
    # CHECK:       lit.return
    # CHECK:       lit.return
    # CHECK:       _get_enum_discriminant
    # CHECK:       @"__eq__(::SIMD
    # CHECK:       lit.return
    # CHECK:       lit.return
    # CHECK-NOT:   _get_enum_discriminant
    # CHECK-NOT:   @"__eq__(::SIMD
    # CHECK:       lit.end_fn
    match a:
    case (.some(x), .some(y)):
        return 1
    case (.some(x), .none):
        return 2
    case (.none, .some(y)):
        return 3
    case (.none, .none):
        return 4


@fieldwise_init
struct Vec3:
    var x: Int
    var y: Int
    var z: Int


# CHECK-LABEL: lit.fn @"match_vec3
def match_vec3(v: Vec3):
    # Keyword field patterns: project each named field and match it.
    # CHECK:       lit.ref.struct.ger {{.*}}[x]
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       lit.ref.struct.ger {{.*}}[y]
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       lit.ref.struct.ger {{.*}}[z]
    # CHECK:       lit.call {{.*}}@"__eq__(
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match v:
    case Vec3(x=0, y=0, z=0):
        case_callee[0]()

    # Bindings are materialized after field tests. `_` does not project.
    # CHECK:       lit.ref.struct.ger {{.*}}[x]
    # CHECK:       lit.ref.struct.ger {{.*}}[y]
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       [[X:%.*]] = lit.var.decl "x" var
    # CHECK:       lit.ref.store {{.*}}, [[X]]
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match v:
    case Vec3(x=var x, y=0, z=_):
        _ = x
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_list
def match_list(values: List[Int]):
    # Fixed-length list patterns test the length before indexing.
    # CHECK:       [[MIN:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 2}>
    # CHECK-NEXT:  [[EXACT:%.*]] = kgen.param.constant: !Bool = <{:scalar<bool> true}>
    # CHECK:       [[LENGTH_MATCHES:%.*]] = lit.call {{.*}}@"list_length_matches{{.*}}(%values, [[MIN]], [[EXACT]])
    # CHECK:       hlcf.if
    # CHECK:         [[ZERO:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
    # CHECK:         lit.call {{.*}}@List::@"__getitem__{{.*}}(%values, [[ZERO]])
    match values:
    case [0, value]:
        _ = value
        case_callee[0]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_starred_list
def match_starred_list(values: List[Int]):
    # A starred pattern accepts its minimum length and extracts the middle
    # through ContiguousSlice subscripting.
    # CHECK:       [[MIN:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 2}>
    # CHECK-NEXT:  [[INEXACT:%.*]] = kgen.param.constant: !Bool = <{:scalar<bool> false}>
    # CHECK:       lit.call {{.*}}@"list_length_matches{{.*}}(%values, [[MIN]], [[INEXACT]])
    # CHECK:       lit.call {{.*}}@List::@"__len__
    # CHECK:       lit.call {{.*}}@List::@"__getitem__{{.*ContiguousSlice}}
    match values:
    case [first, *middle, last]:
        _ = first
        _ = middle
        _ = last
        case_callee[0]()
    case _:
        case_callee[1]()


@fieldwise_init
struct ListElement(Copyable):
    var f0: Int
    var f1: Int


# Subpatterns of a list pattern match against the type `__getitem__` returns.
# CHECK-LABEL: lit.fn @"match_list_structured_elements
def match_list_structured_elements(values: List[ListElement]):
    # CHECK:       [[ZERO:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
    # CHECK:       [[ELT:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}(%values, [[ZERO]])
    # CHECK:       lit.ref.struct.ger [[ELT]][f0]
    # CHECK:       lit.ref.struct.ger [[ELT]][f1]
    match values:
    case [{f0 = 1, f1 = x}]:
        _ = x
        case_callee[0]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_starred_list_structured_elements
def match_starred_list_structured_elements(
    values: List[Tuple[Int, Int]], nested: List[List[Int]]
):
    # CHECK:       lit.call {{.*}}@List::@"__len__
    # CHECK:       lit.call {{.*}}@List::@"__getitem__
    match values:
    case [(a, _), *_, (_, b)]:
        _ = a + b
        case_callee[0]()
    case _:
        case_callee[1]()

    # CHECK:       lit.call {{.*}}@List::@"__getitem__{{.*}}(%nested,
    # CHECK:       lit.call {{.*}}@"list_length_matches
    match nested:
    case [[x, y], *_]:
        _ = x + y
        case_callee[0]()
    case _:
        case_callee[1]()


# A list pattern nested in a tuple pattern matches the element of the tuple.
# CHECK-LABEL: lit.fn @"match_list_in_tuple
def match_list_in_tuple(value: Tuple[List[Int], Int]):
    # CHECK:       [[LIST:%.*]] = lit.call {{.*}}@Tuple::@"__getitem_param__{{.*}}(%value)
    # CHECK:       lit.call {{.*}}@"list_length_matches{{.*}}([[LIST]],
    # CHECK:       lit.call {{.*}}@List::@"__getitem__{{.*}}([[LIST]],
    # CHECK:       lit.call {{.*}}@List::@"__getitem__{{.*}}([[LIST]],
    # CHECK:       lit.call {{.*}}@Tuple::@"__getitem_param__{{.*}}(%value)
    match value:
    case ([a, b], c):
        _ = a + b + c
        case_callee[0]()
    case _:
        case_callee[1]()


struct LengthOnly(Sized):
    def __len__(self) -> Int:
        return 2


# Wildcard elements are never read, so the subject needs no `__getitem__`.
# CHECK-LABEL: lit.fn @"match_list_wildcards_without_getitem
def match_list_wildcards_without_getitem(value: LengthOnly):
    # CHECK:       lit.call {{.*}}@"list_length_matches
    # CHECK-NOT:   __getitem__
    # CHECK:       lit.end_fn
    match value:
    case [_, _]:
        case_callee[0]()
    case [_, *_]:
        case_callee[1]()
    case _:
        case_callee[2]()


@fieldwise_init
struct CustomElement(Copyable):
    var value: Int


@fieldwise_init
struct CustomSlice(Copyable):
    var start: Int
    var end: Int


struct CustomCollection(Sized):
    def __len__(self) -> Int:
        return 3

    def __getitem__(self, index: Int) -> CustomElement:
        return CustomElement(index)

    def __getitem__(self, slice: ContiguousSlice) -> CustomSlice:
        return CustomSlice(0, 0)


# Element and slice subpatterns match the types the collection's own
# `__getitem__` overloads return.
# CHECK-LABEL: lit.fn @"match_custom_collection_projections
def match_custom_collection_projections(value: CustomCollection):
    # CHECK:       lit.call {{.*}}@CustomCollection::@"__getitem__(match::CustomCollection,::SIMD{{.*}}"[imm *"value`", mut *"[[FIRST:__call_result_tmp__`[0-9]+]]"]
    # CHECK:       lit.ref.struct.ger %{{.*}}[value] : <!CustomElement, mut *"[[FIRST]]">
    # CHECK:       lit.call {{.*}}@CustomCollection::@"__getitem__(match::CustomCollection,::ContiguousSlice)"[imm *"value`", mut *"[[SLICE:__call_result_tmp__`[0-9]+]]"]
    # CHECK:       lit.ref.struct.ger %{{.*}}[start] : <!CustomSlice, mut *"[[SLICE]]">
    # CHECK:       lit.call {{.*}}@CustomCollection::@"__len__
    # CHECK:       lit.call {{.*}}@CustomCollection::@"__getitem__(match::CustomCollection,::SIMD
    match value:
    case [CustomElement(value=0), *CustomSlice(start=s, end=_), CustomElement(value=e)]:
        _ = s + e
        case_callee[0]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"match_nested_list_bindings
def match_nested_list_bindings(mut nested: List[List[String]]):
    # CHECK:       [[INNER:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}(%nested,
    # CHECK:       lit.call {{.*}}@"list_length_matches{{.*}}"[muttoimm *"nested`"["element"]]
    # CHECK:       [[FIRST:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}([[INNER]],
    # CHECK:       [[SECOND:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}([[INNER]],
    # CHECK:       %first = lit.var.decl "first" ref : !lit.ref<!lit.ref<!String, mut *"nested`"["element"]["element"]>
    # CHECK:       lit.ref.store [[FIRST]], %first
    # CHECK:       %second = lit.var.decl "second" var : !lit.ref<!String
    # CHECK:       [[SECOND_IMM:%.*]] = lit.ref.immut [[SECOND]]
    # CHECK:       lit.call @std::@builtin::@stubs::@String::@"__init__(copy:::String)"{{.*}}([[SECOND_IMM]], %second)
    match nested:
    case [[ref first, var second], *_]:
        first = second
        case_callee[0]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"list_patterns_in_statements
def list_patterns_in_statements(
    nested: List[List[Int]], values: List[ListElement]
) -> Int:
    # CHECK:       [[IF_INNER:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}(%nested,
    # CHECK:       lit.call {{.*}}@List::@"__getitem__{{.*}}([[IF_INNER]],
    # CHECK:       %x = lit.var.decl "x" ref
    # CHECK:       lit.loop {
    # CHECK:       [[WHILE_ELT:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}(%values,
    # CHECK:       lit.ref.struct.ger [[WHILE_ELT]][f0]
    # CHECK:       lit.ref.struct.ger [[WHILE_ELT]][f1]
    # CHECK:       %z = lit.var.decl "z" ref
    # CHECK:       [[GUARD_INNER:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}(%nested,
    # CHECK:       [[Z:%.*]] = lit.call {{.*}}@List::@"__getitem__{{.*}}([[GUARD_INNER]],
    # CHECK:       [[Z_REF:%.*]] = kgen.rebind [[Z]]
    # CHECK:       lit.ref.store [[Z_REF]], %z
    if case [[x, _], *_] = nested:
        _ = x
    while case [{f0 = 1, f1 = y}, *_] = values:
        _ = y
        break
    guard case [_, [z]] = nested else:
        return 0
    return z


# CHECK-LABEL: lit.fn @"match_optional_refined_payload
def match_optional_refined_payload(opt: Optional[Int]):
    # `some(0)` only covers one payload value; the following `some(n)` remains
    # reachable and covers the rest of the constructor.
    # CHECK-NEXT:  [[DISC:%.*]] = lit.call {{.*}}@"_get_enum_discriminant{{.*}}(%opt)
    # CHECK-NEXT:  [[TAG:%.*]] = kgen.rebind [[DISC]]
    # CHECK-NEXT:  [[SOME:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 1}>
    # CHECK-NEXT:  [[IS_SOME:%.*]] = lit.call {{.*}}@"__eq__({{.*}}([[TAG]], [[SOME]])
    # CHECK-NEXT:  [[SOME_COND:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[IS_SOME]])
    # CHECK-NEXT:  hlcf.if [[SOME_COND]] {
    # CHECK-NEXT:    [[PAYLOAD_TUPLE:%.*]] = lit.call {{.*}}@"_unsafe_get_enum_payload{{.*}}(%opt)
    # CHECK-NEXT:    [[STORAGE:%.*]] = lit.ref.struct.ger [[PAYLOAD_TUPLE]][_mlir_value]
    # CHECK-NEXT:    [[PAYLOAD:%.*]] = lit.ref.struct.ger [[STORAGE]][idx 0] : {{.*}} -> <!Int,
    # CHECK-NEXT:    [[VALUE:%.*]] = lit.ref.load [[PAYLOAD]]
    # CHECK-NEXT:    [[ZERO:%.*]] = kgen.param.constant: !Int = <{:scalar<index> 0}>
    # CHECK-NEXT:    [[IS_ZERO:%.*]] = lit.call {{.*}}@"__eq__({{.*}}([[VALUE]], [[ZERO]])
    # CHECK-NEXT:    [[ZERO_COND:%.*]] = lit.call {{.*}}@"__mlir_bool__(::Bool)"([[IS_ZERO]])
    # CHECK-NEXT:    hlcf.if [[ZERO_COND]] {
    # CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK-NEXT:      hlcf.yield
    # CHECK-NEXT:    } else {
    # CHECK-NEXT:      [[N:%.*]] = lit.var.decl "n" ref
    # CHECK-NEXT:      lit.ref.store [[PAYLOAD]], [[N]]
    # CHECK-NEXT:      lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK-NEXT:      hlcf.yield
    # CHECK-NEXT:    }
    # CHECK-NEXT:    hlcf.yield
    # CHECK-NEXT:  } else {
    # CHECK-NEXT:    lit.call {{.*}}@"case_callee{{.*}}<index> 2
    # CHECK-NEXT:    hlcf.yield
    # CHECK-NEXT:  }
    match opt:
    case .some(0):
        case_callee[0]()
    case .some(n):
        case_callee[1]()
    case .none:
        case_callee[2]()


struct SomeLinearType(Movable):
    def __init__(out self): pass
    # Explicit move ctor so we can see where it happens.
    def __init__(out self, *, deinit move: Self): pass
    def consume(deinit self): pass

    def __eq__(self, other: Self) -> Bool:
        return False


def use(imm value: SomeLinearType):
    pass


def make_linear_optional() -> Optional[SomeLinearType]:
    return SomeLinearType()


def make_linear_tuple() -> Tuple[SomeLinearType, SomeLinearType]:
    return (SomeLinearType(), SomeLinearType())


# CHECK-LABEL: lit.fn @"match_rvalue_tuple_var_binding
# CHECK:          [[STORAGE:%.*]] = lit.ref.struct.ger {{.*}}[_mlir_value]
# CHECK-NEXT:     [[X_SOURCE:%.*]] = lit.ref.struct.ger [[STORAGE]][idx 0]
# CHECK:          [[X:%.*]] = lit.var.decl "anonymous*" synth
# CHECK:          {{.*}}@"__init__(move{{.*}}([[X_SOURCE]], [[X]]
# CHECK:          [[UNBOUND_SOURCE:%.*]] = lit.ref.struct.ger [[STORAGE]][idx 1]
# CHECK:          [[UNBOUND:%.*]] = lit.var.decl "anonymous*" synth
# CHECK:          {{.*}}@"__init__(move{{.*}}([[UNBOUND_SOURCE]], [[UNBOUND]]
# CHECK:          lit.ownership.mark_destroyed
# CHECK-NOT:      lit.var.decl "x" var
# CHECK:          lit.ownership.use [[X]]
# CHECK:          {{.*}}@"consume{{.*}}([[X]])
# CHECK-NOT:      lit.memcpy
def match_rvalue_tuple_var_binding():
    match make_linear_tuple():
    case (var x, _):
        x^.consume()


def make_nested_linear_tuple() -> Tuple[
    Tuple[SomeLinearType, SomeLinearType], SomeLinearType
]:
    return (
        (SomeLinearType(), SomeLinearType()),
        SomeLinearType(),
    )


def match_rvalue_nested_tuple_var_binding():
    match make_nested_linear_tuple():
    case ((var x, _), _):
        x^.consume()


def match_rvalue_nested_tuple_after_failed_case(a: SomeLinearType):
    match make_nested_linear_tuple():
    case ((== a, _), _):
        use(a)
    case ((_, var x), var y):
        x^.consume()
        y^.consume()


def match_rvalue_nested_register_tuple(
    var value: Tuple[Tuple[Int, Int], SomeLinearType],
) -> Int:
    match value^:
    case ((var x, _), _):
        return x


@fieldwise_init
struct LinearFieldPair(Movable):
    var first: SomeLinearType
    var second: SomeLinearType


def match_rvalue_struct_field(var pair: LinearFieldPair):
    match pair^:
    case LinearFieldPair(first=var x):
        x^.consume()


union LinearUnion(Movable):
    case pair(SomeLinearType, SomeLinearType)


def match_rvalue_union_payload(var value: LinearUnion):
    match value^:
    case .pair(var a, var b):
        a^.consume()
        b^.consume()


# A final `var` binding can take an rvalue match subject. Earlier immutable
# bindings only borrow it.
# CHECK-LABEL: lit.fn @"match_rvalue_var_binding
# CHECK-NEXT:    lit.ownership.use %arg
# CHECK-NEXT:    hlcf.match {
# CHECK-NEXT:      [[BORROWED_ARG:%.*]] = lit.ref.immut %arg
# CHECK-NEXT:      {{.*}}@"__eq__{{.*}}([[BORROWED_ARG]], %a)
# CHECK:           hlcf.match.complete
# CHECK-NEXT:    }
# CHECK-NEXT:    case {
# CHECK-NEXT:      lit.ownership.use %arg
# CHECK-NEXT:      {{.*}}@"consume{{.*}}(%arg)
def match_rvalue_var_binding(var arg: SomeLinearType, a: SomeLinearType):
    match arg^:
    case == a:
        use(a)
    case var x:
        x^.consume()


# CHECK-LABEL: lit.fn @"if_case_rvalue_optional_var_binding
# CHECK-NEXT:    hlcf.match {
# CHECK-NEXT:      [[SUBJECT:%.*]] = lit.var.decl "__call_result_tmp__" synth
# CHECK-NEXT:    {{.*}}@"make_linear_optional{{.*}}([[SUBJECT]])
# CHECK-NEXT:    hlcf.match {
# CHECK-NEXT:      [[TAG_REF:%.*]] = lit.ref.immut [[SUBJECT]]
# CHECK-NEXT:      [[TAG:%.*]] = lit.call {{.*}}@"_get_enum_discriminant{{.*}}([[TAG_REF]])
# CHECK-NEXT:      [[REBIND:%.*]] = kgen.rebind [[TAG]]
# CHECK-NEXT:      [[SOME:%.*]] = kgen.param.constant
# CHECK-NEXT:      [[IS_SOME:%.*]] = lit.call {{.*}}@"__eq__{{.*}}([[REBIND]], [[SOME]])
# CHECK-NEXT:      [[COND:%.*]] = lit.call {{.*}}@"__mlir_bool{{.*}}([[IS_SOME]])
# CHECK-NEXT:      hlcf.if [[COND]] {
# CHECK-NEXT:        hlcf.yield
# CHECK-NEXT:      } else {
# CHECK-NEXT:        hlcf.match.next
# CHECK-NEXT:      }
# CHECK-NEXT:      [[PAYLOAD_REF:%.*]] = lit.ref.immut [[SUBJECT]]
# CHECK-NEXT:      [[PAYLOAD_TUPLE:%.*]] = lit.call {{.*}}@"_unsafe_get_enum_payload{{.*}}([[PAYLOAD_REF]])
# CHECK-NEXT:      [[STORAGE:%.*]] = lit.ref.struct.ger [[PAYLOAD_TUPLE]][_mlir_value]
# CHECK-NEXT:      {{%.*}} = lit.ref.struct.ger [[STORAGE]][idx 0]
# CHECK-NEXT:      [[CONSUMING_STORAGE:%.*]] = lit.ref.struct.ger [[PAYLOAD_TUPLE]][_mlir_value]
# CHECK-NEXT:      [[CONSUMING_ELEMENT:%.*]] = lit.ref.struct.ger [[CONSUMING_STORAGE]][idx 0]
# CHECK-NEXT:      [[CONSUMING_ELEMENT_PTR:%.*]] = lit.ref.to_pointer [[CONSUMING_ELEMENT]]
# CHECK-NEXT:      [[CONSUMING_PAYLOAD:%.*]] = lit.ref.from_pointer [[CONSUMING_ELEMENT_PTR]] "(pattern child)" end_uninit : {{.*}}"pattern_child`
# CHECK-NEXT:      [[OWNED_PAYLOAD:%.*]] = lit.var.decl "anonymous*" synth
# CHECK-NEXT:      {{.*}} = lit.call {{.*}}__init__{{.*}}[[CONSUMING_PAYLOAD]], [[OWNED_PAYLOAD]]
# CHECK-NEXT:      lit.ownership.mark_consumed [[SUBJECT]]
# CHECK-NEXT:      lit.ownership.use [[OWNED_PAYLOAD]]
# CHECK-NEXT:      {{.*}}@"consume{{.*}}([[OWNED_PAYLOAD]])
# CHECK-NEXT:      hlcf.match.complete
# CHECK-NEXT:    } else {
# CHECK-NEXT:      hlcf.match.next
# CHECK-NEXT:    }
# CHECK-NEXT:    hlcf.match.complete
# CHECK-NEXT:    } else {
# CHECK-NEXT:      hlcf.yield
# CHECK-NEXT:    }
def if_case_rvalue_optional_var_binding():
    if case .some(var x) = make_linear_optional():
        x^.consume()
    else:
        pass


# CHECK-LABEL: lit.fn @"return_rvalue_optional_payload
# CHECK:      [[SUBJECT:%.*]] = lit.var.decl "__call_result_tmp__" synth
# CHECK:      [[OWNED_PAYLOAD:%.*]] = lit.var.decl "anonymous*" synth
# CHECK:      {{.*}}@"__init__(move{{.*}}, [[OWNED_PAYLOAD]]
# CHECK:      lit.ownership.mark_consumed [[SUBJECT]]
# CHECK-NOT:  lit.ownership.mark_destroyed [[SUBJECT]]
# CHECK:      {{.*}}@"__init__(move{{.*}}([[OWNED_PAYLOAD]]
def return_rvalue_optional_payload() -> SomeLinearType:
    match make_linear_optional():
    case .some(var payload):
        return payload^
    case .none:
        return SomeLinearType()


# CHECK-LABEL: lit.fn @"match_optional
def match_optional(opt: Optional[Int], mut mut_opt: Optional[Int]):
    # Immutable Optional: `some` is tested and `none` is its exclusive
    # complement. `some`'s then-region projects the payload.
    # CHECK:       lit.call {{.*}}@"_get_enum_discriminant{{.*}}[imm *"opt`
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       hlcf.if %{{.*}} {
    # CHECK:         lit.call {{.*}}@"_unsafe_get_enum_payload{{.*}}(%opt)
    # CHECK:         [[ELT:%.*]] = lit.var.decl "elt" ref
    # CHECK:         lit.ref.store {{.*}}, [[ELT]]
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:       } else {
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:       }
    match opt:
    case Optional.some(ref elt):
        _ = elt
        case_callee[0]()
    case Optional.none:
        case_callee[1]()

    # Mutable Optional: discriminant is read immutably (muttoimm); payload
    # projection keeps the mut origin so `ref` bindings can mutate.
    # CHECK:       lit.ref.immut %mut_opt
    # CHECK:       lit.call {{.*}}@"_get_enum_discriminant{{.*}}[muttoimm *"mut_opt`
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       hlcf.if %{{.*}} {
    # CHECK:         lit.call {{.*}}@"_unsafe_get_enum_payload{{.*}}(%mut_opt)
    # CHECK:         [[MELT:%.*]] = lit.var.decl "elt" ref
    # CHECK:         lit.ref.store {{.*}}, [[MELT]]
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 2
    # CHECK:       } else {
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 3
    # CHECK:       }
    match mut_opt:
    case Optional.some(ref elt):
        _ = elt
        case_callee[2]()
    case Optional.none:
        case_callee[3]()

    # Matching with inferred base also work.
    match opt:
    case .some(ref elt):
        case_callee[0]()
    case ((.none)):  # Extra parens are fine of course.
        case_callee[1]()
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case .some:  # just check the tag, don't bind the value.
        case_callee[2]()


# Owned Optional: `ref` into the payload keeps the subject's mut origin, so
# mutating through the binding writes back into `a`.
# CHECK-LABEL: lit.fn @"testLValueMutableMatch
def testLValueMutableMatch(var a: Optional[Int]):
    # Discriminant is read immutably; payload projection stays mut on `"a`.
    # CHECK:       [[A:%.*]] = lit.var.decl "a" arg
    # CHECK:       lit.ref.immut [[A]]
    # CHECK:       lit.call {{.*}}@"_get_enum_discriminant{{.*}}[muttoimm *"a`
    # CHECK:       lit.call {{.*}}@"__eq__(
    # CHECK:       hlcf.if %{{.*}} {
    # CHECK:         hlcf.yield
    # CHECK:       } else {
    # CHECK:         hlcf.match.next
    # CHECK:       }
    # CHECK:       lit.call {{.*}}@"_unsafe_get_enum_payload{{.*}}([[A]])
    # CHECK:       [[VALUE:%.*]] = lit.var.decl "value" ref
    # CHECK:       lit.ref.store {{.*}}, [[VALUE]]
    # CHECK:       lit.call {{.*}}@"__iadd__{{.*}}[mut *"a`
    match a: # expected-warning {{'match' is not exhaustive; missing case for 'none'}}
    case .some(ref value):
        value += 1

# Bool ladder is one `hlcf.if` (no enclosing match: nothing follows it).
# `True` is tested and `False` is its exclusive complement.
# The tuple ladder folds `(_, y_elt)` into the elif else of `y[0] == True`.
# CHECK-LABEL: lit.fn @"testMatchLadder
def testMatchLadder(x: Bool, y: Tuple[Bool, Int]):
    # CHECK:       lit.call {{.*}}@"__eq__(::Bool,::Bool)"(%x,
    # CHECK:       hlcf.if %{{.*}} {
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:         hlcf.yield
    # CHECK:       } else {
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:       }
    match x:
    case True:
        case_callee[0]()
    case False:
        case_callee[1]()

    # `(True, _)` is decided by y[0]; `(_, y_elt)` is the exclusive else.
    # The catch-all is concluding, so the nested match else is unreachable.
    # CHECK:       lit.ref.store %y,
    # CHECK:       lit.call {{.*}}@"__getitem_param__
    # CHECK:       lit.call {{.*}}@"__eq__(::Bool,::Bool)"(
    # CHECK:       hlcf.if %{{.*}} {
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:         hlcf.yield
    # CHECK:       } else {
    # CHECK-NOT:     hlcf.match {
    # CHECK:         lit.call {{.*}}@"__getitem_param__
    # CHECK:         [[Y_ELT:%.*]] = lit.var.decl "y_elt" ref
    # CHECK:         lit.ref.store {{.*}}, [[Y_ELT]]
    # CHECK:         lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:         hlcf.yield
    # CHECK:       }
    match y:
    case (True, _):
        case_callee[0]()
    case (_, y_elt):
        case_callee[1]()


# ===----------------------------------------------------------------------=== #
# comptime match
# ===----------------------------------------------------------------------=== #

# CHECK-LABEL: lit.fn @"comptime_match_wildcard
def comptime_match_wildcard[x: Int]():
    # Irrefutable `case _` emits the body with no comptime.if.
    # CHECK-NOT: hlcf.comptime.if
    # CHECK:     lit.call {{.*}}@"case_callee{{.*}}<index> 0
    comptime match x:
    case _:
        case_callee[0]()


# CHECK-LABEL: lit.fn @"comptime_match_literals
def comptime_match_literals[x: Int]():
    # CHECK:      hlcf.comptime.if {{.*}}identical{{.*}}#lit.struct.extract<:!Int x, "_mlir_value">{{.*}}0{{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } elif {{.*}}identical{{.*}}#lit.struct.extract<:!Int x, "_mlir_value">{{.*}}-1{{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 3
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } elif {{.*}}identical{{.*}}#lit.struct.extract<:!Int x, "_mlir_value">{{.*}}1{{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 2
    # CHECK:        hlcf.comptime.yield
    # CHECK:      }
    comptime match x:
    case 0:
        case_callee[0]()
    case -1:
        case_callee[3]()
    case 1:
        case_callee[1]()
    case _:
        case_callee[2]()


# CHECK-LABEL: lit.fn @"match_explicit_values
def match_explicit_values(
    value: Int, expected: Int, pair: Tuple[Int, Int]
):
    # A prefix-equality pattern compares against an existing value instead of
    # introducing a binding.
    # CHECK:       kgen.param.constant: !Int = <{:scalar<index> 0}>
    # CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 6
    # CHECK:       lit.call {{.*}}@"__eq__(::SIMD{{.*}}(%value, %expected)
    # CHECK:       lit.call {{.*}}@"case_callee{{.*}}<index> 0
    match value:
    case 0:
        case_callee[6]()
    case == expected:
        case_callee[0]()
    case _:
        case_callee[1]()

    # It composes with structural patterns.
    # CHECK:       lit.ref.store %pair,
    # CHECK:       lit.call {{.*}}@"__getitem_param__
    # CHECK:       lit.call {{.*}}@"__eq__(::SIMD
    match pair:
    case (_, == expected):
        case_callee[2]()
    case _:
        case_callee[3]()

    # The expected value can be computed by an arbitrary expression.
    # CHECK:       lit.call {{.*}}@"__add__(
    # CHECK:       lit.call {{.*}}@"__eq__(::SIMD
    match value:
    case == (expected + 1):
        case_callee[4]()
    case _:
        case_callee[5]()


# CHECK-LABEL: lit.fn @"comptime_match_type
def comptime_match_type[T: AnyType]():
    # Types are values, so explicit value patterns can distinguish them
    # without interpreting bare identifiers as constants.
    # CHECK:      hlcf.comptime.if {{.*}}identical(:!AnyType T, !Int){{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:      } elif {{.*}}identical(:!AnyType T, !String){{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:      } else {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 2
    # CHECK:      }
    comptime match T:
    case == Int:
        case_callee[0]()
    case == String:
        case_callee[1]()
    case _:
        case_callee[2]()


# CHECK-LABEL: lit.fn @"comptime_match_bool
def comptime_match_bool[flag: Bool]():
    # True/False cover Bool, so the else is sealed with `hlcf.unreachable`.
    # CHECK:      hlcf.comptime.if {{.*}}__eq__{{.*}}flag{{.*}}{:scalar<bool> true}{{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } elif {{.*}}__eq__{{.*}}flag{{.*}}{:scalar<bool> false}{{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        hlcf.unreachable
    # CHECK:      }
    comptime match flag:
    case True:
        case_callee[0]()
    case False:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"comptime_match_bool_unreachable_wildcard
def comptime_match_bool_unreachable_wildcard[flag: Bool]():
    # Trailing `_` is unreachable after True/False; body is parsed then sealed.
    # CHECK:      hlcf.comptime.if {{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } elif {{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        hlcf.unreachable
    # CHECK:      }
    comptime match flag:
    case True:
        case_callee[0]()
    case False:
        case_callee[1]()
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        case_callee[2]()


# CHECK-LABEL: lit.fn @"comptime_match_or
def comptime_match_or[x: Int]():
    # Or-pattern lowers to cond(eq0, eq0, eq1) — same as comptime `or`.
    # CHECK:      hlcf.comptime.if cond({{.*}}identical{{.*}}x{{.*}}0{{.*}}, {{.*}}identical{{.*}}x{{.*}}0{{.*}}, {{.*}}identical{{.*}}x{{.*}}1{{.*}}) {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:        hlcf.comptime.yield
    # CHECK:      }
    comptime match x:
    case 0 | 1:
        case_callee[0]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"comptime_match_or_binding
def comptime_match_or_binding[x: Tuple[Int, Int]]():
    # Binding values are Cond-selected with the same cond as the or:
    #   or(c0, c1) = cond(c0, c0, c1)
    #   y          = cond(c0, y0, y1)  (different paths → Cond does not fold)
    # CHECK:      hlcf.comptime.if cond({{.*}}identical{{.*}}0{{.*}}, {{.*}}identical{{.*}}0{{.*}}, {{.*}}identical{{.*}}1{{.*}}) {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}cond(
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:        hlcf.comptime.yield
    # CHECK:      }
    comptime match x:
    case (0, y) | (y, 1):
        case_callee[y]()
    case _:
        case_callee[0]()


# CHECK-LABEL: lit.fn @"comptime_match_binding
def comptime_match_binding[x: Int]():
    # Bare binding is irrefutable: no comptime.if; `y` is a PValue alias of `x`.
    # CHECK-NOT: hlcf.comptime.if
    # CHECK:     lit.call {{.*}}@"case_callee{{.*}}<:!Int x>
    comptime match x:
    case y:
        case_callee[y]()


# CHECK-LABEL: lit.fn @"comptime_match_binding_guard
def comptime_match_binding_guard[x: Int]():
    # Binding is visible to the guard; bind-only pattern + guard → just guard.
    # CHECK:      hlcf.comptime.if {{.*}}__gt__{{.*}}x{{.*}}0{{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<:!Int x>
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:        hlcf.comptime.yield
    # CHECK:      }
    comptime match x:
    case y if y > 0:
        case_callee[y]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"comptime_match_literal_guard
def comptime_match_literal_guard[x: Int, flag: Bool]():
    # Value test AND guard.
    # CHECK:      hlcf.comptime.if cond({{.*}}identical{{.*}}x{{.*}}0{{.*}}, {{.*}}flag{{.*}}, {{.*}}identical{{.*}}x{{.*}}0{{.*}}) {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 0
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:        hlcf.comptime.yield
    # CHECK:      }
    comptime match x:
    case 0 if flag:
        case_callee[0]()
    case _:
        case_callee[1]()


# CHECK-LABEL: lit.fn @"comptime_match_literal_binding
def comptime_match_literal_binding[x: Int]():
    # `as` binding after a value test; binding aliases the subject in the body.
    # CHECK:      hlcf.comptime.if {{.*}}identical{{.*}}x{{.*}}0{{.*}} {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<:!Int x>
    # CHECK:        hlcf.comptime.yield
    # CHECK:      } else {
    # CHECK:        lit.call {{.*}}@"case_callee{{.*}}<index> 1
    # CHECK:        hlcf.comptime.yield
    # CHECK:      }
    comptime match x:
    case 0 as y:
        case_callee[y]()
    case _:
        case_callee[1]()


# Related to MOCO-5563
# CHECK-LABEL: lit.fn @"match_redundant_case
def match_redundant_case(a: Int) -> Int:
    # CHECK:      hlcf.match {
    # CHECK:        hlcf.if
    # CHECK-NEXT:     hlcf.yield
    # CHECK-NEXT:   } else {
    # CHECK-NEXT:     hlcf.match.next
    # CHECK-NEXT:   }
    # CHECK:        hlcf.match.complete
    # CHECK-NEXT: }
    # CHECK-NEXT: case {
    # CHECK-NEXT:   hlcf.match.next
    # CHECK-NEXT: }
    # CHECK-NEXT: case {
    # CHECK:        hlcf.if
    # CHECK-NEXT:     hlcf.yield
    # CHECK-NEXT:   } else {
    # CHECK-NEXT:     hlcf.match.next
    # CHECK-NEXT:   }
    # CHECK:        hlcf.match.complete
    # CHECK-NEXT: } else {
    # CHECK-NEXT:   hlcf.yield
    # CHECK-NEXT: }
    var t = 0
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match a:
    case -1:
        t = 1
    # expected-warning @+1 {{case is unreachable; '-1' is already covered by a previous case}}
    case -1:
        t = 2
    case 3:
        t = 3
    return t
