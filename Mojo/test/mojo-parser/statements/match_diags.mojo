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

# Checks:
# 1. Diagnose pattern shapes, bindings and exhaustiveness.
# 2. Reject invalid consuming and compile-time matches.

from std.builtin._enum import EnumLike


struct SomeLinearType(Movable):
    def __init__(out self):
        pass

    def __init__(out self, *, deinit move: Self):
        pass

    def consume(deinit self):
        pass


def match_guarded_var_binding_requires_copy(
    var value: SomeLinearType, somecond: Bool
):
    match value^:
    # A guard can fail and advance to the next case, so this binding must copy.
    # expected-error @+1 {{value of type 'SomeLinearType' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'}}
    case var x if somecond:
        x^.consume()
    case _:
        pass


def match_tuple_var_binding_requires_copy(
    pair: Tuple[SomeLinearType, SomeLinearType]
):
    # A borrowed tuple subject cannot transfer either element.
    match pair:
    # expected-error @+1 {{value of type 'SomeLinearType' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'}}
    case (var x, _):
        x^.consume()


def make_linear_pair() -> Tuple[SomeLinearType, SomeLinearType]:
    return SomeLinearType(), SomeLinearType()


def match_mixed_ref_var_binding_requires_copy():
    match make_linear_pair():
    # A reference binding keeps the temporary tuple storage alive.
    # expected-error @+1 {{value of type 'SomeLinearType' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'}}
    case (var value, ref reference):
        _ = reference


def match_guarded_tuple_var_binding_requires_copy(
    var pair: Tuple[SomeLinearType, SomeLinearType], somecond: Bool
):
    # A guard can reject the arm after the tuple pattern succeeds.
    match pair^:
    # expected-error @+1 {{value of type 'SomeLinearType' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'}}
    case (var x, _) if somecond:
        x^.consume()
    case _:
        pass


def match_bad_subject_skips_same_indent_cases():
    # expected-error @+1 {{use of unknown declaration 'no_such_subject'}}
    match no_such_subject:
    case 0:
        pass
    case 1 if True:
        pass
    # Recovery must resume here, not leave a dangling 'case' for the outer suite.
    # expected-error @+1 {{use of unknown declaration 'also_missing'}}
    _ = also_missing


def match_bad_subject_skips_indented_cases():
    # expected-error @+1 {{use of unknown declaration 'no_such_subject'}}
    match no_such_subject:
        case 0:
            pass
        case _:
            pass
    # expected-error @+1 {{use of unknown declaration 'also_missing'}}
    _ = also_missing


def match_missing_cases(x: Int):
    # expected-error @+1 {{'match' statement must have at least one 'case' block}}
    match x:

    match x:
    case foo(): # expected-error {{use of unknown declaration 'foo'}}
        pass

# expected-error @+1 {{'match' must be contained in a function}}
match 1:
    case 0:
        pass

def various_match_issues(a: Int, point: Tuple[Int, Int], value: String):
    match a:
    # expected-error @+1 {{expression is not a valid match pattern; use '==' to compare against its value}}
    case -(2):
        pass
    case _:
        pass

    match a:
    case 0:
        var x = 42
    case _:
        # expected-error @+1 {{use of unknown declaration 'x'}}
        _ = x

    match point:
    # expected-error @+1 {{cannot match value of 'Tuple[Int, Int]' of 2 elements against a pattern with 3 elements}}
    case (0, 0, 0):
        pass
    case _:
        pass

    match point:
    # expected-error @+2 {{invalid redefinition of 'x'}}
    # expected-note @+1 {{previous definition here}}
    case (var x, var x):
        pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass

    # Nested var/ref patterns should warn.
    match value:
    # expected-warning @+1 {{nested 'var' or 'ref' patterns are redundant, remove the outer pattern}}
    case var ref x:
        _ = x.byte_length()

    match value:
    # expected-warning @+1 {{nested 'var' or 'ref' patterns are redundant}}
    case ref var y:
        _ = y.byte_length()

    match a:
    # expected-error @+1 {{expected a name after 'as'}}
    case 0 as 1:
        pass
    case _:
        pass

    match point:
    # expected-error @+1 {{expected a name after 'as'}}
    case (0 as 1, 2):
        pass
    case _:
        pass

    match Int():
    case ref z:
        pass

    match a:
    # expected-error @+1 {{expected a tuple type to match against, got 'Int'}}
    case 0 | (1, 2):
        pass
    case _:
        pass


def match_or_pattern_binding_diags(var point: Tuple[Int, Int],
                                   mixed: Tuple[Int, String]):
    # Binding only on the left alternative.
    match point:
    # expected-error @+1 {{or-pattern alternatives must bind the same names; 'x' is bound in one alternative but not the other}}
    case (0, var x) | (1, 2):
        pass
    case _:
        pass

    # Binding only on the right alternative.
    match point:
    # expected-error @+1 {{or-pattern alternatives must bind the same names; 'x' is bound in one alternative but not the other}}
    case (0, 1) | (var x, 2):
        pass
    case _:
        pass

    # Same name, but `var` vs `ref`.
    match point:
    # expected-error @+1 {{or-pattern binding 'x' must use the same 'var'/'ref' kind in each alternative}}
    case (0, var x) | (ref x, 1):
        pass
    case _:
        pass

    # Different binding names across alternatives.
    match point:
    # expected-error @+1 {{or-pattern alternatives must bind the same names; 'x' is bound in one alternative but not the other}}
    case (var x, 0) | (var y, 1):
        pass
    case _:
        pass

    # Different number of bindings. Leading literals keep both arms live so
    # the or does not constant-fold away the RHS. The RHS is irrefutable, so
    # the trailing `_` is unreachable.
    match point:
    # expected-error @+1 {{or-pattern alternatives must bind the same names}}
    case (0, var x) | (var x, var y):
        pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass

    # Same name and kind, but incompatible types (String vs Int).
    # `(var x, _)` is irrefutable, so the trailing `_` is unreachable.
    match mixed:
    # expected-error @+2 {{or-pattern binding 'x' has incompatible types across alternatives}}
    # expected-note @+1 {{first alternative has type 'String', this alternative has type 'Int'}}
    case (0, var x) | (var x, _):
        pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass


@fieldwise_init
struct Vec3:
    var x: Int
    var y: Int
    var z: Int


def match_struct_pattern_diags(v: Vec3):
    match v:
    # expected-error @+1 {{cannot match value of type 'Vec3' against pattern type 'Int'}}
    case Int(x=0):
        pass
    case _:
        pass

    match v:
    # expected-error @+1 {{'w' is not a field of 'Vec3'}}
    case Vec3(w=0):
        pass
    case _:
        pass

    match v:
    # expected-error @+2 {{keyword argument 'x' was already used; remove the duplicate}}
    # expected-note @+1 {{previously specified here}}
    case Vec3(x=0, x=1):
        pass
    case _:
        pass

    match v:
    # expected-error @+1 {{struct patterns do not support positional or unpacked arguments}}
    case Vec3(0, y=1):
        pass
    case _:
        pass

    match v:
    # expected-error @+1 {{struct patterns do not support positional or unpacked arguments}}
    case Vec3(x=0, *y):
        pass
    case _:
        pass

    match v:
    # expected-error @+1 {{struct patterns do not support positional or unpacked arguments}}
    case Vec3(x=0, **y):
        pass
    case _:
        pass


def match_empty_struct_pattern(s: String):
    match s:
    # expected-warning @+1 {{struct pattern without subpatterns does not test anything; replace it with '_'}}
    case String():
        pass


def match_enum_pattern_diags(opt: Optional[Int], someEnum: Some[EnumLike]):
    # No-payload cases must be written without parentheses.
    match opt:
    # expected-error @+1 {{enum case 'none' has no associated value}}
    case Optional.none():
        pass
    case _:
        pass

    # Cannot destructure a case without a payload.
    match opt:
    # expected-error @+1 {{enum case 'none' has no associated value}}
    case Optional.none(value):
        pass
    case _:
        pass

    # Payload cases require a subpattern inside the parentheses.
    match opt:
    # expected-error @+1 {{enum case 'some' requires a payload pattern inside the parentheses}}
    case Optional.some():
        pass
    case _:
        pass

    # Unknown case name (attribute form).
    match opt:
    # expected-error @+1 {{'Nope' is not a case of 'Optional[Int]'}}
    case Optional.Nope:
        pass
    case _:
        pass

    # Unknown case name (call form).
    match opt:
    # expected-error @+1 {{'Nope' is not a case of 'Optional[Int]'}}
    case Optional.Nope(ref x):
        pass
    case _:
        pass

    # Can only pattern match on concrete types.
    match someEnum:
    case .What: # expected-error {{cannot match on a parametric enum type}}
        pass


# A conformer whose `_enum_case_names` fails to evaluate reports that failure
# and nothing else; the case pattern adds no second error.
struct ErroredCaseNames(EnumLike):
    # expected-error @+1 {{use of unknown declaration 'no_such_name'}}
    comptime _enum_case_names = ParameterList.of[no_such_name.value].values
    comptime _enum_case_types = TypeList.of[Tuple[]].values

    def _get_enum_discriminant(self) -> Int:
        return 0

    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[self] TypeList[Self._enum_case_types]()[id]:
        while True:
            pass


def match_errored_case_names(value: ErroredCaseNames):
    match value:
    case .number:
        pass
    case _:
        pass


union Tok(ImplicitlyCopyable):
    case eof()
    case word(String)
    case span(Int, Int)


# A union case in a pattern takes its parentheses. The pattern still tests the
# case, as the fix-it's spelling does, so the match below covers every case.
def without_parens(t: Tok):
    match t:
    # expected-error @+1 {{pattern for union case 'eof' must have parentheses; add '()'}}
    case .eof:
        pass
    # expected-error @+1 {{pattern for union case 'word' must have parentheses; add '(_)' to match any payload}}
    case .word:
        pass
    # expected-error @+1 {{pattern for union case 'span' must have parentheses; add '(_, _)' to match any payload}}
    case Tok.span:
        pass


# A union case has one subpattern per element of its payload.
def subpattern_count(t: Tok):
    match t:
    # expected-error @+1 {{expected 0 subpatterns for union case 'eof', found 1}}
    case .eof(x):
        pass
    # expected-error @+1 {{expected 1 subpattern for union case 'word', found 0}}
    case .word():
        pass
    # expected-error @+1 {{expected 2 subpatterns for union case 'span', found 1}}
    case .span(a):
        pass
    # expected-error @+1 {{expected 2 subpatterns for union case 'span', found 3}}
    case .span(a, b, c):
        pass
    case _:
        pass


def subpattern_forms(t: Tok):
    match t:
    # expected-error @+1 {{union case patterns do not support keyword arguments}}
    case .word(w=_):
        pass
    # expected-error @+1 {{union case patterns do not support unpacked arguments}}
    case .span(*rest):
        pass
    # expected-error @+1 {{'line' is not a case of 'Tok'}}
    case .line():
        pass
    case _:
        pass


# A case name that differs from a case only in letter case gets a suggestion.
def case_name_letter_case(t: Tok, c: OpenColor):
    match t:
    # expected-error @+1 {{'Word' is not a case of 'Tok'; did you mean 'word'?}}
    case .Word(w):
        pass
    # expected-error @+1 {{'EOF' is not a case of 'Tok'; did you mean 'eof'?}}
    case Tok.EOF():
        pass
    case _:
        pass

    match c:
    # expected-error @+1 {{'RED' is not a case of 'OpenColor'; did you mean 'red'?}}
    case .RED:
        pass
    # expected-error @+1 {{'Green' is not a case of 'OpenColor'; did you mean 'green'?}}
    case OpenColor.Green:
        pass
    case _:
        pass


# An enum case of a hand-written `EnumLike` conformer has one subpattern per
# element of its payload.
def enum_subpattern_count(opt: Optional[Int]):
    match opt:
    # expected-error @+1 {{expected 1 subpattern for enum case 'some', found 2}}
    case .some(a, b):
        pass
    case _:
        pass


def enum_subpattern_forms(opt: Optional[Int]):
    match opt:
    # expected-error @+1 {{enum case patterns do not support keyword arguments}}
    case .some(w=_):
        pass
    # expected-error @+1 {{enum case patterns do not support unpacked arguments}}
    case .some(*rest):
        pass
    case _:
        pass


@fieldwise_init
struct BoolPair:
    var a: Bool
    var b: Bool


enum OpenColor(ImplicitlyCopyable):
    case red
    case green
    comptime _enum_is_exhaustive = False

enum ParametricExhaustivityColor[
    is_exhaustive: Bool
](ImplicitlyCopyable):
    case red
    case green
    comptime _enum_is_exhaustive = Self.is_exhaustive


def match_open_enum_duplicate(color: OpenColor):
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match color:
    case .red:
        pass
    # expected-warning @+1 {{case is unreachable; 'red' is already covered by a previous case}}
    case .red:
        pass


def match_open_enum_requires_catchall(color: OpenColor):
    # Open enums may acquire cases outside the current compilation unit.
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match color:
    case .red:
        pass
    case .green:
        pass

    match color:
    case .red:
        pass
    case .green:
        pass
    case _:
        pass


def match_parametric_exhaustivity[is_exhaustive: Bool](
    color: ParametricExhaustivityColor[is_exhaustive]
):
    # expected-error @+1 {{'_enum_is_exhaustive' must be statically known when matching an EnumLike type}}
    match color:
    case .red:
        pass


def match_guarded_reachability(
    flag: Bool, condition: Bool, opt: Optional[Int], color: OpenColor, n: Int
):
    # A guard cannot make a pattern reachable after an unguarded covering case.
    # Ref https://github.com/modular/modular/issues/8043
    match flag:
    case True: pass
    # expected-warning @+1 {{case is unreachable; 'True' is already covered by a previous case}}
    case True if condition: pass
    case False: pass

    match opt:
    case .some(_): pass
    # expected-warning @+1 {{case is unreachable; 'some' is already covered by a previous case}}
    case .some(0) if condition: pass
    case .none: pass

    match color:
    case .red: pass
    # expected-warning @+1 {{case is unreachable; 'red' is already covered by a previous case}}
    case .red if condition: pass
    case _: pass

    match n:
    case 0: pass
    # expected-warning @+1 {{case is unreachable; '0' is already covered by a previous case}}
    case 0 if condition: pass
    case _: pass

    match flag, opt:
    case (True, .none): pass
    # expected-warning @+1 {{case is unreachable; previous cases cover all values matched by this case}}
    case (True, .none) if condition: pass
    case _: pass

    # Guarded cases must not contribute coverage to later cases.
    match flag:
    case True if condition: pass
    case True: pass
    case False: pass

    match flag:
    case True | False if condition: pass
    case True: pass
    case False: pass

    match flag: # expected-warning {{'match' is not exhaustive; missing case for 'True'}}
    case True if condition: pass
    case False: pass

    match color:
    case .red if condition: pass
    case .red: pass
    case _: pass

    match n:
    case 0 if condition: pass
    case 0: pass
    case _: pass

    match flag, opt:
    case (True, .none) if condition: pass
    case (True, .none): pass
    case _: pass

    match opt:
    case .some(0): pass
    case .some(_) if condition: pass
    case .some(_): pass
    case .none: pass

    match n:
    case 0: pass
    case 0 | _ | 1 if condition: pass
    case _: pass


def match_exhaustivity_diags(flag: Bool, opt: Optional[Int], pair: BoolPair):
    # Bool is EnumLike: True/False must both be covered (or a catch-all used).
    match flag: # expected-warning {{'match' is not exhaustive; missing case for 'False'}}
    case True: pass

    # Duplicate Bool case after the type is fully covered.
    match flag:
    case True: pass
    case False: pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass

    # Unreachable arms are still type-checked (body IR is emitted, then
    # discarded and replaced with `hlcf.unreachable`).
    match flag:
    case True: pass
    case False: pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        # expected-error @+1 {{use of unknown declaration 'not_a_real_name'}}
        _ = not_a_real_name

    # Exhaustive Bool×Bool via correlated wildcards.
    match flag, flag:
    case True, True:  pass
    case False, True: pass
    case _, False: pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass

    # Non-exhaustive product: (False, False) is missing.
    match flag, flag: # expected-warning {{'match' is not exhaustive; missing case for 'False, False'}}
    case True, True: pass
    case False, True: pass
    case True, False: pass

    # Parenthesized tuple subject is the same product space of course.
    match (flag, ((((flag))))):
    case (True, _): pass
    case (False, True): pass
    case (False, False): pass

    # Struct of EnumLike fields: same flattened product; omitted fields are
    # wildcards (`b=False` covers both values of `a`).
    match pair:
    case BoolPair(a=True, b=True): pass
    case BoolPair(a=False, b=True): pass
    case BoolPair(b=False): pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass

    # Or of root constructors covers each alternative (union).
    match flag:
    case True | False: pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass

    # Or that only covers one ctor is not exhaustive.
    match flag: # expected-warning {{'match' is not exhaustive; missing case for 'False'}}
    case True | True: pass

    # Or in a product: each alternative covers its cells.
    match flag, flag:
    case (True, _) | (False, False): pass
    case (False, True): pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        pass

    # Or with a catch-all arm closes the space.
    match flag:
    case True | _: pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case False:
        pass

    # Redundant Or after the subject is already covered.
    match flag:
    case True: pass
    case False: pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case True | False:
        pass

    # Various enum cases.
    match opt: # expected-warning {{'match' is not exhaustive; missing case for 'none'}}
    case Optional.some(_):
        pass

    match opt: # expected-warning {{'match' is not exhaustive; missing case for 'some'}}
    case Optional.none:
        pass

    # Duplicate Optional case while another constructor is still open.
    match opt:
    case Optional.some(_):
        pass
    # expected-warning @+1 {{'some' is already covered by a previous case}}
    case Optional.some(x):
        _ = x
    case Optional.none:
        pass

    # A payload refinement does not cover the whole enum case.
    match opt: # expected-warning {{'match' is not exhaustive; missing case for 'some'}}
    case Optional.some(0):
        pass
    case Optional.none:
        pass

    # A later irrefutable payload pattern covers the rest of `some`.
    match opt:
    case Optional.some(0):
        pass
    case Optional.some(_):
        pass
    case Optional.none:
        pass

    # Products larger than kMaxProductCells (1024) cannot be tracked cell-by-cell
    # (Bool^11 == 2048); require a catch-all instead of silent Opaque.
    # expected-warning @+1 {{'match' is too complex to check for exhaustivity; add a '_' case}}
    match (
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
    ):
    case True, True, True, True, True, True, True, True, True, True, True:
        pass

    # A catch-all satisfies the TooComplex requirement.
    match (
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
        flag,
    ):
    case True, True, True, True, True, True, True, True, True, True, True:
        pass
    case _:
        pass

@fieldwise_init
struct Mixed:
    var flag: Bool
    var value: Int


@fieldwise_init
struct OpaquePair:
    var first: Int
    var second: Int


def match_mixed_product_exhaustive(opt: Optional[Int], n: Int, flag: Bool):
    # Wildcards cover open-ended fields when the finite fields are exhaustive.
    # Ref https://github.com/modular/modular/issues/8043
    match (opt, 13):
    case (.none, _): pass
    case (.some(_), _): pass

    match n, opt:
    case (_, .none): pass
    case (value, .some(_)): _ = value
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _: pass

    match flag, n, opt:
    case (True, _, .none): pass
    case (False, _, .some(_)): pass
    case (_, _, .none): pass
    case (_, _, .some(_)): pass

    match (opt, (n, flag)):
    case (.none, (_, _)): pass
    case (.some(_), (_, True)): pass
    case (.some(_), (_, False)): pass

    match Mixed(flag, n):
    case Mixed(flag=True): pass
    case Mixed(flag=False): pass

    match opt, n:
    case (.none, _) | (.some(_), _): pass

    match flag, OpaquePair(n, n):
    case (True, OpaquePair(first=_, second=_)): pass
    case (False, _): pass


def match_mixed_product_partial(
    opt: Optional[Int], n: Int, flag: Bool, color: OpenColor, var values: List[Int]
):
    # Refutable patterns and guards do not cover the whole open-ended field.
    match opt, n: # expected-warning {{'match' is not exhaustive; missing case for 'some, _'}}
    case (.none, _): pass
    case (.some(_), 13): pass

    match opt, n: # expected-warning {{'match' is not exhaustive; missing case for 'some, _'}}
    case (.none, _): pass
    case (.some(0), _): pass

    match opt, n: # expected-warning {{'match' is not exhaustive; missing case for 'some, _'}}
    case (.none, _): pass
    case (.some(_), _) if flag: pass

    match flag, n, opt: # expected-warning {{'match' is not exhaustive; missing cases for 'False, _, some' and 'True, _, none'}}
    case (True, _, .some(_)): pass
    case (False, _, .none): pass

    match opt, n:
    case (.some(_), 13): pass
    case (.some(_), 14): pass
    case (.none, _): pass
    case (.some(_), _): pass

    match flag, color: # expected-warning {{'match' is not exhaustive; missing cases for 'False, _' and 'True, _'}}
    case (True, .red): pass
    case (True, .green): pass
    case (False, .red): pass
    case (False, .green): pass

    match flag, values^: # expected-warning {{'match' is not exhaustive; missing case for 'True, _'}}
    case (False, _): pass
    case (True, [_]): pass

    match flag, OpaquePair(n, n): # expected-warning {{'match' is not exhaustive; missing case for 'True, _'}}
    case (False, _): pass
    case (True, OpaquePair(first=0, second=_)): pass


def match_exhaustivity_literal_subjects(n: Int, s: String):
    # Int/String are open universes: literal patterns require a catch-all.
    # Duplicate / already-covered literal cases are still diagnosed.
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match n:
    case 0:
        pass
    case 1:
        pass

    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match s:
    case "a":
        pass
    case "b":
        pass

    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match s:
    case "a":
        pass
    # expected-warning @+1 {{case is unreachable; '"a"' is already covered by a previous case}}
    case "a":
        pass

    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match n:
    case 0:
        pass
    # expected-warning @+1 {{case is unreachable; '0' is already covered by a previous case}}
    case 0:
        pass
    case 1:
        pass

    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match n:
    case -1:
        pass
    # expected-warning @+1 {{case is unreachable; '-1' is already covered by a previous case}}
    case -1:
        pass

    # Or of literals covers each alternative; a later duplicate is unreachable.
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    match n:
    case 0 | 1 | 2:
        pass
    # expected-warning @+1 {{case is unreachable; '1' is already covered by a previous case}}
    case 1:
        pass

    # A catch-all closes the open literal space.
    match n:
    case 0:
        pass
    case _:
        pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case 1:
        pass


def match_exhaustivity_names_every_missing_case(flag: Bool, pair: BoolPair):
    # Guarded cases never count, so both `Bool` cases are still open.
    # expected-warning @+1 {{'match' is not exhaustive; missing cases for 'False' and 'True'}}
    match flag:
    case True if flag: pass

    # A product subject lists every open combination.
    # expected-warning @+1 {{'match' is not exhaustive; missing cases for 'False, True' and 'True, False'}}
    match pair:
    case BoolPair(a=True, b=True): pass
    case BoolPair(a=False, b=False): pass

    # Three or more missing values are listed with a serial comma.
    # expected-warning @+1 {{'match' is not exhaustive; missing cases for 'False, False', 'False, True', and 'True, False'}}
    match pair:
    case BoolPair(a=True, b=True): pass


def match_exhaustivity_summarizes_many_missing_cases(
    flags: Tuple[Bool, Bool, Bool, Bool],
):
    # expected-warning @+1 {{, and 7 more}}
    match flags:
    case (True, True, True, True): pass


def comptime_match_or_binding_name_mismatch[x: Tuple[Int, Int]]():
    # expected-warning @+1 {{'match' is not exhaustive; add a '_' case}}
    comptime match x:
    # expected-error @+1 {{or-pattern alternatives must bind the same names; 'y' is bound in one alternative but not the other}}
    case (0, y) | (1, 2):
        pass


def comptime_match_var_binding_rejected[x: Int]():
    comptime match x:
    case var y: # expected-error {{'var' bindings are not supported in 'comptime match'}}
        pass


def comptime_match_ref_binding_rejected[x: Int]():
    comptime match x:
    case ref y: # expected-error {{'ref' bindings are not supported in 'comptime match'}}
        pass


def comptime_match_unreachable_body_still_diagnosed[flag: Bool]():
    # Unreachable arms are still parsed so body errors are reported.
    comptime match flag:
    case True:
        pass
    case False:
        pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case _:
        # expected-error @+1 {{use of unknown declaration 'no_such_name'}}
        _ = no_such_name


def comptime_match_unreachable_after_catchall[x: Int]():
    comptime match x:
    case _:
        pass
    # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
    case 1:
        # expected-error @+1 {{use of unknown declaration 'also_missing'}}
        _ = also_missing

# MOCO-4946: execution crashed with match
def match_enum_with_payload_not_cover(a: Optional[Int]):
    match a:
    case .some(0):
        pass
    case .some(_):
        pass
    case .none:
        pass

    match a:
    case .some(_):
        pass
    # expected-warning @+1 {{case is unreachable; 'some' is already covered by a previous case}}
    case .some(0):
        pass
    case .none:
        pass

def match_product_enum_payload_coverage(a: Tuple[Optional[Int], Bool]):
    match a:
    case (.some(_), True):
        pass
    # expected-warning @+1 {{case is unreachable; previous cases cover all values matched by this case}}
    case (.some(0), True):
        pass
    case _:
        pass

    match a:
    case (.some(0), True):
        pass
    case (.some(_), True):
        pass
    case _:
        pass

def match_redundant_explicit_literal_patterns(
    value: Int, pair: Tuple[Int, String]
):
    match value:
    # expected-warning @+1 {{'==' is redundant when matching a literal; remove it}}
    case == 0:
        pass
    case _:
        pass

    match value:
    # expected-warning @+1 {{'==' is redundant when matching a literal; remove it}}
    case == -1:
        pass
    case _:
        pass

    match pair:
    # expected-warning @+1 {{'==' is redundant when matching a literal; remove it}}
    case (_, == "expected"):
        pass
    case _:
        pass


def match_expression_patterns_require_explicit_equality(
    value: Int, pair: Tuple[Int, Int]
):
    match value:
    # expected-error @+1 {{expression is not a valid match pattern; use '==' to compare against its value}}
    case pair[0]:
        pass
    # expected-error @+1 {{expression is not a valid match pattern; use '==' to compare against its value}}
    case -value:
        pass
    # expected-error @+1 {{expression is not a valid match pattern; use '==' to compare against its value}}
    case -(1 + 0):
        pass
    case _:
        pass

    match pair:
    # expected-error @+1 {{expression is not a valid match pattern; use '==' to compare against its value}}
    case (_, pair[1] + 1):
        pass
    case _:
        pass


def match_list_requires_sized(value: Int):
    match value:
    # expected-error @+1 {{value of type 'Int' does not conform to 'Sized'}}
    case [element]:
        _ = element
    case _:
        pass


struct LengthOnly(Sized):
    def __len__(self) -> Int:
        return 1


# Only a subpattern that inspects the element subscripts the subject.
def match_list_element_requires_getitem(value: LengthOnly):
    match value:
    case [_]:
        pass
    # expected-error @+1 {{'LengthOnly' is not subscriptable}}
    case [(a, b)]:
        _ = a + b
    case _:
        pass


def deprecated_dunder_match(value: Int):
    # expected-warning @+1 {{'__match' is deprecated; use 'match'}}
    __match value:
    case _:
        pass


# Positional initializer-list patterns suggest the subject's field names.
@fieldwise_init
struct SourceRange:
    var start: Int
    var end: Int

    def __eq__(self, other: Self) -> Bool:
        return True


union Token:
    case eof()
    case source_range(SourceRange)


def print_token(tok: Token):
    # expected-warning @+1 {{'match' is not exhaustive; missing case for 'source_range'}}
    match tok:
        # expected-error @+1 {{initializer-list patterns require field names}}
        case .source_range({0,5}):
            pass
        # expected-error @+1 {{initializer-list patterns require field names}}
        case .source_range({x,y}):
            pass
        case .eof():
            pass


# `Tuple[*Ts]` has no fixed arity, so a tuple pattern is rejected but a
# catch-all still works.
def match_parametric_tuple_pattern[*Ts: Movable](t: Tuple[*Ts]):
    match t:
    # expected-error @+1 {{cannot match value of parametric tuple type 'Tuple[*Ts]' against a pattern with 2 elements}}
    case (a, b):
        pass


def match_parametric_tuple_catchall[*Ts: Movable](t: Tuple[*Ts]):
    match t:
    case _:
        pass
