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

# RUN: %mojo %s | FileCheck %s

# Checks:
# 1. Match literal, tuple, struct and EnumLike subjects.
# 2. Borrow and consume payloads with linear lifecycle methods.
# 3. Evaluate patterns and matches at compile time.

from std.collections import List, Optional, OptionalReg
from std.os import abort


@fieldwise_init
struct Point(ImplicitlyCopyable):
    var x: Int
    var y: Int


struct LinearPayload(Movable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value

    def take(deinit self) -> Int:
        return self.value


struct LifetimeTrackedPayload(Movable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value
        print("lifetime init", self.value)

    def __init__(out self, *, deinit move: Self):
        self.value = move.value
        print("lifetime move", self.value)

    def __deinit__(deinit self):
        print("lifetime deinit", self.value)


struct NestedTrackedPayload(ImplicitlyCopyable, Movable):
    var value: String

    def __init__(out self, value: String):
        self.value = value

    def __init__(out self, *, copy: Self):
        self.value = copy.value + "'"
        print("nested copy", copy.value)

    def __init__(out self, *, deinit move: Self):
        self.value = move.value

    def __deinit__(deinit self):
        print("nested deinit", self.value)


@fieldwise_init
struct NestedTrackedBox(ImplicitlyCopyable, Movable):
    var first: NestedTrackedPayload
    var second: NestedTrackedPayload


@fieldwise_init
struct LinearBox(Movable):
    var first: LinearPayload
    var second: LifetimeTrackedPayload


struct FirstError(Writable):
    def __init__(out self):
        pass


struct SecondError(Writable):
    def __init__(out self):
        pass


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def describe_optional(opt: Optional[Int]) -> String:
    match opt:
        case .some(value):
            return String("some:", value)
        case .none:
            return "none"


def make_optional_linear_payload() -> Optional[LinearPayload]:
    return LinearPayload(42)


def take_optional_linear_payload() -> Int:
    match make_optional_linear_payload():
        case .some(var payload):
            return payload^.take()
        case .none:
            abort("unreachable")


def make_lifetime_tracked_optional() -> Optional[LifetimeTrackedPayload]:
    return LifetimeTrackedPayload(73)


def take_lifetime_tracked_optional() -> LifetimeTrackedPayload:
    match make_lifetime_tracked_optional():
        case .some(var payload):
            return payload^
        case .none:
            abort("unreachable")


def check_optional_payload_lifetime():
    print("== optional payload lifetime")
    var payload = take_lifetime_tracked_optional()
    print("got optional payload", payload.value)


def describe_guard_optional(opt: Optional[Int]) -> String:
    guard case .some(value) = opt else:
        return "none"
    return String("some:", value)


def mutate_guard_ref() -> Int:
    var maybe: Optional[List[Int]] = List[Int]()
    guard case .some(ref value) = maybe else:
        return -1
    value.append(42)
    return len(value)


def take_guard_optional_linear_payload() -> Int:
    guard case .some(var payload) = make_optional_linear_payload() else:
        abort("unreachable")
    return payload^.take()


@no_inline
def make_optional_reg(value: Int) -> OptionalReg[Int]:
    return value


struct RegisterHolder(TrivialRegisterPassable):
    var optional: OptionalReg[Int]

    def __init__(out self, value: Int):
        self.optional = value

    def get(self) -> Int:
        guard case .some(var value) = self.optional else:
            return -1
        return value


@no_inline
def take_if_case_optional_reg() -> Int:
    if case .some(var value) = make_optional_reg(7):
        return value
    return -1


@fieldwise_init
struct BlockConfig(TrivialRegisterPassable):
    var blocks: Int
    var override: OptionalReg[Int]


@no_inline
def make_block_config(override: Int) -> BlockConfig:
    return BlockConfig(512, OptionalReg(override))


# MOCO-5494: the case body stores to the subject's parent while the payload
# binding is live.
@no_inline
def store_parent_field_in_if_case(override: Int) -> Int:
    var config = make_block_config(override)
    if case .some(n) = config.override:
        config.blocks = n
    return config.blocks


@no_inline
def store_parent_field_in_if_case_var(override: Int) -> Int:
    var config = make_block_config(override)
    if case .some(var n) = config.override:
        config.blocks = n
    return config.blocks


@no_inline
def store_parent_field_in_match(override: Int) -> Int:
    var config = make_block_config(override)
    match config.override:
        case .some(n):
            config.blocks = n
        case .none:
            pass
    return config.blocks


def classify_if_clauses(enabled: Bool, opt: Optional[Int]) -> String:
    if enabled:
        if case .some(value) = opt:
            if value > 0:
                return String("positive:", value)
            return String("nonpositive:", value)
    return "unavailable"


def describe_guard_clauses(enabled: Bool, opt: Optional[Int]) -> String:
    guard enabled else:
        return "unavailable"
    guard case .some(value) = opt else:
        return "unavailable"
    guard value > 0 else:
        return "unavailable"
    return String("positive:", value)


def guard_irrefutable_later_clause(enabled: Bool, value: Int) -> Int:
    guard enabled else:
        return -1
    var result = value
    return result + 1


def if_irrefutable_later_clause(enabled: Bool, value: Int) -> Int:
    if enabled:
        if case var result = value:
            return result + 1
    return -1


def handle_multiple_errors(first: Bool) -> String:
    try:
        if first:
            raise FirstError()
        raise SecondError()
    except FirstError as error:
        _ = error
        return "first"
    except Error as error:
        _ = error
        return "second"


def make_linear_payload_pair() -> Tuple[LinearPayload, LinearPayload]:
    return (LinearPayload(17), LinearPayload(25))


def make_lifetime_tracked_pair() -> (
    Tuple[LifetimeTrackedPayload, LifetimeTrackedPayload]
):
    return LifetimeTrackedPayload(81), LifetimeTrackedPayload(82)


def take_lifetime_tracked_tuple_element() -> LifetimeTrackedPayload:
    match make_lifetime_tracked_pair():
        case (var payload, _):
            return payload^


def check_tuple_element_lifetime():
    print("== tuple element lifetime")
    var payload = take_lifetime_tracked_tuple_element()
    print("got tuple element", payload.value)


# Regression test for MOCO-5269.
def match_owned_tuple_across_cases(id: Int, selector: Int):
    var subject = (LifetimeTrackedPayload(id), selector)
    match subject^:
        case (var payload, 0):
            print("first tuple arm", payload.value)
        case (var payload, var value):
            print("second tuple arm", payload.value, value)


# Regression test for MOCO-5462.
def match_nested_binding_from_owned_tuple():
    match (
        NestedTrackedBox(NestedTrackedPayload("a"), NestedTrackedPayload("b")),
        NestedTrackedPayload("c"),
    ):
        case (NestedTrackedBox(first=var value), var other):
            print("nested arm", value.value, other.value)


def take_struct_field(var box: LinearBox) -> Int:
    match box^:
        case LinearBox(first=var value):
            return value^.take()


@no_inline
def make_register_pair() -> Tuple[Int, Int]:
    return 17, 25


def take_tuple_linear_payload() -> Int:
    match make_linear_payload_pair():
        case (var payload, _):
            return payload^.take()


def take_destructured_linear_payload_pair() -> Int:
    var (first, second) = make_linear_payload_pair()
    return first^.take() + second^.take()


def take_transferred_linear_payload_pair() -> Int:
    var first = LinearPayload(31)
    var second = LinearPayload(41)
    var (left, right) = (first^, second^)
    return left^.take() + right^.take()


def make_string_pair() -> Tuple[String, String]:
    return "a", "b"


def exercise_mixed_tuple_bindings():
    match make_string_pair():
        case (var owned, ref reference):
            print("mixed match:", owned, reference)

    (ref reference, var owned) = make_string_pair()
    print("mixed destructure:", reference, owned)

    for (ref index), (var item) in enumerate([7, 8]):
        print("mixed loop:", index, item)


def classify_int(x: Int) -> String:
    match x:
        case 0:
            return "zero"
        case 1 | 2:
            return "small"
        case n if n < 0:
            return "negative"
        case n:
            return String("other:", n)


# After clustering the leading tests, a failed guard must still leave the
# owned subject available to the fallback case.
def guarded_owned_tuple(text: String) -> String:
    match (0, text.copy()):
        case (0, var value) if value.byte_length() > 5:
            return String("long:", value)
        case (1, _):
            return "one"
        case (_, var value):
            return String("other:", value)


def guarded_owned_optional(text: String) -> String:
    match Optional(text.copy()):
        case .some(var value) if value.byte_length() > 5:
            return String("long:", value)
        case .none:
            return "none"
        case var remaining:
            return remaining^.or_else(String("missing"))


def classify_point(p: Point) -> String:
    match p:
        case Point(x=0, y=0):
            return "origin"
        case Point(x=var x, y=0):
            return String("x-axis:", x)
        case Point(x=0, y=var y):
            return String("y-axis:", y)
        case Point(x=x, y=y):
            return String("point:", x, ",", y)


def classify_pair(pair: Tuple[Int, Int]) -> String:
    match pair:
        case (0, 0):
            return "origin"
        case (var x, 0):
            return String("x-axis:", x)
        case (0, var y):
            return String("y-axis:", y)
        case (var x, var y):
            return String("pair:", x, ",", y)


def classify_list(values: List[Int]) -> String:
    match values:
        case []:
            return "empty"
        case [0]:
            return "zero"
        case [first, *middle, last]:
            return String("middle:", first, ":", len(middle), ":", last)
        case [first, *rest]:
            return String("rest:", first, ":", len(rest))
        case _:
            abort("unreachable")


def classify_expected(value: Int, expected: Int) -> String:
    match value:
        case == expected:
            return "expected"
        case _:
            return "other"


def classify_expected_pair(pair: Tuple[Int, Int], expected: Int) -> String:
    match pair:
        case (_, == expected):
            return "expected-second"
        case _:
            return "other"


def classify_computed_expected(value: Int, expected: Int) -> String:
    match value:
        case == (expected + 1):
            return "computed"
        case _:
            return "other"


def classify_conditional_expected(
    value: Int, expected: Int, alternate: Int, use_expected: Bool
) -> String:
    match value:
        case == (expected if use_expected else alternate):
            return "conditional"
        case _:
            return "other"


def classify_type[T: AnyType]() -> String:
    comptime match T:
        case == Int:
            return "integer"
        case == String:
            return "string"
        case _:
            return "other"


def classify_if_case_type[T: AnyType]() -> String:
    comptime if case == Int = T:
        return "integer"
    elif case == String = T:
        return "string"
    else:
        return "other"


def classify_comptime_if_clauses[T: AnyType, enabled: Bool]() -> String:
    comptime if enabled:
        comptime if case == Int = T:
            return "integer"
    return "other"


def classify_comptime_guard_clauses[T: AnyType, enabled: Bool]() -> String:
    comptime guard enabled else:
        return "other"
    comptime guard case == Int = T else:
        return "other"
    return "integer"


def classify_comptime_if_case_pair[pair: Tuple[Int, Int]]() -> String:
    comptime if case (0, value) = pair:
        return String("first:", value)
    elif case (value, 1) = pair:
        return String("second:", value)
    else:
        return "miss"


def classify_or_bind_var(pair: Tuple[Int, Int]) -> String:
    match pair:
        case (0, var x) | (var x, 1):
            return String("var:", x)
        case _:
            return "miss"


def classify_or_bind_ref(var pair: Tuple[Int, Int]) -> String:
    match pair:
        case (2, ref x) | (ref x, 3):
            return String("ref:", x)
        case _:
            return "miss"


def classify_if_case(pair: Tuple[Int, Int], fallback: Bool) -> String:
    if case (0, value as same_value) = pair:
        _ = same_value
        return String("first:", value)
    elif fallback:
        return "fallback"
    elif case (value, 1) = pair:
        return String("second:", value)
    else:
        return "miss"


def classify_if_case_or(pair: Tuple[Int, Int]) -> String:
    if case ((0, value) | (value, 1)) as matched = pair:
        _ = matched
        return String("or:", value)
    else:
        return "miss"


def classify_if_case_nested(value: Optional[Point]) -> String:
    if case .some(Point(x=0, y=y)) = value:
        return String("y-axis:", y)
    elif case .some(Point(x=x, y=0)) = value:
        return String("x-axis:", x)
    elif case .none = value:
        return "none"
    else:
        return "other"


def take_if_case_optional_linear_payload() -> Int:
    if case .some(var payload) = make_optional_linear_payload():
        return payload^.take()
    else:
        abort("unreachable")


def borrow_then_take_optional(value: Int) -> Int:
    var optional = Optional(value)
    var total = 0
    if case .some(borrowed) = optional:
        total = borrowed
    if case .some(var owned) = optional^:
        total += owned
    return total


def take_if_case_tuple_linear_payload() -> Int:
    if case (var payload, _) = make_linear_payload_pair():
        return payload^.take()


def take_guard_tuple_linear_payload(enabled: Bool) -> Int:
    guard enabled else:
        abort("unreachable")
    var (payload, _) = make_linear_payload_pair()
    return payload^.take()


@no_inline
def take_guard_register_pair(enabled: Bool) -> Int:
    guard enabled else:
        return -1
    var (value, _) = make_register_pair()
    return value


@no_inline
def take_if_case_register_pair(enabled: Bool) -> Int:
    if enabled:
        var (value, _) = make_register_pair()
        return value
    return -1


def pop_optional_linear_payload(mut count: Int) -> Optional[LinearPayload]:
    if count == 0:
        return None
    count -= 1
    return LinearPayload(count)


def consume_while_case_optional_linear_payload():
    var count = 2
    while case .some(var payload) = pop_optional_linear_payload(count):
        print("while-case-moved-linear:", payload^.take())


def classify_while_case(var pair: Tuple[Int, Int]) -> String:
    var result = String("miss")
    while case ((0, value) | (value, 1)) as matched = pair:
        _ = matched
        result = String("hit:", value)
        pair = (4, 4)
    else:
        result += ":done"
    return result^


def classify_while_case_break(pair: Tuple[Int, Int]) -> String:
    var result = String("miss")
    while case (0, value) = pair:
        result = String("break:", value)
        break
    else:
        result += ":done"
    return result^


def classify_comptime_int[x: Int]() -> String:
    comptime match x:
        case 0:
            return "zero"
        case 1 | 2:
            return "small"
        case n if n < 0:
            return "negative"
        case n:
            return String("other:", n)


def classify_comptime_bool[flag: Bool]() -> String:
    comptime match flag:
        case True:
            return "yes"
        case False:
            return "no"


def classify_comptime_or_bind[pair: Tuple[Int, Int]]() -> String:
    comptime match pair:
        case (0, y) | (y, 1):
            return String("hit:", y)
        case _:
            return "miss"


def classify_comptime_as[x: Int]() -> String:
    comptime match x:
        case 0 as n:
            return String("zero:", n)
        case _:
            return "other"


def classify_comptime_guard[pair: Tuple[Int, Int]]() -> String:
    comptime guard case (0, value) = pair else:
        return "miss"
    return String("hit:", value)


def comptime_guard_does_not_fall_through[condition: Bool]():
    comptime guard case True = condition else:
        return
    comptime assert False, "shouldn't get instantiated"


def comptime_guard_does_not_enter_else[condition: Bool]():
    comptime guard case True = condition else:
        comptime assert False, "shouldn't happen"


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_optional():
    # CHECK-LABEL: == test_optional
    print("== test_optional")

    # CHECK: some:42
    print(describe_optional(Optional(42)))
    # CHECK: none
    print(describe_optional(Optional[Int](None)))

    var mut_opt = Optional(7)
    match mut_opt:
        case .some(ref value):
            # CHECK: mut-some: 7
            print("mut-some:", value)
        case .none:
            print("mut-none")

    match Optional[Int](None):
        case .some:
            print("tag-some")
        case .none:
            # CHECK: tag-none
            print("tag-none")

    # CHECK: moved-linear: 42
    print("moved-linear:", take_optional_linear_payload())
    # CHECK: moved-tuple-linear: 17
    print("moved-tuple-linear:", take_tuple_linear_payload())

    # CHECK-LABEL: == optional payload lifetime
    # CHECK: lifetime init 73
    # CHECK-NOT: lifetime deinit 73
    # CHECK: got optional payload 73
    # CHECK-NEXT: lifetime deinit 73
    check_optional_payload_lifetime()

    # CHECK-LABEL: == tuple element lifetime
    # CHECK: lifetime init 81
    # CHECK: lifetime init 82
    # CHECK-NOT: lifetime deinit 81
    # CHECK: got tuple element 81
    # CHECK-NEXT: lifetime deinit 81
    check_tuple_element_lifetime()

    # CHECK-LABEL: == multi-arm tuple lifetime
    print("== multi-arm tuple lifetime")
    # CHECK: lifetime init 91
    # CHECK-NOT: lifetime deinit 91
    # CHECK: first tuple arm 91
    # CHECK-NEXT: lifetime deinit 91
    match_owned_tuple_across_cases(91, 0)
    # CHECK: lifetime init 92
    # CHECK-NOT: lifetime deinit 92
    # CHECK: second tuple arm 92 7
    # CHECK-NEXT: lifetime deinit 92
    match_owned_tuple_across_cases(92, 7)

    # CHECK-LABEL: == nested tuple binding lifetime
    print("== nested tuple binding lifetime")
    # CHECK-NOT: nested copy
    # CHECK: nested arm a c
    match_nested_binding_from_owned_tuple()

    # CHECK-LABEL: == move-only struct field
    print("== move-only struct field")
    # CHECK-NEXT: lifetime init 83
    # CHECK: lifetime deinit 83
    # CHECK-NEXT: moved field 82
    # CHECK-NOT: lifetime deinit 83
    print(
        "moved field",
        take_struct_field(
            LinearBox(LinearPayload(82), LifetimeTrackedPayload(83))
        ),
    )

    # CHECK: destructured-tuple-linear: 42
    print("destructured-tuple-linear:", take_destructured_linear_payload_pair())
    # CHECK: transferred-tuple-linear: 72
    print("transferred-tuple-linear:", take_transferred_linear_payload_pair())


def test_guard():
    # CHECK-LABEL: == test_guard
    print("== test_guard")

    # CHECK: some:42
    print(describe_guard_optional(Optional(42)))
    # CHECK: none
    print(describe_guard_optional(Optional[Int](None)))
    # CHECK: 1
    print(mutate_guard_ref())
    # CHECK: guard-moved-linear: 42
    print("guard-moved-linear:", take_guard_optional_linear_payload())
    # CHECK: guard-register-payload: 7
    print("guard-register-payload:", RegisterHolder(7).get())
    # CHECK: guard-moved-tuple-linear: 17
    print("guard-moved-tuple-linear:", take_guard_tuple_linear_payload(True))
    # CHECK: guard-register-tuple: 17
    print("guard-register-tuple:", take_guard_register_pair(True))


def test_conditional_clauses():
    # CHECK-LABEL: == test_conditional_clauses
    print("== test_conditional_clauses")

    # CHECK: positive:4
    print(classify_if_clauses(True, Optional(4)))
    # CHECK: nonpositive:0
    print(classify_if_clauses(True, Optional(0)))
    # CHECK: unavailable
    print(classify_if_clauses(False, Optional(4)))

    # CHECK: positive:4
    print(describe_guard_clauses(True, Optional(4)))
    # CHECK: unavailable
    print(describe_guard_clauses(True, Optional(0)))
    # CHECK: unavailable
    print(describe_guard_clauses(False, Optional(4)))

    # CHECK: 4
    print(guard_irrefutable_later_clause(True, 3))
    # CHECK: -1
    print(guard_irrefutable_later_clause(False, 3))
    # CHECK: 4
    print(if_irrefutable_later_clause(True, 3))
    # CHECK: -1
    print(if_irrefutable_later_clause(False, 3))

    # CHECK: integer
    print(classify_comptime_if_clauses[Int, True]())
    # CHECK: other
    print(classify_comptime_if_clauses[Int, False]())
    # CHECK: integer
    print(classify_comptime_guard_clauses[Int, True]())
    # CHECK: other
    print(classify_comptime_guard_clauses[String, True]())


def test_multiple_except():
    # CHECK-LABEL: == test_multiple_except
    print("== test_multiple_except")

    # CHECK: first
    print(handle_multiple_errors(True))
    # CHECK: second
    print(handle_multiple_errors(False))


def test_literals_guards_or():
    # CHECK-LABEL: == test_literals_guards_or
    print("== test_literals_guards_or")

    # CHECK: zero
    print(classify_int(0))
    # CHECK: small
    print(classify_int(1))
    # CHECK: small
    print(classify_int(2))
    # CHECK: negative
    print(classify_int(-3))
    # CHECK: other:10
    print(classify_int(10))

    # CHECK: long:long enough
    # CHECK-NEXT: other:short
    # CHECK-NEXT: long:long enough
    # CHECK-NEXT: short
    print(guarded_owned_tuple("long enough"))
    print(guarded_owned_tuple("short"))
    print(guarded_owned_optional("long enough"))
    print(guarded_owned_optional("short"))


def test_tuples_and_structs():
    # CHECK-LABEL: == test_tuples_and_structs
    print("== test_tuples_and_structs")

    # CHECK: origin
    print(classify_pair((0, 0)))
    # CHECK: x-axis:4
    print(classify_pair((4, 0)))
    # CHECK: y-axis:5
    print(classify_pair((0, 5)))
    # CHECK: pair:1,2
    print(classify_pair((1, 2)))

    # CHECK: origin
    print(classify_point(Point(0, 0)))
    # CHECK: x-axis:3
    print(classify_point(Point(3, 0)))
    # CHECK: y-axis:8
    print(classify_point(Point(0, 8)))
    # CHECK: point:9,1
    print(classify_point(Point(9, 1)))

    # CHECK: mixed match: a b
    # CHECK-NEXT: mixed destructure: a b
    # CHECK-NEXT: mixed loop: 0 7
    # CHECK-NEXT: mixed loop: 1 8
    exercise_mixed_tuple_bindings()


def test_lists():
    # CHECK-LABEL: == test_lists
    print("== test_lists")

    # CHECK: empty
    print(classify_list([]))
    # CHECK: zero
    print(classify_list([0]))
    # CHECK: middle:1:1:3
    print(classify_list([1, 2, 3]))
    # CHECK: middle:4:0:5
    print(classify_list([4, 5]))
    # CHECK: rest:4:0
    print(classify_list([4]))


def test_explicit_value_patterns():
    # CHECK-LABEL: == test_explicit_value_patterns
    print("== test_explicit_value_patterns")

    # CHECK: expected
    print(classify_expected(42, 42))
    # CHECK: other
    print(classify_expected(7, 42))
    # CHECK: expected-second
    print(classify_expected_pair((1, 42), 42))
    # CHECK: other
    print(classify_expected_pair((42, 1), 42))
    # CHECK: computed
    print(classify_computed_expected(43, 42))
    # CHECK: other
    print(classify_computed_expected(42, 42))
    # A nested ternary remains part of the explicit value pattern.
    # CHECK: conditional
    print(classify_conditional_expected(42, 42, 7, True))
    # CHECK: conditional
    print(classify_conditional_expected(7, 42, 7, False))
    # CHECK: other
    print(classify_conditional_expected(42, 42, 7, False))

    # Types are ordinary compile-time values.
    # CHECK: integer
    print(classify_type[Int]())
    # CHECK: string
    print(classify_type[String]())
    # CHECK: other
    print(classify_type[Bool]())

    # The same type switch expressed as conditional patterns.
    # CHECK: if-case-integer
    print("if-case-" + classify_if_case_type[Int]())
    # CHECK: if-case-string
    print("if-case-" + classify_if_case_type[String]())
    # CHECK: if-case-other
    print("if-case-" + classify_if_case_type[Bool]())

    # Bindings introduced by a comptime conditional pattern are parameters.
    # CHECK: first:5
    print(classify_comptime_if_case_pair[(0, 5)]())
    # CHECK: second:7
    print(classify_comptime_if_case_pair[(7, 1)]())
    # CHECK: miss
    print(classify_comptime_if_case_pair[(4, 4)]())


def test_or_bindings():
    # CHECK-LABEL: == test_or_bindings
    print("== test_or_bindings")

    # Left alternative: (0, var x)
    # CHECK: var:5
    print(classify_or_bind_var((0, 5)))
    # Right alternative: (var x, 1)
    # CHECK: var:7
    print(classify_or_bind_var((7, 1)))
    # Both alternatives match; first wins with x from the left.
    # CHECK: var:1
    print(classify_or_bind_var((0, 1)))
    # CHECK: miss
    print(classify_or_bind_var((4, 4)))

    # Left alternative: (2, ref x)
    # CHECK: ref:9
    print(classify_or_bind_ref((2, 9)))
    # Right alternative: (ref x, 3)
    # CHECK: ref:8
    print(classify_or_bind_ref((8, 3)))
    # CHECK: miss
    print(classify_or_bind_ref((0, 0)))


def test_if_case():
    # CHECK-LABEL: == test_if_case
    print("== test_if_case")

    # CHECK: first:5
    print(classify_if_case((0, 5), False))
    # CHECK: fallback
    print(classify_if_case((7, 1), True))
    # CHECK: second:7
    print(classify_if_case((7, 1), False))
    # CHECK: miss
    print(classify_if_case((4, 4), False))

    # An OR pattern emits a nested hlcf.match operation.
    # CHECK: or:5
    print(classify_if_case_or((0, 5)))
    # CHECK: or:7
    print(classify_if_case_or((7, 1)))
    # CHECK: or:1
    print(classify_if_case_or((0, 1)))
    # CHECK: miss
    print(classify_if_case_or((4, 4)))

    # Nested enum and struct patterns.
    # CHECK: y-axis:8
    print(classify_if_case_nested(Optional(Point(0, 8))))
    # CHECK: x-axis:3
    print(classify_if_case_nested(Optional(Point(3, 0))))
    # CHECK: none
    print(classify_if_case_nested(Optional[Point](None)))
    # CHECK: other
    print(classify_if_case_nested(Optional(Point(3, 4))))

    # CHECK: if-case-moved-linear: 42
    print("if-case-moved-linear:", take_if_case_optional_linear_payload())
    # CHECK: if-case-borrow-then-take: 246
    print("if-case-borrow-then-take:", borrow_then_take_optional(123))
    # CHECK: if-case-register-payload: 7
    print("if-case-register-payload:", take_if_case_optional_reg())
    # CHECK: if-case-store-parent-field: 384
    print("if-case-store-parent-field:", store_parent_field_in_if_case(384))
    # CHECK: if-case-var-store-parent-field: 384
    print(
        "if-case-var-store-parent-field:",
        store_parent_field_in_if_case_var(384),
    )
    # CHECK: match-store-parent-field: 384
    print("match-store-parent-field:", store_parent_field_in_match(384))
    # CHECK: if-case-moved-tuple-linear: 17
    print("if-case-moved-tuple-linear:", take_if_case_tuple_linear_payload())
    # CHECK: if-case-register-tuple: 17
    print("if-case-register-tuple:", take_if_case_register_pair(True))


def test_while_case():
    # CHECK-LABEL: == test_while_case
    print("== test_while_case")

    # CHECK: hit:5:done
    print(classify_while_case((0, 5)))
    # CHECK: hit:7:done
    print(classify_while_case((7, 1)))
    # The first OR alternative wins when both match.
    # CHECK: hit:1:done
    print(classify_while_case((0, 1)))
    # CHECK: miss:done
    print(classify_while_case((4, 4)))

    # An explicit break skips the loop's else block.
    # CHECK: break:5
    print(classify_while_case_break((0, 5)))
    # CHECK: miss:done
    print(classify_while_case_break((4, 4)))

    # CHECK: while-case-moved-linear: 1
    # CHECK-NEXT: while-case-moved-linear: 0
    consume_while_case_optional_linear_payload()


def test_comptime_match():
    # CHECK-LABEL: == test_comptime_match
    print("== test_comptime_match")

    # Literals, or-patterns, guards, and bare bindings.
    # CHECK: zero
    print(classify_comptime_int[0]())
    # CHECK: small
    print(classify_comptime_int[1]())
    # CHECK: small
    print(classify_comptime_int[2]())
    # CHECK: negative
    print(classify_comptime_int[-3]())
    # CHECK: other:10
    print(classify_comptime_int[10]())

    # Exhaustive Bool match.
    # CHECK: yes
    print(classify_comptime_bool[True]())
    # CHECK: no
    print(classify_comptime_bool[False]())

    # Or-pattern bindings Cond-select across alternatives.
    # CHECK: hit:5
    print(classify_comptime_or_bind[(0, 5)]())
    # CHECK: hit:7
    print(classify_comptime_or_bind[(7, 1)]())
    # Both match; first alternative wins (y from the right element).
    # CHECK: hit:1
    print(classify_comptime_or_bind[(0, 1)]())
    # CHECK: miss
    print(classify_comptime_or_bind[(4, 4)]())

    # `as` binding after a value test.
    # CHECK: zero:0
    print(classify_comptime_as[0]())
    # CHECK: other
    print(classify_comptime_as[3]())

    # Guard bindings remain available to the continuation selected by the
    # compile-time condition.
    # CHECK: hit:5
    print(classify_comptime_guard[(0, 5)]())
    # CHECK: miss
    print(classify_comptime_guard[(4, 4)]())

    comptime_guard_does_not_fall_through[False]()
    comptime_guard_does_not_enter_else[True]()


def classify_mixed_product(opt: Optional[Int], n: Int, flag: Bool) -> Int:
    match opt, n:
        case (.some(0), _):
            return 1
        case (.some(_), 13):
            return 2
        case (.some(_), _) if flag:
            return 3
        case (.none, _):
            return 4
        case (.some(_), _):
            return 5


def classify_correlated_product(opt: Optional[Int], n: Int, flag: Bool) -> Int:
    match flag, n, opt:
        case (True, _, .none):
            return 1
        case (False, _, .some(_)):
            return 2
        case (_, _, .none):
            return 3
        case (_, _, .some(_)):
            return 4


def test_mixed_product():
    # Exhaustiveness must not skip earlier refinements or correlated cases.
    # CHECK-LABEL: == test_mixed_product
    print("== test_mixed_product")
    # CHECK-NEXT: 1
    print(classify_mixed_product(Optional[Int](0), 13, False))
    # CHECK-NEXT: 2
    print(classify_mixed_product(Optional[Int](1), 13, False))
    # CHECK-NEXT: 3
    print(classify_mixed_product(Optional[Int](1), 14, True))
    # CHECK-NEXT: 4
    print(classify_mixed_product(Optional[Int](), 13, False))
    # CHECK-NEXT: 5
    print(classify_mixed_product(Optional[Int](1), 14, False))
    # CHECK-NEXT: 1
    print(classify_correlated_product(Optional[Int](), 17, True))
    # CHECK-NEXT: 2
    print(classify_correlated_product(Optional[Int](1), 17, False))
    # CHECK-NEXT: 3
    print(classify_correlated_product(Optional[Int](), 17, False))
    # CHECK-NEXT: 4
    print(classify_correlated_product(Optional[Int](1), 17, True))


def count_failing_guard(mut count: Int) -> Bool:
    count += 1
    return False


def test_guarded_reachability():
    # CHECK-LABEL: == test_guarded_reachability
    print("== test_guarded_reachability")
    var count = 0
    var flag = False
    match flag:
        case True:
            print("true")
        case False if count_failing_guard(count):
            print("guarded")
        case False:
            # CHECK-NEXT: fallback
            print("fallback")

    var number = 7
    match number:
        case 0:
            print("zero")
        case 0 | _ if count_failing_guard(count):
            print("guarded")
        case _:
            # CHECK-NEXT: literal fallback
            print("literal fallback")
    # CHECK-NEXT: guards: 2
    print("guards:", count)


def main():
    test_optional()
    test_guard()
    test_conditional_clauses()
    test_multiple_except()
    test_literals_guards_or()
    test_tuples_and_structs()
    test_lists()
    test_explicit_value_patterns()
    test_or_bindings()
    test_if_case()
    test_while_case()
    test_comptime_match()
    test_mixed_product()
    test_guarded_reachability()
