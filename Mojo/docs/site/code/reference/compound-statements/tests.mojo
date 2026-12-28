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
# test_compound_statements.mojo
# Tests for compound-statements.mdx, in page order. Each `# --- X ---` banner
# matches a page heading.
#
# Compiler verified: 2026-12-15, Mojo 1.3.0.dev2026121017 (07012fe3)
# Last updated: 2026-12-15 (DOCS-3193: 1.3 accuracy pass)
#
# Page claims, and where each is verified:
#  1. if/elif/else picks the first true branch -> test_if_elif_else_chain
#  2. while repeats; break exits, continue skips -> test_while_*
#  3. for iterates; destructuring in the target -> test_for_range,
#     test_for_destructuring
#  3a. A type's __iter__() returns an iterator whose __next__() raises
#      StopIteration to end the loop -> test_for_custom_iterator
#  4. `for var` copies, `for ref` writes through -> test_for_conventions
#  5. Loop `else` runs without `break`, not with it -> test_*_else_*
#  5a. `guard` on a false condition exits the scope (return, continue);
#      a guard binding stays bound afterward -> test_guard_bool_exits_on_false,
#      test_guard_in_loop
#  6. try/except/else/finally run order -> test_try_full_structure_*
#  7. `except name` binds; bare `except` catches -> test_except_*
#  8. `raises T` infers the bound error's type -> test_typed_raises
#  8a. Mixed error types reach an untyped handler as their common type, or
#      as `Error` -> test_mixed_error_types
#  8b. Typed handlers: first accepting handler runs; a final untyped
#      handler (`except as name:` or `except:`) catches the rest ->
#      test_typed_handlers
#  9. `if case` on a `union` case binds its payload -> test_union_if_case
#  9a. A match takes the true branch even when it binds nothing ->
#      test_pattern_test_without_bindings
# 10. Each pattern type in the table matches as described ->
#     test_value_pattern, test_tuple_patterns,
#     test_struct_and_initializer_list_patterns, test_nested_patterns,
#     test_list_patterns
# 11. A bare name binds a new name; `==` compares -> test_bare_name_*
# 12. `ref` writes through, `var` copies; `as` binds -> test_ref_and_var_*,
#     test_as_binding
# 13. match: subject evaluated once, first case wins, no fall-through,
#     cases may align with `match` -> test_match_*
# 14. A false case condition continues; it runs only after its pattern
#     matches -> test_case_conditions
# 15. if case: value evaluated once, elif/else on a miss -> test_if_case,
#     test_if_case_evaluates_once
# 16. while case: value evaluated each iteration, `else` runs on exit ->
#     test_while_case
# 17. guard case: bindings stay in scope; `else` exits with return or
#     continue -> test_guard_case
# 18. `case _: pass` runs nothing -> test_match_catch_all_pass_runs_nothing
# 19. __enter__ result binds to `as`; __exit__ runs on exit and on error;
#     __exit__ is optional; several managers nest -> test_*context_manager*
# 20. comptime if/for/match -> test_comptime_*
# 21. Capture lists write through -> test_closure_with_capture_list
#
# Not tested here, because each is a compile-time error or warning and
# Bazel builds this file with `-Werror`. Checked by hand on Mojo
# 1.3.0.dev2026120317, 2026-12-03:
# - Excess body indentation is an error.
# - `x > 0 and print(...)` and `... if x > 0 else pass` are errors.
# - Assigning to a default (`imm`) loop variable is an error.
# - A `guard` `else` block that falls through is an error.
# - Names bound by `if case`, a body's `var`, and a `with ... as` target
#   are not visible after the statement.
# - A list pattern on a non-`Sized` subject, and a `*name` pattern on a
#   subject without slice subscripts, are errors.
# - The coverage warnings: a missing case names it (`Bool`, `Optional`, a
#   `union`); an `Int` match with only case conditions asks for `case _`;
#   repeated and post-catch-all cases are unreachable. `if case` and
#   `guard case` produce no coverage warning.
# - A `try` block with an error type no handler accepts is an error, and
#   a handler after a catch-all is unreachable (warning).
# - `if case .some(x) = o and x > 0:` is an error: the value absorbs
#   `and x > 0`, so `x` is unknown. A pattern test isn't a Bool expression.
# - `comptime if` on a runtime value is an error; `var` and `ref` bindings
#   in `comptime match` are errors.
from std.reflection import reflect
from std.sys import size_of
from std.testing import assert_equal, assert_false, assert_true


# --- If statements ---


def test_if_elif_else_chain() raises:
    var result: String
    var x = 5
    if x > 0:
        result = "positive"
    elif x < 0:
        result = "negative"
    elif x == 0:
        result = "zero"
    else:
        result = "you should never get here"
    assert_equal(result, "positive")

    x = -3
    if x > 0:
        result = "positive"
    elif x < 0:
        result = "negative"
    elif x == 0:
        result = "zero"
    assert_equal(result, "negative")

    x = 0
    if x > 0:
        result = "positive"
    elif x < 0:
        result = "negative"
    elif x == 0:
        result = "zero"
    assert_equal(result, "zero")


def test_single_line_if() raises:
    var result = String("placeholder")
    var x = 5
    # `mojo format` splits a one-line body, which would remove what this
    # test checks.
    # fmt: off
    if x > 0: result = "positive"
    # fmt: on
    assert_equal(result, "positive")


# --- While loops ---


def test_while_basic() raises:
    var count = 0
    var total = 0
    while count < 10:
        total += count
        count += 1
    assert_equal(count, 10)
    assert_equal(total, 45)  # 0+1+...+9


def test_while_break_continue() raises:
    # break exits the loop, continue skips to the next iteration.
    var processed = 0
    var i = 0
    while True:
        if i >= 10:
            break
        if i % 2 == 1:
            i += 1
            continue
        processed += 1
        i += 1
    assert_equal(processed, 5)  # 0, 2, 4, 6, 8


# --- For loops ---


def test_for_range() raises:
    var total = 0
    for i in range(10):
        total += i
    assert_equal(total, 45)


def test_for_destructuring() raises:
    # Tuple unpacking in the loop target.
    var pairs = [("a", 1), ("b", 2), ("c", 3)]
    var total = 0
    for _key, value in pairs:
        total += value
    assert_equal(total, 6)


struct Countdown(Iterable):
    var start: Int

    comptime IteratorType[
        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]
    ]: Iterator = CountdownIter

    def __init__(out self, start: Int):
        self.start = start

    def __iter__(ref self) -> CountdownIter:
        return CountdownIter(self.start)


struct CountdownIter(Iterator, Movable):
    comptime Element = Int
    var n: Int

    def __init__(out self, n: Int):
        self.n = n

    def __next__(mut self) raises StopIteration -> Int:
        if self.n == 0:
            raise StopIteration()
        self.n -= 1
        return self.n + 1


def test_for_custom_iterator() raises:
    var seen: List[Int] = []
    for i in Countdown(3):
        seen.append(i)
    assert_true(seen == [3, 2, 1])


# --- Loop variable bindings ---


def test_for_conventions() raises:
    var list: List[String] = ["a", "b", "c", "d"]

    for var item in list:
        item = item + "x"  # works. item is mutable copy of list element
        # print(item) # prints "ax", then "bx", "cx", and "dx"
        assert_true(item.endswith("x"))
    assert_true(list == ["a", "b", "c", "d"])  # list is unchanged
    # print(list) # unchanged

    for ref item in list:
        item = item + "x"
        # mutability picked up in reference to list element
        # print(item) # prints "ax", then "bx", "cx", and "dx"
        assert_true(item.endswith("x"))
    assert_true(list == ["ax", "bx", "cx", "dx"])  # list is changed
    # print(list) # changed to ["ax", "bx", "cx", "dx"]


# --- Loops and else clauses ---


def test_for_else_no_break() raises:
    # else runs when the loop completes without break.
    var items = [1, 2, 3]
    var target = 99
    var found = False
    var ran_else = False
    for item in items:
        if item == target:
            found = True
            break
    else:
        ran_else = True
    assert_false(found)
    assert_true(ran_else)


def test_for_else_with_break() raises:
    # else does NOT run when break exits the loop.
    var items = [1, 2, 3]
    var target = 2
    var found = False
    var ran_else = False
    for item in items:
        if item == target:
            found = True
            break
    else:
        ran_else = True
    assert_true(found)
    assert_false(ran_else)


def test_while_else_no_break() raises:
    var i = 0
    var ran_else = False
    assert_false(ran_else)  # sentinel: must transition to True via else
    while i < 5:
        i += 1
    else:
        ran_else = True
    assert_equal(i, 5)
    assert_true(ran_else)


# --- Guard statement ---


# Mirrors the page's `roll()`, with the coin toss passed in so the result
# is deterministic.
def _roll(toss: Bool, die: Int64) -> Optional[Int64]:
    guard toss else:
        return None
    return die


def test_guard_bool_exits_on_false() raises:
    assert_true(_roll(True, 4))
    assert_equal(_roll(True, 4).value(), 4)
    assert_false(_roll(False, 4))


def test_guard_in_loop() raises:
    var rolls: List[Optional[Int]] = [3, None, 5, None, 6]
    var score = 0
    var turns = 0
    for roll in rolls:
        guard case .some(value) = roll else:
            continue
        score += value  # value remains bound after the guard
        turns += 1
    assert_equal(score, 14)
    assert_equal(turns, 3)


# --- Error handling ---


def _risky() raises:
    raise Error("oops")


def test_try_except_basic() raises:
    var caught = False
    try:
        _risky()
    except:
        caught = True
    assert_true(caught)


# --- Structure ---


def test_try_full_structure_no_error() raises:
    # try -> else -> finally when no error fires.
    var sequence = String("")
    try:
        sequence += "T"
    except _:
        sequence += "E"
    else:
        sequence += "L"
    finally:
        sequence += "F"
    assert_equal(sequence, "TLF")


def test_try_full_structure_with_error() raises:
    # try -> except -> finally when an error fires.
    var sequence = String("")
    try:
        sequence += "T"
        _risky()
    except e:
        sequence += "E"
    else:
        sequence += "L"
    finally:
        sequence += "F"
    assert_equal(sequence, "TEF")


# --- Error binding ---


def test_except_with_binding() raises:
    var msg = String("")
    try:
        _risky()
    except e:
        msg = String(e)
    assert_true("oops" in msg)


def test_except_without_binding() raises:
    var caught = False
    try:
        _risky()
    except:
        caught = True
    assert_true(caught)


# --- Typed errors ---


@fieldwise_init
struct NetworkError(ImplicitlyCopyable, Movable, Writable):
    var message: String
    var code: Int

    def write_to[W: Writer](self, mut writer: W):
        writer.write("NetworkError(code=", self.code, "): ", self.message)


def _fetch() raises NetworkError -> String:
    raise NetworkError("HTCPCP", 418)


def test_typed_raises() raises:
    # raises Type infers the bound error's type and allows field access.
    var code = 0
    var msg = String("placeholder")
    try:
        _ = _fetch()
    except e:
        code = e.code
        msg = e.message
    assert_equal(code, 418)
    assert_equal(msg, "HTCPCP")


def same_type[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


def _other_fetch() raises NetworkError -> String:
    raise NetworkError("teapot", 418)


def test_mixed_error_types() raises:
    # Two raising types with no common type: the handler receives `Error`.
    var is_error = False
    var msg = String("")
    try:
        _risky()
        _ = _fetch()
    except e:
        is_error = same_type[type_of(e), Error]()
        msg = String(e)
    assert_true(is_error)
    assert_true("oops" in msg)

    # Two calls that raise the same type: the handler keeps that type.
    var code = 0
    try:
        _ = _fetch()
        _ = _other_fetch()
    except e:
        code = e.code
    assert_equal(code, 418)


# --- Typed handlers ---


def _save(page: String) raises:
    raise Error("disk full")


def _fetch_and_save(fail_fetch: Bool) -> String:
    try:
        var page = String("page")
        if fail_fetch:
            page = _fetch()
        _save(page)
    except NetworkError as error:
        return String(t"network error {error.code}")
    except as error:
        return String(t"other error: {error}")
    return "saved"


def _fetch_and_save_named(fail_fetch: Bool) -> String:
    # `except name:` also works as the final untyped handler.
    try:
        var page = String("page")
        if fail_fetch:
            page = _fetch()
        _save(page)
    except NetworkError as error:
        return String(t"network error {error.code}")
    except error:
        return String(t"other error: {error}")
    return "saved"


def _fetch_and_save_bare(fail_fetch: Bool) -> String:
    try:
        var page = String("page")
        if fail_fetch:
            page = _fetch()
        _save(page)
    except NetworkError as error:
        return String(t"network error {error.code}")
    except:
        return "other error"
    return "saved"


def test_typed_handlers() raises:
    # The first handler whose type accepts the error runs.
    assert_equal(_fetch_and_save(True), "network error 418")
    # The final untyped handler catches the remaining Error.
    assert_equal(_fetch_and_save(False), "other error: disk full")
    assert_equal(_fetch_and_save_bare(True), "network error 418")
    assert_equal(_fetch_and_save_bare(False), "other error")
    assert_equal(_fetch_and_save_named(True), "network error 418")
    assert_equal(_fetch_and_save_named(False), "other error: disk full")


# --- Cases and pattern tests ---


union SampleUnion:
    case first()  # No data
    case second(String)  # One value
    case third(Int, String)  # Two values


def _union_payload(value: SampleUnion) -> String:
    if case .third(i, s) = value:
        return String(t"third case with {i} {s}")
    return "not third"


def test_union_if_case() raises:
    assert_equal(
        _union_payload(SampleUnion.third(42, "world")),
        "third case with 42 world",
    )
    assert_equal(_union_payload(SampleUnion.second("x")), "not third")
    assert_equal(_union_payload(SampleUnion.first()), "not third")


def test_pattern_test_without_bindings() raises:
    var missing: Optional[Int] = None
    var took_none_branch = False
    if case .none = missing:
        took_none_branch = True
    assert_true(took_none_branch)

    var code = 200
    var took_literal_branch = False
    if case 200 = code:
        took_literal_branch = True
    assert_true(took_literal_branch)


# --- Pattern types ---


@fieldwise_init
struct Point(Copyable, Equatable, Writable):
    var x: Int
    var y: Int


def _compare_to(threshold: Int, sample: Int) -> String:
    match sample:
        case == threshold:
            return "at threshold"
        case _:
            return "off threshold"


def _quadrant(x: Int, y: Int) -> String:
    match x > 0, y > 0:
        case True, True:
            return "I"
        case False, True:
            return "II"
        case False, False:
            return "III"
        case True, False:
            return "IV"


def _corner(x: Int, y: Int) -> String:
    match (x, y):
        case (0, 0):
            return "origin"
        case _:
            return "other"


def _struct_kind(p: Point) -> String:
    match p:
        case Point(x=0, y=0):
            return "origin"
        case {x = 1, y = 1}:
            return "unit"
        case _:
            return "other"


def _describe_marker(marker: Optional[Point]) -> String:
    match marker:
        case .some(Point(x=0, y=0)):
            return "at origin"
        case .some(Point(x=x, y=y)) if x == y:
            return "on diagonal"
        case .none:
            return "no marker"
        case _:
            return "elsewhere"


def _summarize(samples: List[Int]) -> String:
    match samples:
        case []:
            return "empty"
        case [first, *middle, last]:
            return String(first, " ", len(middle), " ", last)
        case _:
            return "single"


def test_value_pattern() raises:
    assert_equal(_compare_to(10, 10), "at threshold")
    assert_equal(_compare_to(10, 3), "off threshold")


def test_tuple_patterns() raises:
    assert_equal(_quadrant(1, 1), "I")
    assert_equal(_quadrant(-1, 1), "II")
    assert_equal(_quadrant(-1, -1), "III")
    assert_equal(_quadrant(1, -1), "IV")
    assert_equal(_corner(0, 0), "origin")
    assert_equal(_corner(0, 1), "other")


def test_struct_and_initializer_list_patterns() raises:
    assert_equal(_struct_kind(Point(0, 0)), "origin")
    assert_equal(_struct_kind(Point(1, 1)), "unit")
    assert_equal(_struct_kind(Point(2, 0)), "other")


def test_nested_patterns() raises:
    assert_equal(_describe_marker(Optional(Point(0, 0))), "at origin")
    assert_equal(_describe_marker(Optional(Point(3, 3))), "on diagonal")
    assert_equal(_describe_marker(None), "no marker")
    assert_equal(_describe_marker(Optional(Point(1, 2))), "elsewhere")


def test_list_patterns() raises:
    assert_equal(_summarize([]), "empty")
    assert_equal(_summarize([1, 2, 3, 4]), "1 2 4")
    # A length-1 list fails [first, *middle, last], so it falls through.
    assert_equal(_summarize([5]), "single")
    # With *middle, two elements are enough; middle captures none.
    assert_equal(_summarize([7, 9]), "7 0 9")


# --- Bindings ---


def _check_limit(reading: Int) -> Int:
    var limit = 100
    match reading:
        case == limit:
            return -1
        case limit:
            return limit


def test_bare_name_binds_new_name() raises:
    assert_equal(_check_limit(100), -1)
    # The bare `limit` binds the reading instead of comparing with 100.
    assert_equal(_check_limit(42), 42)


def test_ref_and_var_bindings() raises:
    var marker = Point(4, 0)
    match marker:
        case Point(x=ref x, y=0):
            x = 0
        case Point(x=var x, y=_):
            x += 1
    assert_equal(marker.x, 0)  # ref wrote through

    var other = Point(4, 2)
    var copied = 0
    match other:
        case Point(x=ref x, y=0):
            x = 0
        case Point(x=var x, y=_):
            x += 1
            copied = x
    assert_equal(copied, 5)
    assert_equal(other.x, 4)  # var changed only the copy


def _as_binding(status_code: Int) -> Int:
    match status_code:
        case 404 as code:
            return code
        case _:
            return 0


def test_as_binding() raises:
    assert_equal(_as_binding(404), 404)
    assert_equal(_as_binding(200), 0)


# --- Pattern matching ---


# --- match ---


def _status_text(status_code: Int) -> String:
    match status_code:
        case 200:
            return "ok"
        case 301 | 302:
            return "redirect"
        case code if code >= 500:
            return String("server error ", code)
        case _:
            return "other"


def test_match_basic() raises:
    assert_equal(_status_text(200), "ok")
    assert_equal(_status_text(302), "redirect")
    assert_equal(_status_text(503), "server error 503")
    # A false guard continues to the next case.
    assert_equal(_status_text(418), "other")


def _next_code(mut calls: Int) -> Int:
    calls += 1
    return 7


def test_match_subject_evaluated_once() raises:
    var calls = 0
    var result: String
    match _next_code(calls):
        case 1:
            result = "one"
        case 2:
            result = "two"
        case _:
            result = "other"
    assert_equal(result, "other")
    assert_equal(calls, 1)


def _first_wins_hits(code: Int) -> Int:
    var hits = 0
    match code:
        case 2:
            hits += 1
        case value if value > 0:
            hits += 10
        case _:
            pass
    return hits


def test_match_first_case_wins() raises:
    # 2 also satisfies the guard; only the first matching body runs.
    assert_equal(_first_wins_hits(2), 1)


# fmt: off
def _aligned_cases(code: Int) -> String:
    match code:
    case 2:
        return "two"
    case _:
        return "other"
# fmt: on


def test_match_case_alignment() raises:
    assert_equal(_aligned_cases(2), "two")


# --- Case conditions ---


def _classify(maybe_reading: Optional[Int]) -> String:
    match maybe_reading:
        case .some(reading) if reading > 0:
            return String("positive reading: ", reading)
        case .some(reading) if reading < 0:
            return String("negative reading: ", reading)
        case .some(reading) if reading == 0:
            return "zero reading"
        case _:
            return "no reading"


def _note_check(mut checks: Int) -> Bool:
    checks += 1
    return True


def _checks_run(maybe_reading: Optional[Int]) -> Int:
    var checks = 0
    match maybe_reading:
        case .some(_) if _note_check(checks):
            pass
        case _:
            pass
    return checks


def test_case_conditions() raises:
    # False conditions continue to the next case.
    assert_equal(_classify(7), "positive reading: 7")
    assert_equal(_classify(-3), "negative reading: -3")
    assert_equal(_classify(0), "zero reading")
    assert_equal(_classify(None), "no reading")
    # The condition runs only after its pattern matches.
    assert_equal(_checks_run(5), 1)
    assert_equal(_checks_run(None), 0)


# --- if case ---


def _pick(primary: Optional[Int], backup: Optional[Int]) -> String:
    if case .some(reading) = primary:
        return String("primary ", reading)
    elif case .some(reading) = backup:
        return String("backup ", reading)
    else:
        return "no reading"


def test_if_case() raises:
    assert_equal(_pick(Optional(1), Optional(2)), "primary 1")
    assert_equal(_pick(None, Optional(2)), "backup 2")
    assert_equal(_pick(None, None), "no reading")


def test_if_case_evaluates_once() raises:
    var calls = 0
    var hit = False
    if case 7 = _next_code(calls):
        hit = True
    assert_true(hit)
    assert_equal(calls, 1)


# --- while case ---


struct JobQueue:
    var jobs: List[Int]
    var calls: Int

    def __init__(out self, var jobs: List[Int]):
        self.jobs = jobs^
        self.calls = 0

    def next_job(mut self) -> Optional[Int]:
        self.calls += 1
        if self.jobs:
            return self.jobs.pop()
        return None


def test_while_case() raises:
    var queue = JobQueue([3, 2, 1])
    var total = 0
    var else_runs = 0
    while case .some(job) = queue.next_job():
        total += job
    else:
        else_runs += 1
    assert_equal(total, 6)
    assert_equal(else_runs, 1)
    # Three matching calls, then one that returns None and ends the loop.
    assert_equal(queue.calls, 4)


# --- guard case ---


def _show(maybe_reading: Optional[Int]) -> String:
    guard case .some(reading) = maybe_reading else:
        return "no reading"
    return String(t"reading: {reading}")  # `reading` is in scope here


def _sum_present(items: List[Optional[Int]]) -> Int:
    var total = 0
    for item in items:
        guard case .some(value) = item else:
            continue
        total += value
    return total


def test_guard_case() raises:
    assert_equal(_show(5), "reading: 5")
    assert_equal(_show(None), "no reading")
    var items: List[Optional[Int]] = [1, None, 3]
    assert_equal(_sum_present(items), 4)


# --- Coverage ---


def _single_case_hits(code: Int) -> Int:
    var hits = 0
    match code:
        case 1:
            hits += 1
        case _:
            pass
    return hits


def test_match_catch_all_pass_runs_nothing() raises:
    # `case _: pass` catches 9 and does nothing, as Exhaustiveness advises.
    assert_equal(_single_case_hits(9), 0)
    assert_equal(_single_case_hits(1), 1)


# --- Context managers ---


# --- How context managers work ---


struct Scope(ImplicitlyCopyable):
    var label: String

    def __init__(out self, label: String):
        self.label = label

    def __enter__(self) -> Self:
        # perform setup tasks
        # print(t"entering {self.label}") Not needed for testing
        return self

    def __exit__(self):
        # perform cleanup tasks
        # print(t"exiting {self.label}") Not needed for testing
        pass


def test_custom_context_manager() raises:
    with Scope("setup") as s:
        assert_equal(s.label, "setup")


struct Logged[origin: MutOrigin](ImplicitlyCopyable):
    var label: String
    var log: Pointer[List[String], Self.origin]

    def __init__(
        out self, label: String, log: Pointer[List[String], Self.origin]
    ):
        self.label = label
        self.log = log

    def __enter__(self) -> Self:
        self.log[].append(String(t"enter {self.label}"))
        return self

    def __exit__(self):
        self.log[].append(String(t"exit {self.label}"))


struct EnterOnly:
    def __init__(out self):
        pass

    def __enter__(self) -> Int:
        return 7


def _boom() raises:
    raise Error("boom")


def test_context_manager_enter_only() raises:
    # A manager without __exit__ is valid.
    with EnterOnly() as n:
        assert_equal(n, 7)


def test_multiple_context_managers_nest() raises:
    var log = List[String]()
    var ptr = Pointer(to=log)
    with Logged("a", ptr) as a, Logged("b", ptr) as b:
        ptr[].append(String(t"inside {a.label} {b.label}"))
    assert_true(log == ["enter a", "enter b", "inside a b", "exit b", "exit a"])


def test_context_manager_exit_runs_on_error() raises:
    var log = List[String]()
    var ptr = Pointer(to=log)
    try:
        with Logged("err", ptr):
            _boom()
    except _:
        ptr[].append("caught")
    assert_true(log == ["enter err", "exit err", "caught"])


# --- Compile-time control flow ---


# --- comptime if ---


def test_comptime_if() raises:
    # Either branch may be selected depending on the target.
    var label: String
    comptime if size_of[Int]() == 8:
        label = "64-bit"
    else:
        label = "Probably 32-bit"
    # The branch that ran must match the target's Int width.
    comptime expected = "64-bit" if size_of[Int]() == 8 else "Probably 32-bit"
    assert_equal(label, expected)


# --- comptime for ---


def test_comptime_for() raises:
    # The loop unrolls at compile time; body emits as total += 0; total += 1; ...
    var total = 0
    comptime for i in range(5):
        total += i
    assert_equal(total, 10)  # 0+1+2+3+4


# --- comptime match ---


def _element_kind[T: AnyType]() -> String:
    comptime match T:
        case == Int:
            return "integer"
        case == String:
            return "string"
        case _:
            return "other"


def test_comptime_match() raises:
    assert_equal(_element_kind[Int](), "integer")
    assert_equal(_element_kind[String](), "string")
    assert_equal(_element_kind[Float64](), "other")


# --- Scopes ---


def test_closure_with_capture_list() raises:
    # {mut count} captures by mutable reference.
    var count = 0

    def inner() {mut count}:
        count += 1

    inner()
    inner()
    inner()
    assert_equal(count, 3)


def main() raises:
    test_if_elif_else_chain()
    test_single_line_if()
    test_while_basic()
    test_while_break_continue()
    test_for_range()
    test_for_destructuring()
    test_for_custom_iterator()
    test_for_conventions()
    test_for_else_no_break()
    test_for_else_with_break()
    test_while_else_no_break()
    test_guard_bool_exits_on_false()
    test_guard_in_loop()
    test_try_except_basic()
    test_try_full_structure_no_error()
    test_try_full_structure_with_error()
    test_except_with_binding()
    test_except_without_binding()
    test_typed_raises()
    test_mixed_error_types()
    test_typed_handlers()
    test_union_if_case()
    test_pattern_test_without_bindings()
    test_value_pattern()
    test_tuple_patterns()
    test_struct_and_initializer_list_patterns()
    test_nested_patterns()
    test_list_patterns()
    test_bare_name_binds_new_name()
    test_ref_and_var_bindings()
    test_as_binding()
    test_match_basic()
    test_match_subject_evaluated_once()
    test_match_first_case_wins()
    test_match_case_alignment()
    test_case_conditions()
    test_if_case()
    test_if_case_evaluates_once()
    test_while_case()
    test_guard_case()
    test_match_catch_all_pass_runs_nothing()
    test_custom_context_manager()
    test_context_manager_enter_only()
    test_multiple_context_managers_nest()
    test_context_manager_exit_runs_on_error()
    test_comptime_if()
    test_comptime_for()
    test_comptime_match()
    test_closure_with_capture_list()
