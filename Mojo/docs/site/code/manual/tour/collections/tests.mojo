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
# tests.mojo
# Tests for collections.mdx prose claims and for the examples that aren't
# complete programs. Each complete example is a `stepN_*.mojo` file whose
# output is checked against `# CHECK:` lines.
#
# Type-identity claims compare `reflect[...].name()` of two types rather than
# a hard-coded name string.
#
# Page claims, and where each is verified:
#   1. A bare literal is an `Array[Int, 4]`; `Array[Int, 4]()` declares an
#      array of default-initialized elements that can be assigned.
#      -> test_bare_literal_is_array, test_array_constructor
#   2. `: List` makes the same literal a `List`; a bare literal has no
#      `append()`. Literals infer `Int` and `Float64`; a parameter such as
#      `List[Int16]` picks another element type.
#      -> test_annotated_literal_is_list, test_literal_element_types
#   3. An `Array` or a `List` supports indexing and slicing; start, stop,
#      and step default as described; a contiguous slice is a view, and a
#      noncontiguous slice is a copy.
#      -> test_index_and_slice, test_slice_defaults, test_slice_is_view,
#         test_noncontiguous_slice_is_copy
#   4. `for ref` changes the stored values, and `range(len(values))` counts
#      positions.
#      -> test_for_ref, test_range_counts_positions
#   5. `in` and `not in` test membership in arrays and lists.
#      -> test_sequence_membership
#   6. A dictionary literal is a `Dict[String, Int]`; `items()` yields entries
#      with `key` and `value`; `get()` returns the value or the default; `in`
#      tests for a key, not a value.
#      -> test_dict_literal_get_and_in, test_dict_in_tests_keys
#   6a. Worth knowing: `get()` without a default returns an `Optional`, and
#      `guard case` extracts the value or leaves scope.
#      -> test_get_returns_optional, test_guard_case_get
#   7. A list comprehension builds a `List`, braces with values build a
#      `Set`, and braces with `key: value` build a `Dict`. The filter runs
#      before the element expression.
#      -> test_comprehension_result_types, test_filter_runs_first
#   8. `sort()` needs no import, orders by UTF-8 bytes (uppercase before
#      lowercase), and with a comparison function needs no `Comparable`
#      elements.
#      -> test_sort_byte_order, test_sort_without_comparable
#   9. Test yourself: the corrected programs, the "Trace" answer, and the
#      "Predict the sort order" answer.
#      -> test_fix_*, test_trace_list_comprehension,
#         test_predict_sort_order
#
# Not tested (the page shows or claims these as errors, so a passing build
# can't contain them; each is hand-verified with `mojo`):
#   - `colors[-1]` on a `List` or an `Array` (constraint: negative indexing
#     is not supported)
#   - `value *= 2` with a plain `for value in values` binding, in the loop
#     section and in "Fix the loop that modifies elements" (expression must
#     be mutable)
#   - a variable declared inside a loop body is out of scope after the loop
#   - `append()` on the bare-literal `colors` in "Fix the growing collection"
#     (`Array` has no attribute `append`)
#   - `for name, score in scores.items()` in "Fix dictionary iteration"
#     (cannot unpack the entry into 2 values)
#
# Not tested (process-level behavior):
#   - an index past the end stops the program with an out-of-bounds error
#     (hand-verified: "index 5 is out of bounds, valid range is 0 to 2")
from std.collections import Set
from std.reflection import reflect
from std.testing import assert_equal, assert_false, assert_true


def same_type[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


@fieldwise_init
struct Unordered(Copyable):
    var rank: Int


def higher_rank(a: Unordered, b: Unordered) -> Bool:
    return a.rank > b.rank


def descending(a: Int, b: Int) -> Bool:
    return a > b


def lookup_or_sentinel(scores: Dict[String, Int], name: String) -> Int:
    guard case .some(value) = scores.get(name) else:
        return -1
    return value


# --- Create an array ---


def test_bare_literal_is_array() raises:
    var numbers = [1, 2, 3, 4]
    assert_true(same_type[type_of(numbers), Array[Int, 4]]())
    numbers[0] = 5
    assert_equal(String(numbers), "[5, 2, 3, 4]")


def test_array_constructor() raises:
    var numbers = Array[Int, 4]()
    assert_equal(String(numbers), "[0, 0, 0, 0]")
    numbers[0] = 1
    assert_equal(numbers[0], 1)
    assert_equal(len(numbers), 4)


# --- Create a list ---


def test_annotated_literal_is_list() raises:
    var colors: List = ["red", "green", "blue"]
    assert_true(same_type[type_of(colors), List[String]]())
    colors.append("yellow")
    colors.insert(3, "purple")
    assert_equal(colors.pop(2), "blue")
    assert_equal(String(colors), "[red, green, purple, yellow]")


def test_literal_element_types() raises:
    var counts: List = [1, 2, 3]
    var weights: List = [1.5, 2.5]
    var small: List[Int16] = [1, 2]
    var ratios: List[Float32] = [0.5, 0.25]
    assert_true(same_type[type_of(counts[0]), Int]())
    assert_true(same_type[type_of(weights[0]), Float64]())
    assert_true(same_type[type_of(small[0]), Int16]())
    assert_true(same_type[type_of(ratios[0]), Float32]())
    assert_equal(String(counts), "[1, 2, 3]")
    assert_equal(String(weights), "[1.5, 2.5]")
    assert_equal(String(small), "[1, 2]")
    assert_equal(String(ratios), "[0.5, 0.25]")


# --- Access elements and slices ---


def test_index_and_slice() raises:
    var colors: List = ["red", "green", "blue", "yellow"]
    assert_equal(colors[0], "red")
    assert_equal(colors[len(colors) - 1], "yellow")
    assert_equal(String(colors[1:3]), "[green, blue]")

    var numbers = [1, 2, 3, 4]
    assert_equal(String(numbers[1:3]), "[2, 3]")


def test_slice_defaults() raises:
    var colors: List = ["red", "green", "blue", "yellow"]
    assert_equal(String(colors[1:]), "[green, blue, yellow]")
    assert_equal(String(colors[:2]), "[red, green]")
    assert_equal(String(colors[0::2]), "[red, blue]")


def test_slice_is_view() raises:
    var colors: List = ["red", "green", "blue", "yellow"]
    var view = colors[1:3]
    view[0] = "teal"
    assert_equal(colors[1], "teal")
    assert_true(same_type[type_of(view), Span[String, origin_of(colors)]]())


def test_noncontiguous_slice_is_copy() raises:
    var colors: List = ["red", "green", "blue", "yellow"]
    var picked = colors[0::2]
    assert_true(same_type[type_of(picked), List[String]]())
    picked[0] = "teal"
    assert_equal(colors[0], "red")


# --- Loop over a collection ---


def test_for_ref() raises:
    var values = [1, 2, 3, 4]
    for ref value in values:
        value *= 2
    assert_equal(String(values), "[2, 4, 6, 8]")


def test_range_counts_positions() raises:
    var values = [1, 2, 3]
    var positions: List[Int] = []
    for i in range(len(values)):
        positions.append(i)
    assert_equal(String(positions), "[0, 1, 2]")


# --- Test membership in a sequence ---


def test_sequence_membership() raises:
    var colors = ["red", "green", "blue"]
    var sizes: List = ["small", "medium", "large"]
    assert_true("green" in colors)
    assert_false("purple" in colors)
    assert_true("extra-large" not in sizes)
    assert_false("small" not in sizes)


# --- Store and look up values in a dictionary ---


def test_dict_literal_get_and_in() raises:
    var scores = {"Ada": 95, "Grace": 92}
    assert_true(same_type[type_of(scores), Dict[String, Int]]())
    scores["Linus"] = 88
    scores["Grace"] = 94
    assert_equal(len(scores), 3)

    var report = String()
    for entry in scores.items():
        report.write(t"{entry.key}: {entry.value}\n")
    assert_equal(report, "Ada: 95\nGrace: 94\nLinus: 88\n")

    assert_equal(scores.get("Ada", 0), 95)
    assert_equal(scores.get("Alan", 0), 0)
    assert_false("Chris" in scores)
    assert_true("Ada" in scores)


def test_dict_in_tests_keys() raises:
    var capitals = {"France": "Paris", "Japan": "Tokyo"}
    assert_true("France" in capitals)
    assert_false("Paris" in capitals)


def test_get_returns_optional() raises:
    var scores = {"Ada": 95, "Grace": 92}
    assert_true(same_type[type_of(scores.get("Ada")), Optional[Int]]())
    assert_false(Bool(scores.get("Alan")))


def test_guard_case_get() raises:
    var scores = {"Ada": 95, "Grace": 92}
    assert_equal(lookup_or_sentinel(scores, "Ada"), 95)
    assert_equal(lookup_or_sentinel(scores, "Alan"), -1)


# --- Create a collection with a comprehension ---


def test_comprehension_result_types() raises:
    var values = [1, 2, 3, 4, 5]
    assert_true(same_type[type_of([v for v in values]), List[Int]]())
    assert_true(same_type[type_of({v for v in values}), Set[Int]]())
    var lengths = {String(v): v for v in values}
    assert_true(same_type[type_of(lengths), Dict[String, Int]]())


def test_filter_runs_first() raises:
    # Indexing past the end stops the program, so this passes only if the
    # filter rejects position 5 before the element expression runs.
    var colors: List = ["red", "green", "blue"]
    var picked = [colors[i] for i in [0, 5, 2] if i < len(colors)]
    assert_equal(String(picked), "[red, blue]")


# --- Sort a list ---


def test_sort_byte_order() raises:
    var names: List = ["zoe", "Zoe", "Ada", "ada"]
    sort(names)
    assert_equal(String(names), "[Ada, Zoe, ada, zoe]")


def test_sort_without_comparable() raises:
    var items = [Unordered(1), Unordered(3), Unordered(2)]
    sort(items, higher_rank)
    assert_equal(items[0].rank, 3)
    assert_equal(items[2].rank, 1)


# --- Test yourself ---


def test_fix_growing_collection() raises:
    var colors: List = ["red", "green", "blue"]
    colors.append("yellow")
    assert_equal(String(colors), "[red, green, blue, yellow]")


def test_fix_dictionary_iteration() raises:
    var scores = {"Ada": 95, "Grace": 92}
    var report = String()
    for entry in scores.items():
        report.write(t"{entry.key}: {entry.value}\n")
    assert_equal(report, "Ada: 95\nGrace: 92\n")


def test_trace_list_comprehension() raises:
    var values = [5, 2, 8]
    var small = [value for value in values if value < 6]
    assert_true(same_type[type_of(values), Array[Int, 3]]())
    assert_true(same_type[type_of(small), List[Int]]())
    small.append(1)
    sort(small)
    assert_equal(String(small), "[1, 2, 5]")


def test_fix_dictionary_lookup_bug() raises:
    var scores = {"Ada": 95, "Grace": 92}
    assert_equal(scores.get("ada", 0), 0)
    assert_equal(scores.get("Ada", 0), 95)


def test_fix_loop_modifies_elements() raises:
    var values = [1, 2, 3]
    for ref value in values:
        value *= 2
    assert_equal(String(values), "[2, 4, 6]")


def test_predict_sort_order() raises:
    var values: List = [3, 1, 4, 2]
    sort(values, descending)
    assert_equal(String(values), "[4, 3, 2, 1]")


def main() raises:
    test_bare_literal_is_array()
    test_array_constructor()
    test_annotated_literal_is_list()
    test_literal_element_types()
    test_index_and_slice()
    test_slice_defaults()
    test_slice_is_view()
    test_noncontiguous_slice_is_copy()
    test_for_ref()
    test_range_counts_positions()
    test_sequence_membership()
    test_dict_literal_get_and_in()
    test_dict_in_tests_keys()
    test_get_returns_optional()
    test_guard_case_get()
    test_comprehension_result_types()
    test_filter_runs_first()
    test_sort_byte_order()
    test_sort_without_comparable()
    test_fix_growing_collection()
    test_fix_dictionary_iteration()
    test_trace_list_comprehension()
    test_fix_dictionary_lookup_bug()
    test_fix_loop_modifies_elements()
    test_predict_sort_order()
