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
from std.reflection import reflect
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def same_type[A: AnyType, B: AnyType]() -> Bool:
    return reflect[A].name() == reflect[B].name()


def render(value: Some[Writable]) -> String:
    var text = String()
    text.write(value)
    return text^


# --- Write string literals and escape sequences ---


def test_escape_sequences() raises:
    var name = "Ada"
    var greeting = 'hello:\t"' + name + '"'
    assert_equal(greeting[byte=6], "\t")
    assert_equal(Int(greeting.as_bytes()[6]), 9)
    assert_equal(Int(greeting.as_bytes()[7]), 34)
    assert_equal(Int("\n".as_bytes()[0]), 10)
    assert_equal(greeting, 'hello:\t"Ada"')


def test_literal_binding_is_string() raises:
    var name = "Ada"
    assert_true(same_type[type_of(name), String]())
    assert_equal(name.byte_length(), 3)


def test_quote_styles() raises:
    var single = 'units: "rad"'
    var double = 'units: "rad"'
    var triple = """units:
rad"""
    assert_true(same_type[type_of(single), type_of(double)]())
    assert_true(same_type[type_of(triple), type_of(double)]())
    assert_equal(single, double)
    assert_true("\n" in triple)


# --- Build text with template strings ---


def test_template_string() raises:
    var item = "Apples"
    var cost = 1
    assert_equal(
        String(t"{item} cost ${cost} each, or ${cost * 2} for three"),
        "Apples cost $1 each, or $2 for three",
    )
    var line = String(t"{item},{cost}")
    assert_true(line == "Apples,1")
    assert_equal(String(t"{{{item}}}"), "{Apples}")


def test_template_string_is_writable_not_string() raises:
    var item = "Apples"
    # Named, not inline: type_of() on a temporary t-string crashes the
    # compiler on Linux.
    var status = t"{item} cost $1"
    assert_equal(render(status), "Apples cost $1")
    assert_false(same_type[type_of(status), String]())
    assert_true(same_type[type_of(String(status)), String]())


# --- Index text by byte or codepoint ---


def test_byte_indexing() raises:
    var word = "hello"
    assert_equal(word.byte_length(), 5)
    assert_equal(word.count_codepoints(), 5)
    assert_equal(word[byte=0:2], "he")
    assert_equal(word.count_codepoints(), word.byte_length())


def test_codepoint_indexing() raises:
    var label = "10°C"
    assert_equal("°".byte_length(), 2)
    assert_equal(label.byte_length(), 5)
    assert_equal(label.count_codepoints(), 4)
    assert_equal(label[codepoint=3], "C")


# --- Search and slice text ---


def test_find_and_slice() raises:
    var text = "hello, world"
    var found = text.find(",")
    assert_true(found)
    var comma_offset = found.value()
    assert_equal(comma_offset, 5)
    assert_equal(text[byte=0:comma_offset], "hello")
    assert_equal(text[byte = comma_offset + 1 :], " world")
    assert_true(text.find(";") is None)
    assert_true("hello" in text)
    assert_false(text.startswith("hi"))
    assert_true(text.startswith("hello"))


# --- Split, strip, and join fields ---


def test_split_strip_join() raises:
    var line = "  one, two, three\n"
    var words = List(line.strip().split(","))
    assert_equal(len(words), 3)
    var rows = List[String]()
    for word in words:
        rows.append(String(t"[{word}] [{word.strip()}]"))
    assert_equal(rows[0], "[one] [one]")
    assert_equal(rows[1], "[ two] [two]")
    assert_equal(rows[2], "[ three] [three]")
    assert_equal(words[1], " two")
    assert_equal(";".join(words), "one; two; three")


def test_pieces_are_string_spans() raises:
    var line = "  one, two, three\n"
    var words = List(line.strip().split(","))
    assert_equal(len(words), 3)
    comptime View = StringSpan[ImmAnyOrigin]
    assert_true(same_type[type_of(words), List[View]]())
    assert_true(same_type[type_of(line.strip()), View]())
    assert_true(same_type[type_of(line[byte=2]), View]())
    assert_true(same_type[type_of(line[byte=2:7]), View]())
    assert_true(same_type[type_of(line[codepoint=2]), View]())


# --- Keep a field as a `String` ---


def test_copy_slice_to_string() raises:
    var line = "hello, world"
    var slice: StringSpan = List(line.split(","))[0]
    var word = String(slice)
    line = "goodbye"
    assert_true(same_type[type_of(word), String]())
    assert_equal(word, "hello")
    assert_equal(line, "goodbye")


# --- Convert text to numbers ---


def half(field: StringSpan) raises -> Float64:
    return Float64(field) / 2


def test_convert_fields() raises:
    var line = "  3.5, 8\n"
    var fields = List(line.strip().split(","))
    var x = Float64(fields[0])
    var y = half(fields[1])
    assert_equal(x, 3.5)
    assert_equal(y, 4.0)


def test_conversion_ignores_whitespace() raises:
    assert_equal(Float64(" 3.5 "), 3.5)
    assert_equal(Int(" 8\n"), 8)


def test_conversion_raises() raises:
    var line = "  3.5x, 8\n"
    var fields = List(line.strip().split(","))
    with assert_raises(contains="3.5x"):
        _ = Float64(fields[0])
    with assert_raises(contains="8 items"):
        _ = Int("8 items")


# --- Slice a field ---


def test_slice_a_field() raises:
    var line = "red,3.14,8"
    var found = line.find(",")
    assert_true(found)
    var comma = found.value()
    assert_equal(comma, 3)
    assert_equal(line[byte = comma + 1 : comma + 5], "3.14")


# --- Fix the unhandled error ---


def test_fix_the_unhandled_error() raises:
    var line = "3.5,8"
    var fields = List(line.split(","))
    assert_equal(half(fields[1]), 4.0)


# --- Fix the string length check ---


def test_fix_the_string_length_check() raises:
    var line = "hello"
    assert_true(line.byte_length() > 0)
    assert_false("".byte_length() > 0)


# --- Fix the field comparison ---


def describe_order(second: StringSpan) -> String:
    if second == "green":
        return "green is second"
    else:
        return "green is out of order"


def test_fix_the_field_comparison() raises:
    var line = "red, green, blue"
    var colors = List(line.split(","))
    assert_equal(colors[1], " green")
    assert_equal(describe_order(colors[1]), "green is out of order")
    assert_true(colors[1].strip() == "green")


# --- Find the indexing bug ---


def test_find_the_indexing_bug() raises:
    var reading = "41.5°C"
    var found = reading.find("C")
    assert_true(found)
    var unit = found.value()
    assert_equal(unit, 6)
    assert_equal(reading[codepoint=5], "C")
    assert_equal(reading[codepoint=0:unit], "41.5°C")
    assert_equal(reading[byte=0:unit], "41.5°")


def main() raises:
    test_escape_sequences()
    test_literal_binding_is_string()
    test_quote_styles()
    test_template_string()
    test_template_string_is_writable_not_string()
    test_byte_indexing()
    test_codepoint_indexing()
    test_find_and_slice()
    test_split_strip_join()
    test_pieces_are_string_spans()
    test_copy_slice_to_string()
    test_convert_fields()
    test_conversion_ignores_whitespace()
    test_conversion_raises()
    test_slice_a_field()
    test_fix_the_unhandled_error()
    test_fix_the_string_length_check()
    test_fix_the_field_comparison()
    test_find_the_indexing_bug()
