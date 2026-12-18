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

from std.base64 import b16decode, b16encode, b64decode, b64encode
from std.base64._b64decode import (
    _b64decode,
    _compact_base64_values,
    _count_base64_chars,
    _decode_base64_block,
)
from std.math import iota
from std.sys import CompilationTarget, simd_byte_width


from std.testing import assert_equal, assert_raises
from std.testing import TestSuite


def bytes_of(str: StringSpan[_]) -> List[Byte]:
    return List[Byte](str.as_bytes())


def test_b64encode() raises:
    assert_equal(b64encode("a"), "YQ==")

    assert_equal(b64encode("fo"), "Zm8=")

    assert_equal(b64encode("Hello Mojo!!!"), "SGVsbG8gTW9qbyEhIQ==")

    assert_equal(b64encode("Hello 🔥!!!"), "SGVsbG8g8J+UpSEhIQ==")

    assert_equal(
        b64encode("the quick brown fox jumps over the lazy dog"),
        "dGhlIHF1aWNrIGJyb3duIGZveCBqdW1wcyBvdmVyIHRoZSBsYXp5IGRvZw==",
    )

    assert_equal(b64encode("ABCDEFabcdef"), "QUJDREVGYWJjZGVm")
    assert_equal(b64encode("\x00\n\x14\x1e(2<FPZdn"), "AAoUHigyPEZQWmRu")
    # 43 random bytes — constructed from a byte list because bytes >= 0x80
    # are not valid standalone UTF-8 characters and can't be expressed in a
    # string literal via `\xNN` (which denotes a codepoint, not a raw byte).
    # fmt: off
    var random_bytes: List[Byte] = [
        0xC5, 0x66, 0xFF, 0x7D, 0xC3, 0x1A, 0xC7, 0xFE, 0x5D, 0x2B,
        0x4D, 0x02, 0x4F, 0xE9, 0xD6, 0x34, 0x35, 0xB8, 0x7D, 0xBC,
        0x4E, 0xCC, 0x13, 0x3A, 0x57, 0x0F, 0x3F, 0x0A, 0x7D, 0x0A,
        0xCC, 0xE1, 0xD9, 0x31, 0x97, 0x8B, 0x42, 0xD1, 0x8E, 0x6A,
        0xFF, 0x08, 0x3A,
    ]
    # fmt: on
    assert_equal(
        b64encode(random_bytes),
        "xWb/fcMax/5dK00CT+nWNDW4fbxOzBM6Vw8/Cn0KzOHZMZeLQtGOav8IOg==",
    )


def test_b64decode() raises:
    assert_equal(b64decode("YQ=="), bytes_of("a"))

    assert_equal(b64decode("Zm8="), bytes_of("fo"))

    assert_equal(b64decode("SGVsbG8gTW9qbyEhIQ=="), bytes_of("Hello Mojo!!!"))

    assert_equal(b64decode("SGVsbG8g8J+UpSEhIQ=="), bytes_of("Hello 🔥!!!"))

    assert_equal(
        b64decode(
            "dGhlIHF1aWNrIGJyb3duIGZveCBqdW1wcyBvdmVyIHRoZSBsYXp5IGRvZw=="
        ),
        bytes_of("the quick brown fox jumps over the lazy dog"),
    )

    assert_equal(b64decode("QUJDREVGYWJjZGVm"), bytes_of("ABCDEFabcdef"))

    # The two spaces are ignored, leaving 19 significant characters.
    with assert_raises(
        contains=(
            "ValueError: Input length '19' (ignoring whitespace) must be"
            " divisible by 4"
        )
    ):
        _ = b64decode("invalid base64 string")

    # A truncated input must raise instead of reading out of bounds.
    with assert_raises(
        contains=(
            "ValueError: Input length '3' (ignoring whitespace) must be"
            " divisible by 4"
        )
    ):
        _ = b64decode("abc")

    with assert_raises(
        contains="ValueError: Unexpected character '!' encountered"
    ):
        _ = b64decode("abc!")


def test_b64decode_whitespace() raises:
    # Regression test for https://github.com/modular/modular/issues/3446.
    # Whitespace is ignored, similar to Python's `base64.b64decode`.
    assert_equal(b64decode("Qm9 uam91cg=="), bytes_of("Bonjour"))

    # Base64 text wrapped across multiple lines.
    assert_equal(
        b64decode("SGVsbG8g\nTW9qbyEh\nIQ=="), bytes_of("Hello Mojo!!!")
    )

    # A mix of tabs, newlines, carriage returns, and spaces.
    assert_equal(b64decode("\t Y Q\r\n=\v=\f"), bytes_of("a"))

    # Whitespace-only input has zero significant characters, which is
    # divisible by 4, so it decodes to an empty result.
    assert_equal(b64decode(" "), List[Byte]())
    assert_equal(b64decode("\t\n\r\v\f "), List[Byte]())

    # Whitespace that makes the effective length not divisible by 4 must
    # still raise.
    with assert_raises(
        contains=(
            "ValueError: Input length '3' (ignoring whitespace) must be"
            " divisible by 4"
        )
    ):
        _ = b64decode("a b c")

    # Whitespace mixed with an invalid (non-alphabet) character must still
    # raise on the invalid character, unlike Python which discards it.
    with assert_raises(
        contains="ValueError: Unexpected character '!' encountered"
    ):
        _ = b64decode("ab c!")

    # Only the six ASCII whitespace bytes are ignored. The file, group and
    # record separators (0x1C-0x1E) are counted as significant and rejected by
    # the alphabet check, so an input carrying them must not decode as if they
    # had been stripped.
    with assert_raises(contains="ValueError: Unexpected character"):
        _ = b64decode("Y\x1cQ=")
    with assert_raises(contains="ValueError: Unexpected character"):
        _ = b64decode("Y\x1dQ=")
    with assert_raises(contains="ValueError: Unexpected character"):
        _ = b64decode("Y\x1eQ=")
    with assert_raises(
        contains=(
            "ValueError: Input length '5' (ignoring whitespace) must be"
            " divisible by 4"
        )
    ):
        _ = b64decode("Y\x1cQ==")


def check_b64decode_blocks[width: Int]() raises:
    # Exercise every byte in every lane, including bytes that are not UTF-8.
    for char in range(256):
        var expected = (
            65 <= char <= 90
            or 97 <= char <= 122
            or 48 <= char <= 57
            or char == 43
            or char == 47
        )
        for lane in range(width):
            var chars = SIMD[.uint8, width](65)
            chars[lane] = Byte(char)
            var _, valid = _decode_base64_block(chars)
            assert_equal(valid, expected)

    # Verify packing across quartets and vector lanes against scalar values.
    var alphabet = StringSpan(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    ).as_bytes()
    for start in range(64):
        var chars = SIMD[.uint8, width]()
        for i in range(width):
            chars[i] = alphabet[(start + i) % 64]
        var decoded, valid = _decode_base64_block(chars)
        assert_equal(valid, True)
        for i in range(width // 4):
            var a = Byte((start + 4 * i) % 64)
            var b = Byte((start + 4 * i + 1) % 64)
            var c = Byte((start + 4 * i + 2) % 64)
            var d = Byte((start + 4 * i + 3) % 64)
            assert_equal(decoded[3 * i], (a << 2) | (b >> 4))
            assert_equal(decoded[3 * i + 1], (b << 4) | (c >> 2))
            assert_equal(decoded[3 * i + 2], (c << 6) | d)


def test_b64decode_blocks() raises:
    check_b64decode_blocks[16]()
    check_b64decode_blocks[32]()
    check_b64decode_blocks[64]()


def test_b64decode_boundaries() raises:
    comptime width = simd_byte_width()
    for length in range(3 * width + 5):
        var data = List[Byte](capacity=length)
        for i in range(length):
            data.append(Byte((73 * i + 19) % 256))
        var encoded = b64encode(data)
        assert_equal(b64decode(encoded), data)
        # The decoder must honor the bounds and alignment of a borrowed slice.
        var framed = "!" + encoded + "!"
        assert_equal(
            b64decode(framed[byte = 1 : framed.byte_length() - 1]), data
        )

    var encoded = "QUJD" * width
    var expected = bytes_of("ABC" * width)
    for pos in range(2 * width + 1):
        var wrapped = (
            String(encoded[byte=:pos]) + " \t\n\r\v\f" + encoded[byte=pos:]
        )
        assert_equal(b64decode(wrapped), expected)


def test_b64decode_simd_errors_and_padding() raises:
    comptime width = simd_byte_width()
    for pos in range(2 * width):
        var invalid = "A" * (2 * width)
        invalid.unsafe_as_bytes_mut()[pos] = Byte(ord("!"))
        with assert_raises(contains="Unexpected character '!' encountered"):
            _ = b64decode(invalid)

    for pos in range(0, 2 * width, 4):
        var prefix = "AAAA" * (pos // 4)
        var expected = List[Byte]()
        for _ in range(3 * pos // 4):
            expected.append(0)
        expected.append(Byte(ord("a")))
        # Padding terminates decoding even with invalid bytes in a later block.
        assert_equal(b64decode(prefix + "YQ==" + "!!!!" * width), expected)
        with assert_raises(contains="Unexpected character '!' encountered"):
            _ = b64decode(prefix + "YQ=!" + "AAAA" * width)
        # Significant length is checked before any alphabet validation.
        with assert_raises(contains="must be divisible by 4"):
            _ = b64decode(prefix + "!" + "AAAA" * width)

    # Preserve the existing permissive handling of padding positions.
    assert_equal(b64decode("===="), bytes_of("\x00"))
    assert_equal(b64decode("=AAA"), bytes_of("\x00\x00\x00"))
    assert_equal(b64decode("A=AA"), bytes_of("\x00\x00\x00"))
    assert_equal(b64decode("AA=A"), bytes_of("\x00"))
    assert_equal(b64decode("AAA="), bytes_of("\x00\x00"))


def test_b64decode_count() raises:
    var data = List[Byte]()
    var expected = 0
    for char in range(256):
        data.append(Byte(char))
        if char != 32 and not 9 <= char <= 13:
            expected += 1
        assert_equal(_count_base64_chars(data), expected)

    # An all-whitespace block sets every mask bit, including the highest bit.
    var whitespace = List[Byte]()
    for _ in range(2 * simd_byte_width() + 1):
        whitespace.append(Byte(ord(" ")))
        assert_equal(_count_base64_chars(whitespace), 0)


def check_b64decode_compaction[use_compress: Bool]() raises:
    var values = iota[.uint8, 64]()
    var output = Array[Byte, 66](fill=255)
    # Every eight-lane mask, repeated across all table groups, including the
    # all-whitespace case. Sentinels catch stores outside the scratch space.
    for mask in range(256):
        var whitespace = SIMD[.bool, 64]()
        for lane in range(64):
            whitespace[lane] = mask & (1 << (lane % 8)) != 0
        var count = _compact_base64_values[use_compress](
            values, whitespace, output.unsafe_ptr().unsafe_offset(1)
        )
        var expected = 0
        for lane in range(64):
            if not whitespace[lane]:
                assert_equal(output[1 + expected], Byte(lane))
                expected += 1
        assert_equal(count, expected)
        assert_equal(output[0], Byte(255))
        assert_equal(output[65], Byte(255))

    # Exercise the arithmetic path for LF, CRLF, and longer contiguous runs,
    # including runs crossing 16-byte shuffle boundaries or filling the block.
    var run_lengths: List[Int] = [1, 2, 3, 16, 32, 64]
    for length in run_lengths:
        for start in range(65 - length):
            var whitespace = values.ge(Byte(start)) & values.lt(
                Byte(start + length)
            )
            var count = _compact_base64_values[use_compress](
                values, whitespace, output.unsafe_ptr().unsafe_offset(1)
            )
            assert_equal(count, 64 - length)
            for lane in range(count):
                assert_equal(
                    output[1 + lane], Byte(lane + length * Int(lane >= start))
                )
            assert_equal(output[0], Byte(255))
            assert_equal(output[65], Byte(255))


def test_b64decode_compaction() raises:
    # Always test the table fallback, even on machines with byte compression.
    check_b64decode_compaction[False]()
    comptime if CompilationTarget._has_feature["avx512vbmi2"]():
        check_b64decode_compaction[True]()


def test_b64decode_buffered_whitespace() raises:
    var whitespace = StringSpan(" \t\n\r\v\f").as_bytes()
    # Cross both 64-byte block and 384-byte buffer boundaries, with every
    # final quartet remainder and padding length.
    var lengths: List[Int] = [
        47,
        48,
        49,
        285,
        286,
        287,
        288,
        289,
        290,
        1024,
        1025,
        1026,
    ]
    var spacings: List[Int] = [1, 3, 7, 8, 15, 16, 31, 63, 64, 72, 76]
    for length in lengths:
        var data = List[Byte](capacity=length)
        for i in range(length):
            data.append(Byte((73 * i + 19) % 256))
        var encoded = b64encode(data)
        for spacing in spacings:
            var wrapped = String(capacity_bytes=2 * encoded.byte_length())
            for pos in range(encoded.byte_length()):
                wrapped += encoded[byte = pos : pos + 1]
                if pos % spacing == 0:
                    wrapped._unsafe_append_byte(whitespace[pos % 6])
            assert_equal(b64decode(wrapped), data)
            var framed = "!" + wrapped + "!"
            assert_equal(
                b64decode(framed[byte = 1 : framed.byte_length() - 1]), data
            )

    var encoded = "QUJD" * 256
    var expected = bytes_of("ABC" * 256)
    var gaps: List[Int] = [1, 2, 3, 63, 64, 65, 383, 384, 385, 1024]
    for gap in gaps:
        for pos in range(4):
            var wrapped = (
                String(encoded[byte=:pos]) + " " * gap + encoded[byte=pos:]
            )
            assert_equal(b64decode(wrapped), expected)
    assert_equal(b64decode(" \t\n\r\v\f" * 256), List[Byte]())


def test_b64decode_buffered_errors_and_padding() raises:
    # A leading whitespace byte leaves a partial quartet in the stack buffer.
    # Errors and padding in the next block must be handled with that prefix.
    for pos in range(60, 132):
        for bad in range(256):
            if (
                65 <= bad <= 90
                or 97 <= bad <= 122
                or 48 <= bad <= 57
                or bad == 43
                or bad == 47
                or bad == 61
                or bad == 32
                or 9 <= bad <= 13
            ):
                continue
            var input = bytes_of(" " + "A" * 192)
            input[pos + 1] = Byte(bad)
            with assert_raises(contains="Unexpected character"):
                _ = _b64decode(input)

    for prefix_length in range(4, 520, 4):
        var prefix = " " + "AAAA" * (prefix_length // 4)
        var expected = List[Byte](unsafe_uninit_length=3 * prefix_length // 4)
        for i in range(len(expected)):
            expected[i] = 0
        expected.append(Byte(ord("a")))
        assert_equal(b64decode(prefix + "Y Q= =" + "!!!!" * 32), expected)
        with assert_raises(contains="Unexpected character '!' encountered"):
            _ = b64decode(prefix + "Y Q= !" + "AAAA" * 32)
        with assert_raises(contains="must be divisible by 4"):
            _ = b64decode(prefix + "Y Q= =!")


def test_b16encode() raises:
    assert_equal(b16encode("a"), "61")

    assert_equal(b16encode("fo"), "666F")

    assert_equal(b16encode("Hello Mojo!!!"), "48656C6C6F204D6F6A6F212121")

    assert_equal(b16encode("Hello 🔥!!!"), "48656C6C6F20F09F94A5212121")

    assert_equal(
        b16encode("the quick brown fox jumps over the lazy dog"),
        "74686520717569636B2062726F776E20666F78206A756D7073206F76657220746865206C617A7920646F67",
    )

    assert_equal(b16encode("ABCDEFabcdef"), "414243444546616263646566")


def test_b16decode() raises:
    assert_equal(b16decode("61"), bytes_of("a"))

    assert_equal(b16decode("666F"), bytes_of("fo"))

    assert_equal(
        b16decode("48656C6C6F204D6F6A6F212121"), bytes_of("Hello Mojo!!!")
    )

    assert_equal(
        b16decode("48656C6C6F20F09F94A5212121"), bytes_of("Hello 🔥!!!")
    )

    assert_equal(
        b16encode("the quick brown fox jumps over the lazy dog"),
        "74686520717569636B2062726F776E20666F78206A756D7073206F76657220746865206C617A7920646F67",
    )

    assert_equal(
        b16decode("414243444546616263646566"), bytes_of("ABCDEFabcdef")
    )

    # RFC 4648 section 8: reject any character outside the uppercase alphabet
    # `[0-9A-F]`, including lowercase hex digits.
    with assert_raises(contains="Unexpected character 'G' encountered"):
        _ = b16decode("GG")

    with assert_raises(contains="Unexpected character 'Z' encountered"):
        _ = b16decode("ZZ")

    with assert_raises(contains="Unexpected character 'g' encountered"):
        _ = b16decode("gg")

    with assert_raises(contains="Unexpected character 'f' encountered"):
        _ = b16decode("ff")

    with assert_raises(contains="Unexpected character ' ' encountered"):
        _ = b16decode("  ")

    with assert_raises(contains="Input length '3' must be divisible by 2"):
        _ = b16decode("616")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
