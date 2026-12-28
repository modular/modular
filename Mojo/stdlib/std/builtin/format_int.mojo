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

"""Provides the `bin`, `hex`, and `oct` functions.

These are Mojo built-ins, so you don't need to import them.
"""

from std.sys import bit_width_of

comptime _default_digit_chars = "0123456789abcdefghijklmnopqrstuvwxyz"


# ===-----------------------------------------------------------------------===#
# bin
# ===-----------------------------------------------------------------------===#


def bin(num: Scalar, /, *, prefix: StaticString = "0b") -> String:
    """Returns the binary string representation of an integer.

    The string is prefixed with `"0b"` by default. Negative values start
    with a minus sign, like `-0b1111011`.

    Args:
        num: The integer value to format.
        prefix: The prefix prepended to the digits (defaults to `"0b"`).

    Returns:
        The binary string representation of the integer.

    For example:

    ```mojo
    print(bin(123))  # 0b1111011
    print(bin(-123))  # -0b1111011
    print(bin(123, prefix=""))  # 1111011
    ```
    """
    return _format_int[radix=2](num, prefix=prefix)


# Need this until we have constraints to stop the compiler from matching this
# directly to bin[dtype: DType](num: Scalar[dtype]).
def bin(b: Scalar[.bool], /, *, prefix: StaticString = "0b") -> String:
    """Returns the binary string representation of a bool value.

    The bool is formatted as an integer, so the result is `0b0` or `0b1`
    with the default prefix.

    Args:
        b: The bool value to format.
        prefix: The prefix prepended to the digits (defaults to `"0b"`).

    Returns:
        The binary string representation of the bool.
    """
    return bin(b.cast[.int8](), prefix=prefix)


def bin[T: Intable, //](num: T, /, *, prefix: StaticString = "0b") -> String:
    """Returns the binary string representation of a value.

    The value is converted to `Int` and formatted in base 2, prefixed with
    `"0b"` by default.

    Parameters:
        T: The type of the value. Must conform to `Intable`.

    Args:
        num: The value to format.
        prefix: The prefix prepended to the digits (defaults to `"0b"`).

    Returns:
        The binary string representation of the value.
    """
    return bin(Int(Int(num)), prefix=prefix)


# ===-----------------------------------------------------------------------===#
# hex
# ===-----------------------------------------------------------------------===#


def hex(value: Scalar, /, *, prefix: StaticString = "0x") -> String:
    """Returns the hexadecimal string representation of an integer.

    The string is prefixed with `"0x"` by default and uses lowercase digits.
    Negative values start with a minus sign, like `-0xff`.

    Args:
        value: The integer value to format.
        prefix: The prefix prepended to the digits (defaults to `"0x"`).

    Returns:
        A string containing the hexadecimal representation of the value.

    For example:

    ```mojo
    print(hex(255))  # 0xff
    print(hex(-255))  # -0xff
    print(hex(255, prefix=""))  # ff
    ```
    """
    return _format_int[radix=16](value, prefix=prefix)


def hex[T: Intable, //](value: T, /, *, prefix: StaticString = "0x") -> String:
    """Returns the hexadecimal string representation of a value.

    The value is converted to `Int` and formatted in base 16, prefixed with
    `"0x"` by default.

    Parameters:
        T: The type of the value. Must conform to `Intable`.

    Args:
        value: The value to format.
        prefix: The prefix prepended to the digits (defaults to `"0x"`).

    Returns:
        A string containing the hexadecimal representation of the value.
    """
    return hex(Int(Int(value)), prefix=prefix)


def hex(value: Scalar[.bool], /, *, prefix: StaticString = "0x") -> String:
    """Returns the hexadecimal string representation of a bool value.

    The bool is formatted as an integer, so the result is `0x0` or `0x1`
    with the default prefix.

    Args:
        value: The bool value to format.
        prefix: The prefix prepended to the digits (defaults to `"0x"`).

    Returns:
        A string containing the hexadecimal representation of the bool.
    """
    return hex(value.cast[.int8](), prefix=prefix)


# ===-----------------------------------------------------------------------===#
# oct
# ===-----------------------------------------------------------------------===#


def oct(value: Scalar, /, *, prefix: StaticString = "0o") -> String:
    """Returns the octal string representation of an integer.

    The string is prefixed with `"0o"` by default. Negative values start
    with a minus sign, like `-0o173`.

    Args:
        value: The integer value to format.
        prefix: The prefix prepended to the digits (defaults to `"0o"`).

    Returns:
        A string containing the octal representation of the value.

    For example:

    ```mojo
    print(oct(64))  # 0o100
    print(oct(-123))  # -0o173
    print(oct(64, prefix=""))  # 100
    ```
    """
    return _format_int[radix=8](value, prefix=prefix)


def oct[T: Intable, //](value: T, /, *, prefix: StaticString = "0o") -> String:
    """Returns the octal string representation of a value.

    The value is converted to `Int` and formatted in base 8, prefixed with
    `"0o"` by default.

    Parameters:
        T: The type of the value. Must conform to `Intable`.

    Args:
        value: The value to format.
        prefix: The prefix prepended to the digits (defaults to `"0o"`).

    Returns:
        A string containing the octal representation of the value.
    """
    return oct(Int(Int(value)), prefix=prefix)


def oct(value: Scalar[.bool], /, *, prefix: StaticString = "0o") -> String:
    """Returns the octal string representation of a bool value.

    The bool is formatted as an integer, so the result is `0o0` or `0o1`
    with the default prefix.

    Args:
        value: The bool value to format.
        prefix: The prefix prepended to the digits (defaults to `"0o"`).

    Returns:
        A string containing the octal representation of the bool.
    """
    return oct(value.cast[.int8](), prefix=prefix)


# ===-----------------------------------------------------------------------===#
# Integer formatting utilities
# ===-----------------------------------------------------------------------===#


def _format_int[
    dtype: DType,
    *,
    radix: Int = 10,
    digit_chars: StaticString = _default_digit_chars,
](value: Scalar[dtype], *, prefix: StaticString = "",) -> String:
    var output = String()
    _write_int[radix=radix, digit_chars=digit_chars](
        output, value, prefix=prefix
    )
    return output^


def _write_int[
    dtype: DType,
    W: Writer,
    //,
    *,
    radix: Int = 10,
    digit_chars: StaticString = _default_digit_chars,
](mut writer: W, value: Scalar[dtype], *, prefix: StaticString = "",):
    """Writes a formatted string representation of the given integer using the
    specified radix.

    The maximum supported radix is 36 unless a custom `digit_chars` mapping is
    provided.
    """
    comptime assert dtype.is_integral(), "Expected integral"
    comptime assert (
        radix >= 2
    ), "Unable to format integer to string with radix < 2"
    comptime assert radix <= digit_chars.byte_length(), (
        "Unable to format integer to string when provided radix is larger than"
        " length of available digit value characters"
    )
    comptime assert digit_chars.byte_length() >= 2, (
        "Unable to format integer to string when provided digit_chars mapping"
        " len is not >= 2"
    )

    # Process the integer value into its corresponding digits

    # TODO(#26444, Unicode support): Get an array of Character, not bytes.
    var digit_chars_array = digit_chars.as_bytes()

    # Prefix a '-' if the original int was negative and make positive.
    if value < 0:
        writer.write_string("-")

    # Add the custom number prefix, e.g. "0x" commonly used for hex numbers.
    # This comes *after* the minus sign, if present.
    writer.write(prefix)

    if value == 0:
        # TODO: Replace with safe digit_chars[:1] syntax.
        # SAFETY:
        #   This static origin is valid as long as we're using a
        #   `StaticString` for `digit_chars`.
        var zero_char = digit_chars_array.unsafe_ptr()[]

        # FIXME: Restore the array literal once it preserves the zero digit on
        # GPU with the consume_elements() initializer.
        var zero_buf = Array[UInt8, 2](uninitialized=True)
        var zero_ptr = zero_buf.unsafe_ptr()
        zero_ptr.write(zero_char)
        zero_ptr.unsafe_offset(1).write(0)

        # TODO(MSTDL-720):
        #   Support printing non-null-terminated strings on GPU and switch
        #   back to this code without a workaround.
        # ptr=digit_chars_array,
        writer.write(
            StringSpan(unsafe_from_utf8=Span(unsafe_ptr=zero_ptr, length=1))
        )

        return

    # Create a buffer to store the formatted value

    # Stack allocate enough bytes to store any formatted integer up to 256 bits
    # TODO: use a dynamic size when #2194 is resolved
    # +1 for storing NUL terminator.
    comptime CAPACITY: Int = max(64, bit_width_of[dtype]()) + 1

    var buf = Array[UInt8, CAPACITY](uninitialized=True)

    # Start the buf pointer at the end. We will write the least-significant
    # digits later in the buffer, and then decrement the pointer to move
    # earlier in the buffer as we write the more-significant digits.
    var offset = CAPACITY - 1

    buf.unsafe_ptr().unsafe_offset(offset).write(
        0
    )  # Write NUL terminator at the end

    # Position the offset to write the least-significant digit just before the
    # NUL terminator.
    offset -= 1

    # Write the digits of the number
    var remaining_int = value

    def process_digits[
        get_digit_value: def(Scalar[dtype]) thin -> Scalar[dtype],
        div_fn: def(Scalar[dtype]) thin -> Scalar[dtype],
    ]() {mut}:
        while remaining_int:
            var digit_value = get_digit_value(remaining_int)

            # Write the char representing the value of the least significant
            # digit.
            buf.unsafe_ptr().unsafe_offset(offset).write(
                digit_chars_array.unsafe_ptr().unsafe_offset(Int(digit_value))[]
            )

            # Position the offset to write the next digit.
            offset -= 1

            # TODO: (MOCO-3028)
            # We should be able to simply do `remaining_int /= radix` here,
            # however, there is a compiler bug when using `/` in parameter
            # vs argument for signed SIMD values.
            #
            # Drop the least significant digit
            remaining_int = div_fn(remaining_int)

    if remaining_int >= 0:

        def pos_digit_value(value: Scalar[dtype]) -> Scalar[dtype]:
            return value % Scalar[dtype](radix)

        def floor_div(value: Scalar[dtype]) -> Scalar[dtype]:
            return value / Scalar[dtype](radix)

        process_digits[pos_digit_value, floor_div]()
    else:

        def neg_digit_value(value: Scalar[dtype]) -> Scalar[dtype]:
            return abs(value % Scalar[dtype](-radix))

        def ceil_div(value: Scalar[dtype]) -> Scalar[dtype]:
            return value.__ceildiv__(Scalar[dtype](radix))

        process_digits[neg_digit_value, ceil_div]()

    # Re-add +1 byte since the loop ended so we didn't write another char.
    offset += 1

    # Create a span to only those bytes in `buf` that have been initialized.
    # -1 because NUL terminator
    writer.write_string(
        StringSpan(
            unsafe_from_utf8=Span(
                unsafe_ptr=buf.unsafe_ptr().unsafe_offset(offset),
                length=len(buf) - offset - 1,
            )
        )
    )
