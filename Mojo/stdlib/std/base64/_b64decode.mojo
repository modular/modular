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

"""
Based on the following paper, adapted to preserve Mojo's decoding semantics.

Daniel Lemire, Fast Forgiving Base64 Decoding with SIMD Instructions, 2026.
https://arxiv.org/abs/2610.17406
"""

from std.bit import count_trailing_zeros, pop_count
from std.builtin.globals import global_constant
from std.math import iota
from std.memory import bitcast, pack_bits
from std.sys import CompilationTarget, Endian, compressed_store, simd_byte_width


def _count_base64_chars(input: ImmSpan[Byte, _]) -> Int:
    """Counts non-whitespace bytes without validating the alphabet."""
    comptime width = simd_byte_width()
    var pos = 0
    var count = 0
    while len(input) - pos >= width:
        var chars = (
            input.unsafe_ptr().unsafe_offset(pos).unsafe_load[width=width]()
        )
        var whitespace = chars.eq(32) | (chars.ge(9) & chars.le(13))
        count += width - whitespace.reduce_bit_count()
        pos += width
    while pos < len(input):
        var char = input[pos]
        if not (char == 32 or (char >= 9 and char <= 13)):
            count += 1
        pos += 1
    return count


@inline(.always)
def _translate_base64_block[
    width: SIMDLength
](chars: SIMD[.uint8, width]) -> Tuple[SIMD[.uint8, width], SIMD[.bool, width]]:
    """Translates alphabet bytes to six-bit values and marks non-alphabet lanes.
    """
    # A byte is in the alphabet iff the intersection of these two bitsets
    # is empty. All lookup indices are in [0, 15], including non-ASCII input.
    comptime low_bits = SIMD[.uint8, 16](
        21, 17, 17, 17, 17, 17, 17, 17, 17, 17, 19, 26, 27, 27, 27, 26
    )
    comptime high_bits = SIMD[.uint8, 16](
        16, 16, 1, 2, 4, 8, 4, 8, 16, 16, 16, 16, 16, 16, 16, 16
    )
    comptime offsets = SIMD[.uint8, 16](
        0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0
    )
    var hi = chars >> 4
    var invalid = low_bits._dynamic_shuffle(
        chars & 15
    ) & high_bits._dynamic_shuffle(hi)
    # '/' uses offset 16, whereas '+' uses offset 19.
    var indices = hi - chars.eq(47).select(1, 0).cast[.uint8]()
    return chars + offsets._dynamic_shuffle(indices), invalid.ne(0)


@inline(.always)
def _pack_base64_values[
    width: SIMDLength
](values: SIMD[.uint8, width]) -> SIMD[.uint8, width]:
    """Packs six-bit values into the first `3 * width // 4` output bytes."""
    comptime assert width >= 4, "Base64 blocks must contain whole quartets"
    # Merge adjacent 6-bit values into 12-bit pairs, then 24-bit quartets.
    var pairs = bitcast[.uint16, width // 2](values)
    comptime if Endian.native() == .little:
        pairs = ((pairs & 0x3F) << 6) | (pairs >> 8)
    else:
        pairs = ((pairs >> 8) << 6) | (pairs & 0x3F)
    var quads = bitcast[.uint32, width // 4](pairs)
    comptime if Endian.native() == .little:
        quads = ((quads & 0xFFF) << 12) | (quads >> 16)
    else:
        quads = ((quads >> 16) << 12) | (quads & 0xFFF)

    def packing_mask() -> Array[SIMDLength, width]:
        var mask = Array[SIMDLength, width](fill=0)
        for i in range(3 * width // 4):
            comptime if Endian.native() == .little:
                mask[i] = 4 * (i // 3) + 2 - i % 3
            else:
                mask[i] = 4 * (i // 3) + 1 + i % 3
        return mask^

    return bitcast[.uint8, width](quads).shuffle[mask=packing_mask()]()


@inline(.always)
def _decode_base64_block[
    width: SIMDLength
](chars: SIMD[.uint8, width]) -> Tuple[SIMD[.uint8, width], Bool]:
    """Decodes an alphabet-only block, returning packed bytes and success."""
    var values, non_alphabet = _translate_base64_block(chars)
    if any(non_alphabet):
        return chars, False
    return _pack_base64_values(values), True


def _base64_compaction_masks() -> Array[SIMD[.uint8, 8], 256]:
    """Builds shuffle masks retaining the unset bits of each eight-bit mask."""
    var masks = Array[SIMD[.uint8, 8], 256]()
    for mask in range(256):
        var count = 0
        for lane in range(8):
            if mask & (1 << lane) == 0:
                masks[mask][count] = Byte(lane)
                count += 1
    return masks^


@inline(.always)
def _compact_base64_values[
    use_compress: Bool = CompilationTarget._has_feature["avx512vbmi2"]()
](
    values: SIMD[.uint8, 64],
    whitespace: SIMD[.bool, 64],
    output: MutPointer[Byte, _],
) -> Int:
    """Compacts non-whitespace values into at least 64 bytes of stack space."""
    comptime if use_compress:
        compressed_store(values, output, ~whitespace)
        return 64 - whitespace.reduce_bit_count()
    else:
        return _compact_base64_values_portable(
            values, pack_bits(whitespace), output
        )


@inline(.never)
def _compact_base64_values_portable(
    values: SIMD[.uint8, 64], mask: UInt64, output: MutPointer[Byte, _]
) -> Int:
    """Compacts using 16-byte shuffles, with a scalar mask at the call boundary.

    Keep mask processing out of the clean loop without passing a boolean
    vector across a function boundary, which can require lane-wise unpacking.
    """
    var count = 0
    # Adding the lowest set bit clears a contiguous run of set bits. This
    # covers a single LF, CRLF, and longer runs without loading shuffle masks.
    if mask != 0 and mask & (mask + (mask & (0 - mask))) == 0:
        comptime for part in range(4):
            var chunk = values.slice[16, offset=16 * part]()
            var part_mask = (mask >> UInt64(16 * part)) & 0xFFFF
            var removed = Int(pop_count(part_mask))
            if part_mask != 0:
                var indices = iota[.uint8, 16]()
                indices = (
                    indices
                    + indices.ge(Byte(count_trailing_zeros(part_mask))).cast[
                        .uint8
                    ]()
                    * Byte(removed)
                ) & 15
                chunk = chunk._dynamic_shuffle(indices)
            output.unsafe_offset(count).unsafe_store(chunk)
            count += 16 - removed
        return count

    # Eight-lane table lookups avoid an exponentially large 64-lane table.
    # Full stores may overlap, but stay within the 64-byte scratch space.
    ref masks = global_constant[_base64_compaction_masks()]()
    comptime for part in range(8):
        var part_mask = Int((mask >> UInt64(8 * part)) & 255)
        var indices = masks[part_mask] + Byte(8 * (part % 2))
        var chunk = values.slice[16, offset=16 * (part // 2)]()
        output.unsafe_offset(count).unsafe_store(
            chunk._dynamic_shuffle(indices)
        )
        count += 8 - Int(pop_count(UInt8(part_mask)))
    return count


@inline(.always)
def _store_base64_values[
    width: SIMDLength
](values: SIMD[.uint8, width], output: MutPointer[Byte, _]):
    """Packs and stores exactly three bytes per quartet without overrun."""
    var decoded = _pack_base64_values(values)
    # Two partial-vector stores cover exactly the packed prefix, including
    # the final block of an exactly sized output allocation.
    output.unsafe_store(decoded.slice[width // 2]())
    output.unsafe_offset(width // 2).unsafe_store(
        decoded.slice[width // 4, offset=width // 2]()
    )


@inline(.never)
def _decode_base64_run(
    input: ImmSpan[Byte, _], output: MutSpan[Byte, _]
) -> Tuple[Int, Int]:
    """Decodes blocks with fused whitespace removal using a fixed stack buffer.

    Uses the 64-character blocks and buffered six-bit values of Lemire (2026),
    section 4.2. Clean blocks bypass the buffer when it is empty. Padding or
    invalid bytes stop the loop before their block, leaving scalar code to
    preserve padding termination and error ordering.

    Args:
        input: The encoded bytes.
        output: Space for three bytes per significant quartet in `input`.

    Returns:
        The input bytes consumed and output bytes written. Any incomplete
        buffered quartet is left unconsumed for the scalar decoder.
    """
    comptime width = 64
    comptime capacity = 384
    var buffer = Array[Byte, capacity](uninitialized=True)
    var buffered = 0
    var pos = 0
    var out_pos = 0
    while len(input) - pos >= width:
        var chars = (
            input.unsafe_ptr().unsafe_offset(pos).unsafe_load[width=width]()
        )
        var values, non_alphabet = _translate_base64_block(chars)
        if any(non_alphabet):
            var whitespace = chars.eq(32) | (chars.ge(9) & chars.le(13))
            if any(non_alphabet & ~whitespace):
                break
            buffered += _compact_base64_values(
                values, whitespace, buffer.unsafe_ptr().unsafe_offset(buffered)
            )
        elif buffered == 0:
            _store_base64_values(
                values, output.unsafe_ptr().unsafe_offset(out_pos)
            )
            out_pos += 3 * width // 4
        else:
            buffer.unsafe_ptr().unsafe_offset(buffered).unsafe_store(values)
            buffered += width
        pos += width

        if buffered > capacity - width:
            var consumed = 0
            while buffered - consumed >= width:
                _store_base64_values(
                    buffer.unsafe_ptr()
                    .unsafe_offset(consumed)
                    .unsafe_load[width=width](),
                    output.unsafe_ptr().unsafe_offset(out_pos),
                )
                consumed += width
                out_pos += 3 * width // 4
            buffered -= consumed
            # At most 63 initialized bytes remain; source and destination do
            # not overlap because at least one full block was decoded.
            for i in range(buffered):
                buffer[i] = buffer[consumed + i]

    var consumed = 0
    while buffered - consumed >= width:
        _store_base64_values(
            buffer.unsafe_ptr()
            .unsafe_offset(consumed)
            .unsafe_load[width=width](),
            output.unsafe_ptr().unsafe_offset(out_pos),
        )
        consumed += width
        out_pos += 3 * width // 4
    while buffered - consumed >= 4:
        _store_base64_values(
            buffer.unsafe_ptr().unsafe_offset(consumed).unsafe_load[width=4](),
            output.unsafe_ptr().unsafe_offset(out_pos),
        )
        consumed += 4
        out_pos += 3

    # Revisit only the last incomplete quartet in the original input so it
    # can be assembled with the tail, padding, or invalid bytes in input order.
    var pending = buffered - consumed
    while pending > 0:
        pos -= 1
        if not _is_ascii_whitespace(input[pos]):
            pending -= 1
    return pos, out_pos


@inline(.always)
def _ascii_to_value(char: Byte) raises -> Byte:
    """Converts an ASCII character to its integer value for base64 decoding.

    Args:
        char: A single ascii byte.

    Returns:
        The integer value of the character for base64 decoding.

    Raises:
        If the character is outside the base64 alphabet.
    """
    comptime `A` = Byte(ord("A"))
    comptime `a` = Byte(ord("a"))
    comptime `Z` = Byte(ord("Z"))
    comptime `z` = Byte(ord("z"))
    comptime `0` = Byte(ord("0"))
    comptime `9` = Byte(ord("9"))
    comptime `=` = Byte(ord("="))
    comptime `+` = Byte(ord("+"))
    comptime `/` = Byte(ord("/"))

    # TODO: Measure perf against lookup table approach
    if char == `=`:
        return Byte(0)
    elif `A` <= char <= `Z`:
        return char - `A`
    elif `a` <= char <= `z`:
        return char - `a` + Byte(26)
    elif `0` <= char <= `9`:
        return char - `0` + Byte(52)
    elif char == `+`:
        return Byte(62)
    elif char == `/`:
        return Byte(63)
    else:
        raise Error(
            "ValueError: Unexpected character '",
            chr(Int(char)),
            "' encountered",
        )


@inline(.always)
def _is_ascii_whitespace(char: Byte) -> Bool:
    """Returns True if `char` is one of the six ASCII whitespace bytes.

    `Codepoint.is_posix_space()` is not usable here: it also accepts the file,
    group and record separators (0x1C-0x1E), so it would let those bytes
    through the base64 alphabet check.

    Args:
        char: A single byte.

    Returns:
        True if the byte is a space, tab, newline, vertical tab, form feed, or
        carriage return.
    """
    comptime ` ` = Byte(ord(" "))
    comptime `\t` = Byte(ord("\t"))
    comptime `\r` = Byte(ord("\r"))

    # \t, \n, \v, \f and \r occupy the contiguous range 0x09-0x0D.
    return char == ` ` or (char >= `\t` and char <= `\r`)


@inline(.always)
def _next_significant_byte(
    data: ImmSpan[Byte, _], pos: Int
) -> Tuple[Byte, Int]:
    """Returns the next non-whitespace byte in `data` and the position past it.

    The caller must guarantee that a non-whitespace byte remains at or after
    `pos`; this is not checked here.

    Args:
        data: The bytes to scan.
        pos: The position to start scanning from.

    Returns:
        The next non-whitespace byte, and the position one past that byte.
    """
    var i = pos
    while _is_ascii_whitespace(data[i]):
        i += 1
    return data[i], i + 1


@inline(.never)
def _b64decode(input: ImmSpan[Byte, _]) raises -> List[Byte]:
    """Decodes Base64 bytes, ignoring ASCII whitespace.

    Args:
        input: The encoded bytes.

    Returns:
        The decoded bytes.

    Raises:
        If the significant input length is not divisible by 4, or an invalid
        character is encountered before padding terminates decoding.
    """
    comptime `=` = Byte(ord("="))

    var n = _count_base64_chars(input)

    if n % 4 != 0:
        raise Error(
            t"ValueError: Input length '{n}' (ignoring whitespace) must be"
            t" divisible by 4"
        )

    var result = List[Byte](unsafe_uninit_length=(n // 4) * 3)

    # Keep the counting pass to preserve length-error precedence and allocate
    # exactly the maximum decoded size. Whitespace removal and translation are
    # fused in the decoding loop, using only fixed-size stack scratch space.
    comptime width = simd_byte_width()
    var pos = 0
    var remaining = n
    var output_pos = 0
    if len(input) >= 64:
        pos, output_pos = _decode_base64_run(input, result)
        remaining -= 4 * (output_pos // 3)
    while remaining > 0:
        # Avoid repeatedly probing whitespace-heavy input with the SIMD path.
        if len(input) - pos >= width and not _is_ascii_whitespace(input[pos]):
            var chars = (
                input.unsafe_ptr().unsafe_offset(pos).unsafe_load[width=width]()
            )
            var decoded, valid = _decode_base64_block(chars)
            if valid:
                # Store only the packed prefix, never past the output buffer.
                var decoded_bytes = decoded.as_bytes()
                result[output_pos : output_pos + 3 * width // 4].copy_from(
                    decoded_bytes[: 3 * width // 4]
                )
                pos += width
                remaining -= width
                output_pos += 3 * width // 4
                continue

        # Consume one significant quartet before retrying SIMD. This preserves
        # whitespace handling, padding termination, and scalar error ordering.
        var a_byte, a_pos = _next_significant_byte(input, pos)
        var b_byte, b_pos = _next_significant_byte(input, a_pos)
        var c_byte, c_pos = _next_significant_byte(input, b_pos)
        var d_byte, d_pos = _next_significant_byte(input, c_pos)
        pos = d_pos
        remaining -= 4

        var a = _ascii_to_value(a_byte)
        var b = _ascii_to_value(b_byte)
        var c = _ascii_to_value(c_byte)
        var d = _ascii_to_value(d_byte)

        result[output_pos] = (a << 2) | (b >> 4)
        output_pos += 1
        if c_byte == `=`:
            break
        result[output_pos] = ((b & 0x0F) << 4) | (c >> 2)
        output_pos += 1
        if d_byte == `=`:
            break
        result[output_pos] = ((c & 0x03) << 6) | d
        output_pos += 1

    result.shrink(output_pos)
    return result^
