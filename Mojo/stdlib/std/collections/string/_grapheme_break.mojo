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
"""Implements UAX #29 grapheme cluster boundary detection.

This module provides the core algorithm for determining grapheme cluster
boundaries in Unicode text, following the Unicode Standard Annex #29
"Unicode Text Segmentation" specification.

Reference: https://unicode.org/reports/tr29/#Grapheme_Cluster_Boundary_Rules

Performance TODOs:
- TODO: Replace binary search with a two-stage trie for O(1) property
  lookup (~11 comparisons per codepoint → 2 indexed reads, similar data
  size).
- TODO: Merge GBP and InCB into a single lookup table (4 bits + 2 bits
  fit in one byte) to halve lookup cost for non-ASCII codepoints.
"""

from std.builtin.globals import global_constant
from std.collections.string._grapheme_break_lookups import (
    _gbp_range_starts,
    _gbp_range_values,
    _incb_range_starts,
    _incb_range_values,
)
from std.collections.string._utf8 import _is_utf8_continuation_byte
from std.collections import Span


# ===----------------------------------------------------------------------=== #
# ASCII fast-path helpers
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _is_safe_ascii_for_grapheme(b: Byte) -> Bool:
    """Returns `True` if byte `b` is in the safe-ASCII range for grapheme
    iteration.

    Safe-ASCII bytes (U+0020..U+007E, printable ASCII excluding DEL) all
    have `gbp_other`. A safe-ASCII byte is always its own grapheme
    cluster when the previous codepoint's GBP is not `PREPEND` and the
    next codepoint (if any) is also safe-ASCII — GB9/GB9a/GB9b only
    trigger with non-ASCII GBPs.
    """
    return b >= 0x20 and b <= 0x7E


# ===----------------------------------------------------------------------=== #
# Grapheme Break Property enum constants
# ===----------------------------------------------------------------------=== #

comptime gbp_other: UInt8 = 0
comptime gbp_cr: UInt8 = 1
comptime gbp_lf: UInt8 = 2
comptime gbp_control: UInt8 = 3
comptime gbp_extend: UInt8 = 4
comptime gbp_zwj: UInt8 = 5
comptime gbp_regional_indicator: UInt8 = 6
comptime gbp_prepend: UInt8 = 7
comptime gbp_spacingmark: UInt8 = 8
comptime gbp_l: UInt8 = 9
comptime gbp_v: UInt8 = 10
comptime gbp_t: UInt8 = 11
comptime gbp_lv: UInt8 = 12
comptime gbp_lvt: UInt8 = 13
comptime gbp_extended_pictographic: UInt8 = 14

# ===----------------------------------------------------------------------=== #
# Indic_Conjunct_Break property constants (for GB9c)
# ===----------------------------------------------------------------------=== #

comptime incb_none: UInt8 = 0
comptime incb_consonant: UInt8 = 1
comptime incb_extend: UInt8 = 2
comptime incb_linker: UInt8 = 3


# ===----------------------------------------------------------------------=== #
# Lookup functions
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _range_lookup[
    starts_table: Array[UInt32, _],
    values_table: Array[UInt8, _],
    default: UInt8,
](cp: UInt32) -> UInt8:
    """Look up a property value for a codepoint using binary search over a
    sorted range table.

    Parameters:
        starts_table: Comptime sorted array of range start codepoints.
        values_table: Comptime array of property values parallel to starts.
        default: Value to return if `cp` falls before all ranges.

    Args:
        cp: The Unicode codepoint value.

    Returns:
        The property value for this codepoint.
    """
    var starts = Span(global_constant[starts_table]())
    var values = Span(global_constant[values_table]())

    # Note: Span.binary_search_by finds an *exact* match, but we need
    # the largest start <= cp (upper_bound - 1). A partition_point /
    # upper_bound on Span would be a better fit here if one existed.
    # Binary search for the largest start <= cp
    var lo = 0
    var hi = len(starts)
    while lo < hi:
        var mid = (lo + hi) // 2
        if starts[mid] <= cp:
            lo = mid + 1
        else:
            hi = mid

    if lo == 0:
        return default
    return values[lo - 1]


@inline(.always)
def _gbp_lookup(cp: UInt32) -> UInt8:
    """Look up the Grapheme Break Property for a codepoint.

    Args:
        cp: The Unicode codepoint value.

    Returns:
        The GBP enum value for this codepoint.
    """
    # Fast path: avoid the global_constant access + binary search for the
    # common case of ASCII/Latin-1 printable characters, which are all Other.
    # U+00A9 (©) is the first Extended_Pictographic codepoint in the table.
    if cp < 0x00A9:
        if cp >= 0x20 and cp < 0x7F:
            return gbp_other
        if cp >= 0xA0:
            return gbp_other
    return _range_lookup[_gbp_range_starts, _gbp_range_values, gbp_other](cp)


@inline(.always)
def _incb_lookup(cp: UInt32) -> UInt8:
    """Look up the Indic_Conjunct_Break property for a codepoint.

    Args:
        cp: The Unicode codepoint value.

    Returns:
        The InCB enum value for this codepoint.
    """
    # Fast path: avoid the global_constant access + binary search for
    # non-Indic codepoints. InCB=Consonant/Linker only appear at U+0915+
    # (Devanagari) and later. The table does contain InCB=Extend entries
    # below U+0900 (e.g. U+0300 combining marks), but those only reach the
    # `prev_in_incb && incb == incb_extend` branch in `_is_grapheme_break`,
    # and `prev_in_incb` is only set by an InCB=Consonant -- which, by the
    # same codepoint bound, can never precede one of these low codepoints.
    # Returning incb_none is therefore equivalent to the real lookup value.
    if cp < 0x0900:
        return incb_none
    return _range_lookup[_incb_range_starts, _incb_range_values, incb_none](cp)


# ===----------------------------------------------------------------------=== #
# Grapheme break state machine
# ===----------------------------------------------------------------------=== #


struct _GraphemeBreakState(ImplicitlyCopyable):
    """Tracks state for UAX #29 grapheme cluster boundary detection.

    The state machine processes codepoints sequentially and determines
    whether a grapheme cluster boundary exists between consecutive
    codepoints.
    """

    var prev_gbp: UInt8
    """GBP of the previous codepoint."""

    var ri_count_is_odd: Bool
    """Whether we have seen an odd number of consecutive Regional Indicators."""

    var in_ext_pict_seq: Bool
    """Whether we are in an Extended_Pictographic Extend* sequence (for GB11)."""

    var seen_incb_linker: Bool
    """Whether we have seen an InCB Linker in the current conjunct (for GB9c)."""

    var in_incb_conjunct: Bool
    """Whether we are in an InCB Consonant [{Extend|InCB_Linker}*] seq."""

    def __init__(out self):
        """Initializes with start-of-text state."""
        # GB4 breaks after Control, so using gbp_control here ensures the
        # first codepoint always starts a new grapheme cluster (SOT = break).
        self.prev_gbp = gbp_control
        self.ri_count_is_odd = False
        self.in_ext_pict_seq = False
        self.seen_incb_linker = False
        self.in_incb_conjunct = False


@inline(.always)
def _reset_grapheme_state_to_other(mut state: _GraphemeBreakState):
    """Mutates `state` to the configuration after consuming an `Other`
    codepoint.

    Shared by the ASCII fast paths. After consuming a safe-ASCII byte,
    `prev_gbp` is `Other`, there is no in-progress RI/ZWJ/InCB sequence,
    and the state is ready to decide the next grapheme boundary.
    """
    state.prev_gbp = gbp_other
    state.ri_count_is_odd = False
    state.in_ext_pict_seq = False
    state.in_incb_conjunct = False
    state.seen_incb_linker = False


@inline(.always)
def _is_grapheme_break(mut state: _GraphemeBreakState, cp: UInt32) -> Bool:
    """Determines if there is a grapheme cluster boundary before `cp`.

    Implements the full set of UAX #29 grapheme cluster boundary rules.
    Updates `state` for the next call.

    Args:
        state: The current segmentation state (modified in place).
        cp: The codepoint value to test.

    Returns:
        True if there is a grapheme cluster boundary before `cp`.
    """
    var gbp = _gbp_lookup(cp)
    var prev = state.prev_gbp

    # Update state for the next iteration (done early so we can return)
    var prev_in_ext_pict_seq = state.in_ext_pict_seq
    var prev_ri_odd = state.ri_count_is_odd
    var prev_in_incb = state.in_incb_conjunct
    var prev_seen_linker = state.seen_incb_linker

    # Update RI parity tracking
    if gbp == gbp_regional_indicator:
        state.ri_count_is_odd = not prev_ri_odd
    else:
        state.ri_count_is_odd = False

    # Update Extended_Pictographic sequence tracking (for GB11)
    if gbp == gbp_extended_pictographic:
        state.in_ext_pict_seq = True
    elif gbp == gbp_extend:
        pass  # Keep in_ext_pict_seq unchanged
    elif gbp == gbp_zwj:
        pass  # Keep in_ext_pict_seq unchanged
    else:
        state.in_ext_pict_seq = False

    # Update InCB conjunct tracking (for GB9c)
    var incb = _incb_lookup(cp)
    if incb == incb_consonant:
        state.in_incb_conjunct = True
        state.seen_incb_linker = False
    elif prev_in_incb and incb == incb_extend:
        pass  # Stay in conjunct
    elif prev_in_incb and incb == incb_linker:
        state.seen_incb_linker = True
    elif prev_in_incb and gbp == gbp_extend:
        # Extend characters also continue the conjunct
        pass
    elif prev_in_incb and gbp == gbp_zwj:
        pass
    else:
        state.in_incb_conjunct = False
        state.seen_incb_linker = False

    state.prev_gbp = gbp

    # === Apply break rules ===

    # GB3: Do not break between a CR and LF.
    if prev == gbp_cr and gbp == gbp_lf:
        return False

    # GB4: Break after Controls (CR, LF, Control).
    if prev == gbp_cr or prev == gbp_lf or prev == gbp_control:
        return True

    # GB5: Break before Controls (CR, LF, Control).
    if gbp == gbp_cr or gbp == gbp_lf or gbp == gbp_control:
        return True

    # GB6: Do not break Hangul syllable sequences.
    # L x (L | V | LV | LVT)
    if prev == gbp_l and (
        gbp == gbp_l or gbp == gbp_v or gbp == gbp_lv or gbp == gbp_lvt
    ):
        return False

    # GB7: (LV | V) x (V | T)
    if (prev == gbp_lv or prev == gbp_v) and (gbp == gbp_v or gbp == gbp_t):
        return False

    # GB8: (LVT | T) x T
    if (prev == gbp_lvt or prev == gbp_t) and gbp == gbp_t:
        return False

    # GB9: Do not break before Extend or ZWJ.
    if gbp == gbp_extend or gbp == gbp_zwj:
        return False

    # GB9a: Do not break before SpacingMarks.
    if gbp == gbp_spacingmark:
        return False

    # GB9b: Do not break after Prepend.
    if prev == gbp_prepend:
        return False

    # GB9c: Do not break within Indic conjunct clusters.
    # \p{InCB=Consonant} [{Extend|InCB_Linker}* InCB_Linker {Extend|InCB_Linker}*] x \p{InCB=Consonant}
    if prev_in_incb and prev_seen_linker and incb == incb_consonant:
        return False

    # GB11: Do not break within emoji modifier sequences or emoji ZWJ sequences.
    # \p{Extended_Pictographic} Extend* ZWJ x \p{Extended_Pictographic}
    if (
        prev_in_ext_pict_seq
        and prev == gbp_zwj
        and gbp == gbp_extended_pictographic
    ):
        return False

    # GB12/GB13: Do not break within emoji flag sequences.
    # sot (RI RI)* RI x RI
    # [^RI] (RI RI)* RI x RI
    if gbp == gbp_regional_indicator and prev == gbp_regional_indicator:
        # Don't break if an odd number of RIs precede this one (pair incomplete).
        # Break if an even number precede (all pairs complete, start new pair).
        return not prev_ri_odd

    # GB999: Otherwise, break everywhere.
    return True


# ===----------------------------------------------------------------------=== #
# Reverse-scan helpers
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _decode_previous_codepoint(
    span: ImmSpan[Byte, _], end: Int
) -> Tuple[UInt32, Int]:
    """Decodes the codepoint whose last byte is at `end - 1`.

    Walks backward from `end - 1` over continuation bytes to find the
    codepoint's lead byte, then decodes it forward.

    Args:
        span: The byte span containing valid UTF-8.
        end: One past the last byte of the codepoint to decode. Must be
            in `(0, len(span)]`.

    Returns:
        A tuple `(codepoint_value, byte_length)` for the decoded codepoint.
    """
    var pos = end - 1
    while pos > 0 and _is_utf8_continuation_byte(span[pos]):
        pos -= 1
    var byte_len = end - pos
    var cp, _ = Codepoint.unsafe_decode_utf8_codepoint(span[pos:end])
    return (cp.to_u32(), byte_len)


def _find_safe_grapheme_start(span: ImmSpan[Byte, _], end: Int) -> Int:
    """Finds a byte offset `<= end` that is a guaranteed grapheme boundary.

    Used by reverse grapheme iteration: given the end of a range, walk
    backward until we find a position where the UAX #29 state machine can
    safely restart and produce the same grapheme boundaries it would from
    a full-text forward scan.

    A position `p` is a guaranteed boundary when either:
      - `p == 0` (start-of-text, GB1).
      - The codepoint at `p` has GBP ∈ {Control, CR, LF} (GB5), except the
        CR × LF case (GB3).
      - The codepoint immediately before `p` has GBP ∈ {Control, CR, LF}
        (GB4), again excluding CR × LF.
      - The codepoint at `p` is printable ASCII (U+0020..U+007E) and the
        codepoint before it is not a Prepend. Printable ASCII has GBP
        `Other`, so only GB9b can join it to the codepoint before it.

    The ASCII rule keeps the backward walk short for most text, so reverse
    iteration stays linear. For a long run with no Control/CR/LF and no
    printable ASCII (e.g., CJK text without spaces), this falls back to `0`.

    Args:
        span: The byte span, valid UTF-8.
        end: The byte offset to back up from. Must be in `[0, len(span)]`.

    Returns:
        A byte offset `safe` with `0 <= safe <= end` that is a guaranteed
        grapheme-cluster boundary in `span`.
    """
    var safe = end
    var cur_gbp = gbp_other
    var cur_ascii = False
    var has_cur = False
    while safe > 0:
        var cp: UInt32
        var n: Int
        cp, n = _decode_previous_codepoint(span, safe)
        var prev_gbp = _gbp_lookup(cp)
        var candidate = safe - n

        # A boundary exists between `prev_gbp` (the codepoint just before
        # `safe`, i.e. at byte offset `candidate`) and `cur_gbp` (the
        # codepoint at byte offset `safe`, if we've already seen one) iff
        # either gbp is Control/CR/LF and we're not in the CR × LF
        # no-break case.
        if has_cur:
            var is_crlf = prev_gbp == gbp_cr and cur_gbp == gbp_lf
            if not is_crlf and (
                prev_gbp == gbp_control
                or prev_gbp == gbp_cr
                or prev_gbp == gbp_lf
                or cur_gbp == gbp_control
                or cur_gbp == gbp_cr
                or cur_gbp == gbp_lf
            ):
                return safe
            # Printable ASCII can only be joined to what precedes it by GB9b
            # (Prepend), so anything else is a boundary.
            if cur_ascii and prev_gbp != gbp_prepend:
                return safe
        cur_gbp = prev_gbp
        cur_ascii = n == 1 and _is_safe_ascii_for_grapheme(span[candidate])
        has_cur = True
        safe = candidate

    return 0
