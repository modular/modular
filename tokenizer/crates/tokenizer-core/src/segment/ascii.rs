//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! What a [`Scheme`] means for the ASCII half of its alphabet, as tables.
//!
//! Over ASCII every arm is a run over eight byte classes, so "do these two
//! bytes belong to one piece?" is an 8x8 table derived from `Scheme` alone.
//! Four pairs need more than the pair and stay boundaries, fixed up per piece
//! in [`bitmap`](super::bitmap): letter prefix, contraction, punct tail, and
//! the whitespace arms that cut inside a run.

use super::scheme::{Contraction, Isolate, LetterPrefix, Letters, PunctClass, Scheme};

/// The eight ASCII classes, one-hot. A byte `>= 0x80` is in none, so it is a
/// boundary on both sides and its piece is deferred. `CONTROL` (`0x00`-`0x08`,
/// `0x0E`-`0x1F`, `0x7F`) is split off from `PUNCT` because it alone separates
/// the two spellings of a punct run: in `[^\s\p{L}\p{N}]`, not `[\p{P}\p{S}]`.
pub const LOWER: u8 = 1 << 0;
pub const UPPER: u8 = 1 << 1;
pub const DIGIT: u8 = 1 << 2;
pub const SPACE: u8 = 1 << 3;
pub const NEWLINE: u8 = 1 << 4;
pub const WSPACE: u8 = 1 << 5;
pub const PUNCT: u8 = 1 << 6;
pub const CONTROL: u8 = 1 << 7;

pub(super) const WS: u8 = SPACE | NEWLINE | WSPACE;
pub(super) const LETTERS: u8 = LOWER | UPPER;

/// Each byte's class bit, `0` for `>= 0x80`; the members never vary by scheme.
const CLASS_BIT_TABLE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0usize;
    while b < 128 {
        t[b] = match b as u8 {
            b'a'..=b'z' => LOWER,
            b'A'..=b'Z' => UPPER,
            b'0'..=b'9' => DIGIT,
            b' ' => SPACE,
            b'\n' | b'\r' => NEWLINE,
            b'\t' | 0x0B | 0x0C => WSPACE,
            0x00..=0x08 | 0x0E..=0x1F | 0x7F => CONTROL,
            _ => PUNCT,
        };
        b += 1;
    }
    t
};

/// [`CLASS_BIT_TABLE`] with an address, which the SIMD paths need.
pub static CLASS_BIT: [u8; 256] = CLASS_BIT_TABLE;

/// The class of `b`, as a one-hot bit; `0` when `b >= 0x80`.
#[inline(always)]
pub fn class_bit(b: u8) -> u8 {
    CLASS_BIT[b as usize]
}

/// A [`Scheme`]'s ASCII half, as the tables the block segmenter indexes.
pub struct AsciiRules {
    /// `follow_of[prev] & class_bit(cur) != 0` is the whole boundary table,
    /// in one load rather than a class lookup and an index. `0` for `>= 0x80`.
    pub follow_of: [u8; 256],
    /// The same rule indexed by class, for the classifier that holds bitmaps.
    pub follow: [u8; 8],
    /// Classes that may be the one-character prefix of a letter run.
    pub prefix_mask: u8,
    pub punct_mask: u8,
    /// Classes ending a pre-pass gap: `\s+(?!\S)` keeps a run before one whole.
    pub gap_end_mask: u8,
    pub digits: crate::scheme::Digits,
    /// Where the contraction sits: a letter piece absorbs it, or it is a piece.
    pub contraction: Contraction,
    pub punct_tail_slash: bool,
    /// Control bytes are the appended `[^\s]` catch-all, not the punctuation
    /// run, so the last one before a letter run leaves the run to prefix it.
    pub control_catchall: bool,
}

impl AsciiRules {
    /// The tables `scheme` implies over ASCII.
    pub const fn of(scheme: Scheme) -> Self {
        Self {
            follow_of: follow_table(scheme),
            follow: follow_by_class(scheme),
            prefix_mask: prefix_mask(scheme),
            punct_mask: punct_mask(scheme),
            gap_end_mask: match scheme.isolate {
                // The pre-pass claims digit runs; CJK is never ASCII.
                Isolate::DigitsAndCjk => DIGIT,
                Isolate::None => 0,
            },
            digits: scheme.digits,
            contraction: scheme.contraction,
            punct_tail_slash: scheme.punct_tail_slash,
            control_catchall: matches!(scheme.punct_class, PunctClass::PunctOrSymbol),
        }
    }

    /// Whether `cur` may continue the piece `prev` is in.
    #[inline(always)]
    pub fn merges(&self, prev: u8, cur: u8) -> bool {
        self.follow_of[prev as usize] & CLASS_BIT[cur as usize] != 0
    }

    /// Whether a piece may start at `cur` after `prev` with no fixup able to
    /// merge the two later. Weaker than `!merges`: three fixups reach past a
    /// pair the table calls a boundary, and a cut must survive all of them.
    #[inline(always)]
    pub fn cut_is_safe(&self, prev: u8, cur: u8) -> bool {
        let (p, c) = (CLASS_BIT[prev as usize], CLASS_BIT[cur as usize]);
        if self.follow_of[prev as usize] & c != 0 {
            return false;
        }
        // A punctuation run's `[\r\n/]*` tail reaches past the newline.
        if c & NEWLINE != 0 || (self.punct_tail_slash && cur == b'/') {
            return false;
        }
        // The one-character prefixes merge when the prefix is itself a piece.
        if p & self.prefix_mask != 0 && c & LETTERS != 0 {
            return false;
        }
        if p & SPACE != 0 && c & self.punct_mask != 0 {
            return false;
        }
        // `SUF?` welded onto a letter arm reaches past the apostrophe.
        if matches!(self.contraction, Contraction::Suffix) && p & LETTERS != 0 && cur == b'\'' {
            return false;
        }
        true
    }
}

/// Which classes may continue a piece after class `1 << k`. Every entry is a
/// run spelled directly; pairs an arm only sometimes joins stay boundaries.
const fn follow_by_class(scheme: Scheme) -> [u8; 8] {
    let mut follow = [0u8; 8];

    // The reverse direction is the camelCase split, unless one bracket spells
    // both letter cases and `helloWorld` is a single piece.
    follow[UPPER.trailing_zeros() as usize] = UPPER | LOWER;
    follow[LOWER.trailing_zeros() as usize] = match scheme.letters {
        Letters::CaseSplit => LOWER,
        Letters::Unified { .. } => LOWER | UPPER,
    };

    follow[DIGIT.trailing_zeros() as usize] = DIGIT;

    // `\s*[\r\n]+`, `\s+(?!\S)` and `\s+` share one maximal run; which wins is a fixup.
    follow[NEWLINE.trailing_zeros() as usize] = WS;
    follow[WSPACE.trailing_zeros() as usize] = WS;
    // ` ?[punct]+` is NOT here: a longer space run gives back only its last one.
    follow[SPACE.trailing_zeros() as usize] = WS;

    // NEWLINE stays out so a run merely following one is not read as the tail.
    let punct = punct_mask(scheme);
    follow[PUNCT.trailing_zeros() as usize] = punct;
    follow[CONTROL.trailing_zeros() as usize] = if punct & CONTROL != 0 {
        punct
    } else {
        // `[^\s]` means "no arm matches", so the last control byte before a
        // letter run ends the run and prefixes it.
        CONTROL
    };
    follow
}

/// [`follow_by_class`] flattened by byte, so the scanner indexes once per byte.
const fn follow_table(scheme: Scheme) -> [u8; 256] {
    let follow = follow_by_class(scheme);
    let mut t = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let c = CLASS_BIT_TABLE[b];
        if c != 0 {
            t[b] = follow[c.trailing_zeros() as usize];
        }
        b += 1;
    }
    t
}

/// The classes ` ?[punct]+` is made of.
const fn punct_mask(scheme: Scheme) -> u8 {
    match scheme.punct_class {
        PunctClass::NotSpaceLetterOrNumber | PunctClass::NotSpaceLetterMarkOrNumber => {
            PUNCT | CONTROL
        }
        // Named positively, and `\p{Cc}` is in neither `\p{P}` nor `\p{S}`.
        PunctClass::PunctOrSymbol => PUNCT,
    }
}

/// The classes that may be the one-character prefix of a letter run.
const fn prefix_mask(scheme: Scheme) -> u8 {
    let mut m = match scheme.letter_prefix {
        // `[^\r\n\p{L}\p{N}]` over ASCII.
        LetterPrefix::NotLetterOrNumber => SPACE | WSPACE | PUNCT | CONTROL,
        // `[^\r\n\p{L}\p{P}\p{S}]` over ASCII: keeps digits, drops punctuation.
        LetterPrefix::NotLetterPunctOrSymbol => SPACE | WSPACE | CONTROL | DIGIT,
    };
    // The pre-pass takes digit runs first, so a digit never reaches a prefix.
    if !matches!(scheme.isolate, Isolate::None) {
        m &= !DIGIT;
    }
    // `[ASCII punct][A-Za-z]+` is an arm of its own ahead of the letter arm,
    // and over ASCII it matches exactly what a punctuation prefix would have.
    // The two differ only on non-ASCII letters, which this lane never decides.
    if scheme.punct_ascii_letters {
        m |= PUNCT;
    }
    m
}

static SCHEME_RULES: &[(Scheme, AsciiRules)] = &[
    (Scheme::O200K, AsciiRules::of(Scheme::O200K)),
    (Scheme::TEKKEN, AsciiRules::of(Scheme::TEKKEN)),
    (Scheme::LIGHTNING, AsciiRules::of(Scheme::LIGHTNING)),
    (Scheme::KIMI, AsciiRules::of(Scheme::KIMI)),
    (Scheme::QWEN35, AsciiRules::of(Scheme::QWEN35)),
    (Scheme::LLAMA3, AsciiRules::of(Scheme::LLAMA3)),
    (Scheme::QWEN2, AsciiRules::of(Scheme::QWEN2)),
    (Scheme::DEEPSEEK_V3, AsciiRules::of(Scheme::DEEPSEEK_V3)),
];

/// The compile-time tables for `scheme`.
///
/// # Panics
///
/// If `scheme` has no entry in `SCHEME_RULES`.
pub fn ascii_rules(scheme: Scheme) -> &'static AsciiRules {
    SCHEME_RULES
        .iter()
        .find_map(|(s, rules)| (*s == scheme).then_some(rules))
        .unwrap_or_else(|| panic!("no segment::ascii rules for scheme {scheme:?}"))
}

const LONG_S_UTF8: [u8; 2] = [0xC5, 0xBF];

/// Consumes `(?i:'s|'t|'re|'ve|'m|'ll|'d)`, returning `pos` if none matches.
/// The fold is Unicode: U+017F takes the `'s` arm and, by
/// `contraction_folds_are_ascii_plus_long_s`, is the only non-ASCII member.
#[inline(always)]
pub(crate) fn scan_contraction(bytes: &[u8], pos: usize) -> usize {
    let len = bytes.len();
    if pos >= len || bytes[pos] != b'\'' || pos + 1 >= len {
        return pos;
    }
    // Nothing in the ASCII dispatch below can start with C5, so this is exact.
    if bytes[pos + 1] == LONG_S_UTF8[0] {
        return if pos + 2 < len && bytes[pos + 2] == LONG_S_UTF8[1] {
            pos + 3
        } else {
            pos
        };
    }
    let then_second = |second: u8| {
        if pos + 2 < len && (bytes[pos + 2] | 0x20) == second {
            pos + 3
        } else {
            pos
        }
    };
    match bytes[pos + 1] | 0x20 {
        b's' | b't' | b'm' | b'd' => pos + 2,
        b'r' | b'v' => then_second(b'e'),
        b'l' => then_second(b'l'),
        _ => pos,
    }
}

/// The last character of `bytes`, which must end on a character boundary.
pub(crate) fn last_char(bytes: &[u8]) -> Option<char> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = bytes.len() - 1;
    while i > 0 && (bytes[i] & 0xC0) == 0x80 {
        i -= 1;
    }
    std::str::from_utf8(&bytes[i..])
        .ok()
        .and_then(|s| s.chars().next())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shipped_scheme_has_rules() {
        for scheme in [
            Scheme::O200K,
            Scheme::KIMI,
            Scheme::QWEN35,
            Scheme::LLAMA3,
            Scheme::QWEN2,
            Scheme::DEEPSEEK_V3,
        ] {
            ascii_rules(scheme);
        }
    }

    #[test]
    fn classes_partition_the_bytes() {
        for b in 0..=255u8 {
            let c = class_bit(b);
            if b < 0x80 {
                assert_eq!(c.count_ones(), 1, "byte {b:#04x} has classes {c:#010b}");
            } else {
                assert_eq!(c, 0, "byte {b:#04x} is not non-ASCII");
            }
        }
        for b in 0..128u8 {
            let c = class_bit(b);
            let ch = b as char;
            assert_eq!(c == LOWER, ch.is_ascii_lowercase());
            assert_eq!(c == UPPER, ch.is_ascii_uppercase());
            assert_eq!(c == DIGIT, ch.is_ascii_digit());
            assert_eq!(c == SPACE, b == b' ');
            assert_eq!(c == NEWLINE, b == b'\n' || b == b'\r');
            assert_eq!(c == WSPACE, b == b'\t' || b == 0x0B || b == 0x0C);
            // Not `is_ascii_whitespace`: the pattern's `\s` has `\v`.
            assert_eq!(
                c & WS != 0,
                matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
            );
        }
    }

    #[test]
    fn control_bytes_follow_the_punct_class_spelling() {
        let kimi = ascii_rules(Scheme::KIMI);
        let deepseek = ascii_rules(Scheme::DEEPSEEK_V3);
        assert!(kimi.merges(b'!', 0x01), "a complement class takes controls");
        assert!(kimi.merges(0x01, b'!'));
        assert!(
            !deepseek.merges(b'!', 0x01),
            "`[\\p{{P}}\\p{{S}}]` does not"
        );
        assert!(!deepseek.merges(0x01, b'!'));
        assert!(kimi.punct_mask & CONTROL != 0);
        assert!(deepseek.punct_mask & CONTROL == 0);
        assert!(deepseek.control_catchall);
        assert!(!kimi.control_catchall);
        assert!(kimi.merges(0x01, 0x02) && deepseek.merges(0x01, 0x02));
    }

    #[test]
    fn the_prefix_set_is_the_arms_ahead_of_the_letter_arm() {
        let kimi = ascii_rules(Scheme::KIMI);
        assert_eq!(kimi.prefix_mask, SPACE | WSPACE | PUNCT | CONTROL);
        let deepseek = ascii_rules(Scheme::DEEPSEEK_V3);
        // The pre-pass claims digits; `[ASCII punct][A-Za-z]+` restores punct.
        assert_eq!(deepseek.prefix_mask, SPACE | WSPACE | PUNCT | CONTROL);
        assert_eq!(deepseek.gap_end_mask, DIGIT);
        assert_eq!(kimi.gap_end_mask, 0);
    }

    #[test]
    fn the_punct_tail_is_not_in_the_table() {
        let kimi = ascii_rules(Scheme::KIMI);
        assert!(!kimi.merges(b'!', b'\n'));
        assert!(kimi.merges(b'\n', b' '), "but a whitespace run continues");
        assert!(
            !kimi.cut_is_safe(b'!', b'\n'),
            "the fixup reaches across it"
        );
    }

    #[test]
    fn the_case_split_is_one_table_entry() {
        let split = ascii_rules(Scheme::KIMI);
        let unified = ascii_rules(Scheme::LLAMA3);
        assert!(!split.merges(b'o', b'W'), "camelCase splits");
        assert!(unified.merges(b'o', b'W'), "one bracket does not");
        for prev in 0..=255u8 {
            for cur in 0..=255u8 {
                if class_bit(prev) == LOWER && class_bit(cur) == UPPER {
                    continue;
                }
                assert_eq!(
                    split.merges(prev, cur),
                    unified.merges(prev, cur),
                    "({prev:#04x}, {cur:#04x})"
                );
            }
        }
    }
}
