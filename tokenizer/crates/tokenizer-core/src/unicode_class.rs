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
//! Codepoint classification for the pretokenizer scheme.
//!
//! Classes come from [`regex_syntax`], which `regex-automata` is built on, so a class
//! is identical to `\p{..}` under the regex the scanner must agree with. One flags byte
//! per codepoint, two-level: a block index picks a 256-entry page, the low byte the
//! entry. Sharing pages folds 4,352 blocks into 153, and 1,088 KB into 47,872 bytes.

use std::{collections::HashMap, sync::LazyLock};

use regex_syntax::hir::{Class, HirKind};

const PAGE: usize = 256;

const BLOCKS: usize = 0x11_0000 / PAGE;

/// `\p{L}`.
const LETTER: u8 = 1 << 0;
/// `\p{M}`.
const MARK: u8 = 1 << 1;
/// `\p{N}`.
const NUMBER: u8 = 1 << 2;
/// `\s`.
const WHITESPACE: u8 = 1 << 3;
/// `\p{Han}`.
const HAN: u8 = 1 << 4;
/// `[\p{P}\p{S}]`, positive: a control character falls to DeepSeek's catch-all.
const PUNCT_OR_SYMBOL: u8 = 1 << 5;
/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`. Kimi's `&&[^\p{Han}]` is this plus [`HAN`].
const UPPER_GROUP: u8 = 1 << 6;
/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`, the trailing letter bracket.
const LOWER_GROUP: u8 = 1 << 7;

/// The definition of the table; a test sweeps every codepoint of every pattern here.
const SOURCES: [(&str, u8); 8] = [
    (r"\p{L}", LETTER),
    (r"\p{M}", MARK),
    (r"\p{N}", NUMBER),
    (r"\s", WHITESPACE),
    (r"\p{Han}", HAN),
    (r"[\p{P}\p{S}]", PUNCT_OR_SYMBOL),
    (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", UPPER_GROUP),
    (r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", LOWER_GROUP),
];

pub struct Classes {
    blocks: Box<[u16; BLOCKS]>,
    pages: Box<[[u8; PAGE]]>,
}

impl Classes {
    #[inline(always)]
    fn flags(&self, c: char) -> u8 {
        let cp = c as usize;
        self.pages[self.blocks[cp >> 8] as usize][cp & (PAGE - 1)]
    }

    #[inline(always)]
    pub fn is_letter(&self, c: char) -> bool {
        self.flags(c) & LETTER != 0
    }
    #[inline(always)]
    pub fn is_number(&self, c: char) -> bool {
        self.flags(c) & NUMBER != 0
    }
    #[inline(always)]
    pub fn is_whitespace(&self, c: char) -> bool {
        self.flags(c) & WHITESPACE != 0
    }
    #[inline(always)]
    pub fn is_han(&self, c: char) -> bool {
        self.flags(c) & HAN != 0
    }

    /// In the leading letter bracket, with `&&[^\p{Han}]` applied when `han_isolated`.
    #[inline(always)]
    pub fn in_upper_group(&self, c: char, han_isolated: bool) -> bool {
        let f = self.flags(c);
        f & UPPER_GROUP != 0 && !(han_isolated && f & HAN != 0)
    }

    #[inline(always)]
    pub fn in_lower_group(&self, c: char, han_isolated: bool) -> bool {
        let f = self.flags(c);
        f & LOWER_GROUP != 0 && !(han_isolated && f & HAN != 0)
    }

    #[inline(always)]
    pub fn in_letter_run(&self, c: char, marks: bool) -> bool {
        let wanted = if marks { LETTER | MARK } else { LETTER };
        self.flags(c) & wanted != 0
    }

    /// `[^\s\p{L}\p{M}\p{N}]` where the letter arm claims marks, else a mark is punct.
    #[inline(always)]
    pub fn is_punct_with(&self, c: char, excludes_marks: bool) -> bool {
        let excluded = WHITESPACE | NUMBER | LETTER | if excludes_marks { MARK } else { 0 };
        self.flags(c) & excluded == 0
    }

    #[inline(always)]
    pub fn is_punct(&self, c: char) -> bool {
        self.flags(c) & (WHITESPACE | LETTER | NUMBER) == 0
    }

    #[inline(always)]
    pub fn is_punct_or_symbol(&self, c: char) -> bool {
        self.flags(c) & PUNCT_OR_SYMBOL != 0
    }

    /// `[^\r\n\p{L}\p{N}]`, the optional prefix a letter run may absorb.
    #[inline(always)]
    pub fn is_letter_run_prefix(&self, c: char) -> bool {
        c != '\r' && c != '\n' && self.flags(c) & (LETTER | NUMBER) == 0
    }

    /// `[^\r\n\p{L}\p{P}\p{S}]`: no punctuation, which is why DeepSeek also
    /// carries a `[punct][A-Za-z]+` arm.
    #[inline(always)]
    pub fn is_letter_run_prefix_no_punct(&self, c: char) -> bool {
        c != '\r' && c != '\n' && self.flags(c) & (LETTER | PUNCT_OR_SYMBOL) == 0
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        size_of::<[u16; BLOCKS]>() + self.pages.len() * PAGE
    }
}

fn build() -> Classes {
    let mut flat = vec![0u8; 0x11_0000];
    for (pattern, bit) in SOURCES {
        let hir = regex_syntax::parse(pattern)
            .unwrap_or_else(|e| panic!("invalid class pattern {pattern:?}: {e}"));
        let HirKind::Class(Class::Unicode(cls)) = hir.kind() else {
            panic!("pattern {pattern:?} is not a unicode class");
        };
        for range in cls.iter() {
            // Whole ranges: `\p{L}` alone spans ~130k and this runs on first encode.
            for flags in &mut flat[range.start() as usize..=range.end() as usize] {
                *flags |= bit;
            }
        }
    }

    let mut blocks = Box::new([0u16; BLOCKS]);
    let mut pages: Vec<[u8; PAGE]> = Vec::new();
    let mut seen: HashMap<[u8; PAGE], u16> = HashMap::new();
    for (block, slot) in blocks.iter_mut().enumerate() {
        let page: [u8; PAGE] = flat[block * PAGE..(block + 1) * PAGE]
            .try_into()
            .expect("a block is exactly one page wide");
        *slot = *seen.entry(page).or_insert_with(|| {
            pages.push(page);
            u16::try_from(pages.len() - 1).expect("fewer distinct pages than blocks")
        });
    }
    Classes {
        blocks,
        pages: pages.into_boxed_slice(),
    }
}

pub fn classes() -> &'static Classes {
    static CLASSES: LazyLock<Classes> = LazyLock::new(build);
    &CLASSES
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle: the same classes with no packing or range arithmetic to get wrong.
    fn reference_bits(pattern: &str) -> Vec<u64> {
        let hir = regex_syntax::parse(pattern).expect("valid class pattern");
        let mut bits = vec![0u64; (0x11_0000_usize).div_ceil(64)];
        if let HirKind::Class(Class::Unicode(cls)) = hir.kind() {
            for range in cls.iter() {
                for cp in (range.start() as u32)..=(range.end() as u32) {
                    bits[(cp >> 6) as usize] |= 1u64 << (cp & 63);
                }
            }
        }
        bits
    }

    /// Sweeps, not samples: a mis-shared page mis-classes a whole unsampled block.
    #[test]
    fn the_flags_table_matches_bit_by_bit() {
        let cls = classes();
        for (pattern, bit) in SOURCES {
            let want = reference_bits(pattern);
            for cp in 0..0x11_0000u32 {
                let Some(c) = char::from_u32(cp) else {
                    continue;
                };
                let in_reference = want[(cp >> 6) as usize] >> (cp & 63) & 1 != 0;
                assert_eq!(
                    cls.flags(c) & bit != 0,
                    in_reference,
                    "{pattern}: U+{cp:04X}"
                );
            }
        }
    }

    /// Testing the bracket and `\p{Han}` together is sound because `--` is set
    /// difference.
    #[test]
    fn the_han_isolated_brackets_are_the_bracket_minus_han() {
        let cls = classes();
        for (pattern, isolated) in [
            (r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}--\p{Han}]", true),
            (r"[\p{Ll}\p{Lm}\p{Lo}\p{M}--\p{Han}]", false),
        ] {
            let want = reference_bits(pattern);
            for cp in 0..0x11_0000u32 {
                let Some(c) = char::from_u32(cp) else {
                    continue;
                };
                let got = if isolated {
                    cls.in_upper_group(c, true)
                } else {
                    cls.in_lower_group(c, true)
                };
                assert_eq!(
                    got,
                    want[(cp >> 6) as usize] >> (cp & 63) & 1 != 0,
                    "{pattern}: U+{cp:04X}"
                );
            }
        }
    }

    /// A change that quietly stopped sharing pages keeps every test above green.
    #[test]
    fn the_table_stays_small() {
        let bytes = classes().bytes();
        assert!(
            bytes < 128 * 1024,
            "the flags table grew to {bytes} bytes; it replaced 1,088 KB to fit in cache"
        );
    }

    /// Deliberately a sample: `char`'s properties differ in definition (`\p{L}` is
    /// general-category Letter, `is_alphabetic` is Alphabetic) and in Unicode version.
    #[test]
    fn classes_match_unicode_properties() {
        let c = classes();
        for ch in [
            'a', 'Z', '\u{4f60}', '\u{00e9}', '\u{0663}', '½', ' ', '\u{00a0}', '!', '。',
        ] {
            assert_eq!(c.is_whitespace(ch), ch.is_whitespace(), "\\s for {ch:?}");
            assert_eq!(c.is_number(ch), ch.is_numeric(), "\\p{{N}} for {ch:?}");
            assert_eq!(c.is_letter(ch), ch.is_alphabetic(), "\\p{{L}} for {ch:?}");
        }
        // CJK is `Lo`: in BOTH brackets, and in neither once Kimi isolates Han.
        assert!(c.in_upper_group('\u{4f60}', false));
        assert!(c.in_lower_group('\u{4f60}', false));
        assert!(!c.in_upper_group('\u{4f60}', true));
        assert!(!c.in_lower_group('\u{4f60}', true));
        assert!(c.is_han('\u{4f60}') && !c.is_han('a'));
        assert!(c.in_upper_group('A', false) && !c.in_lower_group('A', false));
        assert!(c.in_lower_group('a', false) && !c.in_upper_group('a', false));
        assert!(c.is_punct('!') && c.is_punct('。') && !c.is_punct('a'));
        assert!(c.is_punct('\u{ff01}'), "fullwidth ! is punct");
    }
}
