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
//! What a checkpoint does to text before its segmenter sees it.
//!
//! A [`Normalizer`] is a sequence of [`Step`]s, so a new checkpoint is a new
//! slice rather than a new arm everywhere. [`Step::Metaspace`] is never applied
//! to whole text: it maps characters to characters, so it moves no piece
//! boundary, and the segmenter applies it to pieces that miss the cache.

use std::borrow::Cow;

use bpe::workspace::PieceRewrite;
// HuggingFace's own tables, not the maintained crate's: see the workspace manifest. The
// quick check ships with the transform, so the two cannot disagree on "already normalized".
use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick};

/// The word-start marker a SentencePiece-style checkpoint writes for a space.
pub const METASPACE: &str = "\u{2581}";

/// One transformation in a [`Normalizer`]'s sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Step {
    /// Unicode NFC, as HuggingFace's `NFC` normalizer.
    Nfc,
    /// `Replace ' ' -> U+2581`, as HuggingFace's `Replace` normalizer.
    Metaspace,
}

impl Step {
    /// How a segmenter applies this step to one piece, or `None` for a step
    /// that may not be applied per piece. [`Step::Metaspace`] may: one
    /// character to one character preserves every piece boundary. [`Step::Nfc`]
    /// may not: composition crosses characters, so a mark at the head of a
    /// piece would compose with the tail of the piece before it.
    pub(crate) const fn piece_rewrite(self) -> Option<PieceRewrite> {
        match self {
            Self::Nfc => None,
            Self::Metaspace => Some(rewrite_metaspace),
        }
    }

    /// Whether the segmenter applies this step one piece at a time.
    pub const fn per_piece(self) -> bool {
        self.piece_rewrite().is_some()
    }

    /// `text` with this step applied, borrowing it when nothing changes.
    fn apply<'a>(self, text: Cow<'a, str>) -> Cow<'a, str> {
        match self {
            Self::Nfc => {
                if is_nfc(&text) {
                    return text;
                }
                // The iterator yields (char, offset-delta); we re-encode from scratch.
                let normalized: String = text.nfc().map(|(c, _)| c).collect();
                Cow::Owned(normalized)
            }
            Self::Metaspace => {
                if !text.as_bytes().contains(&b' ') {
                    return text;
                }
                let mut out = Vec::with_capacity(text.len());
                rewrite_metaspace(text.as_bytes(), &mut out);
                Cow::Owned(String::from_utf8(out).expect("a marker for a space stays UTF-8"))
            }
        }
    }
}

/// Append `piece` with each space rewritten to the metaspace marker.
///
/// One byte becomes three, so the output is UTF-8 unless the input was not.
pub(crate) fn rewrite_metaspace(piece: &[u8], out: &mut Vec<u8>) {
    let mut rest = piece;
    while let Some(at) = memchr::memchr(b' ', rest) {
        out.extend_from_slice(&rest[..at]);
        out.extend_from_slice(METASPACE.as_bytes());
        rest = &rest[at + 1..];
    }
    out.extend_from_slice(rest);
}

/// Whether `text` is already NFC, skipping ASCII runs eight bytes at a time.
///
/// Equivalent to `is_nfc_quick(text.chars()) == Yes`: the reference walk's only
/// state is the previous character's combining class, and every ASCII character
/// has quick-check Yes and class 0, so reaching one resets that state and the
/// walk decomposes into independent walks over the maximal non-ASCII runs. Byte
/// runs find them exactly, since an ASCII byte never appears inside a UTF-8
/// multi-byte sequence.
fn is_nfc(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        let start = ascii_run_end(bytes, at);
        if start == bytes.len() {
            break;
        }
        let end = non_ascii_run_end(bytes, start);
        if is_nfc_quick(text[start..end].chars()) != IsNormalized::Yes {
            return false;
        }
        at = end;
    }
    true
}

const HIGH_BITS: u64 = 0x8080_8080_8080_8080;

/// The first non-ASCII byte at or after `from`, or `bytes.len()`. 99.4% of the
/// agentic corpus is ASCII, so it is written to find nothing fast.
#[inline]
fn ascii_run_end(bytes: &[u8], from: usize) -> usize {
    let mut at = from;
    while let Some(block) = bytes.get(at..at + 32) {
        let (words, _) = block.as_chunks::<8>();
        let any = words
            .iter()
            .fold(0, |acc, word| acc | u64::from_le_bytes(*word));
        if any & HIGH_BITS != 0 {
            break;
        }
        at += 32;
    }
    while at + 8 <= bytes.len() {
        let word = u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"));
        let high = word & HIGH_BITS;
        if high != 0 {
            // Low byte is the lowest address, so the lowest set bit is the first hit.
            return at + high.trailing_zeros() as usize / 8;
        }
        at += 8;
    }
    while at < bytes.len() && bytes[at] < 0x80 {
        at += 1;
    }
    at
}

/// The first ASCII byte at or after `from`, or `bytes.len()`.
#[inline]
fn non_ascii_run_end(bytes: &[u8], from: usize) -> usize {
    let mut at = from;
    while at + 8 <= bytes.len() {
        let word = u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"));
        let low = !word & HIGH_BITS;
        if low != 0 {
            return at + low.trailing_zeros() as usize / 8;
        }
        at += 8;
    }
    while at < bytes.len() && bytes[at] >= 0x80 {
        at += 1;
    }
    at
}

/// The normalizer a checkpoint declares, applied to a text segment before its
/// segmenter runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalizer {
    /// Text reaches the segmenter as written.
    None,
    /// Unicode NFC, as HuggingFace's `NFC` normalizer.
    Nfc,
    /// `Replace ' ' -> '\u{2581}'`, applied per piece by the segmenter.
    Metaspace,
}

impl Normalizer {
    /// What a `tokenizer.json` calls this normalizer in its `normalizer.type`.
    ///
    /// The name the artifact declares, so a family's declaration can be checked
    /// against the checkpoint rather than trusted. Gemma writes its metaspace
    /// step as a `Replace` of the space, which is what that step is.
    #[must_use]
    pub const fn artifact_name(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Nfc => "NFC",
            Self::Metaspace => "Replace",
        }
    }

    /// The steps this normalizer is, in order.
    pub const fn steps(self) -> &'static [Step] {
        match self {
            Self::None => &[],
            Self::Nfc => &[Step::Nfc],
            Self::Metaspace => &[Step::Metaspace],
        }
    }

    /// Whether whole-text normalization has nothing to do, whatever the text.
    pub const fn is_identity(self) -> bool {
        let steps = self.steps();
        let mut i = 0;
        while i < steps.len() {
            if !steps[i].per_piece() {
                return false;
            }
            i += 1;
        }
        true
    }

    /// The rewrite the segmenter owes each piece it cuts. At most one.
    pub(crate) const fn piece_rewrite(self) -> Option<PieceRewrite> {
        let steps = self.steps();
        let mut i = 0;
        while i < steps.len() {
            match steps[i].piece_rewrite() {
                Some(rewrite) => return Some(rewrite),
                None => i += 1,
            }
        }
        None
    }

    /// `text` with EVERY step applied, for a caller that has no segmenter.
    pub(crate) fn normalize_whole(self, text: &str) -> Cow<'_, str> {
        let mut text = Cow::Borrowed(text);
        for &step in self.steps() {
            text = step.apply(text);
        }
        text
    }
}

/// Text that has been through a [`Normalizer`], so it cannot be normalized twice.
pub struct NormalizedString<'a>(Cow<'a, str>);

impl<'a> NormalizedString<'a> {
    /// The normalized text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Claims `s` is already normalized, skipping the pass.
    ///
    /// # Safety
    /// `s` must already be normalized the way this tokenizer would.
    pub unsafe fn from_str(s: &'a str) -> NormalizedString<'a> {
        NormalizedString(Cow::Borrowed(s))
    }
}

/// Converts string types into [`NormalizedString`].
pub trait Normalizable<'a> {
    fn normalize(self, how: Normalizer) -> NormalizedString<'a>;
}

impl<'a> Normalizable<'a> for &'a str {
    fn normalize(self, how: Normalizer) -> NormalizedString<'a> {
        let mut text = Cow::Borrowed(self);
        for &step in how.steps() {
            if step.per_piece() {
                continue;
            }
            text = step.apply(text);
        }
        NormalizedString(text)
    }
}

impl<'a, T> Normalizable<'a> for &'a T
where
    T: AsRef<str>,
{
    fn normalize(self, how: Normalizer) -> NormalizedString<'a> {
        self.as_ref().normalize(how)
    }
}

impl<'a> Normalizable<'a> for NormalizedString<'a> {
    fn normalize(self, _: Normalizer) -> NormalizedString<'a> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASCII: &str = "the quick brown fox jumps over the lazy dog, and again";

    /// A non-ASCII run at every alignment: start, end, between ASCII, every
    /// lead length modulo eight, and past 32 where the scan goes block-wise.
    fn mixed_cases() -> Vec<String> {
        let mut cases = Vec::new();
        for pad in 0..ASCII.len() {
            let lead = &ASCII[..pad];
            for run in [
                "\u{e9}",
                "e\u{301}",
                "\u{1100}\u{1161}\u{11a8}",
                "\u{2126}",
                "\u{4f60}\u{597d}",
                "\u{1f600}",
                "a\u{301}b\u{308}",
            ] {
                cases.push(format!("{lead}{run}"));
                cases.push(format!("{lead}{run}{ASCII}"));
                cases.push(format!("{lead}{run} x {run}"));
            }
        }
        cases
    }

    #[test]
    fn skipping_ascii_runs_answers_the_whole_string_check() {
        let mut checked = 0;
        let mut check = |s: &str| {
            assert_eq!(
                is_nfc(s),
                is_nfc_quick(s.chars()) == IsNormalized::Yes,
                "run-split quick check differs for {s:?}"
            );
            checked += 1;
        };
        for s in ["", " ", ASCII] {
            check(s);
        }
        for s in mixed_cases() {
            check(&s);
        }
        assert!(checked > 400, "only {checked} cases");
    }

    #[test]
    fn nfc_quick_check_matches_unconditional() {
        let mut cases: Vec<String> = [
            "",
            "plain ascii text 123 !?/",
            "camelCase and CONTRACTIONS won't",
            "\n\t\r  whitespace  \n",
            "café",                        // precomposed (already NFC)
            "cafe\u{0301}",                // decomposed e + combining acute
            "a\u{0301}b\u{0308}c\u{0323}", // multiple combining marks
            "\u{1100}\u{1161}\u{11a8}",    // decomposed Hangul jamo -> 각
            "\u{AC01}",                    // precomposed Hangul 각
            "Ω \u{2126}",                  // ohm sign normalizes to greek omega
            "ﬁ ﬂ",                         // ligatures (NFC leaves these; NFKC would not)
            "你好世界 mixed 한국어",
            "\u{1f600}\u{1f44d}", // emoji
            // A run starting with a combining mark, which cannot start NFC text.
            "x\u{0301}",
            "abcdefgh\u{0301}",
            "the quick brown fox jumps over \u{1100}\u{1161}\u{11a8}",
            "trailing run \u{4f60}\u{597d}",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        for pad in [0usize, 1, 7, 8, 9, 15, 16, 17] {
            cases.push(format!("{}{}", &ASCII[..pad], "e\u{301}"));
            cases.push(format!("{}{}", &ASCII[..pad], "\u{e9}"));
        }
        cases.extend(mixed_cases());

        for s in &cases {
            let got = s.normalize(Normalizer::Nfc);
            let want: String = s.nfc().map(|(c, _)| c).collect();
            assert_eq!(got.as_str(), want, "NFC mismatch for {s:?}");
        }
    }

    #[test]
    fn normalization_tables_match_the_reference_implementation() {
        assert_eq!(
            unicode_normalization_alignments::UNICODE_VERSION,
            (9, 0, 0),
            "the reference (`tokenizers`) normalizes with Unicode 9.0 tables; if \
             this moved, re-run the native-vs-HF composition and combining-order \
             differentials before accepting the new version"
        );
    }

    #[test]
    fn nfc_borrows_already_normalized_ascii() {
        let s = "the quick brown fox / 123 \n\t";
        match s.normalize(Normalizer::Nfc).0 {
            Cow::Borrowed(b) => assert_eq!(b.as_ptr(), s.as_ptr()),
            Cow::Owned(_) => panic!("ASCII input should borrow, not allocate"),
        }
    }

    /// The Gemma segmenter cuts raw text, so the rewrite must distribute over a cut.
    #[test]
    fn rewriting_pieces_composes_to_rewriting_the_whole() {
        for text in [
            "",
            " ",
            "  ",
            "a b",
            " leading",
            "trailing ",
            "a  b   c",
            "\u{2581} and a space",
            "\u{4f60}\u{597d} \u{d55c}\u{ad6d}\u{c5b4}",
            "tabs\tand spaces\n",
        ] {
            let whole = Step::Metaspace.apply(Cow::Borrowed(text));
            for cut in 0..=text.len() {
                if !text.is_char_boundary(cut) {
                    continue;
                }
                let mut pieces = Vec::new();
                rewrite_metaspace(&text.as_bytes()[..cut], &mut pieces);
                rewrite_metaspace(&text.as_bytes()[cut..], &mut pieces);
                assert_eq!(
                    std::str::from_utf8(&pieces).expect("still UTF-8"),
                    whole.as_ref(),
                    "cut at {cut} of {text:?}"
                );
            }
        }
    }

    #[test]
    fn only_the_whole_text_steps_defeat_the_identity_claim() {
        assert!(Normalizer::None.is_identity());
        assert!(Normalizer::Metaspace.is_identity());
        assert!(!Normalizer::Nfc.is_identity());
        assert!(Normalizer::Metaspace.piece_rewrite().is_some());
        assert!(Normalizer::Nfc.piece_rewrite().is_none());
        assert!(Normalizer::None.piece_rewrite().is_none());
    }
}
