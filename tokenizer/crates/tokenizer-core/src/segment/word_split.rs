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
//! The word-boundary segmenter, for a checkpoint whose declared pretokenizer its
//! own normalizer defeats. Gemma 4's `tokenizer.json` declares `Split(" ")`, but
//! its normalizer rewrites every space to U+2581 first, so the split never
//! matches and the BPE is handed whole segments. This reads the boundaries back
//! out of the vocabulary.
//!
//! Cuts are made on RAW text, before the metaspace rewrite, which is
//! equivalent because that rewrite is one character to one character: raw cut
//! positions map one-to-one onto normalized ones. Cutting first lets the rewrite
//! be paid once per distinct word on a cache miss.

use bpe::applicative::ApplicativeBpe;
use memchr::memchr2;

use crate::normalizer::METASPACE;

const MARKER: &[u8] = METASPACE.as_bytes();

/// The marker's first byte; a lead byte, so every hit is at a character boundary.
const MARKER_LEAD: u8 = MARKER[0];

/// Where metaspace-normalized text may be cut without changing the merges. A
/// merge joins two symbols exactly when their concatenation is a vocabulary
/// row, so a merge crosses a position only if some row does. Cutting before a
/// word-start marker is safe unless a row spans it, and those are the rows with an
/// interior marker: runs of the marker (Gemma 4 has 30, up to 31 long) and
/// anything else (Gemma 4 has one, `>\u{2581}</`, an XML artifact).
#[derive(Clone, Debug)]
pub struct WordSplit {
    /// Whether any row is two or more markers, making a run unsplittable.
    runs: bool,
    /// Rows with an interior marker that are not pure runs.
    others: Vec<Spanning>,
    /// Bytes that settle the cut on sight: one just before a marker means no row
    /// spans it. Three values out of 256 for Gemma 4.
    settled: ByteSet,
}

#[derive(Clone, Copy, Debug)]
struct ByteSet([u64; 4]);

impl ByteSet {
    const ALL: Self = Self([u64::MAX; 4]);

    fn remove(&mut self, b: u8) {
        self.0[(b >> 6) as usize] &= !(1 << (b & 63));
    }

    #[inline(always)]
    fn contains(self, b: u8) -> bool {
        self.0[(b >> 6) as usize] >> (b & 63) & 1 != 0
    }
}

/// A vocabulary row that can span a word start. It spans a cut only by covering
/// the cut's marker, so its own marker starts are the alignments worth testing.
#[derive(Clone, Debug)]
struct Spanning {
    row: Vec<u8>,
    /// Byte offsets of the row's interior markers.
    markers: Vec<usize>,
}

impl Spanning {
    /// Whether this row occurs in the normalization of `text` with its byte `off`
    /// sitting on the marker at `at`. Compared through a normalizing window: a row
    /// byte is a byte of `text` or one of the three a space stands for. Walking out
    /// in both directions makes this "spans" rather than "occurs".
    fn spans(&self, text: &[u8], at: usize, off: usize) -> bool {
        let row = &self.row;
        let (mut i, mut j) = (off, at);
        while i < row.len() {
            if j >= text.len() {
                return false;
            }
            if text[j] == b' ' {
                if !row[i..].starts_with(MARKER) {
                    return false;
                }
                i += MARKER.len();
            } else {
                if row[i] != text[j] {
                    return false;
                }
                i += 1;
            }
            j += 1;
        }
        let (mut i, mut j) = (off, at);
        while i > 0 {
            if j == 0 {
                return false;
            }
            if text[j - 1] == b' ' {
                if i < MARKER.len() || &row[i - MARKER.len()..i] != MARKER {
                    return false;
                }
                i -= MARKER.len();
            } else {
                if row[i - 1] != text[j - 1] {
                    return false;
                }
                i -= 1;
            }
            j -= 1;
        }
        true
    }
}

impl WordSplit {
    /// Read the guard out of `bpe`'s vocabulary.
    pub fn from_vocabulary(bpe: &ApplicativeBpe) -> Self {
        let (mut runs, mut others) = (false, Vec::<Spanning>::new());
        for id in 0..bpe.num_tokens() as u32 {
            let row = bpe.token_bytes(id);
            // Interior is any marker not at byte 0: Gemma's guard is `>` then one.
            let markers: Vec<usize> = marker_offsets(row).filter(|&at| at > 0).collect();
            if markers.is_empty() {
                continue;
            }
            let (chunks, rest) = row.as_chunks::<{ MARKER.len() }>();
            if rest.is_empty() && chunks.iter().all(|c| c == MARKER) {
                runs = true;
            } else {
                others.push(Spanning {
                    row: row.to_vec(),
                    markers,
                });
            }
        }
        Self {
            settled: settled_bytes(&others),
            runs,
            others,
        }
    }

    /// Whether a piece may begin at `at`, which must index a marker in raw `text`.
    #[inline]
    fn may_cut(&self, text: &[u8], at: usize) -> bool {
        if at == 0 {
            return false;
        }
        self.settled.contains(text[at - 1]) || !self.spanned(text, at)
    }

    /// Whether a row spans the cut at `at`, for the bytes `settled` cannot answer.
    fn spanned(&self, text: &[u8], at: usize) -> bool {
        // A run row is markers only, so it spans exactly when one precedes the cut.
        if self.runs && preceded_by_marker(text, at) {
            return true;
        }
        self.others
            .iter()
            .any(|other| other.markers.iter().any(|&off| other.spans(text, at, off)))
    }

    /// The first position at or after `target` where cutting cannot change an id,
    /// or `None` when there is none before the end. Parallel encode chunks on it.
    pub fn safe_split_point(&self, text: &[u8], target: usize) -> Option<usize> {
        let mut at = target;
        while let Some(found) = next_marker(text, at) {
            if self.may_cut(text, found) {
                return Some(found);
            }
            at = found + marker_width(text[found]);
        }
        None
    }

    /// Call `f` with each piece of raw `text`, as written: a caller needing them
    /// normalized applies the metaspace step to each.
    pub fn for_each_piece<'a, F: FnMut(&'a str)>(&'a self, text: &'a str, mut f: F) {
        for piece in Splits::new(self, text) {
            f(piece);
        }
    }
}

pub(super) struct Splits<'a> {
    split: &'a WordSplit,
    text: &'a str,
    start: usize,
    at: usize,
    done: bool,
}

impl<'a> Splits<'a> {
    pub(super) fn new(split: &'a WordSplit, text: &'a str) -> Self {
        Self {
            split,
            text,
            start: 0,
            at: 0,
            done: false,
        }
    }
}

impl<'a> Iterator for Splits<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let bytes = self.text.as_bytes();
        while let Some(found) = next_marker(bytes, self.at) {
            self.at = found + marker_width(bytes[found]);
            if self.split.may_cut(bytes, found) {
                let piece = &self.text[self.start..found];
                self.start = found;
                return Some(piece);
            }
        }

        self.done = true;
        (self.start < self.text.len()).then(|| &self.text[self.start..])
    }
}

/// Bytes a marker occupies in raw text: one for a space, three for U+2581. Markers
/// cannot overlap, so this is also where the next candidate can be.
#[inline]
fn marker_width(first: u8) -> usize {
    if first == b' ' { 1 } else { MARKER.len() }
}

/// The next position at or after `from` where raw text carries a marker.
///
/// REJECTED (9.3% of the profile either way): an inline SWAR test of the first
/// eight bytes before handing to `memchr2`.
#[inline]
fn next_marker(text: &[u8], from: usize) -> Option<usize> {
    let mut at = from;
    while let Some(off) = memchr2(b' ', MARKER_LEAD, text.get(at..)?) {
        let found = at + off;
        // E2 leads every three-byte character, so confirm the two bytes after it.
        if text[found] == b' ' || text[found..].starts_with(MARKER) {
            return Some(found);
        }
        at = found + 1;
    }
    None
}

#[inline]
fn preceded_by_marker(text: &[u8], at: usize) -> bool {
    text[at - 1] == b' ' || (at >= MARKER.len() && &text[at - MARKER.len()..at] == MARKER)
}

/// The bytes that cannot precede a cut any row spans: a spanning row covers the
/// byte before the cut, and that byte is the space a marker stands for, the
/// marker's last byte, or the row's byte before its marker.
fn settled_bytes(others: &[Spanning]) -> ByteSet {
    let mut settled = ByteSet::ALL;
    settled.remove(b' ');
    settled.remove(MARKER[MARKER.len() - 1]);
    for other in others {
        for &off in &other.markers {
            settled.remove(other.row[off - 1]);
        }
    }
    settled
}

/// Byte offsets of the markers in a row, which is normalized text.
fn marker_offsets(row: &[u8]) -> impl Iterator<Item = usize> {
    (0..row.len().saturating_sub(MARKER.len() - 1)).filter(|&i| row[i..].starts_with(MARKER))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What Gemma 4's vocabulary produces, without the 600 ms of parsing.
    fn gemma_shaped() -> WordSplit {
        let others = vec![Spanning {
            row: format!(">{METASPACE}</").into_bytes(),
            markers: vec![1],
        }];
        WordSplit {
            runs: true,
            settled: settled_bytes(&others),
            others,
        }
    }

    /// `may_cut` before the cut moved to raw text: rows searched for in
    /// materialized normalized text, at every start position of a window.
    fn reference_may_cut(split: &WordSplit, text: &str, at: usize) -> bool {
        let normalized = text.replace(' ', METASPACE);
        let at = text[..at].replace(' ', METASPACE).len();
        let bytes = normalized.as_bytes();
        if at == 0 {
            return false;
        }
        if split.runs && at >= MARKER.len() && &bytes[at - MARKER.len()..at] == MARKER {
            return false;
        }
        for other in &split.others {
            for start in at.saturating_sub(other.row.len())..at {
                let end = start + other.row.len();
                if end > at && end <= bytes.len() && bytes[start..end] == *other.row {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn cutting_raw_text_gives_the_pieces_cutting_normalized_text_gives() {
        let split = gemma_shaped();
        let pieces = |text: &str| {
            let mut out = Vec::new();
            split.for_each_piece(text, |p| out.push(p.to_string()));
            out
        };
        for text in [
            "",
            " ",
            "  ",
            "a b",
            "a  b   c",
            " leading",
            "trailing ",
            "> </",
            "x> </y",
            "a> </b c",
            "> </ > </",
            " > </ ",
            "\u{2581}\u{2581}a",
            "a\u{2581}\u{2581}b",
            "a\u{2581}b c",
            "h\u{e9}llo w\u{f6}rld",
            "\u{4f60}\u{597d} \u{4e16}\u{754c}",
            "tab\there and \u{1f600} there",
        ] {
            let raw = pieces(text);
            let normalized = text.replace(' ', METASPACE);
            let want = pieces(&normalized);
            let got: Vec<String> = raw.iter().map(|p| p.replace(' ', METASPACE)).collect();
            assert_eq!(got, want, "raw and normalized cuts differ for {text:?}");
        }
    }

    #[test]
    fn iterator_and_callback_preserve_empty_and_trailing_markers() {
        let split = gemma_shaped();
        for (text, expected) in [
            ("", Vec::<&str>::new()),
            (" ", vec![" "]),
            (METASPACE, vec![METASPACE]),
            ("a ", vec!["a", " "]),
            (concat!("a", "\u{2581}"), vec!["a", METASPACE]),
            ("a  ", vec!["a", "  "]),
            (
                concat!("a", "\u{2581}", "\u{2581}"),
                vec!["a", concat!("\u{2581}", "\u{2581}")],
            ),
        ] {
            let iterated: Vec<&str> = Splits::new(&split, text).collect();
            let mut callback = Vec::new();
            split.for_each_piece(text, |piece| callback.push(piece));
            assert_eq!(iterated, expected, "iterator pieces for {text:?}");
            assert_eq!(callback, expected, "callback pieces for {text:?}");
            assert_eq!(iterated.concat(), text);
            assert!(iterated.iter().all(|piece| !piece.is_empty()));
        }
    }

    #[test]
    fn marker_search_finds_every_marker_and_nothing_else() {
        let long = format!("{}{}", "no marker here at all, ".repeat(8), "\u{2581}end");
        for text in [
            "",
            "plain",
            " a ",
            "\u{2581}",
            // U+2582 and U+25B6 share the marker's lead byte.
            "\u{2582}\u{2581}\u{25b6}",
            "a\u{2582}b \u{2581}c",
            "\u{4f60}\u{597d}\u{2581}",
            // A zero byte borrows into the byte above it in the word test.
            "a\u{0}\u{1} b",
            "\u{0}\u{1}\u{0}\u{1}\u{0}\u{1}\u{0} \u{2581}",
            &long,
        ] {
            let bytes = text.as_bytes();
            let want: Vec<usize> = (0..bytes.len())
                .filter(|&i| bytes[i] == b' ' || bytes[i..].starts_with(MARKER))
                .collect();
            let mut got = Vec::new();
            let mut at = 0;
            while let Some(found) = next_marker(bytes, at) {
                got.push(found);
                at = found + 1;
            }
            assert_eq!(got, want, "markers of {text:?}");
        }
    }

    /// A shortcut saying "safe" when a row does span moves token ids.
    #[test]
    fn may_cut_matches_the_normalized_text_search() {
        let split = gemma_shaped();
        let mut checked = 0usize;
        let mut check = |text: &str| {
            let bytes = text.as_bytes();
            let mut at = 0;
            while let Some(found) = next_marker(bytes, at) {
                assert_eq!(
                    split.may_cut(bytes, found),
                    reference_may_cut(&split, text, found),
                    "may_cut at {found} of {text:?}"
                );
                checked += 1;
                at = found + marker_width(bytes[found]);
            }
        };

        for text in [
            "> </",
            "a> </b",
            "> </ > </",
            "x>\u{2581}</y",
            ">  </",
            "> <",
            " > </ ",
            "a b> </c d",
            ">\u{2581}\u{2581}</",
            "\u{2581}> </\u{2581}",
        ] {
            check(text);
        }

        let corpus =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_15k.txt"))
                .expect("the agentic corpus is checked in");
        check(&corpus);

        // The guard's own alphabet, so cuts land next to its bytes far more often.
        let mut rng = tokenizer_testdata::adversarial::Rng::new(0x2581_2581_2581_2581);
        let alphabet = [" ", "\u{2581}", ">", "<", "/", "a", "\u{4f60}", "\u{301}"];
        let mut buf = String::new();
        for _ in 0..20_000 {
            buf.clear();
            for _ in 0..1 + rng.below(24) {
                buf.push_str(alphabet[rng.below(alphabet.len())]);
            }
            check(&buf);
        }
        assert!(checked > 50_000, "only {checked} candidate cuts");
    }
}
