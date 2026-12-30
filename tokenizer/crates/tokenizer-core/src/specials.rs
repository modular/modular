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
//! The special-token table, and the scan that cuts raw text on it.

use std::collections::{HashMap, HashSet};

use aneubeck_daachorse::{
    DoubleArrayAhoCorasick, DoubleArrayAhoCorasickBuilder, MatchKind, errors::DaachorseError,
};

use crate::Tokenizer;

#[derive(Debug)]
pub enum SpecialTokenError {
    EmptyToken,
    DuplicateToken(String),
    DuplicateId(u32),
    Automaton(DaachorseError),
}

#[derive(Clone)]
pub(crate) struct SpecialTokens {
    pub(crate) matcher: DoubleArrayAhoCorasick<u32>,
    pub(crate) id_to_token: HashMap<u32, String>,
    pub(crate) token_to_id: HashMap<String, u32>,
    ids: IdSet,
    /// Where the automaton might match, found far cheaper than by running it.
    first_bytes: FirstBytes,
    /// The longest registered special, which bounds the automaton's window.
    max_len: usize,
}

impl SpecialTokens {
    /// A compare and a load, because a decode asks it of every token it emits.
    #[inline]
    pub(crate) fn is_special(&self, id: u32) -> bool {
        self.ids.contains(id)
    }

    pub(crate) fn text(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(String::as_str)
    }

    /// The next special-token match at or after `from`, or `None`. Exact
    /// because a match's first byte always opens some special and a pattern
    /// never depends on the bytes before it, so the earliest candidate is the
    /// only place the leftmost-longest match can begin. A candidate with no
    /// match at offset 0 is a false positive; the search resumes one byte on.
    fn next_match(&self, haystack: &[u8], from: usize) -> Option<(usize, usize, u32)> {
        let mut from = from;
        loop {
            let candidate = self.first_bytes.find(haystack, from)?;
            let window_end = candidate.saturating_add(self.max_len).min(haystack.len());
            let at_candidate = self
                .matcher
                .leftmost_find_iter(&haystack[candidate..window_end])
                .next()
                .filter(|m| m.start() == 0);
            if let Some(m) = at_candidate {
                return Some((candidate, candidate + m.end(), m.value()));
            }
            from = candidate + 1;
        }
    }
}

/// How [`SpecialTokens::next_match`] skips text with no special in it.
#[derive(Clone)]
enum FirstBytes {
    /// `memchr`'s hand-tuned scans outrun a table lookup at this size.
    One(u8),
    Two(u8, u8),
    Three(u8, u8, u8),
    /// A 256-bit membership table.
    Table([u64; 4]),
}

impl FirstBytes {
    fn new(bytes: &HashSet<u8>) -> Self {
        let mut sorted: Vec<u8> = bytes.iter().copied().collect();
        sorted.sort_unstable();
        match sorted.as_slice() {
            [a] => Self::One(*a),
            [a, b] => Self::Two(*a, *b),
            [a, b, c] => Self::Three(*a, *b, *c),
            _ => {
                let mut table = [0u64; 4];
                for &b in bytes {
                    table[usize::from(b) / 64] |= 1 << (usize::from(b) % 64);
                }
                Self::Table(table)
            }
        }
    }

    /// The next byte at or after `from` that opens some special.
    #[inline]
    fn find(&self, haystack: &[u8], from: usize) -> Option<usize> {
        let rest = haystack.get(from..)?;
        let pos = match *self {
            Self::One(a) => memchr::memchr(a, rest),
            Self::Two(a, b) => memchr::memchr2(a, b, rest),
            Self::Three(a, b, c) => memchr::memchr3(a, b, c, rest),
            Self::Table(ref table) => find_in_table(table, rest),
        };
        pos.map(|p| p + from)
    }
}

/// Eight bytes at a time so the membership test pipelines, then the remainder.
#[inline]
fn find_in_table(table: &[u64; 4], haystack: &[u8]) -> Option<usize> {
    let contains = |b: u8| table[usize::from(b) / 64] & (1 << (usize::from(b) % 64)) != 0;
    let (chunks, remainder) = haystack.as_chunks::<8>();
    for (i, chunk) in chunks.iter().enumerate() {
        if let Some(j) = chunk.iter().position(|&b| contains(b)) {
            return Some(i * 8 + j);
        }
    }
    remainder
        .iter()
        .position(|&b| contains(b))
        .map(|j| chunks.len() * 8 + j)
}

/// One bit per id between the lowest and the highest.
#[derive(Clone)]
struct IdSet {
    base: u32,
    words: Box<[u64]>,
}

impl IdSet {
    fn new(ids: impl IntoIterator<Item = u32>) -> Self {
        let ids: Vec<u32> = ids.into_iter().collect();
        let (Some(&base), Some(&top)) = (ids.iter().min(), ids.iter().max()) else {
            return Self {
                base: 0,
                words: Box::new([]),
            };
        };
        let mut words = vec![0u64; ((top - base) as usize / 64) + 1];
        for id in ids {
            let offset = (id - base) as usize;
            words[offset / 64] |= 1 << (offset % 64);
        }
        Self {
            base,
            words: words.into_boxed_slice(),
        }
    }

    #[inline]
    fn contains(&self, id: u32) -> bool {
        let offset = id.wrapping_sub(self.base) as usize;
        match self.words.get(offset / 64) {
            Some(word) => word & (1 << (offset % 64)) != 0,
            None => false,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

// DoubleArrayAhoCorasick doesn't impl Debug.
impl std::fmt::Debug for SpecialTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpecialTokens")
            .field("count", &self.token_to_id.len())
            .finish()
    }
}

pub(crate) enum Segment<'a> {
    Text(&'a str),
    Special(u32),
}

impl Tokenizer {
    /// Splits `text` on the special-token trie. `text` must be RAW: NFC composes
    /// a special's trailing character with a following mark (`>` + U+0338 ->
    /// U+226F) and kills the match, so callers normalize in `Segment::Text`.
    pub(crate) fn for_each_special_segment<'a, F>(
        &self,
        text: &'a str,
        allowed_special: Option<&HashSet<&str>>,
        mut on_segment: F,
    ) where
        F: FnMut(Segment<'a>),
    {
        let Some(specials) = &self.special_tokens else {
            on_segment(Segment::Text(text));
            return;
        };

        // The bitset a decode already uses for `is_special`, not a `HashSet`.
        let allowed_ids = allowed_special.map(|allowed| {
            IdSet::new(
                allowed
                    .iter()
                    .filter_map(|token| specials.token_to_id.get(*token).copied()),
            )
        });

        let allowed = allowed_ids.as_ref();
        if allowed.is_some_and(IdSet::is_empty) {
            on_segment(Segment::Text(text));
            return;
        }

        let mut last = 0;
        let mut cursor = 0;
        while let Some((start, end, id)) = specials.next_match(text.as_bytes(), cursor) {
            if allowed.is_none_or(|a| a.contains(id)) {
                if start > last {
                    on_segment(Segment::Text(&text[last..start]));
                }
                on_segment(Segment::Special(id));
                last = end;
                cursor = end;
            } else {
                let next = text[start..].chars().next().map_or(1, char::len_utf8);
                cursor = (start + next).max(last);
            }
        }
        if last < text.len() {
            on_segment(Segment::Text(&text[last..]));
        }
    }
}

pub(crate) fn build_special_tokens(
    special_tokens: impl IntoIterator<Item = (String, u32)>,
) -> Result<Option<SpecialTokens>, SpecialTokenError> {
    let mut id_to_token = HashMap::new();
    let mut token_to_id = HashMap::new();
    let mut patvals = Vec::new();
    let mut first_bytes = HashSet::new();
    let mut max_len = 0usize;

    for (token, id) in special_tokens {
        if token.is_empty() {
            return Err(SpecialTokenError::EmptyToken);
        }
        if token_to_id.contains_key(&token) {
            return Err(SpecialTokenError::DuplicateToken(token));
        }
        if id_to_token.contains_key(&id) {
            return Err(SpecialTokenError::DuplicateId(id));
        }
        let bytes = token.as_bytes();
        first_bytes.insert(bytes[0]);
        max_len = max_len.max(bytes.len());
        token_to_id.insert(token.clone(), id);
        id_to_token.insert(id, token.clone());
        patvals.push((token.into_bytes(), id));
    }

    if patvals.is_empty() {
        return Ok(None);
    }

    let matcher = DoubleArrayAhoCorasickBuilder::new()
        .match_kind(MatchKind::LeftmostLongest)
        .build_with_values(patvals)
        .map_err(SpecialTokenError::Automaton)?;

    Ok(Some(SpecialTokens {
        matcher,
        ids: IdSet::new(id_to_token.keys().copied()),
        id_to_token,
        token_to_id,
        first_bytes: FirstBytes::new(&first_bytes),
        max_len,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specials(tokens: &[&str]) -> SpecialTokens {
        build_special_tokens(
            tokens
                .iter()
                .enumerate()
                .map(|(id, token)| (token.to_string(), id as u32)),
        )
        .expect("valid special tokens")
        .expect("a non-empty token list builds a matcher")
    }

    #[test]
    fn next_match_finds_nothing_in_text_with_no_candidate_byte() {
        let s = specials(&["<|end|>", "[SEP]"]);
        assert_eq!(
            s.next_match(b"just plain prose, nothing special here", 0),
            None
        );
    }

    #[test]
    fn next_match_skips_a_false_positive_candidate_and_finds_the_real_one() {
        let s = specials(&["<|end|>"]);
        // The first `<` opens the pattern's prefix but never completes it.
        let text = b"a <not a special> then <|end|> tail";
        let real_start = text
            .windows(7)
            .position(|w| w == b"<|end|>")
            .expect("fixture contains the real match");

        let (start, end, id) = s.next_match(text, 0).expect("a real match exists");
        assert_eq!((start, end, id), (real_start, real_start + 7, 0));
        assert_eq!(s.next_match(text, end), None);
    }

    #[test]
    fn next_match_resumes_after_a_match_for_the_next_one() {
        let s = specials(&["<|a|>", "<|b|>"]);
        let text = b"x<|a|>y<|b|>z";

        let (s1, e1, id1) = s.next_match(text, 0).expect("first match");
        assert_eq!((&text[s1..e1], id1), (&b"<|a|>"[..], 0));

        let (s2, e2, id2) = s.next_match(text, e1).expect("second match");
        assert_eq!((&text[s2..e2], id2), (&b"<|b|>"[..], 1));

        assert_eq!(s.next_match(text, e2), None);
    }

    #[test]
    fn next_match_finds_a_candidate_that_opens_the_text() {
        let s = specials(&["<|start|>"]);
        let (start, end, id) = s.next_match(b"<|start|>rest", 0).unwrap();
        assert_eq!((start, end, id), (0, 9, 0));
    }

    #[test]
    fn a_special_ending_the_text_is_not_truncated_by_the_window() {
        // `max_len` comes from these same strings, so the longest must fit.
        let s = specials(&["<|end|>", "<|a_much_longer_special_token|>"]);
        let text = b"leading text <|a_much_longer_special_token|>";
        let start = text.len() - "<|a_much_longer_special_token|>".len();
        assert_eq!(s.next_match(text, 0), Some((start, text.len(), 1)));
    }

    #[test]
    fn first_bytes_uses_memchr_for_one_two_or_three_distinct_first_bytes() {
        assert!(matches!(specials(&["<a>"]).first_bytes, FirstBytes::One(_)));
        assert!(matches!(
            specials(&["<a>", "[b]"]).first_bytes,
            FirstBytes::Two(..)
        ));
        assert!(matches!(
            specials(&["<a>", "[b]", "]c["]).first_bytes,
            FirstBytes::Three(..)
        ));
    }

    #[test]
    fn first_bytes_falls_back_to_a_table_past_three_distinct_bytes() {
        let s = specials(&["<a>", "[b]", "{c}", "(d)"]);
        assert!(matches!(s.first_bytes, FirstBytes::Table(_)));
        for (text, want_id) in [
            (&b"z <a> z"[..], 0),
            (b"z [b] z", 1),
            (b"z {c} z", 2),
            (b"z (d) z", 3),
        ] {
            let (_, _, id) = s.next_match(text, 0).unwrap_or_else(|| {
                panic!("expected a match in {text:?}");
            });
            assert_eq!(id, want_id);
        }
    }
}
