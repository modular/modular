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
//! Length-optimal BPE by backtracking over a longest-match scan, for a
//! vocabulary whose ids stand in for merge ranks (Property B; see
//! [`crate::applicative`]).
//!
//! The vocabulary lives in a [`TokenTable`], the reverse lookup in a
//! [`TokenIndex`] and the merge rules in a [`PairTable`], all three shared
//! with the other engine. What used to be here instead -- a hash map from a
//! collision-free 32-bit row hash to an id, the three random hash factors that
//! made it collision-free, a `HashMap<Vec<u8>, u32>` of merge results, its
//! reverse, an unused rank `BTreeMap`, and two thread-local caches -- is gone:
//! a lookup is verified against the row it names, so nothing has to be
//! collision-free, and the piece cache belongs to the [`Workspace`] a caller
//! threads through both engines rather than to one of them.
//!
//! [`Workspace`]: crate::workspace::Workspace

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
};

use aneubeck_daachorse::{DoubleArrayAhoCorasick, DoubleArrayAhoCorasickBuilder};
#[cfg(feature = "tiktoken")]
use itertools::Itertools;

use crate::{
    Workspace,
    backtrack_encoder::BacktrackEncoder,
    bitfield::BitField,
    blob::{Blob, BlobError, Builder, Section, SplitPair, Store},
    engine::Engine,
    pair_table::PairTable,
    row_spans::RowSpans,
    token_index::TokenIndex,
    token_table::TokenTable,
    workspace::Scratch,
};

/// Representation of the byte pair dictionary.
/// This struct provides various conversions.
/// We put all of them into a single struct so that they can be reused by different implementations.
#[derive(Clone)]
pub struct BytePairEncoding {
    /// Every token's bytes, by id.
    tokens: TokenTable,
    /// The reverse: bytes to id, over the encodable rows only.
    index: TokenIndex,
    /// The two tokens from which the token got merged.
    /// If the token is an original one, then the two tokens point back to itself.
    split_table: Store<SplitPair>,
    /// The merged token a pair of tokens produces, if any.
    pairs: PairTable<u32>,
    /// An aho corasick automaton to find the next longest token in a byte sequence.
    longest_searcher: DoubleArrayAhoCorasick<u32>,
    /// An aho corasick automaton to find ALL tokens in a byte sequence.
    pub(crate) overlapping_searcher: DoubleArrayAhoCorasick<u32>,
    /// An aho corasick automaton to find ALL tokens in a byte sequence which is being processed in reverse order.
    pub(crate) overlapping_searcher_rev: DoubleArrayAhoCorasick<u32>,
    /// Mapping from a token to the next longest prefix token.
    /// This is in principle information represented by the AhoCorasick automaton.
    /// But we don't have efficient access to it and therefore store it here again.
    /// If there is none, then the value is set to u32::MAX.
    next_prefix_match: Store<u32>,
}

/// Encodable rows paired with their real ids, so skipping one does not renumber the rest.
fn encodable_rows<'a>(
    table: &'a TokenTable,
    unencodable: &'a HashSet<u32>,
) -> impl Iterator<Item = (&'a [u8], u32)> {
    table
        .rows()
        .zip(0u32..)
        .filter(move |(_, id)| !unencodable.contains(id))
}

/// Rebuild one automaton from the bytes its own `serialize` produced.
fn automaton(
    blob: &Blob<'static>,
    kind: Section,
) -> Result<DoubleArrayAhoCorasick<u32>, BlobError> {
    let bytes = blob.required(kind)?;
    // SAFETY: `deserialize_unchecked` requires bytes that `serialize` wrote for
    // this same `V` and version. They were: `write_sections` produced this
    // section, the build script that ran it is the one that compiled this
    // binary, and `Blob::parse` has already checked the container's magic and
    // version, which change whenever the layout does.
    Ok(unsafe { DoubleArrayAhoCorasick::deserialize_unchecked(bytes).0 })
}

fn next_match(longest_searcher: &DoubleArrayAhoCorasick<u32>, text: &[u8]) -> Option<u32> {
    longest_searcher
        .leftmost_find_iter(text)
        .map(|m| m.value())
        .next()
}

/// Whether `token1` followed by `token2` is a pair the merges cannot have
/// produced, i.e. whether a tokenization holding them adjacent is reachable.
///
/// `merged` answers "what does this pair produce", which is the `PairTable` at
/// encode time and the map under construction while the split table is being
/// reverse-engineered. The descent terminates because Property B makes each
/// step strictly decreasing; see the module docs of [`crate::applicative`].
fn is_valid_token_pair(
    merged: impl Fn(u32, u32) -> Option<u32>,
    split_table: &[SplitPair],
    mut token1: u32,
    mut token2: u32,
) -> bool {
    let mut limit = u32::MAX;
    loop {
        if let Some(combined) = merged(token1, token2)
            && combined < limit
        {
            return false;
        }

        if token1 > token2 {
            limit = token1;
            token1 = split_table[token1 as usize].right;
            if token1 == limit {
                limit = token2 + 1;
                token2 = split_table[token2 as usize].left;
                if token2 + 1 == limit {
                    return true;
                }
            }
        } else {
            limit = token2 + 1;
            token2 = split_table[token2 as usize].left;
            if token2 + 1 == limit {
                limit = token1;
                token1 = split_table[token1 as usize].right;
                if token1 == limit {
                    return true;
                }
            }
        }
    }
}

/// Read the tokens from a tiktoken data file, which contains base64 encoded tokens at
/// the start of each line, in descending frequency order.
#[cfg(feature = "tiktoken")]
pub fn read_tiktoken(data: &str) -> Result<Vec<Vec<u8>>, base64::DecodeError> {
    use base64::prelude::*;

    data.lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let encoded_token = line
                .split_whitespace()
                .next()
                .expect("non-empty line has first field");
            BASE64_STANDARD.decode(encoded_token)
        })
        .try_collect()
}

impl BytePairEncoding {
    /// Construct a BytePairEncoding instance from a tiktoken data file.
    ///
    /// The recommended approach is to store the serialized value and reuse
    /// that, to prevent repeating the cost of reverse-engineering the merges.
    #[cfg(feature = "tiktoken")]
    pub fn from_tiktoken(data: &str) -> Result<Self, base64::DecodeError> {
        Ok(Self::from_dictionary(read_tiktoken(data)?))
    }

    /// Construct a BytePairEncoding instance from an iterator that enumerates all tokens.
    pub fn from_dictionary(tokens: impl IntoIterator<Item = Vec<u8>>) -> Self {
        Self::from_dictionary_with_unencodable(tokens, &HashSet::new())
    }

    /// Like [`from_dictionary`](Self::from_dictionary), but keeps the `unencodable` ids
    /// out of every encode-side structure. They keep their slots and stay decodable.
    pub fn from_dictionary_with_unencodable(
        tokens: impl IntoIterator<Item = Vec<u8>>,
        unencodable: &HashSet<u32>,
    ) -> Self {
        let rows: Vec<Vec<u8>> = tokens.into_iter().collect();
        let table = TokenTable::from_rows(&rows);
        // The ids come from a generated file, so a stale one names rows this
        // vocabulary no longer has.
        assert!(
            unencodable.iter().all(|id| (*id as usize) < rows.len()),
            "unencodable names id(s) outside this vocabulary's 0..{}",
            rows.len()
        );

        let index = TokenIndex::build(
            &table,
            (0..rows.len() as u32).filter(|id| !unencodable.contains(id)),
        );

        let longest_searcher = DoubleArrayAhoCorasickBuilder::new()
            .match_kind(aneubeck_daachorse::MatchKind::LeftmostLongest)
            .build_with_values(encodable_rows(&table, unencodable))
            .expect("failed to build AhoCorasick");

        let overlapping_searcher =
            DoubleArrayAhoCorasick::<u32>::with_values(encodable_rows(&table, unencodable))
                .expect("failed to build overlapping searcher");

        let reversed: Vec<Vec<u8>> = rows
            .iter()
            .map(|row| row.iter().copied().rev().collect())
            .collect();
        let reversed = TokenTable::from_rows(&reversed);
        let overlapping_searcher_rev =
            DoubleArrayAhoCorasick::<u32>::with_values(encodable_rows(&reversed, unencodable))
                .expect("failed to build reverse overlapping searcher");

        // Indexed by every id, excluded included, so the index stays the id.
        let next_prefix_match: Vec<_> = table
            .rows()
            .map(|row| next_match(&longest_searcher, &row[0..row.len() - 1]).unwrap_or(u32::MAX))
            .collect();

        let mut split_table = Vec::with_capacity(rows.len());
        // The reverse-engineering below asks what a pair produces while it is
        // still deciding that, so it needs an insertable map; the flat
        // `PairTable` is built from the result.
        let mut merges: HashMap<(u32, u32), u32> = HashMap::with_capacity(rows.len());

        for (id, row) in table.rows().enumerate() {
            // A split here would register the id as a merge result, reachable by merging.
            let mut token1 = if unencodable.contains(&(id as u32)) {
                u32::MAX
            } else {
                next_prefix_match[id]
            };
            while token1 != u32::MAX {
                let rest = &row[table.row_len(token1)..];
                if let Some(token2) = index.get(&table, rest)
                    && token1 < id as u32
                    && token2 < id as u32
                    && is_valid_token_pair(
                        |a, b| merges.get(&(a, b)).copied(),
                        &split_table,
                        token1,
                        token2,
                    )
                {
                    merges.insert((token1, token2), id as u32);
                    split_table.push(SplitPair {
                        left: token1,
                        right: token2,
                    });
                    break;
                }
                token1 = next_prefix_match[token1 as usize];
            }
            if token1 == u32::MAX {
                split_table.push(SplitPair::atomic(id as u32));
            }
        }

        let mut merges: Vec<_> = merges.into_iter().map(|((a, b), id)| (a, b, id)).collect();
        merges.sort_unstable_by_key(|&(_, _, id)| id);
        Self {
            tokens: table,
            index,
            split_table: Store::leak(split_table),
            pairs: PairTable::build(merges),
            overlapping_searcher,
            overlapping_searcher_rev,
            longest_searcher,
            next_prefix_match: Store::leak(next_prefix_match),
        }
    }

    /// Borrow every table a compiled blob holds, and rebuild the three
    /// automata from their serialized bytes.
    ///
    /// Everything but the automata points into `blob`: the rows, their starts,
    /// the byte index, the merge tags and entries, the split table and the
    /// prefix chain are all read in place. `daachorse`'s state type is private
    /// and has no borrowed form, so its `deserialize_unchecked` copies the two
    /// vectors it holds -- a decode of bytes that are already laid out for it,
    /// not a rebuild of the automaton, and the same copy the MessagePack path
    /// made.
    ///
    /// # Errors
    ///
    /// [`BlobError`] when a section this engine needs is missing or malformed.
    pub fn from_blob(blob: &Blob<'static>) -> Result<Self, BlobError> {
        let descriptor = blob.descriptor()?;
        let tokens = TokenTable::from_blob(
            blob.required(Section::TokenBytes)?,
            blob.slice(Section::TokenStarts)?,
            descriptor.vocab_digest,
        );
        let index = TokenIndex::from_blob(
            blob.slice(Section::IndexSlots)?,
            descriptor.index_len as usize,
        )?;
        let pairs = PairTable::from_blob(
            blob.required(Section::PairTags)?,
            blob.required(Section::PairEntries)?,
            descriptor.pair_len as usize,
        )?;
        Ok(Self {
            tokens,
            index,
            split_table: Store::from_static(blob.slice(Section::SplitTable)?),
            pairs,
            longest_searcher: automaton(blob, Section::AutomatonLongest)?,
            overlapping_searcher: automaton(blob, Section::AutomatonOverlapping)?,
            overlapping_searcher_rev: automaton(blob, Section::AutomatonOverlappingRev)?,
            next_prefix_match: Store::from_static(blob.slice(Section::NextPrefix)?),
        })
    }

    /// Write every table this engine holds into a blob under construction.
    pub fn write_sections(&self, b: &mut Builder) {
        let (bytes, starts) = self.tokens.raw();
        b.push_bytes(Section::TokenBytes, bytes);
        b.push_slice(Section::TokenStarts, starts);
        let (slots, _) = self.index.raw();
        b.push_slice(Section::IndexSlots, slots);
        let (tags, _) = self.pairs.tags();
        b.push_bytes(Section::PairTags, tags);
        b.push_bytes(Section::PairEntries, self.pairs.entry_bytes());
        b.push_slice(Section::SplitTable, &self.split_table);
        b.push_slice(Section::NextPrefix, &self.next_prefix_match);
        b.push_bytes(Section::AutomatonLongest, self.longest_searcher.serialize());
        b.push_bytes(
            Section::AutomatonOverlapping,
            self.overlapping_searcher.serialize(),
        );
        b.push_bytes(
            Section::AutomatonOverlappingRev,
            self.overlapping_searcher_rev.serialize(),
        );
    }

    /// Rows the byte index holds, for the blob's descriptor.
    #[must_use]
    pub fn index_len(&self) -> usize {
        self.index.len()
    }

    /// Merge rules the pair table holds, for the blob's descriptor.
    #[must_use]
    pub fn pair_len(&self) -> usize {
        self.pairs.len()
    }

    /// Return the number of tokens in this BPE dictionary.
    pub fn num_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// The vocabulary's rows, for a caller that needs the whole table rather
    /// than one row at a time.
    pub fn tokens(&self) -> &TokenTable {
        &self.tokens
    }

    /// Converts a token id into its corresponding token bytes. An id outside
    /// the vocabulary decodes to nothing.
    #[inline]
    pub fn token_bytes(&self, token_id: u32) -> &[u8] {
        self.tokens.row(token_id)
    }

    pub fn is_atomic(&self, token_id: u32) -> bool {
        self.split_table[token_id as usize] == SplitPair::atomic(token_id)
    }

    /// Whether this encoder can ever emit `token_id`, read back out of the byte lookup.
    pub fn is_encodable(&self, token_id: u32) -> bool {
        self.token(self.token_bytes(token_id)) == Some(token_id)
    }

    /// Returns whether the given token pair is valid according to the BPE merge rules.
    #[inline]
    pub(crate) fn is_valid_token_pair(&self, token1: u32, token2: u32) -> bool {
        is_valid_token_pair(
            |a, b| self.pairs.get(a, b),
            &self.split_table,
            token1,
            token2,
        )
    }

    /// Returns the length of the decoded byte slice of a token.
    #[inline]
    pub fn token_len(&self, token_id: u32) -> usize {
        self.tokens.row_len(token_id)
    }

    /// Returns the first longest match in the provided text.
    pub(crate) fn next_match(&self, text: &[u8]) -> Option<u32> {
        next_match(&self.longest_searcher, text)
    }

    /// Returns the next token which shares the longest prefix with the specified token.
    pub(crate) fn next_prefix(&self, token_id: u32) -> Option<u32> {
        let prefix = self.next_prefix_match[token_id as usize];
        if prefix == u32::MAX {
            None
        } else {
            Some(prefix)
        }
    }

    /// Decode a sequence of tokens back to its original byte sequence.
    /// Note: we don't return here a str, since not every token sequence corresponds to a valid
    /// utf8 sequence.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Vec<u8> {
        let mut text = Vec::with_capacity(tokens.len() * 4);
        for token in tokens {
            text.extend(self.token_bytes(*token));
        }
        text
    }

    fn encode_into_bitfield(&self, bytes: &[u8]) -> (BitField, usize) {
        // Reserve for every byte a bit in the bitfield.
        let mut bitfield = BitField::new(bytes.len() + 1);
        let mut heap = BinaryHeap::with_capacity(bytes.len() * 2);

        heap.extend(
            (0..bytes.len().saturating_sub(1))
                .filter_map(|i| self.token(&bytes[i..i + 2]).map(|e| Reverse((e, i as u32)))),
        );

        let mut count = bytes.len();

        while let Some(Reverse((token, start))) = heap.pop() {
            let start = start as usize;
            if !bitfield.is_set(start) {
                continue;
            }

            let mid = bitfield.successor(start + 1);
            if mid >= bytes.len() {
                continue;
            }

            let end = bitfield.successor(mid + 1);
            if self.token_len(token) != end - start {
                continue;
            }

            bitfield.clear(mid);
            count -= 1;

            if end < bytes.len() {
                let new_end = bitfield.successor(end + 1);
                if let Some(e) = self.token(&bytes[start..new_end]) {
                    heap.push(Reverse((e, start as u32)));
                }
            }

            if start > 0 {
                let new_start = bitfield.predecessor(start - 1);
                if let Some(e) = self.token(&bytes[new_start..end]) {
                    heap.push(Reverse((e, new_start as u32)));
                }
            }
        }

        (bitfield, count)
    }

    fn bitfield_into_tokens(&self, bytes: &[u8], bitfield: BitField, count: usize) -> Vec<u32> {
        let mut encoded = Vec::with_capacity(count);
        let mut start = 0;

        while start < bytes.len() {
            let end = bitfield.successor(start + 1);
            let token = self.token(&bytes[start..end]).expect("token must exist");
            encoded.push(token);
            start = end;
        }

        encoded
    }

    pub fn encode_via_bitfield(&self, text: &[u8]) -> Vec<u32> {
        let (bitfield, count) = self.encode_into_bitfield(text);
        self.bitfield_into_tokens(text, bitfield, count)
    }

    /// The id whose bytes are exactly `token`, if this encoder may emit it.
    #[inline]
    pub fn token(&self, token: &[u8]) -> Option<u32> {
        self.index.get(&self.tokens, token)
    }

    /// Merge bytes according to learned BPE merges, for text no segmenter cut.
    pub fn merge_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if bytes.is_empty() {
            return Vec::new();
        }
        if let Some(token) = self.token(bytes) {
            return vec![token];
        }
        self.encode_via_bitfield(bytes)
    }

    /// Encode text to tokens, for text no segmenter cut.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.merge_bytes(text.as_bytes())
    }

    /// Encode bytes to tokens, for bytes no segmenter cut.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        self.merge_bytes(bytes)
    }

    /// Counts the number tokens produced when encoding the text.
    pub fn count(&self, text: &[u8], ws: &mut Workspace) -> usize {
        let Scratch { ids, marks, .. } = ws.scratch();
        let mut enc = BacktrackEncoder::new(self, text, ids, marks);
        while enc.step().is_some() {}
        enc.count()
    }

    /// Returns the token count iff the total token count stays below the specified `token_limit`.
    /// Otherwise, it returns none.
    /// This function can be faster than `count` when the token_limit is much smaller than the provided text.
    pub fn count_till_limit(
        &self,
        text: &[u8],
        token_limit: usize,
        ws: &mut Workspace,
    ) -> Option<usize> {
        let Scratch { ids, marks, .. } = ws.scratch();
        let mut enc = BacktrackEncoder::new(self, text, ids, marks);
        // When the text has exactly the desired number of tokens, then it could in theory happen that
        // the token_limit is exceeded before the end of the text is reached (and a different encoding is tested).
        // To be on the "safe" side, we add a little buffer for such cases.
        let limit_with_buffer = token_limit.saturating_add(10);

        loop {
            if enc.count() > limit_with_buffer {
                return None;
            }
            if enc.step().is_none() {
                return (enc.count() <= token_limit).then(|| enc.count());
            }
        }
    }

    /// Length-optimal encoding of one piece, on a workspace of its own.
    ///
    /// The allocating form, for a test or a caller outside the encode path;
    /// everything hot goes through [`Engine::encode_piece`].
    pub fn encode_via_backtracking(&self, text: &[u8]) -> Vec<u32> {
        let mut out = Vec::new();
        Workspace::with(|ws| self.backtrack_into(text, ws, &mut out));
        out
    }

    fn backtrack_into(&self, text: &[u8], ws: &mut Workspace, out: &mut Vec<u32>) {
        let Scratch { ids, marks, .. } = ws.scratch();
        let mut enc = BacktrackEncoder::new(self, text, ids, marks);
        while enc.step().is_some() {}
        out.extend_from_slice(enc.tokens());
    }
}

impl Engine for BytePairEncoding {
    fn vocab(&self) -> &TokenTable {
        &self.tokens
    }

    /// The automaton this engine already carries, read as the cut test.
    ///
    /// Its symbols are the piece's own bytes, so the rows and the piece are
    /// spelled alike; and the rows it was built from are the encodable ones,
    /// which is tighter than the argument needs -- a row no merge can reach is
    /// a row no merge can span a cut with.
    fn row_spans(&self) -> Option<RowSpans<'_>> {
        Some(RowSpans::new(&self.overlapping_searcher))
    }

    #[inline]
    fn encode_piece(&self, piece: &[u8], ws: &mut Workspace, out: &mut Vec<u32>) {
        // The whole-piece vocabulary hit is this engine's `ignore_merges=true`
        // semantics, sound because backtracking is length-optimal so such a
        // hit is already the shortest encoding. It stays in this engine: a
        // rank-priority vocabulary can hold rows its own merges never reach,
        // and emitting one would be an id the reference cannot produce.
        match self.token(piece) {
            Some(token) => out.push(token),
            None => self.backtrack_into(piece, ws, out),
        }
    }

    fn encode_text(&self, text: &str, ws: &mut Workspace, out: &mut Vec<u32>) {
        let _ = ws;
        out.extend(self.merge_bytes(text.as_bytes()));
    }

    fn count_piece(&self, piece: &[u8], ws: &mut Workspace) -> usize {
        self.count(piece, ws)
    }

    fn count_piece_till_limit(
        &self,
        piece: &[u8],
        limit: usize,
        ws: &mut Workspace,
    ) -> Option<usize> {
        self.count_till_limit(piece, limit, ws)
    }

    fn vocab_fingerprint(&self) -> u64 {
        self.tokens.digest()
    }
}

/// Create a random test string for the given [`BytePairEncoding`]. The string will be at least [`min_bytes`] long.
#[cfg(feature = "rand")]
pub fn create_test_string(bpe: &BytePairEncoding, min_bytes: usize) -> String {
    create_test_string_with_predicate(bpe, min_bytes, |_| true)
}

/// Create a random test string for the given [`BytePairEncoding`]. The string will be at least [`min_bytes`] long.
/// The given predicate enforces other properties on the generated string. Note that this can hurt performance or
/// even cause non-termination!
#[cfg(feature = "rand")]
pub fn create_test_string_with_predicate(
    bpe: &BytePairEncoding,
    min_bytes: usize,
    predicate: impl Fn(&str) -> bool,
) -> String {
    use rand::{RngExt, rng};

    let mut result = String::new();
    let mut tokens = Vec::new();

    'keep: while result.len() < min_bytes {
        'next: for _ in 0..8 {
            let i = rng().random_range(0..bpe.num_tokens()) as u32;

            if let Ok(token) = std::str::from_utf8(bpe.token_bytes(i)) {
                result.push_str(token);
            } else {
                continue 'next;
            }

            if predicate(&result) {
                tokens.push(i);
                continue 'keep;
            } else {
                result.truncate(result.len() - bpe.token_len(i));
            }
        }

        if let Some(i) = tokens.pop() {
            result.truncate(result.len() - bpe.token_len(i));
        }
    }

    result
}

#[cfg(feature = "rand")]
pub fn select_test_string(text: &str, min_bytes: usize) -> &str {
    use rand::{RngExt, rng};

    let mut start = rng().random_range(0..text.len() - min_bytes);
    while !text.is_char_boundary(start) {
        start -= 1;
    }

    let mut end = start + min_bytes;
    while !text.is_char_boundary(end) {
        end += 1;
    }

    &text[start..end]
}

/// Generate test bytes by concatenating random tokens.
#[cfg(feature = "rand")]
pub fn create_test_bytes(bpe: &BytePairEncoding, min_bytes: usize) -> Vec<u8> {
    use rand::{RngExt, rng};

    let mut result = Vec::new();
    while result.len() < min_bytes {
        let i = rng().random_range(0..bpe.num_tokens());
        result.extend(bpe.token_bytes(i as u32));
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shaped like Qwen 3.5+: single bytes, two merge results, and the orphan `abcd`.
    fn dictionary() -> Vec<Vec<u8>> {
        vec![
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"d".to_vec(),
            b"ab".to_vec(),
            b"abc".to_vec(),
            b"abcd".to_vec(),
        ]
    }

    const ORPHAN: u32 = 6;

    #[test]
    fn an_included_orphan_is_emitted_whole() {
        let bpe = BytePairEncoding::from_dictionary(dictionary());
        assert_eq!(bpe.encode_via_backtracking(b"abcd"), vec![ORPHAN]);
        assert!(bpe.is_encodable(ORPHAN));
    }

    #[test]
    fn an_excluded_orphan_is_never_emitted() {
        let bpe = BytePairEncoding::from_dictionary_with_unencodable(
            dictionary(),
            &HashSet::from([ORPHAN]),
        );
        assert_eq!(bpe.encode_via_backtracking(b"abcd"), vec![5, 3]);
        assert!(!bpe.is_encodable(ORPHAN));
        assert_eq!(bpe.token(b"abcd"), None);
        assert_eq!(bpe.num_tokens(), 7);
        assert_eq!(bpe.token_bytes(ORPHAN), b"abcd");
        assert_eq!(bpe.decode_tokens(&[ORPHAN]), b"abcd".to_vec());
    }

    /// A stale generated list names a row the vocabulary no longer has.
    #[test]
    #[should_panic(expected = "outside this vocabulary's")]
    fn an_id_past_the_vocabulary_is_reported_as_such() {
        BytePairEncoding::from_dictionary_with_unencodable(
            dictionary(),
            &HashSet::from([ORPHAN, 999]),
        );
    }

    /// `"abab"` sits at a lower id than its own operand `"ab"`, the shape of Qwen 3.5+'s
    /// `いっぱ`(247989) + `い`(16098) → `いっぱい`(206716).
    fn property_b_dictionary() -> Vec<Vec<u8>> {
        vec![
            b"a".to_vec(),
            b"b".to_vec(),
            b"abab".to_vec(),
            b"ab".to_vec(),
        ]
    }

    /// The real merge list as a split table: `"a"`+`"b"` → `"ab"`, then `"ab"`+`"ab"`.
    const PROPERTY_B_MERGES: [SplitPair; 4] = [
        SplitPair::atomic(0),
        SplitPair::atomic(1),
        SplitPair::atomic(3),
        SplitPair { left: 0, right: 1 },
    ];
    const VIOLATOR: u32 = 2;

    #[test]
    fn a_property_b_violation_is_silently_mis_split() {
        let bpe = BytePairEncoding::from_dictionary(property_b_dictionary());
        assert_ne!(
            &*bpe.split_table,
            PROPERTY_B_MERGES.as_slice(),
            "from_dictionary reproduced a Property-B-violating merge list; before routing \
             such a vocabulary here instead of to ApplicativeBpe, re-prove that \
             is_valid_token_pair's split_table descent still strictly decreases",
        );
        assert_eq!(
            bpe.split_table[VIOLATOR as usize],
            SplitPair::atomic(VIOLATOR)
        );
    }

    #[test]
    fn excluding_nothing_matches_from_dictionary() {
        let plain = BytePairEncoding::from_dictionary(dictionary());
        let empty =
            BytePairEncoding::from_dictionary_with_unencodable(dictionary(), &HashSet::new());
        for id in 0..plain.num_tokens() as u32 {
            let bytes = plain.token_bytes(id);
            assert_eq!(bytes, empty.token_bytes(id));
            assert_eq!(
                plain.encode_via_backtracking(bytes),
                empty.encode_via_backtracking(bytes),
            );
        }
    }

    /// The compiled form is what ships, so every part of the layout has to
    /// survive a round trip through it -- the borrowed tables and the three
    /// automata, whose bytes are `daachorse`'s own.
    #[test]
    fn the_compiled_form_round_trips() {
        use crate::{
            artifact::{Model, Source},
            blob::compile,
        };

        let bpe = BytePairEncoding::from_dictionary(dictionary());
        let source = Source {
            model: Model::Tiktoken { rows: dictionary() },
            added: Vec::new(),
            normalizer: None,
            pretokenizer: None,
            digest: 0,
        };
        let bytes = compile(&source).expect("a tiktoken source compiles");
        let back = BytePairEncoding::from_blob(&crate::blob::tests::aligned_static(&bytes))
            .expect("the compiled blob loads");

        assert_eq!(back.num_tokens(), bpe.num_tokens());
        assert_eq!(back.vocab_fingerprint(), bpe.vocab_fingerprint());
        for id in 0..bpe.num_tokens() as u32 {
            let row = bpe.token_bytes(id);
            assert_eq!(back.token_bytes(id), row);
            assert_eq!(back.token(row), bpe.token(row));
            assert_eq!(
                back.encode_via_backtracking(row),
                bpe.encode_via_backtracking(row),
            );
        }
    }
}
