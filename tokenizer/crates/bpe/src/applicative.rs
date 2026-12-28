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
//! Rank-priority Byte Pair Encoding, matching the HuggingFace `tokenizers`
//! crate algorithm.
//!
//! Differs from [`crate::byte_pair_encoding::BytePairEncoding`] in two ways:
//!
//! 1. Merges carry an explicit rank (their position in the source merges list).
//!    The encoder always applies the lowest-rank applicable merge next.
//!    `BytePairEncoding` instead uses the merged token's ID as the implicit
//!    rank, which only matches HF semantics when the vocab was trained
//!    tiktoken-style. SentencePiece-trained vocabs (Gemma 4: 465 rank
//!    inversions over 514,906 merges) need this explicit-rank algorithm.
//!
//!    Qwen 3.5+ is rank-monotone but breaks Property B on 27 merges, which
//!    `BytePairEncoding` mis-splits silently; see `byte_pair_encoding.rs`.
//! 2. The initial decomposition operates on Unicode characters with optional
//!    byte fallback for characters not in vocab — again matching HF. The
//!    backtracking encoder in `BytePairEncoding` operates on bytes directly.
//!
//! Faithful port of HF's `merge_word` + `Word::merge_all` in
//! `tokenizers/src/models/bpe/word.rs`.

use std::fmt;

use crate::{
    Workspace,
    blob::{Blob, BlobError, Builder, FLAG_BYTE_FALLBACK, FLAG_IGNORE_MERGES, Section},
    engine::Engine,
    hash::fold,
    pair_table::PairTable,
    row_spans::{RowAutomaton, RowSpans},
    token_index::TokenIndex,
    token_table::TokenTable,
    workspace::{Candidate, Scratch, Symbol},
};

/// A pair of token IDs, used as a merge-table key.
pub type Pair = (u32, u32);

/// What a merge rule says about a pair: where it sits in the checkpoint's
/// merge list, and the token it produces.
#[repr(C)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    zerocopy::FromBytes,
    zerocopy::IntoBytes,
    zerocopy::Immutable,
    zerocopy::KnownLayout,
)]
pub struct Merge {
    /// Position in the source merge list. Lower applies first.
    pub rank: u32,
    /// The token the pair merges into.
    pub result: u32,
}

/// Errors that can occur while constructing an [`ApplicativeBpe`].
///
/// Implemented without `thiserror` to keep the `bpe` crate dependency-light.
#[derive(Debug)]
pub enum BuildError {
    /// A merge rule's concatenated token is not present in the vocab.
    MissingMergedToken {
        a: Vec<u8>,
        b: Vec<u8>,
        merged: Vec<u8>,
    },
    /// A merge rule references a left operand not present in the vocab.
    MissingLeftToken { token: Vec<u8> },
    /// A merge rule references a right operand not present in the vocab.
    MissingRightToken { token: Vec<u8> },
    /// Two vocabulary entries claim the same id, so one row would shadow the
    /// other and every merge naming it would resolve to the wrong bytes.
    DuplicateId {
        id: u32,
        first: Vec<u8>,
        second: Vec<u8>,
    },
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::MissingMergedToken { a, b, merged } => write!(
                f,
                "merge {:?}+{:?} → expected token {:?} not in vocab",
                String::from_utf8_lossy(a),
                String::from_utf8_lossy(b),
                String::from_utf8_lossy(merged),
            ),
            BuildError::MissingLeftToken { token } => write!(
                f,
                "merge left operand {:?} not in vocab",
                String::from_utf8_lossy(token),
            ),
            BuildError::MissingRightToken { token } => write!(
                f,
                "merge right operand {:?} not in vocab",
                String::from_utf8_lossy(token),
            ),
            BuildError::DuplicateId { id, first, second } => write!(
                f,
                "vocabulary id {id} is claimed by both {:?} and {:?}",
                String::from_utf8_lossy(first),
                String::from_utf8_lossy(second),
            ),
        }
    }
}

impl std::error::Error for BuildError {}

/// The symbols a piece is broken into before any merge runs.
///
/// Not a tuning knob. The two give different ids for the same text, and which
/// is correct is a property of the checkpoint's vocabulary, so a family names
/// it rather than having it inferred at each call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PiecePath {
    /// One symbol per byte, for a vocabulary with a row for all 256 of them.
    Bytes,
    /// One symbol per character, for a vocabulary that is not byte-level: a
    /// multi-byte character has its own row there, and starting from bytes
    /// would look for rows that do not exist.
    Chars,
}

/// Above this many symbols the merge pass switches from a linear scan to the
/// heap.
///
/// The heap exists to avoid rescanning every pair after each merge, and it pays
/// an allocation, an ordering and a stale-entry recheck per pop for that. On a
/// whole segment that trade wins easily. On a pre-token it does not: the corpus
/// averages four symbols, where the scan compares three pairs and the heap is
/// pure ceremony. At the bound the scan costs 496 comparisons worst case,
/// which is where the two cross over closely enough that the exact value does
/// not matter.
const LINEAR_MERGE_MAX: usize = 32;

/// How the merge pass is tuned. Production uses [`MergeTuning::DEFAULT`]; a
/// benchmark varies it to measure one knob at a time in a single process,
/// because this class of host cannot resolve a 10% difference across two runs.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct MergeTuning {
    /// Symbol count at or below which the linear scan replaces the heap.
    pub linear_max: usize,
}

impl MergeTuning {
    /// What [`ApplicativeBpe::encode_bytes_into`] uses.
    pub const DEFAULT: Self = Self {
        linear_max: LINEAR_MERGE_MAX,
    };
}

/// Rank-priority BPE encoder. Clone-safe; share via `Arc` across threads.
#[derive(Clone, Debug)]
pub struct ApplicativeBpe {
    /// Every token's bytes, by id. Holes are allowed: a checkpoint's id space
    /// need not be dense.
    rows: TokenTable,
    /// The reverse of `rows`, for the character decomposition.
    index: TokenIndex,
    /// `(left_id, right_id)` -> rank and result. Lower rank = higher priority.
    merges: PairTable<Merge>,
    /// Indexed by byte value; entry is the `<0xXX>` token id or `u32::MAX`
    /// when no fallback token exists. `None` means byte_fallback is disabled.
    ///
    /// The three symbol tables are 2.5 KB together and sit inline rather than
    /// behind a pointer: they are read once per byte and per character, the
    /// innermost loop this engine has.
    byte_fallback: Option<[u32; 256]>,
    /// Each byte's own id, `None` when a byte has no row. Not the identity:
    /// Qwen spells the alphabet in GPT-2's order, byte 0 at id 188.
    byte_symbols: Option<[u32; 256]>,
    /// Each ASCII character's own id, or `u32::MAX`. The character path would
    /// otherwise probe the index for every letter of English text.
    ascii_symbols: [u32; 128],
    /// What a piece decomposes into before merging; see [`PiecePath`].
    path: PiecePath,
    /// Every row of two bytes or more, as the automaton that finds each
    /// occurrence of one -- the test for whether a long piece may be cut. Built
    /// only for a byte-level vocabulary, the one shape where the rows and the
    /// piece are spelled alike (see [`crate::row_spans`]). A tenth of a second
    /// over a quarter of a million rows, hence compiled into the blob.
    spans: Option<RowAutomaton>,
    /// HF's `ignore_merges`: a whole pre-token that is a row is that row, even where
    /// its own merges would spell it otherwise.
    ignore_merges: bool,
    vocab_fingerprint: u64,
}

/// Bytes in the character a UTF-8 lead byte starts, or 1 when it starts none
/// (a continuation byte or an invalid one, which the caller resolves as a
/// single byte).
#[inline(always)]
fn utf8_width(lead: u8) -> usize {
    match lead {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 1,
    }
}

/// Parse a byte-fallback piece of the exact form `<0xHH>` (e.g. `<0x0D>`)
/// into its byte value. Hex digits may be upper- or lower-case. Returns
/// `None` for any other shape.
fn parse_byte_fallback(piece: &[u8]) -> Option<u8> {
    if piece.len() == 6 && &piece[..3] == b"<0x" && piece[5] == b'>' {
        let hi = (piece[3] as char).to_digit(16)?;
        let lo = (piece[4] as char).to_digit(16)?;
        Some((hi * 16 + lo) as u8)
    } else {
        None
    }
}

impl ApplicativeBpe {
    pub fn num_tokens(&self) -> usize {
        self.rows.len()
    }

    /// Construct a rank-priority BPE encoder from a vocabulary (bytes with
    /// their ids, in any order) and an ordered merges list (lower index =
    /// higher priority). Each merge `(a, b)` must resolve to a vocab token
    /// (`a + b` must be a row).
    pub fn new(
        vocab: impl IntoIterator<Item = (Vec<u8>, u32)>,
        merges_list: Vec<(Vec<u8>, Vec<u8>)>,
        byte_fallback: bool,
    ) -> Result<Self, BuildError> {
        let vocab: Vec<(Vec<u8>, u32)> = vocab.into_iter().collect();
        let len = vocab
            .iter()
            .map(|(_, id)| *id as usize + 1)
            .max()
            .unwrap_or(0);
        // Two names for one id would leave `rows` holding whichever came last,
        // and every merge naming that id would then resolve against the wrong
        // bytes -- silently, since both are plausible rows.
        let mut claimed: Vec<Option<&[u8]>> = vec![None; len];
        for (bytes, id) in &vocab {
            let slot = &mut claimed[*id as usize];
            if let Some(first) = slot
                && *first != bytes.as_slice()
            {
                return Err(BuildError::DuplicateId {
                    id: *id,
                    first: first.to_vec(),
                    second: bytes.clone(),
                });
            }
            *slot = Some(bytes);
        }

        let rows = TokenTable::from_indexed(len, vocab.iter().map(|(bytes, id)| (*id, bytes)));
        let index = TokenIndex::build(&rows, 0..len as u32);
        let lookup = |bytes: &[u8]| index.get(&rows, bytes);

        let mut entries = Vec::with_capacity(merges_list.len());
        // Folded in rank order, not map order: re-ranking changes the output.
        let mut digest = rows.digest();
        for (rank, (a, b)) in merges_list.into_iter().enumerate() {
            let a_id = lookup(&a).ok_or(BuildError::MissingLeftToken { token: a.clone() })?;
            let b_id = lookup(&b).ok_or(BuildError::MissingRightToken { token: b.clone() })?;
            let mut merged = Vec::with_capacity(a.len() + b.len());
            merged.extend_from_slice(&a);
            merged.extend_from_slice(&b);
            let result = lookup(&merged).ok_or(BuildError::MissingMergedToken {
                a: a.clone(),
                b: b.clone(),
                merged: merged.clone(),
            })?;
            let rank = rank as u32;
            entries.push((a_id, b_id, Merge { rank, result }));
            digest = fold(
                digest,
                fold(
                    u64::from(a_id) << 32 | u64::from(b_id),
                    u64::from(rank) << 32 | u64::from(result),
                ),
            );
        }

        let byte_fallback_table = if byte_fallback {
            let mut table = [u32::MAX; 256];
            for (b, slot) in table.iter_mut().enumerate() {
                let key = format!("<0x{b:02X}>");
                if let Some(id) = lookup(key.as_bytes()) {
                    *slot = id;
                }
            }
            Some(table)
        } else {
            None
        };

        let byte_ids: [u32; 256] = std::array::from_fn(|b| lookup(&[b as u8]).unwrap_or(u32::MAX));
        let ascii_symbols: [u32; 128] = std::array::from_fn(|c| byte_ids[c]);
        let byte_level = !byte_ids.contains(&u32::MAX);
        let spans = byte_level
            .then(|| RowAutomaton::build(rows.rows().zip(0u32..)))
            .flatten();

        Ok(Self {
            rows,
            index,
            merges: PairTable::build(entries),
            byte_fallback: byte_fallback_table,
            byte_symbols: byte_level.then_some(byte_ids),
            ascii_symbols,
            spans,
            // Characters are HF's own decomposition, and the one a vocabulary
            // that is not byte-level requires; a byte-level family says so.
            path: PiecePath::Chars,
            ignore_merges: false,
            vocab_fingerprint: digest,
        })
    }

    /// Borrow every table a compiled blob holds.
    ///
    /// Nothing is copied: the rows and their starts, the byte index, the merge
    /// tags and entries, and the three 256- and 128-entry symbol tables are all
    /// read in place. This engine has no automata, so unlike the backtracking
    /// one it borrows the blob whole.
    ///
    /// # Errors
    ///
    /// [`BlobError`] when a section this engine needs is missing or malformed.
    pub fn from_blob(blob: &Blob<'static>) -> Result<Self, BlobError> {
        let descriptor = blob.descriptor()?;
        let table = |kind| -> Result<&'static [u32; 256], BlobError> { blob.pod(kind) };
        Ok(Self {
            rows: TokenTable::from_blob(
                blob.required(Section::TokenBytes)?,
                blob.slice(Section::TokenStarts)?,
                descriptor.vocab_digest,
            ),
            index: TokenIndex::from_blob(
                blob.slice(Section::IndexSlots)?,
                descriptor.index_len as usize,
            )?,
            merges: PairTable::from_blob(
                blob.required(Section::PairTags)?,
                blob.required(Section::PairEntries)?,
                descriptor.pair_len as usize,
            )?,
            byte_fallback: (descriptor.flags & FLAG_BYTE_FALLBACK != 0)
                .then(|| table(Section::ByteFallback))
                .transpose()?
                .copied(),
            byte_symbols: blob
                .bytes_of(Section::ByteSymbols)
                .map(|_| table(Section::ByteSymbols))
                .transpose()?
                .copied(),
            ascii_symbols: *blob.pod(Section::AsciiSymbols)?,
            spans: blob.bytes_of(Section::AutomatonOverlapping).map(|bytes| {
                // SAFETY: `from_serialized` requires bytes `serialize` wrote
                // for this same version. `write_sections` produced this section
                // in the build script that compiled this binary, and
                // `Blob::parse` has checked the magic and version, which change
                // whenever the layout does.
                unsafe { RowAutomaton::from_serialized(bytes) }
            }),
            path: match descriptor.piece_path {
                1 => PiecePath::Bytes,
                _ => PiecePath::Chars,
            },
            ignore_merges: descriptor.flags & FLAG_IGNORE_MERGES != 0,
            vocab_fingerprint: descriptor.vocab_fingerprint,
        })
    }

    /// Write every table this engine holds into a blob under construction.
    pub fn write_sections(&self, b: &mut Builder) {
        let (bytes, starts) = self.rows.raw();
        b.push_bytes(Section::TokenBytes, bytes);
        b.push_slice(Section::TokenStarts, starts);
        let (slots, _) = self.index.raw();
        b.push_slice(Section::IndexSlots, slots);
        let (tags, _) = self.merges.tags();
        b.push_bytes(Section::PairTags, tags);
        b.push_bytes(Section::PairEntries, self.merges.entry_bytes());
        if let Some(table) = &self.byte_fallback {
            b.push_slice(Section::ByteFallback, table.as_slice());
        }
        if let Some(table) = &self.byte_symbols {
            b.push_slice(Section::ByteSymbols, table.as_slice());
        }
        b.push_slice(Section::AsciiSymbols, self.ascii_symbols.as_slice());
        if let Some(spans) = &self.spans {
            b.push_bytes(Section::AutomatonOverlapping, spans.serialize());
        }
    }

    /// Rows the byte index holds, for the blob's descriptor.
    #[must_use]
    pub fn index_len(&self) -> usize {
        self.index.len()
    }

    /// Declare what a piece decomposes into. A byte-level vocabulary wants
    /// [`PiecePath::Bytes`]; see the enum for why this is named and not
    /// inferred.
    #[must_use]
    pub fn with_piece_path(mut self, path: PiecePath) -> Self {
        assert!(
            path != PiecePath::Bytes || self.is_byte_level(),
            "the byte path needs a row for all 256 bytes, and this vocabulary \
             has none for at least one of them"
        );
        self.path = path;
        self
    }

    /// Set HF's `ignore_merges`, which changes ids and so the fingerprint.
    #[must_use]
    pub fn with_ignore_merges(mut self, ignore_merges: bool) -> Self {
        if ignore_merges && !self.ignore_merges {
            self.vocab_fingerprint = fold(self.vocab_fingerprint, u64::from(FLAG_IGNORE_MERGES));
        }
        self.ignore_merges = ignore_merges;
        self
    }

    /// What a piece decomposes into before merging.
    #[must_use]
    pub fn piece_path(&self) -> PiecePath {
        self.path
    }

    /// Rows the vocabulary describes, holes included.
    pub fn vocab_size(&self) -> usize {
        self.rows.len()
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// The vocabulary's rows, for a caller that needs the whole table rather
    /// than one row at a time.
    pub fn tokens(&self) -> &TokenTable {
        &self.rows
    }

    /// Vocabulary and merge-order identity, guarding a cache against another model.
    pub fn vocab_fingerprint(&self) -> u64 {
        self.vocab_fingerprint
    }

    /// The bytes of `id`, empty when the vocabulary has no such row.
    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.rows.row(id)
    }

    /// The id whose row is exactly `bytes`, if the vocabulary has one.
    #[inline]
    #[must_use]
    pub fn token(&self, bytes: &[u8]) -> Option<u32> {
        self.index.get(&self.rows, bytes)
    }

    /// Every merge rule: the pair, and what the checkpoint's list says about
    /// it. Slot order, not rank order.
    pub fn merges(&self) -> impl Iterator<Item = (u32, u32, Merge)> {
        self.merges.entries()
    }

    /// Resolve a byte-fallback token (`<0xHH>`) to its raw byte, given the
    /// token's already-looked-up `piece` bytes (callers have just fetched them,
    /// so this takes no second vocab lookup). SentencePiece-derived tokenizers
    /// (Gemma) represent out-of-vocab bytes as these tokens; HF's `ByteFallback`
    /// decoder maps them back to the byte `0xHH` rather than emitting the literal
    /// text. Returns `None` when byte-fallback is disabled or `piece` is not the
    /// canonical `<0xHH>` token for `id` (the forward table is consulted).
    pub fn byte_fallback_byte(&self, id: u32, piece: &[u8]) -> Option<u8> {
        let table = self.byte_fallback.as_ref()?;
        let b = parse_byte_fallback(piece)?;
        (table[b as usize] == id).then_some(b)
    }

    /// Concatenate the byte representations of `ids`, applying byte-fallback
    /// (`<0xHH>` → byte `0xHH`). Unknown ids are skipped. For Gemma-style
    /// tokenizers the output contains U+2581 metaspace markers; callers are
    /// responsible for replacing them with spaces.
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let piece = self.token_bytes(id);
            if piece.is_empty() {
                continue;
            }
            match self.byte_fallback_byte(id, piece) {
                Some(b) => out.push(b),
                None => out.extend_from_slice(piece),
            }
        }
        out
    }

    /// Encode `text` to token IDs, on a workspace of its own.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_into(text, &mut out);
        out
    }

    /// Encode `text`, appending the token ids to `out` with no intermediate
    /// `Vec`. Byte-identical to [`encode`](Self::encode); used by callers that
    /// already own an output buffer but not a workspace.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        Workspace::with(|ws| self.encode_chars_into(text, ws, out));
    }

    /// Encode `text` one character at a time, the decomposition HF's BPE uses
    /// for a vocabulary whose rows are characters rather than bytes.
    pub fn encode_chars_into(&self, text: &str, ws: &mut Workspace, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let scratch = ws.scratch();
        scratch.reset();
        self.initial_symbols_into(text.as_bytes(), &mut scratch.ids);
        self.encode_via_merges_into(scratch, out, LINEAR_MERGE_MAX);
    }

    /// Encode raw bytes, one initial symbol per byte, on a workspace of its own.
    ///
    /// The char path is wrong here: it drops a multi-byte char with no row and
    /// emits one that has a row whole, skipping its merges. `None` when the
    /// vocabulary is not byte-level -- a missing byte row means the wrong
    /// vocabulary, not an unusual input.
    pub fn encode_bytes_into(&self, bytes: &[u8], out: &mut Vec<u32>) -> Option<()> {
        Workspace::with(|ws| self.encode_bytes_into_tuned(bytes, out, MergeTuning::DEFAULT, ws))
    }

    /// [`encode_bytes_into`](Self::encode_bytes_into) with the tuning named
    /// explicitly, so a benchmark can measure one knob at a time in a single
    /// process against one vocabulary.
    #[doc(hidden)]
    pub fn encode_bytes_into_tuned(
        &self,
        bytes: &[u8],
        out: &mut Vec<u32>,
        tuning: MergeTuning,
        ws: &mut Workspace,
    ) -> Option<()> {
        let table = self.byte_symbols.as_ref()?;
        if bytes.is_empty() {
            return Some(());
        }
        // A one-byte piece has no pair, so every step below it is overhead: a
        // `Vec` to hold one id, a symbol list to thread it into, and a heap to
        // find the merges it cannot have. 18.5% of the pre-tokens in the
        // agentic corpus are one byte (of which half are ASCII punctuation, a
        // quarter a lone space, a fifth an ASCII digit -- Qwen's bare `\p{N}`
        // arm makes every digit its own pre-token). Correctness-neutral by
        // construction: a one-symbol list has nothing to merge.
        //
        // Deliberately not generalized to two bytes. Emitting a two-byte
        // vocabulary row whole without running its merges is `ignore_merges`
        // semantics, which this family does not have, and it would emit the
        // 201 merge-unreachable rows the reference can never produce.
        if let &[b] = bytes {
            out.push(table[b as usize]);
            return Some(());
        }
        let scratch = ws.scratch();
        scratch.reset();
        scratch.ids.extend(bytes.iter().map(|&b| table[b as usize]));
        self.encode_via_merges_into(scratch, out, tuning.linear_max);
        Some(())
    }

    /// Whether all 256 bytes have a row, so [`encode_bytes_into`](Self::encode_bytes_into) runs.
    pub fn is_byte_level(&self) -> bool {
        self.byte_symbols.is_some()
    }

    /// Merge the symbols in `scratch.ids` in rank order, appending the result
    /// to `out`.
    ///
    /// Called once per pre-token, which averages about four bytes on this
    /// family's corpus, so the buffers it needs come from the caller's
    /// workspace rather than from an allocation per call, and a short input
    /// skips the queue entirely. See [`LINEAR_MERGE_MAX`].
    fn encode_via_merges_into(&self, scratch: &mut Scratch, out: &mut Vec<u32>, linear_max: usize) {
        if scratch.ids.len() <= linear_max {
            let mut ids = std::mem::take(&mut scratch.ids);
            self.merge_linear(&mut ids, out);
            scratch.ids = ids;
        } else {
            self.merge_via_queue(scratch, out);
        }
    }

    /// Repeatedly apply the lowest-rank merge, rescanning the pairs each time.
    ///
    /// This is the definition of the algorithm rather than an approximation of
    /// it, and on a short input rescanning is cheaper than maintaining a heap.
    /// Ties go to the leftmost pair, which is what the heap's `pos` tiebreak
    /// does: `aaa` under `(a,a) -> b` is `ba`, never `ab`.
    fn merge_linear(&self, ids: &mut Vec<u32>, out: &mut Vec<u32>) {
        while ids.len() > 1 {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..ids.len() - 1 {
                if let Some(merge) = self.merges.get(ids[i], ids[i + 1])
                    && best.is_none_or(|(best_rank, _, _)| merge.rank < best_rank)
                {
                    best = Some((merge.rank, i, merge.result));
                }
            }
            let Some((_, pos, new_id)) = best else { break };
            ids[pos] = new_id;
            ids.remove(pos + 1);
        }
        out.extend_from_slice(ids);
    }

    fn merge_via_queue(&self, scratch: &mut Scratch, out: &mut Vec<u32>) {
        let Scratch {
            ids: initial,
            symbols,
            queue,
            ..
        } = scratch;
        if initial.len() < 2 {
            out.extend_from_slice(initial);
            return;
        }

        let n = initial.len();
        symbols.reserve(n);
        for (i, &id) in initial.iter().enumerate() {
            symbols.push(Symbol {
                id,
                prev: i as isize - 1,
                next: if i + 1 < n { i as isize + 1 } else { -1 },
                removed: false,
            });
        }

        queue.reserve(n);
        for i in 0..n - 1 {
            if let Some(merge) = self.merges.get(symbols[i].id, symbols[i + 1].id) {
                queue.push(Candidate {
                    priority: merge.rank,
                    pos: i,
                    result: merge.result,
                });
            }
        }

        while let Some(top) = queue.pop() {
            let pos = top.pos;
            if symbols[pos].removed {
                continue;
            }
            let next_idx = symbols[pos].next;
            if next_idx < 0 {
                continue;
            }
            let next_idx = next_idx as usize;
            if symbols[next_idx].removed {
                continue;
            }
            match self.merges.get(symbols[pos].id, symbols[next_idx].id) {
                Some(merge) if merge.result == top.result => {}
                _ => continue,
            }

            let new_next = symbols[next_idx].next;
            symbols[pos].id = top.result;
            symbols[pos].next = new_next;
            symbols[next_idx].removed = true;
            if new_next >= 0 {
                symbols[new_next as usize].prev = pos as isize;
            }

            if symbols[pos].prev >= 0 {
                let prev = symbols[pos].prev as usize;
                if let Some(merge) = self.merges.get(symbols[prev].id, symbols[pos].id) {
                    queue.push(Candidate {
                        priority: merge.rank,
                        pos: prev,
                        result: merge.result,
                    });
                }
            }
            if symbols[pos].next >= 0 {
                let next = symbols[pos].next as usize;
                if let Some(merge) = self.merges.get(symbols[pos].id, symbols[next].id) {
                    queue.push(Candidate {
                        priority: merge.rank,
                        pos,
                        result: merge.result,
                    });
                }
            }
        }

        // Index 0 always heads the list: a merge only ever marks its RIGHT
        // neighbour removed, so slot 0 is never a merge target and its `prev`
        // is never rewritten.
        debug_assert!(
            !symbols[0].removed && symbols[0].prev == -1,
            "slot 0 must head the symbol list"
        );
        out.reserve(n);
        let mut cur: isize = 0;
        while cur >= 0 {
            let s = symbols[cur as usize];
            if !s.removed {
                out.push(s.id);
            }
            cur = s.next;
        }
    }

    /// Char-by-char decomposition with optional byte fallback, appended to
    /// `out`.
    ///
    /// Takes bytes rather than `&str` because the engine seam does: a piece a
    /// segmenter cut is UTF-8, but a caller handing raw bytes to a character
    /// vocabulary should get the byte-fallback treatment for the invalid ones
    /// rather than a panic.
    fn initial_symbols_into(&self, text: &[u8], out: &mut Vec<u32>) {
        let mut at = 0;
        while at < text.len() {
            let lead = text[at];
            // An ASCII character is its own row, one load, and needs no
            // decoding at all -- which is the whole of English text. Anything
            // else is decoded a character at a time rather than by validating
            // the piece first: a validating pass would scan every ASCII byte
            // twice for the benefit of the few that are not.
            if lead < 0x80 {
                let id = self.ascii_symbols[lead as usize];
                if id != u32::MAX {
                    out.push(id);
                } else {
                    self.fall_back(&text[at..at + 1], out);
                }
                at += 1;
                continue;
            }
            let width = utf8_width(lead);
            match text
                .get(at..at + width)
                .filter(|bytes| std::str::from_utf8(bytes).is_ok())
            {
                Some(bytes) => {
                    match self.index.get(&self.rows, bytes) {
                        Some(id) => out.push(id),
                        // A character with no row falls back to its bytes;
                        // with byte_fallback disabled it is dropped, which is
                        // HF's behaviour. Gemma 4 always sets byte_fallback.
                        None => self.fall_back(bytes, out),
                    }
                    at += width;
                }
                // Not valid UTF-8. A segmenter's pieces always are, so this is
                // a caller handing raw bytes to a character vocabulary; the
                // byte falls back on its own.
                None => {
                    self.fall_back(&text[at..at + 1], out);
                    at += 1;
                }
            }
        }
    }

    /// Emit each byte's `<0xHH>` row, where the vocabulary has one.
    fn fall_back(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let Some(table) = &self.byte_fallback else {
            return;
        };
        for &b in bytes {
            let id = table[b as usize];
            if id != u32::MAX {
                out.push(id);
            }
        }
    }
}

impl Engine for ApplicativeBpe {
    fn vocab(&self) -> &TokenTable {
        &self.rows
    }

    /// Byte path only. On the character path an out-of-vocabulary character
    /// becomes a `<0xHH>` row spelled as that literal text rather than as the
    /// byte it stands for, so the argument in [`crate::row_spans`] does not
    /// reach.
    fn row_spans(&self) -> Option<RowSpans<'_>> {
        match self.path {
            PiecePath::Bytes => self.spans.as_ref().map(RowAutomaton::spans),
            PiecePath::Chars => None,
        }
    }

    #[inline]
    fn encode_piece(&self, piece: &[u8], ws: &mut Workspace, out: &mut Vec<u32>) {
        match self.path {
            PiecePath::Bytes => {
                self.encode_bytes_into_tuned(piece, out, MergeTuning::DEFAULT, ws)
                    .expect("a byte-level vocabulary, checked by `with_piece_path`");
            }
            PiecePath::Chars => {
                let scratch = ws.scratch();
                scratch.reset();
                self.initial_symbols_into(piece, &mut scratch.ids);
                self.encode_via_merges_into(scratch, out, LINEAR_MERGE_MAX);
            }
        }
    }

    /// HF looks the whole word up before merging, so only a whole pre-token takes this.
    #[inline]
    fn whole_piece(&self, piece: &[u8]) -> Option<u32> {
        if self.ignore_merges {
            self.token(piece)
        } else {
            None
        }
    }

    /// HF has no pre-tokenizer to cut this, so the whole text is one word.
    fn encode_text(&self, text: &str, ws: &mut Workspace, out: &mut Vec<u32>) {
        self.encode_pretoken(text.as_bytes(), ws, out);
    }

    fn count_piece(&self, piece: &[u8], ws: &mut Workspace) -> usize {
        // Counting by encoding, so no count can make a byte-vs-char decision
        // that `encode_piece` did not.
        //
        // TODO(ponytail): O(encode); add a merge-counting walk if count
        // becomes hot.
        let mut ids = std::mem::take(&mut ws.scratch().out);
        ids.clear();
        self.encode_piece(piece, ws, &mut ids);
        let count = ids.len();
        ws.scratch().out = ids;
        count
    }

    fn count_piece_till_limit(
        &self,
        piece: &[u8],
        limit: usize,
        ws: &mut Workspace,
    ) -> Option<usize> {
        let count = self.count_piece(piece, ws);
        (count <= limit).then_some(count)
    }

    fn decode_token_into(&self, id: u32, out: &mut Vec<u8>) {
        let row = self.rows.row(id);
        match self.byte_fallback_byte(id, row) {
            Some(b) => out.push(b),
            None => out.extend_from_slice(row),
        }
    }

    fn vocab_fingerprint(&self) -> u64 {
        self.vocab_fingerprint
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(entries: &[(&str, u32)]) -> Vec<(Vec<u8>, u32)> {
        entries
            .iter()
            .map(|(s, id)| (s.as_bytes().to_vec(), *id))
            .collect()
    }

    /// All 256 bytes at rotated ids (a permutation, not the identity), then `entries`.
    fn byte_level_vocab(entries: &[(&str, u32)]) -> Vec<(Vec<u8>, u32)> {
        let mut rows: Vec<(Vec<u8>, u32)> = (0..=255u8).map(|b| (vec![b], byte_id(b))).collect();
        rows.extend(vocab(entries));
        rows
    }

    fn byte_id(b: u8) -> u32 {
        u32::from(b.rotate_left(1))
    }

    fn merges_of(pairs: &[(&str, &str)]) -> Vec<(Vec<u8>, Vec<u8>)> {
        pairs
            .iter()
            .map(|(a, b)| (a.as_bytes().to_vec(), b.as_bytes().to_vec()))
            .collect()
    }

    #[test]
    fn empty_input_returns_empty() {
        let bpe = ApplicativeBpe::new(vocab(&[("a", 0)]), vec![], false).unwrap();
        assert!(bpe.encode("").is_empty());
    }

    #[test]
    fn single_char_no_merges_returns_one_id() {
        let bpe = ApplicativeBpe::new(vocab(&[("h", 1)]), vec![], false).unwrap();
        assert_eq!(bpe.encode("h"), vec![1]);
    }

    #[test]
    fn one_merge_step() {
        let v = vocab(&[("h", 1), ("i", 2), ("hi", 3)]);
        let bpe = ApplicativeBpe::new(v, merges_of(&[("h", "i")]), false).unwrap();
        assert_eq!(bpe.encode("hi"), vec![3]);
    }

    #[test]
    fn two_step_merge_respects_priority() {
        // ("a","b") rank 0 beats ("b","c") rank 1 → "ab"+"c" → "abc".
        let v = vocab(&[
            ("a", 1),
            ("b", 2),
            ("c", 3),
            ("ab", 4),
            ("bc", 5),
            ("abc", 6),
        ]);
        let m = merges_of(&[("a", "b"), ("b", "c"), ("ab", "c")]);
        let bpe = ApplicativeBpe::new(v, m, false).unwrap();
        assert_eq!(bpe.encode("abc"), vec![6]);
    }

    #[test]
    fn rank_priority_picks_lowest_first() {
        // Same situation as above but flip the ranks: ("b","c") rank 0
        // beats ("a","b") rank 1. The result is "a" + "bc" (two tokens,
        // since "abc" merge isn't reachable from those pieces).
        let v = vocab(&[
            ("a", 1),
            ("b", 2),
            ("c", 3),
            ("ab", 4),
            ("bc", 5),
            ("abc", 6),
        ]);
        let m = merges_of(&[("b", "c"), ("a", "b"), ("a", "bc")]);
        let bpe = ApplicativeBpe::new(v, m, false).unwrap();
        // After "bc" merges first: ["a", "bc"], then ("a","bc") → "abc".
        assert_eq!(bpe.encode("abc"), vec![6]);
    }

    #[test]
    fn rank_priority_no_merge_path_to_full_token() {
        let v = vocab(&[("a", 1), ("b", 2), ("c", 3), ("ab", 4), ("bc", 5)]);
        let m = merges_of(&[("b", "c"), ("a", "b")]);
        let bpe = ApplicativeBpe::new(v, m, false).unwrap();
        assert_eq!(bpe.encode("abc"), vec![1, 5]);
    }

    #[test]
    fn byte_fallback_used_for_missing_char() {
        let v = vocab(&[
            ("<0x61>", 100), // 'a'
            ("<0x62>", 101), // 'b'
            ("<0x63>", 102), // 'c'
        ]);
        let bpe = ApplicativeBpe::new(v, vec![], true).unwrap();
        assert_eq!(bpe.encode("abc"), vec![100, 101, 102]);
    }

    #[test]
    fn byte_fallback_prefers_regular_vocab_when_present() {
        // With both "<0x61>" and "a" in vocab the regular row wins, because
        // initial_symbols looks up the char bytes first.
        let v = vocab(&[("<0x61>", 100), ("a", 200)]);
        let bpe = ApplicativeBpe::new(v, vec![], true).unwrap();
        assert_eq!(bpe.encode("a"), vec![200]);
    }

    #[test]
    fn byte_fallback_handles_multi_byte_utf8_missing_char() {
        // '€' has no row of its own, but each of its three bytes has a fallback.
        let v = vocab(&[("<0xE2>", 50), ("<0x82>", 51), ("<0xAC>", 52)]);
        let bpe = ApplicativeBpe::new(v, vec![], true).unwrap();
        assert_eq!(bpe.encode("€"), vec![50, 51, 52]);
    }

    #[test]
    fn multi_byte_char_in_vocab_uses_single_token() {
        let v = vocab(&[("<0xE2>", 50), ("<0x82>", 51), ("<0xAC>", 52), ("€", 999)]);
        let bpe = ApplicativeBpe::new(v, vec![], true).unwrap();
        assert_eq!(bpe.encode("€"), vec![999]);
    }

    #[test]
    fn merges_can_span_byte_fallback_tokens() {
        let v = vocab(&[("<0x61>", 100), ("<0x62>", 101), ("ab", 200)]);
        let m = merges_of(&[("<0x61>", "<0x62>")]);
        // HF keys a merged token by the concatenation of the operand *strings*,
        // so this one is "<0x61><0x62>" and not "ab". It is not in the vocab,
        // and construction must say so rather than quietly accept "ab".
        let bpe = ApplicativeBpe::new(v, m, true);
        assert!(matches!(bpe, Err(BuildError::MissingMergedToken { .. })));
    }

    #[test]
    fn build_error_reports_missing_left_token() {
        let v = vocab(&[("b", 1), ("ab", 2)]);
        let err = ApplicativeBpe::new(v, merges_of(&[("a", "b")]), false).unwrap_err();
        match err {
            BuildError::MissingLeftToken { token } => assert_eq!(token, b"a"),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn build_error_reports_missing_right_token() {
        let v = vocab(&[("a", 1), ("ab", 2)]);
        let err = ApplicativeBpe::new(v, merges_of(&[("a", "b")]), false).unwrap_err();
        match err {
            BuildError::MissingRightToken { token } => assert_eq!(token, b"b"),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// Two rows at one id silently re-point every merge naming that id.
    #[test]
    fn build_error_reports_two_rows_at_one_id() {
        let err = ApplicativeBpe::new(vocab(&[("a", 1), ("b", 1)]), vec![], false).unwrap_err();
        assert!(matches!(err, BuildError::DuplicateId { id: 1, .. }));
    }

    #[test]
    fn vocab_size_and_num_merges_report_correctly() {
        let v = vocab(&[("a", 1), ("b", 2), ("ab", 3)]);
        let m = merges_of(&[("a", "b")]);
        let bpe = ApplicativeBpe::new(v, m, false).unwrap();
        // Id 0 has no row, and the table keeps its slot rather than renumbering.
        assert_eq!(bpe.vocab_size(), 4);
        assert_eq!(bpe.num_merges(), 1);
    }

    #[test]
    fn encoding_is_deterministic() {
        let v = vocab(&[
            ("a", 1),
            ("b", 2),
            ("c", 3),
            ("ab", 4),
            ("bc", 5),
            ("abc", 6),
        ]);
        let m = merges_of(&[("a", "b"), ("b", "c"), ("ab", "c"), ("a", "bc")]);
        let bpe = ApplicativeBpe::new(v, m, false).unwrap();
        let r1 = bpe.encode("abc");
        let r2 = bpe.encode("abc");
        assert_eq!(r1, r2);
    }

    #[test]
    fn long_input_terminates_with_no_merges() {
        let v = vocab(&[("h", 1), ("i", 2)]);
        let bpe = ApplicativeBpe::new(v, vec![], false).unwrap();
        let s = "hihihihi";
        let expected = vec![1, 2, 1, 2, 1, 2, 1, 2];
        assert_eq!(bpe.encode(s), expected);
    }

    #[test]
    fn merges_apply_repeatedly_across_input() {
        let v = vocab(&[("h", 1), ("i", 2), ("hi", 3)]);
        let m = merges_of(&[("h", "i")]);
        let bpe = ApplicativeBpe::new(v, m, false).unwrap();
        assert_eq!(bpe.encode("hihihi"), vec![3, 3, 3]);
    }

    #[test]
    fn decode_recovers_input_for_no_merge_case() {
        let v = vocab(&[("a", 1), ("b", 2), ("c", 3)]);
        let bpe = ApplicativeBpe::new(v, vec![], false).unwrap();
        let ids = bpe.encode("abc");
        assert_eq!(bpe.decode(&ids), b"abc");
    }

    #[test]
    fn decode_recovers_input_after_merges() {
        let v = vocab(&[("h", 1), ("i", 2), ("hi", 3)]);
        let m = merges_of(&[("h", "i")]);
        let bpe = ApplicativeBpe::new(v, m, false).unwrap();
        let ids = bpe.encode("hihi");
        assert_eq!(bpe.decode(&ids), b"hihi");
    }

    /// Re-ranking the same pairs changes what the encoder emits.
    #[test]
    fn the_fingerprint_sees_merge_order() {
        let v = vocab(&[("a", 1), ("b", 2), ("c", 3), ("ab", 4), ("bc", 5)]);
        let one = ApplicativeBpe::new(v.clone(), merges_of(&[("a", "b"), ("b", "c")]), false)
            .expect("builds");
        let other = ApplicativeBpe::new(v.clone(), merges_of(&[("b", "c"), ("a", "b")]), false)
            .expect("builds");
        let same =
            ApplicativeBpe::new(v, merges_of(&[("a", "b"), ("b", "c")]), false).expect("builds");
        assert_ne!(one.vocab_fingerprint(), other.vocab_fingerprint());
        assert_eq!(one.vocab_fingerprint(), same.vocab_fingerprint());
    }

    /// `abc` is a row its own merges never make: `b`+`c` outranks `a`+`b`.
    fn orphan_bpe(ignore_merges: bool) -> ApplicativeBpe {
        let v = byte_level_vocab(&[("ab", 300), ("bc", 301), ("abc", 302)]);
        ApplicativeBpe::new(v, merges_of(&[("b", "c"), ("a", "b")]), false)
            .expect("builds")
            .with_piece_path(PiecePath::Bytes)
            .with_ignore_merges(ignore_merges)
    }

    #[test]
    fn ignore_merges_reads_only_a_whole_piece_off_the_vocabulary() {
        let (plain, ignoring) = (orphan_bpe(false), orphan_bpe(true));
        let encode = |bpe: &ApplicativeBpe, pretoken: bool| {
            let mut out = Vec::new();
            Workspace::with(|ws| {
                if pretoken {
                    bpe.encode_pretoken(b"abc", ws, &mut out);
                } else {
                    bpe.encode_piece(b"abc", ws, &mut out);
                }
            });
            out
        };
        assert_eq!(plain.whole_piece(b"abc"), None);
        assert_eq!(encode(&plain, true), [byte_id(b'a'), 301]);
        assert_eq!(ignoring.whole_piece(b"abc"), Some(302));
        assert_eq!(encode(&ignoring, true), [302]);
        assert_eq!(
            encode(&ignoring, false),
            [byte_id(b'a'), 301],
            "a piece still merges"
        );
        Workspace::with(|ws| {
            assert_eq!(
                ignoring.count_piece(b"abc", ws),
                2,
                "a piece counts its merges"
            );
            assert_eq!(ignoring.count_piece_till_limit(b"abc", 1, ws), None);
            assert_eq!(ignoring.count_pretoken(b"abc", ws), 1);
            assert_eq!(ignoring.count_pretoken_till_limit(b"abc", 1, ws), Some(1));
            assert_eq!(ignoring.count_pretoken_till_limit(b"abc", 0, ws), None);
            assert_eq!(plain.count_pretoken(b"abc", ws), 2);
        });
        assert_ne!(plain.vocab_fingerprint(), ignoring.vocab_fingerprint());
    }

    /// A cut long piece leaves `abc` as a sub-piece, which merges as the long piece would
    /// and shares the piece cache with a pre-token `abc`, which does not merge.
    #[test]
    fn a_whole_piece_hit_and_a_cut_sub_piece_do_not_share_a_cache_entry() {
        let bpe = orphan_bpe(true);
        let (a, bc) = (byte_id(b'a'), 301);
        let long = [a, bc, byte_id(b'x'), a, bc];
        for long_first in [true, false] {
            let mut ws = Workspace::new();
            ws.set_cut_above(2);
            let vocab = ws.bind(bpe.vocab_fingerprint());
            let mut encode = |piece: &[u8]| {
                let mut out = Vec::new();
                ws.encode_piece(&bpe, vocab, piece, &mut out);
                out
            };
            if long_first {
                assert_eq!(encode(b"abcxabc"), long);
                assert_eq!(encode(b"abc"), [302]);
            } else {
                assert_eq!(encode(b"abc"), [302]);
                assert_eq!(encode(b"abcxabc"), long);
            }
        }
    }

    // Property checks, on `rand` (already an optional dev feature) rather than
    // on a new proptest dependency.

    #[cfg(feature = "rand")]
    use rand::rngs::StdRng;
    #[cfg(feature = "rand")]
    use rand::{RngExt, SeedableRng};

    #[cfg(feature = "rand")]
    /// Build a small ASCII-only BPE for property testing. Vocab covers all
    /// printable ASCII bytes plus a few multi-char merges so the encoder has
    /// reasons to fire.
    fn small_ascii_bpe() -> ApplicativeBpe {
        let mut entries: Vec<(Vec<u8>, u32)> = Vec::new();
        let mut id: u32 = 0;
        for ch in 0x20u8..=0x7eu8 {
            entries.push((vec![ch], id));
            id += 1;
        }
        // Every merge below needs its intermediate and final concatenation
        // present in the vocab.
        for pair in &["th", "he", "the", "an", "in", "ing", "a ", " a", "to"] {
            entries.push((pair.as_bytes().to_vec(), id));
            id += 1;
        }
        let merges = vec![
            ("t", "h"),
            ("h", "e"),
            ("th", "e"),
            ("a", "n"),
            ("i", "n"),
            ("in", "g"),
            ("a", " "),
            (" ", "a"),
            ("t", "o"),
        ];
        let merges = merges
            .into_iter()
            .map(|(a, b)| (a.as_bytes().to_vec(), b.as_bytes().to_vec()))
            .collect();
        ApplicativeBpe::new(entries, merges, false).unwrap()
    }

    #[cfg(feature = "rand")]
    #[test]
    fn prop_encode_decode_roundtrip_ascii() {
        let bpe = small_ascii_bpe();
        let mut rng = StdRng::seed_from_u64(0xCAFE_F00D);
        for _ in 0..500 {
            let len = rng.random_range(0..=100);
            let s: String = (0..len)
                .map(|_| {
                    let b = rng.random_range(0x20u8..=0x7eu8);
                    b as char
                })
                .collect();
            let ids = bpe.encode(&s);
            let decoded = bpe.decode(&ids);
            assert_eq!(
                decoded,
                s.as_bytes(),
                "roundtrip failed for {s:?} → {ids:?} → {:?}",
                String::from_utf8_lossy(&decoded),
            );
        }
    }

    #[cfg(feature = "rand")]
    #[test]
    fn prop_all_output_tokens_are_in_vocab() {
        let bpe = small_ascii_bpe();
        let mut rng = StdRng::seed_from_u64(0xDECAFBAD);
        for _ in 0..500 {
            let len = rng.random_range(0..=100);
            let s: String = (0..len)
                .map(|_| {
                    let b = rng.random_range(0x20u8..=0x7eu8);
                    b as char
                })
                .collect();
            let ids = bpe.encode(&s);
            for id in &ids {
                assert!(
                    !bpe.token_bytes(*id).is_empty(),
                    "encoder emitted id {} not in vocab (input {s:?})",
                    id,
                );
            }
        }
    }

    #[cfg(feature = "rand")]
    #[test]
    fn prop_deterministic_across_runs() {
        let bpe = small_ascii_bpe();
        let mut rng = StdRng::seed_from_u64(0xB16B00B5);
        for _ in 0..200 {
            let len = rng.random_range(0..=80);
            let s: String = (0..len)
                .map(|_| rng.random_range(0x20u8..=0x7eu8) as char)
                .collect();
            let a = bpe.encode(&s);
            let b = bpe.encode(&s);
            assert_eq!(a, b, "non-deterministic encode for {s:?}");
        }
    }

    #[cfg(feature = "rand")]
    #[test]
    fn prop_no_remaining_merge_applicable() {
        // An applicable merge left in the output means one was not applied.
        let bpe = small_ascii_bpe();
        let mut rng = StdRng::seed_from_u64(0xFACEFEED);
        for _ in 0..500 {
            let len = rng.random_range(0..=80);
            let s: String = (0..len)
                .map(|_| rng.random_range(0x20u8..=0x7eu8) as char)
                .collect();
            let ids = bpe.encode(&s);
            for w in ids.windows(2) {
                assert!(
                    !bpe.merges.contains(w[0], w[1]),
                    "merge ({},{}) still applicable after encode of {s:?}: ids={ids:?}",
                    w[0],
                    w[1],
                );
            }
        }
    }

    #[test]
    fn byte_mode_keeps_a_multi_byte_character_the_char_path_drops() {
        let bpe = ApplicativeBpe::new(byte_level_vocab(&[]), vec![], false).expect("builds");
        assert!(bpe.is_byte_level());

        let bytes = "é".as_bytes();
        assert_eq!(bytes.len(), 2);
        let mut out = Vec::new();
        bpe.encode_bytes_into(bytes, &mut out).expect("byte-level");
        assert_eq!(out, vec![byte_id(bytes[0]), byte_id(bytes[1])]);
        assert!(bpe.encode("é").is_empty(), "the char path drops it");
    }

    #[test]
    fn byte_mode_applies_a_merge_whose_operand_outranks_its_result() {
        let vocab = byte_level_vocab(&[("ab", 400), ("abc", 300)]);
        let merges = vec![
            (b"a".to_vec(), b"b".to_vec()),
            (b"ab".to_vec(), b"c".to_vec()),
        ];
        let bpe = ApplicativeBpe::new(vocab, merges, false).expect("builds");

        let mut out = Vec::new();
        bpe.encode_bytes_into(b"abc", &mut out).expect("byte-level");
        assert_eq!(out, vec![300], "rank order decides, not id order");

        let mut doubled = Vec::new();
        bpe.encode_bytes_into(b"abcabc", &mut doubled)
            .expect("byte-level");
        assert_eq!(doubled, vec![300, 300]);
    }

    #[test]
    fn a_vocabulary_missing_a_byte_is_not_byte_level() {
        let bpe = ApplicativeBpe::new(vocab(&[("a", 0), ("b", 1)]), vec![], false).expect("builds");
        assert!(!bpe.is_byte_level());
        let mut out = Vec::new();
        assert!(bpe.encode_bytes_into(b"ab", &mut out).is_none());
        assert!(out.is_empty(), "a refusal must not append a partial encode");
    }

    #[test]
    fn byte_mode_maps_each_byte_through_the_vocabulary_not_its_value() {
        let bpe = ApplicativeBpe::new(byte_level_vocab(&[]), vec![], false).expect("builds");
        let mut out = Vec::new();
        bpe.encode_bytes_into(&[0x00, 0x20, 0x41], &mut out)
            .expect("byte-level");
        assert_eq!(out, vec![byte_id(0x00), byte_id(0x20), byte_id(0x41)]);
        assert_ne!(out[1], 0x20, "the id is not the byte value");
    }

    /// Including "no row" for a byte the vocabulary lacks.
    #[test]
    fn the_ascii_table_agrees_with_the_index() {
        let bpe = ApplicativeBpe::new(vocab(&[("a", 1), ("b", 2), ("ab", 3)]), vec![], false)
            .expect("builds");
        for c in 0..128u8 {
            let probed = bpe.index.get(&bpe.rows, &[c]);
            let tabled = bpe.ascii_symbols[c as usize];
            assert_eq!(probed, (tabled != u32::MAX).then_some(tabled), "{c}");
        }
    }
}
