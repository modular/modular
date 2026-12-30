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
//! The per-thread session an encode borrows: the piece cache, and the scratch
//! buffers an engine fills and empties for each piece.
//!
//! One thread-local fetch per top-level call, not a lookup and borrow flag per piece.

use std::{cell::RefCell, cmp::Ordering, collections::BinaryHeap};

use crate::{
    Host,
    bitfield::BitField,
    engine::Engine,
    hash::Key,
    piece_cache::{NARROW_SHARE, PieceCache, Vocab, WIDE_SHARE},
    row_spans::CutScratch,
};

/// Ids a narrow slot holds: three -- a 32-byte slot, four to a line. At equal memory
/// that beat 64-byte slots (Kimi 1177 vs 1129, Qwen 1149 vs 978 MiB/s); 0.3% overflow.
pub const NARROW_IDS: usize = 3;

/// Length above which a piece is offered the vocabulary-proven cut: the narrow key,
/// as a longer one misses the dense tier. 0.09% of an English stream, all of a Han one.
pub const CUT_ABOVE: usize = Key::<2>::MAX_LEN;

/// Words in a wide key: 64 bytes, every piece a segmenter produces bar one in 1000.
pub const WIDE_KEY: usize = 8;

/// Ids a wide slot holds: fifteen, what fits beside a 64-byte key in a 128-byte slot.
/// Merging is quadratic: Gemma 4's words past 7 ids are 3% of its stream, 31% of work.
pub const WIDE_IDS: usize = 15;

/// How a segmenter rewrites one piece before an engine sees it. Must be pure: the
/// cache memoizes under the un-rewritten piece.
pub type PieceRewrite = fn(&[u8], &mut Vec<u8>);

/// One element of the doubly-linked symbol list; `removed` marks a vacated slot.
#[derive(Copy, Clone)]
pub struct Symbol {
    pub id: u32,
    pub prev: isize,
    pub next: isize,
    pub removed: bool,
}

/// A scored thing an engine might do at a position. A min-heap on (priority, pos):
/// lowest priority first, leftmost among ties -- that tie-break reaches the output.
#[derive(Copy, Clone, Eq, PartialEq)]
pub struct Candidate {
    pub priority: u32,
    pub pos: usize,
    pub result: u32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .priority
            .cmp(&self.priority)
            .then(other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Append a cache hit's ids. A hit is usually one (1.10 per piece on Kimi) and
/// `extend_from_slice` of one `u32` calls `memmove`: 17% of Kimi's encode.
#[inline(always)]
fn emit(out: &mut Vec<u32>, ids: &[u32]) {
    match ids {
        [id] => out.push(*id),
        _ => out.extend_from_slice(ids),
    }
}

/// Symbols kept between pieces. Uncapped, a whole-segment call pins one per byte.
const RETAIN_SYMBOLS: usize = 8192;

/// Buffers an engine borrows for one piece. Each user clears its own before use.
#[derive(Default)]
pub struct Scratch {
    pub ids: Vec<u32>,
    pub symbols: Vec<Symbol>,
    pub queue: BinaryHeap<Candidate>,
    /// One bit per byte position, for an engine marking positions not symbols.
    pub marks: BitField,
    /// A second id buffer, for a pass that must not write into the caller's.
    pub out: Vec<u32>,
    normalized: Vec<u8>,
}

impl Scratch {
    /// Empty every buffer, releasing the memory of an unusually large piece.
    pub fn reset(&mut self) {
        if self.symbols.capacity() > RETAIN_SYMBOLS {
            self.symbols = Vec::new();
            self.queue = BinaryHeap::new();
            self.ids = Vec::new();
            self.out = Vec::new();
            self.normalized = Vec::new();
        } else {
            self.symbols.clear();
            self.queue.clear();
            self.ids.clear();
            self.out.clear();
            self.normalized.clear();
        }
    }
}

/// A thread's encoding session, two cache tiers because families disagree on what a
/// piece is: Gemma 4's words overflow the narrow key 6.9% of the time and its ids 11%.
pub struct Workspace {
    narrow: PieceCache<2, NARROW_IDS>,
    wide: Option<PieceCache<WIDE_KEY, WIDE_IDS>>,
    /// Last bound, so the tag registry's lock is taken once per vocabulary.
    bound: Option<Vocab>,
    scratch: Scratch,
    /// Cut buffers, apart from [`Scratch`] so they survive each sub-piece's call.
    cut: CutScratch,
    /// Length above which [`row_spans`](Engine::row_spans) runs before the merges.
    cut_above: usize,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::new());
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

impl Workspace {
    #[must_use]
    pub fn new() -> Self {
        Self {
            narrow: PieceCache::new(Host::get(), NARROW_SHARE),
            wide: None,
            bound: None,
            scratch: Scratch::default(),
            cut: CutScratch::default(),
            cut_above: CUT_ABOVE,
        }
    }

    /// Move the cut length, so a benchmark can drive both arms in one process.
    /// `usize::MAX` turns cutting off; production uses [`CUT_ABOVE`].
    #[doc(hidden)]
    pub fn set_cut_above(&mut self, bytes: usize) {
        self.cut_above = bytes;
    }

    /// Run `f` with this thread's workspace.
    ///
    /// # Panics
    ///
    /// On re-entry: an engine below here uses the handle it was passed.
    pub fn with<R>(f: impl FnOnce(&mut Workspace) -> R) -> R {
        WORKSPACE.with_borrow_mut(f)
    }

    /// The cache identity for `fingerprint`, memoized for one-per-thread.
    pub fn bind(&mut self, fingerprint: u64) -> Vocab {
        match self.bound {
            Some(vocab) if vocab.fingerprint() == fingerprint => vocab,
            _ => {
                let vocab = Vocab::of(fingerprint);
                self.bound = Some(vocab);
                vocab
            }
        }
    }

    #[inline]
    pub fn scratch(&mut self) -> &mut Scratch {
        &mut self.scratch
    }

    /// Encode one piece through the cache: probe, run `engine` on a miss, keep
    /// what it said. A hit is verified exactly, so the memo changes nothing.
    #[inline]
    pub fn encode_piece<E: Engine + ?Sized>(
        &mut self,
        engine: &E,
        vocab: Vocab,
        piece: &[u8],
        out: &mut Vec<u32>,
    ) {
        self.encode_piece_inner(engine, vocab, piece, out, None);
    }

    /// [`encode_piece`](Self::encode_piece) for un-normalized text: memoized as the
    /// text holds it, with the pure `rewrite` converting.
    #[inline]
    pub fn encode_piece_rewritten<E: Engine + ?Sized>(
        &mut self,
        engine: &E,
        vocab: Vocab,
        piece: &[u8],
        out: &mut Vec<u32>,
        rewrite: PieceRewrite,
    ) {
        self.encode_piece_inner(engine, vocab, piece, out, Some(rewrite));
    }

    /// Count one piece after applying the segmenter's deferred rewrite.
    #[inline]
    pub fn count_piece_rewritten<E: Engine + ?Sized>(
        &mut self,
        engine: &E,
        piece: &[u8],
        rewrite: PieceRewrite,
    ) -> usize {
        self.with_piece_rewrite(piece, rewrite, |piece, workspace| {
            engine.count_pretoken(piece, workspace)
        })
    }

    /// Count one rewritten piece, stopping when it exceeds `limit`.
    #[inline]
    pub fn count_piece_till_limit_rewritten<E: Engine + ?Sized>(
        &mut self,
        engine: &E,
        piece: &[u8],
        limit: usize,
        rewrite: PieceRewrite,
    ) -> Option<usize> {
        self.with_piece_rewrite(piece, rewrite, |piece, workspace| {
            engine.count_pretoken_till_limit(piece, limit, workspace)
        })
    }

    fn with_piece_rewrite<R>(
        &mut self,
        piece: &[u8],
        rewrite: PieceRewrite,
        apply: impl FnOnce(&[u8], &mut Self) -> R,
    ) -> R {
        let mut buf = std::mem::take(&mut self.scratch.normalized);
        buf.clear();
        rewrite(piece, &mut buf);
        let result = apply(&buf, self);
        self.scratch.normalized = buf;
        result
    }

    /// Both encode entry points; `rewrite` is constant at every call site.
    #[inline(always)]
    fn encode_piece_inner<E: Engine + ?Sized>(
        &mut self,
        engine: &E,
        vocab: Vocab,
        piece: &[u8],
        out: &mut Vec<u32>,
        rewrite: Option<PieceRewrite>,
    ) {
        // Ahead of the cache, which also memoizes the sub-pieces a cut makes: those
        // merge, so the same bytes can mean two encodings.
        if rewrite.is_none()
            && let Some(id) = engine.whole_piece(piece)
        {
            out.push(id);
            return;
        }
        self.encode_piece_at(engine, vocab, piece, out, rewrite, true);
    }

    /// [`encode_piece_inner`](Self::encode_piece_inner), told whether this piece may
    /// still be cut. A sub-piece may not: the cut set is exact, so a re-run finds
    /// nothing and costs a walk.
    #[inline(always)]
    fn encode_piece_at<E: Engine + ?Sized>(
        &mut self,
        engine: &E,
        vocab: Vocab,
        piece: &[u8],
        out: &mut Vec<u32>,
        rewrite: Option<PieceRewrite>,
        cuttable: bool,
    ) {
        let seed = vocab.fingerprint();
        let narrow_key = Key::<2>::of(piece);
        if let Some(key) = &narrow_key
            && let Some(ids) = self.narrow.get(key.hash(seed), key, vocab)
        {
            emit(out, ids);
            return;
        }
        // The second tier holds what the first cannot; a piece hits in exactly one.
        let wide_key = Key::<WIDE_KEY>::of(piece);
        if let (Some(key), Some(wide)) = (&wide_key, self.wide.as_ref())
            && let Some(ids) = wide.get(key.hash(seed), key, vocab)
        {
            emit(out, ids);
            return;
        }

        let start = out.len();
        match rewrite {
            None if cuttable && piece.len() > self.cut_above => {
                self.encode_cut(engine, vocab, piece, out);
            }
            None => engine.encode_piece(piece, self, out),
            // A rewritten piece is never cut, so it is always a whole pre-token.
            Some(rewrite) => {
                self.with_piece_rewrite(piece, rewrite, |piece, workspace| {
                    engine.encode_pretoken(piece, workspace, out);
                });
            }
        }
        let ids = &out[start..];
        if let Some(key) = &narrow_key
            && ids.len() <= NARROW_IDS
        {
            self.narrow.insert(key.hash(seed), key, vocab, ids);
            return;
        }
        let Some(key) = &wide_key else {
            // Longer than any key, under one piece in 1000: Han, or an uncut segment.
            return;
        };
        let wide = self
            .wide
            .get_or_insert_with(|| PieceCache::new(Host::get(), WIDE_SHARE));
        wide.insert(key.hash(seed), key, vocab, ids);
    }

    /// Encode a long piece by cutting it where the vocabulary proves no merge
    /// reaches, sending each sub-piece back through the cache. A sub-piece is
    /// usually a word, which the cache holds; the piece it came from often cannot.
    fn encode_cut<E: Engine + ?Sized>(
        &mut self,
        engine: &E,
        vocab: Vocab,
        piece: &[u8],
        out: &mut Vec<u32>,
    ) {
        let Some(spans) = engine.row_spans() else {
            engine.encode_piece(piece, self, out);
            return;
        };
        // Taken out and put back so each sub-piece's engine call still receives the
        // whole workspace; the cut buffers are not scratch an engine resets.
        let mut cut = std::mem::take(&mut self.cut);
        spans.cuts_into(piece, &mut cut);
        if cut.cuts.is_empty() {
            cut.reset();
            self.cut = cut;
            engine.encode_piece(piece, self, out);
            return;
        }
        let mut at = 0usize;
        for &to in &cut.cuts {
            let to = to as usize;
            self.encode_piece_at(engine, vocab, &piece[at..to], out, None, false);
            at = to;
        }
        self.encode_piece_at(engine, vocab, &piece[at..], out, None, false);
        cut.reset();
        self.cut = cut;
    }

    /// Forget every memoized piece, for a caller trading throughput for memory.
    pub fn clear_cache(&mut self) {
        self.narrow.clear();
        if let Some(wide) = &mut self.wide {
            wide.clear();
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn narrow_cache(&self) -> &PieceCache<2, NARROW_IDS> {
        &self.narrow
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_the_same_fingerprint_twice_gives_one_tag() {
        let mut ws = Workspace::new();
        let first = ws.bind(0x1234_5678);
        let again = ws.bind(0x1234_5678);
        let other = ws.bind(0x8765_4321);
        assert_eq!(first, again);
        assert_ne!(first, other);
        assert_eq!(ws.bind(0x1234_5678), first);
    }

    #[test]
    fn the_scratch_releases_an_outsized_pass() {
        let mut scratch = Scratch::default();
        scratch.symbols.reserve(RETAIN_SYMBOLS * 2);
        scratch.reset();
        assert_eq!(scratch.symbols.capacity(), 0);

        scratch.symbols.reserve(16);
        let kept = scratch.symbols.capacity();
        scratch.reset();
        assert_eq!(scratch.symbols.capacity(), kept);
    }

    #[test]
    fn the_queue_pops_lowest_priority_leftmost_first() {
        let mut queue = BinaryHeap::new();
        for (priority, pos) in [(5u32, 0usize), (1, 7), (1, 2), (9, 1)] {
            queue.push(Candidate {
                priority,
                pos,
                result: pos as u32,
            });
        }
        let order: Vec<(u32, usize)> = std::iter::from_fn(|| queue.pop())
            .map(|c| (c.priority, c.pos))
            .collect();
        assert_eq!(order, vec![(1, 2), (1, 7), (5, 0), (9, 1)]);
    }
}
