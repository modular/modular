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
//! Where a piece may be cut without changing an id, read out of the
//! vocabulary. A segmenter's boundaries are the cuts a family proves; this
//! proves the rest. Han under a regex with no CJK arm arrives as ninety bytes
//! of one pre-token, quadratic to merge and past any cache key.
//!
//! A cut at `p` cannot move an id when no row occurs spanning `p`: every
//! symbol a merge pass holds is itself a row and a contiguous stretch, so a
//! merge across `p` would spell a row spanning `p`. The sides are then
//! disjoint, neither enabling nor disabling the other's merges, and the ids
//! concatenate -- under any rank order, and for the length-optimal cover too.

use std::fmt;

use aneubeck_daachorse::DoubleArrayAhoCorasick;

/// Byte positions retained between cuts. This matches [`Scratch`]'s
/// 8,192-symbol ceiling: it reuses the measured ~93-byte Han pieces with ample
/// room for ordinary long pieces while limiting these two `u32` buffers to
/// about 64 KiB after a pass.
///
/// [`Scratch`]: crate::workspace::Scratch
const RETAIN_CUT_POSITIONS: usize = 8192;

/// Rows a cut must not fall inside, as the automaton that finds them.
///
/// `Engine::row_spans` hands one out only when rows and pieces are spelled in
/// the same alphabet: not for a vocabulary whose `<0xHH>` rows are literal
/// text, nor for a segmenter that owes its pieces a rewrite.
pub struct RowSpans<'a> {
    rows: &'a DoubleArrayAhoCorasick<u32>,
}

/// Scratch for one call to [`RowSpans::cuts_into`], kept between pieces.
#[derive(Default)]
pub struct CutScratch {
    /// Per byte position, the end of the longest row occurrence starting there.
    reach: Vec<u32>,
    pub cuts: Vec<u32>,
}

impl CutScratch {
    /// Empties both buffers, releasing capacity after an unusually large piece.
    pub(crate) fn reset(&mut self) {
        if self.reach.capacity() > RETAIN_CUT_POSITIONS
            || self.cuts.capacity() > RETAIN_CUT_POSITIONS
        {
            self.reach = Vec::new();
            self.cuts = Vec::new();
        } else {
            self.reach.clear();
            self.cuts.clear();
        }
    }
}

/// Every row of a vocabulary, for an engine not already carrying such a thing.
#[derive(Clone)]
pub struct RowAutomaton(DoubleArrayAhoCorasick<u32>);

impl fmt::Debug for RowAutomaton {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RowAutomaton({} bytes)", self.0.heap_bytes())
    }
}

impl RowAutomaton {
    /// Build from a vocabulary's rows. One-byte rows are left out: they have
    /// no position strictly inside, so they can never block a cut. `None` when
    /// empty, or when `daachorse` refuses the set -- one byte string under two
    /// ids, say, which costs throughput and nothing else.
    #[must_use]
    pub fn build<'a>(rows: impl Iterator<Item = (&'a [u8], u32)>) -> Option<Self> {
        let rows: Vec<(&[u8], u32)> = rows.filter(|(row, _)| row.len() >= 2).collect();
        if rows.is_empty() {
            return None;
        }
        DoubleArrayAhoCorasick::with_values(rows).ok().map(Self)
    }

    /// The bytes a blob carries this in.
    #[must_use]
    pub fn serialize(&self) -> Vec<u8> {
        self.0.serialize()
    }

    /// Rebuild from the bytes [`serialize`](Self::serialize) wrote.
    ///
    /// # Safety
    ///
    /// `bytes` must be this type's own `serialize` output, same `daachorse`.
    #[must_use]
    pub unsafe fn from_serialized(bytes: &[u8]) -> Self {
        // SAFETY: the caller promises the bytes are this automaton's own.
        Self(unsafe { DoubleArrayAhoCorasick::deserialize_unchecked(bytes).0 })
    }

    /// Read as the cut test.
    #[must_use]
    pub fn spans(&self) -> RowSpans<'_> {
        RowSpans::new(&self.0)
    }
}

impl<'a> RowSpans<'a> {
    #[must_use]
    pub(crate) fn new(rows: &'a DoubleArrayAhoCorasick<u32>) -> Self {
        Self { rows }
    }

    /// Fill `scratch.cuts` with every offset of `piece` that no row spans,
    /// ascending, strictly inside, each a character boundary.
    ///
    /// Cutting at all of them at once is as sound as cutting at one, and the
    /// set is exact, so the caller need not recurse.
    pub fn cuts_into(&self, piece: &[u8], scratch: &mut CutScratch) {
        let CutScratch { reach, cuts } = scratch;
        reach.clear();
        reach.resize(piece.len(), 0);
        // Longest row per end position: a shorter one starts later and blocks
        // nothing the longest does not.
        for m in self.rows.find_overlapping_no_suffix_iter(piece) {
            reach[m.start()] = reach[m.start()].max(m.end() as u32);
        }
        cuts.clear();
        let mut far = 0u32;
        // Zipped rather than indexed: two elided bounds checks are a third of
        // this sweep.
        for (p, (&byte, &from_here)) in piece.iter().zip(reach.iter()).enumerate() {
            // `far` is the furthest any occurrence starting before `p` reaches,
            // so a position it has not passed is one no row spans.
            if p > 0 && far <= p as u32 && byte & 0xC0 != 0x80 {
                cuts.push(p as u32);
            }
            far = far.max(from_here);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuts(rows: &[&[u8]], piece: &[u8]) -> Vec<usize> {
        let ac =
            RowAutomaton::build(rows.iter().copied().zip(0u32..)).expect("a non-empty row set");
        let mut scratch = CutScratch::default();
        ac.spans().cuts_into(piece, &mut scratch);
        scratch.cuts.iter().map(|&c| c as usize).collect()
    }

    /// The definition the sweep has to reproduce: a brute-force search.
    fn reference_cuts(rows: &[&[u8]], piece: &[u8]) -> Vec<usize> {
        (1..piece.len())
            .filter(|&p| piece[p] & 0xC0 != 0x80)
            .filter(|&p| {
                !rows.iter().any(|row| {
                    (0..piece.len().saturating_sub(row.len() - 1))
                        .any(|s| s < p && s + row.len() > p && &piece[s..s + row.len()] == *row)
                })
            })
            .collect()
    }

    #[test]
    fn a_position_no_row_reaches_is_a_cut() {
        assert_eq!(cuts(&[b"ab", b"cd"], b"abcd"), vec![2]);
        assert_eq!(cuts(&[b"ab", b"bc", b"cd"], b"abcd"), Vec::<usize>::new());
        assert_eq!(cuts(&[b"xy"], b"abcd"), vec![1, 2, 3]);
    }

    #[test]
    fn a_longer_row_blocks_what_its_suffixes_would_not() {
        assert_eq!(cuts(&[b"abcd", b"cd"], b"abcd"), Vec::<usize>::new());
    }

    #[test]
    fn a_cut_never_lands_inside_a_character() {
        assert_eq!(cuts(&[b"zz"], "\u{4f60}\u{597d}".as_bytes()), vec![3]);
    }

    #[test]
    fn cut_scratch_reuses_normal_buffers_and_releases_oversized_ones() {
        let mut scratch = CutScratch::default();
        scratch.reach.resize(RETAIN_CUT_POSITIONS, 0);
        scratch.cuts.resize(RETAIN_CUT_POSITIONS, 0);
        let retained = (scratch.reach.capacity(), scratch.cuts.capacity());
        scratch.reset();
        assert!(scratch.reach.is_empty());
        assert!(scratch.cuts.is_empty());
        assert_eq!(
            (scratch.reach.capacity(), scratch.cuts.capacity()),
            retained
        );

        scratch.reach.resize(RETAIN_CUT_POSITIONS + 1, 0);
        scratch.cuts.resize(RETAIN_CUT_POSITIONS + 1, 0);
        scratch.reset();
        assert_eq!(scratch.reach.capacity(), 0);
        assert_eq!(scratch.cuts.capacity(), 0);
    }

    #[test]
    fn the_sweep_matches_a_brute_force_search() {
        let rows: &[&[u8]] = &[
            b"ab",
            b"abc",
            b"bc",
            b"cab",
            b"cc",
            b"abcabc",
            "\u{4f60}\u{597d}".as_bytes(),
            "\u{597d}a".as_bytes(),
        ];
        let alphabet = ["a", "b", "c", "\u{4f60}", "\u{597d}", "\u{1f600}"];
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..5_000 {
            let mut text = String::new();
            for _ in 0..1 + next() % 12 {
                text.push_str(alphabet[(next() % alphabet.len() as u64) as usize]);
            }
            assert_eq!(
                cuts(rows, text.as_bytes()),
                reference_cuts(rows, text.as_bytes()),
                "cuts of {text:?}"
            );
        }
    }
}
