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
//! CPU argmax over a batch of logits rows.
//!
//! Written once over [`Logit`] so `f32`, bf16 and fp16 cannot judge a row
//! differently. On the per-token critical path; `tests/argmax_bench.rs` guards
//! the shapes.

use engine_core::{SampledToken, ready_batch::SequenceInfo};
use smallvec::SmallVec;

/// Whole-row reductions, not element accessors: a generic per-element loop gives
/// up the bf16 vector widening and the 16-bit index compare.
pub(crate) trait Logit: Copy {
    fn score(self) -> f32;

    fn is_nan(self) -> bool;

    /// Ignores `NaN`, as `f32::max` does.
    fn max_score(row: &[Self]) -> f32;

    /// A pass of its own: accumulating beside the maximum de-vectorizes it (5x).
    fn any_nan(row: &[Self]) -> bool;

    /// `score` must be a finite value [`max_score`](Self::max_score) returned
    /// for this row.
    fn index_of(row: &[Self], score: f32) -> Option<usize>;
}

impl Logit for f32 {
    #[inline]
    fn score(self) -> f32 {
        self
    }

    #[inline]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }

    #[inline]
    fn max_score(row: &[Self]) -> f32 {
        row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }

    #[inline]
    fn any_nan(row: &[Self]) -> bool {
        row.iter()
            .fold(0_u32, |m, &v| m.max(v.to_bits() & 0x7fff_ffff))
            > 0x7f80_0000
    }

    #[inline]
    #[allow(clippy::float_cmp)] // `score` is an element of `row`.
    fn index_of(row: &[Self], score: f32) -> Option<usize> {
        row.iter().position(|&v| v == score)
    }
}

/// A bf16 logit as its bit pattern, which is how the host copy arrives.
impl Logit for u16 {
    #[inline]
    fn score(self) -> f32 {
        f32::from_bits(u32::from(self) << 16)
    }

    #[inline]
    fn is_nan(self) -> bool {
        self & 0x7fff > 0x7f80
    }

    #[inline]
    fn max_score(row: &[Self]) -> f32 {
        row.iter()
            .fold(f32::NEG_INFINITY, |m, &b| m.max(Self::score(b)))
    }

    #[inline]
    fn any_nan(row: &[Self]) -> bool {
        row.iter().fold(0_u16, |m, &b| m.max(b & 0x7fff)) > 0x7f80
    }

    #[inline]
    fn index_of(row: &[Self], score: f32) -> Option<usize> {
        // Injective on non-`NaN`: convert once, compare 16 bits per element.
        let target = (score.to_bits() >> 16) as u16;
        row.iter().position(|&b| b == target)
    }
}

/// An IEEE `float16` logit as its bit pattern, which is how the host copy
/// arrives. Decoded as half, never as the bf16 the same bits spell: the two
/// formats agree only on the ordering of finite values, and f16's infinity
/// and NaN — which end a row read as halves — spell large finite numbers in
/// bf16 (or, for the highest patterns, its infinities and NaNs), so a row
/// read one way can hold no answer the other picks a token from.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct Float16Bits(pub u16);

impl Float16Bits {
    /// The value as `f32`, widened branch-free so the argmax scan vectorizes
    /// like the bf16 path: Rust has no `f16` primitive, and a field-by-field
    /// decode (exponent branches, `powi`) does not vectorize.
    ///
    /// The shift puts the half's exponent in the low bits of the f32
    /// exponent, so one multiply by 2^112 rebases it; a subnormal half
    /// widens to an f32 subnormal that the same multiply renormalizes
    /// exactly, and a zero stays zero. The all-ones exponent (infinity and
    /// NaN) is selected into the f32 exponent afterwards, keeping the
    /// fraction — and so NaN-ness — and the sign.
    ///
    /// A subnormal half takes the processor's slow subnormal-multiply path,
    /// which real logits never hit: an `lm_head` row holds magnitudes around
    /// 1, not below 2^-14.
    #[inline]
    fn decode(self) -> f32 {
        /// 2^112: the bias the widened exponent is short of.
        const REBASE: f32 = f32::from_bits(0x7780_0000);
        let bits = u32::from(self.0);
        let sign = (bits & 0x8000) << 16;
        let widened = f32::from_bits(sign | ((bits & 0x7fff) << 13));
        let scaled = widened * REBASE;
        let inf_or_nan = u32::from((self.0 & 0x7c00) == 0x7c00) * 0x7f80_0000;
        f32::from_bits(f32::to_bits(scaled) | inf_or_nan)
    }
}

impl Logit for Float16Bits {
    #[inline]
    fn score(self) -> f32 {
        self.decode()
    }

    #[inline]
    fn is_nan(self) -> bool {
        self.0 & 0x7fff > 0x7c00
    }

    #[inline]
    fn max_score(row: &[Self]) -> f32 {
        // A monotone key: the sign bit orders the halves and a negative's
        // magnitude inverts, so the fold is over u16 and only the winner is
        // decoded. NaN keys decode to non-finite values, which `argmax_row`
        // rejects beside `any_nan`.
        let mut best = 0_u16;
        for &b in row {
            let key = if b.0 & 0x8000 == 0 {
                b.0 | 0x8000
            } else {
                !b.0
            };
            best = best.max(key);
        }
        let bits = if best & 0x8000 == 0 {
            !best
        } else {
            best & 0x7fff
        };
        Self(bits).decode()
    }

    #[inline]
    fn any_nan(row: &[Self]) -> bool {
        row.iter().fold(0_u16, |m, &b| m.max(b.0 & 0x7fff)) > 0x7c00
    }

    #[inline]
    #[allow(clippy::float_cmp)] // `score` is an element of `row`.
    fn index_of(row: &[Self], score: f32) -> Option<usize> {
        // A normal score re-encodes to its own half's bits exactly, so the
        // scan compares 16-bit patterns and widens like the bf16 impl.
        // Zero, subnormal and NaN scores keep the decoded compare: a zero's
        // sign is not its ordering, and a NaN's payload need not survive a
        // re-encode.
        if let Some(target) = encode_normal(score) {
            return row.iter().position(|&b| b.0 == target);
        }
        row.iter().position(|&b| Self::score(b) == score)
    }
}

/// The f16 bit pattern of a normal `value`, or `None` for zero, subnormal,
/// infinity and NaN. Exact for every value a half widens to: the low 13 f32
/// mantissa bits of a widened half are zero.
#[inline]
fn encode_normal(value: f32) -> Option<u16> {
    let bits = value.to_bits();
    let exp = (bits >> 23) & 0xff;
    // A normal half's f32 exponent field: 1..=30 rebased by 112.
    if !(113..=142).contains(&exp) || bits & 0x1fff != 0 {
        return None;
    }
    let exponent = u16::try_from(exp - 112).expect("the range check bounds it");
    Some(((bits >> 16) & 0x8000) as u16 | exponent << 10 | ((bits >> 13) & 0x3ff) as u16)
}

/// Unconstrained rows, where a per-element mask test would go scalar.
#[inline]
fn argmax_row<T: Logit>(row: &[T]) -> SampledToken {
    let best = T::max_score(row);
    if T::any_nan(row) || !best.is_finite() {
        return SampledToken::unusable();
    }
    T::index_of(row, best).map_or_else(SampledToken::unusable, SampledToken::from_index)
}

/// `mask` is the packed allowlist bitmask (LSB-first u32 words: set bit =
/// allowed, so token `tok` is bit `tok & 31` of word `tok >> 5`).
///
/// Scanned a word at a time, so an all-zero word skips 32 logits unread. A token
/// past the mask is never visited: the fail-closed rule, and why `NaN` is judged
/// over allowed candidates only.
///
/// `inline(never)` is load-bearing: inlined beside [`argmax_row`] it stops the
/// vectorizer widening that scan's bf16 max pass (1.7 -> 2.5 ms/step).
#[inline(never)]
fn argmax_row_masked<T: Logit>(row: &[T], mask: &[u32]) -> SampledToken {
    let mut best = f32::NEG_INFINITY;
    let mut best_idx: usize = 0;
    let mut saw_nan = false;
    for (w, &word) in mask.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let start = w * 32;
        if start >= row.len() {
            break;
        }
        let chunk = &row[start..(start + 32).min(row.len())];
        let allowed_at = |k: usize| (word >> k) & 1 == 1;
        // Hoisted out of a full word, an all-allowed mask costs what none does.
        let (chunk_max, chunk_nan) = if word == u32::MAX {
            chunk.iter().fold((f32::NEG_INFINITY, false), |(m, n), &v| {
                (m.max(v.score()), n | v.is_nan())
            })
        } else {
            chunk
                .iter()
                .enumerate()
                .fold((f32::NEG_INFINITY, false), |(m, n), (k, &v)| {
                    if allowed_at(k) {
                        (m.max(v.score()), n | v.is_nan())
                    } else {
                        (m, n)
                    }
                })
        };
        saw_nan |= chunk_nan;
        if chunk_max > best {
            best = chunk_max;
            // Not `T::index_of`: an earlier disallowed element can equal
            // `chunk_max`, and matching it would pick a forbidden token.
            #[allow(clippy::float_cmp)]
            let within = chunk
                .iter()
                .enumerate()
                .position(|(k, &v)| allowed_at(k) && v.score() == chunk_max)
                .expect("chunk_max came from an allowed element of this chunk");
            best_idx = start + within;
        }
    }
    if saw_nan || !best.is_finite() {
        return SampledToken::unusable();
    }
    SampledToken::from_index(best_idx)
}

/// Per-row argmax over `output_count` rows of `vocab_size` logits, under each
/// sequence's packed token mask when it has one. Only the first
/// `sampleable_vocab` entries of a row are candidates: `lm_head` rows past the
/// tokenizer's id range are alignment padding, and a checkpoint need not push
/// them to `-inf` (Qwen3.8-27B ships live values there), so an unbounded scan
/// can emit an id the tokenizer cannot decode. `-inf` within the bound is not
/// corruption; it is how a model retires a real entry.
///
/// A row is [`SampledToken::unusable`] when it holds no answer: a `NaN` the mask
/// allows, a mask allowing nothing, or a buffer too short to reach it. A `NaN`
/// in the padding tail is never visited, like one outside the mask.
pub(crate) fn argmax_rows_masked<T: Logit>(
    logits: &[T],
    vocab_size: usize,
    sampleable_vocab: usize,
    output_count: usize,
    seqs: &[SequenceInfo],
) -> SmallVec<[SampledToken; 32]> {
    let bound = sampleable_vocab.min(vocab_size);
    let num_rows = logits.len() / vocab_size;
    let scan_count = output_count.min(num_rows);
    let mut out: SmallVec<[SampledToken; 32]> =
        SmallVec::from_elem(SampledToken::unusable(), output_count);
    for (i, slot) in out.iter_mut().take(scan_count).enumerate() {
        let row = &logits[i * vocab_size..i * vocab_size + bound];
        *slot = match seqs.get(i).and_then(|s| s.token_mask.as_deref()) {
            Some(mask) => argmax_row_masked(row, mask),
            None => argmax_row(row),
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A native bf16 `NaN`, not one widened from `f32`.
    const NAN_BF16: u16 = (f32::NAN.to_bits() >> 16) as u16;

    fn ids<T: Logit>(
        logits: &[T],
        vocab_size: usize,
        output_count: usize,
        seqs: &[SequenceInfo],
    ) -> Vec<Option<i64>> {
        argmax_rows_masked(logits, vocab_size, vocab_size, output_count, seqs)
            .iter()
            .map(|t| t.get())
            .collect()
    }

    /// Both dtypes, asserting they agree.
    fn both(
        vals: &[f32],
        vocab_size: usize,
        output_count: usize,
        seqs: &[SequenceInfo],
    ) -> Vec<Option<i64>> {
        both_bounded(vals, vocab_size, vocab_size, output_count, seqs)
    }

    /// [`both`] with a sampleable bound below the row width.
    fn both_bounded(
        vals: &[f32],
        vocab_size: usize,
        sampleable_vocab: usize,
        output_count: usize,
        seqs: &[SequenceInfo],
    ) -> Vec<Option<i64>> {
        let as_f32: Vec<Option<i64>> =
            argmax_rows_masked(vals, vocab_size, sampleable_vocab, output_count, seqs)
                .iter()
                .map(|t| t.get())
                .collect();
        let as_bf16: Vec<Option<i64>> = argmax_rows_masked(
            &bf16_row(vals),
            vocab_size,
            sampleable_vocab,
            output_count,
            seqs,
        )
        .iter()
        .map(|t| t.get())
        .collect();
        assert_eq!(
            as_f32, as_bf16,
            "f32 and bf16 disagreed on {vals:?}; the client must not see a \
             different outcome per weight dtype"
        );
        as_f32
    }

    fn bf16_row(vals: &[f32]) -> Vec<u16> {
        vals.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
    }

    fn masked(mask: &[u32]) -> Vec<SequenceInfo> {
        vec![SequenceInfo {
            token_mask: Some(mask.to_vec()),
            ..Default::default()
        }]
    }

    /// The Qwen3.8-27B repro: `lm_head` has live padding rows past the last
    /// real token id; when one wins the argmax the engine emits an id the
    /// tokenizer cannot decode. The bound must exclude it.
    #[test]
    fn a_padding_row_maximum_is_never_picked() {
        // 8-wide logit rows, ids 0..6 real, 6..8 padding. The padding entry
        // at index 7 holds the row maximum; unbounded argmax leaks it.
        let vals = [0.1_f32, 0.5, 0.3, -1.0, 2.5, 0.0, 1.0, 9.0];
        assert_eq!(both(&vals, 8, 1, &[]), [Some(7)], "unbounded picks padding");
        assert_eq!(both_bounded(&vals, 8, 6, 1, &[]), [Some(4)]);
    }

    /// The no-padding case: a bound equal to the row width changes nothing.
    #[test]
    fn a_full_width_bound_is_the_identity() {
        let vals = [0.1_f32, 0.5, 0.3, -1.0, 2.5, 0.0, 1.0, 9.0];
        assert_eq!(both_bounded(&vals, 8, 8, 1, &[]), [Some(7)]);
        // Larger than the row clamps rather than reading past it.
        assert_eq!(both_bounded(&vals, 8, 100, 1, &[]), [Some(7)]);
    }

    /// The bound applies per row, at each row's own offset.
    #[test]
    fn the_bound_applies_to_every_row() {
        let vals = [
            0.0_f32, 1.0, 2.0, 9.0, //
            8.0, 1.0, 2.0, 9.5, //
        ];
        assert_eq!(both_bounded(&vals, 4, 3, 2, &[]), [Some(2), Some(0)]);
    }

    /// A grammar mask and the sampleable bound compose: even a mask word that
    /// (wrongly) allows a padding id cannot resurrect it.
    #[test]
    fn a_mask_allowing_a_padding_id_still_loses_to_the_bound() {
        let vals = [1.0_f32, 5.0, 0.0, 9.0];
        // Mask allows ids 1 and 3; ids 3.. are padding.
        assert_eq!(both_bounded(&vals, 4, 3, 1, &masked(&[0b1010])), [Some(1)]);
    }

    /// A `NaN` in the padding tail is outside the candidate set, like a `NaN`
    /// outside a grammar mask, so it does not poison the row.
    #[test]
    fn nan_in_the_padding_tail_does_not_fail_the_row() {
        let vals = [1.0_f32, 2.0, 0.5, f32::NAN];
        assert_eq!(both_bounded(&vals, 4, 3, 1, &[]), [Some(1)]);
        assert_eq!(both_bounded(&vals, 4, 4, 1, &[]), [None]);
    }

    #[test]
    fn single_row_picks_the_maximum() {
        assert_eq!(
            both(&[0.1_f32, 0.5, 0.3, -1.0, 2.5, 0.0], 6, 1, &[]),
            [Some(4)]
        );
    }

    #[test]
    fn each_row_is_scanned_independently() {
        let vals = [
            0.0_f32, 1.0, 2.0, 0.5, //
            9.0, 1.0, 2.0, 3.0, //
            -1.0, -2.0, -3.0, 7.5,
        ];
        assert_eq!(both(&vals, 4, 3, &[]), [Some(2), Some(0), Some(3)]);
    }

    #[test]
    fn ties_go_to_the_lowest_index() {
        assert_eq!(both(&[1.0_f32; 4], 4, 1, &[]), [Some(0)]);
    }

    #[test]
    fn row_count_zero_returns_empty() {
        assert!(both(&[1.0_f32, 2.0, 3.0], 3, 0, &[]).is_empty());
    }

    /// C++ `tokens(batchSize)` parity is about length, not padding value.
    #[test]
    fn short_logits_pad_with_unusable_rows() {
        let vals = [0.0_f32, 1.0, 2.0, 5.0, 0.0, 1.0];
        assert_eq!(both(&vals, 3, 4, &[]), [Some(2), Some(0), None, None]);
    }

    /// The largest surviving finite score is not a choice the model made.
    #[test]
    fn any_nan_in_a_row_makes_it_unusable() {
        for vals in [
            vec![f32::NAN, 1.0, 0.5, 9.0],
            vec![1.0, f32::NAN, 0.5, 2.0],
            vec![1.0, 0.5, 2.0, f32::NAN],
            vec![f32::NAN; 4],
        ] {
            assert_eq!(both(&vals, 4, 1, &[]), [None], "row {vals:?}");
        }
        assert_eq!(ids(&[NAN_BF16; 4], 4, 1, &[]), [None]);
    }

    #[test]
    fn a_negative_nan_is_still_unusable() {
        let neg_nan = f32::from_bits(f32::NAN.to_bits() | 0x8000_0000);
        assert!(neg_nan.is_nan() && neg_nan.is_sign_negative());
        assert_eq!(both(&[1.0, neg_nan, 0.5, 2.0], 4, 1, &[]), [None]);
    }

    #[test]
    fn negative_infinity_is_a_legitimate_logit() {
        let vals = [f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 2.0];
        assert_eq!(both(&vals, 4, 1, &[]), [Some(3)]);
    }

    #[test]
    fn bf16_agrees_with_its_own_widening() {
        assert_eq!(
            both(&[0.5_f32, 1.5, -3.0, 4.25, 4.125, 0.0], 6, 1, &[]),
            [Some(3)]
        );
    }

    #[test]
    fn an_all_negative_row_picks_the_largest() {
        assert_eq!(both(&[-100.0_f32, -1.0, -50.0, -2.0], 4, 1, &[]), [Some(1)]);
    }

    #[test]
    fn a_mask_restricts_the_winner() {
        assert_eq!(
            both(&[0.0_f32, 1.0, 2.0, 9.0], 4, 1, &masked(&[0b0110])),
            [Some(2)]
        );
    }

    #[test]
    fn a_mask_allowing_nothing_is_unusable() {
        assert_eq!(both(&[1.0_f32, 2.0, 3.0, 4.0], 4, 1, &masked(&[0])), [None]);
    }

    /// The mask covers tokens 0 and 1; token 3 holds the row maximum.
    #[test]
    fn tokens_past_the_mask_are_disallowed() {
        assert_eq!(
            both(&[1.0_f32, 5.0, 0.0, 9.0], 4, 1, &masked(&[0b0011])),
            [Some(1)]
        );
    }

    /// A suspended grammar gate produces this, on the whole-word path.
    #[test]
    fn an_all_allowed_mask_matches_no_mask() {
        let mut vals: Vec<f32> = (0..64_u16)
            .map(|i| f32::from((i * 37) % 61) * 0.5)
            .collect();
        vals[45] = 99.0;
        assert_eq!(both(&vals, 64, 1, &[]), [Some(45)]);
        assert_eq!(both(&vals, 64, 1, &masked(&[u32::MAX; 2])), [Some(45)]);
    }

    #[test]
    fn nan_outside_the_mask_does_not_fail_the_row() {
        let vals = [1.0_f32, 2.0, f32::NAN, 0.5];
        assert_eq!(both(&vals, 4, 1, &masked(&[0b0011])), [Some(1)]);
        assert_eq!(both(&vals, 4, 1, &masked(&[0b1100])), [None]);
    }

    /// `0x3C00` is f16's `1.0` and bf16's `2^-7`: the same bits, different
    /// values, so the f16 arm must decode the half's own fields.
    #[test]
    fn f16_decodes_ieee_half_not_bf16() {
        assert_eq!(Float16Bits(0x3C00).score(), 1.0);
        assert_eq!(Float16Bits(0x3800).score(), 0.5);
        assert_eq!(Float16Bits(0xC200).score(), -3.0);
        assert_eq!(Float16Bits(0x4440).score(), 4.25);
        assert_eq!(u16::score(0x3C00), 0.007_812_5);
    }

    /// Every one of the 65,536 patterns decodes to its IEEE value, against an
    /// f64 reference computed from the binary16 definition rather than from
    /// the production decode, so a wrong exponent bias or a misread
    /// subnormal cannot pass a table built by the code it checks. Covers
    /// ±0, subnormals, ±inf and every NaN pattern.
    #[test]
    // The f64 reference narrows to f32 exactly: every f16 value is exactly
    // representable in both, so the cast cannot truncate.
    #[allow(clippy::cast_possible_truncation)]
    fn every_f16_bit_pattern_decodes_to_its_ieee_value() {
        for bits in u16::MIN..=u16::MAX {
            let decoded = Float16Bits(bits).score();
            let expected = f64_reference(bits);
            if expected.is_nan() {
                assert!(decoded.is_nan(), "{bits:#06x} is a NaN pattern");
            } else if expected == 0.0 {
                // `==` reads -0.0 as 0.0, so compare the sign bit too.
                assert_eq!(
                    decoded.to_bits(),
                    f32::to_bits(expected as f32),
                    "{bits:#06x} keeps its zero's sign"
                );
            } else {
                assert_eq!(decoded, expected as f32, "{bits:#06x}");
            }
        }
    }

    /// The value of a half as f64, from the IEEE 754 binary16 definition:
    /// exact for every pattern, so the f32 table can be checked against it.
    fn f64_reference(bits: u16) -> f64 {
        let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
        let exp = i32::from((bits >> 10) & 0x1f);
        let frac = f64::from(bits & 0x3ff);
        sign * match exp {
            0 => frac * 2.0f64.powi(-24),
            0x1f if frac == 0.0 => f64::INFINITY,
            0x1f => f64::NAN,
            _ => (1.0 + frac / 1024.0) * 2.0f64.powi(exp - 15),
        }
    }

    /// The key fold orders mixed signs and magnitudes, and a ±0 tie
    /// resolves through the decoded compare to the lowest index.
    #[test]
    fn f16_max_score_orders_mixed_signs_and_zero_ties_go_low() {
        // The row's max sits at index 0: -0 and +0 compare equal, so the
        // decoded compare lands on the first.
        let row = [Float16Bits(0x8000), Float16Bits(0x0000)]; // [-0, +0]
        assert_eq!(ids(&row, 2, 1, &[]), [Some(0)]);
        // Mixed signs: the positive wins, the more negative loses.
        let row = [Float16Bits(0xC000), Float16Bits(0x3C00)]; // [-2.0, 1.0]
        assert_eq!(ids(&row, 2, 1, &[]), [Some(1)]);
        let row = [Float16Bits(0xC400), Float16Bits(0xC000)]; // [-16.0, -2.0]
        assert_eq!(ids(&row, 2, 1, &[]), [Some(1)]);
        let row = [Float16Bits(0x4200), Float16Bits(0xCE00)]; // [3.0, -32.0]
        assert_eq!(ids(&row, 2, 1, &[]), [Some(0)]);
        // The fold's answer is the decoded winner, not a key.
        let row = [Float16Bits(0x8000), Float16Bits(0x0000)];
        assert_eq!(Float16Bits::max_score(&row), 0.0);
    }

    /// The pattern compare finds a normal maximum by its own bits, and a
    /// zero or subnormal maximum keeps the decoded compare: a row of +0 and
    /// -0 picks the first zero either way, and a subnormal beats a negative
    /// normal.
    #[test]
    fn f16_index_of_handles_zero_and_subnormal_maxima() {
        // [+0, -0]: the fold picks one zero; the first element matches
        // either, as +0 and -0 compare equal.
        let row = [Float16Bits(0x0000), Float16Bits(0x8000)];
        let best = Float16Bits::max_score(&row);
        assert_eq!(Float16Bits::index_of(&row, best), Some(0));
        // [0, -2^-24, 2^-24]: the subnormal maximum, by the decoded compare.
        let row = [
            Float16Bits(0x0000),
            Float16Bits(0x8001),
            Float16Bits(0x0001),
        ];
        let best = Float16Bits::max_score(&row);
        assert_eq!(best, 2.0f32.powi(-24));
        assert_eq!(Float16Bits::index_of(&row, best), Some(2));
        // A subnormal beats a negative normal.
        let row = [Float16Bits(0xC000), Float16Bits(0x0001)];
        assert_eq!(
            Float16Bits::index_of(&row, Float16Bits::max_score(&row)),
            Some(1)
        );
        // A normal maximum takes the pattern path and still finds its row.
        let row = [
            Float16Bits(0x3800),
            Float16Bits(0x4000),
            Float16Bits(0x3C00),
        ];
        assert_eq!(
            Float16Bits::index_of(&row, Float16Bits::max_score(&row)),
            Some(1)
        );
    }

    #[test]
    fn f16_agrees_with_its_own_widening() {
        // [0.5, 1.5, -3.0, 4.25] as f16 bit patterns.
        let row = [
            Float16Bits(0x3800),
            Float16Bits(0x3E00),
            Float16Bits(0xC200),
            Float16Bits(0x4440),
        ];
        assert_eq!(ids(&row, 4, 1, &[]), [Some(3)]);
        assert_eq!(ids(&row, 4, 1, &masked(&[0b0110])), [Some(1)]);
    }

    /// f16's infinity and NaN end a row read as halves, and the same bits
    /// spell large finite numbers in bf16, so the two readings of one row
    /// can disagree: read as halves it holds no answer, read as bf16 it
    /// picks the infinity's index. The finite values order the same way in
    /// both, so this is the row that tells them apart.
    #[test]
    fn f16_logits_argmax_differently_from_their_bf16_reading() {
        // [inf, 1.0] as f16 bit patterns.
        let f16 = [Float16Bits(0x7C00), Float16Bits(0x3C00)];
        assert_eq!(ids(&f16, 2, 1, &[]), [None]);
        // The same bits as bf16: 2^121 against 2^-7, a usable token.
        let bf16 = [0x7C00_u16, 0x3C00];
        assert_eq!(ids(&bf16, 2, 1, &[]), [Some(0)]);
        // A NaN reads the same way: no answer as halves, a token as bf16.
        let nan = [Float16Bits(0x7E00), Float16Bits(0x3C00)];
        assert_eq!(ids(&nan, 2, 1, &[]), [None]);
        assert_eq!(ids(&[0x7E00_u16, 0x3C00], 2, 1, &[]), [Some(0)]);
    }
}
