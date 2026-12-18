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
//! Host logit element types for label scoring.
//!
//! Written once over [`Logit`] so `f32`, bf16 and fp16 cannot judge a row
//! differently.

/// Whole-row reductions, not element accessors: a generic per-element loop gives
/// up the bf16 vector widening.
pub(crate) trait Logit: Copy {
    fn score(self) -> f32;

    /// Ignores `NaN`, as `f32::max` does.
    fn max_score(row: &[Self]) -> f32;

    /// A pass of its own: accumulating beside the maximum de-vectorizes it (5x).
    fn any_nan(row: &[Self]) -> bool;
}

impl Logit for f32 {
    #[inline]
    fn score(self) -> f32 {
        self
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
}

/// A bf16 logit as its bit pattern, which is how the host copy arrives.
impl Logit for u16 {
    #[inline]
    fn score(self) -> f32 {
        f32::from_bits(u32::from(self) << 16)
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
    /// The value as `f32`, widened branch-free so the row scan vectorizes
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
    fn max_score(row: &[Self]) -> f32 {
        // A monotone key: the sign bit orders the halves and a negative's
        // magnitude inverts, so the fold is over u16 and only the winner is
        // decoded. NaN keys decode to non-finite values, which label scoring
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
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The key fold orders mixed signs and magnitudes, and its answer is the
    /// decoded winner, not a key.
    #[test]
    fn f16_max_score_orders_mixed_signs() {
        // [-0, +0]: equal, and the winner decodes to zero.
        let row = [Float16Bits(0x8000), Float16Bits(0x0000)];
        assert_eq!(Float16Bits::max_score(&row), 0.0);
        // Mixed signs: the positive wins, the more negative loses.
        let row = [Float16Bits(0xC000), Float16Bits(0x3C00)]; // [-2.0, 1.0]
        assert_eq!(Float16Bits::max_score(&row), 1.0);
        let row = [Float16Bits(0xC400), Float16Bits(0xC000)]; // [-16.0, -2.0]
        assert_eq!(Float16Bits::max_score(&row), -2.0);
        let row = [Float16Bits(0x4200), Float16Bits(0xCE00)]; // [3.0, -32.0]
        assert_eq!(Float16Bits::max_score(&row), 3.0);
        // A subnormal beats a negative normal.
        let row = [Float16Bits(0xC000), Float16Bits(0x0001)];
        assert_eq!(Float16Bits::max_score(&row), 2.0f32.powi(-24));
    }

    /// f16's infinity and NaN end a row read as halves, and the same bits
    /// spell large finite numbers in bf16, so the two readings of one row
    /// can disagree: read as halves it holds no answer, read as bf16 it
    /// holds a finite maximum. The finite values order the same way in
    /// both, so this is the row that tells them apart.
    #[test]
    fn f16_logits_read_differently_from_their_bf16_reading() {
        // [inf, 1.0] as f16 bit patterns.
        let f16 = [Float16Bits(0x7C00), Float16Bits(0x3C00)];
        assert!(!Float16Bits::max_score(&f16).is_finite());
        // The same bits as bf16: 2^121 against 2^-7, a finite maximum.
        let bf16 = [0x7C00_u16, 0x3C00];
        assert!(u16::max_score(&bf16).is_finite());
        // A NaN reads the same way: no answer as halves, none as bf16.
        let nan = [Float16Bits(0x7E00), Float16Bits(0x3C00)];
        assert!(Float16Bits::any_nan(&nan));
        assert!(!u16::any_nan(&[0x7E00_u16, 0x3C00]));
    }

    #[test]
    fn any_nan_sees_either_sign() {
        assert!(f32::any_nan(&[1.0, f32::NAN]));
        assert!(f32::any_nan(&[1.0, -f32::NAN]));
        assert!(!f32::any_nan(&[1.0, f32::NEG_INFINITY]));
        assert!(u16::any_nan(&[0x3F80, 0xFFC0]));
        assert!(!u16::any_nan(&[0x3F80, 0xFF80]));
    }
}
