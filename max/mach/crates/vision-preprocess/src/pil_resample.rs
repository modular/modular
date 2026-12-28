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
//! Pillow's uint8 convolution resample (`Resample.c`), bit for bit: the
//! filter's float64 weights rounded to fixed point, then a horizontal and a
//! vertical pass, each summing in int32 and rounding to bytes. MAX's
//! processors resize with `Image.resize`, so a family whose reference does
//! resizes here rather than through an approximation of the same filter.

use std::borrow::Cow;

use image::RgbImage;

/// Pillow's fixed-point weight precision for 8-bit images (`Resample.c`
/// `PRECISION_BITS`).
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// The `Image.Resampling` filters this module ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PilFilter {
    /// `BICUBIC`, the `a = -0.5` cubic.
    Bicubic,
    /// `LANCZOS`, the 3-lobe Lanczos window.
    Lanczos,
}

impl PilFilter {
    /// The filter's half-width, in input pixels before any downscale stretch.
    fn support(self) -> f64 {
        match self {
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    /// The filter's weight at `x`, computed as Pillow writes it.
    fn weight(self, x: f64) -> f64 {
        match self {
            Self::Bicubic => {
                const A: f64 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            // `sinc(x) * sinc(x / 3)` on `[-3, 3)`, with `sinc` computed as
            // `sin(pi x) / (pi x)`.
            Self::Lanczos => {
                fn sinc(x: f64) -> f64 {
                    if x == 0.0 {
                        return 1.0;
                    }
                    let x = x * std::f64::consts::PI;
                    x.sin() / x
                }
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// One axis's taps: per output index the first input index and tap count,
/// and the `ksize`-strided fixed-point weights.
struct Taps {
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
    ksize: usize,
}

impl Taps {
    /// The first input index and the weights of output `i`.
    fn of(&self, i: usize) -> (usize, &[i32]) {
        let (first, count) = self.bounds[i];
        (first, &self.weights[i * self.ksize..i * self.ksize + count])
    }
}

/// Pillow's `precompute_coeffs` then `normalize_coeffs_8bpc` for one axis,
/// in its operation order: the double weights normalized to sum to one, then
/// rounded half away from zero to [`PRECISION_BITS`] fractional bits.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "C's (int) truncations, kept; sizes are far below 2^31"
)]
fn taps(filter: PilFilter, in_size: usize, out_size: usize) -> Taps {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let ss = 1.0 / filterscale;
    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = vec![0i32; out_size * ksize];
    let mut kernel = vec![0f64; ksize];
    for (xx, row) in weights.chunks_exact_mut(ksize).enumerate() {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut total = 0.0;
        for (x, k) in kernel[..xmax].iter_mut().enumerate() {
            *k = filter.weight(((x + xmin) as f64 - center + 0.5) * ss);
            total += *k;
        }
        for (w, &k) in row.iter_mut().zip(&kernel[..xmax]) {
            let k = if total == 0.0 { k } else { k / total };
            let scaled = k * f64::from(1u32 << PRECISION_BITS);
            *w = (if k < 0.0 { -0.5 + scaled } else { 0.5 + scaled }) as i32;
        }
        bounds.push((xmin, xmax));
    }
    Taps {
        bounds,
        weights,
        ksize,
    }
}

/// Pillow's `clip8`: the accumulator's integer part, clamped to a byte.
#[allow(clippy::cast_sign_loss, reason = "clamped to 0..=255 first")]
fn clip8(acc: i32) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `Image.resize(size, filter)` on an RGB image: Pillow's two-pass
/// resample, each pass skipped when its axis keeps its size and each rounded
/// to bytes. The horizontal pass runs first, except on an image more than 100
/// times taller than wide whose height shrinks, which `Image.resize` resizes
/// vertically first. An unchanged size returns a copy.
pub(crate) fn resize(img: &RgbImage, width: u32, height: u32, filter: PilFilter) -> RgbImage {
    let (in_w, in_h) = (img.width() as usize, img.height() as usize);
    let (out_w, out_h) = (width as usize, height as usize);
    let src = img.as_raw().as_slice();
    let pixels = if in_h > in_w * 100 && out_h < in_h {
        let shrunk = vertical(src, in_w, in_h, out_h, filter);
        horizontal(&shrunk, in_w, out_h, out_w, filter).into_owned()
    } else {
        let resized = horizontal(src, in_w, in_h, out_w, filter);
        vertical(&resized, out_w, in_h, out_h, filter).into_owned()
    };
    RgbImage::from_raw(width, height, pixels).expect("the buffer is width x height RGB")
}

/// Resamples the rows of `pixels`, `h` rows of `w` RGB pixels, to `out_w`
/// pixels, or borrows them when the width is unchanged.
fn horizontal(pixels: &[u8], w: usize, h: usize, out_w: usize, filter: PilFilter) -> Cow<'_, [u8]> {
    if out_w == w {
        return Cow::Borrowed(pixels);
    }
    let taps = taps(filter, w, out_w);
    let mut out = vec![0u8; h * out_w * 3];
    for (src, dst) in pixels
        .chunks_exact(w * 3)
        .zip(out.chunks_exact_mut(out_w * 3))
    {
        for (xx, px) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (xmin, k) = taps.of(xx);
            let window = &src[xmin * 3..(xmin + k.len()) * 3];
            let mut acc = [1i32 << (PRECISION_BITS - 1); 3];
            for (p, &w) in window.as_chunks::<3>().0.iter().zip(k) {
                for (a, &v) in acc.iter_mut().zip(p) {
                    *a += i32::from(v) * w;
                }
            }
            for (v, a) in px.iter_mut().zip(acc) {
                *v = clip8(a);
            }
        }
    }
    Cow::Owned(out)
}

/// Resamples the columns of `pixels`, `h` rows of `w` RGB pixels, to `out_h`
/// rows, or borrows them when the height is unchanged.
fn vertical(pixels: &[u8], w: usize, h: usize, out_h: usize, filter: PilFilter) -> Cow<'_, [u8]> {
    if out_h == h {
        return Cow::Borrowed(pixels);
    }
    let taps = taps(filter, h, out_h);
    let stride = w * 3;
    let mut out = vec![0u8; out_h * stride];
    // One accumulator per value of a row, so each tap's row is a contiguous
    // multiply-add the compiler vectorizes.
    let mut acc = vec![0i32; stride];
    for (yy, dst) in out.chunks_exact_mut(stride).enumerate() {
        let (ymin, k) = taps.of(yy);
        acc.fill(1 << (PRECISION_BITS - 1));
        for (y, &w) in k.iter().enumerate() {
            let src = &pixels[(ymin + y) * stride..(ymin + y + 1) * stride];
            for (a, &p) in acc.iter_mut().zip(src) {
                *a += i32::from(p) * w;
            }
        }
        for (v, &a) in dst.iter_mut().zip(&acc) {
            *v = clip8(a);
        }
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    /// Pillow's `Image.resize((11, 9), Image.Resampling.BICUBIC)` of a 5x4
    /// hard-edged image, whose first pass overshoots [0, 255]: a resize that
    /// does not clamp between its passes misses 45 of the 99 pixels.
    #[test]
    fn bicubic_matches_pillow_on_a_hard_edged_upscale() {
        #[rustfmt::skip]
        let src: [u8; 20] = [
            0, 255, 0, 255, 128,
            255, 0, 255, 0, 64,
            0, 0, 255, 255, 200,
            30, 255, 255, 0, 0,
        ];
        #[rustfmt::skip]
        let want: [u8; 99] = [
            0, 19, 191, 255, 107, 0, 98, 255, 248, 156, 120,
            32, 59, 170, 221, 114, 29, 108, 215, 199, 135, 109,
            173, 163, 121, 100, 132, 155, 128, 86, 76, 79, 79,
            253, 216, 69, 0, 146, 255, 161, 15, 7, 56, 73,
            143, 117, 19, 0, 139, 255, 216, 135, 121, 137, 142,
            8, 6, 0, 8, 139, 255, 255, 253, 233, 207, 196,
            0, 8, 63, 109, 186, 255, 218, 178, 159, 137, 128,
            5, 50, 153, 228, 242, 255, 156, 45, 29, 25, 24,
            10, 65, 190, 255, 255, 255, 131, 0, 0, 0, 0,
        ];
        let img = RgbImage::from_fn(5, 4, |x, y| {
            let v = src[(y * 5 + x) as usize];
            Rgb([v, v, v])
        });
        let out = resize(&img, 11, 9, PilFilter::Bicubic);
        let got: Vec<u8> = out.pixels().map(|p| p[0]).collect();
        assert_eq!(got, want);
        assert!(out.pixels().all(|p| p[0] == p[1] && p[1] == p[2]));
    }

    /// Pillow 12.3's `Image.resize((5, 4), Image.Resampling.BICUBIC)` of a
    /// 2x203 image, which it resizes vertically first: resizing horizontally
    /// first misses 8 of the 20 pixels.
    #[test]
    fn bicubic_resizes_a_tall_image_vertically_first() {
        #[rustfmt::skip]
        let want: [u8; 20] = [
            119, 119, 119, 119, 119,
            120, 120, 120, 120, 120,
            120, 120, 120, 120, 120,
            119, 119, 120, 120, 120,
        ];
        let img = RgbImage::from_fn(2, 203, |x, y| {
            let v = u8::try_from((x * 7 + y * 13) % 5 * 60).expect("at most 240");
            Rgb([v, v, v])
        });
        let out = resize(&img, 5, 4, PilFilter::Bicubic);
        let got: Vec<u8> = out.pixels().map(|p| p[0]).collect();
        assert_eq!(got, want);
    }
}
