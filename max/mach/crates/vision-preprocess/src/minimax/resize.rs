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
//! torch's CPU `interpolate(mode="bicubic", antialias=True,
//! align_corners=False)` on float32, bit for bit: the resize MAX's M3 path
//! runs on every image (`preprocessing.py` `resize_chw`, then `clip(rint())`)
//! and every video frame (`resize_batch_chw`, kept in float).
//!
//! A port of `aten/src/ATen/native/cpu/UpSampleKernel.cpp` (torch 2.10)
//! `separable_upsample_generic_Nd_kernel_impl` and the antialiased taps of
//! `HelperInterpCubic`. Exactness rests on three details:
//!
//! - Each output's taps come from the same mixed float32 / float64
//!   arithmetic as torch's `_compute_indices_min_size_weights_aa`: the window
//!   edges and tap offsets subtract in float32 and shift and stretch in
//!   float64.
//! - The Keys polynomial is fused multiply-adds. Each output starts from its
//!   first tap's product and fuses the others in order, as MAX's Mojo
//!   `resize_cubic` does since MAX dropped torch for this path.
//! - The width pass runs first, then the height pass, each skipped when its
//!   size is unchanged, with a float32 intermediate.
//!
//! torch's baseline kernel (`ATEN_CPU_CAPABILITY=default`, no AVX2) fuses
//! nothing and differs in the last bit of most values, which flips about
//! 2e-5 of the rounded uint8 values. The goldens pin the AVX result.
//!
//! The height pass reads a ring of width-resized rows rather than a whole
//! intermediate image, so a resize holds a few rows beyond its input and
//! output.

use image::RgbImage;

const CHANNELS: usize = 3;

/// One axis's taps: output `i` is the weighted sum of `len[i]` inputs from
/// `start[i]` on, with weights `weights[i * stride..][..len[i]]`.
struct AxisTaps {
    start: Vec<usize>,
    len: Vec<usize>,
    weights: Vec<f32>,
    stride: usize,
}

impl AxisTaps {
    /// torch's `_compute_index_ranges_weights` for `input` to `output`
    /// elements: the Keys cubic (`a = -0.5`) stretched by the downscale
    /// factor, taps outside the input dropped and the rest normalized.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "the float32/float64 narrowing and truncating casts are torch's own; \
                  sizes are far below 2^24"
    )]
    fn new(input: usize, output: usize) -> Self {
        let scale = input as f32 / output as f32;
        let downscale = scale >= 1.0;
        let support = if downscale {
            (2.0 * f64::from(scale)) as f32
        } else {
            2.0
        };
        let stride = (support.ceil() * 2.0 + 1.0) as usize;
        let inv_stretch = if downscale {
            (1.0 / f64::from(scale)) as f32
        } else {
            1.0
        };
        let mut taps = Self {
            start: Vec::with_capacity(output),
            len: Vec::with_capacity(output),
            weights: vec![0.0; output * stride],
            stride,
        };
        for (i, weights) in taps.weights.chunks_exact_mut(stride).enumerate() {
            let center = (f64::from(scale) * (i as f64 + 0.5)) as f32;
            // `static_cast<int64_t>` truncates toward zero, as `as` does.
            let first = ((f64::from(center - support) + 0.5) as i64).max(0);
            let end = ((f64::from(center + support) + 0.5) as i64).min(input as i64);
            let len = (end - first).clamp(0, stride as i64) as usize;
            let first = first as usize;
            let mut total = 0.0f32;
            for (k, weight) in weights[..len].iter_mut().enumerate() {
                let offset =
                    (f64::from((first + k) as f32 - center) + 0.5) * f64::from(inv_stretch);
                *weight = keys_cubic(offset as f32);
                total += *weight;
            }
            if total != 0.0 {
                for weight in &mut weights[..len] {
                    *weight /= total;
                }
            }
            taps.start.push(first);
            taps.len.push(len);
        }
        taps
    }

    fn of(&self, i: usize) -> (usize, &[f32]) {
        (
            self.start[i],
            &self.weights[i * self.stride..i * self.stride + self.len[i]],
        )
    }
}

/// torch's `aa_filter` with `a = -0.5`, as GCC contracts it:
/// `((a + 2) x - (a + 3)) x x + 1` inside 1 and
/// `((a x - 5a) x + 8a) x - 4a` inside 2.
#[inline]
fn keys_cubic(x: f32) -> f32 {
    let x = x.abs();
    if x < 1.0 {
        (1.5f32.mul_add(x, -2.5) * x).mul_add(x, 1.0)
    } else if x < 2.0 {
        (-0.5f32).mul_add(x, 2.5).mul_add(x, -4.0).mul_add(x, 2.0)
    } else {
        0.0
    }
}

/// A source element type the resize reads, widened exactly to float32.
pub trait Sample: Copy + Send + Sync {
    /// The value as float32.
    fn to_f32(self) -> f32;
}

impl Sample for u8 {
    #[inline]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

impl Sample for f32 {
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
}

/// Resizes interleaved RGB `src` (`src_w` x `src_h`) to `dst_w` x `dst_h`,
/// calling `emit(y, row)` with each output row of `dst_w * 3` float32 values
/// in order. An unchanged size copies the input through.
fn resize_rows<T: Sample>(
    src: &[T],
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    emit: &mut dyn FnMut(usize, &[f32]),
) {
    assert_eq!(
        src.len(),
        src_w * src_h * CHANNELS,
        "source is not {src_w}x{src_h} RGB"
    );
    assert!(
        src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0,
        "cannot resize {src_w}x{src_h} to {dst_w}x{dst_h}"
    );
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU supports both features, checked just above.
        unsafe { resize_rows_avx2_fma(src, (src_w, src_h), (dst_w, dst_h), emit) };
        return;
    }
    // Elsewhere `mul_add` is still a fused multiply-add: a native
    // instruction on aarch64, else libm's `fmaf`. Slower, same bits.
    resize_rows_generic(src, (src_w, src_h), (dst_w, dst_h), emit);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn resize_rows_avx2_fma<T: Sample>(
    src: &[T],
    src_size: (usize, usize),
    dst_size: (usize, usize),
    emit: &mut dyn FnMut(usize, &[f32]),
) {
    resize_rows_generic(src, src_size, dst_size, emit);
}

#[allow(
    clippy::inline_always,
    reason = "inlined into the AVX2+FMA entry point, so its `mul_add`s compile to FMA \
              instructions instead of libm calls"
)]
#[inline(always)]
fn resize_rows_generic<T: Sample>(
    src: &[T],
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    emit: &mut dyn FnMut(usize, &[f32]),
) {
    let row_in = src_w * CHANNELS;
    let row_out = dst_w * CHANNELS;
    let width_taps = (src_w != dst_w).then(|| AxisTaps::new(src_w, dst_w));
    let width_taps = width_taps.as_ref();

    if src_h == dst_h {
        let mut row = vec![0.0f32; row_out];
        for y in 0..dst_h {
            width_pass(width_taps, &src[y * row_in..(y + 1) * row_in], &mut row);
            emit(y, &row);
        }
        return;
    }

    // Width-resized input rows, input row r in slot r % stride. A window
    // holds at most `stride` consecutive rows, so the row a new one evicts
    // is behind every window still to come.
    let height_taps = AxisTaps::new(src_h, dst_h);
    let slots = height_taps.stride;
    let mut ring = vec![0.0f32; slots * row_out];
    let mut next = 0;
    let mut out = vec![0.0f32; row_out];
    for y in 0..dst_h {
        let (first, weights) = height_taps.of(y);
        let end = first + weights.len();
        for r in next.max(first)..end {
            let slot = (r % slots) * row_out;
            width_pass(
                width_taps,
                &src[r * row_in..(r + 1) * row_in],
                &mut ring[slot..slot + row_out],
            );
        }
        next = next.max(end);
        match weights.split_first() {
            None => out.fill(0.0),
            Some((&w0, rest)) => {
                let slot = (first % slots) * row_out;
                for (o, &s) in out.iter_mut().zip(&ring[slot..slot + row_out]) {
                    *o = s * w0;
                }
                for (k, &w) in rest.iter().enumerate() {
                    let slot = ((first + 1 + k) % slots) * row_out;
                    let row = &ring[slot..slot + row_out];
                    for (o, &s) in out.iter_mut().zip(row) {
                        *o = s.mul_add(w, *o);
                    }
                }
            }
        }
        emit(y, &out);
    }
}

/// One input row through the width taps, or widened unchanged when the
/// width is not resized. A plain function rather than a closure so that it
/// inlines into the FMA-enabled caller.
#[allow(
    clippy::inline_always,
    reason = "inlined into the AVX2+FMA entry point, so its `mul_add`s compile to FMA \
              instructions instead of libm calls"
)]
#[inline(always)]
fn width_pass<T: Sample>(taps: Option<&AxisTaps>, source: &[T], out: &mut [f32]) {
    let Some(taps) = taps else {
        for (o, &s) in out.iter_mut().zip(source) {
            *o = s.to_f32();
        }
        return;
    };
    for (x, px) in out.as_chunks_mut::<CHANNELS>().0.iter_mut().enumerate() {
        let (first, weights) = taps.of(x);
        let Some((&w0, rest)) = weights.split_first() else {
            px.fill(0.0);
            continue;
        };
        let base = first * CHANNELS;
        let mut acc = [0.0f32; CHANNELS];
        for (c, a) in acc.iter_mut().enumerate() {
            *a = source[base + c].to_f32() * w0;
        }
        for (k, &w) in rest.iter().enumerate() {
            let at = base + (k + 1) * CHANNELS;
            for (c, a) in acc.iter_mut().enumerate() {
                *a = source[at + c].to_f32().mul_add(w, *a);
            }
        }
        px.copy_from_slice(&acc);
    }
}

/// `np.clip(np.rint(v), 0, 255)` on one resized value.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to [0, 255] first"
)]
pub(super) fn to_u8_like_rint(value: f32) -> u8 {
    value.round_ties_even().clamp(0.0, 255.0) as u8
}

/// MAX's image resize, `resize_chw` with `round_to_uint8=True`: torch's
/// antialiased bicubic in float32, then each value rounded half to even and
/// clipped to uint8.
#[must_use]
pub fn resize_rgb_u8(img: &RgbImage, width: u32, height: u32) -> RgbImage {
    let (dst_w, dst_h) = (width as usize, height as usize);
    let mut out = vec![0u8; dst_w * dst_h * CHANNELS];
    resize_rows(
        img.as_raw(),
        (img.width() as usize, img.height() as usize),
        (dst_w, dst_h),
        &mut |y, row| {
            let dst = &mut out[y * row.len()..(y + 1) * row.len()];
            for (d, &v) in dst.iter_mut().zip(row) {
                *d = to_u8_like_rint(v);
            }
        },
    );
    RgbImage::from_raw(width, height, out).expect("the buffer is width x height RGB")
}

/// MAX's video-frame resize, `resize_batch_chw` with
/// `round_to_uint8=False`: torch's antialiased bicubic in float32, kept in
/// float. `src` is interleaved RGB, uint8 or float32 in `[0, 255]`, and so
/// is the result (`width * height * 3` values, row-major HWC), the layout
/// differing from MAX's CHW but not the values.
///
/// # Panics
///
/// If `src` is not `src_width * src_height * 3` values or any side is zero.
#[must_use]
pub fn resize_rgb_f32<T: Sample>(
    src: &[T],
    src_width: u32,
    src_height: u32,
    width: u32,
    height: u32,
) -> Vec<f32> {
    let (dst_w, dst_h) = (width as usize, height as usize);
    let mut out = vec![0.0f32; dst_w * dst_h * CHANNELS];
    resize_rows(
        src,
        (src_width as usize, src_height as usize),
        (dst_w, dst_h),
        &mut |y, row| out[y * row.len()..(y + 1) * row.len()].copy_from_slice(row),
    );
    out
}
