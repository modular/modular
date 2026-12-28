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
//! `PyAV`'s `VideoFrame.to_ndarray(format="rgb24")` for a 4:2:0 frame, bit
//! for bit: the conversion MAX's MiniMax-M3 video path applies to every
//! decoded frame.
//!
//! `PyAV` 17 hands the frame to swscale (`FFmpeg` 8.0), which for
//! yuv420p/yuvj420p to rgb24 at the same size takes its unscaled
//! special-case converter: on x86 `yuv420_rgb24_ssse3`
//! (`libswscale/x86/yuv_2_rgb.asm`), fixed-point with 16-bit coefficients
//! from `ff_yuv2rgb_c_init_tables`, each 2x2 block sharing its chroma
//! sample. Both are ported here. Checked against `PyAV` on random planes at
//! every even size from 2x2 to 1918x64 and for every colorspace and range
//! it converts.
//!
//! The `openh264` crate's own converter rounds differently and moves about a
//! third of the values by 1 or 2.

use crate::PreprocessError;

/// `ff_yuv2rgb_coeffs`: `(crv, cbu, cgu, cgv)` in 16.16 fixed point, by
/// `AVColorSpace` (H.273 `matrix_coefficients`). Entries `PyAV` refuses to
/// convert (3 reserved, 8 `YCgCo`, 10 and up) are `None`.
const COEFFS: [Option<[i64; 4]>; 10] = [
    Some(BT601),
    Some([117_489, 138_438, 13_975, 34_925]), // BT.709
    Some(BT601),                              // unspecified
    None,
    Some([104_448, 132_798, 24_759, 53_109]), // FCC
    Some(BT601),                              // BT.470 B/G
    Some(BT601),                              // SMPTE 170M
    Some([117_579, 136_230, 16_907, 35_559]), // SMPTE 240M
    None,
    Some([110_013, 140_363, 12_277, 42_626]), // BT.2020 NCL
];

const BT601: [i64; 4] = [104_597, 132_201, 25_675, 53_279];

/// The matrix a frame without a colour description converts with
/// (`AVCOL_SPC_UNSPECIFIED`).
pub(crate) const UNSPECIFIED_MATRIX: u16 = 2;

/// One frame's YUV to RGB conversion: the converter's 16-bit coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct YuvToRgb {
    y_coeff: i32,
    y_offset: i32,
    v_to_r: i32,
    u_to_g: i32,
    v_to_g: i32,
    u_to_b: i32,
}

impl YuvToRgb {
    /// The converter for samples in `matrix` (an `AVColorSpace`), full or
    /// limited range: `ff_yuv2rgb_c_init_tables` at swscale's default
    /// brightness, contrast and saturation.
    ///
    /// # Errors
    ///
    /// [`PreprocessError::UnsupportedVideoCodec`] for a matrix swscale does
    /// not convert, which fails MAX's decode too.
    pub(crate) fn new(matrix: u16, full_range: bool) -> Result<Self, PreprocessError> {
        let [mut crv, mut cbu, cgu, cgv] = COEFFS
            .get(usize::from(matrix))
            .copied()
            .flatten()
            .ok_or_else(|| {
                PreprocessError::UnsupportedVideoCodec(format!(
                    "colour matrix {matrix} has no YUV to RGB conversion"
                ))
            })?;
        let (mut cgu, mut cgv) = (-cgu, -cgv);
        let (mut cy, mut oy) = (1i64 << 16, 0i64);
        if full_range {
            // C division truncates toward zero, as Rust's does.
            crv = crv * 224 / 255;
            cbu = cbu * 224 / 255;
            cgu = cgu * 224 / 255;
            cgv = cgv * 224 / 255;
        } else {
            cy = cy * 255 / 219;
            oy = 16 << 16;
        }
        Ok(Self {
            y_coeff: round_to_int16(cy << 13),
            y_offset: round_to_int16(oy << 3),
            v_to_r: round_to_int16(crv << 13),
            u_to_g: round_to_int16(cgu << 13),
            v_to_g: round_to_int16(cgv << 13),
            u_to_b: round_to_int16(cbu << 13),
        })
    }

    /// Converts 4:2:0 planes of a `width` x `height` frame (even sides) to
    /// interleaved RGB.
    ///
    /// # Panics
    ///
    /// If a plane is shorter than its stride and the frame size imply.
    #[cfg(any(test, feature = "hevc"))]
    pub(crate) fn convert(
        &self,
        planes: (&[u8], &[u8], &[u8]),
        strides: (usize, usize, usize),
        (width, height): (usize, usize),
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 3);
        self.append::<3>(planes, strides, (width, height), &mut out);
        out
    }

    /// As `convert`, appending RGBA with an opaque alpha to
    /// `out`, as a `vision_preprocess` graph takes frames.
    pub(crate) fn append_rgba(
        &self,
        planes: (&[u8], &[u8], &[u8]),
        strides: (usize, usize, usize),
        size: (usize, usize),
        out: &mut Vec<u8>,
    ) {
        self.append::<4>(planes, strides, size, out);
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "each channel is clamped to [0, 255] first, as packuswb saturates"
    )]
    #[allow(
        clippy::many_single_char_names,
        reason = "y, u, v and r, g, b are the channels' own names"
    )]
    fn append<const CHANNELS: usize>(
        &self,
        (y_plane, u_plane, v_plane): (&[u8], &[u8], &[u8]),
        (y_stride, u_stride, v_stride): (usize, usize, usize),
        (width, height): (usize, usize),
        out: &mut Vec<u8>,
    ) {
        out.reserve(width * height * CHANNELS);
        for row in 0..height {
            let luma = &y_plane[row * y_stride..row * y_stride + width];
            let u_row = &u_plane[(row / 2) * u_stride..];
            let v_row = &v_plane[(row / 2) * v_stride..];
            for (col, &y) in luma.iter().enumerate() {
                let y = mulhi((i32::from(y) << 3) - self.y_offset, self.y_coeff);
                let u = (i32::from(u_row[col / 2]) << 3) - 1024;
                let v = (i32::from(v_row[col / 2]) << 3) - 1024;
                let r = y + mulhi(v, self.v_to_r);
                let g = y + (mulhi(u, self.u_to_g) + mulhi(v, self.v_to_g));
                let b = y + mulhi(u, self.u_to_b);
                out.extend([r, g, b].map(|c| c.clamp(0, 255) as u8));
                if CHANNELS == 4 {
                    out.push(u8::MAX);
                }
            }
        }
    }
}

/// `pmulhw`: the high half of a 16-bit by 16-bit signed product.
#[inline]
fn mulhi(a: i32, b: i32) -> i32 {
    (a * b) >> 16
}

/// swscale's `roundToInt16`: 16.16 fixed point to a rounded 16-bit value,
/// saturating, with `-0x8000` for anything below `-0x7FFF`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the coefficient inputs are a few 2^29 at most, so the shifted value fits"
)]
fn round_to_int16(f: i64) -> i32 {
    let r = ((f + (1 << 15)) >> 16) as i32;
    if r < -0x7FFF { -0x8000 } else { r.min(0x7FFF) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One pixel through `convert`.
    fn rgb(c: &YuvToRgb, y: u8, u: u8, v: u8) -> [u8; 3] {
        let out = c.convert((&[y; 4], &[u], &[v]), (2, 1, 1), (2, 2));
        [out[0], out[1], out[2]]
    }

    /// swscale's coefficients for the BT.601 limited-range default, as its
    /// init tables compute them.
    #[test]
    fn the_default_coefficients_are_swscales() {
        let c = YuvToRgb::new(UNSPECIFIED_MATRIX, false).unwrap();
        assert_eq!(
            (
                c.y_coeff, c.y_offset, c.v_to_r, c.u_to_g, c.v_to_g, c.u_to_b
            ),
            (9539, 128, 13075, -3209, -6660, 16525)
        );
    }

    /// Values `PyAV` 17.0.1 returned for single-colour yuv420p frames.
    #[test]
    fn matches_pyav_on_recorded_pixels() {
        let c = YuvToRgb::new(UNSPECIFIED_MATRIX, false).unwrap();
        for (yuv, want) in [
            ((16, 128, 128), [0, 0, 0]),
            ((235, 128, 128), [255, 255, 255]),
            ((128, 128, 128), [130, 130, 130]),
            ((100, 128, 128), [97, 97, 97]),
            ((128, 0, 128), [130, 180, 0]),
            ((128, 255, 128), [130, 80, 255]),
            ((128, 128, 0), [0, 234, 130]),
            ((128, 128, 255), [255, 26, 130]),
            ((81, 90, 240), [253, 0, 0]),
        ] {
            assert_eq!(rgb(&c, yuv.0, yuv.1, yuv.2), want, "{yuv:?}");
        }
    }

    /// Each 2x2 block shares one chroma sample; luma is per pixel.
    #[test]
    fn chroma_is_shared_by_each_two_by_two_block() {
        let c = YuvToRgb::new(1, true).unwrap();
        let y: Vec<u8> = (0..16).map(|i| 16 * i).collect();
        let out = c.convert(
            (&y, &[10, 200, 30, 240], &[90, 60, 250, 5]),
            (4, 2, 2),
            (4, 4),
        );
        for row in 0..4 {
            for col in 0..4 {
                let chroma = (row / 2) * 2 + col / 2;
                let want = rgb(
                    &c,
                    y[row * 4 + col],
                    [10, 200, 30, 240][chroma],
                    [90, 60, 250, 5][chroma],
                );
                let at = (row * 4 + col) * 3;
                assert_eq!(out[at..at + 3], want, "pixel {row},{col}");
            }
        }
    }

    #[test]
    fn matrices_pyav_cannot_convert_are_refused() {
        for matrix in [3, 8, 10, 11, 14, 255] {
            assert!(YuvToRgb::new(matrix, false).is_err(), "{matrix}");
        }
        for matrix in [0, 1, 2, 4, 5, 6, 7, 9] {
            assert!(YuvToRgb::new(matrix, true).is_ok(), "{matrix}");
        }
        // Full range drops the luma offset and scale.
        let full = YuvToRgb::new(UNSPECIFIED_MATRIX, true).unwrap();
        assert_eq!((full.y_coeff, full.y_offset), (8192, 0));
    }
}
