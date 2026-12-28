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
//! `MiniMax-H3` fl2va keyframes: the target-canvas step, then the Qwen3-VL
//! image processor inputs of the `h3_vision_encoder` graph.
//!
//! The canvas step ports `SGLang`'s `minimax_h3/canvas.py`
//! (`minimax_h3_prepared_keyframes`): EXIF transpose, `convert("RGB")`, then
//! for the first keyframe a LANCZOS stretch onto the canvas and for any later
//! one an aspect-preserving LANCZOS cover-crop (upscaling allowed). An image
//! that already is the canvas passes through. The same canvases feed the
//! keyframe VAE encode, so they are returned alongside the vision inputs.
//!
//! The processor half is the crate's `QwenPreprocessor` bound to the `qwen3_5`
//! profile, whose geometry (patch 16, merge 2, area budget) is the H3
//! checkpoint's `preprocessor_config.json`; the constructor checks that.
//! Every legal canvas is a multiple of 32, so `smart_resize` is the identity
//! and no resample runs. A canvas for which it is not is refused: the
//! reference resizes there with torchvision's bicubic, which is not ported.

use std::io::Cursor;

use image::{ImageDecoder, ImageReader, RgbImage, imageops};
use multimodal::ResizeStrategy;

use crate::{
    MAX_IMAGE_PIXELS, PreprocessConfig, PreprocessError, QwenVisionInputs,
    pil_resample::{self, PilFilter},
    qwen::QwenPreprocessor,
};

/// The profile whose image geometry the H3 checkpoint shares.
pub const PROFILE: &str = "qwen3_5";

/// The bundle manifest's `image_preprocess.profile` value that selects
/// [`H3ImagePreprocessor`].
pub const NAME: &str = "minimax_h3";

/// One request's prepared keyframes.
pub struct H3Keyframes {
    /// The target canvases, in keyframe order; the VAE encode reads these.
    pub canvases: Vec<RgbImage>,
    /// The `h3_vision_encoder` graph inputs over all keyframes.
    pub vision: QwenVisionInputs,
}

/// The H3 keyframe preprocessor, bound to the checkpoint's processor config.
pub struct H3ImagePreprocessor {
    qwen: QwenPreprocessor,
    patch_size: u32,
}

impl H3ImagePreprocessor {
    /// Binds to the checkpoint's `preprocessor_config.json` (`cfg`, plus its
    /// `size.shortest_edge` / `size.longest_edge` pixel budget) and the
    /// vision config's `num_position_embeddings` and `temporal_patch_size`.
    ///
    /// # Errors
    ///
    /// [`PreprocessError::Config`] when the budget or geometry differs from
    /// the `qwen3_5` profile's, or for any reason `QwenPreprocessor::new`
    /// refuses.
    pub fn new(
        cfg: PreprocessConfig,
        min_pixels: u64,
        max_pixels: u64,
        num_position_embeddings: u32,
        temporal_patch_size: u32,
    ) -> Result<Self, PreprocessError> {
        let profile = multimodal::profile(PROFILE)
            .ok_or_else(|| PreprocessError::Config(format!("no {PROFILE} profile")))?;
        let tower = profile.vision();
        match tower.strategy {
            ResizeStrategy::SmartResize {
                min_pixels: lo,
                max_pixels: hi,
                ..
            } if lo == min_pixels && hi == max_pixels => {}
            other => {
                return Err(PreprocessError::Config(format!(
                    "H3 pixel budget [{min_pixels}, {max_pixels}] is not the {PROFILE} \
                     profile's {other:?}"
                )));
            }
        }
        let qwen =
            QwenPreprocessor::new(profile, cfg, num_position_embeddings, temporal_patch_size)?;
        Ok(Self {
            qwen,
            patch_size: tower.patch_size,
        })
    }

    /// Prepares the keyframes of one request (encoded bytes, keyframe order)
    /// onto a `width` x `height` canvas and packs the vision inputs.
    ///
    /// # Errors
    ///
    /// Any canvas decoding or resize error, [`PreprocessError::Layout`] for a
    /// canvas that `smart_resize` would change, and the `QwenPreprocessor`
    /// errors.
    pub fn prepare(
        &self,
        keyframes: &[&[u8]],
        width: u32,
        height: u32,
    ) -> Result<H3Keyframes, PreprocessError> {
        let mut canvases = Vec::with_capacity(keyframes.len());
        let mut images = Vec::with_capacity(keyframes.len());
        for (ordinal, bytes) in keyframes.iter().enumerate() {
            let canvas = keyframe_canvas(bytes, ordinal, width, height)?;
            let image = self.qwen.preprocess_rgb(canvas.clone())?;
            if image.grid_w * self.patch_size != width || image.grid_h * self.patch_size != height {
                return Err(PreprocessError::Layout(format!(
                    "canvas {width}x{height} is not a smart_resize fixed point (grid {}x{}); \
                     the reference's torchvision resize is not ported",
                    image.grid_w, image.grid_h,
                )));
            }
            canvases.push(canvas);
            images.push(image);
        }
        Ok(H3Keyframes {
            canvases,
            vision: self.qwen.pack(&images)?,
        })
    }
}

/// One keyframe on the `width` x `height` canvas, as `SGLang` prepares it:
/// keyframe `ordinal` 0 is stretched, later ones are cover-cropped.
///
/// # Errors
///
/// [`PreprocessError::TooLarge`] past [`MAX_IMAGE_PIXELS`],
/// [`PreprocessError::UnsupportedFormat`] / [`PreprocessError::Decode`] for
/// bytes that do not decode, and [`PreprocessError::Decode`] for a 16-bit
/// PNG, whose Pillow mode conversion this path does not port.
fn keyframe_canvas(
    bytes: &[u8],
    ordinal: usize,
    width: u32,
    height: u32,
) -> Result<RgbImage, PreprocessError> {
    if width == 0 || height == 0 {
        return Err(PreprocessError::Layout(
            "canvas dimensions must be non-zero".to_owned(),
        ));
    }
    if u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "canvas {width}x{height} is over the {MAX_IMAGE_PIXELS}-pixel limit"
        )));
    }
    let (w, h) = multimodal::image_dimensions(bytes).map_err(|e| match e {
        multimodal::DecodeError::Unsupported => PreprocessError::UnsupportedFormat,
        other => PreprocessError::Decode(other.to_string()),
    })?;
    if u64::from(w) * u64::from(h) > MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "{w}x{h} is over the {MAX_IMAGE_PIXELS}-pixel limit"
        )));
    }
    if crate::is_16_bit_png(bytes) {
        return Err(PreprocessError::Decode(
            "16-bit PNG keyframes are not supported".to_owned(),
        ));
    }
    let orientation = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| PreprocessError::Decode(e.to_string()))?
        .into_decoder()
        .and_then(|mut d| d.orientation())
        .map_err(|e| PreprocessError::Decode(e.to_string()))?;
    let mut decoded = crate::decode::decode_image_like_pillow(bytes)?;
    decoded.apply_orientation(orientation);
    // `convert("RGB")` drops alpha; it does not composite.
    let rgb = decoded.into_rgb8();
    if (rgb.width(), rgb.height()) == (width, height) {
        return Ok(rgb);
    }
    if ordinal == 0 {
        return Ok(pil_resample::resize(
            &rgb,
            width,
            height,
            PilFilter::Lanczos,
        ));
    }
    let (rw, rh, left, top) = cover_crop_plan(rgb.width(), rgb.height(), width, height);
    if u64::from(rw) * u64::from(rh) > MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "cover-crop resize {rw}x{rh} is over the {MAX_IMAGE_PIXELS}-pixel limit"
        )));
    }
    let resized = pil_resample::resize(&rgb, rw, rh, PilFilter::Lanczos);
    Ok(imageops::crop_imm(&resized, left, top, width, height).to_image())
}

/// `minimax_h3_cover_crop_plan`: the resized size and the crop's top-left.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a rounded positive image side fits u32"
)]
fn cover_crop_plan(sw: u32, sh: u32, tw: u32, th: u32) -> (u32, u32, u32, u32) {
    let scale = (f64::from(tw) / f64::from(sw)).max(f64::from(th) / f64::from(sh));
    // Python's `round` ties to even.
    let rw = tw.max((f64::from(sw) * scale).round_ties_even() as u32);
    let rh = th.max((f64::from(sh) * scale).round_ties_even() as u32);
    (rw, rh, (rw - tw) / 2, (rh - th) / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_crop_matches_the_reference_plan() {
        // Wider source: height binds, width is cropped.
        assert_eq!(cover_crop_plan(1920, 1080, 1344, 768), (1365, 768, 10, 0));
        // Taller source: width binds, upscaled.
        assert_eq!(cover_crop_plan(600, 800, 1344, 768), (1344, 1792, 0, 512));
        // Same aspect: no crop.
        assert_eq!(cover_crop_plan(672, 384, 1344, 768), (1344, 768, 0, 0));
    }

    fn png(img: &RgbImage) -> Vec<u8> {
        let mut out = Vec::new();
        img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn canvas_sized_keyframes_pass_through() {
        let img = RgbImage::from_fn(64, 32, |x, y| {
            image::Rgb([u8::try_from(x).unwrap(), u8::try_from(y).unwrap(), 7])
        });
        for ordinal in 0..2 {
            assert_eq!(keyframe_canvas(&png(&img), ordinal, 64, 32).unwrap(), img);
        }
    }

    #[test]
    fn first_keyframe_stretches_later_ones_crop() {
        let img = RgbImage::from_fn(96, 32, |x, y| {
            image::Rgb([u8::try_from(x).unwrap(), u8::try_from(y).unwrap(), 7])
        });
        let bytes = png(&img);
        let stretched = keyframe_canvas(&bytes, 0, 64, 32).unwrap();
        assert_eq!(
            stretched,
            pil_resample::resize(&img, 64, 32, PilFilter::Lanczos)
        );
        // Same height: the plan keeps the size and crops the middle 64 columns.
        let cropped = keyframe_canvas(&bytes, 1, 64, 32).unwrap();
        assert_eq!(cropped, imageops::crop_imm(&img, 16, 0, 64, 32).to_image());
    }
}
