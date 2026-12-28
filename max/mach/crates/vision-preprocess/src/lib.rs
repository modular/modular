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
//! `vision-preprocess` — CPU-only media preparation for the mach vision
//! encoder.
//!
//! An engine's pixels come from its pipeline artifact's `vision_preprocess`
//! graph; this crate decodes the bytes and lays them out for it
//! ([`prepare_graph_image`], [`GraphClip`]). Decoding matches what MAX's
//! Pillow and `PyAV` produce, and sizing reuses the data-driven
//! [`multimodal::Profile`], so patch counts match the routing layer.
//!
//! [`minimax`] plans MiniMax-M3 clips from their container headers, and
//! [`minimax_h3`] prepares `MiniMax-H3` keyframes on the CPU.

#![warn(missing_docs)]

use std::{error::Error, fmt, time::Duration};

use fast_image_resize::{
    FilterType as FirFilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image as FirImage, ImageRef},
};
use image::imageops::FilterType;
use multimodal::minimax_m3::video::ClipError;
use pil_resample::PilFilter;

mod config;
mod decode;
mod graph;
mod h264_colour;
#[cfg(feature = "hevc")]
mod hevc;
mod hevc_nal;
mod jpeg;
pub mod minimax;
pub mod minimax_h3;
mod pil_resample;
mod qwen;
mod video;
mod yuv_rgb;

pub use config::{PreprocessConfig, Resample};
pub use decode::blank_png;
pub use graph::{
    GraphClip, GraphImage, plan_frame_clip, plan_temporal_patch_clip, plan_whole_clip,
    prepare_graph_image,
};
pub use minimax::{M3ClipPlan, plan_m3_clip};
pub use minimax_h3::{H3ImagePreprocessor, H3Keyframes};
pub use qwen::QwenVisionInputs;
pub use video::FrameClipPlan;

/// Hard cap on a source image's header-declared pixel count, enforced before
/// any pixel buffer is allocated (decompression-bomb guard: a few KiB of
/// encoded bytes can declare a multi-GiB decode).
///
/// 64 mebipixels (8192 x 8192). Sizing rationale: every supported model
/// resizes far below this — gemma4's aspect-ratio-preserving budget tops out
/// at 2520 patches = ~0.65 megapixels, minimax-m3's smart-resize `max_pixels`
/// at 3584^2 = ~12.8 megapixels — so the cap is ~5x the largest model target
/// while still admitting real camera output (a 61-megapixel full-frame photo
/// passes). It bounds the decoder's worst-case pixel buffer (RGBA16, 8 bytes
/// per pixel) to 512 MiB per image. Stricter than MAX's PIL path, which only
/// errors at ~179 megapixels (2x `Image.MAX_IMAGE_PIXELS`). Defined in
/// `multimodal`, whose Inkling layout applies the same cap.
pub const MAX_IMAGE_PIXELS: u64 = multimodal::MAX_IMAGE_PIXELS;

/// Why preprocessing failed.
#[derive(Clone, Debug, PartialEq)]
pub enum PreprocessError {
    /// The pixel config or the bound profile cannot serve this input: a pixel
    /// path this crate does not serve, geometry that disagrees with the
    /// profile, or a profile with no layout for the modality.
    Config(String),
    /// The image bytes could not be decoded to pixels.
    Decode(String),
    /// The header-declared dimensions exceed [`MAX_IMAGE_PIXELS`], rejected
    /// before decoding allocates a pixel buffer for them.
    TooLarge(String),
    /// The image dimensions were rejected by the model's layout math.
    Layout(String),
    /// The resampler rejected the source buffer or the resize target.
    Resize(String),
    /// The image format is not supported for preprocessing.
    UnsupportedFormat,
    /// The video container or codec is not supported. Each path decodes H.264
    /// in MP4, and also H.265 when built with the `hevc` feature on the paths
    /// that take it. Anything else is a clean per-request rejection.
    UnsupportedVideoCodec(String),
    /// A MiniMax-M3 clip's container header, timing or layout was refused
    /// before any frame decoded.
    Clip(ClipError),
    /// The server failed to preprocess an item it accepted, such as a
    /// preprocessing graph that did not load or run. A server fault, so the
    /// message names no server path; the server logs the detail.
    Internal(String),
    /// A video decoder or scaler could not be opened or allocated: a fault
    /// of this server's resources or build, not of the clip, so retryable.
    Backend(String),
}

impl fmt::Display for PreprocessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PreprocessError::Config(m) => write!(f, "preprocess config error: {m}"),
            PreprocessError::Decode(m) => write!(f, "image decode error: {m}"),
            PreprocessError::TooLarge(m) => write!(f, "image too large: {m}"),
            PreprocessError::Layout(m) => write!(f, "image layout error: {m}"),
            PreprocessError::Resize(m) => write!(f, "image resize error: {m}"),
            PreprocessError::UnsupportedFormat => f.write_str("unsupported image format"),
            PreprocessError::UnsupportedVideoCodec(m) => {
                write!(f, "unsupported video codec: {m}")
            }
            PreprocessError::Clip(e) => write!(f, "video layout error: {e}"),
            PreprocessError::Internal(m) => write!(f, "internal preprocessing error: {m}"),
            PreprocessError::Backend(m) => write!(f, "video backend error: {m}"),
        }
    }
}

impl Error for PreprocessError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            PreprocessError::Clip(e) => Some(e),
            _ => None,
        }
    }
}

/// Flattens an RGBA image onto an opaque white background with its alpha as
/// the mask, as MAX's `to_rgb` does for a PIL `RGBA` image.
#[cfg(test)]
fn composite_on_white(rgba: &image::RgbaImage) -> image::RgbImage {
    let mut rgb = image::RgbImage::new(rgba.width(), rgba.height());
    for (dst, src) in rgb.pixels_mut().zip(rgba.pixels()) {
        let a = u32::from(src[3]);
        let inv = 255 - a;
        // out = round(c*a/255) + inv, i.e. blend c over a white (255) bg.
        // Bit-exact to Pillow's paste-with-alpha-mask for a white bg (its
        // MULDIV255(255, inv) term is exactly `inv`).
        let blend = |c: u8| u8::try_from((u32::from(c) * a + 255 * inv + 127) / 255).unwrap_or(255);
        *dst = image::Rgb([blend(src[0]), blend(src[1]), blend(src[2])]);
    }
    rgb
}

/// Whether Pillow opens `bytes` as an `RGBA` image, the one mode MAX's
/// `to_rgb` composites over white. A PNG is `RGBA` only for color type 6;
/// its gray, RGB and palette types open as `L`/`LA`, `RGB` or `P` even with a
/// `tRNS` chunk, and a GIF opens as `P`. `to_rgb` sends all of those through
/// `convert("RGB")`, which drops transparency and keeps each pixel's color.
/// Other formats with alpha (WebP, TIFF) open as `RGBA`.
pub(crate) fn pil_opens_as_rgba(bytes: &[u8]) -> bool {
    const PNG_COLOR_TYPE_RGBA: u8 = 6;
    match image::guess_format(bytes) {
        Ok(image::ImageFormat::Png) => {
            png_ihdr(bytes).is_some_and(|ihdr| ihdr.color_type == PNG_COLOR_TYPE_RGBA)
        }
        Ok(image::ImageFormat::Gif) => false,
        _ => true,
    }
}

/// Whether `bytes` are a PNG with 16 bits per sample. Pillow opens one in
/// modes whose conversion to RGB clips or truncates where the `image` crate
/// rescales, so [`decode_rgb_by_pil_mode`]'s pixels are not MAX's; see
/// [`decode_16_bit_png_like_pil`].
pub(crate) fn is_16_bit_png(bytes: &[u8]) -> bool {
    png_ihdr(bytes).is_some_and(|ihdr| ihdr.bit_depth == 16)
}

/// A 16-bit PNG decoded to RGBA8 as Pillow 12 opens it, for the caller to
/// convert as MAX does: gray opens as `I;16`, which converts to 8 bits by
/// clipping each sample to 255; RGB keeps each sample's high byte; gray-alpha
/// and RGBA both open as `RGBA` from their high bytes. Gray and RGB come out
/// opaque, since Pillow leaves their `tRNS` chunk out of the mode.
///
/// The decoded image is consumed by its `into_*` conversion rather than
/// copied by `to_*`, so a 16-bit image near the pixel cap is not held twice.
pub(crate) fn decode_16_bit_png_like_pil(
    bytes: &[u8],
) -> Result<(image::RgbaImage, Duration), PreprocessError> {
    const GRAY: u8 = 0;
    const RGB: u8 = 2;
    const GRAY_ALPHA: u8 = 4;
    const RGBA: u8 = 6;
    let high = |sample: u16| sample.to_be_bytes()[0];
    let started = std::time::Instant::now();
    let img = decode::decode_image_like_pillow(bytes)?;
    let decode_time = started.elapsed();
    let rgba = match png_ihdr(bytes).map(|ihdr| ihdr.color_type) {
        Some(GRAY) => {
            let gray = img.into_luma16();
            image::RgbaImage::from_fn(gray.width(), gray.height(), |x, y| {
                let [sample] = gray.get_pixel(x, y).0;
                let level = u8::try_from(sample).unwrap_or(u8::MAX);
                image::Rgba([level, level, level, u8::MAX])
            })
        }
        Some(RGB) => {
            let rgb = img.into_rgb16();
            image::RgbaImage::from_fn(rgb.width(), rgb.height(), |x, y| {
                let [r, g, b] = rgb.get_pixel(x, y).0.map(high);
                image::Rgba([r, g, b, u8::MAX])
            })
        }
        Some(GRAY_ALPHA) => {
            let la = img.into_luma_alpha16();
            image::RgbaImage::from_fn(la.width(), la.height(), |x, y| {
                let [l, a] = la.get_pixel(x, y).0.map(high);
                image::Rgba([l, l, l, a])
            })
        }
        Some(RGBA) => {
            let rgba = img.into_rgba16();
            image::RgbaImage::from_fn(rgba.width(), rgba.height(), |x, y| {
                image::Rgba(rgba.get_pixel(x, y).0.map(high))
            })
        }
        other => {
            return Err(PreprocessError::Decode(format!(
                "a 16-bit PNG of color type {other:?}, which PNG does not define"
            )));
        }
    };
    Ok((rgba, decode_time))
}

/// A PNG's IHDR sample format.
struct PngIhdr {
    bit_depth: u8,
    color_type: u8,
}

/// `bytes`' IHDR fields, or `None` when they are not a PNG.
fn png_ihdr(bytes: &[u8]) -> Option<PngIhdr> {
    // The IHDR chunk always comes first: the 8-byte signature, its length
    // and type, then width, height, bit depth and color type.
    if image::guess_format(bytes).ok()? != image::ImageFormat::Png || bytes.get(12..16)? != b"IHDR"
    {
        return None;
    }
    Some(PngIhdr {
        bit_depth: *bytes.get(24)?,
        color_type: *bytes.get(25)?,
    })
}

/// `qwen_vl_utils.py` `to_rgb` and `tokenizer.py` `_convert_image_mode`: an
/// `RGBA` image is pasted onto white with its alpha as the mask, and every
/// other mode converts directly. The decoder expands palette and `tRNS`
/// transparency into an alpha channel Pillow would not have, so whether to
/// composite follows the source's Pillow mode, not the decoded color type.
#[cfg(test)]
pub(crate) fn to_rgb_like_pil(
    decoded: &image::DynamicImage,
    opens_as_rgba: bool,
) -> image::RgbImage {
    if opens_as_rgba && decoded.color().has_alpha() {
        composite_on_white(&decoded.to_rgba8())
    } else {
        decoded.to_rgb8()
    }
}

/// Maps a [`Resample`] to the filter [`resize`] takes. Bicubic is
/// `CatmullRom`, which names Pillow's fixed-point bicubic there rather than
/// the `image` crate's filter; bilinear is the triangle filter, antialiased
/// on downscale. Lanczos is refused: its int16 taps are torch's, which only
/// the artifact's `vision_preprocess` graph serves.
fn to_filter(resample: Resample) -> Result<FilterType, PreprocessError> {
    match resample {
        Resample::Bilinear => Ok(FilterType::Triangle),
        Resample::Bicubic => Ok(FilterType::CatmullRom),
        Resample::Lanczos => Err(PreprocessError::Config(
            "lanczos resizes only through the artifact's vision_preprocess graph".to_owned(),
        )),
    }
}

/// Resizes an RGB image to `target_width` x `target_height` with `filter`.
///
/// Bicubic resizes as Pillow's `BICUBIC` does, bit for bit, since MAX's
/// processors resize with Pillow; the other filters run `fast_image_resize`.
/// Returns the input unchanged when it is already at the target size, matching
/// MAX's `aspect_ratio_preserving_resize`, which skips the resample in that
/// case rather than round-tripping the pixels through the filter. Takes the
/// image by value so the no-op path hands the buffer straight back instead of
/// cloning a full frame (the caller owns the decoded image and does not need it
/// afterwards).
///
/// # Errors
///
/// Returns [`PreprocessError::Resize`] if the resampler rejects the source
/// buffer or the destination geometry. Both are internal invariants of the
/// caller's layout, so this is a "cannot happen" path -- but it is a
/// recoverable request-level error, not grounds for taking the process down.
fn resize(
    img: image::RgbImage,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
) -> Result<image::RgbImage, PreprocessError> {
    // The only caller derives the target from a validated layout (grid *
    // patch_size, at least one full pooling bin), so a zero target is a caller
    // bug; MAX raises on a 0x0 target (processing_utils.py).
    debug_assert!(
        target_width > 0 && target_height > 0,
        "resize target must be non-zero"
    );
    if img.width() == target_width && img.height() == target_height {
        return Ok(img);
    }
    let alg = match filter {
        FilterType::CatmullRom => {
            return Ok(pil_resample::resize(
                &img,
                target_width,
                target_height,
                PilFilter::Bicubic,
            ));
        }
        FilterType::Triangle => ResizeAlg::Convolution(FirFilterType::Bilinear),
        FilterType::Gaussian => ResizeAlg::Convolution(FirFilterType::Gaussian),
        FilterType::Lanczos3 => ResizeAlg::Convolution(FirFilterType::Lanczos3),
        FilterType::Nearest => ResizeAlg::Nearest,
    };
    // SIMD resample via `fast_image_resize`. `Convolution` is the
    // antialiasing path: the filter support scales with the downscale ratio
    // and samples on half-pixel centers, matching Pillow / the `image` crate's
    // `imageops::resize`. `Interpolation` (fixed kernel) and `SuperSampling`
    // are NOT Pillow-equivalent and must not be substituted here.
    // Borrow the source pixels directly: `fast_image_resize` only reads the
    // source, so wrap `img.as_raw()` in an `ImageRef` rather than cloning the
    // whole frame into an owned fir buffer (saves a full-frame memcpy + peak).
    let src = ImageRef::new(img.width(), img.height(), img.as_raw(), PixelType::U8x3)
        .map_err(|e| PreprocessError::Resize(format!("fir source: {e}")))?;
    let mut dst = FirImage::new(target_width, target_height, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(alg))
        .map_err(|e| {
            PreprocessError::Resize(format!(
                "resize {}x{} -> {target_width}x{target_height}: {e}",
                img.width(),
                img.height(),
            ))
        })?;
    image::RgbImage::from_raw(target_width, target_height, dst.into_vec()).ok_or_else(|| {
        PreprocessError::Resize("fir destination is not a full RGB8 buffer".to_owned())
    })
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;

    /// The orchestrator answers an engine's refusal of an item as the
    /// client's 400 only when its reason starts with one of these texts
    /// (`CLIENT_MEDIA_FAULTS` in `orchestrator-engine`'s `media` module);
    /// change both together.
    #[test]
    fn client_fault_texts_match_what_the_orchestrator_reads() {
        let x = || "x".to_owned();
        for (error, prefix) in [
            (PreprocessError::Decode(x()), "image decode error: "),
            (PreprocessError::TooLarge(x()), "image too large: "),
            (PreprocessError::Layout(x()), "image layout error: "),
            (PreprocessError::Resize(x()), "image resize error: "),
            (
                PreprocessError::UnsupportedFormat,
                "unsupported image format",
            ),
            (
                PreprocessError::UnsupportedVideoCodec(x()),
                "unsupported video codec: ",
            ),
            (
                PreprocessError::Clip(ClipError::FpsExceedsNative {
                    fps: 2.0,
                    native_fps: 1.0,
                }),
                "video layout error: ",
            ),
        ] {
            assert!(error.to_string().starts_with(prefix), "{error}");
        }
    }

    #[test]
    fn resample_maps_to_image_filters() {
        assert!(matches!(
            to_filter(Resample::Bicubic),
            Ok(FilterType::CatmullRom)
        ));
        assert!(matches!(
            to_filter(Resample::Bilinear),
            Ok(FilterType::Triangle)
        ));
        assert!(matches!(
            to_filter(Resample::Lanczos),
            Err(PreprocessError::Config(_))
        ));
    }

    #[test]
    fn resize_reaches_the_target_dimensions() {
        let img = RgbImage::from_pixel(100, 60, Rgb([40, 80, 120]));
        let out = resize(img, 48, 48, FilterType::CatmullRom).unwrap();
        assert_eq!(out.dimensions(), (48, 48));
        // A solid-color image stays that color under any resample.
        assert_eq!(*out.get_pixel(0, 0), Rgb([40, 80, 120]));
        assert_eq!(*out.get_pixel(47, 47), Rgb([40, 80, 120]));
    }

    #[test]
    fn downscale_antialiases_rather_than_point_samples() {
        // A 2x2 black/white checkerboard downscaled to 1x1. An antialiasing
        // filter blends the four pixels toward mid-gray; a nearest/point
        // filter would pick a single corner (0 or 255). This locks in the
        // reason for choosing Catmull-Rom over a cheap point sample.
        let mut img = RgbImage::new(2, 2);
        img.put_pixel(0, 0, Rgb([255, 255, 255]));
        img.put_pixel(1, 0, Rgb([0, 0, 0]));
        img.put_pixel(0, 1, Rgb([0, 0, 0]));
        img.put_pixel(1, 1, Rgb([255, 255, 255]));
        let out = resize(img.clone(), 1, 1, FilterType::CatmullRom).unwrap();
        let v = out.get_pixel(0, 0).0;
        // Symmetric input -> equal channels, blended well away from 0/255.
        assert_eq!(v[0], v[1]);
        assert_eq!(v[1], v[2]);
        assert!(
            (64..=191).contains(&v[0]),
            "expected a blended mid value, got {}",
            v[0]
        );
        // A nearest filter on the same input point-samples a corner (0 or 255).
        let nearest = resize(img, 1, 1, FilterType::Nearest)
            .unwrap()
            .get_pixel(0, 0)
            .0[0];
        assert!(nearest == 0 || nearest == 255);
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)] // 16x8 gradient stays within u8.
    fn resize_is_a_no_op_at_the_target_size() {
        // At the target size MAX returns the image unchanged; a full-frame
        // gradient must survive byte-identically (no filter round-trip).
        let img = RgbImage::from_fn(16, 8, |x, y| Rgb([(x * 8) as u8, (y * 16) as u8, 0]));
        let out = resize(img.clone(), 16, 8, FilterType::CatmullRom).unwrap();
        assert_eq!(out, img);
    }

    #[test]
    fn resize_error_renders_its_own_message() {
        // `fast_image_resize` can only reject a buffer/geometry the caller's
        // validated `Plan` rules out, so the variant is not reachable through
        // `resize` here; pin its Display so a real resampler failure surfaces
        // as a recoverable resize error rather than a process-killing panic.
        assert_eq!(
            PreprocessError::Resize("fir source: bad".to_owned()).to_string(),
            "image resize error: fir source: bad"
        );
    }

    /// The allow-list is enforced in one direction at compile time:
    /// `multimodal::image_format` matches its own enum exhaustively, so a
    /// seventh domain variant cannot be added without a label. The other
    /// direction is silent — enabling another `image` decoder feature in this
    /// crate's Cargo.toml without widening `multimodal`'s list leaves the
    /// format refused at the header gate, the new codec dead, and every
    /// existing test still passing. Reading the `image` crate's own feature cfgs closes it.
    #[test]
    fn the_enabled_image_decoders_are_exactly_multimodals_allow_list() {
        let mut enabled: Vec<String> = image::ImageFormat::all()
            .filter(image::ImageFormat::reading_enabled)
            .map(|format| format!("{format:?}"))
            .collect();
        enabled.sort_unstable();
        assert_eq!(
            enabled,
            ["Bmp", "Gif", "Jpeg", "Png", "Tiff", "WebP"],
            "the decoders this build enables must be exactly the formats \
             multimodal::image_format admits: a decoder without a label is \
             dead code, and a label without a decoder rejects a format we \
             claim to serve"
        );
    }

    /// Deterministic synthetic RGB image for the resize-parity harness.
    ///
    /// Two per-axis gradients whose phase flips every 16 px (a mid-frequency
    /// checkerboard of gradient tiles), giving both smooth regions and hard
    /// tile edges to stress antialiasing. Pure integer ops so a Python
    /// reference can regenerate identical pixels. Documented in
    /// `parity/README.md`; keep the two in sync.
    #[allow(clippy::cast_possible_truncation)]
    fn synth_image(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let gx = (x * 255) / (w - 1).max(1);
            let gy = (y * 255) / (h - 1).max(1);
            // floor((gx + gy) / 2); the Python reference uses `(gx + gy) // 2`.
            let avg = u32::midpoint(gx, gy);
            if (x / 16 + y / 16) & 1 == 0 {
                Rgb([gx as u8, gy as u8, avg as u8])
            } else {
                Rgb([(255 - gx) as u8, (255 - gy) as u8, (255 - avg) as u8])
            }
        })
    }

    /// Resize-parity dump: writes the Rust bicubic resize output for a fixed
    /// set of gemma4 cases to `$VP_PARITY_OUT` (default `resize_parity.bin`),
    /// for the Python PIL-BICUBIC reference to diff. See `parity/README.md`.
    /// Ignored in normal runs; drive with:
    /// `VP_PARITY_OUT=/tmp/rp.bin cargo test -p vision-preprocess \
    ///  dump_resize_parity -- --ignored --nocapture`.
    #[test]
    #[ignore = "on-demand resize-parity dump for b200; set VP_PARITY_OUT"]
    #[allow(clippy::cast_possible_truncation)]
    fn dump_resize_parity() {
        let out = std::env::var("VP_PARITY_OUT").unwrap_or_else(|_| "resize_parity.bin".to_owned());
        let profile = multimodal::profile("gemma4").unwrap();
        // Heavy downscale, moderate downscale, portrait downscale, upscale.
        let cases: [(u32, u32); 4] = [(3000, 2000), (1500, 1500), (768, 1024), (96, 96)];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"VPRP");
        buf.extend_from_slice(&1u32.to_le_bytes()); // format version
        buf.extend_from_slice(&(cases.len() as u32).to_le_bytes());
        for (w, h) in cases {
            let layout = profile.image_layout(w, h, None).unwrap();
            let patch = profile.vision().patch_size;
            let (tw, th) = (layout.grid_w * patch, layout.grid_h * patch);
            let resized = resize(synth_image(w, h), tw, th, FilterType::CatmullRom).unwrap();
            for v in [w, h, tw, th] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(resized.as_raw());
        }
        std::fs::write(&out, &buf).unwrap();
        eprintln!("wrote {} resize-parity cases to {out}", cases.len());
    }
}
