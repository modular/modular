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
//! Encoded image bytes to pixels, refusing a JPEG whose data ends early.
//!
//! `image` drives zune-jpeg in its lenient mode, which fills a scan that runs
//! out of bytes with mid-gray and reports success. A truncated upload then
//! reaches the vision tower as a partly gray picture and the model answers
//! about the gray. MAX decodes with Pillow at admission, which refuses the
//! same bytes (`image file is truncated`), so the request is a 400 there.
//!
//! zune-jpeg's strict mode catches the truncation but also refuses damage that
//! libjpeg, and so Pillow, only warns about, such as stray bytes before a
//! marker. So strict mode runs only on a JPEG shaped like a truncation, one
//! with no end-of-image marker after its last scan, and the pixels always come
//! from the ordinary lenient decode. `parity/truncated_jpeg_reference.py`
//! records Pillow's verdict on the damaged copies the tests build.
//!
//! A model pinned to MAX's pixels (MiniMax-M3) decodes JPEGs through
//! [`decode_image_like_pillow`] instead, which uses Pillow's decompressor and
//! matches its pixels and its verdicts exactly.

use std::time::{Duration, Instant};

use image::{DynamicImage, ImageFormat, RgbaImage};
use zune_core::{bytestream::ZCursor, options::DecoderOptions};

use crate::PreprocessError;

const SOS: u8 = 0xda;
const EOI: u8 = 0xd9;

/// `image::load_from_memory`, refusing a JPEG whose entropy-coded data ends
/// before its last scan does.
///
/// The refusal is only as fine as zune-jpeg's strict mode, which checks for
/// running out of data between MCU rows and reads past the end as zero bits.
/// So a baseline JPEG cut inside its last MCU or so, up to 31 bytes short in
/// the tests, still decodes with those blocks wrong, as does one missing only
/// its end-of-image marker. Pillow refuses both.
// TODO(kevinbi): Close the last-MCU gap if a client sends a JPEG cut that
// close, by refusing a JPEG with no final end-of-image marker as Pillow does
// or by checking that the scan decode consumed its data.
pub(crate) fn decode_image(bytes: &[u8]) -> Result<DynamicImage, PreprocessError> {
    let image =
        image::load_from_memory(bytes).map_err(|e| PreprocessError::Decode(e.to_string()))?;
    if image::guess_format(bytes).ok() == Some(ImageFormat::Jpeg) && lacks_final_eoi(bytes) {
        let options = DecoderOptions::default()
            .set_strict_mode(true)
            .set_max_width(usize::MAX)
            .set_max_height(usize::MAX);
        zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options)
            .decode()
            .map_err(|e| PreprocessError::Decode(format!("truncated JPEG: {e:?}")))?;
    }
    Ok(image)
}

/// A `width` x `height` all-black RGB PNG: an image any family's pipeline
/// decodes and lays out as it would a client's, for a boot that needs one
/// item of a given size (the memory ledger's vision warmup).
///
/// # Errors
/// [`PreprocessError::Decode`] when the encoder refuses the dimensions.
pub fn blank_png(width: u32, height: u32) -> Result<Vec<u8>, PreprocessError> {
    let image = image::RgbImage::new(width, height);
    let mut out = std::io::Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut out, ImageFormat::Png)
        .map_err(|e| PreprocessError::Decode(format!("encoding a blank PNG: {e}")))?;
    Ok(out.into_inner())
}

/// Decodes as Pillow does for a model whose MAX reference is pinned to
/// Pillow's pixels: a JPEG through [`crate::jpeg`], bit for bit and with
/// Pillow's truncation verdicts, anything else as [`decode_image`] does
/// (its PNG decode is already lossless and exact).
pub(crate) fn decode_image_like_pillow(bytes: &[u8]) -> Result<DynamicImage, PreprocessError> {
    if image::guess_format(bytes).ok() == Some(ImageFormat::Jpeg) {
        crate::jpeg::decode_jpeg_like_pillow(bytes)
    } else {
        decode_image(bytes)
    }
}

/// Decodes to RGBA8 as MAX's processors see an image through Pillow, for a
/// `vision_preprocess` graph to composite or drop the alpha: an image Pillow
/// opens as `RGBA` keeps its alpha, and any other converts to RGB as
/// `convert("RGB")` does, with opaque alpha. A 16-bit PNG decodes in its
/// Pillow mode ([`crate::decode_16_bit_png_like_pil`]). Returns the time the
/// codec alone took alongside, as the preprocessors do.
///
/// # Errors
///
/// [`PreprocessError::Decode`] for bytes that do not decode.
pub(crate) fn decode_rgba(bytes: &[u8]) -> Result<(RgbaImage, Duration), PreprocessError> {
    if crate::is_16_bit_png(bytes) {
        return crate::decode_16_bit_png_like_pil(bytes);
    }
    let started = Instant::now();
    let decoded = decode_image_like_pillow(bytes)?;
    let decode_time = started.elapsed();
    let rgba = if crate::pil_opens_as_rgba(bytes) && decoded.color().has_alpha() {
        decoded.into_rgba8()
    } else {
        DynamicImage::ImageRgb8(decoded.into_rgb8()).into_rgba8()
    };
    Ok((rgba, decode_time))
}

/// Keeps palette transparency for K3's post-resize background composition.
/// Palette resize uses Pillow's nearest-neighbor path, which the RGBA graph
/// cannot reproduce, so it is accepted only when content needs no resize.
pub(crate) fn decode_kimi_k3_rgba(
    bytes: &[u8],
    no_resize: bool,
) -> Result<(RgbaImage, Duration), PreprocessError> {
    validate_kimi_k3_source(bytes, no_resize)?;
    let started = Instant::now();
    let decoded = decode_image_like_pillow(bytes)?;
    Ok((decoded.into_rgba8(), started.elapsed()))
}

fn validate_kimi_k3_source(bytes: &[u8], no_resize: bool) -> Result<(), PreprocessError> {
    match image::guess_format(bytes).map_err(|e| PreprocessError::Decode(e.to_string()))? {
        ImageFormat::Jpeg => {
            let mut decoder = zune_jpeg::JpegDecoder::new(ZCursor::new(bytes));
            decoder
                .decode_headers()
                .map_err(|e| PreprocessError::Decode(e.to_string()))?;
            if decoder
                .info()
                .is_some_and(|info| matches!(info.components, 1 | 3))
            {
                Ok(())
            } else {
                Err(PreprocessError::UnsupportedFormat)
            }
        }
        ImageFormat::WebP => Ok(()),
        ImageFormat::Png => {
            let header = crate::png_ihdr(bytes)
                .ok_or_else(|| PreprocessError::Decode("missing PNG IHDR".into()))?;
            let palette = header.color_type == 3 && no_resize;
            if header.bit_depth != 8 || !(matches!(header.color_type, 0 | 2 | 6) || palette) {
                return Err(PreprocessError::UnsupportedFormat);
            }
            let mut offset = 8_usize;
            while let Some(header) = bytes.get(offset..offset.saturating_add(8)) {
                let length = u32::from_be_bytes(header[..4].try_into().expect("four-byte length"));
                if &header[4..8] == b"tRNS" && !palette {
                    return Err(PreprocessError::UnsupportedFormat);
                }
                if &header[4..8] == b"IDAT" || &header[4..8] == b"IEND" {
                    break;
                }
                offset = offset
                    .checked_add(length as usize)
                    .and_then(|value| value.checked_add(12))
                    .ok_or_else(|| PreprocessError::Decode("PNG chunk length overflow".into()))?;
            }
            Ok(())
        }
        // GIF resizes with nearest regardless of BICUBIC.
        // TIFF/BMP can conceal palette modes after decoding to RGB8.
        _ => Err(PreprocessError::UnsupportedFormat),
    }
}

/// Whether no end-of-image marker follows the last start-of-scan.
///
/// Neither marker's bytes can appear inside entropy-coded data, where every
/// `0xFF` is followed by `0x00` or a restart marker. An EXIF thumbnail's own
/// markers sit in an APP segment before the main image's first scan, so they
/// cannot hide a truncation after it.
fn lacks_final_eoi(bytes: &[u8]) -> bool {
    let Some(sos) = bytes.windows(2).rposition(|pair| pair == [0xff, SOS]) else {
        return true;
    };
    !bytes
        .get(sos..)
        .unwrap_or_default()
        .windows(2)
        .any(|pair| pair == [0xff, EOI])
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    const SOURCES: [(&str, &[u8]); 6] = [
        ("baseline", include_bytes!("../testdata/jpeg/baseline.jpg")),
        (
            "progressive",
            include_bytes!("../testdata/jpeg/progressive.jpg"),
        ),
        ("restart", include_bytes!("../testdata/jpeg/restart.jpg")),
        (
            "subsampled",
            include_bytes!("../testdata/jpeg/subsampled.jpg"),
        ),
        ("gray", include_bytes!("../testdata/jpeg/gray.jpg")),
        ("cmyk", include_bytes!("../testdata/jpeg/cmyk.jpg")),
    ];

    /// The damaged copies `parity/truncated_jpeg_reference.py` builds, built
    /// the same way.
    fn variants(raw: &[u8]) -> Vec<(String, Vec<u8>)> {
        let mut out: Vec<(String, Vec<u8>)> = [10, 30, 50, 70, 90, 97, 99]
            .into_iter()
            .map(|pct| (format!("cut{pct}"), raw[..raw.len() * pct / 100].to_vec()))
            .collect();
        out.push(("minus1".into(), raw[..raw.len() - 1].to_vec()));
        out.push(("minus2".into(), raw[..raw.len() - 2].to_vec()));
        out.push(("trailing_junk".into(), [raw, b"\x00junkjunk"].concat()));
        let sos = raw.windows(2).position(|pair| pair == [0xff, SOS]).unwrap();
        let mid = sos + (raw.len() - sos) / 2;
        out.push((
            "extraneous_mid".into(),
            [&raw[..mid], &[0, 1, 2][..], &raw[mid..]].concat(),
        ));
        let mut flipped = raw.to_vec();
        flipped[mid] ^= 0x5a;
        out.push(("bitflip_mid".into(), flipped));
        out.push((
            "no_eoi_padded".into(),
            [&raw[..raw.len() - 2], &[0u8; 16][..]].concat(),
        ));
        let dqt = raw
            .windows(2)
            .position(|pair| pair == [0xff, 0xdb])
            .unwrap();
        out.push((
            "stray_before_marker".into(),
            [&raw[..dqt], b"\x00\x11", &raw[dqt..]].concat(),
        ));
        out.push(("minus12".into(), raw[..raw.len() - 12].to_vec()));
        out
    }

    /// Every damaged copy Pillow decodes still decodes, and every one it
    /// refuses is refused, but for the copies cut at or just before their
    /// final end-of-image marker, which strict mode cannot tell from whole.
    /// `stray_before_marker` fails if strict mode runs on every JPEG.
    #[test]
    fn a_damaged_jpeg_is_refused_where_pillow_refuses_it() {
        let verdicts: BTreeMap<String, bool> =
            serde_json::from_str(include_str!("../testdata/jpeg/pil_verdicts.json")).unwrap();
        let mut checked = 0;
        for (source, raw) in SOURCES {
            assert!(decode_image(raw).is_ok(), "{source} decodes whole");
            for (kind, bytes) in variants(raw) {
                let name = format!("{source}/{kind}");
                let pillow = verdicts[&name];
                let ours = decode_image(&bytes).is_ok();
                let cut_at_the_end = matches!(kind.as_str(), "minus1" | "minus2" | "minus12");
                assert!(
                    ours == pillow || (cut_at_the_end && ours && !pillow),
                    "{name}: Pillow {}, this decoder {}",
                    if pillow { "decodes" } else { "refuses" },
                    if ours { "decodes" } else { "refuses" },
                );
                checked += 1;
            }
        }
        assert_eq!(checked, verdicts.len(), "every verdict was checked");

        let (_, baseline) = SOURCES[0];
        assert!(
            decode_image(&baseline[..baseline.len() - 12]).is_ok(),
            "the known last-MCU gap in `decode_image`; update its doc if this is refused",
        );
    }

    /// The Pillow-exact decode refuses exactly the damaged copies Pillow
    /// refuses, including the cuts at the end the lenient path misses.
    #[test]
    fn the_pillow_exact_decode_refuses_what_pillow_refuses() {
        let verdicts: BTreeMap<String, bool> =
            serde_json::from_str(include_str!("../testdata/jpeg/pil_verdicts.json")).unwrap();
        let mut checked = 0;
        for (source, raw) in SOURCES {
            assert!(
                decode_image_like_pillow(raw).is_ok(),
                "{source} decodes whole"
            );
            for (kind, bytes) in variants(raw) {
                let name = format!("{source}/{kind}");
                let ours = decode_image_like_pillow(&bytes);
                assert_eq!(
                    ours.is_ok(),
                    verdicts[&name],
                    "{name}: Pillow {}, this decoder {ours:?}",
                    if verdicts[&name] {
                        "decodes"
                    } else {
                        "refuses"
                    },
                );
                checked += 1;
            }
        }
        assert_eq!(checked, verdicts.len(), "every verdict was checked");
        let (_, baseline) = SOURCES[0];
        let error = decode_image_like_pillow(&baseline[..baseline.len() - 12]).unwrap_err();
        assert!(error.to_string().contains("truncated"), "{error}");
    }

    #[test]
    fn kimi_k3_refuses_source_modes_lost_before_its_graph() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/minimax_m3");
        for (file, supported) in [
            ("rgba_sweep_112x140.png", true),
            ("palette_trns_112x112.png", false),
            ("rgb_trns_112x112.png", false),
            ("la_112x112.png", false),
            ("gray_L_168x112.png", true),
        ] {
            let bytes = std::fs::read(dir.join(file)).unwrap();
            let result = validate_kimi_k3_source(&bytes, false);
            assert_eq!(result.is_ok(), supported, "{file}");
            if !supported {
                assert!(matches!(result, Err(PreprocessError::UnsupportedFormat)));
            }
        }
        for (name, bytes) in SOURCES {
            assert_eq!(
                validate_kimi_k3_source(bytes, false).is_ok(),
                name != "cmyk",
                "{name}"
            );
        }
    }

    /// Only an image Pillow opens as `RGBA` keeps its alpha; palette, `tRNS`
    /// and gray-alpha images arrive opaque in the colors `convert("RGB")`
    /// gives them.
    #[test]
    fn decode_rgba_keeps_alpha_only_where_pillow_opens_rgba() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/minimax_m3");
        for (file, keeps_alpha) in [
            ("rgba_sweep_112x140.png", true),
            ("palette_trns_112x112.png", false),
            ("rgb_trns_112x112.png", false),
            ("la_112x112.png", false),
            ("gray_L_168x112.png", false),
        ] {
            let bytes = std::fs::read(dir.join(file)).unwrap();
            let (rgba, _) = decode_rgba(&bytes).unwrap();
            assert_eq!(rgba.pixels().any(|p| p[3] != 255), keeps_alpha, "{file}");
            if !keeps_alpha {
                let rgb = decode_image_like_pillow(&bytes).unwrap().into_rgb8();
                assert!(
                    rgba.pixels()
                        .zip(rgb.pixels())
                        .all(|(a, b)| a.0[..3] == b.0),
                    "{file}"
                );
            }
        }
    }

    /// Each 16-bit PNG color type decodes to the pixels Pillow 12.3 gives
    /// MAX's processors: gray clips to 255, color keeps each sample's high
    /// byte, and gray-alpha opens as `RGBA`. The `image` crate's conversion
    /// would rescale each sample and drop the gray-alpha.
    #[test]
    fn decode_rgba_opens_16_bit_pngs_as_pillow_does() {
        let cases: [(u8, DynamicImage, [[u8; 4]; 2]); 4] = [
            (
                0,
                DynamicImage::ImageLuma16(
                    image::ImageBuffer::from_raw(2, 1, vec![200, 30000]).unwrap(),
                ),
                [[200, 200, 200, 255], [255, 255, 255, 255]],
            ),
            (
                2,
                DynamicImage::ImageRgb16(
                    image::ImageBuffer::from_raw(
                        2,
                        1,
                        vec![0x00ff, 0xffff, 0x8000, 0x1234, 0x0080, 0xff00],
                    )
                    .unwrap(),
                ),
                [[0, 255, 128, 255], [18, 0, 255, 255]],
            ),
            (
                4,
                DynamicImage::ImageLumaA16(
                    image::ImageBuffer::from_raw(2, 1, vec![0x1234, 0x8000, 0x00ff, 0xffff])
                        .unwrap(),
                ),
                [[18, 18, 18, 128], [0, 0, 0, 255]],
            ),
            (
                6,
                DynamicImage::ImageRgba16(
                    image::ImageBuffer::from_raw(
                        2,
                        1,
                        vec![
                            0x00ff, 0xffff, 0x8000, 0x4000, 0xabcd, 0x0001, 0x7fff, 0xffff,
                        ],
                    )
                    .unwrap(),
                ),
                [[0, 255, 128, 64], [171, 0, 127, 255]],
            ),
        ];
        for (color_type, image, pillow) in cases {
            let mut png = std::io::Cursor::new(Vec::new());
            image.write_to(&mut png, ImageFormat::Png).unwrap();
            let png = png.into_inner();
            let ihdr = crate::png_ihdr(&png).unwrap();
            assert_eq!((ihdr.bit_depth, ihdr.color_type), (16, color_type));
            let (rgba, _) = decode_rgba(&png).unwrap();
            let pixels: Vec<[u8; 4]> = rgba.pixels().map(|p| p.0).collect();
            assert_eq!(pixels, pillow, "color type {color_type}");
        }
    }

    /// A truncated main image is refused even when an EXIF thumbnail ahead of
    /// it carries a complete end-of-image marker of its own.
    #[test]
    fn a_thumbnail_does_not_hide_a_truncated_image() {
        let (_, main) = SOURCES[0];
        let (_, thumbnail) = SOURCES[4];
        let length = u16::try_from(thumbnail.len() + 8).unwrap().to_be_bytes();
        let with_thumbnail = [
            &main[..2],
            &[0xff, 0xe1, length[0], length[1]][..],
            b"Exif\0\0",
            thumbnail,
            &main[2..],
        ]
        .concat();
        assert!(
            decode_image(&with_thumbnail).is_ok(),
            "the whole file decodes"
        );

        let truncated = &with_thumbnail[..with_thumbnail.len() * 3 / 4];
        let error = decode_image(truncated).expect_err("the main image is cut short");
        assert!(error.to_string().contains("truncated JPEG"), "{error}");
        assert!(decode_image_like_pillow(&with_thumbnail).is_ok());
        assert!(decode_image_like_pillow(truncated).is_err());
    }
}
