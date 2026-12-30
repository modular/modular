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
//! Header-only image dimension reading.
//!
//! Returns the raw `(width, height)` MAX Serve's PIL path sees. MAX decodes with
//! `Image.open(BytesIO(bytes))` and reads `.size` without applying EXIF
//! orientation (it never calls `exif_transpose`), uses the first frame of a
//! multi-frame image, and reads dimensions before any resize. The dimensions
//! feed the model's layout stage, which applies its resize and derives
//! `token_count`.
//!
//! Only formats whose `imagesize` reading is verified to equal PIL's `.size`
//! are accepted: JPEG, PNG, GIF, WebP, BMP, TIFF. These carry no orientation
//! swap in `imagesize`, matching PIL's no-`exif_transpose` behavior. Other
//! recognized formats are rejected ([`DecodeError::Unsupported`]) so the caller
//! routes that image media-blind. HEIF/AVIF in particular must NOT be trusted:
//! `imagesize` swaps width/height for the HEIF `irot` rotation box, which would
//! diverge from MAX's dimensions and silently mis-route a rotated HEIC.

use imagesize::{ImageType, blob_size, image_type};

/// Why an image's dimensions could not be read from its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The bytes are not a recognized image, or the header is truncated.
    Unreadable,
    /// The format is recognized but not on the allow-list of formats whose
    /// header dimensions are verified to match MAX's PIL `.size` (for example
    /// HEIF/AVIF, where `imagesize` applies an orientation swap MAX does not).
    Unsupported,
    /// A dimension was zero or did not fit in `u32`.
    InvalidDimension,
}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DecodeError::Unreadable => f.write_str("unreadable image header"),
            DecodeError::Unsupported => f.write_str("unsupported image format for routing"),
            DecodeError::InvalidDimension => f.write_str("invalid image dimension"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// The container an image arrived in — the allow-list from the module docs,
/// and nothing else.
///
/// Owned here rather than re-exported from `imagesize`: these six are the
/// formats this crate is willing to speak for, and handing out the
/// dependency's enum would make every other format it happens to recognize
/// part of the public API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    /// JFIF/EXIF JPEG.
    Jpeg,
    /// PNG.
    Png,
    /// GIF, first frame only.
    Gif,
    /// WebP, lossy or lossless.
    Webp,
    /// Windows BMP.
    Bmp,
    /// Baseline TIFF.
    Tiff,
}

impl ImageFormat {
    /// Stable lowercase name, for a metric attribute or a log line.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            ImageFormat::Jpeg => "jpeg",
            ImageFormat::Png => "png",
            ImageFormat::Gif => "gif",
            ImageFormat::Webp => "webp",
            ImageFormat::Bmp => "bmp",
            ImageFormat::Tiff => "tiff",
        }
    }
}

/// Reads an image's container from its encoded header.
///
/// The same allow-list gate [`image_dimensions`] applies, without the
/// dimension read: a recognized format that is not on it returns
/// [`DecodeError::Unsupported`] rather than a value, so a caller cannot
/// attribute anything to a format this crate does not vouch for.
///
/// # Errors
/// [`DecodeError::Unreadable`] for bytes that are not a recognized image,
/// [`DecodeError::Unsupported`] for a recognized format off the allow-list.
pub fn image_format(bytes: &[u8]) -> Result<ImageFormat, DecodeError> {
    match image_type(bytes).map_err(|_| DecodeError::Unreadable)? {
        ImageType::Jpeg => Ok(ImageFormat::Jpeg),
        ImageType::Png => Ok(ImageFormat::Png),
        ImageType::Gif => Ok(ImageFormat::Gif),
        ImageType::Webp => Ok(ImageFormat::Webp),
        ImageType::Bmp => Ok(ImageFormat::Bmp),
        ImageType::Tiff => Ok(ImageFormat::Tiff),
        _ => Err(DecodeError::Unsupported),
    }
}

/// Reads an image's `(width, height)` from its encoded header, matching the raw
/// dimensions MAX's PIL path reports: no EXIF orientation, first frame only.
/// Only the verified format allow-list is accepted (see the module docs); other
/// recognized formats return [`DecodeError::Unsupported`]. A zero dimension is
/// rejected so it never reaches the layout math.
pub fn image_dimensions(bytes: &[u8]) -> Result<(u32, u32), DecodeError> {
    image_format(bytes)?;
    let size = blob_size(bytes).map_err(|_| DecodeError::Unreadable)?;
    let width = u32::try_from(size.width).map_err(|_| DecodeError::InvalidDimension)?;
    let height = u32::try_from(size.height).map_err(|_| DecodeError::InvalidDimension)?;
    if width == 0 || height == 0 {
        return Err(DecodeError::InvalidDimension);
    }
    Ok((width, height))
}

/// Builds a minimal valid PNG: an 8-byte signature then an IHDR chunk whose
/// first 8 data bytes are width and height (big-endian). Enough for imagesize's
/// header-only read; the crate's tests share it as the canonical image fixture.
#[cfg(test)]
pub(crate) fn png(w: u32, h: u32) -> Vec<u8> {
    let mut v = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    v.extend_from_slice(&[0, 0, 0, 13]); // IHDR length
    v.extend_from_slice(b"IHDR");
    v.extend_from_slice(&w.to_be_bytes());
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&[8, 2, 0, 0, 0]); // bit depth, color type, compression, filter, interlace
    v.extend_from_slice(&[0, 0, 0, 0]); // CRC (not validated by imagesize)
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal GIF: "GIF89a" then the logical-screen width/height (little-endian).
    fn gif(w: u16, h: u16) -> Vec<u8> {
        let mut v = Vec::from(*b"GIF89a");
        v.extend_from_slice(&w.to_le_bytes());
        v.extend_from_slice(&h.to_le_bytes());
        v.extend_from_slice(&[0, 0, 0]); // packed fields, background, aspect ratio
        v
    }

    #[test]
    fn reads_png_dimensions() {
        assert_eq!(image_dimensions(&png(800, 600)), Ok((800, 600)));
    }

    #[test]
    fn reads_gif_dimensions_little_endian() {
        assert_eq!(image_dimensions(&gif(64, 48)), Ok((64, 48)));
    }

    #[test]
    fn rejects_zero_dimension() {
        assert_eq!(
            image_dimensions(&png(0, 10)),
            Err(DecodeError::InvalidDimension)
        );
    }

    #[test]
    fn unrecognized_bytes_are_unreadable() {
        assert_eq!(
            image_dimensions(b"not an image at all"),
            Err(DecodeError::Unreadable)
        );
        assert_eq!(image_dimensions(&[]), Err(DecodeError::Unreadable));
    }

    #[test]
    fn truncated_png_header_is_unreadable() {
        let full = png(10, 10);
        assert_eq!(image_dimensions(&full[..12]), Err(DecodeError::Unreadable));
    }

    // A minimal ISOBMFF ftyp box with the avif brand: enough for imagesize to
    // recognize HEIF/AVIF, which we reject because imagesize applies the irot
    // orientation swap that MAX's PIL path does not.
    fn avif_header() -> Vec<u8> {
        let mut v = vec![0, 0, 0, 0x18]; // ftyp box size = 24
        v.extend_from_slice(b"ftyp");
        v.extend_from_slice(b"avif"); // major brand
        v.extend_from_slice(&[0, 0, 0, 0]); // minor version
        v.extend_from_slice(b"avifmif1"); // compatible brands, padding to box size
        v
    }

    #[test]
    fn format_reads_the_allow_list_and_refuses_everything_else() {
        assert_eq!(image_format(&png(8, 8)), Ok(ImageFormat::Png));
        assert_eq!(image_format(&gif(8, 8)), Ok(ImageFormat::Gif));
        // Recognized but off the allow-list, and unrecognized: neither may
        // produce a format value for a caller to attribute cost to.
        assert_eq!(image_format(&avif_header()), Err(DecodeError::Unsupported));
        assert_eq!(image_format(b"not an image"), Err(DecodeError::Unreadable));
    }

    #[test]
    fn format_labels_are_the_six_stable_names() {
        let labels: Vec<&str> = [
            ImageFormat::Jpeg,
            ImageFormat::Png,
            ImageFormat::Gif,
            ImageFormat::Webp,
            ImageFormat::Bmp,
            ImageFormat::Tiff,
        ]
        .iter()
        .map(|f| f.label())
        .collect();
        assert_eq!(labels, ["jpeg", "png", "gif", "webp", "bmp", "tiff"]);
    }

    #[test]
    fn heif_avif_is_unsupported_not_trusted() {
        assert_eq!(
            image_dimensions(&avif_header()),
            Err(DecodeError::Unsupported)
        );
    }

    #[test]
    fn recognized_but_unverified_format_is_unsupported() {
        // QOI is a real, detectable format that is not on the verified allow-list.
        let mut qoi = Vec::from(*b"qoif");
        qoi.extend_from_slice(&100u32.to_be_bytes()); // width
        qoi.extend_from_slice(&50u32.to_be_bytes()); // height
        qoi.extend_from_slice(&[3, 0]); // channels, colorspace
        assert_eq!(image_dimensions(&qoi), Err(DecodeError::Unsupported));
    }
}
