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
//! JPEG decode that matches Pillow's bit for bit, for the models whose MAX
//! reference decodes with Pillow and is pinned to it (MiniMax-M3).
//!
//! Pillow decodes with libjpeg-turbo at its defaults: the accurate integer
//! IDCT (`JDCT_ISLOW`), fancy (triangle-filter) chroma upsampling, and
//! libjpeg's fixed-point YCbCr-to-RGB tables. zune-jpeg, which `image` uses,
//! has its own IDCT, upsampler and color tables, so its pixels differ by up
//! to 4 levels on ordinary 4:2:0 photos. This decodes with the same
//! decompressor, libjpeg-turbo's as vendored by `mozjpeg-sys` (built from C
//! with `cc`, as `openh264` is), set up as Pillow's `JpegImagePlugin` and
//! `JpegDecode.c` set it up:
//!
//! - One component decodes to `L`, three to `RGB` (libjpeg converts from the
//!   color space it detects), four to `CMYK`, which Pillow reads as
//!   Adobe-inverted (`CMYK;I`) and `to_rgb` converts with its `cmyk2rgb`.
//!   Any other count is refused, as Pillow refuses it.
//! - EXIF orientation is not applied; neither Pillow nor MAX applies it.
//! - Data that runs out while the header, the scans or the scanlines still
//!   need it is a truncated image, which Pillow refuses unless
//!   `LOAD_TRUNCATED_IMAGES` is set (MAX leaves it off). Running out while
//!   only looking for the end-of-image marker after the last scanline is
//!   not: Pillow ignores that suspension.
//!
//! The vendored decompressor is `MozJPEG` 4's libjpeg-turbo (2.1-era); Pillow
//! ships 3.1. They decode every valid file alike, but 3.x conceals some
//! corrupt data differently (a bad Huffman code, a marker inside a scan), so
//! a damaged JPEG Pillow still decodes can decode to different pixels here.
//!
//! libjpeg reports fatal errors through a callback that must not return; it
//! unwinds out of the C (built with `-fexceptions` by the crate's
//! `unwinding` feature) to [`std::panic::catch_unwind`] here.

use std::{
    ffi::{CStr, c_int, c_ulong, c_void},
    panic::{self, AssertUnwindSafe},
};

use image::{DynamicImage, GrayImage, RgbImage};
use mozjpeg_sys::{
    J_COLOR_SPACE, JDIMENSION, JWRN_JPEG_EOF, jpeg_common_struct, jpeg_create_decompress,
    jpeg_decompress_struct, jpeg_destroy_decompress, jpeg_error_mgr, jpeg_finish_decompress,
    jpeg_mem_src, jpeg_read_header, jpeg_read_scanlines, jpeg_start_decompress, jpeg_std_error,
};

use crate::PreprocessError;

/// What the error callbacks see through `client_data`.
struct Session {
    /// Whether running out of data is still fatal: until the last scanline.
    reading: bool,
}

/// Why a decode stopped, carried by the unwind out of libjpeg.
struct Failure(String);

/// Decodes a JPEG as Pillow's `Image.open(..).load()` does, to `L` or `RGB`
/// pixels (CMYK converted to RGB as `convert("RGB")` converts it).
///
/// # Errors
///
/// [`PreprocessError::Decode`] for anything Pillow refuses: a libjpeg error,
/// a truncated image, or a component count other than 1, 3 or 4.
pub(crate) fn decode_jpeg_like_pillow(bytes: &[u8]) -> Result<DynamicImage, PreprocessError> {
    // SAFETY: zeroed is the documented starting state of both structs;
    // `jpeg_std_error` and `jpeg_create_decompress` fill them in.
    let mut err: Box<jpeg_error_mgr> = Box::new(unsafe { std::mem::zeroed() });
    let mut cinfo: Box<jpeg_decompress_struct> = Box::new(unsafe { std::mem::zeroed() });
    let mut session = Session { reading: true };
    // SAFETY: `err` is boxed and outlives `cinfo`'s use of it.
    unsafe {
        jpeg_std_error(&mut err);
        err.error_exit = Some(error_exit);
        err.emit_message = Some(emit_message);
    }
    cinfo.common.err = &raw mut *err;
    // `jpeg_create_decompress` keeps `err` and `client_data`, so the
    // callbacks see the session from the start.
    cinfo.common.client_data = (&raw mut session).cast::<c_void>();
    let decoded = panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `cinfo` holds a live error manager and session, and
        // `bytes` outlives the decode.
        unsafe {
            jpeg_create_decompress(&raw mut *cinfo);
            decode(&mut cinfo, bytes)
        }
    }));
    // SAFETY: destroying a decompressor that failed anywhere, even in its
    // creation, is libjpeg's documented recovery; it is not used after this.
    unsafe { jpeg_destroy_decompress(&mut cinfo) };
    match decoded {
        Ok(image) => image,
        Err(payload) => Err(PreprocessError::Decode(
            match payload.downcast::<Failure>() {
                Ok(failure) => failure.0,
                Err(other) => panic::resume_unwind(other),
            },
        )),
    }
}

/// # Safety
///
/// `cinfo` is a created decompressor whose `client_data` is a [`Session`].
unsafe fn decode(
    cinfo: &mut jpeg_decompress_struct,
    bytes: &[u8],
) -> Result<DynamicImage, PreprocessError> {
    // SAFETY: the caller's contract; libjpeg reads `bytes` only during the
    // calls below.
    unsafe {
        jpeg_mem_src(cinfo, bytes.as_ptr(), bytes.len() as c_ulong);
        jpeg_read_header(cinfo, 1);
    }
    let components = cinfo.num_components;
    cinfo.out_color_space = match components {
        1 => J_COLOR_SPACE::JCS_GRAYSCALE,
        3 => J_COLOR_SPACE::JCS_RGB,
        4 => J_COLOR_SPACE::JCS_CMYK,
        n => {
            return Err(PreprocessError::Decode(format!(
                "cannot handle {n}-layer images"
            )));
        }
    };
    // SAFETY: as above.
    unsafe { jpeg_start_decompress(cinfo) };
    let (width, height) = (cinfo.output_width as usize, cinfo.output_height as usize);
    let channels = usize::try_from(cinfo.output_components).expect("libjpeg reports 1, 3 or 4");
    let row_len = width * channels;
    let mut pixels = vec![0u8; row_len * height];
    while (cinfo.output_scanline as usize) < height {
        let row = cinfo.output_scanline as usize;
        let mut rows = [pixels[row * row_len..].as_mut_ptr()];
        // SAFETY: one row of `row_len` bytes at `row`, which is in bounds.
        // A memory source never suspends, so each call reads its row.
        let read = unsafe { jpeg_read_scanlines(cinfo, rows.as_mut_ptr(), 1 as JDIMENSION) };
        if read == 0 {
            return Err(PreprocessError::Decode(
                "JPEG: the decoder returned no scanline".to_owned(),
            ));
        }
    }
    // SAFETY: the caller's contract.
    unsafe {
        (*cinfo.common.client_data.cast::<Session>()).reading = false;
        jpeg_finish_decompress(cinfo);
    }
    let (width, height) = (cinfo.output_width, cinfo.output_height);
    let image = match components {
        1 => DynamicImage::ImageLuma8(
            GrayImage::from_raw(width, height, pixels).expect("one byte per pixel"),
        ),
        3 => DynamicImage::ImageRgb8(
            RgbImage::from_raw(width, height, pixels).expect("three bytes per pixel"),
        ),
        _ => DynamicImage::ImageRgb8(cmyk_to_rgb_like_pillow(width, height, &pixels)),
    };
    Ok(image)
}

/// Pillow's `CMYK;I` unpack (every channel inverted, the Adobe convention it
/// assumes for every four-component JPEG) then `convert("RGB")`'s
/// `cmyk2rgb`: `255 - k - c * (255 - k) / 255` per channel, rounded as
/// `MULDIV255`.
fn cmyk_to_rgb_like_pillow(width: u32, height: u32, raw: &[u8]) -> RgbImage {
    let mut rgb = Vec::with_capacity(raw.len() / 4 * 3);
    for px in raw.as_chunks::<4>().0 {
        // After the inversion, 255 - k is the raw K byte.
        let not_k = u32::from(px[3]);
        for &raw_c in &px[..3] {
            let c = 255 - u32::from(raw_c);
            let t = c * not_k + 128;
            let muldiv = ((t >> 8) + t) >> 8;
            rgb.push(u8::try_from(not_k.saturating_sub(muldiv)).unwrap_or(0));
        }
    }
    RgbImage::from_raw(width, height, rgb).expect("three bytes per pixel")
}

/// libjpeg's fatal-error callback: unwinds with the formatted message.
unsafe extern "C-unwind" fn error_exit(cinfo: &mut jpeg_common_struct) {
    let message = format!("JPEG: {}", formatted_message(cinfo));
    panic::resume_unwind(Box::new(Failure(message)));
}

/// libjpeg's message callback, which sees every warning. All are ignored, as
/// Pillow ignores them, but the data running out before the last scanline.
unsafe extern "C-unwind" fn emit_message(cinfo: &mut jpeg_common_struct, level: c_int) {
    // SAFETY: libjpeg passes the decompressor `decode_jpeg_like_pillow` set
    // up, whose `err` and `client_data` are live.
    let (code, reading) = unsafe {
        (
            (*cinfo.err).msg_code,
            (*cinfo.client_data.cast::<Session>()).reading,
        )
    };
    if level < 0 && code == JWRN_JPEG_EOF as c_int && reading {
        panic::resume_unwind(Box::new(Failure(
            "truncated JPEG: the data ends before the image does".to_owned(),
        )));
    }
}

fn formatted_message(cinfo: &mut jpeg_common_struct) -> String {
    type Writes = unsafe extern "C-unwind" fn(&mut jpeg_common_struct, &mut [u8; 80]);
    let mut buffer = [0u8; 80];
    // SAFETY: `err` is live. `format_message` writes a NUL-terminated string
    // of at most JMSG_LENGTH_MAX (80) bytes; the binding types the buffer
    // `&[u8; 80]`, so the pointer is retyped to the `&mut` it is used as.
    unsafe {
        let err = &*cinfo.err;
        let Some(format) = err.format_message else {
            return format!("libjpeg message {}", err.msg_code);
        };
        let format = std::mem::transmute::<
            unsafe extern "C-unwind" fn(&mut jpeg_common_struct, &[u8; 80]),
            Writes,
        >(format);
        format(cinfo, &mut buffer);
    }
    CStr::from_bytes_until_nul(&buffer).map_or_else(
        |_| "unreadable libjpeg message".to_owned(),
        |message| message.to_string_lossy().into_owned(),
    )
}
