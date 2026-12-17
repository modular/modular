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
//! MiniMax-M3's request-side vision contract beyond the resize itself: the
//! prompt spans, the per-part size hints an `OpenAI` request carries, and the
//! content-key tier those hints fold in.
//!
//! The hint rules are MAX Serve's, applied once by the orchestrator so the
//! engine receives a resolved [`LayoutHint`]:
//!
//! - **Coercion** (`max/python/max/serve/router/openai_routes.py`,
//!   `_coerce_positive_int`, `_coerce_positive_float`, `_coerce_optional_str`):
//!   a missing field, `null`, a boolean, a non-numeric value or a non-positive
//!   number counts as absent. Numeric strings parse as Python's `int()` and
//!   `float()` do, and an integer field truncates a JSON float.
//! - **Resolution** (`max_private/minimax_m3/vision/video_validation.py`,
//!   `resolve_max_long_side_pixel`): an explicit `max_long_side_pixel` wins
//!   and `detail` is then ignored; otherwise `detail` maps to its modality's
//!   tier, and an unknown `detail` is an error.
//! - **Validation** (`max_private/minimax_m3/vision_processor.py`): the
//!   resolved long side must be a multiple of 28 in `[150, 3584]`, and a
//!   video's `fps` must be in `[0.2, 5]`. Both are errors, not ignored.
//!   `max_frames` is coerced and otherwise ignored.
//!
//! A resolved value equal to the modality default is normalized away, so the
//! default layout has one wire form and one content key.
//!
//! Mach-only: mammoth's `rust/multimodal` has no counterpart, which keeps this
//! file out of the byte-identical sync set (`video.rs`, `content_key.rs`).
//! `tests/minimax_m3_max_parity.rs` pins it against goldens generated from
//! MAX's own code.

use std::fmt;

use crate::{Profile, ResizeStrategy, span::SpanSpec};

pub mod video;

/// MiniMax-M3's registry name (`crate::profile`).
pub const PROFILE_NAME: &str = "minimax-m3";

/// `]<]image[>[`, the image placeholder (`config.json` `image_token_index`).
pub const IMAGE_TOKEN_ID: i32 = 200_025;
/// `]<]video[>[`, the video placeholder (`config.json` `video_token_index`).
pub const VIDEO_TOKEN_ID: i32 = 200_026;
/// `]<]start of image[>[`, which MAX's tokenizer puts before every image run
/// and every video frame-group run.
pub const BEGIN_OF_IMAGE_ID: i32 = 200_029;
/// `]<]end of image[>[`, which closes every image run and video frame-group
/// run. The vocabulary's begin/end-of-video tokens (200031/200032) are unused.
pub const END_OF_IMAGE_ID: i32 = 200_030;

/// One image's prompt span: begin marker, `N` image placeholders, end marker.
/// MAX's tokenizer inserts the markers (`expand_image_placeholders`); the chat
/// template renders the bare placeholder.
pub const IMAGE_SPAN: SpanSpec = SpanSpec {
    image_token_id: IMAGE_TOKEN_ID,
    begin_marker: Some(BEGIN_OF_IMAGE_ID),
    end_marker: Some(END_OF_IMAGE_ID),
};

/// One video frame group's prompt span: the image markers around `N` video
/// placeholders (`expand_video_placeholders`). A clip repeats it once per
/// temporal group, each preceded by a timestamp label in plain text.
pub const VIDEO_SPAN: SpanSpec = SpanSpec {
    image_token_id: VIDEO_TOKEN_ID,
    begin_marker: Some(BEGIN_OF_IMAGE_ID),
    end_marker: Some(END_OF_IMAGE_ID),
};

/// Image long side without a hint (`IMAGE_DEFAULT_MAX_LONG_SIDE_PIXEL`).
pub const IMAGE_DEFAULT_LONG_SIDE: u32 = 2016;
/// Video frame long side without a hint (`VIDEO_DEFAULT_MAX_LONG_SIDE_PIXEL`).
pub const VIDEO_DEFAULT_LONG_SIDE: u32 = 672;
/// Video sampling rate without a hint, in frames per second.
pub const DEFAULT_FPS: f32 = 1.0;
/// Inclusive bounds on a long-side hint (`MAX_LONG_SIDE_RANGE`).
pub const LONG_SIDE_RANGE: (u32, u32) = (150, 3584);
/// A long-side hint must be a multiple of this (patch 14 x merge 2).
pub const LONG_SIDE_MULTIPLE: u32 = 28;
/// Inclusive bounds on a requested video fps (`FPS_MIN`, `FPS_MAX`).
pub const FPS_RANGE: (f64, f64) = (0.2, 5.0);
/// `detail` tiers for an image part (`IMAGE_DETAIL_LONG_SIDE`).
pub const IMAGE_DETAIL_TIERS: [(&str, u32); 4] = [
    ("low", 672),
    ("default", IMAGE_DEFAULT_LONG_SIDE),
    ("high", 3584),
    ("auto", IMAGE_DEFAULT_LONG_SIDE),
];
/// `detail` tiers for a video part (`VIDEO_DETAIL_LONG_SIDE`).
pub const VIDEO_DETAIL_TIERS: [(&str, u32); 4] = [
    ("low", 504),
    ("default", VIDEO_DEFAULT_LONG_SIDE),
    ("high", 1288),
    ("auto", VIDEO_DEFAULT_LONG_SIDE),
];

/// Python's default `sys.get_int_max_str_digits()`: `int()` raises
/// `ValueError` for a longer decimal string, which coercion reads as absent.
const PYTHON_INT_MAX_STR_DIGITS: usize = 4300;

/// The zero of every run of Unicode decimal digits (category `Nd`) outside
/// ASCII, from Python 3.14's `unicodedata` (Unicode 16.0). Each run is ten
/// consecutive code points, 0 to 9, which Unicode guarantees for `Nd`.
/// Python's `int()` and `float()` accept these digits; an older Python knows
/// only the runs its Unicode version has.
const UNICODE_DIGIT_ZEROS: [u32; 75] = [
    0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66, 0xDE6,
    0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50,
    0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
    0x104A0, 0x10D30, 0x10D40, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0,
    0x11650, 0x116C0, 0x116D0, 0x116DA, 0x11730, 0x118E0, 0x11950, 0x11BF0, 0x11C50, 0x11D50,
    0x11DA0, 0x11F50, 0x16130, 0x16A60, 0x16AC0, 0x16B50, 0x16D70, 0x1CCF0, 0x1D7CE, 0x1D7D8,
    0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1, 0x1E950, 0x1FBF0,
];

/// Which media a hint belongs to: the two have different defaults, tiers and
/// fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    /// A still image (`image_url` part).
    Image,
    /// A video clip (`video_url` part).
    Video,
}

/// One content-part field as the request's JSON carried it, before MAX's
/// coercion. A missing field and JSON `null` are [`HintValue::Absent`], a
/// JSON integer is [`HintValue::Int`], any other JSON number is
/// [`HintValue::Float`], and arrays and objects are [`HintValue::Other`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HintValue<'a> {
    /// Missing or `null`.
    Absent,
    /// `true` or `false`.
    Bool(bool),
    /// A JSON number without a fraction or exponent.
    Int(i128),
    /// Any other JSON number.
    Float(f64),
    /// A JSON string.
    Str(&'a str),
    /// An array or an object.
    Other,
}

/// The hint fields of one `image_url` part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageHintFields<'a> {
    /// `image_url.detail`.
    pub detail: HintValue<'a>,
    /// `image_url.max_long_side_pixel`.
    pub max_long_side_pixel: HintValue<'a>,
}

/// The hint fields of one `video_url` part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoHintFields<'a> {
    /// `video_url.fps`.
    pub fps: HintValue<'a>,
    /// `video_url.max_frames`, accepted and ignored as MAX does: its sampler
    /// has no frame cap.
    pub max_frames: HintValue<'a>,
    /// `video_url.detail`.
    pub detail: HintValue<'a>,
    /// `video_url.max_long_side_pixel`.
    pub max_long_side_pixel: HintValue<'a>,
}

/// A resolved per-item layout hint: what the orchestrator sends and the
/// engine lays the item out with. `None` in a field means the modality
/// default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayoutHint {
    /// The long-side limit in pixels, a multiple of 28 in `[150, 3584]`, when
    /// it differs from the modality default.
    pub max_long_side: Option<u32>,
    /// The video sampling rate in frames per second, in `[0.2, 5]`, when it
    /// differs from [`DEFAULT_FPS`]. Always `None` for an image.
    pub fps: Option<f32>,
}

/// Why a hint cannot be served. The first three are MAX's 400s; `FpsOnImage`
/// guards the wire, where MAX has no counterpart.
#[derive(Clone, Debug, PartialEq)]
pub enum HintError {
    /// `detail` named no tier of the part's modality.
    UnknownDetail {
        /// The part's modality, which picks the tier table.
        kind: MediaKind,
        /// The `detail` string as sent.
        detail: String,
    },
    /// The resolved long side is not a multiple of 28 in `[150, 3584]`.
    /// Values past `u64::MAX` saturate.
    LongSideOutOfRange(u64),
    /// The requested fps is outside `[0.2, 5]`.
    FpsOutOfRange(f64),
    /// An image hint carried an fps.
    FpsOnImage,
}

impl fmt::Display for HintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Both modalities' tier tables have these names.
            HintError::UnknownDetail { detail, .. } => write!(
                f,
                "detail must be one of ['auto', 'default', 'high', 'low'], got {detail:?}"
            ),
            HintError::LongSideOutOfRange(v) => write!(
                f,
                "max_long_side_pixel must be a multiple of {LONG_SIDE_MULTIPLE} in [{}, {}], got {v}",
                LONG_SIDE_RANGE.0, LONG_SIDE_RANGE.1
            ),
            HintError::FpsOutOfRange(v) => write!(
                f,
                "fps must be in [{}, {}], got {v}",
                FPS_RANGE.0, FPS_RANGE.1
            ),
            HintError::FpsOnImage => f.write_str("an image takes no fps hint"),
        }
    }
}

impl std::error::Error for HintError {}

/// Resolves an `image_url` part's hints the way MAX does.
///
/// # Errors
///
/// [`HintError::UnknownDetail`] for a `detail` string that names no image
/// tier (consulted only when `max_long_side_pixel` coerces to absent), and
/// [`HintError::LongSideOutOfRange`] for an explicit long side that is not a
/// multiple of 28 in `[150, 3584]`.
pub fn resolve_image_hint(fields: &ImageHintFields<'_>) -> Result<LayoutHint, HintError> {
    let long_side = resolve_image_long_side(fields)?;
    Ok(LayoutHint {
        max_long_side: non_default_long_side(MediaKind::Image, long_side),
        fps: None,
    })
}

/// The tier MAX folds into an image part's content key (`_image_size_tier`):
/// the long side its hints resolve to, the default included, or 0 when they
/// resolve to none.
///
/// Mach's tier, [`LayoutHint::content_key_tier`], normalizes the default away,
/// so the two differ only for a part that asks for the default long side.
///
/// # Errors
///
/// As [`resolve_image_hint`].
pub fn max_image_tier(fields: &ImageHintFields<'_>) -> Result<u64, HintError> {
    Ok(resolve_image_long_side(fields)?.unwrap_or(0))
}

/// An `image_url` part's validated long side, before normalization.
fn resolve_image_long_side(fields: &ImageHintFields<'_>) -> Result<Option<u64>, HintError> {
    let long_side = resolve_long_side(
        MediaKind::Image,
        coerce_str(fields.detail),
        coerce_positive_int(fields.max_long_side_pixel),
    )?;
    if let Some(v) = long_side {
        validate_long_side(v)?;
    }
    Ok(long_side)
}

/// Resolves a `video_url` part's hints the way MAX does. Checks run in MAX's
/// order: `detail`, then `fps`, then the long side.
///
/// # Errors
///
/// [`HintError::UnknownDetail`] for a `detail` that names no video tier,
/// [`HintError::FpsOutOfRange`] for a positive fps outside `[0.2, 5]`, and
/// [`HintError::LongSideOutOfRange`] as for an image.
pub fn resolve_video_hint(fields: &VideoHintFields<'_>) -> Result<LayoutHint, HintError> {
    let long_side = resolve_long_side(
        MediaKind::Video,
        coerce_str(fields.detail),
        coerce_positive_int(fields.max_long_side_pixel),
    )?;
    let fps = coerce_positive_float(fields.fps).unwrap_or(f64::from(DEFAULT_FPS));
    validate_fps(fps)?;
    if let Some(v) = long_side {
        validate_long_side(v)?;
    }
    // Validated in f64, as MAX does, before narrowing to the wire's f32: the
    // narrowing is monotonic and maps 0.2 and 5.0 inside the range, so
    // `validate` on the receiving side accepts every value accepted here.
    let fps = fps as f32;
    Ok(LayoutHint {
        max_long_side: non_default_long_side(MediaKind::Video, long_side),
        fps: (fps != DEFAULT_FPS).then_some(fps),
    })
}

/// Whether items laid out under `profile` may carry a [`LayoutHint`]: whether
/// its images size by a long side, the branch a hint moves. Only
/// MiniMax-M3's do: every other family has one layout per item, so the
/// engine refuses a hint for it rather than ignore one the router should
/// never have sent. Read from the layout, not the name, so a profile parsed
/// from an artifact answers as the registry's does.
#[must_use]
pub fn takes_layout_hints(profile: &Profile) -> bool {
    matches!(
        profile.vision().strategy,
        ResizeStrategy::SmartResize {
            default_max_long_side_pixel: 1..,
            ..
        }
    )
}

impl LayoutHint {
    /// The default layout: no hint.
    pub const NONE: LayoutHint = LayoutHint {
        max_long_side: None,
        fps: None,
    };

    /// Checks a hint received over the wire: the ranges [`resolve_image_hint`]
    /// and [`resolve_video_hint`] guarantee, and no fps on an image. A hint
    /// equal to the default passes; [`content_key_tier`](Self::content_key_tier)
    /// normalizes it.
    ///
    /// # Errors
    ///
    /// [`HintError::LongSideOutOfRange`], [`HintError::FpsOutOfRange`] or
    /// [`HintError::FpsOnImage`].
    pub fn validate(&self, kind: MediaKind) -> Result<(), HintError> {
        if let Some(v) = self.max_long_side {
            validate_long_side(u64::from(v))?;
        }
        match (kind, self.fps) {
            (MediaKind::Image, Some(_)) => Err(HintError::FpsOnImage),
            (MediaKind::Video, Some(fps)) => validate_fps(f64::from(fps)),
            (_, None) => Ok(()),
        }
    }

    /// This hint with fields equal to the modality default cleared.
    #[must_use]
    pub fn normalized(&self, kind: MediaKind) -> LayoutHint {
        LayoutHint {
            max_long_side: self.max_long_side.filter(|&v| v != default_long_side(kind)),
            fps: self.fps.filter(|&fps| fps != DEFAULT_FPS),
        }
    }

    /// The long side the item is laid out at.
    #[must_use]
    pub fn long_side(&self, kind: MediaKind) -> u32 {
        self.max_long_side.unwrap_or(default_long_side(kind))
    }

    /// The sampling rate a clip is walked at.
    #[must_use]
    pub fn fps_or_default(&self) -> f32 {
        self.fps.unwrap_or(DEFAULT_FPS)
    }

    /// The sampling rate as the `f64` MAX walks a clip at.
    ///
    /// The wire narrows the requested fps to `f32`. The shortest decimal that
    /// names that `f32` parses back to the `f64` Python read from the request
    /// whenever the request wrote a decimal of at most six significant digits
    /// (0.3, 2.5, 0.25), so MAX's sampler and its fps-above-native check see
    /// the same value. Both sides of the wire lay a clip out from this, so
    /// they agree even where it differs from what the request wrote.
    #[must_use]
    pub fn sampling_fps(&self) -> f64 {
        let fps = self.fps_or_default();
        fps.to_string().parse().unwrap_or(f64::from(fps))
    }

    /// The long side as [`Profile::image_layout`](crate::Profile::image_layout)
    /// takes it: `None` lets the profile apply its default.
    #[must_use]
    pub fn max_long_side_pixel(&self) -> Option<i64> {
        self.max_long_side.map(i64::from)
    }

    /// The tier folded into the item's `content_key`.
    ///
    /// `0` for the default layout, so a hint-free item keys as it always has;
    /// the long side for a hinted image; and for a hinted clip the f32 fps
    /// bits and the long side packed under a set top bit, which no image tier
    /// reaches. Every value is a function of the normalized hint, so the two
    /// sides agree whether or not the sender normalized, and the packing is
    /// injective, so two layouts never share a tier. MAX keys an image at
    /// [`max_image_tier`] instead, and a clip by its own tuple.
    #[must_use]
    pub fn content_key_tier(&self, kind: MediaKind) -> u64 {
        let hint = self.normalized(kind);
        let long_side = u64::from(hint.max_long_side.unwrap_or(0));
        match kind {
            MediaKind::Image => long_side,
            MediaKind::Video if hint == LayoutHint::NONE => 0,
            MediaKind::Video => {
                let fps_bits = u64::from(hint.fps.map_or(0, f32::to_bits));
                1 << 63 | fps_bits << 32 | long_side
            }
        }
    }
}

fn default_long_side(kind: MediaKind) -> u32 {
    match kind {
        MediaKind::Image => IMAGE_DEFAULT_LONG_SIDE,
        MediaKind::Video => VIDEO_DEFAULT_LONG_SIDE,
    }
}

fn non_default_long_side(kind: MediaKind, long_side: Option<u64>) -> Option<u32> {
    // Validated, so it fits.
    long_side
        .map(|v| v as u32)
        .filter(|&v| v != default_long_side(kind))
}

/// `resolve_max_long_side_pixel`: the explicit hint wins without looking at
/// `detail`.
fn resolve_long_side(
    kind: MediaKind,
    detail: Option<&str>,
    explicit: Option<u64>,
) -> Result<Option<u64>, HintError> {
    if explicit.is_some() {
        return Ok(explicit);
    }
    let Some(detail) = detail else {
        return Ok(None);
    };
    let tiers = match kind {
        MediaKind::Image => &IMAGE_DETAIL_TIERS,
        MediaKind::Video => &VIDEO_DETAIL_TIERS,
    };
    tiers
        .iter()
        .find(|(name, _)| *name == detail)
        .map(|&(_, long_side)| Some(u64::from(long_side)))
        .ok_or_else(|| HintError::UnknownDetail {
            kind,
            detail: detail.to_owned(),
        })
}

pub(crate) fn validate_long_side(v: u64) -> Result<(), HintError> {
    let (lo, hi) = LONG_SIDE_RANGE;
    if (u64::from(lo)..=u64::from(hi)).contains(&v)
        && v.is_multiple_of(u64::from(LONG_SIDE_MULTIPLE))
    {
        Ok(())
    } else {
        Err(HintError::LongSideOutOfRange(v))
    }
}

pub(crate) fn validate_fps(fps: f64) -> Result<(), HintError> {
    if (FPS_RANGE.0..=FPS_RANGE.1).contains(&fps) {
        Ok(())
    } else {
        Err(HintError::FpsOutOfRange(fps))
    }
}

/// `_coerce_optional_str`.
fn coerce_str(value: HintValue<'_>) -> Option<&str> {
    match value {
        HintValue::Str(s) => Some(s),
        _ => None,
    }
}

/// `_coerce_positive_int`: `int(value)` when it is positive, else absent.
/// Magnitudes past `u64::MAX` saturate; they fail validation either way.
fn coerce_positive_int(value: HintValue<'_>) -> Option<u64> {
    match value {
        HintValue::Absent | HintValue::Bool(_) | HintValue::Other => None,
        HintValue::Int(i) => (i > 0).then(|| u64::try_from(i).unwrap_or(u64::MAX)),
        // `int()` truncates toward zero and rejects NaN. It raises
        // OverflowError on an infinity, which no JSON parser produces; +inf
        // is read as the huge positive int it stands for (`as` saturates).
        HintValue::Float(f) => (f >= 1.0).then(|| f.trunc() as u64),
        HintValue::Str(s) => parse_python_int(s).filter(|&v| v > 0),
    }
}

/// `_coerce_positive_float`: `float(value)` when it is positive, else absent.
fn coerce_positive_float(value: HintValue<'_>) -> Option<f64> {
    let v = match value {
        HintValue::Absent | HintValue::Bool(_) | HintValue::Other => return None,
        // Python's int-to-float conversion rounds to nearest, ties to even,
        // as `as` does.
        HintValue::Int(i) => i as f64,
        HintValue::Float(f) => f,
        HintValue::Str(s) => parse_python_float(s)?,
    };
    (v > 0.0).then_some(v)
}

/// Python's first step for `int(str)` and `float(str)`
/// (`_PyUnicode_TransformDecimalAndSpaceToASCII`): ASCII passes through,
/// other whitespace becomes a space, other decimal digits become their ASCII
/// digit, and anything else makes the string invalid. Then the ASCII
/// whitespace both functions skip is trimmed from the ends.
fn python_numeric_ascii(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c);
        } else if c.is_whitespace() {
            out.push(' ');
        } else {
            out.push(unicode_decimal(c)?);
        }
    }
    Some(out.trim_matches(c_isspace).to_owned())
}

/// C's `isspace`, which Python applies once the string is ASCII. Unlike
/// `char::is_ascii_whitespace` it includes the vertical tab; like it, it
/// excludes the 0x1C-0x1F separators that `str.isspace` counts.
fn c_isspace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

fn unicode_decimal(c: char) -> Option<char> {
    let cp = u32::from(c);
    let i = UNICODE_DIGIT_ZEROS.partition_point(|&zero| zero <= cp);
    let zero = UNICODE_DIGIT_ZEROS[i.checked_sub(1)?];
    let digit = cp - zero;
    (digit < 10).then(|| char::from(b'0' + digit as u8))
}

/// Whether every `_` in `s` sits between two ASCII digits, the only place
/// Python's `int()` and `float()` accept one.
fn underscores_between_digits(s: &str) -> bool {
    let b = s.as_bytes();
    b.iter().enumerate().all(|(i, &c)| {
        c != b'_'
            || (i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit))
    })
}

/// `int(s)` for a base-10 string: `None` where Python raises `ValueError`,
/// else the value saturated to `u64`, or `Some(0)` for a non-positive one.
fn parse_python_int(s: &str) -> Option<u64> {
    let s = python_numeric_ascii(s)?;
    let (negative, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s.as_str()),
    };
    if digits.is_empty()
        || !digits.bytes().all(|c| c.is_ascii_digit() || c == b'_')
        || !underscores_between_digits(digits)
    {
        return None;
    }
    let count = digits.bytes().filter(u8::is_ascii_digit).count();
    if count > PYTHON_INT_MAX_STR_DIGITS {
        return None;
    }
    let magnitude = digits
        .bytes()
        .filter(u8::is_ascii_digit)
        .fold(0u64, |acc, d| {
            acc.saturating_mul(10).saturating_add(u64::from(d - b'0'))
        });
    Some(if negative { 0 } else { magnitude })
}

/// `float(s)`: `None` where Python raises `ValueError`. Past the whitespace,
/// digit and underscore rules, Rust's float grammar is Python's: an optional
/// sign, then `inf`, `infinity` or `nan` in any case, or decimal digits with
/// an optional point and exponent. Neither takes hex.
fn parse_python_float(s: &str) -> Option<f64> {
    let s = python_numeric_ascii(s)?;
    if !underscores_between_digits(&s) {
        return None;
    }
    s.replace('_', "").parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(detail: HintValue<'_>, mlsp: HintValue<'_>) -> Result<LayoutHint, HintError> {
        resolve_image_hint(&ImageHintFields {
            detail,
            max_long_side_pixel: mlsp,
        })
    }

    fn video(
        fps: HintValue<'_>,
        detail: HintValue<'_>,
        mlsp: HintValue<'_>,
    ) -> Result<LayoutHint, HintError> {
        resolve_video_hint(&VideoHintFields {
            fps,
            max_frames: HintValue::Absent,
            detail,
            max_long_side_pixel: mlsp,
        })
    }

    use HintValue::{Absent, Bool, Float, Int, Other, Str};

    fn long_side(v: u32) -> LayoutHint {
        LayoutHint {
            max_long_side: Some(v),
            fps: None,
        }
    }

    #[test]
    fn detail_tiers_resolve_and_default_ones_normalize_away() {
        assert_eq!(image(Str("low"), Absent), Ok(long_side(672)));
        assert_eq!(image(Str("high"), Absent), Ok(long_side(3584)));
        assert_eq!(image(Str("default"), Absent), Ok(LayoutHint::NONE));
        assert_eq!(image(Str("auto"), Absent), Ok(LayoutHint::NONE));
        assert_eq!(video(Absent, Str("low"), Absent), Ok(long_side(504)));
        assert_eq!(video(Absent, Str("high"), Absent), Ok(long_side(1288)));
        assert_eq!(video(Absent, Str("auto"), Absent), Ok(LayoutHint::NONE));
    }

    #[test]
    fn an_explicit_long_side_wins_even_over_an_unknown_detail() {
        assert_eq!(image(Str("ultra"), Int(1008)), Ok(long_side(1008)));
        assert_eq!(image(Str("low"), Int(2016)), Ok(LayoutHint::NONE));
        assert!(matches!(
            image(Str("ultra"), Absent),
            Err(HintError::UnknownDetail { .. })
        ));
        // Tiers are case-sensitive, and a non-string detail is absent.
        assert!(image(Str("High"), Absent).is_err());
        assert_eq!(image(Int(5), Absent), Ok(LayoutHint::NONE));
    }

    #[test]
    fn an_invalid_long_side_is_an_error_but_a_non_positive_one_is_absent() {
        assert_eq!(
            image(Absent, Int(151)),
            Err(HintError::LongSideOutOfRange(151))
        );
        assert_eq!(
            image(Absent, Int(3612)),
            Err(HintError::LongSideOutOfRange(3612))
        );
        for absent in [
            Int(0),
            Int(-28),
            Float(0.9),
            Bool(true),
            Other,
            Str("2016.0"),
        ] {
            assert_eq!(image(Str("low"), absent), Ok(long_side(672)), "{absent:?}");
        }
    }

    #[test]
    fn numeric_strings_parse_as_python_does() {
        assert_eq!(parse_python_int(" 672\n"), Some(672));
        assert_eq!(parse_python_int("+0_672"), Some(672));
        assert_eq!(parse_python_int("-672"), Some(0));
        assert_eq!(
            parse_python_int("\u{a0}\u{0666}\u{0667}\u{0662}"),
            Some(672)
        );
        assert_eq!(parse_python_int("\u{ff16}\u{ff17}\u{ff12}"), Some(672));
        for bad in [
            "", "+", "672.0", "6_", "_6", "6__7", "0x2a0", "\x1c672", "6 72",
        ] {
            assert_eq!(parse_python_int(bad), None, "{bad:?}");
        }
        assert_eq!(parse_python_int(&"1".repeat(4300)), Some(u64::MAX));
        assert_eq!(parse_python_int(&"1".repeat(4301)), None);
        assert_eq!(parse_python_float(" 1_0.5e-1 "), Some(1.05));
        assert_eq!(parse_python_float("InFiNiTy"), Some(f64::INFINITY));
        assert!(parse_python_float("-nan").is_some_and(f64::is_nan));
        for bad in ["", ".", "1._5", "1_.5", "1e", "0x1p3", "inf_"] {
            assert_eq!(parse_python_float(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn fps_is_validated_in_f64_then_narrowed() {
        assert_eq!(
            video(Float(0.5), Absent, Absent),
            Ok(LayoutHint {
                max_long_side: None,
                fps: Some(0.5),
            })
        );
        assert_eq!(video(Str("1"), Absent, Absent), Ok(LayoutHint::NONE));
        for absent in [Float(0.0), Int(-1), Str("nan"), Bool(true)] {
            assert_eq!(video(absent, Absent, Absent), Ok(LayoutHint::NONE));
        }
        for out in [Float(0.19999999999), Float(5.000001), Str("inf"), Int(6)] {
            assert!(
                matches!(video(out, Absent, Absent), Err(HintError::FpsOutOfRange(_))),
                "{out:?}"
            );
        }
        // The narrowed bounds still validate on the receiving side.
        for fps in [0.2_f64, 5.0] {
            let hint = video(Float(fps), Absent, Absent).unwrap();
            assert_eq!(hint.validate(MediaKind::Video), Ok(()));
        }
    }

    #[test]
    fn video_checks_run_in_maxs_order() {
        assert!(matches!(
            video(Int(9), Str("bogus"), Absent),
            Err(HintError::UnknownDetail { .. })
        ));
        assert!(matches!(
            video(Int(9), Absent, Int(1)),
            Err(HintError::FpsOutOfRange(_))
        ));
    }

    #[test]
    fn validate_refuses_what_resolution_never_produces() {
        assert_eq!(long_side(3584).validate(MediaKind::Image), Ok(()));
        assert!(long_side(140).validate(MediaKind::Image).is_err());
        assert!(long_side(1000).validate(MediaKind::Video).is_err());
        let fps = LayoutHint {
            max_long_side: None,
            fps: Some(2.0),
        };
        assert_eq!(fps.validate(MediaKind::Video), Ok(()));
        assert_eq!(fps.validate(MediaKind::Image), Err(HintError::FpsOnImage));
        let nan = LayoutHint {
            max_long_side: None,
            fps: Some(f32::NAN),
        };
        assert!(nan.validate(MediaKind::Video).is_err());
    }

    #[test]
    fn maxs_image_tier_keeps_the_default_long_side_that_machs_drops() {
        let max = |detail, mlsp| {
            max_image_tier(&ImageHintFields {
                detail,
                max_long_side_pixel: mlsp,
            })
        };
        let mach =
            |detail, mlsp| image(detail, mlsp).map(|hint| hint.content_key_tier(MediaKind::Image));
        for (detail, mlsp, max_tier, mach_tier) in [
            (Absent, Absent, 0, 0),
            (Str("default"), Absent, 2016, 0),
            (Str("auto"), Absent, 2016, 0),
            (Absent, Int(2016), 2016, 0),
            (Str("low"), Absent, 672, 672),
            (Str("high"), Absent, 3584, 3584),
            (Str("ultra"), Int(1008), 1008, 1008),
            (Absent, Int(0), 0, 0),
        ] {
            assert_eq!(max(detail, mlsp), Ok(max_tier), "{detail:?} {mlsp:?}");
            assert_eq!(mach(detail, mlsp), Ok(mach_tier), "{detail:?} {mlsp:?}");
        }
        assert_eq!(
            max(Absent, Int(151)),
            Err(HintError::LongSideOutOfRange(151))
        );
        assert!(matches!(
            max(Str("ultra"), Absent),
            Err(HintError::UnknownDetail { .. })
        ));
    }

    #[test]
    fn content_key_tiers_are_zero_by_default_and_distinct_per_layout() {
        assert_eq!(LayoutHint::NONE.content_key_tier(MediaKind::Image), 0);
        assert_eq!(LayoutHint::NONE.content_key_tier(MediaKind::Video), 0);
        // An unnormalized default keys as the default.
        assert_eq!(long_side(2016).content_key_tier(MediaKind::Image), 0);
        assert_eq!(long_side(672).content_key_tier(MediaKind::Video), 0);
        assert_eq!(long_side(672).content_key_tier(MediaKind::Image), 672);

        // Injective over every valid long side and a spread of fps values,
        // and no hinted clip lands on an image tier.
        let mut by_tier = std::collections::HashMap::new();
        let long_sides = (168..=3584).step_by(28).map(Some).chain([None]);
        for l in long_sides {
            for fps in [
                None,
                Some(0.2_f32),
                Some(0.5),
                Some(1.0),
                Some(2.0),
                Some(5.0),
            ] {
                let hint = LayoutHint {
                    max_long_side: l,
                    fps,
                }
                .normalized(MediaKind::Video);
                let tier = hint.content_key_tier(MediaKind::Video);
                assert_eq!(*by_tier.entry(tier).or_insert(hint), hint, "{tier:#x}");
                assert!(hint == LayoutHint::NONE || tier > u64::from(u32::MAX));
            }
        }
        // 123 long sides (672 folds into the default) by 5 fps values.
        assert_eq!(by_tier.len(), 123 * 5);
    }

    #[test]
    fn sampling_fps_recovers_the_requested_decimal() {
        // Every rate a request can write with up to four decimals.
        for thousandths in 2_000..=50_000_u32 {
            let text = format!("{}.{:04}", thousandths / 10_000, thousandths % 10_000);
            let requested: f64 = text.parse().unwrap();
            let hint = video(Float(requested), Absent, Absent).unwrap();
            assert_eq!(hint.sampling_fps().to_bits(), requested.to_bits(), "{text}");
        }
        assert_eq!(LayoutHint::NONE.sampling_fps().to_bits(), 1_f64.to_bits());
    }

    #[test]
    fn only_the_m3_profile_takes_layout_hints() {
        let takers: Vec<_> = crate::registered_models()
            .filter(|&name| takes_layout_hints(crate::profile(name).unwrap()))
            .collect();
        assert_eq!(takers, [PROFILE_NAME]);
    }

    #[test]
    fn spans_wrap_runs_in_the_image_markers() {
        assert_eq!(
            crate::placeholder_span(&IMAGE_SPAN, 2),
            vec![200_029, 200_025, 200_025, 200_030]
        );
        assert_eq!(
            crate::placeholder_span(&VIDEO_SPAN, 2),
            vec![200_029, 200_026, 200_026, 200_030]
        );
    }
}
