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
//! `av-mux`: decoded RGB8 frames plus interleaved stereo f32 PCM in, a
//! finished `video/mp4` (H.264 + AAC-LC) out, all in process. It reproduces
//! what `SGLang` gets for MiniMax-H3 by piping rgb24 into
//! `ffmpeg -c:v libx264 -preset fast -pix_fmt yuv420p -crf <q> -acodec aac`.
//!
//! Video is encoded by openh264 (BSD-2; libx264 is GPL and the engine image
//! must stay LGPL). Audio and the container go through `FFmpeg`'s native `aac`
//! encoder and `mp4` muxer, written to memory through a custom `AVIOContext`.
//!
//! Differences from the CLI pipeline, all deliberate:
//!
//! - openh264 has no CRF. [`MuxParams::qp`] requests the quantiser instead; see
//!   its docs for the mapping caveat. The stream is Baseline profile
//!   (CAVLC, no B-frames, no 8x8 transform), not x264's High.
//! - The stream is tagged BT.601 limited range, the matrix openh264's RGB to
//!   YUV conversion uses. The CLI leaves colour untagged, so players guess
//!   BT.709 for HD sizes and shift the colours.
//! - No `+faststart`: that needs to re-read the output by name, which
//!   in-memory IO cannot do, so `moov` follows `mdat`.
//! - AAC bit rate is `FFmpeg`'s encoder default (128 kb/s), as `-acodec aac`
//!   without `-b:a` gets.
//!
//! The mux is only built with the `ffmpeg` feature, which needs
//! `FFMPEG_DIR` at build time; see the `FFmpeg` section of
//! `max/mach/docs/build.md`. [`encode_wav`] needs no `FFmpeg` and is always
//! built.

#[cfg(feature = "ffmpeg")]
mod error;
#[cfg(feature = "ffmpeg")]
mod ff;
#[cfg(feature = "ffmpeg")]
mod h264;
mod wav;

#[cfg(feature = "ffmpeg")]
pub use error::MuxError;
pub use wav::encode_wav;

#[cfg(feature = "ffmpeg")]
/// One decoded video frame, packed `width * height * 3` bytes of RGB8.
pub struct RgbFrame {
    pub data: Vec<u8>,
}

#[cfg(feature = "ffmpeg")]
/// Output geometry, timing and encoder settings.
#[derive(Debug, Clone)]
pub struct MuxParams {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// PCM sample rate in Hz.
    pub sample_rate: u32,
    /// Must be 2: `pcm` is interleaved stereo.
    pub channels: u16,
    /// Requested H.264 quantiser, 0 to 51. openh264 may raise low values
    /// and treats 0 as its default rate-controlled range. Plays the role of
    /// x264's CRF but is not equivalent: openh264 has no CRF, and its Baseline tools
    /// need a lower value than x264 High for the same visual quality (x264
    /// fast also spends fewer bits via B-frames and CABAC). `SGLang`'s CRF is
    /// not traced yet, so the default of 20 is a visually clean placeholder
    /// to re-tune once it is known.
    pub qp: u8,
    /// Ceiling for openh264's rate controller; keep it high enough that
    /// `qp` is what limits quality.
    pub max_bitrate_bps: u32,
    /// Frames between forced IDR pictures (x264's default keyint is 250).
    pub keyint: u32,
}

#[cfg(feature = "ffmpeg")]
impl MuxParams {
    #[must_use]
    pub fn new(width: u32, height: u32, fps: u32, sample_rate: u32) -> Self {
        Self {
            width,
            height,
            fps,
            sample_rate,
            channels: 2,
            qp: 20,
            max_bitrate_bps: 100_000_000,
            keyint: 250,
        }
    }
}

#[cfg(feature = "ffmpeg")]
const MAX_DIM: u32 = 3840;

#[cfg(feature = "ffmpeg")]
fn validate(params: &MuxParams, pcm: &[f32]) -> Result<(), MuxError> {
    let bad = |m: String| Err(MuxError::InvalidInput(m));
    if params.width == 0 || params.height == 0 {
        return bad("width and height must be non-zero".to_owned());
    }
    if !params.width.is_multiple_of(2) || !params.height.is_multiple_of(2) {
        return bad(format!(
            "yuv420p needs even dimensions, got {}x{}",
            params.width, params.height
        ));
    }
    if params.width.max(params.height) > MAX_DIM || params.width.min(params.height) > 2160 {
        return bad(format!(
            "dimensions {}x{} exceed openh264's {MAX_DIM} long-side / 2160 short-side limit",
            params.width, params.height
        ));
    }
    if !(1..=1000).contains(&params.fps) {
        return bad(format!("fps must be 1..=1000, got {}", params.fps));
    }
    if ![
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ]
    .contains(&params.sample_rate)
    {
        return bad(format!(
            "sample_rate must be an MPEG-4 AAC sample rate, got {}",
            params.sample_rate
        ));
    }
    if params.channels != 2 {
        return bad(format!("channels must be 2, got {}", params.channels));
    }
    if params.qp > 51 {
        return bad(format!(
            "requested qp must be 0..=51 (openh264 may adjust low values), got {}",
            params.qp
        ));
    }
    if pcm.is_empty() {
        return bad("pcm is empty".to_owned());
    }
    if !pcm.len().is_multiple_of(2) {
        return bad(format!(
            "pcm has {} samples, not a whole number of stereo frames",
            pcm.len()
        ));
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
/// Encodes and muxes `frames` and interleaved stereo `pcm` into mp4 bytes.
///
/// Non-finite PCM samples become silence and the rest are clamped to
/// `[-1, 1]`. Video and audio lengths are not forced to agree; each track
/// keeps its own duration.
pub fn mux_av(
    frames: impl Iterator<Item = RgbFrame>,
    pcm: &[f32],
    params: &MuxParams,
) -> Result<Vec<u8>, MuxError> {
    validate(params, pcm)?;
    let video = h264::encode_video(frames, params)?;
    let mp4 = ff::mux(&video, pcm, params)?;
    tracing::debug!(bytes = mp4.len(), frames = video.packets.len(), "muxed mp4");
    Ok(mp4)
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests;
