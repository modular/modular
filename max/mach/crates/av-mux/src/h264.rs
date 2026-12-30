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
//! openh264 side: RGB8 frames to Annex-B access units plus the SPS/PPS
//! extradata libavformat needs for the `avcC` box.

use openh264::{
    OpenH264API,
    encoder::{
        BitRate, Encoder, EncoderConfig, FrameRate, FrameType, IntraFramePeriod, QpRange,
        RateControlMode, VuiConfig,
    },
    formats::{RGB8Source, RGBSource, YUVBuffer},
};

use crate::{MuxError, MuxParams, RgbFrame};

/// One coded picture in Annex-B form, SPS/PPS removed (they live in the
/// extradata).
pub(crate) struct VideoPacket {
    pub(crate) data: Vec<u8>,
    pub(crate) keyframe: bool,
}

pub(crate) struct EncodedVideo {
    /// Annex-B `SPS + PPS`, start codes included.
    pub(crate) extradata: Vec<u8>,
    pub(crate) packets: Vec<VideoPacket>,
}

struct RgbView<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
}

impl RGBSource for RgbView<'_> {
    fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn pixel_f32(&self, x: usize, y: usize) -> (f32, f32, f32) {
        let i = (y * self.width + x) * 3;
        (
            f32::from(self.data[i]),
            f32::from(self.data[i + 1]),
            f32::from(self.data[i + 2]),
        )
    }
}

impl RGB8Source for RgbView<'_> {
    fn dimensions_padded(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn rgb8_data(&self) -> &[u8] {
        self.data
    }
}

fn video_err(e: &openh264::Error) -> MuxError {
    tracing::debug!(error = ?e, "openh264 call failed");
    MuxError::Video(e.to_string())
}

/// Splits an Annex-B buffer into NAL units, each with its start code.
fn split_nals(buf: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            // Fold a preceding zero into the 4-byte start code.
            starts.push(if i > 0 && buf[i - 1] == 0 { i - 1 } else { i });
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut nals = Vec::with_capacity(starts.len());
    for (k, &s) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(buf.len());
        nals.push(&buf[s..end]);
    }
    nals
}

fn nal_type(nal: &[u8]) -> u8 {
    let header = if nal.starts_with(&[0, 0, 0, 1]) { 4 } else { 3 };
    nal.get(header).map_or(0, |b| b & 0x1f)
}

#[allow(clippy::cast_precision_loss, reason = "validated fps is at most 1000")]
pub(crate) fn encode_video(
    frames: impl Iterator<Item = RgbFrame>,
    params: &MuxParams,
) -> Result<EncodedVideo, MuxError> {
    let (w, h) = (params.width as usize, params.height as usize);
    // Quality mode requests min == max QP; openh264 may adjust low values.
    // RateControlMode::Off ignores the QP range. Frame skip stays off so the rate controller can
    // never drop a picture (openh264 logs a warning about that at init).
    let config = EncoderConfig::new()
        .rate_control_mode(RateControlMode::Quality)
        .bitrate(BitRate::from_bps(params.max_bitrate_bps))
        .qp(QpRange::new(params.qp, params.qp))
        .max_frame_rate(FrameRate::from_hz(params.fps as f32))
        .skip_frames(false)
        .intra_frame_period(IntraFramePeriod::from_num_frames(params.keyint))
        .vui(VuiConfig::bt601());
    let mut encoder =
        Encoder::with_api_config(OpenH264API::from_source(), config).map_err(|e| video_err(&e))?;

    let mut extradata = Vec::new();
    let mut packets = Vec::new();
    for (n, frame) in frames.enumerate() {
        if frame.data.len() != w * h * 3 {
            return Err(MuxError::InvalidInput(format!(
                "frame {n} is {} bytes, expected {} for {w}x{h} rgb24",
                frame.data.len(),
                w * h * 3
            )));
        }
        let yuv = YUVBuffer::from_rgb8_source(RgbView {
            data: &frame.data,
            width: w,
            height: h,
        });
        let bits = encoder.encode(&yuv).map_err(|e| video_err(&e))?;
        let frame_type = bits.frame_type();
        let raw = bits.to_vec();
        tracing::debug!(frame = n, ?frame_type, bytes = raw.len(), "openh264 encode");
        if matches!(frame_type, FrameType::Skip | FrameType::Invalid) {
            return Err(MuxError::Video(format!(
                "frame {n} produced no picture ({frame_type:?})"
            )));
        }
        let mut data = Vec::with_capacity(raw.len());
        for nal in split_nals(&raw) {
            match nal_type(nal) {
                7 | 8 => {
                    if packets.is_empty() {
                        extradata.extend_from_slice(nal);
                    }
                }
                _ => data.extend_from_slice(nal),
            }
        }
        packets.push(VideoPacket {
            data,
            keyframe: matches!(frame_type, FrameType::IDR),
        });
    }
    if packets.is_empty() {
        return Err(MuxError::InvalidInput("no video frames".to_owned()));
    }
    if extradata.is_empty() {
        return Err(MuxError::Video(
            "first access unit carried no SPS/PPS".to_owned(),
        ));
    }
    Ok(EncodedVideo { extradata, packets })
}
