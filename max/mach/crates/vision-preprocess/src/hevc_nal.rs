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
//! Which samples of an HEVC MP4 track are RASL pictures: the leading
//! pictures of an open-GOP keyframe that a decoder starting at that keyframe
//! drops, so MAX's per-thread seeks never see them
//! (`multimodal::mp4_timing::Presentation::select`). Read from each sample's
//! first VCL NAL unit header, without decoding, so it needs no `FFmpeg`.

use re_mp4::StsdBoxContent;

use crate::{
    PreprocessError,
    video::{read_mp4, video_track},
};

/// HEVC NAL unit types `RASL_N` and `RASL_R` (ITU-T H.265 table 7-1).
const RASL: [u8; 2] = [8, 9];

/// The first non-VCL NAL unit type; every type below it is a coded slice.
const FIRST_NON_VCL: u8 = 32;

/// Whether each sample of the HEVC track, in decode order, is a RASL
/// picture. A sample with no readable slice NAL unit reads as not RASL.
///
/// # Errors
///
/// [`PreprocessError::Decode`] for a container `re_mp4` cannot read, a
/// sample outside the payload or an `hvcC` too short to give its NAL length
/// size, and [`PreprocessError::UnsupportedVideoCodec`] for a track that is
/// not HEVC.
pub(crate) fn rasl_flags(bytes: &[u8]) -> Result<Vec<bool>, PreprocessError> {
    let mp4 = read_mp4(bytes)?;
    let track = video_track(&mp4)?;
    let hvcc = match &track.trak(&mp4).mdia.minf.stbl.stsd.contents {
        StsdBoxContent::Hvc1(entry) | StsdBoxContent::Hev1(entry) => &entry.hvcc.raw,
        other => {
            return Err(PreprocessError::UnsupportedVideoCodec(format!(
                "video codec is not H.265/hvc1 or hev1: {other:?}"
            )));
        }
    };
    // `lengthSizeMinusOne`, the low two bits of the record's 22nd byte.
    let length_size = usize::from(
        *hvcc
            .get(21)
            .ok_or_else(|| PreprocessError::Decode("truncated hvcC box".to_owned()))?
            & 3,
    ) + 1;
    track
        .samples
        .iter()
        .map(|sample| {
            let data = bytes.get(sample.byte_range()).ok_or_else(|| {
                PreprocessError::Decode("mp4 sample byte range out of bounds".to_owned())
            })?;
            Ok(first_slice_type(data, length_size).is_some_and(|t| RASL.contains(&t)))
        })
        .collect()
}

/// The NAL unit type of the first coded slice in a length-prefixed sample.
fn first_slice_type(sample: &[u8], length_size: usize) -> Option<u8> {
    let mut at = 0usize;
    loop {
        let prefix = sample.get(at..at.checked_add(length_size)?)?;
        let len = prefix
            .iter()
            .fold(0usize, |n, &b| (n << 8) | usize::from(b));
        at += length_size;
        let nal_type = (sample.get(at)? >> 1) & 0x3f;
        if nal_type < FIRST_NON_VCL {
            return Some(nal_type);
        }
        at = at.checked_add(len)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A NAL unit of `nal_type` with a 4-byte length prefix.
    fn nal(nal_type: u8) -> Vec<u8> {
        let body = [nal_type << 1, 1, 0xAA];
        [&3u32.to_be_bytes()[..], &body].concat()
    }

    #[test]
    fn the_first_slice_decides() {
        // An access unit delimiter and an SEI ahead of a RASL_R slice.
        let sample = [nal(35), nal(39), nal(9), nal(1)].concat();
        assert_eq!(first_slice_type(&sample, 4), Some(9));
        assert_eq!(first_slice_type(&nal(21), 4), Some(21));
        // No slice, or a truncated prefix, reads as none.
        assert_eq!(first_slice_type(&nal(34), 4), None);
        assert_eq!(first_slice_type(&[0, 0], 4), None);
    }

    #[test]
    fn an_h264_track_is_refused_by_codec() {
        let clip = include_bytes!("../testdata/tiny_16f_8fps_64x64_nobframes.mp4");
        assert!(matches!(
            rasl_flags(clip),
            Err(PreprocessError::UnsupportedVideoCodec(_))
        ));
    }

    /// libx265's open GOPs mark the pictures ahead of each later keyframe
    /// RASL, and the first keyframe has none.
    #[test]
    fn open_gop_clips_have_rasl_pictures() {
        let flags =
            rasl_flags(include_bytes!("../testdata/tiny_og_90f_k25_64x64_hvc1.mp4")).unwrap();
        assert_eq!(flags.len(), 90);
        assert!(!flags[0]);
        assert!(flags.iter().any(|&f| f));
    }

    /// The closed-GOP fixtures have no RASL pictures.
    #[test]
    fn closed_gop_clips_have_no_rasl_pictures() {
        for clip in [
            &include_bytes!("../testdata/tiny_16f_g4_bf2_8fps_64x64_hev1.mp4")[..],
            &include_bytes!("../testdata/tiny_vfr_36f_bf2_64x64_hvc1.mp4")[..],
        ] {
            let flags = rasl_flags(clip).unwrap();
            assert!(!flags.is_empty());
            assert!(flags.iter().all(|&f| !f));
        }
    }
}
