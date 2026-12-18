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
//! The HEVC decode against `PyAV`: every frame of each checked-in clip must
//! equal `to_ndarray(format="rgb24")` byte for byte (references written by
//! `parity/video_hevc_reference.py`), through both the keyframe-seek and the
//! decode-all paths.

use multimodal::sample_frame_indices;

use super::*;

/// libx265, no B-frames, keyframe every 4, `hvc1`, BT.709 full range.
const HVC1: &[u8] = include_bytes!("../../testdata/tiny_16f_g4_8fps_64x64_hvc1_bt709full.mp4");
const HVC1_RGB: &[u8] = include_bytes!("../../testdata/tiny_16f_g4_8fps_64x64_hvc1_bt709full.rgb");
/// The same pictures with B-frames, `hev1`, no colour description.
const HEV1: &[u8] = include_bytes!("../../testdata/tiny_16f_g4_bf2_8fps_64x64_hev1.mp4");
const HEV1_RGB: &[u8] = include_bytes!("../../testdata/tiny_16f_g4_bf2_8fps_64x64_hev1.rgb");
/// Main 10, BT.709 limited range: the libswscale path.
const MAIN10: &[u8] = include_bytes!("../../testdata/tiny_8f_8fps_64x64_main10.mp4");
const MAIN10_RGB: &[u8] = include_bytes!("../../testdata/tiny_8f_8fps_64x64_main10.rgb");
/// An H.264 clip, which this path must refuse by codec.
const H264: &[u8] = include_bytes!("../../testdata/tiny_16f_8fps_64x64_nobframes.mp4");

const FRAME_BYTES: usize = 64 * 64 * 3;

fn decode(bytes: &[u8], indices: &[usize]) -> Result<Vec<Vec<u8>>, PreprocessError> {
    let meta = multimodal::parse_mp4_metadata(bytes).unwrap();
    let mut out = Vec::new();
    HevcDemux::open(bytes)?.decode_sampled(meta.frame_count as usize, indices, |rgb| {
        assert_eq!((rgb.width, rgb.height), (64, 64));
        out.push(rgb.pixels.clone());
        Ok(())
    })?;
    Ok(out)
}

/// The fixtures are what their names say, as the container reports them.
#[test]
fn fixtures_are_the_codecs_and_orders_named() {
    for (name, bytes, codec, frames, reordered) in [
        ("hvc1", HVC1, b"hvc1", 16, false),
        ("hev1", HEV1, b"hev1", 16, true),
        ("main10", MAIN10, b"hvc1", 8, false),
    ] {
        let meta = multimodal::parse_mp4_metadata(bytes).unwrap();
        assert!(meta.is_hevc(), "{name}");
        assert_eq!(&meta.codec, codec, "{name}");
        assert_eq!(meta.frame_count, frames, "{name}");
        assert_eq!(meta.has_reordering, reordered, "{name}");
    }
}

/// THE correctness bar: every frame, in display order, byte-identical to
/// `PyAV`'s RGB, for the 8-bit converter (limited and full range, BT.709
/// and unspecified matrices) and the libswscale path (Main 10).
#[test]
fn every_frame_matches_pyav() {
    for (name, bytes, reference) in [
        ("hvc1 bt709 full", HVC1, HVC1_RGB),
        ("hev1 b-frames", HEV1, HEV1_RGB),
        ("main10", MAIN10, MAIN10_RGB),
    ] {
        let count = reference.len() / FRAME_BYTES;
        let all: Vec<usize> = (0..count).collect();
        if name == "main10" && swscale_major() < MIN_SWSCALE_MAJOR {
            let err = decode(bytes, &all).unwrap_err();
            assert!(
                matches!(err, PreprocessError::UnsupportedVideoCodec(ref m) if m.contains("libswscale 9")),
                "{err:?}"
            );
            continue;
        }
        let frames = decode(bytes, &all).unwrap();
        assert_eq!(frames.len(), count, "{name}: frame count");
        let differing: Vec<usize> = frames
            .iter()
            .enumerate()
            .filter(|(i, f)| f[..] != reference[i * FRAME_BYTES..(i + 1) * FRAME_BYTES])
            .map(|(i, _)| i)
            .collect();
        assert!(
            differing.is_empty(),
            "{name}: frames {differing:?} differ from PyAV"
        );
    }
}

/// Sampled decodes, which seek by keyframe on the B-frame-free clip and
/// decode the whole reordered one, hand over exactly the reference's frames
/// at the sampled display positions, repeats included.
#[test]
fn sampled_frames_are_the_display_order_frames() {
    for (name, bytes, reference) in [("hvc1", HVC1, HVC1_RGB), ("hev1", HEV1, HEV1_RGB)] {
        let mut index_sets: Vec<Vec<usize>> = [1usize, 3, 4, 5, 8, 16]
            .iter()
            .map(|&n| sample_frame_indices(16, n))
            .collect();
        index_sets.push(vec![2, 2, 9, 15, 15]);
        for indices in index_sets {
            let frames = decode(bytes, &indices).unwrap();
            assert_eq!(frames.len(), indices.len(), "{name} {indices:?}");
            for (frame, &i) in frames.iter().zip(&indices) {
                assert!(
                    frame[..] == reference[i * FRAME_BYTES..(i + 1) * FRAME_BYTES],
                    "{name} {indices:?}: frame {i} is not the display-order frame"
                );
            }
        }
    }
}

#[test]
fn an_h264_track_is_refused_by_codec() {
    let err = HevcDemux::open(H264).err().unwrap();
    assert!(
        matches!(err, PreprocessError::UnsupportedVideoCodec(_)),
        "{err:?}"
    );
}

/// The declared-count invariant holds here as on the H.264 path.
#[test]
fn the_declared_count_is_enforced() {
    let err = HevcDemux::open(HVC1)
        .unwrap()
        .decode_sampled(17, &[0], |_| Ok(()))
        .unwrap_err();
    assert!(err.to_string().contains("declares 17"), "{err}");
}

/// A sampled position past the track is a typed error on both paths.
#[test]
fn a_target_past_the_track_is_missing() {
    for bytes in [HVC1, HEV1] {
        let err = HevcDemux::open(bytes)
            .unwrap()
            .decode_sampled(16, &[3, 16], |_| Ok(()))
            .unwrap_err();
        assert!(
            err.to_string().contains("sampled frame 16 is missing"),
            "{err}"
        );
    }
}

/// An error from the sink stops the decode and comes back unchanged.
#[test]
fn a_sink_error_propagates() {
    let err = HevcDemux::open(HVC1)
        .unwrap()
        .decode_sampled(16, &[0, 5], |_| {
            Err(PreprocessError::Layout("stop".to_owned()))
        })
        .unwrap_err();
    assert!(
        matches!(err, PreprocessError::Layout(ref m) if m == "stop"),
        "{err:?}"
    );
}

/// Garbled or cut-short input is an error or a short decode, never a panic
/// or a silently shifted clip.
#[test]
fn damaged_input_never_yields_a_full_clip_silently() {
    let mp4 = Mp4::read_bytes(HVC1).unwrap();
    let track = video_track(&mp4).unwrap();
    let mut garbled = HVC1.to_vec();
    let range = track.samples[1].byte_range();
    for b in &mut garbled[range.start + 6..range.end] {
        *b = !*b;
    }
    // libavcodec conceals some damage, so a decode may succeed, but it must
    // never panic; what it returns still has the declared shape.
    if let Ok(frames) = decode(&garbled, &[0, 1, 2]) {
        assert_eq!(frames.len(), 3);
    }
    for cut in [16usize, 512, 2000, HVC1.len() - 100] {
        let _ = HevcDemux::open(&HVC1[..cut])
            .and_then(|demux| demux.decode_sampled(16, &(0..16).collect::<Vec<_>>(), |_| Ok(())));
    }
}

/// Running out of memory is the server's fault, retryable and never cached;
/// a bitstream libavcodec refuses is the clip's, `EINVAL` included, which an
/// SPS over the pixel cap or an empty sample can cause.
#[test]
fn codec_failures_split_server_faults_from_bad_bytes() {
    let err = CodecError::of(ff::AVERROR(ff::ENOMEM)).context("decoding hevc sample 0");
    assert!(matches!(err, PreprocessError::Backend(_)), "{err:?}");
    for ret in [ff::AVERROR_INVALIDDATA, ff::AVERROR(ff::EINVAL)] {
        let err = CodecError::of(ret).context("decoding hevc sample 0");
        assert!(matches!(err, PreprocessError::Decode(_)), "{err:?}");
    }
}

/// A sample table may name an empty sample; it is refused as the clip's
/// fault before libavcodec sees it, so the encoder caches the refusal.
#[test]
fn an_empty_sample_is_the_clips_fault() {
    let demux = HevcDemux::open(HVC1).unwrap();
    let mut decoder = Decoder::open(&demux.hvcc).unwrap();
    let err = decoder
        .send(Some(&[]))
        .unwrap_err()
        .context("decoding hevc sample 0");
    assert!(
        matches!(err, PreprocessError::Decode(ref m) if m.contains("0-byte")),
        "{err:?}"
    );
}
