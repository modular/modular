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
//! The M3 clip planner: layouts, refusals and frame selection on the
//! checked-in clips, and, when the external fixtures are present, MAX's own
//! verdicts.

use std::path::{Path, PathBuf};

use multimodal::minimax_m3::{MediaKind, PROFILE_NAME, video::ClipError};
use openh264::formats::YUVSource;
use serde_json::Value;

use super::*;
use crate::{h264_colour::frame_colour, video::H264Demux, yuv_rgb::YuvToRgb};

const NOBFRAMES_32: &[u8] =
    include_bytes!("../../../testdata/tiny_32f_g4_8fps_64x64_nobframes.mp4");
const BFRAMES_32: &[u8] = include_bytes!("../../../testdata/tiny_32f_g4_bf2_8fps_64x64.mp4");

fn lay_out(bytes: &[u8], hint: &LayoutHint) -> Result<M3ClipPlan, PreprocessError> {
    plan_m3_clip(multimodal::profile(PROFILE_NAME).unwrap(), bytes, hint)
}

fn fps(fps: f32) -> LayoutHint {
    LayoutHint {
        max_long_side: None,
        fps: Some(fps),
    }
}

#[test]
fn a_short_clip_is_one_segment_with_its_odd_frame_repeated() {
    let plan = lay_out(NOBFRAMES_32, &LayoutHint::NONE).unwrap();
    // 32 frames at 8 fps sampled at 1 fps; 64x64 lifts to the 112 floor.
    assert_eq!(plan.layout.frame_indices, [0, 8, 16, 24, 31]);
    assert_eq!(plan.layout.frame.target, (112, 112));
    assert_eq!(
        (plan.layout.grid_t, plan.layout.frame.tokens_per_run),
        (3, 16)
    );
    assert_eq!(plan.layout.segments().count(), 1);
}

/// At 5 fps the 4 s clip samples 17 frames: nine groups, so segments of 4,
/// 4 and 1 groups.
#[test]
fn a_long_clip_splits_into_segments_of_four_groups() {
    for clip in [NOBFRAMES_32, BFRAMES_32] {
        let plan = lay_out(clip, &fps(5.0)).unwrap();
        assert_eq!(plan.layout.frame_indices.len(), 17);
        assert_eq!(plan.layout.grid_t, 9);
        let runs: Vec<u32> = plan.layout.segments().map(|s| s.runs).collect();
        assert_eq!(runs, [4, 4, 1]);
    }
}

#[test]
fn header_refusals_are_typed_before_any_decode() {
    // An edit that starts past the first frame's presentation time: the
    // index-selected frames would not be the ones MAX selects.
    let mut shifted = NOBFRAMES_32.to_vec();
    let at = shifted.windows(4).position(|w| w == b"elst").unwrap();
    shifted[at + 16..at + 20].copy_from_slice(&512u32.to_be_bytes());
    assert!(matches!(
        lay_out(&shifted, &LayoutHint::NONE),
        Err(PreprocessError::Clip(ClipError::IrregularTiming(_)))
    ));
    // A long side off the 28 grid is not a tier.
    let hint = LayoutHint {
        max_long_side: Some(690),
        fps: None,
    };
    assert!(matches!(
        lay_out(NOBFRAMES_32, &hint),
        Err(PreprocessError::Clip(ClipError::Hint(_)))
    ));
    assert!(matches!(
        lay_out(b"not an mp4", &LayoutHint::NONE),
        Err(PreprocessError::Clip(ClipError::Container(_)))
    ));
    let cap =
        usize::try_from(multimodal::profile(PROFILE_NAME).unwrap().max_video_bytes()).unwrap();
    assert!(matches!(
        lay_out(&vec![0; cap + 1], &LayoutHint::NONE),
        Err(PreprocessError::TooLarge(_))
    ));
}

#[test]
fn a_profile_without_video_lays_no_clip_out() {
    let video = multimodal::profile(PROFILE_NAME).unwrap().video().unwrap();
    assert!(check_video_config(&video).is_ok());
    let image = multimodal::profile(PROFILE_NAME).unwrap().vision();
    assert!(matches!(
        check_video_config(&image),
        Err(PreprocessError::Config(_))
    ));
}

/// Checks a clip against `parity/video_vfr_reference.py`'s record of MAX's
/// own `_decode_frames_sampled` on it: at every recorded rate the plan keeps
/// MAX's sampled indices for the layout, and selects and decodes exactly the
/// frames MAX returned, `PyAV`'s copies of which are `rgb`. Returns how
/// many sampled frames are not the frame at their index.
#[cfg(feature = "hevc")]
fn check_against_max_decode(clip: &[u8], reference: &Value, rgb: &[u8]) -> usize {
    let u32s = |v: &Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
            .collect()
    };
    let stored = u32s(&reference["rgb_frames"]);
    let mut moved = 0;
    for case in reference["cases"].as_array().unwrap() {
        #[allow(clippy::cast_possible_truncation, reason = "a sampling rate")]
        let rate = case["fps"].as_f64().unwrap() as f32;
        let plan = lay_out(clip, &fps(rate)).unwrap();
        assert_eq!(
            plan.layout.frame_indices,
            u32s(&case["indices"]),
            "{rate} fps"
        );
        let frames = u32s(&case["frames"]);
        match case.get("alternatives") {
            // A repeated picture: any frame showing MAX's pixels.
            Some(alternatives) => {
                for (k, (got, options)) in plan
                    .source_frames
                    .iter()
                    .zip(alternatives.as_array().unwrap())
                    .enumerate()
                {
                    assert!(u32s(options).contains(got), "{rate} fps: sampled frame {k}");
                }
            }
            None => assert_eq!(plan.source_frames, frames, "{rate} fps"),
        }
        moved += plan
            .source_frames
            .iter()
            .zip(&plan.layout.frame_indices)
            .filter(|(f, i)| f != i)
            .count();
        let frame_bytes = plan.probe.width as usize * plan.probe.height as usize * 3;
        let indices: Vec<usize> = plan.source_frames.iter().map(|&i| i as usize).collect();
        let mut decoded = Vec::new();
        crate::hevc::HevcDemux::open(clip)
            .unwrap()
            .decode_sampled(plan.probe.total_frames as usize, &indices, |rgb| {
                decoded.push(rgb.pixels.clone());
                Ok(())
            })
            .unwrap();
        assert_eq!(decoded.len(), frames.len(), "{rate} fps");
        for (k, (got, frame)) in decoded.iter().zip(&frames).enumerate() {
            let at = stored.binary_search(frame).expect("a stored frame");
            assert!(
                *got == rgb[at * frame_bytes..][..frame_bytes],
                "{rate} fps: sampled frame {k} differs from PyAV's"
            );
        }
    }
    moved
}

/// Clips against MAX's own sampled decode (`parity/video_vfr_reference.py`):
/// B-frames behind an empty edit, the shape of the Provider Verifier's 12 s
/// clip; a B-frame-free `hev1` clip with a keyframe every three frames placed
/// 32 ticks after the frame before it, where MAX's per-thread seek to the
/// keyframe hides that earlier frame (indices 6 and 15 among them); and
/// libx265's default open GOPs at a constant and a variable rate, where a
/// seek to a keyframe drops the RASL pictures presented before it (at 5 fps
/// on the constant-rate clip, indices 24, 48 and 72 take a later frame).
#[cfg(feature = "hevc")]
#[test]
fn vfr_clips_decode_the_frames_maxs_sampled_decode_returns() {
    for (name, clip, reference, rgb) in [
        (
            "bf2 empty edit",
            &include_bytes!("../../../testdata/tiny_vfr_36f_bf2_64x64_hvc1.mp4")[..],
            include_str!("../../../testdata/tiny_vfr_36f_bf2_64x64_hvc1.json"),
            &include_bytes!("../../../testdata/tiny_vfr_36f_bf2_64x64_hvc1.rgb")[..],
        ),
        (
            "g3 keyframe seeks",
            &include_bytes!("../../../testdata/tiny_vfr_60f_g3_64x64_hev1.mp4")[..],
            include_str!("../../../testdata/tiny_vfr_60f_g3_64x64_hev1.json"),
            &include_bytes!("../../../testdata/tiny_vfr_60f_g3_64x64_hev1.rgb")[..],
        ),
        (
            "constant-rate open GOPs",
            &include_bytes!("../../../testdata/tiny_og_90f_k25_64x64_hvc1.mp4")[..],
            include_str!("../../../testdata/tiny_og_90f_k25_64x64_hvc1.json"),
            &include_bytes!("../../../testdata/tiny_og_90f_k25_64x64_hvc1.rgb")[..],
        ),
        (
            "variable-rate open GOPs",
            &include_bytes!("../../../testdata/tiny_vfr_og_60f_k12_64x64_hvc1.mp4")[..],
            include_str!("../../../testdata/tiny_vfr_og_60f_k12_64x64_hvc1.json"),
            &include_bytes!("../../../testdata/tiny_vfr_og_60f_k12_64x64_hvc1.rgb")[..],
        ),
    ] {
        let reference: Value = serde_json::from_str(reference).unwrap();
        let moved = check_against_max_decode(clip, &reference, rgb);
        assert!(moved > 0, "{name}: no sampled frame moved off its index");
    }
}

/// An external clip against `parity/video_vfr_reference.py <clip> <prefix>`:
/// `M3_VFR_CLIP` names the MP4 and `M3_VFR_REFERENCE` the prefix of the
/// `.json` and `.rgb` it wrote.
#[cfg(feature = "hevc")]
#[test]
#[ignore = "needs M3_VFR_CLIP and M3_VFR_REFERENCE"]
fn an_external_vfr_clip_matches_maxs_sampled_decode() {
    let clip = std::fs::read(std::env::var_os("M3_VFR_CLIP").unwrap()).unwrap();
    let prefix = PathBuf::from(std::env::var_os("M3_VFR_REFERENCE").unwrap());
    let reference: Value =
        serde_json::from_slice(&std::fs::read(prefix.with_extension("json")).unwrap()).unwrap();
    let rgb = std::fs::read(prefix.with_extension("rgb")).unwrap();
    let moved = check_against_max_decode(&clip, &reference, &rgb);
    eprintln!("{moved} sampled frames off their index, all as MAX decodes them");
}

/// The tiny VFR fixture with its edit list rewritten: entry 0 is the empty
/// edit, entry 1 the B-frame edit, each `[duration u32][media_time
/// i32][rate u32]` after the version, flags and count words.
#[cfg(feature = "hevc")]
fn vfr_with_edit(edit: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let mut clip = include_bytes!("../../../testdata/tiny_vfr_36f_bf2_64x64_hvc1.mp4").to_vec();
    let at = clip.windows(4).position(|w| w == b"elst").unwrap() + 4;
    assert_eq!(clip[at], 0, "a version-0 edit list");
    assert_eq!(&clip[at + 4..at + 8], &2u32.to_be_bytes());
    edit(&mut clip[at + 8..at + 32]);
    clip
}

/// The edit lists whose presentation timeline the tables cannot rebuild
/// are refused at the header with the timestamp path's own reason, not the
/// variable frame rate that sent the clip there.
#[cfg(feature = "hevc")]
#[test]
fn unrebuildable_edit_lists_are_refused_with_their_own_reason() {
    use multimodal::mp4_timing::IrregularTiming;
    for (name, clip, want) in [
        (
            "two non-empty edits",
            vfr_with_edit(|e| e[4..8].copy_from_slice(&0i32.to_be_bytes())),
            IrregularTiming::MultipleEdits(2),
        ),
        (
            "a rate of 2",
            vfr_with_edit(|e| e[20..24].copy_from_slice(&(2u32 << 16).to_be_bytes())),
            IrregularTiming::EditRate(2 << 16),
        ),
        (
            "an edit ending early",
            vfr_with_edit(|e| e[12..16].copy_from_slice(&1u32.to_be_bytes())),
            IrregularTiming::EditEndsEarly,
        ),
    ] {
        match lay_out(&clip, &LayoutHint::NONE) {
            Err(PreprocessError::Clip(ClipError::IrregularTiming(got))) => {
                assert_eq!(got, want, "{name}");
            }
            other => panic!("{name}: expected {want:?}, got {other:?}"),
        }
    }
}

/// Without the `hevc` feature an HEVC clip is refused at the header, by a
/// message that names the missing feature.
#[cfg(not(feature = "hevc"))]
#[test]
fn hevc_is_refused_without_the_hevc_feature() {
    let clip = include_bytes!("../../../testdata/tiny_16f_g4_bf2_8fps_64x64_hev1.mp4");
    match lay_out(clip, &LayoutHint::NONE) {
        Err(PreprocessError::UnsupportedVideoCodec(message)) => {
            assert!(message.contains("`hevc` feature"), "{message}");
        }
        other => panic!("expected a codec refusal, got {other:?}"),
    }
}

fn env_dir(var: &str) -> Option<PathBuf> {
    let dir = std::env::var_os(var).map(PathBuf::from);
    if dir.is_none() {
        eprintln!("{var} unset; skipping");
    }
    dir
}

fn hint_for(case: &Value) -> LayoutHint {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the manifest's fps values are f32-exact"
    )]
    let fps = case["fps"].as_f64().unwrap() as f32;
    let long_side = u32::try_from(case["long_side"].as_u64().unwrap()).unwrap();
    LayoutHint {
        max_long_side: Some(long_side),
        fps: Some(fps),
    }
    .normalized(MediaKind::Video)
}

/// V1 against the T3 manifest (`.work/m3-vision/fixtures/manifest.json`, MAX's
/// probe and sampler on every fixture clip): every clip at every recorded
/// rate and tier lays out from its full bytes as MAX did, or is refused as
/// MAX refused it, or (Mach-only) as irregular timing where the manifest's
/// D2 verdict says so.
///
/// Needs `M3_VISION_FIXTURES_DIR`.
#[test]
#[ignore = "needs M3_VISION_FIXTURES_DIR"]
#[allow(clippy::too_many_lines, reason = "one manifest check per layout field")]
fn fixture_clips_match_the_manifest() {
    let Some(dir) = env_dir("M3_VISION_FIXTURES_DIR") else {
        return;
    };
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..");
    let (mut laid_out, mut refused) = (0, 0);
    for clip in manifest["videos"].as_array().unwrap() {
        let file = clip["file"].as_str().unwrap();
        let path = match file.strip_prefix("repo:") {
            Some(rel) => repo.join(rel),
            None => dir.join(file),
        };
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let regular = clip["mp4_tables"]["d2_phase1_regular"].as_bool().unwrap();
        for (case_name, case) in clip["max_sampler"].as_object().unwrap() {
            let got = lay_out(&bytes, &hint_for(case));
            let what = format!("{file} {case_name}");
            if !regular {
                assert!(
                    matches!(
                        got,
                        Err(PreprocessError::Clip(ClipError::IrregularTiming(_)))
                    ),
                    "{what}: {got:?}"
                );
                refused += 1;
                continue;
            }
            if let Some(reason) = case["refused"].as_str() {
                let err = got.expect_err(&what);
                assert!(
                    matches!(
                        err,
                        PreprocessError::Clip(ClipError::FpsExceedsNative { .. })
                    ),
                    "{what}: {err:?} for MAX's {reason:?}"
                );
                refused += 1;
                continue;
            }
            let layout = got.unwrap_or_else(|e| panic!("{what}: {e}")).layout;
            let ints = |v: &Value| -> Vec<u32> {
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
                    .collect()
            };
            assert_eq!(
                layout.frame_indices,
                ints(&case["indices"]),
                "{what}: indices"
            );
            let (th, tw) = layout.frame.target;
            assert_eq!(ints(&case["target_hw"]), [th, tw], "{what}: target");
            assert_eq!(
                ints(&case["grid_thw"]),
                [layout.grid_t, layout.frame.grid_h, layout.frame.grid_w],
                "{what}: grid"
            );
            assert_eq!(
                case["soft_tokens_per_group"].as_u64(),
                Some(u64::from(layout.frame.tokens_per_run)),
                "{what}: tokens per run"
            );
            let labels: Vec<&str> = case["labels"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(layout.labels, labels, "{what}: labels");
            assert_eq!(
                case["segments_of_4_groups"].as_u64(),
                Some(layout.segments().count() as u64),
                "{what}: segments"
            );
            laid_out += 1;
        }
    }
    eprintln!("{laid_out} layouts match MAX, {refused} refusals");
    assert!(laid_out > 0 && refused > 0);
}

/// Writes, for every MP4 in `M3_VISION_CLIP_DIR`, the frames the M3 path
/// samples at the default layout to `M3_VISION_CLIP_DUMP`: `<file>.i420`
/// (`OpenH264`'s planes, tightly packed), `<file>.rgb` (after the `rgb24`
/// conversion) and `<file>.idx` (the sampled indices, one per line), for
/// comparison with `PyAV`. A measurement, not a gate.
#[test]
#[ignore = "measurement: needs M3_VISION_CLIP_DIR and M3_VISION_CLIP_DUMP"]
fn dump_sampled_frames() {
    let dir = PathBuf::from(std::env::var_os("M3_VISION_CLIP_DIR").unwrap());
    let out = PathBuf::from(std::env::var_os("M3_VISION_CLIP_DUMP").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).unwrap();
        let Ok(plan) = lay_out(&bytes, &LayoutHint::NONE) else {
            continue;
        };
        let Ok(demux) = H264Demux::open(&bytes) else {
            continue;
        };
        let colour = frame_colour(&demux.sps()[0], &bytes).unwrap();
        let convert = YuvToRgb::new(colour.matrix, colour.full_range).unwrap();
        let indices: Vec<usize> = plan
            .layout
            .frame_indices
            .iter()
            .map(|&i| i as usize)
            .collect();
        let (mut i420, mut rgb) = (Vec::new(), Vec::new());
        let decoded = demux.decode_sampled(plan.probe.total_frames as usize, &indices, |yuv| {
            let (w, h) = yuv.dimensions();
            let (sy, su, sv) = yuv.strides();
            for r in 0..h {
                i420.extend_from_slice(&yuv.y()[r * sy..r * sy + w]);
            }
            for r in 0..h / 2 {
                i420.extend_from_slice(&yuv.u()[r * su..r * su + w / 2]);
            }
            for r in 0..h / 2 {
                i420.extend_from_slice(&yuv.v()[r * sv..r * sv + w / 2]);
            }
            rgb.extend(convert.convert((yuv.y(), yuv.u(), yuv.v()), yuv.strides(), (w, h)));
        });
        if decoded.is_err() {
            continue;
        }
        std::fs::write(out.join(format!("{name}.i420")), i420).unwrap();
        std::fs::write(out.join(format!("{name}.rgb")), rgb).unwrap();
        let idx = indices
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(out.join(format!("{name}.idx")), idx).unwrap();
    }
}
