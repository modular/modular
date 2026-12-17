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
//! The M3 clip path: segment shapes, positions, padding and refusals on the
//! checked-in clips, the scatter against a direct port of MAX's `patchify`,
//! and, when the external fixtures are present, MAX's own packed inputs and
//! verdicts.

use std::path::{Path, PathBuf};

use multimodal::minimax_m3::{
    MediaKind, PROFILE_NAME,
    video::{ClipError, ClipLayout},
};
use serde_json::Value;

use super::*;
use crate::minimax::M3VisionLaunch;

const NOBFRAMES_32: &[u8] =
    include_bytes!("../../../testdata/tiny_32f_g4_8fps_64x64_nobframes.mp4");
const BFRAMES_32: &[u8] = include_bytes!("../../../testdata/tiny_32f_g4_bf2_8fps_64x64.mp4");

fn preprocessor() -> MiniMaxM3Preprocessor {
    MiniMaxM3Preprocessor::new(multimodal::profile(PROFILE_NAME).unwrap()).unwrap()
}

fn fps(fps: f32) -> LayoutHint {
    LayoutHint {
        max_long_side: None,
        fps: Some(fps),
    }
}

/// `patchify` as MAX writes it: `(T, C, H, W)` frames reshaped to
/// `(grid_t, 2, C, h/2, 2, 14, w/2, 2, 14)` and transposed by
/// `(0, 3, 6, 4, 7, 2, 1, 5, 8)`, here as an index map.
fn reference_patchify(frames: &[Vec<f32>], height: usize, width: usize) -> Vec<f32> {
    let (gh, gw) = (height / PATCH, width / PATCH);
    let grid_t = frames.len() / 2;
    let mut out = Vec::with_capacity(grid_t * gh * gw * PATCH_DIM);
    for t in 0..grid_t {
        for bh in 0..gh / 2 {
            for bw in 0..gw / 2 {
                for mh in 0..2 {
                    for mw in 0..2 {
                        for c in 0..3 {
                            for tp in 0..2 {
                                for y in 0..PATCH {
                                    for x in 0..PATCH {
                                        let row = (bh * 2 + mh) * PATCH + y;
                                        let col = (bw * 2 + mw) * PATCH + x;
                                        let frame = &frames[t * 2 + tp];
                                        out.push(frame[c * height * width + row * width + col]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// MAX's pipeline for one clip, step by step on the same decode: `rgb24`
/// frames, float resize to the target, `pad_temporal`, `normalize` to CHW,
/// then `patchify` and bf16, split back into segments.
fn reference_segments(bytes: &[u8], plan: &M3ClipPlan) -> Vec<Vec<u16>> {
    let demux = H264Demux::open(bytes).unwrap();
    let colour = frame_colour(&demux.sps()[0], bytes).unwrap();
    let convert = YuvToRgb::new(colour.matrix, colour.full_range).unwrap();
    let indices: Vec<usize> = plan
        .layout
        .frame_indices
        .iter()
        .map(|&i| i as usize)
        .collect();
    let mut rgb_frames = Vec::new();
    demux
        .decode_sampled(plan.probe.total_frames as usize, &indices, |yuv| {
            rgb_frames.push(convert.convert(
                (yuv.y(), yuv.u(), yuv.v()),
                yuv.strides(),
                yuv.dimensions(),
            ));
        })
        .unwrap();
    reference_segments_from_rgb(&rgb_frames, plan)
}

/// [`reference_segments`] from already-decoded `rgb24` frames, one per
/// sampled index.
fn reference_segments_from_rgb(rgb_frames: &[Vec<u8>], plan: &M3ClipPlan) -> Vec<Vec<u16>> {
    let (th, tw) = plan.layout.frame.target;
    let (src_w, src_h) = (plan.probe.width, plan.probe.height);
    let mut frames = Vec::new();
    for rgb in rgb_frames {
        let hwc = if (tw, th) == (src_w, src_h) {
            rgb.iter().map(|&v| f32::from(v)).collect()
        } else {
            resize_rgb_f32(rgb, src_w, src_h, tw, th)
        };
        let (h, w) = (th as usize, tw as usize);
        let mut chw = vec![0f32; 3 * h * w];
        for (i, px) in hwc.as_chunks::<3>().0.iter().enumerate() {
            for (c, &(mean, std)) in normalization().iter().enumerate() {
                chw[c * h * w + i] = ((px[c] / 255.0) - mean) / std;
            }
        }
        frames.push(chw);
    }
    if frames.len() % 2 == 1 {
        frames.push(frames.last().unwrap().clone());
    }
    let rows = reference_patchify(&frames, th as usize, tw as usize);
    let bits: Vec<u16> = rows.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    let per_run = plan.layout.frame.grid_h as usize * plan.layout.frame.grid_w as usize * PATCH_DIM;
    plan.layout
        .segments()
        .map(|s| bits[s.first_run as usize * per_run..][..s.runs as usize * per_run].to_vec())
        .collect()
}

#[test]
fn a_short_clip_is_one_segment_with_its_odd_frame_repeated() {
    let pre = preprocessor();
    let plan = pre.plan_clip(NOBFRAMES_32, &LayoutHint::NONE).unwrap();
    // 32 frames at 8 fps sampled at 1 fps; 64x64 lifts to the 112 floor.
    assert_eq!(plan.layout.frame_indices, [0, 8, 16, 24, 31]);
    assert_eq!(plan.layout.frame.target, (112, 112));
    assert_eq!(
        (plan.layout.grid_t, plan.layout.frame.tokens_per_run),
        (3, 16)
    );
    let segments = pre.preprocess_clip(NOBFRAMES_32, &plan).unwrap();
    assert_eq!(segments.len(), 1);
    let s = &segments[0];
    assert_eq!(s.grid_thw, [3, 8, 8]);
    assert_eq!((s.num_patches, s.num_soft_tokens), (192, 48));
    assert_eq!(s.segment_patches, [192]);
    // The fifth frame fills both slots of the third group.
    for row in s.pixel_values.as_chunks::<PATCH_DIM>().0.iter().skip(128) {
        for c in 0..3 {
            let channel = &row[c * 2 * FRAME_PATCH..][..2 * FRAME_PATCH];
            assert_eq!(channel[..FRAME_PATCH], channel[FRAME_PATCH..]);
        }
    }
    assert_eq!(
        segments,
        vec![
            M3VisionInputs::from_grid(reference_segments(NOBFRAMES_32, &plan).remove(0), [3, 8, 8])
                .unwrap()
        ]
    );
}

/// At 5 fps the 4 s clip samples 17 frames: nine groups, so segments of 4,
/// 4 and 1 groups, each with its own `t` from 0 and each equal to the
/// matching slice of MAX's whole-clip `patchify`.
#[test]
fn a_long_clip_splits_into_segments_of_four_groups() {
    let pre = preprocessor();
    for clip in [NOBFRAMES_32, BFRAMES_32] {
        let plan = pre.plan_clip(clip, &fps(5.0)).unwrap();
        assert_eq!(plan.layout.frame_indices.len(), 17);
        assert_eq!(plan.layout.grid_t, 9);
        let segments = pre.preprocess_clip(clip, &plan).unwrap();
        let reference = reference_segments(clip, &plan);
        assert_eq!(segments.len(), 3);
        for ((segment, runs), rows) in segments.iter().zip([4, 4, 1]).zip(reference) {
            assert_eq!(segment.grid_thw, [runs, 8, 8]);
            assert_eq!(segment.segment_patches, [runs * 64]);
            let t: Vec<i32> = segment.pos_ids.iter().step_by(3).copied().collect();
            assert_eq!(t.first(), Some(&0));
            assert_eq!(t.iter().max(), Some(&(i32::try_from(runs).unwrap() - 1)));
            assert!(segment.pixel_values == rows, "segment of {runs} groups");
        }
        // Packed together they are MAX's single launch over the clip.
        let launch = M3VisionLaunch::pack(&segments.iter().collect::<Vec<_>>()).unwrap();
        assert_eq!(launch.cu_seqlens, [0, 256, 512, 576]);
        assert_eq!(launch.max_seqlen, 256);
    }
}

/// The same pixels through the double resize MAX applies when a long-side
/// target overshoots the area budget, and through the no-resize path.
#[test]
fn every_resize_path_matches_the_float_reference() {
    let pre = preprocessor();
    let plan = pre.plan_clip(NOBFRAMES_32, &LayoutHint::NONE).unwrap();
    for frame in [
        // Decoded size: no resize at all.
        multimodal::minimax_m3::video::FrameLayout {
            target: (64, 64),
            resized: (56, 56),
            grid_h: 4,
            grid_w: 4,
            tokens_per_run: 4,
        },
        multimodal::minimax_m3::video::FrameLayout {
            target: (140, 112),
            resized: (84, 56),
            grid_h: 6,
            grid_w: 4,
            tokens_per_run: 6,
        },
    ] {
        let layout = ClipLayout {
            frame,
            ..plan.layout.clone()
        };
        let mut writer = ClipWriter::new(&layout);
        let rgb: Vec<u8> = (0..64 * 64 * 3)
            .map(|i| u8::try_from(i * 7 % 251).unwrap())
            .collect();
        writer.push_frame(&rgb, (64, 64));
        let (th, tw) = frame.target;
        let (rh, rw) = frame.resized;
        let at_target: Vec<f32> = if (th, tw) == (64, 64) {
            rgb.iter().map(|&v| f32::from(v)).collect()
        } else {
            resize_rgb_f32(&rgb, 64, 64, tw, th)
        };
        let resized = resize_rgb_f32(&at_target, tw, th, rw, rh);
        let mut expected = ClipWriter::new(&layout);
        expected.write(&resized);
        assert!(writer.segments == expected.segments, "{frame:?}");
    }
}

#[test]
fn header_refusals_are_typed_before_any_decode() {
    let pre = preprocessor();
    // An edit that starts past the first frame's presentation time: the
    // index-selected frames would not be the ones MAX selects.
    let mut shifted = NOBFRAMES_32.to_vec();
    let at = shifted.windows(4).position(|w| w == b"elst").unwrap();
    shifted[at + 16..at + 20].copy_from_slice(&512u32.to_be_bytes());
    assert!(matches!(
        pre.plan_clip(&shifted, &LayoutHint::NONE),
        Err(PreprocessError::Clip(ClipError::IrregularTiming(_)))
    ));
    // A long side off the 28 grid is not a tier.
    let hint = LayoutHint {
        max_long_side: Some(690),
        fps: None,
    };
    assert!(matches!(
        pre.plan_clip(NOBFRAMES_32, &hint),
        Err(PreprocessError::Clip(ClipError::Hint(_)))
    ));
    assert!(matches!(
        pre.plan_clip(b"not an mp4", &LayoutHint::NONE),
        Err(PreprocessError::Clip(ClipError::Container(_)))
    ));
    let cap =
        usize::try_from(multimodal::profile(PROFILE_NAME).unwrap().max_video_bytes()).unwrap();
    assert!(matches!(
        pre.plan_clip(&vec![0; cap + 1], &LayoutHint::NONE),
        Err(PreprocessError::TooLarge(_))
    ));
}

/// Rewrites a moov-last MP4 as moov-first, its chunk offsets moved past the
/// relocated `moov`, then cuts the `mdat` to `keep` of its bytes: a download
/// that stopped early, whose sample table still declares every frame.
fn faststart_truncated(bytes: &[u8], keep: f64) -> Vec<u8> {
    let mut boxes = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        boxes.push((&bytes[at + 4..at + 8], &bytes[at..at + size]));
        at += size;
    }
    let find = |kind: &[u8]| boxes.iter().find(|(k, _)| *k == kind).unwrap().1;
    let (ftyp, mdat) = (find(b"ftyp"), find(b"mdat"));
    let mut moov = find(b"moov").to_vec();
    let stco = moov.windows(4).position(|w| w == b"stco").unwrap();
    let count = u32::from_be_bytes(moov[stco + 8..stco + 12].try_into().unwrap()) as usize;
    let mdat_at = bytes.windows(4).position(|w| w == b"mdat").unwrap() - 4;
    let new_mdat_at = ftyp.len() + moov.len();
    for i in 0..count {
        let at = stco + 12 + 4 * i;
        let offset = u32::from_be_bytes(moov[at..at + 4].try_into().unwrap()) as usize;
        let moved = u32::try_from(offset - mdat_at + new_mdat_at).unwrap();
        moov[at..at + 4].copy_from_slice(&moved.to_be_bytes());
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        reason = "a test fixture's byte count"
    )]
    let cut = (mdat.len() as f64 * keep) as usize;
    [ftyp, &moov, &mdat[..cut]].concat()
}

/// A clip whose data ends before its sample table does lays out (the header
/// is whole) but is refused at decode, never filled.
#[test]
fn a_truncated_clip_is_refused_at_decode() {
    let pre = preprocessor();
    let whole = faststart_truncated(NOBFRAMES_32, 1.0);
    let plan = pre.plan_clip(&whole, &LayoutHint::NONE).unwrap();
    assert_eq!(
        pre.preprocess_clip(&whole, &plan).unwrap(),
        pre.preprocess_clip(NOBFRAMES_32, &plan).unwrap(),
        "moving the moov must not change the frames"
    );
    let cut = faststart_truncated(NOBFRAMES_32, 0.6);
    let plan = pre.plan_clip(&cut, &LayoutHint::NONE).unwrap();
    assert!(matches!(
        pre.preprocess_clip(&cut, &plan),
        Err(PreprocessError::Decode(_))
    ));
}

#[test]
fn a_profile_without_video_lays_no_clip_out() {
    assert!(preprocessor().serves_video());
    let video = multimodal::profile(PROFILE_NAME).unwrap().video().unwrap();
    assert!(check_video_config(&video).is_ok());
    let image = multimodal::profile(PROFILE_NAME).unwrap().vision();
    assert!(matches!(
        check_video_config(&image),
        Err(PreprocessError::Config(_))
    ));
}

/// HEVC clips (`parity/video_hevc_reference.py`) and `PyAV`'s x86-64 RGB of
/// every frame: the decoder's half of MAX's pipeline, taken as given.
#[cfg(feature = "hevc")]
const HEVC_CLIPS: [(&str, &[u8], &[u8]); 3] = [
    (
        "hvc1 bt709 full",
        include_bytes!("../../../testdata/tiny_16f_g4_8fps_64x64_hvc1_bt709full.mp4"),
        include_bytes!("../../../testdata/tiny_16f_g4_8fps_64x64_hvc1_bt709full.rgb"),
    ),
    (
        "hev1 b-frames",
        include_bytes!("../../../testdata/tiny_16f_g4_bf2_8fps_64x64_hev1.mp4"),
        include_bytes!("../../../testdata/tiny_16f_g4_bf2_8fps_64x64_hev1.rgb"),
    ),
    (
        "main10",
        include_bytes!("../../../testdata/tiny_8f_8fps_64x64_main10.mp4"),
        include_bytes!("../../../testdata/tiny_8f_8fps_64x64_main10.rgb"),
    ),
];

/// An HEVC clip lays out from its header like an H.264 one and packs to
/// exactly what MAX's resize, `pad_temporal`, `normalize` and `patchify`
/// make of `PyAV`'s frames, at the default rate and at one that splits the
/// clip into segments.
#[cfg(feature = "hevc")]
#[test]
fn hevc_clips_pack_to_maxs_inputs_on_pyavs_frames() {
    const FRAME_BYTES: usize = 64 * 64 * 3;
    let pre = preprocessor();
    for (name, bytes, reference_rgb) in HEVC_CLIPS {
        // Main 10 converts through libswscale, refused before version 9.
        if name == "main10" && crate::hevc::swscale_major() < crate::hevc::MIN_SWSCALE_MAJOR {
            continue;
        }
        for hint in [LayoutHint::NONE, fps(5.0)] {
            let plan = pre.plan_clip(bytes, &hint).unwrap();
            let sampled: Vec<Vec<u8>> = plan
                .layout
                .frame_indices
                .iter()
                .map(|&i| reference_rgb[i as usize * FRAME_BYTES..][..FRAME_BYTES].to_vec())
                .collect();
            let reference = reference_segments_from_rgb(&sampled, &plan);
            let segments = pre.preprocess_clip(bytes, &plan).unwrap();
            assert_eq!(segments.len(), reference.len(), "{name} {hint:?}");
            for (n, (segment, rows)) in segments.iter().zip(reference).enumerate() {
                assert!(
                    segment.pixel_values == rows,
                    "{name} {hint:?}: segment {n} differs from MAX on PyAV's frames"
                );
            }
        }
    }
}

/// Checks a clip against `parity/video_vfr_reference.py`'s record of MAX's
/// own `_decode_frames_sampled` on it: at every recorded rate the plan keeps
/// MAX's sampled indices for the layout, decodes exactly the frames MAX
/// returned, and packs to MAX's pipeline run on `PyAV`'s copies of them.
/// Returns how many sampled frames are not the frame at their index.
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
    let pre = preprocessor();
    let mut moved = 0;
    for case in reference["cases"].as_array().unwrap() {
        #[allow(clippy::cast_possible_truncation, reason = "a sampling rate")]
        let rate = case["fps"].as_f64().unwrap() as f32;
        let plan = pre.plan_clip(clip, &fps(rate)).unwrap();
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
        let sampled: Vec<Vec<u8>> = frames
            .iter()
            .map(|frame| {
                let at = stored.binary_search(frame).expect("a stored frame");
                rgb[at * frame_bytes..][..frame_bytes].to_vec()
            })
            .collect();
        let want = reference_segments_from_rgb(&sampled, &plan);
        let got = pre.preprocess_clip(clip, &plan).unwrap();
        assert_eq!(got.len(), want.len(), "{rate} fps");
        for (n, (segment, rows)) in got.iter().zip(want).enumerate() {
            assert!(
                segment.pixel_values == rows,
                "{rate} fps: segment {n} differs"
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
    let pre = preprocessor();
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
        match pre.plan_clip(&clip, &LayoutHint::NONE) {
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
    match preprocessor().plan_clip(clip, &LayoutHint::NONE) {
        Err(PreprocessError::UnsupportedVideoCodec(message)) => {
            assert!(message.contains("`hevc` feature"), "{message}");
        }
        other => panic!("expected a codec refusal, got {other:?}"),
    }
}

// External references, each skipped when its directory variable is unset.

fn env_dir(var: &str) -> Option<PathBuf> {
    let dir = std::env::var_os(var).map(PathBuf::from);
    if dir.is_none() {
        eprintln!("{var} unset; skipping");
    }
    dir
}

/// A `.npy` file's little-endian payload and shape.
fn read_npy(path: &Path) -> (Vec<u8>, Vec<usize>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let header_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
    let shape = header
        .split("'shape': (")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap();
    let shape = shape
        .split(',')
        .filter_map(|d| d.trim().parse().ok())
        .collect();
    (bytes[10 + header_len..].to_vec(), shape)
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// The sampled frames of the B-frame reference clip whose planes `OpenH264`
/// decodes differently from libavcodec (`.work/m3-vision/v-b/compare_decode.py`
/// against `PyAV` 17.0.1 at `thread_count = 1`: 30 to 945 of 115,200 samples
/// per frame, up to 160 levels); its other five frames decode identically.
const OPENH264_DRIFT_FRAMES: [u32; 6] = [24, 72, 120, 168, 216, 239];

/// V2c for video: MAX's packed `minimax_m3_vision` inputs for the reference
/// clips (`maxref/6l/v5`, decoded by MAX at `thread_count = 1`) against
/// Mach's segments packed into one launch, as MAX packs the clip. Every
/// value is MAX's except those of frames `OpenH264` decodes differently: all
/// of the B-frame-free clip, and the B-frame clip's frames whose planes
/// agree, are bit-exact, so the residual is decode drift alone.
///
/// Needs `M3_VISION_MAXREF_DIR` (the `v5` directory) and
/// `M3_VISION_FIXTURES_DIR`.
#[test]
#[ignore = "needs M3_VISION_MAXREF_DIR and M3_VISION_FIXTURES_DIR"]
#[allow(
    clippy::too_many_lines,
    reason = "one reference check per packed input"
)]
fn reference_clips_pack_to_maxs_inputs() {
    let (Some(maxref), Some(fixtures)) = (
        env_dir("M3_VISION_MAXREF_DIR"),
        env_dir("M3_VISION_FIXTURES_DIR"),
    ) else {
        return;
    };
    let index: Value =
        serde_json::from_slice(&std::fs::read(maxref.join("index.json")).unwrap()).unwrap();
    let pre = preprocessor();
    let mut checked = 0;
    for item in index["items"].as_array().unwrap() {
        if item["modality"] != "video" || item["video_decode_thread_count"] != 1 {
            continue;
        }
        let name = item["item"].as_str().unwrap();
        let path = Path::new(item["path"].as_str().unwrap());
        let bytes = std::fs::read(fixtures.join("videos").join(path.file_name().unwrap())).unwrap();
        let plan = pre.plan_clip(&bytes, &LayoutHint::NONE).unwrap();
        let sampled: Vec<u32> = item["frame_selection"]["sampled_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(plan.layout.frame_indices, sampled, "{name}: sampled frames");
        let segments = pre.preprocess_clip(&bytes, &plan).unwrap();
        let encode_grids: Vec<[u32; 3]> = segments.iter().map(|s| s.grid_thw).collect();
        let want_grids: Vec<[u32; 3]> = item["encode_grids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| std::array::from_fn(|i| u32::try_from(g[i].as_u64().unwrap()).unwrap()))
            .collect();
        assert_eq!(encode_grids, want_grids, "{name}: segment grids");
        let launch = M3VisionLaunch::pack(&segments.iter().collect::<Vec<_>>()).unwrap();
        let array =
            |field: &str| read_npy(&maxref.join(item["arrays"][field]["file"].as_str().unwrap()));
        assert_eq!(i32s(&array("pos_ids").0), launch.pos_ids, "{name}: pos_ids");
        assert_eq!(
            u32s(&array("cu_seqlens").0),
            launch.cu_seqlens,
            "{name}: cu_seqlens"
        );
        assert_eq!(
            u32s(&array("max_seqlen").0),
            [launch.max_seqlen],
            "{name}: max_seqlen"
        );
        assert_eq!(
            i32s(&array("max_grid_size").0),
            [launch.max_grid_size],
            "{name}: max_grid_size"
        );
        let (pixels, shape) = array("pixel_values");
        assert_eq!(
            shape,
            [launch.num_patches, PATCH_DIM],
            "{name}: pixel_values shape"
        );
        let max = u16s(&pixels);
        // Per sampled frame: values differing from MAX, and the largest
        // difference. A frame's values sit in its group's rows, in its slot
        // of each channel; the padded slot belongs to the last frame.
        let frame = plan.layout.frame;
        let rows_per_run = frame.grid_h as usize * frame.grid_w as usize;
        let sampled = plan.layout.frame_indices.len();
        let mut per_frame = vec![(0usize, 0f32); sampled];
        for (i, (&a, &b)) in max.iter().zip(&launch.pixel_values).enumerate() {
            if a != b {
                let (row, feature) = (i / PATCH_DIM, i % PATCH_DIM);
                let slot = (feature % (2 * FRAME_PATCH)) / FRAME_PATCH;
                let k = (2 * (row / rows_per_run) + slot).min(sampled - 1);
                per_frame[k].0 += 1;
                per_frame[k].1 = per_frame[k].1.max((bf16_to_f32(a) - bf16_to_f32(b)).abs());
            }
        }
        let differing: Vec<u32> = (0..sampled)
            .filter(|&k| per_frame[k].0 > 0)
            .map(|k| plan.layout.frame_indices[k])
            .collect();
        for (&frame, &(count, worst)) in plan.layout.frame_indices.iter().zip(&per_frame) {
            if count > 0 {
                eprintln!("{name}: frame {frame}: {count} bf16 values differ (max |diff| {worst})");
            }
        }
        let total: usize = per_frame.iter().map(|(n, _)| n).sum();
        eprintln!(
            "{name}: {total} of {} bf16 pixel values differ from MAX",
            max.len()
        );
        let drift: &[u32] = match name {
            "cfr_bframes_elst_320x240_24fps_10s" => &OPENH264_DRIFT_FRAMES,
            _ => &[],
        };
        assert_eq!(
            differing, drift,
            "{name}: frames whose rows differ from MAX are not the frames OpenH264 decodes \
             differently"
        );
        checked += 1;
    }
    assert_eq!(checked, 2, "both reference clips");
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
/// D2 verdict says so; every clip MAX serves at the default tier then
/// decodes, except the truncated one, which is refused.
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
    let pre = preprocessor();
    let (mut laid_out, mut refused, mut decoded) = (0, 0, 0);
    for clip in manifest["videos"].as_array().unwrap() {
        let file = clip["file"].as_str().unwrap();
        let path = match file.strip_prefix("repo:") {
            Some(rel) => repo.join(rel),
            None => dir.join(file),
        };
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let regular = clip["mp4_tables"]["d2_phase1_regular"].as_bool().unwrap();
        for (case_name, case) in clip["max_sampler"].as_object().unwrap() {
            let got = pre.plan_clip(&bytes, &hint_for(case));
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
        let default = &clip["max_sampler"]["fps1_default"];
        if !regular || default.get("refused").is_some() {
            continue;
        }
        let plan = pre.plan_clip(&bytes, &LayoutHint::NONE).unwrap();
        let result = pre.preprocess_clip(&bytes, &plan);
        if file.contains("truncated") {
            assert!(
                matches!(result, Err(PreprocessError::Decode(_))),
                "{file}: {result:?}"
            );
            refused += 1;
        } else {
            let segments = result.unwrap_or_else(|e| panic!("{file}: {e}"));
            let rows: u32 = segments
                .iter()
                .map(|s| u32::try_from(s.num_soft_tokens).unwrap())
                .sum();
            assert_eq!(u64::from(rows), plan.layout.total_tokens(), "{file}: rows");
            decoded += 1;
        }
    }
    eprintln!("{laid_out} layouts match MAX, {refused} refusals, {decoded} clips decoded");
    assert!(laid_out > 0 && refused > 0 && decoded > 0);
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
    let pre = preprocessor();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).unwrap();
        let Ok(plan) = pre.plan_clip(&bytes, &LayoutHint::NONE) else {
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

fn pixels_within(actual: &[f32], expected: &[f32], atol: f64) -> bool {
    !actual.is_empty()
        && actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(&a, &b)| {
            a.is_finite() && b.is_finite() && (f64::from(a) - f64::from(b)).abs() <= atol
        })
}

#[test]
fn pixel_tolerance_rejects_outliers() {
    let manifest: Value =
        serde_json::from_str(include_str!("../../../parity/pixel_measurements.json")).unwrap();
    for stage in ["raw_atol", "image_atol", "video_atol"] {
        let atol = manifest[stage].as_f64().unwrap();
        assert!(pixels_within(&[0.0, 255.0], &[0.0, 255.0], atol));
        assert!(!pixels_within(&[0.0, 256.0], &[0.0, 255.0], atol));
        assert!(!pixels_within(&[f32::NAN], &[0.0], atol));
        assert!(!pixels_within(&[], &[], atol));
        assert!(!pixels_within(&[0.0], &[0.0, 0.0], atol));
    }
}

fn read_pixel_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect()
}

/// Replays identical decoded tensors, isolating preprocessing from decoder drift.
#[test]
#[ignore = "requires M3_PIXEL_REFERENCES from minimax_m3_pixel_gate.py"]
fn runtime_pixels_match_current_max() {
    let root = PathBuf::from(std::env::var_os("M3_PIXEL_REFERENCES").unwrap());
    replay_pixel_references(&root);
}

#[test]
fn checked_in_pixels_match_current_max() {
    replay_pixel_references(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/minimax_m3/pixels"),
    );
}

fn replay_pixel_references(root: &Path) {
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
    let limits: Value =
        serde_json::from_str(include_str!("../../../parity/pixel_measurements.json")).unwrap();
    for stage in ["raw_atol", "image_atol", "video_atol"] {
        assert_eq!(manifest[stage], limits[stage], "changed {stage}");
    }
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let dim =
            |key: &str, index: usize| u32::try_from(case[key][index].as_u64().unwrap()).unwrap();
        let (frames, height, width) = (
            dim("source_thwc", 0),
            dim("source_thwc", 1),
            dim("source_thwc", 2),
        );
        assert_eq!(dim("source_thwc", 3), 3);
        let (dh, dw) = (dim("target_hw", 0), dim("target_hw", 1));
        let input = std::fs::read(root.join(case["input.u8"]["file"].as_str().unwrap())).unwrap();
        let frame_size = usize::try_from(height * width * 3).unwrap();
        assert_eq!(input.len(), frame_size * usize::try_from(frames).unwrap());
        let raw: Vec<f32> = input
            .chunks_exact(frame_size)
            .flat_map(|rgb| resize_rgb_f32(rgb, width, height, dw, dh))
            .collect();
        let reference = read_pixel_f32(&root.join(case["resize.f32"]["file"].as_str().unwrap()));
        assert!(
            pixels_within(&raw, &reference, manifest["raw_atol"].as_f64().unwrap()),
            "{} raw",
            case["name"]
        );
        let is_image = case["image"].as_bool().unwrap();
        let bits = if is_image {
            assert_eq!(frames, 1);
            let image = image::RgbImage::from_raw(width, height, input).unwrap();
            let rounded = crate::minimax::resize::resize_rgb_u8(&image, dw, dh);
            let actual_u8: Vec<f32> = rounded.as_raw().iter().map(|&v| f32::from(v)).collect();
            let reference_u8: Vec<f32> = reference
                .iter()
                .map(|v| v.round_ties_even().clamp(0.0, 255.0))
                .collect();
            assert!(
                pixels_within(&actual_u8, &reference_u8, 1.0),
                "{} uint8",
                case["name"]
            );
            preprocessor()
                .inputs_for(image, [1, dh / PATCH_SIZE, dw / PATCH_SIZE])
                .unwrap()
                .pixel_values
        } else {
            let layout = ClipLayout {
                frame_indices: (0..frames).collect(),
                native_fps: 1.0,
                frame: multimodal::minimax_m3::video::FrameLayout {
                    target: (dh, dw),
                    resized: (dh, dw),
                    grid_h: dh / PATCH_SIZE,
                    grid_w: dw / PATCH_SIZE,
                    tokens_per_run: (dh / PATCH_SIZE) * (dw / PATCH_SIZE) / 4,
                },
                grid_t: frames.div_ceil(TEMPORAL_PATCH_SIZE),
                labels: Vec::new(),
                temporal_patch_size: TEMPORAL_PATCH_SIZE,
                groups_per_segment: SEGMENT_MAX_GRID_T,
            };
            let mut writer = ClipWriter::new(&layout);
            for rgb in input.chunks_exact(frame_size) {
                writer.push_frame(rgb, (width, height));
            }
            writer
                .finish()
                .unwrap()
                .into_iter()
                .flat_map(|item| item.pixel_values)
                .collect()
        };
        let actual: Vec<f32> = bits
            .into_iter()
            .map(|v| f32::from_bits(u32::from(v) << 16))
            .collect();
        let reference = read_pixel_f32(&root.join(case["pixels.f32"]["file"].as_str().unwrap()));
        let stage = if is_image { "image_atol" } else { "video_atol" };
        assert!(
            pixels_within(&actual, &reference, manifest[stage].as_f64().unwrap()),
            "{} {stage}",
            case["name"]
        );
    }
    eprintln!(
        "{} decoded image/video cases passed all Mach/MAX pixel gates",
        cases.len()
    );
}
