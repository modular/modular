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
//! MiniMax-M3's timestamp frame selection against `PyAV` and MAX: every clip
//! header's presentation timeline as libavformat reports it, and the frame
//! MAX's timestamp walk decodes for each sampled index, from
//! `testdata/m3_presentation_goldens.json`
//! (`generate_m3_presentation_goldens.py`).

use std::path::PathBuf;

use multimodal::{
    minimax_m3::video::{ClipProbe, sample_frame_indices},
    mp4_timing::parse_track_timing,
    parse_mp4_metadata,
};
use serde_json::Value;

const GOLDENS: &str = include_str!("testdata/m3_presentation_goldens.json");

fn header(name: &str) -> Vec<u8> {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "tests/testdata", name]
        .iter()
        .collect();
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn u32s(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("an integer")).expect("a u32"))
        .collect()
}

/// For every clip: the rebuilt timeline equals `PyAV`'s packet times, frame
/// count and rate wherever it can be built; a regular clip's frames are its
/// indices, which MAX's walk confirms; and every other clip probes, and has
/// its frames selected, exactly as MAX selects them.
#[test]
fn timelines_and_frame_selection_match_pyav_and_max() {
    let goldens: Value = serde_json::from_str(GOLDENS).expect("goldens");
    let clips = goldens["clips"].as_object().expect("clips");
    assert_eq!(clips.len(), 19);
    let mut by_timestamp = Vec::new();
    for (name, want) in clips {
        let bytes = header(name);
        let meta = parse_mp4_metadata(&bytes).expect(name);
        let timing = parse_track_timing(&bytes).expect(name);
        let regular = timing.regular().is_ok();
        let presentation = timing.presentation();
        if !regular {
            assert!(presentation.is_ok(), "{name}: {presentation:?}");
            by_timestamp.push(name.as_str());
        }
        if let Ok(presented) = &presentation {
            let pts: Vec<i64> = want["pts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert!(presented.pts == pts, "{name}: presentation times differ");
            assert_eq!(u64::from(presented.frame_count), want["frames"], "{name}");
            assert_eq!(u64::from(presented.timescale), want["timescale"], "{name}");
            let (num, den) = presented.average_rate;
            let rate = if den == 1 {
                num.to_string()
            } else {
                format!("{num}/{den}")
            };
            assert_eq!(rate, want["average_rate"].as_str().unwrap(), "{name}");
        }
        let probe = ClipProbe::from_tables(&meta, &timing).expect(name);
        for case in want["selections"].as_array().unwrap() {
            let fps = case["fps"].as_f64().unwrap();
            let indices = u32s(&case["indices"]);
            assert_eq!(
                sample_frame_indices(probe.total_frames, probe.native_fps, fps),
                indices,
                "{name} at {fps} fps"
            );
            let frames = u32s(&case["frames"]);
            if regular {
                assert_eq!(
                    frames, indices,
                    "{name}: MAX's walk moved a regular clip's frame"
                );
            }
            assert_eq!(
                timing.frame_selection(&indices, None).unwrap(),
                frames,
                "{name} at {fps} fps"
            );
        }
    }
    by_timestamp.sort_unstable();
    assert_eq!(
        by_timestamp,
        [
            "m3_clip_headers/cfr_bframes_noelst_320x240_24fps_10s.mp4",
            "m3_clip_headers/vfr_nob_320x240_30fps.mp4",
            "m3_timestamp_headers/vfr_hevc_bframes_emptyedit_816x720_12s.mp4",
        ]
    );
}

/// The Provider Verifier's 12 s clip: 360 frames at 43200/1451, the first
/// presented at 922 ticks behind its empty edit, and MAX's frames at 1 fps
/// earlier than the indices once the longer frames accumulate.
#[test]
fn the_verifiers_vfr_clip_probes_and_selects_as_max_does() {
    let bytes = header("m3_timestamp_headers/vfr_hevc_bframes_emptyedit_816x720_12s.mp4");
    let timing = parse_track_timing(&bytes).unwrap();
    assert!(timing.regular().is_err());
    let presented = timing.presentation().unwrap();
    assert_eq!(
        (presented.frame_count, presented.average_rate),
        (360, (43200, 1451))
    );
    assert_eq!(presented.pts[0], 922);
    let probe = ClipProbe::from_mp4(&bytes).unwrap();
    assert_eq!(
        (probe.width, probe.height, probe.total_frames),
        (816, 720, 360)
    );
    let indices = sample_frame_indices(360, probe.native_fps, 1.0);
    let frames = timing.frame_selection(&indices, None).unwrap();
    assert_eq!(frames.len(), indices.len());
    assert!(frames.iter().zip(&indices).all(|(f, i)| f <= i));
    assert!(frames.windows(2).all(|w| w[0] <= w[1]));
}
