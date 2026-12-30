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
//! GLM-5.3-Flash clips laid out per temporal patch, against MAX's
//! `Glm5NextVideoProcessor`, from `testdata/glm5_next/video_goldens.json`
//! (`parity/glm5_next_video_goldens_reference.py`): the sampler, the canvas
//! and content size, and each clip's frames, runs and labels, from the
//! container header alone. The pixels are the graph's, which `engine-rt`'s
//! tests hold to the same goldens.

use multimodal::{
    ResizeStrategy, glm5_next,
    glm5_next::video::{VIDEO_CONFIG, sample_frames, video_canvas},
};
use serde_json::Value;

use super::*;

fn goldens() -> Value {
    serde_json::from_str(include_str!("../../testdata/glm5_next/video_goldens.json")).expect("JSON")
}

fn testdata(file: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/testdata/glm5_next/{file}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the clip")
}

fn u32s(value: &Value) -> Vec<u32> {
    serde_json::from_value(value.clone()).expect("u32s")
}

fn pair(value: &Value) -> (u32, u32) {
    let [a, b] = u32s(value)[..] else {
        panic!("a pair: {value}");
    };
    (a, b)
}

fn profile() -> &'static Profile {
    multimodal::profile("glm5_next").expect("registered")
}

#[test]
fn the_sampler_matches_the_reference() {
    let cases = goldens()["sampler_cases"]
        .as_array()
        .expect("cases")
        .clone();
    assert!(cases.len() > 600);
    for case in cases {
        let total = u32::try_from(case["total"].as_u64().expect("total")).unwrap();
        let fps = case["fps"].as_f64().expect("fps");
        // The generator's own fallback duration is `None`; the rest pass
        // `total / fps`.
        let duration = match case.get("duration") {
            Some(Value::Null) => None,
            Some(d) => d.as_f64(),
            None => Some(f64::from(total) / fps),
        };
        let max_frames = case["max_frames"]
            .as_u64()
            .map_or(2048, |m| u32::try_from(m).unwrap());
        assert_eq!(
            sample_frames(total, fps, duration, 2.0, max_frames),
            u32s(&case["indices"]),
            "total {total} fps {fps} max_frames {max_frames} duration {duration:?}"
        );
    }
}

#[test]
fn the_canvas_and_content_match_the_reference_with_and_without_the_entry_cap() {
    let ResizeStrategy::Glm5NextSmartResize {
        temporal_patch_size,
        min_tokens,
        ..
    } = VIDEO_CONFIG.strategy
    else {
        unreachable!("the video config is GLM's");
    };
    let factor = VIDEO_CONFIG.patch_size * VIDEO_CONFIG.merge_size;
    for case in goldens()["canvas_cases"].as_array().expect("cases") {
        let mut config = VIDEO_CONFIG;
        let ResizeStrategy::Glm5NextSmartResize {
            max_entry_tokens, ..
        } = &mut config.strategy
        else {
            unreachable!("the video config is GLM's");
        };
        *max_entry_tokens = case["entry_cap"]
            .as_u64()
            .map_or(0, |c| u32::try_from(c).unwrap());
        let (h, w) = (
            u32::try_from(case["h"].as_u64().unwrap()).unwrap(),
            u32::try_from(case["w"].as_u64().unwrap()).unwrap(),
        );
        let frames = u32::try_from(case["frames"].as_u64().unwrap()).unwrap();
        let got = video_canvas(&config, h, w, frames).ok();
        let want = case["canvas_hw"]
            .as_array()
            .map(|_| pair(&case["canvas_hw"]));
        assert_eq!(got, want, "{h}x{w} x{frames} cap {:?}", case["entry_cap"]);
        if let (Some(canvas), Some(_)) = (got, case["content_hw"].as_array()) {
            let content = glm5_next::content_size(
                h,
                w,
                canvas,
                frames,
                temporal_patch_size,
                factor,
                min_tokens,
            );
            assert_eq!(content, pair(&case["content_hw"]), "content of {h}x{w}");
        }
    }
}

/// Each golden clip lays out from its header as MAX's processor samples and
/// sizes it: one two-frame run per temporal patch, resized to the content
/// size and padded to the canvas.
#[test]
fn clips_lay_out_per_temporal_patch_as_the_max_processor_does() {
    let clips = goldens()["clips"].as_array().expect("clips").clone();
    assert!(!clips.is_empty());
    for case in clips {
        let file = case["file"].as_str().expect("file");
        let (clip, layout) = plan_temporal_patch_clip(profile(), &testdata(file)).expect(file);
        let [grid_t, grid_h, grid_w] = u32s(&case["grid_thw"])[..] else {
            panic!("{file}: a grid");
        };
        assert_eq!(
            (layout.grid_t, layout.grid_h, layout.grid_w),
            (grid_t, grid_h, grid_w)
        );
        assert_eq!(layout.frame_indices, u32s(&case["frame_indices"]), "{file}");
        let labels: Vec<String> = serde_json::from_value(case["labels"].clone()).unwrap();
        assert_eq!(layout.labels, labels, "{file}");
        assert_eq!(
            layout.tokens_per_run,
            u32::try_from(case["tokens_per_run"].as_u64().unwrap()).unwrap(),
            "{file}"
        );
        let (canvas, content) = (pair(&case["canvas_hw"]), pair(&case["content_hw"]));
        assert_eq!((layout.canvas, layout.content), (canvas, content), "{file}");
        let side = |(h, w): (u32, u32)| [i64::from(h), i64::from(w)];
        assert_eq!(clip.sizes, [side(content), side(canvas)], "{file}");
        assert_eq!((clip.run_frames, clip.group), (2, 2), "{file}");
        // Regular clips decode the sampled indices themselves.
        let frames: Vec<usize> = layout.frame_indices.iter().map(|&i| i as usize).collect();
        assert_eq!(clip.frames, frames, "{file}");
        assert_eq!(
            (clip.size, clip.total_frames),
            (
                (
                    u32::try_from(case["width"].as_u64().unwrap()).unwrap(),
                    u32::try_from(case["height"].as_u64().unwrap()).unwrap()
                ),
                usize::try_from(case["total_frames"].as_u64().unwrap()).unwrap()
            ),
            "{file}"
        );
    }
}

#[test]
fn a_profile_without_a_temporal_patch_layout_or_a_non_clip_is_refused() {
    let clip = testdata("video_walk_24fps.mp4");
    assert!(matches!(
        plan_temporal_patch_clip(multimodal::profile("qwen3_5").unwrap(), &clip),
        Err(PreprocessError::Config(_))
    ));
    assert!(matches!(
        plan_temporal_patch_clip(profile(), b"not an mp4"),
        Err(PreprocessError::Clip(_))
    ));
}
