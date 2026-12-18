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
//! Each family's exported `vision_preprocess` graph, run through
//! [`CpuGraphRunner`] on the preprocessing goldens' images. Qwen3.5's graph
//! matches MAX's goldens, which Pillow resized, at every sampled pixel; every
//! family's items take the layout its `vision_config.json` declares.
//!
//! The MEFs are built by `//max/mach:test_mefs`, which CI's native-deps step
//! builds; `max/mach/tools/test-mefs/gen_vision_preprocess_mef.py` exports them.
//! MiniMax-M3's tests are in `vision_preprocess_graph_m3_test.rs`, since its
//! graph builds only in the internal tree.
//!
//! Each process sets the JIT environment once, which is sound only with no
//! other thread running, so run these under `cargo nextest` (one process per
//! test, as CI does) or `cargo test -- --test-threads=1`.

mod common;
mod vision;

use std::{io::Cursor, path::Path};

use common::{exported_vision_config, preprocess_artifact, runner, temp_artifact, testdata};
use engine_core::{
    ClipItemPreprocessor, Dtype, FrameItemPreprocessor, ImageItemPreprocessor,
    VideoItemPreprocessor, VideoPipeline,
    mrope::RunPositions,
    pipeline_artifact::{PipelineArtifact, test_support},
    request::EmbeddingSource,
    vision_plan::{HostTensor, VisionInputs, test_plans},
};
use engine_rt::{
    cpu_graph::CpuGraphRunner,
    vision_preprocess_graph::{GraphImagePreprocessor, GraphVideoPreprocessor},
};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use multimodal::minimax_m3::LayoutHint;
use serde_json::Value;
use vision::{CLIPS, clip, run_graph, video_graph};

fn floats(t: &HostTensor) -> Vec<f32> {
    match t.dtype {
        Dtype::Float32 => t
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        Dtype::Bfloat16 => t
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect(),
        other => panic!("{other:?} is not a float dtype"),
    }
}

/// Checks the graph's pixel values at a golden's sampled indices against
/// MAX's tokenizer, which resizes with Pillow, bit for bit.
fn assert_samples_match(name: &str, pixels: &HostTensor, golden: &Value) {
    let got = floats(pixels);
    let len = usize::try_from(golden["len"].as_u64().expect("a length")).expect("fits");
    assert_eq!(got.len(), len, "{name}");
    let indices = golden["sample_indices"].as_array().expect("indices");
    let values = golden["sample_values"].as_array().expect("values");
    assert_eq!(indices.len(), values.len(), "{name}");
    assert!(!indices.is_empty(), "{name}");
    for (i, bits) in indices.iter().zip(values) {
        let i = usize::try_from(i.as_u64().expect("an index")).expect("fits");
        let want = u32::try_from(bits.as_u64().expect("f32 bits")).expect("32 bits");
        assert_eq!(got[i].to_bits(), want, "{name}[{i}]");
    }
}

/// The resize-parity image of `vision-preprocess`'s tests and
/// `parity/qwen_goldens_reference.py`.
#[allow(clippy::cast_possible_truncation)]
fn synth_png(w: u32, h: u32) -> Vec<u8> {
    let image = RgbImage::from_fn(w, h, |x, y| {
        let gx = (x * 255) / (w - 1).max(1);
        let gy = (y * 255) / (h - 1).max(1);
        let avg = u32::midpoint(gx, gy);
        if (x / 16 + y / 16) % 2 == 0 {
            Rgb([gx as u8, gy as u8, avg as u8])
        } else {
            Rgb([(255 - gx) as u8, (255 - gy) as u8, (255 - avg) as u8])
        }
    });
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut png, ImageFormat::Png)
        .expect("PNG encodes");
    png.into_inner()
}

#[test]
fn qwen_graph_matches_max_at_every_sampled_pixel() {
    let mut graph = runner("qwen3_5");
    let profile = multimodal::profile("qwen3_5").expect("a profile");
    let dir = testdata("qwen");
    let goldens: Value =
        serde_json::from_slice(&std::fs::read(dir.join("goldens.json")).expect("goldens"))
            .expect("JSON");
    let cases = goldens["image_cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let name = case["name"].as_str().expect("a name");
        let source = &case["source"];
        let bytes = match source["kind"].as_str() {
            Some("synth") => {
                let side =
                    |k: &str| u32::try_from(source[k].as_u64().expect("a side")).expect("fits");
                synth_png(side("w"), side("h"))
            }
            _ => std::fs::read(dir.join(source["path"].as_str().expect("a path"))).expect("file"),
        };
        let outputs = run_graph(&mut graph, "qwen3_5", &bytes, None);
        let image = vision_preprocess::prepare_graph_image(profile, &bytes, None).expect("decodes");
        let layout = image.layout;
        let (grid_h, grid_w) = (i64::from(layout.grid_h), i64::from(layout.grid_w));
        assert_eq!(
            outputs[5],
            HostTensor::new(vec![1, 3], &[1, grid_h, grid_w]),
            "{name}"
        );
        // The item's decoder positions: get_rope_index's (t, h, w) over the
        // merged grid, and the text after it one past the largest.
        let (merged_h, merged_w) = (grid_h / 2, grid_w / 2);
        let tokens = merged_h * merged_w;
        let position_ids: Vec<i64> = (0..tokens)
            .map(|_| 0)
            .chain((0..tokens).map(|i| i / merged_w))
            .chain((0..tokens).map(|i| i % merged_w))
            .collect();
        assert_eq!(
            outputs[8],
            HostTensor::new(
                vec![3, usize::try_from(tokens).expect("fits")],
                &position_ids,
            ),
            "{name}"
        );
        assert_eq!(
            outputs[9],
            HostTensor::new(vec![], &[merged_h.max(merged_w)]),
            "{name}"
        );
        assert_samples_match(name, &outputs[0], &case["pixel_values"]);
    }
}

#[test]
fn gemma4_graph_lays_images_out_as_the_profile_does() {
    let mut graph = runner("gemma4");
    let profile = multimodal::profile("gemma4").expect("a profile");
    // `parity/README.md`'s cases: heavy, moderate and portrait downscales and
    // an upscale.
    for (w, h) in [(3000, 2000), (1500, 1500), (768, 1024), (96, 96)] {
        let bytes = synth_png(w, h);
        let outputs = run_graph(&mut graph, "gemma4", &bytes, None);
        let vision = profile.vision();
        let layout = vision.layout(w, h, None).expect("lays out");
        let merge = vision.merge_size as usize;
        let patches = layout.token_count as usize * merge * merge;
        assert_eq!(outputs[0].shape, [patches, 768], "{w}x{h}");
        assert_eq!(outputs[0].dtype, Dtype::Bfloat16, "{w}x{h}");
        assert_eq!(outputs[1].shape, [patches, 2], "{w}x{h}");
        let n = u32::try_from(patches).expect("fits");
        assert_eq!(outputs[2], HostTensor::new(vec![2], &[0u32, n]), "{w}x{h}");
        assert_eq!(outputs[3].shape[0], layout.token_count as usize, "{w}x{h}");
        assert_eq!(outputs[4], HostTensor::new(vec![], &[n]), "{w}x{h}");
    }
}

#[test]
fn load_refuses_a_missing_mef() {
    let Err(err) = CpuGraphRunner::load(Path::new("/nonexistent/graph.mef")) else {
        panic!("a missing MEF loads");
    };
    assert!(
        err.starts_with("/nonexistent/graph.mef: load failed"),
        "{err}"
    );
}

/// Qwen3.5 and Gemma 4 artifact images take the token counts and merged
/// grids, and so the M-RoPE positions, their profile lays them out at.
#[test]
fn artifact_images_lay_out_as_the_profile_does() {
    for family in ["qwen3_5", "gemma4"] {
        let profile = multimodal::profile(family).expect("a profile");
        let merge = profile.vision().merge_size;
        let dir = temp_artifact(&format!("{family}-image-layout"));
        let artifact = preprocess_artifact(&dir, family);
        let graph = GraphImagePreprocessor::for_artifact(&artifact, &test_plans::plan(family, 8))
            .expect("the graph serves")
            .expect("the artifact has a graph");
        for (w, h) in [(3000, 2000), (768, 1024), (96, 96), (257, 31)] {
            let bytes = synth_png(w, h);
            let got = graph
                .prepare_image(&bytes, LayoutHint::NONE)
                .expect("graph");
            let layout = profile.vision().layout(w, h, None).expect("lays out");
            let merged_grid = (profile.vision().merged_grid(&layout))
                .unwrap_or((layout.grid_h / merge, layout.grid_w / merge));
            assert_eq!(
                (got.num_soft_tokens, got.merged_grid),
                (layout.token_count as usize, merged_grid),
                "{family} {w}x{h}"
            );
            // Gemma 4 has no M-RoPE; Qwen3.5's graph lays its positions out
            // as the merged grid.
            let positions =
                (family == "qwen3_5").then(|| RunPositions::grid(merged_grid.0, merged_grid.1));
            assert_eq!(got.positions, positions, "{family} {w}x{h}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A graph laid out with other patches than `vision_config.json` declares:
/// Qwen3.5's positions cover 8x8 merged tokens of a 256x256 image where the
/// config lays out 4x4, and Gemma 4, which returns no positions, other
/// patches than the config's rows hold.
#[test]
fn a_graph_that_disagrees_with_the_declared_layout_fails_the_item() {
    for (family, refusal) in [
        (
            "qwen3_5",
            "positions for 64 placeholder tokens on 3 axes, but vision_config.json lays the item out as 16 tokens",
        ),
        ("gemma4", "patches over"),
    ] {
        let dir = temp_artifact(&format!("{family}-layout-guard"));
        let _ = preprocess_artifact(&dir, family);
        let mut config = exported_vision_config(family);
        config["image"]["patch_size"] = 32.into();
        test_support::write_vision_config(&dir, &config);
        let artifact = PipelineArtifact::load(&dir).expect("the artifact loads");
        let graph = GraphImagePreprocessor::for_artifact(&artifact, &test_plans::plan(family, 8))
            .expect("the graph serves")
            .expect("the artifact has a graph");
        let err = graph
            .prepare_image(&synth_png(256, 256), LayoutHint::NONE)
            .err()
            .expect("the guard refuses the item");
        assert!(err.to_string().contains(refusal), "{family}: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_qwen_clip_packs_its_temporal_patches_into_one_item() {
    let dir = temp_artifact("qwen-video-graph");
    let graph = video_graph(&dir, "qwen3_5", 8);
    assert!(matches!(graph.pipeline(), VideoPipeline::PerClip(_)));
    for file in CLIPS {
        let bytes = clip(file);
        let got = graph.prepare_clip(&bytes).expect(file);
        let (merged_h, merged_w) = got.merged_grid;
        assert_eq!(
            got.num_soft_tokens,
            (got.grid_t * merged_h * merged_w) as usize,
            "{file}"
        );
        // Each temporal patch is a run laid out as the merged grid.
        let run = RunPositions::grid(merged_h, merged_w);
        assert_eq!(
            got.positions.as_deref(),
            Some(&vec![run; got.grid_t as usize][..]),
            "{file}"
        );
        let EmbeddingSource::Inputs(inputs) = got.source else {
            panic!("{file}: the graph names its inputs");
        };
        assert_eq!(inputs.rows, got.num_soft_tokens, "{file}");
        // One (1, h, w) grid row per temporal patch.
        let (h, w) = (i64::from(merged_h * 2), i64::from(merged_w * 2));
        assert_eq!(
            inputs.tensors["grid_thw"],
            HostTensor::new(
                vec![got.grid_t as usize, 3],
                &[1, h, w].repeat(got.grid_t as usize)
            ),
            "{file}"
        );
        let packed: &VisionInputs = &inputs;
        test_plans::plan("qwen3_5", 8)
            .pack(&[packed, packed])
            .expect("the encoder packs a packed clip with another item");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gemma4_frames_run_its_image_graph() {
    let dir = temp_artifact("gemma4-video-graph");
    let artifact = preprocess_artifact(&dir, "gemma4");
    let plan = test_plans::plan("gemma4", 8);
    // Frames share the image path's runners, as the engine wires them.
    let image = GraphImagePreprocessor::for_artifact(&artifact, &plan)
        .expect("the graph serves")
        .expect("the artifact has a graph");
    let graph = GraphVideoPreprocessor::for_artifact(&artifact, &plan, Some(&image))
        .expect("the graph serves")
        .expect("gemma4 serves video with its image graph");
    assert!(matches!(graph.pipeline(), VideoPipeline::PerFrame(_)));
    for file in CLIPS {
        let bytes = clip(file);
        let got = graph.prepare_frames(&bytes, 6).expect(file);
        // Production samples uniformly over the container's frames.
        let total = multimodal::parse_mp4_metadata(&bytes)
            .expect(file)
            .frame_count;
        let want = multimodal::sample_frame_indices(total as usize, 6);
        let indices: Vec<usize> = got.iter().map(|(index, _)| *index).collect();
        assert_eq!(indices, want, "{file}");
        for (_, item) in got {
            let EmbeddingSource::Inputs(inputs) = item.source else {
                panic!("{file}: the graph names its inputs");
            };
            assert_eq!(inputs.rows, item.num_soft_tokens, "{file}");
            let patches = inputs.tensors["patches_flat"].shape[0];
            assert_eq!(inputs.tensors["pixel_position_ids"].shape, [patches, 2]);
            assert_eq!(
                inputs.tensors["pool_gather_index"].shape[0], item.num_soft_tokens,
                "{file}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// GLM-5.3-Flash's goldens: what MAX's image and video processors give the
/// tower for the checked-in images and clips
/// (`vision-preprocess/parity/glm5_next_*goldens_reference.py`), f32 values as
/// their bit patterns.
mod glm5_next {
    use std::sync::Arc;

    use engine_core::{
        ImageItemPreprocessor,
        media_ingest::{
            MediaIngestError, MediaInput, MediaModality, PreparedMedia, prepare_request_media,
        },
        pipeline_artifact::PipelineArtifact,
        request::{EmbeddingSource, MediaGrid},
        vision_plan::HostTensor,
    };
    use engine_rt::vision_preprocess_graph::{GraphImagePreprocessor, GraphVideoPreprocessor};
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use multimodal::minimax_m3::LayoutHint;
    use serde_json::Value;

    use super::{
        FrameItemPreprocessor, VideoItemPreprocessor, VideoPipeline, preprocess_artifact,
        temp_artifact, test_plans,
    };

    pub fn testdata(file: &str) -> Vec<u8> {
        let path = super::testdata("glm5_next").join(file);
        std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
    }

    pub fn goldens(file: &str) -> Value {
        serde_json::from_slice(&testdata(file)).expect("JSON")
    }

    /// The generator's `wsum64`: `sum((w ^ i * K1) * K2) mod 2^64`.
    fn wsum64(words: impl Iterator<Item = u32>) -> String {
        let mut total = 0u64;
        for (i, w) in (0u64..).zip(words) {
            total = total.wrapping_add(
                (u64::from(w) ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    .wrapping_mul(0xbf58_476d_1ce4_e5b9),
            );
        }
        format!("{total:016x}")
    }

    fn words(tensor: &HostTensor) -> Vec<u32> {
        tensor
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    /// Checks a tensor's 4-byte elements against a golden's length, sampled
    /// elements and content hash, or its full values when it has them.
    pub fn check(name: &str, got: &HostTensor, want: &Value) {
        let got = words(got);
        assert_eq!(
            got.len() as u64,
            want["len"].as_u64().expect("len"),
            "{name} length"
        );
        if let Some(full) = want["full"].as_array() {
            let full: Vec<u32> = full
                .iter()
                .map(|v| u32::try_from(v.as_i64().expect("int")).expect("a u32"))
                .collect();
            assert_eq!(got, full, "{name}");
            return;
        }
        let indices = want["sample_indices"].as_array().expect("samples");
        for (i, v) in indices
            .iter()
            .zip(want["sample_values"].as_array().expect("values"))
        {
            let i = usize::try_from(i.as_u64().expect("index")).expect("index");
            assert_eq!(i64::from(got[i]), v.as_i64().expect("value"), "{name}[{i}]");
        }
        if let Some(hash) = want["wsum64"].as_str() {
            assert_eq!(wsum64(got.iter().copied()), hash, "{name} content hash");
        }
    }

    /// The generator's `synth_image`: smooth tiles plus quadratic terms that
    /// alias into near-noise.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "values are reduced mod 256"
    )]
    pub fn synth_png(width: u32, height: u32) -> Vec<u8> {
        let image = RgbImage::from_fn(width, height, |col, row| {
            let (col, row) = (u64::from(col), u64::from(row));
            let red = (col * col * 7 + row * 13 + (col * row) / 5) % 256;
            let green = (col * 3 + row * row * 11 + 77) % 256;
            let blue = ((col / 16 + row / 16) % 2) * 200 + (col + row) % 56;
            Rgb([red as u8, green as u8, blue as u8])
        });
        let mut out = std::io::Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(image)
            .write_to(&mut out, ImageFormat::Png)
            .expect("encode");
        out.into_inner()
    }

    /// The artifact's image and video graphs, as the engine loads them.
    pub fn graphs(
        dir: &std::path::Path,
    ) -> (
        PipelineArtifact,
        GraphImagePreprocessor,
        GraphVideoPreprocessor,
    ) {
        let artifact = preprocess_artifact(dir, "glm5_next");
        let plan = test_plans::plan("glm5_next", 8);
        let image = GraphImagePreprocessor::for_artifact(&artifact, &plan)
            .expect("the graph serves")
            .expect("the artifact has an image graph");
        let video = GraphVideoPreprocessor::for_artifact(&artifact, &plan, Some(&image))
            .expect("the graph serves")
            .expect("the artifact serves video");
        (artifact, image, video)
    }

    pub fn inputs(source: &EmbeddingSource) -> &engine_core::vision_plan::VisionInputs {
        let EmbeddingSource::Inputs(inputs) = source else {
            panic!("the graph names its inputs, got {source:?}");
        };
        inputs
    }

    fn content_key(bytes: &[u8]) -> i64 {
        multimodal::content_key(bytes, 0)
    }

    pub fn image_input(bytes: Vec<u8>, declared: u32) -> MediaInput {
        MediaInput {
            modality: MediaModality::Image,
            content_key: content_key(&bytes),
            bytes: Arc::from(bytes),
            declared_token_count: declared,
            frame_count: 1,
            layout_hint: LayoutHint::NONE,
            dimensions: None,
            encoder_parts: Vec::new(),
        }
    }

    pub fn video_input(bytes: Vec<u8>, per_run: u32, runs: u32) -> MediaInput {
        MediaInput {
            modality: MediaModality::Video,
            content_key: content_key(&bytes),
            bytes: Arc::from(bytes),
            declared_token_count: per_run,
            frame_count: runs,
            layout_hint: LayoutHint::NONE,
            dimensions: None,
            encoder_parts: Vec::new(),
        }
    }

    const IMAGE: i64 = 154_854;
    const BOI: i64 = 154_830;
    const EOI: i64 = 154_831;
    const BOV: i64 = 154_832;
    const EOV: i64 = 154_833;

    /// `<|begin_of_image|> <|image|>*n <|end_of_image|>`.
    pub fn image_run(n: usize) -> Vec<i64> {
        let mut run = vec![BOI];
        run.extend(std::iter::repeat_n(IMAGE, n));
        run.push(EOI);
        run
    }

    /// `<|begin_of_video|>`, a run and its label per temporal patch,
    /// `<|end_of_video|>`: what the router splices for a clip.
    pub fn video_span(runs: u32, per_run: u32) -> Vec<i64> {
        let mut span = vec![BOV];
        for _ in 0..runs {
            span.extend(image_run(per_run as usize));
            span.extend([7, 8, 9]);
        }
        span.push(EOV);
        span
    }

    /// Ingests through the artifact's graphs, with the tokens and layout its
    /// `vision_config.json` states.
    pub fn ingest(
        artifact: &PipelineArtifact,
        image: &GraphImagePreprocessor,
        video: &GraphVideoPreprocessor,
        prompt: &[i64],
        media: &[MediaInput],
    ) -> Result<PreparedMedia, MediaIngestError> {
        let metadata = artifact.vision.as_ref().expect("a vision section");
        prepare_request_media(
            prompt,
            media,
            image,
            video.pipeline(),
            &metadata.tokens().expect("static ids"),
            metadata.config.profile,
        )
    }

    pub fn is_frame(grid: MediaGrid) -> bool {
        matches!(grid, MediaGrid::VideoFrame)
    }

    pub fn takes_frames(video: &GraphVideoPreprocessor) -> bool {
        matches!(video.pipeline(), VideoPipeline::PerFrame(_))
    }

    pub fn planned_runs(video: &GraphVideoPreprocessor, bytes: &[u8]) -> Option<usize> {
        FrameItemPreprocessor::planned_runs(video, bytes).expect("the header lays out")
    }

    pub fn image_tokens(image: &GraphImagePreprocessor, bytes: &[u8]) -> (usize, (u32, u32)) {
        let item = image
            .prepare_image(bytes, LayoutHint::NONE)
            .expect("prepares");
        (item.num_soft_tokens, item.merged_grid)
    }

    pub fn cleanup(dir: &std::path::Path) {
        let _ = std::fs::remove_dir_all(dir);
    }

    pub fn temp(name: &str) -> std::path::PathBuf {
        temp_artifact(name)
    }
}

/// Each golden image through the artifact's image graph gives the tower
/// what MAX's processor and batch processor do, to the bit.
///
/// Except a 16-bit PNG: the engine decodes one for every family's graph
/// with the `image` crate's rounding (`decode_rgba`), where Pillow keeps the
/// high byte, so its pixels can differ by a level.
#[test]
fn glm5_next_images_match_max_to_the_bit() {
    let dir = glm5_next::temp("glm5-next-image-graph");
    let (_, image, _) = glm5_next::graphs(&dir);
    let goldens = glm5_next::goldens("goldens.json");
    let cases = goldens["image_cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().expect("name");
        if name == "rgb16_png" {
            continue;
        }
        let source = &case["source"];
        let bytes = match source["kind"].as_str() {
            Some("file") => glm5_next::testdata(source["file"].as_str().expect("file")),
            _ => glm5_next::synth_png(
                u32::try_from(source["w"].as_u64().expect("w")).expect("w"),
                u32::try_from(source["h"].as_u64().expect("h")).expect("h"),
            ),
        };
        let item = image
            .prepare_image(&bytes, multimodal::minimax_m3::LayoutHint::NONE)
            .expect(name);
        assert_eq!(
            item.num_soft_tokens as u64,
            case["num_image_tokens"].as_u64().expect("tokens"),
            "{name}"
        );
        let inputs = glm5_next::inputs(&item.source);
        glm5_next::check(
            &format!("{name} pixel_values"),
            &inputs.tensors["pixel_values"],
            &case["pixel_values"],
        );
        glm5_next::check(
            &format!("{name} positions"),
            &inputs.tensors["rot_pos_ids"],
            &case["positions"],
        );
        let offsets: Vec<u32> = inputs.tensors["input_row_offsets"]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let want: Vec<u32> = serde_json::from_value(case["cu_seqlens"].clone()).expect("ints");
        assert_eq!(offsets, want, "{name} cu_seqlens");
        assert_eq!(
            inputs.tensors["max_seqlen"],
            HostTensor::new(
                vec![1],
                &[u32::try_from(case["max_seqlen"].as_u64().expect("max")).expect("max")]
            ),
            "{name} max_seqlen"
        );
    }
    glm5_next::cleanup(&dir);
}

/// Each golden clip through the artifact's video graph: one engine item per
/// temporal patch, laid out from the header alone, whose rows are those MAX's
/// video processor gives that patch, to the bit.
#[test]
fn glm5_next_clips_run_per_temporal_patch_as_max_does_to_the_bit() {
    let dir = glm5_next::temp("glm5-next-video-graph");
    let (_, _, video) = glm5_next::graphs(&dir);
    assert!(glm5_next::takes_frames(&video));
    let goldens = glm5_next::goldens("video_goldens.json");
    let clips = goldens["clips"].as_array().expect("clips");
    assert!(!clips.is_empty());
    for case in clips {
        let file = case["file"].as_str().expect("file");
        let bytes = glm5_next::testdata(file);
        let grid: [usize; 3] = serde_json::from_value(case["grid_thw"].clone()).expect("grid");
        let per_run = usize::try_from(case["tokens_per_run"].as_u64().expect("tokens")).unwrap();
        assert_eq!(
            glm5_next::planned_runs(&video, &bytes),
            Some(grid[0]),
            "{file}"
        );
        let items = FrameItemPreprocessor::prepare_frames(&video, &bytes, 0).expect(file);
        let patches = case["patches"].as_array().expect("patches");
        assert_eq!(items.len(), patches.len(), "{file}");
        for (t, ((index, item), want)) in items.iter().zip(patches).enumerate() {
            assert_eq!(*index, t, "{file}");
            assert_eq!(item.num_soft_tokens, per_run, "{file}");
            assert_eq!(
                item.merged_grid,
                (
                    u32::try_from(grid[1] / 2).unwrap(),
                    u32::try_from(grid[2] / 2).unwrap()
                ),
                "{file}"
            );
            let inputs = glm5_next::inputs(&item.source);
            glm5_next::check(
                &format!("{file} patch {t}"),
                &inputs.tensors["pixel_values"],
                want,
            );
        }
    }
    glm5_next::cleanup(&dir);
}

/// An image and a clip in one request, laid out by the export's
/// `vision_config.json`: the clip's runs sit inside its
/// `<|begin_of_video|>` span on the image placeholder, and each temporal
/// patch is a frame item keyed apart.
#[test]
fn glm5_next_ingests_an_image_and_a_clip_from_the_artifact() {
    // `walk_24fps`: three temporal patches of a 6x8-patch canvas, so three
    // runs of 12 placeholders.
    const RUNS: u32 = 3;
    const PER_RUN: u32 = 12;
    let dir = glm5_next::temp("glm5-next-ingest");
    let (artifact, image, video) = glm5_next::graphs(&dir);
    let png = glm5_next::synth_png(168, 112);
    let (tokens, _) = glm5_next::image_tokens(&image, &png);
    let clip = glm5_next::testdata("video_walk_24fps.mp4");
    let mut prompt = vec![2, 42];
    prompt.extend(glm5_next::image_run(tokens));
    prompt.push(5);
    prompt.extend(glm5_next::video_span(RUNS, PER_RUN));
    let media = [
        glm5_next::image_input(png, u32::try_from(tokens).unwrap()),
        glm5_next::video_input(clip.clone(), PER_RUN, RUNS),
    ];
    let prepared = glm5_next::ingest(&artifact, &image, &video, &prompt, &media).expect("ingest");
    assert_eq!(prepared.images.len(), 1 + RUNS as usize);
    assert!(!glm5_next::is_frame(prepared.images[0].grid));
    for (t, frame) in (0..).zip(&prepared.images[1..]) {
        assert!(glm5_next::is_frame(frame.grid), "{:?}", frame.grid);
        assert_eq!(frame.num_tokens, PER_RUN);
        assert_eq!(
            frame.content_key,
            multimodal::frame_content_key(media[1].content_key, t)
        );
    }

    // A router that spliced two runs for the clip's three is refused before
    // any frame decodes.
    let prompt = glm5_next::video_span(2, PER_RUN);
    let err = glm5_next::ingest(
        &artifact,
        &image,
        &video,
        &prompt,
        &[glm5_next::video_input(clip, PER_RUN, 2)],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            engine_core::media_ingest::MediaIngestError::FrameCountMismatch {
                index: 0,
                runs: 2,
                produced: 3
            }
        ),
        "{err:?}"
    );
    glm5_next::cleanup(&dir);
}
