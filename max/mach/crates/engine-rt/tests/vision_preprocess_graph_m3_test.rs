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
//! MiniMax-M3's exported `vision_preprocess` graph, run through
//! `CpuGraphRunner` against the Rust preprocessor it replaces and MAX's
//! goldens, and served from an artifact by [`GraphImagePreprocessor`] to the
//! planned encoder as ingest's Rust path does. M3's model is closed source, so
//! only the internal tree builds these MEFs and runs these tests.
//!
//! Each process sets the JIT environment once, which is sound only with no
//! other thread running, so run these under `cargo nextest` (one process per
//! test, as CI does) or `cargo test -- --test-threads=1`.

mod common;
mod vision;

use common::{preprocess_artifact, runner, temp_artifact, testdata};
use engine_core::{
    Dtype, ImageItemPreprocessor, SegmentedClipPreprocessor, VideoItemPreprocessor, VideoPipeline,
    request::EmbeddingSource,
    vision_plan::{HostInput, HostTensor, VisionInputs, test_plans},
};
use engine_rt::vision_preprocess_graph::GraphImagePreprocessor;
use multimodal::minimax_m3::LayoutHint;
use serde_json::Value;
use vision::{CLIPS, clip, image_input, run_graph, video_graph};
use vision_preprocess::MiniMaxM3Preprocessor;

fn size(height: u32, width: u32) -> HostTensor {
    HostTensor::new(vec![2], &[i64::from(height), i64::from(width)])
}

fn bf16(values: &[u16], shape: Vec<usize>) -> HostTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    HostTensor::from_bytes(Dtype::Bfloat16, shape, bytes)
}

/// `multimodal::content_key(bytes, 0)`, the M3 goldens' hash.
fn golden_key(golden: &Value, field: &str) -> i64 {
    golden[field]["xxh3"].as_i64().expect("an xxh3")
}

#[test]
fn minimax_m3_graph_matches_the_rust_preprocessor_and_goldens_to_the_bit() {
    let mut graph = runner("minimax_m3");
    let profile = multimodal::profile("minimax-m3").expect("the M3 profile");
    let rust = MiniMaxM3Preprocessor::new(profile).expect("the M3 preprocessor");
    let dir = testdata("minimax_m3");
    let goldens: Value =
        serde_json::from_slice(&std::fs::read(dir.join("goldens.json")).expect("goldens"))
            .expect("JSON");
    let cases = goldens["cases"].as_array().expect("cases");
    assert!(cases.len() >= 10, "{} cases", cases.len());
    for case in cases {
        let name = case["name"].as_str().expect("a name");
        let bytes = std::fs::read(dir.join(case["file"].as_str().expect("a file"))).expect("file");
        let hint = case["max_long_side"].as_i64();
        let outputs = run_graph(&mut graph, "minimax-m3", &bytes, hint);
        let (want, _) = rust.preprocess(&bytes, hint).expect("Rust preprocesses");
        let [_, h, w] = want.grid_thw;
        let n = want.num_patches;
        let n32 = u32::try_from(n).expect("fits");
        let expected = [
            bf16(&want.pixel_values, vec![n, 1176]),
            HostTensor::new(vec![n, 3], &want.pos_ids),
            HostTensor::new(vec![], &[i32::try_from(h.max(w)).expect("fits")]),
            HostTensor::new(vec![2], &[0, n32]),
            HostTensor::new(vec![1], &[n32]),
        ];
        assert_eq!(outputs, expected, "{name}");
        assert_eq!(
            multimodal::content_key(&outputs[0].bytes, 0),
            golden_key(case, "pixel_values"),
            "{name} pixel_values"
        );
        assert_eq!(
            multimodal::content_key(&outputs[1].bytes, 0),
            golden_key(case, "pos_ids"),
            "{name} pos_ids"
        );
    }
}

/// An M3 image the graph lays out at 112x112.
fn m3_image() -> (Vec<u8>, HostTensor) {
    let pixels = (0..112 * 112 * 4)
        .map(|i| u8::try_from(i % 251).expect("below 256"))
        .collect();
    (pixels, size(112, 112))
}

#[test]
fn refuses_inputs_the_graph_does_not_take() {
    let mut graph = runner("minimax_m3");
    let (pixels, size) = m3_image();
    let pixels = pixels.as_slice();
    let good = image_input(Dtype::Uint8, &[1, 112, 112, 4], pixels);
    // MAX checks dtypes, ranks and static dims; Mach the rest.
    for (inputs, why) in [
        (
            vec![
                image_input(Dtype::Int32, &[1, 112, 112, 1], pixels),
                size.view(),
            ],
            "does not match",
        ),
        (
            vec![
                image_input(Dtype::Uint8, &[112, 112, 4], pixels),
                size.view(),
            ],
            "does not match",
        ),
        (
            vec![good, image_input(Dtype::Int64, &[3], &[0; 24])],
            "does not match",
        ),
        (vec![good], "the graph takes 2 inputs, not 1"),
        (
            vec![good, size.view(), size.view()],
            "the graph takes 2 inputs, not 3",
        ),
        (
            vec![
                image_input(Dtype::Uint8, &[1, 112, 112, 4], &pixels[1..]),
                size.view(),
            ],
            "input 0 carries 50175 bytes",
        ),
        (
            vec![good, image_input(Dtype::Unknown, &[2], &[0; 16])],
            "input 1 has no dtype",
        ),
    ] {
        let err = graph.run(&inputs).expect_err(why);
        assert!(err.contains(why), "{err:?} does not say {why:?}");
    }
    assert_eq!(graph.run(&[good, size.view()]).expect("runs").len(), 5);
}

#[test]
fn a_failed_run_is_an_error_and_the_runner_runs_on() {
    let mut graph = runner("minimax_m3");
    let (pixels, good_size) = m3_image();
    let image = image_input(Dtype::Uint8, &[1, 112, 112, 4], &pixels);
    // The graph refuses a size that is not a multiple of the 28-pixel merge
    // block, which only MAX checks, when it runs.
    let err = graph
        .run(&[image, size(100, 112).view()])
        .expect_err("a size off the merge grid");
    assert!(err.starts_with("run failed"), "{err}");
    assert_eq!(
        graph.run(&[image, good_size.view()]).expect("runs").len(),
        5
    );
}

#[test]
fn runs_a_misaligned_input_from_a_copy() {
    let mut graph = runner("minimax_m3");
    let (pixels, size) = m3_image();
    let image = image_input(Dtype::Uint8, &[1, 112, 112, 4], &pixels);
    let want = graph.run(&[image, size.view()]).expect("runs");
    let mut buffer = [0_u8; 32];
    let at = buffer.as_ptr().align_offset(8) + 1;
    buffer[at..at + 16].copy_from_slice(&size.bytes);
    let misaligned = HostInput {
        bytes: &buffer[at..at + 16],
        ..size.view()
    };
    assert_eq!(graph.run(&[image, misaligned]).expect("runs"), want);
}

#[test]
fn an_artifact_graph_feeds_the_planned_encoder_what_the_rust_path_does() {
    let dir = temp_artifact("vision-preprocess-graph");
    let artifact = preprocess_artifact(&dir, "minimax_m3");
    let plan = test_plans::plan("minimax_m3", 8);
    let graph = GraphImagePreprocessor::for_artifact(&artifact, &plan)
        .expect("the graph serves")
        .expect("the artifact has a graph");
    let rust = MiniMaxM3Preprocessor::new(multimodal::profile("minimax-m3").expect("a profile"))
        .expect("the M3 preprocessor");
    let testdata = testdata("minimax_m3");
    let mut items = Vec::new();
    for file in [
        "noise_rgb_150x100.png",
        "palette_trns_112x112.png",
        "photo_420_q90_140x112.jpg",
    ] {
        let bytes = std::fs::read(testdata.join(file)).expect("an image");
        let got = graph.prepare_image(&bytes, LayoutHint::NONE).expect(file);
        let want = rust.prepare_image(&bytes, LayoutHint::NONE).expect(file);
        assert_eq!(got.num_soft_tokens, want.num_soft_tokens, "{file}");
        assert_eq!(got.merged_grid, want.merged_grid, "{file}");
        let (EmbeddingSource::Inputs(got), EmbeddingSource::MiniMaxPatches(want)) =
            (got.source, want.source)
        else {
            panic!("{file}: the graph names its inputs; the Rust path is M3's");
        };
        assert_eq!(*got, VisionInputs::from(want.as_ref()), "{file}");
        items.push(got);
    }
    let items: Vec<&VisionInputs> = items.iter().map(AsRef::as_ref).collect();
    plan.pack(&items)
        .expect("the encoder packs the graph's items");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Two media workers preparing at once each check out a runner, the second
/// loaded on demand, and get what one worker alone gets.
#[test]
fn concurrent_images_run_on_their_own_runners() {
    let dir = temp_artifact("vision-preprocess-concurrent");
    let artifact = preprocess_artifact(&dir, "minimax_m3");
    let graph = GraphImagePreprocessor::for_artifact(&artifact, &test_plans::plan("minimax_m3", 8))
        .expect("the graph serves")
        .expect("the artifact has a graph");
    let bytes =
        std::fs::read(testdata("minimax_m3").join("noise_rgb_150x100.png")).expect("an image");
    let inputs = |item: engine_core::media_ingest::PreparedImageItem| match item.source {
        EmbeddingSource::Inputs(inputs) => inputs,
        _ => panic!("the graph names its inputs"),
    };
    let want = inputs(
        graph
            .prepare_image(&bytes, LayoutHint::NONE)
            .expect("one worker"),
    );
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..2)
            .map(|_| {
                s.spawn(|| {
                    start.wait();
                    (0..4)
                        .map(|_| {
                            inputs(
                                graph
                                    .prepare_image(&bytes, LayoutHint::NONE)
                                    .expect("a worker"),
                            )
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for worker in workers {
            for got in worker.join().expect("the worker finishes") {
                assert_eq!(got, want);
            }
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m3_clips_run_per_segment_as_the_rust_path_does_to_the_bit() {
    let dir = temp_artifact("m3-video-graph");
    let graph = video_graph(&dir, "minimax_m3", 8);
    let rust = MiniMaxM3Preprocessor::new(multimodal::profile("minimax-m3").expect("a profile"))
        .expect("the M3 preprocessor");
    assert!(matches!(
        graph.pipeline(),
        VideoPipeline::PerSegmentedClip(_)
    ));
    // At 5 fps the clips sample 10 and 20 frames, two and three segments,
    // the last short. At the default 1 fps, one segment.
    for (file, fps) in CLIPS.iter().flat_map(|f| [(*f, None), (*f, Some(5.0))]) {
        let bytes = clip(file);
        let hint = LayoutHint {
            max_long_side: None,
            fps,
        };
        let plan = SegmentedClipPreprocessor::plan_clip(&graph, &bytes, &hint).expect(file);
        assert_eq!(plan, rust.plan_clip(&bytes, &hint).expect(file), "{file}");
        let got = graph.prepare_segments(&bytes, &plan).expect(file);
        let want = SegmentedClipPreprocessor::prepare_segments(&rust, &bytes, &plan).expect(file);
        assert_eq!(got.len(), plan.layout.segments().count(), "{file}");
        assert_eq!(got.len(), want.len(), "{file}");
        for ((got, got_rows), (want, want_rows)) in got.into_iter().zip(want) {
            assert_eq!(got_rows, want_rows, "{file}");
            let (EmbeddingSource::Inputs(got), EmbeddingSource::MiniMaxPatches(want)) = (got, want)
            else {
                panic!("{file}: the graph names its inputs; the Rust path is M3's");
            };
            assert_eq!(*got, VisionInputs::from(want.as_ref()), "{file} {fps:?}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
