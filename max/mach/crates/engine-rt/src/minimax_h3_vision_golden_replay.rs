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
//! P0 (CPU) replay of the FL2VA keyframe host inputs against the real
//! `SGLang` C-stage capture: the target-canvas step, the Qwen3-VL image
//! processor and the M-RoPE / placeholder host arrays, compared tensor by
//! tensor with `goldens-real2/fl2va`.
//!
//! The capture is large and not in the tree, so the test is ignored by
//! default. Run it with
//! `H3_FL2VA_VISION_GOLDENS=<dir> cargo test -p engine-rt --lib
//! minimax_h3_vision_golden_replay -- --ignored --nocapture`, where `<dir>`
//! holds the capture's `encoder.safetensors`,
//! `video_vae_encode_keyframes.safetensors` and
//! `inputs_keyframe_{first_n0,last_n106}.png`, the checkpoint's
//! `preprocessor_config.json` and `config.json`, and
//! `fl2va_vision_ref.safetensors` — `MAX`'s `vision_inputs()` /
//! `mrope_position_ids()` / `image_token_indices()` applied to the golden
//! pixel values.
//!
//! Every check is BIT equality; there is no tolerance. A `pixel_values`
//! mismatch points, in that order, at the canvas step (stretch for the first
//! keyframe, cover-crop for the last), at HF's same-size resize, or at the
//! rescale/normalize form, which is why a failing row also prints the first
//! differing index, the number of differing values and the max absolute
//! difference.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use engine_core::{
    mrope::{compute_mrope_positions, image_runs},
    request::{EmbeddingSource, MediaGrid, RequestImage},
    safetensors::SafeTensorsFile,
};
use vision_preprocess::{H3ImagePreprocessor, H3Keyframes, PreprocessConfig, Resample};

/// The capture's canvas, and the `grid_thw` both images are laid on.
const CANVAS_W: u32 = 1344;
const CANVAS_H: u32 = 768;
/// `vision_config.spatial_merge_size` of the H3 checkpoint.
const SPATIAL_MERGE_SIZE: u32 = 2;

struct Capture {
    dir: PathBuf,
}

impl Capture {
    fn open(&self, stem: &str) -> SafeTensorsFile {
        let path = self.dir.join(format!("{stem}.safetensors"));
        SafeTensorsFile::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        let path = self.dir.join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn json(&self, name: &str) -> serde_json::Value {
        serde_json::from_slice(&self.bytes(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }
}

fn raw<'a>(f: &'a SafeTensorsFile, key: &str, dtype: &str) -> &'a [u8] {
    let entry = f
        .tensors()
        .get(key)
        .unwrap_or_else(|| panic!("{}: no tensor {key}", f.path().display()));
    assert_eq!(entry.dtype, dtype, "{}: {key} dtype", f.path().display());
    f.tensor_bytes(key).expect("present")
}

fn u8s(f: &SafeTensorsFile, key: &str) -> Vec<u8> {
    raw(f, key, "U8").to_vec()
}

fn u32s(f: &SafeTensorsFile, key: &str) -> Vec<u32> {
    raw(f, key, "U32")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn i32s(f: &SafeTensorsFile, key: &str) -> Vec<i32> {
    raw(f, key, "I32")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect()
}

fn i64s(f: &SafeTensorsFile, key: &str) -> Vec<i64> {
    raw(f, key, "I64")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect()
}

fn f32s(f: &SafeTensorsFile, key: &str) -> Vec<f32> {
    raw(f, key, "F32")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|x| x.to_bits()).collect()
}

fn shape(f: &SafeTensorsFile, key: &str) -> Vec<usize> {
    f.tensors()
        .get(key)
        .unwrap_or_else(|| panic!("{}: no tensor {key}", f.path().display()))
        .shape
        .to_vec()
}

/// Collects named checks; the report lists every one, the test fails on any
/// gated mismatch.
#[derive(Default)]
struct Report {
    lines: Vec<String>,
    failures: Vec<String>,
}

impl Report {
    fn gate<T: PartialEq + std::fmt::Debug>(&mut self, what: &str, have: &[T], want: &[T]) {
        self.gate_with(what, have, want, |h, w| format!("{h:?} vs {w:?}"));
    }

    fn gate_with<T: PartialEq>(
        &mut self,
        what: &str,
        have: &[T],
        want: &[T],
        show: impl Fn(&T, &T) -> String,
    ) {
        let same_len = have.len() == want.len();
        let first = have.iter().zip(want).position(|(h, w)| h != w);
        let differ = if same_len {
            first.map_or(0, |_| have.iter().zip(want).filter(|(h, w)| h != w).count())
        } else {
            usize::MAX
        };
        let line = if same_len && differ == 0 {
            format!("PASS {what}: len {}", have.len())
        } else {
            let first = first.map_or_else(String::new, |i| {
                format!(" (first at {i}: {})", show(&have[i], &want[i]))
            });
            format!(
                "FAIL {what}: len {}/{} differ {}{first}",
                have.len(),
                want.len(),
                if differ == usize::MAX {
                    "LEN".to_owned()
                } else {
                    differ.to_string()
                },
            )
        };
        if line.starts_with("PASS") {
            self.lines.push(line);
        } else {
            self.lines.push(line.clone());
            self.failures.push(line);
        }
    }

    /// Bit equality for `f32`, plus the numeric distance the diagnosis needs:
    /// a canvas/resize difference moves values by whole uint8 steps, a
    /// rescale-order difference by one ulp.
    fn gate_f32(&mut self, what: &str, have: &[f32], want: &[f32]) {
        self.gate_with(what, &bits(have), &bits(want), |h, w| {
            format!("{} vs {}", f32::from_bits(*h), f32::from_bits(*w))
        });
        if have.len() == want.len() {
            let differ = have
                .iter()
                .zip(want)
                .filter(|(h, w)| h.to_bits() != w.to_bits());
            let count = differ.clone().count();
            let max_abs = differ.map(|(h, w)| (h - w).abs()).fold(0.0f32, f32::max);
            let ulps = have
                .iter()
                .zip(want)
                .map(|(h, w)| h.to_bits().abs_diff(w.to_bits()))
                .max()
                .unwrap_or(0);
            self.note(&format!(
                "{what}: {count} of {} values differ, max |d| = {max_abs:e}, max ulps = {ulps}",
                have.len(),
            ));
        }
    }

    fn note(&mut self, line: &str) {
        self.lines.push(format!("NOTE {line}"));
    }
}

/// The checkpoint's image geometry, from the two config files next to the
/// capture.
struct ModelConfig {
    cfg: PreprocessConfig,
    min_pixels: u64,
    max_pixels: u64,
    num_position_embeddings: u32,
    temporal_patch_size: u32,
    image_token_id: i64,
}

fn int(value: &serde_json::Value, key: &str, source: &str) -> i64 {
    value[key]
        .as_i64()
        .unwrap_or_else(|| panic!("{source}: no integer {key}"))
}

fn u32_field(value: &serde_json::Value, key: &str, source: &str) -> u32 {
    u32::try_from(int(value, key, source)).unwrap_or_else(|_| panic!("{source}: {key} out of u32"))
}

/// The pixel knobs of a Hugging Face `preprocessor_config.json`, under HF's
/// fast-processor defaults for the keys it may omit.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the file's floats are f32 values"
)]
fn pixel_config(pp: &serde_json::Value) -> PreprocessConfig {
    const SOURCE: &str = "preprocessor_config.json";
    let flag = |key: &str| pp[key].as_bool().unwrap_or(true);
    let triple = |key: &str| -> [f32; 3] {
        let values: Vec<f32> = pp[key]
            .as_array()
            .unwrap_or_else(|| panic!("{SOURCE}: no array {key}"))
            .iter()
            .map(|v| v.as_f64().expect("a number") as f32)
            .collect();
        values
            .try_into()
            .unwrap_or_else(|_| panic!("{SOURCE}: {key} is not three numbers"))
    };
    PreprocessConfig {
        patch_size: u32_field(pp, "patch_size", SOURCE),
        pooling_kernel_size: u32_field(pp, "merge_size", SOURCE),
        do_resize: flag("do_resize"),
        do_rescale: flag("do_rescale"),
        image_mean: triple("image_mean"),
        image_std: triple("image_std"),
        rescale_factor: pp["rescale_factor"]
            .as_f64()
            .map_or(1.0 / 255.0, |v| v as f32),
        do_normalize: flag("do_normalize"),
        resample: match pp["resample"].as_i64() {
            None | Some(3) => Resample::Bicubic,
            Some(2) => Resample::Bilinear,
            Some(1) => Resample::Lanczos,
            Some(other) => panic!("{SOURCE}: unsupported resample {other}"),
        },
    }
}

fn model_config(capture: &Capture) -> ModelConfig {
    let pp = capture.json("preprocessor_config.json");
    let cfg = pixel_config(&pp);
    let size = &pp["size"];
    let checkpoint = capture.json("config.json");
    let vision = &checkpoint["vision_config"];
    ModelConfig {
        cfg,
        min_pixels: u64::try_from(int(size, "shortest_edge", "preprocessor_config.json"))
            .expect("positive"),
        max_pixels: u64::try_from(int(size, "longest_edge", "preprocessor_config.json"))
            .expect("positive"),
        num_position_embeddings: u32_field(
            vision,
            "num_position_embeddings",
            "config.json vision_config",
        ),
        temporal_patch_size: u32_field(vision, "temporal_patch_size", "config.json vision_config"),
        image_token_id: int(&checkpoint, "image_token_id", "config.json"),
    }
}

fn preprocessor(model: &ModelConfig) -> H3ImagePreprocessor {
    H3ImagePreprocessor::new(
        model.cfg.clone(),
        model.min_pixels,
        model.max_pixels,
        model.num_position_embeddings,
        model.temporal_patch_size,
    )
    .expect("the checkpoint's processor config binds to the qwen3_5 profile")
}

/// `flatnonzero(ids == image_token_id)`, the rows the vision encoder's outputs
/// replace.
fn image_token_indices(ids: &[i64], image_token_id: i64) -> Vec<i32> {
    ids.iter()
        .enumerate()
        .filter(|&(_, &token)| token == image_token_id)
        .map(|(row, _)| i32::try_from(row).expect("a prompt index fits i32"))
        .collect()
}

/// The `[3, S]` M-RoPE positions of `ids` with one placeholder run per
/// `grid_thw` row, laid out by engine-core from the merged grids.
fn mrope_position_ids(ids: &[i64], indices: &[i32], grid_thw: &[i64], merge_size: u32) -> Vec<i64> {
    let merge = usize::try_from(merge_size).expect("small");
    let mut images = Vec::new();
    let mut cursor = 0usize;
    let (rows, rest) = grid_thw.as_chunks::<3>();
    assert!(rest.is_empty(), "grid_thw is not a whole number of images");
    for (ordinal, row) in rows.iter().enumerate() {
        let (t, h, w) = (row[0], row[1], row[2]);
        let patches = usize::try_from(t * h * w).expect("a patch count fits usize");
        let tokens = patches / (merge * merge);
        assert_eq!(tokens * merge * merge, patches, "grid is not merge-aligned");
        let placeholders = &indices[cursor..cursor + tokens];
        images.push(RequestImage {
            content_key: i64::try_from(ordinal).expect("a small ordinal"),
            image_token_indices: placeholders.iter().copied().collect(),
            num_tokens: u32::try_from(tokens).expect("a token count fits u32"),
            // M-RoPE reads only the indices and the grid; the embedding rows
            // are the encoder's business.
            source: EmbeddingSource::HostBytes(Arc::from(Vec::<u8>::new())),
            grid: MediaGrid::Image {
                h: u32::try_from(h).expect("a grid side fits u32") / merge_size,
                w: u32::try_from(w).expect("a grid side fits u32") / merge_size,
            },
            positions: None,
        });
        cursor += tokens;
    }
    assert_eq!(cursor, indices.len(), "placeholder rows vs covered tokens");
    let mrope = compute_mrope_positions(ids.len(), &image_runs(&images).expect("image runs"))
        .expect("positions");
    let mut out = Vec::with_capacity(3 * ids.len());
    for axis in 0..3 {
        for row in 0..ids.len() {
            out.push(mrope.position(axis, row));
        }
    }
    out
}

/// The golden's `kf<i>.image` canvas as an `RgbImage`.
fn canvas_of(kf: &H3Keyframes, index: usize) -> &[u8] {
    kf.canvases
        .get(index)
        .unwrap_or_else(|| panic!("keyframe {index} was not prepared"))
        .as_raw()
}

#[allow(clippy::too_many_lines, reason = "one linear list of checks")]
fn replay(capture: &Capture) -> Report {
    let mut rep = Report::default();
    let model = model_config(capture);
    rep.note(&format!(
        "processor: patch {} merge {} budget [{}, {}] position grid {} temporal {} image token {}",
        model.cfg.patch_size,
        model.cfg.pooling_kernel_size,
        model.min_pixels,
        model.max_pixels,
        model.num_position_embeddings,
        model.temporal_patch_size,
        model.image_token_id,
    ));

    // 1. Canvas + processor over the two PNG inputs.
    let first = capture.bytes("inputs_keyframe_first_n0.png");
    let last = capture.bytes("inputs_keyframe_last_n106.png");
    let keyframes: [&[u8]; 2] = [&first, &last];
    let kf = preprocessor(&model)
        .prepare(&keyframes, CANVAS_W, CANVAS_H)
        .expect("host prep");

    // 2. The canvases must be the golden canvases, so the VAE encode and the
    //    vision encoder see the same pixels the capture did.
    let encode_kf = capture.open("video_vae_encode_keyframes");
    for (index, _) in keyframes.iter().enumerate() {
        let want = u8s(&encode_kf, &format!("kf{index}.image"));
        rep.note(&format!(
            "kf{index}.image shape {:?}",
            shape(&encode_kf, &format!("kf{index}.image"))
        ));
        rep.gate(
            &format!("canvas kf{index} == golden video_vae_encode_keyframes.kf{index}.image"),
            canvas_of(&kf, index),
            &want,
        );
    }

    // 3. The Qwen processor's patch rows.
    let encoder = capture.open("encoder");
    rep.note(&format!(
        "pixel_values shape {:?} grid shape {:?} position shape {:?}",
        shape(&encoder, "encode_ids_in.pixel_values"),
        shape(&encoder, "encode_ids_in.image_grid_thw"),
        shape(&encoder, "forward_in.position_ids"),
    ));
    rep.note(&format!(
        "patchify: {} patch rows, {} position rows, {} soft tokens",
        kf.vision.num_patches, kf.vision.num_position_rows, kf.vision.num_soft_tokens,
    ));
    rep.gate_f32(
        "pixel_values == golden encode_ids_in.pixel_values",
        &kf.vision.pixel_values,
        &f32s(&encoder, "encode_ids_in.pixel_values"),
    );
    let golden_grid = i64s(&encoder, "encode_ids_in.image_grid_thw");
    rep.gate(
        "image_grid_thw == golden encode_ids_in.image_grid_thw",
        &kf.vision.grid_thw,
        &golden_grid,
    );

    // 4. The six graph inputs MAX's `vision_inputs()` builds from the patches
    //    and the grid.
    let reference = capture.open("fl2va_vision_ref");
    rep.note(&format!(
        "MAX vision_inputs() reference: {} tensors",
        reference.tensors().len(),
    ));
    rep.gate_f32(
        "pos_weights == MAX vision_inputs().bilinear_weights",
        &kf.vision.weights,
        &f32s(&reference, "bilinear_weights"),
    );
    rep.gate(
        "pos_indices == MAX vision_inputs().bilinear_indices",
        &kf.vision.indices,
        &i64s(&reference, "bilinear_indices"),
    );
    rep.gate(
        "rot_pos_ids == MAX vision_inputs().rot_pos_ids",
        &kf.vision.vision_position_ids,
        &i32s(&reference, "rot_pos_ids"),
    );
    rep.gate(
        "max_grid_size == MAX vision_inputs().max_grid_size",
        &[kf.vision.max_grid_size],
        &i32s(&reference, "max_grid_size"),
    );
    rep.gate(
        "cu_seqlens == MAX vision_inputs().cu_seqlens",
        &kf.vision.cu_seqlens,
        &u32s(&reference, "cu_seqlens"),
    );
    rep.gate(
        "max_seqlen == MAX vision_inputs().max_seqlen",
        &[kf.vision.max_seqlen],
        &u32s(&reference, "max_seqlen"),
    );

    // 5. The prompt-side arrays: placeholder rows and M-RoPE positions from
    //    the golden prompt ids.
    let ids = i64s(&encoder, "input_ids");
    let indices = image_token_indices(&ids, model.image_token_id);
    rep.note(&format!(
        "prompt {} ids, {} image-token rows, {} images, merge {SPATIAL_MERGE_SIZE}",
        ids.len(),
        indices.len(),
        golden_grid.len() / 3,
    ));
    rep.gate(
        "image_token_indices == flatnonzero(ids == image_token_id)",
        &indices,
        &i32s(&reference, "image_token_indices"),
    );
    let positions = mrope_position_ids(&ids, &indices, &golden_grid, SPATIAL_MERGE_SIZE);
    rep.gate(
        "position_ids == golden forward_in.position_ids",
        &positions,
        &i64s(&encoder, "forward_in.position_ids"),
    );
    rep.gate(
        "position_ids == MAX mrope_position_ids()",
        &positions,
        &i64s(&reference, "position_ids"),
    );
    rep
}

#[test]
#[ignore = "needs H3_FL2VA_VISION_GOLDENS, the real SGLang FL2VA capture plus the MAX reference"]
fn fl2va_vision_host_inputs_match_the_capture() {
    let dir = std::env::var_os("H3_FL2VA_VISION_GOLDENS").expect("set H3_FL2VA_VISION_GOLDENS");
    let capture = Capture {
        dir: Path::new(&dir).to_path_buf(),
    };
    let rep = replay(&capture);
    for line in &rep.lines {
        println!("FL2VA_VISION {line}");
    }
    println!(
        "FL2VA_VISION RESULT {} ({} gated checks failed)",
        if rep.failures.is_empty() {
            "PASS"
        } else {
            "FAIL"
        },
        rep.failures.len()
    );
    assert!(rep.failures.is_empty(), "{:#?}", rep.failures);
}
