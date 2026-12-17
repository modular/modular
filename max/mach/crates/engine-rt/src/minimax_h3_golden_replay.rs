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
//! CPU replay of the FL2VA host plan against a real `SGLang` capture: the
//! packed layout, tags, rotary table, row maps and per-step timestep plans
//! the executor builds, compared with the capture's `denoise_step00/01/49`
//! inputs. The capture is large and not in the tree, so the test is ignored
//! by default; run it with `H3_FL2VA_GOLDENS=<capture dir>` and
//! `--ignored --nocapture`.

use std::{
    ops::Range,
    path::{Path, PathBuf},
};

use engine_core::{
    diffusion_schedule::{rectified_flow_timesteps_and_ratios, shifted_rectified_flow_sigmas},
    minimax_h3_packing::{
        DEFAULT_IMGVID_COND_NOISE_AUG, RequestShape, request_rows, timestep_plan,
    },
    minimax_h3_rope::{
        KeyframeAnchor, PackedPositions, PackedSpec, ROPE_HALF_DIM, build_packed_positions,
        build_rope_table, rope_inv_freq, vision_block_rows,
    },
};
use engine_safetensors::SafeTensorsFile;

/// Qwen3-VL's `<|vision_start|>` and `<|vision_end|>`; the replay checks
/// them against the capture's tags.
const VISION_START: i64 = 151_652;
const VISION_END: i64 = 151_653;
const ROPE_THETA: f32 = 10_000.0;
const DURATION_S: f64 = 4.0;
const STEPS: u32 = 50;
const SHIFT_VIDEO: f64 = 12.0;
const SHIFT_AUDIO: f64 = 3.0;
/// 1344x768 at VAE stride 16.
const LATENT_H: usize = 48;
const LATENT_W: usize = 84;
const VIDEO_COLS: usize = 96;
const CAPTURED_STEPS: [usize; 3] = [0, 1, 49];

struct Capture {
    dir: PathBuf,
}

impl Capture {
    fn open(&self, stem: &str) -> SafeTensorsFile {
        let path = self.dir.join(format!("{stem}.safetensors"));
        SafeTensorsFile::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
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

fn i64s(f: &SafeTensorsFile, key: &str) -> Vec<i64> {
    raw(f, key, "I64")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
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

fn f32s(f: &SafeTensorsFile, key: &str) -> Vec<f32> {
    raw(f, key, "F32")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bf16_bits(f: &SafeTensorsFile, key: &str) -> Vec<u16> {
    raw(f, key, "BF16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn bools(f: &SafeTensorsFile, key: &str) -> Vec<bool> {
    raw(f, key, "BOOL").iter().map(|&b| b != 0).collect()
}

/// fp32 to bf16, round to nearest even, as `tensor.to(torch.bfloat16)`.
fn to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    let rounded = if x.is_nan() {
        (b >> 16) | 0x40
    } else {
        (b + 0x7fff + ((b >> 16) & 1)) >> 16
    };
    u16::try_from(rounded).expect("upper half fits u16")
}

fn idx(range: Range<usize>) -> Vec<i64> {
    range
        .map(|r| i64::try_from(r).expect("row fits i64"))
        .collect()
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
        let differ = if have.len() == want.len() {
            have.iter().zip(want).filter(|(h, w)| h != w).count()
        } else {
            usize::MAX
        };
        let first = have.iter().zip(want).position(|(h, w)| h != w);
        let line = format!(
            "{what}: len {}/{} differ {}{}",
            have.len(),
            want.len(),
            if differ == usize::MAX {
                "LEN".to_string()
            } else {
                differ.to_string()
            },
            first.map_or_else(String::new, |i| format!(
                " (first at {i}: {:?} vs {:?})",
                have[i], want[i]
            )),
        );
        if differ == 0 {
            self.lines.push(format!("PASS {line}"));
        } else {
            self.lines.push(format!("FAIL {line}"));
            self.failures.push(line);
        }
    }

    fn note(&mut self, line: &str) {
        self.lines.push(format!("NOTE {line}"));
    }
}

fn anchors(request: &serde_json::Value) -> Vec<KeyframeAnchor> {
    request["conditions"]
        .as_array()
        .expect("inputs_request.json has conditions")
        .iter()
        .filter(|c| c["role"] == "keyframe")
        .map(|c| match c["frame_index"].as_i64() {
            Some(0) => KeyframeAnchor::First,
            Some(-1) => KeyframeAnchor::Last,
            other => panic!("unsupported keyframe frame_index {other:?}"),
        })
        .collect()
}

fn plan_for(capture: &Capture) -> (PackedPositions, Vec<i64>, Vec<KeyframeAnchor>) {
    let encoder = capture.open("encoder");
    let tokens = i64s(&encoder, "input_ids");
    let request: serde_json::Value = serde_json::from_slice(
        &std::fs::read(capture.dir.join("inputs_request.json")).expect("inputs_request.json"),
    )
    .expect("request json");
    let keyframes = anchors(&request);
    let shape = RequestShape::for_duration(DURATION_S);
    let visual_text =
        vision_block_rows(&tokens, VISION_START, VISION_END).expect("closed vision blocks");
    let packed = build_packed_positions(&PackedSpec {
        text_len: tokens.len(),
        latent_t: shape.latent_t,
        latent_h: LATENT_H,
        latent_w: LATENT_W,
        audio_t: shape.audio_t,
        keyframes: keyframes.clone(),
        visual_text,
    })
    .expect("packed plan");
    (packed, tokens, keyframes)
}

#[allow(clippy::too_many_lines, reason = "one linear list of checks")]
fn replay(capture: &Capture) -> Report {
    let mut rep = Report::default();
    let (packed, tokens, keyframes) = plan_for(capture);
    let s = &packed.segments;
    let seq_len = packed.seq_len();
    rep.note(&format!(
        "text_len {} keyframes {keyframes:?} seq_len {seq_len} segments {s:?}",
        tokens.len()
    ));
    let blocks = vision_block_rows(&tokens, VISION_START, VISION_END).expect("blocks");
    rep.note(&format!(
        "vision blocks (ids {VISION_START}..{VISION_END}): {blocks:?}"
    ));
    let rows = request_rows(&packed);
    let rope = build_rope_table(&packed.positions, &rope_inv_freq(ROPE_THETA));
    let (tv, _) =
        rectified_flow_timesteps_and_ratios(&shifted_rectified_flow_sigmas(SHIFT_VIDEO, STEPS));
    let (ta, _) =
        rectified_flow_timesteps_and_ratios(&shifted_rectified_flow_sigmas(SHIFT_AUDIO, STEPS));

    let image_pos: Vec<i64> = idx(s.cond.clone())
        .into_iter()
        .chain(idx(s.video.clone()))
        .collect();
    let n_cond = s.cond.len();
    let n_text = s.text.len();
    let loop_file = capture.open("denoise_loop");
    let cond_rows = f32s(&loop_file, "keyframe_cond_rows");
    let init = capture.open("inputs_initial_latent");
    let init_video = f32s(&init, "video_rows");
    rep.gate(
        "keyframe_cond_rows len = n_cond x 96",
        &[cond_rows.len()],
        &[n_cond * VIDEO_COLS],
    );

    for step in CAPTURED_STEPS {
        let f = capture.open(&format!("denoise_step{step:02}"));
        let tag = |what: &str| format!("step{step:02} {what}");
        // The capture ran with the reference's default condition floor.
        let plan = timestep_plan(
            &packed.tags,
            &packed.segments,
            tv[step],
            ta[step],
            DEFAULT_IMGVID_COND_NOISE_AUG,
        );

        let tags: Vec<i64> = packed
            .tags
            .iter()
            .map(|&t| i64::from((t as i8).max(0)))
            .collect();
        rep.gate(
            &tag("block_token_tags"),
            &tags,
            &i64s(&f, "in.block_token_tags"),
        );
        rep.gate(
            &tag("inverse_indices"),
            &plan.inverse,
            &i64s(&f, "in.inverse_indices"),
        );
        rep.gate(
            &tag("block_combined_indices"),
            &plan.adaln,
            &i64s(&f, "in.block_combined_indices"),
        );
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        rep.gate(
            &tag("unique_timesteps (bits)"),
            &bits(&plan.table),
            &bits(&f32s(&f, "in.unique_timesteps")),
        );
        rep.note(&format!("{} = {:?}", tag("unique_timesteps"), plan.table));

        let mut rope_f32 = Vec::with_capacity(seq_len * 2 * ROPE_HALF_DIM);
        for r in 0..seq_len {
            let row = r * ROPE_HALF_DIM..(r + 1) * ROPE_HALF_DIM;
            rope_f32.extend(&rope.cos[row.clone()]);
            rope_f32.extend(&rope.sin[row]);
        }
        // An fp32 value exactly halfway between two bf16 values rounds to even
        // here; the reference's CUDA sin/cos may land one fp32 ulp to either
        // side and round the other way. Only such ties may differ, by one ulp.
        let golden_rope = bf16_bits(&f, "in.rope_cache.0");
        let mut ties = Vec::new();
        let rope_bf16: Vec<u16> = rope_f32
            .iter()
            .zip(&golden_rope)
            .enumerate()
            .map(|(i, (&x, &want))| {
                let have = to_bf16(x);
                if have != want && x.to_bits() & 0xffff == 0x8000 && have.abs_diff(want) == 1 {
                    ties.push(i);
                    want
                } else {
                    have
                }
            })
            .collect();
        rep.gate(
            &tag("rope_cache.0 = bf16(cat(cos, sin)), exact fp32 ties excepted"),
            &rope_bf16,
            &golden_rope,
        );
        rep.note(&format!(
            "{} differs only at exact bf16 ties: {} of {} values, at {ties:?}",
            tag("rope_cache.0"),
            ties.len(),
            golden_rope.len()
        ));
        rep.gate(
            &tag("rope_cache.1 = identity row order"),
            &idx(0..seq_len),
            &i64s(&f, "in.rope_cache.1"),
        );
        let cu: Vec<i64> = rows.cu_seqlens.iter().map(|&c| i64::from(c)).collect();
        let golden_cu: Vec<i64> = i32s(&f, "in.packed_seq_params.cu_seqlens_q")
            .into_iter()
            .map(i64::from)
            .collect();
        rep.gate(&tag("cu_seqlens"), &cu, &golden_cu);
        rep.gate(
            &tag("text_pos_info"),
            &idx(s.text.clone()),
            &i64s(&f, "in.text_pos_info.position_ids"),
        );
        rep.gate(
            &tag("img_pos_info = [cond; target] packed rows"),
            &image_pos,
            &i64s(&f, "in.img_pos_info.position_ids"),
        );
        rep.gate(
            &tag("img_pos_for_infer_output_info = video_target_rows"),
            &rows.video_target_rows,
            &i64s(&f, "in.img_pos_for_infer_output_info.position_ids"),
        );
        rep.gate(
            &tag("audio_pos_info = audio_row_index"),
            &rows.audio_row_index,
            &i64s(&f, "in.audio_pos_info.position_ids"),
        );
        let mask: Vec<bool> = (0..image_pos.len()).map(|k| k >= n_cond).collect();
        rep.gate(&tag("update_mask"), &mask, &bools(&f, "in.update_mask"));
        for key in [
            "in.local_embedding_layout.img_row_ids",
            "in.local_embedding_layout.img_global_ids",
        ] {
            let same = i64s(&f, key) == image_pos;
            rep.note(&format!("{} == img packed rows: {same}", tag(key)));
        }
        for key in [
            "in.local_embedding_layout.audio_row_ids",
            "in.local_embedding_layout.audio_global_ids",
        ] {
            let same = i64s(&f, key) == rows.audio_row_index;
            rep.note(&format!("{} == audio_row_index: {same}", tag(key)));
        }

        // Packed `x` holds each image row where `row_source` sends it; the
        // condition rows never change.
        let x = f32s(&f, "in.x");
        let mut cond_seen = Vec::with_capacity(cond_rows.len());
        let mut image_seen = Vec::new();
        for (r, &src) in rows.row_source.iter().enumerate() {
            let k = usize::try_from(src)
                .expect("non-negative")
                .wrapping_sub(n_text);
            if k < image_pos.len() {
                let row = &x[r * VIDEO_COLS..(r + 1) * VIDEO_COLS];
                if k < n_cond {
                    cond_seen.extend(row.iter().map(|v| v.to_bits()));
                }
                image_seen.extend(row.iter().map(|v| v.to_bits()));
            }
        }
        rep.gate(
            &tag("x at row_source cond rows = keyframe_cond_rows (bits)"),
            &cond_seen,
            &bits(&cond_rows),
        );
        if step == 0 {
            let want: Vec<u32> = bits(&cond_rows)
                .into_iter()
                .chain(bits(&init_video))
                .collect();
            rep.gate(
                &tag("x at row_source image rows = [cond; initial state] (bits)"),
                &image_seen,
                &want,
            );
        }
        let positions = f32s(&f, "in.img_position_ids");
        #[allow(clippy::cast_possible_truncation, reason = "compared as fp32")]
        let max_abs = packed
            .positions
            .iter()
            .flatten()
            .zip(&positions)
            .map(|(&have, &want)| (have as f32 - want).abs())
            .fold(0.0f32, f32::max);
        rep.note(&format!(
            "{} max |f32(pos) - golden| = {max_abs:e}",
            tag("img_position_ids")
        ));
    }
    rep
}

#[test]
#[ignore = "needs H3_FL2VA_GOLDENS, a real SGLang FL2VA 4 s capture"]
fn fl2va_host_plan_matches_real_capture() {
    let dir = std::env::var_os("H3_FL2VA_GOLDENS").expect("set H3_FL2VA_GOLDENS");
    let capture = Capture {
        dir: Path::new(&dir).to_path_buf(),
    };
    let rep = replay(&capture);
    for line in &rep.lines {
        println!("FL2VA_REPLAY {line}");
    }
    println!(
        "FL2VA_REPLAY RESULT {} ({} gated checks failed)",
        if rep.failures.is_empty() {
            "PASS"
        } else {
            "FAIL"
        },
        rep.failures.len()
    );
    assert!(rep.failures.is_empty(), "{:#?}", rep.failures);
}

#[test]
fn bf16_rounds_to_nearest_even() {
    assert_eq!(to_bf16(1.0), 0x3f80);
    // Exactly halfway: ties to the even mantissa.
    assert_eq!(to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
    assert_eq!(to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
    assert_eq!(to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
}
