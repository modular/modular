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
//! [`DiffusionExecutor`] coverage over the shared [`FakeBridge`] (no GPU, no
//! MEF): stage loading and static wiring against a tiny 4-stage bundle with
//! the production topology, the prefill/step/final drive with per-step
//! scalar refreshes and on-device chaining, the stable-read image landing in
//! the output store, seat reclaim, and the parse pin for the exact
//! `bundle.json` shape `gen_mef_diffusion` emits.

#![allow(clippy::cast_possible_truncation)]

use std::{fs, path::PathBuf, sync::Arc};

use engine_core::{
    Dtype, ReadyBatch, RequestId, SequenceInfo,
    diffusion::{BundleDeviceApi, BundleManifest, DiffusionJob, DiffusionParams},
    test_util::{FakeBridge, FakeTensorMeta},
    traits::Executor as ExecutorTrait,
};
use engine_rt::DiffusionExecutor;

const WIDTH: u32 = 4;
const HEIGHT: u32 = 4;
const IMAGE_BYTES: usize = (WIDTH * HEIGHT * 3) as usize;
const NUM_STEPS: u32 = 4;
/// The manifest's `pad_token_id`.
const PAD_TOKEN_ID: i64 = 0;

/// The stages' device homes, as the views their stagers wired, in load order:
/// prefill's `token_ids` and `attention_bias`, `denoise_compute`'s `timestep`
/// and `guidance`, `denoise_predict`'s `dt` (each stage's in slot order).
fn homes(bridge: &FakeBridge) -> Vec<(u32, Vec<i64>)> {
    bridge
        .create_view_at_calls()
        .into_iter()
        .map(|v| (v.view_id, v.new_shape))
        .collect()
}

/// The manifest `gen_mef_diffusion --tiny` writes, verbatim (fake hashes:
/// the executor trusts `DiffusionParams::load` to have verified them; these
/// params are constructed directly). Parsing this pins the tool's output
/// shape to the engine's schema.
fn tiny_manifest_json() -> String {
    r#"{
  "schema_version": 1,
  "model_id": "mach-tiny-diffusion-fixture",
  "stages": [
    {
      "name": "text_encoder",
      "placement": "primary",
      "mef": "text_encoder.mef",
      "mef_sha256": "HASH",
      "weights": "text_encoder.weights.safetensors",
      "inputs": [
        {"name": "token_ids", "kind": "token_ids", "dtype": "int64", "shape": [8], "host": false},
        {"name": "attention_bias", "kind": "attention_mask", "dtype": "float32", "shape": [1, 1, 8, 8], "host": false}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "denoise_compute",
      "placement": "primary",
      "mef": "denoise_compute.mef",
      "mef_sha256": "HASH",
      "weights": "denoise_compute.weights.safetensors",
      "inputs": [
        {"name": "latents", "kind": "latents", "dtype": "float32", "shape": [1, 4, 8], "host": false},
        {"name": "image_latents", "kind": "const", "dtype": "float32", "shape": [1, 0, 8], "host": false},
        {"name": "text_embeds", "kind": "text_embeds", "dtype": "float32", "shape": [1, 8, 8], "host": false},
        {"name": "timestep", "kind": "timestep", "dtype": "float32", "shape": [1], "host": false},
        {"name": "guidance", "kind": "guidance", "dtype": "float32", "shape": [1], "host": false},
        {"name": "latent_image_ids", "kind": "const", "dtype": "int64", "shape": [1, 4, 4], "host": false},
        {"name": "image_latent_ids", "kind": "const", "dtype": "int64", "shape": [1, 0, 4], "host": false},
        {"name": "txt_ids", "kind": "const", "dtype": "int64", "shape": [1, 8, 4], "host": false}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "denoise_predict",
      "placement": "primary",
      "mef": "denoise_predict.mef",
      "mef_sha256": "HASH",
      "weights": "denoise_predict.weights.safetensors",
      "inputs": [
        {"name": "latents", "kind": "latents", "dtype": "float32", "shape": [1, 4, 8], "host": false},
        {"name": "noise_pred", "kind": "prev_output", "dtype": "float32", "shape": [1, 4, 8], "host": false},
        {"name": "dt", "kind": "dt", "dtype": "float32", "shape": [1], "host": false}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "vae_decode",
      "placement": "primary",
      "mef": "vae_decode.mef",
      "mef_sha256": "HASH",
      "weights": "vae_decode.weights.safetensors",
      "inputs": [
        {"name": "latents", "kind": "latents", "dtype": "float32", "shape": [1, 4, 8], "host": false},
        {"name": "h_carrier", "kind": "const", "dtype": "float32", "shape": [2], "host": true},
        {"name": "w_carrier", "kind": "const", "dtype": "float32", "shape": [2], "host": true}
      ],
      "outputs": ["output0"]
    }
  ],
  "geometry": {
    "width": 4,
    "height": 4,
    "batch_size": 1,
    "max_prompt_tokens": 8,
    "latent_shape": [1, 4, 8],
    "pad_token_id": 0,
    "vocab_size": 2000
  },
  "schedule": {
    "default_steps": 4,
    "min_steps": 1,
    "max_steps": 8,
    "default_guidance": 3.5,
    "use_empirical_mu": false,
    "shift_terminal": null
  },
  "encoding": "bf16",
  "devices": {"api": "cuda", "ordinals": [0]}
}"#
    .replace("HASH", &"0".repeat(64))
}

/// A fresh on-disk bundle dir with the weight registries and const payloads
/// the executor reads at `initialize` (MEF files are never opened by the
/// fake bridge). One dir per test so parallel tests never share files.
fn bundle_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mach-diffusion-exec-test-{}-{tag}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("const")).expect("create bundle dir");

    // Minimal safetensors: 8-byte little-endian header length + JSON header
    // (+ payload). The text encoder carries the one real weight; the other
    // stages carry valid empty registries.
    let te_header = br#"{"te_scale":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.to_vec();
    let mut te = Vec::new();
    te.extend_from_slice(&(te_header.len() as u64).to_le_bytes());
    te.extend_from_slice(&te_header);
    te.extend_from_slice(&2.0f32.to_le_bytes());
    fs::write(dir.join("text_encoder.weights.safetensors"), te).expect("write te weights");
    let mut empty = Vec::new();
    empty.extend_from_slice(&2u64.to_le_bytes());
    empty.extend_from_slice(b"{}");
    for stage in ["denoise_compute", "denoise_predict", "vae_decode"] {
        fs::write(dir.join(format!("{stage}.weights.safetensors")), &empty)
            .expect("write empty weights");
    }

    let consts: &[(&str, usize)] = &[
        ("image_latents", 0),
        ("latent_image_ids", 4 * 4 * 8),
        ("image_latent_ids", 0),
        ("txt_ids", 8 * 4 * 8),
        ("h_carrier", 2 * 4),
        ("w_carrier", 2 * 4),
    ];
    for (name, bytes) in consts {
        fs::write(
            dir.join("const").join(format!("{name}.bin")),
            vec![0u8; *bytes],
        )
        .expect("write const");
    }
    dir
}

fn params(tag: &str) -> DiffusionParams {
    let manifest: BundleManifest =
        serde_json::from_str(&tiny_manifest_json()).expect("the tool-emitted manifest parses");
    DiffusionParams {
        bundle_dir: bundle_dir(tag),
        manifest,
    }
}

/// Executor + fake bridge with the image output installed: every stage's
/// `output0` resolves to sentinel 999, whose metadata is the finished
/// uint8 image (only the final read consumes it — intermediate outputs are
/// chained, never read).
fn setup(tag: &str) -> (FakeBridge, DiffusionExecutor, Vec<u8>) {
    let bridge = FakeBridge::new().with_execute_recording();
    let image: Vec<u8> = (0..IMAGE_BYTES as u8).collect();
    bridge.set_map_lookup("output0", 999);
    bridge.set_tensor_meta(
        999,
        FakeTensorMeta {
            dtype: Dtype::Uint8,
            num_elements: IMAGE_BYTES,
            data: image.clone(),
        },
    );
    (
        bridge,
        DiffusionExecutor::new(params(tag)).expect("v1 tiny bundle"),
        image,
    )
}

fn job() -> Arc<DiffusionJob> {
    Arc::new(DiffusionJob {
        num_denoise_steps: NUM_STEPS,
        seed: 42,
        guidance: 3.5,
        duration_s: None,
        skip_video: false,
        conditions: Vec::new(),
        conditioning_images: Arc::default(),
        video: None,
    })
}

fn row(id: u64, prefilling: bool, tokens: &[i64]) -> SequenceInfo {
    SequenceInfo {
        id: RequestId(id),
        is_prefilling: prefilling,
        active_tokens: tokens.iter().copied().collect(),
        diffusion: Some(job()),
        ..SequenceInfo::default()
    }
}

fn batch(batch_id: u64, seq: SequenceInfo) -> ReadyBatch {
    let mut b = ReadyBatch {
        batch_id,
        ..ReadyBatch::default()
    };
    b.sequences.push(seq);
    b
}

/// Drives one request through prefill + decode rows and returns the emitted
/// step indices.
fn run_request(bridge: &mut FakeBridge, exec: &mut DiffusionExecutor, id: u64) -> Vec<usize> {
    let mut emitted = Vec::new();
    let prompt: Vec<i64> = vec![1001, 1002, 1003, 1004, 1005];
    let result = exec.execute(bridge, batch(1, row(id, true, &prompt)));
    emitted.push(result.sampled_tokens[0][0].get().expect("usable token"));
    for step in 1..u64::from(NUM_STEPS) {
        let result = exec.execute(bridge, batch(1 + step, row(id, false, &[])));
        emitted.push(result.sampled_tokens[0][0].get().expect("usable token"));
    }
    emitted
        .iter()
        .map(|&t| usize::try_from(t).expect("step indices are non-negative"))
        .collect()
}

#[test]
fn tool_emitted_manifest_parses_with_the_engine_schema() {
    // `deny_unknown_fields` on the engine side makes this a two-way pin:
    // a field the tool adds or renames fails here before any GPU is near.
    let manifest: BundleManifest = serde_json::from_str(&tiny_manifest_json()).expect("parse");
    assert_eq!(manifest.stages.len(), 4);
    assert_eq!(manifest.geometry.max_prompt_tokens, 8);
}

#[test]
fn initialize_loads_stages_binds_weights_and_wires_static_slots() {
    let (mut bridge, mut exec, _) = setup("init");
    exec.initialize(&mut bridge);

    // Four MEFs loaded in manifest order.
    let mefs = bridge.load_mef_calls();
    let names: Vec<&str> = mefs
        .iter()
        .map(|p| {
            std::path::Path::new(p)
                .file_name()
                .and_then(|n| n.to_str())
                .expect("mef path has a UTF-8 file name")
        })
        .collect();
    assert_eq!(
        names,
        [
            "text_encoder.mef",
            "denoise_compute.mef",
            "denoise_predict.mef",
            "vae_decode.mef",
        ],
    );
    assert_eq!(bridge.init_mef_calls(), 4);

    // Persistent maps sized to each stage's declared arity.
    let map_slots: Vec<usize> = bridge
        .create_input_map_calls()
        .iter()
        .map(|c| c.num_slots)
        .collect();
    assert_eq!(map_slots, [2, 8, 3, 3]);

    // Device consts uploaded once (4 of the 6 consts; the carriers are
    // host-resident). The homes for tokens, bias, and the 3 scalars are small,
    // so each stage stages its own into one arena: prefill, denoise_compute
    // and denoise_predict each allocate one; the VAE has none.
    let allocs = bridge.alloc_calls();
    let alloc_names: Vec<&str> = allocs.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        alloc_names
            .iter()
            .filter(|n| n.starts_with("_diffusion_arena"))
            .count(),
        3,
        "one home arena per stage with homes; saw {alloc_names:?}",
    );
    assert_eq!(
        homes(&bridge).len(),
        5,
        "token_ids, attention_bias, timestep, guidance, dt"
    );
    for expected in [
        "image_latents",
        "latent_image_ids",
        "image_latent_ids",
        "txt_ids",
    ] {
        assert!(
            alloc_names.contains(&expected),
            "missing static tensor {expected}; saw {alloc_names:?}",
        );
    }
    // The VAE's shape carriers wire as borrowed host pointers, never upload.
    let host_wired: Vec<Vec<i64>> = bridge
        .wire_scalar_slot_calls()
        .iter()
        .map(|c| c.shape.clone())
        .collect();
    assert_eq!(host_wired, [vec![2], vec![2]]);
}

#[test]
fn one_request_streams_step_indices_and_lands_the_image() {
    let (mut bridge, mut exec, image) = setup("ride");
    exec.initialize(&mut bridge);
    let before_execs = bridge.execute_model_with_calls().len();

    let emitted = run_request(&mut bridge, &mut exec, 7);
    assert_eq!(emitted, [0, 1, 2, 3], "one completed step index per row");

    // 1 text encode + 4 steps x (denoise_compute + denoise_predict) + 1 VAE.
    let execs = bridge.execute_model_with_calls().len() - before_execs;
    assert_eq!(execs, 10);

    // The one D2H is the finished image, read twice by the stable-read
    // guard; nothing else round-trips the host.
    assert_eq!(bridge.copy_tensor_to_host_calls(), 2);

    // Prefill refreshed the token + bias homes; every step refreshed
    // timestep + guidance (denoise_compute) and dt (denoise_predict). Each
    // stage's homes share one arena, so each refresh is one copy.
    assert!(bridge.copy_to_tensor_calls().is_empty());
    assert_eq!(bridge.range_copy_calls().len(), 1 + 2 * NUM_STEPS as usize,);

    let store = exec
        .facts()
        .diffusion_outputs
        .expect("diffusion executor always exposes a store");
    let generated = store.take(RequestId(7)).expect("image landed");
    assert_eq!(generated.rgb8, image);
    assert_eq!((generated.width, generated.height), (WIDTH, HEIGHT));
    assert_eq!(generated.seed, 42);
    assert!(store.take(RequestId(7)).is_none(), "take removes");
}

#[test]
fn the_seat_frees_on_completion_so_the_next_request_admits() {
    let (mut bridge, mut exec, _) = setup("seats");
    exec.initialize(&mut bridge);
    assert_eq!(run_request(&mut bridge, &mut exec, 1), [0, 1, 2, 3]);
    assert_eq!(run_request(&mut bridge, &mut exec, 2), [0, 1, 2, 3]);
    let store = exec.facts().diffusion_outputs.expect("store");
    assert!(store.take(RequestId(2)).is_some());
}

#[test]
fn a_cancelled_requests_seat_is_reclaimed_for_the_next_prefill() {
    let (mut bridge, mut exec, _) = setup("reclaim");
    exec.initialize(&mut bridge);

    // Request 1 runs prefill only (holding the single seat), then vanishes
    // from scheduling — the cancel-mid-loop shape.
    let result = exec.execute(&mut bridge, batch(1, row(1, true, &[1001, 1002])));
    assert_eq!(result.sampled_tokens[0][0].get(), Some(0));

    // Request 2's prefill must reclaim the stale seat rather than panic.
    let emitted = run_request(&mut bridge, &mut exec, 2);
    assert_eq!(emitted, [0, 1, 2, 3]);
}

#[test]
#[should_panic(expected = "decode row without a diffusion job in flight")]
fn a_decode_row_after_completion_fails_loudly() {
    let (mut bridge, mut exec, _) = setup("overrun");
    exec.initialize(&mut bridge);
    let _ = run_request(&mut bridge, &mut exec, 3);
    // The scheduler's Length countdown retired the request; one more decode
    // row is a scheduler bug the executor must not paper over.
    let _ = exec.execute(&mut bridge, batch(99, row(3, false, &[])));
}

#[test]
#[should_panic(expected = "without a diffusion job")]
fn a_token_row_on_a_diffusion_engine_fails_loudly() {
    let (mut bridge, mut exec, _) = setup("tokenrow");
    exec.initialize(&mut bridge);
    let mut seq = row(4, true, &[1, 2, 3]);
    seq.diffusion = None;
    let _ = exec.execute(&mut bridge, batch(1, seq));
}

#[test]
fn prompts_are_padded_and_biased_to_the_bundle_length() {
    let (mut bridge, mut exec, _) = setup("padding");
    exec.initialize(&mut bridge);
    let _ = exec.execute(&mut bridge, batch(1, row(5, true, &[1001])));

    // One home refresh at prefill (tokens and bias, fused) plus step 0's two
    // (denoise_compute's two scalars fused, `denoise_predict`'s one).
    assert_eq!(bridge.range_copy_calls().len(), 1 + 2);
    let tokens = &homes(&bridge)[0];
    let mut want = vec![1001_i64];
    want.resize(8, PAD_TOKEN_ID);
    assert_eq!(
        bridge.device_bytes_id(tokens.0),
        want.iter()
            .flat_map(|t| t.to_ne_bytes())
            .collect::<Vec<u8>>(),
        "the prompt is padded to the bundle length",
    );
}

/// Pins WHICH timestep/dt/guidance value reaches each denoise step, not just
/// that a refresh happened: the fake records the copied bytes, and the
/// expectation is computed through the same public schedule functions the
/// executor uses, so per-step scalar indexing is CPU-testable instead of
/// riding on the env-gated GPU gate alone.
#[test]
fn per_step_scalars_carry_the_schedule_values_in_order() {
    let (mut bridge, mut exec, _) = setup("scalarvalues");
    exec.initialize(&mut bridge);
    run_request(&mut bridge, &mut exec, 11);

    let homes = homes(&bridge);
    let scalar_id = |name: &str| {
        let i = ["token_ids", "attention_bias", "timestep", "guidance", "dt"]
            .iter()
            .position(|n| *n == name)
            .unwrap_or_else(|| panic!("no device home for {name}"));
        homes[i].0
    };
    // Every value a copy landed in the home, in order.
    let values_for = |id: u32| -> Vec<f32> {
        let (root, at) = bridge.view_root_id(id);
        bridge
            .range_copy_calls()
            .iter()
            .filter(|c| {
                c.root_id == Some(root)
                    && c.root_offset <= at
                    && at + 4 <= c.root_offset + c.byte_len
            })
            .map(|c| {
                let i = at - c.root_offset;
                f32::from_le_bytes(c.payload[i..i + 4].try_into().expect("4-byte f32 scalar"))
            })
            .collect()
    };

    // The executor builds this exact parameterization from the manifest
    // (tiny: linear mu, no terminal stretch, image_seq = latent seq = 4).
    let params = engine_core::diffusion_schedule::SigmaScheduleParams {
        use_empirical_mu: false,
        use_dynamic_shifting: true,
        base_image_seq_len: engine_core::diffusion_schedule::FLUX2_BASE_IMAGE_SEQ_LEN,
        max_image_seq_len: engine_core::diffusion_schedule::FLUX2_MAX_IMAGE_SEQ_LEN,
        base_shift: engine_core::diffusion_schedule::FLUX2_BASE_SHIFT,
        max_shift: engine_core::diffusion_schedule::FLUX2_MAX_SHIFT,
        shift_terminal: None,
    };
    let sigmas = engine_core::diffusion_schedule::sigma_schedule(&params, 4, NUM_STEPS);
    let (timesteps, dts) = engine_core::diffusion_schedule::timesteps_and_dts(&sigmas);

    assert_eq!(
        values_for(scalar_id("timestep")),
        timesteps,
        "each denoise_compute dispatch must carry its own step's timestep",
    );
    assert_eq!(
        values_for(scalar_id("dt")),
        dts,
        "each denoise_predict dispatch must carry its own step's dt",
    );
    assert_eq!(
        values_for(scalar_id("guidance")),
        vec![3.5; NUM_STEPS as usize],
        "guidance refreshes with the request's value every step",
    );
}

/// The MiniMax-H3 manifest, verbatim from the engine-core golden.
const H3_MANIFEST_JSON: &str = r#"{
  "schema_version": 2,
  "model_id": "minimax-h3-fl2va",
  "stages": [
    {
      "name": "h3_text_encoder",
      "placement": "primary",
      "inputs": [
        {"name": "token_ids", "kind": "token_ids", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "attention_bias", "kind": "attention_mask", "dtype": "float32", "shape": [1, 1, -1, -1], "host": false},
        {"name": "position_ids", "kind": "mrope_position_ids", "dtype": "int64", "shape": [3, -1], "host": true},
        {"name": "image_embeds", "kind": "image_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false},
        {"name": "image_token_indices", "kind": "image_token_index", "dtype": "int32", "shape": [-1], "host": false},
        {"name": "deepstack_embeds_0", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false},
        {"name": "deepstack_embeds_1", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false},
        {"name": "deepstack_embeds_2", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "denoise_compute",
      "placement": "primary",
      "mef": "denoise_compute.mef",
      "mef_sha256": "HASH_DC",
      "weights": "denoise_compute.weights.safetensors",
      "inputs": [
        {"name": "video_rows", "kind": "video_img_rows", "dtype": "float32", "shape": [-1, 96], "host": false},
        {"name": "audio_rows", "kind": "audio_latents", "dtype": "float32", "shape": [-1, 32], "host": false},
        {"name": "prompt_embeds", "kind": "text_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false},
        {"name": "row_source", "kind": "row_source", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "rope_cos", "kind": "rope_cos", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "rope_sin", "kind": "rope_sin", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "combined_indices", "kind": "adaln_index", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "inverse_indices", "kind": "timestep_index", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "timesteps", "kind": "timestep_table", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "cu_seqlens", "kind": "cu_seqlens", "dtype": "uint32", "shape": [-1], "host": false},
        {"name": "max_seq_len", "kind": "max_seq_len", "dtype": "uint32", "shape": [1], "host": true},
        {"name": "video_target_rows", "kind": "video_target_rows", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "audio_rows_index", "kind": "audio_row_index", "dtype": "int64", "shape": [-1], "host": false}
      ],
      "outputs": ["output0", "output1"]
    },
    {
      "name": "denoise_predict",
      "placement": "primary",
      "mef": "denoise_predict.mef",
      "mef_sha256": "HASH_DP",
      "weights": "denoise_predict.weights.safetensors",
      "inputs": [
        {"name": "latents_video", "kind": "video_latents", "dtype": "float32", "shape": [-1, 96], "host": false},
        {"name": "latents_audio", "kind": "audio_latents", "dtype": "float32", "shape": [-1, 32], "host": false},
        {"name": "pred_video", "kind": "prev_output", "dtype": "float32", "shape": [-1, 96], "host": false,
         "source": {"stage": "denoise_compute", "output": "output0"}},
        {"name": "pred_audio", "kind": "prev_output", "dtype": "float32", "shape": [-1, 32], "host": false,
         "source": {"stage": "denoise_compute", "output": "output1"}},
        {"name": "timestep_video", "kind": "video_timestep", "dtype": "float32", "shape": [1], "host": false},
        {"name": "timestep_audio", "kind": "audio_timestep", "dtype": "float32", "shape": [1], "host": false},
        {"name": "sigma_ratio_video", "kind": "video_sigma_ratio", "dtype": "float32", "shape": [1], "host": false},
        {"name": "sigma_ratio_audio", "kind": "audio_sigma_ratio", "dtype": "float32", "shape": [1], "host": false}
      ],
      "outputs": ["output0", "output1"],
      "output_streams": {"output0": "video", "output1": "audio"}
    },
    {
      "name": "vae_decode",
      "placement": "primary",
      "mef": "vae_decode.mef",
      "mef_sha256": "HASH_VAE",
      "weights": "vae_decode.weights.safetensors",
      "inputs": [
        {"name": "latents", "kind": "video_latents", "dtype": "float32", "shape": [1, 24, -1, -1, -1], "host": false},
        {"name": "rope_cos", "kind": "vae_rope_cos", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "rope_sin", "kind": "vae_rope_sin", "dtype": "float32", "shape": [-1, 48], "host": false}
      ],
      "outputs": ["output0"],
      "output_streams": {"output0": "video"}
    },
    {
      "name": "audio_vae_decode",
      "placement": "primary",
      "inputs": [
        {"name": "latents", "kind": "audio_latents", "dtype": "float32", "shape": [2, 32, -1], "host": false}
      ],
      "outputs": ["output0"],
      "output_streams": {"output0": "audio"}
    }
  ],
  "geometry": {
    "width": 1344,
    "height": 768,
    "batch_size": 1,
    "max_prompt_tokens": 4096,
    "pad_token_id": 151643,
    "vocab_size": 151936,
    "audio_video": {
      "min_duration_s": 4.0,
      "max_duration_s": 15.0,
      "video": {"dtype": "float32", "latent_shape": [24, -1, 48, 84], "state_shape": [-1, 96],
                "next_state": {"stage": "denoise_predict", "output": "output0"}},
      "audio": {"dtype": "float32", "latent_shape": [2, 32, -1], "state_shape": [-1, 32],
                "next_state": {"stage": "denoise_predict", "output": "output1"}}
    }
  },
  "schedule": {
    "default_steps": 50,
    "min_steps": 1,
    "max_steps": 50,
    "default_guidance": 0.0,
    "use_empirical_mu": false,
    "shift_terminal": null,
    "shift_streams": [{"name": "video", "shift": 12.0}, {"name": "audio", "shift": 3.0}]
  },
  "output": {
    "video": {"source": {"stage": "vae_decode", "output": "output0"}, "format": "f32_unit_bcthw", "fps": 24},
    "audio": {"source": {"stage": "audio_vae_decode", "output": "output0"}, "format": "f32_planar",
              "sample_rate": 32000, "samples_per_latent": 800},
    "container": "mp4"
  },
  "host_plan": {
    "dit_rope_theta": 10000.0,
    "imgvid_cond_noise_aug": 0.999,
    "vae": {"clip_frames": 17, "token_drop": 3, "temporal_stride": 4, "spatial_stride": 16,
            "tile_px": 256, "tile_overlap_min_px": 64, "rope_dim": 48, "rope_theta": 100.0,
            "suffix_tokens": 5}
  },
  "encoding": "bf16",
  "devices": {"api": "cuda", "ordinals": [0]}
}"#;

#[test]
fn a_v2_bundle_is_refused_as_unsupported() {
    let bridge = FakeBridge::new().with_execute_recording();
    let zeros = "0".repeat(64);
    let json = H3_MANIFEST_JSON
        .replace("HASH_DC", &zeros)
        .replace("HASH_DP", &zeros)
        .replace("HASH_VAE", &zeros);
    let mut manifest: BundleManifest = serde_json::from_str(&json).expect("H3 golden parses");
    manifest.devices.api = BundleDeviceApi::host();
    let params = DiffusionParams {
        bundle_dir: PathBuf::from("/bundles/h3"),
        manifest,
    };
    let Err(msg) = DiffusionExecutor::new(params) else {
        panic!("a schema v2 bundle must be refused");
    };
    assert!(msg.contains("schema v2"), "{msg}");
    assert!(msg.contains("AvDiffusionExecutor"), "{msg}");
    assert!(msg.contains("placeholder"), "{msg}");
    assert!(
        bridge.load_mef_calls().is_empty(),
        "refusal precedes any load"
    );
    assert_eq!(bridge.init_mef_calls(), 0);
}
