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

use super::*;

fn manifest_json() -> String {
    r#"{
            "schema_version": 1,
            "model_id": "flux2-klein",
            "stages": [
                {
                    "name": "text_encoder",
                    "placement": "primary",
                    "mef": "text_encoder.mef",
                    "mef_sha256": "HASH",
                    "weights": "text_encoder.safetensors",
                    "inputs": [
                        {"name": "token_ids", "kind": "token_ids", "dtype": "int64", "shape": [1, 512]},
                        {"name": "mask", "kind": "attention_mask", "dtype": "float32", "shape": [1, 512]}
                    ],
                    "outputs": ["text_embeds"]
                },
                {
                    "name": "vae_decode",
                    "placement": "primary",
                    "mef": "vae_decode.mef",
                    "mef_sha256": "HASH",
                    "weights": "vae_decode.safetensors",
                    "inputs": [
                        {"name": "latents", "kind": "prev_output", "dtype": "bfloat16", "shape": [1, 1024, 64]},
                        {"name": "h", "kind": "const", "dtype": "int64", "shape": [1], "host": true}
                    ],
                    "outputs": ["image"]
                }
            ],
            "geometry": {
                "width": 512, "height": 512, "batch_size": 1,
                "max_prompt_tokens": 512, "latent_shape": [1, 1024, 64],
                "pad_token_id": 0, "vocab_size": 151936
            },
            "schedule": {
                "default_steps": 28, "min_steps": 1, "max_steps": 50,
                "default_guidance": 3.5
            },
            "encoding": "bf16",
            "devices": {"api": "cuda", "ordinals": [0]}
        }"#
    .replace("HASH", &"0".repeat(64))
}

fn params() -> DiffusionParams {
    let mut manifest: BundleManifest =
        serde_json::from_str(&manifest_json()).expect("golden manifest parses");
    // The golden JSON pins the tool's cuda spelling; validate() compares
    // against the running host, so the fixture serves from it.
    manifest.devices.api = BundleDeviceApi::host();
    DiffusionParams {
        bundle_dir: PathBuf::from("/bundles/test"),
        manifest,
    }
}

/// The Config shape the CLI boot fork produces for a diffusion bundle.
fn diffusion_config(p: &DiffusionParams) -> Config {
    Config {
        max_batch_size: 1,
        max_seq_len: p.manifest.geometry.max_prompt_tokens as usize
            + p.manifest.schedule.max_steps as usize
            + 1,
        device_memory_utilization: 0.0,
        ..Config::default()
    }
}

/// The boot sequence length uses the manifest's single admission cap.
#[test]
fn the_boot_seq_len_is_sized_from_the_serving_prompt_cap() {
    let p = h3_params();
    assert_eq!(p.manifest.geometry.max_prompt_tokens, 4096);
    let mut config = diffusion_config(&p);
    assert_eq!(config.max_seq_len, 4_147, "4096 prompt + 50 steps + 1");
    p.validate(&config)
        .expect("the CLI's boot config satisfies validate()");

    config.max_seq_len = 4_146;
    let err = p
        .validate(&config)
        .expect_err("one token short of the cap must be refused");
    assert!(err.contains("4147"), "the refusal names the cap: {err}");
}

#[test]
fn golden_manifest_round_trips() {
    // Parse the golden JSON directly: this pins the wire spellings
    // (params() rewrites device.api to the running host for validate()).
    let m: BundleManifest = serde_json::from_str(&manifest_json()).expect("golden manifest parses");
    let m = &m;
    assert_eq!(m.schema_version, BUNDLE_SCHEMA_V1);
    assert_eq!(m.stages.len(), 2);
    assert_eq!(m.stages[0].inputs[0].kind, StageInputKind::TokenIds);
    assert_eq!(m.stages[1].inputs[0].kind, StageInputKind::PrevOutput);
    assert_eq!(m.stages[1].inputs[1].kind, StageInputKind::Const);
    assert!(m.stages[1].inputs[1].host, "host flag survives parsing");
    assert!(!m.stages[0].inputs[0].host, "host defaults off");
    assert_eq!(m.encoding, BundleEncoding::Bf16);
    assert_eq!(m.devices.api, BundleDeviceApi::Cuda);
    assert!(m.schedule.use_empirical_mu, "empirical mu defaults on");
    assert_eq!(m.schedule.shift_terminal, None);
    // Serialize→parse equality: the tool's output and the engine's view
    // agree on every field.
    let re: BundleManifest =
        serde_json::from_str(&serde_json::to_string(m).expect("serializes")).expect("round-trips");
    assert_eq!(&re, m);
}

/// An unknown manifest field is a newer tool talking to an older engine:
/// refuse rather than serve a bundle half-understood.
#[test]
fn unknown_manifest_field_is_rejected() {
    let with_extra =
        manifest_json().replacen("\"model_id\"", "\"novel_field\": 1, \"model_id\"", 1);
    assert!(serde_json::from_str::<BundleManifest>(&with_extra).is_err());
}

#[test]
fn valid_bundle_and_config_pass() {
    let p = params();
    assert_eq!(p.validate(&diffusion_config(&p)), Ok(()));
}

#[test]
fn schema_version_mismatch_is_rejected() {
    let mut p = params();
    p.manifest.schema_version = 3;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("schema_version"), "{err}");
}

#[test]
fn non_batch1_bundle_is_rejected() {
    let mut p = params();
    p.manifest.geometry.batch_size = 2;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("batch-1"), "{err}");
}

#[test]
fn inverted_step_bounds_are_rejected() {
    let mut p = params();
    p.manifest.schedule.min_steps = 60;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("step bounds"), "{err}");
    let err = h3_err(|m| m.schedule.max_steps = 1_000_000_000);
    assert_err_contains(&err, "MAX_DIFFUSION_STEPS");
}

#[test]
fn unbound_manifest_hash_is_rejected() {
    let mut p = params();
    p.manifest.stages[0].mef_sha256 = Some("not-a-hash".to_string());
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("unbound"), "{err}");
}

#[test]
fn short_max_seq_len_is_rejected() {
    let p = params();
    let mut cfg = diffusion_config(&p);
    cfg.max_seq_len -= 1;
    let err = p.validate(&cfg).unwrap_err();
    assert!(err.contains("max_seq_len"), "{err}");
}

/// The hash binding must be able to fail: a bundle whose MEF bytes do
/// not hash to the manifest is a different export and `load` refuses it.
#[test]
fn load_rejects_a_mef_that_does_not_hash_to_the_manifest() {
    let dir = std::env::temp_dir().join(format!(
        "diffusion-load-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp bundle dir");
    std::fs::write(dir.join("bundle.json"), manifest_json()).expect("write manifest");
    std::fs::write(dir.join("text_encoder.mef"), b"not the bound bytes").expect("write fake mef");
    std::fs::write(dir.join("vae_decode.mef"), b"also unbound").expect("write fake mef");
    let err = DiffusionParams::load(&dir).expect_err("mismatched hash must refuse");
    assert!(err.contains("different export"), "{err}");
    std::fs::remove_dir_all(&dir).expect("remove temp bundle dir");
}

/// Artifact references must stay inside the bundle: `Path::join` honors
/// absolute paths and `..`, so an unchecked manifest could hash-bind and
/// read arbitrary host files.
#[test]
fn escaping_artifact_paths_are_rejected_at_load() {
    let dir = std::env::temp_dir().join(format!(
        "diffusion-path-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp bundle dir");
    for (field, bad) in [
        ("text_encoder.mef", "/etc/hosts"),
        ("text_encoder.mef", "../outside.mef"),
        ("text_encoder.safetensors", "../../weights"),
    ] {
        let json = manifest_json().replacen(field, bad, 1);
        std::fs::write(dir.join("bundle.json"), json).expect("write manifest");
        let err = DiffusionParams::load(&dir).expect_err("escape must refuse");
        assert!(err.contains("relative path"), "{err}");
    }
    std::fs::remove_dir_all(&dir).expect("remove temp bundle dir");
}

/// The wire keeps `shift_terminal` at `f64`: the exporting scheduler
/// computes in `f64`, and a value chosen to not round-trip through `f32`
/// must parse back exactly.
#[test]
fn shift_terminal_survives_the_wire_at_f64() {
    let terminal = 0.876_543_209_876_543_1_f64;
    // Bit-exact on purpose: the test IS about representation, and the
    // deliberate f32 round-trip is what the old wire type would do.
    #[allow(clippy::cast_possible_truncation)]
    let through_f32 = f64::from(terminal as f32);
    assert_ne!(
        through_f32.to_bits(),
        terminal.to_bits(),
        "test value must not fit f32"
    );
    let json = manifest_json().replacen(
        "\"default_guidance\": 3.5",
        "\"default_guidance\": 3.5, \"shift_terminal\": 0.8765432098765431",
        1,
    );
    assert!(json.contains("0.8765432098765431"), "replacement applied");
    let m: BundleManifest = serde_json::from_str(&json).expect("parses");
    assert_eq!(
        m.schedule.shift_terminal.map(f64::to_bits),
        Some(terminal.to_bits())
    );
}

/// A NaN bundle default would feed the guidance scalar unchecked.
#[test]
fn non_finite_default_guidance_is_rejected() {
    let mut p = params();
    p.manifest.schedule.default_guidance = f32::NAN;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("default_guidance"), "{err}");
}

/// A degenerate terminal stretch produces NaN/inf sigmas: refuse the
/// geometry at validation instead of serving garbage renders.
#[test]
fn degenerate_shift_terminal_is_rejected() {
    let mut p = params();
    p.manifest.schedule.shift_terminal = Some(1.0);
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("strictly inside"), "{err}");

    let mut p = params();
    p.manifest.schedule.shift_terminal = Some(0.9);
    p.manifest.schedule.min_steps = 1;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("min_steps >= 2"), "{err}");
}

#[test]
fn shift_streams_parse_and_validate() {
    let p = h3_params();
    assert_eq!(
        p.manifest.schedule.shift_streams,
        Some(vec![
            ShiftStream {
                name: "video".to_string(),
                shift: 12.0
            },
            ShiftStream {
                name: "audio".to_string(),
                shift: 3.0
            },
        ])
    );
    p.validate(&diffusion_config(&p))
        .expect("valid H3 schedule");
}

/// FLUX.2 bundles keep their exact wire form: no `shift_streams` key.
#[test]
fn flux2_schedule_serializes_without_shift_streams() {
    let p = params();
    assert_eq!(p.manifest.schedule.shift_streams, None);
    let json = serde_json::to_string(&p.manifest.schedule).expect("serializes");
    assert!(!json.contains("shift_streams"), "{json}");
}

#[test]
fn invalid_shift_streams_are_rejected() {
    fn streams(p: &mut DiffusionParams) -> &mut Vec<ShiftStream> {
        p.manifest
            .schedule
            .shift_streams
            .as_mut()
            .expect("H3 fixture")
    }

    let h3 = h3_params;

    let mut p = h3();
    p.manifest.schedule.use_empirical_mu = true;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("excludes use_empirical_mu"), "{err}");

    let mut p = h3();
    p.manifest.schedule.shift_terminal = Some(0.5);
    p.manifest.schedule.min_steps = 2;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("excludes use_empirical_mu"), "{err}");

    let mut p = h3();
    streams(&mut p).clear();
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("at least one stream"), "{err}");

    let mut p = h3();
    streams(&mut p)[1].name = "video".to_string();
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("unique"), "{err}");

    let mut p = h3();
    streams(&mut p)[0].shift = 0.0;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("must be finite and > 0"), "{err}");

    let mut p = h3();
    streams(&mut p)[1].name = "x".to_string();
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("exactly the streams video and audio"), "{err}");
}

#[test]
fn hip_device_api_round_trips_without_cuda_aliasing() {
    let api: BundleDeviceApi = serde_json::from_str("\"hip\"").expect("HIP API");
    assert_eq!(api, BundleDeviceApi::Hip);
    assert_eq!(api.as_str(), "hip");
    assert_eq!(serde_json::to_string(&api).expect("serializes"), "\"hip\"");
    assert_ne!(api, BundleDeviceApi::Cuda);
    assert!(BundleDeviceApi::Hip.supports_platform(false));
    assert!(BundleDeviceApi::Cuda.supports_platform(false));
    assert!(!BundleDeviceApi::Metal.supports_platform(false));
    assert!(BundleDeviceApi::Metal.supports_platform(true));
    assert!(!BundleDeviceApi::Hip.supports_platform(true));
    assert!(!BundleDeviceApi::Cuda.supports_platform(true));
    if !cfg!(target_os = "macos") {
        let mut p = params();
        p.manifest.devices.api = api;
        p.validate(&diffusion_config(&p))
            .expect("HIP bundle is valid on Linux");
    }
}

/// MEF device bindings are compile-fixed: a bundle exported on another
/// ordinal or for the other device API must be refused at validation,
/// not fail deep in the runtime.
#[test]
fn device_mismatch_is_rejected() {
    let p = params();
    let mut cfg = diffusion_config(&p);
    cfg.gpu_ordinal = 3;
    let err = p.validate(&cfg).unwrap_err();
    assert!(err.contains("would register [3]"), "{err}");

    let mut p = params();
    p.manifest.devices.api = match BundleDeviceApi::host() {
        BundleDeviceApi::Cuda | BundleDeviceApi::Hip => BundleDeviceApi::Metal,
        BundleDeviceApi::Metal => BundleDeviceApi::Cuda,
    };
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("exported for"), "{err}");
}

/// A mesh stage runs on every registered ordinal, so one ordinal can
/// never serve it.
#[test]
fn mesh_placement_needs_a_second_device() {
    let mut p = h3_params();
    p.manifest.stages[1].placement = StagePlacement::Mesh;
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("needs two or more ordinals"), "{err}");
}

/// The registration list binds MEF device refs *positionally*, so the
/// engine must register exactly `devices.ordinals` in export order.
#[test]
fn multi_device_bundle_binds_the_exact_registration_list() {
    let mut p = h3_params();
    p.manifest.devices.ordinals = vec![0, 1];
    for stage in &mut p.manifest.stages {
        if stage.name.starts_with("denoise_") {
            stage.placement = StagePlacement::Mesh;
        }
    }
    let mut cfg = diffusion_config(&p);
    cfg.gpu_ordinal = 0;
    cfg.device_ordinals = vec![0, 1];
    assert_eq!(p.validate(&cfg), Ok(()));

    // Same set, other order: a different binding, refused.
    let mut swapped = diffusion_config(&p);
    swapped.device_ordinals = vec![1, 0];
    let err = p.validate(&swapped).unwrap_err();
    assert!(err.contains("exported on devices [0, 1]"), "{err}");

    // One registered device cannot serve a two-device export.
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("exported on devices [0, 1]"), "{err}");
}

#[test]
fn device_ordinals_must_be_unique_and_non_empty() {
    let mut p = params();
    p.manifest.devices.ordinals.clear();
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("devices.ordinals is empty"), "{err}");

    let mut p = params();
    p.manifest.devices.ordinals = vec![0, 0];
    let err = p.validate(&diffusion_config(&p)).unwrap_err();
    assert!(err.contains("repeats ordinal 0"), "{err}");
}

/// The device/placement spellings are the schema's, with no compat path:
/// a bundle still carrying the retired single `device` object, or a stage
/// without a placement, fails to parse.
#[test]
fn devices_and_placement_are_the_required_spellings() {
    let json = manifest_json();
    let legacy = json.replace(
        r#""devices": {"api": "cuda", "ordinals": [0]}"#,
        r#""device": {"api": "cuda", "ordinal": 0}"#,
    );
    assert_ne!(legacy, json, "the golden fixture carries devices");
    assert!(serde_json::from_str::<BundleManifest>(&legacy).is_err());
    let unplaced = json.replace(r#""placement": "primary","#, "");
    assert!(serde_json::from_str::<BundleManifest>(&unplaced).is_err());

    let m: BundleManifest = serde_json::from_str(&json).expect("golden parses");
    assert_eq!(m.devices.ordinals, vec![0]);
    assert!(
        m.stages
            .iter()
            .all(|s| s.placement == StagePlacement::Primary),
        "the fixture is a single-device export",
    );
    let re: BundleManifest =
        serde_json::from_str(&serde_json::to_string(&m).expect("serializes")).expect("round-trips");
    assert_eq!(re, m);
}

/// Graph capture, overlap, spec, prefix caching, vision, and a nonzero
/// device-memory ask are all rejected: each names a token-spine feature
/// with no diffusion behavior behind it.
#[test]
fn incompatible_config_features_are_rejected() {
    let p = params();
    let base = diffusion_config(&p);
    let cases: Vec<(&str, Config)> = vec![
        (
            "overlap",
            Config {
                overlap_enabled: true,
                ..base.clone()
            },
        ),
        (
            "graph capture",
            Config {
                enable_graph_capture: true,
                ..base.clone()
            },
        ),
        (
            "speculative",
            Config {
                spec: crate::config::SpecDecodeConfig {
                    enabled: true,
                    ..Default::default()
                },
                ..base.clone()
            },
        ),
        (
            "prefix-cache",
            Config {
                enable_prefix_caching: true,
                ..base.clone()
            },
        ),
        (
            "vision",
            Config {
                vision_mef_path: "v.mef".into(),
                ..base.clone()
            },
        ),
        (
            "device_memory_utilization",
            Config {
                device_memory_utilization: 0.9,
                ..base.clone()
            },
        ),
        (
            "batch",
            Config {
                max_batch_size: 2,
                ..base
            },
        ),
    ];
    for (what, cfg) in cases {
        assert!(p.validate(&cfg).is_err(), "{what} must be rejected");
    }
}

#[test]
fn request_bounds_admit_and_reject() {
    let p = params();
    assert_eq!(p.check_request(512, 512, 28, 77), Ok(()));
    assert_eq!(
        p.check_request(1024, 512, 28, 77),
        Err(DiffusionRequestError::GeometryMismatch {
            requested_width: 1024,
            requested_height: 512,
            bundle_width: 512,
            bundle_height: 512,
        }),
    );
    assert_eq!(
        p.check_request(512, 512, 0, 77),
        Err(DiffusionRequestError::StepsOutOfBounds {
            num_denoise_steps: 0,
            min_steps: 1,
            max_steps: 50,
        }),
    );
    assert_eq!(
        p.check_request(512, 512, 51, 77),
        Err(DiffusionRequestError::StepsOutOfBounds {
            num_denoise_steps: 51,
            min_steps: 1,
            max_steps: 50,
        }),
    );
    assert_eq!(
        p.check_request(512, 512, 28, 513),
        Err(DiffusionRequestError::PromptTooLong {
            prompt_tokens: 513,
            max_prompt_tokens: 512,
            image_block_rows: 0,
        }),
    );
}

/// The MiniMax-H3 FL2VA manifest shared verbatim with the Python
/// exporter's tests; `HASH_*` are the exporter-written digests.
const H3_MANIFEST_JSON: &str = r#"{
  "schema_version": 2,
  "model_id": "minimax-h3-fl2va",
  "stages": [
    {
      "name": "h3_vision_encoder",
      "placement": "primary",
      "mef": "h3_vision_encoder.mef",
      "mef_sha256": "HASH_VE",
      "weights": "h3_vision_encoder.weights.safetensors",
      "inputs": [
        {"name": "pixel_values", "kind": "pixel_values", "dtype": "float32", "shape": [-1, 1536], "host": false},
        {"name": "pos_weights", "kind": "vision_pos_weights", "dtype": "float32", "shape": [4, -1, 1], "host": false},
        {"name": "pos_indices", "kind": "vision_pos_indices", "dtype": "int64", "shape": [4, -1], "host": false},
        {"name": "rot_pos_ids", "kind": "vision_rot_pos_ids", "dtype": "int32", "shape": [-1, 2], "host": false},
        {"name": "max_grid_size", "kind": "vision_max_grid_size", "dtype": "int32", "shape": [], "host": true},
        {"name": "grid_thw", "kind": "image_grid_thw", "dtype": "int64", "shape": [-1, 3], "host": false},
        {"name": "cu_seqlens", "kind": "vision_cu_seqlens", "dtype": "uint32", "shape": [-1], "host": false},
        {"name": "max_seqlen", "kind": "vision_max_seqlen", "dtype": "uint32", "shape": [1], "host": true}
      ],
      "outputs": ["output0", "output1", "output2", "output3"]
    },
    {
      "name": "h3_text_encoder",
      "placement": "primary",
      "inputs": [
        {"name": "token_ids", "kind": "token_ids", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "attention_bias", "kind": "attention_mask", "dtype": "float32", "shape": [1, 1, -1, -1], "host": false},
        {"name": "position_ids", "kind": "mrope_position_ids", "dtype": "int64", "shape": [3, -1], "host": true},
        {"name": "image_embeds", "kind": "image_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output0"}},
        {"name": "image_token_indices", "kind": "image_token_index", "dtype": "int32", "shape": [-1], "host": false},
        {"name": "deepstack_embeds_0", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output1"}},
        {"name": "deepstack_embeds_1", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output2"}},
        {"name": "deepstack_embeds_2", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output3"}}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "h3_keyframe_vae_encoder",
      "placement": "primary",
      "inputs": [
        {"name": "image", "kind": "keyframe_image", "dtype": "uint8", "shape": [768, 1344, 3], "host": false},
        {"name": "eps", "kind": "keyframe_eps", "dtype": "float32", "shape": [24, 48, 84], "host": false}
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
        {"name": "latents", "kind": "video_latents", "dtype": "float32", "shape": [1, 24, 7, -1, -1], "host": false},
        {"name": "tile_rows", "kind": "vae_tile_rows", "dtype": "int64", "shape": [-1, -1], "host": false},
        {"name": "tile_cols", "kind": "vae_tile_cols", "dtype": "int64", "shape": [-1, -1], "host": false},
        {"name": "rope_cos", "kind": "vae_rope_cos", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "rope_sin", "kind": "vae_rope_sin", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "row_c", "kind": "vae_row_c", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "row_u", "kind": "vae_row_u", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "col_c", "kind": "vae_col_c", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "col_l", "kind": "vae_col_l", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "wy", "kind": "vae_wy", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "wx", "kind": "vae_wx", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "prev_tail", "kind": "vae_prev_tail", "dtype": "float32", "shape": [1, 3, 5, -1, -1], "host": false},
        {"name": "temporal_ramp", "kind": "vae_temporal_ramp", "dtype": "float32", "shape": [5], "host": false}
      ],
      "outputs": ["output0", "output1", "output2"],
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

fn h3_manifest_json() -> String {
    let zeros = "0".repeat(64);
    H3_MANIFEST_JSON
        .replace("HASH_VE", &zeros)
        .replace("HASH_DC", &zeros)
        .replace("HASH_DP", &zeros)
        .replace("HASH_VAE", &zeros)
}

/// The H3 golden manifest with the vision stage's artifact on disk and its
/// hash bound, the rest zeroed: `load` binds artifacts in manifest order,
/// so a bundle that only exercises a later stage still needs the first
/// one's file.
fn h3_manifest_json_with_vision(dir: &Path) -> String {
    let path = dir.join("h3_vision_encoder.mef");
    std::fs::write(&path, "h3_vision_encoder.mef bytes").expect("write fake mef");
    let digest = crate::mef_hash::mef_sha256(path.to_str().expect("UTF-8")).expect("hash fake mef");
    let zeros = "0".repeat(64);
    H3_MANIFEST_JSON
        .replace("HASH_VE", &digest)
        .replace("HASH_DC", &zeros)
        .replace("HASH_DP", &zeros)
        .replace("HASH_VAE", &zeros)
}

fn h3_params() -> DiffusionParams {
    let mut manifest: BundleManifest =
        serde_json::from_str(&h3_manifest_json()).expect("H3 golden parses");
    manifest.devices.api = BundleDeviceApi::host();
    DiffusionParams {
        bundle_dir: PathBuf::from("/bundles/h3"),
        manifest,
    }
}

fn h3_err(edit: impl FnOnce(&mut BundleManifest)) -> String {
    let mut p = h3_params();
    edit(&mut p.manifest);
    p.validate(&diffusion_config(&p))
        .expect_err("the edit must be rejected")
}

fn v1_err(edit: impl FnOnce(&mut BundleManifest)) -> String {
    let mut p = params();
    edit(&mut p.manifest);
    p.validate(&diffusion_config(&p))
        .expect_err("the edit must be rejected")
}

fn input<'m>(m: &'m mut BundleManifest, stage: &str, name: &str) -> &'m mut StageInput {
    m.stages
        .iter_mut()
        .find(|s| s.name == stage)
        .expect("stage exists")
        .inputs
        .iter_mut()
        .find(|i| i.name == name)
        .expect("input exists")
}

fn stage<'m>(m: &'m mut BundleManifest, name: &str) -> &'m mut StageManifest {
    m.stages
        .iter_mut()
        .find(|s| s.name == name)
        .expect("stage exists")
}

fn av(m: &mut BundleManifest) -> &mut AudioVideoGeometry {
    m.geometry.audio_video.as_mut().expect("H3 fixture")
}

fn output_ref(stage: &str, output: &str) -> OutputRef {
    OutputRef {
        stage: stage.to_string(),
        output: output.to_string(),
    }
}

fn assert_err_contains(err: &str, needle: &str) {
    assert!(err.contains(needle), "{needle:?} not in {err:?}");
}

#[test]
fn golden_v2_manifest_round_trips() {
    let m: BundleManifest = serde_json::from_str(&h3_manifest_json()).expect("H3 golden parses");
    assert_eq!(m.schema_version, BUNDLE_SCHEMA_V2);
    let names: Vec<&str> = m.stages.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "h3_vision_encoder",
            "h3_text_encoder",
            "h3_keyframe_vae_encoder",
            "denoise_compute",
            "denoise_predict",
            "vae_decode",
            "audio_vae_decode",
        ],
    );
    let placeholders: Vec<bool> = m.stages.iter().map(StageManifest::is_placeholder).collect();
    assert_eq!(placeholders, [false, true, true, false, false, false, true]);
    assert_eq!(m.stages[2].mef.as_deref(), None, "the keyframe encoder");
    assert_eq!(m.stages[3].mef.as_deref(), Some("denoise_compute.mef"));
    assert_eq!(m.stages[0].inputs.len(), 8);
    assert_eq!(m.stages[0].inputs[0].kind, StageInputKind::PixelValues);
    assert_eq!(m.stages[0].inputs[2].kind, StageInputKind::VisionPosIndices);
    assert!(m.stages[0].inputs[4].host, "max_grid_size is host-resident");
    assert_eq!(m.stages[0].inputs[7].kind, StageInputKind::VisionMaxSeqlen);
    assert!(m.stages[0].inputs[7].host, "max_seqlen is host-resident");
    assert_eq!(
        m.stages[0].outputs,
        ["output0", "output1", "output2", "output3"]
    );
    assert_eq!(m.stages[1].inputs.len(), 8);
    assert_eq!(m.stages[1].inputs[2].kind, StageInputKind::MropePositionIds);
    assert!(
        m.stages[1].inputs[2].host,
        "MRoPE positions are host-resident"
    );
    assert_eq!(m.stages[1].inputs[3].kind, StageInputKind::ImageEmbeds);
    assert_eq!(
        m.stages[1].inputs[3].source,
        Some(output_ref("h3_vision_encoder", "output0")),
    );
    assert_eq!(m.stages[1].inputs[4].kind, StageInputKind::ImageTokenIndex);
    assert_eq!(m.stages[1].inputs[4].source, None);
    assert_eq!(m.stages[1].inputs[7].kind, StageInputKind::DeepstackEmbeds);
    assert_eq!(
        m.stages[1].inputs[7].source,
        Some(output_ref("h3_vision_encoder", "output3")),
    );
    assert_eq!(m.stages[2].inputs[0].kind, StageInputKind::KeyframeImage);
    assert_eq!(m.stages[2].inputs[1].kind, StageInputKind::KeyframeEps);
    assert_eq!(m.stages[3].inputs[0].kind, StageInputKind::VideoImgRows);
    assert_eq!(m.stages[3].inputs[6].kind, StageInputKind::AdalnIndex);
    assert_eq!(m.stages[3].inputs[9].kind, StageInputKind::CuSeqlens);
    assert!(m.stages[3].inputs[10].host, "max_seq_len is host-resident");
    assert_eq!(m.stages[4].inputs[3].kind, StageInputKind::PrevOutput);
    assert_eq!(
        m.stages[4].inputs[3].source,
        Some(output_ref("denoise_compute", "output1"))
    );
    assert_eq!(m.stages[5].inputs[1].kind, StageInputKind::VaeTileRows);
    assert_eq!(m.stages[5].inputs[3].kind, StageInputKind::VaeRopeCos);
    assert_eq!(m.stages[5].inputs[11].kind, StageInputKind::VaePrevTail);
    assert_eq!(m.geometry.latent_shape, None);
    let av = m.geometry.audio_video.as_ref().expect("audio_video");
    assert_eq!(av.video.latent_shape, [24, -1, 48, 84]);
    assert_eq!(av.audio.state_shape, [-1, 32]);
    assert_eq!(
        av.audio.next_state,
        output_ref("denoise_predict", "output1")
    );
    let out = m.output.as_ref().expect("output");
    assert_eq!(out.container, ContainerFormat::Mp4);
    assert_eq!(out.video.format, VideoFrameFormat::F32UnitBcthw);
    assert_eq!(out.audio.format, AudioSampleFormat::F32Planar);
    assert_eq!(out.audio.source, output_ref("audio_vae_decode", "output0"));
    let re: BundleManifest =
        serde_json::from_str(&serde_json::to_string(&m).expect("serializes")).expect("round-trips");
    assert_eq!(re, m);
}

#[test]
fn v1_manifest_serializes_without_v2_keys() {
    let m: BundleManifest = serde_json::from_str(&manifest_json()).expect("parses");
    let json = serde_json::to_string(&m).expect("serializes");
    for absent in [
        "\"source\"",
        "\"audio_video\"",
        "\"output\"",
        "\"shift_streams\"",
        "\"output_streams\"",
    ] {
        assert!(!json.contains(absent), "{absent} in {json}");
    }
    for present in [
        "\"latent_shape\"",
        "\"mef\"",
        "\"mef_sha256\"",
        "\"weights\"",
    ] {
        assert!(json.contains(present), "{present} missing from {json}");
    }
}

#[test]
fn unknown_v2_field_is_rejected() {
    for (from, to) in [
        (
            "\"video\": {\"dtype\"",
            "\"video\": {\"novel\": 1, \"dtype\"",
        ),
        (
            "\"audio\": {\"source\"",
            "\"audio\": {\"novel\": 1, \"source\"",
        ),
        (
            "\"source\": {\"stage\"",
            "\"source\": {\"novel\": 1, \"stage\"",
        ),
    ] {
        let json = h3_manifest_json();
        assert!(json.contains(from), "{from} not in the golden");
        let json = json.replacen(from, to, 1);
        assert!(
            serde_json::from_str::<BundleManifest>(&json).is_err(),
            "{to} must fail parse",
        );
    }
}

#[test]
fn v2_validates_realised_schedules_over_every_admitted_step_count() {
    for (shift, valid) in [
        (1e-8, false),
        (1.6e5, false),
        (1e6, false),
        (1e39, false),
        (2.07, true),
        (3.0, true),
        (12.0, true),
    ] {
        for name in ["video", "audio"] {
            let mut p = h3_params();
            let streams = p.manifest.schedule.shift_streams.as_mut().unwrap();
            streams.iter_mut().find(|s| s.name == name).unwrap().shift = shift;
            assert_eq!(
                p.validate(&diffusion_config(&p)).is_ok(),
                valid,
                "{name}: {shift}"
            );
            for steps in p.manifest.schedule.min_steps..=p.manifest.schedule.max_steps {
                let sigmas = crate::diffusion_schedule::shifted_rectified_flow_sigmas(shift, steps);
                assert_eq!(sigmas.len(), steps as usize + 1);
                if valid {
                    assert!(is_valid_rectified_flow_grid(&sigmas, steps));
                }
            }
        }
    }
}

#[test]
fn valid_v2_bundle_and_config_pass() {
    let p = h3_params();
    assert_eq!(p.validate(&diffusion_config(&p)), Ok(()));
}

#[test]
fn v2_requires_a_consistent_host_plan() {
    type Edit = fn(&mut VaeHostPlan);
    assert_err_contains(&h3_err(|m| m.host_plan = None), "requires host_plan");
    let cases: [(&str, Edit); 7] = [
        ("thetas", |v| v.rope_theta = 0.0),
        ("strides", |v| v.temporal_stride = 0),
        ("tile_px", |v| v.tile_overlap_min_px = v.tile_px),
        ("rope_dim", |v| v.rope_dim = 50),
        ("not a multiple", |v| v.spatial_stride = 7),
        ("token_drop", |v| {
            v.token_drop = v.clip_frames.div_ceil(v.temporal_stride);
        }),
        ("suffix_tokens", |v| v.suffix_tokens = 0),
    ];
    for (needle, edit) in cases {
        let err = h3_err(|m| edit(&mut m.host_plan.as_mut().expect("H3 fixture").vae));
        assert!(err.contains("host_plan"), "{needle}: {err}");
    }
}

/// The released FL2VA checkpoint's presentation and preprocessing, as the
/// exporter writes them (gen-mef's `H3_IMAGE_PRESENTATION` and
/// `H3_IMAGE_PREPROCESS`).
const H3_IMAGE_PRESENTATION: &str = r#""image_presentation": {
    "block_start_id": 151652,
    "pad_id": 151655,
    "block_end_id": 151653,
    "labels": [[21604, 3826, 220, 16, 26818, 220], [21604, 3826, 220, 17, 26818, 220]],
    "pads_per_image": 1008
  },
  "image_preprocess": {
    "profile": "minimax_h3",
    "patch_size": 16,
    "merge_size": 2,
    "temporal_patch_size": 2,
    "min_pixels": 65536,
    "max_pixels": 16777216,
    "num_position_embeddings": 2304,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "rescale_factor": 0.00392156862745098
  },
  "encoding""#;

fn h3_params_with_presentation() -> DiffusionParams {
    let json = h3_manifest_json().replacen(r#""encoding""#, H3_IMAGE_PRESENTATION, 1);
    let mut manifest: BundleManifest =
        serde_json::from_str(&json).expect("H3 golden with a presentation parses");
    manifest.devices.api = BundleDeviceApi::host();
    DiffusionParams {
        bundle_dir: PathBuf::from("/bundles/h3"),
        manifest,
    }
}

#[test]
fn image_presentation_is_parsed_when_present_and_optional() {
    let p = h3_params_with_presentation();
    assert_eq!(
        p.manifest.image_presentation,
        Some(ImagePresentation {
            block_start_id: 151_652,
            pad_id: 151_655,
            block_end_id: 151_653,
            labels: vec![
                vec![21604, 3826, 220, 16, 26818, 220],
                vec![21604, 3826, 220, 17, 26818, 220],
            ],
            pads_per_image: 1008,
        })
    );
    assert_eq!(p.validate(&diffusion_config(&p)), Ok(()));
    let without = h3_params();
    assert_eq!(without.manifest.image_presentation, None);
    assert_eq!(without.validate(&diffusion_config(&without)), Ok(()));
}

#[test]
fn image_preprocess_is_parsed_with_the_presentation() {
    let p = h3_params_with_presentation();
    assert_eq!(
        p.manifest.image_preprocess,
        Some(ImagePreprocess {
            profile: "minimax_h3".to_string(),
            patch_size: 16,
            merge_size: 2,
            temporal_patch_size: 2,
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            num_position_embeddings: 2304,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            rescale_factor: 1.0 / 255.0,
        })
    );
    assert_eq!(h3_params().manifest.image_preprocess, None);
}

#[test]
fn image_preprocess_unknown_fields_are_rejected() {
    let json = h3_manifest_json().replacen(
        r#""encoding""#,
        &H3_IMAGE_PRESENTATION.replacen(
            r#""rescale_factor""#,
            r#""do_normalize": true, "rescale_factor""#,
            1,
        ),
        1,
    );
    let err = serde_json::from_str::<BundleManifest>(&json)
        .expect_err("an unknown preprocess field must refuse");
    assert_err_contains(&err.to_string(), "do_normalize");
}

#[test]
fn image_presentation_and_image_preprocess_come_together() {
    let mut p = h3_params_with_presentation();
    p.manifest.image_preprocess = None;
    let err = p
        .validate(&diffusion_config(&p))
        .expect_err("presentation alone");
    assert_err_contains(&err, "image_presentation requires image_preprocess");
    let mut p = h3_params_with_presentation();
    p.manifest.image_presentation = None;
    let err = p
        .validate(&diffusion_config(&p))
        .expect_err("preprocess alone");
    assert_err_contains(&err, "image_preprocess requires image_presentation");
}

#[test]
fn image_preprocess_is_validated() {
    type Edit = fn(&mut ImagePreprocess);
    let cases: [(&str, Edit); 10] = [
        ("profile must not be empty", |p| p.profile.clear()),
        ("patch_size must be > 0", |p| p.patch_size = 0),
        ("merge_size must be > 0", |p| p.merge_size = 0),
        ("temporal_patch_size must be > 0", |p| {
            p.temporal_patch_size = 0;
        }),
        ("num_position_embeddings must be > 0", |p| {
            p.num_position_embeddings = 0;
        }),
        ("min_pixels <= max_pixels", |p| {
            p.min_pixels = p.max_pixels + 1;
        }),
        ("image_mean", |p| p.image_mean[1] = f32::NAN),
        ("image_std", |p| p.image_std[2] = 0.0),
        ("rescale_factor", |p| p.rescale_factor = 0.0),
        ("not a multiple of image_preprocess's merged patch", |p| {
            p.patch_size = 7;
        }),
    ];
    for (needle, edit) in cases {
        let mut p = h3_params_with_presentation();
        edit(p.manifest.image_preprocess.as_mut().expect("H3 preprocess"));
        let err = p
            .validate(&diffusion_config(&p))
            .expect_err("the edit must be rejected");
        assert!(err.contains(needle), "{needle}: {err}");
    }
}

/// The presentation's placeholder count must be the canvas's merged patch
/// grid under the preprocessing's geometry.
#[test]
fn image_preprocess_geometry_must_match_pads_per_image() {
    let mut p = h3_params_with_presentation();
    p.manifest
        .image_preprocess
        .as_mut()
        .expect("H3 preprocess")
        .merge_size = 4;
    let err = p.validate(&diffusion_config(&p)).expect_err("252 != 1008");
    assert_err_contains(
        &err,
        "image_presentation.pads_per_image 1008 is not the 252 merged patches",
    );
}

#[test]
fn image_presentation_unknown_fields_are_rejected() {
    let json = h3_manifest_json().replacen(
        r#""encoding""#,
        &H3_IMAGE_PRESENTATION.replacen(r#""pads_per_image""#, r#""grid": 1, "pads_per_image""#, 1),
        1,
    );
    let err = serde_json::from_str::<BundleManifest>(&json)
        .expect_err("an unknown presentation field must refuse");
    assert_err_contains(&err.to_string(), "grid");
}

#[test]
fn image_presentation_is_validated() {
    type Edit = fn(&mut ImagePresentation);
    let cases: [(&str, Edit); 7] = [
        ("below vocab_size", |p| p.pad_id = 151_936),
        ("below vocab_size", |p| p.block_start_id = -1),
        ("distinct", |p| p.block_end_id = p.block_start_id),
        ("pads_per_image", |p| p.pads_per_image = 0),
        ("labels", |p| p.labels.clear()),
        ("labels", |p| p.labels.push(Vec::new())),
        ("max_prompt_tokens", |p| p.pads_per_image = 2040),
    ];
    for (needle, edit) in cases {
        let mut p = h3_params_with_presentation();
        edit(
            p.manifest
                .image_presentation
                .as_mut()
                .expect("H3 presentation"),
        );
        let err = p
            .validate(&diffusion_config(&p))
            .expect_err("the edit must be rejected");
        assert!(err.contains(needle), "{needle}: {err}");
    }
}

#[test]
fn image_presentation_labels_must_not_hold_block_ids() {
    type Edit = fn(&mut ImagePresentation);
    let cases: [(i64, Edit); 3] = [
        (151_652, |p| p.labels[0][2] = p.block_start_id),
        (151_655, |p| p.labels[1].push(p.pad_id)),
        (151_653, |p| p.labels[1][0] = p.block_end_id),
    ];
    for (id, edit) in cases {
        let mut p = h3_params_with_presentation();
        edit(
            p.manifest
                .image_presentation
                .as_mut()
                .expect("H3 presentation"),
        );
        let err = p
            .validate(&diffusion_config(&p))
            .expect_err("a block id inside a label must be rejected");
        assert!(err.contains(&format!("holds {id}")), "{id}: {err}");
        assert!(err.contains("labels must not contain them"), "{err}");
    }
}

#[test]
fn v2_only_fields_are_rejected_under_v1() {
    type Edit = Box<dyn FnOnce(&mut BundleManifest)>;
    let h3 = h3_params().manifest;
    let cases: Vec<(&str, Edit)> = vec![
        (
            "audio_video",
            Box::new({
                let av = h3.geometry.audio_video.clone();
                move |m| m.geometry.audio_video = av
            }),
        ),
        (
            "output",
            Box::new({
                let out = h3.output.clone();
                move |m| m.output = out
            }),
        ),
        (
            "shift_streams",
            Box::new({
                let streams = h3.schedule.shift_streams.clone();
                move |m| m.schedule.shift_streams = streams
            }),
        ),
        (
            "host_plan",
            Box::new({
                let plan = h3.host_plan.clone();
                move |m| m.host_plan = plan
            }),
        ),
        (
            "image_presentation",
            Box::new({
                let presentation = h3_params_with_presentation().manifest.image_presentation;
                move |m| m.image_presentation = presentation
            }),
        ),
        (
            "image_preprocess",
            Box::new({
                let preprocess = h3_params_with_presentation().manifest.image_preprocess;
                move |m| m.image_preprocess = preprocess
            }),
        ),
        (
            "source",
            Box::new(|m| {
                input(m, "vae_decode", "latents").source =
                    Some(output_ref("text_encoder", "text_embeds"));
            }),
        ),
        (
            "video_latents",
            Box::new(|m| input(m, "vae_decode", "latents").kind = StageInputKind::VideoLatents),
        ),
        ("no artifact", Box::new(|m| m.stages[0].mef = None)),
    ];
    for (what, edit) in cases {
        let err = v1_err(edit);
        assert!(err.contains("requires schema_version 2"), "{what}: {err}");
    }
    let err = v1_err(|m| m.stages[0].inputs[0].shape[0] = -1);
    assert_err_contains(&err, "must be non-negative");
}

#[test]
fn v1_only_fields_are_rejected_under_v2() {
    let err = h3_err(|m| m.geometry.latent_shape = Some(vec![1, 4, 8]));
    assert_err_contains(&err, "not allowed under schema_version 2");
    for (stage, name, kind) in [
        ("denoise_compute", "video_rows", StageInputKind::Latents),
        (
            "denoise_predict",
            "timestep_video",
            StageInputKind::Timestep,
        ),
        ("denoise_predict", "sigma_ratio_video", StageInputKind::Dt),
    ] {
        let err = h3_err(|m| input(m, stage, name).kind = kind);
        assert_err_contains(&err, "not allowed under schema_version 2");
    }
    let err = h3_err(|m| input(m, "denoise_predict", "pred_video").source = None);
    assert_err_contains(&err, "prev_output without source is not allowed");
}

fn temp_bundle_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "diffusion-v2-{tag}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp bundle dir");
    dir
}

#[test]
fn partial_artifact_is_rejected() {
    let err = h3_err(|m| stage(m, "denoise_compute").weights = None);
    assert_err_contains(&err, "stage 'denoise_compute' declares a partial artifact");

    let dir = temp_bundle_dir("partial");
    let json = h3_manifest_json_with_vision(&dir).replacen(
        "\"weights\": \"denoise_compute.weights.safetensors\",",
        "",
        1,
    );
    std::fs::write(dir.join("bundle.json"), json).expect("write manifest");
    let err = DiffusionParams::load(&dir).expect_err("partial artifact must refuse");
    assert_err_contains(&err, "declares a partial artifact");
    std::fs::remove_dir_all(&dir).expect("remove temp bundle dir");
}

#[test]
fn load_skips_placeholder_stages_and_binds_the_rest() {
    let dir = temp_bundle_dir("load");
    let mut json = H3_MANIFEST_JSON.to_string();
    for (mef, hash) in [
        ("h3_vision_encoder.mef", "HASH_VE"),
        ("denoise_compute.mef", "HASH_DC"),
        ("denoise_predict.mef", "HASH_DP"),
        ("vae_decode.mef", "HASH_VAE"),
    ] {
        let path = dir.join(mef);
        std::fs::write(&path, format!("{mef} bytes")).expect("write fake mef");
        let digest =
            crate::mef_hash::mef_sha256(path.to_str().expect("UTF-8")).expect("hash fake mef");
        json = json.replace(hash, &digest);
    }
    std::fs::write(dir.join("bundle.json"), &json).expect("write manifest");
    let p = DiffusionParams::load(&dir).expect("placeholders carry no files to bind");
    assert_eq!(p.manifest.stages.len(), 7);

    std::fs::write(dir.join("vae_decode.mef"), b"another export").expect("rewrite mef");
    let err = DiffusionParams::load(&dir).expect_err("mismatched hash must refuse");
    assert_err_contains(&err, "different export");
    std::fs::remove_dir_all(&dir).expect("remove temp bundle dir");
}

/// The exporter compiles the text encoder, so its stage carries an
/// artifact and the four encoder-only kinds Python writes.
#[test]
fn compiled_text_encoder_stage_parses_and_validates() {
    let mut p = h3_params();
    let kinds: Vec<StageInputKind> = p.manifest.stages[1].inputs.iter().map(|i| i.kind).collect();
    assert_eq!(
        kinds,
        [
            StageInputKind::TokenIds,
            StageInputKind::AttentionMask,
            StageInputKind::MropePositionIds,
            StageInputKind::ImageEmbeds,
            StageInputKind::ImageTokenIndex,
            StageInputKind::DeepstackEmbeds,
            StageInputKind::DeepstackEmbeds,
            StageInputKind::DeepstackEmbeds,
        ],
    );
    let encoder = &mut p.manifest.stages[1];
    encoder.mef = Some("h3_text_encoder.mef".to_string());
    encoder.mef_sha256 = Some("0".repeat(64));
    encoder.weights = Some("h3_text_encoder.weights.safetensors".to_string());
    p.validate(&diffusion_config(&p))
        .expect("a compiled encoder stage validates");
}

/// Dry-loads a real exported bundle: the nearest boot path short of the
/// executor, which refuses schema v2 until v2 serving lands.
#[test]
#[ignore = "needs an exported H3 bundle in H3_BUNDLE_DIR"]
fn h3_bundle_dry_load() {
    let dir = PathBuf::from(std::env::var("H3_BUNDLE_DIR").expect("set H3_BUNDLE_DIR"));
    let p = DiffusionParams::load(&dir).unwrap_or_else(|e| panic!("load: {e}"));
    assert_eq!(p.manifest.schema_version, BUNDLE_SCHEMA_V2);
    p.validate(&diffusion_config(&p))
        .unwrap_or_else(|e| panic!("validate: {e}"));
    let mut bound = 0;
    for stage in &p.manifest.stages {
        let Some((mef, sha, weights)) = stage.artifact().expect("whole artifact") else {
            eprintln!("{}: placeholder", stage.name);
            continue;
        };
        let mef_path = dir.join(mef);
        assert!(
            mef_path.is_file(),
            "stage '{}' MEF {mef} missing",
            stage.name
        );
        assert!(
            dir.join(weights).is_file(),
            "stage '{}' weights {weights} missing",
            stage.name
        );
        let actual =
            crate::mef_hash::mef_sha256(mef_path.to_str().expect("UTF-8")).expect("hash mef");
        assert_eq!(actual, sha, "stage '{}' MEF hash", stage.name);
        eprintln!(
            "{}: {mef} sha256 {actual}, {} inputs",
            stage.name,
            stage.inputs.len()
        );
        bound += 1;
    }
    assert!(bound > 0, "the bundle binds no compiled stage");
}

#[test]
fn v2_escaping_artifact_paths_are_rejected_at_load() {
    let dir = temp_bundle_dir("escape");
    let json =
        h3_manifest_json_with_vision(&dir).replacen("\"denoise_compute.mef\"", "\"../x.mef\"", 1);
    std::fs::write(dir.join("bundle.json"), json).expect("write manifest");
    let err = DiffusionParams::load(&dir).expect_err("escape must refuse");
    assert_err_contains(&err, "relative path");
    std::fs::remove_dir_all(&dir).expect("remove temp bundle dir");
}

#[test]
fn unresolved_output_references_are_rejected() {
    let src = |m: &mut BundleManifest, r: OutputRef| {
        input(m, "denoise_predict", "pred_video").source = Some(r);
    };
    let err = h3_err(|m| src(m, output_ref("missing", "output0")));
    assert_err_contains(&err, "unknown stage 'missing'");
    let err = h3_err(|m| src(m, output_ref("denoise_compute", "output9")));
    assert_err_contains(&err, "does not declare");
    let err = h3_err(|m| {
        let mut later = m.stages[4].inputs[2].clone();
        later.name = "later".to_string();
        later.source = Some(output_ref("denoise_predict", "output0"));
        m.stages[3].inputs.push(later);
    });
    assert_err_contains(&err, "earlier Step stage in manifest order");
    let err = h3_err(|m| src(m, output_ref("vae_decode", "output0")));
    assert_err_contains(&err, "earlier Step stage in manifest order");
    let err = h3_err(|m| av(m).video.next_state = output_ref("vae_decode", "output0"));
    assert_err_contains(&err, "next_state must name a step stage output");
    let err = h3_err(|m| {
        m.output.as_mut().expect("output").video.source = output_ref("denoise_predict", "output0");
    });
    assert_err_contains(&err, "must name a final stage output");
}

#[test]
fn stream_shapes_must_match_their_consumers() {
    let err = h3_err(|m| input(m, "denoise_compute", "video_rows").shape = vec![-1, 95]);
    assert_err_contains(&err, "does not fit the video stream");
    let err = h3_err(|m| input(m, "denoise_compute", "video_rows").dtype = "bfloat16".into());
    assert_err_contains(&err, "disagrees with the video stream");
    let err = h3_err(|m| input(m, "vae_decode", "latents").shape = vec![1, 24, -1, -1]);
    assert_err_contains(&err, "does not fit the video stream");
    let err = h3_err(|m| {
        input(m, "audio_vae_decode", "latents").kind = StageInputKind::Guidance;
    });
    assert_err_contains(&err, "exactly one final consumer");
}

/// The `DiT`'s image rows are step-stage video rows: the state's width
/// and dtype, never a decode input.
#[test]
fn image_rows_are_step_video_rows() {
    assert_eq!(
        h3_params().manifest.stages[4].inputs[0].kind,
        StageInputKind::VideoLatents,
    );
    let err = h3_err(|m| input(m, "vae_decode", "latents").kind = StageInputKind::VideoImgRows);
    assert_err_contains(&err, "is not allowed in a Final stage");
}

#[test]
fn video_channel_overflow_is_a_validation_error() {
    let err = h3_err(|m| av(m).video.latent_shape[0] = 1_i64 << 62);
    assert_err_contains(&err, "audio_video.video.latent_shape");
    assert_err_contains(&err, "overflow");
}

#[test]
fn stream_references_require_explicit_output_identity() {
    let err = h3_err(|m| {
        let av = av(m);
        std::mem::swap(&mut av.video.next_state, &mut av.audio.next_state);
    });
    assert_err_contains(&err, "audio_video.video.next_state");
    let err = h3_err(|m| {
        let out = m.output.as_mut().unwrap();
        std::mem::swap(&mut out.video.source, &mut out.audio.source);
    });
    assert_err_contains(&err, "output.video.source");
    let err = h3_err(|m| stage(m, "denoise_predict").output_streams.clear());
    assert_err_contains(&err, "output_streams binding for video");
    let err = h3_err(|m| {
        stage(m, "denoise_predict")
            .output_streams
            .insert("missing".into(), AudioVideoStream::Video);
    });
    assert_err_contains(&err, "undeclared output");
    let err = v1_err(|m| {
        let stage = &mut m.stages[0];
        stage
            .output_streams
            .insert(stage.outputs[0].clone(), AudioVideoStream::Video);
    });
    assert_err_contains(&err, "output_streams requires schema_version 2");
}

#[test]
fn stream_geometry_must_match_the_canvas() {
    let err = h3_err(|m| av(m).video.latent_shape[2] = 47);
    assert_err_contains(&err, "video.latent_shape");
    let err = h3_err(|m| av(m).video.latent_shape = vec![24, -1, -1, 84]);
    assert_err_contains(&err, "video.latent_shape");
    let err = h3_err(|m| av(m).video.state_shape = vec![-1, 95]);
    assert_err_contains(&err, "video.state_shape");
    let err = h3_err(|m| {
        m.geometry.height = 784;
        av(m).video.latent_shape[2] = 49;
    });
    assert_err_contains(&err, "multiple of 32");
}

#[test]
fn dynamic_dims_are_rejected_on_const_inputs() {
    let err = h3_err(|m| {
        m.stages[5].inputs.push(StageInput {
            name: "carrier".to_string(),
            kind: StageInputKind::Const,
            dtype: "int64".to_string(),
            shape: vec![-1],
            host: true,
            source: None,
        });
    });
    assert_err_contains(&err, "no -1 on const inputs");
}

#[test]
fn phase_order_and_kind_legality_are_checked() {
    let err = h3_err(|m| m.stages.swap(1, 3));
    assert_err_contains(&err, "dispatch order");
    let err = h3_err(|m| {
        let mut second = m.stages[1].clone();
        second.name = "second_encoder".to_string();
        m.stages.insert(2, second);
    });
    assert_err_contains(&err, "exactly one prefill");
    let err = h3_err(|m| input(m, "denoise_compute", "rope_cos").kind = StageInputKind::VaeRopeCos);
    assert_err_contains(&err, "kind \"vae_rope_cos\" is not allowed in a Step stage");
    let err = h3_err(|m| {
        input(m, "denoise_compute", "row_source").kind = StageInputKind::ImageEmbeds;
    });
    assert_err_contains(&err, "kind \"image_embeds\" is not allowed in a Step stage");
}

/// The bounds have to be checked before the `f32` narrowing, or the two
/// sides disagree at the edge: Python refuses `1.00000001` for `aug > 1`,
/// while `f32` stores it as exactly `1.0`.
#[test]
fn host_plan_aug_is_checked_at_the_wires_precision() {
    let json = h3_manifest_json().replace(
        "\"imgvid_cond_noise_aug\": 0.999",
        "\"imgvid_cond_noise_aug\": 1.00000001",
    );
    let err = serde_json::from_str::<BundleManifest>(&json)
        .expect_err("1.00000001 must not narrow to a legal 1.0");
    assert_err_contains(&err.to_string(), "imgvid_cond_noise_aug");
    let json = h3_manifest_json().replace(
        "\"imgvid_cond_noise_aug\": 0.999",
        "\"imgvid_cond_noise_aug\": 1e-50",
    );
    let err = serde_json::from_str::<BundleManifest>(&json)
        .expect_err("conditioning weight must not underflow to zero");
    assert_err_contains(&err.to_string(), "after narrowing to f32");
    for aug in ["0.999", "1.0", "1e-9", "0.99999999"] {
        let json = h3_manifest_json().replace(
            "\"imgvid_cond_noise_aug\": 0.999",
            &format!("\"imgvid_cond_noise_aug\": {aug}"),
        );
        serde_json::from_str::<BundleManifest>(&json).expect("a legal aug parses");
    }
}

#[test]
fn host_plan_aug_bounds_are_checked() {
    for aug in [0.0, -0.001, 1.001, f32::NAN, f32::INFINITY] {
        let err = h3_err(|m| {
            m.host_plan
                .as_mut()
                .expect("H3 fixture")
                .imgvid_cond_noise_aug = aug;
        });
        assert_err_contains(&err, "imgvid_cond_noise_aug");
    }
    for aug in [0.999, 1.0, f32::MIN_POSITIVE] {
        let mut p = h3_params();
        p.manifest
            .host_plan
            .as_mut()
            .expect("H3 fixture")
            .imgvid_cond_noise_aug = aug;
        assert_eq!(p.validate(&diffusion_config(&p)), Ok(()), "aug {aug}");
    }
}

/// The image encoder's kinds are prefill kinds, so its stage is a
/// prefill stage without declaring token ids.
#[test]
fn vision_kinds_make_a_prefill_stage() {
    let p = h3_params();
    let phases: Vec<StagePhase> = p
        .manifest
        .stages
        .iter()
        .map(StageManifest::v2_phase)
        .collect();
    assert_eq!(
        phases,
        [
            StagePhase::Prefill,
            StagePhase::Prefill,
            StagePhase::Prefill,
            StagePhase::Step,
            StagePhase::Step,
            StagePhase::Final,
            StagePhase::Final,
        ],
    );
    for kind in [
        StageInputKind::PixelValues,
        StageInputKind::VisionPosWeights,
        StageInputKind::VisionPosIndices,
        StageInputKind::VisionRotPosIds,
        StageInputKind::VisionMaxGridSize,
        StageInputKind::ImageGridThw,
        StageInputKind::VisionCuSeqlens,
        StageInputKind::VisionMaxSeqlen,
    ] {
        assert!(kind.is_vision_prefill(), "{kind:?}");
        let stage = StageManifest {
            name: "only_vision".to_string(),
            placement: StagePlacement::Primary,
            mef: None,
            mef_sha256: None,
            weights: None,
            inputs: vec![StageInput {
                name: "x".to_string(),
                kind,
                dtype: "float32".to_string(),
                shape: vec![-1],
                host: false,
                source: None,
            }],
            outputs: vec!["output0".to_string()],
            external_weights: Vec::new(),
            output_streams: BTreeMap::new(),
        };
        assert_eq!(stage.v2_phase(), StagePhase::Prefill, "{kind:?}");
    }
    // The per-stage kinds are gated by phase: a step or decode stage may
    // not declare one. A manifest edit cannot show that any more, since
    // the vision kind makes the edited stage a second prefill and trips
    // the "at most one" rule first, so check the predicate directly.
    assert!(v2_kind_allowed_in(
        StageInputKind::PixelValues,
        StagePhase::Prefill
    ));
    assert!(!v2_kind_allowed_in(
        StageInputKind::PixelValues,
        StagePhase::Step
    ));
    assert!(!v2_kind_allowed_in(
        StageInputKind::ImageGridThw,
        StagePhase::Final
    ));
}

/// One text prefill, at most one image-encode prefill before it, and
/// every vision-row input sourced from it.
#[test]
fn the_vision_prefill_is_singular_and_precedes_the_text_encoder() {
    let err = h3_err(|m| {
        let mut second = m.stages[0].clone();
        second.name = "second_vision".to_string();
        m.stages.insert(1, second);
    });
    assert_err_contains(&err, "at most one is served");

    let err = h3_err(|m| m.stages.swap(0, 1));
    assert_err_contains(&err, "must be listed before the text-encode stage");

    let err = h3_err(|m| input(m, "h3_text_encoder", "image_embeds").source = None);
    assert_err_contains(&err, "every image row input names its output as source");
    let err = h3_err(|m| input(m, "h3_text_encoder", "deepstack_embeds_2").source = None);
    assert_err_contains(&err, "every image row input names its output as source");

    // Without an image-encode stage the rows are the zeros the executor
    // feeds, so a source pointing at a step stage is never the answer.
    let err = h3_err(|m| {
        input(m, "h3_text_encoder", "image_embeds").source =
            Some(output_ref("denoise_compute", "output0"));
    });
    assert_err_contains(&err, "earlier Prefill stage in manifest order");
    let err = h3_err(|m| {
        input(m, "h3_text_encoder", "image_token_indices").source =
            Some(output_ref("h3_vision_encoder", "output0"));
    });
    assert_err_contains(
        &err,
        "source is only allowed on prev_output, image_embeds and deepstack_embeds",
    );
    let err = h3_err(|m| {
        input(m, "h3_text_encoder", "image_embeds").source =
            Some(output_ref("h3_vision_encoder", "output9"));
    });
    assert_err_contains(&err, "does not declare");
}

/// The keyframe encoder's kinds are prefill kinds too, and their stage is
/// dispatched after the text encoder, once per keyframe.
#[test]
fn keyframe_kinds_make_a_prefill_after_the_text_encoder() {
    let p = h3_params();
    assert_eq!(
        p.manifest.stages[2].v2_phase(),
        StagePhase::Prefill,
        "the keyframe encoder sits between the text encoder and the steps"
    );
    for kind in [StageInputKind::KeyframeImage, StageInputKind::KeyframeEps] {
        assert!(kind.is_keyframe_prefill(), "{kind:?}");
        assert!(!kind.is_vision_prefill(), "{kind:?}");
        assert!(kind.is_v2_only(), "{kind:?}");
        assert!(v2_kind_allowed_in(kind, StagePhase::Prefill), "{kind:?}");
        assert!(!v2_kind_allowed_in(kind, StagePhase::Step), "{kind:?}");
        assert!(!v2_kind_allowed_in(kind, StagePhase::Final), "{kind:?}");
    }
}

/// One keyframe-encode prefill at most, listed after the text encoder.
#[test]
fn the_keyframe_prefill_is_singular_and_follows_the_text_encoder() {
    let err = h3_err(|m| {
        let mut second = m.stages[2].clone();
        second.name = "second_keyframe".to_string();
        m.stages.insert(3, second);
    });
    assert_err_contains(&err, "keyframe-encode (prefill) stages");

    let err = h3_err(|m| m.stages.swap(1, 2));
    assert_err_contains(&err, "must be listed after the text-encode stage");
}

#[test]
fn non_positive_or_inverted_duration_bounds_are_rejected() {
    for (min, max) in [(0.0, 15.0), (16.0, 15.0), (f64::NAN, 15.0)] {
        let err = h3_err(|m| {
            av(m).min_duration_s = min;
            av(m).max_duration_s = max;
        });
        assert_err_contains(&err, "duration bounds");
    }
}

#[test]
fn duration_bounds_admit_and_reject() {
    let p = h3_params();
    let av = p
        .manifest
        .geometry
        .audio_video
        .as_ref()
        .expect("H3 fixture");
    for s in [4.0, 15.0] {
        assert!(av.admits_duration(s), "{s}");
    }
    for s in [3.999, 15.001, f64::NAN, f64::INFINITY] {
        assert!(!av.admits_duration(s), "{s}");
    }
}

#[test]
fn output_contract_is_validated() {
    fn out(m: &mut BundleManifest) -> &mut AvOutput {
        m.output.as_mut().expect("output")
    }
    let err = h3_err(|m| out(m).video.fps = 0);
    assert_err_contains(&err, "output needs");
    let err = h3_err(|m| out(m).audio.sample_rate = 0);
    assert_err_contains(&err, "output needs");
    let err = h3_err(|m| out(m).audio.samples_per_latent = 799);
    assert_err_contains(&err, "output needs");
    let err = h3_err(|m| out(m).audio.source = output_ref("vae_decode", "output0"));
    assert_err_contains(&err, "must feed exactly one");
}

fn image(seed: u64) -> GeneratedImage {
    GeneratedImage {
        rgb8: vec![0u8; 12],
        width: 2,
        height: 2,
        seed,
    }
}

#[test]
fn av_request_on_v1_returns_a_typed_refusal() {
    assert_eq!(
        params().check_av_request(8.0, 4, &[1]),
        Err(DiffusionRequestError::NotAudioVideo)
    );
    let mut p = h3_params();
    p.manifest.geometry.audio_video = None;
    assert_eq!(
        p.check_av_request(8.0, 4, &[1]),
        Err(DiffusionRequestError::NotAudioVideo)
    );
}

#[test]
fn av_requests_check_duration_steps_prompt_and_vocab() {
    let p = h3_params();
    assert_eq!(p.check_av_request(8.0, 50, &[1, 2, 3]), Ok(()));
    assert!(matches!(
        p.check_av_request(3.9, 50, &[1]),
        Err(DiffusionRequestError::DurationOutOfBounds { .. })
    ));
    assert!(matches!(
        p.check_av_request(f64::NAN, 50, &[1]),
        Err(DiffusionRequestError::DurationOutOfBounds { .. })
    ));
    assert!(matches!(
        p.check_av_request(8.0, 51, &[1]),
        Err(DiffusionRequestError::StepsOutOfBounds { .. })
    ));
    assert_eq!(
        p.check_av_request(8.0, 50, &[]),
        Err(DiffusionRequestError::EmptyPrompt)
    );
    let serving = p.manifest.geometry.max_prompt_tokens;
    assert_eq!(serving, 4096);
    assert_eq!(p.request_bounds().max_prompt_tokens, serving);
    let mut config = diffusion_config(&p);
    config.max_seq_len = serving as usize + p.manifest.schedule.max_steps as usize + 1;
    assert_eq!(p.validate(&config), Ok(()));
    config.max_seq_len -= 1;
    assert_err_contains(&p.validate(&config).unwrap_err(), "max_seq_len");
    let cap = serving as usize;
    assert_eq!(p.check_av_request(8.0, 50, &vec![1; cap]), Ok(()));
    assert_eq!(
        p.check_av_request(8.0, 50, &vec![1; cap + 1]),
        Err(DiffusionRequestError::PromptTooLong {
            prompt_tokens: cap + 1,
            max_prompt_tokens: serving,
            image_block_rows: 0,
        })
    );
    assert_eq!(
        p.check_av_request(8.0, 50, &[1, 151_936]),
        Err(DiffusionRequestError::TokenOutOfVocab {
            token: 151_936,
            vocab_size: 151_936
        })
    );
}

#[test]
fn av_request_bounds_mirror_the_bundle() {
    let p = h3_params();
    let g = &p.manifest.geometry;
    let av = g.audio_video.as_ref().expect("H3 fixture");
    let s = &p.manifest.schedule;
    let b = p
        .audio_video_request_bounds()
        .expect("a schema v2 bundle has bounds");
    assert_eq!((b.width, b.height), (g.width, g.height));
    assert_eq!(b.default_steps, s.default_steps);
    assert_eq!((b.min_steps, b.max_steps), (s.min_steps, s.max_steps));
    assert_eq!(
        (b.min_duration_s, b.max_duration_s),
        (av.min_duration_s, av.max_duration_s)
    );
    // Both admission walls use the manifest's single prompt cap.
    assert_eq!(b.max_prompt_tokens, p.manifest.geometry.max_prompt_tokens);

    // A text-to-image bundle serves no clips and so carries no bounds.
    assert!(params().audio_video_request_bounds().is_none());
}

/// A bundle whose video decoder is still a placeholder serves audio only, so
/// it advertises no clip bounds: the surface this feeds asks for full clips,
/// and `Engine::submit_audio_video` refuses every one of them. Advertising
/// bounds anyway made `GetModelInfo` promise a capability whose every
/// request ends in `FeatureNotSupported`.
#[test]
fn a_placeholder_video_decode_serves_no_clip_bounds() {
    let mut p = h3_params();
    assert!(p.serves_full_video(), "the H3 fixture decodes its video");
    let stage = p
        .manifest
        .stages
        .iter_mut()
        .find(|s| s.name == "vae_decode")
        .expect("the H3 fixture has a video decode stage");
    stage.mef = None;
    stage.mef_sha256 = None;
    stage.weights = None;

    assert!(!p.serves_full_video());
    assert!(p.audio_video_request_bounds().is_none());
    // The audio half stays bounded: the engine's own wall still checks the
    // duration, the step count and the prompt cap against the bundle.
    assert!(p.check_av_request(4.0, 1, &[1, 2, 3]).is_ok());
}

#[test]
fn av_bounds_check_geometry_and_the_rest_separately() {
    let b = h3_params()
        .audio_video_request_bounds()
        .expect("a schema v2 bundle has bounds");
    assert_eq!(b.check_geometry(b.width, b.height), Ok(()));
    assert!(matches!(
        b.check_geometry(b.width + 8, b.height),
        Err(DiffusionRequestError::GeometryMismatch {
            requested_width,
            requested_height,
            bundle_width,
            bundle_height,
        }) if (requested_width, requested_height, bundle_width, bundle_height)
            == (b.width + 8, b.height, b.width, b.height)
    ));
    // The engine's wall has no client geometry to check, so the same
    // request passes it.
    assert!(!matches!(
        b.check_request(b.min_duration_s, b.max_steps, 1),
        Err(DiffusionRequestError::GeometryMismatch { .. })
    ));
}

#[test]
fn service_and_engine_av_walls_agree() {
    // The two admission walls share one impl; anything that drifts is a
    // request the service admits and the engine then refuses.
    let p = h3_params();
    let b = p
        .audio_video_request_bounds()
        .expect("a schema v2 bundle has bounds");
    let serving = b.max_prompt_tokens as usize;
    let cases = [
        (b.min_duration_s, b.min_steps, 1usize),
        (b.max_duration_s, b.max_steps, serving),
        (b.min_duration_s - 0.001, b.default_steps, 1),
        (b.max_duration_s + 0.001, b.default_steps, 1),
        (f64::NAN, b.default_steps, 1),
        (b.min_duration_s, 0, 1),
        (b.min_duration_s, b.max_steps + 1, 1),
        (b.min_duration_s, b.default_steps, 0),
        (b.min_duration_s, b.default_steps, serving + 1),
    ];
    for (duration_s, steps, tokens) in cases {
        let engine = p.check_av_request(duration_s, steps, &vec![1; tokens]);
        let service = b.check_request(duration_s, steps, tokens);
        // Compared by `Debug` because `DurationOutOfBounds` holds the
        // requested seconds and `NaN != NaN` under `PartialEq`.
        assert_eq!(
            format!("{engine:?}"),
            format!("{service:?}"),
            "{duration_s} {steps} {tokens}"
        );
    }
}

#[test]
fn store_take_removes_the_entry() {
    let store = DiffusionOutputStore::new(2);
    store.insert(RequestId(1), image(7));
    assert_eq!(store.take(RequestId(1)).map(|i| i.seed), Some(7));
    assert!(store.take(RequestId(1)).is_none(), "take removes");
    assert!(store.is_empty());
}

#[test]
fn store_remove_drops_without_returning() {
    let store = DiffusionOutputStore::new(2);
    store.insert(RequestId(1), image(7));
    store.remove(RequestId(1));
    assert!(store.take(RequestId(1)).is_none());
}

/// At capacity the oldest uncollected image is evicted — a client that
/// never collects must not wedge later requests.
#[test]
fn store_bound_evicts_oldest() {
    let store = DiffusionOutputStore::new(2);
    store.insert(RequestId(1), image(1));
    store.insert(RequestId(2), image(2));
    store.insert(RequestId(3), image(3));
    assert_eq!(store.len(), 2);
    assert!(store.take(RequestId(1)).is_none(), "oldest evicted");
    assert_eq!(store.take(RequestId(2)).map(|i| i.seed), Some(2));
    assert_eq!(store.take(RequestId(3)).map(|i| i.seed), Some(3));
}

/// Re-inserting for the same request replaces rather than double-counting
/// toward the bound.
#[test]
fn store_reinsert_replaces() {
    let store = DiffusionOutputStore::new(1);
    store.insert(RequestId(1), image(1));
    store.insert(RequestId(1), image(9));
    assert_eq!(store.len(), 1);
    assert_eq!(store.take(RequestId(1)).map(|i| i.seed), Some(9));
}
