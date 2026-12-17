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
use engine_pp::manifest::{PipelineManifest, StageArchitecture, digest_hex};
use serde_json::{Value, json};

fn fixture(cut: usize) -> Value {
    let attention: Vec<_> = (0..12)
        .map(|i| {
            if i % 6 == 5 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let boundary = json!([{"name":"hidden_states","dtype":"bfloat16","shape":[32,64],"layout":"contiguous","sharding":"replicated"}]);
    let mut stages = vec![];
    for (id, (start, end)) in [(0, cut), (cut, 12)].into_iter().enumerate() {
        stages.push(json!({"stage_id":id,"layer_start":start,"layer_end":end,"tp_width":1,
            "embedding":id==0,"head":id==1,"sampler":id==1,
            "mef":{"path":format!("stage-{id}.mef"),"sha256":digest_hex(b"mef")},
            "inputs":{"path":format!("stage-{id}.inputs.json"),"sha256":digest_hex(b"inputs")},
            "weights":{"path":format!("stage-{id}.safetensors"),"sha256":digest_hex(b"weights")},
            "weight_contract":{"path":format!("stage-{id}.weight-registry.json"),"sha256":digest_hex(b"contract")},
            "boundary_inputs":if id==0 { json!([]) } else {boundary.clone()},
            "boundary_outputs":if id==1 { json!([]) } else {boundary.clone()}}));
    }
    json!({"schema_version":2,"architecture":"gemma4","checkpoint_revision":"pinned",
        "config_sha256":digest_hex(b"config"),"checkpoint_config":{"path":"config.json","sha256":digest_hex(b"config")},
        "max_build":"build","num_layers":12,"hidden_size":64,"max_rows":2,"max_tokens":32,
        "max_context":128,"page_size":16,"attention_types":attention,"kv_dtype":"bfloat16","weight_dtype":"bfloat16","stages":stages})
}
fn validate(value: Value) -> Result<(), String> {
    serde_json::from_value::<PipelineManifest>(value)
        .map_err(|e| e.to_string())?
        .validate()
}

fn cache_layers(value: Value, stage_id: usize) -> Vec<(usize, usize, usize)> {
    serde_json::from_value::<PipelineManifest>(value)
        .unwrap()
        .stage_cache_layers(stage_id)
        .unwrap()
        .into_iter()
        .map(|layer| {
            (
                layer.global_layer_id,
                layer.cache_class,
                layer.local_layer_index,
            )
        })
        .collect()
}

#[test]
fn uneven_partition_keeps_global_pattern_offsets() {
    validate(fixture(6)).unwrap();
    validate(fixture(7)).unwrap();
    // Layer 11 is full attention; the rest of the stage is sliding.
    assert_eq!(
        cache_layers(fixture(7), 1),
        [(7, 0, 0), (8, 0, 1), (9, 0, 2), (10, 0, 3), (11, 1, 0)]
    );
}

#[test]
fn fp8_kv_is_accepted_but_the_boundary_stays_bf16() {
    let mut value = fixture(7);
    value["kv_dtype"] = json!("float8_e4m3fn");
    validate(value.clone()).unwrap();
    value["stages"][1]["boundary_inputs"][0]["dtype"] = json!("float8_e4m3fn");
    value["stages"][0]["boundary_outputs"][0]["dtype"] = json!("float8_e4m3fn");
    assert!(validate(value).is_err());
}

#[test]
fn rejects_gaps_roles_boundary_and_unknown_versions() {
    for (path, replacement) in [
        ("/schema_version", json!(1)),
        ("/stages/1/layer_start", json!(8)),
        ("/stages/0/head", json!(true)),
        ("/stages/1/boundary_inputs/0/dtype", json!("float32")),
        ("/stages/1/tp_width", json!(2)),
        ("/kv_dtype", json!("float8_e5m2")),
        ("/kv_dtype", json!("float32")),
        ("/checkpoint_revision", json!("")),
        ("/stages/0/weights/sha256", json!("invalid")),
    ] {
        let mut value = fixture(7);
        *value.pointer_mut(path).unwrap() = replacement;
        assert!(validate(value).is_err(), "mutation {path} should fail");
    }
}

#[test]
fn checkpoint_is_independent_of_stage_mapping() {
    let value = fixture(7);
    let manifest: PipelineManifest = serde_json::from_value(value).unwrap();
    manifest
        .validate_checkpoint(b"config", &manifest.attention_types)
        .unwrap();
    assert!(
        manifest
            .validate_checkpoint(b"other config", &manifest.attention_types)
            .is_err()
    );
    let mut pattern = manifest.attention_types.clone();
    pattern[0] = "full_attention".into();
    assert!(manifest.validate_checkpoint(b"config", &pattern).is_err());
}

#[test]
fn artifact_hash_mismatch_and_missing_sidecars_fail_load() {
    let root = std::env::temp_dir().join(format!("mach-pp-manifest-test-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let value = fixture(7);
    std::fs::write(
        root.join("pipeline.json"),
        serde_json::to_vec(&value).unwrap(),
    )
    .unwrap();
    std::fs::write(root.join("config.json"), b"config").unwrap();
    for id in 0..2 {
        for (suffix, bytes) in [
            ("mef", &b"mef"[..]),
            ("inputs.json", &b"inputs"[..]),
            ("safetensors", &b"weights"[..]),
            ("weight-registry.json", &b"contract"[..]),
        ] {
            std::fs::write(root.join(format!("stage-{id}.{suffix}")), bytes).unwrap();
        }
    }
    PipelineManifest::load(&root.join("pipeline.json")).unwrap();
    std::fs::write(root.join("stage-1.safetensors"), b"wrong weights").unwrap();
    assert!(PipelineManifest::load(&root.join("pipeline.json")).is_err());
    std::fs::write(root.join("stage-1.safetensors"), b"weights").unwrap();
    std::fs::remove_file(root.join("stage-1.inputs.json")).unwrap();
    assert!(PipelineManifest::load(&root.join("pipeline.json")).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

/// A Flash bundle may name the `.m` artifact stage 0 encodes images with;
/// its `metadata.json` digest must match before the artifact is used.
#[test]
fn a_flash_bundle_names_a_verified_vision_artifact() {
    let root = std::env::temp_dir().join(format!("mach-pp-vision-test-{}", std::process::id()));
    std::fs::create_dir_all(root.join("vision.m")).unwrap();
    std::fs::write(root.join("vision.m/metadata.json"), b"metadata").unwrap();
    let manifest = |value: Value| serde_json::from_value::<PipelineManifest>(value).unwrap();
    let vision = json!({"path":"vision.m","sha256":digest_hex(b"metadata")});

    let without = manifest(flash_fixture());
    assert_eq!(without.vision_artifact(&root), Ok(None));
    assert!(
        serde_json::to_value(&without)
            .unwrap()
            .get("vision")
            .is_none()
    );

    let mut value = flash_fixture();
    value["vision"] = vision.clone();
    let flash = manifest(value);
    flash.validate().unwrap();
    assert_eq!(
        flash.vision_artifact(&root),
        Ok(Some(root.join("vision.m")))
    );
    std::fs::write(root.join("vision.m/metadata.json"), b"other").unwrap();
    assert!(flash.vision_artifact(&root).is_err());

    let mut unnamed = flash_fixture();
    unnamed["vision"] = json!({"path":"","sha256":digest_hex(b"metadata")});
    let error = manifest(unnamed).validate().unwrap_err();
    assert!(error.contains("has no path"), "{error}");

    let mut gemma = fixture(7);
    gemma["vision"] = vision;
    let error = manifest(gemma).validate().unwrap_err();
    assert!(error.contains("only a GLM-5.3-Flash"), "{error}");
    std::fs::remove_dir_all(root).unwrap();
}

/// Only the last stage samples, so only it may ship a sampler MEF, which
/// loads like any other stage artifact.
#[test]
fn a_sampler_mef_belongs_to_the_last_stage_and_is_verified() {
    let manifest = |value: Value| serde_json::from_value::<PipelineManifest>(value).unwrap();
    assert!(!manifest(fixture(7)).samples());
    let sampler = json!({"path":"stage-1.sampler.mef","sha256":digest_hex(b"sampler")});
    let mut value = fixture(7);
    value["stages"][1]["sampler_mef"] = sampler.clone();
    validate(value.clone()).unwrap();
    assert!(manifest(value.clone()).samples());

    let mut misplaced = fixture(7);
    misplaced["stages"][0]["sampler_mef"] = sampler;
    assert!(validate(misplaced).is_err());
    let mut shared = value.clone();
    shared["stages"][1]["sampler_mef"]["path"] = json!("stage-1.mef");
    assert!(validate(shared).is_err());

    let root = std::env::temp_dir().join(format!("mach-pp-sampler-test-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    for (name, bytes) in [
        ("config.json", b"config".as_slice()),
        ("stage-1.mef", b"mef".as_slice()),
        ("stage-1.inputs.json", b"inputs".as_slice()),
        ("stage-1.safetensors", b"weights".as_slice()),
        ("stage-1.weight-registry.json", b"contract".as_slice()),
        ("stage-1.sampler.mef", b"sampler".as_slice()),
    ] {
        std::fs::write(root.join(name), bytes).unwrap();
    }
    let path = root.join("pipeline.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    PipelineManifest::load_stage(&path, 1).unwrap();
    std::fs::write(root.join("stage-1.sampler.mef"), b"another sampler").unwrap();
    assert!(PipelineManifest::load_stage(&path, 1).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn every_kv_group_is_one_leaf() {
    // Gemma 4: a window leaf over the sliding layers and a full leaf.
    assert_eq!(StageArchitecture::Gemma4.leaf_classes(), [0, 1]);
    assert_eq!(StageArchitecture::Gemma4.num_leaves(), 2);
    // M3.1: one layer class, two leaves (MSA and index-K).
    assert_eq!(StageArchitecture::MiniMaxM3.num_cache_classes(), 1);
    assert_eq!(StageArchitecture::MiniMaxM3.leaf_classes(), [0, 0]);
    assert_eq!(StageArchitecture::MiniMaxM3.num_leaves(), 2);
    // GLM: MLA on every layer, indexer keys and scales on full layers only.
    assert_eq!(StageArchitecture::GlmMoeDsa.num_cache_classes(), 2);
    assert_eq!(StageArchitecture::GlmMoeDsa.leaf_classes(), [0, 1, 1]);
    assert_eq!(StageArchitecture::GlmMoeDsa.num_leaves(), 3);
}

#[test]
fn worker_verifies_only_its_owned_stage_artifacts() {
    let root = std::env::temp_dir().join(format!(
        "mach-pp-owned-artifact-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let value = fixture(7);
    for (name, bytes) in [
        ("config.json", b"config".as_slice()),
        ("stage-1.mef", b"mef".as_slice()),
        ("stage-1.inputs.json", b"inputs".as_slice()),
        ("stage-1.safetensors", b"weights".as_slice()),
        ("stage-1.weight-registry.json", b"contract".as_slice()),
    ] {
        std::fs::write(root.join(name), bytes).unwrap();
    }
    let path = root.join("pipeline.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    PipelineManifest::load_stage(&path, 1).unwrap();
    assert!(PipelineManifest::load_stage(&path, 0).is_err());
    assert!(PipelineManifest::load_stage(&path, 2).is_err());
    assert!(PipelineManifest::load(&path).is_err());
    // A node of a multi-node pipeline reads the manifest without the other
    // nodes' stages.
    let (manifest, hash) = PipelineManifest::read(&path).unwrap();
    assert_eq!(manifest.stages.len(), 2);
    assert_eq!(hash, PipelineManifest::load_stage(&path, 1).unwrap().1);
    std::fs::write(root.join("stage-1.safetensors"), b"corrupt").unwrap();
    assert!(PipelineManifest::load_stage(&path, 1).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn artifacts_cannot_escape_the_bundle() {
    let root = std::env::temp_dir().join(format!("mach-pp-path-test-{}", std::process::id()));
    let bundle = root.join("bundle");
    std::fs::create_dir_all(&bundle).unwrap();
    std::fs::write(root.join("external"), b"artifact").unwrap();
    std::fs::write(bundle.join("internal"), b"artifact").unwrap();
    for path in [
        "../external".to_string(),
        root.join("external").display().to_string(),
    ] {
        let artifact = engine_pp::manifest::Artifact {
            path,
            sha256: digest_hex(b"artifact"),
        };
        assert!(artifact.verify(&bundle).is_err());
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.join("external"), bundle.join("escape")).unwrap();
        let artifact = engine_pp::manifest::Artifact {
            path: "escape".into(),
            sha256: digest_hex(b"artifact"),
        };
        assert!(artifact.verify(&bundle).is_err());
        std::os::unix::fs::symlink(bundle.join("internal"), bundle.join("inside")).unwrap();
        let artifact = engine_pp::manifest::Artifact {
            path: "inside".into(),
            sha256: digest_hex(b"artifact"),
        };
        artifact.verify(&bundle).unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}

/// An all-MSA MiniMax-M3.1 split: one cache class, stage-local indices, and
/// any number of stages.
fn minimax_fixture(bounds: &[usize]) -> Value {
    let layers = *bounds.last().unwrap();
    let boundary = json!([{"name":"hidden_states","dtype":"bfloat16","shape":[32,64],"layout":"contiguous","sharding":"replicated"}]);
    let last = bounds.len() - 2;
    let stages: Vec<_> = bounds
        .windows(2)
        .enumerate()
        .map(|(id, range)| {
            let (start, end) = (range[0], range[1]);
            json!({"stage_id":id,"layer_start":start,"layer_end":end,"tp_width":1,
                "embedding":id==0,"head":id==last,"sampler":id==last,
                "mef":{"path":format!("stage-{id}.mef"),"sha256":digest_hex(b"mef")},
                "inputs":{"path":format!("stage-{id}.input-spec.json"),"sha256":digest_hex(b"inputs")},
                "weights":{"path":format!("stage-{id}.weights.json"),"sha256":digest_hex(b"weights")},
                "weight_contract":{"path":format!("stage-{id}.weight-registry.json"),"sha256":digest_hex(b"contract")},
                "boundary_inputs":if id==0 { json!([]) } else {boundary.clone()},
                "boundary_outputs":if id==last { json!([]) } else {boundary.clone()}})
        })
        .collect();
    json!({"schema_version":2,"architecture":"minimax_m3","checkpoint_revision":"pinned",
        "config_sha256":digest_hex(b"config"),"checkpoint_config":{"path":"config.json","sha256":digest_hex(b"config")},
        "max_build":"build","num_layers":layers,"hidden_size":64,"max_rows":2,"max_tokens":32,
        "max_context":128,"page_size":16,"attention_types":vec!["sparse_attention"; layers],
        "kv_dtype":"float8_e4m3fn","weight_dtype":"nvfp4","stages":stages})
}

#[test]
fn minimax_stages_share_one_cache_class_at_any_depth() {
    validate(minimax_fixture(&[0, 3, 6])).unwrap();
    validate(minimax_fixture(&[0, 8, 16, 24, 32, 39, 46, 53, 60])).unwrap();
    assert_eq!(
        cache_layers(minimax_fixture(&[0, 3, 6]), 1),
        [(3, 0, 0), (4, 0, 1), (5, 0, 2)]
    );
    let mut sliding = minimax_fixture(&[0, 3, 6]);
    sliding["attention_types"][4] = json!("sliding_attention");
    assert!(validate(sliding).is_err());
}

/// GLM's indexer schedule: full at 0, 1, 2, then every fourth layer from 6.
fn glm_attention(layers: usize) -> Vec<&'static str> {
    (0..layers)
        .map(|i| {
            if (i + 1).saturating_sub(3).is_multiple_of(4) {
                "full"
            } else {
                "shared"
            }
        })
        .collect()
}

/// A GLM pipeline over `bounds`; a cut carries an 8-wide top-k selection.
fn glm_fixture(bounds: &[usize]) -> Value {
    let layers = *bounds.last().unwrap();
    let mut fixture = minimax_fixture(bounds);
    fixture["architecture"] = json!("glm_moe_dsa");
    fixture["attention_types"] = json!(glm_attention(layers));
    if bounds.len() > 2 {
        fixture["selection_width"] = json!(8);
        let selection = json!({"name":"selection","dtype":"int32","shape":[32,8],"layout":"contiguous","sharding":"replicated"});
        for stage in fixture["stages"].as_array_mut().unwrap() {
            for key in ["boundary_inputs", "boundary_outputs"] {
                let tensors = stage[key].as_array_mut().unwrap();
                if !tensors.is_empty() {
                    tensors.push(selection.clone());
                }
            }
        }
    }
    fixture
}

#[test]
fn glm_full_layers_are_in_both_cache_classes() {
    // Layers 10..20 hold three full indexer layers: 10, 14 and 18.
    validate(glm_fixture(&[0, 10, 20])).unwrap();
    assert_eq!(
        cache_layers(glm_fixture(&[0, 10, 20]), 1),
        [
            (10, 0, 0),
            (10, 1, 0),
            (11, 0, 1),
            (12, 0, 2),
            (13, 0, 3),
            (14, 0, 4),
            (14, 1, 1),
            (15, 0, 5),
            (16, 0, 6),
            (17, 0, 7),
            (18, 0, 8),
            (18, 1, 2),
            (19, 0, 9),
        ]
    );
    let mut sliding = glm_fixture(&[0, 10, 20]);
    sliding["attention_types"][10] = json!("sliding_attention");
    assert!(validate(sliding).is_err());
}

#[test]
fn glm_stages_keep_one_latent_to_indexer_proportion() {
    let manifest = |bounds: &[usize]| -> PipelineManifest {
        serde_json::from_value(glm_fixture(bounds)).unwrap()
    };
    // Four latent slots per full layer: stage 0's full layers 0, 1, 2 and 6
    // get six spare ones, and layers 10, 14 and 18 fill stage 1's twelve.
    let split = manifest(&[0, 10, 20]);
    assert_eq!(split.stage_class_slots(0).unwrap(), [16, 4]);
    assert_eq!(split.stage_class_slots(1).unwrap(), [12, 3]);
    // One stage shares its pool with no other, so it keeps its layers.
    assert_eq!(manifest(&[0, 20]).stage_class_slots(0).unwrap(), [20, 7]);
    // Layers 11-13 reuse layer 10's selection, which stage 0 hands on, so
    // stage 1 touches three groups (10, 14 and 18) and keeps a spare
    // indexer slot past its two full layers.
    validate(glm_fixture(&[0, 11, 20])).unwrap();
    let shared_start = manifest(&[0, 11, 20]);
    assert_eq!(shared_start.stage_class_slots(0).unwrap(), [20, 5]);
    assert_eq!(shared_start.stage_class_slots(1).unwrap(), [12, 3]);
}

#[test]
fn every_glm_cut_carries_the_top_k_selection() {
    let manifest: PipelineManifest = serde_json::from_value(glm_fixture(&[0, 10, 20])).unwrap();
    let boundary = manifest.boundary_tensors();
    assert_eq!(boundary.len(), 2);
    assert_eq!(
        (boundary[1].dtype.as_str(), &boundary[1].shape[..]),
        ("int32", &[32, 8][..])
    );
    let mut unsized_cut = glm_fixture(&[0, 10, 20]);
    unsized_cut
        .as_object_mut()
        .unwrap()
        .remove("selection_width");
    assert!(validate(unsized_cut).is_err());
    let mut lone = glm_fixture(&[0, 20]);
    lone["selection_width"] = json!(8);
    assert!(validate(lone).is_err());
}

#[test]
fn packed_nvfp4_kv_adds_a_scales_leaf_per_packed_group() {
    let leaves = |mut value: Value| {
        value["kv_dtype"] = json!("float4_e2m1fn");
        let manifest: PipelineManifest = serde_json::from_value(value).unwrap();
        manifest
            .validate()
            .map(|()| manifest.leaf_classes().unwrap())
    };
    // GLM packs only the MLA latent; its indexer keys stay FP8.
    assert_eq!(leaves(glm_fixture(&[0, 10, 20])).unwrap(), [0, 1, 1, 0]);
    // M3.1 packs both of its groups.
    assert_eq!(leaves(minimax_fixture(&[0, 3, 6])).unwrap(), [0, 0, 0, 0]);
    assert!(leaves(fixture(2)).is_err(), "Gemma 4 has no packed cache");
}

#[test]
fn packed_scales_leaves_mark_only_the_appended_scales() {
    let scales = |mut value: Value, dtype: &str| {
        value["kv_dtype"] = json!(dtype);
        let manifest: PipelineManifest = serde_json::from_value(value).unwrap();
        manifest.validate().unwrap();
        manifest.packed_scales_leaves().unwrap()
    };
    // GLM's indexer scales are one of its own leaves, not a packed cache's.
    assert_eq!(
        scales(glm_fixture(&[0, 10, 20]), "float4_e2m1fn"),
        [false, false, false, true]
    );
    assert_eq!(
        scales(glm_fixture(&[0, 10, 20]), "float8_e4m3fn"),
        [false, false, false]
    );
    assert_eq!(
        scales(minimax_fixture(&[0, 3, 6]), "float4_e2m1fn"),
        [false, false, true, true]
    );
    let mut nextn = glm_fixture(&[0, 10, 20]);
    nextn["stages"][1]["speculation"] = speculation(5);
    nextn["stages"][1]["speculation"]["self_draft"] = json!(true);
    assert_eq!(
        scales(nextn, "float4_e2m1fn"),
        [false, false, false, true, false, false, false, true]
    );
}

fn flash_fixture() -> Value {
    let mut flash = minimax_fixture(&[0, 10, 20]);
    flash["architecture"] = json!("glm5_next");
    flash["attention_types"] = json!(
        (0..20)
            .map(|i| if i % 4 == 3 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            })
            .collect::<Vec<_>>()
    );
    // Flash's cut carries two residual streams of the hidden size.
    flash["boundary_hidden_size"] = json!(128);
    for stage in flash["stages"].as_array_mut().unwrap() {
        for key in ["boundary_inputs", "boundary_outputs"] {
            for tensor in stage[key].as_array_mut().unwrap() {
                tensor["shape"] = json!([32, 128]);
            }
        }
    }
    flash
}

#[test]
fn packed_scales_leaves_cover_recurrent_row_leaves() {
    let manifest: PipelineManifest = serde_json::from_value(flash_fixture()).unwrap();
    manifest.validate().unwrap();
    let scales = manifest.packed_scales_leaves().unwrap();
    assert_eq!(scales.len(), manifest.num_leaves().unwrap());
    assert_eq!(scales, [false; 6]);
}

#[test]
fn glm_self_draft_mirrors_target_leaves() {
    for (dtype, classes, count) in [
        ("float8_e4m3fn", vec![0, 1, 1], 6),
        ("float4_e2m1fn", vec![0, 1, 1, 0], 8),
    ] {
        let mut value = glm_fixture(&[0, 10, 20]);
        value["kv_dtype"] = json!(dtype);
        value["stages"][1]["speculation"] = speculation(5);
        value["stages"][1]["speculation"]["self_draft"] = json!(true);
        let manifest: PipelineManifest = serde_json::from_value(value).unwrap();
        manifest.validate().unwrap();
        assert_eq!(manifest.nextn_draft_leaf_classes().unwrap(), classes);
        assert_eq!(manifest.num_leaves().unwrap(), count);
    }

    let mut glm = glm_fixture(&[0, 10, 20]);
    glm["stages"][1]["speculation"] = speculation(5);
    assert!(validate(glm).unwrap_err().contains("self_draft"));
    let mut minimax = minimax_fixture(&[0, 3, 6]);
    minimax["stages"][1]["speculation"] = speculation(5);
    minimax["stages"][1]["speculation"]["self_draft"] = json!(true);
    assert!(validate(minimax).unwrap_err().contains("self_draft"));
}

#[test]
fn unknown_architectures_are_refused() {
    let mut value = minimax_fixture(&[0, 3, 6]);
    value["architecture"] = json!("llama");
    assert!(validate(value).is_err());
}

#[test]
fn only_minimax_stages_write_a_dspark_draft() {
    let mut value = fixture(6);
    value["schema_version"] = json!(3);
    value["dspark_draft"] = json!({"checkpoint_weights_sha256":{"m.safetensors":digest_hex(b"d")},
        "config_sha256":digest_hex(b"c"),"target_layer_ids":[1],"num_layers":1,"num_kv_heads":1,
        "head_dim":64,"kv_dtype":"bfloat16","window":64});
    let boundary = json!([{"name":"hidden_states","dtype":"bfloat16","shape":[32,64],"layout":"contiguous","sharding":"replicated"},
        {"name":"dspark_context","dtype":"bfloat16","shape":[32,64],"layout":"contiguous","sharding":"replicated"}]);
    value["stages"][0]["boundary_outputs"] = boundary.clone();
    value["stages"][1]["boundary_inputs"] = boundary;
    assert!(validate(value).is_err());
}

#[test]
fn a_speculating_pipeline_writes_no_dspark_draft() {
    let mut value = fixture(6);
    value["schema_version"] = json!(3);
    value["dspark_draft"] = json!({"checkpoint_weights_sha256":{"m.safetensors":digest_hex(b"d")},
        "config_sha256":digest_hex(b"c"),"target_layer_ids":[1],"num_layers":1,"num_kv_heads":1,
        "head_dim":64,"kv_dtype":"bfloat16","window":64});
    value["stages"][1]["speculation"] = speculation(3);
    assert!(validate(value).unwrap_err().contains("either speculates"));
}

fn speculation(draft_tokens: usize) -> Value {
    json!({"method":"mtp","draft_tokens":draft_tokens,"acceptance":"greedy",
        "draft_weights":{"path":"stage-1.draft-weights.json","sha256":digest_hex(b"draft")},
        "checkpoint_weights_sha256":{"model.safetensors":digest_hex(b"draft shard")},
        "config_sha256":digest_hex(b"draft config")})
}

#[test]
fn only_the_last_stage_speculates_with_mtp() {
    let mut last = fixture(6);
    last["stages"][1]["speculation"] = speculation(3);
    validate(last.clone()).unwrap();
    let manifest: PipelineManifest = serde_json::from_value(last).unwrap();
    assert_eq!(manifest.draft_width(), 3);
    assert_eq!(
        serde_json::from_value::<PipelineManifest>(fixture(6))
            .unwrap()
            .draft_width(),
        0
    );

    let mut first = fixture(6);
    first["stages"][0]["speculation"] = speculation(3);
    let mut stochastic = fixture(6);
    stochastic["stages"][1]["speculation"] = speculation(3);
    stochastic["stages"][1]["speculation"]["acceptance"] = json!("stochastic");
    validate(stochastic).unwrap();
    let mut relaxed = fixture(6);
    relaxed["stages"][1]["speculation"] = speculation(3);
    relaxed["stages"][1]["speculation"]["acceptance"] = json!("relaxed");
    let mut wide = fixture(6);
    wide["stages"][1]["speculation"] = speculation(17);
    let mut none = fixture(6);
    none["stages"][1]["speculation"] = speculation(0);
    for manifest in [first, relaxed, wide, none] {
        assert!(validate(manifest).unwrap_err().contains("only the last"));
    }
}

/// A speculating last stage samples in its fused graph, so a sampler MEF beside
/// it would never run.
#[test]
fn a_speculating_last_stage_ships_no_sampler_mef() {
    let mut value = fixture(6);
    value["stages"][1]["speculation"] = speculation(3);
    value["stages"][1]["sampler_mef"] =
        json!({"path":"stage-1.sampler.mef","sha256":digest_hex(b"sampler")});
    assert!(validate(value).unwrap_err().contains("no sampler MEF"));
}
