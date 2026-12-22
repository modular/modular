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

use std::path::PathBuf;

use engine_core::{
    AsyncTokenStream,
    disagg::{DisaggRole, ImportOutputReserve},
    pipeline_artifact::{
        CaptureConfig, DeviceSpec, DeviceType, DraftProposal, EngineSamplingConfig,
        EngineSpeculativeConfig, ParallelConfig, PrefillContextParallel, Proposer,
        RecurrentStateCache, RegionCheckpoint, StateRegion,
        test_support::{
            engine_config, graphs, mha_cache, speculative, temp_artifact, write_artifact,
        },
    },
    ready_batch::{ExecutionResult, LogitRows, ReadyBatch},
    request::{Request, RequestId},
    test_util::FakeBridge,
    token::SampledToken,
};
use smallvec::smallvec;

use super::*;

/// The speculative chain checks the eager room under every backing, as
/// its eager launches have no other guard; outside it only a `vmm_grow`
/// boot does.
#[test]
fn the_speculative_chain_checks_the_eager_room_under_every_backing() {
    for backing in [
        KvArenaBacking::VmmGrow,
        KvArenaBacking::Reallocate,
        KvArenaBacking::StaticallySized,
    ] {
        assert!(checks_eager_room(backing, true), "{}", backing.as_str());
        assert_eq!(
            checks_eager_room(backing, false),
            backing == KvArenaBacking::VmmGrow,
            "{}",
            backing.as_str()
        );
    }
}

/// A device that cannot hold the eager room free refuses the boot,
/// naming --device-memory-utilization and the margin's variable; one
/// that can boots.
#[test]
fn an_eager_room_a_device_cannot_hold_refuses_the_boot() {
    const MIB: usize = 1 << 20;
    let mut rt = FakeBridge::new()
        .with_reservable_devices(&[0, 1])
        .with_reservation_budget(64 * MIB);
    assert_eq!(check_eager_room(&mut rt, &[0, 64 * MIB]), Ok(()));
    let mut rt = FakeBridge::new()
        .with_reservable_devices(&[0, 1])
        .with_reservation_budget(64 * MIB);
    let err = check_eager_room(&mut rt, &[0, 65 * MIB]).expect_err("past the room");
    assert!(err.contains("device 1"), "{err}");
    assert!(err.contains("--device-memory-utilization"), "{err}");
    assert!(
        err.contains(engine_core::memory_ledger::MARGIN_ENV),
        "{err}"
    );
}

/// Cross-replica prefix copy is refused only when it would copy and the
/// devices have no peer access.
#[test]
fn peer_copy_without_peer_access_is_refused() {
    let on = Settings {
        enable_dp_cross_replica_prefix_copy: true,
        enable_prefix_caching: true,
        ..settings()
    };
    let reach = FakeBridge::new();
    let isolated = FakeBridge::new().with_no_peer_access();
    assert!(peer_copy_refusal(&on, 2, false, &isolated).is_some());
    assert_eq!(peer_copy_refusal(&on, 2, false, &reach), None);
    let off = Settings {
        enable_dp_cross_replica_prefix_copy: false,
        ..on.clone()
    };
    assert_eq!(peer_copy_refusal(&off, 2, false, &isolated), None);
    assert_eq!(peer_copy_refusal(&on, 1, false, &isolated), None);
    let no_prefix = Settings {
        enable_prefix_caching: false,
        ..on.clone()
    };
    assert_eq!(peer_copy_refusal(&no_prefix, 2, false, &isolated), None);
    assert_eq!(peer_copy_refusal(&on, 2, true, &isolated), None);
}

fn role_settings(role: Option<DisaggRole>) -> Settings {
    Settings {
        disagg: DisaggConfig {
            role,
            ..DisaggConfig::default()
        },
        ..settings()
    }
}

/// A loaded text artifact, removed from disk once read.
fn artifact(test: &str) -> PipelineArtifact {
    let dir = write_artifact(&temp_artifact(test), &graphs(), &serde_json::json!({}));
    let artifact = PipelineArtifact::load(&dir).expect("load artifact");
    std::fs::remove_dir_all(&dir).expect("remove artifact");
    artifact
}

/// `from_parts` reads the role and its knobs from the scheduler, so the
/// knobs the import admission reads must be the settings'.
#[test]
fn the_scheduler_takes_the_settings_role() {
    let mut settings = role_settings(Some(DisaggRole::Import));
    settings.disagg.import_shed = true;
    settings.disagg.whole_prefill_budget_tokens = 4096;
    let config = scheduler_config(
        &settings,
        None,
        1,
        None,
        Speculation::default(),
        8,
        4096,
        None,
        None,
    );
    assert_eq!(config.disagg.role, Some(DisaggRole::Import));
    assert_eq!(config.disagg, settings.disagg);
}

/// The scheduler's config carries the sidecar's adaptive ladder and its
/// floor; without the keys every step verifies K at every batch size.
#[test]
fn scheduler_config_wires_the_sidecar_ladder() {
    let settings = settings();
    let ladder_artifact = |test: &str, ladder: Option<(usize, usize)>| {
        let mut engine_config = engine_config();
        let mut spec = speculative("greedy", "argmax");
        spec["verify_widths"] = serde_json::json!([1, 3]);
        if let Some((width, floor)) = ladder {
            spec["adaptive_verify_widths"] = serde_json::json!([1, width]);
            spec["adaptive_verify_min_batch_size"] = floor.into();
        }
        engine_config["speculative"] = spec;
        let dir = write_artifact(
            &temp_artifact(test),
            &graphs(),
            &serde_json::json!({"engine_config": engine_config}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        artifact
    };
    let with_ladder = ladder_artifact("scheduler-config-ladder", Some((3, 4)));
    let config = scheduler_config(
        &settings,
        with_ladder.engine_config.speculative.as_ref(),
        1,
        None,
        Speculation::default(),
        16,
        4096,
        None,
        None,
    );
    assert_eq!(config.adaptive_verify_widths, Some(vec![1, 3]));
    assert_eq!(config.adaptive_verify_min_batch_size, 4);

    let without_keys = ladder_artifact("scheduler-config-plain", None);
    let config = scheduler_config(
        &settings,
        without_keys.engine_config.speculative.as_ref(),
        1,
        None,
        Speculation::default(),
        16,
        4096,
        None,
        None,
    );
    assert_eq!(config.adaptive_verify_widths, None);
    assert_eq!(config.adaptive_verify_min_batch_size, 1);

    let config = scheduler_config(
        &settings,
        None,
        1,
        None,
        Speculation::default(),
        16,
        4096,
        None,
        None,
    );
    assert_eq!(config.adaptive_verify_widths, None);
    assert_eq!(config.adaptive_verify_min_batch_size, 1);
}

/// The window extent reads the window every windowed cache shares, and
/// none when two differ.
#[test]
fn the_window_extent_reads_the_shared_cache_window() {
    let mut layout = crate::artifact::test_fixtures::artifact(1, 8, 4096).kv_cache;
    let set = |layout: &mut KVCacheLayout, at: usize, window: Option<usize>| match &mut layout
        .caches[at]
    {
        KVCache::Mha(cache) | KVCache::Msa(cache) | KVCache::MsaIndex(cache) => {
            cache.window_size = window;
        }
        _ => unreachable!("the fixture caches are attention caches"),
    };
    for at in 0..3 {
        set(&mut layout, at, None);
    }
    assert_eq!(cache_window(&layout), None, "no windowed cache");
    set(&mut layout, 1, Some(128));
    assert_eq!(cache_window(&layout), Some(128));
    set(&mut layout, 2, Some(128));
    assert_eq!(cache_window(&layout), Some(128));
    set(&mut layout, 0, Some(512));
    assert_eq!(cache_window(&layout), None, "two windows differ");
}

/// An architecture that does not serve prefix caching serves without
/// it whatever the flags ask, and a host tier that needs it is refused.
#[test]
fn an_export_without_prefix_caching_turns_it_off() {
    let mut artifact = artifact("prefix-off");
    assert!(served_settings(&artifact.engine_config, &settings()).enable_prefix_caching);
    artifact.engine_config.prefix_caching = false;
    let served = served_settings(&artifact.engine_config, &settings());
    assert!(!served.enable_prefix_caching);
    let tiered = Settings {
        kv_tier: Some(KvTier::Host(HostTierConfig::default())),
        ..settings()
    };
    let why = preflight(
        &artifact,
        &served_settings(&artifact.engine_config, &tiered),
    )
    .expect_err("a host tier needs prefix caching");
    assert!(why.contains("needs prefix caching"), "{why}");
}

/// The rows of the step after one prompt prefilled and a second one
/// queued behind it, each with whether it prefills, by request id.
fn step_after_a_prefill(scheduler: &mut Scheduler) -> Vec<(RequestId, bool)> {
    fn next(scheduler: &mut Scheduler, what: &str) -> ReadyBatch {
        (0..8)
            .find_map(|_| scheduler.construct_batch())
            .unwrap_or_else(|| panic!("no batch: {what}"))
    }
    let request = |id| Request {
        id: RequestId(id),
        prompt_tokens: (100..164).collect(),
        max_new_tokens: 8,
        eos_token_ids: smallvec![2],
        stream: Some(Arc::new(AsyncTokenStream::new(RequestId(id)))),
        ..Request::default()
    };
    scheduler.request_manager().enqueue(request(1));
    let prefill = next(scheduler, "the first prompt prefills");
    assert!(prefill.sequences.iter().all(|row| row.is_prefilling));
    let mut result = ExecutionResult {
        batch: prefill,
        ..ExecutionResult::default()
    };
    result.sampled_tokens.push(smallvec![SampledToken::new(7)]);
    scheduler.advance(&result);
    scheduler.request_manager().enqueue(request(2));
    let step = next(scheduler, "a step after the prefill");
    let mut rows: Vec<_> = (step.sequences.iter())
        .map(|row| (row.id, row.is_prefilling))
        .collect();
    rows.sort_unstable();
    rows
}

/// An artifact that records MAX's context cap (`max_batch_total_tokens`)
/// caps the scheduler at it and keeps mixed batches, as MAX Serve does:
/// the booted scheduler steps a queued prompt beside a decoding row.
#[test]
fn an_artifact_that_records_a_context_cap_keeps_mixed_batches() {
    let mut engine = engine_config();
    engine["max_batch_total_tokens"] = serde_json::json!(4096);
    let dir = write_artifact(
        &temp_artifact("context-cap-mixed"),
        &graphs(),
        &serde_json::json!({
            "engine_config": engine,
            "kv_cache": {"page_size": 128, "caches": [mha_cache("", 1)]},
        }),
    );
    let artifact = PipelineArtifact::load(&dir).expect("load artifact");
    std::fs::remove_dir_all(&dir).expect("remove artifact");
    let engine = &artifact.engine_config;
    assert_eq!(engine.max_batch_total_tokens, Some(4096));
    let mut settings = settings();
    settings.scheduling.enable_in_flight_batching = true;
    let scheduling = scheduling(
        settings.scheduling,
        &artifact.kv_cache,
        engine.total_prefill_token_budget(),
        Replicas {
            count: engine.replicas(),
            in_flight: true,
        },
        false,
        engine.max_length,
        None,
    )
    .expect("scheduling");
    let plan = plan_over(
        serde_json::json!([{"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"},
        ]}]),
        None,
    );
    let bounds = LayoutBounds {
        n_devices: engine.devices.len(),
        data_parallel_degree: engine.replicas(),
        max_seq_len: engine.max_length,
        max_batch_size: engine.total_max_batch_size(),
        prefix_caching: settings.enable_prefix_caching,
        image_row_bytes: None,
        draft_query_len: 0,
    };
    let cache =
        UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20).expect("layout");
    cache.allocate(&mut FakeBridge::new()).expect("arena");
    let cache = Arc::new(cache);
    let checkpoint = Checkpoint {
        eos_token_ids: smallvec![2],
        vocab_size: 32_000,
        sampleable_vocab: 32_000,
    };
    let mut booted = scheduler(
        &settings,
        None,
        &cache,
        &checkpoint,
        &plan,
        DefaultSchedulingPolicy::new(scheduling),
        Speculation::default(),
        false,
        engine.total_max_batch_size(),
        engine.max_length,
        engine.max_batch_total_tokens,
        None,
    );
    assert_eq!(booted.config().max_batch_total_tokens, Some(4096));
    assert_eq!(
        step_after_a_prefill(&mut booted),
        [(RequestId(1), false), (RequestId(2), true)],
        "the decoding row and the queued prompt share the step"
    );
}

/// An `incremental` decoder creates a missing state dir (a new pod's
/// `emptyDir` has none) and refuses one it cannot write; `full` touches
/// nothing.
#[test]
fn an_incremental_decoder_creates_its_state_dir() {
    let root = std::env::temp_dir().join(format!("artifact-state-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let disagg = |output_reserve, dir: PathBuf| DisaggConfig {
        role: Some(DisaggRole::Import),
        output_reserve,
        runtime_state_dir: Some(dir),
        ..DisaggConfig::default()
    };
    let fresh = root.join("mach-state");
    prepare_runtime_state(&disagg(ImportOutputReserve::Full, fresh.clone())).unwrap();
    assert!(!fresh.exists());
    prepare_runtime_state(&disagg(ImportOutputReserve::Incremental, fresh.clone())).unwrap();
    assert!(fresh.is_dir());
    assert_eq!(std::fs::read_dir(&fresh).unwrap().count(), 0);
    std::fs::write(root.join("a-file"), b"").unwrap();
    let err = prepare_runtime_state(&disagg(
        ImportOutputReserve::Incremental,
        root.join("a-file"),
    ))
    .expect_err("not a directory");
    assert!(err.contains("writable --runtime-state-dir"), "{err}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_role_on_a_servable_artifact_is_not_refused() {
    let artifact = artifact("role-servable");
    for role in [DisaggRole::Export, DisaggRole::Import] {
        assert_eq!(
            disagg_refusal(&artifact, &role_settings(Some(role))),
            None,
            "{role:?}"
        );
    }
}

/// The hand-off is keyed on the artifact's records alone, so a role on
/// anything that keys on facts the artifact lacks is refused by name before
/// the weights load.
#[test]
fn a_role_refuses_what_the_artifact_cannot_hand_off() {
    let base = artifact("role-refusals");
    let with_state = |scratch: &[bool]| {
        let mut artifact = base.clone();
        artifact
            .kv_cache
            .caches
            .push(KVCache::Recurrent(RecurrentStateCache {
                name: "state".into(),
                regions: (scratch.iter().enumerate())
                    .map(|(i, &scratch)| StateRegion {
                        leaf_id: format!("state.{i}"),
                        num_layers: 1,
                        held_layers: None,
                        row_shape: vec![16],
                        dtype: "int64".into(),
                        scratch,
                        checkpoint: RegionCheckpoint::None,
                    })
                    .collect(),
                leaves: Vec::new(),
                checkpoint_slots: 0,
            }));
        artifact
    };
    let recurrent = with_state(&[]);
    let checkpointed = with_state(&[false]);
    let mixed = with_state(&[true, false]);
    // DeepSeek-V4.1's lookback history: per-request scratch rows.
    let scratch_only = with_state(&[true]);
    let with_engine = |edit: fn(&mut EngineConfig)| {
        let mut artifact = base.clone();
        edit(&mut artifact.engine_config);
        artifact
    };
    let speculative = with_engine(|engine| {
        engine.speculative = Some(EngineSpeculativeConfig {
            speculative_method: "mtp".into(),
            num_speculative_tokens: 3,
            draft_query_len: 1,
            proposer: Proposer::Sequential,
            verify_widths: vec![3],
            mixed_verify_width: None,
            draft_proposal: DraftProposal::Argmax,
            acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
            reasoning_parser: None,
            verify_takes_prefill_rows: false,
            verify_commits_long_rows: false,
            successor_replay: false,
            per_row_verify: false,
            adaptive_verify_widths: None,
            adaptive_verify_min_batch_size: None,
            drafter_checkpoint: false,
            synthetic_acceptance_length: None,
        });
    });
    let data_parallel = with_engine(|engine| engine.parallel.dp = 2);
    let expert_parallel = with_engine(|engine| engine.parallel.ep = 2);
    let role = || role_settings(Some(DisaggRole::Import));
    let no_prefix_caching = Settings {
        enable_prefix_caching: false,
        ..role()
    };
    for (artifact, settings, why) in [
        (&base, &no_prefix_caching, "prefix caching"),
        (&recurrent, &role(), "recurrent state"),
        (&checkpointed, &role(), "recurrent state"),
        (&mixed, &role(), "recurrent state"),
    ] {
        let refused = disagg_refusal(artifact, settings).expect(why);
        assert!(refused.contains("Import P/D role"), "{refused}");
        assert!(refused.contains(why), "{refused}");
    }
    // A data- or expert-parallel artifact takes either role: the hand-off
    // keys on each replica's devices and on nothing expert parallelism
    // changes.
    // A speculative one does too: an imported row decodes from its first
    // step, verifying placeholder drafts as a stateless row does.
    // Scratch state travels as hand-off rows and is no checkpoint.
    for artifact in [
        &data_parallel,
        &expert_parallel,
        &speculative,
        &scratch_only,
    ] {
        for role in [DisaggRole::Export, DisaggRole::Import] {
            assert_eq!(disagg_refusal(artifact, &role_settings(Some(role))), None);
        }
    }
    // A PP prefill hands off to a decoder, so a pipeline import serves only
    // it. Its stages hold a hybrid model's state rows and write a
    // self-drafting layer's caches, so under a pipeline import the import
    // takes recurrent state and speculation.
    let mut import = role();
    import.disagg.pipeline_import = true;
    for artifact in [&base, &recurrent, &speculative] {
        assert_eq!(disagg_refusal(artifact, &import), None);
    }
    let mut export = role_settings(Some(DisaggRole::Export));
    export.disagg.pipeline_import = true;
    let refused = disagg_refusal(&base, &export).expect("an export leg imports no pipeline");
    assert!(refused.contains("pipeline import serves only"), "{refused}");
    let plain = role_settings(None);
    for artifact in [&recurrent, &data_parallel, &expert_parallel] {
        assert_eq!(disagg_refusal(artifact, &plain), None);
        assert_eq!(refusal(&artifact.engine_config, &plain, false, None), None);
    }
}

/// The incremental import output reserve serves an importing role with a
/// recompute wait past the replica closing and a state dir, and is refused
/// without any of them.
#[test]
fn an_artifact_import_serves_the_incremental_reserve() {
    let base = artifact("role-incremental");
    let incremental = |role: Option<DisaggRole>| {
        let mut settings = role_settings(role);
        settings.disagg.output_reserve = ImportOutputReserve::Incremental;
        settings.disagg.runtime_state_dir = Some("/dev/shm/mach-state".into());
        settings
    };
    for role in [DisaggRole::Import, DisaggRole::Both] {
        assert_eq!(
            disagg_refusal(&base, &incremental(Some(role))),
            None,
            "{role:?}"
        );
    }
    let mut short_wait = incremental(Some(DisaggRole::Import));
    short_wait.disagg.recompute_wait_max = engine_core::disagg::CLOSE_REPLICA_AFTER;
    let mut no_state_dir = incremental(Some(DisaggRole::Import));
    no_state_dir.disagg.runtime_state_dir = None;
    for (settings, why) in [
        (incremental(None), "--disagg-role import or both"),
        (
            incremental(Some(DisaggRole::Export)),
            "--disagg-role import or both",
        ),
        (short_wait, "--kv-recompute-wait-max-ms above 2000"),
        (no_state_dir, "--runtime-state-dir"),
    ] {
        let refused = disagg_refusal(&base, &settings).expect(why);
        assert!(refused.contains(why), "{refused}");
    }
}

#[test]
fn a_plain_boot_passes_no_transfer() {
    let artifact = artifact("plain-transfer");
    assert_eq!(
        transfer(artifact.decoder(), &role_settings(None), &bounds()),
        Ok(None)
    );
    assert_eq!(
        transfer(
            artifact.decoder(),
            &role_settings(Some(DisaggRole::Export)),
            &bounds(),
        ),
        Ok(Some(TransferParts {
            model_id: artifact.transfer_model_id().expect("model id"),
            page_size: artifact.kv_cache.page_size,
            dcp: (1, 1),
            pipeline: None,
        }))
    );
}

#[test]
fn a_pipeline_import_passes_the_decoders_groups() {
    let artifact = artifact("pipeline-transfer");
    let mut settings = role_settings(Some(DisaggRole::Import));
    settings.disagg.pipeline_import = true;
    let parts = transfer(artifact.decoder(), &settings, &bounds())
        .expect("transfer")
        .expect("a role keys a transfer");
    let (_, attention) =
        engine_kv::artifact::derive_layout(&artifact.kv_cache, &bounds()).expect("layout");
    assert_eq!(
        parts.pipeline,
        Some(PipelineDecode {
            groups: attention.groups,
        })
    );
}

/// The layout bounds of a one-device, one-replica boot.
fn bounds() -> LayoutBounds {
    LayoutBounds {
        n_devices: 1,
        data_parallel_degree: 1,
        max_seq_len: 4096,
        max_batch_size: 8,
        prefix_caching: true,
        image_row_bytes: None,
        draft_query_len: 0,
    }
}

#[test]
fn a_role_on_an_export_with_no_identity_fails() {
    let mut artifact = artifact("no-identity-transfer");
    artifact.metadata.model_sources.clear();
    assert_eq!(
        transfer(artifact.decoder(), &role_settings(None), &bounds()),
        Ok(None)
    );
    let err = transfer(
        artifact.decoder(),
        &role_settings(Some(DisaggRole::Import)),
        &bounds(),
    )
    .expect_err("a role needs an identity");
    assert!(err.contains("records no model source"), "{err}");
}

fn engine() -> EngineConfig {
    EngineConfig {
        max_batch_size: 8,
        max_length: 4096,
        max_batch_input_tokens: 2048,
        max_batch_total_tokens: None,
        devices: vec![DeviceSpec {
            device_type: DeviceType::Gpu,
            id: 0,
        }],
        prefill_token_budget: Some(2048),
        parallel: ParallelConfig::default(),
        capture: CaptureConfig::default(),
        sampling: EngineSamplingConfig {
            needs_bitmask_constraints: false,
            enable_variable_logits: false,
            enable_penalties: false,
            enable_min_tokens: false,
            label_scores: false,
        },
        speculative: None,
        prefill_context_parallel: None,
        prefix_caching: true,
        step_limits: None,
        pipeline_partition: None,
        watermark: None,
    }
}

/// A decoder that takes one token input, plus the `spec_decode` group a
/// fused speculative-decoding graph takes; with `sampled`, the
/// distributions of a draft that samples its proposals.
fn spec_plan(sampled: bool) -> DecoderPlan {
    plan_of(sampled, false)
}

/// [`spec_plan`], with the batch context's host `length` input when
/// `length`.
fn plan_of(sampled: bool, length: bool) -> DecoderPlan {
    plan_with_outputs(sampled, length, None)
}

/// [`plan_of`], with the output tree `outputs` when given.
fn plan_with_outputs(
    sampled: bool,
    length: bool,
    outputs: Option<&engine_batch::Node>,
) -> DecoderPlan {
    let mut spec = spec_leaves();
    if sampled {
        spec.push(
            serde_json::json!({"name": "draft_probs_full", "dtype": "float32",
            "shape": ["batch_size", "k", 32], "device": "gpu:0"}),
        );
    }
    let mut nodes = serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
        ]},
        {"name": "spec", "kind": "spec_decode", "children": spec}
    ]);
    if length {
        nodes
            .as_array_mut()
            .expect("a list")
            .push(serde_json::json!(
            {"name": "context", "kind": "batch_context", "children": [
                {"name": "length", "dtype": "int32", "shape": [1], "device": "cpu:0"}
            ]}));
    }
    plan_over(nodes, outputs)
}

/// The `spec_decode` inputs every fused speculative graph takes.
fn spec_leaves() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({"name": "draft_tokens", "dtype": "int64",
            "shape": ["batch_size", "k"], "device": "gpu:0"}),
        serde_json::json!({"name": "seed", "dtype": "uint64",
            "shape": ["batch_size"], "device": "gpu:0"}),
        serde_json::json!({"name": "temperature", "dtype": "float32",
            "shape": ["batch_size"], "device": "gpu:0"}),
        serde_json::json!({"name": "top_k", "dtype": "int64",
            "shape": ["batch_size"], "device": "gpu:0"}),
        serde_json::json!({"name": "max_k", "dtype": "int64", "shape": [],
            "device": "cpu:0"}),
        serde_json::json!({"name": "top_p", "dtype": "float32",
            "shape": ["batch_size"], "device": "gpu:0"}),
        serde_json::json!({"name": "min_top_p", "dtype": "float32", "shape": [],
            "device": "cpu:0"}),
    ]
}

/// The plan of the decoder whose input groups are `nodes`.
fn plan_over(nodes: serde_json::Value, outputs: Option<&engine_batch::Node>) -> DecoderPlan {
    let tree: engine_batch::Node = serde_json::from_value(nodes).expect("the decoder's inputs");
    plan_of_tree(&tree, outputs)
}

/// The plan of the decoder whose input tree is `tree`.
fn plan_of_tree(tree: &engine_batch::Node, outputs: Option<&engine_batch::Node>) -> DecoderPlan {
    let dims = (engine_batch::tree::leaves(tree).into_iter())
        .flat_map(|(_, tensor)| tensor.shape.clone())
        .filter_map(|dim| match dim {
            engine_batch::Dim::Symbolic(name) => Some((name, 64)),
            engine_batch::Dim::Static(_) => None,
        })
        .collect();
    DecoderPlan::gathering(
        tree,
        outputs,
        &dims,
        &crate::artifact::decoder_plan::Resources {
            data_parallel_degree: 1,
            n_devices: 1,
            compute: engine_batch::Compute::Gpus,
        },
        Some(LogitRows::Last),
    )
    .expect("the plan")
}

/// The plan of a two-device decoder that takes `regions` beside its ragged
/// batch, or `None` for one whose collectives read no regions.
fn collective_plan_of(regions: Option<serde_json::Value>) -> Result<DecoderPlan, String> {
    let mut groups = vec![serde_json::json!(
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
        ]}
    )];
    groups.extend(regions);
    let tree: engine_batch::Node =
        serde_json::from_value(serde_json::Value::Array(groups)).expect("the decoder's inputs");
    let dims = [
        ("total_seq_len".to_owned(), 64),
        ("rows".to_owned(), 9),
        ("return_n_logits".to_owned(), 1),
    ]
    .into();
    DecoderPlan::new(
        &tree,
        None,
        &dims,
        &crate::artifact::decoder_plan::Resources {
            data_parallel_degree: 1,
            n_devices: 2,
            compute: engine_batch::Compute::Gpus,
        },
    )
}

/// The plan of a two-device decoder whose collectives read their group's
/// regions, or read none.
fn collective_plan(reads_regions: bool) -> DecoderPlan {
    let regions = reads_regions
        .then(|| crate::artifact::test_fixtures::collective_regions_group(2, "uint8", |d| d));
    collective_plan_of(regions).expect("the plan")
}

/// A region the engine cannot wrap as its device's bytes refuses the plan:
/// one of another dtype, or one listed for a device it does not live on.
#[test]
fn a_collective_region_must_be_its_devices_bytes() {
    use crate::artifact::test_fixtures::collective_regions_group as group;
    let why = collective_plan_of(Some(group(2, "int32", |d| d))).expect_err("int32 regions");
    assert!(
        why.contains("collective_regions.data.0") && why.contains("rank-1 uint8 bytes"),
        "{why}"
    );
    let why = collective_plan_of(Some(group(2, "uint8", |d| 1 - d))).expect_err("swapped devices");
    assert!(
        why.contains("collective_regions.data.0") && why.contains("device 0's region"),
        "{why}"
    );
}

/// A loaded artifact holding `graphs`, removed from disk once read.
fn artifact_of(test: &str, graphs: &[(&str, &[u8])]) -> PipelineArtifact {
    let dir = write_artifact(&temp_artifact(test), graphs, &serde_json::json!({}));
    let artifact = PipelineArtifact::load(&dir).expect("load artifact");
    std::fs::remove_dir_all(&dir).expect("remove artifact");
    artifact
}

/// The artifact's `collective_init` graph runs once whenever the artifact
/// records it. A decoder that reads collective regions gets them from that
/// run; one that reads none gets no regions, and nothing is wrapped.
#[test]
fn collective_regions_come_from_one_run_of_collective_init() {
    let with_init = artifact_of(
        "collective-init",
        &[
            ("decoder", b"decoder mef"),
            ("sampler", b"sampler mef"),
            ("collective_init", b"collective init mef"),
        ],
    );
    let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
    crate::artifact::test_fixtures::install_collective_init_outputs(&rt, 2);
    assert!(
        collective_regions(&mut rt, &with_init, &collective_plan(false), 2)
            .expect("no regions to read")
            .is_none()
    );
    assert_eq!(rt.load_mef_calls().len(), 1);
    assert_eq!(rt.execute_model_with_calls().len(), 1);
    assert!(rt.wrap_device_memory_calls().is_empty());

    let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
    crate::artifact::test_fixtures::install_collective_init_outputs(&rt, 2);
    let regions = collective_regions(&mut rt, &with_init, &collective_plan(true), 2)
        .expect("the group's regions")
        .expect("a decoder that reads them");
    assert_eq!(regions.devices(), 2);
    let loaded = rt.load_mef_calls();
    assert_eq!(loaded.len(), 1);
    assert!(
        loaded[0].ends_with("collective_init/model.mef"),
        "{loaded:?}"
    );
    assert_eq!(rt.execute_model_with_calls().len(), 1);
    assert_eq!(rt.wrap_device_memory_calls().len(), 6);
}

/// An artifact with no `collective_init` graph runs none, and boots unless
/// its decoder reads collective regions.
#[test]
fn an_artifact_without_collective_init_runs_none() {
    let without = artifact_of("collective-init-absent", &graphs());
    let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
    assert!(
        collective_regions(&mut rt, &without, &collective_plan(false), 2)
            .expect("nothing to set up")
            .is_none()
    );
    assert!(rt.load_mef_calls().is_empty());
}

/// When the devices' collectives set up no group with regions, the graph
/// reports all zeros: the boot goes on for a decoder that reads no regions,
/// and refuses one that reads them.
#[test]
fn collective_init_without_a_group_refuses_only_a_decoder_that_reads_regions() {
    let with_init = artifact_of(
        "collective-init-no-group",
        &[
            ("decoder", b"decoder mef"),
            ("collective_init", b"collective init mef"),
        ],
    );
    let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
    crate::artifact::test_fixtures::install_collective_init_without_group(&rt, 2);
    assert!(
        collective_regions(&mut rt, &with_init, &collective_plan(false), 2)
            .expect("the collectives set themselves up")
            .is_none()
    );
    assert_eq!(rt.execute_model_with_calls().len(), 1);

    let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
    crate::artifact::test_fixtures::install_collective_init_without_group(&rt, 2);
    let Err(why) = collective_regions(&mut rt, &with_init, &collective_plan(true), 2) else {
        panic!("no group holds the regions the decoder reads");
    };
    assert!(why.contains("set up no group with regions"), "{why}");
}

/// A decoder that reads collective regions from an artifact with no
/// `collective_init` graph, or whose regions the driver cannot wrap, refuses
/// the boot.
#[test]
fn collective_regions_without_their_graph_or_their_memory_refuse_the_boot() {
    let without = artifact_of("collective-init-missing", &graphs());
    let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
    let Err(why) = collective_regions(&mut rt, &without, &collective_plan(true), 2) else {
        panic!("no graph sets the group up");
    };
    assert!(why.contains("records no collective_init graph"), "{why}");
    assert!(rt.load_mef_calls().is_empty());

    let with_init = artifact_of(
        "collective-init-unwrapped",
        &[
            ("decoder", b"decoder mef"),
            ("collective_init", b"collective init mef"),
        ],
    );
    crate::artifact::test_fixtures::install_collective_init_outputs(&rt, 2);
    rt.fail_next_device_memory_wraps(1);
    let Err(why) = collective_regions(&mut rt, &with_init, &collective_plan(true), 2) else {
        panic!("an empty wrap refuses the boot");
    };
    assert!(
        why.contains("its collective init failed: cannot wrap device 0's data region"),
        "{why}"
    );
}

/// A speculative artifact overlaps its steps on the chain, its
/// draft sampling its proposals or not: each step's distributions stay in
/// its own output for the step that verifies them.
#[test]
fn overlap_serves_a_speculative_artifact_whose_draft_samples() {
    let speculative = |proposal: DraftProposal| EngineSpeculativeConfig {
        speculative_method: "mtp".into(),
        num_speculative_tokens: 3,
        draft_query_len: 1,
        proposer: Proposer::Sequential,
        verify_widths: vec![3],
        mixed_verify_width: None,
        draft_proposal: proposal,
        acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
        reasoning_parser: None,
        verify_takes_prefill_rows: false,
        verify_commits_long_rows: false,
        successor_replay: false,
        per_row_verify: false,
        adaptive_verify_widths: None,
        adaptive_verify_min_batch_size: None,
        drafter_checkpoint: false,
        synthetic_acceptance_length: None,
    };
    assert_eq!(
        overlap_blocker(Some(&speculative(DraftProposal::Argmax)), &spec_plan(false)),
        None
    );
    assert_eq!(
        overlap_blocker(Some(&speculative(DraftProposal::Sampled)), &spec_plan(true)),
        None
    );
}

/// The KV memory plan counts one widest step of a sampled draft's
/// distributions, on the device they live on, beside the forward's own:
/// the step in flight's, which the step behind it reads. It counts a
/// watermark's state once per seat, since each seated request can hold the
/// copy of a different step, the last one that ran it.
#[test]
fn the_memory_plan_counts_draft_distributions_once_and_watermark_state_per_seat() {
    assert_eq!(carried_layouts(&spec_plan(false), 3), Ok(Vec::new()));
    let plan = spec_plan(true);
    let layouts = carried_layouts(&plan, 3).expect("a layout this path carries");
    let [layout] = layouts.as_slice() else {
        panic!("one store of a sampled draft's distributions: {layouts:?}");
    };
    let layout = *layout;
    // `spec_plan` declares [batch_size, k, 32] float32, batch_size at most 64.
    assert_eq!(
        layout,
        CarriedLayout {
            carry: Carry::DraftProbs,
            slot: (plan.inputs.iter())
                .position(|slot| slot.field == Field::DraftProbs)
                .expect("the draft distributions input"),
            row_bytes: 3 * 32 * 4,
            max_rows: 64,
            device: 0,
        }
    );
    assert_eq!(layout.max_bytes(), 64 * 3 * 32 * 4);
    let state = CarriedLayout {
        carry: Carry::Watermark,
        row_bytes: 8 * 4,
        ..layout
    };
    let mut ledger = Ledger::new(1);
    claim_held_carried(&mut ledger, &[layout, state], 5);
    let claimed: Vec<_> = (ledger.claims().iter())
        .map(|claim| (claim.device, claim.bytes))
        .collect();
    assert_eq!(
        claimed,
        [(Some(0), 64 * 3 * 32 * 4), (Some(0), 5 * 64 * 8 * 4)]
    );
}

/// The feed reads the step in flight's three outputs as the helper
/// declares them, so a graph that emits them otherwise keeps verify
/// steps synchronous rather than failing its first fed step.
#[test]
fn a_feed_refuses_outputs_the_helper_does_not_declare() {
    let plan = |accepted: &str, tokens_device: &str, drafts: &serde_json::Value| {
        plan_with_outputs(
            false,
            false,
            Some(&outputs(accepted, tokens_device, "int32", drafts)),
        )
    };
    let rows = || serde_json::json!(["batch_size", "k"]);
    assert_eq!(check_feed_sources(&plan("int64", "gpu:0", &rows())), Ok(()));
    let narrow = check_feed_sources(&plan("int32", "gpu:0", &rows()))
        .expect_err("the helper reads int64 accepted counts");
    assert!(narrow.contains("num_accepted"), "{narrow}");
    let elsewhere = check_feed_sources(&plan("int64", "gpu:1", &rows()))
        .expect_err("the helper reads device 0");
    assert!(elsewhere.contains("next_tokens"), "{elsewhere}");
    let flat = check_feed_sources(&plan("int64", "gpu:0", &serde_json::json!(["n"])))
        .expect_err("the helper reads a row of drafts");
    assert!(flat.contains("rank-2"), "{flat}");
    let unrecorded = check_feed_sources(&spec_plan(false))
        .expect_err("a graph that records no outputs cannot be checked");
    assert!(unrecorded.contains("num_accepted"), "{unrecorded}");
    // Draft tokens leave the graph as int32; an int64 graph is refused.
    let int64_drafts = plan_with_outputs(
        false,
        false,
        Some(&outputs("int64", "gpu:0", "int64", &rows())),
    );
    let refused = check_feed_sources(&int64_drafts).expect_err("the helper reads int32 drafts");
    assert!(refused.contains("next_draft_tokens"), "{refused}");
}

/// A fused speculative graph's three outputs: the accepted counts at
/// `accepted`, the next tokens on `tokens_device`, and drafts of `drafts`
/// dtype and `shape`.
fn outputs(
    accepted: &str,
    tokens_device: &str,
    drafts: &str,
    shape: &serde_json::Value,
) -> engine_batch::Node {
    serde_json::from_value(serde_json::json!([
        {"name": "spec", "kind": "spec_decode_outputs", "children": [
            {"name": "num_accepted", "dtype": accepted,
                "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "next_tokens", "dtype": "int32",
                "shape": ["batch_size"], "device": tokens_device},
            {"name": "next_draft_tokens", "dtype": drafts,
                "shape": shape, "device": "gpu:0"}
        ]}
    ]))
    .expect("the decoder's outputs")
}

/// A data-parallel speculative decoder over `devices` devices and
/// `replicas` replicas, with one KV group whose cache lengths each device
/// takes, its drafts emitted at `drafts`, and the replica row bounds when
/// `splits`.
fn data_parallel_plan(
    devices: usize,
    replicas: usize,
    splits: bool,
    drafts: &str,
    signals: usize,
) -> DecoderPlan {
    let mut batch = vec![
        serde_json::json!({"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"],
            "device": "gpu:0"}),
        serde_json::json!({"name": "row_offsets", "dtype": "uint32", "shape": ["rows"],
            "device": "gpu:0"}),
        serde_json::json!({"name": "return_n_logits", "dtype": "int64",
            "shape": ["return_n_logits"], "device": "cpu:0"}),
    ];
    if splits {
        batch.push(
            serde_json::json!({"name": "data_parallel_splits", "dtype": "int64",
            "shape": [replicas + 1], "device": "cpu:0"}),
        );
    }
    let kv: Vec<serde_json::Value> = (0..devices)
        .map(|d| {
            let gpu = format!("gpu:{d}");
            serde_json::json!([
                {"name": "kv_blocks", "dtype": "bfloat16", "shape": ["pages", 2, 4, 128, 8, 128],
                 "device": gpu, "buffer": true},
                {"name": "cache_lengths", "dtype": "uint32", "shape": ["replica_rows"],
                 "device": gpu},
                {"name": "lookup_table", "dtype": "uint32", "shape": ["replica_rows", "max_pages"],
                 "device": gpu},
                {"name": "max_prompt_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
                {"name": "max_cache_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
                {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"}
            ])
        })
        .collect();
    let spec = serde_json::json!([
        {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", "k"],
            "device": "gpu:0"},
        {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
        {"name": "temperature", "dtype": "float32", "shape": ["batch_size"],
            "device": "gpu:0"},
        {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
        {"name": "max_k", "dtype": "int64", "shape": [1], "device": "cpu:0"},
        {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
        {"name": "min_top_p", "dtype": "float32", "shape": [1], "device": "cpu:0"}
    ]);
    let mut groups = serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": batch},
        {"name": "kv", "kind": "paged_kv", "children": kv},
        {"name": "spec", "kind": "spec_decode", "children": spec}
    ]);
    if signals > 0 {
        let buffers: Vec<serde_json::Value> = (0..signals)
            .map(|d| {
                serde_json::json!([{"name": "signal", "dtype": "uint8", "shape": [64],
                    "device": format!("gpu:{d}"), "buffer": true}])
            })
            .collect();
        groups.as_array_mut().expect("a list of groups").push(
            serde_json::json!({"name": "signals", "kind": "tp_signals", "children": buffers}),
        );
    }
    let tree: engine_batch::Node = serde_json::from_value(groups).expect("the decoder's inputs");
    let outputs = outputs(
        "int64",
        "gpu:0",
        drafts,
        &serde_json::json!(["batch_size", "k"]),
    );
    let dims = (engine_batch::tree::leaves(&tree).into_iter())
        .flat_map(|(_, tensor)| tensor.shape.clone())
        .filter_map(|dim| match dim {
            engine_batch::Dim::Symbolic(name) => Some((name, 64)),
            engine_batch::Dim::Static(_) => None,
        })
        .collect();
    DecoderPlan::new(
        &tree,
        Some(&outputs),
        &dims,
        &crate::artifact::decoder_plan::Resources {
            data_parallel_degree: replicas,
            n_devices: devices,
            compute: engine_batch::Compute::Gpus,
        },
    )
    .expect("the plan")
}

/// Overlap refuses a sampler its graph places on the host, and leaves a
/// device sampler and a synchronous engine alone.
#[test]
fn overlap_refuses_a_host_sampler_at_boot() {
    let dir = engine_core::pipeline_artifact::test_support::write_serving_decoder(
        &temp_artifact("overlap-host-sampler"),
        8,
        3,
        16,
    );
    let device = PipelineArtifact::load(&dir).expect("load artifact");
    engine_core::pipeline_artifact::test_support::set_in_layouts(
        &dir,
        "sampler",
        &engine_core::pipeline_artifact::test_support::host_sampler_layouts(false),
    );
    let host = PipelineArtifact::load(&dir).expect("load artifact");
    std::fs::remove_dir_all(&dir).expect("remove artifact");

    assert_eq!(host_sampler_overlap_refusal(true, &device), None);
    assert_eq!(host_sampler_overlap_refusal(false, &host), None);
    let why = host_sampler_overlap_refusal(true, &host).expect("refused");
    assert!(
        why.contains("host") && why.contains("--no-overlap"),
        "{why}"
    );
}

/// Under overlap, named or defaulted on, a decoder overlap cannot feed and
/// a feed helper that does not serve the decoder each refuse the boot,
/// rather than leaving steps to run synchronously.
#[test]
fn overlap_refuses_what_it_cannot_run_instead_of_running_synchronously() {
    let fed = fed_plan(false);
    assert_eq!(overlap_refusal(true, None, &fed), None);
    let mut tokenless = fed.clone();
    tokenless.inputs.retain(|slot| slot.field != Field::Tokens);
    assert_eq!(overlap_refusal(false, None, &tokenless), None);
    let why = overlap_refusal(true, None, &tokenless).expect("refused");
    assert!(
        why.contains("takes 0 token inputs") && why.contains("--no-overlap"),
        "{why}"
    );
}

/// A data-parallel decoder takes the DP build of the feed, named for its
/// replica count and KV groups, when its replicas split its devices
/// evenly and it takes the row bounds the feed slices by; otherwise its
/// the feed does not serve it and the boot says why. A decoder with a signal
/// buffer on each of several devices takes the build that broadcasts over
/// them.
#[test]
fn a_data_parallel_decoder_takes_the_dp_feed_of_its_replica_split() {
    let config = |replicas| EngineConfig {
        parallel: ParallelConfig {
            dp: replicas,
            ..ParallelConfig::default()
        },
        speculative: Some(EngineSpeculativeConfig {
            speculative_method: "mtp".into(),
            num_speculative_tokens: 3,
            draft_query_len: 1,
            proposer: Proposer::Sequential,
            verify_widths: vec![3],
            mixed_verify_width: None,
            draft_proposal: DraftProposal::Argmax,
            acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
            reasoning_parser: None,
            verify_takes_prefill_rows: false,
            verify_commits_long_rows: false,
            successor_replay: false,
            per_row_verify: false,
            adaptive_verify_widths: None,
            adaptive_verify_min_batch_size: None,
            drafter_checkpoint: false,
            synthetic_acceptance_length: None,
        }),
        ..engine()
    };
    let feed = spec_feed_geometry(&config(2), &data_parallel_plan(4, 2, true, "int32", 0), 4)
        .expect("an even split that takes its row bounds");
    assert_eq!(feed, SpecFeed::artifact(2 + 4, 2, false));
    assert_eq!(check_destinations(&feed, Some(2 + 4)), Ok(()));
    assert_eq!(
        check_feed(&feed, |name| (name == feed.submodel).then_some(6 + 4 + 2)),
        Ok(())
    );
    let unbounded = check_feed(&feed, |_| Some(6 + 4 + 1))
        .expect_err("the helper takes the token offsets and the replica bounds");
    assert!(unbounded.contains("re-export"), "{unbounded}");

    spec_feed_geometry(&config(4), &data_parallel_plan(4, 4, true, "int32", 0), 4)
        .expect("the helper reads int32 drafts");

    let unsplit = spec_feed_geometry(&config(2), &data_parallel_plan(4, 2, false, "int32", 0), 4)
        .expect_err("no row bounds to slice by");
    assert!(unsplit.contains("replica row bounds"), "{unsplit}");

    // A decoder with a signal buffer per device takes the feed that
    // broadcasts over them; one with only some has none the feed can use.
    let broadcast = spec_feed_geometry(&config(2), &data_parallel_plan(4, 2, true, "int32", 4), 4)
        .expect("a signal buffer per device");
    assert_eq!(
        broadcast,
        SpecFeed::artifact(2 + 4, 2, false).with_signals(4)
    );
    let partial = spec_feed_geometry(&config(2), &data_parallel_plan(4, 2, true, "int32", 2), 4)
        .expect_err("signal buffers on two of four devices");
    assert!(partial.contains("signal buffers"), "{partial}");
    let single = spec_feed_geometry(&config(1), &data_parallel_plan(1, 1, true, "int32", 1), 1)
        .expect("one device's signal buffer");
    assert_eq!(single.signals, 0, "one device has no peer to broadcast to");
    let uneven = spec_feed_geometry(&config(3), &data_parallel_plan(4, 3, true, "int32", 0), 4)
        .expect_err("three replicas over four devices");
    assert!(uneven.contains("evenly"), "{uneven}");
}

/// A one-device KV tree of `what` kind (`mha`, `mla`, or `hybrid`: MHA
/// beside a recurrent state), as its artifact records it, and the decoder
/// input groups the KV tree feeds it, in its order.
fn feed_tree(what: &str) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
    use engine_core::pipeline_artifact::test_support::mha_cache;
    use serde_json::json;

    let input = |name: &str, dtype: &str, shape: serde_json::Value, device: &str| json!({"name": name, "dtype": dtype, "shape": shape, "device": device});
    let paged = |latent: bool| {
        let mut inputs = vec![
            json!({"name": "kv_blocks", "dtype": "bfloat16",
                "shape": ["pages", 2, 2, 128, 1, 128], "device": "gpu:0", "buffer": true}),
            input("cache_lengths", "uint32", json!(["batch_size"]), "gpu:0"),
            input(
                "lookup_table",
                "uint32",
                json!(["batch_size", "max_pages"]),
                "gpu:0",
            ),
            input("max_prompt_length", "uint32", json!([1]), "cpu:0"),
            input("max_cache_length", "uint32", json!([1]), "cpu:0"),
            input("page_stride", "int64", json!([1]), "cpu:0"),
        ];
        if latent {
            inputs.extend([
                input("attention_dispatch_metadata", "int64", json!([6]), "gpu:0"),
                input("mla_num_partitions", "int64", json!([1]), "cpu:0"),
            ]);
        } else {
            inputs.push(input(
                "attention_dispatch_metadata",
                "int64",
                json!([4]),
                "cpu:0",
            ));
        }
        inputs.push(input("mixed_step_split", "uint32", json!([7]), "cpu:0"));
        json!({"name": "kv.attn", "kind": "paged_kv", "children": [inputs]})
    };
    match what {
        "mha" => (vec![mha_cache("attn", 2)], vec![paged(false)]),
        "mla" => (
            vec![json!({"kind": "mla", "name": "attn", "dtype": "bfloat16",
                "num_layers": 2, "num_q_heads": 64, "head_dim": 512, "v_head_dim": null,
                "window_size": null, "slots_per_page": 128, "sparse_indices_stride": null,
                "sparse_kv_form": null, "stride_alignment": null, "scratch": false,
                "kvcache_quant_config": null, "speculative_method": null,
                "num_draft_tokens": 0,
                "leaves": [{"leaf_id": "attn.full_group", "group": "full",
                    "window_size": null, "bytes_per_page": 2 * 128 * 512 * 2,
                    "stride_alignment": null}]})],
            vec![paged(true)],
        ),
        "hybrid" => (
            vec![
                mha_cache("attn", 2),
                json!({"kind": "recurrent", "name": "state",
                    "checkpoint_slots": 0, "regions": [{"leaf_id": "state.conv", "num_layers": 2,
                        "row_shape": [8, 3], "dtype": "bfloat16",
                          "scratch": false, "checkpoint": "none"}],
                    "leaves": [{"leaf_id": "state.conv", "group": "recurrent",
                        "window_size": null, "bytes_per_page": 2 * 8 * 3 * 2,
                        "stride_alignment": null}]}),
            ],
            vec![
                paged(false),
                json!({"name": "kv.state", "kind": "recurrent_state", "children": [[[
                    json!({"name": "pool", "dtype": "bfloat16",
                        "shape": ["pool_rows", 2, 8, 3], "device": "gpu:0", "buffer": true}),
                    input("live_row_ids", "uint32", json!([2, "batch_size"]), "gpu:0"),
                ]]]}),
            ],
        ),
        _ => unreachable!("no {what} tree"),
    }
}

/// The input set the KV tree of `caches` stages for `plan` on one device,
/// with the runtime and the cache a step stages through.
fn feed_inputs(
    caches: &[serde_json::Value],
    plan: &DecoderPlan,
) -> (PlannedInputSet, FakeBridge, UnifiedKv) {
    let layout: KVCacheLayout =
        serde_json::from_value(serde_json::json!({"page_size": 128, "caches": caches}))
            .expect("layout");
    let bounds = LayoutBounds {
        n_devices: 1,
        data_parallel_degree: 1,
        max_seq_len: 512,
        max_batch_size: 16,
        prefix_caching: false,
        image_row_bytes: None,
        draft_query_len: 0,
    };
    let cache = UnifiedKvCache::from_layout(&layout, &bounds, 256 << 20).expect("the layout plans");
    let mut rt = FakeBridge::new().with_host_pads();
    cache.allocate(&mut rt).expect("the fake arena allocates");
    let kv = UnifiedKv::new(cache);
    let inputs =
        PlannedInputSet::new(16, 0, plan, &mut rt, &kv, None, false).expect("bound from the plan");
    (inputs, rt, kv)
}

/// The verify feed reads nothing about the attention kind, as MAX
/// Serve's `RealizeFutureTokenProcessor` does not: over an MHA tree, a
/// dense MLA tree, and an attention plus recurrent-state hybrid, each
/// decoder also taking the batch's context length, the boot checks the
/// same geometry, and the input set the KV tree's leaves stage offers the
/// feed the same destinations: the tokens, the drafts, and the one
/// attention group's cache lengths. Every per-cache input is the leaf's.
#[test]
fn the_feed_is_the_same_over_mha_mla_and_hybrid_trees() {
    use serde_json::json;

    let speculative = EngineConfig {
        speculative: Some(EngineSpeculativeConfig {
            speculative_method: "mtp".into(),
            num_speculative_tokens: 3,
            draft_query_len: 1,
            proposer: Proposer::Sequential,
            verify_widths: vec![3],
            mixed_verify_width: None,
            draft_proposal: DraftProposal::Argmax,
            acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
            reasoning_parser: None,
            verify_takes_prefill_rows: false,
            verify_commits_long_rows: false,
            successor_replay: false,
            per_row_verify: false,
            adaptive_verify_widths: None,
            adaptive_verify_min_batch_size: None,
            drafter_checkpoint: false,
            synthetic_acceptance_length: None,
        }),
        ..engine()
    };
    let input = |name: &str, dtype: &str, shape: serde_json::Value, device: &str| json!({"name": name, "dtype": dtype, "shape": shape, "device": device});
    let outputs: engine_batch::Node = serde_json::from_value(json!([
        {"name": "spec", "kind": "spec_decode_outputs", "children": [
            input("num_accepted", "int64", json!(["batch_size"]), "gpu:0"),
            input("next_tokens", "int32", json!(["batch_size"]), "gpu:0"),
            input("next_draft_tokens", "int32", json!(["batch_size", "k"]), "gpu:0"),
        ]}
    ]))
    .expect("the decoder's outputs");
    for what in ["mha", "mla", "hybrid"] {
        let (caches, kv) = feed_tree(what);
        let mut nodes = vec![
            json!({"name": "batch", "kind": "ragged_batch", "children": [
                input("tokens", "int64", json!(["total_seq_len"]), "gpu:0"),
                input("row_offsets", "uint32", json!(["rows"]), "gpu:0"),
                input("return_n_logits", "int64", json!(["return_n_logits"]), "cpu:0"),
            ]}),
            json!({"name": "context", "kind": "batch_context", "children": [
                input("length", "int32", json!([1]), "cpu:0"),
            ]}),
            json!({"name": "spec", "kind": "spec_decode", "children": spec_leaves()}),
        ];
        nodes.extend(kv);
        let plan = plan_over(json!(nodes), Some(&outputs));
        let (inputs, ..) = feed_inputs(&caches, &plan);
        let feed =
            spec_feed_geometry(&speculative, &plan, 1).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(feed, SpecFeed::artifact(3, 1, false), "{what}");
        assert_eq!(
            check_destinations(&feed, inputs.feed_destination_count(false)),
            Ok(()),
            "{what}"
        );
    }
}

/// The load gate's count, a staged step's views and the feed's destinations agree under
/// either sidecar flag, and the boot refuses a plan and sidecar that disagree on the scores.
#[test]
fn the_offered_count_and_the_feed_agree_on_the_scores_view() {
    use serde_json::json;

    let input = |name: &str, dtype: &str, shape: serde_json::Value, device: &str| json!({"name": name, "dtype": dtype, "shape": shape, "device": device});
    let outputs: engine_batch::Node = serde_json::from_value(json!([
        {"name": "spec", "kind": "spec_decode_outputs", "children": [
            input("num_accepted", "int64", json!(["batch_size"]), "gpu:0"),
            input("next_tokens", "int32", json!(["batch_size"]), "gpu:0"),
            input("next_draft_tokens", "int32", json!(["batch_size", "k"]), "gpu:0"),
        ]}
    ]))
    .expect("the decoder's outputs");
    let (caches, kv) = feed_tree("mha");
    // A per-row verify's plan declares its scores at the sidecar's
    // static width.
    let plan_of = |scores: bool| {
        let mut spec = spec_leaves();
        if scores {
            spec.push(input(
                "draft_scores",
                "float32",
                json!(["batch_size", 3]),
                "gpu:0",
            ));
        }
        let mut nodes = vec![
            json!({"name": "batch", "kind": "ragged_batch", "children": [
                input("tokens", "int64", json!(["total_seq_len"]), "gpu:0"),
                input("row_offsets", "uint32", json!(["rows"]), "gpu:0"),
                input("return_n_logits", "int64", json!(["return_n_logits"]), "cpu:0"),
            ]}),
            json!({"name": "context", "kind": "batch_context", "children": [
                input("length", "int32", json!([1]), "cpu:0"),
            ]}),
            json!({"name": "spec", "kind": "spec_decode", "children": spec}),
        ];
        nodes.extend(kv.iter().cloned());
        plan_over(json!(nodes), Some(&outputs))
    };
    let engine = |per_row_verify: bool| EngineConfig {
        speculative: Some(EngineSpeculativeConfig {
            speculative_method: "mtp".into(),
            num_speculative_tokens: 3,
            draft_query_len: 1,
            proposer: Proposer::Sequential,
            verify_widths: vec![3],
            mixed_verify_width: None,
            draft_proposal: DraftProposal::Argmax,
            acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
            reasoning_parser: None,
            verify_takes_prefill_rows: false,
            verify_commits_long_rows: false,
            successor_replay: false,
            per_row_verify,
            adaptive_verify_widths: None,
            adaptive_verify_min_batch_size: None,
            drafter_checkpoint: false,
            synthetic_acceptance_length: None,
        }),
        ..engine()
    };

    for per_row_verify in [false, true] {
        let plan = plan_of(per_row_verify);
        let (mut inputs, mut rt, unified) = feed_inputs(&caches, &plan);
        let feed =
            spec_feed_geometry(&engine(per_row_verify), &plan, 1).expect("the artifact geometry");
        assert_eq!(feed, SpecFeed::artifact(3, 1, per_row_verify));
        assert_eq!(
            inputs.feed_destination_count(per_row_verify),
            Some(feed.destinations()),
            "per_row_verify {per_row_verify}: the offered count"
        );
        let step = crate::artifact::executor::tests::verify_step(&unified, 1, &[1], &[[1, 2, 3]]);
        inputs.update(&mut rt, &step);
        assert_eq!(
            inputs.feed_destinations().map(|d| d.len()),
            Some(feed.destinations()),
            "per_row_verify {per_row_verify}: the staged views"
        );
    }

    let refusal = speculation_asked(
        engine(false).speculative.as_ref(),
        &layout(false),
        &plan_of(true),
        &settings(),
    )
    .expect_err("a score-declaring plan under a plain sidecar must refuse");
    assert!(
        refusal.contains("does not record per_row_verify"),
        "{refusal}"
    );
    let refusal = speculation_asked(
        engine(true).speculative.as_ref(),
        &layout(false),
        &plan_of(false),
        &settings(),
    )
    .expect_err("a per-row sidecar over a plan without draft_scores must refuse");
    assert!(refusal.contains("takes no draft_scores input"), "{refusal}");
}

/// A verify step overlaps only behind a feed that is this geometry's: a
/// decoder the feed cannot write, or a helper of another name or arity,
/// keeps context-only overlap and says why.
#[test]
fn a_feed_for_another_geometry_keeps_verify_steps_synchronous() {
    let speculative = EngineConfig {
        speculative: Some(EngineSpeculativeConfig {
            speculative_method: "mtp".into(),
            num_speculative_tokens: 3,
            draft_query_len: 1,
            proposer: Proposer::Sequential,
            verify_widths: vec![3],
            mixed_verify_width: None,
            draft_proposal: DraftProposal::Argmax,
            acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
            reasoning_parser: None,
            verify_takes_prefill_rows: false,
            verify_commits_long_rows: false,
            successor_replay: false,
            per_row_verify: false,
            adaptive_verify_widths: None,
            adaptive_verify_min_batch_size: None,
            drafter_checkpoint: false,
            synthetic_acceptance_length: None,
        }),
        ..engine()
    };
    // The context length is a bound the staging widens, so the check goes on to the
    // cache lengths; the fixture's decoder takes none.
    for plan in [plan_of(false, true), spec_plan(false)] {
        let why = spec_feed_geometry(&speculative, &plan, 1).expect_err("no cache-length inputs");
        assert!(why.contains("cache-length"), "{why}");
    }

    let feed = SpecFeed::artifact(8, 1, false);
    assert_eq!(check_destinations(&feed, Some(8)), Ok(()));
    let unstaged = check_destinations(&feed, None).expect_err("the inputs are not staged");
    assert!(unstaged.contains("device 0"), "{unstaged}");
    let short = check_destinations(&feed, Some(7)).expect_err("a cache-length view is missing");
    assert!(short.contains("7 staged inputs, not the 8"), "{short}");
    let declares = |inputs| move |asked: &str| (asked == "overlap_feed").then_some(inputs);
    assert_eq!(check_feed(&feed, declares(14)), Ok(()));
    let wrong_arity = check_feed(&feed, declares(13)).expect_err("another body");
    assert!(
        wrong_arity.contains("re-export the artifact"),
        "{wrong_arity}"
    );
    let missing = check_feed(&feed, |_| None).expect_err("no helper role");
    assert!(missing.contains("overlap_feed"), "{missing}");
}

/// A one-device decoder the feed can write: its tokens, one paged
/// cache's lengths and its drafts, with the three outputs the feed
/// reads, and 3-axis positions when `positions`.
fn fed_plan(positions: bool) -> DecoderPlan {
    let mut nodes = serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}
        ]},
        {"name": "kv", "kind": "paged_kv", "children": [[
            {"name": "kv_blocks", "dtype": "bfloat16", "shape": ["pages", 2, 32, 128, 8, 128],
             "device": "gpu:0", "buffer": true},
            {"name": "cache_lengths", "dtype": "uint32", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "lookup_table", "dtype": "uint32", "shape": ["batch_size", "max_pages"],
             "device": "gpu:0"},
            {"name": "max_prompt_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "max_cache_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"},
            {"name": "attention_dispatch_metadata", "dtype": "int64", "shape": [4],
             "device": "cpu:0"},
            {"name": "mixed_step_split", "dtype": "uint32", "shape": [7], "device": "cpu:0"}
        ]]},
        {"name": "spec", "kind": "spec_decode", "children": spec_leaves()}
    ]);
    if positions {
        nodes
            .as_array_mut()
            .expect("a list")
            .push(serde_json::json!(
            {"name": "positions", "kind": "mrope_positions", "children": [
                {"name": "position_ids", "dtype": "int64", "shape": [3, "total_seq_len"],
                 "device": "gpu:0"}
            ]}));
    }
    let outputs: engine_batch::Node = serde_json::from_value(serde_json::json!([
        {"name": "spec", "kind": "spec_decode_outputs", "children": [
            {"name": "num_accepted", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "next_tokens", "dtype": "int32", "shape": ["batch_size"], "device": "gpu:0"},
            {"name": "next_draft_tokens", "dtype": "int32", "shape": ["batch_size", "k"],
             "device": "gpu:0"}
        ]}
    ]))
    .expect("the decoder's outputs");
    plan_over(nodes, Some(&outputs))
}

/// The overlap pairing gate: a per-row export's feed must be the
/// `_scores` build, and a ladder export's must trim; every mismatch refuses by name, never
/// serving wrong tokens. The counts the gate reads are the ones the
/// `_scores` names carry (the deliberate-break canaries pin the
/// generator's side): the scores destination and the prev-scores input,
/// two inputs past the plain build's.
#[test]
fn the_scores_build_counts_two_inputs_past_the_plain_build() {
    use engine_rt::spec_feed::SPEC_FEED_PREV_INPUTS;

    // The `_scores` pair is one destination (the scores buffer after the drafts) and
    // one previous-step input (the previous draft scores).
    let plain = SpecFeed::artifact(3, 1, false);
    let per_row = SpecFeed::artifact(3, 1, true);
    assert_eq!(per_row.expected_inputs, plain.expected_inputs + 2);
    assert_eq!(per_row.destinations(), plain.destinations() + 1);
    assert_eq!(per_row.scores_destination(), 2);
    assert_eq!(per_row.prev_scores_input(), per_row.destinations() + 3);
    assert_eq!(
        plain.expected_inputs,
        3 + SPEC_FEED_PREV_INPUTS + 2,
        "the plain build's count is the pre-flip one, with its offsets and bounds"
    );
    assert_eq!(per_row.submodel, "overlap_feed");

    // Flag off: no scores pair, the plain count and destinations.
    assert!(!plain.draft_scores);
    assert_eq!(plain.destinations(), 3);
}

/// The per-row artifact and its decoder's plan: a per-row speculative
/// boot's graph set, and the plan with the score pair's leaves.
fn per_row_feed_artifact(test: &str) -> (PathBuf, PipelineArtifact, DecoderPlan) {
    let mut engine_config = engine_config();
    let mut spec = speculative("greedy", "argmax");
    spec["per_row_verify"] = true.into();
    engine_config["speculative"] = spec;
    let dir = write_artifact(
        &temp_artifact(test),
        &[
            ("decoder", b"decoder mef" as &[u8]),
            ("spec_decoder", b"spec mef"),
            ("overlap_feed", b"feed mef"),
        ],
        &serde_json::json!({
            "engine_config": engine_config,
            "kv_cache": {"page_size": 128, "caches": [mha_cache("", 1)]},
        }),
    );
    let feed_layouts: Vec<serde_json::Value> = (0..11)
        .map(|_| engine_core::pipeline_artifact::test_support::layout("int64", 1, false))
        .collect();
    engine_core::pipeline_artifact::test_support::set_in_layouts(
        &dir,
        "overlap_feed",
        &feed_layouts,
    );
    let artifact = PipelineArtifact::load(&dir).expect("load the artifact");

    // The per-row plan the feed serves: the paged KV group's staged
    // cache lengths beside the spec group's score pair.
    let spec_leaves = serde_json::json!([
        {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", 3],
         "device": "gpu:0"},
        {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
        {"name": "temperature", "dtype": "float32", "shape": ["batch_size"],
         "device": "gpu:0"},
        {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
        {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
        {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
        {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"},
        {"name": "draft_scores", "dtype": "float32", "shape": ["batch_size", 3],
         "device": "gpu:0"},
        {"name": "draft_score_coeffs", "dtype": "float32", "shape": [4], "device": "gpu:0"}
    ]);
    let nodes = serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
        ]},
        {"name": "kv", "kind": "paged_kv", "children": [[
            {"name": "kv_blocks", "dtype": "bfloat16",
             "shape": ["pages", 2, 32, 128, 8, 128], "device": "gpu:0", "buffer": true},
            {"name": "cache_lengths", "dtype": "uint32", "shape": ["batch_size"],
             "device": "gpu:0"},
            {"name": "lookup_table", "dtype": "uint32", "shape": ["batch_size", "max_pages"],
             "device": "gpu:0"},
            {"name": "max_prompt_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "max_cache_length", "dtype": "uint32", "shape": [1], "device": "cpu:0"},
            {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"},
            {"name": "attention_dispatch_metadata", "dtype": "int64", "shape": [4],
             "device": "cpu:0"},
            {"name": "mixed_step_split", "dtype": "uint32", "shape": [7], "device": "cpu:0"}
        ]]},
        {"name": "spec", "kind": "spec_decode", "children": spec_leaves}
    ]);
    let outputs: engine_batch::Node = serde_json::from_value(serde_json::json!([
        {"name": "spec", "kind": "spec_decode_outputs", "children": [
            {"name": "num_accepted", "dtype": "int64", "shape": ["batch_size"],
             "device": "gpu:0"},
            {"name": "next_tokens", "dtype": "int32", "shape": ["batch_size"],
             "device": "gpu:0"},
            {"name": "next_draft_tokens", "dtype": "int32", "shape": ["batch_size", "k"],
             "device": "gpu:0"},
            {"name": "next_draft_scores", "dtype": "float32", "shape": ["batch_size", "k"],
             "device": "gpu:0"},
            {"name": "verify_lengths", "dtype": "int32", "shape": ["batch_size"],
             "device": "gpu:0"}
        ]}
    ]))
    .expect("the decoder's outputs");
    let plan = plan_over(nodes, Some(&outputs));
    (dir, artifact, plan)
}

/// The executor the boot's overlap path builds over `artifact` and
/// `plan`: a speculative sampler, its inputs staged.
fn per_row_feed_executor(
    test: &str,
    artifact: &PipelineArtifact,
    plan: &DecoderPlan,
) -> (ModelExecutor, FakeBridge) {
    let mut rt = FakeBridge::new().with_execute_recording();
    let (_, bounds) = crate::artifact::executor::tests::test_artifact(&format!("{test}-bounds"));
    let cache = UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 512 << 20)
        .expect("the layout plans");
    cache.allocate(&mut rt).expect("the fake arena allocates");
    let kv = UnifiedKv::new(cache);
    let inputs = crate::artifact::planned_input_set::PlannedInputSet::new(
        16, 0, plan, &mut rt, &kv, None, false,
    )
    .expect("bound from the plan");
    let weights_dir = temp_artifact(&format!("{test}-weights"));
    std::fs::create_dir_all(&weights_dir).expect("create the checkpoint dir");
    let header = b"{}";
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    std::fs::write(weights_dir.join("model.safetensors"), file).expect("write the checkpoint");
    let weights = engine_core::safetensors::WeightLoader::load(&weights_dir, str::to_owned)
        .expect("an empty checkpoint loads");
    let (model, tokens) = crate::artifact::model::Model::fake_spec(
        engine_core::ModelHandle::test_sentinel(3),
        crate::artifact::spec_decode::SpecDecoder::fake(3),
        weights,
    );
    let executor = ModelExecutor::new((model, tokens), None, inputs, None, kv.clone(), false);
    (executor, rt)
}

/// The per-row artifact, plan and executor the feed-wiring test boots.
fn per_row_feed_fixture(
    test: &str,
) -> (
    PathBuf,
    PipelineArtifact,
    DecoderPlan,
    ModelExecutor,
    FakeBridge,
) {
    let (dir, artifact, plan) = per_row_feed_artifact(test);
    let (executor, rt) = per_row_feed_executor(test, &artifact, &plan);
    (dir, artifact, plan, executor, rt)
}

/// The per-row feed wiring inside `overlap_speculative` offers the
/// `_scores` build's destinations: the plan's staged views plus the
/// sidecar flag's scores view, the count the load-time gate checks.
/// A boot that drops the flag offers one view fewer and the gate
/// refuses the helper the export recorded.
#[test]
fn the_per_row_feed_wires_the_scores_view_inside_overlap_speculative() {
    let (dir, artifact, plan, mut executor, mut rt) =
        per_row_feed_fixture("boot-per-row-feed-wiring");

    // The boot's own pass-through: the sidecar flag pairs the recorded helper, and a
    // boot that drops it refuses.
    let flag = |per_row_verify| Speculation {
        enabled: true,
        k: 3,
        per_row_verify,
        ..Speculation::default()
    };
    let overlap = ResolvedOverlap {
        feed_mef: artifact
            .graph(GraphRole::OverlapFeed)
            .and_then(|graph| graph.path().ok())
            .expect("the artifact records the feed helper"),
    };
    let shape = OverlapShape {
        devices: 1,
        max_batch_size: 16,
    };
    let dropped = overlap_speculative(
        &mut rt,
        &mut executor,
        &overlap,
        &artifact,
        &plan,
        &flag(false),
        false,
        shape,
    )
    .expect_err("a boot that drops the flag offers one view fewer");
    assert!(dropped.contains("not the 4 the helper writes"), "{dropped}");
    overlap_speculative(
        &mut rt,
        &mut executor,
        &overlap,
        &artifact,
        &plan,
        &flag(true),
        true,
        shape,
    )
    .expect("the per-row flag pairs the helper the export recorded");
    std::fs::remove_dir_all(&dir).expect("remove artifact");
}

/// The overlap pairing gate pairs a per-row boot with the `_scores`
/// builds and refuses every mismatch by helper name and count.
#[test]
fn the_overlap_pairing_gate_pairs_per_row_with_the_scores_builds() {
    let plain = SpecFeed::artifact(3, 1, false);
    let per_row = SpecFeed::artifact(3, 1, true);

    let declares = |submodel: &str, count: usize| {
        let submodel = submodel.to_owned();
        move |asked: &str| (asked == submodel).then_some(count)
    };

    // Per-row + helper WITHOUT `_scores`: the artifact records the
    // plain build's count, and the gate refuses BY NAME.
    let refused = check_feed(&per_row, declares("overlap_feed", plain.expected_inputs))
        .expect_err("a plain helper cannot feed a per-row boot");
    assert!(
        refused.contains("overlap_feed")
            && refused.contains(&format!(
                "not the {} this geometry feeds",
                per_row.expected_inputs
            )),
        "the refusal names the helper and the count it demands: {refused}"
    );
    // Per-row + the `_scores` feed: pairs.
    assert_eq!(
        check_feed(&per_row, declares("overlap_feed", per_row.expected_inputs)),
        Ok(())
    );
    // The inverse mismatch: a `_scores` helper under a plain boot refuses, as its
    // scatter would read an unstaged slot.
    let refused = check_feed(&plain, declares("overlap_feed", per_row.expected_inputs))
        .expect_err("a `_scores` helper cannot feed a plain boot");
    assert!(refused.contains("overlap_feed"), "{refused}");

    // The boundary the existing check_feed bounds: a count one off
    // either side is a named refusal, not wrong tokens.
    for count in [per_row.expected_inputs - 1, per_row.expected_inputs + 1] {
        let refused = check_feed(&per_row, declares("overlap_feed", count))
            .expect_err("a count mismatch refuses");
        assert!(refused.contains("overlap_feed"), "{refused}");
    }

    // check_destinations wants the scores destination: the input set stages the score
    // input beside the drafts.
    assert_eq!(
        check_destinations(&per_row, Some(per_row.destinations())),
        Ok(())
    );
    let short = check_destinations(&per_row, Some(plain.destinations()))
        .expect_err("a decoder without the scores view cannot feed the `_scores` build");
    assert!(
        short.contains(&format!(
            "{} staged inputs, not the {}",
            plain.destinations(),
            per_row.destinations()
        )),
        "{short}"
    );
}

/// Flag-off parity: a sidecar-less artifact's overlap resolves its one
/// feed, with none of the per-row pair armed. An artifact without the
/// feed refuses overlap and says to re-export it.
#[test]
fn a_sidecar_less_overlap_resolves_the_pairing_it_always_did() {
    let dir = write_artifact(
        &temp_artifact("boot-overlap-parity"),
        &[("overlap_feed", b"feed mef" as &[u8])],
        &serde_json::json!({
            "batch_processor": {"dims": {"d0": 16}},
        }),
    );
    let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
    let resolved =
        ResolvedOverlap::of(&artifact).expect("a sidecar-less artifact's overlap resolves");
    let mef = |role: &str| dir.join(format!("{role}/model.mef")).display().to_string();
    assert_eq!(resolved.feed_mef, mef("overlap_feed"));

    // A sidecar-less engine arms none of the per-row pair.
    let feed = spec_feed_geometry(&artifact.engine_config, &fed_plan(false), 1)
        .expect("the sidecar-less geometry serves");
    assert_eq!(feed, SpecFeed::artifact(3, 1, false));
    assert!(!feed.draft_scores);
    std::fs::remove_dir_all(&dir).expect("remove artifact");

    let dir = write_artifact(
        &temp_artifact("boot-overlap-no-feed"),
        &[("decoder", b"decoder mef" as &[u8])],
        &serde_json::json!({
            "batch_processor": {"dims": {"d0": 16}},
        }),
    );
    let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
    let why = ResolvedOverlap::of(&artifact).expect_err("no feed, no overlap");
    assert!(
        why.contains("overlap_feed") && why.contains("re-export it with the current `max export`"),
        "{why}"
    );
    std::fs::remove_dir_all(&dir).expect("remove artifact");
}

/// A decoder that takes 3-axis positions is fed by the build that
/// advances them, one destination more under its own name; any other
/// decoder keeps the plain build, so a helper that never writes
/// positions cannot feed one that reads them.
#[test]
fn a_decoder_that_takes_positions_is_fed_by_the_positions_build() {
    let speculative = EngineConfig {
        speculative: Some(EngineSpeculativeConfig {
            speculative_method: "mtp".into(),
            num_speculative_tokens: 3,
            draft_query_len: 1,
            proposer: Proposer::Sequential,
            verify_widths: vec![3],
            mixed_verify_width: None,
            draft_proposal: DraftProposal::Argmax,
            acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
            reasoning_parser: None,
            verify_takes_prefill_rows: false,
            verify_commits_long_rows: false,
            successor_replay: false,
            per_row_verify: false,
            adaptive_verify_widths: None,
            adaptive_verify_min_batch_size: None,
            drafter_checkpoint: false,
            synthetic_acceptance_length: None,
        }),
        ..engine()
    };
    assert_eq!(
        spec_feed_geometry(&speculative, &fed_plan(false), 1),
        Ok(SpecFeed::artifact(3, 1, false))
    );
    let feed = spec_feed_geometry(&speculative, &fed_plan(true), 1)
        .expect("the feed writes a decoder that takes positions");
    assert_eq!(feed, SpecFeed::artifact(4, 1, false));
    // Tokens, drafts, one cache length and the positions.
    assert_eq!(check_destinations(&feed, Some(4)), Ok(()));
    let unfed = check_destinations(&feed, Some(3)).expect_err("the positions view is missing");
    assert!(unfed.contains("3 staged inputs, not the 4"), "{unfed}");
}

pub(super) fn settings() -> Settings {
    default_test_settings()
}

fn mtp(verify_takes_prefill_rows: bool) -> EngineSpeculativeConfig {
    EngineSpeculativeConfig {
        speculative_method: "mtp".into(),
        num_speculative_tokens: 3,
        draft_query_len: 1,
        proposer: Proposer::Sequential,
        verify_widths: vec![3],
        mixed_verify_width: None,
        draft_proposal: DraftProposal::Argmax,
        acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
        reasoning_parser: None,
        verify_takes_prefill_rows,
        verify_commits_long_rows: false,
        successor_replay: false,
        per_row_verify: false,
        adaptive_verify_widths: None,
        adaptive_verify_min_batch_size: None,
        drafter_checkpoint: false,
        synthetic_acceptance_length: None,
    }
}

fn dkv_settings() -> DkvSettings {
    DkvSettings {
        endpoint: "ipc:///var/run/dkv/api.sock".into(),
        load_bounds: engine_core::DkvLoadBounds {
            timeout_ms: Some(250),
            ..Default::default()
        },
        plan_ttl_ms: None,
        overlap_peer_lookups: false,
        offload_peer_loads: true,
        sequence_major_striping: false,
        recurrent_state: false,
        stage_shares: false,
    }
}

/// dKV keys on the prefix hash chain, so it is
/// refused without prefix caching before the weights load. Overlap does
/// not refuse it.
#[test]
fn a_dkv_tier_is_refused_without_prefix_caching() {
    let dkv = Settings {
        kv_tier: Some(KvTier::Dkv(dkv_settings())),
        ..settings()
    };
    assert_eq!(refusal(&engine(), &dkv, false, None), None);
    let uncached = Settings {
        enable_prefix_caching: false,
        ..dkv.clone()
    };
    let refused = refusal(&engine(), &uncached, false, None).expect("no prefix caching");
    assert!(refused.contains("dKV needs prefix caching"), "{refused}");
    let overlapped = Settings {
        overlap: true,
        ..dkv.clone()
    };
    assert_eq!(refusal(&engine(), &overlapped, false, None), None);
}

/// A CPU boot opens no GPU, so a KV tier, a `HiSparse` mirror and a P/D role
/// are refused by name before the weights load, not later on an empty device
/// list.
#[test]
fn a_cpu_export_refuses_a_kv_tier_a_hisparse_mirror_and_a_pd_role() {
    let host = EngineConfig {
        devices: vec![DeviceSpec {
            device_type: DeviceType::Cpu,
            id: -1,
        }],
        ..engine()
    };
    assert_eq!(refusal(&host, &settings(), false, None), None);
    for tier in [
        KvTier::Host(HostTierConfig::default()),
        KvTier::Dkv(dkv_settings()),
    ] {
        let tiered = Settings {
            kv_tier: Some(tier),
            ..settings()
        };
        let refused = refusal(&host, &tiered, false, None).expect("a tier on a CPU export");
        assert!(refused.contains("--host-offload-max-gb"), "{refused}");
        assert_eq!(refusal(&engine(), &tiered, false, None), None);
    }
    let mirrored = Settings {
        hisparse_host_bytes: Some(1 << 30),
        ..settings()
    };
    let refused =
        refusal(&host, &mirrored, false, None).expect("a HiSparse mirror on a CPU export");
    assert!(refused.contains("--hisparse-host-gb"), "{refused}");
    assert_eq!(refusal(&engine(), &mirrored, false, None), None);
    for role in [DisaggRole::Export, DisaggRole::Import] {
        let refused = refusal(&host, &role_settings(Some(role)), false, None)
            .expect("a role on a CPU export");
        assert!(refused.contains("--disagg-role"), "{refused}");
    }
}

/// The host runtime opens one CPU device, so a CPU export that plans for
/// more devices or replicas is refused rather than planned over devices the
/// runtime does not have.
#[test]
fn a_cpu_export_serves_on_one_device_and_one_replica() {
    let cpu = DeviceSpec {
        device_type: DeviceType::Cpu,
        id: -1,
    };
    let two_cpus = EngineConfig {
        devices: vec![cpu, cpu],
        ..engine()
    };
    let refused = refusal(&two_cpus, &settings(), false, None).expect("two CPU devices");
    assert!(refused.contains("single CPU device"), "{refused}");
    let replicated = EngineConfig {
        devices: vec![cpu],
        parallel: ParallelConfig {
            dp: 2,
            ..engine().parallel
        },
        ..engine()
    };
    let refused = refusal(&replicated, &settings(), false, None).expect("two CPU replicas");
    assert!(refused.contains("data_parallel_degree 1"), "{refused}");
}

/// The CPU has no device graph builder, so a host boot never captures,
/// whatever the flags ask.
#[test]
fn a_host_boot_never_captures() {
    assert!(!capture_serves_on(true, &[]));
}

/// Idle stepping joins cross-node EP collectives, so an artifact
/// exported without expert parallelism refuses it.
#[test]
fn idle_stepping_needs_an_expert_parallel_artifact() {
    let idle = Settings {
        ep_idle_step: true,
        ..settings()
    };
    let refused = refusal(&engine(), &idle, false, None).expect("ep 1");
    assert!(refused.contains("--ep-idle-step"), "{refused}");
    let mut expert_parallel = engine();
    expert_parallel.parallel.ep = 2;
    assert_eq!(refusal(&expert_parallel, &idle, false, None), None);
}

/// A P/D role keys its hand-off on the artifact's transfer records and
/// dKV its share on the export, so a tier beside a role is refused for
/// neither.
#[test]
fn a_dkv_tier_beside_a_role_is_not_refused() {
    let artifact = artifact("dkv-role");
    for role in [DisaggRole::Export, DisaggRole::Import] {
        let settings = Settings {
            kv_tier: Some(KvTier::Dkv(dkv_settings())),
            ..role_settings(Some(role))
        };
        assert_eq!(
            refusal(&artifact.engine_config, &settings, false, None),
            None
        );
        assert_eq!(disagg_refusal(&artifact, &settings), None, "{role:?}");
        assert!(
            dkv(&artifact, &settings, Some("c0ffee")).is_some(),
            "{role:?}"
        );
    }
}

/// The tier is keyed on the served model, on the engine build, on the
/// checkpoint, MAX build and KV caches of the export, and on whether it
/// encodes images, but not on the graphs: another expert parallel node's
/// export keys the same share. An engine whose image names no commit, or an
/// export that names no checkpoint, keys on the export files.
#[test]
fn the_dkv_tier_keys_on_the_served_model_and_the_export() {
    const COMMIT: Option<&str> = Some("0123456789abcdef0123456789abcdef01234567");
    use engine_core::pipeline_artifact::test_support;
    let load = |test: &str, decoder: &'static [u8]| {
        let dir = test_support::write_artifact(
            &test_support::temp_artifact(test),
            &[("decoder", decoder), ("sampler", b"sampler mef")],
            &serde_json::json!({}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load the artifact");
        std::fs::remove_dir_all(&dir).expect("remove the artifact");
        artifact
    };
    let artifact = load("executor-dkv", b"decoder mef, experts 0-63");
    assert_eq!(
        dkv(&artifact, &settings(), COMMIT),
        None,
        "no tier asked for"
    );
    let settings = Settings {
        model_id: "google/gemma-4-31B-it".into(),
        kv_tier: Some(KvTier::Dkv(dkv_settings())),
        ..settings()
    };
    let parts = dkv(&artifact, &settings, COMMIT);
    assert_eq!(
        parts,
        Some(DkvParts {
            settings: dkv_settings(),
            model_id: "google/gemma-4-31B-it".into(),
            kv_share_digest: artifact
                .kv_share_digest(COMMIT.expect("a commit"))
                .expect("a named checkpoint"),
            images: false,
        })
    );
    let other_node = load("executor-dkv-node1", b"decoder mef, experts 64-127");
    assert_ne!(artifact.export_digest(), other_node.export_digest());
    assert_eq!(
        dkv(&other_node, &settings, COMMIT),
        parts,
        "another node's experts"
    );

    let unstamped = dkv(&artifact, &settings, None).map(|parts| parts.kv_share_digest);
    assert_eq!(
        unstamped,
        Some(artifact.export_digest()),
        "an engine whose image names no commit keys on the export files"
    );
    assert_ne!(
        dkv(&other_node, &settings, None).map(|parts| parts.kv_share_digest),
        unstamped,
        "so the nodes of an unstamped build do not share"
    );

    let mut unnamed = artifact.clone();
    unnamed.metadata.model_sources.clear();
    assert_eq!(
        dkv(&unnamed, &settings, COMMIT).map(|parts| parts.kv_share_digest),
        Some(unnamed.export_digest()),
        "an export that names no checkpoint keys on its files"
    );
}

/// As MAX Serve, mixed verify on an export whose verify doesn't support
/// mixed batches serves without it rather than refusing.
#[test]
fn mixed_verify_falls_back_where_the_verify_does_not_support_it() {
    let settings = Settings {
        enable_in_flight_batching: true,
        ..settings()
    };
    for supported in [false, true] {
        let speculation = speculation_asked(
            Some(&mtp(supported)),
            &layout(false),
            &spec_plan(false),
            &settings,
        )
        .expect("serves either way");
        assert_eq!(speculation.capabilities.mixed_verify, supported);
    }
}

/// A mixed width is capped at the drafts the export makes; without one, a
/// mixed step follows the decode schedule.
#[test]
fn the_mixed_width_caps_at_the_drafts_or_follows_the_schedule() {
    let with = |mixed_verify_width| Settings {
        enable_in_flight_batching: true,
        mixed_verify_width,
        ..settings()
    };
    let plan = spec_plan(false);
    let unset =
        speculation_asked(Some(&mtp(true)), &layout(false), &plan, &with(None)).expect("serves");
    assert_eq!((unset.mixed_width, unset.mixed_follows_schedule), (3, true));
    for (set, width) in [(1, 1), (9, 3)] {
        let speculation =
            speculation_asked(Some(&mtp(true)), &layout(false), &plan, &with(Some(set)))
                .expect("serves");
        assert_eq!(
            (speculation.mixed_width, speculation.mixed_follows_schedule),
            (width, false)
        );
    }
}

/// Verify widths above the drafts the export makes are capped to them, as
/// MAX Serve's depth lookup caps them.
#[test]
fn verify_widths_cap_at_the_drafts() {
    let settings = Settings {
        verify_widths: Some(r#"[{"batch_start": 1, "batch_end": 7, "num_tokens": 5}, {"batch_start": 8, "batch_end": 64, "num_tokens": 2}]"#.parse().expect("a schedule")),
        ..settings()
    };
    let capped = verify_widths(&settings, 3).expect("a schedule");
    assert_eq!((capped.width_for(1), capped.width_for(8)), (3, 2));
}

/// Only a width below the drafts narrows a fed step: a schedule whose
/// capped widths dip below them, or the sidecar's adaptive ladder; one at
/// or above them everywhere verifies all of them.
#[test]
fn only_a_width_below_the_drafts_narrows() {
    let with = |schedule: Option<&str>| Settings {
        verify_widths: schedule.map(|raw| raw.parse().expect("a schedule")),
        ..settings()
    };
    assert!(!narrows_decode_verify(&with(None), None, 3));
    let wide = r#"[{"batch_start": 1, "batch_end": 7, "num_tokens": 5}, {"batch_start": 8, "batch_end": 64, "num_tokens": 3}]"#;
    assert!(!narrows_decode_verify(&with(Some(wide)), None, 3));
    let narrow = r#"[{"batch_start": 1, "batch_end": 7, "num_tokens": 5}, {"batch_start": 8, "batch_end": 64, "num_tokens": 2}]"#;
    assert!(narrows_decode_verify(&with(Some(narrow)), None, 3));
    // The sidecar ladder narrows with no schedule and a ladder at the drafts does not.
    assert!(narrows_decode_verify(&with(None), Some(&[1, 3]), 3));
    assert!(!narrows_decode_verify(&with(None), Some(&[3]), 3));
    assert!(!narrows_decode_verify(&with(Some(wide)), Some(&[3]), 3));
}

/// The flag must match the artifact's recorded length, and every step must
/// verify all of the drafts while it is on.
#[test]
fn the_synthetic_length_must_match_the_artifact_record() {
    let mut artifact = crate::artifact::test_fixtures::artifact(1, 8, 64);
    artifact.kv_cache = layout(false);
    artifact.engine_config.speculative = None;
    let check = |artifact: &PipelineArtifact, settings: &Settings| {
        let spec = artifact.engine_config.speculative.as_ref();
        let speculation = speculation_asked(spec, &artifact.kv_cache, &spec_plan(false), settings)?;
        check_artifact_synthetic_acceptance(spec, &speculation, &artifact.dir, settings)
    };
    let acknowledging = |length: Option<f32>| Settings {
        synthetic_acceptance_length: length,
        ..settings()
    };
    let refusal = check(&artifact, &acknowledging(Some(2.5))).expect_err("no spec export");
    assert!(
        refusal.contains("needs a speculative-decoding export"),
        "{refusal}"
    );

    artifact.engine_config.speculative = Some(mtp(true));
    assert_eq!(check(&artifact, &acknowledging(None)), Ok(()));
    let refusal = check(&artifact, &acknowledging(Some(2.5))).expect_err("verifies for real");
    assert!(
        refusal.contains("max export --synthetic-acceptance-rate 0.5"),
        "{refusal}"
    );

    if let Some(spec) = artifact.engine_config.speculative.as_mut() {
        spec.synthetic_acceptance_length = Some(2.5);
    }
    let refusal = check(&artifact, &acknowledging(None)).expect_err("unacknowledged");
    assert!(
        refusal.contains("pass --synthetic-acceptance-length 2.5"),
        "{refusal}"
    );
    assert_eq!(check(&artifact, &acknowledging(Some(2.5))), Ok(()));
    assert!(
        check(&artifact, &acknowledging(Some(3.0))).is_err(),
        "a different length"
    );

    let narrow = Settings {
        verify_widths: Some(
            r#"[{"batch_start": 1, "batch_end": 64, "num_tokens": 2}]"#
                .parse()
                .expect("a schedule"),
        ),
        ..acknowledging(Some(2.5))
    };
    let refusal = check(&artifact, &narrow).expect_err("narrow decode");
    assert!(
        refusal.contains("Drop --num-speculative-tokens-per-batch-size"),
        "{refusal}"
    );
    let narrow_mixed = Settings {
        enable_in_flight_batching: true,
        mixed_verify_width: Some(2),
        ..acknowledging(Some(2.5))
    };
    assert!(
        check(&artifact, &narrow_mixed).is_err(),
        "narrow mixed step"
    );
    let full_mixed = Settings {
        enable_in_flight_batching: true,
        mixed_verify_width: Some(3),
        ..acknowledging(Some(2.5))
    };
    assert_eq!(check(&artifact, &full_mixed), Ok(()));
    let past_the_drafts = check(&artifact, &acknowledging(Some(9.0))).expect_err("past k + 1");
    assert!(
        past_the_drafts.contains("must be in [1, 4]"),
        "{past_the_drafts}"
    );

    // The export's own mixed width narrows a mixed step the operator
    // leaves alone.
    if let Some(spec) = artifact.engine_config.speculative.as_mut() {
        spec.mixed_verify_width = Some(1);
    }
    let mixed = Settings {
        enable_in_flight_batching: true,
        ..acknowledging(Some(2.5))
    };
    assert!(
        check(&artifact, &mixed).is_err(),
        "recorded narrow mixed width"
    );
    assert_eq!(
        check(&artifact, &acknowledging(Some(2.5))),
        Ok(()),
        "mixed verify off"
    );

    // A verify that takes no prefill rows serves no mixed step, so its
    // mixed width narrows nothing.
    let mut unmixed = mtp(false);
    unmixed.synthetic_acceptance_length = Some(2.5);
    artifact.engine_config.speculative = Some(unmixed);
    assert_eq!(check(&artifact, &narrow_mixed), Ok(()));
}

/// The decoder plan has no penalty field, so no speculative export's graph
/// applies a penalty. A `DSpark` drafter refuses
/// a penalized row at admission, and every other drafter admits it and
/// serves it unpenalized.
#[test]
fn only_a_dspark_export_refuses_penalties() {
    for (method, proposer, admits) in [
        ("mtp", Proposer::Sequential, true),
        ("dflash", Proposer::Block, true),
        ("dspine", Proposer::Block, true),
        ("dspark", Proposer::Block, false),
    ] {
        for sampled in [false, true] {
            let spec = EngineSpeculativeConfig {
                speculative_method: method.into(),
                proposer,
                ..mtp(true)
            };
            let speculation = speculation_asked(
                Some(&spec),
                &layout(false),
                &spec_plan(sampled),
                &settings(),
            )
            .expect("serves");
            assert_eq!(speculation.capabilities.penalty_rows, admits, "{method}");
            assert_eq!(
                speculation.capabilities.admits_penalties(),
                admits,
                "{method}"
            );
        }
    }
}

/// A mixed width of 0 is refused under mixed verify.
#[test]
fn a_mixed_width_of_zero_is_refused() {
    let settings = Settings {
        enable_in_flight_batching: true,
        mixed_verify_width: Some(0),
        ..settings()
    };
    let refused = speculation_asked(
        Some(&mtp(true)),
        &layout(false),
        &spec_plan(false),
        &settings,
    );
    let why = refused.expect_err("refused");
    assert!(why.contains("1..=3"), "{why}");

    // With in-flight batching off, a zero mixed width is ignored rather than
    // refused (e.g. a MAX/cascade config that forwards width 0 while off).
    let off = Settings {
        enable_in_flight_batching: false,
        mixed_verify_width: Some(0),
        ..settings
    };
    let served = speculation_asked(Some(&mtp(true)), &layout(false), &spec_plan(false), &off)
        .expect("ignored when in-flight batching is off");
    assert!(!served.capabilities.mixed_verify);
}

/// A non-speculative export refuses the speculative flags.
#[test]
fn verify_flags_need_a_speculative_export() {
    let settings = Settings {
        mixed_verify_width: Some(1),
        ..settings()
    };
    assert!(speculation_asked(None, &layout(false), &spec_plan(false), &settings).is_err());
    assert!(
        !speculation_asked(
            None,
            &layout(false),
            &spec_plan(false),
            &super::tests::settings()
        )
        .expect("serves")
        .enabled
    );
}

/// Capture is refused only for a host input the export records no replay
/// mode for, and graphs under step limits decode eagerly.
#[test]
fn capture_is_refused_only_for_what_the_inputs_say() {
    let mut artifact_engine = engine();
    let plan = fed_plan(false);
    assert!(
        capture_refusal(
            &artifact_engine,
            artifact_engine.speculative.as_ref(),
            &plan,
        )
        .is_some()
    );
    artifact_engine.capture.host_inputs =
        engine_core::pipeline_artifact::test_support::captured_host_inputs();
    assert_eq!(
        capture_refusal(
            &artifact_engine,
            artifact_engine.speculative.as_ref(),
            &plan,
        ),
        None
    );
    // A summed context length is staged from the captured shape.
    assert_eq!(
        capture_refusal(
            &artifact_engine,
            artifact_engine.speculative.as_ref(),
            &plan_of(false, true),
        ),
        None
    );
    assert!(capture_asked(true, &artifact_engine));
    // Graphs under step limits decode eagerly even when capture is asked
    // for by name: not a refusal.
    artifact_engine.step_limits = Some(
        serde_json::from_value(serde_json::json!({
            "one_row_tokens": 128,
            "rows_by_row_tokens": {"1": 4},
            "max_batch_size": 4,
            "max_batch_input_tokens": 128,
        }))
        .expect("step limits"),
    );
    assert!(!capture_asked(true, &artifact_engine));
    assert!(!capture_asked(false, &artifact_engine));
}

/// A decoder that takes MAX's `decoder_inputs` root, as every decoder
/// registered by role does, reads its batch fields as `ragged_batch`
/// ones, `logit_rows` on the host among them: the host inputs the
/// exporter records let it capture, and without that entry it is refused.
#[test]
fn a_decoder_inputs_root_captures_with_the_exported_host_inputs() {
    let structure: engine_batch::TreeDef = serde_json::from_value(serde_json::json!(
        {"kind": "tuple", "children": [
            {"kind": "tuple", "children": [
                {"kind": "node", "type": "decoder_inputs",
                 "keys": ["tokens", "input_row_offsets", "logit_rows"],
                 "children": [{"kind": "leaf"}, {"kind": "leaf"}, {"kind": "leaf"}]}
            ]},
            {"kind": "dict", "keys": [], "children": []}
        ]}
    ))
    .expect("the call structure");
    let layout = |dtype: &str, shape: serde_json::Value, device: &str| {
        let (kind, id) = device.split_once(':').expect("a device");
        serde_json::from_value::<engine_batch::Layout>(serde_json::json!({
            "buffer": false,
            "dtype": dtype,
            "shape": shape,
            "mesh": {
                "devices": [{"type": kind, "id": id.parse::<u32>().expect("an id")}],
                "shape": [1],
                "axis_names": ["x"],
            },
            "placements": [{"type": "replicated"}],
        }))
        .expect("a layout")
    };
    let layouts = [
        layout("int64", serde_json::json!(["total_seq_len"]), "gpu:0"),
        layout(
            "uint32",
            serde_json::json!(["input_row_offsets_len"]),
            "gpu:0",
        ),
        layout("int32", serde_json::json!(["logit_rows"]), "cpu:0"),
    ];
    let tree = engine_batch::tree::input_tree(&structure, &layouts)
        .expect("the input tree")
        .expect("a named tree");
    let plan = plan_of_tree(&tree, None);
    let mut engine = engine();
    engine.capture.host_inputs =
        engine_core::pipeline_artifact::test_support::captured_host_inputs();
    assert_eq!(
        capture_refusal(&engine, engine.speculative.as_ref(), &plan),
        None
    );
    engine.capture.host_inputs.remove("ragged_batch.logit_rows");
    let why = capture_refusal(&engine, engine.speculative.as_ref(), &plan)
        .expect("an unrecorded host input");
    assert!(
        why.contains("logit_rows (ragged_batch.logit_rows)"),
        "{why}"
    );
}

/// Under prefill context parallelism a captured verify row must stay at
/// or below the rows per request that keep a step off the PCP path.
#[test]
fn capture_refuses_verify_rows_that_could_take_prefill_context_parallelism() {
    let pcp_engine = |num_speculative_tokens| {
        let mut engine = EngineConfig {
            speculative: Some(EngineSpeculativeConfig {
                num_speculative_tokens,
                verify_widths: vec![num_speculative_tokens],
                ..mtp(false)
            }),
            prefill_context_parallel: Some(PrefillContextParallel {
                min_step_tokens: 7168,
                min_rows_per_request: 8,
                max_batch_context: 262_144,
            }),
            ..engine()
        };
        engine.capture.host_inputs =
            engine_core::pipeline_artifact::test_support::captured_host_inputs();
        engine
    };
    let plan = fed_plan(false);
    let refusal =
        |engine: &EngineConfig| capture_refusal(engine, engine.speculative.as_ref(), &plan);
    let engine = pcp_engine(7);
    assert_eq!(
        pcp_capture_blocker(&engine, engine.speculative.as_ref()),
        None
    );
    assert_eq!(refusal(&engine), None);
    let refused = refusal(&pcp_engine(8)).expect("a nine-token verify row could take PCP");
    assert!(refused.contains("prefill context parallelism"), "{refused}");
    // Without PCP the same width captures.
    let dcp_only = EngineConfig {
        prefill_context_parallel: None,
        ..pcp_engine(8)
    };
    assert_eq!(
        pcp_capture_blocker(&dcp_only, dcp_only.speculative.as_ref()),
        None
    );
}

fn layout(recurrent: bool) -> KVCacheLayout {
    serde_json::from_value(if recurrent {
        serde_json::json!({
            "page_size": 128,
            "caches": [{
                "kind": "recurrent",
                "name": "",
                "checkpoint_slots": 0, "regions": [],
                "leaves": [],
            }],
        })
    } else {
        serde_json::json!({"page_size": 128, "caches": []})
    })
    .expect("kv layout")
}

/// In-flight batching is the one switch for mixed CE+TG batches, and mixed
/// verify follows it wherever the artifact's verify takes prefill rows. Each
/// row is one boot's effective in-flight batching, and whether it serves
/// mixed verify.
#[test]
fn in_flight_batching_is_the_one_switch_for_mixing() {
    let (served, unsupported) = (mtp(true), mtp(false));
    let boot = |spec: Option<&EngineSpeculativeConfig>,
                count: usize,
                overlap: bool,
                enable_in_flight_batching: bool| {
        let settings = Settings {
            enable_in_flight_batching,
            overlap,
            ..settings()
        };
        let kv = layout(false);
        Replicas::new(count, spec, &kv, &settings, None).map(|replicas| {
            let mixed = spec.is_some_and(|spec| {
                serves_mixed_verify_with(spec, &kv, &settings, replicas.in_flight)
            });
            (replicas.in_flight, mixed)
        })
    };

    // Without speculation, default is off regardless of replica count.
    assert_eq!(boot(None, 1, false, false), Ok((false, false)));
    assert_eq!(boot(None, 2, false, false), Ok((false, false)));
    assert_eq!(boot(None, 2, false, true), Ok((true, false)));
    assert_eq!(boot(None, 1, true, true), Ok((true, false)));

    // A speculative boot mixes only when asked, and then serves mixed verify
    // wherever its verify takes prefill rows.
    assert_eq!(boot(Some(&served), 1, false, false), Ok((false, false)));
    assert_eq!(boot(Some(&served), 2, false, false), Ok((false, false)));
    assert_eq!(boot(Some(&served), 1, false, true), Ok((true, true)));
    assert_eq!(boot(Some(&served), 1, true, true), Ok((true, true)));
    assert_eq!(boot(Some(&served), 2, true, true), Ok((true, true)));

    // Without mixed verify support, --enable-in-flight-batching is refused
    // regardless of overlap.
    assert_eq!(boot(Some(&unsupported), 1, true, false), Ok((false, false)));
    assert_eq!(
        boot(Some(&unsupported), 1, false, false),
        Ok((false, false))
    );
    for overlap in [false, true] {
        let why =
            boot(Some(&unsupported), 1, overlap, true).expect_err("refused without mixed verify");
        assert!(why.contains("--enable-in-flight-batching"), "{why}");
        assert!(why.contains("`verify_takes_prefill_rows`"), "{why}");
    }

    // A zero mixed width serves no mixed verify, so it is refused too.
    let zero_width = EngineSpeculativeConfig {
        mixed_verify_width: Some(0),
        ..mtp(true)
    };
    let why = boot(Some(&zero_width), 1, false, true).expect_err("refused at width 0");
    assert!(
        why.contains("without --num-speculative-tokens-mixed-batch 0"),
        "{why}"
    );
    assert!(boot(Some(&zero_width), 1, true, true).is_err());
}

/// A speculative boot refuses `--enable-in-flight-batching` unless its verify
/// takes prompt rows, regardless of overlap, naming why it does not.
#[test]
fn a_spec_boot_refuses_in_flight_batching_without_mixed_verify() {
    let engine = |spec: EngineSpeculativeConfig| EngineConfig {
        speculative: Some(spec),
        ..engine()
    };
    let kv: KVCacheLayout = serde_json::from_value(serde_json::json!({
        "page_size": 128,
        "caches": [mha_cache("", 1)],
    }))
    .expect("kv layout");
    let boot = |engine: &EngineConfig, overlap, enable_in_flight_batching| {
        let settings = Settings {
            enable_in_flight_batching,
            overlap,
            ..settings()
        };
        simulated_scheduler(
            engine,
            &kv,
            &settings,
            256 << 20,
            32_000,
            Arc::new(engine_sched::SystemClock),
        )
        .map(|_| ())
    };
    let (served, unsupported) = (engine(mtp(true)), engine(mtp(false)));
    for overlap in [false, true] {
        let why = boot(&unsupported, overlap, true).expect_err("refused without mixed verify");
        assert!(why.contains("--enable-in-flight-batching"), "{why}");
        assert!(why.contains("`verify_takes_prefill_rows`"), "{why}");
    }
    let booted = boot(&unsupported, true, false);
    assert!(booted.is_ok(), "no mixing asked: {:?}", booted.err());
    let booted = boot(&served, true, true);
    assert!(
        booted.is_ok(),
        "served mixed verify boots: {:?}",
        booted.err()
    );
}

/// Mixed verify serves only where the export records that its verify
/// takes a prefill row and, over a recurrent cache, commits a long row;
/// elsewhere it falls back, and without the flag it stays off.
#[test]
fn mixed_verify_needs_the_export_facts() {
    let settings = |enable_in_flight_batching| Settings {
        enable_in_flight_batching,
        ..settings()
    };
    for (prefill_rows, long_rows, recurrent, served) in [
        (true, false, false, true),
        (false, true, false, false),
        (true, false, true, false),
        (true, true, true, true),
    ] {
        let spec = EngineSpeculativeConfig {
            verify_commits_long_rows: long_rows,
            ..mtp(prefill_rows)
        };
        let kv = layout(recurrent);
        let on = speculation_asked(Some(&spec), &kv, &spec_plan(false), &settings(true))
            .expect("serves either way");
        assert_eq!(
            on.capabilities.mixed_verify, served,
            "prefill rows {prefill_rows}, long rows {long_rows}, recurrent {recurrent}"
        );
        let off = speculation_asked(Some(&spec), &kv, &spec_plan(false), &settings(false))
            .expect("serves");
        assert!(!off.capabilities.mixed_verify);
        assert!(!on.capabilities.mixed_verify_grammar);
    }
}

fn replay_spec(successor_replay: bool) -> EngineSpeculativeConfig {
    EngineSpeculativeConfig {
        successor_replay,
        ..mtp(true)
    }
}

fn replay_speculation(spec: &EngineSpeculativeConfig, mixed_verify: bool) -> Speculation {
    let settings = Settings {
        enable_in_flight_batching: mixed_verify,
        ..settings()
    };
    speculation_asked(Some(spec), &layout(false), &spec_plan(false), &settings).expect("serves")
}

/// The replay needs the export's fact and the mixed verify capability.
#[test]
fn successor_replay_needs_the_fact_and_mixed_verify() {
    let plan = spec_plan(false);
    for (fact, mixed_verify, replays) in [
        (true, true, true),
        (true, false, false),
        (false, true, false),
    ] {
        let spec = replay_spec(fact);
        assert_eq!(
            successor_replay(Some(&spec), &replay_speculation(&spec, mixed_verify), &plan),
            Ok(replays),
            "fact {fact}, mixed verify {mixed_verify}"
        );
    }
}

/// A spec decoder that takes a token lookback, with a lookback source
/// when `source`.
fn lookback_plan(source: bool) -> DecoderPlan {
    let mut context = vec![serde_json::json!(
        {"name": "lookback_tokens", "dtype": "int64", "shape": ["rows", 3], "device": "gpu:0"}
    )];
    if source {
        context.push(serde_json::json!(
            {"name": "lookback_source", "dtype": "int64", "shape": ["rows"], "device": "gpu:0"}
        ));
    }
    plan_over(
        serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
            ]},
            {"name": "spec", "kind": "spec_decode", "children": spec_leaves()},
            {"name": "context", "kind": "batch_context", "children": context}
        ]),
        None,
    )
}

/// A token lookback refuses the boundary replay, which would stage it one
/// token past the replayed boundary.
#[test]
fn successor_replay_refuses_a_token_lookback() {
    let spec = replay_spec(true);
    let err = successor_replay(
        Some(&spec),
        &replay_speculation(&spec, true),
        &lookback_plan(true),
    )
    .expect_err("a plan with a token lookback");
    assert!(
        err.contains("lookback_tokens") && err.contains("drop --enable-in-flight-batching"),
        "{err}"
    );
}

/// A token lookback overlaps only on a speculative graph that takes a
/// lookback source; plain overlap and a source-less graph are refused.
#[test]
fn overlap_needs_a_lookback_source_for_a_token_lookback() {
    let spec = replay_spec(false);
    assert_eq!(overlap_blocker(Some(&spec), &lookback_plan(true)), None);
    let why = overlap_blocker(Some(&spec), &lookback_plan(false)).expect("no source");
    assert!(why.contains("without a lookback_source"), "{why}");
    let why = overlap_blocker(None, &lookback_plan(true)).expect("plain overlap");
    assert!(why.contains("the plain chain"), "{why}");
}

/// The realize writes int64 ids, so plain overlap refuses a decoder that
/// takes narrower ones.
#[test]
fn plain_overlap_refuses_int32_tokens() {
    let plan = |dtype: &str| {
        plan_over(
            serde_json::json!([
                {"name": "batch", "kind": "ragged_batch", "children": [
                    {"name": "tokens", "dtype": dtype, "shape": ["total_seq_len"], "device": "gpu:0"},
                    {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                    {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"}
                ]}
            ]),
            None,
        )
    };
    assert_eq!(overlap_blocker(None, &plan("int64")), None);
    let refused = overlap_blocker(None, &plan("int32")).expect("int32 ids are refused");
    assert!(refused.contains("int32 tokens"), "{refused}");
}

/// The spec feed writes int64 ids too, so speculative overlap refuses a
/// decoder that takes narrower tokens or drafts.
#[test]
fn spec_overlap_refuses_int32_ids() {
    let spec = replay_spec(false);
    let plan = |tokens: &str, drafts: &str| {
        let mut leaves = spec_leaves();
        leaves[0]["dtype"] = drafts.into();
        plan_over(
            serde_json::json!([
                {"name": "batch", "kind": "ragged_batch", "children": [
                    {"name": "tokens", "dtype": tokens, "shape": ["total_seq_len"], "device": "gpu:0"},
                    {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                    {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
                ]},
                {"name": "spec", "kind": "spec_decode", "children": leaves}
            ]),
            None,
        )
    };
    assert_eq!(overlap_blocker(Some(&spec), &plan("int64", "int64")), None);
    let why = overlap_blocker(Some(&spec), &plan("int32", "int64")).expect("int32 tokens");
    assert!(why.contains("int32 tokens"), "{why}");
    let why = overlap_blocker(Some(&spec), &plan("int64", "int32")).expect("int32 drafts");
    assert!(why.contains("int32 draft_tokens"), "{why}");
}

/// A decoder that takes M-RoPE position ids refuses the replay.
#[test]
fn successor_replay_refuses_mrope_position_ids() {
    let spec = replay_spec(true);
    let err = successor_replay(
        Some(&spec),
        &replay_speculation(&spec, true),
        &fed_plan(true),
    )
    .expect_err("a plan with position ids");
    assert!(err.contains("drop --enable-in-flight-batching"), "{err}");
}

#[test]
fn without_mixed_verify_the_decoder_does_not_replay() {
    let spec = replay_spec(true);
    let plan = spec_plan(false);
    let checkpoint = Checkpoint {
        eos_token_ids: smallvec![],
        vocab_size: 100,
        sampleable_vocab: 100,
    };
    let replay =
        successor_replay(Some(&spec), &replay_speculation(&spec, false), &plan).expect("no replay");
    assert_eq!(
        decoder(&plan, &checkpoint, replay),
        Decoder {
            position_ids: false,
            lookback: false,
            successor_replay: false,
            sampleable_vocab: 100,
        }
    );
    assert!(decoder(&plan, &checkpoint, true).successor_replay);
}

/// A hand-written artifact that declares step limits refuses overlap and
/// decodes eagerly, and one that declares none boots.
#[test]
fn step_limits_refuse_overlap() {
    let load = |name: &str, limits: Option<serde_json::Value>| {
        let mut engine = engine_config();
        if let Some(limits) = limits {
            engine["step_limits"] = limits;
        }
        let dir = write_artifact(
            &temp_artifact(name),
            &graphs(),
            &serde_json::json!({
                "engine_config": engine,
                "kv_cache": {"page_size": 128, "caches": [mha_cache("", 1)]},
            }),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        artifact
    };
    let asked = |capture_decode: bool, overlap: bool| Settings {
        capture_decode,
        overlap,
        ..settings()
    };
    let free = load("step-limits-absent", None);
    let limited = load(
        "step-limits-present",
        Some(serde_json::json!({
            "one_row_tokens": 128,
            "rows_by_row_tokens": {"1": 4},
            "max_batch_size": 4,
            "max_batch_input_tokens": 128,
        })),
    );
    for capture in [false, true] {
        for overlap in [false, true] {
            let settings = asked(capture, overlap);
            assert_eq!(refusal(&free.engine_config, &settings, false, None), None);
        }
    }
    let engine = &limited.engine_config;
    assert_eq!(refusal(engine, &asked(false, false), false, None), None);
    // Graphs under step limits decode eagerly, so asking for capture is
    // not a refusal.
    assert_eq!(refusal(engine, &asked(true, false), false, None), None);
    let overlap = refusal(engine, &asked(false, true), false, None).expect("overlap is refused");
    assert!(overlap.contains("overlap"), "{overlap}");
}

/// Step limits keep each step inside one the graph runs: one prompt a
/// step, chunked to the one-row bound, and no decode rows beside it.
#[test]
fn step_limits_shape_the_scheduling() {
    let layout: KVCacheLayout =
        serde_json::from_value(engine_core::pipeline_artifact::test_support::kv_cache())
            .expect("a kv_cache section");
    let flags = DefaultSchedulingConfig {
        enable_in_flight_batching: true,
        enable_chunked_prefill: false,
        prefill_strategy: PrefillStrategy::Sjf,
        ..DefaultSchedulingConfig::default()
    };
    let mut settings = settings();
    settings.enable_in_flight_batching = true;
    let run = |replicas, limits: Option<&StepLimits>| {
        let replicas =
            Replicas::new(replicas, None, &layout, &settings, limits).expect("replicas resolve");
        scheduling(flags, &layout, 2048, replicas, false, 4096, limits)
    };
    let free = run(1, None).expect("no limits");
    assert_eq!(free.max_prefill_rows, None);
    assert!(free.enable_in_flight_batching);
    assert!(!free.enable_chunked_prefill);
    assert_eq!(free.prefill_token_budget, 2048);

    let limits = |one_row_tokens, rows: &[(usize, usize)]| StepLimits {
        one_row_tokens,
        rows_by_row_tokens: rows.iter().copied().collect(),
        max_batch_size: 4,
        max_batch_input_tokens: 128,
    };
    let held = run(1, Some(&limits(128, &[(1, 4)]))).expect("limits that hold a prompt");
    assert_eq!(held.max_prefill_rows, Some(1));
    assert_eq!(held.prefill_strategy, PrefillStrategy::Fcfs);
    assert!(!held.enable_in_flight_batching);
    assert!(held.enable_chunked_prefill);
    assert_eq!(held.prefill_token_budget, 128);

    let tokens = run(1, Some(&limits(0, &[(1, 4)]))).expect("one-token rows hold a prompt");
    assert_eq!(tokens.prefill_token_budget, 1);

    let refused = run(1, Some(&limits(0, &[(3, 2)]))).expect_err("no step holds a prompt");
    assert!(refused.contains("prompt chunk"), "{refused}");

    let replicated =
        run(2, Some(&limits(128, &[(1, 4)]))).expect("limits that hold a prompt per replica");
    assert_eq!(replicated.prefill_token_budget, 256);

    let widths = run(1, Some(&limits(128, &[(1, 4), (3, 2)]))).expect_err("two widths");
    assert!(widths.contains("more than one"), "{widths}");

    // Step limits turn in-flight batching off before speculative refusal, so a
    // speculative boot whose verify cannot mix still boots under step limits.
    let spec_limited = Replicas::new(
        1,
        Some(&mtp(false)),
        &layout,
        &settings,
        Some(&limits(128, &[(1, 4)])),
    )
    .expect("step limits turn in-flight batching off instead of refusing");
    assert!(!spec_limited.in_flight);
}

/// A loaded artifact whose decoder reads one paged KV cache per
/// `(name, blocks, width)`, its `kv_blocks` `blocks` long and its
/// `lookup_table` `width` wide.
fn kv_artifact(
    test: &str,
    caches: &[(&str, serde_json::Value, serde_json::Value)],
) -> PipelineArtifact {
    use engine_core::pipeline_artifact::test_support::{set_in_layouts, set_in_tree};
    use serde_json::json;

    let layout = |dtype: &str, shape: serde_json::Value, device: &str| {
        json!({"buffer": false, "dtype": dtype, "shape": shape,
               "mesh": {"devices": [{"type": device, "id": 0}]}})
    };
    let leaf = json!({"kind": "leaf"});
    let paged_kv = json!({
        "kind": "node", "type": "paged_kv",
        "keys": ["kv_blocks", "cache_lengths", "lookup_table", "max_prompt_length",
                 "max_cache_length", "page_stride"],
        "children": vec![leaf; 6],
    });
    let mut layouts = Vec::new();
    for (_, blocks, width) in caches {
        layouts.extend([
            layout("bfloat16", json!([blocks, 2, 2, 128, 8, 128]), "gpu"),
            layout("uint32", json!(["batch"]), "gpu"),
            layout("uint32", json!(["batch", width]), "gpu"),
            layout("uint32", json!([1]), "cpu"),
            layout("uint32", json!([1]), "cpu"),
            layout("int64", json!([1]), "cpu"),
        ]);
    }
    let names: Vec<&str> = caches.iter().map(|(name, _, _)| *name).collect();
    let kv = if names == [""] {
        paged_kv
    } else {
        json!({"kind": "ordered_dict", "keys": names,
               "children": vec![paged_kv; names.len()]})
    };
    let sections = json!({"kv_cache": {
        "page_size": 128,
        "caches": names.iter().map(|name| mha_cache(name, 2)).collect::<Vec<_>>(),
    }});
    let dir = write_artifact(&temp_artifact(test), &graphs(), &sections);
    set_in_layouts(&dir, "decoder", &layouts);
    set_in_tree(
        &dir,
        "decoder",
        &json!({"kind": "tuple", "children": [
            {"kind": "tuple", "children": [
                {"kind": "ordered_dict", "keys": ["kv"], "children": [kv]},
            ]},
            {"kind": "dict", "keys": [], "children": []},
        ]}),
    );
    let artifact = PipelineArtifact::load(&dir).expect("load artifact");
    std::fs::remove_dir_all(&dir).expect("remove artifact");
    artifact
}

fn fixed_bounds() -> LayoutBounds {
    LayoutBounds {
        n_devices: 1,
        data_parallel_degree: 1,
        max_seq_len: 1024,
        max_batch_size: 4,
        prefix_caching: true,
        image_row_bytes: None,
        draft_query_len: 0,
    }
}

/// A graph that pins every KV dim gets its pool at exactly those sizes on
/// a runtime that reports neither allocation statistics nor free memory,
/// which a measured boot refuses. The pool warms on the null page until
/// it settles.
#[test]
fn a_fixed_pool_boots_without_memory_statistics() {
    use serde_json::json;

    let artifact = kv_artifact("fixed-boot", &[("", json!(33), json!(24))]);
    let mut rt = FakeBridge::new();
    rt.set_device_memory(vec![(0, 0)]);
    assert!(memory_probe::unmeasurable(&rt, 1).is_some());
    let fixed = fixed_kv(artifact.decoder())
        .expect("the dims agree")
        .expect("the dims pin");
    let kv = fixed_pool(
        &mut rt,
        &artifact.kv_cache,
        &fixed_bounds(),
        &fixed,
        false,
        |_, _| Ok(()),
    )
    .expect("the fixed pool boots");
    let cache = kv.cache();
    assert_eq!(cache.plan().huge_pages, 33, "one huge page a block");
    assert_eq!(cache.plan().lut_width, Some(24));
    assert_eq!(cache.arena_layout().total_bytes, 33 << 20);
    assert!(!cache.is_stand_in());
    assert!(kv.is_stand_in(), "warmup rows read the null page");
    kv.settle();
    assert!(!kv.is_stand_in());
}

/// A fixed pool larger than a device's reported free memory is refused.
#[test]
fn a_fixed_pool_past_the_free_memory_is_refused() {
    use serde_json::json;

    let artifact = kv_artifact("fixed-free", &[("", json!(33), json!(24))]);
    let mut rt = FakeBridge::new();
    rt.set_device_memory(vec![(80 << 30, 32 << 20)]);
    let fixed = fixed_kv(artifact.decoder()).expect("agree").expect("pin");
    let Err(err) = fixed_pool(
        &mut rt,
        &artifact.kv_cache,
        &fixed_bounds(),
        &fixed,
        false,
        |_, _| Ok(()),
    ) else {
        panic!("a pool past the free memory must refuse");
    };
    assert!(err.contains("bytes free"), "{err}");
}

/// A fixed DP pool takes `--enable-dp-cross-replica-prefix-copy` as a
/// measured boot does, so turning it off stops peer copies.
#[test]
fn a_fixed_pool_applies_the_peer_copy_flag() {
    use serde_json::json;

    let artifact = kv_artifact("fixed-peer", &[("", json!(33), json!(24))]);
    let fixed = fixed_kv(artifact.decoder()).expect("agree").expect("pin");
    let bounds = LayoutBounds {
        n_devices: 2,
        data_parallel_degree: 2,
        ..fixed_bounds()
    };
    for on in [false, true] {
        let mut rt = FakeBridge::new();
        rt.set_device_memory(vec![(0, 0), (0, 0)]);
        let kv = fixed_pool(&mut rt, &artifact.kv_cache, &bounds, &fixed, on, |_, _| {
            Ok(())
        })
        .expect("the fixed pool boots");
        assert_eq!(kv.cache().cross_replica_prefix_copy_active(), on);
    }
}

/// A dispatch the fixed pool cannot set refuses the boot before the
/// arena is allocated.
#[test]
fn a_fixed_pool_refuses_a_failed_dispatch() {
    use serde_json::json;

    let artifact = kv_artifact("fixed-dispatch", &[("", json!(33), json!(24))]);
    let fixed = fixed_kv(artifact.decoder()).expect("agree").expect("pin");
    let mut rt = FakeBridge::new();
    let Err(err) = fixed_pool(
        &mut rt,
        &artifact.kv_cache,
        &fixed_bounds(),
        &fixed,
        false,
        |_, _| Err("no dispatch".to_owned()),
    ) else {
        panic!("a failed dispatch must refuse");
    };
    assert_eq!(err, "no dispatch");
}

/// A graph that pins one cache's KV dims and leaves another's symbolic is
/// refused. One whose dims all stay symbolic takes the measured path.
#[test]
fn a_graph_mixing_fixed_and_symbolic_caches_is_refused() {
    use serde_json::json;

    let symbolic = (json!("total_num_pages"), json!("max_num_pages"));
    let mixed = kv_artifact(
        "fixed-mixed",
        &[
            ("sliding_attention", json!(64), json!(24)),
            ("full_attention", symbolic.0.clone(), symbolic.1.clone()),
        ],
    );
    let err = fixed_kv(mixed.decoder()).expect_err("a mixed graph must refuse");
    assert!(err.contains("leaves it symbolic"), "{err}");
    let dynamic = kv_artifact("fixed-none", &[("", symbolic.0, symbolic.1)]);
    assert_eq!(fixed_kv(dynamic.decoder()), Ok(None));
}

/// An artifact whose one cache's leaf MAX marked for a host mirror, or
/// not.
fn hisparse_artifact(test: &str, offloads: bool) -> PipelineArtifact {
    let mut artifact = artifact(test);
    let mut cache = engine_core::pipeline_artifact::test_support::mha("latent", 2);
    cache.leaves[0].sparse_offload = offloads;
    artifact.kv_cache.caches = vec![KVCache::Mha(cache)];
    artifact
}

fn with_mirror(bytes: Option<usize>) -> Settings {
    Settings {
        hisparse_host_bytes: bytes,
        ..settings()
    }
}

/// The flag and the export's mirror come together or not at all, and a
/// mirror refuses what its kernels cannot serve.
#[test]
fn hisparse_needs_its_flag_and_refuses_what_it_does_not_serve() {
    let sparse = hisparse_artifact("hisparse-refusals", true);
    let dense = hisparse_artifact("hisparse-dense", false);
    assert_eq!(sparse_offload_refusal(&dense, &with_mirror(None)), None);
    assert_eq!(
        sparse_offload_refusal(&sparse, &with_mirror(Some(1 << 30))),
        None
    );
    let missing = sparse_offload_refusal(&sparse, &with_mirror(None)).expect("no flag");
    assert!(missing.contains("--hisparse-host-gb"), "{missing}");
    let stray = sparse_offload_refusal(&dense, &with_mirror(Some(1 << 30))).expect("no mirror");
    assert!(stray.contains("max export --hisparse-offload"), "{stray}");

    let mut split = sparse.clone();
    split.engine_config.parallel.dcp = 2;
    let dcp = sparse_offload_refusal(&split, &with_mirror(Some(1 << 30))).expect("dcp");
    assert!(dcp.contains("decode context parallelism"), "{dcp}");

    // A CPU export cannot serve the mirror, so it says so whether or not the
    // flag is set, rather than asking for a flag it would then refuse.
    let mut host = sparse.clone();
    host.engine_config.devices = vec![DeviceSpec {
        device_type: DeviceType::Cpu,
        id: -1,
    }];
    for bytes in [None, Some(1 << 30)] {
        let refused = sparse_offload_refusal(&host, &with_mirror(bytes)).expect("a CPU mirror");
        assert!(
            refused.contains("re-export it without --hisparse-offload"),
            "{refused}"
        );
    }
}

/// The decoder's `hisparse` group: one host and one hot table per device,
/// the hot tables `hot_width` wide, and the mirror.
fn hisparse_plan(hot_widths: &[i64]) -> DecoderPlan {
    let devices: Vec<_> = (0..hot_widths.len()).map(|d| format!("gpu:{d}")).collect();
    let lut_tables: Vec<_> = (devices.iter())
        .map(|device| serde_json::json!({"dtype": "int32", "shape": ["rows", "pages"], "device": device}))
        .collect();
    let hot_tables: Vec<_> = (hot_widths.iter().zip(&devices))
        .map(|(width, device)| {
            serde_json::json!({"dtype": "uint32", "shape": ["rows", width], "device": device})
        })
        .collect();
    let tree: engine_batch::Node = serde_json::from_value(serde_json::json!([
        {"name": "batch", "kind": "ragged_batch", "children": [
            {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
            {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
            {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"},
        ]},
        {"name": "hisparse", "kind": "hisparse", "children": [
            {"name": "host_table", "children": lut_tables},
            {"name": "hot_table", "children": hot_tables},
            {"name": "host_mirror", "dtype": "uint8", "shape": ["hisparse_mirror_bytes"],
             "device": "cpu:0"},
        ]},
    ]))
    .expect("the decoder's inputs");
    let dims = [
        ("total_seq_len", 64),
        ("rows", 8),
        ("logit_rows", 16),
        ("pages", 16),
        ("hisparse_mirror_bytes", 64),
    ]
    .map(|(name, size)| (name.to_owned(), size))
    .into();
    DecoderPlan::gathering(
        &tree,
        None,
        &dims,
        &crate::artifact::decoder_plan::Resources {
            data_parallel_degree: 1,
            n_devices: hot_widths.len(),
            compute: engine_batch::Compute::Gpus,
        },
        Some(LogitRows::Last),
    )
    .expect("the plan")
}

/// The hot pages are the hot table's static width less the state page,
/// and the decoder's tables and the export's cache must agree.
#[test]
fn hisparse_hot_pages_come_from_the_hot_table() {
    let sparse = hisparse_artifact("hisparse-shape", true);
    let mirror = with_mirror(Some(1 << 30));
    assert_eq!(
        hisparse_shape(&sparse, &hisparse_plan(&[113, 113]), &mirror),
        Ok(Some((1 << 30, 112)))
    );
    let ragged =
        hisparse_shape(&sparse, &hisparse_plan(&[113, 65]), &mirror).expect_err("two hot widths");
    assert!(ragged.contains("disagree"), "{ragged}");
    let dense = hisparse_artifact("hisparse-shape-dense", false);
    let stray = hisparse_shape(&dense, &hisparse_plan(&[113]), &with_mirror(None))
        .expect_err("tables without a mirror");
    assert!(stray.contains("no cache offloads"), "{stray}");
    let untabled = hisparse_shape(
        &sparse,
        &plan_over(
            serde_json::json!([{"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["rows"], "device": "gpu:0"},
                {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "cpu:0"},
            ]}]),
            None,
        ),
        &mirror,
    )
    .expect_err("a mirror without tables");
    assert!(untabled.contains("takes no HiSparse tables"), "{untabled}");
}

/// A binomial-only flag is refused unless the artifact records the binomial
/// profile, as `--watermark-thinking-enabled` is without any profile: either
/// would otherwise boot and serve every request unmarked.
#[test]
fn binomial_flags_need_the_binomial_profile() {
    use engine_batch::{Binding, Device, Dim, Field, Kind, Slot};
    use engine_core::watermark::{
        WatermarkProfileId,
        binomial::{CAPACITY_DIM, Dims, Mode, Settings},
    };

    let config = |mode, delta, thinking_enabled| WatermarkConfig {
        thinking_enabled,
        binomial: Settings::new(mode, delta, !thinking_enabled).unwrap(),
    };
    // A binomial layout: per-step words and the carried state, one replica.
    let width = i64::try_from(
        Dims {
            window: 4,
            capacity: 4096,
        }
        .slot_words(),
    )
    .unwrap();
    let mut slots: Vec<Slot> = [("binomial_words", "uint64"), ("state", "int32")]
        .into_iter()
        .map(|(name, dtype)| Slot {
            path: format!("watermark.{name}.0"),
            group: "watermark".into(),
            group_path: "watermark".into(),
            kind: Kind::Watermark,
            field: Field::WatermarkInput,
            name: name.into(),
            index: vec![0],
            device: Device::Gpu(0),
            dtype: dtype.into(),
            binding: Binding::Persistent,
            max_shape: None,
        })
        .collect();
    let shapes = vec![
        vec![Dim::Symbolic("rows".into()), Dim::Static(8)],
        vec![Dim::Symbolic("rows".into()), Dim::Static(width)],
    ];
    let dims = [("rows".to_owned(), 4), (CAPACITY_DIM.to_owned(), 4096)].into();
    let binomial = WatermarkLayout::from_inputs(
        &mut slots,
        &shapes,
        &dims,
        1,
        1,
        Some(WatermarkProfileId::Binomial),
    )
    .unwrap()
    .unwrap();

    let defaults = config(Mode::PerRequest, 0.0, false);
    assert!(check_watermark_flags(&defaults, None).is_ok());
    let enforced = config(Mode::EnforceAll, 2.0, true);
    assert!(check_watermark_flags(&enforced, Some(&binomial)).is_ok());
    let why = check_watermark_flags(&config(Mode::EnforceAll, 2.0, false), None).unwrap_err();
    assert!(why.contains("--watermark-mode"), "{why}");
    let why = check_watermark_flags(&config(Mode::PerRequest, 0.5, false), None).unwrap_err();
    assert!(why.contains("--watermark-delta"), "{why}");
    let why = check_watermark_flags(&config(Mode::PerRequest, 0.0, true), None).unwrap_err();
    assert!(why.contains("--watermark-thinking-enabled"), "{why}");
}
