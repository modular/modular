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

// Test fixtures are integers with small magnitudes; the standard
// truncation lints don't add value here.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use engine_core::{KvAttn, KvStorage};
use hashbrown::HashSet;

use super::*;
use crate::spec_capture::Eviction;

/// A decode key with `field` in its first group slot: distinct per
/// argument, for the tests that capture arbitrary shapes.
fn decode_key(field: usize) -> DecodeKey {
    DecodeKey::new(1, &[field])
}

/// A warmup row with a cached prefix carries a boundary token, as a served
/// one does, so a graph that replays it can run the warmup; one without a
/// cached prefix carries none.
#[test]
fn a_cached_prefill_warmup_row_carries_its_boundary_token() {
    let cached = build_synthetic_prefill_batch(4, 16);
    assert_eq!(cached.sequences[0].prefill_replay_token, Some(0));
    let fresh = build_synthetic_prefill_batch(4, 0);
    assert_eq!(fresh.sequences[0].prefill_replay_token, None);
}

/// The legacy boot's capture geometry for `model` under `config`.
fn geometry(config: &Config, model: &ModelParams) -> CaptureGeometry {
    CaptureGeometry::from_registry(config, model)
}

/// The DP2 fixture: two devices, one per replica, under a registry entry
/// served at data-parallel degree 2 — the one family that captures a split
/// shape on demand (`prepare_replay`) and whose warmup descends its own
/// ladder. Replicas are derived from the run's ordinals, so a DP2 model on a
/// one-device bridge has no replica to stage for.
fn dp2_fixture() -> (
    UnifiedKv,
    engine_core::test_util::FakeBridge,
    Config,
    ModelParams,
) {
    use crate::kv_leaves::{
        test_models,
        test_models::{LAYERS, Shape},
    };

    let shape = Shape::default();
    let mut model = test_models::model(shape);
    // `data_parallel_degree` is the registry name's; the leaves are the shared
    // fixture's, re-spanned over two devices and narrowed to the one KV group
    // the fixture's state pool is sized for (a split key carries a partition
    // count per group per replica).
    model.data_parallel = 2;
    assert_eq!(model.data_parallel_degree(), 2);
    model.kv_cache_configs.truncate(1);
    model.input_slots.kv_cache_group_start = smallvec::smallvec![4];
    model.input_slots.state_pool = Some(engine_core::StatePoolSlots::pooled_from_devices(
        18, LAYERS, 2,
    ));
    let config = Config {
        device_ordinals: vec![0, 1],
        ..test_models::config(shape)
    };
    let rt = engine_core::test_util::FakeBridge::new().with_devices(2);
    let rig = crate::unified_test_rig::Rig::of_on(&config, &model, 64 << 20, rt);
    (rig.kv, rig.rt, config, model)
}

/// An on-demand DP2 capture syncs the devices before the bridge claims the
/// eager room, so frees behind the work in flight count. A refusal is not
/// a failure: the key tries again at each power-of-two miss, and captures
/// once the room is back.
#[test]
fn an_on_demand_dp2_capture_syncs_first_and_retries_a_refusal() {
    let (kv, rt, config, model) = dp2_fixture();
    let mut rt = rt.with_graph_recording();
    let mut pim = PersistentInputMap::new(&config, &model, &mut rt, &kv, None);
    let mut mgr = GraphCaptureManager::new(&config, &model);
    let (batch, held) = crate::unified_warmup::claim_decode(&kv, &[1, 1], 64).expect("fits");
    let syncs = rt.synchronize_devices_calls();

    rt.set_capture_headroom(&[1; 2]);
    for _ in 0..4 {
        assert!(mgr.prepare_replay(&mut rt, &mut pim, &batch).is_some());
    }
    assert!(rt.capture_refused());
    assert_eq!(
        rt.synchronize_devices_calls() - syncs,
        3,
        "the first miss, then the second and the fourth"
    );
    assert_eq!(mgr.captured_count(), 0);

    rt.set_capture_headroom(&[]);
    for _ in 4..8 {
        assert!(mgr.prepare_replay(&mut rt, &mut pim, &batch).is_some());
    }
    assert_eq!(mgr.captured_count(), 1, "the eighth miss captures");
    assert_eq!(rt.synchronize_devices_calls() - syncs, 4);
    let capture = rt
        .execution_order()
        .iter()
        .position(|op| *op == "capture")
        .expect("captured");
    assert_eq!(rt.device_sync_positions().last(), Some(&capture));
    assert!(mgr.prepare_replay(&mut rt, &mut pim, &batch).is_some());
    assert_eq!(
        rt.synchronize_devices_calls() - syncs,
        4,
        "a replay syncs nothing"
    );
    drop(held);
}

/// The non-greedy builder differs from the greedy one in exactly one
/// field: every row's temperature. Anything else drifting between the two
/// would capture a graph the replay path never feeds.
#[test]
#[allow(clippy::float_cmp)] // Exact match on the literal the builder sets.
fn nongreedy_synthetic_batch_only_sets_temperature() {
    let greedy = build_synthetic_batch(3, 64);
    let nongreedy = build_synthetic_batch_nongreedy(3, 64);
    // Asserted first so it stays live independently of the per-row checks
    // below: under 10, capture bakes `nn/topk.mojo`'s allocating branch in.
    assert!(
        crate::gemma_mtp_spec_step_executor::GemmaMtpSpecStepExecutor::sampling_params_from_batch(
            &nongreedy
        )
        .max_k
            >= 10,
        "capture warmup must clear nn/topk.mojo's adjusted_max_k >= 10 FI \
             dispatch threshold",
    );
    assert_eq!(greedy.tokens, nongreedy.tokens);
    assert_eq!(greedy.row_offsets, nongreedy.row_offsets);
    assert_eq!(greedy.sequences.len(), nongreedy.sequences.len());
    for (g, n) in greedy.sequences.iter().zip(&nongreedy.sequences) {
        assert_eq!(n.sampling.temperature, 1.0);
        let mut sampling = n.sampling.clone();
        sampling.temperature = g.sampling.temperature;
        assert_eq!(g.sampling, sampling);
        assert_eq!(g.id, n.id);
        assert_eq!(g.active_tokens, n.active_tokens);
        assert_eq!(g.cached_token_count, n.cached_token_count);
        assert_eq!(g.page_ids, n.page_ids);
        assert_eq!(g.is_prefilling, n.is_prefilling);
    }
}

/// A pinned claim stages, and keys as, what the parent staged by writing
/// the context limit over a live claim's host bound after the claim: the
/// same key (the HIP MLA split on the live length), the same dispatch
/// records, live row lengths, and the limit as every class's host bound.
/// Run on the GLM-5.3-Flash FP8 EP self-sized sparse MLA shape (verify
/// steps, fed margin set), MiniMax-M3's dense-keyed decode, and the GLM-5.3
/// NVFP4 TP8 fixture's HIP-keyed decode under the qualifiers its removed
/// registry entry carried.
#[test]
fn a_pinned_claim_stages_what_the_post_claim_write_staged() {
    let tp8 = Config {
        device_ordinals: (0..8).collect(),
        max_batch_size: 4,
        max_seq_len: 16_384,
        ..Config::default()
    };
    let small = Config {
        max_batch_size: 4,
        max_seq_len: 16_384,
        ..Config::default()
    };
    let registered = |id| engine_core::model_registry::params_for_id(id).expect("registered");
    let hip_qualifiers = engine_kv::CaptureQualifiers {
        mla_hip_split: true,
        pins_cache_bound: true,
    };
    let cases = [
        (self_sized_sparse_mla(), small.clone(), Some(K), 2, None),
        (
            registered("modular/MiniMax-M3.1-preview-6L"),
            small.clone(),
            None,
            0,
            None,
        ),
        (
            engine_core::test_models::glm_5_3_nvfp4(),
            tp8,
            None,
            0,
            Some(hip_qualifiers),
        ),
    ];
    // A single legacy MLA group under the HIP split and a pinned bound:
    // the one key that reads the host bound, which no registered entry
    // qualifies for today.
    let mut hip = self_sized_sparse_mla();
    hip.name = "test/legacy-mla".into();
    hip.kv_cache_configs[0].attn = KvAttn::mla(16);
    hip.kv_cache_configs[0].dispatch_metadata.partition_policy =
        engine_core::PartitionPolicy::Legacy;
    let cases =
        cases
            .into_iter()
            .chain(std::iter::once((hip, small, None, 0, Some(hip_qualifiers))));
    for (model, config, verify_width, fed, qualifiers) in cases {
        let (kv, _rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 4 << 30);
        kv.cache().set_fed_margin(fed);
        let registry = geometry(&config, &model);
        let geometry = CaptureGeometry {
            verify_width,
            qualifiers: qualifiers.unwrap_or(registry.qualifiers),
            ..registry
        };
        assert!(geometry.qualifiers.pins_cache_bound, "{}", model.name);
        let bound = capture_host_bound(&geometry).expect("fits u32");
        let mut mgr = GraphCaptureManager::with_geometry(geometry);
        mgr.sm_count = kv.cache().sm_count();
        let claim = |rows, length, bound| match verify_width {
            None => crate::unified_warmup::claim_decode_pinned(&kv, &[rows], length, bound),
            Some(k) => crate::unified_warmup::claim_verify_pinned(&kv, rows, length, k, bound),
        };
        for (rows, length) in [(1, 1), (2, 600), (4, 5000)] {
            let what = format!("{} rows={rows} length={length}", model.name);
            // The parent: a live claim keyed as it stands, then the
            // context limit written over every class's host bound.
            let (live, held) = claim(rows, length, None).expect("the pool holds it");
            let parent_key = mgr.decode_key(&live);
            let mut parent = live.kv_inputs.clone();
            for class in &mut parent.classes {
                class.max_lengths[1] = bound.expect("pinned");
            }
            crate::unified_warmup::release(&kv, &held);
            let (pinned, held) = claim(rows, length, bound).expect("the pool holds it");
            assert_eq!(
                mgr.claimed_key(&kv, &pinned, length, verify_width),
                parent_key,
                "{what}"
            );
            let staged = &pinned.kv_inputs;
            assert_eq!(staged.classes.len(), parent.classes.len(), "{what}");
            for (class, want) in staged.classes.iter().zip(&parent.classes) {
                assert_eq!(class.max_lengths, want.max_lengths, "{what}");
                assert_eq!(class.cache_lengths, want.cache_lengths, "{what}");
            }
            assert_eq!(
                staged.per_group_dispatch_metadata, parent.per_group_dispatch_metadata,
                "{what}"
            );
            for (step, want) in pinned.kv_steps.iter().zip(&live.kv_steps) {
                assert_eq!(step.per_group_dispatch, want.per_group_dispatch, "{what}");
                assert_eq!(step.mixed_step_split, want.mixed_step_split, "{what}");
                // The one delta from the parent: each step names the
                // bound the classes it merges into stage, where the
                // parent's steps kept the live length.
                assert_eq!(
                    step.max_lengths,
                    [want.max_lengths[0], bound.expect("pinned")],
                    "{what}"
                );
            }
            crate::unified_warmup::release(&kv, &held);
        }
    }
}

/// A pinned data-parallel claim keys as the parent's live claim did,
/// under the HIP MLA split too: a replica key carries no field the host
/// bound reaches.
#[test]
fn a_pinned_dp_claim_keys_as_the_live_claim() {
    let mut model = self_sized_sparse_mla();
    // An EP8/DP2 entry's name sets two replicas over the eight devices.
    model.data_parallel = 2;
    model.kv_cache_configs[0].attn = KvAttn::mla(64);
    model.kv_cache_configs[0].dispatch_metadata.partition_policy =
        engine_core::PartitionPolicy::Legacy;
    let config = Config {
        device_ordinals: (0..8).collect(),
        max_batch_size: 8,
        max_seq_len: 16_384,
        ..Config::default()
    };
    let (kv, _rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 4 << 30);
    assert_eq!(kv.replicas(), 2);
    let registry = geometry(&config, &model);
    assert_eq!(registry.data_parallel_degree, 2);
    let geometry = CaptureGeometry {
        qualifiers: engine_kv::CaptureQualifiers {
            mla_hip_split: true,
            pins_cache_bound: true,
        },
        ..registry
    };
    let bound = capture_host_bound(&geometry).expect("fits u32");
    let mut mgr = GraphCaptureManager::with_geometry(geometry);
    mgr.sm_count = kv.cache().sm_count();
    for counts in dp_warmup_shapes(4) {
        let (live, held) = crate::unified_warmup::claim_decode_pinned(&kv, &counts, 1, None)
            .expect("the pool holds it");
        let parent_key = mgr.decode_key(&live);
        crate::unified_warmup::release(&kv, &held);
        let (pinned, held) = crate::unified_warmup::claim_decode_pinned(&kv, &counts, 1, bound)
            .expect("the pool holds it");
        assert_eq!(
            pinned.kv_inputs.classes[0].max_lengths[1],
            bound.expect("pinned")
        );
        assert_eq!(
            mgr.claimed_key(&kv, &pinned, 1, None),
            parent_key,
            "{counts:?}"
        );
        crate::unified_warmup::release(&kv, &held);
    }
}

/// A context limit past the `u32` host bound pins nothing a capture
/// could stage, so the warmup captures nothing.
#[test]
fn a_capture_bound_that_cannot_be_set_is_an_error() {
    let model = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-6L")
        .expect("registered");
    let bounded = |max_seq_len| {
        geometry(
            &Config {
                max_seq_len,
                ..Config::default()
            },
            &model,
        )
    };
    assert_eq!(capture_host_bound(&bounded(4096)), Ok(Some(4096)));
    let err = capture_host_bound(&bounded(usize::MAX)).expect_err("too wide");
    assert!(err.contains("u32"), "{err}");
    let plain = geometry(&Config::default(), &ModelParams::default());
    assert_eq!(capture_host_bound(&plain), Ok(None));
}

#[test]
fn device_cache_lengths_change_without_changing_the_capture_key() {
    use engine_core::{DispatchMetadataSchema, KVCacheConfig};
    let model = ModelParams {
        kv_cache_configs: smallvec::smallvec![KVCacheConfig {
            num_layers: 3,
            num_kv_heads: 4,
            head_dim: 128,
            dispatch_metadata: DispatchMetadataSchema::device_batch_cache_length(),
            ..Default::default()
        }],
        page_size: 128,
        ..ModelParams::default()
    };
    let config = Config {
        max_batch_size: 8,
        max_seq_len: 8192,
        ..Config::default()
    };
    let mgr = GraphCaptureManager::new(&config, &model);
    let mut batch = build_synthetic_batch(3, 1);
    batch.kv_inputs.per_group_dispatch_metadata = smallvec::smallvec![smallvec::smallvec![3, 700]];
    let key = mgr.decode_key(&batch);
    batch.kv_inputs.per_group_dispatch_metadata[0][1] = 8192;
    assert_eq!(mgr.decode_key(&batch), key);
    batch.sequences.pop();
    assert_ne!(mgr.decode_key(&batch), key);
}

// Seven unread groups add no field, so the key is the batch size
// whatever the records hold.
#[test]
fn unread_records_key_on_batch_size_alone() {
    let group = engine_core::KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 1,
        head_dim: 512,
        arity: 1,
        dispatch_metadata: engine_core::DispatchMetadataSchema::mla().into_unread(),
        attn: KvAttn::mla(64),
        ..Default::default()
    };
    let model = ModelParams {
        kv_cache_configs: smallvec::smallvec![group; 7],
        ..ModelParams::default()
    };
    let config = Config {
        max_batch_size: 8,
        max_seq_len: 4096,
        ..Config::default()
    };
    let mgr = GraphCaptureManager::new(&config, &model);
    let mut batch = build_synthetic_batch(3, 1);
    batch.kv_inputs.per_group_dispatch_metadata = model
        .kv_cache_configs
        .iter()
        .map(|kv| smallvec::smallvec![3; kv.dispatch_metadata.len()])
        .collect();
    let key = mgr.decode_key(&batch);
    assert_eq!(key, DecodeKey::new(3, &[]));
    for row in &mut batch.kv_inputs.per_group_dispatch_metadata {
        row.fill(9);
    }
    assert_eq!(mgr.decode_key(&batch), key);
}

#[test]
fn dp_keys_distinguish_unequal_and_empty_replicas() {
    let mut model =
        engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8").unwrap();
    model.data_parallel = 2;
    let mut mgr = GraphCaptureManager::new(
        &Config {
            device_ordinals: (0..8).collect(),
            ..Config::default()
        },
        &model,
    );
    mgr.sm_count = 148;
    let mut batch = build_synthetic_batch(3, 1);
    batch.kv_inputs.per_group_dispatch_metadata = model
        .kv_cache_configs
        .iter()
        .map(|kv| {
            if kv.dispatch_metadata.len() == 4 {
                smallvec::smallvec![3, 1, 1, 2]
            } else {
                smallvec::smallvec![3, 2]
            }
        })
        .collect();
    batch.kv_inputs.classes[0].cache_lengths = smallvec::smallvec![1, 1, 1];
    let mut keys = HashSet::new();
    for n0 in 0..=3 {
        batch.data_parallel_splits = smallvec::smallvec![0, n0, 3];
        assert!(keys.insert(mgr.decode_key(&batch)));
    }
    batch.data_parallel_splits = smallvec::smallvec![0, 1, 3];
    let short = mgr.decode_key(&batch);
    batch.kv_inputs.classes[0].cache_lengths[0] = 8192;
    assert_ne!(short, mgr.decode_key(&batch));
    batch.kv_inputs.classes[0].cache_lengths = smallvec::smallvec![12, 1200, 12000];
    let key = mgr.decode_key(&batch);
    batch.kv_inputs.per_group_dispatch_metadata[0][1] = 192_000;
    assert_eq!(key, mgr.decode_key(&batch));
}

#[test]
fn dp_keys_separate_cache_bucket_boundaries_even_when_partition_counts_match() {
    let mut model =
        engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8").unwrap();
    model.data_parallel = 2;
    let config = Config {
        device_ordinals: (0..8).collect(),
        max_seq_len: 192_000,
        ..Config::default()
    };
    let mut mgr = GraphCaptureManager::new(&config, &model);
    mgr.sm_count = 148;
    let mut batch = build_synthetic_batch(2, 0);
    batch.data_parallel_splits = smallvec::smallvec![0, 1, 2];
    batch.kv_inputs.per_group_dispatch_metadata = model
        .kv_cache_configs
        .iter()
        .map(|kv| {
            if kv.dispatch_metadata.len() == 4 {
                smallvec::smallvec![2, 1, 1, 2]
            } else {
                smallvec::smallvec![2, 2]
            }
        })
        .collect();
    batch.kv_inputs.classes[0].cache_lengths = smallvec::smallvec![511, 511];
    let first = mgr.decode_key(&batch);
    batch.kv_inputs.classes[0].cache_lengths[0] = 512;
    let crossed0 = mgr.decode_key(&batch);
    assert_ne!(first, crossed0);
    batch.kv_inputs.classes[0].cache_lengths[0] = 700;
    assert_eq!(crossed0, mgr.decode_key(&batch));
    batch.kv_inputs.classes[0].cache_lengths[1] = 512;
    assert_ne!(crossed0, mgr.decode_key(&batch));
    batch.kv_inputs.classes[0].cache_lengths = smallvec::smallvec![131_071, 131_071];
    let lower = mgr.decode_key(&batch);
    batch.kv_inputs.classes[0].cache_lengths = smallvec::smallvec![131_072, 131_072];
    let capped = mgr.decode_key(&batch);
    assert_ne!(lower, capped);
    batch.kv_inputs.classes[0].cache_lengths = smallvec::smallvec![191_999, 191_999];
    assert_eq!(capped, mgr.decode_key(&batch));
}

/// A replica's key carries its group's partition-policy count: on
/// `Ladder512` a 128-key window holds it at one partition and an
/// unwindowed group snaps down to the ladder, where a `Legacy` group keeps
/// the capped power of two whatever its window.
#[test]
fn dp_keys_carry_each_groups_policy_partition_count() {
    use engine_core::{KVCacheConfig, PartitionPolicy};
    for (policy, window, replica_np) in [
        (PartitionPolicy::Ladder512, Some(128), [1, 1]),
        (PartitionPolicy::Ladder512, None, [1, 64]),
        (PartitionPolicy::Legacy, Some(128), [1, 32]),
    ] {
        let mut model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
                .unwrap();
        model.data_parallel = 2;
        let mut kv = KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 8,
            head_dim: 128,
            storage: KvStorage::paged(window),
            ..Default::default()
        };
        kv.dispatch_metadata.partition_policy = policy;
        model.kv_cache_configs = smallvec::smallvec![kv];
        let config = Config {
            device_ordinals: (0..8).collect(),
            max_seq_len: 192_000,
            ..Config::default()
        };
        let mut mgr = GraphCaptureManager::new(&config, &model);
        mgr.sm_count = 148;
        let mut batch = build_synthetic_batch(2, 0);
        batch.data_parallel_splits = smallvec::smallvec![0, 1, 2];
        batch.kv_inputs.per_group_dispatch_metadata =
            smallvec::smallvec![smallvec::smallvec![2, 1, 1, 2]];
        // Replica 0 reads 13 keys (bound 16, code 5), replica 1 100,001
        // (bound 131,072, code 18), each on two KV heads per device.
        batch.kv_inputs.classes[0].cache_lengths = smallvec::smallvec![12, 100_000];
        assert_eq!(
            mgr.decode_key(&batch),
            DecodeKey::new(2, &[replica_np[0], replica_np[1], 5, 18, 1]),
            "{policy:?} window {window:?}"
        );
    }
}

/// A DP2 model whose first group is MLA (one latent head, its own Q head
/// count) keys exactly the partition count the record staged: the key's
/// per-replica fields come from the one derivation the record stages
/// through (`replica_capture_num_partitions`), so the two cannot disagree
/// over the MLA fan-out, where the record's curve (`compute_num_partitions`,
/// off the KV head count) and the one the key used to hash
/// (`num_partitions_for`, off the Q head count) differ. The record is what
/// the eager path really staged — `PersistentInputMap::update` over a real
/// two-replica batch — not a hand-built stand-in. The second pass pins the
/// bound an indexer-scratch capture keys on: with capture enabled the
/// context limit replaces the live context on both sides, through the
/// geometry field the key reads it from. The third pass keys a GQA group
/// under an attention TP degree set apart from the devices per replica:
/// the key reads the record's devices per replica, not that degree.
#[test]
#[allow(clippy::too_many_lines)] // one fixture, three passes over it
fn dp_keys_agree_with_the_records_an_mla_group_stages() {
    use engine_core::{
        BatchRow, BatchView, DispatchMetadataField, KvAdmit, KvStepInputs, RequestId, StepPhase,
        config::IndexerScratchGeometry, ready_batch::SequenceInfo,
    };

    for (enable_capture, indexer_geometry, gqa) in [
        (false, false, false),
        (true, true, false),
        (false, false, true),
    ] {
        let shape = crate::kv_leaves::test_models::Shape::default();
        let cfg = Config {
            device_ordinals: (0..2).collect(),
            max_batch_size: 8,
            max_seq_len: 2048,
            enable_graph_capture: enable_capture,
            ..crate::kv_leaves::test_models::config(shape)
        };
        let base = crate::kv_leaves::test_models::model(shape);
        let mut model = ModelParams {
            data_parallel: 2,
            input_slots: base
                .input_slots
                .with_kv_mixed_step_split()
                .module_v3(2)
                .expect("the fixture template expands"),
            ..base
        };
        // Outside the GQA pass, group 0 is MLA: one latent head, sixteen Q heads, the Legacy
        // policy — the fan-out the record and the old key curve disagree
        // over. Group 1 stays a plain GQA group.
        if gqa {
            // Enough heads that one device's occupancy, not the cache
            // length, bounds the split at these lengths.
            model.kv_cache_configs[0].num_kv_heads = 128;
        } else {
            let mut group0 = model.kv_cache_configs[0].clone();
            group0.num_kv_heads = 1;
            group0.attn = KvAttn::mla(16);
            model.kv_cache_configs[0] = group0;
        }
        let lens: [u32; 2] = if gqa { [1100, 1200] } else { [600, 700] };
        // The second group reads as unread, so it keys no field: the
        // MLA group is the one under test, and the shape stays inside
        // the six-field budget the packed key carried when this test
        // was written.
        model.kv_cache_configs[1].dispatch_metadata.unread = true;
        if indexer_geometry {
            model.indexer_scratch_geometry = Some(IndexerScratchGeometry {
                index_heads: 4,
                block_size: 128,
            });
        }
        let (kv, mut rt) = crate::kv_leaves::test_models::unified_for(
            &cfg,
            &model,
            if gqa { 2 << 30 } else { 256 << 20 },
        );
        let mut pim = crate::PersistentInputMap::new(&cfg, &model, &mut rt, &kv, None);
        let mut mgr = GraphCaptureManager::new(&cfg, &model);
        let sm_count = kv.cache().sm_count();
        mgr.sm_count = sm_count;
        if gqa {
            // One device per replica; the attention's degree says two.
            mgr.geometry.attention.tp_degree = 2;
            let at = |devices| {
                crate::persistent_input_map::replica_capture_num_partitions(
                    &model.kv_cache_configs[0],
                    devices,
                    sm_count,
                    1,
                    lens[0] as usize + 1,
                    true,
                    None,
                )
            };
            assert_ne!(at(1), at(2), "the two device counts must key apart");
        }

        // One decode row per replica, at lengths whose live contexts
        // (601 and 701) sit past the split-K chunk: the counts move off
        // the floor, where the two MLA curves differ.
        let mut batch = ReadyBatch::default();
        let mut steps: Vec<KvStepInputs> = Vec::new();
        let mut splits: SmallVec<[usize; 3]> = SmallVec::from_slice(&[0]);
        for (replica, cache_len) in [(0u32, lens[0]), (1, lens[1])] {
            let id = u64::from(replica) + 1;
            let toks: Vec<u32> = (0..=cache_len).map(|i| i + 1).collect();
            kv.cache()
                .admit(&KvAdmit {
                    id: RequestId(id),
                    tokens: &toks,
                    media: &[],
                    through: cache_len + 1,
                    replica,
                    tier: None,
                    hint: None,
                })
                .expect("admit");
            kv.cache()
                .grow(RequestId(id), cache_len + 1, 0)
                .expect("grow");
            let rows = [BatchRow {
                id: RequestId(id),
                cache_len,
                query_len: 1,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            }];
            steps.push(kv.cache().build_step(&BatchView {
                forward: u64::from(replica) + 1,
                rows: &rows,
                pad_to: 1,
                decode_width: 1,
            }));
            batch.sequences.push(SequenceInfo {
                id: RequestId(id),
                active_tokens: smallvec::smallvec![0],
                cached_token_count: cache_len as usize,
                ..SequenceInfo::default()
            });
            batch.tokens.push(0);
            splits.push(batch.sequences.len());
        }
        batch.row_offsets = (0..=batch.tokens.len() as u32).collect();
        batch.data_parallel_splits = splits;
        batch.attach_kv_steps(steps, kv.bindings());

        // Precondition, both passes: the fixture's shape sits where
        // the values that must agree below can differ, so neither
        // pass's agreement is vacuous. The record's curve at the live
        // context differs from the same curve over the bucketed bound.
        // Live-bound pass: the key used to hash the bucketed bound, so
        // the old key would have failed it. Indexer pass: the bound pins
        // the record's count at the bucketed context, so a key that lost
        // the bound would disagree with the pinned record.
        assert_ne!(
            engine_kv::dispatch::replica_num_partitions(
                engine_core::PartitionPolicy::Legacy,
                model.kv_cache_configs[0].sliding_window(),
                1,
                601,
                1,
                sm_count,
            ),
            engine_kv::dispatch::replica_num_partitions(
                engine_core::PartitionPolicy::Legacy,
                model.kv_cache_configs[0].sliding_window(),
                1,
                crate::persistent_input_map::dp_capture_context_bound(601, cfg.max_seq_len,),
                1,
                sm_count,
            ),
            "the bound's bucketed context must sit off the live context's curve"
        );

        pim.update(&mut rt, &batch);
        let key = mgr.decode_key(&batch);
        let mut field = 0;
        for (g, kv_group) in model.kv_cache_configs.iter().enumerate() {
            if kv_group.dispatch_metadata.unread
                || !kv_group
                    .dispatch_metadata
                    .fields
                    .contains(&DispatchMetadataField::NumPartitions)
            {
                continue;
            }
            let np = kv_group
                .dispatch_metadata
                .fields
                .iter()
                .position(|f| *f == DispatchMetadataField::NumPartitions)
                .expect("the schema carries NumPartitions");
            for replica in 0..2 {
                assert_eq!(
                    key.fields[field],
                    usize::try_from(pim.staged_dp_dispatch_record(g, replica)[np])
                        .expect("a partition count"),
                    "group {g} replica {replica} (capture {enable_capture}): \
                         the key must hash what the record staged",
                );
                field += 1;
            }
        }
    }
}

#[test]
fn dp_context_bound_is_upper_bounded_and_rounds_at_exact_boundaries() {
    use crate::persistent_input_map::dp_capture_context_bound;
    for (live, expected) in [
        (0, 0),
        (1, 1),
        (511, 512),
        (512, 512),
        (513, 1024),
        (131_072, 131_072),
        (131_073, 192_000),
        (192_000, 192_000),
    ] {
        assert_eq!(dp_capture_context_bound(live, 192_000), expected);
    }
}

#[test]
fn dp_warmup_has_bounded_exact_shapes_and_benchmark_sizes() {
    let shapes = dp_warmup_shapes(40);
    assert_eq!(shapes.len(), 21);
    for counts in [[1, 0], [0, 1], [8, 8], [16, 16], [40, 40]] {
        assert!(shapes.contains(&counts));
    }
    assert!(!shapes.contains(&[7, 9]));
    assert!(shapes.iter().all(|counts| counts.iter().all(|&v| v <= 40)));
}

// --- Minted graph keys -------------------------------------------------

/// The minted graph key is per unit, so two decode keys can never share
/// one: a collision would be silent — the wrong graph replays. Every
/// field of the key is enumerated, each variant is captured, and no two
/// minted graph keys may match; one key keeps the graph key it captured
/// with for as long as the manager lives.
#[test]
fn minted_graph_keys_separate_every_distinct_decode_key() {
    let mut mgr = GraphCaptureManager::new(&Config::default(), &ModelParams::default());
    let mut rt = engine_core::test_util::FakeBridge::new();
    let mut forward = RecordingForward::default();
    let batch = build_synthetic_batch(1, 0);
    let base = DecodeKey::new(2, &[3, 5, 7]);
    // One variant per field: the batch size and each group field.
    let mut keys = vec![base.clone(), DecodeKey::new(3, &[3, 5, 7])];
    for field in 0..base.fields.len() {
        let mut fields = base.fields.clone();
        fields[field] += 1;
        keys.push(DecodeKey::new(2, &fields));
    }
    let mut graphs = std::collections::HashMap::new();
    for key in &keys {
        assert!(mgr.capture_one(&mut rt, &mut forward, key, &batch));
        // One key, one unit, one graph key, on every lookup.
        let index = mgr.store.find_exact(key).expect("captured under its key");
        assert_eq!(mgr.store.find_exact(key), Some(index));
        let graph = mgr.store[index].graph;
        assert_eq!(mgr.store[index].payload.graph_key, graph);
        graphs.insert(key.clone(), graph);
    }
    assert_eq!(graphs.len(), keys.len());
    let minted: HashSet<u64> = graphs.values().copied().collect();
    assert_eq!(
        minted.len(),
        keys.len(),
        "two decode keys minted one graph key: {graphs:?}"
    );
}

/// The store retains a decode graph under its key and answers only
/// that key: the plain surface has no coverage, so a shape that was
/// not captured misses however close it looks.
#[test]
fn the_store_retains_a_decode_graph_under_exactly_its_key() {
    let mut store = crate::spec_capture::CaptureStore::<DecodeKey, CapturedEntry>::new();
    let key = DecodeKey::new(4, &[8, 2]);
    let graph = store.mint_graph_key(PLAIN_DECODE_GRAPH_TAG);
    let index = store.insert(key.clone(), graph, CapturedEntry::default());
    assert_eq!(store.find_exact(&key), Some(index));
    assert_eq!(store.find_exact(&DecodeKey::new(5, &[8, 2])), None);
    assert_eq!(store.find_exact(&DecodeKey::new(4, &[8, 3])), None);
    assert_eq!(store[index].graph, graph);
    assert_eq!(store.len(), 1);
}

#[test]
fn mla_capture_keys_preserve_hip_launches_at_every_context_length() {
    // GLM-5.3 NVFP4's MLA group alone, under the HIP split its removed
    // registry entry qualified for at TP8: a single dense group keys on
    // the HIP launch.
    let mut model = engine_core::test_models::glm_5_3_nvfp4();
    model.kv_cache_configs.truncate(1);
    let config = Config {
        device_ordinals: (0..8).collect(),
        max_seq_len: 32768,
        ..Config::default()
    };
    let mut qualified = geometry(&config, &model);
    qualified.qualifiers.mla_hip_split = true;
    let mut manager = GraphCaptureManager::with_geometry(qualified.clone());
    manager.sm_count = 256;
    for size in [1, 2, 4, 8, 16] {
        let key = |length: usize| {
            let mut batch = build_synthetic_batch(size, length);
            let np = engine_kv::dispatch::mla_num_partitions(size, length + 1, 1, 8, 256);
            batch.kv_inputs.classes[0].max_lengths =
                smallvec::smallvec![1, u32::try_from(length + 1).expect("cache length")];
            batch.kv_inputs.per_group_dispatch_metadata = smallvec::smallvec![smallvec::smallvec![
                i64::try_from(size).unwrap(),
                1,
                i64::try_from(np).unwrap(),
                0,
                0,
                0
            ]];
            manager.decode_key(&batch)
        };
        let captured: HashSet<_> = qualified
            .reachable_partition_shapes(256, size)
            .iter()
            .map(|shape| key(shape.cache_length))
            .collect();
        let mut hip_by_key = std::collections::HashMap::new();
        for length in 1..config.max_seq_len {
            let key = key(length);
            let hip = engine_kv::dispatch::hip_mla_num_partitions(size, length + 1, 8, 256, 1);
            if let Some(previous) = hip_by_key.insert(key.clone(), hip) {
                assert_eq!(
                    previous, hip,
                    "one key changed HIP launch at batch {size}, length {length}"
                );
            }
            assert!(
                captured.contains(&key),
                "uncaptured batch {size}, length {length}"
            );
        }
    }
}

// --- GraphCaptureManager construction --------------------------------

/// A MiniMax-M3 dense decode key at TP2: the dense group (three 128-wide
/// layers, the default split-K schema) plus the two MSA groups' two-field
/// records, at `cache_len` total keys. Batch 1, so `q_max_seq_len` is 1 and
/// the legacy dense count is the one a 2,561..4,608-key run produces (8).
fn m3_dense_key(cache_len: i64) -> DecodeKey {
    let model = engine_core::test_models::minimax_m3_dense();
    let config = Config {
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let mut gcm = GraphCaptureManager::new(&config, &model);
    gcm.sm_count = 148;
    let mut batch = build_synthetic_batch(1, 0);
    batch.kv_inputs.per_group_dispatch_metadata = smallvec::smallvec![
        smallvec::smallvec![1, 1, 8, cache_len],
        smallvec::smallvec![1, cache_len],
        smallvec::smallvec![1, cache_len]
    ];
    gcm.decode_key(&batch)
}

/// The bucket exists because the kernel's own split moved under a key that
/// did not carry it: 2,561 and 3,690 keys share the legacy count (8), but
/// SM100's dense route splits them 6- and 8-way, so before this field a
/// graph captured at 2,561 replayed its 6-way split over 3,690 keys.
#[test]
fn an_m3_dense_decode_key_carries_the_kernels_own_split_bucket() {
    let key = |cache_len: i64| m3_dense_key(cache_len);
    assert_ne!(key(2_561), key(3_690));
    assert_ne!(key(3_690), key(4_609));
    // One kernel rung spans two 512-key chunks: those still share a graph.
    assert_eq!(key(3_690), key(4_096));
    // The legacy counts still ride in the first fields.
    let key = key(3_690);
    assert_eq!(key.fields[..3], [8, 1, 1]);
    assert_eq!(key.batch_size, 1);
}

/// The bucket rides on the kernel's route condition, not a model: any
/// causal depth-128 group on the split-K schema. A dense single-group
/// model is uniform depth-128. M3.1 is all-MSA (no group
/// carries `NumPartitions`), the EP8/DP2 variants stay on the DP key
/// path, and a hybrid's groups at head dim 256 are too wide.
#[test]
fn the_m3_dense_split_bucket_gates_on_the_dense_group() {
    let m3 = engine_core::test_models::minimax_m3_dense();
    assert!(key_carries_m3_dense_split(&geometry(
        &Config::default(),
        &m3
    )));
    assert!(key_carries_m3_dense_split(&geometry(
        &Config::default(),
        &dense_depth128_model()
    )));
    let m31 = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
        .expect("MiniMax-M3.1-tp must be registered");
    assert!(!key_carries_m3_dense_split(&geometry(
        &Config::default(),
        &m31
    )));
    let mut dp2 = engine_core::test_models::minimax_m3_dense();
    dp2.data_parallel = 2;
    assert!(!key_carries_m3_dense_split(&geometry(
        &Config::default(),
        &dp2
    )));
    assert!(!key_carries_m3_dense_split(&geometry(
        &Config::default(),
        &wide_hybrid_model()
    )));
}

/// The packed key's group limit (two fields per group in six) is gone
/// from the dense-split gate now that keys are minted per unit, and no
/// registry entry changes its answer for it, with or without any spec
/// algorithm's draft groups: every entry that takes the dense route has
/// at most three groups.
#[test]
fn dropping_the_group_limit_changes_no_registry_dense_split() {
    use engine_core::{SpecAlgorithm, model_registry};

    const PACKED_KEY_FIELDS: usize = 6;
    let mut checked = 0;
    for id in model_registry::registered_ids() {
        let target = model_registry::params_for_id(id).expect("registered");
        let drafted = [
            SpecAlgorithm::Mtp,
            SpecAlgorithm::Dflash2,
            SpecAlgorithm::Dflash,
        ]
        .map(|algorithm| {
            let mut model = target.clone();
            model
                .kv_cache_configs
                .extend(model_registry::spec_draft_kv_groups(id, algorithm));
            model
        });
        for model in std::iter::once(target.clone()).chain(drafted) {
            let geometry = geometry(&Config::default(), &model);
            let packed_gate = key_carries_m3_dense_split(&geometry)
                && 2 * geometry.attention.groups.len() <= PACKED_KEY_FIELDS;
            assert_eq!(
                key_carries_m3_dense_split(&geometry),
                packed_gate,
                "{id} with {} groups",
                geometry.attention.groups.len()
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn m3_captured_keys_are_bounded_and_cover_every_decode_length() {
    use std::collections::HashSet;

    let model = engine_core::test_models::minimax_m3_dense();
    let config = Config {
        max_batch_size: 128,
        max_seq_len: 32_768,
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let mut gcm = GraphCaptureManager::new(&config, &model);
    gcm.sm_count = 148;
    for batch_size in [1, 8, 32, 64, 128] {
        let key = |len: usize| {
            let mut batch = build_synthetic_batch(batch_size, len);
            let keys = len + 1;
            let np = engine_kv::dispatch::compute_num_partitions(batch_size, keys, 2, 148);
            let keys = i64::try_from(keys).unwrap();
            batch.kv_inputs.per_group_dispatch_metadata = smallvec::smallvec![
                smallvec::smallvec![
                    i64::try_from(batch_size).unwrap(),
                    1,
                    i64::try_from(np).unwrap(),
                    keys
                ],
                smallvec::smallvec![1, keys],
                smallvec::smallvec![1, keys]
            ];
            gcm.decode_key(&batch)
        };
        let shapes = engine_kv::CaptureGeometry::from_registry(&config, &model)
            .reachable_partition_shapes(148, batch_size);
        let captured: HashSet<_> = shapes
            .iter()
            .flat_map(|shape| decode_probe_lengths(&geometry(&config, &model), shape))
            .map(key)
            .collect();
        let before: HashSet<_> = (1..config.max_seq_len)
            .map(|len| {
                let desired = (len + 1) / 512;
                let rung = [2, 4, 6, 8, 10, 12, 16, 18, 20, 24, 32, 48, 64, 96]
                    .iter()
                    .position(|&rung| desired <= rung)
                    .unwrap_or(14);
                (
                    engine_kv::dispatch::compute_num_partitions(batch_size, len + 1, 2, 148),
                    rung,
                )
            })
            .collect();
        for len in 1..config.max_seq_len {
            assert!(
                captured.contains(&key(len)),
                "batch {batch_size}, length {len} was not captured"
            );
        }
        let legacy = shapes.len();
        println!(
            "M3 TP2 batch={batch_size}: legacy={legacy} uncapped={} capped={}",
            before.len(),
            captured.len()
        );
        assert!(
            captured.len() <= legacy + 8,
            "batch {batch_size}: excessive captures"
        );
        if batch_size >= 32 {
            assert_eq!(
                captured.len(),
                legacy,
                "capped high-batch keys match legacy count"
            );
        }
    }
}

#[test]
#[should_panic(expected = "M3 dense capture metadata requires MaxCacheValidLen")]
fn m3_dense_metadata_requires_a_cache_length_field() {
    let mut model = engine_core::test_models::minimax_m3_dense();
    model.kv_cache_configs[0]
        .dispatch_metadata
        .fields
        .retain(|field| *field != DispatchMetadataField::MaxCacheValidLen);
    let config = Config {
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let _ = m3_dense_key_fields(
        &geometry(&config, &model),
        1,
        148,
        [vec![1, 1, 8], vec![1, 1], vec![1, 1]],
    );
}

/// Warmup must leave a graph under every bucket a decode can ask for,
/// inside every legacy run: the `np = 8` run at batch 1 spans kernel
/// rungs 6 (2,561..3,583 keys) and 8 (3,584..4,607 keys), so its probes
/// land at 2,560 (the run's own length), 3,071, 3,583 and 4,095 keys of
/// `cache_length + 1`.
#[test]
fn probe_lengths_cover_every_m3_dense_rung_in_a_legacy_run() {
    let model = engine_core::test_models::minimax_m3_dense();
    let config = Config {
        max_batch_size: 6,
        max_seq_len: 32_768,
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let shapes = engine_kv::CaptureGeometry::from_registry(&config, &model)
        .reachable_partition_shapes(148, 1);
    let np8 = shapes
        .iter()
        .find(|shape| shape.per_group_np.as_slice() == [8, 1, 1])
        .expect("batch-1 shapes include the np=8 run");
    assert_eq!(np8.cache_length, 2_560);
    assert_eq!(np8.max_cache_length, 4_606);
    let probes: Vec<usize> = decode_probe_lengths(&geometry(&config, &model), np8).collect();
    assert_eq!(probes, [2_560, 3_071, 3_583, 4_095]);
    // Each probe's bucket differs across the two rungs, and the two
    // rungs' worth of keys a decode can present are all claimed.
    let buckets: std::collections::HashSet<usize> = probes
        .iter()
        .map(|&len| engine_kv::dispatch::m3_dense_decode_capture_bucket(len + 1, None, 1, 2, 148))
        .collect();
    assert_eq!(buckets.len(), 2, "rungs 6 and 8, nothing else in the run");
    let np32 = shapes
        .last()
        .expect("the capped np=32 run reaches max_seq_len");
    assert_eq!(np32.per_group_np.as_slice(), &[32, 1, 1]);
    let probes: std::collections::HashSet<usize> =
        decode_probe_lengths(&geometry(&config, &model), np32).collect();
    assert!(probes.contains(&np32.cache_length));
    assert!(probes.contains(&32_767), "the last decode length is probed");
    // A shape with no dense group keeps the bare legacy probe.
    let hybrid = wide_hybrid_model();
    let hybrid_shapes = engine_kv::CaptureGeometry::from_registry(&config, &hybrid)
        .reachable_partition_shapes(148, 1);
    for shape in &hybrid_shapes {
        let probes: Vec<usize> = decode_probe_lengths(&geometry(&config, &hybrid), shape).collect();
        assert_eq!(probes, [shape.cache_length]);
    }
}

/// A Llama-3.1-8B-shaped dense model: one causal depth-128 group of 32
/// layers and 8 KV heads on 128-token pages, no window.
fn dense_depth128_model() -> engine_core::ModelParams {
    engine_core::ModelParams {
        name: "test/dense-depth128".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        ..engine_core::ModelParams::default()
    }
}

/// A sliding and full hybrid at head dim 256, which the dense route does
/// not take.
fn wide_hybrid_model() -> engine_core::ModelParams {
    let mut model = engine_core::test_models::windowed_full_hybrid();
    for group in &mut model.kv_cache_configs {
        group.head_dim = 256;
    }
    model
}

/// A dense decode key at TP1: one causal depth-128 group on the split-K
/// schema, no window, at `cache_len` total keys. Batch 1, so
/// `q_max_seq_len` is 1 and the legacy count is 8 across the run probed
/// below.
fn dense_key(cache_len: i64) -> DecodeKey {
    let model = dense_depth128_model();
    let config = Config::default();
    let mut gcm = GraphCaptureManager::new(&config, &model);
    gcm.sm_count = 148;
    let mut batch = build_synthetic_batch(1, 0);
    batch.kv_inputs.per_group_dispatch_metadata =
        smallvec::smallvec![smallvec::smallvec![1, 1, 8, cache_len]];
    gcm.decode_key(&batch)
}

/// The same replay gap the MiniMax-M3 fix closed, on a plain single-group
/// model: the np=8 legacy run holds a graph captured at 2,561 keys
/// (rung 6) and replays it at 3,690 (rung 8) unless the key carries the
/// split.
#[test]
fn a_dense_decode_key_carries_the_kernels_own_split_bucket() {
    let key = |cache_len: i64| dense_key(cache_len);
    assert_ne!(key(2_561), key(3_690), "rung 6 vs rung 8 under one np=8");
    assert_ne!(key(3_690), key(4_609));
    assert_eq!(key(3_690), key(4_096), "one kernel rung spans two chunks");
    // The legacy count rides in the first field, the bucket's rank code
    // behind it — rung 8 ranks 3 among the capped values (2, 4, 6, 8,
    // ..., 32, 37) of this geometry's ceiling.
    assert_eq!(key(3_690).fields.as_slice(), &[8, 3]);
}

/// Past the ladder's top rung (96 * 512 keys) the bucket is the SM
/// count itself, which the rank code keeps a small canonical field on a
/// device whose SM count is large: the SM-wide bucket stays one graph,
/// distinct from the ladder's 96 rung. Two KV heads at TP2 is the sparse
/// case — one KV head per device, so the ceiling never clips the bucket.
#[test]
fn a_dense_key_past_the_ladder_ranks_its_sm_wide_bucket() {
    let model = engine_core::ModelParams {
        name: "test/two-kv-heads".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 6,
            num_kv_heads: 2,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        ..engine_core::ModelParams::default()
    };
    let config = Config {
        device_ordinals: vec![0, 1],
        ..Config::default()
    };
    let mut gcm = GraphCaptureManager::new(&config, &model);
    gcm.sm_count = 256;
    let key = |cache_len: i64| {
        let mut batch = build_synthetic_batch(1, 0);
        batch.kv_inputs.per_group_dispatch_metadata =
            smallvec::smallvec![smallvec::smallvec![1, 1, 8, cache_len]];
        gcm.decode_key(&batch)
    };
    assert_ne!(
        key(49_663),
        key(49_665),
        "the ladder's 96 rung and the SM-wide bucket stay distinct"
    );
    assert_eq!(
        key(49_665),
        key(131_072),
        "one SM-wide graph covers the whole overflow region"
    );
}

/// Warmup must leave a graph under every bucket a dense decode can ask
/// for, inside every legacy run: the batch-1 np=8 run spans kernel rungs
/// 6 (2,561..3,583 keys) and 8 (3,584..4,607 keys) on the group.
#[test]
fn probe_lengths_cover_every_dense_rung_in_a_dense_legacy_run() {
    let model = dense_depth128_model();
    let config = Config {
        max_batch_size: 6,
        max_seq_len: 32_768,
        ..Config::default()
    };
    let shapes = engine_kv::CaptureGeometry::from_registry(&config, &model)
        .reachable_partition_shapes(148, 1);
    let np8 = shapes
        .iter()
        .find(|shape| shape.per_group_np.as_slice() == [8])
        .expect("batch-1 shapes include the np=8 run");
    assert_eq!(np8.cache_length, 2_560);
    assert_eq!(np8.max_cache_length, 4_606);
    let probes: Vec<usize> = decode_probe_lengths(&geometry(&config, &model), np8).collect();
    assert_eq!(probes, [2_560, 3_071, 3_583, 4_095]);
    let key = |len: usize| {
        let keys = i64::try_from(len + 1).unwrap();
        let mut batch = build_synthetic_batch(1, len);
        batch.kv_inputs.per_group_dispatch_metadata =
            smallvec::smallvec![smallvec::smallvec![1, 1, 8, keys]];
        let mut gcm = GraphCaptureManager::new(&config, &model);
        gcm.sm_count = 148;
        gcm.decode_key(&batch)
    };
    // Every decode length in the run asks for a captured key.
    let captured: std::collections::HashSet<DecodeKey> = probes
        .iter()
        .map(|&len| key(len))
        .chain(std::iter::once(key(np8.cache_length)))
        .collect();
    for len in np8.cache_length..=np8.max_cache_length {
        assert!(
            captured.contains(&key(len)),
            "cache length {len} was not captured"
        );
    }
}

#[test]
fn captured_count_starts_zero() {
    // Public surface promise: `captured_count` is 0 until `warmup`
    // runs. Cheap fixture — defaults are sufficient since `new`
    // doesn't touch the runtime side.
    let gcm = GraphCaptureManager::new(&Config::default(), &ModelParams::default());
    assert_eq!(gcm.captured_count(), 0);
}

/// A forward that keeps every batch it captures and counts its replays.
#[derive(Default)]
struct RecordingForward {
    staged: Option<ReadyBatch>,
    captured: Vec<ReadyBatch>,
    replays: usize,
}

impl CaptureTarget for RecordingForward {
    fn stage(&mut self, _: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        self.staged = Some(batch.clone());
    }

    fn capture(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) -> TensorMapHandle {
        self.captured
            .push(self.staged.take().expect("staged before capture"));
        TensorMapHandle::test_sentinel(1)
    }

    fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) {
        self.replays += 1;
    }
}

/// Drafts the speculative captures below verify.
const K: usize = 3;

/// A one-group attention cache over a 256-token context, which keeps
/// every decode on one partition, and its capture manager, warmed up.
/// `verify_width` is the drafts decode verifies, if any, and
/// `verify_widths` narrows it by batch size.
fn warmed_capture(
    verify_width: Option<usize>,
    verify_widths: Option<&str>,
) -> (
    GraphCaptureManager,
    RecordingForward,
    UnifiedKv,
    engine_core::test_util::FakeBridge,
) {
    let model = ModelParams {
        name: "test/attention".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 32,
            ..Default::default()
        }],
        page_size: 16,
        ..ModelParams::default()
    };
    let config = Config {
        max_batch_size: 2,
        max_seq_len: 256,
        ..Config::default()
    };
    let (kv, mut rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 64 << 20);
    let geometry = CaptureGeometry {
        attention: kv.cache().attention().expect("paged attention").clone(),
        verify_width,
        verify_widths: verify_widths.map(|json| json.parse().expect("a verify-width schedule")),
        ..geometry(&config, &model)
    };
    let mut mgr = GraphCaptureManager::with_geometry(geometry);
    let mut forward = RecordingForward::default();
    mgr.warmup(&mut rt, &mut forward, &kv);
    (mgr, forward, kv, rt)
}

/// A speculative decode captures the verify step the scheduler plans:
/// sampled rows of one token and `K` zero drafts, at the top of the
/// partition run, so the bound it bakes covers the steps that key on it.
#[test]
fn a_speculative_warmup_captures_sampled_verify_steps_at_the_top_of_each_run() {
    let (mgr, forward, _kv, _rt) = warmed_capture(Some(K), None);
    assert_eq!(mgr.captured_count(), 2, "one graph per batch size");
    for batch in &forward.captured {
        let rows = batch.batch_size();
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: K });
        assert!(batch.is_width_one_decode());
        let drafts = batch.spec_draft_tokens.as_ref().expect("drafts");
        assert_eq!(drafts.len(), rows);
        assert!(drafts.iter().all(|row| row.as_slice() == [0; K]));
        assert!(
            batch
                .sequences
                .iter()
                .all(|seq| seq.sampling.temperature > 0.0)
        );
        // 252 cached tokens and 1 + K verified reach the 256-token
        // context, the run's last length.
        assert!(
            batch
                .sequences
                .iter()
                .all(|seq| seq.cached_token_count == 252)
        );
        assert_eq!(batch.kv_inputs.classes[0].max_lengths.as_slice(), &[4, 256]);
    }
}

/// Warms `model` up over a fake cache of `pool_bytes`, decode verifying
/// `verify_width` drafts, and checks the graphs it captured against
/// claiming and keying every probe it could have claimed: the same keys.
/// `miskey_probes` perturbs every key the warmup derives for a probe.
/// Returns the warmup's tally and every probe the pool holds.
fn warmup_keys_every_probe(
    config: &Config,
    model: &ModelParams,
    pool_bytes: u64,
    verify_width: Option<usize>,
    miskey_probes: bool,
) -> (WarmupTally, usize) {
    let (kv, rt) = crate::kv_leaves::test_models::unified_for(config, model, pool_bytes);
    let geometry = CaptureGeometry {
        attention: kv.cache().attention().expect("paged attention").clone(),
        verify_width,
        ..geometry(config, model)
    };
    keys_every_probe(&kv, rt, &geometry, &model.name, miskey_probes)
}

/// [`warmup_keys_every_probe`] over `kv` and `geometry`.
fn keys_every_probe(
    kv: &UnifiedKv,
    mut rt: engine_core::test_util::FakeBridge,
    geometry: &CaptureGeometry,
    name: &str,
    miskey_probes: bool,
) -> (WarmupTally, usize) {
    let mut mgr = GraphCaptureManager::with_geometry(geometry.clone());
    mgr.miskey_probes = miskey_probes;
    let tally = mgr.warmup_tallied(&mut rt, &mut RecordingForward::default(), kv);

    let margin = kv.cache().fed_margin() as usize;
    let mut probes = 0;
    let mut keys = std::collections::HashSet::new();
    for batch_size in 1..=geometry.max_batch_size {
        let width = geometry.verify_width_at(batch_size);
        for shape in reachable_shapes(geometry, mgr.sm_count, batch_size, width) {
            let lengths: Vec<usize> = match width {
                None => decode_probe_lengths(geometry, &shape).collect(),
                Some(k) => verify_probe_lengths(geometry, &shape, k, margin),
            };
            for len in lengths {
                let claimed = match width {
                    None => crate::unified_warmup::claim_decode(kv, &[batch_size], len),
                    Some(k) => crate::unified_warmup::claim_verify(kv, batch_size, len, k),
                };
                let Some((batch, held)) = claimed else {
                    continue;
                };
                keys.insert(mgr.decode_key(&batch));
                crate::unified_warmup::release(kv, &held);
                probes += 1;
            }
        }
    }
    let captured: std::collections::HashSet<DecodeKey> =
        mgr.store.iter().map(|unit| unit.shape.clone()).collect();
    assert_eq!(captured, keys, "{name}");
    (tally, probes)
}

/// A depth-128 group keys its decode graphs on the dense route's own
/// split, which changes at a few of the lengths a shape's run probes.
/// Warmup keys every probe from the KV layer's records and claims only
/// those with a key it has not captured, yet leaves a graph under every
/// key that claiming every probe would, verifying or not.
#[test]
fn a_dense_warmup_claims_only_the_probes_with_new_keys() {
    let model = ModelParams {
        name: "test/dense-depth128-one-layer".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 8,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        ..ModelParams::default()
    };
    let config = Config {
        max_batch_size: 2,
        max_seq_len: 16_384,
        ..Config::default()
    };
    assert!(key_carries_m3_dense_split(&geometry(&config, &model)));
    for verify_width in [Some(K), None] {
        let (tally, probes) =
            warmup_keys_every_probe(&config, &model, 256 << 20, verify_width, false);
        assert!(
            tally.claims * 2 < probes,
            "{} of {probes} probes claimed",
            tally.claims
        );
        assert_eq!(tally.miskeyed_probes, 0);
    }
}

/// A derived key that hits the store but is not the claimed batch's own
/// would skip a probe whose graph is missing. Debug builds claim every
/// skipped probe and catch it.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "whose claimed key is not the derived one")]
fn a_skipped_probe_whose_derived_key_is_wrong_is_caught() {
    let model = ModelParams {
        name: "test/dense-depth128-one-layer".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 8,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        ..ModelParams::default()
    };
    let config = Config {
        max_batch_size: 2,
        max_seq_len: 16_384,
        ..Config::default()
    };
    let (kv, mut rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 256 << 20);
    let geometry = CaptureGeometry {
        attention: kv.cache().attention().expect("paged attention").clone(),
        ..geometry(&config, &model)
    };
    let mut mgr = GraphCaptureManager::with_geometry(geometry);
    mgr.alias_probes = true;
    mgr.warmup_tallied(&mut rt, &mut RecordingForward::default(), &kv);
}

/// A one-layer model whose only attention group is a sparse MLA record
/// that sizes its own split, as the GLM-5.3-Flash FP8 artifact's are:
/// its key carries the batch size alone and its capture pins the cache
/// bound to the context limit.
fn self_sized_sparse_mla() -> ModelParams {
    use engine_core::{DispatchMetadataSchema, KVCacheConfig, PartitionPolicy};
    ModelParams {
        name: "test/self-sized-sparse-mla".into(),
        kv_cache_configs: smallvec::smallvec![KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 512,
            arity: 1,
            dtype_pinned: true,
            dispatch_metadata: DispatchMetadataSchema {
                partition_policy: PartitionPolicy::SelfSized,
                ..DispatchMetadataSchema::mla()
            },
            attn: KvAttn::mla(64),
            ..Default::default()
        }],
        page_size: 128,
        ..ModelParams::default()
    }
}

/// A record that keys on the batch size alone bakes the context limit as
/// its bound, so its verify ladder ends at the shape's own length, after
/// the top-of-context probe; a capture that reads the probe's length as
/// its bound keeps the top probe alone.
#[test]
fn a_pinned_verify_ladder_ends_at_the_shapes_own_length() {
    let model = self_sized_sparse_mla();
    let config = Config {
        max_batch_size: 4,
        max_seq_len: 16_384,
        ..Config::default()
    };
    let pinned = CaptureGeometry {
        verify_width: Some(K),
        ..geometry(&config, &model)
    };
    assert!(pinned.qualifiers.pins_cache_bound);
    let unpinned = CaptureGeometry {
        qualifiers: engine_kv::CaptureQualifiers {
            pins_cache_bound: false,
            ..pinned.qualifiers
        },
        ..pinned.clone()
    };
    let shapes = pinned.reachable_partition_shapes(engine_core::test_util::FakeBridge::SM_COUNT, 4);
    assert_eq!(shapes.len(), 1, "{shapes:?}");
    let shape = &shapes[0];
    let top = 16_383 - K;
    assert_eq!(verify_probe_lengths(&unpinned, shape, K, 0), vec![top]);
    assert_eq!(
        verify_probe_lengths(&pinned, shape, K, 0),
        vec![top, shape.cache_length]
    );
    assert!(shape.cache_length < top);
}

/// Over a pool that holds only the narrow batch sizes at the top of the
/// context, a pinned warmup still captures every batch size, claiming the
/// wide ones at the shape's own length; unpinned, those batch sizes miss
/// and decode eager.
#[test]
fn a_pinned_warmup_captures_the_batch_sizes_the_pool_cannot_hold_at_the_top() {
    let model = self_sized_sparse_mla();
    let config = Config {
        max_batch_size: 4,
        max_seq_len: 16_384,
        ..Config::default()
    };
    let warm = |pins_cache_bound| {
        let (kv, mut rt) = crate::kv_leaves::test_models::unified_for(&config, &model, PINNED_POOL);
        let geometry = CaptureGeometry {
            attention: kv.cache().attention().expect("paged attention").clone(),
            verify_width: Some(K),
            qualifiers: engine_kv::CaptureQualifiers {
                pins_cache_bound,
                ..engine_kv::CaptureQualifiers::default()
            },
            ..geometry(&config, &model)
        };
        let mut mgr = GraphCaptureManager::with_geometry(geometry);
        let tally = mgr.warmup_tallied(&mut rt, &mut RecordingForward::default(), &kv);
        (mgr.captured_keys().count(), tally.claims, tally.misses)
    };
    let (graphs, claims, misses) = warm(false);
    assert!(
        (1..4).contains(&graphs) && claims == graphs && misses == 4 - graphs,
        "the pool should hold some but not all batch sizes at the top: \
             graphs={graphs} claims={claims} misses={misses}"
    );
    let (graphs, claims, misses) = warm(true);
    assert_eq!((graphs, claims), (4, 4), "misses={misses}");
    assert!(
        misses > 0,
        "the top probes of the wide batch sizes still miss first"
    );
}

/// Pool for [`a_pinned_warmup_captures_the_batch_sizes_the_pool_cannot_hold_at_the_top`]:
/// a few rows of [`self_sized_sparse_mla`]'s 16K context, not four.
const PINNED_POOL: u64 = 40 << 20;

/// A derived key that misses the claimed batch's own must not mis-key
/// the store: the graph is captured under the claimed key, the miss is
/// counted, and every later probe is claimed rather than skipped on a
/// key the KV layer derived.
#[test]
fn a_misderived_probe_key_captures_under_the_claimed_key_and_claims_every_later_probe() {
    let model = ModelParams {
        name: "test/dense-depth128-one-layer".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 8,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        ..ModelParams::default()
    };
    let config = Config {
        max_batch_size: 2,
        max_seq_len: 16_384,
        ..Config::default()
    };
    for verify_width in [Some(K), None] {
        let (tally, probes) =
            warmup_keys_every_probe(&config, &model, 256 << 20, verify_width, true);
        // Prediction ends at the first claimed probe.
        assert_eq!(tally.miskeyed_probes, 1);
        assert_eq!(
            tally.skipped, 0,
            "no probe is skipped once prediction is off"
        );
        assert_eq!(
            tally.claims, probes,
            "every probe is claimed once prediction is off"
        );
    }
}

/// Probe keys must match the staged keys across dense, MLA and windowed groups.
#[test]
fn warmup_keys_every_probe_on_every_key_shape() {
    let cases = [
        (
            engine_core::test_models::minimax_m3_dense(),
            vec![0, 1],
            8_192,
        ),
        (
            engine_core::test_models::glm_5_3_nvfp4(),
            (0..8).collect(),
            2_048,
        ),
        (
            engine_core::test_models::windowed_full_hybrid(),
            vec![0],
            4_096,
        ),
    ];
    for (model, device_ordinals, max_seq_len) in cases {
        let config = Config {
            max_batch_size: 2,
            max_seq_len,
            device_ordinals,
            ..Config::default()
        };
        for verify_width in [Some(K), None] {
            warmup_keys_every_probe(&config, &model, 4 << 30, verify_width, false);
        }
    }
}

/// A model with a sliding-window group claims every warmup probe rather
/// than skip one on its derived key: with every derived key aliased to
/// a captured unit, a probe skipped on it would trip the debug
/// cross-check, and none is skipped.
#[test]
fn a_windowed_model_claims_every_warmup_probe() {
    let model = ModelParams {
        name: "test/windowed-depth128-one-layer".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 1,
            num_kv_heads: 8,
            head_dim: 128,
            storage: KvStorage::window(1024),
            ..Default::default()
        }],
        page_size: 128,
        ..ModelParams::default()
    };
    let config = Config {
        max_batch_size: 2,
        max_seq_len: 16_384,
        ..Config::default()
    };
    let (kv, mut rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 256 << 20);
    let geometry = CaptureGeometry {
        attention: kv.cache().attention().expect("paged attention").clone(),
        ..geometry(&config, &model)
    };
    let mut mgr = GraphCaptureManager::with_geometry(geometry);
    mgr.alias_probes = true;
    let tally = mgr.warmup_tallied(&mut rt, &mut RecordingForward::default(), &kv);
    assert_eq!(tally.skipped, 0, "no probe is skipped on its derived key");
    assert!(tally.claims > 1, "the warmup probes more than one length");
    assert_eq!(tally.miskeyed_probes, 0, "no derived key is compared");
}

/// Without speculative decoding the warmup is unchanged: greedy
/// width-one decodes at the start of each run, which a plain decode
/// replays.
#[test]
fn a_plain_warmup_captures_greedy_decodes_that_a_plain_decode_replays() {
    let (mut mgr, mut forward, kv, mut rt) = warmed_capture(None, None);
    assert_eq!(mgr.captured_count(), 2);
    for batch in &forward.captured {
        assert_eq!(batch.spec_plan, SpecStepPlan::Plain);
        assert!(batch.spec_draft_tokens.is_none());
        assert!(
            batch
                .sequences
                .iter()
                .all(|seq| seq.sampling.temperature == 0.0)
        );
        assert!(
            batch
                .sequences
                .iter()
                .all(|seq| seq.cached_token_count == 1)
        );
    }
    let (decode, _held) =
        crate::unified_warmup::claim_decode(&kv, &[2], 100).expect("two rows fit");
    assert!(mgr.try_replay(&mut rt, &mut forward, &decode).is_some());
    assert_eq!(forward.replays, 1);
}

/// A speculative decode replays only a verify step of the captured width
/// within the bound its capture baked; a context step, a plain step,
/// another width, or a longer reach runs eager.
#[test]
fn a_speculative_capture_replays_only_verify_steps_it_covers() {
    let (mut mgr, mut forward, kv, mut rt) = warmed_capture(Some(K), None);
    let (verify, _held) =
        crate::unified_warmup::claim_verify(&kv, 2, 100, K).expect("two rows fit");
    assert!(mgr.try_replay(&mut rt, &mut forward, &verify).is_some());
    assert_eq!(forward.replays, 1);

    let misses = [
        SpecStepPlan::Context,
        SpecStepPlan::Plain,
        SpecStepPlan::Verify { k: K - 1 },
        SpecStepPlan::Verify { k: K + 1 },
    ];
    for plan in misses {
        let mut step = verify.clone();
        step.spec_plan = plan;
        assert!(
            mgr.try_replay(&mut rt, &mut forward, &step).is_none(),
            "{plan:?}"
        );
    }
    let mut past = verify.clone();
    for class in &mut past.kv_inputs.classes {
        class.max_lengths[1] = 257;
    }
    assert!(mgr.try_replay(&mut rt, &mut forward, &past).is_none());
    assert_eq!(forward.replays, 1, "every miss runs eager");
}

/// With verify widths narrowed by batch size, each batch size captures
/// the verify step of its own width, reaching the top of the partition
/// run from `256 - (1 + k)` cached tokens. The graph key carries no
/// width, so replay is what refuses a step of the other batch size's
/// width, and that step runs eager.
#[test]
fn per_batch_verify_widths_capture_and_replay_each_batch_sizes_width() {
    const NARROW: usize = 1;
    let schedule = format!(
        r#"[{{"batch_start":1,"batch_end":1,"num_tokens":{K}}},
               {{"batch_start":2,"batch_end":2,"num_tokens":{NARROW}}}]"#
    );
    let (mut mgr, mut forward, kv, mut rt) = warmed_capture(Some(K), Some(&schedule));
    assert_eq!(mgr.captured_count(), 2, "one graph per batch size");
    let widths: Vec<_> = (forward.captured.iter())
        .map(|batch| (batch.batch_size(), batch.spec_plan))
        .collect();
    assert_eq!(
        widths,
        [
            (1, SpecStepPlan::Verify { k: K }),
            (2, SpecStepPlan::Verify { k: NARROW })
        ]
    );
    for batch in &forward.captured {
        let SpecStepPlan::Verify { k } = batch.spec_plan else {
            unreachable!("a verify capture")
        };
        let drafts = batch.spec_draft_tokens.as_ref().expect("drafts");
        assert!(drafts.iter().all(|row| row.len() == k));
        assert!(
            (batch.sequences.iter()).all(|seq| seq.cached_token_count == 256 - (1 + k)),
            "batch size {}",
            batch.batch_size()
        );
    }

    for (rows, width, other) in [(1, K, NARROW), (2, NARROW, K)] {
        let (verify, held) =
            crate::unified_warmup::claim_verify(&kv, rows, 100, width).expect("the rows fit");
        let replays = forward.replays;
        assert!(
            mgr.try_replay(&mut rt, &mut forward, &verify).is_some(),
            "{rows} rows at width {width}"
        );
        assert_eq!(forward.replays, replays + 1);
        crate::unified_warmup::release(&kv, &held);
        let (wrong, held) =
            crate::unified_warmup::claim_verify(&kv, rows, 100, other).expect("the rows fit");
        assert!(
            mgr.try_replay(&mut rt, &mut forward, &wrong).is_none(),
            "{rows} rows at width {other} runs eager"
        );
        assert_eq!(forward.replays, replays + 1);
        crate::unified_warmup::release(&kv, &held);
    }
}

/// A mixed verify step carries a prefill row, which no captured verify
/// graph covers, so it runs eager even at the captured width and key.
#[test]
fn a_speculative_capture_never_replays_a_mixed_verify_step() {
    let (mut mgr, mut forward, kv, mut rt) = warmed_capture(Some(K), None);
    let (verify, _held) =
        crate::unified_warmup::claim_verify(&kv, 2, 100, K).expect("two rows fit");
    let mut mixed = verify.clone();
    mixed.sequences[1].is_prefilling = true;
    assert!(mgr.try_replay(&mut rt, &mut forward, &mixed).is_none());
    assert_eq!(forward.replays, 0, "the mixed step runs eager");
    assert!(mgr.try_replay(&mut rt, &mut forward, &verify).is_some());
    assert_eq!(
        forward.replays, 1,
        "the same rows replay without the prefill row"
    );
}

/// A forward whose captures go through the bridge, which holds the eager
/// room free across each.
struct BridgeForward;

impl CaptureTarget for BridgeForward {
    fn stage(&mut self, _: &mut dyn RuntimeBridge, _: &ReadyBatch) {}

    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle {
        rt.capture_graph(batch_id, key, &mut TensorMapHandle::default())
    }

    fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) {
        unreachable!("the test only captures")
    }
}

/// A step in flight on a captured unit keeps it through the policy's
/// evict, the one trim and release path: the plain manager never evicts
/// in production, but the shared policy it drives owns the in-flight
/// keep set either way, and the unit a replay reads stays until the
/// step retires.
#[test]
fn evicting_during_an_in_flight_plain_decode_replay_keeps_the_unit() {
    const GIB: usize = 1 << 30;
    let mut rt = engine_core::test_util::FakeBridge::new()
        .with_graph_recording()
        .with_reservable_devices(&[0, 1])
        .with_reservation_budget(10 * GIB)
        .with_capture_cost(2 * GIB);
    let mut gcm = GraphCaptureManager::new(&Config::default(), &ModelParams::default());
    let batch = build_synthetic_batch(1, 0);
    for k in 0..2 {
        assert!(gcm.capture_staged(&mut rt, &mut BridgeForward, &decode_key(k), &batch, false));
    }
    let graphs: Vec<u64> = gcm.captured_keys().collect();
    assert_eq!(graphs.len(), 2);
    // The in-flight unit is the later one, so the release shifts it to
    // the slot the released unit held.
    gcm.store.in_flight().launched(7, graphs[1], None);
    let mut released = Vec::new();
    let admission = gcm.store.evict(
        &mut rt,
        Eviction::ReleaseAll,
        |_| false,
        |_, unit, _| released.push(unit.graph),
    );
    assert_eq!(admission.released, 1);
    assert_eq!(released, vec![graphs[0]]);
    assert_eq!(gcm.captured_keys().collect::<Vec<_>>(), vec![graphs[1]]);
    // The kept unit's map is still its own, and the released key reads
    // no other unit's map.
    assert!(gcm.output_map_mut(graphs[0]).is_none());
    assert!(gcm.output_map_mut(graphs[1]).is_some());
    // The unit loses its protection once the step retires.
    gcm.store.in_flight().retired(7);
    let admission = gcm.store.evict(
        &mut rt,
        Eviction::ReleaseAll,
        |_| false,
        |_, unit, _| released.push(unit.graph),
    );
    assert_eq!(admission.released, 1);
    assert_eq!(released, vec![graphs[0], graphs[1]]);
    assert!(gcm.store.is_empty());
    assert!(gcm.output_map_mut(graphs[1]).is_none());
}

/// A device that cannot hold its floor in the budget refuses the first
/// capture, even when the driver serves the claim past the budget. The
/// refusal reached no device, so it counts as a refusal, and the key is
/// not tried again.
#[test]
fn a_floor_refusal_is_attempted_once() {
    const GIB: usize = 1 << 30;
    let mut short = engine_core::test_util::FakeBridge::new()
        .with_graph_recording()
        .with_reservable_devices(&[0, 1])
        .with_reservation_budget(5 * GIB)
        .with_spilling_reservations();
    short.set_alloc_stats(engine_core::test_util::FakeAllocStats::new(&[1, 1]));
    short.set_capture_headroom(&[6 * GIB, 4 * GIB]);
    let mut gcm = GraphCaptureManager::new(&Config::default(), &ModelParams::default());
    let batch = build_synthetic_batch(1, 0);
    assert!(!gcm.capture_staged(
        &mut short,
        &mut BridgeForward,
        &decode_key(0),
        &batch,
        false
    ));
    assert!(short.capture_refused());
    assert_eq!((gcm.captured_count(), gcm.refused_count()), (0, 1));
    let claims = short.alloc_calls().len();
    assert!(!gcm.capture_staged(
        &mut short,
        &mut BridgeForward,
        &decode_key(0),
        &batch,
        false
    ));
    assert_eq!(
        short.alloc_calls().len(),
        claims,
        "a refused key is attempted once"
    );
}

// --- CapturedEntry lifecycle (ports of `CapturedEntryTest`) ------------

#[test]
fn captured_entry_default() {
    let entry = CapturedEntry::default();
    assert_eq!(entry.graph_key, 0);
    assert!(entry.output_map.is_null());
}

#[test]
fn captured_entry_move() {
    let a = CapturedEntry {
        graph_key: 42,
        output_map: TensorMapHandle::default(),
        max_cache_valid_len: 0,
    };
    let b = a; // move
    assert_eq!(b.graph_key, 42);
}

// --- NumPartitions probing formula (ports of `GraphCaptureProbeTest`) --

/// Test-side reproduction of the C++ test's `ceil((cl+1) / 128)`
/// formula. The production code uses
/// `KVCacheManager::compute_num_partitions`, which is a more
/// sophisticated heuristic; these tests pin the simplified spec.
fn simple_np(cl: usize) -> usize {
    (cl + 1).div_ceil(128)
}

#[test]
fn num_partitions_formula() {
    // cl=0 -> mcvl=1 -> np=1
    assert_eq!(simple_np(0), 1);
    // cl=127 -> mcvl=128 -> np=1
    assert_eq!(simple_np(127), 1);
    // cl=128 -> mcvl=129 -> np=2
    assert_eq!(simple_np(128), 2);
    // cl=255 -> mcvl=256 -> np=2
    assert_eq!(simple_np(255), 2);
    // cl=256 -> mcvl=257 -> np=3
    assert_eq!(simple_np(256), 3);
    // cl=2047 -> mcvl=2048 -> np=16
    assert_eq!(simple_np(2047), 16);
}

#[test]
fn distinct_partitions_from_probing() {
    let max_seq_len = 2048_usize;
    let mut seen: HashSet<usize> = HashSet::new();
    let mut cl = 0;
    while cl <= max_seq_len {
        seen.insert(simple_np(cl));
        cl += 128;
    }
    seen.insert(simple_np(max_seq_len));
    assert_eq!(simple_np(max_seq_len), 17);
    assert_eq!(seen.len(), 17);
    for np in 1..=17 {
        assert!(seen.contains(&np), "Missing np={np}");
    }
}

#[test]
fn cache_length_from_num_partitions() {
    for np in 1..=16 {
        let cache_length = np * 128 - 1;
        assert_eq!(simple_np(cache_length), np, "For np={np}");
    }
}

// --- Config interaction (ports of `GraphCaptureConfigTest`) ------------

#[test]
fn enable_graph_capture_default() {
    let config = Config::default();
    assert!(!config.enable_graph_capture);
}

#[test]
fn max_entry_count() {
    let max_batch_size = 32usize;
    let max_seq_len = 2048usize;
    let num_partitions = (max_seq_len + 1).div_ceil(128);
    assert_eq!(num_partitions, 17);
    assert_eq!(max_batch_size * num_partitions, 544);
}

// --- Helpers ----------------------------------------------------------

#[test]
fn build_synthetic_batch_shapes_match_c_plus_plus() {
    let batch = build_synthetic_batch(3, 64);
    assert_eq!(batch.batch_size(), 3);
    assert_eq!(batch.tokens.as_slice(), &[0_i64, 0, 0]);
    assert_eq!(batch.row_offsets.as_slice(), &[0u32, 1, 2, 3]);
    // Flat M-RoPE positions at the synthetic cache depth, [3, batch]
    // row-major; unread by models without the position input.
    assert_eq!(
        batch.decoder_position_ids,
        vec![64i64, 64, 64, 64, 64, 64, 64, 64, 64],
    );
    for (i, seq) in batch.sequences.iter().enumerate() {
        assert_eq!(seq.id, RequestId(i as u64 + 1));
        assert_eq!(seq.active_tokens.as_slice(), &[0_i64]);
        assert_eq!(seq.cached_token_count, 64);
        assert!(!seq.is_prefilling);
    }
    assert!(batch.is_decode());
}

/// The warmup width must track the scheduler's per-forward prefill cap,
/// not `ring_prefill_width`: a non-windowed model with chunked prefill on
/// never forwards more than the chunk budget, and with chunking off a
/// whole-prompt prefill reaches `max_seq_len`. `ring_prefill_width` (2048
/// here, mirroring `Config::default`) bounds only a windowed ring and
/// would under-warm the first case.
#[test]
fn warmup_width_pins_to_the_scheduler_per_forward_cap() {
    // Chunked prefill on: the chunk budget caps every forward, so warmup
    // runs exactly that wide even though `ring_prefill_width` is smaller.
    assert_eq!(prefill_warmup_requested(Some(2048), 4096), 2048);
    // Chunking off: no policy bound exists, so only the context limit
    // applies — the whole-prompt worst case.
    assert_eq!(prefill_warmup_requested(None, 4096), 4096);
    // A cap past the context limit clamps to it.
    assert_eq!(prefill_warmup_requested(Some(8192), 4096), 4096);
    // M3 parity: windowed model, chunked prefill at the ring width.
    assert_eq!(prefill_warmup_requested(Some(8192), 8192), 8192);
    // Degenerate configs still warm one token rather than zero.
    assert_eq!(prefill_warmup_requested(Some(0), 0), 1);
}

#[test]
fn full_width_prefill_warmup_is_not_a_decode_probe() {
    for width in [1, 4096, 8192] {
        let batch = build_synthetic_prefill_batch(width, 0);
        assert!(batch.is_prefill());
        assert!(!batch.is_width_one_decode());
        assert_eq!(batch.tokens.len(), width);
        assert_eq!(
            batch.row_offsets.as_slice(),
            &[0, u32::try_from(width).unwrap()]
        );
        let seq = &batch.sequences[0];
        assert_eq!(seq.id, fake_request_id(1, 0));
        assert_eq!(seq.cached_token_count, 0);
        assert_eq!(seq.active_tokens.len(), width);
        assert_eq!(batch.decoder_position_ids.len(), 3 * width);
        for axis in batch.decoder_position_ids.chunks_exact(width) {
            assert_eq!(axis[0], 0);
            assert_eq!(axis[width - 1], i64::try_from(width - 1).unwrap());
        }
    }
}

#[test]
fn a_width_one_decode_batch_replays() {
    assert!(build_synthetic_batch(3, 64).is_width_one_decode());
}

#[test]
fn a_row_feeding_a_jumped_run_does_not_replay() {
    let mut batch = build_synthetic_batch(3, 64);
    batch.sequences[1].active_tokens.push(7);
    assert!(!batch.is_width_one_decode());
}

#[test]
fn fake_request_ids_are_unique_and_high() {
    let mut ids: Vec<u64> = (0..16).map(|i| fake_request_id(16, i).0).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 16);
    // Comfortably above any realistic scheduler-assigned id.
    assert!(ids[0] > u64::MAX / 2);
}
