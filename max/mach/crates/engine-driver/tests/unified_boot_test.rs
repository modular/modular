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
//! The engine over the unified KV cache on the fake bridge: the executor and
//! scheduler handed the injected cache, a request served through the real
//! scheduler, the host tier's and P/D's bring-up, and the boot refusals.

use std::sync::{Arc, Mutex};

use engine_core::{
    RuntimeBridge, SampledToken, SamplerCapabilities, Submission,
    pipeline_artifact::{KVCacheLayout, test_support::kv_layout},
    ready_batch::{ExecutionResult, ReadyBatch},
    test_util::FakeBridge,
    traits::Executor as ExecutorTrait,
};
use engine_driver::Engine;
use engine_sched::{Scheduler, SchedulerConfig};
use smallvec::{SmallVec, smallvec};

const GIB: usize = 1 << 30;

/// What a fake executor saw, shared with the test.
type Seen = Arc<Mutex<Option<bool>>>;

/// An executor with no device work that records what its forward saw.
struct FakeExecutor {
    arena_allocated_at_init: Seen,
    /// The sampler reads sampling parameters; `false` is a greedy-only one.
    sampling_params: bool,
}

impl ExecutorTrait for FakeExecutor {
    fn execute(&mut self, _: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        // The arena was allocated before any forward: the batch carries the
        // manager's step inputs.
        *self.arena_allocated_at_init.lock().unwrap() = Some(batch.is_unified_kv());
        let mut sampled: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> = SmallVec::new();
        for _ in 0..batch.batch_size() {
            sampled.push(smallvec![SampledToken::new(11)]);
        }
        ExecutionResult {
            batch,
            sampled_tokens: sampled,
            ..Default::default()
        }
    }

    fn shutdown(&mut self) {}

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            sampler: SamplerCapabilities {
                grammar_masks: true,
                sampling_params: self.sampling_params,
                min_tokens_mask: false,
            },
            ..engine_core::ExecutorFacts::default()
        }
    }
}

fn executor() -> (FakeExecutor, Seen) {
    let stepped = Arc::new(Mutex::new(None));
    (
        FakeExecutor {
            arena_allocated_at_init: Arc::clone(&stepped),
            sampling_params: true,
        },
        stepped,
    )
}

/// The fixture's registry-style name, which must never key a hand-off.
const MODEL_NAME: &str = "test/unified-boot";
const PAGE: usize = 16;
const VOCAB: usize = 32_000;

/// Four full-attention layers on 16-token pages.
fn layout() -> KVCacheLayout {
    kv_layout(PAGE, &[(4, None)])
}

/// Four rows of 256 tokens with prefix caching on.
fn schedule() -> SchedulerConfig {
    SchedulerConfig {
        max_batch_size: 4,
        max_seq_len: 256,
        enable_prefix_caching: true,
        ..SchedulerConfig::default()
    }
}

/// The parts of an engine over `executor` and a one-device cache of `pages`
/// pages that `bridge` allocated, as a boot hands it in, scheduling by
/// `schedule` with `host_tier` and `transfer` to bring up.
fn parts_over(
    schedule: SchedulerConfig,
    pages: u64,
    mut bridge: FakeBridge,
    executor: Box<dyn ExecutorTrait>,
    host_tier: Option<engine_core::HostTierConfig>,
    transfer: Option<engine_driver::TransferParts>,
) -> (engine_driver::EngineParts, Arc<engine_kv::UnifiedKvCache>) {
    bridge.set_device_memory(vec![(80 * GIB, 76 * GIB)]);
    let bounds = engine_kv::LayoutBounds {
        prefix_caching: schedule.enable_prefix_caching,
        ..engine_kv::LayoutBounds::for_test(schedule.max_seq_len, schedule.max_batch_size)
    };
    let cache = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &layout(),
        &bounds,
        pages,
    ));
    cache
        .allocate(&mut bridge)
        .expect("the fake bridge allocates the arena");
    let parts = engine_driver::EngineParts {
        settings: engine_driver::EngineSettings {
            max_batch_size: schedule.max_batch_size,
            max_seq_len: schedule.max_seq_len,
            max_queue_size: 0,
            sampler: engine_core::SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap: false,
            ep_idle_step: false,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
            diffusion: None,
            watermark: None,
        },
        rt: Box::new(bridge),
        executor,
        scheduler: Scheduler::for_test(schedule, Arc::clone(&cache), None, VOCAB),
        kv: Arc::clone(&cache),
        eos_token_ids: SmallVec::new(),
        vocab_size: VOCAB,
        speculation: engine_core::config::Speculation::default(),
        device_ordinals: vec![0],
        host_tier,
        transfer,
        dkv: None,
    };
    (parts, cache)
}

/// The engine booted from parts over `executor` and an injected one-device
/// cache of 64 pages that `bridge` allocated, with `host_tier` to attach.
fn injected(
    host_tier: Option<engine_core::HostTierConfig>,
    bridge: FakeBridge,
    executor: Box<dyn ExecutorTrait>,
) -> Engine {
    let (parts, _) = parts_over(schedule(), 64, bridge, executor, host_tier, None);
    Engine::from_parts(parts).expect("the engine boots from its parts")
}

/// The engine over an injected cache, booted.
fn booted() -> (Engine, Seen) {
    let (fake, stepped) = executor();
    let engine = injected(None, FakeBridge::new(), Box::new(fake));
    (engine, stepped)
}

#[test]
fn a_unified_engine_boots_and_serves_a_request() {
    let (mut engine, stepped) = booted();
    assert!(engine.free_kv_pages() > 0, "the pool has pages to give");

    let tokens: Vec<i64> = (100..140).collect();
    let stream = engine
        .submit(Submission::text(&tokens, 3, true))
        .expect("submit");
    for _ in 0..50 {
        if stream.is_done() {
            break;
        }
        engine.step();
    }
    assert!(stream.is_done());
    assert_eq!(stream.drain_all(), vec![11, 11, 11]);
    assert_eq!(
        *stepped.lock().unwrap(),
        Some(true),
        "the forward ran on the manager's step inputs"
    );
    engine.shutdown();
}

// ---- The in-process host/disk KV tier --------------------------------------

/// A host-only tier sized to `host_bytes`: a disk level would also need the
/// host's free disk to clear twice the pool.
fn host_tier(host_bytes: usize) -> engine_core::HostTierConfig {
    engine_core::HostTierConfig {
        host_bytes,
        disk_max_bytes: Some(0),
        ..Default::default()
    }
}

/// Boots the engine with `host_tier` over `bridge`, which the caller has
/// already taught which compute streams and host pads it can provide.
fn boot_with(host_tier: Option<engine_core::HostTierConfig>, bridge: FakeBridge) -> Engine {
    let (fake, ..) = executor();
    injected(host_tier, bridge, Box::new(fake))
}

#[test]
#[should_panic(expected = "no MAX compute stream handle")]
fn a_host_tier_without_a_compute_stream_to_order_its_copies_fails_the_boot() {
    // The fake bridge reports no MAX compute stream handle by default; the
    // arena bases it still hands out are addresses only.
    boot_with(
        Some(host_tier(4 << 20)),
        FakeBridge::new().with_tensor_addresses(),
    );
}

/// The registry-free boot attaches the tier in `Engine::from_parts`, and a
/// tier it asked for that cannot come up fails the boot there too.
#[test]
fn an_engine_from_parts_fails_on_a_host_tier_that_cannot_come_up() {
    let bridge = FakeBridge::new().with_tensor_addresses();
    bridge.set_compute_stream_handle(0x1234);
    let (fake, ..) = executor();
    let (parts, _) = parts_over(
        schedule(),
        64,
        bridge,
        Box::new(fake),
        Some(host_tier(256 << 20)),
        None,
    );
    let refused = Engine::from_parts(parts);
    let error = refused.err().expect("no pinned host memory, no tier");
    assert!(
        error.contains("cannot allocate pinned host memory"),
        "{error}"
    );
}

/// The parts of an engine over a one-device cache of `pages` pages whose
/// arena the fake bridge gave addresses, with no tier; `schedule`'s role and
/// `transfer` reach it, and the cache comes back beside it.
fn engine_parts(
    schedule: SchedulerConfig,
    pages: u64,
    transfer: Option<engine_driver::TransferParts>,
) -> (engine_driver::EngineParts, Arc<engine_kv::UnifiedKvCache>) {
    let (fake, ..) = executor();
    parts_over(
        schedule,
        pages,
        FakeBridge::new().with_tensor_addresses(),
        Box::new(fake),
        None,
        transfer,
    )
}

/// An engine from [`engine_parts`].
fn try_engine_from_parts(
    schedule: SchedulerConfig,
    pages: u64,
    transfer: Option<engine_driver::TransferParts>,
) -> Result<(Engine, Arc<engine_kv::UnifiedKvCache>), String> {
    let (parts, cache) = engine_parts(schedule, pages, transfer);
    Ok((Engine::from_parts(parts)?, cache))
}

/// Boots with a `--thinking-temperature 0.6` default, on a model that names
/// its reasoning tokens when `reasoning`, over a sampler that reads sampling
/// parameters when `sampling_params`, or a speculative graph that samples
/// when `spec` is `Some(sampled_rows)`.
fn boot_with_thinking_default(
    reasoning: bool,
    sampling_params: bool,
    spec: Option<bool>,
) -> Result<Engine, String> {
    let (mut parts, _) = engine_parts(schedule(), 64, None);
    parts.settings.sampler.thinking_temperature = Some(0.6);
    parts.settings.reasoning_token_ids = reasoning.then_some([100, 101]);
    let (mut fake, ..) = executor();
    fake.sampling_params = sampling_params;
    parts.executor = Box::new(fake);
    if let Some(sampled_rows) = spec {
        parts.speculation.enabled = true;
        parts.speculation.capabilities.sampled_rows = sampled_rows;
    }
    Engine::from_parts(parts)
}

#[test]
fn a_thinking_temperature_default_needs_a_sampler_that_samples() {
    let error = boot_with_thinking_default(true, false, None)
        .err()
        .expect("a greedy-only sampler cannot sample the reasoning span");
    assert!(
        error.contains("--thinking-temperature 0.6 needs a sampler that samples"),
        "{error}"
    );
    boot_with_thinking_default(true, true, None)
        .expect("the sampler reads sampling parameters")
        .shutdown();
}

#[test]
fn a_thinking_temperature_default_needs_a_speculative_graph_that_samples() {
    let error = boot_with_thinking_default(true, true, Some(false))
        .err()
        .expect("an argmax-only speculative graph cannot sample the reasoning span");
    assert!(
        error.contains("--thinking-temperature 0.6 needs a speculative graph that samples"),
        "{error}"
    );
}

#[test]
fn a_thinking_temperature_default_needs_reasoning_tokens() {
    for (sampling_params, spec) in [(true, None), (false, None), (true, Some(true))] {
        let error = boot_with_thinking_default(false, sampling_params, spec)
            .err()
            .expect("no reasoning span for the default to apply to");
        assert!(
            error.contains(
                "--thinking-temperature 0.6 needs a model that names its reasoning tokens"
            ),
            "{error}"
        );
    }
}

/// An engine from parts over a 64-page cache with no role and no tier.
fn engine_from_parts() -> (Engine, Arc<engine_kv::UnifiedKvCache>) {
    try_engine_from_parts(schedule(), 64, None).expect("no tier or role to bring up")
}

/// A schedule that serves `role`.
fn role_schedule(role: engine_core::disagg::DisaggRole) -> SchedulerConfig {
    let mut schedule = schedule();
    schedule.disagg.role = Some(role);
    schedule
}

/// The transfer records of an artifact with the fixture's page size.
fn transfer_parts() -> engine_driver::TransferParts {
    engine_driver::TransferParts {
        model_id: "artifact/v1;org/m@abc;max=26.1".to_owned(),
        page_size: PAGE,
        dcp: (1, 1),
        pipeline: None,
    }
}

/// Attaches `role` keyed on `model_id` over a loopback transport, which
/// never reads: no hand-off is posted.
fn attach_loopback(
    engine: &mut Engine,
    cache: &Arc<engine_kv::UnifiedKvCache>,
    role: engine_core::disagg::DisaggRole,
    model_id: &str,
) {
    let facts = engine_driver::TransferFacts {
        model_id: model_id.to_owned(),
        dcp: (1, 1),
    };
    engine.attach_disagg_with_transport(
        cache,
        role,
        engine_core::disagg::DisaggConfig::default(),
        &facts,
        |transfer| {
            // SAFETY: nothing posts a read on this transport, so no
            // descriptor's address is ever dereferenced.
            Arc::new(unsafe {
                engine_disagg::LoopbackTransport::new(
                    engine_disagg::LoopbackFabric::new(),
                    transfer.groups[0].bases.len(),
                )
            })
        },
    );
}

/// The KV export leg pins `thinking_temperature` to 0 on every model, so a
/// model that names no reasoning tokens admits it there and refuses it on
/// any other request.
#[test]
fn an_export_leg_with_a_pinned_thinking_temperature_is_admitted() {
    let (mut engine, cache) = engine_from_parts();
    attach_loopback(
        &mut engine,
        &cache,
        engine_core::disagg::DisaggRole::Export,
        "m",
    );
    let submit = |disaggregation| {
        engine.submit(Submission {
            tokens: &[7, 8, 9],
            tracker: None,
            kind: engine_core::SubmitKind::Text(engine_core::TextSubmit {
                max_new_tokens: 1,
                sampling: engine_core::config::SamplerOverrides {
                    temperature: Some(0.0),
                    thinking_temperature: Some(0.0),
                    ..Default::default()
                },
                disaggregation,
                ..Default::default()
            }),
        })
    };
    let export = Arc::new(engine_core::disagg::KvExport::new(None));
    submit(Some(engine_core::disagg::Disaggregation::Export(export)))
        .expect("the export leg is exempt");
    let error = submit(None).expect_err("no reasoning span");
    assert!(
        matches!(&error, engine_core::EngineError::RequestNotSupported(feature)
            if feature == "thinking_temperature on a model that names no reasoning tokens"),
        "{error:?}"
    );
    engine.shutdown();
}

/// The registry-free attach keys the hand-off on the facts it was handed,
/// not on any registry name, so two legs pair exactly when their model ids,
/// KV layouts and windows agree.
#[test]
fn install_disagg_keys_the_hand_off_on_the_facts() {
    let (mut engine, cache) = engine_from_parts();
    attach_loopback(
        &mut engine,
        &cache,
        engine_core::disagg::DisaggRole::Export,
        "m",
    );
    let capabilities = cache
        .transfer_capabilities()
        .expect("the role attached a connector");
    assert!(capabilities.kv_export && !capabilities.kv_import);
    assert_eq!(capabilities.page_size, 16);
    assert_eq!((capabilities.dcp_size, capabilities.dcp_interleave), (1, 1));
    let leaf = engine_disagg::LeafLayout::from_fabric(
        &cache.fabric_layout(),
        &[0],
        1,
        engine_driver::unified_boot::arena_single_allocation(),
    );
    let expected = engine_disagg::compat_digest("m", &leaf.kv_layout, &leaf.windows);
    assert_eq!(capabilities.compat_digest, expected.to_vec());
    assert_ne!(
        capabilities.compat_digest,
        engine_disagg::compat_digest(MODEL_NAME, &leaf.kv_layout, &leaf.windows).to_vec(),
        "the registry name must not key the hand-off"
    );
    engine.shutdown();
}

/// An engine from parts still drains and detaches its transfer at
/// shutdown, so no NIC touches KV memory after the device context goes.
#[test]
fn an_engine_with_a_role_drains_and_detaches_at_shutdown() {
    let (mut engine, cache) = engine_from_parts();
    attach_loopback(
        &mut engine,
        &cache,
        engine_core::disagg::DisaggRole::Import,
        "m",
    );
    assert!(
        cache
            .transfer_capabilities()
            .is_some_and(|caps| caps.kv_import)
    );
    engine.shutdown();
    assert!(
        cache.transfer_capabilities().is_none(),
        "shutdown left the transfer attached"
    );
}

/// A role an engine from parts cannot attach fails the boot rather than
/// serving with the role off; this build has no NIXL to attach it over.
#[cfg(not(feature = "dkv"))]
#[test]
fn an_engine_from_parts_with_a_role_and_no_transport_fails() {
    let error = try_engine_from_parts(
        role_schedule(engine_core::disagg::DisaggRole::Export),
        64,
        Some(transfer_parts()),
    )
    .err()
    .expect("no transport, no role");
    assert!(error.contains("without the `dkv` feature"), "{error}");
}

#[test]
fn a_role_without_artifact_facts_fails() {
    let error = try_engine_from_parts(
        role_schedule(engine_core::disagg::DisaggRole::Import),
        64,
        None,
    )
    .err()
    .expect("no identity, no role");
    assert!(error.contains("no transfer identity"), "{error}");
}

#[test]
fn a_page_size_that_is_not_the_fabrics_fails() {
    let transfer = engine_driver::TransferParts {
        page_size: 32,
        ..transfer_parts()
    };
    let error = try_engine_from_parts(
        role_schedule(engine_core::disagg::DisaggRole::Export),
        64,
        Some(transfer),
    )
    .err()
    .expect("a page size the fabric does not use");
    assert!(
        error.contains("page size 32") && error.contains("fabric's 16"),
        "{error}"
    );
}

/// The pool budget sets how many pages each leg holds, never a stride, so a
/// prefill leg and a decode leg sized differently still pair.
#[test]
fn legs_with_different_pool_budgets_report_one_compat_digest() {
    let digest = |pages| {
        let (mut engine, cache) =
            try_engine_from_parts(schedule(), pages, None).expect("no role to bring up");
        attach_loopback(
            &mut engine,
            &cache,
            engine_core::disagg::DisaggRole::Export,
            "m",
        );
        let pool_bytes = cache.fabric_layout().arena_len;
        let digest = cache
            .transfer_capabilities()
            .expect("the role attached a connector")
            .compat_digest;
        engine.shutdown();
        (pool_bytes, digest)
    };
    let (small_pool, small) = digest(64);
    let (large_pool, large) = digest(256);
    assert_ne!(
        small_pool, large_pool,
        "the budgets must size different pools"
    );
    assert_eq!(small, large);
}
