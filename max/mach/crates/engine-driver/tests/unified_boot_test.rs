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
//! The engine over the unified KV cache, booted end to end on the fake bridge
//! (design 9.1 step 8): sizing from the one `--device-memory-utilization`
//! knob, the arena allocated before the executor initializes, the scheduler
//! and executor handed the unified cache, a request served through the real
//! scheduler, and the boot refusals.

#![allow(clippy::disallowed_types, reason = "registry boot fixtures")]

use std::sync::{Arc, Mutex};

use engine_core::{
    Config, InputSlotMap, KVCacheConfig, ModelParams, RuntimeBridge, SampledToken,
    SamplerCapabilities, Submission,
    ready_batch::{ExecutionResult, ReadyBatch},
    test_logs::captured_logs,
    test_util::FakeBridge,
    traits::Executor as ExecutorTrait,
};
use engine_driver::Engine;
use smallvec::{SmallVec, smallvec};

const GIB: usize = 1 << 30;

/// What a fake executor saw, shared with the test.
type Seen = Arc<Mutex<Option<bool>>>;

/// An executor with no device work that records what the driver offered it.
struct FakeExecutor {
    offered_unified: Seen,
    arena_allocated_at_init: Seen,
    /// The vision MEF `load_vision_model` loads, as the real executor does
    /// before the pool is sized.
    vision_mef: Option<String>,
    /// The sampler reads sampling parameters; `false` is a greedy-only one.
    sampling_params: bool,
}

impl ExecutorTrait for FakeExecutor {
    fn attach_unified_kv(&mut self, kv: &dyn std::any::Any) -> bool {
        let taken = kv.is::<engine_rt::kv_leaves::UnifiedKv>();
        *self.offered_unified.lock().unwrap() = Some(taken);
        taken
    }

    fn load_vision_model(&mut self, rt: &mut dyn RuntimeBridge) {
        if let Some(mef) = &self.vision_mef {
            let _ = rt.load_mef(mef);
        }
    }

    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    /// Runs a forward that allocates nothing, so the ledger claims only the
    /// margin.
    fn warmup_prefill(&mut self, _: &mut dyn RuntimeBridge, _: Option<usize>) -> bool {
        true
    }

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

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {}

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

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

fn executor() -> (FakeExecutor, Seen, Seen) {
    let offered = Arc::new(Mutex::new(None));
    let stepped = Arc::new(Mutex::new(None));
    (
        FakeExecutor {
            offered_unified: Arc::clone(&offered),
            arena_allocated_at_init: Arc::clone(&stepped),
            vision_mef: None,
            sampling_params: true,
        },
        offered,
        stepped,
    )
}

fn model() -> ModelParams {
    ModelParams {
        name: "test/unified-boot".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 4,
            num_kv_heads: 4,
            head_dim: 64,
            ..KVCacheConfig::default()
        }],
        page_size: 16,
        vocab_size: 32_000,
        ..ModelParams::default()
    }
}

fn config(utilization: f64) -> Config {
    Config {
        max_batch_size: 4,
        max_seq_len: 256,
        enable_prefix_caching: true,
        device_memory_utilization: utilization,
        ..Config::default()
    }
}

/// A fake device that reports allocation statistics, so a boot measures.
fn measurable(bridge: &FakeBridge) {
    bridge.set_alloc_stats(engine_core::test_util::FakeAllocStats::new(&[GIB as u64]));
}

fn bridge(total: usize, free: usize) -> Box<dyn RuntimeBridge> {
    let bridge = FakeBridge::new();
    bridge.set_device_memory(vec![(total, free)]);
    measurable(&bridge);
    Box::new(bridge)
}

/// An 80 GiB device with 4 GiB resident: even at 0.4 utilization the budget
/// clears the ledger's margin, so the pool is sized by the utilization knob
/// alone.
fn booted(utilization: f64) -> (Engine, Seen, Seen) {
    let mut engine =
        Engine::with_unified_runtime(config(utilization), model(), bridge(80 * GIB, 76 * GIB));
    let (fake, offered, stepped) = executor();
    engine.initialize(Some(Box::new(fake)), None);
    (engine, offered, stepped)
}

#[test]
fn a_unified_engine_boots_offers_the_cache_to_the_executor_and_serves_a_request() {
    let (mut engine, offered, stepped) = booted(0.9);
    assert_eq!(
        *offered.lock().unwrap(),
        Some(true),
        "the driver offered the executor its unified KV handle"
    );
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

#[test]
fn the_one_utilization_knob_sizes_the_pool() {
    let (small, ..) = booted(0.4);
    let (large, ..) = booted(0.9);
    assert!(
        large.free_kv_pages() > small.free_kv_pages(),
        "{} pages at 0.9 vs {} at 0.4",
        large.free_kv_pages(),
        small.free_kv_pages()
    );
}

#[test]
fn a_runtime_that_reports_no_device_memory_cannot_size_the_pool() {
    let mut engine = Engine::with_unified_runtime(config(0.9), model(), bridge(0, 0));
    let (fake, ..) = executor();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.initialize(Some(Box::new(fake)), None);
    }))
    .expect_err("boot is refused");
    let msg = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    assert!(msg.contains("no device memory"), "{msg}");
}

#[test]
fn a_zero_utilization_names_the_knob() {
    let mut engine = Engine::with_unified_runtime(config(0.0), model(), bridge(24 * GIB, 20 * GIB));
    let (fake, ..) = executor();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.initialize(Some(Box::new(fake)), None);
    }))
    .expect_err("boot is refused");
    let msg = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    assert!(msg.contains("--device-memory-utilization"), "{msg}");
}

/// The pool is sized only from a measurement, so a runtime that reports no
/// allocation statistics (MLRT's memory manager off) cannot boot.
#[test]
fn a_runtime_without_allocation_statistics_is_refused() {
    let bridge = FakeBridge::new();
    bridge.set_device_memory(vec![(80 * GIB, 76 * GIB)]);
    let mut engine = Engine::with_unified_runtime(config(0.9), model(), Box::new(bridge));
    let (fake, ..) = executor();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.initialize(Some(Box::new(fake)), None);
    }))
    .expect_err("boot is refused");
    let msg = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    assert!(msg.contains("no allocation statistics"), "{msg}");
}

const VISION_MEF: &str = "/fake/minimax-m3-vision.mef";

/// The M3 family, whose encoder reserve is nonzero, over the boot model, with
/// the image slots of a vision decoder.
fn vision_model() -> ModelParams {
    ModelParams {
        vision_family: engine_core::VisionFamily::MiniMaxM3,
        input_slots: InputSlotMap {
            image_embeddings: 3,
            image_token_indices: 4,
            ..InputSlotMap::default()
        },
        ..model()
    }
}

fn vision_config() -> Config {
    Config {
        vision_mef_path: VISION_MEF.to_owned(),
        max_image_embedding_rows: 36_864,
        ..config(0.9)
    }
}

/// The encoder reserve the tests set with `--vision-encoder-reserve-bytes`.
const ENCODER_RESERVE: usize = 6 << 30;

/// [`vision_config`] with the encoder reserve set.
fn reserved_vision_config() -> Config {
    Config {
        vision_encoder_reserve_bytes: Some(ENCODER_RESERVE),
        ..vision_config()
    }
}

/// Boots on one `(total, free)` device whose vision MEF takes `weights` of
/// device 0 when it loads, and returns the pool and the huge page.
fn vision_boot(config: Config, model: ModelParams, weights: usize) -> (u64, u64) {
    let bridge = FakeBridge::new();
    bridge.set_device_memory(vec![(180 * GIB, 150 * GIB)]);
    bridge.set_mef_resident_bytes(VISION_MEF, weights);
    measurable(&bridge);
    let vision = !config.vision_mef_path.is_empty();
    let mut engine = Engine::with_unified_runtime(config, model, Box::new(bridge));
    let (mut fake, ..) = executor();
    fake.vision_mef = vision.then(|| VISION_MEF.to_owned());
    engine.initialize(Some(Box::new(fake)), None);
    let summary = engine.kv_pool_summary().expect("a sized pool");
    engine.shutdown();
    (summary.pool_bytes, summary.huge_page_bytes)
}

/// The vision encoder loads before the pool is sized, so its weights are
/// measured as resident, and the pool also leaves the encoder's activation
/// reserve free on device 0. Both come off the budget exactly once (to the
/// planner's huge page).
#[test]
fn the_pool_is_sized_after_the_vision_model_loads_and_keeps_its_reserve() {
    let reserve = ENCODER_RESERVE as u64;
    let weights = 1_731_134_464;
    let (text, huge) = vision_boot(config(0.9), model(), 0);
    assert!(text > 40 * GIB as u64, "the pool was sized: {text}");
    let within_a_huge_page = |pool: u64, expected: u64| {
        let off = (text - pool).abs_diff(expected);
        assert!(
            off <= huge,
            "{text} - {pool} is {expected} to within {huge}"
        );
    };
    let (vision, _) = vision_boot(reserved_vision_config(), vision_model(), weights);
    within_a_huge_page(vision, weights as u64 + reserve);
    let no_reserve = vision_config();
    let (vision, _) = vision_boot(no_reserve, vision_model(), weights);
    within_a_huge_page(vision, weights as u64);
}

/// The boot logs what the encoder's load took, what sizing charged for its
/// reserve, and whether device 0 kept the reserve free after initialization.
/// Asserted in a re-exec'd child running only this test: a sibling test
/// reaching the same callsites with no subscriber can cache them as
/// never-interested mid-boot, dropping lines from the capture.
#[test]
fn boot_logs_the_vision_encoders_device_0_headroom() {
    const CHILD_ENV: &str = "MACH_VISION_HEADROOM_LOG_CHILD";
    if std::env::var(CHILD_ENV).is_err() {
        let status = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", "boot_logs_the_vision_encoders_device_0_headroom"])
            .env(CHILD_ENV, "1")
            .status()
            .expect("re-exec test binary");
        assert!(status.success(), "the child's log assertions failed");
        return;
    }
    let logs = captured_logs(tracing::Level::INFO, || {
        vision_boot(reserved_vision_config(), vision_model(), 2 * GIB);
    });
    let loaded = logs
        .lines()
        .find(|l| l.contains("vision encoder loaded before KV sizing"))
        .unwrap_or_else(|| panic!("no load line in:\n{logs}"));
    assert!(loaded.contains("vision_resident_gib=2.0"), "{loaded}");
    // The ledger table that the sizing line prints claims the reserve on device 0.
    assert!(
        logs.contains("unified KV pool sized"),
        "no sizing line in:\n{logs}"
    );
    let claim = logs
        .lines()
        .find(|l| l.contains("vision encoder activations"))
        .unwrap_or_else(|| panic!("no vision encoder claim in:\n{logs}"));
    let cols: Vec<&str> = claim.split_whitespace().collect();
    assert!(cols.ends_with(&["0", "6.00", "GiB", "engine"]), "{claim}");
    let line = logs
        .lines()
        .find(|l| l.contains("vision encoder headroom on device 0 after initialization"))
        .unwrap_or_else(|| panic!("no headroom line in:\n{logs}"));
    // The fake device keeps the arena out of its free memory: 150 - 2 GiB.
    for field in [
        "free_gib=148.0",
        "vision_resident_gib=2.0",
        "encoder_reserve_gib=6.0",
        "reserve_charged_to_kv=true",
        "headroom_gib=142.0",
    ] {
        assert!(line.contains(field), "{field} missing from {line}");
    }
    assert!(!logs.contains("less free memory than the vision encoder's reserve"));

    let logs = captured_logs(tracing::Level::INFO, || {
        vision_boot(config(0.9), model(), 0);
    });
    assert!(
        !logs.contains("vision encoder"),
        "a text boot logs no vision line"
    );
}

// ---- The measured vision encoder --------------------------------------------

/// Peaks the measuring fake executor's warmups reach above the stand-in arena.
const PREFILL_PEAK: u64 = 3 << 30;
const VISION_PEAK: u64 = 9 << 30;
/// A clip's step peaks higher than the image's: it carries more rows.
const CLIP_PEAK: u64 = 12 << 30;
const CLIP_ROWS: u32 = 24_576;

/// An executor whose warmups allocate on a fake device that reports
/// allocation statistics, so the boot measures them, and that records the
/// images its vision warmup was handed.
struct MeasuredExecutor {
    inner: FakeExecutor,
    stats: Arc<engine_core::test_util::FakeAllocStats>,
    vision_warmups: Arc<Mutex<Vec<u32>>>,
    /// False plays a prefill warmup that failed: it allocates nothing and
    /// reports that it did not run.
    warms_prefill: bool,
    decode_peak: u64,
    capture_peak: u64,
}

impl ExecutorTrait for MeasuredExecutor {
    fn attach_unified_kv(&mut self, kv: &dyn std::any::Any) -> bool {
        self.inner.attach_unified_kv(kv)
    }

    fn load_vision_model(&mut self, rt: &mut dyn RuntimeBridge) {
        self.inner.load_vision_model(rt);
    }

    fn initialize(&mut self, _: &mut dyn RuntimeBridge) {}

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        self.inner.execute(rt, batch)
    }

    fn warmup_prefill(&mut self, _: &mut dyn RuntimeBridge, _: Option<usize>) -> bool {
        if !self.warms_prefill {
            return false;
        }
        self.stats.transient(0, PREFILL_PEAK);
        true
    }

    fn warmup_vision(
        &mut self,
        _: &mut dyn RuntimeBridge,
        _: Option<usize>,
        image: &engine_core::RequestImage,
    ) -> bool {
        self.vision_warmups.lock().unwrap().push(image.num_tokens);
        let peak = if image.num_tokens == CLIP_ROWS {
            CLIP_PEAK
        } else {
            VISION_PEAK
        };
        self.stats.transient(0, peak);
        true
    }

    fn warmup_decode(&mut self, _: &mut dyn RuntimeBridge) -> bool {
        self.stats.transient(0, self.decode_peak);
        self.decode_peak > 0
    }

    fn warmup_graph_capture(&mut self, _: &mut dyn RuntimeBridge) {
        self.stats.transient(0, self.capture_peak);
    }

    fn shutdown(&mut self) {}

    fn graph_captured_count(&self) -> usize {
        0
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        engine_core::ExecutorFacts {
            sampler: self.inner.facts().sampler,
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// The largest image a served profile lays out, as the CLI hands it in; its
/// payload never reaches a real encoder here.
fn warmup_image(rows: u32) -> engine_core::RequestImage {
    engine_core::RequestImage {
        content_key: 0,
        image_token_indices: SmallVec::new(),
        num_tokens: rows,
        source: engine_core::EmbeddingSource::HostBytes(Arc::from(Vec::new())),
        grid: engine_core::request::MediaGrid::Unknown,
        positions: None,
    }
}

/// Boots on a device that reports allocation statistics, so the boot
/// measures its warmups on a stand-in cache; returns the pool, the huge page,
/// and the row counts of the images the vision warmup ran with.
fn measured_boot(
    config: Config,
    model: ModelParams,
    weights: usize,
    image: Option<engine_core::RequestImage>,
    clip: Option<engine_core::RequestImage>,
) -> (u64, u64, Vec<u32>) {
    measured_boot_warming(config, model, weights, image, clip, true)
}

/// [`measured_boot`], with `warms_prefill` false playing a prefill warmup
/// that failed.
fn measured_boot_warming(
    config: Config,
    model: ModelParams,
    weights: usize,
    image: Option<engine_core::RequestImage>,
    clip: Option<engine_core::RequestImage>,
    warms_prefill: bool,
) -> (u64, u64, Vec<u32>) {
    let bridge = FakeBridge::new();
    bridge.set_device_memory(vec![(180 * GIB, 150 * GIB)]);
    bridge.set_mef_resident_bytes(VISION_MEF, weights);
    let stats = engine_core::test_util::FakeAllocStats::new(&[30 * GIB as u64]);
    bridge.set_alloc_stats(Arc::clone(&stats));
    let vision = !config.vision_mef_path.is_empty();
    let mut engine = Engine::with_unified_runtime(config, model, Box::new(bridge));
    if let Some(image) = image {
        engine.set_vision_warmup_image(image);
    }
    if let Some(clip) = clip {
        engine.set_vision_warmup_clip(clip);
    }
    let (mut inner, ..) = executor();
    inner.vision_mef = vision.then(|| VISION_MEF.to_owned());
    let vision_warmups = Arc::new(Mutex::new(Vec::new()));
    let fake = MeasuredExecutor {
        inner,
        stats,
        vision_warmups: Arc::clone(&vision_warmups),
        warms_prefill,
        decode_peak: 0,
        capture_peak: 0,
    };
    engine.initialize(Some(Box::new(fake)), None);
    let summary = engine.kv_pool_summary().expect("a sized pool");
    engine.shutdown();
    let warmups = vision_warmups.lock().unwrap().clone();
    (summary.pool_bytes, summary.huge_page_bytes, warmups)
}

/// A measuring vision boot runs the image warmup, claims its peak as an
/// eager shape (the largest here, so it is the eager claim), and no longer
/// holds the family's fixed encoder reserve; without a warmup image the
/// boot falls back to that reserve.
#[test]
fn a_measured_vision_boot_claims_its_image_step_not_the_family_reserve() {
    let weights = 1_731_134_464;
    let (text, huge, warmups) = measured_boot(config(0.9), model(), 0, None, None);
    assert!(text > 40 * GIB as u64, "the pool was sized: {text}");
    assert!(warmups.is_empty(), "a text boot runs no vision warmup");
    let within_a_huge_page = |pool: u64, expected: u64| {
        let off = (text - pool).abs_diff(expected);
        assert!(
            off <= huge,
            "{text} - {pool} is {expected} to within {huge}"
        );
    };

    // The image step's peak replaces the prefill's as the eager claim; the
    // 6 GiB MiniMax-M3 reserve is not claimed.
    let (vision, _, warmups) = measured_boot(
        vision_config(),
        vision_model(),
        weights,
        Some(warmup_image(16_384)),
        None,
    );
    assert_eq!(
        warmups,
        vec![16_384],
        "the vision warmup ran with the image"
    );
    within_a_huge_page(vision, weights as u64 + (VISION_PEAK - PREFILL_PEAK));

    // No warmup image: the encoder is not measured, so only the flag's
    // reserve is held, and nothing without it.
    let reserve = ENCODER_RESERVE as u64;
    let (fallback, _, warmups) = measured_boot(
        reserved_vision_config(),
        vision_model(),
        weights,
        None,
        None,
    );
    assert!(warmups.is_empty());
    within_a_huge_page(fallback, weights as u64 + reserve);
    let (unset, _, _) = measured_boot(vision_config(), vision_model(), weights, None, None);
    within_a_huge_page(unset, weights as u64);

    // A per-clip video family warms its largest clip as a shape of its own;
    // the larger of the image and clip peaks is the eager claim.
    let (video, _, warmups) = measured_boot(
        vision_config(),
        vision_model(),
        weights,
        Some(warmup_image(16_384)),
        Some(warmup_image(CLIP_ROWS)),
    );
    assert_eq!(warmups, vec![16_384, CLIP_ROWS]);
    within_a_huge_page(video, weights as u64 + (CLIP_PEAK - PREFILL_PEAK));
}

/// A boot whose eager forward warmups all failed measured neither the
/// forward's transients nor capture's share, so it is refused rather than
/// sizing the pool as if they were zero.
#[test]
#[should_panic(expected = "no eager forward warmup ran")]
fn a_boot_that_ran_no_eager_forward_is_refused() {
    measured_boot_warming(config(0.9), model(), 0, None, None, false);
}

// ---- The in-process host/disk KV tier --------------------------------------

/// A boot config with a host-only tier sized to `host_bytes`: a disk level
/// would also need the host's free disk to clear twice the pool.
fn host_tier_config(host_bytes: usize) -> Config {
    Config {
        host_tier: Some(engine_core::HostTierConfig {
            host_bytes,
            disk_max_bytes: Some(0),
            ..Default::default()
        }),
        ..config(0.9)
    }
}

/// Boots the engine with `config` over `bridge`, which the caller has already
/// taught which compute streams and host pads it can provide.
fn boot_with(config: Config, bridge: FakeBridge) -> Engine {
    bridge.set_device_memory(vec![(80 * GIB, 76 * GIB)]);
    measurable(&bridge);
    let mut engine = Engine::with_unified_runtime(config, model(), Box::new(bridge));
    let (fake, ..) = executor();
    engine.initialize(Some(Box::new(fake)), None);
    engine
}

/// The huge block the host tier stages, so a test's byte budget is a whole
/// number of them whatever the pool planner settled on.
fn host_huge_block_bytes(engine: &Engine) -> usize {
    engine
        .kv_pool_summary()
        .expect("a sized pool")
        .huge_page_bytes
        .try_into()
        .expect("a huge page fits in a usize")
}

#[test]
#[should_panic(expected = "prefix caching is disabled")]
fn a_host_tier_without_prefix_caching_fails_the_boot() {
    let config = Config {
        enable_prefix_caching: false,
        ..host_tier_config(4 << 20)
    };
    boot_with(config, FakeBridge::new());
}

#[test]
#[should_panic(expected = "one tier serves a cache")]
fn a_host_tier_beside_a_dkv_endpoint_fails_the_boot() {
    let mut config = host_tier_config(4 << 20);
    config.dkv_endpoint = Some("ipc:///dkv".to_owned());
    // Refused before a `dkv` build's own bring-up dials the endpoint.
    boot_with(config, FakeBridge::new());
}

#[test]
#[should_panic(expected = "no MAX compute stream handle")]
fn a_host_tier_without_a_compute_stream_to_order_its_copies_fails_the_boot() {
    // The fake bridge reports no MAX compute stream handle by default; the
    // arena bases it still hands out are addresses only.
    boot_with(
        host_tier_config(4 << 20),
        FakeBridge::new().with_tensor_addresses(),
    );
}

#[test]
#[should_panic(expected = "cannot allocate pinned host memory")]
fn a_host_tier_the_runtime_allocates_no_pinned_memory_for_fails_the_boot() {
    // The budget has to clear one huge block of staging, whatever the pool
    // planner settled on, so the refusal under test is the missing pinned
    // memory and not an unstagedable budget. One device, so the pool's huge
    // page is the tier's staging block.
    let huge = {
        let mut engine = boot_with(config(0.9), FakeBridge::new());
        let huge = host_huge_block_bytes(&engine);
        engine.shutdown();
        huge
    };
    let bridge = FakeBridge::new().with_tensor_addresses();
    bridge.set_compute_stream_handle(0x1234);
    boot_with(host_tier_config(16 * huge), bridge);
}

/// The registry-free boot attaches the tier in `Engine::from_parts`, and a
/// tier it asked for that cannot come up fails the boot there too.
#[test]
fn an_engine_from_parts_fails_on_a_host_tier_that_cannot_come_up() {
    let (config, model) = (config(0.9), model());
    let cache = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    let mut bridge = FakeBridge::new().with_tensor_addresses();
    bridge.set_device_memory(vec![(80 * GIB, 76 * GIB)]);
    bridge.set_compute_stream_handle(0x1234);
    cache
        .allocate(&mut bridge)
        .expect("the fake bridge allocates the arena");
    let (fake, ..) = executor();
    let refused = Engine::from_parts(engine_driver::EngineParts {
        settings: engine_driver::EngineSettings {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            max_queue_size: 0,
            sampler: engine_core::SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap: false,
            ep_idle_step: false,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
        },
        rt: Box::new(bridge),
        executor: Box::new(fake),
        scheduler: engine_sched::Scheduler::new(config, &model, cache.clone(), None),
        kv: cache,
        eos_token_ids: SmallVec::new(),
        vocab_size: model.vocab_size,
        speculation: engine_core::config::Speculation::default(),
        device_ordinals: vec![0],
        host_tier: Some(engine_core::HostTierConfig {
            host_bytes: 256 << 20,
            disk_max_bytes: Some(0),
            ..Default::default()
        }),
        transfer: None,
        dkv: None,
    });
    let error = refused.err().expect("no pinned host memory, no tier");
    assert!(
        error.contains("cannot allocate pinned host memory"),
        "{error}"
    );
}

fn capture_boot(decode_peak: u64, capture_peak: u64) -> (u64, u64) {
    let bridge = FakeBridge::new();
    bridge.set_device_memory(vec![(180 * GIB, 150 * GIB)]);
    let stats = engine_core::test_util::FakeAllocStats::new(&[30 * GIB as u64]);
    bridge.set_alloc_stats(Arc::clone(&stats));
    let config = Config {
        enable_graph_capture: true,
        ..config(0.9)
    };
    let mut engine = Engine::with_unified_runtime(config, model(), Box::new(bridge));
    let (inner, ..) = executor();
    let fake = MeasuredExecutor {
        inner,
        stats,
        vision_warmups: Arc::default(),
        warms_prefill: true,
        decode_peak,
        capture_peak,
    };
    engine.initialize(Some(Box::new(fake)), None);
    let summary = engine.kv_pool_summary().expect("a sized pool");
    engine.shutdown();
    (summary.pool_bytes, summary.huge_page_bytes)
}

#[test]
fn a_spec_boot_claims_its_eager_decode_share() {
    let decode = 2 * GIB as u64;
    let (prefill_only, huge) = capture_boot(0, 0);
    let (with_decode, _) = capture_boot(decode, decode);
    assert!((with_decode - prefill_only).abs_diff(PREFILL_PEAK - decode) <= huge);
}

/// The parts of an engine over a one-device cache of `pages` pages whose
/// arena the fake bridge gave addresses, with no tier; `config`'s role and
/// `transfer` reach it, and the cache comes back beside it.
fn engine_parts(
    config: Config,
    pages: u64,
    transfer: Option<engine_driver::TransferParts>,
) -> (engine_driver::EngineParts, Arc<engine_kv::UnifiedKvCache>) {
    let model = model();
    let cache = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, pages,
    ));
    let mut bridge = FakeBridge::new().with_tensor_addresses();
    bridge.set_device_memory(vec![(80 * GIB, 76 * GIB)]);
    cache
        .allocate(&mut bridge)
        .expect("the fake bridge allocates the arena");
    let (fake, ..) = executor();
    let parts = engine_driver::EngineParts {
        settings: engine_driver::EngineSettings {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            max_queue_size: 0,
            sampler: engine_core::SamplerConfig::default(),
            min_new_tokens: 0,
            media: false,
            overlap: false,
            ep_idle_step: false,
            block_diffusion: false,
            block_diffusion_canvas_length: 0,
            reasoning_token_ids: None,
        },
        rt: Box::new(bridge),
        executor: Box::new(fake),
        scheduler: engine_sched::Scheduler::new(config, &model, cache.clone(), None),
        kv: cache.clone(),
        eos_token_ids: SmallVec::new(),
        vocab_size: model.vocab_size,
        speculation: engine_core::config::Speculation::default(),
        device_ordinals: vec![0],
        host_tier: None,
        transfer,
        dkv: None,
    };
    (parts, cache)
}

/// An engine from [`engine_parts`].
fn try_engine_from_parts(
    config: Config,
    pages: u64,
    transfer: Option<engine_driver::TransferParts>,
) -> Result<(Engine, Arc<engine_kv::UnifiedKvCache>), String> {
    let (parts, cache) = engine_parts(config, pages, transfer);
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
    let (mut parts, _) = engine_parts(config(0.9), 64, None);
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
    try_engine_from_parts(config(0.9), 64, None).expect("no tier or role to bring up")
}

/// A config whose scheduler serves `role`.
fn role_config(role: engine_core::disagg::DisaggRole) -> Config {
    let mut config = config(0.9);
    config.disagg.role = Some(role);
    config
}

/// The transfer records of an artifact with `model()`'s page size.
fn transfer_parts() -> engine_driver::TransferParts {
    engine_driver::TransferParts {
        model_id: "artifact/v1;org/m@abc;max=26.1".to_owned(),
        page_size: model().page_size,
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
        page_size: model().page_size,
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
        engine_disagg::compat_digest(&model().name, &leaf.kv_layout, &leaf.windows).to_vec(),
        "the registry name must not key the hand-off"
    );
    engine.shutdown();
}

/// An engine with no legacy config still drains and detaches its transfer at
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
        role_config(engine_core::disagg::DisaggRole::Export),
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
        role_config(engine_core::disagg::DisaggRole::Import),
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
        role_config(engine_core::disagg::DisaggRole::Export),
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
            try_engine_from_parts(config(0.9), pages, None).expect("no role to bring up");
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
