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
//! End-to-end byte gate for diffusion serving: the real engine (real
//! scheduler, real `engine_rt::RuntimeBridge`, [`DiffusionExecutor`]) over
//! the tiny fixture bundle, byte-compared against the fixture's golden
//! image.
//!
//! Skipped unless `MACH_DIFFUSION_FIXTURE` points at a bundle exported on
//! this machine's accelerator (the `MAX_PROFILER_TEST_SHIM` skip-when-unset
//! convention — CI has no GPU runner for this workflow; the monorepo's GPU
//! lane and dev boxes run it):
//!
//! ```text
//! ./bazelw run //max/mach/tools:gen_mef_diffusion -- \
//!     --output-dir /tmp/mach-tiny-bundle --tiny
//! MACH_DIFFUSION_FIXTURE=/tmp/mach-tiny-bundle \
//!     cargo test -p engine-driver --test diffusion_byte_gate
//! ```
//!
//! The fixture contract (pinned identically in `gen_mef_diffusion`, its CPU
//! test, and here, so drift fails a gate rather than skewing one): prompt
//! tokens `[1001..=1005]`, seed 42, 4 steps, guidance 3.5, golden image at
//! `fixture/golden_image.bin`, seeded latents at `fixture/latents_init.bin`.
//!
//! The gate proves its own polarity: a second request under a different
//! seed must NOT reproduce the golden bytes, so a wiring break that stopped
//! latents (or the seed) from reaching the denoise chain cannot green the
//! gate.

#![allow(clippy::disallowed_types, reason = "registry boot fixtures")]

use std::path::{Path, PathBuf};

use engine_core::{
    AsyncTokenStream, Config, ModelParams, Submission, SubmitKind,
    diffusion::{DiffusionParams, GeneratedImage},
};
use engine_driver::Engine;
use engine_rt::DiffusionExecutor;
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy};
use smallvec::smallvec;

const FIXTURE_TOKENS: [i64; 5] = [1001, 1002, 1003, 1004, 1005];
const FIXTURE_SEED: u64 = 42;
const FIXTURE_STEPS: u32 = 4;
const FIXTURE_GUIDANCE: f32 = 3.5;

/// Both gates drive a real engine on the one accelerator; a mutex keeps the
/// test harness from running them concurrently.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One-time process setup shared by the gates: a tracing subscriber (the
/// bridge reports runtime failures through tracing before exiting, so a
/// failed boot would otherwise die silently) and the host-JIT lib paths,
/// which must resolve before any threads exist.
fn gate_setup() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        engine_telemetry::init();
        engine_rt::ensure_mojo_jit_lib_paths();
    });
}

fn diffusion_policy() -> DefaultSchedulingPolicy {
    DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
        enable_chunked_prefill: false,
        enable_in_flight_batching: false,
        ring_prefill_width: 0,
        ..Default::default()
    })
}

/// Boots the real engine on the fixture bundle. The bridge's mandatory main
/// model is pointed at the bundle's weight-free `denoise_predict` MEF with
/// the bundle's `main_weights/` empty registry — the diffusion boot recipe
/// `max/mach/docs/diffusion.md` documents (the diffusion executor dispatches
/// stages through secondary handles only; the main model is never run).
fn boot(bundle_dir: &Path) -> Engine {
    let params =
        DiffusionParams::load(bundle_dir).expect("fixture bundle loads and its MEF hashes bind");
    let geometry = &params.manifest.geometry;
    let schedule = &params.manifest.schedule;
    let main_stage = params
        .manifest
        .stages
        .iter()
        .find(|s| s.name == "denoise_predict")
        .expect("the fixture bundle carries the weight-free denoise_predict stage");

    let config = Config {
        model_path: bundle_dir
            .join(
                main_stage
                    .mef
                    .as_deref()
                    .expect("v1 fixture stages carry a MEF"),
            )
            .to_str()
            .expect("bundle paths are UTF-8")
            .to_owned(),
        weights_path: bundle_dir
            .join("main_weights")
            .to_str()
            .expect("bundle paths are UTF-8")
            .to_owned(),
        max_batch_size: 1,
        max_seq_len: (geometry.max_prompt_tokens + schedule.max_steps + 1) as usize,
        device_memory_utilization: 0.0,
        diffusion: Some(params.clone()),
        ..Config::default()
    };
    let model = ModelParams {
        name: params.manifest.model_id.clone(),
        kv_cache_configs: smallvec![],
        vocab_size: usize::try_from(geometry.vocab_size).expect("vocab_size fits usize"),
        eos_token_ids: smallvec![],
        ..ModelParams::default()
    };

    let mut bridge = engine_rt::RuntimeBridge::new();
    bridge.initialize(&config, &model);
    let mut engine = engine_with(config, model, Box::new(bridge));
    let executor = DiffusionExecutor::new(params).expect("v1 fixture");
    engine.initialize(Some(Box::new(executor)), Some(diffusion_policy()));
    engine
}

/// Drives `step()` until the stream completes, bounded so a stall fails
/// loudly, and returns the streamed step indices.
fn run_to_done(engine: &mut Engine, stream: &AsyncTokenStream) -> Vec<i64> {
    let mut tokens = Vec::new();
    for _ in 0..64 {
        engine.step();
        while let Some(tok) = stream.try_pop() {
            tokens.push(tok);
        }
        if stream.is_done() {
            return tokens;
        }
    }
    panic!("image request did not complete within the step bound");
}

fn generate(
    engine: &mut Engine,
    bundle: &DiffusionParams,
    tokens: &[i64],
    num_denoise_steps: u32,
    seed: u64,
    guidance: Option<f32>,
) -> GeneratedImage {
    let geometry = &bundle.manifest.geometry;
    let stream = engine
        .submit(Submission {
            tokens,
            tracker: None,
            kind: SubmitKind::Image {
                width: geometry.width,
                height: geometry.height,
                num_denoise_steps,
                seed: Some(seed),
                guidance,
                conditioning_images: std::sync::Arc::default(),
            },
        })
        .expect("in-bounds image request admits");
    let steps = run_to_done(engine, &stream);
    assert_eq!(
        steps,
        (0..i64::from(num_denoise_steps)).collect::<Vec<_>>(),
        "each row streams its completed step index",
    );
    engine
        .take_generated_image(stream.id())
        .expect("the final step lands the image in the store")
}

#[test]
fn tiny_bundle_reproduces_the_golden_image_byte_for_byte() {
    let Ok(fixture) = std::env::var("MACH_DIFFUSION_FIXTURE") else {
        eprintln!("MACH_DIFFUSION_FIXTURE not set; skipping");
        return;
    };
    let _device = DEVICE.lock().expect("device mutex");
    gate_setup();
    let bundle_dir = PathBuf::from(&fixture);
    let golden =
        std::fs::read(bundle_dir.join("fixture/golden_image.bin")).expect("fixture golden image");
    let pinned_latents =
        std::fs::read(bundle_dir.join("fixture/latents_init.bin")).expect("fixture pinned latents");

    // The pinned latents are the exporter's rendering of the shared
    // generator spec; the engine must derive the identical bytes from the
    // seed alone, or the byte comparison below is comparing different
    // denoise inputs.
    let expected: Vec<u8> = engine_core::diffusion_schedule::seeded_normal_latents(
        FIXTURE_SEED,
        pinned_latents.len() / 4,
    )
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    assert_eq!(
        expected, pinned_latents,
        "engine and exporter disagree on the seeded latents; the generator \
         contract drifted",
    );

    let mut engine = boot(&bundle_dir);
    let params = DiffusionParams::load(&bundle_dir).expect("already loaded once");

    let image = generate(
        &mut engine,
        &params,
        &FIXTURE_TOKENS,
        FIXTURE_STEPS,
        FIXTURE_SEED,
        Some(FIXTURE_GUIDANCE),
    );
    assert_eq!(image.seed, FIXTURE_SEED, "the resolved seed is echoed");
    assert_eq!(
        image.rgb8.len(),
        golden.len(),
        "image size disagrees with the fixture",
    );
    assert_eq!(
        image.rgb8, golden,
        "engine output diverged from the fixture's golden image",
    );

    // Polarity: the same bundle under a different seed must produce
    // different bytes. A gate that cannot fail is no gate — this proves the
    // seed → latents → denoise chain is live in the comparison above.
    let other = generate(
        &mut engine,
        &params,
        &FIXTURE_TOKENS,
        FIXTURE_STEPS,
        FIXTURE_SEED + 1,
        Some(FIXTURE_GUIDANCE),
    );
    assert_ne!(
        other.rgb8, golden,
        "a different seed reproduced the golden image; the latents path is \
         not live and the gate above is vacuous",
    );

    engine.shutdown();
}

/// Full-bundle reference gate, env-gated like the tiny gate: serves a real
/// exported bundle and compares the generated image against the export
/// tool's `--reference` image (same tokens via `reference_tokens.bin`, seed
/// 42 — the tool's default — and the bundle's own default steps/guidance).
///
/// On CUDA the two must be byte-identical. On Apple Metal the FLUX.2
/// transformer is run-to-run nondeterministic (`max/mach/docs/diffusion.md`),
/// so the gate asserts the cross-side distance sits inside a generous
/// device-noise envelope instead: the measured same-side mean absolute
/// difference is ~2/255 (bf16) to ~5/255 (int8) at 512x512/4 steps, while a
/// wrong image sits an order of magnitude out, so the bound separates
/// chassis bugs from device noise with margin on both sides.
///
/// ```text
/// ./bazelw run //max/mach/tools:gen_mef_diffusion -- \
///     --output-dir ~/bundles/klein-512 --reference
/// MACH_DIFFUSION_REFERENCE_BUNDLE=~/bundles/klein-512 \
///     cargo test -p engine-driver --test diffusion_byte_gate
/// ```
#[test]
fn full_bundle_matches_the_reference_within_the_device_envelope() {
    let Ok(dir) = std::env::var("MACH_DIFFUSION_REFERENCE_BUNDLE") else {
        eprintln!("MACH_DIFFUSION_REFERENCE_BUNDLE not set; skipping");
        return;
    };
    let _device = DEVICE.lock().expect("device mutex");
    gate_setup();
    let bundle_dir = PathBuf::from(&dir);
    let reference = std::fs::read(bundle_dir.join("reference_image.bin")).expect("reference image");
    let token_bytes =
        std::fs::read(bundle_dir.join("reference_tokens.bin")).expect("reference tokens");
    assert_eq!(token_bytes.len() % 8, 0, "reference tokens are raw i64");
    let tokens: Vec<i64> = token_bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();

    let mut engine = boot(&bundle_dir);
    let params = DiffusionParams::load(&bundle_dir).expect("already loaded once");
    let steps = params.manifest.schedule.default_steps;
    let image = generate(&mut engine, &params, &tokens, steps, FIXTURE_SEED, None);
    engine.shutdown();

    assert_eq!(image.rgb8.len(), reference.len(), "image size vs reference");
    if image.rgb8 == reference {
        eprintln!("full bundle: byte-identical to the reference");
        return;
    }
    // CUDA is byte-deterministic for this stage graph: anything short of
    // identity is a real divergence, and the noise envelope below is a
    // Metal-only allowance (its kernel surface is run-to-run nondeterministic).
    assert!(
        params.manifest.devices.api == engine_core::diffusion::BundleDeviceApi::Metal,
        "CUDA/HIP bundle produced a non-identical image; the envelope does not \
         apply off Metal",
    );
    let differing = image
        .rgb8
        .iter()
        .zip(&reference)
        .filter(|(a, b)| a != b)
        .count();
    // Image sizes are far below f64's 52-bit mantissa.
    #[allow(clippy::cast_precision_loss)]
    let mean_abs = image
        .rgb8
        .iter()
        .zip(&reference)
        .map(|(&a, &b)| f64::from(a.abs_diff(b)))
        .sum::<f64>()
        / image.rgb8.len() as f64;
    eprintln!(
        "full bundle vs reference: {differing}/{} bytes differ, mean abs {mean_abs:.2}",
        reference.len(),
    );
    assert!(
        mean_abs <= 12.0,
        "mean abs difference {mean_abs:.2} exceeds the device-noise envelope; \
         the engine is producing a different image, not device noise",
    );
}

/// An engine over a fake bridge with a ready unified KV cache sized for the
/// config and model (the cache is neither sized nor allocated by `initialize`).
fn engine_with(
    config: engine_core::Config,
    model: engine_core::ModelParams,
    rt: Box<dyn engine_core::RuntimeBridge>,
) -> engine_driver::Engine {
    let kv = std::sync::Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        &config, &model, 64,
    ));
    engine_driver::Engine::with_components(config, model, rt, kv)
}
