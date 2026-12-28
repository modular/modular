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
//! A run's configuration, and the scheduler it describes.
//!
//! The deployment comes from a pipeline artifact, as an engine booted with
//! `--model <dir>.m` takes it: the devices and their data parallelism, the
//! batch size, the prefill budget and the KV pool's layout. The scheduling
//! flags come from the configuration, and the scheduler is the one the
//! artifact boot builds (`engine_driver::artifact::simulated_scheduler`).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use engine_core::{
    HostTierConfig, SamplerConfig, WatermarkConfig,
    disagg::DisaggConfig,
    pipeline_artifact::{ARTIFACT_FILE, EngineConfig, KVCacheLayout},
};
use engine_driver::artifact::{KvTier, Settings};
use engine_kv::UnifiedKvCache;
use engine_sched::{Clock, DefaultSchedulingConfig, Scheduler};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    model::{SpecSim, StepTime, to_f64},
    replay::{Arrivals, ThinkTime},
    trace::{Session, seconds_to_ns},
};

const GIB: f64 = 1_073_741_824.0;

/// Token ids a sampler may emit when the artifact records no tokenizer. The
/// simulator's output tokens stay far below it.
const DEFAULT_SAMPLEABLE_VOCAB: usize = 262_144;

/// The policy fields the artifact boot sets from the artifact's prefill
/// budget, whatever the configuration says.
const ARTIFACT_POLICY_FIELDS: &[&str] = &["prefill_token_budget", "ring_prefill_width"];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    /// A pipeline artifact: its `.m` directory, or its `artifact.json`. Only
    /// the `engine_config`, `kv_cache` and `tokenizer` sections are read. A
    /// relative path is resolved against the configuration's directory.
    pub(crate) artifact: PathBuf,
    /// A JSON merge patch (RFC 7396) applied to the artifact's sections
    /// before they are read, such as `{"engine_config": {"parallel": {"dp": 4}}}`.
    #[serde(default)]
    pub(crate) artifact_patch: Option<Value>,
    /// Each device's KV pool in GiB: `pool_gib` of the engine's
    /// "unified KV pool sized" boot line.
    pub(crate) kv_pool_gib: f64,
    #[serde(default)]
    pub(crate) engine: Engine,
    /// The scheduling policy's flags, as `DefaultSchedulingConfig` names them.
    /// The artifact sets the prefill budget and the per-row chunk cap, so
    /// [`Self::from_value`] refuses them here.
    #[serde(default)]
    pub(crate) policy: DefaultSchedulingConfig,
    pub(crate) step_time: StepTime,
    /// What a speculative-decoding artifact's verify steps accept. An
    /// artifact that records `speculative` needs it; nothing else may set it.
    #[serde(default)]
    pub(crate) speculative: Option<Speculative>,
    /// A speculative decoder the simulator prices and commits for; the
    /// scheduler itself runs plain decode.
    #[serde(default)]
    pub(crate) spec: Option<SpecSim>,
    pub(crate) load: Load,
    #[serde(default)]
    pub(crate) sla: Option<Sla>,
    /// Seeds open-loop arrivals.
    #[serde(default)]
    pub(crate) seed: u64,
    /// The physical GPUs the deployment runs on, which per-GPU throughput
    /// divides by; left out, the artifact's devices. A synthetic artifact
    /// that models several GPUs as one device sets it.
    #[serde(default)]
    pub(crate) gpus: Option<usize>,
    /// Free text, such as where the step-time coefficients were fitted.
    #[serde(default, rename = "notes")]
    _notes: Option<String>,
}

/// The engine flags the scheduler reads besides the policy's, as
/// `engine_driver::artifact::Settings` names them. The defaults are engine-cli's
/// when the flag is not passed; engine-cli's
/// `the_simulators_default_policy_is_the_artifact_boots` keeps them in step.
#[derive(Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)] // one field per engine flag
pub struct Engine {
    /// `--no-enable-prefix-caching` turns it off; on unless the artifact
    /// records it off.
    pub enable_prefix_caching: bool,
    /// `--max-queue-size`; 0 is unbounded.
    pub max_queue_size: usize,
    /// `--dp-prefill-max-hold-us`: the data-parallel prefill hold's ceiling,
    /// `0`, the default, off.
    pub dp_prefill_max_hold_us: u64,
    /// `--dp-prefill-balance-threshold`: the replicas' mean prompt
    /// tokens, as a share of the busiest replica's, at which a held prefill
    /// runs; `None` is the boot's default.
    pub dp_prefill_balance_threshold: Option<f64>,
    /// `--enable-dp-cross-replica-prefix-copy`: a prefix page a peer replica
    /// holds is copied to the admitting replica instead of recomputed, priced
    /// by `step_time.peer_copy`.
    pub enable_dp_cross_replica_prefix_copy: bool,
    /// `--no-enable-in-flight-batching`: turns `policy.enable_in_flight_batching`
    /// off (in-flight batching is already off by default on every boot).
    pub no_enable_in_flight_batching: bool,
    /// `--host-offload-max-gb`: the host tier's GiB, over every replica;
    /// `None` serves no tier. Its transfers are priced by
    /// `step_time.host_tier`.
    pub host_offload_max_gb: Option<f64>,
    /// `--disk-offload-max-gb`: the disk level's GiB under the host tier;
    /// `None` is twice a device's page pool, as engine-cli's default, and 0
    /// turns the level off.
    pub disk_offload_max_gb: Option<f64>,
    /// Overlap scheduling: engine-driver's loop builds each step while the one ahead
    /// of it is in flight, and retires that one after; the scheduler decides
    /// what an in-flight step lets into the next. Off by default, unlike
    /// engine-cli, so a run models the synchronous loop unless it asks. The
    /// simulator serves no mixed verify, so a speculative artifact refuses
    /// `policy.enable_in_flight_batching` regardless of overlap.
    pub overlap: bool,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            enable_prefix_caching: true,
            max_queue_size: 0,
            dp_prefill_max_hold_us: 0,
            dp_prefill_balance_threshold: None,
            enable_dp_cross_replica_prefix_copy: false,
            no_enable_in_flight_batching: false,
            host_offload_max_gb: None,
            disk_offload_max_gb: None,
            overlap: false,
        }
    }
}

/// How sessions arrive: `concurrency` keeps that many in flight, starting the
/// next when one ends; `rate` starts them at Poisson arrivals a second.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Load {
    #[serde(default)]
    pub(crate) concurrency: Option<usize>,
    #[serde(default)]
    pub(crate) rate: Option<f64>,
    /// Seconds the first `concurrency` sessions spread their starts over.
    #[serde(default)]
    pub(crate) ramp_s: f64,
    /// Nothing is sent from this time on; left out, the whole trace runs.
    #[serde(default)]
    pub(crate) duration_s: Option<f64>,
    /// Requests sent before this time are left out of the report.
    #[serde(default)]
    pub(crate) warmup_s: f64,
    /// How long a session waits after a reply before sending the turn that
    /// follows it, drawn per turn; left out, each turn waits its trace
    /// `delay`.
    #[serde(default)]
    pub(crate) think_time: Option<ThinkTime>,
    /// The benchmark client's window: it opens when the trace's warm-up
    /// ends and closes `duration_s` later. What is in flight then is
    /// cancelled and counts nowhere.
    #[serde(default)]
    pub(crate) deadline_cancels: bool,
    /// A sweep: each level replays its own trace at its concurrency, one
    /// after the other in one simulation, under the deadline above. Before
    /// each, the prefix caches are reset, the host tier's too, as the
    /// benchmark's `/reset_prefix_cache` does on a complete engine.
    #[serde(default)]
    pub(crate) levels: Vec<Level>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Level {
    pub(crate) concurrency: usize,
    pub(crate) duration_s: f64,
    /// Relative to the configuration's directory.
    pub(crate) trace: PathBuf,
}

impl Load {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if let Some(think) = &self.think_time {
            think.validate()?;
        }
        if !self.levels.is_empty() {
            if self.concurrency.is_some() || self.rate.is_some() || self.duration_s.is_some() {
                return Err(
                    "load.levels sets each level's concurrency and duration; leave out \
                     `concurrency`, `rate` and `duration_s`"
                        .into(),
                );
            }
            for level in &self.levels {
                if level.concurrency == 0
                    || !(level.duration_s.is_finite() && level.duration_s > 0.0)
                {
                    return Err("load.levels: a positive `concurrency` and `duration_s`".into());
                }
            }
            return Ok(());
        }
        match (self.concurrency, self.rate) {
            (Some(n), None) if n > 0 => {}
            (None, Some(rate)) if rate.is_finite() && rate > 0.0 => {}
            _ => return Err("load: set a positive `concurrency` or a positive `rate`".into()),
        }
        let time = |name: &str, value: f64| {
            (value.is_finite() && value >= 0.0)
                .then_some(())
                .ok_or(format!("load.{name}: {value} is not a non-negative time"))
        };
        time("ramp_s", self.ramp_s)?;
        time("warmup_s", self.warmup_s)?;
        if let Some(duration) = self.duration_s {
            time("duration_s", duration)?;
            if duration <= self.warmup_s {
                return Err("load: `duration_s` must be past `warmup_s`".into());
            }
        }
        if self.deadline_cancels && self.duration_s.is_none() {
            return Err("load.deadline_cancels needs `duration_s`".into());
        }
        Ok(())
    }

    /// The traces the run replays: each level's, or the one given.
    pub(crate) fn traces(&self, trace: Option<&Path>) -> Result<Vec<Vec<Session>>, String> {
        match (self.levels.is_empty(), trace) {
            (true, Some(path)) => Ok(vec![crate::trace::load(path)?]),
            (false, None) => (self.levels.iter())
                .map(|level| crate::trace::load(&level.trace))
                .collect(),
            (true, None) => Err("--trace: the trace to replay".into()),
            (false, Some(_)) => Err("--trace: load.levels names each level's trace".into()),
        }
    }

    /// Whether the run follows the benchmark client's window and counting.
    pub(crate) fn benchmark(&self) -> bool {
        self.deadline_cancels || !self.levels.is_empty()
    }

    /// The levels a run replays: the configured ones, or the one load.
    pub(crate) fn plan(&self) -> Vec<(Arrivals, Option<u64>)> {
        if self.levels.is_empty() {
            return vec![(self.arrivals(), self.duration_s.map(seconds_to_ns))];
        }
        (self.levels.iter())
            .map(|level| {
                let arrivals = Arrivals::Closed {
                    sessions: level.concurrency,
                    ramp_ns: 0,
                };
                (arrivals, Some(seconds_to_ns(level.duration_s)))
            })
            .collect()
    }

    /// How sessions arrive. [`RunConfig::validate`] has checked that one of
    /// the two loads is set.
    pub(crate) fn arrivals(&self) -> Arrivals {
        match (self.concurrency, self.rate) {
            (Some(sessions), _) => Arrivals::Closed {
                sessions,
                ramp_ns: seconds_to_ns(self.ramp_s),
            },
            (None, rate) => Arrivals::Open {
                rate: rate.unwrap_or(f64::MIN_POSITIVE),
            },
        }
    }
}

/// The acceptance a speculative-decoding run's verify steps draw from: one
/// of `acceptance`, measured, or `tokens_per_verify_row`, assumed; or
/// `positions`, one of either per span of a request's verify steps.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Speculative {
    /// One share a draft position, from the first: the share of verify rows
    /// that accepted that position (and so every one before it), as the
    /// engine's per-position acceptance rates count them. A random-weight
    /// model accepts nothing, so these come from a run of the real model.
    #[serde(default)]
    pub(crate) acceptance: Option<Vec<f64>>,
    /// The mean tokens a verify row yields, its accepted drafts and the one
    /// token every verify row produces, assumed when no run of the real model
    /// exists. Turned into shares by [`geometric_shares`].
    #[serde(default)]
    pub(crate) tokens_per_verify_row: Option<f64>,
    /// Acceptance by a verify step's position in its request, earliest
    /// span first: the request's `i`-th verify step (from 0) takes the first
    /// span whose `before_step` exceeds `i`, and the last span leaves the
    /// bound out to take the rest.
    #[serde(default)]
    pub(crate) positions: Vec<Speculative>,
    /// The verify step a span ends before.
    #[serde(default)]
    pub(crate) before_step: Option<usize>,
}

/// Per span of verify steps, the step it ends before (none for the last)
/// and the shares its rows draw from.
pub(crate) type Positions = Vec<(Option<usize>, Vec<f64>)>;

const ONE_SOURCE: &str = "set exactly one of `speculative.acceptance`, the measured \
                          share of verify rows accepting each draft position, and \
                          `speculative.tokens_per_verify_row`, an assumed mean of tokens a verify \
                          row yields";

impl Speculative {
    fn validate(&self) -> Result<(), String> {
        for span in &self.positions {
            span.validate()?;
        }
        let Some(shares) = &self.acceptance else {
            return Ok(());
        };
        if shares.is_empty() || !shares.iter().all(|s| (0.0..=1.0).contains(s)) {
            return Err("speculative.acceptance: one share in [0, 1] a draft position".into());
        }
        if shares.windows(2).any(|w| w[1] > w[0]) {
            return Err(
                "speculative.acceptance: a position is accepted only after the one before it, \
                 so the shares cannot rise"
                    .into(),
            );
        }
        Ok(())
    }

    /// The spans verify rows draw from, one without a bound when no
    /// positions are set. Refuses acceptance that does not match the
    /// artifact's speculation: set without it, missing with it, not one share
    /// a draft, or a mean outside 1 to K + 1 tokens; and spans out of order,
    /// without a last unbounded one, or beside a top-level source.
    pub(crate) fn check(
        speculative: Option<&Self>,
        deployment: &Deployment,
    ) -> Result<Option<Positions>, String> {
        let k =
            (deployment.engine_config.speculative.as_ref()).map(|spec| spec.num_speculative_tokens);
        match (speculative, k) {
            (None, None) => Ok(None),
            (Some(_), None) => {
                Err("speculative: the artifact records no speculative decoding".into())
            }
            (None, Some(k)) => Err(format!(
                "the artifact verifies {k} drafts a step (`engine_config.speculative`); \
                 {ONE_SOURCE}, or patch `engine_config.speculative` to null"
            )),
            (Some(s), Some(k)) if s.positions.is_empty() && s.before_step.is_none() => {
                Ok(Some(vec![(None, s.shares(k)?)]))
            }
            (Some(s), Some(k)) => {
                const SPANS: &str = "speculative.positions: rising `before_step` on every \
                                     span but the last, and no source beside the spans";
                let Some((last, bounded)) = s.positions.split_last() else {
                    return Err(SPANS.into());
                };
                let bounds: Option<Vec<usize>> =
                    bounded.iter().map(|span| span.before_step).collect();
                let nested = (s.positions.iter()).any(|span| !span.positions.is_empty());
                let beside = s.acceptance.is_some()
                    || s.tokens_per_verify_row.is_some()
                    || s.before_step.is_some();
                if nested
                    || beside
                    || last.before_step.is_some()
                    || !bounds.is_some_and(|b| b.windows(2).all(|w| w[0] < w[1]))
                {
                    return Err(SPANS.into());
                }
                (s.positions.iter())
                    .map(|span| Ok((span.before_step, span.shares(k)?)))
                    .collect::<Result<_, String>>()
                    .map(Some)
            }
        }
    }

    /// The shares of this source for verify rows of `k` drafts.
    fn shares(&self, k: usize) -> Result<Vec<f64>, String> {
        match (&self.acceptance, self.tokens_per_verify_row) {
            (Some(shares), None) if shares.len() != k => Err(format!(
                "speculative.acceptance: {} shares for an artifact that verifies {k} drafts",
                shares.len()
            )),
            (Some(shares), None) => Ok(shares.clone()),
            (None, Some(mean)) if (1.0..=to_f64(k) + 1.0).contains(&mean) => {
                Ok(geometric_shares(mean, k))
            }
            (None, Some(mean)) => Err(format!(
                "speculative.tokens_per_verify_row: {mean} is outside 1 to {}, the tokens a \
                 verify row of {k} drafts can yield",
                k + 1
            )),
            _ => Err(format!("speculative: {ONE_SOURCE}")),
        }
    }
}

/// `k` shares for verify rows that yield `tokens_per_row` tokens on average,
/// assuming each draft is accepted with one probability `p` once the one
/// before it was: position `j` has share `p^j`, and `p` solves
/// `sum_{j=1..k} p^j = tokens_per_row - 1`.
fn geometric_shares(tokens_per_row: f64, k: usize) -> Vec<f64> {
    let powers = |p: f64| std::iter::successors(Some(p), move |q| Some(q * p)).take(k);
    let drafts = tokens_per_row - 1.0;
    let (mut lo, mut hi) = (0.0, 1.0);
    // The sum rises with p, so bisection converges; 64 halvings reach f64's
    // precision.
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if powers(mid).sum::<f64>() < drafts {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // `lo` stays below 1 at the top end, where every draft is accepted.
    let p = if drafts >= to_f64(k) { 1.0 } else { lo };
    powers(p).collect()
}

/// What a request must meet to count toward the report's attainment.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Sla {
    #[serde(default)]
    pub(crate) ttft_s: Option<f64>,
    #[serde(default)]
    pub(crate) tpot_ms: Option<f64>,
}

/// The artifact sections a run reads.
#[derive(Debug)]
pub(crate) struct Deployment {
    pub(crate) engine_config: EngineConfig,
    pub(crate) kv_cache: KVCacheLayout,
    pub(crate) sampleable_vocab: usize,
}

impl Deployment {
    /// Devices the engine spans.
    pub(crate) fn devices(&self) -> usize {
        self.engine_config.devices.len()
    }

    /// Attention replicas the devices form.
    pub(crate) fn replicas(&self) -> usize {
        self.engine_config.replicas()
    }
}

impl RunConfig {
    /// Parses a configuration, resolving its artifact path against `dir`. A
    /// policy flag left out takes the value engine-cli gives it when the flag
    /// is not passed.
    pub fn from_value(mut value: Value, dir: &Path) -> Result<Self, String> {
        if let Some(map) = value.as_object_mut() {
            let policy = map
                .entry("policy")
                .or_insert_with(|| Value::Object(serde_json::Map::new()));
            if let Some(flag) = (ARTIFACT_POLICY_FIELDS.iter()).find(|f| policy.get(**f).is_some())
            {
                return Err(format!(
                    "policy.{flag}: the artifact sets it; patch \
                     `artifact_patch.engine_config.prefill_token_budget` instead"
                ));
            }
        }
        let mut config: Self = serde_json::from_value(value).map_err(|e| e.to_string())?;
        if config.artifact.is_relative() {
            config.artifact = dir.join(&config.artifact);
        }
        for level in &mut config.load.levels {
            level.trace = dir.join(&level.trace);
        }
        Ok(config)
    }

    /// The traces the run replays: each level's, or the one given.
    pub fn traces(&self, trace: Option<&Path>) -> Result<Vec<Vec<Session>>, String> {
        self.load.traces(trace)
    }

    /// Refuses a configuration the simulation cannot run.
    pub fn validate(&self) -> Result<(), String> {
        let load = &self.load;
        load.validate()?;
        if !(self.kv_pool_gib.is_finite() && self.kv_pool_gib > 0.0) {
            return Err(format!(
                "kv_pool_gib: {} is not a pool size",
                self.kv_pool_gib
            ));
        }
        self.step_time.validate()?;
        if let Some(speculative) = &self.speculative {
            speculative.validate()?;
        }
        if let Some(spec) = &self.spec {
            spec.validate()?;
        }
        let gib = |name: &str, value: Option<f64>| match value {
            Some(v) if !(v.is_finite() && v >= 0.0) => {
                Err(format!("engine.{name}: {v} is not a size in GiB"))
            }
            _ => Ok(()),
        };
        gib("host_offload_max_gb", self.engine.host_offload_max_gb)?;
        gib("disk_offload_max_gb", self.engine.disk_offload_max_gb)?;
        if self.engine.host_offload_max_gb.is_none() && self.engine.disk_offload_max_gb.is_some() {
            return Err("engine.disk_offload_max_gb belongs to the host tier: set \
                        engine.host_offload_max_gb to serve one"
                .into());
        }
        Ok(())
    }

    /// The artifact's sections, patched.
    pub(crate) fn deployment(&self) -> Result<Deployment, String> {
        let path = if self.artifact.is_dir() {
            self.artifact.join(ARTIFACT_FILE)
        } else {
            self.artifact.clone()
        };
        let shown = path.display();
        let text = std::fs::read_to_string(&path).map_err(|e| format!("artifact {shown}: {e}"))?;
        let mut sections: Value =
            serde_json::from_str(&text).map_err(|e| format!("artifact {shown}: {e}"))?;
        if let Some(patch) = &self.artifact_patch {
            merge_patch(&mut sections, patch);
        }
        let mut section = |name: &str| {
            sections
                .get_mut(name)
                .map(Value::take)
                .ok_or(format!("artifact {shown}: no `{name}` section"))
        };
        let engine_config: EngineConfig = serde_json::from_value(section("engine_config")?)
            .map_err(|e| format!("artifact {shown}: engine_config: {e}"))?;
        engine_config
            .validate()
            .map_err(|e| format!("artifact {shown}: engine_config: {e}"))?;
        let kv_cache: KVCacheLayout = serde_json::from_value(section("kv_cache")?)
            .map_err(|e| format!("artifact {shown}: kv_cache: {e}"))?;
        let sampleable_vocab = (section("tokenizer").ok())
            .and_then(|t| t.get("sampleable_vocab_size").and_then(Value::as_u64))
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(DEFAULT_SAMPLEABLE_VOCAB);
        Ok(Deployment {
            engine_config,
            kv_cache,
            sampleable_vocab,
        })
    }

    /// The scheduler the artifact boot builds for this deployment and these
    /// flags, deciding on `clock`, and the pool it runs over.
    pub(crate) fn scheduler(
        &self,
        deployment: &Deployment,
        clock: Arc<dyn Clock>,
    ) -> Result<(Scheduler, Arc<UnifiedKvCache>), String> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // validated positive
        let pool_bytes = (self.kv_pool_gib * GIB) as u64;
        let (sched, cache) = engine_driver::artifact::simulated_scheduler(
            &deployment.engine_config,
            &deployment.kv_cache,
            &self.settings(),
            pool_bytes,
            deployment.sampleable_vocab,
            clock,
        )?;
        Ok((sched, cache))
    }

    /// The host tier these flags ask for, as the artifact boot reads them.
    pub(crate) fn host_tier(&self) -> Option<HostTierConfig> {
        let engine = &self.engine;
        engine.host_offload_max_gb.map(|gb| HostTierConfig {
            host_bytes: gib_bytes(gb),
            disk_max_bytes: engine.disk_offload_max_gb.map(gib_bytes),
            ..HostTierConfig::default()
        })
    }

    /// The engine settings these flags make. What the scheduler does not read
    /// keeps the value an engine-cli boot with no such flag gets.
    fn settings(&self) -> Settings {
        let engine = &self.engine;
        let enable_in_flight_batching =
            self.policy.enable_in_flight_batching && !engine.no_enable_in_flight_batching;
        Settings {
            weights_path: String::new(),
            draft_weights_path: None,
            model_id: String::new(),
            device_memory_utilization: 0.9,
            fallback_eager_peak_bytes: None,
            device_resident_bytes: None,
            enable_prefix_caching: engine.enable_prefix_caching,
            sampler: SamplerConfig::default(),
            max_queue_size: engine.max_queue_size,
            ep_idle_step: false,
            dp_prefill_max_hold_us: engine.dp_prefill_max_hold_us,
            dp_prefill_balance_threshold: engine
                .dp_prefill_balance_threshold
                .unwrap_or(engine_core::config::DEFAULT_DP_PREFILL_BALANCE_THRESHOLD),
            enable_dp_cross_replica_prefix_copy: engine.enable_dp_cross_replica_prefix_copy,
            grammar_park_timeout_secs: 0,
            grammar_cache_max_bytes: 0,
            decode_stall_timeout_secs: 0,
            scheduling: self.policy,
            enable_in_flight_batching,
            keep_weight_pages: false,
            images: None,
            kv_tier: self.host_tier().map(KvTier::Host),
            capture_decode: false,
            // The boot refuses what overlap cannot serve.
            overlap: engine.overlap,
            mixed_verify_width: None,
            verify_widths: None,
            cost_context_length: None,
            synthetic_acceptance_length: None,
            hisparse_host_bytes: None,
            disagg: DisaggConfig::default(),
            watermark: WatermarkConfig::default(),
        }
    }
}

/// `gb` GiB in bytes, as engine-cli reads its offload flags.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // validated non-negative
fn gib_bytes(gb: f64) -> usize {
    (gb * GIB).round() as usize
}

/// The policy a run with no policy flags set schedules under: what engine-cli
/// resolves from a command line that passes none.
#[must_use]
pub fn default_policy() -> DefaultSchedulingConfig {
    DefaultSchedulingConfig::default()
}

/// Applies an RFC 7396 merge patch: an object merges key by key, a null
/// removes the key, anything else replaces.
pub fn merge_patch(target: &mut Value, patch: &Value) {
    let Value::Object(patch) = patch else {
        *target = patch.clone();
        return;
    };
    if !target.is_object() {
        *target = Value::Object(serde_json::Map::new());
    }
    let map = target.as_object_mut().expect("made an object above");
    for (key, value) in patch {
        if value.is_null() {
            map.remove(key);
        } else {
            merge_patch(map.entry(key).or_insert(Value::Null), value);
        }
    }
}

/// The KV pool the planner laid out on each device. The engine logs the same
/// at boot as "unified KV pool geometry", and a run under KV pressure follows
/// the engine only when the two agree.
#[derive(Debug)]
pub(crate) struct Pool {
    pub(crate) huge_pages: u32,
    pub(crate) huge_page_bytes: u64,
    /// Little pages a huge page holds, by leaf.
    pub(crate) leaves: Vec<(String, u32)>,
}

impl Pool {
    pub(crate) fn of(cache: &UnifiedKvCache) -> Self {
        let plan = cache.plan();
        Self {
            huge_pages: plan.huge_pages,
            huge_page_bytes: plan.layout.as_ref().map_or(0, |layout| layout.huge_bytes),
            leaves: (plan.leaves.iter())
                .map(|leaf| (leaf.name.to_owned(), leaf.ratio))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_policy_prefill_budget_is_refused() {
        for flag in ARTIFACT_POLICY_FIELDS {
            let mut config = json!({
                "artifact": "a.m",
                "kv_pool_gib": 1.0,
                "policy": {},
                "step_time": {},
                "load": {"concurrency": 1},
            });
            config["policy"][*flag] = json!(4096);
            let err = RunConfig::from_value(config, Path::new("/")).expect_err("refused");
            assert!(err.starts_with(&format!("policy.{flag}:")), "{err}");
        }
    }

    #[test]
    fn a_merge_patch_merges_objects_and_drops_nulls() {
        let mut target = json!({"a": {"b": 1, "c": 2}, "d": 3});
        merge_patch(&mut target, &json!({"a": {"b": 5, "c": null}, "e": [1]}));
        assert_eq!(target, json!({"a": {"b": 5}, "d": 3, "e": [1]}));
    }

    /// An assumed mean becomes shares that fall with the position and
    /// accept `mean - 1` drafts a row on average.
    #[test]
    fn an_assumed_mean_becomes_falling_shares_with_that_mean() {
        for (mean, k) in [(4.03, 5), (1.5, 3), (2.0, 1), (7.9, 7)] {
            let shares = geometric_shares(mean, k);
            assert_eq!(shares.len(), k);
            assert!(shares.windows(2).all(|w| w[1] <= w[0]), "{shares:?}");
            let drafts: f64 = shares.iter().sum();
            assert!((drafts - (mean - 1.0)).abs() < 1e-9, "{mean}: {drafts}");
        }
    }

    /// One token a row accepts no draft; K + 1 accepts every one.
    #[test]
    fn an_assumed_mean_at_either_end_accepts_none_or_all() {
        assert_eq!(geometric_shares(1.0, 5), [0.0; 5]);
        assert_eq!(geometric_shares(6.0, 5), [1.0; 5]);
    }
}
