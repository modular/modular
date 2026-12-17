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
    HostTierConfig, SamplerConfig,
    disagg::DisaggConfig,
    pipeline_artifact::{ARTIFACT_FILE, EngineConfig, KVCacheLayout},
};
use engine_driver::artifact::{KvTier, MixedVerify, Settings};
use engine_kv::UnifiedKvCache;
use engine_sched::{Clock, DefaultSchedulingConfig, Scheduler};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    model::{SpecSim, StepTime},
    replay::{Arrivals, ThinkTime},
    trace::seconds_to_ns,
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
    /// `--no-enable-in-flight-batching`: data-parallel steps do not mix
    /// prefill into decode by default.
    pub no_enable_in_flight_batching: bool,
    /// `--host-offload-max-gb`: the host tier's GiB, over every replica;
    /// `None` serves no tier. Its transfers are priced by
    /// `step_time.host_tier`.
    pub host_offload_max_gb: Option<f64>,
    /// `--disk-offload-max-gb`: the disk level's GiB under the host tier;
    /// `None` is twice a device's page pool, as engine-cli's default, and 0
    /// turns the level off.
    pub disk_offload_max_gb: Option<f64>,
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
}

impl Load {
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
        Ok(config)
    }

    /// Refuses a configuration the simulation cannot run.
    pub fn validate(&self) -> Result<(), String> {
        let load = &self.load;
        match (load.concurrency, load.rate) {
            (Some(n), None) if n > 0 => {}
            (None, Some(rate)) if rate.is_finite() && rate > 0.0 => {}
            _ => return Err("load: set a positive `concurrency` or a positive `rate`".into()),
        }
        let time = |name: &str, value: f64| {
            (value.is_finite() && value >= 0.0)
                .then_some(())
                .ok_or(format!("load.{name}: {value} is not a non-negative time"))
        };
        time("ramp_s", load.ramp_s)?;
        time("warmup_s", load.warmup_s)?;
        if let Some(think) = &load.think_time {
            think.validate()?;
        }
        if let Some(spec) = &self.spec {
            spec.validate()?;
        }
        if let Some(duration) = load.duration_s {
            time("duration_s", duration)?;
            if duration <= load.warmup_s {
                return Err("load: `duration_s` must be past `warmup_s`".into());
            }
        }
        if !(self.kv_pool_gib.is_finite() && self.kv_pool_gib > 0.0) {
            return Err(format!(
                "kv_pool_gib: {} is not a pool size",
                self.kv_pool_gib
            ));
        }
        for (name, cost) in [
            ("decode", self.step_time.decode),
            ("prefill", self.step_time.prefill),
        ] {
            if !cost.takes_time() {
                return Err(format!(
                    "step_time.{name}: a step must take time, and no coefficient may be negative"
                ));
            }
        }
        self.step_time.peer_copy.validate("step_time.peer_copy")?;
        self.step_time.host_tier.validate("step_time.host_tier")?;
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
        if engine_config.speculative.is_some() {
            return Err(format!(
                "artifact {shown}: speculative decoding is not simulated yet; patch \
                 `engine_config.speculative` to null"
            ));
        }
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
            dp_in_flight_batching: !engine.no_enable_in_flight_batching,
            keep_weight_pages: false,
            images: None,
            kv_tier: self.host_tier().map(KvTier::Host),
            capture_decode: false,
            per_input_staging: false,
            overlap: false,
            mixed_verify: MixedVerify::Off,
            verify_widths: None,
            cost_context_length: None,
            synthetic_acceptance_length: None,
            hisparse_host_bytes: None,
            disagg: DisaggConfig::default(),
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
}
