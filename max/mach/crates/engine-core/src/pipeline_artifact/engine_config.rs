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
//! The `engine_config` section: the settings the graphs were exported for.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::{CompiledGraph, GraphRole, Layout, PipelineArtifact};
use crate::config::{SpecAcceptanceMode, longest_synthetic_acceptance_length};

/// The settings the graphs were exported for: the `engine_config` section,
/// which MAX copies from the pipeline's resolved configuration
/// (`max/python/max/_artifact/engine_config.py`). The engine runs with these.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// The most requests in one batch, per data-parallel replica.
    pub max_batch_size: usize,
    /// The most tokens one request holds, prompt and generated together.
    pub max_length: usize,
    /// The compiled input-token capacity of one step, per data-parallel
    /// replica.
    pub max_batch_input_tokens: usize,
    /// The prefill tokens the scheduler puts in one step, per data-parallel
    /// replica: at most [`Self::max_batch_input_tokens`], which also holds
    /// the draft rows that join a verify step after scheduling. `None`
    /// takes the compiled input capacity ([`Self::prefill_tokens`]).
    pub prefill_token_budget: Option<usize>,
    /// The most context tokens one batch holds, per data-parallel replica;
    /// `None` for no cap.
    pub max_batch_total_tokens: Option<usize>,
    /// The devices the graphs run on, replica-major: replica `r`'s tensor
    /// parallel group is `devices[r * tp .. (r + 1) * tp]`.
    pub devices: Vec<DeviceSpec>,
    /// How the devices split the model.
    pub parallel: ParallelConfig,
    /// What MAX captures into device graphs, when it captures at all
    /// ([`Self::captures`]).
    pub capture: CaptureConfig,
    pub sampling: EngineSamplingConfig,
    /// `None` for a pipeline that doesn't decode speculatively.
    pub speculative: Option<EngineSpeculativeConfig>,
    /// When a prefill step takes the graphs' prefill context parallel path;
    /// `None` for graphs without one. Present exactly when
    /// [`ParallelConfig::pcp`] is above 1.
    #[serde(default)]
    pub prefill_context_parallel: Option<PrefillContextParallel>,
    /// Whether the engine may serve prefix caching. `max export` now always
    /// records `true`; an older artifact may record `false`, and an engine
    /// then serves without it whatever its flags ask.
    pub prefix_caching: bool,
    /// The steps the graphs run; `None` for graphs that run any step within
    /// the batch limits.
    #[serde(default)]
    pub step_limits: Option<StepLimits>,
    /// Each stage's decoder layer count, in stage order, for an artifact of
    /// a decoder cut into pipeline stages; `None` for an artifact of the
    /// whole decoder.
    #[serde(default)]
    pub pipeline_partition: Option<Vec<usize>>,
    /// The text watermark the graphs apply; `None` for graphs without one.
    /// An engine serving the artifact runs the profile it names.
    #[serde(default)]
    pub watermark: Option<EngineWatermarkConfig>,
}

/// The `engine_config.watermark` record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineWatermarkConfig {
    pub profile: crate::watermark::WatermarkProfileId,
}

/// One stage of a pipeline artifact's decoder: its position, and the
/// contiguous decoder layers it holds. Every stage after the first takes
/// what the stage before it hands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineStage {
    /// The stage's position in the pipeline, from zero.
    pub index: usize,
    pub num_stages: usize,
    /// The first decoder layer the stage holds.
    pub layer_start: usize,
    /// One past the last decoder layer the stage holds.
    pub layer_end: usize,
}

impl PipelineStage {
    /// Whether the stage takes the model's tokens rather than a cut's.
    #[must_use]
    pub fn is_first(&self) -> bool {
        self.index == 0
    }

    /// Whether the stage returns the model's outputs rather than a cut's.
    #[must_use]
    pub fn is_last(&self) -> bool {
        self.index + 1 == self.num_stages
    }
}

/// The steps a graph that pads to static shapes runs. A step runs when it
/// has one row of 1 to `one_row_tokens` tokens, or when its rows all have
/// the same `n` tokens and it has at most `rows_by_row_tokens[n]` rows.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepLimits {
    /// The most tokens of a one-row step; 0 when no one-row step runs.
    pub one_row_tokens: usize,
    /// The most rows of a step with the key's tokens in every row.
    pub rows_by_row_tokens: BTreeMap<usize, usize>,
    /// The most rows of any step the graph runs, per data-parallel replica.
    pub max_batch_size: usize,
    /// The most tokens of any step the graph runs, per data-parallel replica.
    pub max_batch_input_tokens: usize,
}

impl StepLimits {
    /// The most tokens one prompt row takes in a step: a one-row step's
    /// bound, or one token when only one-token rows run. `None` when no step
    /// holds a prompt chunk of every length up to some bound.
    #[must_use]
    pub fn prompt_chunk(&self) -> Option<usize> {
        if self.one_row_tokens > 0 {
            Some(self.one_row_tokens)
        } else {
            (self.rows_by_row_tokens.get(&1).copied().unwrap_or(0) > 0).then_some(1)
        }
    }

    /// Why the limits do not describe the steps the engine schedules, if
    /// they do not.
    ///
    /// # Errors
    /// Rows of a multi-row step wider than one token, no step, or batch caps
    /// other than the rows and tokens of the largest step.
    pub fn validate(&self) -> Result<(), String> {
        // A decode row feeds one token. A verify row feeds one token too,
        // and its drafts through their own input.
        if self.rows_by_row_tokens.keys().any(|&n| n != 1) {
            return Err(format!(
                "step_limits rows_by_row_tokens {:?} must hold only one-token rows",
                self.rows_by_row_tokens
            ));
        }
        let rows = (self.rows_by_row_tokens.get(&1).copied().unwrap_or(0))
            .max(usize::from(self.one_row_tokens > 0));
        if rows == 0 {
            return Err("step_limits holds no step".into());
        }
        let tokens = rows.max(self.one_row_tokens);
        if (self.max_batch_size, self.max_batch_input_tokens) != (rows, tokens) {
            return Err(format!(
                "step_limits max_batch_size {} and max_batch_input_tokens {} must be the \
                 {rows} rows and {tokens} tokens of the largest step it holds",
                self.max_batch_size, self.max_batch_input_tokens
            ));
        }
        Ok(())
    }
}

/// How the devices split the model, as MAX's parallel config defines each
/// degree. Nothing is inferred from the device count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParallelConfig {
    /// Data-parallel attention replicas, each with its own KV pool.
    pub dp: usize,
    /// Devices one replica shards its heads across.
    pub tp: usize,
    /// Devices the experts are split across; 1 without expert parallelism.
    pub ep: usize,
    /// Decode context parallel ranks inside a tensor-parallel group, which
    /// split a full-attention cache's token positions; 1 without.
    pub dcp: usize,
    /// Prefill context parallel ranks inside a tensor-parallel group: 1
    /// without, or [`Self::dcp`], whose ranks a PCP step splits its rows over.
    pub pcp: usize,
    /// Consecutive positions one DCP rank owns before the next rank's turn.
    pub dcp_interleave: usize,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            dp: 1,
            tp: 1,
            ep: 1,
            dcp: 1,
            pcp: 1,
            dcp_interleave: 1,
        }
    }
}

impl ParallelConfig {
    /// Why the degrees do not carve `devices` devices, if they do not.
    #[must_use]
    pub fn mismatch(&self, devices: usize) -> Option<String> {
        let Self {
            dp,
            tp,
            ep,
            dcp,
            pcp,
            dcp_interleave,
        } = *self;
        if [dp, tp, ep, dcp, pcp, dcp_interleave].contains(&0) {
            return Some(format!("a parallel degree is 0: {self:?}"));
        }
        if dp * tp != devices {
            return Some(format!(
                "dp {dp} x tp {tp} does not cover its {devices} devices"
            ));
        }
        // A node of a cross-node expert-parallel group records the group's
        // degree, a multiple of its own devices.
        if !devices.is_multiple_of(ep) && !ep.is_multiple_of(devices) {
            return Some(format!(
                "ep {ep} does not divide its {devices} devices and is not a multiple of them"
            ));
        }
        if !tp.is_multiple_of(dcp) || !tp.is_multiple_of(pcp) {
            return Some(format!(
                "dcp {dcp} and pcp {pcp} must divide the tensor-parallel group of {tp}"
            ));
        }
        // Prefill context parallelism splits over the decode context ranks.
        if pcp != 1 && pcp != dcp {
            return Some(format!("pcp {pcp} must be 1 or the dcp {dcp}"));
        }
        (dcp == 1 && dcp_interleave != 1)
            .then(|| format!("dcp_interleave {dcp_interleave} without decode context parallelism"))
    }
}

/// What MAX captures into device graphs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureConfig {
    /// The most tokens per replica a captured prefill step holds, at most
    /// the prefill budget; 0 when prefill is not captured.
    pub prefill_max_tokens: usize,
    /// How a replay gets each host input a captured graph reads every
    /// step, keyed `<group kind>.<field>`. A graph that reads a host input
    /// listed under no mode is not captured.
    pub host_inputs: BTreeMap<String, CapturedHostInput>,
}

impl CaptureConfig {
    /// How a replay gets the host input `field` of a `kind` group, if the
    /// export says.
    #[must_use]
    pub fn host_input(&self, kind: &str, field: &str) -> Option<&CapturedHostInput> {
        self.host_inputs.get(&format!("{kind}.{field}"))
    }
}

/// How a replayed device graph gets a host input it reads every step, as
/// the export records it (`HostInputMode` in
/// `max/python/max/_artifact/engine_config.py`). A replay runs no host code,
/// so a host input keeps its captured value unless the graph reads it
/// through a stable buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostInputMode {
    /// Follows from the captured shape (rows, query width, aligned cache
    /// length), so a step staged at its aligned shape writes what capture
    /// recorded.
    Shape,
    /// Copied to the device by the graph from one page-locked buffer the
    /// engine rewrites before every launch and replay.
    Staged,
    /// Staged at [`CapturedHostInput::value`] for every step while capture
    /// is on: a bound that holds for every row.
    Pinned,
}

/// One entry of [`CaptureConfig::host_inputs`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapturedHostInput {
    pub mode: HostInputMode,
    /// The value a [`HostInputMode::Pinned`] input holds for every step;
    /// `None` for any other mode.
    pub value: Option<serde_json::Number>,
}

/// When a step takes prefill context parallelism (PCP), which splits its rows
/// across a decode context parallel group's ranks, as MAX's PCP predicate
/// (`prefill_context_parallel.py`) decides: rows averaging more than
/// `min_rows_per_request` per request, at least `min_step_tokens` of them,
/// and at most `max_batch_context` page-aligned summed context on a replica.
/// Every other step, decode and verify among them, takes the DCP path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefillContextParallel {
    pub min_step_tokens: usize,
    pub min_rows_per_request: usize,
    pub max_batch_context: usize,
}

/// A device as MAX names it: its type and its id on the exporting host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceSpec {
    #[serde(rename = "type")]
    pub device_type: DeviceType,
    /// MAX numbers its one CPU device -1.
    pub id: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceType {
    Cpu,
    Gpu,
}

/// The optional inputs the sampling graphs were built with.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineSamplingConfig {
    /// The graphs take a structured-output bitmask.
    pub needs_bitmask_constraints: bool,
    /// The sampler takes a variable number of logits per request.
    pub enable_variable_logits: bool,
    /// The sampler takes frequency, presence and repetition penalties.
    pub enable_penalties: bool,
    /// The sampler takes MAX's `min_tokens_mask`, which keeps a request's EOS
    /// ids from being sampled before its `min_new_tokens`.
    pub enable_min_tokens: bool,
    /// The sampler graph returns each row's candidate-label log-probabilities
    /// instead of a token, from the logits and the `[rows, labels]` candidate
    /// ids; it takes none of the inputs above.
    pub label_scores: bool,
}

/// How a fused graph's draft proposes tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DraftProposal {
    Argmax,
    /// Adds the draft's probabilities to the graph.
    Sampled,
}

/// How a fused graph's draft proposes: a block of drafts from one forward,
/// or one draft per forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Proposer {
    Block,
    Sequential,
}

/// The speculative-decoding settings a fused graph was built with: the facts
/// the engine serves it by. The method name is logged, and branched on only
/// to refuse a drafter the artifact does not ship.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[allow(clippy::struct_excessive_bools)] // independent verify facts, not a state
#[serde(deny_unknown_fields)]
pub struct EngineSpeculativeConfig {
    /// MAX's method name, such as `mtp`. Logged, and branched on only to
    /// refuse a drafter the artifact does not ship.
    pub speculative_method: String,
    /// Tokens drafted per step.
    pub num_speculative_tokens: usize,
    /// The query rows one draft forward reads per request.
    pub draft_query_len: usize,
    pub proposer: Proposer,
    /// Every number of drafts a decode step may verify, ascending and
    /// distinct; 0 among them when a step can skip its drafter.
    pub verify_widths: Vec<usize>,
    /// The most drafts a mixed prefill and verify step verifies per decode
    /// row, 0 when it verifies none; `None` when a verify step takes no
    /// prefill rows.
    #[serde(default)]
    pub mixed_verify_width: Option<usize>,
    pub draft_proposal: DraftProposal,
    /// How the graph accepts drafts.
    pub acceptance_mode: SpecAcceptanceMode,
    /// With a reasoning parser, the graph takes whether each request is still
    /// thinking.
    pub reasoning_parser: Option<String>,
    /// The verify commits a prefill row that rides a verify step.
    pub verify_takes_prefill_rows: bool,
    /// The verify commits a row longer than one token and its drafts in
    /// every recurrent leaf.
    pub verify_commits_long_rows: bool,
    /// The fused draft head reads each position's successor token, so the
    /// engine replays a prefill row's last cached token before the forward.
    pub successor_replay: bool,
    /// The graph verifies a per-row prefix of the drafts, so each request
    /// also carries its logits slot. Fail-closed: an artifact without the
    /// key serves the full draft count.
    #[serde(default)]
    pub per_row_verify: bool,
    /// The widths an adaptive verify narrows through, strictly ascending
    /// and ending at K, each at least 1 and among `verify_widths`; `None`
    /// when the artifact records no ladder. Fail-closed: an artifact
    /// without the key verifies K at every batch size.
    #[serde(default)]
    pub adaptive_verify_widths: Option<Vec<usize>>,
    /// The decode batch size the adaptive ladder waits for before narrowing
    /// below K; `None` when the artifact records no floor. Fail-closed: an
    /// artifact without the key never narrows.
    #[serde(default)]
    pub adaptive_verify_min_batch_size: Option<usize>,
    /// The drafter's weights live in a checkpoint of their own, outside the
    /// artifact. The export omits the key when it is false.
    #[serde(default)]
    pub drafter_checkpoint: bool,
    /// The mean accepted length of the graph's synthetic verdict, which
    /// accepts drafts on a fixed schedule instead of checking them against
    /// the target; `None` for a graph that verifies for real.
    #[serde(default)]
    pub synthetic_acceptance_length: Option<f64>,
}

impl EngineSpeculativeConfig {
    /// Whether the fused graph samples every row with its own parameters.
    #[must_use]
    pub fn samples_rows(&self) -> bool {
        self.unsampled_reason().is_none()
    }

    /// Why the artifact serves no sampled rows, or `None` when it does.
    #[must_use]
    pub fn unsampled_reason(&self) -> Option<&'static str> {
        match self.acceptance_mode {
            SpecAcceptanceMode::Stochastic => None,
            SpecAcceptanceMode::Greedy => {
                Some("greedy acceptance commits the target's argmax for every row")
            }
        }
    }
}

impl EngineSpeculativeConfig {
    /// How far a step's KV writes reach past the positions it verifies,
    /// which MAX's KV reserve covers in every cache: a block proposer writes
    /// a block of `k + 1`, a sequential one `k - 1`.
    #[must_use]
    pub fn reach(&self) -> (usize, usize) {
        let k = self.num_speculative_tokens;
        match self.proposer {
            Proposer::Block => (k + 1, 0),
            Proposer::Sequential => (0, k.saturating_sub(1)),
        }
    }
}

impl EngineConfig {
    /// The data-parallel replicas.
    #[must_use]
    pub fn replicas(&self) -> usize {
        self.parallel.dp
    }

    /// The batch size across all replicas, which is what the engine schedules.
    #[must_use]
    pub fn total_max_batch_size(&self) -> usize {
        let rows = (self.step_limits.as_ref()).map_or(self.max_batch_size, |limits| {
            self.max_batch_size.min(limits.max_batch_size)
        });
        rows * self.replicas()
    }

    /// The per-step input-token capacity across all replicas.
    #[must_use]
    pub fn total_max_batch_input_tokens(&self) -> usize {
        let tokens = (self.step_limits.as_ref()).map_or(self.max_batch_input_tokens, |limits| {
            self.max_batch_input_tokens
                .min(limits.max_batch_input_tokens)
        });
        tokens * self.replicas()
    }

    /// The scheduler's prefill budget across all replicas.
    #[must_use]
    pub fn total_prefill_token_budget(&self) -> usize {
        self.prefill_tokens() * self.replicas()
    }

    /// The prefill tokens one step takes per replica: the budget, or the
    /// compiled input capacity without one.
    #[must_use]
    pub fn prefill_tokens(&self) -> usize {
        self.prefill_token_budget
            .unwrap_or(self.max_batch_input_tokens)
    }

    /// Whether the graphs can be captured: every decode batch size from 1
    /// to [`Self::max_batch_size`] per replica, at every verify width. Graphs
    /// that declare step limits pad each step on the host, which a replay
    /// would skip, so they run eagerly.
    #[must_use]
    pub fn captures(&self) -> bool {
        self.step_limits.is_none()
    }

    /// Why the section is inconsistent with itself, if it is.
    ///
    /// # Errors
    /// Parallel degrees that do not carve the devices, a capture or prefill
    /// cap past the compiled one, speculative facts out of range, or step
    /// limits whose rows are not one token wide or whose caps are not those of
    /// their largest step.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(why) = self.parallel.mismatch(self.devices.len()) {
            return Err(why);
        }
        for (name, how) in &self.capture.host_inputs {
            let (kind, field) = name.split_once('.').unwrap_or_default();
            if kind.is_empty() || field.is_empty() || field.contains('.') {
                return Err(format!(
                    "capture.host_inputs key {name:?} is not <group kind>.<field>"
                ));
            }
            let pinned = how.mode == HostInputMode::Pinned;
            if pinned != how.value.is_some() {
                let needs = if pinned { "needs a" } else { "takes no" };
                return Err(format!(
                    "capture.host_inputs.{name}: a {:?} host input {needs} value",
                    how.mode
                ));
            }
        }
        if let Some(budget) = self.prefill_token_budget
            && (budget == 0 || budget > self.max_batch_input_tokens)
        {
            return Err(format!(
                "prefill_token_budget {budget} is outside 1..={}, the compiled input capacity",
                self.max_batch_input_tokens
            ));
        }
        if self.capture.prefill_max_tokens > self.prefill_tokens()
            || (self.capture.prefill_max_tokens > 0 && !self.captures())
        {
            return Err(format!(
                "capture.prefill_max_tokens {} exceeds the prefill budget {} or captures \
                 prefill under step limits",
                self.capture.prefill_max_tokens,
                self.prefill_tokens()
            ));
        }
        // The record says when a prefill step takes the PCP path the
        // topology's pcp ranks build, so each comes with the other.
        match (self.parallel.pcp > 1, &self.prefill_context_parallel) {
            (true, None) => {
                return Err(format!(
                    "parallel pcp {} without a prefill_context_parallel record",
                    self.parallel.pcp
                ));
            }
            (false, Some(_)) => {
                return Err("a prefill_context_parallel record without parallel pcp".into());
            }
            (true, Some(pcp)) if pcp.min_rows_per_request == 0 || pcp.max_batch_context == 0 => {
                return Err(format!("prefill_context_parallel {pcp:?} has a zero bound"));
            }
            _ => {}
        }
        if let Some(spec) = &self.speculative {
            Self::validate_speculative(spec)?;
        }
        if let Some(limits) = &self.step_limits {
            limits.validate()?;
        }
        Ok(())
    }

    /// Why the speculative section is inconsistent with itself, if it is: the
    /// widths, the mixed width, and the adaptive ladder.
    fn validate_speculative(spec: &EngineSpeculativeConfig) -> Result<(), String> {
        let k = spec.num_speculative_tokens;
        if k == 0 || spec.draft_query_len == 0 {
            return Err("a speculative export drafts at least one token".into());
        }
        let widths = &spec.verify_widths;
        if widths.last().is_none_or(|&w| w == 0 || w > k) || !widths.windows(2).all(|w| w[0] < w[1])
        {
            return Err(format!(
                "speculative verify_widths {widths:?} must be distinct ascending widths in \
                 0..={k}, one above 0"
            ));
        }
        if let Some(mixed) = spec.mixed_verify_width
            && (mixed > k || !spec.verify_takes_prefill_rows)
        {
            return Err(format!(
                "speculative mixed_verify_width {mixed} must be within 0..={k}, on a graph \
                 that takes prefill rows on a verify step"
            ));
        }
        // The ladder holds its shape and names only widths the export captured.
        crate::verify_width::validate_ladder(
            spec.adaptive_verify_widths.as_deref(),
            spec.adaptive_verify_min_batch_size,
            k,
        )
        .map_err(|error| match error {
            crate::verify_width::LadderError::FloorWithoutWidths => format!(
                "speculative adaptive_verify_min_batch_size needs adaptive_verify_widths \
                 to name a width ladder; without one every step verifies K ({k})"
            ),
            crate::verify_width::LadderError::FloorZero => "speculative \
             adaptive_verify_min_batch_size 0 floors nothing; leave the key absent to verify K \
             at every batch size"
                .into(),
            crate::verify_width::LadderError::NotAscendingToK => format!(
                "speculative adaptive_verify_widths {:?} must name strictly ascending widths \
                 each at least 1, ending at K ({k}), the width every step drafts",
                spec.adaptive_verify_widths
            ),
        })?;
        if let Some(ladder) = &spec.adaptive_verify_widths {
            // A one-width `[K]` ladder never narrows, so its boot sweep
            // can only re-time K; leave the key absent instead.
            if ladder.len() == 1 {
                return Err(format!(
                    "speculative adaptive_verify_widths {ladder:?} never narrows: a \
                     one-width ladder names only K ({k}), the width every step drafts; \
                     leave the key absent to verify K at every batch size"
                ));
            }
            if let Some(&width) = ladder
                .iter()
                .find(|&width| !spec.verify_widths.contains(width))
            {
                return Err(format!(
                    "speculative adaptive_verify_widths {ladder:?} names width {width}, \
                     which verify_widths {:?} does not capture; the ladder must stay \
                     within the captured widths",
                    spec.verify_widths
                ));
            }
        }
        if let Some(length) = spec.synthetic_acceptance_length {
            let longest = longest_synthetic_acceptance_length(k);
            if !(1.0..=longest).contains(&length) {
                return Err(format!(
                    "speculative synthetic_acceptance_length {length} must be within \
                     [1, {longest}], one bonus token plus at most {k} drafts"
                ));
            }
            if spec.adaptive_verify_widths.is_some() {
                return Err(format!(
                    "speculative synthetic_acceptance_length {length} needs every step to \
                     verify all {k} drafts, but adaptive_verify_widths narrows below K"
                ));
            }
        }
        Ok(())
    }

    /// The stages `pipeline_partition` cuts the decoder into, in stage
    /// order; empty for an artifact of the whole decoder.
    #[must_use]
    pub fn pipeline_stages(&self) -> Vec<PipelineStage> {
        let sizes = self.pipeline_partition.as_deref().unwrap_or_default();
        let mut layer_start = 0;
        (sizes.iter().enumerate())
            .map(|(index, &size)| {
                let stage = PipelineStage {
                    index,
                    num_stages: sizes.len(),
                    layer_start,
                    layer_end: layer_start + size,
                };
                layer_start = stage.layer_end;
                stage
            })
            .collect()
    }

    /// Whether the graphs were exported for the CPU, which the engine then
    /// computes on in place of a GPU.
    #[must_use]
    pub fn on_host(&self) -> bool {
        !self.devices.is_empty()
            && (self.devices.iter()).all(|device| device.device_type == DeviceType::Cpu)
    }

    /// Where the graphs compute, which places their device fields.
    #[must_use]
    pub fn compute(&self) -> engine_batch::Compute {
        if self.on_host() {
            engine_batch::Compute::Host
        } else {
            engine_batch::Compute::Gpus
        }
    }

    /// The GPU ordinals the graphs run on, in order.
    ///
    /// # Errors
    /// A device that is not a GPU: a CPU export runs on the host
    /// ([`Self::on_host`]), never beside GPUs.
    pub fn gpu_ordinals(&self) -> Result<Vec<usize>, String> {
        self.devices
            .iter()
            .map(|device| match device.device_type {
                DeviceType::Gpu => usize::try_from(device.id)
                    .map_err(|_| format!("GPU id {} is negative", device.id)),
                DeviceType::Cpu if self.on_host() => Err(
                    "the graphs were exported for the CPU, which runs on the host and has no \
                     GPU ordinal"
                        .to_owned(),
                ),
                DeviceType::Cpu => Err(
                    "the export lists a CPU device beside GPUs; a CPU export lists only CPU \
                     devices"
                        .to_owned(),
                ),
            })
            .collect()
    }
}

impl PipelineArtifact {
    /// The sampler graph `engine_config` selects: `sampler_bitmask` when the
    /// export took structured-output bitmasks, else `sampler`. A label-scoring
    /// sampler takes the logits and the candidate ids, the one layout its
    /// export writes, so only a token sampler's inputs are checked.
    ///
    /// # Errors
    /// No such graph, or a token sampler whose inputs are not the layout
    /// `engine_config` implies.
    pub fn sampler(&self) -> Result<&CompiledGraph, String> {
        let dir = self.dir.display();
        let sampling = &self.engine_config.sampling;
        let role = if sampling.needs_bitmask_constraints {
            GraphRole::SamplerBitmask
        } else {
            GraphRole::Sampler
        };
        let sampler = self.graph(role).ok_or_else(|| {
            format!(
                "pipeline artifact {dir} has no {} graph, the sampler its engine_config \
                 selects",
                role.as_str()
            )
        })?;
        if sampling.label_scores {
            return Ok(sampler);
        }
        check_sampler_inputs(
            &sampler.inputs,
            sampling.needs_bitmask_constraints,
            sampling.enable_penalties,
            sampling.enable_min_tokens,
        )
        .map_err(|e| format!("pipeline artifact {dir}: {e}"))?;
        check_sampler_tokens(&sampler.outputs)
            .map_err(|e| format!("pipeline artifact {dir}: {e}"))?;
        Ok(sampler)
    }
}

/// One sampler input's dtype (empty for any), rank and whether it is a
/// buffer, as MAX's `TopKSampler` declares it.
type SamplerInput = (&'static str, usize, bool);

/// The inputs every GPU sampler takes: logits, prev tokens, top-k, max-k,
/// temperature, top-p, min top-p, min-p and seed.
const SAMPLER_INPUTS: [SamplerInput; 9] = [
    ("", 2, true),
    ("int64", 2, false),
    ("int64", 1, false),
    ("int64", 0, false),
    ("float32", 1, false),
    ("float32", 1, false),
    ("float32", 0, false),
    ("float32", 1, false),
    ("uint64", 1, false),
];
/// The packed grammar bitmask a grammar sampler takes next.
const BITMASK_INPUT: SamplerInput = ("int32", 2, false);
/// The penalty inputs that follow: frequency and repetition token data and
/// offsets, then the frequency, presence and repetition penalties.
const PENALTY_INPUTS: [SamplerInput; 7] = [
    ("int32", 2, true),
    ("uint32", 1, false),
    ("int32", 2, true),
    ("uint32", 1, false),
    ("float32", 1, false),
    ("float32", 1, false),
    ("float32", 1, false),
];
/// The `(row, token id)` pairs `enable_min_tokens` appends last.
const MIN_TOKENS_INPUT: SamplerInput = ("int32", 2, false);

/// Refuse a sampler graph whose inputs are not the layout its `bitmask`,
/// `penalties` and `min_tokens` settings imply. The engine's sampler loader
/// infers the bitmask and penalties from the input count, so a sampler compiled
/// with other inputs at the same count (returned logits) would be fed a
/// bitmask or penalties in their place.
fn check_sampler_inputs(
    inputs: &[Layout],
    bitmask: bool,
    penalties: bool,
    min_tokens: bool,
) -> Result<(), String> {
    let expected: Vec<&SamplerInput> = SAMPLER_INPUTS
        .iter()
        .chain(bitmask.then_some(&BITMASK_INPUT))
        .chain(PENALTY_INPUTS.iter().filter(|_| penalties))
        .chain(min_tokens.then_some(&MIN_TOKENS_INPUT))
        .collect();
    if inputs.len() != expected.len() {
        return Err(format!(
            "the sampler graph has {} inputs, not the {} its engine_config implies",
            inputs.len(),
            expected.len()
        ));
    }
    for (slot, (&&(dtype, rank, buffer), input)) in expected.iter().zip(inputs).enumerate() {
        if (!dtype.is_empty() && input.dtype != dtype)
            || input.shape.len() != rank
            || input.buffer != buffer
        {
            return Err(format!(
                "the sampler graph's input {slot} is a rank-{} {}{}, not the layout the \
                 engine's sampler loader expects there",
                input.shape.len(),
                input.dtype,
                if input.buffer { " buffer" } else { "" }
            ));
        }
    }
    Ok(())
}

/// Refuse a sampler graph whose tokens are not int32. The engine reads every
/// sampled token as int32, so a sampler that returns another dtype would boot
/// and then yield only unusable tokens.
fn check_sampler_tokens(outputs: &[Layout]) -> Result<(), String> {
    match outputs.first() {
        Some(tokens) if tokens.dtype != "int32" => Err(format!(
            "the sampler graph returns its tokens as {}, but the engine reads int32; \
             re-export the artifact",
            tokens.dtype
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{
        super::{
            ARTIFACT_FILE,
            test_support::{self, graphs, temp_artifact, write_artifact},
        },
        *,
    };

    fn mef(dir: &Path, role: &str) -> String {
        dir.join(role)
            .join("model.mef")
            .to_str()
            .expect("utf-8 path")
            .to_owned()
    }

    /// An artifact without step limits parses with none, and one with them
    /// caps the batch at the largest step they hold.
    #[test]
    fn reads_the_step_limits_a_graph_declares() {
        let absent: EngineConfig =
            serde_json::from_value(test_support::engine_config()).expect("parses");
        assert_eq!(absent.step_limits, None);
        assert_eq!(absent.total_max_batch_size(), absent.max_batch_size);

        let mut section = test_support::engine_config();
        section["parallel"] = test_support::parallel(2, 1);
        section["step_limits"] = serde_json::json!({
            "one_row_tokens": 128,
            "rows_by_row_tokens": {"1": 4, "3": 2},
            "max_batch_size": 4,
            "max_batch_input_tokens": 128,
        });
        let config: EngineConfig = serde_json::from_value(section).expect("parses");
        let limits = config.step_limits.as_ref().expect("step limits");
        assert_eq!(limits.one_row_tokens, 128);
        assert_eq!(limits.rows_by_row_tokens, BTreeMap::from([(1, 4), (3, 2)]));
        assert_eq!(limits.prompt_chunk(), Some(128));
        assert_eq!(config.total_max_batch_size(), 8);
        assert_eq!(config.total_max_batch_input_tokens(), 256);

        let mut section = test_support::engine_config();
        section["step_limits"] = serde_json::json!({"one_row_tokens": 128});
        assert!(serde_json::from_value::<EngineConfig>(section).is_err());
    }

    /// A prompt chunk is a one-row step's bound, or one token when only
    /// one-token rows run.
    #[test]
    fn a_prompt_chunk_fits_a_step_the_limits_hold() {
        let limits = |one_row_tokens, rows: &[(usize, usize)]| StepLimits {
            one_row_tokens,
            rows_by_row_tokens: rows.iter().copied().collect(),
            max_batch_size: 1,
            max_batch_input_tokens: 1,
        };
        assert_eq!(limits(64, &[(1, 4)]).prompt_chunk(), Some(64));
        assert_eq!(limits(0, &[(1, 4)]).prompt_chunk(), Some(1));
        assert_eq!(limits(0, &[(3, 2)]).prompt_chunk(), None);
    }

    /// Step limits hold one-token rows, on a plain or a speculative graph,
    /// and their caps are the rows and tokens of the largest step they hold.
    #[test]
    fn validates_the_step_limits() {
        let check = |limits: serde_json::Value, speculative: bool| {
            let mut section = test_support::engine_config();
            section["step_limits"] = limits;
            if speculative {
                section["speculative"] = test_support::speculative("greedy", "argmax");
            }
            serde_json::from_value::<EngineConfig>(section)
                .expect("parses")
                .validate()
        };
        let limits = |one_row: usize, rows: serde_json::Value, batch: usize, tokens: usize| {
            serde_json::json!({
                "one_row_tokens": one_row, "rows_by_row_tokens": rows,
                "max_batch_size": batch, "max_batch_input_tokens": tokens,
            })
        };
        let rows = |r: usize| serde_json::json!({"1": r});
        for speculative in [false, true] {
            assert_eq!(check(limits(96, rows(6), 6, 96), speculative), Ok(()));
            assert_eq!(check(limits(5, rows(12), 12, 12), speculative), Ok(()));
            assert_eq!(check(limits(0, rows(3), 3, 3), speculative), Ok(()));
            assert_eq!(
                check(limits(40, serde_json::json!({}), 1, 40), speculative),
                Ok(())
            );
        }
        // Rows of three tokens, where a decode row feeds one.
        let wide = check(limits(128, serde_json::json!({"3": 4}), 4, 128), false);
        assert!(wide.is_err_and(|e| e.contains("one-token rows")));
        // A verify row's drafts do not widen it.
        assert!(check(limits(0, serde_json::json!({"4": 2}), 2, 8), true).is_err());
        // A one-row step past the token cap.
        let past = check(limits(256, serde_json::json!({}), 1, 128), false);
        assert!(past.is_err_and(|e| e.contains("largest step")));
        assert!(check(limits(96, rows(6), 8, 96), false).is_err());
        assert!(check(limits(0, serde_json::json!({}), 0, 0), false).is_err());
        // Graphs under step limits capture nothing, prefill included.
        let mut section = test_support::engine_config();
        section["step_limits"] = limits(96, rows(6), 6, 96);
        section["capture"]["prefill_max_tokens"] = serde_json::json!(1);
        let config: EngineConfig = serde_json::from_value(section).expect("parses");
        let refusal = config.validate();
        assert!(refusal.is_err_and(|e| e.contains("under step limits")));
    }

    /// The loader refuses the `capture.host_inputs` records MAX's exporter
    /// refuses (`CapturedHostInput` and `EngineCaptureConfig` in
    /// `max/python/max/_artifact/engine_config.py`).
    #[test]
    fn validates_the_captured_host_inputs() {
        let with = |name: &str, how: serde_json::Value| -> Result<(), String> {
            let mut raw = test_support::engine_config();
            raw["capture"]["host_inputs"] = serde_json::json!({name: how});
            serde_json::from_value::<EngineConfig>(raw)
                .map_err(|e| e.to_string())?
                .validate()
        };
        let shape = serde_json::json!({"mode": "shape", "value": null});
        assert_eq!(with("paged_kv.page_stride", shape.clone()), Ok(()));
        let pin = serde_json::json!({"mode": "pinned", "value": -1});
        assert_eq!(with("spec_decode.max_k", pin), Ok(()));
        let how = with("max_k", shape.clone()).expect_err("no group kind");
        assert!(how.contains("is not <group kind>.<field>"), "{how}");
        assert!(with("a.b.c", shape).is_err());
        let how = with("a.b", serde_json::json!({"mode": "pinned", "value": null}))
            .expect_err("a pin without its value");
        assert!(how.contains("needs a value"), "{how}");
        let how = with("a.b", serde_json::json!({"mode": "staged", "value": 1}))
            .expect_err("a value on a staged input");
        assert!(how.contains("takes no value"), "{how}");
        assert!(with("a.b", serde_json::json!({"mode": "baked", "value": null})).is_err());
        let mut raw = test_support::engine_config();
        raw["capture"] = serde_json::json!({"prefill_max_tokens": 0});
        let missing = serde_json::from_value::<EngineConfig>(raw);
        assert!(missing.is_err(), "host_inputs is required");
    }

    /// The parallel degrees carve the devices replica-major and nothing is
    /// inferred: a layout that does not cover the device list is refused.
    /// The engine config a contract v2 export writes for a data-parallel
    /// block-draft model: no prefill budget (the input capacity stands in),
    /// no prefill capture, and a mixed verify width.
    #[test]
    fn reads_an_exported_v2_engine_config() {
        let config: EngineConfig = serde_json::from_value(serde_json::json!({
            "capture": {"prefill_max_tokens": 0,
                "host_inputs": {
                    "paged_kv.max_cache_length": {"mode": "shape", "value": null},
                    "spec_decode.max_k": {"mode": "pinned", "value": -1},
                }},
            "prefix_caching": true,
            "devices": crate::pipeline_artifact::test_support::gpus(4),
            "max_batch_input_tokens": 4096, "max_batch_size": 32,
            "max_batch_total_tokens": null, "max_length": 65536,
            "parallel": {"dcp": 1, "dcp_interleave": 1, "dp": 4, "ep": 4, "pcp": 1, "tp": 1},
            "prefill_token_budget": null,
            "sampling": {"enable_min_tokens": false, "enable_penalties": true,
                         "enable_variable_logits": false, "label_scores": false,
                         "needs_bitmask_constraints": true},
            "speculative": {"acceptance_mode": "stochastic", "draft_proposal": "sampled",
                "draft_query_len": 7, "mixed_verify_width": 7, "num_speculative_tokens": 7,
                "proposer": "block", "reasoning_parser": null,
                "speculative_method": "block_draft", "successor_replay": true,
                "verify_commits_long_rows": false, "verify_takes_prefill_rows": true,
                "verify_widths": [0, 3, 7]}
        }))
        .expect("parses");
        config.validate().expect("valid");
        assert_eq!(config.prefill_tokens(), 4096);
        assert_eq!(config.total_prefill_token_budget(), 4 * 4096);
        let spec = config.speculative.as_ref().expect("speculative");
        assert_eq!(spec.mixed_verify_width, Some(7));
        assert_eq!(spec.verify_widths, [0, 3, 7]);
    }

    #[test]
    fn validates_the_parallel_layout() {
        let parse = |section: serde_json::Value| -> EngineConfig {
            serde_json::from_value(section).expect("parse the engine_config section")
        };
        let mut raw = test_support::engine_config();
        raw["devices"] = test_support::gpus(8);
        raw["parallel"] = serde_json::json!(
            {"dp": 2, "tp": 4, "ep": 8, "dcp": 2, "pcp": 2, "dcp_interleave": 1}
        );
        let pcp_record = serde_json::json!(
            {"min_step_tokens": 7168, "min_rows_per_request": 8, "max_batch_context": 262_144}
        );
        raw["prefill_context_parallel"] = pcp_record.clone();
        let config = parse(raw.clone());
        assert_eq!(config.validate(), Ok(()));
        assert_eq!(config.replicas(), 2);
        assert_eq!(config.total_max_batch_size(), 32);
        assert_eq!(config.total_prefill_token_budget(), 16384);
        for (field, value, why) in [
            ("dp", 4, "does not cover"),
            ("ep", 3, "does not divide"),
            ("dcp", 3, "must divide"),
            ("pcp", 8, "must divide"),
        ] {
            let mut bad = raw.clone();
            bad["parallel"][field] = value.into();
            let err = parse(bad).validate().expect_err(field);
            assert!(err.contains(why), "{field}: {err}");
        }
        // Every layout the matrix serves: dp 1/2/4/8 x tp 1/2/4 on up to 8
        // devices, experts over every device, and decode context parallelism
        // of 2, with or without prefill context parallelism over its ranks,
        // inside a replica that has 2 ranks. Prefill context parallelism
        // without decode context parallelism is refused, as MAX refuses it.
        for (dp, tp) in [
            (1, 1),
            (1, 2),
            (1, 4),
            (2, 1),
            (2, 2),
            (2, 4),
            (4, 1),
            (4, 2),
            (8, 1),
        ] {
            for (ep, dcp, pcp) in [(1, 1, 1), (dp * tp, 1, 1), (1, 2, 1), (1, 2, 2), (1, 1, 2)] {
                let mut layout = raw.clone();
                layout["devices"] = test_support::gpus(dp * tp);
                layout["parallel"] = serde_json::json!(
                    {"dp": dp, "tp": tp, "ep": ep, "dcp": dcp, "pcp": pcp, "dcp_interleave": 1}
                );
                layout["prefill_context_parallel"] = if pcp > 1 {
                    pcp_record.clone()
                } else {
                    serde_json::Value::Null
                };
                let served = parse(layout).validate();
                assert_eq!(
                    served.is_ok(),
                    tp % dcp == 0 && tp % pcp == 0 && (pcp == 1 || pcp == dcp),
                    "dp{dp} tp{tp} ep{ep} dcp{dcp} pcp{pcp}: {served:?}"
                );
            }
        }
        let mut interleave = raw.clone();
        interleave["parallel"]["dcp"] = 1.into();
        interleave["parallel"]["dcp_interleave"] = 128.into();
        assert!(parse(interleave).validate().is_err());
        // The PCP record comes with pcp ranks and only with them.
        let mut no_record = raw.clone();
        no_record["prefill_context_parallel"] = serde_json::Value::Null;
        assert!(parse(no_record).validate().is_err());
        let mut no_ranks = raw.clone();
        no_ranks["parallel"]["pcp"] = 1.into();
        assert!(parse(no_ranks).validate().is_err());
        let mut budget = raw;
        budget["prefill_token_budget"] = 8193.into();
        assert!(parse(budget).validate().is_err());
    }

    /// A pipeline artifact's partition gives each stage its position and
    /// layers.
    #[test]
    fn reads_the_pipeline_partition() {
        let parse = |section: serde_json::Value| -> EngineConfig {
            serde_json::from_value(section).expect("parse the engine_config section")
        };
        let mut raw = test_support::engine_config();
        assert!(parse(raw.clone()).pipeline_stages().is_empty());
        raw["pipeline_partition"] = serde_json::json!([30, 30]);
        let config = parse(raw.clone());
        assert_eq!(config.validate(), Ok(()));
        let stages = config.pipeline_stages();
        assert_eq!(stages.len(), 2);
        assert!(stages[0].is_first() && !stages[0].is_last());
        assert_eq!((stages[1].layer_start, stages[1].layer_end), (30, 60));
    }

    /// An export that took structured-output bitmasks serves the grammar
    /// sampler.
    #[test]
    fn serves_the_sampler_its_engine_config_selects() {
        let mut engine_config = test_support::engine_config();
        engine_config["sampling"]["needs_bitmask_constraints"] = true.into();
        let dir = write_artifact(
            &temp_artifact("bitmask"),
            &[
                ("decoder", b"decoder mef"),
                ("sampler", b"sampler mef"),
                ("sampler_bitmask", b"bitmask mef"),
            ],
            &serde_json::json!({"engine_config": engine_config}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        let sampler = artifact.sampler().expect("sampler").path().expect("path");
        assert_eq!(sampler, mef(&dir, "sampler_bitmask"));
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A sampler the engine's loader would misread is refused:
    /// `enable_min_tokens`' mask in the grammar bitmask's place gives the
    /// plain sampler one input too many, and the grammar sampler the wrong one
    /// in its last slot.
    #[test]
    fn refuses_a_sampler_the_loader_would_misread() {
        let sampler = |dir: &Path| {
            PipelineArtifact::load(dir)
                .expect("load artifact")
                .sampler()
                .map(|_| ())
        };
        let mut layouts = test_support::sampler_layouts(false);
        layouts.push(test_support::layout("int32", 2, true));
        let dir = write_artifact(
            &temp_artifact("min-tokens"),
            &graphs(),
            &serde_json::json!({}),
        );
        test_support::set_in_layouts(&dir, "sampler", &layouts);
        let err = sampler(&dir).expect_err("an unexpected input count must refuse");
        assert!(err.contains("has 10 inputs, not the 9"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");

        let mut bitmask = test_support::engine_config();
        bitmask["sampling"]["needs_bitmask_constraints"] = true.into();
        let dir = write_artifact(
            &temp_artifact("min-tokens-bitmask"),
            &[
                ("decoder", b"decoder mef"),
                ("sampler_bitmask", b"bitmask mef"),
            ],
            &serde_json::json!({"engine_config": bitmask}),
        );
        test_support::set_in_layouts(&dir, "sampler_bitmask", &layouts);
        let err = sampler(&dir).expect_err("a misread sampler must refuse");
        assert!(err.contains("input 9"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A sampler that returns int64 tokens is refused at load rather than
    /// served.
    #[test]
    fn refuses_a_sampler_whose_tokens_are_not_int32() {
        let sampler = |dir: &Path| {
            PipelineArtifact::load(dir)
                .expect("load artifact")
                .sampler()
                .map(|_| ())
        };
        let dir = write_artifact(
            &temp_artifact("int64-tokens"),
            &graphs(),
            &serde_json::json!({}),
        );
        test_support::set_out_layouts(&dir, "sampler", &[test_support::layout("int64", 1, false)]);
        let err = sampler(&dir).expect_err("int64 tokens must refuse");
        assert!(err.contains("returns its tokens as int64"), "{err}");

        test_support::set_out_layouts(&dir, "sampler", &[test_support::layout("int32", 1, false)]);
        sampler(&dir).expect("int32 tokens serve");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// An export that records `enable_min_tokens` reads the mask as the last
    /// input, after the penalty inputs.
    #[test]
    fn reads_the_min_tokens_mask_after_the_penalties() {
        let mut layouts = test_support::sampler_layouts(false);
        for (dtype, rank, buffer) in PENALTY_INPUTS {
            layouts.push(test_support::layout(dtype, rank, buffer));
        }
        let mut config = test_support::engine_config();
        config["sampling"]["enable_penalties"] = true.into();
        config["sampling"]["enable_min_tokens"] = true.into();
        let dir = write_artifact(
            &temp_artifact("min-tokens-recorded"),
            &graphs(),
            &serde_json::json!({"engine_config": config}),
        );
        let load = |layouts: &[serde_json::Value]| {
            test_support::set_in_layouts(&dir, "sampler", layouts);
            PipelineArtifact::load(&dir)
                .expect("load artifact")
                .sampler()
                .map(|_| ())
        };
        let err = load(&layouts).expect_err("the mask is missing");
        assert!(err.contains("has 16 inputs, not the 17"), "{err}");
        layouts.push(test_support::layout("int32", 2, false));
        load(&layouts).expect("the mask follows the penalties");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn rejects_a_missing_or_malformed_engine_config() {
        let mut unknown_field = test_support::engine_config();
        unknown_field["max_num_steps"] = 1.into();
        // v1 fields: the export must be redone, not read compatibly.
        let mut v1 = test_support::engine_config();
        v1["data_parallel_degree"] = 1.into();
        let mut unknown_mode = test_support::engine_config();
        unknown_mode["speculative"] = test_support::speculative("sampled", "argmax");
        let mut unknown_proposal = test_support::engine_config();
        unknown_proposal["speculative"] = test_support::speculative("greedy", "sample");
        for (test, engine_config) in [
            ("bad-engine-config", unknown_field),
            ("v1-engine-config", v1),
            ("bad-acceptance-mode", unknown_mode),
            ("bad-draft-proposal", unknown_proposal),
        ] {
            let dir = write_artifact(
                &temp_artifact(test),
                &graphs(),
                &serde_json::json!({"engine_config": engine_config}),
            );
            let err = PipelineArtifact::load(&dir).expect_err(test);
            assert!(err.contains("malformed engine_config"), "{test}: {err}");
            std::fs::remove_dir_all(&dir).expect("remove artifact");
        }

        let dir = write_artifact(
            &temp_artifact("bad-engine-config-missing"),
            &graphs(),
            &serde_json::json!({}),
        );
        let path = dir.join(ARTIFACT_FILE);
        let raw = std::fs::read_to_string(&path).expect("read sections");
        let mut sections: serde_json::Value = serde_json::from_str(&raw).expect("parse sections");
        sections
            .as_object_mut()
            .expect("sections object")
            .remove("engine_config");
        std::fs::write(&path, sections.to_string()).expect("write sections");
        let names = [ARTIFACT_FILE, "decoder/model.mef", "sampler/model.mef"].map(String::from);
        test_support::write_metadata(&dir, &names);
        let err = PipelineArtifact::load(&dir).expect_err("no engine_config must refuse");
        assert!(err.contains("no engine_config section"), "{err}");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn a_cpu_export_has_no_gpu_ordinals() {
        let mut engine_config = test_support::engine_config();
        engine_config["devices"] = serde_json::json!([{"type": "cpu", "id": -1}]);
        let config: EngineConfig = serde_json::from_value(engine_config).expect("parse");
        let err = config.gpu_ordinals().expect_err("no GPU ordinal");
        assert!(err.contains("exported for the CPU"), "{err}");
        assert!(config.on_host());
    }

    /// A CPU device beside GPUs is not a CPU export, and the refusal says so.
    #[test]
    fn a_cpu_device_beside_gpus_is_named_as_such() {
        let mut engine_config = test_support::engine_config();
        engine_config["devices"] =
            serde_json::json!([{"type": "gpu", "id": 0}, {"type": "cpu", "id": -1}]);
        let config: EngineConfig = serde_json::from_value(engine_config).expect("parse");
        assert!(!config.on_host());
        let err = config.gpu_ordinals().expect_err("a mixed device list");
        assert!(err.contains("beside GPUs"), "{err}");
    }

    #[test]
    fn a_gpu_export_is_not_on_the_host() {
        let config: EngineConfig =
            serde_json::from_value(test_support::engine_config()).expect("parse");
        assert!(!config.on_host());
    }

    /// The verify and proposer facts parse into their own fields.
    #[test]
    fn reads_the_verify_facts() {
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse the false facts");
        assert_eq!(config.validate(), Ok(()));
        let speculative = config.speculative.expect("speculative section");
        assert!(!speculative.verify_takes_prefill_rows);
        assert!(!speculative.verify_commits_long_rows);
        assert!(!speculative.successor_replay);
        assert_eq!(speculative.proposer, Proposer::Sequential);
        assert_eq!(speculative.reach(), (0, 2));
        assert!(!speculative.per_row_verify);

        engine_config["speculative"]["verify_takes_prefill_rows"] = true.into();
        engine_config["speculative"]["proposer"] = "block".into();
        engine_config["speculative"]["draft_query_len"] = 3.into();
        engine_config["speculative"]["verify_widths"] = serde_json::json!([1, 2, 3]);
        engine_config["speculative"]["per_row_verify"] = true.into();
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse with the facts");
        assert_eq!(config.validate(), Ok(()));
        let speculative = config.speculative.expect("speculative section");
        assert!(speculative.verify_takes_prefill_rows);
        assert_eq!(speculative.reach(), (4, 0));
        assert_eq!(speculative.draft_query_len, 3);
        assert!(speculative.per_row_verify);

        engine_config["speculative"]["verify_widths"] = serde_json::json!([4]);
        let config: EngineConfig = serde_json::from_value(engine_config).expect("parse");
        assert!(config.validate().is_err(), "a width past the drafts");
    }

    /// The synthetic verdict's length reads `None` when absent and must fit
    /// one bonus token plus the drafts.
    #[test]
    fn reads_the_synthetic_acceptance_length() {
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse without the length");
        let speculative = config.speculative.expect("speculative section");
        assert_eq!(speculative.synthetic_acceptance_length, None);

        let k = speculative.num_speculative_tokens;
        let longest = longest_synthetic_acceptance_length(k);
        for (length, is_valid) in [
            (1.0, true),
            (longest, true),
            (0.5, false),
            (longest + 0.5, false),
        ] {
            engine_config["speculative"]["synthetic_acceptance_length"] = length.into();
            let config: EngineConfig =
                serde_json::from_value(engine_config.clone()).expect("parse with the length");
            assert_eq!(config.validate().is_ok(), is_valid, "length {length}");
            assert_eq!(
                config
                    .speculative
                    .expect("speculative section")
                    .synthetic_acceptance_length,
                Some(length)
            );
        }

        engine_config["speculative"]["synthetic_acceptance_length"] = 1.0.into();
        engine_config["speculative"]["verify_widths"] = serde_json::json!([1, k]);
        engine_config["speculative"]["adaptive_verify_widths"] = serde_json::json!([1, k]);
        let config: EngineConfig =
            serde_json::from_value(engine_config).expect("parse with a ladder");
        let err = config
            .validate()
            .expect_err("a synthetic verdict cannot narrow through a ladder");
        assert!(
            err.contains("synthetic_acceptance_length 1 needs every step to verify all"),
            "{err}"
        );
    }

    /// An unknown speculative field is still refused.
    #[test]
    fn refuses_an_unknown_speculative_field() {
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        engine_config["speculative"]["speculative_width"] = 3.into();
        let err = serde_json::from_value::<EngineConfig>(engine_config)
            .expect_err("an unknown field must refuse");
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    /// The adaptive verify keys read as absent on an export without a
    /// ladder, parse when present, and an unknown key is still refused.
    #[test]
    fn reads_the_adaptive_verify_keys() {
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        let config: EngineConfig = serde_json::from_value(engine_config.clone())
            .expect("parse an export without a ladder");
        assert_eq!(config.validate(), Ok(()));
        let speculative = config.speculative.expect("speculative section");
        assert_eq!(speculative.adaptive_verify_widths, None);
        assert_eq!(speculative.adaptive_verify_min_batch_size, None);

        engine_config["speculative"]["verify_widths"] = serde_json::json!([1, 2, 3]);
        engine_config["speculative"]["adaptive_verify_widths"] = serde_json::json!([1, 3]);
        engine_config["speculative"]["adaptive_verify_min_batch_size"] = 4.into();
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse the ladder");
        assert_eq!(config.validate(), Ok(()));
        let speculative = config.speculative.expect("speculative section");
        assert_eq!(speculative.adaptive_verify_widths, Some(vec![1, 3]));
        assert_eq!(speculative.adaptive_verify_min_batch_size, Some(4));

        engine_config["speculative"]["adaptive_verify_width"] = 3.into();
        let err = serde_json::from_value::<EngineConfig>(engine_config)
            .expect_err("an unknown field must refuse");
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    /// The speculative section the Python writer test pins from the same
    /// shared fixture: the ladder and its floor parse into the fields the
    /// runtime controller reads, so a one-sided rename of either key fails
    /// a test on one side of the boundary, never boot.
    #[test]
    fn reads_the_shared_adaptive_sidecar_fixture() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/tests/tests/pipelines/testdata/",
            "adaptive_verify_sidecar.json"
        );
        let json = std::fs::read_to_string(path).expect("read the shared adaptive sidecar fixture");
        let section: serde_json::Value =
            serde_json::from_str(&json).expect("the shared fixture parses");
        let speculative: EngineSpeculativeConfig =
            serde_json::from_value(section).expect("the shared fixture's section parses");
        assert_eq!(
            speculative.adaptive_verify_widths,
            Some(vec![1, 3]),
            "the fixture's ladder parses"
        );
        assert_eq!(
            speculative.adaptive_verify_min_batch_size,
            Some(2),
            "the fixture's floor parses"
        );
    }

    /// An engine config whose speculative section captures `verify_widths`
    /// and records the adaptive ladder; a `None` skips the key, as an export
    /// without a ladder does.
    fn adaptive_engine_config(
        verify_widths: &[usize],
        ladder: Option<&[usize]>,
        floor: Option<usize>,
    ) -> serde_json::Value {
        let mut engine_config = test_support::engine_config();
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        engine_config["speculative"]["verify_widths"] = serde_json::json!(verify_widths);
        if let Some(ladder) = ladder {
            engine_config["speculative"]["adaptive_verify_widths"] = serde_json::json!(ladder);
        }
        if let Some(floor) = floor {
            engine_config["speculative"]["adaptive_verify_min_batch_size"] =
                serde_json::json!(floor);
        }
        engine_config
    }

    /// The validate verdict on an engine config with the adaptive sidecar.
    fn adaptive_validate(
        verify_widths: &[usize],
        ladder: Option<&[usize]>,
        floor: Option<usize>,
    ) -> Result<(), String> {
        let config: EngineConfig =
            serde_json::from_value(adaptive_engine_config(verify_widths, ladder, floor))
                .expect("parse the adaptive sidecar");
        config.validate()
    }

    /// A ladder that is not strictly ascending refuses the load.
    #[test]
    fn refuses_a_non_ascending_adaptive_ladder() {
        let err = adaptive_validate(&[1, 2, 3], Some(&[2, 1, 3]), None)
            .expect_err("a non-ascending ladder must refuse");
        assert!(err.contains("strictly ascending"), "{err}");
    }

    /// A ladder that does not end at K refuses the load.
    #[test]
    fn refuses_an_adaptive_ladder_that_misses_k() {
        let err = adaptive_validate(&[1, 2, 3], Some(&[1, 2]), None)
            .expect_err("a ladder short of K must refuse");
        assert!(err.contains("ending at K"), "{err}");
    }

    /// A one-width `[K]` ladder refuses the load: it never narrows, so its
    /// boot sweep can only re-time K. Leave the key absent to verify K at
    /// every batch size.
    #[test]
    fn refuses_a_degenerate_one_width_adaptive_ladder() {
        let err =
            adaptive_validate(&[3], Some(&[3]), None).expect_err("a one-width ladder must refuse");
        assert!(err.contains("never narrows"), "{err}");
    }

    /// A ladder width past K refuses the load.
    #[test]
    fn refuses_an_adaptive_width_past_k() {
        let err = adaptive_validate(&[1, 2, 3], Some(&[1, 2, 5]), None)
            .expect_err("a width past K must refuse");
        assert!(err.contains("ending at K"), "{err}");
    }

    /// A ladder width the artifact does not capture refuses the load.
    #[test]
    fn refuses_an_adaptive_ladder_outside_the_captured_widths() {
        let err = adaptive_validate(&[3], Some(&[1, 3]), None)
            .expect_err("an uncaptured ladder width must refuse");
        assert!(err.contains("does not capture"), "{err}");
    }

    /// A floor of 0 refuses the load.
    #[test]
    fn refuses_a_zero_adaptive_floor() {
        let err = adaptive_validate(&[1, 3], Some(&[1, 3]), Some(0))
            .expect_err("a zero floor must refuse");
        assert!(err.contains("floors nothing"), "{err}");
    }

    /// A floor without a ladder refuses the load.
    #[test]
    fn refuses_an_adaptive_floor_without_a_ladder() {
        let err = adaptive_validate(&[1, 2, 3], None, Some(4))
            .expect_err("a floor without a ladder must refuse");
        assert!(err.contains("needs adaptive_verify_widths"), "{err}");
    }

    /// The prefill context parallel record reads as MAX writes it, reads
    /// `None` when absent or null, and refuses an unknown field.
    #[test]
    fn reads_the_prefill_context_parallel_record() {
        let mut engine_config = test_support::engine_config();
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse without the record");
        assert_eq!(config.prefill_context_parallel, None);

        engine_config["prefill_context_parallel"] = serde_json::Value::Null;
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse a null record");
        assert_eq!(config.prefill_context_parallel, None);

        engine_config["prefill_context_parallel"] = serde_json::json!({
            "min_step_tokens": 7168,
            "min_rows_per_request": 8,
            "max_batch_context": 262_144,
        });
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse the record");
        assert_eq!(
            config.prefill_context_parallel,
            Some(PrefillContextParallel {
                min_step_tokens: 7168,
                min_rows_per_request: 8,
                max_batch_context: 262_144,
            })
        );

        engine_config["prefill_context_parallel"]["bogus"] = 1.into();
        let err = serde_json::from_value::<EngineConfig>(engine_config)
            .expect_err("an unknown field must refuse");
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    /// A DCP spec artifact with `mixed_verify_width` set records and parses:
    /// the width rides the `verify_takes_prefill_rows` fact the adapter
    /// records, and the pair is refused only when the fact is false. The
    /// schema is pinned at a DCP layout — the `parallel` section carries a
    /// `dcp` degree — so the record is read as a DCP export writes it.
    #[test]
    fn reads_a_dcp_spec_artifact_with_a_mixed_verify_width() {
        let mut engine_config = test_support::engine_config();
        engine_config["devices"] = test_support::gpus(8);
        engine_config["parallel"] = serde_json::json!(
            {"dp": 1, "tp": 8, "ep": 1, "dcp": 8, "pcp": 1, "dcp_interleave": 1}
        );
        engine_config["speculative"] = test_support::speculative("greedy", "argmax");
        engine_config["speculative"]["mixed_verify_width"] = 2.into();
        engine_config["speculative"]["verify_takes_prefill_rows"] = true.into();
        let config: EngineConfig =
            serde_json::from_value(engine_config.clone()).expect("parse the DCP record");
        assert_eq!(config.validate(), Ok(()));
        let spec = config.speculative.as_ref().expect("speculative section");
        assert_eq!(spec.mixed_verify_width, Some(2));
        assert!(spec.verify_takes_prefill_rows);

        engine_config["speculative"]["verify_takes_prefill_rows"] = false.into();
        let config: EngineConfig =
            serde_json::from_value(engine_config).expect("parse the refusal twin");
        let why = config.validate().expect_err("the width needs the fact");
        assert!(why.contains("takes prefill rows"), "{why}");
    }
}
