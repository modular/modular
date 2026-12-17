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
//! Overlap-scheduling GPU state and executor extension for `engine-rt`.
//!
//! Holds the helper MEF handles the device-resident future-token pipeline
//! dispatches: the plain-decode chain's token feed ([`PlainChain`]), or
//! `update_cache_lengths`, `realize_drafts` and `realize_spec_tokens` on the
//! spec path.
//!
//! # Initialization validation
//!
//! [`OverlapGpuState::new`] runs at the end of `Executor::initialize()`
//! when `config.overlap_enabled = true`. It aborts early with a clear error if
//! the sampler is host argmax (overlap requires a sampler MEF) or if a helper
//! MEF a launch path dispatches is missing. A missing helper is a
//! misconfiguration, so it is a hard error rather than a silent fallback; to run
//! synchronous decode, set `overlap_enabled = false`.
//!
//! # Stream-ordering invariants
//!
//! Every helper dispatch runs on the **compute stream**, so same-stream FIFO
//! ordering guarantees step N's writes land before step N+1 reads them. No
//! separate feedback-write-completion event is required.

// `new` is long because it builds the full overlap GPU state in one place.
#![allow(clippy::too_many_lines)]

use std::collections::HashMap;

use engine_core::{
    Config, ModelParams, RuntimeBridge as RuntimeBridgeTrait, SamplerSource,
    capi_handle::{CompiledModelHandle, ModelHandle},
};
use engine_spec_step::SpecStepError;
use tracing::{info, warn};

use crate::{
    helper_signature,
    spec_feed::{FeedLayout, FeedModel},
    step_chain::StepChain,
};

/// The registry's plain-decode chain: the overlap chain its sampled steps
/// launch on, and the token feed (`realize_future_tokens_inplace`) that
/// writes each continuing row's sampled token into the staged token input,
/// eager or captured alike. The registry's host stages each row's cache
/// length counting its token in flight, so the feed writes tokens only.
pub struct PlainChain {
    pub chain: StepChain,
    pub feed: FeedModel,
}

/// The throttled counter behind an overlapped launch's refusal reasons.
/// Shared by every adapter whose overlap launch can refuse, so the counting
/// and the log cadence cannot drift between them.
#[derive(Default)]
pub struct OverlapRefusals {
    counts: HashMap<&'static str, u64>,
}

impl OverlapRefusals {
    /// Counts `reason` under `route` and logs it at its 1st, 2nd, 4th, ...
    /// refusal, so a reason that recurs every step stays visible without
    /// flooding the log.
    pub fn refuse(&mut self, route: &str, reason: &'static str) -> SpecStepError {
        let count = self.counts.entry(reason).or_default();
        *count += 1;
        if count.is_power_of_two() {
            tracing::warn!(reason, count = *count, "{route} overlap launch refused");
        }
        SpecStepError::BackendUnavailable
    }

    /// How many times `reason` has refused.
    #[must_use]
    pub fn count(&self, reason: &'static str) -> u64 {
        self.counts.get(reason).copied().unwrap_or(0)
    }
}

/// GPU-side state for the overlap future-token pipeline.
pub struct OverlapGpuState {
    /// The plain-decode chain and its feed. `Some` exactly when spec is off:
    /// the fused spec graph's rows are fed by the spec helpers below.
    pub plain: Option<PlainChain>,

    /// Helper MEF for the spec-overlap variable-accept cache bump:
    /// adds the previous spec step's `num_accepted + 1` (device output0) to each
    /// re-dispatched row's `cache_lengths`, scattered by `prev_to_curr_map`.
    /// `Some` only on the spec-overlap path (`spec.enabled && k > 0`).
    pub update_cache_lengths: Option<ModelHandle>,

    /// Helper MEF for the spec-overlap draft flow-back: row-scatters
    /// the previous spec step's `next_draft_tokens` (device output2, `[batch,k]`)
    /// into the current step's draft-token input. `Some` only on the spec-overlap
    /// path.
    pub realize_drafts: Option<ModelHandle>,

    /// Helper MEF for the spec-overlap bonus-token flow-back: scatters the
    /// previous spec step's `next_tokens` (device output1, int32) into the
    /// current step's int64 token input. `Some` only on the spec-overlap path.
    pub realize_spec_tokens: Option<ModelHandle>,

    /// Helper MEF for the CAPTURED spec-overlap feed: one dispatch that writes
    /// the previous spec step's bonus token, drafts, and per-device
    /// `cache_lengths` bump directly into the captured spec input map's own
    /// buffers. Loaded under spec overlap when graph capture requires it or
    /// an eager adapter requests the device-major feed by supplying its path.
    ///
    /// It replaces the three functional helpers above rather than joining them:
    /// a replay cannot have an input slot rewired to a helper's fresh output, so
    /// the feed has to land in place, and fusing the four dispatches into one
    /// keeps the feed's host cost below the step time overlap is reclaiming.
    pub spec_realize_inplace: Option<ModelHandle>,

    /// Helper MEF for a mixed step's device feed: the in-place feed above, with
    /// the bonus token scattered to each row's token offset instead of its index.
    pub spec_realize_mixed_inplace: Option<ModelHandle>,

    /// Keepalive for the compiled artifacts behind the spec helpers. The
    /// `ModelHandle`s are initialized from these compiled models; they must
    /// outlive the model handles (mirrors `GPUSampler`).
    _update_cache_lengths_compiled: Option<CompiledModelHandle>,
    _realize_drafts_compiled: Option<CompiledModelHandle>,
    _realize_spec_tokens_compiled: Option<CompiledModelHandle>,
    /// Kept for the arity check in `Executor::initialize`, not only as a
    /// keepalive: a `spec_realize_inplace` built for the wrong `--tp` /
    /// `--kv-groups` writes a correct-looking subset of the destinations, so the
    /// mismatch has to be caught at startup rather than in the output.
    spec_realize_inplace_compiled: Option<CompiledModelHandle>,
    spec_realize_mixed_inplace_compiled: Option<CompiledModelHandle>,
}

/// Whether the spec feed MEF in `bytes` declares a submodel called `name`.
/// A MEF names each submodel's init and exec entry points after it.
fn declares_submodel(bytes: &[u8], name: &str) -> bool {
    ["$init", "$exec"].iter().any(|entry| {
        let needle = format!("{name}{entry}");
        bytes
            .windows(needle.len())
            .any(|window| window == needle.as_bytes())
    })
}

/// Drops a spec feed that `overlap_helpers::fill` found beside the model when
/// it is built for another geometry than `model` is served with. Runs at
/// startup, before the weights load: the executor's own check comes after the
/// upload, and nobody asked for this file, so it must not end the boot there.
/// A feed named by flag is left for that check. With the path emptied, a
/// capture boot is refused at startup for the missing feed and any other boot
/// serves without it.
pub fn drop_foreign_auto_feed(config: &mut Config, model: &ModelParams) {
    if !config.overlap_spec_feed_auto {
        return;
    }
    let path = config.overlap_spec_realize_inplace_mef_path.clone();
    // An unreadable file is left for the load, which names it.
    let Ok(bytes) = std::fs::read(&path) else {
        return;
    };
    let geometry = spec_feed_geometry(
        config,
        model,
        config.effective_device_ordinals().len(),
        config.per_row_verify_in_effect(),
    );
    // A feed built before the `_narrow` ABI serves only an engine that
    // verifies every proposed draft.
    let serves = declares_submodel(&bytes, &geometry.submodel)
        || (!config.narrows_decode_verify()
            && legacy_spec_feed_submodel_name(&geometry.submodel)
                .is_some_and(|legacy| declares_submodel(&bytes, legacy)));
    if !serves {
        warn!(
            path,
            submodel = geometry.submodel,
            "the overlap spec feed found beside the model is built for another geometry; \
             not using it (rebuild it with {})",
            geometry.rebuild
        );
        config.overlap_spec_realize_inplace_mef_path.clear();
        config.overlap_spec_feed_auto = false;
    }
}

/// Submodel name `gen_overlap_helpers` gives the captured spec feed built for
/// `n_devices` tensor-parallel shards and `kv_groups` KV-cache groups.
///
/// The geometry is in the name because it is not in the arity: the two counts
/// enter the input layout only as a product (`2 + kv_groups * n_devices`
/// destinations plus four fixed inputs), so `--tp 2 --kv-groups 1` and
/// `--tp 1 --kv-groups 2` declare identical input lists while placing the cache
/// destinations on different devices and grouping them differently. Matching the
/// name is what lets the engine reject a helper whose count agrees by accident.
///
/// The `_narrow` suffix marks the build whose previous drafts take their own
/// width, so a step can verify fewer drafts than the one before proposed;
/// [`legacy_spec_feed_submodel_name`] strips it for a helper built before.
///
/// Must stay in step with `spec_realize_inplace_graph_name` in
/// `max/python/max/_artifact/overlap_helpers.py`.
#[must_use]
pub fn spec_realize_inplace_submodel_name(n_devices: usize, kv_groups: usize) -> String {
    format!("spec_realize_inplace_tp{n_devices}_kv{kv_groups}{SPEC_FEED_NARROW_SUFFIX}")
}

/// [`spec_realize_inplace_submodel_name`] for the build that also advances
/// the verify step's 3-axis (M-RoPE) positions, one destination more.
#[must_use]
pub fn spec_realize_inplace_positions_submodel_name(n_devices: usize, kv_groups: usize) -> String {
    format!("spec_realize_inplace_tp{n_devices}_kv{kv_groups}_positions{SPEC_FEED_NARROW_SUFFIX}")
}

const SPEC_FEED_NARROW_SUFFIX: &str = "_narrow";

/// Inputs `spec_realize_inplace` declares regardless of geometry: the device-0
/// token and draft destinations, plus the previous step's three outputs and the
/// row remap. The per-shard `cache_lengths` destinations are on top of these.
pub const SPEC_FEED_FIXED_INPUTS: usize = 6;

/// The extra inputs a spec feed declares past the fixed ones when the
/// boot verifies per row: the scores destination and their previous-step
/// source.
#[must_use]
pub fn spec_feed_extra_inputs(per_row: bool) -> usize {
    2 * usize::from(per_row)
}

/// The name suffix a per-row boot's shared-cache feed carries: the
/// `_scores` scatter, matching the Python builder's name.
#[must_use]
fn scores_suffix(per_row: bool) -> &'static str {
    if per_row { "_scores" } else { "" }
}

/// The submodel name a per-row boot demands of its in-place feed helper:
/// the `_scores` scatter.
#[must_use]
pub fn spec_feed_submodel_name(per_row: bool, dp: usize, kv_groups: usize) -> String {
    if per_row {
        spec_realize_inplace_dp_i32drafts_scores_submodel_name(dp, kv_groups)
    } else {
        spec_realize_inplace_dp_i32drafts_submodel_name(dp, kv_groups)
    }
}

/// The submodel name a per-row boot demands of its mixed feed helper:
/// the `_scores` scatter.
#[must_use]
pub fn spec_mixed_feed_submodel_name(per_row: bool, dp: usize, kv_groups: usize) -> String {
    if per_row {
        spec_realize_mixed_inplace_dp_i32drafts_scores_submodel_name(dp, kv_groups)
    } else {
        spec_realize_mixed_inplace_dp_i32drafts_submodel_name(dp, kv_groups)
    }
}

/// What the in-place spec feed has to be built for, to serve `config` and
/// `model` over `n_devices`: the submodel name the engine looks it up by, the
/// input count that name must declare, and the command that rebuilds it.
pub struct SpecFeedGeometry {
    pub submodel: String,
    pub expected: usize,
    pub rebuild: String,
    pub kv_groups: usize,
    /// The replica count whose row bounds the build takes after the row map,
    /// `None` for the tensor-parallel build, which takes none.
    pub replica_bounds: Option<usize>,
}

/// The geometry `config` and `model` serve over `n_devices`. `per_row_verify`
/// demands the build that scatters the previous step's draft scores beside
/// its drafts, whose name and arity carry the pair.
#[must_use]
pub fn spec_feed_geometry(
    config: &Config,
    model: &ModelParams,
    n_devices: usize,
    per_row_verify: bool,
) -> SpecFeedGeometry {
    let dspark = config.spec_capabilities(model).backend()
        == engine_core::model_registry::SpecBackend::MiniMaxM3Dspark;
    // The destinations are one per KV *record*, which is one per
    // `kv_cache_configs` group that owns one: a quantization scales
    // group folds into its owner's record, so a helper built for the
    // records is the one the adapter stages.
    let backend = config.spec_declared_backend(model);
    let kv_groups = if dspark {
        1
    } else if backend == engine_core::model_registry::SpecBackend::Block {
        model
            .input_slots
            .kv_record_groups(model.kv_cache_configs.len())
    } else {
        model.kv_cache_configs.len()
    };
    let dp = model.data_parallel_degree();
    let m3 = config.shares_spec_cache_lengths(model);
    // A DP block export splits its rows across attention replicas, so
    // its feed takes the DP build of the block path's helper: the
    // destinations keep the TP order, and one more input follows the
    // row mapping — the CPU replica bounds each device's increment is
    // sliced by.
    let block_dp = !m3 && dp > 1 && backend == engine_core::model_registry::SpecBackend::Block;
    // A per-row verify boot's feed scatters the previous step's draft
    // scores beside its drafts.
    let per_row_scores = m3 && per_row_verify;
    // Tokens, drafts, the cache lengths (one per device for M3,
    // one per group per device for the block builds), three
    // previous outputs, the row mapping and the replica bounds; the
    // per-row pair adds the scores destination and its source.
    let expected = if m3 {
        2 + n_devices + 5 + spec_feed_extra_inputs(per_row_scores)
    } else if block_dp {
        SPEC_FEED_FIXED_INPUTS + kv_groups * n_devices + 1 + spec_feed_extra_inputs(per_row_scores)
    } else {
        SPEC_FEED_FIXED_INPUTS + kv_groups * n_devices
    };
    let submodel = if m3 {
        format!(
            "m3_dp{dp}_spec_realize_inplace{}",
            scores_suffix(per_row_scores)
        )
    } else if block_dp {
        spec_realize_inplace_dp_submodel_name(dp, kv_groups)
    } else {
        spec_realize_inplace_submodel_name(n_devices, kv_groups)
    };
    let rebuild = if m3 {
        format!(
            "gen_overlap_helpers --m3-dp {dp}{}",
            if per_row_scores {
                " --draft-scores"
            } else {
                ""
            }
        )
    } else if block_dp {
        format!("gen_overlap_helpers --dp {dp} --tp {n_devices} --kv-groups {kv_groups}")
    } else {
        format!("gen_overlap_helpers --tp {n_devices} --kv-groups {kv_groups}")
    };
    SpecFeedGeometry {
        submodel,
        expected,
        rebuild,
        kv_groups,
        replica_bounds: (m3 || block_dp).then_some(dp.max(1)),
    }
}

/// The name a helper built before the `_narrow` ABI declares for the same
/// geometry: its previous and current drafts share one width, so it serves
/// only an engine that verifies every proposed draft.
#[must_use]
pub fn legacy_spec_feed_submodel_name(submodel: &str) -> Option<&str> {
    submodel.strip_suffix(SPEC_FEED_NARROW_SUFFIX)
}

/// Submodel name `gen_overlap_helpers --dp <dp>` gives the captured spec feed
/// built for a data-parallel export: `dp` attention replicas over
/// `n_devices` devices, `kv_groups` KV-cache groups.
///
/// The DP build keeps the TP build's destination order and takes one input
/// more, so at a shared device count the two input lists differ by exactly
/// that input — the CPU replica bounds the per-replica increments are
/// sliced by — while the destinations themselves are shaped by one
/// replica's rows rather than the global batch. The name carries the one
/// count the input list cannot, so the engine can reject a DP MEF handed
/// to a TP boot and the reverse.
///
/// Must stay in step with `spec_realize_inplace_dp_graph_name` in
/// `max/python/max/_artifact/overlap_helpers.py`.
#[must_use]
pub fn spec_realize_inplace_dp_submodel_name(dp: usize, kv_groups: usize) -> String {
    format!("spec_realize_inplace_dp{dp}_kv{kv_groups}{SPEC_FEED_NARROW_SUFFIX}")
}

/// Submodel name `gen_overlap_helpers --dp <dp> --next-draft-dtype int32`
/// gives the captured spec feed for a model whose fused graph emits its
/// `next_draft_tokens` as int32. The draft
/// dtype is invisible in the input list, so it is spelled into the name: an
/// int64-draft helper handed to such a boot declares the same inputs and
/// would feed the drafts wrong, so the name is what fails it at startup.
///
/// Must stay in step with `spec_realize_inplace_dp_graph_name` in
/// `max/python/max/_artifact/overlap_helpers.py`.
#[must_use]
pub fn spec_realize_inplace_dp_i32drafts_submodel_name(dp: usize, kv_groups: usize) -> String {
    format!("spec_realize_inplace_dp{dp}_kv{kv_groups}_i32drafts{SPEC_FEED_NARROW_SUFFIX}")
}

/// Submodel name `gen_overlap_helpers --dp <dp> --next-draft-dtype int32` gives
/// the mixed step's feed. Must stay in step with
/// `spec_realize_mixed_inplace_graph_name` in `max/python/max/_artifact/overlap_helpers.py`.
#[must_use]
pub fn spec_realize_mixed_inplace_dp_i32drafts_submodel_name(
    dp: usize,
    kv_groups: usize,
) -> String {
    format!("spec_realize_mixed_inplace_dp{dp}_kv{kv_groups}_i32drafts")
}

/// Submodel name `gen_overlap_helpers --dp <dp> --next-draft-dtype int32
/// --draft-scores` gives the per-row verify boot's captured spec feed; the
/// name is what fails a helper built without the flag at startup. Must stay
/// in step with `spec_realize_inplace_dp_graph_name` in
/// `max/python/max/_artifact/overlap_helpers.py`.
#[must_use]
pub fn spec_realize_inplace_dp_i32drafts_scores_submodel_name(
    dp: usize,
    kv_groups: usize,
) -> String {
    format!("spec_realize_inplace_dp{dp}_kv{kv_groups}_i32drafts_scores{SPEC_FEED_NARROW_SUFFIX}")
}

/// Submodel name `gen_overlap_helpers --dp <dp> --next-draft-dtype int32
/// --draft-scores` gives the per-row boot's mixed feed. Must stay in step
/// with `spec_realize_mixed_inplace_graph_name` in
/// `max/python/max/_artifact/overlap_helpers.py`.
#[must_use]
pub fn spec_realize_mixed_inplace_dp_i32drafts_scores_submodel_name(
    dp: usize,
    kv_groups: usize,
) -> String {
    format!("spec_realize_mixed_inplace_dp{dp}_kv{kv_groups}_i32drafts_scores")
}

impl OverlapGpuState {
    /// Checks a model-specific feed ABI before enabling its positional wiring.
    ///
    /// `None` when the MEF is not loaded, declares no submodel of that name (a
    /// helper built for a different `--tp` / `--kv-groups`), or cannot be
    /// introspected.
    #[must_use]
    pub fn spec_realize_named_input_count(&self, submodel: &str) -> Option<usize> {
        Self::spec_realize_named_input_count_in(
            self.spec_realize_inplace_compiled.as_ref(),
            submodel,
        )
    }

    /// [`Self::spec_realize_named_input_count`] for the mixed feed's MEF, whose
    /// destinations match the decode feed's and whose input list is one longer.
    #[must_use]
    pub fn spec_realize_mixed_named_input_count(&self, submodel: &str) -> Option<usize> {
        Self::spec_realize_named_input_count_in(
            self.spec_realize_mixed_inplace_compiled.as_ref(),
            submodel,
        )
    }

    fn spec_realize_named_input_count_in(
        compiled: Option<&CompiledModelHandle>,
        submodel: &str,
    ) -> Option<usize> {
        crate::spec_feed::spec_realize_named_input_count(compiled, submodel)
    }
}

/// Loads the helper at `path` and checks it is the graph `signature` names.
fn load_checked(
    rt: &mut dyn RuntimeBridgeTrait,
    path: &str,
    signature: &helper_signature::HelperSignature,
) -> Result<CompiledModelHandle, String> {
    let compiled = rt.try_load_mef(path)?;
    helper_signature::check(rt, &compiled, path, signature)?;
    Ok(compiled)
}

impl OverlapGpuState {
    /// Allocate the slot buffers and validate overlap preconditions.
    ///
    /// Returns `Ok(Some(state))` when overlap is enabled and validated.
    /// Returns `Ok(None)` when `config.overlap_enabled = false`.
    /// Returns `Err(msg)` when a hard incompatibility is detected or a helper
    /// does not load.
    pub fn new(config: &Config, rt: &mut dyn RuntimeBridgeTrait) -> Result<Option<Self>, String> {
        if !config.overlap_enabled {
            return Ok(None);
        }

        // ---- Hard incompatibility checks ------------------------------------

        // Plain-decode overlap chains an external GPU sampler off the forward, so
        // host argmax is incompatible. Spec overlap needs no external sampler
        // (the fused spec MEF samples internally), so this applies only when
        // spec is off.
        if config.sampler_source == SamplerSource::HostArgmax && !config.spec.enabled {
            return Err("overlap_enabled = true requires a sampler MEF; \
                 host argmax is incompatible (host D2H read re-serializes the loop). \
                 Pass --sampler <mef> or disable overlap."
                .to_owned());
        }

        // ---- Plain-decode feed (DISTINF-146) -------------------------------
        //
        // The plain-decode chain feeds every continuing row through the
        // in-place token feed, so plain overlap without it is a hard error
        // rather than a silent degrade to synchronous decode. A spec run
        // never takes that chain.
        let plain = if config.spec.enabled {
            None
        } else {
            let path = config.overlap_realize_inplace_mef_path.trim();
            if path.is_empty() {
                return Err("overlap_enabled = true requires \
                     overlap_realize_inplace_mef_path. Build it with \
                     tools/GenOverlapHelpers.py (--realize-inplace-output), or set \
                     overlap_enabled = false."
                    .to_owned());
            }
            let compiled = load_checked(rt, path, &helper_signature::REALIZE_INPLACE)?;
            info!(path, "overlap: in-place decode-feedback helper MEF loaded");
            Some(PlainChain {
                chain: StepChain::new(),
                feed: FeedModel::from_compiled(rt, compiled, FeedLayout::Tokens)?,
            })
        };

        // ---- Spec-overlap helper MEFs ---------------------------
        //
        // The spec path needs two MORE device-feed helpers than plain decode:
        // `update_cache_lengths` (variable-accept cache bump) and
        // `realize_drafts` (draft flow-back). They are MANDATORY only when both
        // overlap AND spec are enabled; a plain-decode overlap run never loads
        // them. Mirror the scatter/gather/realize mandate: hard-error rather
        // than silently re-serialize the spec path.
        let (
            update_cache_lengths,
            realize_drafts,
            realize_spec_tokens,
            update_cache_lengths_compiled,
            realize_drafts_compiled,
            realize_spec_tokens_compiled,
        ) = if config.spec.enabled && config.spec.k > 0 {
            let update_path = config.overlap_update_cache_lengths_mef_path.trim();
            let drafts_path = config.overlap_realize_drafts_mef_path.trim();
            let spec_tokens_path = config.overlap_realize_spec_tokens_mef_path.trim();
            if update_path.is_empty() || drafts_path.is_empty() || spec_tokens_path.is_empty() {
                return Err(format!(
                    "overlap_enabled = true with spec.enabled = true requires \
                     overlap_update_cache_lengths_mef_path, \
                     overlap_realize_drafts_mef_path AND \
                     overlap_realize_spec_tokens_mef_path (spec-overlap \
                     device-feed helpers are mandatory). Build them with \
                     tools/GenOverlapHelpers.py, or disable overlap/spec. \
                     (update set: {}, drafts set: {}, spec_tokens set: {})",
                    !update_path.is_empty(),
                    !drafts_path.is_empty(),
                    !spec_tokens_path.is_empty(),
                ));
            }
            let update_compiled =
                load_checked(rt, update_path, &helper_signature::UPDATE_CACHE_LENGTHS)?;
            let update_model = Some(rt.try_init_mef(&update_compiled)?);
            let drafts_compiled = load_checked(rt, drafts_path, &helper_signature::REALIZE_DRAFTS)?;
            let drafts_model = Some(rt.try_init_mef(&drafts_compiled)?);
            let spec_tokens_compiled =
                load_checked(rt, spec_tokens_path, &helper_signature::REALIZE_SPEC_TOKENS)?;
            let spec_tokens_model = Some(rt.try_init_mef(&spec_tokens_compiled)?);
            info!(
                update_cache_lengths = update_path,
                realize_drafts = drafts_path,
                realize_spec_tokens = spec_tokens_path,
                "overlap: spec-overlap helper MEFs loaded"
            );
            (
                update_model,
                drafts_model,
                spec_tokens_model,
                Some(update_compiled),
                Some(drafts_compiled),
                Some(spec_tokens_compiled),
            )
        } else {
            (None, None, None, None, None, None)
        };

        // TP overlap needs the device-major feed even on an eager adapter.
        // Capture also requires it because replay cannot rewire input slots.
        let (spec_realize_inplace, spec_realize_inplace_compiled) = if config.spec.enabled
            && config.spec.k > 0
            && (config.enable_graph_capture
                || !config
                    .overlap_spec_realize_inplace_mef_path
                    .trim()
                    .is_empty())
        {
            let path = config.overlap_spec_realize_inplace_mef_path.trim();
            if path.is_empty() {
                return Err(
                    "overlap_enabled = true with spec.enabled = true and graph capture \
                         requires overlap_spec_realize_inplace_mef_path (a replay's inputs \
                         must be fed in place). Build it with tools/GenOverlapHelpers.py \
                         --tp <devices> --kv-groups <groups>, pass --no-device-graph-capture, \
                         or set overlap_enabled = false."
                        .to_owned(),
                );
            }
            let compiled = rt.try_load_mef(path)?;
            let model = Some(rt.try_init_mef(&compiled)?);
            info!(
                spec_realize_inplace = path,
                "overlap: in-place spec feed MEF loaded"
            );
            (model, Some(compiled))
        } else {
            (None, None)
        };

        Ok(Some(Self {
            plain,
            update_cache_lengths,
            realize_drafts,
            realize_spec_tokens,
            spec_realize_inplace,
            spec_realize_mixed_inplace: None,
            _update_cache_lengths_compiled: update_cache_lengths_compiled,
            _realize_drafts_compiled: realize_drafts_compiled,
            _realize_spec_tokens_compiled: realize_spec_tokens_compiled,
            spec_realize_inplace_compiled,
            spec_realize_mixed_inplace_compiled: None,
        }))
    }

    /// Load the mixed step's feed MEF. The caller decides whether a boot arms
    /// it; once asked for, an unset path is a configuration error.
    pub fn load_mixed_spec_feed(
        &mut self,
        config: &Config,
        rt: &mut dyn RuntimeBridgeTrait,
    ) -> Result<(), String> {
        let path = config.overlap_spec_realize_mixed_inplace_mef_path.trim();
        if path.is_empty() {
            return Err("overlap_mixed_batches = true requires \
                 overlap_spec_realize_mixed_inplace_mef_path: a mixed step's rows do \
                 not all carry one token, so its feed scatters the bonus token to each \
                 row's offset. Build it with tools/GenOverlapHelpers.py --dp <replicas> \
                 --tp <devices> --kv-groups <groups> --next-draft-dtype int32, or set \
                 overlap_mixed_batches = false."
                .to_owned());
        }
        let compiled = rt.try_load_mef(path)?;
        self.spec_realize_mixed_inplace = Some(rt.try_init_mef(&compiled)?);
        self.spec_realize_mixed_inplace_compiled = Some(compiled);
        info!(
            spec_realize_mixed_inplace = path,
            "overlap: in-place mixed spec feed MEF loaded"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use engine_core::Config;

    use super::{
        drop_foreign_auto_feed, legacy_spec_feed_submodel_name, spec_feed_extra_inputs,
        spec_feed_geometry, spec_realize_inplace_dp_i32drafts_submodel_name,
        spec_realize_inplace_dp_submodel_name, spec_realize_inplace_submodel_name,
    };

    /// The engine rebuilds this name from the geometry it is serving and the
    /// generator bakes it into the artifact, so the two spellings are one ABI.
    /// A change here is a deliberate break that must land with
    /// `spec_realize_inplace_graph_name` in `max/python/max/_artifact/overlap_helpers.py`.
    #[test]
    fn spec_feed_submodel_name_matches_the_generator() {
        assert_eq!(
            spec_realize_inplace_submodel_name(2, 2),
            "spec_realize_inplace_tp2_kv2_narrow",
        );
        assert_eq!(
            legacy_spec_feed_submodel_name(&spec_realize_inplace_submodel_name(2, 2)),
            Some("spec_realize_inplace_tp2_kv2"),
        );
        // The pair an input-count check cannot separate: same eight inputs,
        // different device placement and grouping, different names.
        assert_ne!(
            spec_realize_inplace_submodel_name(2, 1),
            spec_realize_inplace_submodel_name(1, 2),
        );
    }

    /// Same ABI, the data-parallel build: the name is the only thing that
    /// separates a `--dp 8` helper from the TP8 one its input count nearly
    /// matches. A change here is a deliberate break that must land with
    /// `spec_realize_inplace_dp_graph_name` in `max/python/max/_artifact/overlap_helpers.py`.
    #[test]
    fn dp_spec_feed_submodel_name_matches_the_generator() {
        assert_eq!(
            spec_realize_inplace_dp_submodel_name(8, 3),
            "spec_realize_inplace_dp8_kv3_narrow",
        );
        assert_ne!(
            spec_realize_inplace_dp_submodel_name(8, 3),
            spec_realize_inplace_submodel_name(8, 3),
            "a DP boot and a TP boot at eight devices must demand different MEFs"
        );
        assert_ne!(
            spec_realize_inplace_dp_submodel_name(8, 1),
            spec_realize_inplace_dp_submodel_name(4, 2),
        );
    }

    /// The int32-draft DP build declares the same inputs as the int64 one,
    /// so its name is the only thing an int32-draft boot can demand: a mismatched
    /// helper must fail at startup, not in the feed. A change here is a
    /// deliberate break that must land with
    /// `spec_realize_inplace_dp_graph_name` in
    /// `max/python/max/_artifact/overlap_helpers.py`.
    #[test]
    fn dp_i32drafts_spec_feed_submodel_name_matches_the_generator() {
        assert_eq!(
            spec_realize_inplace_dp_i32drafts_submodel_name(4, 6),
            "spec_realize_inplace_dp4_kv6_i32drafts_narrow",
        );
        assert_ne!(
            spec_realize_inplace_dp_i32drafts_submodel_name(4, 6),
            spec_realize_inplace_dp_submodel_name(4, 6),
            "the draft dtype is invisible in the input list; only the name tells the builds apart"
        );
    }

    fn feed_file(dir: &std::path::Path, submodel: &str) -> String {
        let path = dir.join("feed.mef");
        std::fs::write(&path, format!("{submodel}$init\0{submodel}$exec")).unwrap();
        path.display().to_string()
    }

    fn two_gpu_dspark(path: String, auto: bool) -> Config {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.algorithm = engine_core::config::SpecAlgorithm::Dspark;
        config.device_ordinals = vec![0, 1];
        config.overlap_spec_realize_inplace_mef_path = path;
        config.overlap_spec_feed_auto = auto;
        config
    }

    /// A per-row artifact feed demands the `_scores` pair: a plain count refuses it.
    #[test]
    fn an_artifact_per_row_feed_demands_the_scores_pair() {
        use crate::spec_feed::SpecFeed;
        // The artifact gate pairs by input count: the `_scores` pair's is the plain build's
        // plus the scatter's two; a plain count under the per-row feed refuses.
        let plain_feed = SpecFeed::artifact(3, 1, false);
        let per_row_feed = SpecFeed::artifact(3, 1, true);
        assert_eq!(
            per_row_feed.expected_inputs,
            plain_feed.expected_inputs + spec_feed_extra_inputs(true)
        );
        assert!(per_row_feed.draft_scores && !plain_feed.draft_scores);
        let refused = per_row_feed
            .check(
                |name| (name == "overlap_feed").then_some(plain_feed.expected_inputs),
                false,
            )
            .expect_err("a plain count cannot feed a per-row boot");
        let described = per_row_feed.describe(&refused);
        assert!(
            described.contains("overlap_feed")
                && described.contains(&format!(
                    "not the {} this geometry feeds",
                    per_row_feed.expected_inputs
                )),
            "the refusal names the helper and the count it demands: {described}"
        );
        assert_eq!(
            per_row_feed.check(
                |name| (name == "overlap_feed").then_some(per_row_feed.expected_inputs),
                false,
            ),
            Ok(())
        );
    }

    #[test]
    fn a_tensor_parallel_m31_dspark_feed_is_looked_up_by_one_kv_group() {
        let model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").unwrap();
        let geometry = spec_feed_geometry(&two_gpu_dspark(String::new(), false), &model, 2, false);
        assert_eq!(geometry.kv_groups, 1);
        assert_eq!(geometry.submodel, "spec_realize_inplace_tp2_kv1_narrow");
    }

    #[test]
    fn an_auto_found_feed_for_another_geometry_is_dropped_before_the_weights_load() {
        let dir = std::env::temp_dir().join(format!("overlap-feed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").unwrap();

        // The sparse, indexer and draft caches in the KV tree are not feed
        // destinations: a kv3 build is not the one the engine asks for.
        let wrong = feed_file(&dir, "spec_realize_inplace_tp2_kv3_narrow");
        let mut config = two_gpu_dspark(wrong.clone(), true);
        drop_foreign_auto_feed(&mut config, &model);
        assert!(config.overlap_spec_realize_inplace_mef_path.is_empty());
        assert!(!config.overlap_spec_feed_auto);

        // A feed named by flag keeps its strict check in the executor.
        let mut flagged = two_gpu_dspark(wrong, false);
        drop_foreign_auto_feed(&mut flagged, &model);
        assert!(!flagged.overlap_spec_realize_inplace_mef_path.is_empty());

        let right = feed_file(&dir, "spec_realize_inplace_tp2_kv1_narrow");
        let mut matching = two_gpu_dspark(right.clone(), true);
        drop_foreign_auto_feed(&mut matching, &model);
        assert_eq!(matching.overlap_spec_realize_inplace_mef_path, right);

        // A feed from before the `_narrow` ABI serves an engine that verifies
        // every draft.
        let legacy = feed_file(&dir, "spec_realize_inplace_tp2_kv1");
        let mut old = two_gpu_dspark(legacy.clone(), true);
        drop_foreign_auto_feed(&mut old, &model);
        assert_eq!(old.overlap_spec_realize_inplace_mef_path, legacy);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The `_scores` builds declare two inputs past the plain ones, so their
    /// names are what a per-row verify boot demands and a plain helper fails
    /// at startup. A change here is a deliberate break that must land with
    /// `spec_realize_inplace_dp_graph_name` and
    /// `spec_realize_mixed_inplace_graph_name` in
    /// `max/python/max/_artifact/overlap_helpers.py`.
    #[test]
    fn scores_spec_feed_submodel_names_match_the_generator() {
        use super::{
            spec_realize_inplace_dp_i32drafts_scores_submodel_name,
            spec_realize_mixed_inplace_dp_i32drafts_scores_submodel_name,
        };
        use crate::spec_feed::SpecFeed;
        assert_eq!(
            spec_realize_inplace_dp_i32drafts_scores_submodel_name(4, 6),
            "spec_realize_inplace_dp4_kv6_i32drafts_scores_narrow",
        );
        assert_eq!(
            spec_realize_mixed_inplace_dp_i32drafts_scores_submodel_name(4, 6),
            "spec_realize_mixed_inplace_dp4_kv6_i32drafts_scores",
        );
        // The artifact's one feed role adds the scatter's two inputs over the
        // score-free count.
        let plain = SpecFeed::artifact(3, 1, false);
        let mixed = SpecFeed::artifact(3, 1, true);
        assert_eq!(
            mixed.expected_inputs,
            plain.expected_inputs + spec_feed_extra_inputs(true)
        );
        assert_eq!(mixed.submodel, "overlap_feed");
        assert!(mixed.draft_scores);
        assert_eq!(
            mixed.check(
                |name| (name == "overlap_feed").then_some(mixed.expected_inputs),
                false,
            ),
            Ok(())
        );
    }
}
