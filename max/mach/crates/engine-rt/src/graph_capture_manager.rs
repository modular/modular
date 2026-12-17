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
//! CUDA-graph capture / replay manager for decode-only forward passes.
//!
//! Direct port of `GraphCaptureManager.h` / `GraphCaptureManager.cpp`.
//!
//! During [`warmup`](GraphCaptureManager::warmup) the manager captures
//! one CUDA graph per `(batch_size, per_group_num_partitions)` shape the
//! scheduler can reach at decode time, split further by the split the
//! dense 128-wide decode route picks for itself
//! ([`engine_kv::dispatch::m3_dense_decode_capture_bucket`]) on any model
//! with such a group. Qualified dense MLA also keys HIP's host-derived
//! partition count because the AMD kernel ignores the metadata scalar.
//! A pipeline artifact's fused speculative-decoding graph captures its
//! verify step instead ([`CaptureGeometry::verify_width`]).
//! During serving, the
//! executor calls [`try_replay`](GraphCaptureManager::try_replay)
//! with the current batch: if a matching graph was captured, it replays
//! that graph (eliminating kernel-launch overhead) and returns the
//! captured output map. Prefill batches always miss and fall through
//! to eager `RuntimeBridge::execute_model`.
//!
//! The Rust port deviates from the C++ shape in two ways:
//!
//! * The C++ class stores `RuntimeBridge&`, `PersistentInputMap&`,
//!   `KVCacheManager&` as members; the Rust port passes them at use
//!   time (`warmup` / `try_replay`) instead, so the owning executor
//!   keeps exclusive borrows of those components between steps. Same
//!   pattern that `PersistentInputMap` and `Sampler` settled on.
//! * `llvm::DenseMap<uint64_t, CapturedEntry>` → the shared
//!   `CaptureStore` the speculative adapters retain their units through
//!   (`spec_capture::manager`), keyed by the decode step's shape
//!   (`DecodeKey`) with a per-unit graph key the store mints
//!   (`CaptureStore::mint_graph_key`) as the bridge's graph key.
//!
//! Unit tests cover minted graph keys, synthetic batches, and DP2 capture
//! preparation followed by replay against `FakeBridge`. Output parity and
//! device ordering require GPU validation.

use std::time::{Duration, Instant};

use engine_core::{
    Config, DispatchMetadataField, ModelParams, ReadyBatch, RequestId, RuntimeBridge, SequenceInfo,
    TensorMapHandle, phase, phase::Phase, ready_batch::SpecStepPlan, scope,
};
use engine_kv::CaptureGeometry;
use hashbrown::HashMap;
use smallvec::SmallVec;
use tracing::{debug, error, info, warn};

use crate::{
    kv_leaves::UnifiedKv,
    persistent_input_map::PersistentInputMap,
    spec_capture::{
        Admission, Attempt, LegacyPolicy, OnDemand, SpecCaptureManager, StoreAdmission, UnitKey,
    },
};

/// Bounds native DP2 capture memory; additional split shapes execute eagerly.
const MAX_DP_CAPTURE_ENTRIES: usize = 256;

/// The tag every plain-decode graph key is minted under, distinct from the
/// registry spec adapters' `*_CAPTURE_KEY_*` tags, so a minted key names the
/// surface that captured it.
const PLAIN_DECODE_GRAPH_TAG: u64 = 0x504c_446e_0000_0000;

/// The depth-128 dense kernel sizes its own split, so replay must key it.
/// Data-parallel graphs use a separate key.
#[doc(hidden)]
#[must_use]
pub fn key_carries_m3_dense_split(geometry: &CaptureGeometry) -> bool {
    let groups = &geometry.attention.groups;
    geometry.data_parallel_degree == 1 && groups.iter().any(takes_dense_route)
}

fn takes_dense_route(kv: &engine_core::KVCacheConfig) -> bool {
    let fields = &kv.dispatch_metadata.fields;
    kv.head_dim == 128
        && fields.contains(&DispatchMetadataField::NumPartitions)
        && fields.contains(&DispatchMetadataField::MaxCacheValidLen)
}

/// The dense bucket fields a decode key appends, one per KV group, given
/// each group's dispatch-metadata row: the capped split SM100's dense route
/// picks for itself on the qualifying group, 0 on the rest. The field is the
/// kernel's own split of the staged `MaxCacheValidLen`, read from the staged
/// row: the record's `NumPartitions` is the legacy count, which spans several
/// dense rungs, and no staged field holds the kernel's split. A windowed
/// group's bucket follows its visible keys, as the kernel's `_visible_keys`
/// sizes its ladder.
/// Only meaningful when [`key_carries_m3_dense_split`] holds.
#[doc(hidden)]
#[must_use]
pub fn m3_dense_key_fields(
    geometry: &CaptureGeometry,
    batch_size: usize,
    sm_count: usize,
    metadata_rows: impl IntoIterator<Item = impl AsRef<[i64]>>,
) -> SmallVec<[usize; 6]> {
    dense_key_fields_impl(
        geometry,
        batch_size,
        sm_count,
        metadata_rows,
        engine_kv::dispatch::m3_dense_decode_capture_bucket,
    )
}

/// The key form of [`m3_dense_key_fields`]: each group's bucket as the rank
/// code [`engine_kv::dispatch::m3_dense_capture_key_code`] emits, a small
/// canonical field whatever the device's SM count.
#[doc(hidden)]
#[must_use]
pub fn m3_dense_key_code_fields(
    geometry: &CaptureGeometry,
    batch_size: usize,
    sm_count: usize,
    metadata_rows: impl IntoIterator<Item = impl AsRef<[i64]>>,
) -> SmallVec<[usize; 6]> {
    dense_key_fields_impl(
        geometry,
        batch_size,
        sm_count,
        metadata_rows,
        engine_kv::dispatch::m3_dense_capture_key_code,
    )
}

/// A dense group's key field from `(max_cache_valid_len, sliding_window,
/// batch_size, kv_heads_per_device, sm_count)`.
type DenseEncoder = fn(usize, Option<usize>, usize, usize, usize) -> usize;

fn dense_key_fields_impl(
    geometry: &CaptureGeometry,
    batch_size: usize,
    sm_count: usize,
    metadata_rows: impl IntoIterator<Item = impl AsRef<[i64]>>,
    encode_d128: DenseEncoder,
) -> SmallVec<[usize; 6]> {
    geometry
        .attention
        .groups
        .iter()
        .zip(metadata_rows)
        .map(|(kv, row)| {
            if !kv
                .dispatch_metadata
                .fields
                .contains(&DispatchMetadataField::NumPartitions)
            {
                return 0;
            }
            let len_idx = kv
                .dispatch_metadata
                .fields
                .iter()
                .position(|field| *field == DispatchMetadataField::MaxCacheValidLen)
                .expect("M3 dense capture metadata requires MaxCacheValidLen with NumPartitions");
            let max_cache_valid_len =
                usize::try_from(row.as_ref()[len_idx]).expect("max_cache_valid_len in usize");
            let kv_heads = kv.kv_heads_per_device(geometry.n_devices);
            encode_d128(
                max_cache_valid_len,
                kv.sliding_window(),
                batch_size,
                kv_heads,
                sm_count,
            )
        })
        .collect()
}

/// The cache lengths warmup probes for one reachable `shape`: the shape's own
/// length, and, when the key carries the dense route's split, one more at
/// each length inside the shape's run where that split can change (a
/// multiple of the kernel's keys per partition), so every key the run holds
/// is captured.
#[doc(hidden)]
pub fn decode_probe_lengths(
    geometry: &CaptureGeometry,
    shape: &engine_kv::dispatch::PartitionShape,
) -> impl Iterator<Item = usize> + use<> {
    let mut steps = Vec::new();
    let last = shape
        .max_cache_length
        .min(geometry.max_seq_len.saturating_sub(1));
    if key_carries_m3_dense_split(geometry) {
        let keys_per_partition = geometry
            .attention
            .groups
            .iter()
            .filter(|kv| takes_dense_route(kv))
            .map(|kv| engine_kv::dispatch::dense_keys_per_partition(kv.head_dim))
            .min()
            .expect("the gate found a dense group");
        steps.extend(
            (shape.cache_length + 1..=last).filter(|len| (len + 1) % keys_per_partition == 0),
        );
    }
    std::iter::once(shape.cache_length).chain(steps)
}

/// The partition shapes a warmup probes at `batch_size`, verifying `verify_width`
/// drafts when set.
fn reachable_shapes(
    geometry: &CaptureGeometry,
    sm_count: usize,
    batch_size: usize,
    verify_width: Option<usize>,
) -> Vec<engine_kv::dispatch::PartitionShape> {
    match verify_width {
        None => geometry.reachable_partition_shapes(sm_count, batch_size),
        Some(k) => geometry.reachable_verify_shapes(sm_count, batch_size, k),
    }
}

/// The cache lengths a speculative-decoding warmup probes for `shape`,
/// highest first. A step verifying `k` drafts reaches `k` past a width-one
/// decode, and the export's drafts further, and a step fed under overlap
/// `fed_margin` further still (`UnifiedKvCache::set_fed_margin`), so each
/// probe is the top of a run [`decode_probe_lengths`] starts, less that
/// reach. Probed highest
/// first, each key's capture bakes the largest `max_cache_valid_len` the
/// run reaches.
///
/// Where the capture bakes the context limit instead
/// ([`engine_kv::CaptureQualifiers::pins_cache_bound`]) and the key carries
/// no cache length, the probe's length is immaterial to the graph, so the
/// shape's own length closes the list: a pool too small to hold every row of
/// a wide batch at the top of the context still claims it there, and the
/// batch size captures rather than decoding eager.
fn verify_probe_lengths(
    geometry: &CaptureGeometry,
    shape: &engine_kv::dispatch::PartitionShape,
    k: usize,
    fed_margin: usize,
) -> Vec<usize> {
    let drafts = (geometry.attention.drafts).map_or(0, |drafts| drafts.num_draft_tokens as usize)
        + fed_margin;
    let end = shape
        .max_cache_length
        .min(geometry.max_seq_len.saturating_sub(1));
    let mut probes: Vec<usize> = decode_probe_lengths(geometry, shape)
        .skip(1)
        .map(|start| start - 1)
        .chain(std::iter::once(end))
        .filter(|&top| top >= shape.cache_length)
        .filter_map(|top| top.checked_sub(k + drafts))
        .collect();
    probes.sort_unstable_by(|a, b| b.cmp(a));
    probes.dedup();
    if probe_length_is_immaterial(geometry) && !probes.contains(&shape.cache_length) {
        probes.push(shape.cache_length);
    }
    probes
}

/// Whether a capture over `geometry` records the same graph whatever cache
/// length its probe holds: the host bound is pinned to the context limit
/// ([`capture_host_bound`]), per-row lengths are live device inputs, and
/// the key carries no split a length would move.
fn probe_length_is_immaterial(geometry: &CaptureGeometry) -> bool {
    geometry.qualifiers.pins_cache_bound
        && !geometry.qualifiers.mla_hip_split
        && !key_carries_m3_dense_split(geometry)
}

/// The `max_cache_valid_len` `batch` stages: the furthest any row's
/// attention reads.
fn max_cache_valid_len(batch: &ReadyBatch) -> u32 {
    (batch.kv_inputs.classes.first())
        .and_then(|class| class.max_lengths.get(1).copied())
        .unwrap_or(0)
}

/// Where capture warmup's host time goes outside the captures themselves.
#[derive(Debug, Default)]
struct WarmupTally {
    claims: usize,
    /// Probes not claimed: every key they take was captured already.
    skipped: usize,
    /// Probes the pool could not hold.
    misses: usize,
    /// Probes whose derived key missed the claimed batch's own: the store
    /// is keyed from the claimed key, and every later probe is claimed.
    miskeyed_probes: usize,
    /// Page zeros in the claimed batches' KV ops.
    zero_ops: usize,
    claim_time: Duration,
    ops_time: Duration,
    release_time: Duration,
}

impl WarmupTally {
    /// The claim of one decode probe, then its KV ops, timed and counted:
    /// [`crate::unified_warmup::claim_verify`] of `verify_width` drafts when
    /// decode verifies them, else [`crate::unified_warmup::claim_decode`].
    fn claim(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        batch_size: usize,
        cache_length: usize,
        verify_width: Option<usize>,
        host_cache_bound: Option<u32>,
    ) -> Option<(ReadyBatch, crate::unified_warmup::Claim)> {
        let t = Instant::now();
        let claimed = match verify_width {
            None => crate::unified_warmup::claim_decode_pinned(
                kv,
                &[batch_size],
                cache_length,
                host_cache_bound,
            ),
            Some(k) => crate::unified_warmup::claim_verify_pinned(
                kv,
                batch_size,
                cache_length,
                k,
                host_cache_bound,
            ),
        };
        self.claim_time += t.elapsed();
        let Some((batch, held)) = claimed else {
            self.misses += 1;
            return None;
        };
        self.claims += 1;
        self.zero_ops += (0..batch.kv_steps.len())
            .flat_map(|replica| kv.pending_ops(replica))
            .filter(|o| matches!(o, engine_core::KvOp::Zero { .. }))
            .count();
        let t = Instant::now();
        kv.apply_step_ops(rt, &batch.kv_steps);
        self.ops_time += t.elapsed();
        Some((batch, held))
    }

    fn release(&mut self, kv: &UnifiedKv, held: &crate::unified_warmup::Claim) {
        let t = Instant::now();
        crate::unified_warmup::release(kv, held);
        self.release_time += t.elapsed();
    }
}

/// The `max_cache_valid_len` the first KV class of `batch` stages, when it
/// stages one.
fn max_cache_valid_len_of(batch: &ReadyBatch) -> Option<usize> {
    let class = batch.kv_inputs.classes.first()?;
    class.max_lengths.get(1).map(|&len| len as usize)
}

/// One decode graph's shape: the batch size and the group fields (each
/// keyed group's partition count with the backend split codes behind it, or
/// the data-parallel replica fields that replace them all). The shared
/// [`SpecCaptureManager`] retains the graph under this key, while the bridge
/// captures and replays under the per-unit graph key the store mints, so
/// plain decode and the spec adapters keep their captured graphs in the same
/// store type. Unlike a packed spec-adapter key, it holds any number of group
/// fields: nothing packs it into a `u64`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DecodeKey {
    batch_size: usize,
    fields: SmallVec<[usize; 6]>,
}

impl DecodeKey {
    /// The key of a width-one decode step.
    fn new(batch_size: usize, fields: &[usize]) -> Self {
        Self {
            batch_size,
            fields: SmallVec::from_slice(fields),
        }
    }
}

/// A decode unit replays only the exact shape it was captured at: the
/// plain surface has no coverage, unlike the spec adapters' keys.
impl UnitKey for DecodeKey {}

/// A captured graph entry: the minted graph key the graph was captured
/// under and the output tensor map updated in place by
/// [`CaptureTarget::replay`].
#[derive(Default)]
pub struct CapturedEntry {
    /// The minted graph key the captured graph indexed under.
    pub graph_key: u64,
    /// The output tensor map produced by capture; updated in place by
    /// every successful replay against this entry.
    pub output_map: TensorMapHandle,
    /// The `max_cache_valid_len` the captured batch staged.
    pub max_cache_valid_len: u32,
}

/// A decode step's key resolved against the store: the unit holding the
/// captured graph when one was. `unit` is `None` when the shape was keyed
/// but never captured — the DP cap, or a refusal — so the step runs eager;
/// the unit's minted graph key is read off the store only when a replay
/// actually launches.
#[derive(Clone, Copy)]
pub(crate) struct PreparedReplay {
    /// The store unit captured under the step's key.
    unit: Option<usize>,
}

/// The forward a [`GraphCaptureManager`] captures and replays: the input set
/// it stages batches into, and the model that reads them.
pub trait CaptureTarget {
    /// Stages `batch` into the input set.
    fn stage(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch);

    /// Captures the forward over the input set as staged, under `key`. A null
    /// map when the capture fails.
    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle;

    /// Replays the graph captured under `key` over the input set as staged.
    fn replay(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64);
}

/// The decode graphs a launch replays, whichever boot captured them: the
/// registry's [`GraphCaptureManager`] or the artifact executor's runner. The
/// overlap chains stage a step, then replay through this.
pub trait DecodeReplay {
    /// Replays the graph captured for `batch` over `target`'s inputs as
    /// staged, returning its key; `None` on a miss, which runs eager.
    fn replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut dyn CaptureTarget,
        batch: &ReadyBatch,
    ) -> Option<u64>;

    /// The output map of the capture under `key`, as its last replay left it.
    fn output_map_mut(&mut self, key: u64) -> Option<&mut TensorMapHandle>;
}

impl DecodeReplay for GraphCaptureManager {
    fn replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut dyn CaptureTarget,
        batch: &ReadyBatch,
    ) -> Option<u64> {
        Self::replay(self, rt, target, batch)
    }

    fn output_map_mut(&mut self, key: u64) -> Option<&mut TensorMapHandle> {
        Self::output_map_mut(self, key)
    }
}

/// The registry boot's forward: the bridge's main model.
impl CaptureTarget for PersistentInputMap {
    fn stage(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        self.update_overlap(rt, batch);
    }

    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle {
        rt.capture_graph(batch_id, key, self.map())
    }

    fn replay(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) {
        rt.replay_graph(batch_id, key, self.map());
    }
}

/// Owns the captured-graph cache and runs the warmup / replay logic.
///
/// The captured graphs are units in a `SpecCaptureManager`, keyed by the
/// decode step's [`DecodeKey`] — the manager every registry decode surface
/// holds —
/// and the decisions around them (the refusal record, the on-demand retry,
/// the trim and release path) are the manager's. The
/// plain surface never evicts: nothing here calls the manager's evict in
/// production, so a captured graph stays for the process and a replay's
/// unit index cannot go stale.
///
/// Construct once at engine init; the executor passes the bridge, its
/// [`CaptureTarget`], and the KV cache into [`warmup`](Self::warmup) and
/// [`try_replay`](Self::try_replay) at call time (so the executor retains
/// exclusive ownership of those components between graph operations).
pub struct GraphCaptureManager {
    geometry: CaptureGeometry,
    /// The one capture manager every registry decode surface holds: the
    /// retained graphs and the decisions around them — the refused keys and
    /// the on-demand backoff ladder. The
    /// plain surface never evicts, so its in-flight map stays empty in
    /// production and nothing here calls the manager's evict.
    store: SpecCaptureManager<DecodeKey, CapturedEntry>,
    /// The SM count the KV cache sizes its split-K dispatch for, which the
    /// capture keys depend on; set by [`warmup`](Self::warmup).
    sm_count: usize,
    /// The decode key each captured graph key was captured for, so a graph
    /// key resolves to its unit through the store's exact index.
    keys_by_graph: HashMap<u64, DecodeKey>,
    /// Test hook: perturb every key [`Self::probe_key`] derives, so a test
    /// can drive the derived-versus-claimed check the warmup runs on each
    /// claimed probe.
    #[cfg(test)]
    miskey_probes: bool,
    /// Test hook: derive every probe's key as the first captured unit's, so
    /// a test can drive the debug check on the probes the warmup skips.
    #[cfg(test)]
    alias_probes: bool,
}

impl GraphCaptureManager {
    /// The legacy boot's manager, over `config` and `model`'s registry entry.
    #[must_use]
    pub fn new(config: &Config, model: &ModelParams) -> Self {
        Self::with_geometry(CaptureGeometry::from_registry(config, model))
    }

    /// Construct an empty capture manager. The actual capture happens in
    /// [`warmup`](Self::warmup); until then
    /// [`captured_count`](Self::captured_count) is 0.
    #[must_use]
    pub fn with_geometry(geometry: CaptureGeometry) -> Self {
        let on_demand = if geometry.data_parallel_degree > 1 {
            // A replica's shapes past the warmup ladder capture on demand,
            // retried at each power-of-two miss.
            OnDemand::PowerOfTwo
        } else {
            OnDemand::Never
        };
        if geometry.data_parallel_degree > 1
            && geometry.indexer_capture_bound.is_none()
            && geometry.attention.groups.iter().any(|kv| {
                !kv.dispatch_metadata.unread
                    && kv
                        .dispatch_metadata
                        .fields
                        .contains(&DispatchMetadataField::NumPartitions)
            })
        {
            // The one boot-time signal a DP>1 entry without the indexer
            // bound gets: its keys follow the record over the exact live
            // context, so warmup and the on-demand ladder can mint one
            // graph per context length until the store's cap stops them —
            // where a bound (the context limit an indexer-scratch capture
            // pins to) keys the whole ladder on one value. A plain DP decode
            // capture with no indexer scratch boots here, so a
            // `debug_assert` would refuse it.
            warn!(
                cap = MAX_DP_CAPTURE_ENTRIES,
                "a DP>1 capture with no indexer_capture_bound keys each \
                 graph on the exact live context and can fill the \
                 {}-entry store; set CaptureGeometry::indexer_capture_bound \
                 to key the ladder on one bound",
                MAX_DP_CAPTURE_ENTRIES
            );
        }
        Self {
            geometry,
            // The plain surface answers its own cap (the DP entry bound), so
            // the manager's count cap never binds.
            store: SpecCaptureManager::with_on_demand(LegacyPolicy::new(usize::MAX), on_demand),
            sm_count: 0,
            keys_by_graph: HashMap::new(),
            #[cfg(test)]
            miskey_probes: false,
            #[cfg(test)]
            alias_probes: false,
        }
    }

    /// Number of graphs captured so far (across all batch sizes and
    /// per-group `num_partitions` combinations).
    #[must_use]
    pub fn captured_count(&self) -> usize {
        self.store.len()
    }

    /// The keys of the graphs captured so far, which the runtime holds until
    /// each is released (`RuntimeBridge::release_captured_graph`).
    pub fn captured_keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.store.iter().map(|unit| unit.graph)
    }

    /// How many warmup captures the bridge refused for the eager room.
    #[must_use]
    pub fn refused_count(&self) -> usize {
        self.store.refused_count()
    }

    /// Capture one CUDA graph per decode shape the scheduler can reach. The KV
    /// layer decides which those are, since it owns the dispatch heuristic; see
    /// [`CaptureGeometry::reachable_partition_shapes`]. Each probe batch admits
    /// reserved requests through the same allocator as serving, and releases
    /// them after the capture. Batches go smallest first, and the first
    /// capture the bridge refuses ends the sweep ([`Self::capture_staged`]).
    pub fn warmup(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        kv: &UnifiedKv,
    ) {
        self.warmup_tallied(rt, target, kv);
    }

    /// [`Self::warmup`], returning where its host time went; the
    /// data-parallel ladder tallies nothing.
    #[allow(clippy::too_many_lines)]
    fn warmup_tallied(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        kv: &UnifiedKv,
    ) -> WarmupTally {
        // A warmup scope: it also suppresses phase recording, so the
        // input-staging path this replays once per graph does not land `h2d`
        // samples in detail counters that no batch produced.
        scope!(Phase::CaptureWarmup);
        let max_batch_size = self.geometry.max_batch_size;
        // The cache's count, not the bridge's: the synthetic batches below
        // carry records the cache sized, and the shapes enumerated here have
        // to land on them.
        let sm_count = kv.cache().sm_count();
        self.sm_count = sm_count;
        let num_groups = self.geometry.attention.groups.len();
        let keyed_groups = self
            .geometry
            .attention
            .groups
            .iter()
            .filter(|kv| !kv.dispatch_metadata.unread)
            .count();

        // Warmup dominates engine boot, and the two halves have different
        // fixes: the only lever on capture is capturing fewer graphs, while the
        // per-shape claim and metadata build are host work that can be hoisted.
        let warmup_start = Instant::now();
        let mut capture = Duration::ZERO;
        let mut tally = WarmupTally::default();

        let mut stopped_for_memory = false;
        // Whether a probe's keys are still derived from the KV layer's
        // records to skip claiming it. A derived key that missed the
        // claimed batch's own cannot be trusted to hit the store's keys or
        // to miss another live split's, so the first miss turns this off
        // for the rest of the warmup and every remaining probe is claimed.
        // A model with a sliding-window group claims every probe: a wrong
        // derived key would skip a probe and, in a release build, leave its
        // shape eager with nothing to catch it.
        let mut predict = !self
            .geometry
            .attention
            .groups
            .iter()
            .any(|kv| kv.sliding_window().is_some());
        let host_cache_bound = match capture_host_bound(&self.geometry) {
            Ok(bound) => bound,
            Err(why) => {
                warn!(%why, "skipping graph capture warmup: no indexer bound");
                return tally;
            }
        };
        if self.geometry.data_parallel_degree > 1 {
            // A DP probe's key fields come from the batch's data-parallel
            // splits and live row contexts, which the KV layer's aligned
            // records do not carry, so every probe there is claimed.
            self.warmup_data_parallel(rt, target, kv, warmup_start, host_cache_bound);
            return WarmupTally::default();
        }

        'warmup: for batch_size in 1..=max_batch_size {
            let verify_width = self.geometry.verify_width_at(batch_size);
            for shape in reachable_shapes(&self.geometry, sm_count, batch_size, verify_width) {
                let probes: Vec<usize> = match verify_width {
                    None => decode_probe_lengths(&self.geometry, &shape).collect(),
                    Some(k) => verify_probe_lengths(
                        &self.geometry,
                        &shape,
                        k,
                        kv.cache().fed_margin() as usize,
                    ),
                };
                // A shape's probes mostly share its keys: the dense split a
                // key carries changes at a few of the lengths it probes.
                // While prediction holds, every probe is keyed from the
                // KV layer's own records before any page is claimed, so a
                // probe whose keys are all captured is not claimed.
                for cache_length in probes {
                    let derived =
                        predict.then(|| self.probe_key(kv, batch_size, cache_length, verify_width));
                    if let Some(derived) = derived
                        .as_ref()
                        .filter(|key| self.store.find_exact(key).is_some())
                    {
                        // The claimed-key check below never sees a skipped
                        // probe, so debug builds claim it anyway to catch a
                        // derived key that hits the store by mistake.
                        #[cfg(debug_assertions)]
                        self.check_skipped_probe(
                            kv,
                            derived,
                            batch_size,
                            cache_length,
                            verify_width,
                        );
                        #[cfg(not(debug_assertions))]
                        let _ = derived;
                        tally.skipped += 1;
                        continue;
                    }
                    let Some((batch, held)) = tally.claim(
                        rt,
                        kv,
                        batch_size,
                        cache_length,
                        verify_width,
                        host_cache_bound,
                    ) else {
                        continue;
                    };

                    // The claimed batch's own key is the one a served step
                    // derives, so the store is keyed from it whatever the
                    // records derived for the probe.
                    let key = self.claimed_key(kv, &batch, cache_length, verify_width);
                    // The synthetic batch has to land on the shape it was
                    // built for, or the graph is captured under a key decode
                    // never asks for.
                    assert_eq!(
                        &key.fields[..keyed_groups],
                        shape.per_group_np.as_slice(),
                        "synthetic batch missed shape {:?} at batch_size \
                         {batch_size}, cache_length {cache_length}",
                        shape.per_group_np,
                    );
                    if let Some(derived) = derived.as_ref().filter(|derived| **derived != key) {
                        // A graph under the derived key would never be asked
                        // for by replay, or would collide with another live
                        // split's key: keep the claimed key, and stop
                        // trusting derivation.
                        error!(
                            batch_size,
                            cache_length,
                            shape = ?shape.per_group_np,
                            ?derived,
                            ?key,
                            "capture warmup derived a probe key other than \
                             the claimed batch's own; claiming every probe \
                             from here on"
                        );
                        tally.miskeyed_probes += 1;
                        predict = false;
                    }
                    // Probes that share a key capture once, and a second
                    // warmup captures nothing.
                    let mut stopped = false;
                    if self.store.find_exact(&key).is_none() {
                        let capture_start = Instant::now();
                        stopped = !self.capture_one(rt, target, &key, &batch);
                        capture += capture_start.elapsed();
                    }

                    tally.release(kv, &held);
                    if stopped {
                        stopped_for_memory = !self.store.is_empty();
                        break 'warmup;
                    }
                }
            }
            debug!(
                batch_size,
                secs = warmup_start.elapsed().as_secs_f64(),
                ?tally,
                "capture warmup progress"
            );
        }

        self.record_captured_count();
        info!(
            graphs = self.store.len(),
            batch_sizes = max_batch_size,
            kv_groups = num_groups,
            stopped_for_memory,
            refused = self.refused_count(),
            warmup_secs = warmup_start.elapsed().as_secs_f64(),
            capture_secs = capture.as_secs_f64(),
            ?tally,
            "graph capture warmup complete",
        );
        tally
    }

    /// Capture the data-parallel ladder: one graph per split shape of half the
    /// batch, up to [`MAX_DP_CAPTURE_ENTRIES`]. A replica's
    /// shapes past that capture on demand.
    fn warmup_data_parallel(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        kv: &UnifiedKv,
        warmup_start: Instant,
        host_cache_bound: Option<u32>,
    ) {
        let mut stopped_for_memory = false;
        for counts in dp_warmup_shapes(self.geometry.max_batch_size / 2) {
            let Some((batch, held)) =
                crate::unified_warmup::claim_decode_pinned(kv, &counts, 1, host_cache_bound)
            else {
                continue;
            };
            kv.apply_step_ops(rt, &batch.kv_steps);
            let key = self.claimed_key(kv, &batch, 1, None);
            let stopped = self.store.find_exact(&key).is_none()
                && !self.capture_one(rt, target, &key, &batch);
            crate::unified_warmup::release(kv, &held);
            if stopped {
                stopped_for_memory = !self.store.is_empty();
                break;
            }
        }
        self.record_captured_count();
        info!(
            graphs = self.store.len(),
            stopped_for_memory,
            max_entries = MAX_DP_CAPTURE_ENTRIES,
            warmup_secs = warmup_start.elapsed().as_secs_f64(),
            "DP2 graph capture warmup complete; other split shapes captured on demand"
        );
    }

    /// Claims a probe the warmup skipped and asserts the claimed batch keys
    /// as `derived` did: a derived key that hits the store but differs from
    /// the claimed batch's own would leave the probe's graph uncaptured.
    #[cfg(debug_assertions)]
    fn check_skipped_probe(
        &self,
        kv: &UnifiedKv,
        derived: &DecodeKey,
        batch_size: usize,
        cache_length: usize,
        verify_width: Option<usize>,
    ) {
        let claimed = match verify_width {
            None => crate::unified_warmup::claim_decode(kv, &[batch_size], cache_length),
            Some(k) => crate::unified_warmup::claim_verify(kv, batch_size, cache_length, k),
        };
        let Some((batch, held)) = claimed else {
            return;
        };
        let key = self.decode_key(&batch);
        crate::unified_warmup::release(kv, &held);
        assert_eq!(
            key, *derived,
            "capture warmup skipped a probe at batch_size {batch_size}, cache_length \
             {cache_length} whose claimed key is not the derived one"
        );
    }

    /// The key the graph of a decode probe of `batch_size` rows
    /// at `cache_length` takes, verifying `verify_width` drafts when the
    /// warmup captures verify steps: read out of the KV layer's own records
    /// for the probe's shape — `batch_size` rows of the probe's query
    /// width, each over a `cache_length`-token prefix — which
    /// [`engine_kv::UnifiedKvCache::aligned_row_records`] derives without
    /// claiming a page. A claimed probe's steps stage those same records
    /// (the claim builds them through the same underlying function), so
    /// the key a claimed batch takes should be one of these; the warmup
    /// checks each claimed probe's own key against them and, on a miss,
    /// keys the store from the claimed key and falls back to claiming
    /// every probe. A probe whose keys are all captured is never claimed
    /// while the derivation holds. The warmup does not skip on this key for
    /// a model with a sliding-window group, and data-parallel probes are
    /// never derived: their key fields come from the batch's
    /// `data_parallel_splits` and live row contexts, which aligned records
    /// do not carry, so [`Self::warmup_data_parallel`] claims every probe.
    fn probe_key(
        &self,
        kv: &UnifiedKv,
        batch_size: usize,
        cache_length: usize,
        verify_width: Option<usize>,
    ) -> DecodeKey {
        let query_width = verify_width.map_or(1, |k| k + 1);
        let records = kv.cache().aligned_row_records(
            batch_size,
            u32::try_from(query_width).expect("query width fits u32"),
            u32::try_from(cache_length).expect("cache length fits u32"),
        );
        // The per-group rows a claimed probe's `kv_inputs` carries, in group
        // order: each group's paged leaf's record, as `group_inputs`
        // collects them from a claimed step.
        let metadata: SmallVec<[engine_core::kv_manager::DispatchFields; 2]> =
            engine_core::kv_step_adapt::paged_group_leaves(kv.bindings())
                .into_iter()
                .filter_map(|leaf| {
                    records
                        .per_group_dispatch
                        .iter()
                        .find(|record| record.leaf == leaf)
                        .map(|record| record.fields.clone())
                })
                .collect();
        // A claimed probe reads its `max_cache_valid_len` off its first
        // class's bounds, which the records stage; no paged leaf, no class.
        let max_cache_valid_len = (!metadata.is_empty()).then(|| records.max_lengths[1] as usize);
        let fields = self.decode_key_fields(batch_size, &metadata, max_cache_valid_len);
        #[cfg(test)]
        let fields = self.perturbed_for_test(fields);
        #[cfg(test)]
        if self.alias_probes
            && let Some(unit) = self.store.iter().next()
        {
            return unit.shape.clone();
        }
        DecodeKey::new(batch_size, &fields)
    }

    /// Test hook: perturb the fields a derived probe key is built from, so
    /// the derived key misses the claimed batch's own and the warmup's
    /// derived-versus-claimed check fires.
    #[cfg(test)]
    fn perturbed_for_test(&self, mut fields: SmallVec<[usize; 4]>) -> SmallVec<[usize; 4]> {
        if self.miskey_probes
            && let Some(first) = fields.first_mut()
        {
            // Any change makes the derived key miss the claimed batch's
            // own, which is all the hook needs.
            *first += 1;
        }
        fields
    }

    /// The single-replica fields of a decode key: each keyed group's
    /// partition count from its `metadata` row, then the backend split codes
    /// the geometry keys on, at `batch_size` rows whose attention reads
    /// `max_cache_valid_len` keys, which only a key carrying the HIP MLA split
    /// reads. [`Self::decode_key`] replaces them under data parallelism.
    fn decode_key_fields(
        &self,
        batch_size: usize,
        metadata: &[engine_core::kv_manager::DispatchFields],
        max_cache_valid_len: Option<usize>,
    ) -> SmallVec<[usize; 4]> {
        let geometry = &self.geometry;
        let groups = &geometry.attention.groups;
        let expected_groups = groups.len();
        assert_eq!(
            metadata.len(),
            expected_groups,
            "per_group_dispatch_metadata has {} rows, model declares {} KV groups",
            metadata.len(),
            expected_groups,
        );
        let mut fields: SmallVec<[usize; 4]> = metadata
            .iter()
            .zip(groups)
            .filter(|(_, kv)| !kv.dispatch_metadata.unread)
            .map(|(meta, kv)| {
                let schema = &kv.dispatch_metadata;
                assert!(
                    meta.len() >= schema.len(),
                    "per_group_dispatch_metadata entry has {} elements, the schema needs {}",
                    meta.len(),
                    schema.len(),
                );
                assert!(schema.is_capture_compatible(), "unsupported capture schema");
                engine_kv::staged_num_partitions(meta, schema)
            })
            .collect();
        if geometry.qualifiers.mla_hip_split {
            fields.extend(geometry.mla_hip_key_code(
                batch_size,
                max_cache_valid_len.expect("a HIP MLA decode stages its max_cache_valid_len"),
                self.sm_count,
            ));
        }
        if key_carries_m3_dense_split(geometry) {
            fields.extend(m3_dense_key_code_fields(
                geometry,
                batch_size,
                self.sm_count,
                metadata.iter().map(smallvec::SmallVec::as_slice),
            ));
        }
        fields
    }

    /// The key of a decode batch, read from the dispatch metadata the KV
    /// layer produced. Capture and replay share it so the two cannot key on
    /// different numbers. The key carries no query-width field, so it is only
    /// valid for the width-one batches the graphs are captured at; a wider
    /// step must miss and run eager.
    ///
    /// # Panics
    ///
    /// Panics unless the batch is a width-one decode (see the assert below),
    /// or unless the metadata carries one row per KV group, each as long as
    /// the group's schema, the same shape `PersistentInputMap` asserts on the
    /// wiring side. The scheduler always produces it, so a mismatch is a
    /// KV-input construction bug rather than a cache miss. Self-partitioning
    /// device kernels use a constant field: their decode launch capacity is
    /// fixed and their per-row cache lengths are device inputs. An unread
    /// record adds no field.
    fn decode_key(&self, batch: &ReadyBatch) -> DecodeKey {
        self.decode_key_at(batch, max_cache_valid_len_of(batch))
    }

    /// The key of a warmup probe claimed at `cache_length`, verifying
    /// `verify_width` drafts when the warmup captures verify steps. A pinned
    /// claim stages the context limit as its host bound, so the length the
    /// HIP MLA split keys on is the probe's live one, read from the KV
    /// layer's records for the probe's shape: the length a served step of
    /// the shape stages and its replay keys on.
    /// A data-parallel key replaces the single-replica fields, so there the
    /// length reaches no field.
    fn claimed_key(
        &self,
        kv: &UnifiedKv,
        batch: &ReadyBatch,
        cache_length: usize,
        verify_width: Option<usize>,
    ) -> DecodeKey {
        if !self.geometry.qualifiers.pins_cache_bound {
            return self.decode_key(batch);
        }
        let query_width = verify_width.map_or(1, |k| k + 1);
        let live = kv.cache().aligned_row_records(
            batch.batch_size(),
            u32::try_from(query_width).expect("query width fits u32"),
            u32::try_from(cache_length).expect("cache length fits u32"),
        );
        let live = max_cache_valid_len_of(batch).map(|_| live.max_lengths[1] as usize);
        self.decode_key_at(batch, live)
    }

    /// [`Self::decode_key`] with `max_cache_valid_len` as the length the HIP
    /// MLA split keys on.
    #[allow(clippy::too_many_lines)]
    fn decode_key_at(&self, batch: &ReadyBatch, max_cache_valid_len: Option<usize>) -> DecodeKey {
        // Graphs are captured at width 1 and the key carries no width, so a
        // wider step keyed here would replay a width-1 graph on wrong rows.
        // `prepare_replay` already turns wider steps into misses; this keeps
        // any future key-building caller to the same contract.
        assert!(
            batch.is_width_one_decode(),
            "decode graph keys are built for width-one batches only"
        );
        let geometry = &self.geometry;
        let groups = &geometry.attention.groups;
        let mut fields = self.decode_key_fields(
            batch.batch_size(),
            &batch.kv_inputs.per_group_dispatch_metadata,
            max_cache_valid_len,
        );
        if geometry.data_parallel_degree > 1 {
            assert_eq!(batch.data_parallel_splits.len(), 3);
            assert_eq!(batch.data_parallel_splits[0], 0);
            assert_eq!(batch.data_parallel_splits[2], batch.batch_size());
            assert!(batch.data_parallel_splits[1] <= batch.batch_size());
            let lives: SmallVec<[usize; 2]> = batch
                .data_parallel_splits
                .windows(2)
                .map(|rows| {
                    batch
                        .row_contexts()
                        .skip(rows[0])
                        .take(rows[1] - rows[0])
                        .map(|(context, _)| context)
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            let bounds: SmallVec<[usize; 2]> = lives
                .iter()
                .map(|&live| {
                    crate::persistent_input_map::dp_capture_context_bound(
                        live,
                        geometry.max_seq_len,
                    )
                })
                .collect();
            fields.clear();
            for kv in groups {
                if !kv.dispatch_metadata.unread
                    && kv
                        .dispatch_metadata
                        .fields
                        .contains(&DispatchMetadataField::NumPartitions)
                {
                    for (rows, &live) in batch.data_parallel_splits.windows(2).zip(&lives) {
                        // The one derivation the eager record stages through
                        // (`PersistentInputMap::update`'s `NumPartitions`
                        // arm, `replica_capture_num_partitions`), so the
                        // key cannot disagree with the record it
                        // identifies — not over an MLA group's fan-out,
                        // where the record's curve and
                        // `num_partitions_for`'s differ, and not over the
                        // bound an indexer-scratch capture pins its chunk
                        // grid to. The batch is a width-one decode
                        // (asserted above), so the width-one arm is the one
                        // that runs. The devices per replica are the
                        // record's own (`n_devices / dp`), not the
                        // attention's TP degree, which a GQA DP entry could
                        // set apart.
                        fields.push(crate::persistent_input_map::replica_capture_num_partitions(
                            kv,
                            geometry.n_devices / geometry.data_parallel_degree,
                            self.sm_count,
                            rows[1] - rows[0],
                            live,
                            true,
                            geometry.indexer_capture_bound,
                        ));
                    }
                }
            }
            // The bucket codes stay on the always-bucketed curve: they
            // follow the record's `MaxCacheValidLen` arm exactly where
            // that arm is pinned — an indexer-scratch capture, whose bound
            // is the context limit the buckets clamp to — and otherwise
            // keep the bucketed identity that separates cache boundaries,
            // where the record stages the live length.
            // A capped non-power-of-two final bucket has the next-power-of-two code.
            fields.extend(bounds.iter().map(|&bound| {
                if bound == 0 {
                    0
                } else {
                    bound.next_power_of_two().ilog2() as usize + 1
                }
            }));
            // Global rows and replica-0 rows determine both host split values.
            fields.push(batch.data_parallel_splits[1]);
        }
        DecodeKey::new(batch.batch_size(), &fields)
    }

    /// Try to replay a captured graph for `batch`. Returns
    /// `Some(&mut output_map)` on hit, `None` on miss (prefill batch, no
    /// matching key). The mutable reference is required because the downstream
    /// `Sampler::sample` takes `&mut TensorMapHandle` to look up the logits
    /// tensor.
    ///
    /// Records the outcome on the main model's replay metric.
    ///
    /// **Caller contract:** the input set must already have been staged for
    /// this `batch`, since the captured graph reads its per-step inputs
    /// through that set.
    pub fn try_replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        batch: &ReadyBatch,
    ) -> Option<&mut TensorMapHandle> {
        // The unit the replay resolved is read directly: nothing between the
        // replay and this read can remove it.
        let (_, index) = self.replay_unit(rt, target, batch)?;
        Some(&mut self.store[index].payload.output_map)
    }

    /// [`Self::try_replay`], returning the replayed capture's key instead of
    /// its output map, for a caller that reads the logits later.
    pub fn replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        batch: &ReadyBatch,
    ) -> Option<u64> {
        self.replay_unit(rt, target, batch).map(|(key, _)| key)
    }

    /// [`Self::replay`], returning the replayed graph key and the store unit
    /// holding it.
    fn replay_unit(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        batch: &ReadyBatch,
    ) -> Option<(u64, usize)> {
        let replayed = self.prepare_replay(rt, target, batch).and_then(|prepared| {
            // A shape the store holds no graph for runs eager; the lookup
            // happened in `prepare_replay`, so the miss is already known.
            let index = prepared.unit?;
            let graph = self.store[index].graph;
            {
                // Timed apart from `exec.launch`: the replay is the part a
                // capture change moves.
                phase!(Phase::ExecGraphReplay);
                target.replay(rt, batch.batch_id, graph);
            }
            Some((graph, index))
        });
        engine_telemetry::metrics::record_graph_capture_replay_outcome("main", replayed.is_some());
        replayed
    }

    /// The output map of the capture under `key`, as its last replay left it.
    ///
    /// A checked lookup: the graph key resolves to its decode key, and the
    /// store's exact index, which any removal drops, to the unit holding it.
    /// So a key whose unit is gone answers `None`, never another unit's map.
    pub fn output_map_mut(&mut self, key: u64) -> Option<&mut TensorMapHandle> {
        let decode_key = self.keys_by_graph.get(&key)?;
        let index = self.store.find_exact(decode_key)?;
        let unit = &mut self.store[index];
        (unit.graph == key).then_some(&mut unit.payload.output_map)
    }

    /// Captures a missing DP2 shape from the already-staged input buffers.
    /// Keeps device feedback intact rather than staging host placeholders.
    pub(crate) fn prepare_replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        batch: &ReadyBatch,
    ) -> Option<PreparedReplay> {
        if !self.replays(batch) {
            return None;
        }
        let key = self.decode_key(batch);
        // The step's one exact lookup: the unit a replay reads its output
        // map from, when the store holds one.
        let mut unit = self.store.find_exact(&key);
        // The fused speculative graph bakes the `max_cache_valid_len` it was
        // captured at, so a step that reaches past it runs eager.
        if self.geometry.verify_width.is_some()
            && unit.is_some_and(|index| {
                max_cache_valid_len(batch) > self.store[index].payload.max_cache_valid_len
            })
        {
            return None;
        }

        if self.geometry.data_parallel_degree > 1 && unit.is_none() {
            // The live decode batch already owns valid KV pages. Capture uses
            // the same staged pointers and constant indexer bound as replay.
            // `capture_staged` is the one place that admits the on-demand
            // capture, so a retired process still keys the shape (its step
            // runs eager) while the log and metric below report only a
            // capture that happened.
            if self.capture_staged(rt, target, &key, batch, true) {
                // The captured unit is the store's last: the key missed
                // above, and `capture_staged` is the store's only insert.
                unit = Some(self.store.len() - 1);
                self.record_captured_count();
                info!(
                    ?key,
                    graphs = self.store.len(),
                    "captured DP2 decode split on demand"
                );
            }
        }
        Some(PreparedReplay { unit })
    }

    /// Whether `batch` is a step decode captures: a width-one decode that,
    /// under speculative decoding, verifies the captured drafts. The key
    /// carries neither the query width nor the drafts, so any other step
    /// must miss: replaying would reuse the key unsafely, or compute wrong
    /// rows.
    fn replays(&self, batch: &ReadyBatch) -> bool {
        batch.is_width_one_decode()
            && (self.geometry.verify_width_at(batch.batch_size()))
                .is_none_or(|k| batch.spec_plan == SpecStepPlan::Verify { k })
    }

    fn record_captured_count(&self) {
        engine_telemetry::metrics::record_graph_captured_count("main", self.store.len() as u64);
    }

    /// Stages `batch` and captures it under `key`; `false` when no graph was
    /// captured, which ends the warmup ([`Self::capture_staged`]).
    fn capture_one(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        key: &DecodeKey,
        batch: &ReadyBatch,
    ) -> bool {
        // Stage through the same path serving replays, so the buffers the
        // graph records against are the ones replay will pass. A pinned
        // geometry's batch was claimed with its capture bound
        // ([`capture_host_bound`]).
        target.stage(rt, batch);
        self.capture_staged(rt, target, key, batch, false)
    }

    /// Captures `key`'s shape from `batch` as already staged, retaining the
    /// graph in the store on success. Returns whether a graph was captured:
    /// `false` when the policy declined the capture or the bridge refused it.
    /// A warmup ends at its first `false`; the DP2 on-demand path logs only a
    /// `true`.
    ///
    /// The policy's cheap declines — a key the floor already refused at
    /// warmup, a capped store, an on-demand backoff — answer `false` without
    /// reaching the runtime: the on-demand path calls this on every decode
    /// step of a shape it has not captured.
    ///
    /// The bridge holds the eager room free across every capture
    /// ([`RuntimeBridge::set_capture_headroom`]) and returns no graph only when
    /// it refused a capture for that floor; a capture that fails in the record
    /// ends the process. A refused shape decodes eager: at warmup for the
    /// process, and an `on_demand` one tries again on a later miss.
    #[must_use]
    fn capture_staged(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut (impl CaptureTarget + ?Sized),
        key: &DecodeKey,
        batch: &ReadyBatch,
        on_demand: bool,
    ) -> bool {
        // The DP store's entry bound; the single-replica store is unbounded.
        let cap =
            self.geometry.data_parallel_degree <= 1 || self.store.len() < MAX_DP_CAPTURE_ENTRIES;
        if !matches!(
            self.store
                .admit_with(key, on_demand, StoreAdmission::cap(cap)),
            Admission::Proceed | Admission::Capture
        ) {
            return false;
        }
        if on_demand {
            // Frees behind the work in flight land only once the devices
            // drain, and the claim reads free memory.
            rt.synchronize_devices();
        }
        // A graph key this store has never minted: the bridge's key space is
        // per unit, so no two shapes can share a graph by collision.
        let graph_key = self.store.mint_graph_key(PLAIN_DECODE_GRAPH_TAG);
        let output_map = target.capture(rt, batch.batch_id, graph_key);
        if output_map.is_null() {
            self.store.record(key, on_demand, Attempt::Refused);
            info!(
                ?key,
                graphs = self.store.len(),
                "graph capture refused: a device cannot hold the eager room; this shape \
                 decodes eager"
            );
            return false;
        }
        self.store.record(key, on_demand, Attempt::Captured);
        debug_assert!(
            self.store.find_exact(key).is_none(),
            "a decode key captures once; a second unit of it would be unreachable"
        );
        self.keys_by_graph.insert(graph_key, key.clone());
        self.store.insert(
            key.clone(),
            graph_key,
            CapturedEntry {
                graph_key,
                output_map,
                max_cache_valid_len: max_cache_valid_len(batch),
            },
        );
        true
    }
}

/// The host cache bound a capture over `geometry` claims its batch with
/// ([`crate::unified_warmup::claim_decode_pinned`]): the context limit where
/// the captured graph bakes it ([`engine_kv::CaptureQualifiers::pins_cache_bound`]),
/// none otherwise. Device row lengths stay live inputs, the dispatch records
/// keep the rows' own lengths, and eager batches keep their actual host
/// bounds.
///
/// Whether replay with these bounds matches eager execution on a full M3
/// model has not been validated on a GPU; this only keeps the captured launch
/// capacity at the context limit.
///
/// # Errors
/// A context limit that does not fit the `u32` bound; warmup then captures
/// nothing and every shape runs eager.
fn capture_host_bound(geometry: &CaptureGeometry) -> Result<Option<u32>, String> {
    if !geometry.qualifiers.pins_cache_bound {
        return Ok(None);
    }
    let max_seq_len = geometry.max_seq_len;
    u32::try_from(max_seq_len)
        .map(Some)
        .map_err(|_| format!("max_seq_len {max_seq_len} does not fit the u32 capture bound"))
}

/// Balanced and single-replica shapes cover startup probes without retaining
/// the quadratic set of all replica row pairs. Other pairs capture on demand.
fn dp_warmup_shapes(local_capacity: usize) -> Vec<[usize; 2]> {
    let mut shapes = Vec::new();
    assert!(local_capacity > 0);
    let mut rows = 1;
    loop {
        for counts in [[rows, 0], [0, rows], [rows, rows]] {
            if !shapes.contains(&counts) {
                shapes.push(counts);
            }
        }
        if rows == local_capacity {
            break;
        }
        rows = (rows * 2).min(local_capacity);
    }
    shapes
}

/// Compute a deterministic fake request id well above any real id the
/// scheduler would produce; matches the C++ `SIZE_MAX - batchSize * 1000 - i`
/// formula via `u64::MAX`.
pub(crate) fn fake_request_id(batch_size: usize, index: usize) -> RequestId {
    RequestId(u64::MAX - (batch_size as u64) * 1000 - index as u64)
}

/// The prefill width startup should warm: the scheduler's per-forward cap
/// when the policy bounds one, else the full context width a whole-prompt
/// prefill can reach. `ring_prefill_width` is deliberately not consulted —
/// it is a windowed-ring cap, and for a non-windowed model it does not bound
/// the real prefill forward at all.
#[must_use]
pub fn prefill_warmup_requested(prefill_cap: Option<usize>, max_seq_len: usize) -> usize {
    prefill_cap.unwrap_or(max_seq_len).min(max_seq_len).max(1)
}

/// A one-row prefill batch of `token_count` tokens that continues a sequence
/// of `cache_length` cached tokens.
pub(crate) fn build_synthetic_prefill_batch(token_count: usize, cache_length: usize) -> ReadyBatch {
    assert!(token_count > 0, "prefill warmup needs at least one token");
    let mut batch = build_synthetic_batch(1, cache_length);
    let seq = &mut batch.sequences[0];
    seq.id = fake_request_id(1, 0);
    seq.is_prefilling = true;
    // A served row with a cached prefix carries the token before its prompt,
    // which a graph that replays prompt boundaries reads; the warmup's row
    // needs one too.
    if cache_length > 0 {
        seq.prefill_replay_token = Some(0);
    }
    seq.active_tokens.resize(token_count, 0);
    batch.tokens.resize(token_count, 0);
    batch.row_offsets[1] = u32::try_from(token_count).expect("prefill width fits in u32");
    batch.fill_decoder_position_ids();
    batch
}

/// Build a synthetic decode batch suitable for graph capture: one zero
/// token per sequence, monotonic row offsets, no real request payload.
pub(crate) fn build_synthetic_batch(batch_size: usize, cache_length: usize) -> ReadyBatch {
    let mut batch = ReadyBatch::default();
    for i in 0..batch_size {
        let mut active_tokens: SmallVec<[i64; 8]> = SmallVec::new();
        active_tokens.push(0);
        batch.sequences.push(SequenceInfo {
            id: RequestId(i as u64 + 1),
            active_tokens,
            cached_token_count: cache_length,
            page_ids: SmallVec::new(),
            is_prefilling: false,
            token_mask: None,
            images: SmallVec::new(),
            ..Default::default()
        });
    }
    batch.row_offsets.push(0);
    for i in 0..batch_size {
        batch.tokens.push(0);
        batch
            .row_offsets
            .push(u32::try_from(i + 1).expect("row offset fits in u32"));
    }
    // Flat M-RoPE positions (`cached_token_count` per row on all three axes)
    // so an M-RoPE model's warmup stages a real per-step view — a capture
    // that omitted the field would record and replay a stale one. Filled
    // unconditionally: models without the input never wire it, and 3 i64s
    // per row are noise next to the capture itself.
    batch.fill_decoder_position_ids();
    batch
}

/// Synthetic batch for capturing the fused spec graph -- used for EVERY spec
/// capture warmup, whatever the MEF's acceptance mode.
///
/// `build_synthetic_batch`'s rows default to `temperature=0`, which
/// `GemmaMtpSpecStepExecutor::sampling_params_from_batch` resolves to
/// `effective_top_k=1`. On a stochastic-acceptance MEF that would bake
/// `nn.topk`'s allocating `topk_gpu` fallback (`adjusted_max_k < 10`) forever
/// into the captured graph, and mid-graph allocation is illegal under device
/// graph capture. Forcing `temperature=1.0` here keeps the default
/// `top_k=50_000` (`SamplerConfig::default`), clearing the allocation-free
/// FI kernel's `adjusted_max_k >= 10` dispatch threshold
/// (`nn/topk.mojo::fused_token_sampling_gpu`), so capture always records that
/// kernel. Every subsequent replay's real per-row top-k still flows through
/// as a genuine input to the same captured kernel (see
/// `GemmaMtpSpecStepExecutor::update_in_place`'s per-row tensor refresh) --
/// including per-row values under 10, exactly as already happens today in
/// eager execution whenever any other row in the same batch has a larger
/// top-k.
///
/// Unconditional because it is also correct for a greedy-acceptance MEF:
/// `greedy_acceptance_sampler` never reads the temperature/top-k/seed inputs
/// (its graph has no sampling kernel), so these rows capture the identical
/// graph the greedy builder would. Keying the builder off the manifest would
/// instead turn an unreadable manifest into greedy warmup that breaks capture
/// on an actually-stochastic MEF.
pub(crate) fn build_synthetic_batch_nongreedy(
    batch_size: usize,
    cache_length: usize,
) -> ReadyBatch {
    let mut batch = build_synthetic_batch(batch_size, cache_length);
    for seq in &mut batch.sequences {
        seq.sampling.temperature = 1.0;
    }
    batch
}

#[cfg(test)]
#[path = "graph_capture_manager_tests.rs"]
mod tests;
