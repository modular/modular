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
//! The rules every MAX data-parallel export's host contract shares: the
//! replica row bounds a batch must split into, the per-device context
//! length the graph's prefill planning reads, the EP tail a DP+EP
//! export wires, and the replica padding a captured step grows every
//! replica with inert rows by. Every data-parallel spec path stages the same
//! contract, so the rules live here once rather than in template-followed
//! copies a fix to one of which misses the others.

use std::ops::Range;

use engine_core::{
    Dtype, ReadyBatch, RuntimeBridge, TensorHandle,
    config::SamplerConfig,
    kv_step_adapt::group_inputs_with,
    ready_batch::{DraftScoreRows, KVCacheInputs, KVClassInputs, LookupTable, SequenceInfo},
    request::RequestId,
};
use engine_spec_step::{PerRowVerify, SpecSamplingParams, SpecStepInputs, SpecStepOutputs};
use smallvec::SmallVec;

use crate::{
    ep_init::EpHandshake,
    kv_leaves::{UnifiedKv, pad_step_without_luts},
};

/// Most attention replicas a DP export serves: one per device at EP8/DP8.
/// Fixed arrays keep a capture's keyed shape `Copy`-cheap; replicas past
/// the served degree stay empty.
pub(crate) const MAX_REPLICAS: usize = 8;

/// Whether `splits` are replica row bounds a batch of `batch_size` rows may
/// stage over `dp` replicas under `max_batch_size`: one bound per replica
/// edge, starting at 0, ending at the batch, monotonic, and no replica
/// over its share of the batch limit.
pub(crate) fn replica_row_bounds_valid(
    splits: &[usize],
    batch_size: usize,
    dp: usize,
    max_batch_size: usize,
) -> bool {
    splits.len() == dp + 1
        && splits.first().copied() == Some(0)
        && splits.last().copied() == Some(batch_size)
        && splits
            .windows(2)
            .all(|w| w[0] <= w[1] && w[1] - w[0] <= max_batch_size.div_ceil(dp))
}

/// One DP device's host context length, which only prefill planning reads:
/// the sum over its replica's `rows` of each row's cache, active tokens,
/// verified drafts and the drafter's block, as MAX's
/// `cache_valid_length_for_context` computes it.
pub(crate) fn batch_context_length(
    batch: &ReadyBatch,
    rows: Range<usize>,
    k: usize,
    block: usize,
) -> usize {
    rows.map(|row| row_context_length(batch, row, k, block))
        .sum()
}

/// One row's share of [`batch_context_length`].
pub(crate) fn row_context_length(batch: &ReadyBatch, row: usize, k: usize, block: usize) -> usize {
    usize::try_from(batch.kv_inputs.class0().cache_lengths[row]).expect("cache length fits usize")
        + batch.sequences[row].active_tokens.len()
        + k
        + block
}

/// The atomic counters a DP+EP export's tail wires: one run per group per
/// device.
pub(crate) fn ep_counter_count(n_devices: usize) -> usize {
    engine_core::EP_NUM_GROUPS * n_devices
}

/// Whether `ep`'s handshake covers the tail a DP+EP export wires.
pub(crate) fn ep_handshake_covers_tail(ep: &EpHandshake, n_devices: usize) -> Result<(), String> {
    let counters = ep_counter_count(n_devices);
    if ep.atomic_counters.len() != counters
        || ep.pointer_tables.len() != crate::ep_init::EP_NUM_POINTER_TABLES
    {
        return Err(format!(
            "the EP handshake holds {} counters and {} pointer tables, not {counters} and {}",
            ep.atomic_counters.len(),
            ep.pointer_tables.len(),
            crate::ep_init::EP_NUM_POINTER_TABLES,
        ));
    }
    Ok(())
}

/// One int32 view per atomic counter, in handshake order.
pub(crate) fn ep_counter_views(rt: &mut dyn RuntimeBridge, ep: &EpHandshake) -> Vec<TensorHandle> {
    ep.atomic_counters
        .iter()
        .map(|counter| {
            rt.create_view(
                counter,
                &[i64::try_from(rt.tensor_num_elements(counter)).expect("counter size fits i64")],
                Dtype::Int32,
            )
        })
        .collect()
}

/// Views of the handshake's EPLB expert-load tallies at the `shape` a spec
/// graph declares for each, one per device.
///
/// # Errors
/// A handshake with no tallies (the engine was not told the export counts)
/// or tallies of another size.
pub(crate) fn expert_load_views(
    rt: &mut dyn RuntimeBridge,
    ep: &EpHandshake,
    shape: &[i64],
    n_devices: usize,
) -> Result<Vec<TensorHandle>, String> {
    if ep.expert_load.len() != n_devices {
        return Err(format!(
            "the spec MEF counts EPLB expert load on {n_devices} devices, but the engine \
             allocated {} tallies; keep the export's .eplb-spec.json beside the MEF",
            ep.expert_load.len()
        ));
    }
    let elements: i64 = shape.iter().product();
    ep.expert_load
        .iter()
        .map(|tally| {
            if i64::try_from(rt.tensor_num_elements(tally)).ok() != Some(elements) {
                return Err(format!(
                    "the spec MEF's {shape:?} tally is not the EPLB sidecar's size"
                ));
            }
            Ok(rt.create_view(tally, shape, Dtype::Uint64))
        })
        .collect()
}

/// Replica `replica`'s padding row id. Warmup's synthetic ids start at
/// `u64::MAX - 1000`; the scheduler's count up from zero.
#[must_use]
pub fn pad_scratch_id(replica: usize) -> RequestId {
    RequestId(u64::MAX - 1 - u64::try_from(replica).expect("replica fits u64"))
}

/// Qwen's row ladder also bounds M3's per-replica capture shapes.
pub(crate) fn capture_row_ladder(max_rows: usize) -> Vec<usize> {
    if max_rows == 0 {
        return Vec::new();
    }
    let mut rungs = vec![1, 2, 4, 8];
    let mut rung = 8_usize;
    while rung < max_rows {
        let increment = if rung.is_power_of_two() {
            rung / 2
        } else {
            rung / 3
        };
        rung = rung.saturating_add(increment).min(max_rows);
        rungs.push(rung);
    }
    rungs.retain(|&n| n <= max_rows);
    if rungs.last() != Some(&max_rows) {
        rungs.push(max_rows);
    }
    rungs
}

/// M3.1 `DSpark`'s per-replica row ladder: `MACH_M3_CAPTURE_ROWS` when set,
/// else every row count, as MAX captures every batch size: its captured maps
/// share pooled scratch; each rung still owns its graph and staging buffers.
#[must_use]
pub fn m3_capture_row_ladder(max_rows: usize) -> Vec<usize> {
    m3_configured_rows(max_rows).unwrap_or_else(|| (1..=max_rows).collect())
}

fn m3_configured_rows(max_rows: usize) -> Option<Vec<usize>> {
    static ROWS: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let spec = ROWS
        .get_or_init(|| std::env::var("MACH_M3_CAPTURE_ROWS").ok())
        .as_deref()?;
    let rows = parse_capture_rows(spec, max_rows);
    if rows.is_empty() {
        tracing::warn!(spec, "invalid MACH_M3_CAPTURE_ROWS; using the default rows");
        return None;
    }
    Some(rows)
}

/// Comma-separated row counts, kept within `1..=max_rows`, sorted and
/// deduplicated, with `max_rows` appended. Empty when none parses.
fn parse_capture_rows(spec: &str, max_rows: usize) -> Vec<usize> {
    let mut rows: Vec<usize> = spec
        .split(',')
        .filter_map(|t| t.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1 && n <= max_rows)
        .collect();
    if rows.is_empty() {
        return rows;
    }
    rows.push(max_rows);
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// Whether any device `d` has less than `floor[d]` bytes free. Freed capture
/// memory returns to the pool only after a device sync.
#[must_use]
pub fn below_capture_floor(rt: &dyn RuntimeBridge, floor: &[usize]) -> bool {
    floor
        .iter()
        .enumerate()
        .any(|(d, &bytes)| bytes > 0 && rt.free_gpu_memory_bytes_on(d) < bytes)
}

#[must_use]
pub fn capture_replica_rows(max_batch: usize, dp: usize) -> usize {
    max_batch.div_ceil(dp)
}

/// Ordered, canonical capture keys; invalid configuration keeps the synthetic default.
///
/// The model-neutral `MACH_SPEC_WARM_SAMPLING` configures every `DSpark`
/// route's warm buckets; the M3-named spelling remains as an alias for
/// deployments that set it.
pub(crate) fn spec_warm_sampling_from_env() -> Option<Vec<(i64, f32)>> {
    let value = std::env::var("MACH_SPEC_WARM_SAMPLING")
        .or_else(|_| std::env::var("MACH_M3_SPEC_WARM_SAMPLING"))
        .ok()?;
    if let Ok(buckets) = parse_warm_sampling(&value) {
        Some(buckets)
    } else {
        tracing::warn!(%value, "invalid warm-sampling list; using synthetic sampling");
        None
    }
}

fn parse_warm_sampling(value: &str) -> Result<Vec<(i64, f32)>, ()> {
    let mut buckets = Vec::new();
    for entry in value.split(',') {
        let (k, p) = entry.trim().split_once(':').ok_or(())?;
        let k: i64 = k.trim().parse().map_err(|_| ())?;
        let p: f32 = p.trim().parse().map_err(|_| ())?;
        if !(k == -1 || k > 0 && k.count_ones() == 1) || ![0.0, 0.5, 0.9, 1.0].contains(&p) {
            return Err(());
        }
        if !buckets.contains(&(k, p)) {
            buckets.push((k, p));
        }
    }
    Ok(buckets)
}

/// The warm buckets: the configured ones, else the bucket a request without
/// its own sampling lands in, so boot captures serve default traffic.
#[must_use]
pub fn spec_warm_sampling(defaults: &SamplerConfig) -> Vec<(i64, f32)> {
    spec_warm_sampling_from_env().unwrap_or_else(|| {
        let mut batch = crate::graph_capture_manager::build_synthetic_batch(1, 0);
        for seq in &mut batch.sequences {
            seq.sampling.temperature = defaults.temperature;
            seq.sampling.top_k = defaults.top_k;
            seq.sampling.top_p = defaults.top_p;
        }
        let (max_k, min_top_p) =
            capture_sampling(&crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch));
        vec![(max_k, f32::from_bits(min_top_p))]
    })
}

/// The drafter split-K counts a `rows`-wide replica reaches up to
/// `max_cache_len`, each with the shortest cache length that reaches it, on
/// flash attention's curve over `kv_heads_per_device`. `past_cache` is how
/// far a step reads past its row's cache.
#[must_use]
pub fn split_k_lengths(
    rows: usize,
    max_cache_len: usize,
    past_cache: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> Vec<(usize, usize)> {
    split_k_lengths_by(max_cache_len, |len| {
        engine_kv::dispatch::compute_num_partitions(
            rows.max(1),
            len + past_cache,
            kv_heads_per_device,
            sm_count,
        )
    })
}

/// Each split-K count `count` reaches over a cache of at most `max_len`
/// tokens, with the shortest cache length that reaches it. `count(len)` is
/// the count at a `len`-token cache and never falls as the cache grows, so
/// each next count is found by bisection.
#[must_use]
pub fn split_k_lengths_by(max_len: usize, count: impl Fn(usize) -> usize) -> Vec<(usize, usize)> {
    let mut found = vec![(count(0), 0)];
    loop {
        let &(at, from) = found.last().expect("the empty cache's count");
        let top = count(max_len);
        debug_assert!(
            top >= at,
            "split-K count falls from {at} at {from} to {top} at {max_len}"
        );
        if top <= at {
            return found;
        }
        let (mut lo, mut hi) = (from, max_len);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            let probed = count(mid);
            // The bisection needs a count that never falls: a dip would
            // skip the counts it hides.
            debug_assert!(
                probed >= at,
                "split-K count falls from {at} at {from} to {probed} at {mid}"
            );
            if probed > at {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        found.push((count(hi), hi));
    }
}

pub fn set_warm_sampling(batch: &mut ReadyBatch, bucket: (i64, f32)) {
    for seq in &mut batch.sequences {
        seq.sampling.temperature = if bucket.0 == 1 { 0.0 } else { 1.0 };
        seq.sampling.top_k = bucket.0;
        seq.sampling.top_p = bucket.1;
    }
}

/// M3.1 `DSpark`'s padded width: the next rung, or `rows` above the top.
#[must_use]
pub fn capture_row_bucket(rows: usize, max_rows: usize) -> usize {
    crate::spec_capture::pad_to_rung(rows, &m3_capture_row_ladder(max_rows)).unwrap_or(rows)
}

#[must_use]
pub fn capture_limit(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 2)
        .unwrap_or(default)
}

/// Per-row device values remain exact; -1 must still mean unrestricted top-k.
#[must_use]
pub fn capture_sampling(sampling: &SpecSamplingParams) -> (i64, u32) {
    let max_k = if sampling.per_row_top_k.contains(&-1) {
        -1
    } else if sampling.max_k <= 1 {
        sampling.max_k
    } else {
        u64::try_from(sampling.max_k)
            .ok()
            .and_then(u64::checked_next_power_of_two)
            .and_then(|n| i64::try_from(n).ok())
            .unwrap_or(sampling.max_k)
    };
    let min_p = if sampling.min_top_p >= 1.0 {
        1.0_f32
    } else if sampling.min_top_p >= 0.9 {
        0.9
    } else if sampling.min_top_p >= 0.5 {
        0.5
    } else {
        0.0
    };
    (max_k, min_p.to_bits())
}

/// Legacy adapters default to equal-width padding above DP2; M3 chooses
/// its bucket policy in the executor instead.
pub(crate) fn pad_replicas_from_env(data_parallel_degree: usize, var: &str) -> bool {
    match std::env::var(var).as_deref() {
        Ok("0") => false,
        Ok("1") => data_parallel_degree > 1,
        _ => data_parallel_degree > 2,
    }
}

/// Whether captured steps pad replicas to equal rows.
pub(crate) enum ReplicaPadding {
    Off,
    /// Wanted, before the unified cache is attached.
    Unreserved,
    /// Each replica's padding row id. The rows are inert by construction (a
    /// zero lookup row, little id 0), so no KV is claimed for them.
    On(Vec<RequestId>),
}

/// A step with every replica grown to the same row count. Each padded row's
/// id — a real row's request id, or its replica's padding sentinel — rides on
/// `batch.sequences[row].id`, which [`pad_replicas`] pushes in lockstep.
pub struct ReplicaPadded {
    pub batch: ReadyBatch,
    pub inputs: SpecStepInputs,
    /// Each real row's padded row, in the real batch's order.
    pub rows: Vec<usize>,
    reserve: SmallVec<[Option<LookupTable>; 8]>,
}

impl ReplicaPadded {
    /// Drops the tables this padding shares with the KV manager, so the rest
    /// can be handed back as a spare.
    #[cfg(test)]
    pub(crate) fn release_shared_tables(mut self) -> Self {
        for class in &mut self.batch.kv_inputs.classes {
            // A shared clone pins the KV manager's table against reuse.
            if class.lookup_table.unshared_mut().is_none() {
                class.lookup_table = LookupTable::default();
            }
        }
        self
    }

    fn into_tables(self) -> SmallVec<[Option<LookupTable>; 8]> {
        let mut reserve = self.reserve;
        reserve.resize(self.batch.kv_inputs.classes.len(), None);
        self.batch
            .kv_inputs
            .classes
            .into_iter()
            .zip(reserve)
            .map(|(mut class, kept)| {
                kept.or_else(|| {
                    if class.lookup_table.is_empty() {
                        return None;
                    }
                    // Only a unique table can become the next spare.
                    class.lookup_table.unshared_mut()?;
                    Some(class.lookup_table)
                })
            })
            .collect()
    }
}

/// Grows every replica of `batch` to the widest replica's row count, with
/// `scratch[r]` the id replica `r`'s padding rows carry.
///
/// Each padding row is inert by construction:
///
/// - Its KV is the null page: over the unified cache its replica's step
///   grows with inert rows (zero lookup rows, little id 0), so it reads and
///   writes only the null page and no scratch claim exists.
/// - No previous row maps to it, so an overlap feed adds nothing to its
///   cache length, and every stage uploads it as zero again.
/// - It samples greedily with no grammar mask, so it moves neither `max_k`
///   nor `min_top_p`.
///
/// Its outputs are dropped by [`real_spec_outputs`].
#[allow(clippy::too_many_lines)]
pub(crate) fn pad_replicas(
    batch: &ReadyBatch,
    inputs: &SpecStepInputs,
    scratch: &[RequestId],
    unified: Option<&UnifiedKv>,
) -> ReplicaPadded {
    pad_replicas_reusing(batch, inputs, scratch, unified, None, None)
}

/// [`pad_replicas`], reusing owned lookup tables from a prior padding.
/// Level batches already share their cached tables, so those borrowed tables
/// are released before the padding is retained as a spare. `records` supplies
/// the padded shape's KV-derived bounds and dispatch records for every replica.
pub(crate) fn pad_replicas_reusing(
    batch: &ReadyBatch,
    inputs: &SpecStepInputs,
    scratch: &[RequestId],
    unified: Option<&UnifiedKv>,
    spare: Option<ReplicaPadded>,
    records: Option<&engine_kv::RowRecords>,
) -> ReplicaPadded {
    let width = batch
        .data_parallel_splits
        .windows(2)
        .map(|w| w[1] - w[0])
        .max()
        .unwrap_or(0)
        .max(1);
    pad_to(batch, inputs, scratch, unified, width, spare, records)
}

/// Pads to a capture bucket without claiming KV for the added rows.
#[must_use]
pub fn pad_replicas_to(
    batch: &ReadyBatch,
    inputs: &SpecStepInputs,
    scratch: &[RequestId],
    unified: Option<&UnifiedKv>,
    width: usize,
) -> ReplicaPadded {
    pad_to(batch, inputs, scratch, unified, width, None, None)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn pad_to(
    batch: &ReadyBatch,
    inputs: &SpecStepInputs,
    scratch: &[RequestId],
    unified: Option<&UnifiedKv>,
    width: usize,
    spare: Option<ReplicaPadded>,
    records: Option<&engine_kv::RowRecords>,
) -> ReplicaPadded {
    let dp = scratch.len();
    let splits = &batch.data_parallel_splits;
    assert_eq!(splits.len(), dp + 1);
    assert!(splits.windows(2).all(|w| w[1] - w[0] <= width));
    let size = width * dp;
    let k = inputs.k;
    let cached = &batch.kv_inputs.class0().cache_lengths;
    let mut sequences = SmallVec::with_capacity(size);
    let mut tokens = SmallVec::with_capacity(size);
    let mut row_offsets = SmallVec::with_capacity(size + 1);
    row_offsets.push(0);
    let mut cache_lengths = SmallVec::with_capacity(size);
    let mut draft_tokens = SmallVec::with_capacity(size);
    let mut masks = batch
        .spec_bitmasks
        .as_ref()
        .map(|_| Vec::with_capacity(size));
    let mut sampling = SpecSamplingParams {
        per_row_seed: SmallVec::with_capacity(size),
        per_row_temperature: SmallVec::with_capacity(size),
        per_row_top_k: SmallVec::with_capacity(size),
        per_row_top_p: SmallVec::with_capacity(size),
        max_k: inputs.sampling.max_k,
        min_top_p: inputs.sampling.min_top_p,
    };
    let per_row = inputs.per_row.as_ref();
    let mut per_row_scores =
        per_row.map(|_| SmallVec::<[SmallVec<[f32; 4]>; 32]>::with_capacity(size));
    // A per-row graph spends each replica's budget by score; MAGIC drafts
    // floor a pad row so it takes no real row's verify slot.
    let pad_draft = if per_row.is_some() {
        engine_core::MAGIC_DRAFT_TOKEN_ID
    } else {
        0
    };
    let mut rows = Vec::with_capacity(batch.batch_size());
    for (replica, &id) in scratch.iter().enumerate() {
        for row in splits[replica]..splits[replica + 1] {
            let seq = &batch.sequences[row];
            rows.push(sequences.len());
            sequences.push(seq.clone());
            let span = batch.row_offsets[row] as usize..batch.row_offsets[row + 1] as usize;
            tokens.extend_from_slice(&batch.tokens[span]);
            cache_lengths.push(cached[row]);
            draft_tokens.push(inputs.draft_tokens[row].clone());
            sampling
                .per_row_seed
                .push(inputs.sampling.per_row_seed[row]);
            sampling
                .per_row_temperature
                .push(inputs.sampling.per_row_temperature[row]);
            sampling
                .per_row_top_k
                .push(inputs.sampling.per_row_top_k[row]);
            sampling
                .per_row_top_p
                .push(inputs.sampling.per_row_top_p[row]);
            if let (Some(masks), Some(real)) = (masks.as_mut(), batch.spec_bitmasks.as_ref()) {
                masks.push(real[row].clone());
            }
            if let (Some(scores), Some(carrier)) = (per_row_scores.as_mut(), per_row) {
                scores.push(carrier.draft_scores[row].clone());
            }
            row_offsets.push(u32::try_from(tokens.len()).expect("tokens fit u32"));
        }
        for _ in splits[replica + 1] - splits[replica]..width {
            sequences.push(SequenceInfo {
                id,
                is_padding: true,
                active_tokens: smallvec::smallvec![0],
                ..SequenceInfo::default()
            });
            tokens.push(0);
            cache_lengths.push(0);
            draft_tokens.push(smallvec::smallvec![pad_draft; inputs.drafts_width()]);
            sampling.per_row_seed.push(0);
            sampling.per_row_temperature.push(0.0);
            sampling.per_row_top_k.push(1);
            sampling.per_row_top_p.push(1.0);
            if let Some(masks) = masks.as_mut() {
                masks.push(vec![None; inputs.drafts_width() + 1]);
            }
            if let Some(scores) = per_row_scores.as_mut() {
                scores.push(smallvec::smallvec![0.0; inputs.next_k]);
            }
            row_offsets.push(u32::try_from(tokens.len()).expect("tokens fit u32"));
        }
    }
    let padded = ReadyBatch {
        batch_id: batch.batch_id,
        sampled: batch.sampled,
        sequences,
        tokens,
        row_offsets,
        kv_inputs: KVCacheInputs {
            classes: batch
                .kv_inputs
                .classes
                .iter()
                .map(|_| KVClassInputs {
                    cache_lengths: cache_lengths.clone(),
                    ..KVClassInputs::default()
                })
                .collect(),
            per_group_dispatch_metadata: batch.kv_inputs.per_group_dispatch_metadata.clone(),
        },
        data_parallel_splits: (0..=dp).map(|r| r * width).collect(),
        spec_bitmasks: masks,
        grammar_mask_gate: batch.grammar_mask_gate.clone(),
        ..ReadyBatch::default()
    };
    let mut padded = padded;
    let mut reserve = SmallVec::new();
    if let Some(kv) = unified {
        let mut spare_tables = spare.map_or_else(SmallVec::new, ReplicaPadded::into_tables);
        // Over the unified cache each replica's pool grows its step with inert
        // rows (each leaf's null page), so the padding rows read and write
        // only null pages and no scratch claim exists.
        let steps: SmallVec<[std::sync::Arc<engine_core::KvStepInputs>; 1]> = (0..dp)
            .map(|r| {
                let real = batch
                    .kv_step(r)
                    .expect("an adapter over the unified cache needs each replica's KV step");
                let mut step = pad_step_without_luts(real, width, kv.bindings());
                if let Some(records) = records {
                    step.max_lengths = records.max_lengths;
                    step.mixed_step_split = records.mixed_step_split;
                    step.per_group_dispatch
                        .clone_from(&records.per_group_dispatch);
                    step.per_group_draft_dispatch
                        .clone_from(&records.per_group_draft_dispatch);
                }
                std::sync::Arc::new(step)
            })
            .collect();
        let lut_width = steps[0].lut_width as usize;
        let unpadded = splits.windows(2).all(|w| w[1] - w[0] == width);
        padded.kv_inputs =
            group_inputs_with(&batch.kv_steps[..dp], kv.bindings(), |group, leaf, luts| {
                let spare = spare_tables.get_mut(group).and_then(Option::take);
                if unpadded
                    && let Some(class) = batch.kv_inputs.classes.get(group)
                    && class.lookup_table.len() == size * lut_width
                {
                    reserve.resize(group + 1, None);
                    // Borrowed batch tables cannot be kept as reusable spares.
                    reserve[group] = spare;
                    return class.lookup_table.clone();
                }
                let mut table = spare.unwrap_or_default();
                let rows = table
                    .unshared_mut()
                    .expect("a spare from into_tables is unshared");
                rows.clear();
                rows.reserve_exact(size * lut_width);
                for (replica, lut) in luts.iter().enumerate() {
                    rows.extend_from_slice(&lut.rows);
                    rows.resize(
                        (replica + 1) * width * lut_width,
                        kv.bindings()[usize::from(leaf.0)].null_id,
                    );
                }
                table
            });
        for class in &mut padded.kv_inputs.classes {
            // `group_inputs_with` regroups the real steps, which carry no padding rows; restore the padded lengths.
            class.cache_lengths.clone_from(&cache_lengths);
        }
        padded.kv_steps = steps;
    }
    ReplicaPadded {
        batch: padded,
        inputs: SpecStepInputs {
            batch_size: size,
            k,
            next_k: inputs.next_k,
            draft_tokens,
            sampling,
            per_row: match (per_row_scores, per_row) {
                (Some(draft_scores), Some(carrier)) => Some(Box::new(PerRowVerify {
                    draft_scores,
                    score_coeffs: carrier.score_coeffs.clone(),
                })),
                (None, None) => None,
                _ => unreachable!("the scores and the carrier exist together"),
            },
        },
        rows,
        reserve,
    }
}

/// The outputs of the real rows, which sit at `rows` of a padded step.
#[must_use]
pub fn real_spec_outputs(outputs: &SpecStepOutputs, rows: &[usize]) -> SpecStepOutputs {
    // The confidence outputs slice with the same rows the drafts do;
    // head-off (`None`) stays head-off.
    let confidence = |values: &Option<Box<DraftScoreRows>>| {
        values.as_ref().map(|rows_of| {
            Box::new(
                rows.iter()
                    .map(|&r| rows_of[r].clone())
                    .collect::<DraftScoreRows>(),
            )
        })
    };
    SpecStepOutputs {
        num_accepted: rows.iter().map(|&r| outputs.num_accepted[r]).collect(),
        next_tokens: rows.iter().map(|&r| outputs.next_tokens[r]).collect(),
        next_draft_tokens: rows
            .iter()
            .map(|&r| outputs.next_draft_tokens[r].clone())
            .collect(),
        next_draft_scores: confidence(&outputs.next_draft_scores),
        verify_lengths: outputs
            .verify_lengths
            .as_ref()
            .map(|lengths| rows.iter().map(|&r| lengths[r]).collect()),
        replayed_captured: outputs.replayed_captured,
    }
}

/// The feed's previous-to-current row map in launched rows. `mapping` maps the
/// previous step's real rows to the current step's, with the current step's
/// real row count meaning none; previous padding rows map to none, so the
/// feed scatters nothing from them and bumps no padding row's cache length.
/// `previous_rows`/`previous_size` place the previous step's real rows in
/// the rows it launched, `rows`/`size` the current step's.
pub(crate) fn padded_mapping(
    mapping: &[i64],
    previous_rows: &[usize],
    previous_size: usize,
    rows: &[usize],
    size: usize,
) -> Vec<i64> {
    let none = i64::try_from(size).expect("rows fit i64");
    let mut padded = vec![none; previous_size];
    for (previous, &current) in mapping.iter().enumerate() {
        if let (Some(&from), Some(&to)) = (
            previous_rows.get(previous),
            usize::try_from(current).ok().and_then(|c| rows.get(c)),
        ) {
            padded[from] = i64::try_from(to).expect("rows fit i64");
        }
    }
    padded
}

/// FNV-1a over a boot target list, so a golden test can pin a long list's
/// exact order without spelling every entry.
#[must_use]
pub fn target_fingerprint(targets: &[(usize, usize)]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &(rows, bound) in targets {
        for byte in (rows as u64)
            .to_le_bytes()
            .into_iter()
            .chain((bound as u64).to_le_bytes())
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

#[cfg(test)]
mod capture_tests {
    use std::collections::HashSet;

    use super::*;

    /// Each device is held to its own floor: one with less free than another
    /// device's floor but more than its own is not short.
    #[test]
    fn the_capture_floor_is_checked_per_device() {
        let rt = engine_core::test_util::FakeBridge::new();
        let floor = [3000, 1000];
        rt.set_device_memory(vec![(4000, 3500), (4000, 2000)]);
        assert!(!below_capture_floor(&rt, &floor));
        rt.set_device_memory(vec![(4000, 2500), (4000, 2000)]);
        assert!(below_capture_floor(&rt, &floor));
        rt.set_device_memory(vec![(4000, 3500), (4000, 500)]);
        assert!(below_capture_floor(&rt, &floor));
        assert!(!below_capture_floor(&rt, &[0, 0]), "no floor");
    }

    #[test]
    fn warm_sampling_validates_canonical_keys_and_preserves_order() {
        let buckets = parse_warm_sampling(" -1:1.0, -1:0.9,1:1,64:0.5,-1:1 ").unwrap();
        let keys: Vec<_> = buckets.iter().map(|&(k, p)| (k, p.to_bits())).collect();
        assert_eq!(
            keys,
            [
                (-1, 1.0_f32.to_bits()),
                (-1, 0.9_f32.to_bits()),
                (1, 1.0_f32.to_bits()),
                (64, 0.5_f32.to_bits())
            ]
        );
        for invalid in [
            "", "-1", "0:1", "3:1", "-2:1", "2:0.99", "2:NaN", "2:inf", "1:1,",
        ] {
            assert!(parse_warm_sampling(invalid).is_err(), "{invalid}");
        }
        for bucket in buckets {
            let mut batch = crate::graph_capture_manager::build_synthetic_batch_nongreedy(2, 0);
            set_warm_sampling(&mut batch, bucket);
            let sampling = crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
            assert_eq!(capture_sampling(&sampling), (bucket.0, bucket.1.to_bits()));
            assert_eq!(sampling.per_row_top_k.as_slice(), [bucket.0; 2]);
        }
    }

    #[test]
    fn default_rows_are_every_row_count_for_dspark() {
        if std::env::var("MACH_M3_CAPTURE_ROWS").is_err() {
            assert!(m3_capture_row_ladder(0).is_empty());
            assert_eq!(m3_capture_row_ladder(5), [1, 2, 3, 4, 5]);
        }
    }

    #[test]
    fn configured_rows_are_sorted_capped_and_end_at_the_limit() {
        assert_eq!(
            parse_capture_rows("8, 3,1,2,3,x,0,200", 16),
            [1, 2, 3, 8, 16]
        );
        assert_eq!(
            parse_capture_rows("1,2,3,4,5,6,7,8", 8),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert!(parse_capture_rows("", 8).is_empty());
        assert!(parse_capture_rows("0,x", 8).is_empty());
    }

    #[test]
    fn ladder_caps_and_rounds_up_without_skipping_the_limit() {
        assert!(capture_row_ladder(0).is_empty());
        assert_eq!(capture_row_ladder(1), [1]);
        assert_eq!(capture_row_ladder(15), [1, 2, 4, 8, 12, 15]);
        assert_eq!(
            capture_row_ladder(128),
            [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
        );
        for max in [1, 3, 15, 64, 100, 256] {
            let ladder = m3_capture_row_ladder(max);
            for rows in 0..=max {
                let bucket = capture_row_bucket(rows, max);
                assert!(bucket >= rows && bucket <= max);
                assert!(ladder.contains(&bucket));
            }
        }
    }

    #[test]
    fn random_replica_mixes_have_only_ladder_many_row_shapes() {
        let mut seed = 42_u64;
        for dp in [2, 4, 8] {
            for max in [64, 128, 256] {
                let mut shapes = HashSet::new();
                for _ in 0..256 {
                    let mut splits = smallvec::smallvec![0];
                    let mut widest = 0;
                    for _ in 0..dp {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let rows = usize::try_from(seed >> 32).unwrap() % (max + 1);
                        widest = widest.max(rows);
                        splits.push(splits.last().unwrap() + rows);
                    }
                    let size = *splits.last().unwrap();
                    let mut batch = crate::graph_capture_manager::build_synthetic_batch(size, 16);
                    batch.data_parallel_splits = splits;
                    batch.kv_inputs.class0_mut().cache_lengths = smallvec::smallvec![16; size];
                    let inputs = SpecStepInputs {
                        batch_size: size,
                        k: 7,
                        next_k: 7,
                        draft_tokens: (0..size).map(|_| smallvec::smallvec![0; 7]).collect(),
                        sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(
                            &batch,
                        ),
                        per_row: None,
                    };
                    let scratch: Vec<_> = (0..dp).map(pad_scratch_id).collect();
                    let padded = pad_replicas_to(
                        &batch,
                        &inputs,
                        &scratch,
                        None,
                        capture_row_bucket(widest, max),
                    );
                    let plan = crate::minimax_m3_dspark_input_map::DsparkStepPlan::new(
                        &padded.batch,
                        7,
                        7,
                        0,
                        |rows, _, reach| {
                            engine_kv::dispatch::compute_num_partitions(
                                rows,
                                reach as usize,
                                1,
                                148,
                            )
                        },
                        true,
                    );
                    let shape = plan.shape(&padded.inputs);
                    assert!(shape.rows[..dp].iter().all(|&r| r == shape.rows[0]));
                    shapes.insert(shape);
                    for (real, &row) in padded.rows.iter().enumerate() {
                        assert_eq!(padded.batch.tokens[row], batch.tokens[real]);
                        assert_eq!(
                            padded.inputs.sampling.per_row_seed[row],
                            inputs.sampling.per_row_seed[real]
                        );
                    }
                }
                assert!(shapes.len() <= m3_capture_row_ladder(max).len());
            }
        }
    }

    #[test]
    fn sampling_buckets_preserve_device_values_and_unrestricted_k() {
        let batch = crate::graph_capture_manager::build_synthetic_batch_nongreedy(2, 1);
        let mut sampling = crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch);
        sampling.per_row_top_k = smallvec::smallvec![33, 40];
        sampling.per_row_top_p = smallvec::smallvec![0.91, 0.97];
        sampling.max_k = 40;
        sampling.min_top_p = 0.91;
        assert_eq!(capture_sampling(&sampling), (64, 0.9_f32.to_bits()));
        assert_eq!(sampling.per_row_top_k.as_slice(), [33, 40]);
        assert_eq!(
            sampling
                .per_row_top_p
                .iter()
                .map(|p| p.to_bits())
                .collect::<Vec<_>>(),
            [0.91_f32.to_bits(), 0.97_f32.to_bits()]
        );
        for (k, expected) in [(-1, -1), (1, 1), (2, 2), (3, 4), (65, 128)] {
            sampling.max_k = k;
            assert_eq!(capture_sampling(&sampling).0, expected);
        }
        for (p, expected) in [(1.0_f32, 1.0_f32), (0.99, 0.9), (0.89, 0.5), (0.4, 0.0)] {
            sampling.min_top_p = p;
            assert_eq!(capture_sampling(&sampling).1, expected.to_bits());
            assert!(expected <= p);
        }
    }

    #[test]
    fn the_default_warm_bucket_is_where_default_traffic_lands() {
        let defaults = SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_k: 50_000,
            top_p: 0.95,
            min_p: 0.0,
            seed: 7,
            thinking_temperature: None,
        };
        if std::env::var("MACH_M3_SPEC_WARM_SAMPLING").is_err() {
            assert_eq!(spec_warm_sampling(&defaults), [(65_536, 0.9)]);
            let greedy = SamplerConfig::default();
            assert_eq!(spec_warm_sampling(&greedy)[0].0, 1);
        }
    }

    /// A count that falls at a probe point trips the bisection's
    /// monotonicity check in a debug build instead of skipping a count.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "split-K count falls")]
    fn split_k_lengths_by_refuses_a_count_that_falls() {
        let _ = split_k_lengths_by(1024, |len| {
            if (256..512).contains(&len) {
                0
            } else {
                1 + len / 512
            }
        });
    }

    /// A per-row step's pad rows carry MAGIC drafts, which the graph floors
    /// below every real row; a step without the carrier pads zeros as before.
    #[test]
    fn only_a_per_row_pad_carries_magic_drafts() {
        let mut batch = crate::graph_capture_manager::build_synthetic_batch(1, 16);
        batch.data_parallel_splits = smallvec::smallvec![0, 1, 1];
        batch.kv_inputs.class0_mut().cache_lengths = smallvec::smallvec![16];
        let mut inputs = SpecStepInputs {
            batch_size: 1,
            k: 2,
            next_k: 2,
            draft_tokens: smallvec::smallvec![smallvec::smallvec![7, 8]],
            sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch),
            per_row: None,
        };
        let scratch: Vec<_> = (0..2).map(pad_scratch_id).collect();
        let plain = pad_replicas(&batch, &inputs, &scratch, None);
        assert_eq!(plain.inputs.draft_tokens[0].as_slice(), [7, 8]);
        assert_eq!(plain.inputs.draft_tokens[1].as_slice(), [0, 0]);

        inputs.k = 1;
        inputs.next_k = 3;
        inputs.draft_tokens = smallvec::smallvec![smallvec::smallvec![7, 8, 9]];
        inputs.per_row = Some(Box::new(PerRowVerify {
            draft_scores: smallvec::smallvec![smallvec::smallvec![0.5; 3]],
            score_coeffs: smallvec::smallvec![0.0; 4],
        }));
        let per_row = pad_replicas(&batch, &inputs, &scratch, None);
        let magic = engine_core::MAGIC_DRAFT_TOKEN_ID;
        assert_eq!(per_row.inputs.draft_tokens[0].as_slice(), [7, 8, 9]);
        assert_eq!(per_row.inputs.draft_tokens[1].as_slice(), [magic; 3]);
        per_row
            .inputs
            .validate()
            .expect("the padded step is well formed");
    }

    #[test]
    fn split_k_lengths_reach_each_count_once_from_its_shortest_length() {
        let found = split_k_lengths(1, 1 << 20, 15, 1, 148);
        let counts: Vec<_> = found.iter().map(|&(c, _)| c).collect();
        assert_eq!(counts, [1, 2, 4, 8, 16, 32]);
        assert!(found.windows(2).all(|w| w[0].1 < w[1].1));
        // A wide replica is occupancy-bound, so a long context adds no count.
        assert_eq!(split_k_lengths(128, 1 << 20, 15, 4, 148).len(), 1);
        assert!(
            split_k_lengths(1, 600, 15, 1, 148)
                .iter()
                .all(|&(_, l)| l <= 600)
        );
    }
}

#[cfg(test)]
mod padded_table_tests {
    use std::sync::Arc;

    use engine_core::{BatchRow, BatchView, KvAdmit, StepPhase, kv_step_adapt::group_inputs};
    use engine_kv::{UnifiedKvCache, pool::testing::TestSpec};

    use super::*;
    use crate::{
        kv_leaves::pad_step,
        mixed_verify_conformance::verify_inputs,
        unified_test_rig::{Rig, Row},
    };

    const K: usize = 3;

    fn dp_batch(kv: &UnifiedKv, per_replica: &[usize]) -> (ReadyBatch, SpecStepInputs) {
        let mut next_id = 1_u64;
        let mut rows = Vec::new();
        let mut steps = Vec::new();
        for (replica, &count) in per_replica.iter().enumerate() {
            let mut batch_rows = Vec::new();
            for _ in 0..count {
                let id = RequestId(next_id);
                kv.cache()
                    .admit(&KvAdmit {
                        id,
                        tokens: &[0_u32; 32],
                        media: &[],
                        through: 32,
                        replica: u32::try_from(replica).expect("replica fits u32"),
                        tier: None,
                        hint: None,
                    })
                    .expect("admit");
                kv.cache().grow(id, 40, 0).expect("grow");
                batch_rows.push(BatchRow {
                    id,
                    cache_len: 32,
                    query_len: 1,
                    phase: StepPhase::Decode,
                    speculative: true,
                    discarded_tail: 0,
                });
                rows.push(Row::verify(next_id, 32, 1).on(u32::try_from(replica).unwrap()));
                next_id += 1;
            }
            steps.push(kv.cache().build_step_for(
                u32::try_from(replica).expect("replica fits u32"),
                &BatchView {
                    forward: 1,
                    rows: &batch_rows,
                    pad_to: batch_rows.len(),
                    decode_width: 1,
                },
            ));
        }
        let mut batch = Rig::shell(&rows);
        batch.data_parallel_splits.push(0);
        let mut at = 0;
        for &count in per_replica {
            at += count;
            batch.data_parallel_splits.push(at);
        }
        batch.attach_kv_steps(steps, kv.bindings());
        let inputs = verify_inputs(&mut batch, K, K);
        (batch, inputs)
    }

    fn unified(dp: u32) -> UnifiedKv {
        let ts = TestSpec::new().full("g0", 1).full("g1", 2).max_batch(8);
        let mut spec = ts.spec();
        spec.dp_degree = dp;
        UnifiedKv::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(160)))
    }

    fn scratch(dp: usize) -> Vec<RequestId> {
        (0..dp).map(|r| RequestId(u64::MAX - r as u64)).collect()
    }

    #[test]
    fn the_padded_tables_equal_the_two_pass_build() {
        let mut spare = None;
        for per_replica in [
            &[1, 3, 2, 2][..],
            &[3, 1, 1, 2][..],
            &[2, 2, 2, 2][..],
            &[1, 1, 1, 1][..],
            &[4, 1][..],
        ] {
            let kv = unified(u32::try_from(per_replica.len()).unwrap());
            let (batch, inputs) = dp_batch(&kv, per_replica);
            let dp = per_replica.len();
            let padded =
                pad_replicas_reusing(&batch, &inputs, &scratch(dp), Some(&kv), spare.take(), None);
            let width = *per_replica.iter().max().unwrap();
            let old_steps: Vec<_> = (0..dp)
                .map(|r| Arc::new(pad_step(batch.kv_step(r).unwrap(), width, kv.bindings())))
                .collect();
            let old = group_inputs(&old_steps, kv.bindings());
            let new = &padded.batch.kv_inputs;
            assert_eq!(new.classes.len(), old.classes.len(), "{per_replica:?}");
            for (g, (new, old)) in new.classes.iter().zip(&old.classes).enumerate() {
                assert_eq!(
                    new.lookup_table.as_slice(),
                    old.lookup_table.as_slice(),
                    "{per_replica:?} group {g}"
                );
                assert_eq!(new.cache_lengths, old.cache_lengths, "{per_replica:?}");
                assert_eq!(new.max_lengths, old.max_lengths, "{per_replica:?}");
                assert_eq!(new.lut_width, old.lut_width, "{per_replica:?}");
                let null = kv.bindings()[usize::from(kv.group_leaf(g).0)].null_id;
                assert!(
                    new.lookup_table.iter().any(|&p| p != null),
                    "the fixture's table is empty"
                );
            }
            for (new, old) in padded.batch.kv_steps.iter().zip(&old_steps) {
                assert_eq!(new.rows, old.rows, "{per_replica:?}");
                assert_eq!(new.cache_lengths, old.cache_lengths, "{per_replica:?}");
                assert!(new.luts.is_empty());
            }
            spare = Some(padded.release_shared_tables());
        }
    }

    #[test]
    fn a_level_batch_shares_its_tables_and_a_ragged_one_builds_its_own() {
        let kv = unified(4);
        let (level, inputs) = dp_batch(&kv, &[2, 2, 2, 2]);
        let padded = pad_replicas(&level, &inputs, &scratch(4), Some(&kv));
        for (new, real) in padded
            .batch
            .kv_inputs
            .classes
            .iter()
            .zip(&level.kv_inputs.classes)
        {
            assert_eq!(new.lookup_table.as_ptr(), real.lookup_table.as_ptr());
        }
        let kv = unified(4);
        let (ragged, inputs) = dp_batch(&kv, &[1, 2, 2, 2]);
        let padded = pad_replicas(&ragged, &inputs, &scratch(4), Some(&kv));
        for (new, real) in padded
            .batch
            .kv_inputs
            .classes
            .iter()
            .zip(&ragged.kv_inputs.classes)
        {
            assert_ne!(new.lookup_table.as_ptr(), real.lookup_table.as_ptr());
        }
    }

    #[test]
    fn alternating_level_and_ragged_batches_allocate_one_table_per_group() {
        let kv = unified(4);
        let (ragged, ragged_inputs) = dp_batch(&kv, &[1, 2, 2, 2]);
        let kv_level = unified(4);
        let (level, level_inputs) = dp_batch(&kv_level, &[2, 2, 2, 2]);
        let scratch = scratch(4);
        let tables = |padded: &ReplicaPadded| -> Vec<*const u32> {
            padded
                .batch
                .kv_inputs
                .classes
                .iter()
                .map(|class| class.lookup_table.as_ptr())
                .collect()
        };

        let first = pad_replicas_reusing(&ragged, &ragged_inputs, &scratch, Some(&kv), None, None);
        let owned = tables(&first);
        let mut spare = first;
        for round in 0..4 {
            let shared = pad_replicas_reusing(
                &level,
                &level_inputs,
                &scratch,
                Some(&kv_level),
                Some(spare),
                None,
            );
            let real: Vec<*const u32> = level
                .kv_inputs
                .classes
                .iter()
                .map(|class| class.lookup_table.as_ptr())
                .collect();
            assert_eq!(
                tables(&shared),
                real,
                "round {round}: the level batch shares"
            );
            let again = pad_replicas_reusing(
                &ragged,
                &ragged_inputs,
                &scratch,
                Some(&kv),
                Some(shared),
                None,
            );
            assert_eq!(
                tables(&again),
                owned,
                "round {round}: a ragged padding allocated afresh"
            );
            spare = again;
        }
    }

    #[test]
    fn a_shared_table_is_not_retained_across_paddings() {
        let kv = unified(4);
        let (mut level, inputs) = dp_batch(&kv, &[2, 2, 2, 2]);
        let handed = pad_replicas(&level, &inputs, &scratch(4), Some(&kv)).release_shared_tables();
        assert!(
            handed
                .batch
                .kv_inputs
                .classes
                .iter()
                .all(|class| class.lookup_table.is_empty()),
            "level batch tables are released while the source batch remains alive"
        );
        assert!(handed.into_tables().iter().all(Option::is_none));
        for class in &mut level.kv_inputs.classes {
            assert!(
                class.lookup_table.unshared_mut().is_some(),
                "a handed-back padding kept the batch's table"
            );
        }
        let first = pad_replicas(&level, &inputs, &scratch(4), Some(&kv));
        let second =
            pad_replicas_reusing(&level, &inputs, &scratch(4), Some(&kv), Some(first), None);
        assert!(second.reserve.iter().all(Option::is_none));
        drop(second);
        for class in &mut level.kv_inputs.classes {
            assert!(
                class.lookup_table.unshared_mut().is_some(),
                "a dropped padding released the batch's table"
            );
        }
    }
}
