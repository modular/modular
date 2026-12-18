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
//! Capture and warmup batches over the unified KV cache.
//!
//! Warmups get real pages through the same allocator as
//! serving: a reserved request per synthetic row, admitted against the pool,
//! stamped by `build_step_for` and released after the forward, instead of
//! "row `i` borrows free slot `i`". Padded rows need no scratch claim: they
//! are inert by construction ([`crate::kv_leaves::pad_step_without_luts`]).

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use engine_core::{
    BatchRow, BatchView, KvAdmit, KvDemand, KvRelease, KvStepInputs, ReadyBatch, RequestId,
    RuntimeBridge, SequenceInfo, StepPhase, pipeline_artifact::PrefillContextParallel,
    ready_batch::SpecStepPlan,
};
use engine_kv::pool::recurrent::WARMUP_FORWARD_BASE;
use smallvec::smallvec;
use tracing::{debug, info, warn};

use crate::kv_leaves::UnifiedKv;

/// Warmup forwards count from here so they can never collide with a real
/// forward's stamp, and the pool knows them for warmup forwards (it never
/// waits for one to retire).
static WARMUP_FORWARD: AtomicU64 = AtomicU64::new(WARMUP_FORWARD_BASE);

/// One synthetic row: its replica pool and how much it holds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WarmRow {
    pub replica: u32,
    /// Tokens resident before the forward.
    pub cache_len: usize,
    /// Query tokens of the forward.
    pub query_len: usize,
    pub prefill: bool,
}

impl WarmRow {
    /// The row's end and its first query position, as the KV cache takes them.
    fn span(&self, reserve: usize) -> (u32, u32) {
        let end = u32::try_from(self.cache_len + self.query_len + reserve)
            .expect("warmup length fits u32");
        let min_q = u32::try_from(self.cache_len).expect("warmup length fits u32");
        (end, min_q)
    }
}

/// The requests a warmup batch holds, released with [`release`].
#[derive(Debug)]
pub struct Claim {
    pub ids: Vec<RequestId>,
}

/// Admit one reserved request per row (grown to cover its forward) and build
/// each replica's step inputs. `None` when the pool cannot hold them; nothing
/// stays admitted then.
///
/// A row holds what a served row of its shape holds: admitted through its
/// first token, then grown over the forward with queries from `cache_len`.
/// Admitting the whole row as one chunk charges every window leaf a page per
/// page of context, which at the 1M bucket can never fit the pool even though
/// a served 1M row (chunked, its window reclaimed) does.
///
/// A batch the pool cannot hold is refused before any row is admitted: most
/// capture probes at a long max length miss, and admitting rows until the
/// pool runs out costs a pool's worth of page work per miss.
///
/// Each row's admitted span runs `reserve` tokens past its forward.
pub(crate) fn claim(
    kv: &UnifiedKv,
    ids: &[RequestId],
    rows: &[WarmRow],
    reserve: usize,
) -> Option<(Claim, Vec<KvStepInputs>)> {
    assert_eq!(ids.len(), rows.len());
    // A stand-in cache holds one huge page and admits nothing: every row
    // reads and writes the null page at the lengths it names, so any shape
    // fits and only the memory the forward allocates is real.
    if kv.is_stand_in() {
        return Some((Claim { ids: Vec::new() }, null_steps(kv, ids, rows)));
    }
    if !fits(kv, rows, reserve) {
        debug!(
            rows = rows.len(),
            cache_len = rows.first().map_or(0, |r| r.cache_len),
            "warmup batch refused by the pool pre-check"
        );
        return None;
    }
    if !admit(kv, ids, rows, reserve) {
        return None;
    }
    let cache = kv.cache();
    let forward = WARMUP_FORWARD.fetch_add(1, Ordering::Relaxed);
    let mut steps = Vec::with_capacity(kv.replicas());
    for replica in 0..kv.replicas() {
        let batch_rows = batch_rows(ids, rows, replica);
        steps.push(cache.build_step_for(
            u32::try_from(replica).expect("replica"),
            &view(forward, &batch_rows),
        ));
    }
    Some((Claim { ids: ids.to_vec() }, steps))
}

/// Each replica's step of `rows` with no request admitted: every page is the
/// null page.
fn null_steps(kv: &UnifiedKv, ids: &[RequestId], rows: &[WarmRow]) -> Vec<KvStepInputs> {
    let cache = kv.cache();
    let forward = WARMUP_FORWARD.fetch_add(1, Ordering::Relaxed);
    (0..kv.replicas())
        .map(|replica| {
            let batch_rows = batch_rows(ids, rows, replica);
            cache.null_step_for(
                u32::try_from(replica).expect("replica"),
                &view(forward, &batch_rows),
            )
        })
        .collect()
}

/// One replica's step of `rows` in `forward`. Its query bound is the widest
/// decode row's, `1 + k` on a verify step, as a served step records it.
fn view(forward: u64, rows: &[BatchRow]) -> BatchView<'_> {
    BatchView {
        forward,
        rows,
        pad_to: rows.len(),
        decode_width: rows
            .iter()
            .filter(|row| row.phase == StepPhase::Decode)
            .map(|row| row.query_len)
            .max()
            .unwrap_or(1),
    }
}

/// A capture probe that claims nothing: `counts[r]` decode rows on replica
/// `r`, each holding `cache_length` tokens and querying one token and `width`
/// drafts, every page it reads or writes the null page. A captured graph
/// records the tables' addresses, not their contents, so a probe the pool
/// could never hold captures the same graph a served step of its shape
/// replays. When `verify`, a speculative graph's step, every row verifies
/// `width` drafts, none at width 0 (the warmup itself stages
/// `Verify { k: 0 }` by hand below), and samples, as
/// [`claim_verify_rows`]'s do; otherwise it is a plain decode step.
#[must_use]
pub fn null_probe(
    kv: &UnifiedKv,
    counts: &[usize],
    cache_length: usize,
    width: usize,
    verify: bool,
) -> ReadyBatch {
    null_probe_at_query(kv, counts, cache_length, width, verify, 1 + width)
}

/// [`null_probe`] with the query bound its step records stage: a per-row
/// export's graph gives a verify row up to the export's `K + 1` query
/// rows, so its probes stage that bound while the plan width keeps the
/// staged verify width.
#[must_use]
pub fn null_probe_at_query(
    kv: &UnifiedKv,
    counts: &[usize],
    cache_length: usize,
    width: usize,
    verify: bool,
    records_query: usize,
) -> ReadyBatch {
    debug_assert!(
        verify || width == 0,
        "a plain decode step verifies no drafts"
    );
    let (mut batch, rows) =
        synthetic_decode(counts, cache_length, records_query, verify.then_some(width));
    // The probe serves no request; the step-timing feed skips it by this
    // marker, poll included.
    batch.inert = true;
    let ids: Vec<RequestId> = batch.sequences.iter().map(|seq| seq.id).collect();
    let steps = null_steps(kv, &ids, &rows);
    batch.attach_kv_steps(steps, kv.bindings());
    batch
}

/// The rows of `replica`, as a step takes them.
fn batch_rows(ids: &[RequestId], rows: &[WarmRow], replica: usize) -> Vec<BatchRow> {
    ids.iter()
        .zip(rows)
        .filter(|(_, r)| r.replica as usize == replica)
        .map(|(id, r)| BatchRow {
            id: *id,
            cache_len: u32::try_from(r.cache_len).expect("warmup length fits u32"),
            query_len: u32::try_from(r.query_len).expect("warmup width fits u32"),
            phase: if r.prefill {
                StepPhase::Prefill
            } else {
                StepPhase::Decode
            },
            speculative: false,
            discarded_tail: 0,
        })
        .collect()
}

/// Whether every replica's pool holds `rows` as [`admit`] takes them: what
/// each row holds, plus the successor page the last admission gates on.
fn fits(kv: &UnifiedKv, rows: &[WarmRow], reserve: usize) -> bool {
    let cache = kv.cache();
    (0..kv.replicas()).all(|replica| {
        let replica = u32::try_from(replica).expect("replica");
        let mine: Vec<&WarmRow> = rows.iter().filter(|r| r.replica == replica).collect();
        let demand: Vec<KvDemand> = mine
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let (through, min_q) = r.span(reserve);
                cache.demand_for_grown_admit(replica, through, min_q, i + 1 == mine.len())
            })
            .collect();
        cache.can_satisfy(replica, &demand)
    })
}

/// Admit one reserved request per row, all or none.
fn admit(kv: &UnifiedKv, ids: &[RequestId], rows: &[WarmRow], reserve: usize) -> bool {
    let cache = kv.cache();
    let mut held: Vec<RequestId> = Vec::new();
    let undo = |held: &[RequestId]| {
        for id in held {
            drop(cache.release(*id, KvRelease::Cancel));
        }
    };
    for (id, row) in ids.iter().zip(rows) {
        let (end, min_q) = row.span(reserve);
        let tokens = vec![0u32; end as usize];
        let admitted = cache.admit(&KvAdmit {
            id: *id,
            tokens: &tokens,
            media: &[],
            through: 1,
            replica: row.replica,
            hint: None,
        });
        if let Err(refusal) = admitted {
            debug!(
                replica = row.replica,
                cache_len = row.cache_len,
                query_len = row.query_len,
                %refusal,
                "warmup row refused KV admission"
            );
            undo(&held);
            return false;
        }
        held.push(*id);
        if let Err(oom) = cache.grow(*id, end, min_q) {
            debug!(
                replica = row.replica,
                cache_len = row.cache_len,
                query_len = row.query_len,
                %oom,
                "warmup row could not grow over its forward"
            );
            undo(&held);
            return false;
        }
    }
    true
}

/// Release every request of `claim`. The forward has completed, so the leases
/// drop at once.
pub fn release(kv: &UnifiedKv, claim: &Claim) {
    for id in &claim.ids {
        drop(kv.cache().release(*id, KvRelease::Cancel));
    }
}

/// A one-token decode batch of `batch_size` rows, each holding `cache_length`
/// tokens, spread over the replicas as `counts` says (`counts.len()` is the DP
/// degree; a single entry is the ordinary case).
pub(crate) fn claim_decode(
    kv: &UnifiedKv,
    counts: &[usize],
    cache_length: usize,
) -> Option<(ReadyBatch, Claim)> {
    let (batch, rows) = synthetic_decode(counts, cache_length, 1, None);
    claim_rows(kv, batch, &rows, 0)
}

/// Reserves the drafter's writes beyond the verify query on each replica.
#[must_use = "the claim must be held while its rows are read and released after"]
pub fn claim_verify_rows(
    kv: &UnifiedKv,
    counts: &[usize],
    cache_length: usize,
    k: usize,
    reserve: usize,
) -> Option<(ReadyBatch, Claim)> {
    let (batch, rows) = synthetic_decode(counts, cache_length, 1 + k, Some(k));
    claim_rows(kv, batch, &rows, reserve)
}

/// The eager decode steps a decode warmup runs, as rows per replica: the
/// widest batch, `rows` spread over `replicas` the scheduler's way, then one
/// row per replica when that is narrower. A graph that branches on the step's
/// rows (a decode-sized cond) runs other kernels below the widest batch, and
/// a kernel's first launch inside a capture is refused, so the narrow step
/// launches them eagerly before capture.
#[must_use]
pub fn decode_warmup_counts(rows: usize, replicas: usize) -> Vec<Vec<usize>> {
    let (rows, replicas) = (rows.max(1), replicas.max(1));
    let widest = (0..replicas)
        .map(|r| rows / replicas + usize::from(r < rows % replicas))
        .collect();
    let mut steps = vec![widest];
    if rows > replicas {
        steps.push(vec![1; replicas]);
    }
    steps
}

/// Runs a verify probe on real reserved pages, releasing them after the forward.
pub fn verify(
    rt: &mut dyn RuntimeBridge,
    kv: &UnifiedKv,
    counts: &[usize],
    cache_length: usize,
    k: usize,
    forward: impl FnOnce(&mut dyn RuntimeBridge, &mut ReadyBatch) -> bool,
) -> bool {
    let Some((mut batch, held)) = claim_verify_rows(kv, counts, cache_length, k, 0) else {
        return false;
    };
    kv.apply_step_ops(rt, &batch.kv_steps);
    let succeeded = forward(rt, &mut batch);
    rt.synchronize_devices();
    release(kv, &held);
    succeeded
}

/// One eager decode step on the stand-in `kv`, for the memory ledger:
/// `counts[r]` rows on replica `r`, each holding `cache_length` tokens, every
/// row on the null page, verifying `verify` drafts a row when the decoder
/// verifies them. `forward` runs it. Returns whether it ran and reported
/// success; a sized pool, which cannot hold the widest batch at the longest
/// context, runs nothing.
pub fn stand_in_decode(
    rt: &mut dyn RuntimeBridge,
    kv: &UnifiedKv,
    counts: &[usize],
    cache_length: usize,
    verify: Option<usize>,
    forward: impl FnOnce(&mut dyn RuntimeBridge, &mut ReadyBatch) -> bool,
) -> bool {
    if !kv.is_stand_in() {
        return false;
    }
    let claimed = match verify {
        None => claim_decode(kv, counts, cache_length),
        Some(k) => claim_verify_rows(kv, counts, cache_length, k, 0),
    };
    let (mut batch, held) = claimed.expect("a stand-in claims any batch");
    kv.apply_step_ops(rt, &batch.kv_steps);
    let started = Instant::now();
    let succeeded = forward(rt, &mut batch);
    release(kv, &held);
    info!(
        ?counts,
        cache_length,
        ?verify,
        succeeded,
        secs = started.elapsed().as_secs_f64(),
        "decode warmup complete"
    );
    succeeded
}

/// The widest mixed verify step a scheduler of `rows` rows over `replicas`
/// replicas runs, for [`stand_in_mixed`]: on each replica the widest decode's
/// rows less the prompt's, beside one prompt chunk of the replica's share of
/// `prefill_cap` less those rows' tokens, which the scheduler charges to the
/// budget before it fills prompts. The chunk starts after `prompt_cache_len`
/// resident tokens, clamped so it fits the longest sequence.
#[must_use]
pub fn mixed_warmup_shape(
    prefill_cap: Option<usize>,
    replicas: usize,
    rows: usize,
    max_seq_len: usize,
    prompt_cache_len: usize,
) -> (PrefillShape, Vec<usize>) {
    let replicas = replicas.max(1);
    let decode: Vec<usize> = decode_warmup_counts(rows, replicas)[0]
        .iter()
        .map(|n| n.saturating_sub(1))
        .collect();
    let busiest = decode.iter().copied().max().unwrap_or(0);
    let width = prefill_warmup_requested(
        prefill_cap.map(|cap| (cap / replicas).saturating_sub(busiest)),
        max_seq_len,
    );
    let cache_len = prompt_cache_len.min(max_seq_len.saturating_sub(width));
    (PrefillShape::row(width, cache_len), decode)
}

/// One eager mixed verify step on the stand-in `kv`, for the memory ledger:
/// on each replica `r`, one prompt row feeding `prompt.width` tokens after
/// `prompt.cache_len` resident ones, then `decode_counts[r]` decode rows each
/// holding `cache_length` tokens and verifying `k` drafts, as a scheduled
/// mixed step lays them out (the prompt row carries `k`
/// [`engine_core::MAGIC_DRAFT_TOKEN_ID`] drafts). Every row reads and writes
/// the null page. `forward` runs it. Returns whether it ran and reported
/// success; a sized pool runs nothing.
pub fn stand_in_mixed(
    rt: &mut dyn RuntimeBridge,
    kv: &UnifiedKv,
    prompt: PrefillShape,
    decode_counts: &[usize],
    cache_length: usize,
    k: usize,
    forward: impl FnOnce(&mut dyn RuntimeBridge, &mut ReadyBatch) -> bool,
) -> bool {
    if !kv.is_stand_in() || prompt.width == 0 {
        return false;
    }
    let (batch, rows) = mixed_batch(prompt, decode_counts, cache_length, k);
    let (mut batch, held) = claim_rows(kv, batch, &rows, 0).expect("a stand-in claims any batch");
    kv.apply_step_ops(rt, &batch.kv_steps);
    let started = Instant::now();
    let succeeded = forward(rt, &mut batch);
    release(kv, &held);
    info!(
        ?prompt,
        ?decode_counts,
        cache_length,
        k,
        succeeded,
        secs = started.elapsed().as_secs_f64(),
        "mixed verify warmup complete"
    );
    succeeded
}

/// The batch and pool rows of [`stand_in_mixed`]'s step, replica by replica.
fn mixed_batch(
    prompt: PrefillShape,
    decode_counts: &[usize],
    cache_length: usize,
    k: usize,
) -> (ReadyBatch, Vec<WarmRow>) {
    let replicas = decode_counts.len().max(1);
    let n = replicas + decode_counts.iter().sum::<usize>();
    let mut batch = ReadyBatch::default();
    batch.row_offsets.push(0);
    let mut rows = Vec::with_capacity(n);
    let mut drafts = smallvec::SmallVec::with_capacity(n);
    let mut splits = vec![0];
    for replica in 0..replicas {
        let decode = decode_counts.get(replica).copied().unwrap_or(0);
        for row in 0..=decode {
            let prefill = row == 0;
            let (query, cached) = if prefill {
                (prompt.width, prompt.cache_len)
            } else {
                (1, cache_length)
            };
            let mut seq = SequenceInfo {
                id: fake_request_id(n, rows.len()),
                active_tokens: smallvec![0; query],
                cached_token_count: cached,
                is_prefilling: prefill,
                // A served prompt row with a cached prefix carries the token
                // before its chunk, which a fused graph replays.
                prefill_replay_token: (prefill && cached > 0).then_some(0),
                ..SequenceInfo::default()
            };
            seq.sampling.temperature = 1.0;
            batch.sequences.push(seq);
            batch.tokens.extend(std::iter::repeat_n(0, query));
            batch
                .row_offsets
                .push(u32::try_from(batch.tokens.len()).expect("warmup width fits u32"));
            drafts.push(if prefill {
                smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; k]
            } else {
                smallvec![0; k]
            });
            rows.push(WarmRow {
                replica: u32::try_from(replica).expect("replica"),
                cache_len: cached,
                query_len: if prefill { query } else { 1 + k },
                prefill,
            });
        }
        splits.push(rows.len());
    }
    if replicas > 1 {
        batch.data_parallel_splits.extend(splits);
    }
    batch.fill_decoder_position_ids();
    batch.spec_plan = SpecStepPlan::Verify { k };
    batch
        .set_spec_draft_tokens(drafts, k)
        .expect("one row of k drafts per row");
    (batch, rows)
}

/// Claims `rows`, `batch`'s rows as the pool takes them, and attaches their
/// steps to `batch`.
fn claim_rows(
    kv: &UnifiedKv,
    mut batch: ReadyBatch,
    rows: &[WarmRow],
    reserve: usize,
) -> Option<(ReadyBatch, Claim)> {
    let ids: Vec<RequestId> = batch.sequences.iter().map(|seq| seq.id).collect();
    let (claimed, steps) = claim(kv, &ids, rows, reserve)?;
    batch.attach_kv_steps(steps, kv.bindings());
    Some((batch, claimed))
}

/// Marks `batch`'s rows as data-parallel splits, `counts[r]` rows on replica
/// `r`; a single replica takes no splits.
fn split_replicas(batch: &mut ReadyBatch, counts: &[usize]) {
    if counts.len() > 1 {
        batch.data_parallel_splits.push(0);
        batch
            .data_parallel_splits
            .extend(counts.iter().scan(0, |acc, n| {
                *acc += n;
                Some(*acc)
            }));
    }
}

/// One replica's share of a warmup prefill: `width` fresh tokens spread over
/// `rows` rows, each after `cache_len` resident ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillShape {
    pub width: usize,
    pub cache_len: usize,
    pub rows: usize,
}

impl PrefillShape {
    /// One row of `width` fresh tokens after `cache_len` resident ones.
    #[must_use]
    pub fn row(width: usize, cache_len: usize) -> Self {
        Self {
            width,
            cache_len,
            rows: 1,
        }
    }
}

/// The widest prefills a served step can run on each replica, given a
/// replica's share `width` of the forward budget and at most `max_rows` rows
/// a replica's step holds: the share over the most rows from an empty cache
/// (a step's per-row work, such as each row's draft distributions, grows with
/// its rows), one row at the tail of the longest sequence (workspaces that
/// grow with one row's context), and the most rows sharing that tail. With
/// more than one row it also measures the share as one row from an empty
/// cache, whose workspaces grow with the row's own length.
#[must_use]
pub fn widest_shapes(width: usize, max_seq_len: usize, max_rows: usize) -> Vec<PrefillShape> {
    let rows = max_rows.clamp(1, width.max(1));
    let tail = max_seq_len.saturating_sub(width);
    let mut shapes = vec![PrefillShape {
        width,
        cache_len: 0,
        rows,
    }];
    if rows > 1 {
        shapes.push(PrefillShape::row(width, 0));
    }
    if tail > 0 {
        shapes.push(PrefillShape::row(width, tail));
        let cache_len = tail / rows;
        if rows > 1 && cache_len > 0 {
            shapes.push(PrefillShape {
                width,
                cache_len,
                rows,
            });
        }
    }
    shapes
}

/// The prefill that fills prefill context parallelism's whole-context
/// scratch, which grows with a step's summed context: `width` tokens over the
/// most rows that still average more than `pcp.min_rows_per_request` each,
/// every row as long as `max_seq_len` and the page-aligned cap on the summed
/// context (`pcp.max_batch_context`) allow. [`widest_shapes`] sums at most
/// `max_seq_len` of context, short of that cap whenever more rows than one
/// fit under it. `None` for a step too narrow to take PCP.
#[must_use]
pub fn pcp_widest_context(
    width: usize,
    max_seq_len: usize,
    max_rows: usize,
    page_size: usize,
    pcp: &PrefillContextParallel,
) -> Option<PrefillShape> {
    if width < pcp.min_step_tokens {
        return None;
    }
    let page = page_size.max(1);
    let rows = max_rows.clamp(1, (width - 1) / pcp.min_rows_per_request.max(1));
    // A page-aligned bound, or `max_seq_len` below it, which rounds up to at
    // most that bound: either way the rows' aligned sum stays under the cap.
    let per_row = (pcp.max_batch_context / rows / page * page).min(max_seq_len);
    let cache_len = per_row.checked_sub(width.div_ceil(rows))?;
    (cache_len > 0).then_some(PrefillShape {
        width,
        cache_len,
        rows,
    })
}

/// The most rows one replica's step holds: the batch bound split over the
/// replicas.
#[must_use]
pub fn max_rows_per_replica(kv: &UnifiedKv) -> usize {
    let max_batch = kv.cache().derived().spec.max_batch_size as usize;
    max_batch.div_ceil(kv.replicas().max(1)).max(1)
}

/// Runs `forward` once over a reserved prompt of `shape` on each of
/// `replicas`, admitted against the pool and released after, so the widest
/// prefill the scheduler launches has run before decode capture pins memory.
/// A step fills every replica's share of the forward budget at once, and the
/// experts of an expert-parallel model run every replica's tokens, so a
/// replica alone is not the widest step. `images` ride on the first row as a
/// served multimodal prefill's do; `forward` encodes them before the decoder
/// runs. Returns whether `forward` ran and reported success. A pool that
/// cannot admit `shape.rows` rows runs one row a replica, and one that cannot
/// admit that skips the warmup.
pub fn prefill(
    rt: &mut dyn RuntimeBridge,
    kv: &UnifiedKv,
    shape: PrefillShape,
    replicas: usize,
    images: &[engine_core::RequestImage],
    forward: impl FnOnce(&mut dyn RuntimeBridge, &mut ReadyBatch) -> bool,
) -> bool {
    let (batch, rows) = widest_prefill(shape, replicas);
    let Some((batch, held)) = claim_rows(kv, batch, &rows, 0) else {
        // A sized pool can be too small to admit the most rows at once; one
        // row a replica is the widest it can still admit.
        if shape.rows > 1 {
            let row = PrefillShape::row(shape.width, shape.cache_len);
            return prefill(rt, kv, row, replicas, images, forward);
        }
        warn!(?shape, replicas, "prefill warmup skipped: KV claim failed");
        return false;
    };
    run_prefill(rt, kv, batch, &held, replicas, images, forward)
}

/// A prefill batch of `shape` on each of `replicas`, replica by replica, and
/// its rows as the pool takes them. A replica's rows split its width evenly,
/// the first ones a token longer when it does not divide.
fn widest_prefill(shape: PrefillShape, replicas: usize) -> (ReadyBatch, Vec<WarmRow>) {
    let replicas = replicas.max(1);
    let per_replica = shape.rows.clamp(1, shape.width.max(1));
    let queries: Vec<usize> = (0..per_replica)
        .map(|i| shape.width / per_replica + usize::from(i < shape.width % per_replica))
        .collect();
    let n = per_replica * replicas;
    let mut batch = build_synthetic_prefill_batch(shape.width, shape.cache_len);
    if n > 1 {
        let row = batch.sequences[0].clone();
        batch.sequences = (0..n)
            .map(|i| {
                let mut seq = SequenceInfo {
                    id: fake_request_id(n, i),
                    ..row.clone()
                };
                seq.active_tokens.resize(queries[i % per_replica], 0);
                seq
            })
            .collect();
        batch.tokens.resize(shape.width * replicas, 0);
        batch.row_offsets = std::iter::once(0)
            .chain((0..n).scan(0, |end, i| {
                *end += queries[i % per_replica];
                Some(u32::try_from(*end).expect("prefill width fits in u32"))
            }))
            .collect();
        batch.fill_decoder_position_ids();
    }
    let rows = (0..n)
        .map(|i| WarmRow {
            replica: u32::try_from(i / per_replica).expect("replica"),
            cache_len: shape.cache_len,
            query_len: queries[i % per_replica],
            prefill: true,
        })
        .collect();
    (batch, rows)
}

fn run_prefill(
    rt: &mut dyn RuntimeBridge,
    kv: &UnifiedKv,
    mut batch: ReadyBatch,
    held: &Claim,
    replicas: usize,
    images: &[engine_core::RequestImage],
    forward: impl FnOnce(&mut dyn RuntimeBridge, &mut ReadyBatch) -> bool,
) -> bool {
    let (width, cache_len) = (batch.tokens.len(), batch.sequences[0].cached_token_count);
    let rows = batch.sequences.len();
    split_replicas(&mut batch, &vec![rows / replicas.max(1); replicas]);
    if !images.is_empty() {
        batch.sequences[0].images = images.iter().cloned().collect();
        batch.build_vision();
    }
    kv.apply_step_ops(rt, &batch.kv_steps);
    let started = Instant::now();
    let succeeded = forward(rt, &mut batch);
    release(kv, held);
    info!(
        tokens = width,
        rows,
        cache_len,
        images = images.len(),
        succeeded,
        secs = started.elapsed().as_secs_f64(),
        "prefill warmup complete"
    );
    succeeded
}

/// Compute a deterministic fake request id well above any real id the
/// scheduler would produce.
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
    let (mut batch, _) = synthetic_decode(&[1], cache_length, 1, None);
    let seq = &mut batch.sequences[0];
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

/// A synthetic decode step for graph capture and warmup, and its rows as the
/// pool takes them: `counts[r]` rows on replica `r` (`counts.len()` is the DP
/// degree; a single entry is the ordinary case), each holding `cache_length`
/// tokens and feeding one zero token under a fake request id, its pool row
/// querying `query` tokens. `verify: Some(k)` makes every row verify `k` zero
/// drafts; `None` is a plain greedy decode step.
///
/// A verify step's rows sample at `temperature=1.0`, for EVERY spec capture
/// warmup, whatever the graph's acceptance mode. Greedy rows default to
/// `temperature=0`, which the sampler resolves to `effective_top_k=1`. On a
/// stochastic-acceptance graph that would bake `nn.topk`'s allocating
/// `topk_gpu` fallback (`adjusted_max_k < 10`) forever into the captured
/// graph, and mid-graph allocation is illegal under device graph capture.
/// `temperature=1.0` keeps the default `top_k=50_000`
/// (`SamplerConfig::default`), clearing the allocation-free FI kernel's
/// `adjusted_max_k >= 10` dispatch threshold
/// (`nn/topk.mojo::fused_token_sampling_gpu`), so capture always records that
/// kernel. Every subsequent replay's real per-row top-k still flows through as
/// a genuine input to the same captured kernel (the per-row tensors are
/// refreshed in place before each replay) -- including per-row values under 10,
/// exactly as already happens today in eager execution whenever any other row
/// in the same batch has a larger top-k.
///
/// Unconditional because it is also correct for a greedy-acceptance graph:
/// `greedy_acceptance_sampler` never reads the temperature/top-k/seed inputs
/// (its graph has no sampling kernel), so these rows capture the identical
/// graph the greedy builder would.
fn synthetic_decode(
    counts: &[usize],
    cache_length: usize,
    query: usize,
    verify: Option<usize>,
) -> (ReadyBatch, Vec<WarmRow>) {
    let batch_size = counts.iter().sum();
    let mut batch = ReadyBatch::default();
    batch.row_offsets.push(0);
    for i in 0..batch_size {
        let mut seq = SequenceInfo {
            id: fake_request_id(batch_size, i),
            active_tokens: smallvec![0],
            cached_token_count: cache_length,
            ..SequenceInfo::default()
        };
        if verify.is_some() {
            seq.sampling.temperature = 1.0;
        }
        batch.sequences.push(seq);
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
    if let Some(k) = verify {
        batch.spec_plan = SpecStepPlan::Verify { k };
        batch
            .set_spec_draft_tokens(smallvec![smallvec![0; k]; batch_size], k)
            .expect("one row of k drafts per row");
    }
    split_replicas(&mut batch, counts);
    let rows = (counts.iter().enumerate())
        .flat_map(|(replica, n)| {
            std::iter::repeat_n(
                WarmRow {
                    replica: u32::try_from(replica).expect("replica"),
                    cache_len: cache_length,
                    query_len: query,
                    prefill: false,
                },
                *n,
            )
        })
        .collect();
    (batch, rows)
}

#[cfg(test)]
mod tests {
    use engine_core::kv_sizing::PCP;

    use super::*;
    use crate::kv_leaves::test_models::{PAGE, Shape, bounds, layout, unified};

    /// A mixed verify warmup lays each replica out as a scheduled mixed step:
    /// its prompt chunk first, carrying MAGIC drafts and replaying its
    /// boundary token after a cached prefix, then its decode rows verifying
    /// `k` drafts at the longest context.
    #[test]
    fn a_mixed_warmup_lays_out_a_prompt_chunk_beside_verify_rows() {
        let (batch, rows) = mixed_batch(PrefillShape::row(6, 10), &[2, 1], 100, 3);
        assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: 3 });
        assert_eq!(batch.row_offsets.as_slice(), [0, 6, 7, 8, 14, 15]);
        assert_eq!(batch.data_parallel_splits.as_slice(), [0, 3, 5]);
        let prompts: Vec<bool> = batch.sequences.iter().map(|s| s.is_prefilling).collect();
        assert_eq!(prompts, [true, false, false, true, false]);
        assert_eq!(batch.sequences[0].prefill_replay_token, Some(0));
        let drafts = batch.spec_draft_tokens.as_ref().expect("drafts");
        assert_eq!(drafts[0].as_slice(), [engine_core::MAGIC_DRAFT_TOKEN_ID; 3]);
        assert_eq!(drafts[1].as_slice(), [0; 3]);
        let shape: Vec<(u32, usize, usize, bool)> = rows
            .iter()
            .map(|r| (r.replica, r.cache_len, r.query_len, r.prefill))
            .collect();
        assert_eq!(
            shape,
            [
                (0, 10, 6, true),
                (0, 100, 4, false),
                (0, 100, 4, false),
                (1, 10, 6, true),
                (1, 100, 4, false),
            ]
        );
    }

    /// The mixed warmup's step, with its drafts, fits the token inputs the
    /// boot sizes for the scheduler's widest step: the budget plus `k` drafts
    /// per row.
    #[test]
    fn a_mixed_warmup_step_fits_the_schedulers_step_tokens() {
        let (budget, rows, k, max_len) = (8192, 32, 5, 262_144);
        let bound = engine_core::config::routed_expert_rows_charged(
            &engine_core::config::RoutedExpertRowBudget {
                enable_chunked_prefill: true,
                max_batch_input_tokens: budget,
                spec_enabled: true,
                num_speculative_tokens: k,
                per_row_verify: false,
            },
            max_len,
            rows,
        );
        for replicas in [1, 2, 3, 8] {
            let (prompt, decode) = mixed_warmup_shape(Some(budget), replicas, rows, max_len, 0);
            let (batch, _) = mixed_batch(prompt, &decode, max_len - 1 - k, k);
            let step = batch.tokens.len() + k * batch.sequences.len();
            assert!(step <= bound, "{replicas} replicas: {step} > {bound}");
        }
        let (prompt, decode) = mixed_warmup_shape(Some(budget), 1, rows, max_len, usize::MAX);
        assert_eq!(
            (prompt.width, prompt.cache_len, decode),
            (8161, max_len - 8161, vec![31])
        );
    }

    /// The decode warmup spreads the widest batch over the replicas, the
    /// remainder on the early ones, then runs one row per replica; when the
    /// widest batch is already one row per replica it runs once.
    #[test]
    fn the_decode_warmup_runs_the_widest_batch_then_one_row_per_replica() {
        assert_eq!(decode_warmup_counts(32, 1), [vec![32], vec![1]]);
        assert_eq!(decode_warmup_counts(5, 2), [vec![3, 2], vec![1, 1]]);
        assert_eq!(
            decode_warmup_counts(9, 8),
            [vec![2, 1, 1, 1, 1, 1, 1, 1], vec![1; 8]]
        );
        assert_eq!(decode_warmup_counts(8, 8), [vec![1; 8]]);
        assert_eq!(decode_warmup_counts(1, 1), [vec![1]]);
    }

    #[test]
    fn a_decode_claim_holds_real_pages_and_releases_them() {
        let (kv, _rt) = unified(Shape::default(), 256 << 20);
        let before = kv.cache().stats();
        let (batch, held) = claim_decode(&kv, &[3], 2 * PAGE).expect("fits");
        assert_eq!(batch.batch_size(), 3);
        assert!(batch.is_unified_kv());
        let step = batch.kv_step(0).expect("step");
        assert_eq!(step.cache_lengths.as_slice(), &[32, 32, 32]);
        assert_eq!(step.real_rows, 3);
        // Each row reads its own pages in the full leaf.
        let full = step.lut_of(kv.group_leaf(1)).expect("full leaf table");
        let null = kv.bindings()[usize::from(full.leaf.0)].null_id;
        for row in full.rows.chunks(step.lut_width as usize) {
            assert!(
                row[0] != null && row[1] != null,
                "real pages, not the null page"
            );
        }
        // The recurrent rows come from the rows' own pages: all distinct.
        let conv = step.rows_of(kv.coupled()[0]).unwrap();
        let mut firsts: Vec<u32> = (0..3).map(|r| conv.rows[r]).collect();
        firsts.sort_unstable();
        firsts.dedup();
        assert_eq!(firsts.len(), 3);
        assert!(kv.cache().stats().seated >= 3);
        release(&kv, &held);
        assert_eq!(kv.cache().stats().seated, before.seated);
    }

    /// A timing claim reserves writable KV beyond the verify query: a pool
    /// that holds the unreserved span refuses the reserved one.
    #[test]
    fn a_timing_claim_reserves_beyond_the_verify_query() {
        // Five huge pages hold one row of 15 pages, not the same row again.
        let (kv, _rt) = unified(Shape::default(), 5 * 442_368);
        let k = 2;
        let cache_length = 15 * PAGE;
        let (batch, held) = claim_verify_rows(&kv, &[1], cache_length, k, 0)
            .expect("the unreserved verify span fits");
        assert_eq!(batch.batch_size(), 1);
        release(&kv, &held);
        assert!(
            claim_verify_rows(&kv, &[1], cache_length, k, cache_length).is_none(),
            "the reserved span must not fit the pool"
        );
    }

    /// The widest prefill puts its shape on every replica; one row on one
    /// replica is the plain one-row prefill.
    #[test]
    fn the_widest_prefill_fills_every_replica() {
        let (one, rows) = widest_prefill(PrefillShape::row(8, 3 * PAGE), 1);
        let plain = build_synthetic_prefill_batch(8, 3 * PAGE);
        assert_eq!(one.sequences.len(), 1);
        assert_eq!(one.sequences[0].id, plain.sequences[0].id);
        assert_eq!(one.tokens.len(), 8);
        assert_eq!(one.row_offsets, plain.row_offsets);
        assert_eq!(rows.len(), 1);

        let (batch, rows) = widest_prefill(PrefillShape::row(8, 3 * PAGE), 2);
        assert_eq!(batch.tokens.len(), 16);
        assert_eq!(batch.row_offsets.as_slice(), &[0, 8, 16]);
        assert_ne!(batch.sequences[0].id, batch.sequences[1].id);
        for seq in &batch.sequences {
            assert!(seq.is_prefilling);
            assert_eq!(seq.active_tokens.len(), 8);
            assert_eq!(seq.cached_token_count, 3 * PAGE);
        }
        assert_eq!(
            rows.iter()
                .map(|r| (r.replica, r.query_len))
                .collect::<Vec<_>>(),
            [(0, 8), (1, 8)]
        );
    }

    /// Many rows split a replica's width, replica by replica, the first rows
    /// a token longer when the width does not divide.
    #[test]
    fn the_widest_prefill_splits_a_replicas_width_over_its_rows() {
        let shape = PrefillShape {
            width: 7,
            cache_len: 0,
            rows: 3,
        };
        let (batch, rows) = widest_prefill(shape, 2);
        assert_eq!(batch.tokens.len(), 14);
        assert_eq!(batch.row_offsets.as_slice(), &[0, 3, 5, 7, 10, 12, 14]);
        assert_eq!(
            rows.iter()
                .map(|r| (r.replica, r.query_len))
                .collect::<Vec<_>>(),
            [(0, 3), (0, 2), (0, 2), (1, 3), (1, 2), (1, 2)]
        );
        let ids: std::collections::HashSet<_> = batch.sequences.iter().map(|s| s.id).collect();
        assert_eq!(ids.len(), 6);
        assert!(
            batch
                .sequences
                .iter()
                .all(|s| s.prefill_replay_token.is_none())
        );
    }

    /// The most rows from an empty cache, the share as one row, one row at
    /// the tail, and the most rows sharing the tail; never more rows than
    /// tokens.
    #[test]
    fn the_widest_shapes_cover_rows_and_context() {
        assert_eq!(
            widest_shapes(8192, 1 << 20, 64),
            [
                PrefillShape {
                    width: 8192,
                    cache_len: 0,
                    rows: 64
                },
                PrefillShape::row(8192, 0),
                PrefillShape::row(8192, (1 << 20) - 8192),
                PrefillShape {
                    width: 8192,
                    cache_len: ((1 << 20) - 8192) / 64,
                    rows: 64
                },
            ]
        );
        assert_eq!(
            widest_shapes(4, 4, 64),
            [
                PrefillShape {
                    width: 4,
                    cache_len: 0,
                    rows: 4
                },
                PrefillShape::row(4, 0)
            ]
        );
        assert_eq!(
            widest_shapes(8, 16, 1),
            [PrefillShape::row(8, 0), PrefillShape::row(8, 8)]
        );
    }

    /// A prefill context parallel step's widest context: the most rows that
    /// still average more than eight tokens, each as long as the 262,144-token
    /// page-aligned cap and `max_seq_len` allow; none below PCP's step floor.
    #[test]
    fn the_pcp_shape_fills_the_summed_context_cap() {
        // 64 rows of 128 tokens: 4096 per row, 262,144 in all.
        assert_eq!(
            pcp_widest_context(8192, 202_752, 64, 64, &PCP),
            Some(PrefillShape {
                width: 8192,
                cache_len: 4096 - 128,
                rows: 64
            })
        );
        // A short sequence bounds each row instead.
        assert_eq!(
            pcp_widest_context(8192, 1100, 64, 64, &PCP),
            Some(PrefillShape {
                width: 8192,
                cache_len: 1100 - 128,
                rows: 64
            })
        );
        // Rows keep more than eight tokens each.
        let shape = pcp_widest_context(8192, 202_752, 4096, 64, &PCP).expect("wide enough");
        assert_eq!(shape.rows, 1023);
        assert!(shape.rows * (shape.cache_len + 9).next_multiple_of(64) <= 262_144);
        // One row takes the cap or the sequence, whichever is shorter.
        assert_eq!(
            pcp_widest_context(8192, 1 << 20, 1, 64, &PCP),
            Some(PrefillShape::row(8192, 262_144 - 8192))
        );
        assert_eq!(pcp_widest_context(7167, 202_752, 64, 64, &PCP), None);
    }

    /// A stand-in's warmup rows hold no pages: a batch far past what the pool
    /// holds builds, every table entry is the null page, the cache lengths
    /// are the batch's, and nothing is admitted.
    #[test]
    fn a_null_page_step_fits_any_pool_and_admits_nothing() {
        let (kv, _rt) = unified(Shape::default(), 5 * 442_368);
        let ids: Vec<RequestId> = (0..4).map(|i| fake_request_id(4, i)).collect();
        let rows = vec![
            WarmRow {
                replica: 0,
                cache_len: 15 * PAGE,
                query_len: 1,
                prefill: false,
            };
            4
        ];
        assert!(!fits(&kv, &rows, 0), "the pool cannot hold the real batch");
        let steps = null_steps(&kv, &ids, &rows);
        let step = &steps[0];
        assert_eq!(
            step.cache_lengths.as_slice(),
            &[u32::try_from(15 * PAGE).unwrap(); 4]
        );
        assert_eq!(step.real_rows, 4);
        let null = |l: &engine_core::LeafLut| kv.bindings()[usize::from(l.leaf.0)].null_id;
        assert!(
            step.luts
                .iter()
                .all(|l| l.rows.iter().all(|&id| id == null(l)))
        );
        assert!(!kv.has_pending_ops());
        assert_eq!(kv.cache().stats().seated, 0);
    }

    /// A stand-in cache over the fixture, allocated on a fresh bridge.
    fn stand_in() -> (UnifiedKv, engine_core::test_util::FakeBridge) {
        use engine_core::test_util::FakeBridge;

        let mut rt = FakeBridge::new();
        let (layout, bounds) = (layout(Shape::default()), bounds());
        let cache = engine_kv::UnifiedKvCache::stand_in_from_layout(
            &layout,
            &bounds,
            256 << 20,
            FakeBridge::SM_COUNT,
        )
        .expect("the fixture plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        (UnifiedKv::new(cache), rt)
    }

    /// On a stand-in cache any batch claims: no request is admitted and every
    /// table entry is the null page.
    #[test]
    fn a_stand_in_claims_any_batch_with_null_pages() {
        let (kv, _rt) = stand_in();
        let (batch, held) = claim_decode(&kv, &[4], 15 * PAGE).expect("any shape fits");
        assert!(held.ids.is_empty());
        let step = batch.kv_step(0).expect("step");
        let null = |l: &engine_core::LeafLut| kv.bindings()[usize::from(l.leaf.0)].null_id;
        assert!(
            step.luts
                .iter()
                .all(|l| l.rows.iter().all(|&id| id == null(l)))
        );
        assert_eq!(kv.cache().stats().seated, 0);
    }

    /// A stand-in's verify step records its verify rows' `1 + k` query bound,
    /// as an admitted claim of the same rows does: a mixed step's split puts
    /// those rows in its decode view, so the memory ledger's forward runs the
    /// decode kernels a served mixed step runs.
    #[test]
    fn a_stand_in_verify_step_records_its_rows_query_bound() {
        let k = 3;
        let (batch, rows) = mixed_batch(PrefillShape::row(4 * PAGE, 0), &[2], 4 * PAGE, k);
        let ids: Vec<RequestId> = batch.sequences.iter().map(|seq| seq.id).collect();
        let (stand_in, _rt) = stand_in();
        let (_, null) = claim(&stand_in, &ids, &rows, 0).expect("a stand-in claims any batch");
        let (sized, _sized_rt) = unified(Shape::default(), 256 << 20);
        let (held, admitted) = claim(&sized, &ids, &rows, 0).expect("the rows fit the pool");
        release(&sized, &held);
        let split = null[0].mixed_step_split;
        // The prompt row heads the step; the two verify rows are the tail,
        // the decode view, `1 + k` wide.
        assert_eq!((split[0], split[4]), (1, u32::try_from(1 + k).unwrap()));
        assert_eq!(split, admitted[0].mixed_step_split);
    }

    #[test]
    fn a_claim_the_pool_cannot_hold_leaves_nothing_admitted() {
        let (kv, _rt) = unified(Shape::default(), 256 << 20);
        let max = 4usize; // max_batch_size of the fixture
        let ids: Vec<RequestId> = (0..=max).map(|i| fake_request_id(99, i)).collect();
        let rows = vec![
            WarmRow {
                replica: 0,
                cache_len: PAGE,
                query_len: 1,
                prefill: false,
            };
            max + 1
        ];
        assert!(claim(&kv, &ids, &rows, 0).is_none(), "more rows than seats");
        assert_eq!(kv.cache().stats().seated, 0);
    }

    #[test]
    fn a_batch_the_pool_cannot_hold_is_refused_before_any_admission() {
        // Five huge pages: they hold one maximum-length row, not four.
        let (kv, _rt) = unified(Shape::default(), 5 * 442_368);
        let (_, held) = claim_decode(&kv, &[1], 15 * PAGE).expect("one row fits");
        release(&kv, &held);
        let before = kv.cache().stats().admits;
        assert!(claim_decode(&kv, &[4], 15 * PAGE).is_none());
        assert_eq!(
            kv.cache().stats().admits,
            before,
            "no row admitted, then undone"
        );
        assert_eq!(kv.cache().stats().seated, 0);
    }

    #[test]
    fn the_pre_check_refuses_exactly_the_batches_admission_refuses() {
        // Probe every batch size at a few lengths in warmup's order. Each
        // fixture shape adds leaves the pre-check must price as grow does.
        let base = Shape::default();
        let shapes = [
            base,
            Shape { ring: true, ..base },
            Shape { tail: true, ..base },
            Shape {
                leaves: true,
                ..base
            },
        ];
        for (shape_idx, shape) in shapes.into_iter().enumerate() {
            let mut boundaries = 0;
            for huge_pages in 5..=16 {
                let pool = huge_pages * 442_368;
                // Shapes with more leaves need more huge pages to plan at all.
                let (layout, bounds) = (layout(shape), bounds());
                let plans = engine_kv::UnifiedKvCache::from_layout(
                    &layout,
                    &bounds,
                    pool,
                    engine_core::test_util::FakeBridge::SM_COUNT,
                )
                .is_ok();
                if !plans {
                    continue;
                }
                let (kv, _rt) = unified(shape, pool);
                for cache_len in [PAGE, 4 * PAGE, 15 * PAGE] {
                    let mut largest = 0;
                    for n in 1..=4 {
                        let ids: Vec<RequestId> = (0..n).map(|i| fake_request_id(n, i)).collect();
                        let rows = vec![
                            WarmRow {
                                replica: 0,
                                cache_len,
                                query_len: 1,
                                prefill: false,
                            };
                            n
                        ];
                        let fits_now = fits(&kv, &rows, 0);
                        let admitted = admit(&kv, &ids, &rows, 0);
                        assert_eq!(
                            fits_now, admitted,
                            "shape {shape_idx}, {huge_pages} huge pages, {cache_len} tokens, {n} rows"
                        );
                        if admitted {
                            release(&kv, &Claim { ids: ids.clone() });
                            largest = n;
                        }
                    }
                    boundaries += usize::from((1..4).contains(&largest));
                }
            }
            assert!(
                boundaries > 0,
                "shape {shape_idx}: some length is bounded by pages, not seats"
            );
        }
    }

    #[test]
    fn a_full_context_row_admits_through_one_token_then_grows() {
        // Warmup rows of the fixture's whole context length hold in a pool
        // sized for the served shape: each row is admitted through its first
        // token and grown over the forward. Admitting a row as one chunk
        // instead charges the window leaf a page per page of context, which
        // types it a second huge page -- the regression this test pins.
        let (kv, _rt) = unified(Shape::default(), 4 << 20);
        let ids: Vec<RequestId> = (0..4).map(|i| fake_request_id(99, i)).collect();
        let rows = vec![
            WarmRow {
                replica: 0,
                cache_len: 240, // 15 pages, under the fixture's 256 max_seq_len
                query_len: 1,
                prefill: false,
            };
            4
        ];
        let (claimed, steps) = claim(&kv, &ids, &rows, 0).expect("the served shape fits the pool");
        let stats = kv.cache().stats();
        assert_eq!(stats.seated, 4);
        assert_eq!(steps.len(), kv.replicas());
        let window = stats
            .leaves
            .iter()
            .find(|leaf| leaf.name == "g0.window")
            .expect("the window leaf is reported");
        // The served window shape: every row's anchor window shares the
        // leaf's pages, one huge page in all.
        assert_eq!(window.huge_pages, 1, "{window:?}");
        release(&kv, &claimed);
        assert_eq!(kv.cache().stats().seated, 0);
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

    #[test]
    #[allow(clippy::float_cmp)] // Exact match on the literal the builder sets.
    fn a_verify_synthetic_batch_samples_and_carries_its_drafts() {
        let (greedy, _) = synthetic_decode(&[3], 64, 1, None);
        let (nongreedy, _) = synthetic_decode(&[3], 64, 3, Some(2));
        // Asserted first so it stays live independently of the per-row checks
        // below: under 10, capture bakes `nn/topk.mojo`'s allocating branch in.
        assert!(
            crate::spec_runtime::sampling_params_from_batch(&nongreedy).max_k >= 10,
            "capture warmup must clear nn/topk.mojo's adjusted_max_k >= 10 FI \
                 dispatch threshold",
        );
        assert_eq!(nongreedy.spec_plan, SpecStepPlan::Verify { k: 2 });
        assert_eq!(greedy.spec_plan, SpecStepPlan::Plain);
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

    #[test]
    fn synthetic_decode_shapes_match_c_plus_plus() {
        let (batch, rows) = synthetic_decode(&[3], 64, 1, None);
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
            assert_eq!(seq.id, fake_request_id(3, i));
            assert_eq!(seq.active_tokens.as_slice(), &[0_i64]);
            assert_eq!(seq.cached_token_count, 64);
            assert!(!seq.is_prefilling);
        }
        assert!(batch.is_decode());
        assert_eq!(rows.len(), 3);
    }

    /// The warmup width must track the scheduler's per-forward prefill cap,
    /// not `ring_prefill_width`: a non-windowed model with chunked prefill on
    /// never forwards more than the chunk budget, and with chunking off a
    /// whole-prompt prefill reaches `max_seq_len`. `ring_prefill_width` (2048
    /// here) bounds only a windowed ring and would under-warm the first case.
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
        assert!(synthetic_decode(&[3], 64, 1, None).0.is_width_one_decode());
    }

    #[test]
    fn a_row_feeding_a_jumped_run_does_not_replay() {
        let (mut batch, _) = synthetic_decode(&[3], 64, 1, None);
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
}
