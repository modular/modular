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
//! The one capture runner, a port of MAX's `ServeGraphCaptureRunner`
//! (`max/python/max/pipelines/lib/graph_capture.py`).
//!
//! - A capture key is `(rows per replica, query width, MultiAttnKey)`, the
//!   key the KV tree resolves at the shape (and, under speculative decoding,
//!   at the draft's query width too). Cache length is not part of it.
//! - The plan is a list of shapes `(rows, q, cache bound)`. Decode adds every
//!   row count from 1 to the cap at every verify width, at every cache length
//!   a leaf names as a probe and, where the kernels size the dispatch, at
//!   the last length of each key between two probes; prefill shapes slot
//!   into the same list. Under an adaptive ladder's floor, row counts below
//!   it keep only the widths that still serve there
//!   ([`CaptureRunner::with_floor`]).
//! - Warmup walks the plan largest first and captures each distinct key once,
//!   so a key's graph is recorded at the longest bound that resolves to it.
//! - A served step aligns its cache length up to a probed one by bisect and
//!   stages the dispatch records of the aligned shape, so replay reads what
//!   capture recorded.
//! - Every data-parallel replica runs the same graph at the step's widest
//!   replica: [`pad_replicas`] grows the others with rows on the null page.
//! - A capture that fails ends the process in the bridge, as the Python
//!   runner's warmup raises out of the first capture that fails: a boot that
//!   captures decode captures every key or does not serve.
//!
//! Nothing here knows an attention kind or a parallel degree: the tree and
//! the plan carry them.

use std::{collections::HashMap, sync::Arc};

use engine_batch::{Binding, Device};
use engine_core::{
    KVCacheInputs, MAGIC_DRAFT_TOKEN_ID, ReadyBatch, RuntimeBridge, SequenceInfo, SpecPerRowVerify,
    TensorMapHandle,
    kv_step_adapt::group_inputs_with,
    phase,
    phase::Phase,
    pipeline_artifact::CaptureConfig,
    ready_batch::{DraftScoreRows, KVClassInputs, LookupTable},
};
use engine_kv::{
    BatchCharacteristics, KvNode, KvTree, MultiAttnKey,
    kv_tree::{DRAFT_SUBTREE, TARGET_SUBTREE},
};
use engine_rt::{
    dp_spec::pad_scratch_id,
    graph_capture_manager::{CaptureTarget, DecodeReplay},
    kv_leaves::{UnifiedKv, pad_step_without_luts},
    unified_warmup,
};
use smallvec::{SmallVec, smallvec};
use tracing::info;

use crate::artifact::{decoder_plan::DecoderPlan, planned_input_set::ShapeRecords};

/// One shape the plan captures: `rows` per replica, each querying `q`
/// tokens, every row's attention reaching at most `cache_bound`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct CaptureShape {
    pub rows: usize,
    pub q: usize,
    pub cache_bound: usize,
}

impl CaptureShape {
    fn characteristics(self) -> BatchCharacteristics {
        BatchCharacteristics {
            batch_size: self.rows,
            max_prompt_length: self.q,
            max_cache_valid_length: self.cache_bound,
        }
    }
}

/// A captured graph's identity: rows per replica, query width, and the KV
/// tree's key at the verify width and, under speculative decoding, at the
/// draft's.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct CaptureKey {
    pub rows: usize,
    pub q: usize,
    pub verify: MultiAttnKey,
    pub draft: Option<MultiAttnKey>,
}

/// Why `plan`'s decoder cannot be captured, if it cannot: it reads a host
/// input every step for which the export records no way to replay it
/// (`capture.host_inputs`). A replay runs no host code, so anything an op
/// derives on the host from such an input at capture stays frozen in the
/// graph. Read off the input tree and the contract, not the model.
pub(crate) fn capture_blocker(plan: &DecoderPlan, capture: &CaptureConfig) -> Option<String> {
    let host = (plan.inputs.iter()).find(|slot| {
        slot.device == Device::Cpu
            && slot.binding != Binding::Persistent
            && slot.binding != Binding::Read
            && capture.host_input(slot.kind.as_str(), &slot.name).is_none()
    })?;
    Some(format!(
        "its decoder reads {} ({}.{}) on the host every step, and the export records no way \
         to replay it (capture.host_inputs), so a replayed graph would keep its captured value",
        host.path,
        host.kind.as_str(),
        host.name
    ))
}

/// A captured graph: the id the runtime keeps it under, and its output map,
/// which each replay rewrites.
struct Entry {
    id: u64,
    output_map: TensorMapHandle,
}

/// The runner: the plan's keys, what was captured, and the lengths a served
/// step aligns to.
pub(crate) struct CaptureRunner {
    tree: KvTree,
    replicas: usize,
    /// The query width a draft forward reads, for a speculative graph's
    /// second key; `None` without speculative decoding.
    draft_q: Option<usize>,
    /// The widths each row count captures, 0 for plain decode.
    widths: Vec<usize>,
    /// The widths row counts below `floor` capture instead: the ones a
    /// ladder's controller still serves below its floor.
    below_floor_widths: Vec<usize>,
    /// The per-replica row count a ladder floors: below it the plan holds
    /// only `below_floor_widths`' widths.
    floor: usize,
    max_rows: usize,
    /// The query bound a per-row export's records and probes stage: the
    /// export's `K + 1`, or `None` without per-row verify.
    per_row_query: Option<usize>,
    /// The longest context a row reaches: the plan's top probe.
    max_cache_length: usize,
    entries: HashMap<CaptureKey, Entry>,
    /// The key each probed `(rows, q, cache bound)` resolved to.
    records: HashMap<CaptureShape, CaptureKey>,
    /// Every probed cache length, ascending: what a step aligns to.
    lengths: Vec<usize>,
    next_id: u64,
    /// The `path` the graph capture metrics carry ([`capture_path`]).
    path: &'static str,
    /// How many steps probed [`Self::missed_decode_shape`]: a test-only
    /// seam, so a test pins the probe's cost at zero on a served step.
    #[cfg(test)]
    miss_probes: std::cell::Cell<usize>,
}

/// The `path` a runner's graph capture metrics carry: `spec` for a
/// speculative decoder's graphs, which fuse the draft into the verify
/// forward, and `main` otherwise. The registry boot books the same split:
/// its spec executors' fused graphs under `spec`, the plain decode manager's
/// under `main`.
pub(crate) fn capture_path(draft_q: Option<usize>) -> &'static str {
    if draft_q.is_some() { "spec" } else { "main" }
}

/// A flag that stops the warmup before a shape whose capture ran out of
/// device memory: the shape's value in one captured dimension, the value the
/// artifact configures, and the largest flag value that captures nothing at
/// the shape's value. The captures run largest first, so a smaller value
/// also drops every larger graph captured before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CaptureLever {
    /// The dimension, as the error names it.
    pub dimension: &'static str,
    /// The `max export` flag that sets it.
    pub flag: &'static str,
    pub failing: usize,
    pub configured: usize,
    pub recommended: usize,
}

/// The levers for `shape`, one per captured dimension a lower flag value can
/// drop it from:
/// - rows per replica, set by `--max-batch-size` (itself per data-parallel
///   replica, as `max_rows` is), down to one row;
/// - a speculative decoder's verify width, set by `--num-speculative-tokens`,
///   down to one draft: the export caps every recorded width at that depth,
///   so a lower value drops the width even when it is the narrowest recorded.
///
/// The context bound is not a lever: a shorter `--max-length` moves the top
/// probe a token or two and captures the same keys.
pub(crate) fn capture_levers(
    shape: CaptureShape,
    max_rows: usize,
    widths: &[usize],
    speculative: bool,
) -> Vec<CaptureLever> {
    let width = shape.q - 1;
    let mut levers = Vec::new();
    if shape.rows > 1 {
        levers.push(CaptureLever {
            dimension: "decode batch size",
            flag: "--max-batch-size",
            failing: shape.rows,
            configured: max_rows,
            recommended: shape.rows - 1,
        });
    }
    if speculative && width > 1 {
        levers.push(CaptureLever {
            dimension: "verify width",
            flag: "--num-speculative-tokens",
            failing: width,
            configured: widths.iter().copied().max().unwrap_or(width),
            recommended: width - 1,
        });
    }
    levers
}

/// What a capture of `shape` reports if it runs out of device memory
/// ([`RuntimeBridge::set_capture_hint`]): where it stood against each
/// configured limit, and the flag values to re-export with, any one of which
/// stops the warmup before it.
pub(crate) fn capture_hint(
    shape: CaptureShape,
    max_rows: usize,
    widths: &[usize],
    speculative: bool,
    replicas: usize,
) -> String {
    let per_replica = if replicas > 1 {
        format!(" per data-parallel replica ({replicas} replicas)")
    } else {
        String::new()
    };
    let levers = capture_levers(shape, max_rows, widths, speculative);
    if levers.is_empty() {
        return format!(
            "at decode batch size 1{per_replica}, the smallest shape the warmup captures"
        );
    }
    let at = (levers.iter())
        .map(|l| {
            let unit = if l.flag == "--max-batch-size" {
                per_replica.as_str()
            } else {
                ""
            };
            format!("{} {} of {}{unit}", l.dimension, l.failing, l.configured)
        })
        .collect::<Vec<_>>()
        .join(" and ");
    let flags = (levers.iter())
        .map(|l| format!("{} {}", l.flag, l.recommended))
        .collect::<Vec<_>>()
        .join(" or ");
    let any = if levers.len() > 1 {
        " (any one is enough)"
    } else {
        ""
    };
    format!("at {at}; re-export the artifact with {flags}{any}")
}

/// What a runner books to the graph capture metrics, all under its path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Booked {
    /// One warmup capture, as the registry's spec executors book each one.
    Captured,
    /// The graphs warmup kept.
    CapturedCount(u64),
    /// Whether a decode step a graph could serve replayed one.
    Replay { hit: bool },
}

#[cfg(test)]
thread_local! {
    /// Every booking on this thread, for tests: the metrics themselves are
    /// process-global.
    static BOOKED: std::cell::RefCell<Vec<(&'static str, Booked)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl CaptureRunner {
    pub(crate) fn new(
        tree: KvTree,
        replicas: usize,
        max_rows: usize,
        widths: Vec<usize>,
        draft_q: Option<usize>,
        max_cache_length: usize,
    ) -> Self {
        Self {
            tree,
            replicas: replicas.max(1),
            draft_q,
            widths,
            below_floor_widths: Vec::new(),
            per_row_query: None,
            floor: 1,
            max_rows,
            max_cache_length,
            entries: HashMap::new(),
            records: HashMap::new(),
            lengths: Vec::new(),
            next_id: 1,
            path: capture_path(draft_q),
            #[cfg(test)]
            miss_probes: std::cell::Cell::new(0),
        }
    }

    fn book(&self, booked: Booked) {
        #[cfg(test)]
        BOOKED.with(|log| log.borrow_mut().push((self.path, booked)));
        match booked {
            Booked::Captured => {
                engine_telemetry::metrics::record_graph_capture_event(self.path, "captured");
            }
            Booked::CapturedCount(count) => {
                engine_telemetry::metrics::record_graph_captured_count(self.path, count);
            }
            Booked::Replay { hit } => {
                engine_telemetry::metrics::record_graph_capture_replay_outcome(self.path, hit);
            }
        }
    }

    /// Books whether `batch` replayed. Only a step a decode graph could serve
    /// books, as the registry boot books only steps eligible for a replay.
    pub(crate) fn book_replay(&self, batch: &ReadyBatch, hit: bool) {
        if step_shape(batch, self.replicas).is_some() {
            self.book(Booked::Replay { hit });
        }
    }

    /// Bounds a per-row export's dispatch records and probes at `query`
    /// query rows per request: the export's `K + 1`.
    #[must_use]
    pub(crate) fn with_per_row_query(mut self, query: Option<usize>) -> Self {
        self.per_row_query = query;
        self
    }

    /// The query bound `width`'s records, key and probes resolve at: a
    /// per-row export's `K + 1` at a verify width, and the width's own
    /// `w + 1` at width 0, whose graph runs a row's one active token.
    fn records_query(&self, width: usize) -> usize {
        // The plan's widths never exceed K, so the max only documents the
        // invariant that the records cover the widened width.
        self.per_row_query
            .filter(|_| width > 0)
            .unwrap_or(width + 1)
            .max(width + 1)
    }

    /// Floors the plan at `floor` per-replica rows: at the floor and above
    /// every width in `widths` captures, below it only `below`'s. The floor
    /// falls back to 1 when `below` is empty, which captures every width at
    /// every row count, as a plan without a floor does.
    #[must_use]
    pub(crate) fn with_floor(mut self, floor: usize, below: Vec<usize>) -> Self {
        self.floor = if below.is_empty() { 1 } else { floor };
        self.below_floor_widths = below;
        self
    }

    /// The decode plan: every row count from 1 to the cap at every width it
    /// serves there (the drafts a step verifies, 0 for plain decode), at
    /// every cache length the tree names for that width up to the plan's
    /// top, and the last length of each key the kernels resolve between two
    /// of those (the key a graph holds, so with the tree's key at the
    /// draft's width under a draft). Largest first, so peak allocations
    /// happen up front and a key is captured at the longest bound that
    /// resolves to it.
    ///
    /// Row counts below the floor capture only the below-floor widths — the
    /// ones a ladder's controller still serves below its floor — and the
    /// probes cover both sets, so a below-floor width aligns at every row
    /// count it captures at.
    pub(crate) fn decode_plan(&self) -> Vec<CaptureShape> {
        let mut lengths: Vec<usize> = (self.widths.iter().chain(&self.below_floor_widths))
            .flat_map(|&width| {
                // The probes and boundaries resolve at the query the
                // shape's records stage, so a key and its records agree.
                let q = self.records_query(width);
                let mut probes = self.tree.probe_cache_lengths(self.max_cache_length, q);
                // Where the kernels' key changes between two probes, a
                // step must align to its own key's last length, not past it.
                let boundaries = self
                    .tree
                    .key_boundaries(self.max_rows, q, self.draft_q, &probes);
                probes.extend(boundaries);
                probes
            })
            .collect();
        lengths.sort_unstable();
        lengths.dedup();
        let mut shapes: Vec<CaptureShape> = (1..=self.max_rows)
            .flat_map(|rows| {
                // Below the floor only the below-floor widths capture.
                let widths = if rows < self.floor {
                    &self.below_floor_widths
                } else {
                    &self.widths
                };
                let lengths = &lengths;
                widths.iter().flat_map(move |&width| {
                    lengths.iter().map(move |&cache_bound| CaptureShape {
                        rows,
                        q: width + 1,
                        cache_bound,
                    })
                })
            })
            .collect();
        shapes.sort_unstable_by_key(|shape| {
            std::cmp::Reverse((shape.q, shape.rows, shape.cache_bound))
        });
        shapes
    }

    /// The key `shape` resolves to.
    pub(crate) fn key(&self, shape: CaptureShape) -> CaptureKey {
        let chars = self.record_characteristics(shape);
        let mut verify = self.tree.resolve_attn_key(chars);
        let draft = self.draft_q.map(|q| {
            let mut draft = self.tree.resolve_attn_key(BatchCharacteristics {
                max_prompt_length: q,
                ..chars
            });
            // A separate draft cache: each forward keys only its own leaves' split.
            if let KvNode::Multi(children) = self.tree.root()
                && children.contains_key(DRAFT_SUBTREE)
            {
                zero_d64_splits(&mut verify, DRAFT_SUBTREE);
                zero_d64_splits(&mut draft, TARGET_SUBTREE);
            }
            draft
        });
        CaptureKey {
            rows: shape.rows,
            q: shape.q,
            verify,
            draft,
        }
    }

    /// The characteristics `shape`'s records, key and probes resolve at: the
    /// shape's own, with a per-row verify shape's query bound raised to the
    /// `K + 1` rows its graph gives a row, so one shape's key and its
    /// records describe the same launch.
    fn record_characteristics(&self, shape: CaptureShape) -> BatchCharacteristics {
        let chars = shape.characteristics();
        BatchCharacteristics {
            max_prompt_length: chars.max_prompt_length.max(self.records_query(shape.q - 1)),
            ..chars
        }
    }

    /// Records `shape`'s key, and whether it still needs a capture.
    pub(crate) fn record(&mut self, shape: CaptureShape) -> (CaptureKey, bool) {
        let key = self.key(shape);
        if let Err(at) = self.lengths.binary_search(&shape.cache_bound) {
            self.lengths.insert(at, shape.cache_bound);
        }
        self.records.insert(shape, key.clone());
        let needed = !self.entries.contains_key(&key);
        (key, needed)
    }

    /// Captures every key of `plan` over `target`'s inputs, each staged from
    /// a probe on the null page: largest first, each distinct key once. A
    /// capture that fails ends the process in the bridge, which reports the
    /// shape's [`capture_hint`] if it ran out of memory; this boot sets no
    /// capture floor, so the bridge refuses none.
    pub(crate) fn warmup(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut dyn ShapeTarget,
        kv: &UnifiedKv,
        plan: &[CaptureShape],
    ) {
        let start = std::time::Instant::now();
        for &shape in plan {
            let (key, needed) = self.record(shape);
            if !needed {
                continue;
            }
            let counts = vec![shape.rows; self.replicas];
            let width = shape.q - 1;
            let records_query = self.records_query(width);
            let batch = unified_warmup::null_probe_at_query(
                kv,
                &counts,
                // The probe's rows end at the bound its records claim, so
                // its last read lands on `cache_bound - 1`.
                shape.cache_bound.saturating_sub(records_query),
                width,
                // A step that verifies drafts, or any step of a speculative
                // graph: the probe itself stages `Verify { k: 0 }` at width 0.
                width > 0 || self.draft_q.is_some(),
                records_query,
            );
            target.stage_at_shape(Some(self.shape_records(shape)));
            target.stage(rt, &batch);
            let id = self.next_id;
            self.next_id += 1;
            rt.set_capture_hint(Some(capture_hint(
                shape,
                self.max_rows,
                &self.widths,
                self.draft_q.is_some(),
                self.replicas,
            )));
            let output_map = target.capture(rt, batch.batch_id, id);
            debug_assert!(!output_map.is_null(), "the bridge refused no capture");
            self.entries.insert(key, Entry { id, output_map });
            self.book(Booked::Captured);
        }
        rt.set_capture_hint(None);
        target.stage_at_shape(None);
        self.book(Booked::CapturedCount(self.entries.len() as u64));
        info!(
            graphs = self.entries.len(),
            probes = self.records.len(),
            widths = ?self.widths,
            below_floor_widths = ?self.below_floor_widths,
            floor = self.floor,
            lengths = self.lengths.len(),
            warmup_secs = start.elapsed().as_secs_f64(),
            "graph capture warmup complete",
        );
    }

    pub(crate) fn captured_count(&self) -> usize {
        self.entries.len()
    }

    /// Every captured (width, rows, cache length), so the timing sweep times exactly the graphs
    /// the boot minted; smallest first, so the sweep's fold keeps each key's longest timed length.
    pub(crate) fn captured_cost_probes(&self) -> Vec<(usize, usize, usize)> {
        let mut probes: Vec<(usize, usize, usize)> = (self.records.iter())
            .filter(|(_, key)| self.entries.contains_key(*key))
            .map(|(shape, _)| (shape.q - 1, shape.rows, shape.cache_bound))
            .collect();
        probes.sort_unstable();
        probes
    }

    /// Whether warmup kept a graph.
    ///
    /// # Errors
    /// A plan that kept no graph at all.
    pub(crate) fn check(&self) -> Result<(), String> {
        if self.entries.is_empty() {
            return Err("the capture plan holds no shape".into());
        }
        Ok(())
    }

    /// The shape `batch` replays at: rows of its widest replica, its query
    /// width, and its furthest reach aligned up to a probed length. `None`
    /// for a step no capture serves: a prefill row, or a row count or width
    /// the plan does not hold.
    ///
    /// # Panics
    /// On a decode step that reaches past the top probe, as MAX's
    /// `_bucket_cache_length` raises: the plan's top probe covers every reach
    /// a served step can have ([`top_probe`]), so such a step is a bug, not
    /// an eager step.
    pub(crate) fn align(&self, batch: &ReadyBatch) -> Option<CaptureShape> {
        let (rows, q, reach) = step_shape(batch, self.replicas)?;
        let at = self.lengths.partition_point(|&len| len < reach);
        let Some(&cache_bound) = self.lengths.get(at) else {
            panic!(
                "a decode step reaching {reach} cache tokens exceeds the largest captured length \
                 {:?}",
                self.lengths.last()
            );
        };
        let shape = CaptureShape {
            rows,
            q,
            cache_bound,
        };
        self.records.contains_key(&shape).then_some(shape)
    }

    /// Whether `batch` is a decode-shaped step no captured graph serves:
    /// [`Self::align`] resolves its `(rows, q, reach)` — one token per row,
    /// one forward, no image rows, so the prefill steps that fail `align` by
    /// design are excluded — but no record holds the shape it aligns to. The
    /// floor-aware plan records no below-floor narrow shape, so a cached
    /// ladder width serving below the ladder floor lands here; the caller
    /// names the miss at its eager fallback.
    pub(crate) fn missed_decode_shape(&self, batch: &ReadyBatch) -> bool {
        #[cfg(test)]
        self.miss_probes.set(self.miss_probes.get() + 1);
        step_shape(batch, self.replicas).is_some() && self.align(batch).is_none()
    }

    /// How many steps probed the miss so far: the test seam behind the
    /// probe's cost pin.
    #[cfg(test)]
    pub(crate) fn miss_probes(&self) -> usize {
        self.miss_probes.get()
    }

    /// The records `batch` stages at its captured shape, and the batch that
    /// replays: `batch` itself, or its replicas padded to the shape's rows.
    /// The records sit beside the batch, so aligning leaves the scheduler's
    /// steps, which step reuse shares, as they are. `None` leaves the batch
    /// for an eager forward.
    /// A step that needs pad rows is left alone unless `pad` allows them (a
    /// chained step's outputs are read by row).
    pub(crate) fn prepare(
        &self,
        batch: &ReadyBatch,
        kv: &UnifiedKv,
        pad: bool,
    ) -> Option<(Prepared, ShapeRecords)> {
        let shape = self.align(batch)?;
        let key = self.records.get(&shape)?;
        if !self.entries.contains_key(key) {
            return None;
        }
        let records = self.shape_records(shape);
        let uneven = batch.batch_size() != shape.rows * self.replicas;
        if uneven && !pad {
            return None;
        }
        if uneven {
            let (padded, real) = pad_replicas(batch, kv, shape.rows, 1);
            let padded = Prepared::Padded {
                batch: Box::new(padded),
                real,
            };
            return Some((padded, records));
        }
        Some((Prepared::InPlace, records))
    }

    /// The dispatch records and host lengths `shape`'s replays stage (and
    /// the draft's at its width), as MAX's
    /// `runtime_inputs(batch_characteristics=...)` prepares them.
    fn shape_records(&self, shape: CaptureShape) -> ShapeRecords {
        let narrow = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let chars = self.record_characteristics(shape);
        ShapeRecords {
            max_lengths: [
                narrow(chars.max_prompt_length),
                narrow(chars.max_cache_valid_length),
            ],
            dispatch: self.tree.dispatch_records(chars),
            draft_dispatch: (self.draft_q)
                .map(|q| {
                    self.tree.dispatch_records(BatchCharacteristics {
                        max_prompt_length: q,
                        ..chars
                    })
                })
                .unwrap_or_default(),
        }
    }

    /// The key `batch` replays under: its aligned shape's, once its
    /// replicas are even.
    fn key_of(&self, batch: &ReadyBatch) -> Option<&CaptureKey> {
        let shape = self.align(batch)?;
        // An uneven step replays only once padded.
        if batch.batch_size() != shape.rows * self.replicas {
            return None;
        }
        self.records.get(&shape)
    }

    /// The claimed rows a timing replay reads: `rows` per replica at the
    /// cache length it runs, each holding the length less its query and
    /// reaching it back, on the pool's real, distinct pages — the sized
    /// pool's twin of warmup's null probe, as the registry's
    /// `time_captured_step` claims its timing rows through
    /// `claim_verify_rows`. Every probe the sweep times verifies drafts
    /// (an adaptive artifact is speculative and its widths start at 1), so
    /// the claim always builds a `Verify { k: width }` step. `None` when
    /// the pool cannot hold the claim: the entry records `None`, never a
    /// null-page timing.
    pub(crate) fn timing_claim(
        &self,
        kv: &UnifiedKv,
        width: usize,
        rows: usize,
        cache_length: usize,
        reserve: usize,
    ) -> Option<(ReadyBatch, unified_warmup::Claim)> {
        let counts = vec![rows; self.replicas];
        unified_warmup::claim_verify_rows(
            kv,
            &counts,
            cache_length.saturating_sub(self.records_query(width)),
            width,
            reserve,
            None,
        )
    }

    /// The records `batch` stages at its captured shape, `None` when no
    /// capture serves it — the same align, records and entries checks a
    /// replay under [`Self::replay_captured`] runs, so a `Some` here means
    /// the replay runs.
    pub(crate) fn replay_records(&self, batch: &ReadyBatch) -> Option<ShapeRecords> {
        let shape = self.align(batch)?;
        let key = self.records.get(&shape)?;
        if !self.entries.contains_key(key) {
            return None;
        }
        Some(self.shape_records(shape))
    }

    /// Replays `batch`'s captured graph over `target`: the replay
    /// [`DecodeReplay::replay`] runs, on the shared runner the timing sweep
    /// holds. `None` when no capture serves the batch — the caller records
    /// an untimed entry, never an eager forward's timing. It books nothing:
    /// a timing replay is not a served step, so only the trait's replay books.
    pub(crate) fn replay_captured(
        &self,
        rt: &mut dyn RuntimeBridge,
        target: &mut dyn CaptureTarget,
        batch: &ReadyBatch,
    ) -> Option<u64> {
        let key = self.key_of(batch)?;
        let id = self.entries.get(key)?.id;
        debug_assert_shape_derived(batch, key.rows, self.replicas);
        {
            phase!(Phase::ExecGraphReplay);
            target.replay(rt, batch.batch_id, id);
        }
        Some(id)
    }
}

/// What warmup captures over: a [`CaptureTarget`] that stages each probe at
/// its shape's records.
pub(crate) trait ShapeTarget: CaptureTarget {
    /// The records the next stagings take for the shape, `None` for a
    /// batch's own.
    fn stage_at_shape(&mut self, records: Option<ShapeRecords>);

    /// The readback a replayed step pays after its replay: the blocking
    /// output reads and the draft distribution carry. The timing sweep
    /// runs it after its timed window closes; a target that reads nothing
    /// (the plain forward) runs none.
    fn readback(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _output: &mut TensorMapHandle,
        _batch: &ReadyBatch,
    ) {
    }
}

/// Zeroes the depth-64 split of `key`'s leaves under the `subtree` child.
fn zero_d64_splits(key: &mut MultiAttnKey, subtree: &str) {
    for (path, leaf_key) in &mut key.0 {
        if path.split('.').next() == Some(subtree) {
            leaf_key.d64_split = 0;
        }
    }
}

/// The plan's top probe: the furthest a served decode step reaches. A row
/// holds at most `max_length` tokens with the widest verify's drafts (`width`)
/// queried past its last, and its reach adds the drafts the step writes past
/// what it verifies and the fed margin a fed step's rows run ahead of the
/// host by (`engine_kv::step::row_records`), as MAX's
/// `_effective_max_cache_length` adds the speculative slack.
pub(crate) fn top_probe(
    max_length: usize,
    width: usize,
    num_draft_tokens: usize,
    fed_margin: usize,
) -> usize {
    max_length + width + num_draft_tokens + fed_margin
}

/// `(rows of the widest replica, query width, furthest reach)` of a step a
/// decode graph serves: every row decodes one token (and verifies the step's
/// drafts), in one forward, with no image rows. `None` for any other step.
fn step_shape(batch: &ReadyBatch, replicas: usize) -> Option<(usize, usize, usize)> {
    if !batch.is_width_one_decode() || batch.vision.is_some() {
        return None;
    }
    let q = 1 + batch.spec_plan.verify_width();
    let splits = &batch.data_parallel_splits;
    let rows = if replicas > 1 && splits.len() == replicas + 1 {
        splits.windows(2).map(|w| w[1] - w[0]).max()?
    } else {
        batch.batch_size()
    };
    let reach = if batch.kv_steps.is_empty() {
        batch
            .kv_inputs
            .classes
            .first()?
            .max_lengths
            .get(1)
            .copied()?
    } else {
        (batch.kv_steps.iter())
            .map(|step| step.max_lengths[1])
            .max()?
    };
    Some((rows.max(1), q, reach as usize))
}

/// Checks that the host inputs a replay keeps at their captured values (the
/// `shape` mode of `capture.host_inputs`) are the ones the key derives: one
/// token per row and every replica at `rows` rows.
fn debug_assert_shape_derived(batch: &ReadyBatch, rows: usize, replicas: usize) {
    if cfg!(debug_assertions) {
        let offsets: Vec<u32> = (0..=rows * replicas)
            .map(|row| u32::try_from(row).expect("rows fit u32"))
            .collect();
        assert_eq!(
            batch.row_offsets.as_slice(),
            offsets,
            "a replayed step's row offsets"
        );
        if replicas > 1 {
            let splits: Vec<usize> = (0..=replicas).map(|r| r * rows).collect();
            assert_eq!(
                batch.data_parallel_splits.as_slice(),
                splits,
                "a replayed step's replica splits"
            );
        }
    }
}

/// Which batch replays a step [`CaptureRunner::prepare`] aligned.
pub(crate) enum Prepared {
    /// The batch itself replays.
    InPlace,
    /// `batch` replays in its place: every replica grown to the shape's rows,
    /// real row `i` at `real[i]`.
    Padded {
        batch: Box<ReadyBatch>,
        real: Vec<usize>,
    },
}

/// `batch` with every replica grown to `rows` rows, and where each real row
/// landed. Each added row is inert, whatever the model:
///
/// - Its KV is the null page: its lookup rows and state rows are each leaf's
///   null page, so it reads and writes only null pages and claims nothing.
/// - It carries `pad_tokens` tokens of id 0 at cache length 0 (a prefill
///   shape spreads its spare tokens over pad rows this way), drafts of
///   [`MAGIC_DRAFT_TOKEN_ID`] at the plan's width, no grammar mask,
///   greedy sampling, and the overlap drop slot.
/// - Its per-row verify scores are zeros at the carrier's width. The MAGIC
///   drafts floor the row: `rows_without_proposals` flags a row whose every
///   draft is MAGIC, and `floored_survival` sets a flagged row's survival
///   to -1.0. The graph's per-row budget spends nothing on it.
/// - The MAGIC drafts are token 42, a valid vocab id, so the flooring is
///   not reserved to pad rows: a real row whose every draft is 42 loses
///   its verify slot too — a speed cost that argmax drafts make rare.
/// - It is marked `is_padding`, so a speculative step keeps nothing it
///   proposes, and its outputs are dropped through `real`.
///
/// Expert routing sees a pad row's tokens like any other row's: a known
/// cost, since the contract records no per-row routing mask to exclude them
/// yet (the prefill capture work adds one). Their outputs are dropped.
#[allow(clippy::too_many_lines)] // One pass over every per-row field.
pub(crate) fn pad_replicas(
    batch: &ReadyBatch,
    kv: &UnifiedKv,
    rows: usize,
    pad_tokens: usize,
) -> (ReadyBatch, Vec<usize>) {
    let dp = kv.replicas().max(1);
    let splits: SmallVec<[usize; 9]> = if batch.data_parallel_splits.len() == dp + 1 {
        batch.data_parallel_splits.iter().copied().collect()
    } else {
        smallvec![0, batch.batch_size()]
    };
    let size = rows * dp;
    let k = batch.spec_plan.verify_width();
    let mut padded = ReadyBatch {
        batch_id: batch.batch_id,
        sampled: batch.sampled,
        priority: batch.priority,
        spec_plan: batch.spec_plan,
        grammar_mask_gate: batch.grammar_mask_gate.clone(),
        ..ReadyBatch::default()
    };
    padded.row_offsets.push(0);
    let mut drafts = batch.spec_draft_tokens.as_ref().map(|_| SmallVec::new());
    let mut masks = batch
        .spec_bitmasks
        .as_ref()
        .map(|_| Vec::with_capacity(size));
    // Pad rows carry inert zeros at the carrier's width, the export's K:
    // staging asserts the flat length against the graph's static width.
    let carrier = batch.spec_per_row.as_ref();
    let mut scores: Option<DraftScoreRows> = carrier.map(|_| SmallVec::new());
    let score_width = carrier.map_or(0, |carrier| {
        let width = carrier.draft_scores.first().map_or(0, SmallVec::len);
        assert!(
            carrier.draft_scores.iter().all(|row| row.len() == width),
            "the score carrier's rows must hold one width, the first row's"
        );
        width
    });
    // A per-row step's pad rows carry the carrier's width K, matching the
    // scores: the graph binds its `num_steps` at K on every step.
    let pad_k = if carrier.is_some() { score_width } else { k };
    let mut cache_lengths: SmallVec<[u32; 16]> = SmallVec::with_capacity(size);
    let real_lengths = &batch
        .kv_inputs
        .classes
        .first()
        .map(|class| &class.cache_lengths);
    let mut real = Vec::with_capacity(batch.batch_size());
    // Each padded row's source row, `None` for a pad row.
    let mut sources: Vec<Option<usize>> = Vec::with_capacity(size);
    for replica in 0..dp {
        for row in splits[replica]..splits[replica + 1] {
            real.push(padded.sequences.len());
            sources.push(Some(row));
            padded.sequences.push(batch.sequences[row].clone());
            let span = batch.row_offsets[row] as usize..batch.row_offsets[row + 1] as usize;
            padded.tokens.extend_from_slice(&batch.tokens[span]);
            if let (Some(drafts), Some(source)) = (&mut drafts, &batch.spec_draft_tokens) {
                drafts.push(source[row].clone());
            }
            if let (Some(masks), Some(source)) = (&mut masks, &batch.spec_bitmasks) {
                masks.push(source[row].clone());
            }
            if let (Some(scores), Some(carrier)) = (&mut scores, carrier) {
                scores.push(carrier.draft_scores[row].clone());
            }
            cache_lengths.push(real_lengths.and_then(|l| l.get(row).copied()).unwrap_or(0));
            padded
                .row_offsets
                .push(u32::try_from(padded.tokens.len()).expect("tokens fit u32"));
        }
        let id = pad_scratch_id(replica);
        for _ in splits[replica + 1] - splits[replica]..rows {
            sources.push(None);
            padded.sequences.push(SequenceInfo {
                id,
                is_padding: true,
                active_tokens: smallvec![0; pad_tokens],
                ..SequenceInfo::default()
            });
            padded.tokens.extend(std::iter::repeat_n(0, pad_tokens));
            if let Some(drafts) = &mut drafts {
                // MAGIC drafts floor the pad row. It takes no verify slot
                // and builds no merged segment.
                drafts.push(smallvec![MAGIC_DRAFT_TOKEN_ID; pad_k]);
            }
            if let Some(masks) = &mut masks {
                masks.push(vec![None; pad_k + 1]);
            }
            if let Some(scores) = &mut scores {
                scores.push(smallvec![0.0; score_width]);
            }
            cache_lengths.push(0);
            padded
                .row_offsets
                .push(u32::try_from(padded.tokens.len()).expect("tokens fit u32"));
        }
    }
    padded.spec_draft_tokens = drafts;
    padded.spec_bitmasks = masks;
    padded.spec_per_row = match (scores, batch.spec_per_row.as_ref()) {
        (Some(draft_scores), Some(carrier)) => Some(Box::new(SpecPerRowVerify {
            draft_scores,
            score_coeffs: carrier.score_coeffs.clone(),
        })),
        (None, None) => None,
        _ => unreachable!("the scores and the carrier exist together"),
    };
    padded.decoder_position_ids = pad_positions(batch, &sources, pad_tokens);
    if dp > 1 {
        padded.data_parallel_splits = (0..=dp).map(|r| r * rows).collect();
    }
    if batch.kv_steps.len() >= dp {
        let steps = &batch.kv_steps[..dp];
        let lut_width = steps[0].lut_width as usize;
        padded.kv_inputs = group_inputs_with(steps, kv.bindings(), |_, leaf, luts| {
            let null = kv.bindings()[usize::from(leaf.0)].null_id;
            let mut table = Vec::with_capacity(size * lut_width);
            for (replica, lut) in luts.iter().enumerate() {
                table.extend_from_slice(&lut.rows);
                table.resize((replica + 1) * rows * lut_width, null);
            }
            LookupTable::from(table)
        });
        padded.kv_steps = (steps.iter())
            .map(|step| Arc::new(pad_step_without_luts(step, rows, kv.bindings())))
            .collect();
    } else {
        padded.kv_inputs = KVCacheInputs {
            classes: (batch.kv_inputs.classes.iter())
                .map(|class| KVClassInputs {
                    max_lengths: class.max_lengths.clone(),
                    lut_width: class.lut_width,
                    ..KVClassInputs::default()
                })
                .collect(),
            per_group_dispatch_metadata: batch.kv_inputs.per_group_dispatch_metadata.clone(),
        };
    }
    for class in &mut padded.kv_inputs.classes {
        class.cache_lengths = cache_lengths.iter().copied().collect();
    }
    (padded, real)
}

/// The 3-axis positions of a batch padded from `batch`, axis by axis: each
/// real row's own (its `sources` entry), and a pad row's `pad_tokens` tokens
/// at positions from 0, as a row at cache length 0 holds. Empty when `batch`
/// carries none.
fn pad_positions(batch: &ReadyBatch, sources: &[Option<usize>], pad_tokens: usize) -> Vec<i64> {
    let tokens = batch.tokens.len();
    if batch.decoder_position_ids.is_empty() || tokens == 0 {
        return Vec::new();
    }
    let mut positions = Vec::with_capacity(batch.decoder_position_ids.len());
    for axis in batch.decoder_position_ids.chunks_exact(tokens) {
        for source in sources {
            match *source {
                Some(row) => positions.extend_from_slice(
                    &axis[batch.row_offsets[row] as usize..batch.row_offsets[row + 1] as usize],
                ),
                None => {
                    positions.extend((0..pad_tokens).map(|j| i64::try_from(j).expect("fits i64")));
                }
            }
        }
    }
    positions
}

impl DecodeReplay for CaptureRunner {
    fn replay(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        target: &mut dyn CaptureTarget,
        batch: &ReadyBatch,
    ) -> Option<u64> {
        let replayed = self.replay_captured(rt, target, batch);
        self.book_replay(batch, replayed.is_some());
        replayed
    }

    fn output_map_mut(&mut self, id: u64) -> Option<&mut TensorMapHandle> {
        (self.entries.values_mut())
            .find(|entry| entry.id == id)
            .map(|entry| &mut entry.output_map)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use engine_core::{
        DispatchMetadataField, Dtype,
        kv_manager::DispatchFields,
        pipeline_artifact::{
            KVCache, KVCacheLayout, KVPoolGroup, KVPoolLeaf, PipelineArtifact, RecurrentStateCache,
            StateRegion, test_support,
        },
        ready_batch::{DraftScoreRows, SpecStepPlan},
        test_util::FakeBridge,
    };
    use engine_kv::{UnifiedKvCache, artifact::LayoutBounds};

    use super::*;
    use crate::artifact::test_fixtures::{artifact, cache, capture_plan_with, runner};

    /// Two partitions once the cache and the query rows pass 3,008: the
    /// kernels' key the plan's boundary probes split at.
    #[derive(Debug)]
    struct PastThreeThousand;

    impl engine_kv::attn_dispatch::AttnDispatchResolver for PastThreeThousand {
        fn resolve(
            &self,
            _desc: &engine_kv::attn_dispatch::AttnDispatchDesc,
            batch_size: usize,
            q_max_seq_len: usize,
            max_cache_valid_length: usize,
        ) -> Result<engine_kv::attn_dispatch::AttnDispatch, String> {
            let wide = |n: usize| i64::try_from(n).expect("a test shape");
            let partitions = if max_cache_valid_length + q_max_seq_len > 3008 {
                2
            } else {
                1
            };
            Ok(engine_kv::attn_dispatch::AttnDispatch {
                key: [partitions].into_iter().collect(),
                metadata: [
                    wide(batch_size),
                    wide(q_max_seq_len),
                    partitions,
                    wide(max_cache_valid_length),
                ]
                .into_iter()
                .collect(),
            })
        }
    }

    /// Aligning a step stages its shape's records beside it and leaves its
    /// steps, which step reuse shares with the scheduler, as they are: a
    /// replay copies none of their lookup tables.
    #[test]
    fn aligning_a_step_shares_its_steps_and_stages_its_shape_records() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = runner(&artifact, &kv);
        let plan = runner.decode_plan();
        let mut target = Recorder::default();
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        let width = runner.widths[0];
        let batch = unified_warmup::null_probe(&kv, &[2, 2], 100, width, true);
        let held: Vec<Arc<_>> = batch.kv_steps.iter().map(Arc::clone).collect();
        let own = held[0].max_lengths;
        let Some((Prepared::InPlace, records)) = runner.prepare(&batch, &kv, false) else {
            panic!("an even step replays in place");
        };
        for (step, held) in batch.kv_steps.iter().zip(&held) {
            assert!(Arc::ptr_eq(step, held), "the step is the scheduler's own");
            assert_eq!(Arc::strong_count(held), 2, "no copy of the step");
            assert_eq!(step.max_lengths, own, "the step keeps its own lengths");
        }
        let shape = runner.align(&batch).expect("a captured shape");
        assert!(shape.cache_bound > own[1] as usize, "the reach aligns up");
        let chars = shape.characteristics();
        assert_eq!(
            records,
            ShapeRecords {
                max_lengths: [
                    u32::try_from(width + 1).expect("small"),
                    u32::try_from(shape.cache_bound).expect("small"),
                ],
                dispatch: runner.tree.dispatch_records(chars),
                draft_dispatch: runner.tree.dispatch_records(BatchCharacteristics {
                    max_prompt_length: runner.draft_q.expect("a draft"),
                    ..chars
                }),
            }
        );
        assert!(
            runner.replay(&mut rt, &mut target, &batch).is_some(),
            "it replays"
        );
    }

    /// A floor-aware plan records no below-floor narrow shape, so a decode
    /// step at one names the miss: `missed_decode_shape` holds for it, and
    /// for no step the plan serves — not for a served decode step, and not
    /// for a prefill step, which fails `align` by design.
    #[test]
    fn a_below_floor_narrow_decode_step_names_the_miss() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        // A ladder of widths [1, 7] at and above the floor, K below it: the
        // plan records no narrow shape below the floor.
        let base = runner(&artifact, &kv);
        let mut runner = CaptureRunner::new(
            base.tree,
            base.replicas,
            base.max_rows,
            vec![1, 7],
            base.draft_q,
            base.max_cache_length,
        )
        .with_floor(2, vec![7]);
        let plan = runner.decode_plan();
        runner.warmup(&mut rt, &mut Recorder::default(), &kv, &plan);
        let width = 1;
        // One row below the floor at the narrow width: the plan holds no
        // record of it, so the step names the miss.
        let missed = unified_warmup::null_probe(&kv, &[1, 1], 100, width, true);
        assert!(runner.align(&missed).is_none(), "no record serves it");
        assert!(runner.missed_decode_shape(&missed));
        // Two rows at the plan's width: a record serves it, no miss.
        let served = unified_warmup::null_probe(&kv, &[2, 2], 100, width, true);
        assert!(runner.align(&served).is_some(), "a record serves it");
        assert!(!runner.missed_decode_shape(&served));
        // A prefill step fails `align` by design, so it names no miss.
        let mut prefill = unified_warmup::null_probe(&kv, &[2, 2], 100, width, true);
        for seq in &mut prefill.sequences {
            seq.is_prefilling = true;
            seq.active_tokens.push(0);
        }
        assert!(!runner.missed_decode_shape(&prefill));
    }

    /// A decode step that reaches past the top probe fails fast, as MAX's
    /// `_bucket_cache_length` raises, rather than running eager.
    #[test]
    #[should_panic(expected = "exceeds the largest captured length")]
    fn a_step_past_the_top_probe_fails_fast() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = runner(&artifact, &kv);
        let plan = runner.decode_plan();
        runner.warmup(&mut rt, &mut Recorder::default(), &kv, &plan);
        let width = runner.widths[0];
        let batch = unified_warmup::null_probe(&kv, &[2, 2], 4096, width, true);
        let _ = runner.align(&batch);
    }

    /// The top probe covers the furthest a fed verify step reaches: a row one
    /// token short of the max length, verifying the widest drafts, whose
    /// reach adds the drafts written past them and the fed margin.
    #[test]
    fn the_top_probe_covers_the_furthest_fed_verify_step() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let base = runner(&artifact, &kv);
        let width = *base.widths.iter().max().expect("a width");
        let margin = width + 1;
        kv.cache()
            .set_fed_margin(u32::try_from(margin).expect("small"));
        let drafts = (kv.cache().attention())
            .and_then(|attention| attention.drafts)
            .map_or(0, |drafts| drafts.num_draft_tokens as usize);
        let top = top_probe(4096, width, drafts, margin);
        let mut runner = CaptureRunner::new(
            base.tree,
            base.replicas,
            base.max_rows,
            base.widths,
            base.draft_q,
            top,
        );
        let plan = runner.decode_plan();
        runner.warmup(&mut rt, &mut Recorder::default(), &kv, &plan);
        let batch = unified_warmup::null_probe(&kv, &[2, 2], 4096 - 1, width, true);
        let shape = runner.align(&batch).expect("a captured shape");
        assert_eq!(shape.cache_bound, top);
    }

    #[derive(Default)]
    struct Recorder {
        staged: Option<ShapeRecords>,
        records: HashMap<u64, ShapeRecords>,
        captured: Vec<(usize, u64)>,
    }

    impl ShapeTarget for Recorder {
        fn stage_at_shape(&mut self, records: Option<ShapeRecords>) {
            self.staged = records;
        }
    }

    impl CaptureTarget for Recorder {
        fn stage(&mut self, _: &mut dyn RuntimeBridge, _: &ReadyBatch) {}

        fn capture(&mut self, _: &mut dyn RuntimeBridge, _: u64, key: u64) -> TensorMapHandle {
            self.records
                .insert(key, self.staged.take().expect("staged records"));
            self.captured.push((0, key));
            TensorMapHandle::test_sentinel(u32::try_from(key).expect("small key"))
        }

        fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, key: u64) {
            self.captured.push((1, key));
        }
    }

    /// A speculative decoder's graphs book under `path="spec"`, as the
    /// registry's spec executors booked theirs, and a plain decoder's under
    /// `main`: warmup books each capture and the count it kept, and a decode
    /// step books whether it replayed. A step no graph serves books nothing.
    #[test]
    fn a_speculative_runner_books_its_graphs_under_the_spec_path() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        for (speculative, path) in [(true, "spec"), (false, "main")] {
            let base = runner(&artifact, &kv);
            let (widths, draft_q) = if speculative {
                (base.widths, base.draft_q)
            } else {
                (vec![0], None)
            };
            let mut runner = CaptureRunner::new(
                base.tree,
                base.replicas,
                base.max_rows,
                widths,
                draft_q,
                base.max_cache_length,
            );
            BOOKED.with(|log| log.borrow_mut().clear());
            let plan = runner.decode_plan();
            let mut target = Recorder::default();
            runner.warmup(&mut rt, &mut target, &kv, &plan);
            let width = runner.widths[0];
            let even = unified_warmup::null_probe(&kv, &[2, 2], 100, width, speculative);
            assert!(runner.replay(&mut rt, &mut target, &even).is_some());
            // Uneven replicas replay only once padded.
            let uneven = unified_warmup::null_probe(&kv, &[2, 1], 100, width, speculative);
            assert!(runner.replay(&mut rt, &mut target, &uneven).is_none());
            let mut prefill = even.clone();
            prefill.sequences[0].is_prefilling = true;
            runner.book_replay(&prefill, false);
            let graphs = runner.captured_count();
            assert!(graphs > 0, "{path}");
            let mut expected = vec![(path, Booked::Captured); graphs];
            expected.extend([
                (path, Booked::CapturedCount(graphs as u64)),
                (path, Booked::Replay { hit: true }),
                (path, Booked::Replay { hit: false }),
            ]);
            assert_eq!(BOOKED.with(std::cell::RefCell::take), expected, "{path}");
        }
    }

    fn shape(rows: usize, width: usize) -> CaptureShape {
        CaptureShape {
            rows,
            q: width + 1,
            cache_bound: 4096,
        }
    }

    /// Plain decode has one lever, the rows: "44 of 64" re-exports at 43.
    #[test]
    fn a_failed_capture_names_the_batch_size_below_it() {
        assert_eq!(
            capture_hint(shape(44, 0), 64, &[0], false, 1),
            "at decode batch size 44 of 64; re-export the artifact with --max-batch-size 43",
        );
    }

    /// `--max-batch-size` is per data-parallel replica, like the rows a
    /// shape counts: 44 of 64 on each of two replicas is still 43, not 87.
    #[test]
    fn a_failed_capture_under_dp_names_rows_per_replica() {
        assert_eq!(
            capture_levers(shape(44, 0), 64, &[0], false)[0].recommended,
            43
        );
        assert_eq!(
            capture_hint(shape(44, 0), 64, &[0], false, 2),
            "at decode batch size 44 of 64 per data-parallel replica (2 replicas); re-export \
             the artifact with --max-batch-size 43",
        );
    }

    /// A speculative shape above one draft names both levers, either of
    /// which drops it.
    #[test]
    fn a_failed_speculative_capture_names_each_lever() {
        assert_eq!(
            capture_hint(shape(8, 7), 16, &[3, 7], true, 1),
            "at decode batch size 8 of 16 and verify width 7 of 7; re-export the artifact \
             with --max-batch-size 7 or --num-speculative-tokens 6 (any one is enough)",
        );
        // At one draft only the rows are left.
        assert_eq!(
            capture_levers(shape(8, 1), 16, &[1, 7], true),
            vec![CaptureLever {
                dimension: "decode batch size",
                flag: "--max-batch-size",
                failing: 8,
                configured: 16,
                recommended: 7,
            }],
        );
    }

    /// One row at one draft, or of plain decode: no flag value drops it, so
    /// the error leaves only `--no-device-graph-capture`. Never
    /// `--num-speculative-tokens 0`, which turns speculation off.
    #[test]
    fn a_failed_capture_of_the_smallest_shape_names_no_flag() {
        assert!(capture_levers(shape(1, 1), 16, &[1, 7], true).is_empty());
        assert_eq!(
            capture_hint(shape(1, 7), 16, &[3, 7], true, 1),
            "at verify width 7 of 7; re-export the artifact with --num-speculative-tokens 6",
        );
        // The narrowest recorded width still drops at a lower depth: the
        // export caps every width at it.
        assert_eq!(
            capture_hint(shape(1, 3), 16, &[3, 7], true, 1),
            "at verify width 3 of 7; re-export the artifact with --num-speculative-tokens 2",
        );
        assert_eq!(
            capture_hint(shape(1, 0), 16, &[0], false, 1),
            "at decode batch size 1, the smallest shape the warmup captures",
        );
    }

    #[test]
    fn the_plan_runs_largest_first_and_captures_each_key_once() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = runner(&artifact, &kv);
        let plan = runner.decode_plan();
        assert!(!plan.is_empty());
        assert!(plan.windows(2).all(
            |w| (w[0].q, w[0].rows, w[0].cache_bound) >= (w[1].q, w[1].rows, w[1].cache_bound)
        ));
        assert!(
            plan.iter()
                .all(|shape| shape.q == 8 && (1..=4).contains(&shape.rows))
        );
        let keys: HashSet<CaptureKey> = plan.iter().map(|&shape| runner.key(shape)).collect();
        let mut target = Recorder::default();
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        assert_eq!(runner.captured_count(), keys.len());
        assert_eq!(target.captured.len(), keys.len());
        // The keys are a function of the shape: a second runner agrees.
        let again = super::tests::runner(&artifact, &kv);
        for &shape in &plan {
            assert_eq!(again.key(shape), runner.key(shape));
        }
    }

    /// Records the step plan, the step records and the rows' cached lengths of
    /// each probe it stages.
    struct Plans(Vec<(SpecStepPlan, Vec<[u32; 2]>, Vec<usize>)>);

    impl ShapeTarget for Plans {
        fn stage_at_shape(&mut self, _: Option<ShapeRecords>) {}
    }

    impl CaptureTarget for Plans {
        fn stage(&mut self, _: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
            self.0.push((
                batch.spec_plan,
                batch.kv_steps.iter().map(|step| step.max_lengths).collect(),
                batch
                    .sequences
                    .iter()
                    .map(|seq| seq.cached_token_count)
                    .collect(),
            ));
        }

        fn capture(&mut self, _: &mut dyn RuntimeBridge, _: u64, key: u64) -> TensorMapHandle {
            TensorMapHandle::test_sentinel(u32::try_from(key).expect("small key"))
        }

        fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) {}
    }

    /// A speculative graph's width-0 probe is the verify step of no drafts
    /// the scheduler plans, which stages its logits as a verify step does,
    /// not a plain decode step.
    #[test]
    fn a_speculative_width_zero_probe_is_a_verify_step() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let base = runner(&artifact, &kv);
        let mut runner = CaptureRunner::new(
            base.tree,
            base.replicas,
            base.max_rows,
            vec![0, 7],
            base.draft_q,
            base.max_cache_length,
        );
        let plan = runner.decode_plan();
        let mut target = Plans(Vec::new());
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        assert!(
            (target.0.iter()).any(|(plan, ..)| *plan == SpecStepPlan::Verify { k: 0 }),
            "the width-0 probe stages the verify step of no drafts"
        );
        assert!(
            (target.0.iter()).all(|(plan, ..)| matches!(plan, SpecStepPlan::Verify { .. })),
            "{:?}",
            target.0
        );
    }

    /// A per-row export's capture bounds its probes' and its shape records'
    /// query at the export's `K + 1`, not the narrowed plan width's `w + 1`:
    /// the graph's merged window gives a verify row up to `K + 1` query
    /// rows, and a captured launch that covers
    /// only `w + 1` leaves the rows past it unwritten.
    #[test]
    fn a_per_row_capture_bounds_the_query_at_the_export_width() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        // The export's K is 7; the ladder narrows a step to w = 3.
        let (k, w) = (7_usize, 3_usize);
        let base = runner(&artifact, &kv);
        let mut runner = CaptureRunner::new(
            base.tree,
            base.replicas,
            base.max_rows,
            vec![w, k],
            base.draft_q,
            base.max_cache_length,
        )
        .with_per_row_query(Some(k + 1));
        let plan: Vec<_> = runner
            .decode_plan()
            .into_iter()
            .filter(|shape| shape.q == w + 1)
            .collect();
        assert!(!plan.is_empty(), "the plan holds the narrowed width");
        let mut target = Plans(Vec::new());
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        // The probes the capture staged: each one's step records bound the
        // query at K + 1 while its plan stays the narrowed width.
        assert!(
            target
                .0
                .iter()
                .all(|(plan, steps, _)| *plan == SpecStepPlan::Verify { k: w }
                    && steps.iter().all(|lengths| lengths[0] as usize == k + 1)),
            "every staged probe bounds the query at the export's K + 1: {:?}",
            target.0
        );
        // The shape records a replay stages: their dispatch record's
        // q_max covers K + 1 at the narrowed width's shape.
        let shape = plan[0];
        let records = runner.shape_records(shape);
        assert_eq!(
            records.max_lengths[0] as usize,
            k + 1,
            "the shape's host lengths bound the query at K + 1"
        );
        let q_bound = |records: &[DispatchFields], what: &str, bound: usize| {
            for (g, record) in records.iter().enumerate() {
                let fields = &runner.tree.attention().groups[g].dispatch_metadata.fields;
                // Only a group whose record carries the query bound reads
                // the raised characteristic; the others key on the batch.
                if let Some(at) = fields
                    .iter()
                    .position(|f| *f == DispatchMetadataField::QMaxSeqLen)
                {
                    assert_eq!(
                        usize::try_from(record[at]).expect("a non-negative bound"),
                        bound,
                        "{what} group {g}'s dispatch record bounds the query at {bound}"
                    );
                }
            }
        };
        q_bound(&records.dispatch, "the target's", k + 1);
        // The draft forward's own records stay at `draft_q`; the per-row
        // bound belongs to the verify's records alone.
        let draft_q = runner.draft_q.expect("a speculative graph drafts");
        q_bound(&records.draft_dispatch, "the draft's", draft_q);
        assert_eq!(
            runner.record_characteristics(shape).max_prompt_length,
            k + 1
        );
    }

    /// A per-row export's width-0 shape keeps the one query row its graph
    /// runs: the `K + 1` bound belongs to a verify shape alone, and a
    /// context step's captured launch must not run `K + 1` rows.
    #[test]
    fn a_per_row_width_zero_shape_keeps_its_one_query_row() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        // The export's K is 7; the plan holds the width-0 context shape.
        let k = 7_usize;
        let base = runner(&artifact, &kv);
        let mut runner = CaptureRunner::new(
            base.tree,
            base.replicas,
            base.max_rows,
            vec![0, k],
            base.draft_q,
            base.max_cache_length,
        )
        .with_per_row_query(Some(k + 1));
        let plan: Vec<_> = runner
            .decode_plan()
            .into_iter()
            .filter(|shape| shape.q == 1)
            .collect();
        assert!(!plan.is_empty(), "the plan holds the width-0 shape");
        let mut target = Plans(Vec::new());
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        // The staged width-0 probes: one query row each, as their records
        // claim, and the verify step of no drafts.
        assert!(
            target.0.iter().all(|(plan, steps, _)| {
                *plan == SpecStepPlan::Verify { k: 0 }
                    && steps.iter().all(|lengths| lengths[0] as usize == 1)
            }),
            "every staged width-0 probe keeps its one query row: {:?}",
            target.0
        );
        // The shape records and the key stay at the shape's own bound.
        let shape = plan[0];
        let records = runner.shape_records(shape);
        assert_eq!(
            records.max_lengths[0] as usize, 1,
            "the width-0 shape's records keep their one query row"
        );
        assert_eq!(runner.record_characteristics(shape).max_prompt_length, 1);
        assert_eq!(
            runner.key(shape).verify,
            runner.tree.resolve_attn_key(shape.characteristics()),
            "the width-0 key resolves at the shape's own bound"
        );
    }

    /// A per-row export's probe rows and timing claim end at the cache bound
    /// its records claim: the probe holds the bound less the records' query, so its
    /// last read lands on `cache_bound - 1`, as a served step's does.
    #[test]
    fn a_per_row_probe_and_claim_read_just_the_cache_their_records_claim() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        // The export's K is 7; the ladder narrows a step to w = 3.
        let (k, w) = (7_usize, 3_usize);
        let base = runner(&artifact, &kv);
        let mut runner = CaptureRunner::new(
            base.tree,
            base.replicas,
            base.max_rows,
            vec![w, k],
            base.draft_q,
            base.max_cache_length,
        )
        .with_per_row_query(Some(k + 1));
        let narrowed: Vec<_> = runner
            .decode_plan()
            .into_iter()
            .filter(|shape| shape.q == w + 1 && shape.rows == 2)
            .collect();
        assert!(!narrowed.is_empty(), "the plan holds the narrowed width");
        // One shape, so every staged probe and the claim below share its
        // bound.
        let bound = narrowed[0].cache_bound;
        let plan = vec![narrowed[0]];
        let mut target = Plans(Vec::new());
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        // Each staged probe's rows hold the bound less the records' query,
        // so their end is the bound the records claim.
        assert!(
            target
                .0
                .iter()
                .all(|(_, _, cached)| cached.iter().all(|&held| held + (k + 1) == bound)),
            "every staged probe ends at its shape's cache bound: {:?}",
            target.0
        );
        // The timing claim's rows hold the same length less the records'
        // query, so its last read lands on the bound less one.
        let (claim, _) = runner
            .timing_claim(&kv, w, 2, bound, 0)
            .expect("the pool holds the claim");
        assert!(
            claim
                .sequences
                .iter()
                .all(|seq| seq.cached_token_count + (k + 1) == bound),
            "the timing claim's rows end at the cache bound"
        );
    }

    #[test]
    fn an_uneven_step_pads_every_replica_to_the_widest() {
        let artifact = artifact(2, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = runner(&artifact, &kv);
        let plan = runner.decode_plan();
        let mut target = Recorder::default();
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        let mut checked = false;
        assert!(unified_warmup::verify(
            &mut rt,
            &kv,
            &[1, 2],
            32,
            7,
            |rt, batch| {
                let original = batch.clone();
                assert!(
                    runner.prepare(batch, &kv, false).is_none(),
                    "an uneven step needs pad rows"
                );
                let Some((
                    Prepared::Padded {
                        batch: padded,
                        real,
                    },
                    _,
                )) = runner.prepare(batch, &kv, true)
                else {
                    panic!("an uneven step pads");
                };
                assert_eq!(
                    batch.batch_size(),
                    original.batch_size(),
                    "padding leaves the batch alone"
                );
                assert_eq!(
                    batch.kv_steps[0].per_group_dispatch,
                    original.kv_steps[0].per_group_dispatch
                );
                assert_eq!(real, vec![0, 2, 3]);
                assert_eq!(padded.batch_size(), 4);
                assert_eq!(padded.data_parallel_splits.as_slice(), &[0, 2, 4]);
                assert!(padded.sequences[1].is_padding);
                assert_eq!(padded.sequences[1].id, pad_scratch_id(0));
                assert_eq!(
                    padded.spec_draft_tokens.as_ref().unwrap()[1].as_slice(),
                    &[MAGIC_DRAFT_TOKEN_ID; 7]
                );
                assert_eq!(padded.kv_inputs.classes[0].cache_lengths[1], 0);
                let lut = padded.kv_inputs.classes[0].lut_width;
                assert_eq!(padded.kv_inputs.classes[0].lookup_table.len(), 4 * lut);
                for step in &padded.kv_steps {
                    assert_eq!(step.cache_lengths.len(), 2);
                }
                // The padded step replays the key its aligned shape captured.
                let id = runner.replay(rt, &mut target, &padded).expect("replays");
                assert_eq!(target.captured.last(), Some(&(1, id)));
                checked = true;
                true
            }
        ));
        assert!(checked);
    }

    /// A padded per-row step carries its real rows' scores and floors its
    /// pad rows. The padded batch keeps the carrier. Each real row keeps
    /// its own scores at its padded position. Each pad row holds zeros at
    /// the carrier's width — the export's K, not the narrowed plan's k,
    /// which staging asserts against the graph's static score width. Each
    /// pad row also carries MAGIC drafts at that same K, so the graph
    /// flags the row and its scores never rank.
    #[test]
    fn a_padded_per_row_step_carries_its_real_rows_scores() {
        let artifact = artifact(4, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        // An uneven DP4 split 2,1,1,1 over 4 replicas, padded to 2 rows
        // each: 8 rows, 5 real, 3 pad.
        let mut carrier = unified_warmup::null_probe(&kv, &[2, 1, 1, 1], 100, 5, true);
        let score =
            |row: usize, at: usize| f32::from(i16::try_from(row * 10 + at).expect("a small score"));
        let scores: DraftScoreRows = (0..5)
            .map(|row| (0..5).map(|at| score(row, at)).collect())
            .collect();
        let coeffs = smallvec![0.5, 1.0, 2.0, 3.0, 4.0, 5.0];
        carrier
            .set_spec_per_row_verify(scores.clone(), 5, coeffs.clone())
            .expect("the carrier's shape");
        // The ladder narrowed the plan below the carrier's export width 5:
        // the production shape, whose scores stay at the export's K.
        carrier.spec_plan = SpecStepPlan::Verify { k: 3 };
        let (padded, real) = pad_replicas(&carrier, &kv, 2, 1);
        assert_eq!(real, vec![0, 1, 2, 4, 6]);
        let per_row = padded
            .spec_per_row
            .as_ref()
            .expect("the padded step carries the scores carrier");
        assert_eq!(per_row.score_coeffs, coeffs, "the coefficients ride along");
        for (row, &to) in real.iter().enumerate() {
            assert_eq!(
                per_row.draft_scores[to], scores[row],
                "real row {row} keeps its own scores at its padded position"
            );
        }
        let zeros: SmallVec<[f32; 4]> = smallvec![0.0; 5];
        for pad in [3, 5, 7] {
            assert_eq!(
                per_row.draft_scores[pad], zeros,
                "pad row {pad} holds inert zeros at the carrier's width"
            );
        }
        let drafts = padded
            .spec_draft_tokens
            .as_ref()
            .expect("the padded step carries the drafts");
        for pad in [3, 5, 7] {
            assert_eq!(
                drafts[pad].as_slice(),
                &[MAGIC_DRAFT_TOKEN_ID; 5],
                "pad row {pad} carries MAGIC drafts at the carrier's width K"
            );
        }
    }

    /// A carrier whose rows hold more than one score width is refused at
    /// the source: `pad_replicas` reads the width from the first row and
    /// zeros every pad row at it, so a mixed carrier would stage scores
    /// the graph's static width rejects later, at staging, far from the
    /// cause. `set_spec_per_row_verify` already refuses mixed rows; this
    /// pins the pad path against a carrier that reached it anyway.
    #[test]
    #[should_panic(expected = "the score carrier's rows must hold one width")]
    fn a_mixed_score_carrier_fails_at_the_source() {
        let artifact = artifact(4, 8, 4096);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut carrier = unified_warmup::null_probe(&kv, &[2, 1, 1, 1], 100, 5, true);
        // One row at the export's width 5 beside rows at width 3: a carrier no producer
        // assembles, built field-wise because `set_spec_per_row_verify` refuses it.
        carrier.spec_per_row = Some(Box::new(SpecPerRowVerify {
            draft_scores: (0..5)
                .map(|row| smallvec![0.0; if row == 0 { 5 } else { 3 }])
                .collect(),
            score_coeffs: smallvec![0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
        }));
        carrier.spec_plan = SpecStepPlan::Verify { k: 3 };
        let _ = pad_replicas(&carrier, &kv, 2, 1);
    }

    /// The runner over every data- and tensor-parallel layout and every
    /// cache kind but the exported latent tree (which the KV tree's own
    /// matrix covers): plain decode over one MHA cache and over a recurrent
    /// hybrid, and a verify step over a target/draft tree. Each captures
    /// every distinct key once, serves an even step in place, and pads an
    /// uneven one to its widest replica.
    #[test]
    #[allow(clippy::too_many_lines)] // One run per topology, read top to bottom.
    fn every_topology_captures_each_key_once_and_pads_uneven_replicas() {
        let mha = |name: &str, tp: usize| {
            let mut cache = test_support::mha(name, 2);
            cache.leaves[0].bytes_per_page = 2 * 2 * 128 * (8 / tp) * 128 * 2;
            KVCache::Mha(cache)
        };
        let recurrent = KVCache::Recurrent(RecurrentStateCache {
            name: "state".into(),
            regions: vec![StateRegion {
                leaf_id: "state.conv".into(),
                num_layers: 2,
                held_layers: None,
                row_shape: vec![8, 3],
                dtype: "bfloat16".into(),
                scratch: false,
            }],
            leaves: vec![KVPoolLeaf {
                leaf_id: "state.conv".into(),
                group: KVPoolGroup::Recurrent,
                window_size: None,
                bytes_per_page: 2 * 8 * 3 * 2,
                stride_alignment: None,
                request_private: false,
                sparse_offload: false,
            }],
        });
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
            for (kind, caches, width) in [
                ("mha", vec![mha("", tp)], 0),
                ("hybrid", vec![mha("attn", tp), recurrent.clone()], 0),
                ("spec", vec![mha("target", tp), mha("draft", tp)], 3),
            ] {
                let what = format!("{kind} dp{dp} tp{tp}");
                let layout = KVCacheLayout {
                    page_size: 128,
                    caches,
                };
                let bounds = LayoutBounds {
                    n_devices: dp * tp,
                    data_parallel_degree: dp,
                    max_seq_len: 2048,
                    max_batch_size: 4 * dp,
                    prefix_caching: false,
                    image_row_bytes: None,
                    draft_query_len: width,
                };
                let cache = UnifiedKvCache::from_layout(&layout, &bounds, 256 << 20, 148)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut rt = FakeBridge::new();
                cache.allocate(&mut rt).expect("arena");
                let kv = UnifiedKv::new(cache);
                let tree = KvTree::new(
                    &layout,
                    kv.cache().attention().expect("attention"),
                    kv.cache().sm_count(),
                    false,
                )
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                let draft_q = (width > 0).then_some(width);
                let mut runner = CaptureRunner::new(tree, dp, 4, vec![width], draft_q, 2047);
                let plan = runner.decode_plan();
                let keys: HashSet<CaptureKey> =
                    plan.iter().map(|&shape| runner.key(shape)).collect();
                let mut target = Recorder::default();
                runner.warmup(&mut rt, &mut target, &kv, &plan);
                assert_eq!(runner.captured_count(), keys.len(), "{what}");
                assert_eq!(target.captured.len(), keys.len(), "{what}: once per key");

                let even = vec![2; dp];
                let batch = unified_warmup::null_probe(&kv, &even, 100, width, width > 0);
                let prepared = runner.prepare(&batch, &kv, true);
                assert!(matches!(prepared, Some((Prepared::InPlace, _))), "{what}");
                assert!(
                    runner.replay(&mut rt, &mut target, &batch).is_some(),
                    "{what}"
                );
                if dp > 1 {
                    let mut uneven = vec![1; dp];
                    uneven[dp - 1] = 3;
                    let mut batch = unified_warmup::null_probe(&kv, &uneven, 100, width, width > 0);
                    // A decoder that takes 3-axis positions keeps them padded.
                    batch.fill_decoder_position_ids();
                    let Some((
                        Prepared::Padded {
                            batch: padded,
                            real,
                        },
                        _,
                    )) = runner.prepare(&batch, &kv, true)
                    else {
                        panic!("{what}: an uneven step pads");
                    };
                    assert_eq!(padded.batch_size(), 3 * dp, "{what}");
                    assert_eq!(real.len(), dp + 2, "{what}");
                    let tokens = padded.tokens.len();
                    assert_eq!(padded.decoder_position_ids.len(), 3 * tokens, "{what}");
                    let at = |b: &ReadyBatch, axis: usize, row: usize| {
                        let n = b.tokens.len();
                        b.decoder_position_ids[axis * n..]
                            [b.row_offsets[row] as usize..b.row_offsets[row + 1] as usize]
                            .to_vec()
                    };
                    for axis in 0..3 {
                        for (row, &to) in real.iter().enumerate() {
                            assert_eq!(at(&padded, axis, to), at(&batch, axis, row), "{what}");
                        }
                    }
                    assert!(
                        runner.replay(&mut rt, &mut target, &padded).is_some(),
                        "{what}"
                    );
                }
            }
        }
    }

    #[test]
    fn zeroing_a_subtree_reads_each_entry_path() {
        let mut key = MultiAttnKey(
            ["draft", "target.full", "target.sliding"]
                .into_iter()
                .map(|path| {
                    let leaf_key = engine_kv::AttnKey {
                        d64_split: 3,
                        ..engine_kv::AttnKey::default()
                    };
                    (Arc::from(path), leaf_key)
                })
                .collect(),
        );
        zero_d64_splits(&mut key, TARGET_SUBTREE);
        let splits: Vec<u32> = key
            .0
            .iter()
            .map(|(_, leaf_key)| leaf_key.d64_split)
            .collect();
        assert_eq!(splits, [3, 0, 0]);
    }

    #[test]
    fn replay_uses_the_verify_and_draft_splits_at_the_staged_bound() {
        let mut target = test_support::d64_mha("target", 4, 2, Dtype::Bfloat16);
        target.num_draft_tokens = 7;
        let mut draft = test_support::d64_mha("draft", 4, 2, Dtype::Bfloat16);
        draft.num_draft_tokens = 7;
        draft.speculative_method = Some("block_draft".into());
        draft.attention_mask_window = Some(2048);
        let layout = KVCacheLayout {
            page_size: 128,
            caches: vec![KVCache::Mha(target), KVCache::Mha(draft)],
        };
        let bounds = LayoutBounds {
            n_devices: 4,
            data_parallel_degree: 2,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 7,
        };
        let cache = UnifiedKvCache::from_layout(&layout, &bounds, 64 << 20, 148).expect("cache");
        let mut rt = FakeBridge::new();
        cache.allocate(&mut rt).expect("arena");
        let tree =
            KvTree::new(&layout, cache.attention().expect("geometry"), 148, true).expect("tree");
        let kv = UnifiedKv::new(cache);
        let mut runner = CaptureRunner::new(tree, 2, 2, vec![0, 7], Some(7), 768);
        let plan: Vec<_> = runner
            .decode_plan()
            .into_iter()
            .filter(|shape| [512, 768].contains(&shape.cache_bound))
            .collect();
        let mut recorder = Recorder::default();
        runner.warmup(&mut rt, &mut recorder, &kv, &plan);
        for (width, bound, counts, target_code, draft_code) in [
            (0, 512, [1, 1], 2, 2),
            (0, 768, [1, 1], 3, 1),
            (7, 512, [1, 1], 2, 2),
            (7, 768, [1, 1], 1, 1),
            (7, 768, [1, 2], 1, 1),
        ] {
            let q = width + 1;
            let batch = unified_warmup::null_probe(&kv, &counts, bound - q - 7 - 1, width, true);
            let shape = runner.align(&batch).expect("registered shape");
            assert_eq!(
                (shape.cache_bound, shape.q, shape.rows),
                (bound, q, counts[1])
            );
            let key = runner.key(shape);
            let draft_key = key.draft.as_ref().expect("draft width");
            let verify = leaf(&key.verify, "target");
            let draft = leaf(draft_key, "draft");
            assert_eq!(
                (verify.d64_split, draft.d64_split),
                (target_code, draft_code)
            );
            assert_eq!(
                (
                    leaf(&key.verify, "draft").d64_split,
                    leaf(draft_key, "target").d64_split
                ),
                (0, 0)
            );
            assert_eq!((verify.num_partitions, draft.num_partitions), (1, 1));
            assert_eq!(draft.max_prompt_length, 7);
            let id = runner.entries[&key].id;
            let (prepared, records) = runner.prepare(&batch, &kv, true).expect("prepare");
            assert_eq!(recorder.records[&id], records);
            assert_eq!(records.max_lengths.map(|n| n as usize), [q, bound]);
            let ordinary = &records.dispatch[1];
            assert_eq!(ordinary[1], i64::from(records.max_lengths[0]));
            assert_eq!(ordinary[3], i64::from(records.max_lengths[1]));
            let replay = match &prepared {
                Prepared::InPlace => &batch,
                Prepared::Padded { batch, .. } => batch.as_ref(),
            };
            assert_eq!(runner.replay(&mut rt, &mut recorder, replay), Some(id));
            assert_eq!(recorder.captured.last(), Some(&(1, id)));
        }
    }

    /// Without a separate draft cache both forwards read the target leaves,
    /// so each key keeps the split its own width resolves.
    #[test]
    fn a_shared_target_cache_keys_both_widths_splits() {
        let mut target = test_support::d64_mha("target", 4, 2, Dtype::Bfloat16);
        target.num_draft_tokens = 7;
        let layout = KVCacheLayout {
            page_size: 128,
            caches: vec![KVCache::Mha(target)],
        };
        let bounds = LayoutBounds {
            n_devices: 4,
            data_parallel_degree: 2,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 7,
        };
        let cache = UnifiedKvCache::from_layout(&layout, &bounds, 64 << 20, 148).expect("cache");
        let mut rt = FakeBridge::new();
        cache.allocate(&mut rt).expect("arena");
        let tree =
            KvTree::new(&layout, cache.attention().expect("geometry"), 148, true).expect("tree");
        let runner = CaptureRunner::new(tree, 2, 2, vec![0, 7], Some(7), 768);
        for (bound, verify_code, draft_code) in [(512, 2, 2), (768, 3, 1)] {
            let key = runner.key(CaptureShape {
                rows: 1,
                q: 1,
                cache_bound: bound,
            });
            assert_eq!(leaf(&key.verify, "target").d64_split, verify_code);
            let draft_key = key.draft.as_ref().expect("draft width");
            assert_eq!(leaf(draft_key, "target").d64_split, draft_code);
        }
    }

    fn leaf<'a>(key: &'a MultiAttnKey, path: &str) -> &'a engine_kv::AttnKey {
        &key.0
            .iter()
            .find(|(p, _)| p.as_ref() == path)
            .expect(path)
            .1
    }

    #[test]
    fn capture_ids_follow_the_width_used_by_each_subtree() {
        let spec: engine_core::pipeline_artifact::EngineSpeculativeConfig =
            serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../../max/tests/tests/pipelines/testdata/partial_block_speculative.json"
            )))
            .expect("exported speculative section");
        let mut artifact = artifact(1, 25, 65_536);
        let mut caches = Vec::new();
        for (name, mask) in [
            ("target.full", None),
            ("target.sliding", Some(2048)),
            ("draft", Some(2048)),
        ] {
            let mut leaf = test_support::d64_mha(name, 16, 8, Dtype::Bfloat16);
            leaf.attention_mask_window = mask;
            leaf.num_draft_tokens = spec.num_speculative_tokens;
            caches.push(KVCache::Mha(leaf));
        }
        artifact.kv_cache.caches = caches;
        artifact.engine_config.speculative = Some(spec.clone());
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let tree = KvTree::new(
            &artifact.kv_cache,
            kv.cache().attention().expect("geometry"),
            148,
            true,
        )
        .expect("tree");
        let mut runner = CaptureRunner::new(
            tree,
            1,
            25,
            spec.verify_widths.clone(),
            Some(spec.draft_query_len),
            65_536,
        );
        for (rows, bounds, distinct) in [(1, [65_536, 65_280], true), (25, [768, 512], false)] {
            let shapes = bounds.map(|cache_bound| CaptureShape {
                rows,
                q: spec.verify_widths[0] + 1,
                cache_bound,
            });
            runner.warmup(&mut rt, &mut Recorder::default(), &kv, &shapes);
            let [a, b] = shapes.map(|shape| runner.entries[&runner.key(shape)].id);
            assert_eq!(a != b, distinct, "rows {rows}, capture IDs {a} and {b}");
        }
    }

    /// Capture reads how a replay gets each host input off the contract:
    /// a host input it records under no mode blocks capture, whatever field
    /// it is.
    #[test]
    fn a_host_input_the_export_records_no_mode_for_blocks_capture() {
        let artifact = artifact(2, 8, 4096);
        let mut capture = artifact.engine_config.capture.clone();
        let mut plan = capture_plan_with(&artifact, false);
        assert_eq!(capture_blocker(&plan, &capture), None);
        let mut bitmask = plan.inputs[0].clone();
        bitmask.kind = engine_batch::Kind::TokenBitmask;
        bitmask.field = engine_batch::Field::PinnedBitmask;
        bitmask.name = "pinned_bitmask".into();
        bitmask.path = "bitmask.pinned_bitmask".into();
        bitmask.device = Device::Cpu;
        bitmask.binding = Binding::HostScalar;
        plan.inputs.push(bitmask);
        assert_eq!(capture_blocker(&plan, &capture), None);
        let key = "token_bitmask.pinned_bitmask";
        let how = capture.host_inputs.remove(key).expect("recorded");
        let why = capture_blocker(&plan, &capture).expect("an unrecorded host input blocks");
        let named = format!("bitmask.pinned_bitmask ({key})");
        assert!(why.contains(&named), "{why}");
        capture.host_inputs.insert(key.into(), how);
        let mut length = plan.inputs[0].clone();
        length.kind = engine_batch::Kind::VisionHostMax;
        length.field = engine_batch::Field::VisionHostMax;
        length.name = "length".into();
        length.path = "kv.target.length".into();
        length.device = Device::Cpu;
        length.binding = Binding::HostScalar;
        plan.inputs.push(length);
        let why = capture_blocker(&plan, &capture).expect("a batch-derived host input blocks");
        assert!(why.contains("kv.target.length"), "{why}");
    }

    /// Where the kernels' key changes between two probes, the plan probes
    /// the last length of the lower key: of the verify key and of the
    /// draft's, which a captured graph holds too.
    #[test]
    fn the_plan_probes_the_last_length_of_each_key_the_kernels_resolve() {
        use engine_core::pipeline_artifact::CacheDispatch;

        let mut artifact = artifact(2, 8, 4096);
        let lengths = |artifact: &PipelineArtifact, resolve: bool| -> HashSet<usize> {
            let engine = &artifact.engine_config;
            let bounds = LayoutBounds {
                n_devices: engine.devices.len(),
                data_parallel_degree: engine.parallel.dp,
                max_seq_len: engine.max_length,
                max_batch_size: engine.total_max_batch_size(),
                prefix_caching: false,
                image_row_bytes: None,
                draft_query_len: 7,
            };
            let mut cache =
                UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20, 148)
                    .expect("layout");
            if resolve {
                cache
                    .set_attn_dispatch_resolver(Arc::new(PastThreeThousand))
                    .expect("the record resolves");
            }
            let mut rt = FakeBridge::new();
            cache.allocate(&mut rt).expect("arena");
            let kv = UnifiedKv::new(cache);
            let plan = runner(artifact, &kv).decode_plan();
            plan.iter().map(|shape| shape.cache_bound).collect()
        };
        let KVCache::Mha(draft) = &mut artifact.kv_cache.caches[2] else {
            panic!("the fixture's draft cache is MHA");
        };
        draft.dispatch = Some(CacheDispatch {
            kind: "mha".into(),
            num_kv_heads: Some(4),
            ..CacheDispatch::default()
        });
        // The fixture verifies 7 drafts (8 query rows) and drafts at 7.
        let own = lengths(&artifact, false);
        let kernels = lengths(&artifact, true);
        assert!(!own.contains(&3000) && !own.contains(&3001), "{own:?}");
        let added: HashSet<usize> = kernels.difference(&own).copied().collect();
        assert_eq!(added, HashSet::from([3000, 3001]));
    }

    /// A per-row export's plan probes and boundaries resolve at the query
    /// its records stage — the export's `K + 1`, not the narrowed width's
    /// `w + 1` — and its key does too, so one shape's key and its records
    /// describe the same launch.
    #[test]
    fn a_per_row_plan_resolves_its_keys_at_the_records_query() {
        use engine_core::pipeline_artifact::CacheDispatch;

        let mut artifact = artifact(2, 8, 4096);
        let KVCache::Mha(draft) = &mut artifact.kv_cache.caches[2] else {
            panic!("the fixture's draft cache is MHA");
        };
        draft.dispatch = Some(CacheDispatch {
            kind: "mha".into(),
            num_kv_heads: Some(4),
            ..CacheDispatch::default()
        });
        let engine = &artifact.engine_config;
        let bounds = LayoutBounds {
            n_devices: engine.devices.len(),
            data_parallel_degree: engine.parallel.dp,
            max_seq_len: engine.max_length,
            max_batch_size: engine.total_max_batch_size(),
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 7,
        };
        let mut cache = UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20, 148)
            .expect("layout");
        cache
            .set_attn_dispatch_resolver(Arc::new(PastThreeThousand))
            .expect("the record resolves");
        let mut rt = FakeBridge::new();
        cache.allocate(&mut rt).expect("arena");
        let kv = UnifiedKv::new(cache);
        // The export's K is 7; the ladder narrows a step to w = 3, so the
        // records stage K + 1 = 8 query rows at the narrowed width's shape.
        let (k, w) = (7_usize, 3_usize);
        let base = runner(&artifact, &kv);
        let runner = CaptureRunner::new(
            base.tree,
            base.replicas,
            base.max_rows,
            vec![w, k],
            base.draft_q,
            base.max_cache_length,
        )
        .with_per_row_query(Some(k + 1));
        let plan = runner.decode_plan();
        let bounds: HashSet<usize> = (plan.iter()).map(|shape| shape.cache_bound).collect();
        // The kernels' key changes at cache 3,000 for the records' query 8,
        // not at the width's 3,004.
        assert!(
            bounds.contains(&3000) && bounds.contains(&3001),
            "{bounds:?}"
        );
        assert!(
            !bounds.contains(&3004) && !bounds.contains(&3005),
            "{bounds:?}"
        );
        // At cache bound 3,001 the records' query and the width's resolve
        // differently, so this shape tells the two rules apart.
        let narrowed = plan
            .iter()
            .find(|shape| shape.q == w + 1 && shape.cache_bound == 3001)
            .expect("the plan holds the narrowed width at the split");
        let chars = runner.record_characteristics(*narrowed);
        assert_eq!(chars.max_prompt_length, k + 1);
        let at_records = runner.tree.resolve_attn_key(chars);
        let at_width = runner.tree.resolve_attn_key(BatchCharacteristics {
            max_prompt_length: narrowed.q,
            ..chars
        });
        assert_ne!(
            at_records, at_width,
            "the chosen shape must tell the records' query from the width's"
        );
        assert_eq!(
            runner.key(*narrowed).verify,
            at_records,
            "the key resolves at the records' query bound"
        );
    }
}
