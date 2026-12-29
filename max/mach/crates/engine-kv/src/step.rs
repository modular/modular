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
//! Conversions between the pool's mirror types and the `engine-core` types,
//! and the per-step input builder.
//!
//! The pool never imports `engine-core`; this module is where the two sets
//! meet. `build_step` stamps every row on the recurrent rung machine, asks the
//! pool for the LUTs, row tables and ops, and adds the per-group attention
//! dispatch records.

use engine_core::{
    BatchRow, DispatchRecord, KvDemand, KvDemandQuery, KvLeafStats, KvLoad, KvLoadItem, KvOp,
    KvRefusal, KvStats, KvStepInputs, RequestId, StepPhase, kv_manager::DispatchFields,
    mixed_step_split,
};
use smallvec::SmallVec;

use crate::{
    dispatch::{
        AttentionGeometry, PartitionCounts, build_per_group_metadata, staged_num_partitions,
    },
    pool::{
        self, Demand, DemandQuery, Op, ReqId, SpecWidth,
        recurrent::{Phase, Stamp},
        spec::LeafId as PoolLeaf,
    },
};

pub(crate) fn req(id: RequestId) -> ReqId {
    ReqId(id.0)
}

pub(crate) fn leaf(l: engine_core::LeafId) -> PoolLeaf {
    PoolLeaf(l.0)
}

pub(crate) fn core_leaf(l: PoolLeaf) -> engine_core::LeafId {
    engine_core::LeafId(l.0)
}

pub(crate) fn refusal(r: &pool::Refusal) -> KvRefusal {
    match r {
        pool::Refusal::Seats => KvRefusal::Seats,
        pool::Refusal::NoRoom => KvRefusal::NoRoom,
        pool::Refusal::NeverFits => KvRefusal::NeverFits,
        pool::Refusal::Duplicate(id) => KvRefusal::Duplicate(RequestId(id.0)),
        pool::Refusal::BadPrompt => KvRefusal::BadPrompt,
    }
}

pub(crate) fn load(plan: &pool::LoadPlan) -> KvLoad {
    KvLoad {
        id: plan.id.0,
        items: plan
            .items
            .iter()
            .map(|i| KvLoadItem {
                leaf: core_leaf(i.leaf),
                key: i.key,
                page_index: i.page_index,
                dst: i.dst.0,
            })
            .collect(),
    }
}

pub(crate) fn demand(d: &Demand) -> KvDemand {
    KvDemand {
        pages: d.pages.clone(),
    }
}

pub(crate) fn pool_demand(ds: &[KvDemand]) -> Demand {
    let mut out = Demand::default();
    for d in ds {
        for (i, n) in d.pages.iter().enumerate() {
            out.add(PoolLeaf(u16::try_from(i).expect("leaf index")), *n);
        }
    }
    out
}

pub(crate) fn query(q: &KvDemandQuery) -> DemandQuery {
    match *q {
        KvDemandQuery::Admit {
            through,
            hit_pages,
            reserve,
        } => DemandQuery::Admit {
            through,
            hit_pages,
            reserve,
        },
        KvDemandQuery::Grow { id, through, min_q } => DemandQuery::Grow {
            id: req(id),
            through,
            min_q,
        },
        KvDemandQuery::Decode {
            id,
            cache_len,
            spec,
        } => DemandQuery::Decode {
            id: req(id),
            cache_len,
            spec: spec.map(|s| SpecWidth {
                k: s.k,
                overlap: s.overlap,
                reach: s.reach,
            }),
        },
    }
}

pub(crate) fn op(o: Op) -> KvOp {
    match o {
        Op::Zero { leaf, id } => KvOp::Zero {
            leaf: core_leaf(leaf),
            page: id.0,
        },
        Op::Copy { leaf, src, dst, .. } => KvOp::Copy {
            leaf: core_leaf(leaf),
            src: src.0,
            dst: dst.0,
        },
        Op::PeerCopy {
            leaf,
            src_replica,
            src,
            dst,
        } => KvOp::PeerCopy {
            leaf: core_leaf(leaf),
            src_replica,
            src: src.0,
            dst: dst.0,
        },
    }
}

pub(crate) fn stamp(row: &BatchRow, forward: u64) -> Stamp {
    debug_assert!(
        row.discarded_tail <= row.query_len,
        "a row cannot discard more tokens than it queries"
    );
    Stamp {
        id: req(row.id),
        forward,
        start_tokens: row.cache_len,
        end_tokens: (row.cache_len + row.query_len).saturating_sub(row.discarded_tail),
        phase: match row.phase {
            StepPhase::Prefill => Phase::Prefill,
            StepPhase::Decode => Phase::Decode,
        },
        speculative: row.speculative,
    }
}

/// One attention dispatch record per KV group, in group order, for a batch
/// of `batch_size` rows with the given `[q_max, max_cache_valid_len]`, before
/// [`leaf_records`] maps them to the leaves that stage them.
///
/// Every group of one batch shares the batch's absolute lengths:
/// `cache_lengths` stays one value per row for all leaves (3.11), so the
/// split-K fan-out is sized from them for windowed and full leaves alike.
/// `decode` is the mixed-step split's decode view, `None` when the step's
/// record does not split.
fn group_records(
    attention: &AttentionGeometry,
    batch_size: usize,
    max_lengths: [u32; 2],
    decode: Option<(usize, u32, u32)>,
) -> SmallVec<[DispatchFields; 2]> {
    let dims: Vec<(u32, u32)> = vec![(max_lengths[0], max_lengths[1]); attention.groups.len()];
    build_per_group_metadata(attention, batch_size, &dims, decode)
}

/// `records`' per-group records as one per paged leaf of `plan`.
fn leaf_records(plan: &pool::Plan, records: &[DispatchFields]) -> SmallVec<[DispatchRecord; 8]> {
    plan.leaves
        .iter()
        .filter_map(|l| match l.class.binding() {
            pool::spec::LeafBinding::Paged { group_index, .. } => Some(DispatchRecord {
                leaf: core_leaf(l.id),
                fields: records[group_index as usize].clone(),
            }),
            pool::spec::LeafBinding::RecurrentRows { .. } | pool::spec::LeafBinding::Unbound => {
                None
            }
        })
        .collect()
}

/// The draft width the export declares; `None` when it declares no drafts.
#[must_use]
pub(crate) fn draft_width(attention: Option<&AttentionGeometry>) -> Option<u32> {
    attention
        .and_then(|attention| attention.drafts)
        .map(|drafts| drafts.num_draft_tokens)
}

/// The `[q_max, max_cache_valid_len]` of `len` rows read through `dims`,
/// with `reach_fed` — the drafts' reach plus the fed margin — added to
/// the valid length.
#[must_use]
pub(crate) fn row_max_lengths(
    len: usize,
    dims: impl Fn(usize) -> (u32, u32),
    reach_fed: u32,
) -> [u32; 2] {
    let (q_max, mut valid_max) = mixed_step_split::max_lengths((0..len).map(&dims));
    // MAX's `cache_valid_length_for_context` counts the drafts a
    // speculative step writes past what it verifies. A fed row's device
    // length runs ahead of the host's by what the step in flight commits.
    valid_max += reach_fed;
    [q_max, valid_max]
}

/// The row records of `len` rows, read through `dims`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn row_records(
    len: usize,
    dims: impl Fn(usize) -> (u32, u32),
    decode_width: u32,
    plan: &pool::Plan,
    attention: Option<&AttentionGeometry>,
    mixed_step_split_enabled: bool,
    fed_margin: u32,
) -> RowRecords {
    let drafts = attention.and_then(|attention| attention.drafts);
    let width = draft_width(attention);
    let reach = width.unwrap_or(0);
    let reach_fed = reach + fed_margin;
    let [q_max, valid_max] = row_max_lengths(len, &dims, reach_fed);
    let mixed_step_split = if mixed_step_split_enabled {
        // MAX sizes the record by the export's `drafts`, whatever the
        // step verifies.
        let k = width.unwrap_or(decode_width.saturating_sub(1));
        mixed_step_split::rows_split_record(
            (0..len).map(|row| {
                let (query_len, cache_len) = dims(row);
                (query_len as usize, (cache_len + reach) as usize)
            }),
            mixed_step_split::mixed_step_decode_width(k as usize),
        )
    } else {
        [0; mixed_step_split::MIXED_STEP_SPLIT_SIZE]
    };
    let mixed_step_split = mixed_step_split::widened_split_record(mixed_step_split, fed_margin);
    let (per_group_dispatch, partitions) = attention.map_or_else(
        || (SmallVec::new(), PartitionCounts::default()),
        |attention| {
            let decode = mixed_step_split::decode_view_triple(&mixed_step_split, len, |row| {
                let (query_len, cache_len) = dims(row);
                (query_len as usize, (cache_len + reach_fed) as usize)
            })
            .map(|(count, q_max, valid_max)| {
                let to_u32 = |v: usize| u32::try_from(v).expect("u32 rows stay u32");
                (count, to_u32(q_max), to_u32(valid_max))
            });
            let groups = group_records(attention, len, [q_max, valid_max], decode);
            // Read the fan-out back off the records rather than deriving it
            // twice, so a graph keyed by these counts stages the counts it was
            // keyed by.
            let partitions = attention
                .groups
                .iter()
                .zip(&groups)
                .map(|(group, record)| staged_num_partitions(record, &group.dispatch_metadata))
                .collect();
            (leaf_records(plan, &groups), partitions)
        },
    );
    let per_group_draft_dispatch = match (attention, drafts) {
        (Some(attention), Some(drafts)) if drafts.draft_query_len > 0 => leaf_records(
            plan,
            &group_records(attention, len, [drafts.draft_query_len, valid_max], None),
        ),
        _ => SmallVec::new(),
    };
    RowRecords {
        max_lengths: [q_max, valid_max],
        mixed_step_split,
        per_group_dispatch,
        per_group_draft_dispatch,
        partitions,
    }
}

/// The records a step stages for its rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowRecords {
    /// `[q_max, max_cache_valid_len]` over the rows, drafts' reach included.
    pub max_lengths: [u32; 2],
    /// The mixed-step split record: zeros when the process switch is off.
    pub mixed_step_split: engine_core::mixed_step_split::MixedStepSplitRecord,
    /// One attention dispatch record per paged leaf, sized from the
    /// rows' lengths and the split's decode view.
    pub per_group_dispatch: SmallVec<[DispatchRecord; 8]>,
    /// One dispatch record per paged leaf for the step's draft forward, sized
    /// from the draft width; empty when the step drafts nothing.
    pub per_group_draft_dispatch: SmallVec<[DispatchRecord; 8]>,
    /// The split-K fan-out each group's records carry, in group order: what a
    /// captured graph bakes into its launch geometry.
    pub partitions: PartitionCounts,
}

/// `KvStepInputs` for the rows of one replica. The step's page ops stay with
/// the cache ([`crate::UnifiedKvCache::apply_pending_ops`]).
pub(crate) fn step_inputs(
    meta: pool::metadata::StepMetadata,
    records: RowRecords,
    plan: &pool::Plan,
) -> KvStepInputs {
    // Every row id a table hands the graph must index its leaf's pool view
    // (`[blocks * layers, ...]`): the graph does no bounds check, so a larger
    // id would read or write past the leaf's region. Padded rows are the
    // leaf's null page, which always passes.
    for table in &meta.rows {
        if let Some(leaf) = plan.leaves.iter().find(|l| l.id == table.leaf) {
            let pool_rows = plan.block_count(leaf.id) * u64::from(table.layers);
            debug_assert!(
                table.rows.iter().all(|&id| u64::from(id) < pool_rows),
                "{}: a row id past the leaf's {pool_rows} pool rows",
                leaf.name,
            );
        }
    }
    KvStepInputs {
        cache_lengths: meta.cache_lengths.into_iter().collect(),
        max_lengths: records.max_lengths,
        mixed_step_split: records.mixed_step_split,
        lut_width: meta.lut_width,
        luts: meta
            .luts
            .into_iter()
            .map(|l| engine_core::LeafLut {
                leaf: core_leaf(l.leaf),
                rows: l.rows,
            })
            .collect(),
        rows: meta
            .rows
            .into_iter()
            .map(|r| engine_core::LeafRows {
                leaf: core_leaf(r.leaf),
                layers: r.layers,
                rows: r.rows,
            })
            .collect(),
        sparse: meta.sparse.map(|s| engine_core::SparseLuts {
            host: s.host,
            hot: s.hot,
            host_width: s.host_width,
            hot_width: s.hot_width,
        }),
        checkpoint_slots: plan.checkpoint_slots() as usize,
        checkpoint_tokens: meta.checkpoint_tokens.into_iter().collect(),
        checkpoint_rows: meta
            .checkpoint_rows
            .into_iter()
            .map(|r| engine_core::LeafRows {
                leaf: core_leaf(r.leaf),
                layers: r.layers,
                rows: r.rows,
            })
            .collect(),
        per_group_dispatch: records.per_group_dispatch,
        per_group_draft_dispatch: records.per_group_draft_dispatch,
        real_rows: meta.real_rows,
    }
}

/// Add one replica's exact-end tail counters to `events`.
fn add_tail_events(events: &mut Vec<(&'static str, u64)>, s: &pool::Stats) {
    let tails = [
        ("tails_published", s.tails_published),
        ("tails_replaced", s.tails_replaced),
        ("tail_hits", s.tail_hits),
        ("tail_hit_tokens", s.tail_hit_tokens),
        (
            "compaction_moved_small_blocks",
            s.compaction_moved_small_blocks,
        ),
        (
            "compaction_moved_huge_blocks",
            s.compaction_moved_huge_blocks,
        ),
        (
            "compaction_switched_small_blocks",
            s.compaction_switched_small_blocks,
        ),
        (
            "compaction_abandoned_small_blocks",
            s.compaction_abandoned_small_blocks,
        ),
        (
            "compaction_released_small_blocks",
            s.compaction_released_small_blocks,
        ),
        (
            "compaction_emptied_huge_blocks",
            s.compaction_emptied_huge_blocks,
        ),
        ("compaction_scans", s.compaction_scans),
        (
            "compaction_dropped_held_pages",
            s.compaction_dropped_held_pages,
        ),
        ("hold_eligible_admits", s.hold_eligible_admits),
        (
            "compaction_scans_with_no_candidates",
            s.compaction_scans_with_no_candidates,
        ),
    ];
    let restores = pool::recurrent::RungKind::ALL
        .iter()
        .zip(s.rungs_restored_by_kind)
        .map(|(k, n)| (k.restored_event(), n));
    for (event, n) in tails
        .into_iter()
        .chain(s.tail_outcomes.events())
        .chain(restores)
    {
        match events.iter_mut().find(|(e, _)| *e == event) {
            Some((_, c)) => *c += n,
            None => events.push((event, n)),
        }
    }
}

/// Add one replica's per-leaf usage to the metrics view's.
fn add_leaf_usage(
    out: &mut [KvLeafStats],
    e: &pool::Engine,
    usage: &[pool::accounting::LeafUsage],
) {
    for (i, lu) in usage.iter().enumerate() {
        let l = &mut out[i];
        l.pristine += lu.pristine;
        l.active += lu.active;
        l.evictable += lu.evictable;
        l.huge_pages += lu.huge_pages;
        let reclaimable = lu.evictable_huge_pages;
        l.evictable_huge_blocks += reclaimable;
        l.small_blocks_in_active_huge_blocks +=
            (lu.huge_pages - reclaimable) * u64::from(e.plan().leaves[i].ratio);
    }
}

/// Add one replica's prefix-hit tokens lost, by capping leaf.
fn add_hit_tokens_lost(out: &mut Vec<(engine_core::LeafId, u64)>, s: &pool::accounting::Stats) {
    for (&leaf, &tokens) in &s.prefix_hit_tokens_lost {
        let leaf = core_leaf(leaf);
        match out.iter_mut().find(|(l, _)| *l == leaf) {
            Some((_, n)) => *n += tokens,
            None => out.push((leaf, tokens)),
        }
    }
}

/// One pool's statistics as the metrics view, its leaves named as its plan
/// names them: a pipeline coordinator's, which owns page ids but no device.
/// `pool_bytes` reads 0 when the plan has no byte layout, as an agreed plan
/// ([`pool::Plan::from_agreed`]) has none.
#[must_use]
pub fn engine_stats(engine: &pool::Engine) -> KvStats {
    let plan = engine.plan();
    let names: Vec<&'static str> = plan.leaves.iter().map(|l| l.name).collect();
    let pool_bytes = plan
        .layout
        .as_ref()
        .map_or(0, |l| l.huge_bytes * u64::from(plan.huge_pages));
    stats(std::slice::from_ref(engine), &names, pool_bytes)
}

/// Sum the pool statistics of every replica into the metrics view.
pub(crate) fn stats(engines: &[pool::Engine], names: &[&'static str], pool_bytes: u64) -> KvStats {
    let mut out = KvStats {
        pool_bytes: pool_bytes * engines.len() as u64,
        ..KvStats::default()
    };
    out.leaves = names
        .iter()
        .enumerate()
        .map(|(i, n)| KvLeafStats {
            leaf: engine_core::LeafId(u16::try_from(i).expect("leaf index")),
            name: (*n).to_owned(),
            pristine: 0,
            active: 0,
            evictable: 0,
            huge_pages: 0,
            evictable_huge_blocks: 0,
            small_blocks_in_active_huge_blocks: 0,
        })
        .collect();
    for e in engines {
        let u = e.usage();
        let s = e.stats();
        out.huge_pages += u64::from(e.plan().huge_pages);
        out.pristine += u.pristine;
        out.evictable += u.evictable;
        out.typed += u.typed;
        out.typed_not_full += u.typed_not_full;
        out.seated += e.seated() as u64;
        out.held_pages += e.held_pages();
        out.missing_free_huge_blocks += e.missing_free_huge_blocks();
        add_leaf_usage(&mut out.leaves, e, &u.leaves);
        out.evictions += s.evictions.values().sum::<u64>();
        out.retypes += s.retypes.values().sum::<u64>();
        for (&(leaf, bucket), &count) in &s.evictions {
            let leaf = core_leaf(leaf);
            let bucket = match bucket {
                pool::evict::Bucket::Dead => "dead",
                pool::evict::Bucket::Demoted => "demoted",
                pool::evict::Bucket::Default => "default",
            };
            match out
                .evictions_by
                .iter_mut()
                .find(|e| e.leaf == leaf && e.bucket == bucket)
            {
                Some(e) => e.count += count,
                None => out.evictions_by.push(engine_core::KvEvictionStat {
                    leaf,
                    bucket,
                    count,
                }),
            }
        }
        for (&(from, to), &count) in &s.retypes {
            let (from, to) = (from.map(core_leaf), core_leaf(to));
            match out
                .retypes_by
                .iter_mut()
                .find(|r| r.from == from && r.to == to)
            {
                Some(r) => r.count += count,
                None => out
                    .retypes_by
                    .push(engine_core::KvRetypeStat { from, to, count }),
            }
        }
        out.tier_load_failures += s.load_failures;
        out.tier_loads_short += s.loads_short;
        out.tier_landed_pages_dropped += s.landed_pages_dropped;
        out.peer_writeback_blocks += s.peer_writeback_blocks;
        out.peer_writeback_blocks_evicted += s.peer_writeback_blocks_evicted;
        out.peer_writeback_blocks_dropped += s.peer_writeback_blocks_dropped;
        out.dead_sweep_pages += s.dead_sweep_pages;
        out.prefix_hit_tokens_local += s.prefix_hit_tokens_local;
        out.prefix_hit_tokens_peer += s.prefix_hit_tokens_peer;
        out.prefix_hit_tokens_tier += s.prefix_hit_tokens_tier;
        add_hit_tokens_lost(&mut out.prefix_hit_tokens_lost, s);
        out.rungs_published += s.rungs_published;
        out.rungs_in_forward += s.rungs_in_forward;
        out.rungs_in_forward_skipped += s.rungs_in_forward_skipped;
        out.in_forward_cut_fallbacks += s.in_forward_cut_fallbacks;
        out.rungs_restored += s.rungs_restored;
        out.rungs_evicted += s.rungs_evicted;
        out.images_evicted += s.images_evicted;
        out.checkpoint_holds += s.checkpoint_holds;
        out.checkpoint_holds_given_way += s.checkpoint_holds_given_way;
        out.checkpoint_hold_hits += s.checkpoint_hold_hits;
        add_tail_events(&mut out.tail_events, s);
        out.preempts += s.preempts;
        out.admits += s.admits;
        out.refusals += s.refusals;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        out.fragmentation = if out.typed == 0 {
            0.0
        } else {
            out.typed_not_full as f64 / out.typed as f64
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dispatch::Drafts, pool::testing::TestSpec};

    #[test]
    fn checkpoint_holds_leave_leaf_and_pool_eviction_gauges_consistent() {
        let spec = TestSpec::new().full("kv", 1).window("w", 32, 1);
        let mut s = pool::testing::Sim::new(&spec, 60);
        let id = pool::ReqId(1);
        s.admit(id, &[5; 128], &[], 128).unwrap();
        s.prefill(id, 128).unwrap();
        for _ in 0..40 {
            s.decode(id, 1).unwrap();
        }
        let stats = engine_stats(&s.eng);
        assert_eq!(stats.held_pages, 2);
        let by_leaf: u64 = stats.leaves.iter().map(|l| l.evictable_huge_blocks).sum();
        assert_eq!(stats.evictable, by_leaf);
        let window = &stats.leaves[1];
        s.eng.drop_all_holds();
        let after = engine_stats(&s.eng);
        assert_eq!(
            window.small_blocks_in_active_huge_blocks,
            after.leaves[1].small_blocks_in_active_huge_blocks
        );
    }

    /// The switch is the caller's value: off stages zeros for a mixed batch,
    /// on stages the record the rows give.
    #[test]
    fn the_switch_decides_the_record_of_a_mixed_batch() {
        let rows = [
            BatchRow {
                id: RequestId(1),
                cache_len: 40,
                query_len: 16,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            },
            BatchRow {
                id: RequestId(2),
                cache_len: 40,
                query_len: 1,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            },
            BatchRow {
                id: RequestId(3),
                cache_len: 40,
                query_len: 1,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            },
        ];
        let want = mixed_step_split::rows_split_record(
            rows.iter()
                .map(|r| (r.query_len as usize, r.cache_len as usize)),
            mixed_step_split::mixed_step_decode_width(0),
        );
        assert_ne!(want, [0; mixed_step_split::MIXED_STEP_SPLIT_SIZE]);
        let dims = |row: usize| (rows[row].query_len, rows[row].cache_len);
        let plan = TestSpec::new().full("kv", 1).plan(16);
        assert_eq!(
            row_records(rows.len(), dims, 1, &plan, None, true, 0).mixed_step_split,
            want
        );
        assert_eq!(
            row_records(rows.len(), dims, 1, &plan, None, false, 0).mixed_step_split,
            [0; mixed_step_split::MIXED_STEP_SPLIT_SIZE]
        );
    }
    /// A speculative step's decode view reaches past the rows' cache
    /// lengths by the drafts the step writes, so the decode view's
    /// dispatch record carries the same reach as the whole-batch record.
    #[test]
    fn step_inputs_decode_view_reach_includes_the_drafts() {
        // The MLA group alone, as the records below build one group.
        let mut attention = crate::dispatch::glm_latent_attention();
        attention.drafts = Some(Drafts {
            num_draft_tokens: 3,
            draft_query_len: 0,
        });
        // The query width and the drafts both move the decode view past
        // the test resolver's 2,000-token step, so dropping either changes
        // the fan-out.
        let rows = [
            BatchRow {
                id: RequestId(1),
                cache_len: 96,
                query_len: 604,
                phase: StepPhase::Prefill,
                speculative: false,
                discarded_tail: 0,
            },
            BatchRow {
                id: RequestId(2),
                cache_len: 1995,
                query_len: 1,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            },
            BatchRow {
                id: RequestId(3),
                cache_len: 1996,
                query_len: 1,
                phase: StepPhase::Decode,
                speculative: false,
                discarded_tail: 0,
            },
        ];
        let reach = 3;
        let dims = |row: usize| (rows[row].query_len, rows[row].cache_len);
        let plan = TestSpec::new().full("kv", 1).plan(16);
        let engine = pool::Engine::new(plan.clone(), pool::EngineConfig::default());
        let meta = engine.step_metadata(
            0,
            &rows
                .iter()
                .map(|r| (req(r.id), r.cache_len))
                .collect::<Vec<_>>(),
            rows.len(),
        );
        let records = row_records(rows.len(), dims, 1, &plan, Some(&attention), true, 0);
        let inputs = step_inputs(meta, records, &plan);
        let decode = inputs
            .per_group_dispatch
            .first()
            .expect("a paged leaf record");
        // The decode view's cache length is the decode rows' reach past
        // their cache lengths and query widths, not the bare lengths.
        let (dq_max, dvalid_max) = rows[1..].iter().fold((0, 0), |(q, v), r| {
            (q.max(r.query_len), v.max(r.cache_len + r.query_len + reach))
        });
        let view_alone =
            crate::dispatch::build_per_group_metadata(&attention, 2, &[(dq_max, dvalid_max)], None);
        assert_eq!(decode.fields[4], view_alone[0][1]);
        assert_eq!(decode.fields[5], view_alone[0][2]);
        // The reach moves the decode fan-out: without it the decode view
        // stays under the resolver's step.
        let (dq_bare, dvalid_bare) = rows[1..]
            .iter()
            .fold((0, 0), |(q, v), r| (q.max(r.query_len), v.max(r.cache_len)));
        let bare = crate::dispatch::build_per_group_metadata(
            &attention,
            2,
            &[(dq_bare, dvalid_bare)],
            None,
        );
        assert_ne!(decode.fields[5], bare[0][2]);
        // Without the query width the decode view stays under the step.
        let no_query = crate::dispatch::build_per_group_metadata(
            &attention,
            2,
            &[(dq_max, dvalid_bare + reach)],
            None,
        );
        assert_ne!(decode.fields[5], no_query[0][2]);
    }

    /// A fed step's bounds reach past the host's lengths by the margin, and a
    /// zero margin leaves them as they were.
    #[test]
    fn row_records_fed_margin_widens_the_length_bounds() {
        use crate::pool::testing::TestSpec;

        let plan = TestSpec::new().full("kv", 1).plan(16);
        let built = |margin| row_records(1, |_| (1, 40), 1, &plan, None, true, margin);
        assert_eq!(built(0).max_lengths, [1, 41]);
        assert_eq!(built(4).max_lengths, [1, 45]);
    }
}
