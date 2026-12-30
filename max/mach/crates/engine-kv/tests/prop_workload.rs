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
//! Property: random workloads over the pool. Admits with shared
//! prefixes and media, grows, commits, window reclaim, overlapping stamp and
//! retire, preempt, release with leases dropped late, tier loads and
//! saves completing, failing and timing out, breaker flips and resets, over
//! random specs from section 6's leaf shapes and small tight pools.
//! `check_invariants` runs after every operation, and the oracles of
//! `Sim::check` (content tags, reference-model hit depths, arena bound) too.
//!
//! Needs only the `pool` module: `cargo test -p engine-kv --no-default-features
//! --test it -- prop_`. Case count: `PROPTEST_CASES` (default 256).
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;

use engine_kv::pool::{
    Engine, EngineConfig, RungSaves,
    metadata::LutReuse,
    request::{GrowError, Release},
    spec::{LeafKind, ReqId},
    testing::{Sim, TestSpec, family_prompt, min_huge_pages, spec_zoo},
};
use page_hash::MediaHashSpan;
use proptest::{prelude::*, test_runner::FileFailurePersistence};

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}

#[derive(Debug, Clone)]
enum Act {
    Admit {
        slot: u8,
        family: u8,
        shared: u8,
        pages: u8,
        extra: u8,
        media: bool,
    },
    Step {
        slot: u8,
        chunk: u8,
    },
    Retire {
        slot: u8,
    },
    Release {
        slot: u8,
        finish: bool,
    },
    Preempt {
        slot: u8,
    },
    /// Preempt with the forwards still in flight (overlap): nothing of the
    /// unretired forward may be published or leak.
    PreemptInFlight {
        slot: u8,
    },
    /// An export lease over a running request's pages.
    Pin {
        slot: u8,
    },
    DropLease {
        idx: u8,
    },
    Saves {
        ok: bool,
    },
    Loads {
        ok: bool,
    },
    Tick {
        n: u8,
    },
    Reset,
    Breaker,
    EvictSaves,
    ToggleSpec {
        slot: u8,
    },
}

fn act() -> impl Strategy<Value = Act> {
    prop_oneof![
        6 => (0u8..6, 0u8..3, 0u8..5, 1u8..8, 0u8..16, any::<bool>())
            .prop_map(|(slot, family, shared, pages, extra, media)| Act::Admit { slot, family, shared, pages, extra, media }),
        14 => (0u8..6, 1u8..5).prop_map(|(slot, chunk)| Act::Step { slot, chunk }),
        6 => (0u8..6).prop_map(|slot| Act::Retire { slot }),
        3 => (0u8..6, any::<bool>()).prop_map(|(slot, finish)| Act::Release { slot, finish }),
        2 => (0u8..6).prop_map(|slot| Act::Preempt { slot }),
        2 => (0u8..6).prop_map(|slot| Act::PreemptInFlight { slot }),
        2 => (0u8..6).prop_map(|slot| Act::Pin { slot }),
        4 => (0u8..8).prop_map(|idx| Act::DropLease { idx }),
        2 => any::<bool>().prop_map(|ok| Act::Saves { ok }),
        2 => any::<bool>().prop_map(|ok| Act::Loads { ok }),
        1 => (1u8..8).prop_map(|n| Act::Tick { n }),
        1 => Just(Act::Reset),
        1 => Just(Act::Breaker),
        1 => Just(Act::EvictSaves),
        1 => (0u8..6).prop_map(|slot| Act::ToggleSpec { slot }),
    ]
}

struct Driver {
    sim: Sim,
    slots: BTreeMap<u8, (ReqId, Vec<MediaHashSpan>)>,
    next: u64,
    now: u64,
    breaker: bool,
    page: usize,
    max_seq: usize,
}

impl Driver {
    fn new(spec_idx: usize, extra_m: u64, tier: bool) -> Driver {
        Driver::build(spec_idx, extra_m, tier, false)
    }

    /// `agreed`: the engine is built from the logical plan two stages of `m`
    /// and `m + 3` huge pages agree on (the plan a pipeline coordinator builds
    /// with `Plan::from_agreed`), which has no byte layout.
    fn build(spec_idx: usize, extra_m: u64, tier: bool, agreed: bool) -> Driver {
        let zoo = spec_zoo();
        let (_, ts) = &zoo[spec_idx % zoo.len()];
        Driver::over(ts, extra_m, tier, agreed)
    }

    fn over(ts: &TestSpec, extra_m: u64, tier: bool, agreed: bool) -> Driver {
        let m = min_huge_pages(ts) + extra_m;
        let mut sim = if agreed {
            let plan = ts.plan(m + 3).truncated(m as u32).logical();
            assert!(plan.layout.is_none());
            assert_eq!(u64::from(plan.huge_pages), m);
            Sim::with_engine(Engine::new(
                plan,
                EngineConfig {
                    record_events: true,
                    ..EngineConfig::default()
                },
            ))
        } else {
            Sim::new(ts, m)
        };
        if tier {
            // The property tier holds recurrent state, so a hybrid's rungs
            // save, load and roll back under the same workload.
            sim.attach_tier();
            sim.eng.set_tier_rung_saves(RungSaves::Every);
        }
        let page = sim.eng.plan().page_size as usize;
        let max_seq = sim.eng.plan().max_seq_len as usize;
        Driver {
            sim,
            slots: BTreeMap::new(),
            next: 1,
            now: 0,
            breaker: false,
            page,
            max_seq,
        }
    }

    fn readmit(&mut self, slot: u8, id: ReqId, tokens: &[u32], media: Vec<MediaHashSpan>) {
        let through = (self.page * 2).min(tokens.len()) as u32;
        if self.sim.admit(id, tokens, &media, through).is_ok() {
            self.slots.insert(slot, (id, media));
        } else {
            self.slots.remove(&slot);
        }
    }

    /// A request ran out of pages: retire what is in flight, preempt it, and
    /// resubmit, as the scheduler's recompute path would.
    fn preempt_and_resubmit(&mut self, slot: u8) {
        self.preempt_then_resubmit(slot, true);
    }

    fn preempt_then_resubmit(&mut self, slot: u8, retire_first: bool) {
        let Some((id, media)) = self.slots.get(&slot).cloned() else {
            return;
        };
        if retire_first {
            self.sim.retire_all(id);
        }
        if let Some((_, tokens)) = self.sim.preempt(id) {
            self.slots.remove(&slot);
            let tokens = tokens[..self.sim.eng_prompt_cap(&tokens)].to_vec();
            self.readmit(slot, id, &tokens, media);
        }
    }

    fn apply(&mut self, a: &Act) {
        match *a {
            Act::Admit {
                slot,
                family,
                shared,
                pages,
                extra,
                media,
            } => {
                if self.slots.contains_key(&slot) {
                    return;
                }
                let id = ReqId(self.next);
                self.next += 1;
                let total = (usize::from(pages) * self.page + usize::from(extra))
                    .clamp(1, self.max_seq - 8);
                let tokens = family_prompt(
                    u64::from(family),
                    usize::from(shared) * self.page,
                    id.0,
                    total,
                );
                let media = if media && total > 18 {
                    vec![MediaHashSpan {
                        start: 17,
                        content_key: 5 + i64::from(family),
                    }]
                } else {
                    Vec::new()
                };
                self.readmit(slot, id, &tokens, media);
            }
            Act::Step { slot, chunk } => {
                let Some((id, _)) = self.slots.get(&slot).cloned() else {
                    return;
                };
                if self.sim.in_flight(id) >= 2 {
                    self.sim.retire(id);
                }
                let st = &self.sim.reqs[&id];
                let (stamped, prompt_len) = (st.stamped as usize, st.prompt_len);
                if stamped >= self.max_seq {
                    self.sim.release(id, Release::Finish);
                    self.slots.remove(&slot);
                    return;
                }
                let want = if stamped < prompt_len {
                    (stamped + usize::from(chunk) * self.page).min(prompt_len)
                } else {
                    (stamped + 1 + usize::from(chunk) % 3).min(self.max_seq)
                };
                match self.sim.forward(id, want as u32) {
                    Ok(_) | Err(GrowError::Loading(_) | GrowError::Unknown(_)) => {}
                    Err(GrowError::Oom(_)) => self.preempt_and_resubmit(slot),
                }
            }
            Act::Retire { slot } => {
                if let Some((id, _)) = self.slots.get(&slot) {
                    self.sim.retire(*id);
                }
            }
            Act::Release { slot, finish } => {
                if let Some((id, _)) = self.slots.remove(&slot) {
                    self.sim.release(
                        id,
                        if finish {
                            Release::Finish
                        } else {
                            Release::Cancel
                        },
                    );
                }
            }
            Act::Preempt { slot } => self.preempt_and_resubmit(slot),
            Act::PreemptInFlight { slot } => self.preempt_then_resubmit(slot, false),
            Act::Pin { slot } => {
                if let Some((id, _)) = self.slots.get(&slot)
                    && let Some(l) = self.sim.eng.pin_request(*id)
                {
                    self.sim.leases.push(l);
                }
            }
            Act::DropLease { idx } => {
                let n = self.sim.leases.len();
                if n > 0 {
                    self.sim.drop_lease(usize::from(idx) % n);
                }
            }
            Act::Saves { ok } => self.sim.finish_saves(ok),
            Act::Loads { ok } => self.sim.finish_loads(ok),
            Act::Tick { n } => {
                self.now += u64::from(n) * 10;
                self.sim.eng.tier_tick(self.now);
                self.sim.sync();
            }
            Act::Reset => {
                self.sim.reset();
            }
            Act::Breaker => {
                self.breaker = !self.breaker;
                self.sim.tier.breaker_open = self.breaker;
                if self.sim.tier_attached {
                    self.sim.eng.set_tier(true, !self.breaker);
                }
            }
            Act::EvictSaves => {
                self.sim.eng.stage_eviction_saves(4);
                self.sim.sync();
            }
            Act::ToggleSpec { slot } => {
                if let Some((id, _)) = self.slots.get(&slot)
                    && let Some(r) = self.sim.reqs.get_mut(id)
                {
                    r.spec = !r.spec;
                }
            }
        }
    }

    /// Everything finishes cleanly: nothing leaks.
    fn drain(&mut self) -> Result<(), TestCaseError> {
        for _ in 0..4 {
            self.sim.finish_loads(true);
            self.sim.finish_saves(true);
        }
        let ids: Vec<(u8, ReqId)> = self.slots.iter().map(|(s, (i, _))| (*s, *i)).collect();
        for (slot, id) in ids {
            self.sim.retire_all(id);
            self.sim.release(id, Release::Finish);
            self.slots.remove(&slot);
        }
        self.sim.drop_all_leases();
        for _ in 0..4 {
            self.sim.finish_loads(true);
            self.sim.finish_saves(true);
        }
        self.sim.drop_all_leases();
        self.sim
            .check()
            .map_err(|v| TestCaseError::fail(v.to_string()))?;
        prop_assert_eq!(self.sim.eng.seated(), 0);
        prop_assert_eq!(self.sim.eng.outstanding_leases(), 0);
        let u = self.sim.eng.usage();
        prop_assert_eq!(
            u.leaves.iter().map(|l| l.active).sum::<u64>(),
            0,
            "a page leaked: {:?}",
            u
        );
        prop_assert_eq!(self.sim.eng.tier_in_flight(), (0, 0));
        Ok(())
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_workload.proptest-regressions")))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn random_workloads_keep_every_invariant(
        spec_idx in 0usize..6,
        extra_m in 0u64..6,
        tier in any::<bool>(),
        acts in proptest::collection::vec(act(), 1..90),
    ) {
        let mut d = Driver::new(spec_idx, extra_m, tier);
        for (i, a) in acts.iter().enumerate() {
            d.apply(a);
            d.sim.check().map_err(|v| TestCaseError::fail(format!("after step {i} {a:?}: {v}")))?;
        }
        d.drain()?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_workload.proptest-regressions")))),
        ..ProptestConfig::default()
    })]

    /// The same workloads on an engine built from an agreed (logical-only) plan.
    #[test]
    fn workloads_on_an_agreed_plan_keep_every_invariant(
        spec_idx in 0usize..6,
        extra_m in 0u64..6,
        tier in any::<bool>(),
        acts in proptest::collection::vec(act(), 1..90),
    ) {
        let mut d = Driver::build(spec_idx, extra_m, tier, true);
        for (i, a) in acts.iter().enumerate() {
            d.apply(a);
            d.sim.check().map_err(|v| TestCaseError::fail(format!("after step {i} {a:?}: {v}")))?;
        }
        d.drain()?;
    }
}

/// DeepSeek-V4.1's leaf shapes, which the zoo lacks: a window beside full
/// leaves and the paged compressor-state ring, read through LUT column zero.
fn v41_like() -> TestSpec {
    TestSpec::new()
        .window("swa", 32, 2)
        .full("c4", 1)
        .paged_scratch("ring", 1)
        .full("c1", 1)
        .max_seq_len(160)
}

/// A batch over `ids` the way a scheduler might form it from `seed`: a
/// shuffled subset, sometimes with an id the engine does not hold.
fn batch_of(ids: &[ReqId], seed: u64) -> Vec<(ReqId, u32)> {
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut batch = Vec::new();
    for id in ids {
        if next() % 4 != 0 {
            batch.push((*id, (next() % 512) as u32));
        }
    }
    for i in (1..batch.len()).rev() {
        batch.swap(i, (next() % (i as u64 + 1)) as usize);
    }
    if next() % 5 == 0 {
        let at = (next() % (batch.len() as u64 + 1)) as usize;
        batch.insert(at, (ReqId(u64::MAX), 7));
    }
    batch
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_workload.proptest-regressions")))),
        ..ProptestConfig::default()
    })]

    /// Lookup tables written over an earlier step's equal the ones built
    /// fresh, whatever that step held: rows that joined, left, moved, grew,
    /// lost window pages or turned into padding. Two sets alternate, as under
    /// an overlapped engine, so a set is always two steps stale.
    #[test]
    fn tables_written_over_an_earlier_step_equal_fresh_ones(
        spec_idx in 0usize..7,
        extra_m in 0u64..6,
        tier in any::<bool>(),
        acts in proptest::collection::vec(act(), 1..90),
        batches in proptest::collection::vec((any::<u64>(), 0usize..3), 90),
    ) {
        let zoo = spec_zoo();
        let ts = zoo.get(spec_idx).map_or_else(v41_like, |(_, ts)| ts.clone());
        let mut d = Driver::over(&ts, extra_m, tier, false);
        let mut sets = [LutReuse::default(), LutReuse::default()];
        for (i, a) in acts.iter().enumerate() {
            d.apply(a);
            let ids: Vec<ReqId> = d.slots.values().map(|(id, _)| *id).collect();
            let (seed, pad) = batches[i];
            let batch = batch_of(&ids, seed);
            let pad_to = batch.len() + pad;
            let fresh = d.sim.eng.step_metadata(0, &batch, pad_to);
            let set = &mut sets[i % 2];
            let got = d.sim.eng.step_metadata_reusing(0, &batch, pad_to, set);
            prop_assert_eq!(&got, &fresh, "after step {} {:?}", i, a);
            let width = got.lut_width as usize;
            for lut in &got.luts {
                let (_, extents) = set
                    .extents
                    .iter()
                    .find(|(l, _)| *l == lut.leaf)
                    .expect("every table has its extents");
                let null = d.sim.eng.plan().null_id(lut.leaf).0;
                for (row, &used) in lut.rows.chunks_exact(width).zip(extents) {
                    prop_assert!(row[used as usize..].iter().all(|&v| v == null));
                }
            }
            set.luts = got.luts;
        }
    }
}

#[test]
fn the_zoo_covers_every_leaf_kind() {
    let kinds: Vec<LeafKind> = spec_zoo()
        .iter()
        .flat_map(|(_, ts)| {
            ts.spec()
                .leaves
                .iter()
                .map(|l| l.class.kind())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(kinds.contains(&LeafKind::Full));
    assert!(kinds.iter().any(|k| matches!(k, LeafKind::Window { .. })));
    assert!(kinds.contains(&LeafKind::Recurrent));
    assert!(kinds.contains(&LeafKind::Scratch));
}

/// A prefix-cache reset sweeps the tier copy of an anchor page already evicted
/// locally. Otherwise a held descendant's pages stay published below an
/// ancestor that no longer held its full-leaf page, here or in the tier.
#[test]
fn a_reset_sweeps_what_lay_below_an_anchor_only_the_tier_held() {
    use Act::*;
    let acts = [
        Admit {
            slot: 0,
            family: 0,
            shared: 0,
            pages: 2,
            extra: 0,
            media: false,
        },
        Admit {
            slot: 4,
            family: 2,
            shared: 1,
            pages: 2,
            extra: 0,
            media: false,
        },
        Step { slot: 0, chunk: 2 },
        Admit {
            slot: 1,
            family: 2,
            shared: 1,
            pages: 3,
            extra: 0,
            media: false,
        },
        Retire { slot: 0 },
        Step { slot: 1, chunk: 3 },
        Step { slot: 0, chunk: 1 },
        Step { slot: 4, chunk: 2 },
        Step { slot: 4, chunk: 1 },
        Step { slot: 1, chunk: 1 },
        DropLease { idx: 2 },
        Saves { ok: true },
        Admit {
            slot: 1,
            family: 0,
            shared: 0,
            pages: 1,
            extra: 0,
            media: false,
        },
        Reset,
    ];
    let mut d = Driver::build(3, 5, true, true);
    for (i, a) in acts.iter().enumerate() {
        d.apply(a);
        if let Err(v) = d.sim.check() {
            panic!("after step {i} {a:?}: {v}");
        }
    }
    d.drain().expect("drains");
}

/// A load that hit the cordon deadline keeps its landing pages out of reuse
/// while the transfer could still write them (drain-before-free).
/// A late completion must not overwrite another request's page.
#[test]
fn a_timed_out_load_does_not_let_late_data_land_in_a_reused_page() {
    use Act::*;
    let acts = [
        Admit {
            slot: 2,
            family: 0,
            shared: 0,
            pages: 1,
            extra: 1,
            media: false,
        },
        Admit {
            slot: 5,
            family: 0,
            shared: 1,
            pages: 2,
            extra: 0,
            media: false,
        },
        Preempt { slot: 2 },
        Step { slot: 5, chunk: 2 },
        Admit {
            slot: 1,
            family: 0,
            shared: 0,
            pages: 2,
            extra: 1,
            media: false,
        },
        Step { slot: 1, chunk: 3 },
        Step { slot: 5, chunk: 1 },
        Reset,
        Admit {
            slot: 0,
            family: 0,
            shared: 0,
            pages: 1,
            extra: 0,
            media: false,
        },
        Saves { ok: true },
        DropLease { idx: 0 },
        DropLease { idx: 0 },
        DropLease { idx: 0 },
        Admit {
            slot: 0,
            family: 0,
            shared: 1,
            pages: 1,
            extra: 0,
            media: false,
        },
        Admit {
            slot: 4,
            family: 0,
            shared: 1,
            pages: 3,
            extra: 0,
            media: false,
        },
        Tick { n: 3 },
        Step { slot: 4, chunk: 3 },
    ];
    let mut d = Driver::new(1, 0, true);
    for (i, a) in acts.iter().enumerate() {
        d.apply(a);
        d.sim
            .check()
            .unwrap_or_else(|v| panic!("after step {i} {a:?}: {v}"));
    }
    d.drain().unwrap();
}
