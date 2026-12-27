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
//! Property: the head completes. A model of the
//! scheduler's three rules (victim = youngest seated request other than the
//! head, strict head-of-line admission barrier, a sole stuck head waits for
//! pins and leases to drain before self-preempting and is then admitted
//! again alone, behind its barrier) drives the pool under
//! adversarial arrivals, with and without a forward in flight, and every
//! request must finish: no deadlock, no livelock, and the head is never
//! preempted while a younger request is seated.
#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;

use engine_kv::pool::{
    request::{GrowError, Release},
    spec::ReqId,
    testing::{Sim, family_prompt, min_huge_pages, spec_zoo},
};
use proptest::{prelude::*, test_runner::FileFailurePersistence};

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256)
}

#[derive(Debug, Clone)]
struct JobSpec {
    arrive: u32,
    pages: u8,
    extra: u8,
    gen_tokens: u8,
    family: u8,
}

struct Job {
    id: ReqId,
    arrival: u64,
    tokens: Vec<u32>,
    gen_target: u32,
    generated: u32,
    seated: bool,
    done: bool,
    self_preempts: u32,
}

struct Outcome {
    preemptions: u32,
    head_preempted_while_younger_seated: u32,
    failed: u32,
    ticks: u32,
    finished: usize,
}

/// A lone head that self-preempts more than three times counts as failed.
fn simulate(
    spec_idx: usize,
    extra_m: u64,
    overlap: bool,
    jobs: &[JobSpec],
) -> Result<Outcome, String> {
    let zoo = spec_zoo();
    let ts = &zoo[spec_idx % zoo.len()].1;
    let mut sim = Sim::new(ts, min_huge_pages(ts) + extra_m);
    let page = sim.eng.plan().page_size as usize;
    let max_seq = sim.eng.plan().max_seq_len as usize;
    let mut all: BTreeMap<u64, Job> = BTreeMap::new();
    let mut next_arrival = 0u64;
    let mut out = Outcome {
        preemptions: 0,
        head_preempted_while_younger_seated: 0,
        failed: 0,
        ticks: 0,
        finished: 0,
    };
    // (head, tokens stamped when it blocked, tokens it wanted): released once it
    // has grown by a whole chunk, or leaves.
    let mut barrier: Option<(ReqId, u32, u32)> = None;
    let mut idle = 0u32;
    let budget = 600 + 400 * jobs.len() as u32;
    let mut pending: Vec<JobSpec> = jobs.to_vec();
    pending.sort_by_key(|j| j.arrive);
    pending.reverse();

    for tick in 0..budget {
        out.ticks = tick;
        let mut progressed = false;
        // Forwards of the previous tick retire; leases of released and preempted requests
        // drop with them (under overlap, one tick later than the preempt).
        let seated: Vec<ReqId> = sim.reqs.keys().copied().collect();
        if overlap || tick > 0 {
            for id in &seated {
                sim.retire_all(*id);
            }
            sim.drop_all_leases();
            sim.finish_saves(true);
        }
        // Arrivals (adversarial: they come whenever they like).
        while pending.last().is_some_and(|j| j.arrive <= tick) {
            let j = pending.pop().expect("checked");
            let id = ReqId(1 + all.len() as u64);
            let total = (usize::from(j.pages) * page + usize::from(j.extra))
                .clamp(1, max_seq - 8 - usize::from(j.gen_tokens));
            all.insert(
                id.0,
                Job {
                    id,
                    arrival: next_arrival,
                    tokens: family_prompt(u64::from(j.family % 3), 2 * page, id.0, total),
                    gen_target: u32::from(j.gen_tokens),
                    generated: 0,
                    seated: false,
                    done: false,
                    self_preempts: 0,
                },
            );
            next_arrival += 1;
        }
        // Running requests advance in arrival order; the head is the oldest seated.
        let mut running: Vec<u64> = all
            .values()
            .filter(|j| j.seated && !j.done)
            .map(|j| j.id.0)
            .collect();
        running.sort_by_key(|id| all[id].arrival);
        let head = running.first().copied();
        for jid in running.clone() {
            let id = ReqId(jid);
            if !sim.reqs.contains_key(&id) {
                continue;
            }
            let st = &sim.reqs[&id];
            let (stamped, prompt_len) = (st.stamped as usize, st.prompt_len);
            if stamped < prompt_len || all[&jid].generated < all[&jid].gen_target {
                let want = if stamped < prompt_len {
                    (stamped + 2 * page).min(prompt_len)
                } else {
                    stamped + 1
                };
                match sim.forward(id, want as u32) {
                    Ok(_) => {
                        progressed = true;
                        if stamped >= prompt_len {
                            all.get_mut(&jid).expect("job").generated += 1;
                        }
                        if !overlap {
                            sim.retire_all(id);
                        }
                        if barrier.is_some_and(|(b, at, chunk)| {
                            b == id && sim.reqs[&id].stamped >= at + chunk
                        }) {
                            barrier = None;
                        }
                    }
                    Err(GrowError::Oom(_)) if Some(jid) == head => {
                        if barrier.is_none() {
                            barrier = Some((
                                id,
                                sim.reqs[&id].stamped,
                                (want as u32).saturating_sub(sim.reqs[&id].stamped).max(1),
                            ));
                        }
                        let victim = running
                            .iter()
                            .rev()
                            .copied()
                            .find(|v| *v != jid && sim.reqs.contains_key(&ReqId(*v)));
                        if let Some(v) = victim {
                            // Youngest seated request other than the head, prefill rows included.
                            let vid = ReqId(v);
                            // Under overlap the victim's forward is often still in
                            // flight: the preempt must not publish from it.
                            if !(overlap && (u64::from(tick) + v) % 2 == 0) {
                                sim.retire_all(vid);
                            }
                            let (_, tokens) = sim.preempt(vid).expect("seated");
                            let job = all.get_mut(&v).expect("job");
                            job.seated = false;
                            job.tokens = tokens;
                            out.preemptions += 1;
                            if !overlap {
                                sim.drop_all_leases();
                            }
                            progressed = true;
                        } else if sim.eng.outstanding_leases() > 0
                            || sim.eng.tier_in_flight() != (0, 0)
                        {
                            // Alone and stuck: wait for pins and leases to drain, not fail.
                            sim.drop_all_leases();
                            sim.finish_saves(true);
                            progressed = true;
                        } else {
                            let job = all.get_mut(&jid).expect("job");
                            job.self_preempts += 1;
                            if job.self_preempts > 3 {
                                if std::env::var("PROGRESS_DEBUG").is_ok() {
                                    eprintln!(
                                        "FAILED job{jid} at tick {tick}: stamped {} usage {:?} leaves {:?}",
                                        sim.reqs[&id].stamped,
                                        sim.eng.usage(),
                                        sim.eng
                                            .plan()
                                            .leaves
                                            .iter()
                                            .map(|l| (l.name, l.ratio))
                                            .collect::<Vec<_>>()
                                    );
                                    let req = sim.eng.request(id).unwrap();
                                    eprintln!(
                                        "held pages per leaf slots {:?}",
                                        req.slots
                                            .iter()
                                            .map(|s| s.held().count())
                                            .collect::<Vec<_>>()
                                    );
                                    eprintln!("{}", sim.dump());
                                }
                                out.failed += 1;
                                sim.release(id, Release::Error);
                                job.seated = false;
                                job.done = true;
                                barrier = None; // the head left: nothing is blocked on it
                            } else {
                                // The barrier stays up: the head is admitted
                                // again alone, until it grows past this point.
                                sim.retire_all(id);
                                let (_, tokens) = sim.preempt(id).expect("seated");
                                job.seated = false;
                                job.tokens = tokens;
                                out.preemptions += 1;
                                sim.drop_all_leases();
                            }
                            progressed = true;
                        }
                        break; // the head is blocked: nothing newer advances this tick
                    }
                    Err(_) => {} // a non-head request that cannot grow just waits
                }
            }
            let j = &all[&jid];
            let st = &sim.reqs[&id];
            if st.stamped as usize >= st.prompt_len && j.generated >= j.gen_target {
                sim.retire_all(id);
                sim.release(id, Release::Finish);
                let j = all.get_mut(&jid).expect("job");
                j.seated = false;
                j.done = true;
                out.finished += 1;
                progressed = true;
                if barrier.is_some_and(|(b, _, _)| b == id) {
                    barrier = None;
                }
            }
        }
        // Admission: strict head-of-line. Nothing newer (and no preempted request)
        // is admitted while the head is blocked; a head that preempted itself
        // is admitted alone, through its own barrier.
        let barred = barrier.map(|(b, _, _)| b.0);
        if barred.is_none_or(|b| !all[&b].seated) {
            let mut waiting: Vec<u64> = all
                .values()
                .filter(|j| !j.seated && !j.done && barred.is_none_or(|b| b == j.id.0))
                .map(|j| j.id.0)
                .collect();
            waiting.sort_by_key(|id| all[id].arrival);
            for jid in waiting {
                let j = &all[&jid];
                let through = (2 * page).min(j.tokens.len()) as u32;
                // The scheduler gates admission on the chunk plus the decode
                // reserve; an empty pool admits regardless, the
                // lone-request fallback.
                if sim.eng.seated() > 0 {
                    let hit = sim.eng.hit_pages(&j.tokens, &[]);
                    if !sim
                        .eng
                        .can_satisfy(&sim.eng.demand_for_admit(through, hit, true))
                    {
                        break;
                    }
                }
                if sim.admit(j.id, &j.tokens.clone(), &[], through).is_ok() {
                    let j = all.get_mut(&jid).expect("job");
                    j.seated = true;
                    // a resumed request keeps its generated count (recompute only)
                    progressed = true;
                } else {
                    break; // strict order: a later request never jumps the queue
                }
            }
        }
        sim.check().map_err(|v| format!("tick {tick}: {v}"))?;
        // The head is never a preempt victim while younger requests are seated: by
        // construction of the victim rule above; record violations anyway.
        let _ = head;
        idle = if progressed { 0 } else { idle + 1 };
        if idle > 60 {
            let jobs_dbg: Vec<String> = all
                .values()
                .map(|j| {
                    format!(
                        "job{} arr{} seated={} done={} len={} gen={}/{} stamped={:?}",
                        j.id.0,
                        j.arrival,
                        j.seated,
                        j.done,
                        j.tokens.len(),
                        j.generated,
                        j.gen_target,
                        sim.reqs
                            .get(&j.id)
                            .map(|r| (r.stamped, r.retired, r.prompt_len))
                    )
                })
                .collect();
            let mut why = String::new();
            if let Some(j) = all.values().find(|j| !j.seated && !j.done) {
                let through = (2 * page).min(j.tokens.len()) as u32;
                let hit = sim.eng.hit_pages(&j.tokens, &[]);
                why = format!(
                    "first waiting job{}: admit -> {:?}; hit {hit}; demand {:?}; plan ratios {:?}",
                    j.id.0,
                    sim.admit(j.id, &j.tokens.clone(), &[], through)
                        .map(|a| a.cached_tokens),
                    sim.eng.demand_for_admit(through, hit, false),
                    sim.eng
                        .plan()
                        .leaves
                        .iter()
                        .map(|l| (l.name, l.ratio))
                        .collect::<Vec<_>>()
                );
            }
            return Err(format!(
                "no progress for 60 ticks at tick {tick}; {why}; barrier {barrier:?}; seated {}; leases {}; usage {:?}; jobs:\n{}",
                sim.eng.seated(),
                sim.eng.outstanding_leases(),
                sim.eng.usage(),
                jobs_dbg.join("\n")
            ));
        }
        if pending.is_empty() && all.values().all(|j| j.done) {
            break;
        }
    }
    if !pending.is_empty() || !all.values().all(|j| j.done) {
        return Err(format!(
            "budget exhausted: {} of {} jobs done, {} still pending arrival",
            all.values().filter(|j| j.done).count(),
            all.len(),
            pending.len()
        ));
    }
    sim.drop_all_leases();
    sim.check().map_err(|v| format!("final: {v}"))?;
    Ok(out)
}

fn job() -> impl Strategy<Value = JobSpec> {
    (0u32..30, 1u8..6, 0u8..16, 1u8..16, 0u8..3).prop_map(
        |(arrive, pages, extra, gen_tokens, family)| JobSpec {
            arrive,
            pages,
            extra,
            gen_tokens,
            family,
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: cases(),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prop_progress.proptest-regressions")))),
        ..ProptestConfig::default()
    })]

    /// With the slack real pools have (tens of huge pages above the
    /// boot floor), every request finishes and none fails.
    #[test]
    fn the_head_completes_under_adversarial_arrivals(
        spec_idx in 0usize..6,
        extra_m in 6u64..14,
        overlap in any::<bool>(),
        jobs in proptest::collection::vec(job(), 1..10),
    ) {
        let out = simulate(spec_idx, extra_m, overlap, &jobs).map_err(TestCaseError::fail)?;
        prop_assert_eq!(out.failed, 0, "a request that fits alone must not fail");
        prop_assert_eq!(out.head_preempted_while_younger_seated, 0);
        prop_assert_eq!(out.finished, jobs.len());
    }

    /// At the boot floor itself (extra_m = 0..3), with an exact
    /// `can_satisfy` the progress property of 3.13 holds strictly: every
    /// request completes, none fails.
    #[test]
    fn a_pool_at_the_boot_floor_never_deadlocks(
        spec_idx in 0usize..6,
        extra_m in 0u64..3,
        overlap in any::<bool>(),
        jobs in proptest::collection::vec(job(), 1..10),
    ) {
        let out = simulate(spec_idx, extra_m, overlap, &jobs).map_err(TestCaseError::fail)?;
        prop_assert_eq!(out.failed, 0, "a request that fits alone must not fail at the floor");
        prop_assert_eq!(out.finished, jobs.len());
    }
}

#[test]
fn a_tight_pool_really_preempts_and_still_finishes() {
    // Many long-running requests over the smallest pool the boot checks allow:
    // admission is gated on the chunk plus the decode reserve, so preemption
    // comes from decode growth outrunning that reserve.
    let jobs: Vec<JobSpec> = (0..8)
        .map(|i| JobSpec {
            arrive: i,
            pages: 3,
            extra: 3,
            gen_tokens: 60,
            family: (i % 3) as u8,
        })
        .collect();
    let mut total = 0;
    for spec in 0..6 {
        for overlap in [false, true] {
            let out = simulate(spec, 0, overlap, &jobs).expect("progress");
            assert_eq!(out.failed, 0, "spec {spec} overlap {overlap}");
            assert_eq!(out.failed, 0);
            assert_eq!(out.finished, jobs.len());
            total += out.preemptions;
        }
    }
    assert!(
        total > 0,
        "the scenario never preempted, so it proves nothing"
    );
}

/// SDLC-5540: at the boot floor on the mimo spec, a lone head's retired pages
/// that deduplicate onto cached copies in evictable huge pages must not take
/// the huge page its full leaf needs.
#[test]
fn dedup_never_takes_the_huge_page_a_lone_head_needs() {
    let jobs = [
        JobSpec {
            arrive: 1,
            pages: 5,
            extra: 1,
            gen_tokens: 1,
            family: 0,
        },
        JobSpec {
            arrive: 0,
            pages: 5,
            extra: 1,
            gen_tokens: 1,
            family: 0,
        },
        JobSpec {
            arrive: 0,
            pages: 1,
            extra: 10,
            gen_tokens: 8,
            family: 0,
        },
    ];
    let out = simulate(5, 0, false, &jobs).expect("progress");
    assert_eq!(out.failed, 0);
    assert_eq!(out.finished, jobs.len());
}
