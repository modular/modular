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
//! Host cost of the KV pool on the step path, and a gate on how it scales.
//!
//! Drives [`Engine`] the way the adapter does (admit, stamp, retire, decode
//! grows under a step grant, step metadata, op drain, release) over registry
//! plans, with most of the pool cached so most huge pages become evictable and
//! every admission allocates through eviction. Prints time per operation, then
//! repeats the same workload on a pool twice the size and fails if any
//! operation got slower by more than `--bound`. Per-operation pool work should
//! not depend on the pool size; a scan over evictable or open huge pages does,
//! and only shows up at production pool sizes.
//!
//! The same work on structures twice the size costs up to about 1.45 times as
//! much here (cache effects, with the eviction counts per admission equal), so
//! a quiet machine stays under 1.6. A scan of every huge page per allocation or
//! fit check measured 1.8 to 2.7 on the M3.1 plans. A loaded machine pushes
//! `commit`, a few microseconds per operation, to 2.5 (one disturbed round on
//! the 1x side moves the ratio), so the default bound is 3.0: it tolerates that
//! noise and catches only a scan that costs more than the largest measured.
//!
//! ```text
//! cargo bench -p engine-kv --bench pool_host_cost \
//!     [-- [--bound 3.0] [--json PATH] [filter]]
//! ```
//!
//! About 15 s. `--json PATH` writes every measurement for
//! `internal/tools/kv-bench-compare`, which compares two refs.
//!
//! A second arm times an admission that must evict a long cached conversation
//! (up to 1M tokens, one turn or several, each imported with no prefix hit as
//! a decoder imports) and fails if the cost per evicted page grows with the
//! history by more than `LONG_BOUND`: eviction work must be linear in the
//! pages it frees.
//!
//! `--compact` instead times compaction's share of a step: `begin_step` on
//! every step of a busy pool that follows an admission refused for room, so
//! compaction is asked for each step, on two cases: compaction can move pages
//! (it starts a drain when its ask is not yet covered), and it cannot (one
//! active page of every active huge page of the donor leaves is pinned, as a
//! peer's read pins it). Both at the 1x and the 4x pool. Prints the
//! per-step time beside the search counts.
//!
//! Run without `--bench` (`cargo test --benches`) it is a smoke test: a small
//! pool, a few admissions, the invariant check, no timing.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::time::Instant;

use engine_kv::pool::{
    AdmitCtx, Demand, Engine, EngineConfig, LeafKind, LittleId, Refusal, Release, ReqId,
    check_invariants,
    geometry::{Plan, plan},
    recurrent::{Phase, Stamp},
    slab::PageState,
    testing::{family_prompt, huge_snapshot},
};

mod common;
use common::{
    Model, OPS, Records, Samples, fresh_admit, huge_per_request, import_and_finish, models, ops,
    plan_for, probe_plan, qwen38, stat,
};

const PROMPT_TOKENS: u32 = 4096;
const OUTPUT_TOKENS: u32 = 512;
/// Prompts of one family share their first quarter, so admissions hit.
const FAMILIES: u64 = 16;
/// Cached share of the 1x pool: the seated rows hold the rest.
const SHARES: [f64; 3] = [0.5, 0.9, 0.99];
const ROUNDS: usize = 5;
const ADMITS_PER_ROUND: usize = 150;
/// Cached history lengths of the long-history arm, in tokens.
const LONG_CHAINS: [u32; 3] = [65_536, 262_144, 1_048_576];
/// Turns of the cached conversation: one prompt, or a multi-turn one.
const LONG_TURNS: [u32; 2] = [1, 8];
/// The longest history's cost per evicted page over the shortest's.
const LONG_BOUND: f64 = 2.0;
const LONG_ROUNDS: usize = 3;

/// Seated rows that leave `share` of a `huge_pages` pool to the cache.
fn rows_for_share(p: &Plan, share: f64) -> usize {
    let held = (1.0 - share) * f64::from(p.huge_pages);
    ((held / huge_per_request(p, PROMPT_TOKENS + OUTPUT_TOKENS)).round() as usize).max(1)
}

struct Row {
    id: ReqId,
    tokens: Vec<u32>,
    computed: u32,
    end: u32,
}

struct Driver {
    eng: Engine,
    rows: Vec<Row>,
    next_id: u64,
    forward: u64,
    admitted_tokens: u64,
    /// A prompt the pool turns away for room, tried before every step's
    /// `begin_step` (the `--compact` arm), and that call's time per step.
    ask: Option<Vec<u32>>,
    /// Per step while `ask` is set: `service_compaction` alone, then the
    /// rest of `begin_step`.
    compact_ns: Vec<u64>,
    /// Per step while `ask` is set: every row's `retire` (where moves
    /// switch and release).
    retire_ns: Vec<u64>,
    begin_step_ns: Vec<u64>,
}

impl Driver {
    fn new(p: Plan, rows: usize) -> Driver {
        let mut d = Driver {
            eng: Engine::new(p, EngineConfig::default()),
            rows: Vec::with_capacity(rows),
            next_id: 1,
            forward: 1,
            admitted_tokens: 0,
            ask: None,
            compact_ns: Vec::new(),
            retire_ns: Vec::new(),
            begin_step_ns: Vec::new(),
        };
        let mut sink = Samples::default();
        for i in 0..rows {
            d.admit(&mut sink);
            // Stagger the first lives so finishes spread over the steps.
            let r = d.rows.last_mut().expect("just admitted");
            r.end = PROMPT_TOKENS + OUTPUT_TOKENS * (i as u32 + 1) / rows as u32;
            // Reclaim the prompt's slid-out window pages now, as the first
            // decode grow would, or the admissions pile them up.
            let id = r.id;
            d.eng
                .grow(id, PROMPT_TOKENS, PROMPT_TOKENS)
                .expect("a grow within the prompt allocates nothing");
        }
        d
    }

    /// One page per paged leaf for each row whose next `tokens` cross into a
    /// new page: what the scheduler merges into the step grant.
    fn demand(&self, rows: impl Iterator<Item = u32>, tokens: u32) -> Demand {
        let p = self.eng.plan();
        let n = rows
            .filter(|c| (c + tokens).div_ceil(p.page_size) > c.div_ceil(p.page_size))
            .count() as u32;
        let mut d = Demand::zeros(p.leaves.len());
        for l in &p.leaves {
            if matches!(l.class.kind(), LeafKind::Full | LeafKind::Window { .. }) {
                d.add(l.id, n);
            }
        }
        d
    }

    fn admit(&mut self, s: &mut Samples) {
        let id = ReqId(self.next_id);
        self.next_id += 1;
        let tokens = family_prompt(
            id.0 % FAMILIES,
            (PROMPT_TOKENS / 4) as usize,
            id.0,
            PROMPT_TOKENS as usize,
        );
        let reserves = self.demand(self.rows.iter().map(|r| r.computed), 1);
        let t = Instant::now();
        self.eng
            .try_admit(
                &fresh_admit(id, &tokens),
                AdmitCtx {
                    reserves: Some(&reserves),
                    ..AdmitCtx::default()
                },
            )
            .unwrap_or_else(|e| panic!("admit {id:?}: {e}"));
        s.admit.push(t.elapsed().as_nanos() as u64);

        let forward = self.next_forward();
        let t = Instant::now();
        self.eng.stamp(&Stamp {
            id,
            forward,
            start_tokens: 0,
            end_tokens: PROMPT_TOKENS,
            phase: Phase::Prefill,
            speculative: false,
        });
        // The adapter hands the queued zeros and copies to the forward.
        std::hint::black_box(self.eng.take_ops());
        self.eng.retire(id, forward, &tokens, PROMPT_TOKENS);
        s.commit.push(t.elapsed().as_nanos() as u64);
        self.admitted_tokens += u64::from(PROMPT_TOKENS + OUTPUT_TOKENS);
        self.rows.push(Row {
            id,
            tokens,
            computed: PROMPT_TOKENS,
            end: PROMPT_TOKENS + OUTPUT_TOKENS,
        });
    }

    fn next_forward(&mut self) -> u64 {
        self.forward += 1;
        self.forward
    }

    /// Finish the rows that reached their end, admit their replacements, then
    /// decode one token on every row.
    fn step(&mut self, s: &mut Samples) {
        let mut i = 0;
        while i < self.rows.len() {
            if self.rows[i].computed < self.rows[i].end {
                i += 1;
                continue;
            }
            let row = self.rows.swap_remove(i);
            let t = Instant::now();
            let lease = self.eng.release(row.id, Release::Finish);
            if let Some(l) = lease {
                self.eng.drop_lease(l);
            }
            s.release.push(t.elapsed().as_nanos() as u64);
            self.admit(s);
        }

        let forward = self.next_forward();
        for r in &mut self.rows {
            let next = r.tokens.len() as u64;
            r.tokens
                .push(((r.id.0.wrapping_mul(7919) + next) % 50_000) as u32 + 1);
        }
        let grant = self.demand(self.rows.iter().map(|r| r.computed), 1);
        let batch: Vec<(ReqId, u32)> = self.rows.iter().map(|r| (r.id, r.computed)).collect();
        if let Some(tokens) = &self.ask {
            refuse(&mut self.eng, tokens, &grant);
        }
        if self.ask.is_some() {
            // Compaction's share alone: `begin_step` runs the same call first,
            // which then finds the ask answered.
            let t = Instant::now();
            self.eng.service_compaction();
            self.compact_ns.push(t.elapsed().as_nanos() as u64);
        }
        let t = Instant::now();
        self.eng.begin_step(&grant);
        if self.ask.is_some() {
            self.begin_step_ns.push(t.elapsed().as_nanos() as u64);
        }
        for r in &self.rows {
            self.eng
                .grow(r.id, r.computed + 1, r.computed)
                .unwrap_or_else(|e| panic!("grow {:?}: {e}", r.id));
            self.eng.stamp(&Stamp {
                id: r.id,
                forward,
                start_tokens: r.computed,
                end_tokens: r.computed + 1,
                phase: Phase::Decode,
                speculative: false,
            });
        }
        std::hint::black_box(self.eng.step_metadata(0, &batch, batch.len()));
        std::hint::black_box(self.eng.take_ops());
        self.eng.end_step();
        let tr = Instant::now();
        for r in &mut self.rows {
            r.computed += 1;
            self.eng.retire(r.id, forward, &r.tokens, r.computed);
        }
        if self.ask.is_some() {
            self.retire_ns.push(tr.elapsed().as_nanos() as u64);
        }
        let ns = t.elapsed().as_nanos() as u64;
        s.decode_row.push(ns / self.rows.len() as u64);
    }

    /// Run until every pristine page is typed and the cache turned over twice.
    fn warm_up(&mut self) {
        let capacity = f64::from(self.eng.plan().huge_pages)
            / huge_per_request(self.eng.plan(), PROMPT_TOKENS + OUTPUT_TOKENS)
            * f64::from(PROMPT_TOKENS + OUTPUT_TOKENS);
        let mut sink = Samples::default();
        while self.eng.pool().pristine_count() > 0 || (self.admitted_tokens as f64) < 2.0 * capacity
        {
            self.step(&mut sink);
        }
    }

    /// Step until `admits` more admissions have been timed.
    fn measure(&mut self, admits: usize) -> Samples {
        let mut s = Samples::default();
        while s.admit.len() < admits {
            self.step(&mut s);
        }
        s
    }
}

/// Per size: the operations' means for each round, and every sample pooled.
struct Measured {
    round_means: Vec<[f64; 4]>,
    pooled: Samples,
    huge_pages: u32,
    evictable: u64,
}

impl Measured {
    /// The least disturbed round's mean: shared machines only add time.
    fn best(&self, op: usize) -> f64 {
        self.round_means
            .iter()
            .map(|m| m[op])
            .fold(f64::INFINITY, f64::min)
    }
}

/// Warm a 1x and a 2x pool with the same rows, then measure them in
/// alternating rounds so drift on the machine hits both alike.
fn measure_pair(m: &Model, share: f64) -> (usize, [Measured; 2]) {
    let rows = rows_for_share(&plan(&m.spec, m.pool_bytes).expect("plans"), share);
    let mut drivers = [m.pool_bytes, 2 * m.pool_bytes].map(|b| {
        let mut d = Driver::new(plan_for(&m.spec, b, rows), rows);
        d.warm_up();
        d
    });
    let mut out = [(); 2].map(|()| Measured {
        round_means: Vec::new(),
        pooled: Samples::default(),
        huge_pages: 0,
        evictable: 0,
    });
    for _ in 0..ROUNDS {
        for (d, o) in drivers.iter_mut().zip(&mut out) {
            let s = d.measure(ADMITS_PER_ROUND);
            o.round_means.push(ops(&s).map(|v| stat(v).mean));
            o.pooled.admit.extend(&s.admit);
            o.pooled.commit.extend(&s.commit);
            o.pooled.decode_row.extend(&s.decode_row);
            o.pooled.release.extend(&s.release);
        }
    }
    for (d, o) in drivers.iter().zip(&mut out) {
        o.huge_pages = d.eng.plan().huge_pages;
        // Through `usage`, which older refs have too, so they can be compared.
        o.evictable = d.eng.usage().evictable;
        check_invariants(&d.eng).expect("invariants hold after the run");
    }
    (rows, out)
}

/// Time admitting a prompt of `tokens` tokens, with no prefix hit, into a
/// pool that holds 1.5 such prompts while a conversation of `turns` imported
/// turns, `tokens` long in all, is cached: the admission evicts about half of
/// it. Each turn extends the last, so later turns hang below earlier ones.
/// Returns the best round's admission time in nanoseconds and the pages it
/// evicted.
fn evict_history(m: &Model, tokens: u32, turns: u32, rounds: usize) -> (f64, u64) {
    let mut spec = m.spec.clone();
    spec.max_seq_len = tokens;
    let probe = probe_plan(&spec);
    // A whole-prompt admission holds every page of a windowed leaf too.
    let pages = f64::from(tokens.div_ceil(probe.page_size));
    let holds: f64 = probe
        .leaves
        .iter()
        .map(|l| match l.class.kind() {
            LeafKind::Full | LeafKind::Window { .. } => pages / f64::from(l.ratio),
            LeafKind::Recurrent | LeafKind::Scratch => 2.0 / f64::from(l.ratio),
            LeafKind::Embedding => 0.0,
        })
        .sum();
    // Each leaf takes whole huge pages, so a short history on a hybrid plan
    // needs at least one per leaf: the boot check's one maximum-length request,
    // beside the null huge page.
    let one_request: u64 = probe
        .leaves
        .iter()
        .map(|l| match l.class.kind() {
            LeafKind::Full | LeafKind::Window { .. } => (pages / f64::from(l.ratio)).ceil() as u64,
            LeafKind::Recurrent | LeafKind::Scratch => 1,
            LeafKind::Embedding => 0,
        })
        .sum();
    let huge = ((1.5 * holds).ceil() as u64 + 2).max(one_request + 1);
    let huge_bytes = probe.layout.as_ref().expect("a byte plan").huge_bytes;
    let p = plan_for(&spec, huge * huge_bytes, 2);
    let mut best = f64::INFINITY;
    let mut evicted = 0;
    for round in 0..rounds {
        let mut eng = Engine::new(p.clone(), EngineConfig::default());
        let history = family_prompt(round as u64, 0, 1, tokens as usize);
        for t in 1..=turns {
            let len = (u64::from(tokens) * u64::from(t) / u64::from(turns)) as usize;
            import_and_finish(&mut eng, ReqId(u64::from(t)), &history[..len]);
        }
        let fresh = family_prompt(round as u64 + 1_000, 0, 2, tokens as usize);
        let before: u64 = eng.stats().evictions.values().sum();
        let t = Instant::now();
        eng.try_admit(
            &fresh_admit(ReqId(u64::from(turns) + 1), &fresh),
            AdmitCtx::import(false),
        )
        .unwrap_or_else(|e| panic!("admit over the cached history: {e}"));
        best = best.min(t.elapsed().as_nanos() as f64);
        evicted = eng.stats().evictions.values().sum::<u64>() - before;
        check_invariants(&eng).expect("invariants hold after the eviction");
    }
    (best, evicted)
}

/// Print the long-history arm and return its gate failures.
fn long_histories(
    models: &[Model],
    chains: &[u32],
    rounds: usize,
    records: &mut Records,
) -> Vec<String> {
    println!("\nmodel             history tokens turns  evicted pages   admit ms  us/evicted page");
    let mut failures = Vec::new();
    // An import holds only a windowed leaf's window, so a windowed plan's
    // history is not the long chain this arm sweeps.
    let full = models.iter().filter(|m| {
        m.spec
            .leaves
            .iter()
            .all(|l| !matches!(l.class.kind(), LeafKind::Window { .. }))
    });
    for m in full {
        for turns in LONG_TURNS {
            let per_page: Vec<f64> = chains
                .iter()
                .map(|&tokens| {
                    let (ns, evicted) = evict_history(m, tokens, turns, rounds);
                    assert!(evicted > 0, "{}: the admission evicted nothing", m.name);
                    let us = ns / 1e3 / evicted as f64;
                    records.value(
                        &format!("{} history={tokens} turns={turns}", m.name),
                        "evict/page",
                        evicted,
                        ns / evicted as f64,
                    );
                    println!(
                        "{:<17} {:>14} {:>5} {:>14} {:>10.2} {:>16.3}",
                        m.name,
                        tokens,
                        turns,
                        evicted,
                        ns / 1e6,
                        us
                    );
                    us
                })
                .collect();
            let r = per_page[per_page.len() - 1] / per_page[0];
            println!("{:<17} longest/shortest per page: {r:.2}", "");
            if r > LONG_BOUND {
                failures.push(format!(
                    "{} with {turns} turns: an evicted page of a {}-token history costs {r:.2}x \
                     one of a {}-token history",
                    m.name,
                    chains[chains.len() - 1],
                    chains[0]
                ));
            }
        }
    }
    failures
}

/// Admit `tokens` under `reserves`; true if the pool turned it away for room
/// (which asks the next step to compact). An admission that fits is released.
fn refuse(eng: &mut Engine, tokens: &[u32], reserves: &Demand) -> bool {
    let id = ReqId(u64::MAX / 2);
    match eng.try_admit(
        &fresh_admit(id, tokens),
        AdmitCtx {
            reserves: Some(reserves),
            ..AdmitCtx::default()
        },
    ) {
        Err(Refusal::NoRoom) => true,
        Err(_) => false,
        Ok(_) => {
            if let Some(l) = eng.release(id, Release::Finish) {
                eng.drop_lease(l);
            }
            std::hint::black_box(eng.take_ops());
            false
        }
    }
}

/// The longest prompt (halving from the plan's longest) the pool turns away
/// for room, if any.
fn refused_prompt(d: &mut Driver) -> Option<Vec<u32>> {
    let mut n = d.eng.plan().max_seq_len;
    let reserves = Demand::zeros(d.eng.plan().leaves.len());
    while n > d.eng.plan().page_size {
        let tokens = family_prompt(9_999, 0, 9_999 + u64::from(n), n as usize);
        if refuse(&mut d.eng, &tokens, &reserves) {
            return Some(tokens);
        }
        n /= 2;
    }
    None
}

/// Pin one active page of every active huge page of a full or window leaf, as
/// a peer replica's read pins it: no such huge page can be emptied. Returns
/// the pins. Untimed setup.
fn pin_every_donor_huge_page(eng: &mut Engine) -> usize {
    let p = eng.plan().clone();
    let mut pinned = 0;
    for (h, (leaf, active, _, _)) in huge_snapshot(eng).into_iter().enumerate() {
        let Some(leaf) = leaf else { continue };
        if active == 0
            || !matches!(
                p.leaf(leaf).class.kind(),
                LeafKind::Full | LeafKind::Window { .. }
            )
        {
            continue;
        }
        let h = h as u32;
        let found: Option<LittleId> = (0..eng.pool().ratio(leaf))
            .map(|j| eng.pool().id_at(leaf, h, j))
            .find(|id| eng.pool().meta(leaf, *id).state == PageState::Active);
        if let Some(id) = found {
            eng.pin_peer_read(leaf, id);
            pinned += 1;
        }
    }
    pinned
}

/// Steps timed per compaction case.
const COMPACT_STEPS: usize = 300;
/// Pool sizes the compaction arm runs at, as multiples of the model's 1x
/// pool: its per-step cost must not grow with the pool.
const COMPACT_SCALES: [u64; 2] = [1, 4];
/// Pristine-and-evictable shares of the pool the compaction arm tries, busiest last.
const COMPACT_SHARES: [f64; 6] = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005];

/// The `--compact` arm (see the module docs).
fn compaction_cost(models: &[Model], records: &mut Records) {
    println!(
        "model             case    pool  share   huge  rows  pinned  compact us mean/p99   \
         begin_step mean/p99   retire mean/p99   scans no-cand  moved"
    );
    for m in models {
        for scale in COMPACT_SCALES {
            let bytes = scale * m.pool_bytes;
            for stuck in [false, true] {
                // The busiest share (least pristine and evictable room) the plan
                // turns a prompt away at: a plan with no window leaf refuses
                // only when its cache is nearly all active.
                let found = COMPACT_SHARES.iter().find_map(|&share| {
                    let rows = rows_for_share(&plan(&m.spec, bytes).expect("plans"), share);
                    let mut d = Driver::new(plan_for(&m.spec, bytes, rows), rows);
                    d.warm_up();
                    refused_prompt(&mut d).map(|t| (share, d, t))
                });
                let Some((share, mut d, tokens)) = found else {
                    println!(
                        "{:<17} {scale}x pool: no prompt is refused for room at shares \
                         {COMPACT_SHARES:?}; skipped",
                        m.name
                    );
                    break;
                };
                let pinned = if stuck {
                    pin_every_donor_huge_page(&mut d.eng)
                } else {
                    0
                };
                let before = d.eng.stats().clone();
                d.ask = Some(tokens);
                let mut sink = Samples::default();
                for _ in 0..COMPACT_STEPS {
                    d.step(&mut sink);
                }
                let after = d.eng.stats();
                let case = if stuck { "cannot" } else { "can" };
                let cell = |v: &[u64]| {
                    if v.is_empty() {
                        format!("{:>8} {:>8}", "-", "-")
                    } else {
                        let st = stat(v);
                        format!("{:>8.2} {:>8.2}", st.mean / 1e3, st.p99 / 1e3)
                    }
                };
                for (op, v) in [
                    ("compact", &d.compact_ns),
                    ("begin_step", &d.begin_step_ns),
                    ("retire", &d.retire_ns),
                ] {
                    records.samples(&format!("{} compact={case} pool={scale}x", m.name), op, v);
                }
                println!(
                    "{:<17} {:<7} {:>3}x {:>6.2} {:>6} {:>5} {:>7}  {} {} {}   {:>5} {:>7} {:>6}",
                    m.name,
                    case,
                    scale,
                    share,
                    d.eng.plan().huge_pages,
                    d.rows.len(),
                    pinned,
                    cell(&d.compact_ns),
                    cell(&d.begin_step_ns),
                    cell(&d.retire_ns),
                    after.compaction_scans - before.compaction_scans,
                    after.compaction_scans_with_no_candidates
                        - before.compaction_scans_with_no_candidates,
                    after.compaction_moved_small_blocks - before.compaction_moved_small_blocks,
                );
                check_invariants(&d.eng).expect("invariants hold after the run");
            }
        }
    }
}

fn smoke(models: &[Model]) {
    for m in models {
        let p = plan_for(&m.spec, m.smoke_pool_bytes, 4);
        let mut d = Driver::new(p, 4);
        d.warm_up();
        let s = d.measure(8);
        check_invariants(&d.eng).expect("invariants hold after the run");
        println!("{}: {} admissions, invariants hold", m.name, s.admit.len());
    }
}

/// Print the per-operation table of every plan and share, and return the
/// operations whose 2x pool is more than `bound` times slower.
fn scaling(models: &[Model], bound: f64, records: &mut Records) -> Vec<String> {
    println!(
        "model             share pool   huge evictable  rows           admit us         commit us     \
         decode/row us        release us"
    );
    println!("{}{}", " ".repeat(53), "    mean      p99".repeat(4));
    let mut failures = Vec::new();
    for m in models {
        for share in SHARES {
            let (rows, sizes) = measure_pair(m, share);
            for (scale, s) in sizes.iter().enumerate() {
                let config = format!("{} share={share} pool={}x", m.name, scale + 1);
                for (op, v) in OPS.iter().zip(ops(&s.pooled)) {
                    records.samples(&config, op, v);
                }
                let cells: Vec<String> = ops(&s.pooled)
                    .iter()
                    .map(|v| {
                        let st = stat(v);
                        format!("{:>8.2} {:>8.2}", st.mean / 1e3, st.p99 / 1e3)
                    })
                    .collect();
                println!(
                    "{:<17} {:>5.2} {:>3}x {:>6} {:>9} {:>5}  {}",
                    m.name,
                    share,
                    scale + 1,
                    s.huge_pages,
                    s.evictable,
                    rows,
                    cells.join(" "),
                );
            }
            let ratios: Vec<String> = OPS
                .iter()
                .enumerate()
                .map(|(i, op)| {
                    let r = sizes[1].best(i) / sizes[0].best(i);
                    if r > bound {
                        failures.push(format!(
                            "{} at share {share}: {op} is {r:.2}x slower on the 2x pool",
                            m.name
                        ));
                    }
                    format!("{op} {r:.2}")
                })
                .collect();
            println!("{:<49}  2x/1x: {}", "", ratios.join("  "));
        }
    }
    failures
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut bench = false;
    let mut compact = false;
    let mut bound = 3.0;
    let mut filter = None;
    let mut json = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bench" => bench = true,
            "--compact" => compact = true,
            "--json" => json = Some(args.next().expect("--json takes a path")),
            "--bound" => {
                bound = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .expect("--bound takes a number");
            }
            f if !f.starts_with('-') => filter = Some(f.to_owned()),
            _ => {}
        }
    }
    let (models, skipped): (Vec<Model>, Vec<Model>) = models()
        .into_iter()
        // The compaction arm runs DeepSeek-V4.1-Flash too: its plan is the
        // one compaction was built for.
        .chain(compact.then(common::dsv41_replay))
        // DeepSeek-V4.1-Flash is in `pool_shapes` only: its index leaves tile
        // 5676 pages to a huge page, so making one evictable costs O(ratio) and
        // its 2x pool's p99 swings past this gate's bound with machine noise.
        .chain(std::iter::once(qwen38()))
        .partition(|m| filter.as_ref().is_none_or(|f| m.name.contains(f.as_str())));
    // A stale or mistyped filter must not pass a gate that measured nothing.
    assert!(
        !models.is_empty(),
        "filter {:?} matches no model; models: {}",
        filter.as_deref().unwrap_or_default(),
        skipped
            .iter()
            .map(|m| m.name)
            .collect::<Vec<_>>()
            .join(", ")
    );
    if compact {
        let mut records = Records::default();
        compaction_cost(&models, &mut records);
        if let Some(path) = &json {
            records.write(path, "pool_host_cost");
        }
        return;
    }
    if !bench {
        smoke(&models);
        long_histories(&models, &[2048, 8192], 1, &mut Records::default());
        return;
    }
    let mut records = Records::default();
    let failures = scaling(&models, bound, &mut records);
    // Written before the long arm and again after it, and before a gate may
    // exit nonzero: a comparison still wants the numbers of a run that failed.
    if let Some(path) = &json {
        records.write(path, "pool_host_cost");
    }
    let long = long_histories(&models, &LONG_CHAINS, LONG_ROUNDS, &mut records);
    if let Some(path) = &json {
        records.write(path, "pool_host_cost");
    }
    if long.is_empty() {
        println!("long-history gate: ok (bound {LONG_BOUND}x per evicted page)");
    } else {
        println!("long-history gate FAILED (bound {LONG_BOUND}x per evicted page):");
        for f in &long {
            println!("  {f}");
        }
    }
    if failures.is_empty() && long.is_empty() {
        println!("\nscaling gate: ok (bound {bound}x for a 2x pool)");
    } else if failures.is_empty() {
        engine_core::exit_now(1);
    } else {
        println!("\nscaling gate FAILED (bound {bound}x for a 2x pool):");
        for f in &failures {
            println!("  {f}");
        }
        engine_core::exit_now(1);
    }
}
