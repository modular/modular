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
//! The dkv-sim parity test (design, "Mach parity test"): replay each fixture's
//! schedule through the pool, and compare the dKV plans the pool produces with
//! the plans `dkv-sim`'s policy engine recorded.
//!
//! The fixtures live in `dkv/tools/dkv-sim/testdata/parity/`; the two
//! crates share no code, so a fixture is a schedule in and plans out. The
//! replay is `pool::testing`'s own harness: `Sim::admit` runs the tier lookup
//! and posts the load, `Sim::forward_to` plus `Sim::retire_all` publish,
//! `Sim::release`/`drop_lease` retire, and `Sim::finish_saves_if` and
//! `Sim::finish_loads` complete transfers.
//!
//! # What is compared, and at what granularity
//!
//! Plans are keyed by `(request, leaf, page index)` and never by hash, so the
//! two sides may derive different key values without failing. Register
//! batching is excluded, because it happens outside the pool.
//!
//! Presence and load are compared inside the tick that admits the request,
//! which is when both sides issue them. Acquire and touch are compared as
//! per-request sets over the whole fixture: when a save or a touch leaves
//! depends on the driver's step order (the prologue stages and posts saves,
//! the poll phase hands out touches), and the pool's step order is not the
//! simulator's tick. What must agree is which pages each request saves and
//! touches.
//!
//! # The page the pool publishes one commit early
//!
//! `Sim` retires a forward with the token count it covered, while production
//! retires with `request.cached`, one token behind. So at a commit whose depth
//! is an exact multiple of the page size the pool publishes one page more than
//! the client keys, and the client publishes that page at its next commit. A
//! per-request comparison over the whole fixture contains both. It is *not*
//! trimmed: trimming the pool's earlier publication would delete a page the
//! client really does save. A page the client never keys at all — the boundary
//! page of a request's last commit — is left out of the comparison by the
//! `publishes` ceiling the fixture states for each commit.
//!
//! # What this does not cover
//!
//! No checked-in fixture schedules a short load, so the raced-turn path is
//! covered by the policy engine's own unit tests rather than here; the driver
//! replays one if a fixture ever carries it. Nothing checks *when* an acquire
//! or a touch leaves relative to its tick, for the reason above.
//!
//! The driver fails on any pool plan it cannot resolve — a save nothing
//! published, a touch of a page outside the request's chain — because an
//! unresolvable plan is the drift this test exists to catch, not a line to
//! skip.
//!
//! One difference sits just outside the fixtures' reach, and it is the window
//! leaf's release. Mach's save-before-evict pass stages up to
//! `SAVE_BUDGET_PER_LEAF` unsaved pages of each leaf on every step (and again on
//! the park and teardown drains), so a released request's unsaved window tail
//! is saved by that pass; the simulator models the same thing as a release
//! queue draining the same budget per tick. A tail can be at most the window's
//! own width, so it always fits one pass, and `gemma-4-31b-queue` fills it
//! exactly. The driver runs that pass through `Engine::save_before_evict`, the
//! same call `flush_saves` makes, so the budget and any gate inside the pass are
//! shared rather than restated. What it cannot see is when `flush_saves` is
//! called: a skip added to that call site, or to the scheduler, would leave the
//! replay applying the old cadence and the comparison green.
//!
//! The tail is not quite the same window on both sides, and that is the one
//! departure a fixture can expose. Mach anchors a window leaf's *held* pages at
//! the last grow's query depth (`pool/request.rs`, `reclaim_windows`), not at the
//! sequence's final depth, so at release the leaf still holds pages older than
//! the simulator's depth-anchored terminal window `[committed - W, committed)`
//! and the pass saves them. A demoted page is not the mechanism: demoted pages
//! never enter the `saveable` list (`pool/slab.rs`, `link`). The pages in the gap
//! are invisible to this comparison exactly when a checkpoint retains them (a
//! checkpoint inside `(p, p + W]`), which the emitter asserts before it
//! writes a fixture, naming the page it would disagree about. At 1,100 output
//! tokens the second turn's window-leaf page 79 is one, which is why
//! `gemma-4-31b-queue` stops one page short of it.

#![allow(clippy::too_many_lines)]

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::{Path, PathBuf},
};

use engine_kv::pool::{
    EngineConfig, LeafId, Release, ReqId, SaveId,
    testing::{Sim, TestSpec},
    tier::SAVE_BUDGET_PER_LEAF,
};
use page_hash::PageKey;
use serde::Deserialize;

/// The fixtures, relative to this crate.
const FIXTURE_DIR: &str = "../../../../dkv/tools/dkv-sim/testdata/parity";

// ---- the fixture format ---------------------------------------------------

/// A whole fixture: one schedule and the plans it must produce.
#[derive(Debug, Deserialize)]
struct Fixture {
    schema: String,
    profile: String,
    page_size: u32,
    regime: Vec<String>,
    pool: Pool,
    leaves: Vec<Leaf>,
    sessions: Vec<Session>,
    requests: Vec<Request>,
    ticks: Vec<Tick>,
}

#[derive(Debug, Deserialize)]
struct Pool {
    huge_pages: u64,
    max_seq_len: u32,
    max_batch: u32,
    /// The budget the simulator drains a released request's unsaved window tail
    /// with per tick. It must be the one Mach's step pass spends
    /// (`SAVE_BUDGET_PER_LEAF`), or the queue fixture's tail compares a pass of
    /// one size against a pass of another.
    save_evict_budget: usize,
}

#[derive(Debug, Deserialize)]
struct Leaf {
    /// The wire group id, which is what a plan names.
    group: u32,
    #[allow(dead_code, reason = "the name is for a reader, not the pool")]
    name: String,
    block_bytes: u64,
    #[serde(flatten)]
    kind: LeafShape,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum LeafShape {
    Full,
    Window { tokens: u32 },
}

#[derive(Debug, Deserialize)]
struct Session {
    id: u32,
    tokens: TokenSource,
}

/// An arithmetic token sequence: token `i` is `first + i * step`.
#[derive(Debug, Deserialize)]
struct TokenSource {
    first: u32,
    step: u32,
    count: u32,
}

impl TokenSource {
    fn tokens(&self) -> Vec<u32> {
        (0..self.count)
            .map(|index| self.first.wrapping_add(index.wrapping_mul(self.step)))
            .collect()
    }
}

#[derive(Debug, Deserialize)]
struct Request {
    id: u32,
    session: u32,
    #[allow(dead_code, reason = "a reader's label; the plans carry the id")]
    turn: u32,
    prompt_tokens: u64,
    output_tokens: u64,
}

#[derive(Debug, Deserialize)]
struct Tick {
    at_ms: f64,
    steps: Vec<Step>,
    plans: Vec<ExpectedPlan>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Step {
    Admit {
        request: u32,
        through: u32,
    },
    Commit {
        request: u32,
        computed: u32,
        publishes: u32,
    },
    Release {
        request: u32,
    },
    LeaseDrop {
        request: u32,
    },
    SaveDone {
        request: u32,
        leaf: u32,
        pages: Vec<u32>,
    },
    LoadDone {
        /// The request the load belongs to. `finish_loads` completes every load
        /// in flight, so the driver checks the one in flight is this request's
        /// before it does.
        request: u32,
        ok: bool,
        landed: Vec<Landed>,
    },
}

#[derive(Debug, Deserialize)]
struct Landed {
    leaf: u32,
    pages: u32,
}

#[derive(Debug, Deserialize)]
struct ExpectedPlan {
    op: String,
    request: u32,
    leaf: u32,
    pages: Vec<u32>,
}

/// One plan page: `(request, leaf, page index)`.
type PlanPage = (u32, u32, u32);

// ---- reading the fixtures -------------------------------------------------

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR)
}

fn fixtures() -> Vec<(PathBuf, Fixture)> {
    let dir = fixture_dir();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|err| panic!("cannot read {}: {err}", dir.display()))
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension()? == "json").then_some(path)
        })
        .collect();
    paths.sort();
    assert!(
        !paths.is_empty(),
        "no parity fixtures under {}: check out dkv/tools/dkv-sim/testdata/parity",
        dir.display()
    );
    paths
        .into_iter()
        .map(|path| {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("cannot read {}: {err}", path.display()));
            let fixture: Fixture = serde_json::from_str(&text)
                .unwrap_or_else(|err| panic!("{} is not a fixture: {err}", path.display()));
            (path, fixture)
        })
        .collect()
}

// ---- the replay -----------------------------------------------------------

/// What one replay gathered: the per-tick plans and the per-request ones.
#[derive(Default)]
struct Gathered {
    /// `(request, leaf, page)` per fixture tick, for the ops issued at admission.
    per_tick: Vec<Plans>,
    /// `(request, leaf, page)` over the whole fixture, for saves and touches.
    acquire: BTreeSet<PlanPage>,
    touch: BTreeSet<PlanPage>,
}

#[derive(Default, Debug)]
struct Plans {
    presence: BTreeSet<PlanPage>,
    read: BTreeSet<PlanPage>,
}

/// The pages the *client* keys after a request's last commit.
#[derive(Debug, Clone, Copy, Default)]
struct Publish {
    /// The client's page count, `(computed - 1) / page_size` as the fixture
    /// states it, which is Mach's own rule once its cached depth is accounted
    /// for.
    pages: u32,
    /// Whether the request's last commit landed exactly on a page boundary. The
    /// pool then publishes one page the client never keys, because `Sim`
    /// retires a forward with the token count it covered while production
    /// retires with `request.cached`, one token behind.
    boundary: bool,
}

/// A `Sim` plus everything the comparison needs to read its plans back.
struct Driver {
    sim: Sim,
    page_size: u32,
    /// What the client keys for each request, from the fixture's commits.
    publishes: BTreeMap<u32, Publish>,
    /// Whether the boundary-page ceiling applies. Only the negative test turns
    /// it off; it exists so that test can prove the ceiling is what the
    /// comparison relies on.
    ceiling: bool,
    /// Pages the ceiling dropped, per request, so a test can assert the drop
    /// happened only where it can.
    dropped: BTreeMap<u32, usize>,
    /// Whether the save-before-evict prologue runs, and how many pages it
    /// staged. The negative test turns it off.
    prologue: bool,
    prologue_staged: usize,
    /// Wire group id to the pool's leaf id, and back.
    leaf_of: BTreeMap<u32, LeafId>,
    group_of: BTreeMap<LeafId, u32>,
    /// The chain keys of every request seen so far, so a save's or a touch's
    /// keys resolve to page indices after the request is gone.
    keys_of: HashMap<u32, Vec<PageKey>>,
    /// The request that first published a page, with the page index, so a save,
    /// which carries no request, can be attributed.
    owner: HashMap<(LeafId, u128), (u32, u32)>,
    /// Where each release's lease sits in `Sim::leases`, for `drop_lease`.
    lease_index: BTreeMap<u32, usize>,
    /// Saves already counted, so a save seen twice is one save.
    seen_saves: BTreeSet<SaveId>,
    /// Per tick, the owners whose saves a `save_done` step found in flight, and
    /// the owners it completed. A step that names one request must not complete
    /// another's saves for a page index both happen to hold, which is only
    /// observable here: everything downstream (residency, the touch a save
    /// gates) follows from which saves finished.
    seen_by_step: BTreeMap<usize, BTreeSet<u32>>,
    completed_by_step: BTreeMap<usize, BTreeSet<u32>>,
    gather: Gathered,
}

impl Driver {
    fn new(fixture: &Fixture) -> Self {
        let mut spec = TestSpec::new()
            .page_size(fixture.page_size)
            .max_seq_len(fixture.pool.max_seq_len)
            .max_batch(fixture.pool.max_batch);
        let mut leaf_of = BTreeMap::new();
        let mut group_of = BTreeMap::new();
        for (index, leaf) in fixture.leaves.iter().enumerate() {
            // `TestSpec` wants a `'static` name, and a fixture outlives the
            // spec built from it.
            let name: &'static str = Box::leak(leaf.name.clone().into_boxed_str());
            spec = match leaf.kind {
                // Every leaf is built from its bytes, never from whole MiB: a
                // window's stride need not be a multiple of one, and rounding
                // it would change the pool's page layout and every plan.
                LeafShape::Full => spec.full_bytes(name, leaf.block_bytes),
                LeafShape::Window { tokens } => spec.window_bytes(name, tokens, leaf.block_bytes),
            };
            let id = LeafId(u16::try_from(index).expect("few leaves"));
            leaf_of.insert(leaf.group, id);
            group_of.insert(id, leaf.group);
        }
        let engine_config = EngineConfig {
            // The connector-only hit mode: a device-resident page still saves
            // but serves no hit, which is what makes the pool's cache the
            // simulator's (dKV only).
            only_tier_hits: true,
            ..EngineConfig::default()
        };
        let mut sim = Sim::with_engine(spec.engine_with(fixture.pool.huge_pages, engine_config));
        sim.attach_tier();
        Self {
            sim,
            page_size: fixture.page_size,
            publishes: publishes(fixture),
            ceiling: true,
            dropped: BTreeMap::new(),
            prologue: true,
            prologue_staged: 0,
            leaf_of,
            group_of,
            keys_of: HashMap::new(),
            owner: HashMap::new(),
            lease_index: BTreeMap::new(),
            seen_saves: BTreeSet::new(),
            seen_by_step: BTreeMap::new(),
            completed_by_step: BTreeMap::new(),
            gather: Gathered::default(),
        }
    }

    fn leaf(&self, group: u32) -> Result<LeafId, String> {
        self.leaf_of
            .get(&group)
            .copied()
            .ok_or_else(|| format!("leaf {group} is not in the fixture's geometry"))
    }

    fn replay(
        &mut self,
        fixture: &Fixture,
        sequences: &BTreeMap<u32, Sequence>,
    ) -> Result<(), String> {
        for (index, tick) in fixture.ticks.iter().enumerate() {
            let mut plans = Plans::default();
            // The prologue, once per step before admission: the same pass, and
            // the same decision to run it, that production's `flush_saves`
            // makes.
            if self.prologue {
                self.prologue_staged += self.sim.eng.save_before_evict();
                // The staged saves are still in the pool's outbox: `sync` is
                // what a step does next, and it is what puts them in flight
                // where a `save_done` can complete them.
                self.sim.sync();
                self.harvest()?;
            }
            for step in &tick.steps {
                self.step(index, tick.at_ms, step, sequences, &mut plans)?;
                self.harvest()?;
            }
            self.gather.per_tick.push(plans);
        }
        Ok(())
    }

    fn step(
        &mut self,
        tick: usize,
        at_ms: f64,
        step: &Step,
        sequences: &BTreeMap<u32, Sequence>,
        plans: &mut Plans,
    ) -> Result<(), String> {
        let where_ = |what: &str| format!("tick {tick} ({at_ms} ms), {what}");
        match step {
            Step::Admit { request, through } => {
                let sequence = sequences
                    .get(request)
                    .ok_or_else(|| where_(&format!("request {request} has no token source")))?;
                let tokens = sequence.prompt();
                // The pool asks the tier exactly what `admit` will ask it; the
                // query is read-only, so asking first only observes the plan.
                let query = self
                    .sim
                    .eng
                    .tier_query(&self.sim.eng.keys_of(tokens, &[]), tokens.len());
                for ask in &query.asks {
                    let group = self.group_of[&ask.leaf];
                    for page in &ask.pages {
                        plans.presence.insert((*request, group, *page));
                    }
                }
                let id = ReqId(u64::from(*request));
                let admitted = self
                    .sim
                    .admit(id, tokens, &[], *through)
                    .map_err(|refusal| {
                        where_(&format!("request {request} refused: {refusal:?}"))
                    })?;
                // Seed the decode tokens from the source, so the pages this
                // request commits past its prompt are the chain its next turn
                // resends.
                let state = self
                    .sim
                    .reqs
                    .get_mut(&id)
                    .expect("the request was just admitted");
                state
                    .tokens
                    .extend_from_slice(&sequence.tokens[sequence.prompt..]);
                let keys = self.sim.eng.chain_keys(&state.tokens, &[], u32::MAX);
                self.keys_of.insert(*request, keys);
                if let Some(load) = &admitted.load {
                    for item in &load.items {
                        plans
                            .read
                            .insert((*request, self.group_of[&item.leaf], item.page_index));
                    }
                }
            }
            Step::Commit {
                request, computed, ..
            } => {
                let id = ReqId(u64::from(*request));
                self.sim.forward_to(id, *computed).map_err(|err| {
                    where_(&format!(
                        "request {request} cannot reach {computed}: {err:?}"
                    ))
                })?;
                self.sim.retire_all(id);
                self.record_published(*request, id, *computed)?;
            }
            Step::Release { request } => {
                let id = ReqId(u64::from(*request));
                if let Some(lease) = self.sim.release(id, Release::Finish) {
                    let index = self
                        .sim
                        .leases
                        .iter()
                        .position(|candidate| *candidate == lease)
                        .expect("the lease was just pushed");
                    self.lease_index.insert(*request, index);
                } else {
                    return Err(where_(&format!("request {request} released no lease")));
                }
            }
            Step::LeaseDrop { request } => {
                let index = self.lease_index.remove(request).ok_or_else(|| {
                    where_(&format!("request {request} drops a lease it never took"))
                })?;
                self.sim.drop_lease(index);
            }
            Step::SaveDone {
                request,
                leaf,
                pages,
            } => {
                let leaf = self.leaf(*leaf)?;
                // A save carries no request, so the owner table is what says
                // whose it is: two requests may have saves for one leaf's page
                // index in flight at once, so the step selects this request's
                // own saves and ignores the others'. Only a save the driver
                // never published is an error, because nothing can attribute it.
                let group = self.group_of[&leaf];
                let in_flight: Vec<(SaveId, u32)> = self
                    .sim
                    .saves_in_flight()
                    .iter()
                    .filter(|save| save.leaf == leaf && pages.contains(&save.page_index))
                    .map(|save| {
                        let page = save.page_index;
                        let owner_of = self
                            .owner
                            .get(&(save.leaf, save.key.0))
                            .map(|(owner, _)| *owner)
                            .ok_or_else(|| {
                                where_(&format!(
                                    "request {request}'s save_done names leaf {group} page {page}, \
                                     which no request published"
                                ))
                            })?;
                        Ok((save.id, owner_of))
                    })
                    .collect::<Result<_, String>>()?;
                let mine: BTreeSet<SaveId> = in_flight
                    .iter()
                    .filter(|(_, owner)| *owner == *request)
                    .map(|(id, _)| *id)
                    .collect();
                let seen = self.seen_by_step.entry(tick).or_default();
                let completed = self.completed_by_step.entry(tick).or_default();
                for (save, owner) in &in_flight {
                    seen.insert(*owner);
                    if mine.contains(save) {
                        completed.insert(*owner);
                    }
                }
                self.sim
                    .finish_saves_if(true, |save| mine.contains(&save.id));
            }
            Step::LoadDone {
                request,
                ok,
                landed,
            } => {
                // `finish_loads` completes every load in flight, so a second
                // request's load here would complete under this step's `ok`.
                // Zero is legitimate: the emitter writes a `load_done` for a
                // settle that had nothing to load too.
                let loading: Vec<ReqId> = self
                    .sim
                    .loads_in_flight()
                    .iter()
                    .map(|plan| plan.req)
                    .collect();
                let id = ReqId(u64::from(*request));
                if loading.len() > 1 || loading.first().is_some_and(|pending| *pending != id) {
                    return Err(where_(&format!(
                        "request {request}'s load_done finds {loading:?} in flight, and \
                         completing them all would finish another request's load"
                    )));
                }
                if *ok {
                    self.sim.finish_loads(true);
                } else {
                    let landed: Vec<(LeafId, u32)> = landed
                        .iter()
                        .map(|leaf| {
                            self.leaf_of
                                .get(&leaf.leaf)
                                .map(|id| (*id, leaf.pages))
                                .ok_or_else(|| {
                                    where_(&format!("leaf {} is not in the geometry", leaf.leaf))
                                })
                        })
                        .collect::<Result<_, _>>()?;
                    self.sim.finish_loads_short(&landed);
                }
            }
        }
        Ok(())
    }

    /// Records who published the pages `computed` tokens made complete.
    fn record_published(&mut self, request: u32, id: ReqId, computed: u32) -> Result<(), String> {
        let Some(state) = self.sim.reqs.get(&id) else {
            return Err(format!("request {request} is not live after its commit"));
        };
        let pages = computed / self.page_size;
        let keys = self.sim.eng.chain_keys(&state.tokens, &[], pages);
        for leaf in self.leaf_of.values() {
            for (page, key) in keys.iter().enumerate() {
                let page = u32::try_from(page).expect("page count fits");
                self.owner.entry((*leaf, key.0)).or_insert((request, page));
            }
        }
        self.keys_of.insert(request, keys);
        Ok(())
    }

    /// Folds whatever the pool handed out since the last call into the gathered
    /// saves.
    ///
    /// A plan this cannot resolve is an error rather than a skip: the driver
    /// records every request's chain, so a page nothing owns, or one outside the
    /// chain of the request the pool filed it under, is the drift the test
    /// exists to catch.
    fn harvest(&mut self) -> Result<(), String> {
        // Snapshot first: the pool's flight list borrows it, and the loop body
        // records what it resolves.
        let in_flight: Vec<(SaveId, LeafId, u128, u32)> = self
            .sim
            .saves_in_flight()
            .iter()
            .map(|save| (save.id, save.leaf, save.key.0, save.page_index))
            .collect();
        for (id, leaf, key, page_index) in in_flight {
            if self.seen_saves.contains(&id) {
                continue;
            }
            let Some(&(request, page)) = self.owner.get(&(leaf, key)) else {
                let group = self.group_of.get(&leaf).copied().unwrap_or(u32::MAX);
                return Err(format!(
                    "the pool saved leaf {group}'s page key {key:#x}, which no request published"
                ));
            };
            self.seen_saves.insert(id);
            let group = self.group_of[&leaf];
            if page != page_index {
                return Err(format!(
                    "the pool filed leaf {group}'s key {key:#x} as page {page_index}, but the \
                     driver recorded it as page {page} of request {request}"
                ));
            }
            if self.keys(request, page, "saved")? {
                self.gather.acquire.insert((request, group, page));
            }
        }
        for touch in self.sim.eng.take_touches() {
            let request = self.request_of(touch.req).ok_or_else(|| {
                format!(
                    "the pool touched request {}'s pages, which the fixture never admitted",
                    touch.req.0
                )
            })?;
            for (leaf, keys) in &touch.leaves {
                let group = *self.group_of.get(leaf).ok_or_else(|| {
                    format!("the pool touched leaf {leaf:?}, which is not in the geometry")
                })?;
                for key in keys {
                    let page = self.page_of(request, *key).ok_or_else(|| {
                        format!(
                            "the pool touched key {:#x} of request {request}, which is not in its \
                             chain",
                            key.0
                        )
                    })?;
                    if self.keys(request, page, "touched")? {
                        self.gather.touch.insert((request, group, page));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether the client keys page `page` of `request`, which is what makes it
    /// part of the plan.
    ///
    /// A request's last commit states how many pages the client keys. The pool
    /// publishes one page past that only when the last commit lands exactly on
    /// a page boundary, and then that page — the one at index `publish.pages`,
    /// and no other — is the pool publishing the boundary page one commit
    /// early. Every other page past the bound means the two sides really
    /// disagree, so the ceiling drops at most one page per request.
    fn keys(&mut self, request: u32, page: u32, what: &str) -> Result<bool, String> {
        let publish = self.publishes.get(&request).copied().unwrap_or_default();
        if page < publish.pages {
            return Ok(true);
        }
        if publish.boundary && self.ceiling && page == publish.pages {
            *self.dropped.entry(request).or_default() += 1;
            return Ok(false);
        }
        let why = match (publish.boundary, self.ceiling) {
            (false, _) => "",
            (true, true) => ", and the ceiling drops only its boundary page",
            (true, false) => " (and the boundary-page ceiling is off)",
        };
        Err(format!(
            "the pool {what} page {page} of request {request}, but the client keys only {} \
             pages for it{why}",
            publish.pages
        ))
    }

    fn request_of(&self, id: ReqId) -> Option<u32> {
        let request = u32::try_from(id.0).ok()?;
        self.keys_of.contains_key(&request).then_some(request)
    }

    fn page_of(&self, request: u32, key: PageKey) -> Option<u32> {
        let keys = self.keys_of.get(&request)?;
        let index = keys.iter().position(|candidate| *candidate == key)?;
        Some(u32::try_from(index).expect("page count fits"))
    }
}

// ---- the test -------------------------------------------------------------

#[test]
fn every_fixture_replays_to_its_plans() {
    for (path, fixture) in fixtures() {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("<fixture>");
        let check = |what: &str, result: Result<(), String>| {
            if let Err(err) = result {
                panic!("{name}: {what}: {err}");
            }
        };
        check(
            "format",
            (fixture.schema == "dkv-sim-parity/v3")
                .then_some(())
                .ok_or_else(|| format!("schema is {:?}", fixture.schema)),
        );
        // The fixture's tail is exactly one pass for the queue lane, so a
        // simulator that drains a different number of pages per tick compares
        // its pass against Mach's and fails for the wrong reason.
        assert_eq!(
            fixture.pool.save_evict_budget, SAVE_BUDGET_PER_LEAF,
            "{name}: the simulator drains {} page(s) per leaf per tick, Mach stages \
             {SAVE_BUDGET_PER_LEAF}",
            fixture.pool.save_evict_budget
        );
        assert!(
            !fixture.regime.is_empty(),
            "{name}: a fixture must say what regime it is valid in"
        );

        let sequences = sequences(&fixture);
        let mut driver = Driver::new(&fixture);
        check("replay", driver.replay(&fixture, &sequences));
        check(
            "pool",
            driver
                .sim
                .check()
                .map_err(|violation| format!("the pool's invariants broke: {violation:?}")),
        );
        // A comparison of empty sets everywhere would pass by doing nothing, so
        // every op must be exercised by every fixture.
        let presence_pages: usize = driver
            .gather
            .per_tick
            .iter()
            .map(|p| p.presence.len())
            .sum();
        let read_pages: usize = driver.gather.per_tick.iter().map(|p| p.read.len()).sum();
        assert!(
            presence_pages > 0 && read_pages > 0,
            "{name}: nothing to compare: {presence_pages} presence, {read_pages} read pages"
        );
        assert!(
            !driver.gather.acquire.is_empty() && !driver.gather.touch.is_empty(),
            "{name}: nothing to compare: {} saved and {} touched pages",
            driver.gather.acquire.len(),
            driver.gather.touch.len()
        );
        check(
            "presence and load",
            compare_per_tick(&fixture, &driver.gather),
        );
        check(
            "acquire",
            compare_set("acquire", &driver.gather.acquire, &fixture),
        );
        check(
            "touch",
            compare_set("touch", &driver.gather.touch, &fixture),
        );
        // The ceiling may only drop the boundary page of a request whose last
        // commit lands on a page boundary. Anything else means the comparison
        // is hiding a real difference.
        for (request, publish) in &driver.publishes {
            let dropped = driver.dropped.get(request).copied().unwrap_or(0);
            if publish.boundary {
                assert!(
                    dropped > 0,
                    "{name}: request {request} ends on a page boundary, so the pool publishes a \
                     page the client never keys, and nothing dropped it"
                );
            } else {
                assert_eq!(
                    dropped, 0,
                    "{name}: request {request} does not end on a page boundary, so it has no \
                     boundary page to drop"
                );
            }
        }
    }
}

/// The save-before-evict prologue is what saves a released request's unsaved
/// window tail, so a fixture whose tail is only rescued there must fail without
/// it.
///
/// This is the negative half of the queue coverage: `every_fixture_replays_to_its_
/// plans` proves the two sides agree with the pass on, and this proves the pass
/// is why they agree rather than a comparison that would pass anyway.
#[test]
fn the_save_before_evict_prologue_is_load_bearing() {
    let mut queued = 0;
    for (path, fixture) in fixtures() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.contains("queue") {
            continue;
        }
        queued += 1;
        let sequences = sequences(&fixture);
        // With the pass on, the pool stages pages it could only have got from
        // an eviction the client cannot see.
        let mut driver = Driver::new(&fixture);
        driver
            .replay(&fixture, &sequences)
            .unwrap_or_else(|err| panic!("{name}: the fixture must replay: {err}"));
        assert!(
            driver.prologue_staged > 0,
            "{name}: the pool staged nothing save-before-evict, so no released tail needed rescuing"
        );
        let mut without = Driver::new(&fixture);
        without.prologue = false;
        let outcome = without
            .replay(&fixture, &sequences)
            .and_then(|()| compare_set("acquire", &without.gather.acquire, &fixture));
        assert!(
            outcome.is_err(),
            "{name}: the fixture still replays without the save-before-evict prologue, so it does \
             not cover the queue"
        );
        assert_eq!(
            without.prologue_staged, 0,
            "a run without the prologue must stage nothing"
        );
    }
    assert!(queued > 0, "no queue fixture to check the prologue against");
}

/// The pages the client keys for each request, from the fixture's own commits.
///
/// The last commit is the one that counts: it is where the pool publishes a
/// page the client never keys, and only when it lands exactly on a page
/// boundary.
fn publishes(fixture: &Fixture) -> BTreeMap<u32, Publish> {
    let mut keyed: BTreeMap<u32, Publish> = BTreeMap::new();
    for tick in &fixture.ticks {
        for step in &tick.steps {
            if let Step::Commit {
                request,
                computed,
                publishes,
            } = step
            {
                keyed.insert(
                    *request,
                    Publish {
                        pages: *publishes,
                        boundary: computed % fixture.page_size == 0,
                    },
                );
            }
        }
    }
    keyed
}

/// One request's sequence and where its prompt ends.
struct Sequence {
    /// Every token the request will ever cover, prompt and decode.
    tokens: Vec<u32>,
    prompt: usize,
}

impl Sequence {
    fn prompt(&self) -> &[u32] {
        &self.tokens[..self.prompt]
    }
}

/// Every request's sequence, from its session's token source.
///
/// The whole sequence is taken up front, not just the prompt: `Sim` would
/// otherwise invent a request's decode tokens, and then the next turn's prompt
/// — which in the trace is a continuation of the same chain — would hash those
/// pages to different keys, and no shared page could ever hit. One source per
/// session is exactly what makes the two sides derive one chain.
fn sequences(fixture: &Fixture) -> BTreeMap<u32, Sequence> {
    let sources: BTreeMap<u32, Vec<u32>> = fixture
        .sessions
        .iter()
        .map(|session| (session.id, session.tokens.tokens()))
        .collect();
    fixture
        .requests
        .iter()
        .map(|request| {
            let source = sources
                .get(&request.session)
                .unwrap_or_else(|| panic!("request {} names no session", request.id));
            let prompt = usize::try_from(request.prompt_tokens).expect("prompt fits");
            let length = usize::try_from(request.prompt_tokens + request.output_tokens)
                .expect("sequence fits");
            assert!(
                length <= source.len(),
                "request {} needs {length} tokens from a {} token source",
                request.id,
                source.len()
            );
            assert!(prompt > 0, "request {} has an empty prompt", request.id);
            (
                request.id,
                Sequence {
                    tokens: source[..length].to_vec(),
                    prompt,
                },
            )
        })
        .collect()
}

fn expected(tick: &Tick, op: &str, request: Option<u32>) -> BTreeSet<PlanPage> {
    tick.plans
        .iter()
        .filter(|plan| plan.op == op && request.is_none_or(|id| plan.request == id))
        .flat_map(|plan| {
            plan.pages
                .iter()
                .map(move |page| (plan.request, plan.leaf, *page))
        })
        .collect()
}

fn compare_per_tick(fixture: &Fixture, gathered: &Gathered) -> Result<(), String> {
    for (index, tick) in fixture.ticks.iter().enumerate() {
        let plans = gathered.per_tick.get(index).ok_or_else(|| {
            format!(
                "tick {index} produced no plans: the replay ran {} ticks",
                gathered.per_tick.len()
            )
        })?;
        for op in ["presence", "read"] {
            let want = expected(tick, op, None);
            let got = match op {
                "presence" => &plans.presence,
                _ => &plans.read,
            };
            if want != *got {
                return Err(describe(op, &format!("tick {index}"), got, &want));
            }
        }
    }
    Ok(())
}

fn compare_set(op: &str, got: &BTreeSet<PlanPage>, fixture: &Fixture) -> Result<(), String> {
    let want: BTreeSet<PlanPage> = fixture
        .ticks
        .iter()
        .flat_map(|tick| expected(tick, op, None))
        .collect();
    if want != *got {
        return Err(describe(op, "the whole fixture", got, &want));
    }
    Ok(())
}

fn describe(op: &str, where_: &str, got: &BTreeSet<PlanPage>, want: &BTreeSet<PlanPage>) -> String {
    let missing: Vec<&PlanPage> = want.difference(got).collect();
    let extra: Vec<&PlanPage> = got.difference(want).collect();
    format!(
        "{op} plans differ over {where_}: {} missing from the {op} set (dkv-sim has them), \
         {} extra (the pool has them)",
        summarize(&missing),
        summarize(&extra)
    )
}

/// A few pages from each leaf, so a failure names what drifted without printing
/// thousands of tuples.
fn summarize(pages: &[&PlanPage]) -> String {
    if pages.is_empty() {
        return "none".to_owned();
    }
    let mut by_request: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
    for (request, leaf, page) in pages {
        by_request.entry((*request, *leaf)).or_default().push(*page);
    }
    let mut parts = Vec::new();
    for ((request, leaf), mut indices) in by_request {
        indices.sort_unstable();
        let shown: Vec<String> = indices.iter().take(8).map(u32::to_string).collect();
        let more = if indices.len() > shown.len() {
            format!("+{} more", indices.len() - shown.len())
        } else {
            String::new()
        };
        parts.push(format!(
            "request {request} leaf {leaf}: [{}]{}",
            shown.join(", "),
            if more.is_empty() {
                String::new()
            } else {
                format!(" {more}")
            }
        ));
    }
    format!("{} page(s): {}", pages.len(), parts.join("; "))
}

/// The fixtures must stay small enough to be readable in a diff, and each must
/// declare the profile it was emitted from.
#[test]
fn the_fixture_set_names_what_it_covers() {
    let names: Vec<String> = fixtures()
        .iter()
        .map(|(path, fixture)| {
            let name = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .expect("a file name");
            assert!(
                name.starts_with(fixture.profile.as_str()),
                "a fixture's file name must name its profile: {name} vs {}",
                fixture.profile
            );
            fixture.profile.clone()
        })
        .collect();
    assert!(
        names.iter().any(|name| name.starts_with("llama")),
        "a Full-only model must be covered: {names:?}"
    );
    assert!(
        names.iter().any(|name| name.starts_with("gemma")),
        "a Full plus window model must be covered: {names:?}"
    );
    assert!(
        names.iter().any(|name| name.starts_with("deepseek")),
        "a multi-full model must be covered: {names:?}"
    );
    // A page stride that is not a whole number of MiB must be covered too: the
    // MiB-taking `TestSpec::window` cannot express it, so the fixture is what
    // keeps `TestSpec::window_bytes` honest.
    let odd_stride = fixtures().iter().any(|(_, fixture)| {
        fixture.leaves.iter().any(|leaf| {
            matches!(leaf.kind, LeafShape::Window { .. }) && leaf.block_bytes % (1 << 20) != 0
        })
    });
    assert!(
        odd_stride,
        "a window leaf whose stride is not a whole number of MiB must be covered"
    );
}

// ---- the one shape no emitted fixture can reach ---------------------------

/// A schedule whose requests end exactly on a page boundary.
///
/// This is the only shape in which the pool publishes a page the client never
/// keys: at a commit of `L` tokens the pool publishes `L / page_size` pages and
/// the client keys `(L - 1) / page_size`, and the two differ only when `L` is a
/// multiple of the page size. Every later commit publishes that page again with
/// both sides agreeing, so it is unmatched only for a request's *last* commit.
///
/// The workload generator cannot emit such a request: it floors the output
/// length at `MIN_OUTPUT_TOKENS` (1), so a request always crosses the next page
/// boundary after its last page-aligned prefill chunk. So the ceiling the
/// comparison applies has no checked-in fixture that needs it, and this
/// schedule proves the ceiling is what keeps that harness artifact out of the
/// plans — see `the_publishes_ceiling_drops_the_pools_boundary_page`.
fn boundary_fixture() -> Fixture {
    let page_size = 128;
    let prompt = 8192;
    let pages: Vec<u32> = (0..63).collect();
    let mut sessions = Vec::new();
    let mut requests = Vec::new();
    let mut ticks = Vec::new();
    for session in 0..2_u32 {
        let request = session;
        sessions.push(Session {
            id: session,
            tokens: TokenSource {
                first: 1 + session * prompt,
                step: 1,
                count: prompt,
            },
        });
        requests.push(Request {
            id: request,
            session,
            turn: 0,
            prompt_tokens: u64::from(prompt),
            output_tokens: 0,
        });
        let at_ms = f64::from(session) * 3000.0;
        ticks.push(Tick {
            at_ms,
            steps: vec![
                Step::Admit {
                    request,
                    through: prompt,
                },
                Step::Commit {
                    request,
                    computed: prompt,
                    publishes: 63,
                },
                Step::Release { request },
                Step::LeaseDrop { request },
            ],
            plans: vec![ExpectedPlan {
                op: "presence".to_owned(),
                request,
                leaf: 1,
                pages: pages.clone(),
            }],
        });
        // The saves register and the release's touch leaves in the next step,
        // which is what the fixture describes as one more tick. The boundary
        // page is completed too: it is the pool's, and the ceiling is what
        // keeps it out of the comparison.
        let mut saved = pages.clone();
        saved.push(63);
        ticks.push(Tick {
            at_ms: at_ms + 30.0,
            steps: vec![Step::SaveDone {
                request,
                leaf: 1,
                pages: saved,
            }],
            plans: vec![
                ExpectedPlan {
                    op: "acquire".to_owned(),
                    request,
                    leaf: 1,
                    pages: pages.clone(),
                },
                ExpectedPlan {
                    op: "touch".to_owned(),
                    request,
                    leaf: 1,
                    pages: pages.clone(),
                },
            ],
        });
    }
    Fixture {
        schema: "dkv-sim-parity/v3".to_owned(),
        profile: "llama-3.1-8b".to_owned(),
        page_size,
        regime: vec![
            "synthetic: two serial requests of 8,192 tokens with no decode, so each ends on a page \
             boundary"
                .to_owned(),
        ],
        pool: Pool {
            huge_pages: 512,
            max_seq_len: 16384,
            max_batch: 1,
            save_evict_budget: SAVE_BUDGET_PER_LEAF,
        },
        leaves: vec![Leaf {
            group: 1,
            name: "g0.full".to_owned(),
            block_bytes: 4_194_304,
            kind: LeafShape::Full,
        }],
        sessions,
        requests,
        ticks,
    }
}

/// The ceiling drops the pool's boundary page, and nothing else does.
///
/// Without it this schedule fails: the pool saves and touches a 64th page that
/// the client never keys, which is `Sim` retiring a forward with the token count
/// it covered while production retires with `request.cached`, one token behind.
#[test]
fn the_publishes_ceiling_drops_the_pools_boundary_page() {
    let fixture = boundary_fixture();
    let sequences = sequences(&fixture);
    let mut driver = Driver::new(&fixture);
    driver
        .replay(&fixture, &sequences)
        .unwrap_or_else(|err| panic!("the boundary fixture must replay: {err}"));
    compare_per_tick(&fixture, &driver.gather).expect("presence and load");
    compare_set("acquire", &driver.gather.acquire, &fixture).expect("acquire");
    compare_set("touch", &driver.gather.touch, &fixture).expect("touch");
    assert_eq!(
        driver.dropped.len(),
        2,
        "both requests end on a page boundary, so both must lose one"
    );

    let mut open = Driver::new(&fixture);
    open.ceiling = false;
    let error = open
        .replay(&fixture, &sequences)
        .expect_err("without the ceiling the pool's boundary page has no client counterpart");
    assert!(
        error.contains("page 63") && error.contains("boundary-page ceiling is off"),
        "the failure must name the boundary page: {error}"
    );
}

/// A plan past the pages the client keys fails unless the request ended on a
/// page boundary.
///
/// This is the strict half of the ceiling: a page the client never keys is only
/// explicable by the harness's boundary page, and any other one has to fail the
/// comparison rather than be filtered out.
#[test]
fn a_page_past_what_the_client_keys_fails() {
    let mut fixture = boundary_fixture();
    for tick in &mut fixture.ticks {
        for step in &mut tick.steps {
            if let Step::Commit {
                computed,
                publishes,
                ..
            } = step
            {
                // One token short of a page boundary, and one page short of what
                // the pool publishes: the request does not end on the boundary,
                // so nothing explains the page the pool saves.
                *computed -= 1;
                *publishes -= 1;
            }
        }
    }
    let sequences = sequences(&fixture);
    let mut driver = Driver::new(&fixture);
    let error = driver
        .replay(&fixture, &sequences)
        .expect_err("a page past the client's bound must fail");
    assert!(
        error.contains("but the client keys only 62 pages") && !error.contains("ceiling is off"),
        "the failure must say the bound was exceeded, not that the ceiling was off: {error}"
    );
}

/// The ceiling drops the boundary page, and nothing past it.
///
/// A boundary request may lose exactly one page. A pool that published two
/// pages past what the client keys must still fail, or the comparison would be
/// blind to a disagreement of any size as long as the request ended on a page
/// boundary.
#[test]
fn the_boundary_ceiling_drops_one_page_and_no_more() {
    let mut fixture = boundary_fixture();
    for tick in &mut fixture.ticks {
        for step in &mut tick.steps {
            if let Step::Commit { publishes, .. } = step {
                // Two pages past the client's bound, with the commit still on a
                // page boundary: the request keeps its boundary page, and the
                // page after it has no counterpart.
                *publishes -= 2;
            }
        }
    }
    let sequences = sequences(&fixture);
    let mut driver = Driver::new(&fixture);
    let error = driver
        .replay(&fixture, &sequences)
        .expect_err("a second page past the client's bound must fail");
    assert!(
        error.contains("page 62")
            && error.contains("the client keys only 61 pages")
            && error.contains("drops only its boundary page"),
        "the failure must name the page past the one the ceiling allows: {error}"
    );
}

/// A `save_done` completes only its own request's saves.
///
/// A save carries no request, and two live requests can have saves for one
/// leaf's page index in flight together, so the step selects by owner as well as
/// by page set. Selecting by page index alone would complete the other request's
/// save under this one's name.
#[test]
fn two_requests_saving_one_leaf_do_not_complete_each_others_saves() {
    // Both sessions are live at once, so both have saves for leaf 1 pages
    // 0..63 in flight when the first `save_done` arrives. Selecting by page
    // index alone would complete the wrong request's saves, or fail on them.
    let fixture = overlapping_saves_fixture();
    let sequences = sequences(&fixture);
    let mut driver = Driver::new(&fixture);
    driver
        .replay(&fixture, &sequences)
        .unwrap_or_else(|err| panic!("the fixture must replay: {err}"));
    compare_per_tick(&fixture, &driver.gather).expect("presence and load");
    compare_set("acquire", &driver.gather.acquire, &fixture).expect("acquire");
    compare_set("touch", &driver.gather.touch, &fixture).expect("touch");
    assert_eq!(
        driver.dropped.len(),
        2,
        "each request's boundary page is dropped once"
    );
    // Both requests' saves for leaf 1 pages 0..63 are in flight when the first
    // `save_done` arrives, and each step completes only its own request's. A
    // selection that went by page index would complete both here, which is
    // invisible in the plans and visible in this record: the second request's
    // saves would register a step early, and everything residency drives —
    // whether its next turn's presence finds them, and the touch those saves
    // gate — follows from that.
    let seen = |tick: usize| driver.seen_by_step.get(&tick).cloned().unwrap_or_default();
    let completed = |tick: usize| {
        driver
            .completed_by_step
            .get(&tick)
            .cloned()
            .unwrap_or_default()
    };
    let both: BTreeSet<u32> = [0, 1].into_iter().collect();
    assert_eq!(
        seen(1),
        both,
        "the fixture is only a test of ownership if one step can see both requests' saves"
    );
    assert_eq!(
        completed(1),
        BTreeSet::from([0]),
        "request 0's save_done completed request 1's saves too"
    );
    assert_eq!(
        completed(2),
        BTreeSet::from([1]),
        "request 1's save_done completed the wrong saves"
    );
}

/// Two sessions' `boundary` schedules overlapped: both admit together, so both
/// have saves for the same leaf page indices in flight at once.
fn overlapping_saves_fixture() -> Fixture {
    let page_size = 128;
    let prompt = 8192;
    let pages: Vec<u32> = (0..63).collect();
    let mut saved = pages.clone();
    saved.push(63);
    let mut sessions = Vec::new();
    let mut requests = Vec::new();
    for session in 0..2_u32 {
        sessions.push(Session {
            id: session,
            tokens: TokenSource {
                first: 1 + session * prompt,
                step: 1,
                count: prompt,
            },
        });
        requests.push(Request {
            id: session,
            session,
            turn: 0,
            prompt_tokens: u64::from(prompt),
            output_tokens: 0,
        });
    }
    let presence = |request: u32, pages: &Vec<u32>| ExpectedPlan {
        op: "presence".to_owned(),
        request,
        leaf: 1,
        pages: pages.clone(),
    };
    let plan = |op: &str, request: u32, pages: &Vec<u32>| ExpectedPlan {
        op: op.to_owned(),
        request,
        leaf: 1,
        pages: pages.clone(),
    };
    let ticks = vec![
        Tick {
            at_ms: 0.0,
            steps: vec![
                Step::Admit {
                    request: 0,
                    through: prompt,
                },
                Step::Admit {
                    request: 1,
                    through: prompt,
                },
                Step::Commit {
                    request: 0,
                    computed: prompt,
                    publishes: 63,
                },
                Step::Commit {
                    request: 1,
                    computed: prompt,
                    publishes: 63,
                },
            ],
            plans: vec![presence(0, &pages), presence(1, &pages)],
        },
        Tick {
            at_ms: 30.0,
            steps: vec![
                Step::Release { request: 0 },
                Step::LeaseDrop { request: 0 },
                Step::SaveDone {
                    request: 0,
                    leaf: 1,
                    pages: saved.clone(),
                },
            ],
            plans: vec![plan("acquire", 0, &pages), plan("touch", 0, &pages)],
        },
        Tick {
            at_ms: 60.0,
            steps: vec![
                Step::Release { request: 1 },
                Step::LeaseDrop { request: 1 },
                Step::SaveDone {
                    request: 1,
                    leaf: 1,
                    pages: saved,
                },
            ],
            plans: vec![plan("acquire", 1, &pages), plan("touch", 1, &pages)],
        },
    ];
    Fixture {
        schema: "dkv-sim-parity/v3".to_owned(),
        profile: "llama-3.1-8b".to_owned(),
        page_size,
        regime: vec![
            "synthetic: two sessions live at once, each ending on a page boundary".to_owned(),
        ],
        pool: Pool {
            huge_pages: 512,
            max_seq_len: 16384,
            max_batch: 2,
            save_evict_budget: SAVE_BUDGET_PER_LEAF,
        },
        leaves: vec![Leaf {
            group: 1,
            name: "g0.full".to_owned(),
            block_bytes: 4_194_304,
            kind: LeafShape::Full,
        }],
        sessions,
        requests,
        ticks,
    }
}
