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
//! Host cost of the KV pool on branch-shaped traffic.
//!
//! `pool_host_cost` admits prompts that share one prefix level, so its radix
//! tree is shallow. The work of the Jenga pool's tree policy (depth-first
//! branch eviction, deepest-first release, branch-point checkpoints,
//! retire-time dedup, lazy demotion of lost prefixes) is in deeper and wider
//! trees. Each scenario here drives [`Engine`] the way that bench does, at
//! 90% of the pool cached, and reports the same four operations:
//!
//! - `shared_system`: a few long system prompts, each with many short user
//!   turns hanging below it.
//! - `multi_turn`: conversations whose turn extends the last one, including
//!   the tokens it generated, so a hit is a long chain and every retire
//!   dedups the pages the previous turn published.
//! - `agent_fork`: tasks with a trunk, a few middles below it and a unique
//!   tail, with a spread of output lengths so release order varies.
//! - `image_chat` and `image_qa`: image traffic on a plan with the embedding
//!   leaf, so cached images compete with cached KV. Each row also prints how
//!   the images fared.
//!
//! `ramp` and `age` run agent sessions on a disaggregated decode replica with
//! import reuse, compaction off and on. `ramp` warms at a few rows, then asks
//! for twice as many. `age` starts a fresh replica shaped as the GPU A/B's
//! (611 huge pages, 64 rows, `DSpark` drafts) under the think-time workload,
//! each turn routed to any of four replicas, for 70 minutes of benchmark
//! levels with idle gaps, and prints how the pool fills and fragments; it runs
//! only when the filter names it (`age`), as it takes minutes.
//!
//! Two further arms are not request streams: `evict_wide` times one admission
//! that evicts half of a cached tree of 8 or 128 branches (microseconds per
//! evicted page), and `lookup` times `hit_pages` and `chain_keys` alone at 4K
//! to 32K tokens, with no allocation.
//!
//! There are no gates: absolute times depend on the machine. Compare two refs
//! with `tools/kv-bench-compare`, which takes `--json`.
//!
//! ```text
//! cargo bench -p engine-kv --bench pool_shapes [-- [--json PATH] [filter]]
//! ```
//!
//! `filter` keeps the rows whose `scenario plan` name contains it, such as
//! `multi_turn` or `qwen`. About 30 s. Run without `--bench`
//! (`cargo test --benches`) it is a smoke test: a small pool, a few
//! admissions, the invariant check, no timing.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{collections::HashMap, time::Instant};

use engine_kv::pool::{
    AdmitCtx, Demand, Engine, EngineConfig, KvSpec, LeafKind, Refusal, Release, ReqId,
    check_invariants,
    geometry::Plan,
    recurrent::{Phase, Stamp},
    spec::LeafClass,
    testing::gen_tokens,
};

mod common;
use common::{
    Model, OPS, Records, Samples, fresh_admit, has_images, huge_per_request, hybrid_models,
    import_and_finish, models, ops, plan_for, probe_plan, qwen38_images, stat,
};

/// Cached share of the pool: the seated rows hold the rest.
const SHARE: f64 = 0.9;
const ROUNDS: usize = 5;
/// A bound on the warm-up, which a scenario that never fills the pool would
/// otherwise run forever.
const WARM_UP_STEPS: u32 = 2_000_000;
const ADMITS_PER_ROUND: usize = 150;

/// A request the scenario wants admitted: its prompt, how many tokens it
/// generates before it finishes, and the images its prompt holds.
struct Req {
    tokens: Vec<u32>,
    output: u32,
    images: Vec<Image>,
}

/// An image in a prompt: its content key, its first token, and its rows, one
/// a token.
#[derive(Clone, Copy)]
struct Image {
    key: i64,
    start: u32,
    rows: u32,
}

trait Scenario {
    fn name(&self) -> &'static str;
    /// Whether the requests hold images, which only a plan with the
    /// embedding leaf caches.
    fn images(&self) -> bool {
        false
    }
    /// Tokens of an average request, prompt and output, to size the rows.
    fn mean_tokens(&self) -> u32;
    fn next(&mut self, id: ReqId) -> Req;
    /// A request finished; `tokens` are its prompt and what it generated.
    fn finished(&mut self, _id: ReqId, _tokens: &[u32]) {}
    /// The pool refused the request [`Scenario::next`] made for `id`: it was
    /// never admitted and the scenario may offer its turn again.
    fn refused(&mut self, _id: ReqId) {}
    /// The engine config a harness sending this traffic would run with.
    fn engine_config(&self) -> EngineConfig {
        EngineConfig::default()
    }
    /// One decode step passed: a scenario with think time keeps its clock.
    fn tick(&mut self) {}
    /// Whether a request is waiting to be offered: a scenario with think time
    /// leaves rows empty while every session is still thinking.
    fn waiting(&self) -> bool {
        true
    }
    /// The share of full load the client offers from now on.
    fn set_load(&mut self, _share: f64) {}
}

/// Tokens taken off each request's own part, so prompts and turns end off a
/// page boundary as production ones do. A page-aligned prompt's deepest rung
/// is its aligned-end one, which demotes nothing: with only aligned prompts a
/// hybrid plan would never run the ladder prune nearly every production prompt
/// runs.
const OFF_PAGE: usize = 37;

const SYSTEMS: u64 = 4;
const SYSTEM_TOKENS: usize = 8192;
const USER_TOKENS: usize = 1024;

struct SharedSystem {
    systems: Vec<Vec<u32>>,
}

impl SharedSystem {
    fn new() -> Self {
        Self {
            systems: (0..SYSTEMS)
                .map(|s| gen_tokens(10 + s, SYSTEM_TOKENS))
                .collect(),
        }
    }
}

impl Scenario for SharedSystem {
    fn name(&self) -> &'static str {
        "shared_system"
    }

    fn mean_tokens(&self) -> u32 {
        (SYSTEM_TOKENS + USER_TOKENS) as u32 + 256
    }

    fn next(&mut self, id: ReqId) -> Req {
        let mut tokens = self.systems[(id.0 % SYSTEMS) as usize].clone();
        tokens.extend(gen_tokens(1_000_000 + id.0, USER_TOKENS - OFF_PAGE));
        Req {
            tokens,
            output: 256,
            images: Vec::new(),
        }
    }
}

const TRUNKS: u64 = 4;
const TRUNK_TOKENS: usize = 6144;
const MIDS: u64 = 3;
const MID_TOKENS: usize = 1024;
const TAIL_TOKENS: usize = 512;

struct AgentFork {
    trunks: Vec<Vec<u32>>,
    mids: Vec<Vec<u32>>,
}

impl AgentFork {
    fn new() -> Self {
        Self {
            trunks: (0..TRUNKS)
                .map(|t| gen_tokens(20 + t, TRUNK_TOKENS))
                .collect(),
            mids: (0..TRUNKS * MIDS)
                .map(|m| gen_tokens(100 + m, MID_TOKENS))
                .collect(),
        }
    }
}

impl Scenario for AgentFork {
    fn name(&self) -> &'static str {
        "agent_fork"
    }

    fn mean_tokens(&self) -> u32 {
        (TRUNK_TOKENS + MID_TOKENS + TAIL_TOKENS) as u32 + 288
    }

    fn next(&mut self, id: ReqId) -> Req {
        let trunk = id.0 % TRUNKS;
        let mid = trunk * MIDS + (id.0 / TRUNKS) % MIDS;
        let mut tokens = self.trunks[trunk as usize].clone();
        tokens.extend(&self.mids[mid as usize]);
        tokens.extend(gen_tokens(2_000_000 + id.0, TAIL_TOKENS - OFF_PAGE));
        Req {
            tokens,
            // 64 to 512 tokens, so requests of one trunk finish out of order.
            output: 64 + (id.0.wrapping_mul(37) % 8) as u32 * 64,
            images: Vec::new(),
        }
    }
}

const FIRST_TURN_TOKENS: usize = 2048;
const FOLLOW_UP_TOKENS: usize = 512;
/// Not a whole number of pages, so a turn ends inside a page.
const TURN_OUTPUT: u32 = 300;
const MAX_TURNS: u32 = 8;
/// Conversations per seated row. The cache holds about nine rows of requests,
/// and a working set cycling through more than it holds hits nothing under LRU;
/// four rows of histories fit, and the ones replaced after `MAX_TURNS` supply
/// the evictions.
const CONVERSATIONS_PER_ROW: usize = 4;

#[derive(Default)]
struct Conversation {
    history: Vec<u32>,
    turns: u32,
    busy: bool,
    /// The image the first turn sent, which every later turn sends again.
    image: Option<Image>,
}

/// The system prompt every image conversation shares, so the image below it
/// is what each conversation adds.
const IMAGE_SYSTEM_TOKENS: usize = 1024;
/// Rows of the images the image scenarios send, picked by key: a spread of
/// sizes, so an image takes two to thirteen 128-row pages.
const IMAGE_ROWS: [u32; 4] = [256, 576, 1024, 1600];

fn image_rows(key: i64) -> u32 {
    IMAGE_ROWS[key.unsigned_abs() as usize % IMAGE_ROWS.len()]
}

/// An image's tokens: its key salts them, as the media hash salts the
/// image's placeholder tokens, so two images never share a KV prefix.
fn image_tokens(key: i64) -> Vec<u32> {
    gen_tokens(5_000_000 + key.unsigned_abs(), image_rows(key) as usize)
}

fn mean_image_rows() -> u32 {
    IMAGE_ROWS.iter().sum::<u32>() / IMAGE_ROWS.len() as u32
}

/// Tokens of a turn's visible answer as a re-rendering harness sends it back:
/// shorter than what was generated, and not the same tokens.
const RENDERED_ANSWER_TOKENS: usize = 64;

struct MultiTurn {
    conversations: Vec<Conversation>,
    cursor: usize,
    seed: u64,
    /// Each offered turn's conversation, its prompt length, and the history
    /// length before the turn (0 for a new conversation).
    in_flight: HashMap<ReqId, (usize, usize, usize)>,
    /// The harness strips the reasoning and re-renders the answer, so the
    /// next turn diverges from the generated tokens right after the prompt
    /// end, as with the `DeepSeek` and Qwen chat templates.
    rethink: bool,
    /// For image chat, the shared system prompt each conversation's first
    /// turn starts with, followed by a new image.
    system: Option<Vec<u32>>,
    next_image: i64,
}

impl MultiTurn {
    fn new(rows: usize, rethink: bool) -> Self {
        Self {
            conversations: (0..rows * CONVERSATIONS_PER_ROW)
                .map(|_| Conversation::default())
                .collect(),
            cursor: 0,
            seed: if rethink { 4_000_000 } else { 3_000_000 },
            in_flight: HashMap::new(),
            rethink,
            system: None,
            next_image: 0,
        }
    }

    /// Re-rendered conversations whose first turn sends an image below a
    /// shared system prompt, as a chat client resends the image every turn.
    fn with_images(rows: usize) -> Self {
        Self {
            seed: 6_000_000,
            system: Some(gen_tokens(30, IMAGE_SYSTEM_TOKENS)),
            ..Self::new(rows, true)
        }
    }
}

impl Scenario for MultiTurn {
    fn name(&self) -> &'static str {
        match (self.system.is_some(), self.rethink) {
            (true, _) => "image_chat",
            (false, true) => "multi_rethink",
            (false, false) => "multi_turn",
        }
    }

    fn images(&self) -> bool {
        self.system.is_some()
    }

    fn mean_tokens(&self) -> u32 {
        let turns = MAX_TURNS as usize / 2;
        let opening = if self.images() {
            IMAGE_SYSTEM_TOKENS as u32 + mean_image_rows()
        } else {
            0
        };
        (FIRST_TURN_TOKENS + turns * (FOLLOW_UP_TOKENS + TURN_OUTPUT as usize)) as u32
            + TURN_OUTPUT
            + opening
    }

    fn next(&mut self, id: ReqId) -> Req {
        let n = self.conversations.len();
        // Seated rows are fewer than conversations, so one is always idle.
        let idx = (0..n)
            .map(|k| (self.cursor + k) % n)
            .find(|&i| !self.conversations[i].busy)
            .expect("more conversations than rows");
        self.cursor = (idx + 1) % n;
        self.seed += 1;
        let c = &mut self.conversations[idx];
        let mut before = c.history.len();
        if c.turns == 0 || c.turns >= MAX_TURNS {
            before = 0;
            c.history.clear();
            c.image = None;
            if let Some(system) = &self.system {
                let key = self.next_image;
                self.next_image += 1;
                c.history.extend(system);
                c.image = Some(Image {
                    key,
                    start: system.len() as u32,
                    rows: image_rows(key),
                });
                c.history.extend(image_tokens(key));
            }
            c.history
                .extend(gen_tokens(self.seed, FIRST_TURN_TOKENS - OFF_PAGE));
            c.turns = 0;
        } else {
            c.history
                .extend(gen_tokens(self.seed, FOLLOW_UP_TOKENS - OFF_PAGE));
        }
        c.turns += 1;
        c.busy = true;
        self.in_flight.insert(id, (idx, c.history.len(), before));
        Req {
            tokens: c.history.clone(),
            output: TURN_OUTPUT,
            images: c.image.into_iter().collect(),
        }
    }

    fn finished(&mut self, id: ReqId, tokens: &[u32]) {
        let (idx, prompt, _) = self.in_flight.remove(&id).expect("admitted");
        self.seed += 1;
        let c = &mut self.conversations[idx];
        if self.rethink {
            // The next turn keeps the prompt and a re-rendered answer, so it
            // diverges from the generated tokens at the prompt end.
            c.history.truncate(prompt);
            c.history
                .extend(gen_tokens(self.seed, RENDERED_ANSWER_TOKENS));
        } else {
            // The next turn extends what this one generated, so it hits those
            // pages.
            c.history = tokens.to_vec();
        }
        c.busy = false;
    }

    fn refused(&mut self, id: ReqId) {
        // The turn is offered again as it was: its appended tokens go too, or
        // each refusal would lengthen the next offer's prompt.
        let (idx, _, before) = self.in_flight.remove(&id).expect("offered");
        let c = &mut self.conversations[idx];
        c.history.truncate(before);
        c.turns -= 1;
        c.busy = false;
    }

    /// A harness that sends the generated tokens back exactly can drop each
    /// turn's prompt-end window, which no later turn ends a hit on.
    fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            evict_superseded_prompt_end_windows: !self.rethink,
            ..EngineConfig::default()
        }
    }
}

fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Agent sessions as a decode replica sees them: long histories that each
/// turn extends with what it generated and a tool result, and many more
/// sessions than rows, idle between turns while a tool runs, so the cache
/// holds a long tail of histories that may come back.
struct Sessions {
    convs: Vec<Conversation>,
    seed: u64,
    /// Each offered turn's session and the history length before it (0 for
    /// a new session).
    in_flight: HashMap<ReqId, (usize, usize)>,
    shape: SessionShape,
    /// [`EngineConfig::max_huge_blocks_compacted_per_step`] for the harness.
    compact: u32,
}

/// A DSv4.1 agent session on a decode replica: a 32K first turn, then 4K
/// tool results and about 1K generated per turn, for up to 12 turns.
#[derive(Clone, Copy)]
struct SessionShape {
    first: usize,
    follow_up: usize,
    output: u32,
    turns: u32,
    /// Sessions per seated row, most idle at any moment.
    per_row: usize,
}

const AGENT_SESSIONS: SessionShape = SessionShape {
    first: 32_768,
    follow_up: 4_096,
    output: 1_024,
    turns: 12,
    per_row: 8,
};

impl Sessions {
    fn new(rows: usize, shape: SessionShape) -> Self {
        Self {
            convs: (0..rows * shape.per_row)
                .map(|_| Conversation::default())
                .collect(),
            seed: 7_000_000,
            in_flight: HashMap::new(),
            shape,
            compact: EngineConfig::default().max_huge_blocks_compacted_per_step,
        }
    }
}

impl Scenario for Sessions {
    fn name(&self) -> &'static str {
        "sessions"
    }

    fn mean_tokens(&self) -> u32 {
        let sh = self.shape;
        let turns = sh.turns as usize / 2;
        (sh.first + turns * (sh.follow_up + sh.output as usize)) as u32 + sh.output
    }

    fn next(&mut self, id: ReqId) -> Req {
        let n = self.convs.len();
        self.seed += 1;
        // A random idle session: tool calls take as long as they take, so
        // sessions return in no order and LRU order is not allocation order.
        let start = (splitmix(self.seed) % n as u64) as usize;
        let idx = (0..n)
            .map(|k| (start + k) % n)
            .find(|&i| !self.convs[i].busy)
            .expect("more sessions than rows");
        let sh = self.shape;
        // Outputs from a quarter to seven quarters of the mean.
        let output =
            sh.output / 4 + (splitmix(self.seed ^ 0x9e37) % u64::from(sh.output * 3 / 2)) as u32;
        let c = &mut self.convs[idx];
        let mut before = c.history.len();
        if c.turns == 0 || c.turns >= sh.turns {
            before = 0;
            c.history.clear();
            c.history.extend(gen_tokens(self.seed, sh.first - OFF_PAGE));
            c.turns = 0;
        } else {
            c.history
                .extend(gen_tokens(self.seed, sh.follow_up - OFF_PAGE));
        }
        c.turns += 1;
        c.busy = true;
        self.in_flight.insert(id, (idx, before));
        Req {
            tokens: c.history.clone(),
            output,
            images: Vec::new(),
        }
    }

    fn finished(&mut self, id: ReqId, tokens: &[u32]) {
        let (idx, _) = self.in_flight.remove(&id).expect("admitted");
        let c = &mut self.convs[idx];
        c.history = tokens.to_vec();
        c.busy = false;
    }

    fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            max_huge_blocks_compacted_per_step: self.compact,
            ..EngineConfig::default()
        }
    }

    fn refused(&mut self, id: ReqId) {
        // The turn is offered again as it was: its tool result goes too, or
        // each refusal would lengthen the next offer's prompt.
        let (idx, before) = self.in_flight.remove(&id).expect("offered");
        let c = &mut self.convs[idx];
        c.history.truncate(before);
        c.turns -= 1;
        c.busy = false;
    }
}

/// Uniform in (0, 1) from `x`.
fn unit(x: u64) -> f64 {
    ((splitmix(x) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// A lognormal draw: `exp(mu + sigma * z)`, `z` standard normal (Box-Muller).
fn lognormal(x: u64, mu: f64, sigma: f64) -> f64 {
    let z = (-2.0 * unit(x).ln()).sqrt() * (std::f64::consts::TAU * unit(x ^ 0x5bd1_e995)).cos();
    (mu + sigma * z).exp()
}

/// Milliseconds of one decode step on the replica the GPU A/B ran (TPOT p50),
/// to read `age` steps as wall time.
const STEP_MS: f64 = 11.4;

/// One agent session of [`Agents`].
#[derive(Default)]
struct Agent {
    history: Vec<u32>,
    /// Turns this session has left; 0 starts a new session.
    left: u32,
    busy: bool,
    /// The step its next turn arrives: when its tool call or user finished.
    ready: u64,
}

/// Agent sessions shaped as the think-time workload of the GPU compaction A/B
/// (agentic coding, 768 conversations on 256 rows): a heavy-tailed number
/// of turns (median 11, mean 16, p99 89), a 46K first turn below a ~9K system
/// prompt every session shares, then 3.6K of tool result and ~700 generated
/// tokens a turn, and a lognormal think time (median 4.9 s) between a turn's
/// end and the next. Three sessions a row over `AGENT_REPLICAS` replicas, each
/// turn routed to any of them; the next turn admitted is the one that has
/// waited longest, as the closed-loop client sends them. A session ends after
/// its turns or at `max_tokens`, and a new one replaces it.
struct Agents {
    convs: Vec<Agent>,
    seed: u64,
    now: u64,
    /// Each offered turn's session and the history length before it.
    in_flight: HashMap<ReqId, (usize, usize)>,
    system: Vec<u32>,
    max_tokens: usize,
    compact: u32,
    /// Turns routed to this replica and not finished: seated plus queued.
    here: usize,
    seated: usize,
    /// Share of full load the client offers ([`Scenario::set_load`]).
    load: f64,
}

/// Sessions a seated row serves: 768 conversations on 256 rows.
const AGENTS_PER_ROW: usize = 3;
/// Decode replicas the sessions' turns are spread over, each turn to any of
/// them: a session's history on this replica is only as recent as its last
/// turn here, and the replica's cache holds partial histories of every
/// session. The GPU A/B's decode imports reused 55% of their tokens locally
/// on the aged level, as random routing over four replicas gives.
const AGENT_REPLICAS: usize = 4;
/// Steps of a session's turn elsewhere, think time included: one turn every
/// ~48 s of the GPU A/B.
const AGENT_TURN_STEPS: u64 = 4_200;
/// Mean generated tokens a turn (lognormal 6.55, 1.0), one a step.
const AGENT_MEAN_OUTPUT: f64 = 1_150.0;
const AGENT_SYSTEM_TOKENS: usize = 9_216;

impl Agents {
    fn new(rows: usize, max_tokens: usize, compact: u32) -> Self {
        Agents {
            convs: (0..rows * AGENTS_PER_ROW * AGENT_REPLICAS)
                .map(|_| Agent::default())
                .collect(),
            // `AGE_SEED` picks another draw of the same traffic.
            seed: 9_000_000
                + 1_000_000
                    * std::env::var("AGE_SEED")
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0),
            now: 0,
            in_flight: HashMap::new(),
            system: gen_tokens(8_999_999, AGENT_SYSTEM_TOKENS),
            max_tokens,
            compact,
            here: rows,
            seated: 0,
            load: 1.0,
        }
    }

    /// Turns of a new session: Burr XII (c 5.735, k 0.346, scale 8.2).
    fn turns(&self) -> u32 {
        let u = unit(self.seed ^ 0x7f4a);
        let x = 8.2 * ((1.0 - u).powf(-1.0 / 0.346) - 1.0).powf(1.0 / 5.735);
        (x.ceil() as u32).clamp(1, 1_000)
    }
}

impl Scenario for Agents {
    fn name(&self) -> &'static str {
        "agents"
    }

    fn mean_tokens(&self) -> u32 {
        // The mean session (16 turns) halfway through.
        46_000 + 8 * (3_600 + 1_150)
    }

    fn tick(&mut self) {
        self.now += 1;
        // The client keeps `AGE_ROWS * AGENT_REPLICAS` turns in flight. Each
        // turn finishing on another replica (one a mean output's steps) sends
        // its replacement here with probability 1 / replicas.
        let rows = self.convs.len() / (AGENTS_PER_ROW * AGENT_REPLICAS);
        let in_flight = ((rows * AGENT_REPLICAS) as f64 * self.load).round() as usize;
        let remote = in_flight.saturating_sub(self.here) as f64;
        let rate = remote / AGENT_MEAN_OUTPUT / AGENT_REPLICAS as f64;
        let draw = unit(self.seed ^ self.now.rotate_left(29));
        self.here += usize::from(draw < rate) + usize::from(draw < rate * rate / 2.0);
    }

    /// A turn routed here that has arrived: some idle session's think time
    /// and remote turns are over. O(sessions).
    fn waiting(&self) -> bool {
        self.here > self.seated && self.convs.iter().any(|c| !c.busy && c.ready <= self.now)
    }

    fn set_load(&mut self, share: f64) {
        self.load = share;
    }

    fn next(&mut self, id: ReqId) -> Req {
        self.seed += 1;
        let idx = (0..self.convs.len())
            .filter(|&i| !self.convs[i].busy)
            .min_by_key(|&i| (self.convs[i].ready, splitmix(self.seed ^ i as u64)))
            .expect("more sessions than rows");
        let output = lognormal(self.seed ^ 0x9e37, 6.55, 1.0).clamp(16.0, 50_000.0) as u32;
        let new = self.convs[idx].left == 0;
        let turns = self.turns();
        let first = lognormal(self.seed, 10.74, 0.417) as usize;
        let follow = (lognormal(self.seed ^ 0x1234, 8.2, 0.7) as usize).max(OFF_PAGE + 1);
        let c = &mut self.convs[idx];
        let before = if new { 0 } else { c.history.len() };
        if new {
            c.history.clear();
            c.history.extend_from_slice(&self.system);
            c.history.extend(gen_tokens(
                self.seed,
                first.saturating_sub(AGENT_SYSTEM_TOKENS).max(OFF_PAGE + 1) - OFF_PAGE,
            ));
            c.left = turns;
        } else {
            c.history.extend(gen_tokens(self.seed, follow - OFF_PAGE));
        }
        c.busy = true;
        self.seated += 1;
        self.in_flight.insert(id, (idx, before));
        Req {
            tokens: c.history.clone(),
            output,
            images: Vec::new(),
        }
    }

    fn finished(&mut self, id: ReqId, tokens: &[u32]) {
        let (idx, _) = self.in_flight.remove(&id).expect("admitted");
        self.seated -= 1;
        self.here -= 1;
        // Its session's next turn, or a new session's, comes back here with
        // probability 1 / replicas.
        if unit(self.seed ^ id.0 ^ 0x51ed) < 1.0 / AGENT_REPLICAS as f64 {
            let rows = self.convs.len() / (AGENTS_PER_ROW * AGENT_REPLICAS);
            if (self.here as f64) < rows as f64 * self.load {
                self.here += 1;
            }
        }
        let think = (lognormal(self.seed ^ id.0, 8.5, 1.0) / STEP_MS) as u64;
        // Turns until the next one routed here: geometric, 1 / replicas a turn.
        let u = unit(self.seed ^ id.0 ^ 0xd1b5);
        let away = ((1.0 - u).ln() / (1.0 - 1.0 / AGENT_REPLICAS as f64).ln()).floor() as u32;
        let c = &mut self.convs[idx];
        c.history = tokens.to_vec();
        c.left -= 1;
        // Turns served elsewhere grow the history past what this replica holds.
        for k in 0..away {
            if c.left == 0 {
                break;
            }
            let x = self.seed ^ id.0.rotate_left(17) ^ u64::from(k);
            let add = (lognormal(x, 8.2, 0.7) + lognormal(x ^ 0x9e37, 6.55, 1.0)) as usize;
            c.history.extend(gen_tokens(x, add.max(1)));
            c.left -= 1;
        }
        // The next turn adds a tool result and an answer: end the session
        // before it outgrows the cap.
        if c.history.len() + 64 * 1024 > self.max_tokens {
            c.left = 0;
        }
        if c.left == 0 {
            c.history = Vec::new();
        }
        c.busy = false;
        c.ready = self.now + think + u64::from(away) * AGENT_TURN_STEPS;
    }

    fn refused(&mut self, id: ReqId) {
        // The turn waits at the head of the queue and is offered again as it
        // was; a refused first turn is drawn again.
        let (idx, before) = self.in_flight.remove(&id).expect("offered");
        self.seated -= 1;
        let c = &mut self.convs[idx];
        if before == 0 {
            c.history.clear();
            c.left = 0;
        } else {
            c.history.truncate(before);
        }
        c.busy = false;
    }

    fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            max_huge_blocks_compacted_per_step: self.compact,
            ..EngineConfig::default()
        }
    }
}

const QA_SYSTEMS: u64 = 4;
const QA_SYSTEM_TOKENS: usize = 2048;
const QA_QUESTION_TOKENS: usize = 256;
/// Distinct images the questions are about. Popularity falls off as 1/rank,
/// so a few images recur often and a long tail rarely does.
const QA_CATALOG: usize = 4096;

/// Single questions about popular images under several system prompts, as
/// one image reaches several apps. Under its own system prompt a repeat is a
/// KV hit; under another only the embedding leaf can serve it.
struct ImageQa {
    systems: Vec<Vec<u32>>,
    /// Cumulative popularity of the catalog, by rank.
    cdf: Vec<f64>,
}

impl ImageQa {
    fn new() -> Self {
        let weights: Vec<f64> = (1..=QA_CATALOG).map(|r| 1.0 / r as f64).collect();
        let total: f64 = weights.iter().sum();
        let mut acc = 0.0;
        Self {
            systems: (0..QA_SYSTEMS)
                .map(|s| gen_tokens(40 + s, QA_SYSTEM_TOKENS))
                .collect(),
            cdf: weights
                .iter()
                .map(|w| {
                    acc += w / total;
                    acc
                })
                .collect(),
        }
    }

    /// The catalog rank request `id` asks about: a fixed hash of the id,
    /// so every run draws the same images.
    fn pick(&self, id: ReqId) -> i64 {
        let mut x = id.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let u = (x >> 11) as f64 / (1_u64 << 53) as f64;
        i64::try_from(self.cdf.partition_point(|&c| c < u).min(QA_CATALOG - 1))
            .expect("catalog rank")
    }
}

impl Scenario for ImageQa {
    fn name(&self) -> &'static str {
        "image_qa"
    }

    fn images(&self) -> bool {
        true
    }

    fn mean_tokens(&self) -> u32 {
        (QA_SYSTEM_TOKENS + QA_QUESTION_TOKENS) as u32 + mean_image_rows() + 256
    }

    fn next(&mut self, id: ReqId) -> Req {
        let key = self.pick(id);
        let mut tokens = self.systems[(id.0 % QA_SYSTEMS) as usize].clone();
        let image = Image {
            key,
            start: tokens.len() as u32,
            rows: image_rows(key),
        };
        tokens.extend(image_tokens(key));
        tokens.extend(gen_tokens(7_000_000 + id.0, QA_QUESTION_TOKENS - OFF_PAGE));
        Req {
            tokens,
            output: 256,
            images: vec![image],
        }
    }
}

fn scenario(kind: usize, rows: usize) -> Box<dyn Scenario> {
    match kind {
        0 => Box::new(SharedSystem::new()),
        1 => Box::new(MultiTurn::new(rows, false)),
        2 => Box::new(AgentFork::new()),
        3 => Box::new(MultiTurn::new(rows, true)),
        4 => Box::new(MultiTurn::with_images(rows)),
        _ => Box::new(ImageQa::new()),
    }
}

const SCENARIOS: usize = 6;

/// Whether `kind` runs on `m`: image traffic on the plans with the
/// embedding leaf, everything else on the plans without.
fn runs_on(kind: &dyn Scenario, m: &Model) -> bool {
    kind.images() == has_images(&m.spec)
}

/// An import admitted while its prefill runs on the prefill engine: it holds
/// its seat and pages until the transfer lands at step `ready`.
struct Pending {
    id: ReqId,
    tokens: Vec<u32>,
    prompt: u32,
    output: u32,
    ready: u64,
}

struct Row {
    id: ReqId,
    tokens: Vec<u32>,
    prompt: u32,
    computed: u32,
    end: u32,
}

/// What the run saw besides times, to show the scenario does what it says.
#[derive(Default)]
struct Window {
    prompt_tokens: u64,
    hit_tokens: u64,
    evicted_pages: u64,
    admits: u64,
    /// Images in admitted prompts.
    images: u64,
    /// Images wholly inside the KV hit, which need no rows.
    images_in_hit: u64,
    /// Images past the KV hit that a cached entry served.
    image_hits: u64,
    /// Images past the KV hit with no room for their pages, which take the
    /// host path.
    images_without_room: u64,
    /// Admissions the pool refused for room ([`Refusal::NoRoom`]).
    refused: u64,
    /// Of those, the ones whose fixed-size leaves' pages (window, scratch)
    /// alone did not fit: refused for want of a huge page, not of cache.
    refused_fixed: u64,
    /// Decode grows that found no page, whose rows the step finishes early,
    /// as a scheduler preempts them.
    grow_oom: u64,
}

/// Prefill chunk of a plan with recurrent state. Its checkpoints publish only
/// where a forward ends, so a prefix is reusable only at a chunk boundary; a
/// whole-prompt forward would never hit a shared prefix. The other plans
/// prefill in one forward, as `pool_host_cost` does.
const HYBRID_CHUNK: u32 = 2048;

struct Driver {
    eng: Engine,
    chunk: Option<u32>,
    scenario: Box<dyn Scenario>,
    rows: Vec<Row>,
    next_id: u64,
    forward: u64,
    admitted_tokens: u64,
    window: Window,
    /// Tokens each hit recomputes before its end (`Model::replay_tokens`).
    replay: u32,
    /// Image rows an embedding-leaf page holds, 0 without the leaf.
    image_rows_per_page: u32,
    /// Rows [`Driver::step`] keeps seated: it admits after finishes until
    /// this many are, or the pool refuses one.
    target: usize,
    /// Admit as a disaggregated decoder imports, with this `reuse`: the
    /// transfer writes the prompt past the local hit, then it commits.
    import: Option<bool>,
    /// Nanoseconds each [`Engine::begin_step`] took, compaction included.
    begin_ns: Vec<u64>,
    /// Draft tokens each decode step writes past the accepted one, as
    /// speculative decoding does: rows grow and reserve through them.
    draft: u32,
    /// With `import`: steps an admitted import waits before its transfer
    /// lands, as `(base, new prompt tokens a step)`. None commits at once.
    import_delay: Option<(u64, u32)>,
    pending: Vec<Pending>,
    steps: u64,
}

impl Driver {
    fn new(p: Plan, rows: usize, scenario: Box<dyn Scenario>, replay: u32) -> Driver {
        let chunk = p
            .leaves
            .iter()
            .any(|l| matches!(l.class.kind(), LeafKind::Recurrent))
            .then_some(HYBRID_CHUNK);
        let image_rows_per_page = p
            .leaves
            .iter()
            .find(|l| l.class.kind() == LeafKind::Embedding)
            .zip(p.layout.as_ref())
            .map_or(0, |(l, layout)| {
                let b = layout.leaves[l.id.index()];
                (b.data_bytes / b.row_bytes) as u32
            });
        let mut d = Driver {
            eng: Engine::new(p, scenario.engine_config()),
            chunk,
            scenario,
            rows: Vec::with_capacity(rows),
            next_id: 1,
            forward: 1,
            admitted_tokens: 0,
            window: Window::default(),
            replay,
            image_rows_per_page,
            target: rows,
            import: None,
            begin_ns: Vec::new(),
            draft: 0,
            import_delay: None,
            pending: Vec::new(),
            steps: 0,
        };
        let mut sink = Samples::default();
        for i in 0..rows {
            d.admit(&mut sink);
            // Stagger the first lives so finishes spread over the steps.
            let r = d.rows.last_mut().expect("just admitted");
            let output = r.end - r.prompt;
            r.end = r.prompt + (output * (i as u32 + 1) / rows as u32).max(1);
            // Reclaim the prompt's slid-out window pages now, as the first
            // decode grow would, or the admissions pile them up.
            let (id, prompt) = (r.id, r.prompt);
            d.eng
                .grow(id, prompt, prompt)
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

    /// Whether the fixed-size leaves' part of an admission through `through`
    /// tokens, with `reserves`, fits the pool now.
    fn fixed_fits(&self, through: u32, reserves: &Demand) -> bool {
        let p = self.eng.plan();
        let all = self.eng.demand_for_admit(through, 0, true);
        let mut d = Demand::zeros(p.leaves.len());
        for l in &p.leaves {
            if matches!(
                l.class.kind(),
                LeafKind::Window { .. } | LeafKind::Scratch | LeafKind::Recurrent
            ) {
                d.add(l.id, all.get(l.id) + reserves.get(l.id));
            }
        }
        self.eng.plan_demand(&d, &[]).is_some()
    }

    fn evictions(&self) -> u64 {
        self.eng.stats().evictions.values().sum()
    }

    /// Claim each image with rows past the KV hit, or allocate its pages, as
    /// the scheduler does after the step's growth. Returns the keys it
    /// allocated, whose rows the prefill writes.
    fn claim_images(&mut self, id: ReqId, images: &[Image], hit: u32) -> Vec<i64> {
        let mut written = Vec::new();
        for im in images {
            self.window.images += 1;
            if im.start + im.rows <= hit {
                self.window.images_in_hit += 1;
            } else if let Some(hold) = self.eng.image_claim(id, im.key, im.rows) {
                // Each admission's prefill writes its images before the next
                // admission, so no claim finds an unwritten entry.
                assert!(hold.ready, "image {} claimed before it was written", im.key);
                self.window.image_hits += 1;
            } else {
                let pages = im.rows.div_ceil(self.image_rows_per_page);
                match self.eng.image_alloc(id, im.key, im.rows, pages) {
                    Some(_) => written.push(im.key),
                    None => self.window.images_without_room += 1,
                }
            }
        }
        written
    }

    fn admit(&mut self, s: &mut Samples) {
        if let Err(e) = self.try_admit(s) {
            panic!("admit: {e}");
        }
    }

    /// Admit the scenario's next request and prefill it; a refusal hands its
    /// turn back to the scenario.
    fn try_admit(&mut self, s: &mut Samples) -> Result<(), Refusal> {
        let id = ReqId(self.next_id);
        self.next_id += 1;
        let req = self.scenario.next(id);
        let prompt = req.tokens.len() as u32;
        let seats = self.rows.iter().map(|r| r.computed);
        let reserves = self.demand(
            seats.chain(self.pending.iter().map(|p| p.prompt)),
            1 + self.draft,
        );
        let before = self.evictions();
        let t = Instant::now();
        let a = fresh_admit(id, &req.tokens);
        let ctx = AdmitCtx {
            import: self.import,
            reserves: Some(&reserves),
            ..AdmitCtx::default()
        };
        let admitted = match self.eng.try_admit(&a, ctx) {
            Ok(a) => a,
            Err(e) => {
                self.scenario.refused(id);
                if e == Refusal::NoRoom {
                    self.window.refused += 1;
                    if !self.fixed_fits(prompt + req.output, &reserves) {
                        self.window.refused_fixed += 1;
                    }
                }
                return Err(e);
            }
        };
        let written = self.claim_images(id, &req.images, admitted.cached_tokens);
        s.admit.push(t.elapsed().as_nanos() as u64);
        self.window.admits += 1;
        self.window.prompt_tokens += u64::from(prompt);
        let replayed = self.replay.min(admitted.cached_tokens);
        self.window.hit_tokens += u64::from(admitted.cached_tokens - replayed);
        self.window.evicted_pages += self.evictions() - before;

        if let (Some(_), Some((base, rate))) = (self.import, self.import_delay) {
            // The transfer lands later: the row holds its seat and pages
            // until then, and `step` commits it.
            let new = u64::from(prompt - admitted.cached_tokens);
            self.admitted_tokens += new + u64::from(req.output);
            self.pending.push(Pending {
                id,
                tokens: req.tokens,
                prompt,
                output: req.output,
                ready: self.steps + base + new / u64::from(rate),
            });
            return Ok(());
        }
        let step = self.chunk.unwrap_or(prompt);
        let mut end = admitted.cached_tokens;
        let t = Instant::now();
        if self.import.is_some() {
            // The transfer landed: publish the prompt.
            self.eng.commit(id, &req.tokens, prompt);
            std::hint::black_box(self.eng.take_ops());
            end = prompt;
        }
        while end < prompt {
            // The scheduler asks the pool where a prefill chunk may end.
            end = self.eng.chunk_hint(id, (end + step).min(prompt));
            self.forward += 1;
            let forward = self.forward;
            self.eng.stamp(&Stamp {
                id,
                forward,
                end_tokens: end,
                phase: Phase::Prefill,
                speculative: false,
            });
            // The adapter hands the queued zeros and copies to the forward.
            std::hint::black_box(self.eng.take_ops());
            self.eng.retire(id, forward, &req.tokens, end);
            if end >= prompt {
                break;
            }
        }
        if !req.images.is_empty() {
            for key in written {
                self.eng.image_ready(key);
            }
            // The request drops its images after the commit that consumes
            // their last row.
            self.eng.image_retain(id, &[]);
        }
        s.commit.push(t.elapsed().as_nanos() as u64);
        // Only what the pool had to allocate turns it over: a cached prefix does not.
        self.admitted_tokens += u64::from(prompt - admitted.cached_tokens + req.output);
        self.rows.push(Row {
            id,
            tokens: req.tokens,
            prompt,
            computed: prompt,
            end: prompt + req.output,
        });
        Ok(())
    }

    /// Finish the rows that reached their end, admit their replacements, then
    /// decode one token on every row.
    fn step(&mut self, s: &mut Samples) {
        self.scenario.tick();
        let mut i = 0;
        while i < self.rows.len() {
            if self.rows[i].computed < self.rows[i].end {
                i += 1;
                continue;
            }
            let row = self.rows.swap_remove(i);
            self.scenario.finished(row.id, &row.tokens);
            let t = Instant::now();
            if let Some(l) = self.eng.release(row.id, Release::Finish) {
                self.eng.drop_lease(l);
            }
            s.release.push(t.elapsed().as_nanos() as u64);
        }
        self.steps += 1;
        let mut k = 0;
        while k < self.pending.len() {
            if self.pending[k].ready > self.steps {
                k += 1;
                continue;
            }
            let p = self.pending.swap_remove(k);
            self.eng.commit(p.id, &p.tokens, p.prompt);
            std::hint::black_box(self.eng.take_ops());
            self.rows.push(Row {
                id: p.id,
                tokens: p.tokens,
                prompt: p.prompt,
                computed: p.prompt,
                end: p.prompt + p.output,
            });
        }
        while self.rows.len() + self.pending.len() < self.target && self.scenario.waiting() {
            match self.try_admit(s) {
                Ok(()) => {}
                Err(Refusal::NoRoom) => break,
                Err(e) => panic!("admit: {e}"),
            }
        }

        self.forward += 1;
        let forward = self.forward;
        for r in &mut self.rows {
            let next = r.tokens.len() as u64;
            r.tokens
                .push(((r.id.0.wrapping_mul(7919) + next) % 50_000) as u32 + 1);
        }
        let grant = self.demand(self.rows.iter().map(|r| r.computed), 1 + self.draft);
        let batch: Vec<(ReqId, u32)> = self.rows.iter().map(|r| (r.id, r.computed)).collect();
        let t = Instant::now();
        let t_begin = Instant::now();
        self.eng.begin_step(&grant);
        self.begin_ns.push(t_begin.elapsed().as_nanos() as u64);
        let mut stalled = Vec::new();
        for (i, r) in self.rows.iter().enumerate() {
            if self
                .eng
                .grow(r.id, r.computed + 1 + self.draft, r.computed)
                .is_err()
            {
                // A scheduler preempts the row; here it finishes now.
                stalled.push(i);
                continue;
            }
            self.eng.stamp(&Stamp {
                id: r.id,
                forward,
                end_tokens: r.computed + 1,
                phase: Phase::Decode,
                speculative: false,
            });
        }
        let batch: Vec<(ReqId, u32)> = batch
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !stalled.contains(i))
            .map(|(_, b)| b)
            .collect();
        std::hint::black_box(self.eng.step_metadata(&batch, batch.len()));
        std::hint::black_box(self.eng.take_ops());
        self.eng.end_step();
        self.window.grow_oom += stalled.len() as u64;
        for (i, r) in self.rows.iter_mut().enumerate() {
            if stalled.contains(&i) {
                r.tokens.pop();
                r.end = r.computed;
                continue;
            }
            r.computed += 1;
            self.eng.retire(r.id, forward, &r.tokens, r.computed);
        }
        let ns = t.elapsed().as_nanos() as u64;
        if !self.rows.is_empty() {
            s.decode_row.push(ns / self.rows.len() as u64);
        }
    }

    /// Run until the cache turned over twice, and every pristine page is typed
    /// or the cache turned over four times: a workload that keeps hitting may
    /// free room inside typed huge pages and never need the last pristine ones.
    fn warm_up(&mut self) {
        let mean = self.scenario.mean_tokens();
        let capacity = f64::from(self.eng.plan().huge_pages)
            / huge_per_request(self.eng.plan(), mean)
            * f64::from(mean);
        let mut sink = Samples::default();
        let mut steps = 0_u32;
        loop {
            let turnovers = self.admitted_tokens as f64 / capacity;
            if turnovers >= 4.0 || (turnovers >= 2.0 && self.eng.pool().pristine_count() == 0) {
                break;
            }
            self.step(&mut sink);
            steps += 1;
            assert!(
                steps < WARM_UP_STEPS,
                "{} turned the cache over {turnovers:.2} times in {WARM_UP_STEPS} steps",
                self.scenario.name(),
            );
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

/// Seated rows that leave `share` of the pool to the cache.
fn rows_for(p: &Plan, mean_tokens: u32) -> usize {
    let held = (1.0 - SHARE) * f64::from(p.huge_pages);
    ((held / huge_per_request(p, mean_tokens)).round() as usize).max(1)
}

fn wanted(filter: Option<&str>, scenario: &str, model: &str) -> bool {
    filter.is_none_or(|f| format!("{scenario} {model}").contains(f))
}

fn stream(models: &[Model], filter: Option<&str>, records: &mut Records) -> usize {
    println!(
        "scenario      plan              rows   hit%  evict/admit        admit us         \
         commit us     decode/row us        release us"
    );
    println!("{}{}", " ".repeat(55), "    mean      p99".repeat(4));
    let mut ran = 0;
    for m in models {
        for kind in 0..SCENARIOS {
            let probe = scenario(kind, 1);
            if !runs_on(probe.as_ref(), m) || !wanted(filter, probe.name(), m.name) {
                continue;
            }
            ran += 1;
            let rows = rows_for(&plan_for(&m.spec, m.pool_bytes, 1), probe.mean_tokens());
            let mut d = Driver::new(
                plan_for(&m.spec, m.pool_bytes, rows),
                rows,
                scenario(kind, rows),
                m.replay_tokens,
            );
            d.warm_up();
            d.window = Window::default();
            let images_evicted = d.eng.stats().images_evicted;
            let mut pooled = Samples::default();
            for _ in 0..ROUNDS {
                let s = d.measure(ADMITS_PER_ROUND);
                pooled.admit.extend(&s.admit);
                pooled.commit.extend(&s.commit);
                pooled.decode_row.extend(&s.decode_row);
                pooled.release.extend(&s.release);
            }
            check_invariants(&d.eng).expect("invariants hold after the run");
            assert_eq!(
                d.window.refused,
                0,
                "{} {} refused an admission",
                probe.name(),
                m.name
            );
            assert_eq!(
                d.window.grow_oom,
                0,
                "{} {} stalled a decode row",
                probe.name(),
                m.name
            );
            let config = format!("{} {} share={SHARE}", probe.name(), m.name);
            for (op, v) in OPS.iter().zip(ops(&pooled)) {
                records.samples(&config, op, v);
            }
            let w = &d.window;
            let cells: Vec<String> = ops(&pooled)
                .iter()
                .map(|v| {
                    let st = stat(v);
                    format!("{:>8.2} {:>8.2}", st.mean / 1e3, st.p99 / 1e3)
                })
                .collect();
            println!(
                "{:<13} {:<17} {:>4} {:>6.1} {:>12.1}  {}",
                probe.name(),
                m.name,
                rows,
                100.0 * w.hit_tokens as f64 / w.prompt_tokens.max(1) as f64,
                w.evicted_pages as f64 / w.admits.max(1) as f64,
                cells.join(" "),
            );
            if probe.images() {
                let past_hit = (w.images - w.images_in_hit).max(1) as f64;
                println!(
                    "{:<13} {:<17} images: {:.1}% in the KV hit; of the rest {:.1}% hit, \
                     {:.1}% had no room; {:.3} images evicted/admit",
                    "",
                    "",
                    100.0 * w.images_in_hit as f64 / w.images.max(1) as f64,
                    100.0 * w.image_hits as f64 / past_hit,
                    100.0 * w.images_without_room as f64 / past_hit,
                    (d.eng.stats().images_evicted - images_evicted) as f64 / w.admits.max(1) as f64,
                );
            }
        }
    }
    ran
}

/// Steps `ramp` runs after the warm-up, several row lifetimes.
const RAMP_STEPS: usize = 2_000;
/// Rows the pool is scaled to seat, about one decode replica's.
const RAMP_ROWS: usize = 48;
/// `ramp` warms with the rows whose held pages fill this share of the pool,
/// then asks for `RAMP_UP` times as many.
const RAMP_HELD: f64 = 0.1;
const RAMP_UP: usize = 2;
/// Agent histories run past the other scenarios' 32K tokens.
const RAMP_MAX_SEQ_LEN: u32 = 131_072;

/// Where the pool's huge pages are at one moment, for `ramp`.
struct Spread {
    /// Pristine and evictable huge pages: what a leaf may take a new huge page
    /// from.
    shared: u64,
    /// Huge pages each fixed-size leaf (window, scratch, recurrent) types.
    fixed: u64,
    /// Over the full leaves, huge pages holding a held page over the huge
    /// pages those held pages would fill packed.
    scatter: f64,
}

fn spread(eng: &Engine) -> Spread {
    let pool = eng.pool();
    let u = pool.usage();
    let evictable = pool.evictable_sums();
    let (mut active, mut tight, mut fixed) = (0_u64, 0_u64, 0_u64);
    for l in &eng.plan().leaves {
        let lu = &u.leaves[l.id.index()];
        match l.class.kind() {
            LeafKind::Full => {
                active += lu.huge_pages - evictable[l.id.index()].huge_pages;
                tight += lu.active.div_ceil(u64::from(l.ratio));
            }
            LeafKind::Window { .. } | LeafKind::Scratch | LeafKind::Recurrent => {
                fixed += lu.huge_pages;
            }
            LeafKind::Embedding => {}
        }
    }
    Spread {
        shared: u.pristine + u.evictable,
        fixed,
        scatter: active as f64 / tight.max(1) as f64,
    }
}

/// Concurrency rising on a pool whose cache is full, as on a disaggregated
/// decode replica: agent sessions returning in random order, each import
/// reusing the local hit, warmed at a few rows, then asked for twice as many.
/// Each new row needs pages of the fixed-size leaves (window, ring), which only
/// a pristine or evictable huge page supplies once their own are full. A
/// returning session's hit holds its history where earlier turns wrote it, so
/// held pages sit in every full-leaf huge page and none becomes evictable;
/// compaction ([`EngineConfig::max_huge_blocks_compacted_per_step`]) moves them
/// out. Runs each plan with compaction off and on, and reports the rows
/// reached, the share of admissions refused for room (and of those, for want of
/// fixed-leaf pages), decode rows stalled on a grow, and where the huge pages
/// sit at the end. `--json` records `ramp/refused`, `ramp/rows_short`,
/// `ramp/refused_fixed` and `ramp/stalls`.
fn ramp(models: &[Model], filter: Option<&str>, records: &mut Records) -> usize {
    println!(
        "\nramp          plan              compact  rows  reached  refused%  fixed%  stalls  hit%   huge  shared  fixed_huge  held_spread  moved"
    );
    let mut ran = 0;
    for m in models {
        let fixed = m.spec.leaves.iter().any(|l| {
            matches!(
                l.class,
                LeafClass::Window { .. } | LeafClass::PagedScratch { .. }
            )
        });
        if has_images(&m.spec) || !fixed || !wanted(filter, "ramp", m.name) {
            continue;
        }
        ran += 1;
        let shape = AGENT_SESSIONS;
        let mean = Sessions::new(1, shape).mean_tokens();
        // Scale the pool to seat about `RAMP_ROWS`, as a production replica
        // does: few rows leave too few huge pages for held pages to scatter.
        let base = rows_for(&plan_for(&m.spec, m.pool_bytes, 1), mean);
        let pool_bytes = m.pool_bytes * RAMP_ROWS.div_ceil(base) as u64;
        let p1 = plan_for(&m.spec, pool_bytes, 1);
        let from = ((RAMP_HELD * f64::from(p1.huge_pages) / huge_per_request(&p1, mean)).round()
            as usize)
            .max(1);
        let rows = from * RAMP_UP;
        for compact in [0, 1] {
            let mut plan = plan_for(&m.spec, pool_bytes, rows);
            plan.max_seq_len = plan.max_seq_len.max(RAMP_MAX_SEQ_LEN);
            let mut sessions = Sessions::new(rows, shape);
            sessions.compact = compact;
            let mut d = Driver::new(plan, from, Box::new(sessions), m.replay_tokens);
            d.import = Some(true);
            d.warm_up();
            d.window = Window::default();
            d.begin_ns.clear();
            let scans0 = d.eng.stats().compaction_scans;
            d.target = rows;
            let mut sink = Samples::default();
            let mut short = 0_u64;
            for _ in 0..RAMP_STEPS {
                d.step(&mut sink);
                short += (rows - d.rows.len()) as u64;
            }
            check_invariants(&d.eng).expect("invariants hold after the ramp");
            let w = &d.window;
            let attempts = w.admits + w.refused;
            let sp = spread(&d.eng);
            let config = format!("ramp {} compact={compact}", m.name);
            records.value(&config, "ramp/refused", attempts, w.refused as f64);
            records.value(&config, "ramp/rows_short", RAMP_STEPS as u64, short as f64);
            records.value(
                &config,
                "ramp/refused_fixed",
                w.refused,
                w.refused_fixed as f64,
            );
            records.value(&config, "ramp/stalls", RAMP_STEPS as u64, w.grow_oom as f64);
            println!(
                "{:<13} {:<17} {:>7} {:>5} {:>8.1} {:>9.1} {:>7.1} {:>7} {:>5.1} {:>6} {:>7} {:>11} {:>12.1} {:>6}",
                "ramp",
                m.name,
                compact,
                rows,
                rows as f64 - short as f64 / RAMP_STEPS as f64,
                100.0 * w.refused as f64 / attempts.max(1) as f64,
                100.0 * w.refused_fixed as f64 / w.refused.max(1) as f64,
                w.grow_oom,
                100.0 * w.hit_tokens as f64 / w.prompt_tokens.max(1) as f64,
                d.eng.plan().huge_pages,
                sp.shared,
                sp.fixed,
                sp.scatter,
                d.eng.stats().compaction_moved_small_blocks,
            );
            let mut ns = d.begin_ns.clone();
            ns.sort_unstable();
            let pct = |q: f64| ns[((ns.len() - 1) as f64 * q) as usize] as f64 / 1e3;
            println!(
                "              begin_step us: mean {:.1} p50 {:.1} p99 {:.1} max {:.1}; compact scans {}",
                ns.iter().sum::<u64>() as f64 / ns.len().max(1) as f64 / 1e3,
                pct(0.5),
                pct(0.99),
                pct(1.0),
                d.eng.stats().compaction_scans - scans0,
            );
        }
    }
    ran
}

/// Rows and huge pages of one decode replica in the GPU A/B (DP4, 64 rows a
/// replica, decode util 0.845: 2,444 typed huge pages over four replicas).
const AGE_ROWS: usize = 64;
const AGE_HUGE_PAGES: u64 = 611;
/// Minutes of traffic `age` runs, and of each row it prints.
const AGE_MINUTES: f64 = 70.0;
const AGE_WINDOW_MINUTES: f64 = 5.0;
/// Benchmark levels as the GPU A/B ran them: `AGE_BUSY_MINUTES` at full
/// load, then the client's setup between levels at `AGE_GAP_LOAD` of it for
/// `AGE_GAP_MINUTES`. The gap shrinks the window leaf; its huge pages turn
/// evictable and the full leaves take them, so every level starts as a ramp.
const AGE_BUSY_MINUTES: f64 = 15.0;
const AGE_GAP_MINUTES: f64 = 5.0;
const AGE_GAP_LOAD: f64 = 0.0;
const AGE_MAX_SEQ_LEN: u32 = 1 << 20;
/// Draft tokens a decode step writes (`DSpark` k=5 on the GPU A/B).
const AGE_DRAFT: u32 = 5;
/// An import's wait for its prefill and transfer: `AGE_IMPORT_BASE_STEPS`
/// (~0.5 s of queueing and transfer) plus its new prompt tokens at
/// `AGE_PREFILL_TOKENS_PER_STEP`. The GPU A/B's decode held 15-33 such
/// imports at its refusals.
const AGE_IMPORT_BASE_STEPS: u64 = 45;
const AGE_PREFILL_TOKENS_PER_STEP: u32 = 400;

/// The plan line and column header `age` prints before a plan's rows.
fn age_header(name: &str, plan: &Plan, cap: u32) {
    let ratios: Vec<String> = plan
        .leaves
        .iter()
        .map(|l| format!("{:?}:{}", l.class.kind(), l.ratio))
        .collect();
    println!(
        "\nage {}: {} huge pages, {AGE_ROWS} rows, sessions capped at {}K tokens, \
         page {} tokens, small pages a huge page {}",
        name,
        plan.huge_pages,
        cap / 1024,
        plan.page_size,
        ratios.join(" ")
    );
    println!(
        "age           plan              compact   min  gens  seated  pending  missing%  refused%  hit%    moved  shared  fixed_huge  held_spread"
    );
}

/// A fresh decode replica under steady agent traffic ([`Agents`]), imported
/// with reuse, for `AGE_MINUTES` of wall time at `STEP_MS` a step: how long
/// the pool takes to starve its fixed-size leaves, and whether compaction
/// stops it. Each row is `AGE_WINDOW_MINUTES` of traffic: the session
/// generations so far (turns over sessions times the mean 16 turns), rows
/// seated of `AGE_ROWS`, imports waiting on their prefill, the share of steps whose refused admissions lacked
/// huge pages (`missing_free_huge_blocks` > 0, the gauge the GPU A/B
/// sampled), admissions refused, hit rate and pages compaction moved.
/// `--json` records `age/missing_steps` and `age/seated` for the last window.
fn age(models: &[Model], filter: Option<&str>, records: &mut Records) -> usize {
    let mut ran = 0;
    for m in models {
        let fixed = m
            .spec
            .leaves
            .iter()
            .any(|l| matches!(l.class.kind(), LeafKind::Window { .. }));
        if has_images(&m.spec) || !fixed || !wanted(filter, "age", m.name) {
            continue;
        }
        ran += 1;
        let probe = probe_plan(&m.spec);
        let huge_bytes = probe.layout.as_ref().expect("a byte plan").huge_bytes;
        let pool_bytes = (AGE_HUGE_PAGES + 1) * huge_bytes;
        let steps = (AGE_MINUTES * 60_000.0 / STEP_MS) as usize;
        let window = (AGE_WINDOW_MINUTES * 60_000.0 / STEP_MS) as usize;
        for compact in [0, 1] {
            let mut plan = plan_for(&m.spec, pool_bytes, AGE_ROWS);
            plan.max_seq_len = AGE_MAX_SEQ_LEN;
            // End a session before one request holds a quarter of the pool.
            let mut cap = AGE_MAX_SEQ_LEN * 95 / 100;
            while huge_per_request(&plan, cap) > 0.25 * f64::from(plan.huge_pages) {
                cap = cap * 9 / 10;
            }
            if compact == 0 {
                age_header(m.name, &plan, cap);
            }
            let agents = Agents::new(AGE_ROWS, cap as usize, compact);
            let mut d = Driver::new(plan, AGE_ROWS, Box::new(agents), m.replay_tokens);
            d.import = Some(true);
            d.draft = AGE_DRAFT;
            d.import_delay = Some((AGE_IMPORT_BASE_STEPS, AGE_PREFILL_TOKENS_PER_STEP));
            let sessions = (AGE_ROWS * AGENTS_PER_ROW) as f64;
            let (mut admits, mut seated, mut missing, mut pending) = (0_u64, 0_u64, 0_u64, 0_u64);
            let mut sink = Samples::default();
            for step in 1..=steps {
                let minute = step as f64 * STEP_MS / 60_000.0;
                let gap = minute % (AGE_BUSY_MINUTES + AGE_GAP_MINUTES) >= AGE_BUSY_MINUTES;
                d.scenario.set_load(if gap { AGE_GAP_LOAD } else { 1.0 });
                d.step(&mut sink);
                seated += d.rows.len() as u64;
                pending += d.pending.len() as u64;
                missing += u64::from(d.eng.missing_free_huge_blocks() > 0);
                if step % window != 0 {
                    continue;
                }
                sink = Samples::default();
                let w = std::mem::take(&mut d.window);
                admits += w.admits;
                let attempts = w.admits + w.refused;
                let minutes = step as f64 * STEP_MS / 60_000.0;
                let (seat, miss) = (
                    seated as f64 / window as f64,
                    100.0 * missing as f64 / window as f64,
                );
                let sp = spread(&d.eng);
                println!(
                    "{:<13} {:<17} {:>7} {:>5.0} {:>5.1} {:>7.1} {:>8.1} {:>9.1} {:>9.1} {:>5.1} {:>8} {:>7} {:>11} {:>12.1}",
                    "age",
                    m.name,
                    compact,
                    minutes,
                    admits as f64 / sessions / 16.0,
                    seat,
                    pending as f64 / window as f64,
                    miss,
                    100.0 * w.refused as f64 / attempts.max(1) as f64,
                    100.0 * w.hit_tokens as f64 / w.prompt_tokens.max(1) as f64,
                    d.eng.stats().compaction_moved_small_blocks,
                    sp.shared,
                    sp.fixed,
                    sp.scatter,
                );
                if step + window > steps {
                    let config = format!("age {} compact={compact}", m.name);
                    records.value(&config, "age/missing_steps", window as u64, miss);
                    records.value(&config, "age/seated", window as u64, seat);
                }
                seated = 0;
                missing = 0;
                pending = 0;
            }
            check_invariants(&d.eng).expect("invariants hold after aging");
        }
    }
    ran
}

/// Tokens of the cached tree `evict_wide` builds, and of its shared trunk.
const WIDE_TOKENS: u32 = 131_072;
const WIDE_TRUNK: u32 = 32_768;
const WIDE_BRANCHES: [u32; 2] = [8, 128];
const WIDE_ROUNDS: usize = 3;

/// Time admitting a prompt of `WIDE_TOKENS` tokens with no prefix hit into a
/// pool that holds 1.5 such prompts while a tree is cached: a trunk of
/// `WIDE_TRUNK` tokens with `branches` branches below it, imported one by one
/// as a decoder would. The admission evicts about half of the tree. Returns the
/// best round's admission time in nanoseconds and the pages it evicted.
fn evict_wide(spec: &KvSpec, branches: u32, rounds: usize) -> (f64, u64) {
    let mut spec = spec.clone();
    spec.max_seq_len = WIDE_TOKENS;
    let probe = probe_plan(&spec);
    // A whole-prompt admission holds every page of a windowed leaf too.
    let pages = f64::from(WIDE_TOKENS.div_ceil(probe.page_size));
    let holds: f64 = probe
        .leaves
        .iter()
        .map(|l| match l.class.kind() {
            LeafKind::Full | LeafKind::Window { .. } => pages / f64::from(l.ratio),
            LeafKind::Recurrent | LeafKind::Scratch => 2.0 / f64::from(l.ratio),
            LeafKind::Embedding => 0.0,
        })
        .sum();
    let huge = (1.5 * holds).ceil() as u64 + 2;
    let huge_bytes = probe.layout.as_ref().expect("a byte plan").huge_bytes;
    let p = plan_for(&spec, huge * huge_bytes, 2);
    let branch_tokens = ((WIDE_TOKENS - WIDE_TRUNK) / branches) as usize;
    let mut best = f64::INFINITY;
    let mut evicted = 0;
    for round in 0..rounds as u64 {
        let mut eng = Engine::new(p.clone(), EngineConfig::default());
        let trunk = gen_tokens(round, WIDE_TRUNK as usize);
        import_and_finish(&mut eng, ReqId(1), &trunk);
        for b in 0..u64::from(branches) {
            let mut tokens = trunk.clone();
            tokens.extend(gen_tokens(10_000 * (round + 1) + b, branch_tokens));
            import_and_finish(&mut eng, ReqId(2 + b), &tokens);
        }
        let fresh = gen_tokens(1_000_000 + round, WIDE_TOKENS as usize);
        let id = ReqId(2 + u64::from(branches));
        let before: u64 = eng.stats().evictions.values().sum();
        let t = Instant::now();
        eng.try_admit(&fresh_admit(id, &fresh), AdmitCtx::import(false))
            .unwrap_or_else(|e| panic!("admit over the cached tree: {e}"));
        best = best.min(t.elapsed().as_nanos() as f64);
        evicted = eng.stats().evictions.values().sum::<u64>() - before;
        check_invariants(&eng).expect("invariants hold after the eviction");
    }
    (best, evicted)
}

fn wide(models: &[Model], filter: Option<&str>, rounds: usize, records: &mut Records) -> usize {
    println!("\nplan              branches  evicted pages   admit ms  us/evicted page");
    let mut ran = 0;
    // An import holds only a windowed leaf's window, so a windowed plan's
    // tree is not the wide one this arm builds.
    let full = models.iter().filter(|m| {
        !has_images(&m.spec)
            && m.spec
                .leaves
                .iter()
                .all(|l| !matches!(l.class.kind(), LeafKind::Window { .. }))
    });
    for m in full {
        if !wanted(filter, "evict_wide", m.name) {
            continue;
        }
        for branches in WIDE_BRANCHES {
            ran += 1;
            let (ns, evicted) = evict_wide(&m.spec, branches, rounds);
            assert!(evicted > 0, "{}: the admission evicted nothing", m.name);
            records.value(
                &format!("evict_wide {} branches={branches}", m.name),
                "evict/page",
                evicted,
                ns / evicted as f64,
            );
            println!(
                "{:<17} {:>8} {:>14} {:>10.2} {:>16.3}",
                m.name,
                branches,
                evicted,
                ns / 1e6,
                ns / 1e3 / evicted as f64
            );
        }
    }
    ran
}

const LOOKUP_TOKENS: [usize; 3] = [4096, 16_384, 32_768];
const LOOKUP_CALLS: usize = 200;
const LOOKUP_ROUNDS: usize = 7;

/// Time `f` over `LOOKUP_CALLS` calls, `LOOKUP_ROUNDS` times: one sample per
/// round, in nanoseconds per call.
fn per_call(mut f: impl FnMut()) -> Vec<u64> {
    (0..LOOKUP_ROUNDS)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..LOOKUP_CALLS {
                f();
            }
            t.elapsed().as_nanos() as u64 / LOOKUP_CALLS as u64
        })
        .collect()
}

fn lookup(
    models: &[Model],
    filter: Option<&str>,
    tokens: &[usize],
    records: &mut Records,
) -> usize {
    println!("\nplan              tokens   hit_pages us   miss us   chain_keys us");
    let mut ran = 0;
    for m in models {
        if has_images(&m.spec) || !wanted(filter, "lookup", m.name) {
            continue;
        }
        let mut eng = Engine::new(plan_for(&m.spec, m.pool_bytes, 2), EngineConfig::default());
        for (k, &n) in tokens.iter().enumerate() {
            ran += 1;
            let prompt = gen_tokens(50 + k as u64, n);
            import_and_finish(&mut eng, ReqId(1 + k as u64), &prompt);
            let miss = gen_tokens(500 + k as u64, n);
            let pages = (n as u32).div_ceil(eng.plan().page_size);
            let hit = per_call(|| {
                std::hint::black_box(eng.hit_pages(&prompt, &[]));
            });
            let missed = per_call(|| {
                std::hint::black_box(eng.hit_pages(&miss, &[]));
            });
            let keys = per_call(|| {
                std::hint::black_box(eng.chain_keys(&prompt, &[], pages));
            });
            let config = format!("lookup {} tokens={n}", m.name);
            records.samples(&config, "hit_pages", &hit);
            records.samples(&config, "hit_pages/miss", &missed);
            records.samples(&config, "chain_keys", &keys);
            println!(
                "{:<17} {:>6} {:>14.2} {:>9.2} {:>15.2}",
                m.name,
                n,
                stat(&hit).mean / 1e3,
                stat(&missed).mean / 1e3,
                stat(&keys).mean / 1e3,
            );
        }
    }
    ran
}

fn smoke(models: &[Model]) {
    for m in models {
        for kind in 0..SCENARIOS {
            if !runs_on(scenario(kind, 1).as_ref(), m) {
                continue;
            }
            let rows = 3;
            let mut d = Driver::new(
                plan_for(&m.spec, m.smoke_pool_bytes, rows),
                rows,
                scenario(kind, rows),
                m.replay_tokens,
            );
            d.warm_up();
            let s = d.measure(8);
            check_invariants(&d.eng).expect("invariants hold after the run");
            println!(
                "{} {}: {} admissions, invariants hold",
                d.scenario.name(),
                m.name,
                s.admit.len()
            );
        }
    }
    lookup(
        &models[..1],
        None,
        &LOOKUP_TOKENS[..1],
        &mut Records::default(),
    );
}

/// Image scenarios need a plan with an embedding leaf alongside the base and hybrid plans.
fn all_models() -> Vec<Model> {
    let mut all = models();
    all.extend(hybrid_models());
    all.push(qwen38_images());
    all
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut bench = false;
    let mut filter = None;
    let mut json = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bench" => bench = true,
            "--json" => json = Some(args.next().expect("--json takes a path")),
            f if !f.starts_with('-') => filter = Some(f.to_owned()),
            _ => {}
        }
    }
    let models = all_models();
    if !bench {
        smoke(&models);
        return;
    }
    let filter = filter.as_deref();
    let mut records = Records::default();
    let mut ran = stream(&models, filter, &mut records);
    ran += ramp(&models, filter, &mut records);
    // `age` simulates 70 minutes of traffic, minutes per plan: only when asked.
    if filter.is_some_and(|f| f.contains("age")) {
        ran += age(&models, filter, &mut records);
    }
    ran += wide(&models, filter, WIDE_ROUNDS, &mut records);
    ran += lookup(&models, filter, &LOOKUP_TOKENS, &mut records);
    // A stale or mistyped filter must not report a run that measured nothing.
    assert!(ran > 0, "filter {filter:?} matches no scenario and plan");
    if let Some(path) = &json {
        records.write(path, "pool_shapes");
    }
}
