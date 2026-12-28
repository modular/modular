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
//! A token-level, concurrent replay of `AgentX`-shaped agentic sessions
//! against the pure pool, with a simulated clock.
//!
//! The page-ID replays in `hybrid_agentx.rs` run one request at a time, keep
//! every turn page-aligned and never speculate, so three things a live server
//! sees cannot show there: the tail of a turn that does not end on a page,
//! replies decoded speculatively, and requests waiting in a queue while the
//! running batch evicts their prefix. This driver keeps all three:
//!
//! - Sessions grow by real token counts drawn from the `AgentX` (Claude Code)
//!   trace statistics: about 70% of turns extend `[prompt][reply]`, 15% keep
//!   only part of the reply and 15% rewind into the prompt; subagents share
//!   their parent's system prefix.
//! - A scheduler seats up to `max_batch` rows, prefills within a token budget
//!   (cut by [`Engine::chunk_hint`]), decodes one token per row or, with
//!   `spec_k > 0`, `1..=k+1` accepted tokens per verify step, preempts the
//!   newest row on an allocation failure, and queues arrivals FIFO.
//! - A step-time model turns the work into seconds, so a run reports output
//!   tokens per minute and time to first token as well as the hit rate.
//!
//! The step-time model is two-term like `FlashState`'s prefill cost
//! (`seconds(a, b) = (b - a) d + e (b^2 - a^2) / 2`) plus a per-row decode
//! cost; only its ratios matter for comparing pool policies.
//!
//! Calibrated against a GPU benchmark, the driver instead replays a converted
//! `AgentX` trace ([`Trace`], the dataset aiperf replays) with aiperf's rules:
//! each session starts partway through its trajectory, sub-agents run beside
//! the main agent, at most `sessions` requests are in flight, and the first
//! requests of each lane are warmup. A reply's decoded tokens are never part
//! of a later prompt, since the harness sends the recorded reply. Steps are
//! priced by the four-term model sched-sim fits from an engine's step log
//! ([`StepTime`]), and without in-flight batching a step carries only prompt
//! rows or only decode rows, as Mach runs it.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    dead_code
)] // Presentation and sampling of bounded simulator values.

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, VecDeque},
};

use engine_kv::pool::{
    Admit, AdmitCtx, Demand, Engine, EngineConfig, Refusal, Release, ReqId, check_invariants, plan,
    recurrent::{Phase, Stamp},
    spec::LeafKind,
};

/// Output a row is priced at past what it generated, as Mach's scheduler
/// gates admission (`OUTPUT_PROTECTION_TOKENS`).
const OUTPUT_PROTECTION_TOKENS: u32 = 512;

/// Pages of every `Full` and `Window` leaf a row still needs to reach its
/// priced length (prompt, generated, and up to 512 more output tokens).
fn reserve(
    engine: &Engine,
    d: &mut Demand,
    from_tokens: u32,
    prompt: u32,
    generated: u32,
    out: u32,
) {
    let page = engine.plan().page_size;
    let priced = prompt + generated + (out - generated).min(OUTPUT_PROTECTION_TOKENS);
    let n = priced
        .div_ceil(page)
        .saturating_sub(from_tokens.div_ceil(page));
    if n == 0 {
        return;
    }
    for l in &engine.plan().leaves {
        if matches!(l.class.kind(), LeafKind::Full | LeafKind::Window { .. }) {
            d.add(l.id, n);
        }
    }
}

use super::hybrid_agentx::Model;

/// Deterministic xorshift64* with the few distributions the trace needs.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    /// Log-normal with the given median and log-space sigma.
    pub fn lognormal(&mut self, median: f64, sigma: f64) -> f64 {
        median * (sigma * self.normal()).exp()
    }
}

/// Session shape, defaulting to the 256K-fitting `AgentX` subset.
#[derive(Clone, Copy, Debug)]
pub struct TraceShape {
    pub system_median: f64,
    pub first_user_median: f64,
    pub new_median: f64,
    pub new_sigma: f64,
    pub reply_median: f64,
    pub reply_sigma: f64,
    pub reply_cap: u32,
    pub turns_median: f64,
    pub think_median_s: f64,
    pub think_sigma: f64,
    pub think_cap_s: f64,
    /// Turn mix: extend the full reply, keep part of it, rewind the prompt.
    pub concat: f64,
    pub shrunk: f64,
    /// Of the remaining (non-extending) turns, the share that are side calls:
    /// the system prompt plus a short new prompt, leaving the history alone.
    pub side_call: f64,
    pub subagent_p: f64,
    pub subagent_turns_median: f64,
    pub context_cap: u32,
    /// Multiplies every token length, to shrink a run for CI.
    pub scale: f64,
    /// Multiplies a session's opening (system and first user prompt) and its
    /// caps, so sessions start as deep as a long-running agent's.
    pub start_scale: f64,
}
impl TraceShape {
    pub const AGENTX: Self = Self {
        system_median: 18_000.0,
        first_user_median: 2_500.0,
        new_median: 900.0,
        new_sigma: 1.1,
        reply_median: 370.0,
        reply_sigma: 1.3,
        reply_cap: 8_192,
        turns_median: 45.0,
        // Tool gaps: p50 1.5 s, p90 72 s in the trace.
        think_median_s: 1.5,
        think_sigma: 3.0,
        think_cap_s: 600.0,
        concat: 0.70,
        shrunk: 0.15,
        side_call: 0.67,
        subagent_p: 0.08,
        subagent_turns_median: 10.0,
        context_cap: 250_000,
        scale: 1.0,
        start_scale: 1.0,
    };
    /// Every turn extends the full previous reply, like a chat client that
    /// sends reasoning and tool calls back verbatim.
    pub const LONG_CHAT: Self = Self {
        system_median: 7_500.0,
        first_user_median: 7_500.0,
        new_median: 7_000.0,
        new_sigma: 0.47,
        reply_median: 460.0,
        reply_sigma: 0.83,
        reply_cap: 3_000,
        turns_median: 14.0,
        think_median_s: 1.0,
        think_sigma: 1.0,
        think_cap_s: 30.0,
        concat: 1.0,
        shrunk: 0.0,
        side_call: 0.0,
        subagent_p: 0.0,
        subagent_turns_median: 1.0,
        context_cap: 192_000,
        scale: 1.0,
        start_scale: 1.0,
    };
    fn len(&self, rng: &mut Rng, median: f64, sigma: f64, lo: u32, hi: u32) -> u32 {
        ((rng.lognormal(median * self.scale, sigma)) as u32).clamp(lo, hi.max(lo))
    }
}

/// Two-term step cost, in seconds.
#[derive(Clone, Copy, Debug)]
pub struct StepCost {
    pub base_s: f64,
    pub per_decode_row_s: f64,
    /// Linear prefill seconds per token.
    pub d: f64,
    /// Quadratic attention term: `e (b^2 - a^2) / 2` seconds.
    pub e: f64,
    /// Extra cost of a verify row per drafted token, as a fraction of a row.
    pub draft_row_frac: f64,
}
impl StepCost {
    /// About Qwen3.8-27B NVFP4 on one B200: ~10 ms decode steps at small
    /// batch, ~12k prefill tokens/s near the start of a context and ~30%
    /// slower at 100k.
    pub const B200_27B: Self = Self {
        base_s: 0.009,
        per_decode_row_s: 0.000_12,
        d: 8.0e-5,
        e: 2.4e-10,
        draft_row_frac: 0.15,
    };
    fn prefill(&self, a: u32, b: u32) -> f64 {
        let (a, b) = (f64::from(a), f64::from(b));
        (b - a) * self.d + self.e * (b * b - a * a) / 2.0
    }
}

/// One step model of sched-sim's `step_time`, as `fit_step_time.py` fits it
/// from a `MACH_STEP_LOG`: `fixed + row * rows + token * tokens + pair * pairs
/// / 1e6` milliseconds, where a row over positions `[a, b)` adds `b - a`
/// tokens and `sum(a + 1 ..= b)` attention pairs, as the log counts them.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_field_names)] // Named as sched-sim's `step_time` keys.
pub struct StepTerms {
    pub fixed_ms: f64,
    pub row_ms: f64,
    pub token_ms: f64,
    pub pair_ms: f64,
}
impl StepTerms {
    pub fn ms(&self, rows: usize, tokens: u64, pairs: f64) -> f64 {
        self.fixed_ms
            + self.row_ms * rows as f64
            + self.token_ms * tokens as f64
            + self.pair_ms * pairs / 1e6
    }
}

/// The attention pairs of a row over positions `[a, b)`, as the step log
/// counts them: `sum(a + 1 ..= b)`.
pub fn pairs(a: u32, b: u32) -> f64 {
    let (a, b) = (f64::from(a), f64::from(b));
    (b * (b + 1.0) - a * (a + 1.0)) / 2.0
}

/// Fitted step times: decode steps, and steps that carry prompt tokens.
#[derive(Clone, Copy, Debug)]
pub struct StepTime {
    pub decode: StepTerms,
    pub prefill: StepTerms,
}
impl StepTime {
    /// GLM-5.3-Flash TP8, MTP K = 5, on 8xB200: fitted to the step logs of
    /// the `AgentX` c48 A/B of PRs 118761 and 119213 (main and in-forward
    /// runs, 5% worst steps trimmed). Median relative error 3.6% for both;
    /// summed prefill time over the held-out run within 0.5%.
    pub const GLM53_FLASH_TP8_B200: Self = Self {
        decode: StepTerms {
            fixed_ms: 10.101,
            row_ms: 0.256,
            token_ms: 0.0,
            pair_ms: 0.0903,
        },
        prefill: StepTerms {
            fixed_ms: 20.740,
            row_ms: 1.067,
            token_ms: 0.011_42,
            pair_ms: 0.019_75,
        },
    };
    fn seconds(&self, prefill: bool, rows: usize, tokens: u64, pairs: f64) -> f64 {
        let terms = if prefill { &self.prefill } else { &self.decode };
        terms.ms(rows, tokens, pairs) / 1e3
    }
}

/// Committed tokens per GLM-5.3-Flash MTP (K = 5) verify row, 1 through 6, in
/// the main run of the same A/B (mean 3.57). Far from geometric: a verify row
/// commits all six tokens or one about as often as anything between.
pub const GLM53_FLASH_MTP5_ACCEPT: [f64; 6] = [0.2446, 0.1621, 0.1126, 0.0798, 0.0577, 0.3432];

/// One request of a converted `AgentX` trace: its prompt as runs of content
/// `(stream, start, tokens)`, its output length, the requests of its session
/// it waits for, how long after the last of them it is sent, and when the
/// recording sent it (`t`, which `agentx_to_trace.py` writes), in seconds from the
/// session's first request.
#[derive(Clone, Debug)]
pub struct TraceRequest {
    pub prompt: Vec<(u64, u64, u32)>,
    pub out: u32,
    pub after: Vec<u32>,
    pub delay: f64,
    pub t: Option<f64>,
}
impl TraceRequest {
    pub fn prompt_len(&self) -> u32 {
        self.prompt.iter().map(|s| s.2).sum()
    }
    /// The prompt's tokens. A token is a hash of its stream and position, so
    /// two prompts share a prefix exactly where their runs do.
    pub fn tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.prompt_len() as usize);
        for &(stream, start, n) in &self.prompt {
            for pos in start..start + u64::from(n) {
                out.push(content_token(stream, pos));
            }
        }
        out
    }
}

fn content_token(stream: u64, pos: u64) -> u32 {
    let mut x = stream.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pos;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 32) as u32
}

#[derive(Clone, Debug)]
pub struct TraceSession {
    pub requests: Vec<TraceRequest>,
    /// For each request, the requests that wait for it.
    dependents: Vec<Vec<u32>>,
}

/// A trace in sched-sim's format (`max/mach/docs/sched-sim.md`), as
/// `agentx_to_trace.py` converts an `AgentX` dataset: one session per JSON
/// value, each `{"requests": [{"prompt", "out", "after", "delay", "t"}]}`. A
/// left out `after` is the request before; a left out `delay` is zero.
#[derive(Clone, Debug)]
pub struct Trace {
    pub sessions: Vec<TraceSession>,
}
impl Trace {
    pub fn parse(text: &str) -> Self {
        let mut sessions = Vec::new();
        for value in serde_json::Deserializer::from_str(text).into_iter::<serde_json::Value>() {
            let value = value.expect("trace JSON");
            let raw = value["requests"].as_array().expect("session requests");
            let mut requests = Vec::with_capacity(raw.len());
            for (i, r) in raw.iter().enumerate() {
                let prompt = r["prompt"]
                    .as_array()
                    .expect("prompt runs")
                    .iter()
                    .map(|span| {
                        let n = |j: usize| span[j].as_u64().expect("prompt run field");
                        (n(0), n(1), u32::try_from(n(2)).expect("run length fits"))
                    })
                    .collect();
                let after = match r.get("after") {
                    Some(a) => a
                        .as_array()
                        .expect("after list")
                        .iter()
                        .map(|j| u32::try_from(j.as_u64().expect("after index")).expect("fits"))
                        .collect(),
                    None if i > 0 => vec![(i - 1) as u32],
                    None => Vec::new(),
                };
                requests.push(TraceRequest {
                    prompt,
                    out: u32::try_from(r["out"].as_u64().expect("out")).expect("out fits"),
                    after,
                    delay: r
                        .get("delay")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                    t: r.get("t").and_then(serde_json::Value::as_f64),
                });
            }
            let mut dependents = vec![Vec::new(); requests.len()];
            for (i, r) in requests.iter().enumerate() {
                for &a in &r.after {
                    assert!((a as usize) < i, "request {i} waits for a later one");
                    dependents[a as usize].push(i as u32);
                }
            }
            sessions.push(TraceSession {
                requests,
                dependents,
            });
        }
        assert!(!sessions.is_empty(), "empty trace");
        Self { sessions }
    }
    pub fn load(path: &str) -> Self {
        Self::parse(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}")))
    }
}

/// What a sent trace request is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Send {
    /// A request recorded before the lane's start instant, sent again to
    /// prime the cache with its stream's history.
    Primer,
    /// A warmup request: sent at once, with one output token.
    Warmup,
    /// A measured request.
    Measured,
}

struct Lane {
    session: usize,
    /// Each request's unfinished prerequisites.
    blockers: Vec<u32>,
    finished: usize,
    primers_left: usize,
    /// Requests sendable once the primers return.
    frontier: Vec<u32>,
    /// Warmup requests the lane may still send.
    warmup_left: u32,
}

/// The client of aiperf's agentic replay (`AgenticReplayStrategy`) over a
/// [`Trace`]:
///
/// - `lanes` lanes take sessions in trace order, as its sequential sampler
///   does, and at most `lanes` requests are in flight.
/// - With `start = (lo, hi)`, a lane starts its first session at an instant
///   drawn uniformly between those shares of the session's recorded span:
///   requests sent before it count as done, and each stream's last one before
///   it is sent again as a primer. A lane that finishes its session starts the
///   next one at its first request.
/// - Then each lane sends up to `warmup` more requests at once, with one
///   output token, as `warmup-requests-per-lane` does; the rest wait. When
///   every lane has drained, measurement starts and the waiting requests go
///   out after their recorded delays.
struct TraceClient<'t> {
    trace: &'t Trace,
    next: usize,
    lanes: Vec<Lane>,
    /// `(ready time bits, sequence, lane, request, kind)`: sendable requests.
    ready: BinaryHeap<Reverse<(u64, u64, usize, u32, u8)>>,
    /// Requests held for measurement, with their delays.
    held: Vec<(usize, u32, f64)>,
    seq: u64,
    in_flight: usize,
    warming: bool,
    /// When measurement started.
    measuring_since: Option<f64>,
}
impl<'t> TraceClient<'t> {
    fn new(trace: &'t Trace, lanes: usize, seed: u64, start: (f64, f64), warmup: u32) -> Self {
        let warming = start.1 > 0.0 || warmup > 0;
        let mut client = Self {
            trace,
            next: 0,
            lanes: Vec::with_capacity(lanes),
            ready: BinaryHeap::new(),
            held: Vec::new(),
            seq: 0,
            in_flight: 0,
            warming,
            measuring_since: (!warming).then_some(0.0),
        };
        for lane in 0..lanes {
            let mut rng = Rng::new(seed ^ ((lane as u64 + 1) << 24) ^ 0x5EED_F00D);
            client.lanes.push(Lane {
                session: 0,
                blockers: Vec::new(),
                finished: 0,
                primers_left: 0,
                frontier: Vec::new(),
                warmup_left: warmup,
            });
            // A session with nothing at or after the instant is skipped.
            while !client.start(lane, 0.0, start, &mut rng) {}
        }
        client.check_barrier(0.0);
        client
    }
    fn push(&mut self, at: f64, lane: usize, req: u32, kind: Send) {
        self.seq += 1;
        let k = match kind {
            Send::Primer => 0,
            Send::Warmup => 1,
            Send::Measured => 2,
        };
        self.ready
            .push(Reverse((at.max(0.0).to_bits(), self.seq, lane, req, k)));
    }
    /// Makes a request sendable `delay` after `now`, or holds it while the
    /// lane's warmup is spent.
    fn release(&mut self, lane: usize, req: u32, now: f64, delay: f64) {
        if !self.warming {
            self.push(now + delay, lane, req, Send::Measured);
        } else if self.lanes[lane].warmup_left > 0 {
            self.lanes[lane].warmup_left -= 1;
            self.push(now, lane, req, Send::Warmup);
        } else {
            self.held.push((lane, req, delay));
        }
    }
    /// Starts the lane's next session, at an instant in `start` of its span
    /// when `start.1 > 0`. Returns false when that leaves nothing to send.
    fn start(&mut self, lane: usize, now: f64, start: (f64, f64), rng: &mut Rng) -> bool {
        let trace = self.trace;
        let session = self.next % trace.sessions.len();
        self.next += 1;
        let s = &trace.sessions[session];
        let n = s.requests.len();
        let mut blockers: Vec<u32> = s.requests.iter().map(|r| r.after.len() as u32).collect();
        let mut done = vec![false; n];
        if start.1 > 0.0 {
            let t = |r: &TraceRequest| r.t.expect("a partway start needs each request's `t`");
            let lo = s.requests.iter().map(t).fold(f64::INFINITY, f64::min);
            let hi = s.requests.iter().map(t).fold(f64::NEG_INFINITY, f64::max);
            let ratio = start.0 + (start.1 - start.0) * rng.uniform();
            let instant = lo + ratio * (hi - lo);
            for (i, r) in s.requests.iter().enumerate() {
                if t(r) < instant {
                    done[i] = true;
                    for &d in &s.dependents[i] {
                        blockers[d as usize] -= 1;
                    }
                }
            }
            if done.iter().all(|&d| d) {
                return false;
            }
        }
        let finished = done.iter().filter(|&&d| d).count();
        // Each not-done request's done prerequisites: its stream's last
        // request before the instant.
        let mut primers: Vec<u32> = Vec::new();
        for (i, r) in s.requests.iter().enumerate() {
            if !done[i] {
                primers.extend(r.after.iter().copied().filter(|&a| done[a as usize]));
            }
        }
        primers.sort_unstable();
        primers.dedup();
        let frontier: Vec<u32> = (0..n as u32)
            .filter(|&i| !done[i as usize] && blockers[i as usize] == 0)
            .collect();
        let l = &mut self.lanes[lane];
        l.session = session;
        l.blockers = blockers;
        l.finished = finished;
        l.primers_left = primers.len();
        l.frontier = Vec::new();
        for &p in &primers {
            self.push(now, lane, p, Send::Primer);
        }
        if primers.is_empty() {
            for i in frontier {
                let delay = s.requests[i as usize].delay;
                self.release(lane, i, now, delay);
            }
        } else {
            self.lanes[lane].frontier = frontier;
        }
        true
    }
    fn request(&self, lane: usize, req: u32) -> &'t TraceRequest {
        let trace = self.trace;
        &trace.sessions[self.lanes[lane].session].requests[req as usize]
    }
    /// The next request to send by `now`, if one is ready and a slot is free.
    fn pop(&mut self, now: f64) -> Option<(usize, u32, Send)> {
        if self.in_flight >= self.lanes.len() {
            return None;
        }
        let &Reverse((at, _, lane, req, k)) = self.ready.peek()?;
        if f64::from_bits(at) > now {
            return None;
        }
        self.ready.pop();
        self.in_flight += 1;
        let kind = match k {
            0 => Send::Primer,
            1 => Send::Warmup,
            _ => Send::Measured,
        };
        Some((lane, req, kind))
    }
    /// When the next request becomes sendable, if a slot is free.
    fn next_ready(&self) -> f64 {
        if self.in_flight >= self.lanes.len() {
            return f64::INFINITY;
        }
        self.ready
            .peek()
            .map_or(f64::INFINITY, |Reverse((at, ..))| f64::from_bits(*at))
    }
    /// Starts measurement once warmup has drained: nothing in flight and
    /// nothing sendable but what is held.
    fn check_barrier(&mut self, now: f64) {
        if !self.warming || self.in_flight > 0 || !self.ready.is_empty() {
            return;
        }
        self.warming = false;
        self.measuring_since = Some(now);
        for (lane, req, delay) in std::mem::take(&mut self.held) {
            self.push(now + delay, lane, req, Send::Measured);
        }
    }
    fn finish(&mut self, lane: usize, req: u32, kind: Send, now: f64) {
        self.in_flight -= 1;
        let trace = self.trace;
        let s = &trace.sessions[self.lanes[lane].session];
        if kind == Send::Primer {
            self.lanes[lane].primers_left -= 1;
            if self.lanes[lane].primers_left == 0 {
                for i in std::mem::take(&mut self.lanes[lane].frontier) {
                    self.release(lane, i, now, s.requests[i as usize].delay);
                }
            }
        } else {
            self.lanes[lane].finished += 1;
            for &d in &s.dependents[req as usize] {
                let left = &mut self.lanes[lane].blockers[d as usize];
                *left -= 1;
                if *left == 0 {
                    self.release(lane, d, now, s.requests[d as usize].delay);
                }
            }
            if self.lanes[lane].finished == s.requests.len() {
                let mut unused = Rng::new(0);
                self.start(lane, now, (0.0, 0.0), &mut unused);
            }
        }
        self.check_barrier(now);
    }
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub model: Model,
    /// Usable huge pages.
    pub capacity: u64,
    pub sessions: usize,
    pub max_batch: usize,
    pub prefill_budget: u32,
    /// Draft tokens per verify step; 0 disables speculative decoding.
    pub spec_k: u32,
    /// Per-draft-token acceptance probability.
    pub accept: f64,
    pub sim_seconds: f64,
    pub warmup_seconds: f64,
    pub seed: u64,
    pub engine: EngineConfig,
    pub shape: TraceShape,
    pub cost: StepCost,
    /// Prices steps with a fitted step model instead of `cost`.
    pub step_time: Option<StepTime>,
    /// The share of committed tokens per verify row, for `1..=spec_k + 1`
    /// tokens, instead of drawing each draft with probability `accept`.
    pub accept_table: Option<Vec<f64>>,
    /// Whether a step may carry prompt and decode rows together (in-flight
    /// batching). Without it a step with any prompt row to run carries only
    /// prompt rows, and decode rows wait, as Mach schedules it.
    pub mixed_batches: bool,
    /// Starts sessions partway, as aiperf's `trajectory-start-min/max-ratio`
    /// does; `(0, 0)` starts at the first request. A synthetic session skips
    /// a uniform share of its turns between the two: they are drawn but never
    /// sent, so the first one sent carries their history uncached. A trace
    /// lane starts its first session at an instant that share of the way
    /// through its recorded span, priming each stream with its last request
    /// before it (see [`TraceClient`]).
    pub start_ratio: (f64, f64),
    /// Replays this trace instead of drawing sessions from `shape`, with
    /// `sessions` lanes; `shape.context_cap` still bounds a request.
    pub trace: Option<std::sync::Arc<Trace>>,
    /// Warmup requests each trace lane sends, with one output token, before
    /// measurement starts, as aiperf's `warmup-requests-per-lane`. With a
    /// trace and warmup (or a partway start), the window starts when warmup
    /// drains and lasts `sim_seconds - warmup_seconds`.
    pub lane_warmup: u32,
    /// Run the full structural check every N completed requests (0: never).
    pub validate_every: usize,
}
impl SimConfig {
    pub fn new(model: Model, capacity: u64, sessions: usize) -> Self {
        Self {
            model,
            capacity,
            sessions,
            max_batch: 64,
            prefill_budget: 8_192,
            spec_k: 0,
            accept: 0.7,
            sim_seconds: 1_800.0,
            warmup_seconds: 300.0,
            seed: 1,
            // Every policy off: the `base` arm is Mach without tails.
            engine: EngineConfig {
                exact_end_tails: Some(false),
                ..EngineConfig::default()
            },
            shape: TraceShape::AGENTX,
            cost: StepCost::B200_27B,
            step_time: None,
            accept_table: None,
            mixed_batches: true,
            start_ratio: (0.0, 0.0),
            trace: None,
            lane_warmup: 0,
            validate_every: 0,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct SimReport {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub window_s: f64,
    pub ttft_s: Vec<f64>,
    pub uncached: Vec<u32>,
    /// Uncached tokens of concatenative turns, by turn kind.
    pub uncached_concat: Vec<u32>,
    pub preemptions: u64,
    pub refused: u64,
    pub evictions: u64,
    pub steps: u64,
    /// Concatenative turns by where they resumed: at the previous turn's
    /// exact end, at the page boundary below it, or further back.
    pub concat_exact: u64,
    pub concat_boundary: u64,
    pub concat_below: u64,
    /// Engine tail counters over the window.
    pub tails_published: u64,
    pub tail_hits: u64,
    pub tails_replaced: u64,
    /// The non-`Full` leaves' share of the pool's huge pages, sampled after
    /// every step in the window: summed (for the mean) and the maximum.
    pub window_share_sum: f64,
    pub window_share_max: f64,
    pub share_samples: u64,
    /// Steps in the window that carried prompt rows, and the rest.
    pub prefill_steps: u64,
    pub decode_steps: u64,
    /// Steps in the window that carried prompt and decode rows together.
    pub mixed_steps: u64,
    /// Requests that hit nothing, and their prompt tokens.
    pub zero_hit: u64,
    pub zero_hit_tokens: u64,
    /// When the window opened, in simulated seconds.
    pub window_start: f64,
    /// Requests that finished in the window, and their output lengths.
    pub completed: u64,
    pub completed_output: u64,
}
fn pct<T: Copy + Into<f64> + PartialOrd>(v: &[T], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s: Vec<f64> = v.iter().map(|x| (*x).into()).collect();
    s.sort_by(f64::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}
impl SimReport {
    pub fn hit_rate(&self) -> f64 {
        self.cached_tokens as f64 / self.prompt_tokens.max(1) as f64
    }
    pub fn output_tpm(&self) -> f64 {
        self.output_tokens as f64 * 60.0 / self.window_s.max(1e-9)
    }
    pub fn ttft_p50(&self) -> f64 {
        pct(&self.ttft_s, 0.5)
    }
    pub fn ttft_p90(&self) -> f64 {
        pct(&self.ttft_s, 0.9)
    }
    pub fn uncached_p50(&self) -> f64 {
        pct(&self.uncached, 0.5)
    }
    pub fn uncached_concat_p50(&self) -> f64 {
        pct(&self.uncached_concat, 0.5)
    }
    pub fn window_share_mean(&self) -> f64 {
        self.window_share_sum / self.share_samples.max(1) as f64
    }
    pub fn computed_per_output(&self) -> f64 {
        (self.prompt_tokens - self.cached_tokens) as f64 / self.output_tokens.max(1) as f64
    }
    pub fn requests_per_s(&self) -> f64 {
        self.requests as f64 / self.window_s.max(1e-9)
    }
    pub const HEADER: &'static str = "hit\tout_tpm\tttft_p50\tttft_p90\tunc_p50\tunc_cat_p50\tcomp/out\tpreempt\tevict\treqs\tcat_exact\tcat_bound\tcat_below\ttails_pub\ttail_hits\ttails_repl\twin_mean\twin_max\treq_s\tprefill_steps\tdecode_steps\tisl\tosl\tzero_hit\tzero_miss_share";
    pub fn row(&self) -> String {
        format!(
            "{:.4}\t{:.0}\t{:.3}\t{:.3}\t{:.0}\t{:.0}\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.4}\t{}\t{}\t{:.0}\t{:.0}\t{:.4}\t{:.4}",
            self.hit_rate(),
            self.output_tpm(),
            self.ttft_p50(),
            self.ttft_p90(),
            self.uncached_p50(),
            self.uncached_concat_p50(),
            self.computed_per_output(),
            self.preemptions,
            self.evictions,
            self.requests,
            self.concat_exact,
            self.concat_boundary,
            self.concat_below,
            self.tails_published,
            self.tail_hits,
            self.tails_replaced,
            self.window_share_mean(),
            if self.share_samples == 0 {
                f64::NAN
            } else {
                self.window_share_max
            },
            self.requests_per_s(),
            self.prefill_steps,
            self.decode_steps,
            self.prompt_tokens as f64 / self.requests.max(1) as f64,
            self.completed_output as f64 / self.completed.max(1) as f64,
            self.zero_hit as f64 / self.requests.max(1) as f64,
            self.zero_hit_tokens as f64 / (self.prompt_tokens - self.cached_tokens).max(1) as f64,
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TurnKind {
    First,
    Concat,
    Shrunk,
    Rewind,
    SideCall,
    /// A request replayed from a [`Trace`].
    Trace,
}

struct Session {
    /// The conversation as the next turn will extend it: last prompt + reply.
    history: Vec<u32>,
    last_prompt: usize,
    system: usize,
    turns_left: u32,
    ready_at: f64,
    busy: bool,
    subagent: bool,
    /// The session's own stream, for its turns, think times and subagents, so
    /// every policy arm replays the same sessions (common random numbers).
    rng: Rng,
    /// Top-level sessions started in this slot, for the next one's seed.
    generation: u64,
}

struct Req {
    id: ReqId,
    session: usize,
    seq: Vec<u32>,
    prompt: u32,
    out: u32,
    kind: TurnKind,
    /// The session's history length when this turn was drawn: where a
    /// concatenative turn's previous turn ended.
    prev_end: u32,
    arrived: f64,
    computed: u32,
    first_token: bool,
    counted: bool,
    /// The trace lane, request and kind this replays.
    trace: Option<(usize, u32, Send)>,
    /// Counted in the report (not a lane's warmup request).
    measured: bool,
}

struct Sim<'a> {
    cfg: &'a SimConfig,
    rng: Rng,
    next_token: u32,
    next_id: u64,
    sessions: Vec<Session>,
}
impl Sim<'_> {
    fn fresh(&mut self, n: u32, into: &mut Vec<u32>) {
        for _ in 0..n {
            self.next_token = self.next_token.wrapping_add(1);
            into.push(self.next_token);
        }
    }
    fn new_session(&mut self, now: f64, parent: Option<usize>, mut rng: Rng) -> Session {
        let s = self.cfg.shape;
        let mut history = Vec::new();
        let system = if let Some(p) = parent {
            let parent = &self.sessions[p];
            history.extend_from_slice(&parent.history[..parent.system]);
            parent.system
        } else {
            let n = s.len(
                &mut rng,
                s.system_median * s.start_scale,
                0.4,
                1_000,
                (60_000.0 * s.start_scale) as u32,
            );
            self.fresh(n, &mut history);
            n as usize
        };
        let (median, sub) = if parent.is_some() {
            (s.subagent_turns_median, true)
        } else {
            (s.turns_median, false)
        };
        let turns = (rng.lognormal(median, 0.8) as u32).clamp(1, 400);
        Session {
            history,
            last_prompt: 0,
            system,
            turns_left: turns,
            ready_at: now,
            busy: false,
            subagent: sub,
            rng,
            generation: 0,
        }
    }
    /// Draws the next turn of session `i`: the prompt it sends and its output
    /// length. `None` ends the session.
    /// Draws and completes, unsent, the first share of session `i`'s turns
    /// (uniform in `cfg.start_ratio`), so its first sent turn starts deep.
    fn start_partway(&mut self, i: usize) {
        let (lo, hi) = self.cfg.start_ratio;
        if hi <= 0.0 {
            return;
        }
        let mut rng = std::mem::replace(&mut self.sessions[i].rng, Rng::new(0));
        let ratio = lo + (hi - lo) * rng.uniform();
        let skip = (ratio * f64::from(self.sessions[i].turns_left)) as u32;
        for _ in 0..skip {
            let Some((mut prompt, out, kind)) = self.draw_turn(i, &mut rng) else {
                break;
            };
            self.sessions[i].turns_left -= 1;
            if kind != TurnKind::SideCall {
                let last = prompt.len();
                self.fresh(out, &mut prompt);
                let s = &mut self.sessions[i];
                s.last_prompt = last;
                s.history = prompt;
            }
        }
        self.sessions[i].rng = rng;
    }
    fn next_turn(&mut self, i: usize) -> Option<(Vec<u32>, u32, TurnKind)> {
        if self.sessions[i].turns_left == 0 {
            return None;
        }
        let mut rng = std::mem::replace(&mut self.sessions[i].rng, Rng::new(0));
        let out = self.draw_turn(i, &mut rng);
        self.sessions[i].rng = rng;
        out
    }
    fn draw_turn(&mut self, i: usize, rng: &mut Rng) -> Option<(Vec<u32>, u32, TurnKind)> {
        let s = self.cfg.shape;
        let sess = &self.sessions[i];
        let first = sess.last_prompt == 0;
        let mut prompt;
        let kind;
        if first {
            prompt = sess.history.clone();
            kind = TurnKind::First;
            let n = s.len(
                rng,
                s.first_user_median * s.start_scale,
                1.0,
                16,
                (40_000.0 * s.start_scale) as u32,
            );
            self.fresh(n, &mut prompt);
        } else {
            let (last, system) = (sess.last_prompt, sess.system);
            let reply = sess.history.len() - last;
            let r = rng.uniform();
            if r < s.concat {
                kind = TurnKind::Concat;
                prompt = self.sessions[i].history.clone();
            } else if r < s.concat + s.shrunk {
                kind = TurnKind::Shrunk;
                let keep = (reply as f64 * (0.2 + 0.7 * rng.uniform())) as usize;
                prompt = self.sessions[i].history[..last + keep].to_vec();
            } else if rng.uniform() < s.side_call {
                kind = TurnKind::SideCall;
                prompt = self.sessions[i].history[..system].to_vec();
                let n = s.len(rng, 1_500.0, 1.0, 16, 20_000);
                self.fresh(n, &mut prompt);
                let out = s.len(rng, 60.0, 1.0, 1, 1_024);
                return Some((prompt, out, kind));
            } else {
                kind = TurnKind::Rewind;
                let cut = system + ((last - system) as f64 * (0.5 + 0.48 * rng.uniform())) as usize;
                prompt = self.sessions[i].history[..cut.max(system)].to_vec();
            }
            let n = s.len(rng, s.new_median, s.new_sigma, 16, 60_000);
            self.fresh(n, &mut prompt);
        }
        let out = s.len(rng, s.reply_median, s.reply_sigma, 1, s.reply_cap);
        if prompt.len() as u32 + out > s.context_cap {
            return None;
        }
        Some((prompt, out, kind))
    }
}

/// Gives a refused request back: a synthetic session draws its next turn now;
/// a trace request is answered with an error, as the server would.
fn refuse(sim: &mut Sim<'_>, client: Option<&mut TraceClient<'_>>, r: &Req, now: f64) {
    match (r.trace, client) {
        (Some((lane, req, kind)), Some(c)) => c.finish(lane, req, kind, now),
        _ => {
            let s = &mut sim.sessions[r.session];
            s.busy = false;
            s.ready_at = now;
        }
    }
}

/// Runs one simulation and reports the measurement window.
#[allow(clippy::too_many_lines)] // One scheduler loop, kept in one place.
pub fn run(cfg: &SimConfig) -> SimReport {
    let geometry = cfg.model.geometry();
    let mut spec = geometry.spec().clone();
    spec.max_seq_len = cfg.shape.context_cap + 8 * geometry.page;
    spec.max_batch_size = cfg.max_batch as u32;
    // `capacity` usable huge pages beside each leaf's pinned one.
    let pinned = spec.leaves.len() as u64;
    let physical =
        plan(&spec, (cfg.capacity + pinned) * geometry.huge_bytes).expect("geometry plans");
    let mut engine = Engine::new(physical, cfg.engine.clone());

    let mut sim = Sim {
        cfg,
        rng: Rng::new(cfg.seed),
        next_token: 1_000,
        next_id: 0,
        sessions: Vec::new(),
    };
    let slot_rng = |slot: usize, generation: u64| {
        Rng::new(cfg.seed ^ ((slot as u64 + 1) << 20) ^ (generation << 40))
    };
    let mut client = cfg
        .trace
        .as_deref()
        .map(|t| TraceClient::new(t, cfg.sessions, cfg.seed, cfg.start_ratio, cfg.lane_warmup));
    for slot in 0..cfg.sessions {
        if client.is_some() {
            break;
        }
        let mut rng = slot_rng(slot, 0);
        // Stagger session starts over the first minute.
        let start = rng.uniform() * 60.0;
        let mut s = sim.new_session(0.0, None, rng);
        s.ready_at = start;
        sim.sessions.push(s);
        sim.start_partway(slot);
    }

    let mut report = SimReport::default();
    let mut queue: VecDeque<Req> = VecDeque::new();
    let mut running: Vec<Req> = Vec::new();
    let mut now = 0.0f64;
    let mut forward = 0u64;
    let mut completed = 0usize;
    let evictions_at = |e: &Engine| e.stats().evictions.values().sum::<u64>();
    let mut evictions_base = None;
    let tails_at = |e: &Engine| {
        let s = e.stats();
        (s.tails_published, s.tail_hits, s.tails_replaced)
    };
    let mut tails_base = (0, 0, 0);
    // The measurement window. A trace client that warms up opens it when its
    // warmup drains.
    let window = std::cell::Cell::new(match &client {
        Some(c) if c.measuring_since.is_none() => (f64::INFINITY, f64::INFINITY),
        _ => (cfg.warmup_seconds, cfg.sim_seconds),
    });
    let in_window = |t: f64| t >= window.get().0 && t < window.get().1;
    // Bounds a warmup that never drains.
    let deadline = cfg.sim_seconds * 10.0;

    while now < window.get().1 && now < deadline {
        if let (true, Some(since)) = (
            window.get().0.is_infinite(),
            client.as_ref().and_then(|c| c.measuring_since),
        ) {
            window.set((since, since + cfg.sim_seconds - cfg.warmup_seconds));
            report.window_start = since;
        }
        if evictions_base.is_none() && now >= window.get().0 {
            evictions_base = Some(evictions_at(&engine));
            tails_base = tails_at(&engine);
        }
        // Arrivals.
        for i in 0..sim.sessions.len() {
            let s = &sim.sessions[i];
            if s.busy || s.ready_at > now {
                continue;
            }
            match sim.next_turn(i) {
                Some((seq, out, kind)) => {
                    let prompt = seq.len() as u32;
                    let mut seq = seq;
                    sim.fresh(out, &mut seq);
                    sim.next_id += 1;
                    let s = &mut sim.sessions[i];
                    s.busy = true;
                    s.turns_left -= 1;
                    let prev_end = s.history.len() as u32;
                    queue.push_back(Req {
                        id: ReqId(sim.next_id),
                        session: i,
                        seq,
                        prompt,
                        out,
                        kind,
                        prev_end,
                        arrived: now,
                        computed: 0,
                        first_token: false,
                        counted: false,
                        trace: None,
                        measured: true,
                    });
                }
                None => {
                    // Replace a finished top-level session; drop a subagent.
                    if sim.sessions[i].subagent {
                        sim.sessions[i].busy = true;
                        sim.sessions[i].ready_at = f64::INFINITY;
                    } else {
                        let generation = sim.sessions[i].generation + 1;
                        let mut fresh = sim.new_session(now, None, slot_rng(i, generation));
                        fresh.generation = generation;
                        fresh.ready_at = now;
                        sim.sessions[i] = fresh;
                        sim.start_partway(i);
                    }
                }
            }
        }
        if let Some(c) = client.as_mut() {
            while let Some((lane, req, kind)) = c.pop(now) {
                let t = c.request(lane, req);
                let prompt = t.prompt_len();
                if prompt == 0 || prompt + t.out > cfg.shape.context_cap {
                    // Past the server's length limit: answered at once.
                    c.finish(lane, req, kind, now);
                    continue;
                }
                let out = if kind == Send::Warmup { 1 } else { t.out };
                let mut seq = t.tokens();
                sim.fresh(out, &mut seq);
                sim.next_id += 1;
                queue.push_back(Req {
                    id: ReqId(sim.next_id),
                    session: lane,
                    seq,
                    prompt,
                    out,
                    kind: TurnKind::Trace,
                    prev_end: 0,
                    arrived: now,
                    computed: 0,
                    first_token: false,
                    counted: false,
                    trace: Some((lane, req, kind)),
                    measured: kind == Send::Measured,
                });
            }
        }

        // Admission, FIFO with head-of-line blocking, leaving room for the
        // running rows' and the new row's priced output.
        while running.len() < cfg.max_batch {
            let Some(r) = queue.front() else { break };
            let through = (r.computed + cfg.prefill_budget).min(r.prompt);
            let mut extra = Demand::zeros(engine.plan().leaves.len());
            for x in &running {
                let generated = x.computed.saturating_sub(x.prompt);
                reserve(
                    &engine,
                    &mut extra,
                    x.computed.max(1),
                    x.prompt,
                    generated,
                    x.out,
                );
            }
            reserve(&engine, &mut extra, through, r.prompt, 0, r.out);
            let adm = Admit {
                id: r.id,
                tokens: &r.seq[..r.prompt as usize],
                media: &[],
                through,
                presence: None,
                peer: None,
            };
            match engine.try_admit(
                &adm,
                AdmitCtx {
                    reserves: Some(&extra),
                    ..AdmitCtx::default()
                },
            ) {
                Ok(admitted) => {
                    let mut r = queue.pop_front().expect("front");
                    r.computed = admitted.cached_tokens;
                    if !r.counted {
                        r.counted = true;
                        if in_window(r.arrived) && r.measured {
                            report.requests += 1;
                            report.prompt_tokens += u64::from(r.prompt);
                            report.cached_tokens += u64::from(admitted.cached_tokens);
                            if admitted.cached_tokens == 0 {
                                report.zero_hit += 1;
                                report.zero_hit_tokens += u64::from(r.prompt);
                            }
                            let unc = r.prompt - admitted.cached_tokens;
                            report.uncached.push(unc);
                            if r.kind == TurnKind::Concat {
                                report.uncached_concat.push(unc);
                                let page = geometry.page;
                                let got = admitted.cached_tokens;
                                if got >= r.prev_end {
                                    report.concat_exact += 1;
                                } else if got == r.prev_end / page * page {
                                    report.concat_boundary += 1;
                                } else {
                                    report.concat_below += 1;
                                }
                            }
                        }
                    }
                    running.push(r);
                }
                Err(Refusal::NoRoom) if running.is_empty() && !extra.is_zero() => {
                    // Alone, a request is admitted without the reserve gate,
                    // as Mach admits a lone request.
                    let r = queue.front().expect("front");
                    let adm = Admit {
                        id: r.id,
                        tokens: &r.seq[..r.prompt as usize],
                        media: &[],
                        through,
                        presence: None,
                        peer: None,
                    };
                    match engine.try_admit(&adm, AdmitCtx::default()) {
                        Ok(admitted) => {
                            let mut r = queue.pop_front().expect("front");
                            r.computed = admitted.cached_tokens;
                            if !r.counted {
                                r.counted = true;
                                if in_window(r.arrived) && r.measured {
                                    report.requests += 1;
                                    report.prompt_tokens += u64::from(r.prompt);
                                    report.cached_tokens += u64::from(admitted.cached_tokens);
                                    if admitted.cached_tokens == 0 {
                                        report.zero_hit += 1;
                                        report.zero_hit_tokens += u64::from(r.prompt);
                                    }
                                    report.uncached.push(r.prompt - admitted.cached_tokens);
                                }
                            }
                            running.push(r);
                        }
                        Err(_) => {
                            let r = queue.pop_front().expect("front");
                            report.refused += 1;
                            refuse(&mut sim, client.as_mut(), &r, now);
                        }
                    }
                }
                Err(Refusal::NoRoom | Refusal::Seats) => break,
                Err(_) => {
                    let r = queue.pop_front().expect("front");
                    report.refused += 1;
                    refuse(&mut sim, client.as_mut(), &r, now);
                }
            }
        }

        if running.is_empty() {
            // Idle: jump to the next arrival.
            let next = sim
                .sessions
                .iter()
                .filter(|s| !s.busy)
                .map(|s| s.ready_at)
                .fold(f64::INFINITY, f64::min)
                .min(
                    client
                        .as_ref()
                        .map_or(f64::INFINITY, TraceClient::next_ready),
                );
            if !next.is_finite() {
                break;
            }
            now = now.max(next);
            continue;
        }

        // Plan one step.
        let mut budget = cfg.prefill_budget;
        let mut work: Vec<(usize, u32, u32, bool)> = Vec::new(); // (row, grow_to, end, prefill)
        let mut prefill_s = 0.0;
        let mut decode_rows = 0usize;
        let mut overshoot: Vec<(ReqId, u32)> = Vec::new();
        // Without in-flight batching a step runs prompt rows alone while any
        // has a chunk to run.
        let prompts_only = !cfg.mixed_batches && running.iter().any(|r| r.computed < r.prompt);
        for (row, r) in running.iter().enumerate() {
            if r.computed >= r.prompt && prompts_only {
                continue;
            }
            if r.computed < r.prompt {
                if budget == 0 {
                    continue;
                }
                let want = (r.computed + budget).min(r.prompt);
                let end = engine.chunk_hint(r.id, want).max(r.computed + 1).min(want);
                budget -= end - r.computed;
                prefill_s += cfg.cost.prefill(r.computed, end);
                work.push((row, end, end, true));
            } else {
                let total = r.prompt + r.out;
                let k = cfg.spec_k;
                // A verify row's query width runs past the reply's end, which
                // the device does not know: it stops at the stop token.
                let grow_to = if k == 0 {
                    (r.computed + 1).min(total)
                } else {
                    r.computed + k + 1
                };
                let accepted = if k == 0 {
                    1
                } else if let Some(table) = &cfg.accept_table {
                    let mut u = sim.rng.uniform() * table.iter().sum::<f64>();
                    let mut a = 1;
                    for (i, p) in table.iter().enumerate().take(k as usize + 1) {
                        a = i as u32 + 1;
                        if u < *p {
                            break;
                        }
                        u -= p;
                    }
                    a
                } else {
                    let mut a = 1;
                    while a <= k && sim.rng.uniform() < cfg.accept {
                        a += 1;
                    }
                    a
                };
                let end = (r.computed + accepted).min(total);
                // Drafts accepted past the end: the state consumed tokens the
                // stream cuts (reported before the release, as a live
                // scheduler does).
                if r.computed + accepted > total {
                    overshoot.push((r.id, r.computed + accepted - total));
                }
                decode_rows += 1;
                work.push((row, grow_to, end, false));
            }
        }

        // Grow, preempting the newest other row on failure.
        let mut preempted: Vec<usize> = Vec::new();
        let mut ok: Vec<(usize, u32, u32, bool)> = Vec::new();
        for &(row, grow_to, end, prefill) in &work {
            if preempted.contains(&row) {
                continue;
            }
            let (id, computed) = (running[row].id, running[row].computed);
            let mut res = engine.grow(id, grow_to, computed);
            while res.is_err() {
                let victim = (0..running.len())
                    .rev()
                    .find(|v| *v != row && !preempted.contains(v));
                let Some(v) = victim else { break };
                preempted.push(v);
                if let Some(lease) = engine.release(running[v].id, Release::Cancel) {
                    engine.drop_lease(lease);
                }
                report.preemptions += 1;
                res = engine.grow(id, grow_to, computed);
            }
            if res.is_err() {
                preempted.push(row);
                if let Some(lease) = engine.release(id, Release::Cancel) {
                    engine.drop_lease(lease);
                }
                report.preemptions += 1;
                continue;
            }
            ok.push((row, grow_to, end, prefill));
        }
        ok.retain(|(row, ..)| !preempted.contains(row));

        forward += 1;
        for &(row, grow_to, end, prefill) in &ok {
            let r = &running[row];
            engine.stamp(&Stamp {
                id: r.id,
                forward,
                start_tokens: r.computed,
                end_tokens: if prefill { end } else { grow_to },
                phase: if prefill {
                    Phase::Prefill
                } else {
                    Phase::Decode
                },
                speculative: !prefill && cfg.spec_k > 0,
            });
        }
        let any_prompt = ok.iter().any(|w| w.3);
        let dt = match &cfg.step_time {
            Some(t) => {
                let (mut tokens, mut work_pairs) = (0u64, 0.0);
                for &(row, grow_to, end, prefill) in &ok {
                    let from = running[row].computed;
                    let to = if prefill { end } else { grow_to };
                    tokens += u64::from(to - from);
                    work_pairs += pairs(from, to);
                }
                t.seconds(any_prompt, ok.len(), tokens, work_pairs)
            }
            None => {
                cfg.cost.base_s
                    + prefill_s
                    + decode_rows as f64
                        * cfg.cost.per_decode_row_s
                        * (1.0 + cfg.cost.draft_row_frac * f64::from(cfg.spec_k))
            }
        };
        now += dt;
        report.steps += 1;
        if in_window(now) {
            if any_prompt && ok.iter().any(|w| !w.3) {
                report.mixed_steps += 1;
            }
            if any_prompt {
                report.prefill_steps += 1;
            } else {
                report.decode_steps += 1;
            }
        }
        for &(row, _, end, prefill) in &ok {
            let r = &mut running[row];
            engine.retire(r.id, forward, &r.seq, end);
            if !prefill && in_window(now) {
                report.output_tokens += u64::from(end - r.computed);
            }
            r.computed = end;
            if r.computed >= r.prompt && !r.first_token {
                r.first_token = true;
                if in_window(r.arrived) {
                    report.ttft_s.push(now - r.arrived);
                }
            }
        }
        engine.take_ops();
        engine.take_events();
        if in_window(now) {
            let usage = engine.usage();
            let window: u64 = engine
                .plan()
                .leaves
                .iter()
                .zip(&usage.leaves)
                .filter(|(l, _)| l.class.kind() != LeafKind::Full)
                .map(|(_, u)| u.huge_pages)
                .sum();
            let share = window as f64 / (usage.typed + usage.pristine).max(1) as f64;
            if report.share_samples == 0 || share > report.window_share_max {
                report.window_share_max = share;
            }
            report.window_share_sum += share;
            report.share_samples += 1;
        }

        // Requeue preempted rows at the front, restarting from scratch.
        preempted.sort_unstable();
        for v in preempted.into_iter().rev() {
            let mut r = running.remove(v);
            r.computed = 0;
            r.first_token = false;
            queue.push_front(r);
        }

        // Finish rows.
        let mut i = 0;
        while i < running.len() {
            let r = &running[i];
            if r.computed < r.prompt + r.out {
                i += 1;
                continue;
            }
            let r = running.swap_remove(i);
            if let Some(&(_, n)) = overshoot.iter().find(|(id, _)| *id == r.id) {
                // Tokens past the reply the next turn never has.
                let past: Vec<u32> = (0..n).map(|j| u32::MAX - 1 - j).collect();
                engine.consumed_past_commit(r.id, &past);
            }
            if let Some(lease) = engine.release(r.id, Release::Finish) {
                engine.drop_lease(lease);
            }
            completed += 1;
            if cfg.validate_every > 0 && completed.is_multiple_of(cfg.validate_every) {
                check_invariants(&engine).unwrap_or_else(|e| panic!("after {completed}: {e}"));
            }
            if r.measured && in_window(r.arrived) && in_window(now) {
                report.completed += 1;
                report.completed_output += u64::from(r.out);
            }
            if let (Some((lane, req, kind)), Some(c)) = (r.trace, client.as_mut()) {
                c.finish(lane, req, kind, now);
                continue;
            }
            let srng = &mut sim.sessions[r.session].rng;
            let think = srng
                .lognormal(cfg.shape.think_median_s, cfg.shape.think_sigma)
                .min(cfg.shape.think_cap_s);
            let spawn = srng.uniform() < cfg.shape.subagent_p;
            let child_seed = srng.next_u64();
            let s = &mut sim.sessions[r.session];
            if r.kind != TurnKind::SideCall {
                s.last_prompt = r.prompt as usize;
                s.history = r.seq;
            }
            s.busy = false;
            s.ready_at = now + think;
            if spawn && !s.subagent {
                let mut child = sim.new_session(now, Some(r.session), Rng::new(child_seed));
                child.ready_at = now;
                sim.sessions.push(child);
            }
        }
    }
    let (start, end) = window.get();
    report.window_s = if start.is_finite() {
        (now.min(end) - start).max(0.0)
    } else {
        0.0
    };
    report.evictions = evictions_at(&engine) - evictions_base.unwrap_or(0);
    let t = tails_at(&engine);
    report.tails_published = t.0 - tails_base.0;
    report.tail_hits = t.1 - tails_base.1;
    report.tails_replaced = t.2 - tails_base.2;
    if cfg.validate_every > 0 {
        check_invariants(&engine).unwrap_or_else(|e| panic!("final: {e}"));
    }
    report
}
