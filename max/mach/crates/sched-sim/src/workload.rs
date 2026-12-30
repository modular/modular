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
//! Seeded synthetic traces, for tests that need a workload's shape without a
//! recorded trace file. Each generator returns sessions in the trace format
//! (`max/mach/docs/sched-sim.md#trace-format`) and the same seed always gives the
//! same sessions.
//!
//! In [`shared_prefix`], stream 0 is a system prompt every session opens
//! with, and session `i` writes its own content to stream `i + 1`. The other
//! generators use stream `i + 1` per session, or a fresh stream per request
//! where nothing is meant to be shared.

use std::fmt::Write as _;

use serde_json::{Value, json};

use crate::{
    rng::Rng,
    trace::{self, Session},
};

/// A multi-turn agent session's shape, after the `AgentX` traces: a long
/// opening, then turns that each append the last reply and a short new
/// prompt, with tool calls between them.
#[derive(Clone, Copy, Debug)]
pub struct AgentShape {
    pub sessions: usize,
    /// Tokens of the opening prompt, median.
    pub opening: f64,
    /// Turns a session takes, median.
    pub turns: f64,
    /// New prompt tokens a turn appends, median and log-normal sigma.
    pub new: f64,
    pub new_sigma: f64,
    /// Output tokens a turn generates, median and log-normal sigma.
    pub reply: f64,
    pub reply_sigma: f64,
    pub reply_cap: usize,
    /// Seconds between a reply and the next turn, median and sigma.
    pub think_s: f64,
    pub think_sigma: f64,
    pub think_cap_s: f64,
    /// The most tokens a session's context reaches; it ends there.
    pub context_cap: usize,
}

impl AgentShape {
    /// `AgentX`'s shape (opening ~20,500, ~45 turns of ~900 new tokens and
    /// ~370 out, tool gaps of 1.5 s median), scaled by `scale` in tokens and
    /// turns so a run fits a test's budget.
    #[must_use]
    pub fn agentx(sessions: usize, scale: f64) -> Self {
        Self {
            sessions,
            opening: 20_500.0 * scale,
            turns: (45.0 * scale).max(2.0),
            new: 900.0 * scale,
            new_sigma: 1.1,
            reply: 370.0,
            reply_sigma: 1.0,
            reply_cap: 2_048,
            think_s: 1.5,
            think_sigma: 1.5,
            think_cap_s: 30.0,
            context_cap: 250_000,
        }
    }

    /// A long chat: every turn appends the full previous reply and a
    /// long new prompt, as a chat client that sends reasoning and tool calls
    /// back verbatim does.
    #[must_use]
    pub fn long_chat(sessions: usize, scale: f64) -> Self {
        Self {
            sessions,
            opening: 15_000.0 * scale,
            turns: (14.0 * scale).max(2.0),
            new: 7_000.0 * scale,
            new_sigma: 0.47,
            reply: 460.0,
            reply_sigma: 0.83,
            reply_cap: 3_000,
            think_s: 1.0,
            think_sigma: 1.0,
            think_cap_s: 30.0,
            context_cap: 192_000,
        }
    }
}

/// Multi-turn agent sessions of `shape`.
#[must_use]
pub fn agent(shape: &AgentShape, seed: u64) -> Vec<Session> {
    let mut rng = Rng(seed);
    let sessions = (0..shape.sessions).map(|i| {
        let stream = i as u64 + 1;
        let turns = lognormal_len(&mut rng, shape.turns, 0.6, 1, 400);
        let mut context = lognormal_len(&mut rng, shape.opening, 0.5, 256, shape.context_cap);
        let mut requests = Vec::new();
        for turn in 0..turns {
            let out = lognormal_len(&mut rng, shape.reply, shape.reply_sigma, 8, shape.reply_cap);
            let mut request = json!({"prompt": [[stream, 0, context]], "out": out});
            if turn > 0 {
                let think =
                    (rng.lognormal(shape.think_s, shape.think_sigma)).min(shape.think_cap_s);
                request["delay"] = json!(round_ms(think));
            }
            requests.push(request);
            // The next turn sends this one's reply back, then its new prompt.
            let new = lognormal_len(&mut rng, shape.new, shape.new_sigma, 16, 64_000);
            context += out + new;
            if context + shape.reply_cap > shape.context_cap {
                break;
            }
        }
        json!({"requests": requests})
    });
    parse(sessions)
}

/// `sessions` long-chat sessions as an engine with prefix caching off serves
/// them, after the multi-turn log-normal long-chat workload: each turn sends only the
/// tokens a cache would not hold, the previous reply (re-rendered, so it
/// never hits) and the turn's new input, so the prefill work a turn is the
/// served engine's. The history's attention cost is left to the step-time
/// fit. Turns LN(e^2.649, 0.833), first input LN(e^9.615, 0.363), later
/// inputs LN(e^8.876, 0.472), output LN(e^6.130, 0.833), up to 192K of
/// context; each turn waits no time in the trace, so a run sets its think
/// time.
#[must_use]
pub fn long_chat_uncached(sessions: usize, seed: u64) -> Vec<Session> {
    parse(long_chat_uncached_sessions(sessions, seed).into_iter())
}

/// [`long_chat_uncached`] sessions that start at Poisson arrivals of `rate` a
/// second, `burst` times that from `from_s` to `to_s`, until `end_s`: each
/// session's first turn waits its start. Run them closed loop with every
/// session in flight, so each starts at its own time.
#[must_use]
pub fn long_chat_uncached_burst(
    rate: f64,
    burst: f64,
    (from_s, to_s): (f64, f64),
    end_s: f64,
    seed: u64,
) -> Vec<Session> {
    // Thinning: draw at the peak rate and keep each draw at the rate then.
    let mut rng = Rng(seed ^ 0xB0B5_7A27);
    let peak = rate * burst.max(1.0);
    let mut starts = Vec::new();
    let mut at = 0.0;
    loop {
        at += -(1.0 - rng.unit()).ln() / peak;
        if at >= end_s {
            break;
        }
        let now = if (from_s..to_s).contains(&at) {
            rate * burst
        } else {
            rate
        };
        if rng.unit() < now / peak {
            starts.push(at);
        }
    }
    let sessions = long_chat_uncached_sessions(starts.len(), seed);
    parse(sessions.into_iter().zip(starts).map(|(mut session, at)| {
        session["requests"][0]["delay"] = json!(round_ms(at));
        session
    }))
}

fn long_chat_uncached_sessions(sessions: usize, seed: u64) -> Vec<Value> {
    let mut rng = Rng(seed);
    let mut stream = 1_u64;
    let sessions: Vec<Value> = (0..sessions)
        .map(|_| {
            let turns = lognormal_len(&mut rng, 2.649_f64.exp(), 0.833, 1, 400);
            let mut context = lognormal_len(&mut rng, 9.615_f64.exp(), 0.363, 256, 192_000);
            let mut pending = context;
            let mut requests = Vec::new();
            for _ in 0..turns {
                let out = lognormal_len(&mut rng, 6.130_f64.exp(), 0.833, 8, 16_000);
                requests.push(json!({"prompt": [[stream, 0, pending]], "out": out}));
                stream += 1;
                let new = lognormal_len(&mut rng, 8.876_f64.exp(), 0.472, 16, 64_000);
                context += out + new;
                pending = out + new;
                if context > 192_000 {
                    break;
                }
            }
            json!({"requests": requests})
        })
        .collect();
    sessions
}

/// One-request sessions of prompts uniform in `prompt` and outputs uniform
/// in `out`, sharing nothing: the random-prompt benchmark the step times are
/// fitted on.
#[must_use]
pub fn chat(
    sessions: usize,
    prompt: (usize, usize),
    out: (usize, usize),
    seed: u64,
) -> Vec<Session> {
    let mut rng = Rng(seed);
    let sessions = (0..sessions).map(|i| {
        let len = uniform(&mut rng, prompt);
        let out = uniform(&mut rng, out);
        json!({"requests": [{"prompt": [[i as u64 + 1, 0, len]], "out": out}]})
    });
    parse(sessions)
}

/// Sessions that open with the same `system`-token prompt, then `turns`
/// turns of their own: what spreading prefix hits over replicas tests.
#[must_use]
pub fn shared_prefix(
    sessions: usize,
    system: usize,
    turns: usize,
    new: usize,
    out: usize,
    seed: u64,
) -> Vec<Session> {
    let mut rng = Rng(seed);
    let sessions = (0..sessions).map(|i| {
        let stream = i as u64 + 1;
        let mut own = new;
        let requests: Vec<Value> = (0..turns)
            .map(|turn| {
                let mut request = json!({"prompt": [[0, 0, system], [stream, 0, own]], "out": out});
                if turn > 0 {
                    request["delay"] = json!(round_ms(0.5 + rng.unit()));
                }
                own += out + new;
                request
            })
            .collect();
        json!({"requests": requests})
    });
    parse(sessions)
}

/// `decoders` sessions of a short prompt and a long output, and then, after
/// `at_s`, one session of a `long`-token prompt: a long prefill landing on a
/// running decode batch.
#[must_use]
pub fn long_prefill_amid_decoders(
    decoders: usize,
    decode_out: usize,
    long: usize,
    at_s: f64,
) -> Vec<Session> {
    let mut sessions: Vec<Value> = (0..decoders)
        .map(|i| json!({"requests": [{"prompt": [[i as u64 + 1, 0, 512]], "out": decode_out}]}))
        .collect();
    sessions.push(json!({"requests": [
        {"prompt": [[decoders as u64 + 1, 0, long]], "out": 16, "delay": at_s}
    ]}));
    parse(sessions.into_iter())
}

fn parse(sessions: impl Iterator<Item = Value>) -> Vec<Session> {
    let mut text = String::new();
    for session in sessions {
        let _ = writeln!(text, "{session}");
    }
    trace::parse(&text).expect("a generated trace parses")
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped to the range
fn lognormal_len(rng: &mut Rng, median: f64, sigma: f64, lo: usize, hi: usize) -> usize {
    (rng.lognormal(median, sigma) as usize).clamp(lo, hi.max(lo))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)] // within the range
fn uniform(rng: &mut Rng, (lo, hi): (usize, usize)) -> usize {
    lo + (rng.unit() * (hi - lo + 1) as f64) as usize
}

/// Seconds rounded to the millisecond, so a trace prints short.
fn round_ms(seconds: f64) -> f64 {
    (seconds * 1e3).round() / 1e3
}
