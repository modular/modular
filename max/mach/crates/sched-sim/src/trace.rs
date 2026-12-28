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
//! The trace the simulator replays: a JSON Lines file of sessions, each a
//! list of requests. Sessions are separated by whitespace, so one may span
//! lines.
//!
//! ```json
//! {"requests": [
//!   {"prompt": [[0, 0, 12800], [7, 0, 640]], "out": 250},
//!   {"prompt": [[0, 0, 12800], [7, 0, 1920]], "out": 120, "delay": 3.5}
//! ]}
//! ```
//!
//! A prompt is a list of spans `[stream, start, len]`: `len` tokens of content
//! stream `stream` from offset `start`. A token is a pure function of its
//! stream and offset, so two prompts share a prefix exactly as far as their
//! spans name the same content, and the KV pool's prefix cache sees the
//! sharing the trace describes. Streams are global to the file: a system
//! prompt every session opens with is one stream they all name.
//!
//! `after` lists the requests of the session that must finish before this one
//! is sent, by index; left out, it is the request before this one. `delay` is
//! the seconds from the last of those finishing (from the session's start for
//! a request with none) to sending this one. `t`, the recorded send time, is
//! accepted and not used.

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use serde::Deserialize;
use smallvec::SmallVec;

/// Prompt tokens are drawn from `TOKEN_BASE..TOKEN_BASE + TOKEN_RANGE`, which
/// every served vocabulary holds and which the simulated output never emits.
const TOKEN_BASE: i64 = 1_000;
const TOKEN_RANGE: u64 = 30_000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSession {
    requests: Vec<RawRequest>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRequest {
    prompt: Vec<[u64; 3]>,
    out: usize,
    #[serde(default)]
    after: Option<Vec<usize>>,
    #[serde(default)]
    delay: f64,
    #[serde(default)]
    reply: Option<[u64; 2]>,
    #[serde(default)]
    warmup: bool,
    #[serde(default)]
    after_warmup: bool,
    /// When the recording sent the request (`agentx_to_trace.py` writes it).
    /// The engine-kv `AgentX` sim starts sessions partway by it; this replay
    /// paces requests by `after` and `delay` alone.
    #[serde(default, rename = "t")]
    _sent_at: Option<f64>,
}

/// A session: requests that wait on each other.
#[derive(Debug)]
pub struct Session {
    pub requests: Vec<Request>,
}

#[derive(Debug)]
pub struct Request {
    prompt: Vec<[u64; 3]>,
    pub prompt_len: usize,
    /// Tokens to generate, at least one.
    pub out: usize,
    /// Earlier requests of the session this one waits for.
    pub after: SmallVec<[usize; 2]>,
    /// Nanoseconds from the last of `after` finishing to sending this one.
    pub delay_ns: u64,
    /// The content `[stream, start]` its output takes, so a later prompt
    /// naming that span reuses the output's KV.
    pub reply: Option<[u64; 2]>,
    /// A warm-up request, which the client finishes before it starts the
    /// load proper.
    pub warmup: bool,
    /// Also waits until every warm-up request of the trace has finished, as
    /// a benchmark client that starts its sessions together after the warm-up
    /// does.
    pub after_warmup: bool,
}

impl Request {
    /// The prompt's tokens.
    #[must_use]
    pub fn tokens(&self) -> SmallVec<[i64; 128]> {
        let mut tokens = SmallVec::with_capacity(self.prompt_len);
        for &[stream, start, len] in &self.prompt {
            tokens.extend((start..start + len).map(|offset| token(stream, offset)));
        }
        tokens
    }
}

/// The token at `offset` of content stream `stream`: a splitmix64 mix of the
/// two, so equal content addresses give equal tokens and nothing else does.
pub(crate) fn token(stream: u64, offset: u64) -> i64 {
    let mut z = stream
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(offset)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    TOKEN_BASE + i64::try_from(z % TOKEN_RANGE).expect("below the token range")
}

/// Reads the sessions of the trace at `path`.
pub fn load(path: &Path) -> Result<Vec<Session>, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read(BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads the sessions of a trace given as text.
pub fn parse(trace: &str) -> Result<Vec<Session>, String> {
    read(trace.as_bytes())
}

fn read(trace: impl Read) -> Result<Vec<Session>, String> {
    let mut sessions = Vec::new();
    for raw in serde_json::Deserializer::from_reader(trace).into_iter::<RawSession>() {
        let raw = raw.map_err(|e| e.to_string())?;
        let index = sessions.len();
        sessions.push(session(raw).map_err(|e| format!("session {index}: {e}"))?);
    }
    if sessions.is_empty() {
        return Err("the trace has no sessions".into());
    }
    Ok(sessions)
}

fn session(raw: RawSession) -> Result<Session, String> {
    if raw.requests.is_empty() {
        return Err("a session has no requests".into());
    }
    let requests = raw
        .requests
        .into_iter()
        .enumerate()
        .map(|(index, raw)| request(index, raw).map_err(|e| format!("request {index}: {e}")))
        .collect::<Result<_, _>>()?;
    Ok(Session { requests })
}

fn request(index: usize, raw: RawRequest) -> Result<Request, String> {
    let prompt_len = raw
        .prompt
        .iter()
        .try_fold(0_u64, |total, &[_, start, len]| {
            start.checked_add(len)?;
            total.checked_add(len)
        })
        .and_then(|len| usize::try_from(len).ok())
        .ok_or("the prompt's spans overflow")?;
    if prompt_len == 0 {
        return Err("the prompt is empty".into());
    }
    let after: SmallVec<[usize; 2]> = match raw.after {
        Some(after) => after.into_iter().collect(),
        None => index.checked_sub(1).into_iter().collect(),
    };
    if let Some(bad) = after.iter().find(|&&dep| dep >= index) {
        return Err(format!("`after` names request {bad}, which is not earlier"));
    }
    if !raw.delay.is_finite() || raw.delay < 0.0 {
        return Err(format!("`delay` is {}, not a non-negative time", raw.delay));
    }
    Ok(Request {
        prompt: raw.prompt,
        prompt_len,
        out: raw.out.max(1),
        after,
        delay_ns: seconds_to_ns(raw.delay),
        reply: raw.reply,
        warmup: raw.warmup,
        after_warmup: raw.after_warmup,
    })
}

/// `seconds` as whole nanoseconds; the caller has checked it is finite and
/// non-negative.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // saturates
#[must_use]
pub fn seconds_to_ns(seconds: f64) -> u64 {
    (seconds * 1e9).round() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prompts share tokens exactly where their spans name the same content,
    /// which is what makes the prefix cache see a trace's sharing.
    #[test]
    fn prompts_share_tokens_where_their_spans_name_the_same_content() {
        let sessions = parse(
            r#"{"requests": [
                {"prompt": [[0, 0, 100], [7, 0, 20]], "out": 5},
                {"prompt": [[0, 0, 100], [7, 0, 50]], "out": 5, "delay": 1.5},
                {"prompt": [[0, 0, 100], [8, 0, 50]], "out": 0, "after": [0]}
            ]}"#,
        )
        .expect("a valid session");
        let [a, b, c] = &sessions[0].requests[..] else {
            panic!("three requests")
        };
        let (ta, tb, tc) = (a.tokens(), b.tokens(), c.tokens());
        assert_eq!(ta.len(), 120);
        assert_eq!(ta[..], tb[..120], "b extends a");
        assert_eq!(tb[..100], tc[..100], "c shares the first stream only");
        assert_ne!(tb[100..], tc[100..]);
        assert!(
            ta.iter()
                .all(|t| (TOKEN_BASE..TOKEN_BASE + 30_000).contains(t))
        );

        assert!(a.after.is_empty());
        assert_eq!(b.after[..], [0], "the request before, by default");
        assert_eq!(b.delay_ns, 1_500_000_000);
        assert_eq!(c.after[..], [0]);
        assert_eq!(c.out, 1, "every request generates a token");
    }

    #[test]
    fn a_request_waits_only_for_earlier_ones() {
        let err = parse(r#"{"requests": [{"prompt": [[0, 0, 4]], "out": 1, "after": [0]}]}"#)
            .expect_err("a request cannot wait for itself");
        assert!(err.contains("not earlier"), "{err}");
    }
}
