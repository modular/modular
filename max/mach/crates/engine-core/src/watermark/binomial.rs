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
//! Per-request binomial watermark state for speculative decode slots.
//!
//! A request carries eight packed configuration words. Its state holds the
//! rolling context window, the reasoning flag and an index of the context
//! hashes the request has already marked. The state stays in the request's
//! pool row from step to step. When a request starts or restarts its state,
//! the host builds the row's non-zero parts and the executor writes them to
//! the zeroed row. The scorer that reads the row is not part of the engine.

use std::collections::{BTreeMap, HashSet};

use engine_telemetry::timing::WatermarkAdmission;

use super::{
    STATE, WatermarkDecision, WatermarkParameters, WatermarkRequest, WatermarkSession, is_greedy,
    size,
};
use crate::{EngineError, SamplerConfig, ready_batch::StateSegment};

/// Configuration words per request.
pub const WORDS: usize = 8;
/// The artifact dim that bounds the context hashes a request records. A
/// request records every context it marks up to this bound, so an export
/// sets it to its max length.
const CAPACITY_DIM: &str = "watermark_capacity";
/// The artifact dim of the tokens in a context.
const WINDOW_DIM: &str = "watermark_window";
/// A header word, the count of recorded contexts and the configuration words,
/// each in two halves, precede the ring.
const HEADER_WORDS: usize = 2 + 2 * WORDS;

const FLAGS: usize = 4;
/// The configuration words' layout version, in bits 8 to 15 of the flags.
const LAYOUT_VERSION: u64 = 1;
/// The longest payload: the words carry it in one `u64`.
const MAX_PAYLOAD_BITS: usize = 64;
const PROMPT_IN_REASONING: u64 = 1 << 1;
const BINOMIAL: u64 = 1 << 2;
const REASONING_OPEN: usize = 6;
const REASONING_CLOSE: usize = 7;
const SKIP_REASONING: u64 = 1;
const NO_MARKER: u64 = u64::MAX;

const INITIALIZED: u32 = 1;
const REASONING_DONE: u32 = 1 << 1;

/// The exported context width and hash capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub window: usize,
    pub capacity: usize,
}

impl Dims {
    /// # Errors
    /// The artifact records no positive size.
    pub(super) fn from_artifact(dims: &BTreeMap<String, i64>) -> Result<Self, String> {
        Ok(Self {
            window: size(dims, WINDOW_DIM)?,
            capacity: size(dims, CAPACITY_DIM)?,
        })
    }

    /// The index's chain heads: `capacity / 4` rounded up to a power of two,
    /// at least one.
    #[must_use]
    pub fn buckets(self) -> usize {
        let bits = self.capacity.saturating_sub(1).bit_width();
        1 << bits.saturating_sub(2)
    }

    /// One request's state row in 32-bit words: the header, the count, the
    /// configuration, the ring, the chain heads, then a hash and a link per
    /// recorded context.
    #[must_use]
    pub fn slot_words(self) -> usize {
        HEADER_WORDS + self.window + self.buckets() + 2 * self.capacity
    }

    fn heads(self) -> usize {
        HEADER_WORDS + self.window
    }

    fn hashes(self) -> usize {
        self.heads() + self.buckets()
    }

    fn links(self) -> usize {
        self.hashes() + self.capacity
    }
}

/// Which requests the deployment watermarks when a request says nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Only a request whose `watermark` object asks for it.
    #[default]
    PerRequest,
    /// Every request, unless its object sets `enabled: false`.
    DefaultEnabled,
    /// Every request; `enabled: false` is refused.
    EnforceAll,
}

impl Mode {
    /// The mode a `--watermark-mode` value names.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "per_request" => Some(Self::PerRequest),
            "default_enabled" => Some(Self::DefaultEnabled),
            "enforce_all" => Some(Self::EnforceAll),
            _ => None,
        }
    }
}

/// The deployment's defaults for the profile's requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    mode: Mode,
    /// The default strength, as the `f32` bits the scorer reads.
    delta: u32,
    /// Leave the reasoning span unwatermarked for a request that does not
    /// set `reasoning`.
    skip_reasoning: bool,
}

impl Settings {
    /// Checks the settings as the reference checks its server at startup.
    ///
    /// # Errors
    /// The message names the rule and quotes no value.
    pub fn new(mode: Mode, delta: f64, skip_reasoning: bool) -> Result<Self, String> {
        if !is_strength(delta) {
            return Err("--watermark-delta must be a finite float32 number >= 0".into());
        }
        if mode != Mode::PerRequest && delta == 0.0 {
            return Err(
                "--watermark-mode default_enabled and enforce_all need --watermark-delta > 0, \
                 or every request would be served unwatermarked"
                    .into(),
            );
        }
        Ok(Self {
            mode,
            delta: strength(delta),
            skip_reasoning,
        })
    }
}

/// A strength the scorer can hold: finite, at least 0, and within `float32`,
/// as the reference checks it.
fn is_strength(delta: f64) -> bool {
    delta.is_finite() && delta >= 0.0 && delta <= f64::from(f32::MAX)
}

impl Settings {
    /// Whether the settings change what a request gets by default: a mode
    /// other than per-request, or a default strength.
    #[must_use]
    pub fn sets_request_defaults(&self) -> bool {
        self.mode != Mode::PerRequest || self.delta != 0
    }
}

/// The reference stores the strength as `float32`, rounded to nearest.
#[allow(clippy::cast_possible_truncation)]
fn strength(delta: f64) -> u32 {
    (delta as f32).to_bits()
}

/// The binomial profile, which an artifact records as `binomial`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    dims: Dims,
    settings: Settings,
}

/// A request's object after the reference's normalization.
#[derive(Default)]
struct Asked<'a> {
    enabled: Option<bool>,
    key: Option<u64>,
    context_window: Option<u64>,
    message: Option<&'a str>,
    hash_key: Option<u64>,
    delta: Option<f64>,
    reasoning: Option<bool>,
}

impl Asked<'_> {
    fn has_overrides(&self) -> bool {
        self.key.is_some()
            || self.message.is_some()
            || self.hash_key.is_some()
            || self.delta.is_some()
            || self.reasoning.is_some()
    }
}

fn refuse(message: &'static str) -> EngineError {
    EngineError::InvalidWatermark(message)
}

/// A hex key of 1 to 16 digits, with an optional `0x`, as its 64 bits.
fn parse_key(text: &str) -> Result<u64, EngineError> {
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    if !(1..=16).contains(&digits.len()) {
        return Err(refuse("watermark key must contain 1 to 16 hex digits"));
    }
    if !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(refuse("watermark key must contain only hex digits"));
    }
    u64::from_str_radix(digits, 16)
        .map_err(|_| refuse("watermark key must contain only hex digits"))
}

impl Config {
    /// The profile with the reference's default settings.
    #[must_use]
    pub fn new(dims: Dims) -> Self {
        Self::with_settings(dims, Settings::default())
    }

    #[must_use]
    pub fn with_settings(dims: Dims, settings: Settings) -> Self {
        Self { dims, settings }
    }

    /// The reference's `normalize_watermark_request`, over the fields the
    /// orchestrator has already typed.
    fn normalize(
        params: &WatermarkParameters,
        markers: Option<[i64; 2]>,
    ) -> Result<Asked<'_>, EngineError> {
        if params
            .version
            .as_deref()
            .is_some_and(|version| version != "v1")
        {
            return Err(refuse("watermark version is not supported; supported: v1"));
        }
        if params.reasoning == Some(false) && markers.is_none() {
            return Err(refuse(
                "watermark reasoning=false needs a model whose format names single-token \
                 reasoning markers",
            ));
        }
        let message = params.message.as_deref();
        if let Some(bits) = message {
            if bits.is_empty() || !bits.bytes().all(|bit| bit == b'0' || bit == b'1') {
                return Err(refuse(
                    "watermark message must be a non-empty binary string of 0/1",
                ));
            }
            if bits.len() > MAX_PAYLOAD_BITS {
                return Err(refuse("watermark message must be at most 64 bits"));
            }
        }
        if params.delta.is_some_and(|delta| !is_strength(delta)) {
            return Err(refuse(
                "watermark delta must be a finite float32 number >= 0",
            ));
        }
        let key = params.key.as_deref().map(parse_key).transpose()?;
        if params.context_window == Some(0) {
            return Err(refuse(
                "watermark context_window must be a positive integer",
            ));
        }
        Ok(Asked {
            enabled: params.enabled,
            key,
            context_window: params.context_window,
            message,
            hash_key: params.hash_key,
            delta: params.delta,
            reasoning: params.reasoning,
        })
    }

    /// The reference's `resolve_watermark_request` and the row its batch
    /// config builds, as the request's configuration words. Refusals name
    /// the rule and never quote a key or payload.
    pub(super) fn admit(
        &self,
        request: Option<&WatermarkRequest>,
        sampling: &SamplerConfig,
        markers: Option<[i64; 2]>,
        prompt: &[i64],
    ) -> Result<WatermarkDecision, EngineError> {
        let skipped = |status| {
            Ok(WatermarkDecision {
                status,
                session: None,
            })
        };
        let asked = match request {
            None => None,
            Some(WatermarkRequest::Deployment(enabled)) => Some(Asked {
                enabled: Some(*enabled),
                ..Asked::default()
            }),
            Some(WatermarkRequest::Parameters(params)) => Some(Self::normalize(params, markers)?),
        };
        let window = u64::try_from(self.dims.window).expect("a window fits u64");
        if asked
            .as_ref()
            .and_then(|asked| asked.context_window)
            .is_some_and(|asked| asked > window)
        {
            return Err(refuse(
                "request watermark context_window cannot exceed the server's watermark \
                 context_window",
            ));
        }
        let enabled = match &asked {
            None => self.settings.mode != Mode::PerRequest,
            Some(asked) if asked.enabled == Some(false) => {
                if asked.has_overrides() {
                    return Err(refuse(
                        "request watermark key/message/hash_key/delta/reasoning cannot be \
                         combined with enabled=false",
                    ));
                }
                if self.settings.mode == Mode::EnforceAll {
                    return Err(refuse(
                        "request watermark enabled=false is not allowed when the server sets \
                         watermark enforce_all",
                    ));
                }
                false
            }
            Some(asked) => {
                if asked.enabled != Some(true) && !asked.has_overrides() {
                    return Err(refuse(
                        "request watermark must set enabled, key, message, hash_key, delta, or \
                         reasoning",
                    ));
                }
                true
            }
        };
        if !enabled {
            return skipped(WatermarkAdmission::NotRequested);
        }
        let asked = asked.unwrap_or_default();
        let Some(message) = asked.message else {
            return Err(refuse(
                "watermarking is on for this request but no payload was given: set \
                 watermark.message to 1 to 64 bits of 0/1, or watermark.enabled=false; the \
                 server has no default payload",
            ));
        };
        let Some(key) = asked.hash_key.or(asked.key) else {
            return Err(refuse(
                "watermarking is on for this request but no key was given: set \
                 watermark.hash_key (an integer) or watermark.key (16 hex characters), or \
                 watermark.enabled=false; the server has no default key",
            ));
        };
        if asked.context_window.is_some_and(|asked| asked != window) {
            return Err(refuse(
                "watermark context_window must equal the server's watermark context_window in \
                 binomial mode; omit it from the request",
            ));
        }
        if is_greedy(sampling) {
            return skipped(WatermarkAdmission::Greedy);
        }
        let words = self.words(&asked, message, key, markers, prompt);
        Ok(WatermarkDecision {
            status: WatermarkAdmission::Applied { marker: None },
            session: Some(WatermarkSession::Binomial(self.session(words))),
        })
    }

    /// The request's configuration words, in the layout the scorer reads.
    fn words(
        &self,
        asked: &Asked<'_>,
        message: &str,
        key: u64,
        markers: Option<[i64; 2]>,
        prompt: &[i64],
    ) -> [u64; WORDS] {
        let payload = message
            .bytes()
            .enumerate()
            .fold(0u64, |bits, (i, bit)| bits | (u64::from(bit == b'1') << i));
        let mask = u64::MAX >> (MAX_PAYLOAD_BITS - message.len());
        let delta = asked.delta.map_or(self.settings.delta, strength);
        let mut flags = LAYOUT_VERSION << 8 | BINOMIAL;
        if markers.is_some()
            && asked
                .reasoning
                .map_or(self.settings.skip_reasoning, |reasoning| !reasoning)
        {
            flags |= SKIP_REASONING;
        }
        if markers.is_some_and(|markers| ends_in_reasoning(prompt, markers)) {
            flags |= PROMPT_IN_REASONING;
        }
        let [open, close] = markers.map_or([NO_MARKER; 2], |markers| {
            markers.map(|id| u64::try_from(id).expect("a marker id is non-negative"))
        });
        let window = u64::try_from(self.dims.window).expect("a window fits u64");
        [
            key,
            payload,
            mask,
            u64::from(delta),
            flags,
            window,
            open,
            close,
        ]
    }

    #[must_use]
    pub fn session(&self, words: [u64; WORDS]) -> Session {
        // Marker words come from the artifact's reasoning token ids, never from
        // a request, so a word that is neither a token id nor the sentinel is
        // a packing bug.
        let [open, close] = [words[REASONING_OPEN], words[REASONING_CLOSE]];
        let id = |word: u64| {
            let id = i64::try_from(word).ok();
            debug_assert!(id.is_some(), "a reasoning marker word is a token id");
            id
        };
        let markers = (open != NO_MARKER && close != NO_MARKER)
            .then(|| Some([id(open)?, id(close)?]))
            .flatten();
        Session {
            words,
            dims: self.dims,
            markers,
        }
    }
}

/// An admitted request's immutable configuration.
#[derive(Clone, PartialEq, Eq)]
pub struct Session {
    words: [u64; WORDS],
    dims: Dims,
    /// The reasoning markers the words name, checked once here so `row()`
    /// never has to.
    markers: Option<[i64; 2]>,
}

impl std::fmt::Debug for Session {
    // The words hold the key and the payload.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("dims", &self.dims)
            .finish_non_exhaustive()
    }
}

impl Session {
    fn markers(&self) -> Option<[i64; 2]> {
        self.markers
    }

    /// The state row after `prompt` and `generated`.
    pub(super) fn start(
        &self,
        prompt: &[i64],
        generated: &[i64],
        greedy: bool,
    ) -> Vec<StateSegment> {
        let Dims { window, capacity } = self.dims;
        let markers = self.markers();
        let tokens = || prompt.iter().chain(generated);
        let last_marker_opens = |iter: &mut dyn Iterator<Item = &i64>| {
            markers.is_some_and(|[open, close]| {
                iter.filter(|&&t| t == open || t == close)
                    .last()
                    .is_some_and(|&t| t == open)
            })
        };
        let inside_reasoning = last_marker_opens(&mut tokens());
        let mut hashes = Vec::new();
        if !greedy && !generated.is_empty() {
            let skip = self.words[FLAGS] & SKIP_REASONING != 0;
            let mut inside = skip && last_marker_opens(&mut prompt.iter());
            let mut seen = HashSet::new();
            let all: Vec<i64> = tokens().copied().collect();
            for p in prompt.len()..all.len() {
                if hashes.len() >= capacity {
                    break;
                }
                // A position's context is judged before its own token.
                let was_inside = inside;
                if skip && let Some([open, close]) = markers {
                    if all[p] == open {
                        inside = true;
                    } else if all[p] == close {
                        inside = false;
                    }
                }
                if was_inside || p < window {
                    continue;
                }
                let hash = context_hash(&all[p - window..p]);
                if seen.insert(hash) {
                    hashes.push(hash);
                }
            }
        }
        let tail_len = window.min(prompt.len() + generated.len());
        let tail: Vec<u32> = tokens()
            .skip(prompt.len() + generated.len() - tail_len)
            .map(|&t| low_bits(t).cast_unsigned())
            .collect();
        self.row(inside_reasoning, &tail, &hashes)
    }

    /// Lays out the header, the configuration, the ring holding `tail` with the
    /// next write at its oldest entry, and the chained index the scorer would
    /// have built by recording `hashes` in order. A zero head or link ends a
    /// chain. A first sample has no index, so it uploads just the first part.
    fn row(&self, inside_reasoning: bool, tail: &[u32], hashes: &[u32]) -> Vec<StateSegment> {
        let dims = self.dims;
        let count = |n: usize| u32::try_from(n).expect("a state's counts fit u32");
        let length = count(tail.len());
        let write = length % count(dims.window);
        let done = if inside_reasoning { 0 } else { REASONING_DONE };
        let header = [
            INITIALIZED | done | (length << 8) | (write << 16),
            count(hashes.len()),
        ];
        let bytes = |words: &[u32]| -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        let config: Vec<u8> = (self.words.iter())
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let segment = |at: usize, bytes: Vec<u8>| StateSegment {
            state: STATE,
            offset: at * 4,
            bytes: bytes.into(),
        };
        let mut segments = vec![segment(0, [bytes(&header), config, bytes(tail)].concat())];
        if !hashes.is_empty() {
            let mut heads = vec![0u32; dims.buckets()];
            let mut links = vec![0u32; hashes.len()];
            let mask = count(dims.buckets() - 1);
            for (entry, &hash) in hashes.iter().enumerate() {
                let head = &mut heads[(hash & mask) as usize];
                links[entry] = *head;
                *head = count(entry + 1);
            }
            segments.extend([
                segment(dims.heads(), bytes(&heads)),
                segment(dims.hashes(), bytes(hashes)),
                segment(dims.links(), bytes(&links)),
            ]);
        }
        segments
    }
}

/// `MurmurHash3_x86_32` with seed zero over the low 32 bits of each token.
#[must_use]
pub fn context_hash(tokens: &[i64]) -> u32 {
    const C1: u32 = 0xCC9E_2D51;
    const C2: u32 = 0x1B87_3593;
    let mut h = 0u32;
    for &token in tokens {
        let k = low_bits(token).cast_unsigned();
        h ^= k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xE654_6B64);
    }
    let len = u32::try_from(tokens.len() * 4).expect("a context window fits u32");
    let mut h = h ^ len;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

/// Whether `prompt` ends inside an open reasoning span: its last marker is
/// the open one.
fn ends_in_reasoning(prompt: &[i64], [open, close]: [i64; 2]) -> bool {
    prompt.iter().rev().find(|&&id| id == open || id == close) == Some(&open)
}

/// Token ids above `i32::MAX`, such as media placeholders, keep their low
/// 32 bits, which is all the context hash reads.
#[allow(clippy::cast_possible_truncation)]
fn low_bits(token: i64) -> i32 {
    token as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: Dims = Dims {
        window: 4,
        capacity: 8,
    };

    fn words(skip: bool, markers: Option<[u64; 2]>) -> [u64; WORDS] {
        let [open, close] = markers.unwrap_or([NO_MARKER; 2]);
        [
            123,
            13,
            15,
            1_073_741_824,
            0x104 | u64::from(skip),
            4,
            open,
            close,
        ]
    }

    /// The whole row the engine ends up with: zeros, then the segments.
    fn row(session: &Session, prompt: &[i64], generated: &[i64], greedy: bool) -> Vec<u32> {
        let mut words = vec![0u32; session.dims.slot_words()];
        for segment in session.start(prompt, generated, greedy) {
            let part = segment.bytes.as_chunks::<4>().0;
            for (word, &bytes) in words[segment.offset / 4..].iter_mut().zip(part) {
                *word = u32::from_le_bytes(bytes);
            }
        }
        words
    }

    /// The tokens the row's ring holds, oldest first.
    fn tail(row: &[u32]) -> &[u32] {
        let length = (row[0] >> 8 & 0xFF) as usize;
        &row[HEADER_WORDS..HEADER_WORDS + length]
    }

    /// The distinct contexts the row records, in commit order.
    fn hashes(row: &[u32], dims: Dims) -> &[u32] {
        &row[dims.hashes()..dims.hashes() + row[1] as usize]
    }

    #[test]
    fn the_artifact_sizes_the_row() {
        let artifact = |window, capacity| {
            BTreeMap::from([
                (WINDOW_DIM.to_owned(), window),
                (CAPACITY_DIM.to_owned(), capacity),
            ])
        };
        // A long context sizes the index to it.
        let dims = Dims::from_artifact(&artifact(4, 262_144)).unwrap();
        let long = Dims {
            window: 4,
            capacity: 262_144,
        };
        assert_eq!(dims, long);
        assert_eq!(dims.buckets(), 65_536);
        assert_eq!(dims.slot_words(), 18 + 4 + 65_536 + 2 * 262_144);
        let err = Dims::from_artifact(&artifact(4, 0)).unwrap_err();
        assert!(err.contains(CAPACITY_DIM), "{err}");
        let err = Dims::from_artifact(&BTreeMap::new()).unwrap_err();
        assert!(err.contains(WINDOW_DIM), "{err}");
    }

    fn asked(set: impl FnOnce(&mut WatermarkParameters)) -> WatermarkRequest {
        let mut params = WatermarkParameters::default();
        set(&mut params);
        WatermarkRequest::Parameters(Box::new(params))
    }

    /// A payload and a key: the least an accepted request sends.
    fn marked(params: &mut WatermarkParameters) {
        params.message = Some("1011".into());
        params.hash_key = Some(123);
    }

    fn sampled() -> SamplerConfig {
        SamplerConfig {
            temperature: 1.0,
            top_k: 8,
            ..Default::default()
        }
    }

    const MARKERS: Option<[i64; 2]> = Some([900, 901]);

    /// One case per rule of the reference's request checks, with the message
    /// the client sees.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn each_request_rule_refuses_with_its_message() {
        let per_request = Config::new(DIMS);
        let enforced =
            Config::with_settings(DIMS, Settings::new(Mode::EnforceAll, 3.0, false).unwrap());
        let cases = [
            (
                "a version other than v1",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.version = Some("v2".into());
                })),
                "watermark version is not supported; supported: v1",
            ),
            (
                "reasoning off on a model without markers",
                &per_request,
                None,
                Some(asked(|p| {
                    marked(p);
                    p.reasoning = Some(false);
                })),
                "watermark reasoning=false needs a model whose format names single-token \
                 reasoning markers",
            ),
            (
                "a payload that is not binary",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.message = Some("102".into());
                })),
                "watermark message must be a non-empty binary string of 0/1",
            ),
            (
                "an empty payload",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.message = Some(String::new());
                })),
                "watermark message must be a non-empty binary string of 0/1",
            ),
            (
                "a payload over 64 bits",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.message = Some("1".repeat(65));
                })),
                "watermark message must be at most 64 bits",
            ),
            (
                "a negative delta",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.delta = Some(-1.0);
                })),
                "watermark delta must be a finite float32 number >= 0",
            ),
            (
                "a delta beyond float32",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.delta = Some(1e39);
                })),
                "watermark delta must be a finite float32 number >= 0",
            ),
            (
                "a key over 16 hex digits",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    p.message = Some("1".into());
                    p.key = Some("0x00000000000000001".into());
                })),
                "watermark key must contain 1 to 16 hex digits",
            ),
            (
                "a key that is not hex",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    p.message = Some("1".into());
                    p.key = Some("xyz".into());
                })),
                "watermark key must contain only hex digits",
            ),
            (
                "a zero context window",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.context_window = Some(0);
                })),
                "watermark context_window must be a positive integer",
            ),
            (
                "a context window over the server's",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.context_window = Some(5);
                })),
                "request watermark context_window cannot exceed the server's watermark \
                 context_window",
            ),
            (
                "a context window under the server's",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.context_window = Some(3);
                })),
                "watermark context_window must equal the server's watermark context_window in \
                 binomial mode; omit it from the request",
            ),
            (
                "an opt-out with another field",
                &per_request,
                MARKERS,
                Some(asked(|p| {
                    marked(p);
                    p.enabled = Some(false);
                })),
                "request watermark key/message/hash_key/delta/reasoning cannot be combined with \
                 enabled=false",
            ),
            (
                "an opt-out under enforce_all",
                &enforced,
                MARKERS,
                Some(asked(|p| p.enabled = Some(false))),
                "request watermark enabled=false is not allowed when the server sets watermark \
                 enforce_all",
            ),
            (
                "an object that sets nothing",
                &per_request,
                MARKERS,
                Some(asked(|_| {})),
                "request watermark must set enabled, key, message, hash_key, delta, or reasoning",
            ),
            (
                "no payload",
                &per_request,
                MARKERS,
                Some(asked(|p| p.hash_key = Some(123))),
                "watermarking is on for this request but no payload was given: set \
                 watermark.message to 1 to 64 bits of 0/1, or watermark.enabled=false; the \
                 server has no default payload",
            ),
            (
                "no key",
                &per_request,
                MARKERS,
                Some(asked(|p| p.message = Some("1".into()))),
                "watermarking is on for this request but no key was given: set \
                 watermark.hash_key (an integer) or watermark.key (16 hex characters), or \
                 watermark.enabled=false; the server has no default key",
            ),
            (
                "enforce_all and no object, which carries no payload",
                &enforced,
                MARKERS,
                None,
                "watermarking is on for this request but no payload was given: set \
                 watermark.message to 1 to 64 bits of 0/1, or watermark.enabled=false; the \
                 server has no default payload",
            ),
        ];
        for (rule, config, markers, request, want) in cases {
            match config.admit(request.as_ref(), &sampled(), markers, &[1]) {
                Err(EngineError::InvalidWatermark(got)) => assert_eq!(got, want, "{rule}"),
                other => panic!("{rule}: expected a refusal, got {other:?}"),
            }
        }
    }

    /// Accepted requests' configuration words. The first three are the
    /// reference's own packing of the same requests.
    #[test]
    fn accepted_requests_pack_the_reference_words() {
        const MAX: u64 = u64::MAX;
        let per_request = Config::new(DIMS);
        let defaults =
            Config::with_settings(DIMS, Settings::new(Mode::PerRequest, 1.25, true).unwrap());
        let plain = [11, 22, 33, 44, 55];
        let cases = [
            (
                "a payload, a key and a strength",
                &per_request,
                &plain[..],
                Some(asked(|p| {
                    marked(p);
                    p.delta = Some(2.0);
                })),
                [123, 13, 15, 0x4000_0000, 260, 4, 900, 901],
            ),
            (
                "a 64-bit payload and the largest key",
                &per_request,
                &plain[..],
                Some(asked(|p| {
                    p.message = Some("10".repeat(32));
                    p.hash_key = Some(MAX);
                    p.delta = Some(1.0);
                })),
                [
                    MAX,
                    0x5555_5555_5555_5555,
                    MAX,
                    0x3F80_0000,
                    260,
                    4,
                    900,
                    901,
                ],
            ),
            (
                "the smallest signed key, as the orchestrator folds it",
                &per_request,
                &plain[..],
                Some(asked(|p| {
                    p.message = Some("0".into());
                    p.hash_key = Some(1 << 63);
                    p.delta = Some(0.5);
                })),
                [1 << 63, 0, 1, 0x3F00_0000, 260, 4, 900, 901],
            ),
            (
                "reasoning off, on a prompt that ends inside reasoning",
                &per_request,
                &[11, 900, 33][..],
                Some(asked(|p| {
                    marked(p);
                    p.reasoning = Some(false);
                })),
                [123, 13, 15, 0, 263, 4, 900, 901],
            ),
            (
                "a hex key in place of hash_key",
                &per_request,
                &plain[..],
                Some(asked(|p| {
                    p.message = Some("1".into());
                    p.key = Some("0x00ff".into());
                })),
                [255, 1, 1, 0, 260, 4, 900, 901],
            ),
            (
                "the server's strength and reasoning default",
                &defaults,
                &plain[..],
                Some(asked(marked)),
                [123, 13, 15, 0x3FA0_0000, 261, 4, 900, 901],
            ),
        ];
        for (rule, config, prompt, request, want) in cases {
            let decision = config
                .admit(request.as_ref(), &sampled(), MARKERS, prompt)
                .unwrap_or_else(|e| panic!("{rule}: {e}"));
            let Some(WatermarkSession::Binomial(session)) = decision.session else {
                panic!("{rule}: expected a binomial session");
            };
            assert_eq!(session.words, want, "{rule}");
        }
    }

    #[test]
    fn greedy_rows_and_opt_outs_carry_no_session() {
        let config = Config::new(DIMS);
        let asked = WatermarkRequest::Parameters(Box::new(WatermarkParameters {
            message: Some("1".into()),
            hash_key: Some(5),
            ..Default::default()
        }));
        let greedy = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let decision = config.admit(Some(&asked), &greedy, None, &[1]).unwrap();
        assert_eq!(decision.status, WatermarkAdmission::Greedy);
        assert!(decision.session.is_none());
        let off = WatermarkRequest::Deployment(false);
        let decision = config
            .admit(Some(&off), &SamplerConfig::default(), None, &[1])
            .unwrap();
        assert_eq!(decision.status, WatermarkAdmission::NotRequested);
        // Watermarking needs a payload, which the deployment switch lacks.
        assert!(matches!(
            config.admit(
                Some(&WatermarkRequest::Deployment(true)),
                &SamplerConfig::default(),
                None,
                &[1]
            ),
            Err(EngineError::InvalidWatermark(_))
        ));
    }

    #[test]
    fn settings_refuse_a_default_mode_that_marks_nothing() {
        assert!(Settings::new(Mode::DefaultEnabled, 0.0, false).is_err());
        assert!(Settings::new(Mode::PerRequest, f64::NAN, false).is_err());
        assert!(Settings::new(Mode::PerRequest, 1e39, false).is_err());
        // A request's delta must also fit the scorer's float32.
        let config = Config::new(DIMS);
        let delta = |delta| {
            let asked = WatermarkRequest::Parameters(Box::new(WatermarkParameters {
                message: Some("1".into()),
                hash_key: Some(5),
                delta: Some(delta),
                ..Default::default()
            }));
            let sampling = SamplerConfig {
                temperature: 1.0,
                top_k: 8,
                ..Default::default()
            };
            config.admit(Some(&asked), &sampling, None, &[1])
        };
        assert!(delta(f64::from(f32::MAX)).is_ok());
        assert!(matches!(delta(1e39), Err(EngineError::InvalidWatermark(_))));
        assert!(Settings::new(Mode::EnforceAll, 2.0, true).is_ok());
        assert!(
            !Settings::new(Mode::PerRequest, 0.0, true)
                .unwrap()
                .sets_request_defaults()
        );
        assert!(
            Settings::new(Mode::PerRequest, 0.5, false)
                .unwrap()
                .sets_request_defaults()
        );
    }

    #[test]
    fn the_context_hash_is_murmur3_over_little_endian_words() {
        // MurmurHash3_x86_32(seed 0) of the bytes 01 00 00 00 02 00 00 00.
        assert_eq!(context_hash(&[1, 2]), 0xC364_2E86);
        assert_eq!(context_hash(&[]), 0);
        assert_eq!(context_hash(&[1 << 32 | 7]), context_hash(&[7]));
    }

    #[test]
    fn a_first_sample_seeds_only_the_prompt_tail() {
        let session = Config::new(DIMS).session(words(false, Some([8, 9])));
        let start = row(&session, &[1, 2, 8, 3, 4, 5], &[], false);
        assert_eq!(tail(&start), [8, 3, 4, 5]);
        assert!(hashes(&start, DIMS).is_empty());
        assert_eq!(start[0] & REASONING_DONE, 0, "inside reasoning");
        let short = row(&session, &[1, 9], &[], false);
        assert_eq!(tail(&short), [1, 9]);
        assert_eq!(short[0] & REASONING_DONE, REASONING_DONE);
        // It uploads only the header, the configuration and the ring.
        let segments = session.start(&[1, 9], &[], false);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].bytes.len(), (HEADER_WORDS + 2) * 4);
    }

    #[test]
    fn a_restart_records_each_distinct_generated_context_once() {
        let session = Config::new(DIMS).session(words(false, None));
        let prompt = [1, 2, 3, 4];
        let generated = [5, 1, 2, 3, 4, 6, 7];
        let start = row(&session, &prompt, &generated, false);
        let all: Vec<i64> = prompt.iter().chain(&generated).copied().collect();
        let expected: Vec<u32> =
            (4..all.len())
                .map(|p| context_hash(&all[p - 4..p]))
                .fold(Vec::new(), |mut seen, h| {
                    if !seen.contains(&h) {
                        seen.push(h);
                    }
                    seen
                });
        // The context [1, 2, 3, 4] recurs at position 8, older than any suffix.
        assert_eq!(expected.len(), generated.len() - 1);
        assert_eq!(hashes(&start, DIMS), expected);
        assert_eq!(tail(&start), [3, 4, 6, 7]);
        assert!(hashes(&row(&session, &prompt, &generated, true), DIMS).is_empty());
    }

    #[test]
    fn a_restart_stops_at_capacity_and_skips_reasoning_when_asked() {
        let dims = Dims {
            window: 1,
            capacity: 2,
        };
        let session = Config::new(dims).session(words(false, None));
        let start = row(&session, &[1], &[2, 3, 4, 5], false);
        assert_eq!(
            hashes(&start, dims),
            [context_hash(&[1]), context_hash(&[2])]
        );

        let dims = Dims {
            window: 1,
            capacity: 8,
        };
        let skip = Config::new(dims).session(words(true, Some([8, 9])));
        // The prompt opens reasoning; contexts before the close are skipped.
        let start = row(&skip, &[8], &[3, 9, 4, 5], false);
        assert_eq!(
            hashes(&start, dims),
            [context_hash(&[9]), context_hash(&[4])]
        );
        assert_eq!(start[0] & REASONING_DONE, REASONING_DONE);
    }

    #[test]
    fn the_row_holds_the_header_ring_and_a_chained_index() {
        assert_eq!(DIMS.buckets(), 2);
        assert_eq!(DIMS.slot_words(), 18 + 4 + 2 + 16);
        let session = Config::new(DIMS).session(words(false, Some([8, 9])));
        let start = row(&session, &[1, 2, 3, 4], &[5, 1, 2, 3, 4, 6, 8], false);
        // Initialized, inside reasoning, a full ring whose next write is slot 0.
        assert_eq!(start[0], INITIALIZED | (4 << 8));
        // Each configuration word is its low half first.
        let config: Vec<u64> = (start[2..18].as_chunks::<2>().0.iter())
            .map(|&[low, high]| u64::from(low) | u64::from(high) << 32)
            .collect();
        assert_eq!(config, session.words);
        assert_eq!(start[18..22], [3, 4, 6, 8]);
        let recorded = hashes(&start, DIMS);
        assert_eq!(recorded.len(), 6);
        for &hash in recorded {
            let mut node = start[DIMS.heads() + (hash & 1) as usize] as usize;
            let mut found = false;
            while node > 0 {
                assert!(node <= recorded.len());
                found |= recorded[node - 1] == hash;
                let link = start[DIMS.links() + node - 1] as usize;
                assert!(link < node, "a link points to an earlier entry");
                node = link;
            }
            assert!(found, "every recorded hash is on its bucket's chain");
        }
        // A short prompt leaves a partial ring and no index.
        let first = row(&session, &[1, 2], &[], false);
        assert_eq!(
            first[0],
            INITIALIZED | REASONING_DONE | (2 << 8) | (2 << 16)
        );
        assert_eq!(first[18..22], [1, 2, 0, 0]);
        assert!(first[DIMS.heads()..].iter().all(|&w| w == 0));
    }

    #[test]
    fn debug_output_omits_the_key_and_payload() {
        let session = Config::new(DIMS).session(words(false, None));
        let text = format!("{session:?} {:?}", session.start(&[1], &[], false));
        assert!(!text.contains("123"), "{text}");
    }
}
