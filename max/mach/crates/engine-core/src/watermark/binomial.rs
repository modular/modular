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
//! hashes the request has already marked. The state goes from step to step
//! with the request, as the graph returns it. When a request starts or
//! restarts its state, the host builds the row's non-zero parts and the
//! executor writes them over a zeroed row. The scorer that reads the row is
//! not part of the engine.

use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

use engine_batch::{Dim, Slot};
use engine_telemetry::timing::WatermarkAdmission;
use smallvec::SmallVec;

use super::{
    RowWatermark, StateSegment, StepInput, WatermarkBinding, WatermarkDecision,
    WatermarkParameters, WatermarkRequest, WatermarkSession, check_replica, is_greedy,
};
use crate::{Dtype, EngineError, Request, SamplerConfig, SequenceInfo};

pub(super) const IDENTIFIER: &str = "binomial_words";

/// Configuration words per request.
pub const WORDS: usize = 8;
/// The artifact dim that bounds the context hashes a request records. A
/// request records every context it marks up to this bound, so an export
/// sets it to its max length.
pub const CAPACITY_DIM: &str = "watermark_capacity";
/// The ring's length and write position each take a byte of the header.
const MAX_WINDOW: usize = 255;
/// A header word and the count of recorded contexts precede the ring.
const HEADER_WORDS: usize = 2;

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
    /// The index's chain heads: `capacity / 4` rounded up to a power of two,
    /// at least one.
    #[must_use]
    pub fn buckets(self) -> usize {
        let bits = self.capacity.saturating_sub(1).bit_width();
        1 << bits.saturating_sub(2)
    }

    /// One request's state row in 32-bit words: the header, the count, the ring, the
    /// chain heads, then a hash and a link per recorded context.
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

    /// The window whose row at `capacity` is `width` words wide.
    fn from_slot_width(width: usize, capacity: usize) -> Option<Self> {
        let empty = Self {
            window: 0,
            capacity,
        };
        let window = width.checked_sub(empty.slot_words())?;
        (1..=MAX_WINDOW)
            .contains(&window)
            .then_some(Self { window, ..empty })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    dims: Dims,
    inputs: Vec<(usize, Input)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    State,
    Step(Step),
}

/// The per-step input, `[rows, width]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The request's configuration words, `uint64`. A row without a
    /// watermark stages zeros.
    Words,
}

impl Layout {
    pub(super) fn plan<'a>(
        fields: &mut impl Iterator<Item = (usize, (&'a mut Slot, &'a [Dim]))>,
        dims: &BTreeMap<String, i64>,
        replicas: usize,
        replica_devices: usize,
    ) -> Result<Self, String> {
        let mut inputs = Vec::new();
        let mut row_dims: Vec<Dim> = Vec::new();
        let mut state_width = None;
        for (name, dtype) in [(IDENTIFIER, Dtype::Uint64), ("state", Dtype::Int32)] {
            for replica in 0..replicas {
                let (at, (slot, shape)) = fields
                    .next()
                    .ok_or_else(|| format!("missing watermark {name} for replica {replica}"))?;
                check_replica(slot, name, dtype, replica, replica * replica_devices)?;
                let invalid = || format!("{}: invalid watermark {name} shape {shape:?}", slot.path);
                let [leading, Dim::Static(width)] = shape else {
                    return Err(invalid());
                };
                let width_usize = usize::try_from(*width).map_err(|_| invalid())?;
                let input = match name {
                    IDENTIFIER if width_usize == WORDS => {
                        row_dims.push(leading.clone());
                        Input::Step(Step::Words)
                    }
                    // The state is over the step's rows, as the words are.
                    "state"
                        if *leading == row_dims[replica]
                            && *state_width.get_or_insert(*width) == *width =>
                    {
                        Input::State
                    }
                    _ => return Err(invalid()),
                };
                slot.bind_device_view(shape, dims)
                    .map_err(|e| e.to_string())?;
                inputs.push((at, input));
            }
        }
        let width = state_width.expect("every replica binds a state input");
        // Entries and links are one-based 32-bit words.
        let capacity = dims
            .get(CAPACITY_DIM)
            .and_then(|&capacity| u32::try_from(capacity).ok())
            .filter(|&capacity| capacity > 0)
            .ok_or_else(|| {
                format!("the binomial watermark needs a positive `{CAPACITY_DIM}` artifact dim")
            })?;
        let capacity = usize::try_from(capacity).expect("a u32 fits usize");
        let dims = usize::try_from(width)
            .ok()
            .and_then(|width| Dims::from_slot_width(width, capacity))
            .ok_or_else(|| {
                format!(
                    "watermark state width {width} does not hold {capacity} hashes and a \
                     1 to {MAX_WINDOW} token window"
                )
            })?;
        Ok(Self { dims, inputs })
    }

    #[must_use]
    pub fn dims(&self) -> Dims {
        self.dims
    }

    pub(super) fn bindings(&self) -> Vec<(usize, WatermarkBinding<'static>)> {
        self.inputs
            .iter()
            .map(|&(at, input)| {
                let binding = match input {
                    Input::State => WatermarkBinding::Carried,
                    Input::Step(step) => WatermarkBinding::PerStep(StepInput::Binomial(step)),
                };
                (at, binding)
            })
            .collect()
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

    /// A new or restarted state is rebuilt from the prompt and the committed
    /// output only.
    #[must_use]
    pub(super) fn row(&self, request: &Request, restart: bool) -> Row {
        Row {
            words: self.words,
            start: restart.then(|| {
                Arc::new(self.start(
                    &request.prompt_tokens,
                    &request.generated_tokens,
                    is_greedy(&request.sampling),
                ))
            }),
        }
    }

    /// The state after `prompt` and `generated`, as an uninterrupted run would
    /// have left it.
    fn start(&self, prompt: &[i64], generated: &[i64], greedy: bool) -> Start {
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
        Start::new(self.dims, inside_reasoning, &tail, &hashes)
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

/// A watermarked row's inputs for one step.
#[derive(Clone, PartialEq, Eq)]
pub struct Row {
    words: [u64; WORDS],
    /// What a new or restarted state starts from; `None` continues it.
    pub start: Option<Arc<Start>>,
}

impl std::fmt::Debug for Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Row")
            .field("start", &self.start)
            .finish_non_exhaustive()
    }
}

impl Row {
    pub(super) fn initial_state(&self) -> Option<&[StateSegment]> {
        self.start.as_deref().map(|start| &*start.segments)
    }
}

/// A request's starting state row, serialized as the scorer reads it. Only
/// the non-zero parts are kept: the executor zeroes the row first, so a first
/// sample uploads just the header and the token ring.
#[derive(Clone, PartialEq, Eq)]
pub struct Start {
    /// Whether the committed text ends inside a reasoning span.
    pub inside_reasoning: bool,
    segments: Box<[StateSegment]>,
    /// Which segment holds the recorded hashes, when any are.
    hashes_at: Option<usize>,
}

impl std::fmt::Debug for Start {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Start")
            .field("inside_reasoning", &self.inside_reasoning)
            .field(
                "bytes",
                &self.segments.iter().map(|s| s.bytes.len()).sum::<usize>(),
            )
            .finish_non_exhaustive()
    }
}

fn le_bytes(words: &[u32]) -> Box<[u8]> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.into()
}

fn le_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect()
}

impl Start {
    /// Lays out the header, the ring holding `tail` with the next write at its
    /// oldest entry, and the chained index the scorer would have built by
    /// recording `hashes` in order. A zero head or link ends a chain.
    fn new(dims: Dims, inside_reasoning: bool, tail: &[u32], hashes: &[u32]) -> Self {
        let count = |n: usize| u32::try_from(n).expect("a state's counts fit u32");
        let length = count(tail.len());
        let write = length % count(dims.window);
        let done = if inside_reasoning { 0 } else { REASONING_DONE };
        let mut prefix = vec![0u32; HEADER_WORDS + dims.window];
        prefix[0] = INITIALIZED | done | (length << 8) | (write << 16);
        prefix[1] = count(hashes.len());
        prefix[HEADER_WORDS..HEADER_WORDS + tail.len()].copy_from_slice(tail);
        let mut segments = vec![StateSegment {
            offset: 0,
            bytes: le_bytes(&prefix),
        }];
        let mut hashes_at = None;
        if !hashes.is_empty() {
            let mut heads = vec![0u32; dims.buckets()];
            let mut links = vec![0u32; hashes.len()];
            let mask = count(dims.buckets() - 1);
            for (entry, &hash) in hashes.iter().enumerate() {
                let head = &mut heads[(hash & mask) as usize];
                links[entry] = *head;
                *head = count(entry + 1);
            }
            for (at, words) in [
                (dims.heads(), &heads[..]),
                (dims.hashes(), hashes),
                (dims.links(), &links[..]),
            ] {
                if at == dims.hashes() {
                    hashes_at = Some(segments.len());
                }
                segments.push(StateSegment {
                    offset: at * 4,
                    bytes: le_bytes(words),
                });
            }
        }
        Self {
            inside_reasoning,
            hashes_at,
            segments: segments.into(),
        }
    }

    /// The committed tokens the ring holds, oldest first.
    #[must_use]
    pub fn tail(&self) -> Vec<u32> {
        let prefix = le_words(&self.segments[0].bytes);
        let length = ((prefix[0] >> 8) & 0xFF) as usize;
        prefix[HEADER_WORDS..HEADER_WORDS + length].to_vec()
    }

    /// The distinct contexts already marked, in commit order.
    #[must_use]
    pub fn hashes(&self) -> Vec<u32> {
        self.hashes_at
            .map_or_else(Vec::new, |at| le_words(&self.segments[at].bytes))
    }
}

impl Step {
    pub(super) fn stage(self, rows: &[SequenceInfo]) -> ([i64; 2], SmallVec<[u8; 32]>) {
        let Self::Words = self;
        let row_bytes = WORDS * size_of::<u64>();
        let mut bytes = SmallVec::from_elem(0, rows.len() * row_bytes);
        for (seq, dst) in rows.iter().zip(bytes.chunks_exact_mut(row_bytes)) {
            let row = seq
                .watermark
                .as_deref()
                .filter(|_| !seq.is_padding)
                .and_then(|row| match row {
                    RowWatermark::Binomial(row) => Some(row),
                    RowWatermark::DualKey(_) => None,
                });
            if let Some(row) = row {
                for (dst, value) in dst.as_chunks_mut::<8>().0.iter_mut().zip(row.words) {
                    *dst = value.to_le_bytes();
                }
            }
        }
        let shape =
            [rows.len(), WORDS].map(|n| i64::try_from(n).expect("graph dimensions fit i64"));
        (shape, bytes)
    }
}

#[cfg(test)]
mod tests {
    use engine_batch::{Binding, Field, Kind};

    use super::*;
    use crate::watermark::{WatermarkLayout, WatermarkProfileId};

    const PROFILE: Option<WatermarkProfileId> = Some(WatermarkProfileId::Binomial);

    const DIMS: Dims = Dims {
        window: 4,
        capacity: 8,
    };
    /// A four-token window at the exported capacity.
    const WIDTH: i64 = 2 + 4 + 1024 + 2 * 4096;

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

    fn make_slots(widths: [i64; 2], replicas: usize) -> (Vec<Slot>, Vec<Vec<Dim>>) {
        let mut slots = Vec::new();
        let mut shapes = Vec::new();
        for ((field, dtype), width) in [(IDENTIFIER, "uint64"), ("state", "int32")]
            .into_iter()
            .zip(widths)
        {
            for replica in 0..replicas {
                slots.push(Slot {
                    path: format!("watermark.{field}.{replica}"),
                    group: "watermark".into(),
                    group_path: "watermark".into(),
                    kind: Kind::Watermark,
                    field: Field::WatermarkInput,
                    name: field.into(),
                    index: vec![replica],
                    device: engine_batch::Device::Gpu(u32::try_from(replica * 2).unwrap()),
                    dtype: dtype.into(),
                    binding: Binding::Persistent,
                    max_shape: None,
                });
                shapes.push(vec![Dim::Symbolic("rows".into()), Dim::Static(width)]);
            }
        }
        (slots, shapes)
    }

    /// A row's 32-bit words, as the scorer reads them.
    /// The whole row the executor ends up with: zeros, then the segments.
    fn row_words(start: &Start, dims: Dims) -> Vec<u32> {
        let mut words = vec![0u32; dims.slot_words()];
        for segment in &*start.segments {
            let at = segment.offset / 4;
            let part = le_words(&segment.bytes);
            words[at..at + part.len()].copy_from_slice(&part);
        }
        words
    }

    #[test]
    fn the_layout_reads_the_window_from_the_state_width() {
        let dims = BTreeMap::from([("rows".into(), 16), (CAPACITY_DIM.into(), 4096)]);
        let (mut slots, shapes) = make_slots([8, WIDTH], 2);
        let layout = WatermarkLayout::from_inputs(&mut slots, &shapes, &dims, 2, 4, PROFILE)
            .unwrap()
            .unwrap();
        let WatermarkLayout::Binomial(binomial) = &layout else {
            panic!("expected the binomial profile");
        };
        assert_eq!(
            binomial.dims(),
            Dims {
                window: 4,
                capacity: 4096
            }
        );
        assert_eq!(binomial.dims().buckets(), 1024);
        let bindings = layout.bindings(None);
        assert!(matches!(bindings[2].1, WatermarkBinding::Carried));
        assert!(matches!(
            bindings[0].1,
            WatermarkBinding::PerStep(StepInput::Binomial(Step::Words))
        ));
        assert_eq!(layout.carried(), vec![2, 3]);
        assert_eq!(slots[0].max_shape, Some(vec![16, 8]));
        assert_eq!(slots[2].max_shape, Some(vec![16, WIDTH]));
        assert_eq!(slots[2].binding, Binding::DeviceView);

        for bad in [[8, WIDTH - 4], [8, WIDTH - 4 + 256], [7, WIDTH]] {
            let (mut slots, shapes) = make_slots(bad, 2);
            assert!(
                WatermarkLayout::from_inputs(&mut slots, &shapes, &dims, 2, 4, PROFILE).is_err()
            );
        }
        let (mut slots, mut shapes) = make_slots([8, WIDTH], 2);
        shapes[3][1] = Dim::Static(WIDTH + 1);
        assert!(WatermarkLayout::from_inputs(&mut slots, &shapes, &dims, 2, 4, PROFILE).is_err());
        // The capacity comes from the artifact, and a long context sizes the
        // index to it: 262,144 contexts take 65,536 chain heads.
        let (mut slots, shapes) = make_slots([8, WIDTH], 2);
        let no_capacity = BTreeMap::from([("rows".into(), 16)]);
        assert!(
            WatermarkLayout::from_inputs(&mut slots, &shapes, &no_capacity, 2, 4, PROFILE)
                .unwrap_err()
                .contains(CAPACITY_DIM)
        );
        let long = Dims {
            window: 4,
            capacity: 262_144,
        };
        assert_eq!(long.buckets(), 65_536);
        let width = i64::try_from(long.slot_words()).unwrap();
        let (mut slots, shapes) = make_slots([8, width], 2);
        let dims_long = BTreeMap::from([("rows".into(), 16), (CAPACITY_DIM.into(), 262_144)]);
        let layout = WatermarkLayout::from_inputs(&mut slots, &shapes, &dims_long, 2, 4, PROFILE)
            .unwrap()
            .unwrap();
        assert!(matches!(layout, WatermarkLayout::Binomial(ref l) if l.dims() == long));
        // The state is over the step's rows.
        let (mut slots, mut shapes) = make_slots([8, WIDTH], 2);
        shapes[2][0] = Dim::Symbolic("watermark_slots".into());
        assert!(WatermarkLayout::from_inputs(&mut slots, &shapes, &dims, 2, 4, PROFILE).is_err());
    }

    /// A request whose `watermark` object sets only what `set` sets.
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
        let start = session.start(&[1, 2, 8, 3, 4, 5], &[], false);
        assert_eq!(&start.tail()[..], &[8, 3, 4, 5]);
        assert!(start.hashes().is_empty());
        assert!(start.inside_reasoning);
        let short = session.start(&[1, 9], &[], false);
        assert_eq!(&short.tail()[..], &[1, 9]);
        assert!(!short.inside_reasoning);
    }

    #[test]
    fn a_restart_records_each_distinct_generated_context_once() {
        let session = Config::new(DIMS).session(words(false, None));
        let prompt = [1, 2, 3, 4];
        let generated = [5, 1, 2, 3, 4, 6, 7];
        let start = session.start(&prompt, &generated, false);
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
        assert_eq!(&start.hashes()[..], expected.as_slice());
        assert_eq!(&start.tail()[..], &[3, 4, 6, 7]);
        assert!(session.start(&prompt, &generated, true).hashes().is_empty());
    }

    #[test]
    fn a_restart_stops_at_capacity_and_skips_reasoning_when_asked() {
        let session = Config::new(Dims {
            window: 1,
            capacity: 2,
        })
        .session(words(false, None));
        let start = session.start(&[1], &[2, 3, 4, 5], false);
        assert_eq!(
            &start.hashes()[..],
            &[context_hash(&[1]), context_hash(&[2])]
        );

        let skip = Config::new(Dims {
            window: 1,
            capacity: 8,
        })
        .session(words(true, Some([8, 9])));
        // The prompt opens reasoning; contexts before the close are skipped.
        let start = skip.start(&[8], &[3, 9, 4, 5], false);
        assert_eq!(
            &start.hashes()[..],
            &[context_hash(&[9]), context_hash(&[4])]
        );
        assert!(!start.inside_reasoning);
    }

    #[test]
    fn the_row_holds_the_header_ring_and_a_chained_index() {
        assert_eq!(DIMS.buckets(), 2);
        assert_eq!(DIMS.slot_words(), 2 + 4 + 2 + 16);
        let session = Config::new(DIMS).session(words(false, Some([8, 9])));
        let start = session.start(&[1, 2, 3, 4], &[5, 1, 2, 3, 4, 6, 8], false);
        let words = row_words(&start, DIMS);
        assert_eq!(words.len(), DIMS.slot_words());
        // Initialized, inside reasoning, a full ring whose next write is slot 0.
        assert_eq!(words[0], INITIALIZED | (4 << 8));
        assert_eq!(words[1] as usize, start.hashes().len());
        assert_eq!(&words[2..6], &[3, 4, 6, 8]);
        assert_eq!(&start.tail()[..], &[3, 4, 6, 8]);
        for &hash in &start.hashes() {
            let mut node = words[DIMS.heads() + (hash & 1) as usize] as usize;
            let mut found = false;
            while node > 0 {
                assert!(node <= start.hashes().len());
                found |= words[DIMS.hashes() + node - 1] == hash;
                let link = words[DIMS.links() + node - 1] as usize;
                assert!(link < node, "a link points to an earlier entry");
                node = link;
            }
            assert!(found, "every recorded hash is on its bucket's chain");
        }
        // A short prompt leaves a partial ring and no index.
        let first = session.start(&[1, 2], &[], false);
        let words = row_words(&first, DIMS);
        assert_eq!(
            words[0],
            INITIALIZED | REASONING_DONE | (2 << 8) | (2 << 16)
        );
        assert_eq!(&words[2..6], &[1, 2, 0, 0]);
        assert!(words[DIMS.heads()..].iter().all(|&w| w == 0));
    }

    #[test]
    fn only_a_starting_row_brings_its_initial_state() {
        let session = Config::new(DIMS).session(words(false, None));
        let request = Request {
            prompt_tokens: [1, 2, 3].into_iter().collect(),
            ..Default::default()
        };
        let start = RowWatermark::Binomial(session.row(&request, true));
        assert!(!start.carries_state());
        // A first sample uploads only the header and the ring.
        let segments = start.initial_state().unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].offset, 0);
        assert_eq!(segments[0].bytes.len(), (2 + DIMS.window) * 4);
        let keep = RowWatermark::Binomial(session.row(&request, false));
        assert!(keep.carries_state());
        assert!(keep.initial_state().is_none());
    }

    #[test]
    fn staging_keeps_shapes_fixed_and_zeroes_idle_rows() {
        let session = Config::new(DIMS).session(words(false, None));
        let active = Row {
            words: session.words,
            start: Some(Arc::new(session.start(&[1, 2, 3, 4], &[5, 6], false))),
        };
        let kept = Row {
            start: None,
            ..active.clone()
        };
        let info = |row: Row, is_padding| SequenceInfo {
            watermark: Some(Arc::new(RowWatermark::Binomial(row))),
            is_padding,
            ..Default::default()
        };
        let rows = [
            info(active.clone(), false),
            info(kept, false),
            info(active, true),
            SequenceInfo::default(),
        ];
        let (shape, bytes) = StepInput::Binomial(Step::Words).stage(&rows);
        assert_eq!(shape, [4, 8]);
        let packed: Vec<u64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&w| u64::from_le_bytes(w))
            .collect();
        assert_eq!(&packed[..8], &session.words);
        assert_eq!(&packed[8..16], &session.words);
        assert!(
            packed[16..].iter().all(|&w| w == 0),
            "padding and idle rows stage zeros"
        );
    }

    #[test]
    fn debug_output_omits_the_key_and_payload() {
        let session = Config::new(DIMS).session(words(false, None));
        let text = format!("{session:?} {:?}", session.row(&Request::default(), true));
        assert!(!text.contains("123"), "{text}");
    }
}
