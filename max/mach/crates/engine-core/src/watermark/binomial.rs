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
    RowWatermark, StateSegment, StepInput, WatermarkBinding, WatermarkDecision, WatermarkRequest,
    check_replica, is_greedy, unsupported_parameters,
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

/// The binomial profile selected by the artifact's `binomial_words` input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    dims: Dims,
}

impl Config {
    #[must_use]
    pub fn new(dims: Dims) -> Self {
        Self { dims }
    }

    /// Opt-outs and omissions pass. Enabled requests wait for the request
    /// policy, which validates and packs the parameters.
    // TODO(FDE-1719): the request policy reads the deployment settings here.
    #[allow(clippy::unused_self)]
    pub(super) fn admit(
        &self,
        request: Option<&WatermarkRequest>,
        _sampling: &SamplerConfig,
        _prompt: &[i64],
    ) -> Result<WatermarkDecision, EngineError> {
        match request {
            None | Some(WatermarkRequest::Deployment(false)) => Ok(WatermarkDecision {
                status: WatermarkAdmission::NotRequested,
                session: None,
            }),
            Some(WatermarkRequest::Deployment(true) | WatermarkRequest::Parameters(_)) => {
                Err(unsupported_parameters())
            }
        }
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
    use crate::watermark::{WatermarkLayout, WatermarkProfile, WatermarkProfileId, admit};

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

    #[test]
    fn enabled_requests_wait_for_the_request_policy() {
        let profile = WatermarkProfile::Binomial(Config::new(DIMS));
        let sampling = SamplerConfig {
            temperature: 1.0,
            top_k: 8,
            ..Default::default()
        };
        let decide = |request: Option<&WatermarkRequest>| {
            admit(Some(&profile), request, &sampling, None, &[1])
                .map(|d| d.map(|d| d.session.is_some()))
        };
        let skipped = admit(Some(&profile), None, &sampling, None, &[1])
            .unwrap()
            .unwrap();
        assert_eq!(skipped.status, WatermarkAdmission::NotRequested);
        assert!(skipped.session.is_none());
        let off = WatermarkRequest::Deployment(false);
        assert_eq!(decide(Some(&off)).unwrap(), Some(false));
        for request in [
            WatermarkRequest::Deployment(true),
            WatermarkRequest::Parameters(Box::default()),
        ] {
            assert!(matches!(
                decide(Some(&request)),
                Err(EngineError::RequestNotSupported(_))
            ));
        }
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
