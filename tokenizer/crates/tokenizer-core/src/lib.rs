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
//! The fast-path byte-pair-encoding tokenizer for every model family Mammoth
//! serves. Each family module compiles in that checkpoint's vocabulary, merge
//! list, chat template and pre-tokenizer, and exposes a `&'static` [`Tokenizer`]
//! constructor. [`Tokenizer`] is one type over two engines ([`AnyEngine`]):
//! length-optimal backtracking for an id-topological vocabulary, rank-priority
//! applicative merging for one that is not.
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use bpe::{
    Engine,
    applicative::{ApplicativeBpe, PiecePath},
    byte_pair_encoding::BytePairEncoding,
    row_spans::RowSpans,
};
use either::Either;
use rayon::{ThreadPoolBuilder, prelude::*};

pub mod byte_level;
pub mod families;
pub mod incremental;
pub mod normalizer;
pub mod parallel;
pub mod reasoning;
pub mod segment;
pub mod specials;
pub mod tables;
pub mod unicode_class;
pub mod vocabulary;

// `TokenTable` and `Workspace` appear in this crate's own public API, so they are
// re-exported; the rest of `bpe` has no downstream user. `Host` is here because the
// chat caches upstack size themselves from the same machine, and reach `bpe` only here.
pub use bpe::{Host, TokenTable, Workspace};
pub use families::{
    Artifact, DecodeStep, Decoder, EngineSpec, FAMILIES, FamilySpec, Match, Preserve,
    SegmenterSpec, SpecError, SpecialsSource, SpecialsSpec, deepseek_r1::deepseek_r1,
    deepseek_v3::deepseek_base, deepseek_v4::deepseek_v4, deepseek_v32::deepseek_32,
    deepseek_v41::deepseek_v41, gemma4, glm5, glm5::glm5, kimi_k2::kimi_k2, kimi_k3,
    kimi_k3::kimi_k3, kimi_k25::kimi_k25, llama3, llama3::llama3, mimo_v2, mistral_large4,
    mistral_large4::mistral_large4, muse_spark, muse_spark::muse_spark, nemotron_35_lightning,
    nemotron_35_lightning::nemotron_35_lightning, qwen35,
};
pub use normalizer::{Normalizable, NormalizedString, Normalizer, Step};
// The pool every fan-out runs on. `parallel` owns it because it also owns the
// measurement of what a fan-out on it costs.
use parallel::POOL as TOKENIZER_POOL;
// The two axes that were top-level modules before they moved under `segment`.
// Callers name `tokenizer_core::scheme::Scheme`, and so does the crate's own code.
use parallel::{LazyPlan, Plan};
pub use segment::{Pretokenizer, scheme, word_split};
pub use specials::SpecialTokenError;
use specials::{Segment, SpecialTokens, build_special_tokens};
pub use vocabulary::{Vocabulary, VocabularyError};

/// The byte-pair encoder behind a [`Tokenizer`]: the closed set of engines
/// this crate ships, implementing [`Engine`] by delegation.
///
/// Everything else here — pretokenization, NFC, the special-token scan, the
/// piece cache, the parallel lanes — is written against the trait, so a new
/// engine is a variant plus its `impl Engine` and nothing more.
// The backtracking arm stays inline, as it was before this was an enum: boxing
// it to even the variants out would add a pointer hop per pretoken.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
#[non_exhaustive]
pub enum AnyEngine {
    /// Length-optimal backtracking over an id-topological vocabulary: a merge's
    /// operands have lower ids than its result (Property B, see [`bpe::applicative`]).
    Backtracking(BytePairEncoding),
    /// Rank-priority over the checkpoint's own merge list, for vocabularies that
    /// break Property B. `Arc` because the payload is tens of megabytes.
    Applicative(Arc<ApplicativeBpe>),
}

impl From<BytePairEncoding> for AnyEngine {
    fn from(bpe: BytePairEncoding) -> Self {
        AnyEngine::Backtracking(bpe)
    }
}

impl From<ApplicativeBpe> for AnyEngine {
    fn from(bpe: ApplicativeBpe) -> Self {
        assert!(
            bpe.piece_path() == PiecePath::Bytes,
            "an applicative Tokenizer engine must decompose into bytes; the char path \
             drops out-of-vocab characters and emits single-character rows whole, \
             skipping their merges. Declare it with `with_piece_path`."
        );
        AnyEngine::Applicative(Arc::new(bpe))
    }
}

impl Engine for AnyEngine {
    fn vocab(&self) -> &TokenTable {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.vocab(),
            AnyEngine::Applicative(bpe) => bpe.vocab(),
        }
    }

    #[inline]
    fn encode_piece(&self, piece: &[u8], ws: &mut Workspace, out: &mut Vec<u32>) {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.encode_piece(piece, ws, out),
            AnyEngine::Applicative(bpe) => bpe.encode_piece(piece, ws, out),
        }
    }

    #[inline]
    fn whole_piece(&self, piece: &[u8]) -> Option<u32> {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.whole_piece(piece),
            AnyEngine::Applicative(bpe) => bpe.whole_piece(piece),
        }
    }

    fn row_spans(&self) -> Option<RowSpans<'_>> {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.row_spans(),
            AnyEngine::Applicative(bpe) => bpe.row_spans(),
        }
    }

    fn encode_text(&self, text: &str, ws: &mut Workspace, out: &mut Vec<u32>) {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.encode_text(text, ws, out),
            AnyEngine::Applicative(bpe) => bpe.encode_text(text, ws, out),
        }
    }

    fn count_piece(&self, piece: &[u8], ws: &mut Workspace) -> usize {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.count_piece(piece, ws),
            AnyEngine::Applicative(bpe) => bpe.count_piece(piece, ws),
        }
    }

    fn count_piece_till_limit(
        &self,
        piece: &[u8],
        limit: usize,
        ws: &mut Workspace,
    ) -> Option<usize> {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.count_piece_till_limit(piece, limit, ws),
            AnyEngine::Applicative(bpe) => bpe.count_piece_till_limit(piece, limit, ws),
        }
    }

    fn decode_token_into(&self, id: u32, out: &mut Vec<u8>) {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.decode_token_into(id, out),
            AnyEngine::Applicative(bpe) => bpe.decode_token_into(id, out),
        }
    }

    fn vocab_fingerprint(&self) -> u64 {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.vocab_fingerprint(),
            AnyEngine::Applicative(bpe) => bpe.vocab_fingerprint(),
        }
    }

    fn num_tokens(&self) -> usize {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.num_tokens(),
            AnyEngine::Applicative(bpe) => bpe.num_tokens(),
        }
    }

    #[inline]
    fn token_bytes(&self, id: u32) -> &[u8] {
        match self {
            AnyEngine::Backtracking(bpe) => bpe.token_bytes(id),
            AnyEngine::Applicative(bpe) => bpe.token_bytes(id),
        }
    }
}

/// A byte-pair encoding tokenizer with a pre-tokenization regex. Its own methods
/// match tiktoken; driving the exposed byte-pair encoding directly skips the regex.
#[derive(Clone)]
pub struct Tokenizer {
    engine: AnyEngine,
    pub pre: Option<Pretokenizer>,
    normalizer: Normalizer,
    decoder: Decoder,
    special_tokens: Option<SpecialTokens>,
    preserved_special_ids: HashSet<u32>,
    /// Whether pieces may be memoized. Off trades throughput for cache memory.
    caching: bool,
    /// When to fan an input out across the pool and into how many chunks,
    /// derived from this family's measured serial rate and this host's
    /// measured dispatch cost. See [`parallel`].
    plan: LazyPlan,
}
#[derive(Debug)]
pub struct BatchEncodeResult {
    pub tokens: Vec<Vec<u32>>,
    pub total_tokens: usize,
    pub time_taken: f64,
}
/// The bytes are compared on hit, so a 64-bit key collision cannot serve other tokens.
type SegmentEntry = (Box<[u8]>, Box<[u32]>);

/// Token ids for the text segments of a rendered chat prompt, keyed by their bytes.
pub struct SegmentCache {
    entries: HashMap<u64, SegmentEntry>,
    bytes: usize,
    limit: usize,
    vocab_fingerprint: u64,
}

/// Below this, hashing costs more than encoding, and prompts are full of tiny segments.
const SEGMENT_CACHE_MIN_BYTES: usize = 32;

/// Holds a few large prompts.
const SEGMENT_CACHE_DEFAULT_LIMIT: usize = 8 << 20;

impl SegmentCache {
    pub fn new(tokenizer: &Tokenizer) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            limit: SEGMENT_CACHE_DEFAULT_LIMIT,
            vocab_fingerprint: tokenizer.vocab_fingerprint(),
        }
    }

    #[inline]
    fn assert_vocab(&self, tokenizer: &Tokenizer) {
        assert_eq!(
            self.vocab_fingerprint,
            tokenizer.vocab_fingerprint(),
            "SegmentCache used with a different vocabulary than it was built for"
        );
    }

    #[inline(always)]
    fn cacheable(segment: &str) -> bool {
        segment.len() >= SEGMENT_CACHE_MIN_BYTES
    }

    /// Returns the key too, so a miss can insert without hashing the same bytes twice.
    #[inline]
    fn lookup(&self, segment: &str) -> (Option<u64>, Option<&[u32]>) {
        if !Self::cacheable(segment) {
            return (None, None);
        }
        let key = segment_key(segment);
        let hit = self
            .entries
            .get(&key)
            .filter(|(bytes, _)| bytes.as_ref() == segment.as_bytes())
            .map(|(_, ids)| ids.as_ref());
        (Some(key), hit)
    }

    fn put(&mut self, key: u64, segment: &str, ids: &[u32]) {
        let cost = segment.len() + std::mem::size_of_val(ids);
        if cost > self.limit {
            return;
        }
        // Conversations only grow, so entries go stale wholesale: clearing beats LRU.
        if self.bytes + cost > self.limit {
            self.entries.clear();
            self.bytes = 0;
        }
        if self
            .entries
            .insert(key, (segment.as_bytes().into(), ids.into()))
            .is_none()
        {
            self.bytes += cost;
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

/// xxh3, not the merge cache's FNV: a per-byte multiply suits 1-8 byte pretokens.
fn segment_key(segment: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(segment.as_bytes())
}

enum ChunkPiece<'a> {
    Text(&'a str),
    Special(u32),
}

#[derive(Debug, Clone, Copy)]
pub struct ParallelOptions {
    pub min_batch_size: usize,
    pub chunk_size: usize,
    /// 0 for unlimited.
    pub max_threads: usize,
    pub use_thread_pool: bool,
}

impl Default for ParallelOptions {
    fn default() -> Self {
        Self {
            min_batch_size: 20,
            chunk_size: 100,
            max_threads: 0,
            use_thread_pool: true,
        }
    }
}

/// Outcome of decoding a token slice to text.
///
/// `Partial` means the byte stream ends mid-UTF-8-sequence, so a streaming decoder
/// must hold the trailing replacement char back until later tokens complete it.
/// vLLM, NVIDIA Dynamo and HF's `DecodeStream` all rely on this.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeResult {
    Complete(String),
    Partial(String),
}

impl DecodeResult {
    pub fn text(&self) -> &str {
        match self {
            Self::Complete(s) | Self::Partial(s) => s,
        }
    }

    /// True when the stream ended mid-rune, so the trailing text should be held back.
    pub fn is_partial(&self) -> bool {
        matches!(self, Self::Partial(_))
    }

    pub fn into_string(self) -> String {
        match self {
            Self::Complete(s) | Self::Partial(s) => s,
        }
    }
}

/// SentencePiece U+2581 -> ASCII space for a decoded string. Allocates only when
/// the marker is present, so non-metaspace families pay nothing.
pub(crate) fn apply_metaspace(s: String, metaspace: bool) -> String {
    if metaspace && s.contains('\u{2581}') {
        s.replace('\u{2581}', " ")
    } else {
        s
    }
}

/// Classify decoded bytes. Valid UTF-8 -- including a vocab token whose bytes *are*
/// U+FFFD -- is `Complete`. Otherwise a TRAILING replacement char marks an incomplete
/// sequence (`Partial`); interior ones are invalid bytes more tokens cannot fix.
pub(crate) fn decode_result_from_bytes(bytes: Vec<u8>, metaspace: bool) -> DecodeResult {
    match String::from_utf8(bytes) {
        Ok(s) => DecodeResult::Complete(apply_metaspace(s, metaspace)),
        Err(e) => {
            let s = apply_metaspace(
                String::from_utf8_lossy(e.as_bytes()).into_owned(),
                metaspace,
            );
            if s.ends_with('\u{FFFD}') {
                DecodeResult::Partial(s)
            } else {
                DecodeResult::Complete(s)
            }
        }
    }
}

impl Tokenizer {
    pub(crate) fn over(
        engine: AnyEngine,
        pre: Option<Pretokenizer>,
        normalizer: Normalizer,
        decoder: Decoder,
    ) -> Self {
        Self {
            engine,
            pre,
            normalizer,
            decoder,
            plan: LazyPlan::default(),
            special_tokens: None,
            preserved_special_ids: HashSet::new(),
            caching: true,
        }
    }

    pub fn with_special_tokens(
        mut self,
        special_tokens: impl IntoIterator<Item = (String, u32)>,
    ) -> Result<Self, SpecialTokenError> {
        self.set_special_tokens(special_tokens)?;
        Ok(self)
    }

    pub fn set_special_tokens(
        &mut self,
        special_tokens: impl IntoIterator<Item = (String, u32)>,
    ) -> Result<(), SpecialTokenError> {
        self.special_tokens = build_special_tokens(special_tokens)?;
        Ok(())
    }

    pub fn clear_special_tokens(&mut self) {
        self.special_tokens = None;
        self.preserved_special_ids.clear();
    }

    /// Vocabulary identity, guarding a [`SegmentCache`] against another model.
    pub fn vocab_fingerprint(&self) -> u64 {
        self.engine.vocab_fingerprint()
    }

    /// Rows in the BPE vocabulary, excluding any special tokens layered on top.
    pub fn num_tokens(&self) -> usize {
        self.engine.num_tokens()
    }

    /// The bytes `token` decodes to; empty when the vocabulary has no such row.
    pub fn token_bytes(&self, token: u32) -> &[u8] {
        self.engine.token_bytes(token)
    }

    /// Every row of the BPE vocabulary as one flat table.
    pub fn tokens(&self) -> &TokenTable {
        self.engine.vocab()
    }

    /// Stop memoizing pieces, trading encode speed for the workspace cache's memory.
    pub fn disable_caching(&mut self) {
        self.caching = false;
    }

    /// The backtracking encoder, for callers that drive it directly. `None` for an
    /// applicative engine.
    pub fn backtracking(&self) -> Option<&BytePairEncoding> {
        match &self.engine {
            AnyEngine::Backtracking(bpe) => Some(bpe),
            AnyEngine::Applicative(_) => None,
        }
    }

    /// The applicative encoder, for callers that drive it directly.
    pub fn applicative(&self) -> Option<&ApplicativeBpe> {
        match &self.engine {
            AnyEngine::Applicative(bpe) => Some(bpe),
            AnyEngine::Backtracking(_) => None,
        }
    }

    /// The id registered for the special token `token`, if it is one.
    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_tokens
            .as_ref()?
            .token_to_id
            .get(token)
            .copied()
    }

    /// The registered special token `id` stands for, if it is one.
    pub fn special_token_str(&self, id: u32) -> Option<&str> {
        self.special_tokens
            .as_ref()?
            .id_to_token
            .get(&id)
            .map(String::as_str)
    }

    pub fn special_tokens(&self) -> Option<&HashMap<String, u32>> {
        self.special_tokens
            .as_ref()
            .map(|specials| &specials.token_to_id)
    }

    pub fn preserves_special_id(&self, id: u32) -> bool {
        self.preserved_special_ids.contains(&id)
    }

    pub fn preserve_special_ids(&mut self, ids: impl IntoIterator<Item = u32>) {
        self.preserved_special_ids.extend(ids);
    }

    /// Token count for `text`, without materializing the ids.
    pub fn count<'a, I: Normalizable<'a>>(&self, text: I) -> usize {
        let text = text.normalize(Normalizer::None);
        let mut total = 0;
        Workspace::with(|ws| {
            self.for_each_special_segment(text.as_str(), None, |segment| match segment {
                Segment::Text(segment) => {
                    let segment = self.normalize(segment);
                    self.for_each_pretoken(segment.as_str(), |piece| {
                        total += self.count_pretoken(piece, ws);
                    });
                }
                Segment::Special(_) => total += 1,
            });
        });
        total
    }

    /// The token count, or `None` if it would exceed `token_limit`. Faster than
    /// [`Self::count`] when the limit is much smaller than the text.
    pub fn count_till_limit<'a, I: Normalizable<'a>>(
        &self,
        text: I,
        token_limit: usize,
    ) -> Option<usize> {
        // Specials are matched against raw text; each surviving text segment is
        // normalized independently, in the same order as `encode` and `count`.
        let text = text.normalize(Normalizer::None);
        let mut result = Some(0);
        Workspace::with(|ws| {
            self.for_each_special_segment(text.as_str(), None, |segment| {
                let Some(consumed) = result else {
                    return;
                };
                result = match segment {
                    Segment::Text(segment) => {
                        let segment = self.normalize(segment);
                        self.count_till_limit_piece(segment.as_str(), token_limit, consumed, ws)
                    }
                    Segment::Special(_) => (consumed < token_limit).then_some(consumed + 1),
                };
            });
        });
        result
    }

    /// [`count_till_limit`](Self::count_till_limit) on already-normalized text.
    ///
    /// The engine stops once the running count would exceed `token_limit`, but the
    /// segmenter still scans to the end of the current special-delimited span.
    /// TODO(tokenizer): bound the segmenter's own work, once an arm exposes
    /// incremental resumption.
    pub fn count_till_limit_normalized(
        &self,
        text: &NormalizedString<'_>,
        token_limit: usize,
    ) -> Option<usize> {
        Workspace::with(|ws| {
            if self.special_tokens.is_none() {
                return self.count_till_limit_piece(text.as_str(), token_limit, 0, ws);
            }

            let mut consumed = 0;
            let mut last = 0;
            let matcher = &self.special_tokens.as_ref().unwrap().matcher;

            for m in matcher.leftmost_find_iter(text.as_str().as_bytes()) {
                let start = m.start();
                let end = m.end();
                if start > last {
                    consumed = self.count_till_limit_piece(
                        &text.as_str()[last..start],
                        token_limit,
                        consumed,
                        ws,
                    )?;
                }
                if consumed + 1 > token_limit {
                    return None;
                }
                consumed += 1;
                last = end;
            }

            if last < text.as_str().len() {
                consumed =
                    self.count_till_limit_piece(&text.as_str()[last..], token_limit, consumed, ws)?;
            }

            Some(consumed)
        })
    }

    /// [`encode`](Self::encode) with all specials allowed, reusing ids for segments
    /// seen before so a multi-turn prompt costs O(new text). Byte-identical: specials
    /// are hard split points `encode` already encodes between independently.
    pub fn encode_segments_cached<'a, I: Normalizable<'a>>(
        &self,
        text: I,
        cache: &mut SegmentCache,
        out: &mut Vec<u32>,
    ) {
        cache.assert_vocab(self);
        let text = text.normalize(Normalizer::None);
        self.for_each_special_segment(text.as_str(), None, |segment| match segment {
            Segment::Text(segment) => {
                // Keyed on raw bytes: NFC is a function of them, so a hit returns
                // what a miss would recompute.
                let (key, hit) = cache.lookup(segment);
                if let Some(ids) = hit {
                    out.extend_from_slice(ids);
                    return;
                }
                let start = out.len();
                self.encode_text_segment(self.normalize(segment).as_str(), out);
                if let Some(key) = key {
                    cache.put(key, segment, &out[start..]);
                }
            }
            Segment::Special(token) => out.push(token),
        });
    }

    /// Encode text, emitting registered special tokens as their ids.
    pub fn encode<'a, I: Normalizable<'a>>(
        &self,
        text: I,
        allowed_special: Option<&HashSet<&str>>,
    ) -> Vec<u32> {
        let mut encoded = Vec::new();
        self.encode_into(text, allowed_special, &mut encoded);
        encoded
    }

    /// [`encode`](Self::encode), appending to `out`.
    pub fn encode_into<'a, I: Normalizable<'a>>(
        &self,
        text: I,
        allowed_special: Option<&HashSet<&str>>,
        out: &mut Vec<u32>,
    ) {
        // Specials are matched against raw text; the text between them goes
        // through `encode_text_only_into`, which normalizes it and fans a long
        // run out across the pool.
        let text = text.normalize(Normalizer::None);
        self.for_each_special_segment(text.as_str(), allowed_special, |segment| match segment {
            Segment::Text(segment) => self.encode_text_only_into(segment, out),
            Segment::Special(token) => out.push(token),
        });
    }

    /// Whether to fan an input out and into how many chunks, measured on first use.
    /// Only reached once a segmenter promises safe cuts, so a family that never
    /// chunks never measures.
    fn plan(&self) -> &Plan {
        self.plan.get(|| {
            parallel::measure_rate(parallel::RATE_SAMPLE, |sample| {
                let mut out = Vec::with_capacity(sample.len() / 3);
                self.encode_text_segment(sample, &mut out);
                std::hint::black_box(out.len());
            })
        })
    }

    /// Whether to fan `len` bytes out; the segmenter is asked before [`Self::plan`].
    #[inline]
    fn fan_out(&self, len: usize) -> bool {
        self.pre.as_ref().is_some_and(|p| p.parallel_safe) && self.plan().fan_out(len)
    }

    /// The model's inputs and what it derived, for the bench that reports the
    /// crossover curve against them.
    #[doc(hidden)]
    #[must_use]
    pub fn parallel_model(&self) -> (f64, f64, usize, usize) {
        let (rate, threshold, chunk) = self.plan().as_measured();
        (TOKENIZER_POOL.dispatch_secs(), rate, threshold, chunk)
    }

    /// Fix the two derived sizes instead of measuring them, so a benchmark can
    /// drive the losing half of the crossover curve. A threshold of 0 fans out
    /// at every size.
    #[doc(hidden)]
    pub fn pin_parallel_model(&self, threshold: usize, chunk: usize) {
        self.plan.pin(threshold, chunk);
    }

    /// The size at which this tokenizer fans out. Measured, not a constant, so a
    /// test that needs an input past it has to ask.
    #[doc(hidden)]
    #[must_use]
    pub fn parallel_threshold(&self) -> usize {
        self.plan().as_measured().1
    }

    /// Encodes text without scanning for special tokens: normalization, regex
    /// pre-tokenization and BPE only. For callers that emit special ids themselves.
    pub fn encode_text_only<'a, I: Normalizable<'a>>(&self, text: I) -> Vec<u32> {
        let text = self.normalize(text);
        let text = text.as_str();

        if self.fan_out(text.len()) {
            return self.encode_text_only_parallel(text);
        }
        self.encode_text_only_serial(text)
    }

    fn encode_text_only_serial(&self, text: &str) -> Vec<u32> {
        let mut encoded = Vec::new();
        self.encode_text_segment(text, &mut encoded);
        encoded
    }

    /// Split a large text at pretokenizer piece boundaries and encode the chunks in
    /// parallel. A split is safe where it does not change the pieces either side.
    #[cold]
    fn encode_text_only_parallel(&self, text: &str) -> Vec<u32> {
        // Every boundary is a safe split, so the tokens are identical at any chunk count.
        let target_chunks = self.plan().chunks(text.len());

        // Only a segmenter that can promise a cut leaves the ids alone.
        let Some(boundaries) = self
            .pre
            .as_ref()
            .and_then(|pre| pre.chunk_boundaries(text, target_chunks))
        else {
            return self.encode_text_only_serial(text);
        };

        let chunks: Vec<&str> = boundaries
            .windows(2)
            .filter(|w| w[0] < w[1])
            .map(|w| &text[w[0]..w[1]])
            .collect();

        if chunks.len() <= 1 {
            return self.encode_text_only_serial(text);
        }

        let results: Vec<Vec<u32>> = TOKENIZER_POOL.install(|| {
            chunks
                .par_iter()
                .map(|chunk| {
                    let mut encoded = Vec::with_capacity(chunk.len() / 3);
                    self.encode_text_segment(chunk, &mut encoded);
                    encoded
                })
                .collect()
        });

        results.concat()
    }

    /// [`encode_text_only`](Self::encode_text_only), appending to an existing buffer.
    pub fn encode_text_only_into<'a, I: Normalizable<'a>>(&self, text: I, encoded: &mut Vec<u32>) {
        let text = self.normalize(text);
        let text = text.as_str();

        if self.fan_out(text.len()) {
            let parallel = self.encode_text_only_parallel(text);
            encoded.extend_from_slice(&parallel);
        } else {
            self.encode_text_segment(text, encoded);
        }
    }

    /// Encodes every text in `texts`, returning the ids and the wall-clock time.
    pub fn encode_batch(
        &self,
        texts: &[&str],
        allowed_special: Option<&HashSet<&str>>,
    ) -> BatchEncodeResult {
        use std::time::Instant;

        let start = Instant::now();
        let mut tokens = Vec::with_capacity(texts.len());
        let mut total_tokens = 0;

        for &text in texts {
            let encoded = self.encode(text, allowed_special);
            total_tokens += encoded.len();
            tokens.push(encoded);
        }

        let time_taken = start.elapsed().as_secs_f64();

        BatchEncodeResult {
            tokens,
            total_tokens,
            time_taken,
        }
    }

    /// Encodes `texts` in parallel through Rayon, falling back to
    /// [`encode_batch`](Self::encode_batch) below `options.min_batch_size`.
    pub fn encode_batch_parallel(
        &self,
        texts: &[&str],
        options: Option<ParallelOptions>,
        allowed_special: Option<&HashSet<&str>>,
    ) -> Vec<Vec<u32>> {
        let options = options.unwrap_or_default();
        if texts.len() < options.min_batch_size {
            let sequential_result = self.encode_batch(texts, allowed_special);
            return sequential_result.tokens;
        }

        let default_threads = if options.use_thread_pool {
            TOKENIZER_POOL.threads()
        } else {
            rayon::current_num_threads()
        };
        let threads_used = if options.max_threads > 0 {
            std::cmp::min(options.max_threads, default_threads)
        } else {
            default_threads
        };
        let chunk_size = options.chunk_size.max(1);

        let encode_batch = || {
            texts
                .par_iter()
                .with_min_len(chunk_size)
                .map(|&text| self.encode(text, allowed_special))
                .collect()
        };

        if options.max_threads > 0 && threads_used < default_threads {
            ThreadPoolBuilder::new()
                .num_threads(threads_used)
                .thread_name(|i| format!("tokenizer-custom-{}", i))
                .stack_size(2 * 1024 * 1024)
                .build()
                .expect("Failed to build custom tokenizer thread pool")
                .install(encode_batch)
        } else if options.use_thread_pool {
            TOKENIZER_POOL.install(encode_batch)
        } else {
            encode_batch()
        }
    }

    /// Splits a single text into chunks and encodes those chunks in parallel, so a
    /// Python caller does not pay two crossings for `split_chunks` plus
    /// `encode_batch_parallel`.
    pub fn encode_split_chunks_parallel(
        &self,
        text: &str,
        chunk_size: usize,
        options: Option<ParallelOptions>,
        allowed_special: Option<&HashSet<&str>>,
    ) -> Vec<Vec<u32>> {
        fn flush_chunk<'a>(
            chunks: &mut Vec<Vec<ChunkPiece<'a>>>,
            current: &mut Vec<ChunkPiece<'a>>,
            current_len: &mut usize,
        ) {
            if !current.is_empty() {
                chunks.push(std::mem::take(current));
                *current_len = 0;
            }
        }

        fn push_piece<'a>(
            chunks: &mut Vec<Vec<ChunkPiece<'a>>>,
            current: &mut Vec<ChunkPiece<'a>>,
            current_len: &mut usize,
            chunk_size: usize,
            piece: ChunkPiece<'a>,
            piece_len: usize,
        ) {
            if piece_len == 0 {
                return;
            }

            if current.is_empty() {
                if piece_len > chunk_size {
                    chunks.push(vec![piece]);
                } else {
                    current.push(piece);
                    *current_len = piece_len;
                }
                return;
            }

            if current_len.saturating_add(piece_len) <= chunk_size {
                current.push(piece);
                *current_len += piece_len;
                return;
            }

            flush_chunk(chunks, current, current_len);
            if piece_len > chunk_size {
                chunks.push(vec![piece]);
            } else {
                current.push(piece);
                *current_len = piece_len;
            }
        }

        let options = options.unwrap_or_default();
        let special_id_to_token = self
            .special_tokens
            .as_ref()
            .map(|specials| &specials.id_to_token);
        let mut chunks: Vec<Vec<ChunkPiece<'_>>> = Vec::new();
        let mut current_chunk: Vec<ChunkPiece<'_>> = Vec::new();
        let mut current_len = 0usize;

        self.for_each_special_segment(text, allowed_special, |segment| match segment {
            Segment::Text(segment) => {
                self.for_each_pretoken(segment, |piece| {
                    push_piece(
                        &mut chunks,
                        &mut current_chunk,
                        &mut current_len,
                        chunk_size,
                        ChunkPiece::Text(piece),
                        piece.len(),
                    );
                });
            }
            Segment::Special(id) => {
                let token_len = special_id_to_token
                    .and_then(|tokens| tokens.get(&id))
                    .map(String::len);
                if let Some(token_len) = token_len {
                    push_piece(
                        &mut chunks,
                        &mut current_chunk,
                        &mut current_len,
                        chunk_size,
                        ChunkPiece::Special(id),
                        token_len,
                    );
                } else {
                    debug_assert!(false, "special token id should exist");
                }
            }
        });

        flush_chunk(&mut chunks, &mut current_chunk, &mut current_len);

        let encode_chunk = |chunk: &[ChunkPiece<'_>]| {
            let mut encoded = Vec::new();
            for piece in chunk {
                match piece {
                    ChunkPiece::Text(text_piece) => {
                        let normalized = self.normalize(text_piece);
                        self.encode_text_segment(normalized.as_str(), &mut encoded);
                    }
                    ChunkPiece::Special(token) => encoded.push(*token),
                }
            }
            encoded
        };

        if chunks.len() < options.min_batch_size {
            return chunks
                .into_iter()
                .map(|chunk| encode_chunk(&chunk))
                .collect();
        }

        let default_threads = if options.use_thread_pool {
            TOKENIZER_POOL.threads()
        } else {
            rayon::current_num_threads()
        };
        let threads_used = if options.max_threads > 0 {
            std::cmp::min(options.max_threads, default_threads)
        } else {
            default_threads
        };
        let work_chunk_size = options.chunk_size.max(1);

        let encode_batch = || {
            chunks
                .par_iter()
                .with_min_len(work_chunk_size)
                .map(|chunk| encode_chunk(chunk))
                .collect()
        };

        if options.max_threads > 0 && threads_used < default_threads {
            ThreadPoolBuilder::new()
                .num_threads(threads_used)
                .thread_name(|i| format!("tokenizer-custom-{}", i))
                .stack_size(2 * 1024 * 1024)
                .build()
                .expect("Failed to build custom tokenizer thread pool")
                .install(encode_batch)
        } else if options.use_thread_pool {
            TOKENIZER_POOL.install(encode_batch)
        } else {
            encode_batch()
        }
    }

    /// The text for `tokens`, with special tokens in their literal text form.
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.decode_with(tokens, false)
    }

    /// Like [`decode`](Self::decode), with `skip_special_tokens` as HF defaults it.
    ///
    /// Infallible on UTF-8, matching HF's `ByteLevel::decode_chain`: a vocab row can
    /// be invalid UTF-8 alone, so surviving invalid bytes render as U+FFFD.
    pub fn decode_with(&self, tokens: &[u32], skip_special_tokens: bool) -> String {
        self.decode_result(tokens, skip_special_tokens)
            .into_string()
    }

    /// Decode to a [`DecodeResult`]. The primitive a streaming detokenizer drives:
    /// emit on `Complete`, hold back on `Partial`.
    pub fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        decode_result_from_bytes(
            self.decode_to_bytes(tokens, skip_special_tokens),
            self.decoder.undoes_metaspace(),
        )
    }

    /// Append the bytes `id` decodes to, as the engine spells them: the row itself,
    /// except where a `<0xHH>` row resolves to the byte it names. No decoder step.
    pub fn decode_token_into(&self, id: u32, out: &mut Vec<u8>) {
        self.engine.decode_token_into(id, out);
    }

    /// Byte-building for every decode entry point.
    fn decode_to_bytes(&self, tokens: &[u32], skip_special_tokens: bool) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        // Binding the table once keeps the per-token work to a bitset membership
        // test, with the hash lookup reserved for a token that really is a special.
        let specials = self.special_tokens.as_ref();
        let num_tokens = self.engine.num_tokens();
        for &token in tokens {
            if specials.is_some_and(|s| s.is_special(token)) {
                if !skip_special_tokens || self.preserved_special_ids.contains(&token) {
                    let text = specials
                        .and_then(|s| s.text(token))
                        .expect("the bitset holds exactly the registered specials");
                    bytes.extend_from_slice(text.as_bytes());
                }
                continue;
            }
            // An id neither special nor in the BPE table decodes to nothing.
            if (token as usize) < num_tokens {
                self.engine.decode_token_into(token, &mut bytes);
            }
        }
        bytes
    }

    pub fn decode_batch(&self, batch_tokens: &[Vec<u32>]) -> Vec<String> {
        batch_tokens
            .iter()
            .map(|tokens| self.decode(tokens))
            .collect()
    }

    /// Decodes `batch_tokens` in parallel through Rayon, falling back to
    /// [`decode_batch`](Self::decode_batch) below `options.min_batch_size`.
    pub fn decode_batch_parallel(
        &self,
        batch_tokens: &[Vec<u32>],
        options: Option<ParallelOptions>,
    ) -> Vec<String> {
        let options = options.unwrap_or_default();
        if batch_tokens.len() < options.min_batch_size {
            return self.decode_batch(batch_tokens);
        }

        let decode_all = || batch_tokens.par_iter().map(|t| self.decode(t)).collect();
        if options.use_thread_pool {
            TOKENIZER_POOL.install(decode_all)
        } else {
            decode_all()
        }
    }

    /// The pre-tokenized pieces of `text`, or `text` whole if there is no segmenter.
    pub fn split<'a>(&'a self, text: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        match &self.pre {
            Some(pre) => Either::Left(pre.split(text)),
            None => Either::Right(std::iter::once(text)),
        }
    }

    /// Calls `f` with each piece from the operational pretokenizer.
    #[inline]
    fn for_each_pretoken<'a, F>(&'a self, text: &'a str, mut f: F)
    where
        F: FnMut(&'a str),
    {
        match &self.pre {
            Some(pre) => pre.for_each_piece(text, f),
            None => f(text),
        }
    }

    /// Normalizes `text` if this tokenizer requires it; a noop otherwise.
    pub fn normalize<'a, I: Normalizable<'a>>(&self, text: I) -> NormalizedString<'a> {
        text.normalize(self.normalizer)
    }

    /// `text` with EVERY normalizer step applied, including the ones
    /// [`normalize`](Self::normalize) leaves to the segmenter. For a caller with none.
    pub fn normalize_whole<'a>(&self, text: &'a str) -> Cow<'a, str> {
        self.normalizer.normalize_whole(text)
    }

    /// Segment `text` and encode each piece through the workspace's cache.
    ///
    /// The one thread-local fetch of the encode path, so a 60 KB segment pays once.
    fn encode_text_segment(&self, text: &str, encoded: &mut Vec<u32>) {
        Workspace::with(|ws| self.encode_text_segment_in(text, ws, encoded));
    }

    /// [`encode_text_segment`](Self::encode_text_segment) on a caller-held workspace.
    fn encode_text_segment_in(&self, text: &str, ws: &mut Workspace, out: &mut Vec<u32>) {
        // REJECTED (-13% to -19%): harvesting boundaries into a buffer first. At
        // ~4-byte pieces the store and re-slice cost more than the overlap buys.
        let Some(pre) = &self.pre else {
            self.engine.encode_text(text, ws, out);
            return;
        };
        // The step the normalizer left to the segmenter; see `normalizer::Step`.
        let rewrite = self.normalizer.piece_rewrite();
        if !self.caching {
            let mut buf = Vec::new();
            pre.for_each_piece(text, |piece| match rewrite {
                None => self.engine.encode_pretoken(piece.as_bytes(), ws, out),
                Some(rewrite) => {
                    buf.clear();
                    rewrite(piece.as_bytes(), &mut buf);
                    self.engine.encode_pretoken(&buf, ws, out);
                }
            });
            return;
        }
        let vocab = ws.bind(self.engine.vocab_fingerprint());
        match rewrite {
            None => pre.for_each_piece(text, |piece| {
                ws.encode_piece(&self.engine, vocab, piece.as_bytes(), out);
            }),
            Some(rewrite) => pre.for_each_piece(text, |piece| {
                ws.encode_piece_rewritten(&self.engine, vocab, piece.as_bytes(), out, rewrite);
            }),
        }
    }

    /// Encode `text` as one piece, bypassing the segmenter. The reference the
    /// word-split differential compares against.
    #[doc(hidden)]
    pub fn encode_whole_segment(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let text = self.normalize_whole(text);
        Workspace::with(|ws| self.engine.encode_text(&text, ws, &mut out));
        out
    }

    /// Encode a single pretokenized piece, through the workspace's cache. Fetches the
    /// workspace itself, so a caller in a loop should drive
    /// [`encode_text_only_into`](Self::encode_text_only_into) instead.
    pub fn encode_piece_cached(&self, piece: &str, encoded: &mut Vec<u32>) {
        Workspace::with(|ws| {
            let vocab = ws.bind(self.engine.vocab_fingerprint());
            ws.encode_piece(&self.engine, vocab, piece.as_bytes(), encoded);
        });
    }

    /// Encode one piece on the engine alone, bypassing the cache. The seam the
    /// piece-cache A/B measures through.
    #[doc(hidden)]
    pub fn encode_piece_uncached(&self, piece: &str, ws: &mut Workspace, out: &mut Vec<u32>) {
        self.engine.encode_pretoken(piece.as_bytes(), ws, out);
    }

    pub fn split_with_special(
        &self,
        text: &str,
        allowed_special: Option<&HashSet<&str>>,
    ) -> Vec<String> {
        let mut pieces: Vec<String> = Vec::new();

        self.for_each_special_segment(text, allowed_special, |segment| match segment {
            Segment::Text(segment) => {
                pieces.extend(self.split(segment).map(|piece| piece.to_string()));
            }
            Segment::Special(id) => {
                if let Some(token) = self.special_token_str(id) {
                    pieces.push(token.to_string());
                } else {
                    debug_assert!(false, "special token id should exist");
                }
            }
        });

        pieces
    }

    pub fn split_chunks<'a>(
        &'a self,
        text: &'a str,
        chunk_size: usize,
        allowed_special: Option<&HashSet<&str>>,
    ) -> Vec<&'a str> {
        fn flush_current<'a>(
            chunks: &mut Vec<&'a str>,
            text: &'a str,
            current_start: &mut Option<usize>,
            current_len: &mut usize,
        ) {
            if let Some(start) = current_start.take() {
                let end = start + *current_len;
                chunks.push(&text[start..end]);
                *current_len = 0;
            }
        }

        let mut chunks: Vec<&'a str> = Vec::new();
        let mut current_start: Option<usize> = None;
        let mut current_len = 0usize;
        let mut cursor = 0usize;

        self.for_each_special_segment(text, allowed_special, |segment| {
            let mut push_range = |piece_len: usize| {
                if piece_len == 0 {
                    return;
                }

                let start = cursor;
                let end = start + piece_len;
                cursor = end;

                if current_start.is_none() {
                    if piece_len > chunk_size {
                        chunks.push(&text[start..end]);
                        return;
                    }
                    current_start = Some(start);
                    current_len = piece_len;
                    return;
                }

                if current_len.saturating_add(piece_len) <= chunk_size {
                    current_len += piece_len;
                    return;
                }

                flush_current(&mut chunks, text, &mut current_start, &mut current_len);
                if piece_len > chunk_size {
                    chunks.push(&text[start..end]);
                } else {
                    current_start = Some(start);
                    current_len = piece_len;
                }
            };

            match segment {
                Segment::Text(segment) => {
                    self.for_each_pretoken(segment, |piece| {
                        push_range(piece.len());
                    });
                }
                Segment::Special(id) => {
                    if let Some(token) = self.special_token_str(id) {
                        push_range(token.len());
                    } else {
                        debug_assert!(false, "special token id should exist");
                    }
                }
            }
        });

        flush_current(&mut chunks, text, &mut current_start, &mut current_len);

        chunks
    }

    /// [`count_till_limit_normalized`](Self::count_till_limit_normalized)'s core, over
    /// one special-delimited span. The segmenter cannot stop partway, so past
    /// `token_limit` this stops counting but still visits every piece of the span.
    fn count_till_limit_piece(
        &self,
        text: &str,
        token_limit: usize,
        consumed: usize,
        ws: &mut Workspace,
    ) -> Option<usize> {
        let mut count = Some(consumed);
        self.for_each_pretoken(text, |piece| {
            let Some(consumed) = count else {
                return;
            };
            count = self
                .count_pretoken_till_limit(piece, token_limit - consumed, ws)
                .map(|piece_count| consumed + piece_count);
        });
        count
    }

    fn count_pretoken(&self, piece: &str, ws: &mut Workspace) -> usize {
        match self.normalizer.piece_rewrite() {
            None => self.engine.count_pretoken(piece.as_bytes(), ws),
            Some(rewrite) => ws.count_piece_rewritten(&self.engine, piece.as_bytes(), rewrite),
        }
    }

    fn count_pretoken_till_limit(
        &self,
        piece: &str,
        token_limit: usize,
        ws: &mut Workspace,
    ) -> Option<usize> {
        match self.normalizer.piece_rewrite() {
            None => self
                .engine
                .count_pretoken_till_limit(piece.as_bytes(), token_limit, ws),
            Some(rewrite) => ws.count_piece_till_limit_rewritten(
                &self.engine,
                piece.as_bytes(),
                token_limit,
                rewrite,
            ),
        }
    }
}
/// The shared Gemma 4 tokenizer, named like the `kimi_k2()` constructors above.
pub fn gemma4_tokenizer() -> &'static Tokenizer {
    gemma4::gemma4()
}
#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{segment::bitmap::find_safe_split_point, *};

    /// A long run between specials fans out like a text-only encode, to the
    /// same ids the serial path gives.
    #[test]
    fn a_fanned_out_encode_with_specials_matches_the_serial_one() {
        let text = format!(
            "{}<|im_end|>{}",
            "The quick brown fox jumps over the lazy dog. ".repeat(400),
            "Pack my box with five dozen liquor jugs! ".repeat(400)
        );
        let parallel = kimi_k2().clone();
        parallel.pin_parallel_model(0, 512);
        let serial = kimi_k2().clone();
        serial.pin_parallel_model(usize::MAX, 512);
        let ids = serial.encode(text.as_str(), None);
        assert!(ids.contains(&serial.special_token_id("<|im_end|>").expect("special")));
        assert_eq!(parallel.encode(text.as_str(), None), ids);
    }

    #[test]
    fn test_bom_no_truncate() {
        let text = "hello \u{feff} world";
        for tok in [deepseek_base(), deepseek_32(), kimi_k2(), llama3()] {
            let tokens = tok.encode(text, None);
            let decoded = tok.decode(&tokens);
            assert_eq!(decoded, text);
        }
    }

    #[test]
    fn test_batch_encoding() {
        let tok = kimi_k2();
        let texts = [
            "Hello world",
            "Testing batch encoding",
            "This is a longer text to encode",
        ];

        let batch_result = tok.encode_batch(&texts, None);

        for (i, &text) in texts.iter().enumerate() {
            let individual = tok.encode(text, None);
            assert_eq!(
                batch_result.tokens[i], individual,
                "batch encoding mismatch for text #{i}"
            );
        }

        let expected_total = texts
            .iter()
            .map(|&t| tok.encode(t, None).len())
            .sum::<usize>();
        assert_eq!(
            batch_result.total_tokens, expected_total,
            "total token count mismatch"
        );
    }

    #[test]
    fn test_parallel_batch_encoding() {
        let tok = kimi_k2();
        let texts = vec![
            "Hello world",
            "Testing batch encoding",
            "This is a longer text to encode",
            "Let's test parallel processing",
            "With multiple threads and longer texts",
            "To ensure everything works correctly",
            "And the results match the sequential version",
            "Even with many different inputs",
        ];

        let parallel_result = tok.encode_batch_parallel(&texts, None, None);
        let sequential_result = tok.encode_batch(&texts, None);

        assert_eq!(
            parallel_result.len(),
            sequential_result.tokens.len(),
            "parallel and sequential results should have the same number of outputs"
        );

        for (i, (parallel, sequential)) in parallel_result
            .iter()
            .zip(sequential_result.tokens.iter())
            .enumerate()
        {
            assert_eq!(
                parallel, sequential,
                "parallel and sequential results differ for text #{}",
                i
            );
        }

        assert_eq!(
            parallel_result.iter().map(|t| t.len()).sum::<usize>(),
            sequential_result.total_tokens,
            "parallel and sequential total token counts should match"
        );

        if texts.len() >= ParallelOptions::default().min_batch_size {
            assert!(
                parallel_result.len() > 1,
                "should have used multiple threads"
            );
        }
    }

    #[test]
    fn test_encode_split_chunks_parallel() {
        let tok = kimi_k2();
        let text = "This is a longer input text for split and parallel encoding. ".repeat(128);
        let chunk_size = 96;

        let combined = tok.encode_split_chunks_parallel(&text, chunk_size, None, None);
        let chunks = tok.split_chunks(&text, chunk_size, None);
        let manual = tok.encode_batch_parallel(&chunks, None, None);

        assert_eq!(
            combined, manual,
            "combined and manual pipeline should match"
        );

        let flattened: Vec<u32> = combined.into_iter().flatten().collect();
        let direct = tok.encode(&text, None);
        assert_eq!(
            flattened, direct,
            "flattened chunk tokens should match direct encode"
        );
    }

    #[test]
    fn test_special_tokens_roundtrip() {
        let special_token = "<|end|>";
        let special_id = 1_000_000;
        let tok = kimi_k2()
            .clone()
            .with_special_tokens([(special_token.to_string(), special_id)])
            .expect("special tokens should be valid");

        let text = format!("hello{special_token}world");
        let mut expected = kimi_k2().encode("hello", None);
        expected.push(special_id);
        expected.extend(kimi_k2().encode("world", None));

        assert_eq!(tok.encode(&text, None), expected);
        assert_eq!(tok.count(&text), expected.len());
        assert_eq!(tok.decode(&expected), text.as_str());
        assert_eq!(
            tok.count_till_limit(&text, expected.len()),
            Some(expected.len())
        );
        assert_eq!(tok.count_till_limit(&text, expected.len() - 1), None);
    }

    /// U+003E + U+0338 compose to U+226F: HF splits on the trie before normalizing.
    #[test]
    fn a_special_survives_a_mark_composing_with_its_last_char() {
        let special_id = 1_000_000;
        let mut tok = muse_spark().clone();
        // No built-in family normalizes; a descriptor family may.
        tok.normalizer = Normalizer::Nfc;
        let tok = tok
            .with_special_tokens([("<|x|>".to_string(), special_id)])
            .expect("special tokens should be valid");
        assert_eq!(
            tok.normalizer,
            Normalizer::Nfc,
            "the ordering is only observable where NFC runs"
        );

        let text = "<|x|>\u{338}";
        let ids = tok.encode(text, None);
        assert_eq!(ids.first(), Some(&special_id), "encode gave {ids:?}");
        assert_eq!(tok.count(text), ids.len());
        assert_eq!(
            tok.count_till_limit(text, usize::MAX),
            Some(ids.len()),
            "unbounded count must follow encode ordering"
        );
        assert_eq!(tok.count_till_limit(text, ids.len()), Some(ids.len()));
        assert_eq!(tok.count_till_limit(text, ids.len() - 1), None);

        // The cache keys on raw segment bytes, so the hit path must agree with the miss.
        let mut cache = SegmentCache::new(&tok);
        let mut cached = Vec::new();
        for _ in 0..2 {
            cached.clear();
            tok.encode_segments_cached(text, &mut cache, &mut cached);
            assert_eq!(cached, ids);
        }
    }

    #[test]
    fn no_built_in_family_normalizes() {
        for (name, tok) in [
            ("deepseek_base", deepseek_base()),
            ("deepseek_32", deepseek_32()),
            ("kimi_k2", kimi_k2()),
            ("kimi_k25", kimi_k25()),
            ("kimi_k3", kimi_k3()),
            ("llama3", llama3()),
        ] {
            assert_eq!(
                tok.normalizer,
                Normalizer::None,
                "{name} normalizes; re-verify it against HF"
            );
        }
    }

    #[test]
    fn test_decode_preserves_selected_special_tokens_under_skip() {
        let special_token = "<|role|>";
        let special_id = 1_000_000;
        let mut tok = kimi_k2()
            .clone()
            .with_special_tokens([(special_token.to_string(), special_id)])
            .expect("special tokens should be valid");
        tok.preserve_special_ids([special_id]);

        let mut ids = kimi_k2().encode("hello", None);
        ids.push(special_id);
        ids.extend(kimi_k2().encode("world", None));

        assert_eq!(tok.decode_with(&ids, true), "hello<|role|>world");
    }

    #[test]
    fn test_decode_skips_out_of_range_token_id() {
        // token_bytes resolves the range with get_unchecked: an out-of-range id is UB.
        let tok = kimi_k2();
        let out_of_range = 5_000_000; // far past kimi-k2's ~163k vocabulary

        assert_eq!(tok.decode_with(&[out_of_range], false), "");

        let valid = tok.encode("hello", None);
        let mut ids = valid.clone();
        ids.push(out_of_range);
        ids.extend(tok.encode("world", None));
        assert_eq!(tok.decode_with(&ids, false), "helloworld");
    }

    #[test]
    fn test_decode_renders_invalid_utf8_lossily() {
        // HF runs from_utf8_lossy once over the whole sequence, and 1172 of Kimi K2's
        // rows are invalid UTF-8 standing alone.
        let tok = kimi_k2();
        // The first two bytes of 好 (E5 A5 BD): a rune truncated across two rows.
        let bpe = tok
            .backtracking()
            .expect("kimi is on the backtracking engine");
        let lead = bpe.token(&[0xE5]).expect("byte-level vocab has E5");
        let cont = bpe.token(&[0xA5]).expect("byte-level vocab has A5");
        assert_eq!(tok.decode_with(&[lead, cont], false), "\u{FFFD}");
        // The streaming primitive still holds the truncated rune back.
        assert!(tok.decode_result(&[lead, cont], false).is_partial());
    }

    #[test]
    fn test_decode_keeps_kimi_tool_call_frame() {
        // `special: false` in HF, so HF and vLLM keep them under skip_special_tokens.
        for tok in [kimi_k2(), kimi_k25()] {
            let mut ids = tok.encode("hi", None);
            ids.push(163597); // <|tool_call_begin|>
            ids.extend(tok.encode("call_1", None));
            ids.push(163599); // <|tool_call_end|>
            let decoded = tok.decode_with(&ids, true);
            assert!(
                decoded.contains("<|tool_call_begin|>") && decoded.contains("<|tool_call_end|>"),
                "tool-call frame dropped under skip_special_tokens: {decoded:?}"
            );
        }
    }

    #[test]
    fn test_allowed_special() {
        let end_token = "<|end|>";
        let start_token = "<|start|>";
        let end_id = 1_000_000;
        let start_id = 1_000_001;
        let tok = kimi_k2()
            .clone()
            .with_special_tokens([
                (end_token.to_string(), end_id),
                (start_token.to_string(), start_id),
            ])
            .expect("special tokens should be valid");

        let text = format!("a{end_token}b{start_token}c");

        let mut allowed = HashSet::new();
        allowed.insert(end_token);

        let mut expected = kimi_k2().encode("a", None);
        expected.push(end_id);
        expected.extend(kimi_k2().encode(&format!("b{start_token}c"), None));

        assert_eq!(tok.encode(&text, Some(&allowed)), expected);
    }

    #[test]
    fn test_split_on_zero_width_space() {
        let text = " \u{200B}";
        let tok = deepseek_base();
        let pieces: Vec<&str> = tok.split(text).collect();
        assert_eq!(pieces, vec![" ", "\u{200B}"]);
        let encoded = tok.encode(text, None);
        assert_eq!(encoded, vec![223, 35020]);
        let decoded = tok.decode(&encoded);
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_split_leading_spaces_before_word() {
        let text = "    aucun";
        let tok = deepseek_base();
        let pieces: Vec<&str> = tok.split(text).collect();
        assert_eq!(pieces, vec!["   ", " aucun"]);
        let encoded = tok.encode(text, None);
        let decoded = tok.decode(&encoded);
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_deepseek_32_special_tokens_loaded() {
        let tok = deepseek_32();
        let specials = tok
            .special_tokens()
            .expect("deepseek_32 should expose special tokens");
        // Added tokens in V3.1+, which HF extracts even with add_special_tokens=False.
        assert_eq!(specials.get("<think>").copied(), Some(128798));
        assert_eq!(specials.get("</think>").copied(), Some(128799));
        assert_eq!(tok.encode("<think>", None), vec![128798]);
        assert_eq!(tok.encode("</think>", None), vec![128799]);

        assert_eq!(
            specials.get("<\u{ff5c}User\u{ff5c}>").copied(),
            Some(128803)
        );
        let user_encoded = tok.encode("<\u{ff5c}User\u{ff5c}>", None);
        assert_eq!(user_encoded, vec![128803]);
    }

    #[test]
    fn test_kimi_k2_special_tokens_loaded() {
        let tok = kimi_k2();
        let specials = tok
            .special_tokens()
            .expect("kimi_k2 should expose special tokens");
        assert_eq!(specials.get("[BOS]").copied(), Some(163584));
        assert_eq!(specials.get("[EOS]").copied(), Some(163585));
        assert_eq!(specials.get("<|im_end|>").copied(), Some(163586));
        assert_eq!(specials.get("<|im_user|>").copied(), Some(163587));
        assert_eq!(specials.get("<|im_assistant|>").copied(), Some(163588));
        assert_eq!(specials.get("<|im_system|>").copied(), Some(163594));
        assert_eq!(specials.get("<|im_middle|>").copied(), Some(163601));

        let encoded = tok.encode("<|im_end|>", None);
        assert_eq!(encoded, vec![163586]);
        assert_eq!(tok.decode(&encoded), "<|im_end|>");
    }

    #[test]
    fn test_kimi_k2_basic_encoding() {
        let tok = kimi_k2();
        let text = "Hello, world!";
        let encoded = tok.encode(text, None);
        assert!(!encoded.is_empty());
        let decoded = tok.decode(&encoded);
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_kimi_k2_chinese() {
        let tok = kimi_k2();
        let text = "你好世界";
        let encoded = tok.encode(text, None);
        assert!(!encoded.is_empty());
        let decoded = tok.decode(&encoded);
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_kimi_k2_mixed_cjk_latin() {
        let tok = kimi_k2();
        let text = "Hello你好World世界";
        let encoded = tok.encode(text, None);
        assert!(!encoded.is_empty());
        let decoded = tok.decode(&encoded);
        assert_eq!(decoded, text);
    }

    #[test]
    fn parallel_encode_without_fast_path_does_not_panic() {
        // Regression: `parallel_safe` on with the fast path off unwrapped a None `scheme`.
        let mut tok = kimi_k2().clone();
        tok.pre.as_mut().unwrap().disable_ascii_fast_path();
        tok.pin_parallel_model(0, 512);
        let text = "The quick brown fox jumps over the lazy dog. ".repeat(4000);
        let got = tok.encode_text_only(text.as_str());

        let mut serial = kimi_k2().clone();
        serial.pre.as_mut().unwrap().disable_ascii_fast_path();
        serial.pre.as_mut().unwrap().set_parallel_safe(false);
        assert_eq!(got, serial.encode_text_only(text.as_str()));
    }

    #[test]
    fn adaptive_parallel_encode_matches_serial_across_sizes() {
        // The chunk count varies with size and thread count. o200k's punct arm absorbs
        // `[\r\n/]*` where Kimi's absorbs `[\r\n]*`, so the `/` runs cover that rule.
        for (name, parallel) in [("kimi", kimi_k2()), ("muse_spark", muse_spark())] {
            let mut serial = parallel.clone();
            serial.pre.as_mut().unwrap().set_parallel_safe(false);

            let unit = "The quick brown fox 12345 jumps; over_the lazy dog.\n\tнет 你好 \
                        a/b//c ?!/\n/ end. ";
            for &kb in &[8usize, 16, 32, 64, 128, 256, 512, 800] {
                let mut text = String::new();
                while text.len() < kb * 1024 {
                    text.push_str(unit);
                }
                let got = parallel.encode_text_only(text.as_str());
                let want = serial.encode_text_only(text.as_str());
                assert_eq!(
                    got,
                    want,
                    "{name}: parallel != serial at ~{kb}KB (len={})",
                    text.len()
                );
            }
        }
    }

    /// Run by hand with `--ignored --nocapture`; the arms alternate in one process.
    #[test]
    #[ignore = "timing measurement, not a correctness check"]
    fn specials_prefilter_overhead_report() {
        let corpus =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_15k.txt"))
                .expect("the agentic corpus is checked in");

        for (name, tok) in [
            ("gemma4", crate::gemma4::gemma4()),
            ("qwen35", crate::qwen35::qwen35()),
        ] {
            let _ = tok.encode(&corpus, None);
            let _ = tok.encode_text_only(corpus.as_str());

            const ITERS: u32 = 50;
            let mut with_scan = std::time::Duration::ZERO;
            let mut without_scan = std::time::Duration::ZERO;
            for _ in 0..ITERS {
                let start = std::time::Instant::now();
                std::hint::black_box(tok.encode(std::hint::black_box(corpus.as_str()), None));
                with_scan += start.elapsed();

                let start = std::time::Instant::now();
                std::hint::black_box(tok.encode_text_only(std::hint::black_box(corpus.as_str())));
                without_scan += start.elapsed();
            }

            let ratio = with_scan.as_secs_f64() / without_scan.as_secs_f64();
            eprintln!(
                "{name}: encode/encode_text_only = {ratio:.4} ({:+.1}% gap) over {ITERS} iters \
                 ({:.0} us vs {:.0} us total)",
                (ratio - 1.0) * 100.0,
                with_scan.as_secs_f64() * 1e6,
                without_scan.as_secs_f64() * 1e6,
            );
        }
    }

    /// The piece shape each family produces, which the cache's two tiers are sized from.
    #[test]
    fn piece_shape_report() {
        use bpe::{
            Workspace,
            hash::Key,
            workspace::{NARROW_IDS, WIDE_IDS, WIDE_KEY},
        };

        let text =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_15k.txt"))
                .expect("the agentic corpus is checked in");
        for (name, tok, byte_level) in [
            ("kimi_k2", kimi_k2(), true),
            ("qwen35", crate::qwen35::qwen35(), true),
            ("gemma4", crate::gemma4::gemma4(), false),
        ] {
            // Every step, so a metaspace family's pieces are the words it encodes.
            let normalized = tok.normalize_whole(&text);
            let pre = tok.pre.as_ref().expect("every family here has a segmenter");
            let (mut total, mut wide, mut uncacheable) = (0usize, 0usize, 0usize);
            let (mut work, mut work_uncacheable) = (0usize, 0usize);
            Workspace::with(|ws| {
                let mut ids = Vec::new();
                pre.for_each_piece(&normalized, |piece| {
                    ids.clear();
                    tok.encode_piece_uncached(piece, ws, &mut ids);
                    let bytes = piece.as_bytes();
                    let narrow = Key::<2>::of(bytes).is_some() && ids.len() <= NARROW_IDS;
                    let fits_wide = Key::<WIDE_KEY>::of(bytes).is_some() && ids.len() <= WIDE_IDS;
                    total += 1;
                    wide += usize::from(!narrow && fits_wide);
                    uncacheable += usize::from(!narrow && !fits_wide);
                    // Weight by the square: that is where the time is, not the pieces.
                    let cost = bytes.len() * bytes.len();
                    work += cost;
                    work_uncacheable += if fits_wide { 0 } else { cost };
                });
            });
            let pct = |n: usize, of: usize| n as f64 / of as f64 * 100.0;
            eprintln!(
                "{name}: {total} pieces, {:.1}% need the wide tier, {:.2}% fit neither \
                 ({:.1}% of len^2 work)",
                pct(wide, total),
                pct(uncacheable, total),
                pct(work_uncacheable, work),
            );
            if byte_level {
                assert!(
                    pct(wide, total) < 1.0,
                    "{name}: a byte-level family's pre-tokens are supposed to fit the \
                     narrow tier, but {:.1}% do not -- the tier's geometry was chosen \
                     on that basis",
                    pct(wide, total),
                );
            }
            // Reported rather than bounded: len^2 over-weights the longest pieces.
            assert!(
                pct(uncacheable, total) < 1.0,
                "{name}: {:.2}% of pieces fit neither tier, so the cache cannot \
                 answer for them at all",
                pct(uncacheable, total),
            );
        }
    }

    #[test]
    fn deepseek_count_uses_operational_isolation() {
        let text = "  你";
        let tok = deepseek_base();
        let encoded = tok.encode(text, None);
        assert_eq!(
            tok.split(text).collect::<Vec<_>>(),
            vec![" ", " 你"],
            "the public reference pieces stay unchanged"
        );
        assert_eq!(encoded, vec![262, 804]);
        assert_eq!(tok.count(text), encoded.len());
        assert_eq!(
            tok.count_till_limit(text, encoded.len()),
            Some(encoded.len())
        );
        assert_eq!(tok.count_till_limit(text, encoded.len() - 1), None);
    }

    #[test]
    fn deepseek_split_chunk_apis_use_operational_isolation() {
        let text = "  你";
        let tok = deepseek_base();
        let direct = tok.encode(text, None);
        let chunks = tok.split_chunks(text, 1, None);
        assert_eq!(chunks, vec!["  ", "你"]);
        assert_eq!(chunks.concat(), text);
        let split_ids: Vec<u32> = chunks
            .iter()
            .flat_map(|chunk| tok.encode(chunk, None))
            .collect();
        assert_eq!(split_ids, direct);

        let parallel_ids: Vec<u32> = tok
            .encode_split_chunks_parallel(text, 1, None, None)
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(parallel_ids, direct);
    }

    /// Every family, including the two [`Tokenizer::split`] cannot or does not cut.
    fn all_families() -> [(&'static str, &'static Tokenizer); 11] {
        [
            ("kimi_k2", kimi_k2()),
            ("kimi_k25", kimi_k25()),
            ("kimi_k3", kimi_k3()),
            ("deepseek_base", deepseek_base()),
            ("deepseek_32", deepseek_32()),
            ("llama3", llama3()),
            ("mimo_v2", crate::mimo_v2::mimo_v2()),
            ("glm5", crate::glm5::glm5()),
            ("muse_spark", muse_spark()),
            ("qwen35", crate::qwen35::qwen35()),
            ("gemma4", crate::gemma4::gemma4()),
        ]
    }

    fn char_boundary_at_or_before(s: &str, target: usize) -> usize {
        let mut end = target.min(s.len());
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        end
    }

    #[test]
    fn count_agrees_with_encode_len_for_every_family() {
        let corpus =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_15k.txt"))
                .expect("the agentic corpus is checked in");

        for (name, tok) in all_families() {
            let mut checked = 0usize;
            let mut check = |text: &str| {
                assert_eq!(
                    tok.count(text),
                    tok.encode(text, None).len(),
                    "{name}: count disagrees with encode for {text:?}"
                );
                checked += 1;
            };

            for text in [
                "",
                " ",
                "  ",
                "a",
                "a b",
                "a  b",
                "hello world",
                "héllo wörld",
                "你好 世界",
                "🎓 x",
                "tab\there",
                "a\u{0301} b",
                "\u{feff}",
                "hello \u{feff} world",
                " \u{200B}",
                "<|end|>",
                "<|start|>middle<|end|>",
                "[not a special]",
                "<not either>",
            ] {
                check(text);
            }

            check(&corpus);
            for start in (0..corpus.len()).step_by(3_000) {
                let begin = char_boundary_at_or_before(&corpus, start);
                let end = char_boundary_at_or_before(&corpus, start + 811);
                check(&corpus[begin..end]);
            }

            let mut rng = tokenizer_testdata::adversarial::Rng::new(0xD1B5_4A32_ADF1_9B67);
            let mut buf = String::with_capacity(64);
            for _ in 0..500 {
                rng.adversarial_string(40, &mut buf);
                check(&buf);
            }

            assert!(checked > 500, "{name}: only {checked} cases");
        }
    }

    #[test]
    fn count_till_limit_agrees_with_count_around_the_limit_for_every_family() {
        let corpus =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_15k.txt"))
                .expect("the agentic corpus is checked in");
        let prefix = &corpus[..char_boundary_at_or_before(&corpus, 4_000)];

        for (name, tok) in all_families() {
            for text in ["", "a", "hello world", prefix, corpus.as_str()] {
                let total = tok.count(text);
                assert_eq!(
                    tok.count_till_limit(text, total),
                    Some(total),
                    "{name}: count_till_limit at the exact count ({total}) for {} bytes",
                    text.len()
                );
                assert_eq!(
                    tok.count_till_limit(text, total + 1),
                    Some(total),
                    "{name}: count_till_limit above the count for {} bytes",
                    text.len()
                );
                assert_eq!(
                    tok.count_till_limit(text, 0),
                    if total == 0 { Some(0) } else { None },
                    "{name}: count_till_limit(0) for {} bytes",
                    text.len()
                );
                if total > 0 {
                    assert_eq!(
                        tok.count_till_limit(text, total - 1),
                        None,
                        "{name}: count_till_limit just under the count for {} bytes",
                        text.len()
                    );
                }
            }
        }
    }

    /// First-pass hit rate of the shipped cache over the corpus at its real geometry.
    /// `optimization_audit`'s warm number is the ceiling; this is the floor.
    #[test]
    fn the_piece_cache_hit_rate_on_the_corpus_is_worth_reporting() {
        use bpe::{
            Host, Workspace,
            hash::Key,
            piece_cache::{NARROW_SHARE, PieceCache, Vocab},
            workspace::NARROW_IDS,
        };

        let text =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_175k.txt"))
                .expect("the agentic corpus is checked in");
        let tok = crate::qwen35::qwen35();
        let pre = tok.pre.as_ref().expect("qwen has a pretokenizer");

        let mut cache = PieceCache::<2, NARROW_IDS>::new(Host::get(), NARROW_SHARE);
        let vocab = Vocab::of(tok.vocab_fingerprint());
        let (mut total, mut hits) = (0usize, 0usize);
        Workspace::with(|ws| {
            let mut ids = Vec::new();
            for piece in pre.split(&text) {
                total += 1;
                // A piece too long to key bypasses the cache and counts as a miss.
                let Some(key) = Key::<2>::of(piece.as_bytes()) else {
                    continue;
                };
                let hash = key.hash(vocab.fingerprint());
                if cache.get(hash, &key, vocab).is_some() {
                    hits += 1;
                    continue;
                }
                ids.clear();
                tok.encode_piece_uncached(piece, ws, &mut ids);
                cache.insert(hash, &key, vocab, &ids);
            }
        });

        let rate = hits as f64 / total as f64;
        eprintln!(
            "piece cache: {hits}/{total} = {:.1}% first-pass hit rate ({} slots, {}-way)",
            rate * 100.0,
            cache.capacity(),
            cache.ways(),
        );
        // The design's simulation put a 4,096-slot 2-way cache at 89-96%. Loose, so a
        // corpus change cannot fail the build, but a collapse means pure overhead.
        assert!(
            rate > 0.80,
            "hit rate collapsed to {:.1}%, so the cache is overhead",
            rate * 100.0
        );
    }

    /// Two families share one thread-local cache, so the key mixes in the fingerprint.
    #[test]
    fn the_piece_cache_does_not_leak_between_vocabularies() {
        const PIECES: [&str; 6] = ["hello", " the", "world", "a", " of", "ing"];

        // Baselines on their own threads, where no cache is shared.
        let qwen_alone: Vec<Vec<u32>> = std::thread::spawn(|| {
            PIECES
                .iter()
                .map(|p| crate::qwen35::qwen35().encode_text_only(*p))
                .collect()
        })
        .join()
        .expect("baseline thread");
        let gemma_alone: Vec<Vec<u32>> = std::thread::spawn(|| {
            PIECES
                .iter()
                .map(|p| crate::gemma4::gemma4().encode(p, None))
                .collect()
        })
        .join()
        .expect("baseline thread");

        // Without this the test could pass while proving nothing.
        assert_ne!(
            qwen_alone, gemma_alone,
            "the two vocabularies must disagree somewhere for this to be a test"
        );

        // Interleaved, so every lookup hits a cache the other family has written to.
        for (i, piece) in PIECES.iter().enumerate() {
            assert_eq!(
                crate::qwen35::qwen35().encode_text_only(*piece),
                qwen_alone[i],
                "qwen {piece:?} after gemma"
            );
            assert_eq!(
                crate::gemma4::gemma4().encode(piece, None),
                gemma_alone[i],
                "gemma {piece:?} after qwen"
            );
            assert_eq!(
                crate::qwen35::qwen35().encode_text_only(*piece),
                qwen_alone[i],
                "qwen {piece:?} on the second pass"
            );
        }
    }

    /// Every family carrying a scheme, with an input above `PARALLEL_THRESHOLD`.
    fn chunking_subjects() -> Vec<(&'static str, &'static Tokenizer, String)> {
        let base =
            std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_175k.txt"))
                .expect("the agentic corpus is checked in");

        vec![
            ("muse_spark", muse_spark(), base.clone()),
            ("kimi_k2", kimi_k2(), base.clone()),
            ("qwen35", crate::qwen35::qwen35(), base.clone()),
            ("mimo_v2", crate::mimo_v2::mimo_v2(), base.clone()),
            ("glm5", crate::glm5::glm5(), base.clone()),
            ("llama3", llama3(), base),
        ]
    }

    /// The pieces-level test below uses short strings, where the end-of-input rules
    /// (`\s+$`, the `\s+\s` lookahead) behave differently than they do mid-text.
    #[test]
    fn a_safe_split_never_changes_the_ids() {
        for (family, tok, text) in chunking_subjects() {
            let rules = tok.pre.as_ref().unwrap().scheme().expect("a scheme");
            let bytes = text.as_bytes();
            let whole = tok.encode_text_only_serial(&text);

            // Every 997th byte, coprime with the workload length.
            let mut checked = 0usize;
            for target in (1..bytes.len()).step_by(997) {
                let Some(split) = find_safe_split_point(bytes, target, rules) else {
                    continue;
                };
                if split == 0 || split >= text.len() {
                    continue;
                }
                let mut halves = tok.encode_text_only_serial(&text[..split]);
                halves.extend(tok.encode_text_only_serial(&text[split..]));
                assert_eq!(
                    halves, whole,
                    "{family}: splitting at {split} changed the ids"
                );
                checked += 1;
            }
            assert!(
                checked > 100,
                "{family}: only {checked} split points probed"
            );
        }
    }

    /// A wrong boundary shows up only above the threshold, where no golden reaches.
    #[test]
    fn chunked_encoding_matches_serial_at_every_chunk_count() {
        for (family, tok, base) in chunking_subjects() {
            let whole = tok.encode_text_only_serial(&base);
            let bytes = base.as_bytes();
            let rules = tok.pre.as_ref().unwrap().scheme().expect("a scheme");

            for chunks in 2..=TOKENIZER_POOL.threads().max(2) {
                let step = bytes.len() / chunks;
                let mut ids = Vec::new();
                let mut prev = 0usize;
                for i in 1..chunks {
                    let Some(split) = find_safe_split_point(bytes, i * step, rules) else {
                        continue;
                    };
                    if split <= prev || split >= base.len() {
                        continue;
                    }
                    ids.extend(tok.encode_text_only_serial(&base[prev..split]));
                    prev = split;
                }
                ids.extend(tok.encode_text_only_serial(&base[prev..]));
                assert_eq!(ids, whole, "{family}: {chunks} chunks changed the ids");
            }
        }
    }

    #[test]
    fn encode_text_only_agrees_with_itself_across_the_parallel_threshold() {
        for (family, tok, text) in chunking_subjects() {
            // Pinned: the measured threshold rises with the host's load, and a
            // busy test run can lift it past the corpus and leave both arms serial.
            let tok = tok.clone();
            tok.pin_parallel_model(0, 512);
            let parallel = tok.encode_text_only(text.as_str());
            let normalized = tok.normalize(text.as_str());
            let serial = tok.encode_text_only_serial(normalized.as_str());
            assert_eq!(parallel, serial, "{family}: the parallel path diverged");
        }
    }

    #[test]
    fn test_find_safe_split_point_correctness() {
        let tok = kimi_k2();
        let pre = tok.pre.as_ref().unwrap();
        let rules = pre.scheme().expect("kimi carries a scheme");
        let cases = [
            "abcdef123456",
            "abc   def",
            "abc\ndef",
            "abc!!!def",
            " hello world",
            "aaa bbb ccc",
            "Hello, world! This is a test. 123 456 789.\nNew paragraph here.",
            "don't won't can't they're we've I'll she'd",
            "!!!\n\nabc   \ndef!!!   ghi\n\njkl",
        ];
        for text in cases {
            let bytes = text.as_bytes();
            let whole_pieces: Vec<&str> = pre.split(text).collect();

            for target in (1..text.len()).step_by(3) {
                if let Some(split) = find_safe_split_point(bytes, target, rules) {
                    assert!(split >= target, "split point before target");
                    assert!(split <= target + 128, "split point too far from target");
                    assert!(split <= text.len(), "split point past end");

                    let left: Vec<&str> = pre.split(&text[..split]).collect();
                    let right: Vec<&str> = pre.split(&text[split..]).collect();
                    let mut combined = left;
                    combined.extend(right);
                    assert_eq!(
                        whole_pieces, combined,
                        "Split at {} broke parity for {:?}",
                        split, text
                    );
                }
            }
        }
    }

    /// Both engines produce plausible ids, so no golden sees a family on the wrong one.
    #[test]
    fn every_shipping_tokenizer_is_on_the_backtracking_engine() {
        for (name, tok) in [
            ("kimi_k2", kimi_k2()),
            ("kimi_k25", kimi_k25()),
            ("kimi_k3", kimi_k3()),
            ("deepseek_base", deepseek_base()),
            ("deepseek_32", deepseek_32()),
            ("llama3", llama3()),
            ("mimo_v2", crate::mimo_v2::mimo_v2()),
        ] {
            assert!(
                tok.backtracking().is_some(),
                "{name} is no longer on the backtracking engine"
            );
        }
    }

    /// K2/K2.5/K3 and the two DeepSeeks share a rank table by design; two different
    /// tables must never collide.
    #[test]
    fn vocab_fingerprints_distinguish_every_rank_table() {
        let distinct = [
            kimi_k2(),
            deepseek_base(),
            muse_spark(),
            crate::glm5::glm5(),
        ];
        let mut fps: Vec<u64> = distinct.iter().map(|t| t.vocab_fingerprint()).collect();
        let before = fps.len();
        fps.sort_unstable();
        fps.dedup();
        assert_eq!(
            fps.len(),
            before,
            "two rank tables share a fingerprint: {fps:?}"
        );

        for (a, b) in [
            (kimi_k2(), kimi_k25()),
            (kimi_k2(), kimi_k3()),
            (deepseek_base(), deepseek_32()),
        ] {
            assert_eq!(
                a.vocab_fingerprint(),
                b.vocab_fingerprint(),
                "these share a dict, so they must share a fingerprint"
            );
        }
    }

    /// [`Tokenizer::encode_piece_cached`] sends a pretoken that is itself a vocab token
    /// straight to that id. HF calls that `ignore_merges`, and of these checkpoints only
    /// GLM sets it: GLM is pinned on its own below, so a vocab here the merges would
    /// decompose differently must fail.
    #[test]
    fn tiktoken_vocabs_are_bpe_closures_of_their_ranks() {
        for (name, tok) in [
            ("kimi_k2", kimi_k2()),
            ("kimi_k25", kimi_k25()),
            ("deepseek_base", deepseek_base()),
            ("deepseek_32", deepseek_32()),
        ] {
            let bpe = tok.backtracking().expect("tiktoken family");
            let special_ids: HashSet<u32> = tok
                .special_tokens()
                .map(|m| m.values().copied().collect())
                .unwrap_or_default();
            let mut single_byte_atomics = 0usize;
            for id in 0..bpe.num_tokens() as u32 {
                let bytes = bpe.token_bytes(id);
                assert_eq!(
                    bpe.encode_via_backtracking(bytes),
                    vec![id],
                    "{name}: token {id} ({:?}) does not encode to itself, so the \
                     whole-token shortcut in encode_piece_cached would diverge from \
                     the merge loop",
                    String::from_utf8_lossy(bytes),
                );
                if bpe.is_atomic(id) {
                    if bytes.len() == 1 {
                        single_byte_atomics += 1;
                    } else {
                        assert!(
                            special_ids.contains(&id),
                            "{name}: multi-byte token {id} ({:?}) is unreachable by \
                             merging and is not a registered special: rank order is \
                             not merge order for this vocabulary",
                            String::from_utf8_lossy(bytes),
                        );
                    }
                }
            }
            assert_eq!(
                single_byte_atomics, 256,
                "{name}: expected all 256 single-byte tokens to be the atomic base"
            );
        }
    }

    /// GLM sets `ignore_merges`, and these rows decompose differently under their own
    /// merges, so only the whole-piece lookup reaches them. The count is pinned so a
    /// re-vendored vocab that moves it is noticed. Each is one pretoken of its own text,
    /// and some are longer than the piece length the encoder may cut at.
    #[test]
    fn glm5_rows_only_ignore_merges_reaches_encode_whole() {
        let tok = crate::glm5::glm5();
        let bpe = tok.applicative().expect("glm is on the applicative engine");
        let mut merged = Vec::new();
        let unreachable: Vec<u32> = (0..bpe.num_tokens() as u32)
            .filter(|&id| {
                merged.clear();
                bpe.encode_bytes_into(bpe.token_bytes(id), &mut merged)
                    .expect("byte-level");
                merged != [id]
            })
            .collect();
        assert_eq!(unreachable.len(), 893, "rows the merges do not reach");
        for id in unreachable {
            let text = std::str::from_utf8(bpe.token_bytes(id)).expect("each is UTF-8");
            assert_eq!(tok.encode(text, None), vec![id], "{text:?}");
            assert_eq!(tok.count(text), 1, "{text:?}");
        }
    }

    /// The scheme replaces the regex outright, so the two must agree on every token.
    #[test]
    fn scheme_matches_regex_over_full_vocab() {
        use crate::scheme::{Scheme, next_piece};
        for (name, tok, scheme) in [
            ("kimi_k2", kimi_k2(), Scheme::KIMI),
            ("muse_spark", muse_spark(), Scheme::O200K),
        ] {
            let pre = tok.pre.as_ref().expect("has a pretokenizer");
            let mut mismatches = 0usize;
            let mut first: Option<(u32, Vec<String>, Vec<String>)> = None;
            for id in 0..tok.num_tokens() as u32 {
                let Ok(s) = std::str::from_utf8(tok.token_bytes(id)) else {
                    continue;
                };
                if s.is_empty() {
                    continue;
                }
                let want: Vec<&str> = pre.split(s).collect();
                let mut got: Vec<&str> = Vec::new();
                let bytes = s.as_bytes();
                let mut pos = 0;
                while pos < bytes.len() {
                    let end = next_piece(bytes, pos, scheme);
                    assert!(end > pos, "{name}: scheme did not advance in {s:?}");
                    got.push(&s[pos..end]);
                    pos = end;
                }
                if got != want {
                    mismatches += 1;
                    first.get_or_insert_with(|| {
                        (
                            id,
                            want.iter().map(|s| (*s).to_string()).collect(),
                            got.iter().map(|s| (*s).to_string()).collect(),
                        )
                    });
                }
            }
            assert_eq!(
                mismatches, 0,
                "{name}: {mismatches} scheme-vs-regex mismatch(es); first (id, regex, scheme) = {first:?}"
            );
        }
    }

    /// Exhaustive over the vocab, so Unicode-class mis-splits (NBSP, `½`) still fail.
    #[test]
    fn fast_path_matches_regex_over_full_vocab() {
        for (name, tok) in [("kimi_k2", kimi_k2()), ("muse_spark", muse_spark())] {
            let pre = tok
                .pre
                .as_ref()
                .expect("fast-path model has a pretokenizer");
            assert!(pre.scheme().is_some(), "{name} has no fast path");
            let n = tok.num_tokens();
            let mut fast_ids: Vec<u32> = Vec::new();
            let mut regex_ids: Vec<u32> = Vec::new();
            let mut mismatches = 0usize;
            let mut first: Option<(u32, Vec<u32>, Vec<u32>)> = None;
            for id in 0..n as u32 {
                let bytes = tok.token_bytes(id);
                let Ok(s) = std::str::from_utf8(bytes) else {
                    continue;
                };
                fast_ids.clear();
                regex_ids.clear();
                pre.for_each_scheme_piece(s, |p| tok.encode_piece_cached(p, &mut fast_ids));
                for p in pre.split(s) {
                    tok.encode_piece_cached(p, &mut regex_ids);
                }
                if fast_ids != regex_ids {
                    mismatches += 1;
                    first.get_or_insert_with(|| (id, regex_ids.clone(), fast_ids.clone()));
                }
            }
            assert_eq!(
                mismatches, 0,
                "{name}: {mismatches} fast-vs-regex mismatch(es) over {n} tokens; \
                 first (id, regex_ids, fast_ids) = {first:?}"
            );
        }
    }

    #[test]
    fn test_parallel_encoding_parity() {
        let tok = kimi_k2();

        // Sized from the constant: pinned to 16384, this went vacuous when it moved.
        let template = "Hello, world! This is test content. 123 numbers here.\n\
                        Don't stop! They're running tests.\n\
                        \u{4f60}\u{597d}\u{4e16}\u{754c} mixed content here.\n\
                        Some punctuation: !!!... and more text follows.\n\
                        \n\
                        New paragraph with   extra   spaces   everywhere.\n";
        let want = tok.parallel_threshold() + template.len();
        let mut large_text = String::with_capacity(want + template.len());
        while large_text.len() < want {
            large_text.push_str(template);
        }
        assert!(
            large_text.len() >= tok.parallel_threshold(),
            "input must cross the fan-out threshold or both arms run serial"
        );

        let sequential_tokens: Vec<u32> = {
            let pre = tok.pre.as_ref().unwrap();
            let mut tokens = Vec::new();
            pre.for_each_scheme_piece(&large_text, |piece| {
                tok.encode_piece_cached(piece, &mut tokens);
            });
            tokens
        };

        let parallel_tokens = tok.encode_text_only(&large_text);

        assert_eq!(
            sequential_tokens,
            parallel_tokens,
            "Parallel encoding produced different tokens (seq={}, par={})",
            sequential_tokens.len(),
            parallel_tokens.len()
        );

        let small_text = &large_text[..16383.min(large_text.len())];
        let small_sequential: Vec<u32> = {
            let pre = tok.pre.as_ref().unwrap();
            let mut tokens = Vec::new();
            pre.for_each_scheme_piece(small_text, |piece| {
                tok.encode_piece_cached(piece, &mut tokens);
            });
            tokens
        };
        let small_encoded = tok.encode_text_only(small_text);
        assert_eq!(
            small_sequential, small_encoded,
            "Below-threshold encoding mismatch"
        );
    }

    #[test]
    fn llama3_constructs_lazily() {
        // The 256 reserved specials live only in the special-token table.
        assert_eq!(llama3().num_tokens(), 128000);
    }

    #[test]
    fn llama3_encodes_basic_hello_world() {
        // HF reference (meta-llama/Llama-3.1-8B-Instruct tokenizer.json).
        assert_eq!(llama3().encode("hello world", None), vec![15339, 1917]);
    }

    #[test]
    fn llama3_encodes_empty_string() {
        assert!(llama3().encode("", None).is_empty());
    }

    #[test]
    fn llama3_emits_special_inside_text() {
        // HF reference. The special-token scan cuts at the marker, leaving the lone
        // space before it as its own token (220) via the pretokenizer's `\s+$` arm.
        assert_eq!(
            llama3().encode("the <|begin_of_text|> is here", None),
            vec![1820, 220, 128000, 374, 1618],
        );
    }

    #[test]
    fn llama3_decode_skip_strips_specials() {
        let tok = llama3();
        let bot = tok.special_tokens().unwrap()["<|begin_of_text|>"];
        let eot = tok.special_tokens().unwrap()["<|eot_id|>"];
        let hello = tok.encode("hello", None);
        let mut ids = vec![bot];
        ids.extend(&hello);
        ids.push(eot);

        assert_eq!(tok.decode_with(&ids, true), "hello");
        assert_eq!(
            tok.decode_with(&ids, false),
            "<|begin_of_text|>hello<|eot_id|>"
        );
    }
}
