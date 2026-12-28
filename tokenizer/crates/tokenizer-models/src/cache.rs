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
//! In-process token caches shared by every chat encoder.
//!
//! [`MessageCache`] is the byte-budgeted LRU backing both the per-message
//! families (one entry per message) and the whole-prompt families (one per
//! request); `SingleSlotCache` memoizes the tool-schema and system-prompt
//! prefixes. Keys hash through [`cache_hasher`], xxh3 seeded per process.

use std::{
    hash::{BuildHasher, Hasher},
    mem::size_of,
    sync::{LazyLock, OnceLock},
};

use lru::LruCache;
use rayon::prelude::*;
use tokenizer_core::Host;
use xxhash_rust::xxh3::Xxh3;

/// Thread pool for parallel encoding, shared by every family's cache.
static ENCODER_POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
    let num_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        });
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|i| format!("encoder-{}", i))
        .stack_size(2 * 1024 * 1024)
        .build()
        .expect("Failed to build encoder thread pool")
});

/// Per-process random seed for cache-key hashing. From OS entropy, so a client
/// cannot precompute prompts that collide the whole-prompt caches: those verify
/// a hit with a second hash rather than by re-comparing the client-controlled
/// prompt bytes. Fixed for the process, so lookups within it stay stable.
fn cache_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| std::collections::hash_map::RandomState::new().hash_one(0u64))
}

/// The shared non-cryptographic hasher for every in-process cache key.
#[inline]
pub fn cache_hasher() -> impl Hasher {
    Xxh3::with_seed(cache_seed())
}

/// Share of the machine's memory the message cache may hold by default. Weights
/// and a KV cache want the same DRAM, so the tokenizer's standing share stays
/// small and scales with the host: one sixty-fourth is 2 GiB on the 128 GiB host
/// the old fixed 2 GiB default was chosen on, and the floor on a 4 GiB container.
const CACHE_MEMORY_SHARE: u64 = 64;

/// The historical fixed 2 GiB cache limit, retained for source compatibility.
///
/// [`Config::default`] uses [`default_cache_memory_limit`] instead. Pass this
/// constant explicitly only when the old host-independent limit is required.
pub const DEFAULT_CACHE_MEMORY_LIMIT: usize = 2 << 30;

/// Never less than 64 MiB: a 500-token turn is 2 KiB, so tens of thousands fit.
const MIN_CACHE_MEMORY_LIMIT: usize = 64 << 20;

/// Never more than 4 GiB, past which it holds more history than sessions return
/// for, in the memory the KV cache wants.
const MAX_CACHE_MEMORY_LIMIT: usize = 4 << 30;

/// Bytes the message cache holds unless [`Config`] names a limit of its own.
#[must_use]
pub fn default_cache_memory_limit() -> usize {
    cache_memory_limit(Host::get().memory_bytes)
}

fn cache_memory_limit(memory_bytes: u64) -> usize {
    let share = memory_bytes / CACHE_MEMORY_SHARE;
    let available = usize::try_from(memory_bytes).unwrap_or(MAX_CACHE_MEMORY_LIMIT);
    usize::try_from(share)
        .unwrap_or(MAX_CACHE_MEMORY_LIMIT)
        .clamp(MIN_CACHE_MEMORY_LIMIT, MAX_CACHE_MEMORY_LIMIT)
        .min(available)
}

const PARALLEL_THRESHOLD: usize = 4;

/// Below this many uncached bytes a cold turn of several short messages fans
/// out to the pool and loses to a plain sequential encode.
const PARALLEL_MIN_BYTES: usize = 4096;

/// Share of the message cache's budget one prefix slot may hold. One in 4,096
/// of 2 GiB is 128 Ki tokens, the old fixed cap.
const PREFIX_CACHE_SHARE: usize = 4096;

/// Prefix and suffix each retain one independently keyed value.
const PREFIX_CACHE_SLOTS: usize = 2;

/// 16 Ki tokens is an order of magnitude past any real system prompt or tool
/// schema; past 1 Mi a slot is holding a document rather than a prefix.
const MIN_PREFIX_CACHE_TOKENS: usize = 16 << 10;
const MAX_PREFIX_CACHE_TOKENS_CAP: usize = 1 << 20;

/// Tokens a prefix slot may keep; a longer prefix is appended but not cached.
///
/// Each configured budget gets its own cap. The usual cap is proportional to
/// the message LRU, but the minimum yields to what both slots can afford so a
/// small explicit budget remains a real bound. An unlimited LRU keeps the hard
/// per-slot ceiling that prevents a single prefix from growing without bound.
fn max_prefix_cache_tokens(cache_memory_limit: usize) -> usize {
    if cache_memory_limit == 0 {
        return MAX_PREFIX_CACHE_TOKENS_CAP;
    }
    let proportional = cache_memory_limit / PREFIX_CACHE_SHARE / size_of::<u32>();
    let affordable = cache_memory_limit / PREFIX_CACHE_SLOTS / size_of::<u32>();
    proportional
        .clamp(MIN_PREFIX_CACHE_TOKENS, MAX_PREFIX_CACHE_TOKENS_CAP)
        .min(affordable)
}

pub trait CacheEntry: Send {
    fn memory_bytes(&self) -> usize;
    fn tokens(&self) -> &[u32];
}

/// Feature toggles for the encoder cache, all defaulting to `true`.
#[derive(Debug, Clone)]
pub struct Config {
    pub enable_cache: bool,
    pub enable_parallel: bool,
    pub enable_buffer_reuse: bool,
    /// Maximum bytes for the message cache. 0 = unlimited.
    pub cache_memory_limit: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enable_cache: true,
            enable_parallel: true,
            enable_buffer_reuse: true,
            cache_memory_limit: default_cache_memory_limit(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EncodeStats {
    pub total_messages: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub parallel_batches: u64,
    pub sequential_batches: u64,
}

impl EncodeStats {
    /// Hit rate in [0, 1], or 0.0 before any message has been processed.
    pub fn hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            return 0.0;
        }
        self.cache_hits as f64 / total as f64
    }
}

/// The encoded tokens for one keyed prefix, replaced on any hash change. Not an
/// LRU, so alternating between two values misses every time: it fits a prefix
/// stable within a serving session.
#[derive(Default)]
struct SingleSlotCache {
    hash: u64,
    tokens: Vec<u32>,
}

impl SingleSlotCache {
    /// Append the cached tokens for `hash` to `out` on a hit; otherwise call
    /// `encode_fn`, store and append that. Appending rather than returning a
    /// slice avoids a `.to_vec()` the borrow checker would otherwise force.
    fn get_or_encode_into<F: FnOnce() -> Vec<u32>>(
        &mut self,
        hash: u64,
        out: &mut Vec<u32>,
        max_tokens: usize,
        encode_fn: F,
    ) {
        if hash != 0 && hash == self.hash {
            out.extend_from_slice(&self.tokens);
            return;
        }
        let tokens = encode_fn();
        out.extend_from_slice(&tokens);
        if tokens.len() > max_tokens || tokens.capacity() > max_tokens {
            // Drop any prior slot too: nothing may be pinned outside the budget.
            *self = Self::default();
            return;
        }
        self.tokens = tokens;
        self.hash = hash;
    }
}

fn slot_into_buffer<F: FnOnce() -> Vec<u32>>(
    slot: &mut SingleSlotCache,
    buffer: &mut Vec<u32>,
    enable_cache: bool,
    hash: u64,
    max_tokens: usize,
    encode_fn: F,
) {
    if enable_cache {
        slot.get_or_encode_into(hash, buffer, max_tokens, encode_fn);
    } else {
        buffer.extend_from_slice(&encode_fn());
    }
}

/// The per-message LRU every encoder composes, so each implements only its own
/// template logic: eviction under a memory limit, parallel dispatch, stats,
/// the two prefix slots, and the shared output buffer.
pub struct MessageCache<E: CacheEntry> {
    cache: LruCache<u64, E>,
    cache_memory: usize,
    token_buffer: Vec<u32>,
    config: Config,
    max_prefix_cache_tokens: usize,
    stats: EncodeStats,
    prefix_cache: SingleSlotCache,
    suffix_cache: SingleSlotCache,
}

impl<E: CacheEntry> MessageCache<E> {
    pub fn new(config: Config) -> Self {
        let max_prefix_cache_tokens = max_prefix_cache_tokens(config.cache_memory_limit);
        Self {
            // Eviction is memory-driven, so the LRU grows on demand: a
            // count-capped `LruCache::new(cap)` would pre-allocate a `cap`-sized
            // table per encoder for a ceiling the budget reaches first.
            cache: LruCache::unbounded(),
            cache_memory: 0,
            token_buffer: Vec::new(),
            config,
            max_prefix_cache_tokens,
            stats: EncodeStats::default(),
            prefix_cache: SingleSlotCache::default(),
            suffix_cache: SingleSlotCache::default(),
        }
    }

    /// Which of `hashes` are misses. `verify` returns false for a hash
    /// collision, which counts as a miss. Peeks, so nothing is promoted.
    pub fn find_uncached<F>(&mut self, hashes: &[u64], verify: F) -> Vec<usize>
    where
        F: Fn(usize, &E) -> bool,
    {
        let uncached: Vec<usize> = if self.config.enable_cache {
            hashes
                .iter()
                .enumerate()
                .filter(|&(i, h)| match self.cache.peek(h) {
                    Some(entry) => !verify(i, entry),
                    None => true,
                })
                .map(|(i, _)| i)
                .collect()
        } else {
            (0..hashes.len()).collect()
        };

        let msg_count = hashes.len() as u64;
        self.stats.total_messages += msg_count;
        let hits = msg_count - uncached.len() as u64;
        self.stats.cache_hits += hits;
        self.stats.cache_misses += uncached.len() as u64;

        uncached
    }

    /// Encode the messages at `indices`, in parallel or not. `T` is `E` for an
    /// infallible encoder, or `Result<(u64, E), _>` when the caller handles errors.
    pub fn encode_uncached<T, F>(
        &mut self,
        indices: &[usize],
        content_bytes: usize,
        encode_fn: F,
    ) -> Vec<T>
    where
        F: Fn(usize) -> T + Send + Sync,
        T: Send,
    {
        if indices.is_empty() {
            return Vec::new();
        }

        let use_parallel = self.config.enable_parallel
            && indices.len() >= PARALLEL_THRESHOLD
            && content_bytes >= PARALLEL_MIN_BYTES;

        if use_parallel {
            self.stats.parallel_batches += 1;
            ENCODER_POOL.install(|| indices.par_iter().map(|&i| encode_fn(i)).collect())
        } else {
            self.stats.sequential_batches += 1;
            indices.iter().map(|&i| encode_fn(i)).collect()
        }
    }

    /// Insert encoded entries, evicting in LRU order after each until the cache
    /// is back under `cache_memory_limit`. An entry larger than the budget goes
    /// the same way, so an insert can evict what the caller is about to read
    /// back. **The cache is advisory: callers must produce correct output
    /// whatever it holds**, typically by writing the freshly-encoded tokens to
    /// the output buffer before inserting them. Replacement is an explicit
    /// pop-then-put; the LRU crate's own would skip the `cache_memory` accounting.
    pub fn insert_batch(&mut self, entries: impl IntoIterator<Item = (u64, E)>) {
        for (hash, entry) in entries {
            if let Some(evicted) = self.cache.pop(&hash) {
                self.release(&evicted);
            }

            self.cache_memory += entry.memory_bytes();
            self.cache.put(hash, entry);

            if self.config.cache_memory_limit > 0 {
                while self.cache_memory > self.config.cache_memory_limit {
                    let Some((_, evicted)) = self.cache.pop_lru() else {
                        break;
                    };
                    self.release(&evicted);
                }
            }
        }
    }

    fn release(&mut self, evicted: &E) {
        let bytes = evicted.memory_bytes();
        debug_assert!(
            self.cache_memory >= bytes,
            "cache_memory underflow: {} < {bytes}",
            self.cache_memory,
        );
        self.cache_memory = self.cache_memory.saturating_sub(bytes);
    }

    /// Look up a cached entry, promoting it to MRU.
    pub fn get(&mut self, hash: u64) -> Option<&E> {
        self.cache.get(&hash)
    }

    /// Look up a cached entry without LRU promotion.
    pub fn peek(&self, hash: u64) -> Option<&E> {
        self.cache.peek(&hash)
    }

    /// Cache the request-prefix tokens: a tool schema, a system prompt. Hash `0`
    /// is the sentinel that always re-encodes, and costs a collision one encode.
    pub fn encode_prefix_cached_into_buffer<F>(&mut self, hash: u64, encode_fn: F)
    where
        F: FnOnce() -> Vec<u32>,
    {
        slot_into_buffer(
            &mut self.prefix_cache,
            &mut self.token_buffer,
            self.config.enable_cache,
            hash,
            self.max_prefix_cache_tokens,
            encode_fn,
        );
    }

    /// Cache the request-suffix tokens: the trailing blocks a family emits after
    /// the message walk, which for K3 carry the client's whole response schema.
    /// A slot of its own, or the two ends of one request evict each other.
    pub fn encode_suffix_cached_into_buffer<F>(&mut self, hash: u64, encode_fn: F)
    where
        F: FnOnce() -> Vec<u32>,
    {
        slot_into_buffer(
            &mut self.suffix_cache,
            &mut self.token_buffer,
            self.config.enable_cache,
            hash,
            self.max_prefix_cache_tokens,
            encode_fn,
        );
    }

    /// Append the tokens of a verified hit to the buffer, reporting whether it
    /// appended. Destructures for the disjoint borrows that save a `to_vec()`.
    pub fn assemble_cached<V>(&mut self, hash: u64, verify: V) -> bool
    where
        V: FnOnce(&E) -> bool,
    {
        let Self {
            cache,
            token_buffer,
            ..
        } = self;

        if let Some(entry) = cache.get(&hash)
            && verify(entry)
        {
            token_buffer.extend_from_slice(entry.tokens());
            return true;
        }
        false
    }

    /// Like [`assemble_cached`](Self::assemble_cached), but re-encodes on a miss
    /// instead of emitting nothing. The per-message assembler interleaves framing
    /// around each body, so a no-op would keep the framing and drop the body --
    /// and an `insert_batch` may have evicted the entry since it was encoded.
    pub fn assemble_cached_or_encode<V, G>(&mut self, hash: u64, verify: V, encode_fn: G)
    where
        V: FnOnce(&E) -> bool,
        G: FnOnce() -> Vec<u32>,
    {
        if !self.assemble_cached(hash, verify) {
            let tokens = encode_fn();
            self.token_buffer.extend_from_slice(&tokens);
        }
    }

    pub fn buffer(&mut self) -> &mut Vec<u32> {
        &mut self.token_buffer
    }

    pub fn buffer_slice(&self) -> &[u32] {
        &self.token_buffer
    }

    /// Ready the buffer for a new pass, keeping its capacity if reuse is on.
    pub fn clear_buffer(&mut self) {
        if self.config.enable_buffer_reuse {
            self.token_buffer.clear();
        } else {
            self.token_buffer = Vec::new();
        }
    }

    /// Call after assembly, so cache-disabled mode accumulates nothing.
    pub fn clear_if_disabled(&mut self) {
        if !self.config.enable_cache {
            self.cache.clear();
            self.cache_memory = 0;
        }
    }

    pub fn enable_cache(&self) -> bool {
        self.config.enable_cache
    }

    pub fn stats(&self) -> &EncodeStats {
        &self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = EncodeStats::default();
    }

    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Drops every cached encoding: the per-message entries and both prefix
    /// slots.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_memory = 0;
        self.prefix_cache = SingleSlotCache::default();
        self.suffix_cache = SingleSlotCache::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_budget_follows_the_machine() {
        let limit = default_cache_memory_limit();
        assert!(limit <= MAX_CACHE_MEMORY_LIMIT);
        assert!(limit as u64 <= Host::get().memory_bytes);
        assert_eq!(cache_memory_limit(128u64 << 30), DEFAULT_CACHE_MEMORY_LIMIT);
        assert_eq!(cache_memory_limit(4u64 << 30), MIN_CACHE_MEMORY_LIMIT);
        assert_eq!(cache_memory_limit(512u64 << 20), MIN_CACHE_MEMORY_LIMIT);
        assert_eq!(cache_memory_limit(32u64 << 20), 32 << 20);
    }

    #[test]
    fn prefix_slot_caps_preserve_bounds_and_unlimited_semantics() {
        let minimum_budget = MIN_PREFIX_CACHE_TOKENS * PREFIX_CACHE_SLOTS * size_of::<u32>();
        assert_eq!(
            max_prefix_cache_tokens(minimum_budget),
            MIN_PREFIX_CACHE_TOKENS
        );
        assert_eq!(
            max_prefix_cache_tokens(minimum_budget - 1),
            MIN_PREFIX_CACHE_TOKENS - 1
        );
        assert_eq!(
            max_prefix_cache_tokens(usize::MAX),
            MAX_PREFIX_CACHE_TOKENS_CAP
        );
        assert_eq!(max_prefix_cache_tokens(0), MAX_PREFIX_CACHE_TOKENS_CAP);
        // The old fixed cap, on the host it was chosen on.
        assert_eq!(max_prefix_cache_tokens(2usize << 30), 131_072);
    }

    #[test]
    fn effective_host_budget_bounds_default_prefix_slots() {
        let effective_memory = 512u64 << 20;
        let cache_limit = cache_memory_limit(effective_memory);
        let prefix_tokens = max_prefix_cache_tokens(cache_limit);
        let retained_prefix_bytes = prefix_tokens * PREFIX_CACHE_SLOTS * size_of::<u32>();
        assert!(cache_limit as u64 <= effective_memory);
        assert!(retained_prefix_bytes <= cache_limit);
    }

    struct TestEntry {
        data: Vec<u8>,
    }

    impl TestEntry {
        fn new(size: usize) -> Self {
            Self {
                data: vec![0u8; size],
            }
        }
    }

    impl CacheEntry for TestEntry {
        fn memory_bytes(&self) -> usize {
            self.data.len()
        }
        fn tokens(&self) -> &[u32] {
            &[] // TestEntry doesn't store tokens
        }
    }

    fn default_cache() -> MessageCache<TestEntry> {
        MessageCache::new(Config::default())
    }

    fn small_cache(limit: usize) -> MessageCache<TestEntry> {
        MessageCache::new(Config {
            cache_memory_limit: limit,
            ..Default::default()
        })
    }

    #[test]
    fn test_lru_ordering() {
        let mut cache = small_cache(300);
        cache.insert_batch(vec![
            (1, TestEntry::new(100)),
            (2, TestEntry::new(100)),
            (3, TestEntry::new(100)),
        ]);
        assert_eq!(cache.cache_len(), 3);

        cache.insert_batch(vec![(4, TestEntry::new(100))]);
        assert_eq!(cache.cache_len(), 3);
        assert!(cache.peek(1).is_none());
        assert!(cache.peek(2).is_some());
        assert!(cache.peek(3).is_some());
        assert!(cache.peek(4).is_some());
    }

    #[test]
    fn test_memory_bounded_eviction() {
        let mut cache = small_cache(200);
        cache.insert_batch(vec![(1, TestEntry::new(100)), (2, TestEntry::new(100))]);
        assert_eq!(cache.cache_len(), 2);

        cache.insert_batch(vec![(3, TestEntry::new(150))]);
        assert!(cache.peek(1).is_none());
        assert!(cache.peek(2).is_none());
        assert!(cache.peek(3).is_some());
    }

    #[test]
    fn test_stats_accuracy() {
        let mut cache = default_cache();
        cache.insert_batch(vec![(0, TestEntry::new(10)), (1, TestEntry::new(10))]);

        let uncached = cache.find_uncached(&[0, 1, 2, 3], |_i, _entry| true);
        assert_eq!(uncached, vec![2, 3]);
        assert_eq!(cache.stats().total_messages, 4);
        assert_eq!(cache.stats().cache_hits, 2);
        assert_eq!(cache.stats().cache_misses, 2);
    }

    #[test]
    fn test_hit_rate() {
        let stats = EncodeStats {
            cache_hits: 3,
            cache_misses: 1,
            ..Default::default()
        };
        assert!((stats.hit_rate() - 0.75).abs() < f64::EPSILON);
    }

    #[test]
    fn test_hit_rate_no_data() {
        let stats = EncodeStats::default();
        assert!((stats.hit_rate()).abs() < f64::EPSILON);
    }

    #[test]
    fn test_prefix_cache_hit() {
        let mut cache = default_cache();
        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(42, || vec![1, 2, 3]);
        assert_eq!(cache.buffer_slice(), &[1, 2, 3]);

        cache.encode_prefix_cached_into_buffer(42, || panic!("should not be called"));
        assert_eq!(cache.buffer_slice(), &[1, 2, 3, 1, 2, 3]);
    }

    #[test]
    fn test_prefix_and_suffix_slots_do_not_evict_each_other() {
        // One slot for both ends of a request would miss on every call.
        let mut cache = default_cache();
        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(1, || vec![1]);
        cache.encode_suffix_cached_into_buffer(2, || vec![2]);

        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(1, || panic!("prefix must still be cached"));
        cache.encode_suffix_cached_into_buffer(2, || panic!("suffix must still be cached"));
        assert_eq!(cache.buffer_slice(), &[1, 2]);
    }

    #[test]
    fn configured_budget_bounds_both_prefix_slots() {
        let configured_budget = 64;
        let mut cache = small_cache(configured_budget);
        let max_tokens = max_prefix_cache_tokens(configured_budget);
        assert_eq!(max_tokens, 8);

        cache.encode_prefix_cached_into_buffer(1, || vec![1; max_tokens]);
        cache.encode_suffix_cached_into_buffer(2, || vec![2; max_tokens]);
        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(1, || panic!("prefix must be cached"));
        cache.encode_suffix_cached_into_buffer(2, || panic!("suffix must be cached"));

        let retained_bytes = (cache.prefix_cache.tokens.capacity()
            + cache.suffix_cache.tokens.capacity())
            * size_of::<u32>();
        assert!(
            retained_bytes <= configured_budget,
            "slots retained {retained_bytes} bytes under a {configured_budget}-byte budget"
        );
    }

    #[test]
    fn test_prefix_cache_miss() {
        let mut cache = default_cache();
        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(42, || vec![1, 2, 3]);

        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(99, || vec![4, 5, 6]);
        assert_eq!(cache.buffer_slice(), &[4, 5, 6]);
    }

    #[test]
    fn test_prefix_cache_zero_hash_always_misses() {
        let mut cache = default_cache();
        cache.encode_prefix_cached_into_buffer(0, || vec![1, 2, 3]);

        let mut called = false;
        cache.encode_prefix_cached_into_buffer(0, || {
            called = true;
            vec![4, 5, 6]
        });
        assert!(called);
    }

    #[test]
    fn test_prefix_cache_skips_oversized() {
        let mut cache = default_cache();
        let max_tokens = cache.max_prefix_cache_tokens;

        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(1, || vec![9u32; max_tokens]);
        cache.encode_prefix_cached_into_buffer(1, || panic!("at-cap prefix must stay cached"));

        let mut reencoded = false;
        cache.clear_buffer();
        cache.encode_prefix_cached_into_buffer(2, || vec![9u32; max_tokens + 1]);
        cache.encode_prefix_cached_into_buffer(2, || {
            reencoded = true;
            vec![9u32; max_tokens + 1]
        });
        assert!(reencoded, "oversized prefix must not be cached");
    }

    #[test]
    fn test_collision_detection() {
        let mut cache = default_cache();
        cache.insert_batch(vec![(42, TestEntry::new(10))]);

        let uncached = cache.find_uncached(&[42], |_i, _entry| false);
        assert_eq!(uncached, vec![0]);
        assert_eq!(cache.stats().cache_misses, 1);
        assert_eq!(cache.stats().cache_hits, 0);
    }

    #[test]
    fn test_buffer_reuse_enabled() {
        let mut cache = MessageCache::<TestEntry>::new(Config {
            enable_buffer_reuse: true,
            ..Default::default()
        });
        cache.buffer().extend_from_slice(&[1, 2, 3]);
        let cap_before = cache.buffer().capacity();
        cache.clear_buffer();
        assert!(cache.buffer_slice().is_empty());
        assert_eq!(cache.buffer().capacity(), cap_before);
    }

    #[test]
    fn test_buffer_reuse_disabled() {
        let mut cache = MessageCache::<TestEntry>::new(Config {
            enable_buffer_reuse: false,
            ..Default::default()
        });
        cache.buffer().extend_from_slice(&[1, 2, 3]);
        cache.clear_buffer();
        assert!(cache.buffer_slice().is_empty());
        assert_eq!(cache.buffer().capacity(), 0);
    }

    #[test]
    fn test_unlimited_capacity() {
        let mut cache = small_cache(0); // 0 = unlimited
        for i in 0..100 {
            cache.insert_batch(vec![(i, TestEntry::new(1000))]);
        }
        assert_eq!(cache.cache_len(), 100);
    }

    #[test]
    fn test_single_entry_capacity() {
        let mut cache = small_cache(100);
        cache.insert_batch(vec![(1, TestEntry::new(100))]);
        assert_eq!(cache.cache_len(), 1);

        cache.insert_batch(vec![(2, TestEntry::new(100))]);
        assert_eq!(cache.cache_len(), 1);
        assert!(cache.peek(1).is_none());
        assert!(cache.peek(2).is_some());
    }

    #[test]
    fn test_encode_uncached_parallel() {
        let mut cache = MessageCache::<TestEntry>::new(Config {
            enable_parallel: true,
            ..Default::default()
        });
        let indices: Vec<usize> = (0..PARALLEL_THRESHOLD + 1).collect();
        let results =
            cache.encode_uncached(&indices, PARALLEL_MIN_BYTES, |i| TestEntry::new(i + 1));
        assert_eq!(results.len(), PARALLEL_THRESHOLD + 1);
        assert_eq!(cache.stats().parallel_batches, 1);
        assert_eq!(cache.stats().sequential_batches, 0);
    }

    #[test]
    fn test_encode_uncached_sequential() {
        let mut cache = MessageCache::<TestEntry>::new(Config {
            enable_parallel: true,
            ..Default::default()
        });
        let indices: Vec<usize> = (0..PARALLEL_THRESHOLD - 1).collect();
        let results =
            cache.encode_uncached(&indices, PARALLEL_MIN_BYTES, |i| TestEntry::new(i + 1));
        assert_eq!(results.len(), PARALLEL_THRESHOLD - 1);
        assert_eq!(cache.stats().parallel_batches, 0);
        assert_eq!(cache.stats().sequential_batches, 1);
    }

    #[test]
    fn test_encode_uncached_below_byte_threshold_is_sequential() {
        let mut cache = MessageCache::<TestEntry>::new(Config {
            enable_parallel: true,
            ..Default::default()
        });
        // Past the message-count threshold, but too little content to fan out.
        let indices: Vec<usize> = (0..PARALLEL_THRESHOLD + 1).collect();
        let results =
            cache.encode_uncached(&indices, PARALLEL_MIN_BYTES - 1, |i| TestEntry::new(i + 1));
        assert_eq!(results.len(), PARALLEL_THRESHOLD + 1);
        assert_eq!(cache.stats().parallel_batches, 0);
        assert_eq!(cache.stats().sequential_batches, 1);
    }

    #[test]
    fn test_clear_if_disabled() {
        let mut cache = MessageCache::<TestEntry>::new(Config {
            enable_cache: false,
            ..Default::default()
        });
        cache.insert_batch(vec![(1, TestEntry::new(10))]);
        assert_eq!(cache.cache_len(), 1);

        cache.clear_if_disabled();
        assert_eq!(cache.cache_len(), 0);
    }

    #[test]
    fn test_clear_if_disabled_noop_when_enabled() {
        let mut cache = default_cache();
        cache.insert_batch(vec![(1, TestEntry::new(10))]);
        cache.clear_if_disabled();
        assert_eq!(cache.cache_len(), 1); // not cleared
    }

    #[test]
    fn test_insert_batch_overwrite() {
        let mut cache = default_cache();
        cache.insert_batch(vec![(1, TestEntry::new(100))]);
        assert_eq!(cache.peek(1).unwrap().memory_bytes(), 100);

        cache.insert_batch(vec![(1, TestEntry::new(200))]);
        assert_eq!(cache.cache_len(), 1);
        assert_eq!(cache.peek(1).unwrap().memory_bytes(), 200);
    }

    #[test]
    fn test_get_promotes_to_mru() {
        let mut cache = small_cache(300);
        cache.insert_batch(vec![
            (1, TestEntry::new(100)),
            (2, TestEntry::new(100)),
            (3, TestEntry::new(100)),
        ]);

        assert!(cache.get(1).is_some());

        cache.insert_batch(vec![(4, TestEntry::new(100))]);
        assert!(cache.peek(1).is_some()); // promoted, survived
        assert!(cache.peek(2).is_none()); // LRU, evicted
        assert!(cache.peek(3).is_some());
        assert!(cache.peek(4).is_some());
    }

    #[test]
    fn test_encode_uncached_empty() {
        let mut cache = default_cache();
        let results = cache.encode_uncached(&[], 0, |_| TestEntry::new(10));
        assert!(results.is_empty());
        assert_eq!(cache.stats().parallel_batches, 0);
        assert_eq!(cache.stats().sequential_batches, 0);
    }

    #[test]
    fn test_reset_stats() {
        let mut cache = default_cache();
        cache.find_uncached(&[0, 1], |_, _| false);
        assert_eq!(cache.stats().total_messages, 2);
        cache.reset_stats();
        assert_eq!(cache.stats().total_messages, 0);
        assert_eq!(cache.stats().cache_hits, 0);
        assert_eq!(cache.stats().cache_misses, 0);
    }

    #[test]
    fn test_clear_cache() {
        let mut cache = default_cache();
        cache.insert_batch(vec![(1, TestEntry::new(100)), (2, TestEntry::new(100))]);
        assert_eq!(cache.cache_len(), 2);
        cache.clear_cache();
        assert_eq!(cache.cache_len(), 0);
        assert!(cache.peek(1).is_none());
    }

    #[test]
    fn test_oversized_entry_does_not_pin_budget() {
        let mut cache = small_cache(200);
        cache.insert_batch(vec![(1, TestEntry::new(100)), (2, TestEntry::new(100))]);
        assert_eq!(cache.cache_len(), 2);

        cache.insert_batch(vec![(3, TestEntry::new(500))]);
        assert_eq!(cache.cache_len(), 0, "oversized entry must not pin memory");
        assert!(cache.peek(3).is_none());
    }

    struct TokenEntry {
        id: u32,
        tokens: Vec<u32>,
    }

    impl TokenEntry {
        fn new(id: u32, tokens: Vec<u32>) -> Self {
            Self { id, tokens }
        }
    }

    impl CacheEntry for TokenEntry {
        fn memory_bytes(&self) -> usize {
            4 + self.tokens.len() * 4
        }
        fn tokens(&self) -> &[u32] {
            &self.tokens
        }
    }

    #[test]
    fn test_assemble_cached_hit() {
        let mut cache = MessageCache::<TokenEntry>::new(Config::default());
        cache.insert_batch(vec![(42, TokenEntry::new(1, vec![10, 20, 30]))]);
        cache.clear_buffer();

        let found = cache.assemble_cached(42, |entry| entry.id == 1);
        assert!(found);
        assert_eq!(cache.buffer_slice(), &[10, 20, 30]);
    }

    #[test]
    fn test_assemble_cached_miss() {
        let mut cache = MessageCache::<TokenEntry>::new(Config::default());
        cache.clear_buffer();

        let found = cache.assemble_cached(99, |_| true);
        assert!(!found);
        assert!(cache.buffer_slice().is_empty());
    }

    #[test]
    fn test_assemble_cached_verify_fails() {
        let mut cache = MessageCache::<TokenEntry>::new(Config::default());
        cache.insert_batch(vec![(42, TokenEntry::new(1, vec![10, 20, 30]))]);
        cache.clear_buffer();

        let found = cache.assemble_cached(42, |_entry| false);
        assert!(!found);
        assert!(cache.buffer_slice().is_empty());
    }

    #[test]
    fn test_assemble_cached_multiple() {
        let mut cache = MessageCache::<TokenEntry>::new(Config::default());
        cache.insert_batch(vec![
            (1, TokenEntry::new(1, vec![10, 20])),
            (2, TokenEntry::new(2, vec![30, 40])),
        ]);
        cache.clear_buffer();

        cache.assemble_cached(1, |_| true);
        cache.assemble_cached(2, |_| true);
        assert_eq!(cache.buffer_slice(), &[10, 20, 30, 40]);
    }
}
