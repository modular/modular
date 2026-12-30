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
//! Ref-counted LRU cache for vision-encoder outputs.
//!
//! Port of the MAX reference `VisionEncoderCache`
//! (`max/python/max/pipelines/lib/vision_encoder_cache.py`), adapted to Mach:
//! entries store HOST bf16 embedding bytes (the executor H2D-copies them into
//! the batch's vision inject buffer each step) rather than device buffers, and
//! are keyed on the image's `content_key` (the router-shared xxh3 of the
//! encoded bytes) rather than a tokenizer-computed hash.
//!
//! Capacity is a BYTE budget, not an entry count: entries vary ~4x in size
//! (a still image is ~267 rows where a pooled video frame is ~66, times
//! hidden times 2 B bf16), so an entry count either over-commits host memory
//! on image-heavy traffic or under-uses it on video-heavy traffic. An entry's
//! cost is its embedding payload length; the per-entry bookkeeping is noise
//! next to the multi-MiB payloads and is not counted.
//!
//! The scheduler pins an image when a chunk first needs it and releases it
//! after the final occurrence of its key has committed into KV. A dispatched
//! batch also holds a shared lease, so cancellation or preemption cannot
//! release a pending encode's pin. Insertion reconciles both sets of refs.
//!
//! Referenced entries may exceed the byte budget, including a single image
//! larger than the budget. Such oversized entries are transient: the final
//! unpin removes them immediately. Other unpinned entries follow LRU, and
//! releasing refs drains any remaining budget overshoot.
//!
//! A fresh encode is inserted while its copy to the host is in flight
//! ([`EmbeddingBytes::Pinned`]), so its next chunk hits it, and settles to
//! host bytes once the copy is done ([`VisionEmbeddingCache::settle`]).

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt,
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};

use crate::{DeviceEventToken, HostPadToken, RuntimeBridge, TensorHandle};

/// One cached image's encoder output.
#[derive(Clone, Debug)]
pub struct CachedEmbedding {
    /// Row-major `[rows, hidden]` bf16 bytes. Shared, so a lookup can hand
    /// the bytes out without copying under the cache lock.
    pub bytes: EmbeddingBytes,
    /// Number of embedding rows (the image's soft-token count).
    pub rows: u32,
}

/// Where a cached image's bytes are.
#[derive(Clone)]
pub enum EmbeddingBytes {
    /// On the host.
    Host(Arc<[u8]>),
    /// Copying from the device into page-locked memory.
    Pinned(PinnedRows),
}

impl EmbeddingBytes {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Host(bytes) => bytes.len(),
            Self::Pinned(rows) => rows.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The host bytes, `None` while the copy is in flight.
    #[must_use]
    pub fn host(&self) -> Option<&Arc<[u8]>> {
        match self {
            Self::Host(bytes) => Some(bytes),
            Self::Pinned(_) => None,
        }
    }
}

impl fmt::Debug for EmbeddingBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Host(bytes) => f.debug_tuple("Host").field(&bytes.len()).finish(),
            Self::Pinned(rows) => f.debug_tuple("Pinned").field(&rows.range).finish(),
        }
    }
}

/// One encoder launch's output, copying into a page-locked pad on device 0's
/// stream until `event` fires.
pub struct PinnedOutput {
    pad: HostPadToken,
    event: DeviceEventToken,
}

/// One image's bytes within a [`PinnedOutput`].
#[derive(Clone)]
pub struct PinnedRows {
    /// A mutex, not `unsafe impl Sync`: the scheduler may drop the last handle.
    output: Arc<Mutex<PinnedOutput>>,
    range: Range<usize>,
}

impl PinnedOutput {
    /// Starts copying `tensor` into a fresh pad and records its event. `None`
    /// when the bridge has no pad to copy into.
    pub fn copy(rt: &mut dyn RuntimeBridge, tensor: &TensorHandle) -> Option<Arc<Mutex<Self>>> {
        let bytes = rt.tensor_num_elements(tensor) * rt.tensor_dtype(tensor).size_bytes();
        let pad = rt.alloc_host_pad(bytes, 0)?;
        if !rt.copy_tensor_to_host_pad_async(tensor, &pad) {
            return None;
        }
        let event = rt.event_create();
        rt.event_record(&event);
        Some(Arc::new(Mutex::new(Self { pad, event })))
    }
}

impl PinnedRows {
    /// `range` of `output`'s bytes.
    #[must_use]
    pub fn new(output: &Arc<Mutex<PinnedOutput>>, range: Range<usize>) -> Self {
        Self {
            output: Arc::clone(output),
            range,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.range.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    fn output(&self) -> std::sync::MutexGuard<'_, PinnedOutput> {
        self.output.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The bytes on the host once the copy is done, without waiting: `None`
    /// while it is in flight.
    pub fn try_host(&self, rt: &mut dyn RuntimeBridge) -> Option<Arc<[u8]>> {
        let output = self.output();
        rt.event_is_ready(&output.event)
            .then(|| Arc::from(&output.pad.bytes()[self.range.clone()]))
    }

    /// Enqueues a copy of bytes `range` of these into `dst` at `dst_offset` on
    /// `dst`'s stream. Returns false when the bridge cannot enqueue it.
    pub fn copy_to_device(
        &self,
        rt: &mut dyn RuntimeBridge,
        dst: &TensorHandle,
        dst_offset: usize,
        range: Range<usize>,
    ) -> bool {
        assert!(
            range.end <= self.len(),
            "a pinned copy past its image's bytes"
        );
        let output = self.output();
        rt.copy_host_pad_to_tensor_range(
            dst,
            dst_offset,
            &output.pad,
            self.range.start + range.start,
            range.len(),
        )
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.output, &other.output) && self.range == other.range
    }
}

struct Entry {
    embedding: CachedEmbedding,
    /// Number of request and dispatched-batch refs. An entry with
    /// `ref_count > 0` is never evicted.
    ref_count: u32,
    /// LRU stamp: monotonically increasing use counter. Larger = more recent.
    last_used: u64,
}

/// Ref-counted LRU cache keyed on media `content_key`. See the module docs
/// for semantics; `max_bytes == 0` disables storage entirely (every lookup
/// misses, every insert is dropped), matching the Python `enabled` property.
///
/// Key `0` is the "no content key" sentinel (the Python falsy-hash rule):
/// lookups miss, inserts and acquires are no-ops, so an unkeyed image is
/// simply re-encoded every time.
pub struct VisionEmbeddingCache {
    entries: HashMap<i64, Entry>,
    max_bytes: usize,
    /// Sum of the resident entries' embedding payload lengths.
    total_bytes: usize,
    /// The evictable entries (`ref_count == 0`), ordered by recency as
    /// `(last_used, key)`. A byte budget can force several evictions per
    /// insert, so eviction must be cheaper than a full scan: popping the
    /// oldest tuple is O(log N). Ref-held entries are kept OUT of the set
    /// (removed when `acquire` takes an entry 0→1, reinserted when
    /// `release_request` returns it 1→0) rather than skipped during the scan,
    /// so membership itself encodes evictability. Stamps come from a
    /// monotonic counter and each entry holds exactly one, so tuples never
    /// collide.
    evictable: BTreeSet<(u64, i64)>,
    /// Keys acquired per live request; drained by `release_request`.
    request_refs: HashMap<u64, HashSet<i64>>,
    /// Combined request and batch counts, including keys not yet resident.
    /// Device-cache eviction and late insert use the same O(1) pin lookup.
    key_refs: HashMap<i64, u32>,
    /// Prevents leases surviving `clear()` from releasing a later generation's refs.
    generation: u64,
    /// Source of `Entry::last_used` stamps.
    clock: u64,
    /// Resident keys whose bytes are [`EmbeddingBytes::Pinned`].
    pinned: HashSet<i64>,
}

impl VisionEmbeddingCache {
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_bytes,
            total_bytes: 0,
            evictable: BTreeSet::new(),
            request_refs: HashMap::new(),
            key_refs: HashMap::new(),
            generation: 0,
            clock: 0,
            pinned: HashSet::new(),
        }
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        self.max_bytes > 0
    }

    /// Whether a request or dispatched batch still needs this key. Remains
    /// meaningful when host caching is disabled, for device-cache residency.
    #[must_use]
    pub fn is_referenced(&self, content_key: i64) -> bool {
        self.key_refs.contains_key(&content_key)
    }

    /// Pins this batch's unique content keys until its last clone is dropped.
    /// The pin precedes encoding, so even a late insert sees the batch ref.
    #[must_use]
    pub fn lease(
        cache: Arc<Mutex<Self>>,
        keys: impl IntoIterator<Item = i64>,
    ) -> Arc<VisionCacheLease> {
        let keys: HashSet<i64> = keys.into_iter().filter(|&key| key != 0).collect();
        let generation = {
            let mut locked = cache.lock().unwrap_or_else(PoisonError::into_inner);
            for &key in &keys {
                locked.pin_entry(key);
            }
            locked.generation
        };
        Arc::new(VisionCacheLease {
            cache,
            keys,
            generation,
        })
    }

    /// Number of resident entries. Residency may exceed `max_bytes` while
    /// every resident entry is ref-held (the overshoot invariant).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total embedding payload bytes currently resident. May exceed
    /// `max_bytes` while the overshoot invariant holds it there.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Request and batch reference count of `content_key`'s entry, or `None` when
    /// the key is not resident.
    #[must_use]
    pub fn ref_count(&self, content_key: i64) -> Option<u32> {
        self.entries.get(&content_key).map(|e| e.ref_count)
    }

    /// Number of keys `request_id` currently holds refs on: zero once
    /// [`release_request`](Self::release_request) ran (or when the request
    /// never acquired anything).
    #[must_use]
    pub fn request_ref_count(&self, request_id: u64) -> usize {
        self.request_refs.get(&request_id).map_or(0, HashSet::len)
    }

    /// Whether `content_key` is resident with `rows` rows. Unlike
    /// [`lookup`](Self::lookup), it leaves the entry's recency alone. Key `0`
    /// is never resident.
    #[must_use]
    pub fn holds(&self, content_key: i64, rows: u32) -> bool {
        content_key != 0
            && self
                .entries
                .get(&content_key)
                .is_some_and(|e| e.embedding.rows == rows)
    }

    /// Looks up `content_key`, refreshing its LRU recency on a hit. Key `0`
    /// (no content key) always misses.
    pub fn lookup(&mut self, content_key: i64) -> Option<&CachedEmbedding> {
        if content_key == 0 {
            return None;
        }
        self.clock += 1;
        let clock = self.clock;
        self.entries.get_mut(&content_key).map(|e| {
            if e.ref_count == 0 {
                self.evictable.remove(&(e.last_used, content_key));
                self.evictable.insert((clock, content_key));
            }
            e.last_used = clock;
            &e.embedding
        })
    }

    /// Stores a full encode result. Referenced entries may exceed the budget;
    /// unreferenced entries must fit. Oversized entries survive only while
    /// referenced. A resident key only has its recency refreshed.
    /// Disabled storage and the unkeyed sentinel are no-ops.
    pub fn insert(&mut self, content_key: i64, bytes: Arc<[u8]>, rows: u32) {
        self.insert_bytes(content_key, EmbeddingBytes::Host(bytes), rows);
    }

    /// [`insert`](Self::insert) of an encode still copying to the host, which
    /// lookups hit at once; [`settle`](Self::settle) moves it to host bytes.
    pub fn insert_pinned(&mut self, content_key: i64, bytes: PinnedRows, rows: u32) {
        self.insert_bytes(content_key, EmbeddingBytes::Pinned(bytes), rows);
    }

    fn insert_bytes(&mut self, content_key: i64, bytes: EmbeddingBytes, rows: u32) {
        if self.max_bytes == 0 || content_key == 0 {
            return;
        }
        self.clock += 1;
        if let Some(e) = self.entries.get_mut(&content_key) {
            if e.ref_count == 0 {
                self.evictable.remove(&(e.last_used, content_key));
                self.evictable.insert((self.clock, content_key));
            }
            e.last_used = self.clock;
            return;
        }
        let entry_bytes = bytes.len();
        let ref_count = self.key_refs.get(&content_key).copied().unwrap_or(0);
        if entry_bytes > self.max_bytes && ref_count == 0 {
            return;
        }
        while self.total_bytes + entry_bytes > self.max_bytes {
            if !self.evict_lru() {
                break;
            }
        }
        if ref_count == 0 && self.total_bytes + entry_bytes > self.max_bytes {
            return;
        }
        if ref_count == 0 {
            self.evictable.insert((self.clock, content_key));
        }
        self.total_bytes += entry_bytes;
        if matches!(bytes, EmbeddingBytes::Pinned(_)) {
            self.pinned.insert(content_key);
        }
        self.entries.insert(
            content_key,
            Entry {
                embedding: CachedEmbedding { bytes, rows },
                ref_count,
                last_used: self.clock,
            },
        );
    }

    /// The resident entries whose bytes are still [`EmbeddingBytes::Pinned`],
    /// for the executor to [`settle`](Self::settle) once their copies are
    /// done.
    #[must_use]
    pub fn pinned(&self) -> Vec<(i64, PinnedRows)> {
        self.pinned
            .iter()
            .filter_map(|&key| match &self.entries.get(&key)?.embedding.bytes {
                EmbeddingBytes::Pinned(rows) => Some((key, rows.clone())),
                EmbeddingBytes::Host(_) => None,
            })
            .collect()
    }

    /// Replaces `content_key`'s pinned `rows` with their host `bytes`, if the
    /// entry still holds them.
    pub fn settle(&mut self, content_key: i64, rows: &PinnedRows, bytes: Arc<[u8]>) {
        assert_eq!(
            bytes.len(),
            rows.len(),
            "settled bytes must match their rows"
        );
        let Some(entry) = self.entries.get_mut(&content_key) else {
            return;
        };
        if let EmbeddingBytes::Pinned(resident) = &entry.embedding.bytes
            && resident.same(rows)
        {
            entry.embedding.bytes = EmbeddingBytes::Host(bytes);
            self.pinned.remove(&content_key);
        }
    }

    /// Registers `(request_id, content_key)`, pinning the key's entry (now,
    /// or at its later [`insert`](Self::insert)) against eviction for the
    /// remaining prefill. Idempotent per request. Key `0` is a no-op.
    pub fn acquire(&mut self, request_id: u64, content_key: i64) {
        if content_key == 0 {
            return;
        }
        let refs = self.request_refs.entry(request_id).or_default();
        if !refs.insert(content_key) {
            return; // already acquired for this request
        }
        self.pin_entry(content_key);
    }

    /// Releases acquired keys that no longer occur in the request's remaining
    /// prefill. Keys not yet acquired are not pinned by this operation.
    pub fn retain_request_keys(&mut self, request_id: u64, remaining: &HashSet<i64>) {
        let Some(mut keys) = self.request_refs.remove(&request_id) else {
            return;
        };
        keys.retain(|&key| {
            if remaining.contains(&key) {
                true
            } else {
                self.unpin_entry(key);
                false
            }
        });
        if !keys.is_empty() {
            self.request_refs.insert(request_id, keys);
        }
        self.drain_overshoot();
    }

    /// Releases every request ref. Dispatched batches keep their independent
    /// leases until execution finishes, including inserts after this release.
    pub fn release_request(&mut self, request_id: u64) {
        self.retain_request_keys(request_id, &HashSet::new());
    }

    fn pin_entry(&mut self, content_key: i64) {
        *self.key_refs.entry(content_key).or_default() += 1;
        if let Some(entry) = self.entries.get_mut(&content_key) {
            if entry.ref_count == 0 {
                self.evictable.remove(&(entry.last_used, content_key));
            }
            entry.ref_count += 1;
        }
    }

    fn unpin_entry(&mut self, content_key: i64) {
        let count = self
            .key_refs
            .get_mut(&content_key)
            .expect("released key is pinned");
        *count -= 1;
        if *count == 0 {
            self.key_refs.remove(&content_key);
        }
        let Some(entry) = self.entries.get_mut(&content_key) else {
            return;
        };
        entry.ref_count -= 1;
        if entry.ref_count == 0 {
            if entry.embedding.bytes.len() > self.max_bytes {
                self.total_bytes -= entry.embedding.bytes.len();
                self.entries.remove(&content_key);
                self.pinned.remove(&content_key);
            } else {
                self.evictable.insert((entry.last_used, content_key));
            }
        }
    }

    fn drain_overshoot(&mut self) {
        while self.total_bytes > self.max_bytes {
            if !self.evict_lru() {
                break;
            }
        }
    }

    /// Drops every resident entry and all per-request refs. Shutdown-time
    /// teardown: the embeddings can hold hundreds of MiB of host memory and
    /// the cache `Arc` is shared with the scheduler, so dropping one handle
    /// frees nothing — clearing does.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.evictable.clear();
        self.request_refs.clear();
        self.key_refs.clear();
        self.pinned.clear();
        self.generation += 1;
        self.total_bytes = 0;
    }

    /// Evicts the least-recently-used entry with `ref_count == 0` (the
    /// oldest tuple in the evictable set, O(log N)). Returns `false` when
    /// every resident entry is ref-held.
    fn evict_lru(&mut self) -> bool {
        match self.evictable.pop_first() {
            Some((_, key)) => {
                let entry = self
                    .entries
                    .remove(&key)
                    .expect("evictable set only holds resident keys");
                self.pinned.remove(&key);
                self.total_bytes -= entry.embedding.bytes.len();
                true
            }
            None => false,
        }
    }
}

/// Keeps a dispatched batch's embeddings alive independently of request state.
/// Shared by batch clones; the final owner releases the registered refs.
pub struct VisionCacheLease {
    cache: Arc<Mutex<VisionEmbeddingCache>>,
    keys: HashSet<i64>,
    generation: u64,
}

impl std::fmt::Debug for VisionCacheLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionCacheLease")
            .field("keys", &self.keys)
            .finish_non_exhaustive()
    }
}

impl Drop for VisionCacheLease {
    fn drop(&mut self) {
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.generation != self.generation {
            return;
        }
        for &key in &self.keys {
            cache.unpin_entry(key);
        }
        cache.drain_overshoot();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An 8-byte payload, the unit most tests budget in.
    fn embedding(tag: u8) -> Arc<[u8]> {
        embedding_sized(tag, 8)
    }

    fn embedding_sized(tag: u8, len: usize) -> Arc<[u8]> {
        Arc::from(vec![tag; len].into_boxed_slice())
    }

    fn insert_keys(cache: &mut VisionEmbeddingCache, keys: &[i64]) {
        for &k in keys {
            cache.insert(k, embedding(1), 4);
        }
    }

    /// A launch's output copying to the host: two 8-byte images.
    fn pinned_launch(rt: &mut crate::test_util::FakeBridge) -> Arc<Mutex<PinnedOutput>> {
        rt.set_tensor_meta(
            5,
            crate::test_util::FakeTensorMeta {
                dtype: crate::Dtype::Bfloat16,
                num_elements: 8,
                data: (0..16).collect(),
            },
        );
        PinnedOutput::copy(rt, &crate::TensorHandle::test_sentinel(5)).expect("a pad copy")
    }

    #[test]
    fn a_pinned_entry_hits_at_once_and_settles_to_its_host_bytes() {
        let mut rt = crate::test_util::FakeBridge::new()
            .with_execute_recording()
            .with_host_pad_copies();
        let launch = pinned_launch(&mut rt);
        let mut cache = VisionEmbeddingCache::new(16);
        cache.insert_pinned(1, PinnedRows::new(&launch, 0..8), 4);
        cache.insert_pinned(2, PinnedRows::new(&launch, 8..16), 4);
        assert!(matches!(
            cache.lookup(2).expect("a pinned entry hits").bytes,
            EmbeddingBytes::Pinned(_)
        ));
        assert_eq!(cache.total_bytes(), 16);
        rt.set_events_not_ready();
        let (key, rows) = cache.pinned().into_iter().find(|(k, _)| *k == 2).unwrap();
        assert!(rows.try_host(&mut rt).is_none(), "the copy is in flight");
        rt.set_events_ready();
        let bytes = rows.try_host(&mut rt).expect("the copy landed");
        cache.settle(key, &rows, bytes);
        assert_eq!(
            cache.lookup(2).unwrap().bytes.host().unwrap().as_ref(),
            &(8..16).collect::<Vec<u8>>()[..]
        );
        assert_eq!(cache.pinned().len(), 1);
        // Evicting the other leaves nothing pinned behind.
        cache.insert(3, embedding(3), 4);
        assert!(cache.lookup(1).is_none());
        assert!(cache.pinned().is_empty());
    }

    #[test]
    fn lookup_hits_after_insert_and_reports_rows() {
        let mut cache = VisionEmbeddingCache::new(32);
        cache.insert(7, embedding(9), 4);
        let hit = cache.lookup(7).expect("inserted key must hit");
        assert_eq!(hit.rows, 4);
        assert_eq!(hit.bytes.host().unwrap().as_ref(), &[9u8; 8]);
        assert!(cache.lookup(8).is_none(), "unknown key must miss");
        assert_eq!(cache.total_bytes(), 8);
    }

    #[test]
    fn zero_key_is_uncacheable_sentinel() {
        let mut cache = VisionEmbeddingCache::new(32);
        cache.insert(0, embedding(1), 4);
        cache.acquire(1, 0);
        assert!(cache.lookup(0).is_none());
        assert!(cache.is_empty());
        assert!(cache.ref_count(0).is_none());
    }

    #[test]
    fn disabled_cache_stores_nothing() {
        let mut cache = VisionEmbeddingCache::new(0);
        cache.insert(7, embedding(1), 4);
        assert!(cache.lookup(7).is_none());
        assert!(cache.is_empty());
    }

    #[test]
    fn insert_evicts_least_recently_used_unreferenced_entry() {
        let mut cache = VisionEmbeddingCache::new(16);
        insert_keys(&mut cache, &[1, 2]);
        // Touch 1 so 2 becomes the LRU victim.
        assert!(cache.lookup(1).is_some());
        cache.insert(3, embedding(3), 4);
        assert_eq!(cache.len(), 2);
        assert!(
            cache.lookup(1).is_some(),
            "recently-used entry must survive"
        );
        assert!(cache.lookup(2).is_none(), "LRU entry must be evicted");
        assert!(cache.lookup(3).is_some());
    }

    #[test]
    fn budget_counts_bytes_not_entries() {
        // Eight 8-byte entries fit a 64-byte budget with nothing evicted...
        let mut cache = VisionEmbeddingCache::new(64);
        insert_keys(&mut cache, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(cache.len(), 8);
        assert_eq!(cache.total_bytes(), 64);
        // ...and one 32-byte entry then displaces FOUR of them, oldest first.
        cache.insert(9, embedding_sized(9, 32), 4);
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.total_bytes(), 64);
        for evicted in [1, 2, 3, 4] {
            assert!(cache.lookup(evicted).is_none(), "key {evicted}");
        }
        for resident in [5, 6, 7, 8, 9] {
            assert!(cache.lookup(resident).is_some(), "key {resident}");
        }
    }

    #[test]
    fn multi_eviction_respects_recency_across_touches() {
        let mut cache = VisionEmbeddingCache::new(32);
        insert_keys(&mut cache, &[1, 2, 3, 4]);
        // Refresh 1 and 3: the two-entry eviction must take 2 and 4.
        assert!(cache.lookup(1).is_some());
        assert!(cache.lookup(3).is_some());
        cache.insert(5, embedding_sized(5, 16), 4);
        assert!(cache.lookup(2).is_none());
        assert!(cache.lookup(4).is_none());
        for resident in [1, 3, 5] {
            assert!(cache.lookup(resident).is_some(), "key {resident}");
        }
        assert_eq!(cache.total_bytes(), 32);
    }

    #[test]
    fn oversized_entry_survives_only_while_referenced() {
        let mut cache = VisionEmbeddingCache::new(16);
        insert_keys(&mut cache, &[1, 2]);
        cache.insert(3, embedding_sized(3, 17), 4);
        assert!(cache.lookup(3).is_none());
        cache.acquire(10, 3);
        cache.acquire(11, 3);
        cache.insert(3, embedding_sized(3, 17), 4);
        assert_eq!(cache.lookup(3).unwrap().bytes.len(), 17);
        assert_eq!(cache.total_bytes(), 17);
        cache.release_request(10);
        assert!(cache.lookup(3).is_some());
        cache.release_request(11);
        assert!(cache.lookup(3).is_none());
        assert!(cache.total_bytes() <= 16);
    }

    #[test]
    fn releasing_completed_key_preserves_later_occurrences_and_drains_budget() {
        let mut cache = VisionEmbeddingCache::new(8);
        cache.acquire(1, 7);
        cache.acquire(1, 8);
        cache.insert(7, embedding(7), 4);
        cache.insert(8, embedding(8), 4);
        cache.retain_request_keys(1, &HashSet::from([8, 9]));
        assert_eq!(cache.request_ref_count(1), 1);
        assert!(!cache.is_referenced(7));
        assert!(cache.is_referenced(8));
        assert!(
            !cache.is_referenced(9),
            "future keys are not acquired early"
        );
        assert!(cache.lookup(7).is_none());
        assert_eq!(cache.total_bytes(), 8);
    }

    #[test]
    fn dispatched_lease_protects_late_insert_after_request_release() {
        let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(8)));
        cache.lock().unwrap().acquire(1, 7);
        let lease = VisionEmbeddingCache::lease(Arc::clone(&cache), [7, 7, 0]);
        let clone = Arc::clone(&lease);
        cache.lock().unwrap().release_request(1);
        cache.lock().unwrap().insert(7, embedding_sized(7, 16), 8);
        assert_eq!(cache.lock().unwrap().ref_count(7), Some(1));
        drop(lease);
        assert!(cache.lock().unwrap().lookup(7).is_some());
        drop(clone);
        assert!(cache.lock().unwrap().lookup(7).is_none());
        assert!(!cache.lock().unwrap().is_referenced(7));
        assert_eq!(cache.lock().unwrap().total_bytes(), 0);
    }

    #[test]
    fn late_unreferenced_insert_never_creates_budget_overshoot() {
        let mut cache = VisionEmbeddingCache::new(8);
        cache.acquire(1, 7);
        cache.insert(7, embedding(7), 4);
        cache.acquire(2, 8);
        cache.release_request(2);
        cache.insert(8, embedding(8), 4);
        assert!(cache.lookup(8).is_none());
        assert_eq!(cache.total_bytes(), 8);
    }

    #[test]
    fn disabled_host_cache_still_tracks_batch_and_request_ownership() {
        let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(0)));
        assert!(!cache.lock().unwrap().enabled());
        cache.lock().unwrap().acquire(1, 7);
        let lease = VisionEmbeddingCache::lease(Arc::clone(&cache), [7]);
        cache.lock().unwrap().release_request(1);
        cache.lock().unwrap().insert(7, embedding_sized(7, 16), 8);
        assert!(cache.lock().unwrap().is_referenced(7));
        assert!(cache.lock().unwrap().is_empty());
        drop(lease);
        assert!(!cache.lock().unwrap().is_referenced(7));
    }

    #[test]
    fn stale_lease_after_clear_cannot_release_new_batch_refs() {
        let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(8)));
        let old = VisionEmbeddingCache::lease(Arc::clone(&cache), [7]);
        cache.lock().unwrap().clear();
        let new = VisionEmbeddingCache::lease(Arc::clone(&cache), [7]);
        cache.lock().unwrap().insert(7, embedding_sized(7, 16), 8);
        drop(old);
        assert_eq!(cache.lock().unwrap().ref_count(7), Some(1));
        drop(new);
        assert!(cache.lock().unwrap().is_empty());
    }

    #[test]
    fn ref_held_entries_are_never_evicted() {
        let mut cache = VisionEmbeddingCache::new(16);
        insert_keys(&mut cache, &[1, 2]);
        cache.acquire(10, 2);
        // 1 is more recent than 2, but 2 is ref-held: 1 must be the victim.
        assert!(cache.lookup(1).is_some());
        cache.insert(3, embedding(3), 4);
        assert!(cache.lookup(2).is_some(), "ref-held entry must survive");
        assert!(cache.lookup(1).is_none());
    }

    #[test]
    fn insert_stores_past_budget_when_all_entries_are_ref_held() {
        // The overshoot invariant: one request holding more embedding bytes
        // than max_bytes must never make insert fail or evict a held entry.
        let mut cache = VisionEmbeddingCache::new(16);
        for key in 1..=3_i64 {
            cache.acquire(10, key);
            cache.insert(key, embedding(1), 4);
        }
        assert_eq!(cache.len(), 3, "insert must store past the budget");
        assert_eq!(cache.total_bytes(), 24);
        for key in 1..=3_i64 {
            assert!(cache.lookup(key).is_some(), "key {key} must be resident");
        }
    }

    #[test]
    fn release_request_drains_overshoot() {
        let mut cache = VisionEmbeddingCache::new(16);
        for key in 1..=4_i64 {
            cache.acquire(10, key);
            cache.insert(key, embedding(1), 4);
        }
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.total_bytes(), 32);
        cache.release_request(10);
        assert_eq!(
            cache.total_bytes(),
            16,
            "release must drain the overshoot back under the budget"
        );
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn acquire_is_idempotent_per_request_and_counted_per_request() {
        let mut cache = VisionEmbeddingCache::new(32);
        cache.insert(7, embedding(1), 4);
        cache.acquire(1, 7);
        cache.acquire(1, 7); // second acquire from the same request: no-op
        cache.acquire(2, 7);
        assert_eq!(cache.ref_count(7), Some(2));
        cache.release_request(1);
        assert_eq!(cache.ref_count(7), Some(1));
        cache.release_request(2);
        assert_eq!(cache.ref_count(7), Some(0));
    }

    #[test]
    fn acquire_before_insert_pins_the_later_entry() {
        // Mach acquires at admission, before the encode; insert must seed the
        // new entry's ref_count from those already-registered refs.
        let mut cache = VisionEmbeddingCache::new(8);
        cache.acquire(1, 7);
        cache.acquire(2, 7);
        cache.insert(7, embedding(1), 4);
        assert_eq!(cache.ref_count(7), Some(2));
        // A competing insert must not evict the pinned entry.
        cache.insert(8, embedding(2), 4);
        assert!(cache.lookup(7).is_some());
        cache.release_request(1);
        cache.release_request(2);
        assert_eq!(cache.ref_count(7), Some(0));
        // Now unpinned: the overshoot key 8's insert created was drained by
        // the releases above, leaving one resident entry within budget.
        assert_eq!(cache.len(), 1);
    }

    /// A released (now-evictable) entry keeps the recency of its LAST use —
    /// release itself is not a touch, so an old pinned entry becomes the
    /// next victim once unpinned.
    #[test]
    fn release_restores_eviction_at_original_recency() {
        let mut cache = VisionEmbeddingCache::new(16);
        cache.acquire(10, 1);
        insert_keys(&mut cache, &[1, 2]);
        cache.release_request(10); // key 1 is older than key 2
        cache.insert(3, embedding(3), 4);
        assert!(cache.lookup(1).is_none(), "unpinned LRU entry is evicted");
        assert!(cache.lookup(2).is_some());
        assert!(cache.lookup(3).is_some());
    }

    #[test]
    fn clear_drops_entries_and_request_refs() {
        let mut cache = VisionEmbeddingCache::new(32);
        cache.acquire(1, 7);
        cache.insert(7, embedding(1), 4);
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.total_bytes(), 0);
        assert_eq!(cache.request_ref_count(1), 0);
        assert!(cache.lookup(7).is_none());
    }

    #[test]
    fn release_of_unknown_request_is_noop() {
        let mut cache = VisionEmbeddingCache::new(16);
        insert_keys(&mut cache, &[1]);
        cache.release_request(99);
        assert_eq!(cache.len(), 1);
    }
}
