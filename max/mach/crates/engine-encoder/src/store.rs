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
//! Encoded embeddings keyed by `content_key`, pinned per request.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use embedding_pull::{EmbeddingLookup, Lookup, Meta};
use tokio::sync::{Notify, watch};

struct Entry {
    pins: HashSet<String>,
    generation: Arc<()>,
    started: bool,
    touched: Instant,
    last_used: Instant,
    bytes: usize,
    state: watch::Sender<Option<Lookup>>,
    /// Why the entry's image was rejected, its typed code and reason, set
    /// before it is `Failed`. Per entry, so a subscriber keeps the reason
    /// after a retry replaces it.
    rejected: Arc<OnceLock<(&'static str, String)>>,
}

pub struct Store {
    entries: Mutex<HashMap<i64, Entry>>,
    /// Request ids already released, so an ensure still admitting when its
    /// release lands cannot pin under the dead id. Kept for `pin_ttl`.
    released: Mutex<HashMap<String, Instant>>,
    budget: usize,
    ttl: Duration,
    pin_ttl: Duration,
    /// Tickets of the reservations waiting for room, oldest first. Only the
    /// front one may reserve, so a large request is never starved by small
    /// ones behind it.
    waiters: Mutex<VecDeque<u64>>,
    next_ticket: AtomicU64,
    /// Woken whenever room may have freed or the front waiter changed.
    room: Notify,
    /// Registered memory finished rows are copied into, so engines can READ
    /// them; rows that do not fit stay on the heap and go over TCP.
    #[cfg(feature = "rdma")]
    arena: Option<Arc<embedding_pull::rdma::Arena>>,
    /// Registered GPU memory finished rows are copied into straight from the
    /// tower's output, so engines READ them GPU to GPU.
    #[cfg(feature = "rdma")]
    device: Option<(
        Arc<embedding_pull::rdma::Arena>,
        Arc<embedding_pull::rdma::DeviceMemory>,
    )>,
}

/// What [`Store::usage`] reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreUsage {
    pub entries: usize,
    pub bytes: usize,
    pub budget: usize,
}

/// Why an image was not admitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmitError {
    /// The request was released before this item was admitted.
    Released,
    /// Pinned entries fill the byte budget.
    Full,
    /// One embedding is larger than the whole budget.
    TooLarge,
    /// The encode queue refused the job.
    Queue(String),
    /// A reservation's deadline passed while it waited for room.
    Timeout,
}

/// What [`Store::reserve_all`] took: every key is pinned for the request.
#[derive(Debug, Default)]
pub struct Reservation {
    /// Keys this reservation inserted, pending, with the generation their
    /// encode must finish under.
    pub new: Vec<(i64, Arc<()>)>,
    /// Keys already stored or encoding, now pinned too.
    pub hits: Vec<i64>,
    /// A subscription to each reserved key's outcome, taken under the same
    /// lock as the pin, so a retry that replaces the entry cannot hide it.
    pub settling: HashMap<i64, Settling>,
}

impl core::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            AdmitError::Released => f.write_str("request already released"),
            AdmitError::Full => f.write_str("store full"),
            AdmitError::TooLarge => f.write_str("embedding exceeds store budget"),
            AdmitError::Queue(reason) => f.write_str(reason),
            AdmitError::Timeout => f.write_str("timed out waiting for store room"),
        }
    }
}

impl Store {
    #[must_use]
    pub fn new(budget: usize, ttl: Duration, pin_ttl: Duration) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            released: Mutex::new(HashMap::new()),
            budget,
            ttl,
            pin_ttl,
            waiters: Mutex::new(VecDeque::new()),
            next_ticket: AtomicU64::new(0),
            room: Notify::new(),
            #[cfg(feature = "rdma")]
            arena: None,
            #[cfg(feature = "rdma")]
            device: None,
        }
    }

    /// Entries held and the bytes they reserve, against the byte budget.
    #[must_use]
    pub fn usage(&self) -> StoreUsage {
        let entries = self.lock();
        StoreUsage {
            entries: entries.len(),
            bytes: entries.values().map(|e| e.bytes).sum(),
            budget: self.budget,
        }
    }

    /// Reservations waiting for room.
    #[must_use]
    pub fn waiters(&self) -> usize {
        self.lock_waiters().len()
    }

    fn lock_waiters(&self) -> MutexGuard<'_, VecDeque<u64>> {
        self.waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Entries some request still pins, after expiring stale ones.
    #[must_use]
    pub fn pinned(&self) -> usize {
        let mut entries = self.lock();
        self.expire(&mut entries, Instant::now());
        entries.values().filter(|e| !e.pins.is_empty()).count()
    }

    /// Keeps finished rows in `arena`, GPU memory over `memory`, where they
    /// fit and the tower's output is on the GPU.
    #[cfg(feature = "rdma")]
    #[must_use]
    pub fn with_device_arena(
        mut self,
        arena: Arc<embedding_pull::rdma::Arena>,
        memory: Arc<embedding_pull::rdma::DeviceMemory>,
    ) -> Self {
        self.device = Some((arena, memory));
        self
    }

    /// Keeps finished rows in `arena` where they fit.
    #[cfg(feature = "rdma")]
    #[must_use]
    pub fn with_arena(mut self, arena: Arc<embedding_pull::rdma::Arena>) -> Self {
        self.arena = Some(arena);
        self
    }

    #[cfg_attr(not(feature = "rdma"), allow(clippy::unused_self))]
    fn ready(&self, meta: Meta, bytes: Arc<[u8]>, device_src: Option<u64>) -> Lookup {
        #[cfg(feature = "rdma")]
        if let (Some((arena, memory)), Some(src)) = (&self.device, device_src)
            && let Some(span) = arena.alloc(bytes.len())
        {
            // SAFETY: `src` is the tower's finished output of `bytes.len()`
            // bytes, which the caller keeps alive and unwritten until this
            // returns; `span` is a fresh reservation nothing else touches.
            let copied = unsafe { memory.copy_device_to_device(span.addr(), src, bytes.len()) };
            match copied {
                Ok(()) => return Lookup::Device(meta, Arc::new(span), bytes),
                Err(error) => tracing::warn!(%error, "device copy failed; serving host rows"),
            }
        }
        #[cfg(not(feature = "rdma"))]
        let _ = device_src;
        #[cfg(feature = "rdma")]
        if let Some(span) = self.arena.as_ref().and_then(|a| a.copy_in(&bytes)) {
            return Lookup::Registered(meta, Arc::new(span));
        }
        Lookup::Ready(meta, bytes)
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<i64, Entry>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn expire(&self, entries: &mut HashMap<i64, Entry>, now: Instant) {
        entries.retain(|_, e| {
            let age = now.duration_since(e.touched);
            age < self.ttl || (!e.pins.is_empty() && age < self.pin_ttl)
        });
    }

    /// Callers hold the entries lock: `release` tombstones before it unpins,
    /// so a check under that lock either sees the tombstone or runs before
    /// the unpin that will clear its pin.
    fn is_released(&self, request: &str) -> bool {
        self.released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(request)
            .is_some_and(|at| at.elapsed() < self.pin_ttl)
    }

    /// Pins `key` for `request` if it is already stored or encoding, so a
    /// repeated image skips preprocessing entirely. A failed entry does not
    /// count: the caller re-encodes it.
    pub fn pin_if_present(&self, request: &str, key: i64) -> Result<bool, AdmitError> {
        let mut entries = self.lock();
        if self.is_released(request) {
            return Err(AdmitError::Released);
        }
        let now = Instant::now();
        self.expire(&mut entries, now);
        match entries.get_mut(&key) {
            Some(entry) if !matches!(*entry.state.borrow(), Some(Lookup::Failed)) => {
                entry.pins.insert(request.to_owned());
                entry.touched = now;
                entry.last_used = now;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Pins every one of `keys` still stored or encoding for `request`, under
    /// one lock, and subscribes to each outcome, so none can settle or be
    /// replaced unseen while the caller waits on another. A key whose entry
    /// was rejected is subscribed without a pin, to answer its reason; a key
    /// with no entry, or one failed for the encoder's fault, has none.
    pub fn pin_all_settling(
        &self,
        request: &str,
        keys: &[i64],
    ) -> Result<HashMap<i64, Settling>, AdmitError> {
        let mut entries = self.lock();
        if self.is_released(request) {
            return Err(AdmitError::Released);
        }
        let now = Instant::now();
        self.expire(&mut entries, now);
        let mut settling = HashMap::with_capacity(keys.len());
        for &key in keys {
            let Some(entry) = entries.get_mut(&key) else {
                continue;
            };
            if matches!(*entry.state.borrow(), Some(Lookup::Failed)) {
                if entry.rejected.get().is_some() {
                    settling.insert(key, entry.settling());
                }
                continue;
            }
            entry.pins.insert(request.to_owned());
            entry.touched = now;
            entry.last_used = now;
            settling.insert(key, entry.settling());
        }
        Ok(settling)
    }

    /// Runs queue admission under the store lock so duplicate keys enqueue
    /// once. Returns whether this call enqueued a new encode.
    pub fn admit(
        &self,
        request: &str,
        key: i64,
        bytes: usize,
        enqueue: impl FnOnce(Arc<()>) -> Result<(), String>,
    ) -> Result<bool, AdmitError> {
        let mut entries = self.lock();
        if self.is_released(request) {
            return Err(AdmitError::Released);
        }
        let now = Instant::now();
        self.expire(&mut entries, now);
        if let Some(entry) = entries.get_mut(&key) {
            if !matches!(*entry.state.borrow(), Some(Lookup::Failed)) {
                entry.pins.insert(request.to_owned());
                entry.touched = now;
                entry.last_used = now;
                return Ok(false);
            }
            // A failed encode is retried rather than refused until it expires.
            entries.remove(&key);
        }
        if bytes > self.budget {
            return Err(AdmitError::TooLarge);
        }
        while entries.values().map(|e| e.bytes).sum::<usize>() > self.budget - bytes {
            let oldest = entries
                .iter()
                .filter(|(_, e)| e.pins.is_empty())
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&k, _)| k);
            let Some(oldest) = oldest else {
                return Err(AdmitError::Full);
            };
            entries.remove(&oldest);
        }
        let generation = Arc::new(());
        enqueue(Arc::clone(&generation)).map_err(AdmitError::Queue)?;
        let (state, _) = watch::channel(None);
        entries.insert(
            key,
            Entry {
                generation,
                pins: HashSet::from([request.to_owned()]),
                touched: now,
                last_used: now,
                bytes,
                state,
                rejected: Arc::default(),
                started: false,
            },
        );
        Ok(true)
    }

    pub fn finish(&self, key: i64, generation: &Arc<()>, meta: Meta, bytes: Option<Arc<[u8]>>) {
        self.finish_with_device(key, generation, meta, bytes, None);
    }

    /// As [`finish`](Self::finish), with the same rows at device address
    /// `device_src`, valid until this returns.
    pub fn finish_with_device(
        &self,
        key: i64,
        generation: &Arc<()>,
        meta: Meta,
        bytes: Option<Arc<[u8]>>,
        device_src: Option<u64>,
    ) {
        let expected = self
            .lock()
            .get(&key)
            .filter(|entry| Arc::ptr_eq(&entry.generation, generation))
            .map(|entry| entry.bytes);
        let Some(expected) = expected else { return };
        // Copied into the arena outside the entries lock: a large image takes
        // a few milliseconds.
        let result = bytes
            .filter(|b| b.len() == expected && meta.byte_len() == Some(b.len() as u64))
            .map_or(Lookup::Failed, |b| self.ready(meta, b, device_src));
        if let Some(entry) = self.lock().get_mut(&key)
            && Arc::ptr_eq(&entry.generation, generation)
        {
            entry.state.send_replace(Some(result));
        }
    }

    /// Whether the tower should skip `key`'s encode of `generation`: true
    /// when every request that wanted it has given up and released it, or
    /// when the entry it would fill is gone or replaced, so its rows would be
    /// dropped. An unwanted pending entry is failed and removed, and a later
    /// request encodes the image again. Otherwise marks the encode started;
    /// the caller must charge its active work before this handoff.
    pub fn abandon(&self, key: i64, generation: &Arc<()>) -> bool {
        let mut entries = self.lock();
        let Some(entry) = entries
            .get_mut(&key)
            .filter(|entry| Arc::ptr_eq(&entry.generation, generation))
        else {
            return true;
        };
        if !entry.pins.is_empty() || entry.state.borrow().is_some() {
            entry.started = true;
            return false;
        }
        entry.state.send_replace(Some(Lookup::Failed));
        entries.remove(&key);
        drop(entries);
        self.room.notify_waiters();
        true
    }

    /// Counts encodes still wanted and not yet started, excluding this admission.
    pub(crate) fn queued(&self, excluding: &[(i64, Arc<()>)]) -> usize {
        let excluded: HashMap<_, _> = excluding
            .iter()
            .map(|(key, generation)| (*key, generation))
            .collect();
        let mut entries = self.lock();
        self.expire(&mut entries, Instant::now());
        entries
            .iter()
            .filter(|(key, entry)| {
                !entry.started
                    && !entry.pins.is_empty()
                    && entry.state.borrow().is_none()
                    && excluded
                        .get(key)
                        .is_none_or(|generation| !Arc::ptr_eq(generation, &entry.generation))
            })
            .count()
    }

    /// Takes back `reservation` for `request`, which will not encode it: its
    /// new entries are removed and its hits unpinned. Only when every new
    /// entry is still pending and pinned by `request` alone; otherwise
    /// another request now waits on one of them, nothing is taken back, and
    /// `false` says the reservation must be encoded as made.
    pub fn unreserve(&self, request: &str, reservation: &Reservation) -> bool {
        let mut entries = self.lock();
        let sole = reservation.new.iter().all(|(key, generation)| {
            entries.get(key).is_some_and(|entry| {
                Arc::ptr_eq(&entry.generation, generation)
                    && entry.state.borrow().is_none()
                    && entry.pins.len() == 1
                    && entry.pins.contains(request)
            })
        });
        if !sole {
            return false;
        }
        for (key, _) in &reservation.new {
            entries.remove(key);
        }
        for key in &reservation.hits {
            if let Some(entry) = entries.get_mut(key) {
                entry.pins.remove(request);
            }
        }
        drop(entries);
        self.room.notify_waiters();
        true
    }

    /// Fails `key`'s entry of `generation` for its image's own fault, so its
    /// waiters answer `rejected` with `code` and `reason` rather than `failed`.
    pub fn reject(&self, key: i64, generation: &Arc<()>, code: &'static str, reason: String) {
        if let Some(entry) = self.lock().get_mut(&key)
            && Arc::ptr_eq(&entry.generation, generation)
        {
            let _ = entry.rejected.set((code, reason));
            entry.state.send_replace(Some(Lookup::Failed));
        }
    }

    /// Subscribes to `key`'s outcome, `None` when the store holds no entry.
    /// Taken at once, so a later retry that replaces the entry cannot change
    /// what the subscriber is told.
    pub fn settling(&self, key: i64) -> Option<Settling> {
        let mut entries = self.lock();
        self.expire(&mut entries, Instant::now());
        let entry = entries.get_mut(&key)?;
        entry.last_used = Instant::now();
        Some(entry.settling())
    }

    /// Whether the store holds `key`, stored or encoding, as a reservation
    /// would find it: an expired or failed entry does not count, since a
    /// reservation encodes it again.
    #[must_use]
    pub fn contains(&self, key: i64) -> bool {
        let mut entries = self.lock();
        self.expire(&mut entries, Instant::now());
        entries
            .get(&key)
            .is_some_and(|entry| !matches!(*entry.state.borrow(), Some(Lookup::Failed)))
    }

    /// The requests pinning `key` now.
    #[must_use]
    pub fn pins(&self, key: i64) -> usize {
        self.lock().get(&key).map_or(0, |entry| entry.pins.len())
    }

    pub fn reap(&self) {
        self.expire(&mut self.lock(), Instant::now());
        self.released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, at| at.elapsed() < self.pin_ttl);
        self.room.notify_waiters();
    }

    pub fn release(&self, request: &str) {
        self.released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(request.to_owned(), Instant::now());
        let mut entries = self.lock();
        for entry in entries.values_mut() {
            if entry.pins.remove(request) {
                entry.touched = Instant::now();
            }
        }
        self.expire(&mut entries, Instant::now());
        drop(entries);
        self.room.notify_waiters();
    }

    /// The new bytes of a request, or `TooLarge` when its hits, which it pins
    /// and so can never be evicted for it, and its new rows together exceed
    /// `budget`: such a request would wait at the front of the line forever.
    fn check_footprint(
        entries: &HashMap<i64, Entry>,
        hits: &[i64],
        new: &[(i64, usize)],
        budget: usize,
    ) -> Result<usize, AdmitError> {
        let new_bytes = new.iter().map(|&(_, b)| b).sum::<usize>();
        let hit_bytes = hits
            .iter()
            .filter_map(|k| entries.get(k))
            .map(|e| e.bytes)
            .sum::<usize>();
        if new_bytes.saturating_add(hit_bytes) > budget {
            Err(AdmitError::TooLarge)
        } else {
            Ok(new_bytes)
        }
    }

    /// `items` deduplicated into keys held (and not failed) and keys to
    /// encode, with their sizes.
    fn split(
        entries: &HashMap<i64, Entry>,
        items: &[(i64, usize)],
    ) -> (Vec<i64>, Vec<(i64, usize)>) {
        let mut seen = HashSet::new();
        let (mut hits, mut new) = (Vec::new(), Vec::new());
        for &(key, bytes) in items {
            if !seen.insert(key) {
                continue;
            }
            match entries.get(&key) {
                Some(e) if !matches!(*e.state.borrow(), Some(Lookup::Failed)) => hits.push(key),
                _ => new.push((key, bytes)),
            }
        }
        (hits, new)
    }

    /// Pins every key of `items` for `request`, inserting the missing ones
    /// pending, or changes nothing. Room is made by evicting unpinned entries
    /// outside the request, and only once it is known to suffice.
    ///
    /// With `hits_only`, a request that would insert anything changes nothing
    /// and gets `Full`, so it can take its place in the line.
    fn try_reserve_all(
        &self,
        request: &str,
        items: &[(i64, usize)],
        hits_only: bool,
    ) -> Result<Reservation, AdmitError> {
        let mut entries = self.lock();
        if self.is_released(request) {
            return Err(AdmitError::Released);
        }
        let now = Instant::now();
        self.expire(&mut entries, now);
        let (hits, new) = Self::split(&entries, items);
        let new_bytes = Self::check_footprint(&entries, &hits, &new, self.budget)?;
        if hits_only && !new.is_empty() {
            return Err(AdmitError::Full);
        }
        let held = entries
            .iter()
            .filter(|(k, _)| !new.iter().any(|(n, _)| n == *k))
            .map(|(_, e)| e.bytes)
            .sum::<usize>();
        let mut evictable: Vec<(i64, Instant, usize)> = entries
            .iter()
            .filter(|(k, e)| e.pins.is_empty() && !hits.contains(k))
            .filter(|(k, _)| !new.iter().any(|(n, _)| n == *k))
            .map(|(&k, e)| (k, e.last_used, e.bytes))
            .collect();
        let freeable = evictable.iter().map(|&(_, _, b)| b).sum::<usize>();
        if held - freeable + new_bytes > self.budget {
            return Err(AdmitError::Full);
        }
        evictable.sort_by_key(|&(_, used, _)| used);
        let mut used = held;
        for (key, _, bytes) in evictable {
            if used + new_bytes <= self.budget {
                break;
            }
            entries.remove(&key);
            used -= bytes;
        }
        let mut settling = HashMap::with_capacity(hits.len() + new.len());
        for key in &hits {
            if let Some(entry) = entries.get_mut(key) {
                entry.pins.insert(request.to_owned());
                entry.touched = now;
                entry.last_used = now;
                settling.insert(*key, entry.settling());
            }
        }
        let mut reservation = Reservation {
            hits,
            new: Vec::with_capacity(new.len()),
            settling,
        };
        for (key, bytes) in new {
            let generation = Arc::new(());
            let (state, _) = watch::channel(None);
            // Replaces a failed entry, whose encode is retried.
            let entry = Entry {
                generation: Arc::clone(&generation),
                pins: HashSet::from([request.to_owned()]),
                touched: now,
                last_used: now,
                bytes,
                state,
                rejected: Arc::default(),
                started: false,
            };
            reservation.settling.insert(key, entry.settling());
            entries.insert(key, entry);
            reservation.new.push((key, generation));
        }
        Ok(reservation)
    }

    /// Reserves room for all of `items` at once, waiting in arrival order
    /// until it fits or `deadline` passes. A waiting request pins nothing, so
    /// two requests can never each hold part of what the other needs.
    /// A request whose images are all stored or encoding takes no room, so
    /// it pins them at once rather than waiting behind requests that do.
    ///
    /// # Errors
    ///
    /// `TooLarge` at once when the request can never fit, `Released` when its
    /// release lands first, and `Timeout` at the deadline.
    pub async fn reserve_all(
        &self,
        request: &str,
        items: &[(i64, usize)],
        deadline: tokio::time::Instant,
    ) -> Result<Reservation, AdmitError> {
        match self.try_reserve_all(request, items, true) {
            Err(AdmitError::Full) => {}
            done => return done,
        }
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        self.lock_waiters().push_back(ticket);
        let _queued = Queued {
            store: self,
            ticket,
        };
        loop {
            let notified = self.room.notified();
            tokio::pin!(notified);
            // Registered before the check, so a release between the check and
            // the await still wakes this waiter.
            notified.as_mut().enable();
            if self.lock_waiters().front() == Some(&ticket) {
                match self.try_reserve_all(request, items, false) {
                    Err(AdmitError::Full) => {}
                    reserved => return reserved,
                }
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return Err(AdmitError::Timeout);
            }
        }
    }
}

/// A place in [`Store::reserve_all`]'s line, given up however the wait ends,
/// cancellation included, so the next waiter becomes the front.
struct Queued<'a> {
    store: &'a Store,
    ticket: u64,
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        self.store.lock_waiters().retain(|&t| t != self.ticket);
        self.store.room.notify_waiters();
    }
}

impl Entry {
    fn settling(&self) -> Settling {
        Settling {
            receiver: self.state.subscribe(),
            rejected: Arc::clone(&self.rejected),
        }
    }
}

/// One subscriber's view of an entry's outcome, from [`Store::settling`].
#[derive(Debug)]
pub struct Settling {
    receiver: watch::Receiver<Option<Lookup>>,
    rejected: Arc<OnceLock<(&'static str, String)>>,
}

impl Settling {
    /// The entry's outcome, with the code and reason when [`Store::reject`]
    /// failed it.
    pub async fn settled(mut self) -> (Lookup, Option<(&'static str, String)>) {
        loop {
            if let Some(result) = self.receiver.borrow_and_update().clone() {
                let reason = matches!(result, Lookup::Failed)
                    .then(|| self.rejected.get().cloned())
                    .flatten();
                return (result, reason);
            }
            if self.receiver.changed().await.is_err() {
                return (Lookup::Unknown, None);
            }
        }
    }
}

impl EmbeddingLookup for Store {
    fn wait_ready(&self, key: i64) -> Pin<Box<dyn Future<Output = Lookup> + Send + '_>> {
        let settling = self.settling(key);
        Box::pin(async move {
            match settling {
                Some(settling) => settling.settled().await.0,
                None => Lookup::Unknown,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use embedding_pull::DTYPE_BF16;

    use super::*;

    const META: Meta = Meta {
        dtype: DTYPE_BF16,
        rows: 1,
        hidden: 2,
        compat: [0; 32],
    };

    fn insert(store: &Store, request: &str, key: i64) {
        let mut generation = None;
        assert!(
            store
                .admit(request, key, 4, |g| {
                    generation = Some(g);
                    Ok(())
                })
                .unwrap()
        );
        store.finish(
            key,
            &generation.unwrap(),
            META,
            Some(Arc::from([1, 2, 3, 4])),
        );
    }

    #[tokio::test]
    async fn dedup_pins_and_release_protect_entries() {
        let store = Store::new(4, Duration::from_mins(1), Duration::from_mins(10));
        insert(&store, "a", 1);
        assert!(
            !store
                .admit("b", 1, 4, |_| panic!("duplicate encode"))
                .unwrap()
        );
        store.release("a");
        store.release("a");
        store.release("unknown");
        assert_eq!(store.admit("c", 2, 4, |_| Ok(())), Err(AdmitError::Full));
        assert!(matches!(store.wait_ready(1).await, Lookup::Ready(..)));
        store.release("b");
        insert(&store, "c", 2);
        assert!(matches!(store.wait_ready(1).await, Lookup::Unknown));
    }

    #[test]
    fn a_release_racing_admission_never_leaves_a_pin_behind() {
        let store = Arc::new(Store::new(
            1 << 20,
            Duration::from_mins(1),
            Duration::from_mins(10),
        ));
        for round in 0..4_000_i64 {
            let request = format!("r{round}");
            let barrier = Arc::new(std::sync::Barrier::new(3));
            let admitting = {
                let (store, barrier, request) =
                    (Arc::clone(&store), Arc::clone(&barrier), request.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    let _ = store.admit(&request, round, 4, |_| Ok(()));
                })
            };
            let releasing = {
                let (store, barrier, request) =
                    (Arc::clone(&store), Arc::clone(&barrier), request.clone());
                std::thread::spawn(move || {
                    barrier.wait();
                    store.release(&request);
                })
            };
            barrier.wait();
            store.reap();
            admitting.join().unwrap();
            releasing.join().unwrap();
            let entries = store.lock();
            assert!(
                entries.values().all(|e| !e.pins.contains(&request)),
                "round {round} left a pin under a released id"
            );
        }
    }

    #[test]
    fn only_a_pending_entry_no_request_pins_is_abandoned() {
        let store = Store::new(8, Duration::from_mins(1), Duration::from_mins(10));
        let mut generation = None;
        store
            .admit("a", 1, 4, |g| {
                generation = Some(g);
                Ok(())
            })
            .unwrap();
        let generation = generation.unwrap();
        assert!(!store.abandon(1, &generation), "pinned");
        store.release("a");
        assert!(
            store.abandon(1, &Arc::new(())),
            "another generation's rows would be dropped"
        );
        assert!(store.contains(1), "and its entry is left alone");
        assert!(store.abandon(1, &generation));
        assert!(!store.contains(1), "removed, so encoded again");
        assert!(store.abandon(1, &generation), "gone");
        insert(&store, "b", 2);
        store.release("b");
        let stored = store.lock().get(&2).unwrap().generation.clone();
        assert!(!store.abandon(2, &stored), "already ready");
    }

    /// A reservation is taken back only while no other request waits on
    /// its new entries: its new entries go, and its hits are unpinned.
    #[tokio::test]
    async fn a_reservation_is_taken_back_only_while_its_own() {
        let store = Store::new(64, Duration::from_mins(1), Duration::from_mins(10));
        insert(&store, "cached", 1);
        store.release("cached");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        let mine = store
            .reserve_all("mine", &[(1, 4), (2, 4)], deadline)
            .await
            .unwrap();
        assert!(store.unreserve("mine", &mine));
        assert!(!store.contains(2), "its new entry is gone");
        assert!(store.contains(1), "the hit stays");
        assert_eq!(store.pins(1), 0, "unpinned");

        let shared = store
            .reserve_all("shared", &[(3, 4)], deadline)
            .await
            .unwrap();
        assert!(store.pin_if_present("other", 3).unwrap());
        assert!(!store.unreserve("shared", &shared), "another waits on it");
        assert_eq!(store.pins(3), 2, "nothing taken back");
    }

    #[test]
    fn only_a_live_entry_that_has_not_failed_is_contained() {
        let store = Store::new(8, Duration::from_secs(10), Duration::from_mins(10));
        let mut generation = None;
        store
            .admit("a", 1, 4, |g| {
                generation = Some(g);
                Ok(())
            })
            .unwrap();
        assert!(store.contains(1), "encoding");
        store.finish(1, &generation.unwrap(), META, None);
        assert!(!store.contains(1), "failed: a reservation encodes it again");
        insert(&store, "b", 2);
        assert!(store.contains(2), "stored");
        store.release("b");
        let long_ago = Instant::now().checked_sub(Duration::from_secs(11)).unwrap();
        for entry in store.lock().values_mut() {
            entry.touched = long_ago;
        }
        assert!(!store.contains(2), "expired");
    }

    #[tokio::test]
    async fn ttl_expires_only_unpinned_entries() {
        let store = Store::new(8, Duration::from_secs(10), Duration::from_mins(10));
        insert(&store, "a", 1);
        insert(&store, "b", 2);
        store.release("a");
        let now = Instant::now();
        for entry in store.lock().values_mut() {
            entry.touched = now.checked_sub(Duration::from_secs(11)).unwrap();
        }
        store.reap();
        assert!(matches!(store.wait_ready(1).await, Lookup::Unknown));
        assert!(matches!(store.wait_ready(2).await, Lookup::Ready(..)));
        store.release("b");
        assert!(matches!(store.wait_ready(2).await, Lookup::Ready(..)));
    }

    #[tokio::test]
    async fn eviction_uses_pull_recency() {
        let store = Store::new(8, Duration::from_mins(1), Duration::from_mins(10));
        insert(&store, "a", 1);
        insert(&store, "b", 2);
        store.release("a");
        store.release("b");
        store.lock().get_mut(&1).unwrap().last_used =
            Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
        store.wait_ready(1).await;
        insert(&store, "c", 3);
        assert!(matches!(store.wait_ready(1).await, Lookup::Ready(..)));
        assert!(matches!(store.wait_ready(2).await, Lookup::Unknown));
    }

    #[tokio::test]
    async fn pending_waiters_wake_on_failure_and_stale_jobs_cannot_replace_entries() {
        let store = Store::new(4, Duration::from_mins(1), Duration::from_mins(10));
        let mut generation = None;
        store
            .admit("a", 1, 4, |g| {
                generation = Some(g);
                Ok(())
            })
            .unwrap();
        let generation = generation.unwrap();
        let waiting = store.wait_ready(1);
        tokio::pin!(waiting);
        assert!(
            tokio::time::timeout(Duration::from_millis(1), &mut waiting)
                .await
                .is_err()
        );
        store.finish(1, &generation, META, None);
        assert!(matches!(waiting.await, Lookup::Failed));
        // A failed encode is retried by the next ensure, not refused.
        insert(&store, "c", 1);
        store.finish(1, &generation, META, None);
        assert!(matches!(store.wait_ready(1).await, Lookup::Ready(..)));
    }

    #[test]
    fn failed_queue_admission_leaves_no_pending_entry() {
        let store = Store::new(4, Duration::from_mins(1), Duration::from_mins(10));
        assert!(store.admit("a", 1, 4, |_| Err("full".into())).is_err());
        assert!(store.lock().is_empty());
        assert_eq!(
            store.admit("a", 1, 5, |_| panic!("too large")),
            Err(AdmitError::TooLarge)
        );
    }

    #[test]
    fn concurrent_admission_enqueues_once() {
        let store = Store::new(4, Duration::from_mins(1), Duration::from_mins(10));
        let calls = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    store
                        .admit("a", 1, 4, |_| {
                            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            Ok(())
                        })
                        .unwrap();
                });
            }
        });
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_pin_that_is_never_released_still_expires() {
        let store = Store::new(8, Duration::ZERO, Duration::from_mins(10));
        insert(&store, "leaked", 1);
        assert!(matches!(store.wait_ready(1).await, Lookup::Ready(..)));
        store.lock().get_mut(&1).unwrap().touched =
            Instant::now().checked_sub(Duration::from_mins(11)).unwrap();
        store.reap();
        assert!(matches!(store.wait_ready(1).await, Lookup::Unknown));
    }

    #[tokio::test]
    async fn a_request_whose_hits_and_new_rows_overflow_the_store_is_too_large_at_once() {
        let store = Store::new(8, Duration::from_mins(1), Duration::from_mins(10));
        insert(&store, "a", 1);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        assert_eq!(
            store
                .reserve_all("b", &[(1, 4), (2, 8)], deadline)
                .await
                .unwrap_err(),
            AdmitError::TooLarge
        );
        assert_eq!(store.waiters(), 0);
    }

    #[tokio::test]
    async fn a_request_of_stored_images_does_not_wait_behind_the_line() {
        let store = Arc::new(Store::new(
            8,
            Duration::from_mins(1),
            Duration::from_mins(10),
        ));
        insert(&store, "a", 1);
        insert(&store, "b", 2);
        let far = tokio::time::Instant::now() + Duration::from_secs(5);
        let blocked = {
            let store = Arc::clone(&store);
            tokio::spawn(async move { store.reserve_all("c", &[(3, 8)], far).await })
        };
        while store.waiters() == 0 {
            tokio::task::yield_now().await;
        }
        let soon = tokio::time::Instant::now() + Duration::from_millis(50);
        let reserved = store
            .reserve_all("d", &[(1, 4), (1, 4)], soon)
            .await
            .unwrap();
        assert_eq!(reserved.hits, vec![1]);
        assert!(reserved.new.is_empty());
        assert_eq!(
            store.waiters(),
            1,
            "the room-taking request keeps its place"
        );
        store.release("a");
        store.release("b");
        store.release("d");
        assert_eq!(blocked.await.unwrap().unwrap().new.len(), 1);
    }

    #[tokio::test]
    async fn a_released_request_cannot_pin_afterwards() {
        let store = Store::new(8, Duration::from_mins(1), Duration::from_mins(10));
        insert(&store, "a", 1);
        store.release("late");
        assert_eq!(store.pin_if_present("late", 1), Err(AdmitError::Released));
        assert_eq!(
            store.admit("late", 2, 4, |_| panic!("no encode for a released request")),
            Err(AdmitError::Released)
        );
        assert_eq!(store.pin_if_present("b", 1), Ok(true));
        assert_eq!(store.pin_if_present("b", 9), Ok(false));
    }
}
