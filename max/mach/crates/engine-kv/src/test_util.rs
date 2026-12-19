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
//! The shared test constructors: a `UnifiedKvCache` over
//! any `pool::KvSpec` with opaque `uint8` leaf views on a `FakeBridge`.
//!
//! Leaves of an opaque cache are named and sized by the spec; views are
//! `[blocks * rows_per_page, row_bytes]` bytes, so no model configuration is
//! needed. Serve a pipeline artifact's KV layout through
//! [`UnifiedKvCache::from_layout`] for real shapes.

use std::{
    collections::HashSet,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use crate::{
    HandleState, LeafLookup, LeafPost, LeafStore, PostFailure, RungSaves, StoreHandle,
    UnifiedKvCache,
    artifact::{Derived, LeafDevice},
    pool::{
        LeafId,
        geometry::SearchBounds,
        spec::{KvSpec, LeafBinding},
    },
};

/// A `Derived` over `spec` with opaque byte views on `n_devices` devices.
#[must_use]
pub fn opaque(spec: KvSpec, n_devices: usize) -> Derived {
    let leaves = spec
        .leaves
        .iter()
        .map(|l| {
            let layers = match l.class.binding() {
                LeafBinding::Paged { .. } | LeafBinding::Unbound => 1,
                LeafBinding::RecurrentRows { layers, .. } => layers,
            };
            let row =
                if layers > 1 || matches!(l.class.binding(), LeafBinding::RecurrentRows { .. }) {
                    l.data_bytes / u64::from(layers)
                } else {
                    l.data_bytes
                };
            LeafDevice {
                dtype: engine_core::Dtype::Uint8,
                tail: vec![i64::try_from(row).expect("row bytes")],
                rows_per_page: layers,
                page_bytes: l.data_bytes,
            }
        })
        .collect();
    Derived {
        replicas: spec.dp_degree.max(1) as usize,
        spec,
        leaves,
        inputs: Vec::new(),
        input_sources: Vec::new(),
        n_devices,
        bounds: SearchBounds::default(),
    }
}

/// Multiprocessors the test caches size their split-K dispatch for: what
/// `engine_core::test_util::FakeBridge` reports, so a cache allocated on a
/// fresh fake agrees with its device.
pub const TEST_SM_COUNT: usize = 132;

#[cfg(any(test, feature = "test-util"))]
const _: () = assert!(TEST_SM_COUNT == engine_core::test_util::FakeBridge::SM_COUNT);

impl UnifiedKvCache {
    /// A cache over `spec` (one device per DP replica), sized for
    /// [`TEST_SM_COUNT`] multiprocessors, not yet allocated.
    ///
    /// # Panics
    /// When the planner refuses the spec for `pool_bytes`.
    #[must_use]
    pub fn for_test(spec: KvSpec, pool_bytes: u64) -> Self {
        Self::for_test_padded(spec, pool_bytes, 0.0)
    }

    /// [`for_test`](Self::for_test) planned with a pad budget of `fraction`.
    ///
    /// # Panics
    /// When the planner refuses the spec for `pool_bytes`.
    #[must_use]
    pub fn for_test_padded(spec: KvSpec, pool_bytes: u64, fraction: f64) -> Self {
        let n_devices = spec.dp_degree.max(1) as usize;
        Self::for_test_devices_padded(spec, pool_bytes, n_devices, fraction)
    }

    /// [`for_test`](Self::for_test) over `n_devices` devices: with DP, each
    /// replica spans `n_devices / dp_degree` of them (tensor parallelism).
    ///
    /// # Panics
    /// When the planner refuses the spec for `pool_bytes`.
    #[must_use]
    pub fn for_test_devices(spec: KvSpec, pool_bytes: u64, n_devices: usize) -> Self {
        Self::for_test_devices_padded(spec, pool_bytes, n_devices, 0.0)
    }

    fn for_test_devices_padded(
        spec: KvSpec,
        pool_bytes: u64,
        n_devices: usize,
        fraction: f64,
    ) -> Self {
        let derived = Derived {
            bounds: SearchBounds {
                max_padding_fraction: fraction,
                ..SearchBounds::default()
            },
            ..opaque(spec, n_devices)
        };
        Self::from_derived(derived, None, pool_bytes, TEST_SM_COUNT)
            .expect("the test spec plans in the test pool")
    }

    /// A cache for a scheduler test over `layout`'s attention caches: one
    /// opaque leaf per cache (a window leaf for a sliding-window cache, else a
    /// full leaf), one MiB per page, sized to `pages` pages or the smallest
    /// pool that boots a maximum-length request, whichever is larger. Seats,
    /// the context bound and the DP degree follow `bounds`. A layout with no
    /// attention cache gets a cache with no leaves.
    ///
    /// # Panics
    /// When the layout has more than eight attention caches or the planner
    /// refuses.
    #[cfg(feature = "testing")]
    #[must_use]
    pub fn for_scheduler_test(
        layout: &engine_core::pipeline_artifact::KVCacheLayout,
        bounds: &crate::LayoutBounds,
        pages: u64,
    ) -> Self {
        use engine_core::pipeline_artifact::KVCache;

        use crate::pool::testing::TestSpec;
        const NAMES: [&str; 8] = ["kv0", "kv1", "kv2", "kv3", "kv4", "kv5", "kv6", "kv7"];
        let page = layout.page_size.max(1);
        let mut ts = TestSpec::new()
            .page_size(u32::try_from(page).expect("page size"))
            .max_seq_len(u32::try_from(bounds.max_seq_len).expect("context bound"))
            .max_batch(u32::try_from(bounds.max_batch_size).expect("seat cap"));
        let windows: Vec<Option<usize>> = (layout.caches.iter())
            .filter_map(|cache| match cache {
                KVCache::Mha(c) | KVCache::Msa(c) | KVCache::MsaIndex(c) => Some(c.window_size),
                KVCache::Mla(c) => Some(c.window_size),
                KVCache::Recurrent(_) => None,
            })
            .collect();
        for (i, window) in windows.iter().enumerate() {
            ts = match window {
                Some(w) => ts.window(NAMES[i], u32::try_from(*w).expect("window"), 1),
                None => ts.full(NAMES[i], 1),
            };
        }
        let mut spec = ts.spec();
        spec.dp_degree = u32::try_from(bounds.data_parallel_degree.max(1)).expect("dp degree");
        if windows.is_empty() {
            return Self::for_test(spec, 0);
        }
        let needed = (bounds.max_seq_len.div_ceil(page) + 16) as u64;
        Self::for_test(spec, ts.pool_bytes(pages.max(needed)))
    }
}

#[cfg(any(test, feature = "testing"))]
impl crate::LayoutBounds {
    /// The bounds of a one-device, one-replica test boot with prefix caching
    /// off and no vision rows or drafts.
    #[must_use]
    pub fn for_test(max_seq_len: usize, max_batch_size: usize) -> Self {
        Self {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len,
            max_batch_size,
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: 0,
        }
    }
}

/// What a hinted lookup or load saw: which call, and its hint.
pub type HintLog = Vec<(&'static str, Option<Vec<u8>>)>;

/// One leaf's part of a load [`MemStore`] was posted: the leaf, its blocks,
/// and the little pages they land in.
pub type MemLoad = (LeafId, Vec<u64>, Vec<u32>);

/// One request's lookup: each leaf with the page indices asked.
pub type MemLookup = Vec<(LeafId, Vec<u32>)>;

/// One block a save posted: the replica, the leaf, the block's hash and the
/// little page it is read from.
pub type MemSave = (u32, LeafId, u64, u32);

/// An in-memory [`LeafStore`] for tests: saves and loads land at once unless
/// told otherwise, saved blocks are held, and each call is logged.
#[derive(Default)]
pub struct MemStore {
    /// The blocks held, by leaf and hash.
    pub blocks: Arc<Mutex<HashSet<(LeafId, u64)>>>,
    /// Every block a save registered, in order: at its post, or with
    /// `gate_saves` on the first poll that sees its copy land.
    pub registered: Arc<Mutex<Vec<(LeafId, u64)>>>,
    /// Every block a save posted, in post order, refused or not.
    pub saves: Mutex<Vec<MemSave>>,
    /// Every lookup, one entry per request, each leaf with the page indices
    /// asked.
    pub lookups: Mutex<Vec<MemLookup>>,
    /// Every load post, one entry per request.
    pub loads: Mutex<Vec<Vec<MemLoad>>>,
    /// The hint of every lookup and load, in call order.
    pub hints: Mutex<HintLog>,
    /// Blocks a peer named by the hint holds, so only a hinted lookup finds
    /// them. A hinted load reads one the store lacks from the peer, and
    /// reports its landing page as remote.
    pub peer_blocks: Mutex<HashSet<(LeafId, u64)>>,
    /// Every block a load read from a peer, in load order.
    pub peer_reads: Mutex<Vec<(LeafId, u64)>>,
    /// Keeps each save's copy in flight until [`MemStore::land_copies`]
    /// lands it, and registers its blocks on the first poll that sees it
    /// land, as dKV does. Off, a save lands and registers at its post.
    pub gate_saves: AtomicBool,
    /// The gated saves' blocks whose copies landed.
    pub copies: Arc<Mutex<HashSet<(LeafId, u64)>>>,
    /// The rungs the store takes. dKV, the default, takes none.
    pub rungs: RungSaves,
    /// Refuse every save post: nothing is taken, nothing lands.
    pub refuse_saves: bool,
    /// Drop every block on a prefix cache reset, as the host tier does. Off,
    /// the store keeps its blocks across one, as dKV does.
    pub clears_on_reset: bool,
    /// Serve disaggregated imports, as the in-process host tier does. Off,
    /// an import never asks the store, as dKV.
    pub serves_imports: bool,
    /// When set, every load fails, each leaf landing only the leading run
    /// named here (none for a leaf it leaves out).
    pub short_loads: Mutex<Option<Vec<(LeafId, u32)>>>,
    /// How long each lookup blocks, in milliseconds.
    pub lookup_delay_ms: AtomicU64,
}

impl MemStore {
    /// Holds `hashes` for `leaf`.
    pub fn hold(&self, leaf: LeafId, hashes: impl IntoIterator<Item = u64>) {
        self.blocks
            .lock()
            .unwrap()
            .extend(hashes.into_iter().map(|h| (leaf, h)));
    }

    /// Lands the copies of these gated saves' blocks. A save registers once
    /// every one of its blocks landed and a poll sees it.
    pub fn land_copies(&self, blocks: impl IntoIterator<Item = (LeafId, u64)>) {
        self.copies.lock().unwrap().extend(blocks);
    }
}

/// Holds `hashes` for `leaf` and logs them registered.
fn register(
    blocks: &Mutex<HashSet<(LeafId, u64)>>,
    registered: &Mutex<Vec<(LeafId, u64)>>,
    leaf: LeafId,
    hashes: &[u64],
) {
    blocks
        .lock()
        .unwrap()
        .extend(hashes.iter().map(|&h| (leaf, h)));
    registered
        .lock()
        .unwrap()
        .extend(hashes.iter().map(|&h| (leaf, h)));
}

/// A transfer that has already ended: landed, or failed with a leading run
/// of `landed` blocks.
struct Ended {
    ok: bool,
    landed: usize,
    /// The landing pages a peer filled.
    remote: Vec<u32>,
}

impl StoreHandle for Ended {
    fn poll(&mut self) -> HandleState {
        if self.ok {
            HandleState::Landed
        } else {
            HandleState::Failed
        }
    }

    fn landed_before_failure(&self) -> usize {
        self.landed
    }

    fn remote(&self) -> Vec<u32> {
        self.remote.clone()
    }
}

const LANDED: Ended = Ended {
    ok: true,
    landed: 0,
    remote: Vec::new(),
};

/// A gated save's copy, in flight until [`MemStore::land_copies`] lands
/// every one of its blocks.
struct GatedSave {
    leaf: LeafId,
    hashes: Vec<u64>,
    copies: Arc<Mutex<HashSet<(LeafId, u64)>>>,
    blocks: Arc<Mutex<HashSet<(LeafId, u64)>>>,
    registered: Arc<Mutex<Vec<(LeafId, u64)>>>,
}

impl StoreHandle for GatedSave {
    fn poll(&mut self) -> HandleState {
        let landed = {
            let copies = self.copies.lock().unwrap();
            self.hashes
                .iter()
                .all(|&h| copies.contains(&(self.leaf, h)))
        };
        if !landed {
            return HandleState::Pending;
        }
        register(&self.blocks, &self.registered, self.leaf, &self.hashes);
        HandleState::Landed
    }
}

impl MemStore {
    /// Which of `hashes` it holds for `leaf`, without logging the ask.
    pub fn lookup(&self, _replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        let blocks = self.blocks.lock().unwrap();
        Some(
            hashes
                .iter()
                .map(|h| blocks.contains(&(leaf, *h)))
                .collect(),
        )
    }
}

impl LeafStore for MemStore {
    fn rung_saves(&self) -> RungSaves {
        self.rungs
    }

    fn serves_imports(&self) -> bool {
        self.serves_imports
    }

    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        let delay = self.lookup_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay));
        }
        self.hints
            .lock()
            .unwrap()
            .push(("lookup", hint.map(<[u8]>::to_vec)));
        self.lookups.lock().unwrap().push(
            asks.iter()
                .map(|a| (a.leaf, a.page_indices.to_vec()))
                .collect(),
        );
        let peer = self.peer_blocks.lock().unwrap();
        asks.iter()
            .map(|a| {
                let mut held = self.lookup(replica, a.leaf, a.hashes)?;
                if hint.is_some() {
                    for (found, h) in held.iter_mut().zip(a.hashes) {
                        *found |= peer.contains(&(a.leaf, *h));
                    }
                }
                Some(held)
            })
            .collect()
    }

    fn post_load_leaves(
        &self,
        _replica: u32,
        loads: &[LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
        self.hints
            .lock()
            .unwrap()
            .push(("load", hint.map(<[u8]>::to_vec)));
        self.loads.lock().unwrap().push(
            loads
                .iter()
                .map(|l| (l.leaf, l.hashes.to_vec(), l.dst.to_vec()))
                .collect(),
        );
        let short = self.short_loads.lock().unwrap().clone();
        // In `lookup_leaves`'s order: the peer's blocks, then the store's.
        let peer = self.peer_blocks.lock().unwrap();
        let held = self.blocks.lock().unwrap();
        let mut reads = self.peer_reads.lock().unwrap();
        loads
            .iter()
            .map(|l| {
                let mut remote = Vec::new();
                if hint.is_some() {
                    for (&h, &dst) in l.hashes.iter().zip(l.dst) {
                        if !held.contains(&(l.leaf, h)) && peer.contains(&(l.leaf, h)) {
                            reads.push((l.leaf, h));
                            remote.push(dst);
                        }
                    }
                }
                let handle = match &short {
                    None => Ended {
                        ok: true,
                        landed: 0,
                        remote,
                    },
                    Some(runs) => Ended {
                        ok: false,
                        landed: runs
                            .iter()
                            .find(|(leaf, _)| *leaf == l.leaf)
                            .map_or(0, |(_, n)| *n as usize),
                        remote,
                    },
                };
                Ok(Box::new(handle) as Box<dyn StoreHandle>)
            })
            .collect()
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        self.saves
            .lock()
            .unwrap()
            .extend(hashes.iter().zip(src).map(|(h, s)| (replica, leaf, *h, *s)));
        if self.refuse_saves {
            return Err(PostFailure {
                reason: "refused".to_owned(),
                posted: 0,
                in_flight: None,
            });
        }
        if self.gate_saves.load(Ordering::Acquire) {
            return Ok(Box::new(GatedSave {
                leaf,
                hashes: hashes.to_vec(),
                copies: Arc::clone(&self.copies),
                blocks: Arc::clone(&self.blocks),
                registered: Arc::clone(&self.registered),
            }));
        }
        register(&self.blocks, &self.registered, leaf, hashes);
        Ok(Box::new(LANDED))
    }

    fn reset_prefix_cache(&self) {
        if self.clears_on_reset {
            self.blocks.lock().unwrap().clear();
        }
    }
}
