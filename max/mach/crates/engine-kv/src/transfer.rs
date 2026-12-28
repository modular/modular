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
//! KV transfer seam: request-addressed hand-off of a prompt's KV between
//! engines, for prefill/decode disaggregation.
//!
//! The dKV tier is content-addressed prefix reuse: it keys pages by their chained
//! hash and an engine loads whatever prefix the store holds. A transfer is
//! addressed by request instead: a prefill engine *exports* the pages one request
//! computed and holds them under a lease, and a decode engine *imports* exactly
//! those pages into pages of its own through the handle the export returned. The
//! two coexist in one [`UnifiedKvCache`](crate::UnifiedKvCache), each in its own
//! slot.
//!
//! Page ranges. Both sides derive them from the exported token count `N`, the
//! page size and each leaf's window, which the handle's compatibility digest
//! guarantees agree. A reader's first query sits at position `N`, so a
//! full-attention leaf covers slots `[0, ceil(N/P))` and a window leaf
//! `[ws(N), ceil(N/P))`, where `ws` is the window-start slot. See
//! `max/mach/docs/disaggregation.md`, "Which pages move".
//!
//! Releases. A request's release leases are pinned while a reader may still read
//! an export or a transfer may still write an import; the pages return to the
//! pool when the last holder drops. The cache keeps those leases; the
//! connector only says, by request, which it may drop.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use engine_core::{
    KvExport, KvLease, LeafId,
    disagg::{DisaggCapabilities, ImportOutcome, KvTransferError},
    request::RequestId,
};

use crate::{FabricLayout, pool::window_start_page};

/// The dKV instance that supplied a restored page.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DkvSource {
    /// The granting dKV process.
    pub instance_name: String,
    /// Routable IP address of that instance's control endpoint.
    pub ip: String,
    /// TCP control port at the source IP address.
    pub control_port: u32,
    /// Instance incarnation used to fence stale source routes.
    pub epoch: String,
    /// KV layout and group namespace used by the engine that loaded the page.
    pub kv_config_hash: u64,
    pub group_id: i32,
    /// TP shard count in that source namespace, retained across a handoff.
    pub participating_shards: u32,
    /// Source owner GPU identifiers in region order; matching ignores order and duplicates.
    pub owner_gpu_uids: Vec<String>,
    /// Distinguishes a known owner with no GPU UUIDs (share 0) from an unknown owner.
    pub owner_known: bool,
    /// Original dKV tenant; the importing engine may use another tenant.
    pub tenant_id: String,
}

/// Whether KV was restored from dKV, with any known source routes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageOrigin {
    /// These bytes came from dKV and remain ineligible for offload across reuse/transfer.
    pub loaded_from_dkv: bool,
    /// Some transferred KV predates origin tracking, so its save eligibility is unknown.
    pub unknown: bool,
    /// Known granting instances in their original namespaces, retained for recency touches.
    pub sources: Vec<Arc<DkvSource>>,
}

/// One KV group's pages for a contiguous run of absolute slots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupPages {
    /// KV cache group index, not allocation class: groups sharing a class
    /// share page ids but each owns its own device tensor.
    pub group_index: usize,
    /// Absolute slot of the first transferred page or origin.
    pub first_slot: usize,
    /// Physical page ids for slots `first_slot..first_slot + pages.len()`.
    /// Empty when an import query supplies only origins.
    pub pages: Vec<usize>,
    /// One origin per transferred slot, aligned with pages when present.
    pub origins: Vec<PageOrigin>,
}

/// The pages an export holds for a reader of its first `num_tokens` tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportSnapshot {
    pub num_tokens: usize,
    /// The data-parallel replica whose pages and devices the export holds.
    pub replica: usize,
    /// One entry per KV group, in group order.
    pub groups: Vec<GroupPages>,
}

/// The local pages an import writes into, slot for slot with the exporter's
/// snapshot of the same `num_tokens`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportTargets {
    pub num_tokens: usize,
    /// The data-parallel replica whose pool holds the pages, and whose devices
    /// alone the import writes. 0 without data parallelism.
    pub replica: usize,
    /// One entry per KV group, in group order. Page ids are rows of the
    /// replica's own tensors. Target origins are empty; imported provenance comes
    /// from `KvTransferConnector::import_origins`.
    pub groups: Vec<GroupPages>,
}

/// What one [`KvTransferConnector::poll`] observed.
#[derive(Debug, Default)]
pub struct TransferPoll {
    /// Requests whose held pages may return to the pool: an export a reader
    /// released or whose lease ran out, or a failed or aborted import whose
    /// transfer has settled.
    pub released: Vec<RequestId>,
    /// Requests whose held pages must never return to the pool: an import
    /// transfer that never settled within the quarantine bound, so a late
    /// write could still land in them.
    pub leaked: Vec<RequestId>,
    /// Imports that finished since the last poll, each reported once.
    pub imports: Vec<(RequestId, ImportOutcome)>,
}

/// A transfer backend, driven on the engine loop by the unified cache, which
/// never calls it with its own lock held. `&self` because the cache shares it
/// behind an `Arc`; `release_export` also arrives from the gRPC service's
/// threads.
pub trait KvTransferConnector: Send + Sync {
    /// What this connector can do, for `GetModelInfo`.
    fn capabilities(&self) -> DisaggCapabilities;

    /// Mint a handle for `snapshot`, the pages `id` holds for its first
    /// `snapshot.num_tokens` tokens (`tokens`), held under a lease of `lease`
    /// (`None` takes the connector's default). The pages stay assigned to the
    /// request until its release, where [`Self::on_release`] takes the hold.
    ///
    /// # Errors
    /// [`KvTransferError`] when no handle can be minted; the caller fails the
    /// export and the router serves the request locally.
    fn export(
        &self,
        id: RequestId,
        snapshot: &ExportSnapshot,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError>;

    /// Called once per release of `id`'s pages, before they are freed.
    /// Returning `true` takes a hold on them until a later [`Self::poll`]
    /// lists `id` as released or leaked: an export a reader may still read, or
    /// an import a transfer may still write.
    fn on_release(&self, id: RequestId) -> bool;

    /// Release the export `handle` names before its lease runs out. Returns
    /// whether a held lease was dropped. Idempotent; the pages return at the
    /// next poll.
    fn release_export(&self, handle: &[u8]) -> bool;

    /// Validate `handle` against `tokens`, the importing request's whole
    /// prompt, and keep the exporter's lease alive while the request waits.
    /// Returns how many prompt tokens the handle delivers.
    ///
    /// # Errors
    /// [`KvTransferError`] when the handle cannot serve this request.
    fn plan_import(
        &self,
        id: RequestId,
        handle: &[u8],
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError>;

    /// Provenance of a validated planned import, aligned with its group slots.
    /// Connectors must explicitly distinguish restored, unknown, and computed bytes.
    fn import_origins(&self, id: RequestId) -> Vec<GroupPages>;

    /// Start the transfer of a planned import into `targets`.
    ///
    /// # Errors
    /// [`KvTransferError`] when nothing was started; no transfer writes
    /// `targets` afterwards.
    fn start_import(&self, id: RequestId, targets: &ImportTargets) -> Result<(), KvTransferError>;

    /// Whether [`Self::start_import`] reads a non-empty suffix of a handle's
    /// group: targets whose `first_slot` lies past the handle's, ending where
    /// it ends. The importer then reuses the prefix it already caches.
    fn reads_suffix(&self) -> bool {
        false
    }

    /// Whether the planned import for `id` can read a suffix. Connectors
    /// carrying more than one handle kind may answer per request.
    fn reads_suffix_for(&self, _id: RequestId) -> bool {
        self.reads_suffix()
    }

    /// The first slot of KV group `group` that `id`'s started import writes,
    /// every later one included, or `None` when it writes none. A pipeline
    /// handoff writes a drafter's window alone, or leaves a decoder-only
    /// group unwritten.
    fn first_written_slot(&self, id: RequestId, group: usize) -> Option<usize> {
        let _ = (id, group);
        Some(0)
    }

    /// Abandon `id`'s import. A transfer already posted keeps its pages held
    /// through [`Self::on_release`] until it settles; its outcome is never
    /// reported.
    fn abort_import(&self, id: RequestId);

    /// Progress every lease and transfer: drop expired and released export
    /// leases, renew pending imports' leases, and report finished imports.
    fn poll(&self) -> TransferPoll;

    /// Whether an import transfer is in flight.
    fn imports_in_flight(&self) -> bool;

    /// Whether anything is held or in flight, so an idle engine keeps polling.
    fn pending(&self) -> bool;

    /// Whether a leaked read is still pending, one past its quarantine that
    /// [`Self::pending`] no longer counts. A NIC may still write its pages, so
    /// the shutdown drain waits for it; an idle engine does not.
    fn settling(&self) -> bool {
        false
    }
}

/// One transfer group of an attached connector: a paged leaf, or a leaf
/// whose one row per request a hand-off carries.
struct Group {
    leaf: LeafId,
    row: bool,
    window: Option<usize>,
}

/// A connector attached to the cache, with the leases that keep exported and
/// importing pages out of the pool until the connector settles them.
pub(crate) struct Attached {
    pub(crate) connector: Arc<dyn KvTransferConnector>,
    groups: Vec<Group>,
    page_size: usize,
    leases: Mutex<Leases>,
}

#[derive(Default)]
struct Leases {
    /// An export's pin over its request's pages, by request.
    held: HashMap<RequestId, KvLease>,
    /// The release lease of a request whose transfer may still touch its
    /// pages (an import still reading), by request. Kept apart from the
    /// export pins: a local prefill that replaces a failed import reuses its
    /// request id, and its own release must not drop what the old read may
    /// still write.
    quarantined: HashMap<RequestId, Vec<KvLease>>,
    /// Imports that never settled: their pages must never return to the pool.
    leaked: Vec<KvLease>,
}

impl Attached {
    /// Transfer groups follow [`FabricLayout::transfer_leaves`], as the
    /// connector's layout does.
    pub(crate) fn new(connector: Arc<dyn KvTransferConnector>, layout: &FabricLayout) -> Self {
        Self {
            connector,
            groups: layout
                .transfer_leaves()
                .map(|(_, l)| Group {
                    leaf: l.leaf,
                    row: l.handoff_row(),
                    window: l.window(),
                })
                .collect(),
            page_size: layout.page_size as usize,
            leases: Mutex::default(),
        }
    }

    fn leases(&self) -> MutexGuard<'_, Leases> {
        self.leases.lock().expect("transfer leases poisoned")
    }

    /// The snapshot a reader of the first `num_tokens` tokens needs: per
    /// transfer group, the pages for absolute slots `[first, ceil(N / P))`,
    /// where `first` is 0 for a full leaf and the window start of a reader at
    /// position `N` for a window leaf. Both sides derive the range from `N`,
    /// so the importer's landing pages match slot for slot whatever the
    /// exporter had reclaimed. `None` when a needed page is missing.
    fn snapshot(&self, export: &KvExport, num_tokens: usize) -> Option<ExportSnapshot> {
        let page = self.page_size.max(1);
        let end = num_tokens.div_ceil(page);
        let mut groups = Vec::with_capacity(self.groups.len());
        for (group_index, g) in self.groups.iter().enumerate() {
            let exported = export.leaves.iter().find(|p| p.leaf == g.leaf)?;
            let pages = &exported.pages;
            if g.row {
                let &row = pages.first()?;
                if row == 0 {
                    return None;
                }
                groups.push(GroupPages {
                    group_index,
                    first_slot: 0,
                    pages: vec![row as usize],
                    origins: vec![PageOrigin::default()],
                });
                continue;
            }
            if pages.len() < end {
                return None;
            }
            let first = match g.window {
                Some(w) => usize::try_from(window_start_page(
                    u32::try_from(w).ok()?,
                    u32::try_from(num_tokens).ok()?,
                    u32::try_from(page).ok()?,
                ))
                .ok()?
                .min(end),
                None => 0,
            };
            let live = &pages[first..end];
            // No null page inside the range a reader reads.
            if live.contains(&0) {
                return None;
            }
            groups.push(GroupPages {
                group_index,
                first_slot: first,
                pages: live.iter().map(|&p| p as usize).collect(),
                origins: (first..end)
                    .map(|slot| PageOrigin {
                        loaded_from_dkv: exported.restored.get(slot).copied().unwrap_or(false),
                        ..Default::default()
                    })
                    .collect(),
            });
        }
        Some(ExportSnapshot {
            num_tokens,
            replica: export.replica,
            groups,
        })
    }

    /// Mint the handle for `export` and hold its lease. On failure the lease
    /// drops here, so nothing stays pinned for an export never handed out.
    ///
    /// # Errors
    /// [`KvTransferError::NotResident`] when a needed page is missing, or the
    /// connector's own error.
    pub(crate) fn export(
        &self,
        id: RequestId,
        export: KvExport,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        let snapshot = self
            .snapshot(&export, tokens.len())
            .ok_or(KvTransferError::NotResident)?;
        let handle = self
            .connector
            .export(id, &snapshot, tokens, lease, images)?;
        self.leases().held.insert(id, export.lease);
        Ok(handle)
    }

    /// `id` released its pages as `lease`. While the connector says a
    /// transfer may still touch them (a reader of an export, a read into an
    /// import's landing pages) the lease is kept with the request's other
    /// holds; when none can, the export's pin drops too.
    pub(crate) fn on_release(&self, id: RequestId, lease: KvLease) {
        let held = self.connector.on_release(id);
        let mut st = self.leases();
        if !held {
            st.held.remove(&id);
        } else if !st.held.contains_key(&id) {
            // An export's pin already covers every page of the request.
            st.quarantined.entry(id).or_default().push(lease);
        }
    }

    /// Progress the connector and report the imports that finished. Leases of
    /// released exports and settled imports drop (their pages return to the
    /// pool once the last clone does); leaked ones are kept for good.
    pub(crate) fn poll(&self) -> Vec<(RequestId, ImportOutcome)> {
        let poll = self.connector.poll();
        let mut st = self.leases();
        for id in &poll.released {
            st.held.remove(id);
            st.quarantined.remove(id);
        }
        for id in &poll.leaked {
            if let Some(l) = st.held.remove(id) {
                st.leaked.push(l);
            }
            if let Some(l) = st.quarantined.remove(id) {
                st.leaked.extend(l);
            }
        }
        poll.imports
    }

    /// Whether the connector or a lease holds anything.
    pub(crate) fn pending(&self) -> bool {
        if self.connector.pending() {
            return true;
        }
        let st = self.leases();
        !st.held.is_empty() || !st.quarantined.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use engine_core::KvLeaseHandle;

    use super::*;

    struct Probe;

    impl KvLeaseHandle for Probe {}

    /// A lease, and whether its last clone has dropped.
    fn probe() -> (KvLease, impl Fn() -> bool) {
        let handle: Arc<dyn KvLeaseHandle> = Arc::new(Probe);
        let weak = Arc::downgrade(&handle);
        (KvLease::new(handle), move || weak.upgrade().is_none())
    }

    /// Holds the first release of a request until told to settle it.
    #[derive(Default)]
    struct OneHold {
        held: Mutex<Vec<RequestId>>,
        settle: Mutex<TransferPoll>,
    }

    impl KvTransferConnector for OneHold {
        fn capabilities(&self) -> DisaggCapabilities {
            DisaggCapabilities::default()
        }
        fn export(
            &self,
            _: RequestId,
            _: &ExportSnapshot,
            _: &[i64],
            _: Option<Duration>,
            _: &[engine_core::request::RequestImage],
        ) -> Result<Arc<[u8]>, KvTransferError> {
            Err(KvTransferError::Unsupported)
        }
        fn on_release(&self, id: RequestId) -> bool {
            let mut held = self.held.lock().unwrap();
            if held.contains(&id) {
                return false;
            }
            held.push(id);
            true
        }
        fn release_export(&self, _: &[u8]) -> bool {
            false
        }
        fn plan_import(
            &self,
            _: RequestId,
            _: &[u8],
            _: &[i64],
            _: &[engine_core::request::RequestImage],
        ) -> Result<usize, KvTransferError> {
            Err(KvTransferError::Unsupported)
        }
        fn import_origins(&self, _: RequestId) -> Vec<GroupPages> {
            Vec::new()
        }
        fn start_import(&self, _: RequestId, _: &ImportTargets) -> Result<(), KvTransferError> {
            Err(KvTransferError::Unsupported)
        }
        fn abort_import(&self, _: RequestId) {}
        fn poll(&self) -> TransferPoll {
            std::mem::take(&mut *self.settle.lock().unwrap())
        }
        fn imports_in_flight(&self) -> bool {
            false
        }
        fn pending(&self) -> bool {
            false
        }
    }

    fn attach(connector: &Arc<OneHold>) -> Attached {
        let layout = FabricLayout {
            arena_len: 0,
            page_size: 16,
            leaves: Vec::new(),
        };
        Attached::new(Arc::clone(connector) as _, &layout)
    }

    /// A failed import's local prefill reuses its request id: its own release
    /// frees at once, while the landing pages a read may still write stay held
    /// until the connector settles them.
    #[test]
    fn a_reused_ids_second_release_does_not_free_the_held_landing_pages() {
        let connector = Arc::new(OneHold::default());
        let attached = attach(&connector);
        let id = RequestId(1);
        let (landing, landing_freed) = probe();
        attached.on_release(id, landing);
        let (local, local_freed) = probe();
        attached.on_release(id, local);
        assert!(local_freed(), "the local prefill's own pages are not held");
        assert!(!landing_freed());
        assert!(attached.pending());
        let _ = attached.poll();
        assert!(!landing_freed(), "held until the connector releases it");
        connector.settle.lock().unwrap().released.push(id);
        let _ = attached.poll();
        assert!(
            landing_freed(),
            "the settled read returns the landing pages"
        );
        assert!(!attached.pending());
    }

    /// A leaked import's pages never return to the pool.
    #[test]
    fn a_leaked_release_is_kept_for_good() {
        let connector = Arc::new(OneHold::default());
        let attached = attach(&connector);
        let id = RequestId(2);
        let (landing, landing_freed) = probe();
        attached.on_release(id, landing);
        connector.settle.lock().unwrap().leaked.push(id);
        let _ = attached.poll();
        assert!(!landing_freed());
        assert!(!attached.pending(), "a leak is not pending");
    }
}
