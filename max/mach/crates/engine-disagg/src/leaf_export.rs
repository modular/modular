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
//! Disaggregation over the unified cache's leaf views (design 3.14, 4.3).
//!
//! A leaf is one transfer group: its unit in the arena
//! (`ptr = arena_base + N - d_l`, `len = (1 + M) * ratio_l * d_l`) is the
//! group's tensor, a little page id is a row of it, and the page stride is
//! `d_l`. The whole arena is registered on the fabric first
//! ([`TransferLayout::arenas`], `nixl.rs`). An export is the request's pinned
//! pages as a [`KvExport`]: the lease is charged to the exporting request (its
//! pages are already in its demand, so there is no separate export cap) and
//! [`LeafExports`] holds it until the reader releases the handle or the lease
//! expires.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use engine_core::{
    KvExport, KvLease, LeafDeclKind, LeafId,
    disagg::{DisaggCapabilities, ImportOutcome, KvTransferError},
    request::RequestId,
};
use engine_kv::{
    ExportSnapshot, FabricLayout, GroupPages, ImportTargets, KVGroupLayout, KVLayout,
    KvTransferConnector, LeafTransfer, TransferPoll, pool::window_start_page,
};

use crate::layout::{ArenaRange, GroupTransferLayout, TransferLayout};

/// What a leaf-view layout resolves to: the transfer layout, the legacy
/// geometry descriptor the connector digests, and the leaf behind each group.
pub struct LeafLayout {
    pub transfer: TransferLayout,
    pub kv_layout: KVLayout,
    /// Per-group sliding window, parallel to `kv_layout.groups`.
    pub windows: Vec<Option<usize>>,
    /// The pool leaf each transfer group is, in group order.
    pub leaves: Vec<LeafId>,
    /// Whether each transfer group carries one request row.
    pub rows: Vec<bool>,
    /// Whether each transfer group is a `Scratch` leaf that carries state:
    /// a KV group's per-request ring, which travels as a row, or a
    /// speculative artifact's verify ring after the recurrent state rows,
    /// which a pipeline hand-off never carries.
    pub scratch: Vec<bool>,
}

fn is_paged(kind: LeafDeclKind) -> bool {
    matches!(kind, LeafDeclKind::Full | LeafDeclKind::Window { .. })
}

fn window_of(kind: LeafDeclKind) -> Option<usize> {
    match kind {
        LeafDeclKind::Window { tokens } => Some(tokens as usize),
        _ => None,
    }
}

impl LeafLayout {
    /// Paged leaves first, then one transfer group per handoff row leaf.
    /// `arena_bases[d]` is device `d`'s arena base (all replicas'
    /// devices, replica by replica); `single_allocation` whether each arena is
    /// one CUDA allocation.
    ///
    /// # Panics
    /// A leaf unit past `usize`.
    #[must_use]
    pub fn from_fabric(
        layout: &FabricLayout,
        arena_bases: &[usize],
        n_devices_per_replica: usize,
        single_allocation: bool,
    ) -> Self {
        let mut groups = Vec::new();
        let mut kv_groups = Vec::new();
        let mut windows = Vec::new();
        let mut leaves = Vec::new();
        let mut rows = Vec::new();
        let mut scratch = Vec::new();
        for row in [false, true] {
            for (i, l) in layout.leaves.iter().enumerate() {
                if !(is_paged(l.kind) || l.handoff_row()) || l.handoff_row() != row {
                    continue;
                }
                let page_bytes = usize::try_from(l.page_bytes).expect("page bytes fit usize");
                let tensor_bytes = usize::try_from(l.len).expect("leaf bytes fit usize");
                groups.push(GroupTransferLayout {
                    page_bytes,
                    data_bytes: usize::try_from(l.data_bytes).expect("data bytes fit usize"),
                    tensor_bytes,
                    bases: arena_bases
                        .iter()
                        .map(|&b| layout.leaf_unit(i, b).ptr)
                        .collect(),
                });
                // The digest folds group geometry: a leaf stands in as a group whose
                // class is its id and whose "heads" are its row geometry.
                let elem = l.dtype.size_bytes().max(1);
                kv_groups.push(KVGroupLayout {
                    group_index: kv_groups.len(),
                    arity: 1,
                    num_layers: l.rows_per_page as usize,
                    // Each row of the stand-in is one storage slot.
                    slots_per_page: l.rows_per_page as usize,
                    page_size: layout.page_size as usize,
                    kv_heads_per_device: 1,
                    head_dim: usize::try_from(l.row_bytes).expect("row bytes fit usize") / elem,
                    dtype: l.dtype,
                    pages: usize::try_from(l.blocks - 1).expect("pages fit usize"),
                    null_page_id: 0,
                    bytes_per_page_per_device: page_bytes,
                    scales: None,
                });
                windows.push(window_of(l.kind));
                leaves.push(l.leaf);
                rows.push(row);
                scratch.push(matches!(l.kind, LeafDeclKind::Scratch));
            }
        }
        Self {
            transfer: TransferLayout {
                groups,
                arenas: arena_bases
                    .iter()
                    .map(|&b| {
                        let a = layout.arena(b);
                        ArenaRange {
                            ptr: a.ptr,
                            len: a.len,
                            single_allocation,
                        }
                    })
                    .collect(),
            },
            kv_layout: KVLayout {
                groups: kv_groups,
                n_devices: n_devices_per_replica,
            },
            windows,
            leaves,
            rows,
            scratch,
        }
    }
}

/// The snapshot a reader of the first `num_tokens` tokens needs: per transfer
/// group (leaf), the pages for absolute slots `[first, ceil(N / P))`, where
/// `first` is 0 for a full leaf and the window start of a reader at position
/// `N` for a window leaf (`windows[g]`: the leaf's window tokens). Both sides
/// derive the range from `N`, so the importer's landing pages match slot for
/// slot whatever the exporter had reclaimed. `None` when a needed page is
/// missing, so the caller fails the export and the router serves the request
/// locally.
#[must_use]
pub fn snapshot_from_export(
    export: &KvExport,
    leaves: &[LeafId],
    rows: &[bool],
    windows: &[Option<usize>],
    num_tokens: usize,
    page_size: usize,
) -> Option<ExportSnapshot> {
    let page = page_size.max(1);
    let end = num_tokens.div_ceil(page);
    let mut groups = Vec::with_capacity(leaves.len());
    for (group_index, leaf) in leaves.iter().enumerate() {
        let exported = export.leaves.iter().find(|p| p.leaf == *leaf)?;
        let pages = &exported.pages;
        if rows[group_index] {
            let &row = pages.first()?;
            if row == 0 {
                return None;
            }
            groups.push(GroupPages {
                group_index,
                first_slot: 0,
                pages: vec![row as usize],
                origins: vec![engine_kv::PageOrigin::default()],
            });
            continue;
        }
        if pages.len() < end {
            return None;
        }
        let first = match windows.get(group_index).copied().flatten() {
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
                .map(|slot| engine_kv::PageOrigin {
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

/// Export leases held for readers: one pinned [`KvLease`] per exported
/// request, dropped when the connector reports its handle released or expired.
pub struct LeafExports {
    /// The pool leaf behind each transfer group ([`LeafLayout::leaves`]).
    leaves: Vec<LeafId>,
    /// The window tokens of each transfer group ([`LeafLayout::windows`]).
    windows: Vec<Option<usize>>,
    rows: Vec<bool>,
    page_size: usize,
    state: Mutex<ExportState>,
}

#[derive(Default)]
struct ExportState {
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

impl LeafExports {
    /// `leaves`, `rows` and `windows` follow [`LeafLayout`]'s group order.
    #[must_use]
    pub fn new(
        leaves: Vec<LeafId>,
        rows: Vec<bool>,
        windows: Vec<Option<usize>>,
        page_size: usize,
    ) -> Self {
        assert_eq!(leaves.len(), rows.len());
        Self {
            leaves,
            windows,
            rows,
            page_size,
            state: Mutex::new(ExportState::default()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, ExportState> {
        self.state.lock().expect("export leases poisoned")
    }

    /// Mint the handle for `export` through `connector` and hold its lease.
    /// On failure the lease drops here, so nothing stays pinned for an export
    /// that was never handed out.
    ///
    /// # Errors
    /// [`KvTransferError::NotResident`] when a needed page is missing, or the
    /// connector's own error.
    pub fn mint(
        &self,
        connector: &dyn KvTransferConnector,
        id: RequestId,
        export: KvExport,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        let snapshot = snapshot_from_export(
            &export,
            &self.leaves,
            &self.rows,
            &self.windows,
            tokens.len(),
            self.page_size,
        )
        .ok_or(KvTransferError::NotResident)?;
        let handle = connector.export(id, &snapshot, tokens, lease, images)?;
        self.state().held.insert(id, export.lease);
        Ok(handle)
    }

    /// The request released its pages: forward it to the connector, which says
    /// whether a reader may still read the export. When none can (the export
    /// settled meanwhile) the lease is dropped here, so nothing stays pinned
    /// for a reader that is gone. Returns whether the lease is still held.
    pub fn on_release(&self, connector: &dyn KvTransferConnector, id: RequestId) -> bool {
        let held = connector.on_release(id);
        if !held {
            self.state().held.remove(&id);
        }
        held
    }

    /// [`on_release`](Self::on_release) for a release that detached pages as
    /// `lease`: while the connector says a transfer may still touch them (a
    /// reader of an export, a read into an import's landing pages) the lease
    /// is kept with the request's other holds, and dropped when it settles.
    pub fn on_release_lease(
        &self,
        connector: &dyn KvTransferConnector,
        id: RequestId,
        lease: KvLease,
    ) -> bool {
        let held = self.on_release(connector, id);
        if held {
            let mut st = self.state();
            // An export's pin already covers every page of the request.
            if !st.held.contains_key(&id) {
                st.quarantined.entry(id).or_default().push(lease);
            }
        }
        held
    }

    /// Apply a connector poll: leases of released or expired exports drop (their
    /// pages return to the pool once the last clone does), leaked ones are kept
    /// for good. Returns how many leases dropped.
    pub fn settle(&self, poll: &TransferPoll) -> usize {
        let mut st = self.state();
        let mut dropped = 0;
        for id in &poll.released {
            let pin = st.held.remove(id).is_some();
            let quarantined = st.quarantined.remove(id).is_some();
            if pin || quarantined {
                dropped += 1;
            }
        }
        for id in &poll.leaked {
            if let Some(l) = st.held.remove(id) {
                st.leaked.push(l);
            }
            if let Some(l) = st.quarantined.remove(id) {
                st.leaked.extend(l);
            }
        }
        dropped
    }

    /// Requests whose pages the connector currently holds a lease over.
    #[must_use]
    pub fn held(&self) -> usize {
        let st = self.state();
        st.held.len()
            + st.quarantined
                .keys()
                .filter(|id| !st.held.contains_key(id))
                .count()
    }
}

/// The disaggregation connector of a unified cache: the transfer connector
/// plus the leases that keep exported and importing pages out of the pool
/// ([`LeafExports`]).
pub struct LeafConnector {
    connector: Arc<dyn KvTransferConnector>,
    exports: LeafExports,
}

impl LeafConnector {
    #[must_use]
    pub fn new(connector: Arc<dyn KvTransferConnector>, exports: LeafExports) -> Self {
        Self { connector, exports }
    }

    /// The lease holder, for tests and shutdown drains.
    #[must_use]
    pub fn exports(&self) -> &LeafExports {
        &self.exports
    }
}

impl LeafTransfer for LeafConnector {
    fn capabilities(&self) -> DisaggCapabilities {
        self.connector.capabilities()
    }

    fn export(
        &self,
        id: RequestId,
        export: KvExport,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        self.exports
            .mint(&*self.connector, id, export, tokens, lease, images)
    }

    fn on_release(&self, id: RequestId, lease: KvLease) {
        self.exports.on_release_lease(&*self.connector, id, lease);
    }

    fn release_export(&self, handle: &[u8]) -> bool {
        self.connector.release_export(handle)
    }

    fn plan_import(
        &self,
        id: RequestId,
        handle: &[u8],
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        self.connector.plan_import(id, handle, tokens, images)
    }

    fn import_origins(&self, id: RequestId) -> Vec<GroupPages> {
        self.connector.import_origins(id)
    }

    fn start_import(&self, id: RequestId, targets: &ImportTargets) -> Result<(), KvTransferError> {
        self.connector.start_import(id, targets)
    }

    fn reads_suffix(&self) -> bool {
        self.connector.reads_suffix()
    }

    fn reads_suffix_for(&self, id: RequestId) -> bool {
        self.connector.reads_suffix_for(id)
    }

    fn first_written_slot(&self, id: RequestId, group: usize) -> Option<usize> {
        self.connector.first_written_slot(id, group)
    }

    fn abort_import(&self, id: RequestId) {
        self.connector.abort_import(id);
    }

    fn poll(&self) -> Vec<(RequestId, ImportOutcome)> {
        let poll = self.connector.poll();
        // Leases of settled exports and imports drop here, returning their
        // pages; the cache calls this outside its own lock.
        self.exports.settle(&poll);
        poll.imports
    }

    fn imports_in_flight(&self) -> bool {
        self.connector.imports_in_flight()
    }

    fn pending(&self) -> bool {
        self.connector.pending() || self.exports.held() > 0
    }

    fn settling(&self) -> bool {
        self.connector.settling()
    }
}
