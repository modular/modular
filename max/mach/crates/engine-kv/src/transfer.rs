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
//! pool when the last holder drops.

use std::{sync::Arc, time::Duration};

use engine_core::{
    disagg::{DisaggCapabilities, ImportOutcome, KvTransferError},
    request::RequestId,
};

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

/// A transfer backend, driven on the engine loop by the unified cache through
/// a [`LeafTransfer`](crate::LeafTransfer). `&self` because the manager shares it behind an `Arc`;
/// `release_export` also arrives from the gRPC service's threads.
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
