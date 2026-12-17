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
//! The transfer seam of the unified cache: prefill/decode disaggregation over
//! leaf views (design 3.14, 4.3).
//!
//! A leaf that holds pages (`Full` and `Window`) is one transfer group, in
//! leaf order; recurrent state and scratch do not travel. The connector
//! (`engine-disagg`) mints and reads handles; [`UnifiedKvCache`](crate::UnifiedKvCache)
//! owns the pages: it pins an exporting request's pages for the reader, claims
//! landing pages for an importing request, and hands every release lease to
//! the connector so a page a transfer may still touch never returns to the
//! pool early.

use std::{sync::Arc, time::Duration};

use engine_core::{
    KvExport, KvLease,
    disagg::{DisaggCapabilities, ImportOutcome, KvTransferError},
    request::RequestId,
};

use crate::transfer::ImportTargets;

/// What the cache needs of a transfer connector. `&self` throughout: the cache
/// shares it behind an `Arc`, and `release_export` also arrives from the gRPC
/// service's threads. The cache never calls it with its own lock held.
pub trait LeafTransfer: Send + Sync {
    /// What this connector can do, for `GetModelInfo`.
    fn capabilities(&self) -> DisaggCapabilities;

    /// Mint a handle for `export`, the pinned pages `id` holds for its prompt
    /// `tokens`, held under a lease of `lease` (`None` takes the connector's
    /// default). The connector keeps `export`'s lease until the reader
    /// releases the handle or it expires.
    ///
    /// # Errors
    /// [`KvTransferError`] when no handle can be minted; nothing stays pinned
    /// for it.
    fn export(
        &self,
        id: RequestId,
        export: KvExport,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError>;

    /// `id`'s pages were released (finish, cancel, preempt): `lease` is the
    /// detached pages. The connector keeps a clone while a reader may still
    /// read an export or a transfer may still write an import, and drops it
    /// when it settles.
    fn on_release(&self, id: RequestId, lease: KvLease);

    /// Release the export `handle` names before its lease runs out. Whether a
    /// held lease was dropped. Idempotent.
    fn release_export(&self, handle: &[u8]) -> bool;

    /// Validate `handle` against `tokens` (the importing request's whole
    /// prompt) and keep the exporter's lease alive while the request waits.
    /// How many prompt tokens the handle delivers.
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

    /// Provenance of a planned import, aligned with its group slots: which
    /// pages the exporter restored from the tier or cannot vouch for. Empty
    /// when the connector carries none.
    fn import_origins(&self, _id: RequestId) -> Vec<crate::transfer::GroupPages> {
        Vec::new()
    }

    /// Start the transfer of a planned import into `targets`.
    ///
    /// # Errors
    /// [`KvTransferError`] when nothing was posted.
    fn start_import(&self, id: RequestId, targets: &ImportTargets) -> Result<(), KvTransferError>;

    /// Whether [`Self::start_import`] reads a non-empty suffix of a handle's
    /// group (`ImportTargets` groups starting past the handle's first slot and
    /// ending where it ends). Without it, an import reuses no local prefix.
    fn reads_suffix(&self) -> bool {
        false
    }

    /// Whether the planned import for `id` supports suffix reads.
    fn reads_suffix_for(&self, _id: RequestId) -> bool {
        self.reads_suffix()
    }

    /// The first slot of paged KV group `group` that `id`'s started import
    /// writes, every later one included, or `None` when it writes none. A
    /// pipeline handoff writes a drafter's window alone, or leaves a
    /// decoder-only group unwritten.
    fn first_written_slot(&self, _id: RequestId, _group: usize) -> Option<usize> {
        Some(0)
    }

    /// Abandon `id`'s import. A posted transfer keeps its pages held through
    /// [`on_release`](Self::on_release) until it settles.
    fn abort_import(&self, id: RequestId);

    /// Progress every lease and transfer (drop released and expired export
    /// leases, renew pending imports' leases) and report the imports that
    /// finished, each once.
    fn poll(&self) -> Vec<(RequestId, ImportOutcome)>;

    /// Whether an import transfer is in flight.
    fn imports_in_flight(&self) -> bool;

    /// Whether anything is held or in flight, so an idle engine keeps polling.
    fn pending(&self) -> bool;

    /// Whether a leaked read is still pending past its quarantine, which
    /// [`Self::pending`] does not count. Only the shutdown drain waits for it.
    fn settling(&self) -> bool {
        false
    }
}
