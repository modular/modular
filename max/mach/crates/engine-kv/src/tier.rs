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
//! The seam dKV implements for the unified cache (design 3.1, 4.2).
//!
//! The pool plans (lookup asks, load and save plans, the cordon state
//! machine); the backend moves bytes. [`UnifiedKvCache`](crate::UnifiedKvCache)
//! calls the backend at admission (lookup), when a load is planned
//! (`start_load`), when it stages saves (`start_save`), and drains completions
//! in `poll`. Page ids in the plans are little ids of the named leaf; the
//! backend addresses them through the leaf views of the arena (4.3).

use std::sync::Arc;

use page_hash::PageKey;

use crate::{
    DkvSource,
    pool::{
        LeafId, LoadId, LoadPlan, ReqId, RungSaves, SaveId, SaveItem, TierPresence, TierQuery,
        TouchItem,
    },
};

/// A transfer reached a terminal state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TierCompletion {
    /// `landed` is empty when `ok`. A failed load lists each leaf of its plan
    /// with how many of that leaf's leading items landed, so the pool can keep
    /// them; a leaf it leaves out landed none. `remote` lists, per leaf, the
    /// landing pages a remote dKV instance filled rather than this node's
    /// own, which the pool writes back to its tier.
    Load {
        replica: u32,
        id: LoadId,
        ok: bool,
        landed: Vec<(LeafId, u32)>,
        remote: Vec<(LeafId, Vec<u32>)>,
    },
    Save {
        replica: u32,
        id: SaveId,
        ok: bool,
    },
}

/// The instances that supplied a request's pages, per leaf.
pub type TouchSources = Vec<(LeafId, Arc<DkvSource>)>;

/// How the tier's write-backs of remote instances' pages held back the saves
/// past them in their chains, since it attached (MAX's
/// `dkv_peer_writeback_*` hold counters).
///
/// Each counts runs, as MAX counts offloads, once across the leaves a run
/// posts on: a write-back's pulled pages, or the saves held behind one
/// block, flushed on one replica in one step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WritebackHolds {
    /// Runs of saves released from a hold behind a write-back, directly or
    /// behind another held save.
    pub held: u64,
    /// How long those runs were held, summed, in milliseconds.
    pub held_ms: f64,
    /// Runs whose hold reached its deadline before their copy landed, which
    /// then stopped holding back the saves past them.
    pub expired: u64,
}

/// What dKV (or a test double) provides.
pub trait TierBackend: Send + Sync {
    /// Which rungs the tier takes. Read once, when the tier is attached.
    fn rung_saves(&self) -> RungSaves {
        RungSaves::None
    }

    /// Which of the asked pages the tier holds. Best effort and synchronous:
    /// answer from the last lookup round, or an empty presence.
    fn lookup(&self, replica: u32, query: &TierQuery) -> TierPresence;

    /// [`lookup`](Self::lookup) for a request that carries a dKV cache hint:
    /// opaque bytes naming the peers that already hold its prefix. A backend
    /// that does not route by hint keeps this default, which ignores it.
    fn lookup_hinted(&self, replica: u32, query: &TierQuery, hint: Option<&[u8]>) -> TierPresence {
        let _ = hint;
        self.lookup(replica, query)
    }

    /// Start [`lookup_hinted`](Self::lookup_hinted) of `query` for request
    /// `req` without waiting for it, for [`lookup_for`](Self::lookup_for) to
    /// answer from. A backend that cannot look up in the background keeps this
    /// default, which does nothing.
    fn prefetch(&self, replica: u32, req: ReqId, query: &TierQuery, hint: Option<&[u8]>) {
        let _ = (replica, req, query, hint);
    }

    /// [`lookup_hinted`](Self::lookup_hinted) for request `req`: answered
    /// from its [`prefetch`](Self::prefetch) when one is recent enough, for
    /// the pages whose keys have not changed since, else looked up now.
    fn lookup_for(
        &self,
        replica: u32,
        req: ReqId,
        query: &TierQuery,
        hint: Option<&[u8]>,
    ) -> TierPresence {
        let _ = req;
        self.lookup_hinted(replica, query, hint)
    }

    /// Drop request `req`'s prefetched lookup, once it is admitted.
    fn forget_prefetch(&self, req: ReqId) {
        let _ = req;
    }

    /// Whether request `req`'s prefetched lookup on `replica` has answered:
    /// `true` when none was started, so an admission that never asked reads
    /// as before, and `true` for one given up on as too old, which
    /// [`lookup_for`](Self::lookup_for) serves as a miss. A backend that
    /// cannot look up in the background is always ready.
    fn prefetch_ready(&self, replica: u32, req: ReqId) -> bool {
        let _ = (replica, req);
        true
    }

    /// Whether request `req`'s answered lookup on `replica` has grown too
    /// old to answer its admission, so the caller asks again in the
    /// background rather than let the admission read the stale answer or
    /// block on a fresh lookup. A backend that cannot look up in the
    /// background has nothing stale.
    fn prefetch_stale(&self, replica: u32, req: ReqId) -> bool {
        let _ = (replica, req);
        false
    }

    /// Leading pages of `keys` that request `req`'s answered prefetch on
    /// `replica` found in the tier, contiguously from the chain root and on
    /// every leaf. `None` when no lookup has answered for `req` (never asked,
    /// still pending, stale, another replica's), so a caller can tell "the
    /// tier adds nothing here" from "the tier was never asked". No I/O and
    /// never blocks: it reads the answer the prefetch left.
    fn prefetched_hit_pages(&self, replica: u32, req: ReqId, keys: &[PageKey]) -> Option<u32> {
        let _ = (replica, req, keys);
        None
    }

    /// How many of `replica`'s prefetched lookups are still unanswered, for
    /// the bound on how many may be in flight at once. A backend that cannot
    /// look up in the background has none.
    fn pending_prefetch_lookups(&self, replica: u32) -> usize {
        let _ = replica;
        0
    }

    /// Tell the backend the bound the scheduler enforces on unanswered
    /// lookups (`max_pending_tier_lookups`): `0`, the default, is unbounded.
    /// A backend whose miss rules key on the bound hears it here, before
    /// any pass runs; without a bound its admissions read the prefetch as
    /// they always did.
    fn set_lookup_bound(&self, bound: usize) {
        let _ = bound;
    }

    /// Start loading `plan` into its pinned landing pages. Never DMA into a
    /// page the plan does not name.
    fn start_load(&self, replica: u32, plan: &LoadPlan);

    /// [`start_load`](Self::start_load) for a request with a dKV cache hint:
    /// the load reads from the same peers the hinted lookup answered from.
    fn start_load_hinted(&self, replica: u32, plan: &LoadPlan, hint: Option<&[u8]>) {
        let _ = hint;
        self.start_load(replica, plan);
    }

    /// Start saving one page (write-through or before eviction).
    fn start_save(&self, replica: u32, item: &SaveItem);

    /// Post the saves staged by [`start_save`](Self::start_save) since the
    /// last call, coalesced per leaf (one D2H batch per leaf per step). The
    /// cache calls it once per replica at the end of `flush_saves`, after it
    /// has staged every replica's saves. A backend that posts inside
    /// `start_save` leaves the default no-op.
    fn flush_saves(&self, replica: u32) {
        let _ = replica;
    }

    /// Completions since the last call.
    fn poll(&self) -> Vec<TierCompletion>;

    /// Loads that [`poll`](Self::poll) found doomed since the last call, each
    /// reported once. A doomed load will not land usefully, so the pool rolls
    /// its request back now, but its transfer may still write the landing
    /// pages, so they stay pinned until `poll` reports the load terminal. A
    /// backend that never dooms a load keeps the default.
    fn take_doomed(&self) -> Vec<(u32, LoadId)> {
        Vec::new()
    }

    /// Refresh the tier's recency for a released request's pages, here and at
    /// the instances that supplied them: `sources` names those of its imported
    /// pages, per leaf. Best effort and detached: a dropped touch only lets the
    /// blocks age out sooner.
    fn touch(&self, replica: u32, touch: &TouchItem, sources: &TouchSources) {
        let _ = (replica, touch, sources);
    }

    /// Drop every page the tier holds, for a prefix cache reset. A tier that
    /// other engines share (dKV) keeps the default, which drops nothing.
    fn reset_prefix_cache(&self) {}

    /// Unanswered bounded lookups abandoned after the freshness window.
    fn lookups_given_up(&self) -> u64 {
        0
    }

    /// How its write-backs held back the saves past them so far. A backend
    /// that does not order saves behind write-backs keeps the default.
    fn writeback_holds(&self) -> WritebackHolds {
        WritebackHolds::default()
    }
}
