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
//! The connector surface the store drives, as one leaf per call.
//!
//! `TieredConnector` is the real implementation; the seam exists so the
//! store's mapping and handle state machine run against a fake in unit tests —
//! the same reason [`LeafStore`] itself is a trait. It stays inside this crate:
//! nothing outside the store needs another plane.

use kv_tier_connector::{
    connector::{TieredConnector, TransferResult},
    transfer::Counter,
    utils::BlockHash,
};

/// One posted transfer as the store sees it: the completion the engine thread
/// polls, plus the two counts the post contract decides on.
pub struct PlaneTransfer {
    /// Reaches `is_complete` once every block of the transfer has passed its
    /// device gate; a plain atomic read, never a GPU wait.
    pub counter: Counter,
    /// Device blocks the transfer actually reads (a load) or writes (an
    /// offload): `TransferResult::g0_blocks_per_leaf` flattened.
    pub taken: usize,
    /// Blocks an offload skipped because the tier already held them, counted
    /// per `(hash, leaf)`.
    pub already_held: usize,
}

/// The byte-moving surface [`HostTierStore`](crate::HostTierStore) drives, one
/// leaf per call: the store maps the pool's plans onto it, and the plane moves
/// the bytes. `'static` because the store's touch worker shares it.
pub trait TierPlane: Send + 'static {
    /// Which of `hashes` leaf `leaf` holds, positionally, counting every save
    /// that has landed. Never pins.
    fn lookup(&mut self, leaf: usize, hashes: &[BlockHash]) -> Vec<bool>;

    /// Start the H2D of `hashes` into device blocks `dst` of `replica`, one
    /// block per hash, in order.
    ///
    /// # Errors
    /// Nothing was posted: a hash is resident in neither tier any more, or
    /// the host pool is saturated by in-flight transfers.
    fn load(
        &mut self,
        replica: usize,
        leaf: usize,
        hashes: &[BlockHash],
        dst: &[usize],
    ) -> Result<PlaneTransfer, String>;

    /// Start the D2H of device blocks `src` of `replica` as `hashes`, one
    /// block per hash, in order.
    ///
    /// # Errors
    /// Nothing was posted.
    fn offload(
        &mut self,
        replica: usize,
        leaf: usize,
        hashes: &[BlockHash],
        src: &[usize],
    ) -> Result<PlaneTransfer, String>;

    /// A touch of `hashes` as data: each leaf the tier serves and the hashes
    /// it refreshes, in the order it refreshes them.
    fn touch_plan(&self, hashes: &[BlockHash]) -> Vec<(usize, Vec<BlockHash>)>;

    /// Refresh leaf `leaf`'s recency for `ordered`, a consecutive run of one
    /// [`touch_plan`](Self::touch_plan) entry. Applying every run of a plan in
    /// order refreshes the tier for the whole touch.
    fn touch_leaf(&mut self, leaf: usize, ordered: &[BlockHash]);

    /// Drop every block the host and disk levels hold, once in-flight
    /// transfers have drained.
    fn reset_prefix_cache(&mut self);

    /// `(h2d, d2h, disk_read, disk_write)` bytes moved since the last call,
    /// which resets them.
    fn take_transfer_bytes(&mut self) -> (u64, u64, u64, u64) {
        (0, 0, 0, 0)
    }

    /// Drain the lanes and close the disk tier, in the order the transfers
    /// chain (a disk read feeds the onload lane, an offload's D2H chains the
    /// disk write). [`HostTierStore`](crate::HostTierStore) owns this from its
    /// `Drop`: a connector dropped without it tears its lanes down in field
    /// order instead — onload before the disk reads chained onto it — and
    /// never closes the disk tier's files.
    fn shutdown(&mut self);
}

/// The per-leaf lists one leaf's call hands the connector: `num_leaves`
/// entries, the caller's items at `leaf`, empty elsewhere. `None`: the leaf
/// is not one of the connector's, so the call is refused rather than
/// misdelivered — the shape [`TieredConnector::load`] and
/// [`TieredConnector::offload`] plan over is one list per leaf, and a plane
/// that guesses the width addresses the wrong leaf's blocks.
pub(crate) fn per_leaf<T: Clone>(
    num_leaves: usize,
    leaf: usize,
    items: &[T],
) -> Option<Vec<Vec<T>>> {
    (leaf < num_leaves).then(|| {
        let mut out = vec![Vec::new(); num_leaves];
        out[leaf] = items.to_vec();
        out
    })
}

/// The one-leaf view of a [`TransferResult`].
fn one_leaf(result: TransferResult, leaf: usize) -> PlaneTransfer {
    PlaneTransfer {
        counter: result.counter,
        taken: result.g0_blocks_per_leaf.get(leaf).map_or(0, Vec::len),
        already_held: result.already_held,
    }
}

impl TierPlane for TieredConnector {
    fn lookup(&mut self, leaf: usize, hashes: &[BlockHash]) -> Vec<bool> {
        // A landed save joins the host prefix cache only when `reclaim`
        // drains its commit event, so without it a just-saved block reads as
        // absent. One leaf per call, so the caller's hashes cross the seam
        // once and the answer comes back positionally.
        self.reclaim();
        TieredConnector::lookup(self, &[leaf], hashes)
            .into_iter()
            .next()
            .unwrap_or_default()
    }

    fn load(
        &mut self,
        replica: usize,
        leaf: usize,
        hashes: &[BlockHash],
        dst: &[usize],
    ) -> Result<PlaneTransfer, String> {
        // One list per leaf of the connector, this call's blocks at its own
        // leaf's index: the plan is hash-major across every leaf, so the
        // other leaves' empty lists hold every hash's place in order.
        let (Some(block_ids), Some(hashes_per_leaf)) = (
            per_leaf(self.num_leaves(), leaf, dst),
            per_leaf(self.num_leaves(), leaf, hashes),
        ) else {
            return Err(format!(
                "leaf {leaf} is not one of the connector's {} leaves",
                self.num_leaves()
            ));
        };
        self.load(&block_ids, &hashes_per_leaf, replica)
            .map_err(|e| e.to_string())
            .map(|result| one_leaf(result, leaf))
    }

    fn offload(
        &mut self,
        replica: usize,
        leaf: usize,
        hashes: &[BlockHash],
        src: &[usize],
    ) -> Result<PlaneTransfer, String> {
        // One list per leaf of the connector, this call's blocks at its own
        // leaf's index, as `load`.
        let (Some(block_ids), Some(hashes_per_leaf)) = (
            per_leaf(self.num_leaves(), leaf, src),
            per_leaf(self.num_leaves(), leaf, hashes),
        ) else {
            return Err(format!(
                "leaf {leaf} is not one of the connector's {} leaves",
                self.num_leaves()
            ));
        };
        self.offload(&block_ids, &hashes_per_leaf, replica)
            .map_err(|e| e.to_string())
            .map(|result| one_leaf(result, leaf))
    }

    fn touch_plan(&self, hashes: &[BlockHash]) -> Vec<(usize, Vec<BlockHash>)> {
        TieredConnector::touch_plan(self, hashes)
    }

    fn touch_leaf(&mut self, leaf: usize, ordered: &[BlockHash]) {
        // A landed save joins the host prefix cache only when `reclaim`
        // drains its commit event, so without it a just-saved block is not
        // refreshed.
        self.reclaim();
        TieredConnector::touch_leaf(self, leaf, ordered);
    }

    fn reset_prefix_cache(&mut self) {
        TieredConnector::reset_prefix_cache(self);
    }

    fn shutdown(&mut self) {
        TieredConnector::shutdown(self);
    }

    fn take_transfer_bytes(&mut self) -> (u64, u64, u64, u64) {
        TieredConnector::take_metrics(self)
    }
}
