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
//! The values a [`LeafTier`](crate::LeafTier) reports back to the unified
//! cache.

use std::sync::Arc;

use crate::{
    DkvSource,
    pool::{LeafId, LoadId, SaveId},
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
