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
//! What a fabric (dKV, disaggregation) registers for the unified cache
//!.
//!
//! Every leaf's unit spans `[N - d_l, N + M*H)`, so the units of different
//! leaves overlap one another and `dkv-fabric` rejects a sub-range registered
//! before its container. A consumer therefore registers the whole arena first,
//! once per device and before any handshake, and only then builds per-leaf
//! connectors over leaf sub-ranges (the fabric no-ops those). This module
//! carries the plain data a consumer needs ([`FabricLayout`]: arena length and
//! one [`FabricLeaf`] per leaf, as offsets). A prefill/decode role registers
//! the arena one CUDA allocation at a time (`engine_disagg::NixlTransport`);
//! the dKV connector refuses NIXL transfers into an arena spanning several VMM
//! mappings itself and serves a co-located store without NIXL.

use engine_core::{Dtype, LeafDeclKind, LeafId};

use crate::{
    UnifiedKvCache,
    arena::ArenaLayout,
    artifact::{Derived, decl_kind},
    pool::{
        Plan,
        spec::{Caching, LeafClass},
    },
};

/// `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0` makes MLRT allocate each
/// buffer as one CUDA allocation instead of mapping a VMM arena granule by
/// granule.
pub const ENV_VMM: &str = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM";

/// One device's address range: what a fabric registers or a unit covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FabricRange {
    pub ptr: usize,
    pub len: usize,
}

/// One leaf's unit in the arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FabricLeaf {
    pub leaf: LeafId,
    pub name: String,
    pub kind: LeafDeclKind,
    pub carries_state: bool,
    /// Has a dKV unit: paged leaves except request-private ones, and, in
    /// [`UnifiedKvCache::fabric_layout_with_rungs`] only, a recurrent leaf
    /// whose rungs the pool publishes.
    pub cacheable: bool,
    /// One shard serves every device of the replica (MLA latent, indexer K):
    /// a single participating shard that is broadcast.
    pub replicated_across_tp: bool,
    /// Bytes between little pages, `stride_l`: the connector's block size. A
    /// padded leaf moves its pad with the page, so a save and a restore agree.
    pub page_bytes: u64,
    /// Bytes of one page that hold data, `d_l <= page_bytes`: accounting only.
    pub data_bytes: u64,
    /// `M * ratio_l`: little pages in the unit.
    pub blocks: u64,
    /// The unit's byte offset in the arena: 0, every leaf starts at the base.
    pub offset: u64,
    /// `blocks * page_bytes = M * H`, pad included.
    pub len: u64,
    /// Little pages per huge page.
    pub ratio: u32,
    /// Bytes of one row (one layer of a page), part of the layout fingerprint.
    pub row_bytes: u64,
    /// Rows one little page spans (layers for a row leaf, 1 for paged).
    pub rows_per_page: u32,
    pub dtype: Dtype,
    /// Window tokens for a window leaf, 0 otherwise.
    pub window_tokens: u32,
}

impl FabricLeaf {
    #[must_use]
    pub fn handoff_row(&self) -> bool {
        matches!(self.kind, LeafDeclKind::Recurrent)
            || (matches!(self.kind, LeafDeclKind::Scratch) && self.carries_state)
    }

    /// The window tokens of a window leaf.
    #[must_use]
    pub fn window(&self) -> Option<usize> {
        match self.kind {
            LeafDeclKind::Window { tokens } => Some(tokens as usize),
            _ => None,
        }
    }
}

/// The ranges of one device's arena, as offsets from its base.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FabricLayout {
    /// Bytes of the whole allocation.
    pub arena_len: u64,
    /// Tokens per KV page.
    pub page_size: u32,
    /// One per leaf, in leaf-id order.
    pub leaves: Vec<FabricLeaf>,
}

impl FabricLayout {
    /// The leaves a prefill/decode transfer moves, as `(index, leaf)` in
    /// transfer-group order: the paged leaves, then each per-request row a
    /// hand-off carries.
    pub fn transfer_leaves(&self) -> impl Iterator<Item = (usize, &FabricLeaf)> {
        let paged =
            self.leaves.iter().enumerate().filter(|(_, l)| {
                matches!(l.kind, LeafDeclKind::Full | LeafDeclKind::Window { .. })
            });
        let rows = self
            .leaves
            .iter()
            .enumerate()
            .filter(|(_, l)| l.handoff_row());
        paged.chain(rows)
    }

    /// Build from the arena layout and the derived leaves, with no unit for a
    /// recurrent leaf.
    #[must_use]
    pub fn new(layout: &ArenaLayout, derived: &Derived, plan: &Plan) -> Self {
        Self::build(layout, derived, plan, false)
    }

    /// [`new`](Self::new), with a unit for each recurrent leaf whose rungs the
    /// pool publishes when `rungs` is set.
    fn build(layout: &ArenaLayout, derived: &Derived, plan: &Plan, rungs: bool) -> Self {
        let leaves = layout
            .leaves
            .iter()
            .zip(&derived.leaves)
            .enumerate()
            .map(|(i, (range, dev))| {
                let leaf = &plan.leaves[i];
                let kind = decl_kind(leaf.class.kind());
                // The pages this plan backs, not the extent the views span: a
                // cache sized in place over a reservation views the whole
                // reference arena, of which only the plan's pool is backed.
                let len = (plan.block_count(leaf.id) * range.stride).min(range.len);
                FabricLeaf {
                    leaf: range.leaf,
                    name: leaf.name.to_owned(),
                    kind,
                    carries_state: leaf.class.carries_state(),
                    // A scratch page is one request's for its whole life and
                    // an embedding page is keyed by content, not by prefix:
                    // neither is a dKV unit. A recurrent leaf is one only
                    // when asked, and only where rungs publish.
                    cacheable: match leaf.class {
                        LeafClass::Full { caching, .. } | LeafClass::Window { caching, .. } => {
                            caching == Caching::Shared
                        }
                        LeafClass::Recurrent { .. } => rungs && plan.prefix_caching,
                        LeafClass::Scratch { .. }
                        | LeafClass::PagedScratch { .. }
                        | LeafClass::Embedding => false,
                    },
                    replicated_across_tp: leaf.replicated_across_tp,
                    page_bytes: range.stride,
                    data_bytes: dev.page_bytes,
                    blocks: len / range.stride.max(1),
                    offset: range.offset,
                    len,
                    ratio: leaf.ratio,
                    row_bytes: plan.layout.as_ref().map_or(0, |l| l.leaves[i].row_bytes),
                    rows_per_page: dev.rows_per_page,
                    dtype: dev.dtype,
                    window_tokens: match kind {
                        LeafDeclKind::Window { tokens } => tokens,
                        _ => 0,
                    },
                }
            })
            .collect();
        Self {
            // The backed pool; the same as the allocation unless the cache was
            // sized in place inside a larger reservation.
            arena_len: layout.pool_bytes.min(layout.total_bytes),
            page_size: plan.page_size,
            leaves,
        }
    }

    /// The whole arena whose base on a device is `base`.
    #[must_use]
    pub fn arena(&self, base: usize) -> FabricRange {
        FabricRange {
            ptr: base,
            len: to_usize(self.arena_len),
        }
    }

    /// Leaf `i`'s unit on a device whose arena base is `base`:
    /// `ptr = arena_base + offset`, `len = leaf bytes`.
    #[must_use]
    pub fn leaf_unit(&self, i: usize, base: usize) -> FabricRange {
        let l = &self.leaves[i];
        FabricRange {
            ptr: base + to_usize(l.offset),
            len: to_usize(l.len),
        }
    }

    /// Leaves with dKV units.
    pub fn cacheable(&self) -> impl Iterator<Item = (usize, &FabricLeaf)> {
        self.leaves.iter().enumerate().filter(|(_, l)| l.cacheable)
    }
}

fn to_usize(v: u64) -> usize {
    usize::try_from(v).expect("fits usize")
}

/// Why a fabric cannot register the arena.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ArenaRegistrationError {
    #[error(
        "arena layouts need the engine's shared NIXL fabric: without it each leaf's units would \
         be registered in an agent of their own and overlap one another; start the fabric \
         (disaggregation role or the shared dKV fabric) or turn dKV off"
    )]
    NoFabric,
}

impl UnifiedKvCache {
    /// The arena and leaf ranges a fabric registers (arena first, then the
    /// overlapping leaf units). Offsets are per device; the caller adds each
    /// device's arena base (`rt.tensor_data(arena_tensor(d))`).
    #[must_use]
    pub fn fabric_layout(&self) -> FabricLayout {
        FabricLayout::new(self.arena_layout(), self.derived(), self.plan())
    }

    /// [`fabric_layout`](Self::fabric_layout) with a unit for each recurrent
    /// leaf whose rungs the pool publishes, for a dKV that holds them. Only on
    /// request: the units change the share's `kv_config_hash`, a rung block
    /// can be tens of MB, and dKV sizes its reserve floors (and an arena
    /// share its page) from every block.
    #[must_use]
    pub fn fabric_layout_with_rungs(&self) -> FabricLayout {
        FabricLayout::build(self.arena_layout(), self.derived(), self.plan(), true)
    }
}
