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
//! Leaf and KV-spec types: the only input the pool sees (design 3.3).
//!
//! These are the pool's own mirrors of the scheduler-facing declarations that
//! live in `engine-core` (design decision I1): `pool` never imports
//! `engine-core`, and the device adapter converts between the two sets.

use std::num::NonZeroU32;

use smallvec::SmallVec;
use thiserror::Error;

/// Index of a leaf in [`KvSpec::leaves`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LeafId(pub u16);

impl LeafId {
    /// The leaf as an index into per-leaf tables.
    #[must_use]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    /// The leaf's bit in a [`LeafMask`].
    #[must_use]
    pub fn bit(self) -> LeafMask {
        1u64 << self.0
    }
}

/// One bit per leaf (at most [`MAX_LEAVES`]).
pub type LeafMask = u64;

/// Leaves per spec: bounded by the width of [`LeafMask`].
pub const MAX_LEAVES: usize = 64;

/// A little page of one leaf. `LittleId(0)` is no leaf's live page: it is the
/// null page of the leaf pinning huge page 0 and lies outside every other
/// leaf's pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct LittleId(pub u32);

impl LittleId {
    /// An empty slot, never allocated. Device tables hold the leaf's own null
    /// page in its place ([`super::Plan::null_id`]).
    pub const NULL: LittleId = LittleId(0);

    #[must_use]
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// A request id, as the scheduler names it. Opaque to the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ReqId(pub u64);

/// What a leaf holds and therefore how it is demanded, reclaimed and hit:
/// the tag of a [`LeafClass`], for the many sites that need only that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafKind {
    /// Full attention: every page of the sequence stays resident.
    Full,
    /// Sliding window of `tokens`: pages older than the window are reclaimed.
    Window { tokens: u32 },
    /// Recurrent conv or state: one live page per request plus checkpoints.
    Recurrent,
    /// Per-request scratch (spec shadow, spec ring): never cached or hashed.
    Scratch,
    /// Image embedding rows shared across requests by an i64 content key:
    /// never prefix-hashed, and its page is sized down from the huge page
    /// the other leaves set rather than pushing that page up.
    Embedding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafRole {
    Target,
    Draft,
}

/// Whether a page is zeroed when a request takes it: a scratch leaf's page
/// at admission, and every page a paged leaf allocates fresh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScratchInit {
    /// The graph writes before it reads.
    None,
    /// The graph may read first: emit a zero op for each page taken fresh
    /// (never for a hit or a landing page, which hold content).
    Zero,
}

/// How the compiled graph addresses the leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafBinding {
    /// A paged tensor with a per-group lookup table.
    Paged { group_index: u32 },
    /// A pooled row table: `row(id, layer) = id * layers + layer`.
    RecurrentRows { pool: u32, layers: u32 },
    /// Not a graph input: the leaf has no lookup table and no row table, so
    /// the pool never publishes one for it.
    Unbound,
}

/// A pooled row table: `row(id, layer) = id * layers + layer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowTable {
    pub pool: u32,
    pub layers: u32,
}

/// Leaves allocated, freed, published and evicted together (conv + state).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CoupleId(pub u16);

/// Whether a paged attention leaf shares its pages through the prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Caching {
    /// Published to the prefix cache and every tier.
    Shared,
    /// Kept out of the prefix cache (a pipeline prefill's draft leaf).
    Uncached,
    /// Request-private: the window is rebuilt on a shared prefix hit, so its
    /// pages stay out of the prefix cache and every tier (host, disk, dKV).
    Private,
}

/// A leaf's kind together with the addressing, caching and coupling that
/// kind allows: each variant carries only the fields that apply to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafClass {
    /// Full attention, paged through group `group_index`'s lookup table.
    /// `sparse_offload`: the leaf may hand its complete pages to the engine's
    /// pinned host mirror, keeping only the rows the indexer selects hot
    /// resident (Hybrid `HiSparse`); at most one leaf does.
    Full {
        group_index: u32,
        caching: Caching,
        sparse_offload: bool,
    },
    /// Sliding window of `tokens`, paged through group `group_index`.
    Window {
        tokens: NonZeroU32,
        group_index: u32,
        caching: Caching,
    },
    /// Recurrent conv or state, one live page per request plus checkpoints:
    /// always cacheable and state-carrying. `rows` is `None` where no graph
    /// reads the leaf (a pipeline coordinator's pool).
    Recurrent {
        rows: Option<RowTable>,
        couple: Option<CoupleId>,
    },
    /// Per-request scratch rows (the spec shadows): never cached. `rows` as
    /// for [`LeafClass::Recurrent`].
    Scratch {
        rows: Option<RowTable>,
        carries_state: bool,
    },
    /// A paged scratch record its own kernels address through LUT column zero
    /// (V4.1's compressor-state ring: one block a request, its slots
    /// `block * ring_rows + position % ring_rows`): never cached, carries
    /// state.
    PagedScratch { group_index: u32 },
    /// Image embedding rows keyed by content: not a graph input, never
    /// cached, coupled or state-carrying.
    Embedding,
}

impl LeafClass {
    #[must_use]
    pub fn kind(self) -> LeafKind {
        match self {
            LeafClass::Full { .. } => LeafKind::Full,
            LeafClass::Window { tokens, .. } => LeafKind::Window {
                tokens: tokens.get(),
            },
            LeafClass::Recurrent { .. } => LeafKind::Recurrent,
            LeafClass::Scratch { .. } | LeafClass::PagedScratch { .. } => LeafKind::Scratch,
            LeafClass::Embedding => LeafKind::Embedding,
        }
    }

    #[must_use]
    pub fn binding(self) -> LeafBinding {
        match self {
            LeafClass::Full { group_index, .. }
            | LeafClass::Window { group_index, .. }
            | LeafClass::PagedScratch { group_index } => LeafBinding::Paged { group_index },
            LeafClass::Recurrent { rows, .. } | LeafClass::Scratch { rows, .. } => rows
                .map_or(LeafBinding::Unbound, |RowTable { pool, layers }| {
                    LeafBinding::RecurrentRows { pool, layers }
                }),
            LeafClass::Embedding => LeafBinding::Unbound,
        }
    }

    /// True when a row's bytes are needed by the next forward.
    #[must_use]
    pub fn carries_state(self) -> bool {
        match self {
            LeafClass::Recurrent { .. } | LeafClass::PagedScratch { .. } => true,
            LeafClass::Scratch { carries_state, .. } => carries_state,
            LeafClass::Full { .. } | LeafClass::Window { .. } | LeafClass::Embedding => false,
        }
    }

    /// The leaf's pages go to the prefix cache and its tiers.
    #[must_use]
    pub fn cacheable(self) -> bool {
        match self {
            LeafClass::Full { caching, .. } | LeafClass::Window { caching, .. } => {
                caching == Caching::Shared
            }
            LeafClass::Recurrent { .. } => true,
            LeafClass::Scratch { .. } | LeafClass::PagedScratch { .. } | LeafClass::Embedding => {
                false
            }
        }
    }

    /// Rebuild this paged leaf on a shared prefix hit ([`Caching::Private`]).
    #[must_use]
    pub fn private_pages(self) -> bool {
        matches!(
            self,
            LeafClass::Full {
                caching: Caching::Private,
                ..
            } | LeafClass::Window {
                caching: Caching::Private,
                ..
            }
        )
    }

    #[must_use]
    pub fn sparse_offload(self) -> bool {
        matches!(
            self,
            LeafClass::Full {
                sparse_offload: true,
                ..
            }
        )
    }

    #[must_use]
    pub fn couple(self) -> Option<CoupleId> {
        match self {
            LeafClass::Recurrent { couple, .. } => couple,
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafSpec {
    /// Diagnostic name: "g0.global", "rec.conv", ...
    pub name: &'static str,
    pub class: LeafClass,
    pub role: LeafRole,
    /// Scratch leaves, and paged leaves whose writer can skip positions
    /// (the spec drafter's).
    pub scratch_init: ScratchInit,
    /// One little page on one device.
    pub data_bytes: u64,
    /// Addressing granularity (kernel row or state row).
    pub row_bytes: u64,
    /// At least 16; `data_bytes` must already be a multiple.
    pub align_bytes: u64,
    /// The bytes a padded page stride must be a multiple of, or `None` for a
    /// leaf that must stay packed. The planner may pad such a leaf's pages --
    /// a few percent each -- onto a divisor of a smaller huge page, which is
    /// how a leaf whose raw data imports a large prime (a 528-byte MXFP8
    /// record's 11, a 68-byte MXFP4 key's 17) keeps the huge page tractable.
    /// A leaf that declares one has kernels that take the page stride as a
    /// runtime input. MAX's `KVLeafRegion.stride_alignment`, kv-core's
    /// `CachePage::stride_alignment`.
    pub stride_alignment: Option<u64>,
    /// MLA latent, indexer K, wide-TP heads: one shard serves all.
    pub replicated_across_tp: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSpec {
    /// Tokens per page, uniform across leaves.
    pub page_size: u32,
    pub leaves: SmallVec<[LeafSpec; 8]>,
    pub max_seq_len: u32,
    /// Also the cap on seated requests (design 3.12).
    pub max_batch_size: u32,
    pub prefix_caching: bool,
    pub dp_degree: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SpecError {
    #[error("page_size must be nonzero")]
    ZeroPageSize,
    #[error("max_batch_size must be nonzero")]
    ZeroBatch,
    #[error("max_seq_len must be nonzero")]
    ZeroSeqLen,
    #[error("a spec holds at most {MAX_LEAVES} leaves, got {0}")]
    TooManyLeaves(usize),
    #[error("leaf {0:?}: zero data_bytes, row_bytes or align_bytes")]
    ZeroBytes(&'static str),
    #[error("duplicate leaf name {0:?}")]
    DuplicateName(&'static str),
    #[error("couple {0:?} has a single member")]
    BadCouple(CoupleId),
    #[error("leaves {0:?} and {1:?}: only one leaf may set sparse_offload")]
    MultipleSparseOffload(&'static str, &'static str),
}

impl KvSpec {
    /// Structural validation (byte-level constraints are the planner's).
    pub fn validate(&self) -> Result<(), SpecError> {
        if self.page_size == 0 {
            return Err(SpecError::ZeroPageSize);
        }
        if self.max_batch_size == 0 {
            return Err(SpecError::ZeroBatch);
        }
        if self.max_seq_len == 0 {
            return Err(SpecError::ZeroSeqLen);
        }
        if self.leaves.len() > MAX_LEAVES {
            return Err(SpecError::TooManyLeaves(self.leaves.len()));
        }
        let mut sparse: Option<&LeafSpec> = None;
        for (i, leaf) in self.leaves.iter().enumerate() {
            if leaf.class.sparse_offload() {
                // Only one leaf may: the engine's host table is a single
                // request's sparse leaf.
                if let Some(other) = sparse {
                    return Err(SpecError::MultipleSparseOffload(other.name, leaf.name));
                }
                sparse = Some(leaf);
            }
            if leaf.data_bytes == 0 || leaf.row_bytes == 0 || leaf.align_bytes == 0 {
                return Err(SpecError::ZeroBytes(leaf.name));
            }
            if self.leaves[..i].iter().any(|o| o.name == leaf.name) {
                return Err(SpecError::DuplicateName(leaf.name));
            }
            if let Some(c) = leaf.class.couple()
                && self
                    .leaves
                    .iter()
                    .filter(|o| o.class.couple() == Some(c))
                    .count()
                    < 2
            {
                return Err(SpecError::BadCouple(c));
            }
        }
        Ok(())
    }

    /// Leaf ids in spec order.
    pub fn leaf_ids(&self) -> impl Iterator<Item = LeafId> + use<> {
        let n = u16::try_from(self.leaves.len()).unwrap_or(u16::MAX);
        (0..n).map(LeafId)
    }
}

/// Pages a window leaf must keep resident to serve an endpoint:
/// `ceil((w - 1) / page)`, MAX's `blocks_in_window` (design 3.7, 3.8).
#[must_use]
pub fn window_pages(window_tokens: u32, page_size: u32) -> u32 {
    window_tokens.saturating_sub(1).div_ceil(page_size)
}

/// Pages a window leaf reserves while a request runs: `window_pages + 1`
/// (the extra page is the one being filled). The Rust kv-core planner
/// under-reserves by one.
#[must_use]
pub fn window_reservation(window_tokens: u32, page_size: u32) -> u32 {
    window_pages(window_tokens, page_size) + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(name: &'static str, class: LeafClass) -> LeafSpec {
        LeafSpec {
            name,
            class,
            role: LeafRole::Target,
            scratch_init: ScratchInit::None,
            data_bytes: 65536,
            row_bytes: 4096,
            align_bytes: 16,
            stride_alignment: None,
            replicated_across_tp: false,
        }
    }

    fn full(name: &'static str, group_index: u32, sparse_offload: bool) -> LeafSpec {
        leaf(
            name,
            LeafClass::Full {
                group_index,
                caching: Caching::Shared,
                sparse_offload,
            },
        )
    }

    fn spec(leaves: Vec<LeafSpec>) -> KvSpec {
        KvSpec {
            page_size: 16,
            leaves: leaves.into_iter().collect(),
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            dp_degree: 1,
        }
    }

    #[test]
    fn window_reservation_is_one_more_than_window_pages() {
        // 1024-token window, 16-token pages: 1023 tokens need 64 pages.
        assert_eq!(window_pages(1024, 16), 64);
        assert_eq!(window_reservation(1024, 16), 65);
        // Exactly divisible windows still need the extra page: w - 1 rounds up.
        assert_eq!(window_pages(1025, 16), 64);
        assert_eq!(window_reservation(1025, 16), 65);
        assert_eq!(window_pages(1, 16), 0);
        assert_eq!(window_reservation(1, 16), 1);
    }

    #[test]
    fn valid_spec_passes() {
        let s = spec(vec![full("a", 0, false), leaf("img", LeafClass::Embedding)]);
        assert_eq!(s.validate(), Ok(()));
    }

    #[test]
    fn structural_errors_are_named() {
        let mut s = spec(vec![full("a", 0, false)]);
        s.page_size = 0;
        assert_eq!(s.validate(), Err(SpecError::ZeroPageSize));

        let s = spec(vec![full("a", 0, false), full("a", 1, false)]);
        assert_eq!(s.validate(), Err(SpecError::DuplicateName("a")));

        let window = |tokens| {
            leaf(
                "w",
                LeafClass::Window {
                    tokens: NonZeroU32::new(tokens).expect("a nonzero window"),
                    group_index: 0,
                    caching: Caching::Private,
                },
            )
        };
        assert_eq!(spec(vec![window(32)]).validate(), Ok(()));

        let rec = |name, pool| {
            leaf(
                name,
                LeafClass::Recurrent {
                    rows: Some(RowTable { pool, layers: 4 }),
                    couple: Some(CoupleId(0)),
                },
            )
        };
        assert_eq!(
            spec(vec![rec("conv", 0)]).validate(),
            Err(SpecError::BadCouple(CoupleId(0)))
        );
        assert_eq!(
            spec(vec![rec("conv", 0), rec("state", 1)]).validate(),
            Ok(())
        );
    }

    #[test]
    fn at_most_one_leaf_may_carry_sparse_offload() {
        let sparse = full("s", 0, true);
        assert_eq!(spec(vec![sparse.clone()]).validate(), Ok(()));
        assert_eq!(
            spec(vec![sparse, full("s2", 1, true)]).validate(),
            Err(SpecError::MultipleSparseOffload("s", "s2"))
        );
    }

    #[test]
    fn leaf_mask_bits_are_distinct() {
        assert_eq!(LeafId(0).bit(), 1);
        assert_eq!(LeafId(5).bit(), 32);
    }
}
