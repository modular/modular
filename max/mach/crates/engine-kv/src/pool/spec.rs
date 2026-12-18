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
//! Leaf and KV-spec types: the only input the pool sees.
//!
//! These are the pool's own mirrors of the scheduler-facing declarations that
//! live in `engine-core`: `pool` never imports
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
    /// Request-private: the window is rebuilt on a shared prefix hit, so its
    /// pages stay out of the prefix cache and every tier (host, disk, dKV).
    Private,
    /// A drafter's window (a `DSpark` draft's). The drafter reads it only from
    /// the prompt end on, so a prefix hit needs only the part of the window
    /// ending at the prompt end that lies below the hit, and none when the
    /// prompt ends a window or more past it. The draft's KV at a position is
    /// a function of the target's state there, so a hit that lacks any of
    /// those pages stops at the first one missing and the forward recomputes
    /// them exactly. The pool keeps only each request's prompt-end window,
    /// `Default` until a later request moves past it, and its generation-end
    /// window, `Demoted`; no tier (host, disk, dKV) holds its pages. The name
    /// follows the artifact's `replayed_window` record: the pool never
    /// replays this window below a hit.
    Replayed,
}

/// What a recurrent leaf holds at a page boundary a prefill forward runs
/// past, as the artifact's region declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InForwardCheckpoint {
    /// Nothing the pool can publish: only a forward that ends there does.
    None,
    /// An empty state (GLM-5.3-Flash's indexer tail ring), so a zeroed page
    /// is the leaf's rung there.
    EmptyAtPageBoundary,
    /// The graph writes the state into the rows the step names
    /// (`checkpoint_row_ids`) at offsets that are multiples of
    /// `granularity` tokens, up to `slots` per row.
    Written { granularity: u32, slots: u32 },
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
    /// reads the leaf (a pipeline coordinator's pool). `checkpoint` is what
    /// the leaf holds at a page boundary inside a forward.
    Recurrent {
        rows: Option<RowTable>,
        couple: Option<CoupleId>,
        checkpoint: InForwardCheckpoint,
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

    /// The leaf's pages go to the prefix cache.
    #[must_use]
    pub fn cacheable(self) -> bool {
        match self {
            LeafClass::Full { caching, .. } | LeafClass::Window { caching, .. } => {
                caching != Caching::Private
            }
            LeafClass::Recurrent { .. } => true,
            LeafClass::Scratch { .. } | LeafClass::PagedScratch { .. } | LeafClass::Embedding => {
                false
            }
        }
    }

    /// The leaf's pages go to the tiers too: every cacheable leaf but a
    /// replayed window, which the device keeps alone.
    #[must_use]
    pub fn tiered(self) -> bool {
        self.cacheable() && !self.replayed_window()
    }

    /// A drafter's window, whose prefix hit needs only the pages the drafter
    /// reads from the prompt end on ([`Caching::Replayed`]).
    #[must_use]
    pub fn replayed_window(self) -> bool {
        matches!(
            self,
            LeafClass::Window {
                caching: Caching::Replayed,
                ..
            }
        )
    }

    /// A request-private window, which a shared prefix hit rebuilds by
    /// replaying the tokens below the hit ([`Caching::Private`]).
    #[must_use]
    pub fn private_pages(self) -> bool {
        matches!(
            self,
            LeafClass::Window {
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

    /// What a recurrent leaf holds at a page boundary inside a forward;
    /// [`InForwardCheckpoint::None`] for every other leaf.
    #[must_use]
    pub fn checkpoint(self) -> InForwardCheckpoint {
        match self {
            LeafClass::Recurrent { checkpoint, .. } => checkpoint,
            _ => InForwardCheckpoint::None,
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
    /// runtime input.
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
    /// Also the cap on seated requests.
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
    #[error(
        "leaf {0:?}: a full leaf is shared, since only a window can be request-private or \
         replayed"
    )]
    PrivateOrReplayedFullLeaf(&'static str),
    #[error(
        "leaves {0:?} and {1:?}: replaying a window below a hit would advance the recurrent \
         state the hit restored"
    )]
    PrivateWindowBesideRecurrent(&'static str, &'static str),
    #[error(
        "leaves {0:?} and {1:?}: a private window's replay below a hit would write the \
         replayed window's pages there"
    )]
    ReplayedWindowBesidePrivateWindow(&'static str, &'static str),
    #[error(
        "leaves {0:?} and {1:?}: one recurrent group's leaves both have and lack a state the \
         forward writes at a page boundary inside it"
    )]
    MixedGroupCheckpoints(&'static str, &'static str),
    #[error(
        "leaves {0:?} and {1:?}: one recurrent group writes checkpoints inside a forward and \
         another does not, so the pool would cut every forward anyway"
    )]
    MixedPlanCheckpoints(&'static str, &'static str),
    #[error("leaf {0:?}: checkpoints every {1} tokens, which does not divide a {2}-token page")]
    CheckpointGranularity(&'static str, u32, u32),
    #[error("leaf {0:?}: written checkpoints need at least one checkpoint slot")]
    NoCheckpointSlots(&'static str),
    #[error("leaves {0:?} and {1:?}: written with {2} and {3} checkpoint slots")]
    CheckpointSlotsDisagree(&'static str, &'static str, u32, u32),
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
            if let LeafClass::Full { caching, .. } = leaf.class
                && caching != Caching::Shared
            {
                return Err(SpecError::PrivateOrReplayedFullLeaf(leaf.name));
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
        self.check_private_windows()?;
        self.check_checkpoints()
    }

    /// Refuses in-forward checkpoints the pool cannot publish: a written
    /// granularity a page is not a multiple of, or a group in which a leaf
    /// writes its state at a boundary and another has nothing to publish
    /// there. Every group writes them or none does, so one plan-wide answer
    /// decides whether a forward checkpoints inside.
    fn check_checkpoints(&self) -> Result<(), SpecError> {
        let rec = || {
            self.leaves
                .iter()
                .filter(|l| l.class.kind() == LeafKind::Recurrent)
        };
        let mut slots: Option<(&LeafSpec, u32)> = None;
        for l in rec() {
            let InForwardCheckpoint::Written {
                granularity,
                slots: n,
            } = l.class.checkpoint()
            else {
                continue;
            };
            if granularity == 0 || !self.page_size.is_multiple_of(granularity) {
                return Err(SpecError::CheckpointGranularity(
                    l.name,
                    granularity,
                    self.page_size,
                ));
            }
            if n == 0 {
                return Err(SpecError::NoCheckpointSlots(l.name));
            }
            match slots {
                Some((o, m)) if m != n => {
                    return Err(SpecError::CheckpointSlotsDisagree(o.name, l.name, m, n));
                }
                _ => slots = Some((l, n)),
            }
        }
        let same_group = |a: &LeafSpec, b: &LeafSpec| {
            a.name == b.name || (a.class.couple().is_some() && a.class.couple() == b.class.couple())
        };
        let writes = |l: &LeafSpec| {
            rec().find(|o| {
                same_group(l, o)
                    && matches!(o.class.checkpoint(), InForwardCheckpoint::Written { .. })
            })
        };
        for l in rec() {
            match (writes(l), l.class.checkpoint()) {
                (Some(w), InForwardCheckpoint::None) => {
                    return Err(SpecError::MixedGroupCheckpoints(w.name, l.name));
                }
                (None, _) => {
                    if let Some((w, _)) = slots {
                        return Err(SpecError::MixedPlanCheckpoints(w.name, l.name));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Refuses a request-private window that its replay below the hit would
    /// break: one beside a recurrent leaf, whose state the replay would
    /// advance past the hit, or beside a replayed window, whose pages below
    /// the hit the replay would write.
    fn check_private_windows(&self) -> Result<(), SpecError> {
        let leaves = || self.leaves.iter();
        let Some(private) = leaves().find(|l| l.class.private_pages()) else {
            return Ok(());
        };
        if let Some(rec) = leaves().find(|l| l.class.kind() == LeafKind::Recurrent) {
            return Err(SpecError::PrivateWindowBesideRecurrent(
                private.name,
                rec.name,
            ));
        }
        if let Some(replayed) = leaves().find(|l| l.class.replayed_window()) {
            return Err(SpecError::ReplayedWindowBesidePrivateWindow(
                replayed.name,
                private.name,
            ));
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
/// `ceil((w - 1) / page)`, MAX's `blocks_in_window`.
#[must_use]
pub fn window_pages(window_tokens: u32, page_size: u32) -> u32 {
    window_tokens.saturating_sub(1).div_ceil(page_size)
}

/// Pages a window leaf reserves while a request runs: `window_pages + 1`
/// (the extra page is the one being filled).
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

        let private = leaf(
            "p",
            LeafClass::Full {
                group_index: 0,
                caching: Caching::Private,
                sparse_offload: false,
            },
        );
        assert_eq!(
            spec(vec![private]).validate(),
            Err(SpecError::PrivateOrReplayedFullLeaf("p"))
        );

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
        let replayed = leaf(
            "r",
            LeafClass::Window {
                tokens: NonZeroU32::new(64).expect("a nonzero window"),
                group_index: 1,
                caching: Caching::Replayed,
            },
        );
        // A private window's replay below a hit would write the replayed
        // window's pages there; beside a shared window a replayed one is fine.
        assert_eq!(
            spec(vec![window(32), replayed.clone()]).validate(),
            Err(SpecError::ReplayedWindowBesidePrivateWindow("r", "w"))
        );
        let shared = leaf(
            "s",
            LeafClass::Window {
                tokens: NonZeroU32::new(32).expect("a nonzero window"),
                group_index: 0,
                caching: Caching::Shared,
            },
        );
        assert_eq!(spec(vec![shared, replayed.clone()]).validate(), Ok(()));

        let rec = |name, pool| {
            leaf(
                name,
                LeafClass::Recurrent {
                    rows: Some(RowTable { pool, layers: 4 }),
                    couple: Some(CoupleId(0)),
                    checkpoint: InForwardCheckpoint::None,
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
        // Replaying a private window below a hit would advance the state the
        // hit restored. A replayed window's hit reads no page below its own,
        // so it sits beside recurrent state.
        assert_eq!(
            spec(vec![rec("conv", 0), rec("state", 1), window(32)]).validate(),
            Err(SpecError::PrivateWindowBesideRecurrent("w", "conv"))
        );
        assert_eq!(
            spec(vec![rec("conv", 0), rec("state", 1), replayed]).validate(),
            Ok(())
        );
    }

    /// The pool refuses at boot every in-forward checkpoint declaration it
    /// could not publish from.
    #[test]
    fn checkpoint_declarations_are_checked_at_boot() {
        use super::InForwardCheckpoint::{EmptyAtPageBoundary, None as Nothing, Written};
        let rec = |name, pool, couple: u16, checkpoint| {
            leaf(
                name,
                LeafClass::Recurrent {
                    rows: Some(RowTable { pool, layers: 4 }),
                    couple: Some(CoupleId(couple)),
                    checkpoint,
                },
            )
        };
        let written = |granularity, slots| Written { granularity, slots };
        let ok = spec(vec![
            rec("conv", 0, 0, written(1, 2)),
            rec("state", 1, 0, written(8, 2)),
            rec("tail", 2, 0, EmptyAtPageBoundary),
        ]);
        assert_eq!(ok.validate(), Ok(()));
        // A group that writes its tail ring's state nowhere.
        assert_eq!(
            spec(vec![
                rec("conv", 0, 0, written(8, 2)),
                rec("tail", 1, 0, Nothing)
            ])
            .validate(),
            Err(SpecError::MixedGroupCheckpoints("conv", "tail"))
        );
        // One group writes, the other would need the cut.
        assert_eq!(
            spec(vec![
                rec("a.conv", 0, 0, written(8, 2)),
                rec("a.state", 1, 0, written(8, 2)),
                rec("b.conv", 2, 1, Nothing),
                rec("b.state", 3, 1, Nothing),
            ])
            .validate(),
            Err(SpecError::MixedPlanCheckpoints("a.state", "b.conv"))
        );
        // 32-token chunks do not land on a 16-token page boundary.
        assert_eq!(
            spec(vec![
                rec("conv", 0, 0, written(32, 2)),
                rec("state", 1, 0, written(32, 2))
            ])
            .validate(),
            Err(SpecError::CheckpointGranularity("conv", 32, 16))
        );
        assert_eq!(
            spec(vec![
                rec("conv", 0, 0, written(8, 0)),
                rec("state", 1, 0, written(8, 0))
            ])
            .validate(),
            Err(SpecError::NoCheckpointSlots("conv"))
        );
        assert_eq!(
            spec(vec![
                rec("conv", 0, 0, written(8, 2)),
                rec("state", 1, 0, written(8, 1))
            ])
            .validate(),
            Err(SpecError::CheckpointSlotsDisagree("conv", "state", 2, 1))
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
