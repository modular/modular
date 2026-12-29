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
//! The unified Jenga-style KV memory manager for mach.
//!
//! [`pool`] is the pure, sans-IO bookkeeping: geometry planner, page pool,
//! per-kind policies, prefix index, eviction, request lifecycle, recurrent
//! rungs, speculative scratch and tier planning. It has no FFI, `engine-core`
//! or Tokio imports and builds with `--no-default-features`.
//!
//! The modules below it are the device adapter behind the default `device`
//! feature: [`UnifiedKvCache`], the KV cache the scheduler and executor share,
//! wraps the pool (one arena allocation per device, leaf views into it,
//! per-step inputs), with the derivation of the pool's spec from a pipeline
//! artifact's KV layout ([`artifact`]), the fabric layout dKV and
//! disaggregation register ([`fabric`]), the per-leaf tier over a
//! [`LeafStore`] ([`leaf_tier`]), and the kernel partition math
//! ([`dispatch`]).

pub mod pool;

#[cfg(feature = "device")]
pub mod arena;
#[cfg(feature = "device")]
pub mod artifact;
#[cfg(feature = "device")]
pub mod attn_dispatch;
#[cfg(feature = "device")]
pub mod dispatch;
#[cfg(feature = "device")]
pub mod fabric;
#[cfg(feature = "device")]
pub mod gather_store;
#[cfg(feature = "device")]
pub mod kv_tree;
#[cfg(feature = "device")]
pub mod layout;
#[cfg(feature = "device")]
pub mod leaf_tier;
#[cfg(feature = "device")]
pub mod manager;
#[cfg(feature = "device")]
mod queued;
#[cfg(feature = "device")]
mod step;
#[cfg(feature = "device")]
mod step_reuse;
#[cfg(feature = "device")]
pub mod test_util;
#[cfg(feature = "device")]
pub mod tier;
#[cfg(feature = "device")]
pub mod transfer;

#[cfg(feature = "device")]
pub use artifact::{InputSource, KvInput, LayoutBounds};
#[cfg(feature = "device")]
pub use dispatch::{
    AttentionGeometry, Drafts, PartitionCounts, staged_num_partitions, try_staged_num_partitions,
};
#[cfg(feature = "device")]
pub use fabric::{ArenaRegistrationError, FabricLayout, FabricLeaf, FabricRange};
#[cfg(feature = "device")]
pub use gather_store::{GatherEvent, GatherObserver, GatherOutcome, GatherPart, GatherStore};
#[cfg(feature = "device")]
pub use kv_tree::{AttnKey, BatchCharacteristics, CacheLeaf, KvNode, KvTree, MultiAttnKey};
#[cfg(feature = "device")]
pub use layout::{KVGroupLayout, KVLayout, KVScaleLayout, LayerSlice, SliceSpan};
#[cfg(feature = "device")]
pub use leaf_tier::{
    AnsweredLookup, ChainedStore, HandleState, INLINE_LOOKUP_HASHES, LeafLookup, LeafPost,
    LeafStore, LeafTier, PendingLookup, PostFailure, ShareSet, StoreHandle, TierLookup,
    post_leaves_in_turn,
};
#[cfg(feature = "device")]
pub use manager::{PrefixStart, UnifiedKvCache};
pub use pool::RungSaves;
#[cfg(feature = "device")]
pub use queued::{PrefixAsk, PrefixView, PrefixViews, QueuedHitStats};
#[cfg(feature = "device")]
pub use step::{RowRecords, engine_stats};
#[cfg(feature = "device")]
pub use tier::{TierCompletion, TouchSources, WritebackHolds};
#[cfg(feature = "device")]
pub use transfer::{
    DkvSource, ExportSnapshot, GroupPages, ImportTargets, KvTransferConnector, PageOrigin,
    TransferPoll,
};
