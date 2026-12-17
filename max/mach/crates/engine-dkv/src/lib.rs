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
//! Bridge between mach's KV cache and the external dKV cache connector.
//!
//! Converts a dependency-free description of mach's KV device buffers
//! ([`DkvDeviceBuffers`]) into the dKV connector's `ConnectorConfig`. The
//! connector links native `libnixl` and the `dkv-*` graph, so it is isolated
//! behind the `dkv` cargo feature; with the feature off (the default) this
//! crate depends only on `block-hash` and `sha2`, for [`kv_config_hash`].
//!
//! This crate owns its input ABI ([`DkvDeviceBuffers`] / [`DkvBlockOp`]) rather
//! than borrowing types from `engine-kv`: the descriptors mirror
//! `dkv_connector`'s `ShardBuffers`/`BufferUnit`, so they belong at this
//! boundary. The wiring layer (driver / KV connector worker) resolves mach's
//! `KVLayout` geometry plus the runtime's base device pointers into these
//! descriptors.
//!
//! Module layout (mirrors `dkv_connector`'s split): `config` holds the
//! dependency-free descriptors and `breaker` mach's own load-path bounds (both
//! always available); `bridge` / `groups` / `manager` / `connector` are the
//! `dkv`-gated connector plumbing (`groups` owns the per-group connector
//! fan-out, `manager` the runtime + lifecycle).

// Always compiled, so the state machine stays tested with the `dkv` feature
// off — where nothing but its own tests consumes it.
#[cfg_attr(not(feature = "dkv"), allow(dead_code))]
mod breaker;
pub use breaker::DkvLoadGuard;
#[cfg(feature = "dkv")]
pub(crate) use breaker::{Admission, BreakerCounters, LoadBreaker, LoadOutcome};

mod config;
#[cfg(feature = "dkv")]
pub use config::ArenaMemory;
pub use config::{
    DkvArena, DkvBlockOp, DkvBufferUnit, DkvByteRun, DkvControlPlane, DkvDeviceBuffers,
    DkvGroupBlockOps, DkvGroupBuffers, DkvGroupMirrors, DkvGroupTouchKeys, DkvLeafKind,
    DkvLeafUnit, DkvMirrorUnit, DkvShardBuffers, DkvShareGroup, DkvSlicedRead,
    RECENCY_FULL_SEQUENCE, RECENCY_RECURRENT, RECENCY_SLIDING_WINDOW,
};

mod kv_hash;
pub use kv_hash::{
    DcpHashInput, IdentityHashInput, KV_CONFIG_HASH_VERSION, KvConfigHashInput, LeafHashInput,
    canonical_form, kv_config_hash,
};

#[cfg(feature = "dkv")]
pub mod fabric_glue;

#[cfg(feature = "dkv")]
mod bridge;
#[cfg(feature = "dkv")]
pub use bridge::{
    DkvAgent, DkvTransfer, check_arena_bring_up, connect, share_groups, to_connector_config,
};

#[cfg(feature = "dkv")]
mod groups;
#[cfg(feature = "dkv")]
pub use groups::{dense_group_ids, group_recency};

#[cfg(feature = "dkv")]
mod manager;

#[cfg(feature = "dkv")]
pub use engine_kv::{
    ChainedStore, HandleState, LeafLookup, LeafPost, LeafStore, LeafTier, PostFailure, StoreHandle,
};

#[cfg(feature = "dkv")]
mod leaf_store;
#[cfg(feature = "dkv")]
pub use leaf_store::ConnectorStore;
