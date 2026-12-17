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
//! The in-process host (pinned DRAM) + disk KV tier for mach, over
//! `rust_kv`'s `kv_tier_connector`.
//!
//! One [`HostTierStore`] serves every replica of the unified cache: the pool
//! plans every load and save through the [`LeafStore`] seam (`engine-kv`,
//! design 4.1 to 4.4), and the connector moves the bytes — a host-tier
//! `JengaBlockPool` keyed by `(leaf, chain key)` with an optional slot-file
//! disk last level, and a copy engine that DMAs between it and each replica's
//! arenas on its own lanes. Nothing leaves the process, so there is no control
//! plane, no fabric and no heartbeat: a lookup is a local probe, and a load or
//! save is one copy batch.
//!
//! The mapping onto the connector is the whole of the store's job: mach's
//! per-leaf `LeafId` becomes the connector's dense leaf index, a little-page id
//! becomes a device block id, and the pool's `u64` chain key becomes the
//! connector's [`BlockHash`]. Recurrent leaves are served
//! (`LeafRecency::Recurrent`), every rung as it publishes, as dKV serves them
//! only under `--dkv-recurrent-state`: the pool's rungs are ordinary cached
//! pages, so a hybrid model can offload and reload its recurrent state through
//! this tier.
//!
//! [`HostTierStore`] is generic over the [`TierPlane`] it drives so its
//! mapping, post contract and handle state machine are unit-tested against a
//! fake; `TieredConnector` is the real plane. Building the real plane needs the
//! GPU driver runtime, so construction lives in [`layout`], which turns the
//! cache's `FabricLayout` plus plain pointers into the connector's inputs —
//! the same split as `engine-dkv`'s `fabric_glue` over its `DkvDeviceBuffers`.

pub mod layout;
pub mod offload_dir;
mod plane;
mod store;

pub use kv_tier_connector::{connector::LeafRecency, utils::BlockHash};
pub use layout::{
    DEFAULT_DISK_WORKERS, DEFAULT_ONLOAD_LANES, DRIVER_STAGING_CHUNK_BYTES, HostDevice,
    ReplicaShape, StagingGeometry, TierOptions, check_capacity, device_pool_bytes, leaf_recency,
    served_mask, staging_chunks, staging_geometry,
};
pub use offload_dir::OffloadDir;
pub use plane::{PlaneTransfer, TierPlane};
pub use store::HostTierStore;
