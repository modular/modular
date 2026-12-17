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
//! Prefill/decode disaggregation for Mach: the KV handle an export mints, the
//! transfer connector that holds and reads pages through it, and the
//! transports that move the bytes. A disaggregated encoder's embedding rows
//! move over the same transports, under the media handle and its lease book.
//! See `max/mach/docs/disaggregation.md`.

pub mod connector;
pub mod handle;
pub mod landing;
pub mod layout;
pub mod leaf_export;
pub mod media;
pub mod media_import;
#[cfg(feature = "nixl")]
pub mod nixl;
pub mod notice;
pub mod pipeline;
mod post;
pub mod transport;

pub use connector::{Clock, ConnectorSetup, DisaggConnector, SystemClock};
pub use handle::{KvHandle, MAX_HANDLE_BYTES, SCHEMA_VERSION};
pub use layout::{ArenaRange, GroupTransferLayout, TransferLayout, compat_digest};
pub use leaf_export::{LeafConnector, LeafExports, LeafLayout, snapshot_from_export};
pub use media::{LeaseBook, LeaseOutcome, MAX_MEDIA_HANDLE_BYTES, MediaHandle};
#[cfg(feature = "nixl")]
pub use nixl::NixlTransport;
pub use transport::{
    Desc, KvTransport, LocalRegion, LoopbackFabric, LoopbackTransport, MemKind, PeerId, PeerSpec,
    ReadMemory, ReadOptions, ReadPart, TrafficClass, TransferId, TransferState,
};
