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
//! The media handle: what a disaggregated encoder hands the engine that reads
//! one image's embedding rows, and the lease book that holds those rows until
//! the reader is done with them.
//!
//! A sibling of [`crate::KvHandle`], not a variant of it: a media item has no
//! tokens, groups or pages for the KV reader's checks to hold it to. It reuses
//! [`DeviceAgent`], which [`crate::PeerSpec`] takes as is, the integrity
//! trailer's framing and the notice grammar ([`crate::notice`]). Opaque to
//! everything but this crate, for the reason the KV handle is: a schema change
//! then reaches neither the router nor the wire protocol.
//!
//! The trailer is an xxh3-64 seeded with a media-only constant, so neither
//! handle's checked decode accepts the other's bytes.

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use prost::{Enumeration, Message};

use crate::{handle::DeviceAgent, notice};

/// Version of the media handle schema. A reader refuses any other.
pub const MEDIA_SCHEMA_VERSION: u32 = 1;

/// The largest media handle a reader accepts.
pub const MAX_MEDIA_HANDLE_BYTES: usize = 1 << 20;

/// `bf16` rows, the only kind an encoder serves.
pub const DTYPE_BF16: u32 = 1;

const CHECKSUM_BYTES: usize = 8;

/// Seeds the trailer, so a KV handle's unseeded trailer never matches.
const MEDIA_TRAILER_SEED: u64 = 0x6d65_6469_612f_0001;

/// One image's rows, leased by an encoder.
#[derive(Clone, PartialEq, Message)]
pub struct MediaHandle {
    #[prost(uint32, tag = "1")]
    pub schema_version: u32,
    /// Per-process id of the encoder; a restart mints a new one.
    #[prost(bytes = "vec", tag = "2")]
    pub source_instance: Vec<u8>,
    /// The encoder's transport backend, which the reader's must equal.
    #[prost(string, tag = "3")]
    pub backend: String,
    /// The encoder's agents; one for `mach-encoder`.
    #[prost(message, repeated, tag = "4")]
    pub devices: Vec<DeviceAgent>,
    /// The encoder's id for the lease holding these rows.
    #[prost(uint64, tag = "5")]
    pub lease_id: u64,
    /// When the encoder drops the lease, on its own wall clock.
    #[prost(uint64, tag = "6")]
    pub lease_deadline_unix_ms: u64,
    /// The vision compatibility digest (`engine_core::vision_compat`).
    #[prost(bytes = "vec", tag = "7")]
    pub compat_digest: Vec<u8>,
    #[prost(int64, tag = "8")]
    pub content_key: i64,
    #[prost(uint64, tag = "9")]
    pub rows: u64,
    #[prost(uint64, tag = "10")]
    pub hidden: u64,
    /// [`DTYPE_BF16`].
    #[prost(uint32, tag = "11")]
    pub dtype: u32,
    #[prost(message, optional, tag = "12")]
    pub region: Option<MediaRegion>,
}

/// Where the leased rows sit in the encoder's registered memory.
#[derive(Clone, Copy, PartialEq, Eq, Message)]
pub struct MediaRegion {
    #[prost(uint64, tag = "1")]
    pub addr: u64,
    #[prost(uint64, tag = "2")]
    pub len: u64,
    #[prost(enumeration = "MediaMemory", tag = "3")]
    pub mem: i32,
    /// Index into [`MediaHandle::devices`] of the agent that registered the
    /// rows. Host rows are addressed with `DRAM_DEVICE_ID` whatever it says.
    #[prost(uint32, tag = "4")]
    pub device: u32,
}

/// The memory a [`MediaRegion`] lies in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration)]
#[repr(i32)]
pub enum MediaMemory {
    Host = 0,
    Device = 1,
}

impl MediaHandle {
    /// The encoded message followed by its integrity trailer.
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut bytes = self.encode_to_vec();
        let checksum = xxhash_rust::xxh3::xxh3_64_with_seed(&bytes, MEDIA_TRAILER_SEED);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        bytes
    }

    /// Decode and check the size bound, the integrity trailer, the schema
    /// version and that a region is present.
    ///
    /// # Errors
    /// Why a reader must not trust the bytes.
    pub fn decode_checked(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_MEDIA_HANDLE_BYTES {
            return Err(format!(
                "{} bytes, over the {MAX_MEDIA_HANDLE_BYTES} byte bound",
                bytes.len()
            ));
        }
        let Some((message, checksum)) = bytes.split_last_chunk::<CHECKSUM_BYTES>() else {
            return Err(format!(
                "{} bytes, shorter than its integrity trailer",
                bytes.len()
            ));
        };
        if xxhash_rust::xxh3::xxh3_64_with_seed(message, MEDIA_TRAILER_SEED)
            != u64::from_le_bytes(*checksum)
        {
            return Err("the integrity trailer does not match a media handle's".to_owned());
        }
        let handle = Self::decode(message).map_err(|err| format!("undecodable: {err}"))?;
        if handle.schema_version != MEDIA_SCHEMA_VERSION {
            return Err(format!(
                "schema version {}, this engine reads {MEDIA_SCHEMA_VERSION}",
                handle.schema_version
            ));
        }
        if handle.region.is_none() {
            return Err("no region".to_owned());
        }
        Ok(handle)
    }
}

/// How a lease ended, in the vocabulary of `max.disagg.export_lease_outcome`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseOutcome {
    /// The reader's read carried a `read` notice.
    ReleasedRead,
    /// The reader gave up before reading.
    ReleasedDrop,
    /// The router settled the request's leases.
    ReleasedRpc,
    Expired,
}

impl LeaseOutcome {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ReleasedRead => "released_read",
            Self::ReleasedDrop => "released_drop",
            Self::ReleasedRpc => "released_rpc",
            Self::Expired => "expired",
        }
    }
}

struct Lease<R> {
    /// Dropped with the lease: while it lives, a store eviction cannot free
    /// the rows a reader may still be reading.
    _rows: R,
    deadline: Instant,
    request_id: String,
}

/// An encoder's live leases, each holding its rows (`R`, such as the store's
/// `Arc` of a registered span) until a notice, the router or the deadline
/// ends it. Single-threaded: the encoder's drain owns it behind a lock.
pub struct LeaseBook<R> {
    next: u64,
    leases: HashMap<u64, Lease<R>>,
    by_request: HashMap<String, Vec<u64>>,
}

impl<R> Default for LeaseBook<R> {
    fn default() -> Self {
        Self {
            next: 1,
            leases: HashMap::new(),
            by_request: HashMap::new(),
        }
    }
}

impl<R> LeaseBook<R> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Leases `rows` to `request_id` until `now + lease`, and returns the
    /// lease's id.
    pub fn mint(&mut self, rows: R, request_id: &str, now: Instant, lease: Duration) -> u64 {
        let id = self.next;
        self.next += 1;
        self.leases.insert(
            id,
            Lease {
                _rows: rows,
                deadline: now + lease,
                request_id: request_id.to_owned(),
            },
        );
        self.by_request
            .entry(request_id.to_owned())
            .or_default()
            .push(id);
        id
    }

    /// Applies one notice a reader sent. Anything that is not an EPD
    /// notice about a live lease is ignored, and the outcome is `None`.
    pub fn apply(&mut self, message: &[u8]) -> Option<LeaseOutcome> {
        let parsed = notice::parse(notice::EPD_PREFIX, message)?;
        let outcome = match parsed.kind {
            "read" => LeaseOutcome::ReleasedRead,
            "drop" => LeaseOutcome::ReleasedDrop,
            _ => return None,
        };
        self.release(parsed.lease).then_some(outcome)
    }

    /// Ends every lease of `request_id`, for the router's release. Returns
    /// how many ended.
    pub fn settle_request(&mut self, request_id: &str) -> usize {
        let ids = self.by_request.remove(request_id).unwrap_or_default();
        ids.into_iter()
            .filter(|&id| self.leases.remove(&id).is_some())
            .count()
    }

    /// Ends every lease past its deadline at `now`. Returns how many ended.
    pub fn expire(&mut self, now: Instant) -> usize {
        let expired: Vec<u64> = self
            .leases
            .iter()
            .filter(|(_, lease)| now >= lease.deadline)
            .map(|(&id, _)| id)
            .collect();
        expired.into_iter().filter(|&id| self.release(id)).count()
    }

    /// Leases still held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.leases.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.leases.is_empty()
    }

    fn release(&mut self, id: u64) -> bool {
        let Some(lease) = self.leases.remove(&id) else {
            return false;
        };
        if let Some(ids) = self.by_request.get_mut(&lease.request_id) {
            ids.retain(|&other| other != id);
            if ids.is_empty() {
                self.by_request.remove(&lease.request_id);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::KvHandle;

    fn handle() -> MediaHandle {
        MediaHandle {
            schema_version: MEDIA_SCHEMA_VERSION,
            source_instance: vec![7; 16],
            backend: "LIBFABRIC".to_owned(),
            devices: vec![DeviceAgent {
                name: "mach-encoder-0".to_owned(),
                metadata: b"agent".to_vec(),
                device_id: 0,
                region_starts: Vec::new(),
            }],
            lease_id: 3,
            lease_deadline_unix_ms: 1_700_000_000_000,
            compat_digest: vec![1; 32],
            content_key: -42,
            rows: 256,
            hidden: 2048,
            dtype: DTYPE_BF16,
            region: Some(MediaRegion {
                addr: 0x7f00_0000,
                len: 256 * 2048 * 2,
                mem: MediaMemory::Device as i32,
                device: 0,
            }),
        }
    }

    #[test]
    fn a_media_handle_round_trips() {
        let bytes = handle().encode_to_bytes();
        let decoded = MediaHandle::decode_checked(&bytes).unwrap();
        assert_eq!(decoded, handle());
        assert_eq!(decoded.region.unwrap().mem(), MediaMemory::Device);
    }

    #[test]
    fn kv_and_media_handles_each_refuse_the_others_bytes() {
        let media = handle().encode_to_bytes();
        assert!(KvHandle::decode_checked(&media).is_err());
        let kv = KvHandle {
            schema_version: crate::SCHEMA_VERSION,
            backend: "LIBFABRIC".to_owned(),
            ..KvHandle::default()
        }
        .encode_to_bytes();
        assert!(MediaHandle::decode_checked(&kv).is_err());
    }

    #[test]
    fn another_schema_version_and_damaged_bytes_are_refused() {
        let other = MediaHandle {
            schema_version: 2,
            ..handle()
        };
        let err = MediaHandle::decode_checked(&other.encode_to_bytes()).unwrap_err();
        assert!(err.contains("schema version 2"), "{err}");
        let mut bytes = handle().encode_to_bytes();
        bytes[3] ^= 1;
        assert!(MediaHandle::decode_checked(&bytes).is_err());
        assert!(MediaHandle::decode_checked(&[1, 2]).is_err());
        let no_region = MediaHandle {
            region: None,
            ..handle()
        };
        assert!(MediaHandle::decode_checked(&no_region.encode_to_bytes()).is_err());
    }

    fn read(lease: u64) -> Vec<u8> {
        notice::message(notice::EPD_PREFIX, "read", lease, 0)
    }

    #[test]
    fn a_read_or_a_drop_ends_its_lease_and_lets_go_of_the_rows() {
        let now = Instant::now();
        let rows = Arc::new(());
        let mut book = LeaseBook::new();
        let a = book.mint(Arc::clone(&rows), "req", now, Duration::from_secs(30));
        let b = book.mint(Arc::clone(&rows), "req", now, Duration::from_secs(30));
        assert_eq!(Arc::strong_count(&rows), 3);
        assert_eq!(book.apply(&read(a)), Some(LeaseOutcome::ReleasedRead));
        assert_eq!(Arc::strong_count(&rows), 2);
        let drop = notice::message(notice::EPD_PREFIX, "drop", b, 0);
        assert_eq!(book.apply(&drop), Some(LeaseOutcome::ReleasedDrop));
        assert!(book.is_empty());
        assert_eq!(Arc::strong_count(&rows), 1);
        // The second notice for an ended lease changes nothing.
        assert_eq!(book.apply(&read(a)), None);
        assert_eq!(book.settle_request("req"), 0);
    }

    #[test]
    fn the_router_settles_a_requests_leases_and_only_those() {
        let now = Instant::now();
        let mut book = LeaseBook::new();
        book.mint((), "a", now, Duration::from_secs(30));
        book.mint((), "a", now, Duration::from_secs(30));
        let kept = book.mint((), "b", now, Duration::from_secs(30));
        assert_eq!(book.settle_request("a"), 2);
        assert_eq!(book.settle_request("a"), 0);
        assert_eq!(book.len(), 1);
        assert_eq!(book.apply(&read(kept)), Some(LeaseOutcome::ReleasedRead));
    }

    #[test]
    fn a_lease_expires_at_its_deadline() {
        let now = Instant::now();
        let mut book = LeaseBook::new();
        book.mint((), "a", now, Duration::from_secs(1));
        book.mint((), "a", now, Duration::from_secs(5));
        assert_eq!(book.expire(now + Duration::from_millis(999)), 0);
        assert_eq!(book.expire(now + Duration::from_secs(1)), 1);
        assert_eq!(book.len(), 1);
        assert_eq!(book.settle_request("a"), 1);
    }

    #[test]
    fn unknown_leases_and_other_protocols_are_ignored() {
        let now = Instant::now();
        let mut book = LeaseBook::new();
        let id = book.mint((), "a", now, Duration::from_secs(30));
        assert_eq!(book.apply(&read(id + 100)), None);
        let di = notice::message(notice::DI_PREFIX, "read", id, 0);
        assert_eq!(book.apply(&di), None);
        let renew = notice::message(notice::EPD_PREFIX, "renew", id, 1000);
        assert_eq!(book.apply(&renew), None);
        assert_eq!(book.apply(b"garbage"), None);
        assert_eq!(book.len(), 1);
    }
}
