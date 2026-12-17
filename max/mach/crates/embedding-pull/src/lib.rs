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

//! The data plane between a disaggregated vision encoder (the producer) and
//! the engine (the consumer).
//!
//! The engine pulls an image's `[rows, hidden]` bf16 embedding by the same
//! `content_key` it already verifies at ingest. Bulk bytes stay off gRPC on
//! purpose: one large protobuf message is serialization-bound, far slower than
//! a raw socket for a large image.
//!
//! Every field is little-endian. Version 1 is one exchange per connection:
//!
//! ```text
//! request (24 B): magic:u32 version:u16 0:u16 key:i64 wait_ms:u32 0:u32
//! reply  (64 B): magic:u32 version:u16 0:u16 status:i32 dtype:u32
//!                rows:u64 hidden:u64 compat:[u8; 32]
//!   status == OK -> exactly rows * hidden * 2 bytes follow, then close
//! ```
//!
//! The puller keeps its write side open until the blob arrives: the producer
//! reads a half-close as the puller leaving and stops serving it.
//!
//! Version 2 asks for a byte range and keeps the connection open for the next
//! request, so a puller can stripe one blob over several pooled connections.
//! One TCP flow is capped well below the NIC (about 1.2 GB/s between AWS pods);
//! eight flows reach about 5 GB/s.
//!
//! ```text
//! request (40 B): the version 1 frame with version 2, then offset:u64 len:u64
//! reply  (64 B): the version 1 header with version 2
//!   status == OK -> the blob's bytes [offset, offset + len), clamped to the
//!                   blob, follow; the connection then takes the next request
//! ```
//!
//! A version 2 server still answers version 1 frames, one per connection. A
//! version 1 server closes on a version 2 frame, which the puller takes as the
//! cue to fall back to version 1 for that endpoint.
//!
//! Version 3, an RDMA exchange beside these frames, is retired: an engine
//! reads registered rows through the media handle the router carries (the
//! `rdma` feature's `RdmaPuller::read_handle`). A producer answers a
//! version 3 frame as one of an unknown version, so a puller from before the
//! retirement pulls from it over version 2.
//!
//! `wait_ms` is how long the puller will still wait; the producer waits for an
//! in-flight encode at most that long. `compat` is the producer's
//! [`compat digest`](Meta::compat), which the puller compares with its own
//! before trusting the rows: an encoder with another vision MEF, model config
//! or processor config can return rows of the right shape and the wrong
//! meaning. The digest does not cover the weight values themselves.

mod client;
#[cfg(feature = "rdma")]
pub mod rdma;
mod server;

pub use client::{DeviceRows, PullError, PulledEmbedding, Puller, Transport, pull};
pub use server::{EmbeddingLookup, Lookup, ServeLimits, serve};

/// First field of every frame: `"EPD1"`, so a stray client is refused.
pub const MAGIC: u32 = u32::from_le_bytes(*b"EPD1");
/// The one-exchange frame layout.
pub const VERSION: u16 = 1;
/// The ranged, persistent-connection frame layout.
pub const VERSION_2: u16 = 2;
/// Request frame size in bytes; a version 2 request appends [`RANGE_LEN`].
pub const REQ_LEN: usize = 24;
/// The `offset:u64 len:u64` tail of a version 2 request.
pub const RANGE_LEN: usize = 16;
/// Reply header size in bytes.
pub const REPLY_LEN: usize = 64;

/// Wire dtype code for bf16, the only embedding dtype the engine consumes.
pub const DTYPE_BF16: u32 = 1;

/// Reply status codes. Anything non-`OK` carries a zeroed shape and no bytes.
pub mod status {
    /// The blob follows the header.
    pub const OK: i32 = 0;
    /// The producer has never seen this key, or evicted it.
    pub const UNKNOWN: i32 = 1;
    /// The producer tried to encode this key and failed.
    pub const FAILED: i32 = 2;
    /// The encode did not finish within the wait.
    pub const TIMEOUT: i32 = 3;
}

/// Shape and identity of a ready blob.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Meta {
    /// Element dtype; [`DTYPE_BF16`] is the only one produced today.
    pub dtype: u32,
    /// Embedding rows, one per image soft token.
    pub rows: u64,
    /// Width of each row, the language model's hidden size.
    pub hidden: u64,
    /// Digest of the producer's vision MEF and model and processor configs,
    /// which decide what the rows mean. Producer and consumer must agree on it.
    pub compat: [u8; 32],
}

impl Meta {
    /// Blob size in bytes, or `None` on an unknown dtype or an overflowing
    /// shape (both of which a consumer must refuse rather than allocate).
    #[must_use]
    pub fn byte_len(&self) -> Option<u64> {
        let itemsize = match self.dtype {
            DTYPE_BF16 => 2,
            _ => return None,
        };
        self.rows.checked_mul(self.hidden)?.checked_mul(itemsize)
    }
}

/// Encodes a request frame.
#[must_use]
pub fn encode_request(key: i64, wait_ms: u32) -> [u8; REQ_LEN] {
    let mut req = [0u8; REQ_LEN];
    req[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    req[4..6].copy_from_slice(&VERSION.to_le_bytes());
    req[8..16].copy_from_slice(&key.to_le_bytes());
    req[16..20].copy_from_slice(&wait_ms.to_le_bytes());
    req
}

/// Encodes a version 2 request for the blob's bytes `[offset, offset + len)`.
#[must_use]
pub fn encode_request_v2(
    key: i64,
    wait_ms: u32,
    offset: u64,
    len: u64,
) -> [u8; REQ_LEN + RANGE_LEN] {
    let mut req = [0u8; REQ_LEN + RANGE_LEN];
    req[..REQ_LEN].copy_from_slice(&encode_request(key, wait_ms));
    req[4..6].copy_from_slice(&VERSION_2.to_le_bytes());
    req[24..32].copy_from_slice(&offset.to_le_bytes());
    req[32..40].copy_from_slice(&len.to_le_bytes());
    req
}

/// Decodes a request frame into `(key, wait_ms)`, or `None` for a frame with
/// the wrong magic or version.
#[must_use]
pub fn decode_request(req: &[u8; REQ_LEN]) -> Option<(i64, u32)> {
    match decode_request_head(req) {
        Some((VERSION, key, wait_ms)) => Some((key, wait_ms)),
        _ => None,
    }
}

/// Decodes the first [`REQ_LEN`] bytes of a request of either version into
/// `(version, key, wait_ms)`. A version 2 frame's range follows; read it with
/// [`decode_range`].
#[must_use]
pub fn decode_request_head(req: &[u8; REQ_LEN]) -> Option<(u16, i64, u32)> {
    let version = u16::from_le_bytes([req[4], req[5]]);
    if u32::from_le_bytes(le4(&req[0..4])) != MAGIC || !matches!(version, VERSION | VERSION_2) {
        return None;
    }
    Some((
        version,
        i64::from_le_bytes(le8(&req[8..16])),
        u32::from_le_bytes(le4(&req[16..20])),
    ))
}

/// Decodes a version 2 request's `(offset, len)` tail.
#[must_use]
pub fn decode_range(tail: &[u8; RANGE_LEN]) -> (u64, u64) {
    (
        u64::from_le_bytes(le8(&tail[0..8])),
        u64::from_le_bytes(le8(&tail[8..16])),
    )
}

/// The bytes of a `total`-byte blob that a request for `[offset, offset +
/// len)` receives: the range clamped to the blob, possibly empty.
#[must_use]
pub fn clamp_range(total: u64, offset: u64, len: u64) -> (u64, u64) {
    let start = offset.min(total);
    (start, len.min(total - start))
}

/// Encodes a reply header; a non-`OK` status should carry [`Meta::default`].
#[must_use]
pub fn encode_reply(status: i32, meta: &Meta) -> [u8; REPLY_LEN] {
    encode_reply_version(VERSION, status, meta)
}

/// Encodes a reply header in the request's `version`.
#[must_use]
pub fn encode_reply_version(version: u16, status: i32, meta: &Meta) -> [u8; REPLY_LEN] {
    let mut hdr = [0u8; REPLY_LEN];
    hdr[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    hdr[4..6].copy_from_slice(&version.to_le_bytes());
    hdr[8..12].copy_from_slice(&status.to_le_bytes());
    hdr[12..16].copy_from_slice(&meta.dtype.to_le_bytes());
    hdr[16..24].copy_from_slice(&meta.rows.to_le_bytes());
    hdr[24..32].copy_from_slice(&meta.hidden.to_le_bytes());
    hdr[32..64].copy_from_slice(&meta.compat);
    hdr
}

/// Why a reply header was not a usable [`Meta`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyError {
    /// Wrong magic: not a producer this build can talk to.
    Protocol,
    /// The right magic with another version: a producer that speaks that
    /// version, answering a request it does not understand.
    Version(u16),
    /// A well-formed reply with a non-`OK` status.
    Status(i32),
}

/// Decodes a reply header.
pub fn decode_reply(hdr: &[u8; REPLY_LEN]) -> Result<Meta, ReplyError> {
    decode_reply_version(VERSION, hdr)
}

/// Decodes a reply header that must carry `version`.
pub fn decode_reply_version(version: u16, hdr: &[u8; REPLY_LEN]) -> Result<Meta, ReplyError> {
    if u32::from_le_bytes(le4(&hdr[0..4])) != MAGIC {
        return Err(ReplyError::Protocol);
    }
    let sent = u16::from_le_bytes([hdr[4], hdr[5]]);
    if sent != version {
        return Err(ReplyError::Version(sent));
    }
    let status = i32::from_le_bytes(le4(&hdr[8..12]));
    if status != status::OK {
        return Err(ReplyError::Status(status));
    }
    let mut compat = [0u8; 32];
    compat.copy_from_slice(&hdr[32..64]);
    Ok(Meta {
        dtype: u32::from_le_bytes(le4(&hdr[12..16])),
        rows: u64::from_le_bytes(le8(&hdr[16..24])),
        hidden: u64::from_le_bytes(le8(&hdr[24..32])),
        compat,
    })
}

fn le4(bytes: &[u8]) -> [u8; 4] {
    let mut out = [0u8; 4];
    out.copy_from_slice(bytes);
    out
}

fn le8(bytes: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    out.copy_from_slice(bytes);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_roundtrips_and_refuses_a_foreign_frame() {
        let frame = encode_request(-0x0102_0304_0506_0708, 4_500);
        assert_eq!(
            decode_request(&frame),
            Some((-0x0102_0304_0506_0708, 4_500))
        );
        let mut wrong_magic = frame;
        wrong_magic[0] ^= 1;
        assert_eq!(decode_request(&wrong_magic), None);
        let mut wrong_version = frame;
        wrong_version[4] = 9;
        assert_eq!(decode_request(&wrong_version), None);
    }

    #[test]
    fn a_v2_request_carries_its_range_and_v1_decoding_refuses_it() {
        let frame = encode_request_v2(42, 900, 1 << 20, 3 << 20);
        let mut head = [0u8; REQ_LEN];
        head.copy_from_slice(&frame[..REQ_LEN]);
        let mut tail = [0u8; RANGE_LEN];
        tail.copy_from_slice(&frame[REQ_LEN..]);
        assert_eq!(decode_request_head(&head), Some((VERSION_2, 42, 900)));
        assert_eq!(decode_range(&tail), (1 << 20, 3 << 20));
        assert_eq!(decode_request(&head), None);
    }

    #[test]
    fn a_range_is_clamped_to_the_blob() {
        assert_eq!(clamp_range(100, 0, 40), (0, 40));
        assert_eq!(clamp_range(100, 80, 40), (80, 20));
        assert_eq!(clamp_range(100, 120, 40), (100, 0));
        assert_eq!(clamp_range(100, 0, u64::MAX), (0, 100));
    }

    #[test]
    fn reply_roundtrips_status_and_identity() {
        let meta = Meta {
            dtype: DTYPE_BF16,
            rows: 256,
            hidden: 5376,
            compat: [7; 32],
        };
        assert_eq!(decode_reply(&encode_reply(status::OK, &meta)), Ok(meta));
        assert_eq!(
            decode_reply(&encode_reply(status::UNKNOWN, &Meta::default())),
            Err(ReplyError::Status(status::UNKNOWN))
        );
        let mut newer = encode_reply(status::OK, &meta);
        newer[5] = 1;
        assert_eq!(decode_reply(&newer), Err(ReplyError::Version(257)));
        let mut foreign = encode_reply(status::OK, &meta);
        foreign[0] ^= 1;
        assert_eq!(decode_reply(&foreign), Err(ReplyError::Protocol));
    }

    #[test]
    fn byte_len_refuses_unknown_dtype_and_overflow() {
        let ok = Meta {
            dtype: DTYPE_BF16,
            rows: 256,
            hidden: 5376,
            compat: [0; 32],
        };
        assert_eq!(ok.byte_len(), Some(256 * 5376 * 2));
        assert_eq!(Meta { dtype: 7, ..ok }.byte_len(), None);
        let huge = Meta {
            rows: u64::MAX,
            hidden: 2,
            ..ok
        };
        assert_eq!(huge.byte_len(), None);
    }
}
