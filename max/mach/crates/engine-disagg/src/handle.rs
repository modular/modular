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
//! The KV handle: what an export hands its reader.
//!
//! Opaque to everything but this crate. The service relays it verbatim, the
//! router never parses it, and the scheduler never sees inside it, so a schema
//! change reaches none of them. A reader checks the integrity trailer, the
//! schema version, the backend, the compatibility digest and the token digest
//! before it trusts a single address in it.
//!
//! The trailer is an xxh3-64 of the encoded message. It catches bytes damaged
//! between the legs, which would otherwise reach NIXL as agent metadata it
//! cannot parse or as remote addresses outside the export. It is not a MAC:
//! the router relaying the handle is trusted.

use std::{
    collections::{HashMap, HashSet},
    net::IpAddr,
    sync::Arc,
};

use engine_core::disagg::KvTransferError;
use prost::Message;
use sha2::{Digest, Sha256};

/// Version of the handle schema. A reader refuses any other.
pub const SCHEMA_VERSION: u32 = 1;

/// The largest handle a reader accepts. A handle lists every page of the
/// request, and a pipeline handle carries one per stage, so its size grows
/// with the context.
pub const MAX_HANDLE_BYTES: usize = 64 << 20;

const CHECKSUM_BYTES: usize = 8;
// Match dkv-connector's MAX_TOUCH_SHARDS so accepted routes can actually be touched.
const MAX_SOURCE_SHARDS: u32 = 256;
pub(crate) const MAX_PAGE_SOURCES: usize = 64;

/// A minted export.
#[derive(Clone, PartialEq, Message)]
pub struct KvHandle {
    #[prost(uint32, tag = "1")]
    pub schema_version: u32,
    /// Per-process id of the exporting engine; a restart mints a new one.
    #[prost(bytes = "vec", tag = "2")]
    pub source_instance: Vec<u8>,
    /// The exporter's transport backend, such as a NIXL plugin name.
    #[prost(string, tag = "3")]
    pub backend: String,
    /// One transport agent per exporting device, in TP order.
    #[prost(message, repeated, tag = "4")]
    pub devices: Vec<DeviceAgent>,
    /// The exporter's id for the lease holding these pages.
    #[prost(uint64, tag = "5")]
    pub lease_id: u64,
    /// When the exporter drops the lease, on its own wall clock.
    #[prost(uint64, tag = "6")]
    pub lease_deadline_unix_ms: u64,
    /// See [`crate::layout::compat_digest`].
    #[prost(bytes = "vec", tag = "7")]
    pub compat_digest: Vec<u8>,
    /// Tokens whose KV the pages hold, counted from token 0.
    #[prost(uint32, tag = "8")]
    pub num_tokens: u32,
    /// [`token_digest`] of those tokens.
    #[prost(uint64, tag = "9")]
    pub token_digest: u64,
    /// Empty for text-only handles, including handles from older engines.
    #[prost(bytes = "vec", tag = "14")]
    pub media_digest: Vec<u8>,
    /// One entry per KV group, in group order.
    #[prost(message, repeated, tag = "10")]
    pub groups: Vec<GroupExport>,
    /// Pipeline artifact identity; empty for ordinary single-source exports.
    #[prost(bytes = "vec", tag = "11")]
    pub pipeline_contract: Vec<u8>,
    /// Stage position within that artifact.
    #[prost(uint32, tag = "12")]
    pub pipeline_stage: u32,
    #[prost(bytes = "vec", tag = "13")]
    pub reservation: Vec<u8>,
    /// Decode context parallel degree of the exporter. 0 is a handle minted
    /// by an older engine; a reader treats that as unsharded only when the
    /// compatibility digest already matches.
    #[prost(uint32, tag = "15")]
    pub dcp_size: u32,
    /// Consecutive positions one exporter rank owns. 0 is an older engine.
    #[prost(uint32, tag = "16")]
    pub dcp_interleave: u32,
    /// Scheduler tokens per page on the exporter. 0 is an older engine.
    #[prost(uint32, tag = "17")]
    pub page_size: u32,
    /// [`crate::layout::page_geometry_digest`]. Empty on an older engine.
    #[prost(bytes = "vec", tag = "18")]
    pub page_geometry: Vec<u8>,
    /// The exporter's own dKV share, which a reader of a pipeline hand-off
    /// needs to reload a page from it later: a stage's share keys on the
    /// stage's layout and executable, which the decoder cannot derive. Set
    /// only by a pipeline stage with a dKV tier and an attachable share;
    /// `None` otherwise, and on an older engine.
    #[prost(message, optional, tag = "19")]
    pub dkv_share: Option<DkvShare>,
}

/// The highest wire recency a share's group may carry,
/// `dkv_proto::GroupRecency::Recurrent`. engine-driver's tests hold it to
/// `engine_dkv::RECENCY_RECURRENT`, which engine-dkv's hold to the proto.
pub const MAX_SHARE_RECENCY: i32 = 3;

/// The most groups a share may advertise. A stage advertises one group per
/// cacheable leaf, a handful; the bound keeps a malformed share's checks
/// cheap, since a decoder runs them while planning an import.
pub const MAX_SHARE_GROUPS: usize = 256;

/// An engine's dKV share as a read-only reader attaches to it: where it is,
/// whose it is, what its blocks mean, and the groups it advertises.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct DkvShare {
    /// The dKV server that holds the share, on the exporter's node.
    #[prost(string, tag = "1")]
    pub endpoint: String,
    #[prost(string, tag = "2")]
    pub tenant_id: String,
    /// The store hash the share keys on (`engine_dkv::kv_config_hash`).
    #[prost(uint64, tag = "3")]
    pub kv_config_hash: u64,
    /// Every group the share advertises, in its order. A reader's attach
    /// presents all of them.
    #[prost(message, repeated, tag = "4")]
    pub groups: Vec<ShareGroup>,
}

/// One group of a [`DkvShare`], as its connector advertises it. Mirrors
/// `engine_dkv::DkvShareGroup`, which this crate does not depend on.
#[derive(Clone, Copy, PartialEq, Eq, Message)]
pub struct ShareGroup {
    #[prost(int32, tag = "1")]
    pub id: i32,
    /// Bytes of one block of the group, its padding included.
    #[prost(uint64, tag = "2")]
    pub block_bytes: u64,
    /// Wire recency as `dkv_proto::GroupRecency`: `0` infer, `1` full
    /// sequence, `2` sliding window, `3` recurrent.
    #[prost(int32, tag = "3")]
    pub recency: i32,
}

impl DkvShare {
    /// Whether a reader could attach to the share, as dkv-connector's config
    /// validation decides: it names a server, a tenant and a store hash, and
    /// it advertises 1 to [`MAX_SHARE_GROUPS`] groups, each distinct, holding
    /// bytes, with a wire id in `1..=u16::MAX` and a recency
    /// `dkv_proto::GroupRecency` decodes.
    #[must_use]
    pub fn is_attachable(&self) -> bool {
        if self.endpoint.is_empty()
            || self.tenant_id.is_empty()
            || self.kv_config_hash == 0
            || self.groups.is_empty()
            || self.groups.len() > MAX_SHARE_GROUPS
        {
            return false;
        }
        let mut ids = HashSet::with_capacity(self.groups.len());
        self.groups.iter().all(|g| {
            g.block_bytes > 0
                && (1..=i32::from(u16::MAX)).contains(&g.id)
                && (0..=MAX_SHARE_RECENCY).contains(&g.recency)
                && ids.insert(g.id)
        })
    }
}

/// One device's transport agent.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct DeviceAgent {
    #[prost(string, tag = "1")]
    pub name: String,
    /// The agent's transport metadata, which a reader loads to reach it.
    #[prost(bytes = "vec", tag = "2")]
    pub metadata: Vec<u8>,
    /// The device's CUDA ordinal on its own host, which a reader's
    /// descriptors name for the remote memory.
    #[prost(uint64, tag = "3")]
    pub device_id: u64,
    /// Sorted addresses inside the exported KV memory where a new registered
    /// region begins: with MLRT's VMM arena each CUDA allocation (granule) is
    /// its own region, and a reader cuts every descriptor there, because
    /// NIXL needs each descriptor inside one remote region. Empty when the
    /// KV memory is one region.
    #[prost(uint64, repeated, tag = "4")]
    pub region_starts: Vec<u64>,
}

/// Wire provenance for one exported physical page.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct PageOrigin {
    #[prost(bool, tag = "1")]
    pub loaded_from_dkv: bool,
    #[prost(bool, tag = "3")]
    pub unknown: bool,
    /// Indices into the group's source table.
    #[prost(uint32, repeated, packed = "true", tag = "2")]
    pub source_indices: Vec<u32>,
}

#[derive(Clone, PartialEq, Eq, Message)]
pub struct DkvSource {
    #[prost(string, tag = "1")]
    pub instance_name: String,
    #[prost(string, tag = "2")]
    pub ip: String,
    #[prost(uint32, tag = "3")]
    pub control_port: u32,
    #[prost(string, tag = "4")]
    pub epoch: String,
    #[prost(uint64, tag = "5")]
    pub kv_config_hash: u64,
    #[prost(int32, tag = "6")]
    pub group_id: i32,
    #[prost(uint32, tag = "7")]
    pub participating_shards: u32,
    #[prost(string, repeated, tag = "8")]
    pub owner_gpu_uids: Vec<String>,
    #[prost(string, tag = "9")]
    pub tenant_id: String,
    #[prost(bool, tag = "10")]
    pub owner_known: bool,
}

pub(crate) fn encode_origins(
    origins: &[engine_kv::PageOrigin],
) -> (Vec<PageOrigin>, Vec<DkvSource>) {
    let mut indices: HashMap<Arc<engine_kv::DkvSource>, u32> = HashMap::new();
    let mut sources = Vec::new();
    let origins = origins
        .iter()
        .map(|origin| PageOrigin {
            loaded_from_dkv: origin.loaded_from_dkv,
            unknown: origin.unknown,
            source_indices: {
                let mut page_indices: Vec<_> = origin
                    .sources
                    .iter()
                    .map(|source| {
                        *indices.entry(Arc::clone(source)).or_insert_with(|| {
                            let index = u32::try_from(sources.len())
                                .expect("source table fits handle bound");
                            sources.push(DkvSource {
                                instance_name: source.instance_name.clone(),
                                ip: source.ip.clone(),
                                control_port: source.control_port,
                                epoch: source.epoch.clone(),
                                kv_config_hash: source.kv_config_hash,
                                group_id: source.group_id,
                                participating_shards: source.participating_shards,
                                owner_gpu_uids: source.owner_gpu_uids.clone(),
                                owner_known: source.owner_known,
                                tenant_id: source.tenant_id.clone(),
                            });
                            index
                        })
                    })
                    .collect();
                page_indices.sort_unstable();
                page_indices.dedup();
                page_indices
            },
        })
        .collect();
    (origins, sources)
}

/// One KV group's exported pages.
#[derive(Clone, PartialEq, Eq, Message)]
pub struct GroupExport {
    #[prost(uint32, tag = "1")]
    pub group_index: u32,
    /// Bytes of one page on one device.
    #[prost(uint64, tag = "2")]
    pub page_bytes: u64,
    /// Base address of the group's KV tensor on each device, in TP order. A
    /// page lives at `base + page_id * page_bytes`.
    #[prost(uint64, repeated, tag = "3")]
    pub base_addrs: Vec<u64>,
    /// Absolute slot of `page_ids[0]`.
    #[prost(uint32, tag = "4")]
    pub first_slot: u32,
    /// Physical page ids for consecutive slots from `first_slot`.
    #[prost(uint32, repeated, tag = "5")]
    pub page_ids: Vec<u32>,
    /// Registered tensor size per device, including the null page.
    #[prost(uint64, tag = "6")]
    pub tensor_bytes: u64,
    #[prost(message, repeated, tag = "7")]
    pub origins: Vec<PageOrigin>,
    /// Each route appears once regardless of the number of restored pages.
    #[prost(message, repeated, tag = "8")]
    pub sources: Vec<DkvSource>,
}

impl GroupExport {
    /// Decodes origins after `checked_origins` validates the source indices.
    pub(crate) fn page_origins(&self) -> Vec<engine_kv::PageOrigin> {
        let sources: Vec<_> = self
            .sources
            .iter()
            .map(|source| {
                Arc::new(engine_kv::DkvSource {
                    instance_name: source.instance_name.clone(),
                    ip: source.ip.clone(),
                    control_port: source.control_port,
                    epoch: source.epoch.clone(),
                    kv_config_hash: source.kv_config_hash,
                    group_id: source.group_id,
                    participating_shards: source.participating_shards,
                    owner_gpu_uids: source.owner_gpu_uids.clone(),
                    owner_known: source.owner_known,
                    tenant_id: source.tenant_id.clone(),
                })
            })
            .collect();
        if self.origins.is_empty() {
            return vec![
                engine_kv::PageOrigin {
                    unknown: true,
                    ..Default::default()
                };
                self.page_ids.len()
            ];
        }
        self.origins
            .iter()
            .map(|origin| engine_kv::PageOrigin {
                loaded_from_dkv: origin.loaded_from_dkv,
                unknown: origin.unknown,
                sources: origin
                    .source_indices
                    .iter()
                    .map(|&index| {
                        Arc::clone(sources.get(index as usize).expect("validated source index"))
                    })
                    .collect(),
            })
            .collect()
    }

    pub(crate) fn checked_origins(&self) -> bool {
        (self.origins.is_empty() || self.origins.len() == self.page_ids.len())
            && self.origins.iter().all(|origin| {
                (origin.loaded_from_dkv || origin.source_indices.is_empty())
                    && origin.source_indices.len() <= MAX_PAGE_SOURCES
                    && origin
                        .source_indices
                        .iter()
                        .enumerate()
                        .all(|(position, &index)| {
                            (index as usize) < self.sources.len()
                                && !origin.source_indices[..position].contains(&index)
                        })
            })
            && self.sources.iter().all(|source| {
                source.participating_shards > 0
                    && source.participating_shards <= MAX_SOURCE_SHARDS
                    && u16::try_from(source.group_id).is_ok()
                    && source.control_port > 0
                    && u16::try_from(source.control_port).is_ok()
                    && !source.tenant_id.is_empty()
                    && !source.instance_name.is_empty()
                    && !source.epoch.is_empty()
                    && source.ip.parse::<IpAddr>().is_ok()
            })
    }

    #[cfg(test)]
    pub(crate) fn checked_pages(&self) -> bool {
        self.checked_origins() && self.checked_geometry()
    }

    pub(crate) fn checked_ordinary_geometry(&self) -> bool {
        if self.tensor_bytes != 0 {
            return self.checked_geometry();
        }
        let mut seen = HashSet::new();
        self.page_bytes > 0
            && self.page_ids.iter().all(|page| seen.insert(page))
            && self.base_addrs.iter().all(|&base| {
                base != 0
                    && self.page_ids.iter().all(|&page| {
                        u64::from(page)
                            .checked_add(1)
                            .and_then(|end| end.checked_mul(self.page_bytes))
                            .and_then(|len| base.checked_add(len))
                            .is_some()
                    })
            })
    }

    pub(crate) fn checked_geometry(&self) -> bool {
        if self.page_bytes == 0
            || self.tensor_bytes <= self.page_bytes
            || !self.tensor_bytes.is_multiple_of(self.page_bytes)
        {
            return false;
        }
        // A unified leaf view's rows are its little pages, the null page 0
        // first: a transferred page is any other row, the last one included.
        let rows = self.tensor_bytes / self.page_bytes;
        let mut seen = HashSet::new();
        self.base_addrs
            .iter()
            .all(|&base| base != 0 && base.checked_add(self.tensor_bytes).is_some())
            && self
                .page_ids
                .iter()
                .all(|&page| (1..rows).contains(&u64::from(page)) && seen.insert(page))
    }
}

impl KvHandle {
    /// The encoded message followed by its integrity trailer.
    #[must_use]
    pub fn encode_to_bytes(&self) -> Vec<u8> {
        let mut bytes = self.encode_to_vec();
        let checksum = xxhash_rust::xxh3::xxh3_64(&bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        bytes
    }

    /// Decode and check the size bound, the integrity trailer and the schema
    /// version.
    ///
    /// # Errors
    /// [`KvTransferError::InvalidHandle`] for anything a reader must not trust.
    pub fn decode_checked(bytes: &[u8]) -> Result<Self, KvTransferError> {
        if bytes.len() > MAX_HANDLE_BYTES {
            return Err(KvTransferError::InvalidHandle(format!(
                "{} bytes, over the {MAX_HANDLE_BYTES} byte bound",
                bytes.len()
            )));
        }
        let Some((message, checksum)) = bytes.split_last_chunk::<CHECKSUM_BYTES>() else {
            return Err(KvTransferError::InvalidHandle(format!(
                "{} bytes, shorter than its integrity trailer",
                bytes.len()
            )));
        };
        if xxhash_rust::xxh3::xxh3_64(message) != u64::from_le_bytes(*checksum) {
            return Err(KvTransferError::InvalidHandle(
                "the integrity trailer does not match: damaged in transit".to_owned(),
            ));
        }
        let handle = Self::decode(message)
            .map_err(|err| KvTransferError::InvalidHandle(format!("undecodable: {err}")))?;
        if handle.schema_version != SCHEMA_VERSION {
            return Err(KvTransferError::InvalidHandle(format!(
                "schema version {}, this engine reads {SCHEMA_VERSION}",
                handle.schema_version
            )));
        }
        Ok(handle)
    }
}

/// xxh3-64 over the tokens' little-endian bytes. Both legs of a hand-off send
/// the same token ids, so any divergence (a second tokenization, a dropped
/// token) shows up here rather than as KV computed for other text.
#[must_use]
pub fn token_digest(tokens: &[i64]) -> u64 {
    // Streaming xxh3 does not depend on how its input is cut, so blocks give
    // the per-token digest at a fraction of the calls: a 1M-token prompt is
    // digested on every import plan.
    const BLOCK: usize = 512;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    let mut bytes = [0u8; BLOCK * 8];
    for block in tokens.chunks(BLOCK) {
        for (out, token) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(block) {
            out.copy_from_slice(&token.to_le_bytes());
        }
        hasher.update(&bytes[..block.len() * 8]);
    }
    hasher.digest()
}

/// Binds image content and every placeholder position to the transferred KV.
#[must_use]
pub fn media_digest(images: &[engine_core::request::RequestImage]) -> Vec<u8> {
    if images.is_empty() {
        return Vec::new();
    }
    let mut digest = Sha256::new();
    for image in images {
        digest.update(image.content_key.to_le_bytes());
        digest.update(image.num_tokens.to_le_bytes());
        digest.update((image.image_token_indices.len() as u64).to_le_bytes());
        for index in &image.image_token_indices {
            digest.update(index.to_le_bytes());
        }
    }
    digest.finalize().to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handle() -> KvHandle {
        KvHandle {
            schema_version: SCHEMA_VERSION,
            source_instance: vec![1; 16],
            backend: "loopback".into(),
            devices: vec![DeviceAgent {
                name: "a".into(),
                metadata: vec![9],
                device_id: 0,
                region_starts: vec![0x40],
            }],
            lease_id: 7,
            lease_deadline_unix_ms: 1_000,
            compat_digest: vec![3; 32],
            num_tokens: 5,
            token_digest: token_digest(&[1, 2, 3, 4, 5]),
            media_digest: Vec::new(),
            pipeline_contract: vec![],
            pipeline_stage: 0,
            reservation: Vec::new(),
            groups: vec![GroupExport {
                group_index: 0,
                page_bytes: 64,
                base_addrs: vec![4096],
                first_slot: 0,
                page_ids: vec![2, 3],
                tensor_bytes: 320,
                origins: vec![PageOrigin::default(); 2],
                sources: Vec::new(),
            }],
            dcp_size: 1,
            dcp_interleave: 1,
            page_size: 128,
            page_geometry: vec![4; 32],
            dkv_share: None,
        }
    }

    fn share() -> DkvShare {
        DkvShare {
            endpoint: "ipc:///run/dkv.sock".into(),
            tenant_id: "glm-prefill".into(),
            kv_config_hash: 0xfeed,
            groups: vec![
                ShareGroup {
                    id: 1,
                    block_bytes: 4096,
                    recency: 1,
                },
                ShareGroup {
                    id: 2,
                    block_bytes: 512,
                    recency: 1,
                },
            ],
        }
    }

    #[test]
    fn a_handle_carries_its_exporters_dkv_share_round_trip() {
        let mut h = handle();
        h.dkv_share = Some(share());
        let decoded = KvHandle::decode_checked(&h.encode_to_bytes()).unwrap();
        assert_eq!(decoded.dkv_share, Some(share()));
    }

    #[test]
    fn a_handle_without_a_share_decodes_as_none() {
        let decoded = KvHandle::decode_checked(&handle().encode_to_bytes()).unwrap();
        assert_eq!(decoded.dkv_share, None);
    }

    #[test]
    fn a_share_is_attachable_only_when_complete_and_distinct() {
        assert!(share().is_attachable());
        for broken in [
            DkvShare {
                endpoint: String::new(),
                ..share()
            },
            DkvShare {
                tenant_id: String::new(),
                ..share()
            },
            DkvShare {
                kv_config_hash: 0,
                ..share()
            },
            DkvShare {
                groups: Vec::new(),
                ..share()
            },
        ] {
            assert!(!broken.is_attachable(), "{broken:?}");
        }
        let mut empty_group = share();
        empty_group.groups[1].block_bytes = 0;
        assert!(!empty_group.is_attachable());
        let mut duplicate = share();
        duplicate.groups[1].id = 1;
        assert!(!duplicate.is_attachable());
        for id in [0, -1, i32::from(u16::MAX) + 1] {
            let mut out_of_range = share();
            out_of_range.groups[1].id = id;
            assert!(!out_of_range.is_attachable(), "group id {id}");
        }
        let mut widest = share();
        widest.groups[1].id = i32::from(u16::MAX);
        assert!(widest.is_attachable());
        for recency in [0, 3] {
            let mut known = share();
            known.groups[1].recency = recency;
            assert!(known.is_attachable(), "recency {recency}");
        }
        for recency in [-1, 4, 7] {
            let mut unknown = share();
            unknown.groups[1].recency = recency;
            assert!(!unknown.is_attachable(), "recency {recency}");
        }
    }

    #[test]
    fn a_share_of_more_groups_than_a_stage_has_leaves_is_refused() {
        let groups = |n: usize| {
            (1..=i32::try_from(n).unwrap())
                .map(|id| ShareGroup {
                    id,
                    block_bytes: 4096,
                    recency: 1,
                })
                .collect()
        };
        let widest = DkvShare {
            groups: groups(MAX_SHARE_GROUPS),
            ..share()
        };
        assert!(widest.is_attachable());
        let too_wide = DkvShare {
            groups: groups(MAX_SHARE_GROUPS + 1),
            ..share()
        };
        assert!(!too_wide.is_attachable());
    }

    #[test]
    fn a_handle_round_trips() {
        let h = handle();
        assert_eq!(KvHandle::decode_checked(&h.encode_to_bytes()).unwrap(), h);
    }

    /// `DeviceAgent` as engines before `region_starts` encoded it.
    #[derive(Clone, PartialEq, Eq, Message)]
    struct DeviceAgentV0 {
        #[prost(string, tag = "1")]
        name: String,
        #[prost(bytes = "vec", tag = "2")]
        metadata: Vec<u8>,
        #[prost(uint64, tag = "3")]
        device_id: u64,
    }

    /// `region_starts` is additive: an older exporter's agent decodes with no
    /// region starts (one region), and an older reader skips the field.
    #[test]
    fn region_starts_are_compatible_with_older_engines() {
        let old = DeviceAgentV0 {
            name: "a".into(),
            metadata: vec![9],
            device_id: 3,
        };
        let new = DeviceAgent::decode(old.encode_to_vec().as_slice()).unwrap();
        assert_eq!(
            new,
            DeviceAgent {
                name: "a".into(),
                metadata: vec![9],
                device_id: 3,
                region_starts: Vec::new(),
            }
        );
        let with_starts = DeviceAgent {
            region_starts: vec![0x1000_0000, 0x2000_0000],
            ..new
        };
        let bytes = with_starts.encode_to_vec();
        assert_eq!(DeviceAgentV0::decode(bytes.as_slice()).unwrap(), old);
        assert_eq!(DeviceAgent::decode(bytes.as_slice()).unwrap(), with_starts);
    }

    fn source() -> DkvSource {
        DkvSource {
            instance_name: "peer".into(),
            ip: "127.0.0.1".into(),
            control_port: 1234,
            epoch: "epoch".into(),
            kv_config_hash: 1,
            group_id: 1,
            participating_shards: 1,
            owner_gpu_uids: Vec::new(),
            owner_known: false,
            tenant_id: "prefill-tenant".into(),
        }
    }

    #[test]
    fn provenance_is_aligned_and_survives_wire_round_trip() {
        let mut h = handle();
        h.groups[0].sources.push(source());
        h.groups[0].origins[0] = PageOrigin {
            loaded_from_dkv: true,
            unknown: false,
            source_indices: vec![0],
        };
        assert!(h.groups[0].checked_pages());
        assert_eq!(KvHandle::decode_checked(&h.encode_to_bytes()).unwrap(), h);
        h.groups[0].origins.pop();
        assert!(!h.groups[0].checked_pages());
    }

    #[test]
    fn a_leaf_views_last_row_travels_and_its_null_page_does_not() {
        // 320 bytes of 64-byte pages: rows 0 (the null page) through 4.
        let mut h = handle();
        h.groups[0].page_ids = vec![1, 4];
        assert!(h.groups[0].checked_geometry());
        for bad in [0, 5] {
            h.groups[0].page_ids = vec![bad];
            assert!(!h.groups[0].checked_geometry(), "accepted page {bad}");
        }
    }

    #[test]
    fn another_schema_version_is_refused() {
        let mut h = handle();
        h.schema_version = SCHEMA_VERSION + 1;
        assert!(matches!(
            KvHandle::decode_checked(&h.encode_to_bytes()),
            Err(KvTransferError::InvalidHandle(_))
        ));
    }

    #[test]
    fn malformed_source_endpoint_and_namespace_are_refused() {
        let source = source();
        let mut h = handle();
        h.groups[0].sources.push(source.clone());
        h.groups[0].origins[0] = PageOrigin {
            loaded_from_dkv: true,
            unknown: false,
            source_indices: vec![0],
        };
        assert!(h.groups[0].checked_pages());
        for ip in ["", "peer.example.com", "[::1]", "127.0.0.999"] {
            h.groups[0].sources[0] = DkvSource {
                ip: ip.into(),
                ..source.clone()
            };
            assert!(!h.groups[0].checked_pages(), "accepted {ip}");
        }
        for participating_shards in [0, MAX_SOURCE_SHARDS + 1, u32::MAX] {
            h.groups[0].sources[0] = DkvSource {
                participating_shards,
                ..source.clone()
            };
            assert!(!h.groups[0].checked_pages());
        }
        for group_id in [-1, i32::from(u16::MAX) + 1] {
            h.groups[0].sources[0] = DkvSource {
                group_id,
                ..source.clone()
            };
            assert!(!h.groups[0].checked_pages());
        }
        h.groups[0].sources[0] = DkvSource {
            ip: "::1".into(),
            ..source
        };
        assert!(h.groups[0].checked_pages());
        h.groups[0].sources[0].tenant_id.clear();
        assert!(!h.groups[0].checked_origins());
        h.groups[0].sources[0].tenant_id = "prefill-tenant".into();
        h.groups[0].origins[0].source_indices.push(1);
        assert!(!h.groups[0].checked_origins());
    }

    #[test]
    fn absent_ordinary_tensor_bounds_are_compatible_but_pipeline_geometry_is_strict() {
        let mut h = handle();
        h.groups[0].tensor_bytes = 0;
        assert!(h.groups[0].checked_ordinary_geometry());
        assert!(!h.groups[0].checked_geometry());
        h.groups[0].base_addrs[0] = u64::MAX;
        assert!(!h.groups[0].checked_ordinary_geometry());
        h.groups[0].base_addrs[0] = 1;
        h.groups[0].page_ids = vec![0, 0];
        assert!(!h.groups[0].checked_ordinary_geometry());
    }

    #[test]
    fn ordinary_schema_and_legacy_handle_parsing_remain_compatible() {
        assert_eq!(SCHEMA_VERSION, 1);
        let mut h = handle();
        h.groups[0].origins.clear();
        assert!(h.groups[0].checked_pages());
        assert_eq!(KvHandle::decode_checked(&h.encode_to_bytes()).unwrap(), h);
        assert!(
            h.groups[0]
                .page_origins()
                .iter()
                .all(|origin| origin.unknown && origin.sources.is_empty())
        );
    }

    #[test]
    fn restored_pages_without_routable_sources_still_transfer_their_origin() {
        let mut h = handle();
        h.groups[0].origins[0].loaded_from_dkv = true;
        assert!(h.groups[0].checked_pages());
        let decoded = KvHandle::decode_checked(&h.encode_to_bytes()).unwrap();
        let origins = decoded.groups[0].page_origins();
        assert!(origins[0].loaded_from_dkv);
        assert!(origins[0].sources.is_empty());
    }

    #[test]
    fn source_indices_are_canonical_and_bounded_per_page() {
        let first = Arc::new(engine_kv::DkvSource {
            instance_name: "first".into(),
            ..Default::default()
        });
        let second = Arc::new(engine_kv::DkvSource {
            instance_name: "second".into(),
            ..Default::default()
        });
        let (origins, sources) = encode_origins(&[
            engine_kv::PageOrigin {
                loaded_from_dkv: true,
                sources: vec![first.clone(), second.clone()],
                ..Default::default()
            },
            engine_kv::PageOrigin {
                loaded_from_dkv: true,
                sources: vec![second, first.clone(), first],
                ..Default::default()
            },
        ]);
        assert_eq!(sources.len(), 2);
        assert_eq!(origins[0].source_indices, vec![0, 1]);
        assert_eq!(origins[1].source_indices, vec![0, 1]);
        let mut group = handle().groups.remove(0);
        group.sources = (0..=super::MAX_PAGE_SOURCES).map(|_| source()).collect();
        group.origins[0].loaded_from_dkv = true;
        for invalid in [
            vec![0, 0],
            (0..=u32::try_from(super::MAX_PAGE_SOURCES).unwrap()).collect(),
        ] {
            group.origins[0].source_indices = invalid;
            assert!(!group.checked_origins());
        }
        group.origins[0].source_indices = vec![1, 0];
        assert!(
            group.checked_origins(),
            "old exporters used insertion order"
        );
        group.origins[0].source_indices =
            (0..u32::try_from(super::MAX_PAGE_SOURCES).unwrap()).collect();
        assert!(group.checked_origins());
    }

    #[test]
    fn repeated_page_sources_are_interned_and_keep_large_handles_small() {
        let source = Arc::new(engine_kv::DkvSource {
            instance_name: "peer".into(),
            ip: "127.0.0.1".into(),
            control_port: 1234,
            epoch: "epoch".into(),
            kv_config_hash: 1,
            group_id: 1,
            participating_shards: 1,
            owner_gpu_uids: Vec::new(),
            owner_known: false,
            tenant_id: "prefill-tenant".into(),
        });
        let origins = vec![
            engine_kv::PageOrigin {
                loaded_from_dkv: true,
                unknown: false,
                sources: vec![source]
            };
            16_384
        ];
        let (origins, sources) = encode_origins(&origins);
        assert_eq!(sources.len(), 1);
        let mut h = handle();
        let group = &mut h.groups[0];
        group.page_ids = (1..=16_384).collect();
        group.tensor_bytes = 16_385 * group.page_bytes;
        group.origins = origins;
        group.sources = sources;
        assert!(group.checked_pages());
        let decoded = group.page_origins();
        assert!(h.encode_to_bytes().len() < 200_000);
        assert!(Arc::ptr_eq(
            &decoded[0].sources[0],
            &decoded[16_383].sources[0]
        ));
    }

    #[test]
    fn garbage_is_refused() {
        assert!(KvHandle::decode_checked(&[0xff; 7]).is_err());
        assert!(KvHandle::decode_checked(&[0xff; 64]).is_err());
        assert!(KvHandle::decode_checked(&vec![0; MAX_HANDLE_BYTES + 1]).is_err());
    }

    /// A flipped byte inside the agent metadata crashed a real decode engine:
    /// NIXL handed back an agent name that was not UTF-8 and `nixl-sys`
    /// unwrapped it. Every single-byte flip must stop at the trailer instead.
    #[test]
    fn any_damaged_byte_is_refused() {
        let bytes = handle().encode_to_bytes();
        for i in 0..bytes.len() {
            let mut damaged = bytes.clone();
            damaged[i] ^= 0xff;
            assert!(
                matches!(
                    KvHandle::decode_checked(&damaged),
                    Err(KvTransferError::InvalidHandle(_))
                ),
                "byte {i}"
            );
        }
        assert!(KvHandle::decode_checked(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn the_token_digest_sees_order_and_length() {
        assert_ne!(token_digest(&[1, 2]), token_digest(&[2, 1]));
        assert_ne!(token_digest(&[1, 2]), token_digest(&[1, 2, 0]));
        assert_eq!(token_digest(&[1, 2]), token_digest(&[1, 2]));
        // Peers on either side of a change to how it is fed must agree.
        let tokens: Vec<i64> = (0..5_000).map(|t| t * 7_919 - 1).collect();
        for len in [0, 1, 511, 512, 513, 1_024, 5_000] {
            let mut per_token = xxhash_rust::xxh3::Xxh3::new();
            for token in &tokens[..len] {
                per_token.update(&token.to_le_bytes());
            }
            assert_eq!(token_digest(&tokens[..len]), per_token.digest(), "{len}");
        }
    }
}
