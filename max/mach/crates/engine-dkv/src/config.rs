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
//! Dependency-free descriptors for mach's KV device buffers and the
//! control-plane inputs a dKV connector needs. Available with the `dkv`
//! feature off, so this module carries no `dkv-*` dependencies.

use std::{collections::HashMap, time::Duration};

use crate::breaker::DkvLoadGuard;

/// One contiguous device-buffer unit backing a KV cache group: a base device
/// pointer and its length in bytes.
#[derive(Debug, Clone, Copy)]
pub struct DkvBufferUnit {
    /// Base device pointer of the unit.
    pub ptr: usize,
    /// Length of the unit in bytes.
    pub len: usize,
}

/// One tensor-parallel shard of a KV cache group: the group's buffer units on
/// a single device.
#[derive(Debug, Clone)]
pub struct DkvShardBuffers {
    /// CUDA device ordinal the shard's units live on.
    pub device_id: u64,
    /// The shard's buffer units in canonical (page-strided) order.
    pub units: Vec<DkvBufferUnit>,
}

/// One mach KV cache group's device buffers across all tensor-parallel shards.
#[derive(Debug, Clone)]
pub struct DkvGroupBuffers {
    /// Physical page count backing this group's allocation class. A hybrid
    /// model's classes differ (a sliding-window class is window-bounded, so it
    /// holds fewer pages than a full class), so the connector's per-page stride
    /// `unit.len / total_num_pages` must use this group's own count rather than
    /// a single shared one.
    pub total_num_pages: usize,
    /// Per-shard buffers, one entry per participating device in device order
    /// (index 0 is the primary at `gpu_ordinal`). A single-device deployment
    /// carries exactly one shard; tensor parallelism carries one per device.
    pub shards: Vec<DkvShardBuffers>,
}

/// Wire `GroupRecency::FullSequence`: the root slot is protected.
pub const RECENCY_FULL_SEQUENCE: i32 = 1;
/// Wire `GroupRecency::SlidingWindow`: the tail is protected.
pub const RECENCY_SLIDING_WINDOW: i32 = 2;
/// Wire `GroupRecency::Recurrent`: walked like full sequence, filed as
/// recurrent state. A dKV that predates it refuses the handshake.
pub const RECENCY_RECURRENT: i32 = 3;

/// The engine's driver buffer for an arena, which crosses to dKV in place of
/// its address.
#[cfg(feature = "dkv")]
pub type ArenaMemory = dkv_device::DeviceMemory;

/// One device's whole KV arena: the single allocation every leaf unit lies in
///. A fabric registers it first, once per device and before any
/// handshake, because the leaf units overlap one another and `dkv-fabric`
/// rejects a sub-range registered before its container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DkvArena {
    /// CUDA device ordinal the arena lives on.
    pub device_id: u64,
    /// Base device pointer of the arena.
    pub ptr: usize,
    /// Length of the arena in bytes.
    pub len: usize,
    /// The arena is known to be one CUDA allocation (VMM off). `false` means a
    /// sub-range of MLRT's VMM arena, which UCX registers only with
    /// `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off`.
    pub single_allocation: bool,
    /// The engine's buffer holding the arena, which dKV copies through and
    /// keeps alive. `None` in tests that build an arena from an address. Only
    /// a `dkv` build has a connector to hand it to.
    #[cfg(feature = "dkv")]
    pub memory: Option<ArenaMemory>,
}

/// What a leaf holds, as far as dKV cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DkvLeafKind {
    Full,
    Window,
    Recurrent,
}

/// One cacheable leaf's unit in the arena (`Scratch` leaves are never given
/// to dKV): where it starts, its page size and page count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DkvLeafUnit {
    /// Pool leaf id; the wire `GroupId` is `leaf + 1`.
    pub leaf: u16,
    pub kind: DkvLeafKind,
    /// One shard serves every device of the replica (MLA latent, indexer K).
    pub replicated_across_tp: bool,
    /// Bytes of one little page, `d_l`: the connector's block size.
    pub page_bytes: u64,
    /// `M * ratio_l`.
    pub blocks: u64,
    /// `N - d_l`: byte offset of the unit in the arena.
    pub offset: u64,
    /// `blocks * page_bytes`.
    pub len: u64,
}

/// Dependency-free description of mach's KV cache device buffers, one entry per
/// KV cache group. The caller resolves this from mach's KV geometry plus the
/// runtime's base device pointers; the `dkv` bridge turns it into a per-group
/// [`ConnectorConfig`](dkv_connector::ConnectorConfig).
#[derive(Debug, Clone, Default)]
pub struct DkvDeviceBuffers {
    /// Tokens per KV page.
    pub page_size: usize,
    /// Per-group device buffers, indexed by group.
    pub groups: Vec<DkvGroupBuffers>,
    /// The whole arena per device, empty for the per-tensor (pre-arena)
    /// layout. When set, every unit must lie inside its device's arena and the
    /// bring-up registers the arena first (see [`DkvArena`]).
    pub arenas: Vec<DkvArena>,
}

impl DkvDeviceBuffers {
    /// Buffers for a unified-cache replica: one group per cacheable leaf, one
    /// shard per device, `ptr = arena_base + offset`, `len = leaf bytes`,
    /// `total_num_pages = (1 + M) * ratio_l`, so the connector's `ptr + block_id *
    /// stride` is the leaf's little page `block_id` and every transferred byte
    /// is page content. `arenas` lists the replica's devices in TP order.
    ///
    /// # Errors
    /// A unit that does not tile into pages or leaves its arena.
    pub fn from_leaf_views(
        page_size: usize,
        leaves: &[DkvLeafUnit],
        arenas: &[DkvArena],
    ) -> Result<Self, String> {
        let mut groups = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            if leaf.page_bytes == 0 || leaf.blocks == 0 {
                return Err(format!("leaf {} has no pages", leaf.leaf));
            }
            if leaf.len != leaf.blocks * leaf.page_bytes {
                return Err(format!(
                    "leaf {} is {} bytes, not {} pages of {} bytes",
                    leaf.leaf, leaf.len, leaf.blocks, leaf.page_bytes
                ));
            }
            let mut shards = Vec::with_capacity(arenas.len());
            for arena in arenas {
                let off = usize::try_from(leaf.offset).map_err(|e| e.to_string())?;
                let len = usize::try_from(leaf.len).map_err(|e| e.to_string())?;
                if off + len > arena.len {
                    return Err(format!(
                        "leaf {} unit [{off}, {}) leaves the {}-byte arena of device {}",
                        leaf.leaf,
                        off + len,
                        arena.len,
                        arena.device_id
                    ));
                }
                shards.push(DkvShardBuffers {
                    device_id: arena.device_id,
                    units: vec![DkvBufferUnit {
                        ptr: arena.ptr + off,
                        len,
                    }],
                });
            }
            groups.push(DkvGroupBuffers {
                total_num_pages: usize::try_from(leaf.blocks).map_err(|e| e.to_string())?,
                shards,
            });
        }
        Ok(Self {
            page_size,
            groups,
            arenas: arenas.to_vec(),
        })
    }

    fn validate_arenas(&self) -> Result<(), String> {
        for arena in &self.arenas {
            if arena.len == 0 {
                return Err(format!("the arena of device {} is empty", arena.device_id));
            }
        }
        if self.has_arena() {
            for (i, g) in self.groups.iter().enumerate() {
                for shard in &g.shards {
                    let Some(arena) = self.arenas.iter().find(|a| a.device_id == shard.device_id)
                    else {
                        return Err(format!(
                            "group {i} has a unit on device {} but no arena is declared there",
                            shard.device_id
                        ));
                    };
                    for unit in &shard.units {
                        if unit.ptr < arena.ptr || unit.ptr + unit.len > arena.ptr + arena.len {
                            return Err(format!(
                                "group {i}'s unit on device {} is not inside the arena",
                                shard.device_id
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether this is an arena layout (needs the shared fabric, arena first).
    #[must_use]
    pub fn has_arena(&self) -> bool {
        !self.arenas.is_empty()
    }

    /// Validate the mach-side geometry invariants before any connector work, so
    /// a malformed descriptor fails cleanly here instead of panicking in the
    /// `bridge` (dividing by a zero-page group) or desyncing per-group routing.
    /// The native `ConnectorConfig::validate` still owns the wire/slab checks for
    /// the selected group; this covers what it cannot see: every group, and the
    /// control-plane/group parity.
    pub fn validate(&self, control_plane: &DkvControlPlane) -> Result<(), String> {
        if self.page_size == 0 {
            return Err("page_size is 0".to_owned());
        }
        if self.groups.is_empty() {
            return Err("no KV cache groups".to_owned());
        }
        for (i, g) in self.groups.iter().enumerate() {
            if g.total_num_pages == 0 {
                return Err(format!("group {i} has zero pages"));
            }
            if g.shards.is_empty() {
                return Err(format!("group {i} has no shards"));
            }
            // A non-MLA model shards distinct KV across devices, so every shard
            // must participate. The connector transfers only
            // `min(tp_degree, shard_count)` shards (connector.rs
            // `num_participating_shards`), so a nonzero `tp_degree` below the
            // shard count silently drops the trailing shards' KV. Reject a
            // nonzero degree that disagrees with the shard count; `tp_degree`
            // 0 is safe (the connector derives it from the registered shards).
            let replicated = control_plane
                .group_replicated
                .get(i)
                .copied()
                .unwrap_or(control_plane.is_mla);
            if !replicated
                && control_plane.tp_degree != 0
                && control_plane.tp_degree != g.shards.len()
            {
                return Err(format!(
                    "tp_degree {} disagrees with group {i}'s {} shard(s); a \
                     non-MLA model must transfer every shard",
                    control_plane.tp_degree,
                    g.shards.len()
                ));
            }
            for (s, shard) in g.shards.iter().enumerate() {
                let bytes: usize = shard.units.iter().map(|u| u.len).sum();
                if bytes == 0 {
                    return Err(format!("group {i} shard {s} has zero bytes"));
                }
                // The connector addresses a page as `base + id * (bytes /
                // total_num_pages)`, so a non-divisible length would misaddress
                // every page past the first.
                if !bytes.is_multiple_of(g.total_num_pages) {
                    return Err(format!(
                        "group {i} shard {s} is not byte-contiguous: {bytes} bytes over {} \
                         pages leaves a {}-byte remainder",
                        g.total_num_pages,
                        bytes % g.total_num_pages
                    ));
                }
            }
        }
        self.validate_arenas()?;
        if !control_plane.group_replicated.is_empty()
            && control_plane.group_replicated.len() != self.groups.len()
        {
            return Err(format!(
                "group_replicated has {} entries for {} groups (must be 1:1)",
                control_plane.group_replicated.len(),
                self.groups.len()
            ));
        }
        // A non-empty `group_ids` must carry exactly one discriminant per group:
        // a short list panics indexing it in the bridge, a longer list makes the
        // group count disagree with the connector count.
        if !control_plane.group_ids.is_empty() && control_plane.group_ids.len() != self.groups.len()
        {
            return Err(format!(
                "group_ids has {} entries for {} groups (must be 1:1)",
                control_plane.group_ids.len(),
                self.groups.len()
            ));
        }
        if !control_plane.group_recencies.is_empty()
            && control_plane.group_recencies.len() != self.groups.len()
        {
            return Err(format!(
                "group_recencies has {} entries for {} groups (must be 1:1)",
                control_plane.group_recencies.len(),
                self.groups.len()
            ));
        }
        if !control_plane.group_kinds.is_empty()
            && control_plane.group_kinds.len() != self.groups.len()
        {
            return Err(format!(
                "group_kinds has {} entries for {} groups (must be 1:1)",
                control_plane.group_kinds.len(),
                self.groups.len()
            ));
        }
        Ok(())
    }
}

/// One device that mirrors a store shard's pages of one leaf, under decode
/// context parallelism smaller than TP.
///
/// A replica's TP group then splits into `tp / dcp` DCP groups that each
/// hold every page: rank `r` of every group holds the same bytes. dKV keys
/// and stores only the first group's device pages (its shards), so a logical
/// page costs the store what it costs at DCP = TP, and a load fills the
/// first group; each mirror then copies the landed pages from its shard
/// device to device, as the host tier's onload does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DkvMirrorUnit {
    /// The mirror's device index in the runtime's device list (what
    /// `PeerCopyEngine::submit` takes), not its CUDA ordinal.
    pub device_index: usize,
    /// The shard device the mirror copies, also an index in the runtime's
    /// device list.
    pub src_device: usize,
    /// The leaf's offset in every device's KV arena: page `p` is at
    /// `offset + p * page_bytes` on both devices.
    pub offset: u64,
}

/// One connector group's (leaf's) mirrors on one replica. Empty `units` when
/// the store shards are the replica's every device (no DCP, or DCP = TP).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DkvGroupMirrors {
    /// The connector's block: one little page of the leaf on one device.
    pub page_bytes: usize,
    pub units: Vec<DkvMirrorUnit>,
}

impl DkvGroupMirrors {
    /// Whether a load of this group must be copied on to mirrors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// The copies that fill every mirror's little pages `pages` from its
    /// shard, per destination device index in mirror order. A run of
    /// consecutive page ids is one copy.
    #[cfg(any(feature = "dkv", test))]
    #[must_use]
    pub fn copies(&self, pages: &[u32]) -> Vec<(usize, Vec<engine_core::ArenaCopy>)> {
        let stride = self.page_bytes as u64;
        // (first page, page count) runs, in load order
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for &p in pages {
            let p = u64::from(p);
            match runs.last_mut() {
                Some((first, n)) if *first + *n == p => *n += 1,
                _ => runs.push((p, 1)),
            }
        }
        let mut out: Vec<(usize, Vec<engine_core::ArenaCopy>)> = Vec::new();
        for unit in &self.units {
            let copies = runs.iter().map(|&(first, n)| engine_core::ArenaCopy {
                dst_offset: unit.offset + first * stride,
                src_device: unit.src_device,
                src_offset: unit.offset + first * stride,
                len: usize::try_from(n * stride).expect("a copy fits usize"),
            });
            match out.iter_mut().find(|(d, _)| *d == unit.device_index) {
                Some((_, list)) => list.extend(copies),
                None => out.push((unit.device_index, copies.collect())),
            }
        }
        out
    }
}

/// A single block-transfer work item: the device page to move and the
/// content-addressed key identifying it in the external tier.
#[derive(Debug, Clone, Copy)]
pub struct DkvBlockOp {
    /// Device page id (index into a group's `kv_blocks` tensor).
    pub page_id: usize,
    /// Content-addressed block key (chained page hash).
    pub block_key: u64,
    /// The id of the request that first published this block, which dKV keeps
    /// in one region when it stripes offloads by key. Opaque: only equality
    /// matters.
    pub placement_key: u64,
}

/// One KV cache group's block-transfer work items for a data-plane call.
/// `group_index` selects the connector (parallel to
/// [`DkvDeviceBuffers::groups`]); each group carries its own page space, so a
/// hybrid model routes each group's ops to its own connector / device tensor.
#[derive(Debug, Clone, Default)]
pub struct DkvGroupBlockOps {
    /// KV cache group index; selects the per-group connector.
    pub group_index: usize,
    /// Block ops for this group, in request page order.
    pub ops: Vec<DkvBlockOp>,
    /// Absolute page slot of `ops[0]`. A load round reads each group's matched
    /// run against this rather than as a depth of its own; `0` for an offload
    /// and for any group whose ops start at slot 0.
    pub slot_offset: usize,
    /// Root-anchored local prefix already resident before `ops[0]`.
    pub local_prefix_pages: usize,
    /// This group's window in whole blocks, or `None` for full attention.
    pub blocks_in_window: Option<usize>,
}

/// One KV cache group's ordered content keys to refresh recency for on an
/// explicit touch. Carries only the keys a touch needs (no device page id).
#[derive(Debug, Clone, Default)]
pub struct DkvGroupTouchKeys {
    /// KV cache group index; selects the per-group connector.
    pub group_index: usize,
    /// Content keys in sequence order, oldest first.
    pub keys: Vec<u64>,
}

/// Control-plane inputs for a dKV connector that mach's KV geometry
/// ([`DkvDeviceBuffers`]) does not itself carry.
#[derive(Debug, Clone, Default)]
#[allow(clippy::struct_excessive_bools)] // independent connector switches
pub struct DkvControlPlane {
    /// Co-located dKV server address, e.g. an `ipc://` or `tcp://` endpoint.
    pub block_store_endpoint: String,
    /// Tensor-parallel degree; `0` keeps the connector's shard-count default.
    pub tp_degree: usize,
    /// Whether the model uses multi-head latent attention (single shard).
    pub is_mla: bool,
    /// Trusted multi-tenant deployment identity. dKV keys one store per tenant
    /// and refuses a handshake without one (CLIN-1521), so
    /// `ConnectorConfig::validate` rejects an empty `tenant_id`; every caller
    /// must name its tenant before bring-up.
    pub tenant_id: String,
    /// Layout-compatibility fingerprint sent during the dKV handshake. A
    /// reconnect may reattach only when this matches the server's held store.
    pub kv_config_hash: u64,
    /// GPUs this engine contributes to the tenant. dKV sizes the tenant's store
    /// region to `per_gpu_slice * tenant_gpu_count`, so a `0` here (the default)
    /// is clamped to 1 server-side — sizing a TP>1 tenant's region for a single
    /// GPU. Set only alongside a non-empty `tenant_id`.
    pub tenant_gpu_count: u32,
    /// CUDA device ordinals backing `tenant_gpu_count`, in device order. Empty
    /// unless a `tenant_id` is set.
    pub tenant_gpu_device_ids: Vec<u64>,
    /// Unique store namespace per KV group, parallel to
    /// [`DkvDeviceBuffers::groups`]: [`for_leaves`][Self::for_leaves] fills
    /// it, and a group bring-up refuses a list without one id per group.
    /// Duplicate kinds (two full-attention groups) are fine; duplicate ids
    /// are not.
    pub group_ids: Vec<i32>,
    /// Parallel to [`group_ids`][Self::group_ids]: wire recency (`1` full
    /// sequence, `2` sliding window, `3` recurrent). Empty infers sliding iff
    /// the id is 2.
    pub group_recencies: Vec<i32>,
    /// Parallel to [`group_ids`][Self::group_ids]: the group's single shard
    /// serves every device (MLA latent, indexer K), so only one shard
    /// participates and its blocks are broadcast. Empty falls back to
    /// [`is_mla`][Self::is_mla] for every group.
    pub group_replicated: Vec<bool>,
    /// Metric-class tag signal parallel to [`group_ids`][Self::group_ids]:
    /// `true` is windowed, `false` is full attention.
    pub group_kinds: Vec<bool>,
    /// Per-device compute-stream handles (`device_id -> CUstream as u64`).
    /// Threaded into `ConnectorConfig::compute_streams` to order a device's
    /// copies against MAX's compute stream (same-host fast path); absent or `0`
    /// routes that device's transfers over NIXL.
    pub compute_streams: HashMap<u64, u64>,
    /// Mach's own bounds on the dKV load path (see [`DkvLoadGuard`]). Mach gives
    /// up well before dKV's 5 s per-RPC serving timeout and breaks the circuit.
    pub load_guard: DkvLoadGuard,
    /// Overrides the connector's `plan_ttl`, the client-authoritative window a
    /// `LoadPlan` stays valid for between planning and transfer. `None` keeps
    /// the connector's built-in default.
    ///
    /// A sibling of `load_guard` rather than a field on it, because that guard
    /// is mach's own give-up budget and never reaches dKV, while this is passed
    /// through to `ConnectorConfig`. It matters that mach can set it at all:
    /// dKV's advertised reader-lease deadline can only shorten this bound, so
    /// without a knob here the connector's built-in default is the ceiling and
    /// no operator change on either side can raise it.
    pub plan_ttl: Option<Duration>,
    /// Whether the engine runs the overlap loop, whose compute stream already
    /// carries the next forward pass when a load is planned. Only there does
    /// ordering a load behind that stream cost anything, so only there is the
    /// ordering turned off; Mach's leases keep freshly claimed pages quiescent.
    pub under_overlap: bool,
    /// Threaded into `ConnectorConfig::overlap_peer_lookups`: a hinted lookup
    /// asks its first peer while the co-located dKV is still answering.
    pub overlap_peer_lookups: bool,
    /// Passed through to `ConnectorConfig::sequence_major_striping`: place
    /// each offloaded block by its placement key, one region per key.
    pub sequence_major_striping: bool,
    /// Passed through to `ConnectorConfig::page_manager_page_bytes`: the page
    /// Mach computes from the live cache's advertised padded block sizes.
    /// `None`, the default, leaves dKV to choose.
    pub page_manager_page_bytes: Option<u64>,
    /// Reads the share another engine wrote at
    /// [`kv_config_hash`](Self::kv_config_hash) instead of owning one, landing
    /// in each group's pages only the part of the writer's blocks the group
    /// holds (`ConnectorConfig::reader_only` and `slices`). `None` owns a
    /// share.
    pub sliced_read: Option<DkvSlicedRead>,
}

/// What a sliced reader reads of a writer's share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DkvSlicedRead {
    /// Every group the writer's share advertises, in its order. A read-only
    /// attach must present exactly these, so the reader advertises them all,
    /// the groups past its own included.
    pub writer_groups: Vec<DkvShareGroup>,
    /// The runs of the writer's block that each of the reader's groups holds.
    /// Parallel to [`DkvControlPlane::group_ids`], whose groups are the
    /// writer's leading ones.
    pub runs: Vec<Vec<DkvByteRun>>,
    /// Whether each group's runs may cover only part of its pages, because
    /// other readers of other shares fill the rest: a decoder gathering a
    /// page from every pipeline stage's share. A gathering engine checks
    /// that its readers together tile each page with [`check_gather_tiles`].
    ///
    /// [`check_gather_tiles`]: crate::check_gather_tiles
    pub partial: bool,
}

/// One group of a share as its handshake advertises it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DkvShareGroup {
    pub id: i32,
    /// Bytes of one block, its padding included.
    pub block_bytes: u64,
    pub recency: i32,
}

/// Bytes at `source` in a writer's page that land at `destination` in the
/// reader's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DkvByteRun {
    pub source: usize,
    pub destination: usize,
    pub len: usize,
}

impl DkvControlPlane {
    /// Name one group per cacheable leaf: wire id `leaf + 1` (stable whatever
    /// scratch leaves sit between), recency by kind, windowed tag and
    /// replication per leaf. `leaves` is in group order (the order of
    /// [`DkvDeviceBuffers::from_leaf_views`]).
    #[must_use]
    pub fn for_leaves(mut self, leaves: &[DkvLeafUnit]) -> Self {
        self.group_ids = leaves.iter().map(|l| i32::from(l.leaf) + 1).collect();
        self.group_recencies = leaves
            .iter()
            .map(|l| match l.kind {
                DkvLeafKind::Window => RECENCY_SLIDING_WINDOW,
                DkvLeafKind::Full => RECENCY_FULL_SEQUENCE,
                DkvLeafKind::Recurrent => RECENCY_RECURRENT,
            })
            .collect();
        self.group_kinds = leaves
            .iter()
            .map(|l| matches!(l.kind, DkvLeafKind::Window))
            .collect();
        self.group_replicated = leaves.iter().map(|l| l.replicated_across_tp).collect();
        self
    }

    /// Whether group `i` holds a recurrent leaf's rungs.
    #[must_use]
    pub fn group_is_recurrent(&self, i: usize) -> bool {
        self.group_recencies.get(i) == Some(&RECENCY_RECURRENT)
    }

    /// Which rungs dKV takes over this control plane: none without a rung
    /// group. A rung costs dKV the room of about a hundred KV pages or more,
    /// so dKV skips the ones a deeper rung of the same request supersedes.
    /// Not a setting: no second policy has a use yet.
    #[cfg(feature = "dkv")]
    #[must_use]
    pub fn rung_saves(&self) -> engine_kv::RungSaves {
        if self.group_recencies.contains(&RECENCY_RECURRENT) {
            engine_kv::RungSaves::PromptAndDeepestGenerated
        } else {
            engine_kv::RungSaves::None
        }
    }

    /// Build a control plane from an `endpoint`, a `tenant_id` (required: dKV
    /// keys one store per tenant and refuses a handshake without one, so an
    /// empty tenant cannot validate), and per-device `compute_streams` (one
    /// entry per participating device, so tensor-parallel and multi-device
    /// deployments are covered), leaving the remaining non-MLA fields at their
    /// dKV defaults in this crate.
    #[must_use]
    pub fn new_with(
        endpoint: String,
        tenant_id: String,
        compute_streams: HashMap<u64, u64>,
        tenant_gpu_device_ids: Vec<u64>,
    ) -> Self {
        // The tenant GPU fields ride only with a named tenant (an empty tenant
        // is rejected at handshake anyway); `tenant_gpu_count` is just the
        // device-id count, so the caller passes the ids and we size from them.
        let has_tenant = !tenant_id.is_empty();
        Self {
            block_store_endpoint: endpoint,
            tenant_id,
            compute_streams,
            tenant_gpu_count: if has_tenant {
                u32::try_from(tenant_gpu_device_ids.len()).unwrap_or(0)
            } else {
                0
            },
            tenant_gpu_device_ids: if has_tenant {
                tenant_gpu_device_ids
            } else {
                Vec::new()
            },
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[cfg(feature = "dkv")]
    #[test]
    fn the_recency_constants_are_the_wire_recencies_up_to_the_highest() {
        use dkv_proto::GroupRecency;
        assert_eq!(RECENCY_FULL_SEQUENCE, GroupRecency::FullSequence as i32);
        assert_eq!(RECENCY_SLIDING_WINDOW, GroupRecency::SlidingWindow as i32);
        assert_eq!(RECENCY_RECURRENT, GroupRecency::Recurrent as i32);
        assert!(
            GroupRecency::try_from(RECENCY_RECURRENT + 1).is_err(),
            "a wire recency past Recurrent: add its constant and raise \
             engine_disagg::MAX_SHARE_RECENCY"
        );
    }

    #[test]
    fn new_with_sets_endpoint_tenant_and_streams_and_defaults_the_rest() {
        let mut streams = HashMap::new();
        streams.insert(0_u64, 42_u64);
        let cp = DkvControlPlane::new_with(
            "ipc:///tmp/dkv.sock".to_owned(),
            "tenant-a".to_owned(),
            streams,
            vec![0, 1],
        );

        assert_eq!(cp.block_store_endpoint, "ipc:///tmp/dkv.sock");
        assert_eq!(cp.tenant_id, "tenant-a");
        assert_eq!(cp.compute_streams.get(&0), Some(&42));
        // The tenant GPU fields ride with the named tenant, sized from the ids.
        assert_eq!(cp.tenant_gpu_count, 2);
        assert_eq!(cp.tenant_gpu_device_ids, vec![0, 1]);
        // Everything else stays at its non-MLA default so a caller opts into
        // TP / hybrid explicitly.
        assert_eq!(cp.tp_degree, 0);
        assert!(!cp.is_mla);
        assert_eq!(cp.kv_config_hash, 0);
        assert!(cp.group_ids.is_empty());
    }

    fn valid_buffers() -> DkvDeviceBuffers {
        DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![DkvGroupBuffers {
                total_num_pages: 4,
                shards: vec![DkvShardBuffers {
                    device_id: 0,
                    units: vec![DkvBufferUnit {
                        ptr: 0x1000,
                        len: 4096,
                    }],
                }],
            }],
        }
    }

    #[test]
    fn validate_accepts_well_formed_geometry() {
        assert!(
            valid_buffers()
                .validate(&DkvControlPlane::default())
                .is_ok()
        );
    }

    #[test]
    fn validate_rejects_zero_page_group() {
        let mut b = valid_buffers();
        b.groups[0].total_num_pages = 0;
        assert!(b.validate(&DkvControlPlane::default()).is_err());
    }

    #[test]
    fn validate_rejects_non_divisible_shard() {
        let mut b = valid_buffers();
        b.groups[0].shards[0].units[0].len = 4097; // not a multiple of 4 pages
        assert!(b.validate(&DkvControlPlane::default()).is_err());
    }

    #[test]
    fn validate_checks_group_ids_parity() {
        let b = valid_buffers(); // one group
        let cp = DkvControlPlane {
            group_ids: vec![1, 2], // two ids for one group
            ..Default::default()
        };
        assert!(b.validate(&cp).is_err());
        // Empty group_ids is the single-full-attention default and stays valid.
        assert!(b.validate(&DkvControlPlane::default()).is_ok());
    }

    #[test]
    fn validate_checks_group_kinds_parity() {
        let b = valid_buffers(); // one group
        let cp = DkvControlPlane {
            group_kinds: vec![true, false], // two kinds for one group
            ..Default::default()
        };
        assert!(b.validate(&cp).is_err());
        // Empty group_kinds stays valid here.
        assert!(b.validate(&DkvControlPlane::default()).is_ok());
    }

    /// A mirror copies each landed page from its shard at the same offset in
    /// its own unit: page `p` of `src` to page `p` of `dst`, one stride each,
    /// a run of consecutive pages as one copy.
    #[test]
    fn mirror_copies_move_each_page_to_the_same_slot_on_every_mirror() {
        let m = DkvGroupMirrors {
            page_bytes: 0x100,
            units: vec![
                DkvMirrorUnit {
                    device_index: 2,
                    src_device: 0,
                    offset: 0x1_0000,
                },
                DkvMirrorUnit {
                    device_index: 3,
                    src_device: 1,
                    offset: 0x1_0000,
                },
            ],
        };
        let copies = m.copies(&[5, 6, 7, 2, 9]);
        assert_eq!(copies.len(), 2);
        assert_eq!(copies[0].0, 2);
        let page = |offset, len| engine_core::ArenaCopy {
            dst_offset: offset,
            src_device: 0,
            src_offset: offset,
            len,
        };
        assert_eq!(
            copies[0].1,
            vec![
                page(0x1_0500, 0x300),
                page(0x1_0200, 0x100),
                page(0x1_0900, 0x100),
            ]
        );
        assert_eq!(copies[1].0, 3);
        assert_eq!(copies[1].1[0].src_device, 1);
        assert_eq!(copies[1].1[0].src_offset, 0x1_0500);
        assert!(m.copies(&[]).iter().all(|(_, c)| c.is_empty()));
        assert!(DkvGroupMirrors::default().copies(&[1, 2]).is_empty());
    }

    /// One control-plane group per leaf (`leaf + 1`), and the exemption
    /// [`DkvDeviceBuffers::validate`] grants a replicated leaf: eight
    /// registered shards under a `tp_degree` of one are fine while every leaf
    /// is replicated, and refused the moment they are not, because the
    /// connector would transfer only shard 0's KV. Built at `tp_degree` 1 over
    /// eight shards on purpose -- at `tp_degree` 8 the non-replicated arm
    /// passes on the counts alone, so the exemption would not be what is
    /// tested -- and on eight distinct arenas, as a real TP8 replica registers
    /// them. The connector's block for each group is that group's own page.
    #[test]
    fn a_replicated_leaf_is_served_by_one_shard_at_any_tp_degree() {
        let page_bytes = [4_096_u64, 32_768];
        let mut offset = 0_u64;
        let leaves: Vec<DkvLeafUnit> = page_bytes
            .iter()
            .enumerate()
            .map(|(leaf, &page_bytes)| {
                let blocks = 3;
                let unit = DkvLeafUnit {
                    leaf: u16::try_from(leaf).expect("two leaves"),
                    kind: DkvLeafKind::Full,
                    replicated_across_tp: true,
                    page_bytes,
                    blocks,
                    offset,
                    len: blocks * page_bytes,
                };
                offset += unit.len;
                unit
            })
            .collect();
        let arenas: Vec<DkvArena> = (0..8)
            .map(|device| DkvArena {
                device_id: device,
                ptr: 0x1_0000_0000 * usize::try_from(device + 1).expect("eight devices"),
                len: usize::try_from(offset).expect("an arena fits usize"),
                single_allocation: true,
                #[cfg(feature = "dkv")]
                memory: None,
            })
            .collect();
        let cp = DkvControlPlane {
            block_store_endpoint: "ipc:///tmp/dkv.sock".to_owned(),
            tenant_id: "t".to_owned(),
            ..DkvControlPlane::default()
        }
        .for_leaves(&leaves);
        assert_eq!(cp.group_ids, [1, 2]);
        assert_eq!(cp.group_recencies, [RECENCY_FULL_SEQUENCE; 2]);
        assert_eq!(cp.group_kinds, [false; 2]);
        assert_eq!(cp.group_replicated, [true; 2]);

        let bufs =
            DkvDeviceBuffers::from_leaf_views(128, &leaves, &arenas).expect("two leaves tile");
        let one_shard = DkvControlPlane {
            tp_degree: 1,
            ..cp.clone()
        };
        bufs.validate(&one_shard)
            .expect("a replicated leaf transfers from one shard");
        let sharded = DkvControlPlane {
            group_replicated: vec![false; 2],
            ..one_shard
        };
        assert!(
            bufs.validate(&sharded).is_err(),
            "a non-replicated leaf must transfer from all eight shards"
        );
        for (i, leaf) in leaves.iter().enumerate() {
            let g = &bufs.groups[i];
            assert_eq!(g.shards.len(), 8);
            let bytes: usize = g.shards[0].units.iter().map(|u| u.len).sum();
            assert_eq!((bytes / g.total_num_pages) as u64, leaf.page_bytes);
        }
    }

    #[test]
    fn validate_rejects_tp_degree_below_shard_count() {
        // Two shards but a non-MLA tp_degree of 1: the connector would key and
        // transfer only shard 0, silently dropping shard 1's KV.
        let b = DkvDeviceBuffers {
            page_size: 16,
            arenas: Vec::new(),
            groups: vec![DkvGroupBuffers {
                total_num_pages: 4,
                shards: vec![
                    DkvShardBuffers {
                        device_id: 0,
                        units: vec![DkvBufferUnit {
                            ptr: 0x1000,
                            len: 4096,
                        }],
                    },
                    DkvShardBuffers {
                        device_id: 1,
                        units: vec![DkvBufferUnit {
                            ptr: 0x9000,
                            len: 4096,
                        }],
                    },
                ],
            }],
        };
        let short = DkvControlPlane {
            tp_degree: 1,
            ..Default::default()
        };
        assert!(b.validate(&short).is_err());
        // A matching degree, and the derive-from-shards default (0), are fine.
        let matching = DkvControlPlane {
            tp_degree: 2,
            ..Default::default()
        };
        assert!(b.validate(&matching).is_ok());
        assert!(b.validate(&DkvControlPlane::default()).is_ok());
    }
}
