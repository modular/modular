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
//! Configuration and model-parameter value types.
//!
//! Pure CPU value types — no GPU handles, no I/O.

use std::num::{NonZeroU32, NonZeroUsize};

use smallvec::SmallVec;

use crate::dtype::Dtype;

/// A single computed quantity that can appear in a KV group's eager
/// dispatch-metadata record. The scheduler resolves each field to its
/// runtime value in `build_metadata_inputs`; the executor wires the
/// resulting flat `i64` buffer into the model input map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchMetadataField {
    /// Number of sequences in the batch.
    BatchSize,
    /// Batch-max active query width (full prompt length on prefill, 1 on
    /// decode).
    QMaxSeqLen,
    /// Split-K partition fan-out for the flash-attention reduction.
    NumPartitions,
    /// Batch-max valid KV length (cached tokens + active tokens this step).
    MaxCacheValidLen,
    /// Row count of the mixed-step split's decode view, 0 when the step
    /// does not split.
    DecodeBatchSize,
    /// The decode view's max query width, 0 when the step does not split.
    DecodeQMaxSeqLen,
    /// The decode view's split-K fan-out, 0 when the step does not split.
    DecodeNumPartitions,
}

/// Where a KV group's dispatch-metadata record lives.
///
/// Host dispatch reads a borrowed scalar record; accelerator dispatch reads
/// an uploaded device record, so device residency requires an
/// actual device buffer refreshed per step rather than a borrowed host
/// pointer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MetadataResidency {
    #[default]
    Host,
    Device,
}

/// Model-defined layout of a KV group's eager dispatch-metadata record.
///
/// The record is the flat `i64` buffer the attention kernel reads to size
/// its launch. Different attention kernels key on different quantities, so
/// each KV group declares its own ordered field list. The default
/// ([`Self::split_k`]) reproduces the split-K flash-attention record
/// byte-for-byte; a group whose kernel keys only on a subset (e.g. batch
/// size and cache length) declares a shorter record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchMetadataSchema {
    pub fields: SmallVec<[DispatchMetadataField; 4]>,
    pub residency: MetadataResidency,
    /// How [`DispatchMetadataField::NumPartitions`] is sized.
    pub partition_policy: PartitionPolicy,
    /// The model's kernels never read this record; they pick their own split.
    /// It stays a graph input but adds no field to a decode capture key, and
    /// `NumPartitions` stages as 1, so eager and replay feed it the same bytes.
    pub unread: bool,
}

/// How the host tier allocates its pinned staging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HostStagingAlloc {
    /// One host mapping registered with the GPU in chunks.
    #[default]
    Registered,
    /// One driver host allocation per chunk, which compaction cannot migrate.
    Driver,
}

/// The in-process host/disk KV tier an operator asked for: pinned host
/// staging, over a disk last level unless its cap is 0.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HostTierConfig {
    /// Bytes of pinned host staging, rounded down to whole huge blocks.
    pub host_bytes: usize,
    /// Directory of the disk level, deleted at shutdown; `None` creates one
    /// under the system temp dir.
    pub disk_dir: Option<String>,
    /// Byte cap of the disk level; `None` is twice the device page pool and
    /// `Some(0)` turns the disk level off.
    pub disk_max_bytes: Option<usize>,
    /// Open the disk level with `O_DIRECT`.
    pub disk_direct_io: bool,
    /// Encrypt the disk level's blocks with a per-process in-memory key.
    #[serde(default)]
    pub disk_encryption: bool,
    /// `mlock` registered staging.
    pub staging_mlock: bool,
    pub staging_alloc: HostStagingAlloc,
    /// Concurrent host-to-device onload copies; `None` is the connector's
    /// default.
    pub onload_lanes: Option<usize>,
    /// Disk I/O worker threads; `None` is the connector's default.
    pub disk_workers: Option<usize>,
}

/// The rule a group's [`DispatchMetadataField::NumPartitions`] follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartitionPolicy {
    /// `engine_kv::dispatch::compute_num_partitions`, or MLA decode's curve
    /// for a group with `num_q_heads`.
    #[default]
    Legacy,
    /// SM100 decode over a split K/V cache (key wider than value), whose
    /// kernel launches exactly the metadata count: a port of
    /// `mha_split_kv_decode_num_partitions`
    /// (`max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo`),
    /// bounded by the group's sliding window.
    Ladder512,
    /// A kernel that sizes its own split and reads no host count: AMD sparse
    /// MLA decode (`attention.mla.graph.decode.paged.sparse` derives it from the
    /// batch and top-k width, `amd_mla_decode_dispatch_scalars` in
    /// `mha_decode_partition_heuristic.mojo`). The field holds 1, so it never
    /// moves with the cache length and decode keys only on the batch size.
    SelfSized,
}

impl DispatchMetadataSchema {
    /// The standard split-K flash-attention record:
    /// `[batch_size, q_max_seq_len, num_partitions, max_cache_valid_len]`.
    #[must_use]
    pub fn split_k() -> Self {
        use DispatchMetadataField::{BatchSize, MaxCacheValidLen, NumPartitions, QMaxSeqLen};
        Self {
            fields: SmallVec::from_slice(&[BatchSize, QMaxSeqLen, NumPartitions, MaxCacheValidLen]),
            residency: MetadataResidency::Host,
            partition_policy: PartitionPolicy::Legacy,
            unread: false,
        }
    }

    /// MLA's record: `[batch_size, q_max_seq_len, num_partitions]` for the
    /// whole batch, then the mixed-step split's decode view
    /// `[decode_batch_size, decode_q_max_seq_len, decode_num_partitions]`,
    /// device-resident. Values 3-5 are read by the split route of the
    /// combined MLA ops; the reference is `MLAAttnKey.pack_into` in
    /// `max/python/max/nn/kv_cache/utils.py`. `max_cache_valid_len`
    /// is absent because MLA carries it in `max_cache_length` instead.
    #[must_use]
    pub fn mla() -> Self {
        Self {
            fields: SmallVec::from_slice(&Self::MLA_FIELDS),
            residency: MetadataResidency::Device,
            partition_policy: PartitionPolicy::Legacy,
            unread: false,
        }
    }

    /// The fields of [`Self::mla`].
    const MLA_FIELDS: [DispatchMetadataField; 6] = [
        DispatchMetadataField::BatchSize,
        DispatchMetadataField::QMaxSeqLen,
        DispatchMetadataField::NumPartitions,
        DispatchMetadataField::DecodeBatchSize,
        DispatchMetadataField::DecodeQMaxSeqLen,
        DispatchMetadataField::DecodeNumPartitions,
    ];

    /// Device-resident `[batch_size, max_cache_valid_len]` record for kernels
    /// that derive their own split from the cache length. There is no
    /// `NumPartitions` field and no eighth slot.
    #[must_use]
    pub fn device_batch_cache_length() -> Self {
        use DispatchMetadataField::{BatchSize, MaxCacheValidLen};
        Self {
            fields: SmallVec::from_slice(&[BatchSize, MaxCacheValidLen]),
            residency: MetadataResidency::Device,
            partition_policy: PartitionPolicy::Legacy,
            unread: false,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Index of the decode view's first field, or `None` for a schema
    /// without one — the width a pre-decode-view export declares.
    #[must_use]
    pub fn decode_view_start(&self) -> Option<usize> {
        self.fields
            .iter()
            .position(|f| *f == DispatchMetadataField::DecodeBatchSize)
    }

    /// Values the host `mla_num_partitions` scalar carries: one per view.
    #[must_use]
    pub fn host_num_partitions_len(&self) -> usize {
        host_scalar_width(&self.fields)
    }
}

/// Values the host `mla_num_partitions` scalar carries: one per view.
const fn host_scalar_width(fields: &[DispatchMetadataField]) -> usize {
    let mut scalar = 1;
    let mut field = 0;
    while field < fields.len() {
        if matches!(fields[field], DispatchMetadataField::DecodeNumPartitions) {
            scalar += 1;
        }
        field += 1;
    }
    scalar
}

impl Default for DispatchMetadataSchema {
    fn default() -> Self {
        Self::split_k()
    }
}

/// Consecutive token positions a decode context parallel rank holds before
/// the next rank takes over: position `p` lives on rank `(p / interleave) %
/// dcp_size`. Fixed at 1, the only layout the graph builds.
///
/// Whatever stores a DCP rank's device pages outside the engine (dKV's
/// `kv_config_hash`) folds this value, because it decides which tokens a
/// rank's page holds. Making it configurable (MAX-1126) must replace this
/// constant with the configured value at those folds, or a store written
/// under one interleave would serve another.
pub const DCP_POSITION_INTERLEAVE: usize = 1;

/// Whether a paged group's pages are shared through the prefix cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageCaching {
    /// Published to the prefix cache and every tier.
    Shared,
    /// A drafter's window, such as a `DSpark` draft group's. The drafter reads
    /// it only from the prompt end on, so a prefix hit needs only the part of
    /// the window ending at the prompt end that lies below the hit, and stops
    /// where that part starts when its pages are gone: the draft's KV at a
    /// position is a function of the target's state there, so the forward
    /// rebuilds it exactly. The pool keeps only each request's prompt-end and
    /// generation-end windows and never saves its pages to a tier.
    Replayed,
    /// A request-private window that a prefix hit rebuilds by replaying the
    /// tokens below the hit: freed on release or slide-out, never saved.
    Private,
}

/// How a KV group stores its rows, and so how its pages are demanded,
/// reclaimed and shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvStorage {
    /// Full attention: every page of the sequence stays resident.
    /// `sparse_offload` lets Hybrid `HiSparse` release device pages the host
    /// mirror holds ("Sparse offload" in `max/mach/docs/kv-cache.md`).
    Full {
        caching: PageCaching,
        sparse_offload: bool,
        dcp: Dcp,
    },
    /// Sliding-window attention: sized to the last `tokens` tokens, and
    /// frees pages that slide out.
    Window {
        tokens: NonZeroUsize,
        caching: PageCaching,
    },
    /// A per-request scratch ring of `rows` rows (#105708's
    /// `state_ring_rows`): one block a request, never published or evicted,
    /// addressed `block * rows + position % rows` rather than by page and
    /// in-page slot.
    Ring { rows: NonZeroU32 },
}

impl KvStorage {
    pub const FULL: Self = Self::Full {
        caching: PageCaching::Shared,
        sparse_offload: false,
        dcp: Dcp::Off,
    };

    /// A shared window of `tokens`.
    ///
    /// # Panics
    /// On a zero window.
    #[must_use]
    pub const fn window(tokens: usize) -> Self {
        let Some(tokens) = NonZeroUsize::new(tokens) else {
            panic!("a sliding window holds at least one token");
        };
        Self::Window {
            tokens,
            caching: PageCaching::Shared,
        }
    }

    /// A shared window of `window` tokens, or full attention for `None`.
    ///
    /// # Panics
    /// On a zero window.
    #[must_use]
    pub const fn paged(window: Option<usize>) -> Self {
        match window {
            Some(tokens) => Self::window(tokens),
            None => Self::FULL,
        }
    }

    /// # Panics
    /// On zero rows.
    #[must_use]
    pub const fn ring(rows: u32) -> Self {
        let Some(rows) = NonZeroU32::new(rows) else {
            panic!("a ring holds at least one row");
        };
        Self::Ring { rows }
    }

    /// # Panics
    /// On a window or ring, which do not address rows by position.
    #[must_use]
    pub const fn with_dcp(self, dcp: Dcp) -> Self {
        let Self::Full {
            caching,
            sparse_offload,
            ..
        } = self
        else {
            panic!("only a full-attention group shards by position");
        };
        Self::Full {
            caching,
            sparse_offload,
            dcp,
        }
    }
}

/// Decode context parallelism (DCP) over a full-attention group's positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dcp {
    Off,
    /// Position `p` lives on rank `(p / interleave) % size`, in that rank's
    /// own pages, through the same lookup table (MAX's
    /// `ContextParallelLayout`); [`KVCacheConfig::dcp_slot_of`] states the
    /// mapping. `interleave` is the export's context-parallel interleave.
    On {
        size: NonZeroUsize,
        interleave: NonZeroUsize,
    },
}

impl Dcp {
    /// The layout an export records as a pair: `Off` for one rank.
    ///
    /// # Errors
    /// [`KVCacheConfigError::InvalidDcp`] for a zero, or an interleave over
    /// one rank, so a typo surfaces instead of serving another layout.
    pub fn new(size: usize, interleave: usize) -> Result<Self, KVCacheConfigError> {
        match (NonZeroUsize::new(size), NonZeroUsize::new(interleave)) {
            (Some(size), Some(interleave)) if size.get() > 1 => Ok(Self::On { size, interleave }),
            (Some(_), Some(interleave)) if interleave.get() == 1 => Ok(Self::Off),
            _ => Err(KVCacheConfigError::InvalidDcp { size, interleave }),
        }
    }

    #[must_use]
    pub fn size(self) -> usize {
        match self {
            Self::Off => 1,
            Self::On { size, .. } => size.get(),
        }
    }

    #[must_use]
    pub fn interleave(self) -> usize {
        match self {
            Self::Off => 1,
            Self::On { interleave, .. } => interleave.get(),
        }
    }
}

/// The attention a KV group's kernels run, which decides its head counts and
/// how its pages replicate across tensor parallelism.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvAttn {
    /// `q_heads` and the causal `mask_window`, when the cache record carries
    /// them; the mask does not size storage.
    Mha {
        q_heads: Option<NonZeroUsize>,
        mask_window: Option<NonZeroUsize>,
    },
    /// One latent per token (`num_kv_heads` 1) that every device replicates.
    /// `q_heads` counts all devices and drives the split-K fan-out; read it
    /// through [`KVCacheConfig::q_heads_per_device`].
    Mla { q_heads: NonZeroUsize },
    /// An MSA indexer's key cache (MAX's `MSAIndexKVCacheParams`): one key
    /// head every device of an attention replica holds whole.
    MsaIndex,
}

/// What a KV group's elements are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvQuant {
    None,
    /// Packable as NVFP4 under `--kv-cache-dtype float4_e2m1fn`, inert until
    /// requested. One
    /// E4M3 scale covers `block` elements; the trailing `fp8_tail` elements
    /// of each row stay FP8 (MAX's `fp8_tail_dim`: an MLA latent's rope
    /// dims). `prefill_convert_top_k` is the rows a sparse MLA prefill
    /// converts to FP8 per query token, with scratch [`crate::kv_sizing`]
    /// reserves.
    Fp4 {
        block: NonZeroUsize,
        fp8_tail: usize,
        prefill_convert_top_k: Option<NonZeroUsize>,
    },
    /// Another group's quantization scales, paged with it, so it may use a
    /// dtype no attention cache does.
    Scales,
}

impl KvAttn {
    pub const MHA: Self = Self::Mha {
        q_heads: None,
        mask_window: None,
    };

    /// # Panics
    /// On zero heads.
    #[must_use]
    pub const fn mla(q_heads: usize) -> Self {
        let Some(q_heads) = NonZeroUsize::new(q_heads) else {
            panic!("MLA reads at least one query head");
        };
        Self::Mla { q_heads }
    }
}

/// Per-cache-type KV cache parameters. A model with uniform attention
/// (e.g. `LLaMA`) has one [`KVCacheConfig`]. A model with interleaved
/// sliding/global attention (e.g. Gemma 4) has two.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KVCacheConfig {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Cache planes per page: 2 for a paired K+V group, 1 for one plane: a
    /// K-only or latent cache (e.g. an index/score cache or an MLA latent),
    /// or a packed K|V row, whose `head_dim` is the key's and value's widths
    /// together (a split K/V group, e.g. `MiMo`'s 192 + 128 = 320).
    pub arity: usize,
    /// Element dtype of the cache blocks. bf16 for standard attention.
    pub dtype: Dtype,
    /// Layout of this group's eager dispatch-metadata record. Defaults to
    /// the split-K flash-attention record; a group with a differently-keyed
    /// attention kernel declares its own.
    pub dispatch_metadata: DispatchMetadataSchema,
    /// Tokens of sequence position one in-page storage slot covers. `1` for
    /// every group that stores one entry per token; a compressed group whose
    /// entries are shared by consecutive runs of tokens sets `ratio` here and
    /// one slot holds `ratio` tokens. Token `pos`'s entry lives at page
    /// `pos / page_size`, in-page slot `(pos % page_size) / tokens_per_slot` —
    /// true `pos // ratio` addressing, not one slot per token.
    ///
    /// The stride-padding planner is a consumer.
    pub tokens_per_slot: NonZeroUsize,
    /// The bytes a padded page stride must be a multiple of, or `None` (the
    /// default) for a group whose kernels address a packed page only.
    /// Declaring one lets the pool pad this group's pages — a few percent
    /// each — onto a divisor of a smaller huge page, which is how the Jenga
    /// planner keeps a huge page tractable when a group's raw page bytes
    /// import a large prime (V4.1's 68-byte MXFP4 index keys carry a 17).
    /// Such a group's kernels are byte-stride-aware: they take the page
    /// stride as a runtime input and address `(block, row-in-block)`, never
    /// one flat row coordinate over the view. MAX's
    /// `KVLeafRegion.stride_alignment`, which the export records per group.
    pub stride_alignment: Option<u64>,
    pub storage: KvStorage,
    pub attn: KvAttn,
    pub quant: KvQuant,
}

/// Where one token position's entry lives under decode context parallelism
/// ([`KVCacheConfig::dcp_slot_of`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DcpSlot {
    /// The DCP rank that stores the position.
    pub rank: usize,
    /// The rank's slot, counted over its own positions in order.
    pub local_slot: usize,
    /// The lookup-table column (the logical page) the slot lives in.
    pub page: usize,
    /// The row inside that rank's device page.
    pub row: usize,
}

impl KVCacheConfig {
    /// The sliding window in tokens, or `None` for a full or ring group.
    #[must_use]
    pub fn sliding_window(&self) -> Option<usize> {
        match self.storage {
            KvStorage::Window { tokens, .. } => Some(tokens.get()),
            KvStorage::Full { .. } | KvStorage::Ring { .. } => None,
        }
    }

    /// A ring group's rows, or `None` for a paged group.
    #[must_use]
    pub fn ring_rows(&self) -> Option<u32> {
        match self.storage {
            KvStorage::Ring { rows } => Some(rows.get()),
            KvStorage::Full { .. } | KvStorage::Window { .. } => None,
        }
    }

    /// How a paged group shares its pages, or `None` for a ring, which has no
    /// caching of its own.
    #[must_use]
    pub fn caching(&self) -> Option<PageCaching> {
        match self.storage {
            KvStorage::Full { caching, .. } | KvStorage::Window { caching, .. } => Some(caching),
            KvStorage::Ring { .. } => None,
        }
    }

    /// The group's decode context parallel layout: [`Dcp::Off`] for every
    /// group but a full-attention one, since only it addresses rows by the
    /// token's own position.
    #[must_use]
    pub fn dcp(&self) -> Dcp {
        match self.storage {
            KvStorage::Full { dcp, .. } => dcp,
            KvStorage::Window { .. } | KvStorage::Ring { .. } => Dcp::Off,
        }
    }

    /// The MLA latent's query heads across all devices, or `None` for any
    /// other attention.
    #[must_use]
    pub fn num_q_heads(&self) -> Option<usize> {
        match self.attn {
            KvAttn::Mla { q_heads } => Some(q_heads.get()),
            KvAttn::Mha { .. } | KvAttn::MsaIndex => None,
        }
    }

    /// An MHA group's recorded causal mask window in tokens.
    #[must_use]
    pub fn mha_attention_mask_window(&self) -> Option<usize> {
        match self.attn {
            KvAttn::Mha { mask_window, .. } => mask_window.map(NonZeroUsize::get),
            KvAttn::Mla { .. } | KvAttn::MsaIndex => None,
        }
    }

    /// Whether every device of an attention replica of `tp_degree` devices
    /// holds the same pages of this group, so one shard serves them all: an
    /// MLA latent or an MSA index key head, unless decode context parallelism
    /// gives each rank its own positions. Wide TP, fewer KV heads than
    /// devices, is not replicated: devices in different head groups hold
    /// different heads. MAX's per-class `replicates_kv_across_tp` makes the
    /// same decision.
    #[must_use]
    pub fn replicated_across_tp(&self, tp_degree: usize) -> bool {
        matches!(self.attn, KvAttn::Mla { .. } | KvAttn::MsaIndex)
            && tp_degree > 1
            && self.dcp() == Dcp::Off
    }

    /// Whether this group stores packed NVFP4 values: `uint8` bytes of two E2M1
    /// elements each, with scales in a companion group.
    #[must_use]
    pub fn is_packed_fp4(&self) -> bool {
        matches!(self.quant, KvQuant::Fp4 { .. }) && self.dtype == Dtype::Uint8
    }

    /// Storage slots one page of `page_size` TOKENS holds for this group:
    /// `page_size / tokens_per_slot`. A compressed group's page covers the
    /// same tokens with fewer, wider-addressed entries. A ring group's
    /// pages hold its [`KvStorage::Ring`] rows instead — the override the
    /// ring's 8-slot record needs, since its slots do not tile a token
    /// page. A DCP-sharded group's device page holds one rank's share,
    /// `page_size / dcp_size` rows.
    ///
    /// # Panics
    /// Panics if `page_size` is not a multiple of `tokens_per_slot` (or of
    /// `dcp_size`); call [`Self::validate_for_page_size`] first to surface
    /// that as an error.
    #[must_use]
    pub fn slots_per_page(&self, page_size: usize) -> usize {
        if let KvStorage::Ring { rows } = self.storage {
            return usize::try_from(rows.get()).expect("ring rows fit usize");
        }
        let tokens_per_slot = self.tokens_per_slot.get();
        let dcp_size = self.dcp().size();
        assert!(
            page_size.is_multiple_of(tokens_per_slot),
            "page_size ({page_size}) must be a multiple of tokens_per_slot \
             ({tokens_per_slot}) for this KV group",
        );
        assert!(
            page_size.is_multiple_of(dcp_size),
            "page_size ({page_size}) must be a multiple of dcp_size ({dcp_size})",
        );
        page_size / tokens_per_slot / dcp_size
    }

    /// Which DCP rank stores token position `pos`, and where: the host
    /// statement of the kernels' position-to-slot helper. With `I =
    /// dcp_interleave` and `D = dcp_size`, the owner is `(pos / I) % D` and
    /// its local slot `(pos / (I * D)) * I + pos % I`, at lookup-table column
    /// `local_slot / rows` and row `local_slot % rows` of a `rows =
    /// slots_per_page` device page. The engine never needs this on its own
    /// path (lookup tables and cache lengths stay global); a page copy that
    /// crosses layouts, such as a handoff between a DCP and a non-DCP
    /// engine, does.
    ///
    /// # Panics
    /// As [`Self::slots_per_page`].
    #[must_use]
    pub fn dcp_slot_of(&self, pos: usize, page_size: usize) -> DcpSlot {
        let rows = self.slots_per_page(page_size);
        let (dcp, interleave) = (self.dcp().size(), self.dcp().interleave());
        let local_slot = pos / (interleave * dcp) * interleave + pos % interleave;
        DcpSlot {
            rank: pos / interleave % dcp,
            local_slot,
            page: local_slot / rows,
            row: local_slot % rows,
        }
    }

    /// Bytes per page on the FULL native head count, so summed over every
    /// device. Memory sizing wants [`Self::bytes_per_page_on_device`].
    #[must_use]
    pub fn bytes_per_page(&self, page_size: usize) -> usize {
        self.arity
            * self.num_layers
            * self.slots_per_page(page_size)
            * self.num_kv_heads
            * self.head_dim
            * self.dtype.size_bytes()
    }

    /// Bytes one page costs on ONE device.
    #[must_use]
    pub fn bytes_per_page_on_device(&self, page_size: usize, n_devices: usize) -> usize {
        self.arity
            * self.num_layers
            * self.slots_per_page(page_size)
            * self.kv_heads_per_device(n_devices)
            * self.head_dim
            * self.dtype.size_bytes()
    }

    /// Per-device KV-head count under tensor parallelism, mirroring MAX's
    /// `MHAKVCacheParams::n_kv_heads_per_device`: an even split when the head
    /// count divides the device count, else (wide TP) one head per device with
    /// each head replicated across a device group. Shared with split-K
    /// partition sizing so allocation and occupancy agree.
    ///
    /// # Panics
    /// Panics unless the head and device counts divide one another.
    #[must_use]
    pub fn kv_heads_per_device(&self, n_devices: usize) -> usize {
        if self.num_kv_heads.is_multiple_of(n_devices) {
            (self.num_kv_heads / n_devices).max(1)
        } else {
            assert!(
                n_devices.is_multiple_of(self.num_kv_heads),
                "num_kv_heads ({}) must divide, or be divisible by, the device \
                 count ({n_devices})",
                self.num_kv_heads,
            );
            1
        }
    }

    /// Q heads on one device: the MLA latent's [`KvAttn::Mla`] heads split by
    /// the TP degree. `None` when the group's kernel does not read a Q head
    /// count.
    ///
    /// # Panics
    /// If the head count does not divide the device count: a degree that did
    /// not would shard heads unevenly, and no MLA kernel accepts that.
    #[must_use]
    pub fn q_heads_per_device(&self, n_devices: usize) -> Option<usize> {
        self.num_q_heads().map(|q| {
            assert!(
                q.is_multiple_of(n_devices),
                "num_q_heads ({q}) must divide the device count ({n_devices})",
            );
            // A DCP group attends every head its TP ranks own over each
            // rank's share of the positions, so a device runs `dcp_size`
            // ranks' worth of heads.
            q / n_devices * self.dcp().size()
        })
    }

    /// Verify the public fields hold usable values. The fields are `pub`,
    /// so a hand-built config (embedder, test fixture) can carry
    /// values that would fault deeper in the stack; validate once at
    /// construction so the typed error surfaces early.
    ///
    /// # Errors
    /// See [`KVCacheConfigError`].
    pub fn validate(&self) -> Result<(), KVCacheConfigError> {
        if self.arity == 0 {
            return Err(KVCacheConfigError::ZeroArity);
        }
        if self.num_kv_heads == 0 {
            // A page would hold zero KV heads; the per-device shard would also
            // silently round up to one head.
            return Err(KVCacheConfigError::ZeroKvHeads);
        }
        if self.attn == KvAttn::MsaIndex && self.num_kv_heads != 1 {
            return Err(KVCacheConfigError::MsaIndexNotOneKeyHead);
        }
        if self.dtype == Dtype::Unknown {
            // `bytes_per_page` would panic in `Dtype::size_bytes()`.
            return Err(KVCacheConfigError::UnknownDtype);
        }
        if self.dispatch_metadata.is_empty() {
            // A zero-length record wires a zero-length external buffer.
            return Err(KVCacheConfigError::EmptyDispatchSchema);
        }
        match self.storage {
            // A one-token window retains only the query token's own page, so
            // it reads no history back: every page would be a prefix hit that
            // attention never looks at. SWA reclaim treats it like a zero
            // window and silently corrupts attention (SERVOPT-1627).
            KvStorage::Window { tokens, .. } if tokens.get() == 1 => {
                return Err(KVCacheConfigError::DegenerateSlidingWindow);
            }
            // A request-private or replayed page caching is defined only on
            // a sliding window.
            KvStorage::Full {
                caching: PageCaching::Private | PageCaching::Replayed,
                ..
            } => return Err(KVCacheConfigError::RebuiltGroupNotWindow),
            // A mirrored page must stay readable at the one logical slot per
            // token the host table indexes, and a DCP rank's rows are the
            // token's own positions: neither holds for a compressed slot.
            KvStorage::Full {
                sparse_offload,
                dcp,
                ..
            } if self.tokens_per_slot.get() != 1 => {
                if sparse_offload {
                    return Err(KVCacheConfigError::SparseOffloadCompressed);
                }
                if dcp != Dcp::Off {
                    return Err(KVCacheConfigError::DcpOnCompressedGroup);
                }
            }
            KvStorage::Full {
                dcp: Dcp::On { size, .. },
                ..
            } if size.get() == 1 => {
                return Err(KVCacheConfigError::InvalidDcp {
                    size: 1,
                    interleave: self.dcp().interleave(),
                });
            }
            _ => {}
        }
        // MLA needs both a Q-head count and a host-readable fan-out. Other
        // device records must match the self-partitioning kernel's layout.
        let mla = matches!(self.attn, KvAttn::Mla { .. });
        let has_num_partitions = self
            .dispatch_metadata
            .fields
            .contains(&DispatchMetadataField::NumPartitions);
        if self.dispatch_metadata.partition_policy == PartitionPolicy::Ladder512
            && (self.dispatch_metadata.residency != MetadataResidency::Host || !has_num_partitions)
        {
            return Err(KVCacheConfigError::Ladder512WithoutHostNumPartitions);
        }
        match self.dispatch_metadata.residency {
            MetadataResidency::Device => {
                if has_num_partitions && !mla {
                    return Err(KVCacheConfigError::MlaSchemaMissingQHeads);
                }
                if !has_num_partitions && mla {
                    return Err(KVCacheConfigError::MlaSchemaMissingNumPartitions);
                }
                // Reject layouts the self-partitioning kernel cannot read.
                if !has_num_partitions
                    && self.dispatch_metadata != DispatchMetadataSchema::device_batch_cache_length()
                {
                    return Err(KVCacheConfigError::UnknownDeviceSchema);
                }
            }
            MetadataResidency::Host => {
                if mla {
                    return Err(KVCacheConfigError::QHeadsOnMhaSchema);
                }
            }
        }
        Ok(())
    }

    /// Page-size half of [`Self::validate`]: the model's page size must be a
    /// multiple of this group's `tokens_per_slot` or every page would hold
    /// a fractional slot. Under DCP it must also split into `dcp_size`
    /// device pages whose rows the interleave divides (a multiple of
    /// `dcp_size * dcp_interleave`). Run for every group from the model's
    /// own validation, which owns the page size.
    ///
    /// # Errors
    /// [`KVCacheConfigError::PageSizeNotDivisible`] naming the ratio,
    /// [`KVCacheConfigError::PageSizeNotDcpDivisible`] or
    /// [`KVCacheConfigError::PageSizeNotDcpInterleaveDivisible`].
    pub fn validate_for_page_size(&self, page_size: usize) -> Result<(), KVCacheConfigError> {
        if !page_size.is_multiple_of(self.tokens_per_slot.get()) {
            return Err(KVCacheConfigError::PageSizeNotDivisible);
        }
        let dcp = self.dcp();
        if !page_size.is_multiple_of(dcp.size()) {
            return Err(KVCacheConfigError::PageSizeNotDcpDivisible);
        }
        // Logical page `k` must fill rows 0..rows of every rank's page `k`,
        // which holds only when the interleave divides the device rows.
        if !page_size.is_multiple_of(dcp.size() * dcp.interleave()) {
            return Err(KVCacheConfigError::PageSizeNotDcpInterleaveDivisible);
        }
        Ok(())
    }
}

/// Reason a [`KVCacheConfig::validate`] check failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KVCacheConfigError {
    /// `arity == 0` — a page would hold zero cache planes (no KV storage).
    ZeroArity,
    /// `num_kv_heads == 0` — a page would hold zero KV heads.
    ZeroKvHeads,
    /// `dtype == Dtype::Unknown` — `size_bytes()` has no defined value and
    /// would panic when sizing a page.
    UnknownDtype,
    /// `dispatch_metadata` has no fields — the executor would wire a
    /// zero-length dispatch-metadata buffer.
    EmptyDispatchSchema,
    /// A one-token sliding window, which reads no history back: it retains
    /// only the query token itself.
    DegenerateSlidingWindow,
    /// [`PageCaching::Private`] or [`PageCaching::Replayed`] on a group that is
    /// not a sliding window: both page cachings are defined only on a window.
    RebuiltGroupNotWindow,
    /// An MLA group on a device-resident schema whose field list omits
    /// [`DispatchMetadataField::NumPartitions`]. The group reserves no
    /// `mla_num_partitions` slot and nothing computes the fan-out its Q head
    /// count was declared for.
    MlaSchemaMissingNumPartitions,
    /// A device-resident schema that declares
    /// [`DispatchMetadataField::NumPartitions`], so meant for MLA, on a group
    /// that is not [`KvAttn::Mla`]. The dispatch heuristic selects on that
    /// field alone, so the group would silently take the flash-attention
    /// curve off `num_kv_heads` -- which is 1 for MLA, because one latent is
    /// cached per token.
    MlaSchemaMissingQHeads,
    /// A device-resident schema without `NumPartitions` on a non-MLA group
    /// that is not [`DispatchMetadataSchema::device_batch_cache_length`], the
    /// one device record without a fan-out that a kernel reads.
    UnknownDeviceSchema,
    /// A DCP layout of zero ranks, a zero interleave, or an interleave over
    /// one rank, which means nothing and is refused rather than ignored.
    InvalidDcp { size: usize, interleave: usize },
    /// DCP on a compressed group: only a group addressed one slot per token
    /// position can shard by it.
    DcpOnCompressedGroup,
    /// The page's rows do not split evenly into `dcp_size` per-rank pages.
    PageSizeNotDcpDivisible,
    /// The page is not a multiple of `dcp_size * dcp_interleave`: the
    /// interleave does not divide a rank's device page rows, so a logical
    /// page would not land in rows 0 to `rows - 1` of each rank's page.
    PageSizeNotDcpInterleaveDivisible,
    /// An MLA group on a host-resident (MHA) schema, whose heuristic reads
    /// `num_kv_heads`. The caller expected the MLA curve and did not get it.
    QHeadsOnMhaSchema,
    /// [`PartitionPolicy::Ladder512`] on a schema that is not host-resident
    /// or has no [`DispatchMetadataField::NumPartitions`]: the policy sizes
    /// the host record's count, and nothing else carries it to the kernel.
    Ladder512WithoutHostNumPartitions,
    /// The model's page size is not a multiple of `tokens_per_slot`, so a
    /// page would hold a fractional storage slot.
    PageSizeNotDivisible,
    /// `sparse_offload` on a compressed group, whose slots the host table's
    /// one logical slot per token cannot index.
    SparseOffloadCompressed,
    /// An MSA index group of more than one KV head. Its replication across
    /// TP rests on every device holding one key head whole; with more, a
    /// store would keep one device's shard and broadcast it over the others.
    MsaIndexNotOneKeyHead,
}

impl std::fmt::Display for KVCacheConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroArity => f.write_str("arity must be > 0"),
            Self::ZeroKvHeads => f.write_str("num_kv_heads must be > 0"),
            Self::UnknownDtype => f.write_str("dtype must not be Dtype::Unknown"),
            Self::EmptyDispatchSchema => {
                f.write_str("dispatch_metadata schema must have at least one field")
            }
            Self::DegenerateSlidingWindow => f.write_str("sliding_window must be > 1 when set"),
            Self::RebuiltGroupNotWindow => {
                f.write_str("a private or replayed group must be a sliding window")
            }
            Self::MlaSchemaMissingNumPartitions => f.write_str(
                "a device-resident dispatch schema with num_q_heads must declare \
                 NumPartitions; the MLA fan-out is computed into that field",
            ),
            Self::MlaSchemaMissingQHeads => f.write_str(
                "a device-resident dispatch schema that declares NumPartitions \
                 requires num_q_heads; the split-K heuristic selects on it",
            ),
            Self::UnknownDeviceSchema => f.write_str(
                "a device-resident dispatch schema without NumPartitions must be \
                 the supported record [BatchSize, MaxCacheValidLen]",
            ),
            Self::QHeadsOnMhaSchema => f.write_str(
                "num_q_heads applies only to a device-resident dispatch schema; \
                 a host-resident group's heuristic reads num_kv_heads",
            ),
            Self::Ladder512WithoutHostNumPartitions => f.write_str(
                "the Ladder512 partition policy needs a host-resident dispatch \
                 schema that declares NumPartitions",
            ),
            Self::InvalidDcp { size, interleave } => write!(
                f,
                "dcp_size {size} with dcp_interleave {interleave}: both must be > 0, \
                 and dcp_interleave must be 1 when dcp_size is 1"
            ),
            Self::DcpOnCompressedGroup => {
                f.write_str("decode context parallelism shards only groups of one slot per token")
            }
            Self::PageSizeNotDcpDivisible => {
                f.write_str("page_size must be a multiple of dcp_size")
            }
            Self::PageSizeNotDcpInterleaveDivisible => f.write_str(
                "page_size must be a multiple of dcp_size * dcp_interleave: the \
                 interleave must divide each rank's device page rows",
            ),
            Self::PageSizeNotDivisible => {
                f.write_str("the model's page size must be a multiple of tokens_per_slot")
            }
            Self::SparseOffloadCompressed => {
                f.write_str("sparse_offload needs a group of one token per slot")
            }
            Self::MsaIndexNotOneKeyHead => {
                f.write_str("an MSA index group needs one key head (num_kv_heads 1)")
            }
        }
    }
}

impl std::error::Error for KVCacheConfigError {}

impl Default for KVCacheConfig {
    /// A standard K+V bf16 full-attention MHA group with unset geometry.
    /// Callers set `num_layers`/`num_kv_heads`/`head_dim` and, for a
    /// non-standard group, override `arity`/`dtype`.
    fn default() -> Self {
        Self {
            num_layers: 0,
            num_kv_heads: 0,
            head_dim: 0,
            arity: 2,
            dtype: Dtype::Bfloat16,
            dispatch_metadata: DispatchMetadataSchema::default(),
            tokens_per_slot: NonZeroUsize::MIN,
            stride_alignment: None,
            storage: KvStorage::FULL,
            attn: KvAttn::MHA,
            quant: KvQuant::None,
        }
    }
}

/// Number of double-buffer groups in MAX's expert-parallel comm plumbing.
/// Must match `NUM_GROUPS` in `max/python/max/nn/ep_config.py`: the
/// EP kernels ping-pong between two buffer groups to avoid racing.
pub const EP_NUM_GROUPS: usize = 2;

/// A boot's synthetic acceptance facts: the operator's acknowledgement, the
/// artifact's record, and the verify steps the boot serves.
#[derive(Clone, Copy, Debug)]
pub struct SyntheticAcceptance {
    /// `--synthetic-acceptance-length`.
    pub requested: Option<f32>,
    /// The length the artifact records; `None` when its graph verifies for
    /// real.
    pub recorded: Option<f64>,
    /// The drafts a full verify step checks.
    pub k: usize,
    /// Whether some served step verifies fewer than `k` drafts.
    pub narrows_verify: bool,
}

/// The longest synthetic acceptance length `k` drafts reach: every draft
/// accepted plus the bonus token.
#[must_use]
// Precision: k is a handful of drafts.
#[allow(clippy::cast_precision_loss)]
pub fn longest_synthetic_acceptance_length(k: usize) -> f64 {
    (k + 1) as f64
}

/// The `max export` flag that compiles a synthetic verdict of `length` at
/// `k` drafts.
fn synthetic_reexport(length: f32, k: usize) -> String {
    // Precision: k is a handful of drafts.
    #[allow(clippy::cast_precision_loss)]
    let rate = (length - 1.0) / k.max(1) as f32;
    format!("max export --synthetic-acceptance-rate {rate}")
}

/// Checks the operator's `--synthetic-acceptance-length` against the length
/// the pipeline artifact records, and warns that the run's output is not a
/// faithful decode when they agree. `served_from` names the artifact in that
/// warning.
///
/// # Errors
/// A length outside `[1, k + 1]`, a step that verifies fewer than `k` drafts,
/// or a length the record does not match, including one set without the
/// other.
pub fn check_synthetic_acceptance(
    facts: SyntheticAcceptance,
    served_from: &str,
) -> Result<(), String> {
    let SyntheticAcceptance {
        requested,
        recorded,
        k,
        narrows_verify,
    } = facts;
    if requested.is_some() && narrows_verify {
        return Err(
            "--synthetic-acceptance-length needs every step to verify all of the \
                    artifact's drafts: a narrower step accepts fewer than the recorded \
                    length. Drop --num-speculative-tokens-per-batch-size, and pass \
                    --num-speculative-tokens-mixed-batch at the draft count when the \
                    artifact records a narrower mixed width"
                .to_owned(),
        );
    }
    if let Some(length) = requested
        && !(1.0..=longest_synthetic_acceptance_length(k)).contains(&f64::from(length))
    {
        return Err(format!(
            "--synthetic-acceptance-length {length} must be in [1, {}] for \
             --num-speculative-tokens {k}: a step commits the bonus token and at most \
             every draft",
            k + 1
        ));
    }
    match (requested, recorded) {
        (None, None) => Ok(()),
        (Some(length), Some(recorded)) if (f64::from(length) - recorded).abs() <= 1e-4 => {
            tracing::warn!(
                synthetic_acceptance_length = length,
                served_from,
                "BENCHMARKING ONLY: synthetic speculative acceptance is on; drafts are \
                 accepted by a fixed schedule independent of the logits and committed \
                 unverified, so output text is not a faithful decode"
            );
            Ok(())
        }
        (Some(requested), None) => Err(format!(
            "--synthetic-acceptance-length {requested} names a synthetic verdict, but \
             the pipeline artifact verifies for real; re-export it with {}",
            synthetic_reexport(requested, k)
        )),
        (None, Some(recorded)) => Err(format!(
            "the pipeline artifact accepts drafts synthetically at mean length {recorded}, \
             so its output is not a faithful decode; pass --synthetic-acceptance-length \
             {recorded} to serve it for benchmarking"
        )),
        (Some(requested), Some(recorded)) => Err(format!(
            "--synthetic-acceptance-length {requested} disagrees with the length \
             {recorded} the pipeline artifact records; the length is compiled into the \
             graph, so re-export or pass the recorded length"
        )),
    }
}

/// Sampling parameters — separate from runtime/memory settings.
///
/// Defaults match deterministic greedy decoding (temperature = 0).
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: i64,
    pub top_p: f32,
    /// Drops every token whose probability is below `min_p` times the top
    /// token's. `0` is none.
    pub min_p: f32,
    /// Initial seed for the engine request counter; concrete seed after resolution.
    pub seed: u64,
    /// Divides a positive logit (multiplies a non-positive one) for every token
    /// the request has seen, prompt included. `1` is none.
    pub repetition_penalty: f32,
    /// The temperature inside a reasoning span, on a model whose artifact
    /// names its reasoning delimiters. `None` keeps `temperature` there.
    pub thinking_temperature: Option<f32>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 50_000,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
            repetition_penalty: 1.0,
            thinking_temperature: None,
        }
    }
}

/// A seed drawn from OS entropy, the request counter's start when `--seed` is
/// unset, so separate engines and restarts do not replay the same seeds.
#[must_use]
pub fn entropy_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(0x6d61_6368_5f69_6d67);
    h.finish()
}

impl SamplerConfig {
    /// Verify the resolved sampling parameters are usable by the sampler.
    ///
    /// The bounds match the eager GPU sampler's contract: `temperature` finite
    /// and `>= 0` (`0` selects the greedy/argmax fast path), `top_k > 0`,
    /// `top_p` finite in `(0, 1]`, `min_p` finite in `[0, 1]` (MAX's bound),
    /// and `repetition_penalty` finite and
    /// `> 0` (MAX's bound: no upper limit). A boot setting or a
    /// per-request override that resolves outside these bounds is rejected at
    /// the engine boundary rather than faulting deeper in the sampler.
    ///
    /// # Errors
    /// See [`SamplerConfigError`].
    pub fn validate(&self) -> Result<(), SamplerConfigError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplerConfigError::InvalidTemperature {
                temperature: self.temperature,
            });
        }
        if let Some(t) = self
            .thinking_temperature
            .filter(|t| !t.is_finite() || *t < 0.0)
        {
            return Err(SamplerConfigError::InvalidThinkingTemperature {
                thinking_temperature: t,
            });
        }
        if self.top_k <= 0 {
            return Err(SamplerConfigError::InvalidTopK { top_k: self.top_k });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SamplerConfigError::InvalidTopP { top_p: self.top_p });
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(SamplerConfigError::InvalidMinP { min_p: self.min_p });
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplerConfigError::InvalidRepetitionPenalty {
                repetition_penalty: self.repetition_penalty,
            });
        }
        Ok(())
    }

    /// This step's parameters for a request whose base parameters are `self`:
    /// the seed advances by `offset`, which in sync decoding is the logical
    /// context length (prompt plus generated tokens). Successive steps never
    /// reuse a seed, and a sync single engine and a pipeline draw the same
    /// token at the same step.
    #[must_use]
    pub fn at_context(&self, offset: u64) -> Self {
        Self {
            seed: self.seed.wrapping_add(offset),
            ..self.clone()
        }
    }
}

/// Per-request sampling overrides supplied at the engine boundary.
///
/// Each field is optional: `None` inherits the engine's configured
/// [`SamplerConfig`] default for that parameter; `Some` overrides just that
/// one. Resolved once at admission into a concrete [`SamplerConfig`] via
/// [`Self::resolve`], which also validates the resolved values. Before resolving,
/// the engine assigns omitted seeds from its request counter.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplerOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<i64>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    /// `Some(1.0)` is the request disabling a non-default engine or checkpoint
    /// default, not "no opinion": the wire's presence bit is what separates the
    /// two.
    pub repetition_penalty: Option<f32>,
    /// `None` takes the engine default. `Some(0.0)` is argmax inside a reasoning
    /// span, whatever `temperature` is.
    pub thinking_temperature: Option<f32>,
}

impl SamplerOverrides {
    /// Whether the request itself asks for a penalty, regardless of what the
    /// engine's defaults would add. Admission gates use this, so a checkpoint
    /// default never turns into a refusal on a graph that cannot apply it.
    #[must_use]
    #[allow(clippy::float_cmp)] // The no-op values are exact API sentinels.
    pub fn requests_penalty(&self) -> bool {
        self.presence_penalty.is_some_and(|p| p != 0.0)
            || self.frequency_penalty.is_some_and(|p| p != 0.0)
            || self.repetition_penalty.is_some_and(|p| p != 1.0)
    }

    /// The effective penalties, `None` when every one is at its no-op value.
    /// `repetition` is the request's value or the engine's resolved default.
    ///
    /// # Errors
    /// [`SamplerConfigError::InvalidPenalty`] outside `[-2, 2]`, or
    /// [`SamplerConfigError::InvalidRepetitionPenalty`] when repetition is not
    /// finite and positive.
    pub fn penalties(
        &self,
        repetition: f32,
    ) -> Result<Option<crate::penalty::Penalties>, SamplerConfigError> {
        let penalties = crate::penalty::Penalties::from_overrides(
            self.presence_penalty,
            self.frequency_penalty,
            repetition,
        );
        match penalties {
            Some(p) if !p.in_range() => {
                if !p.repetition.is_finite() || p.repetition <= 0.0 {
                    Err(SamplerConfigError::InvalidRepetitionPenalty {
                        repetition_penalty: p.repetition,
                    })
                } else {
                    Err(SamplerConfigError::InvalidPenalty {
                        presence: p.presence,
                        frequency: p.frequency,
                    })
                }
            }
            p => Ok(p),
        }
    }

    /// Resolve these overrides against the engine's `defaults`, producing a
    /// concrete [`SamplerConfig`]. Each unset field falls back to `defaults`;
    /// the result is validated via [`SamplerConfig::validate`].
    ///
    /// # Errors
    /// [`SamplerConfigError`] when the resolved parameters fall outside the
    /// sampler's accepted bounds.
    pub fn resolve(&self, defaults: &SamplerConfig) -> Result<SamplerConfig, SamplerConfigError> {
        let resolved = SamplerConfig {
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_k: self.top_k.unwrap_or(defaults.top_k),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            min_p: self.min_p.unwrap_or(defaults.min_p),
            seed: self.seed.unwrap_or(defaults.seed),
            repetition_penalty: self
                .repetition_penalty
                .unwrap_or(defaults.repetition_penalty),
            thinking_temperature: self.thinking_temperature.or(defaults.thinking_temperature),
        };
        resolved.validate()?;
        Ok(resolved)
    }
}

/// Reason a [`SamplerConfig::validate`] / [`SamplerOverrides::resolve`] check
/// failed.
// No `Eq`: the invalid values are `f32` (which is not `Eq`).
#[derive(Clone, Debug, PartialEq)]
pub enum SamplerConfigError {
    /// `temperature` was negative or non-finite (NaN / infinity).
    InvalidTemperature { temperature: f32 },
    /// `thinking_temperature` was negative or non-finite.
    InvalidThinkingTemperature { thinking_temperature: f32 },
    /// `top_k` was not strictly positive.
    InvalidTopK { top_k: i64 },
    /// `top_p` was non-finite or outside `(0, 1]`.
    InvalidTopP { top_p: f32 },
    /// `min_p` was non-finite or outside `[0, 1]`.
    InvalidMinP { min_p: f32 },
    /// A presence or frequency penalty was non-finite or outside `[-2, 2]`.
    InvalidPenalty { presence: f32, frequency: f32 },
    /// `repetition_penalty` was non-finite or not positive.
    InvalidRepetitionPenalty { repetition_penalty: f32 },
}

impl std::fmt::Display for SamplerConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTemperature { temperature } => {
                write!(f, "temperature must be finite and >= 0, got {temperature}")
            }
            Self::InvalidThinkingTemperature {
                thinking_temperature,
            } => write!(
                f,
                "thinking_temperature must be finite and >= 0, got {thinking_temperature}"
            ),
            Self::InvalidTopK { top_k } => write!(f, "top_k must be > 0, got {top_k}"),
            Self::InvalidTopP { top_p } => {
                write!(f, "top_p must be finite and in (0, 1], got {top_p}")
            }
            Self::InvalidMinP { min_p } => {
                write!(f, "min_p must be finite and in [0, 1], got {min_p}")
            }
            Self::InvalidPenalty {
                presence,
                frequency,
            } => write!(
                f,
                "presence_penalty and frequency_penalty must be finite and in [-2, 2], got \
                 {presence} and {frequency}"
            ),
            Self::InvalidRepetitionPenalty { repetition_penalty } => write!(
                f,
                "repetition_penalty must be a finite value greater than 0, was \
                 {repetition_penalty}."
            ),
        }
    }
}

impl std::error::Error for SamplerConfigError {}

/// Mach's bounds on the dKV load path, from `--dkv-load-timeout-ms` and the
/// load breaker's flags. Each `None` keeps engine-dkv's built-in bound. One
/// value serves the complete engine and every pipeline stage, so a stage's
/// bootstrap carries it as is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DkvLoadBounds {
    /// Budget for a round's dKV wait, in milliseconds. `Some(0)` keeps the
    /// default too: a 0 ms budget would degrade every round.
    pub timeout_ms: Option<u64>,
    /// How long an open breaker skips dKV before one round probes it again,
    /// in milliseconds. 0 probes on the next round.
    pub breaker_cooldown_ms: Option<u64>,
    /// Degraded rounds that open the breaker, scored rather than counted in a
    /// row (see engine-dkv's `LoadBreaker`). Both CLIs refuse 0, which would
    /// open it on the first degraded round as 1 does.
    pub breaker_failure_threshold: Option<u32>,
    /// Per replica, how many presence lookups may be out to dKV at once; the
    /// rest queue in the store. `None` or `0` is unbounded.
    pub max_pending_lookups: Option<usize>,
}

/// Acceptance semantics the fused spec MEF was exported with.
///
/// Greedy (argmax) and stochastic acceptance compile to the SAME slot arity, so
/// the runtime's input-spec validation cannot distinguish them: the difference
/// is in the graph body, not its signature. Admitting a non-greedy request onto
/// a greedy MEF samples from the wrong distribution with no error anywhere, so
/// the mode has to be carried as metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecAcceptanceMode {
    Greedy,
    Stochastic,
}

/// Live scheduling inputs [`routed_expert_rows_charged`] reads to compute the
/// worst case one step can emit. Bundled into one struct so a future addition
/// to this set extends one call site instead of four.
pub struct RoutedExpertRowBudget {
    pub enable_chunked_prefill: bool,
    pub max_batch_input_tokens: usize,
    /// Whether `--spec` is actually on. `num_speculative_tokens` keeps clap's
    /// default even when spec is off ("When not set... all other --spec-*
    /// flags are ignored"), so the charge must gate on this rather than
    /// trust the count alone -- an un-gated count would charge draft rows
    /// that can never merge in and falsely refuse an ordinary non-spec boot.
    pub spec_enabled: bool,
    pub num_speculative_tokens: usize,
    /// Whether the spec MEF verifies per row: each request then also
    /// carries its logits slot, one row past the draft count.
    pub per_row_verify: bool,
}

/// Upper bound on one step's active tokens. Under chunked prefill with a
/// nonzero budget, `max_batch_input_tokens` is a hard per-step ceiling on the
/// *prefill* portion (`ActiveTokenBudget` shrinks an over-large request to the
/// remaining capacity) -- but `select_decode_requests` always admits up to
/// `max_batch_size` decode rows in the same step regardless of that budget,
/// so the real floor is the larger of the two. A budget of `0` is not a
/// zero-row ceiling either -- `DefaultSchedulingPolicy`'s `has_budget =
/// budget > 0` turns every chunking check off, so admission is exactly as
/// soft as chunked prefill being disabled. Unchunked, a request is admitted
/// whole, so the worst case is `max_length * max_batch_size`.
///
/// A verify step adds `num_speculative_tokens` rows per request in the
/// batch, since draft tokens merge in after scheduling and charge no budget
/// on their own -- but only when spec is actually enabled; see
/// [`RoutedExpertRowBudget::spec_enabled`].
#[must_use]
pub fn routed_expert_rows_charged(
    budget: &RoutedExpertRowBudget,
    max_length: usize,
    max_batch_size: usize,
) -> usize {
    let floor = budget.max_batch_input_tokens;
    let charged = if budget.enable_chunked_prefill && floor > 0 {
        floor.max(max_batch_size)
    } else {
        floor.max(max_length.saturating_mul(max_batch_size))
    };
    let spec_rows = if budget.spec_enabled {
        // A per-row verify's logits slot rides the same step as the
        // drafts, one row past the draft count.
        budget.num_speculative_tokens + usize::from(budget.per_row_verify)
    } else {
        0
    };
    charged.saturating_add(spec_rows.saturating_mul(max_batch_size))
}

/// The row kinds the fused spec graph serves, resolved once at startup from
/// the pipeline artifact. Every forward of a spec
/// boot runs that graph, so admission and the scheduler both read this record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent startup-resolved capabilities
pub struct SpecCapabilities {
    /// Rows with `temperature > 0`: a per-row stochastic export and a
    /// drafter that supports them.
    pub sampled_rows: bool,
    /// Grammar-constrained rows: the export masks acceptance with the bitmask.
    pub grammar_rows: bool,
    /// Rows carrying images: the graph takes image embeddings.
    pub vision_rows: bool,
    /// A mixed prefill+decode batch may verify drafts.
    pub mixed_verify: bool,
    /// A mixed verify step may carry grammar rows.
    pub mixed_verify_grammar: bool,
    /// Rows carrying a nonzero `presence_penalty`/`frequency_penalty` may be
    /// admitted at all. No pipeline artifact's spec graph applies a penalty;
    /// its boot leaves this off for a `DSpark` drafter, whose admission
    /// refuses such a row, and sets it for every other drafter, which serves
    /// the row unpenalized ([`Self::admits_penalties`]).
    pub penalty_rows: bool,
}

impl SpecCapabilities {
    /// Whether a request carrying `presence_penalty`/`frequency_penalty` may be
    /// submitted against this spec graph.
    ///
    /// The graph must admit penalized rows at all ([`Self::penalty_rows`]).
    #[must_use]
    pub fn admits_penalties(self) -> bool {
        self.penalty_rows
    }
}

/// The speculative settings the scheduler and the request intake read,
/// resolved once at boot. All zero with speculative decoding off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Speculation {
    pub enabled: bool,
    /// Draft tokens a verify step checks.
    pub k: usize,
    /// Draft tokens a mixed prefill+decode verify step checks, at most.
    pub mixed_width: usize,
    /// A mixed step checks the decode batch size's verify width rather than
    /// `mixed_width`, as MAX Serve's does when no mixed width is set.
    pub mixed_follows_schedule: bool,
    pub capabilities: SpecCapabilities,
    /// Positions a trained draft block writes past the verify.
    pub block_reach: usize,
    /// Positions a drafter whose draft writes K sets, not a trained block,
    /// writes past the verify.
    pub k_draft_reach: usize,
    /// The paired export is a per-row verify, so its graph returns each
    /// row's verified lengths and the scheduler picks widths from the
    /// scores.
    pub per_row_verify: bool,
}

impl Speculation {
    /// Positions the drafter writes past the verify: its trained block or its
    /// K-set writes.
    #[must_use]
    pub fn draft_reach(&self) -> usize {
        self.block_reach + self.k_draft_reach
    }

    /// Positions a speculative step may write past a row's committed length.
    /// Verify and draft write spans are additive; overlap's two verify spans
    /// are protected before overlap activates as well as while it runs.
    #[must_use]
    pub fn tail(&self) -> usize {
        if self.enabled {
            self.k
                .saturating_add(1)
                .saturating_mul(2)
                .saturating_add(self.draft_reach())
        } else {
            0
        }
    }
}

/// Default for `--grammar-cache-max-bytes`: room for a few large
/// tool-schema grammars (2-3 GB each at 80 tools) without letting the cache
/// outgrow a decode pod.
pub const DEFAULT_GRAMMAR_CACHE_MAX_BYTES: usize = 8 << 30;

/// Default for `--dp-prefill-balance-threshold`: the replicas' mean
/// prompt tokens at three quarters of the busiest replica's. At DP2 that is
/// the other replica carrying half as much, the middle of the TTFT vs TPOT
/// range `sched-sim` swept; it holds a lone prompt at every degree.
pub const DEFAULT_DP_PREFILL_BALANCE_THRESHOLD: f64 = 0.75;

/// Default of `--device-memory-utilization` for `engine-cli` and
/// `engine-benchmark`: the fraction of each device's total memory the process
/// may occupy.
pub const DEFAULT_DEVICE_MEMORY_UTILIZATION: f64 = 0.95;

/// Default of `--decode-priority-kv-pct`, Python MAX's
/// `MAX_SERVE_TG_PRIORITY_KV_PERCENTAGE` default.
pub const DEFAULT_DECODE_PRIORITY_KV_PCT: f64 = 90.0;

/// The cache length the boot's adaptive-width cost replays run at when
/// `--adaptive-speculative-cost-context-length` is unset.
pub const DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH: usize = 8192;

/// Default vision embedding cache budget: the MAX reference
/// `VisionEncoderCache`'s 256 entries at the worst-case gemma4-31B image
/// entry (~267 rows x 5376 hidden x 2 B bf16 ≈ 2.7 MiB) is ~700 MiB, rounded
/// up to a power-of-two-friendly budget.
pub const DEFAULT_VISION_CACHE_BYTES: usize = 768 << 20;

#[cfg(test)]
mod dcp_tests {
    use super::*;

    fn latent() -> KVCacheConfig {
        KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 576,
            arity: 1,
            ..Default::default()
        }
    }

    #[test]
    fn a_dcp_group_pages_one_ranks_share_of_the_tokens() {
        let kv = KVCacheConfig {
            storage: KvStorage::FULL.with_dcp(Dcp::new(4, 1).expect("a DCP layout")),
            ..latent()
        };
        assert_eq!(kv.slots_per_page(512), 128);
        assert_eq!(
            kv.bytes_per_page_on_device(512, 4),
            latent().bytes_per_page_on_device(128, 4)
        );
        assert_eq!(kv.validate_for_page_size(512), Ok(()));
        assert_eq!(
            kv.validate_for_page_size(510),
            Err(KVCacheConfigError::PageSizeNotDcpDivisible)
        );
    }

    #[test]
    fn only_groups_of_one_slot_per_token_shard_by_position() {
        let compressed = KVCacheConfig {
            storage: KvStorage::FULL.with_dcp(Dcp::new(2, 1).expect("a DCP layout")),
            tokens_per_slot: NonZeroUsize::new(4).expect("nonzero"),
            ..latent()
        };
        assert_eq!(
            compressed.validate(),
            Err(KVCacheConfigError::DcpOnCompressedGroup)
        );
    }

    #[test]
    fn a_dcp_layout_needs_ranks_and_an_interleave() {
        assert_eq!(Dcp::new(1, 1), Ok(Dcp::Off));
        let dcp = Dcp::new(8, 128).expect("a DCP layout");
        assert_eq!((dcp.size(), dcp.interleave()), (8, 128));
        for (size, interleave) in [(0, 1), (8, 0), (1, 128)] {
            assert_eq!(
                Dcp::new(size, interleave),
                Err(KVCacheConfigError::InvalidDcp { size, interleave })
            );
        }
    }

    /// The interleave moves positions between ranks, not rows between pages:
    /// a DCP8 group keeps 128 rows per device page at any valid interleave,
    /// which must divide those rows.
    #[test]
    fn a_dcp_interleave_divides_the_device_page_rows() {
        let sharded = |interleave| KVCacheConfig {
            storage: KvStorage::FULL.with_dcp(Dcp::new(8, interleave).expect("a DCP layout")),
            ..latent()
        };
        for interleave in [1, 2, 64, 128] {
            let kv = sharded(interleave);
            assert_eq!(kv.validate(), Ok(()), "I={interleave}");
            assert_eq!(kv.validate_for_page_size(1024), Ok(()), "I={interleave}");
            assert_eq!(kv.slots_per_page(1024), 128, "I={interleave}");
            assert_eq!(
                kv.bytes_per_page_on_device(1024, 8),
                sharded(1).bytes_per_page_on_device(1024, 8),
            );
        }
        // 256 rows per rank's run would span two device pages of logical
        // page 0 on four ranks; 96 does not tile 128 rows.
        for interleave in [96, 256] {
            assert_eq!(
                sharded(interleave).validate_for_page_size(1024),
                Err(KVCacheConfigError::PageSizeNotDcpInterleaveDivisible),
                "I={interleave}"
            );
        }
    }

    /// Where a position lives: one token per rank in turn at I = 1, whole
    /// device pages per rank at I = 128, where rank `r`'s page `k` is the
    /// unsharded page `8k + r`.
    #[test]
    fn a_dcp_slot_follows_the_interleave() {
        let at = |interleave, pos| {
            KVCacheConfig {
                storage: KvStorage::FULL.with_dcp(Dcp::new(8, interleave).expect("a DCP layout")),
                ..latent()
            }
            .dcp_slot_of(pos, 1024)
        };
        let slot = |rank, local_slot, page, row| DcpSlot {
            rank,
            local_slot,
            page,
            row,
        };
        assert_eq!(at(1, 0), slot(0, 0, 0, 0));
        assert_eq!(at(1, 9), slot(1, 1, 0, 1));
        assert_eq!(at(1, 1023), slot(7, 127, 0, 127));
        assert_eq!(at(1, 1024), slot(0, 128, 1, 0));
        assert_eq!(at(128, 9), slot(0, 9, 0, 9));
        assert_eq!(at(128, 128), slot(1, 0, 0, 0));
        assert_eq!(at(128, 1023), slot(7, 127, 0, 127));
        assert_eq!(at(128, 1024 + 3 * 128 + 5), slot(3, 133, 1, 5));
        for pos in (0..4096).step_by(37) {
            let s = at(128, pos);
            let unsharded_page = pos / 128;
            assert_eq!(unsharded_page, s.page * 8 + s.rank, "pos {pos}");
            assert_eq!(pos % 128, s.row, "pos {pos}");
        }
        // Each rank owns 128 positions of every logical page at any
        // interleave.
        for interleave in [1, 128] {
            let mut per_rank = [0usize; 8];
            for pos in 0..1024 {
                let s = at(interleave, pos);
                assert_eq!(s.page, 0);
                per_rank[s.rank] += 1;
            }
            assert_eq!(per_rank, [128; 8], "I={interleave}");
        }
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
