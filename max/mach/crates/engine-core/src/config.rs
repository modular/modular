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
//! Direct port of `InferenceEngine/Config.h` from the C++ prototype.
//! Pure CPU value types — no GPU handles, no I/O.
//!
//! `llvm::SmallVector<T, N>` maps to `SmallVec<[T; N]>` per the port plan.

use std::num::{NonZeroU32, NonZeroUsize};

use smallvec::SmallVec;

use crate::dtype::{Dtype, FP4_KV_CACHE_FORMAT};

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
    /// batch and top-k width, `mla_decode_dispatch_scalars.mojo`). The field
    /// holds 1, so it never moves with the cache length and decode keys only
    /// on the batch size.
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
    ///
    /// A group on this schema also declares an eighth slot; see
    /// [`InputSlotMap::MLA_KV_GROUP_WIDTH`].
    #[must_use]
    pub fn mla() -> Self {
        Self {
            fields: SmallVec::from_slice(&Self::MLA_FIELDS),
            residency: MetadataResidency::Device,
            partition_policy: PartitionPolicy::Legacy,
            unread: false,
        }
    }

    /// The fields of [`Self::mla`], which [`Self::mla_widths`] sizes a
    /// layout from.
    const MLA_FIELDS: [DispatchMetadataField; 6] = [
        DispatchMetadataField::BatchSize,
        DispatchMetadataField::QMaxSeqLen,
        DispatchMetadataField::NumPartitions,
        DispatchMetadataField::DecodeBatchSize,
        DispatchMetadataField::DecodeQMaxSeqLen,
        DispatchMetadataField::DecodeNumPartitions,
    ];

    /// The record and host-scalar widths of [`Self::mla`], for constants.
    #[must_use]
    pub const fn mla_widths() -> (usize, usize) {
        (Self::MLA_FIELDS.len(), host_scalar_width(&Self::MLA_FIELDS))
    }

    /// The widths of [`Self::mla`] before its decode view, which a
    /// pre-decode-view export declares.
    #[must_use]
    pub const fn mla_pre_decode_view_widths() -> (usize, usize) {
        let mut start = 0;
        while !matches!(
            Self::MLA_FIELDS[start],
            DispatchMetadataField::DecodeBatchSize
        ) {
            start += 1;
        }
        let (whole_batch, _) = Self::MLA_FIELDS.split_at(start);
        (whole_batch.len(), host_scalar_width(whole_batch))
    }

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

    /// The same record and slots, declared [`unread`](Self::unread) by a
    /// model whose kernels size their own launches.
    #[must_use]
    pub fn into_unread(self) -> Self {
        Self {
            unread: true,
            ..self
        }
    }

    /// Whether a device record also needs the host `mla_num_partitions` slot.
    /// Host records already expose the fan-out without a separate slot.
    #[must_use]
    pub fn claims_num_partitions_slot(&self) -> bool {
        self.residency == MetadataResidency::Device
            && self.fields.contains(&DispatchMetadataField::NumPartitions)
    }

    /// Slots this schema's group claims per device — the seven shared inputs,
    /// plus MLA's `mla_num_partitions` when
    /// [`Self::claims_num_partitions_slot`].
    #[must_use]
    pub fn kv_group_width(&self) -> usize {
        if self.claims_num_partitions_slot() {
            InputSlotMap::MLA_KV_GROUP_WIDTH
        } else {
            InputSlotMap::MHA_KV_GROUP_WIDTH
        }
    }

    /// Number of `i64` elements in the record.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Whether the record has no fields.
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

    /// Whether the record carries the decode view's fields.
    #[must_use]
    fn has_decode_view_fields(&self) -> bool {
        self.fields.iter().any(|f| {
            matches!(
                f,
                DispatchMetadataField::DecodeBatchSize
                    | DispatchMetadataField::DecodeQMaxSeqLen
                    | DispatchMetadataField::DecodeNumPartitions
            )
        })
    }

    /// The schema this MEF's declared record width binds: itself at its own
    /// length, the pre-decode-view prefix at that length, or `None` for any
    /// width the engine cannot serve.
    #[must_use]
    pub fn with_declared_len(&self, len: usize) -> Option<Self> {
        if len == self.len() {
            Some(self.clone())
        } else if Some(len) == self.decode_view_start() {
            Some(Self {
                fields: self.fields[..len].into(),
                ..self.clone()
            })
        } else {
            None
        }
    }

    /// Values the host `mla_num_partitions` scalar carries: one per view.
    #[must_use]
    pub fn host_num_partitions_len(&self) -> usize {
        host_scalar_width(&self.fields)
    }

    /// Split-K capture keys carry the partition count. Device kernels with a
    /// batch/cache-length record use a fixed launch capacity and read each
    /// row's current cache length on the device, a
    /// [`PartitionPolicy::SelfSized`] record holds nothing that tracks the
    /// cache length, and nothing reads an unread record, so any layout
    /// replays.
    #[must_use]
    pub fn is_capture_compatible(&self) -> bool {
        self.unread
            || self.partition_policy == PartitionPolicy::SelfSized
            || (self.residency == MetadataResidency::Device
                && (self.fields.as_slice()
                    == [
                        DispatchMetadataField::BatchSize,
                        DispatchMetadataField::MaxCacheValidLen,
                    ]
                    || self.fields.starts_with(&[
                        DispatchMetadataField::BatchSize,
                        DispatchMetadataField::QMaxSeqLen,
                        DispatchMetadataField::NumPartitions,
                    ])))
            // The MLA record's decode-view fields are device-only, so the
            // generic split-K branch must not key a host-resident copy.
            || (self.fields.len() >= 4
                && self.fields[2] == DispatchMetadataField::NumPartitions
                && !self.has_decode_view_fields())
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

/// Why a decode over the KV `groups` cannot be captured, if it cannot: a
/// dispatch schema a captured graph cannot key on, or an MLA decode whose
/// capture is not `mla_qualified`, since schema compatibility alone does not
/// qualify its execution topology.
#[must_use]
pub fn capture_schema_blocker(
    groups: &[KVCacheConfig],
    mla_qualified: bool,
) -> Option<&'static str> {
    if groups
        .iter()
        .any(|kv| !kv.dispatch_metadata.is_capture_compatible())
    {
        return Some(
            "a KV group's dispatch-metadata schema is not capture-compatible \
             (needs split-K, device MLA, or device batch/cache-length metadata)",
        );
    }
    if !mla_qualified
        && groups
            .iter()
            .any(|kv| kv.dispatch_metadata == DispatchMetadataSchema::mla())
    {
        return Some("the unqualified MLA decode capture path");
    }
    None
}

/// Whether a paged group's pages are shared through the prefix cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageCaching {
    /// Published to the prefix cache and every tier.
    Shared,
    /// Neither published nor required by a hit, and a request writes only
    /// the tokens it computes: a pipeline prefill's `DSpark` draft group,
    /// whose KV is a side product a hit must never wait for.
    Uncached,
    /// Request-private: freed on release or window slide-out, never saved.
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
    /// addressed `block * rows + position % rows` rather than by
    /// [`KVCacheConfig::slot_of`].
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

    /// A ring has no caching of its own and stays as it is.
    #[must_use]
    pub const fn with_caching(self, caching: PageCaching) -> Self {
        match self {
            Self::Full {
                sparse_offload,
                dcp,
                ..
            } => Self::Full {
                caching,
                sparse_offload,
                dcp,
            },
            Self::Window { tokens, .. } => Self::Window { tokens, caching },
            Self::Ring { .. } => self,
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
    /// mapping. `interleave` is `gen_mef
    /// --decode-context-parallel-interleave`.
    On {
        size: NonZeroUsize,
        interleave: NonZeroUsize,
    },
}

impl Dcp {
    /// The layout an export or registry entry records as a pair: `Off` for
    /// one rank.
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
    /// Packable as NVFP4 under `--kv-cache-dtype float4_e2m1fn`
    /// ([`ModelParams::apply_kv_cache_format`]), inert until requested. One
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
    /// dtype no attention cache does ([`InputSlotMap::kv_group_scales`]).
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
    /// Whether [`Self::dtype`] is a fixed property of the graph that exports
    /// this group, exempt from the blanket `--kv-cache-dtype` override
    /// ([`ModelParams::apply_kv_cache_dtype_override`]). A target-shaped
    /// cache follows the export's KV dtype and stays unpinned; a drafter
    /// with its own projections (`DFlash2`'s bf16 cache under an fp8 target)
    /// pins, because rewriting it would silently feed the graph the wrong
    /// element size.
    pub dtype_pinned: bool,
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
    /// The pool's `derive` does not divide by this yet (exact geometry sizes
    /// one entry per token); the slot-map `kv_blocks` shape check and the
    /// stride-padding planner are the consumers.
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

    /// How a paged group shares its pages; a ring group's are
    /// [`PageCaching::Uncached`].
    #[must_use]
    pub fn caching(&self) -> PageCaching {
        match self.storage {
            KvStorage::Full { caching, .. } | KvStorage::Window { caching, .. } => caching,
            KvStorage::Ring { .. } => PageCaching::Uncached,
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

    /// Whether this group stores packed NVFP4 values
    /// ([`ModelParams::pack_kv_cache_fp4`] ran): `uint8` bytes of two E2M1
    /// elements each, with scales in a companion group.
    #[must_use]
    pub fn is_packed_fp4(&self) -> bool {
        matches!(self.quant, KvQuant::Fp4 { .. }) && self.dtype == Dtype::Uint8
    }

    /// The `--kv-cache-dtype` name this group's storage answers to, as an
    /// input-spec sidecar records it: `float4_e2m1fn` for a packed group,
    /// else its dtype's format name.
    #[must_use]
    pub fn kv_cache_format_name(&self) -> Option<&'static str> {
        if self.is_packed_fp4() {
            Some(FP4_KV_CACHE_FORMAT)
        } else {
            self.dtype.kv_cache_format_name()
        }
    }

    /// Elements of one head row before packing, which a packed group's
    /// `head_dim` no longer gives.
    #[must_use]
    pub fn logical_head_dim(&self) -> usize {
        match self.quant {
            KvQuant::Fp4 { fp8_tail, .. } if self.is_packed_fp4() => {
                (self.head_dim - fp8_tail) * 2 + fp8_tail
            }
            _ => self.head_dim,
        }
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

    /// Where token position `pos`'s cache entry lives: page
    /// `pos / page_size`, in-page storage slot `(pos % page_size) /
    /// tokens_per_slot`. This is the CPU-side statement of the kernel's
    /// `pos // ratio` addressing rule — the write and read gates and the
    /// shape check all key on it, so it is the one place the rule is
    /// stated.
    ///
    /// # Panics
    /// As [`Self::slots_per_page`].
    #[must_use]
    pub fn slot_of(&self, pos: usize, page_size: usize) -> (usize, usize) {
        let _ = self.slots_per_page(page_size);
        (
            pos / page_size,
            (pos % page_size) / self.tokens_per_slot.get(),
        )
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

    /// Whether the storage slot holding token position `pos` is fully
    /// covered by a `committed_length` of accepted tokens — a compressed
    /// (ratio > 1) entry is only readable once EVERY token it packs has
    /// committed: the slot is `pos / ratio`, so the condition is
    /// `(slot + 1) * ratio <= committed_length`.
    ///
    /// The page table commits in tokens and rollback truncates a rejected
    /// suffix at this line: an odd prefix leaves the tail slot pending,
    /// never half-visible.
    #[must_use]
    pub fn entry_visible(&self, pos: usize, committed_length: usize) -> bool {
        let ratio = self.tokens_per_slot.get();
        (pos / ratio + 1) * ratio <= committed_length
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

    /// Bytes one page costs on ONE device, as `KVCacheManager::allocate` writes it.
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
    /// so a hand-built config (registry entry, test fixture) can carry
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

    /// Whether this group's storage dtype can serve: bf16/fp16/fp8
    /// ([`Dtype::is_kv_cache_supported`]), plus fp32 for a group whose
    /// export pins it — a state-plane group the graph holds in fp32 can be
    /// allocated and read by value, it just cannot follow the blanket
    /// `--kv-cache-dtype` override — and uint8 for a pinned packed-record
    /// leaf, whose kernels address raw record bytes with no element type
    /// of their own to constrain. The boot gate
    /// (`engine-driver`) reads this; `Dtype::is_kv_cache_supported` alone
    /// stays the fp8/fp16/bf16 storage story.
    #[must_use]
    pub fn is_dtype_servable(&self) -> bool {
        self.dtype.is_kv_cache_supported()
            || (self.dtype == Dtype::Float32 && self.dtype_pinned)
            || (self.dtype == Dtype::Uint8 && self.dtype_pinned)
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
            dtype_pinned: false,
            dispatch_metadata: DispatchMetadataSchema::default(),
            tokens_per_slot: NonZeroUsize::MIN,
            stride_alignment: None,
            storage: KvStorage::FULL,
            attn: KvAttn::MHA,
            quant: KvQuant::None,
        }
    }
}

/// Geometry of a model's per-request recurrent-state pool.
///
/// This is deliberately not a [`KVCacheConfig`]: a state pool is not a page
/// table. Each request holds exactly one fixed-size slot for its whole life,
/// mutated in place by the slot-indexed SSM kernels, and its size does not
/// grow with the sequence, so an allocation class is the wrong hook for it.
///
/// The graph declares two buffers per layer — a conv state and a recurrent
/// state — so [`Self::num_layers`] counts graph inputs, not a tensor axis.
///
/// A model whose only cross-step state is a short convolution (LFM2, LFM3)
/// declares a conv-only pool ([`Self::conv_only`]): the recurrent geometry is
/// all zero, the graph declares no recurrent pool, and the conv leaf is the
/// whole state ([`StatePoolLayout::PooledConv`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatePoolConfig {
    /// Layers carrying recurrent state.
    pub num_layers: usize,
    /// Channels in the fused depthwise conv, i.e. the conv pool's width.
    /// For KDA, `3 * num_heads * head_dim`: the fused q/k/v projection.
    pub conv_dim: usize,
    /// Conv state window in tokens: `short_conv_kernel_size - 1`.
    pub conv_span: usize,
    /// Recurrent-state head count.
    pub num_heads: usize,
    /// Recurrent-state head width, the per-head state's row count.
    pub head_dim: usize,
    /// The per-head state's column count: `head_dim` for gated-DeltaNet and
    /// KDA's square `k x v` state, Mamba-2's `ssm_state_size` (`d_state`).
    pub state_dim: usize,
    /// Element dtype of both pools.
    pub dtype: Dtype,
    /// Geometry of the speculative verify ring this model's fused spec graph
    /// declares when exported for the ring rollback, or `None` for a model
    /// whose graphs never declare one. The ring is a scratch leaf of the SPEC
    /// graph only — the base graph and the checkpoint pool never see it — so
    /// it does not count in [`Self::bytes_per_slot`] (checkpoint slots must
    /// not buy ring rows) but is sized separately by `kv_sizing`.
    pub ring: Option<RingPoolConfig>,
    /// GLM-5.3-Flash's DSA indexer k-pool tail ring, a third coupled leaf over
    /// the sparse-MLA layers, or `None` for every other model.
    pub tail: Option<TailRingConfig>,
}

impl StatePoolConfig {
    /// A pool of `num_layers` short-convolution windows `[conv_dim,
    /// conv_span]` and no recurrent state.
    #[must_use]
    pub fn conv_only(num_layers: usize, conv_dim: usize, conv_span: usize, dtype: Dtype) -> Self {
        Self {
            num_layers,
            conv_dim,
            conv_span,
            num_heads: 0,
            head_dim: 0,
            state_dim: 0,
            dtype,
            ring: None,
            tail: None,
        }
    }

    /// Whether the pool holds a recurrent state beside its conv windows. A
    /// [`Self::conv_only`] pool does not.
    #[must_use]
    pub fn has_recurrence(&self) -> bool {
        self.num_heads != 0 || self.head_dim != 0 || self.state_dim != 0
    }

    /// This geometry as one device sees it under tensor parallelism.
    ///
    /// The KDA heads are split across devices and the pools follow them, so
    /// both widths divide. The layer count does not: every device runs every
    /// layer, on its own heads.
    ///
    /// # Panics
    /// Panics when a width does not divide by `n_devices` — the MAX graph
    /// would then declare a buffer this engine could not allocate to match.
    #[must_use]
    pub fn per_device(&self, n_devices: usize) -> Self {
        assert!(n_devices > 0, "n_devices must be positive");
        assert!(
            self.conv_dim.is_multiple_of(n_devices) && self.num_heads.is_multiple_of(n_devices),
            "state pool conv width {} and head count {} must both divide by \
             the device count {n_devices}",
            self.conv_dim,
            self.num_heads,
        );
        if let Some(ring) = self.ring {
            assert!(
                ring.num_key_heads.is_multiple_of(n_devices),
                "ring key head count {} must divide by the device count \
                 {n_devices}",
                ring.num_key_heads,
            );
        }
        Self {
            conv_dim: self.conv_dim / n_devices,
            num_heads: self.num_heads / n_devices,
            ring: self.ring.map(|ring| ring.per_device(n_devices)),
            ..self.clone()
        }
    }

    /// Shape of one layer's conv pool, `[max_slots, conv_dim, conv_span]`.
    #[must_use]
    pub fn conv_shape(&self, max_slots: usize) -> [i64; 3] {
        [
            i64::try_from(max_slots).expect("max_slots fits in i64"),
            i64::try_from(self.conv_dim).expect("conv_dim fits in i64"),
            i64::try_from(self.conv_span).expect("conv_span fits in i64"),
        ]
    }

    /// Shape of one layer's recurrent pool,
    /// `[max_slots, num_heads, head_dim, state_dim]`.
    #[must_use]
    pub fn state_shape(&self, max_slots: usize) -> [i64; 4] {
        [
            i64::try_from(max_slots).expect("max_slots fits in i64"),
            i64::try_from(self.num_heads).expect("num_heads fits in i64"),
            i64::try_from(self.head_dim).expect("head_dim fits in i64"),
            i64::try_from(self.state_dim).expect("state_dim fits in i64"),
        ]
    }

    /// Shape of one device's ring pool, `[max_slots * num_layers,
    /// num_key_heads, ring_len, record_stride]` — one row per layer per slot,
    /// sharing the live pools' slot space so a request's ring rows sit at
    /// `slot * num_layers + layer` exactly like its conv and recurrent rows.
    /// `None` when the model declares no ring.
    #[must_use]
    pub fn ring_shape(&self, max_slots: usize) -> Option<[i64; 4]> {
        let ring = self.ring?;
        let rows = max_slots * self.num_layers;
        Some([
            i64::try_from(rows).expect("ring rows fit in i64"),
            i64::try_from(ring.num_key_heads).expect("ring heads fit in i64"),
            i64::try_from(ring.ring_len).expect("ring_len fits in i64"),
            i64::try_from(ring.record_stride).expect("record_stride fits in i64"),
        ])
    }

    /// Device bytes one slot's ring rows occupy across every layer, or `0`
    /// when the model declares no ring. Charged separately from [`Self::bytes_per_slot`]
    /// because the checkpoint pool must never pay for ring rows.
    #[must_use]
    pub fn ring_bytes_per_slot(&self) -> usize {
        self.ring.map_or(0, |ring| {
            self.num_layers * ring.bytes_per_row(Dtype::Float32)
        })
    }

    /// Device bytes the whole ring pool occupies at `max_slots`.
    #[must_use]
    pub fn ring_pool_bytes(&self, max_slots: usize) -> usize {
        self.ring_bytes_per_slot() * max_slots
    }

    /// Device bytes one slot occupies across every layer. Unlike KV this does
    /// not scale with context, so it is a flat tax to subtract from the KV
    /// budget before the pool is sized.
    #[must_use]
    pub fn bytes_per_slot(&self) -> usize {
        let elem = self.dtype.size_bytes();
        let conv = self.conv_dim * self.conv_span * elem;
        let state = self.num_heads * self.head_dim * self.state_dim * elem;
        self.num_layers * (conv + state) + self.tail.map_or(0, |tail| tail.bytes_per_slot())
    }

    /// Device bytes the whole pool occupies at `max_slots`.
    #[must_use]
    pub fn pool_bytes(&self, max_slots: usize) -> usize {
        self.bytes_per_slot() * max_slots
    }

    /// Graph inputs the pool contributes: one `slot_idx` plus a conv and a
    /// recurrent buffer per layer.
    #[must_use]
    pub fn num_inputs(&self) -> usize {
        1 + 2 * self.num_layers
    }

    /// Verify the public fields hold usable values, mirroring
    /// [`KVCacheConfig::validate`]: the fields are `pub`, so a hand-built
    /// registry entry can carry values that would only fault once a GPU
    /// allocation is attempted.
    ///
    /// # Errors
    /// See [`StatePoolConfigError`].
    pub fn validate(&self) -> Result<(), StatePoolConfigError> {
        if self.num_layers == 0 {
            // A pool with no layers declares no buffers; the model should
            // leave `state_pool` unset instead.
            return Err(StatePoolConfigError::ZeroLayers);
        }
        if self.conv_dim == 0 {
            return Err(StatePoolConfigError::ZeroConvDim);
        }
        if self.conv_span == 0 {
            // `short_conv_kernel_size == 1` keeps no history, so the conv
            // buffer would be empty while the kernel still indexes it.
            return Err(StatePoolConfigError::ZeroConvSpan);
        }
        if !self.has_recurrence() {
            if self.ring.is_some() || self.tail.is_some() {
                return Err(StatePoolConfigError::ConvOnlyCompanion);
            }
        } else if self.num_heads == 0 {
            return Err(StatePoolConfigError::ZeroHeads);
        } else if self.head_dim == 0 || self.state_dim == 0 {
            return Err(StatePoolConfigError::ZeroHeadDim);
        }
        if self.dtype == Dtype::Unknown {
            // `bytes_per_slot` would panic in `Dtype::size_bytes()`.
            return Err(StatePoolConfigError::UnknownDtype);
        }
        if let Some(ring) = self.ring {
            ring.validate()?;
        }
        if let Some(tail) = self.tail {
            tail.validate()?;
        }
        Ok(())
    }
}

/// Geometry of GLM-5.3-Flash's k-pool tail ring (`sparse_attn/index_tail`,
/// `glm5_next/state_cache.py`): per sparse-MLA layer, the indexer keys and
/// compression-gate scores of the tokens past the last whole `kpool` group.
///
/// It is a third coupled recurrent leaf: allocated, published and evicted
/// with the KDA conv and state leaves, off the same request. It has its own
/// layer count (the indexer's, not the KDA layers) and dtype, and it is NOT
/// split under tensor parallelism: the indexer scores one key per token, so
/// every device holds the whole ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailRingConfig {
    /// Layers holding a ring row: the indexer cache's layer count.
    pub num_layers: usize,
    /// Tokens per indexer scoring pool (`index_kpool`).
    pub kpool: usize,
    /// Indexer key width (`index_head_dim`), unpooled.
    pub head_dim: usize,
    /// Storage dtype; bfloat16, following the unquantized compression gate.
    pub dtype: Dtype,
}

impl TailRingConfig {
    /// Planes per row: index 0 holds keys, index 1 gate scores.
    pub const PLANES: usize = 2;

    /// One row's `[planes, kpool, head_dim]` shape.
    #[must_use]
    pub fn row_shape(&self) -> [usize; 3] {
        [Self::PLANES, self.kpool, self.head_dim]
    }

    /// Bytes of one layer's row.
    #[must_use]
    pub fn bytes_per_row(&self) -> usize {
        Self::PLANES * self.kpool * self.head_dim * self.dtype.size_bytes()
    }

    /// Bytes one request's ring occupies across its layers.
    #[must_use]
    pub fn bytes_per_slot(&self) -> usize {
        self.num_layers * self.bytes_per_row()
    }

    /// Verify the fields hold usable values.
    ///
    /// # Errors
    /// [`StatePoolConfigError::ZeroTailGeometry`] when any width is zero, and
    /// [`StatePoolConfigError::UnknownDtype`] for an unknown dtype.
    pub fn validate(&self) -> Result<(), StatePoolConfigError> {
        if self.num_layers == 0 || self.kpool == 0 || self.head_dim == 0 {
            return Err(StatePoolConfigError::ZeroTailGeometry);
        }
        if self.dtype == Dtype::Unknown {
            return Err(StatePoolConfigError::UnknownDtype);
        }
        Ok(())
    }
}

/// One coupled recurrent leaf, declared directly: MAX's
/// `RecurrentStateRegion`, a page of `num_layers` rows of `row_shape`, row
/// `page * num_layers + layer`.
///
/// [`StatePoolConfig`] is the conv and state pair most hybrids keep. A model
/// whose recurrence is some other set of leaves (Inkling's per-site short-conv
/// rings) lists them in [`ModelParams::recurrent_leaves`] instead; every leaf
/// of the list is coupled with the others, so one checkpoint holds all of
/// them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentLeafConfig {
    /// MAX's `leaf_id`, such as `conv/global/k`.
    pub id: &'static str,
    /// Rows a page holds, one per layer of the leaf's own layer set.
    pub num_layers: usize,
    /// One row's shape on one device before any tensor-parallel split.
    pub row_shape: SmallVec<[usize; 4]>,
    pub dtype: Dtype,
    /// The row axis tensor parallelism splits, or `None` when every device
    /// holds the whole row (a residual summed across ranks after the conv).
    pub tp_split_axis: Option<usize>,
}

impl RecurrentLeafConfig {
    /// Most axes a row may have.
    pub const MAX_ROW_RANK: usize = 4;

    /// Whether the split axis divides by `n_devices`.
    ///
    /// # Errors
    /// Names the leaf, the axis and the device count when it does not, or
    /// the axis when it is past the row: the plan check calls this before
    /// [`Self::validate`] has run.
    pub fn check_split(&self, n_devices: usize) -> Result<(), String> {
        let Some(axis) = self.tp_split_axis else {
            return Ok(());
        };
        match self.row_shape.get(axis) {
            None => Err(format!(
                "leaf {} splits row axis {axis}, past its {}-axis row",
                self.id,
                self.row_shape.len(),
            )),
            Some(width) if !width.is_multiple_of(n_devices) => Err(format!(
                "leaf {} splits row axis {axis} ({width}) across {n_devices} devices unevenly",
                self.id,
            )),
            Some(_) => Ok(()),
        }
    }

    /// This leaf as one of `n_devices` tensor-parallel devices holds it.
    ///
    /// # Panics
    /// When [`Self::check_split`] fails.
    #[must_use]
    pub fn per_device(&self, n_devices: usize) -> Self {
        assert!(n_devices > 0, "n_devices must be positive");
        if let Err(e) = self.check_split(n_devices) {
            panic!("recurrent {e}");
        }
        let mut row_shape = self.row_shape.clone();
        if let Some(axis) = self.tp_split_axis {
            row_shape[axis] /= n_devices;
        }
        Self {
            row_shape,
            ..self.clone()
        }
    }

    /// Bytes of one layer's row.
    #[must_use]
    pub fn bytes_per_row(&self) -> usize {
        self.row_shape.iter().product::<usize>() * self.dtype.size_bytes()
    }

    /// Verify the fields hold usable values.
    ///
    /// # Errors
    /// [`StatePoolConfigError::ZeroLeafGeometry`] for no layers, or a row
    /// with an empty axis or more than [`Self::MAX_ROW_RANK`] axes;
    /// [`StatePoolConfigError::LeafSplitAxis`] for a split axis past the row;
    /// [`StatePoolConfigError::UnknownDtype`].
    pub fn validate(&self) -> Result<(), StatePoolConfigError> {
        if self.num_layers == 0
            || !(1..=Self::MAX_ROW_RANK).contains(&self.row_shape.len())
            || self.row_shape.contains(&0)
        {
            return Err(StatePoolConfigError::ZeroLeafGeometry);
        }
        if self
            .tp_split_axis
            .is_some_and(|axis| axis >= self.row_shape.len())
        {
            return Err(StatePoolConfigError::LeafSplitAxis);
        }
        if self.dtype == Dtype::Unknown {
            return Err(StatePoolConfigError::UnknownDtype);
        }
        Ok(())
    }
}

/// Geometry of a model's speculative verify ring — the per-request scratch
/// leaf a ring-rollback fused spec graph declares
/// (`speculative_config.recurrent_state_rollback == "ring"`, MAX #100218).
///
/// The ring replaces the snapshot rollback's shadow copy: the verify records
/// each token's recurrent-state update into the request's ring rows and the
/// fold applies the accepted prefix afterwards, so nothing is copied before
/// the verify and the ring is never published and never checkpointed. A
/// record stores the raw key then each value head's delta row and decay
/// (`O(key_dim + value_dim)` elements, not the `O(key_dim * value_dim)` state
/// matrix), which is why one request's whole ring block is an order of
/// magnitude smaller than the recurrent state it stands in for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingPoolConfig {
    /// Key heads the ring shards over, split across tensor-parallel devices
    /// like the pools' heads.
    pub num_key_heads: usize,
    /// Which ring kernels this ring dispatches to; [`Self::ring_len`] fits
    /// this kind's compiled lengths.
    pub kernels: RingKernels,
    /// Record capacity rounded up to one of the ring kind's compiled lengths.
    pub ring_len: usize,
    /// f32 elements one record is padded to, so the ring's page divides the
    /// live pools' pages (MAX's `_ring_record_stride`). A registry value that
    /// drifts from the export's is caught by the spec input-layout check, which
    /// reads the stride the MEF actually declares.
    pub record_stride: usize,
}

/// The ring kernels a verify ring dispatches to. Each kind compiles its own
/// set of ring lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingKernels {
    /// The gated-delta ring kernels.
    GatedDelta,
    /// The KDA ring kernels.
    Kda,
}

impl RingKernels {
    /// Ring lengths this kind's ring kernels are compiled for: gated-delta
    /// `[2, 4, 8, 16]`, KDA `[2, 4, 8]`.
    #[must_use]
    pub fn compiled_lens(self) -> &'static [usize] {
        match self {
            Self::GatedDelta => &[2, 4, 8, 16],
            Self::Kda => &[2, 4, 8],
        }
    }
}

impl RingPoolConfig {
    /// This geometry with `ring_len` set to the shortest length its kernels
    /// are compiled for that holds a verify window of `window` tokens
    /// (`K + 1`), as the export derives it (MAX's `ring_len_for_window`). A
    /// window past the longest compiled length leaves the length unchanged.
    #[must_use]
    pub fn fitted_to_window(self, window: usize) -> Self {
        self.kernels
            .compiled_lens()
            .iter()
            .copied()
            .find(|&len| window <= len)
            .map_or(self, |ring_len| Self { ring_len, ..self })
    }

    /// This geometry fitted to its kernels' compiled lengths, or the
    /// `1 + k > ring_len` refusal when none of them holds the window.
    ///
    /// # Errors
    /// Returns an error naming `1 + k > ring_len` when `window` is longer
    /// than every length [`Self::kernels`] compiles.
    pub fn fit_to_window(self, window: usize) -> Result<Self, String> {
        let fitted = self.fitted_to_window(window);
        if fitted.ring_len < window {
            return Err(format!(
                "1 + k > ring_len: a {window}-token verify window needs a ring \
                 longer than any the {:?} ring kernels are compiled for ({:?})",
                self.kernels,
                self.kernels.compiled_lens()
            ));
        }
        Ok(fitted)
    }

    /// This geometry as one device sees it under tensor parallelism: the key
    /// heads split like the pools' heads.
    #[must_use]
    pub fn per_device(&self, n_devices: usize) -> Self {
        assert!(n_devices > 0, "n_devices must be positive");
        Self {
            num_key_heads: self.num_key_heads / n_devices,
            ..*self
        }
    }

    /// Bytes one layer's ring row occupies at `dtype` (always f32 in the
    /// graphs today; the parameter keeps the sizing honest if that changes).
    #[must_use]
    pub fn bytes_per_row(&self, dtype: Dtype) -> usize {
        self.num_key_heads * self.ring_len * self.record_stride * dtype.size_bytes()
    }

    /// Verify the fields hold usable values.
    ///
    /// # Errors
    /// See [`StatePoolConfigError`].
    pub fn validate(&self) -> Result<(), StatePoolConfigError> {
        if self.num_key_heads == 0 {
            return Err(StatePoolConfigError::ZeroRingHeads);
        }
        if self.ring_len == 0 {
            return Err(StatePoolConfigError::ZeroRingLen);
        }
        if self.record_stride == 0 {
            return Err(StatePoolConfigError::ZeroRingStride);
        }
        Ok(())
    }
}

/// Reason a [`StatePoolConfig::validate`] check failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatePoolConfigError {
    /// `num_layers == 0` — the pool declares no buffers at all.
    ZeroLayers,
    /// `conv_dim == 0` — the conv pool would have no channels.
    ZeroConvDim,
    /// `conv_span == 0` — the conv state retains no history.
    ZeroConvSpan,
    /// `num_heads == 0` — the recurrent state would hold no heads.
    ZeroHeads,
    /// `head_dim == 0` or `state_dim == 0` — the per-head recurrent state
    /// would be empty.
    ZeroHeadDim,
    /// A pool dtype is `Dtype::Unknown` — `size_bytes()` has no defined value.
    UnknownDtype,
    /// `ring.num_key_heads == 0` — the ring would hold no heads.
    ZeroRingHeads,
    /// `ring.ring_len == 0` — the ring would record nothing.
    ZeroRingLen,
    /// `ring.record_stride == 0` — a ring record would be empty.
    ZeroRingStride,
    /// A `tail` layer count, `kpool` or `head_dim` of zero.
    ZeroTailGeometry,
    /// A conv-only pool that also declares a ring or a tail ring: each of
    /// those rides a recurrence the pool does not have.
    ConvOnlyCompanion,
    /// A recurrent leaf with no layers, an empty row axis, or too many axes.
    ZeroLeafGeometry,
    /// A recurrent leaf's split axis is past its row.
    LeafSplitAxis,
}

impl std::fmt::Display for StatePoolConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroLayers => f.write_str("num_layers must be > 0"),
            Self::ZeroConvDim => f.write_str("conv_dim must be > 0"),
            Self::ZeroConvSpan => {
                f.write_str("conv_span must be > 0 (short_conv_kernel_size must exceed 1)")
            }
            Self::ZeroHeads => f.write_str("num_heads must be > 0"),
            Self::ZeroHeadDim => f.write_str("head_dim and state_dim must be > 0"),
            Self::UnknownDtype => f.write_str("pool dtypes must not be Dtype::Unknown"),
            Self::ZeroRingHeads => f.write_str("ring.num_key_heads must be > 0"),
            Self::ZeroRingLen => f.write_str("ring.ring_len must be > 0"),
            Self::ZeroRingStride => f.write_str("ring.record_stride must be > 0"),
            Self::ZeroTailGeometry => {
                f.write_str("tail.num_layers, tail.kpool and tail.head_dim must be > 0")
            }
            Self::ConvOnlyCompanion => {
                f.write_str("a conv-only state pool declares no ring or tail ring")
            }
            Self::ZeroLeafGeometry => {
                f.write_str("a recurrent leaf needs layers and a row of one to four non-zero axes")
            }
            Self::LeafSplitAxis => f.write_str("a recurrent leaf's split axis must be in its row"),
        }
    }
}

impl std::error::Error for StatePoolConfigError {}

/// Tensor-parallel slot count of one input field as a function of device count.
// A field present only under TP (absent single-device) lands with the first
// verified consumer in the TP-activation PR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cardinality {
    /// One shared slot at every device count.
    Single,
    /// `n_devices` device-major slots — present (one per device) at any count.
    PerDevice,
}

impl Cardinality {
    /// Slots this field occupies at `n_devices` (device-major width).
    #[must_use]
    pub fn count(self, n_devices: usize) -> usize {
        match self {
            Self::Single => 1,
            Self::PerDevice => n_devices,
        }
    }
}

/// Per-field tensor-parallel cardinality: how each non-KV input field expands
/// under [`InputSlotMap::device_major`]. This is model-schema-specific — a text
/// model replicates its comm signal buffer per device and another may also
/// replicate `row_offsets` — so it is declared per registry entry, not assumed
/// globally. KV cache groups are always per-device and are not listed here. Only
/// consulted at `n_devices > 1`; `device_major` is the identity at `n_devices
/// <= 1`, so single-device entries are unaffected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldCardinality {
    pub tokens: Cardinality,
    pub row_offsets: Cardinality,
    pub return_n_logits: Cardinality,
    pub image_embeddings: Cardinality,
    pub image_token_indices: Cardinality,
    pub signal_buffer: Cardinality,
    pub indexer_score_scratch: Cardinality,
    /// [`InputSlotMap::batch_context_length`]: one shared scalar, or one per
    /// device under data parallelism, where each slot holds its attention
    /// replica's sum (`DeepseekV3Inputs.batch_context_lengths`).
    pub batch_context_length: Cardinality,
}

impl Default for FieldCardinality {
    /// The common single-device-derived text-model layout: the comm signal
    /// buffer and image inputs are per-device, the token/offset/logit-count
    /// inputs are shared. A model whose TP graph differs (e.g. one that
    /// replicates `row_offsets`) overrides this in its registry entry. Inert at
    /// `n_devices == 1`.
    fn default() -> Self {
        Self {
            tokens: Cardinality::Single,
            row_offsets: Cardinality::Single,
            return_n_logits: Cardinality::Single,
            image_embeddings: Cardinality::PerDevice,
            image_token_indices: Cardinality::PerDevice,
            signal_buffer: Cardinality::PerDevice,
            indexer_score_scratch: Cardinality::PerDevice,
            batch_context_length: Cardinality::Single,
        }
    }
}

/// Number of double-buffer groups in MAX's expert-parallel comm plumbing.
/// Must match `NUM_GROUPS` in `max/python/max/nn/ep_config.py`: the
/// EP kernels ping-pong between two buffer groups to avoid racing.
pub const EP_NUM_GROUPS: usize = 2;

/// Kind of a model-declared extra input. Each kind has a fixed slot width as
/// a function of device count ([`Self::width`]) and a fixed wiring shape in
/// `PersistentInputMap`; the extra tail is appended after the KV groups in
/// declaration order (see [`InputSlotMap::extra_inputs`]).
///
/// The first three kinds are the expert-parallel (EP) runtime contract
/// (`max/mach/docs/expert-parallelism.md`, contract 2); the DP-scaffold kinds
/// (`DataParallelSplits`, `BatchContextLengths`) exist because GLM-class EP
/// graphs declare them even at DP=1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraInputKind {
    /// EP inter-block sync counters: `EP_NUM_GROUPS * n_devices` zero-filled
    /// int32 device buffers, slot `i` on device `i % n_devices` (group-major,
    /// matching `EPBatchManager._atomic_counters_input_types`). Allocated
    /// once, zero-filled; `ep_init` re-zeroes them during the handshake.
    EpAtomicCounters,
    /// EP symmetric-heap pointer tensors: `3 * EP_NUM_GROUPS` CPU uint64
    /// `[n_devices]` tensors in slot order send×2, recv×2, recv-count×2
    /// (buffer-type-major, group-minor — matching
    /// `EPBatchManager.fetch_buffers`). Values come from the one-time ep-init
    /// handshake and are constant for the engine lifetime.
    EpPointerTensors,
    /// EPLB expert-load tallies: one zero-filled uint64 `[rows, slots_per_gpu]`
    /// device buffer per device, slot `i` on device `i`, declared right after
    /// [`Self::EpPointerTensors`] by a profiled export. Never reset: the host
    /// differences successive readings.
    EplbExpertLoad,
    /// Host (CPU) replica of `row_offsets`, refreshed per step with the same
    /// offsets as the device copy. uint32 `[batch + 1]`, for the graphs that
    /// cast to int64 in-graph (the unified spec family and the M3 trunk).
    HostRowOffsets,
    /// Data-parallel split boundaries: CPU int64 `[dp + 1]` row bounds.
    DataParallelSplits,
    /// Per-replica thinking-phase context length: CPU int32 `[1]`, constant 0
    /// (whole prompt in one shot; same invariant as the fused-MTP adapter).
    BatchContextLengths,
    /// Per-token M-RoPE positions: one shared int64 `[3, total_seq_len]`
    /// device tensor (rows: temporal, height, width), refreshed per step from
    /// [`ReadyBatch::decoder_position_ids`](crate::ReadyBatch). Declared by
    /// Qwen3.5's graph at either KV dtype; its text rope consumes explicit
    /// positions so image tokens can advance by their compressed grid extent
    /// (`crate::mrope`). One tensor at every device count — the TP graph
    /// takes a single shared copy, like `tokens`.
    DecoderPositionIds,
    /// Summed context length: one CPU uint32 `[1]` per device, holding
    /// its attention replica's summed per-row context. A sparse-attention prefill plan
    /// sizes its CSR buffers from it with no bounds check, so it is a
    /// correctness input: an undershoot overruns device memory silently, an
    /// overshoot only allocates more.
    TotalContextLength,
    /// A value a pipeline stage receives from the stage before it, one per
    /// manifest boundary input, after every other input. The stage executor
    /// wires it; the input map leaves it alone.
    PipelineStageValue,
}

impl ExtraInputKind {
    /// Slots this kind occupies at `n_devices`.
    #[must_use]
    pub fn width(self, n_devices: usize) -> usize {
        match self {
            Self::EpAtomicCounters => EP_NUM_GROUPS * n_devices,
            Self::EpPointerTensors => 3 * EP_NUM_GROUPS,
            Self::EplbExpertLoad | Self::TotalContextLength | Self::PipelineStageValue => n_devices,
            Self::HostRowOffsets
            | Self::DataParallelSplits
            | Self::BatchContextLengths
            | Self::DecoderPositionIds => 1,
        }
    }
}

/// One model-declared extra input appended after the KV groups. `name` labels
/// the entry in errors/logs; `kind` fully determines slot width and wiring
/// (a per-kind cardinality field would only invite declarations the wiring
/// cannot produce — the `UnsupportedCardinality` lesson).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraInputSpec {
    pub name: &'static str,
    pub kind: ExtraInputKind,
}

/// Maps logical input names to slot indices in the model's input map.
///
/// Unused optional slots are set to [`InputSlotMap::UNUSED`]. Each KV cache
/// group occupies consecutive slots starting at `kv_cache_group_start[g]`:
/// `kv_blocks`, `cache_lengths`, `lookup_table`, `max_prompt_length`,
/// `max_cache_length`, `page_stride`, `dispatch_metadata`, then
/// `mixed_step_split` when [`Self::kv_mixed_step_split`] is set
/// (`KVCacheInputsPerDevice`'s field order).
/// `field_cardinality` declares, per model, which non-KV fields the TP graph
/// replicates per device (consumed by [`Self::device_major`]). `extra_inputs`
/// declares a positionless tail of model-specific inputs (EP counters/
/// pointers, DP scaffolding) laid out after everything else in declaration order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputSlotMap {
    pub tokens: usize,
    pub row_offsets: usize,
    pub return_n_logits: usize,
    /// CPU DP row bounds before the image inputs, or UNUSED.
    pub data_parallel_splits: usize,
    /// CPU replica of the global ragged offsets, or UNUSED.
    pub host_row_offsets: usize,
    pub image_embeddings: usize,
    pub image_token_indices: usize,
    pub signal_buffer: usize,
    /// Per-device `f32` indexer scratch with a stable address.
    /// Shape from [`ModelParams::indexer_score_scratch_shape`].
    pub indexer_score_scratch: usize,
    /// Host `int32[1]` holding the batch's summed page-aligned context (each
    /// row's cached plus active tokens, rounded up to a page), or UNUSED.
    /// Positioned rather than an [`ExtraInputKind`] because the
    /// DeepSeek-family graphs declare it right after the ragged inputs and
    /// before the KV groups (`DeepseekV3BatchProcessor.get_symbolic_inputs`).
    pub batch_context_length: usize,
    /// Each token's position in its own sequence: device-0 uint32
    /// `[total_seq_len]`, the row's cached length plus the token's index in
    /// the row, or UNUSED. Positioned rather than an [`ExtraInputKind`]
    /// because the registered decoder contract declares it right after
    /// `row_offsets` (`DecoderInputs.token_positions`), ahead of the KV groups.
    pub token_positions: usize,
    pub kv_cache_group_start: SmallVec<[usize; 2]>,
    /// Slots in one KV group's per-device record, one width for every group:
    /// [`InputSlotMap::MHA_KV_GROUP_WIDTH`] or
    /// [`InputSlotMap::MLA_KV_GROUP_WIDTH`], before any quantization scales
    /// ([`Self::kv_group_scales`]); [`Self::group_width`] is the full width.
    ///
    /// No model mixes MHA and MLA groups — GLM-5.3-Flash's hybrid splits KDA
    /// against MLA, and the KDA half holds state pools rather than a KV group
    /// at all. `validate` refuses a width that does not match a declared
    /// record.
    pub kv_group_width: usize,
    /// Per KV group, the `kv_cache_configs` index of the group holding its
    /// quantization scales, or `None`. A scaled group's record carries
    /// [`InputSlotMap::KV_SCALES_WIDTH`] more slots (`kv_scales`,
    /// `scales_page_stride`, `scales_lookup_table`) between `page_stride` and
    /// `dispatch_metadata`, the order `KVCacheInputsPerDevice` declares them
    /// in. The scales group has no record of its own; it shares the scaled
    /// group's allocation class, so its pages use the same lookup table.
    /// Empty when no group is scaled.
    pub kv_group_scales: SmallVec<[Option<usize>; 2]>,
    /// Whether every group's record ends with its `mixed_step_split` record
    /// (CPU `uint32[7]`), as an export that declares it on every paged leaf
    /// does ([`Self::with_kv_mixed_step_split`]). An older export leaves it
    /// unset and keeps its record widths.
    pub kv_mixed_step_split: bool,
    /// Whether the per-device signal buffers trail every other input, extra
    /// tail included, rather than sitting in the field run
    /// ([`ModelParams::expanded_input_slots`] sets it for the entries in
    /// [`crate::model_registry::SIGNAL_BUFFERS_AFTER_INPUTS`]). The extras then
    /// sit before them, and only [`Self::total_slots`] counts them.
    pub trailing_signal_buffer: bool,
    /// Where a recurrent-state model's pools sit, or `None` for the ordinary
    /// attention-only model. Not an [`ExtraInputSpec`]: the span is
    /// model-derived (`1 + 2 * num_layers`) and [`ExtraInputKind::width`] is a
    /// static per-kind function by design.
    pub state_pool: Option<StatePoolSlots>,
    pub field_cardinality: FieldCardinality,
    /// Extra-input tail, in slot order. Empty for every dense model —
    /// byte-identical layout to the pre-EP map.
    pub extra_inputs: SmallVec<[ExtraInputSpec; 2]>,
}

/// Which shape the graph declares a recurrent state pool in.
///
/// MAX restructured this in modular#98902: the state stopped being a pool the
/// engine hands out slots from and became a child of the cache tree, so the
/// graph no longer takes one buffer per layer. The engine still owns which
/// slot a request occupies -- it just publishes the rows that slot covers
/// instead of a slot index, which is why the ownership model of
/// [`StatePoolSlots`] is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatePoolLayout {
    /// One `slot_idx` plus two buffers per layer per device. What every export
    /// before modular#98902 declares.
    PerLayer,

    /// Four slots per device: the conv pool, the recurrent pool, and one
    /// `[num_layers, batch]` row-id tensor for each. Rows are page-major --
    /// slot `s` layer `l` is row `s * num_layers + l`
    /// (`RecurrentStateRegion.rows_of`) -- so a slot still names a contiguous
    /// run and the engine's claim, wipe and checkpoint stay slot-shaped.
    Pooled,

    /// Two slots per device: the conv pool and its `[num_layers, batch]`
    /// row-id tensor, for a [`StatePoolConfig::conv_only`] pool. The graph
    /// declares one recurrent-state region, so the cache tree's recurrent
    /// child flattens to that leaf's `pool` and `live_row_ids` alone (LFM3's
    /// `lfm3/conv`).
    PooledConv,

    /// Six slots per device: the [`Self::Pooled`] four, then GLM-5.3-Flash's
    /// k-pool tail ring and its `[num_tail_layers, batch]` row-id tensor
    /// (`glm5_next/state_cache.py`'s third region). The ring has its own
    /// layer count, so its rows are `page * tail_layers + layer`.
    PooledTail {
        /// Layers of the tail ring: the indexer cache's, not the KDA ones.
        tail_layers: usize,
    },

    /// Two slots per leaf per device: each of
    /// [`ModelParams::recurrent_leaves`]' pools, then its own
    /// `[num_layers, batch]` row-id tensor, in leaf order. [`Self::PooledConv`],
    /// [`Self::Pooled`] and [`Self::PooledTail`] are this run over one, two and
    /// three leaves.
    PooledLeaves {
        /// Coupled leaves per device.
        leaves: usize,
    },
}

/// Where a recurrent-state model's pool inputs sit in the model input map.
///
/// The MEF declares them as one contiguous run in
/// `[slot_idx x n, conv_pool x n x num_layers, state_pool x n x num_layers]`
/// order, each recurrent block device-major, so one base plus the layer and
/// device counts fixes every slot. Under tensor parallelism the KDA heads are
/// split and the recurrent pools follow them, so every device owns its own
/// shard of every
/// layer's pool; at `n_devices == 1` the run is the original single-device
/// layout, slot for slot. That is the [`StatePoolLayout::PerLayer`] form; the
/// pooled forms are laid out as [`StatePoolLayout`] describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatePoolSlots {
    /// Under [`StatePoolLayout::PerLayer`], the first `[batch]` uint32 per-row
    /// slot index; device `d`'s is `slot_idx + d`. Varies with batch size, so
    /// the executor refreshes it every step like `cache_lengths`. Shared by
    /// both pool kinds — one slot addresses a request's whole cross-step state.
    ///
    /// Under the pooled layouts it is only the run's base slot, device 0's conv
    /// pool, and no slot-index tensor sits there.
    pub slot_idx: usize,
    /// First conv-pool buffer; device `d`'s layer `l` is
    /// `conv_start + d * num_layers + l`.
    pub conv_start: usize,
    /// First recurrent-state buffer, laid out like `conv_start`.
    pub state_start: usize,
    pub num_layers: usize,
    /// Devices the recurrent pools are split across.
    pub n_devices: usize,
    /// Which shape the graph declares the pool in.
    pub layout: StatePoolLayout,
}

/// Fill `out` with the `[num_layers, batch]` row-id tensor for `slots`,
/// row-major: layer `l` of sequence `i` at `l * batch + i`.
///
/// Free-standing because two callers need it and only one of them holds a
/// [`StatePoolSlots`]: the base path stages it from the graph's slot
/// descriptor, while the fused spec path has only the pool manager. They must
/// agree — the spec step verifies on a shadow copy addressed by these same
/// rows, so a disagreement reads another request's recurrent state and
/// produces fluent, wrong output rather than a crash.
///
/// # Panics
/// Panics if a row would not fit in the `u32` the graph declares.
pub fn write_state_pool_row_ids(num_layers: usize, slots: &[u32], out: &mut Vec<u32>) {
    out.clear();
    out.resize(slots.len() * num_layers, 0);
    for (i, &slot) in slots.iter().enumerate() {
        let base = slot as usize * num_layers;
        for layer in 0..num_layers {
            out[layer * slots.len() + i] =
                u32::try_from(base + layer).expect("state pool row fits in u32");
        }
    }
}

impl StatePoolSlots {
    /// Pack a single-device run contiguously from `base`, in the MEF's
    /// declaration order. This is the form a registry entry declares; the
    /// executor expands it with [`InputSlotMap::device_major`].
    #[must_use]
    pub fn packed_from(base: usize, num_layers: usize) -> Self {
        Self::packed_from_devices(base, num_layers, 1)
    }

    /// Pack the device-major run contiguously from `base`.
    #[must_use]
    pub fn packed_from_devices(base: usize, num_layers: usize, n_devices: usize) -> Self {
        Self {
            slot_idx: base,
            conv_start: base + n_devices,
            state_start: base + n_devices * (1 + num_layers),
            num_layers,
            n_devices,
            layout: StatePoolLayout::PerLayer,
        }
    }

    /// Pack the post-modular#98902 run contiguously from `base`: per device,
    /// the conv pool, the recurrent pool, then their two `[num_layers, batch]`
    /// row-id tensors, device-major
    /// (`RecurrentStateInputs.symbolic` / `.flatten`).
    #[must_use]
    pub fn pooled_from_devices(base: usize, num_layers: usize, n_devices: usize) -> Self {
        Self {
            slot_idx: base,
            // Device 0's two pools. The per-layer stride these two fields
            // document does not apply here -- one pool per device, not one
            // per layer -- so read them through `conv_pool_on` /
            // `state_pool_on`, which is also what the row-id tables between
            // them are spaced for.
            conv_start: base,
            state_start: base + 2,
            num_layers,
            n_devices,
            layout: StatePoolLayout::Pooled,
        }
    }

    /// Pack a conv-only run ([`StatePoolLayout::PooledConv`]): per device the
    /// conv pool and its rows, device-major.
    #[must_use]
    pub fn pooled_conv_from_devices(base: usize, num_layers: usize, n_devices: usize) -> Self {
        Self {
            state_start: base,
            layout: StatePoolLayout::PooledConv,
            ..Self::pooled_from_devices(base, num_layers, n_devices)
        }
    }

    /// Pack the pooled run with GLM-5.3-Flash's tail ring
    /// ([`StatePoolLayout::PooledTail`]): per device the conv pool, its rows,
    /// the recurrent pool, its rows, the tail ring, its rows, device-major.
    ///
    /// # Panics
    /// Panics when `num_tail_layers == 0`; that run is
    /// [`Self::pooled_from_devices`].
    #[must_use]
    pub fn pooled_with_tail_from_devices(
        base: usize,
        num_layers: usize,
        num_tail_layers: usize,
        n_devices: usize,
    ) -> Self {
        assert!(
            num_tail_layers > 0,
            "a pooled run with no tail ring is `pooled_from_devices`",
        );
        Self {
            layout: StatePoolLayout::PooledTail {
                tail_layers: num_tail_layers,
            },
            ..Self::pooled_from_devices(base, num_layers, n_devices)
        }
    }

    /// Pack the pooled run of `leaves` declared leaves
    /// ([`StatePoolLayout::PooledLeaves`]): per device each leaf's pool, then
    /// its rows, device-major. Each leaf's layer count is its own, in
    /// [`ModelParams::recurrent_leaves`], so the run's `num_layers` is 0.
    ///
    /// # Panics
    /// When `leaves == 0`.
    #[must_use]
    pub fn pooled_leaves_from_devices(base: usize, leaves: usize, n_devices: usize) -> Self {
        assert!(leaves > 0, "a pooled run needs at least one leaf");
        Self {
            layout: StatePoolLayout::PooledLeaves { leaves },
            ..Self::pooled_from_devices(base, 0, n_devices)
        }
    }

    /// Slots per device in the pooled form: each pool immediately followed by
    /// its own row-id tensor -- `[conv pool, conv rows, recurrent pool,
    /// recurrent rows]`. That interleaving is `RecurrentLeafInputs`' field
    /// order (`pool`, then `live_row_ids`) flattened per leaf; an earlier
    /// spelling grouped both pools before both row-id tensors, and a run
    /// against it hands the graph a pool where it reads row ids.
    pub const POOLED_SLOTS_PER_DEVICE: usize = 4;

    /// Leaves in one device's pooled run, each a pool and its row ids: the
    /// conv pool alone, conv and state, the tail ring after them, or the
    /// declared leaves. Zero for the per-layer form.
    #[must_use]
    pub fn pooled_leaves(&self) -> usize {
        match self.layout {
            StatePoolLayout::PerLayer => 0,
            StatePoolLayout::PooledConv => 1,
            StatePoolLayout::Pooled => 2,
            StatePoolLayout::PooledTail { .. } => 3,
            StatePoolLayout::PooledLeaves { leaves } => leaves,
        }
    }

    /// Slot of `device`'s pool of pooled leaf `leaf`.
    ///
    /// # Panics
    /// On a per-layer run, or past the run's leaves.
    #[must_use]
    pub fn pool_on(&self, device: usize, leaf: usize) -> usize {
        self.assert_pooled("pool_on");
        let leaves = self.pooled_leaves();
        assert!(leaf < leaves, "leaf {leaf} of a {leaves}-leaf pooled run");
        self.slot_idx + 2 * (leaves * device + leaf)
    }

    /// Slot of `device`'s `[num_layers, batch]` row-id tensor of pooled leaf
    /// `leaf`.
    ///
    /// # Panics
    /// As [`Self::pool_on`].
    #[must_use]
    pub fn rows_on(&self, device: usize, leaf: usize) -> usize {
        self.pool_on(device, leaf) + 1
    }

    /// Whether the run's second leaf is a [`StatePoolConfig`]'s recurrent
    /// pool: every conv and state run but the conv-only
    /// [`StatePoolLayout::PooledConv`].
    #[must_use]
    pub fn has_state(&self) -> bool {
        !matches!(
            self.layout,
            StatePoolLayout::PooledConv | StatePoolLayout::PooledLeaves { .. }
        )
    }

    /// Whether the run carries the k-pool tail ring
    /// ([`StatePoolLayout::PooledTail`]).
    #[must_use]
    pub fn has_tail(&self) -> bool {
        matches!(self.layout, StatePoolLayout::PooledTail { .. })
    }

    /// Layers of the k-pool tail ring, or zero without one.
    #[must_use]
    pub fn num_tail_layers(&self) -> usize {
        match self.layout {
            StatePoolLayout::PooledTail { tail_layers } => tail_layers,
            _ => 0,
        }
    }

    /// Whether the graph declares the pooled (post-modular#98902) form.
    #[must_use]
    pub fn is_pooled(&self) -> bool {
        matches!(
            self.layout,
            StatePoolLayout::Pooled
                | StatePoolLayout::PooledConv
                | StatePoolLayout::PooledTail { .. }
                | StatePoolLayout::PooledLeaves { .. }
        )
    }

    /// Row a slot's `layer` occupies, page-major like
    /// `RecurrentStateRegion.rows_of`. The engine still owns the slot; this is
    /// the only place that ownership is translated into what the graph reads.
    #[must_use]
    pub fn row_of(&self, slot: usize, layer: usize) -> usize {
        slot * self.num_layers + layer
    }

    /// Fill `out` with the `[num_layers, batch]` row-id tensor for `slots`,
    /// row-major: layer `l` of sequence `i` at `l * batch + i`.
    ///
    /// The one place a batch's slot ownership becomes the rows the graph
    /// reads. A transposition here is not a crash — it reads another
    /// request's recurrent state and produces fluent, wrong output — so it
    /// lives in a function with its own test rather than inline in the
    /// per-step staging loop.
    ///
    /// # Panics
    /// Panics if a row would not fit in the `u32` the graph declares.
    pub fn write_row_ids(&self, slots: &[u32], out: &mut Vec<u32>) {
        write_state_pool_row_ids(self.num_layers, slots, out);
    }

    /// Slot of `device`'s conv pool.
    ///
    /// # Panics
    /// Panics on a [`StatePoolLayout::PerLayer`] run, whose conv pools are per
    /// layer — wiring one whole-pool buffer there would feed layer 0's pool as
    /// if it held every layer.
    #[must_use]
    pub fn conv_pool_on(&self, device: usize) -> usize {
        self.pool_on(device, 0)
    }

    /// Slot of `device`'s recurrent-state pool.
    ///
    /// # Panics
    /// As [`Self::pool_on`]: a [`StatePoolLayout::PooledConv`] run has one
    /// leaf, so no recurrent pool.
    #[must_use]
    pub fn state_pool_on(&self, device: usize) -> usize {
        self.pool_on(device, 1)
    }

    /// Slot of `device`'s `[num_layers, batch]` conv row-id tensor.
    ///
    /// # Panics
    /// As [`Self::conv_pool_on`].
    #[must_use]
    pub fn conv_rows_on(&self, device: usize) -> usize {
        self.rows_on(device, 0)
    }

    /// Slot of `device`'s `[num_layers, batch]` recurrent row-id tensor.
    ///
    /// # Panics
    /// As [`Self::state_pool_on`].
    #[must_use]
    pub fn state_rows_on(&self, device: usize) -> usize {
        self.rows_on(device, 1)
    }

    /// Slot of `device`'s k-pool tail ring.
    ///
    /// # Panics
    /// Panics unless the run is [`StatePoolLayout::PooledTail`].
    #[must_use]
    pub fn tail_pool_on(&self, device: usize) -> usize {
        assert!(
            self.has_tail(),
            "tail_pool_on is a pooled-with-tail accessor"
        );
        self.pool_on(device, 2)
    }

    /// Slot of `device`'s `[num_tail_layers, batch]` tail-ring row-id tensor.
    ///
    /// # Panics
    /// As [`Self::tail_pool_on`].
    #[must_use]
    pub fn tail_rows_on(&self, device: usize) -> usize {
        assert!(
            self.has_tail(),
            "tail_rows_on is a pooled-with-tail accessor"
        );
        self.rows_on(device, 2)
    }

    /// The same run at `n_devices`, in whichever form it declares.
    #[must_use]
    pub fn at_devices(&self, n_devices: usize) -> Self {
        if self.has_tail() {
            return Self::pooled_with_tail_from_devices(
                self.slot_idx,
                self.num_layers,
                self.num_tail_layers(),
                n_devices,
            );
        }
        if let StatePoolLayout::PooledLeaves { leaves } = self.layout {
            return Self::pooled_leaves_from_devices(self.slot_idx, leaves, n_devices);
        }
        if self.layout == StatePoolLayout::PooledConv {
            return Self::pooled_conv_from_devices(self.slot_idx, self.num_layers, n_devices);
        }
        if self.is_pooled() {
            return Self::pooled_from_devices(self.slot_idx, self.num_layers, n_devices);
        }
        Self::packed_from_devices(self.slot_idx, self.num_layers, n_devices)
    }

    /// The same run starting at `base`.
    #[must_use]
    pub fn rebased(&self, base: usize) -> Self {
        if self.has_tail() {
            return Self::pooled_with_tail_from_devices(
                base,
                self.num_layers,
                self.num_tail_layers(),
                self.n_devices,
            );
        }
        if let StatePoolLayout::PooledLeaves { leaves } = self.layout {
            return Self::pooled_leaves_from_devices(base, leaves, self.n_devices);
        }
        if self.layout == StatePoolLayout::PooledConv {
            return Self::pooled_conv_from_devices(base, self.num_layers, self.n_devices);
        }
        if self.is_pooled() {
            return Self::pooled_from_devices(base, self.num_layers, self.n_devices);
        }
        Self::packed_from_devices(base, self.num_layers, self.n_devices)
    }

    fn assert_pooled(&self, what: &str) {
        assert!(
            self.is_pooled(),
            "{what} is a pooled-layout accessor, but this run is per-layer",
        );
    }

    fn assert_per_layer(&self, what: &str) {
        assert!(
            !self.is_pooled(),
            "{what} is a per-layer accessor, but this run is pooled",
        );
    }

    /// Slots the run occupies: one `slot_idx` and two buffers per layer, per
    /// device. The pooled forms take a pool and its rows per leaf, per device.
    #[must_use]
    pub fn width(&self) -> usize {
        match self.layout {
            StatePoolLayout::Pooled
            | StatePoolLayout::PooledConv
            | StatePoolLayout::PooledTail { .. }
            | StatePoolLayout::PooledLeaves { .. } => 2 * self.pooled_leaves() * self.n_devices,
            StatePoolLayout::PerLayer => self.n_devices * (1 + 2 * self.num_layers),
        }
    }

    /// Lowest slot the run claims.
    #[must_use]
    pub fn start(&self) -> usize {
        if self.is_pooled() {
            return self.slot_idx;
        }
        self.slot_idx.min(self.conv_start).min(self.state_start)
    }

    /// One past the highest slot the run claims.
    #[must_use]
    pub fn end(&self) -> usize {
        if self.is_pooled() {
            return self.slot_idx + self.width();
        }
        let span = self.n_devices * self.num_layers;
        (self.slot_idx + self.n_devices)
            .max(self.conv_start + span)
            .max(self.state_start + span)
    }

    /// Slot of `device`'s per-row slot-index tensor.
    #[must_use]
    pub fn slot_idx_on(&self, device: usize) -> usize {
        self.assert_per_layer("slot_idx_on");
        self.slot_idx + device
    }

    /// Slot of `device`'s conv pool for `layer`.
    #[must_use]
    pub fn conv(&self, device: usize, layer: usize) -> usize {
        self.assert_per_layer("conv");
        self.conv_start + device * self.num_layers + layer
    }

    /// Slot of `device`'s recurrent-state pool for `layer`.
    #[must_use]
    pub fn state(&self, device: usize, layer: usize) -> usize {
        self.assert_per_layer("state");
        self.state_start + device * self.num_layers + layer
    }

    /// Whether the run is the contiguous form [`Self::packed_from_devices`]
    /// builds. Only that form has a verified layout; the executor wires it
    /// positionally.
    #[must_use]
    pub fn is_packed(&self) -> bool {
        if self.has_tail() {
            return self.num_tail_layers() > 0
                && *self
                    == Self::pooled_with_tail_from_devices(
                        self.slot_idx,
                        self.num_layers,
                        self.num_tail_layers(),
                        self.n_devices,
                    );
        }
        if let StatePoolLayout::PooledLeaves { leaves } = self.layout {
            return leaves > 0
                && *self
                    == Self::pooled_leaves_from_devices(self.slot_idx, leaves, self.n_devices);
        }
        if self.layout == StatePoolLayout::PooledConv {
            return *self
                == Self::pooled_conv_from_devices(self.slot_idx, self.num_layers, self.n_devices);
        }
        if self.is_pooled() {
            return *self
                == Self::pooled_from_devices(self.slot_idx, self.num_layers, self.n_devices);
        }
        *self == Self::packed_from_devices(self.slot_idx, self.num_layers, self.n_devices)
    }
}

/// Reason a [`InputSlotMap::validate`] check failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputSlotValidationError {
    /// `kv_cache_group_start` has no entries; the map cannot wire any
    /// per-group slots.
    NoKvCacheGroups,
    /// A required field (`tokens`, `row_offsets`, or `return_n_logits`)
    /// is left as [`InputSlotMap::UNUSED`]. The executor unconditionally
    /// wires these per-step, so leaving them unassigned is a structural
    /// error rather than an opt-out.
    MissingRequiredField { name: &'static str },
    /// Two or more assigned (non-`UNUSED`) field slots resolved to the
    /// same index. Each tuple is `(field_name, slot_index)`.
    DuplicateAssignment {
        first: (&'static str, usize),
        second: (&'static str, usize),
    },
    /// A KV cache group's slot region overlaps another group or a
    /// top-level field.
    KvGroupOverlap {
        group_index: usize,
        group_start: usize,
        group_end: usize,
        conflicts_with: &'static str,
    },
    /// Two device-major slot regions overlap once each per-device field is
    /// expanded to its `[base, base + n_devices)` span and each KV group to its
    /// `n_devices * group_width(g)` span. Surfaced only by
    /// [`InputSlotMap::validate_device_major`], which knows the device count (a
    /// `Config` property `validate` cannot see).
    PerDeviceRangeOverlap {
        first: &'static str,
        second: &'static str,
        n_devices: usize,
    },
    /// A tensor-parallel (`n_devices > 1`) [`InputSlotMap::device_major`] was
    /// requested on a non-compact template (gaps or a nonzero base). TP requires
    /// the compact single-device form; there is no verified ABI for a custom map.
    NonCompactTemplate,
    /// A field declared a [`Cardinality`] that `PersistentInputMap` does not
    /// wire generically. `row_offsets` and the two image fields read
    /// `field_cardinality` at allocation/wiring time
    /// (`persistent_input_map.rs`); the other four fields have a hard-coded
    /// wiring shape (`tokens` / `return_n_logits` wire once, `signal_buffer`
    /// / `indexer_score_scratch` wire `n_devices` copies) independent of
    /// what's declared here. Declaring any of those four outside its wired
    /// shape would size the layout for a cardinality the wiring code never
    /// produces — a real model needing that
    /// combination must first make the wiring generic for that field.
    UnsupportedCardinality {
        field: &'static str,
        declared: Cardinality,
    },
    /// Two `extra_inputs` entries declared the same [`ExtraInputKind`].
    /// `PersistentInputMap` owns exactly one buffer family per kind, so a
    /// second declaration would wire slots the update path never refreshes.
    DuplicateExtraInputKind { kind: ExtraInputKind },
    /// A `state_pool` run declared zero layers, or a non-contiguous layout.
    /// The executor wires the run positionally from one base, so only the
    /// packed form ([`StatePoolSlots::packed_from`]) has a defined ABI.
    MalformedStatePool,
    /// The `state_pool` run overlaps a KV group or an assigned top-level field.
    StatePoolOverlap { conflicts_with: &'static str },
    /// `kv_group_scales` is non-empty but does not name one entry per KV
    /// group.
    KvGroupScalesLength { declared: usize, groups: usize },
}

impl std::fmt::Display for InputSlotValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoKvCacheGroups => f.write_str("kv_cache_group_start is empty"),
            Self::MissingRequiredField { name } => {
                write!(f, "required field `{name}` is UNUSED")
            }
            // `first.1 == second.1` by construction (that's what makes
            // the assignment a duplicate); only one slot is printed.
            Self::DuplicateAssignment { first, second } => write!(
                f,
                "{} and {} both claim slot {}",
                first.0, second.0, first.1
            ),
            Self::KvGroupOverlap {
                group_index,
                group_start,
                group_end,
                conflicts_with,
            } => write!(
                f,
                "KV group {group_index} (slots {group_start}..{group_end}) overlaps \
                 {conflicts_with}"
            ),
            Self::PerDeviceRangeOverlap {
                first,
                second,
                n_devices,
            } => write!(
                f,
                "device-major regions of {first} and {second} overlap at n_devices={n_devices}"
            ),
            Self::NonCompactTemplate => f.write_str(
                "tensor-parallel serving requires a compact input-slot template (no gaps / nonzero base)",
            ),
            Self::UnsupportedCardinality { field, declared } => write!(
                f,
                "field `{field}` declared {declared:?}, but PersistentInputMap only wires it at its default cardinality"
            ),
            Self::DuplicateExtraInputKind { kind } => write!(
                f,
                "extra_inputs declares {kind:?} more than once; each kind may appear at most once"
            ),
            Self::MalformedStatePool => f.write_str(
                "state_pool must declare at least one layer and pack contiguously as \
                 [slot_idx, conv x layers, state x layers]",
            ),
            Self::StatePoolOverlap { conflicts_with } => {
                write!(f, "the state_pool run overlaps {conflicts_with}")
            }
            Self::KvGroupScalesLength { declared, groups } => write!(
                f,
                "kv_group_scales names {declared} groups but the map declares {groups} \
                 KV groups"
            ),
        }
    }
}

impl std::error::Error for InputSlotValidationError {}

impl InputSlotMap {
    /// Sentinel value for unused optional slots. Matches C++ `SIZE_MAX`.
    pub const UNUSED: usize = usize::MAX;

    /// Width (in slots) of one MHA KV cache group: `kv_blocks`, `page_stride`,
    /// `cache_lengths`, `lookup_table`, `max_prompt_length`,
    /// `max_cache_length`, `dispatch_metadata`.
    pub const MHA_KV_GROUP_WIDTH: usize = 7;

    /// Width of one MLA KV cache group: the seven above plus
    /// `mla_num_partitions`. The value is NOT moved out of the record — it
    /// stays a field of it ([`DispatchMetadataSchema::mla`]) and the eighth
    /// slot is filled from that field. The duplicate exists because an MLA
    /// record is device-resident, so the kernel also needs the fan-out as a
    /// host `int64[1]` scalar.
    pub const MLA_KV_GROUP_WIDTH: usize = 8;

    /// Slots a scaled KV group's record adds: `kv_scales`,
    /// `scales_page_stride` and `scales_lookup_table`.
    pub const KV_SCALES_WIDTH: usize = 3;

    /// The `kv_cache_configs` index of `group`'s quantization-scales group,
    /// or `None` when its record carries no scales.
    #[must_use]
    pub fn scales_group(&self, group: usize) -> Option<usize> {
        self.kv_group_scales.get(group).copied().flatten()
    }

    /// How many of `groups` KV cache groups own a record: every one but a
    /// quantization-scales group, whose owner's record folds it
    /// ([`Self::kv_group_scales`]). One per-device record per owning group is
    /// what a graph declares, so this is the count a fused graph's KV tree has
    /// where `groups` is the count `kv_cache_configs` has.
    #[must_use]
    pub fn kv_record_groups(&self, groups: usize) -> usize {
        let owned: SmallVec<[usize; 4]> =
            (0..groups).filter_map(|g| self.scales_group(g)).collect();
        (0..groups).filter(|g| !owned.contains(g)).count()
    }

    /// Slots in `group`'s per-device record, scales and the split record
    /// included.
    #[must_use]
    pub fn group_width(&self, group: usize) -> usize {
        let scales = if self.scales_group(group).is_some() {
            Self::KV_SCALES_WIDTH
        } else {
            0
        };
        self.kv_group_width + scales + self.split_record_width()
    }

    /// The one slot the split record adds at the end of each group's record.
    fn split_record_width(&self) -> usize {
        usize::from(self.kv_mixed_step_split)
    }

    /// This map for an export whose paged leaves end with the split record:
    /// each group's record grows by one slot, and every slot past a group
    /// moves by one per group before it.
    #[must_use]
    pub fn with_kv_mixed_step_split(&self) -> Self {
        if self.kv_mixed_step_split {
            return self.clone();
        }
        let starts = self.kv_cache_group_start.clone();
        let shift = |slot: usize| {
            if slot == Self::UNUSED {
                slot
            } else {
                slot + starts.iter().filter(|&&start| start < slot).count()
            }
        };
        let mut out = self.clone();
        out.kv_mixed_step_split = true;
        for start in &mut out.kv_cache_group_start {
            *start = shift(*start);
        }
        for slot in [
            &mut out.tokens,
            &mut out.row_offsets,
            &mut out.return_n_logits,
            &mut out.data_parallel_splits,
            &mut out.host_row_offsets,
            &mut out.image_embeddings,
            &mut out.image_token_indices,
            &mut out.signal_buffer,
            &mut out.indexer_score_scratch,
            &mut out.batch_context_length,
            &mut out.token_positions,
        ] {
            *slot = shift(*slot);
        }
        out.state_pool = self
            .state_pool
            .map(|pool| pool.rebased(shift(pool.start())));
        out
    }

    #[must_use]
    pub fn has_slot(&self, slot: usize) -> bool {
        slot != Self::UNUSED
    }

    /// Non-KV input fields with `(name, slot, cardinality)`, where
    /// `cardinality` comes from [`Self::field_cardinality`]. A field's
    /// device-major width at `n_devices` is `cardinality.count(n_devices)`.
    /// Callers filter [`Self::UNUSED`] slots.
    /// The positioned single fields, mutably, in [`Self::optional_fields`]'
    /// order.
    fn field_slots_mut(&mut self) -> [&mut usize; 11] {
        [
            &mut self.data_parallel_splits,
            &mut self.host_row_offsets,
            &mut self.tokens,
            &mut self.row_offsets,
            &mut self.return_n_logits,
            &mut self.image_embeddings,
            &mut self.image_token_indices,
            &mut self.signal_buffer,
            &mut self.indexer_score_scratch,
            &mut self.batch_context_length,
            &mut self.token_positions,
        ]
    }

    fn optional_fields(&self) -> [(&'static str, usize, Cardinality); 11] {
        let c = &self.field_cardinality;
        [
            (
                "data_parallel_splits",
                self.data_parallel_splits,
                Cardinality::Single,
            ),
            (
                "host_row_offsets",
                self.host_row_offsets,
                Cardinality::Single,
            ),
            ("tokens", self.tokens, c.tokens),
            ("row_offsets", self.row_offsets, c.row_offsets),
            ("return_n_logits", self.return_n_logits, c.return_n_logits),
            (
                "image_embeddings",
                self.image_embeddings,
                c.image_embeddings,
            ),
            (
                "image_token_indices",
                self.image_token_indices,
                c.image_token_indices,
            ),
            ("signal_buffer", self.signal_buffer, c.signal_buffer),
            (
                "indexer_score_scratch",
                self.indexer_score_scratch,
                c.indexer_score_scratch,
            ),
            (
                "batch_context_length",
                self.batch_context_length,
                c.batch_context_length,
            ),
            ("token_positions", self.token_positions, Cardinality::Single),
        ]
    }

    /// One past the highest slot index claimed by fields and KV groups (the
    /// extra-input tail base), sizing each field to its
    /// `cardinality.count(n_devices)` device-major span and each KV cache
    /// group to its `n_devices * group_width(g)` span. Returns `None` only if
    /// no slot is claimed at all (fully-defaulted map).
    #[must_use]
    fn base_slots_end(&self, n_devices: usize) -> Option<usize> {
        let field_end = self
            .optional_fields()
            .into_iter()
            .filter(|&(name, s, _)| {
                s != Self::UNUSED && !(self.trailing_signal_buffer && name == "signal_buffer")
            })
            .map(|(_, s, card)| s + card.count(n_devices))
            .max();
        let group_end = self
            .kv_cache_group_start
            .iter()
            .enumerate()
            .map(|(g, &s)| s + n_devices * self.group_width(g))
            .max();
        // The pool run carries its own device count (see `StatePoolSlots`),
        // set when `device_major` expanded the template.
        let pool_end = self.state_pool.map(|p| p.end());
        [field_end, group_end, pool_end].into_iter().flatten().max()
    }

    /// One past the highest slot index claimed by anything in the map,
    /// including the extra-input tail. Returns `None` only if no slot is
    /// claimed at all (fully-defaulted map). At `n_devices == 1` with no
    /// extras this equals the pre-multi-device bound, so a top-level field
    /// past the KV groups still bounds the map correctly and the executor's
    /// `wire_slot` cannot write past the end.
    #[must_use]
    pub fn total_slots(&self, n_devices: usize) -> Option<usize> {
        let base = self.base_slots_end(n_devices)?;
        let extras: usize = self
            .extra_inputs
            .iter()
            .map(|e| e.kind.width(n_devices))
            .sum();
        let trailing_signals = if self.trailing_signal_buffer && self.has_slot(self.signal_buffer) {
            self.field_cardinality.signal_buffer.count(n_devices)
        } else {
            0
        };
        Some(base + extras + trailing_signals)
    }

    /// Base slot of extra-input entry `index` (declaration order): the tail
    /// starts one past every field/KV-group slot and packs each entry's
    /// `kind.width(n_devices)` span contiguously.
    ///
    /// # Panics
    /// If `index` is out of bounds or the map claims no field/KV slots at all
    /// (a map with only extras is structurally invalid — `validate` requires
    /// KV groups first).
    #[must_use]
    pub fn extra_input_slot(&self, index: usize, n_devices: usize) -> usize {
        assert!(
            index < self.extra_inputs.len(),
            "extra input index out of bounds"
        );
        let base = self
            .base_slots_end(n_devices)
            .expect("extra inputs require a non-empty base map");
        base + self.extra_inputs[..index]
            .iter()
            .map(|e| e.kind.width(n_devices))
            .sum::<usize>()
    }

    /// The declared extra-input entry of `kind`, as `(index, spec)`, or
    /// `None` when the model does not declare it. At most one entry per kind
    /// exists ([`Self::validate`]).
    #[must_use]
    pub fn extra_input_of_kind(&self, kind: ExtraInputKind) -> Option<(usize, &ExtraInputSpec)> {
        self.extra_inputs
            .iter()
            .enumerate()
            .find(|(_, e)| e.kind == kind)
    }

    /// Resolve a host DP input in either the prefix or the extra-input tail.
    #[must_use]
    pub fn dp_input_slot(&self, kind: ExtraInputKind, n_devices: usize) -> Option<usize> {
        let prefix = match kind {
            ExtraInputKind::DataParallelSplits => self.data_parallel_splits,
            ExtraInputKind::HostRowOffsets => self.host_row_offsets,
            _ => Self::UNUSED,
        };
        if prefix == Self::UNUSED {
            self.extra_input_of_kind(kind)
                .map(|(index, _)| self.extra_input_slot(index, n_devices))
        } else {
            Some(prefix)
        }
    }

    /// Verify the map is structurally usable: required fields are
    /// assigned, at least one KV cache group is registered, no two
    /// assigned (non-`UNUSED`) fields claim the same slot, and each
    /// KV group's 5-slot region is disjoint from every other group
    /// and from every assigned top-level field.
    ///
    /// Callers that build an `InputSlotMap` by hand (registry entries,
    /// test fixtures) should call this once at construction so a
    /// duplicate-slot bug surfaces with a typed error instead of a
    /// silent wire-slot collision at runtime.
    ///
    /// # Errors
    /// See [`InputSlotValidationError`] for the exhaustive list.
    pub fn validate(&self) -> Result<(), InputSlotValidationError> {
        // Required fields — executor wires these unconditionally each
        // step, so an `UNUSED` here is a structural error.
        for (name, slot) in [
            ("tokens", self.tokens),
            ("row_offsets", self.row_offsets),
            ("return_n_logits", self.return_n_logits),
        ] {
            if slot == Self::UNUSED {
                return Err(InputSlotValidationError::MissingRequiredField { name });
            }
        }

        if self.kv_cache_group_start.is_empty() {
            return Err(InputSlotValidationError::NoKvCacheGroups);
        }
        if !self.kv_group_scales.is_empty()
            && self.kv_group_scales.len() != self.kv_cache_group_start.len()
        {
            return Err(InputSlotValidationError::KvGroupScalesLength {
                declared: self.kv_group_scales.len(),
                groups: self.kv_cache_group_start.len(),
            });
        }

        // At most one extra-input entry per kind: `PersistentInputMap` owns
        // one buffer family per kind, so a duplicate would leave slots wired
        // to buffers the update path never refreshes. A pipeline stage takes
        // one `PipelineStageValue` per tensor its cut carries, which the stage
        // executor wires itself on every forward.
        for (i, entry) in self.extra_inputs.iter().enumerate() {
            if entry.kind != ExtraInputKind::PipelineStageValue
                && self.extra_inputs[i + 1..]
                    .iter()
                    .any(|e| e.kind == entry.kind)
            {
                return Err(InputSlotValidationError::DuplicateExtraInputKind { kind: entry.kind });
            }
        }

        for (slot, kind) in [
            (
                self.data_parallel_splits,
                ExtraInputKind::DataParallelSplits,
            ),
            (self.host_row_offsets, ExtraInputKind::HostRowOffsets),
        ] {
            if slot != Self::UNUSED && self.extra_input_of_kind(kind).is_some() {
                return Err(InputSlotValidationError::DuplicateExtraInputKind { kind });
            }
        }

        // `row_offsets` and the two image fields read `field_cardinality`
        // when `PersistentInputMap` allocates/wires their slots, so any
        // cardinality is wired as declared; the other four fields have a
        // fixed wiring shape regardless of what's declared here (see
        // `InputSlotValidationError::UnsupportedCardinality`). Reject any
        // declaration the wiring can't actually produce, rather than let it
        // size a layout that silently misaligns with wiring.
        let c = &self.field_cardinality;
        for (field, declared, supported) in [
            ("tokens", c.tokens, Cardinality::Single),
            ("return_n_logits", c.return_n_logits, Cardinality::Single),
            ("signal_buffer", c.signal_buffer, Cardinality::PerDevice),
            (
                "indexer_score_scratch",
                c.indexer_score_scratch,
                Cardinality::PerDevice,
            ),
        ] {
            if declared != supported {
                return Err(InputSlotValidationError::UnsupportedCardinality { field, declared });
            }
        }

        // Top-level fields in declaration order, for deterministic
        // error messages.
        let fields = self.optional_fields().map(|(name, slot, _)| (name, slot));

        // Duplicate detection among assigned top-level fields.
        for (i, &(name_a, slot_a)) in fields.iter().enumerate() {
            if slot_a == Self::UNUSED {
                continue;
            }
            for &(name_b, slot_b) in &fields[i + 1..] {
                if slot_b != Self::UNUSED && slot_a == slot_b {
                    return Err(InputSlotValidationError::DuplicateAssignment {
                        first: (name_a, slot_a),
                        second: (name_b, slot_b),
                    });
                }
            }
        }

        // Each KV group claims a `group_width(g)`-slot region. Verify
        // regions don't overlap each other or any assigned top-level
        // field.
        for (g, &start) in self.kv_cache_group_start.iter().enumerate() {
            let end = start + self.group_width(g);
            for (h, &other) in self.kv_cache_group_start.iter().enumerate() {
                if g == h {
                    continue;
                }
                let other_end = other + self.group_width(h);
                if start < other_end && other < end {
                    return Err(InputSlotValidationError::KvGroupOverlap {
                        group_index: g,
                        group_start: start,
                        group_end: end,
                        conflicts_with: "another KV group",
                    });
                }
            }
            for &(name, slot) in &fields {
                if slot != Self::UNUSED && slot >= start && slot < end {
                    return Err(InputSlotValidationError::KvGroupOverlap {
                        group_index: g,
                        group_start: start,
                        group_end: end,
                        conflicts_with: name,
                    });
                }
            }
        }

        self.validate_state_pool(&fields)
    }

    /// The `state_pool` half of [`Self::validate`]: the run is the packed form
    /// the executor wires positionally, and it collides with nothing.
    fn validate_state_pool(
        &self,
        fields: &[(&'static str, usize)],
    ) -> Result<(), InputSlotValidationError> {
        let Some(pool) = self.state_pool else {
            return Ok(());
        };
        // A declared leaf carries its own layer count, so that run has none.
        let layerless =
            pool.num_layers == 0 && !matches!(pool.layout, StatePoolLayout::PooledLeaves { .. });
        if layerless || !pool.is_packed() {
            return Err(InputSlotValidationError::MalformedStatePool);
        }
        let (start, end) = (pool.start(), pool.end());
        for &(name, slot) in fields {
            if slot != Self::UNUSED && slot >= start && slot < end {
                return Err(InputSlotValidationError::StatePoolOverlap {
                    conflicts_with: name,
                });
            }
        }
        for (g, &group_start) in self.kv_cache_group_start.iter().enumerate() {
            if start < group_start + self.group_width(g) && group_start < end {
                return Err(InputSlotValidationError::StatePoolOverlap {
                    conflicts_with: "a KV cache group",
                });
            }
        }
        Ok(())
    }

    /// Full validation for a given device count: the structural checks of
    /// [`Self::validate`] plus a `[start, end)` overlap check that expands every
    /// per-device field to its `n_devices` device-major slots and every KV group
    /// to its `n_devices * group_width(g)` span — the layout the executor
    /// actually wires. The executor runs this once at init (it owns the `Config`
    /// device count); the registry's [`Self::validate`] cannot, since
    /// `ModelParams` does not carry the runtime device count.
    ///
    /// # Errors
    /// The [`Self::validate`] errors, plus
    /// [`InputSlotValidationError::PerDeviceRangeOverlap`] when two expanded
    /// regions collide.
    pub fn validate_device_major(&self, n_devices: usize) -> Result<(), InputSlotValidationError> {
        self.validate()?;

        // Occupied regions `[start, end)`: each field spans
        // `cardinality.count(n_devices)` slots, KV groups `n_devices *
        // group_width(g)`. Pairwise-disjoint check.
        let mut ranges: SmallVec<[(&'static str, usize, usize); 8]> = SmallVec::new();
        for (name, s, card) in self.optional_fields() {
            if s != Self::UNUSED {
                ranges.push((name, s, s + card.count(n_devices)));
            }
        }
        for (g, &start) in self.kv_cache_group_start.iter().enumerate() {
            ranges.push((
                "kv_cache_group",
                start,
                start + n_devices * self.group_width(g),
            ));
        }
        if let Some(pool) = self.state_pool {
            ranges.push(("state_pool", pool.start(), pool.end()));
        }
        for (i, entry) in self.extra_inputs.iter().enumerate() {
            let start = self.extra_input_slot(i, n_devices);
            ranges.push((entry.name, start, start + entry.kind.width(n_devices)));
        }

        for i in 0..ranges.len() {
            let (name_a, start_a, end_a) = ranges[i];
            for &(name_b, start_b, end_b) in &ranges[i + 1..] {
                if start_a < end_b && start_b < end_a {
                    return Err(InputSlotValidationError::PerDeviceRangeOverlap {
                        first: name_a,
                        second: name_b,
                        n_devices,
                    });
                }
            }
        }

        Ok(())
    }

    /// A compact single-device template: declared fields, each one slot (KV
    /// groups `group_width(g)`), pack contiguously from slot 0 in slot order —
    /// no gaps, no nonzero base. Tensor-parallel expansion requires this form.
    #[must_use]
    fn is_compact(&self) -> bool {
        let mut items: SmallVec<[(usize, usize); 8]> = SmallVec::new();
        for (_, slot, _) in self.optional_fields() {
            if slot != Self::UNUSED {
                items.push((slot, 1));
            }
        }
        for (g, &slot) in self.kv_cache_group_start.iter().enumerate() {
            items.push((slot, self.group_width(g)));
        }
        if let Some(pool) = self.state_pool {
            items.push((pool.start(), pool.width()));
        }
        items.sort_by_key(|&(slot, _)| slot);
        let mut base = 0usize;
        for (slot, width) in items {
            if slot != base {
                return false;
            }
            base += width;
        }
        true
    }

    /// Expand this logical template into the device-major layout the TP graph
    /// consumes.
    ///
    /// `n_devices <= 1` is the identity: the template is returned UNCHANGED, so
    /// single-device deployments (including valid hand-built maps with gaps or a
    /// nonzero base) keep their exact layout. For `n_devices > 1` the template
    /// MUST be compact ([`Self::is_compact`]) — TP has no verified ABI for a
    /// custom-shaped map — and is re-based in ascending logical-slot order, each
    /// field given a block sized by its [`Cardinality`] (`Single` 1,
    /// `PerDevice` `n_devices`), KV groups `n_devices * group_width(g)`.
    ///
    /// # Errors
    /// [`InputSlotValidationError::NonCompactTemplate`] if `n_devices > 1` and
    /// the template is not compact.
    #[allow(clippy::too_many_lines)]
    pub fn device_major(&self, n_devices: usize) -> Result<Self, InputSlotValidationError> {
        enum Field {
            Tokens,
            RowOffsets,
            ReturnNLogits,
            DataParallelSplits,
            HostRowOffsets,
            ImageEmbeddings,
            ImageTokenIndices,
            SignalBuffer,
            IndexerScoreScratch,
            BatchContextLength,
            TokenPositions,
            KvGroup(usize),
            StatePool,
        }

        let c = &self.field_cardinality;
        // Identity at a single (or degenerate zero) device: return unchanged so
        // custom single-device maps are never silently rewired.
        if n_devices <= 1 {
            return Ok(self.clone());
        }
        // TP requires the compact single-device form.
        if !self.is_compact() {
            return Err(InputSlotValidationError::NonCompactTemplate);
        }

        // Per-field width is model-declared via `field_cardinality`. KV groups
        // are always per-device.
        let mut items: Vec<(usize, usize, Field)> = Vec::new();
        for (slot, w, field) in [
            (self.data_parallel_splits, 1, Field::DataParallelSplits),
            (self.host_row_offsets, 1, Field::HostRowOffsets),
            (self.tokens, c.tokens.count(n_devices), Field::Tokens),
            (
                self.row_offsets,
                c.row_offsets.count(n_devices),
                Field::RowOffsets,
            ),
            (
                self.return_n_logits,
                c.return_n_logits.count(n_devices),
                Field::ReturnNLogits,
            ),
            (
                self.image_embeddings,
                c.image_embeddings.count(n_devices),
                Field::ImageEmbeddings,
            ),
            (
                self.image_token_indices,
                c.image_token_indices.count(n_devices),
                Field::ImageTokenIndices,
            ),
            (
                self.signal_buffer,
                c.signal_buffer.count(n_devices),
                Field::SignalBuffer,
            ),
            (
                self.indexer_score_scratch,
                c.indexer_score_scratch.count(n_devices),
                Field::IndexerScoreScratch,
            ),
            (
                self.batch_context_length,
                c.batch_context_length.count(n_devices),
                Field::BatchContextLength,
            ),
            (self.token_positions, 1, Field::TokenPositions),
        ] {
            if slot != Self::UNUSED {
                items.push((slot, w, field));
            }
        }
        for (g, &slot) in self.kv_cache_group_start.iter().enumerate() {
            items.push((slot, n_devices * self.group_width(g), Field::KvGroup(g)));
        }
        // The recurrent pools follow the KDA head split, so the whole run —
        // slot_idx included — widens by `n_devices`.
        if let Some(pool) = self.state_pool {
            items.push((
                pool.start(),
                pool.at_devices(n_devices).width(),
                Field::StatePool,
            ));
        }
        items.sort_by_key(|&(slot, _, _)| slot);

        let mut out = Self {
            kv_cache_group_start: SmallVec::from_elem(
                Self::UNUSED,
                self.kv_cache_group_start.len(),
            ),
            // Cardinality, the base record width and the extra-input
            // tail are model properties; carry all three onto the expanded
            // map. Extras are positionless (always laid out past
            // `base_slots_end`), so re-basing the fields re-bases the tail
            // automatically.
            field_cardinality: self.field_cardinality,
            kv_group_width: self.kv_group_width,
            kv_group_scales: self.kv_group_scales.clone(),
            kv_mixed_step_split: self.kv_mixed_step_split,
            extra_inputs: self.extra_inputs.clone(),
            ..Self::default()
        };
        let mut base = 0usize;
        for (_, width, field) in items {
            match field {
                Field::Tokens => out.tokens = base,
                Field::RowOffsets => out.row_offsets = base,
                Field::ReturnNLogits => out.return_n_logits = base,
                Field::DataParallelSplits => out.data_parallel_splits = base,
                Field::HostRowOffsets => out.host_row_offsets = base,
                Field::ImageEmbeddings => out.image_embeddings = base,
                Field::ImageTokenIndices => out.image_token_indices = base,
                Field::SignalBuffer => out.signal_buffer = base,
                Field::IndexerScoreScratch => out.indexer_score_scratch = base,
                Field::BatchContextLength => out.batch_context_length = base,
                Field::TokenPositions => out.token_positions = base,
                Field::KvGroup(g) => out.kv_cache_group_start[g] = base,
                Field::StatePool => {
                    let pool = self
                        .state_pool
                        .expect("StatePool field implies a declared pool")
                        .at_devices(n_devices);
                    out.state_pool = Some(pool.rebased(base));
                }
            }
            base += width;
        }
        Ok(out)
    }

    /// Expand this logical (V2) template into the input layout a `ModuleV3`
    /// MEF declares at `n_devices` devices.
    ///
    /// `ModuleV3` differs from the graph API in three ways, all visible in the
    /// input map a real Gemma-4 `ModuleV3` export declares (verified against
    /// Gemma 4 31B exports at TP1/TP2):
    /// 1. No signal buffer among the declared inputs. Under TP the graph
    ///    still needs one per device, but appends them AFTER every declared
    ///    input (`stage()` in `max/python/max/tensor/compilation.py`),
    ///    so they are wired at the tail, not in the field run.
    /// 2. The image inputs are single, not per-device: the vision embeddings
    ///    land once at the base slot, like `tokens`.
    /// 3. Everything after the V2 signal slot shifts down one.
    ///
    /// The recipe: re-base the compact V2 template without its signal slot
    /// (ascending slot order from 0 — a pure down-shift, since the template
    /// is compact), rewrite the image cardinalities to [`Cardinality::Single`],
    /// expand THAT with [`Self::device_major`] (identity at `n_devices <= 1`),
    /// and only when `n_devices > 1` point `signal_buffer` at the tail base of
    /// the signal-less expanded map. The signal field stays
    /// [`Cardinality::PerDevice`], so the assignment grows the map's own
    /// `total_slots` to cover `[signal, signal + n_devices)` and the existing
    /// per-device wiring lands there unchanged. At `n_devices == 1` the graph
    /// declares no signal input at all, so the slot stays `UNUSED`.
    ///
    /// Unlike [`Self::device_major`], the compact-template requirement holds
    /// at every device count: `ModuleV3` serving is new, there is no verified
    /// ABI for a custom-shaped single-device V3 map to stay identical to.
    ///
    /// # Errors
    /// [`InputSlotValidationError::NonCompactTemplate`] if the V2 template is
    /// not compact, at any device count.
    #[allow(clippy::too_many_lines)]
    pub fn module_v3(&self, n_devices: usize) -> Result<Self, InputSlotValidationError> {
        // The field set of `device_major` minus the signal buffer, which the
        // V3 layout drops from the declared run.
        enum Field {
            Tokens,
            RowOffsets,
            ReturnNLogits,
            DataParallelSplits,
            HostRowOffsets,
            ImageEmbeddings,
            ImageTokenIndices,
            IndexerScoreScratch,
            TokenPositions,
            KvGroup(usize),
            StatePool,
        }

        // Compact is required even at a single device: the V3 layout is
        // computed by re-packing this template, so a hand-built map with gaps
        // would be silently normalized rather than served as declared.
        if !self.is_compact() {
            return Err(InputSlotValidationError::NonCompactTemplate);
        }

        let mut items: Vec<(usize, usize, Field)> = Vec::new();
        for (slot, field) in [
            (self.data_parallel_splits, Field::DataParallelSplits),
            (self.host_row_offsets, Field::HostRowOffsets),
            (self.tokens, Field::Tokens),
            (self.row_offsets, Field::RowOffsets),
            (self.return_n_logits, Field::ReturnNLogits),
            (self.image_embeddings, Field::ImageEmbeddings),
            (self.image_token_indices, Field::ImageTokenIndices),
            (self.indexer_score_scratch, Field::IndexerScoreScratch),
            (self.token_positions, Field::TokenPositions),
        ] {
            if slot != Self::UNUSED {
                items.push((slot, 1, field));
            }
        }
        for (g, &slot) in self.kv_cache_group_start.iter().enumerate() {
            items.push((slot, self.group_width(g), Field::KvGroup(g)));
        }
        if let Some(pool) = self.state_pool {
            items.push((pool.start(), pool.width(), Field::StatePool));
        }
        items.sort_by_key(|&(slot, _, _)| slot);

        // The signal-less template. `kv_cache_group_start` is pre-sized to
        // the V2 group count (mirroring `device_major`'s output construction)
        // — the re-base loop below assigns each index, never appends, so a
        // short vec would panic rather than mis-place a group.
        let mut template = Self {
            signal_buffer: Self::UNUSED,
            // ModuleV3 declares the vision inputs once, like `tokens`.
            field_cardinality: FieldCardinality {
                image_embeddings: Cardinality::Single,
                image_token_indices: Cardinality::Single,
                ..self.field_cardinality
            },
            kv_cache_group_start: SmallVec::from_elem(
                Self::UNUSED,
                self.kv_cache_group_start.len(),
            ),
            ..self.clone()
        };
        let mut base = 0usize;
        for (_, width, field) in items {
            match field {
                Field::Tokens => template.tokens = base,
                Field::RowOffsets => template.row_offsets = base,
                Field::ReturnNLogits => template.return_n_logits = base,
                Field::DataParallelSplits => template.data_parallel_splits = base,
                Field::HostRowOffsets => template.host_row_offsets = base,
                Field::ImageEmbeddings => template.image_embeddings = base,
                Field::ImageTokenIndices => template.image_token_indices = base,
                Field::IndexerScoreScratch => template.indexer_score_scratch = base,
                Field::TokenPositions => template.token_positions = base,
                Field::KvGroup(g) => template.kv_cache_group_start[g] = base,
                Field::StatePool => {
                    let pool = self
                        .state_pool
                        .expect("StatePool field implies a declared pool");
                    template.state_pool = Some(pool.rebased(base));
                }
            }
            base += width;
        }

        // Device-major expansion of the signal-less template (identity at
        // `n_devices <= 1`); the image cardinality rewrite above makes the
        // shared image inputs one slot wide at every device count.
        let mut out = template.device_major(n_devices)?;

        // Under TP the ModuleV3 graph still consumes one signal buffer per
        // device, appended past every declared input. Pointing the per-device
        // field at the signal-less map's tail base (extras included) places
        // `[signal, signal + n_devices)` exactly there; the map's own
        // `total_slots` then grows to cover the run, so wiring and
        // `validate_device_major` see a layout with no overlap. At a single
        // device the graph declares no signal input at all, so the slot stays
        // `UNUSED` and `total_slots` reports the declared count exactly.
        if n_devices > 1 {
            out.trailing_signal_buffer = true;
            out.signal_buffer = out
                .total_slots(n_devices)
                .expect("module_v3 preserves a non-empty base map");
        }
        Ok(out)
    }

    /// Base slot of `group`'s `device`-th per-device record. Each KV group
    /// occupies `n_devices * group_width(group)` slots device-major: device
    /// `d`'s record starts at `start + d * group_width(group)`. `device == 0` is
    /// the single-device base, byte-identical to the pre-multi-device layout.
    #[must_use]
    fn kv_group_device_base(&self, group: usize, device: usize) -> usize {
        self.kv_cache_group_start[group] + device * self.group_width(group)
    }

    /// Slots a scaled group's record inserts before `dispatch_metadata`.
    fn scales_offset(&self, group: usize) -> usize {
        self.group_width(group) - self.kv_group_width - self.split_record_width()
    }

    /// `group`'s quantization-scale pages on `device`, sized and paged like
    /// its `kv_blocks`. `None` when the record carries no scales.
    #[must_use]
    pub fn kv_scales(&self, group: usize, device: usize) -> Option<usize> {
        self.scales_group(group)
            .map(|_| self.kv_group_device_base(group, device) + 6)
    }

    /// The scales' page-to-page distance, a CPU `int64[1]` like
    /// [`Self::page_stride`].
    #[must_use]
    pub fn scales_page_stride(&self, group: usize, device: usize) -> Option<usize> {
        self.scales_group(group)
            .map(|_| self.kv_group_device_base(group, device) + 7)
    }

    /// The scales' page table: the scales group is its own leaf with its own
    /// pages, so this slot reads that leaf's table rather than the values'
    /// ([`Self::lookup_table`]) — the two share a class only where the cache
    /// pools them together, and the stager keys tables by leaf.
    #[must_use]
    pub fn scales_lookup_table(&self, group: usize, device: usize) -> Option<usize> {
        self.scales_group(group)
            .map(|_| self.kv_group_device_base(group, device) + 8)
    }

    #[must_use]
    pub fn kv_blocks(&self, group: usize, device: usize) -> usize {
        self.kv_group_device_base(group, device)
    }

    #[must_use]
    pub fn cache_lengths(&self, group: usize, device: usize) -> usize {
        self.kv_group_device_base(group, device) + 1
    }

    #[must_use]
    pub fn lookup_table(&self, group: usize, device: usize) -> usize {
        self.kv_group_device_base(group, device) + 2
    }

    #[must_use]
    pub fn max_prompt_length(&self, group: usize, device: usize) -> usize {
        self.kv_group_device_base(group, device) + 3
    }

    #[must_use]
    pub fn max_cache_length(&self, group: usize, device: usize) -> usize {
        self.kv_group_device_base(group, device) + 4
    }

    /// Order confirmed against the compiled MEF's `gen_mef`-emitted
    /// `*.input-spec.json` sidecar: `page_stride` is FIFTH per KV group
    /// (offset 5), not second (MAX #99209 did not add it immediately after
    /// `kv_blocks` despite that reading naturally from the PR title).
    #[must_use]
    pub fn page_stride(&self, group: usize, device: usize) -> usize {
        self.kv_group_device_base(group, device) + 5
    }

    #[must_use]
    pub fn dispatch_metadata(&self, group: usize, device: usize) -> usize {
        self.kv_group_device_base(group, device) + 6 + self.scales_offset(group)
    }

    /// MLA decode's split-K fan-out, a CPU `int64[1]` past the shared seven.
    /// Only a group with an [`Self::MLA_KV_GROUP_WIDTH`] record declares it.
    #[must_use]
    pub fn mla_num_partitions(&self, group: usize, device: usize) -> Option<usize> {
        (self.kv_group_width >= Self::MLA_KV_GROUP_WIDTH)
            .then(|| self.kv_group_device_base(group, device) + 7 + self.scales_offset(group))
    }

    /// The group's `mixed_step_split` record, a CPU `uint32[7]` last in its
    /// record, or `None` when the export or the group has none.
    #[must_use]
    pub fn mixed_step_split(&self, group: usize, device: usize) -> Option<usize> {
        (self.kv_mixed_step_split && group < self.kv_cache_group_start.len())
            .then(|| self.kv_group_device_base(group, device) + self.group_width(group) - 1)
    }
}

impl Default for InputSlotMap {
    /// All fields default to [`Self::UNUSED`] and `kv_cache_group_start`
    /// is empty — i.e. a structurally empty map suitable only as the
    /// starting point of `..InputSlotMap::default()` builder-style
    /// construction in registry / test code. A fully-defaulted map
    /// fails [`Self::validate`] (no KV groups); callers must assign
    /// required slots before use.
    fn default() -> Self {
        Self {
            tokens: Self::UNUSED,
            row_offsets: Self::UNUSED,
            return_n_logits: Self::UNUSED,
            data_parallel_splits: Self::UNUSED,
            host_row_offsets: Self::UNUSED,
            image_embeddings: Self::UNUSED,
            image_token_indices: Self::UNUSED,
            signal_buffer: Self::UNUSED,
            indexer_score_scratch: Self::UNUSED,
            batch_context_length: Self::UNUSED,
            token_positions: Self::UNUSED,
            kv_cache_group_start: SmallVec::new(),
            kv_group_width: Self::MHA_KV_GROUP_WIDTH,
            kv_group_scales: SmallVec::new(),
            kv_mixed_step_split: false,
            trailing_signal_buffer: false,
            state_pool: None,
            field_cardinality: FieldCardinality::default(),
            extra_inputs: SmallVec::new(),
        }
    }
}

/// Weight transform beyond the loader's rename closure (selects the
/// `engine_safetensors::WeightLoader::adapt` rule). Every variant but
/// [`Self::Standard`] also applies on the host-origin path
/// ([`Self::adapts_host_origin`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum WeightAdaptation {
    /// Rename-only (the loader's `name_transform`); bytes/dtype/shape unchanged.
    #[default]
    Standard,
    /// Host-origin language-weight adaptation, bounded by `num_hidden_layers`.
    /// The model adapter defines renames and dropped tensors. Every adapted
    /// tensor borrows the mmap.
    MiniMaxM3 { num_hidden_layers: usize },
}

impl WeightAdaptation {
    /// Whether the host-origin (mmap-pointer) init path must materialize
    /// adapted bytes via `WeightLoader::adapt` instead of passing the
    /// checkpoint mmap verbatim.
    #[must_use]
    pub fn adapts_host_origin(&self) -> bool {
        matches!(self, Self::MiniMaxM3 { .. })
    }
}

/// Which in-engine vision-encoder family serves a model's tower. The families
/// are genuinely different graphs — Gemma 4 is fixed-layout pooled patches
/// (5 inputs), Qwen3.5 is a dynamic-resolution `NaViT` with bilinear
/// position-embedding interpolation (9 inputs), MiniMax-M3 is a varlen CLIP
/// tower with 3D `RoPE` (5 inputs, one output per export device) — so the
/// executor picks an encoder implementation by this field, never by probing
/// the MEF.
///
/// A family is an enum variant rather than registry data because every family
/// is selected by exhaustive matches on its submodel name, encoder, weight
/// binding and image pipeline; making it a field would need that refactor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionFamily {
    /// Gemma-4 pooled-patch tower (`gemma4_vision` submodel). The default:
    /// text-only models never read this field, and every pre-Qwen vision
    /// entry is Gemma-4-shaped.
    #[default]
    Gemma4,
    /// Qwen3.5 dynamic-resolution tower (`qwen3_5_vision` submodel).
    Qwen3_5,
    /// MiniMax-M3 tower (`minimax_m3_vision` submodel). Its weights load
    /// through their own adaptation (the f32 patch embedding narrows to
    /// bf16), and boot checks the checkpoint's `vision_config` against
    /// [`crate::minimax_m3_vision_config`]. Images only.
    MiniMaxM3,
}

impl VisionFamily {
    /// Whether images need M-RoPE positions
    /// ([`ExtraInputKind::DecoderPositionIds`]) to be laid out correctly.
    /// Serving such a family without the position input would silently
    /// mis-position every token after the first image.
    #[must_use]
    pub fn requires_mrope(self) -> bool {
        matches!(self, Self::Qwen3_5)
    }
}

/// Geometry for a graph's decode indexer score scratch
/// ([`ModelParams::indexer_score_scratch_shape`]). Both dimensions must be
/// positive when the graph declares the scratch input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerScratchGeometry {
    /// Index-Q heads across all devices.
    pub index_heads: usize,
    /// Tokens per scored block.
    pub block_size: usize,
}

impl IndexerScratchGeometry {
    /// Matches the graph's head partitioning or integral head replication.
    #[must_use]
    pub fn heads_per_device(self, attention_tp: usize) -> Option<usize> {
        if self.index_heads == 0 || attention_tp == 0 {
            return None;
        }
        if self.index_heads.is_multiple_of(attention_tp) {
            Some(self.index_heads / attention_tp)
        } else if attention_tp.is_multiple_of(self.index_heads) {
            Some(1)
        } else {
            None
        }
    }
}

/// Verified execution modes and device counts for the vision input ABI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionDevicePolicy {
    /// Whether vision can run with EP without speculative decoding.
    pub ep_base: bool,
    /// Speculative algorithms supported with EP vision.
    pub ep_spec: &'static [SpecAlgorithm],
    /// Verified vision device counts; empty inherits text admission.
    pub verified_counts: &'static [usize],
}

/// Architecture-level parameters for a specific model.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent model capabilities, not a state
pub struct ModelParams {
    pub name: String,
    /// Attention replicas the compiled runtime contract splits rows across;
    /// zero reads as one.
    pub data_parallel: usize,
    pub kv_cache_configs: SmallVec<[KVCacheConfig; 2]>,
    pub page_size: usize,
    pub vocab_size: usize,
    /// How many leading logit entries are real token ids, when that is fewer
    /// than [`vocab_size`](Self::vocab_size). `lm_head` is often padded past
    /// the tokenizer's id range for tile alignment, and a checkpoint need not
    /// train those rows to `-inf` (Qwen3.8-27B ships 243 live padding rows) —
    /// so every token-picking path must stay below this bound. `None` means
    /// the tokenizer covers the full logit width. Read through
    /// [`sampleable_vocab`](Self::sampleable_vocab).
    pub sampleable_vocab_size: Option<usize>,
    /// Hidden size — used for image-embedding placeholder shape. 0 if N/A.
    pub hidden_size: usize,
    pub eos_token_ids: SmallVec<[i64; 4]>,
    /// Ordered list of safetensors weight name prefixes to strip before passing
    /// to the MEF. The first matching prefix wins; if none match the name is
    /// kept as-is. e.g. `["model."]` for `LLaMA`,
    /// `["model.language_model.", "model.vision_tower.", "model."]` for Gemma 4.
    pub weight_name_prefixes: SmallVec<[String; 4]>,
    /// Substring replacements applied (in order) after prefix stripping.
    /// Each entry is `(from, to)`; use this for structural renames that are
    /// not a simple prefix, e.g. `(".linear.", ".")` for Gemma 4 vision weights.
    pub weight_name_replacements: SmallVec<[(String, String); 4]>,
    pub input_slots: InputSlotMap,
    /// Host-origin weight transform; see [`WeightAdaptation`].
    pub weight_adaptation: WeightAdaptation,
    /// Recurrent-state pool geometry for a hybrid model, or `None` for a
    /// purely attention-based one. Sized independently of the KV budget: a
    /// slot costs the same at one token and at max context.
    pub state_pool: Option<StatePoolConfig>,
    /// Coupled recurrent leaves declared one by one, for a hybrid whose
    /// recurrence is not [`Self::state_pool`]'s conv and state pair. Empty
    /// for every other model; a model declares one form or the other.
    pub recurrent_leaves: Vec<RecurrentLeafConfig>,
    /// Vision-encoder family for the model's tower. Only read on a
    /// vision-serving engine (`Config::vision_mef_path` set); ignored — and
    /// left at the default — for text-only entries.
    pub vision_family: VisionFamily,
    /// Image tokens and preprocessing profile from the registry, or None for
    /// text-only serving.
    pub vision: Option<crate::model_registry::VisionDescriptor>,
    /// Vision execution modes and device counts admitted at startup.
    pub vision_device_policy: VisionDevicePolicy,
    /// Whether the language graph supports tensor-parallel serving.
    pub tp_servable: bool,
    /// Whether the language graph supports expert-parallel serving.
    pub ep_servable: bool,
    /// Whether this model's legacy MLA decode path is qualified for capture.
    /// Schema compatibility alone does not qualify its execution topology.
    pub mla_decode_capture_supported: bool,
    /// Where the `mtp` drafter comes from.
    pub mtp_drafter: crate::model_registry::MtpDrafter,
    /// The algorithms whose mixed batches may verify drafts; see
    /// [`Config::mixed_verify_in_effect`].
    pub spec_mixed_verify: &'static [SpecAlgorithm],
    /// The indexer scratch geometry of a model whose graph declares
    /// [`InputSlotMap::indexer_score_scratch`]; `None` for every other.
    pub indexer_scratch_geometry: Option<IndexerScratchGeometry>,
    /// The model id clients see when this entry is served without
    /// `--served-model-name`; `None` serves under `--model-id`. Set on an
    /// entry whose registry id names a build of a checkpoint rather than the
    /// checkpoint itself.
    pub served_model_id: Option<&'static str>,
    /// Whether this entry's decode context parallel graph replicates the
    /// query on every rank (the `gen_mef` default) rather than gathering
    /// each rank's absorbed heads (`gen_mef --no-dcp-q-replicate`). The
    /// export records it in its weight-registry sidecar, which the boot
    /// checks against this.
    pub dcp_q_replicate: bool,
    /// Whether the served decode context parallel graph splits each prefill
    /// step's rows over the ranks of a DCP group (prefill context
    /// parallelism, opt-in with `gen_mef --prefill-context-parallel`) rather
    /// than running every row on every rank. Its prefill then runs the
    /// sparse MLA prefill op over each rank's whole-context scratch, which
    /// converts a packed NVFP4 latent to FP8 once per step, so the model
    /// keeps that conversion's reserve
    /// ([`KvQuant::Fp4`]'s `prefill_convert_top_k`). No registry entry sets
    /// it, so the legacy boot refuses an export whose weight-registry sidecar
    /// records the split.
    pub prefill_context_parallel: bool,
}

impl ModelParams {
    /// Whether the model keeps recurrent state, in either declared form.
    #[must_use]
    pub fn has_recurrent_state(&self) -> bool {
        self.state_pool.is_some() || !self.recurrent_leaves.is_empty()
    }

    /// Binds every KV group whose record carries a decode view to the record
    /// without it, for a base MEF with no input-spec sidecar, which is
    /// treated as predating the decode view.
    pub fn bind_pre_decode_view_dispatch(&mut self) {
        for kv in &mut self.kv_cache_configs {
            if let Some(start) = kv.dispatch_metadata.decode_view_start() {
                kv.dispatch_metadata = kv
                    .dispatch_metadata
                    .with_declared_len(start)
                    .expect("a record's decode view start is a declarable width");
            }
        }
    }

    /// The decode context parallel degree its KV groups shard by: 1 unless a
    /// group splits its positions across ranks ([`Dcp::size`]).
    #[must_use]
    pub fn dcp_size(&self) -> usize {
        self.kv_cache_configs
            .iter()
            .map(|kv| kv.dcp().size())
            .max()
            .unwrap_or(1)
    }

    /// The decode context parallel interleave its sharded KV groups use
    /// ([`Dcp::interleave`]): 1 unless a group gives each rank
    /// runs of more than one position.
    #[must_use]
    pub fn dcp_interleave(&self) -> usize {
        self.kv_cache_configs
            .iter()
            .map(|kv| kv.dcp().interleave())
            .max()
            .unwrap_or(1)
    }

    /// Whether no KV group's pages enter the prefix cache, so a hit could only
    /// skip prefill of pages no group holds.
    #[must_use]
    pub fn caches_no_kv_page(&self) -> bool {
        !self.kv_cache_configs.is_empty()
            && (self.kv_cache_configs.iter()).all(|kv| match kv.storage {
                KvStorage::Full { caching, .. } | KvStorage::Window { caching, .. } => {
                    caching != PageCaching::Shared
                }
                // A ring holds no prefix page, yet never makes a model refuse
                // prefix caching.
                KvStorage::Ring { .. } => false,
            })
    }

    /// The registry's input-slot template laid out for `n_devices`, the way
    /// this entry's graph declares it: [`InputSlotMap::device_major`], plus,
    /// for an entry in
    /// [`crate::model_registry::SIGNAL_BUFFERS_AFTER_INPUTS`], the signal run
    /// placed at the expanded map's tail.
    ///
    /// Such a graph declares no signal buffer on one device and, under TP,
    /// appends one per device after every declared input, extra inputs
    /// included, so its template leaves `signal_buffer` unused. The expanded
    /// map marks the run as trailing ([`InputSlotMap::trailing_signal_buffer`])
    /// so the extras keep their place ahead of it.
    ///
    /// # Errors
    /// See [`InputSlotMap::device_major`].
    pub fn expanded_input_slots(
        &self,
        n_devices: usize,
    ) -> Result<InputSlotMap, InputSlotValidationError> {
        Self::expanded_template(&self.input_slots, &self.name, n_devices)
    }

    /// The input slot map a MEF exported for this entry consumes: the
    /// registry template, widened by the sidecar's KV split record, laid
    /// out for the module API that built the MEF.
    ///
    /// # Errors
    /// The template or its layout for `n_devices` is invalid.
    pub fn consumed_input_slots(
        &self,
        sidecar: Option<&serde_json::Value>,
        module_api: ModuleApi,
        n_devices: usize,
    ) -> Result<InputSlotMap, InputSlotValidationError> {
        let template = match sidecar {
            Some(sidecar) => {
                crate::mixed_step_split::slot_map_for_sidecar(&self.input_slots, sidecar)
            }
            None => self.input_slots.clone(),
        };
        // Validate before rebasing: the layouts below re-base fields in slot
        // order and would hide a duplicate or overlap.
        template.validate()?;
        let laid_out = if module_api == ModuleApi::V3
            && !crate::model_registry::signal_buffers_after_inputs(&self.name)
        {
            template.module_v3(n_devices)?
        } else {
            // A graph-API MEF, and a signal-list entry's ModuleV3 MEF whose
            // template already holds the V3 order, take the expanded layout.
            Self::expanded_template(&template, &self.name, n_devices)?
        };
        laid_out.validate_device_major(n_devices)?;
        Ok(laid_out)
    }

    /// `template` laid out for `n_devices`: an empty template (a plan-bound
    /// entry) stays empty; otherwise the device-major layout, with the
    /// trailing signal run a [`crate::model_registry::SIGNAL_BUFFERS_AFTER_INPUTS`]
    /// entry places after the declared inputs.
    fn expanded_template(
        template: &InputSlotMap,
        name: &str,
        n_devices: usize,
    ) -> Result<InputSlotMap, InputSlotValidationError> {
        if template == &InputSlotMap::default() {
            return Ok(InputSlotMap::default());
        }
        let mut slots = template.device_major(n_devices)?;
        if n_devices > 1 && crate::model_registry::signal_buffers_after_inputs(name) {
            slots.signal_buffer = slots
                .total_slots(n_devices)
                .expect("a device-major map claims its KV groups");
            slots.trailing_signal_buffer = true;
        }
        Ok(slots)
    }

    /// Whether the decoder takes an input of `field`, by the registry slot
    /// map.
    ///
    /// # Panics
    /// On a field the slot map has no per-field form of.
    #[must_use]
    pub fn declares(&self, field: engine_batch::Field) -> bool {
        use engine_batch::Field as F;
        let slots = &self.input_slots;
        match field {
            F::PositionIds => slots
                .extra_input_of_kind(ExtraInputKind::DecoderPositionIds)
                .is_some(),
            F::AtomicCounters => slots
                .extra_input_of_kind(ExtraInputKind::EpAtomicCounters)
                .is_some(),
            F::SendBufPtrs | F::RecvBufPtrs | F::RecvCountPtrs => slots
                .extra_input_of_kind(ExtraInputKind::EpPointerTensors)
                .is_some(),
            F::EplbExpertLoad => slots
                .extra_input_of_kind(ExtraInputKind::EplbExpertLoad)
                .is_some(),
            F::Pool => slots.state_pool.is_some(),
            F::Signal => slots.has_slot(slots.signal_buffer),
            F::ImageEmbeddings => slots.has_slot(slots.image_embeddings),
            F::ImageTokenIndices => slots.has_slot(slots.image_token_indices),
            other => unreachable!("the slot map has no per-field question for {other}"),
        }
    }

    /// Attention replicas of the compiled runtime contract: [`Self::data_parallel`],
    /// at least one.
    #[must_use]
    pub fn data_parallel_degree(&self) -> usize {
        self.data_parallel.max(1)
    }

    /// Devices one attention replica shards its heads across: the device
    /// count over [`Self::data_parallel_degree`]. KV heads split by this, not
    /// by the device count.
    #[must_use]
    pub fn attention_tp_degree(&self, n_devices: usize) -> usize {
        (n_devices.max(1) / self.data_parallel_degree()).max(1)
    }

    /// Tokens of sliding-window state a prefix hit must recompute, or `None`
    /// when every windowed group shares its pages through the pool. The widest
    /// private window: a request resumes `min(window, hit)` tokens before the
    /// hit so those groups rebuild their private tail pages.
    ///
    /// The graph must suppress writes to shared leaves below the hit while
    /// the private window rebuilds.
    #[must_use]
    pub fn prefix_replay_window(&self) -> Option<usize> {
        self.kv_cache_configs
            .iter()
            .filter(|kv| kv.caching() == PageCaching::Private)
            .filter_map(KVCacheConfig::sliding_window)
            .max()
    }

    /// Returns the reason decode capture must fall back to eager decode:
    /// a dispatch-schema a captured graph cannot key on, or a model whose
    /// capture path this engine does not serve.
    #[must_use]
    pub fn decode_capture_blocker(&self) -> Option<&'static str> {
        if let Some(why) =
            capture_schema_blocker(&self.kv_cache_configs, self.mla_decode_capture_supported)
        {
            return Some(why);
        }
        None
    }

    /// Total number of transformer layers across all KV cache types.
    #[must_use]
    pub fn total_num_layers(&self) -> usize {
        self.kv_cache_configs.iter().map(|kv| kv.num_layers).sum()
    }

    /// Applies `--kv-cache-dtype` to every KV group except those that pin
    /// their own storage dtype ([`KVCacheConfig::dtype_pinned`]). The
    /// blanket rewrite used to cover an appended spec draft group too, which
    /// is correct for a target-shaped MTP draft cache ("matching the
    /// export") and silently wrong for a drafter that exports its own dtype,
    /// e.g. `DFlash2`'s bf16 cache under an fp8 target.
    pub fn apply_kv_cache_dtype_override(&mut self, dtype: Dtype) {
        for kv in &mut self.kv_cache_configs {
            if !kv.dtype_pinned {
                kv.dtype = dtype;
            }
        }
    }

    /// Applies a `--kv-cache-dtype` value: a dense storage dtype rewrites the
    /// unpinned groups ([`Self::apply_kv_cache_dtype_override`]), and
    /// `float4_e2m1fn` packs every group that declares an
    /// [`KvQuant::Fp4`] and gives each its scales group
    /// ([`Self::pack_kv_cache_fp4`]).
    ///
    /// # Errors
    /// An unknown format, or `float4_e2m1fn` on a model that packs nothing.
    pub fn apply_kv_cache_format(&mut self, name: &str) -> Result<(), String> {
        if name == FP4_KV_CACHE_FORMAT {
            return self.pack_kv_cache_fp4();
        }
        let dtype = Dtype::parse_kv_cache_format(name)
            .ok_or_else(|| format!("unknown KV cache format '{name}'"))?;
        self.apply_kv_cache_dtype_override(dtype);
        Ok(())
    }

    /// Stores every [`KvQuant::Fp4`] group as packed NVFP4, as MAX's
    /// `kv_cache_format float4_e2m1fn` does: `uint8` values holding two E2M1
    /// elements each (half the head width), apart from the trailing
    /// `fp8_tail` elements, which stay one FP8 byte each,
    /// with one `float8_e4m3fn` scale per block of the other elements in a
    /// companion group.
    ///
    /// A companion shares its values group's layers, heads, arity and
    /// allocation class, and has no record of its own. A record-bearing
    /// group's companion sits after the base model's groups (its records and
    /// the scales groups they already carry) and ahead of any appended draft
    /// group; the values group's record gains [`InputSlotMap::KV_SCALES_WIDTH`]
    /// slots, which shifts the later records. A packable draft group's
    /// companion follows the drafts, so a draft section copied from the base
    /// groups keeps their order. The packed groups pin their dtype, so a later
    /// blanket dtype override cannot unpack them. The record-bearing groups
    /// that do not pack, such as the dense GQA layers, are stored as
    /// `float8_e4m3fn`. Idempotent.
    ///
    /// # Errors
    /// No group is [`KvQuant::Fp4`], a scales group is, or
    /// a packable group's head width less its FP8 tail is not a multiple of
    /// the block.
    pub fn pack_kv_cache_fp4(&mut self) -> Result<(), String> {
        let records = self.input_slots.kv_cache_group_start.len();
        // A group's scales alone do not mean it is packed: GLM's FP8 indexer
        // carries FP32 scales. Packing leaves `KvQuant::Fp4` on the values
        // group and turns its dtype to `uint8`.
        if self
            .kv_cache_configs
            .iter()
            .any(KVCacheConfig::is_packed_fp4)
        {
            return Ok(());
        }
        let packable: Vec<(usize, usize, usize)> = (self.kv_cache_configs.iter().enumerate())
            .filter_map(|(g, kv)| match kv.quant {
                KvQuant::Fp4 {
                    block, fp8_tail, ..
                } => Some((g, block.get(), fp8_tail)),
                KvQuant::None | KvQuant::Scales => None,
            })
            .collect();
        if packable.is_empty() {
            return Err(format!(
                "'{}' declares no KV group MAX can store as {FP4_KV_CACHE_FORMAT}",
                self.name
            ));
        }
        let mut scales = self.input_slots.kv_group_scales.clone();
        scales.resize(records, None);
        // The groups before this are the records and the scales groups they
        // already carry; any after it are appended draft groups.
        let base_end = scales
            .iter()
            .flatten()
            .map(|&g| g + 1)
            .max()
            .unwrap_or(0)
            .max(records);
        if let Some((g, ..)) = packable.iter().find(|p| (records..base_end).contains(&p.0)) {
            return Err(format!(
                "KV group {g} of '{}' is packable but holds another group's scales",
                self.name
            ));
        }
        let mut base_companions = Vec::new();
        let mut draft_companions = Vec::new();
        for &(g, block, tail) in &packable {
            let kv = &mut self.kv_cache_configs[g];
            let packed_dim = kv.head_dim.saturating_sub(tail);
            if !packed_dim.is_multiple_of(block) || packed_dim / block == 0 {
                return Err(format!(
                    "KV group {g} of '{}': head width {} less its {}-element FP8 tail \
                     is not a multiple of the {block}-element scale block",
                    self.name, kv.head_dim, tail
                ));
            }
            let companion = KVCacheConfig {
                head_dim: packed_dim / block,
                dtype: Dtype::Float8E4M3fn,
                dtype_pinned: true,
                quant: KvQuant::Scales,
                ..kv.clone()
            };
            kv.head_dim = packed_dim / 2 + tail;
            kv.dtype = Dtype::Uint8;
            kv.dtype_pinned = true;
            if g < records {
                scales[g] = Some(base_end + base_companions.len());
                base_companions.push(companion);
            } else {
                draft_companions.push(companion);
            }
        }
        // MAX keeps FP8 for the groups it does not pack (the dense GQA layers
        // have no NVFP4 attention path). The drafter's groups lie past the
        // records and keep their own dtype unless they pack.
        for kv in self.kv_cache_configs.iter_mut().take(records) {
            if !matches!(kv.quant, KvQuant::Fp4 { .. }) && !kv.dtype_pinned {
                kv.dtype = Dtype::Float8E4M3fn;
            }
        }
        for (n, companion) in base_companions.into_iter().enumerate() {
            self.kv_cache_configs.insert(base_end + n, companion);
        }
        self.kv_cache_configs.extend(draft_companions);
        let slots = &mut self.input_slots;
        let widened: SmallVec<[usize; 4]> = slots
            .kv_cache_group_start
            .iter()
            .enumerate()
            .filter(|&(g, _)| {
                slots.kv_group_scales.get(g).copied().flatten().is_none() && scales[g].is_some()
            })
            .map(|(_, &start)| start)
            .collect();
        let shift_past = |slot: usize| {
            slot + InputSlotMap::KV_SCALES_WIDTH
                * widened.iter().filter(|&&start| start < slot).count()
        };
        for start in &mut slots.kv_cache_group_start {
            *start = shift_past(*start);
        }
        // A field declared after a widened record, such as a decoder's
        // context length, moves with it.
        for slot in slots.field_slots_mut() {
            if *slot != InputSlotMap::UNUSED {
                *slot = shift_past(*slot);
            }
        }
        slots.kv_group_scales = scales;
        Ok(())
    }

    /// Apply the state-pool storage override to both pools, or for a model of
    /// declared leaves to every floating leaf (an integer leaf, such as
    /// Flash-Next's PLE token context, holds ids).
    ///
    /// # Errors
    /// This model declares no state pool.
    pub fn apply_state_pool_dtype_override(&mut self, dtype: Dtype) -> Result<(), String> {
        if !self.recurrent_leaves.is_empty() {
            for leaf in &mut self.recurrent_leaves {
                if matches!(leaf.dtype, Dtype::Bfloat16 | Dtype::Float32) {
                    leaf.dtype = dtype;
                }
            }
            return Ok(());
        }
        let pool = self.state_pool.as_mut().ok_or_else(|| {
            format!(
                "--state-pool-dtype set but '{}' declares no recurrent state pool",
                self.name
            )
        })?;
        pool.dtype = dtype;
        Ok(())
    }

    /// Exclusive upper bound on token ids a sampler may emit: the declared
    /// [`sampleable_vocab_size`](Self::sampleable_vocab_size), or the full
    /// logit width when the model has no padding rows.
    #[must_use]
    pub fn sampleable_vocab(&self) -> usize {
        self.sampleable_vocab_size.unwrap_or(self.vocab_size)
    }

    /// Whether the served graph consumes the per-token M-RoPE position input
    /// ([`ExtraInputKind::DecoderPositionIds`]) in this configuration.
    ///
    /// The plan decides, or the slot map without one: the export declares the
    /// input when the graph takes it. The KV cache dtype is not consulted; rope is applied to K before the
    /// value is cast into the cache, so the cache's element type is downstream
    /// of position handling. The scheduler reads this same predicate to decide
    /// whether to fill [`ReadyBatch::decoder_position_ids`](crate::ReadyBatch).
    #[must_use]
    pub fn decoder_position_ids_active(&self) -> bool {
        self.declares(engine_batch::Field::PositionIds)
    }

    /// Whether the decoder takes one token input per device, which the
    /// overlap chain cannot feed: it replaces one slot by name.
    #[must_use]
    pub fn tokens_per_device(&self) -> bool {
        self.input_slots.field_cardinality.tokens != Cardinality::Single
    }

    /// Whether the graph takes the indexer score scratch input.
    #[must_use]
    pub fn declares_indexer_score_scratch(&self) -> bool {
        self.input_slots.indexer_score_scratch != InputSlotMap::UNUSED
    }

    /// Whether the model declares indexer scratch geometry.
    #[must_use]
    pub fn uses_indexer_scratch(&self) -> bool {
        self.indexer_scratch_geometry.is_some()
    }

    /// Whether decode capture pins the host cache bound (`max_cache_length`)
    /// to the context limit: the graph sizes allocations and launch grids from
    /// it, and a replay runs no host code to raise it. The indexer scratch
    /// models size their scratch from it.
    #[must_use]
    pub fn capture_pins_cache_bound(&self) -> bool {
        self.uses_indexer_scratch()
            || self
                .kv_cache_configs
                .iter()
                .any(|kv| kv.dispatch_metadata.partition_policy == PartitionPolicy::SelfSized)
    }

    /// Shape of one device's indexer score scratch,
    /// `[index_heads_per_device, max_batch_size, blocks]`, or `None` for a model
    /// without the [`InputSlotMap::indexer_score_scratch`] slot.
    ///
    /// Partitions index heads by the attention TP degree, excluding DP replicas,
    /// or replicates heads when TP is an integral multiple of the head count.
    /// [`Config::validate_for_model`] checks that contract, and
    /// `ceil((max_seq_len + 1) / block_size)` blocks. Allocation takes the
    /// compiled row count from the MEF because admission can cap the batch.
    /// Byte-size validation cannot detect a shape mismatch with equal size.
    ///
    /// # Panics
    /// If the slot is declared without [`Self::indexer_scratch_geometry`], which
    /// [`Config::validate_for_model`] refuses first.
    #[must_use]
    pub fn indexer_score_scratch_shape(
        &self,
        max_batch_size: usize,
        max_seq_len: usize,
        n_devices: usize,
    ) -> Option<[i64; 3]> {
        if !self.declares_indexer_score_scratch() {
            return None;
        }
        let geometry = self
            .indexer_scratch_geometry
            .expect("an indexer score scratch slot needs the model's indexer scratch geometry");
        let attention_tp = n_devices.max(1) / self.data_parallel_degree();
        let heads = geometry.heads_per_device(attention_tp)?;
        let blocks = (max_seq_len + 1).div_ceil(geometry.block_size);
        let dim = |v: usize| i64::try_from(v).expect("scratch dim fits in i64");
        Some([
            dim(heads),
            dim(max_batch_size.div_ceil(self.data_parallel_degree())),
            dim(blocks),
        ])
    }

    /// One page in *every* group at once, which is not what a sequence
    /// occupies.
    #[must_use]
    pub fn bytes_per_page(&self) -> usize {
        self.kv_cache_configs
            .iter()
            .map(|kv| kv.bytes_per_page(self.page_size))
            .sum()
    }

    /// [`Self::bytes_per_page`] with the head axis sharded across devices.
    #[must_use]
    pub fn bytes_per_page_on_device(&self, n_devices: usize) -> usize {
        self.kv_cache_configs
            .iter()
            .map(|kv| {
                kv.bytes_per_page_on_device(self.page_size, self.attention_tp_degree(n_devices))
            })
            .sum()
    }
}

/// Why boot must refuse a sampler that cannot carry `model`'s padding-row
/// bound, or `None` when it may proceed. A sampler MEF without the grammar
/// bitmask input samples over the raw logits, so `lm_head` padding rows stay
/// sampleable on the GPU; most models get a warning for that and the
/// scheduler's streamable-id check as a backstop, a `strict` one refuses.
#[must_use]
pub fn padding_bound_refusal(
    model: &ModelParams,
    strict: bool,
    bitmask_capable: bool,
) -> Option<String> {
    let padding = model.vocab_size - model.sampleable_vocab();
    (strict && !bitmask_capable && padding > 0).then(|| {
        format!(
            "'{}' requires a sampler MEF with the grammar bitmask input: without it \
             {padding} lm_head padding rows stay sampleable on the GPU (re-export \
             the sampler with gen_mef's default grammar support)",
            model.name,
        )
    })
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            name: String::new(),
            data_parallel: 1,
            kv_cache_configs: SmallVec::new(),
            page_size: 128,
            vocab_size: 128_256,
            sampleable_vocab_size: None,
            hidden_size: 0,
            eos_token_ids: SmallVec::from_slice(&[128_001, 128_008, 128_009]),
            weight_name_prefixes: SmallVec::new(),
            weight_name_replacements: SmallVec::new(),
            input_slots: InputSlotMap::default(),
            weight_adaptation: WeightAdaptation::default(),
            state_pool: None,
            recurrent_leaves: Vec::new(),
            vision_family: VisionFamily::default(),
            vision: None,
            vision_device_policy: VisionDevicePolicy::default(),
            tp_servable: false,
            ep_servable: false,
            mla_decode_capture_supported: false,
            mtp_drafter: crate::model_registry::MtpDrafter::default(),
            spec_mixed_verify: &[],
            served_model_id: None,
            dcp_q_replicate: false,
            prefill_context_parallel: false,
            indexer_scratch_geometry: None,
        }
    }
}

/// Speculative-decoding algorithm family: which draft/verify computation the
/// fused spec MEF encodes and which runtime adapter drives it.
///
/// This is an identity, not a capability flag. Which adapter runs used to be
/// inferred from `spec_state_rollback` — a flag that also means "the pool
/// rewinds" — so a model claiming rollback could only ever route to the MTP
/// adapter. The algorithm is stated three times and the statements are checked
/// against each other at startup: the registry declares what a model supports
/// ([`crate::model_registry::model_supports_spec_algorithm`]), the CLI selects
/// one, and the MEF sidecar declares what the artifact was exported for
/// ([`check_spec_mef_sidecar`]). A mismatch is a startup error, never a
/// warning. Deliberately NOT inferred from MEF input arity: arity cannot even
/// distinguish greedy from stochastic exports (see [`SpecAcceptanceMode`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecAlgorithm {
    /// Multi-token prediction: an in-checkpoint (or assistant) draft head
    /// extends the target autoregressively inside one fused graph. The only
    /// algorithm Mach has shipped; the default, so existing recipes are
    /// unchanged.
    #[default]
    Mtp,
    /// `DFlash2` block drafting: a parallel drafter proposes a whole block
    /// (one anchor + K draft tokens) per step from tapped target hidden
    /// states, with its own windowed KV cache. No registry entry declares it:
    /// Qwen3.8-27B's and Beam-1.0's drafters serve only from their pipeline
    /// artifacts.
    Dflash2,
    /// `DFlash` (v1) block drafting: a non-causal drafter proposes a block of
    /// its trained width from the target's tapped layer outputs, reading the
    /// context K/V every target forward writes into the drafter's own KV
    /// group. The verify width K is decoupled from the block (`K + 1 <=
    /// block`), so the block comes from the registry
    /// ([`crate::model_registry::spec_draft_block_size`]) rather than from K.
    /// The legacy spelling of M3.1's `DSpark` graph — the name its first
    /// exports and the parity scripts use, an alias the registry's
    /// `DrafterDescriptor::methods` declares rather than a second graph.
    Dflash,
    /// `DSpark` block drafting: the drafter samples from its anchor slot, so
    /// its block holds K proposals and verifies `K + 1` rows, and its fused
    /// graph runs a `DSpark` draft step rather than `DFlash`'s. Driven by
    /// `MiniMaxM3DsparkSpecStepExecutor` (M3.1) in `engine-rt`. M3.1's
    /// graph answers to this name — MAX's and production's — and to
    /// `dflash`, the name its first exports used (the registry's
    /// `DrafterDescriptor::methods` holds the pair).
    /// The MiniMax-M3.1 EP8/DP2 adapter drafts a seven-wide block.
    Dspark,

    /// `DSpine` block drafting: a parallel drafter proposes a whole block
    /// from the target's tapped hidden states through a codebook bridge,
    /// with its own checkpoint and windowed KV cache. Served only from its
    /// pipeline artifact; no registry entry declares it.
    Dspine,
}

impl SpecAlgorithm {
    /// The name the MEF sidecar's `speculative_method` records.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mtp => "mtp",
            Self::Dflash2 => "dflash2",
            Self::Dflash => "dflash",
            Self::Dspark => "dspark",
            Self::Dspine => "dspine",
        }
    }

    /// Inverse of [`Self::as_str`]. `None` for an unknown name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "mtp" => Some(Self::Mtp),
            "dflash2" => Some(Self::Dflash2),
            "dflash" => Some(Self::Dflash),
            "dspark" => Some(Self::Dspark),
            "dspine" => Some(Self::Dspine),
            _ => None,
        }
    }
}

/// Whether the registry pairs `(model, algorithm)` with a drafter served by
/// `backend`.
#[must_use]
pub fn runs_spec_backend(
    model: &ModelParams,
    algorithm: SpecAlgorithm,
    backend: crate::model_registry::SpecBackend,
) -> bool {
    crate::model_registry::spec_drafter(&model.name, algorithm)
        .is_some_and(|drafter| drafter.backend == backend)
}

/// Whether `model` captures its plain decode graph under expert parallelism
/// at one data-parallel replica: its registry entry sets
/// `ep_decode_capture_at_dp1` for an export whose EP arm makes no
/// cross-context call inside the captured region. It stays at one
/// data-parallel replica: the graph key carries each replica's rows, which a
/// split batch names. Under `--overlap` the gates keep refusing (or relaxing a
/// defaulted) capture unless the boot is spec-off and
/// [`captures_ep_decode_with_overlap`].
#[must_use]
pub fn captures_ep_decode_at_dp1(model: &ModelParams) -> bool {
    crate::model_registry::ep_decode_capture_at_dp1(&model.name)
        && model.data_parallel_degree() == 1
}

/// Whether `model`'s plain decode capture under expert parallelism at DP1 is
/// qualified with the overlap launch chain.
#[must_use]
pub fn captures_ep_decode_with_overlap(model: &ModelParams) -> bool {
    crate::model_registry::EP_DECODE_CAPTURE_OVERLAP_ENTRIES.contains(&model.name.as_str())
}

/// Whether `(model, algorithm)` is MiniMax-M3.1's `DSpark` pair, served by
/// `MiniMaxM3DsparkSpecStepExecutor` over the fused `dspark_minimax_m3_graph`.
#[must_use]
pub fn is_minimax_m3_dspark(model: &ModelParams, algorithm: SpecAlgorithm) -> bool {
    runs_spec_backend(
        model,
        algorithm,
        crate::model_registry::SpecBackend::MiniMaxM3Dspark,
    )
}

/// The EP layouts whose MEF replays under capture: the data-parallel ones.
fn ep_layout_captures(model: &ModelParams) -> bool {
    model.data_parallel_degree() > 1
}

/// The binaries' value for [`Config::ep_graph_capture_supported`]. The M3.1
/// `DSpark` entry captures only through its fused spec graph.
#[must_use]
pub fn ep_graph_capture_supported(model: &ModelParams, dspark_spec: bool) -> bool {
    ep_layout_captures(model)
        && (!is_minimax_m3_dspark(model, SpecAlgorithm::Dspark) || dspark_spec)
}

/// The `DSpark` pairs whose fused graph takes the EP tail.
fn dspark_serves_under_ep(model: &ModelParams, algorithm: SpecAlgorithm) -> bool {
    is_minimax_m3_dspark(model, algorithm)
}

impl std::fmt::Display for SpecAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Speculative-decoding configuration. Disabled by default so normal
/// decode is unchanged. Validates the Option B `spec_step` boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecDecodeConfig {
    /// Master switch. When false, the engine uses the normal decode path
    /// and every other field here is ignored.
    pub enabled: bool,
    /// Fixed draft length K (tokens proposed per step). K is compile-time
    /// fixed in the MAX spec graph; the host commits up to K+1 tokens. A
    /// step verifies K of them unless
    /// [`Config::num_speculative_tokens_per_batch_size`] narrows it.
    pub k: usize,
    /// Which speculative algorithm the fused MEF encodes and which adapter
    /// drives it. Validated against the model's registry declaration and the
    /// MEF sidecar at startup.
    pub algorithm: SpecAlgorithm,
    /// Path to the assistant/draft model for MAX-backed spec decode.
    /// Empty = not provided; startup rejects that unless the draft head ships
    /// in the target checkpoint (`validate_spec_compatibility`).
    /// Corresponds to `google/gemma-4-31B-it-assistant` for Gemma MTP.
    pub spec_model_path: String,
    /// Path to the fused speculative-decoding MEF. Empty is rejected at
    /// startup by `validate_spec_compatibility`.
    pub spec_mef_path: String,
    /// Whether the fused spec MEF was exported for the ring rollback, read
    /// from the MEF's `--input-spec` sidecar at startup
    /// ([`check_spec_mef_sidecar`] returns it) — not a CLI flag: the graph's
    /// state-tail layout is a property of the artifact, and the engine adapts
    /// to whichever export it was handed. `false` for the snapshot rollback
    /// (the default, and the only mode a sidecar-less MEF can be).
    pub ring_rollback: bool,
    /// `--num-speculative-tokens`'s candidate widths when the flag names
    /// more than one, ascending; `k` is the largest. `None` verifies `k`.
    pub adaptive_widths: Option<Vec<usize>>,
}

impl Default for SpecDecodeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            k: 2,
            algorithm: SpecAlgorithm::Mtp,
            spec_model_path: String::new(),
            spec_mef_path: String::new(),
            ring_rollback: false,
            adaptive_widths: None,
        }
    }
}

/// Device-feedback support declared by a speculative adapter before loading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecOverlapSupport {
    #[default]
    Unsupported,
    DeviceFeed,
}

/// Scheduling/runtime feature switches that affect speculative-decoding safety.
///
/// Kept in `engine-core` so embedders and binaries can validate a `Config`
/// without depending on the default scheduler's concrete config type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecCompatibilityOptions {
    /// The selected adapter's declaration; readiness is checked after loading.
    pub spec_overlap_support: SpecOverlapSupport,
    /// Reported for completeness but NOT a spec gate: the fused graph runs
    /// every chunk as a K = 0 context step.
    pub enable_chunked_prefill: bool,
    pub enable_in_flight_batching: bool,
}

/// Reason speculative decoding is not supported for the current engine setup.
// No `Eq`: `NonGreedySamplingUnsupported` carries an `f32`.
#[derive(Clone, Debug, PartialEq)]
pub enum SpecCompatibilityError {
    ZeroSpeculativeTokens,
    /// The selected `--spec-algorithm` is not among the algorithms the
    /// model's registry entry declares. The registry, the CLI selection, and
    /// the MEF sidecar are three statements of the same fact; the first two
    /// disagreeing is rejected before any artifact loads.
    AlgorithmUnsupported {
        model_name: String,
        algorithm: SpecAlgorithm,
    },
    /// `--spec-algorithm mtp` on a model whose registry entry declares no MTP
    /// drafter ([`MtpDrafter::None`](crate::model_registry::MtpDrafter::None)).
    MtpDrafterMissing {
        model_name: String,
    },
    MissingSpecModelPath,
    MissingSpecMefPath,
    UnsupportedKvGroupCount {
        model_name: String,
        expected: usize,
        got: usize,
    },
    InFlightBatchingEnabled,
    /// `--num-speculative-tokens-mixed-batch` outside `1..=k`.
    MixedWidthOutOfRange {
        mixed: usize,
        k: usize,
    },
    /// `--num-speculative-tokens-mixed-batch` below `k` on a registry boot,
    /// whose mixed verify steps verify `k` drafts.
    MixedWidthUnsupported {
        mixed: usize,
        k: usize,
        model_name: String,
    },
    /// A `--num-speculative-tokens-per-batch-size` width outside `1..=k`.
    VerifyWidthOutOfRange {
        width: usize,
        k: usize,
    },
    /// A `--num-speculative-tokens-per-batch-size` or list
    /// `--num-speculative-tokens` width below `k` for a drafter that does
    /// not declare `supports_narrow_verify`.
    VerifyWidthUnsupported {
        width: usize,
        k: usize,
        model_name: String,
    },
    /// `--enable-spec-decode-mixed-batches` on a model whose registry entry
    /// does not declare mixed verify for the selected algorithm. The flag
    /// names a capability the entry does not have, so the boot is refused
    /// rather than silently serving unmixed batches.
    MixedVerifyUnsupported {
        model_name: String,
    },
    /// Spec decode was enabled for a model whose base graph declares the
    /// PER-LAYER state-pool form, which the fused spec graph has not used
    /// since modular#98902. The spec step wires whole-pool buffers, and a
    /// per-layer run's buffers hold one layer each, so handing one over would
    /// feed layer 0 as if it were the whole pool.
    StatePoolLayoutUnsupported {
        model_name: String,
    },
    /// The engine default samples (`temperature != 0`) but the fused graph
    /// serves no sampled rows ([`SpecCapabilities::sampled_rows`]), so
    /// admission would refuse every request that kept the default.
    NonGreedySamplingUnsupported {
        temperature: f32,
    },
    /// The engine default sets a `min_p`, which no fused spec graph applies,
    /// so admission would refuse every sampled request that kept the default.
    MinPUnsupported {
        min_p: f32,
    },
    /// `--spec-algorithm dflash` requested overlap for a model whose `DFlash`
    /// adapter declares no device feed of accepted counts and drafts into the
    /// next step. No helper can change that.
    DflashOverlapUnsupported,
    /// `--spec-algorithm dflash` requested overlap with an adapter that can
    /// feed on the device, but the loaded adapter, helpers and flags do not
    /// complete that feed.
    DflashOverlapHelpersMissing,
    /// `--spec-algorithm dspark` requested overlap with a drafter whose
    /// adapter declares no device feed, so overlap would be asked for and
    /// silently not run.
    DsparkOverlapUnsupported,
    /// The selected `--spec-algorithm` resolves to a registry-advertised
    /// drafter whose runtime is not admitted yet. The registry entry
    /// advertises the export contract's geometry so the binaries and tests
    /// can see it; serving it needs the runtime, so the boot is refused
    /// rather than silently serving without speculation. Keyed on the
    /// backend, not on its name, so the next pending backend needs no new
    /// variant.
    SpecBackendRuntimePending {
        model_name: String,
        backend: crate::model_registry::SpecBackend,
    },
    /// A drafter whose block slots draft at fixed positions, anchor included,
    /// serves its trained block width alone: a K off that width drafts and
    /// verifies positions the drafter never saw.
    BlockWidthPinned {
        model_name: String,
        k: usize,
        block: usize,
    },
    /// `--adaptive-speculative-min-batch-size` with one K: the flag names
    /// the floor of a width list, and a single value has no list.
    AdaptiveFloorWithoutWidths {
        k: usize,
    },
    /// `--adaptive-speculative-min-batch-size 0`: no batch size is below the
    /// floor, which is what leaving the flag unset already means.
    AdaptiveFloorZero,
    /// `--num-speculative-tokens` names a list and
    /// `--num-speculative-tokens-per-batch-size` names a schedule: both
    /// choose the decode width.
    AdaptiveWidthWithSchedule,
    /// The width list is not strictly ascending from at least 1 or does not
    /// end at K, the width every step drafts.
    AdaptiveWidthsNotAscendingToK {
        k: usize,
    },
    /// A per-row verify export with no width below K: the per-row graph
    /// would run at full budget on every step, all cost and no narrowing.
    PerRowVerifyWithoutNarrowing,
    /// A per-row verify export whose adaptive floor sits above every
    /// reachable widest-replica row count: the width list narrows nothing,
    /// so the per-row graph would run at full budget on every step.
    PerRowVerifyFloorAboveReach {
        floor: usize,
        widest_replica_rows: usize,
    },
    /// A per-row verify export on a model that declares mixed verify: a
    /// mixed step runs at K while a prompt row keeps no verify slot, so
    /// the packed count falls short of the step's budget.
    PerRowVerifyWithMixedVerify {
        model_name: String,
    },
    /// A width list with device graph capture off: no replay is ever timed,
    /// so the choice has no cost to compare and never narrows.
    AdaptiveWidthWithoutCapture,
    /// `--adaptive-speculative-cost-context-length` outside
    /// `1..=--max-length`: no cache can hold a row at that length.
    AdaptiveCostLengthOutOfRange {
        length: usize,
        max_length: usize,
    },
    /// `--synthetic-acceptance-length` without `--spec`: there are no drafts
    /// to accept.
    SyntheticAcceptanceWithoutSpec,
    /// `--synthetic-acceptance-length` outside `[1, k + 1]`: a step commits
    /// at least the bonus token and at most every draft plus it.
    SyntheticAcceptanceLengthOutOfRange {
        length: f32,
        k: usize,
    },
    /// `--synthetic-acceptance-length` and the length the export records
    /// disagree, or one is set without the other. The synthetic verdict is
    /// compiled into the graph, so the flag is the operator's acknowledgement
    /// of it, not a setting.
    SyntheticAcceptanceMismatch {
        requested: Option<f32>,
        recorded: Option<f64>,
        k: usize,
        record: SyntheticAcceptanceRecord,
    },
    /// The sidecar's `synthetic_acceptance_length` did not parse.
    SyntheticAcceptanceUnparsed(String),
    /// `--synthetic-acceptance-length` with a verify width below `k`: a
    /// narrower step reads only the leading per-position rates, so its mean
    /// accepted length falls below the recorded one.
    SyntheticAcceptanceNarrowVerify {
        record: SyntheticAcceptanceRecord,
    },
}

/// Where an export records the length of its synthetic verdict, which decides
/// the export a refusal asks for and the flags that narrow a verify step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyntheticAcceptanceRecord {
    /// The `gen_mef` sidecar of a fused spec MEF.
    SpecMefSidecar,
    /// The `engine_config` of a `max export` pipeline artifact.
    PipelineArtifact,
}

impl SyntheticAcceptanceRecord {
    fn export(self) -> &'static str {
        match self {
            Self::SpecMefSidecar => "the fused spec MEF",
            Self::PipelineArtifact => "the pipeline artifact",
        }
    }

    /// The export command that compiles a synthetic verdict of `length` at
    /// `k` drafts.
    fn reexport(self, length: f32, k: usize) -> String {
        match self {
            Self::SpecMefSidecar => format!("gen_mef --synthetic-acceptance-length {length}"),
            Self::PipelineArtifact => {
                // Precision: k is a handful of drafts.
                #[allow(clippy::cast_precision_loss)]
                let rate = (length - 1.0) / k.max(1) as f32;
                format!("max export --synthetic-acceptance-rate {rate}")
            }
        }
    }
}

/// A boot's synthetic acceptance facts: the operator's acknowledgement, the
/// export's record, and the verify steps the boot serves.
#[derive(Clone, Copy, Debug)]
pub struct SyntheticAcceptance {
    /// `--synthetic-acceptance-length`.
    pub requested: Option<f32>,
    /// The length the export records; `None` when its graph verifies for
    /// real.
    pub recorded: Option<f64>,
    /// The drafts a full verify step checks.
    pub k: usize,
    /// Whether some served step verifies fewer than `k` drafts.
    pub narrows_verify: bool,
    pub record: SyntheticAcceptanceRecord,
}

/// The longest synthetic acceptance length `k` drafts reach: every draft
/// accepted plus the bonus token.
#[must_use]
// Precision: k is a handful of drafts.
#[allow(clippy::cast_precision_loss)]
pub fn longest_synthetic_acceptance_length(k: usize) -> f64 {
    (k + 1) as f64
}

/// Checks the operator's `--synthetic-acceptance-length` against the length
/// the export records, and warns that the run's output is not a faithful
/// decode when they agree. `served_from` names the export in that warning.
///
/// # Errors
/// A length outside `[1, k + 1]`, a step that verifies fewer than `k` drafts,
/// or a length the record does not match, including one set without the
/// other.
pub fn check_synthetic_acceptance(
    facts: SyntheticAcceptance,
    served_from: &str,
) -> Result<(), SpecCompatibilityError> {
    let SyntheticAcceptance {
        requested,
        recorded,
        k,
        narrows_verify,
        record,
    } = facts;
    if requested.is_some() && narrows_verify {
        return Err(SpecCompatibilityError::SyntheticAcceptanceNarrowVerify { record });
    }
    if let Some(length) = requested
        && !(1.0..=longest_synthetic_acceptance_length(k)).contains(&f64::from(length))
    {
        return Err(SpecCompatibilityError::SyntheticAcceptanceLengthOutOfRange { length, k });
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
        (requested, recorded) => Err(SpecCompatibilityError::SyntheticAcceptanceMismatch {
            requested,
            recorded,
            k,
            record,
        }),
    }
}

impl std::fmt::Display for SpecCompatibilityError {
    // One arm per refusal; the enum's exhaustiveness keeps the arms here
    // rather than in the callers that log them.
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroSpeculativeTokens => {
                f.write_str("--num-speculative-tokens must be > 0 when spec is enabled")
            }
            Self::AlgorithmUnsupported {
                model_name,
                algorithm,
            } => write!(
                f,
                "--spec-algorithm {algorithm} is not supported for '{model_name}': \
                 its registry entry does not declare that algorithm",
            ),
            Self::MtpDrafterMissing { model_name } => write!(
                f,
                "--spec-algorithm mtp is not supported for '{model_name}': its registry \
                 entry declares no MTP drafter",
            ),
            Self::MissingSpecModelPath => f.write_str(
                "MAX-backed spec requires spec_model_path when spec is enabled                  (models whose draft head ships in the target checkpoint are exempt)",
            ),
            Self::MissingSpecMefPath => {
                f.write_str("MAX-backed spec requires spec_mef_path when spec is enabled")
            }
            Self::UnsupportedKvGroupCount {
                model_name,
                expected,
                got,
            } => write!(
                f,
                "MAX-backed spec expects {expected} KV groups, got {got} for model '{model_name}' (base graph groups plus the appended spec draft group)",
            ),
            Self::MixedWidthOutOfRange { mixed, k } => write!(
                f,
                "--num-speculative-tokens-mixed-batch {mixed} must be in 1..={k}; to stop \
                 mixed steps verifying, omit --enable-spec-decode-mixed-batches",
            ),
            Self::MixedWidthUnsupported {
                mixed,
                k,
                model_name,
            } => write!(
                f,
                "--num-speculative-tokens-mixed-batch {mixed} is below \
                 --num-speculative-tokens {k}, but '{model_name}' has not been checked \
                 at a narrower mixed width; omit the flag or set it to {k}",
            ),
            Self::VerifyWidthOutOfRange { width, k } => write!(
                f,
                "--num-speculative-tokens-per-batch-size verifies {width} drafts, but a step \
                 carries --num-speculative-tokens {k}; every width must be in 1..={k}",
            ),
            Self::VerifyWidthUnsupported {
                width,
                k,
                model_name,
            } => write!(
                f,
                "--num-speculative-tokens-per-batch-size verifies {width} of \
                 --num-speculative-tokens {k} drafts, but '{model_name}' has not been checked \
                 verifying fewer drafts than it proposes; omit the flag",
            ),
            Self::MixedVerifyUnsupported { model_name } => write!(
                f,
                "--enable-spec-decode-mixed-batches is not supported for '{model_name}': \
                 its registry entry does not declare mixed verify for the selected \
                 --spec-algorithm, so the flag would silently verify no mixed batch; \
                 drop the flag",
            ),
            Self::InFlightBatchingEnabled => f.write_str(
                "spec cannot be combined with in-flight batching (set MACH_ENGINE_SPEC_ALLOW_IN_FLIGHT=1 to opt in, or pass --enable-spec-decode-mixed-batches for a model whose registry entry supports mixed verify; stateless rows from mid-stream admission are recovered with placeholder drafts)",
            ),
            Self::StatePoolLayoutUnsupported { model_name } => write!(
                f,
                "spec decode is not supported for model '{model_name}': its base graph \
                 declares the per-layer recurrent-state form, which the fused spec graph \
                 has not used since modular#98902; the spec step wires whole-pool \
                 buffers, so a per-layer run would feed layer 0 as the whole pool. \
                 Re-export the base MEF at a commit with the pooled state pool",
            ),
            Self::NonGreedySamplingUnsupported { temperature } => write!(
                f,
                "the fused spec graph serves no sampled rows, so --temperature {temperature} would refuse every request that keeps the default. Serve a stochastic spec MEF declaring per_row_sampling_acceptance, or keep --temperature 0",
            ),
            Self::MinPUnsupported { min_p } => write!(
                f,
                "no fused spec graph applies min_p, so --min-p {min_p} would refuse every sampled request that keeps the default. Drop --min-p or disable speculative decoding",
            ),
            Self::DflashOverlapUnsupported => f.write_str(
                "--spec-algorithm dflash cannot be combined with --overlap for this model: its DFlash adapter has no device feed of one step's accepted count and drafts into the next. Disable --overlap",
            ),
            Self::DflashOverlapHelpersMissing => f.write_str(
                "--spec-algorithm dflash or dflash2 with --overlap: the loaded DFlash adapter cannot feed its steps on the device with the helpers and flags given. Pass the three overlap spec helpers and --overlap-spec-realize-inplace-mef (required under tensor parallelism, and by the block adapter at any degree; MiniMax-M3.1 DSpark also needs --device-graph-capture), or disable --overlap",
            ),
            Self::DsparkOverlapUnsupported => f.write_str(
                "--spec-algorithm dspark cannot be combined with --overlap for this model: its DSpark adapter declares no device feed, so there is no overlapped step to launch. Disable --overlap",
            ),
            Self::SpecBackendRuntimePending { model_name, backend } => write!(
                f,
                "--spec-algorithm on {model_name} resolves to a registry-advertised \
                 drafter of the {backend:?} backend, whose runtime is not admitted \
                 yet; the registry advertises the export's geometry only, so serving \
                 it is refused until its qualification record lands",
            ),
            Self::BlockWidthPinned {
                model_name,
                k,
                block,
            } => write!(
                f,
                "--num-speculative-tokens {k} does not match {model_name}'s block \
                 drafter, whose trained block width is {block} and drafts from every \
                 slot, anchor included: the pairing serves K = {block} alone",
            ),
            Self::AdaptiveFloorWithoutWidths { k } => write!(
                f,
                "--adaptive-speculative-min-batch-size needs \
                 --num-speculative-tokens to name more than one width; a single K of {k} \
                 has no list to floor",
            ),
            Self::AdaptiveFloorZero => write!(
                f,
                "--adaptive-speculative-min-batch-size 0 floors nothing; leave the flag \
                 unset to verify K at every batch size",
            ),
            Self::AdaptiveWidthWithSchedule => write!(
                f,
                "--num-speculative-tokens names a list and \
                 --num-speculative-tokens-per-batch-size names a schedule; both choose \
                 the decode width, so pass only one",
            ),
            Self::AdaptiveWidthsNotAscendingToK { k } => write!(
                f,
                "--num-speculative-tokens must name strictly ascending widths \
                 each at least 1, ending at K ({k}), the width every step drafts",
            ),
            Self::PerRowVerifyWithoutNarrowing => write!(
                f,
                "the spec MEF declares per_row_verify, but no width below K is \
                 in effect, so its per-row graph would run at full budget on \
                 every step; re-export a plain MEF, or pass \
                 --num-speculative-tokens a width list ending at K"
            ),
            Self::PerRowVerifyFloorAboveReach {
                floor,
                widest_replica_rows,
            } => write!(
                f,
                "the spec MEF declares per_row_verify, but \
                 --adaptive-speculative-min-batch-size {floor} exceeds the \
                 {widest_replica_rows} rows one replica can hold, so every step \
                 verifies K and its per-row graph would run at full budget on \
                 every step; lower the floor, or re-export a plain MEF"
            ),
            Self::PerRowVerifyWithMixedVerify { model_name } => write!(
                f,
                "the spec MEF declares per_row_verify, but {model_name} \
                 declares mixed verify, whose steps run at K while a prompt \
                 row keeps no verify slot, so the packed count falls short \
                 of the step's budget; re-export a plain MEF, or boot \
                 without --enable-spec-decode-mixed-batches"
            ),
            Self::AdaptiveWidthWithoutCapture => write!(
                f,
                "--num-speculative-tokens names a width list, but device graph \
                 capture is off, so no replay is timed and the choice never \
                 narrows; keep --device-graph-capture on, or pass one width"
            ),
            Self::AdaptiveCostLengthOutOfRange { length, max_length } => write!(
                f,
                "--adaptive-speculative-cost-context-length {length} must be in \
                 1..={max_length} (--max-length): the boot times each width's replay \
                 with every row's cache at that length"
            ),
            Self::SyntheticAcceptanceWithoutSpec => {
                f.write_str("--synthetic-acceptance-length needs --spec")
            }
            Self::SyntheticAcceptanceLengthOutOfRange { length, k } => write!(
                f,
                "--synthetic-acceptance-length {length} must be in [1, {}] for \
                 --num-speculative-tokens {k}: a step commits the bonus token and at most \
                 every draft",
                k + 1
            ),
            Self::SyntheticAcceptanceMismatch {
                requested: Some(requested),
                recorded: None,
                k,
                record,
            } => write!(
                f,
                "--synthetic-acceptance-length {requested} names a synthetic verdict, but \
                 {} verifies for real; re-export it with {}",
                record.export(),
                record.reexport(*requested, *k)
            ),
            Self::SyntheticAcceptanceMismatch {
                requested: None,
                recorded: Some(recorded),
                record,
                ..
            } => write!(
                f,
                "{} accepts drafts synthetically at mean length {recorded}, so its output \
                 is not a faithful decode; pass --synthetic-acceptance-length {recorded} to \
                 serve it for benchmarking",
                record.export()
            ),
            Self::SyntheticAcceptanceMismatch {
                requested,
                recorded,
                record,
                ..
            } => write!(
                f,
                "--synthetic-acceptance-length {requested:?} disagrees with the length \
                 {recorded:?} {} records; the length is compiled into the graph, so \
                 re-export or pass the recorded length",
                record.export()
            ),
            Self::SyntheticAcceptanceUnparsed(reason) => f.write_str(reason),
            Self::SyntheticAcceptanceNarrowVerify {
                record: SyntheticAcceptanceRecord::SpecMefSidecar,
            } => f.write_str(
                "--synthetic-acceptance-length needs every step to verify \
                 --num-speculative-tokens drafts: a narrower step accepts fewer than the \
                 recorded length. Drop the width list and any \
                 --num-speculative-tokens-per-batch-size width below it",
            ),
            Self::SyntheticAcceptanceNarrowVerify {
                record: SyntheticAcceptanceRecord::PipelineArtifact,
            } => f.write_str(
                "--synthetic-acceptance-length needs every step to verify all of the \
                 artifact's drafts: a narrower step accepts fewer than the recorded \
                 length. Drop --num-speculative-tokens-per-batch-size, and pass \
                 --num-speculative-tokens-mixed-batch at the draft count when the \
                 artifact records a narrower mixed width",
            ),
        }
    }
}

impl std::error::Error for SpecCompatibilityError {}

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
    /// `> 0` (MAX's bound: no upper limit). A hand-built [`Config`] or a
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

/// A pipeline stage's `DSpark` draft weights: the stages of a manifest with a
/// `DSpark` draft declare the draft's `fc`, norm and attention weights under
/// `draft.`, which come from the draft's own checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineDraftWeights {
    pub path: String,
    pub num_layers: usize,
}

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
}

/// Engine-level runtime configuration.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)] // independent runtime feature flags
pub struct Config {
    pub model_path: String,
    pub weights_path: String,
    /// A pipeline stage's `DSpark` draft weights, bound beside
    /// [`Self::weights_path`]'s; `None` everywhere else.
    pub pipeline_draft_weights: Option<PipelineDraftWeights>,
    pub sampler_source: SamplerSource,

    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub default_max_new_tokens: usize,

    /// Row capacity of the executor's persistent image-embedding buffers (slots
    /// `image_embeddings` / `image_token_indices`). Sizes the once-allocated
    /// `[max_image_embedding_rows, hidden]` bf16 + `[max_image_embedding_rows]`
    /// i32 GPU tensors that per-step vision inputs are re-sliced from. `0`
    /// (the default) means no vision rows are ever injected — the executor keeps
    /// the zero-length placeholders and the text path is unaffected. Only models
    /// that actually receive precomputed image embeddings need this raised.
    pub max_image_embedding_rows: usize,
    /// An encoder-only engine (`--encoder-pull-mode required`): its scheduler
    /// fails a prefill chunk whose image still needs the vision tower.
    pub encoder_pulls_required: bool,

    /// Path to the compiled vision encoder MEF (`gen_mef --vision-output`,
    /// a single submodel named for the model's [`VisionFamily`], e.g.
    /// `gemma4_vision`). Non-empty enables the in-engine vision path: the
    /// executor loads and initializes the submodel at startup and encodes the
    /// family's preprocessed images at prefill. A
    /// `<mef>.weight-registry.json` sidecar beside it, when present, must
    /// match the bound vision weights exactly by name, dtype and shape.
    /// Empty (the default) keeps the engine text-only — media-bearing
    /// submissions are rejected and the text path is byte-identical to before
    /// vision support. Multi-device serving needs a model with a verified
    /// tensor-parallel ABI: the encoder stays a device-0 submodel and the
    /// inject fan-out replicates its output to every rank, so
    /// [`Self::validate_for_model`] rejects `> 1` device only for a
    /// non-`tp_servable` registry entry. Overlap scheduling is compatible:
    /// vision is prefill-only, and on a plain engine an image prefill
    /// launches behind the step in flight; a spec engine runs it
    /// synchronously. Decode steps overlap as for text. Prefix caching is
    /// compatible too: media requests share it safely via media-aware page
    /// hashes.
    pub vision_mef_path: String,

    /// Byte budget of the ref-counted vision embedding LRU
    /// ([`crate::VisionEmbeddingCache`]): total host bytes of resident
    /// encoder output, so a repeated image is encoded once. A byte budget
    /// rather than an entry count because entries vary ~4x in size (still
    /// image vs pooled video frame). `0` disables caching (every image
    /// re-encodes). Ignored unless the in-engine vision path is active
    /// ([`Self::vision_mef_path`]). Default [`DEFAULT_VISION_CACHE_BYTES`].
    pub max_vision_cache_bytes: usize,

    /// Whether the engine keeps the vision embedding cache on the GPU as a
    /// leaf of the KV arena (`img.embed`): encoder output rows shared across
    /// requests by image content key, beside the host LRU that
    /// [`Self::max_vision_cache_bytes`] budgets. Off by default; no flag yet.
    /// Ignored without [`Self::vision_mef_path`] and on a pipeline-parallel
    /// stage, which declares no leaf of its own.
    pub device_vision_cache: bool,

    /// GPU memory on the primary device that disaggregated-encoder pulls READ
    /// embedding rows into when the encoder serves them from GPU memory, so
    /// the rows reach the model without a host copy. `0` (the default) lands
    /// every pulled row in host memory. Needs an RDMA (`dkv`) engine build.
    pub vision_landing_bytes: usize,

    /// Device-0 bytes KV sizing leaves free for the vision encoder's
    /// activations on a boot that cannot measure them. `None` or `Some(0)`
    /// reserves nothing. Ignored without [`Self::vision_mef_path`],
    /// and by a boot that measures the encoder in its vision warmup. Resolve
    /// through [`Self::unmeasured_vision_reserve_bytes`].
    pub vision_encoder_reserve_bytes: Option<usize>,

    /// KV-less image-generation (diffusion) parameters, parsed from the served
    /// bundle's manifest. `Some` switches the engine into diffusion mode:
    /// `Engine::initialize` validates it against this config
    /// ([`DiffusionParams::validate`]) and `submit_image` admits against its
    /// bounds. `None` (the default) is a token engine, byte-identical to
    /// before image-generation support.
    pub diffusion: Option<crate::diffusion::DiffusionParams>,

    /// Block-diffusion text-generation parameters, from the served pipeline
    /// artifact's `block_diffusion` section. `Some` switches the engine's
    /// executor into block-diffusion mode: the decoder stays the causal
    /// encoder, the artifact's `block_diffusion` graph runs the canvas
    /// denoise loop inside the step's sample phase. `None` (the default)
    /// is a token engine, byte-identical to before block-diffusion support.
    pub block_diffusion: Option<crate::block_diffusion::BlockDiffusionParams>,

    /// Fraction of each device's TOTAL memory the whole process may occupy
    /// (weights + activations + KV). Determines the pool rather than capping the
    /// configured ask (see [`crate::kv_sizing`]). `0.0` falls back to that ask,
    /// which no device bounds and a long-context config out-runs.
    pub device_memory_utilization: f64,

    /// The most of a KV page a leaf may spend on pad bytes so the leaves tile a
    /// smaller huge page (MAX's `MODULAR_KV_JENGA_MAX_PADDING_FRACTION`). `0.0`
    /// plans the exact LCM, today's geometry; `0.1` enables padding. Every
    /// pipeline stage must run the same value.
    pub kv_jenga_max_padding_fraction: f64,

    /// Per-sequence prefill token cap for windowed (SWA) models.
    ///
    /// Must be nonzero. A static per-row ceiling on the prefill chunk; the
    /// windowed pool does not scale with it and is shared across sequences, so
    /// the policy also caps chunks by that class's live free pages. A
    /// non-windowed model sets this to `usize::MAX`.
    pub ring_prefill_width: usize,

    pub enable_graph_capture: bool,

    /// Stage every graph input in its own device buffer, so every input view
    /// is made at offset 0 instead of at an offset of a shared arena. For
    /// devices whose views at a nonzero offset of a buffer that holds data do
    /// not alias the base. Default: `false`.
    pub per_input_staging: bool,

    /// Data-parallel prefill hold ceiling, in microseconds; `0`, the
    /// default, turns the hold off.
    ///
    /// Under data parallelism a prefill on one replica stalls every other
    /// replica's decoders for its step. The scheduler holds such a step for
    /// prompts on the other replicas to join it, never past this long after
    /// a held prompt arrived. A deployment that wants the hold sets it;
    /// MiniMax-M3.1 serves on 1.5 s.
    pub dp_prefill_max_hold_us: u64,

    /// How even the replicas' prompt work must be for a held data-parallel
    /// prefill to run before its deadline: the step runs once the replicas'
    /// mean prompt tokens reach this share of the busiest replica's. A lone
    /// prompt reads `1 / degree`, so a threshold at or below that runs every
    /// step at once; `1` waits for every replica to carry as much as the
    /// busiest. Default
    /// [`DEFAULT_DP_PREFILL_BALANCE_THRESHOLD`].
    pub dp_prefill_balance_threshold: f64,

    /// Optional KV-pressure threshold in percent. Unset keeps the 90% rule
    /// on the data-parallel step, with no valve on a one-replica engine.
    /// When set, uses joint pressure on every step: only prefills already
    /// holding KV continue above the threshold. `0` or `>= 100` disables
    /// both rules.
    pub decode_priority_kv_pct: Option<f64>,

    /// How many of a replica's tier (dKV connector) lookups may be unanswered
    /// at once, as MAX's `MAX_SERVE_MAX_PENDING_CONNECTOR_LOOKUPS` rule
    /// does. Past the bound a queued request is not asked until a lookup
    /// answers. A request whose lookup has not answered waits, bound or not,
    /// and never holds the engine thread. `0` (the default) is unbounded.
    pub max_pending_tier_lookups: usize,

    /// How long a request may wait for its grammar to compile before the
    /// scheduler fails it with `GrammarCompileTimeout`. `0` disables.
    pub grammar_park_timeout_secs: u64,

    /// Host bytes the compiled-grammar template cache may hold before it evicts
    /// the least recently used. A large tool schema compiles to GBs of token
    /// masks (2-3 GB for 80 tools), so the 128-template count alone does not
    /// bound memory. `0` bounds by count only.
    pub grammar_cache_max_bytes: usize,

    /// How long an *active* decoder may go without producing a token before the
    /// scheduler fails it with `DecodeStalled`. A stall bound, not a request
    /// lifetime: the clock runs only while a request is decoding. `0` disables.
    pub decode_stall_timeout_secs: u64,

    /// Cap on requests accepted but not yet admitted to a batch: those in the
    /// incoming queue plus the prefill queue, including requests preemption
    /// put back there. At the cap, `submit` refuses a new request with
    /// [`EngineError::QueueFull`](crate::EngineError::QueueFull) before its
    /// stream exists, so a fronting router sees `RESOURCE_EXHAUSTED` (HTTP
    /// 429) and can retry elsewhere. KV imports are exempt: the decoder's
    /// reservation already bounds them. `0` (the default) is unbounded.
    pub max_queue_size: usize,

    /// Reuse KV pages across requests with shared prefixes.
    ///
    /// When enabled, the KV page table maintains an aHash-keyed prefix
    /// cache with reference-counted LRU eviction instead of simple FIFO
    /// allocation.
    pub enable_prefix_caching: bool,

    /// CUDA/accelerator device ordinal (0 = first GPU). Must match the
    /// ordinal used when the MEF was exported (`DeviceSpec.accelerator(N)`).
    /// Used only when [`Self::device_ordinals`] is empty; a non-empty
    /// `device_ordinals` fully overrides this. It also names Mach's host-side
    /// primary deref target (`gpus[0]`) in the single-device case.
    pub gpu_ordinal: usize,

    /// Drop the resident pages of the checkpoint mmaps once every model is
    /// initialized, keeping the mappings. Otherwise the whole checkpoint stays
    /// resident for the life of the process and counts against its memory
    /// limit (31 GiB for Gemma 4 31B NVFP4), though only a few host-side scalar
    /// pages are read after initialization. Default: `true`.
    pub release_weight_pages: bool,

    /// The set of accelerator device ids to register on the runtime context.
    /// Empty (the default) means "single device at `gpu_ordinal`", so existing
    /// single-GPU configs are unchanged; a non-empty list fully overrides
    /// `gpu_ordinal`.
    ///
    /// These ids must match the ids the MEF was compiled for
    /// (`DeviceSpec.accelerator(N)`): MAX keys its device map by
    /// `DeviceRef.id == physical ordinal`. The list ORDER is load-bearing for
    /// per-device inputs: the executor allocates and wires input slot `base + d`
    /// on registration-order device `d` (`gpus[d]`), so this list must be in the
    /// MEF's exported device order or the shim rejects the device-mismatched
    /// input. Ids must be unique (a repeat collapses to one keyed entry). A
    /// multi-id set enables tensor parallelism — MAX's compiled graph shards
    /// weights/compute across the registered accelerators; TP degree is a
    /// compile-time property of the MEF, this only lets Mach own/register them.
    pub device_ordinals: Vec<usize>,

    pub sampler: SamplerConfig,
    pub spec: SpecDecodeConfig,

    /// Benchmarking only: the mean accepted length, bonus token included, of
    /// the fused spec MEF's synthetic verdict (`--synthetic-acceptance-length`).
    /// That verdict accepts drafts by a fixed schedule, not by the logits, so
    /// output text is not a faithful decode. The length is compiled into the
    /// graph, so this field only acknowledges it: it must equal the sidecar's
    /// length, and `None` refuses a MEF whose sidecar records one.
    pub synthetic_acceptance_length: Option<f32>,

    /// Lazily resolved capability record for `spec.spec_mef_path`; see
    /// [`Config::spec_mef_capabilities`]. Derived state, not configuration:
    /// always initialize it with `SpecMefCapabilitiesCache::default()` (or
    /// `..Default::default()`). It stays `pub` only because exhaustive
    /// `Config` literals exist outside this crate; hidden from docs so nobody
    /// mistakes it for a knob.
    #[doc(hidden)]
    pub spec_mef_caps: SpecMefCapabilitiesCache,

    /// `--enable-spec-decode-mixed-batches`. Read it through [`SpecCapabilities::mixed_verify`].
    pub enable_spec_decode_mixed_batches: bool,
    /// `--num-speculative-tokens-mixed-batch`: drafts a mixed verify step verifies; `None` is
    /// `spec.k`. Read only where [`Self::mixed_verify_in_effect`].
    pub num_speculative_tokens_mixed_batch: Option<usize>,
    /// `--num-speculative-tokens-per-batch-size`: drafts a decode verify step verifies, by
    /// per-replica batch size; `None` verifies all `spec.k`. Read through
    /// [`Self::decode_verify_width`].
    pub num_speculative_tokens_per_batch_size: Option<crate::verify_width::VerifyWidthSchedule>,
    /// `--adaptive-speculative-min-batch-size`: the smallest widest-replica
    /// row count that may verify below K; `None` is no floor. Read through
    /// [`Self::adaptive_width_floor`].
    pub adaptive_speculative_min_batch_size: Option<usize>,
    /// `--adaptive-speculative-cost-context-length`: the cache length every
    /// row holds in the boot's cost replays; `None` is
    /// [`DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH`]. Read through
    /// [`Self::adaptive_cost_context_length`].
    pub adaptive_speculative_cost_context_length: Option<usize>,

    /// Enable the overlap-scheduling executor loop.
    ///
    /// When `true`, `Executor::launch()` / `retire()` are used instead of
    /// the synchronous `execute()` path.  Requires the GPU sampler (not
    /// CPU argmax) and disables in-flight batching. Composes with CUDA graph
    /// capture given `overlap_realize_inplace_mef_path`, on the plain-decode
    /// path only — with `spec.enabled` the spec branch of `launch()` owns the
    /// batch and never replays.
    /// Default: `false`.
    pub overlap_enabled: bool,

    /// Overlap is on because the engine defaults it on, not because its
    /// owner asked for it. A boot that cannot run it then runs every step
    /// synchronously rather than refusing. Default: `false`.
    pub overlap_defaulted: bool,

    /// Path to the `realize_future_tokens_inplace` helper MEF (produced by
    /// `tools/GenOverlapHelpers.py`): scatters the previous step's sampled
    /// tokens into the input map's own token buffer, which an eager forward
    /// and a captured replay both read. Mandatory when `overlap_enabled`
    /// without speculative decoding. Default: empty.
    pub overlap_realize_inplace_mef_path: String,

    /// Path to the `update_cache_lengths` spec-overlap helper MEF (produced by
    /// `tools/GenOverlapHelpers.py`). Adds the previous spec step's
    /// `num_accepted + 1` (device output0) to each re-dispatched row's
    /// `cache_lengths`, scattered by `prev_to_curr_map` — the variable-accept
    /// cache bump that the plain-decode `+1` can't express. Mandatory when
    /// `overlap_enabled` AND `spec.enabled` (spec-overlap path); empty otherwise.
    pub overlap_update_cache_lengths_mef_path: String,

    /// Path to the `realize_draft_tokens` spec-overlap helper MEF (produced by
    /// `tools/GenOverlapHelpers.py`). Row-scatters the previous spec step's
    /// `next_draft_tokens` (device output2, `[batch, k]`) into the current
    /// step's draft-token input. Mandatory when `overlap_enabled` AND
    /// `spec.enabled` (spec-overlap path); empty otherwise.
    pub overlap_realize_drafts_mef_path: String,

    /// Path to the `realize_spec_next_tokens` spec-overlap helper MEF (produced
    /// by `tools/GenOverlapHelpers.py`). The int32-input bonus-token feed: scatters
    /// the previous spec step's `next_tokens` (device output1, int32) into the
    /// current step's int64 `tokens` input. Distinct from the plain-decode
    /// `realize_future_tokens_inplace` (int64 input). Mandatory when `overlap_enabled`
    /// AND `spec.enabled`; empty otherwise.
    pub overlap_realize_spec_tokens_mef_path: String,

    /// Path to the `spec_realize_inplace` helper MEF (produced by
    /// `tools/GenOverlapHelpers.py --tp N --kv-groups G`). One dispatch that
    /// writes the previous spec step's bonus token, drafts, and per-device
    /// `cache_lengths` bump straight into the CAPTURED spec input map's own
    /// buffers, which is the only way a replay can be fed: it validates against
    /// the buffer addresses its graph was recorded with, so a slot cannot be
    /// rewired to a helper's fresh output. Mandatory when `overlap_enabled`,
    /// `spec.enabled`, and `enable_graph_capture` are all set; unused otherwise.
    /// The MEF's tensor-parallel degree and KV-group count must match the served
    /// model, or the engine rejects it at executor init.
    pub overlap_spec_realize_inplace_mef_path: String,

    /// Whether `overlap_spec_realize_inplace_mef_path` was found beside the
    /// model by `overlap_helpers::fill` rather than named by a flag. A feed
    /// nobody asked for that is built for another geometry is dropped at
    /// startup, before the weights load, instead of ending the boot.
    pub overlap_spec_feed_auto: bool,

    /// Path to the `spec_realize_mixed_inplace` helper MEF: the mixed step's feed
    /// (`max/mach/docs/overlap-scheduling.md`).
    pub overlap_spec_realize_mixed_inplace_mef_path: String,

    /// Chain a mixed spec verify step (one carrying prompt rows) behind the step
    /// in flight, as a decode verify step already does. Requires
    /// [`Self::overlap_enabled`], graph capture, mixed verify and a
    /// data-parallel export.
    pub overlap_mixed_batches: bool,

    /// Serve under expert parallelism (`max/mach/docs/expert-parallelism.md`): the model
    /// MEF was compiled with `gen_mef --ep-size N` (N == registered device
    /// count) and carries the EP extra-input tail; the engine runs the
    /// ep-init handshake at startup and feeds the EP inputs every step.
    /// Requires an `ep_servable` registry entry, `>= 2` devices, and
    /// [`Self::ep_init_mef_path`]. Native M3 EP8/DP2 supports capture and
    /// overlap. MiniMax-M3.1 `DSpark` EP8/DP2 supports eager speculation;
    /// other EP spec algorithms are refused. See
    /// [`Self::validate_ep_compatibility`]. Default: `false`.
    pub ep_enabled: bool,
    /// Allows default capture only for a model whose native EP layout supports
    /// replay; the binaries set it from [`ep_graph_capture_supported`].
    pub ep_graph_capture_supported: bool,

    /// Path to the one-time `ep_init` MEF exported by `gen_mef --ep-size`
    /// alongside the transformer MEF. Executed once at startup to allocate
    /// the symmetric-heap comm buffers and capture their device pointers.
    /// Mandatory when [`Self::ep_enabled`]; ignored otherwise. Default: empty.
    pub ep_init_mef_path: String,

    /// Keep an idle engine stepping when its EP graph spans nodes. Each node
    /// must join every cross-node EP forward, including the ones triggered by
    /// another node's work. Requires [`Self::ep_enabled`]. Default: `false`.
    pub ep_idle_step: bool,

    /// Expert-parallel load balancing (`--eplb`), with every lever from
    /// `--eplb-config`. `None` (default) leaves EPLB off.
    pub eplb: Option<crate::eplb::EplbConfig>,

    /// The expert-load tally the export's graph counts into, from its EPLB
    /// sidecar; `None` when it does not count. Resolved at startup.
    pub eplb_expert_load: Option<crate::eplb::ExpertLoadShape>,

    /// Control-plane endpoint of a co-located dKV server (external tiered KV
    /// cache), e.g. `ipc:///tmp/dkv.sock` or `tcp://host:port`. `None` (default)
    /// disables it. Only honored with the `dkv` cargo feature and
    /// [`Self::enable_prefix_caching`] (the connector keys on the prefix hash).
    pub dkv_endpoint: Option<String>,

    /// Mach's bounds on the dKV load path: the round budget and the load
    /// breaker's policy.
    pub dkv_load_bounds: DkvLoadBounds,

    /// How long a dKV `LoadPlan` stays valid between planning and transfer, in
    /// milliseconds. `None` takes the connector's built-in 10 s.
    ///
    /// This is the client-authoritative bound on a reader lease: past it the
    /// connector refuses the plan locally as a stale miss rather than
    /// transferring against pins dKV may already have reclaimed. It has to cover
    /// the worst-case hold between a scheduler claiming a plan and the
    /// allocation that consumes it, because a hold longer than this turns every
    /// affected round into a miss with no error. dKV advertises its own
    /// reader-lease deadline and can only shorten this, never lengthen it, so
    /// raising the server's deadline does nothing without raising this too.
    pub dkv_plan_ttl_ms: Option<u64>,

    /// Overlap a hinted dKV lookup's first peer pass with its co-located one
    /// (the connector's `overlap_peer_lookups`). Off by default, which asks a
    /// peer only once the co-located dKV has answered.
    pub dkv_overlap_peer_lookups: bool,

    /// Write the pages a hinted dKV peer filled back to the co-located dKV as
    /// their load lands, as MAX does under `MODULAR_DKV_OFFLOAD_PEER_LOADS`.
    /// On by default, unlike MAX's option.
    pub dkv_offload_peer_loads: bool,
    /// Place each saved block by its placement key, the request that first
    /// published the page's prefix entry, and tell dKV the connector does:
    /// equal keys select the same dKV G1 region per TP shard. An existing
    /// entry keeps its first publisher's key, so a conversation can span
    /// regions. Colocation alone does not guarantee tail-first eviction. Off
    /// by default, which rotates offloads across the regions.
    pub dkv_sequence_major_striping: bool,
    /// Save and load a hybrid model's recurrent-state rungs through dKV, so a
    /// hit restores the whole prefix. Off by default: it rekeys the share,
    /// and a rung block of tens of MB sets dKV's LCM page, which an arena share
    /// pages by and a paged one sizes its reserve floors and pool in.
    pub dkv_recurrent_state: bool,

    /// Cross-DP-replica prefix copies: a prefix page that a request's replica
    /// lacks and a peer replica holds is copied GPU to GPU at admission
    /// instead of recomputed (or loaded from dKV). A no-op unless
    /// `data_parallel_degree > 1` and prefix caching is on. Off by default;
    /// `--enable-dp-cross-replica-prefix-copy` turns it on.
    pub enable_dp_cross_replica_prefix_copy: bool,
    /// The in-process host/disk KV tier, which offloads and reloads cache
    /// pages (a hybrid's recurrent state included) without an external dKV
    /// store. `None` (default) leaves the tier off. Only honored with
    /// [`Self::enable_prefix_caching`] (the tier keys on the prefix hash
    /// chain) and never together with [`Self::dkv_endpoint`]: one tier serves
    /// a cache.
    pub host_tier: Option<HostTierConfig>,

    /// `--hisparse-host-gb` in bytes. Only a pipeline artifact exported with
    /// `max export --hisparse-offload` serves a Hybrid `HiSparse` host mirror,
    /// so a registry boot refuses it (`Config::validate_sparse_offload`).
    pub hisparse_host_bytes: Option<usize>,

    /// Prefill/decode disaggregation: the engine's role and its lease,
    /// deadline and capacity knobs. Off by default.
    pub disagg: crate::disagg::DisaggConfig,
}

/// Why the external dKV tier does not attach on a boot that configured one:
/// the refusal of [`Config::attached_dkv_endpoint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DkvTierSkip {
    /// No `--dkv-endpoint`: the tier was not asked for, so bring-up stays
    /// quiet rather than warn.
    NoEndpoint,
    /// `--dkv-endpoint` with prefix caching off.
    PrefixCachingOff,
}

impl DkvTierSkip {
    /// The boot-log line naming the flag to change; `None` for a tier that
    /// was never asked for, which is not worth a warning.
    #[must_use]
    pub fn boot_log_line(self) -> Option<&'static str> {
        match self {
            Self::NoEndpoint => None,
            Self::PrefixCachingOff => Some(
                "dKV endpoint configured but prefix caching is disabled; skipping dKV \
                 (the connector keys on the prefix hash chain)",
            ),
        }
    }
}

impl Config {
    /// Validate shared engine-config invariants (currently `max_seq_len > 0`),
    /// called from `Engine::initialize` so every embedder enforces them.
    ///
    /// # Errors
    /// Returns a human-readable message describing the first invalid field.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_seq_len == 0 {
            return Err("max_seq_len must be > 0".to_string());
        }
        if self.ep_idle_step && !self.ep_enabled {
            return Err("--ep-idle-step requires --ep".to_string());
        }
        if self.ring_prefill_width == 0 {
            return Err("ring_prefill_width must be > 0".to_string());
        }
        if !(0.0..1.0).contains(&self.kv_jenga_max_padding_fraction) {
            return Err("--kv-jenga-max-padding-fraction must be in [0, 1)".to_string());
        }
        if self
            .decode_priority_kv_pct
            .is_some_and(|pct| !pct.is_finite() || pct < 0.0)
        {
            return Err("--decode-priority-kv-pct must be finite and nonnegative".to_string());
        }
        if !self.vision_mef_path.is_empty() && self.max_image_embedding_rows == 0 {
            return Err("the in-engine vision path (vision_mef_path) requires \
                 max_image_embedding_rows > 0: every scheduler-side vision \
                 admission gate is sized by it, so a zero capacity skips \
                 those gates and the executor's row-capacity assert aborts \
                 the process on the first media-bearing request"
                .to_string());
        }
        Ok(())
    }

    /// `params_for_id` asserts this for registry entries, but embedders
    /// hand-build [`ModelParams`] and reach the executor without it. Zero
    /// leaves every sampler with no id to pick; a bound past the logit width
    /// widens the scheduler's stream guard past what the row holds; and an EOS
    /// above the bound is a stop token no path can emit.
    fn validate_sampleable_bound(model: &ModelParams) -> Result<(), String> {
        let Some(sampleable) = model.sampleable_vocab_size else {
            return Ok(());
        };
        if sampleable == 0 || sampleable > model.vocab_size {
            return Err(format!(
                "model '{}' declares sampleable_vocab_size {sampleable}, outside \
                 1..={}; every token-picking path is bounded by it, so a zero \
                 leaves no pickable id and a wider bound reads past the logit row",
                model.name, model.vocab_size,
            ));
        }
        if let Some(&eos) = model
            .eos_token_ids
            .iter()
            .find(|&&id| !crate::token::in_vocab(id, sampleable))
        {
            return Err(format!(
                "model '{}' declares EOS token {eos} outside the sampleable range \
                 0..{sampleable}, so no sampler could ever emit it and the model \
                 could never stop normally",
                model.name,
            ));
        }
        Ok(())
    }

    /// Whether [`Self::validate_for_model`] refuses prefix caching for
    /// `model`. Exposed so the CLI edge can drop a DEFAULT it would reject
    /// rather than boot into the refusal; a request by name still gets the
    /// refusal, which is the answer a request deserves.
    #[must_use]
    pub fn prefix_caching_blocked_by(model: &ModelParams) -> bool {
        Self::prefix_caching_blocked(
            model,
            crate::model_registry::supports_state_prefix_match(&model.name),
        )
    }

    /// The one rule behind [`Self::prefix_caching_blocked_by`] and the gate in
    /// [`Self::validate_for_model_with`], so the CLI's default relaxation and
    /// the validator's refusal cannot drift apart.
    ///
    /// A recurrent state at position N cannot be rebuilt from page hashes, so a
    /// pooled model may only prefix-match where the state was KEPT — which
    /// needs the model's declared pool to be its whole recurrence
    /// (`state_prefix_match`). Nothing else about a pool blocks reuse.
    ///
    /// A DCP-sharded model prefix-matches correctly: every rank holds its
    /// share of each logical page under the same page id, and one process
    /// writes them all in the same step, so a published page is complete on
    /// every rank. Reuse is coarser, though: a hit counts whole scheduler
    /// pages, and a DCP page covers `page_size` = device rows * `dcp_size`
    /// tokens (1024 at DCP8, 512 at DCP4, against 128 at TP8). A shared prefix
    /// shorter than that never hits, and a hit recomputes up to one page
    /// less a token of its tail. Only the tiers that copy a page off the
    /// device need to learn the sharded layout
    /// ([`Self::validate_decode_context_parallel`]).
    ///
    /// A model that caches no KV page has nothing a hit could reuse, and its
    /// all-uncached leaves accept any hit depth, so a hit would skip prefill.
    fn prefix_caching_blocked(model: &ModelParams, state_prefix_match: bool) -> bool {
        (model.has_recurrent_state() && !state_prefix_match) || model.caches_no_kv_page()
    }

    /// Invariants that need the model as well as the config.
    ///
    /// # Errors
    /// Returns a human-readable message describing the first violation.
    pub fn validate_for_model(&self, model: &ModelParams) -> Result<(), String> {
        let verified = crate::model_registry::verified_device_counts(&model.name);
        let n_devices = self.effective_device_ordinals().len().max(1);
        if !verified.is_empty() && !verified.contains(&n_devices) {
            return Err(format!(
                "model '{}' is verified to serve at {verified:?} device(s) only, and \
                 this config runs {n_devices}",
                model.name,
            ));
        }
        // Refuse unverified vision device counts because only declared counts have GPU evidence.
        let vision_verified = model.vision_device_policy.verified_counts;
        if !self.vision_mef_path.is_empty()
            && !vision_verified.is_empty()
            && !vision_verified.contains(&n_devices)
        {
            return Err(format!(
                "the in-engine vision path (vision_mef_path) for '{}' is verified \
                 at {vision_verified:?} device(s) only, and this config runs \
                 {n_devices}; drop --vision-mef-path to serve text at this count",
                model.name,
            ));
        }
        self.validate_sparse_offload(model)?;
        self.validate_spec_acceptance_bitmask(
            model,
            crate::model_registry::requires_strict_load(&model.name),
        )?;
        // The MSA kernels select whole indexer blocks and address each as one
        // KV page; any other page size scores and reads the wrong tokens.
        if let Some(msa) = model.indexer_scratch_geometry
            && model.page_size != msa.block_size
        {
            return Err(format!(
                "model '{}' runs MSA sparse attention, whose {}-token blocks \
                 must each be one KV page, but its page size is {}",
                model.name, msa.block_size, model.page_size,
            ));
        }
        self.validate_decode_context_parallel(model)?;
        self.validate_for_model_with(
            model,
            crate::model_registry::supports_spec_state_rollback(&model.name),
            crate::model_registry::supports_state_prefix_match(&model.name),
        )
    }

    /// Refuses `--hisparse-host-gb` on a registry boot: no registry entry
    /// offloads a KV group, so nothing would bind the host mirror.
    ///
    /// # Errors
    /// Names the flag to drop.
    fn validate_sparse_offload(&self, model: &ModelParams) -> Result<(), String> {
        if self.hisparse_host_bytes.is_some() {
            return Err(format!(
                "--hisparse-host-gb is set but model '{}' declares no sparse-offload KV \
                 group; drop the flag, or serve a pipeline artifact exported with \
                 max export --hisparse-offload",
                model.name,
            ));
        }
        Ok(())
    }

    /// The paths a decode context parallel (DCP) model does not serve yet. Each
    /// needs every rank's share of a page copied first.
    ///
    /// The host/disk tier does copy every rank's share: the tier offloads and
    /// onloads each DCP rank's device page of a logical page, keyed by that
    /// page's chain key. Under a group smaller than TP the other groups hold
    /// identical copies, which onload fills device to device.
    ///
    /// The DCP degree must divide the attention TP degree; rank `r` is DCP
    /// rank `r % dcp_size`.
    ///
    /// Speculative decoding and device graph capture are refused: no
    /// registry entry qualifies either under DCP.
    ///
    /// Overlap scheduling refuses nothing DCP-specific: the host builds the
    /// overlapped step's cache lengths and page table, which DCP keeps global
    /// and identical on every rank.
    ///
    /// # Errors
    /// Names the flag to drop.
    fn validate_decode_context_parallel(&self, model: &ModelParams) -> Result<(), String> {
        let dcp = model.dcp_size();
        if dcp == 1 {
            return Ok(());
        }
        let refuse = |what: &str| {
            Err(format!(
                "model '{}' shards its KV cache across a decode context parallel \
                 group of {dcp}, which does not support {what} yet",
                model.name,
            ))
        };
        let n_devices = self.effective_device_ordinals().len();
        if self.spec.enabled {
            return refuse("speculative decoding");
        }
        if self.enable_graph_capture {
            return refuse("device graph capture (pass --no-device-graph-capture)");
        }
        // Interleave 1 stripes a token across every rank, so a prefill page
        // cannot be copied onto one decode rank. Page-aligned DCP owns whole
        // device pages: rank r's page k is the unsharded prefill's page
        // k * dcp + r, which the connector copies. Anything else stays refused.
        let page = model.page_size;
        let rows = page / dcp;
        let page_aligned = page.is_multiple_of(dcp) && model.dcp_interleave() == rows;
        if self.disagg.role.is_some() && !page_aligned {
            return refuse("disaggregated serving");
        }
        // The host/disk tier and dKV both serve: a tier block for a logical
        // page is one DCP group's device pages, one D2H or H2D unit per DCP
        // rank, as for a TP-sharded MHA cache. A group smaller than TP has
        // identical copies on the other groups: offload reads the first
        // group, and onload writes it and copies each page to its peers
        // device to device (dKV: `engine-dkv`'s mirrors).
        // A DCP group is a run of consecutive ranks of one replica's
        // attention TP group, which the groups tile; with fewer ranks than
        // TP, each group holds a copy of every page.
        let attention_tp = n_devices.max(1) / model.data_parallel_degree().max(1);
        if !attention_tp.is_multiple_of(dcp) {
            return Err(format!(
                "model '{}' shards its KV cache across decode context parallel \
                 groups of {dcp}, which must divide the attention tensor-parallel \
                 degree, {attention_tp} ({n_devices} devices over {} replicas)",
                model.name,
                model.data_parallel_degree().max(1),
            ));
        }
        Ok(())
    }

    /// The spec MEF's grammar-bitmask requirement, which a
    /// [`strict_load`](crate::model_registry::requires_strict_load) entry
    /// triggers.
    ///
    /// The spec MEF's acceptance is where a padding row would be accepted as a
    /// draft; without the bitmask it is only masked out of the sampler.
    ///
    /// # Errors
    /// Names the spec MEF that declares no `bitmask_acceptance`.
    fn validate_spec_acceptance_bitmask(
        &self,
        model: &ModelParams,
        strict: bool,
    ) -> Result<(), String> {
        if !self.spec.enabled || !strict {
            return Ok(());
        }
        if self.spec_mef_capabilities().bitmask_acceptance {
            return Ok(());
        }
        Err(format!(
            "'{}' requires a spec MEF that declares bitmask_acceptance, so the \
             padding-row bound reaches acceptance; {} does not (re-export it \
             with the grammar bitmask)",
            model.name, self.spec.spec_mef_path,
        ))
    }

    /// The feature refusals a recurrent state pool forces, each keyed on its
    /// own registry capability rather than on the pool alone.
    ///
    /// # Errors
    /// Names the refused feature and why the pool makes it unsound.
    #[allow(clippy::fn_params_excessive_bools)] // one injected capability per gate
    fn validate_state_pool_features(
        &self,
        model: &ModelParams,
        spec_state_rollback: bool,
        state_prefix_match: bool,
    ) -> Result<(), String> {
        // A prefix hit tells the engine to skip recomputing the first N prompt
        // tokens. Sound for attention — pages are content-addressed — but a
        // recurrent layer's state at position N cannot be rebuilt from page
        // hashes: it has to have been KEPT. `state_prefix_match` asserts the
        // declared pool is the model's whole recurrence, which is what makes a
        // checkpoint copy of it complete; without that assertion a hit resumes
        // from partial state and produces fluent, wrong output that nothing
        // downstream detects.
        if self.enable_prefix_caching && Self::prefix_caching_blocked(model, state_prefix_match) {
            if model.caches_no_kv_page() {
                return Err(format!(
                    "enable_prefix_caching is not supported for '{}': none of its \
                     KV groups is prefix-cached, so a hit would skip prefill of \
                     pages no group holds and decode would read unwritten KV",
                    model.name,
                ));
            }
            return Err(format!(
                "enable_prefix_caching is not supported for '{}': it declares a \
                 recurrent state pool that is not asserted to be its whole \
                 recurrence, so a checkpoint could not restore it at a \
                 prefix-hit boundary and a hit would silently produce wrong \
                 output",
                model.name,
            ));
        }

        // The spec paths read and rewind only `state_pool`. They do not wire
        // declared leaves, so a rollback grant cannot make spec safe here.
        if !model.recurrent_leaves.is_empty() && self.spec.enabled {
            return Err(format!(
                "speculative decoding is not supported for '{}': it declares \
                 recurrent leaves, and no spec path wires them",
                model.name,
            ));
        }

        // Spec interacts with the recurrent state pool: every committed spec
        // path returns before the executor's per-slot wipe, so it needs a fused
        // graph that carries the pool and rewinds it after verify.
        if model.has_recurrent_state() && self.spec.enabled && !spec_state_rollback {
            return Err(format!(
                "speculative decoding is not supported for '{}': it declares a \
                 recurrent state pool but not the spec state-rollback contract. \
                 Its fused spec graph carries no state-pool inputs, every \
                 committed spec path returns before the executor zeroes a newly \
                 claimed slot, and a rejected token cannot un-advance the \
                 recurrence by moving a KV length pointer",
                model.name,
            ));
        }
        Ok(())
    }

    /// Refuses an indexer input the engine could not size: an indexer score
    /// scratch slot without the indexer geometry or whose index heads do not
    /// shard evenly across the devices, and a summed context length that could
    /// exceed the graph's `uint32` at this batch and length.
    ///
    /// # Errors
    /// Names missing or zero geometry dimensions, the uneven head split, or the
    /// overflowing product.
    pub fn validate_indexer_inputs(&self, model: &ModelParams) -> Result<(), String> {
        let slots = &model.input_slots;
        if model.declares_indexer_score_scratch() {
            let geometry = model.indexer_scratch_geometry.ok_or_else(|| {
                format!(
                    "model '{}' declares an indexer score scratch but no indexer scratch geometry \
                     (index heads, block size) to size it",
                    model.name,
                )
            })?;
            if geometry.index_heads == 0 || geometry.block_size == 0 {
                return Err(format!(
                    "model '{}' declares invalid indexer scratch geometry: index heads ({}) \
                     and block size ({}) must both be positive",
                    model.name, geometry.index_heads, geometry.block_size,
                ));
            }
            // Index heads split within each attention replica. The kernel
            // checks the scratch carries exactly that many planes, so
            // an uneven split has no single scratch shape.
            let n_devices =
                self.effective_device_ordinals().len().max(1) / model.data_parallel_degree();
            if geometry.heads_per_device(n_devices).is_none() {
                return Err(format!(
                    "model '{}' has {} index heads, which neither shard nor replicate evenly across \
                     {n_devices} devices; use an integral partition or replication",
                    model.name, geometry.index_heads,
                ));
            }
        }
        if slots
            .extra_input_of_kind(ExtraInputKind::TotalContextLength)
            .is_some()
        {
            // Each row holds at most `max_seq_len` positions; draft tokens are
            // counted on top of the row, as `total_context_length` sums them at
            // runtime.
            let drafts = if self.spec.enabled { self.spec.k } else { 0 };
            let worst = self
                .max_seq_len
                .checked_add(drafts)
                .and_then(|row| row.checked_mul(self.max_batch_size));
            if worst.is_none_or(|w| u32::try_from(w).is_err()) {
                return Err(format!(
                    "model '{}' takes its summed context length as a uint32, and \
                     --max-batch-size {} rows of --max-length {} (plus {drafts} \
                     draft tokens) can exceed it",
                    model.name, self.max_batch_size, self.max_seq_len,
                ));
            }
        }
        Ok(())
    }

    /// Image rows fan out before batch splitting, so multi-device vision
    /// requires a declared TP ABI or a verified EP execution mode.
    fn validate_vision_device_admission(
        &self,
        model: &ModelParams,
        n_devices: usize,
    ) -> Result<(), String> {
        if !self.vision_mef_path.is_empty() {
            crate::model_registry::debug_assert_admission_declarations(model);
        }
        let policy = model.vision_device_policy;
        let ep_vision_servable = self.ep_enabled
            && model.ep_servable
            && if self.spec.enabled {
                policy.ep_spec.contains(&self.spec.algorithm)
            } else {
                policy.ep_base
            };
        if !self.vision_mef_path.is_empty()
            && n_devices > 1
            && !model.tp_servable
            && !ep_vision_servable
        {
            return Err(format!(
                "the in-engine vision path (vision_mef_path) at {n_devices} \
                 devices requires a verified tensor-parallel ABI or an expert-parallel \
                 vision mode the registry declares, and model '{}' is not admitted",
                model.name,
            ));
        }
        // A decoder that declares no image input would drop the rows and
        // generate from bare placeholder tokens; only a speculative graph
        // that takes them can serve the images then.
        if !self.vision_mef_path.is_empty()
            && !self.spec.enabled
            && !model.declares(engine_batch::Field::ImageEmbeddings)
        {
            return Err(format!(
                "model '{}' declares no image input in its decoder; serve the vision \
                 path (vision_mef_path) with --spec on a speculative graph that takes \
                 the image rows",
                model.name,
            ));
        }
        Ok(())
    }

    /// The capabilities are injected rather than read from the registry here
    /// so tests can exercise both sides of each state-pool gate without a
    /// registry entry that claims a capability no model has.
    #[allow(clippy::fn_params_excessive_bools)] // one injected capability per gate
    fn validate_for_model_with(
        &self,
        model: &ModelParams,
        spec_state_rollback: bool,
        state_prefix_match: bool,
    ) -> Result<(), String> {
        Self::validate_sampleable_bound(model)?;

        // A page key has to identify the page's content, and at a page size
        // aHash does not hash whole, it does not: `block_size % 4` tokens of
        // every page never reach the hasher, so two pages differing only there
        // get one key. `hash_to_page` maps that key to one page and a later
        // claim hands its KV to the other prefix, which is wrong output rather
        // than a missed hit. BLAKE3 hashed every token, so this is a property
        // the aHash scheme costs us and the local cache no longer survives on
        // its own. No registry entry is affected (every one is 128 or 256, and
        // sizes up to 4 hash whole), so refusing costs nothing today and keeps
        // an embedder from reaching the collision by hand.
        if self.enable_prefix_caching && !block_hash::matches_max(model.page_size) {
            return Err(format!(
                "enable_prefix_caching needs a page size that aHash hashes whole \
                 for '{}': {} leaves {} token(s) of every page unhashed, so two \
                 different pages can share one page key and a prefix hit would \
                 serve another prefix's KV; use a multiple of 4 (or at most 4)",
                model.name,
                model.page_size,
                model.page_size % 4,
            ));
        }

        self.validate_indexer_inputs(model)?;

        self.validate_state_pool_features(model, spec_state_rollback, state_prefix_match)?;

        let n_devices = self.effective_device_ordinals().len().max(1);

        // The registry asserts these for its own entries; embedders build
        // `ModelParams` by hand and reach the executor without passing through
        // it. Each of these three states runs and then fails somewhere less
        // legible: buffers allocated but never wired, a panic on the first
        // update, or a panic during sizing.

        self.validate_vision_device_admission(model, n_devices)?;

        // An M-RoPE vision family without the position input would admit
        // images and then lay out every post-image token at the wrong rope
        // position — fluent, wrong output nothing downstream detects. The
        // input is absent exactly when the export's slot map does not
        // declare it, so this gates on the MEF actually being served.
        if !self.vision_mef_path.is_empty()
            && model.vision_family.requires_mrope()
            && !model.decoder_position_ids_active()
        {
            return Err(format!(
                "the in-engine vision path (vision_mef_path) for '{}' requires \
                 the M-RoPE position input, which this MEF does not declare; \
                 re-export the language MEF from a build that wires M-RoPE \
                 positions, or drop --vision-mef-path",
                model.name,
            ));
        }

        // `q_heads_per_device` asserts the split divides, and it is first
        // called while building metadata for the FIRST REQUEST -- so an
        // unshardable count boots cleanly and then aborts the process once
        // traffic arrives. Refuse it at startup instead.
        for (g, kv) in model.kv_cache_configs.iter().enumerate() {
            if let Some(q) = kv.num_q_heads()
                && !q.is_multiple_of(n_devices)
            {
                return Err(format!(
                    "model '{}' KV group {g} declares {q} query heads, which do not \
                     divide across {n_devices} devices; the MLA dispatch heuristic \
                     shards them per device and no kernel accepts an uneven split",
                    model.name,
                ));
            }
        }

        Self::validate_kv_page_addressing(model)?;

        // The plan's own check pairs its pool leaves with the model's pool and
        // sizes each against it, so only the registry's layer count remains.
        let declares_pool = model.declares(engine_batch::Field::Pool);
        if !model.recurrent_leaves.is_empty() {
            return Self::validate_recurrent_leaves(model, n_devices, declares_pool);
        }
        let reserved_layers = model.input_slots.state_pool.map(|slots| slots.num_layers);
        match (&model.state_pool, declares_pool) {
            (Some(geometry), true) => {
                geometry.validate().map_err(|e| {
                    format!("model '{}' declares an invalid state pool: {e}", model.name)
                })?;
                if let Some(layers) = reserved_layers
                    && layers != geometry.num_layers
                {
                    return Err(format!(
                        "model '{}' declares a {}-layer state pool but reserves slots \
                         for {}; the executor wires one buffer pair per layer, so a \
                         mismatch runs off the end of the map",
                        model.name, geometry.num_layers, layers,
                    ));
                }
                if !geometry.conv_dim.is_multiple_of(n_devices)
                    || !geometry.num_heads.is_multiple_of(n_devices)
                {
                    return Err(format!(
                        "model '{}' has a state pool ({} conv channels, {} heads) that \
                         does not divide across {n_devices} devices; the pools follow \
                         the head split, so every width must shard evenly",
                        model.name, geometry.conv_dim, geometry.num_heads,
                    ));
                }
            }
            (Some(_), false) => {
                return Err(format!(
                    "model '{}' declares state-pool geometry but no state-pool input \
                     slots; the buffers would be allocated and never wired",
                    model.name,
                ));
            }
            (None, true) => {
                return Err(format!(
                    "model '{}' reserves state-pool input slots but declares no \
                     geometry; nothing allocates the buffers those slots name",
                    model.name,
                ));
            }
            (None, false) => {}
        }

        Ok(())
    }

    /// The declared-leaves half of the pool check in
    /// [`Self::validate_for_model_with`]: each leaf is well formed and shards
    /// evenly, and the graph reads one pool and row-id pair per leaf.
    ///
    /// # Errors
    /// Names the model and the first disagreement.
    fn validate_recurrent_leaves(
        model: &ModelParams,
        n_devices: usize,
        declares_pool: bool,
    ) -> Result<(), String> {
        let name = &model.name;
        if model.state_pool.is_some() {
            return Err(format!(
                "model '{name}' declares both a conv and state pool and recurrent leaves; \
                 its coupled leaves are one or the other",
            ));
        }
        if !declares_pool {
            return Err(format!(
                "model '{name}' declares recurrent leaves but no state-pool input slots; \
                 the leaves would be allocated and never wired",
            ));
        }
        for (i, leaf) in model.recurrent_leaves.iter().enumerate() {
            leaf.validate()
                .map_err(|e| format!("model '{name}' recurrent leaf {}: {e}", leaf.id))?;
            // The KV spec names each leaf's pool by its id, so a repeat would
            // otherwise surface only at boot, without the model's name.
            if model.recurrent_leaves[..i].iter().any(|l| l.id == leaf.id) {
                return Err(format!(
                    "model '{name}' declares recurrent leaf {} twice",
                    leaf.id,
                ));
            }
            leaf.check_split(n_devices)
                .map_err(|e| format!("model '{name}' recurrent {e}"))?;
        }
        // A conv and state layout with the same leaf count would pass a count
        // check, then trip the input map's conv layer-count assert at boot.
        let want = StatePoolLayout::PooledLeaves {
            leaves: model.recurrent_leaves.len(),
        };
        if let Some(layout) = model.input_slots.state_pool.map(|s| s.layout)
            && layout != want
        {
            return Err(format!(
                "model '{name}' declares recurrent leaves, so its input slots must be \
                 {want:?}, not {layout:?}",
            ));
        }
        Ok(())
    }

    /// Every size site (`slots_per_page`, both byte formulas, the allocation
    /// shape) divides the page by `tokens_per_slot`, and the kernels address
    /// a slot as `pos / tokens_per_slot`. A page size that does not divide by
    /// it leaves a fractional slot at the page tail; the registry asserts this
    /// for its own entries, so this is the embedder path's copy of the same
    /// gate.
    ///
    /// # Errors
    /// Names the model, the page size and the group's refusal.
    fn validate_kv_page_addressing(model: &ModelParams) -> Result<(), String> {
        for kv in &model.kv_cache_configs {
            kv.validate_for_page_size(model.page_size)
                .map_err(|e| format!("model '{}' KV group: {e}", model.name))?;
        }
        Ok(())
    }

    /// The set of accelerator device ids to register: the explicit
    /// [`Self::device_ordinals`] when non-empty (fully overriding
    /// `gpu_ordinal`), otherwise the single-device default `[gpu_ordinal]`.
    /// Element 0 is Mach's host-side primary deref target; the list order also
    /// binds per-device input slots positionally (`base + d` → `gpus[d]`), so it
    /// must follow the MEF's exported device order (see the
    /// [`Self::device_ordinals`] docs).
    #[must_use]
    pub fn effective_device_ordinals(&self) -> Vec<usize> {
        if self.device_ordinals.is_empty() {
            vec![self.gpu_ordinal]
        } else {
            self.device_ordinals.clone()
        }
    }

    /// Device count when more than one accelerator is registered, else `None`.
    ///
    /// The device-major input-slot expansion a `>1`-device (tensor-parallel)
    /// graph needs is in place, but no model's TP slot ABI has been verified
    /// end-to-end against a real TP graph and no `servable` TP registry entry
    /// exists. The serve gate rejects `>1` fail-fast until an activation PR lands
    /// a verified TP model.
    #[must_use]
    pub fn multi_device_unsupported(&self) -> Option<usize> {
        let n = self.effective_device_ordinals().len();
        (n > 1).then_some(n)
    }

    /// Device-0 bytes vision needs free on a boot that does not measure it: the
    /// encoder's activations when the operator sets
    /// [`Self::vision_encoder_reserve_bytes`] (no default: such a boot runs
    /// the encoder inside the ledger's margin and the utilization headroom)
    /// plus the pull landing ([`Self::vision_landing_bytes`]). Zero on a text
    /// engine, under the same condition the executor loads the encoder, so
    /// the reserve and the encoder appear together. A measuring boot claims
    /// neither: its vision warmup measures the encoder's peak, and the
    /// landing is allocated before every measured shape, which counts it.
    #[must_use]
    pub fn unmeasured_vision_reserve_bytes(&self) -> usize {
        if self.vision_mef_path.is_empty() {
            return 0;
        }
        self.vision_encoder_reserve_bytes.unwrap_or(0) + self.vision_landing_bytes
    }

    /// Validates speculative-decoding runtime invariants shared by binaries and
    /// embedders.
    ///
    /// # Errors
    /// Returns [`SpecCompatibilityError`] when a config combination is known to
    /// silently fall back, lose engagement, or hit a runtime failure in the
    /// current v1 implementation.
    pub fn validate_spec_compatibility(
        &self,
        model: &ModelParams,
        options: SpecCompatibilityOptions,
    ) -> Result<(), SpecCompatibilityError> {
        // Resolution reads and hashes the MEF, so a non-spec boot returns
        // before it.
        if !self.spec.enabled {
            return match self.synthetic_acceptance_length {
                Some(_) => Err(SpecCompatibilityError::SyntheticAcceptanceWithoutSpec),
                None => Ok(()),
            };
        }
        let mef = self.spec_mef_capabilities();
        self.validate_synthetic_acceptance(&mef)?;
        // The RESOLVED verdict, not the raw env flag: a set env var whose MEF
        // declares greedy acceptance serves no sampled rows.
        let sampled_rows = self.sampled_rows(model, &mef);
        self.validate_spec_compatibility_with(model, options, sampled_rows)
    }

    /// Checks `--synthetic-acceptance-length` against the length the fused
    /// spec MEF's sidecar records ([`check_synthetic_acceptance`]). Spec must
    /// be on.
    ///
    /// # Errors
    /// A length outside `[1, k + 1]`, a narrowing verify width, a sidecar it
    /// does not match, or a sidecar whose record does not parse.
    pub fn validate_synthetic_acceptance(
        &self,
        mef: &SpecMefCapabilities,
    ) -> Result<(), SpecCompatibilityError> {
        let recorded = mef
            .synthetic_acceptance_length
            .clone()
            .map_err(SpecCompatibilityError::SyntheticAcceptanceUnparsed)?;
        check_synthetic_acceptance(
            SyntheticAcceptance {
                requested: self.synthetic_acceptance_length,
                recorded,
                k: self.spec.k,
                // A served mixed width below K is refused by
                // `validate_mixed_width` already.
                narrows_verify: self.narrows_decode_verify(),
                record: SyntheticAcceptanceRecord::SpecMefSidecar,
            },
            &mef.spec_mef_path,
        )
    }

    /// Whether the fused graph serves sampled rows: the MEF record grants
    /// them and the registry's drafter can draft for them.
    fn sampled_rows(&self, model: &ModelParams, mef: &SpecMefCapabilities) -> bool {
        self.spec.enabled
            && mef.samples_rows()
            && crate::model_registry::spec_drafter(&model.name, self.spec.algorithm)
                .is_none_or(|d| d.supports_nongreedy)
    }

    /// Whether speculative decoding runs the Gemma MTP adapter: a
    /// [`MtpDrafter::Generic`](crate::model_registry::MtpDrafter::Generic)
    /// drafter on a model that rolls back no recurrent state. Its fused graph
    /// serves every forward, image rows included.
    #[must_use]
    pub fn loads_gemma_mtp(&self, model: &ModelParams) -> bool {
        self.spec.enabled
            && self.spec.algorithm == SpecAlgorithm::Mtp
            && !crate::model_registry::supports_spec_state_rollback(&model.name)
            && model.mtp_drafter == crate::model_registry::MtpDrafter::Generic
    }

    /// Whether the speculative engine feeds one cache-length buffer per device
    /// for every KV group (the shared-cache overlap feed): a data-parallel M3
    /// `DSpark` load.
    #[must_use]
    pub fn shares_spec_cache_lengths(&self, model: &ModelParams) -> bool {
        self.spec_capabilities(model).backend()
            == crate::model_registry::SpecBackend::MiniMaxM3Dspark
            && model.data_parallel_degree() > 1
    }

    /// Whether the drafter's weights come from `--spec-model-path`. A
    /// self-draft model's MTP adapter loads `mtp.*` from the target checkpoint
    /// and never reads the path, so requiring it would make spec need a dummy
    /// argument that names nothing. The exemption is MTP's alone: every other
    /// algorithm's drafter is a separate checkpoint.
    #[must_use]
    pub fn needs_spec_model_path(&self, model: &ModelParams) -> bool {
        !(self.spec.algorithm == SpecAlgorithm::Mtp
            && crate::model_registry::spec_draft_is_in_checkpoint(&model.name))
    }

    /// The forward MEF whose symmetric EP buffers `--ep-init-mef` must
    /// initialize, for [`check_ep_init_binding`].
    ///
    /// A spec boot runs every forward on its fused graph, which sizes those
    /// buffers for its own draft dispatch, so its EP-init comes from the
    /// spec export; a plain boot binds the model MEF.
    #[must_use]
    pub fn ep_init_forward_mef_path(&self) -> &str {
        self.forward_mef_path()
    }

    /// The MEF that serves every forward: the model MEF, or the fused spec
    /// MEF on a spec boot, which loads no base MEF and leaves `model_path`
    /// empty.
    #[must_use]
    pub fn forward_mef_path(&self) -> &str {
        if self.executable_load().loads_base() {
            &self.model_path
        } else {
            &self.spec.spec_mef_path
        }
    }

    /// Whether this boot captures under expert parallelism at DP1
    /// ([`captures_ep_decode_at_dp1`]), which exempts it from the EP capture
    /// gates. The overlap allowlist qualifies plain decode only: a spec boot's
    /// verify steps under `--overlap` were never compared against sync, so the
    /// gates keep refusing (or relaxing) them.
    fn captures_ep_decode_at_dp1_here(&self, model: &ModelParams) -> bool {
        captures_ep_decode_at_dp1(model)
            && (!self.overlap_enabled
                || (!self.spec.enabled && captures_ep_decode_with_overlap(model)))
    }

    /// Validates deferred overlap admission against the initialized executor.
    ///
    /// `DFlash` adapters differ in whether they implement device feedback. The
    /// loaded adapter and helper geometry, rather than the algorithm alone,
    /// determine whether the requested overlap can run.
    ///
    /// # Errors
    /// Returns [`SpecCompatibilityError::DflashOverlapHelpersMissing`] when the
    /// loaded path cannot overlap.
    pub fn validate_spec_overlap_capability(
        &self,
        overlap_capable: bool,
    ) -> Result<(), SpecCompatibilityError> {
        // A defaulted overlap the adapter cannot run leaves its steps
        // synchronous, as the driver loop does for any overlap it cannot run.
        if self.spec.enabled
            && self.overlap_enabled
            && !self.overlap_defaulted
            && matches!(
                self.spec.algorithm,
                SpecAlgorithm::Dflash | SpecAlgorithm::Dflash2
            )
            && !overlap_capable
        {
            return Err(SpecCompatibilityError::DflashOverlapHelpersMissing);
        }
        Ok(())
    }

    /// `sampled_rows` is injected (rather than resolved from the env here) so
    /// tests can exercise the combination without process-global env races.
    fn validate_spec_compatibility_with(
        &self,
        model: &ModelParams,
        options: SpecCompatibilityOptions,
        sampled_rows: bool,
    ) -> Result<(), SpecCompatibilityError> {
        if !self.spec.enabled {
            return Ok(());
        }
        if self.spec.k == 0 {
            return Err(SpecCompatibilityError::ZeroSpeculativeTokens);
        }
        // Spec plus vision is not refused here: `validate_executable_load`
        // refuses a vision MEF beside a graph that takes no image embeddings,
        // and the Qwen MTP load refuses a spec MEF without the M-RoPE
        // positions tail. M3.1 DSpark capture is implemented (keyed on the
        // batch's dispatch records, replay gated on the lagged KV reach), and
        // so is the block adapter's, per replica at every degree, so no
        // combination of those
        // with `--device-graph-capture` is refused here either.
        self.validate_spec_backend(model, options, sampled_rows)?;
        let narrow_supported = crate::model_registry::spec_draft_supports_narrow_verify(
            &model.name,
            self.spec.algorithm,
        );
        let mixed_verify = self.mixed_verify_in_effect(model);
        self.validate_mixed_width(model, mixed_verify)?;
        self.validate_verify_width_schedule(model, narrow_supported)?;
        self.validate_adaptive_width(model, narrow_supported)?;
        // A per-row export at full budget pays its graph's cost every step
        // and can narrow nothing, so the boot names the mismatch.
        if self.per_row_verify_in_effect() {
            if !self.narrows_decode_verify() {
                return Err(SpecCompatibilityError::PerRowVerifyWithoutNarrowing);
            }
            // A floor above every reachable widest-replica row count leaves
            // the width list just as inert.
            let degree = model.data_parallel_degree();
            if !self.narrows_decode_verify_at_reachable_rows(degree) {
                return Err(SpecCompatibilityError::PerRowVerifyFloorAboveReach {
                    floor: self.adaptive_width_floor(),
                    widest_replica_rows: self.max_batch_size.div_ceil(degree.max(1)),
                });
            }
            // A mixed step runs at K while a prompt row keeps no verify
            // slot, so the packed count falls short of the step's budget.
            if mixed_verify {
                return Err(SpecCompatibilityError::PerRowVerifyWithMixedVerify {
                    model_name: model.name.clone(),
                });
            }
        }
        // Last, so every more specific refusal above keeps its own message.
        // `QwenMtpSpecStepExecutor` wires the pooled tail the fused spec graph
        // declares (one buffer per region per device plus the row-id tables),
        // so a per-layer base export is the mismatch now: the adapter's
        // whole-pool accessors would assert against it mid-init. Refuse
        // instead.
        if model
            .input_slots
            .state_pool
            .is_some_and(|slots| !slots.is_pooled())
        {
            return Err(SpecCompatibilityError::StatePoolLayoutUnsupported {
                model_name: model.name.clone(),
            });
        }
        // The env opt-in lifts the refusal for any model, whose mixed batches
        // then run context steps; mixed verify lifts it where it is in effect.
        if options.enable_in_flight_batching
            && !spec_allow_in_flight_from_env()
            && !self.mixed_verify_in_effect(model)
        {
            return Err(SpecCompatibilityError::InFlightBatchingEnabled);
        }
        // Last, because every refusal above keeps its own more specific
        // message: the flag names a capability the entry declares or the
        // boot is refused. An entry without it would otherwise run with
        // mixed batching silently off — the scheduler never forms a mixed
        // batch without `mixed_verify_in_effect` — which is exactly the
        // silently-ignored unsupported flag a boot must fail loudly on.
        if self.enable_spec_decode_mixed_batches && !self.mixed_verify_in_effect(model) {
            return Err(SpecCompatibilityError::MixedVerifyUnsupported {
                model_name: model.name.clone(),
            });
        }
        Ok(())
    }

    /// Drafts a mixed verify step verifies.
    #[must_use]
    pub fn spec_mixed_width(&self) -> usize {
        self.num_speculative_tokens_mixed_batch
            .unwrap_or(self.spec.k)
    }

    /// Drafts a decode verify step verifies at `per_replica_rows`: the
    /// `--num-speculative-tokens-per-batch-size` width, else K.
    #[must_use]
    pub fn decode_verify_width(&self, per_replica_rows: usize) -> usize {
        self.num_speculative_tokens_per_batch_size
            .as_ref()
            .map_or(self.spec.k, |schedule| schedule.width_for(per_replica_rows))
    }

    /// The smallest widest-replica row count that may verify below K; 1 is
    /// no floor.
    #[must_use]
    pub fn adaptive_width_floor(&self) -> usize {
        self.adaptive_speculative_min_batch_size.unwrap_or(1)
    }

    /// The cache length the boot's adaptive-width cost replays run at,
    /// before each graph clamps it to its own capture length.
    #[must_use]
    pub fn adaptive_cost_context_length(&self) -> usize {
        self.adaptive_speculative_cost_context_length
            .unwrap_or(DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH)
    }

    /// The widths a decode verify step at `per_replica_rows` may run;
    /// boot capture builds a graph for each.
    #[must_use]
    pub fn allowed_decode_verify_widths(&self, per_replica_rows: usize) -> Vec<usize> {
        match &self.spec.adaptive_widths {
            Some(widths) if per_replica_rows >= self.adaptive_width_floor() => widths.clone(),
            _ => vec![self.decode_verify_width(per_replica_rows)],
        }
    }

    /// Whether any decode batch size verifies fewer drafts than K.
    #[must_use]
    pub fn narrows_decode_verify(&self) -> bool {
        crate::verify_width::narrows_below_k(
            self.num_speculative_tokens_per_batch_size.as_ref(),
            self.spec.adaptive_widths.as_deref(),
            self.spec.k,
        )
    }

    /// Whether a reachable widest-replica row count sees a width below K.
    /// [`Self::narrows_decode_verify`] reads the flags alone; this applies the
    /// adaptive floor, so a floor above every reachable count answers no. One
    /// replica holds at most `ceil(max_batch_size / degree)` rows.
    #[must_use]
    fn narrows_decode_verify_at_reachable_rows(&self, data_parallel_degree: usize) -> bool {
        let widest_rows = self.max_batch_size.div_ceil(data_parallel_degree.max(1));
        (1..=widest_rows).any(|rows| {
            self.allowed_decode_verify_widths(rows)
                .into_iter()
                .any(|width| width < self.spec.k)
        })
    }

    /// Whether the spec MEF verifies a per-row prefix of the drafts. The boot pairing
    /// has already refused a per-row MEF the drafter cannot serve.
    #[must_use]
    pub fn per_row_verify_in_effect(&self) -> bool {
        self.spec.enabled
            && self
                .spec_mef_capabilities()
                .confidence_outputs
                .verify_lengths
    }

    /// Checks every scheduled width is in `1..=k`, and below `k` only with
    /// `narrow_supported`: no registry drafter skips its forward, so a width
    /// of 0, which the artifact boot serves, is out of range here. Takes the
    /// capability as an argument so a test needs no registered model.
    fn validate_verify_width_schedule(
        &self,
        model: &ModelParams,
        narrow_supported: bool,
    ) -> Result<(), SpecCompatibilityError> {
        let Some(schedule) = &self.num_speculative_tokens_per_batch_size else {
            return Ok(());
        };
        let k = self.spec.k;
        if let Some(width) = [schedule.min_width(), schedule.max_width()]
            .into_iter()
            .find(|width| !(1..=k).contains(width))
        {
            return Err(SpecCompatibilityError::VerifyWidthOutOfRange { width, k });
        }
        if schedule.min_width() < k && !narrow_supported {
            return Err(SpecCompatibilityError::VerifyWidthUnsupported {
                width: schedule.min_width(),
                k,
                model_name: model.name.clone(),
            });
        }
        Ok(())
    }

    /// Checks the adaptive flags name a list, do not combine with the static
    /// schedule, and verify below K only with `narrow_supported`.
    fn validate_adaptive_width(
        &self,
        model: &ModelParams,
        narrow_supported: bool,
    ) -> Result<(), SpecCompatibilityError> {
        crate::verify_width::validate_ladder(
            self.spec.adaptive_widths.as_deref(),
            self.adaptive_speculative_min_batch_size,
            self.spec.k,
        )
        .map_err(|error| match error {
            crate::verify_width::LadderError::FloorWithoutWidths => {
                SpecCompatibilityError::AdaptiveFloorWithoutWidths { k: self.spec.k }
            }
            crate::verify_width::LadderError::FloorZero => {
                SpecCompatibilityError::AdaptiveFloorZero
            }
            crate::verify_width::LadderError::NotAscendingToK => {
                SpecCompatibilityError::AdaptiveWidthsNotAscendingToK { k: self.spec.k }
            }
        })?;
        let Some(widths) = &self.spec.adaptive_widths else {
            return Ok(());
        };
        if let Some(length) = self.adaptive_speculative_cost_context_length
            && !(1..=self.max_seq_len).contains(&length)
        {
            return Err(SpecCompatibilityError::AdaptiveCostLengthOutOfRange {
                length,
                max_length: self.max_seq_len,
            });
        }
        if self.num_speculative_tokens_per_batch_size.is_some() {
            return Err(SpecCompatibilityError::AdaptiveWidthWithSchedule);
        }
        if widths[0] < self.spec.k && !narrow_supported {
            return Err(SpecCompatibilityError::VerifyWidthUnsupported {
                width: widths[0],
                k: self.spec.k,
                model_name: model.name.clone(),
            });
        }
        // The choice compares boot-timed replay costs, which only a capture
        // sweep produces; without capture every step keeps K.
        if widths[0] < self.spec.k && !self.enable_graph_capture {
            return Err(SpecCompatibilityError::AdaptiveWidthWithoutCapture);
        }
        Ok(())
    }

    /// Checks the mixed width a registry boot verifies is `k`: in `1..=k` and not below it. Takes
    /// `mixed_verify` as an argument so a test needs no registered model.
    fn validate_mixed_width(
        &self,
        model: &ModelParams,
        mixed_verify: bool,
    ) -> Result<(), SpecCompatibilityError> {
        let Some(mixed) = self.num_speculative_tokens_mixed_batch else {
            return Ok(());
        };
        if !mixed_verify {
            return Ok(());
        }
        if !(1..=self.spec.k).contains(&mixed) {
            return Err(SpecCompatibilityError::MixedWidthOutOfRange {
                mixed,
                k: self.spec.k,
            });
        }
        if mixed < self.spec.k {
            return Err(SpecCompatibilityError::MixedWidthUnsupported {
                mixed,
                k: self.spec.k,
                model_name: model.name.clone(),
            });
        }
        Ok(())
    }

    /// Whether mixed prefill+decode batches verify drafts: spec on, the flag
    /// set, and the model's registry entry listing the selected algorithm in
    /// `spec_mixed_verify`.
    #[must_use]
    pub fn mixed_verify_in_effect(&self, model: &ModelParams) -> bool {
        self.spec.enabled
            && self.enable_spec_decode_mixed_batches
            && model.spec_mixed_verify.contains(&self.spec.algorithm)
    }

    /// The backend-facing half of [`Self::validate_spec_compatibility_with`]:
    /// registry algorithm admission, DFlash2/DSpark eager-only paths, KV
    /// groups, greedy-only default. Split so the fused validator stays under
    /// clippy's 100-line budget; early returns keep refusal reasons distinct.
    fn validate_spec_backend(
        &self,
        model: &ModelParams,
        options: SpecCompatibilityOptions,
        sampled_rows: bool,
    ) -> Result<(), SpecCompatibilityError> {
        // Unregistered ids (embedder-built ModelParams) keep the historical
        // expectation both shipped fused MTP MEFs share.
        const LEGACY_MTP_KV_GROUPS: usize = 2;
        // The registry is the first of the three algorithm statements
        // (registry, CLI selection, MEF sidecar) to be checked; the
        // sidecar is checked by the binaries via `check_spec_mef_sidecar`.
        if !crate::model_registry::model_supports_spec_algorithm(&model.name, self.spec.algorithm) {
            return Err(SpecCompatibilityError::AlgorithmUnsupported {
                model_name: model.name.clone(),
                algorithm: self.spec.algorithm,
            });
        }
        // A drafter's registry-declared capabilities gate the boot, never
        // its backend's name — an admission flip leaves every capability
        // gate exactly where it is; the pending refusal alone is what it
        // lifts. A boot that silently skipped speculation would serve at
        // the target's speed under a spec flag.
        if let Some(drafter) = crate::model_registry::spec_drafter(&model.name, self.spec.algorithm)
        {
            // A drafter whose block slots draft at fixed positions serves
            // its trained width alone: the graph verifies `1 + K` rows
            // whatever K names, and a K off the trained width drafts and
            // verifies positions the drafter never saw.
            if drafter.pins_k_to_block && self.spec.k != drafter.block_size {
                return Err(SpecCompatibilityError::BlockWidthPinned {
                    model_name: model.name.clone(),
                    k: self.spec.k,
                    block: drafter.block_size,
                });
            }
            admit_runtime_pending_backend(model, drafter)?;
        }
        if self.spec.algorithm == SpecAlgorithm::Mtp
            && model.mtp_drafter == crate::model_registry::MtpDrafter::None
        {
            return Err(SpecCompatibilityError::MtpDrafterMissing {
                model_name: model.name.clone(),
            });
        }
        if self.spec.algorithm == SpecAlgorithm::Dflash
            && self.overlap_enabled
            && options.spec_overlap_support != SpecOverlapSupport::DeviceFeed
        {
            return Err(SpecCompatibilityError::DflashOverlapUnsupported);
        }
        if self.spec.algorithm == SpecAlgorithm::Dspark
            && self.overlap_enabled
            && options.spec_overlap_support != SpecOverlapSupport::DeviceFeed
        {
            return Err(SpecCompatibilityError::DsparkOverlapUnsupported);
        }
        // dKV with a drafter is no longer refused here: the store hash
        // (kv_config_hash v5) folds the model, target-checkpoint and drafter
        // identity, so a restart on a revised drafter or target rekeys the
        // share instead of restoring stale KV. The coverage is every
        // drafter's whose context KV rides the store: a boot the tier
        // attaches on is refused by `validate_spec_drafter_files` without
        // the sidecar drafter record, as is every boot of a Block drafter
        // (its constants bake into the MEF, dKV or not), while the other
        // recording backends warn and serve on a boot the tier skips. The
        // target term folds the recorded registry (names, dtypes, shapes,
        // devices) beside the resident MEF's binding hash, so a re-exported
        // target MEF whose bytes moved — a graph change, a compiler bump —
        // rekeys, and a pure recompile rekeys with it; the checkpoint's own
        // weight files are never hashed at boot, so a value-only revision at
        // unchanged layout — a fine-tune at identical shapes — stays
        // undistinguished, re-export or no.
        if self.spec.spec_model_path.is_empty() && self.needs_spec_model_path(model) {
            return Err(SpecCompatibilityError::MissingSpecModelPath);
        }
        if self.spec.spec_mef_path.is_empty() {
            return Err(SpecCompatibilityError::MissingSpecMefPath);
        }
        // Model-driven: the base graph's groups plus the appended draft
        // group, when the algorithm adds one (`spec_draft_kv_group`), plus the
        // scales group each packed NVFP4 group brings
        // ([`ModelParams::pack_kv_cache_fp4`]).
        let packed = model
            .kv_cache_configs
            .iter()
            .filter(|kv| kv.is_packed_fp4())
            .count();
        let expected =
            crate::model_registry::expected_spec_kv_groups(&model.name, self.spec.algorithm)
                .unwrap_or(LEGACY_MTP_KV_GROUPS)
                + packed;
        if model.kv_cache_configs.len() != expected {
            return Err(SpecCompatibilityError::UnsupportedKvGroupCount {
                model_name: model.name.clone(),
                expected,
                got: model.kv_cache_configs.len(),
            });
        }
        // A sampled engine default the graph cannot serve is refused here;
        // admission refuses a request that asks for one. Other adapter
        // assumptions — single data_parallel_splits, in_thinking_phase=false —
        // have no config knob to violate today (no data-parallelism knob, so
        // tensor parallelism still keeps one split; no thinking mode), so they
        // stay internal invariants.
        if self.sampler.temperature != 0.0 && !sampled_rows {
            return Err(SpecCompatibilityError::NonGreedySamplingUnsupported {
                temperature: self.sampler.temperature,
            });
        }
        if self.sampler.min_p > 0.0 {
            return Err(SpecCompatibilityError::MinPUnsupported {
                min_p: self.sampler.min_p,
            });
        }
        Ok(())
    }
}

/// Reason expert-parallel serving is not supported for the current engine
/// setup (`max/mach/docs/expert-parallelism.md`, contract 4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EpCompatibilityError {
    /// `--ep` was set for a model whose registry entry is not `ep_servable`.
    ModelNotEpServable { model_name: String },
    /// The model's input map declares the EP extra-input tail, but `--ep` was
    /// not set. The MEF cannot be driven without the handshake + EP inputs,
    /// so serving it non-EP would fail at dispatch with an arity mismatch.
    ModelRequiresEp { model_name: String },
    /// `--ep` is set and the model is EP-servable, but its input map declares
    /// only one half of the EP tail (counters xor pointers). ep-init consumes
    /// the counters and the forward reads both halves, so a partial tail would
    /// abort later in the executor.
    IncompleteEpTail { model_name: String },
    /// `--ep` requires the ep-init handshake MEF ([`Config::ep_init_mef_path`]).
    MissingEpInitMefPath,
    /// EP degree equals the registered device count; a single device has no
    /// experts to exchange (`ep_size` 1 is "EP off" in MAX).
    MultiDeviceRequired { n_devices: usize },
    /// Overlap's launch chain replaces exactly ONE input by name -- the
    /// decode-token slot -- with the realize helper's on-device output. That
    /// is complete only for a model whose token input is shared across
    /// devices; a per-device one would leave every rank but 0 reading the
    /// stale host placeholder.
    OverlapPerDeviceTokens,
    /// Spec (fused MTP) + EP is unvalidated (phase S5+ of the design).
    SpecUnsupported,
    /// Device graph capture + EP is unvalidated; the bring-up architecture
    /// (Qwen3-MoE) declares `supports_device_graph_capture=False` in MAX.
    GraphCaptureUnsupported,
    /// DP runtime features requiring replica-aware ownership are refused.
    DataParallelUnsupported { reason: &'static str },
}

impl std::fmt::Display for EpCompatibilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DataParallelUnsupported { reason } => f.write_str(reason),
            Self::ModelNotEpServable { model_name } => write!(
                f,
                "model '{model_name}' is not registered as expert-parallel servable",
            ),
            Self::ModelRequiresEp { model_name } => write!(
                f,
                "model '{model_name}' declares expert-parallel inputs and can only be served with --ep",
            ),
            Self::IncompleteEpTail { model_name } => write!(
                f,
                "model '{model_name}' declares an incomplete expert-parallel input tail (needs both atomic counters and pointer tensors)",
            ),
            Self::MissingEpInitMefPath => {
                f.write_str("--ep requires --ep-init-mef (exported by gen_mef --ep-size)")
            }
            Self::MultiDeviceRequired { n_devices } => write!(
                f,
                "--ep requires at least 2 registered devices (EP degree == device count); got {n_devices}",
            ),
            Self::OverlapPerDeviceTokens => f.write_str(
                "--overlap requires a model with a shared (Single) token input: \
                 the overlap chain feeds only that slot, so a per-device token \
                 input would leave ranks 1.. reading a stale placeholder",
            ),
            Self::SpecUnsupported => {
                f.write_str("--ep cannot be combined with speculative decoding (unvalidated)")
            }
            Self::GraphCaptureUnsupported => {
                f.write_str("--ep cannot be combined with graph capture (unvalidated)")
            }
        }
    }
}

impl std::error::Error for EpCompatibilityError {}

impl Config {
    /// Validates expert-parallel runtime invariants shared by binaries and
    /// embedders; the EP analogue of [`Self::validate_spec_compatibility`].
    /// Also fires with `ep_enabled == false` when the model's input map
    /// declares EP inputs (such a MEF cannot be driven without them).
    ///
    /// # Errors
    /// See [`EpCompatibilityError`].
    #[allow(clippy::too_many_lines)] // one linear pass over the EP/DP gate order
    pub fn validate_ep_compatibility(
        &self,
        model: &ModelParams,
    ) -> Result<(), EpCompatibilityError> {
        let has_counters = model.declares(engine_batch::Field::AtomicCounters);
        let has_pointers = model.declares(engine_batch::Field::SendBufPtrs);
        if !self.ep_enabled {
            // Either half of the tail means the MEF can only be driven under --ep.
            if has_counters || has_pointers {
                return Err(EpCompatibilityError::ModelRequiresEp {
                    model_name: model.name.clone(),
                });
            }
            return Ok(());
        }
        if !crate::model_registry::is_ep_servable(&model.name) {
            return Err(EpCompatibilityError::ModelNotEpServable {
                model_name: model.name.clone(),
            });
        }
        // The forward reads both halves and ep-init needs the counters, so a
        // partial tail aborts later in the executor — reject it here instead.
        if !(has_counters && has_pointers) {
            return Err(EpCompatibilityError::IncompleteEpTail {
                model_name: model.name.clone(),
            });
        }
        let n_devices = self.effective_device_ordinals().len();
        if n_devices < 2 {
            return Err(EpCompatibilityError::MultiDeviceRequired { n_devices });
        }
        // The M3.1 DSpark registry entry captures only through its fused spec
        // graph; its base MEF's plain decode capture is unqualified.
        let minimax_m3_dspark_without_spec = is_minimax_m3_dspark(model, SpecAlgorithm::Dspark)
            && !(self.spec.enabled && self.spec.algorithm == SpecAlgorithm::Dspark);
        if model.data_parallel_degree() > 1 {
            // The EP data-parallel layouts are fixed at eight devices.
            if n_devices != 8 {
                return Err(EpCompatibilityError::DataParallelUnsupported {
                    reason: "EP data parallelism requires exactly eight devices",
                });
            }
            if !self
                .max_batch_size
                .is_multiple_of(model.data_parallel_degree())
            {
                return Err(EpCompatibilityError::DataParallelUnsupported {
                    reason: "DP requires a global max batch size divisible by the replicas",
                });
            }
            // A handle names one replica's devices; matching TP1 replicas
            // keep the exporter and importer at the same per-rank geometry.
            if self.disagg.role.is_some() && n_devices != model.data_parallel_degree() {
                return Err(EpCompatibilityError::DataParallelUnsupported {
                    reason: "data-parallel KV transfers require TP1 replicas, the TP of a \
                             pipeline stage; heterogeneous TP is unsupported",
                });
            }
        }
        // Overlap is fine under EP: the EP counters and pointer tables are
        // engine-lifetime constants wired into the input set, the two
        // forwards are enqueued on one stream so their dispatch/combine cannot
        // interleave, and every per-step per-device input is refreshed per
        // launch. What the chain cannot do is feed a per-device token input
        // -- it replaces one slot by name.
        if let Some(err) = self.overlap_blocker(model) {
            return Err(err);
        }
        if self.spec.enabled && !dspark_serves_under_ep(model, self.spec.algorithm) {
            return Err(EpCompatibilityError::SpecUnsupported);
        }
        let flash_ep_capture = self.captures_ep_decode_at_dp1_here(model);
        if self.enable_graph_capture
            && ((!ep_layout_captures(model) && !flash_ep_capture) || minimax_m3_dspark_without_spec)
        {
            return Err(EpCompatibilityError::GraphCaptureUnsupported);
        }
        if self.ep_init_mef_path.is_empty() {
            return Err(EpCompatibilityError::MissingEpInitMefPath);
        }
        Ok(())
    }

    /// Why the overlap chain cannot run under this config, if it cannot.
    ///
    /// The chain cannot feed a per-device token input -- it replaces one
    /// slot by name -- and models whose per-replica realize feed is not
    /// built must be refused here so the boot names the gap instead of
    /// failing inside the chain.
    fn overlap_blocker(&self, model: &ModelParams) -> Option<EpCompatibilityError> {
        if self.overlap_enabled && model.tokens_per_device() {
            return Some(EpCompatibilityError::OverlapPerDeviceTokens);
        }
        None
    }

    /// Why device graph capture cannot run here, if it cannot.
    ///
    /// The validators reject every one of these outright, which is what a
    /// capture asked for by name deserves. Capture is also the CLI default,
    /// and a default has to step aside rather than refuse to boot — the same
    /// "requested but not operational, fall back" rule the executor already
    /// applies to models whose dispatch record it cannot capture.
    ///
    /// Every MTP spec adapter captures, and so does MiniMax-M3.1's `DSpark`
    /// adapter in its data-parallel EP layouts (keyed on its dispatch records,
    /// replays gated on the lagged KV reach). The spec entries here are about
    /// the drafter, not the model: `DFlash2` replays shapes that move with
    /// the accepted length, and a `DSpark` layout keeps default capture
    /// when its spec capture check clears: through the drafter backend
    /// capturing under EP, the EP capture support flag, or overlap
    /// capture; otherwise the caller steps default capture aside.
    #[must_use]
    pub fn graph_capture_blocker(&self, model: &ModelParams) -> Option<&'static str> {
        let flash_ep_capture = self.captures_ep_decode_at_dp1_here(model);
        if self.ep_enabled && !self.ep_graph_capture_supported && !flash_ep_capture {
            return Some("expert parallelism");
        }
        if self.spec.enabled {
            let captures = crate::model_registry::spec_drafter(&model.name, self.spec.algorithm)
                .is_some_and(|d| d.backend.captures_under_ep());
            if self.spec.algorithm == SpecAlgorithm::Dspark
                && !self.ep_graph_capture_supported
                && !captures
            {
                return Some("the eager-only DSpark spec path");
            }
        }
        None
    }

    /// Turns off a capture this config cannot run, returning the reason so the
    /// caller can log it. Must run before the validators, which reject the
    /// same combinations outright — that is the answer a named capture
    /// deserves, and the wrong one for a default.
    ///
    /// This drops MAIN-MODEL capture with it, so it only ever fires for a
    /// config where capture could not have run anyway.
    pub fn relax_default_graph_capture(
        &mut self,
        model: &ModelParams,
        requested_by_name: bool,
    ) -> Option<&'static str> {
        if !self.enable_graph_capture {
            return None;
        }
        let reason = self.graph_capture_blocker(model)?;
        // A named capture is refused by the validators rather than silently
        // downgraded; only a defaulted one is relaxed here.
        if requested_by_name {
            return None;
        }
        self.enable_graph_capture = false;
        Some(reason)
    }

    /// Rejects overlap switched on without the helper MEFs it loads inside
    /// `Engine::initialize`, where a mistyped path costs a weight upload first.
    /// Spec's paths belong to [`Self::validate_spec_compatibility`], EP's to
    /// [`Self::validate_ep_compatibility`].
    ///
    /// # Errors
    /// [`MissingArtifacts`] naming every path overlap needs and does not have.
    pub fn validate_artifact_paths(&self) -> Result<(), MissingArtifacts> {
        let mut missing = Vec::new();
        // Trimmed like the load sites: whitespace here would still fail at init.
        let mut require = |flag: &'static str, path: &str| {
            if path.trim().is_empty() {
                missing.push(flag);
            }
        };

        if self.overlap_enabled && !self.spec.enabled {
            // Every plain step, eager or captured, is fed through this helper.
            require(
                "--overlap-realize-inplace-mef",
                &self.overlap_realize_inplace_mef_path,
            );
        }
        if self.overlap_enabled && self.spec.enabled {
            require(
                "--overlap-update-cache-lengths-mef",
                &self.overlap_update_cache_lengths_mef_path,
            );
            require(
                "--overlap-realize-drafts-mef",
                &self.overlap_realize_drafts_mef_path,
            );
            require(
                "--overlap-realize-spec-tokens-mef",
                &self.overlap_realize_spec_tokens_mef_path,
            );
            // Captured spec overlap feeds the replay in place; the three
            // functional helpers above cannot, since a replay's input slots
            // are fixed at capture.
            if self.enable_graph_capture {
                require(
                    "--overlap-spec-realize-inplace-mef",
                    &self.overlap_spec_realize_inplace_mef_path,
                );
            }
        }
        if missing.is_empty() {
            Ok(())
        } else {
            Err(MissingArtifacts { missing })
        }
    }

    /// Verifies the resident MEF's `--input-spec` sidecar, when it has one:
    /// the spec MEF on a spec boot, else the base MEF. A missing sidecar goes
    /// unchecked.
    ///
    /// # Errors
    /// An untrustworthy or test-only sidecar, described in full.
    pub fn validate_resident_mef(&self) -> Result<(), String> {
        let resident = if self.executable_load().loads_base() {
            &self.model_path
        } else {
            &self.spec.spec_mef_path
        };
        read_input_spec(resident).map(|_| ())
    }

    /// Resolves the endpoint the external dKV tier attaches over, or why it
    /// does not attach on this boot.
    ///
    /// One predicate for the two decisions that must not drift: the driver's
    /// bring-up, which warns and skips on each reason, and the
    /// record-required gate in [`Self::validate_spec_drafter_files`], which
    /// demands a sidecar `drafter` record only of a boot whose tier can
    /// actually restore stale drafter KV. The tier attaches over the
    /// endpoint only with prefix caching on (the connector keys on the
    /// prefix hash chain), with overlap on or off: both loop shapes drive
    /// dKV's hooks from the same construct, advance and park on one thread.
    /// The `dkv` feature itself is not
    /// part of the predicate: a binary built without it refuses the
    /// endpoint at start-up validation, so a boot that reaches here with
    /// one has the feature.
    ///
    /// # Errors
    /// Each precondition that skips the tier, for the boot log.
    pub fn attached_dkv_endpoint(&self) -> Result<&str, DkvTierSkip> {
        let endpoint = self
            .dkv_endpoint
            .as_deref()
            .ok_or(DkvTierSkip::NoEndpoint)?;
        if !self.enable_prefix_caching {
            return Err(DkvTierSkip::PrefixCachingOff);
        }
        Ok(endpoint)
    }

    /// Checks the drafter on disk under `spec.spec_model_path` against the
    /// one the spec MEF was exported from, whose files its sidecar records.
    /// Hashes the drafter's weights, so it runs after the cheap validators.
    ///
    /// A record the export did write is strict on every boot: a drafter
    /// file that changed since export refuses regardless of dKV. A
    /// record-less one splits by backend: `SpecBackend::Block` refuses
    /// unconditionally: its MEF
    /// bakes the drafter's `config.json` constants (taps, window, V scale,
    /// sink flag), so a record-less export paired with a revised drafter
    /// would serve silently mismatched constants, a hazard with nothing to
    /// do with dKV — while the newly recording `DSpark`/`DFlash2` backends
    /// refuse only once the dKV tier attaches
    /// ([`Self::attached_dkv_endpoint`]) and warn and boot otherwise,
    /// since their record guards the tier's restart alone.
    ///
    /// # Errors
    /// An untrustworthy sidecar, a drafter file that changed since export,
    /// or a record-less sidecar — for `Block` on every boot, for the other
    /// recording backends once the dKV tier attaches.
    pub fn validate_spec_drafter_files(&self, model: &ModelParams) -> Result<(), String> {
        self.validate_spec_drafter_files_with(model, read_input_spec)
    }

    /// [`Self::validate_spec_drafter_files`] over `read_sidecar`, the
    /// verified sidecar reader.
    fn validate_spec_drafter_files_with(
        &self,
        model: &ModelParams,
        read_sidecar: impl Fn(&str) -> Result<Option<serde_json::Value>, String>,
    ) -> Result<(), String> {
        use crate::drafter_provenance::DrafterProvenance;
        if !self.spec.enabled {
            return Ok(());
        }
        // The backends whose exports record the drafter files they read:
        // every registered drafter whose descriptor lists them.
        let descriptor = crate::model_registry::spec_drafter(&model.name, self.spec.algorithm);
        let required: &[&str] = descriptor.map_or(&[], |d| d.drafter_files);
        if required.is_empty() {
            return Ok(());
        }
        let sidecar = read_sidecar(&self.spec.spec_mef_path)?;
        let drafter = match &sidecar {
            Some(parsed) => DrafterProvenance::from_sidecar_opt(parsed)?,
            None => None,
        };
        let Some(drafter) = drafter else {
            // No sidecar at all, or one the export wrote without the
            // record. Block keeps the base strictness and refuses whether
            // or not the tier attaches: its MEF bakes the drafter's
            // `config.json` constants, so a record-less export paired with
            // a revised drafter would serve mismatched taps or window — a
            // hazard dKV never caused. The newly recording DSpark/DFlash2
            // backends refuse only when the tier attaches: their record's
            // one job is keeping a dKV restart from restoring a stale
            // drafter's context KV, so a boot the tier skips has no hazard
            // to refuse — warn and serve, a re-exported MEF still gaining
            // the term.
            let reason = if sidecar.is_some() {
                "the MEF sidecar has no drafter record; re-export it with a \
                 gen_mef that records the drafter's hashes"
                    .to_owned()
            } else {
                format!(
                    "{} has no input-spec sidecar to check its drafter against; \
                     re-export it with gen_mef --input-spec",
                    self.spec.spec_mef_path
                )
            };
            let strict =
                descriptor.is_some_and(|d| d.backend == crate::model_registry::SpecBackend::Block);
            if strict || self.attached_dkv_endpoint().is_ok() {
                return Err(reason);
            }
            tracing::warn!(
                mef = %self.spec.spec_mef_path,
                "{reason}; continuing without the check: the dKV tier does not \
                 attach on this boot, so no stale drafter KV can be restored"
            );
            return Ok(());
        };
        drafter.verify_files(std::path::Path::new(&self.spec.spec_model_path), required)
    }

    /// Rejects only the startup contradiction, where the engine default
    /// guarantees refusals. Per-request temperature is checked per request
    /// (`EngineError::SamplingUnsupported`). A spec boot has no sampler: the
    /// fused graph samples, and [`Self::validate_spec_compatibility`] checks
    /// the default against what it can sample.
    pub fn validate_sampler_compatibility(&self) -> Result<(), SamplerCompatibilityError> {
        if !self.spec.enabled
            && self.sampler.temperature > 0.0
            && self.sampler_source == SamplerSource::HostArgmax
        {
            return Err(SamplerCompatibilityError::NonGreedyWithHostArgmax {
                temperature: self.sampler.temperature,
            });
        }
        Ok(())
    }
}

/// Paths an enabled feature needs and the config does not carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingArtifacts {
    pub missing: Vec<&'static str>,
}

impl std::fmt::Display for MissingArtifacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "missing required artifact path(s): {}",
            self.missing.join(", "),
        )
    }
}

impl std::error::Error for MissingArtifacts {}

// No `Eq`: carries an `f32`, matching `SpecCompatibilityError`.
#[derive(Clone, Debug, PartialEq)]
pub enum SamplerCompatibilityError {
    NonGreedyWithHostArgmax { temperature: f32 },
}

impl std::fmt::Display for SamplerCompatibilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonGreedyWithHostArgmax { temperature } => write!(
                f,
                "--temperature {temperature} needs a sampler MEF; the host argmax fallback \
                 reads no sampling parameter, so every request that does not override \
                 temperature to 0 would be refused. Pass --sampler <mef>, or set temperature 0",
            ),
        }
    }
}

impl std::error::Error for SamplerCompatibilityError {}

/// Opt-in (DISTINF-118): allow spec decode together with in-flight batching.
/// Default off keeps the v1 guard. When enabled, stateless rows from mid-stream
/// admission are recovered with placeholder drafts in the scheduler
/// (`draft_tokens_to_verify_for`) instead of dropping the batch to non-spec.
/// Env-gated to avoid threading a new field through the many `SpecDecodeConfig`
/// literal sites (matches the `MACH_ENGINE_SPEC_*` convention).
fn spec_allow_in_flight_from_env() -> bool {
    std::env::var_os("MACH_ENGINE_SPEC_ALLOW_IN_FLIGHT").is_some()
}

/// The runtime-pending half of [`Config::validate_spec_backend`]'s drafter
/// gates, split out for the 100-line lint budget. Every capability gate
/// before it has already applied; this is the admission decision alone: a
/// pending backend is refused exactly as the registry declares, never
/// silently skipped.
fn admit_runtime_pending_backend(
    model: &ModelParams,
    drafter: crate::model_registry::DrafterDescriptor,
) -> Result<(), SpecCompatibilityError> {
    if !drafter.backend.runtime_pending() {
        return Ok(());
    }
    // A pending backend lifts on its own qualification record, never by
    // default.
    Err(SpecCompatibilityError::SpecBackendRuntimePending {
        model_name: model.name.clone(),
        backend: drafter.backend,
    })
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

#[must_use]
pub fn input_spec_path(mef_path: &str) -> std::path::PathBuf {
    std::path::Path::new(mef_path).with_extension("input-spec.json")
}

/// The `drafter` record of `mef_path`'s hash-bound input-spec sidecar, or
/// `None` when the sidecar records none.
///
/// A spec boot's weight binder reads the record here rather than through
/// [`read_input_spec_manifest`]: the record decides whether to serve, so it
/// must come from the sidecar bound to the MEF's bytes.
///
/// # Errors
/// An unreadable or untrustworthy sidecar, or a record this engine cannot
/// check.
pub fn spec_drafter_provenance(
    mef_path: &str,
) -> Result<Option<crate::drafter_provenance::DrafterProvenance>, String> {
    let Some(parsed) = read_input_spec(mef_path)? else {
        return Ok(None);
    };
    crate::drafter_provenance::DrafterProvenance::from_sidecar_opt(&parsed)
}

/// The parsed `gen_mef --input-spec` manifest beside `mef_path`, or `None`
/// when there is not one to read.
///
/// `None` is not a failure: an export taken before the sidecar existed has
/// none, and the caller's check is then simply unavailable. It is deliberately
/// not fatal, so an old MEF still boots -- what is fatal is a manifest that
/// disagrees with the slot map.
#[must_use]
pub fn read_input_spec_manifest(mef_path: &str) -> Option<serde_json::Value> {
    let path = input_spec_path(mef_path);
    let raw = std::fs::read_to_string(&path).ok()?;
    match serde_json::from_str(&raw) {
        Ok(v) => Some(v),
        Err(e) => {
            tracing::warn!(
                sidecar = %path.display(),
                error = %e,
                "cannot parse the input-spec sidecar; skipping the slot-map check",
            );
            None
        }
    }
}

/// Whether `mef_path` has an input-spec sidecar beside it: an export from
/// before the sidecar has none, and a present one that cannot be read is fatal.
#[must_use]
pub fn input_spec_exists(mef_path: &str) -> bool {
    input_spec_path(mef_path).is_file()
}

/// Refuses a MEF exported before its graphs honored `page_stride`: a padded
/// KV plan on it would read and write the wrong bytes without any error.
///
/// # Errors
/// The sidecar of `mef_path` lacks `page_stride_honored`.
pub fn require_page_stride_honored(mef_path: &str) -> Result<(), String> {
    match read_input_spec_manifest(mef_path).and_then(|m| m.get("page_stride_honored")?.as_bool()) {
        Some(true) => Ok(()),
        _ => Err(format!(
            "the KV plan pads pages, but {mef_path} was exported before its graphs honored \
             page_stride (its input-spec sidecar lacks page_stride_honored); re-export it with \
             gen_mef"
        )),
    }
}

/// The input layout convention a MEF's graph follows: the graph-API
/// builders' ("v2") or a `ModuleV3` module's own ("v3"). Recorded by
/// `gen_mef` as `module_api` in the input-spec sidecar; the two conventions
/// wire the same checkpoint into differently-ordered input maps and
/// differently-named weight registries, so the engine picks its handling
/// from this rather than an operator flag — one checkpoint entry in the
/// registry serves both exports. It names the layout, not the exporter: a
/// `ModuleV3` model that keeps a graph-API graph's inputs records "v2", and
/// the sidecar's `module_impl` says which implementation built it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModuleApi {
    /// The graph-API pipeline: the layout every pre-`ModuleV3` MEF declares.
    #[default]
    V2,
    /// A `ModuleV3` eager module: no signal buffer among the one-device
    /// declared inputs, image inputs shared, per-device signal buffers
    /// appended past the declared tail under TP, and language weights
    /// registered under the language submodel's name.
    V3,
}

/// The `module_api` the input-spec sidecar beside `mef_path` records, or
/// [`ModuleApi::V2`] when there is nothing to read.
///
/// Read through the tolerant manifest reader (no `mef_sha256` binding: the
/// API choice steers layout selection, it is not itself trusted metadata),
/// with the same silence contract as [`read_input_spec_manifest`] — a missing
/// sidecar, or one predating the key, means v2, exactly the MEFs that
/// predate `ModuleV3`. What is refused is a value that is neither, so a typo
/// in an export flag fails at boot instead of silently serving a v2 layout
/// against a v3 graph.
///
/// # Errors
/// The sidecar records a `module_api` string other than `"v2"`/`"v3"`, or a
/// non-string value — each named with the sidecar path.
pub fn read_module_api(mef_path: &str) -> Result<ModuleApi, String> {
    let sidecar = input_spec_path(mef_path);
    let Some(manifest) = read_input_spec_manifest(mef_path) else {
        return Ok(ModuleApi::V2);
    };
    module_api_of(&manifest).map_err(|why| format!("{} {why}", sidecar.display()))
}

/// The `module_api` a sidecar records, or [`ModuleApi::V2`] when the key is
/// absent — the MEFs predating `ModuleV3`.
///
/// # Errors
/// The key holds a string other than `"v2"`/`"v3"`, or a non-string value.
pub fn module_api_of(sidecar: &serde_json::Value) -> Result<ModuleApi, String> {
    match sidecar.get("module_api") {
        None => Ok(ModuleApi::V2),
        Some(serde_json::Value::String(api)) => match api.as_str() {
            "v2" => Ok(ModuleApi::V2),
            "v3" => Ok(ModuleApi::V3),
            other => Err(format!(
                "declares module_api {other:?}; expected \"v2\" or \"v3\" \
                 (re-export with a current gen_mef)"
            )),
        },
        Some(other) => Err(format!(
            "declares module_api {other}; expected a string, refusing \
             to guess the module API"
        )),
    }
}

/// Refuses mixed verify on a model with a recurrent state pool unless its spec
/// MEF's sidecar declares that the verify commits a row longer than the
/// verify window; a graph without that rejects a prompt row at its first
/// mixed step.
///
/// # Errors
/// Mixed verify is requested for `algorithm` on such a model, and the sidecar
/// of `spec_mef_path` lacks `verify_commits_long_rows`.
pub fn check_mixed_verify_spec_mef(
    model: &ModelParams,
    algorithm: SpecAlgorithm,
    mixed_batches: bool,
    spec_mef_path: &str,
) -> Result<(), String> {
    if !mixed_batches || !model.spec_mixed_verify.contains(&algorithm) || model.state_pool.is_none()
    {
        return Ok(());
    }
    match read_input_spec_manifest(spec_mef_path)
        .and_then(|m| m.get("verify_commits_long_rows")?.as_bool())
    {
        Some(true) => Ok(()),
        _ => Err(format!(
            "--enable-spec-decode-mixed-batches needs a spec MEF whose verify commits a prompt \
             row, but the input-spec sidecar of {spec_mef_path} is missing or lacks \
             verify_commits_long_rows; re-export it with gen_mef, or serve without mixed verify"
        )),
    }
}

/// The sidecar `gen_mef --input-spec` writes beside `mef_path`.
///
/// Bound by `mef_sha256`: a manifest left over from a different export at the
/// same path must not be trusted, and its adjacency cannot reveal that. The
/// artifact's digest is what [`crate::mef_hash::mef_sha256`] caches, so the half
/// dozen readers that ask for this manifest share one pass over the bytes.
/// `Ok(None)` is "no sidecar"; callers decide what that silence means.
///
/// A sidecar that records `test_mutation` is refused outright: it marks an
/// export built with a deliberate defect, for a check to prove it fails.
fn read_input_spec(mef_path: &str) -> Result<Option<serde_json::Value>, String> {
    let sidecar = input_spec_path(mef_path);
    let raw = match std::fs::read_to_string(&sidecar) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read {}: {e}", sidecar.display())),
    };
    let parsed: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("cannot parse {}: {e}", sidecar.display()))?;

    let declared_hash = parsed
        .get("mef_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            format!(
                "{} has no mef_sha256 (manifest predates MEF binding; re-export \
                 with gen_mef --input-spec)",
                sidecar.display()
            )
        })?;
    let actual_hash = crate::mef_hash::mef_sha256(mef_path)?;
    if actual_hash != declared_hash {
        return Err(format!(
            "{} describes a different MEF (manifest sha256 {declared_hash}, \
             loaded MEF {actual_hash}); refusing to trust it",
            sidecar.display()
        ));
    }
    if let Some(defect) = parsed.get("test_mutation") {
        return Err(format!(
            "{} records test_mutation {defect}: the MEF is a test-only export built \
             with a deliberate defect; refusing to serve it",
            sidecar.display()
        ));
    }
    tracing::info!(mef_path, mef_sha256 = %actual_hash, "verified MEF artifact");
    Ok(Some(parsed))
}

/// The KV storage both `gen_mef` and the engine apply when neither names one.
const DEFAULT_KV_CACHE_DTYPE: &str = "bfloat16";

/// The state-pool storage both `gen_mef` and the engine apply when neither
/// names one.
const DEFAULT_STATE_POOL_DTYPE: &str = "bfloat16";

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

/// Reject runtime sizing that disagrees with what the MEF was compiled for.
///
/// MAX marks the batch and sequence axes dynamic in `input_metadata`, so the
/// compiled values are not recoverable from the MEF and `gen_mef --input-spec`
/// records them in the sidecar instead. Silence is not disagreement: a missing
/// sidecar, or a field it omits, goes unchecked.
///
/// # Errors
/// Every disagreeing field, in one message; or an untrustworthy sidecar.
pub fn check_mef_runtime_shapes(
    mef_path: &str,
    max_batch_size: usize,
    max_length: usize,
    page_size: usize,
    kv_cache_dtype: Option<&str>,
    state_pool_dtype: Option<&str>,
    routed_expert_budget: &RoutedExpertRowBudget,
) -> Result<(), String> {
    let undeclared = || {
        tracing::info!(
            mef_path,
            "MEF declares no compiled shapes; re-export with gen_mef \
             --input-spec to have them checked"
        );
    };
    let Some(parsed) = read_input_spec(mef_path)? else {
        undeclared();
        return Ok(());
    };
    let Some(shapes) = parsed.get("runtime_shapes") else {
        undeclared();
        return Ok(());
    };

    check_runtime_shapes(
        shapes,
        max_batch_size,
        max_length,
        page_size,
        kv_cache_dtype,
        state_pool_dtype,
        routed_expert_budget,
    )
}

/// Whether `model`'s graph sizes buffers by its compiled per-step token
/// count, so a step past it overruns them: an MSA indexer's prefill plan, or
/// EP dispatch.
fn bounds_step_tokens(model: &ModelParams) -> bool {
    model.uses_indexer_scratch() || model.declares(engine_batch::Field::AtomicCounters)
}

/// Rejects a step that can overrun compiled EP dispatch or indexer-prefill
/// buffers. Every model's recorded `max_batch_input_tokens` bound is enforced
/// by `check_runtime_shapes`; this gate adds the cases only a charged
/// computation exposes for MSA and EP graphs (speculative rows, unchunked
/// steps). An indexer export must record the budget
/// (`gen_mef` writes it); one that does not is refused, since no default is
/// known to match the graph. Legacy EP exports retain their existing behavior
/// without a recorded bound.
fn step_token_mismatch(
    shapes: Option<&serde_json::Value>,
    model: &ModelParams,
    budget: &RoutedExpertRowBudget,
    max_length: usize,
    max_batch_size: usize,
) -> Option<String> {
    if !bounds_step_tokens(model) {
        return None;
    }
    let shape = |key: &str| {
        shapes
            .and_then(|s| s.get(key))
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
    };
    let Some(compiled) = shape("max_batch_input_tokens") else {
        return model.uses_indexer_scratch().then(|| {
            format!(
                "'{}' runs MSA sparse attention, whose prefill plan is sized for the \
                 compiled per-step token count, but the MEF's input spec does not \
                 record runtime_shapes.max_batch_input_tokens. Re-export with gen_mef \
                 --input-spec",
                model.name,
            )
        });
    };
    let charge = |budget: &RoutedExpertRowBudget| {
        routed_expert_rows_charged(budget, max_length, max_batch_size)
    };
    let charged = charge(budget);
    (charged > compiled).then(|| {
        let keep_chunked = largest_fitting_input_budget(budget, compiled, charge).map_or_else(
            || "Keep".to_owned(),
            |safe| format!("Set --max-batch-input-tokens to at most {safe}, keep"),
        );
        format!(
            "a step can carry up to {charged} tokens, but '{}' was compiled for \
             at most {compiled} per step (max_batch_input_tokens). {keep_chunked} \
             chunked prefill on, lower --num-speculative-tokens, or re-export with gen_mef \
             --max-batch-input-tokens",
            model.name,
        )
    })
}

/// The largest nonzero `--max-batch-input-tokens` below the configured one
/// whose `charge` fits `compiled`, if any. Asking the refusing charge itself
/// keeps the hint from naming a budget the same gate still refuses.
fn largest_fitting_input_budget(
    budget: &RoutedExpertRowBudget,
    compiled: usize,
    charge: impl Fn(&RoutedExpertRowBudget) -> usize,
) -> Option<usize> {
    let fits = |tokens: usize| {
        charge(&RoutedExpertRowBudget {
            max_batch_input_tokens: tokens,
            ..*budget
        }) <= compiled
    };
    if budget.max_batch_input_tokens <= 1 || !fits(1) {
        return None;
    }
    // The charge never falls as the budget grows, so the fitting budgets
    // are a prefix and bisection finds its end.
    let (mut lo, mut hi) = (1, budget.max_batch_input_tokens - 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(lo)
}

/// Validate runtime shapes against the MEF's recorded ones. An MSA or EP
/// model's worst-case step is also held to the compiled
/// `max_batch_input_tokens` ([`step_token_mismatch`]).
///
/// # Errors
/// A runtime shape or pool dtype disagrees, or a required sidecar is
/// unavailable.
#[allow(clippy::too_many_arguments)]
pub fn check_mef_runtime_shapes_for_model(
    mef_path: &str,
    max_batch_size: usize,
    max_length: usize,
    model: &ModelParams,
    n_devices: usize,
    kv_cache_dtype: Option<&str>,
    state_pool_dtype: Option<&str>,
    routed_expert_budget: &RoutedExpertRowBudget,
) -> Result<(), String> {
    check_recorded_dcp_degree(mef_path, model)?;
    let manifest = read_input_spec(mef_path)?;
    if let Some(method) = manifest
        .as_ref()
        .and_then(|m| m.get("speculative_method"))
        .and_then(serde_json::Value::as_str)
    {
        return Err(format!(
            "{} records speculative_method {method:?}: --model-mef-path names a fused \
             spec MEF, which serves only with --spec",
            input_spec_path(mef_path).display(),
        ));
    }
    let dp = model.data_parallel_degree();
    // The m3_ep_contract sidecar is the M3 EP8 family's exporter record;
    // its layout constants (EP8, eight devices, tp = 8/dp) are M3's alone.
    // Every other DP entry pins its layout in the registry and records its
    // inputs in the plain input-spec sidecar.
    let m3_ep8_dp = model.name == crate::model_registry::M3_EP8_DP8_ENTRY;
    if dp > 1 && m3_ep8_dp {
        let contract = manifest
            .as_ref()
            .and_then(|m| m.get("m3_ep_contract"))
            .ok_or_else(|| {
                format!("M3 EP8/DP{dp} requires the exporter-recorded m3_ep_contract input sidecar")
            })?;
        for (key, expected) in [
            ("version", 1),
            ("data_parallel_degree", dp),
            ("attention_tp_degree", 8 / dp),
        ] {
            if contract.get(key).and_then(serde_json::Value::as_u64) != u64::try_from(expected).ok()
            {
                return Err(format!(
                    "M3 EP8/DP{dp} input contract requires {key}={expected}"
                ));
            }
        }
        if n_devices != 8 {
            return Err(format!(
                "M3 EP8/DP{dp} input contract requires eight devices"
            ));
        }
        // Experts may span nodes: each node exports its eight devices' share.
        let ep_size = contract.get("ep_size").and_then(serde_json::Value::as_u64);
        if !ep_size.is_some_and(|ep| ep >= 8 && ep % 8 == 0) {
            return Err(format!(
                "M3 EP8/DP{dp} input contract requires ep_size a multiple of 8"
            ));
        }
        if contract
            .get("ep_use_allreduce")
            .and_then(serde_json::Value::as_bool)
            != Some(false)
        {
            return Err(format!(
                "M3 EP8/DP{dp} requires P2P expert dispatch (ep_use_allreduce=false)"
            ));
        }
    }
    check_recorded_shapes(
        manifest.as_ref(),
        mef_path,
        max_batch_size,
        max_length,
        model,
        kv_cache_dtype,
        state_pool_dtype,
        routed_expert_budget,
    )
}

/// Refuses a MEF whose export recorded a different decode context parallel
/// degree than `model` shards its KV cache by. A DCP export and its TP twin
/// take the same inputs and the same device page rows, so nothing else at
/// startup tells them apart, yet one addresses `page_size / dcp` tokens per
/// lookup-table entry and the other `page_size`: served under the other's
/// entry, every KV read and write lands on the wrong positions.
///
/// The degree comes from the `gen_mef --weight-registry` sidecar
/// (`decode_context_parallel_degree`); a sidecar without the key predates
/// DCP and means 1. A DCP entry (`dcp_size() > 1`) refuses a MEF with no
/// sidecar, since nothing else shows what it was exported for (`gen_mef`
/// writes one for every DCP export). A non-DCP entry boots without one, as
/// every export from before the sidecar did. The
/// sidecar's `mef_sha256` binding is not re-hashed here: the weight load
/// refuses a sidecar that describes another MEF, so a stale one fails the
/// boot either way.
///
/// Under DCP the sidecar also records the query layout (`dcp_q_replicate`,
/// absent before the flag, when every export replicated it), which must be
/// [`ModelParams::dcp_q_replicate`]: the graph's weight placement follows it.
/// It also records whether prefill steps split their rows
/// (`prefill_context_parallel`). An export that splits them needs
/// [`ModelParams::prefill_context_parallel`], so the model reserves the
/// scratch that prefill allocates; one that does not split runs as DCP alone.
/// It records the interleave too (`decode_context_parallel_interleave`,
/// absent before the flag, when every export strode one token per rank),
/// which must be [`ModelParams::dcp_interleave`]: the two layouts take the
/// same inputs but put each position on a different rank and row.
///
/// # Errors
/// The recorded degree differs from [`ModelParams::dcp_size`], the query
/// layout from [`ModelParams::dcp_q_replicate`], or the interleave from
/// [`ModelParams::dcp_interleave`], or a DCP entry's MEF has no sidecar, or
/// the sidecar is unreadable or records a degree or interleave that is not a
/// positive integer.
fn check_recorded_dcp_degree(mef_path: &str, model: &ModelParams) -> Result<(), String> {
    let sidecar = std::path::Path::new(mef_path).with_extension("weight-registry.json");
    let raw = match std::fs::read_to_string(&sidecar) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let dcp = model.dcp_size();
            if dcp > 1 {
                return Err(format!(
                    "'{}' shards its KV cache by decode context parallel degree {dcp}, \
                     but {mef_path} has no weight-registry sidecar ({}) recording the \
                     degree it was exported with; re-export it with gen_mef \
                     --decode-context-parallel-degree {dcp} --weight-registry {}",
                    model.name,
                    sidecar.display(),
                    sidecar.display(),
                ));
            }
            return Ok(());
        }
        Err(e) => return Err(format!("cannot read {}: {e}", sidecar.display())),
    };
    let parsed: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("cannot parse {}: {e}", sidecar.display()))?;
    // An absent key predates its flag and means 1.
    let positive = |key: &str| match parsed.get(key) {
        None => Ok(1),
        Some(v) => v
            .as_u64()
            .and_then(|d| usize::try_from(d).ok())
            .filter(|&d| d > 0)
            .ok_or_else(|| {
                format!(
                    "{} records {key} {v}, not a positive integer",
                    sidecar.display()
                )
            }),
    };
    let recorded = positive("decode_context_parallel_degree")?;
    let dcp = model.dcp_size();
    if recorded != dcp {
        return Err(format!(
            "{mef_path} was exported with decode context parallel degree {recorded} \
             ({}), but '{}' shards its KV cache by {dcp}; serve it under the --model-id \
             its export was built for",
            sidecar.display(),
            model.name,
        ));
    }
    if dcp > 1 {
        let replicated = match parsed.get("dcp_q_replicate") {
            // Every export from before the flag replicated the query.
            None => true,
            Some(v) => v.as_bool().ok_or_else(|| {
                format!(
                    "{} records dcp_q_replicate {v}, not a boolean",
                    sidecar.display()
                )
            })?,
        };
        if replicated != model.dcp_q_replicate {
            let layout = |r: bool| if r { "a replicated" } else { "a gathered" };
            return Err(format!(
                "{mef_path} was exported with {} decode context parallel query ({}), \
                 but '{}' serves {}; serve it under the --model-id its export was \
                 built for",
                layout(replicated),
                sidecar.display(),
                model.name,
                layout(model.dcp_q_replicate),
            ));
        }
        let split_prefill = prefill_split_of(&parsed, &sidecar)?;
        let interleave = positive("decode_context_parallel_interleave")?;
        if split_prefill {
            check_recorded_prefill_split(mef_path, &sidecar, model, interleave)?;
        }
        if interleave != model.dcp_interleave() {
            return Err(format!(
                "{mef_path} was exported with decode context parallel interleave \
                 {interleave} ({}), but '{}' places {} consecutive positions on each \
                 rank; serve it under the --model-id its export was built for, or \
                 re-export it with gen_mef --decode-context-parallel-interleave {}",
                sidecar.display(),
                model.name,
                model.dcp_interleave(),
                model.dcp_interleave(),
            ));
        }
    }
    Ok(())
}

/// The `prefill_context_parallel` record of a parsed weight-registry
/// `sidecar`: false when absent (before the flag, or a non-DCP export).
fn prefill_split_of(parsed: &serde_json::Value, sidecar: &std::path::Path) -> Result<bool, String> {
    match parsed.get("prefill_context_parallel") {
        None => Ok(false),
        Some(v) => v.as_bool().ok_or_else(|| {
            format!(
                "{} records prefill_context_parallel {v}, not a boolean",
                sidecar.display()
            )
        }),
    }
}

/// The checks [`check_recorded_dcp_degree`] adds for an export that splits
/// its prefill rows: the split needs `interleave` 1 or the model's device
/// page rows (whole device pages, which a DP decode engine imports), and a
/// model set up for it ([`ModelParams::prefill_context_parallel`]), which
/// reserves the scratch its prefill allocates.
fn check_recorded_prefill_split(
    mef_path: &str,
    sidecar: &std::path::Path,
    model: &ModelParams,
    interleave: usize,
) -> Result<(), String> {
    let rows = model.page_size / model.dcp_size().max(1);
    if interleave != 1 && interleave != rows {
        return Err(format!(
            "{mef_path} was exported with prefill context parallelism and a \
             decode context parallel interleave of {interleave} ({}); prefill \
             context parallelism requires interleave 1 or {rows} (whole device \
             pages), so re-export it without --prefill-context-parallel",
            sidecar.display(),
        ));
    }
    if !model.prefill_context_parallel {
        return Err(format!(
            "{mef_path} was exported with prefill context parallelism ({}), but \
             '{}' cannot serve it; serve it under the --model-id its export was \
             built for, or re-export it without --prefill-context-parallel",
            sidecar.display(),
            model.name,
        ));
    }
    Ok(())
}

/// [`check_mef_runtime_shapes_for_model`] for the fused spec MEF a spec boot
/// serves every forward from: the same recorded shapes, dtypes and per-step
/// token budget, and on a data-parallel model the recorded DP, attention-TP
/// and EP sizes: attention TP is the devices over the DP degree, and experts
/// shard across every device. The base graph's slot layout and M3 EP contract
/// describe the base graph, not the spec graph, so neither is checked here.
///
/// # Errors
/// A runtime shape or dtype disagrees, or the sidecar is untrustworthy.
#[allow(clippy::too_many_arguments)]
pub fn check_spec_mef_runtime_shapes_for_model(
    spec_mef_path: &str,
    max_batch_size: usize,
    max_length: usize,
    model: &ModelParams,
    n_devices: usize,
    kv_cache_dtype: Option<&str>,
    state_pool_dtype: Option<&str>,
    routed_expert_budget: &RoutedExpertRowBudget,
) -> Result<(), String> {
    // The fused spec graph owns every forward, so it must address the KV
    // positions the same way the entry pages them.
    check_recorded_dcp_degree(spec_mef_path, model)?;
    let manifest = read_input_spec(spec_mef_path)?;
    let dp = model.data_parallel_degree();
    if dp > 1 {
        let shapes = manifest.as_ref().and_then(|m| m.get("runtime_shapes"));
        for (key, expected) in [
            ("data_parallel_degree", dp),
            ("attention_tp_degree", model.attention_tp_degree(n_devices)),
        ] {
            if shapes
                .and_then(|s| s.get(key))
                .and_then(serde_json::Value::as_u64)
                != u64::try_from(expected).ok()
            {
                return Err(format!(
                    "{} does not record {key}={expected}, which this EP{n_devices}/DP{dp} \
                     layout requires; re-export the spec MEF for it",
                    input_spec_path(spec_mef_path).display()
                ));
            }
        }
        let ep_size = shapes
            .and_then(|s| s.get("ep_size"))
            .and_then(serde_json::Value::as_u64);
        if !u64::try_from(n_devices).is_ok_and(|devices| {
            devices > 0 && ep_size.is_some_and(|ep| ep > 0 && ep % devices == 0)
        }) {
            return Err(format!(
                "{} does not record ep_size as a positive multiple of {n_devices}, which \
                 this EP{n_devices}/DP{dp} layout requires; re-export the spec MEF for it",
                input_spec_path(spec_mef_path).display()
            ));
        }
    }
    check_recorded_shapes(
        manifest.as_ref(),
        spec_mef_path,
        max_batch_size,
        max_length,
        model,
        kv_cache_dtype,
        state_pool_dtype,
        routed_expert_budget,
    )
}

/// The `runtime_shapes` keys a `gen_mef --hisparse` export records.
const HISPARSE_RUNTIME_SHAPE_KEYS: [&str; 4] = [
    "hisparse_hot_pages",
    "hisparse_num_groups",
    "hisparse_max_misses",
    "hisparse_hash_capacity",
];

/// Refuses a MEF whose input-spec sidecar records `HiSparse` sizes: no
/// registry entry declares the host and hot tables such a graph takes.
///
/// # Errors
/// Names the recorded keys.
pub fn check_hisparse_shapes(
    shapes: Option<&serde_json::Value>,
    model: &ModelParams,
) -> Result<(), String> {
    let present: Vec<&str> = HISPARSE_RUNTIME_SHAPE_KEYS
        .into_iter()
        .filter(|key| shapes.and_then(|s| s.get(key)).is_some())
        .collect();
    if present.is_empty() {
        return Ok(());
    }
    Err(format!(
        "model '{}' declares no sparse-offload KV group, but its MEF input-spec \
         sidecar records {}; export it with max export --hisparse-offload and serve \
         the pipeline artifact",
        model.name,
        present.join(", "),
    ))
}

/// The recorded-shape checks every resident MEF gets.
#[allow(clippy::too_many_arguments)]
fn check_recorded_shapes(
    manifest: Option<&serde_json::Value>,
    mef_path: &str,
    max_batch_size: usize,
    max_length: usize,
    model: &ModelParams,
    kv_cache_dtype: Option<&str>,
    state_pool_dtype: Option<&str>,
    routed_expert_budget: &RoutedExpertRowBudget,
) -> Result<(), String> {
    let shapes = manifest.and_then(|m| m.get("runtime_shapes"));
    check_hisparse_shapes(shapes, model)
        .map_err(|e| format!("{}: {e}", input_spec_path(mef_path).display()))?;
    if let Some(shapes) = shapes {
        check_runtime_shapes(
            shapes,
            max_batch_size,
            max_length,
            // The graph records its device page rows; a DCP-sharded page
            // spreads `page_size` tokens over `dcp_size` ranks' pages.
            model.page_size / model.dcp_size(),
            kv_cache_dtype,
            state_pool_dtype,
            routed_expert_budget,
        )?;
    } else {
        tracing::info!(
            mef_path,
            "MEF declares no compiled shapes; re-export with gen_mef \
             --input-spec to have them checked"
        );
    }
    match step_token_mismatch(
        shapes,
        model,
        routed_expert_budget,
        max_length,
        max_batch_size,
    ) {
        Some(why) => Err(why),
        None => Ok(()),
    }
}

/// Checks that an EP initializer's hash-bound sidecar names the forward
/// executable whose symmetric buffers it initializes
/// ([`Config::ep_init_forward_mef_path`]). A missing sidecar, or one without
/// `forward_mef_sha256`, keeps the unchecked behavior older exports had.
///
/// # Errors
/// The initializer's sidecar describes a different initializer, its binding
/// is malformed, or it names a different forward MEF.
pub fn check_ep_init_binding(ep_init_mef_path: &str, forward_mef_path: &str) -> Result<(), String> {
    let Some(parsed) = read_input_spec(ep_init_mef_path)? else {
        return Ok(());
    };
    let Some(value) = parsed.get("forward_mef_sha256") else {
        return Ok(());
    };
    let bound = value
        .as_str()
        .ok_or_else(|| "forward_mef_sha256 must be a SHA-256 string".to_owned())?;
    if bound.len() != 64 || !bound.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("forward_mef_sha256 must contain 64 hexadecimal digits".to_owned());
    }
    let actual = crate::mef_hash::mef_sha256(forward_mef_path)?;
    if bound == actual {
        return Ok(());
    }
    Err(format!(
        "EP initializer {ep_init_mef_path} binds a different forward MEF (sha256 {bound}); \
         the selected forward {forward_mef_path} has sha256 {actual}. Pass the EP-init MEF \
         exported beside that forward"
    ))
}

fn check_runtime_shapes(
    shapes: &serde_json::Value,
    max_batch_size: usize,
    max_length: usize,
    page_size: usize,
    kv_cache_dtype: Option<&str>,
    state_pool_dtype: Option<&str>,
    routed_expert_budget: &RoutedExpertRowBudget,
) -> Result<(), String> {
    let mut mismatches = Vec::new();
    let mut check = |setting: &str, key: &str, runtime: usize| {
        let compiled = shapes
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        if let Some(compiled) = compiled
            && compiled != runtime
        {
            mismatches.push(format!("{setting} is {runtime}, MEF built for {compiled}"));
        }
    };
    check("--max-batch-size", "max_batch_size", max_batch_size);
    check("--max-length", "max_length", max_length);
    check(
        "KV page size (model registry for --model-id)",
        "kv_cache_page_size",
        page_size,
    );
    // The graph compiles its per-step token budget (the EP export sizes
    // its dispatch buffers from it), so a runtime budget above the
    // compiled one can emit a step wider than the graph was built for.
    // Below is safe: the scheduler holds the runtime budget, so the
    // step simply stays narrower. A sidecar predating the key treats
    // the graph as built for MAX's default, which any configured
    // budget at or under it respects.
    let compiled_input_tokens = shapes
        .get("max_batch_input_tokens")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    if let Some(compiled) = compiled_input_tokens
        && routed_expert_budget.max_batch_input_tokens > compiled
    {
        mismatches.push(format!(
            "--max-batch-input-tokens is {}, MEF built for {}",
            routed_expert_budget.max_batch_input_tokens, compiled
        ));
    }

    let compiled_dtype = shapes
        .get("kv_cache_dtype")
        .and_then(|v| v.as_str())
        .unwrap_or(DEFAULT_KV_CACHE_DTYPE);
    let runtime_dtype = kv_cache_dtype.unwrap_or(DEFAULT_KV_CACHE_DTYPE);
    if compiled_dtype != runtime_dtype {
        mismatches.push(format!(
            "--kv-cache-dtype is {runtime_dtype}, MEF built for {compiled_dtype}"
        ));
    }

    // The pool buffers are engine-allocated and wired in as graph inputs, so
    // a runtime dtype the graph was not built for drives f32 bytes into bf16
    // inputs. A sidecar predating `--state-pool-dtype` records no key at all;
    // treat that as the default rather than a mismatch, so an older MEF still
    // runs at the dtype it was necessarily built with.
    if let Some(compiled_pool) = shapes.get("state_pool_dtype") {
        let compiled_pool = compiled_pool.as_str().unwrap_or(DEFAULT_STATE_POOL_DTYPE);
        let runtime_pool = state_pool_dtype.unwrap_or(DEFAULT_STATE_POOL_DTYPE);
        if compiled_pool != runtime_pool {
            mismatches.push(format!(
                "--state-pool-dtype is {runtime_pool}, MEF built for {compiled_pool}"
            ));
        }
    }

    if mismatches.is_empty() {
        return Ok(());
    }
    Err(format!(
        "runtime configuration disagrees with the compiled MEF: {}. The graph \
         is built for one shape and cannot be driven at another; re-export the \
         MEF or run with matching values",
        mismatches.join("; "),
    ))
}

/// Reject a spec configuration that disagrees with what the fused spec MEF
/// was exported for: the algorithm (`speculative_method`), the draft width
/// (`num_speculative_tokens`), the drafter's block size (`spec_block_size`,
/// one anchor plus K draft tokens) and the draft cache's storage dtype
/// (`draft_kv_cache_dtype`). Same fail-closed sidecar pattern as
/// [`spec_acceptance_mode`]: the path is re-derived beside the MEF and the
/// manifest must hash-match the loaded artifact.
///
/// None of these are recoverable from the MEF itself — the draft-token
/// inputs are dynamic-shaped and a block drafter's convolution period is a
/// graph semantic — and a mismatch produces wrong output with no crash: a
/// wrong K silently misfeeds the draft tensor, and a wrong block size
/// silently changes where the convolution's `t-1` tap is zeroed.
///
/// Every spec boot requires the sidecar and its `speculative_method`, the
/// only record that the MEF is a spec export. MTP tolerates a missing key
/// beside them, from a sidecar that predates the key; any other algorithm's
/// MEFs are produced by a `gen_mef` that records them, so silence there is
/// refusal.
///
/// `drafter_block` is the trained block of a drafter whose verify width is
/// decoupled from it ([`crate::model_registry::spec_draft_block_size`]): the
/// export must record exactly that block, and `K + 1` must fit in it. `None`
/// keeps the coupled rule, block = `K + 1`.
///
/// A `DFlash` export must also record `acceptance_mode`, and a stochastic
/// one must declare `per_row_sampling_acceptance`.
///
/// Also reads `runtime_shapes.recurrent_state_rollback` — which state-tail
/// layout the fused graph declares — and returns it: `true` for the ring
/// rollback, `false` for the snapshot rollback. An absent key means snapshot,
/// so every pre-ring export stays accepted unchanged. Only the Qwen MTP and
/// Qwen `DFlash2` graphs have a ring form; a ring export under any other
/// algorithm is refused here, before the engine ever binds the graph's inputs.
///
/// # Errors
/// A missing or untrustworthy manifest, or any recorded field disagreeing
/// with the runtime flags; for a non-MTP algorithm, also a missing field.
pub fn check_spec_mef_sidecar(
    spec_mef_path: &str,
    algorithm: SpecAlgorithm,
    k: usize,
    draft_kv_cache_dtype: Option<&str>,
    drafter_block: Option<usize>,
) -> Result<bool, String> {
    check_spec_mef_sidecar_inner(
        spec_mef_path,
        &[algorithm],
        algorithm,
        k,
        draft_kv_cache_dtype,
        drafter_block,
        BlockRule::Coupled,
        /*supports_truncation=*/ false,
    )
    .map(StateRollback::is_ring)
}

/// [`check_spec_mef_sidecar`] for a drafter that samples from its anchor slot
/// (`model_registry::spec_draft_samples_from_anchor`): its `block` holds K
/// proposals, so K may reach the block, and the export must record that
/// block. MiniMax-M3.1's `DSpark` drafts 7 and verifies eight rows.
///
/// `supports_truncation` admits smaller matching exports up to the trained
/// block width. Their tensors and sidecar must match the requested K.
/// This capability does not assert identical proposals across widths.
///
/// # Errors
/// As [`check_spec_mef_sidecar`], and K past the block.
pub fn check_anchor_block_spec_mef_sidecar(
    spec_mef_path: &str,
    accepted_methods: &'static [SpecAlgorithm],
    algorithm: SpecAlgorithm,
    k: usize,
    draft_kv_cache_dtype: Option<&str>,
    block: usize,
    supports_truncation: bool,
) -> Result<bool, String> {
    check_spec_mef_sidecar_inner(
        spec_mef_path,
        accepted_methods,
        algorithm,
        k,
        draft_kv_cache_dtype,
        Some(block),
        BlockRule::Anchor,
        supports_truncation,
    )
    .map(StateRollback::is_ring)
}

/// [`check_spec_mef_sidecar`] or [`check_anchor_block_spec_mef_sidecar`],
/// whichever the registered drafter of `model_id` needs, with its block from
/// the registry. The binaries' entry point for every spec export.
///
/// The `speculative_method` the sidecar may declare is the drafter's own
/// registered set (`DrafterDescriptor::methods`): a drafter registered under
/// one name still demands that name byte for byte, and M3.1's `DSpark` graph —
/// served as `--spec-algorithm dspark` or `dflash` alike — accepts either
/// name, in registry data rather than a model special case.
///
/// # Errors
/// As the check it selects.
pub fn check_spec_mef_sidecar_for_model(
    model_id: &str,
    spec_mef_path: &str,
    algorithm: SpecAlgorithm,
    k: usize,
    draft_kv_cache_dtype: Option<&str>,
) -> Result<bool, String> {
    // The registry hands a drafter out only under one of its own methods, so
    // `None` here means the pairing is not registered at all and the strict
    // single-name check still guards it.
    let methods: &'static [SpecAlgorithm] =
        match crate::model_registry::spec_drafter(model_id, algorithm) {
            Some(drafter) => drafter.methods,
            None => match algorithm {
                SpecAlgorithm::Mtp => &[SpecAlgorithm::Mtp],
                SpecAlgorithm::Dflash2 => &[SpecAlgorithm::Dflash2],
                SpecAlgorithm::Dflash => &[SpecAlgorithm::Dflash],
                SpecAlgorithm::Dspark => &[SpecAlgorithm::Dspark],
                // DSpine has no MEF route, so a sidecar naming a declared
                // method is refused as a different family.
                SpecAlgorithm::Dspine => &[],
            },
        };
    let block = crate::model_registry::spec_draft_block_size(model_id, algorithm);
    let rollback = match block {
        Some(block)
            if crate::model_registry::spec_draft_samples_from_anchor(model_id, algorithm) =>
        {
            check_spec_mef_sidecar_inner(
                spec_mef_path,
                methods,
                algorithm,
                k,
                draft_kv_cache_dtype,
                Some(block),
                BlockRule::Anchor,
                crate::model_registry::spec_draft_supports_block_truncation(model_id, algorithm),
            )
        }
        _ => check_spec_mef_sidecar_inner(
            spec_mef_path,
            &[algorithm],
            algorithm,
            k,
            draft_kv_cache_dtype,
            block,
            BlockRule::Coupled,
            false,
        ),
    }?;
    check_replay_rollback(model_id, algorithm, rollback, spec_mef_path)?;
    Ok(rollback.is_ring())
}

/// The confidence outputs a spec MEF's sidecar declares: whether the graph
/// picks each row's verified prefix from its own draft scores and returns
/// the per-row lengths after them, and which source fills the scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConfidenceOutputs {
    /// `per_row_verify` (top-level sidecar key): the graph picks each
    /// row's verified prefix from the scores and returns the per-row
    /// lengths after the scores.
    pub verify_lengths: bool,
    /// `runtime_shapes.draft_score_source`: the source the graph emits one
    /// float32 score per draft position from, so its weight contract and
    /// boot pairing follow it. `None` on a score-free export; an absent
    /// key under `per_row_verify` reads head-free.
    pub source: Option<crate::model_registry::DraftScoreSource>,
}

impl ConfidenceOutputs {
    /// Whether the graph emits the scores member at all.
    #[must_use]
    pub fn emits_scores(&self) -> bool {
        self.verify_lengths
    }
}

/// Pairs the confidence outputs the spec MEF's sidecar declares — as the
/// boot's cached [`SpecMefCapabilities`] resolved them, from the same
/// hash-verified manifest every other capability reads, so this adds no
/// second hash of the artifact — fail-closed against the registered
/// drafter:
///
/// - A `per_row_verify`, `draft_score_source` or `draft_proposal` the
///   resolver could not parse is refused (the reason is in the record's
///   `confidence_parse_error`).
/// - `per_row_verify` on a drafter whose
///   [`supports_per_row_verify`](crate::model_registry::DrafterDescriptor::supports_per_row_verify)
///   is false is refused: the capability is declared only where checked
///   end to end.
/// - A `draft_score_source` the drafter's
///   [`score_sources`](crate::model_registry::DrafterDescriptor::score_sources)
///   does not contain is refused: the scores would never wire, so a
///   score-on MEF can never serve under a drafter whose graph does not
///   compute the source.
/// - `per_row_verify` beside `runtime_shapes.draft_proposal: "sampled"` on
///   a block draft is refused: the block driver's sampled arm carries its
///   distributions at `output3` and no scores, so the two can never share
///   an ABI (the export's own rule needs argmax drafts).
/// - A `draft_score_source` without `per_row_verify` is refused: the
///   scores reach the outputs only under a per-row verify.
///
/// # Errors
/// Any fail-closed pairing above.
pub fn spec_confidence_outputs(
    model_id: &str,
    algorithm: SpecAlgorithm,
    caps: &SpecMefCapabilities,
) -> Result<ConfidenceOutputs, String> {
    let sidecar_path = input_spec_path(&caps.spec_mef_path);
    let sidecar = sidecar_path.display();
    if let Some(err) = &caps.confidence_parse_error {
        return Err(err.clone());
    }
    let ConfidenceOutputs {
        verify_lengths,
        source,
    } = caps.confidence_outputs;
    if verify_lengths
        && !crate::model_registry::spec_draft_supports_per_row_verify(model_id, algorithm)
    {
        return Err(format!(
            "{sidecar} declares per_row_verify, but {model_id}'s {algorithm} \
             drafter was not checked for it, so the boot refuses to serve it"
        ));
    }
    if verify_lengths
        && caps.samples_proposals
        && crate::model_registry::spec_drafter(model_id, algorithm)
            .is_some_and(|drafter| drafter.backend.is_block_draft())
    {
        return Err(format!(
            "{sidecar} declares per_row_verify, but {model_id}'s {algorithm} \
             drafter samples its own proposals, whose block ABI carries no \
             scores; re-export with argmax drafts"
        ));
    }
    if let Some(source) = source {
        let served = crate::model_registry::spec_draft_score_sources(model_id, algorithm);
        if !served.contains(&source) {
            // The hint names the fix the operator can make: a drafter
            // with no source has no value to re-export with.
            let hint = if served.is_empty() {
                "re-export without --draft-score-source".to_owned()
            } else {
                format!(
                    "re-export with --draft-score-source among the drafter's sources: {}",
                    served
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            return Err(format!(
                "{sidecar} declares draft_score_source {}, but {model_id}'s {algorithm} \
                 drafter computes no such source, so the scores would never wire; {hint}",
                source.as_str()
            ));
        }
    }
    if source.is_some() && !verify_lengths {
        return Err(format!(
            "{sidecar} declares draft_score_source without per_row_verify, but the \
             scores reach the outputs only under a per-row verify; re-export with both"
        ));
    }
    Ok(ConfidenceOutputs {
        verify_lengths,
        source,
    })
}

/// The recurrent-state rollback a fused spec graph declares
/// (`runtime_shapes.recurrent_state_rollback`): which state tail it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StateRollback {
    /// Shadow pools or a snapshot; the default every pre-ring export has.
    Snapshot,
    /// The Qwen verify ring.
    Ring,
    /// The live pools alone: the graph verifies without advancing them and
    /// replays the accepted rows into them (Nemotron-H `DSpark`).
    Replay,
}

impl StateRollback {
    fn is_ring(self) -> bool {
        matches!(self, Self::Ring)
    }
}

/// A block drafter over a pooled model that claims the spec state rollback
/// binds only the live pools, so its export must declare the replay
/// rollback, and nothing else may.
fn check_replay_rollback(
    model_id: &str,
    algorithm: SpecAlgorithm,
    rollback: StateRollback,
    spec_mef_path: &str,
) -> Result<(), String> {
    let replays = crate::model_registry::spec_drafter(model_id, algorithm)
        .is_some_and(|d| d.backend == crate::model_registry::SpecBackend::Block)
        && crate::model_registry::supports_spec_state_rollback(model_id);
    if replays == (rollback == StateRollback::Replay) {
        return Ok(());
    }
    Err(format!(
        "{} declares the {rollback:?} state rollback, but {model_id}'s {algorithm} \
         adapter binds {}; re-export the spec MEF with this gen_mef",
        input_spec_path(spec_mef_path).display(),
        if replays {
            "the live state pools and replays the accepted rows (replay)"
        } else {
            "no replay state tail"
        },
    ))
}

/// How K relates to a block drafter's trained block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockRule {
    /// The anchor only conditions the block: `K + 1 <= block`.
    Coupled,
    /// The anchor slot drafts too: `K <= block`.
    Anchor,
}

/// A verify row past the block has no block slot to overwrite its rejected
/// context, which is what the drafter's rollback relies on.
fn check_k_fits_block(
    k: usize,
    drafter_block: Option<usize>,
    rule: BlockRule,
) -> Result<(), String> {
    if k == 0 {
        return Err("a speculative export needs a positive draft width".to_owned());
    }
    let Some(block) = drafter_block else {
        return Ok(());
    };
    let max_k = match rule {
        BlockRule::Coupled => block - 1,
        BlockRule::Anchor => block,
    };
    if k > max_k {
        return Err(format!(
            "--num-speculative-tokens {k} verifies {} rows, more than the \
             drafter's trained block of {block} allows; K can be at most {max_k}",
            k + 1,
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_spec_mef_sidecar_inner(
    spec_mef_path: &str,
    accepted_methods: &[SpecAlgorithm],
    algorithm: SpecAlgorithm,
    k: usize,
    draft_kv_cache_dtype: Option<&str>,
    drafter_block: Option<usize>,
    rule: BlockRule,
    supports_truncation: bool,
) -> Result<StateRollback, String> {
    let sidecar = || input_spec_path(spec_mef_path).display().to_string();
    check_k_fits_block(k, drafter_block, rule)?;
    let fail_closed = algorithm != SpecAlgorithm::Mtp;
    let undeclared = |what: &str| -> Result<(), String> {
        if fail_closed {
            return Err(format!(
                "{} declares no {what}, so --spec-algorithm {algorithm} cannot \
                 be checked against the artifact; re-export with a gen_mef \
                 that records it",
                sidecar(),
            ));
        }
        tracing::info!(
            spec_mef_path,
            what,
            "spec MEF sidecar predates this field; re-export with gen_mef \
             --input-spec to have it checked"
        );
        Ok(())
    };

    let Some(parsed) = read_input_spec(spec_mef_path)? else {
        return Err(format!(
            "{} is missing: --spec serves the fused spec MEF that --model-mef-path \
             names, and only its gen_mef --input-spec sidecar records that it is one",
            sidecar(),
        ));
    };

    // The sidecar's `speculative_method` names the graph family the export
    // was compiled for. `accepted_methods` is that family's registered names,
    // so the method must name one of them — not necessarily the one the CLI
    // spelled: a drafter registered under two names (M3.1's DSpark graph,
    // `dspark` and `dflash`) is one graph either way, and the registry
    // admitted the CLI selection against the same set. Anything else is a
    // different family sharing nothing but arity.
    let accepted = |method: &str| accepted_methods.iter().any(|m| m.as_str() == method);
    match parsed.get("speculative_method").and_then(|v| v.as_str()) {
        Some(method) if accepted(method) => {}
        Some(method) => {
            return Err(format!(
                "--spec-algorithm is {algorithm}, but {} declares the MEF was \
                 exported for speculative method {method:?}; the two graphs \
                 share nothing but arity, so refusing to serve it",
                sidecar(),
            ));
        }
        // A base export records none, and `--spec` reads its fused graph from
        // --model-mef-path, so an absent method is the wrong MEF named.
        None => {
            return Err(format!(
                "{} records no speculative_method: --spec serves the fused spec MEF \
                 that --model-mef-path names, and this is a base export (or a spec \
                 export from a gen_mef that predates the field; re-export it)",
                sidecar(),
            ));
        }
    }

    // The rollback mode is the side of the ABI the arity cannot name: at TP1
    // a ring spec MEF declares the same input count as an older snapshot
    // export with a different tail order, and a graph bound with the wrong
    // adapter mis-wires its state inputs silently. `check_spec_mef_sidecar`
    // reads a hash-verified manifest, so its verdict is the one the engine
    // trusts; an absent key is the snapshot default the pre-ring exports
    // were all taken at.
    let rollback = rollback_mode_of(&parsed, algorithm, &sidecar())?;

    check_spec_acceptance(&parsed, &sidecar())?;

    let shapes = parsed.get("runtime_shapes");
    let shape_field = |key: &str| {
        shapes
            .and_then(|s| s.get(key))
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
    };

    match shape_field("num_speculative_tokens") {
        Some(compiled) if compiled != k => {
            return Err(format!(
                "--num-speculative-tokens is {k}, but {} declares the MEF was \
                 compiled for K = {compiled}; the draft tensors are shaped for \
                 exactly K and a mismatch misfeeds the graph silently",
                sidecar(),
            ));
        }
        Some(_) => {}
        None => undeclared("num_speculative_tokens")?,
    }

    check_spec_block(
        shape_field("spec_block_size"),
        drafter_block.unwrap_or(k + 1),
        k,
        algorithm,
        supports_truncation,
        &sidecar(),
    )?;

    // Present-but-null records the default, mirroring `kv_cache_dtype` in
    // `check_mef_runtime_shapes`. An absent key is silence, which only MTP
    // tolerates: a block drafter fills this cache from its own export, so
    // an unrecorded dtype is exactly the mismatch this check exists for.
    match shapes.and_then(|s| s.get("draft_kv_cache_dtype")) {
        Some(declared) => {
            // No runtime dtype means no draft group was configured, so
            // there is nothing to disagree with what the MEF declares.
            if let Some(runtime) = draft_kv_cache_dtype {
                let declared = declared.as_str().unwrap_or(DEFAULT_KV_CACHE_DTYPE);
                if declared != runtime {
                    return Err(format!(
                        "the spec draft KV cache is configured as {runtime}, but {} \
                         declares the MEF writes {declared} into it; the draft cache's \
                         dtype comes from the drafter's export and cannot be adjusted \
                         by flags",
                        sidecar(),
                    ));
                }
            }
        }
        None => undeclared("draft_kv_cache_dtype")?,
    }

    Ok(rollback)
}

/// The export's drafter block must be exactly the one the flags imply: a
/// block is one anchor plus K draft tokens, so the flag implies the block,
/// and the sidecar records the export's explicitly so an internally
/// inconsistent export is also caught. Block size is a structural property
/// of the drafter (the convolution zeroes its `t-1` tap at block-local
/// position 0), so a mismatch is a hard error rather than the warning
/// `SGLang` gives — MTP has no block and never records one, so absence is an error
/// only for a block-drafting algorithm. A drafter whose K is decoupled from
/// its block is the exception: its block is the registry's, whatever K is.
///
/// With truncation support, the export records the requested width rather
/// than the trained block. Without it, the registry block must match exactly.
fn check_spec_block(
    compiled: Option<usize>,
    expected: usize,
    k: usize,
    algorithm: SpecAlgorithm,
    supports_truncation: bool,
    sidecar: &str,
) -> Result<(), String> {
    let accepted = |compiled: usize| {
        if supports_truncation {
            compiled == k
        } else {
            compiled == expected
        }
    };
    match compiled {
        Some(compiled) if !accepted(compiled) => Err(format!(
            "--num-speculative-tokens {k} with this drafter needs a block of \
             {expected}{}, but {sidecar} declares the MEF was exported at block \
             size {compiled}; a block-size mismatch changes the drafter's \
             graph with no crash and no warning",
            if supports_truncation {
                format!(" (or a truncated block of {k})")
            } else {
                String::new()
            },
        )),
        None if matches!(
            algorithm,
            SpecAlgorithm::Dflash2 | SpecAlgorithm::Dflash | SpecAlgorithm::Dspark
        ) =>
        {
            Err(format!(
                "{sidecar} declares no spec_block_size, so --spec-algorithm \
             {algorithm} cannot be checked against the artifact; re-export \
             with a gen_mef that records it",
            ))
        }
        _ => Ok(()),
    }
}

/// The rollback mode the sidecar records, refusing anything the engine has no
/// adapter for: absent or `snapshot` is the pre-ring default, `ring` is only
/// the Qwen MTP and `DFlash2` graphs' to declare (both roll their recurrent
/// state back through `Qwen3_5RecurrentState`), and `replay` only a `DSpark`
/// graph's (Nemotron-H's), whose model [`check_replay_rollback`] checks. An
/// entry that is not a mode name is refused rather than read as the snapshot
/// default, which would bind whatever rollback ABI it names through the
/// snapshot state tail.
fn rollback_mode_of(
    parsed: &serde_json::Value,
    algorithm: SpecAlgorithm,
    sidecar: &str,
) -> Result<StateRollback, String> {
    if parsed
        .get("runtime_shapes")
        .and_then(|shapes| shapes.get("recurrent_state_rollback"))
        .is_some_and(|value| !value.is_string())
    {
        return Err(format!(
            "{sidecar} declares a recurrent_state_rollback entry that is not a \
             mode name, which this engine cannot bind; re-export with a gen_mef \
             this build knows"
        ));
    }
    match shapes_in(parsed, "recurrent_state_rollback") {
        None | Some("snapshot") => Ok(StateRollback::Snapshot),
        Some("replay") if algorithm == SpecAlgorithm::Dspark => Ok(StateRollback::Replay),
        Some("ring") => {
            if !matches!(algorithm, SpecAlgorithm::Mtp | SpecAlgorithm::Dflash2) {
                return Err(format!(
                    "{sidecar} declares recurrent_state_rollback ring, but the \
                     {algorithm} graph keeps the snapshot state tail; only the \
                     Qwen MTP and DFlash2 graphs have a ring export",
                ));
            }
            Ok(StateRollback::Ring)
        }
        Some(other) => Err(format!(
            "{sidecar} declares recurrent_state_rollback {other:?}, which is \
             not 'snapshot', 'ring' or a DSpark graph's 'replay'; re-export \
             with a gen_mef that records the mode",
        )),
    }
}

/// Read a string field the sidecar records under `runtime_shapes`.
fn shapes_in<'a>(parsed: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    parsed
        .get("runtime_shapes")
        .and_then(|s| s.get(key))
        .and_then(serde_json::Value::as_str)
}

/// Sampled rows share a spec batch only when acceptance keys each row off its
/// own seed. A spec boot has no other graph for them, so a stochastic export
/// that drew every row from row 0's would boot and then refuse every sampled
/// request; such an export is refused here, and a greedy one is taken as the
/// export's stated choice.
fn check_spec_acceptance(parsed: &serde_json::Value, sidecar: &str) -> Result<(), String> {
    match parsed.get("acceptance_mode").and_then(|v| v.as_str()) {
        Some("greedy") => Ok(()),
        Some("stochastic") => {
            let per_row = parsed
                .get("per_row_sampling_acceptance")
                .and_then(serde_json::Value::as_bool);
            if per_row == Some(true) {
                Ok(())
            } else {
                Err(format!(
                    "{sidecar} declares stochastic acceptance without \
                     per_row_sampling_acceptance, so sampled rows could not share \
                     a spec batch; re-export with a gen_mef that lists this \
                     architecture as per-row"
                ))
            }
        }
        Some(other) => Err(format!(
            "{sidecar} declares unknown acceptance_mode {other:?}"
        )),
        None => Err(format!(
            "{sidecar} declares no acceptance_mode, so the spec MEF's sampling cannot \
             be checked against the artifact; re-export with a gen_mef that records it"
        )),
    }
}

/// Which sampler the executor builds.
///
/// No "unspecified" variant: [`Self::resolve`] settles the choice at the CLI
/// edge, so no downstream reader re-derives it from a sentinel path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SamplerSource {
    Mef(String),
    /// Masks, but reads no sampling parameter, so the engine refuses sampled
    /// requests.
    HostArgmax,
}

impl SamplerSource {
    #[must_use]
    pub fn mef_path(&self) -> Option<&str> {
        match self {
            Self::Mef(path) => Some(path),
            Self::HostArgmax => None,
        }
    }

    /// An explicit path wins. `no_sampler` picks the fallback, and
    /// `spec_enabled` allows omitting the flag because the fused spec MEF
    /// samples internally. An empty `explicit` counts as absent.
    ///
    /// Never infers a path: a sampler MEF's shapes are not introspectable
    /// through the bridge, so one built at other shapes loads and runs.
    pub fn resolve(
        explicit: Option<&str>,
        no_sampler: bool,
        spec_enabled: bool,
    ) -> Result<Self, SamplerUnspecified> {
        if let Some(path) = explicit.filter(|p| !p.is_empty()) {
            return Ok(Self::Mef(path.to_owned()));
        }
        if no_sampler || spec_enabled {
            return Ok(Self::HostArgmax);
        }
        Err(SamplerUnspecified)
    }
}

/// See [`SamplerSource::resolve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerUnspecified;

impl std::fmt::Display for SamplerUnspecified {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "no sampler selected: pass --sampler <mef> for the sampler MEF gen_mef exports \
             beside the model, or --no-sampler to run the host argmax fallback (which refuses \
             sampled and structured-output requests). The path is required because a sampler \
             MEF built at other shapes loads and runs undetected.",
        )
    }
}

impl std::error::Error for SamplerUnspecified {}

/// Everything the runtime needs to know about the fused spec MEF, resolved
/// from ONE manifest read and ONE hash of the MEF bytes.
///
/// The per-path helpers above re-read and re-hash on every call, so two call
/// sites could observe DIFFERENT file bytes if the path were replaced
/// mid-startup — letting a capability resolved from a newer export ride along
/// with older loaded bytes (wrong sampling semantics, no error anywhere).
/// Resolving once into this record and threading it (via
/// [`Config::spec_mef_capabilities`]) gives every consumer the same snapshot,
/// and [`Self::verify_binding`] re-hashes at load time so the bytes the
/// runtime commits to are the bytes the record described.
#[allow(clippy::struct_excessive_bools)] // Independent capabilities, not a state.
#[derive(Clone, Debug)]
pub struct SpecMefCapabilities {
    /// The path this record was resolved from.
    pub spec_mef_path: String,
    /// SHA-256 of the MEF bytes hashed at resolution; `None` when unreadable.
    pub mef_sha256: Option<String>,
    /// Declared acceptance mode; `None` when the manifest is missing,
    /// unusable, or declares none (see [`Self::manifest_error`]).
    pub acceptance_mode: Option<SpecAcceptanceMode>,
    /// Manifest `per_row_sampling_acceptance` (fail-closed: a missing, stale,
    /// or undeclared manifest reads `false`).
    pub per_row_sampling: bool,
    /// Manifest `runtime_shapes.draft_proposal`: the drafter proposes
    /// `sampled` distributions instead of argmax drafts. A missing key
    /// reads argmax — the export default — and a malformed one refuses.
    pub samples_proposals: bool,
    /// Manifest `bitmask_acceptance`: acceptance masks the target logits with
    /// the grammar bitmask before selecting a token. Independent of
    /// the acceptance mode — a greedy MEF can declare it — and
    /// fail-closed like the rest.
    pub bitmask_acceptance: bool,
    /// Whether the graph takes image embeddings: MAX's unified spec-decode
    /// signature puts them right after `tokens`, so the sidecar's input 1 is
    /// a rank-2 bfloat16 tensor. Fail-closed like the rest.
    pub image_inputs: bool,
    /// Whether every paged KV leaf ends with its mixed-step split record
    /// (the sidecar's `kv_mixed_step_split`). Fail-closed like the rest.
    pub mixed_step_split: bool,
    /// The confidence outputs the sidecar's top-level `per_row_verify`
    /// declares, read from the same hash-verified manifest as every other
    /// field. Fail-closed like the rest: a missing, stale, or malformed
    /// manifest reads no per-row verify. The fail-closed pairing against
    /// the registered drafter is [`spec_confidence_outputs`], at the boot
    /// that knows the model.
    pub confidence_outputs: ConfidenceOutputs,
    /// Why the sidecar's `per_row_verify`, `draft_score_source` or
    /// `runtime_shapes.draft_proposal` declaration did not parse, when
    /// it did not: authoritative here, and copied into `manifest_error`
    /// only when that is empty (the acceptance-mode error keeps priority),
    /// so [`spec_confidence_outputs`] can refuse the boot without
    /// re-parsing the manifest.
    pub confidence_parse_error: Option<String>,
    /// Digest of the sidecar's `drafter` record
    /// (`DrafterProvenance::identity_digest`), or `None` when the export
    /// records none or the record does not parse. Every drafter whose
    /// context KV rides the dKV store records one, and a boot the dKV tier
    /// attaches on re-parses the record strictly in
    /// [`Config::validate_spec_drafter_files`], refusing without it — as
    /// every boot of a Block drafter does — so a dropped parse only
    /// downgrades this term, never a gated boot.
    /// Threaded into the dKV store hash (v5), so a restart on a revised
    /// drafter rekeys the share instead of restoring stale KV.
    pub drafter_digest: Option<String>,
    /// Manifest `synthetic_acceptance_length`: the mean accepted length a
    /// benchmarking-only synthetic verdict targets, or `None` when the graph
    /// verifies for real. A missing or unusable manifest reads `None`; a
    /// malformed value is the error.
    pub synthetic_acceptance_length: Result<Option<f64>, String>,
    /// Why `acceptance_mode` is `None`, when it is.
    pub manifest_error: Option<String>,
}

/// The sidecar's `synthetic_acceptance_length`: a missing or null key is a
/// real verdict, and anything but a number is a refusal.
fn sidecar_synthetic_acceptance_length(parsed: &serde_json::Value) -> Result<Option<f64>, String> {
    match parsed.get("synthetic_acceptance_length") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value.as_f64().map(Some).ok_or_else(|| {
            format!(
                "synthetic_acceptance_length is recorded as {value}, not a number; the \
                 boot refuses to serve a verdict it cannot parse"
            )
        }),
    }
}

/// Whether a spec MEF's sidecar declares image-embedding inputs, which MAX's
/// unified spec-decode signature places right after `tokens`.
#[must_use]
pub fn sidecar_declares_image_inputs(sidecar: &serde_json::Value) -> bool {
    sidecar
        .get("inputs")
        .and_then(serde_json::Value::as_array)
        .and_then(|inputs| {
            inputs
                .iter()
                .find(|entry| entry.get("index").and_then(serde_json::Value::as_u64) == Some(1))
        })
        .is_some_and(|entry| {
            entry.get("dtype").and_then(serde_json::Value::as_str) == Some("DType.bfloat16")
                && entry
                    .get("shape")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|shape| shape.len() == 2)
        })
}

/// Whether a spec MEF's sidecar records the four presence/frequency penalty
/// inputs, which `gen_mef --logit-penalties` declares last.
#[must_use]
pub fn sidecar_declares_penalties(sidecar: &serde_json::Value) -> bool {
    sidecar
        .get("runtime_shapes")
        .and_then(|shapes| shapes.get("logit_penalties"))
        .and_then(serde_json::Value::as_bool)
        == Some(true)
}

/// The sidecar's `per_row_verify` marker: a missing or null key is
/// unset, and a malformed one is a refusal. The one parse both the
/// capability record and the boot's layout read.
pub(crate) fn sidecar_per_row_verify(parsed: &serde_json::Value) -> Result<bool, String> {
    match parsed.get("per_row_verify") {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(serde_json::Value::Bool(set)) => Ok(*set),
        Some(other) => Err(format!(
            "per_row_verify is recorded as {other}, not a boolean; \
             the boot refuses to serve the per-row verify it cannot \
             parse"
        )),
    }
}

/// Reads the sidecar's confidence-output declarations (top-level
/// `per_row_verify`, `runtime_shapes.draft_score_source`) the way
/// [`SpecMefCapabilities::resolve`] reads every capability: a missing or
/// null key is unset, and a malformed one is a refusal. The reason is
/// [`SpecMefCapabilities::confidence_parse_error`] (copied into
/// `manifest_error` only when that is empty), which
/// [`spec_confidence_outputs`] refuses with.
///
/// An absent source under `per_row_verify` reads head-free: a per-row
/// export always emits scores, and the head-free spelling is what
/// base-era per-row MEFs, which never recorded the key, compute.
fn sidecar_confidence_outputs(parsed: &serde_json::Value) -> Result<ConfidenceOutputs, String> {
    let verify_lengths = sidecar_per_row_verify(parsed)?;
    let source = sidecar_draft_score_source(parsed)?;
    let source = match (verify_lengths, source) {
        (true, None) => Some(crate::model_registry::DraftScoreSource::HeadFree),
        (_, source) => source,
    };
    Ok(ConfidenceOutputs {
        verify_lengths,
        source,
    })
}

/// The sidecar's `runtime_shapes.draft_score_source`: a missing or null
/// key is unset, and a malformed one is a refusal — the boot never serves
/// a score-on MEF whose source it could not parse.
fn sidecar_draft_score_source(
    parsed: &serde_json::Value,
) -> Result<Option<crate::model_registry::DraftScoreSource>, String> {
    use crate::model_registry::DraftScoreSource;
    let spellings = || {
        DraftScoreSource::ALL
            .iter()
            .map(|s| format!("\"{}\"", s.as_str()))
            .collect::<Vec<_>>()
            .join(" or ")
    };
    match parsed
        .get("runtime_shapes")
        .and_then(|shapes| shapes.get("draft_score_source"))
    {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(name)) => DraftScoreSource::ALL
            .into_iter()
            .find(|s| s.as_str() == name)
            .map_or_else(
                || {
                    Err(format!(
                        "runtime_shapes.draft_score_source is recorded as {name:?}, \
                         not {valid}; the boot refuses to serve the \
                         scores it cannot parse",
                        valid = spellings()
                    ))
                },
                |source| Ok(Some(source)),
            ),
        Some(other) => Err(format!(
            "runtime_shapes.draft_score_source is recorded as {other}, \
             not the string {valid}; the boot refuses to \
             serve the scores it cannot parse",
            valid = spellings()
        )),
    }
}

impl SpecMefCapabilities {
    /// The fail-closed record, built without touching the MEF or its
    /// manifest. Only a boot with spec off resolves to this: every capability
    /// is `false`, which is what a non-spec boot would read anyway.
    #[must_use]
    pub fn unresolved(spec_mef_path: &str) -> Self {
        Self {
            spec_mef_path: spec_mef_path.to_owned(),
            mef_sha256: None,
            acceptance_mode: None,
            per_row_sampling: false,
            samples_proposals: false,
            bitmask_acceptance: false,
            image_inputs: false,
            mixed_step_split: false,
            confidence_outputs: ConfidenceOutputs::default(),
            confidence_parse_error: None,
            drafter_digest: None,
            synthetic_acceptance_length: Ok(None),
            manifest_error: Some(
                "speculative decoding is off, so the spec MEF's capabilities were \
                 left unresolved (fail-closed)"
                    .to_owned(),
            ),
        }
    }

    /// Resolves the record from the sidecar manifest beside `spec_mef_path`,
    /// hashing the MEF bytes exactly once. Never fails: an unreadable MEF or
    /// manifest resolves to the fail-closed record (no mode, no per-row) with
    /// the reason kept in [`Self::manifest_error`].
    #[must_use]
    pub fn resolve(spec_mef_path: &str) -> Self {
        let mut caps = Self {
            spec_mef_path: spec_mef_path.to_owned(),
            mef_sha256: None,
            acceptance_mode: None,
            per_row_sampling: false,
            samples_proposals: false,
            bitmask_acceptance: false,
            image_inputs: false,
            mixed_step_split: false,
            confidence_outputs: ConfidenceOutputs::default(),
            confidence_parse_error: None,
            drafter_digest: None,
            synthetic_acceptance_length: Ok(None),
            manifest_error: None,
        };
        let sidecar = input_spec_path(spec_mef_path);
        let manifest = crate::mef_hash::mef_sha256(spec_mef_path)
            .and_then(|hash| {
                caps.mef_sha256 = Some(hash);
                std::fs::read_to_string(&sidecar).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        format!(
                            "{} does not exist, so the MEF's capabilities are \
                             undeclared (re-export with gen_mef --input-spec)",
                            sidecar.display()
                        )
                    } else {
                        format!("cannot read {}: {e}", sidecar.display())
                    }
                })
            })
            .and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(&raw)
                    .map_err(|e| format!("cannot parse {}: {e}", sidecar.display()))
            })
            .and_then(|parsed| {
                let declared = parsed
                    .get("mef_sha256")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        format!(
                            "{} has no mef_sha256 (manifest predates MEF binding; \
                             re-export with gen_mef --input-spec)",
                            sidecar.display()
                        )
                    })?;
                if Some(declared) != caps.mef_sha256.as_deref() {
                    return Err(format!(
                        "{} describes a different MEF (manifest sha256 {declared}, \
                         loaded MEF {}); refusing to trust it",
                        sidecar.display(),
                        caps.mef_sha256.as_deref().unwrap_or("<unreadable>"),
                    ));
                }
                Ok(parsed)
            });
        match manifest {
            Ok(parsed) => Self::resolve_manifest(&mut caps, &parsed, &sidecar),
            Err(err) => caps.manifest_error = Some(err),
        }
        caps.log_resolution();
        caps
    }

    /// Fills `caps` from a manifest that was read, parsed and bound to the
    /// MEF's own hash; every other path keeps the fail-closed defaults.
    fn resolve_manifest(caps: &mut Self, parsed: &serde_json::Value, sidecar: &std::path::Path) {
        caps.acceptance_mode = match parsed.get("acceptance_mode").and_then(|v| v.as_str()) {
            Some("stochastic") => Some(SpecAcceptanceMode::Stochastic),
            Some("greedy") => Some(SpecAcceptanceMode::Greedy),
            Some(other) => {
                caps.manifest_error = Some(format!(
                    "{} declares unknown acceptance_mode {other:?}",
                    sidecar.display()
                ));
                None
            }
            None => {
                caps.manifest_error = Some(format!(
                    "{} has no acceptance_mode key (MEF predates the \
                     manifest; re-export with gen_mef --input-spec to \
                     declare it)",
                    sidecar.display()
                ));
                None
            }
        };
        caps.per_row_sampling = parsed
            .get("per_row_sampling_acceptance")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        match crate::sampled_proposals::draft_proposal(parsed) {
            Ok(samples_proposals) => caps.samples_proposals = samples_proposals,
            Err(err) => {
                caps.confidence_parse_error = Some(err);
                if caps.manifest_error.is_none() {
                    caps.manifest_error = caps.confidence_parse_error.clone();
                }
            }
        }
        caps.bitmask_acceptance = parsed
            .get("bitmask_acceptance")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        caps.image_inputs = sidecar_declares_image_inputs(parsed);
        caps.mixed_step_split = crate::mixed_step_split::sidecar_declares_mixed_step_split(parsed);
        match sidecar_confidence_outputs(parsed) {
            Ok(confidence_outputs) => caps.confidence_outputs = confidence_outputs,
            Err(err) => {
                caps.confidence_parse_error = Some(err);
                if caps.manifest_error.is_none() {
                    caps.manifest_error = caps.confidence_parse_error.clone();
                }
            }
        }
        caps.drafter_digest = crate::drafter_provenance::DrafterProvenance::from_sidecar(parsed)
            .ok()
            .map(|drafter| drafter.identity_digest());
        caps.synthetic_acceptance_length = sidecar_synthetic_acceptance_length(parsed);
    }

    /// Whether the MEF declares stochastic acceptance. Missing or unusable
    /// manifests read `false`: "unknown" is never treated as a capability.
    #[must_use]
    pub fn stochastic(&self) -> bool {
        matches!(self.acceptance_mode, Some(SpecAcceptanceMode::Stochastic))
    }

    /// Whether the fused graph may serve sampled rows: a declared stochastic
    /// export whose acceptance samples each row with its own parameters. A
    /// spec boot has no other graph to serve them on, so there is no opt-in.
    #[must_use]
    pub fn samples_rows(&self) -> bool {
        self.stochastic() && self.per_row_sampling
    }

    /// Reports what this record grants, once. A spec boot asks
    /// [`Self::samples_rows`] from the validator and both engine
    /// constructors, so the verdict cannot narrate itself.
    fn log_resolution(&self) {
        match (self.acceptance_mode, &self.manifest_error) {
            (Some(SpecAcceptanceMode::Stochastic), _) if self.per_row_sampling => {
                tracing::info!(
                    spec_mef_path = %self.spec_mef_path,
                    bitmask_acceptance = self.bitmask_acceptance,
                    "sampled-row spec admission enabled"
                );
            }
            (Some(SpecAcceptanceMode::Stochastic), _) => {
                tracing::warn!(
                    spec_mef_path = %self.spec_mef_path,
                    bitmask_acceptance = self.bitmask_acceptance,
                    "the fused spec MEF declares no per_row_sampling_acceptance; refusing \
                     sampled requests (re-export with a current gen_mef --input-spec)"
                );
            }
            (Some(mode), _) => {
                tracing::warn!(
                    ?mode,
                    spec_mef_path = %self.spec_mef_path,
                    bitmask_acceptance = self.bitmask_acceptance,
                    "the fused spec MEF declares non-stochastic acceptance; refusing \
                     sampled requests"
                );
            }
            (None, err) => {
                tracing::warn!(
                    err = %err.as_deref().unwrap_or("no acceptance mode resolved"),
                    spec_mef_path = %self.spec_mef_path,
                    "the fused spec MEF's acceptance mode could not be verified; refusing \
                     sampled requests"
                );
            }
        }
    }

    /// Re-hashes the MEF at `spec_mef_path` and compares against the hash this
    /// record was resolved from. Call at the moment the runtime commits to the
    /// file's bytes (`load_mef`), so a path replaced between resolution and
    /// load fails loudly instead of serving capabilities the loaded graph does
    /// not have. A record with no hash (resolution skipped or the artifact was
    /// absent) verifies trivially: it is fail-closed, so no loaded bytes can
    /// receive a capability from it.
    ///
    /// # Errors
    /// The mismatch (or unreadability) to report before refusing to start.
    pub fn verify_binding(&self) -> Result<(), String> {
        self.verify_binding_at(&self.spec_mef_path)
    }

    /// Same check as [`Self::verify_binding`], hashing `load_path` instead of
    /// the published path. Pass the staged hardlink ([`StagedMef`]) that
    /// `load_mef` will actually open, so verification and load see the same
    /// inode — hashing the published path leaves a window where an atomic
    /// rename between the hash and the open swaps the bytes underneath.
    ///
    /// # Errors
    /// The mismatch (or unreadability) to report before refusing to start.
    pub fn verify_binding_at(&self, load_path: &str) -> Result<(), String> {
        let Some(expected) = self.mef_sha256.as_deref() else {
            // Nothing to bind to, so nothing the loaded bytes could
            // contradict — but every capability this boot might have used is
            // off, which is worth saying whatever the boot asked for.
            tracing::warn!(
                spec_mef_path = %self.spec_mef_path,
                reason = self.manifest_error.as_deref().unwrap_or("unknown"),
                "spec MEF capabilities were resolved without the artifact and \
                 stay fail-closed: greedy-only spec admission, and no grammar \
                 bitmask acceptance"
            );
            return Ok(());
        };
        let actual = crate::mef_hash::mef_sha256(load_path)?;
        if actual != expected {
            return Err(format!(
                "spec MEF {load_path} changed since its capabilities were \
                 resolved (resolved sha256 {expected}, loading {actual}); the \
                 resolved sampling capabilities do not describe these bytes"
            ));
        }
        Ok(())
    }
}

/// A private hardlink pinning a MEF's inode from verification through
/// load.
///
/// [`SpecMefCapabilities::verify_binding`] hashes a path and `load_mef` then
/// reopens it, so an atomic rename replacing the published path between the
/// two loads bytes the verification never saw (verified A, loaded B). A
/// hardlink created BEFORE verification pins the inode — renaming a new file
/// over the published name cannot change what the staged link refers to — so
/// hashing and loading the staged path closes the window. The link lives in
/// the MEF's own directory (same filesystem by construction) and is unlinked
/// on drop, after the load.
///
/// Spec capability records retain parsed sidecar values. Each caller
/// verifies and loads the same pinned inode; a spec loader that must not load
/// unverified bytes requires staging to succeed rather than falling back to
/// the public path.
pub struct StagedMef {
    staged_path: String,
}

impl StagedMef {
    /// Stages `mef_path` behind a private hardlink, or `None` (with a
    /// warning) when the link cannot be created — permissions, or a
    /// filesystem without hardlinks. The caller decides whether an unpinned
    /// fallback is supported or startup must fail.
    #[must_use]
    pub fn stage(mef_path: &str) -> Option<Self> {
        // `hard_link` does not dereference its source, so linking a symlinked
        // published path would pin the symlink and not the bytes.
        let published = match std::fs::canonicalize(mef_path) {
            Ok(target) => target,
            Err(err) => {
                tracing::warn!(%err, mef_path, "cannot resolve the MEF to stage it");
                return None;
            }
        };
        let file_name = published.file_name()?.to_str()?;
        let staged = published.with_file_name(staged_link_name(file_name));
        let staged_path = staged.to_str()?.to_owned();
        match std::fs::hard_link(&published, &staged) {
            Ok(()) => Some(Self { staged_path }),
            Err(err) => {
                tracing::warn!(%err, mef_path, "cannot hardlink-stage the MEF");
                None
            }
        }
    }

    /// The pinned path to hash and load.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.staged_path
    }
}

/// Pid alone repeats across replicas' pid namespaces; a name collision fails
/// `hard_link` with EEXIST, a failed stage for the caller, never stealing a
/// link.
fn staged_link_name(file_name: &str) -> String {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|since| u64::try_from(since.as_nanos()).ok())
        .unwrap_or_default();
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!(
        ".{file_name}.staged.{}.{nanos:x}.{seq:x}",
        std::process::id()
    )
}

impl Drop for StagedMef {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.staged_path);
    }
}

/// Per-`Config` cache for the resolved [`SpecMefCapabilities`].
///
/// Equality-transparent so a resolved and an unresolved but otherwise
/// identical `Config` still compare equal; clones inherit the resolved
/// snapshot, which is what threads one resolution through the scheduler's and
/// executor's `Config` copies.
#[derive(Clone, Debug, Default)]
pub struct SpecMefCapabilitiesCache(
    std::sync::OnceLock<std::sync::Arc<SpecMefCapabilities>>,
    std::sync::OnceLock<(String, SpecAlgorithm, SpecCapabilities)>,
);

/// Executables resident for a resolved serving configuration: the base
/// executable, or, with speculative decoding on, the fused spec graph alone,
/// which serves every forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutableLoad {
    Base,
    SpecOnly,
}

impl ExecutableLoad {
    #[must_use]
    pub fn loads_base(self) -> bool {
        self != Self::SpecOnly
    }
}

/// The row kinds the fused spec graph serves, resolved once at startup from
/// the registry and the spec MEF's capability record. Every forward of a spec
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
    /// A mixed prefill+decode batch may verify drafts
    /// ([`Config::mixed_verify_in_effect`]).
    pub mixed_verify: bool,
    /// A mixed verify step may carry grammar rows
    /// ([`crate::model_registry::supports_spec_mixed_grammar`]).
    pub mixed_verify_grammar: bool,
    /// Rows carrying a nonzero `presence_penalty`/`frequency_penalty` may be
    /// admitted at all. No pipeline artifact's spec graph applies a penalty;
    /// its boot leaves this off for a `DSpark` drafter, whose admission
    /// refuses such a row as the registry's `DSpark` drafters do, and sets it
    /// for every other drafter, which serves the row unpenalized. The
    /// registry boot sets it and answers per backend instead
    /// ([`Self::admits_penalties`]).
    pub penalty_rows: bool,
    pub drafter: Option<crate::model_registry::DrafterDescriptor>,
}

impl SpecCapabilities {
    #[must_use]
    pub fn backend(self) -> crate::model_registry::SpecBackend {
        self.drafter
            .map_or(crate::model_registry::SpecBackend::Standard, |d| d.backend)
    }

    /// Whether a request carrying `presence_penalty`/`frequency_penalty` may be
    /// submitted against this spec graph.
    ///
    /// The graph must admit penalized rows at all ([`Self::penalty_rows`]),
    /// and the backend must keep penalty state
    /// ([`SpecBackend::takes_penalties`]).
    #[must_use]
    pub fn admits_penalties(self) -> bool {
        self.penalty_rows && self.backend().takes_penalties()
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

/// Equality-transparent, and soundly so: the cached record is a function of
/// `spec.spec_mef_path` (which `Config`'s derived `PartialEq` compares, and
/// which is immutable once resolved), whether spec is on, and the bytes at
/// that path when resolution ran. Two `Config`s equal in their
/// compared fields can therefore still cache records resolved from different
/// bytes, which [`SpecMefCapabilities::verify_binding_at`] refuses at load.
impl PartialEq for SpecMefCapabilitiesCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Config {
    /// Resolves registry execution semantics against the shared MEF snapshot.
    /// Prime this before cloning the startup configuration for consumers.
    #[must_use]
    pub fn spec_capabilities(&self, model: &ModelParams) -> SpecCapabilities {
        let (model_name, algorithm, caps) = self.spec_mef_caps.1.get_or_init(|| {
            let mef = self.spec_mef_capabilities();
            let drafter = self
                .spec
                .enabled
                .then(|| crate::model_registry::spec_drafter(&model.name, self.spec.algorithm))
                .flatten();
            let gemma_mtp = self.loads_gemma_mtp(model);
            (
                model.name.clone(),
                self.spec.algorithm,
                SpecCapabilities {
                    sampled_rows: self.sampled_rows(model, &mef),
                    grammar_rows: self.spec.enabled && mef.bitmask_acceptance,
                    vision_rows: gemma_mtp
                        || drafter
                            .is_some_and(|d| d.spec_graph_vision.takes_images(mef.image_inputs)),
                    mixed_verify: self.mixed_verify_in_effect(model),
                    mixed_verify_grammar: self.mixed_verify_in_effect(model)
                        && mef.bitmask_acceptance
                        && crate::model_registry::supports_spec_mixed_grammar(&model.name),
                    // The backend and drafter answer for the registry's graphs.
                    penalty_rows: true,
                    drafter,
                },
            )
        });
        assert_eq!(
            model_name, &model.name,
            "resolved drafter belongs to another model"
        );
        assert_eq!(
            *algorithm, self.spec.algorithm,
            "spec algorithm changed after startup resolution"
        );
        *caps
    }

    /// Positions a speculative step's draft block writes past its verify.
    #[must_use]
    pub fn spec_block_reach(&self, model: &ModelParams) -> usize {
        if self.spec.enabled {
            crate::model_registry::spec_draft_block_size(&model.name, self.spec.algorithm)
                .unwrap_or(0)
        } else {
            0
        }
    }

    /// Positions a drafter whose draft writes K sets, not a trained block,
    /// writes past the verify: the draft loop's `K - 1`. 0 for a drafter
    /// without a draft cache, which writes no draft KV.
    #[must_use]
    pub fn k_draft_reach(&self, model: &ModelParams) -> usize {
        let algorithm = self.spec.algorithm;
        let writes_draft_kv =
            !crate::model_registry::spec_draft_kv_groups(&model.name, algorithm).is_empty();
        if !self.spec.enabled || self.spec_block_reach(model) > 0 || !writes_draft_kv {
            return 0;
        }
        self.spec.k.saturating_sub(1)
    }

    /// The speculative settings the legacy boot resolves for `model`.
    #[must_use]
    pub fn speculation(&self, model: &ModelParams) -> Speculation {
        Speculation {
            enabled: self.spec.enabled,
            k: self.spec.k,
            mixed_width: self.spec_mixed_width(),
            // The legacy boot keeps its documented mixed width.
            mixed_follows_schedule: false,
            capabilities: self.spec_capabilities(model),
            block_reach: self.spec_block_reach(model),
            k_draft_reach: self.k_draft_reach(model),
            per_row_verify: self.per_row_verify_in_effect(),
        }
    }

    /// The MEF whose EPLB sidecar describes the counting graph: the base
    /// MEF, or on a spec-only boot (which has none) the fused spec MEF.
    #[must_use]
    pub fn eplb_mef_path(&self) -> &str {
        if self.model_path.is_empty() {
            &self.spec.spec_mef_path
        } else {
            &self.model_path
        }
    }

    /// Resolves the resident executables: with speculative decoding on, the
    /// fused spec graph serves every forward and boots alone.
    #[must_use]
    pub fn executable_load(&self) -> ExecutableLoad {
        if self.spec.enabled {
            ExecutableLoad::SpecOnly
        } else {
            ExecutableLoad::Base
        }
    }

    /// Validates the inputs a spec-only boot needs.
    ///
    /// # Errors
    /// Missing speculative artifacts, or a vision MEF beside a spec graph that
    /// takes no image rows.
    pub fn validate_executable_load(&self, model: &ModelParams) -> Result<(), String> {
        if self.spec.enabled
            && !self.vision_mef_path.is_empty()
            && !self.spec_capabilities(model).vision_rows
        {
            return Err(
                "--vision-mef-path needs a spec MEF whose fused graph takes image embeddings; \
                 re-export the spec MEF with a current gen_mef, or serve without the vision \
                 MEF (`DFlash2`'s graph takes none)"
                    .to_owned(),
            );
        }
        if self.executable_load() == ExecutableLoad::SpecOnly
            && (self.spec.spec_mef_path.is_empty()
                || self.spec.spec_model_path.is_empty() && self.needs_spec_model_path(model))
        {
            return Err("spec-only serving requires the spec MEF and drafter weights".to_owned());
        }
        Ok(())
    }

    /// The adapter backend the registry declares for this model, without
    /// resolving the spec MEF or priming the capability cache.
    ///
    /// Pre-artifact validation (CLI/benchmark guards) runs before the startup
    /// snapshot is primed and may see more than one model, so it must not
    /// touch the once-per-Config cache. Runtime readiness is still checked
    /// after the executor is initialized.
    #[must_use]
    pub fn spec_declared_backend(&self, model: &ModelParams) -> crate::model_registry::SpecBackend {
        if !self.spec.enabled {
            return crate::model_registry::SpecBackend::Standard;
        }
        crate::model_registry::spec_drafter(&model.name, self.spec.algorithm)
            .map_or(crate::model_registry::SpecBackend::Standard, |d| d.backend)
    }

    /// The fused spec MEF's capability record, resolved once per `Config`
    /// instance (one manifest read + one MEF hash); clones inherit the
    /// resolved snapshot. `spec.spec_mef_path` is immutable once resolved:
    /// mutating it afterwards panics rather than silently re-resolving, which
    /// would hand different consumers records for different files. Production
    /// sets the path once before first use; a test that must re-point it
    /// resets `spec_mef_caps` to a fresh default alongside the mutation.
    ///
    /// A boot with spec off resolves fail-closed without reading or hashing
    /// the MEF at all; every spec boot resolves for real.
    #[must_use]
    pub fn spec_mef_capabilities(&self) -> std::sync::Arc<SpecMefCapabilities> {
        let caps = self.spec_mef_caps.0.get_or_init(|| {
            std::sync::Arc::new(if self.spec.enabled {
                SpecMefCapabilities::resolve(&self.spec.spec_mef_path)
            } else {
                SpecMefCapabilities::unresolved(&self.spec.spec_mef_path)
            })
        });
        assert_eq!(
            caps.spec_mef_path, self.spec.spec_mef_path,
            "spec.spec_mef_path was mutated after its capability record was \
             resolved; the path is immutable once resolved (tests re-pointing \
             it must reset spec_mef_caps to a fresh default)"
        );
        std::sync::Arc::clone(caps)
    }
}

/// Default for [`Config::grammar_cache_max_bytes`]: room for a few large
/// tool-schema grammars (2-3 GB each at 80 tools) without letting the cache
/// outgrow a decode pod.
pub const DEFAULT_GRAMMAR_CACHE_MAX_BYTES: usize = 8 << 30;

/// Default for [`Config::dp_prefill_balance_threshold`]: the replicas' mean
/// prompt tokens at three quarters of the busiest replica's. At DP2 that is
/// the other replica carrying half as much, the middle of the TTFT vs TPOT
/// range `sched-sim` swept; it holds a lone prompt at every degree.
pub const DEFAULT_DP_PREFILL_BALANCE_THRESHOLD: f64 = 0.75;

/// The cache length the boot's adaptive-width cost replays run at when
/// `--adaptive-speculative-cost-context-length` is unset.
pub const DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH: usize = 8192;

/// Default for [`Config::max_vision_cache_bytes`]: the MAX reference
/// `VisionEncoderCache`'s 256 entries at the worst-case gemma4-31B image
/// entry (~267 rows x 5376 hidden x 2 B bf16 ≈ 2.7 MiB) is ~700 MiB, rounded
/// up to a power-of-two-friendly budget.
pub const DEFAULT_VISION_CACHE_BYTES: usize = 768 << 20;

impl Default for Config {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            weights_path: String::new(),
            pipeline_draft_weights: None,
            sampler_source: SamplerSource::HostArgmax,
            max_batch_size: 32,
            max_seq_len: 2048,
            default_max_new_tokens: 256,
            max_image_embedding_rows: 0,
            encoder_pulls_required: false,
            device_memory_utilization: 0.95,
            kv_jenga_max_padding_fraction: 0.0,
            vision_mef_path: String::new(),
            max_vision_cache_bytes: DEFAULT_VISION_CACHE_BYTES,
            device_vision_cache: false,
            vision_landing_bytes: 0,
            vision_encoder_reserve_bytes: None,
            diffusion: None,
            block_diffusion: None,
            ring_prefill_width: 2048,
            enable_graph_capture: false,
            per_input_staging: false,
            dp_prefill_max_hold_us: 0,
            dp_prefill_balance_threshold: DEFAULT_DP_PREFILL_BALANCE_THRESHOLD,
            decode_priority_kv_pct: None,
            max_pending_tier_lookups: 0,
            grammar_park_timeout_secs: 30,
            grammar_cache_max_bytes: DEFAULT_GRAMMAR_CACHE_MAX_BYTES,
            decode_stall_timeout_secs: 300,
            max_queue_size: 0,
            enable_prefix_caching: false,
            gpu_ordinal: 0,
            release_weight_pages: true,
            device_ordinals: Vec::new(),
            sampler: SamplerConfig::default(),
            spec: SpecDecodeConfig::default(),
            synthetic_acceptance_length: None,
            spec_mef_caps: SpecMefCapabilitiesCache::default(),
            enable_spec_decode_mixed_batches: false,
            num_speculative_tokens_mixed_batch: None,
            num_speculative_tokens_per_batch_size: None,
            adaptive_speculative_min_batch_size: None,
            adaptive_speculative_cost_context_length: None,
            overlap_enabled: false,
            overlap_defaulted: false,
            overlap_realize_inplace_mef_path: String::new(),
            overlap_update_cache_lengths_mef_path: String::new(),
            overlap_realize_drafts_mef_path: String::new(),
            overlap_realize_spec_tokens_mef_path: String::new(),
            overlap_spec_realize_inplace_mef_path: String::new(),
            overlap_spec_feed_auto: false,
            overlap_spec_realize_mixed_inplace_mef_path: String::new(),
            overlap_mixed_batches: false,
            ep_enabled: false,
            ep_graph_capture_supported: false,
            ep_init_mef_path: String::new(),
            ep_idle_step: false,
            eplb: None,
            eplb_expert_load: None,
            dkv_endpoint: None,
            dkv_load_bounds: DkvLoadBounds::default(),
            dkv_plan_ttl_ms: None,
            dkv_overlap_peer_lookups: false,
            dkv_offload_peer_loads: true,
            enable_dp_cross_replica_prefix_copy: false,
            dkv_sequence_major_striping: false,
            dkv_recurrent_state: false,
            host_tier: None,
            hisparse_host_bytes: None,
            disagg: crate::disagg::DisaggConfig::default(),
        }
    }
}

#[cfg(test)]
mod sampler_source_tests {
    use super::{SamplerSource, SamplerUnspecified};

    #[test]
    fn an_explicit_path_wins_over_every_implication() {
        for (no_sampler, spec) in [(false, false), (true, false), (false, true), (true, true)] {
            assert_eq!(
                SamplerSource::resolve(Some("/mefs/s.mef"), no_sampler, spec),
                Ok(SamplerSource::Mef("/mefs/s.mef".to_owned())),
            );
        }
    }

    #[test]
    fn no_sampler_selects_the_fallback() {
        assert_eq!(
            SamplerSource::resolve(None, true, false),
            Ok(SamplerSource::HostArgmax),
        );
    }

    #[test]
    fn spec_permits_omitting_the_flag() {
        assert_eq!(
            SamplerSource::resolve(None, false, true),
            Ok(SamplerSource::HostArgmax),
        );
    }

    #[test]
    fn an_unnamed_sampler_is_an_error_not_a_guess() {
        assert_eq!(
            SamplerSource::resolve(None, false, false),
            Err(SamplerUnspecified)
        );
        // Clap's default and `resolve_path("")` both produce an empty string.
        assert_eq!(
            SamplerSource::resolve(Some(""), false, false),
            Err(SamplerUnspecified)
        );
    }

    #[test]
    fn only_a_mef_carries_a_path() {
        assert_eq!(
            SamplerSource::Mef("/m.mef".to_owned()).mef_path(),
            Some("/m.mef")
        );
        assert_eq!(SamplerSource::HostArgmax.mef_path(), None);
    }

    #[test]
    fn a_non_greedy_default_needs_a_sampler_mef() {
        use super::{Config, SamplerCompatibilityError};

        let greedy_on_argmax = Config::default();
        assert_eq!(greedy_on_argmax.validate_sampler_compatibility(), Ok(()));

        let sampled_on_argmax = Config {
            sampler: super::SamplerConfig {
                temperature: 0.7,
                ..Default::default()
            },
            ..Config::default()
        };
        assert_eq!(
            sampled_on_argmax.validate_sampler_compatibility(),
            Err(SamplerCompatibilityError::NonGreedyWithHostArgmax { temperature: 0.7 }),
        );

        let sampled_on_mef = Config {
            sampler_source: SamplerSource::Mef("/s.mef".to_owned()),
            ..sampled_on_argmax
        };
        assert_eq!(sampled_on_mef.validate_sampler_compatibility(), Ok(()));
    }
}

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

    fn dcp8_i128() -> ModelParams {
        crate::test_models::glm_5_3_nvfp4_dcp(8, 128)
    }

    /// The I = 128 layout serves the DCP8 layout's plain config. Its pages
    /// are the unsharded prefill's pages, so a disaggregated role is legal,
    /// and dKV serves under the same split.
    #[test]
    fn a_dcp8_i128_model_serves_as_the_dcp8_entry() {
        let model = dcp8_i128();
        assert_eq!((model.dcp_size(), model.dcp_interleave()), (8, 128));
        assert_eq!((dcp8().dcp_size(), dcp8().dcp_interleave()), (8, 1));
        assert_eq!(model.page_size, dcp8().page_size);
        assert_eq!(plain_dcp8_config().validate_for_model(&model), Ok(()));
        for role in [
            crate::disagg::DisaggRole::Import,
            crate::disagg::DisaggRole::Export,
        ] {
            let mut config = plain_dcp8_config();
            config.disagg.role = Some(role);
            assert_eq!(config.validate_decode_context_parallel(&model), Ok(()));
            assert_eq!(config.validate_for_model(&model), Ok(()));
        }
        let mut dkv = plain_dcp8_config();
        dkv.disagg.role = Some(crate::disagg::DisaggRole::Import);
        dkv.dkv_endpoint = Some("dkv:1234".into());
        assert_eq!(dkv.validate_decode_context_parallel(&model), Ok(()));
    }

    /// GLM-5.3's DCP8 layout one token per rank in turn, the layout a DCP8
    /// export without `--decode-context-parallel-interleave` records.
    fn dcp8() -> ModelParams {
        crate::test_models::glm_5_3_nvfp4_dcp(8, 1)
    }

    /// A plain DCP8 boot: eight devices, EP on, graph capture off, no
    /// speculation and no KV tier.
    fn plain_dcp8_config() -> Config {
        Config {
            device_ordinals: (0..8).collect(),
            ep_enabled: true,
            enable_graph_capture: false,
            ..Config::default()
        }
    }

    /// A refusal's expected message fragment and the setting that triggers it.
    type Refusal = (&'static str, fn(&mut Config));

    #[test]
    fn a_dcp_model_refuses_each_path_that_does_not_know_the_sharded_cache() {
        let model = dcp8();
        let tp = crate::test_models::glm_5_3_nvfp4();
        assert_eq!(plain_dcp8_config().validate_for_model(&model), Ok(()));

        let refusals: [Refusal; 3] = [
            ("speculative decoding", |c| {
                c.spec.enabled = true;
                c.spec.algorithm = SpecAlgorithm::Mtp;
            }),
            ("device graph capture", |c| {
                c.enable_graph_capture = true;
            }),
            ("disaggregated serving", |c| {
                c.disagg.role = Some(crate::disagg::DisaggRole::Import);
            }),
        ];
        for (what, set) in refusals {
            let mut config = plain_dcp8_config();
            set(&mut config);
            // Directly, so a check that runs earlier in `validate_for_model`
            // cannot stand in for this one.
            let err = config
                .validate_decode_context_parallel(&model)
                .expect_err(what);
            assert!(
                err.contains("decode context parallel") && err.contains(what),
                "{what}: {err}"
            );
            assert!(config.validate_for_model(&model).is_err(), "{what}");
            // The refusal is the DCP model's alone; its TP8 twin passes it.
            assert_eq!(
                config.validate_decode_context_parallel(&tp),
                Ok(()),
                "{what}"
            );
        }
    }

    /// The host/disk tier serves under DCP: it moves every rank's device page
    /// of a logical page, since no DCP leaf is replicated across TP.
    #[test]
    fn a_dcp_model_serves_the_host_tier() {
        let model = dcp8();
        let mut config = plain_dcp8_config();
        config.host_tier = Some(HostTierConfig {
            host_bytes: 1 << 30,
            ..HostTierConfig::default()
        });
        assert_eq!(config.validate_decode_context_parallel(&model), Ok(()));
        assert_eq!(config.validate_for_model(&model), Ok(()));
    }

    /// dKV serves under DCP (MODELS-1720): DCP8 and DCP4 over TP8. It
    /// stores one DCP group's device pages per logical page, as the host
    /// tier does.
    #[test]
    fn a_dcp_model_serves_dkv() {
        for (dcp, interleave) in [(8, 128), (4, 1)] {
            let model = crate::test_models::glm_5_3_nvfp4_dcp(dcp, interleave);
            let id = format!("DCP{dcp} I = {interleave}");
            let config = Config {
                dkv_endpoint: Some("dkv:1234".into()),
                max_batch_size: 32,
                ..plain_dcp8_config()
            };
            assert_eq!(
                config.validate_decode_context_parallel(&model),
                Ok(()),
                "{id}"
            );
            assert_eq!(config.validate_for_model(&model), Ok(()), "{id}");
        }
    }

    /// Plain-decode overlap serves on DCP8 and DCP4. Each row advances one
    /// token, so the host builds the overlapped step's cache lengths and page
    /// table before the step in flight retires. Under DCP these are global,
    /// and every rank derives its own rows from them in the graph.
    #[test]
    fn a_dcp_model_serves_with_overlap() {
        let config = Config {
            overlap_enabled: true,
            overlap_realize_inplace_mef_path: "/mefs/overlap-realize-future-tokens-inplace.mef"
                .into(),
            ..plain_dcp8_config()
        };
        for model in [dcp8(), crate::test_models::glm_5_3_nvfp4_dcp(4, 1)] {
            let dcp = model.dcp_size();
            assert_eq!(
                config.validate_decode_context_parallel(&model),
                Ok(()),
                "DCP{dcp}"
            );
            assert_eq!(config.validate_for_model(&model), Ok(()), "DCP{dcp}");
        }
    }

    /// The startup check: a DCP group is a run of consecutive ranks that
    /// tiles each replica's attention TP group, so its size must divide the
    /// TP degree. Any divisor serves; anything else is refused by name.
    #[test]
    fn a_dcp_group_must_divide_the_attention_tp_degree() {
        let dcp4 = crate::test_models::glm_5_3_nvfp4_dcp(4, 1);
        // TP8 x DCP4 and TP4 x DCP4 tile.
        for n_devices in [4, 8] {
            let config = Config {
                device_ordinals: (0..n_devices).collect(),
                ..plain_dcp8_config()
            };
            assert_eq!(
                config.validate_decode_context_parallel(&dcp4),
                Ok(()),
                "{n_devices}"
            );
        }
        // Six ranks do not split into groups of four, and two are smaller
        // than one group.
        for (model, n_devices, tp) in [(&dcp4, 6, 6), (&dcp4, 2, 2)] {
            let config = Config {
                device_ordinals: (0..n_devices).collect(),
                ..plain_dcp8_config()
            };
            let err = config
                .validate_decode_context_parallel(model)
                .expect_err("does not tile");
            assert!(
                err.contains("groups of 4")
                    && err.contains(&format!("tensor-parallel degree, {tp} ")),
                "{}: {err}",
                model.name
            );
        }
    }

    fn mef_with_weight_registry(tag: &str, registry: Option<&str>) -> String {
        let dir = std::env::temp_dir().join(format!("mach-dcp-mef-{tag}"));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let mef = dir.join("model.mef");
        std::fs::write(&mef, b"MEF").expect("write mef");
        let sidecar = mef.with_extension("weight-registry.json");
        match registry {
            Some(body) => std::fs::write(&sidecar, body).expect("write sidecar"),
            None => {
                let _ = std::fs::remove_file(&sidecar);
            }
        }
        mef.to_str().expect("utf8 temp path").to_owned()
    }

    /// A model that replicates the query refuses an export that gathers it,
    /// and the reverse; a sidecar from before the flag replicated it, as
    /// every export then did.
    #[test]
    fn a_mef_exported_with_the_other_dcp_query_layout_is_refused() {
        let qrep = dcp8();
        let gather = ModelParams {
            dcp_q_replicate: false,
            ..dcp8()
        };
        let gathered = mef_with_weight_registry(
            "dcp8-gather",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": false}"#,
            ),
        );
        let replicated = mef_with_weight_registry(
            "dcp8-qrep",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": true}"#,
            ),
        );
        let before_flag = mef_with_weight_registry(
            "dcp8-before-flag",
            Some(r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8}"#),
        );
        assert_eq!(check_recorded_dcp_degree(&gathered, &gather), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&replicated, &qrep), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&before_flag, &qrep), Ok(()));
        for (mef, model) in [
            (&gathered, &qrep),
            (&replicated, &gather),
            (&before_flag, &gather),
        ] {
            let err = check_recorded_dcp_degree(mef, model).expect_err(&model.name);
            assert!(err.contains("decode context parallel query"), "{err}");
        }
    }

    /// A prefill context parallel export needs a model the boot set up for
    /// it, which reserves its prefill's scratch; a DCP-only export, or one
    /// from before the flag, runs exactly under either. PCP is opt-in, so an
    /// absent key means none.
    #[test]
    fn a_prefill_context_parallel_mef_needs_a_prefill_context_parallel_entry() {
        let pcp = crate::test_models::with_prefill_split(dcp8());
        let gather = ModelParams {
            dcp_q_replicate: false,
            ..dcp8()
        };
        let dcp_only = dcp8();
        assert!(pcp.prefill_context_parallel);
        assert!(!dcp_only.prefill_context_parallel);
        let split = mef_with_weight_registry(
            "dcp8-pcp",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": true, "prefill_context_parallel": true}"#,
            ),
        );
        let unsplit = mef_with_weight_registry(
            "dcp8-no-pcp",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": true, "prefill_context_parallel": false}"#,
            ),
        );
        let gathered_unsplit = mef_with_weight_registry(
            "dcp8-gather-no-pcp",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": false, "prefill_context_parallel": false}"#,
            ),
        );
        assert_eq!(check_recorded_dcp_degree(&split, &pcp), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&unsplit, &pcp), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&unsplit, &dcp_only), Ok(()));
        assert_eq!(
            check_recorded_dcp_degree(&gathered_unsplit, &gather),
            Ok(())
        );
        let err = check_recorded_dcp_degree(&split, &dcp_only).expect_err("unreserved");
        assert!(err.contains("prefill context parallelism"), "{err}");
        let before_flag = mef_with_weight_registry(
            "dcp8-before-pcp",
            Some(r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8}"#),
        );
        assert_eq!(check_recorded_dcp_degree(&before_flag, &dcp_only), Ok(()));
        let bad = mef_with_weight_registry(
            "dcp8-bad-pcp",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "prefill_context_parallel": 1}"#,
            ),
        );
        let err = check_recorded_dcp_degree(&bad, &dcp_only).expect_err("not a boolean");
        assert!(err.contains("not a boolean"), "{err}");
        // PCP runs at interleave 1 or at whole device pages (128), which a
        // DP decode engine imports; the I = 128 layout serves the latter.
        let split_i128 = mef_with_weight_registry(
            "dcp8-i128-pcp",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": true, "decode_context_parallel_interleave": 128, "prefill_context_parallel": true}"#,
            ),
        );
        let pcp_i128 = crate::test_models::with_prefill_split(dcp8_i128());
        assert!(pcp_i128.prefill_context_parallel);
        assert_eq!(check_recorded_dcp_degree(&split_i128, &pcp_i128), Ok(()));
        let err = check_recorded_dcp_degree(&split_i128, &dcp8_i128()).expect_err("unreserved");
        assert!(err.contains("cannot serve it"), "{err}");
        // The I = 1 entry refuses it on the interleave record alone.
        assert!(check_recorded_dcp_degree(&split_i128, &pcp).is_err());
        let split_i16 = mef_with_weight_registry(
            "dcp8-i16-pcp",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": true, "decode_context_parallel_interleave": 16, "prefill_context_parallel": true}"#,
            ),
        );
        let err = check_recorded_dcp_degree(&split_i16, &pcp_i128).expect_err("i16");
        assert!(err.contains("interleave"), "{err}");
    }

    /// The I = 128 entry boots only a MEF that records interleave 128; a
    /// sidecar without the key predates the flag and means 1, the DCP8
    /// entry's layout.
    #[test]
    fn a_mef_exported_at_another_dcp_interleave_is_refused() {
        let i1 = dcp8();
        let i128 = dcp8_i128();
        let block = mef_with_weight_registry(
            "dcp8-i128",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "decode_context_parallel_interleave": 128}"#,
            ),
        );
        let token = mef_with_weight_registry(
            "dcp8-i1",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "decode_context_parallel_interleave": 1}"#,
            ),
        );
        let before_flag = mef_with_weight_registry(
            "dcp8-i-before-flag",
            Some(r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8}"#),
        );
        assert_eq!(check_recorded_dcp_degree(&block, &i128), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&token, &i1), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&before_flag, &i1), Ok(()));
        for (mef, model, recorded) in [
            (&block, &i1, 128),
            (&token, &i128, 1),
            (&before_flag, &i128, 1),
        ] {
            let err = check_recorded_dcp_degree(mef, model).expect_err(&model.name);
            assert!(
                err.contains(&format!("decode context parallel interleave {recorded}"))
                    && err.contains("--decode-context-parallel-interleave"),
                "{err}"
            );
        }
        let bad = mef_with_weight_registry(
            "dcp8-bad-interleave",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "decode_context_parallel_interleave": 0}"#,
            ),
        );
        let err = check_recorded_dcp_degree(&bad, &i1).expect_err("interleave 0");
        assert!(err.contains("not a positive integer"), "{err}");
    }

    #[test]
    fn a_mef_exported_at_another_dcp_degree_is_refused() {
        let dcp = dcp8();
        let tp = crate::test_models::glm_5_3_nvfp4();
        let dcp_export = mef_with_weight_registry(
            "dcp8",
            Some(
                r#"{"mef_sha256": "x", "decode_context_parallel_degree": 8, "dcp_q_replicate": true}"#,
            ),
        );
        let tp_export = mef_with_weight_registry(
            "tp8",
            Some(r#"{"mef_sha256": "x", "decode_context_parallel_degree": 1}"#),
        );
        let old_export = mef_with_weight_registry("pre-dcp", Some(r#"{"mef_sha256": "x"}"#));
        let unrecorded = mef_with_weight_registry("no-registry", None);

        assert_eq!(check_recorded_dcp_degree(&dcp_export, &dcp), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&tp_export, &tp), Ok(()));
        assert_eq!(check_recorded_dcp_degree(&old_export, &tp), Ok(()));
        // Without the sidecar a TP entry boots as before, but a DCP entry
        // cannot tell a DCP export from its TP twin and refuses.
        assert_eq!(check_recorded_dcp_degree(&unrecorded, &tp), Ok(()));
        let err = check_recorded_dcp_degree(&unrecorded, &dcp).expect_err("no sidecar");
        assert!(err.contains("has no weight-registry sidecar"), "{err}");
        assert!(err.contains("--weight-registry"), "{err}");

        for (mef, model, recorded) in [
            (&dcp_export, &tp, 8),
            (&tp_export, &dcp, 1),
            (&old_export, &dcp, 1),
        ] {
            let err = check_recorded_dcp_degree(mef, model).expect_err(&model.name);
            assert!(
                err.contains(&format!("decode context parallel degree {recorded}")),
                "{err}"
            );
        }
        // Wired into the resident MEF's startup check.
        let err = check_mef_runtime_shapes_for_model(
            &tp_export,
            1,
            1024,
            &dcp,
            8,
            None,
            None,
            &RoutedExpertRowBudget {
                enable_chunked_prefill: false,
                max_batch_input_tokens: 0,
                spec_enabled: false,
                num_speculative_tokens: 0,
                per_row_verify: false,
            },
        )
        .expect_err("a TP8 export under the DCP8 entry");
        assert!(err.contains("decode context parallel degree 1"), "{err}");
        // And into the fused spec MEF's, which boots alone.
        let err = check_spec_mef_runtime_shapes_for_model(
            &tp_export,
            1,
            1024,
            &dcp,
            8,
            None,
            None,
            &RoutedExpertRowBudget {
                enable_chunked_prefill: false,
                max_batch_input_tokens: 0,
                spec_enabled: true,
                num_speculative_tokens: 5,
                per_row_verify: false,
            },
        )
        .expect_err("a TP8 spec export under the DCP8 entry");
        assert!(err.contains("decode context parallel degree 1"), "{err}");

        let bad = mef_with_weight_registry(
            "bad-degree",
            Some(r#"{"mef_sha256": "x", "decode_context_parallel_degree": 0}"#),
        );
        assert!(check_recorded_dcp_degree(&bad, &tp).is_err());
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;

#[cfg(test)]
mod spec_drafter_capability_tests {
    use super::*;
    use crate::model_registry::SpecBackend;

    #[test]
    fn registered_drafter_snapshot_ignores_weight_adaptation_and_survives_clone() {
        // M3.1's drafter answers to both names.
        for (name, algorithm, backend, block) in [
            (
                "modular/MiniMax-M3.1-preview-tp",
                SpecAlgorithm::Dspark,
                SpecBackend::MiniMaxM3Dspark,
                7,
            ),
            (
                "modular/MiniMax-M3.1-preview-tp",
                SpecAlgorithm::Dflash,
                SpecBackend::MiniMaxM3Dspark,
                7,
            ),
        ] {
            let mut config = Config::default();
            config.spec.enabled = true;
            config.spec.algorithm = algorithm;
            let mut model = ModelParams {
                name: name.to_owned(),
                ..Default::default()
            };
            let caps = config.spec_capabilities(&model);
            assert_eq!(caps.backend(), backend);
            assert_eq!(caps.drafter.unwrap().block_size, block);
            model.weight_adaptation = WeightAdaptation::MiniMaxM3 {
                num_hidden_layers: 1,
            };
            assert_eq!(config.clone().spec_capabilities(&model), caps);
        }
    }

    fn standalone_config(name: &str, algorithm: SpecAlgorithm) -> (Config, ModelParams) {
        let mut config = Config {
            enable_graph_capture: false,
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.algorithm = algorithm;
        config.spec.spec_mef_path = "spec.mef".to_owned();
        config.spec.spec_model_path = "draft".to_owned();
        (
            config,
            ModelParams {
                name: name.to_owned(),
                mtp_drafter: crate::model_registry::MtpDrafter::Generic,
                ..ModelParams::default()
            },
        )
    }

    /// A vision MEF needs a spec graph that takes image rows: Gemma's always
    /// does.
    #[test]
    fn a_vision_mef_needs_a_spec_graph_that_takes_images() {
        let (mut config, model) = standalone_config("google/gemma-4-31B-it", SpecAlgorithm::Mtp);
        config.vision_mef_path = "vision.mef".to_owned();
        declare_spec_mef(&mut config, true, true);
        std::sync::Arc::get_mut(config.spec_mef_caps.0.get_mut().expect("declared above"))
            .expect("unshared capability record")
            .image_inputs = false;
        assert_eq!(config.executable_load(), ExecutableLoad::SpecOnly);
        assert!(config.validate_executable_load(&model).is_ok());
    }

    #[test]
    fn image_inputs_are_read_from_input_one_of_the_sidecar() {
        let entry = |dtype: &str, shape: serde_json::Value| {
            serde_json::json!({ "inputs": [
                { "index": 0, "dtype": "DType.int64", "shape": [null] },
                { "index": 1, "dtype": dtype, "shape": shape },
            ] })
        };
        assert!(sidecar_declares_image_inputs(&entry(
            "DType.bfloat16",
            serde_json::json!([null, 5120])
        )));
        assert!(!sidecar_declares_image_inputs(&entry(
            "DType.uint32",
            serde_json::json!([null])
        )));
        assert!(!sidecar_declares_image_inputs(&serde_json::json!({})));
    }

    #[test]
    fn base_consumers_keep_the_base_executable() {
        let (config, model) =
            standalone_config("modular/MiniMax-M3.1-preview-tp", SpecAlgorithm::Dflash);
        assert_eq!(config.executable_load(), ExecutableLoad::SpecOnly);
        // This drafter's graph takes no image rows, so a vision MEF is refused
        // rather than served by a base executable.
        let mut vision = config.clone();
        vision.vision_mef_path = "vision.mef".to_owned();
        assert!(vision.validate_executable_load(&model).is_err());
        // The fused graph samples every row it serves; admission refuses the
        // rest, so a sampler MEF is no reason to load the base.
        let mut logits = config.clone();
        logits.sampler_source = SamplerSource::Mef("sampler.mef".to_owned());
        assert_eq!(logits.executable_load(), ExecutableLoad::SpecOnly);
        // Capture on the standalone M3.1 DSpark drafter is spec-owned, so
        // it no longer forces the base executable.
        let mut capture = config.clone();
        capture.enable_graph_capture = true;
        assert_eq!(capture.executable_load(), ExecutableLoad::SpecOnly);
        // The spec MEF declares the EP handshake's counters and the expert
        // layouts too.
        let mut ep = config.clone();
        ep.ep_enabled = true;
        assert_eq!(ep.executable_load(), ExecutableLoad::SpecOnly);
    }

    /// Primes the spec MEF capability snapshot as a sidecar-backed export
    /// would resolve it, so the test needs no MEF on disk.
    fn declare_spec_mef(config: &mut Config, stochastic: bool, bitmask: bool) {
        let mut caps = SpecMefCapabilities::unresolved(&config.spec.spec_mef_path);
        caps.acceptance_mode = Some(if stochastic {
            SpecAcceptanceMode::Stochastic
        } else {
            SpecAcceptanceMode::Greedy
        });
        caps.per_row_sampling = stochastic;
        caps.bitmask_acceptance = bitmask;
        caps.manifest_error = None;
        config
            .spec_mef_caps
            .0
            .set(std::sync::Arc::new(caps))
            .expect("fresh capability cache");
    }

    /// Every spec adapter binds the target checkpoint itself, so a spec-only
    /// boot needs only its artifacts.
    #[test]
    fn standalone_load_needs_the_spec_artifacts() {
        for (name, algorithm) in [
            ("google/gemma-4-31B-it", SpecAlgorithm::Mtp),
            ("modular/MiniMax-M3.1-preview-tp", SpecAlgorithm::Dspark),
        ] {
            let (mut config, model) = standalone_config(name, algorithm);
            assert_eq!(config.validate_executable_load(&model), Ok(()), "{name}");
            config.spec.spec_model_path.clear();
            assert!(
                config
                    .validate_executable_load(&model)
                    .unwrap_err()
                    .contains("drafter weights"),
                "{name}"
            );
        }
    }

    /// Mixed verify follows the selected algorithm, not the entry: an entry
    /// that lists one algorithm verifies no mixed batch under another.
    #[test]
    fn mixed_verify_follows_the_selected_algorithm() {
        let model = ModelParams {
            name: "fixture/block-drafter".into(),
            spec_mixed_verify: &[SpecAlgorithm::Dflash],
            ..ModelParams::default()
        };
        let mut config = Config {
            enable_spec_decode_mixed_batches: true,
            ..Config::default()
        };
        config.spec.enabled = true;
        for (algorithm, in_effect) in [
            (SpecAlgorithm::Dflash, true),
            (SpecAlgorithm::Mtp, false),
            (SpecAlgorithm::Dspark, false),
        ] {
            config.spec.algorithm = algorithm;
            assert_eq!(
                config.mixed_verify_in_effect(&model),
                in_effect,
                "{algorithm}"
            );
        }
    }

    /// An algorithm the entry does not serve is refused at config, also when its
    /// mixed verify list names it; the registry guards keep such a list out.
    #[test]
    fn an_unserved_algorithm_is_refused_even_when_listed() {
        let mut model =
            crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
                .expect("registered");
        model.spec_mixed_verify = &[SpecAlgorithm::Dspark, SpecAlgorithm::Dflash];
        let config = Config {
            enable_spec_decode_mixed_batches: true,
            spec: SpecDecodeConfig {
                enabled: true,
                algorithm: SpecAlgorithm::Dflash,
                spec_mef_path: "spec.mef".into(),
                spec_model_path: "draft".into(),
                ..Default::default()
            },
            ..Config::default()
        };
        assert_eq!(
            config.validate_spec_compatibility_with(
                &model,
                SpecCompatibilityOptions::default(),
                false
            ),
            Err(SpecCompatibilityError::AlgorithmUnsupported {
                model_name: model.name.clone(),
                algorithm: SpecAlgorithm::Dflash,
            })
        );
    }

    /// In-flight batching under an algorithm the entry does not list for mixed
    /// verify stays refused, as on an entry that lists none.
    #[test]
    fn in_flight_batching_needs_mixed_verify_for_the_selected_algorithm() {
        let model = ModelParams {
            name: "fixture/mtp-without-mixed-verify".into(),
            kv_cache_configs: std::iter::repeat_n(KVCacheConfig::default(), 2).collect(),
            spec_mixed_verify: &[SpecAlgorithm::Dflash],
            mtp_drafter: crate::model_registry::MtpDrafter::Generic,
            ..ModelParams::default()
        };
        let config = Config {
            enable_spec_decode_mixed_batches: true,
            spec: SpecDecodeConfig {
                enabled: true,
                algorithm: SpecAlgorithm::Mtp,
                spec_mef_path: "spec.mef".into(),
                spec_model_path: "draft".into(),
                ..Default::default()
            },
            ..Config::default()
        };
        let in_flight = SpecCompatibilityOptions {
            enable_in_flight_batching: true,
            ..SpecCompatibilityOptions::default()
        };
        assert_eq!(
            config.validate_spec_compatibility_with(&model, in_flight, false),
            Err(SpecCompatibilityError::InFlightBatchingEnabled)
        );
        let listed = ModelParams {
            spec_mixed_verify: &[SpecAlgorithm::Mtp],
            ..model
        };
        assert_eq!(
            config.validate_spec_compatibility_with(&listed, in_flight, false),
            Ok(())
        );
    }

    /// A registry boot's mixed verify step verifies k drafts: unset or k
    /// passes, a width outside 1..=k is out of range, and one below k is
    /// refused. Without mixed verify the width is unread, so boot does not
    /// check it.
    #[test]
    fn mixed_width_must_be_k() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 3;
        let model = ModelParams::default();
        assert_eq!(config.spec_mixed_width(), 3);
        for mixed in [0, 1, 3, 4] {
            config.num_speculative_tokens_mixed_batch = Some(mixed);
            let expected = match mixed {
                3 => Ok(()),
                1 => Err(SpecCompatibilityError::MixedWidthUnsupported {
                    mixed,
                    k: 3,
                    model_name: model.name.clone(),
                }),
                _ => Err(SpecCompatibilityError::MixedWidthOutOfRange { mixed, k: 3 }),
            };
            assert_eq!(
                config.validate_mixed_width(&model, true),
                expected,
                "mixed={mixed}"
            );
            assert_eq!(config.validate_mixed_width(&model, false), Ok(()));
        }
    }

    fn verify_width_schedule(json: &str) -> crate::verify_width::VerifyWidthSchedule {
        json.parse().expect("a valid schedule")
    }

    /// Unset, a decode step verifies K at every batch size; set, the schedule's width at the
    /// per-replica batch size.
    #[test]
    fn decode_verify_width_follows_the_schedule() {
        let mut config = Config::default();
        config.spec.k = 7;
        assert_eq!(config.decode_verify_width(1), 7);
        assert_eq!(config.decode_verify_width(64), 7);
        config.num_speculative_tokens_per_batch_size = Some(verify_width_schedule(
            r#"[{"batch_start":1,"batch_end":8,"num_tokens":7},
                {"batch_start":9,"batch_end":32,"num_tokens":4}]"#,
        ));
        let widths: Vec<_> = [1, 8, 9, 32, 33, 256]
            .into_iter()
            .map(|rows| config.decode_verify_width(rows))
            .collect();
        assert_eq!(widths, [7, 7, 4, 4, 4, 4]);
    }

    /// Unset, the only allowed width is K; set, the schedule's width at
    /// each range edge.
    #[test]
    fn allowed_decode_verify_widths_follow_the_schedule() {
        let mut config = Config::default();
        config.spec.k = 7;
        assert_eq!(config.allowed_decode_verify_widths(1), [7]);
        assert_eq!(config.allowed_decode_verify_widths(64), [7]);
        config.num_speculative_tokens_per_batch_size = Some(verify_width_schedule(
            r#"[{"batch_start":1,"batch_end":8,"num_tokens":7},
                {"batch_start":9,"batch_end":32,"num_tokens":4}]"#,
        ));
        let widths: Vec<_> = [1, 8, 9, 32, 33, 256]
            .into_iter()
            .map(|rows| config.allowed_decode_verify_widths(rows))
            .collect();
        assert_eq!(
            widths,
            [[7], [7], [4], [4], [4], [4]],
            "one width per row count today"
        );
    }

    /// A width list is the allowed set at or above the floor; below it,
    /// and with no list, the one width today's config picks.
    #[test]
    fn allowed_decode_verify_widths_follow_the_adaptive_list_above_the_floor() {
        let mut config = Config::default();
        config.spec.k = 5;
        config.spec.adaptive_widths = Some(vec![2, 3, 5]);
        config.adaptive_speculative_min_batch_size = Some(8);
        assert_eq!(
            config.allowed_decode_verify_widths(7),
            [5],
            "below the floor"
        );
        assert_eq!(config.allowed_decode_verify_widths(8), [2, 3, 5]);
        assert_eq!(config.allowed_decode_verify_widths(64), [2, 3, 5]);
        config.adaptive_speculative_min_batch_size = None;
        assert_eq!(
            config.allowed_decode_verify_widths(1),
            [2, 3, 5],
            "no floor means the list at every row count"
        );
    }

    /// Every scheduled width is in 1..=k (a width of 0, which only the
    /// artifact boot serves, is refused), and one below k needs the drafter's
    /// `supports_narrow_verify`.
    #[test]
    fn verify_width_schedule_is_checked_against_k_and_the_drafter() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 7;
        let model = ModelParams::default();
        assert_eq!(config.validate_verify_width_schedule(&model, false), Ok(()));
        for (json, narrow, expected) in [
            (
                r#"[{"batch_start":1,"batch_end":4,"num_tokens":7}]"#,
                false,
                Ok(()),
            ),
            (
                r#"[{"batch_start":1,"batch_end":4,"num_tokens":4}]"#,
                true,
                Ok(()),
            ),
            (
                r#"[{"batch_start":1,"batch_end":4,"num_tokens":4}]"#,
                false,
                Err(SpecCompatibilityError::VerifyWidthUnsupported {
                    width: 4,
                    k: 7,
                    model_name: model.name.clone(),
                }),
            ),
            (
                r#"[{"batch_start":1,"batch_end":4,"num_tokens":4},
                    {"batch_start":5,"batch_end":8,"num_tokens":8}]"#,
                true,
                Err(SpecCompatibilityError::VerifyWidthOutOfRange { width: 8, k: 7 }),
            ),
            (
                r#"[{"batch_start":1,"batch_end":4,"num_tokens":4},
                    {"batch_start":5,"batch_end":8,"num_tokens":0}]"#,
                true,
                Err(SpecCompatibilityError::VerifyWidthOutOfRange { width: 0, k: 7 }),
            ),
        ] {
            config.num_speculative_tokens_per_batch_size = Some(verify_width_schedule(json));
            assert_eq!(
                config.validate_verify_width_schedule(&model, narrow),
                expected,
                "{json} narrow={narrow}"
            );
        }
    }

    /// No list and no floor is today's config: every check passes.
    #[test]
    fn no_list_and_no_floor_is_today() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 5;
        let model = ModelParams::default();
        assert_eq!(config.validate_adaptive_width(&model, false), Ok(()));
        assert_eq!(config.adaptive_width_floor(), 1);
    }

    /// The floor flag names the floor of a width list, so a single K
    /// refuses it.
    #[test]
    fn floor_without_a_width_list_is_refused() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 5;
        config.adaptive_speculative_min_batch_size = Some(8);
        let model = ModelParams::default();
        assert_eq!(
            config.validate_adaptive_width(&model, false),
            Err(SpecCompatibilityError::AdaptiveFloorWithoutWidths { k: 5 })
        );
        assert_eq!(config.adaptive_width_floor(), 8);
    }

    /// A floor of 0 floors nothing, which leaving the flag unset already
    /// means.
    #[test]
    fn a_zero_floor_is_refused() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 5;
        config.spec.adaptive_widths = Some(vec![2, 5]);
        config.adaptive_speculative_min_batch_size = Some(0);
        let model = ModelParams::default();
        assert_eq!(
            config.validate_adaptive_width(&model, false),
            Err(SpecCompatibilityError::AdaptiveFloorZero)
        );
        config.adaptive_speculative_min_batch_size = Some(8);
        assert_eq!(config.adaptive_width_floor(), 8);
    }

    /// The cost length defaults to 8192 and must name a cache length the
    /// config can hold; without a width list nothing reads it.
    #[test]
    fn the_cost_length_defaults_and_refuses_out_of_range_values() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 5;
        config.max_seq_len = 16384;
        let model = ModelParams::default();
        assert_eq!(config.adaptive_cost_context_length(), 8192);
        config.adaptive_speculative_cost_context_length = Some(0);
        assert_eq!(config.validate_adaptive_width(&model, false), Ok(()));
        config.spec.adaptive_widths = Some(vec![5]);
        for length in [0, 16385] {
            config.adaptive_speculative_cost_context_length = Some(length);
            assert_eq!(
                config.validate_adaptive_width(&model, false),
                Err(SpecCompatibilityError::AdaptiveCostLengthOutOfRange {
                    length,
                    max_length: 16384,
                })
            );
        }
        config.adaptive_speculative_cost_context_length = Some(16384);
        assert_eq!(config.validate_adaptive_width(&model, false), Ok(()));
        assert_eq!(config.adaptive_cost_context_length(), 16384);
    }

    /// The predicate covers every config whose steps may verify below K:
    /// a schedule below K or a width list below K, never a list of K
    /// alone.
    #[test]
    fn narrows_decode_verify_reads_both_width_sources() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 5;
        assert!(!config.narrows_decode_verify(), "no list, no schedule");
        config.spec.adaptive_widths = Some(vec![5]);
        assert!(
            !config.narrows_decode_verify(),
            "a single K keeps every step at K"
        );
        config.spec.adaptive_widths = Some(vec![2, 5]);
        assert!(config.narrows_decode_verify());
        config.spec.adaptive_widths = None;
        config.num_speculative_tokens_per_batch_size = Some(verify_width_schedule(
            r#"[{"batch_start":1,"batch_end":8,"num_tokens":5}]"#,
        ));
        assert!(!config.narrows_decode_verify(), "a K-only schedule");
        config.num_speculative_tokens_per_batch_size = Some(verify_width_schedule(
            r#"[{"batch_start":1,"batch_end":8,"num_tokens":3}]"#,
        ));
        assert!(config.narrows_decode_verify());
    }

    /// A list and the static schedule both choose the decode width, so
    /// they do not combine.
    #[test]
    fn a_list_with_the_static_schedule_is_refused() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.k = 5;
        config.spec.adaptive_widths = Some(vec![2, 5]);
        config.adaptive_speculative_min_batch_size = Some(8);
        config.num_speculative_tokens_per_batch_size = Some(verify_width_schedule(
            r#"[{"batch_start":1,"batch_end":8,"num_tokens":5}]"#,
        ));
        let model = ModelParams::default();
        assert_eq!(
            config.validate_adaptive_width(&model, false),
            Err(SpecCompatibilityError::AdaptiveWidthWithSchedule)
        );
    }

    /// The controller's widest candidate is the K every step drafts, so a
    /// list that is not ascending, starts at 0 or does not end at K refuses.
    #[test]
    fn a_width_list_must_ascend_to_k() {
        let mut config = Config {
            enable_graph_capture: true,
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.k = 5;
        let model = ModelParams::default();
        config.spec.adaptive_widths = Some(vec![5, 2]);
        assert_eq!(
            config.validate_adaptive_width(&model, true),
            Err(SpecCompatibilityError::AdaptiveWidthsNotAscendingToK { k: 5 })
        );
        config.spec.adaptive_widths = Some(vec![3, 2, 5]);
        assert_eq!(
            config.validate_adaptive_width(&model, true),
            Err(SpecCompatibilityError::AdaptiveWidthsNotAscendingToK { k: 5 })
        );
        config.spec.adaptive_widths = Some(vec![2, 3]);
        assert_eq!(
            config.validate_adaptive_width(&model, true),
            Err(SpecCompatibilityError::AdaptiveWidthsNotAscendingToK { k: 5 })
        );
        config.spec.adaptive_widths = Some(vec![0, 5]);
        assert_eq!(
            config.validate_adaptive_width(&model, true),
            Err(SpecCompatibilityError::AdaptiveWidthsNotAscendingToK { k: 5 })
        );
        config.spec.adaptive_widths = Some(vec![2, 3, 5]);
        assert!(config.validate_adaptive_width(&model, true).is_ok());
    }

    /// The `DSpark` drafters that have been checked verifying fewer drafts
    /// than they propose.
    #[test]
    fn narrow_verify_is_declared_for_the_checked_dspark_drafters() {
        use SpecAlgorithm::Dspark;
        for (id, algorithm, narrow) in [
            ("modular/MiniMax-M3.1-preview-ep8-dp8", Dspark, true),
            ("modular/MiniMax-M3.1-preview-tp", Dspark, true),
        ] {
            assert_eq!(
                crate::model_registry::spec_draft_supports_narrow_verify(id, algorithm),
                narrow,
                "{id}"
            );
        }
    }

    /// The drafters checked end to end for a per-row verify prefix declare
    /// it; every other drafter does not.
    #[test]
    fn per_row_verify_is_declared_for_the_checked_dspark_drafter() {
        use SpecAlgorithm::{Dspark, Mtp};
        for (id, algorithm, per_row) in [
            ("modular/MiniMax-M3.1-preview-ep8-dp8", Dspark, true),
            ("modular/MiniMax-M3.1-preview-tp", Dspark, true),
            ("nvidia/Gemma-4-31B-IT-NVFP4", Mtp, false),
        ] {
            assert_eq!(
                crate::model_registry::spec_draft_supports_per_row_verify(id, algorithm),
                per_row,
                "{id}"
            );
        }
    }

    /// The fused spec graphs fill their per-position draft scores from
    /// the head-free source alone: both exports record `head_free`, and no
    /// such graph carries a score head.
    #[test]
    fn score_sources_are_declared_for_the_checked_minimax_drafters() {
        use SpecAlgorithm::Dspark;

        use crate::model_registry::DraftScoreSource;
        for (id, algorithm) in [
            ("modular/MiniMax-M3.1-preview-ep8-dp8", Dspark),
            ("modular/MiniMax-M3.1-preview-tp", Dspark),
        ] {
            assert_eq!(
                crate::model_registry::spec_draft_score_sources(id, algorithm),
                &[DraftScoreSource::HeadFree],
                "{id}"
            );
        }
    }

    /// With spec and the flag, the capability follows the entry: on where
    /// declared, off elsewhere; boot refuses a below-K width.
    #[test]
    fn spec_capabilities_mixed_verify_follows_the_registry_entry() {
        use SpecAlgorithm::{Dflash, Dspark, Mtp};
        for (id, algorithm, expected) in [
            ("modular/MiniMax-M3.1-preview-ep8-dp8", Dspark, true),
            ("modular/MiniMax-M3.1-preview-tp", Dspark, true),
            ("modular/MiniMax-M3.1-preview-tp", Dflash, true),
            ("modular/MiniMax-M3.1-preview-ep8-dp8", Dflash, false),
            ("modular/MiniMax-M3.1-preview-tp", Mtp, false),
        ] {
            let model = crate::model_registry::params_for_id(id).expect("registered");
            // A fresh config per flag: the capabilities resolve once per config.
            let config_with = |flag| {
                let mut config = Config {
                    enable_spec_decode_mixed_batches: flag,
                    ..Config::default()
                };
                config.spec.enabled = true;
                config.spec.algorithm = algorithm;
                config
            };
            let mixed_verify = |flag| config_with(flag).spec_capabilities(&model).mixed_verify;
            assert_eq!(mixed_verify(true), expected, "{id}");
            assert!(!mixed_verify(false), "{id} {algorithm}, flag off");
            if expected {
                let mut config = config_with(true);
                config.spec.spec_mef_path = "spec.mef".into();
                config.spec.spec_model_path = "draft".into();
                config.spec.k = 2;
                config.num_speculative_tokens_mixed_batch = Some(1);
                let booted = crate::test_spec_boot::spec_booted_model(id, &model, algorithm);
                let boot = config.validate_spec_compatibility_with(
                    &booted,
                    SpecCompatibilityOptions::default(),
                    false,
                );
                assert_eq!(
                    boot,
                    Err(SpecCompatibilityError::MixedWidthUnsupported {
                        mixed: 1,
                        k: 2,
                        model_name: model.name.clone(),
                    }),
                    "{id}"
                );
            }
        }
    }

    /// Grammar rows ride a mixed verify step only on an entry that lists
    /// itself, under mixed verify, on an export that masks acceptance.
    #[test]
    fn mixed_verify_takes_grammar_rows_only_where_the_entry_and_export_mask() {
        let masked = super::tests::mef_with_sidecar(
            "mixed-grammar-masked",
            b"MEF-MG-1",
            b"MEF-MG-1",
            r#""acceptance_mode": "greedy", "bitmask_acceptance": true"#,
        );
        let unmasked = super::tests::mef_with_sidecar(
            "mixed-grammar-unmasked",
            b"MEF-MG-2",
            b"MEF-MG-2",
            r#""acceptance_mode": "greedy", "bitmask_acceptance": false"#,
        );
        for (id, algorithm, mef, mixed, expected) in [
            (
                "modular/MiniMax-M3.1-preview-ep8-dp8",
                SpecAlgorithm::Dspark,
                &masked,
                true,
                true,
            ),
            (
                "modular/MiniMax-M3.1-preview-ep8-dp8",
                SpecAlgorithm::Dspark,
                &masked,
                false,
                false,
            ),
            (
                "modular/MiniMax-M3.1-preview-ep8-dp8",
                SpecAlgorithm::Dspark,
                &unmasked,
                true,
                false,
            ),
        ] {
            let model = crate::model_registry::params_for_id(id).expect("registered");
            let mut config = Config {
                enable_spec_decode_mixed_batches: mixed,
                ..Config::default()
            };
            config.spec.enabled = true;
            config.spec.algorithm = algorithm;
            config.spec.spec_mef_path = mef.clone();
            let caps = config.spec_capabilities(&model);
            assert_eq!(caps.mixed_verify_grammar, expected, "{id} mixed {mixed}");
            assert!(!caps.mixed_verify_grammar || caps.mixed_verify);
        }
        assert!(crate::model_registry::supports_spec_mixed_grammar(
            "modular/MiniMax-M3.1-preview-ep8-dp8"
        ));
    }
}
