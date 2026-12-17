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
//! Per-group attention dispatch metadata.
//!
//! The KV layer computes the metadata that selects and shapes the
//! attention kernel launch (split-K fan-out, batch/query/cache-length
//! bounds) because it owns the inputs — matching MAX Serve's placement.
//! It is deliberately isolated here so a future hoist into a dedicated
//! attention-spec object is a module move, not scheduler surgery
//! (`kv-cache-design.md` D9).

use engine_core::{
    Config, DispatchMetadataField, DispatchMetadataSchema, KVCacheConfig, ModelParams,
    PartitionPolicy,
};
use hashbrown::HashSet;
use smallvec::SmallVec;

use crate::attn_dispatch::KernelDispatch;

/// The attention geometry of a cache's paged groups, which sizes the split-K
/// dispatch records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionGeometry {
    /// One per paged group, in group order.
    pub groups: Vec<KVCacheConfig>,
    /// Devices one attention replica shards its heads across.
    pub tp_degree: usize,
    /// The drafts a speculative-decoding export's caches are sized for;
    /// `None` without speculative decoding.
    pub drafts: Option<Drafts>,
    /// The attention kernels' own dispatch of the groups whose artifact
    /// records describe one. A group it resolves takes its split from the
    /// kernels, not from this module's rules.
    pub kernel: KernelDispatch,
}

/// The drafts a speculative-decoding export's caches are sized for, as MAX's
/// `KVCacheParams` records them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drafts {
    /// MAX's `num_draft_tokens`: the drafts a step writes past what it
    /// verifies, which every forward's cache reach covers.
    pub num_draft_tokens: u32,
    /// MAX's `num_draft_tokens_per_step`: one draft forward's query width,
    /// which a cache the draft reads resolves its second dispatch record for;
    /// 0 when no cache takes one.
    pub draft_query_len: u32,
}

impl AttentionGeometry {
    /// Group `g`'s split-K fan-out at one view's `(batch, cache, query)`
    /// shape: the kernels' own where they resolve the group, else this
    /// module's rule for it.
    #[must_use]
    pub fn partitions(
        &self,
        g: usize,
        gpu_sm_count: usize,
        batch_size: usize,
        max_cache_valid_len: u32,
        q_max_seq_len: u32,
    ) -> usize {
        if self.kernel.stages_no_record(g) {
            return 1;
        }
        if let Some(resolved) = self.kernel.resolve(
            g,
            batch_size,
            q_max_seq_len as usize,
            max_cache_valid_len as usize,
        ) {
            // A kind whose kernels pick no split has an empty key.
            return (resolved.key.first())
                .map_or(1, |&partitions| usize::try_from(partitions).unwrap_or(1));
        }
        num_partitions_for(
            &self.groups[g],
            self.tp_degree,
            gpu_sm_count,
            batch_size,
            max_cache_valid_len,
            q_max_seq_len,
        )
    }

    /// Group `g`'s split-K partition count in `record`, one of the group's
    /// dispatch records; `None` when its records hold none.
    #[must_use]
    pub fn num_partitions(&self, g: usize, record: &[i64]) -> Option<i64> {
        let fields = &self.groups.get(g)?.dispatch_metadata.fields;
        let at = (fields.iter()).position(|f| *f == DispatchMetadataField::NumPartitions)?;
        record.get(at).copied()
    }
}

/// What decode graph capture keys and probes on: the engine's bounds, the
/// cache's attention geometry, and the model qualifications only the registry
/// records. A pipeline artifact records none of those, so it leaves them off.
#[derive(Clone, Debug)]
pub struct CaptureGeometry {
    /// Decode captures every batch size up to this.
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    /// Devices the engine runs on, across every replica.
    pub n_devices: usize,
    pub data_parallel_degree: usize,
    pub attention: AttentionGeometry,
    pub qualifiers: CaptureQualifiers,
    /// The drafts each decode step of a fused speculative-decoding graph
    /// verifies, which decode captures at; `None` without speculative
    /// decoding.
    pub verify_width: Option<usize>,
    /// Narrower widths by decode batch size, under `verify_width`; `None`
    /// verifies all of them at every batch size. Each batch size resolves to
    /// one width, so the key, which carries the batch size, needs no width.
    pub verify_widths: Option<engine_core::verify_width::VerifyWidthSchedule>,
    /// The context bound a DP capture's partition counts key on when the
    /// model runs the indexer scratch ([`dp_indexer_capture_bound`]); `None`
    /// keys them on the live context instead. The plain DP key and the
    /// record the eager path stages read this one field, so they cannot
    /// disagree.
    pub indexer_capture_bound: Option<u32>,
}

/// The capture behaviors the registry qualifies model by model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaptureQualifiers {
    /// MLA decode is qualified for capture at this device count, so keys
    /// carry HIP's launch split ([`CaptureGeometry::mla_hip_key_code`]).
    pub mla_hip_split: bool,
    /// Capture pins the host cache bound to the context limit
    /// ([`ModelParams::capture_pins_cache_bound`]).
    pub pins_cache_bound: bool,
}

/// The context bound a DP capture's partition counts key on when the model
/// runs the indexer scratch: the context limit, which the indexer's chunk
/// grid is pinned to under capture. Both the plain DP key and the record the
/// eager path stages derive their counts through this one value, so they
/// cannot disagree over it.
#[must_use]
pub fn dp_indexer_capture_bound(config: &Config, model: &ModelParams) -> Option<u32> {
    (config.enable_graph_capture
        && model.data_parallel_degree() > 1
        && model.uses_indexer_scratch())
    .then(|| u32::try_from(config.max_seq_len).expect("context bound fits u32"))
}

impl CaptureGeometry {
    /// The legacy boot's geometry: `config`'s bounds, and `model`'s groups and
    /// registry qualifications.
    #[must_use]
    pub fn from_registry(config: &Config, model: &ModelParams) -> Self {
        let n_devices = config.effective_device_ordinals().len();
        Self {
            max_batch_size: config.max_batch_size,
            max_seq_len: config.max_seq_len,
            n_devices,
            data_parallel_degree: model.data_parallel_degree(),
            attention: crate::derive::attention_geometry(model, n_devices),
            qualifiers: CaptureQualifiers {
                mla_hip_split: model.mla_decode_capture_supported
                    && engine_core::model_registry::verified_device_counts(&model.name)
                        .contains(&n_devices),
                pins_cache_bound: model.capture_pins_cache_bound(),
            },
            // The registry's spec adapters capture their fused graphs apart.
            verify_width: None,
            verify_widths: None,
            indexer_capture_bound: dp_indexer_capture_bound(config, model),
        }
    }

    /// The drafts a decode step of `batch_size` rows verifies, which decode
    /// captures at that batch size; `None` without speculative decoding.
    #[must_use]
    pub fn verify_width_at(&self, batch_size: usize) -> Option<usize> {
        let k = self.verify_width?;
        Some(
            (self.verify_widths.as_ref())
                .map_or(k, |schedule| schedule.width_for(batch_size).min(k)),
        )
    }
}

/// Build one dispatch-metadata record per KV cache group.
///
/// Each group's record layout is model-defined
/// (`KVCacheConfig::dispatch_metadata`); the default split-K schema is
/// `[batch_size, q_max_seq_len, num_partitions, max_cache_valid_len]`,
/// which drives the split-K flash attention kernel's grid dimensions.
/// `q_max_seq_len` is the batch-max active query width (full prompt
/// length on prefill, 1 on decode); the ragged paged-MHA kernel sizes
/// its query-tile grid from it and treats `== 1` as the decode path.
/// `group_dims[g]` is group `g`'s `(q_max_seq_len, max_cache_valid_len)`.
/// Every group gets the batch's absolute lengths (`step::dispatch_records`),
/// so a windowed group's count is bounded by its window only where its
/// [`PartitionPolicy`] does it. `decode` is the mixed-step split's decode
/// view `(rows, q_max_seq_len, max_cache_valid_len)`, `None` when the
/// step's record does not split.
pub(crate) fn build_per_group_metadata(
    attention: &AttentionGeometry,
    gpu_sm_count: usize,
    batch_size: usize,
    group_dims: &[(u32, u32)],
    decode: Option<(usize, u32, u32)>,
) -> SmallVec<[engine_core::kv_manager::DispatchFields; 2]> {
    let mut per_group: SmallVec<[engine_core::kv_manager::DispatchFields; 2]> = SmallVec::new();
    for (g, kv) in attention.groups.iter().enumerate() {
        let (q_max_seq_len, max_cache_valid_len) = group_dims[g];
        let mut record: engine_core::kv_manager::DispatchFields =
            SmallVec::with_capacity(kv.dispatch_metadata.len());
        for field in &kv.dispatch_metadata.fields {
            record.push(match field {
                DispatchMetadataField::BatchSize => {
                    i64::try_from(batch_size).expect("batch_size fits in i64")
                }
                DispatchMetadataField::QMaxSeqLen => i64::from(q_max_seq_len),
                DispatchMetadataField::NumPartitions if kv.dispatch_metadata.unread => 1,
                // Computed only when the schema asks for it (model-defined seam).
                DispatchMetadataField::NumPartitions => i64::try_from(attention.partitions(
                    g,
                    gpu_sm_count,
                    batch_size,
                    max_cache_valid_len,
                    q_max_seq_len,
                ))
                .expect("num_partitions fits in i64"),
                DispatchMetadataField::MaxCacheValidLen => i64::from(max_cache_valid_len),
                // The mixed-step split's decode view, 0 when the step does
                // not split.
                DispatchMetadataField::DecodeBatchSize => {
                    i64::try_from(decode.map_or(0, |d| d.0)).expect("decode rows fit in i64")
                }
                DispatchMetadataField::DecodeQMaxSeqLen => decode.map_or(0, |d| i64::from(d.1)),
                DispatchMetadataField::DecodeNumPartitions => decode.map_or(0_i64, |d| {
                    i64::try_from(attention.partitions(g, gpu_sm_count, d.0, d.2, d.1))
                        .expect("num_partitions fits in i64")
                }),
            });
        }
        per_group.push(record);
    }
    per_group
}

/// The split-K fan-out one view's `(batch, cache, query)` shape names for
/// `kv`, shared by the whole batch and the decode view.
#[must_use]
pub fn num_partitions_for(
    kv: &KVCacheConfig,
    n_devices: usize,
    gpu_sm_count: usize,
    batch_size: usize,
    max_cache_valid_len: u32,
    q_max_seq_len: u32,
) -> usize {
    // Split-K occupancy is per device: under TP each device holds
    // `num_kv_heads / n_devices` heads, matching the sharded allocation.
    // Metadata is replicated across devices, so one per-device value is
    // correct for all.
    // MLA fans out on its own curve, off the Q head count, where
    // `num_kv_heads` is 1 because one latent is cached per token. Using the
    // flash-attention heuristic here would be a silent perf bug, not a
    // wrong answer.
    match kv.q_heads_per_device(n_devices) {
        _ if kv.dispatch_metadata.partition_policy == PartitionPolicy::SelfSized => 1,
        _ if kv.dispatch_metadata.partition_policy == PartitionPolicy::Ladder512 => {
            split_kv_decode_partitions(
                batch_size,
                max_cache_valid_len as usize,
                kv.sliding_window(),
                kv.kv_heads_per_device(n_devices),
                gpu_sm_count,
            )
        }
        Some(q_heads) => mla_num_partitions(
            batch_size,
            max_cache_valid_len as usize,
            q_max_seq_len as usize,
            q_heads,
            gpu_sm_count,
        ),
        None => compute_num_partitions(
            batch_size,
            max_cache_valid_len as usize,
            kv.kv_heads_per_device(n_devices),
            gpu_sm_count,
        ),
    }
}

/// The split-K fan-out each of a batch's KV groups launches with, in group
/// order.
///
/// A captured graph bakes these counts into its attention kernels, so each
/// capture key carries them: the plain decode key holds them as its
/// per-group fields, and a fused spec key holds them as the shape it finds
/// a capture by. One container keeps those sites holding the same thing,
/// so a site that sees two derivations of a count can check they agree
/// before either reaches a key.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PartitionCounts(SmallVec<[usize; 6]>);

impl PartitionCounts {
    /// The counts in group order.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }
}

impl std::ops::Index<usize> for PartitionCounts {
    type Output = usize;

    fn index(&self, group: usize) -> &usize {
        &self.0[group]
    }
}

impl FromIterator<usize> for PartitionCounts {
    fn from_iter<I: IntoIterator<Item = usize>>(counts: I) -> Self {
        Self(counts.into_iter().collect())
    }
}

/// The split-K fan-out `record` stages for `schema`: the `NumPartitions`
/// value the group's attention kernel reads its launch geometry from, or one
/// (a single-CTA launch) when the schema declares no such slot.
///
/// # Panics
///
/// If `record` is too short to hold the slot `schema` declares: the record
/// and its schema disagree, which is a KV-input construction bug. A serving
/// path that must run eager instead reads [`try_staged_num_partitions`].
#[must_use]
pub fn staged_num_partitions(
    record: &engine_core::kv_manager::DispatchFields,
    schema: &DispatchMetadataSchema,
) -> usize {
    num_partitions_slot(schema).map_or(1, |slot| {
        let count = *record.get(slot).unwrap_or_else(|| {
            panic!(
                "the dispatch record has {} fields, its schema puts NumPartitions at slot {slot}",
                record.len()
            )
        });
        usize::try_from(count).expect("num_partitions fits in usize")
    })
}

/// [`staged_num_partitions`], or `None` when `record` holds no usable count
/// at the slot `schema` declares (too short, or negative), so a per-step
/// caller can refuse the step rather than panic.
#[must_use]
pub fn try_staged_num_partitions(
    record: &engine_core::kv_manager::DispatchFields,
    schema: &DispatchMetadataSchema,
) -> Option<usize> {
    num_partitions_slot(schema).map_or(Some(1), |slot| {
        record
            .get(slot)
            .and_then(|&count| usize::try_from(count).ok())
    })
}

fn num_partitions_slot(schema: &DispatchMetadataSchema) -> Option<usize> {
    schema
        .fields
        .iter()
        .position(|field| *field == DispatchMetadataField::NumPartitions)
}

/// Keys per split-K chunk, so the partition count can only change when the
/// cache length crosses a multiple of it.
pub const SPLIT_K_CHUNK_LEN: usize = 512;

/// Compute the split-K partition count for flash attention.
///
/// Split-K breaks a long KV sequence into `num_partitions` independent
/// chunks, each processed by a separate thread block, then reduces the
/// partial softmax outputs. This trades extra reduction work for better
/// SM occupancy when the sequence is long and the batch is small.
///
/// The heuristic balances two constraints:
///
/// - **Occupancy**: `sm_count / (batch × kv_heads)` — how many thread
///   blocks fit on the GPU simultaneously given the current batch. A
///   larger batch already saturates the GPU, so fewer partitions help.
///
/// - **KV budget**: `num_keys / 512` — how many 512-token chunks the
///   sequence contains. Splitting finer than this produces empty chunks.
///
/// The result is `min(occupancy, kv_budget)` rounded up to the next
/// power of two and capped at 32 — matching the C++ heuristic.
///
/// Returns 1 (no split) when `num_keys <= 512`, since a single chunk
/// is sufficient and avoids the reduction overhead entirely.
///
/// Direct port of C++ `KVPageTable::computeNumPartitions`.
#[must_use]
pub fn compute_num_partitions(
    batch_size: usize,
    num_keys: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> usize {
    if num_keys <= SPLIT_K_CHUNK_LEN {
        return 1;
    }
    // How many blocks fit on the GPU given the current batch occupancy.
    let occupancy = sm_count / (batch_size * kv_heads_per_device).max(1);
    let kv_budget = num_keys / SPLIT_K_CHUNK_LEN;
    // Round to next power of two so the reduction kernel can use simple
    // halving; cap at 32 (empirically the point of diminishing returns).
    next_power_of_two(occupancy.min(kv_budget)).min(32)
}

/// HIP dense MLA's tuned split, with `is_mla=True` and the default block-M 32.
///
/// Mirrors `hip_mha_decoding_num_partitions` in
/// `max/kernels/src/nn/attention/gpu/mha_decode_partition_heuristic.mojo`.
/// `num_keys` is the raw host bound, without SM100's query-width adjustment;
/// the query width enters through the fold's M-tile count
/// ([`hip_mla_fold_num_m_tiles`]) and through the single-tile fold's one-wave
/// target at 8 query heads or fewer, exactly as the kernel's launch ladder
/// derives them -- both off the width the launch folds, i.e. a short prompt
/// chunk's bucket ceiling ([`hip_mla_fold_seq_len_bucket`]) rather than its raw
/// S. A multi-tile fold is only launchable inside the decode fold envelope (FP8
/// QKV, at most 16 query heads per device), so it always packs a single 32-row
/// head tile; the assert below mirrors the Mojo heuristic's own and fails
/// loudly on any shape that breaks that packing.
#[must_use]
pub fn hip_mla_num_partitions(
    batch_size: usize,
    num_keys: usize,
    num_q_heads: usize,
    sm_count: usize,
    q_max_seq_len: usize,
) -> usize {
    assert!(batch_size > 0 && num_q_heads > 0);
    if num_keys <= 256 {
        return 1;
    }
    let pages = num_keys.div_ceil(256);
    let num_m_tiles = hip_mla_fold_num_m_tiles(num_q_heads, q_max_seq_len);
    let block_m = 32;
    let head_tiles = num_q_heads.div_ceil(block_m);
    assert!(
        num_m_tiles == 1 || head_tiles == 1,
        "a multi-tile fold packs a single head tile: num_q_heads={num_q_heads} \
         with q_max_seq_len={q_max_seq_len} is outside the decode fold envelope"
    );
    let ctas_per_partition = (head_tiles * batch_size * num_m_tiles).max(1);
    let one_wave = (sm_count / ctas_per_partition).max(1);
    let two_wave = (2 * sm_count / ctas_per_partition).max(1);
    let target = if num_q_heads <= 16 {
        // A fold already spans `num_m_tiles` CTAs per (batch, partition) and
        // its split-K workspace round trip scales with the partition count, so
        // one full wave is the measured optimum; a single-tile launch stays
        // latency-bound and keeps two waves. The drafter's 8-head fold with
        // more than 16 folded rows (M = H * S; M <= 16 is the legacy BM=16
        // launch) is single-tile yet reduce-bound too (np=64 84.1us against np=128's
        // 99.3us at nk 87040), so it takes the same one-wave target. The wave
        // target rounds UP to the next power-of-two rung: the ladder's
        // mid-point buckets rag the per-partition key stream against the
        // 128-key BN tiles (32K/48 = 5.33 tiles per partition, a 6-tile pole
        // 50% longer than np=64's even 4); the round-up measured +10.7% at
        // bs=3/32K.
        const MAX_SINGLE_TILE_FOLD_HEADS: usize = 8;
        const LEGACY_FOLD_ROWS: usize = 16;
        let single_tile_fold = num_q_heads <= MAX_SINGLE_TILE_FOLD_HEADS
            && num_q_heads * hip_mla_fold_seq_len_bucket(q_max_seq_len) > LEGACY_FOLD_ROWS;
        let one_wave_target = num_m_tiles > 1 || single_tile_fold;
        let mut target_wave = if one_wave_target { one_wave } else { two_wave };
        if one_wave_target {
            target_wave = next_power_of_two(target_wave);
        }
        target_wave.min(pages)
    } else {
        pages.div_ceil(5).clamp(one_wave, two_wave)
    };
    let target = target.min(pages).min(256);
    HIP_MLA_PARTITIONS
        .iter()
        .copied()
        .find(|&np| np >= target)
        .expect("HIP MLA partition target fits the ladder")
}

/// M-tiles the AMD MLA decode token-fold splits each (batch, partition)
/// across: `ceildiv(H*S_bucket, tile rows)` over the tiles
/// [`hip_mla_fold_m_tile_rows`] gives, 1 for plain decode. Mirrors
/// `amd_mla_decode_fold_num_m_tiles` in
/// `mha_decode_partition_heuristic.mojo`, which the kernel's
/// `flare_mla_decoding_dispatch` fold ladder treats as the single source of
/// the split rule. A head count past [`HIP_MLA_FOLD_MAX_HEADS`] has no decode
/// fold, so it keeps one tile at every width -- the same gate
/// `amd_mla_decode_dispatch_scalars` applies before it asks for the count.
fn hip_mla_fold_num_m_tiles(num_q_heads: usize, q_max_seq_len: usize) -> usize {
    if q_max_seq_len <= 1 || num_q_heads > HIP_MLA_FOLD_MAX_HEADS {
        return 1;
    }
    let bucket = hip_mla_fold_seq_len_bucket(q_max_seq_len);
    let rows = hip_mla_fold_m_tile_rows(num_q_heads, bucket);
    if rows == 0 {
        return 1;
    }
    (num_q_heads * bucket).div_ceil(rows)
}

/// Query width a short prompt chunk's launch pads its rows up to, mirroring
/// `amd_mla_decode_fold_seq_len_bucket`: the launch folds the bucket ceiling
/// (16, 32, 64, 128), not the raw width, so the M-tile count and the split-K
/// count must both be derived from it.
fn hip_mla_fold_seq_len_bucket(q_max_seq_len: usize) -> usize {
    if q_max_seq_len <= HIP_MLA_MTP_SEQ_LEN {
        return q_max_seq_len;
    }
    q_max_seq_len.next_power_of_two().max(16)
}

/// Rows per grid.y M-tile the AMD MLA decode token-fold launch uses. Mirrors
/// `amd_mla_decode_fold_m_tile_rows` in
/// `mha_decode_partition_heuristic.mojo`: the MTP ladder up to
/// [`HIP_MLA_MTP_SEQ_LEN`] query tokens, then a padded short-chunk bucket
/// spanning `ceildiv(H*S, rows)` head-aligned tiles under the 64-row occupancy
/// cliff.
fn hip_mla_fold_m_tile_rows(num_q_heads: usize, q_max_seq_len: usize) -> usize {
    const WARP_LOCAL_M_MAX: usize = 64;
    let fold_m = num_q_heads * q_max_seq_len;
    if q_max_seq_len <= HIP_MLA_MTP_SEQ_LEN {
        let aligned = align_up_16(fold_m);
        if aligned <= WARP_LOCAL_M_MAX {
            return aligned;
        }
        let half = align_up_16(fold_m.div_ceil(2));
        return if half.is_multiple_of(num_q_heads) {
            half
        } else {
            aligned
        };
    }
    if num_q_heads > HIP_MLA_FOLD_MAX_HEADS {
        return 0;
    }
    let mut rows = WARP_LOCAL_M_MAX;
    while rows >= 16 {
        if rows.is_multiple_of(num_q_heads) {
            return rows;
        }
        rows -= 16;
    }
    0
}

/// Query tokens (S) the AMD MLA decode MTP fold carries with one kernel per S.
const HIP_MLA_MTP_SEQ_LEN: usize = 8;

/// Query heads per device the decode token fold exists at; wider layouts keep
/// their single-token decode.
const HIP_MLA_FOLD_MAX_HEADS: usize = 16;

/// `v` rounded up to the next multiple of 16.
fn align_up_16(v: usize) -> usize {
    v.div_ceil(16) * 16
}

const HIP_MLA_PARTITIONS: [usize; 12] = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256];

/// The rank of [`hip_mla_num_partitions`]'s answer on the ladder it draws from:
/// the capture-key spelling of a HIP split, as [`CaptureGeometry::mla_hip_key_code`]
/// packs it for the dense decode capture. The rank, not the count, because
/// the ladder's top (256 partitions) does not fit an eight-bit key field
/// while its rank (11) always does.
///
/// # Panics
/// If `np` is not on the ladder, which only
/// [`hip_mla_num_partitions`] answers.
#[must_use]
pub fn hip_mla_partition_rank(np: usize) -> usize {
    HIP_MLA_PARTITIONS
        .iter()
        .position(|&value| value == np)
        .expect("a HIP MLA partition is on the ladder")
}

/// Split-K partitions the SM100 MLA decode kernel wants, single head group.
///
/// Direct port of `_compute_num_partitions_64`
/// (`max/kernels/src/nn/attention/gpu/nvidia/sm100/mla_decode_dispatch.mojo`)
/// with the two relaxation flags off, which is what the plain bf16 decode
/// path selects. **Not** [`compute_num_partitions`]: flash attention and MLA
/// decode fan out on different curves, and using either for the other is a
/// silent perf bug rather than a wrong answer.
///
/// Single head group only. K3's 96 Q heads reach it as 48/24/12 at TP2/TP4/TP8.
/// A rank running more than one head group's worth of heads declares
/// [`PartitionPolicy::SelfSized`] instead, so its record never asks this
/// question -- such a dense decode is the partial-tail-group shape the kernel
/// rejects at compile time.
/// Multi-head-group models (`DeepSeek` at 128) need the `_128` variant, which is
/// a different heuristic and is not ported.
///
/// AMD dense MLA ignores this input and derives its launch split from the
/// host cache bound instead. Capture also keys that split through
/// [`CaptureGeometry::mla_hip_key_code`]; this scalar alone is not a portable grid key.
///
/// The AMD launch's own count is the Mojo `amd_mla_decode_dispatch_scalars`
/// answer ([`hip_mla_num_partitions`]'s rule over the bucket ceiling the fold
/// launches), which the graph op forwards as its `num_partitions` override, so
/// a step whose [`DispatchMetadataField::NumPartitions`] field was filled from
/// this SM100-port heuristic -- a K=0 context step included -- hands the AMD
/// kernels a value they never read.
///
/// # Panics
/// If `num_q_heads` exceeds one head group, which no Mach MLA model declares.
#[must_use]
pub fn mla_num_partitions(
    batch_size: usize,
    max_cache_valid_len: usize,
    q_max_seq_len: usize,
    num_q_heads: usize,
    sm_count: usize,
) -> usize {
    assert!(
        num_q_heads <= MLA_HEAD_GROUP,
        "MLA num_partitions is ported for a single head group only; \
         {num_q_heads} Q heads needs the 128-head heuristic"
    );
    // `_is_cache_length_accurate` is false on the runtime binding, so the
    // active tokens are added here rather than by the caller.
    let effective = max_cache_valid_len + q_max_seq_len;
    let split_page_size = if effective <= 512 && batch_size >= 32 {
        64
    } else {
        128
    };
    let num_kv_cache_pages = effective.div_ceil(split_page_size);

    // Spec decoding packs all q tokens into one CTA's M tile when they fit,
    // so the fan-out must not also multiply by the query width.
    let fold_active = q_max_seq_len > 1 && num_q_heads * q_max_seq_len <= MLA_HEAD_GROUP;
    let q_len_factor = if fold_active { 1 } else { q_max_seq_len };
    let ctas_per_partition = (q_len_factor * batch_size).max(1);

    // Prefer the wave-aligned floor when it still fills >= 85% of the SMs.
    let floor_target = sm_count / ctas_per_partition;
    let ceil_target = sm_count.div_ceil(ctas_per_partition);
    let mut target = if floor_target >= 1 && floor_target * ctas_per_partition * 20 >= sm_count * 17
    {
        floor_target
    } else {
        ceil_target
    };
    target = target.min(MLA_HALF_SMS);

    // Cap down rather than up: a long K-loop per CTA amortizes fixed costs
    // better than splitting into CTAs that each see too few pages.
    let mut np = target.min(num_kv_cache_pages / MLA_MIN_PAGES_PER_SPLIT);

    // Two independent reasons not to split: a short cache under a large
    // batch, and a single head group that already fills >= 80% of the SMs.
    let min_partitions = if (effective <= MLA_NP1_CACHE_THRESHOLD && batch_size >= 64)
        || ctas_per_partition * 5 >= sm_count * 4
    {
        1
    } else if num_kv_cache_pages >= 2 {
        2
    } else {
        1
    };
    let max_partitions = MLA_HALF_SMS.min(num_kv_cache_pages).max(min_partitions);
    np = np.clamp(min_partitions, max_partitions);
    bucket_mla_num_partitions(np)
}

/// The `[q_max, max_cache_valid_len]` a verify step of `width` drafts
/// derives its dispatch records from: the query spans the anchor and the
/// verified drafts, so a claim narrower than that must not size the
/// fan-out.
#[must_use]
pub fn verify_query_bounds(max_lengths: [u32; 2], width: usize) -> [u32; 2] {
    let query = u32::try_from(width + 1).expect("the verify query width fits u32");
    [max_lengths[0].max(query), max_lengths[1]]
}

/// One staged MLA dispatch record at the declared `width`: the
/// whole-batch triple, then the decode view's values when the width
/// carries them.
#[must_use]
pub fn mla_dispatch_record(width: usize, batch: [i64; 3], decode: [i64; 3]) -> SmallVec<[i64; 6]> {
    let mut record = SmallVec::with_capacity(width);
    record.extend(batch);
    if width == batch.len() + decode.len() {
        record.extend(decode);
    }
    record
}

/// The host `mla_num_partitions` scalar at the declared `width`: the
/// whole batch's count, then the decode view's when the width carries
/// it.
#[must_use]
pub fn mla_partition_scalar(width: usize, np: i64, decode_np: i64) -> SmallVec<[i64; 2]> {
    let mut scalar = SmallVec::with_capacity(width.min(2));
    scalar.push(np);
    if width == 2 {
        scalar.push(decode_np);
    }
    scalar
}

/// Q heads one MLA decode head group covers.
/// Q heads one MLA head group covers. The port implements the single-group
/// heuristic only, so a per-device count above this has no dispatch path;
/// `engine-driver` refuses such a model at startup rather than letting
/// `mla_num_partitions` abort on the first request.
pub const MLA_HEAD_GROUP: usize = 64;

/// Why `model` has no MLA dispatch path at `n_devices`: a KV group runs more
/// Q heads per device than one [`MLA_HEAD_GROUP`] covers *and* reads the
/// ported heuristic. `None` when every group dispatches.
///
/// A [`PartitionPolicy::SelfSized`] group is exempt: its record holds a
/// constant and its kernels size their own split, so [`mla_num_partitions`]
/// -- the single-group curve, and the only thing that would answer badly at a
/// wider count -- is never consulted for it. That is what lets a
/// query-replicated DCP rank run every one of its heads.
///
/// # Panics
/// If a group's Q head count does not divide `n_devices`, which
/// `Config::validate_for_model` refuses first.
#[must_use]
pub fn mla_dispatch_unsupported(model: &ModelParams, n_devices: usize) -> Option<String> {
    model
        .kv_cache_configs
        .iter()
        .enumerate()
        .find_map(|(g, kv)| {
            if kv.dispatch_metadata.partition_policy == PartitionPolicy::SelfSized {
                return None;
            }
            let q = kv.q_heads_per_device(n_devices)?;
            (q > MLA_HEAD_GROUP).then(|| {
                format!(
                    "model '{}' KV group {g} runs {q} query heads per device; the \
                     MLA dispatch port covers a single {MLA_HEAD_GROUP}-head group, so \
                     this model has no dispatch path at this device count",
                    model.name,
                )
            })
        })
}

/// `half_sms`, the split-K ceiling. The Mojo takes it as a compile-time
/// parameter and the runtime binding never passes one, so every dispatch goes
/// out at the 74 default (B200's 148 / 2) whatever the GPU reports.
///
/// Deliberately NOT derived from the reported count. This mirrors the kernel's
/// own compile-time default, so raising it to half an MI355X's 256 CUs would
/// make the host ask for a fan-out the kernel is not built for -- a wrong
/// answer, where today's is merely a ceiling. Lifting it means passing
/// `half_sms` from the runtime binding first.
const MLA_HALF_SMS: usize = 74;

/// Pages a split must see before splitting further is worth the combine grid.
const MLA_MIN_PAGES_PER_SPLIT: usize = 4;

/// Cache length below which a large batch already fills the GPU. 512 under
/// fp8 KV, which Mach does not serve for MLA yet.
const MLA_NP1_CACHE_THRESHOLD: usize = 256;

/// Smallest bucket >= `np`, mirroring `_bucket_num_partitions`. The kernel
/// dispatches a compile-time-unrolled variant per bucket, so an unbucketed
/// count would miss its specialization.
fn bucket_mla_num_partitions(np: usize) -> usize {
    const BUCKETS: [usize; 12] = [1, 2, 4, 8, 9, 16, 18, 20, 32, 37, 64, 72];
    BUCKETS
        .into_iter()
        .chain(std::iter::once(MLA_HALF_SMS))
        .find(|&b| np <= b)
        .unwrap_or(MLA_HALF_SMS)
}

/// `splitk_p_ladder` (`attention_utils.mojo`) below its `sm_count` top rung.
const SPLIT_K_P_LADDER: [usize; 14] = [2, 4, 6, 8, 10, 12, 16, 18, 20, 24, 32, 48, 64, 96];

/// Keys per partition SM100's dense (WS-G) decode route sizes its split-K
/// ladder from: `by_cache_ws = _visible_keys(...) // (512 * depth // 128)`
/// (`max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo`), which is
/// `// 512` at the depth-128 KV groups this bucket is gated to.
pub const M3_DENSE_KEYS_PER_PARTITION: usize = 512;

/// [`M3_DENSE_KEYS_PER_PARTITION`] at `head_dim`: the kernel's divisor scales
/// with depth, so a depth-64 group splits every 256 keys.
#[must_use]
pub const fn dense_keys_per_partition(head_dim: usize) -> usize {
    M3_DENSE_KEYS_PER_PARTITION * head_dim / 128
}

/// Capture discriminator for SM100's causal, depth-128 WS-G decode route.
///
/// FA4 ignores the legacy metadata partition count and chooses its own split
/// from the keys the mask leaves visible, over 512. One legacy graph key can
/// therefore cover different reduction geometries: 2,561 keys use six
/// partitions, while 3,690 use eight. The bucket separates those graphs so
/// replay preserves eager numerics.
///
/// `sliding_window` sizes the ladder the way the kernel's `_visible_keys`
/// does: a windowed group's visible keys are its window once the cache runs
/// past it. The kernel aligns the window's start down to a 128-key page, so
/// its band is the window plus up to 127 keys; that moves the bucket only for
/// a window within a page below a multiple of 512, which no registered
/// windowed depth-128 group has.
///
/// The bucket is the launched partition count, including the batch/head
/// ceiling, so lengths above that ceiling do not allocate redundant graphs.
#[must_use]
pub fn m3_dense_decode_capture_bucket(
    num_keys: usize,
    sliding_window: Option<usize>,
    batch_size: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> usize {
    let num_keys = sliding_window.map_or(num_keys, |window| num_keys.min(window));
    let ceiling = m3_dense_bucket_ceiling(batch_size, kv_heads_per_device, sm_count);
    let desired = num_keys / M3_DENSE_KEYS_PER_PARTITION;
    SPLIT_K_P_LADDER
        .into_iter()
        .find(|&rung| desired <= rung)
        .unwrap_or(sm_count)
        .min(ceiling)
}

fn m3_dense_bucket_ceiling(
    batch_size: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> usize {
    // WS-G fuses GQA heads: decode schedules one CTA per KV head and row.
    let raw_grid = (kv_heads_per_device * batch_size).max(1);
    if raw_grid > 24 {
        (sm_count / raw_grid).max(1)
    } else {
        (sm_count * 6 / raw_grid)
            .min(sm_count / raw_grid.min(4))
            .max(1)
    }
}

/// The graph-key encoding of [`m3_dense_decode_capture_bucket`]: the
/// bucket's rank among the distinct values it can take for this
/// `(batch_size, kv_heads_per_device, sm_count)`, so every field fits the
/// packed key's 8-bit group budget however large `sm_count` is — the raw
/// bucket would exceed it at `sm_count > 255` once the cache passes the
/// ladder's top rung (96 * 512 keys). Rank is injective on bucket values,
/// and the value set is fixed per engine, so two buckets share a code only
/// when they are the same bucket.
#[must_use]
pub fn m3_dense_capture_key_code(
    num_keys: usize,
    sliding_window: Option<usize>,
    batch_size: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> usize {
    let bucket = m3_dense_decode_capture_bucket(
        num_keys,
        sliding_window,
        batch_size,
        kv_heads_per_device,
        sm_count,
    );
    let ceiling = m3_dense_bucket_ceiling(batch_size, kv_heads_per_device, sm_count);
    let mut codes = SPLIT_K_P_LADDER
        .into_iter()
        .map(|rung| rung.min(ceiling))
        .chain(std::iter::once(sm_count.min(ceiling)))
        .collect::<SmallVec<[usize; 15]>>();
    codes.sort_unstable();
    codes.dedup();
    codes
        .iter()
        .position(|&value| value == bucket)
        .expect("the bucket is one of the reachable values")
}

/// `WS_RAW_GRID_CLAMP` and `WS_SWEEP_MAX_RAW_GRID` (`dispatch.mojo`).
const WS_RAW_GRID_CLAMP: usize = 4;
const WS_SWEEP_MAX_RAW_GRID: usize = 24;

/// Split-K partitions SM100 FA4 launches at depth 64 when one KV head's query
/// rows fit a warp-specialized tile: Layout-G (32 rows) or Layout-E (64 rows)
/// in `mha_sm100_dispatch` (`dispatch.mojo`). `q_rows` is the query length
/// times the GQA group, which FA4 fuses into the tile. `None` above 64 rows,
/// where the 1Q/2Q carve picks, which is not ported.
///
/// Unlike [`m3_dense_decode_capture_bucket`] this is the launched count,
/// Layout-E's gates included: a split that is not a cluster candidate runs
/// unsplit unless workspace pays (65,536 keys and a raw grid of at most 2).
/// A windowed group's visible keys are its window, with the caveat
/// [`m3_dense_decode_capture_bucket`] carries.
#[must_use]
pub fn ws_d64_decode_partitions(
    q_rows: usize,
    num_keys: usize,
    sliding_window: Option<usize>,
    batch_size: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> Option<usize> {
    if q_rows > 64 {
        return None;
    }
    let layout_e = q_rows > 32;
    // One tile per fused KV head and row.
    let raw_grid = (kv_heads_per_device * batch_size).max(1);
    let ceiling = ws_d64_ceiling(layout_e, sliding_window, raw_grid, sm_count);
    let visible = sliding_window.map_or(num_keys, |window| num_keys.min(window));
    let p = bucket_ws(
        visible / dense_keys_per_partition(64),
        ceiling,
        raw_grid,
        sm_count,
    );
    let cluster = match sm_count {
        160 => [2, 4, 10].contains(&p),
        _ => p == 2,
    };
    Some(
        if !layout_e || p <= 1 || cluster || (num_keys >= 65_536 && raw_grid <= 2) {
            p
        } else {
            1
        },
    )
}

/// `ws_p_ceiling` (`dispatch.mojo`); Mojo's `clamp` lets the lower bound win.
fn ws_d64_ceiling(
    layout_e: bool,
    sliding_window: Option<usize>,
    raw_grid: usize,
    sm_count: usize,
) -> usize {
    let oversub = if sliding_window.is_none() {
        WS_SWEEP_MAX_RAW_GRID / WS_RAW_GRID_CLAMP
    } else {
        1
    };
    let ceiling = (sm_count * oversub / raw_grid)
        .min(sm_count / raw_grid.min(WS_RAW_GRID_CLAMP))
        .max(1);
    if layout_e {
        ceiling.min(64)
    } else if raw_grid > WS_SWEEP_MAX_RAW_GRID {
        ceiling.min(sm_count / raw_grid).max(1)
    } else {
        ceiling
    }
}

/// The API whose chips [`ws_d64_decode_partitions`] models.
pub const WS_D64_API: &str = "cuda";

/// The architecture versions and SM counts [`ws_d64_decode_partitions`]
/// models; sm100 `attention_utils.mojo` `clusters_per_wave` refuses any other
/// SM count at compile time.
const WS_D64_VERSIONS: [(u32, u32); 2] = [(10, 0), (10, 3)];
const WS_D64_SM_COUNTS: [usize; 2] = [148, 160];

/// Whether [`ws_d64_decode_partitions`] models a [`WS_D64_API`] device of
/// architecture `version` with `sm_count` SMs.
#[must_use]
pub fn ws_d64_models_chip(version: (u32, u32), sm_count: usize) -> bool {
    WS_D64_VERSIONS.contains(&version) && WS_D64_SM_COUNTS.contains(&sm_count)
}

/// The graph-key encoding of [`ws_d64_decode_partitions`], as
/// [`m3_dense_capture_key_code`] encodes its bucket: the split's rank among
/// the values it can take for this `(q_rows, sliding_window, batch_size,
/// kv_heads_per_device, sm_count)`, which `AttnKey.d64_split` carries.
///
/// # Panics
/// If `q_rows` is above 64, where [`ws_d64_decode_partitions`] has no split.
#[must_use]
pub fn ws_d64_capture_key_code(
    q_rows: usize,
    num_keys: usize,
    sliding_window: Option<usize>,
    batch_size: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> usize {
    let split = ws_d64_decode_partitions(
        q_rows,
        num_keys,
        sliding_window,
        batch_size,
        kv_heads_per_device,
        sm_count,
    )
    .expect("a warp-specialized depth-64 tile");
    let raw_grid = (kv_heads_per_device * batch_size).max(1);
    let ceiling = ws_d64_ceiling(q_rows > 32, sliding_window, raw_grid, sm_count);
    let mut codes = std::iter::once(1)
        .chain(SPLIT_K_P_LADDER.into_iter().map(|rung| rung.min(ceiling)))
        .chain(std::iter::once(sm_count.min(ceiling)))
        .collect::<SmallVec<[usize; 16]>>();
    codes.sort_unstable();
    codes.dedup();
    codes
        .iter()
        .position(|&value| value == split)
        .expect("the split is one of the reachable values")
}

/// Split-K partitions SM100 FA4 launches at depth 128 for a GQA group that
/// does not divide 32 (Laguna's 9 and 6), whose query rows take a BM=32
/// Layout-G tile in `mha_sm100_dispatch` (`dispatch.mojo`, `_ws_g_route`):
/// fused, one CTA per KV head, while `q_len` fits `32 / gqa` positions, else
/// unfused, one CTA per query head. Like [`ws_d64_decode_partitions`] it is
/// the launched count, sized from the bound FA4 is handed, and a windowed
/// group's visible keys are its window. `None` past one unfused tile or for a
/// dividing group, whose routes are not ported.
#[must_use]
pub fn ws_g_d128_partitions(
    q_len: usize,
    gqa: usize,
    num_keys: usize,
    sliding_window: Option<usize>,
    batch_size: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> Option<usize> {
    if gqa == 0 || 32 % gqa == 0 || q_len > 32 {
        return None;
    }
    let heads = if q_len <= 32 / gqa {
        kv_heads_per_device
    } else {
        kv_heads_per_device * gqa
    };
    let raw_grid = (heads * batch_size).max(1);
    let ceiling = ws_d64_ceiling(false, sliding_window, raw_grid, sm_count);
    let visible = sliding_window.map_or(num_keys, |window| num_keys.min(window));
    Some(bucket_ws(
        visible / dense_keys_per_partition(128),
        ceiling,
        raw_grid,
        sm_count,
    ))
}

/// `_bucket_ws` (`dispatch.mojo`): snap `n` up the ladder, cap at `p_max`.
fn bucket_ws(n: usize, p_max: usize, raw_grid: usize, sm_count: usize) -> usize {
    let first_rung = SPLIT_K_P_LADDER[0];
    let split_saves_a_wave =
        (first_rung * raw_grid).div_ceil(sm_count) < first_rung * raw_grid.div_ceil(sm_count);
    if n < first_rung && raw_grid >= sm_count && !split_saves_a_wave {
        return 1;
    }
    SPLIT_K_P_LADDER
        .into_iter()
        .find(|&rung| n <= rung)
        .unwrap_or(sm_count)
        .min(p_max)
}

/// Keys per partition [`split_kv_decode_partitions`] sizes from
/// (`SPLIT_KV_KEYS_PER_PARTITION`). A multiple of [`SPLIT_K_CHUNK_LEN`], so
/// [`CaptureGeometry::reachable_partition_shapes`]'s walk finds every count it
/// returns.
pub const SPLIT_KV_KEYS_PER_PARTITION: usize = 512;

/// The split-K combine's partition ceiling (`P_MAX`,
/// `max/kernels/src/nn/attention/gpu/nvidia/sm100/fa4_splitk_combine.mojo`).
const SPLIT_KV_P_MAX: usize = 160;

/// Split-K partitions for decode and speculative verify over a split K/V
/// cache ([`PartitionPolicy::Ladder512`]). A direct port of
/// `mha_split_kv_decode_num_partitions`
/// (`max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo`), which MAX
/// Serve also puts in its metadata. The kernel launches exactly this count, so
/// a captured graph keyed on it replays the eager geometry.
///
/// A windowed group sees at most its window: under 512 keys (a 128-key one) it
/// always runs one partition, however long the cache.
#[must_use]
pub fn split_kv_decode_partitions(
    batch_size: usize,
    num_keys: usize,
    sliding_window: Option<usize>,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> usize {
    let visible_keys = sliding_window.map_or(num_keys, |window| num_keys.min(window));
    let by_wave = (sm_count / (batch_size * kv_heads_per_device).max(1)).max(1);
    let want = (visible_keys / SPLIT_KV_KEYS_PER_PARTITION)
        .min(by_wave)
        .min(SPLIT_KV_P_MAX);
    // Snap down; 1 is not a rung, and means the single-CTA launch.
    SPLIT_K_P_LADDER
        .into_iter()
        .chain(std::iter::once(sm_count))
        .rfind(|&rung| rung <= want)
        .unwrap_or(1)
}

/// The split-K partitions a data-parallel replica's `NumPartitions` names for
/// a group on `policy` with `sliding_window`: [`split_kv_decode_partitions`]
/// on [`PartitionPolicy::Ladder512`], 1 on [`PartitionPolicy::SelfSized`],
/// [`compute_num_partitions`] otherwise.
/// A replica sizes its record from its own rows and keys, so it cannot reuse
/// the whole batch's count.
#[must_use]
pub fn replica_num_partitions(
    policy: PartitionPolicy,
    sliding_window: Option<usize>,
    batch_size: usize,
    num_keys: usize,
    kv_heads_per_device: usize,
    sm_count: usize,
) -> usize {
    match policy {
        PartitionPolicy::Ladder512 => split_kv_decode_partitions(
            batch_size,
            num_keys,
            sliding_window,
            kv_heads_per_device,
            sm_count,
        ),
        PartitionPolicy::Legacy => {
            compute_num_partitions(batch_size, num_keys, kv_heads_per_device, sm_count)
        }
        PartitionPolicy::SelfSized => 1,
    }
}

/// One reachable decode shape: the per-group partition counts, and a cache
/// length that produces them.
#[derive(Clone, Debug)]
pub struct PartitionShape {
    /// One count per group whose record keys capture; an unread group has none.
    pub per_group_np: SmallVec<[usize; 6]>,
    /// A cache length inside the chunk that yields `per_group_np`, floored at 1
    /// so callers have a sequence to build and clamped to `max_seq_len` so they
    /// can claim it.
    pub cache_length: usize,
    /// Largest cache length with the same metadata and backend launch splits.
    /// A pre-built graph
    /// whose bounds are baked at build time (the fused spec step bakes
    /// `absolute_max_cache_len` into its dispatch metadata) must be built at the
    /// top of the chunk, or a longer replay under the same key would run with a
    /// bound below its real KV reach.
    pub max_cache_length: usize,
}

/// Whether [`CaptureGeometry::reachable_partition_shapes`] probes every decode
/// length: a read Legacy MLA record's partition count can change inside a
/// chunk. An unread record keys nothing, so it never needs the sweep.
fn sweeps_every_length(groups: &[KVCacheConfig]) -> bool {
    groups.iter().any(|kv| {
        !kv.dispatch_metadata.unread
            && kv.num_q_heads().is_some()
            && kv.dispatch_metadata.partition_policy == PartitionPolicy::Legacy
    })
}

impl CaptureGeometry {
    /// Every distinct partition shape decode can reach at `batch_size`.
    ///
    /// Callers that pre-build per shape (graph capture) need the reachable
    /// set, not the cartesian product of each group's counts: all groups see
    /// the same `(batch_size, cache_length)`, so their counts move together
    /// along one curve and most of the product is unreachable. Derived from
    /// the same [`AttentionGeometry`] as [`build_per_group_metadata`], which
    /// is what keeps the two from disagreeing about head sharding.
    #[must_use]
    pub fn reachable_partition_shapes(
        &self,
        gpu_sm_count: usize,
        batch_size: usize,
    ) -> Vec<PartitionShape> {
        self.partition_shapes(gpu_sm_count, batch_size, 1)
    }

    /// [`Self::reachable_partition_shapes`] for a step verifying `k` drafts.
    /// Its probe for a cache length stages the bound a decode at that length
    /// would, but `k + 1` query rows a row, which MLA counts on top of the
    /// bound and, without the head fold, splits for; so its MLA counts follow
    /// the verify step, not a width-one decode.
    #[must_use]
    pub fn reachable_verify_shapes(
        &self,
        gpu_sm_count: usize,
        batch_size: usize,
        k: usize,
    ) -> Vec<PartitionShape> {
        self.partition_shapes(gpu_sm_count, batch_size, k + 1)
    }

    /// The shapes over cache lengths, each MLA count taken at a step of
    /// `query_width` rows a row.
    fn partition_shapes(
        &self,
        gpu_sm_count: usize,
        batch_size: usize,
        query_width: usize,
    ) -> Vec<PartitionShape> {
        let n_devices = self.attention.tp_degree;
        let groups = &self.attention.groups;
        let mut seen: HashSet<SmallVec<[usize; 6]>> = HashSet::new();
        let mut shapes: Vec<PartitionShape> = Vec::new();
        // Flash probes sit one token past each 512-key boundary. MLA's host
        // partition count may change inside a chunk, so probe every decode
        // length.
        let has_mla = sweeps_every_length(groups);
        let stride = if has_mla { 1 } else { SPLIT_K_CHUNK_LEN };
        let max_cached_len = self.max_seq_len.saturating_sub(usize::from(has_mla));
        let last_probe = max_cached_len + usize::from(!has_mla);
        for cache_length in (0..=last_probe).step_by(stride) {
            let per_group_np: SmallVec<[usize; 6]> = groups
                .iter()
                .filter(|kv| !kv.dispatch_metadata.unread)
                .map(|kv| {
                    if kv.dispatch_metadata.partition_policy == PartitionPolicy::SelfSized {
                        1
                    } else if kv.dispatch_metadata.partition_policy == PartitionPolicy::Ladder512 {
                        split_kv_decode_partitions(
                            batch_size,
                            cache_length + 1,
                            kv.sliding_window(),
                            kv.kv_heads_per_device(n_devices),
                            gpu_sm_count,
                        )
                    } else if let Some(q_heads) = kv.q_heads_per_device(n_devices) {
                        mla_num_partitions(
                            batch_size,
                            cache_length + 1,
                            query_width,
                            q_heads,
                            gpu_sm_count,
                        )
                    } else if kv
                        .dispatch_metadata
                        .fields
                        .contains(&DispatchMetadataField::NumPartitions)
                    {
                        compute_num_partitions(
                            batch_size,
                            cache_length + 1,
                            kv.kv_heads_per_device(n_devices),
                            gpu_sm_count,
                        )
                    } else {
                        1
                    }
                })
                .collect();
            let mut capture_fields = per_group_np.clone();
            capture_fields.extend(self.mla_hip_key_code(
                batch_size,
                cache_length + 1,
                gpu_sm_count,
            ));
            if seen.insert(capture_fields) {
                // Flash probes land one token past a split transition; MLA
                // probes land on it. Bound the previous run just before that
                // transition.
                if let Some(prev) = shapes.last_mut() {
                    prev.max_cache_length =
                        cache_length.saturating_sub(if has_mla { 1 } else { 2 });
                }
                shapes.push(PartitionShape {
                    per_group_np,
                    // The probe itself can sit past the end; every cache
                    // length in the chunk yields the same counts, so report
                    // one a caller can actually claim.
                    cache_length: cache_length.max(1).min(max_cached_len),
                    max_cache_length: max_cached_len,
                });
            }
        }
        shapes
    }

    /// Extra capture field for qualified dense MLA's HIP launch geometry.
    ///
    /// Keeping both backend counts preserves eager partitioning without a
    /// device API dependency in the KV layer. CUDA can capture redundant
    /// shapes. The ladder rank fits an eight-bit key even when HIP launches
    /// 256 partitions.
    #[must_use]
    pub fn mla_hip_key_code(
        &self,
        batch_size: usize,
        max_cache_valid_length: usize,
        sm_count: usize,
    ) -> Option<usize> {
        // A multi-group model (GLM-5.3's MLA beside its indexer) is qualified
        // on CUDA only, whose kernel reads the split from its device record.
        let [kv] = self.attention.groups.as_slice() else {
            return None;
        };
        if !self.qualifiers.mla_hip_split
            || kv.dispatch_metadata.partition_policy != PartitionPolicy::Legacy
        {
            return None;
        }
        let heads = kv.q_heads_per_device(self.attention.tp_degree)?;
        // Wider FP8 head groups can also switch block-M with the cache length.
        assert!(
            heads <= 16,
            "qualified dense MLA capture requires at most 16 Q heads per device"
        );
        // The decode graph this key selects is single-token, so the fold tile
        // count is 1. The key builder (`GraphCaptureManager::decode_key`)
        // asserts its batch is a width-one decode, so a wider verify step can
        // never be keyed against a captured graph; no key here needs a wider
        // fold count.
        let np = hip_mla_num_partitions(batch_size, max_cache_valid_length, heads, sm_count, 1);
        Some(hip_mla_partition_rank(np))
    }
}

fn next_power_of_two(val: usize) -> usize {
    if val == 0 {
        return 1;
    }
    let mut p = 1usize;
    while p < val {
        p <<= 1;
    }
    p
}

#[cfg(test)]
mod tests {
    use engine_core::{KvAttn, KvStorage};

    use super::*;

    const SM_COUNT: usize = 148;

    /// A verify step's query bound floors at the anchor plus its drafts:
    /// a wider recorded max stays, a narrower one is raised, and the
    /// cache-length bound never moves.
    #[test]
    fn verify_query_bounds_floor_at_the_width_plus_one() {
        assert_eq!(verify_query_bounds([1, 4096], 3), [4, 4096]);
        assert_eq!(verify_query_bounds([9, 4096], 3), [9, 4096]);
        assert_eq!(verify_query_bounds([0, 0], 0), [1, 0]);
        // The widest width keeps the block width's own query bound.
        assert_eq!(verify_query_bounds([1, 4096], 5), [6, 4096]);
    }

    #[test]
    fn staged_num_partitions_reads_the_schema_slot() {
        let schema = engine_core::DispatchMetadataSchema::split_k();
        let record: engine_core::kv_manager::DispatchFields = [4, 1, 7, 900].into_iter().collect();
        assert_eq!(staged_num_partitions(&record, &schema), 7);
        let no_slot = engine_core::DispatchMetadataSchema::device_batch_cache_length();
        assert_eq!(staged_num_partitions(&record, &no_slot), 1);
    }

    #[test]
    #[should_panic(expected = "its schema puts NumPartitions at slot 2")]
    fn staged_num_partitions_refuses_a_record_shorter_than_its_schema() {
        let schema = engine_core::DispatchMetadataSchema::split_k();
        let record: engine_core::kv_manager::DispatchFields = [4, 1].into_iter().collect();
        let _ = staged_num_partitions(&record, &schema);
    }

    #[test]
    fn try_staged_num_partitions_refuses_a_record_shorter_than_its_schema() {
        let schema = engine_core::DispatchMetadataSchema::split_k();
        let short: engine_core::kv_manager::DispatchFields = [4, 1].into_iter().collect();
        assert_eq!(try_staged_num_partitions(&short, &schema), None);
        let negative: engine_core::kv_manager::DispatchFields =
            [4, 1, -1, 900].into_iter().collect();
        assert_eq!(try_staged_num_partitions(&negative, &schema), None);
        let full: engine_core::kv_manager::DispatchFields = [4, 1, 7, 900].into_iter().collect();
        assert_eq!(try_staged_num_partitions(&full, &schema), Some(7));
        let no_slot = engine_core::DispatchMetadataSchema::device_batch_cache_length();
        assert_eq!(try_staged_num_partitions(&short, &no_slot), Some(1));
    }

    #[test]
    fn hip_mla_launch_boundaries_and_large_partition_key_are_preserved() {
        for (keys, expected) in [
            (0, 1),
            (256, 1),
            (257, 2),
            (512, 2),
            (513, 4),
            (1024, 4),
            (1025, 8),
            (8192, 32),
            (8193, 48),
            (16384, 64),
            (16385, 96),
            (32768, 128),
            (32769, 192),
            (49153, 256),
        ] {
            assert_eq!(hip_mla_num_partitions(1, keys, 12, 256, 1), expected);
        }
        assert_eq!(hip_mla_num_partitions(16, 32768, 12, 256, 1), 32);
    }

    #[test]
    fn hip_mla_two_tile_fold_targets_one_wave() {
        // The S>=6 fold spans two M-tiles per (batch, partition),
        // so the measured optimum is one wave of the true CTA count,
        // sm_count / (batch * 2), page-capped and ladder-bucketed. Pinned at
        // the MI355X sweep shapes (Kimi K3 verify, H=12, fp8 KV).
        for (batch, keys, expected) in [
            (1, 32768, 128),
            (2, 32768, 64),
            // 256 / 6 = 42.67 rounds up to the 64 rung: the 48 mid-bucket
            // rags the key stream (5.33 tiles per partition); the round-up
            // measured +10.7% at this shape.
            (3, 32768, 64),
            (4, 32768, 32),
            (4, 8192, 32),
            (4, 122_880, 32),
            (1, 122_880, 128),
        ] {
            assert_eq!(
                hip_mla_num_partitions(batch, keys, 12, 256, 8),
                expected,
                "batch {batch}, keys {keys}"
            );
        }
        for (heads, seq_len, expected) in [
            // S=6/7 fold the same two tiles as S=8; H=16 splits from S=5.
            (12, 6, 32),
            (12, 7, 32),
            (16, 5, 32),
            // Single-tile widths keep the two-wave counts.
            (12, 5, 128),
            (12, 1, 128),
        ] {
            assert_eq!(
                hip_mla_num_partitions(4, 32768, heads, 256, seq_len),
                expected,
                "heads {heads}, seq_len {seq_len}"
            );
        }
    }

    #[test]
    fn hip_mla_single_tile_fold_at_low_heads_targets_one_wave() {
        // The drafter's 8-head S=7 fold packs M=56 into one tile, so its CTAs
        // are batch-only and one wave of them fills the device. Pinned at the
        // MI355X sweep shape (DSpark drafter, S=7, b4, fp8 KV, nk 87040,
        // decode plus reduce): np=64 (one wave) 84.1us, np=128 (two waves)
        // 99.3us, np=32 (half a wave) 136.6us.
        for (keys, expected) in [
            // 16k is page-capped to 64 by both arms (64 split pages).
            (16384, 64),
            (32768, 64),
            (87040, 64),
            (131_072, 64),
        ] {
            assert_eq!(
                hip_mla_num_partitions(4, keys, 8, 256, 7),
                expected,
                "keys {keys}"
            );
        }
        // Batch ladder at 32k: one wave, rounded up to a power-of-two rung.
        for (batch, expected) in [(1, 128), (2, 128), (3, 128), (4, 64), (8, 32)] {
            assert_eq!(
                hip_mla_num_partitions(batch, 32768, 8, 256, 7),
                expected,
                "batch {batch}"
            );
        }
        // S=1 at the same heads is latency-bound per CTA and keeps two waves,
        // as do the M <= 16 single-tile shapes on the legacy BM=16 launch.
        assert_eq!(hip_mla_num_partitions(4, 32768, 8, 256, 1), 128);
        assert_eq!(hip_mla_num_partitions(4, 32768, 8, 256, 2), 128);
        assert_eq!(hip_mla_num_partitions(4, 32768, 4, 256, 4), 128);
        // 9 heads is past the single-tile fold gate and keeps two waves.
        assert_eq!(hip_mla_num_partitions(4, 32768, 9, 256, 7), 128);
        // The H=12 S=8 verify shape has two M tiles and keeps its one-wave
        // target (np=32), same as without the query width.
        assert_eq!(hip_mla_num_partitions(4, 32768, 12, 256, 8), 32);
    }

    #[test]
    fn hip_mla_short_chunk_fold_buckets_track_the_launch_ladder() {
        // A short prompt chunk pads its query rows to a bucket ceiling and
        // spans one M-tile per 4 tokens at 12 heads (48 rows), so the tile
        // count and the split both key on the ceiling, not the raw width.
        for (batch, keys, width, expected) in [
            (1, 32768, 23, 32),
            (2, 32768, 23, 16),
            (4, 32768, 23, 8),
            (4, 131_072, 23, 8),
            (1, 32768, 128, 8),
            (4, 32768, 128, 2),
            (4, 131_072, 128, 2),
        ] {
            assert_eq!(
                hip_mla_num_partitions(batch, keys, 12, 256, width),
                expected,
                "batch {batch}, keys {keys}, width {width}"
            );
        }
        // Every width inside a bucket answers the bucket's count: the launch
        // folds the ceiling, so a host count derived from the raw width would
        // desync from the grid the kernel spans.
        for width in [17, 23, 32] {
            assert_eq!(
                hip_mla_num_partitions(4, 32768, 12, 256, width),
                hip_mla_num_partitions(4, 32768, 12, 256, 32),
                "width {width} must answer the S=32 bucket"
            );
        }
        assert_eq!(hip_mla_fold_num_m_tiles(12, 23), 8);
        assert_eq!(hip_mla_fold_num_m_tiles(12, 9), 4);
        // 16 heads tile at 64 rows (4 tokens), so a 16-token bucket is 4 tiles.
        assert_eq!(hip_mla_num_partitions(4, 32768, 16, 256, 16), 16);
        // Head counts with no head-aligned tile under the cliff keep their
        // single-token geometry, so the count is the plain decode one.
        assert_eq!(hip_mla_num_partitions(4, 32768, 10, 256, 23), 128);
    }

    #[test]
    fn hip_mla_wide_head_fold_keeps_a_single_tile() {
        // A head count past the fold envelope has no decode fold at any width,
        // so its M-tile count is 1 and its split is the S=1-style single-tile
        // count. The K3 DSpark TP2 shape (48 heads) at a verify width used
        // to read a two-tile fold and trip the multi-tile pack assert in
        // `hip_mla_num_partitions`.
        for (heads, width) in [(48, 8), (48, 1), (24, 8), (24, 1)] {
            assert_eq!(
                hip_mla_fold_num_m_tiles(heads, width),
                1,
                "heads {heads}, width {width}"
            );
        }
        for (batch, keys) in [(4, 32768), (8, 32768), (4, 102_400)] {
            assert_eq!(
                hip_mla_num_partitions(batch, keys, 48, 256, 8),
                hip_mla_num_partitions(batch, keys, 48, 256, 1),
                "heads 48, batch {batch}, keys {keys}"
            );
            assert_eq!(
                hip_mla_num_partitions(batch, keys, 24, 256, 8),
                hip_mla_num_partitions(batch, keys, 24, 256, 1),
                "heads 24, batch {batch}, keys {keys}"
            );
        }
    }

    #[test]
    fn hip_mla_capture_key_stays_the_ladder_position_of_the_single_token_split() {
        let config = Config {
            device_ordinals: (0..8).collect(),
            ..Config::default()
        };
        let key = |model: &ModelParams| {
            let mut geometry = CaptureGeometry::from_registry(&config, model);
            // The fixture is no registry entry, so nothing verifies it at the
            // run's degree; qualify it as an entry verified there would be.
            geometry.qualifiers.mla_hip_split = model.mla_decode_capture_supported;
            geometry.mla_hip_key_code(1, 65536, 256)
        };
        // A single dense MLA group of an entry verified at the run's degree
        // keys on the ladder rank of its single-token split.
        let mut mla = glm_mla_group();
        assert_eq!(key(&mla), Some(11));
        mla.mla_decode_capture_supported = false;
        assert_eq!(key(&mla), None);
        let glm = engine_core::test_models::glm_5_3_nvfp4();
        assert!(glm.mla_decode_capture_supported);
        assert_eq!(key(&glm), None);
    }

    /// GLM-5.3 NVFP4's MLA group without the indexer beside it: one dense
    /// latent under 64 Q heads.
    fn glm_mla_group() -> ModelParams {
        let mut model = engine_core::test_models::glm_5_3_nvfp4();
        model.kv_cache_configs.truncate(1);
        model
    }

    #[test]
    fn mla_capture_probes_leave_room_for_the_decode_query() {
        let model = engine_core::test_models::glm_5_3_nvfp4();
        for limit in [1, 257, 32768] {
            let config = Config {
                device_ordinals: (0..8).collect(),
                max_seq_len: limit,
                ..Config::default()
            };
            let shapes =
                CaptureGeometry::from_registry(&config, &model).reachable_partition_shapes(256, 1);
            assert!(!shapes.is_empty());
            for shape in shapes {
                assert!(shape.cache_length < limit);
                assert!(shape.max_cache_length < limit);
                assert!(shape.cache_length <= shape.max_cache_length);
            }
        }
    }

    #[test]
    fn hip_mla_capture_mirror_tracks_the_reviewed_device_heuristic() {
        let source = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/kernels/src/nn/attention/gpu/mha_decode_partition_heuristic.mojo"
        ))
        .expect("HIP partition source");
        assert!(source.contains("comptime MAX_HIP_PARTITIONS = 256"));
        // The two Mojo constants the mirror hardcodes: the MTP ladder's top
        // and the head count past which the fold does not exist.
        assert!(source.contains("comptime AMD_MLA_DECODE_MTP_SEQ_LEN = 8"));
        assert!(source.contains("comptime AMD_MLA_DECODE_FOLD_MAX_NUM_HEADS = 16"));
        // The fold-tile helper is hashed too: it decides the M-tile count the
        // heuristic consumes, so a ladder split change must invalidate the
        // mirror even when the heuristic body itself still matches.
        let mut reviewed = code_of(&source, "def amd_mla_decode_fold_num_m_tiles(");
        reviewed.push_str(&code_of(&source, "def amd_mla_decode_fold_m_tile_rows("));
        reviewed.push_str(&code_of(&source, "def amd_mla_decode_fold_seq_len_bucket("));
        reviewed.push_str(&code_of(&source, "def hip_mha_decoding_num_partitions("));
        reviewed.push_str(&code_of(&source, "def _bucket_partitions("));
        // Device changes must invalidate the mirror even if old vectors still pass.
        let fingerprint = reviewed
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        assert_eq!(
            fingerprint, 0xd89d_d2d1_236a_6924,
            "HIP partition heuristic changed: revalidate the host capture mirror"
        );
    }

    /// A file under `max/kernels/src/nn/attention/gpu/nvidia/sm100/`.
    fn read_sm100_source(file: &str) -> String {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/kernels/src/nn/attention/gpu/nvidia/sm100/"
        );
        std::fs::read_to_string(format!("{dir}{file}"))
            .unwrap_or_else(|e| panic!("{dir}{file}: {e}"))
    }

    /// The code of the Mojo `def` starting `start`, up to the next top-level
    /// item, with its docstring and comments dropped and every run of
    /// whitespace one space.
    fn code_of(source: &str, start: &str) -> String {
        let body = &source[source.find(start).unwrap_or_else(|| panic!("no {start}"))..];
        let body = &body[..body.find("\n\n\n").unwrap_or(body.len())];
        let mut parts = body.split("\"\"\"");
        let code: String = [parts.next(), parts.nth(1)].into_iter().flatten().collect();
        code.lines()
            .map(|line| line.split('#').next().unwrap_or_default())
            .collect::<Vec<_>>()
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Two KV groups with different head counts, so their partition counts
    /// differ at the same cache length.
    fn two_head_counts(max_batch_size: usize, n_devices: usize) -> (ModelParams, Config) {
        let mut model = engine_core::test_models::windowed_full_hybrid();
        model.kv_cache_configs[1].num_kv_heads = 2;
        let config = Config {
            max_batch_size,
            max_seq_len: 2048,
            device_ordinals: (0..n_devices).collect(),
            ..Config::default()
        };
        (model, config)
    }

    fn shape_at(
        model: &ModelParams,
        batch_size: usize,
        cache_length: usize,
        n_devices: usize,
    ) -> SmallVec<[usize; 6]> {
        model
            .kv_cache_configs
            .iter()
            .map(|kv| {
                compute_num_partitions(
                    batch_size,
                    cache_length + 1,
                    kv.kv_heads_per_device(n_devices),
                    SM_COUNT,
                )
            })
            .collect()
    }

    /// The split-K rung ladder against the Mojo it ports. A kernel change
    /// fails here rather than silently keying capture on a split the kernel
    /// no longer picks.
    #[test]
    fn the_split_k_ladder_matches_the_mojo_kernel() {
        let read = read_sm100_source;
        let ladder = SPLIT_K_P_LADDER.map(|rung| rung.to_string()).join(", ");
        assert_eq!(
            code_of(&read("attention_utils.mojo"), "def splitk_p_ladder["),
            format!(
                "def splitk_p_ladder[sm_count: Int]() -> List[Int]: return [{ladder}, sm_count]"
            ),
        );
    }

    /// `m3_dense_decode_capture_bucket` against the Mojo it models: the WS-G
    /// arm's `by_cache` divisor, and `_bucket_ws`'s snap-up-the-ladder code
    /// (comments aside). The full launch value also depends on
    /// `_ws_g_p_ceiling`, whose constants the property test below hardcodes;
    /// those two checks keep this port honest when the kernel changes.
    #[test]
    fn m3_dense_bucket_pins_the_kernels_auto_split_selection() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/kernels/src/nn/attention/gpu/nvidia/sm100/"
        );
        let dispatch = std::fs::read_to_string(format!("{dir}dispatch.mojo"))
            .unwrap_or_else(|e| panic!("{dir}dispatch.mojo: {e}"));
        assert!(
            dispatch.contains("512 * config.depth // 128"),
            "the WS-G ladder divisor moved off 512 at depth 128"
        );
        assert!(
            dispatch.contains("comptime WS_RAW_GRID_CLAMP: UInt32 = 4")
                && dispatch.contains("comptime WS_SWEEP_MAX_RAW_GRID: UInt32 = 24"),
            "ws_p_ceiling's constants moved; re-derive the ceiling port below"
        );
        // The code of `_bucket_ws`, docstring and comments dropped, every
        // run of whitespace one space.
        let start = dispatch.find("def _bucket_ws[").expect("_bucket_ws moved");
        let body = &dispatch[start..];
        let body = &body[..body.find("\n\n\n").unwrap_or(body.len())];
        let mut parts = body.split("\"\"\"");
        let code: String = [parts.next(), parts.nth(1)].into_iter().flatten().collect();
        let normalized: String = code
            .lines()
            .map(|line| line.split('#').next().unwrap_or_default())
            .collect::<Vec<_>>()
            .join(" ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            normalized,
            "def _bucket_ws[sm_count: Int](n: Int, p_max: Int, raw_grid: Int) -> Int: \
             comptime _LADDER = splitk_p_ladder[sm_count]() comptime first_rung: \
             Int = _LADDER[0] var waves_unsplit = ceildiv(raw_grid, sm_count) \
             var waves_split = ceildiv(first_rung * raw_grid, sm_count) var \
             split_saves_a_wave = waves_split < first_rung * waves_unsplit var \
             short_cache = n < first_rung var grid_saturated = raw_grid >= \
             sm_count if short_cache and grid_saturated and not \
             split_saves_a_wave: return 1 comptime for v in _LADDER: if n <= v: \
             return min(v, p_max) return min(sm_count, p_max)",
        );
    }

    #[test]
    fn m3_dense_capture_bucket_sits_at_the_ladder_rungs() {
        let bucket = |keys: usize| m3_dense_decode_capture_bucket(keys, None, 1, 2, 148);
        // `desired = keys / 512`; snap up, then cap at 74 for this grid.
        assert_eq!(bucket(0), 2);
        assert_eq!(bucket(1_024), 2, "desired 2 stays on the first rung");
        assert_eq!(bucket(1_536), 4, "desired 3 snaps up to rung 4");
        assert_eq!(bucket(2_560), 6, "desired 5 snaps up to rung 6");
        assert_eq!(bucket(3_690), 8, "desired 7 snaps up to rung 8");
        assert_eq!(bucket(4_096), 8, "desired 8 stays on rung 8");
        assert_eq!(bucket(16_896), 48, "desired 33 snaps up to rung 48");
        assert_eq!(bucket(33_280), 74, "rung 96 is capped at 74");
        assert_eq!(bucket(49_664), 74, "past the top rung stays capped");
        // The reported failure: the np=8 capture and the subsequent kernel rungs.
        assert_ne!(bucket(2_561), bucket(3_690));
        assert_ne!(bucket(3_690), bucket(4_609));
        assert_eq!(bucket(3_690), bucket(4_096));
    }

    /// A windowed group's ladder is sized from its window, so its bucket is
    /// constant once the cache runs past the window — while the same keys on
    /// the causal group keep climbing.
    #[test]
    fn m3_dense_bucket_takes_a_window_from_its_visible_keys() {
        let full = |keys: usize| m3_dense_decode_capture_bucket(keys, None, 1, 2, 148);
        let windowed = |keys: usize| m3_dense_decode_capture_bucket(keys, Some(2_048), 1, 2, 148);
        assert_eq!(windowed(1_024), full(1_024), "inside the window");
        let past = windowed(3_690);
        assert_eq!(past, full(2_048), "the window's keys at any depth past it");
        assert_eq!(windowed(16_384), past);
        assert_ne!(past, full(3_690), "the causal group still climbs");
    }

    /// The bucket's contract: two cache lengths that share a bucket share the
    /// partition count the kernel launches with, because every other
    /// `_bucket_ws` input is fixed across one capture (batch, head sharding,
    /// SM count). A violation means the key merged two launch geometries —
    /// the exact bug the bucket exists to close.
    #[test]
    fn m3_dense_bucket_implies_one_kernel_split_per_bucket() {
        let bucket_ws = |n: usize, p_max: usize, raw_grid: usize, sm_count: usize| {
            let first_rung = SPLIT_K_P_LADDER[0];
            let waves_unsplit = raw_grid.div_ceil(sm_count);
            let waves_split = (first_rung * raw_grid).div_ceil(sm_count);
            let split_saves_a_wave = waves_split < first_rung * waves_unsplit;
            let (short_cache, grid_saturated) = (n < first_rung, raw_grid >= sm_count);
            if short_cache && grid_saturated && !split_saves_a_wave {
                return 1;
            }
            for &rung in &SPLIT_K_P_LADDER {
                if n <= rung {
                    return rung.min(p_max);
                }
            }
            sm_count.min(p_max)
        };
        let ws_p_ceiling = |raw_grid: usize, sm_count: usize| {
            const WS_RAW_GRID_CLAMP: usize = 4;
            const WS_SWEEP_MAX_RAW_GRID: usize = 24;
            let oversub = WS_SWEEP_MAX_RAW_GRID / WS_RAW_GRID_CLAMP;
            let g = raw_grid.max(1);
            (sm_count * oversub / g).clamp(1, sm_count / g.min(WS_RAW_GRID_CLAMP))
        };
        let ws_g_p_ceiling = |raw_grid: usize, sm_count: usize| {
            const WS_SWEEP_MAX_RAW_GRID: usize = 24;
            let p = ws_p_ceiling(raw_grid, sm_count);
            if raw_grid > WS_SWEEP_MAX_RAW_GRID {
                p.min(sm_count / raw_grid).max(1)
            } else {
                p
            }
        };
        // Every work-item count a captured decode graph can fix —
        // `raw_grid` is the scheduled-head count times the batch, bounded
        // by the waves the device can schedule. The property depends only
        // on it, so sweep it directly.
        for sm_count in [148usize, 160] {
            for raw_grid in 1..=2 * sm_count {
                let p_max = ws_g_p_ceiling(raw_grid, sm_count);
                let mut p_per_bucket = std::collections::HashMap::new();
                for keys in 1..=(32 * 512 + 1) {
                    let p = bucket_ws(keys / 512, p_max, raw_grid, sm_count);
                    let bucket = m3_dense_decode_capture_bucket(keys, None, raw_grid, 1, sm_count);
                    assert_eq!(bucket, p, "bucket must be the launched P");
                    let seen = p_per_bucket.entry(bucket).or_insert(p);
                    assert_eq!(
                        *seen, p,
                        "sm_count {sm_count}, raw_grid {raw_grid}: bucket {bucket} \
                         spans two kernel splits ({} and {p} at {keys} keys)",
                        *seen,
                    );
                }
            }
        }
        // The measured failure at MiniMax-M3 TP2 on B200: a 2,561-key capture
        // under the `np = 8` run splits 6 ways where the 3,690-key eager
        // step splits 8 ways.
        let p = |keys: usize| bucket_ws(keys / 512, ws_g_p_ceiling(2, 148), 2, 148);
        assert_eq!(p(2_561), 6);
        assert_eq!(p(3_690), 8);
    }

    /// Distinct depth-64 splits get distinct `AttnKey.d64_split` codes.
    #[test]
    fn ws_d64_capture_key_code_ranks_the_split() {
        for sm_count in [148, 160, 300] {
            for (q_rows, kv_heads) in [(8, 2), (8, 8), (8, 16), (64, 2)] {
                for batch in [1, 2, 3, 4, 8, 16, 32, 40, 64, 128] {
                    for window in [None, Some(2048)] {
                        let mut split_of_code = std::collections::HashMap::new();
                        for keys in (1..=600).flat_map(|k| [256 * k - 1, 256 * k]) {
                            let split = ws_d64_decode_partitions(
                                q_rows, keys, window, batch, kv_heads, sm_count,
                            )
                            .expect("a warp-specialized tile");
                            let code = ws_d64_capture_key_code(
                                q_rows, keys, window, batch, kv_heads, sm_count,
                            );
                            assert_eq!(
                                *split_of_code.entry(code).or_insert(split),
                                split,
                                "{sm_count} {q_rows} {kv_heads} {batch} {window:?} {keys}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ws_d64_decode_partitions_follow_the_layout_g_and_e_routes() {
        let dispatch = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo"
        ))
        .expect("dispatch.mojo");
        for pinned in [
            "8192 if config.depth >= 128 else 65536",
            "comptime ws_e_p_cap = UInt32(64)",
            "comptime ws_e_max_raw_grid_d64 = UInt32(2)",
            "comptime splitk_oversubscribe = MaskType.sliding_window_size() == 0",
            "return [2]",
        ] {
            assert!(
                dispatch.contains(pinned),
                "dispatch.mojo moved off `{pinned}`"
            );
        }
        let e = |keys, window, batch| ws_d64_decode_partitions(64, keys, window, batch, 16, 148);
        // The measured split: 2 below 768 keys, and rung 4 is neither a
        // cluster candidate nor allowed onto workspace.
        assert_eq!(e(702, None, 1), Some(2));
        assert_eq!(e(767, None, 1), Some(2));
        assert_eq!(e(768, None, 1), Some(1));
        assert_eq!(e(1_037, None, 1), Some(1));
        assert_eq!(e(1_037, Some(2_048), 2), Some(1));
        // Ten rows fill a wave; 2 still saves one.
        assert_eq!(e(100, None, 10), Some(2));
        // A decode row on Layout-G launches its rung on workspace.
        let g = |keys| ws_d64_decode_partitions(8, keys, None, 1, 16, 148);
        assert_eq!((g(702), g(1_037), g(4_000)), (Some(2), Some(4), Some(16)));
        assert_eq!(ws_d64_decode_partitions(65, 702, None, 1, 16, 148), None);
    }

    /// A kernel chip change fails here instead of keying capture on a split
    /// the kernel no longer picks.
    #[test]
    fn d64_capture_sm_window_matches_the_mojo_kernel() {
        let source = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/kernels/src/nn/attention/gpu/nvidia/sm100/attention_utils.mojo"
        ))
        .expect("attention_utils.mojo");
        let body = source
            .split("def clusters_per_wave")
            .nth(1)
            .and_then(|rest| rest.split("\ndef ").next())
            .expect("clusters_per_wave");
        let modeled: std::collections::BTreeSet<usize> = body
            .lines()
            .filter_map(|line| {
                let arm = line.trim().strip_prefix("case")?.split(':').next()?;
                arm.trim().parse().ok()
            })
            .collect();
        assert_eq!(modeled, WS_D64_SM_COUNTS.into());
        for (version, sm_count, modeled) in [
            ((10, 0), 148, true),
            ((10, 3), 160, true),
            ((10, 3), 148, true),
            ((9, 0), 148, false),
            ((10, 1), 148, false),
            ((10, 0), 132, false),
        ] {
            assert_eq!(
                ws_d64_models_chip(version, sm_count),
                modeled,
                "{version:?}, {sm_count} SMs"
            );
        }
    }

    /// Laguna S-2.1's verify and drafter block, 8 query rows per request on
    /// 148 SMs: one request takes two partitions in the windowed groups at
    /// every length, and in the full group (48 query heads) two below 1,536
    /// keys and three from there; two or more requests take one partition in
    /// every group. A change to `_ws_g_route` in `dispatch.mojo` updates
    /// [`ws_g_d128_partitions`] and the pins below in the same commit.
    #[test]
    fn ws_g_d128_partitions_follow_the_unfused_layout_g_route() {
        let dispatch = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo"
        ))
        .expect("dispatch.mojo");
        for pinned in [
            "fa4_config_ws_unfused = fa4_config_2q.with_bm(32)",
            "comptime splitk_oversubscribe = MaskType.sliding_window_size() == 0",
            "return [2]",
        ] {
            assert!(
                dispatch.contains(pinned),
                "dispatch.mojo moved off `{pinned}`"
            );
        }
        let sliding = |keys, batch| ws_g_d128_partitions(8, 9, keys, Some(512), batch, 8, 148);
        let full = |keys, batch| ws_g_d128_partitions(8, 6, keys, None, batch, 8, 148);
        for keys in [1, 300, 511, 513, 2_048, 65_536] {
            assert_eq!(sliding(keys, 1), Some(2), "{keys} keys");
            for batch in [2, 19, 32, 128] {
                assert_eq!(sliding(keys, batch), Some(1), "{keys} keys, {batch} rows");
                assert_eq!(full(keys, batch), Some(1), "{keys} keys, {batch} rows");
            }
        }
        assert_eq!(full(1_535, 1), Some(2));
        assert_eq!(
            (full(1_536, 1), full(2_048, 1), full(16_384, 1)),
            (Some(3), Some(3), Some(3))
        );
        // A decode row fuses onto one CTA per KV head.
        assert_eq!(
            ws_g_d128_partitions(1, 6, 16_384, None, 1, 8, 148),
            Some(32)
        );
        assert_eq!(ws_g_d128_partitions(33, 9, 512, None, 1, 8, 148), None);
        assert_eq!(ws_g_d128_partitions(8, 8, 512, None, 1, 8, 148), None);
    }

    #[test]
    fn self_partitioning_groups_keep_one_shape_across_cache_growth() {
        let (mut model, config) = two_head_counts(8, 1);
        model.kv_cache_configs[1].dispatch_metadata =
            engine_core::DispatchMetadataSchema::device_batch_cache_length();
        for batch_size in 1..=config.max_batch_size {
            let shapes = CaptureGeometry::from_registry(&config, &model)
                .reachable_partition_shapes(SM_COUNT, batch_size);
            for shape in &shapes {
                assert_eq!(shape.per_group_np[1], 1);
            }
            for cache_length in 0..=config.max_seq_len {
                let dense = compute_num_partitions(
                    batch_size,
                    cache_length + 1,
                    model.kv_cache_configs[0].num_kv_heads,
                    SM_COUNT,
                );
                assert!(
                    shapes
                        .iter()
                        .any(|s| s.per_group_np.as_slice() == [dense, 1])
                );
            }
        }
    }

    #[test]
    fn mla_capture_probes_match_serving_metadata() {
        let model = glm_mla_group();
        for n_devices in [2, 4, 8] {
            let config = Config {
                max_batch_size: 8,
                max_seq_len: 8192,
                device_ordinals: (0..n_devices).collect(),
                ..Config::default()
            };
            for batch_size in [1, 4, 8] {
                let shapes = CaptureGeometry::from_registry(&config, &model)
                    .reachable_partition_shapes(256, batch_size);
                let actual = |cache_length| {
                    let records = build_per_group_metadata(
                        &crate::derive::attention_geometry(&model, n_devices),
                        256,
                        batch_size,
                        &[(1, cache_length + 1)],
                        None,
                    );
                    SmallVec::<[usize; 6]>::from_slice(&[
                        usize::try_from(records[0][2]).expect("partition count")
                    ])
                };
                for shape in &shapes {
                    assert_eq!(
                        shape.per_group_np,
                        actual(u32::try_from(shape.cache_length).expect("cache length"))
                    );
                }
                for cache_length in 1..config.max_seq_len {
                    assert!(shapes.iter().any(|s| s.per_group_np
                        == actual(u32::try_from(cache_length).expect("cache length"))));
                }
            }
        }
    }

    /// Seven latent groups whose records no kernel reads: every record stages
    /// a constant fan-out and decode reaches one shape per batch size without
    /// the MLA length sweep.
    #[test]
    fn unread_records_stage_one_partition_and_reach_one_shape() {
        let group = KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 512,
            arity: 1,
            dispatch_metadata: engine_core::DispatchMetadataSchema::mla().into_unread(),
            attn: KvAttn::mla(64),
            ..Default::default()
        };
        let model = ModelParams {
            kv_cache_configs: smallvec::smallvec![group.clone(); 7],
            ..ModelParams::default()
        };
        let config = Config {
            max_batch_size: 32,
            max_seq_len: 4096,
            ..Config::default()
        };
        assert!(
            !sweeps_every_length(&model.kv_cache_configs),
            "an unread record needs no sweep"
        );
        let read = ModelParams {
            kv_cache_configs: smallvec::smallvec![KVCacheConfig {
                dispatch_metadata: engine_core::DispatchMetadataSchema::mla(),
                ..group
            }],
            ..ModelParams::default()
        };
        assert!(sweeps_every_length(&read.kv_cache_configs));
        for batch_size in [1, 8, 32] {
            let shapes = CaptureGeometry::from_registry(&config, &model)
                .reachable_partition_shapes(SM_COUNT, batch_size);
            assert_eq!(shapes.len(), 1);
            assert!(shapes[0].per_group_np.is_empty());
            for len in [1, 600, 4096] {
                let dims = vec![(1, len); model.kv_cache_configs.len()];
                let records = build_per_group_metadata(
                    &crate::derive::attention_geometry(&model, 1),
                    SM_COUNT,
                    batch_size,
                    &dims,
                    None,
                );
                for record in &records {
                    assert_eq!(record[2], 1, "len {len}");
                    assert_eq!(record[0], i64::try_from(batch_size).unwrap());
                }
            }
        }
    }

    /// Enumeration must cover every cache length decode can present, including
    /// under tensor parallelism, where heads are sharded before partitioning. A
    /// gap is a step whose pre-built work (a captured graph) is missing.
    #[test]
    fn enumeration_covers_every_cache_length() {
        for n_devices in [1, 4] {
            let (model, config) = two_head_counts(8, n_devices);
            for batch_size in 1..=config.max_batch_size {
                let enumerated: HashSet<SmallVec<[usize; 6]>> =
                    CaptureGeometry::from_registry(&config, &model)
                        .reachable_partition_shapes(SM_COUNT, batch_size)
                        .into_iter()
                        .map(|shape| shape.per_group_np)
                        .collect();
                for cache_length in 0..=config.max_seq_len {
                    let reached = shape_at(&model, batch_size, cache_length, n_devices);
                    assert!(
                        enumerated.contains(&reached),
                        "{n_devices} devices, batch {batch_size}, cache_len \
                         {cache_length}: {reached:?} was not enumerated",
                    );
                }
            }
        }
    }

    /// The probes sit one past each chunk's lower bound, so a `max_seq_len` that
    /// is itself a lower bound (1023, 1535, ...) is where the last chunk can
    /// fall off the end of the walk.
    #[test]
    fn enumeration_covers_a_chunk_boundary_max_seq_len() {
        let (model, _) = two_head_counts(4, 1);
        for max_seq_len in [1023, 1024, 1025, 1535, 2047, 2048] {
            let config = Config {
                max_batch_size: 4,
                max_seq_len,
                device_ordinals: vec![0],
                ..Config::default()
            };
            for batch_size in 1..=config.max_batch_size {
                let shapes = CaptureGeometry::from_registry(&config, &model)
                    .reachable_partition_shapes(SM_COUNT, batch_size);
                let enumerated: HashSet<SmallVec<[usize; 6]>> = shapes
                    .iter()
                    .map(|shape| shape.per_group_np.clone())
                    .collect();
                for cache_length in 0..=max_seq_len {
                    let reached = shape_at(&model, batch_size, cache_length, 1);
                    assert!(
                        enumerated.contains(&reached),
                        "max_seq_len {max_seq_len}, batch {batch_size}, cache_len \
                         {cache_length}: {reached:?} was not enumerated",
                    );
                }
                // A reported cache length has to be claimable, and has to land
                // on the counts it was reported with.
                for shape in &shapes {
                    assert!(
                        shape.cache_length <= max_seq_len,
                        "max_seq_len {max_seq_len}: reported cache_length {} is past the end",
                        shape.cache_length,
                    );
                    assert_eq!(
                        shape_at(&model, batch_size, shape.cache_length, 1),
                        shape.per_group_np,
                    );
                }
            }
        }
    }

    /// Callers build a sequence of the reported cache length and expect to land
    /// on the reported counts.
    #[test]
    fn each_cache_length_produces_its_own_counts() {
        let (model, config) = two_head_counts(4, 1);
        for batch_size in 1..=config.max_batch_size {
            for shape in CaptureGeometry::from_registry(&config, &model)
                .reachable_partition_shapes(SM_COUNT, batch_size)
            {
                assert_eq!(
                    shape_at(&model, batch_size, shape.cache_length, 1),
                    shape.per_group_np,
                );
            }
        }
    }

    /// What the reachable set saves over the cartesian product of each group's
    /// counts: the surplus tuples no cache length ever produces.
    #[test]
    fn enumeration_stays_below_the_per_group_product() {
        let (model, config) = two_head_counts(16, 1);
        let mut reachable = 0usize;
        let mut product = 0usize;
        for batch_size in 1..=config.max_batch_size {
            let shapes = CaptureGeometry::from_registry(&config, &model)
                .reachable_partition_shapes(SM_COUNT, batch_size);
            reachable += shapes.len();

            let mut per_group_counts = vec![HashSet::new(); model.kv_cache_configs.len()];
            for shape in &shapes {
                for (g, &np) in shape.per_group_np.iter().enumerate() {
                    per_group_counts[g].insert(np);
                }
            }
            product += per_group_counts.iter().map(HashSet::len).product::<usize>();
        }
        assert!(
            product > reachable,
            "reachable {reachable} should be below the cartesian product {product}",
        );
    }

    /// `split_kv_decode_partitions` against the Mojo it ports: the keys per
    /// partition, the combine's ceiling and the policy's code, comments
    /// aside. The kernel launches the metadata count exactly, so a drifted
    /// port keys capture on a count MAX Serve's metadata no longer carries.
    /// Also the query rows up to which the kernel honors that count, which
    /// the `ModuleV3` MiMo-V2 verify-width guard mirrors by hand.
    #[test]
    fn split_kv_decode_partitions_match_the_mojo_kernel() {
        let dispatch = read_sm100_source("dispatch.mojo");
        assert!(
            dispatch.contains(&format!(
                "comptime SPLIT_KV_KEYS_PER_PARTITION = {SPLIT_KV_KEYS_PER_PARTITION}\n"
            )),
            "SPLIT_KV_KEYS_PER_PARTITION moved off {SPLIT_KV_KEYS_PER_PARTITION}"
        );
        assert!(
            read_sm100_source("fa4_splitk_combine.mojo").contains(&format!(
                "comptime P_MAX = get_defined_int[\"FA4_COMBINE_P_MAX\", {SPLIT_KV_P_MAX}]()\n"
            )),
            "P_MAX moved off {SPLIT_KV_P_MAX}"
        );
        assert!(
            dispatch.contains("comptime SPLIT_KV_1Q_MAX_Q_ROWS = 128\n"),
            "SPLIT_KV_1Q_MAX_Q_ROWS moved off 128: move SPLIT_KV_MAX_QUERY_ROWS \
             (max/python/max/pipelines/architectures/mimo_v2_modulev3/model_config.py) \
             with it"
        );
        assert_eq!(
            code_of(&dispatch, "def mha_split_kv_decode_num_partitions["),
            "def mha_split_kv_decode_num_partitions[ sm_count: Int ]( batch_size: Int, \
             num_keys: Int, kv_heads_per_device: Int, sliding_window: Int = 0, ) -> Int: \
             var visible_keys = num_keys if sliding_window > 0: visible_keys = \
             min(num_keys, sliding_window) var by_wave = max(1, sm_count // max(1, \
             batch_size * kv_heads_per_device)) var want = min(visible_keys // \
             SPLIT_KV_KEYS_PER_PARTITION, by_wave, P_MAX) var p = 1 comptime for rung in \
             splitk_p_ladder[sm_count](): if rung <= want: p = rung return p",
        );
    }

    /// The table MAX's test of the Mojo policy also asserts
    /// (`max/tests/integration/nn/kv_cache/testdata/split_kv_decode_partitions.csv`):
    /// a change on either side without the other fails one of the two.
    #[test]
    fn split_kv_decode_partitions_match_the_shared_table() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/tests/integration/nn/kv_cache/testdata/split_kv_decode_partitions.csv"
        );
        let table = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut rows = table.lines().filter(|line| !line.starts_with('#'));
        assert_eq!(
            rows.next(),
            Some("batch_size,num_keys,kv_heads_per_device,sliding_window,sm_count,num_partitions")
        );
        let mut checked = 0;
        for row in rows.filter(|line| !line.trim().is_empty()) {
            let v: Vec<usize> = row
                .split(',')
                .map(|field| field.trim().parse().expect("an integer"))
                .collect();
            let [batch, keys, heads, window, sm_count, expected] = v[..] else {
                panic!("{row}: expected six fields");
            };
            let window = (window > 0).then_some(window);
            assert_eq!(
                split_kv_decode_partitions(batch, keys, window, heads, sm_count),
                expected,
                "{row}"
            );
            checked += 1;
        }
        assert!(checked > 0, "the table has no rows");
    }

    /// Two split K/V groups, as a `ModuleV3` MiMo-V2 export lays them out:
    /// a 128-key window over 39 layers of 8 heads, then 9 full-attention
    /// layers of 4 heads, each head one 320-wide row on `policy`.
    fn split_kv_model(policy: PartitionPolicy) -> ModelParams {
        let group = |num_layers, num_kv_heads, sliding_window| {
            let mut kv = engine_core::KVCacheConfig {
                num_layers,
                num_kv_heads,
                head_dim: 192 + 128,
                arity: 1,
                storage: KvStorage::paged(sliding_window),
                ..engine_core::KVCacheConfig::default()
            };
            kv.dispatch_metadata.partition_policy = policy;
            kv
        };
        ModelParams {
            name: "split-kv".to_owned(),
            kv_cache_configs: smallvec::smallvec![group(39, 8, Some(128)), group(9, 4, None)],
            page_size: 128,
            ..ModelParams::default()
        }
    }

    /// A data-parallel replica sizes each group by its `Ladder512` policy:
    /// the sliding group's window holds it at one partition where the legacy
    /// count is 32, and the full group snaps down to the ladder (10 where the
    /// legacy count is 16). `Legacy` groups keep `compute_num_partitions`.
    #[test]
    fn replica_partitions_follow_the_groups_policy() {
        use engine_core::KVCacheConfig;

        let np = |kv: &KVCacheConfig, keys: usize| {
            replica_num_partitions(
                kv.dispatch_metadata.partition_policy,
                kv.sliding_window(),
                1,
                keys,
                kv.kv_heads_per_device(1),
                SM_COUNT,
            )
        };
        let v3 = split_kv_model(PartitionPolicy::Ladder512);
        let [sliding, full] = &v3.kv_cache_configs[..] else {
            panic!("two groups");
        };
        assert_eq!(np(sliding, 32_768), 1);
        assert_eq!(np(full, 6_000), 10);
        let v2 = split_kv_model(PartitionPolicy::Legacy);
        for kv in &v2.kv_cache_configs {
            for keys in [1, 513, 6_000, 32_768, 262_144] {
                assert_eq!(
                    np(kv, keys),
                    compute_num_partitions(1, keys, kv.kv_heads_per_device(1), SM_COUNT)
                );
            }
        }
        assert_eq!(np(&v2.kv_cache_configs[0], 32_768), 32);
    }

    /// A windowed group sees at most its window, so a 128-key window
    /// never splits however long the cache; the full group does.
    #[test]
    fn a_short_window_never_splits() {
        for keys in [1, 511, 512, 4_096, 131_072, 262_144] {
            assert_eq!(
                split_kv_decode_partitions(1, keys, Some(128), 2, SM_COUNT),
                1
            );
        }
        assert_eq!(
            split_kv_decode_partitions(1, 262_144, None, 1, SM_COUNT),
            SM_COUNT
        );
        // A window wider than the cache bounds nothing.
        assert_eq!(
            split_kv_decode_partitions(1, 4_096, Some(8_192), 1, SM_COUNT),
            8
        );
    }

    /// Two split K/V groups at TP4 and 256k, both on `Ladder512`, and the
    /// same groups with the windowed one on the legacy count. Warmup asserts each synthetic batch lands on its shape, so the
    /// walk must enumerate exactly what the builder emits at every cache
    /// length, and report a length that lands on its own counts. The windowed
    /// group's `Ladder512` count is 1 throughout.
    #[test]
    fn ladder512_groups_enumerate_what_the_builder_emits() {
        let n_devices = 4;
        let native = split_kv_model(PartitionPolicy::Ladder512);
        for group in &native.kv_cache_configs {
            assert_eq!(
                group.dispatch_metadata.partition_policy,
                PartitionPolicy::Ladder512
            );
        }
        let mut mixed = native.clone();
        mixed.kv_cache_configs[0].dispatch_metadata.partition_policy = PartitionPolicy::Legacy;
        let config = Config {
            max_batch_size: 64,
            max_seq_len: 262_144,
            device_ordinals: (0..n_devices).collect(),
            ..Config::default()
        };
        let built = |model: &ModelParams, batch: usize, cache_length: usize| {
            let keys = u32::try_from(cache_length + 1).expect("fits");
            let dims = vec![(1, keys); model.kv_cache_configs.len()];
            build_per_group_metadata(
                &crate::derive::attention_geometry(model, n_devices),
                SM_COUNT,
                batch,
                &dims,
                None,
            )
            .iter()
            .map(|record| usize::try_from(record[2]).expect("a count"))
            .collect::<SmallVec<[usize; 6]>>()
        };
        for model in [&mixed, &native] {
            for batch in [1, 8, 64] {
                let shapes = CaptureGeometry::from_registry(&config, model)
                    .reachable_partition_shapes(SM_COUNT, batch);
                let enumerated: HashSet<SmallVec<[usize; 6]>> =
                    shapes.iter().map(|s| s.per_group_np.clone()).collect();
                for cache_length in 0..=config.max_seq_len {
                    let reached = built(model, batch, cache_length);
                    assert!(
                        enumerated.contains(&reached),
                        "batch {batch}, cache_len {cache_length}: {reached:?} not enumerated",
                    );
                }
                for shape in &shapes {
                    assert_eq!(built(model, batch, shape.cache_length), shape.per_group_np);
                    assert_eq!(
                        built(model, batch, shape.max_cache_length),
                        shape.per_group_np
                    );
                }
            }
        }
        let walked = CaptureGeometry::from_registry(&config, &native)
            .reachable_partition_shapes(SM_COUNT, 1);
        assert!(walked.iter().all(|s| s.per_group_np[0] == 1));
        assert_eq!(walked.last().map(|s| s.per_group_np[1]), Some(SM_COUNT));
    }

    /// The decode view's record values equal the whole-batch record built
    /// for the decode view's rows alone, and stay 0 when the record does
    /// not split.
    #[test]
    fn decode_view_fields_match_the_view_alone_and_zeros_match_no_split() {
        let model = glm_mla_group();
        let attention = crate::derive::attention_geometry(&model, 8);
        // A mixed batch: one prefill row, then two decode rows (the tail
        // view), and its mirror with the decode rows leading (the head
        // view). Query widths and cache lengths per row.
        let tail_rows = [(604, 1_096), (1, 100), (1, 200)];
        let head_rows = [(1, 100), (1, 200), (604, 1_096)];
        let record_of = |rows: &[(u32, u32)]| {
            engine_core::mixed_step_split::rows_split_record(
                rows.iter().map(|(q, c)| (*q as usize, *c as usize)),
                engine_core::mixed_step_split::mixed_step_decode_width(0),
            )
        };
        for rows in [&tail_rows, &head_rows] {
            let record = record_of(rows);
            let decode =
                engine_core::mixed_step_split::decode_view_triple(&record, rows.len(), |row| {
                    (rows[row].0 as usize, rows[row].1 as usize)
                })
                .map(|(count, q_max, valid_max)| {
                    let to_u32 = |v: usize| u32::try_from(v).expect("u32 rows stay u32");
                    (count, to_u32(q_max), to_u32(valid_max))
                })
                .expect("a mixed batch splits");
            let (q_max, valid_max) = rows
                .iter()
                .fold((0, 0), |(q, v), &(cq, cc)| (q.max(cq), v.max(cc + cq)));
            let built = build_per_group_metadata(
                &attention,
                SM_COUNT,
                rows.len(),
                &[(q_max, valid_max)],
                Some(decode),
            );
            // Values 0-2 keep the whole-batch meaning.
            let whole_batch = build_per_group_metadata(
                &attention,
                SM_COUNT,
                rows.len(),
                &[(q_max, valid_max)],
                None,
            );
            assert_eq!(built[0][0], i64::try_from(rows.len()).unwrap());
            assert_eq!(built[0][1], i64::from(q_max));
            assert_eq!(built[0][2], whole_batch[0][2]);
            // Values 3-5 equal values 0-2 of the record built for the
            // decode view's rows alone.
            let (dq_max, dvalid_max) = rows
                [engine_core::mixed_step_split::decode_view_rows(&record, rows.len()).unwrap()]
            .iter()
            .fold((0, 0), |(q, v), &(cq, cc)| (q.max(cq), v.max(cc + cq)));
            let view_alone = build_per_group_metadata(
                &attention,
                SM_COUNT,
                decode.0,
                &[(dq_max, dvalid_max)],
                None,
            );
            assert_eq!(built[0][3], view_alone[0][0]);
            assert_eq!(built[0][4], view_alone[0][1]);
            assert_eq!(built[0][5], view_alone[0][2]);
        }
        // A zeros record keeps the decode fields 0.
        let zeros = [0; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE];
        let built = build_per_group_metadata(
            &attention,
            SM_COUNT,
            tail_rows.len(),
            &[(604, 1_700)],
            engine_core::mixed_step_split::decode_view_triple(&zeros, tail_rows.len(), |row| {
                (tail_rows[row].0 as usize, tail_rows[row].1 as usize)
            })
            .map(|(count, q_max, valid_max)| {
                let to_u32 = |v: usize| u32::try_from(v).expect("u32 rows stay u32");
                (count, to_u32(q_max), to_u32(valid_max))
            }),
        );
        assert_eq!(built[0][3..], [0, 0, 0]);
    }

    /// A 6-value MLA record stays inline: no per-step heap allocation on
    /// any MLA step, decode-only and flag-off steps included.
    #[test]
    fn a_six_value_mla_record_stays_inline() {
        let model = glm_mla_group();
        let attention = crate::derive::attention_geometry(&model, 8);
        assert_eq!(attention.groups[0].dispatch_metadata.len(), 6);
        let built =
            build_per_group_metadata(&attention, SM_COUNT, 3, &[(4, 204)], Some((2, 4, 204)));
        for (g, record) in built.iter().enumerate() {
            assert_eq!(record.len(), attention.groups[g].dispatch_metadata.len());
            assert!(!record.spilled(), "a 6-value record must stay inline");
        }
    }

    /// A KV group whose per-device Q head count runs past the single
    /// 64-head group the MLA dispatch port implements is reported, and one
    /// that fits inside it is not. The count is per device, so the same group
    /// is fine at a wider device count, and a group that sizes its own split
    /// ([`PartitionPolicy::SelfSized`]) never asks the port at all.
    #[test]
    fn mla_dispatch_reports_a_group_wider_than_one_head_group() {
        let mut model = ModelParams {
            name: "synthetic/mla-wide-q".to_owned(),
            ..ModelParams::default()
        };
        model.kv_cache_configs.push(KVCacheConfig {
            num_layers: 24,
            attn: KvAttn::mla(128),
            ..KVCacheConfig::default()
        });
        let why = mla_dispatch_unsupported(&model, 1).expect("128 heads on one device");
        assert!(why.contains("KV group 0"), "{why}");
        assert!(why.contains("128 query heads per device"), "{why}");
        assert!(why.contains("single 64-head group"), "{why}");
        assert_eq!(mla_dispatch_unsupported(&model, 2), None, "64 per device");
        model.kv_cache_configs[0].attn = KvAttn::mla(MLA_HEAD_GROUP);
        assert_eq!(mla_dispatch_unsupported(&model, 1), None);
        // A GQA group declares no Q head count (its heads are not sharded
        // the way MLA's are), so it never reaches this gate.
        model.kv_cache_configs[0].attn = KvAttn::MHA;
        assert_eq!(mla_dispatch_unsupported(&model, 1), None);
        // Nor does a group at any width that sizes its own split.
        model.kv_cache_configs[0].attn = KvAttn::mla(96);
        model.kv_cache_configs[0].dispatch_metadata.partition_policy = PartitionPolicy::SelfSized;
        assert_eq!(mla_dispatch_unsupported(&model, 1), None);
    }
}
