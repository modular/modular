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
//! bounds) because it owns the inputs. It is isolated here so it can move
//! into a dedicated attention-spec object without touching the scheduler.

use engine_core::{DispatchMetadataField, DispatchMetadataSchema, KVCacheConfig, PartitionPolicy};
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

/// GLM-5.3 NVFP4's MLA latent group, as its artifact's KV records derive it:
/// 78 layers of one dense 576-wide latent under 64 Q heads, packable as NVFP4.
#[cfg(test)]
pub(crate) fn glm_latent_group() -> KVCacheConfig {
    KVCacheConfig {
        num_layers: 78,
        num_kv_heads: 1,
        head_dim: 512 + 64,
        arity: 1,
        dtype: engine_core::Dtype::Bfloat16,
        dispatch_metadata: DispatchMetadataSchema::mla(),
        attn: engine_core::KvAttn::mla(64),
        quant: engine_core::KvQuant::Fp4 {
            block: std::num::NonZeroUsize::new(16).expect("nonzero"),
            fp8_tail: 64,
            prefill_convert_top_k: std::num::NonZeroUsize::new(2048),
        },
        ..Default::default()
    }
}

impl AttentionGeometry {
    /// `groups`' attention geometry with heads sharded `tp_degree` ways.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn for_groups(groups: Vec<KVCacheConfig>, tp_degree: usize) -> Self {
        Self {
            groups,
            tp_degree,
            drafts: None,
            kernel: KernelDispatch::default(),
        }
    }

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
/// Every group gets the batch's absolute lengths (`step::group_records`),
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
/// power of two and capped at 32.
///
/// Returns 1 (no split) when `num_keys <= 512`, since a single chunk
/// is sufficient and avoids the reduction overhead entirely.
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
/// host cache bound instead: this scalar alone is not a portable grid key.
///
/// The AMD launch's own count is the Mojo `amd_mla_decode_dispatch_scalars`
/// answer over the bucket ceiling the fold launches, which the graph op
/// forwards as its `num_partitions` override, so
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

/// Q heads one MLA head group covers. The port implements the single-group
/// heuristic only, so a per-device count above this has no dispatch path and
/// `mla_num_partitions` asserts it.
pub const MLA_HEAD_GROUP: usize = 64;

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
/// ladder from at `head_dim`: `by_cache_ws = _visible_keys(...) // (512 *
/// depth // 128)` (`max/kernels/src/nn/attention/gpu/nvidia/sm100/dispatch.mojo`).
/// The divisor scales with depth, so a depth-64 group splits every 256 keys.
#[must_use]
pub const fn dense_keys_per_partition(head_dim: usize) -> usize {
    512 * head_dim / 128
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
/// This is the launched count, Layout-E's gates included: a split that is
/// not a cluster candidate runs unsplit unless workspace pays (65,536 keys
/// and a raw grid of at most 2). A windowed group's visible keys are its
/// window; the kernel aligns the window's start down to a 128-key page, so
/// its band is the window plus up to 127 keys.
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
    let cluster = ws_d64_cluster_candidate(sm_count, p);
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

/// Whether the sm100 dispatch launches split `p` as a cluster/DSMEM split-K
/// on a chip with `sm_count` SMs (`_cluster_splitk_candidates` in
/// `dispatch.mojo`).
fn ws_d64_cluster_candidate(sm_count: usize, p: usize) -> bool {
    match sm_count {
        160 => [2, 4, 10].contains(&p),
        _ => p == 2,
    }
}

/// The API whose chips [`ws_d64_decode_partitions`] models.
pub const WS_D64_API: &str = "cuda";

/// The architecture versions and SM counts [`ws_d64_decode_partitions`]
/// models: the GPUs with a GPC layout in the CUDA plugin's `targets.mojo`
/// `_gpc_sm_counts`. On any other GPU the sm100 dispatch has no cluster
/// split-K candidates, which this port does not model.
const WS_D64_VERSIONS: [(u32, u32); 2] = [(10, 0), (10, 3)];
const WS_D64_SM_COUNTS: [usize; 2] = [148, 160];

/// Whether [`ws_d64_decode_partitions`] models a [`WS_D64_API`] device of
/// architecture `version` with `sm_count` SMs.
#[must_use]
pub fn ws_d64_models_chip(version: (u32, u32), sm_count: usize) -> bool {
    WS_D64_VERSIONS.contains(&version) && WS_D64_SM_COUNTS.contains(&sm_count)
}

/// The graph-key encoding of [`ws_d64_decode_partitions`]: the split's rank among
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
/// (`SPLIT_KV_KEYS_PER_PARTITION`).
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

    /// An unread record stages one partition at every length, so its count
    /// never depends on the cache length a step reaches.
    #[test]
    fn unread_records_stage_one_partition() {
        let group = KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 512,
            arity: 1,
            dispatch_metadata: engine_core::DispatchMetadataSchema {
                unread: true,
                ..engine_core::DispatchMetadataSchema::mla()
            },
            attn: KvAttn::mla(64),
            ..Default::default()
        };
        let attention = AttentionGeometry::for_groups(vec![group; 7], 1);
        for batch_size in [1, 8, 32] {
            for len in [1, 600, 4096] {
                let dims = vec![(1, len); attention.groups.len()];
                let records =
                    build_per_group_metadata(&attention, SM_COUNT, batch_size, &dims, None);
                for record in &records {
                    assert_eq!(record[2], 1, "len {len}");
                    assert_eq!(record[0], i64::try_from(batch_size).unwrap());
                }
            }
        }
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

    /// GLM-5.3 NVFP4's MLA latent without the indexer beside it, at TP8.
    fn glm_mla_group() -> AttentionGeometry {
        AttentionGeometry::for_groups(vec![glm_latent_group()], 8)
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

    /// [`bucket_ws`] against the Mojo it ports: the WS-G arm's `by_cache`
    /// divisor, the ceiling's constants, and `_bucket_ws`'s
    /// snap-up-the-ladder code (comments aside).
    #[test]
    fn ws_bucket_pins_the_kernels_auto_split_selection() {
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
    /// the kernel no longer picks: the modeled SM counts are the GPC layouts
    /// the CUDA plugin lists, and each layout's zero-waste cluster sizes are
    /// the cluster candidates this port uses.
    #[test]
    fn d64_capture_sm_window_matches_the_mojo_kernel() {
        let targets = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/mojo/max/_plugin/cuda/targets.mojo"
        ))
        .expect("targets.mojo");
        let int_list = |list: &str| -> Vec<usize> {
            list.split(',')
                .filter_map(|n| n.trim().parse().ok())
                .collect()
        };
        let layouts: Vec<Vec<usize>> = code_of(&targets, "def _gpc_sm_counts(")
            .split("return [")
            .skip(1)
            .map(|rest| int_list(rest.split(']').next().unwrap_or_default()))
            .filter(|layout| !layout.is_empty())
            .collect();
        let sizes = int_list(
            read_sm100_source("attention.mojo")
                .split("comptime FA4_CLUSTER_SPLITK_SIZES: List[Int] = [")
                .nth(1)
                .and_then(|rest| rest.split(']').next())
                .expect("FA4_CLUSTER_SPLITK_SIZES"),
        );
        let modeled: std::collections::BTreeSet<usize> =
            layouts.iter().map(|layout| layout.iter().sum()).collect();
        assert_eq!(modeled, WS_D64_SM_COUNTS.into());
        for layout in &layouts {
            let sm_count: usize = layout.iter().sum();
            for p in 1..=sm_count {
                let zero_waste = sizes.contains(&p)
                    && layout.iter().map(|gpc| gpc / p).sum::<usize>() * p == sm_count;
                assert_eq!(
                    ws_d64_cluster_candidate(sm_count, p),
                    zero_waste,
                    "{sm_count} SMs, split {p}"
                );
            }
        }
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
    fn split_kv_groups(policy: PartitionPolicy) -> [KVCacheConfig; 2] {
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
        [group(39, 8, Some(128)), group(9, 4, None)]
    }

    /// Each group fans out by its own policy: on `Ladder512` the sliding
    /// group's window holds it at one partition where the legacy count is 32,
    /// and the full group snaps down to the ladder (10 where the legacy count
    /// is 16). `Legacy` groups keep `compute_num_partitions`.
    #[test]
    fn partitions_follow_the_groups_policy() {
        use engine_core::KVCacheConfig;

        let np = |kv: &KVCacheConfig, keys: usize| {
            num_partitions_for(kv, 1, SM_COUNT, 1, u32::try_from(keys).unwrap(), 1)
        };
        let [sliding, full] = &split_kv_groups(PartitionPolicy::Ladder512);
        assert_eq!(np(sliding, 32_768), 1);
        assert_eq!(np(full, 6_000), 10);
        let v2 = split_kv_groups(PartitionPolicy::Legacy);
        for kv in &v2 {
            for keys in [1, 513, 6_000, 32_768, 262_144] {
                assert_eq!(
                    np(kv, keys),
                    compute_num_partitions(1, keys, kv.kv_heads_per_device(1), SM_COUNT)
                );
            }
        }
        assert_eq!(np(&v2[0], 32_768), 32);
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

    /// The decode view's record values equal the whole-batch record built
    /// for the decode view's rows alone, and stay 0 when the record does
    /// not split.
    #[test]
    fn decode_view_fields_match_the_view_alone_and_zeros_match_no_split() {
        let attention = glm_mla_group();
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
        let attention = glm_mla_group();
        assert_eq!(attention.groups[0].dispatch_metadata.len(), 6);
        let built =
            build_per_group_metadata(&attention, SM_COUNT, 3, &[(4, 204)], Some((2, 4, 204)));
        for (g, record) in built.iter().enumerate() {
            assert_eq!(record.len(), attention.groups[g].dispatch_metadata.len());
            assert!(!record.spilled(), "a 6-value record must stay inline");
        }
    }
}
