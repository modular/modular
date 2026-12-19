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
//! The KV layer stages the record each attention kernel reads to shape its
//! launch (batch, query and cache-length bounds, and the split-K fan-out).
//! The fan-out comes from the kernels' own dispatch
//! ([`KernelDispatch`]); this module holds no copy of their rules.

use engine_core::{DispatchMetadataField, DispatchMetadataSchema, KVCacheConfig};
use smallvec::SmallVec;

use crate::attn_dispatch::KernelDispatch;

/// The attention geometry of a cache's paged groups, which sizes the split-K
/// dispatch records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionGeometry {
    /// One per paged group, in group order.
    pub groups: Vec<KVCacheConfig>,
    /// The drafts a speculative-decoding export's caches are sized for;
    /// `None` without speculative decoding.
    pub drafts: Option<Drafts>,
    /// The attention kernels' own dispatch of the groups, as their artifact
    /// records describe them.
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
        attn: engine_core::KvAttn::Mla,
        quant: engine_core::KvQuant::Fp4 {
            block: std::num::NonZeroUsize::new(16).expect("nonzero"),
            fp8_tail: 64,
            prefill_convert_top_k: std::num::NonZeroUsize::new(2048),
        },
        ..Default::default()
    }
}

/// [`glm_latent_group`], whose split the test resolver
/// ([`crate::attn_dispatch::ThousandsResolver`]) moves with the cache length.
#[cfg(test)]
pub(crate) fn glm_latent_attention() -> AttentionGeometry {
    let mut attention = AttentionGeometry::for_groups(vec![glm_latent_group()]);
    let desc = crate::attn_dispatch::AttnDispatchDesc::from(
        &engine_core::pipeline_artifact::CacheDispatch {
            kind: "mla".into(),
            ..engine_core::pipeline_artifact::CacheDispatch::default()
        },
    );
    attention.kernel = KernelDispatch::new(vec![Some(desc)]);
    attention
        .kernel
        .set_resolver(std::sync::Arc::new(crate::attn_dispatch::ThousandsResolver))
        .expect("the test resolver resolves MLA");
    attention
}

impl AttentionGeometry {
    /// `groups`' attention geometry.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn for_groups(groups: Vec<KVCacheConfig>) -> Self {
        Self {
            groups,
            drafts: None,
            kernel: KernelDispatch::default(),
        }
    }

    /// Group `g`'s split-K fan-out at one view's `(batch, cache, query)`
    /// shape, as the kernels resolve it. One (a single-CTA launch) for an
    /// empty shape, a group whose kernels read no record, and a cache the
    /// kernels were never asked about: the scheduler simulator's, whose
    /// records no decision reads.
    #[must_use]
    pub fn partitions(
        &self,
        g: usize,
        batch_size: usize,
        max_cache_valid_len: u32,
        q_max_seq_len: u32,
    ) -> usize {
        if self.kernel.stages_no_record(g) {
            return 1;
        }
        self.kernel
            .resolve(
                g,
                batch_size,
                q_max_seq_len as usize,
                max_cache_valid_len as usize,
            )
            // A kind whose kernels pick no split has an empty key.
            .and_then(|resolved| resolved.key.first().copied())
            .map_or(1, |partitions| usize::try_from(partitions).unwrap_or(1))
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
/// Every group gets the batch's absolute lengths (`step::group_records`);
/// the kernels bound a windowed group's count by its window. `decode` is the
/// mixed-step split's decode
/// view `(rows, q_max_seq_len, max_cache_valid_len)`, `None` when the
/// step's record does not split.
pub(crate) fn build_per_group_metadata(
    attention: &AttentionGeometry,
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
                DispatchMetadataField::NumPartitions => i64::try_from(attention.partitions(
                    g,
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
                    i64::try_from(attention.partitions(g, d.0, d.2, d.1))
                        .expect("num_partitions fits in i64")
                }),
            });
        }
        per_group.push(record);
    }
    per_group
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

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The decode view's record values equal the whole-batch record built
    /// for the decode view's rows alone, and stay 0 when the record does
    /// not split.
    #[test]
    fn decode_view_fields_match_the_view_alone_and_zeros_match_no_split() {
        let attention = glm_latent_attention();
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
                rows.len(),
                &[(q_max, valid_max)],
                Some(decode),
            );
            // Values 0-2 keep the whole-batch meaning.
            let whole_batch =
                build_per_group_metadata(&attention, rows.len(), &[(q_max, valid_max)], None);
            assert_eq!(built[0][0], i64::try_from(rows.len()).unwrap());
            assert_eq!(built[0][1], i64::from(q_max));
            assert_eq!(built[0][2], whole_batch[0][2]);
            // Values 3-5 equal values 0-2 of the record built for the
            // decode view's rows alone.
            let (dq_max, dvalid_max) = rows
                [engine_core::mixed_step_split::decode_view_rows(&record, rows.len()).unwrap()]
            .iter()
            .fold((0, 0), |(q, v), &(cq, cc)| (q.max(cq), v.max(cc + cq)));
            let view_alone =
                build_per_group_metadata(&attention, decode.0, &[(dq_max, dvalid_max)], None);
            assert_eq!(built[0][3], view_alone[0][0]);
            assert_eq!(built[0][4], view_alone[0][1]);
            assert_eq!(built[0][5], view_alone[0][2]);
        }
        // A zeros record keeps the decode fields 0.
        let zeros = [0; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE];
        let built = build_per_group_metadata(
            &attention,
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
        let attention = glm_latent_attention();
        assert_eq!(attention.groups[0].dispatch_metadata.len(), 6);
        let built = build_per_group_metadata(&attention, 3, &[(4, 204)], Some((2, 4, 204)));
        for (g, record) in built.iter().enumerate() {
            assert_eq!(record.len(), attention.groups[g].dispatch_metadata.len());
            assert!(!record.spilled(), "a 6-value record must stay inline");
        }
    }
}
