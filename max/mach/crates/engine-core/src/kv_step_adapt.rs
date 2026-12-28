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
//! The unified KV step inputs as the per-GROUP metadata the executors read
//!.
//!
//! [`KvStepInputs`] is keyed by leaf. Executors and the persistent input map
//! think in KV groups (a graph input slot per group), and the spec adapters
//! read `ReadyBatch::kv_inputs`. This module derives that shape from a step
//! with one entry per paged leaf: group `g`'s lookup table is the table of the
//! leaf bound to `g`, never a table shared with another group. The leaf-to-group
//! map is the device bindings' `LeafGraph::Paged { group_index }`.

use std::sync::Arc;

use smallvec::SmallVec;

use crate::{
    kv_manager::{
        BuiltKvSteps, DispatchFields, KvStepInputs, LeafDeviceBinding, LeafGraph, LeafId, LeafLut,
        LeafRows,
    },
    mixed_step_split::{MIXED_STEP_SPLIT_SIZE, MixedStepSplitRecord},
    ready_batch::{KVCacheInputs, KVClassInputs, LookupTable, ReadyBatch},
};

/// The paged leaf of every KV group, indexed by group (`kv_cache_configs`
/// order, draft groups last).
///
/// # Panics
/// When the bindings bind one group twice or leave a gap in the group
/// numbering; a valid artifact's declarations cannot, so this is a bug guard.
#[must_use]
pub fn paged_group_leaves(bindings: &[LeafDeviceBinding]) -> Vec<LeafId> {
    let mut by_group: Vec<Option<LeafId>> = Vec::new();
    for b in bindings {
        if let LeafGraph::Paged { group_index } = b.graph {
            let g = group_index as usize;
            if by_group.len() <= g {
                by_group.resize(g + 1, None);
            }
            assert!(
                by_group[g].replace(b.leaf).is_none(),
                "KV group {g} is bound to two leaves"
            );
        }
    }
    by_group
        .into_iter()
        .enumerate()
        .map(|(g, l)| l.unwrap_or_else(|| panic!("KV group {g} has no paged leaf")))
        .collect()
}

/// The paged leaf bound to KV group `group`, if any.
#[must_use]
pub fn paged_leaf_of_group(bindings: &[LeafDeviceBinding], group: usize) -> Option<LeafId> {
    bindings.iter().find_map(|b| match b.graph {
        LeafGraph::Paged { group_index } if group_index as usize == group => Some(b.leaf),
        _ => None,
    })
}

impl KvStepInputs {
    /// The lookup table of paged leaf `leaf` (`[rows * lut_width]`).
    #[must_use]
    pub fn lut_of(&self, leaf: LeafId) -> Option<&LeafLut> {
        self.luts.iter().find(|l| l.leaf == leaf)
    }

    /// The row-id table of recurrent or scratch leaf `leaf`
    /// (`[layers * rows]`, layer-major).
    #[must_use]
    pub fn rows_of(&self, leaf: LeafId) -> Option<&LeafRows> {
        self.rows.iter().find(|r| r.leaf == leaf)
    }

    /// The in-forward checkpoint rows of recurrent leaf `leaf`
    /// (`[layers * rows * checkpoint_slots]`, layer-major).
    #[must_use]
    pub fn checkpoint_rows_of(&self, leaf: LeafId) -> Option<&LeafRows> {
        self.checkpoint_rows.iter().find(|r| r.leaf == leaf)
    }

    /// Rows [`Self::checkpoint_tokens`] holds offsets for, padding included.
    #[must_use]
    pub fn checkpoint_batch(&self) -> usize {
        self.checkpoint_tokens
            .len()
            .checked_div(self.checkpoint_slots)
            .unwrap_or(0)
    }

    /// The attention dispatch record of paged leaf `leaf`.
    #[must_use]
    pub fn dispatch_of(&self, leaf: LeafId) -> Option<&DispatchFields> {
        self.per_group_dispatch
            .iter()
            .find(|d| d.leaf == leaf)
            .map(|d| &d.fields)
    }

    /// Rows of the step, padding included.
    #[must_use]
    pub fn rows_total(&self) -> usize {
        self.cache_lengths.len()
    }
}

/// The per-group KV metadata of `steps` (one per DP replica, replica order):
/// entry `g` carries group `g`'s own lookup table, the shared cache lengths
/// and bounds, and the dispatch record.
///
/// Every row of every step is kept (padding included), concatenated in
/// replica order, which is the batch's row order under
/// `data_parallel_splits` (a batch that pads its replicas to equal rows pads
/// the steps the same way).
///
/// # Panics
/// When `steps` is empty or a paged leaf has no table in a step.
#[must_use]
pub fn group_inputs(steps: &[Arc<KvStepInputs>], bindings: &[LeafDeviceBinding]) -> KVCacheInputs {
    group_inputs_reusing(steps, bindings, None)
}

/// [`group_inputs`], concatenating the lookup tables into `spare`'s, inputs
/// this grouped before. A caller that regroups every step hands its last
/// ones back, so the tables are not allocated and faulted in again.
///
/// # Panics
/// As [`group_inputs`].
#[must_use]
pub fn group_inputs_reusing(
    steps: &[Arc<KvStepInputs>],
    bindings: &[LeafDeviceBinding],
    spare: Option<KVCacheInputs>,
) -> KVCacheInputs {
    assert!(
        !steps.is_empty(),
        "a unified batch carries a step per replica"
    );
    let leaves = paged_group_leaves(bindings);
    let width = steps[0].lut_width as usize;
    let mut spare = spare.map(|s| s.classes).unwrap_or_default().into_iter();
    let mut cache_lengths: SmallVec<[u32; 16]> = SmallVec::new();
    let mut max_lengths = [0u32; 2];
    for s in steps {
        assert_eq!(
            s.lut_width as usize, width,
            "every replica pool shares one LUT width"
        );
        cache_lengths.extend_from_slice(&s.cache_lengths);
        max_lengths[0] = max_lengths[0].max(s.max_lengths[0]);
        max_lengths[1] = max_lengths[1].max(s.max_lengths[1]);
    }
    let classes = leaves
        .iter()
        .map(|&leaf| {
            let luts: SmallVec<[&LeafLut; 8]> = steps
                .iter()
                .map(|s| {
                    s.lut_of(leaf)
                        .unwrap_or_else(|| panic!("step has no lookup table for leaf {leaf:?}"))
                })
                .collect();
            // Sized up front: a table is megabytes at a long `--max-length`,
            // and growing it replica by replica copies it again on every
            // doubling.
            let mut lookup_table = spare
                .next()
                .map(|spare| spare.lookup_table)
                .unwrap_or_default();
            lookup_table.clear();
            lookup_table.reserve_exact(luts.iter().map(|l| l.rows.len()).sum());
            for lut in luts {
                lookup_table.extend_from_slice(&lut.rows);
            }
            KVClassInputs {
                cache_lengths: cache_lengths.clone(),
                lookup_table,
                max_lengths: SmallVec::from_slice(&max_lengths),
                lut_width: width,
            }
        })
        .collect();
    let per_group_dispatch_metadata = leaves
        .iter()
        .filter_map(|&leaf| steps[0].dispatch_of(leaf).cloned())
        .collect();
    KVCacheInputs {
        classes,
        per_group_dispatch_metadata,
    }
}

/// [`group_inputs`] with group `g`'s lookup table from `table(g, leaf, luts)`,
/// `luts` holding `leaf`'s table in every step in replica order. It must
/// return their concatenation; a caller that kept an earlier step's tables
/// can rewrite only what changed instead of copying them whole.
///
/// # Panics
/// As [`group_inputs`].
#[must_use]
pub fn group_inputs_with(
    steps: &[Arc<KvStepInputs>],
    bindings: &[LeafDeviceBinding],
    mut table: impl FnMut(usize, LeafId, &[&LeafLut]) -> LookupTable,
) -> KVCacheInputs {
    assert!(
        !steps.is_empty(),
        "a unified batch carries a step per replica"
    );
    let leaves = paged_group_leaves(bindings);
    let width = steps[0].lut_width as usize;
    let mut cache_lengths: SmallVec<[u32; 16]> = SmallVec::new();
    let mut max_lengths = [0u32; 2];
    for s in steps {
        assert_eq!(
            s.lut_width as usize, width,
            "every replica pool shares one LUT width"
        );
        cache_lengths.extend_from_slice(&s.cache_lengths);
        max_lengths[0] = max_lengths[0].max(s.max_lengths[0]);
        max_lengths[1] = max_lengths[1].max(s.max_lengths[1]);
    }
    let classes = leaves
        .iter()
        .enumerate()
        .map(|(g, &leaf)| {
            let luts: SmallVec<[&LeafLut; 8]> = steps
                .iter()
                .map(|s| {
                    s.lut_of(leaf)
                        .unwrap_or_else(|| panic!("step has no lookup table for leaf {leaf:?}"))
                })
                .collect();
            KVClassInputs {
                cache_lengths: cache_lengths.clone(),
                lookup_table: table(g, leaf, &luts),
                max_lengths: SmallVec::from_slice(&max_lengths),
                lut_width: width,
            }
        })
        .collect();
    let per_group_dispatch_metadata = leaves
        .iter()
        .filter_map(|&leaf| steps[0].dispatch_of(leaf).cloned())
        .collect();
    KVCacheInputs {
        classes,
        per_group_dispatch_metadata,
    }
}

impl ReadyBatch {
    /// Attach the unified step inputs (one per DP replica, replica order) and
    /// derive [`Self::kv_inputs`] from them as per-group metadata. The row tables
    /// and ops come from [`Self::kv_steps`].
    pub fn attach_kv_steps(
        &mut self,
        steps: impl IntoIterator<Item = KvStepInputs>,
        bindings: &[LeafDeviceBinding],
    ) {
        self.kv_steps = steps.into_iter().map(Arc::new).collect();
        self.kv_inputs = group_inputs(&self.kv_steps, bindings);
    }

    /// Attach steps a manager built together with their per-group view
    /// (`UnifiedKvCache::build_steps`):
    /// the same fields [`Self::attach_kv_steps`] sets.
    pub fn attach_built_kv_steps(&mut self, built: BuiltKvSteps) {
        self.kv_steps = built.steps;
        self.kv_inputs = built.inputs;
    }

    /// The unified step of DP `replica`, when this batch carries one.
    #[must_use]
    pub fn kv_step(&self, replica: usize) -> Option<&KvStepInputs> {
        self.kv_steps.get(replica).map(AsRef::as_ref)
    }

    /// The split record of DP `replica`'s step; zeros when this batch
    /// carries no step for it.
    #[must_use]
    pub fn mixed_step_split_record(&self, replica: usize) -> MixedStepSplitRecord {
        self.kv_step(replica)
            .map_or([0; MIXED_STEP_SPLIT_SIZE], |s| s.mixed_step_split)
    }

    /// The record of the one step a single-replica bind reads; zeros when
    /// the batch carries no step.
    #[must_use]
    pub fn sole_step_mixed_step_split_record(&self) -> MixedStepSplitRecord {
        debug_assert!(
            self.kv_steps.len() <= 1,
            "a single-replica bind reads replica 0's record"
        );
        self.mixed_step_split_record(0)
    }

    /// Whether the batch's KV inputs came from the unified manager.
    #[must_use]
    pub fn is_unified_kv(&self) -> bool {
        !self.kv_steps.is_empty()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

    use smallvec::smallvec;

    use super::*;
    use crate::{
        dtype::Dtype,
        kv_manager::{DispatchRecord, LeafDeclKind, LeafRole},
    };

    fn binding(leaf: u16, graph: LeafGraph) -> LeafDeviceBinding {
        LeafDeviceBinding {
            leaf: LeafId(leaf),
            name: format!("leaf{leaf}"),
            kind: LeafDeclKind::Full,
            role: LeafRole::Target,
            graph,
            dtype: Dtype::Uint8,
            shape: vec![1],
            page_stride: -1,
            null_id: 0,
            blocks: 1,
            page_bytes: 1,
            arena_offset: 0,
        }
    }

    /// Two paged groups (leaves 0 and 2) around a recurrent leaf 1.
    fn bindings() -> Vec<LeafDeviceBinding> {
        vec![
            binding(0, LeafGraph::Paged { group_index: 0 }),
            binding(1, LeafGraph::Rows { layers: 3 }),
            binding(2, LeafGraph::Paged { group_index: 1 }),
        ]
    }

    fn step(rows: usize, real: usize, width: u32, seed: u32) -> KvStepInputs {
        let w = width as usize;
        KvStepInputs {
            cache_lengths: (0..rows)
                .map(|i| if i < real { 10 + i as u32 } else { 0 })
                .collect(),
            max_lengths: [1, 12],
            mixed_step_split: [0; crate::mixed_step_split::MIXED_STEP_SPLIT_SIZE],
            lut_width: width,
            luts: smallvec![
                LeafLut {
                    leaf: LeafId(0),
                    rows: (0..rows * w).map(|i| seed + i as u32).collect(),
                },
                LeafLut {
                    leaf: LeafId(2),
                    rows: (0..rows * w).map(|i| seed + 1000 + i as u32).collect(),
                },
            ],
            rows: smallvec![LeafRows {
                leaf: LeafId(1),
                layers: 3,
                rows: vec![0; 3 * rows],
            }],
            sparse: None,
            checkpoint_slots: 0,
            checkpoint_tokens: smallvec![],
            checkpoint_rows: smallvec![],
            per_group_dispatch: smallvec![
                DispatchRecord {
                    leaf: LeafId(2),
                    fields: smallvec![rows as i64, 1, 2, 12],
                },
                DispatchRecord {
                    leaf: LeafId(0),
                    fields: smallvec![rows as i64, 1, 4, 12],
                },
            ],
            per_group_draft_dispatch: smallvec![],
            real_rows: real,
        }
    }

    #[test]
    fn groups_map_to_their_paged_leaves_in_group_order() {
        let b = bindings();
        assert_eq!(paged_group_leaves(&b), vec![LeafId(0), LeafId(2)]);
        assert_eq!(paged_leaf_of_group(&b, 1), Some(LeafId(2)));
        assert_eq!(paged_leaf_of_group(&b, 2), None);
    }

    #[test]
    fn each_group_keeps_its_own_lookup_table_and_dispatch_record() {
        let b = bindings();
        let kv = group_inputs(&[Arc::new(step(2, 2, 3, 0))], &b);
        assert_eq!(kv.classes.len(), 2, "one entry per paged leaf, no classes");
        assert_eq!(kv.classes[0].lookup_table.as_slice(), &[0, 1, 2, 3, 4, 5]);
        assert_eq!(
            kv.classes[1].lookup_table.as_slice(),
            &[1000, 1001, 1002, 1003, 1004, 1005]
        );
        assert_ne!(kv.classes[0].lookup_table, kv.classes[1].lookup_table);
        assert_eq!(kv.classes[0].cache_lengths.as_slice(), &[10, 11]);
        assert_eq!(kv.classes[1].cache_lengths, kv.classes[0].cache_lengths);
        assert_eq!(kv.classes[0].lut_width, 3);
        assert_eq!(kv.classes[1].max_lengths.as_slice(), &[1, 12]);
        // The records are matched to groups by leaf, not by list position.
        assert_eq!(kv.per_group_dispatch_metadata[0].as_slice(), &[2, 1, 4, 12]);
        assert_eq!(kv.per_group_dispatch_metadata[1].as_slice(), &[2, 1, 2, 12]);
    }

    #[test]
    fn padded_rows_stay_inert_in_the_derived_view() {
        let b = bindings();
        let mut s = step(3, 2, 2, 7);
        // The manager pads with the null page: an all-zero LUT row.
        for lut in &mut s.luts {
            let n = lut.rows.len();
            lut.rows[n - 2..].fill(0);
        }
        let kv = group_inputs(&[Arc::new(s)], &b);
        for class in &kv.classes {
            assert_eq!(class.cache_lengths.as_slice(), &[10, 11, 0]);
            assert_eq!(&class.lookup_table[4..], &[0, 0]);
        }
    }

    #[test]
    fn replicas_concatenate_in_row_order() {
        let b = bindings();
        let kv = group_inputs(
            &[Arc::new(step(1, 1, 2, 0)), Arc::new(step(2, 2, 2, 100))],
            &b,
        );
        assert_eq!(kv.classes[0].cache_lengths.as_slice(), &[10, 10, 11]);
        assert_eq!(
            kv.classes[0].lookup_table.as_slice(),
            &[0, 1, 100, 101, 102, 103]
        );
    }

    #[test]
    fn attach_derives_the_view_and_keeps_the_leaf_keyed_step() {
        let b = bindings();
        let mut batch = ReadyBatch::default();
        assert!(!batch.is_unified_kv());
        batch.attach_kv_steps([step(2, 2, 3, 0)], &b);
        assert!(batch.is_unified_kv());
        assert_eq!(batch.kv_inputs.classes.len(), 2);
        let s = batch.kv_step(0).expect("step");
        assert_eq!(s.rows_of(LeafId(1)).expect("rows").layers, 3);
        assert!(batch.kv_step(1).is_none());
    }

    /// A batch clone shares its tables; writing through one copies it, so
    /// the other holder, such as the manager keeping the table to write the
    /// next step over, never sees the write.
    #[test]
    fn a_write_through_a_shared_table_copies_it() {
        let kv = group_inputs(&[Arc::new(step(2, 2, 3, 0))], &bindings());
        let mut kept = kv.classes[0].lookup_table.clone();
        assert!(kept.unshared_mut().is_none(), "the view still holds it");
        let mut copy = kv.clone();
        copy.classes[0].lookup_table[0] = 99;
        assert_eq!(kv.classes[0].lookup_table[..2], [0, 1]);
        assert_eq!(copy.classes[0].lookup_table[..2], [99, 1]);
        drop(kv);
        assert!(kept.unshared_mut().is_some(), "every other holder dropped");
    }

    #[test]
    #[should_panic(expected = "no lookup table")]
    fn a_step_missing_a_paged_leaf_is_a_bug() {
        let b = bindings();
        let mut s = step(1, 1, 2, 0);
        s.luts.pop();
        let _ = group_inputs(&[Arc::new(s)], &b);
    }
}
