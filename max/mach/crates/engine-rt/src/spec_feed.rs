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
//! What a speculative step's device feed needs that does not depend on who
//! launches it: the row map that pairs the step in flight's rows with the
//! next step's, the helper graph's name and arity for a served geometry, and
//! the check that a loaded helper is the one that geometry needs.
//!
//! The registry's adapters feed through `spec_realize_inplace`; the overlap
//! chain ([`crate::step_chain`]) through a speculative artifact's packed feed,
//! or a sampled decoder's token feed ([`FeedLayout::Tokens`]), each stored
//! as the artifact's `overlap_feed`.

use std::ffi::CString;

use engine_core::{CompiledModelHandle, ModelHandle, RuntimeBridge};

pub use crate::overlap_executor::SPEC_FEED_FIXED_INPUTS;
use crate::overlap_executor::{
    SpecFeedGeometry, legacy_spec_feed_submodel_name,
    spec_realize_inplace_dp_i32drafts_submodel_name, spec_realize_inplace_dp_submodel_name,
    spec_realize_inplace_positions_submodel_name, spec_realize_inplace_submodel_name,
};

/// The inputs of `spec_realize_inplace` that read the previous step: its
/// accepted counts, next tokens and next drafts, and the row remap. The rest
/// are destinations the feed writes.
pub const SPEC_FEED_PREV_INPUTS: usize = 4;

/// The `spec_realize_inplace` input the scores scatter writes: after the
/// token and draft destinations, before the cache lengths.
pub const SPEC_FEED_SCORES_DESTINATION: usize = 2;

/// Build the previous→current row map for the overlap feed's scatters:
/// `map[i]` is the current-batch row index that is the SAME REQUEST as
/// previous-batch row `i`, or the OOB sentinel `curr_ids.len()` (skipped by
/// `scatter_nd_skip_oob_indices`) when that request is no longer in the current
/// batch (departed / reordered).
///
/// The sentinel is `curr_ids.len()` — i.e. `>= dim` — NOT `-1`. The MAX scatter
/// kernel's SKIP strategy only skips indices outside `[-dim, dim)`, and
/// normalizes any value in `[-dim, 0)` as a Python-style negative index. So `-1`
/// is NOT skipped — it writes into row `dim-1` (the LAST row), corrupting it
/// (the first-decode / single-row divergence, root-caused
/// 2026-06-17 against gather_scatter.mojo:856-864). A sentinel `>= dim` is the
/// only value the kernel actually skips.
///
/// The match key MUST be the request identity (`RequestId`), NOT the request-pool
/// slot: slots are released and reissued LIFO, so a departed request's slot is
/// immediately reused by a freshly-admitted request. Keying on the slot then
/// matches the stale `prev` row (old request) to the new request that inherited
/// the slot. Request IDs are unique for the lifetime of a request, so they never
/// alias. Batch sizes are small, so the linear scan is cheaper than a map.
// Row indices/counts cast to i64 for the MAX C ABI's int64 row map; batch sizes
// are small, so the wrap is intentional.
#[allow(clippy::cast_possible_wrap)]
#[must_use]
pub fn derive_prev_to_curr_map<T: PartialEq>(prev_ids: &[T], curr_ids: &[T]) -> Vec<i64> {
    let oob = curr_ids.len() as i64;
    prev_ids
        .iter()
        .map(|pid| {
            curr_ids
                .iter()
                .position(|cid| cid == pid)
                .map_or(oob, |j| j as i64)
        })
        .collect()
}

/// The replica row bounds a data-parallel feed slices each device's
/// cache-length bump by: the batch's `data_parallel_splits` as the int64 the
/// helper declares. The row map stays global, since the previous step's
/// outputs and this step's token and draft inputs hold every replica's rows
/// in batch order, and a batch orders its rows by replica; the bounds are
/// what route each row's bump to its own replica's devices.
///
/// One replica's batch records no splits (the scheduler stamps them only
/// above one replica), so its bounds are the whole batch.
///
/// `None` unless `splits` holds `replicas + 1` non-decreasing bounds from 0
/// to `rows`: any other split would bump a replica's lengths with another
/// replica's rows.
#[must_use]
pub fn replica_bounds(splits: &[usize], replicas: usize, rows: usize) -> Option<Vec<i64>> {
    if replicas == 1 && splits.is_empty() {
        return Some(vec![0, i64::try_from(rows).ok()?]);
    }
    let well_formed = splits.len() == replicas + 1
        && splits.first() == Some(&0)
        && splits.last() == Some(&rows)
        && splits.windows(2).all(|pair| pair[0] <= pair[1]);
    if !well_formed {
        return None;
    }
    splits
        .iter()
        .map(|&bound| i64::try_from(bound).ok())
        .collect()
}

/// The `spec_realize_inplace` helper a served geometry needs: its submodel
/// name, the input count its graph declares, and how to rebuild it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecFeed {
    pub submodel: String,
    pub expected_inputs: usize,
    pub rebuild: String,
    /// The replica count whose row bounds the helper takes after the row
    /// map, `None` for the tensor-parallel build.
    pub replica_bounds: Option<usize>,
    /// The packed build, which takes each previous row's token offset after
    /// the row map ([`Self::artifact`]).
    pub token_offsets: bool,
    /// Whether the helper feeds drafts: a destination after the tokens, and
    /// the previous step's drafts after its tokens. A sampled decoder's
    /// token feed writes tokens alone ([`Self::artifact_plain`]).
    pub drafts: bool,
    /// The per-row verify build: its scatter lands the previous step's
    /// draft scores beside its drafts — one more destination right after
    /// the drafts one, one more previous-step input right after the
    /// previous drafts ([`Self::with_draft_scores`]).
    pub draft_scores: bool,
}

/// Why a helper graph is not the one a geometry needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeedRefusal {
    /// The helper predates the feed that trims the previous step's drafts,
    /// which a boot that verifies fewer drafts than it proposes needs.
    Predates { legacy: String },
    /// No submodel of the right name, or one with the wrong input count: the
    /// helper was built for another geometry.
    Geometry { declared: Option<usize> },
}

/// The registry's geometry ([`crate::overlap_executor::spec_feed_geometry`]),
/// which also covers the data-parallel and fused MTP builds.
impl From<SpecFeedGeometry> for SpecFeed {
    fn from(geometry: SpecFeedGeometry) -> Self {
        Self {
            submodel: geometry.submodel,
            expected_inputs: geometry.expected,
            rebuild: geometry.rebuild,
            replica_bounds: geometry.replica_bounds,
            token_offsets: false,
            drafts: true,
            draft_scores: false,
        }
    }
}

impl SpecFeed {
    /// The tensor-parallel build over `n_devices` shards and `kv_groups`
    /// cache-length groups.
    #[must_use]
    pub fn tp(n_devices: usize, kv_groups: usize) -> Self {
        Self {
            submodel: spec_realize_inplace_submodel_name(n_devices, kv_groups),
            expected_inputs: SPEC_FEED_FIXED_INPUTS + kv_groups * n_devices,
            rebuild: format!("gen_overlap_helpers --tp {n_devices} --kv-groups {kv_groups}"),
            replica_bounds: None,
            token_offsets: false,
            drafts: true,
            draft_scores: false,
        }
    }

    /// [`Self::tp`] for a decoder that takes 3-axis (M-RoPE) positions: the
    /// host computes them from the same lengths a step behind as the cache
    /// lengths, so the helper advances them too, a destination after the
    /// cache lengths.
    #[must_use]
    pub fn tp_with_positions(n_devices: usize, kv_groups: usize) -> Self {
        Self {
            submodel: spec_realize_inplace_positions_submodel_name(n_devices, kv_groups),
            expected_inputs: SPEC_FEED_FIXED_INPUTS + kv_groups * n_devices + 1,
            rebuild: format!(
                "gen_overlap_helpers --tp {n_devices} --kv-groups {kv_groups} --positions"
            ),
            replica_bounds: None,
            token_offsets: false,
            drafts: true,
            draft_scores: false,
        }
    }

    /// The data-parallel build over `n_devices` devices split into
    /// `replicas` attention replicas, `kv_groups` cache-length groups: the
    /// tensor-parallel build's destinations, each bumped with its own
    /// replica's rows, and the replica row bounds after the row map.
    /// `int32_drafts` names the build whose draft source is int32, as a
    /// decoder that emits its next drafts at int32 needs.
    #[must_use]
    pub fn dp(n_devices: usize, replicas: usize, kv_groups: usize, int32_drafts: bool) -> Self {
        let (submodel, dtype_flag) = if int32_drafts {
            (
                spec_realize_inplace_dp_i32drafts_submodel_name(replicas, kv_groups),
                " --next-draft-dtype int32",
            )
        } else {
            (
                spec_realize_inplace_dp_submodel_name(replicas, kv_groups),
                "",
            )
        };
        Self {
            submodel,
            expected_inputs: SPEC_FEED_FIXED_INPUTS + kv_groups * n_devices + 1,
            rebuild: format!(
                "gen_overlap_helpers --dp {replicas} --tp {n_devices} --kv-groups \
                 {kv_groups}{dtype_flag}"
            ),
            replica_bounds: Some(replicas),
            token_offsets: false,
            drafts: true,
            draft_scores: false,
        }
    }

    /// An artifact's overlap feed (`overlap_feed`) for a fused
    /// speculative graph: it writes `destinations` staged inputs (tokens,
    /// drafts, a cache-length buffer per attention cache per device, then any
    /// 3-axis positions), reads the previous step's accepted counts, tokens
    /// and drafts, the row map and each previous row's token offset, and
    /// always takes the replica row bounds, at one replica too. `per_row`
    /// arms the `_scores` scatter's two inputs — the scores destination and
    /// the previous step's draft scores — the build a `per_row_verify`
    /// export's feed is, so the count the gate checks carries the pair.
    #[must_use]
    pub fn artifact(destinations: usize, replicas: usize, per_row: bool) -> Self {
        Self {
            submodel: "overlap_feed".into(),
            expected_inputs: destinations + SPEC_FEED_PREV_INPUTS + 2,
            rebuild: "re-export the artifact with the current `max export`".into(),
            replica_bounds: Some(replicas),
            token_offsets: true,
            drafts: true,
            draft_scores: false,
        }
        .with_draft_scores(per_row)
    }

    /// A sampled decoder's overlap feed (`overlap_feed`), the token feed
    /// ([`FeedLayout::Tokens`]): it writes the staged token input from the
    /// previous step's tokens and their token offsets, and nothing else, as
    /// the host counts the tokens a sampled step has in flight.
    #[must_use]
    pub fn artifact_plain() -> Self {
        Self {
            submodel: "overlap_feed".into(),
            expected_inputs: 3,
            rebuild: "re-export the artifact with the current `max export`".into(),
            replica_bounds: None,
            token_offsets: true,
            drafts: false,
            draft_scores: false,
        }
    }

    /// The feed, once checked as the per-row verify build: the `_scores`
    /// scatter, which lands the previous step's draft scores beside its
    /// drafts — one more destination right after the drafts one, one more
    /// previous-step input right after the previous drafts — mirroring the
    /// Python build (`overlap_helpers.py`
    /// `_build_spec_realize_inplace_dp`'s `_feed_flat` wiring). The
    /// scatter is the DP-sliced build's for every artifact geometry, TP8
    /// at one replica included: the destinations keep their order and the
    /// row map stays global, so nothing branches by geometry.
    #[must_use]
    pub fn with_draft_scores(self, per_row: bool) -> Self {
        Self {
            expected_inputs: self.expected_inputs + 2 * usize::from(per_row),
            draft_scores: per_row,
            ..self
        }
    }

    /// How many staged inputs the helper writes: every input it declares
    /// but the previous step's outputs and draft scores, the row map, any
    /// token offsets and the replica bounds.
    #[must_use]
    pub fn destinations(&self) -> usize {
        (self.expected_inputs).saturating_sub(
            self.prev_inputs()
                + usize::from(self.token_offsets)
                + usize::from(self.replica_bounds.is_some()),
        )
    }

    /// The previous-step inputs the feed reads past its destinations: the
    /// four — the previous step's accepted counts, next tokens and next
    /// drafts, and the row map — plus, for the `_scores` build, the previous
    /// step's draft scores, which read right after its drafts; the token
    /// feed's one, the previous step's tokens. The token offsets and the
    /// replica bounds follow them.
    #[must_use]
    pub fn prev_inputs(&self) -> usize {
        if !self.drafts {
            return 1;
        }
        SPEC_FEED_PREV_INPUTS + usize::from(self.draft_scores)
    }

    /// The destination slot the `_scores` scatter writes: right after the
    /// token and draft destinations, before the cache lengths — the
    /// Python build's float32 `[curr_batch_times_k]` buffer at
    /// `graph.inputs[2]`, the drafts' rows viewed flat.
    #[must_use]
    pub fn scores_destination(&self) -> usize {
        SPEC_FEED_SCORES_DESTINATION
    }

    /// The input slot the `_scores` scatter reads the previous step's
    /// draft scores from: right after its next drafts, before the row map
    /// — the Python build's `graph.inputs[n_dest + 3]`.
    #[must_use]
    pub fn prev_scores_input(&self) -> usize {
        self.destinations() + 3
    }

    /// Whether the helper `count_of` reads is this geometry's. `count_of`
    /// answers a submodel's declared input count, `None` when it has none by
    /// that name. A helper built before the `_narrow` ABI is accepted unless
    /// `narrows`, when the boot verifies fewer drafts than the previous step
    /// proposed and the legacy build would feed it the wrong width.
    ///
    /// # Errors
    /// The refusal that names why.
    pub fn check(
        &self,
        count_of: impl Fn(&str) -> Option<usize>,
        narrows: bool,
    ) -> Result<(), FeedRefusal> {
        let mut declared = count_of(&self.submodel);
        if declared.is_none()
            && let Some(legacy) = legacy_spec_feed_submodel_name(&self.submodel)
            && let Some(count) = count_of(legacy)
        {
            if narrows {
                return Err(FeedRefusal::Predates {
                    legacy: legacy.to_owned(),
                });
            }
            declared = Some(count);
        }
        match declared {
            Some(declared) if declared == self.expected_inputs => Ok(()),
            _ => Err(FeedRefusal::Geometry { declared }),
        }
    }

    /// The submodel name that served this geometry's helper, whichever ABI
    /// build declares it.
    #[must_use]
    pub fn describe(&self, refusal: &FeedRefusal) -> String {
        match refusal {
            FeedRefusal::Predates { legacy } => format!(
                "the helper ({legacy}) predates the feed that trims the previous step's \
                 drafts; rebuild it with {}",
                self.rebuild
            ),
            FeedRefusal::Geometry { declared } => format!(
                "the helper declares {declared:?} inputs under {}, not the {} this \
                 geometry feeds; rebuild it with {}",
                self.submodel, self.expected_inputs, self.rebuild
            ),
        }
    }
}

/// The input count the compiled helper `compiled` declares for `submodel`, or
/// `None` when it holds none by that name (or there is no helper).
#[must_use]
pub fn spec_realize_named_input_count(
    compiled: Option<&CompiledModelHandle>,
    submodel: &str,
) -> Option<usize> {
    let compiled = compiled?;
    let name = CString::new(submodel).ok()?;
    let mut num_inputs: usize = 0;
    let mut size_bytes: u64 = 0;
    // The size out-param is deliberately asked for out of range: this
    // graph's inputs are all symbolically shaped, and asking for the byte
    // size of one asserts inside `TensorShape::getNumElements` on the
    // unknown dimension. Only the count is wanted here.
    // SAFETY: `compiled.as_ptr()` is a live `M_AsyncCompiledModel` and
    // `name` outlives the call; the shim only reads input specs and writes
    // the two out-params on success.
    let ok = unsafe {
        max_sys_internal::m_ext_model_named_spec_input_info(
            compiled.as_ptr(),
            name.as_ptr(),
            usize::MAX,
            &raw mut num_inputs,
            &raw mut size_bytes,
        )
    };
    (ok != 0).then_some(num_inputs)
}

/// What a loaded overlap feed takes, after the destinations it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedLayout {
    /// A speculative artifact's packed feed ([`SpecFeed::artifact`]): the
    /// previous step's accepted counts, tokens and drafts, its draft scores
    /// when the build feeds them, the row map, the token offsets, and
    /// `replicas`' row bounds on the host.
    Packed { replicas: usize, draft_scores: bool },
    /// The token feed (`realize_future_tokens_inplace`) a sampled decoder's
    /// artifact and the registry share: the previous step's sampled tokens
    /// and their offsets, written into the staged token input and nothing
    /// else. The host stages each row's cache length counting its token in
    /// flight.
    Tokens,
}

impl From<&SpecFeed> for FeedLayout {
    fn from(feed: &SpecFeed) -> Self {
        if !feed.drafts {
            return Self::Tokens;
        }
        Self::Packed {
            replicas: feed.replica_bounds.unwrap_or(1),
            draft_scores: feed.draft_scores,
        }
    }
}

/// A loaded overlap feed: the graph handle, the compiled graph it is
/// initialized from, which must outlive it, and what it takes.
pub struct FeedModel {
    model: ModelHandle,
    compiled: CompiledModelHandle,
    layout: FeedLayout,
}

impl FeedModel {
    /// Loads the feed MEF at `path`, which takes `layout`.
    pub fn load(rt: &mut dyn RuntimeBridge, path: &str, layout: FeedLayout) -> Self {
        Self::try_load(rt, path, layout).unwrap_or_else(|why| panic!("overlap: {why}"))
    }

    /// [`Self::load`], returning a feed that does not load as an error.
    pub fn try_load(
        rt: &mut dyn RuntimeBridge,
        path: &str,
        layout: FeedLayout,
    ) -> Result<Self, String> {
        let compiled = rt.try_load_mef(path)?;
        Self::from_compiled(rt, compiled, layout)
    }

    /// The feed initialized from `compiled`, a graph already checked as the
    /// build that takes `layout`.
    ///
    /// # Errors
    /// A graph that does not initialize.
    pub fn from_compiled(
        rt: &mut dyn RuntimeBridge,
        compiled: CompiledModelHandle,
        layout: FeedLayout,
    ) -> Result<Self, String> {
        Ok(Self {
            model: rt.try_init_mef(&compiled)?,
            compiled,
            layout,
        })
    }

    /// The feed, once checked as the build that takes `layout`.
    #[must_use]
    pub fn with_layout(self, layout: FeedLayout) -> Self {
        Self { layout, ..self }
    }

    /// What the feed takes.
    #[must_use]
    pub fn layout(&self) -> FeedLayout {
        self.layout
    }

    /// The graph the feed launches.
    #[must_use]
    pub fn model(&self) -> &ModelHandle {
        &self.model
    }

    /// The input count this feed declares for `submodel`, `None` when it
    /// holds none by that name.
    #[must_use]
    pub fn named_input_count(&self, submodel: &str) -> Option<usize> {
        spec_realize_named_input_count(Some(&self.compiled), submodel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A departed request maps to the OOB sentinel `curr.len()`, which the
    /// scatter skips; `-1` would write into the last row.
    #[test]
    fn departed_rows_map_to_the_skipped_sentinel() {
        assert_eq!(derive_prev_to_curr_map(&[7, 8, 9], &[9, 7]), [1, 2, 0]);
        assert_eq!(
            derive_prev_to_curr_map::<u8>(&[], &[1, 2]),
            Vec::<i64>::new()
        );
        assert_eq!(derive_prev_to_curr_map(&[1, 2], &[] as &[u8; 0]), [0, 0]);
    }

    /// Geometry enters the input list only as a product, so the name is what
    /// rejects a helper built for another split of the same arity.
    #[test]
    fn tp_feed_expects_fixed_inputs_plus_a_destination_per_group_and_device() {
        let feed = SpecFeed::tp(2, 3);
        assert_eq!(feed.submodel, "spec_realize_inplace_tp2_kv3_narrow");
        assert_eq!(feed.expected_inputs, SPEC_FEED_FIXED_INPUTS + 6);
        assert_eq!(feed.rebuild, "gen_overlap_helpers --tp 2 --kv-groups 3");
    }

    /// The positions build takes one destination more, under its own name,
    /// so a helper that does not advance positions never feeds such a decoder.
    #[test]
    fn the_positions_feed_takes_one_destination_more_under_its_own_name() {
        let plain = SpecFeed::tp(2, 1);
        let feed = SpecFeed::tp_with_positions(2, 1);
        assert_eq!(
            feed.submodel,
            "spec_realize_inplace_tp2_kv1_positions_narrow"
        );
        assert_eq!(feed.expected_inputs, plain.expected_inputs + 1);
        assert!(feed.rebuild.ends_with("--positions"), "{}", feed.rebuild);
        let only_plain = |name: &str| (name == plain.submodel).then_some(plain.expected_inputs);
        assert_eq!(
            feed.check(only_plain, false),
            Err(FeedRefusal::Geometry { declared: None })
        );
    }

    /// The DP build keeps the TP build's destinations and takes the replica
    /// bounds after the row map, so it declares one input more at the same
    /// device count; only the name tells the replica split apart.
    #[test]
    fn dp_feed_takes_the_replica_bounds_after_the_tp_destinations() {
        let tp = SpecFeed::tp(8, 2);
        let dp = SpecFeed::dp(8, 2, 2, false);
        assert_eq!(dp.submodel, "spec_realize_inplace_dp2_kv2_narrow");
        assert_eq!(dp.expected_inputs, tp.expected_inputs + 1);
        assert_eq!(dp.destinations(), tp.destinations());
        assert_eq!(tp.destinations(), 2 + 2 * 8);
        assert_eq!((tp.replica_bounds, dp.replica_bounds), (None, Some(2)));
        assert_eq!(
            dp.rebuild,
            "gen_overlap_helpers --dp 2 --tp 8 --kv-groups 2"
        );
        assert_ne!(dp.submodel, SpecFeed::dp(8, 4, 2, false).submodel);
    }

    /// A decoder that emits int32 drafts needs the build that widens them,
    /// which declares the same inputs, so its name is what refuses the other.
    #[test]
    fn dp_feed_for_int32_drafts_spells_the_dtype_into_its_name() {
        let feed = SpecFeed::dp(8, 4, 6, true);
        assert_eq!(
            feed.submodel,
            "spec_realize_inplace_dp4_kv6_i32drafts_narrow"
        );
        assert_eq!(
            feed.expected_inputs,
            SpecFeed::dp(8, 4, 6, false).expected_inputs
        );
        assert!(
            feed.rebuild.ends_with("--next-draft-dtype int32"),
            "{}",
            feed.rebuild
        );
        let int64 = SpecFeed::dp(8, 4, 6, false);
        let declares_int64 = |name: &str| (name == int64.submodel).then_some(int64.expected_inputs);
        assert_eq!(
            feed.check(declares_int64, false),
            Err(FeedRefusal::Geometry { declared: None })
        );
    }

    /// The bounds go to the helper as given, one per replica edge; a split
    /// for another replica count or batch would bump one replica's lengths
    /// with another's rows, so it is refused.
    #[test]
    fn replica_bounds_cover_the_batch_once_per_replica() {
        assert_eq!(replica_bounds(&[0, 3, 5], 2, 5), Some(vec![0, 3, 5]));
        assert_eq!(
            replica_bounds(&[0, 0, 2, 2, 4], 4, 4),
            Some(vec![0, 0, 2, 2, 4]),
            "an empty replica is a repeated bound"
        );
        assert_eq!(replica_bounds(&[], 2, 5), None, "no split recorded");
        assert_eq!(
            replica_bounds(&[], 1, 5),
            Some(vec![0, 5]),
            "one replica records no split"
        );
        assert_eq!(replica_bounds(&[0, 5], 2, 5), None, "another replica count");
        assert_eq!(replica_bounds(&[0, 3, 4], 2, 5), None, "short of the batch");
        assert_eq!(replica_bounds(&[1, 3, 5], 2, 5), None, "not from row 0");
        assert_eq!(replica_bounds(&[0, 4, 3, 5], 3, 5), None, "decreasing");
    }

    #[test]
    fn a_matching_helper_passes_and_a_wrong_count_is_refused() {
        let feed = SpecFeed::tp(1, 2);
        let ok = |name: &str| (name == feed.submodel).then_some(feed.expected_inputs);
        assert_eq!(feed.check(ok, false), Ok(()));
        let short = |name: &str| (name == feed.submodel).then_some(feed.expected_inputs - 1);
        assert_eq!(
            feed.check(short, false),
            Err(FeedRefusal::Geometry {
                declared: Some(feed.expected_inputs - 1)
            })
        );
        assert_eq!(
            feed.check(|_| None, false),
            Err(FeedRefusal::Geometry { declared: None })
        );
    }

    /// The packed feed takes the destinations, the previous step's four
    /// inputs, the token offsets and the replica bounds; a sampled decoder's
    /// token feed writes the token input from the previous tokens at their
    /// offsets.
    #[test]
    fn the_packed_feed_takes_offsets_and_bounds_and_a_plain_feed_tokens_only() {
        let spec = SpecFeed::artifact(6, 2, false);
        assert_eq!(spec.submodel, "overlap_feed");
        assert_eq!(spec.expected_inputs, 6 + 4 + 1 + 1);
        assert_eq!(spec.destinations(), 6);
        assert_eq!(spec.replica_bounds, Some(2));
        assert!(spec.token_offsets && spec.drafts);
        assert_eq!(
            FeedLayout::from(&spec),
            FeedLayout::Packed {
                replicas: 2,
                draft_scores: false
            }
        );
        let plain = SpecFeed::artifact_plain();
        assert_eq!(plain.submodel, spec.submodel);
        assert_eq!(plain.expected_inputs, 3);
        assert_eq!(plain.destinations(), 1);
        assert_eq!(FeedLayout::from(&plain), FeedLayout::Tokens);
    }

    /// The `_scores` scatter's slot wiring: the scores destination right
    /// after the drafts one and the previous step's scores right after its
    /// drafts, with every later slot one later.
    #[test]
    fn the_scores_scatter_wires_prev_scores_beside_the_drafts() {
        let plain = SpecFeed::artifact(3, 1, false);
        let feed = plain.clone().with_draft_scores(true);
        assert_eq!(feed.expected_inputs, plain.expected_inputs + 2);
        assert_eq!(feed.destinations(), plain.destinations() + 1);
        assert_eq!(feed.scores_destination(), 2);
        assert_eq!(feed.prev_scores_input(), 7);
        assert_eq!(feed.prev_inputs(), SPEC_FEED_PREV_INPUTS + 1);
        let past_row_map = feed.destinations() + feed.prev_inputs();
        assert_eq!(
            past_row_map
                + usize::from(feed.token_offsets)
                + usize::from(feed.replica_bounds.is_some()),
            feed.expected_inputs
        );
        assert_eq!(plain.clone().with_draft_scores(false), plain);
        assert!(!plain.draft_scores);
    }

    /// A helper built before the `_narrow` ABI serves a boot that verifies
    /// every proposed draft, and only that one.
    #[test]
    fn the_legacy_name_is_accepted_unless_the_boot_narrows() {
        let feed = SpecFeed::tp(1, 2);
        let legacy =
            |name: &str| (name == "spec_realize_inplace_tp1_kv2").then_some(feed.expected_inputs);
        assert_eq!(feed.check(legacy, false), Ok(()));
        assert_eq!(
            feed.check(legacy, true),
            Err(FeedRefusal::Predates {
                legacy: "spec_realize_inplace_tp1_kv2".to_owned()
            })
        );
        let wrong = |name: &str| (name == "spec_realize_inplace_tp1_kv2").then_some(1);
        assert_eq!(
            feed.check(wrong, false),
            Err(FeedRefusal::Geometry { declared: Some(1) })
        );
    }
}
