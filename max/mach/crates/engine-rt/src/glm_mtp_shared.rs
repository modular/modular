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
//! The verify-step capture shapes and boot ladder of GLM-5.3-Flash's fused
//! MTP adapter.

use crate::{
    kv_leaves::KvSrc,
    spec_capture::{Candidate, UnitKey},
};

/// A verify shape, `[rows, draft width, context bound]`: what a capture
/// was baked at, or what a step needs to replay one. A capture replays a
/// step of its own rows and width whose bound it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GlmVerifyShape(pub(crate) [usize; 3]);

impl UnitKey for GlmVerifyShape {
    fn covers(&self, need: &Self) -> bool {
        self.0[..2] == need.0[..2] && self.0[2] >= need.0[2]
    }

    /// Among covering captures the smallest bound replays.
    fn replay_cost(&self) -> u128 {
        self.0[2] as u128
    }
}

/// The smallest KV bound boot captures. A shorter reach replays this bound's
/// graph: below it a step spans at most four KV pages, so the larger bound
/// changes its split-K count by one split at most and costs nothing
/// measurable, while each tighter bound would cost `max_batch` more graphs.
pub(crate) const MIN_BOOT_CONTEXT_BOUND: usize = 512;

/// The split-K fan-out a GLM verify record carries for `rows` rows holding
/// up to `max_cache_valid` cached tokens with `width` queries each: the KV
/// layer's own derivation for the MLA group, under that group's partition
/// policy, so a record stages the count every other surface derives.
///
/// # Panics
/// When the unified cache was built without the model's attention geometry,
/// or when its first group is not a read MLA group: the record builder
/// stages one partition for an unread group, so a count derived here would
/// not be the record's.
pub(crate) fn mla_verify_partitions(
    kv: KvSrc<'_>,
    rows: usize,
    max_cache_valid: usize,
    width: usize,
) -> usize {
    let attention = kv
        .unified()
        .cache()
        .attention()
        .expect("a GLM unified cache carries the model's attention geometry");
    let mla = &attention.groups[0];
    assert!(
        mla.num_q_heads().is_some(),
        "a GLM cache's first group is its MLA group"
    );
    assert!(
        !mla.dispatch_metadata.unread,
        "the GLM MLA group's record carries the split-K count"
    );
    engine_kv::dispatch::num_partitions_for(
        mla,
        attention.tp_degree,
        kv.gpu_sm_count(),
        rows,
        u32::try_from(max_cache_valid).expect("cache length fits u32"),
        u32::try_from(width).expect("query width fits u32"),
    )
}

/// Overlapped verify steps one GLM MTP adapter holds in flight at a
/// launch: the step in flight and the one launching, as the overlap driver
/// keeps one step ahead. Each one's capture is touched at its launch, so
/// the units eviction spares for them are the most recently used ones; while
/// the lazy cap exceeds this depth, the least recently used unit is never a
/// spared one, and the in-flight set changes no victim.
const MAX_STEPS_IN_FLIGHT: usize = 2;

const _: () = assert!(RETAINED_LAZY_CAPTURES > MAX_STEPS_IN_FLIGHT);

/// Lazily captured shapes kept on top of the boot set; the least recently
/// used lazy one is released past this. Boot covers every row count at every
/// bound up to the capture length, so these hold only shapes boot could not
/// buy: past `MACH_SPEC_CAPTURE_MAX_CACHE_LEN`, or past where the memory floor
/// stopped the sweep.
/// TODO(mach): price retained shapes by device bytes once per-capture
/// allocation deltas are measurable, rather than by count.
pub(crate) const RETAINED_LAZY_CAPTURES: usize = 16;

/// The KV span one step's row writes past its cache: its active tokens,
/// the drafts it verifies and the proposals it drafts. The boot ladder and
/// both live shape builders share it, so a rung's claim and a step's reach
/// cannot drift.
pub(crate) fn glm_step_kv_span(active: usize, drafts: usize, proposals: usize) -> usize {
    active + drafts + proposals
}

/// The KV bounds boot captures, in sweep order: every power of two from
/// [`MIN_BOOT_CONTEXT_BOUND`] up to `max_cache_len`, which closes the ladder.
///
/// They are the bounds a lazy capture would pick
/// ([`dp_capture_context_bound`]), so a step replays the same graph whether
/// its shape was bought at boot or on demand: the bound sets the split-K
/// partition count, which changes the attention's reduction order. The ladder
/// runs to the context limit because a step's bound is its widest row's
/// reach: on coding traffic with a 67k median prompt, a batch of 15 almost
/// always holds a row past 128k, and a ladder that stopped short left every
/// such step to 16 lazy slots shared by 32 row counts, recapturing mid-serve.
///
/// Ascending, so a sweep cut short by the memory floor or a run of failed
/// captures, which the largest bounds' MLA workspaces make likeliest, keeps
/// every tighter bound. Past about 38k tokens on a B200 the partition count
/// stops growing, so a looser bound only gives each split more pages; doubling
/// keeps that overshoot under 2x.
pub(crate) fn glm_boot_context_bounds(
    drafts: usize,
    proposals: usize,
    max_cache_len: usize,
) -> Vec<usize> {
    let mut bounds = Vec::new();
    let mut ladder = MIN_BOOT_CONTEXT_BOUND;
    loop {
        let bound = ladder.min(max_cache_len);
        if bound > glm_step_kv_span(1, drafts, proposals) && !bounds.contains(&bound) {
            bounds.push(bound);
        }
        if bound >= max_cache_len {
            return bounds;
        }
        ladder *= 2;
    }
}

/// Boot captures as `(rows, row 0's KV length)`: each bound of
/// [`glm_boot_context_bounds`], every row count up to `max_batch` in
/// ascending rows within it.
///
/// Row 0's length puts the step's reach (cached, one active token, the
/// `drafts` it verifies and the `proposals` it drafts) exactly on the
/// bound, the same reach `verify_shape` rounds up to the shape's bucket,
/// so the minted shape can exceed the bound when the cap is not a power
/// of two. A bound too small to hold that reach has no step to serve and
/// is skipped.
#[must_use]
pub fn glm_boot_capture_targets(
    max_batch: usize,
    drafts: usize,
    proposals: usize,
    max_cache_len: usize,
) -> Vec<(usize, usize)> {
    glm_boot_context_bounds(drafts, proposals, max_cache_len)
        .into_iter()
        .flat_map(|bound| {
            (1..=max_batch).map(move |rows| (rows, bound - glm_step_kv_span(1, drafts, proposals)))
        })
        .collect()
}

/// Boot targets as candidates, in their order; a [`GlmVerifyShape`] covers
/// every shorter bound, so each runs from 0.
pub(crate) fn glm_candidates(targets: Vec<(usize, usize)>) -> Vec<Candidate<()>> {
    targets
        .into_iter()
        .map(|(rows, bound)| Candidate {
            exact: (),
            rows,
            bound,
            run_start: 0,
            claim: bound,
        })
        .collect()
}
