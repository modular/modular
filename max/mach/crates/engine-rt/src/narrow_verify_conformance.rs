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
//! One narrow verify suite that every spec adapter whose drafter declares
//! `supports_narrow_verify` runs, at each layout it serves.

use engine_core::{
    ModelHandle, ReadyBatch, SpecAlgorithm, model_registry, ready_batch::SpecStepPlan,
};
use engine_spec_step::{SpecStepError, SpecStepInputs};

use crate::{
    mixed_verify_conformance::Fixture,
    spec_runtime::{RuntimeSpecStepExecutor, spec_step_inputs},
    unified_test_rig::{Rig, Row, overlap_helpers},
};

/// The widths the suite exercises: the floor, a middle width, K, and the
/// fixture's own extra rungs.
fn widths<F: Fixture>(f: &F) -> Vec<usize> {
    let mut out = vec![1, middle_width(f), f.k()];
    out.append(&mut f.extra_widths());
    out.sort_unstable();
    out.dedup();
    out
}

/// A width below K for the cases that need one; K itself when K is 1.
fn middle_width<F: Fixture>(f: &F) -> usize {
    (f.k() / 2).max(1)
}

/// A decode batch of `rows` rows on the fixture's replicas, planned at
/// width `w`: the shape a scheduler's narrow plan hands the executor.
fn narrow_batch<F: Fixture>(
    f: &F,
    rig: &mut Rig,
    w: usize,
    rows: usize,
) -> (ReadyBatch, SpecStepInputs) {
    let per_replica: Vec<Vec<Row>> = (0..f.replicas())
        .map(|r| {
            (0..rows)
                .map(|i| Row::decode(u64::from(r) * 100 + i as u64 + 1, 16).on(r))
                .collect()
        })
        .collect();
    let mut batch = crate::mixed_verify_conformance::batch_of(f, rig, &per_replica);
    batch.spec_plan = SpecStepPlan::Verify { k: w };
    let inputs = crate::mixed_verify_conformance::verify_inputs(&mut batch, w, f.k());
    (batch, inputs)
}

/// Expands one test per named suite case for the fixture `$fixture` serving
/// `$algorithm`; the layout names the cases its adapter's capabilities reach.
macro_rules! narrow_verify_conformance {
    ($fixture:expr, $algorithm:expr; $($case:ident),+ $(,)?) => {
        $(
            #[test]
            fn $case() {
                assert!(
                    $crate::narrow_verify_conformance::declares_narrow_verify(
                        &$fixture,
                        $algorithm
                    ),
                    "the layout's drafter declares narrow verify"
                );
                $crate::narrow_verify_conformance::$case(&$fixture);
            }
        )+
    };
}
pub(crate) use narrow_verify_conformance;

/// Whether the fixture's entry declares narrow verify for `algorithm`.
pub(crate) fn declares_narrow_verify<F: Fixture>(f: &F, algorithm: SpecAlgorithm) -> bool {
    model_registry::spec_draft_supports_narrow_verify(f.entry(), algorithm)
}

/// A fed launch at w (1, middle or K) verifies the leading w of the previous
/// step's K proposals, row-mapped, and still reads back K proposals.
pub(crate) fn a_fed_narrow_step_verifies_the_leading_proposals<F: Fixture>(f: &F) {
    let mapping = f
        .launch_mapping()
        .expect("an adapter that launches feeds a narrow step");
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let k = f.k();
    assert!(k >= 2, "narrow verify needs K of at least 2");
    for w in widths(f) {
        let (mut adapter, mut rig) = f.build();
        let rows = mapping.len();
        let (batch, k_inputs) = narrow_batch(f, &mut rig, k, rows);
        f.serve_outputs(&rig.rt, f.launched_rows(&adapter, rows));
        let first = adapter
            .launch_overlap_with(&k_inputs, &batch, &mut rig.rt, &helpers, None, mapping)
            .map(|(inflight, _)| inflight)
            .expect("a step at K launches");
        let (batch, w_inputs) = narrow_batch(f, &mut rig, w, rows);
        f.serve_outputs(&rig.rt, f.launched_rows(&adapter, rows));
        let fed = adapter
            .launch_overlap_with(
                &w_inputs,
                &batch,
                &mut rig.rt,
                &helpers,
                Some(&*first),
                mapping,
            )
            .map(|(inflight, _)| inflight)
            .expect("a fed narrow step launches");
        let (previous, _) = adapter
            .retire_overlap(&mut rig.rt, first)
            .expect("the K launch retires");
        let proposals: Vec<_> = previous.next_draft_tokens.to_vec();
        let (outputs, verified) = adapter
            .retire_overlap(&mut rig.rt, fed)
            .expect("the fed narrow step retires");
        for (row, &current) in mapping.iter().enumerate() {
            let current = usize::try_from(current).expect("a mapped row index");
            let expected: Vec<i64> = proposals[row].iter().take(w).copied().collect();
            assert_eq!(
                verified.draft_tokens[current].as_slice(),
                expected.as_slice(),
                "row {current} verifies the leading {w} of row {row}"
            );
        }
        for (row, drafts) in outputs.next_draft_tokens.iter().enumerate() {
            assert_eq!(drafts.len(), k, "row {row} still proposes K");
        }
    }
}

/// A narrowed verify step at rung `w` on a per-row layout: the rung is only
/// the average width the declared bound carries, so every row still binds
/// all K proposals and the score pair that ranks them, and the graph picks
/// each row's verified prefix on the device.
fn per_row_narrow_batch<F: Fixture>(
    f: &F,
    rig: &mut Rig,
    w: usize,
    rows: usize,
) -> (ReadyBatch, SpecStepInputs) {
    let k = f.k();
    let per_replica: Vec<Vec<Row>> = (0..f.replicas())
        .map(|r| {
            (0..rows)
                .map(|i| Row::decode(u64::from(r) * 100 + i as u64 + 1, 16).on(r))
                .collect()
        })
        .collect();
    let mut batch = crate::mixed_verify_conformance::batch_of(f, rig, &per_replica);
    batch.spec_plan = SpecStepPlan::Verify { k: w };
    let drafts: smallvec::SmallVec<[smallvec::SmallVec<[i64; 4]>; 32]> = (0..batch.batch_size())
        .map(|_| (1..=i64::try_from(k).expect("K fits i64")).collect())
        .collect();
    batch
        .set_spec_draft_tokens(drafts, k)
        .expect("the helper stages one K-deep draft row per row");
    batch
        .set_spec_per_row_verify(
            (0..batch.batch_size())
                .map(|_| smallvec::smallvec![0.9; k])
                .collect(),
            k,
            smallvec::smallvec![0.5; k + 1],
        )
        .expect("the helper stages one K-deep score row per row");
    let inputs = spec_step_inputs(&batch, w, k).expect("the per-row narrowed step resolves");
    (batch, inputs)
}

/// A fed narrow step on a per-row layout retires the lengths the device chose
/// beside its counts, on both readback arms: the page-locked pad a pinned
/// backend stages at launch and decodes at retire, and the blocking-at-launch
/// fallback. The retire carries them, so the real committed assembly bounds
/// each row by its own length, never the rung's average; a count past its own
/// length still refuses.
pub(crate) fn a_fed_narrow_step_retires_its_lengths<F: Fixture>(f: &F) {
    let mapping = f
        .launch_mapping()
        .expect("an adapter that launches feeds a narrow step");
    let helper = ModelHandle::test_sentinel(9000);
    let helpers = overlap_helpers(&helper);
    let k = f.k();
    assert!(k >= 2, "narrow verify needs K of at least 2");
    for w in widths(f) {
        if w >= k {
            continue;
        }
        for pads in [true, false] {
            let Some((mut adapter, mut rig)) = f.build_with_lengths(pads) else {
                return;
            };
            let rows = mapping.len();
            let (batch, k_inputs) = per_row_narrow_batch(f, &mut rig, k, rows);
            let launched_rows = f.launched_rows(&adapter, rows);
            f.serve_counts_and_lengths(
                &rig.rt,
                launched_rows,
                &vec![1; launched_rows],
                &vec![u32::try_from(k).expect("K fits u32"); launched_rows],
            );
            let first = adapter
                .launch_overlap_with(&k_inputs, &batch, &mut rig.rt, &helpers, None, mapping)
                .map(|(inflight, _)| inflight)
                .expect("a per-row step at K launches");
            // The rung is only the average width, so the graph may accept
            // past it, within each row's own length.
            let (batch, w_inputs) = per_row_narrow_batch(f, &mut rig, w, rows);
            let real = batch.batch_size();
            let counts = vec![i64::try_from(k).expect("K fits i64"); launched_rows];
            let lengths = vec![u32::try_from(k).expect("K fits u32"); launched_rows];
            f.serve_counts_and_lengths(&rig.rt, launched_rows, &counts, &lengths);
            let fed = adapter
                .launch_overlap_with(
                    &w_inputs,
                    &batch,
                    &mut rig.rt,
                    &helpers,
                    Some(&*first),
                    mapping,
                )
                .map(|(inflight, _)| inflight)
                .expect("a fed narrow step launches");
            adapter
                .retire_overlap(&mut rig.rt, first)
                .expect("the K launch retires");
            let (outputs, verified) = adapter
                .retire_overlap(&mut rig.rt, fed)
                .expect("the fed narrow step retires");
            // The real committed assembly behind the executor's retire: the
            // per-row bound lets the count past the rung, within its length.
            let committed = engine_spec_step::assemble_committed_tokens(&verified, &outputs)
                .unwrap_or_else(|err| {
                    panic!("the retired verdict did not commit, pads {pads}, w {w}: {err:?}")
                });
            assert_eq!(committed.len(), real, "pads {pads}, w {w}");
            for (row, tokens) in committed.iter().enumerate() {
                assert_eq!(
                    tokens.len(),
                    usize::try_from(counts[row]).expect("the count fits usize") + 1,
                    "row {row} commits its accepted drafts plus the bonus, pads {pads}, w {w}"
                );
                assert_eq!(*tokens.last().expect("the bonus token"), 41, "row {row}");
            }
            let honest = vec![u32::try_from(k).expect("K fits u32"); real];
            assert_eq!(
                outputs.num_accepted.as_slice(),
                honest.as_slice(),
                "the count stays honest, pads {pads}, w {w}"
            );
            assert_eq!(
                outputs
                    .verify_lengths
                    .as_ref()
                    .expect("the retire carries the lengths the graph chose")
                    .as_slice(),
                lengths.as_slice(),
                "the populated lengths match the staged per-row widths, pads {pads}, w {w}"
            );
            // The guard: a count past its own scripted length still refuses,
            // so the per-row bound stays strict, not just wider.
            guard_count_past_its_own_length_refuses(
                f,
                adapter,
                &mut rig,
                &helpers,
                mapping,
                &GuardStep {
                    w,
                    k,
                    rows,
                    launched_rows,
                    counts: &counts,
                    honest: honest[0],
                },
            );
        }
    }
}

/// The guard case's step: the rung, the export's K, the rows and the
/// counts the guard arm launches with.
struct GuardStep<'a> {
    w: usize,
    k: usize,
    rows: usize,
    launched_rows: usize,
    counts: &'a [i64],
    honest: u32,
}

/// The guard arm of [`a_fed_narrow_step_retires_its_lengths`]: the graph
/// accepts `K` while it verifies each row only `K - 1` deep, so the per-row
/// bound refuses the commit the uniform bound at the rung would have let
/// pass, and the real refusal names the row's own length.
fn guard_count_past_its_own_length_refuses<F: Fixture>(
    f: &F,
    mut adapter: F::Adapter,
    rig: &mut Rig,
    helpers: &crate::spec_runtime::SpecOverlapHelpers<'_>,
    mapping: &[i64],
    guard: &GuardStep<'_>,
) {
    let GuardStep {
        w,
        k,
        rows,
        launched_rows,
        counts,
        honest,
    } = guard;
    let (batch, w_inputs) = per_row_narrow_batch(f, rig, *w, *rows);
    let guard_lengths = vec![u32::try_from(k - 1).expect("K minus one fits u32"); *launched_rows];
    f.serve_counts_and_lengths(&rig.rt, *launched_rows, counts, &guard_lengths);
    let guarded = adapter
        .launch_overlap_with(&w_inputs, &batch, &mut rig.rt, helpers, None, mapping)
        .map(|(inflight, _)| inflight)
        .expect("the guard step launches");
    let (outputs, verified) = adapter
        .retire_overlap(&mut rig.rt, guarded)
        .expect("the guard step retires");
    let err = engine_spec_step::assemble_committed_tokens(&verified, &outputs)
        .expect_err("a count past its own length refuses the commit");
    assert!(
        matches!(err, SpecStepError::NumAcceptedExceedsK {
            row: 0,
            num_accepted,
            k: bound,
        } if num_accepted == *honest && bound == usize::try_from(guard_lengths[0])
            .expect("the length fits usize")),
        "the per-row bound refuses the count past its own length, w {w}: {err:?}"
    );
}

/// Two widths of one claimed batch capture two graphs, a repeat at the first
/// adds none: the wider covers the narrower's reach, so only `k` separates them.
pub(crate) fn each_width_captures_its_own_graph<F: Fixture>(f: &F) {
    let (mut adapter, mut rig) = f.build();
    let k = f.k();
    assert!(k >= 2, "narrow verify needs K of at least 2");
    let (w1, w2) = (k, middle_width(f));
    let (batch, _) = narrow_batch(f, &mut rig, w1, 1);
    let per_shape = f.warmups_per_shape();
    for _ in 0..per_shape {
        assert!(
            adapter
                .warmup_spec_capture(&mut rig.rt, &batch, w1)
                .engaged(),
            "the first width captures"
        );
    }
    let one = adapter.spec_captured_count();
    for _ in 0..per_shape {
        assert!(
            adapter
                .warmup_spec_capture(&mut rig.rt, &batch, w2)
                .engaged(),
            "the second width captures"
        );
    }
    assert_eq!(
        adapter.spec_captured_count(),
        one + per_shape,
        "each width captures its own graph"
    );
    assert!(
        adapter
            .warmup_spec_capture(&mut rig.rt, &batch, w1)
            .engaged(),
        "the first width still captures"
    );
    assert_eq!(
        adapter.spec_captured_count(),
        one + per_shape,
        "a repeat at the first width adds none"
    );
}
