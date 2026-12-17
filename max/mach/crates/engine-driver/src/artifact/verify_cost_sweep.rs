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
//! The adaptive verify-width timing sweep over a boot's captured grid.
//!
//! The registry's executor owns the runtime side of a timing — claiming
//! rows and running the replay — while this module owns the orchestration
//! the artifact boot runs instead: the probe set is the captured grid
//! itself (every (width, rows, cache length) entry the floor-aware
//! capture minted, mixed-width and schedule widths included, true registry
//! parity), each cell walked top-down from its clamp rung: the first
//! rung that times is the longest the fold ever kept, a refusal steps
//! down to the next lower rung, every timed rung paying one warmup
//! replay and `COST_REPLAYS` timed ones, the median kept, and the
//! results folded through engine-core's lifted bookkeeping. A row count
//! whose cells stepped down to different rungs is re-timed at its shortest,
//! so every width at a row count shares one cache length.
//!
//! The measurement is an injected closure — `measure(width, rows,
//! cache_length) -> Option<f64>`, one timed replay's device-event seconds, the
//! replay alone, `None` a refused or missing key — so the sweep stays pure
//! and the real measurement (a GPU replay on a claim of real verify
//! rows) plugs in without touching this code. The seam never routes
//! through the executor's `execute` path, which silently falls back to
//! an eager forward on a capture miss: a miss records `None`, never a
//! silent gap and never an eager timing.
//! The real closure is [`replay_measure`]; the boot runs the sweep at the
//! end of warmup, after capture, before it returns.

use engine_core::{ReadyBatch, RuntimeBridge, traits::CapturedVerifyCost};
use engine_rt::{graph_capture_manager::DecodeReplay, kv_leaves::UnifiedKv};

use crate::artifact::capture::{CaptureRunner, ShapeTarget};

/// The sweep's knobs, each an explicit parameter so a caller without a
/// Config supplies its own (as engine-core's lifted bookkeeping takes
/// its).
pub(crate) struct VerifyCostSweep {
    /// Whether the artifact records an adaptive ladder: without one no
    /// sweep runs at all — zero replays, no table.
    pub(crate) adaptive: bool,
    /// The ladder's floor in per-replica rows: below it the scheduler
    /// always runs the widest width, so a timing there is never read.
    pub(crate) floor: usize,
    /// The cache length every cost replay runs at, before each capture
    /// clamps it to its own bound.
    pub(crate) cost_context_length: usize,
    /// The engine's max sequence length.
    pub(crate) max_seq_len: usize,
    /// The KV plan's max sequence length.
    pub(crate) plan_max_seq_len: usize,
    /// The write room a timing replay leaves: the drafts it verifies plus
    /// the drafts it writes past them.
    pub(crate) timing_reserve: usize,
}

/// Runs the timing sweep over the captured grid and returns the
/// captured-verify-costs table: one entry per (width, rows), the longest
/// timed length winning, `None` for the untimed (below-floor rows,
/// refused replays), never a silent gap. Each cell walks its rungs
/// top-down from the clamp: the fold keeps the longest timed length, and
/// under the smallest-first walk every rung below the clamp timed, so
/// the longest timed rung is the first one from the top, one timed
/// probe per cell instead of one per rung. A refusal at any point steps
/// down to the next lower rung, so a pool that cannot hold the clamp
/// rung's claim still times the longest rung it can, and a cell nothing
/// times records `None` at its shortest rung, the entry the
/// smallest-first walk's first record left. The caller collects the
/// probe list, so the measurement holds the runner mutably for its
/// readbacks.
pub(crate) fn run(
    probes: &[(usize, usize, usize)],
    sweep: &VerifyCostSweep,
    measure: &mut dyn FnMut(usize, usize, usize) -> Option<f64>,
) -> Vec<CapturedVerifyCost> {
    // No ladder: no sweep at all, as a boot without the sidecar's keys ran
    // before the sidecar recorded them.
    if !sweep.adaptive {
        return Vec::new();
    }
    // One cell per (width, rows), its rungs the probes' cost lengths:
    // deduped at the walk, since two captures clamp to one rung.
    let mut cells: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for &(width, rows, cache_length) in probes {
        let cost_length = engine_core::cost_length(
            sweep.adaptive,
            sweep.cost_context_length,
            sweep.max_seq_len,
            sweep.plan_max_seq_len,
            sweep.timing_reserve,
            cache_length,
        );
        match cells.iter_mut().find(|(w, r, _)| (*w, *r) == (width, rows)) {
            Some((_, _, rungs)) => rungs.push(cost_length),
            None => cells.push((width, rows, vec![cost_length])),
        }
    }
    // Each cell's rungs ascending, so the top-down walk reads them reversed;
    // the shortest is the never-timed cell's record.
    for (_, _, rungs) in &mut cells {
        rungs.sort_unstable();
        rungs.dedup();
    }
    let mut timed: Vec<Option<(usize, f64)>> = cells
        .iter()
        .map(|(width, rows, rungs)| {
            // Below the floor the scheduler always runs the widest width, so
            // a timing there is never read.
            if *rows < sweep.floor {
                return None;
            }
            // A refusal steps the walk down to the next lower rung; the
            // first rung that times ends the cell.
            rungs.iter().rev().find_map(|&rung| {
                engine_core::replay_median(|| measure(*width, *rows, rung))
                    .map(|step_time_s| (rung, step_time_s))
            })
        })
        .collect();
    // Costs at different lengths are not comparable, so a row count's longer
    // cells re-time at its shortest rung, or stay untimed.
    for at in 0..cells.len() {
        let rows = cells[at].1;
        let shortest = (0..cells.len())
            .filter(|&other| cells[other].1 == rows)
            .filter_map(|other| timed[other].map(|(rung, _)| rung))
            .min();
        let (Some(shortest), Some((rung, _))) = (shortest, timed[at]) else {
            continue;
        };
        if rung > shortest {
            let width = cells[at].0;
            timed[at] = cells[at]
                .2
                .contains(&shortest)
                .then(|| engine_core::replay_median(|| measure(width, rows, shortest)))
                .flatten()
                .map(|step_time_s| (shortest, step_time_s));
        }
    }
    let mut costs = Vec::new();
    for ((width, rows, rungs), timed) in cells.into_iter().zip(timed) {
        let (cache_length, step_time_s) = match timed {
            Some((rung, step_time_s)) => (rung, Some(step_time_s)),
            None => (rungs[0], None),
        };
        engine_core::record_captured_width(&mut costs, width, rows, cache_length, step_time_s);
    }
    costs
}

/// The entry the sweep is timing: its claimed batch — real verify rows on
/// distinct pages — and the claim that holds them, released when the entry
/// ends or the sweep does. The registry's `time_captured_step` holds one
/// claim across an entry's replays and releases it after, on a refused
/// replay no less than a timed one; the sweep's closure seam calls once per
/// replay, so the claim rides the closure instead and drops at the same
/// boundaries.
struct HeldTimingEntry<'a> {
    /// The pool the claim came from, for the release.
    kv: &'a UnifiedKv,
    /// The entry the claim serves: the replays of one entry share it, and a
    /// new entry releases the claim and claims its own.
    key: (usize, usize, usize),
    /// The claimed batch: `rows` per replica at the entry's cost length,
    /// every page it reads a real, distinct page.
    batch: ReadyBatch,
    /// The claim holding the batch's rows.
    claim: engine_rt::unified_warmup::Claim,
}

impl Drop for HeldTimingEntry<'_> {
    fn drop(&mut self) {
        engine_rt::unified_warmup::release(self.kv, &self.claim);
    }
}

/// The real measurement the sweep's closure runs: a claim of real verify
/// rows — `rows` per replica at the entry's cost length, each holding the
/// length less its query and reaching it back, on the pool's real,
/// distinct pages, as the registry's `time_captured_step` claims its timing
/// rows to match served attention reads — staged at its aligned shape's
/// records as a captured replay stages them, then the `CaptureRunner`'s
/// replay directly, never the executor's `execute` path, which silently
/// falls back to an eager forward on a capture miss. The claim holds the
/// entry's rows across its warmup and timed replays and releases when the
/// entry ends or the sweep does, a refused replay no less than a timed
/// one; the step ops that zero the claim's fresh pages run once per entry,
/// before its first verify and outside the timed window. A stand-in cache
/// holds only the null page — a timing on it reads no real memory — and a
/// claim the pool cannot hold leaves the entry untimed: both record
/// `None`, as the registry's timing does. A replay's seconds are the
/// device-event window the live feed reads, over the replay alone: the spec
/// readback still runs, after the end event, so the next replay starts clean.
pub(crate) fn replay_measure<'a>(
    capture: &'a mut CaptureRunner,
    kv: &'a UnifiedKv,
    rt: &'a mut dyn RuntimeBridge,
    target: &'a mut dyn ShapeTarget,
    timing_reserve: usize,
) -> impl FnMut(usize, usize, usize) -> Option<f64> + 'a {
    let mut held: Option<HeldTimingEntry> = None;
    move |width, rows, cache_length| {
        // A stand-in cache holds only the null page, so a timing on it
        // reads no real memory; record `None`, as the registry's does.
        if kv.is_stand_in() {
            return None;
        }
        if held
            .as_ref()
            .is_none_or(|entry| entry.key != (width, rows, cache_length))
        {
            // The entry ended: release its claim, then claim this one's
            // rows. A claim the pool cannot hold leaves the entry untimed.
            held = None;
            let reserve = timing_reserve.saturating_sub(width);
            let (batch, claim) = capture.timing_claim(kv, width, rows, cache_length, reserve)?;
            // Zero the claim's fresh pages before the first verify; the
            // step ops run once per entry, outside the timed window.
            kv.apply_step_ops(rt, &batch.kv_steps);
            held = Some(HeldTimingEntry {
                kv,
                key: (width, rows, cache_length),
                batch,
                claim,
            });
        }
        let batch = &held.as_ref().expect("just claimed").batch;
        target.stage_at_shape(capture.replay_records(batch));
        target.stage(rt, batch);
        // The live feed's window: events around the replay alone; the reads
        // still run after it so the next replay starts clean.
        let mut window = engine_core::EventWindow::begin(rt);
        let replayed = capture.replay_captured(rt, target, batch);
        window.end(rt);
        let read = replayed.and_then(|id| {
            let output = capture.output_map_mut(id)?;
            target.readback(rt, output, batch);
            Some(())
        });
        let timed = window.seconds(rt);
        let seconds = read.and(timed);
        // A refused replay ends the entry: release its claim so the failed
        // entry's pages cannot crowd out the next claim.
        if seconds.is_none() {
            held = None;
        }
        seconds
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        sync::{Arc, Mutex},
    };

    use engine_core::{
        Dtype, ReadyBatch, RuntimeBridge, TensorMapHandle,
        config::{DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH, Speculation},
        ready_batch::SpecStepPlan,
        test_util::{FakeBridge, FakeTensorMeta},
        traits::CapturedVerifyCost,
    };
    use engine_kv::{KvTree, UnifiedKvCache, artifact::LayoutBounds};
    use engine_rt::{graph_capture_manager::CaptureTarget, kv_leaves::UnifiedKv};

    use super::*;
    use crate::artifact::{
        capture::{CaptureRunner, ShapeTarget, top_probe},
        test_fixtures::{artifact, cache},
    };

    /// Stages nothing and answers each capture with a sentinel, the capture
    /// tests' `Recorder` idiom: warmup only needs the keys to mint.
    struct Captor;

    impl ShapeTarget for Captor {
        fn stage_at_shape(&mut self, _: Option<crate::artifact::planned_input_set::ShapeRecords>) {}
    }

    impl CaptureTarget for Captor {
        fn stage(&mut self, _: &mut dyn RuntimeBridge, _: &ReadyBatch) {}

        fn capture(&mut self, _: &mut dyn RuntimeBridge, _: u64, key: u64) -> TensorMapHandle {
            TensorMapHandle::test_sentinel(u32::try_from(key).expect("small key"))
        }

        fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) {}
    }

    /// The fixture artifact recording the ladder `[1, 3, 7]` over the
    /// captured widths `[1, 3, 7]` at K = 7, floored at 2 per-replica rows,
    /// with 5 as its mixed verify width.
    fn ladder_artifact() -> engine_core::pipeline_artifact::PipelineArtifact {
        let mut artifact = artifact(2, 4, 512);
        let spec = artifact
            .engine_config
            .speculative
            .as_mut()
            .expect("speculative");
        spec.verify_widths = vec![1, 3, 7];
        spec.adaptive_verify_widths = Some(vec![1, 3, 7]);
        spec.adaptive_verify_min_batch_size = Some(2);
        spec.mixed_verify_width = Some(5);
        artifact
    }

    /// The capture runner over `kv`'s tree at `artifact`'s ladder, as boot's
    /// `capture_runner` builds it: the export's verify widths plus the mixed
    /// width a mixed step runs at, floored at the ladder's floor with K and
    /// the mixed width still serving below it, up to the top probe.
    fn ladder_runner(
        artifact: &engine_core::pipeline_artifact::PipelineArtifact,
        kv: &UnifiedKv,
        mixed: Option<usize>,
    ) -> CaptureRunner {
        let engine = &artifact.engine_config;
        let spec = engine.speculative.as_ref().expect("speculative");
        let kv_cache = kv.cache();
        let attention = kv_cache.attention().expect("attention");
        let tree =
            KvTree::new(&artifact.kv_cache, attention, kv_cache.sm_count(), false).expect("tree");
        let mut widths = spec.verify_widths.clone();
        // The ladder floors the plan on per-replica rows: at and above the floor every
        // union width plus the mixed width captures; below it only K and the mixed width.
        let (floor, below) = match spec.adaptive_verify_widths {
            Some(_) => {
                let mut below = vec![spec.num_speculative_tokens];
                if let Some(mixed) = mixed {
                    widths.push(mixed);
                    below.push(mixed);
                }
                (spec.adaptive_verify_min_batch_size.unwrap_or(1), below)
            }
            None => (1, Vec::new()),
        };
        widths.sort_unstable();
        widths.dedup();
        let top = top_probe(
            engine.max_length,
            widths
                .iter()
                .chain(below.iter())
                .copied()
                .max()
                .unwrap_or(0),
            attention
                .drafts
                .map_or(0, |drafts| drafts.num_draft_tokens as usize),
            kv_cache.fed_margin() as usize,
        );
        CaptureRunner::new(
            tree,
            engine.replicas(),
            engine.capture.max_batch_size,
            widths,
            Some(spec.draft_query_len),
            top,
        )
        .with_per_row_query(spec.per_row_verify.then(|| spec.num_speculative_tokens + 1))
        .with_floor(floor, below)
    }

    /// The fake measurer, a re-point of the registry's `WarmupRecorder`
    /// harness (engine-rt `executor.rs`: the replay log, the scripted
    /// refusals with their call counter, and the device-sync proof that one
    /// warmup and three replays timed each graph) at the sweep's closure
    /// seam: the replay log becomes the probe log, the scripted refusal a
    /// (width, rows) whose replay keys go missing, and the sync count the
    /// closure's call count.
    #[derive(Default)]
    struct FakeMeasurer {
        /// Every (width, rows, cache length) the closure measured, in call
        /// order: the probe log.
        probes: Arc<Mutex<Vec<(usize, usize, usize)>>>,
        /// Every closure call, warmup and timed both: the call-count proof.
        calls: Arc<Mutex<usize>>,
        /// The (width, rows) whose replay keys go missing: every call there
        /// answers `None`, never an eager fallback.
        missing: Option<(usize, usize)>,
        /// The (width, rows, rung) whose every call answers `None`: the
        /// walk's step-down proof, a claim the pool cannot hold.
        refuse_rung: Option<(usize, usize, usize)>,
    }

    impl FakeMeasurer {
        /// The closure the sweep drives. An entry's first call is its warmup
        /// — 100 s of one-time setup, which would wreck every median if it
        /// were kept — and its three timed replays report 3 s, 1 s and
        /// 10 s, whose median is 3 s and whose mean is 4.67 s: an
        /// implementation that averages fails the assert.
        fn measure(&self, width: usize, rows: usize, cache_length: usize) -> Option<f64> {
            let mut probes = self.probes.lock().expect("uncontended");
            *self.calls.lock().expect("uncontended") += 1;
            probes.push((width, rows, cache_length));
            if self.missing == Some((width, rows)) {
                // A missing replay key: the entry records `None`, never an
                // eager forward's timing.
                return None;
            }
            if self.refuse_rung == Some((width, rows, cache_length)) {
                // A refused rung: the walk steps down from it, never an
                // eager forward's timing.
                return None;
            }
            let seen = probes
                .iter()
                .filter(|probe| **probe == (width, rows, cache_length))
                .count();
            match seen {
                1 => Some(100.0),
                2 => Some(3.0),
                3 => Some(1.0),
                _ => Some(10.0),
            }
        }
    }

    /// The sweep walks the boot's captured grid exactly — every captured
    /// (width, rows, cache length) entry, the floor-aware grid the capture
    /// minted, each cell top-down from its clamp rung, one warmup and
    /// three timed replays at the first rung that times, the median kept.
    /// Below-floor rows record untimed without a call; a missing replay
    /// key walks its cell's rungs and records `None`; no eager model
    /// execution runs.
    #[test]
    fn the_sweep_times_the_captured_grid_at_the_cost_length() {
        let artifact = ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, Some(5));
        let plan = runner.decode_plan();
        let mut target = Captor;
        runner.warmup(&mut rt, &mut target, &kv, &plan);

        // The exact probe set, the floor-aware capture grid smallest first. Width 5 is the
        // mixed width, captured and timed on purpose for registry parity.
        assert_eq!(
            runner.captured_cost_probes(),
            vec![
                (1, 2, 256),
                (1, 2, 512),
                (1, 2, 526),
                (3, 2, 256),
                (3, 2, 512),
                (3, 2, 526),
                (5, 1, 256),
                (5, 1, 512),
                (5, 1, 526),
                (5, 2, 256),
                (5, 2, 512),
                (5, 2, 526),
                (7, 1, 256),
                (7, 1, 512),
                (7, 1, 526),
                (7, 2, 256),
                (7, 2, 512),
                (7, 2, 526),
            ],
            "every captured (width, rows, cache length) entry"
        );

        // The cost context length 400 clamps each entry to its capture,
        // so each (width, rows) cell holds two rungs, 400 and 256.
        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: 2,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 14,
        };
        let fake = FakeMeasurer {
            missing: Some((3, 2)),
            ..FakeMeasurer::default()
        };
        let mut measure = |width, rows, cache_length| fake.measure(width, rows, cache_length);
        let costs = run(&runner.captured_cost_probes(), &sweep, &mut measure);

        // The probes the closure saw, in order: each cell's clamp rung
        // first, four calls per timed rung, stopping at the first timed.
        let timed = |probe: (usize, usize, usize)| std::iter::repeat_n(probe, 4);
        let expected: Vec<(usize, usize, usize)> = timed((1, 2, 400))
            .chain([(3, 2, 400), (3, 2, 256)])
            .chain(timed((5, 2, 400)))
            .chain(timed((7, 2, 400)))
            .collect();
        assert_eq!(
            *fake.probes.lock().expect("uncontended"),
            expected,
            "the sweep probes each cell top-down, stopping at the first timed rung"
        );
        // The call count matches the registry's one device sync per replay: one warmup
        // and three replays per timed rung, one refused warmup per missing-pair rung.
        assert_eq!(
            *fake.calls.lock().expect("uncontended"),
            14,
            "one warmup and three replays per timed rung, plus the refused warmups"
        );

        let cost = |width, rows, cache_length, step_time_s| CapturedVerifyCost {
            width,
            rows,
            cache_length,
            step_time_s,
        };
        // One entry per (width, rows), longest timed length wins; untimed ones record
        // `None`. Every timed median is 3 s; the warmup and outlier do not move it.
        assert_eq!(
            costs,
            vec![
                cost(1, 2, 400, Some(3.0)),
                cost(3, 2, 256, None),
                cost(5, 1, 256, None),
                cost(5, 2, 400, Some(3.0)),
                cost(7, 1, 256, None),
                cost(7, 2, 400, Some(3.0)),
            ],
            "one entry per (width, rows), the longest timed length winning"
        );
    }

    /// A clamp rung that refuses (the pool cannot hold its claim) steps its
    /// cell down to the next lower rung, which times and ends the cell. The
    /// row count's other widths are then re-timed at that rung, so every
    /// width at the row count shares one cache length.
    #[test]
    fn a_stepped_down_cell_re_times_its_row_count_at_one_length() {
        let artifact = ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, Some(5));
        let plan = runner.decode_plan();
        let mut target = Captor;
        runner.warmup(&mut rt, &mut target, &kv, &plan);

        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: 2,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 14,
        };
        let fake = FakeMeasurer {
            refuse_rung: Some((1, 2, 400)),
            ..FakeMeasurer::default()
        };
        let mut measure = |width, rows, cache_length| fake.measure(width, rows, cache_length);
        let costs = run(&runner.captured_cost_probes(), &sweep, &mut measure);

        // The (1, 2) clamp rung refuses, so the next rung down times; the
        // others re-time at their row count's shortest timed rung.
        let timed = |probe: (usize, usize, usize)| std::iter::repeat_n(probe, 4);
        let expected: Vec<(usize, usize, usize)> = [(1, 2, 400)]
            .into_iter()
            .chain(timed((1, 2, 256)))
            .chain(timed((3, 2, 400)))
            .chain(timed((5, 2, 400)))
            .chain(timed((7, 2, 400)))
            .chain(timed((3, 2, 256)))
            .chain(timed((5, 2, 256)))
            .chain(timed((7, 2, 256)))
            .collect();
        assert_eq!(
            *fake.probes.lock().expect("uncontended"),
            expected,
            "a refused clamp rung steps down and the row count re-times at it"
        );
        let cost = |width, rows, cache_length, step_time_s| CapturedVerifyCost {
            width,
            rows,
            cache_length,
            step_time_s,
        };
        assert_eq!(
            costs,
            vec![
                cost(1, 2, 256, Some(3.0)),
                cost(3, 2, 256, Some(3.0)),
                cost(5, 1, 256, None),
                cost(5, 2, 256, Some(3.0)),
                cost(7, 1, 256, None),
                cost(7, 2, 256, Some(3.0)),
            ],
            "every width at a row count is timed at one length"
        );
    }

    /// An artifact without the ladder keys runs no sweep at all: zero
    /// replays, no table. The boot still captures; only the timing is
    /// inert, so a no-ladder boot serves exactly as it did before.
    #[test]
    fn a_no_ladder_artifact_runs_no_sweep() {
        let artifact = artifact(2, 4, 512);
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, None);
        let plan = runner.decode_plan();
        let mut target = Captor;
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        assert!(
            !runner.captured_cost_probes().is_empty(),
            "the boot still captures its grid"
        );

        let sweep = VerifyCostSweep {
            adaptive: false,
            floor: 1,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 14,
        };
        let fake = FakeMeasurer::default();
        let mut measure = |width, rows, cache_length| fake.measure(width, rows, cache_length);
        let costs = run(&runner.captured_cost_probes(), &sweep, &mut measure);
        assert_eq!(
            *fake.calls.lock().expect("uncontended"),
            0,
            "zero replays without a ladder"
        );
        assert!(fake.probes.lock().expect("uncontended").is_empty());
        assert!(costs.is_empty(), "no table: the sweep never ran");
    }

    /// A capture target that captures every key and counts the replays
    /// anything asks of it.
    struct CountingCaptor {
        /// Replays run.
        replays: usize,
        /// Readbacks run: a miss must run none.
        readbacks: usize,
    }

    impl ShapeTarget for CountingCaptor {
        fn stage_at_shape(&mut self, _: Option<crate::artifact::planned_input_set::ShapeRecords>) {}

        fn readback(&mut self, _: &mut dyn RuntimeBridge, _: &mut TensorMapHandle, _: &ReadyBatch) {
            self.readbacks += 1;
        }
    }

    impl CaptureTarget for CountingCaptor {
        fn stage(&mut self, _: &mut dyn RuntimeBridge, _: &ReadyBatch) {}

        fn capture(&mut self, _: &mut dyn RuntimeBridge, _: u64, id: u64) -> TensorMapHandle {
            TensorMapHandle::test_sentinel(u32::try_from(id).expect("small id"))
        }

        fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) {
            self.replays += 1;
        }
    }

    /// A replay of a width the boot holds no graph for records `None`, never
    /// an eager forward's timing, and releases its claim at the miss, while
    /// the closure still lives.
    #[test]
    fn a_replay_miss_records_no_timing_and_releases_its_claim() {
        let mut artifact = artifact(2, 4, 2048);
        let spec = artifact
            .engine_config
            .speculative
            .as_mut()
            .expect("speculative");
        spec.verify_widths = vec![7];
        spec.adaptive_verify_widths = Some(vec![7]);
        spec.adaptive_verify_min_batch_size = Some(2);
        let mut rt = FakeBridge::new().with_execute_recording();
        let kv = cache(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, None);
        let plan = runner.decode_plan();
        let mut target = CountingCaptor {
            replays: 0,
            readbacks: 0,
        };
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        let mut measure = replay_measure(&mut runner, &kv, &mut rt, &mut target, 15);
        assert!(measure(5, 2, 600).is_none(), "the miss records no timing");
        assert_eq!(
            kv.cache().stats().seated,
            0,
            "the miss releases the claim at the boundary"
        );
        drop(measure);
        assert_eq!(target.replays, 0, "a miss never replays");
        assert_eq!(target.readbacks, 0, "a miss runs no readback");
        assert!(
            rt.execute_model_with_calls().is_empty(),
            "a miss records None, never an eager forward's timing"
        );
    }

    /// The layout bounds of `artifact`, as the `cache` fixture plans them.
    fn layout_bounds(artifact: &engine_core::pipeline_artifact::PipelineArtifact) -> LayoutBounds {
        let engine = &artifact.engine_config;
        LayoutBounds {
            n_devices: engine.devices.len(),
            data_parallel_degree: engine.parallel.dp,
            max_seq_len: engine.max_length,
            max_batch_size: engine.total_max_batch_size(),
            prefix_caching: false,
            image_row_bytes: None,
            draft_query_len: engine
                .speculative
                .as_ref()
                .map_or(0, |spec| spec.draft_query_len),
        }
    }

    /// `artifact`'s KV as a stand-in: one huge null page and no real ones,
    /// as a measuring boot holds before it sizes the pool.
    fn stand_in_kv(
        artifact: &engine_core::pipeline_artifact::PipelineArtifact,
        rt: &mut FakeBridge,
    ) -> UnifiedKv {
        let cache = UnifiedKvCache::stand_in_from_layout(
            &artifact.kv_cache,
            &layout_bounds(artifact),
            256 << 20,
            148,
        )
        .expect("the stand-in plans");
        cache.allocate(rt).expect("the fake arena allocates");
        UnifiedKv::new(cache)
    }

    /// A pool at the boot check's minimum, sized from the stand-in's own
    /// demand: one maximum-length request fits, the timing claim's two rows
    /// a replica do not — a claim asks for a page per 128 tokens of every
    /// row's reach.
    fn tiny_kv(
        artifact: &engine_core::pipeline_artifact::PipelineArtifact,
        rt: &mut FakeBridge,
    ) -> UnifiedKv {
        let stand_in = stand_in_kv(artifact, rt);
        let pool = stand_in.cache().min_pool_bytes().expect("a stand-in");
        let cache =
            UnifiedKvCache::from_layout(&artifact.kv_cache, &layout_bounds(artifact), pool, 148)
                .expect("the tiny pool plans");
        cache.allocate(rt).expect("the fake arena allocates");
        UnifiedKv::new(cache)
    }

    /// A stand-in cache holds only the null page, so a timing on it reads
    /// no real memory: the sweep leaves every entry untimed — the branch the
    /// registry's `time_captured_step` mirrors by refusing a stand-in — and
    /// no rows stay seated after it.
    #[test]
    fn a_stand_in_cache_leaves_the_sweep_untimed() {
        let artifact = ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = stand_in_kv(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, Some(5));
        let plan = runner.decode_plan();
        let mut target = Captor;
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        assert!(
            !runner.captured_cost_probes().is_empty(),
            "the boot still captures its grid on the stand-in"
        );

        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: 2,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 14,
        };
        let probes = runner.captured_cost_probes();
        let mut measure =
            replay_measure(&mut runner, &kv, &mut rt, &mut target, sweep.timing_reserve);
        let costs = run(&probes, &sweep, &mut measure);
        drop(measure);

        assert!(!costs.is_empty(), "the grid still records its entries");
        assert!(
            costs.iter().all(|cost| cost.step_time_s.is_none()),
            "a stand-in cache leaves every entry untimed: {costs:?}"
        );
        assert_eq!(
            kv.cache().stats().seated,
            0,
            "no rows stay seated after the sweep"
        );
    }

    /// A pool too small for the timing claim leaves every entry untimed:
    /// the claim refuses, nothing seats, and the sweep records `None` —
    /// never a null-page timing.
    #[test]
    fn a_pool_too_small_for_the_claim_leaves_the_sweep_untimed() {
        let artifact = ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = tiny_kv(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, Some(5));
        let plan = runner.decode_plan();
        let mut target = Captor;
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        assert!(
            !runner.captured_cost_probes().is_empty(),
            "the boot still captures its grid on the tiny pool"
        );

        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: 2,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 14,
        };
        let probes = runner.captured_cost_probes();
        let mut measure =
            replay_measure(&mut runner, &kv, &mut rt, &mut target, sweep.timing_reserve);
        let costs = run(&probes, &sweep, &mut measure);
        drop(measure);

        assert!(!costs.is_empty(), "the grid still records its entries");
        assert!(
            costs.iter().all(|cost| cost.step_time_s.is_none()),
            "a pool that cannot hold the claim leaves every entry untimed: {costs:?}"
        );
        assert_eq!(
            kv.cache().stats().seated,
            0,
            "a refused claim seats nothing"
        );
    }

    /// The capture target that counts the spec readbacks the sweep runs
    /// after each replay: the served step's blocking output reads through the
    /// map the sweep hands it and the draft distribution carry a real
    /// `SpecDecoder` makes from a real store, each readback paying a 50 ms
    /// sleep so a recorded cost that stays under it proves the window ends
    /// before the readback.
    struct ReadbackCaptor {
        /// Readbacks run, one per successful replay.
        readbacks: usize,
        /// The decoder whose readback the sweep runs: one store, the
        /// whole batch's rows.
        spec: crate::artifact::spec_decode::SpecDecoder,
    }

    impl ShapeTarget for ReadbackCaptor {
        fn stage_at_shape(&mut self, _: Option<crate::artifact::planned_input_set::ShapeRecords>) {}

        fn readback(
            &mut self,
            rt: &mut dyn RuntimeBridge,
            output: &mut TensorMapHandle,
            batch: &ReadyBatch,
        ) {
            self.spec
                .readback(rt, output, batch, None, batch.batch_size());
            for name in ["output0", "output1", "output2"] {
                let tensor = rt.get_tensor_from_map(output, name);
                assert!(!tensor.is_null(), "the replay returned no {name}");
                let host = rt.copy_tensor_to_host(&tensor);
                assert!(!host.is_null(), "{name} did not copy to the host");
            }
            self.readbacks += 1;
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    impl CaptureTarget for ReadbackCaptor {
        fn stage(&mut self, _: &mut dyn RuntimeBridge, _: &ReadyBatch) {}

        fn capture(&mut self, _: &mut dyn RuntimeBridge, _: u64, id: u64) -> TensorMapHandle {
            TensorMapHandle::test_sentinel(u32::try_from(id).expect("small id"))
        }

        fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) {}
    }

    /// The sweep reads the replayed outputs back, outside the timed window,
    /// and a replay miss runs no readback.
    #[test]
    fn the_sweep_reads_the_replayed_outputs_back_outside_the_window() {
        let artifact = ladder_artifact();
        let mut rt = FakeBridge::new().with_execute_recording();
        let kv = cache(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, Some(5));
        let plan = runner.decode_plan();
        // The decoder the served step's SpecForward holds: the fake's three
        // outputs plus a real store kept from `next_draft_probs`.
        let spec = crate::artifact::spec_decode::SpecDecoder::fake_sampled(7, 4);
        let mut target = ReadbackCaptor { readbacks: 0, spec };
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        // The outputs the readback reads, as `serve_spec` installs them:
        // the lookups and metadata the blocking reads need.
        for (name, id) in [("output0", 9_100), ("output1", 9_101), ("output2", 9_102)] {
            rt.set_map_lookup(name, id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Int64,
                    num_elements: 4,
                    data: [0i64; 4].into_iter().flat_map(i64::to_ne_bytes).collect(),
                },
            );
        }
        // The store's output: one row per batch row, 4 bytes each.
        rt.set_map_lookup("next_draft_probs", 9_103);
        rt.set_tensor_meta(
            9_103,
            FakeTensorMeta {
                dtype: Dtype::Float32,
                num_elements: 4,
                data: vec![0u8; 16],
            },
        );

        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: 2,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 15,
        };
        let probes = runner.captured_cost_probes();
        let mut measure =
            replay_measure(&mut runner, &kv, &mut rt, &mut target, sweep.timing_reserve);
        let costs = run(&probes, &sweep, &mut measure);
        drop(measure);

        // Four timed probes, one rung per cell at the clamp, folding into
        // four entries: 16 readbacks, one per successful replay.
        let timed_entries = costs
            .iter()
            .filter(|cost| cost.step_time_s.is_some())
            .count();
        assert_eq!(timed_entries, 4, "four timed entries: {costs:?}");
        assert_eq!(
            target.readbacks, 16,
            "one readback per replay, warmup and timed both"
        );
        assert_eq!(
            rt.copy_tensor_to_host_calls(),
            96,
            "three spec reads and three blocking reads per readback"
        );
        // One distribution keep per replay, warmup and timed both.
        let keeps = rt
            .alloc_calls()
            .into_iter()
            .filter(|alloc| alloc.name == "_draft_probs")
            .count();
        assert_eq!(keeps, 16, "one distribution keep per replay");
        // Each readback pays 50 ms after the end event, so no recorded
        // median reaches it.
        for cost in &costs {
            if let Some(seconds) = cost.step_time_s {
                assert!(
                    seconds < 0.05,
                    "width {} rows {} timed {seconds}s, covering the readback's 50 ms",
                    cost.width,
                    cost.rows
                );
            }
        }
        // The claim machinery is untouched: every claim released.
        assert_eq!(
            kv.cache().stats().seated,
            0,
            "every timing claim is released"
        );
    }

    /// The registry's `assert_distinct_timing_pages` (engine-rt executor.rs),
    /// re-pointed at the sweep's replay and made replica-aware: every page a
    /// timing replay reads is a real, distinct page — never the null page,
    /// never a repeat within its replica's pool — as a served step's
    /// attention reads one cached page per row. A page id names a page of
    /// one replica's pool, so rows on different replicas may repeat an id
    /// without sharing memory; the batch's DP splits name each replica's
    /// rows. (The registry's own assert needs no split: its timing tests
    /// run one replica.)
    fn assert_distinct_timing_pages(
        replay: &engine_core::ready_batch::KVClassInputs,
        splits: &[usize],
        page_size: usize,
        reserve: usize,
    ) {
        assert_eq!(
            replay.lookup_table.len(),
            replay.cache_lengths.len() * replay.lut_width
        );
        let rows: Vec<&[u32]> = replay.lookup_table.chunks_exact(replay.lut_width).collect();
        // Each replica's rows are one page namespace; a batch a single
        // replica serves carries no splits.
        let namespaces: Vec<(usize, usize)> = if splits.is_empty() {
            vec![(0, rows.len())]
        } else {
            splits
                .windows(2)
                .map(|bounds| (bounds[0], bounds[1]))
                .collect()
        };
        assert_eq!(
            namespaces
                .iter()
                .map(|&(start, end)| end - start)
                .sum::<usize>(),
            rows.len(),
            "the splits cover every row"
        );
        let mut rows = rows.into_iter();
        for (start, end) in namespaces {
            let mut pages = HashSet::new();
            for (&cached, row) in replay.cache_lengths[start..end].iter().zip(rows.by_ref()) {
                let extent = (cached as usize + reserve + 1).div_ceil(page_size);
                for &page in &row[..extent] {
                    assert_ne!(page, 0, "a cost replay reads real pages");
                    assert!(pages.insert(page), "a cost replay repeats page {page}");
                }
            }
        }
    }

    /// The capture target that records each staged batch's verify width, KV
    /// class inputs, DP splits, and the requests seated while it staged —
    /// the registry's `WarmupRecorder` replay log re-pointed at the sweep's
    /// closure seam.
    struct RecordingCaptor {
        /// Every staged verify batch, in stage order: its width, its first
        /// class's KV inputs, its DP splits, and the requests seated when it
        /// staged.
        replays: Vec<(
            usize,
            engine_core::ready_batch::KVClassInputs,
            Vec<usize>,
            u64,
        )>,
        /// The pool whose seated count each staging records.
        cache: engine_kv::UnifiedKvCache,
    }

    impl ShapeTarget for RecordingCaptor {
        fn stage_at_shape(&mut self, _: Option<crate::artifact::planned_input_set::ShapeRecords>) {}
    }

    impl CaptureTarget for RecordingCaptor {
        fn stage(&mut self, _: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
            if let SpecStepPlan::Verify { k } = batch.spec_plan {
                self.replays.push((
                    k,
                    batch.kv_inputs.class0().clone(),
                    batch.data_parallel_splits.iter().copied().collect(),
                    self.cache.stats().seated,
                ));
            }
        }

        fn capture(&mut self, _: &mut dyn RuntimeBridge, _: u64, id: u64) -> TensorMapHandle {
            TensorMapHandle::test_sentinel(u32::try_from(id).expect("small id"))
        }

        fn replay(&mut self, _: &mut dyn RuntimeBridge, _: u64, _: u64) {}
    }

    /// The sweep's timing replay claims real verify rows with distinct pages
    /// — the registry's timing substrate (engine-rt `time_captured_step`
    /// times a minted graph on distinct pages to match served attention
    /// reads) ported to the artifact route: each entry's replays read real
    /// pages, the claim holds them while the entry times, and no claim
    /// outlives the sweep. A timing on the null page reads one cached page
    /// for every row, under-measuring the width-independent step and biasing
    /// the cost table toward narrow widths, worst at long context.
    #[test]
    fn the_timing_replay_claims_real_distinct_pages() {
        let artifact = ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, Some(5));
        let plan = runner.decode_plan();
        let mut target = RecordingCaptor {
            replays: Vec::new(),
            cache: kv.cache().clone(),
        };
        runner.warmup(&mut rt, &mut target, &kv, &plan);
        target.replays.clear();

        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: 2,
            cost_context_length: 400,
            max_seq_len: 512,
            plan_max_seq_len: 512,
            timing_reserve: 15,
        };
        let probes = runner.captured_cost_probes();
        let mut measure =
            replay_measure(&mut runner, &kv, &mut rt, &mut target, sweep.timing_reserve);
        let costs = run(&probes, &sweep, &mut measure);
        drop(measure);

        // The fold the first test pins: every at-or-above-floor entry timed,
        // the below-floor rows record `None`.
        let entry = |width, rows| {
            costs
                .iter()
                .find(|cost| cost.width == width && cost.rows == rows)
                .unwrap_or_else(|| panic!("no entry for width {width} rows {rows}"))
                .step_time_s
                .is_some()
        };
        for (width, rows) in [(1, 2), (3, 2), (5, 2), (7, 2)] {
            assert!(entry(width, rows), "width {width} timed: {costs:?}");
        }
        for (width, rows) in [(5, 1), (7, 1)] {
            assert!(!entry(width, rows), "below-floor rows stay untimed");
        }

        // Four timed cells, one rung each (the clamp), one warmup and
        // three timed replays each: 16 staged replays.
        assert_eq!(
            target.replays.len(),
            16,
            "one warmup and three replays per timed cell"
        );
        for &(width, ref replay, ref splits, seated) in &target.replays {
            // Every page a timing replay reads is real and distinct within its replica's
            // pool, over the registry assert's extent: cached tokens plus the query.
            assert_distinct_timing_pages(replay, splits, artifact.kv_cache.page_size, width);
            // The claim holds the entry's rows — every replica's — while it
            // times, as the registry's device-wait hook proves its claims.
            assert_eq!(
                seated, 4,
                "the claim holds the entry's rows on both replicas"
            );
        }
        // The sweep released every claim: nothing stays seated.
        assert_eq!(
            kv.cache().stats().seated,
            0,
            "every timing claim is released"
        );
    }

    /// The boot derives the sweep's knobs from the artifact: the ladder's
    /// presence and floor, the default cost context length (the artifact
    /// records none), the engine's and the pool's max sequence lengths, and
    /// the write room a timing replay leaves — the drafts it verifies plus
    /// the reach of the drafter that wrote them, as the registry's
    /// `timing_reserve`.
    #[test]
    fn the_boot_derives_the_sweep_knobs_from_the_artifact() {
        let ladder = ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = cache(&ladder, &mut rt);
        let speculation = Speculation {
            enabled: true,
            k: 7,
            block_reach: 8,
            ..Speculation::default()
        };
        let sweep = crate::artifact::boot::verify_cost_sweep(
            &ladder.engine_config,
            &speculation,
            kv.cache(),
            ladder.engine_config.max_length,
            &crate::artifact::boot::default_test_settings(),
        );
        assert!(sweep.adaptive, "the artifact records a ladder");
        assert_eq!(sweep.floor, 2, "the ladder's floor");
        assert_eq!(
            sweep.cost_context_length, DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH,
            "the default cost context length"
        );
        assert_eq!(sweep.max_seq_len, 512, "the engine's max length");
        assert_eq!(sweep.plan_max_seq_len, 512, "the pool's max length");
        assert_eq!(
            sweep.timing_reserve, 15,
            "the drafts plus the drafter's reach"
        );

        // An artifact without the ladder keys: the sweep never runs, so a
        // ladderless boot serves exactly as it did before.
        let plain = artifact(2, 4, 512);
        let mut rt = FakeBridge::new();
        let kv = cache(&plain, &mut rt);
        let sweep = crate::artifact::boot::verify_cost_sweep(
            &plain.engine_config,
            &Speculation::default(),
            kv.cache(),
            plain.engine_config.max_length,
            &crate::artifact::boot::default_test_settings(),
        );
        assert!(!sweep.adaptive, "the artifact records no ladder");
        assert_eq!(sweep.floor, 1);
        assert_eq!(sweep.timing_reserve, 0, "nothing speculates");
    }

    /// The cost-context knob threads from the boot's `Settings` into the sweep, else the default
    /// 8192, as the registry's `Config::adaptive_cost_context_length` (the artifact records none).
    #[test]
    fn the_sweep_reads_the_settings_cost_context_length() {
        let ladder = ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = cache(&ladder, &mut rt);
        let speculation = Speculation {
            enabled: true,
            k: 7,
            block_reach: 8,
            ..Speculation::default()
        };
        let mut settings = crate::artifact::boot::default_test_settings();
        settings.cost_context_length = Some(400);
        let sweep = crate::artifact::boot::verify_cost_sweep(
            &ladder.engine_config,
            &speculation,
            kv.cache(),
            ladder.engine_config.max_length,
            &settings,
        );
        assert_eq!(sweep.cost_context_length, 400, "the knob's value");

        // The flag-less boot keeps the default cost length.
        settings.cost_context_length = None;
        let sweep = crate::artifact::boot::verify_cost_sweep(
            &ladder.engine_config,
            &speculation,
            kv.cache(),
            ladder.engine_config.max_length,
            &settings,
        );
        assert_eq!(
            sweep.cost_context_length, DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH,
            "the default cost context length"
        );
    }

    /// A boot whose replays timed no narrow width warns and names it, and a
    /// fully timed boot does not — the boot's own untimed-widths logging,
    /// cloning the registry's `a_boot_without_a_timed_narrow_width_warns`
    /// (engine-sched scheduler.rs:14288-14303) at the boot's log: the
    /// untimed width is named, not silent.
    #[test]
    fn a_boot_without_a_timed_narrow_width_warns() {
        // The registry precedent's ladder: the candidates [1, 5] at K = 5.
        let mut ladder = artifact(2, 4, 512);
        let spec = ladder
            .engine_config
            .speculative
            .as_mut()
            .expect("speculative");
        spec.adaptive_verify_widths = Some(vec![1, 5]);
        let cost = |width, rows| CapturedVerifyCost {
            width,
            rows,
            cache_length: 64,
            step_time_s: Some(1.0),
        };
        // Only the widest timed: the narrow candidate is named.
        let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
            crate::artifact::boot::log_untimed_verify_widths(&ladder.engine_config, &[cost(5, 8)]);
        });
        assert!(
            logs.contains("no boot replay timed these adaptive widths")
                && logs.contains("untimed=[1]"),
            "{logs}"
        );
        // Every candidate timed: no warning.
        let logs = engine_core::test_logs::captured_logs(tracing::Level::WARN, || {
            crate::artifact::boot::log_untimed_verify_widths(
                &ladder.engine_config,
                &[cost(1, 8), cost(5, 8)],
            );
        });
        assert!(!logs.contains("no boot replay timed"), "{logs}");
    }

    /// The boot logs the captured-cost table the sweep left in the
    /// executor's storage — the table the driver's seam hands the
    /// scheduler, which no log carried before: one line per (width, rows)
    /// entry, its cost length and seconds, in the stable format the
    /// campaign's sweep raw-median determinism check greps.
    #[test]
    fn the_boot_logs_the_captured_cost_table() {
        let mut ladder = artifact(2, 4, 512);
        let spec = ladder
            .engine_config
            .speculative
            .as_mut()
            .expect("speculative");
        spec.adaptive_verify_widths = Some(vec![1, 5]);
        let costs = [
            CapturedVerifyCost {
                width: 1,
                rows: 8,
                cache_length: 64,
                step_time_s: Some(0.1),
            },
            CapturedVerifyCost {
                width: 5,
                rows: 8,
                cache_length: 64,
                step_time_s: None,
            },
        ];
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            crate::artifact::boot::log_captured_verify_costs(&ladder.engine_config, &costs);
        });
        assert!(
            logs.contains("adaptive verify cost table"),
            "the table's headline: {logs}"
        );
        assert!(
            logs.contains("width=1 rows=8 cost_length=64 step_time_s=0.1")
                && logs.contains("width=5 rows=8 cost_length=64 step_time_s=\"untimed\""),
            "each entry's width, rows, cost length, and seconds: {logs}"
        );
        // A ladderless boot sweeps nothing: no table, no line.
        let plain = artifact(2, 4, 512);
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            crate::artifact::boot::log_captured_verify_costs(&plain.engine_config, &costs);
        });
        assert!(
            !logs.contains("adaptive verify cost table"),
            "a ladderless boot logs no table: {logs}"
        );
    }

    /// The deployed `DSpine` layout: one device, 64 seats, the per-row ladder
    /// 4/8/15 at K = 15, a block drafter that reads 15 query rows per
    /// request, and 256-token pages. The layers and max length are trimmed to
    /// fit the fixture's host arena; neither moves a capture length.
    fn a_per_row_ladder_artifact() -> engine_core::pipeline_artifact::PipelineArtifact {
        use engine_core::pipeline_artifact::{
            DraftProposal, EngineSpeculativeConfig, KVCache, KVCacheLayout, Proposer, test_support,
        };
        let mut engine = test_support::engine();
        engine.max_batch_size = 16;
        engine.max_length = 1_024;
        engine.capture.max_batch_size = 16;
        engine.capture.host_inputs = test_support::captured_host_inputs();
        engine.parallel.dp = 1;
        engine.parallel.tp = 1;
        engine.parallel.ep = 1;
        engine.speculative = Some(EngineSpeculativeConfig {
            speculative_method: "dspine".into(),
            num_speculative_tokens: 15,
            draft_query_len: 15,
            proposer: Proposer::Block,
            verify_widths: vec![4, 8, 15],
            mixed_verify_width: None,
            draft_proposal: DraftProposal::Argmax,
            acceptance_mode: None,
            reasoning_parser: None,
            verify_takes_prefill_rows: false,
            verify_commits_long_rows: false,
            successor_replay: false,
            per_row_verify: true,
            adaptive_verify_widths: Some(vec![4, 8, 15]),
            adaptive_verify_min_batch_size: Some(2),
            drafter_checkpoint: false,
            synthetic_acceptance_length: None,
        });
        // 4 KV heads of 256 at 256-token pages, one layer per cache.
        let page_bytes = 2 * 256 * 4 * 256 * 2;
        let mut target = test_support::mha("target", 1);
        target.n_kv_heads = 4;
        target.head_dim = 256;
        target.v_head_dim = Some(256);
        target.slots_per_page = 256;
        target.leaves[0].bytes_per_page = page_bytes;
        target.speculative_method = Some("dspine".into());
        target.num_draft_tokens = 15;
        let mut draft = target.clone();
        draft.name = "draft".into();
        draft.leaves[0].leaf_id = "draft.full_group".into();
        let kv_cache = KVCacheLayout {
            page_size: 256,
            caches: vec![KVCache::Mha(target), KVCache::Mha(draft)],
        };
        test_support::artifact_with(
            "per-row-ladder",
            &[("spec_decoder", b"spec")],
            engine,
            kv_cache,
        )
    }

    /// The deployed `DSpine` ladder times every width at one positive cache
    /// length, so the widths' costs are comparable.
    #[test]
    fn a_per_row_ladder_times_at_one_positive_shared_length() {
        let artifact = a_per_row_ladder_artifact();
        let mut rt = FakeBridge::new();
        let kv = cache(&artifact, &mut rt);
        let mut runner = ladder_runner(&artifact, &kv, None);
        let plan = runner.decode_plan();
        let mut target = Captor;
        runner.warmup(&mut rt, &mut target, &kv, &plan);

        let spec = artifact.engine_config.speculative.as_ref().expect("spec");
        let sweep = VerifyCostSweep {
            adaptive: true,
            floor: spec.adaptive_verify_min_batch_size.unwrap_or(1),
            cost_context_length: DEFAULT_ADAPTIVE_COST_CONTEXT_LENGTH,
            max_seq_len: artifact.engine_config.max_length,
            plan_max_seq_len: kv.cache().plan().max_seq_len as usize,
            timing_reserve: 0,
        };
        let fake = FakeMeasurer::default();
        let mut measure = |width, at, cache_length| fake.measure(width, at, cache_length);
        let costs = run(&runner.captured_cost_probes(), &sweep, &mut measure);

        let rows = 16;
        let timed: Vec<_> = (costs.iter())
            .filter(|cost| cost.rows == rows && cost.step_time_s.is_some())
            .collect();
        let widths: std::collections::BTreeSet<usize> =
            timed.iter().map(|cost| cost.width).collect();
        assert_eq!(
            widths,
            std::collections::BTreeSet::from([4, 8, 15]),
            "every ladder width times at {rows} rows: {costs:?}"
        );
        let lengths: std::collections::BTreeSet<usize> =
            timed.iter().map(|cost| cost.cache_length).collect();
        assert_eq!(lengths.len(), 1, "one shared length: {lengths:?}");
        assert!(lengths.iter().all(|&length| length > 0), "{lengths:?}");
    }
}
