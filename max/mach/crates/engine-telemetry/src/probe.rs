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
//! Opt-in timers for the sub-steps of `sched.construct.claim`, and for a
//! PP stage's dKV tier calls.
//!
//! The phase registry only allows sibling details under a leaf (a detail never
//! encloses another), so a breakdown of one detail cannot be a phase. These
//! probes nest freely: each one accumulates its own total and call count, and
//! a probe may run inside another, so read the report as a tree, not a
//! partition.
//!
//! Off by default: [`time`] is then one relaxed load and a branch. Set
//! `MACH_CLAIM_PROBE=1` to arm them. [`maybe_report`], called once per batch
//! construction and once per PP stage tier call, logs one line per probe
//! every [`REPORT_INTERVAL`] at target
//! `engine::claim_probe`, with that interval's calls, total and mean, so run
//! with `RUST_LOG=...,engine::claim_probe=info`.

use std::{
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// How often [`maybe_report`] logs.
pub const REPORT_INTERVAL: Duration = Duration::from_secs(10);

macro_rules! probes {
    ($($variant:ident => $name:literal,)*) => {
        /// One timed sub-step of the claim path.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Probe {
            $($variant,)*
        }

        impl Probe {
            /// Every probe, in report order.
            pub const ALL: &'static [Probe] = &[$(Probe::$variant,)*];

            /// The name the report prints: a dotted path, so the nesting reads
            /// off it.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Probe::$variant => $name,)*
                }
            }
        }
    };
}

probes! {
    // The whole `sched.construct.claim` span, to size the rest against.
    Claim                  => "claim",
    // Parking a prefill request whose grammar is not compiled yet, or claiming
    // its compiled template.
    ClaimGrammarClaim      => "claim.grammar_claim",
    // `unified_claim_round`: admission of every queued prefill entry.
    ClaimRound             => "claim.round",
    // Copying the prompt and generated tokens into the admission's token
    // vector, and the media hash spans.
    AdmitTokens            => "claim.round.tokens",
    // `try_admit`: the prefix-page walk (one hash of the prompt's pages, or
    // none with its keys), the decode-reserve gate, page claims, eviction,
    // the load plan and, for a tier hit, the tier lookup (which hashes the
    // prompt again when the manager builds the query) and the load post
    // inside it.
    AdmitReserve           => "claim.round.admit_pages",
    // After a launch, before the engine thread waits on the step before it:
    // evicting cached pages ahead of the next tier load's landing pages.
    KvReclaimAhead         => "kv.reclaim_ahead",
    // The tier's lookup of one admission, from the leaf adapter in, and the
    // store call alone below it (the dKV connector, or the in-process tier).
    TierLookup             => "tier.lookup",
    TierStoreLookup        => "tier.lookup.store",
    // A lookup answered from the request's prefetch, waiting for it if it is
    // still in flight; and starting a prefetch (the query and the spawn).
    TierLookupPrefetched   => "tier.lookup.prefetched",
    TierPrefetch           => "tier.prefetch",
    // Planning and posting one admission's load, and the store's post alone.
    TierStartLoad          => "tier.start_load",
    TierStorePostLoad      => "tier.start_load.store_post",
    // Inside the dKV store, per leaf call: the wait for the replica's plane
    // mutex, then the connector work. These run on the dKV runtime's worker
    // as well as the engine thread, so they size a call but do not nest under
    // the engine-thread probes above.
    DkvPlaneLock           => "dkv.plane_lock",
    // A presence lookup: the connector lock, then the presence query itself.
    DkvLookupLock          => "dkv.lookup.connector_lock",
    DkvLookupPresence      => "dkv.lookup.presence",
    // A load post: the leased lookup (connector lock included), the connector
    // lock for the post, and `load_with_plan`.
    DkvLoadLease           => "dkv.load.lease",
    DkvLoadLock            => "dkv.load.connector_lock",
    DkvLoadPost            => "dkv.load.post",
    // Building a just-admitted request's `SequenceInfo`.
    ClaimSequenceInfo      => "claim.sequence_info",
    // Trimming the replay to the vision capacity, checking the media rows, and
    // pinning the request's images in the vision cache.
    ClaimVision            => "claim.vision",
    // Creating the grammar constraint from the cached compiled template.
    ClaimGrammarCreate     => "claim.grammar_create",
    // A PP stage's tier calls, per kind: the wait in the stage's control
    // queue until a thread took the call, then the time serving it. A stage
    // past the first is a process of its own with no metrics exporter, so it
    // reports through these.
    PpTierQueueLookup      => "pp.tier.queue.lookup",
    PpTierQueueLoad        => "pp.tier.queue.load",
    PpTierQueueSave        => "pp.tier.queue.save",
    PpTierQueuePoll        => "pp.tier.queue.poll",
    PpTierQueueTouch       => "pp.tier.queue.touch",
    PpTierQueueExport      => "pp.tier.queue.export",
    PpTierQueuePollExports => "pp.tier.queue.poll_exports",
    PpTierServeLookup      => "pp.tier.serve.lookup",
    PpTierServeLoad        => "pp.tier.serve.load",
    PpTierServeSave        => "pp.tier.serve.save",
    PpTierServePoll        => "pp.tier.serve.poll",
    PpTierServeTouch       => "pp.tier.serve.touch",
    PpTierServeExport      => "pp.tier.serve.export",
    PpTierServePollExports => "pp.tier.serve.poll_exports",
}

const COUNT: usize = Probe::ALL.len();

static TOTAL_NS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static CALLS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("MACH_CLAIM_PROBE").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// A running probe: records its elapsed time when dropped.
#[must_use = "a probe records when it is dropped"]
pub struct Timer {
    probe: Probe,
    start: Option<Instant>,
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            record(
                self.probe,
                u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
    }
}

/// Starts timing `probe`; a no-op unless `MACH_CLAIM_PROBE` is set.
pub fn time(probe: Probe) -> Timer {
    Timer {
        probe,
        start: enabled().then(Instant::now),
    }
}

/// Records `elapsed` against `probe`, for a span timed elsewhere; a no-op
/// unless `MACH_CLAIM_PROBE` is set.
pub fn record_elapsed(probe: Probe, elapsed: Duration) {
    if enabled() {
        record(probe, u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
    }
}

fn record(probe: Probe, ns: u64) {
    TOTAL_NS[probe as usize].fetch_add(ns, Ordering::Relaxed);
    CALLS[probe as usize].fetch_add(1, Ordering::Relaxed);
}

/// Each probe's `(calls, total ns)`.
type Counts = [(u64, u64); COUNT];

/// When the last report went out and what the probes read then.
struct Reporter {
    since: Instant,
    last: Counts,
}

static REPORTER: OnceLock<Mutex<Reporter>> = OnceLock::new();

/// The calls and time recorded since `last`, which it then replaces.
fn take_deltas(last: &mut Counts) -> Counts {
    let mut out = [(0, 0); COUNT];
    for (i, slot) in out.iter_mut().enumerate() {
        let now = (
            CALLS[i].load(Ordering::Relaxed),
            TOTAL_NS[i].load(Ordering::Relaxed),
        );
        *slot = (now.0 - last[i].0, now.1 - last[i].1);
        last[i] = now;
    }
    out
}

/// Every probe's `(probe, calls, total ns)` since the process started, for a
/// bench or test that prints its own breakdown.
#[must_use]
pub fn totals() -> Vec<(Probe, u64, u64)> {
    Probe::ALL
        .iter()
        .map(|p| {
            (
                *p,
                CALLS[*p as usize].load(Ordering::Relaxed),
                TOTAL_NS[*p as usize].load(Ordering::Relaxed),
            )
        })
        .collect()
}

/// Logs the probes' totals since the last report once per [`REPORT_INTERVAL`].
/// Cheap when it is not due; call it once per batch construction.
#[allow(clippy::cast_precision_loss)] // report figures, not accounting
pub fn maybe_report() {
    if !enabled() {
        return;
    }
    let state = REPORTER.get_or_init(|| {
        Mutex::new(Reporter {
            since: Instant::now(),
            last: [(0, 0); COUNT],
        })
    });
    let Ok(mut guard) = state.try_lock() else {
        return;
    };
    let window = guard.since.elapsed();
    if window < REPORT_INTERVAL {
        return;
    }
    guard.since = Instant::now();
    let deltas = take_deltas(&mut guard.last);
    let claim_ns = deltas[Probe::Claim as usize].1;
    for (probe, (calls, ns)) in Probe::ALL.iter().zip(deltas) {
        if calls == 0 {
            continue;
        }
        // A PP stage claims nothing; its tier probes have no claim to share.
        let share_of_claim_pct = if claim_ns == 0 {
            "n/a".to_owned()
        } else {
            format!("{:.1}", ns as f64 / claim_ns as f64 * 100.0)
        };
        tracing::info!(
            target: "engine::claim_probe",
            window_s = format!("{:.1}", window.as_secs_f64()),
            probe = probe.name(),
            calls,
            total_ms = format!("{:.1}", ns as f64 / 1e6),
            mean_us = format!("{:.1}", ns as f64 / calls as f64 / 1e3),
            share_of_claim_pct,
            "claim probe"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recorded_probe_shows_in_the_next_delta_and_not_the_one_after() {
        let mut last: Counts = [(0, 0); COUNT];
        take_deltas(&mut last);
        record(Probe::AdmitReserve, 1_500);
        record(Probe::AdmitReserve, 500);
        let first = take_deltas(&mut last);
        assert_eq!(first[Probe::AdmitReserve as usize], (2, 2_000));
        let second = take_deltas(&mut last);
        assert_eq!(second[Probe::AdmitReserve as usize], (0, 0));
    }

    #[test]
    fn every_probe_has_a_distinct_name_and_a_slot() {
        let mut names: Vec<&str> = Probe::ALL.iter().map(|p| p.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), COUNT);
        assert!(Probe::ALL.iter().enumerate().all(|(i, p)| *p as usize == i));
    }

    #[test]
    fn a_timer_started_while_disarmed_records_nothing() {
        // The test binary never sets MACH_CLAIM_PROBE.
        let mut last: Counts = [(0, 0); COUNT];
        take_deltas(&mut last);
        drop(time(Probe::ClaimVision));
        assert_eq!(take_deltas(&mut last)[Probe::ClaimVision as usize], (0, 0));
    }
}
