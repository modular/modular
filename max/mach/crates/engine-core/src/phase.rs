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
//! Scoped host-time accounting, tied to the profiler range of the same name.
//!
//! One guard does both jobs: it opens the vendor annotation range an external
//! profiler shows and it times the region into the shared recorder. Keeping
//! them in one place is what guarantees the `nsys` range name and the digest
//! key never drift apart — the vocabulary in [`engine_telemetry::phase`] is the
//! single source for both.
//!
//! Use [`phase!`](crate::phase) for a region whose host time should be
//! accounted, and [`scope!`](crate::scope) for a container that merely brackets
//! other phases.
//!
//! A leaf opened inside another accounted phase on the same thread is carved
//! out of it: the enclosing phase records only its own time, so the leaves
//! still partition the loop. That is what a device wait needs — a spec
//! adapter's launch and retire block on the device in the middle of host work,
//! and counting both would bill every wait twice, once as the blocking
//! `exec.gpu_wait` and once as the non-blocking phase around it.
//!
//! Only leaves carve. A detail opened inside another detail stays inside it:
//! the outer detail's total contains the inner one, so a report reads a
//! detail's children off it by dot depth instead of summing both.

use std::{
    cell::RefCell,
    time::{Duration, Instant},
};

pub use engine_telemetry::phase::{
    Kind, Phase, PhaseAggregate, SCHED_CONSTRUCT_PARTS, snapshot, total_ns,
};

use crate::nvtx;

/// Times its scope into the phase recorder and holds the matching profiler
/// range open. A [`Kind::Scope`] phase opens the range but records no time.
#[must_use = "the guard must be held for the duration of the phase"]
pub struct PhaseScope {
    phase: Phase,
    start: Instant,
    /// This guard's entry in [`OPEN`], or `None` for a scope.
    frame: Option<u64>,
    _range: nvtx::Range,
    /// Held for a warmup phase, so everything the warmup path runs — including
    /// leaves and details it opens without their parents — records nothing.
    _unrecorded: Option<engine_telemetry::phase::Suppressed>,
}

/// An accounted phase still open on this thread.
struct Frame {
    id: u64,
    kind: Kind,
    /// Time the leaves nested in this phase have taken so far.
    carved: Duration,
}

thread_local! {
    /// Accounted phases open on this thread, innermost last.
    static OPEN: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    static NEXT_FRAME: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn now() -> Instant {
    #[cfg(test)]
    if let Some(now) = tests::CLOCK.with(std::cell::Cell::get) {
        return now;
    }
    Instant::now()
}

impl PhaseScope {
    pub fn new(phase: Phase) -> Self {
        let kind = phase.kind();
        let frame = (kind != Kind::Scope).then(|| {
            let id = NEXT_FRAME.with(|n| {
                let id = n.get();
                n.set(id.wrapping_add(1));
                id
            });
            OPEN.with(|open| {
                open.borrow_mut().push(Frame {
                    id,
                    kind,
                    carved: Duration::ZERO,
                });
            });
            id
        });
        Self {
            phase,
            start: now(),
            frame,
            _range: nvtx::Range::new(phase.cname(), phase.color()),
            _unrecorded: phase
                .suppresses_recording()
                .then(engine_telemetry::phase::suppress),
        }
    }
}

impl Drop for PhaseScope {
    fn drop(&mut self) {
        let elapsed = now().duration_since(self.start);
        let carved = self.frame.map_or(Duration::ZERO, |id| {
            OPEN.with(|open| {
                let mut open = open.borrow_mut();
                // Guards usually drop innermost first, but an explicit `drop`
                // can close an outer one early, so find this one by id.
                let Some(at) = open.iter().rposition(|f| f.id == id) else {
                    return Duration::ZERO;
                };
                let frame = open.remove(at);
                if frame.kind == Kind::Leaf {
                    // Carve this leaf's whole span out of every phase that
                    // encloses it, up to and including the nearest leaf: past
                    // that leaf, its own span already contains this one.
                    for outer in open[..at].iter_mut().rev() {
                        outer.carved += elapsed;
                        if outer.kind == Kind::Leaf {
                            break;
                        }
                    }
                }
                frame.carved
            })
        });
        // `record` ignores scopes, so the branch stays here rather than being
        // duplicated at every call site.
        engine_telemetry::phase::record(self.phase, elapsed.saturating_sub(carved));
    }
}

/// Open an accounted phase for the enclosing scope.
///
/// ```ignore
/// phase!(Phase::ExecBuildInputs);
/// ```
#[macro_export]
macro_rules! phase {
    ($phase:expr) => {
        let _phase_scope = $crate::phase::PhaseScope::new($phase);
    };
}

/// Open a container range for the enclosing scope. Emits the profiler range but
/// records no time, because a container overlaps the phases inside it.
///
/// A warmup scope additionally suppresses recording for its duration — see
/// [`Phase::suppresses_recording`].
///
/// ```ignore
/// scope!(Phase::ExecExecute);
/// ```
#[macro_export]
macro_rules! scope {
    ($phase:expr) => {
        debug_assert_eq!(
            $phase.kind(),
            $crate::phase::Kind::Scope,
            "scope! is for containers; use phase! for an accounted region"
        );
        let _phase_scope = $crate::phase::PhaseScope::new($phase);
    };
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, thread::LocalKey};

    use super::*;

    thread_local! {
        pub(super) static CLOCK: Cell<Option<Instant>> = const { Cell::new(None) };
    }

    struct TestClock(&'static LocalKey<Cell<Option<Instant>>>);

    impl TestClock {
        fn new() -> Self {
            CLOCK.with(|clock| {
                assert!(clock.get().is_none(), "test clocks must not nest");
                clock.set(Some(Instant::now()));
            });
            Self(&CLOCK)
        }

        fn advance(&self, elapsed: Duration) {
            self.0
                .with(|clock| clock.set(Some(clock.get().expect("test clock is set") + elapsed)));
        }
    }

    impl Drop for TestClock {
        fn drop(&mut self) {
            self.0.with(|clock| clock.set(None));
        }
    }

    /// Shares the process-global recorder with `engine-telemetry`'s own tests,
    /// but those live in a different crate and therefore a different binary, so
    /// only same-crate tests need serializing here.
    static RECORDER: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A warmup scope has to suppress recording by opening it, not by the call
    /// site remembering a second guard — a test that installs the guard itself
    /// would stay green if the production wiring were removed.
    #[test]
    fn opening_a_warmup_scope_records_nothing_and_recording_resumes_after() {
        let _guard = RECORDER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let count = |phases: &[PhaseAggregate], p: Phase| {
            phases.iter().find(|a| a.phase == p).map_or(0, |a| a.count)
        };
        let before = count(&snapshot(), Phase::ExecH2dTokens);

        for warmup in [Phase::CaptureWarmup, Phase::SamplerWarmup] {
            assert!(
                warmup.suppresses_recording(),
                "{warmup} is a warmup scope and must suppress"
            );
            {
                scope!(warmup);
                // Exactly what a warmup path does: a detail whose parent leaf
                // never opens.
                phase!(Phase::ExecH2dTokens);
            }
        }
        assert_eq!(
            count(&snapshot(), Phase::ExecH2dTokens),
            before,
            "a warmup scope must leave the recorder untouched"
        );

        {
            phase!(Phase::ExecH2dTokens);
        }
        assert_eq!(
            count(&snapshot(), Phase::ExecH2dTokens),
            before + 1,
            "recording must resume once the warmup scope has dropped"
        );
    }

    fn total(p: Phase) -> Duration {
        Duration::from_nanos(
            snapshot()
                .iter()
                .find(|a| a.phase == p)
                .map_or(0, |a| a.total_ns),
        )
    }

    /// An enclosing leaf records only its own time before and after its child.
    #[test]
    fn a_leaf_nested_in_a_leaf_is_carved_out_of_it() {
        let _guard = RECORDER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let clock = TestClock::new();
        let wait = Duration::from_millis(30);
        let own = Duration::from_millis(7);
        let (launch0, wait0) = (total(Phase::ExecLaunch), total(Phase::ExecGpuWait));
        {
            phase!(Phase::ExecLaunch);
            clock.advance(own);
            {
                phase!(Phase::ExecGpuWait);
                clock.advance(wait);
            }
            clock.advance(own);
        }
        assert_eq!(total(Phase::ExecGpuWait).saturating_sub(wait0), wait);
        assert_eq!(total(Phase::ExecLaunch).saturating_sub(launch0), own * 2);
    }

    /// A detail between the two leaves loses the wait too, or it would exceed
    /// its parent.
    #[test]
    fn a_leaf_inside_a_detail_is_carved_out_of_the_detail_and_its_leaf() {
        let _guard = RECORDER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let clock = TestClock::new();
        let wait = Duration::from_millis(30);
        let own = Duration::from_millis(7);
        let launch0 = total(Phase::ExecLaunch);
        let stage0 = total(Phase::ExecSpecStage);
        let wait0 = total(Phase::ExecGpuWait);
        {
            phase!(Phase::ExecLaunch);
            clock.advance(own);
            {
                phase!(Phase::ExecSpecStage);
                clock.advance(own);
                {
                    phase!(Phase::ExecGpuWait);
                    clock.advance(wait);
                }
                clock.advance(own);
            }
            clock.advance(own);
        }
        assert_eq!(total(Phase::ExecGpuWait).saturating_sub(wait0), wait);
        assert_eq!(total(Phase::ExecSpecStage).saturating_sub(stage0), own * 2);
        assert_eq!(total(Phase::ExecLaunch).saturating_sub(launch0), own * 4);
    }

    /// Only the nearest enclosing leaf loses a nested leaf's span; the leaf
    /// around that one already lost it with the middle leaf's whole span.
    #[test]
    fn a_doubly_nested_leaf_is_carved_once() {
        let _guard = RECORDER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let clock = TestClock::new();
        let inner = Duration::from_millis(30);
        let middle_own = Duration::from_millis(15);
        let outer_own = Duration::from_millis(7);
        let outer0 = total(Phase::ExecRetire);
        let middle0 = total(Phase::SpecParseOutput);
        let inner0 = total(Phase::ExecGpuWait);
        {
            phase!(Phase::ExecRetire);
            clock.advance(outer_own);
            {
                phase!(Phase::SpecParseOutput);
                clock.advance(middle_own);
                {
                    phase!(Phase::ExecGpuWait);
                    clock.advance(inner);
                }
                clock.advance(middle_own);
            }
            clock.advance(outer_own);
        }
        assert_eq!(total(Phase::ExecGpuWait).saturating_sub(inner0), inner);
        assert_eq!(
            total(Phase::SpecParseOutput).saturating_sub(middle0),
            middle_own * 2
        );
        assert_eq!(
            total(Phase::ExecRetire).saturating_sub(outer0),
            outer_own * 2
        );
    }

    /// Closing an outer guard early, as the executor's retire does before it
    /// blocks, leaves the inner one recording its full span.
    #[test]
    fn an_outer_guard_dropped_first_leaves_the_inner_one_whole() {
        let _guard = RECORDER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let clock = TestClock::new();
        let own = Duration::from_millis(7);
        let wait = Duration::from_millis(20);
        let outer0 = total(Phase::ExecRetire);
        let wait0 = total(Phase::ExecGpuWait);
        let outer = PhaseScope::new(Phase::ExecRetire);
        clock.advance(own);
        let inner = PhaseScope::new(Phase::ExecGpuWait);
        clock.advance(own);
        drop(outer);
        clock.advance(wait);
        drop(inner);
        assert_eq!(total(Phase::ExecRetire).saturating_sub(outer0), own * 2);
        assert_eq!(total(Phase::ExecGpuWait).saturating_sub(wait0), own + wait);
        OPEN.with(|open| assert!(open.borrow().is_empty(), "every frame must close"));
    }

    #[test]
    fn an_accounted_phase_records_time_and_a_scope_does_not() {
        let _guard = RECORDER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let before = snapshot()
            .iter()
            .find(|a| a.phase == Phase::SchedGrammarMask)
            .map_or(0, |a| a.count);

        let elapsed0 = total(Phase::SchedGrammarMask);
        {
            phase!(Phase::SchedGrammarMask);
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        {
            scope!(Phase::ExecExecute);
        }

        let after = snapshot();
        let leaf = after
            .iter()
            .find(|a| a.phase == Phase::SchedGrammarMask)
            .expect("the accounted phase must appear");
        assert_eq!(leaf.count, before + 1);
        assert!(
            total(Phase::SchedGrammarMask) > elapsed0,
            "an accounted phase must record real time"
        );
        assert!(
            !after.iter().any(|a| a.phase == Phase::ExecExecute),
            "a container must not be timed; it overlaps the phases inside it"
        );
    }
}
