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
//! Scheduling layer: `RequestManager`, scheduling policies, `Scheduler`.
//!
//! T8 lands [`RequestManager`]. T9 lands [`DefaultSchedulingPolicy`]
//! (the value types `SchedulingState` / `RequestView` / `PrefillEntry`
//! / `SchedulingDecision` already live in `engine-core` because the
//! request manager builds them). T10 lands the
//! [`Scheduler`] as a literal port of the C++ scheduler with pipeline
//! depth = 1; the depth>1 fix from m1 plan §3 is deferred to the
//! post-port task `eng-cde`.

pub mod adaptive_width;
mod clock;
mod decode_seats;
pub mod default_scheduling_policy;
pub mod formatspec_vocab;
pub mod grammar_cache;
pub mod grammar_counters;
mod live_cost;
pub mod prefix_defer;
pub mod request_manager;
pub mod requests;
pub mod scheduler;
pub mod spec_budget;
pub mod spec_calibrator;
pub mod terminations;
mod watchdog;

pub use clock::{Clock, SystemClock};
pub use default_scheduling_policy::{
    DefaultSchedulingConfig, DefaultSchedulingPolicy, PrefillStrategy,
};
pub use grammar_cache::{GrammarCache, Readiness};
pub use grammar_counters::GrammarCounters;
pub use request_manager::{PreemptMode, RequestManager};
pub use requests::Requests;
pub use scheduler::{
    Decoder, Grammar, RegistryOverlap, Scheduler, SchedulerConfig, SpecAcceptanceCounters,
    grammar_cache_for, grammar_cache_with_budget, grammar_eos_tokens, vocab_fingerprint,
};
pub use terminations::TerminationCounters;

#[cfg(test)]
mod test_allocations {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };

    thread_local! {
        static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
    }

    struct CountingAllocator;

    // SAFETY: All requests go to System with the original layout.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCATIONS.try_with(|count| {
                if let Some(n) = count.get() {
                    count.set(Some(n.saturating_add(1)));
                }
            });
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) };
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    pub(crate) fn count_allocations(f: impl FnOnce()) -> usize {
        ALLOCATIONS.with(|count| {
            assert_eq!(count.replace(Some(0)), None);
            f();
            count.replace(None).expect("allocation count is armed")
        })
    }
}
