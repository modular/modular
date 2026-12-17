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
//! The clock the scheduler's *decisions* read.
//!
//! Two clocks run through the scheduler, and they are not interchangeable.
//!
//! - **Decision reads.** DP prefill holds, grant leases, recompute deadlines,
//!   grammar park timeouts, watchdog sweeps and preemption stamps decide what
//!   runs when, so an offline simulator must be able to drive them. They read
//!   [`Clock`], and production passes [`SystemClock`], so behavior is
//!   unchanged.
//! - **Telemetry reads.** Spans, histograms and log throttles measure real CPU
//!   time on purpose (how long a step actually took) and keep reading
//!   `Instant::now` directly. A virtual clock would falsify the measurement.
//!
//! [`Instant`] cannot be constructed from a number, so a virtual clock keeps
//! one real `Instant` as its epoch and answers `epoch + offset`. Virtual
//! durations then stay comparable against real `Instant`s already stamped on
//! requests.

use std::time::{Instant, SystemTime};

/// The clock the scheduler's decisions read. See the module docs for which
/// reads belong here and which stay on the system clock.
pub trait Clock: Send + Sync + std::fmt::Debug {
    /// The decision clock: DP prefill holds, leases, deadlines, stamps.
    fn now(&self) -> Instant;
    /// The wall clock a wire-visible deadline is stamped from, so a virtual
    /// clock can present a coherent instant to a peer.
    fn system_now(&self) -> SystemTime;
}

/// The production clock: both reads hit the host. Every existing constructor
/// defaults to it, so an engine built without an explicit clock behaves
/// exactly as before.
#[derive(Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn system_now(&self) -> SystemTime {
        SystemTime::now()
    }
}
