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
//! Cumulative counts of non-normal stream terminations (DISTINF-200).

use engine_telemetry::metrics::{StreamTerminationReason, record_stream_termination};

/// [`record`](Self::record) bumps the scheduler-local count and emits
/// `max.stream.termination_count{reason}` together, so the test-observable
/// mirror cannot drift from the metric operators page on.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TerminationCounters {
    backpressure: u64,
    closed: u64,
    cancelled: u64,
    numerical: u64,
    grammar_enforcement_failed: u64,
    kv_admission_exhausted: u64,
    kv_recompute_deadline: u64,
}

impl TerminationCounters {
    pub(crate) fn record(&mut self, reason: StreamTerminationReason) {
        *match reason {
            StreamTerminationReason::Backpressure => &mut self.backpressure,
            StreamTerminationReason::Closed => &mut self.closed,
            StreamTerminationReason::Cancelled => &mut self.cancelled,
            StreamTerminationReason::Numerical => &mut self.numerical,
            StreamTerminationReason::GrammarEnforcementFailed => {
                &mut self.grammar_enforcement_failed
            }
            StreamTerminationReason::KvAdmissionExhausted => &mut self.kv_admission_exhausted,
            StreamTerminationReason::KvRecomputeDeadline => &mut self.kv_recompute_deadline,
        } += 1;
        record_stream_termination(reason);
    }

    #[must_use]
    pub const fn count(&self, reason: StreamTerminationReason) -> u64 {
        match reason {
            StreamTerminationReason::Backpressure => self.backpressure,
            StreamTerminationReason::Closed => self.closed,
            StreamTerminationReason::Cancelled => self.cancelled,
            StreamTerminationReason::Numerical => self.numerical,
            StreamTerminationReason::GrammarEnforcementFailed => self.grammar_enforcement_failed,
            StreamTerminationReason::KvAdmissionExhausted => self.kv_admission_exhausted,
            StreamTerminationReason::KvRecomputeDeadline => self.kv_recompute_deadline,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_reason_counts_independently() {
        let mut c = TerminationCounters::default();
        c.record(StreamTerminationReason::Cancelled);
        c.record(StreamTerminationReason::Cancelled);
        c.record(StreamTerminationReason::Numerical);
        c.record(StreamTerminationReason::KvAdmissionExhausted);
        for _ in 0..3 {
            c.record(StreamTerminationReason::KvRecomputeDeadline);
        }
        assert_eq!(c.count(StreamTerminationReason::Cancelled), 2);
        assert_eq!(c.count(StreamTerminationReason::Numerical), 1);
        assert_eq!(c.count(StreamTerminationReason::KvAdmissionExhausted), 1);
        assert_eq!(c.count(StreamTerminationReason::KvRecomputeDeadline), 3);
        assert_eq!(c.count(StreamTerminationReason::Backpressure), 0);
        assert_eq!(c.count(StreamTerminationReason::Closed), 0);
    }
}
