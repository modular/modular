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
//! Shims the crate's own tests read. They go once those tests reach the
//! fields directly.

use engine_core::request::RequestId;
use smallvec::SmallVec;

use super::{Scheduler, SpecAcceptanceCounters};
use crate::{GrammarCache, GrammarCounters, TerminationCounters};

impl Scheduler {
    /// Store the draft tokens a request verifies on its next spec step, in
    /// place of the drafter's. `false` (storing nothing) if `id` is not
    /// active.
    pub(super) fn set_spec_draft_tokens(
        &mut self,
        id: RequestId,
        draft_tokens: SmallVec<[i64; 4]>,
    ) -> bool {
        if self.requests.get_mut(id).is_none() {
            return false;
        }
        let state = (self.requests.state_mut(id).expect("running request"))
            .spec
            .get_or_insert_default();
        state.draft_tokens_to_verify = draft_tokens;
        // The stored scores describe the drafter's own proposals; a
        // replaced draft is not the token they scored, so the scores drop
        // with the replacement.
        state.confidence_scores = None;
        state.drafts_replaced = true;
        true
    }

    /// Serve a decoder that takes the M-RoPE position input, as an artifact
    /// boot does when the graph declares it.
    pub(crate) fn declare_position_ids_for_test(&mut self) {
        self.decoder.position_ids = true;
    }

    /// Serve a drafter whose draft loop writes `K - 1` positions past the
    /// verify, as an artifact boot does when its export sets
    /// `k_draft_reach`. 0 with speculation off.
    pub(super) fn set_k_draft_reach_for_test(&mut self) {
        let speculation = &mut self.config.speculation;
        speculation.k_draft_reach = if speculation.enabled {
            speculation.k.saturating_sub(1)
        } else {
            0
        };
        self.k_draft_reach = speculation.k_draft_reach;
        self.spec_draft_reach = speculation.draft_reach();
    }

    /// Replace the grammar cache, and everything derived from the old one:
    /// the fingerprint described another vocabulary, and a fresh cache
    /// restarts the generation counter at 0, so a kept park entry would read
    /// as current and skip the ask that starts the compile.
    pub(super) fn set_grammar_cache(&mut self, cache: Option<GrammarCache>) {
        self.install_grammar_cache(cache);
        self.grammar_vocab_fingerprint = None;
        self.grammar_park_generation.clear();
        self.grammar_evicted_since.clear();
    }

    /// Drain the incoming queue and compile every queued grammar blocking,
    /// so the next construct admits without spinning.
    pub(super) fn drain_pending_grammar_compiles(&mut self) {
        let Some(cache) = &self.grammar_cache else {
            return;
        };
        self.requests.drain_incoming();
        for (_, grammar) in self.requests.queued_request_grammars() {
            let _ = cache.compile_blocking(&grammar);
        }
    }

    pub(super) fn dp_replica_for_test(&self, id: RequestId) -> Option<usize> {
        self.dp_replicas.get(&id).copied()
    }

    pub(super) fn active_request_count(&self) -> usize {
        self.requests.active_request_count()
    }

    pub(super) fn grammar_counters(&self) -> GrammarCounters {
        self.grammar_counters
    }

    pub(super) fn terminations(&self) -> TerminationCounters {
        self.terminations
    }

    pub(super) fn free_kv_pages(&self) -> usize {
        self.unified_free_pages()
    }

    /// Plan every spec batch as a context step from here on.
    pub(super) fn force_spec_off_for_test(&mut self) {
        self.spec_off_for_test = true;
    }

    pub(super) fn spec_acceptance(&self) -> SpecAcceptanceCounters {
        self.spec_acceptance
    }

    pub(super) fn streamed_count(&self, id: RequestId) -> Option<usize> {
        self.requests.get(id).map(|req| req.streamed_count)
    }

    pub(super) fn spec_state_len(&self) -> usize {
        self.requests.states().filter(|s| s.spec.is_some()).count()
    }
}
