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
//! Registry boot only: delete this file with the model-registry boot.
//!
//! A model-registry executor may run a step inside `launch` instead of
//! launching it behind the step in flight. The overlap loop then retires the
//! step in flight around it. A pipeline artifact's executor launches every
//! step on its chain, so its loop (`Settings::registry_sync` off) never
//! comes here.

use engine_core::{LaunchedBatch, ReadyBatch};

use super::{EngineLoop, SharedExecutor};

impl SharedExecutor {
    fn launches_prefill_async(&self, batch: &ReadyBatch) -> bool {
        self.exec
            .lock()
            .expect("executor mutex poisoned")
            .as_ref()
            .is_some_and(|e| e.launches_prefill_async(batch))
    }

    fn prestage_kv_ops(&self, batch: &mut ReadyBatch) {
        self.with(|exec, rt| exec.prestage_kv_ops(rt, batch));
    }
}

impl EngineLoop {
    /// Tells the scheduler that `launched` ran inside its launch: it left no
    /// device output to feed its rows from, so they wait for its commit.
    pub(super) fn registry_note_launch(&mut self, launched: &LaunchedBatch) {
        if self.settings.registry_sync && launched.is_synchronous() {
            self.sched.note_launch_ran_synchronously();
        }
    }

    /// Retires and commits `prev` before the next launch where the registry
    /// boot needs it.
    ///
    /// With `next` unset (before the construct): `prev` ran synchronously, so
    /// it has finished on the device and commits now, letting its rows rejoin
    /// the next step and its tokens go out before that step launches.
    ///
    /// With `next` set (after the construct): `next` is a prefill, or on a spec
    /// engine a decode the scheduler left without drafts, that the executor
    /// runs synchronously (`launches_prefill_async` is false), or that it
    /// launches asynchronously while `prev` still holds its inputs. Launching a
    /// synchronous step first gains nothing: the stream runs `prev` before it
    /// and the step blocks the loop until it has run, so it only defers
    /// `prev`'s commit by the whole step (measured on gemma-4-31B at c=64,
    /// TTFT p99 up 30-40%). A step sharing a row with `prev` is never drained
    /// before: the scheduler builds one only when a chain feeds those rows,
    /// and withdraws any other construct that would re-dispatch an in-flight
    /// row.
    pub(super) fn registry_drain(
        &mut self,
        prev: &mut Option<LaunchedBatch>,
        next: Option<&mut ReadyBatch>,
    ) {
        if !self.settings.registry_sync {
            return;
        }
        let Some(batch) = next else {
            if !prev.as_ref().is_some_and(LaunchedBatch::is_synchronous) {
                return;
            }
            let prev_batch = prev.take().expect("checked above");
            let (outcome, _) = self.drain(prev_batch, "synchronous step retire");
            self.stats.sync_prev_retires += 1;
            self.commit_retired(outcome);
            return;
        };
        let Some(prev_ref) = prev.as_ref() else {
            return;
        };
        let launches_async = self.exec.launches_prefill_async(batch);
        let eager_spec_decode = self.settings.spec
            && batch.is_decode()
            && batch.spec_draft_tokens.is_none()
            && !launches_async;
        let launches_behind_prev = launches_async && prev_ref.inputs_released();
        if (!batch.is_decode() || eager_spec_decode)
            && !batch.shares_a_row_with(&prev_ref.batch)
            && !launches_behind_prev
        {
            let prev_batch = prev.take().expect("checked above");
            self.exec.prestage_kv_ops(batch);
            let site = if eager_spec_decode {
                "before eager decode drain"
            } else {
                "before prefill drain"
            };
            let (outcome, dt) = self.drain(prev_batch, site);
            if eager_spec_decode {
                self.stats.eager_drain_us += dt;
            } else {
                self.stats.prefill_drain_us += dt;
            }
            self.commit_retired(outcome);
        }
    }
}
