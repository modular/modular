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
//! The lookup tables the scheduler's steps carry, kept for the next step to
//! write over ([`UnifiedKvCache::build_steps`](crate::UnifiedKvCache::build_steps)).
//!
//! A batch carries every paged leaf's table twice, in each replica's step and
//! in each group's concatenation, and a table is `rows * lut_width` with
//! `lut_width` following the context bound: at a 1M-token bound and 128 rows,
//! 50 MB a step, while the rows' pages fill about an eighth of it. Built
//! fresh, every step zeroes, copies and faults in all of it. Instead the
//! cache keeps each set it hands out, and once every batch holding a set has
//! dropped, writes the next step's tables over it: a row rewrites its page
//! columns and zeroes what the row it overwrites held past them, so a step
//! costs its rows' pages.

use std::{collections::VecDeque, sync::Arc};

use engine_core::{KvStepInputs, ready_batch::LookupTable};

use crate::pool::LeafId;

/// Sets kept: the batch being built, one in flight and one awaiting its
/// commit under an overlapped engine, and a spare. A set a holder keeps past
/// that is let go, and the next step builds a new one.
const KEPT: usize = 4;

/// The tables of one built batch, each with its row extents: how many
/// leading columns of each row may be nonzero (every column past that is
/// zero).
#[derive(Default)]
pub(crate) struct StepTables {
    /// Per replica, in replica order.
    pub steps: Vec<Arc<KvStepInputs>>,
    /// Per replica: the extents of its step's lookup tables, by leaf.
    pub step_extents: Vec<Vec<(LeafId, Vec<u32>)>>,
    /// Per KV group, in group order.
    pub tables: Vec<LookupTable>,
    /// Per KV group: the extents of its table.
    pub table_extents: Vec<Vec<u32>>,
}

impl StepTables {
    /// No batch holds any of these tables any more.
    fn is_free(&mut self) -> bool {
        self.steps.iter_mut().all(|s| Arc::get_mut(s).is_some())
            && self.tables.iter_mut().all(|t| t.unshared_mut().is_some())
    }
}

#[derive(Default)]
pub(crate) struct StepReuse {
    kept: VecDeque<StepTables>,
}

impl StepReuse {
    /// A kept set no batch holds, or a new empty one.
    pub fn take(&mut self) -> StepTables {
        self.kept
            .iter_mut()
            .position(StepTables::is_free)
            .and_then(|i| self.kept.remove(i))
            .unwrap_or_default()
    }

    /// Keep `tables` for a later step, letting go of the oldest set past
    /// [`KEPT`].
    pub fn keep(&mut self, tables: StepTables) {
        self.kept.push_back(tables);
        if self.kept.len() > KEPT {
            self.kept.pop_front();
        }
    }
}
