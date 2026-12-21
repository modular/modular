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
//! Builds every model's graph inputs from the input trees its pipeline
//! artifact records, without per-model code. See
//! `max/mach/docs/batch-processor.md`.
//!
//! [`tree`] builds a graph's input or output tree, [`fields`] is the one
//! table of what each group kind holds, [`derived_fields`] computes the
//! batch-context fields from request and scheduler state, and [`plan()`],
//! [`plan_unbounded`] and [`plan_outputs`] resolve a graph's input and output
//! trees into slots at load.

pub mod derived_fields;
pub mod fields;
pub mod plan;
pub mod tree;

pub use fields::{Field, Kind, LogitRows, Residency};
pub use plan::{
    Binding, Compute, Device, PlanError, Slot, plan, plan_on, plan_outputs, plan_outputs_on,
    plan_unbounded,
};
pub use tree::{Dim, Group, Item, Layout, Node, Tensor, TreeDef};
