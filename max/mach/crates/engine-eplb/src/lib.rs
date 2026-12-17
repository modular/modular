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
//! `engine-eplb` — EPLB load statistics on the host.
//!
//! Each GPU keeps a running total of the tokens routed to each of its expert
//! slots, per `MoE` layer, that is never reset on device. Once per stat interval
//! the engine copies every GPU's totals to the host and pushes them here as
//! one reading; the [`Window`] differences consecutive readings into a row of
//! per-interval counts per (layer, physical slot) and keeps the last
//! `window_steps / stat_interval_steps` rows. A row is only meaningful with the
//! placement it was counted under, so each carries that placement's
//! generation; folding to logical experts uses that generation's `phy2log`.
//!
//! The crate has no engine or libmax dependency, so everything here runs under
//! plain `cargo test` with hand-made readings. See
//! `max/mach/docs/expert-parallelism.md`.

mod fold;
mod stage;
mod window;

pub use fold::{FoldError, LayerStats, Loads, Placement, Placements, Summary};
pub use stage::{StageError, StageLayout};
pub use window::{BatchMix, Row, TallyShape, Window, WindowError};
