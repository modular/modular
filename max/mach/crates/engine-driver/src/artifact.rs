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
//! Serves a pipeline artifact from its own records: [`boot`] builds every
//! part the engine runs on from the artifact, the checkpoint and the
//! deployment's flags, and [`ModelExecutor`] runs the artifact's graphs. The
//! legacy boot's registry, `Config` and `ModelParams` stay out (`clippy.toml`).

// The crate root allows these for the engine loop; the artifact path keeps
// them, as it did as a crate of its own.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::used_underscore_binding,
    clippy::too_many_lines,
    clippy::disallowed_types
)]

mod block_diffusion;
mod boot;
mod capture;
mod checkpoint;
mod decoder_plan;
mod executor;
mod forward;
mod model;
mod planned_input_set;
mod spec_decode;
pub mod stage;
mod static_buffers;
#[cfg(test)]
mod test_fixtures;
mod verify_cost_sweep;
mod vision;
mod weight_census;

pub use boot::{Images, KvTier, MixedVerify, Settings, boot, simulated_scheduler};
pub use executor::ModelExecutor;
pub use model::Model;
