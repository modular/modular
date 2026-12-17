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
//! Expert-parallel load balancing (EPLB): the JSON configuration `gen_mef
//! --eplb-config` and `engine-cli --eplb-config` share. See
//! `max/mach/docs/expert-parallelism.md`.

mod collector;
mod config;
mod files;
mod gate;
mod spec;
mod tally;

pub use collector::{
    CollectorError, LayerView, LoadCollector, LoadReading, LoadWindow, RowView, StatsView,
    WindowUpdate, WindowView,
};
pub use config::{
    ApplyConfig, DebugConfig, EplbConfig, EplbConfigError, ExportConfig, GateConfig,
    InitialPlacement, MAX_REPLICAS_LIMIT, PlacementSource, Rebalance, Report, RuntimeConfig,
};
pub use engine_eplb::BatchMix;
pub use files::{
    EplbFileError, FILE_VERSION, PLACEMENT_FORMAT, PlacementFile, STATS_FORMAT, StatsFile,
};
pub use gate::{ALLOW_LIST, AllowRow, EplbCompatibilityError};
pub use spec::{EplbSpec, EplbSpecError, SPEC_FORMAT, SPEC_VERSION, eplb_spec_path};
pub use tally::{ExpertLoadShape, expert_load_from_sidecar};
