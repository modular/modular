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
//! Cargo and Bazel link these integration tests once per crate. Both nextest
//! and Bazel run each test in its own process.
//!
//! Plain `cargo test` runs all of these tests in one process, so a test that
//! reads metrics installs `engine_telemetry::test_scope::TestTelemetry` for a
//! registry of its own.

#[path = "../leaf_export.rs"]
mod leaf_export;
#[path = "../nixl_adapter.rs"]
mod nixl_adapter;
#[path = "../nixl_arena.rs"]
mod nixl_arena;
#[path = "../nixl_media.rs"]
mod nixl_media;
#[path = "../nixl_queue_depth.rs"]
mod nixl_queue_depth;
#[path = "../pipeline_contract.rs"]
mod pipeline_contract;
#[path = "../pipeline_dcp.rs"]
mod pipeline_dcp;
#[path = "../pipeline_draft_round_trip.rs"]
mod pipeline_draft_round_trip;
#[path = "../pipeline_import_reuse.rs"]
mod pipeline_import_reuse;
#[path = "../pipeline_round_trip.rs"]
mod pipeline_round_trip;
#[path = "../unified_gemma_round_trip.rs"]
mod unified_gemma_round_trip;
#[path = "../unified_two_engines.rs"]
mod unified_two_engines;
