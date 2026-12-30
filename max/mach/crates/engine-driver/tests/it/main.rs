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
//! Plain `cargo test` runs every test of a binary in one process, so a test
//! that reads metrics installs `engine_telemetry::test_scope::TestTelemetry`
//! for a registry of its own. The engine loop's thread inherits it.

#[path = "../diffusion_av_engine_test.rs"]
mod diffusion_av_engine_test;
#[path = "../diffusion_byte_gate.rs"]
mod diffusion_byte_gate;
#[path = "../diffusion_engine_test.rs"]
mod diffusion_engine_test;
#[path = "../engine_test.rs"]
mod engine_test;
#[path = "../overlap_correctness_test.rs"]
mod overlap_correctness_test;
#[path = "../overlap_error_path_test.rs"]
mod overlap_error_path_test;
#[path = "../pipeline_admission_test.rs"]
mod pipeline_admission_test;
#[path = "../pipeline_prefill_metrics_test.rs"]
mod pipeline_prefill_metrics_test;
#[path = "../pipeline_test.rs"]
mod pipeline_test;
#[path = "../unified_boot_test.rs"]
mod unified_boot_test;
