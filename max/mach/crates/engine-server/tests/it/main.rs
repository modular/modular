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
//! for a registry of its own.

#[path = "../audio_video_rejection_metrics_test.rs"]
mod audio_video_rejection_metrics_test;
#[path = "../client_disconnect_metrics_test.rs"]
mod client_disconnect_metrics_test;
#[path = "../grpc_integration.rs"]
mod grpc_integration;
#[path = "../live_engine_parity.rs"]
mod live_engine_parity;
#[path = "../live_pipeline_serving.rs"]
mod live_pipeline_serving;
#[path = "../live_prompt_set.rs"]
mod live_prompt_set;
#[path = "../media_ingress_metrics_test.rs"]
mod media_ingress_metrics_test;
#[path = "../output_budget_metrics_test.rs"]
mod output_budget_metrics_test;
#[path = "../pipeline_load.rs"]
mod pipeline_load;
#[path = "../reservation_outcome_test.rs"]
mod reservation_outcome_test;
