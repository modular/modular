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
//! Plain `cargo test` runs every test of a binary in one process, and the
//! metrics registry, phase recorder and digest inputs are process globals. A
//! test that asserts on them installs `engine_telemetry::test_scope::TestTelemetry`
//! first, which gives its thread a private copy of all of them.

#![allow(
    clippy::duplicate_mod,
    reason = "each test module includes its own copy of the shared test helpers"
)]

#[path = "../batch_completion_test.rs"]
mod batch_completion_test;
#[path = "../batch_histogram_buckets_test.rs"]
mod batch_histogram_buckets_test;
#[path = "../batch_throughput_test.rs"]
mod batch_throughput_test;
#[path = "../client_disconnect_metrics_test.rs"]
mod client_disconnect_metrics_test;
#[path = "../digest_process_window_test.rs"]
mod digest_process_window_test;
#[path = "../dkv_connector_metrics_test.rs"]
mod dkv_connector_metrics_test;
#[path = "../dkv_tier_attach_test.rs"]
mod dkv_tier_attach_test;
#[path = "../gpu_ingest_test.rs"]
mod gpu_ingest_test;
#[path = "../grammar_mask_metrics_test.rs"]
mod grammar_mask_metrics_test;
#[path = "../grammar_metrics_test.rs"]
mod grammar_metrics_test;
#[path = "../graph_capture_test.rs"]
mod graph_capture_test;
#[path = "../import_refusal_metrics_test.rs"]
mod import_refusal_metrics_test;
#[path = "../inter_token_latency_test.rs"]
mod inter_token_latency_test;
#[path = "../kv_admission_series_test.rs"]
mod kv_admission_series_test;
#[path = "../media_metrics_test.rs"]
mod media_metrics_test;
#[path = "../modality_finish_count_test.rs"]
mod modality_finish_count_test;
#[path = "../phase_metrics_detail_test.rs"]
mod phase_metrics_detail_test;
#[path = "../phase_metrics_leaf_test.rs"]
mod phase_metrics_leaf_test;
#[path = "../phase_metrics_test.rs"]
mod phase_metrics_test;
#[path = "../pipeline_admission_test.rs"]
mod pipeline_admission_test;
#[path = "../pipeline_prefill_test.rs"]
mod pipeline_prefill_test;
#[path = "../prefix_cache_tier_test.rs"]
mod prefix_cache_tier_test;
#[path = "../prefix_defer_test.rs"]
mod prefix_defer_test;
#[path = "../request_output_metrics_test.rs"]
mod request_output_metrics_test;
#[path = "../spec_width_metrics_test.rs"]
mod spec_width_metrics_test;
#[path = "../tier_load_pages_test.rs"]
mod tier_load_pages_test;
#[path = "../vision_metrics_test.rs"]
mod vision_metrics_test;
