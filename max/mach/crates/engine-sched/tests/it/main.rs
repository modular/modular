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
//! that reads metrics or phase totals installs
//! `engine_telemetry::test_scope::TestTelemetry` for a private registry and
//! recorder. Files that read the process's heap counters or set environment
//! variables stay Cargo targets of their own (see Cargo.toml).

#![allow(
    clippy::duplicate_mod,
    reason = "each test module includes its own copy of the shared test helpers"
)]

#[path = "../activate_bench.rs"]
mod activate_bench;
#[path = "../cold_warm_prefix_step_parity_test.rs"]
mod cold_warm_prefix_step_parity_test;
#[path = "../construct_count_test.rs"]
mod construct_count_test;
#[path = "../construct_phases_test.rs"]
mod construct_phases_test;
#[path = "../decode_step_bench.rs"]
mod decode_step_bench;
#[path = "../default_scheduling_policy_test.rs"]
mod default_scheduling_policy_test;
#[path = "../dkv_peer_writeback_metrics_test.rs"]
mod dkv_peer_writeback_metrics_test;
#[path = "../extend_oom_unified_test.rs"]
mod extend_oom_unified_test;
#[path = "../formatspec_seam_test.rs"]
mod formatspec_seam_test;
#[path = "../formatspec_xgrammar_test.rs"]
mod formatspec_xgrammar_test;
#[path = "../grammar_step_bench.rs"]
mod grammar_step_bench;
#[path = "../grammar_value_entry_masks.rs"]
mod grammar_value_entry_masks;
#[path = "../incremental_output_reserve_test.rs"]
mod incremental_output_reserve_test;
#[path = "../kv_reserve_metrics_test.rs"]
mod kv_reserve_metrics_test;
#[path = "../long_chat_step_bench.rs"]
mod long_chat_step_bench;
#[path = "../prefix_cache_load_metrics_test.rs"]
mod prefix_cache_load_metrics_test;
#[path = "../prefix_hit_reporting_test.rs"]
mod prefix_hit_reporting_test;
#[path = "../request_prefix_coverage_test.rs"]
mod request_prefix_coverage_test;
#[path = "../requests_test.rs"]
mod requests_test;
#[path = "../spec_executed_width_metrics_test.rs"]
mod spec_executed_width_metrics_test;
#[path = "../unified_kv_metrics_test.rs"]
mod unified_kv_metrics_test;
#[path = "../vocab_fingerprint_test.rs"]
mod vocab_fingerprint_test;
