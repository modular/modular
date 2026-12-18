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
//! The crate's integration tests, as one Cargo test binary.
//!
//! Each `tests/*.rs` file would be a crate of its own, linking the whole
//! dependency graph again; one binary links it once. nextest still runs every
//! test in a process of its own. The files stay at `tests/*.rs` because Bazel
//! still builds each one as its own crate.
//!
//! Files that set environment variables the runtime reads stay Cargo targets
//! of their own (see Cargo.toml), because plain `cargo test` runs every test
//! of a binary in one process. A test that reads metrics installs
//! `engine_telemetry::test_scope::TestTelemetry` instead.

#![allow(
    clippy::duplicate_mod,
    reason = "each file declares its own `mod common;` so that it also builds as a crate of \
              its own under Bazel"
)]

#[path = "../diffusion_av_executor_fake_bridge_test.rs"]
mod diffusion_av_executor_fake_bridge_test;
#[path = "../diffusion_executor_fake_bridge_test.rs"]
mod diffusion_executor_fake_bridge_test;
#[path = "../h3_stub_av_gpu_test.rs"]
mod h3_stub_av_gpu_test;
#[path = "../planned_vision_encoder_test.rs"]
mod planned_vision_encoder_test;
#[path = "../submodel_output_info_test.rs"]
mod submodel_output_info_test;
#[path = "../vision_preprocess_bench.rs"]
mod vision_preprocess_bench;
