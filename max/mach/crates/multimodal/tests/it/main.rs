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
//! still builds each of them as its own crate.

#[path = "../lfm2_vl_layout_parity.rs"]
mod lfm2_vl_layout_parity;
#[path = "../m3_presentation.rs"]
mod m3_presentation;
#[path = "../minimax_m3_max_parity.rs"]
mod minimax_m3_max_parity;
#[path = "../qwen3_5_max_parity.rs"]
mod qwen3_5_max_parity;
#[path = "../vision_config_roundtrip.rs"]
mod vision_config_roundtrip;
