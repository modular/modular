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

#[path = "../async_token_stream_test.rs"]
mod async_token_stream_test;
#[path = "../minimax_h3_packing_test.rs"]
mod minimax_h3_packing_test;
#[path = "../minimax_h3_rope_test.rs"]
mod minimax_h3_rope_test;
#[path = "../mrope_test.rs"]
mod mrope_test;
#[path = "../multimodal_merge_test.rs"]
mod multimodal_merge_test;
#[path = "../ready_batch_test.rs"]
mod ready_batch_test;
#[path = "../request_test.rs"]
mod request_test;

#[path = "../safetensors_test.rs"]
mod safetensors_test;
