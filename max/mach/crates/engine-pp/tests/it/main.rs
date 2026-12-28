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

#[path = "../coordinator_test.rs"]
mod coordinator_test;
#[path = "../rendezvous_test.rs"]
mod rendezvous_test;
#[path = "../worker_test.rs"]
mod worker_test;
