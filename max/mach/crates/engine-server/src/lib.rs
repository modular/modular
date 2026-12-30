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
//! `engine-server` library target.
//!
//! Re-exports the public modules so that integration tests (in `tests/`) and
//! other crates can import [`health`], [`server`], and [`service`] without
//! depending on the binary entry-point in `main.rs`.

pub mod admin;
pub mod health;
mod instrumentation;
pub mod media;
pub mod server;
pub mod service;
