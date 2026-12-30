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

//! The xgrammar grammar backend, behind the `xgrammar-ffi` feature: with it off
//! the crate exposes no backend and a cargo build needs no C++ toolchain.
//!
//! Every contract method forwards to xgrammar; the wrapper keeps no grammar
//! state of its own.

#[cfg(feature = "xgrammar-ffi")]
mod ffi;
#[cfg(any(test, feature = "test-util"))]
pub mod test_util;

#[cfg(feature = "xgrammar-ffi")]
pub use ffi::{XgrammarBackend, XgrammarMatcher};
