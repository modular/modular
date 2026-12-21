//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Runtime-loaded Rust bindings to the MAX driver C API (`DriverCAPI.h`).
//!
//! The library is opened with `dlopen` rather than linked, so crates that
//! depend on this build with plain `cargo` and no GPU toolkit or Bazel driver
//! library present.
//!
//! [`loader`] finds the library (`MAX_DRIVER_LIB`, already-loaded `libmax.so`,
//! or `libmax_driver_capi.so`) and resolves its entry points, [`sys`] declares
//! those entry points exactly as `MLRT/include/MLRT/Driver/CAPI/DriverCAPI.h`
//! does, and [`handles`] wraps the driver's opaque handles so each one is
//! released exactly once.

pub mod error;
pub mod handles;
pub mod loader;
pub mod sys;
