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
//! Engine profiler ranges via the MAX tool-annotation shim.
//!
//! Thin façade over the `max-profiler` crate, which resolves
//! `libmax_profiler_shim.so` at runtime and emits NVTX on NVIDIA (nsys) or
//! roctx on AMD (rocprof). Replaces the previous direct `dlopen` of
//! `libnvToolsExt`: same RAII [`Range`], same [`color`] palette, same
//! [`nvtx_range!`](crate::nvtx_range) macro, but vendor-neutral and
//! MAX-owned.
//!
//! The shim is additionally gated by `MODULAR_ENABLE_PROFILING` /
//! [`set_enabled`]; the engine force-enables at construction (see
//! `engine-driver`) to preserve the old always-on-when-a-tool-can-see-them
//! behavior of these ranges.
//!
//! Color scheme:
//! - Engine     — blue shades (`0xFF66CCFF`, `0xFF88DDFF`)
//! - Executor   — orange/yellow shades (`0xFFFF8800`, `0xFFFFAA33`, `0xFFFFCC66`)
//! - Scheduler  — green shades (`0xFF00AA44`, `0xFF00DD66`)
//! - Sampler    — purple shades (`0xFF8844CC`)
//! - Spec       — teal shades (`0xFF00CCAA`, `0xFF00AA88`, `0xFF33DDBB`, `0xFF008866`)
//! - KV cache   — magenta shades (`0xFFCC4488`)

pub use max_profiler::{Backend, Range, backend, color, set_enabled};

/// Open an NVTX range named `$name` (a `&CStr` literal) with `$color`. The
/// range pops when the surrounding scope ends.
///
/// ```ignore
/// nvtx_range!(c"Executor::execute", engine_core::nvtx::color::EXECUTOR_EXECUTE);
/// ```
#[macro_export]
macro_rules! nvtx_range {
    ($name:expr, $color:expr) => {
        let _nvtx_range = $crate::nvtx::Range::new($name, $color);
    };
}
