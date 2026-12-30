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
// NOTE: this build script is only invoked by `cargo`, not by Bazel.
// `pyo3_extension` injects the equivalent linker flags via its toolchain,
// so under `bazel build` this file is unused. It is kept so that
// `cargo build -p tokenizer-pyo3` still produces a working cdylib for
// local dev / non-Bazel consumers.
fn main() {
    // Tells the linker that Python C-API symbols are resolved at import time
    // by the embedding interpreter (no-op on Linux; `-undefined dynamic_lookup`
    // on macOS). Mirrors dkv-connector-pyo3/build.rs.
    pyo3_build_config::add_extension_module_link_args();
}
