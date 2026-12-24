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
//! Links bazel's shim for the cargo build of `xgrammar-ffi`.
//!
//! Bazel owns xgrammar and never runs this file: it compiles the shim and
//! `@xgrammar` as `cc_library` targets and links them directly. This exists only
//! for a cargo consumer — mach's workspace is compiled by cargo, not rules_rust —
//! so one bazel-owned xgrammar serves the whole repo. Build the shim first, with
//! `bazel build //formatspec/crates/formatspec-xgrammar:formatspec_xgrammar_shim`.

use std::path::{Path, PathBuf};

/// Bazel's shared-library target name, so `lib<name>.{so,dylib}`.
const SHIM_LIB: &str = "formatspec_xgrammar_shim";

fn main() {
    println!("cargo:rerun-if-env-changed=FORMATSPEC_XGRAMMAR_SHIM_LIB_DIR");

    if std::env::var("CARGO_FEATURE_XGRAMMAR_FFI").is_err() {
        return;
    }

    link(&shim_dir());
}

/// The directory holding bazel's shim library.
///
/// # Panics
///
/// When no such library is there. Compiling xgrammar here instead would be a
/// second build of it, with its own copy of the hidden-visibility flags that keep
/// this backend from merging with the one inside `max._core` — so a missing shim
/// is an error that names the command to run, not a fallback.
fn shim_dir() -> PathBuf {
    let dir = match std::env::var("FORMATSPEC_XGRAMMAR_SHIM_LIB_DIR") {
        Ok(dir) => PathBuf::from(dir),
        // Where `bazel build` leaves it, reached the way mach's own native deps
        // are: walk up to the monorepo root and look under bazel-bin.
        Err(_) => monorepo_root().join("bazel-bin/formatspec/crates/formatspec-xgrammar"),
    };
    assert!(
        lib_path(&dir).is_some(),
        "no lib{SHIM_LIB}.so or .dylib under {}. Build it with `bazel build \
         //formatspec/crates/formatspec-xgrammar:{SHIM_LIB}`.",
        dir.display()
    );
    dir
}

/// The monorepo root above this crate, identified by its bazel module file.
///
/// # Panics
///
/// When there is none, since the shim is only ever found relative to it.
fn monorepo_root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .ancestors()
        .find(|dir| dir.join("MODULE.bazel").is_file())
        .map(Path::to_path_buf)
        .expect("no MODULE.bazel above this crate")
}

fn lib_path(dir: &Path) -> Option<PathBuf> {
    ["so", "dylib"]
        .iter()
        .map(|ext| dir.join(format!("lib{SHIM_LIB}.{ext}")))
        .find(|lib| lib.is_file())
}

/// Link bazel's shim, which already carries xgrammar's objects and its own C++
/// runtime. The rpath is absolute so a test binary loads it wherever cargo put
/// the binary.
fn link(dir: &Path) {
    // Watch the library itself, not the sources cargo can see. Bazel owns
    // xgrammar and the shim, so a rebuild there changes this file while every
    // cargo-visible input stays byte-identical. Without this, cargo keeps the
    // previous link and the tests exercise the old grammar, which reads exactly
    // like a passing run.
    if let Some(lib) = lib_path(dir) {
        println!("cargo:rerun-if-changed={}", lib.display());
    }
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib={SHIM_LIB}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
}
