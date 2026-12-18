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
//! Build-script helper for `engine-*` crates.
//!
//! Resolves the directories that hold `libmax.{dylib,so}` and the
//! `max-sys-internal` shim and emits an absolute rpath link arg for
//! each. Each downstream crate that transitively depends on `max-sys`
//! drops a one-line `build.rs` that calls [`emit_max_rpath`]:
//!
//! ```rust,ignore
//! fn main() {
//!     engine_build_helper::emit_max_rpath();
//! }
//! ```
//!
//! `engine-rt`, the one crate that reads the Mojo JIT library paths, also
//! calls [`emit_mojo_jit_lib_paths`].
//!
//! Rpaths are absolute so they survive a custom `CARGO_TARGET_DIR` (CI caches,
//! sandbox dirs), which `@executable_path`-relative offsets do not.

use std::{
    env,
    path::{Path, PathBuf},
};

/// Emit absolute rpath link args for the native libraries an engine binary
/// dyld-loads: `libmax`, the `max-sys-internal` shim, the profiler shim, and
/// the `formatspec_xgrammar_shim`. Honors `MAX_DEV_ROOT`,
/// `MAX_SYS_INTERNAL_SHIM_LIB_DIR`, and `FORMATSPEC_XGRAMMAR_SHIM_LIB_DIR`.
///
/// Each rpath is emitted here, from the crate being linked, because a
/// dependency's own `rustc-link-arg` does not reach a downstream binary.
pub fn emit_max_rpath() {
    println!("cargo:rerun-if-env-changed=MAX_DEV_ROOT");
    println!("cargo:rerun-if-env-changed=MAX_SYS_INTERNAL_SHIM_LIB_DIR");
    println!("cargo:rerun-if-env-changed=FORMATSPEC_XGRAMMAR_SHIM_LIB_DIR");

    let libmax_dir = resolve_libmax_dir();
    let shim_dir = resolve_shim_dir();

    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", libmax_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", shim_dir.display());
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        resolve_grammar_shim_dir().display()
    );

    // The profiler tool-annotation shim is dlopen'ed by soname (max-profiler
    // crate), never linked, so it needs its bazel-bin dir on the runpath for
    // the dev layout. MAX_DEV_ROOT layouts stage it beside libmax, which the
    // rpath above already covers.
    if env::var("MAX_DEV_ROOT").is_err() {
        let profiler_shim_dir = monorepo_root().join("bazel-bin/max/internal/profiler");
        println!(
            "cargo:rustc-link-arg=-Wl,-rpath,{}",
            profiler_shim_dir.display()
        );
    }

    // libAsyncRTMojoBindings.so is a direct DT_NEEDED of every engine binary
    // (pinned ahead of the shim by max-sys-internal so its MLRT Driver
    // definitions win ELF interposition over the shim's bundled copy); its
    // bazel solib dir must be on the runpath.
    let solib_dir = solib_dir(&shim_dir);
    let mlrt_solib_dir = solib_dir.join("_UMLRT");
    if mlrt_solib_dir.join("libAsyncRTMojoBindings.so").is_file() {
        let dir = mlrt_solib_dir.canonicalize().unwrap_or(mlrt_solib_dir);
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
}

/// Bakes `MACH_MOJO_COMPILERRT_PATH` and `MACH_MOJO_MGPRT_PATH` for
/// `engine-rt`, the only crate that reads them.
///
/// A host-JIT MEF init block (e.g. MiniMax-M3's mixed-quant init) builds a
/// `KGEN::ExecutionEngine` that needs `compiler_rt` and `mgprt`. A cargo process
/// has no bazel runfiles, so the `package_root` of `MojoConfig` is empty and
/// these resolve to bogus /lib paths. The runtime resolves them beside the
/// actually-loaded libmax first (see `engine-rt`'s `ensure_mojo_jit_lib_paths`);
/// these baked build-tree paths are only its fallback for the bazel dev layout,
/// where the libs live in solib subdirs rather than beside libmax.
///
/// The paths are baked whether or not the libs exist yet, and through the
/// `bazel-bin` symlink as the libmax rpath is, so they follow the same bazel
/// config as the loaded libmax. The runtime uses them only when both files
/// exist, so nothing here watches them: a watched path that does not exist
/// reruns this script on every build, and a watched directory is scanned in
/// full.
pub fn emit_mojo_jit_lib_paths() {
    println!("cargo:rerun-if-env-changed=MAX_SYS_INTERNAL_SHIM_LIB_DIR");
    let solib_dir = solib_dir(&resolve_shim_dir());
    println!(
        "cargo:rustc-env=MACH_MOJO_COMPILERRT_PATH={}",
        solib_dir
            .join("_UMojo/libKGENCompilerRTShared.so")
            .display()
    );
    println!(
        "cargo:rustc-env=MACH_MOJO_MGPRT_PATH={}",
        solib_dir.join("_UGraphCompiler/libMGPRT.so").display()
    );
}

/// Bazel's solib tree for the build that holds `shim_dir`.
fn solib_dir(shim_dir: &Path) -> PathBuf {
    shim_dir.join("../../../..").join(bazel_solib_dir_name())
}

/// Bazel names its solib tree `_solib_<cpu>`, and its `x86_64` cpu is `k8`.
fn bazel_solib_dir_name() -> String {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let cpu = if arch == "x86_64" {
        "k8"
    } else {
        arch.as_str()
    };
    format!("_solib_{cpu}")
}

fn resolve_libmax_dir() -> PathBuf {
    if let Ok(root) = env::var("MAX_DEV_ROOT") {
        return PathBuf::from(root).join("lib");
    }
    monorepo_root().join("bazel-bin/max/lib/max_license")
}

fn resolve_shim_dir() -> PathBuf {
    if let Ok(dir) = env::var("MAX_SYS_INTERNAL_SHIM_LIB_DIR") {
        return PathBuf::from(dir);
    }
    monorepo_root().join("bazel-bin/max/mach/crates/max-sys-internal")
}

fn resolve_grammar_shim_dir() -> PathBuf {
    if let Ok(dir) = env::var("FORMATSPEC_XGRAMMAR_SHIM_LIB_DIR") {
        return PathBuf::from(dir);
    }
    monorepo_root().join("bazel-bin/formatspec/crates/formatspec-xgrammar")
}

fn monorepo_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    walk_up(&manifest_dir).expect("engine-build-helper: could not locate the modular monorepo root")
}

fn walk_up(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        if ancestor.join("max/include/max/c/common.h").is_file()
            && ancestor.join("MODULE.bazel").is_file()
        {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}
