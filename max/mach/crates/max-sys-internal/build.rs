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
use std::{
    env,
    path::{Path, PathBuf},
};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=cpp/shim.h");
    println!("cargo:rerun-if-changed=cpp/shim.cpp");
    println!("cargo:rerun-if-changed=cpp/pp_transport.cpp");
    println!("cargo:rerun-if-changed=cpp/pp_transport.inc");
    println!("cargo:rerun-if-env-changed=MAX_DEV_ROOT");
    println!("cargo:rerun-if-env-changed=MAX_SYS_INTERNAL_SHIM_LIB_DIR");
    println!("cargo::rustc-check-cfg=cfg(mlrt_bindings_pin)");

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cpp_dir = manifest_dir.join("cpp");

    let (max_include_dir, libmax_dir) = resolve_max_paths();
    let shim_lib_dir = resolve_shim_lib_dir(&manifest_dir);

    // Only emit bindings for the `m_ext_*` shim surface. `M_*` C API types
    // are re-exported from `max-sys` so consumers see a single type identity
    // for `M_Device`, `M_AsyncTensor`, `M_Dtype`, etc., across both crates.
    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{}", cpp_dir.display()))
        .clang_arg(format!("-I{}", max_include_dir.display()))
        .allowlist_function("m_ext_.*")
        .blocklist_type("M_.*")
        .raw_line("use max_sys::*;")
        // Re-export max-sys types and functions so consumers see a unified
        // FFI surface from this crate alone.
        .raw_line("pub use max_sys;")
        .default_enum_style(bindgen::EnumVariation::Rust {
            non_exhaustive: false,
        })
        .derive_default(true)
        .layout_tests(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("bindgen failed to generate max-sys-internal shim bindings");

    let out_path = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("failed to write bindings.rs");

    // The shim bundles its own copy of the MLRT Driver code, and the process
    // also loads libAsyncRTMojoBindings.so (the copy MEF kernel code calls
    // into). The two copies must resolve to ONE set of definitions or device
    // contexts created by one copy get dereferenced by the other (observed as
    // a null `RCRef<Device>` assert / heap corruption when the fused spec
    // graph's comm path runs at batch 16). Linking the bindings library
    // FIRST puts it ahead of the shim in DT_NEEDED order, so its definitions
    // win ELF interposition for every copy. Proper dedup of the bundled
    // Driver code is tracked as a follow-up.
    if let Some(mlrt_solib_dir) = resolve_mlrt_solib_dir(&shim_lib_dir) {
        println!(
            "cargo:rustc-link-search=native={}",
            mlrt_solib_dir.display()
        );
        println!("cargo:rustc-link-lib=dylib=AsyncRTMojoBindings");
        println!("cargo:rustc-cfg=mlrt_bindings_pin");
        println!(
            "cargo:rustc-link-arg=-Wl,-rpath,{}",
            mlrt_solib_dir.display()
        );
    }

    // Shim shared library comes from the bazel modular_shared_library at
    // this crate's BUILD.bazel. It bundles the needed llvm Support and
    // MAX/MLRT C++ symbols. We also link libmax for the public C API
    // symbols the shim re-exports through its signatures.
    println!("cargo:rustc-link-search=native={}", shim_lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=max_sys_internal_shim");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", shim_lib_dir.display());

    println!("cargo:rustc-link-search=native={}", libmax_dir.display());
    println!("cargo:rustc-link-lib=dylib=max");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", libmax_dir.display());
}

/// Resolve `max/include/` (for bindgen) and the directory containing
/// `libmax.{so,dylib}` (for link). Mirrors the mechanic in max-sys/build.rs
/// so `MAX_DEV_ROOT` works the same way.
fn resolve_max_paths() -> (PathBuf, PathBuf) {
    if let Ok(root) = env::var("MAX_DEV_ROOT") {
        let root = PathBuf::from(root);
        let include = root.join("include");
        let lib = root.join("lib");
        assert!(
            include.join("max/c/common.h").is_file(),
            "max-sys-internal: MAX_DEV_ROOT={} does not contain include/max/c/common.h.",
            root.display()
        );
        return (include, lib);
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let modular_root = walk_up_to_monorepo_root(&manifest_dir).unwrap_or_else(|| {
        panic!(
            "max-sys-internal: could not locate the modular monorepo root from {}. \
             Set MAX_DEV_ROOT to a directory containing include/ and lib/.",
            manifest_dir.display()
        )
    });

    let include_dir = modular_root.join("max/include");
    let lib_dir = modular_root.join("bazel-bin/max/lib/max_license");
    assert!(
        include_dir.join("max/c/common.h").is_file(),
        "max-sys-internal: MAX C headers not found at {}. \
         Either build the monorepo or set MAX_DEV_ROOT.",
        include_dir.display()
    );
    (include_dir, lib_dir)
}

/// Resolve the directory holding `libmax_sys_internal_shim.{dylib,so}`
/// produced by the bazel `modular_shared_library` at this crate's
/// `BUILD.bazel`. Allows an override via `MAX_SYS_INTERNAL_SHIM_LIB_DIR`
/// for builds where bazel outputs land outside the standard `bazel-bin/`
/// tree.
fn resolve_shim_lib_dir(manifest_dir: &Path) -> PathBuf {
    if let Ok(dir) = env::var("MAX_SYS_INTERNAL_SHIM_LIB_DIR") {
        return PathBuf::from(dir);
    }
    let modular_root =
        walk_up_to_monorepo_root(manifest_dir).expect("max-sys-internal: monorepo root not found");
    modular_root.join("bazel-bin/max/mach/crates/max-sys-internal")
}

/// Directory containing `libAsyncRTMojoBindings.so` — the bazel solib tree
/// next to the shim's output dir (`bazel-bin/_solib_<cpu>/_UMLRT`). Returns
/// `None` when the layout doesn't match (e.g. `MAX_DEV_ROOT` wheel installs)
/// or off Linux, where ELF interposition doesn't apply; the link-order fix
/// then simply isn't applied.
fn resolve_mlrt_solib_dir(shim_lib_dir: &Path) -> Option<PathBuf> {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return None;
    }
    // Bazel names its solib tree `_solib_<cpu>`, and its `x86_64` cpu is `k8`.
    let arch = env::var("CARGO_CFG_TARGET_ARCH").ok()?;
    let cpu = if arch == "x86_64" {
        "k8"
    } else {
        arch.as_str()
    };
    let dir = shim_lib_dir.join(format!("../../../../_solib_{cpu}/_UMLRT"));
    let has_lib = dir.join("libAsyncRTMojoBindings.so").is_file();
    has_lib.then(|| dir.canonicalize().unwrap_or(dir))
}

fn walk_up_to_monorepo_root(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        if ancestor.join("max/include/max/c/common.h").is_file()
            && ancestor.join("MODULE.bazel").is_file()
        {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}
