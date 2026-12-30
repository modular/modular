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
    println!("cargo:rerun-if-env-changed=MAX_DEV_ROOT");

    let (include_dirs, lib_dir) = resolve_max_paths();
    check_libmax_present(&lib_dir);

    // bindgen::CargoCallbacks below emits cargo:rerun-if-changed for every
    // header the preprocessor visits, so we don't need a manual list here.

    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_args(include_dirs.iter().map(|d| format!("-I{}", d.display())))
        .allowlist_function("M_.*")
        .allowlist_type("M_.*")
        .allowlist_var("M_.*")
        .default_enum_style(bindgen::EnumVariation::Rust {
            non_exhaustive: false,
        })
        // A newer libmax may return values this build does not know; a Rust
        // enum would make that UB.
        .newtype_enum("M_Driver.*")
        .derive_default(true)
        .layout_tests(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("bindgen failed to generate MAX C API bindings");

    let out_path = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("failed to write bindings.rs");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=max");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
}

/// Returns the include roots for bindgen and the directory holding `libmax`.
///
/// `DriverCAPI.h` adds the `MLRT` and `Support` roots in the monorepo; a
/// `MAX_DEV_ROOT` install stages all headers under one `include/`.
fn resolve_max_paths() -> (Vec<PathBuf>, PathBuf) {
    if let Ok(root) = env::var("MAX_DEV_ROOT") {
        let root = PathBuf::from(root);
        assert!(
            root.is_dir(),
            "max-sys: MAX_DEV_ROOT={} is not a directory.",
            root.display()
        );
        let include = root.join("include");
        let lib = root.join("lib");
        for header in [
            "max/c/common.h",
            "MLRT/Driver/CAPI/DriverCAPI.h",
            "Support/SymbolExport.h",
        ] {
            assert!(
                include.join(header).is_file(),
                "max-sys: MAX_DEV_ROOT={} does not contain include/{header}.",
                root.display()
            );
        }
        return (vec![include], lib);
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let modular_root = walk_up_to_monorepo_root(&manifest_dir).unwrap_or_else(|| {
        panic!(
            "max-sys: could not locate the modular monorepo root from {}. \
             Set MAX_DEV_ROOT to a directory containing include/ and lib/.",
            manifest_dir.display()
        )
    });

    let max_include = modular_root.join("max/include");
    let include_dirs = vec![
        max_include.clone(),
        modular_root.join("MLRT/include"),
        modular_root.join("Support/include"),
        modular_root.join("Kernels/lib/max_license/AttnDispatch/include"),
    ];
    let lib_dir = modular_root.join("bazel-bin/max/lib/max_license");

    assert!(
        max_include.join("max/c/common.h").is_file(),
        "max-sys: MAX C headers not found at {}. \
         Either build the monorepo or set MAX_DEV_ROOT.",
        max_include.display()
    );

    (include_dirs, lib_dir)
}

/// Warns (does not fail) if `libmax` is missing from the chosen lib dir.
///
/// The rlib produced by this crate does not link, so a missing library should
/// not block `cargo build -p max-sys`. The smoke test and downstream
/// binaries/cdylibs will fail at link time if the file is absent; emitting a
/// `cargo:warning` here gives the user actionable hints up front while
/// preserving the compile-in-isolation invariant.
fn check_libmax_present(lib_dir: &Path) {
    let lib_name = if cfg!(target_os = "macos") {
        "libmax.dylib"
    } else {
        "libmax.so"
    };
    let lib_path = lib_dir.join(lib_name);
    if !lib_path.is_file() {
        println!(
            "cargo:warning=max-sys: {} not found at {}. \
             The rlib will still build, but `cargo test` and any binary or cdylib \
             that depends on max-sys will fail at link time. \
             Build it with `bazel build //max/lib/max_license:max` from the monorepo root, \
             or set MAX_DEV_ROOT to a directory containing include/ and lib/{}.",
            lib_name,
            lib_path.display(),
            lib_name,
        );
    }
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
