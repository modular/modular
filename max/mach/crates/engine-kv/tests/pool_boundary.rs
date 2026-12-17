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
//! The `pool/` boundary (design 3.1): the pure bookkeeping tree may not name
//! `engine_core`, `max_sys`, `tokio`, any non-`pool` `crate::` path, or any
//! crate besides `std`, `page-hash`, `smallvec` and `thiserror`. Runs under
//! `--no-default-features`, where it is the only thing that proves `pool/`
//! does not quietly grow an FFI or GPU import.

use std::{
    fs,
    path::{Path, PathBuf},
};

const FORBIDDEN: &[&str] = &[
    "engine_core",
    "engine-core",
    "max_sys",
    "max-sys",
    "tokio",
    "hashbrown",
    "kv_core",
    "tracing",
    "proptest",
    "extern crate",
];

const ALLOWED_ROOTS: &[&str] = &[
    "std",
    "core",
    "alloc",
    "super",
    "self",
    "crate",
    "page_hash",
    "smallvec",
    "thiserror",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The code part of a line: everything before a `//` comment.
fn code(line: &str) -> &str {
    line.find("//").map_or(line, |i| &line[..i])
}

/// Child modules a file declares (`mod x;`), whose names are valid `use` roots
/// inside that file.
fn declared_mods(src: &str) -> Vec<String> {
    src.lines()
        .map(|l| code(l).trim())
        .filter_map(|t| {
            let t = t.strip_prefix("pub ").unwrap_or(t);
            let name = t.strip_prefix("mod ")?.strip_suffix(';')?;
            Some(name.trim().to_owned())
        })
        .collect()
}

/// Boundary violations in one source file.
fn violations(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mods = declared_mods(src);
    for (n, raw) in src.lines().enumerate() {
        let line = code(raw);
        let at = |what: &str| format!("line {}: {what}: {}", n + 1, raw.trim());
        for word in FORBIDDEN {
            if line.contains(word) {
                out.push(at(&format!("forbidden `{word}`")));
            }
        }
        let mut rest = line;
        while let Some(i) = rest.find("crate::") {
            let tail = &rest[i + "crate::".len()..];
            if !tail.starts_with("pool") {
                out.push(at("`crate::` path that leaves `pool`"));
            }
            rest = tail;
        }
        let t = line.trim_start();
        let t = t.strip_prefix("pub ").unwrap_or(t);
        let t = t.strip_prefix("pub(crate) ").unwrap_or(t);
        let t = t.strip_prefix("pub(super) ").unwrap_or(t);
        if let Some(path) = t.strip_prefix("use ") {
            let root: String = path
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !ALLOWED_ROOTS.contains(&root.as_str()) && !mods.contains(&root) {
                out.push(at(&format!("`use` of crate `{root}`")));
            }
        }
    }
    out
}

#[test]
fn pool_sources_stay_pure() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/pool");
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    assert!(
        files.len() >= 10,
        "found only {} pool sources under {}",
        files.len(),
        root.display()
    );
    let mut bad = Vec::new();
    for f in &files {
        let src = fs::read_to_string(f).expect("read source");
        for v in violations(&src) {
            bad.push(format!(
                "{}: {v}",
                f.strip_prefix(&root).unwrap_or(f).display()
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "pool/ crossed its boundary:\n{}",
        bad.join("\n")
    );
}

#[test]
fn pool_forbids_unsafe_code() {
    let src = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/pool/mod.rs"))
        .expect("read mod.rs");
    assert!(
        src.contains("#![forbid(unsafe_code)]"),
        "pool/mod.rs must forbid unsafe code"
    );
}

#[test]
fn checker_catches_violations() {
    assert!(violations("use engine_core::Config;").len() >= 2);
    assert!(!violations("use tokio::sync::Mutex;").is_empty());
    assert!(!violations("let x = max_sys::Device::new();").is_empty());
    assert!(!violations("use crate::layout::KVLayout;").is_empty());
    assert!(!violations("let a = crate::page_table::X;").is_empty());
    assert!(!violations("use hashbrown::HashMap;").is_empty());
    assert!(!violations("pub use rand::Rng;").is_empty());
    assert!(!violations("extern crate foo;").is_empty());
    // Allowed: std, page-hash, smallvec, thiserror, pool-internal paths, comments.
    assert!(violations("use std::collections::BTreeMap;").is_empty());
    assert!(violations("use page_hash::PageKey;").is_empty());
    assert!(violations("use smallvec::SmallVec;").is_empty());
    assert!(violations("use thiserror::Error;").is_empty());
    assert!(violations("use crate::pool::spec::LeafId;").is_empty());
    assert!(violations("pub mod prefix_index;\nuse prefix_index::PrefixIndex;").is_empty());
    assert!(
        !violations("use prefix_index::PrefixIndex;").is_empty(),
        "a `use` root must be declared or allowed"
    );
    assert!(violations("use super::spec::LeafId;").is_empty());
    assert!(
        violations("// engine_core is mentioned in a comment\nlet x = 1; // tokio too").is_empty()
    );
}
