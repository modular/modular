"""Shared Bazel helpers for the //tokenizer workspace.

Exports a `rust_binary` wrapper that handles the macOS cross-compile flags,
and the test tables every test that builds a fast tokenizer needs. Tests use
`modular_rust_test` from //bazel/rust:defs.bzl.
"""

load("//bazel/rust:defs.bzl", _rust_binary = "rust_binary")

# The library carries no tables and no chat templates, so a test that builds a
# fast tokenizer adds TEST_TABLES to its `data` and TEST_TABLES_ENV to its
# `env`. A family with no installed tables then maps its file from the tables
# directory, and a checkpoint that ships no template falls back to the vendored
# one of the same hash. The paths are runfiles-relative, so they resolve from
# the test's working directory.
TEST_TABLES = "//tokenizer/crates/tokenizer-core:test_data"

TEST_TABLES_ENV = {
    "FAST_TOKENIZER_TABLES_DIR": "tokenizer/crates/tokenizer-core/test_tables",
    "FAST_TOKENIZER_TEMPLATES_DIR": "tokenizer/crates/tokenizer-core/data",
}

# Cross-compiling to macOS from a Linux exec host triggers rustc's
# `split-debuginfo=packed` post-link pass (needs `dsymutil`) and the opt-mode
# strip pass (needs `rust-objcopy`); neither tool exists on the Linux exec
# image. Disable both so binaries link cleanly. Linux native builds default to
# `split-debuginfo=off` and need no extra flags.
#
# Same workaround `pyo3_extension` already applies in
# `//tokenizer/crates/tokenizer-pyo3:_fast_tokenizer_so`.
_CROSS_COMPAT_RUSTC_FLAGS = select({
    "@platforms//os:macos": [
        "-C",
        "split-debuginfo=off",
        "-C",
        "strip=none",
    ],
    "//conditions:default": [],
})

def rust_binary(name, rustc_flags = [], **kwargs):
    """`rules_rust//:rust_binary` wrapper that handles the macOS cross-compile.

    Extra `rustc_flags` from the caller are concatenated with the wrapper's
    defaults (the caller's values first).
    """
    _rust_binary(
        name = name,
        rustc_flags = rustc_flags + _CROSS_COMPAT_RUSTC_FLAGS,
        **kwargs,
    )
