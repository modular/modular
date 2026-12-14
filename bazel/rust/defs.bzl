"""Rust rules for the open-source build.

The open-source counterpart of the internal //bazel/rust:defs.bzl, so a BUILD
file that both trees export loads one label. The internal rules also apply each
crate's Cargo lints, which only internal CI checks.
"""

load("@rules_rust//rust:defs.bzl", _rust_binary = "rust_binary", _rust_library = "rust_library", _rust_shared_library = "rust_shared_library")
load("//bazel/internal:modular_rust_test.bzl", _modular_rust_test = "modular_rust_test")  # buildifier: disable=bzl-visibility
load(
    "//bazel/internal:rust_rules.bzl",  # buildifier: disable=bzl-visibility
    _NO_SANITIZER_COMPATIBLE_WITH = "NO_SANITIZER_COMPATIBLE_WITH",
    _run_rust_test_per_process = "run_rust_test_per_process",
    _rust_test_per_process = "rust_test_per_process",
)

NO_SANITIZER_COMPATIBLE_WITH = _NO_SANITIZER_COMPATIBLE_WITH
modular_rust_test = _modular_rust_test
run_rust_test_per_process = _run_rust_test_per_process
rust_binary = _rust_binary
rust_library = _rust_library
rust_shared_library = _rust_shared_library
rust_test_per_process = _rust_test_per_process
