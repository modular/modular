"""Rust rules for the open-source build.

The open-source counterpart of the internal //bazel/rust:defs.bzl, so a BUILD
file that both trees export loads one label.
"""

load("//bazel/internal:modular_rust_test.bzl", _modular_rust_test = "modular_rust_test")  # buildifier: disable=bzl-visibility

modular_rust_test = _modular_rust_test
