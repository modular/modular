# Code examples and tests for enum and union reference

This directory contains code examples and tests for the
[Mojo enum and union declarations
reference](../../../reference/enum-union-declarations.mdx) section
of the Mojo Manual.

Contents:

- Each `.mojo` file is a standalone Mojo application.
- The `BUILD.bazel` file defines:
  - A `mojo_binary` target for each `.mojo` file (using the file name without
    extension).
  - A `modular_run_binary_test` target for each binary (with a `_test` suffix).
