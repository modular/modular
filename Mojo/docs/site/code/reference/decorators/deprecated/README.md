# Code examples and tests for "deprecated" decorator

This directory contains Code examples and tests for the
[Deprecated](../../../../reference/decorators/deprecated.mdx)
section of the Mojo Manual.

Contents:

- Each `.mojo` file, except the `*_lit.mojo` files, is a standalone Mojo
  application.
- Each `*_lit.mojo` file is a lit test. Its `RUN` lines build the file and
  check the compiler's output with FileCheck.
- The `BUILD.bazel` file defines:
  - A `mojo_binary` target for each standalone `.mojo` file (using the file
    name without extension).
  - A `modular_run_binary_test` target for each binary (with a `_test`
    suffix).
  - A `lit_tests` target for the `*_lit.mojo` files.
