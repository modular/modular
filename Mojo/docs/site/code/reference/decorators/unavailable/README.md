# Code examples and tests for the "unavailable" decorator

This directory contains code examples and tests for the
[Unavailable](../../../../reference/decorators/unavailable.mdx)
section of the Mojo reference.

Contents:

- `unavailable_declared.mojo` is a standalone Mojo application: every page form
  compiles when nothing uses it, and the replacements work.
- Each `*_lit.mojo` file is a lit test that expects the compiler to reject the
  code, and checks the error.
- The `BUILD.bazel` file defines a `mojo_binary` and `modular_run_binary_test`
  for each standalone file, and a `lit_tests` target for the lit files.
