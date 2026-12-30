# Code examples and tests for ownership

This directory contains code examples and tests for the
[Introduction to ownership](../../../../manual/values/index.mdx) section
of the Mojo Manual.

Contents:

- Each `.mojo` file is a standalone Mojo application, except for the
  `*_compile_error.mojo` files described below.
- The `BUILD.bazel` file defines:
  - A `mojo_binary` target for each `.mojo` file (using the file name without
    extension).
  - A `modular_run_binary_test` target for each binary (with a `_test` suffix).
  - A `lit_tests` target covering the `*_compile_error.mojo` files.

## Examples that are supposed to fail

The manual quotes the diagnostics that the compiler produces for code it
rejects. Those examples live in `*_compile_error.mojo` files, which are
excluded from the `mojo_binary` glob because they don't build by design. Each
one carries a `# RUN:` line that runs the compiler under `not` and pipes its
output to `FileCheck`, and a `# CHECK:` line holding the full diagnostic:

```mojo
# RUN: not %mojo %s 2>&1 | FileCheck %s

# CHECK: error: <the full diagnostic the manual quotes>
```

Running the examples this way means the manual stops matching CI as soon as a
diagnostic is reworded or the code becomes legal.
