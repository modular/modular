# Code examples and tests for context managers

This directory contains code examples and tests for the
[Context managers](../../../../manual/errors/context-managers.mdx) section of
the Mojo Manual.

Contents:

The following source files are standalone Mojo applications with code included
in the Mojo Manual:

- `file_context_mgr.mojo`: Closing a file with `try`/`finally` and with the
  `with` statement
- `context_mgr.mojo`: An unconditional Mojo context manager
- `conditional_context_mgr.mojo`: A conditional Mojo context manager with
  special handling for errors
- `resource_guard.mojo`: A context manager that handles typed errors in
  `__exit__()`

There are also the following test files containing unit tests written with the
Mojo testing framework:

- `test_context_mgr.mojo` and `test_conditional_context_mgr.mojo`: Unit tests
  for the code in the corresponding example file

The `BUILD.bazel` file defines:

- A `mojo_binary` target for each standalone application, named after the file
  without its extension
- A `modular_run_binary_test` target for `file_context_mgr.mojo` and
  `resource_guard.mojo`, which runs the application as a test (it should raise
  no errors)
- A `mojo_test` target for each `test_*.mojo` file
