# Code examples and tests for the testing reference page

This directory contains code examples and tests for the
[Testing reference](../../../tools/testing-reference.mdx) page.

Contents:

- `tests.mojo` tests the claims that hold inside one process: the
  `TestSuite` API, flag parsing through `cli_args`, and each assertion's pass
  condition and failure message.
- The `BUILD.bazel` file defines a `mojo_binary` target and a
  `modular_run_binary_test` target (`tests_test`) for `tests.mojo`.
- `test_testing_reference.sh` tests the page's process behavior: discovery,
  the linear-type compile error, `run()` arguments, the report, output
  streams, exit status, colors, compile errors, the Python assertions, and
  the page's code blocks. Bazel doesn't run it.

## Run the manual tests

1. Put `mojo` on your `PATH`, for example with `pixi shell` in a Mojo
   project. The Python assertion check also needs `python3` and a shared
   `libpython`.

2. Run the script from any directory:

   ```bash
   ./test_testing_reference.sh
   ```

The script extracts the page's code blocks, so the code it runs matches the
page. It creates its files in `/tmp` and removes them on exit. Run it on
macOS and on Linux.

## Last run

2026-12-10:

- macOS arm64, Mojo 1.3.0.dev2026120805 (c785b827): 28 passed.

2026-11-24:

- Linux aarch64 (Ubuntu 24.04 container), Mojo 1.3.0.dev2026111805
  (310936c5): 28 passed.
