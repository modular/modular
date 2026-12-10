# Code examples and tests for the testing page

This directory contains code examples and tests for the
[Testing](../../../tools/testing.mdx) page.

Contents:

- `tests.mojo` tests the page's example code and the claims that hold inside
  one process: assertions, test doubles, lifecycle counters, and seeding.
- The `BUILD.bazel` file defines a `mojo_binary` target and a
  `modular_run_binary_test` target (`tests_test`) for `tests.mojo`.
- `test_testing.sh` tests the page's process behavior: discovery, the
  report, output streams, exit status, flags, aborts, the shell loop, and
  colors. Bazel doesn't run it.

## Run the manual tests

Most of the page describes what a test program does from the outside, which
a bazel test binary can't observe. `test_testing.sh` checks each of those
claims and prints `PASS` or `FAIL` with a claim number.

1. Put `mojo` on your `PATH`, for example with `pixi shell` in a Mojo
   project. The Python interop check also needs `python3` and a shared
   `libpython`.

2. Run the script from any directory:

   ```bash
   ./test_testing.sh
   ```

The script extracts the example files and fragments from the page, so the
code it runs matches the page. It creates its files in `/tmp` and removes
them on exit. Run it on macOS and on Linux.

## Last run

2026-12-10:

- macOS arm64, Mojo 1.3.0.dev2026120805 (c785b827): 41 passed.

2026-11-24:

- Linux aarch64 (Ubuntu 24.04 container), Mojo 1.3.0.dev2026111805
  (310936c5): 41 passed. The container needs the `libpython3.12` package for
  the Python interop check.
