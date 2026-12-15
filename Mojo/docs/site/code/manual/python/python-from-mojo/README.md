# Code examples and tests for calling Python from Mojo

This directory contains tests for the
[Calling Python from Mojo](../../../../manual/python/python-from-mojo.mdx)
page of the Mojo Manual.

Contents:

- `tests.mojo` tests the claims that hold inside one process: imports,
  `Python.evaluate()`, `PythonObject` conversions and copies, NumPy memory
  sharing, and Python errors. Its header maps each claim to a test and lists
  what isn't tested.
- The `BUILD.bazel` file defines a `mojo_binary` target and a
  `modular_run_binary_test` target (`tests_test`) for `tests.mojo`.
- `test_python_from_mojo.sh` runs the page's examples as written and tests
  the claims that need files on disk: importing a local Python module and
  `Python.add_to_path()`. Bazel doesn't run it.

## Run the manual tests

1. Put `mojo` on your `PATH`, with NumPy and Matplotlib installed in the same
   environment, for example with `pixi shell` in a Mojo project.

2. Run the script from any directory:

   ```bash
   ./test_python_from_mojo.sh
   ```

The script extracts the examples from the page, so the code it runs matches
the page. It creates its files in `/tmp` and removes them on exit. Run it on
macOS and on Linux.

## Last run

2026-12-11:

- macOS arm64, Mojo 1.3.0.dev2026121017 (07012fe3), Python 3.12, NumPy 2.5,
  Matplotlib 3.11: 15 passed.
