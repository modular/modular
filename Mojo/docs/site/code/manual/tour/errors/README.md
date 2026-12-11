# Code examples and tests for errors

This directory contains code examples and tests for the
[Errors](../../../../manual/tour/errors.mdx)
section of the Mojo Manual.

Contents:

- `tests.mojo` asserts the chapter's claims (`tests_test`).
- Each `stepN_*.mojo` file reproduces a runnable example from the chapter. The
  tests build and run each file, then check its output against the `# CHECK:`
  lines (`stepN_*_test`).
