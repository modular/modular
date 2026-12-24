# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## Overview

This is the Mojo programming language repository, containing the Mojo compiler,
the Mojo standard library, examples, and documentation. Mojo is a programming
language that bridges the gap between research and production by combining
Python syntax and ecosystem with systems programming and metaprogramming
features.

## Mojo compiler

The compiler source is in `lib/`, `include/` and `tools/`, and its tests are in
`test/`. The [compiler docs index](docs/compiler/README.md) lists the docs to
read first.

Before you add or change a compiler test, read the
[compiler testing guide](docs/compiler/testing.md).

Follow the [compiler style guide](docs/contributing/compiler/code-style.md) for
every compiler change.

### Compiler coding policy

These rules apply to every compiler change an agent writes.

- Change the compiler's model of the problem, not only the behavior a user
  sees. A fix that makes one program work but breaks the internal model is
  wrong even when the tests pass. Agree a plan for the code with the user
  before you write it.
- Split the work into PRs by the component they change, as the style guide's
  PR stack section says. Don't land a whole user-facing feature in one PR.
- Before you open a PR, have a fresh agent review the diff, without the
  context of the agent that wrote the code. Inside Modular, use the
  `code-review` skill. Fix what the review finds, or say in the PR why a
  finding is wrong.

When the user is on another Modular team, not the compiler team, also check
these before you write code, and stop and tell the user when one fails:

- The change unblocks urgent work for the user's team. The PR description
  says what it unblocks and how urgent it is, and the change's size matches
  that urgency.
- An issue exists, no one else is assigned to it, and no one on the
  compiler team is working on it. If the issue has a discussion, its
  participants agree to the user taking it. File an issue if there is none.
- The change is a bug fix. Anything else needs a design doc that the compiler
  team approved first, and a language change always starts with a design, not
  an implementation.
- In the PR, say what you are unsure about.

When the user works outside Modular, in the public repository, follow the
[contributor guide](https://mojolang.org/community/contributing/) instead of
the checks above.

## Essential Commands

### Building the Standard Library

Bazel is the build system of choice for this repo and you can build
the Mojo Standard Library with:

```bash
./bazelw build //Mojo/stdlib/std
```

This creates a `std.mojoc` (the built artifact) from the Bazel build
directory: `bazel-bin/Mojo/stdlib/std/std.mojoc`.

### Running Tests

From the root of the repo, you can choose to use Bazel or a convenient
shell script (for those who are not as familiar with Bazel).

Using bazel:

```bash
# Run all the stdlib tests
./bazelw test Mojo/stdlib/test/...

# Run specific test file
./bazelw test //Mojo/stdlib/test/collections:test_span.mojo.test

# Run tests in specific directory
./bazelw test Mojo/stdlib/test/collections/...
```

For those are not as familiar with Bazel, we provide a wrapper
script: `run-tests.sh` that uses Bazel under the hood. Here
are some equivalent examples:

```bash
# Run all tests
./Mojo/stdlib/scripts/run-tests.sh

# Run specific test file
./Mojo/stdlib/scripts/run-tests.sh ./Mojo/stdlib/test/collections/test_span.mojo

# Run tests in specific directory
./Mojo/stdlib/scripts/run-tests.sh ./Mojo/stdlib/test/collections

# Run specific test suites with lit directly
lit -sv stdlib/test/builtin stdlib/test/collections
```

Tests are run with `-D ASSERT=all` by default.

### Running Benchmarks

Read the `Mojo/stdlib/benchmarks/README.md` for details on how to run
benchmarks.

### Code Formatting

```bash
# Format all Mojo files (from the root of the repository)
./bazelw run format

# Format is automatically applied via pre-commit hooks
```

### Documentation Validation

```bash
mojo doc --diagnose-missing-doc-strings -Werror -o /dev/null stdlib/std/
```

## High-Level Architecture

### Repository Structure

- `lib/`, `include/`, `tools/`: Mojo compiler source
- `test/`: Mojo compiler tests
- `stdlib/`: Mojo standard library implementation
  - `stdlib/std/`: Source code organized by module (builtin, collections,
    memory, etc.)
  - `stdlib/test/`: Unit tests mirroring the source structure
  - `stdlib/benchmarks/`: Performance benchmarks
  - `stdlib/scripts/`: Build and test scripts
  - `stdlib/docs/`: Technical documentation
- `docs/`: User-facing documentation and manual
- `examples/`: Mojo example code
- `integration-test/`: Integration tests
- `proposals/`: RFC-style proposal documents

### Key Development Patterns

#### Import System

When developing standard library code that imports other standard library
modules:

```bash
# Build the standard library first
./bazelw build //Mojo/stdlib/std

# Use the locally built std
MODULAR_MOJO_MAX_IMPORT_PATH=bazel-bin/Mojo/stdlib/std mojo main.mojo
```

#### Memory Management

- Follow value semantics and ownership conventions
- Use `Origin` parameters (`ImmOrigin`/`MutOrigin`) with `Pointer` in APIs
- Prefer `AnyType` over `__TypeOfAllTypes` (except for MLIR interactions)

#### Writable

- `write_to` and `write_repr_to` must not allocate: don't call `String()`,
  `repr()` or anything else that builds a heap string inside them. Write each
  piece straight to the writer.
- For `write_repr_to` on a struct, use `FormatStruct` from `std.format._utils`
  instead of writing the separators by hand:

  ```mojo
  import std.format._utils as fmt

  def write_repr_to(self, mut writer: Some[Writer]):
      fmt.FormatStruct(writer, "Point").fields(
          fmt.Named("x", self.x), fmt.Named("y", self.y)
      )
  ```

- Test `Writable` types with `check_write_to(value, expected="...",
  is_repr=False)` from `test_utils`, not by comparing `String(x)` or `repr(x)`.

## Development Workflow

1. **Branch from `main`**: Always work off the main branch (for nightly builds)
2. **Install nightly Mojo**: Use the nightly build for development
3. **Use nightly VS Code extension**: Install the Mojo nightly extension
4. **Small PRs**: Keep pull requests under 100 lines when possible
5. **Test your changes**: Run relevant tests before submitting
6. **Format code**: Ensure code passes `mojo format`
7. **Document APIs**: Add docstrings following the style guide

## Critical Notes

- **Do NOT** commit secrets or API keys
- **Do NOT** break existing APIs without discussion
- **Do NOT** add dependencies to the stdlib module
- **Always** sign commits with `Signed-off-by` (use `git commit -s`)
- **Always** follow the Apache License v2.0 with LLVM Exceptions

## Performance Considerations

- Performance improvements must include benchmarks
- Don't sacrifice readability for minor performance gains
- Use the benchmarking infrastructure to track regressions
- In benchmarks, build inputs outside the timed closure, and pass results to
  `keep()` (or inputs through `black_box()`) so the compiler can't remove the
  work being measured
- Comments in SIMD tests shouldn't assume a register width: the same test runs
  on 128-, 256- and 512-bit targets

## Platform Support

- Linux x86_64 and aarch64
- macOS ARM64
- Windows is *not* currently supported and is not on the immediate radar.

## Internal APIs

The following are private/internal APIs without backward compatibility
guarantees:

- MLIR dialects (`pop`, `kgen`, `lit`)
- Compiler runtime features (prefixed with `KGEN_CompilerRT_`)

## `std.experimental`

`stdlib/std/experimental/` holds standard library APIs whose design isn't
settled. Its `__init__.mojo` docstring gives the rules: an API there can change
or be removed in any release without a deprecation cycle, and it stays there for
a limited time before it moves into the rest of the standard library or is
removed.

- The rest of the standard library may use `std.experimental` in its
  implementation, but no public standard library API exposes it: no public
  signature, field, trait conformance, or re-export uses anything from
  `std.experimental`. Changing or removing an experimental API then never
  breaks a stable one.
- Outside the standard library, only the tests and benchmarks of
  `std.experimental`'s APIs import from it.

## Documentation

For how the API docs are generated from Bazel, see
[`docs/README.md`](docs/README.md#standard-library-api-doc-generation).

When adding or updating public APIs, always add or revise the docstring to
concisely describe what the API does and how users should use it, including at
least one simple code example.

### Basic docstring style

- **First sentence**: Start function and method descriptions with a
  third-person singular verb ("Returns", not "Return"). Type and trait
  summaries may open with a noun phrase.
- **Code font**: Use backticks for all API names (for example, `Int`,
  `append()`).
- **End with periods**: All sentences and sentence fragments end with periods.
- **No markdown headings**: Instead use an introductory phrase ending with a
  colon (for example, "Examples:", "Performance tips:").

### Required sections (when applicable)

- `Parameters:` - Compile-time parameters
- `Args:` - Runtime arguments
- `Returns:` - Return value description
- `Constraints:` - Compile-time constraints
- `Raises:` - Error conditions

For complete Mojo docstring style guidelines, see
[`docstring-style-guide.md`](docs/contributing/stdlib/docstring-style-guide.md).

## Contribution Guidelines

- Bug fixes should include reproducing tests
- New features should align with the roadmap
- All code must have corresponding tests
- Follow the
  [stdlib coding style guide](docs/contributing/stdlib/code-style.md)
  strictly for stdlib code; compiler changes follow the
  [compiler style guide](docs/contributing/compiler/code-style.md)
- Use pre-commit hooks for automatic formatting
