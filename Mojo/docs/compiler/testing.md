# Mojo Compiler Test Tools and Workflows

This document describes the test infrastructure, tools, and conventions used
in the Mojo compiler (KGEN) test suite.

## Testing Policy

Mojo compiler team adds tests with every change. There is no dedicated QE
department or team, so every developer (and essentially every PR that has
functional changes) should contain tests.

## Test Directories

| Directory                     | Purpose                                               | Primary Tool           |
|-------------------------------|-------------------------------------------------------|------------------------|
| `Mojo/test/mojo-parser/`      | Front-end unit tests (lexing, parsing, type-checking) | `%parse-mojo-isolated` |
| `Mojo/test/mojo-integration/` | Full compiler tests (elaboration, codegen, execution) | `%mojo`, `kgen`        |
| `Mojo/test/kgen/transforms/`  | Individual optimization pass tests                    | `kgen-opt`             |
| `Mojo/test/test-packages/`    | Standard library stubs for isolated tests             | N/A                    |

### When to use mojo-parser vs mojo-integration

**mojo-parser**: Primary location for front-end tests. Uses isolated parser
without full compiler.

**mojo-integration**: Use only when mojo-parser tests won't work (e.g.,
elaborator, codegen, back-end tests). Requires code owner approval.

## Running Tests

```bash
# Run all parser tests
./bazelw test //Mojo/test/mojo-parser:mojo-parser

# Run a specific test file
./bazelw test //Mojo/test/mojo-parser:closures/unified_closure.mojo.test

# Run integration tests
./bazelw test //Mojo/test/mojo-integration:test

# Run with ASAN
./bazelw test --config=asan //Mojo/test/mojo-parser:mojo-parser
```

## Test Binaries and Tools

| Tool                   | Purpose                                                               |
|------------------------|-----------------------------------------------------------------------|
| `%parse-mojo-isolated` | Parses Mojo with test stubs (alias for `kgen-translate -import-mojo`) |
| `kgen-translate`       | Parses Mojo source, emits MLIR (LIT dialect)                          |
| `kgen-opt`             | Runs MLIR optimization passes                                         |
| `kgen`                 | Full compiler driver (elaboration, codegen)                           |
| `%mojo` / `mojo`       | Full Mojo compiler and runtime                                        |
| `FileCheck`            | LLVM output verification tool                                         |

### About %parse-mojo-isolated

`%parse-mojo-isolated` is **not a separate binary** — it's a lit substitution
defined in `Mojo/test/mojo-parser/lit.cfg.py`. It expands to:

```bash
kgen-translate -import-mojo -mojo-enable-prebuilt-packages -mojo-search-paths=<absolute path to Mojo/test/test-packages>
```

This runs the parser with minimal stdlib stubs instead of the full standard
library, making tests faster and more isolated.

## Common RUN Line Patterns

### Parser tests (mojo-parser)

```bash
# Basic parser output verification
# RUN: %parse-mojo-isolated %s | FileCheck %s

# Error/diagnostic verification
# RUN: %parse-mojo-isolated -verify-diagnostics %s

# With additional passes (e.g., control flow lowering, lifetime checking)
# RUN: %parse-mojo-isolated %s | kgen-opt -lower-semantic-cf -check-lifetimes | FileCheck %s

# Expected failure (error cases)
# RUN: not %parse-mojo-isolated %s 2>&1 | FileCheck %s
```

### Integration tests (mojo-integration)

```bash
# Full compilation and execution
# RUN: %mojo %s | FileCheck %s

# Elaboration testing
# RUN: kgen -elaborate %s --verify-diagnostics

# GPU compilation
# RUN: %mojo-build --target-accelerator="nvidia:sm_90a" %s -o %t
```

The Mojo compiler doesn't have NVIDIA support built in. It comes from the NVPTX
compiler plugin, and Bazel passes that plugin to the compiler only when the
build targets an NVIDIA GPU. In any other build, a RUN line like the last one
above fails. To run it on every host, add `//Mojo:mojo-compiler-nvptx-plugin` to
the suite's `data` and set `MODULAR_COMPILER_PLUGINS` to its path.
`Mojo/test/mojo-integration/BUILD.bazel` shows how.

### Transform tests (kgen/transforms)

```bash
# Single pass
# RUN: kgen-opt -automatic-inline %s | FileCheck %s

# Multiple passes
# RUN: kgen-opt -sroa -mem-2-reg %s | FileCheck %s

# Pass pipeline
# RUN: kgen-opt -pass-pipeline='builtin.module(kgen.func(loop-unrolling, canonicalize))' %s | FileCheck %s
```

## Common Flags

| Flag                              | Purpose                                                |
|-----------------------------------|--------------------------------------------------------|
| `-verify-diagnostics`             | Verify `expected-error`/`expected-warning` annotations |
| `-split-input-file`               | Process file sections separated by `// -----`          |
| `-mlir-print-debuginfo`           | Include debug info in IR output                        |
| `--kgen-print-inline-type-values` | Pretty-print type values                               |
| `-o /dev/null`                    | Discard output (for error-only tests)                  |
| `--disable-builtins`              | Don't use stdlib stubs                                 |
| `-allow-unregistered-dialect`     | Accept unregistered MLIR dialects                      |

## FileCheck Conventions

### Basic patterns

```bash
# CHECK-LABEL: lit.fn @"function_name"   # Section marker (resets state)
# CHECK: expected_text                    # Match line containing text
# CHECK-NEXT: next_line                   # Match immediately next line
# CHECK-SAME: same_line                   # Match on same line as previous
# CHECK-NOT: unwanted                     # Verify text does NOT appear
# CHECK-DAG: unordered                    # Match in any order
# CHECK-EMPTY:                            # Match empty line
```

### Variable capture

```bash
# CHECK: %[[VAR:.*]] = some_op           # Capture matched text as VAR
# CHECK: use %[[VAR]]                     # Reference captured VAR
# CHECK: {{.*}}                           # Match any characters (wildcard)
```

### Multiple check prefixes

```bash
# RUN: ... | FileCheck %s --check-prefix=CHECK-FOO
# CHECK-FOO: specific to foo case
```

## Error and Diagnostic Testing

### Diagnostic annotations

```mojo
# expected-error @+1 {{error message}}   # Error on next line
# expected-error @below {{message}}      # Error on next non-comment line
# expected-error @-1 {{message}}         # Error on previous line
# expected-warning @+1 {{warning}}       # Warning annotation
# expected-note @+1 {{note}}             # Note annotation
```

Use `-verify-diagnostics` flag to enable checking these annotations. The test
passes if all expected diagnostics are emitted and no unexpected diagnostics
occur.

### Error test pattern

```mojo
# RUN: %parse-mojo-isolated -verify-diagnostics %s

def broken():
    # expected-error @+1 {{unknown identifier 'foo'}}
    var x = foo
```

## Test Requirements and Conditionals

```bash
# REQUIRES: NVIDIA-GPU                   # Only run with GPU available
# REQUIRES: system-linux                 # Only run on Linux
# UNSUPPORTED: asan                      # Skip with address sanitizer
# UNSUPPORTED: system-darwin             # Skip on macOS
```

## Lit Variables

| Variable  | Meaning                               |
|-----------|---------------------------------------|
| `%s`      | Full path to the test file            |
| `%S`      | Directory containing the test file    |
| `%t`      | Temporary file path (unique per test) |
| `%t.mojo` | Temporary file with .mojo extension   |

## Writing Good Tests

### Placing a new test

Organize tests by compiler feature, not by the bug or PR that added them. Every
test file costs a lit run and a compiler process start, so many small files
slow the suite down.

- Before you create a file, search the test directory (for example
  `mojo-parser`) and its subfolders for tests of the feature. Add the new case
  to the closest file whose `RUN`, `REQUIRES` and `UNSUPPORTED` lines suit the
  case.
- Create a file only when no such file covers the feature, or when the new
  case would leave the closest file longer than 500 lines. This includes files
  that are already longer than 500 lines.
- Name a new file or folder after the feature or sub-feature it tests, general
  enough that later cases also fit in it. Do not use a numeric suffix such as
  `foo_2.mojo` or a Linear or GitHub ticket. Mention the ticket in a comment:
  `# Related to MOCO-1234`.
- When a folder directly holds more than 50 test files, put a new file in the
  feature's subfolder. Create the subfolder, named after the feature, if it
  does not exist.

Do not split an existing file or folder that exceeds these limits as part of
another change. Discuss the split with the owner of the tests first, then do it
in a separate PR.

### Standard library stubs

All parser tests have access to a tiny stub of the standard library located in
`Mojo/test/test-packages`. Thus, one does not have to use raw MLIR types or
literals — one can use `Int` and `42`.

It is not recommended to use the real standard library in Mojo language or
compiler tests. Standard library itself is tested separately in
`Mojo/stdlib/test`.

Tests should be self-contained and only depend on themselves and the
test-packages stubs.

### Summary

- **Extend existing tests**: Add to the file that covers the feature.
- **Respect the 500-line limit**: Start a new file rather than add to one that
  is, or would become, longer than 500 lines. Split an existing long file only
  in a separate PR, after discussing it with the owner of the tests.
- **Use subfolders**: Put a new file in a feature subfolder when its folder
  directly holds more than 50 test files.
- **Use feature names**: Name files and folders after features, not tickets.
- **Use test stubs**: Avoid depending on the real stdlib in parser tests.
- **Prefer mojo-parser**: Only use mojo-integration when necessary.
- **Use `-split-input-file`**: Use it for multiple independent test cases in
  one file.
