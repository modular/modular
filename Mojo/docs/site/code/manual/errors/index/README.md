# Code examples and tests for errors

This directory contains code examples and tests for the
[Errors and error handling](../../../../manual/errors/index.mdx)
section of the Mojo Manual.

Contents:

The following source files are standalone Mojo applications with code included
in the Mojo Manual:

- `raise_error.mojo`: Raising an `Error` from a function declared `raises`
- `handle_error.mojo`: An example of Mojo's `try-except-else-finally`
  structure, re-raising a caught error, and the legacy `except e:` syntax
- `typed_errors.mojo`: Defining, raising, and catching a custom error type
- `multiple_except.mojo`: A `try` block with an `except` clause for each error
  type, and a final untyped clause
- `enumerated_errors.mojo`: An error type declared as an `enum` to represent
  multiple error conditions
- `union_errors.mojo`: Multiple error conditions represented with a union
- `union_reraise.mojo`: Catching errors of different types and raising them
  again as cases of a union
- `never_type.mojo`: Functions that always raise or never raise
- `parametric_raises.mojo`: A function that propagates the error type of its
  function argument
- `error_interaction.mojo`: Mixing typed errors and `Error`, including in a
  single `try` block
- `common_error_type.mojo`: `try` blocks whose error types merge into a
  common type through implicit conversion, or into `Error` when no such type
  exists
- `error_conversion.mojo`: How typed `except` clauses, merged error types, and
  propagation apply implicit conversions
- `error_propagation.mojo`: Re-raising errors that no `except` clause handles,
  and raising a custom error type from a bare `raises` function
- `stacktrace_error.mojo`: A file used in the documentation to show how to
  enable stack trace generation
- `stacktrace_error_capture.mojo`: An example of capturing a stack trace when
  handling an error

The following files show code that the compiler rejects. Each one checks the
diagnostic with FileCheck:

- `non_raising_caller_compile_error.mojo`: A non-raising function that calls a
  raising function without handling the error
- `no_unified_error_type_compile_error.mojo`: A `try` block whose error types
  have no common type and can't convert to `Error`
- `non_writable_error_compile_error.mojo`: Raising a type that isn't `Writable`
  from a bare `raises` function
- `unhandled_in_raising_function_compile_error.mojo`: An unhandled error type in
  a function that raises that same type
- `unhandled_error_type_compile_error.mojo`: A `try` block whose typed
  `except` clauses don't handle every error type the block can raise
- `unreachable_except_clause_compile_error.mojo`: An `except` clause that can
  never run because an earlier clause catches every error it could catch

There are also the following test files containing unit tests written with the
Mojo testing framework:

- `test_raise_error.mojo`, `test_handle_error.mojo`,
  `test_typed_errors_doc.mojo`, `test_enumerated_errors.mojo`,
  `test_union_errors.mojo`, `test_never_type.mojo`,
  `test_parametric_raises.mojo`, `test_error_interaction.mojo`, and
  `test_common_error_type.mojo`: Unit tests for the code in the corresponding
  example file
- `test_typed_errors_edge_cases.mojo` and `test_typed_errors_testing.mojo`:
  Unit tests for `typed_errors_edge_cases.mojo` and `typed_errors_testing.mojo`,
  which cover typed-error behavior that the page doesn't show

The `BUILD.bazel` file defines:

- A `mojo_binary` target for each standalone application, named after the file
  without its extension
- A `modular_run_binary_test` target for most applications, which runs the
  application as a test (it should raise no errors)
- A `mojo_test` target for each `test_*.mojo` file
- A `lit_tests` target that compiles each `*_compile_error.mojo` file and checks
  the diagnostic
- A `mojo_filecheck_test` target for `error_conversion.mojo`,
  `error_propagation.mojo`, `multiple_except.mojo`, and `union_reraise.mojo`,
  which checks their output
