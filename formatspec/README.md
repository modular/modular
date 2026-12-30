# FormatSpec

FormatSpec is Modular's Rust crate suite for structured output and constrained
decoding. Its crates define the contracts a serving host and an inference engine
exchange to constrain model generation: the versioned grammar payloads plus the
token and vocabulary types that cross the host/engine boundary. The crates are
unpublished; in-repo consumers use Bazel targets or Cargo path dependencies.

The crates live under `crates/` and are members of the repository-root Cargo
workspace (`Cargo.toml`).

## Build and test

Run the Bazel tests from the repository root:

```bash
./bazelw test //formatspec/...
```
