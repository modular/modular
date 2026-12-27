# MAX documentation code examples

This directory holds the code examples embedded in the MAX developer
documentation, kept here as standalone, tested files so those snippets don't
rot. Each file corresponds to a code block in a MAX docs page, and each has a
Bazel test that runs it in CI.

## Running with Bazel

The examples are Python and Mojo programs, each defined as a Bazel target with
a test beside it. Run a single example's test:

```sh
bt //max/docs/site/code/develop/basic-ops:arithmetic_test
```

Or run every example under a topic (or the whole tree):

```sh
bt //max/docs/site/code/develop/basic-ops/...
bt //max/docs/site/code/...
```

Use `br` to run an example directly instead of as a test:

```sh
br //max/docs/site/code/develop/basic-ops:arithmetic
```

## Platform and resource notes

Not every example runs on every platform:

- Most example tests are marked incompatible with macOS and run on Linux; on
  Apple silicon they're skipped. They time out on remote macOS CI workers, and
  Linux CI provides equivalent coverage.
- The examples under `gpu/` and some examples under `tile-tensor/` require a
  GPU. The `gpu/fundamentals:print_threads_test` target is also incompatible
  with Apple GPUs because of a Metal compiler limitation.
- `logit-comparison` requires a GPU and downloads a large model checkpoint, so
  it's tagged `manual`. Wildcard test commands and normal CI exclude it; run
  its test target explicitly on a supported GPU system or with a remote GPU
  configuration.

## How the docs stay in sync

Each example file carries a `# DOC:` header naming the docs page that uses it,
for example:

```python
# DOC: develop/basic-ops.mdx
```

The
[`checkExampleDocSync`](../../../../.github/workflows/checkExampleDocSync.yaml)
GitHub workflow reads that header: when a PR changes an example here without
also editing the page it points to, the check fails and reminds the author to
update the docs. If a code change genuinely doesn't affect the prose, add
`DOCS_SYNC_SKIP` to the PR description to skip the check.

The code in this directory is **not** automatically injected into the
documentation. The docs page keeps its own copy of the snippet inline, so when
you change an example here you must also update the matching code block (and any
surrounding explanation) in the `.mdx` page.

## `docs/code/` versus `max/examples/`

Both directories hold tested MAX code, but they serve different owners:

- `docs/code/` (this directory) holds docs-owned snippets co-located with the
  documentation pages they appear in — short, focused examples that illustrate a
  single concept.
- [`max/examples/`](../../../../max/examples) holds engineer-owned, standalone
  projects that stand on their own as runnable applications; some also carry
  `# DOC:` backrefs when a docs page references them.

## Coverage report

To see which MAX docs pages have Python and Mojo snippets that CI tests, run
the coverage scripts from the repo root:

```bash
python3 max/docs/site/scripts/resolve-doc-test-targets.py \
  --output /tmp/test-map.json
python3 max/docs/site/scripts/report-code-coverage.py \
  --test-map /tmp/test-map.json --markdown /tmp/code-coverage.md
```

The first script runs `bazel query` to find the tests that depend on each
file in this directory and in `max/examples/`, and writes each file's CI
status: tested in CI, tested only on GPU lanes, manual tests only, or no
test. The second script matches every Python and Mojo fence on the pages
under `max/docs/site/docs/` (except `_includes/`) against those files. A
block counts as tested only when it fully matches a file that CI tests.

Blocks of 3 or fewer lines, and blocks that a `SKIP_TEST_LINES` rule
exempts, are ignored and listed with their reason.

Without `--test-map` the report skips the Bazel step and counts every full
match as tested. Without `--markdown` it prints the report. Pass
`--json PATH` to also write a machine-readable report.
