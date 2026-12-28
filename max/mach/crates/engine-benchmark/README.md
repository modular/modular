# engine-benchmark

Offline in-process benchmark harness for `Engine`. Boots a `.m` pipeline
artifact, bypasses gRPC, submits tokenized requests directly, and reports TTFT,
TPOT, latency and throughput.

The companion Python workload generator
[`generate_workload.py`][gen-workload] lives at
`max/mach/internal/tools/offline-benchmark/generate_workload.py` and runs as
`./bazelw run //max/mach/internal/tools:generate_workload -- …`. (The harness
originated as a port of the C++ prototype's `BenchmarkEngine.cpp`.)

[gen-workload]: ../../internal/tools/offline-benchmark/generate_workload.py

## Environment (required)

`./bazelw run --config=release //max/mach:benchmark -- <flags>` provisions the
native deps and the MLRT runtime environment before running the release binary,
the same way `//max/mach:run` does for `engine-cli`. Prefer it unless you need a
cargo flag the wrapper does not forward.

Run directly (`cargo run -p engine-benchmark`), the binary is bare and does not
set up the MLRT runtime environment for you. Source the modular dev env in the
shell first, or the run aborts during GPU weight upload with an MLRT assertion
(`StateContext.h: getStateSlot ... slotIndex has not been set or emplaced`):

```sh
# from the modular monorepo root, before running engine-benchmark
source .venv/bin/activate
source utils/start-modular.sh
```

Run the bazel build below from the same shell, and re-run it after pulling
engine changes — a stale binary uses old buffer sizes (for example a
pre-introspection signal buffer) and fails the forward pass with an `input5`
buffer-size mismatch.

## Build

`//max/mach:benchmark` builds the native libs itself, so the steps below are
only needed for the direct cargo path (see
[building and running](../../docs/build.md)):

```sh
# from the modular monorepo root
./bazelw build //max/lib/max_license:max
./bazelw build //max/mach/crates/max-sys-internal:max_sys_internal_shim
# optional, internal builds only: dlopen'ed for NVTX/roctx profiler ranges
# under nsys/rocprof. Open-source builds set MODULAR_PROFILER_SHIM to
# libmax_profiler_shim.so in the max-core package
./bazelw build //max/internal/profiler:max_profiler_shim

cargo build -p engine-benchmark --release
```

## How it drives the engine

`--model` names a `.m` pipeline artifact (`max export`). The harness boots it
through `engine_cli::boot_engine`, the serving binary's own artifact boot, so
the artifact carries the graphs, the KV layout, the sampler and the tokenizer.
The boot runs greedy and passes `--model-id`, `--weights`,
`--device-memory-utilization` (which sizes the KV pool), `--spec-model-path`,
and `--dkv-endpoint` (on a build with the `dkv` feature). Overlap, chunked
prefill, prefix caching and decode graph capture follow the artifact unless
refused with `--no-overlap`, `--no-enable-chunked-prefill`,
`--no-enable-prefix-caching` or `--no-device-graph-capture`;
`--device-graph-capture` fails the boot when the artifact cannot capture
instead of decoding eagerly.

The engine loop runs on its own thread. This process submits on an arrival
schedule and drains each request's token stream, so it measures end-to-end
behavior under concurrent submission.

Two flags shape the load. `--request-rate` sets a Poisson arrival rate; `0`
submits as fast as the concurrency cap allows. `--max-concurrency` caps how
many are in flight at once; `1` serializes submission, so each request's TTFT
reflects only its own prefill.

For the engine's own view of a run — batch shape, KV pressure, where host time
went — pass `--profile-digest` rather than inferring it from out here. The
harness cannot see the scheduler's batch composition, and a count of in-flight
requests is not a batch size.

## Workload sources (pick one)

| Flag                    | Use it for                                                                                                                                                                                                                                                   |
|-------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--workload <path>`     | Pre-generated JSON from `internal/tools/offline-benchmark/generate_workload.py` (sharegpt, sonnet, arxiv-summarization, …).                                                                                                                                  |
| `--dataset-name random` | Inline tokenizer-free synthetic workload. Uses `--num-prompts`, `--random-input-len`, `--random-output-len`, `--seed` (flag names mirror `max/python/max/benchmark/benchmark_shared/config.py`, but the lengths are fixed values, not distribution strings). |

`--buckets d<rows>x<cached>,p<fed>x<cached>,...` runs the MSN perf sim's step
shapes through the serving loop in place of the workload (`src/buckets.rs`):
crafted requests with distinct prefixes, timed by the step log
(`MACH_STEP_LOG`). A bucket's cached tokens are KV imports a connector lands
without moving anything (`attach_kv_transfer`), so no prefix is prefilled,
except a prefill bucket's on a model with recurrent state, which reuses a prefix
only at a checkpoint a prefill leaves. Prefill buckets run after the decode
ones, by cached length, and those at one length share one prefix; a request that
misses it gets a new one, once, counted as `reseeded`. `--bucket-steps` sets the
steps a decode bucket keeps all its rows for and the requests of a prefill
bucket; `--bucket-out` names the file of each bucket's request ids. A bucket the
engine refuses is recorded there with its error and skipped; when a seeded
request's import fails, the bucket's other requests are cancelled as soon as
that request starts its local prefill. See
`max_private/utils/msn_perf_sim/README.md`.

## Export the artifact

Every run serves a pipeline artifact from `max export`, which records the
graphs, the sizing, the sampler and the KV cache:

```sh
# from the modular monorepo root

# 1) Weights (skip if you already have a local copy).
hf download HuggingFaceTB/SmolLM-135M-Instruct --local-dir ~/models/smollm-135m

# 2) The pipeline artifact.
./bazelw run //max/python/max/_entrypoints:pipelines -- export \
  --model-path ~/models/smollm-135m --prefer-module-v3 --devices gpu:0 \
  --max-batch-size 32 --max-length 2048 --output ~/artifacts/smollm-135m.m
```

## Quick examples

```sh
# 1) Random workload, defaults
cargo run -p engine-benchmark --release -- \
  --model-id HuggingFaceTB/SmolLM-135M-Instruct \
  --model   ~/artifacts/smollm-135m.m \
  --weights ~/models/smollm-135m \
  --dataset-name random --num-prompts 200 --random-input-len 512 --random-output-len 128

# 2) Pre-generated ShareGPT workload at 5 req/s
./bazelw run //max/mach/internal/tools:generate_workload -- \
  --dataset-name sharegpt --tokenizer HuggingFaceTB/SmolLM-135M-Instruct \
  --num-prompts 500 --output /tmp/sharegpt.json

cargo run -p engine-benchmark --release -- \
  --model-id HuggingFaceTB/SmolLM-135M-Instruct \
  --model   ~/artifacts/smollm-135m.m \
  --weights ~/models/smollm-135m \
  --workload /tmp/sharegpt.json --request-rate 5

# Save per-request metrics + aggregates as JSON:
#   add --result-filename /tmp/results.json
```

Full flag reference:

```sh
cargo run -p engine-benchmark -- --help
```

## Speculative artifacts

A speculative artifact runs like any other; pass `--spec-model-path` when its
drafter's weights do not ship beside the target's. The result file's
`config.spec` records whether the artifact decodes speculatively and its draft
count, and `spec_metrics` carries the engine's speculative counters.

Three gates make speculation part of the run's pass/fail. Setting any of them
fails a run that committed no speculative batches; each also checks its own
bound:

- `--max-spec-fallback-rate <fraction>`: attempted speculative batches that
  fell back.
- `--min-spec-engagement-rate <fraction>`: decode-containing batches that
  attempted speculation.
- `--min-spec-avg-accepted-len <tokens>`: accepted drafts per committed row.

Measure acceptance on real prompts (a ShareGPT workload or a trace), not
`--dataset-name random`: random tokens make drafts unrepresentative.

## Greedy parity

`--parity-reference-result <baseline.json>` compares each request's generated
tokens against an earlier result file and fails the run on a mismatch. It first
compares the two runs' configs (model, weights, seed, KV pool geometry, prefix
caching) and refuses a reference whose config would itself change greedy
output. Graph capture and speculation are not compared: capture-vs-eager and a
speculative artifact against its non-speculative baseline are the comparisons
the check exists for.

The check is bit-exact by default (`--parity-tolerance 0.0`), which is correct
for speculative decoding and any run batched the same way as the baseline.
Greedy decode is not bitwise-stable across batch compositions, though: bf16
tiling in the attention/matmul kernels flips near-tied logits, so a run batched
differently from the baseline (e.g. overlap, or a different
`--max-concurrency`) diverges on a few streams even with identical logic — the
baseline diverges from itself at roughly 9% across concurrency 8 vs 16. For
such runs, set `--parity-tolerance <fraction>` (e.g. `0.1`): when the fraction
of diverging requests is within tolerance the run logs a warning and passes;
above tolerance it still fails with the same `greedy parity mismatch` error.

## Grammar runs

`--grammar` attaches a JSON-schema grammar to every request, enforced from the
first generated token, so each decode step pays for the token mask and the
masked sample. `--grammar-schema` overrides the default `{name, age}` object.
To price the mask, run the same shape with and without `--grammar` and compare
TPOT. The artifact must be exported with `--enable-structured-output`:

```sh
cargo run -p engine-benchmark --release -- \
  --model-id google/gemma-4-31B-it \
  --model   ~/artifacts/gemma-4-31B-it.m \
  --weights ~/models/gemma-4-31B-it \
  --dataset-name random --num-prompts 32 \
  --random-input-len 128 --random-output-len 96 \
  --max-concurrency 16 --request-rate 0 \
  --device-graph-capture \
  --grammar \
  --result-filename /tmp/gemma_grammar.json
```

Leave out `--ignore-eos`: the grammar ends a request when the object
completes, and forcing tokens past that point measures EOS-only masked steps.

On a speculative artifact, a random prompt under a grammar yields degenerate,
easily predicted output, so its draft acceptance overstates real structured
output.

## Overlap scheduling

Overlap scheduling runs the next step's host work (input-map build and the
previous step's output parse) concurrently with the GPU forward, fed by the
artifact's device-side helper graphs. It is on by default, as in the serving
binary; `--no-overlap` turns it off. Overlap is a host-overlap lever, not graph
capture: it targets TPOT and host bubbles.

## Output

Pretty-printed to stdout:

```text
=== InferenceEngine Benchmark Results ===
Requests:        200
Duration:        ...

--- Throughput ---
Request / Output tokens / Input tokens / Total input / Total output

--- Latency (ms) ---
              mean   median   p90   p95   p99
TTFT:         ...
TPOT:         ...
Total:        ...
```

With `--result-filename <path>`, also writes a JSON file with `config`,
`workload`, `summary`, `latency_ms` (TTFT/TPOT/total percentiles),
`spec_metrics` (on a speculative artifact), and per-request `requests[]`.
Each request includes `generated_tokens` so greedy runs can be compared for
token parity. The JSON `spec_metrics`
block includes decode batches, attempted batches, committed batches, fallback
batches, fallback rate, engagement rate, committed rows, accepted draft tokens,
and average accepted draft length.

### A/B analysis of result files

This binary measures; it does not judge. For offline A/B comparisons built
on its result files — interleaved baseline/treatment repeats, the
token-identity correctness gate over `requests[].generated_tokens`, a
prefix-reuse noise floor, and 95% confidence intervals on every delta — use
ab-bench (`utils/benchmarking/tools/ab-bench/`, run
`//utils/benchmarking/tools/ab-bench:ab-bench`). Its `ab_bench/mach/`
package is the adapter for this binary's result-file schema, cell logs, and
dkv `/admin/state` snapshots; the division of labor is deliberate (Rust
measures in-process, the Python harness orchestrates cells and analyzes
artifacts, with the files on disk as the language-neutral contract). If the
result-file schema changes here, update that adapter and its conftest
fixture in the same change.

## Behavior notes vs the C++ binary

- `loadWorkload` is **strict**: a malformed entry rejects the whole file
  via serde. C++ silently skips bad entries. Strict failure surfaces
  schema issues immediately instead of running partial workloads.
- `generateRandomWorkload` token range matches C++ inclusive `[1, 32000]`,
  but the RNG algorithm differs (Rust `StdRng` / ChaCha vs C++ `mt19937_64`).
  Same `--seed` will **not** produce byte-identical workloads across the
  two tools. Use a pre-generated `--workload <path>` for byte parity in
  cross-tool A/B comparisons.
- Missing per-request timestamps propagate as `NaN` (instead of zero)
  through mean/percentile so incomplete-request bugs surface loudly.
- A non-random `--dataset-name` is not sampled inline; pre-generate the workload
  with `internal/tools/offline-benchmark/generate_workload.py` and pass it via
  `--workload <file>`. The offline benchmark engine's runners generate the same
  file in process from the shared dataset loaders, so a dataset-driven cell
  needs no manual step.

## Tests

```sh
cargo test -p engine-benchmark
```

Covers: percentile/mean, deterministic random workload, JSON workload
round-trip, strict-parse-rejects-malformed, NaN propagation for missing
timestamps, the artifact boot flags, the speculative gates and the parity
check. An end-to-end run needs an exported artifact and a GPU; not in unit
tests.
