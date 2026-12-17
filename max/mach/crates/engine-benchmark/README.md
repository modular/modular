# engine-benchmark

Offline in-process benchmark harness for `Engine`. Bypasses gRPC,
submits tokenized requests directly, and reports TTFT, TPOT, per-step
latency, throughput, and batch stats.

The companion Python workload generator
[`generate_workload.py`](../../tools/offline-benchmark/generate_workload.py)
lives at `max/mach/tools/offline-benchmark/generate_workload.py` and runs as
`./bazelw run //max/mach/tools:generate_workload -- …`. (The harness
originated as a port of the C++ prototype's `BenchmarkEngine.cpp`.)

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

`engine.run()` starts the engine loop on its own thread. This process submits on
an arrival schedule and drains each request's token stream, so it measures
end-to-end behavior under concurrent submission.

Two flags shape the load. `--request-rate` sets a Poisson arrival rate; `0`
submits as fast as the concurrency cap allows. `--max-concurrent-requests` caps
how many are in flight at once; `1` serializes submission, so each request's
TTFT reflects only its own prefill.

For the engine's own view of a run — batch shape, KV pressure, where host time
went — pass `--profile-digest` rather than inferring it from out here. The
harness cannot see the scheduler's batch composition, and a count of in-flight
requests is not a batch size.

Add `--kernel-capture` for the device side. It arms the profiler once the engine
is warm, so weight upload and the per-shape graph captures stay out of the
trace, and the digest gains its kernel ranking, per-device busy time, and launch
gaps. It needs the profiler plugin (`MODULAR_MACH_ENABLE_KINETO=1` plus
`MODULAR_PROFILER_PLUGIN`, trace path from
`MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH`) and it costs real time — take latency
numbers from a run without it.

## Workload sources (pick one)

| Flag                    | Use it for                                                                                                                                                                                                                                                   |
|-------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--workload <path>`     | Pre-generated JSON from `tools/offline-benchmark/generate_workload.py` (sharegpt, sonnet, arxiv-summarization, …).                                                                                                                                           |
| `--dataset-name random` | Inline tokenizer-free synthetic workload. Uses `--num-prompts`, `--random-input-len`, `--random-output-len`, `--seed` (flag names mirror `max/python/max/benchmark/benchmark_shared/config.py`, but the lengths are fixed values, not distribution strings). |

## Export the artifact

The Quick examples below serve a pipeline artifact from `max export`, which
records the graphs, the sizing, the sampler and the KV cache. Export it with
engine-benchmark's default sizing (32 / 2048):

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
./bazelw run //max/mach/tools:generate_workload -- \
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

## Speculative decoding smoke

The benchmark can run the Mach speculative decoding path directly, without
gRPC. A spec run serves every forward from the fused spec MEF, which `--model`
names, so it takes no `--sampler`. Gemma 4 has no registry entry, so it cannot
run this smoke: its MTP artifact needs `--spec-model-path`, which the harness's
artifact boot does not pass.

```sh
MACH_ENGINE_SPEC_STATS=1 cargo run -p engine-benchmark --release -- \
  --model-id <registry-id> \
  --weights ~/models/<target> \
  --max-batch-size 16 \
  --max-length 4096 \
  --dataset-name random \
  --num-prompts 1 \
  --random-input-len 128 \
  --random-output-len 16 \
  --max-concurrency 1 \
  --temperature 0 \
  --ignore-eos \
  --spec \
  --num-speculative-tokens 3 \
  --spec-model-path ~/models/<draft> \
  --model ~/mefs/<model>-spec-bs16-4096.mef
```

Use `MACH_ENGINE_SPEC_STATS=1` to print attempted batches, committed batches,
fallback batches, committed rows, accepted draft tokens, and average accepted
length. Use `MACH_ENGINE_SPEC_TIMING=1` to split the MAX-backed spec path into
input-map build time, MAX execution time, output parse time, and total wall
time. MAX-backed spec benchmark runs also fail if the spec path does not commit
any rows, if the observed fallback rate exceeds `--max-spec-fallback-rate`
(default `0.0`), or if engagement falls below `--min-spec-engagement-rate`. Use
`--min-spec-avg-accepted-len` to make an acceptance-rate target part of the
benchmark contract rather than a manual post-run check. Use
`--parity-reference-result <baseline.json>` on greedy spec runs to compare
generated tokens against a baseline JSON result file token-for-token.

Spec flags beyond `--spec`:

- `--num-speculative-tokens` also takes a comma-separated list of values and
  inclusive `a-b` ranges (e.g. `2,3,4,5`), which turns
  [adaptive verify width](../../docs/speculative-decoding.md#adaptive-verify-width)
  on when `--spec` is set and at least two distinct widths remain; the
  largest width is K and must match the export.
- `--num-speculative-tokens-per-batch-size` schedules the verify width by
  per-replica decode batch size instead; it cannot combine with a list.
- `--adaptive-speculative-min-batch-size` sets the smallest decode batch,
  as the widest DP replica's rows, that may verify below K; it needs a list.
- `--adaptive-speculative-cost-context-length` sets the cache length every
  row holds when boot times each adaptive width's replay.
- A MEF exported with `gen_mef --per-row-verify` reads the calibrated
  survival of its stored draft scores
  ([per-row verify](../../docs/speculative-decoding.md#per-row-verify));
  its sidecar names the score source (`--draft-score-source`).

`--parity-reference-result` is bit-exact by default (`--parity-tolerance 0.0`),
which is correct for spec decode and any run batched the same way as the
baseline. Greedy decode is not bitwise-stable across batch compositions,
though: bf16 tiling in the attention/matmul kernels flips near-tied logits, so
a run batched differently from the baseline (e.g. overlap, or a different
`--max-concurrency`) diverges on a few streams even with identical
logic — the baseline diverges from itself at roughly 9% across concurrency 8
vs 16. For such runs, set `--parity-tolerance <fraction>` (e.g. `0.1`): when the
fraction of diverging requests is within tolerance the run logs a warning and
passes; above tolerance it still fails with the same `greedy parity mismatch`
error. Keep the default `0.0` for bit-exact gates.

The fused spec MEF must match the engine's Gemma MTP input-slot ABI. Each KV
group is **8** slots wide (`GEMMA_MTP_KV_SLOTS_PER_GROUP`: MAX `#89632` split
`max_lengths` into two scalars, widening the group 6 → 7, and MAX `#99209`
added `page_stride`, widening it 7 → 8), and the adapter's `SpecSlotLayout`
derives the total from that and `GEMMA_MTP_KV_GROUPS`: **36** inputs for a
single-device MEF, **56** for TP2. A spec MEF whose input count differs from
the adapter (e.g. an older 32-input MEF against the 36-slot adapter) fails
input-spec validation at startup with
`fused spec MEF declares N inputs; adapter wires M (graph ABI drift)`, and the
engine exits: a spec boot has no other forward. Regenerate the spec MEF with
the same checkout that built the engine
(`./bazelw run //max/mach/tools:gen_mef -- --speculative-method mtp ...`).

### Non-greedy spec distribution gate

`scripts/regression_spec_vs_target.py` checks a stochastic spec run against its
own live-verified target distribution. It intentionally does **not** use eager
decode as the reference: the original DISTINF-119 eager-envelope criterion was
replaced after the investigation showed that eager decode and prefill-like spec
verification can take measurably different numerical paths on near-degenerate
distributions. The gate validates the narrower property that the K>0 spec
commit path samples from the target logits it is handed. Its fixture and golden
are Gemma 4 31B's, and `spec_dist_harness` boots only a registry entry, so the
gate cannot run until the harness serves Gemma 4's artifact.

The path-preserving fixture uses prompt tokens `2,106,1645,108,236798`,
conditions on generated position 0 being `236789`, and tests generated
position 1. The provenance stream must confirm that position 1 comes from a
K>0 spec step, not the K=0 prefill/bonus path.

```sh
CAP=/tmp/spec-dist-gate
mkdir -p "$CAP"

# Small debug-MEF run for live target/phase validation.
MACH_ENGINE_SPEC_STATS=1 \
MACH_SPEC_PROVENANCE=1 MACH_TARGET_LOGITS_FILE="$CAP/live_logits.bin" \
cargo run -p engine-benchmark --release --bin spec_dist_harness -- \
  --model-id google/gemma-4-31B-it \
  --weights ~/models/gemma-4-31B-it \
  --device 0 --spec --num-speculative-tokens 3 \
  --spec-model-path ~/models/gemma-4-31B-it-assistant \
  --model ~/mefs/gemma-4-31b-it-spec-stochastic-debuglogits-bs16-4096-7c6d833-nu5.mef \
  --prompt-tokens 2,106,1645,108,236798 --num-seeds 700 \
  --seed-base 5000000 --max-new-tokens 4 \
  --temperature 1.0 --top-k 262144 --top-p 1.0 \
  --output "$CAP/live_committed.jsonl" 2>"$CAP/live_prov.stderr"

# Large production-MEF run for the distribution statistic. Keep logits off here.
MACH_ENGINE_SPEC_STATS=1 \
MACH_SPEC_PROVENANCE=1 \
cargo run -p engine-benchmark --release --bin spec_dist_harness -- \
  --model-id google/gemma-4-31B-it \
  --weights ~/models/gemma-4-31B-it \
  --device 0 --spec --num-speculative-tokens 3 \
  --spec-model-path ~/models/gemma-4-31B-it-assistant \
  --model ~/mefs/gemma-4-31b-it-spec-stochastic-bs16-4096-7c6d833-nu5.mef \
  --prompt-tokens 2,106,1645,108,236798 --num-seeds 15000 \
  --seed-base 8000000 --max-new-tokens 4 \
  --temperature 1.0 --top-k 262144 --top-p 1.0 \
  --output "$CAP/committed.jsonl" 2>"$CAP/prov.stderr"

python3 max/mach/crates/engine-benchmark/scripts/regression_spec_vs_target.py \
  --committed "$CAP/committed.jsonl" --prov "$CAP/prov.stderr" \
  --live-committed "$CAP/live_committed.jsonl" \
  --live-prov "$CAP/live_prov.stderr" --live-logits "$CAP/live_logits.bin" \
  --golden max/mach/crates/engine-benchmark/scripts/pathfix_pos1_golden.npy \
  --golden-sha256 1d0e8cf8d143af7245e8092acb78642fa6756fc232ac2745531a1b03d11cd563 \
  --prefix 236789 --pos 1 --min-n 10000
```

The script fails if the large-run provenance or small-run live logits are
omitted; the path and live phase/row checks are part of the gate, not optional
reporting. Use `--selftest` for the no-GPU calibration and power check of the
statistical threshold.

Startup refuses `--spec` with in-flight batching unless
`MACH_ENGINE_SPEC_ALLOW_IN_FLIGHT` is set. Every spec MEF but `DFlash2` and
`DSpark` outside MiniMax-M3.1's data-parallel EP layouts captures; sampled rows
ride it on a stochastic export with `per_row_sampling_acceptance`. A `--spec`
run chunks prefill unless `--no-enable-chunked-prefill` is passed.

The GPU sampler MEF is safe to combine with multi-prefill. An earlier
`CUDA_ERROR_MISALIGNED_ADDRESS` on batched Gemma prefill (which surfaced at
the sampled-token copy and was originally guarded against here) was a KV
lookup-table padding bug fixed by the padded-LUT contract; the guard has been
removed. Prefer the GPU sampler for multi-request benchmarks: host argmax
copies the full `[batch, vocab]` logits to host every step, which inflates
decode TPOT by several milliseconds at batch 16 on Gemma-4-31B.

## Spec performance matrix

Use the same workload file for each run, and write a JSON result file for every
variant. A standard MTP check should include:

- Baseline decode without `--spec`.
- MTP with `--spec`.
- At least one burst run (`--request-rate 0`) and one rate-limited run.
- Runs with `--max-concurrency` set to the target serving concurrency.
- `MACH_ENGINE_SPEC_STATS=1` for acceptance and fallback rates.
- `MACH_ENGINE_SPEC_TIMING=1` for input-map build, MAX execute, output parse,
  and total spec-step time.
- `--max-spec-fallback-rate 0` on MAX-backed spec runs unless the run is
  intentionally testing fallback behavior.
- `--min-spec-engagement-rate <target>` to catch decode batches that silently
  fall back before attempting spec.
- `--min-spec-avg-accepted-len <target>` for quality/performance acceptance
  gates once the workload's expected MTP acceptance is known.
- A greedy baseline JSON run, followed by an MTP run with
  `--parity-reference-result <baseline.json>`, to assert generated-token
  parity before quoting performance numbers.

Use these results to decide whether a multi-executor design is useful. If
`MACH_ENGINE_SPEC_TIMING=1` shows that MAX execution dominates spec-step wall
time, adding more Rust engine threads is unlikely to be the first v1 win on a
single GPU because the forwards still compete for GPU work. If host-side input
construction, scheduler advance, output parsing, or request/result handling
dominates, then a multi-executor or deeper overlap experiment is worth testing.
Even in the GPU-dominant case, a multi-executor experiment can still be useful
for host/GPU pipelining, but treat it as a follow-up optimization rather than
the default architecture.

For serving, set `MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS=<seconds>` to emit a
periodic `spec metrics periodic` log line from the engine driver. It includes
engagement rate, fallback rate, and average accepted draft length without
waiting for shutdown.

## Grammar runs

`--grammar` attaches a JSON-schema grammar to every request, enforced from the
first generated token, so each decode step pays for the token mask and the
masked sample. `--grammar-schema` overrides the default `{name, age}` object.
`gen_mef` builds the grammar-capable sampler by default; pass it as
`--sampler`. To price the mask, run the same shape with and without
`--grammar` and compare TPOT. The example serves Gemma 4 from a pipeline
artifact exported with `--enable-structured-output`, which holds that sampler:

```sh
cargo run -p engine-benchmark --release -- \
  --model-id google/gemma-4-31B-it \
  --model   ~/mefs/gemma-4-31B-it-bs16-4096.m \
  --weights ~/models/gemma-4-31B-it \
  --dataset-name random --num-prompts 32 \
  --random-input-len 128 --random-output-len 96 \
  --max-concurrency 16 --request-rate 0 \
  --device-graph-capture --temperature 0 \
  --grammar \
  --result-filename /tmp/gemma_grammar.json
```

Leave out `--ignore-eos`: the grammar ends a request when the object
completes, and forcing tokens past that point measures EOS-only masked steps.

`--grammar` combines with `--spec`. Drop `--sampler` and pass the fused spec
MEF as `--model`; its manifest must declare `bitmask_acceptance` (see
[gen-mef](../../tools/gen-mef/README.md)). Two caveats before quoting a
constrained-spec number:

- A random prompt at temperature 0 under a grammar yields degenerate,
  easily predicted output, so its draft acceptance overstates real structured
  output. For a representative number, send real prompts with a strict
  `json_schema` `response_format` through the orchestrator and read
  `avg_accepted_len` from the engine's `spec metrics periodic` log
  (`MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS=5`).
- The fused step computes `K + 1` masks per step, so a purely constrained
  workload can be slower with spec than masked single-token decode even when
  drafts are accepted. The win is on mixed traffic, where only the structured
  tail pays the mask.

## Overlap scheduling

Overlap runs the next step's host work (input-map build + the previous step's
output parse) concurrently with the GPU forward, fed by small device-side helper
graphs so decode tokens never round-trip to the host. It is **off by default**;
enable with `--overlap`. Overlap is a host-overlap lever, **not** graph
capture/replay: it targets TPOT/host bubbles. Spec-overlap has no env gate — it
follows `--overlap` plus the spec helper MEFs.

Build the helper MEFs once (defaults write into `~/mefs`):

```sh
./bazelw run //max/mach/tools:gen_overlap_helpers -- --mefs-dir ~/mefs
```

This writes five MEFs (helper graph name in parens):

| MEF                                            | Helper                          | Needed by                         |
|------------------------------------------------|---------------------------------|-----------------------------------|
| `overlap-realize-future-tokens-inplace.mef`    | `realize_future_tokens_inplace` | plain only                        |
| `overlap-update-cache-lengths.mef`             | `update_cache_lengths`          | spec only                         |
| `overlap-realize-draft-tokens.mef`             | `realize_draft_tokens`          | spec only                         |
| `overlap-realize-spec-next-tokens.mef`         | `realize_spec_next_tokens`      | spec only                         |
| `overlap-spec-realize-inplace-tp<N>-kv<G>.mef` | `spec_realize_inplace`          | spec only, under graph capture    |

### Plain-decode overlap (non-spec)

Needs the in-place helper only, eager or under graph capture:

```sh
cargo run -p engine-benchmark --release -- \
  --model-id <registry-id> \
  --model ~/mefs/<base>.mef --weights ~/models/<model> \
  --sampler ~/mefs/<sampler>.mef \
  --max-batch-size 16 --max-length 4096 --temperature 0 --ignore-eos \
  --workload ~/workloads/sharegpt-160.json \
  --request-rate 0 --max-concurrency 16 \
  --overlap \
  --overlap-realize-inplace-mef ~/mefs/overlap-realize-future-tokens-inplace.mef
```

### Spec overlap (overlap + MTP)

Spec-overlap engages automatically when `--overlap` is passed with `--spec`
and **all three** spec-only helpers; under graph capture
`--overlap-spec-realize-inplace-mef` is required too. If any required MEF is
unset, startup errors with `missing required artifact path(s): ...` naming the
missing flags.

```sh
MACH_ENGINE_SPEC_STATS=1 cargo run -p engine-benchmark --release -- \
  --model-id <registry-id> \
  --weights ~/models/<target> \
  --max-batch-size 16 --max-length 4096 --temperature 0 --ignore-eos \
  --workload ~/workloads/sharegpt-160.json \
  --request-rate 0 --max-concurrency 16 \
  --spec --num-speculative-tokens 3 \
  --spec-model-path ~/models/<draft> \
  --model ~/mefs/<model>-spec-bs16-4096.mef \
  --overlap \
  --overlap-update-cache-lengths-mef ~/mefs/overlap-update-cache-lengths.mef \
  --overlap-realize-drafts-mef ~/mefs/overlap-realize-draft-tokens.mef \
  --overlap-realize-spec-tokens-mef ~/mefs/overlap-realize-spec-next-tokens.mef \
  --overlap-spec-realize-inplace-mef ~/mefs/overlap-spec-realize-inplace-tp1-kv2.mef
```

Without `--spec`, `--overlap` drives plain-decode overlap and needs only the
realize helper; the spec-only MEFs are ignored. With `--spec`, the three
spec-only helpers are mandatory, so a missing one is a startup error rather than
a silent fallback to synchronous spec. A pipeline artifact holds its helpers as
graph roles, so a run of one, such as Gemma 4's, takes `--overlap` alone.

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
`spec_metrics` (when the executor exposes spec counters), and
per-request `requests[]`. Each request includes `generated_tokens` so greedy
baseline/spec runs can be compared for token parity. The JSON `spec_metrics`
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

- `--sampler` is required unless `--no-sampler` or `--spec` is given, so a run
  always records which sampler it measured. C++ requires it unconditionally.
  Matches `engine-cli`.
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
- A non-random `--dataset-name` is not sampled inline; pre-generate the
  workload with `tools/offline-benchmark/generate_workload.py` and pass it
  via `--workload <file>`. The offline benchmark engine's runners generate
  the same file in process from the shared dataset loaders, so a
  dataset-driven cell needs no manual step.

## Tests

```sh
cargo test -p engine-benchmark
```

Covers: percentile/mean, deterministic random workload, JSON workload
round-trip, strict-parse-rejects-malformed, NaN propagation for missing
timestamps. End-to-end run requires a real MEF + GPU; not in unit tests.
