# Micro-benchmarks

CPU-only measurements of the engine's host-side code: the KV pool, the
scheduler, grammar enforcement, the CPU sampler. They run on a dev box in
seconds, with no GPU and no model.

Host work on the step path hides behind the GPU step until it outgrows it,
then the engine is host-bound and every millisecond is TPOT (see
[overlap scheduling](overlap-scheduling.md)). A cost that scales with the pool
or the batch passes every test and shows up only as lost throughput on a
production-sized run. A micro-benchmark finds it on a CPU first.

For end-to-end serving numbers see [benchmarking](benchmark.md); to find
where a live engine's time goes, see [profiling](profiling.md).

## Rules

- Release builds only (`--release`, or `cargo bench`). Debug builds distort
  the ratios, and some debug assertions run O(n) reference checks (the KV
  pool compares its indexes with full scans).
- None runs in CI as a timing. `cargo clippy --all-targets` compiles them all,
  so they must stay lint-clean.
- On a shared box, trust ratios between arms of one run over absolute times.
- No benchmarking crates: `criterion` and `divan` are not in `Cargo.lock`.
  Use `std::time::Instant` and a few lines of statistics.
- When you change code a micro-benchmark covers, run it before and after and
  put both numbers in the PR.

## Inventory

| Benchmark                 | Crate          | Kind                   | Measures                                                                                         |
|---------------------------|----------------|------------------------|--------------------------------------------------------------------------------------------------|
| `pool_host_cost`          | `engine-kv`    | bench, gates           | KV pool admit, commit, decode step and release over registry plans; fails if a 2x pool is slower |
| `pool_shapes`             | `engine-kv`    | bench, no gate         | The same operations on branch-shaped traffic, wide-tree eviction and hit lookup, eight plans     |
| `tier_publication`        | `engine-kv`    | bench, no gate         | Completed tier-load publication at growing prefix lengths, including cancelled short loads       |
| `decode_step_bench`       | `engine-sched` | ignored test           | Scheduler host time per decode step (`construct_batch`, `advance`) over the real pool, 16 rows   |
| `long_chat_step_bench`    | `engine-sched` | ignored test           | Scheduler host time per step under a multi-turn load with ~32k-token histories and eviction      |
| `launch_handoff_bench`    | `engine-sched` | ignored test           | M3.1 DSpark DI decode at 64 and 96 rows: construct details, advance, the batch's hand-off        |
| `construct_claim_bench`   | `engine-sched` | ignored test           | `construct_batch`, `claim` and `kv_poll` at M3.1 EP8/DP2, 32 to 64 rows, fake or slow tier       |
| `activate_bench`          | `engine-sched` | ignored test           | Activating a request from the prefill queue: linear scan against a side index                    |
| `grammar_step_bench`      | `engine-sched` | test, ignored arms     | Grammar mask refill, token feed and matcher fork cost per decode step, real Gemma 4 vocab        |
| `argmax_bench`            | `engine-rt`    | ignored test           | CPU argmax row scan at decode shapes, the default sampler's critical path                        |
| `vision_preprocess_bench` | `engine-rt`    | ignored test           | Media-pool cost per image and throughput, each `vision_preprocess` graph against its Rust path   |

Each file's module doc has its exact command and wall time. The two forms run
differently (from `max/mach/`):

```sh
# A bench target.
cargo bench -p engine-kv --bench pool_host_cost

# An ignored test: release, ignored tests only, output shown.
cargo test --release -p engine-sched --test decode_step_bench -- \
  --ignored --nocapture
```

Every benchmark links native libraries, which Bazel must build first (route B
in [building and running](build.md)). `pool_host_cost` needs `libmax` through
`engine-core`: without `bazel-bin` it fails to link with `cannot find -lmax`.
Only the pool's own tests, `cargo test -p engine-kv --no-default-features`,
build without it. `engine-rt` tests do not link on every dev box, so run
`argmax_bench` where the engine builds. `vision_preprocess_bench` also needs
`//max/mach:test_mefs`, which builds only on Linux.

## Scheduler construct, claim and kv_poll

`construct_claim_bench` times `construct_batch` at the M3.1-Flash `DSpark`
EP8/DP2 serving shape, with the `sched.construct.claim` and
`sched.construct.kv_poll` details broken out. The load is closed-loop, as the
serving client is: twice as many chat sessions as outstanding requests, so a
returning session's history has been evicted and its prefix comes back from
the tier. A fake tier stands in for dKV. It keeps every saved page, answers
lookups from them, and lands a posted load after two polls.

```sh
cargo test --release -p engine-sched --test construct_claim_bench -- \
  --ignored --nocapture --exact construct_claim_at_c48
```

- Arms: `construct_claim_at_c32`, `_c48`, `_c64`, `_c48_no_tier`, and
  `_c48_slow_store`. Run one arm per process, because a bigger heap from an
  earlier arm moves a later one.
- `_c48_slow_store` replaces the fake tier with the real per-leaf tier over a
  store that waits 1.8 ms per leaf lookup and 6.5 ms per leaf load post, the
  dKV store's means at c48 in production. It shows what those waits cost
  `claim`, which the instant fake hides. It takes about 90 s.
- It runs on a CPU, with no GPU or model, in about 15 s per arm. It links
  `libmax` like the other scheduler tests, so build the native libraries first.
- Each arm prints `construct_batch`, `claim` and `kv_poll` per step (mean,
  median and p99), for decode-only steps and steps with a prefill row. It also
  prints the tier loads per turn and the pages per load. A run that stops
  loading from the tier reads zero there, so a falling `kv_poll` shows up as a
  bench that stopped exercising it.
- `claim` is a heavy-tailed cost: its median is a few microseconds and its p99
  is the step that admits a returning session, so compare means and p99, not
  medians.
- `_no_tier` recomputes every evicted history instead. It separates the
  tier's cost from the pool's, but its steps are mostly prefill, so do not
  compare its per-step numbers with the tiered arms.
- The pairing hold is scaled to bench step time, because it reads wall time.
  The prefill share of steps is higher than a served run's, so read ratios
  between refs, not absolutes. The bench omits the dKV connector's own
  thread, the grammar mask walk and the device wait, so it measures the
  scheduler's compute and none of the time a served step spends waiting.
- Run it before and after a change under `engine-sched/src/scheduler/` or the
  pool's admission and tier paths, and put both means in the PR.

## KV pool host cost

`pool_host_cost` drives the pool's `Engine` the way the KV adapter does: an
admission with a prefix hit, the prefill forward's stamp, queued-op drain and
retire (commit), decode steps under a step grant with step metadata and the op
drain, and release with its lease dropped. The plans come from the registry:
MiniMax-M3.1 (fp8, with DSpark, and the packed NVFP4 layout), Gemma 4 for a
windowed leaf, Beam-1.0 with DFlash2 (fp8, TP4) for two window leaves that
share huge pages, and the hybrid Qwen3.8-27B for recurrent state. Each runs at
50%, 90% and 99% of the pool cached, with enough rows seated to hold the rest,
after a warm-up that types every huge page and turns the cache over twice, so
most huge pages are evictable and every admission allocates through eviction.

It prints the mean and p99 of each operation, then runs the same rows on a pool
twice the size and exits nonzero if any operation is more than `--bound` times
slower (default 3.0). Per-operation pool work should not depend on the pool
size.

```sh
cargo bench -p engine-kv --bench pool_host_cost -- [--bound 3.0] [filter]
```

- `filter` keeps the plans whose name contains it, such as `nvfp4`. A filter
  that matches no plan panics, so a stale one cannot pass the gate.
- The bound leaves room for cache effects: the same work on structures twice
  the size measured up to 1.45 times slower, with equal eviction counts per
  admission. A scan of every huge page per allocation or per fit check
  measured 1.8 to 2.7 times on the M3.1 plans.
- The default is 3.0 rather than the 1.6 a quiet machine stays under, because a
  loaded one pushed `commit` (a few microseconds per operation) to 2.5. Pass
  `--bound 1.6` on a quiet machine to catch a smaller scan.
- A second gate evicts a long cached conversation: up to 1M tokens, one turn
  or eight, each imported with no prefix hit as a decoder does. It fails if the
  cost per evicted page at 1M tokens is over 2 times that at 64K. Before the
  dead sweep skipped swept subtrees, the eight-turn 1M eviction took 759 ms,
  30 µs per page, against 0.6 µs after.
- Without `--bench` (`cargo test -p engine-kv --benches`) it is a smoke test:
  a small pool, a few admissions, then `check_invariants`.
- Run it after any change under `engine-kv/src/pool/`. It takes about 15 s.
- `--json PATH` writes every measurement, for
  [comparing two refs](#comparing-two-refs).

## KV pool on branch-shaped traffic

`pool_host_cost` admits prompts that share one prefix level, so its radix tree
is shallow. `pool_shapes` drives the same `Engine` over deeper and wider trees,
at 90% of the pool cached, on the plans above and DeepSeek-V4.1-Flash
(DP4 attention, EP4 experts), whose sliding window and compressed zones
take under 1 KB of KV per token outside the window: a 1.25 GiB pool caches
as many requests as 64 GiB does for the others. DeepSeek-V4.1-Flash runs
twice, once per way of rebuilding its compressor's state ring on a hit:

- `dsv41-replay`: bounded replay. The window and the ring are request-private,
  a hit is the compressed pages alone, and the 128 tokens before the hit are
  recomputed, which the hit rate counts as missed.
- `dsv41-rec`: no replay. The window is shared and the ring is checkpointed as
  recurrent state, so a hit ends where a rung and a window anchor both are.

Every request's own part ends off a page boundary, as production prompts do:

- `shared_system`: four 8K system prompts, each with many 1K user turns below.
- `multi_turn`: conversations of up to eight turns, each extending the last
  with the tokens it generated, so a hit is a long chain and every retire
  dedups the previous turn's pages. It runs with
  `EngineConfig::evict_superseded_prompt_end_windows` on, as a harness that
  sends generated tokens back exactly could.
- `multi_rethink`: the same conversations from a harness that strips the
  reasoning and re-renders the answer (64 new tokens), as DeepSeek's and
  Qwen's chat templates do, so each turn diverges from what was generated
  right after the previous prompt end. It runs with the engine defaults.
- `agent_fork`: a 6K trunk, three 1K middles below it, a unique tail, and output
  lengths from 64 to 512 tokens so release order varies.
- `image_chat`: `multi_rethink` conversations whose first turn sends an image
  of 256 to 1600 rows below a shared 1K system prompt. It runs on Qwen3.8-27B
  with the [embedding leaf](kv-cache.md#leaves) (`qwen38-27b+img`) only, and a
  turn whose KV hit ends before the image claims it from the leaf or writes it
  there.
- `image_qa`: single questions about 4,096 images whose popularity falls off as
  1/rank, under four 2K system prompts, on `qwen38-27b+img`. A repeat under its
  own system prompt is a KV hit. Under another, only the leaf can serve it.
- `evict_wide`: one admission that evicts half of a cached tree of 8 or 128
  branches below a 32K trunk, in microseconds per evicted page.
- `lookup`: `hit_pages` and `chain_keys` alone at 4K to 32K tokens. A change
  that leaves the hit path alone should show nothing here, which makes it a
  control for noise.

Each row prints the share of prompt tokens that hit and the pages evicted per
admission, so a scenario that stops doing what its name says is visible. An
image row adds the share of images inside the KV hit, the share of the rest
the leaf served or had no room for, and the images evicted per admission. A
hybrid plan prefills in 2048-token chunks, each ended where the pool's
`chunk_hint` says, as the scheduler does: its checkpoints publish only where a
forward ends, so a whole-prompt forward never hits a shared prefix.

```sh
cargo bench -p engine-kv --bench pool_shapes -- [--json PATH] [filter]
```

- `filter` keeps the rows whose `scenario plan` name contains it, such as
  `multi_turn` or `qwen`. A filter that matches nothing panics.
- It has no gate: absolute times depend on the machine. Compare two refs with
  [`kv-bench-compare`](#comparing-two-refs) and `--split`, which gives a row per
  scenario.
- It takes about 10 s. Without `--bench` it is a smoke test.
- Run it with `pool_host_cost` after any change under `engine-kv/src/pool/`.

## Tier-load publication

`tier_publication` measures `Engine::load_finished()` after the transfer has
completed. It restores 16K, 64K, and 128K tokens using the registry plans for
M3.1 with DSpark, Gemma 4, and Qwen3.8, covering full leaves, windows, and
recurrent rungs. Each plan runs two cases:

- A successful load for an active request.
- A cancelled request whose load lands only the first quarter of each full
  leaf's pages, plus all window and rung items. The incomplete full prefix
  keeps deeper windows and rungs private.

```sh
cargo bench -p engine-kv --bench tier_publication -- [--json PATH] [filter]
```

Admission, presence construction, cancellation, and invariant checks stay
outside the timer. Each sample averages four completions; the output reports
the mean and p99 of those batch averages after two warm-up batches. The item
count shows how much work each completion receives. A filter matches the
case and model name; a filter that matches nothing fails.

It takes about 5 s, requires native libraries, and runs a small invariant
smoke test under `cargo test --benches`. Timing has no gate: the pool's
`tests_scaling.rs` checks that prefix-index and list operations per page stay
flat as successful and cancelled short loads grow. Compare refs with
`kv-bench-compare --bench tier_publication --split` and record both results
in the PR.

## Comparing two refs

One run on a shared machine cannot show a change of 10%.
[`kv-bench-compare`](../tools/kv-bench-compare/README.md) builds a baseline and
a candidate ref, runs them in alternating pairs pinned to one CPU, and prints
the geometric mean over configurations of each operation's median, as the
numbers in a PR:

```sh
python3 tools/kv-bench-compare/main.py origin/main WORKTREE --cpu 12
```

Both sides run the benchmark source of your checkout, so a ref from before the
benchmark existed can be measured. Run it for any change a micro-benchmark
covers, and put its table in the PR. A benchmark that wants to be compared
accepts `--json PATH` (format in the tool's README).

## Adding a micro-benchmark

Pick the form by what it is for:

- A gate (a pass or fail on a ratio): a `[[bench]]` target with
  `harness = false` under the crate's `benches/`, run by `cargo bench`, exiting
  nonzero on failure. `cargo test --benches` runs the same `main` without the
  `--bench` argument; make that a fast smoke run, not the full measurement.
- A study (numbers a human reads): a `#[test]` in the crate's `tests/` marked
  `#[ignore = "microbenchmark; run with --release --ignored --nocapture"]`.

Either way:

1. Drive the real code path with production shapes: registry plans and model
   shapes, real page sizes, batch sizes the engine sees.
2. Use a fixed, seeded workload and warm it up to the steady state you mean to
   measure (a full cache, a long queue).
3. Time whole operations. `Instant::now` costs tens of nanoseconds, so time a
   batch of small operations and divide.
4. Report the mean and a tail (p99), and compare arms within one run.
5. Put the run command and the expected wall time in the module doc, and add a
   row to the inventory above.
6. Accept `--json PATH` if a change should be measurable across refs, so
   `kv-bench-compare` can report it.
7. If it needs the engine's `device` features or a model registry, gate the
   target with `required-features` so the crate's feature-less build still
   compiles.

## Related docs

- [KV cache](kv-cache.md) — the pool whose host cost the benchmarks measure.
- [Scheduler simulator](sched-sim.md) — the CPU-only scheduling comparison.
- [CPU cache-hit tests](kv-cache-hit-tests.md) — prefix-cache quality on a
  CPU.
- [Benchmarking](benchmark.md) — end-to-end serving numbers.
- [Profiling](profiling.md) — where a live engine's time goes.
