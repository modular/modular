# Scheduler simulator

`sched-sim` replays a trace of requests through the engine's own scheduler and
KV pool in virtual time, on a CPU. A fitted step-time model stands in for the
forward pass. Use it to compare scheduling strategies against a latency SLA
before spending a GPU run.

It answers questions about one engine: how a policy flag, a batch size, a KV
pool size or a policy change moves TTFT, TPOT and throughput under a
given load. For a fleet of engines behind the orchestrator, see the
[cluster simulator](cluster-sim.md).

## What is real and what is modeled

The simulator builds its scheduler with
`engine_driver::artifact::simulated_scheduler`, the same code an engine booted
from a pipeline artifact (`--model <dir>.m`) runs, so the code it measures is
the code the engine runs.

| Part                                               | In the simulator                                                   |
|----------------------------------------------------|--------------------------------------------------------------------|
| Admission, batching, chunked prefill, DP placement | The engine's `Scheduler` and `DefaultSchedulingPolicy`             |
| KV pool, prefix cache, eviction, preemption        | The engine's `UnifiedKvCache`, with the model's real geometry      |
| Cross-replica prefix copies                        | The cache's side-stream copies, over a [simulated copier](#copies) |
| Host and disk KV tier                              | The engine's `LeafTier`, over a [simulated store](#host-tier)      |
| Time the scheduler decides on                      | A virtual clock, through `engine_sched::Clock`                     |
| The forward pass                                   | The [step-time model](#step-time-model)                            |
| Speculative decoding                               | Not yet: see [limits](#limits)                                     |
| The client                                         | The [trace](#trace-format)                                         |

The loop is the engine's synchronous one: construct a batch, run it, commit
it. With nothing to run, the clock jumps to the next arrival, or to the time
the engine's idle loop would look again.

A request sent in answer to a completion misses the step the engine builds
next, as it does with a real client: the engine constructs that step right
after it commits one, before any client has seen the tokens.

## Run it

The crate links `libmax` and the engine's native shims through `engine-core`
and `engine-driver`, like every engine crate, so
build the native libraries first: see
[building and running](build.md#route-b--raw-bazel--cargo). Then run the
binary with a configuration and a trace:

```bash
cargo run --release -p sched-sim -- \
  --config max/mach/crates/sched-sim/example/gemma-4-31B-1xB200.json \
  --trace max/mach/crates/sched-sim/example/trace.jsonl
```

`--set` overrides one value of the configuration by its dotted path, so a
sweep is a shell loop:

```bash
for hold in 0 500000 2000000; do
  cargo run --release -p sched-sim -- \
    --config max/mach/crates/sched-sim/example/gemma-4-31B-1xB200.json \
    --trace max/mach/crates/sched-sim/example/trace.jsonl \
    --set artifact_patch.engine_config.parallel.dp=4 \
    --set 'artifact_patch.engine_config.devices=[{"type":"gpu","id":0},{"type":"gpu","id":1},{"type":"gpu","id":2},{"type":"gpu","id":3}]' \
    --set engine.dp_prefill_max_hold_us=$hold \
    --set load.concurrency=32
done
```

`--requests <path>` also writes one JSON line per request. A run is
deterministic: the same configuration, trace and seed give the same output.

## Configuration

The configuration is one JSON file; see
[`example/gemma-4-31B-1xB200.json`](../crates/sched-sim/example/gemma-4-31B-1xB200.json).
The deployment comes from a pipeline artifact, as `engine-cli --model <dir>.m`
takes it, and the flags from the configuration.

| Field            | Meaning                                                                                                                                                                                                                                                                            |
|------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `artifact`       | A pipeline artifact: its `.m` directory or its `artifact.json`, relative to the configuration's directory.                                                                                                                                                                         |
| `artifact_patch` | A JSON merge patch over the artifact's sections, such as `{"engine_config": {"parallel": {"dp": 4}}}`. Optional.                                                                                                                                                                   |
| `kv_pool_gib`    | Each device's KV pool: `pool_gib` of the engine's `unified KV pool sized` boot line.                                                                                                                                                                                               |
| `engine`         | `enable_prefix_caching`, `max_queue_size`, `no_enable_in_flight_batching`, `dp_prefill_max_hold_us` (`0`, the default, is off), `dp_prefill_balance_threshold` (`null` is the boot's `0.75`), `enable_dp_cross_replica_prefix_copy`, `host_offload_max_gb`, `disk_offload_max_gb`. |
| `policy`         | The fields of `DefaultSchedulingConfig`. One left out takes engine-cli's default for its flag.                                                                                                                                                                                     |
| `step_time`      | The step-time model's coefficients, and the [copies'](#copies) and [tier's](#host-tier) links.                                                                                                                                                                                     |
| `spec`           | A speculative decoder the simulator prices and commits for: `k` drafts a row, `accept_len` tokens a row commits a verify step, and `mixed_verify`. Optional; see [Speculative decoding](#speculative-decoding).                                                                    |
| `load`           | `concurrency` or `rate`, and optionally `ramp_s`, `duration_s`, `warmup_s` and `think_time`.                                                                                                                                                                                       |
| `sla`            | `ttft_s` and `tpot_ms`, for the report's attainment. Optional.                                                                                                                                                                                                                     |
| `seed`           | Seeds open-loop arrivals and think times.                                                                                                                                                                                                                                          |
| `gpus`           | The physical GPUs per-GPU throughput divides by; left out, the artifact's devices. A synthetic artifact that models several GPUs as one device sets it.                                                                                                                            |
| `notes`          | Free text, such as where the step times were fitted.                                                                                                                                                                                                                               |

- Only the artifact's `engine_config`, `kv_cache` and `tokenizer` sections are
  read; no graph, weight or device. They give the devices and their
  data-parallel degree, the rows and prompt tokens a step takes per replica,
  the maximum length and the KV pool's layout.
  [`testdata/artifacts/gemma-4-31B-it.json`](../crates/sched-sim/testdata/artifacts/gemma-4-31B-it.json)
  holds Gemma 4 31B's.
- The artifact boot sets the prefill budget from the artifact and caps no
  row's chunk, so a configuration that sets `policy.prefill_token_budget` or
  `policy.ring_prefill_width` is refused. Change the budget with
  `artifact_patch`.
- `engine` and `policy` take the values the flags resolve to; the field
  comments in `config.rs` name each flag. engine-cli's
  `the_simulators_default_policy_is_the_artifact_boots` test keeps the
  defaults in step with a command line that passes none.
- `load.concurrency` keeps that many sessions in flight and starts the next
  when one ends. `load.rate` starts sessions at Poisson arrivals a second.
- `load.think_time` replaces the trace's `delay` after each reply with a
  fresh draw: `{"exponential": {"mean_s": 2.0}}` or
  `{"lognormal": {"median_s": 1.0, "sigma": 1.0}}`. When a reply releases
  several requests, the draw replaces the earliest one's `delay` and the others
  keep their offsets from it, so requests sent side by side stay side by side.
  A session's first request keeps its `delay`. With `load.rate` it makes an
  open-loop load: sessions arrive on their own, each turn follows its reply
  after the drawn wait, and load does not wait for the engine as
  `load.concurrency` does. Each draw follows `seed` and the request that
  replied, so policies compared on one seed see the same think times.
- `load.duration_s` stops sending. Requests in flight still finish. The
  report covers requests sent from `load.warmup_s` on; its rates count the
  tokens and completions from `load.warmup_s` to `load.duration_s`.

## Step-time model

The simulator knows one thing about the model: how long a forward takes. One
replica's forward costs:

```text
fixed_ms + row_ms * rows + token_ms * tokens + pair_ms * pairs / 1e6
```

- A row that feeds `n` tokens over `ctx` cached ones adds `n` tokens and
  `n * ctx + n * (n + 1) / 2` pairs, the causal attention it computes. A
  decode row feeds one token, a prefill row its chunk, and a row of a verify
  step its drafts as well.
- Data-parallel replicas run in one forward, which takes as long as the
  slowest.
- `step_time.decode` prices a step of decode rows only, and
  `step_time.prefill` a step that carries prompt tokens.

The engine and the simulator take a step's rows, tokens and pairs from one
function, `ReadyBatch::replica_loads`, so a model fitted on the engine's
steps prices the simulator's the same way.

### Speculative decoding

The scheduler runs without a drafter, and `spec` stands in for one in what a
step costs and commits. A step with decode rows and no prompt tokens is a
verify step: it is priced as `k` drafts a row, and each row commits
`accept_len` tokens on average, the fraction spread over rows and steps
without randomness. With `mixed_verify` a step that carries prompt tokens
verifies too; without it such a step commits one token a row, as a served
step without mixed verify runs at K = 0.

The flag defaults a speculative boot resolves from mixed verify, data-parallel
mixing and the data-parallel prefill hold, do not see `spec`; set them in
`engine`. The MiniMax-M3.1 EP8/DP2 example with DSpark K=7,
[`m31-ep8dp2-b200.json`](../crates/sched-sim/example/m31-ep8dp2-b200.json),
sets `spec.mixed_verify`, as the M3.1 stage serves it with
`--enable-spec-decode-mixed-batches`: its steps mix, as a boot without a
drafter's do, and a mixed step verifies.

### Copies

Some KV copies run off the compute stream, and a request waits for its own as
for a tier load: the forward pass never does. The KV cache's bookkeeping is
the engine's (the pins, the request's `Loading` state, the landing); the
simulator moves no bytes and times each batch over a link:

```text
fixed_us + bytes / gib_per_s
```

A link runs one batch at a time, so a batch also waits for the one before it.
The engine sees a copy land when it next polls the cache: when it builds its
next step or, while it has nothing to run, every 1 ms for a peer copy and
every 10 ms for a tier load or save, as the engine's idle loop does.

- `step_time.peer_copy` prices a cross-replica prefix copy
  (`engine.enable_dp_cross_replica_prefix_copy`), one batch a destination
  device a step, by the bytes it moves to that device. The engine runs these
  on a side stream per GPU when the GPUs have peer access, as B200s do.
  Default `{"fixed_us": 30, "gib_per_s": 300}`: NVLink 5 moves 900 GB/s a
  direction, derated for batches of page-sized pieces, and `fixed_us` stands
  for a batch's launch and fence. Neither is measured yet: time a copy's
  completion on B200 before reading absolute TTFTs. The submit's host time,
  about 250 µs at 256 pieces on the driver C interface, is host time, which
  the simulator leaves out.

### Host tier

`engine.host_offload_max_gb` attaches a host KV tier, as the flag of that
name does, and `engine.disk_offload_max_gb` a disk level beneath it (`0`
turns it off; left out, it is twice the device pools, as the engine sizes
it). The scheduler-facing half is the engine's: the cache's `LeafTier`
decides what to save, which hits to load and when a load lands. The
simulator replaces the connector with a store in `src/tier.rs` that keeps
the same books by block: a lookup counts a block once its save has landed;
a load is all or nothing and a disk hit is read into a host block first; a
save skips a block the tier holds and drops one it has no room for, and
writes through to disk, holding its host block until the write lands; a
block evicts least recently used, and a released request's touch refreshes
it on both levels, each leaf in its own recency order.

Each transfer is priced over a link of `step_time.host_tier`:

| Link         | Moves                                     | Default                              |
|--------------|-------------------------------------------|--------------------------------------|
| `h2d`        | An onload, a link per device              | `{"fixed_us": 20, "gib_per_s": 48}`  |
| `d2h`        | An offload, a link per device             | `{"fixed_us": 20, "gib_per_s": 48}`  |
| `disk_read`  | A disk hit into host, one a node          | `{"fixed_us": 100, "gib_per_s": 25}` |
| `disk_write` | A landed save written through, one a node | `{"fixed_us": 100, "gib_per_s": 25}` |

The PCIe rate is the 2026-09 dKV and host-tier A/B on B200 (10.77 GiB in
55.5 ms over four GPUs, llama3.1-8B), the disk rate eight `O_DIRECT` streams
on that node's NVMe. Both are placeholders until the tier's own transfers
are timed on B200.

### Fit the step times

The coefficients come from a real run of the deployment you want to model:

1. Serve the deployment as it will run, the engine behind the orchestrator
   ([serving behind the orchestrator](orchestrator-serving.md)), with
   `MACH_STEP_LOG=<path>` in the engine's environment. Drive it with the
   benchmark you want to predict. The engine writes one line per executed batch:

   ```json
   {"kind":"decode","at":3.250117,"ms":14.213,"replicas":[[12,12,480212],[11,11,455903]]}
   ```

   `at` is when the step started, in seconds from the first one. `ms` is the
   time the `max.batch.execution_time` metric records: the forward, and under
   overlap the time from the previous step's completion to this one's. Each
   replica is `[rows, tokens, pairs]`.

   Under overlap a line has four more fields, which separate a step's launch and
   forward from the wait for the step ahead of it:

   | Field       | Meaning                                                                                 |
   |-------------|-----------------------------------------------------------------------------------------|
   | `end`       | When the step's retire returned, on the clock of `at`.                                  |
   | `launch_ms` | How long the launch call took. A synchronous step's forward is inside it.               |
   | `sync`      | The step ran inside its launch, not behind the step in flight.                          |
   | `retire`    | Where the loop retired it: `pipelined` after the next step launched, else a drain site. |

   The run must cover what you will simulate:

   - Batch size. Run at the highest concurrency you will simulate. A
     closed-loop run also passes through smaller batches as it starts and
     drains, so the fit holds below its concurrency and drifts above it.
   - Context length. A fit on short prompts does not know what attention
     over a long context costs: see [validation](#validation).

2. Fit the model and put the result in the configuration:

   ```bash
   ./bazelw run //max/mach/tools/sched-sim:fit_step_time -- /path/to/steps.jsonl
   ```

   It prints the `step_time` section and, per step kind, the fit's relative
   error over the log. The fit keeps every coefficient non-negative.

   `--check <log>` reports the fit's error on a log it was not fitted on.

Each fitted cost carries `fitted_to`: the most rows, tokens and pairs a
replica ran in the steps it was fitted on. A simulated step larger than that
is priced by extrapolation. The summary counts those steps and warns about
them.

A fit holds for the model, layout, hardware and build it was measured on.
Without one, a run ranks strategies under the coefficients you give it and
does not predict latency.

### Check a simulated run against the served engine

A simulated run predicts a benchmark of the served engine when the two replay
the same sessions by the same rules. For an AgentX trace, the benchmark is the
serving benchmark's `aiperf` runner
([load generators](../../../utils/benchmarking/serving/README.md#load-generators)):

1. Start the engine with `MACH_STEP_LOG` set and the orchestrator in front
   of it, as for a [fit](#fit-the-step-times).

2. Configure your serving benchmark replay to match the simulator's trace
   settings (`trajectory-start-min-ratio` and `trajectory-start-max-ratio` set
   to the converter's values, no warmup requests per lane, and the same
   `max-concurrency` and `max-benchmark-duration-s`) and run it against the
   engine.

3. Fit the step log. Give the simulator the fit, the
   [converted trace](#agentx-traces), the same `load.concurrency` and
   `load.duration_s`, the engine's resolved scheduling flags, and its pool.
   The summary's `kv_pool` must match the `unified KV pool sized` line the
   engine logs at boot: under KV pressure, one huge page more or less changes
   which requests are evicted.

4. Compare the two request by request. `--requests` writes the simulator's
   requests. The benchmark keeps the client's in
   `aiperf_artifacts/concurrency-<n>/profile_export.jsonl`, in the
   `sweep-serving-*` directory it creates. Count the requests that finish
   inside the load window on both sides: `aiperf` drops a request still in
   flight at its deadline, and the simulator lets it finish.

The two runs still differ in what the client does:

- Timers. The harness sends a request once the requests it waits for are done
  and its recorded delay after its own agent's last request has passed. The
  trace counts one delay, from the last request it waits for. On an engine
  slower than the recording the trace sends such a request late by that
  delay: about 2 seconds or less for 9 requests in 10 in one check, and 12
  seconds at most.
- Idle time. The harness cuts a session's idle time as it runs, and the trace
  cuts the recorded idle time. A session that runs faster than it was
  recorded can sit idle longer in the simulator.
- The client's clock. TTFT and latency measured at the client include the
  orchestrator, about 25 ms at the median on prompts of up to 159,000
  tokens.

### Validation

The method above fits a step-time model from a step log; the measured
results are in [the dated validation record](internal/sched-sim-validation.md).
The live check is `--check <log>`, which reports the fit's error on a log
it was not fitted on.

## Trace format

A trace is a JSON Lines file with one session per line:

```json
{"requests": [
  {"prompt": [[0, 0, 12800], [7, 0, 640]], "out": 250},
  {"prompt": [[0, 0, 12800], [7, 0, 1920]], "out": 120, "delay": 3.5}
]}
```

Sessions are separated by whitespace, so one may span several lines.

| Field    | Meaning                                                                                                    |
|----------|------------------------------------------------------------------------------------------------------------|
| `prompt` | Spans `[stream, start, len]`: `len` tokens of content stream `stream`, from offset `start`.                |
| `out`    | Tokens to generate. The request ends on this count.                                                        |
| `after`  | Indices of the session's requests that must finish first. Left out, it is the request before this one.     |
| `delay`  | Seconds from the last of `after` finishing, or from the session's start, to sending. Left out, it is zero. |

- A token is a pure function of its stream and offset. Two prompts share a
  prefix exactly as far as their spans name the same content, so the prefix
  cache sees the sharing the trace describes.
- Streams are global to the file. A system prompt every session opens with is
  one stream they all name.
- `after` expresses parallel agents: two requests that both wait for request
  3 run side by side, and a request that lists both waits for the slower.
- Generated tokens never match a later prompt, so output is not reused as a
  prefix. A replayed benchmark behaves the same way, because its prompts are
  written before the run.

## AgentX traces

`max/mach/tools/sched-sim/agentx_to_trace.py` converts the SemiAnalysis AgentX
datasets, such as `semianalysisai/cc-traces-weka-062126-256k`, to this
format:

```bash
./bazelw run //max/mach/tools/sched-sim:agentx_to_trace -- \
  /path/to/traces.jsonl -o /path/to/agentx.jsonl
```

- Each 64-token content block becomes 64 tokens of the session's stream, so
  prefix reuse inside a session is the recorded one. Sessions share nothing,
  as in the dataset.
- The links follow the AgentX replay harness. A request waits for the
  requests of its own agent that had ended when it was sent, and its delay is
  the recorded gap after the latest of them. Requests an agent sent side by
  side stay side by side.
- A sub-agent starts at its recorded offset from the main-agent request
  before it: from that request's start when the two overlapped in the
  recording, and from its end otherwise. A main-agent request also waits for
  the sub-agents that had ended when it was sent.
- A stretch in which the session recorded no request is cut to `--max-delay`,
  300 seconds by default, the AgentX scenario's idle gap cap.

- `--trajectory-start-min-ratio` and `--trajectory-start-max-ratio` start
  each session partway through, as the harness does: the converter draws a
  ratio per session, uniformly between the two and seeded by `--seed`, and
  drops that fraction of the main agent's requests, with the sub-agents sent
  before the first kept one. Both default to 0, the first request. The
  AgentX scenario uses 0.25 and 0.75; set the same to predict its hit rate,
  since a session that starts partway through misses on its whole first
  prompt.

Run the result with `load.concurrency`, which matches the harness's
`--concurrency`.

## Output

The summary is JSON on standard output:

- `requests`: sent, completed, failed by the scheduler's reason, and rejected
  as `queue_full` or `too_long`.
- `ttft_s`, `itl_ms`, `tpot_ms`, `latency_s` and `queue_s`: the mean, the
  p50, p90, p95 and p99, and the max. `itl_ms` pools every gap between a
  request's output tokens. `queue_s` is the wait until a batch first carries
  the request.
- `tokens`: prompt tokens, those the prefix cache held at first scheduling,
  those of them loaded from the host tier (`tier`), and output tokens.
- `throughput`: requests and output tokens a second, and per device.
- `steps`: per step kind, the count, the mean rows, tokens and milliseconds,
  and the share of steps priced by extrapolation; and the share of time the
  device was busy.
- `preemptions`: times the scheduler took a request's KV pages for another,
  by its own count; and `recomputed_tokens`, the tokens whose KV was computed
  a second time. A preempted request whose pages were still cached when it
  came back computes none again.
- `in_flight`: the mean number of requests the scheduler held, queued or
  running.
- `data_parallel`: each replica's prompt tokens and decode rows, the steps
  that computed prompt tokens on only some replicas, each replica's time spent
  stalled on the slowest replica to end a step, and those stalls in steps
  with prompt tokens and in decode-only steps, in replica-seconds and as a
  share of those steps' replica time.
- `peer_copies`: the cross-replica prefix copies: batches, one per
  destination device a step, the GiB they moved, and the mean milliseconds
  from a batch's submit to its completion.
- `host_tier` (with a host tier): the onload wait per request that waited
  on one (mean, percentiles, max, in ms: from a load's start to the poll
  that saw it land, its loads summed), the loads (one per load plan, across
  its leaves) and those that failed, the GiB moved host to device, device to
  host and over the disk, and the saves the tier had no room for.
  `--requests` adds each request's `tier_tokens` and `onload_s`.
- `kv_pool`: the pool the planner laid out on each device: its huge pages,
  their size and the little pages each leaf fits in one.
- `sla.attained`: the share of sent requests that completed within the SLA.
- `warnings`: for example, that the trace ran out of sessions, or that steps
  were larger than any the step times were fitted on.

## Tests

Two kinds of test pin the scheduler's behavior on Gemma 4 31B, and run in
presubmit in a few seconds:

- `tests/schedules.rs`: small hand-written traces, each step's rows and
  tokens in `testdata/schedules/<case>.txt`, under one or more flag settings.
  They show what a flag does to the schedule.
- `tests/scorecards.rs`: seeded workloads (random chat, AgentX- and
  long chat sessions, a shared system prompt, a long prompt amid decoders)
  at DP1, DP4 and DP8, their TTFT, ITL, TPOT, throughput, prefix-cache hits,
  peer-copied GiB, tier hits and onload waits, and replica balance in
  `testdata/scorecards/<workload>.txt`. `agentx_spill` is AgentX sessions
  whose working set is twice the device pool, for the host tier.
  They show what a scheduling change does to performance. DP4 and DP8 price
  each replica with the 1xB200 fit. `long_chat_m31_low`, `_mid` and `_high`
  run MiniMax-M3.1 EP8/DP2 (`example/m31-ep8dp2-b200.json`) under open-loop
  long-chat sessions with prefix caching off at 0.04, 0.2 and 0.3 sessions a
  second, without the data-parallel prefill hold, with its default and with
  a fixed 2 s ceiling. `long_chat_m31_burst` runs the same arms at 0.15
  sessions a second with three times that from 300 s to 360 s.

A change that moves any number fails them. Regenerate the files, read the
diff and say in the PR what moved:

```bash
SCHED_SIM_REGEN=1 cargo test --release -p sched-sim --test schedules --test scorecards
```

The flags the tests cover, by engine-cli name:

| Flag                                                              | Schedules                                           | Scorecards                                                                |
|-------------------------------------------------------------------|-----------------------------------------------------|---------------------------------------------------------------------------|
| `--scheduling-strategy`                                           | `cached_followups_beside_long_prompts`              |                                                                           |
| `--enable-in-flight-batching` (`--no-`)                           | `in_flight_batching`, `dp_in_flight_batching`       | every workload                                                            |
| the artifact's `prefill_token_budget`                             | `dp_prefill_hold_kv_pressure`                       |                                                                           |
| `--enable-prefix-caching` (`--no-`)                               | `prefix_aware_prefill`, `multi_turn_prefix_reuse`   | on in every run                                                           |
| `--dp-prefill-max-hold-us`                                        | `dp_prefill_hold`, `dp_in_flight_batching`          | `dp-hold`: DP4, DP8; `long_chat_m31_*` at DP2                             |
| the artifact's `max_batch_size`                                   | `batch_size_cap`                                    |                                                                           |
| the artifact's `parallel.dp` (replica placement, prefix affinity) | `dp_placement`, `dp_prefix_affinity`                | DP4, DP8                                                                  |
| `--enable-dp-cross-replica-prefix-copy`                           | `dp_cross_replica_copy`                             | `p2p`: `shared_prefix`, `agentx`, `long_chat`, `agentx_spill` at DP4, DP8 |
| `--host-offload-max-gb`, `--disk-offload-max-gb`                  |                                                     | `offload`, `off+disk`: `agentx_spill` at DP1, DP4, DP8                    |
| both of the above                                                 |                                                     | `p2p+off`: `agentx_spill` at DP4, DP8                                     |

## Limits

- The scheduler runs without speculative decoding: an artifact whose
  `engine_config` records `speculative` is refused, and `spec` models a
  drafter only in step times and committed tokens
  ([Speculative decoding](#speculative-decoding)).

- Overlap scheduling is not modeled. It moves a freed seat, a page release or
  an admission by at most one forward.
- A request that fails, or is rejected, ends its session.
- A copy contends only with the copies on its own link: not with the
  forward's memory traffic, nor at a peer copy's source GPU.
- No disaggregation, grammar, or vision.
- The host tier's capacity is bytes in blocks under one LRU per level, not
  the engine's host pool layout, and a touch lands at once. The tier's
  cordon after a failed transfer counts wall-clock time, which a run spends
  little of.
- Host time is zero: a step costs its modeled device time only. The step
  log's `at` shows what the engine spends between forwards: 0.3% to 0.4% of
  forward time in the AgentX runs above.
- A step is priced by its rows, tokens and pairs, not by how the context is
  spread over the rows. On the engine today, a decode row with a far longer
  context than the rows batched with it slows the whole step, which the
  model does not price.

## Related docs

- [Scheduler simulator validation](internal/sched-sim-validation.md) — the
  dated record of the fitted model's error.
- [Cluster simulator](cluster-sim.md) — the same questions for a fleet.
- [Benchmarking](benchmark.md) — the GPU numbers the simulator is checked
  against.
- [Scheduling](scheduling.md) — the policy the simulator replays.
- [CPU cache-hit tests](kv-cache-hit-tests.md) — prefix-cache quality on a
  CPU.
