# CPU cache-hit regression tests

These CPU-only tests exercise the real `engine-kv::pool::Engine` with synthetic
requests. They require no GPU, weights, tokenizer or network service. They
assert cache-hit quality and lifecycle correctness; they collect no timings and
produce no CSV files.

## Workload families

- AgentX-style growing parents and overlapping subagents share old and recent
  prefixes, with unrelated requests modeling tool gaps. The inspiration is the
  [AgentX methodology](https://inferencex.semianalysis.com/agentx), not a replay
  of its published workload or closed-loop serving scheduler.
- Long-chat multi-turn conversations use deterministic variable tool bursts
  and generated continuations. Proportions come from the repository's
  multi-turn log-normal serving workload:
  roughly 15k initial input, 7k incremental input and 460 output tokens, with a
  shared system prefix. CI scales lengths and session counts rather than
  sampling the production distribution or simulating real tool latency.
- Cold-root churn inserts unrelated histories between returns to useful
  sessions.
- Checkpoint-boundary branches probe old depths around checkpoint intervals.
- Shared-system fanout reuses common prefixes across diverging conversations.
- Delayed returns revisit histories after a burst of unrelated requests.

Thirty named tests cover these six families across five model geometries, each
at pressure and roomy capacities. Three additional tiny-page AgentX tests sweep
96, 192 and 1024 huge pages, including unaligned prompt ends. The
middle-capacity SWA case exposes losses that a tiny or roomy pool alone can
hide.

The helpers serve different purposes: `support/agentx.rs` uses tiny pages for
boundary and eviction-policy cases; `support/hybrid_agentx.rs` pins real model
geometry for the larger workload matrix.

Two additional controls repeat the same ordered set of distinct prompts twice.
A 100-prefix working set fits and must hit every reusable prefix on the second
pass. A 200-prefix working set exceeds the same cache and must get no hits on
its second pass, exposing cyclic LRU thrashing. Each prompt has one complete
page plus a final token that the engine must recompute. Thus 100% here means
all cache-eligible prefixes hit, rather than every prompt token being cached.

## Model geometry

The tests replay plans pinned in
[`hybrid_agentx.rs`](../crates/engine-kv/tests/support/hybrid_agentx.rs),
preserving the models' page sizes, byte costs, ratios and recurrent coupling. CI
scales metadata arena capacity using full-page byte equivalents; it allocates no
GPU memory. Geometry assertions also check the usable huge-page count for a 500
GiB KV arena: `floor(500 * 2^30 / huge_page_bytes) - 1`, excluding null page 0.
The budget excludes weights and workspace.

| Model                   | Page tokens | Huge-page bytes | Usable huge pages at 500 GiB |
|-------------------------|------------:|----------------:|-----------------------------:|
| Llama 3.1 8B, TP1       |         128 |      16,777,216 |                       31,999 |
| Gemma 4 31B, TP1        |         128 |     104,857,600 |                        5,119 |
| Qwen 3.8 27B NVFP4, TP1 |         256 |     754,974,720 |                          710 |
| MiniMax M3 NVFP4, TP1   |         128 |      14,942,208 |                       35,928 |
| MiMo V2.6 Flash RL, TP4 |         128 |      30,670,848 |                       17,503 |

NVFP4 in a model name names the checkpoint and does not imply that KV tensors
use that format. Leaf bytes are the ones `hybrid_agentx.rs` pins.

## Assertions

Each model/workload test declares its numerical minimum hit rates directly in
Rust. Integer rate thresholds are parts per million: 642,000 means 64.2%.
Pressure and roomy runs assert token-weighted cache-hit floors, positive reuse
opportunity and zero hits on unrelated roots. Pressure runs must evict. Every
admission checks cached tokens against an independent complete-page prefix
oracle and validates pool invariants after every admission, including active
shared requests, and at the end of each replay. Request counts are checked after
every admission and release; idle boundaries also verify holders and leases.
The oracle
ignores checkpoint availability and is an upper bound, not an achievable target.

The baseline model floors come from unchanged main at `c3793b75`, including
its byte-priced window anchors. They allow the smaller of two percentage points
or 20% relative loss, rounded down to 0.1 percentage points. The intrusive-list
allocator raises many floors to lock in its measured hit rates, each cited in a
comment beside its case. Three floors that main met only by
departing from LRU are set near an ideal block-level LRU bound on the same
trace, cited beside each: `minimax_shared_system` (64.3%, bound 65.9%),
`large_minimax_agent_branches` (48.5%, bound 49.6%) and
`large_mimo_agent_branches` (45.4%, bound 46.1%). The tiny-page cases allow
about two percentage points of headroom from their original `e3a1d07`
baseline. All cases keep the same traces and pool capacities.

```bash
cd max/mach
cargo test -p engine-kv --no-default-features --test it -- agentx_workload::
cargo test -p engine-kv --no-default-features --test it -- cache_working_set::
cargo test -p engine-kv --no-default-features --test it -- hybrid_agentx_workload::
```

These are ordinary Cargo integration tests, included in Mach presubmit by
`cargo test --locked --workspace` and the separate pure-pool command
`cargo test --locked -p engine-kv --no-default-features`. Draft PRs skip the
expensive Mach jobs; marking a PR ready runs them.

On Coder, a named case usually finishes in about 30 seconds or less, excluding
compilation. That figure is informational only: nothing asserts a duration, and
the suite has no latency percentiles, timing hooks, benchmark executables or
baseline data files.

## Small retention controls

`full_lru_recovery` isolates the packing loss with 23 huge pages and three
Full leaves at ratios 19/1/8. It replays an eight-page parent, a one-page child
and alternating twelve-page scan requests. Two companion tests change the hot
prefix and alternate parent sizes without child traffic. The recorder stores
content tags and checks references; it allocates no KV tensors.

The baseline assertions require 55 cached parent pages over twelve rounds,
55 after a hot-prefix change, and 88 across the alternating-parent trace.
These controls prevent a policy from recovering one trace by indefinitely
protecting obsolete cache entries.

## Larger allocator regressions

The allocator change adds ten larger AgentX-style and long-chat cases plus
five named AgentX-style cases that actually instantiate metadata for the
500 GiB capacities in the table above. These cases still allocate no KV tensors.
The 500 GiB cases run 16 sessions for three turns, starting with 1024 pages and
adding 64 pages per turn, with two overlapping branch requests per session turn.
Llama, Gemma, Qwen and MiniMax insert one unrelated 1024-page request per turn
(192 requests total). MiMo inserts four unrelated 4096-page requests per turn
(336 requests total), because its inexpensive Full pages otherwise make this
trace fit in the pool. All five cases assert actual eviction.

The cold traffic deliberately creates pressure rather than reproducing the
AgentX request distribution. Alongside raw token hit rate, these tests assert
the fraction of the independent prefix oracle recovered by the pool. This
prevents the intentionally cold-heavy denominator from hiding reuse quality;
The MiMo and Qwen floors lock in what the leaf-block pool measures, about
1.5 points below it. Checkpoint availability still makes the oracle an upper
bound. The remaining numerical floors allow the same modest headroom as the
smaller cases.

| 500 GiB case | Minimum raw hit rate | Minimum cached/oracle tokens |
|--------------|---------------------:|-----------------------------:|
| Llama        |                35.5% |                        62.3% |
| Gemma        |                34.5% |                        60.5% |
| Qwen         |                35.1% |                        61.2% |
| MiniMax      |                35.5% |                        62.3% |
| MiMo TP4     |                 7.7% |                        97.4% |

Larger cases retain request-count checks on every request and holder, lease and
usage checks at every idle boundary. Full structural checks run after admission
throughout every eighth cohort (every thirty-second cohort for the
metadata-heavy 500 GiB cases) and at the final boundary. The smaller tests
check every admission, including active shared requests, and the final
boundary. The larger named cases take about as long as the smaller ones; the
workload code has no clocks or timing assertions.

```bash
cd max/mach
cargo test -p engine-kv --no-default-features --test it -- large_cache_workloads::
```

## Retirement and duplicate pages

After publishing completed pages, every retirement deduplicates matching Full
and Window pages onto the existing canonical physical page. Direct `commit`
calls only publish pages. Mutable recurrent working state is not deduplicated.
A canonical page still being loaded is not readable and is retried later.
Below the pool's pack floor, a canonical page in an evictable huge page is not
claimed: the slot stays private, and dedup retries only once an evictable huge
page changes or the pool leaves the floor.

Future request metadata uses the canonical ID. Forwards already queued with the
private ID keep that page referenced until their last reader retires; exports
created before deduplication also retain their own references. Cancellation and
rollback transfer those references into leases. New exports pin the current
slot IDs rather than retaining obsolete queued IDs. No physical ID already
queued for GPU work is freed early or rewritten in place.

## Separate host-overhead benchmark

Use the existing
[`pool_host_cost`](../crates/engine-kv/benches/pool_host_cost.rs) benchmark;
only its parked-page count accessor follows the new pool API:

```bash
cd max/mach
cargo bench -p engine-kv --bench pool_host_cost
```

It measures admission, prefill, decode and release across MiniMax and Gemma
plans and three cache occupancies. It reports mean and p99 time and checks the
effect of doubling pool capacity, using CPU bookkeeping without allocating GPU
memory. Keep those latency results separate from cache-hit assertions. See
[CPU micro-benchmarks](micro-benchmarks.md) for its methodology and options.

## Related docs

- [KV cache](kv-cache.md) — the pool's page geometry, prefix cache and
  eviction rules these assertions cover.
- [Jenga KV principles](jenga-kv-principles.md) — the one-arena, one-leaf
  invariants the pool must keep.
- [CPU micro-benchmarks](micro-benchmarks.md) — host-side cost measurement for
  the same pool, kept separate from hit-rate assertions.
- [GPU memory](gpu-memory.md) — how the pool is sized against a device's
  memory budget.
