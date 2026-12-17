# AgentX session sim

`crates/engine-kv/tests/agentx_sim_workload.rs` runs the KV pool on its own
against concurrent agent sessions, with a simulated clock and step-time model.
It screens prefix-cache and pool changes in seconds on a CPU. Its
`glm53_flash_c48_replay` test replays the real AgentX trace the way the GPU
benchmark sends it, and reproduces the cache and latency effects that a B200
A/B measures.

## What the calibrated replay models

- **Trace.** The `semianalysisai/cc-traces-weka-062126` dataset aiperf
  replays, converted by `internal/tools/sched-sim/agentx_to_trace.py`.
  Its real prompt and output lengths, sub-agents, and idle gaps (capped at
  300 s) are kept. A reply's decoded tokens never appear in a later prompt,
  because the harness sends the recorded reply.
- **Client.** aiperf's agentic replay (`inferencex-agentx-mvp`) with 48 lanes:
  - Lanes take sessions in dataset order.
  - Each lane starts at an instant 25–75% through its session's recorded
    span. It re-sends each stream's last request before that instant as an
    unmeasured primer.
  - Each lane then sends 10 warmup requests with one output token. The
    30-minute window opens when every lane has drained.
  - A lane that finishes its session starts the next one at its first
    request.
  - At most 48 requests are in flight.
- **Engine.** GLM-5.3-Flash TP8 with MTP K = 5 on 8xB200:
  - 7,808-token prefill steps, and no in-flight batching: a step runs only
    prompt rows or only decode rows.
  - The measured MTP acceptance mix.
  - Step times fitted to the A/B's `MACH_STEP_LOG` with `fit_step_time.py`:
    median error 3.6%, summed prefill time within 0.5%.
  - The pool comes from the engine log's `pool_bytes` (93.4 GB), less the
    pinned pages and the KDA verify ring. The replay gets 0.85 of it, the one
    fitted constant (`GLM53_FLASH_POOL_CALIBRATION`).

## Run the calibrated replay

Build on the coder `cpu-only` pod, one build at a time. Convert the dataset
once:

```bash
python3 max/mach/internal/tools/sched-sim/agentx_to_trace.py \
  ~/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/*/traces.jsonl \
  -o ~/agentx-times.jsonl
```

Build the test binary in each tree you compare:

```bash
flock -o ~/artifact-exec/build.lock cargo test -p engine-kv --no-default-features \
  --features testing --release --test it --no-run
```

Run it in each tree. It replays 40 seeds, about 8 s each, on up to 14
threads:

```bash
target/release/deps/it-<hash> agentx_sim_workload::glm53_flash_c48_replay \
  --exact --ignored --nocapture
```

Each row is one seed. Pair the rows across trees by seed. A seed draws the
lanes' start instants and the MTP acceptance, so paired differences are much
tighter than either arm's spread.

Columns: `hit` is the cached prompt fraction; `req_s` and `out_tpm` are
throughput; `ttft_*` is time to first token in seconds, with no frontend or
tokenization time; `prefill_steps` and `decode_steps` count steps in the
window; `isl` and `osl` are the mean prompt and output lengths;
`zero_hit` is the share of requests that hit nothing; `zero_miss_share` is
their share of missed tokens.

## Calibration

GLM-5.3-Flash TP8, AgentX c48, against the B200 A/B of PRs 118761 (holds) and
119213 (in-forward checkpoints). Sim figures are means over 40 paired seeds;
± is 2 standard errors.

|                                               | B200                  | sim              |
|-----------------------------------------------|-----------------------|------------------|
| main cached fraction                          | 0.884 / 0.890 / 0.887 | 0.887            |
| main requests/s                               | 1.60 / 1.59 / 1.62    | 1.69             |
| main mean prompt / output tokens              | 143K / 946            | 156K / 982       |
| main zero-hit requests, their share of misses | 13.3%, 83%            | 14.2%, 86%       |
| holds vs main: cached                         | +1.2 pts              | +0.59 ± 0.17 pts |
| holds vs main: requests/s                     | +4.3%                 | +1.8% ± 0.5%     |
| in-forward vs holds: TTFT p50                 | −15%                  | −19.5% ± 0.7%    |
| in-forward vs holds: prefill steps            | −17%                  | −10.5% ± 0.4%    |

Both deltas have the GPU's sign, and the sim's sizes are within a factor of
two of it. The sim underestimates the holds win by about half, so read a sim
gain from holding pages as a floor. Absolute TTFT leaves out frontend time,
so compare TTFT only as a ratio between arms.

Before calibration, the synthetic `TraceShape::AGENTX` read about 0.93 hit at
48 sessions and showed no gain for holds.

## Known gaps

- aiperf splits a session's flat main-agent requests into separate agent
  chains by shared prefix (`weka_agent_chains.py`), so its roots and live
  streams differ from the converter's. Its requests are shorter, and more of
  them start cold. The pool constant absorbs that.
- The fit is for one model and load. For another model or concurrency, refit
  the step times from its step log and the pool constant against its
  measured main.
