# QCCL communication performance benchmark

Measures the performance characteristics of data moved by QCCL (the QAIC
collective-communication layer): latency, throughput, scaling with message
size, scaling with communicator size, device-to-device speed, and behavior
under many concurrent communicators.

Three pieces:

- `bench_qccl.mojo` — a `mojo_dragonfly_binary` that brings up one or more
  communicators on dedicated devices, times an op across a sweep of message
  sizes, and prints `QCCLBENCH,...` CSV rows.
- `run_qccl_perf.py` — orchestrator. Takes **flock-based exclusive access to
  every QAIC device on the box** for the whole run, then drives `bench_qccl`
  across a configuration matrix (selecting devices per config via
  `QAIC_VISIBLE_DEVICES`) and writes a single CSV.
- `plot_qccl_perf.py` — renders the CSV into PNG plots + a text summary.

## What it measures

| Experiment    | Question                                                       | Sweep                                                    |
|---------------|----------------------------------------------------------------|----------------------------------------------------------|
| `scaling`     | latency / throughput vs message size, and vs communicator size | each collective × ranks {2,4,8,16,32} × sizes            |
| `p2p_size`    | send/recv latency + bandwidth vs message size                  | send/recv on devices 0,1 × sizes                         |
| `pairwise`    | speed between specific device pairs                            | send/recv over a dense K×K block + fan-out from device 0 |
| `concurrency` | contention / aggregate bandwidth with many comms               | k independent 2-rank comms, k {1,2,4,8,16}               |

Ops covered: `all_reduce` (SUM), `all_gather`, `all_gather_discrete`,
`broadcast`, `send_recv`. dtype `float16` (default) or `bfloat16`.

## Timing methodology

Per `(rank, message-size)` the harness records **two** timings:

1. **Serialized latency.** `warmup` ops trigger JIT compilation, then
   `lat_iters` ops are each timed individually (`perf_counter_ns` → issue op →
   wait on the JIT completion semaphore → stop), giving the latency
   distribution min / median / mean / p99.
2. **Pipelined-peak throughput.** `pipe_depth` ops are issued back-to-back and
   the semaphore is waited on once; per-op time = burst time / `pipe_depth`,
   and the best (min) over `pipe_reps` bursts is the peak. This amortizes the
   host submit + semaphore round-trip across the burst, exposing the
   steady-state device throughput. `pipe_depth` is capped per rank count to
   stay under the per-command-buffer dispatch limit; `--no-pipeline` disables
   it.

Collectives self-synchronize, so a single host barrier aligns all ranks before
each timed section. `send_recv` additionally barriers every serialized
iteration (`--per_iter_barrier`, set by the orchestrator) so sender and
receiver stay in lockstep; the barrier sits outside the timed region. The
receiver's latency is the reported transfer time.

The serialized per-op latency includes fixed dispatch overhead (host submit +
semaphore round-trip), which dominates at small sizes — expect a latency floor
that does not depend on the payload, with transfer cost taking over at large
sizes. The pipelined-peak time strips most of that overhead, so it is faster
per op at small sizes and the two converge as messages grow. The plotter
derives serialized "effective" bandwidth from the median and "peak" bandwidth
from the pipelined min.

### Bandwidth conventions (nccl-tests style)

- `algbw = payload_bytes / median_latency` (per-rank payload throughput).
- `busbw = algbw × factor`, factor = `2(n-1)/n` for all_reduce, `(n-1)/n` for
  all_gather / all_gather_discrete, `1` for broadcast / send_recv.

## Device access

The orchestrator `flock`s every `/tmp/qaic_device_locks/device_<i>.lock`
(0-based indices into `/dev/accel/accel*`, the same scheme as
`bazel/qaic_device_wrapper.sh`) and holds them for the entire run, then
**releases them on exit**. Any other tenant going through the wrapper blocks
until the run finishes, so the whole device pool is dedicated to the sweep.

Per-config device selection is done with `QAIC_VISIBLE_DEVICES` (injected via
`bazel run --run_under=env ...`); rank `r` of group `g` binds to logical device
`g*ranks_per_group + r`, which maps to the listed physical device.

## Usage

From the monorepo root:

```bash
cd plugins/dragonfly/max/kernels/benchmarks/qaic/qccl

# Build once.
(cd /home/ubuntu/.work/trees/qcclPerf/modular && \
  ./bazelw build \
    //plugins/dragonfly/max/kernels/benchmarks/qaic/qccl:bench_qccl)

# Smoke run (ranks<=4, k<=2, 3 sizes; ~minutes).
python3 run_qccl_perf.py --quick --out results_quick

# Full sweep (holds all devices; tens of minutes).
python3 run_qccl_perf.py --out results

# Plot (needs matplotlib; a venv is fine).
/home/ubuntu/.qccl_plot_venv/bin/python plot_qccl_perf.py results
```

Useful knobs (`run_qccl_perf.py --help`): `--experiments`, `--ops`, `--ranks`,
`--pairwise-k`, `--concurrency-k`, `--concurrency-ops`, `--timeout`,
`--max-devices`, `--dry-run`.

## Outputs

`<out>/qccl_perf.csv` columns:

```text
experiment, op, dtype, n_groups, group_id, local_rank, global_idx,
physical_device, device_set, n_ranks, payload_bytes, lat_iters,
lat_min_ns, lat_med_ns, lat_mean_ns, lat_p99_ns,
pipe_depth, pipe_min_ns, pipe_med_ns
```

`plot_qccl_perf.py` writes into the same folder:

- `qccl_latency_vs_size.png`, `qccl_busbw_vs_size.png` — per-op size curves
  (busbw shows serialized "effective", solid, and pipelined "peak", dashed).
- `qccl_scaling_<op>.png` — busbw vs size, one line per communicator size.
- `qccl_busbw_vs_ranks.png` — busbw vs communicator size.
- `qccl_pairwise_bw.png`, `qccl_pairwise_lat.png` — device-to-device heatmaps.
- `qccl_concurrency_bw.png`, `qccl_concurrency_slowdown.png` — concurrency.
- `qccl_summary.txt` — latency floor + peak busbw per op.

## Caveats

- `all_gather` and `all_gather_discrete` are **in-place** on this SDK build
  (`src` aliases the rank's own slot); the harness allocates and feeds them
  accordingly.
- `send_recv` is strictly 2-rank (rank 0 sends to rank 1).
- A config that needs more visible devices than were handed out is skipped
  (prints `SKIP`); a hang is bounded by `--timeout` and that config is dropped.
- Per-config device-memory footprint is capped (large `all_gather` payloads at
  high rank counts are filtered out) to avoid OOMing a device.
- fp16/bf16 only — QAIC is a half-precision device; fp32 lives on CPU
  reference paths.
