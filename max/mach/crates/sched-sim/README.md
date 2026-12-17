# sched-sim

Replays a trace of requests through the engine's own scheduler and KV pool in
virtual time, with a fitted step-time model in place of the forward pass.
Use it to compare scheduling strategies against a latency SLA on a CPU.

```bash
cargo run --release -p sched-sim -- \
  --config max/mach/crates/sched-sim/example/gemma-4-31B-1xB200.json \
  --trace max/mach/crates/sched-sim/example/trace.jsonl
```

The configuration, the trace format, the step-time model and the limits are
in the [scheduler simulator](../../docs/sched-sim.md) page.
