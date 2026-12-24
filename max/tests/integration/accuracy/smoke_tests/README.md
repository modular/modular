# Accuracy smoke tests

End-to-end accuracy smoke tests: they start a model server (MAX Serve by
default), drive it with `lm-eval` chat-completion requests, and report accuracy
(higher is better; `1.0` is 100%). Each model argument is either a HuggingFace
path or a registered variant that maps to a recipe in `MODEL_RECIPES`
(`smoke_test.py`); vision models additionally run a vision task (`chartqa`).

## Running locally

```bash
# A plain HuggingFace model (320 questions by default):
./bazelw run //:smoke-test -- meta-llama/Llama-3.1-8B-Instruct

# A registered, recipe-backed variant, with fewer questions for a faster loop:
./bazelw run //:smoke-test -- meta-llama/Llama-3.1-8B-Instruct__modulev3 \
  --num-questions 100 --max-concurrent 8
```

Common flags: `--num-questions N`, `--max-concurrent K`, `--print-responses`,
`--print-cot`, `--serve-extra-args "..."`, `--serve-env KEY=VALUE`,
`--disable-timeouts`. Only models with a chat template (typically `-instruct`,
`-it`, `-chat`) are supported.

The first local run compiles the model graph, which can take several minutes for
a large model (subsequent runs reuse the compile cache).

## What CI runs: nightly vs manual

`smoke_test_github_matrix.py` maps every model CI knows how to smoke test
(`MODELS`) to the HW it runs on. The nightly suite (`--tier nightly`) runs only
the models whose entry also carries the `NIGHTLY` tag, for example
`NIGHTLY | _1xB200 | _1xMI355`.

To run a model without the `NIGHTLY` tag, dispatch the Serve Smoke Tests
workflow (`.github/workflows/serveSmokeTest.yaml`) with `model_tier: all`, the
default for a manual run, or name the models in `models_override`.

The `NIGHTLY` tag is opt-in: adding a model to `MODELS` does not add it to the
nightly.

## Task overrides

By default the harness runs `gsm8k_cot_llama` (plus `chartqa` for vision
models), which is what automated CI uses. A decision model, whose checkpoint
ships `decider_config.json`, generates no text, so it runs the `decisions`
check instead: a few support tickets with clear answers, asked at
`/v1/decisions` and scored by the most likely option.

To run an eval that isn't in that automated CI set — say a long-context
sweep — pass `--override-tasks <task>`, which selects the tasks you name
instead of the model-derived ones. Some tasks
are parameterized at runtime via `--lm-eval-metadata '<json>'`, which is
forwarded verbatim to lm-eval's `--metadata`; for example, babilong's context
length is set with `--lm-eval-metadata '{"max_seq_lengths": "16k"}'`.

`--override-tasks` accepts only a curated allowlist (enforced by
`click.Choice`); arbitrary lm-eval task names are rejected. We restrict it
because not every lm-eval task runs cleanly here — some need optional
dependencies absent from the bazel build, and some use output types the
chat-completions endpoint can't serve. The allowlisted tasks are the ones we've
confirmed work end-to-end and give a meaningful accuracy signal.

```bash
# babilong two-fact reasoning (qa2) at 16k context:
./bazelw run //:smoke-test -- <model> \
  --override-tasks babilong_qa2 \
  --lm-eval-metadata '{"max_seq_lengths": "16k"}'
```

## Gotchas when running locally

These bite when running smoke tests outside CI. None are model bugs.

### `--serve-extra-args` for local serve tuning

Pass extra flags through to MAX Serve when startup fails or dies during warmup.
Combine multiple flags in one quoted string. A local run also appends them to
the vLLM or SGLang server command; the workflow's `serve_extra_args` input
still reaches only the MAX and Mach jobs.

Environment variables go in `--serve-env KEY=VALUE`, once per variable. A
vLLM or SGLang server gets them inside its container, for example
`--serve-env VLLM_ENGINE_READY_TIMEOUT_S=7200` for an engine whose startup
outlasts vLLM's 600-second default.

**KV-head count must divide the device count.** Otherwise startup fails
immediately (for example, `4 KV heads not divisible by 8 devices`). Pin the
device set so it divides evenly:

```bash
# gemma-4-31B has 4 KV heads, so use 4 GPUs (8 fails):
--serve-extra-args "--devices gpu:0,1,2,3"
```

**Device-graph-capture warmup can run out of memory.** A model that fills most
of device memory can die during `Capturing device graph shapes`, often with no
traceback (the GPUs free and the process exits). Graph capture is a latency
optimization and does not affect accuracy. Try one of:

```bash
--serve-extra-args "--no-device-graph-capture"
# or lower reserved memory:
--serve-extra-args "--device-memory-utilization 0.85"
# or cap batch size so capture shapes need less KV headroom:
--serve-extra-args "--max-batch-size=16"
```

### KV-connector recipes force connector-only prefix hits

For any recipe with a `kv_connector` (`tiered` or `rust_tiered`), the harness
sets `MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE=1` (`smoke_test.py`). This
disables the device prefix cache so every prefix-cache hit is served through
the connector — intentional, so the test exercises the CPU/disk offload path it
is meant to cover. Per-step connector metrics (`D2H`/`H2D` blocks, disk
reads/writes, hit rate) are printed in the server log. `mach-ci` serves the
`__rust_tiered_kvconnector` variants from their entries in
`internal/mach_variants.py`, which turn on the engine's in-process host/disk
tier and set the same variable.

### Local accuracy severity can be milder than CI

For KV-cache-offload accuracy regressions, the local manifestation can be much
milder than CI or production, because severity scales with eviction pressure
(batch size, sequence mix, cache size relative to the working set). Treat a
local accuracy delta as directional, and confirm worst-case recovery on the
production configuration in CI.
