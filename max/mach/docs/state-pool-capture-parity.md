# Measuring state-pool capture parity

Graph capture replays a decode graph whose state-pool inputs are staged at
fixed addresses, so a slip in staging the row ids or in wiping a recycled slot
produces fluent, wrong output that nothing downstream detects. This page is how
to check a pooled model's captured decode against eager at one device count.

Parity belongs to a graph, not to a model. MAX shards the gated-DeltaNet by
value head — `linear_state_regions` divides `conv_dim` and `num_value_heads`
by the device count — so the TP2 decode graph is a genuinely different graph
from the TP1 one, and a TP1 parity result says nothing about it.

The procedure below is what takes a measurement (a new count, shape or
geometry).

## What a measurement covers

A pass at one device count asserts:

- Capture-on greedy output matches eager, apart from near-tie flips (see
  [Reading the result](#4-reading-the-result)).
- At concurrency 1 and at concurrency 8.
- Holding across page recycling, so a request that inherits a recycled recurrent
  page sees it zeroed rather than carrying its predecessor's recurrence.
- Holding across more than one KV geometry, so the result is not an artifact
  of one pool size.

## Preconditions

- The B200s for the device count under test, free for the whole run: a
  co-tenant changes the batch schedule, which moves near-tied greedy tokens on
  its own.
- The native deps built: `./bazelw build //max/mach:native_deps` and
  `./bazelw build //max/lib/max_license:max` from the repo root.
- The checkpoint under `$MODELS_DIR/Qwen3.8-27B-NVFP4/`, where `$MODELS_DIR` is
  wherever you keep model weights.
- A writable `$ART_DIR` for the exported artifacts and `$RESULT_DIR` for the
  result JSONs.

## The capture-vs-eager pool mismatch (read this before choosing a utilization)

`--device-graph-capture` reserves several GiB more transient device memory
than eager mode for the CUDA graph buffers (measured: ~5.5GiB extra on a
B200). The KV sizer computes the pool from
`total * utilization - resident - transient_reserve - workspace`, so at the same
`--device-memory-utilization` the eager and capture runs size **different
pools**, and the huge-page count `M` differs even though the huge page `H` does
not.

`engine-benchmark`'s parity harness fingerprints `max_batch_size`, `pool_bytes`,
`huge_page_bytes` and prefix caching, and refuses the comparison outright if
they differ between the reference and the candidate run: a different pool hands
requests different pages, which can silently change near-tie tokens, so a
token-level diff would be meaningless. This means naively running the recipe
below with one `--device-memory-utilization` for both arms fails immediately
with a
`parity reference config differs from the current run ... Differing fields:`
error naming `pool_bytes`. A reference written before the unified cache has no
pool fields, and the comparison is then skipped for them.

`--max-batch-size` cannot be changed at runtime away from what the artifact
was exported with, so the knob is the pool: choose each arm's
`--device-memory-utilization` so both runs size the same `pool_bytes` (the eager
arm needs a higher utilization by about the reserve difference). The recorded
measurement used bs24 at the real production `--max-length`, not a shrunk
context: batch size is the knob to give up here, not context length.

## 1. Export the TP2 artifact

Export at the real production `--max-length` (262144) and the checkpoint's
quantization and FP8 KV dtype; only the batch size drops below what a
production deployment would run, per the gotcha above. Export with
`--enable-structured-output`: this model has 243 live `lm_head` padding rows,
and only the bitmask sampler can be bounded to the sampleable vocabulary.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- \
  export --model-path $MODELS_DIR/Qwen3.8-27B-NVFP4 \
  --devices gpu:0,1 --max-length 262144 --max-batch-size 24 \
  --enable-structured-output --output $ART_DIR/qwen38-bs24-262144-tp2.m
```

## 2. Run the paired parity runs

`engine-benchmark` already carries the harness. `--parity-reference-result`
compares this run's generated tokens against a baseline run's, per workload
row, and `enable_graph_capture` is deliberately excluded from the fingerprint
it checks first — capture-versus-eager is the comparison it exists to make.

Each pair is an eager baseline and a capture run at identical everything else.
Run at `--parity-tolerance 0.0` so the harness lists every row that diverges,
then read the divergences as section 4 describes.

Take the eager baseline first:

```bash
cargo run -p engine-benchmark --release -- \
  --model-id RadixArk/Qwen3.8-27B-NVFP4 \
  --model   $ART_DIR/qwen38-bs24-262144-tp2.m \
  --weights $MODELS_DIR/Qwen3.8-27B-NVFP4 \
  --dataset-name random --num-prompts 64 \
  --random-input-len 512 --random-output-len 128 \
  --max-concurrency 1 --request-rate 0 \
  --seed 42 --ignore-eos \
  --no-device-graph-capture \
  --result-filename $RESULT_DIR/qwen38-tp2-eager-c1.json
```

Then the capture run, identical but for the capture flag and the reference:

```bash
cargo run -p engine-benchmark --release -- \
  ... same flags ... \
  --device-graph-capture \
  --parity-reference-result $RESULT_DIR/qwen38-tp2-eager-c1.json \
  --parity-tolerance 0.0 \
  --result-filename $RESULT_DIR/qwen38-tp2-capture-c1.json
```

Pass `--device-graph-capture` explicitly rather than relying on the default.
The default is dropped for a config that cannot capture, so an implicit run
would quietly measure eager against eager and pass. Then confirm capture fired
(see the control below).

`engine-benchmark` only prints on a mismatch; it is worth also diffing
`generated_tokens` per request id between the two result JSONs directly
rather than trusting the harness's silence alone.

Repeat the pair at `--max-concurrency 8`. Sixty-four prompts against a
concurrency of 8 recycles recurrent pages many times over, which is the page
recycling the claim covers; do not shorten `--num-prompts` to the concurrency.

### Reproducibility control

A single eager-vs-capture match is only as strong as the assumption that a
single eager run is itself representative. Before trusting the pair above,
run each side against itself once more with identical flags and seed —
eager-vs-eager and capture-vs-capture — and diff `generated_tokens`. If
either self-comparison diverges, the harness or the run is not
deterministic enough for the eager-vs-capture comparison to mean anything,
independent of whatever that comparison reported.

Also confirm capture actually replayed rather than silently falling back to
eager: `graph capture warmup complete graphs=N ...` should appear in the capture
run's log with a nonzero `N` matching the configured batch size.

## 3. Cover a second KV geometry

Run both pairs again at a different pool size, so the result is not an artifact
of one geometry. Vary it with `--device-memory-utilization`, on both arms and
keeping each arm's pool equal to the other's (see above): `pool_bytes` and
`huge_page_bytes` are part of the parity fingerprint, so a run cannot silently
compare against a reference from another geometry and report a pass. This is a
second, independent geometry, not a way to probe the pool-mismatch gotcha above
from a different angle.

Each geometry needs its own eager baseline. A reference from one geometry
against a candidate from another is refused by the fingerprint, which is the
intended behaviour and not a failure to work around.

## 4. Reading the result

Greedy output need not be bit-exact. Random-token prompts have near-tied logits,
so any last-bit difference between the captured and eager graphs flips a few
rows early: Qwen3.8-27B at TP4 diverges on 2 of 64 rows at concurrency 8, where
TP1 and TP2 diverge on none. A staging fault looks different: a row-id tensor
staged on the wrong device or a slot wipe that missed a device diverges on real
text too, and degrades answers. Recheck a divergence with a real-text workload
(`--workload`, from `internal/tools/offline-benchmark/generate_workload.py`) and
the request suite before reading it as a fault.

## Related docs

- [Recurrent state pools and checkpoints](recurrent-state.md) — the state pool
  this procedure checks.
- [Speculative decoding](speculative-decoding.md) — the draft path this
  procedure runs alongside.
- [Graph capture](graph-capture.md) — the capture key and the warmup sweep.
- [KV cache](kv-cache.md) — the unified pool and its page recycling.
- [GPU memory](gpu-memory.md) — the pool sizing the captures run against.
