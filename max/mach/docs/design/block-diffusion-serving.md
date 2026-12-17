# Block-diffusion text generation in Mach — design

Status: implemented. Serves DiffusionGemma
(`DiffusionGemmaForBlockDiffusion`) through a `max export` artifact; gated
by gsm8k parity against the Python pipeline.

## Goals

- Serve block-diffusion text generation in the Mach engine with the same
  semantics the Python `BlockDiffusionTextGenerationPipeline` has.
- Export through `max export` — the `.m` pipeline artifact.
- No model-specific code in the Rust engine. The engine learns a
  *capability* (a `block_diffusion` role and its contract), never a model.
  In particular: no `model_registry` entry is required to serve
  DiffusionGemma, and the per-model registry itself is on its way out — the
  artifact, not the registry, is the model's identity.

## Background: what block diffusion is

A block-diffusion model generates a whole block of tokens per step instead
of one token per step. The block being denoised is called the **canvas**:
`canvas_length` tokens (256 for DiffusionGemma) that start as random noise
and are refined over several denoise steps into text.

DiffusionGemma registers two text graphs over one paged KV cache:

- the **encoder** — the ordinary causal decoder graph (the `decoder` role;
  the name is the HF architecture's, not a description of the graph, which
  is the same causal transformer every decoder model serves). A forward
  *commits* tokens into the KV cache: the prompt on the first step, the
  previously accepted canvas afterwards. Its logits are discarded.
- the **denoiser** — the `block_diffusion` role. One denoise step over a
  canvas: a bidirectional forward that reads the committed context and
  writes the canvas's keys and values into the cache slots after it,
  *without committing them*.

**Committed** here means: the tokens' KV pages are published, so a later
forward may read them and the prefix cache may share them. The denoiser's
canvas writes are staged into claimed-but-uncommitted slots instead —
each denoise step overwrites them, and only the next step's encoder
forward commits the accepted canvas. This staged-write discipline is the
design's central invariant: it is why chunked prefill, prefix caching,
and speculative decoding are all refused for block diffusion (§Engine-cli).

The serving loop (Python's `_denoise_canvas`, which the engine matches):

1. Encoder commit of the row's pending tokens.
2. A denoise loop, up to `max_denoising_steps` iterations, all inside one
   engine `execute` call:
   - linear temperature schedule (`t_max` at the first step → `t_min` at
     the last),
   - self-conditioning: the previous step's processed logits feed the next
     step's `sc_logits` input (zeroed and gated off by `sc_enabled` on the
     first step), held device-resident,
   - entropy-bound acceptance: accept the k lowest-entropy canvas tokens
     whose sorted cumulative entropy stays within `entropy_bound`; renoise
     the rest uniformly over the vocabulary,
   - stable-and-confident early stopping: stop when the argmax canvas held
     for `stability_threshold` consecutive steps and mean entropy is under
     `confidence_threshold`.
3. The accepted canvas (final argmax, whole) is the row's multi-token
   output window.

A **multi-token window** is the shape a speculative-decoding verify step
returns: several tokens per row, which the scheduler appends and cuts at
the first termination boundary (EOS, `max_new_tokens`, capacity) rather
than one token per step. The engine already has that machinery for spec
verify; block diffusion reuses it. That is also why a block-diffusion row
reserves KV past its active tokens the way a verify row reserves its
drafts' slots.

The denoiser graph contract (MAX's `BlockDiffusionInputs`/`Outputs`):

- inputs: `tokens` i64 `[total_seq_len]`, `input_row_offsets` u32
  `[batch+1]`, `sc_logits` bf16 `[total_seq_len, vocab]`, `sc_enabled` f32
  `[1]`, `temperature` f32 `[1]`, then the paged-KV tree (the same groups
  the decoder's `kv` field takes),
- outputs (by name): `logits` bf16 `[N, vocab]` (next step's
  self-conditioning), `argmax` i64 `[N]`, `top_k_probs` f32 `[N, k]`,
  `top_k_indices` i64 `[N, k]`, `entropy` f32 `[N]`.

## Design

### 1. Export: `max export` carries the denoiser as a role

`max export` builds the pipeline the way serving does and records
`pipeline.compiled_modules` keyed by role. `BlockDiffusionPipelineModel`
compiles the denoiser into `compiled_modules` under
`GraphRole.BLOCK_DIFFUSION`, so the artifact's `model` section gains a
`block_diffusion` graph with no export-side change to the graph plumbing:

```text
diffusiongemma.m/
  metadata.json
  artifact.json          model: { decoder, block_diffusion, sampler?, vision }
  decoder/model.mef
  block_diffusion/model.mef
  ...
```

What the export adds:

- **`GraphRole.BLOCK_DIFFUSION = "block_diffusion"`** in the artifact's
  role vocabulary (Python `GraphRole` already has it; the engine's
  `pipeline_artifact::GraphRole` enum adds the arm). The loader already
  keeps roles it does not know; the arm makes the engine *serve* it.
- **A `block_diffusion` section** carrying the canvas geometry and denoise
  schedule — the export-time constants the engine cannot recover from the
  MEF. `artifact.json` references it as its own hash-bound file,
  `block_diffusion_config.json`, the way it references every other
  section:

  ```json
  "block_diffusion": {"config": {"$file": "block_diffusion_config.json"}}
  ```

  and the file holds the contract:

  ```json
  {
    "canvas_length": 256,
    "max_denoising_steps": 48,
    "t_min": 0.4, "t_max": 0.8,
    "entropy_bound": 0.1,
    "stability_threshold": 1,
    "confidence_threshold": 0.005,
    "pad_token_id": 0,
    "top_k": 64,
    "max_canvas_batch": 16
  }
  ```

  The contract carries only what the graph was compiled for
  (`canvas_length`, `top_k`, `max_canvas_batch`) and the host loop's
  schedule parameters. The vocabulary width is *not* in it: the boot
  reads it from the artifact's `tokenizer` section, which is the one
  source of truth. Source: the built model's arch config (`canvas_length`)
  and the checkpoint's `generation_config.json` (schedule), with the HF
  defaults the Python pipeline applies. The denoiser's input tree
  (`in_tree`/`in_layouts`) is already recorded per-graph in the `model`
  section — the engine plans its slots from it, exactly as it plans the
  decoder's.

- **`engine_config` gains nothing.** Block diffusion is not an engine
  setting; it is a capability the artifact declares by carrying the role
  and its section. `artifact.configure` sets `config.block_diffusion` from
  the section when the role is present, and refuses an artifact that has
  the section without the graph or vice versa.

### 2. Engine: a capability, not a model

The engine serves any artifact with a `block_diffusion` graph. Nothing keys
on a model id.

**engine-batch**: `Kind::BlockDiffusionInputs` with the five canvas fields
(`tokens`, `input_row_offsets`, `sc_logits`, `sc_enabled`, `temperature`),
and root-tree handling so the denoiser's `kv` subtree plans as ordinary
`paged_kv` groups. A graph holding the kind that is not the artifact's
`block_diffusion` role fails its load by name.

**engine-core**:

- `BlockDiffusionContract` — the parsed `block_diffusion` section (the
  geometry and schedule above). The parse refuses a degenerate section by
  name: a zero canvas, zero denoise steps, zero canvas batch, zero top-k,
  or a non-finite or negative entropy bound or confidence threshold.
- `Config::block_diffusion: Option<BlockDiffusionParams>` — `Some` iff the
  artifact carries the role. No CLI flag names the denoiser; the artifact
  is self-describing.
- `Request::append_canvas(&[i64])` — appends the whole accepted canvas as
  the request's uncomputed tail, so the next step's encoder forward
  commits exactly it.
- `BlockDiffusionJob::from_step(sampling_seed, committed)` — the canvas
  seed: the row's resolved sampling seed (the client's `seed` when it
  passed one) mixed with its committed context length, so a request
  reproduces its tokens and each of its canvases starts from its own
  noise. Not carried on `Request` or `SequenceInfo` — both inputs are
  already on the step's row, so the executor computes the seed where it
  denoises.

**engine-executor** (the artifact serving stack): the artifact boot builds
`ModelExecutor`, which runs the artifact's graphs eagerly. Block diffusion
extends it at its existing seams, adding no model-specific code:

- `Model::load` gains a third `Tokens` arm: `BlockDiffusion`, holding the
  denoiser `ModelHandle` (loaded from the artifact's `block_diffusion`
  graph, weights bound through the artifact's `weight_loader` naming),
  its planned input set (from the graph's recorded input tree), and the
  parsed `block_diffusion` contract. The arm is selected by the artifact
  carrying the role — `decoder_role`'s third answer.
- The load validates the graph against the contract before serving: a KV
  field the denoise loop cannot feed is refused by name (rather than
  staging zeros for it), and the five outputs' dtypes and the top-k width
  are checked against the contract, so a mismatched artifact fails its
  boot instead of panicking on its first request.
- `ModelExecutor::execute` keeps its shape: apply KV step ops, run the
  encoder forward (the decoder graph — commit only, logits discarded),
  then, when the model is `BlockDiffusion`, run the denoise loop
  (§Background) and return the accepted canvas as the row's multi-token
  window. `sc_logits` feedback is a held output handle wired into the
  next dispatch; only the per-step argmax/entropy/top-k the host math
  needs crosses to the host.
- The scheduler contract (canvas query width, reserve, windowed append —
  below) is the executor's, shared with the legacy stack unchanged.

**engine-sched**:

- A block-diffusion row's query extends past its active tokens by the
  canvas width (`kv_batch_row`'s `canvas_width`) — the verify-step
  precedent. The batch's KV step inputs describe
  `query = active + canvas_length`: the encoder uses the first `active`
  positions, the denoiser the canvas beyond them.
- The reserve width is raised past the canvas length (the width counts
  the row's last active token, as a verify step's `k + 1` does) so the
  pages are claimed before the forward.
- The pool's per-request bound widens by the canvas length at boot: the
  final accepted canvas writes K/V at
  `cache_len .. cache_len + canvas_length` *before* the advance truncates
  tokens at `--max-length`, so the alone-fit promise and the windowed
  ring must span the write, not just the tokens that survive it.
- `advance_block_diffusion_sequence`: the accepted canvas is appended in
  one `append_canvas` call (EOS/max/capacity cut the window first), and
  stays the uncomputed tail.

**engine-cli**: `--model <artifact>.m` boots block diffusion when the
artifact carries the role. The boot refuses, by flag name, everything the
staged-write discipline cannot honor: chunked prefill (a row's commit must
land in one encoder forward), prefix caching (canvas K/V reuse across
requests is not audited against the uncommitted writes), and the
spec/sampler/overlap/capture flag families. It also refuses an artifact
whose per-step token budget cannot cover `--max-length` — whole-prompt
prefills need the budget to span the longest prompt — and an export with
more than one attention replica or device, which the v1 dispatch does not
slice. A block-diffusion request's stream ring is sized at two canvases,
so a client still reading one canvas is not failed when the next lands.

### 3. The registry question

`engine-cli` resolves `ModelParams` from `model_registry` by `--model-id`,
then lets the artifact override the KV layout and tokenizer. That is
backwards for an artifact-served model, and this design does not extend it:
**no DiffusionGemma registry entry ships.**

`ModelParams` is the bag of generic facts a boot needs to size buffers and
plan inputs: `vocab_size`, `eos_token_ids`, `hidden_size`, `page_size`,
`input_slots`, the spec-drafter facts (inapplicable to block diffusion).
Today it comes from the registry; these are checkpoint facts, not engine
facts, and they belong in the artifact:

- `vocab_size` and `eos_token_ids`: the artifact's `tokenizer` section
  already carries the vocabulary; EOS ids are a tokenizer fact.
- `page_size`: the `kv_cache` section can carry it (it carries the
  layout already).
- `hidden_size`: derivable from the decoder's input tree.

**Future work (explicitly out of scope here):** the artifact grows a
`model_params` section (or the sections above compose into one), and
`engine-cli`'s artifact boot stops calling `params_for_id` entirely — the
registry dissolves into the artifact. Until then, an artifact boot for an
unregistered model id uses a generic fallback `ModelParams` assembled from
the artifact's own sections, with the registry consulted only for
registered ids. Block diffusion is the first consumer that *requires* this,
because DiffusionGemma must serve without an entry.

## Verification

- Unit: the planner plans the denoiser's tree (five canvas fields + kv
  groups); the executor's host math (schedule, categorical over top-k,
  entropy-bound acceptance, stable-and-confident stop) as pure functions;
  the scheduler's windowed append (EOS cut, max-token cut, capacity cut,
  prefill completion).
- Integration: `max export` of DiffusionGemma produces an artifact whose
  `block_diffusion` section round-trips; `engine-cli --model <artifact>.m`
  boots with no registry entry and serves a prompt; the accepted canvas
  streams and the request retires at EOS/`max_new_tokens`.
- Parity gate (GPU, B200): gsm8k against the Python pipeline on the same
  checkpoint. The Mach leg scored 0.9563 ± 0.0115 — identical to the
  Python pipeline's 0.9563 — on the pre-rebase run, and 0.9500 ± 0.0122
  (one question off on 160, inside stderr) after the rebase.

## Known limitations (v1)

- One canvas per row per step. The denoiser's dispatch stages batch-wide
  KV records (attention launch geometry, mixed-step splits) that a
  multi-row step would misdescribe, so the boot caps a block-diffusion
  engine at one row; the Python pipeline's 16-canvas sub-batching arrives
  when the dispatch slices those records per row (v2). The cap is the
  dominant cost of v1's throughput: a 64-concurrent eval that ran 64
  seconds at 16-row batches runs ~44x slower serialized.
- Grammar/structured output does not apply.
- Whole-prompt prefills: the artifact's per-step token budget must cover
  `--max-length`, and a windowed-KV model's ring must too.
- Seed parity with the Python pipeline's RNG is explicitly not claimed
  (same contract as the image path); same seed + artifact + device
  reproduces through Mach.

## History

An interim implementation (gen-mef's `--denoiser-output` arm, engine-cli's
`--denoiser-mef-path` flag, a sidecar contract reader, and two
`model_registry` entries) landed on this branch first and was reverted in
favor of this design; the denoise loop itself moved from engine-rt's
`BlockDiffusionExecutor` into `engine-executor`'s `ModelExecutor` as the
third `Tokens` arm. gen-mef is not extended; it retires with the rest of
the legacy export path.
