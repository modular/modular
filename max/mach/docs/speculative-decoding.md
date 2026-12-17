# Speculative decoding

Speculative decoding in Mach uses a generic serving layer with model-specific
runtime adapters, including Gemma MTP, GLM-5.3-Flash MTP with recurrent-state
rollback, and block drafting. Each drives a fused spec MEF. MiniMax-M3.1 also
has a DSpark adapter for EP8/DP2 with two TP4 attention replicas; see
[MiniMax-M3.1 DSpark](models/minimax-m3.md#dspark-on-ep8dp2) for export and
startup commands. That path uses seven drafts, captured decode with overlap,
prefix caching, and sampled or argmax draft proposals. A pipeline artifact
serves through one model-agnostic path instead; see
[serving from a pipeline artifact](#serving-from-a-pipeline-artifact).

## Mental model

Speculative decoding trades one big model call for a cheap guess plus a cheap
check. A draft step proposes the next `K` tokens (here via Gemma MTP,
multi-token prediction), and the full target model verifies all `K` in a single
fused forward pass. Under greedy decoding a drafted token is accepted only if it
matches what the target would have produced; at the first mismatch the rest are
discarded and the target's own token is committed instead. Because verification
is one pass no matter `K`, every accepted token past the first is latency saved.

For example, with `K = 3` the draft proposes `["the", "cat", "sat"]`. The target
agrees on `the` and `cat` but would have said `dog` at the third position, so
the step commits `the`, `cat`, `dog` and discards `sat`: three tokens from one
forward pass. Worst case (the first draft is wrong) it still commits one token,
so spec is never slower than plain decode, only faster when guesses land.

Two independent throughput knobs sit on top. Overlap runs the next step's host
work during this step's GPU forward
([overlap scheduling](overlap-scheduling.md)); CUDA graph capture replays a
recorded op sequence to cut per-step launch overhead
([graph capture](graph-capture.md)). Capture does not disable
grammar enforcement. In a spec MEF exported with `--sampler-grammar` the bitmask
is a replay-refreshed input and acceptance masks with it before the argmax,
which is what lets an `Enforcing` row speculate at all; the manifest records
that as `bitmask_acceptance`. Admission refuses structured output on a MEF
without the bit, and a batch with a row whose matcher cannot fork runs a K=0
context step instead of verifying. There is no runtime switch: setting the
sidecar's `bitmask_acceptance` to false and restarting refuses structured
output while speculating (the MEF's own hash is unaffected, so the binding
still verifies). A row that flips `Suspended` -> `Enforcing` mid-window keeps
the tokens after the flip: the window walk masks every position after the
trigger, and the device has already fed them, which a recurrent state cannot
rewind. A window that ran past the flip unmasked (a multi-step decode) drops
them, with any step already fed behind it, and a suspended row whose matcher
can neither roll back nor fork does not verify a window its drafts would flip.
Capture covers every MEF export except `DSpark` outside MiniMax-M3.1's
data-parallel EP layouts, which run eager;
sampled rows ride it on a `per_row_sampling_acceptance` MEF. The
[recipes](#recipes) turn spec, capture and grammar on
together for Gemma 4.

## Architecture and status

Underneath that model, spec decoding splits into a generic serving layer and
per-model runtime adapters. The serving-side contract is generic —
`engine-sched` owns `SpecState`, the KV reserve (`K + 1` plus the drafter's
reach), committed-token
advancement, fallback, and metrics; `engine-spec-step` defines the logical
`num_accepted` / `next_tokens` / `next_draft_tokens` boundary, plus the
per-position confidence scores a score-on export adds (and a per-row
export's `verify_lengths` as a fifth). Runtime
adapters (`engine-rt`) sit under it, each loading a fused spec MEF (Modular
Executable Format), initializing `target.*` / `draft.*` weights, and calling
MAX for spec prefill and decode: Gemma MTP (`GemmaMtpSpecStepExecutor`) and
block drafting (`BlockSpecStepExecutor`) among them. `--spec-algorithm`
selects the algorithm; the model's registry entry must declare it and the spec
MEF's sidecar must record the same `speculative_method`, `K`, block size and
draft KV dtype — any mismatch is a startup error, never a warning.

For `--spec-algorithm mtp`, the registry entry's `mtp_drafter` names where the
drafter comes from; the Gemma MTP adapter choice reads it:

- `Generic`: the Gemma MTP adapter on the export's own fused graph.
- `GlmNext`: GLM-5.3-Flash's fused graph, whose MTP layer is one more layer
  of the target's MLA, indexer and tail-ring caches (11 to 12 under `--spec`,
  no draft group). Its head reads successors too, but no boundary is
  replayed: a replay would feed the KDA recurrence its boundary token twice.
  The draft's row at a chunk boundary holds the bonus token, as in MAX, which
  costs acceptance, not correctness.
- `None`: the entry has no MTP drafter, so startup refuses `mtp`. This is
  also the default for a `ModelParams` built outside the registry.

With speculative decoding on, the fused spec graph serves every forward and
boots alone, as MAX Serve's unified graphs run every step: decode verifies
drafts, and prefill, chunked prefill, prefix-hit suffixes and mixed batches run
as K = 0 context steps (a mixed batch verifies under
[mixed verify](#in-flight-batching--spec)). No base executable loads, so a
failed synchronous spec step is fatal. The fused graph samples and masks every
row it serves, so `--spec` refuses `--sampler`, and admission refuses rows the
export can't serve. A vision MEF needs a spec graph that takes image embeddings;
startup refuses one beside a graph that does not take them. The spec adapter
loads before KV sizing. Every adapter loads and adapts the target checkpoint
itself and binds it host-origin under `target.`. Under expert parallelism the
spec MEF also declares the EP handshake's counters and the expert stacks'
layouts.

DFlash2 proposes a whole block per step — one anchor plus the drafts — from
tapped target hidden states, instead of extending autoregressively. Its
drafter is a separate checkpoint (`--spec-model-path`). Qwen3.8's and Beam
1.0's serve from their `max export` artifacts
([Qwen3.8-27B](models/qwen3.8-27b.md#export), [Beam](models/beam.md#dflash2)).

Known gaps: the adapter introspects the compiled MEF's input arity and
signal-buffer size (through the internal `getInputSpecs` shim) and validates
them in `check_spec_graph_inputs`, alongside the `K > 0` and Gemma KV-group
checks in `validate_gemma_mtp_adapter_config`, but it cannot read the MEF's
export-time `K` or dtypes, so it cannot confirm the MEF's `K` matches
`--num-speculative-tokens`. A production MAX API should expose typed spec
metadata (method, `K`, page size, KV layout, schema version) and own the
fused-graph ABI, weight mapping, capture, and draft-cache lifecycle.

DSpine proposes a whole block per step from hidden states tapped at target
layers as well, but picks each drafted token from a top-K candidate set that
its bridge refines: a learned write scores every candidate from the slot
before it, and the strongest chain through the candidates becomes the drafts.
Its drafter is a separate checkpoint (`--spec-model-path`), like DFlash2's,
and its embedding and vocabulary head are the target's rather than its own.
It serves from its `max export` artifact; the artifact records the method as
`dspine` ([Qwen3.8-27B](models/qwen3.8-27b.md#export)).

MiniMax-M3.1's DSpark drafter is served: its registry entry admits
`--spec-algorithm dspark` — MAX's and production's method name — and the
legacy `dflash` spelling, both naming the same fused graph (draft KV group,
a 7-wide block sampled from the anchor, so K may equal the block), with
earlier c16 cross-engine greedy parity checks at TP2. Current-graph parity
with plain decoding and dataset accuracy remain unqualified at every
width. Matching exports support any positive K up to the trained block;
the engine must use the artifact's exported width. TP helper wiring is
covered on the host at TP1, TP2, TP4 and TP8; GPU results currently cover
TP2. See
[MiniMax-M3](models/minimax-m3.md#dspark).

Nemotron-3.5-Lightning's DSpark drafter is served from its `max export`
artifact: K=7 in blocks of 8 whose anchor drafts nothing. See
[Nemotron-3.5-Lightning](models/nemotron-3.5-lightning.md#dspark).

Muse Spark's DSpark drafter is served from its `max export` artifact on
eight devices, through the artifact executor (`engine-executor`) rather
than the block adapter. Its drafter samples from its anchor slot, so its
7-wide block holds K = 7 drafts and the target verifies eight rows. The
executor binds the fused graph's image rows on a context step that carries
them. See [Muse Spark](models/muse-spark.md#dspark).

Laguna S-2.1's `DFlash` drafter is served from its `max export` artifact on
one device: six causal layers over a 512-token window, K = 7 in blocks of 8
whose anchor drafts nothing. See
[Laguna](models/laguna.md#speculative-decoding).

Kimi K3's Inferact DSpark drafter is served from its `max export` artifact at
TP8: it drafts from every slot of its 7-wide block, so K = 7 and the target
verifies eight rows. The fused graph rolls the target's KDA state back through
a per-request verify ring rather than snapshot shadows. See
[Kimi K3](models/kimi-k3.md#dspark).

### Serving from a pipeline artifact

A [pipeline artifact](serving.md#serving-a-pipeline-artifact)'s
`spec_decoder` graph needs no runtime adapter: `engine-executor` binds the
fused graph from its input and output trees, as it binds a decoder, so one
path serves every pairing MAX exports, whatever its method. It is checked end
to end on Gemma 4 31B with its assistant drafter and with its DSpark drafter,
Qwen3.8-27B NVFP4 with MTP and with DFlash2 (captured and overlapped),
Qwen3.8-Flash-Next NVFP4 MTP, GLM-5.3 NVFP4 MTP at TP8 with EP8,
MiniMax-M3.1 with its DSpark drafter at TP2, Kimi K3 with its DSpark drafter
at TP8 on MI355X, and Hy4-flash with its DFly drafter at TP4
([Hy4-flash](models/hy4-flash.md#dfly)).

- **Inputs.** The decoder's groups, plus `spec` and `bitmask`. `spec` holds
  each row's drafts, seed, temperature, top-k and top-p, the batch's `max_k`
  and `min_top_p`, and `in_thinking_phase`, which is false for every row: rows
  decode under the strict acceptance rule, inside a reasoning span too. A
  row's temperature is its thinking temperature while it is in that span.
  `bitmask` holds the grammar's packed words and the flag the graph waits on.
  A target's own inputs past those are named groups too, such as the merged
  window's M-RoPE positions.
- **Penalties.** No group holds a penalty input: the engine feeds none, so a
  graph that declared MAX's `LogitPenalties` would not plan. As on the
  registry boot, an artifact whose `speculative_method` is `dspark`
  (DSv4.1, M3.1, Mistral Large 4) refuses a nonzero `presence_penalty` or
  `frequency_penalty` with `INVALID_ARGUMENT` (HTTP 400 at the
  orchestrator). Every other spec artifact serves the request unpenalized,
  as MAX Serve does, with a one-time warning. Zero or omitted penalties are
  admitted. A non-speculative artifact admits penalties as before; its
  sampler applies them when exported with `enable_penalties`.
- **KV.** Every cache the export records, the draft's included, from
  `kv_cache`, a recurrent target's state among them. A cache whose
  `speculative_method` is set also gets MAX's draft dispatch records. The KV
  inputs bind in the order of MAX's KV tree, as a decoder's do. A block draft,
  which is any method but `mtp` and `eagle` as MAX classifies them, writes
  `K + 1` positions past the verified tokens, which the scheduler reserves as
  MAX's KV reserve does.
- **Steps.** As MAX Serve schedules them: every row verifies
  `num_speculative_tokens` drafts, and the outputs, read by name, commit the
  accepted drafts and the next token, and carry the next drafts to the row's
  next step.
- **Verify widths.** `--num-speculative-tokens-per-batch-size` verifies fewer
  drafts at a decode batch size, as MAX Serve's `SpecWidthPolicy` does: a
  width above `num_speculative_tokens` is capped to it. Every step still
  drafts `num_speculative_tokens`.
- **Mixed verify.** `--enable-spec-decode-mixed-batches` turns on in-flight
  batching and, where the export records `verify_takes_prefill_rows` (the
  spec pairing declares its verify commits a prompt row), and over a
  recurrent cache also `verify_commits_long_rows`, a batch with a prompt row
  verifies its decode rows' drafts too. Elsewhere it
  warns and serves in-flight batching without verifying on those steps, as
  MAX Serve's `_resolve_spec_decode_mixed_batches` does. GLM-5.3's export
  records the fact at DCP layouts too: its DCP `.cp` MLA ops take a prompt
  row on their whole-batch route, so the fused graph takes a prompt row at
  every decode context parallel degree for correctness on both routes. The
  ops split a mixed step's rows into a decode and a prefill view up to
  K = 7, which makes the mixed step fast; past that cap, under
  `MODULAR_MIXED_STEP_SPLIT=0`, and with prompt rows at both ends of the
  batch, the split stages zeros and the ops take the whole-batch route with
  the prompt row. A mixed step
  verifies `--num-speculative-tokens-mixed-batch` drafts, capped to
  `num_speculative_tokens`, or, unset, the decode width at its batch size.
  Grammar rows stay out of mixed steps on this path, and the acceptance
  metrics count decode rows only, with `mixed_verify_batches` counting the
  steps.
- **Boundary replay.** With mixed verify on, an export that records
  `successor_replay` replays each cached prompt row's boundary token, as the
  registry path does without the gate. Under overlap a step with such a row
  stages the replayed batch on the chain, as the synchronous step does. A
  decoder that takes M-RoPE position ids refuses the replay,
  since it does not rebuild them.
- **Sampled proposals.** As MAX Serve carries them: the graph's own input
  holds a row of distributions per batch row, filled each step from the
  distributions of the step that drafted for that row. Each step copies its
  distributions out of its output into a buffer of their own, kept until no
  row reads it, so a step in flight and the one behind it never share one.
  The step never holds the output itself: an eager output can share one
  allocation with the step's other buffers, several GiB at a large
  vocabulary, and a replay writes over a captured one. A step whose rows are
  exactly a copy's, in order, reads it in place. Captured steps copy into
  their recorded input addresses. Per-replica padding is excluded when
  mapping proposals back to requests. The boot reserves the input, and one
  widest step's copy held past the forward, before it sizes the KV pool. A
  row that no kept copy drafted for gets zeros. The acceptance judges its
  drafts as point masses: it accepts a draft with the target's
  probability of it and otherwise samples the target without it, which keeps
  the target's distribution and only accepts less often for that step.
- **Weights.** The `target` entry from `--weights-path`, and a `draft` entry
  from `--spec-model-path`, or from the target's checkpoint, which then ships
  the draft, as MAX does.
- **Overlap.** Under `--overlap`, context, verify and mixed verify steps
  launch on the overlap chain behind the step in flight, fed from it by the
  artifact's one feed role, `overlap_feed`. See [the pipeline
  artifact boot](overlap-scheduling.md#the-pipeline-artifact-boot).
- **Capture.** Unless `--no-device-graph-capture`, the boot captures through one
  runner, `engine_driver::artifact::capture`, a port of MAX's
  `ServeGraphCaptureRunner`, for plain and speculative artifacts alike, at any
  data or expert parallelism.
  The plan is a list of shapes `(rows per replica, query width, cache bound)`:
  every row count from 1 to `capture.max_batch_size`, at every width in
  `speculative.verify_widths` (plus the operator's
  `--num-speculative-tokens-per-batch-size` schedule; plain decode's width 0
  without speculative decoding), at every cache length a KV tree leaf names as a
  probe (`CacheLeaf::probe_cache_lengths`). Where the kernels size the dispatch,
  the plan also probes the last cache length of each key between two of those
  (`KvTree::key_boundaries`), so a step just under a change of key replays its
  own launch. Warmup walks it largest first over null-page probes that claim no
  KV, and captures each distinct key once. A key is `(rows, q, MultiAttnKey)`,
  the tree's key at the verify width and, under speculative decoding, at the
  draft's query width (`draft_query_len`). On a `per_row_verify` export the key,
  the probes and the records resolve at the export's `K + 1` at every verify
  width, while the shape's `q` keeps discriminating the width; the width-0
  context shape keeps its one query row. A served decode or verify step aligns
  its furthest cache reach up to the next probed length, stages the dispatch
  records and host lengths of that shape on every replica, and replays. A step
  whose replicas hold different row counts is padded to its widest replica with
  inert rows on the null page (`capture::pad_replicas`; the pad rows' outputs
  are dropped), except on an overlap chain, which reads its outputs by row and
  runs such a step eager. The export records how a replay gets each host input
  the graphs read (`capture.host_inputs`, keyed `<group kind>.<field>`): `shape`
  inputs follow from the aligned shape, `staged` ones are copied from a
  page-locked buffer rewritten every step, and `pinned` ones are staged at the
  recorded value for every step, as the fused sampler's `max_k` (-1) and
  `min_top_p` (1.0) are, so they bound every row while each row's own values
  stay exact on the device. A decoder that reads a host input the export records
  no mode for (per-request content such as replay cuts) cannot capture
  (`capture::capture_blocker`); with capture on, such a decoder fails the boot.
  A capture that fails ends the process, naming the key and the CUDA error, and
  a capture that leaves the eager floor short fails the boot: there is no eager
  fallback. A context step and a step with an image row run eager. The top probe
  is the furthest a served step reaches (`capture::top_probe`: `--max-length`
  plus the widest verify, the drafts written past it and the fed margin, as
  MAX's `_effective_max_cache_length` adds the speculative slack), and a step
  past it fails, as MAX's `_bucket_cache_length` raises. Under `--overlap`
  capture must leave the widest eager step's measured room free, which an
  eager step on the chain launches into without a sync, and a verify step on
  the chain replays its graph over the inputs the feed wrote in place (see
  [the pipeline artifact
  boot](overlap-scheduling.md#the-pipeline-artifact-boot)).

  Each `AttnKey` in the `MultiAttnKey` carries a per-leaf `d64_split` code. The
  runner resolves that code at the verify and draft query widths using the same
  staged cache bound. A nonzero code adds a `d64N` suffix to the displayed leaf,
  where `N` is the code. Zero adds no suffix.

- **Per-replica distributions.** A graph that keeps its draft distributions
  per data-parallel replica takes one input and returns one output per
  replica, in replica order; the executor keeps a store per replica, sized to
  its rows, synchronously and on the overlap chain alike.
- **Against MAX Serve.** Each row's seed advances by every token it
  committed, and Qwen3.5's merged-window positions start at the row's cached
  length. MAX Serve leaves the previous step's accepted drafts out of both, so
  sampled output differs from MAX Serve's, as does Qwen3.5's greedy output
  once a step accepts drafts.

### Acceptance-mode manifest (non-greedy admission)

Greedy and stochastic acceptance compile to the same input arity, so
`check_spec_graph_inputs` cannot tell them apart — the difference is in the
graph body, not its signature. `gen_mef --input-spec <path>` writes a sidecar
JSON (`<mef-stem>.input-spec.json`) recording `acceptance_mode`
(`"greedy"`/`"stochastic"`, from whether `--use-greedy-acceptance` was passed)
and `mef_sha256` (a hash of the exported MEF). Before admitting sampled
requests, the engine re-derives the sidecar path from `--model-mef-path`,
re-hashes the loaded MEF, and requires the hash to match `mef_sha256` and
`acceptance_mode` to read `stochastic`. Any failure — a stale sidecar
describing a different MEF (hash mismatch), or a sidecar declaring `greedy` —
refuses them, so a sampled request gets `INVALID_ARGUMENT` rather than
silently sampling from the wrong distribution.
A spec MEF with no sidecar does not boot; regenerate it with `--input-spec`.

`gen_mef` refuses a spec export whose built graph records an acceptance
rule that differs from the one the sidecar would record.

A [pipeline artifact](serving.md#serving-a-pipeline-artifact) carries no
sidecar. Its `metadata.json` binds the MEF's hash, its input tree says whether
the graph takes a bitmask, and its `speculative.acceptance_mode` decides
sampled requests as a sidecar's does; an artifact that records none admits
none either.

The sidecar also records `per_row_sampling_acceptance`: whether the fused graph
keys each row's randomness off that row's own seed and applies that row's
top-k/top-p at verify positions. A manifest omitting the key reads `false`, so
the export serves greedy rows only.

It also records `bitmask_acceptance`: whether the fused graph carries the
per-position grammar bitmask input and masks the target logits with it before
selecting a token. Admission accepts structured output only on `true`
(fail-closed: a stale or undeclared manifest refuses it). `--input-spec` does
not set this — it is a bare output path deciding whether the sidecar is
written at all. The value comes from `--sampler-grammar`, which is on by
default and is what makes the exported spec graph carry the bitmask input. Do
not pass `--no-sampler` on a spec export: it is redundant (a spec export skips
the standalone sampler artifact anyway) and it blocks `--sampler-grammar`, so
the fused graph is built without the bitmask input. The adapter then rejects
the MEF's arity and startup fails.

A `per_row_verify` export's graph emits one raw confidence score per draft
position as a fourth float32 output beside its proposals, scored head-free
from the drafter's own head logits (DSpark's bigram-biased ones), plus a
`verify_lengths` row. A block draft's sampled arm keeps its distributions at
`output3` and emits no confidence outputs, so per-row verify needs argmax
draft proposals; the boot refuses a sidecar declaring both.
The top-level `per_row_verify` key declares that the graph verifies a
per-row prefix of the drafts it picks from those scores; the boot refuses
it on a drafter not checked for the capability.

The Qwen3.8-27B `DSpine`, DFlash2 and MTP drafters wire the head-free score
source. An export chosen with `gen_mef --draft-score-source head` (default
`head_free`) records `runtime_shapes.draft_score_source` in its sidecar, and
the boot refuses a source the registered drafter does not compute. Both
sources feed the same calibrator.

The engine resolves this record once — one manifest read, one MEF hash — and
re-verifies the hash against the file it is about to load. A MEF replaced in
between is a fatal startup error (`fused spec MEF does not match its resolved
capability record`, exit 1) rather than a load running under capabilities that
describe other bytes. To close the window between the hash and the load, the
engine hardlinks the MEF to a private staged name beside the path's *resolved*
target and both hashes and loads through that link. A published path that is a
symlink into a read-only store therefore cannot be staged; that, like any other
link failure, warns and falls back to loading the published path directly.

The fused spec MEF's input-slot count must match the engine adapter's slot
layout. The Gemma MTP adapter derives it from
`SpecSlotLayout::with_mixed_step_split(n_devices, GEMMA_MTP_KV_GROUPS,
the declared split mode).total_slots`: 36 slots at one device when the graph
declares no split record, 56 at TP2; a graph that declares the record widens
every KV shard by its last slot. The count tracks MAX's graph ABI and has
drifted through the per-KV-group width alone (6 → 7 when the packed
`max_lengths` split into `max_prompt_length` / `max_cache_length`, 7 → 8 when
`page_stride` was added). A mismatch fails startup (`graph ABI drift`), so
always regenerate the spec MEF from the same checkout that built the engine.

## Compatibility

Feature support against that contract today, one subsection per feature.

### Greedy MTP

Supported (`--temperature 0`).

### Per-request sampling

Resolved seed, temperature, effective top-k, and top-p values are carried per
row and plumbed into fused spec inputs. The fused graph serves sampled rows
when the loaded spec MEF's sidecar manifest (`gen_mef --input-spec`) declares
`acceptance_mode: stochastic` and `per_row_sampling_acceptance`, with an
`mef_sha256` matching the loaded MEF's bytes (fail-closed: arity alone cannot
distinguish a greedy from a stochastic export). A spec boot has no other graph
to serve them on, so any other spec MEF refuses sampled requests at admission
and a non-greedy engine default (`--temperature` above 0) at startup.

Exports from this checkout declare both for the Gemma 4, MiniMax-M3 and GLM-5.3
MTP graphs and the MiniMax-M3.1 DSpark graph. Their acceptance keys each row's
randomness off that row's own seed and samples every verify position from the
row's truncated tempered target, so sampled rows ride spec in any batch
composition, with or without capture, and the engine default may be non-greedy:
a request that sends no sampling parameters then samples per row like one that
does. An older stochastic export without `per_row_sampling_acceptance` derived
every row's randomness from row 0's seed, so it serves greedy rows only;
re-export it with a current `gen_mef`.

### Sampled draft proposals

Sampled-draft exports verify each draft against the distribution that produced
it. For drafts the host supplies, the engine restores a saved distribution
only when the verified drafts lead the saved drafts at the same committed
length; a row the overlap feed maps restores the preceding launch's saved
proposals. Otherwise it restores zeros, preserving exact acceptance. See the
[DeepSeek-V4.1 model page](models/deepseek-v4.1-flash.md) for its
sampled-drafting route.

### Logit penalties

A request's `presence_penalty` and `frequency_penalty` (OpenAI semantics,
`[-2, 2]`) lower each token's logit by `frequency * count + presence`, counted
over the tokens the request has generated, before temperature and the grammar
mask. The prompt never counts. The engine keeps the counts per request and
builds a CSR of `[token, count]` rows each step.

A request's `repetition_penalty` (MAX semantics: finite and greater than 0, no
upper bound) divides a positive logit and multiplies a non-positive one for
every token the request has seen, prompt included. `max export` resolves the
value from the checkpoint's `generation_config.json` into
`sampling_defaults.repetition_penalty`, and the engine takes it as the default.
A request that sets none gets the default; an explicit `1` disables it. The
engine keeps the prompt's unique tokens and the generated-token counts per
request.

While speculating, no registry spec graph applies them: `gen_mef` refuses
`--logit-penalties` on a spec export. A graph that admits penalties serves a
penalized request unpenalized. The MiniMax-M3.1 and DeepSeek-V4.1 `DSpark`
entries refuse a request whose presence or frequency penalty is nonzero or
whose repetition penalty is not `1`
([logit penalties](#logit-penalties)). No pipeline artifact's spec graph
applies them either; a `dspark` artifact refuses a nonzero penalty at
admission and every other serves it unpenalized
([serving from a pipeline artifact](#serving-from-a-pipeline-artifact)).

With speculative decoding off, a sampler MEF exported with
`gen_mef --logit-penalties` applies them through MAX's own penalty inputs. A
sampler MEF without them serves the request unpenalized with a one-time
warning, and under `--overlap` its counts lag the in-flight step. Zero or
omitted penalties leave the logits bit-identical.

### CUDA graph capture/replay on spec

Supported on every MEF export except `DSpark` outside MiniMax-M3.1's
data-parallel EP layouts, which run eager;
a
`per_row_sampling_acceptance` stochastic MEF captures sampled rows too (see the
[capture and MEF behavior matrix](#capture-and-mef-behavior-matrix)). Graphs are
keyed by (batch size, KV num-partitions) — the block adapter's by each
attention replica's rows and per-replica split-K counts, replicas padded to the
widest's rows above two — and warmup captures every shape decode
can reach while each device keeps its eager room free, so an exact key match
replays and only an uncaptured shape runs eager
([coverage](graph-capture.md#graph-capture-coverage)). Capture also
holds device memory back from the KV pool budget
([KV budget](graph-capture.md#kv-budget-under-capture)).

### Spec overlap

On by default when `--overlap` and the three spec helper MEFs are wired, plus
`--overlap-spec-realize-inplace-mef` when graph capture is also on; composes
with capture at TP2
([graph capture](graph-capture.md#spec-decode-the-same-shape-fed-in-place)).

On the block adapter and MiniMax-M3.1 DSpark a
context step (K = 0) launches behind the verify step in flight instead of
draining it. It stages a map of its own, with its grammar bitmask in page-locked
memory and a completion flag of its own. It syncs the devices first only when
the registry boot's launch gate (`engine_rt::registry_launch_gate`, see
[an eager spec launch behind a step in
flight](gpu-memory.md#an-eager-spec-launch-behind-a-step-in-flight))
finds a device short. See
[spec context steps](overlap-scheduling.md#spec-context-steps).

### Chunked prefill + spec

Coexist: every fused spec graph runs each prefill chunk, as MAX Serve's
unified graphs do. The registered drafters' graphs also write the drafter's own
context, which no other forward can. The scheduler and executor
share a startup capability snapshot combining the adapter with the MEF's
sampling and acceptance metadata.

A spec-only load turns chunked prefill on unless `--no-enable-chunked-prefill`
is passed. Every prefill then runs through the fused graph, whose transient
grows with the tokens in a step. The boot runs the widest context step through
the adapter on its stand-in cache, and the memory ledger claims what it
allocates ([GPU memory](gpu-memory.md#the-memory-ledger)), so chunking keeps
that claim at the prefill budget rather than at a whole prompt.

A spec boot serves each request up to `max_seq_len` less the speculative tail,
`2 * (K + 1)` plus the drafter's reach
([decode-time growth](kv-cache.md#decode-time-growth)): a verify step writes
that far past a row's committed length, and some fused graphs refuse a step
that reaches past `max_seq_len`. Ingress refuses a longer prompt and clamps
`max_new_tokens` to the rest, and `GetModelInfo` reports the reduced limit.

The scheduler stamps one step plan on each batch. Eligible decode batches,
and mixed batches under [mixed verify](#in-flight-batching--spec), verify
drafts; prefill, other mixed, widened, breaker-suppressed, or
unforkable-grammar batches use a K=0 context step. Context steps carry each
row's current grammar mask at position 0 and return fresh drafts, so a
request can verify immediately after the breaker cooldown. A per-row
stochastic export also serves sampled rows through both routes.

A prefix hit preserves speculation: every spec forward writes the drafter's
context, so drafter pages enter the joint prefix cache with the target's.
Recompute prefills the remainder through context steps. Admission refuses
image requests on a spec graph that takes no image embeddings, sampled
requests on a greedy spec export, including an inherited nonzero temperature,
and structured output on an export that doesn't declare bitmask acceptance.
The `DSpark` entries and a `dspark` pipeline artifact refuse a request that
sets a penalty ([logit penalties](#logit-penalties)). Spec execution failures
remain fatal.

No spec graph takes a `min_p` input, so a spec boot can't apply it. Admission
refuses a sampled request that sets a nonzero `min_p`, and boot refuses a
nonzero `--min-p` default. A greedy request is admitted, because argmax keeps
the top token at any threshold. A plain boot's sampler applies `min_p` per
row. A pipeline-parallel boot refuses a sampled request that sets a nonzero
`min_p`, because its tail stage receives no `min_p`.

`logit_bias` needs no work: MAX Serve accepts the field and applies nothing,
and Mach ignores it too, so a refusal would add a divergence rather than
remove one.

`repetition_penalty` is transported. A plain sampler MEF exported with
`--logit-penalties` applies it from the request, or from the engine default
(the artifact's `sampling_defaults` on an artifact boot, else `1`); one
exported without the inputs warns once and serves the request unpenalized, as
above. A spec boot ignores the artifact default and warns once at boot, and no
spec graph applies a request's penalty: a graph that admits penalties serves
it unpenalized with a one-time warning, while the entries that decline
penalties refuse it at admission.

`max_spec_decode_planned_step_count_total` counts each successfully constructed
batch's final plan once, with `plan` set to `verify`, `context`, or `plain`
(speculation off). It includes batches that later fail or roll back. The
existing eligibility and acceptance metrics describe why verification runs and
how many drafts it accepts.

### Grammar / structured output + spec

Supported on a spec MEF whose manifest declares `bitmask_acceptance` (a
`--sampler-grammar` export, recorded by `gen_mef --input-spec`): the `k + 1`
verify positions are masked from a fork of each `Enforcing` row's matcher, and
acceptance masks the target logits with them before selecting a token, capture
on or off. Admission refuses structured output on a MEF that does not declare
the bit ([constrained decoding](constrained-decoding.md)).

### In-flight batching + spec

Off by default: boot refuses spec with in-flight batching. Two opt-ins lift
the refusal.

- `MACH_ENGINE_SPEC_ALLOW_IN_FLIGHT`: any model. Mixed batches run a K=0
  context step; mid-stream-admitted rows get placeholder drafts and stay on
  the spec path.
- `--enable-spec-decode-mixed-batches` (mixed verify): implies
  `--enable-in-flight-batching` on a model whose registry entry lists the
  selected `--spec-algorithm` in `spec_mixed_verify`. A spec boot on any other
  model is refused rather than run with mixed verify silently off. With spec off
  it warns and changes nothing, and boot still refuses in-flight batching. With
  `--no-enable-in-flight-batching` it warns too, since no batch mixes, but
  prompt rows still reserve the MAGIC drafts.

Under mixed verify a mixed batch also verifies its decode rows' drafts:

- Each prompt row carries `k` MAGIC drafts (token 42) and restores no saved
  draft distribution, so it commits one token on its final chunk, chosen by
  the target alone, and none before.
- A prompt row reserves `chunk + block + max(k, draft reach)` KV positions:
  `block` is a trained block's reach, and the draft reach is `K - 1` for a
  draft loop, `K + 1` for a block tied to K, and 0 for a drafter that writes
  no draft KV ([KV cache](kv-cache.md#decode-time-growth)).
- The acceptance metrics count decode rows only;
  `mixed_verify_batches` counts the steps.
- The step runs eager and synchronously: no captured graph replays it, and
  under overlap scheduling the loop first retires the in-flight step
  ([overlap scheduling](overlap-scheduling.md)), so its decode rows reserve
  one verify span, not two.
- Grammar rows can use mixed verify on MiniMax-M3.1 DSpark EP8/DP2 and
  EP8/DP8 with a `bitmask_acceptance` MEF.
  MiniMax takes a mixed batch's masks late when it carries a grammar row in
  flight, prompt rows included, so the batch overlaps without a drain.
  A prompt row accepts zero drafts and samples at position 0 under its live
  grammar mask. Publication keeps the real-row to padded-row map for
  data-parallel batches.
  Other entries use a K=0 context step (`mixed_grammar`); an image row
  still requires a context step (`mixed_vision`).
- Under data parallelism, mixed verify obeys `--no-enable-in-flight-batching`
  on every replica. A drafter that replays a prompt row's boundary
  token mixes only under mixed verify, with overlap scheduling on or off.
- Each replayed prefill row's boundary token comes out of the prefill budget.
  At DP > 1 each replica's share is that budget divided between the replicas,
  minus one token per seat the replica can hold; at DP1 the step is trimmed to
  the budget minus one token per prefill row, floored at its decode rows'
  widths.
- A prefill-only step reserves no replay tokens: the trim above runs only on
  a step with both decode and prefill rows, so its replayed boundary tokens
  come out of the spec context cap's slack, not the prefill budget.

Boot refuses mixed verify, with the reason, when the selected spec adapter
refuses prompt rows in a verify step (`RuntimeSpecStepExecutor::prompt_rows`).
The Gemma MTP and MiniMax-M3.1 DSpark adapters take them;
the others refuse. Over a
recurrent state pool,
boot also needs the marker of step 1 below: its verify commits a prefill row's
state at its last real token, and the replay folds nothing for it (a row
longer than `K + 1` tokens is a prefill row). When mixed verify is in
effect, boot logs the adapter and the algorithm with
`mixed verify in effect: the spec adapter takes prompt rows in a verify step`.

To bring mixed verify up on a new entry:

1. Make the adapter's `prompt_rows` return `PromptRows::Taken`, only when its
   graph commits per row and accepts none of a prompt row's MAGIC drafts. With
   a recurrent state pool, boot also needs the spec MEF's sidecar to declare
   `verify_commits_long_rows`.
2. For `--spec-algorithm mtp`, set the entry's `mtp_drafter`.
3. Run the shared mixed verify suite (`engine-rt`, `mixed_verify_conformance`)
   at every layout the entry serves: implement its `Fixture` in the adapter's
   test file and expand `mixed_verify_conformance!` with the cases the adapter
   reaches (validation, eager step, proposal restore, per-replica context,
   launch after a synchronous mixed step). The scheduler test
   `every_mixed_verify_entry_fits_its_grid_and_carries_each_rows_drafts`
   covers the entry once it lists the algorithm.
4. List the algorithm in the entry's `spec_mixed_verify` and regenerate the
   [registry golden](models/README.md#registry-contract-golden).
5. On a GPU: the boot line, a smoke run, mixed verify steps above 0, and
   gsm8k within 2 standard errors of the entry's reference.

`--num-speculative-tokens-mixed-batch <k>` sets the drafts a mixed step
verifies, in `1..=K`: a decode row verifies its first `k` stored drafts, and
every step still proposes `K`. Without mixed verify it only warns. A registry
boot refuses a width below `K`; a pipeline artifact verifies a mixed step at the
width the flag gives.

Entries that declare mixed verify at `K`:

- `modular/MiniMax-M3.1-preview-ep8-dp8` (`dspark`) and
  `modular/MiniMax-M3.1-preview-tp` (`dspark` and its alias `dflash`); see
  [MiniMax-M3](models/minimax-m3.md#dspark).

With mixed verify on, a registry boot refuses
`--num-speculative-tokens-mixed-batch` below `K` on these entries; omit
the flag or set it to `K`. It also refuses a per-row export on a model
that declares mixed verify: a mixed step runs at `K` while a prompt row
keeps no verify slot, so the packed count falls short of the step's
budget. Re-export a plain MEF, or boot without
`--enable-spec-decode-mixed-batches`. An entry that declares no per-row
capability refuses a per-row export whatever the flag says.

Gemma 4 has no entry: it serves from its pipeline artifact, which verifies
mixed steps only when its export records `verify_takes_prefill_rows`. The graph
API Gemma 4 MTP verify commits prompt rows; its ModuleV3 build's does not.

### Verify width below K

`--num-speculative-tokens-per-batch-size` narrows how many of a step's K
drafts the target verifies, by per-replica decode batch size. Every step still
drafts K. A block drafter (`DSpark`, `DFlash`) emits its whole trained block
whatever K is, so lowering K saves nothing there; verifying fewer than K is
what trims the target's work when acceptance runs well below the block. The
flag takes the same JSON as Python MAX Serve's
`num_speculative_tokens_per_batch_size`:

```sh
--num-speculative-tokens 7 \
--num-speculative-tokens-per-batch-size \
  '[{"batch_start":1,"batch_end":8,"num_tokens":7},{"batch_start":9,"batch_end":256,"num_tokens":4}]'
```

- Ranges are inclusive and must start at batch size 1. Gaps and the tail past
  the last range carry the previous width forward.
- On a registry boot every width must be in `1..=K`, and a width below K
  needs the drafter's `supports_narrow_verify`, declared for the drafter
  checked at a width below K: the MiniMax-M3.1 DSpark entries. A pipeline
  artifact caps a width above K to K and serves a width of 0, a step that
  verifies no drafts, which its export records among `verify_widths` when
  MAX's schedule skips the drafter.
- The width resolves from the decode batch's widest DP replica. A mixed step
  keeps `--num-speculative-tokens-mixed-batch`.
- The fused graph's draft input is dynamic, so no re-export is needed: the
  sidecar still records K, and the step reads back K proposals for the next
  step.
- Captures key on the width (the block adapter's `BlockCaptureShape.k`).
  Boot plans each row count's partition runs at its scheduled width, so the
  capture count can differ from a K-wide boot. A static schedule gives each
  batch size one width, so the grid is not multiplied by the width count.
- Under `--overlap`, the in-place feed trims the previous step's K proposals
  to this step's width, and the KV reserve covers the step in flight having
  committed `K + 1`. The feed must name its graph `_narrow`, as the one a
  current `gen_mef` export writes does
  ([overlap scheduling](overlap-scheduling.md)).

To serve a width below K, a new model's adapter follows the checked ones:

1. Check K against the export once at boot (a drafter that serves only
   its block width declares `pins_k_to_block`), so the step path's
   proposals come from the export's contract.
2. Bind the step's drafts and logits from `inputs.k` (the width), never from
   a constant; the next step still drafts K from `config.spec.k`.
3. Call `feed_verified_drafts()` in the fed retire, so the previous step's K
   proposals trim to this step's width.
4. Key captures on the width, so a step replays only a graph built at its
   width.
5. Declare `supports_narrow_verify` — on the drafter descriptor for a
   descriptor-routed model, or on `RegistryEntry.mtp_verify` for an MTP
   route — and expand the narrow verify conformance suite for the model's
   fixture.

### Adaptive verify width

`--num-speculative-tokens` also takes a comma-separated list of values and
inclusive `a-b` ranges, such as `2,3,4,5`, `1-5` or `1-3,5`. A list
turns adaptive verify width on when spec is on and at least two
distinct widths remain after normalization: an eligible decode step
picks how many of the K drafts the target verifies — the width with the
most expected committed tokens per second, where the cost is the replay
time the boot measured for that width's captured graph. Ranges expand,
duplicates collapse and the list is sorted; the largest width is K,
which must match the export, and every step still drafts K. A narrower
width must beat the wider one's rate by more than 2 percent to take
the step; within that margin the wider width wins. The margin is a
fixed default, not a flag.

In an engine CLI YAML config file, you can also set
`num-speculative-tokens: [5, 3, 3]` to select widths 3 and 5.

The expected tokens come from the drafts the step is about to verify. On a
per-row verify export the choice reads the calibrated survival of the
stored scores, split per data-parallel replica exactly as the graph splits
its verify budget ([per-row verify](#per-row-verify)). A position no step
has labeled yet keeps the fit's prior intercept, and there the choice
imputes the score's own confidence, one-sided: the score can only lift the
survival above the prior-based estimate, never lower it. On a score-free
export it reads a moving average of past per-position acceptance, and a
probe at the widest width every 50 steps re-measures the positions past
the chosen width; the per-row path needs no probe, its expectation reads
the stored scores. A step with a row that holds K drafter proposals but no
scores for them keeps the widest width, warns once, and counts in
`max.spec_decode.unscored_choice_count`; a new, stateless or
grammar-corrected row ranks last instead.
Under `--overlap` the stored scores are the previous generation's, so the
choice lags the graph's allocation by one step.

`--adaptive-speculative-min-batch-size` sets the smallest decode batch, as
the widest DP replica's rows, that may verify below K; smaller batches
verify K. Unset, the default, means no floor: every batch may narrow.

Boot refuses:

- a list whose largest value is not the export's K (checked against the
  fused spec MEF's sidecar), or that does not fit the drafter's trained
  block width;
- a directly configured list that is not strictly ascending and ending
  at K (the CLI list is sorted and deduplicated first);
- a width below K on a drafter that does not declare `supports_narrow_verify`;
- a list combined with `--num-speculative-tokens-per-batch-size` (both choose
  the decode width);
- `--adaptive-speculative-min-batch-size` without a list, or set to 0;
- `--adaptive-speculative-cost-context-length` 0 or above `--max-length`
  with a list;
- a list with device graph capture off, which times no replay and so never
  narrows.

Boot plans partition runs for each allowed verify width once the widest replica
reaches `--adaptive-speculative-min-batch-size` rows. Below that floor it plans
only K; on a per-row verify export that carries a width list, a below-floor step
verifies K whenever some row holds a K-long stored prefix and takes the context
step otherwise. Whole-batch verify derives dispatch at the selected width.
Per-row verify derives dispatch at K and keys the graph by the selected verify
budget. Widths that plan the same row count and capture length share one KV
claim. At each row count, boot visits K's claims first so a memory stop
preserves the cold-start width. It offers the widths on each shared claim widest
first.

With a width list, boot replays each newly captured graph on real KV pages at
`--adaptive-speculative-cost-context-length` cached tokens per row (default
8192). It caps that length at the capture length and leaves room for the anchor,
K proposals, and the drafter's writes. The artifact route's replay window is the
device compute alone: the end event is recorded right after the replay, and the
outputs are read back after it, so the next replay starts clean. The registry
route's boot probe times its whole step. If the length falls below that width's
run start, the pool refuses the claim, or the replay misses, that attempt
records no timing. Boot times every width at a row count at one length: the
longest length at or below the cost context length that every width covers with
a captured run, which serves its run start through its bound. A width with no
covering run at or below the cap is logged and left untimed. On the artifact
route a row count whose widths stepped down to different lengths after a refused
claim is re-timed at its shortest, and a width that cannot time there stays
untimed. The adapter route's base path, for an adapter with no boot capture
plan, times each width at its own length and warns when one row count's entries
differ. Boot warns when a timed entry sits below the cost context length the
engine's limits allow. Boot keeps its median replay time per (width, rows).
Without a list, boot skips timing. Widths without a timed entry at their
covering rows are skipped. If the widths share no timed cache length, the step
verifies K. The graph count grows with the width count, but the capture memory
does not: the graphs share the capture pool, and the ledger claims one share
whatever the width count. A step runs the width the choice picked; a batch shape
that was not captured at that width replays nothing and runs eager. Boot logs
each narrow width with no timed replay and excludes it from cost comparisons. If
no narrow width was timed, every step verifies K, and so does a boot whose
widest width has no timed entry: a narrow width wins only by a comparison
against K. That warning is by design, not a fault: the sweep times nothing below
the ladder's floor — every step verifies K there — and the registry route's
scheduler logs the same message, so a width the floor leaves untimed is expected
to be named. The registry sweep skips larger shapes after an attempted capture
fails. An adapter refusal leaves other shapes eligible for capture.
The `adaptive verify cost table` boot lines print on both routes:
the artifact route's sweep and the adapter (MEF) route's warmup log the same
table, so a MEF boot's log carries its cost curve too. On the adapter route, a
width whose warmup finds a covering capture is timed at that width too: the
replay restages its verify budget per width, and every width at a row count
times at the same cache length there. Measured on DeepSeek-V4.1-Flash DEP4 on
B200: 32 graphs with the flag off, 45 at `{3,5}`, 71 at `{2,3,4,5}`, and about 8
GiB capture peak per device in each case. The capture completion log's
`captured` counts graphs at every width and `targets` counts row targets, so
`captured` can exceed `targets` with a width list.

While the ladder is configured, the executor also times served steps live: it
arms a pool of device events once per boot, and of the narrow-capable steps — a
captured decode verify step whose rows reach the adaptive floor — one in eight
is bracketed, so a step that cannot narrow, a flag-off boot and the seven steps
between samples pay no event at all. The bracket's replay runs between two of
the pool's events — except a verify step launched behind a context step on the
shared chain, which runs untimed — and the elapsed is read without blocking: on
the overlap routes at a later step's retire, which reads only a pair closed two
or more launches back, so the step that retire synced follows the pair's end
event on the stream and no event call waits on the device; on the synchronous
routes after a later step's readback, which has drained the stream. A pair that
never gets a successor waits, unqueried, for a later step. On the artifact
route the boot window and both live brackets, synchronous and overlap, time the
captured replay alone between two timed device events: the input staging, the
draft feed and the readback fall outside, so the drift band compares like with
like. A bridge without timed events falls back to host wall time; a bridge whose
events answer no elapsed leaves the sample untimed. The registry route's
synchronous step and its boot probe both time the whole step, readback
included; its overlap path times the staging and launch but not the readback.
The live sample measures device 0's stream. Replicas run the same padded shape
and meet at the model's collectives, so device 0's window tracks the step's; a
DP replica that runs a longer batch can still sit outside it. If the device
refuses a timed event at boot, the feed stays off with one warning, and the feed
arms only when boot timed some entry. Only replayed verify steps are timed, and
only when a ladder is configured; a sample from a step that ran eager is
dropped, and a verify step launched behind a context step on the shared chain
runs untimed. The scheduler folds each retired step's timing into a live cost
overlay beside the boot table: per (width, rows) cell it keeps a ring of the
last 16 samples, and a cell's effective cost is the ring's median once at least
8 samples have landed and the median leaves the boot cost by more than 15
percent; otherwise the boot cost stands. At one sample in eight narrow-capable
steps the ring's gate lands within a few dozen decode steps. A width with too
few samples at a rows cell takes the additive correction of the gated sibling
width with the most samples there, so a drifted rows cell moves its widths
together and the comparison stays like for like. The boot table itself never
changes, and every effective-cost change logs one debug line naming the cell,
the boot cost, the live estimate and the kind.

### Per-row verify

A `per_row_verify` export verifies, per row, a prefix of its K drafts that
the graph picks on the device from the draft scores: each data-parallel
replica spends a verify budget of `R * w` drafts — its live rows' best
prefixes by calibrated survival, `R` its rows holding proposals — where
`w` is the step's average verify width. Export with `gen_mef
--per-row-verify` or `max export --per-row-verify`; the flag needs the
scores (they choose each row's prefix) and is refused on a route whose
verify path wires no per-row selection, and on a layout the adapter
checked apart: HiSparse, and a `--data-parallel-degree` that leaves more
than one device per replica. The sidecar records the top-level
`per_row_verify` key, and a value the engine cannot parse refuses the
boot. The export also arms the in-place feed's scores build, so a
per-row boot serves under `--overlap`: its gate demands the `_scores`
submodel and refuses a score-free feed
([overlap scheduling](overlap-scheduling.md)).

Per row shares the step's verify budget of `R * w` drafts per replica;
it does not add a budget of its own. A row with fewer than K stored
drafts has no proposal to verify, keeps no verify slot, and holds no
budget share. A per-row decode step keeps the controller's width while
any row holds a K-long stored prefix, and takes the context step when
none does; the rule covers the adaptive width list's choice and the
per-batch-size schedule's width alike, a width the adaptive floor
raises included, and a step re-reads it once a row leaves the batch.
A registry boot refuses a per-row export on a model that declares mixed
verify, so no mixed step runs there, and one that declares no per-row
capability refuses it outright; an artifact boot started with
`--enable-spec-decode-mixed-batches` serves mixed steps beside per-row
rows and verifies each at the sidecar's `mixed_verify_width`. When the
controller (the width list, the per-batch-size schedule) narrows the
step below K, per row moves verify slots from lower-survival rows to
higher-survival rows.
The graph treats any row of all MAGIC token IDs as draftless. If the
drafter proposes that exact sequence, the scheduler counts it as a stored
prefix and the graph spends less than the scheduler estimated.

The graph packs each row's picked prefix into one verify of `B * w`
drafts, so a narrow budget cuts the target forward, not only which
drafts count ([GLM-5.3](models/glm-5.3.md#per-row-verify)), and the
packed count keeps that extent exactly, the unspent tail as filler.

Boot pairs the key against the registered drafter fail-closed:

- `per_row_verify` on a drafter that does not declare
  `supports_per_row_verify` is refused; a model declares it on its drafter
  descriptor or its entry's `mtp_verify`.
- A per-row export that also carries the decoder-replay kept-row inputs is
  refused: a per-row step's merged lengths are the graph's own output, so
  the host cannot plan the kept rows a replay needs.
- `per_row_verify` beside `runtime_shapes.draft_proposal: "sampled"` on a
  block drafter is refused: its sampled arm keeps its distributions at
  `output3` and emits no scores; re-export with argmax drafts.
- A `draft_score_source` without `per_row_verify` is refused: the scores
  reach the outputs only under a per-row verify.
- A registry boot refuses a per-row export on a model that declares mixed
  verify when `--enable-spec-decode-mixed-batches` is on
  (`spec_mixed_verify` names the selected algorithm): a mixed step runs
  at K while a prompt row keeps no verify slot, so the packed count falls
  short of the step's budget. Re-export a plain MEF, or boot without
  `--enable-spec-decode-mixed-batches`.

Each step then carries, per row, the K drafts the drafter proposed, their K
scores, and the calibrator's K+1 coefficients; the step's verify width is
the average `w`, and the KV reserve covers `K + 1` per row, since a row may
verify up to K. A context step carries the same shapes, zeroed, and
verifies nothing, since the per-row graph binds all K drafts on every step.
An online calibrator turns the raw scores into acceptance probabilities:
one shared slope and one intercept per position, refit by a damped Newton
step every few observations from the accept and reject labels
verify produces, restarting cold when a window saturates or a fit leaves
its range. Each coefficient's step is damped by the labels it got in that
refit's window, `n / (n + 50)`, so a window with a few rejects at a deep
position cannot
sink its intercept. A cold fit starts at slope 0.5 and intercepts -0.2, and
a slope step that would turn the slope negative is dropped. Each
refit moves a coefficient by a bounded step, and a fit that turns
non-finite or out of range restarts cold, so a draining batch cannot run
the fit away. The scheduler pairs the scores each step reads back beside
its drafts with the accepted counts and per-row verify lengths of the
step that verifies those drafts.

With a width list in `--num-speculative-tokens`, the width choice reads the
calibrated scores — the expected accepted drafts at width `w` is the sum of
the top `R * w` survival values of each replica's live rows' stored scores,
instead of the measured-acceptance average. Under `--overlap` the stored
scores are the previous generation's, so the choice lags the graph's
allocation by one step. Per-row verify acts at any width below
K, from a list or from `--num-speculative-tokens-per-batch-size`; without
either, the boot refuses the per-row export. A registry boot refuses a
per-row export with mixed verify, and refuses one outright on an entry
that declares no per-row capability, so
`--num-speculative-tokens-mixed-batch` never applies there; an artifact
boot started with `--enable-spec-decode-mixed-batches` takes it as the
mixed width, capped at K. `--adaptive-speculative-min-batch-size` still
does, and a floor above every
reachable widest-replica row count is refused at boot.
Captures key on the rows and the width `w`, so a step replays only a graph
captured at its own width.

Under `--overlap`, the feed helper also scatters the previous step's scores,
so a per-row boot of an adapter whose overlap path carries the pair demands
the `_scores` build of the in-place helpers
([graph
capture](graph-capture.md#spec-decode-the-same-shape-fed-in-place)).
An adapter whose overlap feed and readback carry no score pair refuses a
per-row export under `--overlap` at boot, and one whose fused graph reads
the scores only on its per-row tail refuses an export without
`per_row_verify`; a per-row export also refuses a data-parallel step on
such an adapter. Without the `per_row_verify` key, none of this exists: no
calibrator, the measured-acceptance width source under a width list, and
the plain helper names.

### Tensor parallelism + spec

Spec decoding runs at whatever device count its spec MEF was exported for:
each adapter derives its device-major inputs from the exported topology, and
the registry does not cap the count. At each shape below, with graph capture
on, the request suite answers correctly, and acceptance holds across shapes
(accepted drafts per verify step, eager / captured, over 64 random-token
prompts at concurrency 8 on B200s):

| Model, drafter                                | Shapes        | Acceptance                             |
|-----------------------------------------------|---------------|----------------------------------------|
| `nvidia/Gemma-4-31B-IT-NVFP4`, MTP K = 3      | TP2, TP4      | 2.28 / 2.41 at TP4                     |
| `google/gemma-4-31B-it`, MTP K = 3            | TP1, TP2      | 2.11 / 2.15 at TP1, 2.12 / 2.08 at TP2 |

These rows predate the unified KV pool; on the pool, only Gemma 4 31B NVFP4
MTP at TP4 was rerun (request suite, 78 of 78 correct).

Captured and eager greedy output need not match bit for bit. On random-token
prompts, whose logits are near-tied, they can diverge on a few rows at any
shape, TP1 included; on 64 real chat prompts they match exactly for Gemma 4
31B at TP1.

MiniMax-M3.1 DSpark's helper wiring is covered on the host at TP1, TP2, TP4
and TP8, and on GPU at TP2 and the separate EP8/DP2 entry.

Spec overlap needs `--overlap-spec-realize-inplace-mef` under TP: the eager
device-feed chains are dev0-only, and the scheduler stops bumping
`cache_lengths` host-side once overlap is active, so a dev0-only feed leaves
the other shards short rather than merely slower. Without
it (only reachable with capture off, since capture makes the flag mandatory)
the engine reports the run as non-overlapped and the host bump stays on.

### DFlash2 block drafting

A block-diffusion drafter proposes a whole block of `K + 1` tokens in one
draft forward rather than `K` autoregressive steps, from hidden states tapped
at target layers. Select with `--spec-algorithm dflash2`; the model registry
must declare it. Qwen3.8-27B's (`z-lab/Qwen3.8-27B-DFlash2`, MAX's
`dflash2_qwen3_5`, TP1 only) and Beam 1.0's (TP4/EP4) serve from their
`max export` artifacts ([Qwen3.8-27B](models/qwen3.8-27b.md#export),
[Beam](models/beam.md#dflash2)), where a mixed step verifies under
`--enable-spec-decode-mixed-batches`. Qwen3.8-27B's decode verify steps also
capture, and under `--overlap` they launch behind the step in flight through
the export's in-place spec feed. Its recurrent rollback replays through the
verify ring over a fixed `K + 1` rows per request, so a step's shape does not
depend on what it accepts.

### DSpine block drafting

DSpine proposes its whole block per step from hidden states tapped at target
layers, and picks each drafted token from a top-K candidate set its bridge
refines. The drafter is the separate `tencent/Qwen3.8-27B-DSpine-b16`
checkpoint (MAX's `DSpineDraftModel_ModuleV3`), exported with
`--speculative-method dspine`, and serves from its `max export` artifact
([Qwen3.8-27B](models/qwen3.8-27b.md#export)). It runs on one device only.
Its draft cache is one windowed bf16 KV leaf, and its embedding and
vocabulary head are the target's, drawn from the shared slots rather than its
own checkpoint.

The trained block is 16 wide: one anchor plus `K = 15` drafts, and the anchor
drafts nothing. Unset, the draft width is 15; a requested width must lie in
`[1, 15]`. An export carries the block's drafted slots only — a narrower
`--num-speculative-tokens` is refused at export — so a DSpine artifact
records `K = 15` and the engine reserves its `K + 1` rows. Narrow widths
exist in the pipeline config, but Mach serves DSpine only from an artifact,
which always records the full block. `--spec-algorithm dspine` selects the
algorithm, but a DSpine export serves from its pipeline artifact, whose spec
graph the engine binds by its input and output trees
([serving from a pipeline artifact](#serving-from-a-pipeline-artifact)).

A DSpine export defaults the target's recurrent state pools to float32, since
low-precision recurrent state drifts under hybrid speculation;
`--state-pool-dtype` can override it. At 27B that is
149.6 MiB per seated request against 74.8 MiB in bf16, +74.8 MiB. MAX's
architecture takes overlap support from the target, and the DSpine
architecture opts out of auto-enabling device graph capture;
`--device-graph-capture --force` can still enable it: the artifact route
records capture for every architecture and the engine decides.

### DFlash block drafting

No registry entry selects the block adapter: Laguna S-2.1's and
MiMo-V2.6-Flash's DFlash drafters serve only from their `max export` artifacts
([Laguna](models/laguna.md#speculative-decoding),
[MiMo-V2.6-Flash](models/mimo-v2.6-flash.md#dflash), [serving from a pipeline
artifact](#serving-from-a-pipeline-artifact)). The rest of this section
describes the adapter's code, which remains until it is removed. Unlike
Qwen3.8's DFlash2, K is
decoupled from the drafter's trained block: the sidecar must record the
registry's block (8) exactly, and `K + 1` must fit in it, because this drafter
leaves its anchor row undrafted. A drafter that samples its anchor slot drafts
its whole block instead — `K <= block` — as [Anchor
sampling](#anchor-sampling-and-mla-groups) describes. The
drafter's context cache is the tail KV group, in the target's windowed leaf.
The fused graph is the only forward
that writes it, so it serves every step: prefill, chunked prefill, prefix-hit
suffixes and mixed batches as K = 0 context steps (under [mixed
verify](#in-flight-batching--spec), a mixed batch verifies instead), decode as
verify steps, and the engine boots from the spec MEF alone. The block adapter
(`BlockSpecStepExecutor`) wires the fused graph's own layout, checked slot by
slot against its input-spec sidecar at spec init: one record per KV group that
owns one — a quantization scales group folds into its owner's — and the drafter
record's cache length reaching 8 past the verified rows, where the graph drafts
its block. With `--device-graph-capture`, decode steps replay captured spec
graphs keyed on the rows and split-K counts of each attention replica (the batch
size and each KV group's partition count at TP). A drafter whose block rows
split from the verified rows captures every batch size. Otherwise the
SM100 kernels make no length-dependent choice the key misses only while the
drafter's block attention stays under one wave of SMs — a batch times its KV
heads per GPU below the SM count at TP, a replica's rows times its heads at DP;
a batch past either runs eager, and capture warmup does not nominate it. Above
two replicas a captured step pads every replica to the widest's rows with inert
rows, so one capture keys every replica mix at a width.
`MACH_BLOCK_SPEC_PAD_REPLICAS=0` turns that padding off (`1` turns it on at DP2,
where it is off by default), and warmup then claims every batch size's own
per-replica key instead. Context steps run eager. `--overlap` takes the in-place
feed built for the three KV groups, which the spec export writes beside its MEF
(the standalone build is `gen_overlap_helpers --tp N --kv-groups 3`); see [graph
capture](graph-capture.md#adapter-capability-and-eager-dspark). Greedy
output under overlap matches sync away from split-K boundaries; sampled output
is statistically equivalent but not bit-identical
([why](graph-capture.md#sampled-output-and-acceptance-under-spec-overlap)).
Any spec init failure is fatal here, as on every spec-only boot: no other
executable writes the drafter's context.

Sampled rows ride spec on a stochastic export (`gen_mef` without
`--use-greedy-acceptance`). The graph's acceptance keys each row off its own
seed and applies its top-k and top-p at every verify position, so the sidecar
declares `per_row_sampling_acceptance`, and sampled rows are admitted as on the
MTP adapters; on a greedy export they are refused. Greedy rows in the same
batch verify greedily.

The drafter's files under `--spec-model-path` must still hash to what the spec
MEF's sidecar recorded in its `drafter` record.
`--dkv-endpoint` with prefix caching is admitted on that coverage: the dKV
store hash (`kv_config_hash` v5) folds the model, target-checkpoint, drafter
and vision-encoder identity, so a restart on a revised drafter, target
checkpoint or vision encoder rekeys the store share instead of restoring
stale KV. Every drafter whose context KV rides the store records that
identity — the block drafters, MiniMax-M3.1 `DSpark` and `DFlash2` included.
The record guards dKV's restart alone, so it is required only once the dKV
tier attaches — `--dkv-endpoint` with prefix caching on — except for the block
drafters, whose MEF bakes the drafter's `config.json` constants and which
therefore refuse a record-less export on every boot, dKV or not. A record-less
export of the others boots with a warning otherwise, while a recorded file that
changed since export refuses on every boot.

### Anchor sampling and MLA groups

Two block-adapter capabilities cover a drafter that drops the DFlash
assumptions. Both are declarative in the registry entry, so a DFlash graph
keeps its exact behaviour and its sidecar slot table unchanged.

**Anchor sampling.** A drafter that samples its anchor slot drafts its whole
block, so a block of 3 proposes 3 and the target verifies 4 rows: the draft
width equals the block rather than trailing it by one.
`DrafterDescriptor::samples_from_anchor` is what the adapter's `K` gate and the
sidecar's block rule read. A drafter that leaves its anchor undrafted keeps the
`K + 1 <= block` rule.

**MLA dispatch records.** A KV group whose `dispatch_metadata` claims the MLA
record gets ten slots per device instead of eight, and three more for the
quantization scales group it folds. The order is `KVCacheInputsPerDevice`'s
(`max/python/max/nn/kv_cache/input_types.py`), the per-device record the
spec graphs flatten:

| Slot | Input                               | Residency | Present          |
|------|-------------------------------------|-----------|------------------|
| 0    | `kv_blocks`                         | device    | always           |
| 1    | `cache_lengths`                     | device    | always           |
| 2    | `lookup_table`                      | device    | always           |
| 3    | `max_prompt_length`                 | host      | always           |
| 4    | `max_cache_length`                  | host      | always           |
| 5    | `page_stride`                       | host      | always           |
| 6    | `kv_scales`                         | device    | quantized groups |
| 7    | `scales_page_stride`                | host      | quantized groups |
| 8    | `scales_lookup_table`               | device    | quantized groups |
| 9    | `attention_dispatch_metadata`       | device    | always           |
| 10   | `draft_attention_dispatch_metadata` | device    | always           |
| 11   | `mla_num_partitions`                | host      | MLA groups       |
| 12   | `draft_mla_num_partitions`          | host      | MLA groups       |
| 13   | `mixed_step_split`                  | host      | declared exports |

A scales group owns no record of its own: the record of the group it calibrates
folds it, exactly as the base MEF's `InputSlotMap::kv_group_scales` does, so the
fused graph's target tree matches the base graph's leaf for leaf. Its three
slots read the scales group's own pages, page stride and page table — the scales
group is its own leaf with its own pages, so its table is not its owner's.
A paged leaf of an export that declares it also ends with the mixed-step split
record, which the adapter takes from the MEF's sidecar, so a device claims 14
slots per record at most.

Both dispatch records follow the group's `DispatchMetadataSchema`. An MLA
record is `[batch, q_max_seq_len, num_partitions]` — MLA carries its KV bound
in `max_cache_length`, so there is no fourth field — followed by the
mixed-step split's decode view `[decode_batch_size, decode_q_max_seq_len,
decode_num_partitions]`, which is zero on a step that does not split and
always zero on the draft record, because a draft forward never splits. The
kernel reads the record on the device, which is why the partition count also
needs the host `mla_num_partitions` scalars beside it: two entries, one count
per view.

The width each record is staged at is the one the fused spec MEF's
`--input-spec` sidecar declares, bound at boot. An export that predates the
decode view keeps serving at three entries and a one-entry scalar, which is
the whole of the pre-#109987 ABI; any other width the engine cannot stage
stops the boot, naming the KV group, the slot and the field, instead of
letting the first launch refuse the record. The width a base MEF's groups
claim follows the same rule, in
[KV cache](kv-cache.md#device-major-slot-layout).

The split-K sizing fans out on Q heads (the latent is replicated, so KV heads
cannot drive it) over the TP degree. A group on `PartitionPolicy::SelfSized`
fixes the count at 1, which is legal at every split and leaves the capture key
holding the batch alone.

The `draft_*` pair is declared by every block export, DFlash's included, and a
graph that rebuilds the record in-graph at the block width simply ignores it:
the slots exist for one ABI across the block graphs, not because every graph
reads them.

**The drafter group's dtype.** `DrafterDescriptor::kv_dtype_pinned` says
whether the cache dtype is the drafter's own: a drafter whose own projections
fill the cache pins bf16 whatever the target's `--kv-cache-dtype`, while an
unpinned group, for a drafter that caches the target's latent, takes the
target's dtype.

**Capture.** A padded-DP step's key is derived from the real batch through the
same sizer its records are staged from, so an MLA group's Q-head fan-out and
its self-sized count reach the replay key too, and the shared count is stamped
into every replica's key slot — an empty replica included, because the padded
batch fills it like any other.

**The grammar bitmask follows `strict_load`.** A `Block` spec MEF's acceptance
commits every row of its block, so a padding row it cannot mask would be
accepted as a draft. A `strict_load` entry's boot therefore refuses a spec MEF
whose sidecar does not declare `bitmask_acceptance`; any other entry keeps its
spec MEF, so one an earlier build accepted still boots.

**Block graphs take no penalties, and what the engine does about it.** A block
verify has no penalty inputs: the fused graph's ABI declares none, MAX refuses
to export one (`logit_penalties` raises for a block draft), and the adapter
stages none — only the single-token verify adapters take the four
`LogitPenalties` inputs the sidecar's `runtime_shapes.logit_penalties`
declares. Nothing in the block path consumes a
row's penalty: `SpecSamplingParams` carries seed, temperature, `top_k` and
`top_p`, and the engine's GPU sampler, which does apply penalties, never runs
on a spec boot. The admission answer is the backend's
(`SpecBackend::takes_penalties`):

- A block entry would admit a request carrying a presence, frequency or
  repetition penalty, and the penalty would have no effect on its fused step;
  no registry entry uses the block backend now.
- MiniMax-M3.1's `DSpark` entries refuse the request at admission, naming the
  parameter.

### Recurrent state pool + spec

Rejected at config validation unless the model's registry entry sets
`spec_state_rollback`. Verifying K tokens advances every gated-DeltaNet layer's
recurrent and conv state, and a rejected token cannot be undone by moving a KV
length pointer; the flag asserts the model's fused spec graph carries the
state-pool inputs, and rewinds the state to the accepted length. A newly
admitted request's live recurrent pages are zeroed by `Zero` ops the step
carries ahead of the spec forward.

GLM-5.3-Flash's fused MTP graph rolls its KDA state back inside the graph
too, but serves from its `max export` artifact through `engine-executor`,
which takes the cache layout and the graph's inputs from the artifact; see
[GLM-5.3-Flash](models/glm-5.3-flash.md).

Nemotron-H's `DSpark` graph rolls back by **replay** instead. Its verify
reads the live conv and SSM pools without advancing them and keeps each Mamba
layer's replay inputs for the last K+1 rows; the graph then replays only the
accepted rows into the live pools. It binds no ring and no shadow leaf. It
serves from a `max export` artifact, which records the rollback itself.

The verify ring is a scratch leaf of the KV pool (`rec.ring` in the registry,
`linear_attn/ring` in an artifact): one page per seated request, allocated at
admission and addressed by its own `[num_layers, batch]` row table built from
the request's scratch page id. The ring's `ring_len` follows the verify window,
rounded up to a length the ring kernels are compiled for: 2, 4, 8 or 16 for
gated-delta, 2, 4 or 8 for KDA. The engine fits the registry's geometry to
`K + 1` at boot. Artifact boot derives the pool view from the artifact's
exported KV layout and separately checks the decoder's input tree against the
compiled graph.

## Sampling support matrix

Speculative decoding serves sampled rows through a per-row stochastic export.
The following table lists the current behavior for Gemma MTP:

| Sampling mode              | Capture | Spec behavior                                                                                                                                                                         |
|----------------------------|---------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Greedy: `temperature == 0` | Either  | Eligible; grammar rows included on a `bitmask_acceptance` MEF (under capture the bitmask is a replay-refreshed input); admission refuses structured output on other MEFs.             |
| Sampled: `temperature > 0` | Either  | Eligible on a `per_row_sampling_acceptance` MEF (each row samples from its own seed, with its own top-k and top-p at every verify position); refused at admission on a greedy export. |

With speculation off, per-request sampling supports mixed row values for
temperature, top-k, top-p, and seed.

## Capture and MEF behavior matrix

Single source of truth for how the engine starts up for each spec MEF × capture
combination on the Gemma-MTP adapter. Every spec boot resolves capabilities ONCE
at startup from the sidecar manifest (one read + one hash of the MEF bytes) and
re-verifies them when the MEF is loaded — a file replaced in between fails
startup instead of serving with capabilities the loaded bytes do not have. From
verification through load the engine reads the MEF through a private hardlink
that pins its inode, so an atomic replacement of the published path cannot swap
the bytes between the hash check and the load. Every spec boot resolves the
record: `bitmask_acceptance` gates structured-output admission and a greedy MEF
can declare it. Only a boot with spec off reads nothing at all. Capture warmup
always builds non-greedy synthetic rows, whatever the manifest says: they
capture the identical graph on a greedy-acceptance MEF (its graph never reads
the sampling inputs) and are the only rows that record the allocation-free
sampling kernel a stochastic MEF needs, so a missing or unreadable manifest can
no longer bake a capture-breaking greedy warmup into a stochastic graph.

| Spec MEF manifest                                                    | Capture explicit (`--device-graph-capture`)                                                                                                  | Capture default-on | Capture off                                    |
|----------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|--------------------|------------------------------------------------|
| Greedy acceptance                                                    | Boots; greedy batches ride captured spec, admission refuses sampled requests                                                                 | Same as explicit   | Boots; eager greedy spec                       |
| Stochastic + `per_row_sampling_acceptance`                           | Boots; greedy and sampled rows ride captured spec (per-row refresh)                                                                          | Same as explicit   | Boots; greedy and sampled rows ride eager spec |
| Old stochastic (no per-row key)                                      | **Refused at startup**: a graph drawing every row from row 0's seed would refuse every sampled request, so re-export it                      | Same               | Same                                           |
| Missing / unreadable / stale manifest                                | **Refused at startup**: `--spec` serves only a MEF whose sidecar names it a fused spec export                                                | Same               | Same                                           |
| Any manifest, MEF bytes replaced between startup resolution and load | **Rejected at load** if the replacement lands before the hardlink is staged; a later one is invisible and the originally-resolved bytes load | Same               | Same                                           |

The matrix applies to every MTP adapter. One spec path still refuses capture
on MEF exports: `DSpark` outside MiniMax-M3.1's data-parallel EP layouts.

CI covers the capture matrix with unit tests only (warmup batch construction,
captured-replay input refresh, and the startup gates); no in-tree test boots a
real fused MEF and replays a captured non-greedy step, because the MEFs are
multi-gigabyte artifacts built outside the repo. That end-to-end path is
validated manually on GPU hardware per change (capture-hit metrics plus an
eager-control output comparison); treat it as an explicit test gap.

## Flags

Off by default. Enable with `--spec`; the rest select the adapter (Gemma MTP, a
fused MTP graph, or a block drafter) and its fused spec MEF. Build the fused
spec MEF per the
[gen-mef README](../tools/gen-mef/README.md).

| Flag                                      | Default | Notes                                                                                                                                                                                                                                                                                                                                                                                  |
|-------------------------------------------|---------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--spec`                                  | `false` | Enable speculative decoding. `--model-mef-path` then names the fused spec-decode MEF.                                                                                                                                                                                                                                                                                                  |
| `--num-speculative-tokens`                | `2`     | Draft tokens per spec step (K): one value, or a comma-separated list of values and inclusive `a-b` ranges. A list turns [adaptive verify width](#adaptive-verify-width) on when spec is on and at least two distinct widths remain; ranges expand, duplicates collapse and the list is sorted. **The largest width is K and must match the fused spec MEF** (checked via its sidecar). |
| `--num-speculative-tokens-per-batch-size` | —       | Verify widths by per-replica decode batch size, as JSON ranges; unset verifies all K. See [Verify width below K](#verify-width-below-k).                                                                                                                                                                                                                                               |
| `--adaptive-speculative-min-batch-size`   | —       | Smallest widest-replica row count that may verify below K; smaller batches verify K. Needs a width list in `--num-speculative-tokens`.                                                                                                                                                                                                                                                 |
| `--spec-algorithm`                        | `mtp`   | `mtp`, `dflash2`, `dflash` or `dspark`. Must match the model's registry declaration and the sidecar. A `dspine` export serves from its pipeline artifact instead.                                                                                                                                                                                                                      |
| `--spec-model-path`                       | —       | Draft / assistant model weights. Optional for a self-draft MTP model; required for `dflash2` and `dspine`.                                                                                                                                                                                                                                                                             |
| `--synthetic-acceptance-length`           | —       | Benchmarking only. Acknowledges a spec MEF or pipeline artifact exported with a synthetic verdict; see [Synthetic acceptance](#synthetic-acceptance-benchmarking-only).                                                                                                                                                                                                                |

## Synthetic acceptance (benchmarking only)

InferenceX's AgentX throughput runs fix every engine's draft acceptance at a
per-model golden acceptance length (AL). vLLM calls it
`synthetic_acceptance_length` and SGLang calls it `SGLANG_SIMULATE_ACC_LEN`.
Mach follows the same rule with a synthetic verdict compiled into the fused
spec graph:

- Export with `gen_mef --synthetic-acceptance-length <AL>
  --no-sampler-grammar`. The verdict uses vLLM's minimum-variance schedule
  and ignores the logits. With `d = AL - 1`, the first `floor(d)` drafts
  always accept and the next accepts with probability `d - floor(d)`. `AL`
  counts the bonus token and lies in `[1, K + 1]`.
- Accepted drafts commit unverified, so output text is not a faithful
  decode. The verdict also ignores the grammar bitmask.
- Each accept draw is keyed by its row's seed and draft position, so the
  verdict works with the per-replica draft layout (`max export
  --draft-head-parallelism replica --draft-proposal sampled
  --draft-probs-layout replica`), where each data-parallel replica judges its
  own rows, as the real verdict does. A row gets the same verdict in its
  replica as in the whole batch only with per-row seeds, which the replica
  path passes. With a shared seed, each draw is keyed by the row's index
  within its slice instead.
- The sidecar records `synthetic_acceptance_length`. The engine refuses the
  MEF unless `--synthetic-acceptance-length` passes the same value. It also
  refuses the flag without `--spec` or outside `[1, K + 1]`, and logs a
  `BENCHMARKING ONLY` warning at boot.
- The verdict runs in the graph, not on the host. The fused graph drafts the
  next block from the accepted position, and overlap feeds the accepted
  counts to the next step on the device. A host-side override would
  desynchronize the drafts, cache lengths and Engram history.
- Confirm the run with `max_spec_decode_avg_acceptance_length`. It counts
  accepted drafts without the bonus token, so it reads `AL - 1`. The
  per-position acceptance rates read 100% up to `floor(d)` and
  `100 * (d - floor(d))` at the next position.
- A pipeline artifact takes its verdict from `max export
  --synthetic-acceptance-rate <r>`, where `AL = 1 + r * K`. Set the
  speculative config's `synthetic_acceptance_schedule` to `minimum_variance`
  for vLLM's schedule. The artifact's
  `engine_config.speculative.synthetic_acceptance_length` records `AL`, and
  the boot applies the sidecar's checks to it. The export refuses the rate for
  a model that needs grammar bitmask constraints. A pipeline-parallel replica
  takes no `--synthetic-acceptance-length`, so it refuses an artifact that
  records a verdict.
- Every step must verify all K drafts while the verdict is on, because a
  narrower step accepts fewer than `AL`. Both exports refuse a synthetic
  verdict beside an adaptive `--num-speculative-tokens` width list, and the
  engine refuses an artifact that records both. The engine also refuses the
  flag with a `--num-speculative-tokens-per-batch-size` or mixed width below
  K.

## Diagnostic environment variables

These are presence-checked unless noted: setting one to `0` still enables it.
`MACH_SPEC_PROVENANCE` requires the literal value `1`. The capture-coverage
knobs (`MACH_SPEC_CAPTURE_*`) are covered under
[Graph capture coverage](graph-capture.md#graph-capture-coverage).

| Env var                                                              | Read by                         | Effect                                                                                                                                                                                                            |
|----------------------------------------------------------------------|---------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_ENGINE_SPEC_STATS`                                             | executor shutdown (`engine-rt`) | Logs one cumulative spec summary (decode, attempted, committed and fallback batches; committed rows) on the `engine::spec_stats` target, if any decode batch ran.                                                 |
| `MACH_ENGINE_SPEC_TIMING`                                            | Gemma MTP adapter               | Per-step timing breakdown of the spec forward on the `engine::spec_timing` target.                                                                                                                                |
| `MACH_SPEC_PROVENANCE=1`                                             | `engine-spec-step`              | One `SPECPROV` line per row per step on stderr (`k`, `num_accepted`, verified drafts, committed tokens, bonus vs residual path) for the spec distribution gate. Incompatible with the harness's `--repeat-check`. |
| `MACH_SPEC_SCORES`                                                   | scheduler (`engine-sched`)      | One JSON line per request per verified position on the `spec_scores` target: `{"request":ID,"position":P,"score":S,"accepted":A,"verified":V}`. Silent when unset.                                                |
| `MACH_SPEC_NO_CACHE` / `MACH_SPEC_NO_TOKENS` / `MACH_SPEC_NO_DRAFTS` | Gemma MTP eager overlap chain   | Drops one of the three on-device feeds (`cache_lengths`, tokens, drafts) from the eager spec overlap chain. Diagnostics only; dropping the draft feed costs acceptance.                                           |

The log formats behind `engine::spec_stats` and `engine::spec_timing` are in
[instrumentation](instrumentation.md#enginespec_stats-shutdown-summary-mach_engine_spec_stats).

## Recipes

On a registry boot, one spec MEF serves every traffic mix. The default export
uses stochastic acceptance, and `gen_mef` builds it with the grammar bitmask
inputs (`--sampler-grammar` is on by default), so its manifest declares
`bitmask_acceptance` and, where the graph samples each row with its own
parameters, `per_row_sampling_acceptance`. Loaded with graph capture, which is
on by default, that one MEF speculates on greedy rows, on grammar-`Enforcing`
rows and on sampled rows, all from captured graphs ([capture and MEF behavior
matrix](#capture-and-mef-behavior-matrix)). `--use-greedy-acceptance` exports a
MEF that speculates on greedy rows only; capture does not need it.

Every MEF a launch loads must share `--max-batch-size`, `--max-length` and
`--kv-cache-page-size`, or the engine rejects the combination, and
`--num-speculative-tokens` must match the spec MEF's export-time `K`.

### Gemma 4 31B: overlap, MTP and capture

Gemma 4 has no registry entry: it speculates from its `max export` artifact, as
[serving from a pipeline artifact](#serving-from-a-pipeline-artifact)
describes. The NVFP4 TP2 configuration the measurements on this page cite
serves the same way.

Download the target and its MTP assistant (gated, needs `HF_TOKEN`):

```bash
HF_TOKEN=$TOKEN hf download google/gemma-4-31B-it \
  --local-dir ~/models/gemma-4-31B-it
HF_TOKEN=$TOKEN hf download google/gemma-4-31B-it-assistant \
  --local-dir ~/models/gemma-4-31B-it-assistant
```

Export the artifact with the assistant. It holds the fused spec graph, the
grammar sampler and the overlap helpers:

```bash
./bazelw run //max/python/max/_entrypoints:pipelines -- export \
  --model-path ~/models/gemma-4-31B-it --prefer-module-v3 --devices gpu:0 \
  --draft-model-path ~/models/gemma-4-31B-it-assistant \
  --speculative-method mtp --num-speculative-tokens 3 \
  --max-batch-size 16 --max-length 4096 --kv-cache-page-size 128 \
  --enable-structured-output --output ~/mefs/gemma-4-31B-it-mtp-bs16-4096.m
```

Run it. Warmup captures the decode shapes a replay can ask for while each device
keeps its eager room free
([graph capture coverage](graph-capture.md#graph-capture-coverage)). Each
captured shape holds its own persistent input map (with its stager's device
arenas) and workspace, which come out of the memory ledger's capture share and
the utilization headroom (capture has no driver fallback). The `release` word
after `--` selects the release cargo profile and the `--config=release` flag
builds the native libraries to match; a plain `./bazelw run //max/mach:run --`
serves a debug build:

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 \
./bazelw run --config=release //max/mach:run -- release \
  --model-id google/gemma-4-31B-it --weights ~/models/gemma-4-31B-it \
  --model           ~/mefs/gemma-4-31B-it-mtp-bs16-4096.m \
  --spec-model-path ~/models/gemma-4-31B-it-assistant \
  --device-graph-capture --overlap --address 0.0.0.0:50051
```

The artifact's `speculative` config turns speculative decoding on at the `K`
it was exported with; an export without the assistant serves the same model
with it off.

Capture is on by default; naming `--device-graph-capture` makes a config that
cannot capture fail at startup instead of booting eager. A request that wants
sampling sends its own `temperature`; otherwise the artifact's
`sampling_defaults` apply.

The artifact holds the overlap helpers and the spec feeds as graph roles, so
the launch names no helper MEF, and the boot refuses the `--overlap-*-mef`
flags. To run this recipe without capture, pass `--no-device-graph-capture`.
Without capture, the pool leaves room for what the eager warmups measure
([GPU memory](gpu-memory.md#the-memory-ledger)). Across devices an eager spec
step still must not spill, because a spill there can hang a collective
([GPU memory](gpu-memory.md#an-eager-spec-step-across-devices-must-not-spill)).

Be clear on what `--overlap` buys here. With the in-place spec feed, a spec
decode batch feeds the captured graph in place from the previous step's device
outputs and replays it, so overlap and capture do compose — including at TP2,
where the feed reaches every shard's `cache_lengths` replica. Measured on
gemma4-31B-NVFP4 TP2 the combination is a wash on throughput and a TTFT/TPOT
trade by concurrency; the per-concurrency table and the ceiling argument behind
it live in
[graph capture](graph-capture.md#measured-what-the-combination-buys-on-the-spec-path).
Take it for overlap's admission behaviour on a captured spec path, not as a
second TPOT lever stacked on capture. The mechanics of the in-place feed are in
[the same page](graph-capture.md#spec-decode-the-same-shape-fed-in-place).

### Headroom and engagement

Qwen3.8-27B serves MTP, DFlash2 and DSpine from its `max export` artifact; see
[Qwen3.8-27B](models/qwen3.8-27b.md#export) for its export and serve commands.
The rest of this section is about a registry spec boot.

Spec capture stops where a capture would take the eager room the memory ledger
keeps free ([graph capture coverage](graph-capture.md#graph-capture-coverage)).
The generic `spec graph capture warmup complete` log line reports what warmup
bought in its `coverage` field: a batch size missing from it decodes eager. An
adapter that declares its own boot targets logs the
`spec graph capture warmup complete (adapter targets)` summary instead, which
carries no `coverage` field; its serving policy is in
[shared capture manager](graph-capture.md#shared-capture-manager). An empty
`coverage` does not mean speculation is off, only that it runs uncaptured, so
judge speculation by its engagement (below), not by capture.

Leave more headroom than the same model needs without speculation. The memory
ledger claims the fused graph's widest context step, measured at boot. The
utilization is what leaves room for capture: capture spends only what the KV
pool and the eager room leave. Read the room from two startup log lines:

- `memory ledger: graph capture kept its graphs above the eager room` reports,
  per device, the graphs kept, the floor held and the free memory after
  capture. Few graphs mean little room; lower the utilization until warmup
  captures enough.
- Occupancy after warmup will exceed the requested utilization on every spec
  boot with capture on: warmup captures into the headroom, and occupancy counts
  memory the allocator keeps. It is not by itself a sign of running out of
  memory.

Speculation also shrinks the KV pool, through its draft KV leaf and the lower
utilization, so fewer pages remain. Concurrency is still bounded by
`--max-batch-size` and the scheduler admits against what the pool can hold, so
this is safe, but it bounds how much cache a replica keeps.
Behind an orchestrator, size its prefix-cache routing to the smaller pool
([orchestrator serving](orchestrator-serving.md#optional-speculative-decoding)).

Confirm speculation engaged instead of falling back. Boot with
`MACH_ENGINE_SPEC_STATS=1` and read the `spec decode` line the engine logs at
shutdown: `engagement_rate` should be near 1.0 and `fallback_batches` 0. At run
time, `max_spec_decode_eligibility_count_total` on the metrics port breaks
batches down by `reason`; `eligible` should dominate decode, with `not_decode`
covering prefill.

Benchmark + command detail:
[`../crates/engine-benchmark/README.md`](../crates/engine-benchmark/README.md).
Comparing against MAX's model worker:
[`../tools/offline-benchmark/README.md`](../tools/offline-benchmark/README.md).
Spec diagnostics: [diagnostics.md](diagnostics.md). Non-greedy per-request
sampling validation record (offline gate, local A/B, live shadow):
[dated eval record](internal/nongreedy-sampling-validation-2026-07.md).

## Related docs

- [Overlap scheduling](overlap-scheduling.md) — the overlap + spec + capture
  path.
- [Graph capture](graph-capture.md) — the capture key, the warmup sweep, and
  the in-place feeds a replay takes.
- [Scheduling](scheduling.md) — draft selection and verification accounting.
- [Recurrent state pools and checkpoints](recurrent-state.md) — the rollback a
  recurrent draft needs.
- [GPU memory](gpu-memory.md) — the target weights and the capture floor.
- [Instrumentation](instrumentation.md) — the engagement and fallback counters.
- [Diagnostics](diagnostics.md) — the opt-in spec env vars.
