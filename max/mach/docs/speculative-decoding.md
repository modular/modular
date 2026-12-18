# Speculative decoding

Speculative decoding in Mach serves from a pipeline artifact whose export
records a speculative config. The artifact's fused spec graph drafts and
verifies in one forward, and one model-agnostic path binds it, whatever the
method (MTP, DFlash, DFlash2, DSpine, DSpark); see
[serving from a pipeline artifact](#serving-from-a-pipeline-artifact). For
MiniMax-M3.1's DSpark at EP8/DP2, with two TP4 attention replicas, see
[MiniMax-M3.1 DSpark](models/minimax-m3.md#dspark-on-ep8dp2) for export and
startup commands.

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
grammar enforcement. In a fused spec graph exported with
`--enable-structured-output` the bitmask is a replay-refreshed input and
acceptance masks with it before the argmax, which is what lets an `Enforcing`
row speculate at all; the artifact's input tree says whether the graph takes
it. Admission refuses structured output on a graph without it. A row that
flips `Suspended` -> `Enforcing` mid-window keeps the tokens after the flip:
the window walk masks every position after the trigger, and the device has
already fed them, which a recurrent state cannot rewind. A window that ran
past the flip unmasked (a multi-step decode) drops them, with any step already
fed behind it. A grammar row whose matcher cannot roll back fails its window
walk, and the row is failed closed.
Capture covers every speculative artifact, sampled rows included. The
[recipes](#recipes) turn spec, capture and grammar on
together for Gemma 4.

## Architecture and status

Underneath that model, spec decoding splits into a generic serving layer and
the artifact's fused graph. The serving-side contract is generic —
`engine-sched` owns `SpecState`, the KV reserve (`K + 1` plus the drafter's
reach), committed-token
advancement, fallback, and metrics; `engine-spec-step` defines the logical
`num_accepted` / `next_tokens` / `next_draft_tokens` boundary, plus the
per-position confidence scores a score-on export adds (and a per-row
export's `verify_lengths` as a fifth). `engine-executor` binds the fused graph
under it from the artifact's input and output trees
([serving from a pipeline artifact](#serving-from-a-pipeline-artifact)).

With speculative decoding on, the fused spec graph serves every forward and
boots alone, as MAX Serve's unified graphs run every step: decode verifies
drafts, and prefill, chunked prefill, prefix-hit suffixes and mixed batches run
as K = 0 context steps (a mixed batch verifies under
[mixed verify](#in-flight-batching--spec)). No base executable loads, so a
failed synchronous spec step is fatal. The fused graph samples and masks every
row it serves, and admission refuses rows the export can't serve, such as an
image request on a spec graph that takes no image embeddings.

DFlash2 proposes a whole block per step — one anchor plus the drafts — from
tapped target hidden states, instead of extending autoregressively. Its
drafter is a separate checkpoint (`--spec-model-path`). Qwen3.8's and Beam
1.0's serve from their `max export` artifacts
([Qwen3.8-27B](models/qwen3.8-27b.md#export), [Beam](models/beam.md#dflash2)).

DSpine proposes a whole block per step from hidden states tapped at target
layers as well, but picks each drafted token from a top-K candidate set that
its bridge refines: a learned write scores every candidate from the slot
before it, and the strongest chain through the candidates becomes the drafts.
Its drafter is a separate checkpoint (`--spec-model-path`), like DFlash2's,
and its embedding and vocabulary head are the target's rather than its own.
It serves from its `max export` artifact; the artifact records the method as
`dspine` ([Qwen3.8-27B](models/qwen3.8-27b.md#export)).

MiniMax-M3.1's DSpark drafter is served from its `max export` artifact: a
7-wide block sampled from the anchor, with a draft KV group, so K may equal the
block. Current-graph parity with plain decoding and dataset accuracy remain
unqualified at every width. See [MiniMax-M3](models/minimax-m3.md#dspark).

Nemotron-3.5-Lightning's DSpark drafter is served from its `max export`
artifact: K=7 in blocks of 8 whose anchor drafts nothing. See
[Nemotron-3.5-Lightning](models/nemotron-3.5-lightning.md#dspark).

Muse Spark's DSpark drafter is served from its `max export` artifact on eight
devices, through the artifact executor (`engine-executor`). Its drafter samples
from its anchor slot, so its 7-wide block holds K = 7 drafts and the target
verifies eight rows. The executor binds the fused graph's image rows on the
step that carries them. See [Muse Spark](models/muse-spark.md#dspark).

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
`spec_decoder` graph is the fused spec graph: `engine-executor` binds it from
its input and output trees, as it binds a decoder, so one
path serves every pairing MAX exports, whatever its method. It is checked end
to end on Gemma 4 31B with its assistant drafter and with its DSpark drafter,
Qwen3.8-27B NVFP4 with MTP and with DFlash2 (captured and overlapped),
Qwen3.8-Flash-Next NVFP4 MTP, GLM-5.3 NVFP4 MTP at TP8 with EP8,
MiniMax-M3.1 with its DSpark drafter at TP2, Kimi K3 with its DSpark drafter
at TP8 on MI355X, GLM-5.3-Flash with its DFly2 drafter at TP4 with EP4
([GLM-5.3-Flash](models/glm-5.3-flash.md#dfly2-drafter)), DeepSeek-V4.1-Flash
with its DFly2 drafter at DP4 with EP4
([DeepSeek-V4.1-Flash](models/deepseek-v4.1-flash.md#dfly2-drafter)), and
Hy4-flash with its DFly drafter at TP4 ([Hy4-flash](models/hy4-flash.md#dfly)).

- **Inputs.** The decoder's groups, plus `spec` and `bitmask`. `spec` holds
  each row's drafts, seed, temperature, top-k and top-p, the batch's `max_k`
  and `min_top_p`, and `in_thinking_phase`, which is false for every row: rows
  decode under the strict acceptance rule, inside a reasoning span too. A
  row's temperature is its thinking temperature while it is in that span.
  `bitmask` holds the grammar's packed words and the flag the graph waits on.
  A target's own inputs past those are named groups too, such as the merged
  window's M-RoPE positions.
- **Penalties.** No group holds a penalty input: the engine feeds none, so a
  graph that declared MAX's `LogitPenalties` would not plan. An artifact whose
  `speculative_method` is `dspark` (DSv4.1, M3.1, Mistral Large 4) refuses a
  nonzero `presence_penalty` or `frequency_penalty` with `INVALID_ARGUMENT`
  (HTTP 400 at the orchestrator). Every other spec artifact serves the request
  unpenalized, as MAX Serve does, with a one-time warning. Zero or omitted
  penalties are admitted. A non-speculative artifact admits penalties as before;
  its sampler applies them when exported with `enable_penalties`.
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
- **Mixed verify.** `--enable-in-flight-batching` is the single switch for
  mixing prompt and decode rows. Where the export records
  `verify_takes_prefill_rows` (the spec pairing declares its verify commits a
  prompt row), and over a recurrent cache also `verify_commits_long_rows`, a
  batch with a prompt row automatically verifies its decode rows' drafts too.
  Elsewhere, a speculative boot refuses `--enable-in-flight-batching`
  regardless of overlap. GLM-5.3's
  export records the fact at DCP layouts too: its DCP `.cp` MLA ops take a
  prompt row on their whole-batch route, so the fused graph takes a prompt row
  at every decode context parallel degree for correctness on both routes. The
  ops split a mixed step's rows into a decode and a prefill view up to K = 7,
  which makes the mixed step fast; past that cap, under
  `MODULAR_MIXED_STEP_SPLIT=0`, and with prompt rows at both ends of the batch,
  the split stages zeros and the ops take the whole-batch route with the prompt
  row. A mixed step verifies `--num-speculative-tokens-mixed-batch` drafts,
  capped to `num_speculative_tokens`, or, unset, the decode width at its batch
  size. A grammar row mixes on a graph that takes the grammar bitmask, and the
  acceptance metrics count decode rows only, with `mixed_verify_batches`
  counting the steps.
- **Boundary replay.** With mixed verify on, an export that records
  `successor_replay` replays each cached prompt row's boundary token. Under
  overlap a step with such a row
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
- **Overlap.** Under overlap, context, verify and mixed verify steps
  launch on the overlap chain behind the step in flight, fed from it by the
  artifact's one feed role, `overlap_feed`. See [the pipeline
  artifact boot](overlap-scheduling.md#the-pipeline-artifact-boot).
- **Capture.** Unless `--no-device-graph-capture`, the boot captures through one
  runner, `engine_driver::artifact::capture`, a port of MAX's
  `ServeGraphCaptureRunner`, for plain and speculative artifacts alike, at any
  data or expert parallelism.
  The plan is a list of shapes `(rows per replica, query width, cache bound)`:
  every row count from 1 to `max_batch_size`, at every width in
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
  is the furthest a served step reaches (`capture::top_probe`: the export's
  `max_length` plus the widest verify, the drafts written past it and the fed
  margin, as MAX's `_effective_max_cache_length` adds the speculative slack),
  and a step
  past it fails, as MAX's `_bucket_cache_length` raises. Under overlap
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

### Acceptance mode (non-greedy admission)

Greedy and stochastic acceptance compile to the same input arity, so the
graph's signature cannot tell them apart — the difference is in the graph
body. A [pipeline artifact](serving.md#serving-a-pipeline-artifact)'s
`metadata.json` binds the MEF's hash, its input tree says whether the graph
takes a bitmask, and its `speculative.acceptance_mode` decides whether sampled
requests are admitted; an artifact that records none admits none.

## Compatibility

Feature support against that contract today, one subsection per feature.

### Greedy MTP

Supported (`--temperature 0`).

### Per-request sampling

Resolved seed, temperature, effective top-k, and top-p values are carried per
row and plumbed into fused spec inputs. The fused graph serves sampled rows
when the artifact records stochastic acceptance
([acceptance mode](#acceptance-mode-non-greedy-admission)). A spec boot has no
other graph to serve them on, so any other export refuses sampled requests at
admission and a non-greedy engine default (`--temperature` above 0) at
startup.

A stochastic export's acceptance keys each row's
randomness off that row's own seed and samples every verify position from the
row's truncated tempered target, so sampled rows ride spec in any batch
composition, with or without capture, and the engine default may be non-greedy:
a request that sends no sampling parameters then samples per row like one that
does.

### Sampled draft proposals

Sampled-draft exports verify each draft against the distribution that produced
it. Mach copies each step's distributions out of its output and keeps them on
the device the graph declares, one store per distribution input. The next step
restores each row from the newest kept copy that drafted for its request. A row
that no kept copy drafted for, such as a prompt or a padding row, gets zeros.
The acceptance reads a zero row as no distribution and judges its drafts as
point masses, so the target's distribution stays exact and only that step
accepts less often. See the
[DeepSeek-V4.1 model page](models/deepseek-v4.1-flash.md) for its
sampled-drafting route.

### Text watermark

At load time, Mach reads the profile from the artifact's
`engine_config.watermark` record and plans the decoder's `watermark` group for
it. The profile checks the inputs on every replica and declares which tensors
hold constants, the carried state or per-step data. The driver uploads the
constants before sizing the KV cache and stages per-step data with the other
decoder inputs.

The scheduler signals restarts. The profile decides which requests qualify,
what to restore on restart and how to pack each row. See
[the profile interface](../crates/engine-core/src/watermark.rs) and
[the dual-key implementation](../crates/engine-core/src/watermark/dual_key.rs).

The two profiles differ in where keys come from and how a restart restores
state, so each has its own section.

#### Dual-key profile

A pipeline artifact exported with `speculative.watermark: true` records the
`synthid_dual_key` profile. An engine serving it watermarks the text of the
requests that ask for it (`watermark_request_enabled`). No engine flag turns
the watermark on or off: to serve without it, export without it, so a
deployment never pays for a watermark it does not use. The export needs
sampled draft proposals. The fused graph applies the watermark to each
sampled draft and to each emitted token, under two keys the engine loads from
`MACH_WATERMARK_DRAFT_KEY` and `MACH_WATERMARK_TARGET_KEY`. Mach refuses to
boot with a missing key, a key shorter than 129 bits, or two equal keys and
never logs a key. This profile accepts the deployment switch only. It rejects
the per-request `watermark` object.

- **Per-request state.** The state goes from step to step as the
  [draft distributions](#sampled-draft-proposals) do. The graph takes each
  row's state as an input and returns the next as `next_watermark_state`, on
  each data-parallel replica's first device, where the replica drafts and
  verifies its rows. The executor keeps a copy of each step's output and fills
  the next step's input by request. Unlike the distributions, a copy stays
  while a seated request reads it, so a request that sits out a step keeps
  its state. Each batch lists the seated requests that hold state, and the
  executor drops the rows of the others. The memory ledger claims one full
  step copy per seated request, the worst case. A request starts its state
  on its first sample.
  Intermediate prefill chunks skip watermarking. On a restart after
  preemption or a discarded grammar step, the profile restores the segment
  length and the suffix of committed tokens that fits the exported preset.
- **Reasoning span.** Unless `--watermark-thinking-enabled`, a request that may
  reason is watermarked from the token after its first reasoning span close. A
  prompt that ends with the span close starts at once. The artifact names the
  delimiters. An accepted closing delimiter ends the current block so the
  next draft starts with the watermark active. A rejected delimiter leaves
  the request waiting unless the replacement token also closes the span.
- **Greedy rows** (temperature 0 or top-k 1) are never watermarked.
- **Overlap.** The device stream runs steps in order. A second step can read
  the state the first step returns before the first step commits on the host.
- **Disaggregated inference.** Set the keys on the decoder
  (`--disagg-role import` or `both`). An export-only engine samples no text,
  so it loads no keys, binds the watermark inputs with every row inactive,
  and claims no memory for the state.
  The prefill leg exports only KV. The decoder checks the last prompt token
  for the reasoning delimiter and starts the state on its first decode
  step. Only generated tokens enter the watermark history. The keys and
  history stay on the decoder.
- **Startup checks.** Mach refuses an artifact whose `watermark` group and
  `engine_config.watermark` record disagree, and
  `--watermark-thinking-enabled` on a diffusion bundle.

#### Binomial profile

The `binomial` profile watermarks with each request's own key and payload,
packed into eight configuration words, so it needs no deployment keys. See
[the binomial implementation](../crates/engine-core/src/watermark/binomial.rs).
Mach checks each request's `watermark` object with the reference's rules
before it seats the request, and refuses a bad one with `INVALID_ARGUMENT`
whose message never quotes a key or payload:

- **Fields.** `version` (only `v1`), `message` (1 to 64 bits of `0` and `1`,
  required), `hash_key` or a 1 to 16 digit hex `key` (one is required),
  `delta` (finite, at least 0, within `float32`), `reasoning`,
  `context_window` (if sent, equal to the exported window) and `enabled`.
  `enabled: false` with any other field is refused.
- **Modes.** `--watermark-mode per_request` (the default) watermarks only a
  request that asks; `default_enabled` watermarks every request that does not
  opt out; `enforce_all` refuses an opt-out. A default mode needs
  `--watermark-delta > 0`, the strength for a request that sends no `delta`.
  Either flag refuses to boot on an artifact without the binomial profile,
  which would otherwise serve every request unmarked.
- **Reasoning.** A request's `reasoning` field decides whether its reasoning
  span is watermarked. Without it, the span is watermarked only under
  `--watermark-thinking-enabled`. Skipping the span needs an artifact whose
  tokenizer records single-token reasoning markers; `reasoning: false`
  without them is refused.
- **Greedy rows** (temperature 0 or top-k 1) pass the checks and are not
  watermarked.

An artifact that records the `binomial` profile binds two inputs:

| Input            | Shape                   | Binding  |
|------------------|-------------------------|----------|
| `binomial_words` | `[rows, 8]` `uint64`    | Per step |
| `state`          | `[rows, S]` int32       | Carried  |

A request's state row is `S = 2 + W + B + 2C` 32-bit words: a header, the
count of recorded contexts, a `W`-token ring, `B` chain heads, then a hash and
a link per context. A request keeps every context it marks, up to `C`, the
artifact's `watermark_capacity` dim, which an export sets to its max length.
`B` is about `C / 4`, a power of two. Mach reads the context window `W` from
`S` and refuses a width that leaves `W` outside 1 to 255. At a 262,144-token
capacity a row is about 2.4 MB, held once per seated request and once per
batch row of a step. A row without a watermark stages zero words.

- **Carried state.** The state goes from step to step with its request, as
  the dual-key profile's does. A row that starts its state over takes the
  non-zero parts of the row its profile built on the host: the header and
  token ring on a first sample, plus the chain heads and the recorded hashes
  and links on a restart. The executor queues those copies on the input's
  stream after the zero fill and before the step reads it. Every other row
  continues its kept copy and costs no host transfer.
- **Start.** The first sample, including a disaggregated import, fills the
  ring with the last `W` prompt tokens and records whether the prompt ends
  inside a reasoning span. The index starts empty.
- **Restart.** After preemption or a discarded step, the profile replays the
  prompt and the committed output on the host. It fills the ring with the
  last `W` tokens, sets the reasoning state, and indexes the first `C`
  distinct context hashes of generated positions, skipping reasoning spans
  when the request asks. The context hash is `MurmurHash3_x86_32` with seed
  zero over the low 32 bits of each token. Rejected drafts and in-flight
  steps never enter the replay.
- **Redaction.** `Debug` output of a session or a row omits the
  configuration words, which hold the key and the payload.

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

While speculating, no pipeline artifact's spec graph applies them, since no
input of a decoder plan is a penalty input. A `dspark` artifact refuses a
nonzero penalty at admission and every other serves it unpenalized
([serving from a pipeline artifact](#serving-from-a-pipeline-artifact)).

With speculative decoding off, a sampler graph exported with MAX's penalty
inputs applies them. A sampler graph without them serves the request unpenalized
with a one-time warning, and under overlap its counts lag the in-flight
step. Zero or omitted penalties leave the logits bit-identical.

### CUDA graph capture/replay on spec

Supported on every export except `DSpark` outside MiniMax-M3.1's
data-parallel EP layouts, which run eager; a stochastic export captures
sampled rows too. Warmup captures every key in
the [capture runner](graph-capture.md#the-capture-runner)'s plan, replicas
padded to the widest's rows, so an exact key match replays and a shape outside
the plan runs eager. Capture also
holds device memory back from the KV pool budget
([KV budget](graph-capture.md#kv-budget-under-capture)).

### Spec overlap

On whenever overlap is, which is the default: context, verify and mixed verify
steps launch on the overlap chain behind the step in flight, captured or eager,
fed from it by the artifact's `overlap_feed` role. See [the pipeline artifact
boot](overlap-scheduling.md#the-pipeline-artifact-boot).

### Chunked prefill + spec

Coexist: every fused spec graph runs each prefill chunk, as MAX Serve's
unified graphs do. The fused graph also writes the drafter's own context,
which no other forward can. The scheduler and executor share a startup
capability snapshot of the artifact's sampling and acceptance facts.

A spec-only load turns chunked prefill on unless `--no-enable-chunked-prefill`
is passed. Every prefill then runs through the fused graph, whose transient
grows with the tokens in a step. The boot runs the widest context step on its
stand-in cache, and the memory ledger claims what it
allocates ([GPU memory](gpu-memory.md#the-memory-ledger)), so chunking keeps
that claim at the prefill budget rather than at a whole prompt.

A spec boot serves each request up to `max_seq_len` less the speculative tail,
`2 * (K + 1)` plus the drafter's reach
([decode-time growth](kv-scheduling.md#decode-time-growth)): a verify step
writes that far past a row's committed length, and some fused graphs refuse a
step that reaches past `max_seq_len`. Ingress refuses a longer prompt and clamps
`max_new_tokens` to the rest, and `GetModelInfo` reports the reduced limit.

The scheduler stamps one step plan on each batch. Eligible decode batches,
and mixed batches under [mixed verify](#in-flight-batching--spec), verify
drafts; prefill, other mixed, widened, or breaker-suppressed batches use a
K=0 context step. Context steps carry each
row's current grammar mask at position 0 and return fresh drafts, so a
request can verify immediately after the breaker cooldown. A per-row
stochastic export also serves sampled rows through both routes.

A prefix hit preserves speculation: every spec forward writes the drafter's
context, so drafter pages enter the joint prefix cache with the target's.
Recompute prefills the remainder through context steps. Admission refuses image
requests on a spec graph that takes no image embeddings, sampled requests on a
greedy spec export, including an inherited nonzero temperature, and structured
output on a graph that takes no grammar bitmask. A `dspark` artifact refuses a
request that sets a penalty ([logit penalties](#logit-penalties)). Spec
execution failures remain fatal.

No spec graph takes a `min_p` input, so a spec boot can't apply it. Admission
refuses a sampled request that sets a nonzero `min_p`, and boot refuses a
nonzero `--min-p` default. A greedy request is admitted, because argmax keeps
the top token at any threshold. A plain boot's sampler applies `min_p` per
row. A pipeline-parallel boot refuses a sampled request that sets a nonzero
`min_p`, because its tail stage receives no `min_p`.

`logit_bias` needs no work: MAX Serve accepts the field and applies nothing,
and Mach ignores it too, so a refusal would add a divergence rather than
remove one.

`repetition_penalty` is transported. A plain sampler graph exported with MAX's
penalty inputs applies it from the request, or from the artifact's
`sampling_defaults`; one exported without the inputs warns once and serves the
request unpenalized, as above. A spec boot ignores the artifact default and
warns once at boot, and no spec graph applies a request's penalty: a `dspark`
artifact refuses it at admission, and every other serves it unpenalized with a
one-time warning.

`max_spec_decode_planned_step_count_total` counts each successfully constructed
batch's final plan once, with `plan` set to `verify`, `context`, or `plain`
(speculation off). It includes batches that later fail or roll back. The
existing eligibility and acceptance metrics describe why verification runs and
how many drafts it accepts.

### Grammar / structured output + spec

Supported on a spec graph that takes the grammar bitmask input (an export
with `--enable-structured-output`): the `k + 1`
verify positions are masked from a walk of each `Enforcing` row's live matcher
along its drafts, rolled back afterwards, and
acceptance masks the target logits with them before selecting a token, capture
on or off. Admission refuses structured output on a graph that takes no
bitmask ([constrained decoding](constrained-decoding.md)).

### In-flight batching + spec

`--enable-in-flight-batching` mixes prompt rows into a speculative boot's
decode batches. With `--no-overlap` and without mixed verify such a batch runs
a K=0 context step; mid-stream-admitted rows get placeholder drafts and stay
on the spec path. Under overlap scheduling a spec step mixes only as a mixed
verify step, so a boot without mixed verify refuses
`--enable-in-flight-batching`, on any replica count: drop the flag, or serve
mixed verify. Its prompts run as context steps, and the verify step launches
behind them
([overlap scheduling](overlap-scheduling.md#decode-behind-a-context-step)).

`--enable-in-flight-batching` automatically engages mixed verify wherever the
export allows it (see **Mixed verify** under [serving from a pipeline
artifact](#serving-from-a-pipeline-artifact)), so a mixed batch also verifies
its decode rows' drafts:

- Each prompt row carries `k` MAGIC drafts (token 42) and restores no saved
  draft distribution, so it commits one token on its final chunk, chosen by
  the target alone, and none before.
- A prompt row reserves `chunk + block + max(k, draft reach)` KV positions:
  `block` is a trained block's reach, and the draft reach is `K - 1` for a
  draft loop, `K + 1` for a block tied to K, and 0 for a drafter that writes
  no draft KV ([KV cache](kv-scheduling.md#decode-time-growth)).
- The acceptance metrics count decode rows only;
  `mixed_verify_batches` counts the steps.
- A grammar row keeps a mixed batch on a K=0 context step (`mixed_grammar`).
  An image row verifies under a fixed-width graph: staging moves its image
  scatter indices into the merged window, past the drafts of the rows ahead
  of it. A per-row graph picks each row's draft count on the device, so an
  image row keeps its batch on a context step there (`mixed_vision`).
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

Where the export does not record `verify_takes_prefill_rows`, boot warns and,
with `--no-overlap`, serves in-flight batching without verifying on prompt
steps; under overlap scheduling it serves without in-flight batching, and
refuses `--enable-in-flight-batching`. Over a recurrent
state pool, boot also needs the export to record `verify_commits_long_rows`:
its verify commits a prefill row's state at its last real token, and the
replay folds nothing for it (a row longer than `K + 1` tokens is a prefill
row).

`--num-speculative-tokens-mixed-batch <k>` sets the drafts a mixed step
verifies, in `1..=K`: a decode row verifies its first `k` stored drafts, and
every step still proposes `K`. Without mixed verify it only warns.

### Verify width below K

`--num-speculative-tokens-per-batch-size` narrows how many of a step's K
drafts the target verifies, by per-replica decode batch size. Every step still
drafts K. A block drafter (`DSpark`, `DFlash`) emits its whole trained block
whatever K is, so lowering K saves nothing there; verifying fewer than K is
what trims the target's work when acceptance runs well below the block. The
flag takes the same JSON as Python MAX Serve's
`num_speculative_tokens_per_batch_size`:

```sh
--num-speculative-tokens-per-batch-size \
  '[{"batch_start":1,"batch_end":8,"num_tokens":7},{"batch_start":9,"batch_end":256,"num_tokens":4}]'
```

- Ranges are inclusive and must start at batch size 1. Gaps and the tail past
  the last range carry the previous width forward.
- The engine caps a width above K to K and serves a width of 0, a step
  that verifies no drafts, which its export records among `verify_widths` when
  MAX's schedule skips the drafter.
- The width resolves from the decode batch's widest DP replica. A mixed step
  keeps `--num-speculative-tokens-mixed-batch`.
- The fused graph's draft input is dynamic, so no re-export is needed: the
  artifact still records K, and the step reads back K proposals for the next
  step.
- Captures key on the width.
  Boot plans each row count's partition runs at its scheduled width, so the
  capture count can differ from a K-wide boot. A static schedule gives each
  batch size one width, so the grid is not multiplied by the width count.
- Under overlap, the in-place feed trims the previous step's K proposals
  to this step's width, and the KV reserve covers the step in flight having
  committed `K + 1` ([overlap scheduling](overlap-scheduling.md)).

### Adaptive verify width

An export that records a width ladder in `speculative.adaptive_verify_widths`
turns adaptive verify width on: an eligible decode step picks how many of the
K drafts the target verifies — the width with the most expected committed
tokens per second, where the cost is the replay time the boot measured for
that width's captured graph. The ladder is strictly ascending, ends at K and
names at least two widths, each one the export captures (`verify_widths`);
every step still drafts K. A narrower width must beat the wider one's rate by
more than 2 percent to take the step; within that margin the wider width
wins. The margin is a fixed default, not a flag.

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
the stored scores. A step with a row that lost its score readback keeps
the widest width, warns once, and counts in
`max.spec_decode.unscored_choice_count`. A row whose drafts an in-flight
prefill still writes keeps the widest width too, but counts nowhere. A new,
stateless or grammar-corrected row ranks last instead.
Under overlap the stored scores are the previous generation's, so the
choice lags the graph's allocation by one step.

The export's `adaptive_verify_min_batch_size` sets the smallest decode batch,
as the widest DP replica's rows, that may verify below K; smaller batches
verify K. Absent, there is no floor: every batch may narrow.

Boot refuses:

- a ladder that is not strictly ascending to K, that names one width, or that
  names a width `verify_widths` does not capture;
- `adaptive_verify_min_batch_size` without a ladder, or set to 0;
- `--adaptive-speculative-cost-context-length` 0 or above the artifact's
  `max_length`.

A ladder with device graph capture off times no replay, so boot warns and
every step keeps the widest width.

Boot plans partition runs for each allowed verify width once the widest replica
reaches the floor's rows. Below that floor it plans
only K; on a per-row verify export that carries a ladder, a below-floor step
verifies K whenever some row holds a K-long stored prefix or has its drafts
still written by an in-flight prefill, and takes the context step otherwise.
Whole-batch verify derives dispatch at the selected width.
Per-row verify derives dispatch at K and keys the graph by the selected verify
budget. Widths that plan the same row count and capture length share one KV
claim. At each row count, boot visits K's claims first so a memory stop
preserves the cold-start width. It offers the widths on each shared claim widest
first.

With a ladder, boot replays each newly captured graph on real KV pages at
`--adaptive-speculative-cost-context-length` cached tokens per row (default
8192). It caps that length at the capture length and leaves room for the anchor,
K proposals, and the drafter's writes. The replay window is the device compute
alone: the end event is recorded right after the replay, and the outputs are
read back after it, so the next replay starts clean. If the length falls below
that width's run start, the pool refuses the claim, or the replay misses, that
attempt records no timing. Boot times every width at a row count at one length:
the longest length at or below the cost context length that every width covers
with a captured run, which serves its run start through its bound. A width with
no covering run at or below the cap is logged and left untimed. A row count
whose widths stepped down to different lengths after a refused claim is re-timed
at its shortest, and a width that cannot time there stays untimed. Boot warns
when a timed entry sits below the cost context length the engine's limits allow.
Boot keeps its median replay time per (width, rows). Without a list, boot skips
timing. Widths without a timed entry at their covering rows are skipped. If the
widths share no timed cache length, the step verifies K. The graph count grows
with the width count, but the capture memory does not: the graphs share the
capture pool, and the ledger claims one share whatever the width count. A step
runs the width the choice picked; a batch shape that was not captured at that
width replays nothing and runs eager. Boot logs each narrow width with no timed
replay and excludes it from cost comparisons. If no narrow width was timed,
every step verifies K, and so does a boot whose widest width has no timed entry:
a narrow width wins only by a comparison against K. That warning is by design,
not a fault: the sweep times nothing below the ladder's floor — every step
verifies K there — so a width the floor leaves untimed is expected to be named.
The `adaptive verify cost table` boot lines print the sweep's table. Measured on
DeepSeek-V4.1-Flash DEP4 on B200: 32 graphs with the flag off, 45 at `{3,5}`, 71
at `{2,3,4,5}`, and about 8 GiB capture peak per device in each case. The
`graph capture warmup complete` log's `graphs` counts graphs at every width, so
it grows with the width list.

While the ladder is configured, the executor also times served steps live: it
arms a pool of device events once per boot, and of the narrow-capable steps — a
captured decode verify step whose rows reach the adaptive floor — one in eight
is bracketed, so a step that cannot narrow, a boot without a ladder and the
seven steps between samples pay no event at all. The bracket's replay runs
between two of the pool's events — except a verify step launched behind a
context step on the shared chain, which runs untimed — and the elapsed is read
without blocking: on the overlap routes at a later step's retire, which reads
only a pair closed two or more launches back, so the step that retire synced
follows the pair's end event on the stream and no event call waits on the
device; on the synchronous routes after a later step's readback, which has
drained the stream. A pair that never gets a successor waits, unqueried, for a
later step. The boot window and both live brackets, synchronous and overlap,
time the captured replay alone between two timed device events: the input
staging, the draft feed and the readback fall outside, so the drift band
compares like with like. A bridge without timed events falls back to host wall
time; a bridge whose events answer no elapsed leaves the sample untimed. The
live sample measures device 0's stream. Replicas run the same padded shape and
meet at the model's collectives, so device 0's window tracks the step's; a DP
replica that runs a longer batch can still sit outside it. If the device refuses
a timed event at boot, the feed stays off with one warning, and the feed arms
only when boot timed some entry. Only replayed verify steps are timed, and only
when a ladder is configured; a sample from a step that ran eager is dropped, and
a verify step launched behind a context step on the shared chain runs untimed.
The scheduler folds each retired step's timing into a live cost overlay beside
the boot table: per (width, rows) cell it keeps a ring of the last 16 samples,
and a cell's effective cost is the ring's median once at least 8 samples have
landed and the median leaves the boot cost by more than 15 percent; otherwise
the boot cost stands. At one sample in eight narrow-capable steps the ring's
gate lands within a few dozen decode steps. A width with too few samples at a
rows cell takes the additive correction of the gated sibling width with the most
samples there, so a drifted rows cell moves its widths together and the
comparison stays like for like. The boot table itself never changes, and every
effective-cost change logs one debug line naming the cell, the boot cost, the
live estimate and the kind.

### Per-row verify

A `per_row_verify` export verifies, per row, a prefix of its K drafts that
the graph picks on the device from the draft scores: each data-parallel
replica spends a verify budget of `R * w` drafts — its live rows' best
prefixes by calibrated survival, `R` its rows holding proposals — where
`w` is the step's average verify width. Each score comes from the head
logits the drafter samples through — its own or, for a drafter with no
`lm_head` of its own, the target's. Export with
`max export --per-row-verify`; the flag needs the scores (they choose each
row's prefix). The artifact's `speculative` section records `per_row_verify`.

MiMo-V2.6-Flash's DFlash drafter scores that way: through the target's
`lm_head` over its own normed hidden states, having no head of its own. It
serves only from its `max export` pipeline artifact
([MiMo-V2.6-Flash](models/mimo-v2.6-flash.md#dflash)).

Nemotron-3.5-Lightning's DSpark drafter serves per-row verify from its
`max export` artifact
([Nemotron-3.5-Lightning](models/nemotron-3.5-lightning.md#dspark)), with
the head-free score off its own bigram-biased logits.

The Gemma 4 31B MTP assistant also scores head-free: its `max
export` artifact route reads the scores from the drafter's own head logits,
with no sidecar score-source record, because a pipeline artifact carries no
`draft_score_source` field
([Gemma 4 31B](models/gemma-4-31b.md#per-row-verify)).

Hy4-FP8's DFly2 drafter scores head-free off the target's head logits over its
corrected block states, the drafter carrying no `lm_head` of its own, and
serves per-row verify from its `max export` artifact
([Hy4-FP8](models/hy4.md#per-row-verify)).

DeepSeek-V4.1-Flash's DFly2 drafter scores head-free too, off the target's
own head logits for each drafted slot; its per-row export needs a
`decoder_replay: false` overlay
([DeepSeek-V4.1-Flash](models/deepseek-v4.1-flash.md#dfly2-drafter)).

GLM-5.3-Flash's DFly2 drafter serves per-row verify from its `max export`
artifact too, scoring head-free through the target's `lm_head` over the
drafter's normed hidden states
([GLM-5.3-Flash](models/glm-5.3-flash.md#dfly2-drafter)).

Per row shares the step's verify budget of `R * w` drafts per replica;
it does not add a budget of its own. A row with fewer than K stored
drafts has no proposal to verify, keeps no verify slot, and holds no
budget share. A per-row decode step keeps the controller's width while
any row holds a K-long stored prefix or has its drafts still written by
an in-flight prefill, and takes the context step when none does; the
rule covers the adaptive ladder's choice and the
per-batch-size schedule's width alike, a width the adaptive floor
raises included, and a step re-reads it once a row leaves the batch.
A boot started with `--enable-in-flight-batching` serves mixed steps
beside per-row rows and verifies each at the export's `mixed_verify_width`.
When the controller (the ladder, the per-batch-size schedule) narrows the
step below K, per row moves verify slots from lower-survival rows to
higher-survival rows.
The graph treats any row of all MAGIC token IDs as draftless. If the
drafter proposes that exact sequence, the scheduler counts it as a stored
prefix and the graph spends less than the scheduler estimated.

The graph packs each row's picked prefix into one verify of `B * w`
drafts, so a narrow budget cuts the target forward, not only which
drafts count ([GLM-5.3](models/glm-5.3.md#per-row-verify)), and the
packed count keeps that extent exactly, the unspent tail as filler.

Boot checks the key against the spec graph fail-closed:

- `per_row_verify` on a graph that takes no `draft_scores` input is refused,
  and so is a graph that takes one without the key.
- A `draft_scores` input whose static width is not K is refused.
- `per_row_verify` on a graph that names no `next_draft_scores` or
  `verify_lengths` output is refused: no step could read the confidence a
  per-row verify returns.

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

With an adaptive ladder, the width choice reads the calibrated scores — the
expected accepted drafts at width `w` is the sum of the top `R * w` survival
values of each replica's live rows' stored scores, instead of the
measured-acceptance average. Under overlap the stored scores are the
previous generation's, so the choice lags the graph's allocation by one step.
Per-row verify acts at any width below K, from the ladder or from
`--num-speculative-tokens-per-batch-size`. A boot started with
`--enable-in-flight-batching` takes it as the mixed width, capped at K.
The ladder's floor still applies. Captures key on the rows and the width `w`, so
a step replays only a graph captured at its own width.

Under overlap, a per-row artifact's feed also scatters the previous step's
scores beside the drafts, so boot refuses a per-row export whose `overlap_feed`
takes the plain feed's input count, naming the role and the count it needs. Boot
also refuses a sidecar whose `per_row_verify` disagrees with whether the
`spec_decoder` graph takes draft scores. Without the `per_row_verify` key there
is no calibrator, and a ladder reads measured acceptance.

### Tensor parallelism + spec

Spec decoding runs at whatever device count its artifact was exported for.
Under TP, spec overlap feeds every device's cache lengths: the host stops
bumping them once overlap is active, so a feed that reached device 0 alone
would leave the other shards short. Boot checks the artifact feed's
destinations against the decoder's cache-length inputs on every device
([graph capture](graph-capture.md#spec-decode-the-same-shape-fed-in-place)).

Captured and eager greedy output need not match bit for bit. On random-token
prompts, whose logits are near-tied, they can diverge on a few rows at any
shape, TP1 included; on 64 real chat prompts they match exactly for Gemma 4
31B at TP1.

### DFlash2 block drafting

A block-diffusion drafter proposes a whole block of `K + 1` tokens in one
draft forward rather than `K` autoregressive steps, from hidden states tapped
at target layers. Qwen3.8-27B's (`z-lab/Qwen3.8-27B-DFlash2`, MAX's
`dflash2_qwen3_5`, TP1 only) and Beam 1.0's (TP4/EP4) serve from their
`max export` artifacts ([Qwen3.8-27B](models/qwen3.8-27b.md#export),
[Beam](models/beam.md#dflash2)), where a mixed step verifies under
`--enable-in-flight-batching`. Qwen3.8-27B's decode verify steps also
capture, and under overlap they launch behind the step in flight through the
artifact's `overlap_feed`. Its recurrent rollback replays through the verify
ring over a fixed `K + 1` rows per request, so a step's shape does not depend on
what it accepts.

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
exist in the pipeline config, but an artifact always records the full block.
The engine binds its spec graph by its input and output trees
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

Laguna S-2.1's and MiMo-V2.6-Flash's DFlash drafters serve from their
`max export` artifacts ([Laguna](models/laguna.md#speculative-decoding),
[MiMo-V2.6-Flash](models/mimo-v2.6-flash.md#dflash), [serving from a pipeline
artifact](#serving-from-a-pipeline-artifact)).

### Recurrent state pool + spec

Verifying K tokens advances every gated-DeltaNet layer's recurrent and conv
state, and a rejected token cannot be undone by moving a KV length pointer, so
the fused spec graph carries the state-pool inputs and rewinds the state to the
accepted length. A newly admitted request's live recurrent pages are zeroed by
`Zero` ops the step carries ahead of the spec forward.

GLM-5.3-Flash's fused MTP graph rolls its KDA state back inside the graph
too, and `engine-executor` takes the cache layout and the graph's inputs from
the artifact; see [GLM-5.3-Flash](models/glm-5.3-flash.md).

Nemotron-H's `DSpark` graph rolls back by **replay** instead. Its verify
reads the live conv and SSM pools without advancing them and keeps each Mamba
layer's replay inputs for the last K+1 rows; the graph then replays only the
accepted rows into the live pools. It binds no ring and no shadow leaf. It
serves from a `max export` artifact, which records the rollback itself.

The verify ring is a scratch leaf of the KV pool (`linear_attn/ring` in an
artifact): one page per seated request, allocated at
admission and addressed by its own `[num_layers, batch]` row table built from
the request's scratch page id. The ring's `ring_len` follows the verify window,
rounded up to a length the ring kernels are compiled for: 2, 4, 8 or 16 for
gated-delta, 2, 4 or 8 for KDA. Boot derives the pool view from the artifact's
exported KV layout and separately checks the decoder's input tree against the
compiled graph.

## Sampling support matrix

Speculative decoding serves sampled rows through a stochastic-acceptance
export. The following table lists the current behavior:

| Sampling mode              | Capture | Spec behavior                                                                                                                                                                           |
|----------------------------|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Greedy: `temperature == 0` | Either  | Eligible; grammar rows included on a graph that takes the grammar bitmask (under capture the bitmask is a replay-refreshed input); admission refuses structured output on other graphs. |
| Sampled: `temperature > 0` | Either  | Eligible on a stochastic-acceptance export (each row samples from its own seed, with its own top-k and top-p at every verify position); refused at admission on a greedy export.        |

With speculation off, per-request sampling supports mixed row values for
temperature, top-k, top-p, and seed.

## Flags

Speculation is on when the pipeline artifact was exported with a speculative
config; `engine-cli` has no flag to turn it on or off. The export fixes the
method and K (`max export --speculative-method ... --num-speculative-tokens`).
The flags below tune a speculative artifact at serve time.

| Flag                                                                          | Default | Notes                                                                                                                                               |
|-------------------------------------------------------------------------------|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| `--spec-model-path`                                                           | —       | Draft model weights, when the target checkpoint does not ship the draft head.                                                                       |
| `--num-speculative-tokens-per-batch-size`                                     | —       | Verify widths by per-replica decode batch size, as JSON ranges; unset verifies all K. See [Verify width below K](#verify-width-below-k).            |
| `--enable-in-flight-batching` / `--num-speculative-tokens-mixed-batch`        | off / K | Mix prefill + decode batches (automatically verifying drafts where supported), at this width.                                                       |
| `--adaptive-speculative-cost-context-length`                                  | `8192`  | Cache length every row holds when boot times each width's replay for [adaptive verify width](#adaptive-verify-width).                               |
| `--synthetic-acceptance-length`                                               | —       | Benchmarking only. Acknowledges an artifact exported with a synthetic verdict; see [Synthetic acceptance](#synthetic-acceptance-benchmarking-only). |

## Synthetic acceptance (benchmarking only)

InferenceX's AgentX throughput runs fix every engine's draft acceptance at a
per-model golden acceptance length (AL). vLLM calls it
`synthetic_acceptance_length` and SGLang calls it `SGLANG_SIMULATE_ACC_LEN`.
Mach follows the same rule with a synthetic verdict compiled into the fused
spec graph:

- Export with `max export --synthetic-acceptance-rate <r>`, where
  `AL = 1 + r * K`, and set the speculative config's
  `synthetic_acceptance_schedule` to `minimum_variance` for vLLM's schedule.
  The verdict ignores the logits. With `d = AL - 1`, the first `floor(d)` drafts
  always accept and the next accepts with probability `d - floor(d)`. `AL`
  counts the bonus token and lies in `[1, K + 1]`.
- Accepted drafts commit unverified, so output text is not a faithful
  decode. The verdict also ignores the grammar bitmask.
- Each accept draw is keyed by its row's seed and draft position, so the verdict
  works under data parallelism, where each replica judges its own rows, as the
  real verdict does. A row gets the same verdict in its replica as in the
  whole batch only with per-row seeds, which the replica path passes. With a
  shared seed, each draw is keyed by the row's index within its slice instead.
- The artifact's `engine_config.speculative.synthetic_acceptance_length`
  records `AL`. The engine refuses the artifact unless
  `--synthetic-acceptance-length` passes the same value. It also
  refuses the flag on a non-speculative artifact or outside `[1, K + 1]`,
  and logs a `BENCHMARKING ONLY` warning at boot.
- The verdict runs in the graph, not on the host. The fused graph drafts the
  next block from the accepted position, and overlap feeds the accepted
  counts to the next step on the device. A host-side override would
  desynchronize the drafts, cache lengths and Engram history.
- Confirm the run with `max_spec_decode_avg_acceptance_length`. It counts
  accepted drafts without the bonus token, so it reads `AL - 1`. The
  per-position acceptance rates read 100% up to `floor(d)` and
  `100 * (d - floor(d))` at the next position.
- The export refuses the rate for a model that needs grammar bitmask
  constraints. A pipeline-parallel replica
  takes no `--synthetic-acceptance-length`, so it refuses an artifact that
  records a verdict.
- Every step must verify all K drafts while the verdict is on, because a
  narrower step accepts fewer than `AL`. The export refuses a synthetic
  verdict beside an adaptive `--num-speculative-tokens` width list, and the
  engine refuses an artifact that records both. The engine also refuses the
  flag with a `--num-speculative-tokens-per-batch-size` or mixed width below
  K.

## Diagnostic environment variables

These are presence-checked unless noted: setting one to `0` still enables it.
`MACH_SPEC_PROVENANCE` requires the literal value `1`.

| Env var                  | Read by            | Effect                                                                                                                                                                                                            |
|--------------------------|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_SPEC_PROVENANCE=1` | `engine-spec-step` | One `SPECPROV` line per row per step on stderr (`k`, `num_accepted`, verified drafts, committed tokens, bonus vs residual path) for the spec distribution gate. Incompatible with the harness's `--repeat-check`. |

## Recipes

One artifact serves every traffic mix. An export with stochastic acceptance
and `--enable-structured-output` speculates on greedy rows, on
grammar-`Enforcing` rows and on sampled rows, from captured graphs when
capture is on (the default).

### Gemma 4 31B: overlap, MTP and capture

Gemma 4 speculates from its `max export` artifact, as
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
grammar sampler and the overlap feed:

```bash
./bazelw run //max/python/max/_entrypoints:pipelines -- export \
  --model-path ~/models/gemma-4-31B-it --prefer-module-v3 --devices gpu:0 \
  --draft-model-path ~/models/gemma-4-31B-it-assistant \
  --speculative-method mtp --num-speculative-tokens 3 \
  --max-batch-size 16 --max-length 4096 --kv-cache-page-size 128 \
  --enable-structured-output --output ~/mefs/gemma-4-31B-it-mtp-bs16-4096.m
```

For [per-row verify](#per-row-verify) with adaptive widths on the ModuleV3
artifact route, export with `--per-row-verify --num-speculative-tokens 1,2,3`
in place of `--num-speculative-tokens 3`; the graph scores each draft position
head-free from the assistant's own head logits. The graph-API pipeline-stage
route ([pipeline parallelism](pipeline-parallelism.md)) keeps a fixed width:
its MTP proposer declares no `reads_verify_lengths`, so the sequential driver
refuses a per-row export when it builds. See
[Gemma 4 31B](models/gemma-4-31b.md#per-row-verify).

Run it. Warmup captures every decode shape in the plan, and a boot whose capture
leaves a device short of its eager room fails
([the capture runner](graph-capture.md#the-capture-runner)). Each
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
  --device-graph-capture --address 0.0.0.0:50051
```

The artifact's `speculative` config turns speculative decoding on at the `K`
it was exported with; an export without the assistant serves the same model
with it off.

Capture is on by default; naming `--device-graph-capture` makes a config that
cannot capture fail at startup instead of booting eager. A request that wants
sampling sends its own `temperature`; otherwise the artifact's
`sampling_defaults` apply.

The artifact holds the overlap feed as a graph role. To run this recipe without
capture, pass `--no-device-graph-capture`. Without capture, the pool leaves room
for what the eager warmups measure
([GPU memory](gpu-memory.md#the-memory-ledger)). Across devices an eager spec
step still must not spill, because a spill there can hang a collective
([GPU memory](gpu-memory.md#an-eager-spec-step-across-devices-must-not-spill)).

Be clear on what overlap buys here. With the in-place spec feed, a spec decode
batch feeds the captured graph in place from the previous step's device outputs
and replays it, so overlap and capture do compose — including at TP2, where the
feed reaches every shard's `cache_lengths` replica. Measured on gemma4-31B-NVFP4
TP2 the combination is a wash on throughput and a TTFT/TPOT trade by
concurrency; the per-concurrency table and the ceiling argument behind it live
in
[graph capture](graph-capture.md#measured-what-the-combination-buys-on-the-spec-path).
Take it for overlap's admission behaviour on a captured spec path, not as a
second TPOT lever stacked on capture. The mechanics of the in-place feed are in
[the same page](graph-capture.md#spec-decode-the-same-shape-fed-in-place).

### Headroom and engagement

Qwen3.8-27B serves MTP, DFlash2 and DSpine from its `max export` artifact; see
[Qwen3.8-27B](models/qwen3.8-27b.md#export) for its export and serve commands.

After warmup each device must still hold the eager room the memory ledger
keeps free, or the boot fails
([the capture runner](graph-capture.md#the-capture-runner)). The
`graph capture warmup complete` log line reports how many graphs warmup
captured. A boot with capture off captures nothing and still speculates, so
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
utilization, so fewer pages remain. Concurrency is still bounded by the export's
`max_batch_size` and the scheduler admits against what the pool can hold, so
this is safe, but it bounds how much cache a replica keeps. Behind an
orchestrator, size its prefix-cache routing to the smaller pool
([orchestrator serving](orchestrator-serving.md#optional-speculative-decoding)).

Confirm speculation engaged instead of falling back.
`max_spec_decode_eligibility_count_total` on the metrics port breaks
batches down by `reason`; `eligible` should dominate decode, with `not_decode`
covering prefill.

Benchmark + command detail:
[`../crates/engine-benchmark/README.md`](../crates/engine-benchmark/README.md).
Comparing against MAX's model worker:
[`../internal/tools/offline-benchmark/README.md`](../internal/tools/offline-benchmark/README.md).
Spec diagnostics: [diagnostics.md](diagnostics.md).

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
