# Constrained decoding

Constrained decoding forces a model's output into a fixed shape: valid JSON for
a schema, or a well-formed tool call, instead of free-form text. This page
explains how mach does that: how a request describes the constraint, how the
engine turns it into a per-token filter, and how that filter coexists with
reasoning and speculative decoding.

For the row and step terms this page uses, see [batching](batching.md).

## Mental model

A language model generates one token at a time. At each step it produces a score
(a logit) for every token in its roughly 262,000-token vocabulary, and a sampler
turns those scores into the next token. Greedy sampling just takes the
highest-scoring one. Left alone, any token can come next.

Constrained decoding adds one step in between. A grammar (a description of every
legal output string) is asked, at each position: given what has been generated
so far, which tokens could legally come next? The answer is a mask, a yes/no
flag for every token in the vocabulary. The engine sets the score of every "no"
token to negative infinity, so the sampler can only pick a legal one.

Everything else on this page is built on that one mechanism. Structured output
is a mask driven by a JSON schema. Tool calling is a mask driven by a tool-call
grammar. Reasoning is what happens when the mask is switched off for a while so
the model can think first.

Here is the whole idea in one example. Suppose the request asks for JSON
matching this schema:

```json
{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
```

The only valid outputs are strings like `{"city":"Paris"}`. Walking the grammar
token by token, the legal set is small at every step:

```text
generated so far      legal next tokens
(nothing)             {                     open the object — nothing else is legal
{                     "city"                the only property name
{"city"               :
{"city":              "                     a string value must open with a quote
{"city":"             any text token        inside the string
{"city":"Paris        any text token, or "  keep typing, or close the string
{"city":"Paris"       }                     close the object
{"city":"Paris"}      <EOS>                 done
```

At the first step the model may "want" to write `Let me think...`, but `Let`,
`me`, and every other non-`{` token were masked to negative infinity, so it
emits `{`. The model still chooses; it just chooses among the tokens the grammar
allows.

## Two halves: orchestrator and engine

So far this page has said "the engine" as if one component did everything. In
fact two services split the work, and the boundary between them is a gRPC call.

The Mammoth orchestrator is the front door. It speaks the OpenAI HTTP API, and
it decides *what the constraint is*. When a request arrives with a
`response_format` or a `tools` block, the host folds it against the model's spec
document into a single grammar frame — what to enforce and when, in one value —
and sends that to the engine inside one `Generate` call. It also does the
tokenization and, on the way back, turns the raw tokens into an OpenAI response.

mach (this repo) is the engine. It decides *how to enforce the constraint while
sampling*. That is four jobs: compile the grammar, compute the per-step mask,
run the gate that decides when the mask is live, and apply the mask at the
sampler. It also re-validates every committed token against the matcher. mach
never parses JSON schemas or OpenAI requests; it only receives a grammar and
enforces it.

```mermaid
flowchart LR
  O["Orchestrator: response_format / tools"] -->|"StructuredOutput (one grammar frame)"| Sub["Engine::submit"]
  Sub --> GC["compile + cache the grammar"]
  GC --> Sched["Scheduler: gate (when to enforce) + per-step mask"]
  Sched --> Samp["Sampler: force disallowed tokens to -inf"]
  Samp --> Tok["legal token ids"]
  Tok --> O
```

The rest of this page follows that path from left to right, then covers how the
mechanism interacts with reasoning and speculative decoding, and where it can
still go wrong.

The two callers have their own pages: [tool calling](tool-calling.md) and
[reasoning](reasoning.md). For the end-to-end build and run of an engine plus
orchestrator, see [orchestrator serving](orchestrator-serving.md).

## The wire contract

The engine learns everything about a constraint from one protobuf message,
`StructuredOutput`, attached to the `Generate` request. It has one field:

```protobuf
message StructuredOutput {
  string grammar = 1;  // a FormatSpec wire frame
  reserved 2;          // was Enforcement; the frame carries the gate now
}
```

The `grammar` field carries a FormatSpec wire frame: a JSON document holding a
schema version, a StructuralTag the engine forwards to its grammar compiler
verbatim, and a gate. A JSON schema and a tool-call grammar are both tags; the
engine does not care which, and reads no further into either than the version
and the token ids it must treat as atomic.

The gate answers a separate question: *when* should the mask turn on? For plain
structured output the answer is "immediately" and the gate is empty. But a
thinking model needs to reason in free text first, so the gate can name a
delimiter token to wait for.

Separate from that message, before it sends any constrained request the
orchestrator asks the engine one question over a second RPC, `GetModelInfo`,
which returns the model id, a `vocab_fingerprint`, and a `supports_grammar`
boolean. This is a safety check covered in [failing loudly](#failing-loudly),
not part of the normal path.

The full definition lives in
`max/mach/crates/engine-proto/proto/modular/mach/v1/inference.proto`.

## Compiling the grammar

A grammar has to be compiled into an efficient token-level matcher before it can
answer "which tokens are legal next" thousands of times per request. (xgrammar
builds this matcher, through FormatSpec; a grammar like JSON is nested, so the
matcher is context-free, not a flat finite-state machine.) The engine does this
once per distinct grammar and caches the result (`grammar_cache.rs` in
`max/mach/crates/engine-sched`, over `formatspec_engine::GrammarRuntime`).

Compilation is kept off the critical path. It runs on a worker thread, and a
request that needs a grammar waits (parks) until its grammar is ready rather
than stalling the scheduler; unconstrained requests are never held up behind a
compile. The cache is a bounded LRU (least-recently-used), plus a short-lived
memory of failures so a bad grammar that fails to compile is not retried on
every step. The worker compiles through a handle that borrows nothing from the
cache, so a compile never holds the lock the scheduler needs.

The LRU holds at most 128 grammars and, by default, 8 GiB of compiled grammar
(`--grammar-cache-max-bytes`; `0` bounds by count only). Both limits matter: a
compiled grammar keeps a token list per parser state, so an 80-tool schema
compiles to 2-3 GB, and 128 of them outgrow a decode pod. The size is xgrammar's
own estimate of the compiled grammar, which tracks its heap growth to within a
few percent. A grammar larger than the whole budget is not cached: its request
still runs, and a repeat compiles again. Every queued request waiting on that
compile forks the completed session before policy selection, so one compile
serves them all. At most four such sessions are parked. Each tick frees any
session that no queued request or waiting import still wants (all its waiters
claimed it, or they timed out, were cancelled, or were rejected while the
compile ran), and a fifth compile displaces the oldest. A session therefore can
stay parked for as long as requests for its grammar keep arriving. These
sessions and the matchers requests hold are outside the template byte budget.
The `max.grammar.cache_size` and `max.grammar.cache_entries` gauges report
cached templates and parked sessions, and `max.grammar.compile_queue` the
compile backlog. `max.grammar.cache_eviction_count` counts evictions by `reason`
(`entries` or `bytes`), and `max.grammar.cache_recompile_count` counts compiles
of a grammar the cache had held and evicted, which is what a thrashing cache
costs (see
[Instrumentation](metrics-reference.md#maxgrammar-formatspec-grammar-enforcement)).
A matcher a request holds is in neither gauge: a claimed session, or a fork of a
template the LRU has since evicted, stays resident until the request ends.

The park is bounded. Only four compiles run at once, so one that never resolves
would hold its slot and every request parked on it for the life of the process,
taking structured output down engine-wide. A request that waits longer than
`grammar_park_timeout_secs` (default 30, `0` disables) fails with
`StreamError::GrammarCompileTimeout` (`RESOURCE_EXHAUSTED`). A worker that
panics or fails to spawn releases its slot on the way out, so the bound covers
only a compile that genuinely never returns.

A stack overflow is not a panic: it kills the engine. xgrammar's schema
converter recurses once per nesting level and follows `$ref` with no bound of
its own, so FormatSpec measures each embedded `json_schema` with every `$ref`
expanded once and refuses one past `MAX_SCHEMA_DEPTH` (1,024 levels) as an
invalid grammar before xgrammar sees it. A few dozen chained definitions are
enough to pass that, while the tag as written stays under the 128-level reparse
limit. A compile worker runs on a 16 MiB stack, as the engine loop does: within
the bound the converter needs under 1 MiB. Before, a worker asked for Rust's
2 MiB default, and glibc sometimes served it an 8 MiB stack recycled from an
exited xgrammar pool thread, so its limit was 2 or 8 MiB depending on thread
history. A 2 MiB stack overflows at about 2,600 levels; the decoders that
crashed in production were on recycled 8 MiB stacks.

The check bounds every order the converter could expand in, so it does not
depend on key order. Its graph has at most two nodes and eight edges per JSON
value in the schema, which a test holds it to across every adversarial shape
found so far, so it is linear in the schema. It models the three ways
xgrammar's converter descends:

- A `$ref` it expands lazily. It records the URI as written before expanding
  it and never forgets it, so no URI repeats on its stack. An XML style can
  expand one URI three times: once at the root object, once below it, and once
  more in the JSON leaf converter it hands a nested object to.
- A bare `allOf` member `$ref`, which `MergeAllOf` copies in by value and
  records nowhere. That copy is its expansion, so it is not charged again as a
  `$ref`: pydantic v1 writes every described model-typed field this way. Where
  the merge fails without `reject_unsupported`, xgrammar parses the member and
  expands its `$ref` instead, and the check charges that path too.
- The keywords beside `anyOf` or `oneOf`, which are copied into every branch.
  The check routes every branch through one node per fold, so a wide fold
  costs its branches plus its keywords, not their product, and is charged one
  extra level. It follows the converter's dispatch: `anyOf` goes first and
  copies a sibling `oneOf` into each branch, where that `oneOf` copies the
  branch but not the `anyOf`, so the two never copy each other without end.

The `$defs` keyword and instance data (`const`, `enum`, `default`,
`examples`) are never parsed as schema, so a copy that reaches back only
through them is not a cycle. What a value is comes from its position, from one
table that mirrors xgrammar's `ClassifyKeyword`: a property named `const` or
`$defs` is still a schema, and a test renames every adversarial family's
properties after each keyword to hold the check to that.

Outside a cycle of references the bound is exact, but for the level each fold
adds. Inside a strongly connected set of nodes, it is the longest descent in
the set, plus, for every URI in the set, its expansions times one level and the
longest descent from its target, and it is charged wherever the set is entered.
That can overstate a large set of mutually recursive definitions, which is
refused once the sum passes the bound. A cycle of `allOf` copies, such as
pydantic v1's self-referring field with a description (`"allOf": [{"$ref":
"#/definitions/Node"}]`), is refused outright with a message to use a plain
`$ref`: the converter copies it in until any stack runs out. Folds never recur
that way, because each consumes its union, so a cycle the check's shared fold
nodes close is only charged its length: each node once, and one branch of each
union, since one stack parses one branch of it.

The 16 MiB stack is margin for frame size, not for an understated depth: an
understatement can be unbounded, as a chain of definitions entered through
pointers into their middles showed, past 16 MiB at 160 definitions. A test
compiles every schema the check admits from the adversarial families (`$ref`
cycles, spellings, pointers into definitions, `allOf` copies, folds, XML
styles, malformed escapes) on a 2 MiB stack, where the bound fits with room to
spare.

The Rust orchestrator runs the same check (`check_schema_depths`) on the frame
it folds, after the 4 MiB wire cap, before routing. A request with tools
re-plans once with their arguments opened, reported as `opened` with cause
`schema_too_deep`. One with nothing to open, or whose re-plan would open a
strict or named tool, is answered with a 400 naming the depth, against the
field whose frame is too deep. Either way no engine, and no prefill leg, spends
work on a grammar every engine would refuse.

JSON has one more limit, and the grammar node sets it, not the engine. Every
tool-argument `json_schema` node sets `max_whitespace_cnt: 1`. Where the grammar
accepts insignificant whitespace, each run is at most one character.

The `json` and `key_value` styles also set `any_whitespace: false`. Their
separators are exactly the `separators` that the spec document's
`json_whitespace` selects. Gemma 4 uses `compact`. The grammar accepts only the
JSON that the chat template writes.

The XML styles accept whitespace, up to the limit. Without it, the backend
refuses the empty branch of a brace-less empty object.

A `response_format` answer accepts insignificant whitespace, up to 16 characters
per run. MAX Serve's structured-output backend uses the same limit.

The limit also applies to free-form values. xgrammar uses one shared rule each
for an untyped object, array and value (`{"type":"object"}`, `{"type":"array"}`,
`{}`). These schemas use the shared rules:

- A tool with no `parameters`.
- An envelope under a `default_strict_false` policy.
- A property typed as a free-form object.

The shared rules use the node's separators and whitespace limit. A free-form
value accepts the same separators and whitespace as a typed value.

The limit stops a whitespace loop. If the grammar accepts optional whitespace
at every step, a model that keeps scoring whitespace highest writes newlines
without end. It does not close the object until it reaches the length limit.
With the limit, the grammar requires the next token after the whitespace run.
The schema check does not change.

## Masking each step

Once a request is active, each decode step asks the grammar for that request's
current legal-token set and stores it as the row's `token_mask`
(`compute_mask_for` in `scheduler.rs`). Two facts are worth calling out.

The mask is only computed for rows the gate has switched on. That gate,
explained under [Reasoning and the gate](#reasoning-and-the-gate), holds each
row in one of two states: `Enforcing` (masked) or `Suspended` (still reasoning,
no mask). A `Suspended` row is skipped here, and its mask stays empty, which
means "no constraint, any token is fine."

A mask is valid for exactly one token. After the model picks a token, the
grammar advances and the legal set changes. So an enforcing row is limited to
one token per forward pass. The same rule keeps it off the speculative path,
covered
[below](#speculative-decoding). This one-token rule is the per-row detail that
the [batching](batching.md) page builds its (row, step) grid on.

If the grammar reports that *no* token is legal, the request is in a dead
state, and what happens next turns on whether the matcher is *accepting*
there. From an accepting state there is nothing left to generate: the
constrained output is complete, so the request finishes normally with
`FINISH_REASON_STOP`. Under `ignore_eos` the engine instead releases the
grammar and the request generates freely to `max_new_tokens`, so benchmark
lengths hold; MAX Serve gets the same length by forcing EOS once its matcher
completes. From a
non-accepting one the output is truncated mid-grammar — a bug in the grammar,
or an impossible position — and rather than emit something illegal, the engine
fails that request loudly.

Root completion also counts when EOS is a structural grammar edge: consuming
it can complete the document without terminating the matcher. Successful
`ignore_eos` commits need no extra mask fill. The normal mask pass releases a
completed grammar with no legal tokens before the next sample. A completed root
that still allows EOS or another continuation remains enforced.

### Two token classes the mask has to be told about

A token the grammar has never heard of is not masked, and an unmasked token is
legal at every position. Two classes of them exist, and each has to be declared
or the constraint leaks:

- **Every end token, not just the first** (`grammar_eos_tokens`). Gemma 4
  declares three; handing the backend one leaves the other two outside the
  grammar's alphabet, so the turn can end mid-document and the client gets a
  truncated answer with `finish_reason: stop` and no rejection logged.
- **Every special token** (`VocabInfo::specials`, passed through the shim). A
  special token's surface is spellable text — Gemma 4 closes a tool-call string
  with `<|"|>`, every character of which is legal string content — so leaving it
  in the content alphabet lets the matcher read a delimiter as five more
  characters while the decoder ends the value there. Declaring them keeps them
  out of content matching and still emittable where the grammar names them with
  `Token()`, which is what makes a string `minLength` bind on the delimited
  path.

## Applying the mask at the sampler

The mask is enforced at the very last moment, in the sampler, and mach has two
samplers that both honor it.

The CPU sampler (`argmax_rows_masked` in
`max/mach/crates/engine-rt/src/logit_argmax.rs`) never reads a masked-out token,
so a disallowed one can never win. It scans a mask word at a time rather than
testing a bit per logit, which lets an all-zero word skip its 32 logits unread.
The scan is written once over the `Logit` trait, so `f32` and bf16 rows judge a
mask, and a `NaN` among the tokens it allows, identically.

The GPU sampler enforces the mask on the device. mach loads its model and
sampler as compiled artifacts called MEFs (Modular Executable Format; see the
[gen-mef README](../tools/gen-mef/README.md)), and to enforce a mask the sampler
MEF needs the mask as an extra input, which only exists if it was compiled for
it. A grammar GPU sampler takes the mask as a packed bitmask (an `int32` array
with one bit per token, 32 tokens per word) and applies it inside a fused kernel
before sampling. A plain GPU sampler has no such input and simply cannot enforce
a mask. The bitmask is refreshed for every step before the sampler runs, on both
the synchronous path and the overlap chain, so an overlapped step never samples
against a stale mask.

The bitmask's unconstrained baseline is not all-ones: it admits exactly the
model's *sampleable* id range (`ModelParams::sampleable_vocab`), denying
`lm_head` padding rows past the tokenizer's ids — some checkpoints
(Qwen3.8-27B, Qwen3-30B-A3B) ship live values there, not `-inf`. A live
grammar row is intersected with that baseline, so a grammar mask cannot
resurrect a padding id and the bound cannot loosen a grammar. The same
baseline seeds the fused spec graph's bitmask. For a model with no padding
rows the baseline is all-ones, bit-identical to the old seed. A plain GPU
sampler cannot express this bound either (same missing input); the scheduler's
streamable-id check then fails a padding-id token loudly instead of streaming
it (see [troubleshooting](troubleshooting.md)).

Because of that, whether an engine can enforce grammars depends on which sampler
it loaded. A grammar GPU sampler MEF carries one extra input (the mask), so it
has 10 inputs where a plain sampler has 9; the engine uses that to decide
whether a GPU sampler can enforce. The host argmax sampler always applies the
mask, so it reports `true` without any counting. Overall grammar support also
requires a grammar backend built over the model's vocabulary, which the engine
reads off the scheduler that built it (`Scheduler::grammar_backend_loaded`)
rather than resolving the model a second time, and reports through
`GetModelInfo` as `supports_grammar`.

| Sampler     | How it is built                   | Enforces masks?        | `supports_grammar` |
|-------------|-----------------------------------|------------------------|--------------------|
| Host argmax | `--no-sampler` (no sampler MEF)   | Yes, host-side         | `true`             |
| GPU plain   | `--no-sampler-grammar` (9 inputs) | No                     | `false`            |
| GPU grammar | default (10 inputs)               | Yes, on-device bitmask | `true`             |

The boot log says which one loaded, for example `sampler: host argmax` or `GPU
sampler MEF loaded input_count=10 bitmask_capable=true`. If you want structured
output, you need the CPU sampler or the grammar GPU sampler; a plain GPU sampler
will be refused. The full build matrix is in the
[gen-mef README](../tools/gen-mef/README.md#sampler-variants).

## Reasoning and the gate

A grammar has no room for prose. No English sentence is a legal string of a JSON
grammar, and there is nowhere inside `{"city":"Paris"}` where a paragraph of
reasoning could sit. So if the mask were on from the first token, a thinking
model could never write a word of thought: step one would allow only `{`.

The gate solves this. It is a per-row switch with two positions:

- `Suspended`: the mask is off, every token passes through, the model reasons
  freely.
- `Enforcing`: the mask is on, every token is checked against the grammar.

A row starts `Suspended` while the model thinks, then flips to `Enforcing` once
the reasoning ends (or once a tool call begins). This is called
think-then-constrain.

The orchestrator tells the engine when to flip through the `Gate` the frame
carries. A gate holds two token lists:

- `suspend_until` means "reasoning ends here, start enforcing". For Gemma this
  is the thought-close token, and the delimiter itself is not fed to the
  grammar.
- `trigger` means "the model just opened a tool call, start enforcing". The
  trigger token *is* fed to the grammar, because it is the first token of the
  constrained output.

The engine sets each row's starting position in `initial_gate_state`, which
reads the gate and nothing else. It has two cases:

- `Gate::is_immediate()` — both lists are empty: start `Enforcing`, so the
  grammar binds the very first generated token.
- Either list names a token: start `Suspended`, because the request begins in a
  free region.

Nothing here reads the prompt. Whether a request begins inside a reasoning
block is a question the orchestrator's plan already answered. An engine that
re-derived it from the last prompt token would answer it a second time, and is
free to disagree with the grammar it is gating.

The engine flips the switch after each token in `advance_grammar_state`:

- while `Enforcing`, every token is fed to the grammar (and rejected if
  illegal).
- while `Suspended` with a trigger present, only a trigger token flips the gate;
  a suspend delimiter is ignored.
- while `Suspended` with no trigger, the suspend delimiter flips the gate.

```mermaid
stateDiagram-v2
  [*] --> Enforcing: empty gate (enforce from token 0)
  [*] --> Suspended: the gate names any token
  Suspended --> Enforcing: trigger token (fed to the grammar)
  Suspended --> Enforcing: suspend delimiter, no trigger (not fed)
  Suspended --> Suspended: any other token (or a suspend delimiter while a trigger is pending)
  Enforcing --> Enforcing: every token fed to the grammar
```

The last rule is the one subtlety: a trigger beats a suspend. If a request has
both delimiters (a thinking model that *may* call a tool), closing the thought
must not force enforcement, because the model is allowed to just answer in
prose. Only actually opening a tool call should turn the mask on.
[Reasoning](reasoning.md) covers this from the caller's side, including a case
where the model skips the suspend delimiter entirely.

The orchestrator picks the delimiters from the request. It enforces from the
first token when the caller demanded structure (`tool_choice: required` or a
named function, or any `response_format`), and it suspends for reasoning when
thinking is on. The full mapping:

| Request                       | Thinking | Gate sent                                    | Gate starts          | Flips on                               |
|-------------------------------|----------|----------------------------------------------|----------------------|----------------------------------------|
| `tool_choice=auto`            | off      | trigger = tool-open                          | Suspended            | tool-open                              |
| `tool_choice=auto`            | on       | suspend = thought-close, trigger = tool-open | Suspended            | tool-open only (thought-close ignored) |
| `required` / named            | off      | empty gate                                   | Enforcing at token 0 | —                                      |
| `required` / named            | on       | suspend = thought-close                      | Suspended            | thought-close                          |
| `response_format=json_schema` | off      | empty gate                                   | Enforcing at token 0 | —                                      |
| `response_format=json_schema` | on       | suspend = thought-close                      | Suspended            | thought-close                          |
| `tool_choice=none`            | any      | no grammar at all                            | —                    | —                                      |

The three "must produce structure" rows behave the same. `auto` is the odd one
out because it is the only case where the model gets to decide whether to be
constrained at all.

## Structured output

Structured output is the simplest use of all this: the caller sends a JSON
schema in `response_format.json_schema`, and the output is guaranteed-shape
JSON. The orchestrator reads the schema exactly as written, wraps it in a
StructuralTag, and ships it; the engine forwards the tag to xgrammar, which
turns a JSON schema into a token grammar. A `json_schema` format without a
schema constrains the output to any JSON value (`{}`). Supported schema keywords
are whatever that library supports.

With thinking off, the gate enforces from token 0 and the model jumps straight
to `{`. With thinking on, the gate suspends until the thought-close token,
exactly like a mandatory tool call. The worked example at the top of this page
is a structured-output request.

The grammar only binds once the model is answering, so the orchestrator also
tells the model the schema. It appends `Reply with only a JSON object that
matches this JSON schema: <schema>` to the last turn when that is a user turn or
a tool result, or adds a trailing user turn when the conversation ends on an
assistant turn (`json_object` gets `Reply with only a single JSON object.`, and
an empty schema `{}` gets `Reply with only a single JSON value.`). Without it, a
model whose thought settled on `204` for a `string` field cannot write the
digit: it spends the whitespace run the grammar allows, then writes or repeats
whatever the grammar still admits until `max_tokens`. Tools offered under
`tool_choice: "auto"` keep a tool call open beside the JSON under every
[tool-call policy](tool-calling.md#tool-call-policy), and the hint then reads
`If you do not call a tool, reply with only a JSON object that matches this JSON
schema: <schema>`. The hint sits at the end of the prompt, so a session that
mixes `response_format` turns with plain ones keeps its cached prefix (a hint in
the system turn changed the first tokens and recomputed the whole prompt), and
routing tokenizes the hinted prompt the engine renders. The hint's tokens are
the orchestrator's, not the caller's: `usage.prompt_tokens` reports the prompt
the caller sent, with the hint's own tokens counted apart and left out.
`--response-format-schema-hint=false` (env
`ORCHESTRATOR_RESPONSE_FORMAT_SCHEMA_HINT`) sends the caller's messages
exactly as written; the grammar still enforces the schema, but the prompt
no longer says what it is.

A long think or queue wait writes no tokens, and a router in front can cancel
a silent stream. So a streamed response that has written nothing for
`--sse-keepalive-seconds` (env `ORCHESTRATOR_SSE_KEEPALIVE_SECONDS`) gets an
SSE comment, `: keep-alive`, which clients skip. It is off until a deployment
sets the flag (`0` keeps it off); a deployment behind a client that cancels
silent streams sets it to a few seconds, such as `5`. The first comment commits
the `200`, so a failure after it arrives as an error event rather than a status
line. Non-streamed responses get none: their status is their first byte.

## Grammar rows under overlap

A grammar row's matcher advances only when its step commits. A grammar row
rides the step launched behind its own only when that step takes its masks
late ([gated grammar masks](#gated-grammar-masks));
`Scheduler::grammar_row_chains()` owns that decision. Otherwise the row sits
out the step behind its own, as a synchronous step would, and rejoins once its
step commits. Plain rows keep chaining meanwhile, so a mixed cohort runs
grammar rows every other step and all-grammar traffic alternates launch and
retire. No drain or second construction is involved: the construct leaves the
row out and the loop's ordinary retire commits it.

### Gated grammar masks

Gated grammar masks remove that alternation on plain engines, and on spec
engines where the spec graph allows it. They are always on where they apply;
the boot log line `gated grammar masks` says whether they engaged and why not.

On a plain engine the masks move from the launch to the sampler, as Python
MAX advances the grammar between the forward and sampling:

1. The scheduler re-dispatches a grammar row into the step behind its own and
   builds that step without masks.
2. The launch enqueues the realize and the forward, eager or replayed, and
   keeps the forward's logits. It does not dispatch the sampler.
3. The driver retires and commits the predecessor, and
   `Scheduler::publish_grammar_masks()` computes each grammar row's
   position-0 mask from its live matcher. `Executor::sample_after_masks` then
   dispatches the sampler with those masks and enqueues the token readback.

The device waits only when the commit and the masks take longer than the
forward. A step that reaches `retire` unsampled, or whose masks were abandoned,
samples without masks, and its commit drops the grammar rows' tokens. A row
whose constraint isn't built yet still waits for the commit.

On a spec engine the masks of a grammar row move from a launch input to an
acceptance input:

1. The scheduler re-dispatches a grammar row into the step behind its own, as
   it does a plain row, and builds that step without masks
   (`ReadyBatch::grammar_mask_gate`).
2. The launch enqueues a gated host task on device 0's stream behind the step
   in flight. The graph runs the target forward and waits at its bitmask copy,
   just before acceptance (see
   [adapter capability](graph-capture.md#adapter-capability-and-eager-dspark)).
3. The driver retires and commits the predecessor, then calls
   `Scheduler::publish_grammar_masks()`. It runs the same two passes a
   construct runs, position-0 masks then the window walk, over the live
   matchers and the drafts the device fed the step. The gate worker copies the
   masks in and opens the gate.

The masks are the ones a canonical construct would compute; only the time
they are computed moves. Commit still validates every token against the live
matcher.

`Scheduler::publish_grammar_masks()` computes the masks of every grammar step
on the overlap chain, plain or a pipeline artifact's speculative one, after
the step in flight commits, or right after the launch when nothing is in
flight: every row, including a prompt row whose chunk ends the prompt (masked
at position 0 only) and a prompt that joins its first decode. A prefill holds
its sampler back for them as a decode step does. A prompt row whose masks
were abandoned is recomputed instead of committed.

The registry's spec adapters gate only the verify steps they feed, so there a
step they sample at launch (a spec context step, a synchronous verify step)
takes its masks at construct, from matchers no unretired step advances, and
the construct withdraws such a step when it carries a row that is in flight.
With overlap off every step takes its masks at construct.

It takes effect only when every condition holds; the boot log line
`gated grammar masks` says which failed:

- The executor supports it (`Executor::supports_grammar_mask_gate()`): the
  plain overlap chain, or a captured spec graph whose manifest declares
  `bitmask_acceptance` and whose adapter waits for its bitmask at acceptance.
  MiniMax-M3.1 DSpark and the block adapter do.
- Overlap is on.

A row whose constraint isn't built yet sits out the step behind its own. A
backend that cannot fork or roll back leaves window positions all-allowed, as a
construct would, and a spec step with an unforkable enforcing row runs as a
context step ([speculative decoding](#speculative-decoding)).

The gate has to open. The worker waits at most 100 ms
(`GRAMMAR_MASK_GATE_TIMEOUT`), then lets the step run with the baseline mask.
Nothing the loop does before it publishes may wait on work behind the step's
own gate. The artifact boot's eager spec step that waits for masks therefore
returns from its launch once its forward is submitted. Waiting for the
submission at launch could wait on the gate itself: a kernel the runtime
loads mid-submission (`cuModuleLoadDataEx`) waits for the device to drain,
and the device is parked at the gate. The loop finishes that launch in
`Executor::sample_after_masks`, after it publishes; a retire that comes first
abandons the masks before finishing it. An expiry is therefore a bug: it logs
a warning naming the step and counts toward `mask_gate_timeouts()`.
A failed retire abandons pending masks before synchronizing the devices; a
failed launch exits the engine. The launch checks proposal-save memory before
queuing the gate, for the adapters that save proposal distributions; a
blocking readback fallback abandons the masks before waiting for its outputs.
A step that runs without masks keeps none of its grammar rows' sampled tokens,
and those rows sit out until it retires. The scheduler retains its next drafts
with the proposal probabilities the runtime saves at launch, so resumed
verification uses matching tokens and distributions. Expiry costs a step,
never a committed token.

A rolled-back launch clears its discard markers because that step never
retires. Retirement failures also release the step's published masks.

A captured spec graph that copies its bitmask from fixed words takes its masks
after launch through a gated task on device 0's stream
([graph capture](graph-capture.md#adapter-capability-and-eager-dspark)). Two
orders keep the words safe. The graph reads them only after the gate
opens, and the gate opens only after the task has written them. The task runs
only once device 0's stream has finished the step in flight, whose copy is the
last reader of the same words, so the write never lands under a read; a step
that writes the words from the host instead (one with no gated masks) still
waits for that step first. An eager set's own lease covers the other parity.
The words keep the sampleable baseline between steps: the task rewrites the
span the last step left off it and the span this step overlays, and the next
step that writes resets exactly the span the task overlaid.

On the pipeline-artifact boot every bitmask write is a gated task: the
gated masks, masks the scheduler computed before launch, and the reset of the
span a grammar step overlaid. The set opens the gate once when it allocates
the flag, and each task runs behind the step in flight on device 0's stream,
so a step that writes the bitmask never waits for that step on the host.
Staging runs before any capture begins, and the backends that allocate the
flag run stream host functions, so a refused task is a driver failure: the
step fails rather than writing the masks under the step in flight's read.

A request whose grammar completes or fails at publication ends there; its row
in the step is fail-closed and dropped like any ended request's.

A trigger that flips a row from `Suspended` to `Enforcing` mid-window makes
commit drop the rest of that window, whose positions were sampled unmasked.
The step behind it was fed from the whole window on the device, so it is
discarded for that row too, which then sits out one step and resumes from the
trigger. A call that opens mid-window costs its row two steps; one that opens
at a window's last position costs nothing.

Periodic overlap logs add `mask_publishes`, `mask_abandons`, and
`mask_gate_wait_us` / `mask_gate_wait_max_us` (how long gate workers waited
for publication).

Plain and tool latency, throughput, batch shape, cancellation correctness, and
KV pressure must be measured together. An extra plain-only forward changes
service cadence and can trade tool throughput for plain-request latency.

## Speculative decoding

Speculative decoding is a throughput trick: a cheap draft step proposes the next
few tokens, and the big model verifies several of them in one forward pass, so a
good guess commits multiple tokens at once. mach's adapters are Gemma MTP
(multi-token prediction), Qwen MTP and DFlash2; the mechanics are on the
[speculative decoding](speculative-decoding.md) page. Here we only cover how it
interacts with a grammar.

An enforcing row speculates only on a spec MEF whose acceptance masks the
target logits with the per-position grammar bitmask before selecting a token
(manifest `bitmask_acceptance`, from a `--sampler-grammar` export). Up to
`k + 1` positions are masked from the row's matcher walked along its
drafts; a mask past the first draft divergence is discarded on-device, so a
stale mask costs acceptance, not correctness. Graph capture does not change
this: the bitmask is refreshed on replay, so captured and eager steps use the
same masks.

Rollback-capable backends walk the live session, then undo exactly the tokens
accepted during the walk, including corrected drafts and fed gate triggers.
Mask scratch and token depth are restored before verification; accepted-token
commit is unchanged. A backend or rollback fault fails the row closed. Other
backends retain the forked walk. Split fills still fork each position, but at
1000 consumed tokens the walk uses inline fills to avoid copying parser history.

`spec_eligibility` still vetoes the whole batch when the row's matcher backend
cannot fork, leaving its window unmaskable (`enforcing_grammar_no_fork`);
admission refuses structured output outright on a MEF that does not declare
`bitmask_acceptance`. A row whose mask walk fails
outright — a position-0 *non-accepting* dead state, or a fork that fails at
walk time — is failed and removed before the batch dispatches, because the
host commit walk only validates a token after it has streamed.

A walk that reaches an *accepting* dead state mid-window is a completion
rather than a failure. Without `ignore_eos`, its masks are cut at the
completing position and fail closed there, so the window carries no trailing
all-allowed positions. Left
all-allowed, the on-device bonus would commit a token the live matcher then
rejects from its accepting state, and a clean stop would resurface as
`grammar_enforcement_failed`. The host commit walk reads that boundary, drops
the bonus, and finishes the request normally.
With `ignore_eos`, the remaining positions are unconstrained and the host
releases the grammar when the live matcher refuses the first token after
completion. A root-completion query and a timed mask fill verify that no legal
continuation remains; a refusal from a grammar with legal continuations remains
an error.

A stop token the target samples itself is not a drafted position, so no mask
marks it. Without `ignore_eos` the request ends at that token. With it, the
same check releases the grammar before the next refused token streams, and the
rest of the window streams as free tokens (in practice a newline after a
finished tool call). If no further token arrives in the window, the next normal
mask pass handles completion. MAX Serve differs: it never feeds EOS to the
matcher, and when the matcher rejects a token it turns enforcement off and lets
the request finish unconstrained.

A `Suspended` row is never vetoed. It carries no live mask, so it drafts freely
and gets the full speedup.

Prefill needs no routing of its own: the fused graph's context step applies the
position-0 bitmask to every `Enforcing` row, on a spec MEF that declares
`bitmask_acceptance`, and admission refuses structured output on one that does
not.

```mermaid
flowchart TD
  A["Grammar row, this decode step"] --> B{Gate state?}
  B -->|Suspended| C["drafts freely, fused MTP step"]
  B -->|Enforcing, bitmask_acceptance MEF, forkable| F["k+1 per-position masks, fused MTP step"]
  B -->|Enforcing, unforkable| D["vetoed: K = 0 context step"]
  D --> E["one mask this step, packed to int32"]
```

No in-tree boot path takes the `forkable` branch's false side: the grammar
cache fails a compiled grammar whose backend cannot fork, so an admitted
constraint always carries a forkable session. It stays on the diagram because
the veto is what a backend that stopped forking after compile would report.

The live mask cost is one mask per enforcing row per step on the vetoed path,
and `k + 1` on the bitmask path: the position-0 live mask `apply_grammar_masks`
writes (a row that reaches dispatch without one is failed), reused as the
window's first position, plus `k` from the fork. The rows are independent, and
from two rows on both passes hand them to a thread pool — the calling thread
takes one row itself while the pool's parked workers wake. A suspended row
counts as work too: its gate can flip mid-window and fill every position after.
A single row stays inline; a decode step separates two `construct_batch` calls,
so the pool's workers are always parked between them
(`engine-sched/tests/grammar_step_bench.rs` measures serial against the
fan-out by batch size).

The step waits on its slowest row, and a row walks its window in order, so a
slow grammar state costs `k` fills back to back. Feeding a draft is cheap next
to a fill, so a slow row is split instead:

- A row splits when its position-0 fill this step took at least 200 µs and its
  last fork took under half as long. A fork copies the parse history, so on a
  long answer it can cost more than the fills it would spread.
- A split row's walk only feeds drafts, forking at each position; each fork
  fills on the pool while the walk moves on. The row costs its draft chain plus
  one fill, and returns the masks an inline walk would.
- Rows start slowest first.

`max.grammar.mask_fill_duration` records every fill, tagged `position`: `first`
is the position-0 fill the split keys on, `window` a draft position.
`max.grammar.spec_walk_duration` records each row's whole walk, fork to last
landed fill, which is what the step waits on. Both carry a `grammar_size` bucket
of the compiled grammar. A row whose walk or any one fill takes 10 ms or more
logs `slow grammar mask` with its `grammar_id` and the fork, feed and fill
split, at most once a second (see
[Instrumentation](metrics-reference.md#maxgrammar-formatspec-grammar-enforcement)).

So on a `bitmask_acceptance` MEF a constrained request speculates through its
reasoning phase and its structured answer alike. While speculation is on,
admission refuses structured output on a MEF without it.

The [speculative decoding recipes](speculative-decoding.md#recipes) serve a
spec export with grammar enforcement on.

## Failing loudly

Constrained decoding is a feature where quietly doing the wrong thing is worse
than an error: the caller believes they got guaranteed-shape output and did not.
The engine is built to fail loudly instead. Before any constrained request runs,
the orchestrator and engine shake hands; if the engine cannot enforce, it says
so up front.

```mermaid
sequenceDiagram
  participant O as Orchestrator
  participant E as Engine
  O->>E: GetModelInfo
  E-->>O: supports_grammar, vocab_fingerprint
  alt supports_grammar false or fingerprint mismatch
    O--xO: never route constrained traffic here (503)
  else capable and matching
    O->>E: Generate(StructuredOutput)
    alt engine cannot enforce
      E-->>O: FAILED_PRECONDITION (before generation)
    else
      E-->>O: stream of legal token ids
    end
  end
```

The pieces:

- The orchestrator calls `GetModelInfo` and refuses to route a constrained
  request to an engine that reports `supports_grammar=false` or a fingerprint
  that does not match its own.
- If a constrained request reaches an engine that cannot enforce it anyway, the
  `Generate` handler rejects it with `FAILED_PRECONDITION` before generating a
  token.
- A non-accepting grammar dead state (no legal token, so the output is
  truncated mid-grammar) fails the request rather than emitting an illegal
  token. An accepting one is a completion and finishes normally.
- A token index past the end of the mask defaults to "disallowed" on both
  samplers, so a padding slot can never leak an unmasked token.

The `vocab_fingerprint` is a SHA-256 over the tokenizer facts a grammar depends
on: the token-to-bytes table (each special token carries a marker byte) and the
special added tokens, sorted by id. The termination config (EOS and stop ids)
is deliberately not hashed: the digest guards the silent id-meaning mismatch,
whose inputs the vocabulary owns, and a stop-list disagreement fails visibly on
its own. Both sides compute it with one function
(`formatspec_engine::vocab_fingerprint`), over the same vocabulary the grammar
backend masks over.

The digest catches a host and an engine that disagree about that vocabulary.
Recovering each token's bytes once, not twice, is a separate property of
`engine-sched/src/formatspec_vocab.rs`.

`max/mach/crates/engine-sched/tests/vocab_fingerprint_test.rs` pins four things:
the digest is stable for one model, it does not move when the stop ids change
(`changing_the_stop_ids_does_not_change_the_fingerprint`), it is absent for a
model whose bytes cannot be recovered, and Gemma 4's value is a golden hex.

## Where this stands

FormatSpec (`formatspec/crates/`) is the constrained-decoding path now, not a
flag: the scheduler holds a FormatSpec matcher per constrained request, and
`grammar_cache.rs` is a thin host wrapper over
`formatspec_engine::GrammarRuntime` that owns only what a host must — the
compile worker pool, the queue behind it, and the wake that tells the driver
loop a compile landed.

What is left:

- **The prompt context the plan needs.** FormatSpec resolves reasoning at plan
  time. For a `PromptOrigin::Pretokenized` request it reads the prompt tail to
  decide whether generation begins inside a reasoning block, so the orchestrator
  owes it a `PromptContext`. Such a request fails closed
  (`AmbiguousPretokenizedState`) only when the tail scan finds no marker *and*
  the certified contract would begin in-region (`On` mode against a template
  that prefills the opener); a marker-less tail under an `Inactive` contract
  resolves to that contract, and an explicit initial state overrides the scan.
- **Tool-call parsing.** The engine parses none (`GenerateResponse` carries a
  token id), so detection is replaced one layer up, in whichever component
  detokenizes.

## Known limitations

- **A truncated answer is reported, not failed**. At every terminal path
  `finish_grammar_request()` (`scheduler.rs`) checks whether the document could
  legally end where it did: the matcher terminated on an accepted stop, one last
  fill leaves a declared EOS allowed, or the backend confirms that the grammar
  root is fully matched. The last check covers EOS emitted as a structural
  grammar token. A released `ignore_eos` grammar retains its completion verdict
  until finalization: a normal end files `satisfied`, while cancellation or
  another non-grammar failure files `aborted`. These outcomes appear on
  `max.grammar.request_count` and in the `grammar request finished` log line.
  The stream itself is unchanged: a request that hits its token limit
  mid-document still finishes with incomplete JSON as a normal length stop, and
  only the `unsatisfied` outcome says so. If a model declares no EOS, only a
  root proved to have no legal tokens can file `satisfied`; other states file
  `aborted`. Ending *early* is the grammar's business rather than this gap's:
  every end token is masked until the document closes (see
  [Two token classes](#two-token-classes-the-mask-has-to-be-told-about)).
- **The capability check is a veto, not routing input.** It runs after an
  endpoint is already chosen, so a constrained request that lands on a
  non-grammar endpoint is refused even when a grammar-capable endpoint was free.
- **Speculation needs the right spec MEF.** While speculating, admission
  refuses structured output unless the spec MEF declares `bitmask_acceptance`;
  on one that does, enforcing rows speculate normally (see
  [Speculative decoding](#speculative-decoding)).

## Diagnostics

Constrained requests are counted on the `max.grammar.*` metric family:
`request_count` (tagged `outcome`, one of `satisfied`, `unsatisfied`,
`never_enforced`, `rejected`, `enforcement_failed`, `aborted`),
`masked_rows_count`, `enforcement_failure_count` (tagged `stage` and `position`)
and `compile_failure_count` (tagged `class`). The scheduler-local mirror in
`engine-sched/src/grammar_counters.rs` bumps together with each metric, so tests
observe the same numbers the operator does. Every label and the matching log
lines are in
[instrumentation](metrics-reference.md#maxgrammar-formatspec-grammar-enforcement).

Admission has two bounds worth knowing. The compile pool runs four compiles at
once with at most `MAX_PENDING = 64` grammars queued behind them
(`grammar_cache.rs`); a miss past that is parked and retried on a later tick.
An admission failure is routed by class rather than text
(`grammar_stream_error` in `scheduler.rs`): a `GrammarAdmissionError::Reject`,
which the client can fix, ends the stream as `InvalidGrammar`; a wire
disagreement or an engine fault ends it as `GrammarEnforcementFailed`, which
surfaces as an internal error.

| Signal                                   | What it tells you                                               |
|------------------------------------------|-----------------------------------------------------------------|
| `GetModelInfo` boot log                  | which sampler loaded, and whether it can enforce grammars       |
| `MACH_ENGINE_GRAMMAR_MASK_THREADS`       | mask-compute pool size (used from two grammar rows on)          |
| `MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS` | periodic spec engagement / acceptance while serving             |
| `wrong_schema` (fuzz)                    | schema violations under enforcement; the hard gate, must stay 0 |

More env vars are catalogued in [diagnostics](diagnostics.md).

## Code pointers

- Grammar compile + cache: `max/mach/crates/engine-sched/src/grammar_cache.rs`
  (`ensure_compiled`, `session`, `Readiness`).
- Gate + per-step mask: `max/mach/crates/engine-sched/src/scheduler.rs`
  (`initial_gate_state`, `compute_mask_for`, `advance_grammar_state`,
  `fail_unmasked_enforcing_rows`).
- Spec veto and the walk behind it: `spec_eligibility`,
  `batch_has_enforcing_grammar`, `compute_spec_masks_for`,
  `compute_spec_bitmasks`, `apply_grammar_masks`, `build_grammar_mask_pool`
  (same file).
- Masked sampling: `max/mach/crates/engine-rt/src/logit_argmax.rs`
  (`argmax_rows_masked`, `Logit`) and `sampler.rs` (`refresh_bitmask_host`); the
  on-device mask is the fused `apply_packed_bitmask` kernel inside the grammar
  sampler MEF.
- Wire contract + reject:
  `max/mach/crates/engine-proto/proto/modular/mach/v1/inference.proto`;
  `max/mach/crates/engine-server/src/service.rs` (`grammar_spec_from_proto`
  converts proto to `GrammarSpec`; the `FAILED_PRECONDITION` reject is in the
  `generate` handler).
- End token set: `grammar_eos_tokens` in
  `max/mach/crates/engine-sched/src/scheduler.rs` (the model's `eos_token_ids`,
  or a placeholder id when it declares none); a served engine's fingerprint is
  the one `scheduler.rs` (`load_grammar_cache`) took from the vocabulary that
  built its backend, and `vocab_fingerprint` in the same file computes it from a
  model name for tests and tooling. Both read the vocabulary through
  `engine-sched/src/formatspec_vocab.rs`, over
  `tokenizer_models::dispatch::vocabulary_for`.
- The frame and its `Gate` (in the formatspec crates, not mach):
  `formatspec/crates/formatspec-wire/src/structural_tag.rs`.
- Grammar folding and the spec documents:
  `formatspec/crates/formatspec/`.

## Related docs

- [Batching model and terminology](batching.md)
- [Tool calling](tool-calling.md)
- [Reasoning](reasoning.md)
- [Scheduling](scheduling.md)
- [Speculative decoding](speculative-decoding.md)
- [Graph capture](graph-capture.md)
- [Orchestrator serving](orchestrator-serving.md)
- [gen-mef sampler variants](../tools/gen-mef/README.md#sampler-variants)
