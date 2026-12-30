# Reasoning

A thinking model works through a problem in private before it answers. When that
model also has to produce structured output, two things have to be true at once:
the model needs room to reason in free text, and its final answer needs to obey
a grammar. Those pull in opposite directions, and this page is about how mach
reconciles them.

Two separate concerns share the name "reasoning", and it helps to keep them
apart:

- The engine side is a switch that keeps the grammar turned off while the model
  thinks and turns it on for the answer. This is the interesting part, and it is
  where the one open correctness gap lives.
- The response side is bookkeeping: splitting the token stream into the answer
  (`content`) and the private thinking (`reasoning_content`). It enforces
  nothing.

If you have not read [constrained decoding](constrained-decoding.md), read the
[gate section](constrained-decoding.md#reasoning-and-the-gate) first; this page
expands on it from the thinking model's point of view.

## Mental model

Recall the core constraint from constrained decoding: a grammar has no room for
prose. There is nowhere inside `{"city":"Paris"}` where a paragraph of reasoning
could legally sit. So the mask cannot be on while the model thinks: if it were,
step one would allow only `{`, and the model could never write a word of
reasoning.

The fix is to run a thinking turn in two phases. First the model reasons with
the mask off, inside a thought channel: a run of tokens marked as private
thinking by special channel tokens. Then, when it signals that reasoning is
done, the mask turns on and the answer is constrained. The signal is a special
token, the thought-close token (the gate's suspend delimiter), and the switch
that watches for it is the gate. This is called think-then-constrain.

Here is a thinking turn with a JSON-schema request, step by step. On Gemma the
thought-open token is not something the model emits: the certified chat
template prefills it when thinking is on (`prompt_start: prefilled_when_on` in
`gemma4/formatspec.json`), so the prompt already ends inside an open thought
channel and generation starts one step earlier than a model-emitted opener
would:

```text
step  emitted            gate        what happens
 0    (prompt tail)      Suspended   thought-open (token 100) prefilled by the template
 1    The user wants     Suspended   free reasoning, no mask
 2    a city and its     Suspended   ...
 3    country. Paris.    Suspended   ...
 4    thought-close      Suspended → Enforcing   token 101 flips the gate
 5    {                  Enforcing   now grammar-masked
 6    "city":"Paris"     Enforcing   ...
 7    }  <EOS>           Enforcing   done, valid JSON
```

Steps 1 to 3 are free text: the model reasons however it likes. Step 4 is the
thought-close token, which flips the gate. From step 5 on, the mask is live and
the answer is guaranteed-shape. The gate is a per-request state machine whose
state advances over steps. Since each request is one row in the batch (see
[batching](batching.md)), the same row is unconstrained early and constrained
late: the effective constraint is per (row, step), not fixed for the whole
request.

The same turn as a state machine, showing both ways it can end:

```mermaid
stateDiagram-v2
  [*] --> Suspended: gate armed Suspended (thinking on), waits for thought-close
  Suspended --> Suspended: reasoning token (no mask)
  Suspended --> Enforcing: thought-close token flips the gate
  Enforcing --> Enforcing: answer token (grammar-masked)
  Enforcing --> [*]: EOS, constrained output
  Suspended --> [*]: EOS while still Suspended (skip hole: unconstrained)
```

Note the two ways this can end. The intended path ends from `Enforcing`, with
constrained output. The other edge, ending straight from `Suspended`, is the
skip hole covered below.

## When reasoning is on

Whether a request reasons at all is the orchestrator's decision, not the
engine's. It reads the request's thinking flags (`chat_template_kwargs` with
`enable_thinking` / `thinking`, or a `reasoning_effort` of high or medium as a
fallback). A top-level `reasoning` object is folded into those flags at
parse time: `enabled: false` or `effort: "none"` turns thinking off,
`enabled: true` turns it on, and any other `effort` acts like
`reasoning_effort`. Explicit `chat_template_kwargs` and a top-level
`reasoning_effort` win over it, a malformed object is ignored rather than
rejected, and `reasoning.exclude` and `reasoning.max_tokens` are not honored.
That thinking flag, together with the caller's `tool_choice` and
`response_format`, picks how the gate is armed. The full table is on the
[constrained decoding](constrained-decoding.md#reasoning-and-the-gate) page; the
rows that matter here are the ones where thinking is on.

- **Thinking off, structured request** (`required` / named / `response_format`):
  no suspend delimiter, so the mask is on from token 0. The model physically
  cannot open a thought channel. This is correct when the caller did not ask for
  thinking, and it is not the skip hole.
- **Thinking on, structured request:** the gate is armed with the thought-close
  token as the suspend delimiter. It starts `Suspended`, the model reasons, and
  the thought-close token flips it to `Enforcing`. This is the timeline above,
  and where the skip hole lives.
- **Thinking on, `tool_choice=auto`:** the gate is armed with both a suspend
  delimiter and a trigger, but only the trigger (a tool call opening) flips it.
  The thought-close token does nothing here, because in `auto` the model is
  allowed to finish in prose. A trigger beats a suspend.
- **Adaptive reasoning** (`ReasoningIntent::Adaptive`, or a template whose
  default is adaptive): a third arming case, `ReasoningMode::Adaptive` in
  `formatspec/src/reasoning.rs`. The resolver returns `ModelDecides`, skips the
  prompt-tail scan, and leaves it to the model whether to open a thought at
  all. With `auto` and no schema this decision lives in the free region. A
  forced output (`required`, a named tool, or `response_format`) instead admits
  an optional reasoning block before the mandatory answer. The mask enforces
  both branches from token 0; omitting reasoning still requires the answer. A
  mixed text-opener/token-closer channel cannot render that prefix and is
  rejected at plan time as `AdaptiveReasoningUnsupported`.

## The reasoning-skip hole

The thinking-on structured case trusts the model to emit the thought-close
token. With thinking on, Gemma's certified template prefills the thought-open
token, so the prompt already ends inside an open thought channel and the
resolver starts the request `Active`; the gate waits for the thought-close
token, and the intended path is: reason, close the thought, then produce the
now-constrained answer.

But nothing forces the model to emit the thought-close token. If it skips
straight to the answer, the gate never flips. It stays `Suspended` for the whole
generation, the mask never turns on, the JSON or tool call comes out completely
unconstrained, and the stream reports no error: the scheduler treats an EOS
under a suspended gate as a free completion, with no enforcement and no
failure (`advance_decode_sequence` in `scheduler.rs`; the scheduler test
`eos_before_trigger_completes_freely_without_enforcement` pins that
behavior). It is the same quiet-failure shape as the truncated-answer case in
[constrained decoding](constrained-decoding.md#known-limitations).

You cannot detect it from the response. "Empty `reasoning_content`" looks the
same in two opposite cases. The model may have closed its prefilled thought
immediately: gate flipped, output constrained. Or it may have skipped the
thought-close entirely: gate never flipped, output unconstrained. From outside
they are identical, since the model can emit valid-looking JSON either way. Only
the engine knows whether the gate flipped, and it reports it: a request that
ends still `Suspended` is filed as `outcome=never_enforced` on
`max.grammar.request_count` (`finish_grammar_request`), so the skip rate is that
outcome's share of constrained requests. The label does not separate a thinking
model that skipped its thought-close from an `auto` request that legitimately
answered in prose; both end `Suspended`, so read it against the traffic's
`tool_choice` mix. Labels and the per-request log line are in
[instrumentation](metrics-reference.md#maxgrammar-formatspec-grammar-enforcement).

## Splitting the stream: channel parsing

The second, simpler concern is separating the answer from the thinking on the
way out. It enforces nothing; it only decides which text goes into `content` and
which goes into `reasoning_content`.

Gemma marks its private reasoning with a thought channel, opened by token 100
and closed by token 101. The orchestrator drives `formatspec::parser_for`
from the same spec document the grammar was folded from. Each token gets one
destination: a token inside the thought channel becomes
`reasoning_content`, a token outside it becomes `content`, and a token inside a
tool-call span is buffered as a call.

```mermaid
flowchart TD
  A[token id] --> B{parser_for}
  B -->|100 thought-open| C[enter reasoning channel]
  B -->|101 thought-close| D[leave reasoning channel]
  B -->|48 tool-call open| E[enter tool-call span]
  B -->|49 tool-call close| F[close + parse the span]
  B -->|inside thought channel| G[reasoning_content]
  B -->|inside tool-call span| H[buffered tool call]
  B -->|otherwise| I[content]
```

One small detail: Gemma prefixes each thought block with a `thought\n` header,
which the parser strips. It resets per channel, so a second thought block in the
same turn gets its header stripped too. This is a deliberate difference from
MAX, which strips once per turn and would leak the second header.

Muse Glimmer routes reasoning without a dedicated token: the recipient a
`to=NAME` header names decides the channel — `to=self` is reasoning, `to=user`
or none is the answer, anything else is a tool channel — and the `<|message|>`
token id ends every header. The channel walker (`formatspec`'s
`Envelope::Channel`) holds back body text that may still grow into a bare
`to=NAME` header, because the model sometimes leaves reasoning without
`<|eom|>` and writes the next header straight into its body; the same
holdback is what MAX's own reasoning parser performs there. `<|eom|>` closes
whatever channel is open, and the token after it starts the next one. A
`<|start|>` header names its recipient after the role word
(`assistant to=NAME`). When the request carries tools, the answer channel is
read for a call section too: a forced call after `<|eom|>` can arrive as a
bare section with no header, and MAX's tool parser reads the whole content
stream.

The link back to the engine is token 101. It is both the delimiter `parser_for`
uses to close the reasoning channel and the suspend delimiter the engine's gate
watches for. (It flips the gate in the structured case; under `auto` a trigger
takes precedence and 101 alone does not flip it.) The engine and the parser
watch the same token for their own reasons.

## Code pointers

- Gate start / flip: `max/mach/crates/engine-sched/src/scheduler.rs`
  (`initial_gate_state`, `advance_grammar_state`); the suspended-EOS free
  completion happens in `advance_decode_sequence` and is filed as
  `never_enforced` by `finish_grammar_request`; the scheduler test
  `eos_before_trigger_completes_freely_without_enforcement`
  (`src/scheduler/api_tests.rs`) pins it.
- Reasoning resolution (mode, prefilled opener, adaptive):
  `formatspec/crates/formatspec/src/reasoning.rs`; the Gemma template contract
  is `prompt_start` in
  `max/python/max/pipelines/architectures/gemma4_modulev3/formatspec.json`.
- Channel routing + prefix stripping: `formatspec::parser_for`; the thought
  tokens are declared in the spec document rather than in code.

## Related docs

- [Constrained decoding](constrained-decoding.md)
- [Tool calling](tool-calling.md)
- [Batching model and terminology](batching.md)
