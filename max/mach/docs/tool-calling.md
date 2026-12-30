# Tool calling

Tool calling lets a model invoke a function you defined: you pass a list of
`tools`, and the model can answer by calling one with filled-in arguments
instead of writing prose. This page explains how mach makes that call
well-formed, and how the raw output becomes OpenAI `tool_calls`.

If you have not read [constrained decoding](constrained-decoding.md), start
there. Tool calling is that same masking machine pointed at a different grammar,
so this page assumes you know what a grammar mask and the gate are.

## Mental model

When a request carries `tools`, you are handing the model a menu of functions,
each with a name and typed parameters. Two things then have to happen:

1. The model has to produce a call that names a real function and fills its
   arguments with correctly-typed values, not a hallucinated function or a
   malformed argument.
2. The orchestrator has to turn that raw output into something the caller can
   use as OpenAI `tool_calls`.

The first is constrained decoding. The orchestrator turns your function
signatures into a grammar whose only legal outputs are well-formed calls to
those functions, and the engine enforces it with the same token-masking
machinery it uses for a `response_format` JSON schema. The second is a parsing
step on the way back: the model emits the call in Gemma's own compact syntax,
and the orchestrator rewrites it as OpenAI-shaped JSON.

A worked example. Say you define one tool:

```json
{"name":"get_weather","parameters":{"type":"object",
  "properties":{"city":{"type":"string"},
                "units":{"enum":["celsius","fahrenheit"]}},
  "required":["city"]}}
```

The grammar generated from that signature will only accept a call named
`get_weather` whose `city` is a string and whose `units`, if present, is one of
the two allowed values. The model emits the whole call between two special
marker tokens (the tool-call-open and -close tokens, covered in
[Getting the answer back](#getting-the-answer-back)), in Gemma's compact syntax:

```text
call:get_weather{city:<|"|>Paris<|"|>,units:<|"|>celsius<|"|>}
```

The `call:` prefix names the function; arguments are comma-separated inside the
braces, and `<|"|>` is Gemma's delimiter token wrapping each string value
(numbers, booleans, and null are written bare, like `days:3`). The orchestrator
converts the whole span to:

```json
{"name":"get_weather","arguments":{"city":"Paris","units":"celsius"}}
```

(In the OpenAI wire format `arguments` is a JSON-encoded string; it is shown
expanded here for readability.)

Because the grammar encodes the types, the model cannot return `units:"kelvin"`
or leave `city` out; those outputs are not in the grammar.

Here is the whole path in one picture; the rest of this page walks it left to
right.

```mermaid
flowchart LR
  Req["OpenAI request: tools + tool_choice"] --> Gram["plan_constraints over gemma4/formatspec.json"]
  Gram --> SO["StructuredOutput: one grammar frame (translate.go, orchestrator, out of tree)"]
  SO --> Cache["compile + cache (grammar_cache.rs)"]
  Cache --> Gate["gate + per-step mask (scheduler.rs)"]
  Gate --> Tok["engine streams raw token ids"]
  Tok --> Parse["parser_for marks the span between tokens 48/49"]
  Parse --> Conv["parse events: the name, then typed argument deltas"]
  Conv --> Out["OpenAI tool_calls (orchestrator-engine renderer)"]
```

## The tool-call grammar

The orchestrator folds the grammar from the model's FormatSpec and the request's
tool signatures, then ships the result as a wire frame in the `grammar` field.
The fold is `formatspec::plan_constraints`; the frame carries an xgrammar
StructuralTag the engine forwards to its compiler verbatim. No per-model code
lives in the production path — the Gemma 4 surface is a document
(`max/python/max/pipelines/architectures/gemma4_modulev3/formatspec.json`)
naming the call markers, the string delimiter, and the terminators, and every
host reads that same document.

Argument value constraints ride along in the schema itself, which the frame
splices in verbatim, so xgrammar enforces whatever it supports (pattern, format,
length, numeric bounds, enums, `const`) with no per-model generator re-encoding
them.

From there it is the ordinary constrained path: the grammar is shipped in the
`grammar` field of `StructuredOutput` and compiled and cached like any other
(see [compiling the grammar](constrained-decoding.md#compiling-the-grammar)).

## Choosing whether to call: tool_choice

`tool_choice` controls whether the model *must* call a tool, *may* call one, or
must not. Each setting maps to a gate configuration, which is just the
tool-facing slice of the
[enforcement table](constrained-decoding.md#reasoning-and-the-gate).

| `tool_choice`  | Grammar shipped                                                  | Behavior                                                                                    |
|----------------|------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| `none`         | none                                                             | Tool calling off; the model generates freely.                                               |
| `auto`         | tool-call grammar, gated by a trigger (the tool-call-open token) | The model may answer in prose or call a tool; enforcement turns on only if it opens a call. |
| `required`     | tool-call grammar, enforced immediately                          | The model must call some tool.                                                              |
| named function | grammar for that one function                                    | The model must call that specific function.                                                 |

The same decision as a flowchart. A `response_format` (a JSON schema sent
alongside `tools`, covered in the next section) counts the same as `required`
for gating:

```mermaid
flowchart TD
  TC[tool_choice] --> N{none?}
  N -->|yes| Off[no grammar shipped, free generation]
  N -->|no| F{required or named, or response_format present?}
  F -->|yes: must produce structure| T1{thinking?}
  T1 -->|off| E0[enforce from token 0]
  T1 -->|on| SO[suspend until thought-close]
  F -->|no: auto| T2{thinking?}
  T2 -->|off| TR[wait for a tool-call-open trigger]
  T2 -->|on| BT[suspend + trigger, starts Suspended]
```

`auto` is the interesting one, because it is the only setting where the model
decides whether to be constrained at all. It ships the grammar but gates it
behind a trigger (the tool-call-open token), so the gate starts `Suspended` and
the model generates freely; enforcement engages only when the model actually
opens a call. With thinking on, `auto` also carries the reasoning suspend
delimiter, so two holds are in play at once. A trigger beats a suspend
delimiter, which is what lets a thinking model in `auto` mode reason "no tool is
needed here" and then answer in prose instead of being forced into a call it
does not want.

A channelled surface (Muse Glimmer) is the exception: its `auto` ships no
grammar. Its call section opens on text that no token id names, so no trigger
can hold the gate. A grammar over the free text would also mask the
`<|start|>` and `<|message|>` ids the model opens each message with. MAX
leaves the same turn free outside the section. Every other constrained Muse
request suspends on `<|eom|>`, whatever the reasoning setting, because the
template's generation prompt always ends inside the assistant header.

## Tools and a schema together

You can send both `tools` and a `response_format`. Under `auto` the fold merges
them into one StructuralTag whose top level is an alternation node between the
tool-call envelope (opened immediately, with no trigger) and the schema
(`constrain/fold.rs`), so the model may produce either a tool call or
schema-shaped JSON, and whichever it starts is constrained to completion. This
holds under every [tool-call policy](#tool-call-policy). Under
`force_unconstrained` no grammar holds a tool, so a call is any text between the
format's call markers, its name included. There is no named `start` rule: the
tag is a tree of nodes, not a text grammar.

The merge only means something while both branches are reachable. If
`tool_choice` is `required` or names a function, a call is mandatory and the
schema could never be what the turn produces, so the schema is set aside. And
because a present `response_format` counts as "must produce structure", an
`auto` request that also carries a schema is enforced from the first token (or
suspended for thinking), not left as the free `auto` case.

### Requests the fold rejects

`plan_constraints` refuses these before any grammar is built, in check order:

- `TooManyTools`: more than 512 tools after named-choice narrowing
  (`MAX_TOOLS`), which bounds grammar growth and parser-schema work.
- `RequiredWithoutTools`: `tool_choice: required` with an empty tool list. A
  named choice that matches no tool is refused earlier, where the name is
  checked against the array.
- `MalformedResponseSchema`: a `response_format` schema that is not JSON.
- `AdaptiveReasoningUnsupported`: a forced output with adaptive reasoning whose
  opener is text-delivered and closer is token-delivered. Other adaptive
  channels use an optional reasoning block followed by the mandatory selected
  tool or response schema; skipping reasoning never permits skipping the
  answer. A channelled surface (Muse Glimmer) is exempt: its forced grammar
  needs no prefix because the gate suspends on the reasoning close and the
  matcher starts at the token after it.

`parallel_tool_calls` is a shape decision rather than a rejection: it allows
more than one call only under `auto` or `required` (`required` means at least
one call, not exactly one). A named choice always forces exactly one call.

MAX Serve has no tool-count cap, and mirrored MiniMax-M3.1 traffic carries
requests with 340 to 382 tools. At 382 tools planning takes about 160 ms and
xgrammar compilation about 260 ms on the host (ignored test
`many_tools_compile_cost` in `e2e_minimax_m3_tokens.rs`).

On MiniMax-M3, relaxed planning rewrites unsupported tool-schema constraints
before compilation. If the engine still refuses the grammar before producing
output, the orchestrator retries once with the offered tools' arguments opened
to their declared names and kinds. This uses the same fallback as parameter-tag
surfaces, with `proxy_grammar_tool_schemas_relaxed_total` reporting `opened` and
`engine_retry`, and `proxy_engine_grammar_retries_total` reporting the outcome.
Each relaxation is also logged. Tools promised strict enforcement remain
subject to the policy below; `response_format` is never opened by this retry.

Relaxed planning runs the same compiler-refusal checks on a `response_format`
schema and reports each refused keyword, such as a paired `if`/`then`/`else`.
Under a `_reject_unsupported` [response-format policy](#response-format-policy)
it leaves the schema whole and the orchestrator answers 400 before dispatch,
naming the keyword and where it sits, instead of the engine failing to compile
the grammar. Under a `_best_effort` one, the default included, it drops the
keyword and serves the rest.

## Tool-call policy

The orchestrator's `--tool-call-policy` decides how strictly the grammar holds a
tool call. Unset, it is `default_strict_false_and_best_effort` (see the
[orchestrator README](../../../orchestrator/README.md#tool-calls-and-constrained-output)).
A tool's effective `strict` decides its grammar, under any `tool_choice`, a
named one included:

| Policy                       | `strict: true` | `strict: false` | No `strict` |
|------------------------------|----------------|-----------------|-------------|
| `force_unconstrained`        | none           | none            | none        |
| `force_strict_false`         | envelope       | envelope        | envelope    |
| `force_strict_true_and_*`    | schema         | schema          | schema      |
| `default_strict_false_and_*` | schema         | envelope        | envelope    |
| `default_strict_true_and_*`  | schema         | envelope        | schema      |

- Schema: the tool's parameter schema. Under `_best_effort` a keyword the
  grammar cannot enforce is dropped and served, logged and counted; under
  `_reject_unsupported` the request is refused with a 400.
- Envelope: the call frame and the tool's declared name, with any JSON object
  as its arguments. Nothing of its schema is folded, dropped or reported. On
  MiniMax-M3 the envelope's members carry tags that need not pair, as in the
  grammar MAX builds for a non-strict tool.
- None: no tool-call grammar. Calls are parsed but not constrained, so
  `required` cannot force one. Beside a `response_format` the schema is the
  whole grammar and no call is read.

A call no grammar held to its schema, an envelope or none, still reads its
values by that schema where they fit it, and is never reported partial for
failing it, so its `finish_reason` stays `tool_calls`.

Beside a `response_format`, under `auto` the grammar admits a whole call to any
offered tool, held as the table says, or the JSON, and no free text: the JSON
reads back as content and a call as `tool_calls`. Under `required` or a named
choice the request is served rather than refused: the schema is set aside and
the turn is held to a call from the first token, to the named tool alone for a
named choice. The orchestrator logs a warning and counts the request in
`proxy_grammar_response_format_ignored_total{tool_choice}`. The schema itself is
held as the [response-format policy](#response-format-policy) resolves it, and
under a `force_unconstrained` tool-call policy a call beside it is any text
between the call markers.

Under every policy that holds tools, the MiniMax-M3 grammar admits a call only
to a name the request declares. A strict tool with no parameters takes no
arguments, and a member a call repeats reads back as an array of its values.

## Response-format policy

The orchestrator's `--response-format-policy` decides how strictly the grammar
holds a `response_format`, read against `json_schema.strict`. A `json_schema`
strict under the policy is held to its schema, and any other to any JSON value:

| Policy                       | `strict: true` | `strict: false` | No `strict` |
|------------------------------|----------------|-----------------|-------------|
| `force_unconstrained`        | none           | none            | none        |
| `force_strict_false`         | any JSON       | any JSON        | any JSON    |
| `force_strict_true_and_*`    | schema         | schema          | schema      |
| `default_strict_false_and_*` | schema         | any JSON        | any JSON    |
| `default_strict_true_and_*`  | schema         | any JSON        | schema      |

- Unset, the policy is `default_strict_false_and_best_effort`: a `json_schema`
  is enforced only with `"strict": true`, and a keyword the grammar cannot hold
  is dropped.
- A schema keyword the grammar cannot enforce refuses the request with 400
  under a `_reject_unsupported` policy and is dropped under a `_best_effort`
  one.
- `json_object` is any JSON object under every policy but `force_unconstrained`.
- A dropped keyword is logged and counted in
  `proxy_grammar_keywords_dropped_total{keyword}`, and
  `proxy_output_validations_total` still checks the answer against the declared
  schema.
- Beside tools, `--tool-call-policy` governs the tool branches and
  `--response-format-policy` the JSON branch.

## Getting the answer back

The engine only streams raw token ids; turning them into `tool_calls` is the
orchestrator's job. The parser that does it is `formatspec::parser_for`, built
from the same spec document the grammar was folded from, so what reads the
output and what constrained it cannot disagree about the surface. It classifies
each token as opening, inside, or closing the tool-call span (marked by tokens
48 and 49) and emits parse events, rewriting Gemma's `key:value` argument syntax
(string values wrapped in `<|"|>`, other types bare) into typed JSON, so
`city:<|"|>San Francisco<|"|>` becomes `{"city":"San Francisco"}`.

The parser is stateful, so argument deltas can stream as they arrive rather than
being buffered to the close token.

GLM-5.3 and Hy4-preview share the `glm_xml` argument syntax: a bare function
name, then `<arg_key>K</arg_key><arg_value>V</arg_value>` pairs with string
values bare and other types as JSON. The spec's `glm_xml_dialect` picks the
family. Under `hy_v4`, every marker carries the `:opensource` suffix, the
grammar uses xgrammar's `hy_v4_xml` style, and a value is typed by its
parameter's schema, as MAX Serve's `hy_v4` parser does: without a schema it
stays a string, where GLM reads it as JSON first. Hy4 also wraps a turn's
calls in one `<tool_calls:opensource>` section, whose markers are structure
and never content, and that section's open also ends reasoning.
On output no grammar shaped, whitespace between a key and its value still
reads as a call, where MAX returns the whole turn as content. A padded key
reads as a call in both, but MAX keeps the padding in the key name and
leaves its value text, where Mach trims the key and types the value.

When a call is emitted, `finish_reason` becomes `tool_calls`, unless the
response was truncated, in which case `length` wins.

## Code pointers

- Grammar fold: `formatspec::plan_constraints` over
  `max/python/max/pipelines/architectures/gemma4_modulev3/formatspec.json`;
  rejections in `formatspec/crates/formatspec/src/plan.rs`, the alternation in
  `src/constrain/fold.rs`.
- Span routing, argument conversion and parse events:
  `formatspec::parser_for`; the tool-call markers are declared in the spec
  document rather than in code.
- Engine-side compile / mask / gate: see
  [constrained decoding](constrained-decoding.md#code-pointers).

## Related docs

- [Constrained decoding](constrained-decoding.md)
- [Reasoning](reasoning.md)
- [Orchestrator serving](orchestrator-serving.md)

## Tool-call metrics ownership

The in-tree Rust orchestrator owns API tool-call observations. Mach receives
compiled grammar frames and token IDs, without the original tool inventory or
API parser seed; a constrained grammar is not evidence that a request declared
tools or that its response called one.

The orchestrator `/metrics` endpoint exports these shared instruments for Mach
requests, tagged `engine="mach"` and `model`:

| Prometheus family                 | Observation                                                                                                          |
|-----------------------------------|----------------------------------------------------------------------------------------------------------------------|
| `max_tool_call_requests_total`    | One client request with a nonempty tools array and choice `auto`, `required`, or `named`; includes a `choice` label. |
| `max_tool_call_responses_total`   | One completed API response reporting at least one parsed tool call, independent of the number of calls.              |
| `max_tool_call_tools_per_request` | Original declared tool count over the request counter's population, with the same labels.                            |

Request accounting starts once in the HTTP handler, before translation,
grammar planning, routing, and model-capability admission. A request rejected
later still contributes its original declared inventory, matching MAX Serve's
feature-use boundary before grammar planning. Engine retries and prefill/decode
handoffs do not recount it. Choice `none`, empty
inventories, and schema-only requests contribute no tool-request sample.
Rendered partial calls at a length limit count when the API reports them.
Blocking responses count only when their complete body is accepted for delivery;
streaming responses count after the final SSE frame is accepted. Engine errors
and interrupted client responses do not count as tool responses.

The frontend's Go-compatible exporter omits a repeated `tools` unit token
already present in the instrument name, so its histogram family lacks MAX
Serve's trailing `_tools` suffix while retaining the OTel unit `tools`. These
spellings can change when Mach and MAX Serve adopt one naming scheme. The
orchestrator owns these API observations; the Mach engine's `/metrics` endpoint
continues to expose engine-side telemetry.
