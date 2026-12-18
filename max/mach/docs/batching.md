# Batching model and terminology

To serve many requests at once, the engine runs them through the GPU together,
in a batch, and advances that batch one forward pass at a time. Those two facts
give every request a position on a grid: which request it is (a row) and which
forward pass it is on (a step). Almost every term in the engine is located on
that grid. This page builds it from scratch and defines the vocabulary built on
it.

## Mental model

A GPU is far more efficient doing one large matrix multiply over many sequences
than many small ones over a single sequence. So instead of finishing one request
before starting the next, the engine gathers the active requests and advances
them together, one forward pass at a time.

Two axes describe everything that happens:

- **rows**: one per active request. This is the batch axis, how many sequences
  are being worked on right now.
- **steps**: one per forward pass. This is the time axis; each step pushes the
  whole batch forward.

"Continuous" batching means the two axes are not locked together. Requests
arrive and finish at different times, so rows come and go independently: when
one request finishes, its row is immediately reused by a newly admitted request,
without pausing the others.

Here is the grid for four requests over three steps:

```text
                  step t          step t+1        step t+2
               ┌──────────────┬──────────────┬──────────────┐
 row 0 (req A) │ tok          │ tok          │ tok          │  decode: 1 tok/row/step
 row 1 (req B) │ tok          │ tok          │ <EOS>        │  finishes; frees its row
 row 2 (req C) │ prompt…(N)   │ tok          │ tok          │  prefill row: N tokens at t
 row 3 (req D) │              │ prompt…(N)   │ tok          │  admitted at t+1
               └──────────────┴──────────────┴──────────────┘
                 rows = sequences (batch axis)   steps = forward passes (time axis)
```

Reading across: request A decodes one token every step. Request B decodes, then
emits the end token at step t+2 and finishes, freeing its row. Request C spends
its first step processing its whole prompt at once, then decodes like the
others. Request D arrives a step late, so its row is empty at step t and starts
at t+1. The rest of this page defines each term precisely, then adds the extra
structure that speculative decoding introduces inside a single cell of this
grid.

## Rows

A **row** is one active request's slot in the batch. `ReadyBatch.sequences`
holds one `SequenceInfo` per row, tied to one `RequestId`. Because batching is
continuous, a finished request's slot is reused by a newly admitted prefill
without stopping the others.

Each row carries its own state for the step: its tokens, its grammar parser and
gate state, its token mask, its KV pages, its sampling parameters, and (under
speculative decoding) its draft tokens (each is defined below or in the linked
constrained-decoding, reasoning, and KV-cache docs). Sampling is per request:
temperature, top-k, top-p, and seed arrive on the gRPC request, resolve against
the engine's `SamplerConfig` defaults (`SamplerOverrides::resolve`), and ride
each row's `SequenceInfo.sampling`, so rows in one batch can sample
differently. With speculative decoding on, admission takes a non-greedy
request on an artifact whose `speculative` section records
`acceptance_mode: stochastic`, which samples every row from its own seed.

## Steps

A **step** is one forward pass. The usual sense is a decode step: one pass that
advances every decode row by one token.

There is also a coarser sense, `Engine::step`: one full
`construct_batch → execute → advance` cycle. When this page says "step" without
qualification it means a decode step.

## Prefill and decode

A request's forward passes come in two kinds. **Prefill** is the first pass over
the prompt: the row carries many tokens (the whole prompt, or a chunk of it)
and, once the whole prompt is processed, emits the first generated token (an
intermediate chunk emits nothing). **Decode** is every pass after that: the row
carries one token and emits one.

A batch is prefill-only, decode-only, or mixed. Mixing prefill and decode rows
in the same batch needs *in-flight batching* (see [scheduling](scheduling.md));
that is a scheduling mode, distinct from the `in_flight` set defined later. In
the grid above, request C's first cell is a prefill; every other filled cell is
a decode.

On a vision-serving engine, prefill rows are also where images enter: a batch
whose prefilling rows carry images gets `ReadyBatch::vision` (the encoded
image embeddings plus their scatter positions into the flat token layout).
Decode rows never carry vision inputs — see
[multimodal serving](multimodal.md).

## Ragged token layout

Because a prefill row carries many tokens and a decode row carries one, the rows
in a batch have different token counts. They are ragged. A batch therefore
stores its tokens as one flat `tokens` array plus a `row_offsets` array of
length `batch_size + 1`: a packed ragged (jagged) layout. `row_offsets` is the
same row-pointer idea CSR uses for sparse matrices, but this is a dense 1-D
token packing, not a sparse matrix (there is no column-index array). Row `i`'s
tokens are the slice `tokens[row_offsets[i] .. row_offsets[i+1]]`:

```text
 sequences:   [ row0 ][ row1 ][      row2 (prefill chunk)      ]
 tokens:        t0      t1      t2  t3  t4  t5  t6
 row_offsets:  0       1       2                              7
```

Here rows 0 and 1 are decode rows (one token each) and row 2 is a prefill chunk
of five tokens, so the offsets `0, 1, 2, 7` mark where each row's tokens begin
and end in the flat array.

## The (row, step) unit

The reason rows and steps matter as a *pair* is that most decisions are made per
row per step, not once per request. Grammar gating is the clearest example. A
single row can be `Suspended` (reasoning freely, no mask) at one step and
`Enforcing` (grammar-masked) at a later step, once it emits the thought-close
token. This is think-then-constrain, covered in full under
[reasoning](reasoning.md):

```text
 row's gate over steps:
   step:   1     2     3     4      5     6     7
   phase:  Susp  Susp  Susp  [101]  Enf   Enf   Enf
                             └ thought-close flips the gate
   mask:   —     —     —      —     m5    m6    m7   (a mask is valid for the NEXT token only)
```

Reading across: the row reasons unmasked for three steps, emits the
thought-close token (101) at step 4, and is grammar-masked from step 5 on.

That last note drives a real constraint. A grammar mask is valid only for the
very next token, so a grammar-`Enforcing` row on the ordinary decode path (not
the speculative path introduced in the next section) samples one masked token
a step. See
[constrained decoding](constrained-decoding.md) for the masking mechanism.

## Speculative decoding adds a third axis

Speculative decoding runs a cheap draft ahead of the full target model to guess
several tokens at once, so a single step can commit more than one token. That
adds structure inside one cell of the grid: a draft step proposes `k` tokens
ahead (`k` is `--num-speculative-tokens`), and the target model verifies them
all in one fused pass. That pass covers `k + 1` **positions**: the `k` drafts
plus one bonus position. `num_accepted` is how many of a row's drafts the verify
accepted, so a row commits `num_accepted + 1` tokens in that step. Every
decode's `ExecutionResult.sampled_tokens[i]` is a list: standard decode fills it
with one token, and a spec step can fill it with `num_accepted + 1`.

```text
 one spec step for row i (k = 3):
   position:     0      1      2           3 (bonus)
   draft:        d0     d1     d2          —
   verify mask:  m0     m1     m2          m3
   accepted?     ✓      ✓      ✗           (discarded)
   committed:    d0     d1     next_tok                → 2 + 1 = 3 tokens this step
```

Reading across: the draft proposed d0, d1, d2; verify accepted the first two and
rejected d2, so the row commits d0, d1, and `next_tok`, the recovery token
sampled at the rejection position. Three tokens from one pass. The bonus token
at position 3 is committed only when all `k` drafts are accepted; on a rejection
it is discarded. (The per-position verify masks are row `i` of the masks the
step's gate publishes, one `[vocab]` row per position, normally `k + 1`. If a
grammar completes early, the row ends with an empty mask at that boundary.)

Two similar-looking quantities are deliberately kept distinct on a spec batch,
and confusing them is a common bug:

- the draft carrier width is `k` (how many tokens the draft model proposes).
- the KV reserve width is `k + 1` (the most tokens a single step can commit),
  plus the drafter's reach; see
  [decode-time growth](kv-scheduling.md#decode-time-growth).

Under [mixed verify](speculative-decoding.md#in-flight-batching--spec) a
prompt row carries `k` MAGIC drafts after its chunk, so its query is
`chunk + k` wide and it commits one token.

The full speculative-decoding mechanism is on the
[speculative decoding](speculative-decoding.md) page.

## Adjacent terms

A few more terms that come up around batching and the speculative path:

- **in_flight**: the set of requests already dispatched and awaiting results.
  They are excluded from the next batch so the base pipeline never
  double-schedules a request (overlap deliberately re-dispatches them; see
  [overlap scheduling](overlap-scheduling.md)).
- **flow-back**: the `spec_next_draft_tokens` a spec step returns, seeded into
  the next step's drafts for that row.
- **engagement rate**: the fraction of decode batches that attempt spec.
- **accepted per row**: the mean `num_accepted` per spec decode row (the
  benchmark reports it as `avg_accepted_len`).

## Related docs

- [Scheduling](scheduling.md)
- [KV cache](kv-cache.md)
- [Speculative decoding](speculative-decoding.md)
- [Constrained decoding](constrained-decoding.md)
- [Multimodal serving](multimodal.md)
- [Reasoning](reasoning.md)
