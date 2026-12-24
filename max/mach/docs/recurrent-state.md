# Recurrent state pools and checkpoints

A hybrid model keeps recurrent layers alongside its paged-KV attention layers.
Their per-request state lives in coupled **recurrent leaves** of the unified KV
pool, one little page per request per leaf, and the checkpoints of it (rungs)
are cached pages in the same leaves. This page owns that state and the rung
lifecycle that lets a hybrid model reuse a KV prefix. For the pool itself, see
[KV cache](kv-cache.md).

## State pools

A hybrid model's recurrent layers hold one fixed-size state per request rather
than a growing page list: a slot costs the same at one token as at max context
and cannot be rebuilt from page hashes. The artifact's `kv_cache` record
declares each kind of state as a recurrent region with its own pool leaf: a conv
and state pool is two `Recurrent` leaves, `rec.conv` and `rec.state`, and a
recurrence of another shape declares its leaves one by one, each named
`rec.<id>` (see [Graph input layout](#graph-input-layout)). Either way the
leaves are **coupled**: allocated, published, evicted and offloaded together,
with each leaf's own dtype. There is no separate state-slot allocator, no
separate device buffer and no flat memory tax: the leaves draw from the same
arena as the KV leaves, so a recurrent page competes with KV on value and any
huge page can be retyped between them. Qwen3.8-27B was the first model to
declare a pool (48 gated-DeltaNet layers alongside 16 paged-KV layers); it
serves from a `max export` artifact, which records its pool. Prefix caching and
speculative decoding serve over the pool: an artifact restores rungs when its
export records prefix caching on (see
[Rungs: checkpoints as cached pages](#rungs-checkpoints-as-cached-pages)), and a
fused spec graph carries the pool and rewinds it after verify. Graph capture
serves too: the captured decode graph stages the pool's row ids the same way at
every device count. The TP graph splits the pools by head, so each device count
is a separate graph; [State-pool capture parity](state-pool-capture-parity.md)
is how to check one and records the counts measured. Under tensor parallelism
the pools follow the head split like `kv_blocks` does: each device holds its own
heads' share of every pool, as [Graph input layout](#graph-input-layout) lays
out. The region records each device's row shape.

Recurrent leaves are sized by the same planner as every other leaf: the huge
page is the LCM of all leaf pages, so the conv and state pages share it with the
KV pages (Qwen3.8-27B at TP1: `H` = 720 MiB, `g0.full` 45, `rec.conv` 256,
`rec.state` 10 little pages per huge page). Admission prices one live page per
coupled leaf, plus a successor page while prefix caching is on. See
[Arena and geometry](kv-cache.md#arena-and-geometry).

A recurrent row is `[num_heads, head_dim, state_dim]`. Gated-DeltaNet and KDA
keep a square per-head state (`state_dim == head_dim`). Mamba-2
(Nemotron-3.5-Lightning) keeps
`[heads, mamba_head_dim, ssm_state_size]`, so its rows are `[64, 64, 128]` at
TP1.

A model whose only cross-step state is a short convolution (LFM3) declares a
**conv-only** pool: zero recurrent geometry, one `rec.conv` leaf and no
`rec.state`. The lone leaf is uncoupled, since a couple
has at least two members, and it is zeroed, published as rungs, restored and
evicted on its own. A conv-only pool declares no ring, which rides a
recurrence it does not have.

### Graph input layout

The graph takes the state in the pooled form: the cache
tree's recurrent child, flattened to one run. Per device, each recurrent leaf
in graph order contributes its pool, the leaf view
`[(1 + M) * ratio_l * num_layers, row shape]`, then its own
`[num_layers, batch]` row-id table, and a row is
`page_id * num_layers + layer` over that leaf's own layer count. Each table is
built per step from the request's own live page, never from its batch
position, and leaves never share one, because their little page ids differ.
The run differs only in which leaves it holds:

- A conv-only pool: one leaf, its `rec.conv`. LFM3's single
  recurrent-state region `lfm3/conv`, rows `[hidden_size, L_cache - 1]` in
  bf16: two slots per device.
- A conv and state pool: two leaves, the conv pool and the recurrent pool: four
  inputs per device.
- Declared leaves: any number of leaves the artifact lists one by one, for a
  recurrence that is not a conv and state pair: each has MAX's leaf id, its
  own layer count, row shape and dtype.

A pipeline artifact's recurrent leaves come from its `kv_cache` record, and
`engine-executor` serves its spec graph over them, as
[speculative decoding](speculative-decoding.md#serving-from-a-pipeline-artifact)
describes: Qwen3.8-Flash-Next serves MTP that way.

A fused spec graph can roll its recurrent state back through a verify ring
rather than snapshot shadows: the verify records each verified token's update
in the ring and never writes the live pools, and once the accepted count is
known the accepted records are folded into the live recurrent pool. A verify
ring is a `rec.ring` `Scratch` leaf with the same lifecycle; no recurrent
speculative buffer is left outside the arena. Kimi K3's DSpark artifact rolls
back this way ([Kimi K3](models/kimi-k3.md#dspark)).

## Rungs: checkpoints as cached pages

A KV page is content-addressed, so a repeat prompt skips recomputing it. A
recurrent layer's state is one fixed-size value that exists only for the live
page that produced it. A hybrid model therefore reuses a KV prefix **only where
its recurrent state was kept**: a checkpoint, called a **rung**. A rung is an
ordinary immutable cached little page in each coupled recurrent leaf, published
under the chain key of its page boundary. The pool lives in
`engine-kv::pool::recurrent`.

A pipeline artifact restores rungs whenever its export records prefix caching
on, as Kimi K3's does ([Kimi K3](models/kimi-k3.md#state-and-kv)).

### The page-aligned boundary

One `cache_length` per sequence serves every layer, so a rung's token position
must EQUAL the granted KV prefix length, and KV hits are whole pages. A rung
records a depth in **pages**, and the recurrent leaves accept an endpoint only
if a rung sits at exactly that depth (or the depth is 0, the zero state). Deeper
would skip tokens the recurrence never consumed, shallower would consume them
twice. The joint hit is a fixed point over all leaves (see
[KV cache](kv-prefix-cache.md#joint-hits-across-leaves)), so it lands exactly on
a rung.

### Lifecycle

1. **Fresh request.** `admit` allocates the live pair (conv and state) and the
   step carries `Zero` ops for them before the first forward. It prices a
   **successor** pair in the admission demand but takes it lazily.
2. **Restore.** A hit lands on a rung at depth `e`. `admit` allocates the live
   pair and the step carries `Copy(rung -> live)` before the first forward. The
   rung stays shared and immutable.
3. **Chunking.** A rung publishes only where a forward ends, and a prefill
   feeds many tokens in ONE forward, stepping *over* the boundaries inside
   it. `chunk_hint(id, want_end)` therefore cuts a prefill chunk once, at the
   last page boundary of a prompt that does not end on one, so the forward
   ends on the prompt-end boundary (as main's
   `clamp_prefill_to_state_boundary` did). The sub-page tail runs in the next
   step, batched with other requests' tails. A page-aligned prompt is never
   cut: its rung is its full depth. Ladder rungs never cut a chunk; one
   publishes only when a forward happens to end on it. A plan whose graph
   writes checkpoints inside a forward skips this cut (see
   [In-forward checkpoints](#in-forward-checkpoints)).
4. **Publish, as a stamp/retire machine.** Under overlap, forward `N + 1` is
   stamped before `N` retires, so a rung cannot be published at stamp time.
   - *Stamp of forward `k`* (step build). If its end depth lands on a due page
     boundary, the request takes its successor pair now. If that allocation
     fails even after eviction,
     **the rung is skipped and nothing is preempted**; the live pages keep being
     written. Otherwise `k` writes the live pair `A` and the request records a
     pending rung.
   - *Stamp of `k + 1`*, possibly before `k` retires, redirects the live pair to
     the successor `B` and queues `Copy(A -> B)`, ordered on the compute stream
     after `k` and before `k + 1`. `A` is no longer written by anyone.
   - *Retire of `k`* (`commit(.., Retired { forward })`, after the forward
     retires). If `k` succeeded and the pairing invariant holds, `A` is
     **published** under the chain key of its depth with no copy and becomes an
     immutable shared cached page; otherwise `A` is released.
   - A stamped forward always runs: a launch error exits the engine rather
     than rolling the step back, so a pending rung never has to be undone.
     Recurrent pages a request gives up are still leased, because a retyped
     huge page must not be overwritten by a late forward.
5. **Terminal rung.** At release or preemption, a rung is published at the
   deepest boundary of the **retired** depth when the live state sits on one. A
   forward still in flight never contributes to it.

**Pairing invariant.** A rung is published only if the full leaves have
committed at least `depth` pages; otherwise it is released.

### In-forward checkpoints

The cut at the prompt-end boundary costs a forward of its own, about 2.8 ms
of TTFT on every GLM-5.3-Flash prompt. Where the graph writes the recurrent
state at page boundaries inside a prefill forward, the engine lands those
rungs without the cut.

This mechanism is temporary. The per-region checkpoint mode below exists only
while recurrent-state kernels move to writing checkpoints inside the forward.
Once every one of them does, the mode goes away together with the
page-boundary cut.

- **Declaration.** Each region of a recurrent cache in the artifact declares
  `checkpoint`: `{"written": {"granularity": G}}` when every graph path that
  runs a prompt row writes the state at offsets that are multiples of `G`,
  `"empty_at_page_boundary"` for a state that a page boundary empties (a
  zeroed page is its checkpoint), or `"none"`. The cache declares
  `checkpoint_slots`, the `C` of its `checkpoint_tokens` (`[batch, C]`
  int32) and each written leaf's `checkpoint_row_ids` (`[layers, batch, C]`)
  inputs; it is 0 when no region is written. Both fields are required.
- **Boot checks.** The engine refuses a recurrent group that mixes `written`
  and `none` leaves, a plan in which some groups write and others do not, a
  page size that is not a multiple of each written region's `G`, and slots
  that disagree with the regions (0 with a written region, or more than 0
  without one).
- **Stamp.** For a prefill forward whose start is a multiple of the written
  leaves' granularity (their least common multiple, which divides the page),
  the branch point and the prompt-end boundary strictly inside it each get a
  fresh page per leaf, recorded as a pending in-forward rung. With more due
  than `C`, the prompt end comes first. The pool zeroes the page of an
  `empty_at_page_boundary` leaf and the graph writes the others. A rung that
  finds no free page even after eviction is skipped
  (`rungs_in_forward_skipped`); nothing is preempted.
- **Chunks.** `chunk_hint` ends a chunk short of the prompt end on a page
  boundary, so the next one starts on one too; it never cuts for a rung.
- **Retire.** The forward's retire publishes its in-forward rungs like any
  rung. A preempt or cancel frees their pages with the request's lease.
- **Fallback.** A prefill forward whose start is off that granularity, such
  as a resume from an exact-end tail under GLM-5.3-Flash's `G = 32`, keeps the
  cut. At `G = 1` (Inkling's conv rings, Nemotron-H's Mamba-2 leaves) every
  start qualifies. The `in_forward_cut_fallbacks` event counts such forwards
  with a rung due.
- **Admission pricing.** Admission prices `1 + C` pages per recurrent leaf
  (the live page and one per slot, which the successor shares). This is
  pricing, not a reservation: overlapped forwards can hold more at once,
  and a rung that then finds no page is skipped.

GLM-5.3-Flash declares its KDA conv (`G = 1`) and recurrent (`G = 32`) leaves
`written`, with `C = 2`, where every prompt path writes them: no pipeline
stage, a page that is a multiple of 32 tokens, the `"safe"` gate, a float32
pool, and either the SM100 prefill at its head counts or, without
speculation, the gfx950 chunk pipeline. Its indexer tail ring is always
`empty_at_page_boundary`. Kimi K3 declares the same two leaves the same way
(`G = 1` and `G = 32`, `C = 2`) without speculation on gfx950, with no
pipeline stage, the `"safe"` gate, 128-wide heads, a float32 recurrent pool
and a page that is a multiple of 32 tokens. Its plain forward runs
`kda_decode_checkpoint`, which writes the state on each arm it routes a batch
to (the gfx950 chunk pipeline and the token-serial kernel), and the conv
writes its bf16 window. Under
DSpark its prompt rows run the verify ops, which write none, so a speculative
Kimi K3 export declares `none`. Elsewhere the KDA leaves are `none` and the
engine cuts as before.

Qwen3.5 (`qwen3_5_modulev3`) declares its gated-DeltaNet conv (`G = 1`) and
recurrent (`G = 16`) leaves `written`, with `C = 2`, where every prompt path
writes them: no pipeline stage, a page that is a multiple of 16 tokens, no
per-row verify, and either the SM100 chunk path with a bf16 pool at head dims
the bt16 chain serves (and, with speculation, that `kda_chunk_rows` serves),
or, without speculation, any path off it. Elsewhere the leaves are `none` and
the engine cuts as before. On SM100 a prompt row's recurrence runs the bt16
chain of `kda_chunk` (or of `kda_chunk_rows` for a verify's prompt rows),
which writes the state at its 16-token chunk ends; the verify conv writes
the prompt rows' windows. Elsewhere the token-serial
`gated_delta_recurrence_fwd` writes the state at any token. A speculative
graph off SM100 runs its prompt rows through verify rings that write none,
which is why it keeps the cut. The bt16 chain and
`gated_delta_recurrence_fwd` both walk on from the stored (rounded) state,
so a hit reproduces the forward that wrote it. The checkpoint ops, and each
layer's read of its row of the tables, run only in steps that carry a prompt
row, so decode and pure verify steps launch what they did before.

Inkling and Inkling 2 declare every short-conv leaf `written` at `G = 1`,
`C = 2`, with or without a drafter. Their conv state is a ring indexed by
position, so the state after a row's first `t` tokens is just the inputs at
the `ring_len` positions before `t`: those inside the chunk come from the
op's input, the rest from the row's ring, read by the thread that commits
them before it overwrites them. Every op a row runs through (`short_conv_ring`,
Inkling's fused Q/K-norm + conv prologue and Inkling 2's fused K/V prologue)
covers decode, prefill, mixed and verify rows in one launch, so a verify
batch's prompt rows write their checkpoints too.

Nemotron-H declares both Mamba-2 leaves `written` at `G = 1`, `C = 2`, with or
without a drafter. Each op writes the state after token `t` of a prompt row:

- **Conv**: copies the window ending at `t`.
- **Serial SSD scan**: scans the row in segments that end at its checkpoints,
  and stores the state at each segment end like a final state.
- **Chunked SSD scan, `t` at a chunk end**: stores the state entering chunk
  `t / 256`.
- **Chunked SSD scan, `t` inside a chunk**: adds a slot for the partial chunk
  `[t - t % 256, t)` to its chunk table (state only, no output). It starts from
  the state entering chunk `t / 256` and advances it over those tokens, exactly
  as a forward that stops at `t` computes its last chunk.
- **Mixed verify batches**: the prompt rows write their checkpoints too, so
  DSpark exports keep them. Decode and verify rows take none.

The checkpoint is bit for bit the final state of a forward cut at `t` on the
same algorithm, and no output or final state changes.

### Rung policy

There are no checkpoint flags. Rungs are cached pages that compete in eviction,
so the policy only decides which boundaries are worth a copy:

- **Prompt end**: the deepest page boundary strictly below `prompt_len`, so an
  identical resubmission (capped by the "no 100% hit" rule) lands exactly on it.
  Always published, and it demotes shallower rungs of the same chain to the
  `Demoted` bucket, except at a branch point: a rung whose entry has more than
  one child is what the other branch through it resumes from, such as a shared
  system prompt's.
- **Aligned prompt end**: when the prompt ends exactly on a page boundary, a
  rung at its full depth as well, so the next turn of a conversation hits every
  page of the prompt instead of one page short. It demotes nothing.
- **Terminal rung**: as above; it demotes nothing, because it may sit in
  generated tokens that a chat client re-renders differently on the next turn.
- **Decode rungs**: a non-speculative decode step that fills a page publishes
  a rung there, so the next turn of a conversation resumes inside the reply
  (main snapshots every decode boundary and publishes the deepest at
  termination). A deeper decode rung demotes the request's shallower rungs
  past the prompt's own pages (except the anchors). A speculative row's
  stamped end is its query width, not the depth its recurrence consumed, so
  it publishes nothing — not at stamp, and not as a terminal rung at
  release.
- **Ladder rungs** every `R` pages, with `R` derived as
  `max(1, ceil(rec_bytes / full_bytes))`, where `rec_bytes` is the target
  recurrent leaves' page bytes and `full_bytes` the target full leaves' page
  bytes: a rung costs no more than the KV it makes reusable. Qwen3.8-27B
  (bf16) derives `R = 5` pages. A plan that also has a
  cached window leaf uses one **checkpoint period** `C` for both instead: a hit
  needs a rung and the window ending at the same depth, so its ladder rungs sit
  on the window anchor stride (`Engine::checkpoint_period`), and a plan without
  one uses `C = R`. Anchor rungs at multiples of `4C` are never demoted, so a
  branch that diverges inside the prefix still restores there.
- **Superseded prompt end**: a finished request that decoded past its prompt
  left a deeper checkpoint, its terminal rung and window, which the next turn
  resumes from when it sends the generated tokens back exactly. Where the
  chain does not branch, its prompt-end rungs go `Demoted`: still a hit for a
  resubmission or a harness that rewrites history, but evicted first. A
  prompt checkpoint the request was long enough to hold stays `Default`
  instead (see [prompt checkpoint holds](#prompt-checkpoint-holds)).
- **Branch point**: when a partial hit leaves a cached path that another
  branch already continues past, anywhere past the hit, a rung at the
  divergence depth, so the next request branching there resumes (see
  [branch-point checkpoints](kv-prefix-cache.md#branch-point-checkpoints)). The
  prefill chunk is cut there so the rung lands. It demotes nothing.

### Prompt checkpoint holds

The next turn of a conversation resumes at or just below the previous
prompt's end, so the rung there, the **prompt checkpoint**, is worth more than
any other while its request runs. Yet the request lets go of it once the next
forward moves its live state on, and a long decode can see it evicted: the
next turn then falls back to a rung several pages lower, or misses. So the
request *holds* it (`engine-kv::pool::hold`):

- **What.** The rung at `prompt_len / page` pages
  (`Engine::prompt_checkpoint_pages`: the boundary `chunk_hint` cuts the
  prefill at, or the whole prompt when it ends on a page boundary): its page
  in every leaf of every recurrent group. On a plan with shared window
  leaves, also the window pages ending there, as the request's window slides
  past them (see [Sliding-window KV](kv-sliding-window.md)). A hold adds no
  forward and moves no cut.
- **How.** Where the request would release one of those published pages
  (`Engine::is_checkpoint_page`), it keeps the reference instead, counted in
  the page's `holds`, so eviction cannot take the page. Requests that share
  the page (parallel samples, retries, a fan-out over one prompt) each hold
  it. At release, preemption or cancel the held pages join the request's
  lease, which releases them with its chain, deepest first, so they age with
  the chain. A finish does not demote a hold-eligible prompt checkpoint as
  superseded by the reply's deeper rung: a next turn whose history drops or
  rewrites the reply (a reasoning model's history, a regenerate) resumes at
  the prompt end, not past the reply. A tier save's pin (a write-through
  rung) does not stop a hold; a page a compaction drain is moving is never
  newly held, since the hold would stall the move's switch.
- **When.** Only while the checkpoint is small next to the prompt's KV: a
  prompt of at least `hold_min_pages` pages, which is `HOLD_SHARE` (4) times
  the checkpoint's bytes divided by the bytes of one full-attention page,
  rounded up. The checkpoint is a rung's page in every cached recurrent leaf
  plus the window pages of every shared window leaf. Qwen3.8-27B, whose rung
  weighs about 5 pages of full-attention KV, holds from about 19 pages.
- **Priced exactly.** Every fit check (admission, `can_satisfy`, the step
  plan, grows, a rung's successor pages, compaction's ask, the usage gauges)
  prices the pool as it would be with the holds dropped: a page only holds
  reference (`refcnt == holds`) counts as cached, and the pool keeps that
  count per huge page. An allocation that needs more than the pool has as it
  stands drops holds first, one request's at a time, the oldest whose pages
  bring it closer to fitting, else the oldest, until it fits
  (`Engine::room_for`). So a hold never refuses, delays or shrinks an
  allocation the same pool without holds would grant. The dropped pages
  rejoin the cache at the evict-first end, stamped as of the hold's start. A
  request whose hold gave way holds nothing more: holding again would pin the
  pages the pool just needed.
- **Not free.** A hold outranks cached pages: while it lasts, an allocation
  evicts other requests' cached prefixes first, so holds can shorten their
  hits. `HOLD_SHARE` bounds that to a quarter of what the holding request
  pins anyway. A compaction drain drops the whole hold of each request with
  a held page in the huge page it empties, once it has begun, rather than
  copying the pages, so a coupled rung is never left half held; it skips a
  huge page whose only active pages are held, which is already supply.
  `/reset_prefix_cache` drops every hold.
- **Telemetry.** `max.kv.held_pages` (gauge), and `max.kv.events` with
  `checkpoint_holds`, `checkpoint_holds_given_way`,
  `checkpoint_hold_hits` (admissions whose hit was the first to claim a page
  a hold kept; tracked per page, so a hit on part of a held window counts)
  and `hold_eligible_admits` (admissions whose prompt is long enough to
  hold). Restores split by why the rung was published, as
  `rungs_restored_<kind>` (see
  [metrics reference](metrics-reference.md)).

A rung sits in the `Default` bucket like KV. A rung whose KV prefix dies moves
to `Dead` through lost-prefix demotion (see
[KV cache](kv-prefix-cache.md#eviction)), and a pinned rung is never evicted: a
restore it owes has not read the page yet.

### Cost and capacity

With prefix caching on, a request holds two pages per coupled leaf (live plus
successor), so live-state bytes double. For Qwen3.8-27B that is about 150 MiB
per running request at FP8 KV. It is priced in the admission demand and in the
boot fit check, so it moves concurrency; the successor page itself is taken
lazily when a rung is first due. The rungs themselves cost nothing extra to
size: they are cached pages that any leaf can evict or retype, in place of a
fixed checkpoint-slot count. A boot that cannot hold one maximum-length request
(including a live pair, a successor and its scratch pages) is refused, or, on a
pipeline artifact, serves the longest length it can hold.

### Limits

- **Depth granularity.** Rungs sit on page boundaries. A finished request that
  ends inside a page also leaves an **exact-end tail** (on for plans with
  recurrent state, off for full/SWA-only plans): its partial page for every
  attention leaf and its recurrent state at the committed depth, cached as one
  entry under its last full page (`pool/tail.rs`). The next turn, when it
  carries those tokens, resumes at the previous turn's last committed token:
  it copies the partial page into its own page and restores the state. Each
  parent page holds one tail slot, so admission pays one index probe and one
  content-hash check. Where no tail serves (a shared prefix, a different
  continuation, an evicted tail), reuse lands on the page boundary at or below
  the previous turn's end, so up to `page_size - 1` tokens are recomputed.
- **The extra prefill forward.** The boundary split costs one sub-page forward
  per prefill. Committing a partial tail page (with copy-on-write for the shared
  page) would remove both that forward and the sub-page loss, at the price of a
  new commit convention.
- **Speculative decoding.** A spec row advances by 1..K+1 tokens per step and
  can step over a page boundary without landing on it; its stamped end is the
  row's draft-widened query, not the depth the recurrence consumed (a verify
  row commits only its accepted prefix). No rung comes from a speculative
  stamp, and no terminal rung publishes when the request's last retired stamp
  speculated. The reply's end is still checkpointed as an exact-end tail: when
  a retire drains a speculative last stamp it records the committed depth
  (`RecState::spec_retired_tokens`), which is what the state consumed. A
  window the scheduler cuts after the device fed it (a stop token or the
  output cap) leaves the state past the committed tokens; the scheduler
  reports those tokens (`UnifiedKvCache::consumed_past_commit`), and at
  release the tail takes them when they stay inside its page, else no tail
  publishes.
  A stop token accepted as a draft is carried by the next prompt; drafts
  accepted past it are not, so that tail misses its content check. A prompt
  row in a verify batch is stamped
  non-speculatively and its drafts come off in the stamp through
  `discarded_tail`, so its chunk end is a real depth and publishes like any
  other prefill forward. A row that leaves speculation for a step — a
  context step's decode row (its batch's verify width resolved to 0) —
  is stamped non-speculatively and consumed exactly its query, so the
  boundary it lands on is a real depth and publishes. A preempted spec
  request recomputes back to its prompt-end or last prefill rung, generated
  tokens included. This costs snapshot depth, not correctness;
  checkpointing decode-produced boundaries under speculation, or a tail at
  the committed depth when drafts ran past a stop, needs the verify ring's
  per-position record (V2).
- **External (dKV) tier.** By default rungs are never saved to or loaded from
  dKV, and recurrent leaves get no dKV connector, so a hybrid's joint hit may
  take attention pages from dKV only up to a depth where a rung is resident on
  the device. `--dkv-recurrent-state` gives the recurrent leaves dKV groups: the
  prompt's ladder rungs write through, a request's deepest rung in generated
  tokens and its prompt-end rung, unless superseded, are saved at release, and a
  hit restores a rung from dKV as the host tier's does. A rung block is tens of
  MB, so it needs a dKV that pages the tenant. See
  [dKV](dkv.md#windowed-and-recurrent-leaves).
- **Disaggregation.** A prefill/decode hand-off carries the live state-pool
  rows alongside paged KV. It does not carry cached rungs or speculative
  verify scratch. A pipeline import carries the live rows too when the
  stages hold them (GLM-5.3-Flash), each stage's layers of each row scattered
  into the decoder's, and refuses a recurrent decoder otherwise. With
  `--disagg-import-reuse` an import still reuses the decoder's resident paged
  prefix: the live rows it carries are the state after the whole imported
  prompt, so its hit need not end on a rung and claims none, and the import
  publishes no rung for a depth the transfer wrote (see
  [disaggregation](internal/disaggregation.md#which-pages-move)). A host/disk
  tier that serves the import loads only its paged pages: no rung is asked
  for, loaded or restored, and the live rows keep the imported depth.
- **`/reset_prefix_cache`.** Drops every prompt checkpoint hold, then every
  cached page no request references, rungs included; what a running request
  references stays published.

## Telemetry

Rung activity reports through `max.kv.events{event}` (`rungs_published`,
`rungs_restored`, `rungs_evicted`); the per-leaf page counts and evictions are
`max.kv.leaf_pages{leaf,state}` and `max.kv.evictions{leaf,bucket}`. The
prefix cache's own counters are under
[Prefix-cache counters](kv-cache.md#prefix-cache-counters). For a hybrid model
the restore count *is* the prefix-hit count: it reuses no KV prefix without a
rung. A growing `rungs_evicted` against flat `rungs_published` means the pool is
evicting live conversations' rungs to make room. The `max.generate` span and
the `generate: metrics` log line carry each request's `cached_tokens` /
`computed_tokens` prefill split. The `max.cache.state_checkpoint_*` instruments
no longer exist.

## Related docs

- [KV cache](kv-cache.md)
- [Scheduling](scheduling.md)
- [GPU memory](gpu-memory.md)
- [Speculative decoding](speculative-decoding.md)
- [dKV external KV cache tier](dkv.md)
