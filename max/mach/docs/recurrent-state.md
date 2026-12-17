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
and cannot be rebuilt from page hashes. A conv and state pool
(`ModelParams::state_pool` geometry) becomes two `Recurrent` leaves, `rec.conv`
and `rec.state`. A recurrence of
another shape declares its leaves one by one in `ModelParams::recurrent_leaves`
instead, each named `rec.<id>` (see `PooledLeaves` in
[Graph input layout](#graph-input-layout)). Either way the leaves are
**coupled**: allocated, published, evicted and offloaded together, with each
leaf's own dtype. There is no separate state-slot allocator, no separate device
buffer and no flat memory tax: the leaves draw from the same arena as the KV
leaves, so a recurrent page competes with KV on value and any huge page can be
retyped between them.
Qwen3.8-27B was the first model to declare a pool (48 gated-DeltaNet layers
alongside 16 paged-KV layers); it now serves from a `max export` artifact,
which records its pool. Prefix caching and
speculative decoding are each gated on their own per-model registry capability
rather than refused for any pooled model: `state_prefix_match` asserts the
declared pool is the whole recurrence, so copying it is a complete checkpoint
(see [Rungs: checkpoints as cached pages](#rungs-checkpoints-as-cached-pages)),
`spec_state_rollback` that the fused spec graph carries the pool and rewinds it
after verify. Graph capture is not gated: the captured decode graph stages the
pool's row ids the same way at every device count. The TP graph splits the pools
by head, so each device count is a separate graph;
[State-pool capture parity](state-pool-capture-parity.md) is how to check one
and records the counts measured. Under tensor parallelism the pools follow the
head split like `kv_blocks` does — see
[Device-major slot layout](kv-wiring.md#device-major-slot-layout). A declared
leaf splits on its own `tp_split_axis`, or every device holds the whole row.
Speculative decoding is refused for declared leaves: no spec path wires them.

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
**conv-only** pool (`StatePoolConfig::conv_only`): no recurrent geometry, one
`rec.conv` leaf and no `rec.state`. The lone leaf is uncoupled, since a couple
has at least two members, and it is zeroed, published as rungs, restored and
evicted on its own. A conv-only pool declares no ring, which rides a
recurrence it does not have. Its graph input run
is `PooledConv` (below), and the registry refuses an entry whose pool and slot
layout disagree on whether a recurrent pool exists.

The conv and state pools share `StatePoolConfig::dtype`. `--state-pool-dtype`
overrides it and must match the export's recorded `state_pool_dtype`.

### Graph input layout

`StatePoolSlots` says where the state sits in the graph's inputs. The
per-layer layout is gone and every export must use the pooled form: the cache
tree's recurrent child, flattened to one run. Per device, each recurrent leaf
in graph order contributes its pool, the leaf view
`[(1 + M) * ratio_l * num_layers, row shape]`, then its own
`[num_layers, batch]` row-id table, and a row is
`page_id * num_layers + layer` over that leaf's own layer count. Each table is
built per step from the request's own live page, never from its batch
position, and leaves never share one, because their little page ids differ.
The layouts (`StatePoolLayout`) differ only in which leaves the run holds:

- `PooledConv`: one leaf, a conv-only pool's `rec.conv`. LFM3's single
  recurrent-state region `lfm3/conv`, rows `[hidden_size, L_cache - 1]` in
  bf16: two slots per device.
- `Pooled`: two leaves, the conv pool and the recurrent pool: four inputs per
  device. Decider's run follows its KV group, at slots 11..14.
- `PooledLeaves`: any number of leaves the entry lists one by one in
  `ModelParams::recurrent_leaves` instead of `state_pool`, for a recurrence
  that is not a conv and state pair: each has MAX's leaf id, its own layer
  count, row shape and dtype, and the row axis TP splits, if any.

Declared leaves refuse speculative decoding on a registry boot. A pipeline
artifact's recurrent leaves come from its `kv_cache` record instead, and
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

Requires the model's registry entry to set `state_prefix_match` (the declared
pool is the whole recurrence) and prefix caching on. A pipeline artifact
restores rungs whenever its export records prefix caching on, as Kimi K3's
does ([Kimi K3](models/kimi-k3.md#state-and-kv)).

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
   publishes only when a forward happens to end on it.
4. **Publish, as a stamp/retire machine.** Under `--overlap`, forward `N + 1` is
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
  (bf16, registry default) derives `R = 5` pages. A plan that also has a
  cached window leaf uses one **checkpoint period** `C` for both instead: a hit
  needs a rung and the window ending at the same depth, so its ladder rungs sit
  on the window anchor stride (`Engine::checkpoint_period`), and a plan without
  one uses `C = R`. Anchor rungs at multiples of `4C` are never demoted, so a
  branch that diverges inside the prefix still restores there.
- **Superseded prompt end**: a finished request that decoded past its prompt
  left a deeper checkpoint, its terminal rung and window, which the next turn
  resumes from when it sends the generated tokens back exactly. Where the
  chain does not branch, its prompt-end rungs go `Demoted`: still a hit for a
  resubmission or a harness that rewrites history, but evicted first. With
  `EngineConfig::evict_superseded_prompt_end_windows` its prompt-end anchor
  window is evicted too. That lifts DeepSeek-V4.1-Flash's `pool_shapes`
  multi_turn (ring as recurrent state) from 70.4% to 85.7%, but costs
  `multi_rethink`, where each turn drops the reasoning, from 50.9% to 43.2%,
  so it is off by default.
- **Branch point**: when a partial hit leaves a cached path that another
  branch already continues past, anywhere past the hit, a rung at the
  divergence depth, so the next request branching there resumes (see
  [branch-point checkpoints](kv-prefix-cache.md#branch-point-checkpoints)). The
  prefill chunk is cut there so the rung lands. It demotes nothing.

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

- **Depth granularity.** Rungs sit on page boundaries. A finished request
  that ends inside a page also leaves an **exact-end tail** (on by default
  for plans with recurrent state; `MACH_KV_EXACT_END_TAILS=0` turns it off,
  `=1` turns it on for full/SWA-only plans too): its partial page for every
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
  context step's decode row (a widened decode row, an unforkable grammar) —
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
  rows alongside paged KV when the registry sets `state_prefix_match`. It does
  not carry cached rungs or speculative verify scratch. Other hybrid models
  are refused at boot. A pipeline import carries the live rows too when the
  stages hold them (GLM-5.3-Flash), each stage's layers of each row scattered
  into the decoder's, and refuses a recurrent decoder otherwise.
- **`/reset_prefix_cache`.** Drops every cached page no request holds, rungs
  included; what a running request holds stays published.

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
