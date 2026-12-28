# Prefix cache

This page is the reference for Mach's prefix cache: how pages are
content-addressed, how a hit is computed jointly across leaves, how pages
are published and evicted, and how a data-parallel replica copies a prefix
from a peer. Read it when you change prefix reuse, the eviction policy or
the data-parallel prefix path.

## Prefix cache

With `--enable-prefix-caching`, pages are content-addressed by chained aHash
page hashes (`page-hash`). A per-replica **prefix index** records, for each
page-aligned prefix depth, which leaves hold a little page for it. The index
holds local pages only: a page dKV alone holds is found through the tier's
presence mask, not the index. Keys come only from `page-hash`; there is no
second hash.

### Joint hits across leaves

A hit must be one depth that every leaf can serve, because `cache_length` is a
single per-sequence value. The pool computes it as a fixed point of per-kind
rules (`pool::hit`):

| Kind              | Accepts endpoint `e` when                                             |
|-------------------|-----------------------------------------------------------------------|
| `Full`            | all pages in `[0, e)` are resident                                    |
| `Window`          | the window ending at `e` is resident (`ceil((w - 1) / page)` pages)   |
| Replayed `Window` | the part below `e` of the window ending at the prompt end is resident |
| `Recurrent`       | a published checkpoint (rung) sits at exactly `e`, or `e = 0`         |
| `Scratch`         | always (it never hits and never blocks one)                           |

A request-private window (`PageCaching::Private`, DeepSeek V4.1's `swa`) is
never cached, so it follows the `Scratch` rule and a hit rebuilds it by
replaying the window below itself. A replayed window (`PageCaching::Replayed`, a
drafter's) needs only the pages its drafter reads from the prompt end on, so a
hit that lacks any of them stops at the first one missing, or where they start
when none is resident (see [sliding window](kv-sliding-window.md)).

`hit::joint_hit` finds the deepest endpoint that every leaf accepts in two
steps:

1. Each `Full` leaf bounds the candidate to its resident run from the root, and
   the shortest run wins. A `Full` leaf missing page `p` makes every endpoint
   past `p` unreachable, so the cap only ever falls.
2. One forward pass over endpoints `1..=cap` tracks, per `Window` leaf, the
   length of its resident run ending at each page, and checks each `Recurrent`
   leaf for a rung at that page. An endpoint is accepted when every leaf accepts
   it: a window run of at least `min(pages, e)` (a window that reaches the root
   needs only what exists), a rung at exactly `e`, and nothing for `Scratch`. A
   replayed window accepts `e` when the pages `[min(s, e), e)` are resident,
   where `s = (len - w) / page` is the page where the window ending at the
   prompt end starts (0 when the prompt is shorter than the window). That is why
   every hit query takes the prompt length `len`. The deepest accepted endpoint
   is the hit.

A minimum over per-leaf answers would be wrong: a window leaf's deepest
endpoint is not comparable with a full leaf's run, and the endpoint that
satisfies one window leaf can break another's window. Checking every endpoint
against every leaf at once avoids that. The pass is O(cap x leaves) and stops
at the `Full` bound. When only `Full` and replayed-window leaves bound the
hit, the pass starts at the lowest prompt-end start `s`, so it costs
O(window) pages. Depth 0 is always accepted.

Example with one `Full` leaf and a 2-page `Window` leaf (`x` = resident):

| Page               | 0 | 1 | 2 | 3 | 4 | 5 |
|--------------------|---|---|---|---|---|---|
| `Full`             | x | x | x | x | x | x |
| `Window` (2 pages) | x | . | x | x | . | x |

The `Full` bound is 6. Endpoint 6 needs window pages 4 and 5, but page 4 is
gone. Endpoint 5 needs pages 3 and 4, also gone. Endpoint 4 needs pages 2 and
3, both resident. The hit is 4 pages, the deepest endpoint where every leaf has
what a request ending there reads.

#### Local and tier residency

Residency comes from a predicate, so the same rule answers several questions.
Admission computes two hits over the request's prefix-index path:

- the **local hit**, over pages resident on this GPU;
- the **joint hit**, over `local OR tier-present`: page `p` of leaf `l` counts
  when it is resident locally or when the dKV presence mask returned by the
  tier lookup has leaf `l`'s bit for page `p`.

The joint hit is the deepest endpoint the union of both sources can serve, so
it is never shallower than the local hit. Admission takes it: it claims every
local page of the hit, allocates landing pages for the pages only the tier
holds, and returns a `LoadPlan` for them (see [dKV](dkv.md)). The union is per
page and per leaf, so a hit can mix sources, for example `Full` pages from the
GPU and the window pages at its end from the tier. If a load comes back short,
the request keeps the joint depth of what landed, and if nothing past the local
hit is whole, the load misses its deadline, or the backend dooms it, it rolls
back to the local hit.
Pipeline stages run the same rule over their reconciled presence masks.

The claim is atomic: all local hit pages of every leaf are referenced before any
new page is allocated, so an allocation can never evict the request's own hit.

A page is committed only once every one of its tokens is computed, so a
prompt's last partial page never enters the cache. The "no 100% hit"
invariant is the hit cap instead: a hit covers at most
`(prompt_len - 1) / page` pages, so an identical future request still has at
least one token to process.

```mermaid
flowchart LR
  A[prompt pages] --> B[page 0 committed]
  B --> C[page 1 committed]
  C --> D[last partial page not committed]
  D --> E[future request hits prefix only]
```

Prefix-cache hits are contiguous from the start of the prompt only. A prompt
shorter than the window retains every window page, so reuse matches a
full-attention model.

### Commit and publish

`commit` publishes a request's newly computed full pages under their chain
keys. It runs after the forward that computed them retires, never at stamp
time, and covers both prompt pages and generated pages, so a multi-turn loop
reuses the generated half of the previous turn. A page is published only after
its bytes land, so a sibling can never hit an unfilled page. A request that
ends in a terminal error commits no tail: the pages its last forward computed
are not published. Unpublished pages (never hashed) are freed when the
request's lease drops, not cached. A page whose chain hash is 0 is declined,
since 0 is the uncommitted sentinel; it re-prefills.

Concurrent requests can compute duplicate pages. Every retire deduplicates:
after publishing, each completed `Full` or `Window` page that duplicates an
indexed copy is swapped for the canonical page. The private page is released
once the last forward already queued with its ID retires, so no physical ID
queued for GPU work is freed early or rewritten. A canonical page still loading
is retried at a later retire; recurrent working state is never deduplicated.
Until the swap, if the indexed `Full` copy is evicted, the next commit
republishes the held duplicate under the same hash; only recorded duplicate
slots are revisited, and only after a `Full` eviction. Window duplicates are
recovered the same way before reclamation or release.

In a pool below its pack floor, a canonical page in an evictable huge page is
not claimed: the claim would spend a whole huge page that no grant priced, and a
lone request at the boot floor could then run dry on another leaf. The slot
stays private, and the retire dedup rescans only once an evictable huge page
changes or the pool leaves the floor. See
[retirement notes](kv-cache-hit-tests.md#retirement-and-duplicate-pages).

### Branch-point checkpoints

On a hybrid pool, a joint hit is capped by the recurrent rungs and window
anchors, so a request that leaves a cached path where neither exists recomputes
from the last checkpoint. At admission the pool finds the **branch point**: the
depth `d` where the prompt leaves a cached path whose full-attention pages are
resident and that another branch already continues past. When `d` is past the
hit and short of the hit cap, the request publishes a recurrent rung at `d` (its
prefill chunk is cut there so the rung lands) and treats the window ending at
`d` as an anchor window. The next request that branches at the same point
resumes there, as in Marconi. Any distance past the hit qualifies: a fork a
page or two past the last shared rung would otherwise recompute those pages on
every sibling. The ladder prune leaves such a rung alone while its entry has
more than one child. The search is O(prompt pages) at admission.

### Data-parallel prefix ownership

Native M3 EP8/DP2 gives each replica its own pool: its own `pool::Engine`, its
own arenas on its devices, its own prefix index. The token hash chain stays
identical to MAX. Cache reset drops the cached pages no request holds in every
replica; a running request's pages stay published.

With `--enable-dp-cross-replica-prefix-copy` (off by default; the
connector-only hit mode, `MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE`,
keeps it off) a request admitted on replica A reuses prefix pages that A lacks
and a peer replica B holds by copying them B to A, GPU to GPU, instead of
recomputing them. It is a no-op with one replica or without prefix caching, and
it shares its name with MAX Python's flag. One owner (`UnifiedKvCache`) holds
every replica's engine, so "does a peer have page h?" is an exact lookup with no
index or broadcast.

**Admission.** For a new request, `admit_inner` probes each peer's chain for the
request's keys (`probe_peers`: one walk per peer, for the pages A lacks) and
picks one source per (leaf, page) among the peers holding it with
`(key + A) % holders`, so two replicas wanting one page read from different
holders. dKV is asked only for pages no peer holds: the order is local, then
peer, then dKV. `Engine::admit` runs the existing joint hit over local, peer and
tier pages with the per-kind rules, so a full leaf copies every page, a window
leaf the window ending at the hit, a replayed window the part below the hit of
its window ending at the prompt end, a recurrent leaf the rung at the hit depth
(both pages of a coupled pair) and a scratch leaf nothing. Pages are allocated
atomically with the first chunk. If the plan with peer pages does not fit, it is
retried without them before the request is refused, and the retry asks dKV for
the pages the peer held (they were withheld from the first query), so a peer hit
is never less admissible, and never shallower, than with the flag off.

A copy pins the source's cached pages, which stops them being evictable supply
there until the fence completes. The scheduler therefore hands the admission the
decode reserves of the running rows on every other replica
(`KvAdmitCtx::source_reserves`); a source whose reserves would no longer fit
with its pages pinned is not copied from (the pages are recomputed or loaded
from dKV instead), so a copy never makes the source's own rows fail to grow and
preempt.

**The copy.** This paragraph and the next describe the compute-stream mode (an
import, an admission that also loads from the tier, or a bridge without a copy
engine); the side-stream mode every other admission uses follows them. Each
peer page becomes an ordinary request page: allocated here, queued as
`Op::PeerCopy { leaf, src_replica, src, dst }`, and published into A's prefix
cache at once (its ancestors must be resident, as for a landed tier
page), so a request in the same tick can hit it; every reader of the page is a
forward on A's streams, ordered after the copy. The request's `cached_tokens`
include the peer pages and it runs its first chunk in the same step, with no
`Loading` state. Peer pages count as device hits; `prefix_hit_tokens_peer`
splits them out.

**Ops.** `PeerCopy` has its own op phase, between `Zero` and the copies into
live pages: copies out of live pages, zeros, peer copies, copies into live
pages. A queued zero on a reused page can then not wipe the copied bytes, and a
recurrent restore reads a rung that has landed. `build_steps` builds a step for
every replica, even one with no rows, so a replica's copies go out in its step.
`Arena::apply_ops` turns a run of peer copies into one batched submit per
destination device (`M_DriverCopyBufferBatch`, which wraps
`DeviceContext::enqueueBatchCopy` and so `cuMemcpyBatchAsync`), shard `i` from
shard `i` of the source replica; a bridge without a batched primitive runs the
scalar `copy_tensor_range`. The batch is enqueued on the destination device's
stream. The driver brackets every cross-stream copy with events: the
destination stream waits for the source stream before the copy, and the source
stream waits for the copy afterwards (`memBatchCopy` in the CUDA driver, for
every copy whose source is on a device stream). The source-side wait couples
the replicas: the copy runs behind whatever is already queued on the
destination's stream (an in-flight forward), and every later kernel on the
source's stream runs after the copy. A peer admission can therefore hold up the
source replica's next decode step by up to the destination's in-flight step.
Under EP the replicas run in lockstep, so this is small; on non-EP DP it is a
TPOT cost on a replica that did nothing. `PEER_READ` already keeps every writer
off the source page until the fence completes, so the driver's source-side wait
looks redundant for page reuse; removing it needs a driver copy variant, which
this change does not add.

**Side stream.** With peer access, `UnifiedKvCache::allocate` takes a copy
engine from the bridge (`RuntimeBridge::peer_copy_engine`: one non-blocking
stream per GPU), opened on every device's arena tensor. Each copy is an
`ArenaCopy`: a destination offset, a source device and offset, and a length,
never a device address. The streams and copies are the Driver C interface's,
on NVIDIA and AMD
([design/peer-copy-driver-capi.md](design/peer-copy-driver-capi.md)).
An admission's peer copies then leave the step's ops:

1. **Admit.** The pages are claimed and pinned as above, but not published,
   and the request is `Loading` (a `PeerLoad`): the scheduler holds it out of
   the step being built, as for a tier load.
2. **Hand out.** `UnifiedKvCache::apply_ops(r)` enqueues the step's ops on
   replica `r`'s compute stream and then hands out `r`'s queued copies
   (`Engine::take_side_copies`). Each device's batch goes to its copy stream,
   which first waits on an event recorded on the destination's compute stream.
   Adjacent ranges are merged and the whole batch is one `cuMemcpyBatchAsync`
   (or `hipMemcpyBatchAsync`). Under `capi`, a destination whose compute
   stream is capturing a device graph holds its batch back until the capture
   ends; the fence stays pending meanwhile.
   At that moment every step built before the admission is enqueued, so the
   wait covers every earlier reader and writer of the landing pages, and no
   later step can touch them, because the request is `Loading` and the pages
   are private. An engine with nothing to launch hands them out from its park
   poll (`UnifiedKvCache::issue_peer_copies`) and then polls every 10 ms,
   the offload poll retry.
3. **Land.** When `UnifiedKvCache::poll` sees the copy's fence done
   (`Engine::peer_copies_done`), the load lands: the pages publish, the pins
   end, the request becomes `Active` (`LoadLanded`), and recurrent restores
   are queued. The request runs in the next step after that.

Nothing on the device waits for a side copy. The copy stream waits only on the
destination's compute stream, never on a source's: a published source page's
writer has retired, and `PEER_READ` keeps every later writer off it until the
fence. No compute stream waits on a copy stream either; a request reads its
pages only after the host has seen them land. A long copy therefore delays its
own request and nothing else. Under DP the replicas run in lockstep, so a
compute stream that waited on a copy (the old path, or a device-side wait)
stalled every replica; a source-stream wait chained the copies of a step one
after another across the GPUs. The cost is TTFT for the copying request: under
overlap it usually runs two steps after its admission. A second same-replica
admission before the first one lands copies its own pages, which then stay
private. A request released before its copies land orphans the load: the
copies still run, and the pages publish for the next request and free with
their lease.

**The copy fence and the pins.** After a replica's copies are enqueued, the
cache records one fence (a device event) per device of the replica. Applying
the same step's ops twice (an overlap launch that falls back to a synchronous
one) enqueues, fences and releases each copy once. Until the fence completes
(`UnifiedKvCache::poll` polls it without blocking) two pins hold:

- `PEER_PENDING` on every destination page. The page is never evicted, saved,
  exported or offered to another replica as a source. A third replica C
  therefore cannot copy from A's page before A's copy has executed.
- `PEER_READ` on every source page, taken at admission. The source cannot be
  recycled by any writer until the copy has executed.

The pins are tied to the fence, not to the compute stream's ordering, because
writers that run off the compute stream (dKV loads under overlap
or over NIXL, P/D NIXL imports) do not wait on it: they are never handed a
recycled source page or a destination page that is still being copied. The pins
end when the fence completes, not when the copy is enqueued. This costs the
source replica its page for the length of the copy.

A replica spanning several devices has one fence per device, and a batch
settles only once none of its fences is pending: a failure on one device says
nothing about the copy still running on another, so no page is released until
every fence has answered.

A P/D export refuses a request whose page still awaits its copy (`pin_request`
returns `None`): data-parallel engines refuse disaggregated export at boot, so
this does not happen today.

**A failed fence is fatal.** A fence the device reports as failed means the
copy did not run: the holders' forwards already ran on garbage pages (tokens
may have streamed, deeper pages may be saved to dKV), and CUDA errors are
sticky. The cache logs an error and exits the process (`exit(1)`), as it does
when the driver refuses a copy submit. There is no recompute recovery. A driver
that is idle polls once more before it parks while a fence is outstanding.
Release, preempt and cache reset never touch a pending page; the pin keeps a
page another request may still share.

**dKV.** Peer-copied pages carry `FROM_PEER`: they are never written through and
never eviction-saved (the peer or dKV already holds them). If a dKV load in the
same admission fails, the rollback's surviving depth counts the local plus peer
pages. A released request's recency touch names every chain key the request
holds, copied pages included, so dKV's recency of a copied page is refreshed at
the replica's own instance like any other page's (test:
`a_peer_copied_page_is_touched_for_dkv_recency_when_its_request_is_released`).
The touch's per-page sources, the remote dKV instances that supplied imported
pages, are recorded only for pages a dKV load or P/D import brought in, so a
copy refreshes nothing at a remote instance.

**Disaggregated imports.** A P/D decode replica's import (`start_import`, with
`--disagg-import-reuse`) copies peers' pages too. The import's hit is the joint
hit over the pages this replica holds settled and the pages a peer holds
(`probe_peers`, the same holder rule), capped at `(through - 1) / page`, so the
transfer still lands the last page. Each peer page is queued as `Op::PeerCopy`
and pinned (`PEER_PENDING`, `PEER_READ`) exactly as for an admission, and
`cached_tokens` includes it, so the transfer reads only from `cached_tokens /
page` on and never writes a copy's destination. An import never claims a page of
its own replica that is still a copy's destination. A tier is asked only when
it serves imports (the in-process host/disk tier), for the pages no peer holds,
and only for a prompt whose ask fits the inline lookup bound
(`INLINE_LOOKUP_HASHES` pages); a longer prompt reads its whole prefix past
the local hit. In a
pool with recurrent leaves the import's hit is the paged leaves' alone, and no
rung is claimed or copied: the transfer writes the live recurrent rows, the
state after the imported tokens (see
[disaggregation](internal/disaggregation.md#which-pages-move)). Source reserves
are passed to `start_import` as to an admission, so a copy cannot starve a
source's running rows. Imports into DP replicas need TP1 replicas, and copy
only with `--disagg-import-reuse` on (off by default).

**Placement.** With copies on, `bind_data_parallel_requests` prices a request's
hit like a same-GPU hit over the per-(leaf, page) union of every replica's
residency (read from the step's prefix views, below), not the largest
per-replica hit. A replica
lacking the prefix then loses nothing, so load and the cost of copying the pages
missing locally decide. A conversation's next turn therefore stays with its
resident prefix until the queue difference outweighs the copy's token span. The
local-hit tie-break (`Reverse(local_hits)`) applies when those scores are equal.
With copies off the binder is as before:

The scheduler routes a new request by the sum of queued work and its own
uncached prefill tokens on each replica, plus the cached tokens a replica
without the hit would discard, breaking ties by assigned request count. A
decoding occupant adds nothing to that queue cost: it counts only as a
request.
Small shared headers therefore don't concentrate requests on one busy replica,
while a cached history outweighs a few decoders of imbalance. A decoder priced
at a whole chunk instead moved multi-turn traffic at 32 conversations to the
cold replica, recomputing their history and duplicating its KV. A disaggregated
import skips this cost. It goes last to a replica at its share of the batch
seats, and next to last to a replica past the fair-share cap of
`max(ceil((total rows + 1) / replicas), most rows)` rows: EP makes every step
wait for the replica with the most rows.
A replica past a cap stays a fallback. Among the replicas within both caps, it
lands on the replica with the most free huge pages that takes it
(`UnifiedKvCache::replica_free_huge_pages`); with copies on its hit counts the
pages a peer would copy (`ImportPlacement::hit_pages`), the replica holding
more of them itself wins a tie (`local_hit_pages`, as the binder's
`Reverse(local_hits)`), and the room left is priced with the copies as landing
pages. Affinity lasts until completion or cancellation, including preemption and
recomputation.

**Default off.** `--enable-dp-cross-replica-prefix-copy` turns the flag on. It
does nothing unless DP > 1 and prefix caching are on, and with it off the
admission, the op stream, placement and the tie-break are those of a pool with
no peers, so it is an off switch with no residue. Known risks: Python's M3
recipes ran with it off, and light-load TPOT regressed in Python's
Llama-8B DP4 test (TTFT 893 to 650 ms, TPOT 322 to 369 ms); a failed copy fence
exits the process; placement duplicates a conversation's history in both pools,
and the Mach multi-turn A/B that would measure it has not been run; on non-EP DP
a peer admission can hold up the source replica's decode (the stream coupling
above), and the A/B measured the destination's TTFT and TPOT, not the source's.
Recurrent leaves are exercised only by the CPU pool tests (the matrix below).

**Metrics.** See [instrumentation](instrumentation.md): `max.kv.cross_replica_*`
count copies at enqueue and `max.kv.prefix_hit_tokens{source="peer"}` the
tokens they served. dKV runs one connector set per replica (see
[dKV](dkv.md#multi-leaf-and-tensor-parallelism)). See the
[M3 configuration](models/minimax-m3.md) for supported runtime settings.

**Limits.** The copy fence needs a bridge that records device events
(`RuntimeBridge::record_fence`: the default panics, and the engine-rt bridge and
the `FakeBridge` implement it). Topology-aware holder choice is not implemented:
on 8xB200 every GPU is fully connected, so the rotation is fine. The first chunk
of an admission is sized from the union hit (local and peer pages, with
`KvAdmitCtx::from_hit`), so a peer hit does not clamp the first step to
one token; a plan that settles on a shallower hit (a starved source, a retry
without the peer) starts the chunk at that hit (`AdmitCtx::assumed_hit`).
The gate (`Engine::admit_fits`, for `try_admit` and `can_admit_import`) prices
peer pages as admission does: it passes when the plan with the copies fits or
the plan without them does.

**Support matrix.** What the code does today (`max/mach/crates/engine-kv`,
`engine-rt`, `engine-sched`), and where it is tested: CPU is the pool and
`PeerSim` tests (`pool/tests_peer*.rs`), manager the `FakeBridge` tests
(`tests/peer_copy.rs`, `tests/unified_cache.rs`), 2-GPU
`runtime_bridge/peer_gpu_tests.rs`
(`//max/mach/crates/engine-rt:peer_gpu_test`, B200 and MI355).

| Configuration                              | Status                                                                                                                                                      | Tested                                                   |
|--------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------|
| Full attention leaves                      | supported                                                                                                                                                   | CPU, manager, 2-GPU                                      |
| Sliding-window leaves                      | supported: the window ending at the hit                                                                                                                     | CPU (admission and import), 2-GPU                        |
| Replayed (drafter) window leaves           | supported: the part below the hit of the window ending at the prompt end                                                                                    | CPU (spec zoo)                                           |
| Recurrent rung leaves                      | supported for admissions (both pages of a coupled pair); P/D imports reuse and copy paged pages, never a rung                                               | CPU (no GPU test)                                        |
| Scratch and draft-only state               | nothing to copy; rebuilt per request                                                                                                                        | CPU (spec zoo)                                           |
| Hybrid pools (window, recurrent, full)     | supported; the joint hit is the union over replicas                                                                                                         | CPU (recurrent); manager, scheduler (window + full only) |
| Leaf replicated across TP (M3 indexer K)   | supported: every shard is copied from the same shard                                                                                                        | manager (TP2)                                            |
| TP>1 per replica                           | supported: shard `i` from shard `i`, one fence per device                                                                                                   | manager (TP2)                                            |
| DP>2                                       | supported: holder rotation `(key + replica) % holders`, pending pages hidden                                                                                | CPU (3 replicas), manager                                |
| Padded or strided leaves                   | supported: the data bytes at the page's block offset                                                                                                        | manager                                                  |
| Quantized (fp8, packed) KV                 | supported: a page is copied as bytes, scales being leaves of their own                                                                                      | manager (bytes only, no fp8 kernel)                      |
| Multimodal (media-salted keys)             | supported: only pages computed with the same media match                                                                                                    | CPU                                                      |
| Speculative-decoding draft and extra pools | supported: a draft leaf is a leaf like any other                                                                                                            | CPU (spec zoo)                                           |
| dKV host tier, over NIXL, under overlap    | supported: copied pages are never written through or saved; pins follow the fence, not the stream; recency touched by key; not touched at a remote instance | CPU, manager                                             |
| P/D decode-role imports into DP replicas   | supported with `--disagg-import-reuse`, TP1 replicas (DP8 models); recurrent leaves copy no rung                                                            | CPU, manager, scheduler; 2-GPU for the bytes             |
| P/D with recurrent leaves                  | not supported: refused at boot (`role_refusal`), except a pipeline import's import role (`--disagg-pipeline-import`): live state rows travel whole, no rung | boot test                                                |
| Pipeline parallel                          | not applicable: stages are separate processes with one pool each                                                                                            |                                                          |
| Expert parallel                            | supported: it is the DP8/DP2 layout the copy was built for                                                                                                  |                                                          |
| CUDA (B200)                                | supported: `cuMemcpyBatchAsync` where the driver has it, else the scalar loop                                                                               | manager, 2-GPU                                           |
| AMD (HIP, MI355)                           | expected to work: the HIP driver has `hipMemcpyBatchAsync` and the same scalar fallback; no AMD test exists                                                 | none                                                     |
| Non-NVLink (PCIe) topologies               | works if the driver enables peer access, else boot fails (`M_DriverEnableAllPeerAccess`); holder choice ignores topology                                    | none                                                     |
| Replicas in separate processes             | not supported (a non-goal): one `UnifiedKvCache` owns every replica                                                                                         |                                                          |

A DP engine logs at boot whether copies are on or why they are off (flag, one
replica, no prefix caching, connector-only hits).

### Queued-request records

A prompt still waiting for a seat is priced on every batch construction — by
the DP binder, the load stage and the policy — so the cache keeps one record
per queued request that has not started: its page keys (prompt and generated
tokens, hashed once by the scheduler), its local joint hit per replica, its
union hit over every replica, and its tier lookup. The scheduler refreshes
every priced request once per step under one lock
(`UnifiedKvCache::refresh_prefix_views`, the `snapshot.prefix_refresh`
phase); the DP binder and the stage pass read the returned views, and nothing
else walks the prefix index for them. A record's first refresh creates it;
`try_admit` removes it when the request admits, and the scheduler removes it
when the request leaves the queue (`untrack_queued`). A seated request is
not looked up: its claim fixed where it starts, so DP placement prices its
own progress. Any other request placement prices without a record is walked
uncached for that step.

A record's hits are cached until a page they read changes residency: while
any record exists, each engine logs the attach and detach of every chain page,
and the refresh marks dirty exactly the hits that read a changed key, through
a key-to-record watch table. A local hit is dirtied only by its own replica's
changes, the union hit by any replica's. Debug builds re-walk every cached
hit and fail on a stale one. The tier's answered run is read from the
record's lookup beside the cached depths. The scheduler's cost therefore
tracks prefix-index changes, not queue length. The counters export as
`max.kv.events{event="queued_hit_*"}`.

### Media-aware page hashing

Placeholder token runs are identical across DIFFERENT images, so token-only
page hashes would alias them and let one request generate from another
request's image. Every hash site therefore folds media identity in:

- The scheduler passes one `MediaHashSpan { start, content_key }` per media
  item with the admission: `start` is the prompt-relative index of the item's
  FIRST placeholder token; video items carry one span per frame with DISTINCT
  per-frame keys (`multimodal::frame_content_key`).
- The page containing `start` is hashed with the item's `content_key`
  substituted at that slot (`page_hash::hash_page_with_media`), which is MAX's
  convention: `paged_kv_cache/_common.py` builds a `TokenHashOverride` at the
  item's first placeholder and `block_utils.py` substitutes there. The
  orchestrator's router substitutes the same way on a gRPC route that sets
  `hash_media`, keying each image with the wire `content_key` it sends, for
  the image families it keys for Mach: Gemma 4, Qwen 3.5, MiniMax-M3, Muse
  and Inkling. Its chain then matches these pages past each image up to the
  first clip, as long as the candidate engines declare the same vision config
  and each image is inline, fetched before routing, or downloaded by the vision
  encoder. The encoder's reply gives the key and size the router keys a
  downloaded image by. Otherwise, for another family, and without `hash_media`,
  the router hashes the prompt as its text, which matches only up to the first
  image, and the chain carries that divergence to every page after it. Pages
  with no in-page span hash byte-identically to the text-only page, which is
  what keeps a multimodal request sharing its text prefix with a text-only
  one. The substitution exists only inside the hash, and the tokens the model
  sees are untouched.
- Substitution narrows the key to its low 32 bits, like every token in an
  aHash block. This is MAX's behaviour reproduced rather than improved on
  (MAX narrows `image_hash` the same way), and it has an engine-side
  consequence worth stating plainly: two different images at the same slot
  collide whenever their content keys agree in those 32 bits, which is a
  birthday bound around 2^16 distinct images per slot rather than 2^-32 per
  image. On the router that alias costs a miss. On the engine, which keys its
  local prefix cache on the same value, it serves image A's KV for image B.
  Media against text is the far less likely direction, needing a text page of
  raw placeholder tokens. Widening the folded key is a fleet-convention change
  (MAX and the router both narrow), so it is a convention question,
  not this engine's. The key width the engine does own is the page key's
  carrier: `TODO(DISTINF-596)` in `page-hash` narrows it from 128 bits to the
  64 the hash scheme produces.
- One salted slot per item is enough: the from-slot-0 parent chain
  propagates the salt to every later page, including the generated tail.
- The pool records the spans of each successful Shared admission and replays
  them at every commit and probe, so admission and commit can never hash
  different chains. Same media at the same position shares fully (pages before
  the media too); different media, or the same media at a different position,
  never shares at or after the first affected page.

A media request whose items lack hash spans is downgraded to
`PrefixCachePolicy::Bypass`. A bypassed request gets a unique salt span, so it
hits nothing and publishes under a chain no other request can hit.

### Eviction

Every cached page carries a bucket. `Dead` pages are unreachable (an ancestor's
`Full` page is gone locally and from the tier, or a rung whose KV prefix is
gone); `Demoted` pages are window pages that slid out of the window outside
every anchor window, a replayed window's kept pages that a request passes below
the part its prompt end reads ([sliding window](kv-sliding-window.md)), and
rungs a deeper rung dominates; everything else is `Default`. Buckets only order
the head of each list and file evictable huge pages; within a bucket the order
is release order. Tier-saved status does not change the order; save-before-evict
candidates have their own list.

- **Release order.** A published page enters its leaf's list at the tail when
  its last reference drops; an unpublished page is freed at the head. A finished
  request (or a dropped lease) releases its pages deepest first across all
  leaves, and in the same pass re-stamps the other cached pages at each released
  node (its rungs and anchor windows), so recency follows depth: the tail of a
  released prefix goes first and its head stays hit-able longest. A huge page
  that becomes active again rejoins the active LRU with its cached pages in
  stamp order.
- **Leaf blocks.** The prefix index keeps one global intrusive LRU of leaf
  blocks: entries with no child entry whose pages are all cached. An entry
  joins at the tail as its last page is released, with nothing buffered.
  Eviction pops the head and evicts all of the block's pages, in every leaf,
  at once. A parent left without children goes to the head, so a branch is
  cut depth-first before another is touched. An allocation of a cacheable
  `Full` or window page pops at most four blocks; without a shared unit it
  stops at a block whose page sits in an evictable huge page.
- **Staged saves.** A save staged ahead of eviction pins its victim like any
  other reference, taking it off its lists. When the pin drops, the page goes
  back to the head of its bucket with its release stamp, so the saved victims
  still go next. A request claiming the page meanwhile turns it into an
  ordinary held page, released to the tail.
- **Lost prefixes.** Evicting a `Full` page that is not tier-saved demotes the
  other pages of the same entry to `Dead` (`sweep_dead`; a held page becomes
  `Dead` on release) and queues one cursor over the entry's children, O(1)
  whatever the fanout. Entries link to their parent (with its slot
  generation), first child and siblings; children keep their sibling chain
  when the parent goes. Each allocation advances the queue by at most eight
  entries: demote one, continue with its next sibling, queue a cursor over
  its children. A cursor whose entry went restarts at its parent's first
  child; one whose lost anchor key holds that page again, locally or in the
  tier, is dropped with what is below it. A demoted entry is marked and a later
  loss above skips it, so evicting a long chain page by page demotes each
  entry once; a page published at a marked entry, or a new child, clears the
  marks above it. That matters on a decoder: an import takes no prefix hit,
  so a conversation's later turns hang below the earlier turn's cached chain,
  which is evicted first. A hit still checks every required ancestor, so a
  descendant not yet demoted never serves a wrong hit.
- **Tails with no rung.** On a hybrid pool a hit must end at a rung, so the
  pages below a branch's deepest rung serve nothing. When a request releases,
  and when a rung is evicted, the pool walks up from the deepest entry while
  it has no rung and no other branch, and marks its cached pages `Dead`. The
  walk is at most the request's pages.
- **Retyping.** Only an evictable huge page is retyped: its cached little pages
  are evicted, it returns to `Pristine` and is typed to the requesting leaf.
- **Window checkpoints.** A window page that has served as a retained
  checkpoint keeps that status across requests with different prompt ends.
  Reclaiming it from another request's live window does not demote it. It
  still ages out through ordinary LRU; freeing the page clears the marker.

An index entry is removed as soon as its last resident page is gone. Its
children keep a stale parent link; publishing the parent again
links each child under it as the child is next looked up on that path. A
tail is found by its key, not its link, and keeps a stale link until its
slot is taken by a newer tail.
There is no per-request retention priority or TTL. The one exception is a
running request's prompt checkpoint (its prompt-end rung and window), which it
keeps referenced until it ends or an allocation needs the pages: see [prompt
checkpoint holds](recurrent-state.md#prompt-checkpoint-holds).

The CPU-only [cache-hit test suite](kv-cache-hit-tests.md) checks shared
prefix retention under pressure using numerical unit-test assertions.

### Operation cost

The leaf count, huge-to-little ratios and coupled-leaf groups are constants
here; `P` is the request's page count. Nothing below grows with the pool.

| Operation                              | Cost                                                                                                                                               |
|----------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------|
| Allocate one page                      | O(ratio), plus at most four leaf blocks and eight demotion steps                                                                                   |
| Release or revive one page             | O(1); its huge page turning evictable or active O(ratio log ratio)                                                                                 |
| Retype an evictable huge page          | O(ratio) evictions                                                                                                                                 |
| Evict a rung                           | O(1), plus the tail walk, at most the path to the next rung or branch                                                                              |
| Evict one leaf block                   | O(leaves)                                                                                                                                          |
| `can_satisfy`                          | O(leaves + hit pages)                                                                                                                              |
| Prefix lookup, insert, remove          | expected O(1) per key                                                                                                                              |
| Admission (joint hit and branch point) | O(P x leaves)                                                                                                                                      |
| Release a request                      | O(P log P), the depth sort, plus the O(P) tail walk                                                                                                |
| Retire                                 | new pages committed plus recorded duplicate slots; no committed rescans                                                                            |
| Publish a rung                         | O(new pages) for pairing and demotion, O(depth) after a `Full` loss                                                                                |
| Stage or land a save                   | O(1) list work; the save map is O(log saves in flight)                                                                                             |
| Land a load                            | O(P) pins; publishing checks pairing per landed rung, O(P) each                                                                                    |
| `tier_tick`                            | O(loads in flight)                                                                                                                                 |
| A queued request's tier ask            | Once per record, in the stage pass, and again after a preemption requeue: O(P) from its page keys, which cover its generated tokens too            |
| `reset_prefix_cache`                   | O(cached pages): a cold, linear operation                                                                                                          |
| A residency change (attach, detach)    | O(1) per presence change, logged only while a queued record exists; tails are not logged; the log is taken whole by the next refresh               |
| The per-step prefix refresh            | O(priced requests) for the views, plus one walk per hit a change dirtied; a clean record's hit is O(1); debug builds re-walk every hit to check it |
| A record's invalidation                | O(records watching the changed key at that depth), expected O(1) per change                                                                        |
| Removing a record                      | O(keys it watched): one swap-remove per watched key                                                                                                |

Prefix-index lookups are expected O(1) hash probes; the index is sized for
every page at boot, so it never rehashes on the hot path. Initializing the
pool and the full invariant check are linear in pool size. The
`tests_scaling` unit tests keep per-operation list and index work flat across
pool size, fanout and decode depth.
The [pool host-cost benchmark](micro-benchmarks.md#kv-pool-host-cost) gates the
per-operation bounds.

### Changing prefix-cache policy

Hit rate comes from the interaction of the rules above, and a rule that helps
one workload often hurts another for reasons several layers away. Policy is
therefore changed by hill climbing on the pool micro-benchmarks, not by
reasoning about one case:

1. **Reproduce the gap in a benchmark first.** When a workload hits worse
   than it should (a production report, a model plan below the
   full-attention ceiling, a serving benchmark), add a scenario or a model
   plan to [`pool_shapes`](micro-benchmarks.md#kv-pool-on-branch-shaped-traffic)
   that shows it. The traffic must look like production: page-aligned prompts
   once hid a 20-point Qwen3.8-27B loss, because only unaligned prompts run
   the ladder prune.
2. **Try candidates one at a time** and keep one only if it moves hit rate or
   latency for the target without lowering any other plan's hit rate. Hit
   rates in `pool_shapes` are deterministic, so any change is real.
3. **Hold the gates.** The unit tests, property tests and invariant checks
   pass; `tests_scaling` stays flat; the `pool_host_cost` gates pass; and
   [`kv-bench-compare`](micro-benchmarks.md#comparing-two-refs) shows no host
   regression beyond noise. A change that needs a scan to win is rejected.
4. **Record what was tried.** The PR lists the candidates, the numbers, and
   the ones dropped and why, so the next climb does not repeat them.

A workload that matters but has no benchmark case is not protected: the next
climb can trade it away without anyone seeing. Add the case before or with the
fix.

## Related docs

- [KV cache](kv-cache.md) — the pool the prefix index indexes.
- [Sliding-window KV](kv-sliding-window.md) — the `Window` leaf a joint hit must
  accept.
- [KV tiers](kv-tiers.md) — the page identity the tier keys on.
- [Recurrent state](recurrent-state.md) — the published checkpoints a joint hit
  needs.
- [dKV](dkv.md) — the external store and the presence mask a hit checks.
- [KV cache-hit tests](kv-cache-hit-tests.md) — the CPU suite that checks hit
  quality.
- [Instrumentation](instrumentation.md) — the gauges that report the hit rate.
