# KV admission, growth and preemption

This page is the reference for the scheduler-facing half of Mach's KV
pool: what an admission claims and what it refuses with, how a decode row
grows across page boundaries, and how the pool keeps the oldest request
moving when the pages run out. Read it when you change admission, the
decode reserve, growth or preemption.

## Admission and growth

`UnifiedKvCache::try_admit` is the whole attempt: it computes the joint hit
(local, peer and the tier's presence for this tick), allocates the hit's
landing pages, the first chunk and the request's scratch pages atomically, and
returns `cached_tokens`, `loading` and the replica. It refuses with:

| `KvRefusal` | Meaning                                                |
|-------------|--------------------------------------------------------|
| `Seats`     | Seated requests would exceed `--max-batch-size`        |
| `NoRoom`    | Not enough pages now; the request waits                |
| `NeverFits` | The request can never fit the pool; it fails           |
| `Duplicate` | The request id is already admitted                     |
| `BadPrompt` | Empty or over-long prompt                              |
| `Reserves`  | Would eat the running rows' decode reserves; waits     |

`try_admit` gates a new request on its next-chunk demand plus
the decode-growth reserve of every running row (`demand_for(Decode)`).
`DECODE_RESERVE_PAGES` (1) is an internal constant:
one page per running decode row on a `Full` leaf when its last page is full, one
turnover page on a `Window` leaf, none on recurrent or scratch leaves, widened
under spec decode and overlap. There are no backpressure, watermark or
decode-reserve flags. `admit` may return fewer `cached_tokens` than
`resident_prefix_pages` reports (when no other request is seated it falls back
to a shallower hit if claiming the full hit leaves no room), so the scheduler
uses `Admitted.cached_tokens`.

A disaggregated import passes the same gate at an import's price
(`can_admit_import`): the pages its transfer lands past the prefix it reuses,
which on a `Window` leaf are only the reader's window, plus its own decode
reserve. That is not the price of a local prefill, which holds every page of a
private window leaf. When the running rows' reserves are not zero,
`start_import` allocates under the plan the gate checked, as `try_admit`
does: the landing pages evict a leaf's own cache before they take a free huge
page a running row's reserve needs. With no reserve to leave room for, the
import plans its landing pages alone.

`NeverFits` fails the request with `StreamError::KvFootprintUnservable`
(`FAILED_PRECONDITION`). It is judged against the pool's capacity, not current
occupancy, so the verdict is independent of load.

### Decode-time growth

Decode rows may need another page when the reserved write position crosses a
page boundary. The scheduler calls `grow(id, through, min_q)`, which is
all-or-nothing. `reserve_width` depends on the batch:

| Batch kind          | Reserve width |
|---------------------|--------------:|
| Prefill             |           `1` |
| Normal decode       |           `1` |
| Spec decode         |       `K + 1` |
| Spec overlap decode | `2 * (K + 1)` |

A block drafter whose K is decoupled from its trained block (`DFlash`, block
8) adds the block to each: its block lands at the committed tail after the
verify and reaches `K + 8` past the row's cache length, so a spec decode row
reserves `K + 1 + 8`, `2 * (K + 1) + 8` under overlap, and every prefill row
8 past its chunk. Short of that, the block's tail writes to the leaf's null
page, which every row shares.

A drafter with its own draft cache and no trained block pays a reach that K
sets instead, in each fused spec step, verify or context. So does a drafter
whose layer lives in the target's caches (GLM-5.3-Flash's MTP layer):

- MTP (sequential): `K - 1`. Draft steps 2..K each write one KV entry past the
  row's tail.
- `DFlash2` (a block tied to K): `K + 1`. Its `K + 1`-wide block lands at the
  committed tail after the verify.

A spec decode row reserves `K + 1` plus that reach (`2 * (K + 1)` plus it under
overlap), and every prefill row the reach past its chunk, the chunk-fit check
of a continuing chunk included. The admission decode reserve
(`demand_for(Decode)`), the import grant and the speculative tail include it.
A drafter with a trained block keeps the block reach above. A drafter that
reads the target cache (Gemma 4 MTP) writes no draft KV and pays nothing.

Under [mixed verify](speculative-decoding.md#in-flight-batching--spec) a
prefill row also reserves its `k` MAGIC drafts past the chunk: the larger of
that reach and `k`, or the block plus `k` for a trained block. The chunk-fit
check counts the same.

Spec overlap reserves `2 * (K + 1)` because the current step writes after the
device helper applies the previous step's variable `num_accepted + 1` cache
length update. An engine that overlaps its context steps only runs every
verify step synchronously, so it reserves `K + 1`. The draft width `K` and
the reserve width `K + 1` are different quantities;
[batching](batching.md#speculative-decoding-adds-a-third-axis) owns that
distinction.

`active_tokens - 1` is zero for every ordinary decode row, which feeds one
token. A widened row (a block-diffusion canvas) feeds its
whole uncomputed tail in this one step. A tail of `n` tokens therefore writes
`reserve_width + n - 1` positions rather than `reserve_width`, and the lookup
table's row covers `cached_token_count + active_tokens.len()` to match.
Reserving the step's width alone left the tail's KV writes pointed at the null
page.

## Preemption and progress

Preemption is **recompute-only**. `preempt(id)` commits every full page of the
request to the prefix cache (all leaf kinds, plus a terminal recurrent rung when
the live state sits on a page boundary), releases the rest (partial tail page,
recurrent live and successor pages) and returns the lease. Resume is a normal
admission: it finds the longest joint hit, restores a recurrent model from the
deepest rung at or below it, and recomputes the rest. A preempted request keeps
no pages of its own, and there is no swap mode. A grammar row keeps the matcher
it already has: recompute keeps the very tokens that matcher matched, so
re-admission resumes it rather than rebuilding it (see
[constrained decoding](constrained-decoding.md)).

When `grow` runs out of pages the scheduler applies three rules, which keep the
oldest request moving without deadlock or livelock. The **head** is the oldest
seated request by arrival order (per DP replica); a preempted request keeps its
original arrival order.

1. **Preempt on a stuck head.** If the head cannot grow, and no in-flight
   forward's retirement can free enough pages, the **victim is the youngest
   seated request other than the head**, prefilling rows included, with no
   victim cap. A `Loading` victim is cordoned first: its load is orphaned and
   only then do its pages count as freed.
2. **Admission barrier (strict head-of-line).** While the head is blocked,
   nothing newer is admitted, and a preempted request is not re-admitted until
   the head has grown by its next chunk (or `DECODE_RESERVE_PAGES` worth of
   pages for a decoding head) or finished. Without it, `preempt` publishes the
   victim's pages, the victim re-claims its own prefix and grows into the same
   OOM forever.
3. **Alone and stuck.** The head self-preempts only when it is the only seated
   request. It first waits up to 30 s for every pin and lease that can still
   free pages (`SAVING`, `LOADING`, export leases, lease tails of retiring
   batches), then self-preempts at most `MAX_EXTEND_OOM_SELF_PREEMPTS` times,
   then fails with `StreamError::KvAdmissionExhausted` (`RESOURCE_EXHAUSTED`).
   A self-preempted head keeps its barrier and is re-admitted alone, until it
   grows past the point where it failed. Without this, the requests behind it
   are admitted in the same round, and their prefix hits can take the huge
   pages the head needs. One request may pass the barrier first: the
   recompute waiter that closed the replica to the head (incremental output
   reserve only), since otherwise each waits for the other. While the head
   waits, `construct_batch` returns `None` with work pending and the engine
   loop parks on the wait deadline (`Scheduler::kv_wait_deadline`), not on a
   retry timer.

On a preemption the same request id re-enters the queue as a recompute; the
old pages stay pinned until the in-flight forward retires.

## Related docs

- [KV cache](kv-cache.md) — the pool this page admits requests against.
- [Scheduling](scheduling.md) — the driver loop that calls the admission gate.
- [Batching model](batching.md) — the row and step terms the reserve counts.
- [Speculative decoding](speculative-decoding.md) — the draft reach the
  reserve adds.
- [Constrained decoding](constrained-decoding.md) — the grammar matcher a
  preempted row keeps.
- [Prefill/decode disaggregation](disaggregation.md) — the import that passes
  the same gate.
