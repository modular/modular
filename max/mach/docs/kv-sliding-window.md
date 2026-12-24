# Sliding-window KV

This page is the reference for the sliding-window path of Mach's KV pool:
the `Window` leaf's reclaim rule, the anchor-window rule and the two
anchor-stride formulas. Read it
when you change how a window leaf frees slid-out pages, or how windowed
prefill chunks are admitted and reclaimed.

## Sliding-window attention

A `Window { w }` leaf frees KV pages that have slid out of the window, so its
memory is bounded by the window rather than by the full sequence. For
Gemma-4-31B the sliding layers dominate the KV footprint (50 layers of
`16x256` against 10 global layers of `4x512` per token), so windowing them is
the concurrency win.

Verified against the SM100 kernel, this needs **no kernel or MEF change**: the
kernel skips out-of-window pages at the load level (a page-aligned window start)
and indexes the lookup table by **absolute** logical slot. The engine satisfies
this contract:

- `cache_length` stays absolute (the full token count); the window mask is
  derived from absolute query/key positions.
- The window leaf's `lookup_table` stays absolute-width and absolutely indexed:
  slot `j` is always tokens `[j * page_size, (j + 1) * page_size)`. Freed head
  slots point at the null page; the kernel never dereferences them.

Each step the pool reclaims, per window leaf and request, the slots below
`align_down(min_active_q - w + 1, page_size) / page_size`, keeps the partial
boundary page, and nulls the freed slots. A freed page keeps its committed hash
(still prefix-reusable until evicted). `min_active_q` is the row's committed
position: the first query of its oldest unretired step. So a page is freed only
once it is out of window for every query of every step that has not retired.
Window demand is `ceil(len / page) - max(held_end, window_start)`, and a window
leaf reserves `ceil((w - 1) / page) + 1` pages. Reclaim happens inside `grow`
alone; there is no separate reclaim call and no idle-prefill reclaim.

Under overlap a re-dispatched decode row queries one position past the step in
flight, so its grow reclaims from the row's committed position, the first query
of its oldest unretired step. A reclaim then never frees a window page a
forward in flight reads, whoever claims the page next, and the safety does not
depend on admissions and imports claiming before the grow loop. The cost is at
most one extra window page per window leaf and row, held for one more step on
the steps that cross a page boundary; nothing extra is allocated.

Demand is per step, not per seat: a windowed chunk demands its window plus its
chunk pages from the shared pool. There is no per-class chunk cap and no
in-flight windowed reserve.

Cacheable window pages are prefix-shared. A hit at endpoint `e` needs only the
window ending at `e`; pages that slid out are ranked `Demoted` unless they lie
in an **anchor window**: the window ending at the prompt end (and at the whole
prompt when it ends on a page boundary), the windows ending at every multiple of
`S` pages, and the one ending at the branch point (see [branch-point
checkpoints](kv-prefix-cache.md#branch-point-checkpoints)). The window still
held when the request ends (its terminal depth) is released `Default` without
being an anchor window. On a plan with recurrent state the
stride is also the rung ladder's: rungs and anchor windows share one checkpoint
period, since a hit needs both at its endpoint (see [Recurrent
state](recurrent-state.md)). At commit a saving tier writes through the full
leaves' pages and the anchor windows ending at the prompt end, the whole prompt
or a stride boundary; the branch-point and terminal windows reach it only by
save-before-evict. With one attached, a window leaf can therefore hit past its
window whenever the tier holds the endpoint's window. Gemma 4 is pure sliding
(no attention sink), so no head pages are retained; a future sink model would
pin its sink pages.

A `PageCaching::Private` group keeps its window pages in its request only.
They do not enter the prefix index or tier. A hit uses the shared leaves and
rebuilds the private window; release returns its huge pages to pristine.

A `PageCaching::Replayed` group is a drafter's window, such as a DSpark draft's.
The drafter reads it only from the prompt end on, so a hit needs only the part
of the window that ends at the prompt end and lies below the hit: pages
`[(len - W) / page, hit)` of a `len`-token prompt, where `W` is the drafter's
window in tokens (from page 0 when the prompt is shorter than the window), and
none when the prompt ends a window or more past the hit
(`RuleKind::PromptEndWindow`). A hit that lacks any of those pages stops at the
first one missing, or where they start when none is resident, and the forward
rebuilds them exactly, because the draft's KV at a position is a function of the
target's state there. The rule reads at most a window of pages, and it is one
depth like every other rule, so the window sits beside full, window and
recurrent leaves. A request-private window is the one leaf refused beside it:
that window's replay below the hit would write the replayed window's pages
there.

The group keeps two windows a request in the prefix index: the one ending at
the prompt end and, at finish or preemption, the one ending at the last
committed page. A next turn that resumes at the previous prompt end claims the
part it reads. The group keeps no stride or branch-point window, and no tier
holds its pages: a hit that a tier extends needs them resident here, or stops
where the drafter starts reading. The prompt-end window is `Default`, so it
ages with the shared pages under it. The generation-end window is `Demoted`,
and so are the kept pages that a later request moves past, or passes at
admission below the pages it reads: under pressure they go before any other
page, the oldest first. The rest of its pages free when they slide out, as do
any a trimmed forward left partly unwritten.

A running request **holds** its prompt checkpoint's window: on every shared or
replayed window leaf, the pages a hit at its prompt checkpoint reads (the
window ending at the page boundary its prefill is cut at, or at the whole
prompt when that ends on one). Where the window slides past one of them, the
request keeps its reference instead of releasing it, so a long decode cannot
see it evicted before the next turn, which resumes there when it diverges right
after the prompt. Requests sharing the pages each hold them. Holds are priced
exactly: every fit check counts a page only holds reference as cached, and an
allocation that needs it drops holds first, so no allocation is refused for
them; while they last they do outrank other cached pages. See [prompt
checkpoint holds](recurrent-state.md#prompt-checkpoint-holds), which hold a
recurrent plan's prompt-end rung the same way.

The stride depends on whether the pool can save to a tier:

- **While saves can be staged** (a saving tier, dKV or the
  [host/disk tier](kv-tiers.md#tier-seam-and-page-identity), attached and
  healthy), every window leaf uses one stride, `S = 8 * max W` over the
  cacheable window leaves. That is main's `--dkv-offload-stride-windows`
  default for the widest window, tuned for the store's bytes, and `8W` for a
  model with one window size. A hit needs every window leaf at the same depth,
  so a per-leaf `8W` would save anchors of a narrow window that can hit only
  while the wider window's `Demoted` pages at that depth stay resident. With
  MiMo-V2.6-Flash + DFlash those are seven of every eight 1-page target
  windows, about 44% of the tier's write bytes at TP1-4.
- **Otherwise** (no saving tier: none attached, a dKV bring-up that continued
  without the tier, or a faulted pipeline stage tier), an anchor buys only a
  local hit and is paid for in the arena that holds the history it indexes.
  Every window leaf then uses one stride,
  `max(8 * max W, min(ceil(8 * sum(W * d_w) / sum(d_f)), 16,384 tokens))` in
  pages, over the window leaves' windows `W` and page bytes `d_w` and the full
  leaves' page bytes `d_f`. Anchor windows then cost at most an eighth of the
  full-attention KV over their stride, unless the 16,384-token cap binds.

At `S = 8W` the anchors of MiMo-V2.6-Flash outweighed its whole full-attention
history (1.08x the bytes), and Gemma-4-31B's 1.25x, so without a saving tier
they crowded the history they index out of the pool. Locally MiMo anchors every
70 pages (8,960 tokens) at TP1-4, or 105 with DFlash, and Gemma 4 every 128
(16,384), where the cap binds: Gemma-4-31B's anchors still cost 0.62x its
full-attention KV over the stride, and Gemma-4-12B's 1.25x. The cost is a
shallower hit for a request that diverges from cached history where no anchor is
left (a fork, a shared system prompt, or an earlier prompt end that a longer
request has since moved past), once the `Demoted` windows there are gone: up to
the stride instead of up to `8 * max W`. Non-anchor windows stay cached as
`Demoted`, so with spare memory such hits still land anywhere.

## Related docs

- [KV cache](kv-cache.md) — the pool whose window leaf frees slid-out pages.
- [Prefix cache](kv-prefix-cache.md) — the anchor windows and branch points.
- [KV tiers](kv-tiers.md) — the tier seam and the page identity it keys on.
- [Recurrent state](recurrent-state.md) — the rung ladder an anchor shares.
- [dKV](dkv.md) — the tier the anchor windows are written through.
