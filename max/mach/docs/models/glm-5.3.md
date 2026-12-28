# GLM-5.3

Mach serves `RadixArk/GLM-5.3-NVFP4` on eight B200 GPUs from a `max export`
pipeline artifact through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
Attention runs TP8 and the experts EP8 at DP1, the shape of the MAX recipe
`glm_5_3_nvfp4_tp_ep_8x_b200.yaml` in the `glm5_1_modulev3/recipes/`
architecture directory. Clients see `RadixArk/GLM-5.3-NVFP4` unless
`--served-model-name` overrides it.

Mach serves the checkpoint only from a `max export` artifact. The measurements
on this page that name no artifact are recorded measurements from earlier
builds (TP8, EP8/DP8, the DCP builds and the HiSparse builds), not a current
reference.

GLM-5.3 is a DeepSeek-V3.2 derivative: 78 MLA layers with a DSA lightning
indexer, three dense MLPs, then MoE layers of 256 NVFP4 routed experts plus
one bf16 shared expert. The checkpoint's layer 78 is the NextN head that
drafts for MTP speculative decoding.

## State and KV

The export records three KV groups in one allocation class, so they share
page IDs and one page table:

| Group | Contents                                       | Per token per layer      | Layers |
|-------|------------------------------------------------|--------------------------|--------|
| 0     | MLA latent (`kv_lora_rank + qk_rope_head_dim`) | 576, `--kv-cache-format` | 78     |
| 1     | Indexer keys                                   | 128, FP8 (pinned)        | 21     |
| 2     | Indexer key scales                             | 1, `float32` (pinned)    | 21     |

Only the 21 `full` layers of `indexer_types` run the indexer, so only they
hold an indexer slot. Group 2 has no input record of its own: the indexer's
record carries its pages, page stride and page table, in the order
`KVCacheInputsPerDevice` declares them. Under MTP the draft adds one layer of
each group.

### NVFP4 KV cache

With `--kv-cache-format float4_e2m1fn` at export, the latent is stored as
MAX's NVFP4 layout: the 512 latent dims as E2M1 with one E4M3 scale per 16
elements, and the 64 rope dims as FP8, because the rope dims
dominate the attention scores and lose accuracy in E2M1. A token's row is 320
bytes of values plus 32 bytes of scales, against 576 for FP8. The indexer
keeps its FP8 keys and `float32` scales.

The scales are a fourth group, after the indexer's, which the latent's record
carries in three extra slots. Under MTP the drafter's latent packs too, and its
scales group follows the drafter's groups. The FP8 checkpoint
(`zai-org/GLM-5.3`) cannot pack: MAX reads an NVFP4 latent only with BF16
attention weights.

Sparse prefill over an NVFP4 latent converts the step's context to FP8 once,
into scratch the graph allocates outside the KV pool. The pool sizing reserves
it, about 272 MiB per GPU at 8192 tokens per step (not under
[DCP](#decode-context-parallelism), whose prefill reads the packed rows). The
bound follows `MODULAR_MLA_NVFP4_PREFILL_CONVERT_RATIO` and
`MODULAR_MLA_NVFP4_PREFILL_CONVERT_MAX_ROWS`, which the export also reads, so
set them alike at both, or leave both unset.

## Export and serve

Export with `--quantization-encoding float4_e2m1fnx2`. Expert parallelism uses
the P2P backend: GLM's layers reduce-scatter tokens before dispatch (see
[expert parallelism](../expert-parallelism.md)). For an
[NVFP4 KV cache](#nvfp4-kv-cache), pass `--kv-cache-format float4_e2m1fn`; for
an FP8 cache, `float8_e4m3fn`. The artifact records the devices, EP, sizes, KV
format and MTP, so the engine takes none of those flags.

The MTP build exports the fused graph with the recipe's draft settings:

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=90 ./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path RadixArk/GLM-5.3-NVFP4 --prefer-module-v3 \
  --devices gpu:0,1,2,3,4,5,6,7 --ep-size 8 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float4_e2m1fn \
  --max-batch-size 32 --max-length 1048576 --max-batch-input-tokens 8192 \
  --speculative-method mtp --num-speculative-tokens 5 --draft-proposal sampled \
  --enable-structured-output \
  --output ~/artifacts/glm53-nvfp4-mtp.m

MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=90 ./bazelw run --config=release //max/mach:run -- release \
  --model-id RadixArk/GLM-5.3-NVFP4 --weights <RadixArk/GLM-5.3-NVFP4 snapshot> \
  --model ~/artifacts/glm53-nvfp4-mtp.m \
  --device-memory-utilization 0.85 --enable-chunked-prefill --enable-prefix-caching \
  --address 0.0.0.0:50051
```

Without `--speculative-method` and its draft flags the export builds the base
graph, which serves with the same engine flags.

The artifact's `spec_decoder` graph carries the whole target, so it runs every
text forward: context steps without drafts, then verify steps. No
`--spec-model-path` is needed, because the draft is the checkpoint's own NextN
layer. The artifact holds its own `ep_init` graph, which the boot runs before
it sizes the pool.

Mixed verify is opt-in: add `--enable-in-flight-batching`. The boot
verifies on prompt steps because the export records
`verify_takes_prefill_rows`
([mixed verify](../speculative-decoding.md#in-flight-batching--spec)).

For [DCP4](#dcp-groups-smaller-than-tp) with
[PCP](#prefill-context-parallelism), add
`--decode-context-parallel-degree 4 --prefill-context-parallel` to the export
(`--decode-context-parallel-interleave` sets the interleave) and serve it with
the same engine flags. Every `max` entry point takes the context parallel
flags, but only an engine serving the artifact honors them: MAX's own KV cache
manager doesn't split positions yet, so `max serve` and `max generate` refuse
them. The artifact records the split on each KV cache and the PCP limits in its
`engine_config`, and the boot pages the cache and warms PCP from them.

Verify steps over an NVFP4 latent run eagerly until the artifact boot captures
sparse MLA over an NVFP4 cache (MXSERV-1032). Under PCP the boot also refuses
capture when a verify row (K + 1) is wider than PCP's rows per request.

The smoke rows of the [FP8 build on 8xMI355](#fp8-on-8xmi355) and of GLM-5.2
NVFP4 (`nvidia/GLM-5.2-NVFP4`, the same architecture with an FP8 KV cache)
export and serve artifacts the same way.

For [per-row verify](#per-row-verify) with adaptive widths, use
`--num-speculative-tokens 1,5` and add `--per-row-verify` and
`--adaptive-speculative-min-batch-size 2`.

Front the engine with the Rust orchestrator using `--format-spec glm5_3`
([orchestrator serving](../orchestrator-serving.md)). This splits reasoning
into `reasoning_content`.

GLM-5.3's chat template has no reasoning off switch. As in MAX Serve,
`enable_thinking: false`, `thinking: false` or `reasoning_effort: "none"`
renders the template's lowest effort rung (`low`) instead.

### Per-row verify

The MTP export also takes `--per-row-verify`; the graph scores each draft
position head-free from the proposer's own head logits. `max export` refuses the
flag on a HiSparse build and at a data parallel degree above 1 that is below the
device count, which leaves more than one device per replica. The checked layouts
are TP8 at the default degree 1, DP8 at `--data-parallel-degree 8`, and DCP8 at
degree 1. The flag is opt-in and off by default: without it the artifact records
no `per_row_verify` and the engine runs the plain verify. It acts at a width
below K, from a width list in `--num-speculative-tokens`, from
`--num-speculative-tokens-per-batch-size`, or from the export's adaptive ladder.
With none, the boot refuses the per-row export, since the graph would run at
full budget on every step and narrow nothing
([per-row verify](../speculative-decoding.md#per-row-verify)). The export
records this graph's mixed width, K unless
`--num-speculative-tokens-mixed-batch` narrows it, so a boot started with
`--enable-in-flight-batching` serves mixed steps beside per-row rows and
verifies each at that width.

The adaptive ladder is the artifact recipe's narrowing source:
`--num-speculative-tokens 1,5` names the widths the controller chooses between,
with K set to 5. Use an inclusive range such as `1-5` to include every width
between the endpoints. With `--adaptive-speculative-min-batch-size 2`, decode
batches smaller than two rows stay at the widest width. The export records the
pair beside the per-row marker as `adaptive_verify_widths` and
`adaptive_verify_min_batch_size`, and the ladder's widths are the widths the
export captures. The full per-row + adaptive recipe:

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=90 ./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path RadixArk/GLM-5.3-NVFP4 --prefer-module-v3 \
  --devices gpu:0,1,2,3,4,5,6,7 --ep-size 8 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float4_e2m1fn \
  --max-batch-size 32 --max-length 1048576 --max-batch-input-tokens 8192 \
  --speculative-method mtp --num-speculative-tokens 1,5 --draft-proposal sampled \
  --per-row-verify \
  --adaptive-speculative-min-batch-size 2 \
  --enable-structured-output \
  --output ~/artifacts/glm53-nvfp4-mtp-per-row.m
```

The DP8 x EP8 and DCP8 layouts export the same recipe with their own flags.
At DP8 add `--data-parallel-degree 8` and `--max-length 131072`: the
per-row DP8 boot refuses 1048576 at every utilization. Its geometry check
wants 1,446 huge pages for one max-length request; the pool holds 708 at
utilization 0.90 and about 1,155 at 1.0. At DCP8 add
`--decode-context-parallel-degree 8 --decode-context-parallel-interleave 128
--prefill-context-parallel`, as the
[decode context parallelism](#decode-context-parallelism) section describes;
DCP8 boots at 1048576. Serve each artifact under the model id its layout
section names.

Serving it is the artifact serve above with `--model` pointed at the
per-row artifact: the artifact carries the whole recipe, and no serve
flag re-arms it.

The per-row graph packs each row's picked prefix into one verify of
`B * w` drafts, so the target forward runs the packed extent, not
`B * K`, and a narrow step costs less.

## Vocabulary

The tokenizer has 154,856 ids, and `lm_head` pads to 154,880 rows. MAX masks
the 24 padding rows only when it can read the tokenizer at export. The text
config's `vocab_size` bounds token ids at the engine.

## Decode context parallelism

The numbers below were measured on 8xB200 on earlier DCP builds,
and are a point-in-time record, not current reference.

DCP8 serves the TP8 x EP8 graph with decode context parallelism over the
eight attention ranks: each rank stores one eighth
of every request's KV positions (latent, indexer keys and scales) instead of a
full copy, so the node holds about 6.7x the tokens (11.7M against 1.73M at FP8
KV). Every rank scores its own indexer keys, the ranks merge the top 2048
exactly, and attention merges by log-sum-exp.

Export with `--decode-context-parallel-degree 8`; the artifact records the split
on each KV cache, and the engine serves it with the flags of [export and
serve](#export-and-serve). Add `--prefill-context-parallel` to the export for
[prefill context parallelism](#prefill-context-parallelism), which is off by
default. A scheduler page is 1024 tokens (128 rows on each rank). Prefix caching
works, and so does the host/disk tier (`--host-offload-max-gb`): no DCP leaf is
replicated across TP, so the tier's block for a logical page is all eight ranks'
128-row device pages, offloaded and onloaded together under the page's chain
key, so a host block is eight device pages. dKV (`--dkv-endpoint`) serves the
same way: a store block is one device page per rank of a DCP group, keyed by the
logical page's chain key. With a DCP group smaller than TP (DCP4), every group
holds the same pages, so dKV stores only the first group's (tenant GPUs and
store regions are that group's devices), and a load lands on the first group and
is copied device to device to the others before the request runs. The store is
keyed per layout (the logical page, the DCP degree and its position interleave),
so DCP8, DCP4 and TP8 engines never read one another's blocks.

`--decode-context-parallel-interleave` sets how many consecutive positions a
rank owns before the next rank's turn, so position `p` lives on rank
`(p / interleave) % dcp`. The default, 1, stripes tokens. 128, the device page
rows, stripes whole pages, the layout disaggregated serving moves between
ranks. The value must divide `--kv-cache-page-size`, and it needs
`--decode-context-parallel-degree` above 1. The artifact records it in each
cache's `context_parallel` record.

DCP serves at `--device-memory-utilization 0.85`, as TP8 does. Every rank
attends all 64 heads, so each layer's prefill pool is 2-3x TP8's (9.2 GiB for
a shared-indexer MoE layer, 10.8 GiB for a dense layer and 13.7 GiB for a
full-indexer MoE layer at a 32K-token step). A layer frees its pool on the
stream before the next layer allocates, but a larger pool does not fit the
block a smaller one freed, and those pages reach the shared pool only after
the stream's event fires. Until MAX-1123 that OOMed at 0.85, so DCP ran at
0.75. The memory manager now remaps the stream's own freed pages, plus what
the shared pool adds, into a fresh address range on such a miss. Stream order
makes the reuse safe without a host synchronize. Each remap logs one
`[mm_remap]` line. A 32K-token step still remaps a few times per device
(small buffers that outlive a layer split the freed pools), and each remap
costs 30-180 ms of mapping, so 32K-token prefill at 0.85 is slower than at
0.75 for now. 0.90 is not measured with this allocator.

The [NVFP4 KV cache](#nvfp4-kv-cache) works under DCP: pass
`--kv-cache-format float4_e2m1fn` to the DCP export. The
scales group shards by position with the latent, so each rank stores its
positions' packed rows and their scales at the same local slot. The DCP
indexer returns each selection's scale-pool row beside its value row, the
top-k merge keeps the pairs together, and attention reads the packed rows
through the sparse decode op's NVFP4 path. Without
[prefill context parallelism](#prefill-context-parallelism) every DCP step
runs that decode op, prefill included, so the one-time FP8 conversion of the
[non-DCP prefill](#nvfp4-kv-cache) never runs and its scratch is not
reserved; with it (opt-in at export), prefill steps run the non-DCP
prefill op and the boot reserves the conversion as TP8 does. On 8xB200 at
`--device-memory-utilization 0.75` and 16384 tokens per step, measured on a
DCP-only export before the boot reserved the conversion, the DCP8
latent pool held 14,294 pages (about 14.6M tokens) against 8,218 (about 8.4M)
at FP8 KV, 1.74x, and gsm8k (160 questions) scored 0.981 against 0.975. The
reserve now takes a few hundred MiB per device out of that pool.

Every rank attends all 64 heads, and by default it computes their queries itself
from replicated `q_b_proj` and `kv_b_proj` weights, as vLLM defaults GLM-5.x.
`--no-dcp-q-replicate` shards those by head as under TP instead: each rank
absorbs its own eight heads (`q_nope @ w_kc`) and the group all-gathers them.
Either way the
ranks merge latent outputs and each applies its own heads' `w_vc`. The merge is
one packed all-to-all per layer: each rank sends every other rank its partial
outputs and log-sum-exps for that rank's eight heads and merges what it
receives. On the production coding workload the gathered query frees about 6 GiB
of replicated weights per GPU (7.5% more KV tokens at boot), but costs 8-14%
decode TPOT and a fifth more 32K prefill time than the replicated one.

By default each rank owns one position in turn (interleave 1).
`--decode-context-parallel-interleave 128` gives each rank runs of 128
positions instead, one whole device page, so rank `r`'s page `k` holds the TP8
build's page `8k + r`: the layout a handoff from a non-DCP prefill engine
needs. Add the MTP flags to the same export for MTP; the NextN caches take
this interleave. The interleave must divide the 128 device page rows. The
earlier DCP8 build at interleave 128 served disaggregated roles: it
imported an unsharded prefill by that page map and exported to a DP8 decode
engine, which gathered its page `8k + r` from rank `r`'s page `k`
([DCP handoffs](../disaggregation.md#across-decode-context-parallelism)). No
artifact recipe for that pairing is qualified yet. Interleave 128 is not
measured on GPU: it balances short requests worse than interleave 1, since a
request's first 128 positions all sit on rank 0.

Overlap scheduling works under DCP: the DCP4 smoke row serves its MTP
artifact with overlap, which runs the artifact's feed graph
([graph capture and overlap](#graph-capture-and-overlap)). The host builds the
overlapped step's cache lengths and page table before the step in flight
retires; under DCP these are global, and every rank derives its own rows from
them in the graph, so overlap needs nothing DCP-specific.

On the production coding workload (#105372) at 8 concurrent requests, the
captured DCP8 build at interleave 1 decodes at a TPOT p50 of 20.4 ms without
overlap and 33.5 ms with it (95.8 ms eager without overlap). The gap is not
DCP's: 74% of that workload's requests declare tools, so their rows carry a
grammar, and plain overlap keeps a grammar row out of the step launched behind
its own until that step commits ([grammar rows][grammar-rows]). Those rows
decode every other step: overlapped decode batches averaged 5.1 rows against 7.3
without overlap, and the grammar drains took 14% of the run. Serve DCP8 without
overlap on tool-heavy traffic. Gated grammar masks, which let those rows join
the step behind theirs, are not measured on this workload yet.

[grammar-rows]: ../constrained-decoding.md#grammar-rows-canonical-commits-and-plain-continuations

Decode step time on the DCP8 build at interleave 1 (`engine-benchmark`, ISL
32,768, OSL 256, in-flight batching on, prefix caching off): 81.3 ms eager
against 14.6 ms captured at batch 1, and 88.8 ms against 23.4 ms at batch 32.

MTP works under DCP: add the context parallel flags to the
[MTP export](#export-and-serve), as the DCP4 smoke row does. The NextN layer
reuses the target's sparse MLA and indexer layers, so its own caches shard by
position like the target's: one layer of each group, 1024-token scheduler pages,
128 rows per rank. vLLM shards the draft layer the same way. A replicated draft
layer would need its own non-DCP store, indexer and attention path in the same
graph. It would also cost each rank a full layer of every request's latent,
about 10% on top of the sharded target's 78 / 8 layers, against an eighth of a
layer sharded.

A verify step's K + 1 tokens per request each get their own indexer selection
and attend through their own per-token count, as a prefill chunk's tokens do
under DCP. Without DCP, draft steps after the first reuse step 0's indexer
selection. Under DCP each draft step runs the NextN layer's indexer itself:
on gsm8k at K = 5 the reused selection accepted 2.7 tokens per verify step
against TP8's 3.5, and a fresh selection per step accepts 3.3. Where the rest
of the gap comes from is open.

The DCP ops read no per-step host value, so the fused graph's verify steps can
be captured. Earlier builds captured them; the artifact boot runs verify
over an NVFP4 latent eagerly until MXSERV-1032. The attention op's split-K bound
is a constant, each rank's index is a per-device constant, and the
partial-output all-to-all and the top-k merge size everything from the step's
token count, which the capture key fixes. A verify row of K + 1 tokens up to
eight stays in the sparse MLA kernel's folded verify regime; past eight the
kernel's split-K count follows the cache, so capture under DCP is refused for
`--num-speculative-tokens` above 7. Speculation other than the fused MTP graph
is refused.

Mixed verify (`--enable-in-flight-batching`) served on the DCP8,
DCP4 and DCP2 MTP builds as on TP8, and the mixed step ran eager:
the DCP attention and indexer ops now run their decode rows and their
prefill rows as two views, so each view's grid follows its own rows, and the
attention op's split-K count too. With the flag on, short-prompt,
decode-heavy serving pays in TTFT, and somewhat in step time.

Without MTP, plain decode captured on the earlier DCP8 builds as at TP8:
one graph per batch size and split shape (190 at batch 32), and capture pins
the indexer's host cache bound to `--max-length`, since the DSA indexer sizes
its score rows from it. The DCP attention op sizes split-K from the batch
and a constant bound on each rank's share of the top-k
(`ceil(2048 / dcp) + 16`), not from the cache length, so one graph per
batch size serves every cache length. On 8xB200 gsm8k matches eager
(0.975 ± 0.009 captured against 0.981 ± 0.008 eager), and
`max_graph_capture_replay_outcome_count_total{outcome="hit"}`
counts the replayed steps.

### Prefill context parallelism

Under DCP alone every rank attends every prompt row with all of its group's
heads over its eighth of the keys, and the ranks merge `T x 64 x 512` partial
outputs per layer, so a DCP8 prefill falls further behind TP8's as the
prompt grows: a 32K-token prompt's TTFT is 1505 ms on DCP8 against 1074 ms
on TP8 (8xB200, NVFP4, 8192-token steps).
Prefill context parallelism (PCP, opt-in at export) splits each prefill
step's rows over the DCP group instead, inside the attention only:

1. Each rank takes a contiguous run of the step's rows (ceiling-first, as a
   reduce-scatter splits them) and projects its query, latent and indexer
   keys for those rows only.
2. The group all-gathers the chunk's raw latent rows and indexer keys. Each
   rank stores the positions it owns into its DCP cache with the fused
   RoPE/RMSNorm/quantize store (NVFP4 or FP8), so the cache keeps DCP's
   layout, and every position into a per-step whole-context scratch cache.
3. A chunk with a cached prefix (a chunked long prompt, or a prefix hit)
   first gathers the prefix into the scratch: each rank packs the rows it
   owns, the group all-gathers them once per layer, and each rank unpacks
   every position. Without a prefix the plan sizes the packed rows at one
   and every offset is zero, so the pack and unpack write nothing.
4. The non-DCP sparse indexer and prefill ops attend the rank's queries over
   the scratch, each request's cache length shifted to the rank's first row,
   so RoPE and the causal mask see global positions; the top-k is local, with
   no merge. Each rank applies its group's `w_vc`, and one all-to-all moves
   the output from row-sharded to head-sharded in batch order, the layout the
   DCP merge leaves, so `o_proj` and the MoE are unchanged.

Decode and verify steps stay on DCP. The graph predicates each step's rows
rather than branching: an in-graph host predicate gives every row to PCP
when the step has at least 7,168 rows, averages more than eight rows per
request, and sums at most 262,144 context tokens, each request page-aligned,
and every row to DCP
otherwise, so a single 4K-token prompt stays on DCP. Every layer's
attention runs both paths, PCP over the step's trailing rows and DCP over
the leading rest, and joins their outputs before `o_proj`, so the rest of
the layer is shared. The DCP rows are a slice from row 0, so a decode
step's DCP path stays copy-free, and the path with zero rows launches no GPU
work. The plan (row split, restore index, scratch caches) is built once per
step, above the layers, and takes no host copy; on a step that does not run
PCP it sizes the scratch at one page and the prefix at no rows, so a decode
or verify step's capture records only its few small kernels. With no
`ops.cond` in the graph, weight-only math stays at the top level, where the
compiler lifts it to init as usual.
A separate prefill graph would need mach to route steps between two MEFs and
bind the exported weights twice; predication keeps one MEF and one capture.
The fused MTP graph's draft prefill predicates the NextN layer's rows the
same way, with its own plan.

PCP is off by default. Add `--prefill-context-parallel` to the DCP export to
turn it on; it needs a replicated query, BF16 MLA weights and one data-parallel
replica, and the export refuses it otherwise. Interleave 1 is the measured
layout; interleave 128 was for a disaggregated prefill tier on earlier
builds. On a prefill step below the PCP gate the predicated graph still
pays PCP's per-layer host work (see the measurements below), so a DCP export
only runs it when asked. Serve a PCP export as DCP alone: the artifact's
`engine_config` records `prefill_context_parallel`, and the boot reads it and
sets the cache up for the split. The boot's memory ledger then measures the
NVFP4 prefill conversion and the step's scratch caches, packed prefix and
gathered prefix outside the KV arena with one more warmup prefill on its
stand-in cache: the most rows that still take PCP, their page-aligned context
summing to the 262,144-token cap or to `max_seq_len` per row if that is shorter.
They need no separate budget. Without the flag (or under
`--no-prefill-context-parallel`) the boot runs no such warmup. PCP is off under
data parallelism: it splits one replica's rows, and per-replica splits are a
follow-up.

On 8xB200 (NVFP4 weights and KV, no MTP, prefix caching on, 8192-token
steps), the same DCP8 export with and without `--prefill-context-parallel`
(TTFT is the median of 3 cold requests; decode uses 8K-token prompts):

|                                     | DCP8      | PCP8     |
|-------------------------------------|-----------|----------|
| Prefill 2K, TTFT                    | 120.5 ms  | 127.9 ms |
| Prefill 2K with the 2K cached, TTFT | 92.2 ms   | 136.0 ms |
| Prefill 8K, TTFT                    | 443.7 ms  | 291.5 ms |
| Prefill 32K, TTFT                   | 1505.1 ms | 770.3 ms |
| Prefill 8K on a 32K prefix, TTFT    | 451.8 ms  | 298.4 ms |
| Decode TPOT, batch 1                | 14.63 ms  | 14.89 ms |
| Decode TPOT, batch 128              | 27.59 ms  | 27.87 ms |

PCP cuts 8K TTFT by 34% and 32K by 49%, and decode stays within 2%. Short
steps pay for predication: every step dispatches the PCP path's ops on the
host, even with zero PCP rows, which costs 7 ms on a cold 2K prompt and
44 ms on a 2K prompt whose prefix is cached. That short-step host cost is why
PCP is opt-in.

### DCP groups smaller than TP

The DCP degree can be any divisor of the attention TP degree. DCP4 serves the
TP8 x EP8 graph with groups of four ranks: `--decode-context-parallel-degree 4`
at export, and otherwise the DCP8 commands, MTP included (see
[export and serve](#export-and-serve)). Rank `r` holds DCP
rank `r % dcp`, so the TP8 ranks form 8/dcp groups of contiguous ranks. Each
group stores every request's positions once, sharded by position across its
ranks, and the groups hold identical copies: the scheduler page is `128 x dcp`
tokens, 128 rows on each rank, and every rank of a group writes the same
positions as its peer in every other group. The node holds about `dcp` times the
TP8 tokens: with NVFP4 KV, no MTP and the default utilization, the latent pool
holds 14.2M tokens at DCP4 against 3.5M at TP8 and 26.8M at DCP8 (4.1x and 7.7x
TP8; DCP4 replicates half of DCP8's query weights, so it keeps a little more
memory for pages).

`engine-benchmark` on the same exports (ISL 8192, OSL 256, capture on, prefix
caching off) puts DCP4 between TP8 and DCP8. Decode TPOT p50 in ms:

| Concurrency | TP8   | DCP4  | DCP8  |
|-------------|-------|-------|-------|
| 1           | 10.84 | 14.06 | 15.34 |
| 8           | 14.27 | 16.77 | 18.29 |
| 32          | 16.72 | 19.98 | 21.73 |

Prefill runs at 30.0K tokens/s at DCP4 against 35.0K at TP8 and 23.7K at DCP8
(8192-token steps); a 131,072-token prompt's TTFT is 4.67 s at DCP4 and TP8
and 5.55 s at DCP8.

The model mesh stays the TP mesh. The attention layer views the same devices
as a `(tp, dcp)` mesh of 8/dcp groups by dcp ranks. On that view the replicated
query's `q_b_proj` and `kv_b_proj` are sharded by head across groups and
replicated within one, so each rank computes its group's `64 x dcp / 8` heads;
the partial-output all-to-all and the indexer's top-k gather run along the
`dcp` axis, one launch for every group. The merged output comes back sharded by
head over all eight ranks, as `o_proj` expects under TP. The view moves no data.
A gathered-query export (`--no-dcp-q-replicate`) all-gathers the absorbed
heads within each group.

The host tier stores one copy per DCP rank: the first `dcp` ranks' device pages
are the distinct shards of a logical page, offload reads them, and onload writes
them and copies each to the same rank of the other groups device to device. A
host block is `dcp` device pages.

## Memory

`--device-memory-utilization` is a fraction of the memory manager's budget,
not of the card: with the manager on, the runtime reports its budget as the
device total. The KV pool is that fraction of the budget, less the resident
bytes (weights and EP buffers, about 64 GiB per B200), a 6 GiB transient
reserve, and the allreduce signal buffers. Boot refuses a pool that cannot
hold one `--max-length` request, which at 1,048,576 tokens is 1,266 huge
pages of 38.39 MiB, about 47.5 GiB.

Recorded measurement from an earlier build with fused MTP at
`--max-length 1048576`, FP8 KV, on 8xB200:

| Manager percent | Utilization | Pool per device | Huge pages | Tokens  |
|-----------------|-------------|-----------------|------------|---------|
| 80              | 0.75        | about 37 GiB    | about 990  | refused |
| 90              | 0.75        | 50.3 GiB        | 1,340      | ~1.11M  |
| 90              | 0.85        | 65.9 GiB        | 1,756      | ~1.45M  |
| 90              | 0.90        | 74.2 GiB        | 1,977      | ~1.64M  |

MAX's graph-API GLM-5.3 at utilization 0.75 sizes a 59.9 GiB pool from the
same budget. The serve commands above use a 90% manager and 0.85, which
clears the boot check with room for concurrent long requests.

## Graph capture and overlap

The artifact boot captures decode and verify steps through its one capture
runner, as [serving a pipeline
artifact](../serving.md#serving-a-pipeline-artifact) describes. Verify steps
over an NVFP4 latent run eagerly until MXSERV-1032 (see [export and
serve](#export-and-serve)). Overlap runs the
artifact's feed graph, which the export stores as a graph role ([overlap
scheduling](../overlap-scheduling.md#the-pipeline-artifact-boot)).

## Data-parallel prefill (EP8/DP8)

The DP8 build serves the same checkpoint and weights as eight one-GPU attention
replicas sharing EP8 experts, a shape meant for the prefill tier of a
disaggregated deployment. Each request runs on one replica, so its whole KV
cache and prefill scratch live on one GPU. That, not the TP8 limits above, sets
the maximum length.

Export with `--data-parallel-degree 8`. `--max-batch-size` and
`--max-batch-input-tokens` at export are per replica, and the engine counts
them across all replicas, so it takes eight times the exported values from the
artifact's `engine_config`. Every forward plans its transient buffers for the
per-replica budget on each replica.

A data-parallel step pads every replica to the widest one's rows.

The maximum length depends on the KV cache format. Recorded on an earlier
build:

| KV cache | `--max-length` | KV per 128-token page | One max-length request | `--device-memory-utilization` |
|----------|----------------|-----------------------|------------------------|-------------------------------|
| FP8      | 131,072        | 5.82 MiB              | about 6 GiB            | 0.75                          |
| NVFP4    | 1,048,576      | 3.69 MiB              | about 29.6 GiB         | 0.78                          |

A 1M request with an FP8 cache needs about 47 GiB on one GPU. Boot accepted
that only from utilization 0.88, which left about 18 GiB for prefill scratch,
and long prefills then failed a fixed 7.75 GB per-step allocation. With FP8 at
131,072, utilization 0.85 failed the same allocation on every second or third
fresh prefill near 100k tokens; 0.75 left about 39 GiB free and did not. NVFP4
at 0.78 held one 1M request with about 36 GiB free.

Measured on 8xB200 with the NVFP4 cache at 0.78, one fresh prompt at a time
alongside two short decodes, prefill ran at 7,000 to 9,000 tokens per second
on one replica: 189k tokens in 22 seconds, 467k in 51, and 1,044,759 in 153.
A needle-in-a-haystack grid of seven lengths from 12.5k to 863k tokens and
five needle depths retrieved every needle. One trial first refused a needle
worded as a secret passcode, and passed when it was reworded.

The smoke row of the DP8 build with MTP, K = 5 and mixed verify exports 2048
prompt tokens per replica, 16384 for the node. The warmups that budget sizes
leave the KV pool room for one 1M-token request; 4096 per replica does not. The
per-step temporary needs the memory-manager-only mode, and 0.85 utilization
keeps a margin for one 1M request:

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=90 MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY=1 \
MODULAR_OVERLAP_SHARED_EXPERT=0 ./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path RadixArk/GLM-5.3-NVFP4 --prefer-module-v3 \
  --devices gpu:0,1,2,3,4,5,6,7 --ep-size 8 --data-parallel-degree 8 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float4_e2m1fn \
  --max-batch-size 32 --max-length 1048576 --max-batch-input-tokens 2048 \
  --speculative-method mtp --num-speculative-tokens 5 --draft-proposal sampled \
  --enable-structured-output \
  --output ~/artifacts/glm53-nvfp4-dp8-mtp.m

MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=90 MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY=1 \
MODULAR_OVERLAP_SHARED_EXPERT=0 ./bazelw run --config=release //max/mach:run -- release \
  --model-id RadixArk/GLM-5.3-NVFP4 --weights <RadixArk/GLM-5.3-NVFP4 snapshot> \
  --model ~/artifacts/glm53-nvfp4-dp8-mtp.m \
  --device-memory-utilization 0.85 --enable-chunked-prefill --enable-prefix-caching \
  --enable-in-flight-batching \
  --address 0.0.0.0:50051
```

In a disaggregated deployment the decode tier receives this KV, so it runs the
same KV cache format.

## FP8 on 8xMI355

The blockwise-FP8 checkpoint `zai-org/GLM-5.3` serves on eight MI355X GPUs from
its `max export` artifact through `engine-executor`, with the NVFP4 build's
TP8/EP8 shape. FP8 quantizes every linear layer,
each with a `weight_scale_inv` beside its weight, and the weight rules keep
the quantized MLA projections under their checkpoint names. The artifact
records the devices, EP, sizes, KV format and MTP, so the engine takes none of
those flags.

MTP uses the same fused graph as the NVFP4 build. The AMD sparse MLA decode
kernel takes one query token per sequence, so a verify step, with K + 1 tokens
per row, runs through the sparse prefill branch, which attends each token over
its own top-k rows. Under EP the export records a per-step prefill budget of
`8192 - 32 * 6`, 8000 tokens: each verify row holds its anchor and five drafts.

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path zai-org/GLM-5.3 --prefer-module-v3 \
  --devices gpu:0,1,2,3,4,5,6,7 --ep-size 8 \
  --quantization-encoding float8_e4m3fn --kv-cache-format float8_e4m3fn \
  --max-batch-size 32 --max-length 131072 --max-batch-input-tokens 8192 \
  --speculative-method mtp --num-speculative-tokens 5 --draft-proposal sampled \
  --enable-structured-output \
  --output ~/artifacts/glm53-fp8-mtp.m

MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=90 ./bazelw run --config=release //max/mach:run -- release \
  --model-id zai-org/GLM-5.3 --weights <zai-org/GLM-5.3 snapshot> \
  --model ~/artifacts/glm53-fp8-mtp.m \
  --device-memory-utilization 0.75 --enable-chunked-prefill --device-graph-capture \
  --address 0.0.0.0:50051
```

Without the speculative flags the export builds the base graph, which serves
with `--no-device-graph-capture`.

Mixed verify is opt-in here as on the [NVFP4 build](#export-and-serve): add
`--enable-in-flight-batching`. At DP1 a mixed step reserves one token
per prefill row out of the prefill budget
([mixed verify](../speculative-decoding.md#in-flight-batching--spec)).

The artifact boot has been run at `--device-memory-utilization` 0.75 only. On
an earlier build, from 0.85, Mach's default 0.90 included, verify capture
stopped after a few graphs and the engine served eager context steps about
10x slower with no warning (ENABLE-2984, KERN-3892).

Decode rate per request on 8xMI355X, 1,024-token prompts, 512 output tokens,
recorded on an earlier build:

| Requests | No MTP | MTP, eager | MTP, captured (0.60) |
|----------|--------|------------|----------------------|
| 1        | 10.5   | 28.5       | 113.7                |
| 4        | 10.4   | 28.0       | 92.3                 |
| 16       | 10.4   | 29.4       | 53.6                 |

## HiSparse

Hybrid HiSparse lets a decoding request under pool pressure give up the GPU
copy of its older latent pages to a pinned host mirror and read back only the
rows its indexer selects, through a per-request hot buffer. The graph changes
only by taking three more input groups: the host table and the hot table,
staged each step like the lookup tables, and the host mirror, bound once at
boot. The indexer and the top-k stay as they are.

mach serves HiSparse only from a pipeline artifact. `max export
--hisparse-offload` marks the latent leaf for the mirror and tags the graph's
`hisparse` inputs, at TP8/EP8 and at EP8/DP8, with or without MTP.
engine-executor serves the export with `--hisparse-host-gb <GiB>` and reads
the hot pages from the hot table's width. Under EP8/DP8 each one-device
replica stages its own rows' tables and hands out its own eighth of the
mirror's pages. Under MTP the drafter's latent stays resident, so only the
target's latent leaf offloads. See
[sparse offload](../kv-tiers.md#sparse-offload).

The flag needs an FP8 latent: the export and the boot refuse
`--kv-cache-dtype float4_e2m1fn`.

## Pipeline stages

A `max export` pipeline artifact serves GLM-5.3's layers as TP1 stages, with
its MTP layer drafting on the last stage
([stages from a pipeline artifact][pp-stages]). The NextN head reads each
position's successor token, so GLM-5.3's MTP export records
`successor_replay`, and a prompt chunk that resumes after computed tokens
replays its boundary token on every stage
([speculation](../pipeline-parallelism.md#speculation)).

[pp-stages]: ../pipeline-parallelism.md#stages-from-a-pipeline-artifact

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path RadixArk/GLM-5.3-NVFP4 --prefer-module-v3 \
  --target cuda:sm_100a --devices gpu:0 --pipeline-parallel-partition 20,20,20,18 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float8_e4m3fn \
  --kv-cache-page-size 128 --max-batch-size 16 --max-length 32768 \
  --max-batch-input-tokens 8192 --speculative-method mtp --num-speculative-tokens 3 \
  --output ~/artifacts/glm53-pp4-mtp.m

./bazelw run --config=release //max/mach:run -- release \
  --model ~/artifacts/glm53-pp4-mtp.m --weights-path <RadixArk/GLM-5.3-NVFP4 snapshot> \
  --served-model-name RadixArk/GLM-5.3-NVFP4 --devices 0,1,2,3 --window 2 \
  --token-budget 256 --enable-prefix-caching
```

Checked 2026-12-15 on 4 B200s with these commands, the stages verifying their
own drafts: `gsm8k_cot_llama` (128 questions, greedy, 16 concurrent) scores
0.984 at 2.47 accepted drafts per verify. The whole-decoder export at EP4
(the same export with `--devices gpu:0,1,2,3 --ep-size 4` in place of
`--target`, `--devices gpu:0` and the partition) scores 0.984 at 2.51.

## Limits

- Only a `max export` artifact serves GLM-5.3.
- A pipeline prefill that hands its KV to a DP8 decoder (`--disagg-export`)
  is not checked.
- Vision input is not supported: the checkpoint is text-only.

## Related docs

- [Expert parallelism](../expert-parallelism.md) — the EP8 tail and its export
  flags.
- [KV cache](../kv-cache.md) — the three KV groups and the NVFP4 latent.
- [Speculative decoding](../speculative-decoding.md) — the MTP build, mixed
  verify and capture.
- [Prefill/decode disaggregation](../disaggregation.md) — the DP8 decode tier
  and the DCP handoffs.
- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path that serves every GLM-5.3 build.
