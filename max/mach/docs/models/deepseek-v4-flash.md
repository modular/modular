# DeepSeek-V4-Flash

Mach serves DeepSeek-V4-Flash from its `max export` pipeline artifact
([Serve from the artifact](#serve-from-the-artifact)): the 0731 release
`deepseek-ai/DeepSeek-V4-Flash-0731` (43 layers) at TP2 on two B200s, and
the `DeepSeek-V4-Flash-L8-E64` fixture (8 layers) at TP1. They have no
registry entry.

Prefix caching is on by default; see [Prefix caching](#prefix-caching).

## State and KV

`deepseekV4/model_config.py::kv_leaf_specs` declares seven paged leaves, and
the artifact declares one KV group per leaf in that order. At 128-token pages
with a bf16 latent cache, per device:

| Group | Leaf            | Contents per layer       | Slots/page | Record | 0731 layers | 0731 `d_l` (B) | L8 `d_l` (B) |
|-------|-----------------|--------------------------|------------|--------|-------------|----------------|--------------|
| 0     | `swa`           | 512 latent, window 128   | 128        | MLA, 8 | 46          | 6,029,312      | 1,441,792    |
| 1     | `c4a`           | 512 latent               | 32         | MLA, 8 | 21          | 688,128        | 98,304       |
| 2     | `c4a_state`     | f32 K+V 1024, window 8   | 128        | MHA, 7 | 21          | 22,020,096     | 3,145,728    |
| 3     | `idx_c4a`       | 128 indexer key          | 32         | MLA, 8 | 21          | 172,032        | 24,576       |
| 4     | `idx_c4a_state` | f32 K+V 256, window 8    | 128        | MHA, 7 | 21          | 5,505,024      | 786,432      |
| 5     | `c128a`         | 512 latent               | 1          | MLA, 8 | 20          | 20,480         | 3,072        |
| 6     | `c128a_state`   | f32 K+V 512, window 128  | 128        | MHA, 7 | 20          | 10,485,760     | 1,572,864    |

- A compressed zone keeps one slot per `ratio` tokens (`tokens_per_slot`), so
  its page holds `128 / ratio` slots while the block table stays in tokens.
- A state leaf is a compressor's last `coff * ratio` raw projections: an f32
  sliding window with `dtype_pinned`, so `--kv-cache-dtype` leaves it alone
  (`KVCacheConfig::is_dtype_servable` admits pinned f32). Under TP every
  device holds its one head whole; like MAX's `MHAKVCacheParams`, it is not
  marked `replicated_across_tp`. Only groups with MLA's `num_q_heads`, which
  here include the index keys, and MSA index keys are
  (`KVCacheConfig::replicated_across_tp`).
- Every record is `unread`
  (`DispatchMetadataSchema::into_unread`): the latent attention plans its
  split-K on the device from the static top-k and window widths, and no other
  op takes the record. The records keep their MLA and MHA layouts, so the
  export is unchanged, but they stage a whole-batch fan-out of 1 and add no
  field to the capture key. Decode captures one graph per batch size; see
  [Graph capture](#graph-capture).
- MLA and MHA records alternate, so the input map declares a width per group.
  Under TP each group's records are device-major and the graph appends its
  signal buffers past every other input.
- The window leaf spans the three DSpark stages too (46 = 43 + 3 layers),
  which the base graph never writes; MAX sizes it the same way.
- `H = lcm(d_l)`: 5,064,622,080 bytes (4.72 GiB) for 0731, whose boot log
  warns that `g6.window` contributes the largest prime power, and 34,603,008
  bytes for the fixture. With 0731's `H`, two B200s at `--max-length 4096`
  hold 11 usable huge pages per device. Each leaf needs at least one before
  any request runs, so a retype can evict 4.72 GiB of cache at once. Jenga
  page padding is the fix (see
  [Jenga KV principles](../jenga-kv-principles.md)).

### Prefix caching

Every group is `prefix_cached`, as MAX caches the same seven leaves: the three
zones are `Full` leaves, and `swa` and the three state leaves are `Window`
leaves of 128, 8, 8 and 128 tokens. Each leaf is written by position for every
token, and the compressor keeps nothing outside its state leaf, so a hit at a
page boundary `e` resumes like a chunked-prefill chunk at `cache_length = e`.
The first new token reads the window and state rows below `e` and the zone
entries of `[0, e)`, and the hit claims exactly those pages. Unlike
[DeepSeek-V4.1-Flash](deepseek-v4.1-flash.md), whose compressor state is a
per-request ring that a hit rebuilds by replay, nothing is recomputed.

- A hit is page-aligned and never covers a prompt's last page: a repeated
  300-token prompt reuses 256 tokens, and a prompt of 128 tokens or fewer
  never hits.
- A cached page costs 0.88 MB per device in the zones and 44.0 MB in the
  windows. Slid-out window pages outside an anchor are evicted first; the
  local anchor stride is 128 pages (16,384 tokens).
- A hit reuses the publisher's pages exactly: with 128-token prefill chunks,
  where the publisher computes each page as a cold chunked run does, warm
  greedy ids equal cold ones on 0731 for hits of 128 to 5,888 tokens. At the
  stock 4,096-token budget a warm request prefills its tail in a different
  chunk shape than a cold one, and Mach is not batch-invariant, so warm ids
  can fork from cold ones as chunked prefill's do.
- dKV and the host/disk tier (`--dkv-endpoint`, `--host-offload-max-gb`) are
  not validated for this model, and the engine does not refuse them. Do not
  serve them until a `dkv-haystack` run covers the state leaves, which are not
  `replicated_across_tp`.

## Weights

The artifact loads the checkpoint through MAX's weight rules
(`deepseek_v4_weight_rules`): the `mtp.*` tensors are dropped, the mHC and
`.scale` tensors are renamed, and the expert I8 tensors are relabeled. The
data changes the old converter made (scale expansion, bf16 upcasts, expert
and projection stacking) are graph ops in the artifact's `$init`. The expert
stacks, fused projections and f32 casts own their bytes; everything else
is borrowed from the mmap.

## Serve from the artifact

Export the checkpoint on the GPUs that serve it, TP2 on two B200s, with the
sizing of MAX's `flash_0731_fp8_tp2_b200` recipe:

```sh
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 \
./bazelw run //max/python/max/_entrypoints:pipelines -- export \
  --model-path ~/hf/DeepSeek-V4-Flash-0731 \
  --devices gpu:0,1 --prefer-module-v3 \
  --quantization-encoding float8_e4m3fn \
  --max-batch-size 8 --max-length 4096 --max-batch-input-tokens 4096 \
  --kv-cache-page-size 128 --enable-structured-output \
  --output ~/mefs/dsv4f-0731/model.m
```

and boot it with `./bazelw run --config=release //max/mach:run -- release
--model ~/mefs/dsv4f-0731/model.m --model-id
deepseek-ai/DeepSeek-V4-Flash-0731 --weights-path
~/hf/DeepSeek-V4-Flash-0731`. The artifact records the devices, the batch
envelope, the length, the page size, the sampler and the overlap helpers,
and the boot refuses the registry flags that would restate them
(`--devices`, `--max-batch-size`, `--max-length`, `--kv-cache-page-size`,
...; see `HONORED` in `max/mach/crates/engine-cli/src/artifact.rs`).
`--model-id` only labels the boot. Decode captures and overlaps by default;
`--no-device-graph-capture` and `--no-overlap` turn them off.

For the fixture, export with `--devices gpu:0` and the fixture's path, and
boot the artifact on one device.

### Overlap

Decode overlaps on top of capture by default. Unlike Gemma-4 (see
[Overlap scheduling](../graph-capture.md#graph-capture)), a DSv4-Flash
replay leaves about 0.3 ms of host time per step exposed (`graph_replay` plus
input build), and overlap hides it behind the forward. The artifact stores
the overlap helpers as graph roles, so the boot loads them from it.

0731 TP2, c1, 200 output tokens, same window: ITL 10.28 to 9.95 ms (200-token
prompt) and 10.47 to 10.13 ms (2,000), TTFT unchanged. Greedy ids and the
1,500-token replays match the run without overlap. About 0.1 ms per step stays
idle between the sampler and the next step's realize feed.

## Graph capture

Decode is graph-captured by default; `--no-device-graph-capture` runs it
eagerly. The key is the batch size alone, so warmup
captures `--max-batch-size` graphs, each at cache length 1, and a replay
serves every cache length. That holds because the graph has no
data-dependent host value below 16K tokens:

- `max_prompt_length` is 1 in decode.
- `max_cache_length` is a host input, baked at capture. It only picks the
  SM100 MLA combine kernel, and only at 16,384 tokens or more with batch 1
  or 2. Above that length a replay can pick a different combine variant than
  eager: same math, possibly not the same bits.

Below 16K, replay matches eager token for token; see
[Verification](#verification).

## Serve behind the orchestrator

The checkpoint ships no chat template, so the orchestrator renders 0731's
prompts with its `deepseek-v4` tokenizer family (optimized mode) and reads the
reply with the `deepseek_v4` format spec. That gives `tools`, every
`tool_choice` (including `required` and a named tool), parallel calls,
`response_format` (`json_object` and `json_schema`) and `reasoning_content`,
streamed and not:

```bash
target/release/orchestrator --profile grpc-loadbalancer \
  --port 8091 --grpc-inference-endpoints grpc://localhost:50051 \
  --tokenizer-config '{"mode":"optimized"}' --format-spec deepseek_v4
```

- Send `"model": "deepseek-ai/DeepSeek-V4-Flash-0731"`: the family is picked
  by the request's model name, and optimized mode refuses a name no family
  claims.
- Constrained requests need the artifact's bitmask sampler (the boot log
  reads `bitmask_capable=true`). Without it the orchestrator answers `tools`
  and `response_format` with 400.
- Thinking is on unless the request turns it off (`thinking` or
  `enable_thinking: false`, or `reasoning_effort: "none"`). With thinking on,
  a forced call or a schema starts after `</think>`, so leave `max_tokens`
  room for the reasoning. Launch the engine without `--max-new-tokens`, or a
  request without `max_tokens` is capped by it.

## Verification

Greedy ids for the eight golden prompts (11 to 2,332 tokens, 10 tokens
each) equal MAX's ModuleV3 pipeline on 8 of 8, at TP1 on the fixture and at
TP2 on 0731 (one prompt stops at EOS, which MAX's reference ran past).
Repeated requests return the same ids, with graph capture on and off. On
0731, chat prompts answer coherently.

Graph replay against eager decode (`--no-device-graph-capture`), greedy:

| Check                                      | Fixture TP1 | 0731 TP2       |
|--------------------------------------------|-------------|----------------|
| 3 prompts × 1,500 tokens, one at a time    | identical   | identical      |
| c1 ITL captured, 200 / 2,000 prompt tokens | n/a         | 18.0 / 18.1 ms |
| c1 ITL eager, same window                  | n/a         | 24.8 / 24.8 ms |
| gsm8k 320, 8-shot, 32 concurrent, captured | n/a         | 0.969          |

Eight concurrent prompts differ between captured and eager runs, but eager
differs from itself by the same amount (the same prompts fork at the same
steps), because arrival order changes the batches.

## Limits

- Both serve without speculative decoding.
- dKV and the host/disk tier are not validated (see
  [Prefix caching](#prefix-caching)).
- Graph capture assumes the model never reads its dispatch records (see
  [Graph capture](#graph-capture)). Above 16K max length, stage
  `max_cache_length` at a bound before relying on replay matching eager.
- 0731's 4.72 GiB huge page leaves the pool only 11 huge pages per device
  until Jenga page padding lands.

## Related docs

- [KV cache](../kv-cache.md) — the seven paged leaves and their zones.
- [Jenga KV principles](../jenga-kv-principles.md) — the one-arena rule behind
  the huge page.
- [Overlap scheduling](../overlap-scheduling.md) — graph capture and the
  overlap helpers.
- [Reasoning](../reasoning.md) — the orchestrator's thinking channel.
