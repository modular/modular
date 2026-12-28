# deepseekV4_modulev3 — agent notes

DeepSeek-V4-Flash-0731 on ModuleV3. The architecture was brought up on the
ModuleV2 graph API first, numerically verified against a vLLM golden on the
minimized 8-layer model (per-cell ≤ 2× the torch reference's own floor),
running on MAX's paged KV cache (seven leaves, `layers/cache.py`), and ported
here. The native checkpoint runs on MAX's fp8 / W4A8 kernels. Full bring-up
records: `max/docs/internal/dsv4-bringup/` (start at `OVERVIEW.md`;
issue/decision numbers below refer to `ISSUES.md` / `DECISIONS.md` there).

## Invariants — do not "clean these up"

- **Positive slice bounds on the last axis, everywhere.** A negative bound on
  a concat result can return a *rotated* tensor (Issue 34, silent wrong
  answers, cost a day). Every `[..., : width - rd]` is written that way on
  purpose and commented.
- **The QAT fake-quant ops are model semantics, not optimization**
  (`fp8_qat_quantize` / `fp4_qat_quantize` on the KV latent, indexer q,
  compressed entries, in `layers/quantization.py` and `layers/indexer.py`).
  The checkpoint was trained with them; removing one changes the numbers.
- **Rank-3 folds are workarounds, not style.** The
  `latent_sparse_attention_ragged` call, the indexer score matmul, and
  `_output_projection` (`layers/attention.py`) fold `(b, s)` or use the
  group axis as batch because (a) the fused-epilogue rank-4 bmm path fails to
  instantiate at N%128==0, K≥128 (Issue 32), and (b) broadcasting `wo_a` gets
  materialized as a 24.75 GB per-layer constant at seq=198. Reverting to the
  "natural" rank-4 forms reintroduces both.
- **One forward path.** `DeepseekV4Attention.forward(x, rows, cache, index)`
  is prefill (`cache_lengths == 0`), chunked prefill / prefix-cache resume
  (`> 0`, `s > 1`) and decode (`s == 1`). Every position-derived index is
  computed in-graph from `cache_lengths`; nothing is host-fed. Do not add a
  second "decode" entry point.
- **Nothing is read back from the device inside a forward.** Device graph
  capture records the decode step, and a device-to-host copy cannot be
  captured (it also closed a 2-GPU collective deadlock, DRIV-462). The one
  size a ragged batch derives from its lengths, the per-ratio window count,
  never reaches the host: `attention.compress_windows.ragged.paged`
  (`max.nn._graph_ops.compress_windows_ragged`) sizes its output by a bound
  taken from shapes and reads the count from the window offsets on the
  device. Ops without a GPU kernel round-trip through the host implicitly;
  keep them out.
- **A compressed zone is a `slots_per_page = page_size // ratio` leaf written
  by the compressor op at entry `cache_lengths // ratio + j`** (the kernel
  takes the page size from the buffer's static slot dim). Each chunk stores
  the entries of the windows it closes; a window still open after the chunk
  is not stored, and its slot is unread until a later chunk closes it.
- **The compressor is stateless.** Its open state is the last `coff · ratio`
  raw `wkv` / `wgate` rows in a sliding-window leaf (`*_state`, K/V of an MHA
  leaf); `ape` is added at read by slot. Chunk boundaries anywhere are
  therefore exact, which prefix-cache resumes rely on.
- **The indexer runs in decode too**, over `[closed entries from its zone
  leaf, this chunk's candidates]`; `top_k` keeps `min(index_topk, n)`, so at
  bringup lengths it selects everything and is exact by construction.
- **Attention reads the leaves through
  `mo.latent_sparse_attention.ragged.paged`**
  (`max.nn._graph_ops.latent_sparse_attention_ragged`): window by position
  from `cache_lengths`, zone by the entry numbers `CompressedStream.entries`
  resolves, both leaves already holding the chunk's rows. Window-only layers
  pass the window leaf as the compressed operand with a `[rows, 0]` entry list.
  The indexer scores its zone leaf in place through
  `mo.indexer_score.ragged.paged`
  (`max.nn._graph_ops.indexer_score_ragged`), so no per-token candidate
  table exists on the cached path. The compressor is one op per stream, the
  same op for the attention's and the indexer's: it stores the chunk's raw
  rows into the state leaf, pools every window the chunk closes reading that
  leaf in place, and stores the entries into the zone leaf.
- **Routed experts: grouped W4A8 for native weights, dense otherwise.**
  Native fp4 experts run `DeepseekV4RoutedExperts` (tokens sorted by expert);
  wide-dtype (dequantized) weights still take the dense every-expert path,
  42× the routed work at 256 experts, so do not size a deployment on it.
- **A block's layer numbers are graph values, not constants.** With
  `use_subgraphs` the trunk blocks of one compress ratio and routing kind
  share one subgraph body, so which window and zone layer a block reads
  arrives as a `LayerIndex` operand (`layers/cache.py`). Baking
  `self.swa_layer` / `self.zone_layer` into an op inside the block makes
  every layer of the group read the first one's leaves, silently.
- RoPE: no mscale, and two schedules — compressed layers use
  `compress_rope_theta` + YaRN, window-only layers base theta, YaRN off.
  `apply_rope_tail` takes a `[seq, ...]` or `[batch, seq, ...]` table.

## Working on this code

- Build + typecheck:
  `./bazelw build //max/python/max/pipelines/architectures/deepseekV4_modulev3:deepseekV4_modulev3`
  (mypy runs as an aspect). Adding a *new* `.py` file requires rebuilding the
  pipelines venv; editing existing files does not.
- Leaf geometry lives in `model_config.kv_leaf_specs` / `build_kv_params`;
  `DeepseekV4Cache.from_inputs` unpacks the forward's flattened cache inputs
  and hands them to `from_values`, which bundles each leaf by its key in
  `config.kv_leaf_specs()`. Ratios the model does not use have no leaf.
- Gates were throwaway scripts (not committed); how to reproduce them, the
  golden's location and its gotchas (cold-start run doesn't count; logprobs
  are stored at 1/16 granularity) are in `PROGRESS.md` and
  `REFERENCE-NOTES.md`. The DSpark gates and their draft architecture went
  with the legacy ModuleV2 package. The cache gates drive a
  `JengaKVCacheManager` exactly as a pipeline does (claim / alloc /
  runtime_inputs / execute / update / step).
