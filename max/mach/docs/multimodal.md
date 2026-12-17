# Multimodal serving (gemma4, qwen3.5, MiniMax-M3, Muse, Inkling, GLM-5.3-Flash, DeepSeek-V4.1, Kimi K3)

Mach serves image and video requests with an engine-side media path: the
client (the Mammoth orchestrator) sends the **raw encoded media bytes**
alongside the tokenized prompt, and the engine decodes and preprocesses them
on a bounded CPU pool, runs the vision encoder MEF at prefill, and injects
the resulting soft-token embeddings into the language forward. Encoded bytes
are roughly 8x smaller on the wire than patch tensors, which is why the engine
does its own decode.

Kimi K3 bringup uses the exported artifact's generic CPU preprocessing and
vision graphs. Its `kimi_k3_navit` layout applies the floor-patch budget
before bottom/right padding; 7000x2000 therefore produces 16,629 image
embedding rows even though the nominal pre-padding budget is 16,384 tokens.
The per-side allocation ceiling in metadata is separate from actual usage.
The CPU graph preserves Pillow's RGBA resize and post-resize checkerboard
composition. The initial artifact format gate accepts ordinary RGB or
grayscale JPEG, WebP, and 8-bit RGBA or opaque RGB or grayscale PNG. An 8-bit
palette PNG also preserves its transparency when the configured patch and
side budgets require no content resize; bottom/right padding is supported.
Palette PNGs requiring resize, color-key transparency outside a palette,
gray-alpha PNG, CMYK JPEG, and other source formats are explicitly rejected
for K3 rather than losing their source-mode semantics during decode. Existing
models keep their own decode behavior.
The K3 media path builds native media headers from the original image width
and height before expanding typed image slots. Image embedding spans cover
only media-pad tokens; dimension headers and media delimiters stay outside
those spans.

The vision families below are selected by the model registry's
`vision_family`; they are different graphs, not variations of one:

- **gemma4** (`gemma4_vision` submodel): fixed-layout pooled patches, 5
  inputs, bf16 pixel patches. Serves image and video. Gemma 4 has no registry
  entry: it serves its vision graph from a `max export` artifact.
- **qwen3_5** (`qwen3_5_vision`, the Qwen3.8 family's artifact vision
  graph): dynamic-resolution NaViT — fp32 pixel rows with a temporal axis,
  bilinear position-embedding interpolation tables, merge-shuffled patch
  coordinates, grid/seqlen metadata, and a signal buffer the graph declares
  even at one device. Serves images and video, a clip as one item (see the
  [Qwen3.5 video contract](qwen35-video-contract.md)). The Qwen3.8 family
  has no registry entry: it serves its vision graph from a `max export`
  artifact, whose `vision_preprocess` graphs ready each item
  ([Qwen3.8-27B](models/qwen3.8-27b.md)).
- **minimax_m3** (`minimax_m3_vision` submodel,
  `modular/MiniMax-M3.1-preview-6L` and
  `modular/MiniMax-M3.1-preview-ep8-dp8`): a varlen CLIP tower with 3D rotary
  positions, 5 inputs — bf16 patch rows `[seq, 1176]`, `(t, h, w)` positions,
  a CPU `max_grid_size` scalar, `cu_seqlens` attention segments and a CPU
  `max_seqlen` — and one bf16 `[seq / 4, 6144]` output. The pixel constants
  are MAX's (`max_private/minimax_m3/vision`), hardcoded; no processor config
  is read. Each image is laid out at its `layout_hint` long side (2016 by
  default, 672 to 3584 by `detail` or `max_long_side_pixel`), so one image is
  16 to 16,384 embedding rows. Its pixels are MAX's bit for bit: a JPEG
  decodes with libjpeg-turbo at Pillow's settings (`vision-preprocess`
  `src/jpeg.rs`), and the resize is a port of torch's antialiased bicubic
  (`src/minimax/resize.rs`). Serves images and video; a clip becomes one
  engine item per encoder attention segment (see
  [MiniMax-M3 clips](vision-video.md#minimax-m3-clips)). See
  [MiniMax-M3](models/minimax-m3.md#vision).

Muse Spark (`meta-models/Muse-Spark-Open-816B-A42B-NVFP4`) serves images
only from its `max export` artifact, whose recorded vision graph and
`vision_preprocess` graph build the tower's inputs. The artifact records
the `smart_resize` sizing (patch 14, merge 2, at most 4096 merged tokens
per image) and the pixel parameters in its `vision_config.json`
([Muse Spark](models/muse-spark.md#vision)).

Muse Glimmer (`meta-models/Muse-Glimmer-30B`) lays images
out the same way but serves only from its `max export` artifact, whose
`vision_preprocess` graph builds its tower's inputs
([Muse Glimmer](models/muse-glimmer.md)).

- **glm5_next** (the `glm5_next` profile, from GLM-5.3-Flash's `max export`
  artifact): GLM-5.3-Flash's tower, served from the artifact's `vision` graph.
  4 inputs (f32 patch rows `[P, 1176]`, int32 `(h, w)` positions `[P, 2]`,
  uint32 `cu_seqlens` and a CPU uint32 `[1]` `max_seqlen`) and one bf16
  `[P / 4, 4096]` output. The artifact's `vision_preprocess` graph readies
  each image as MAX's processor does, bit for bit: the token-budget
  `smart_resize` (sides align up to 28, 16 to 8000 tokens per image), Pillow's
  uint8 bicubic to the content size, a zero pad to the aligned canvas, CLIP
  mean/std, then the patchify with the still replicated to two frames. One
  forward per cache-miss image. The decoder is `NoPE`: no M-RoPE, the rows
  scatter into the token embeddings at the placeholders. The chat template
  renders `<|begin_of_image|><|image|><|end_of_image|>` (154830, 154854,
  154831) and the processor widens the one `<|image|>` in place to
  `t * h * w / 4` placeholders; the layout records the pair as template
  markers, so the router splices begin, run, end. Each rank takes the same
  rows in its own per-device inject slot. Its `vision_preprocess_video`
  graph readies each temporal patch of a clip the same way, with the
  patch's two frames in the temporal slots
  ([GLM-5.3-Flash clips](vision-video.md#glm-53-flash-clips)).

- **inkling** (the `inkling` profile): Inkling-Small serves only from its
  `max export` artifact, whose `vision_config.json` declares the
  `inkling_patch_rows` layout and whose `vision_preprocess` graph builds the
  tower's int16 patches ([Inkling](models/inkling.md#images)). The layout
  mirrors `inkling/processor.py`: the long edge grows toward 2048 by at most
  2x and never shrinks, then 40-pixel patches tile the image in `ceil(h / 40)`
  rows and `w / 40 + 1` columns, the last column pure padding, one token per
  patch with no resize budget (a 3000x2200 image is 4180 tokens). Only the
  layout's caps bound the count, so a header alone cannot declare billions of
  placeholders: the 64-megapixel source cap, and a padded grid no larger than
  an 8192x8192 source's (205x205 patches). The chat template frames each image
  part as its own message chunk,
  `<|message_user|><|content_image|><|unused_200054|><|end_message|>`, and the
  processor grows the one `<|unused_200054|>` (200054) into the run with no
  markers of its own; the engine scans only the run.

- **deepseek-v41** (the `deepseek-v41` profile, served from the `max export`
  artifact of `deepseek-ai/DeepSeek-V4.1-Flash-1017` or
  `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`; no registry entry): a
  varlen `ViT` with axial `RoPE` and a `3 x 3` aligner, the artifact's
  `DeepseekV41Vision` graph, fed by its `vision_preprocess` graph. Seven inputs:
  bf16 `[P, 588]` patches, the float32 `[P, 32]` `RoPE` cos and sin,
  `cu_seqlens`, a CPU `max_seqlen`, the int64 aligner gather and the int64
  span codes (start, image row, newline, end). The image positions take the
  aligner rows in order, so each image's inputs stand alone and a launch packs
  them by the graph's input groups. One bf16 `[rows, 5120]` output with a row
  for each span position. Images only.
  MAX grows each placeholder into a span of
  `ceil(h / 3) * (ceil(w / 3) + 1) + 2` positions: a start, the merged rows
  each closed by a newline, and an end. Every position carries 129264, so the
  span has no markers, and ingest places two adjacent spans by their declared
  `token_count`. The artifact's `vision_preprocess` graph builds every input
  as MAX does: Pillow's plain `convert("RGB")`, the letterbox into the patch
  grid with Pillow's BICUBIC and a gray fill, and `(x / 255 - 0.5) / 0.5` to
  bf16. The checkpoint ships no processor config: the pipeline reads
  `config.json`'s `vision_config` for the `RoPE` geometry and refuses a sizing
  key that disagrees with the profile. The encoder packs a batch's misses into
  launches of at most 9,189 patches, those of the largest image, the
  `3 x 3063` strip at the span cap. The vision warmup encodes that strip, so
  it measures the launch with the most patches
  ([vision memory](#vision-memory-on-device-0)). A launch of six thin images
  has fewer patches but more aligner and output rows, and its step peaks
  about 0.27 GiB higher; the ledger margin covers that. Only the fused
  `DSpark` graph takes the rows, so the warmup runs its image step through that
  graph; see
  [DeepSeek-V4.1-Flash](models/deepseek-v4.1-flash.md#images). A `max export`
  artifact carries the same encoder and a `deepseek_v41_vision_preprocess`
  graph that readies one image from its RGBA pixels and padded size, which
  the artifact boot runs per image and packs as the encoder's input tree
  declares.

Text-only serving is byte-identical to before: a request without media takes
exactly the pre-vision code path — no vision graph, zero-length
image-embedding placeholders, unchanged KV page hashes.

## Wire contract (raw bytes)

`GenerateRequest.media` carries one `MediaItem` per image, defined in
`engine-proto` (`proto/modular/mach/v1/inference.proto`):

- `modality` — `MEDIA_MODALITY_IMAGE` or `MEDIA_MODALITY_VIDEO`.
- `frame_count` — video only: the placeholder runs the clip expands to, one
  per sampled frame (gemma4) or one per temporal group of two frames
  (qwen3_5, MiniMax-M3), computed from the container's sample tables, never
  from a decode. The engine lays the clip out from the same tables and
  rejects a mismatch rather than silently shifting every frame.
- `payload` — a `oneof` holding either `data`, the raw encoded bytes (the
  original JPEG/PNG), or `url`. The `url` alternative is `UNIMPLEMENTED` in
  phase 1. An image may omit it only for an
  [engine that pulls](vision-encoder-offload.md#images-without-their-bytes).
- `token_count` — the soft-token count the router computed from the item's
  header dimensions. A checked assertion, not an input to layout: the engine
  recomputes the count from the decoded pixels (from `width` and `height` for
  an image sent without its bytes) and rejects on mismatch.
- `content_key` — xxh3 over the raw bytes plus a size-class tier
  (`xxh3_64(content ++ tier_le)`), shared with the router. Keys the engine's
  embedding cache, so a repeated image encodes once. For an item that carries
  its bytes, the engine recomputes the key from them at ingest and rejects a
  mismatch, so a forged key can never name another image's cached embeddings. An
  image sent without its bytes has its key taken from the router and the encoder
  (see
  [Images without bytes](vision-encoder-offload.md#images-without-their-bytes)).
  The key also reaches the KV layer: it is folded into the KV page hash at the
  item's first placeholder slot, which is what makes prefix-cache sharing safe
  for media requests (see below and `kv-cache.md`, "Media-aware page hashing").
- `width`, `height` — an image's header dimensions, which the router laid it
  out with; 0 for a video. An engine that has the bytes reads its own header
  and ignores them.
- `layout_hint` — the size hint the router resolved from the request's
  `detail`, `max_long_side_pixel` and `fps`: `max_long_side`, a multiple of 28
  in `[150, 3584]`, and `fps`, video only, in `[0.2, 5]`. Absent, or present
  with no field set, means the default layout. Only the MiniMax-M3 profile
  takes a hint (`multimodal::minimax_m3::takes_layout_hints`). The engine
  lays the item out at the hinted size, checks `token_count` against that
  layout, and verifies `content_key`
  at the hint's tier (`LayoutHint::content_key_tier`, 0 without a hint), so
  one image at two sizes never shares a cache entry. MAX keeps the default
  long side in its tier (`minimax_m3::max_image_tier`), so a router hashing
  for MAX keys a part that asks for the default size differently.

The prompt's `token_ids` already contain each image's placeholder run
(`boi + image_soft_token * N + eoi`), so the token stream is a valid prefill
input on its own. The engine locates each item's run by scanning the prompt
for the model's soft-token id; the k-th media item maps to the k-th run in
prompt order, and nothing position-like travels on the wire.

Video placeholders use a **distinct soft-token id** from images, and the prompt
scan is modality-aware, so a frame run can never be consumed as an image run
(mismatches are a typed error). GLM-5.3-Flash is the one exception: its frames
reuse `<|image|>`, so its tokens opt into a span-aware scan: when the video
soft-token id equals the image one
(`MultimodalTokens::video_runs_share_image_token`) and the family declares its
clip span (`MultimodalTokens::video_span`, `<|begin_of_video|>` and
`<|end_of_video|>`), a run is a video frame run exactly when that span is open
where it starts. The span is its own field, apart from the begin/end markers
around each frame run: an export states it as `vision_config.json`'s
`video_clip_markers`, and one that states none keeps the id-only scan.
Every other family keeps the id-only scan; glm5_next is the one family
that declares the span. A clip is ONE media item whose `frame_count` placeholder
runs appear consecutively in prompt order — the image invariant "k-th item maps
to the k-th run" generalizes to "the sum of `frame_count` equals the run count".
The orchestrator expands a video part at marker-injection time into one
`MM:SS <|video|>` run per sampled frame (gemma4), or, for MiniMax-M3, one
`]<]{t:.1f} seconds[>[` label then 200029, the 200026 run and 200030 per
temporal group, so timestamps ride through the tokenizer as ordinary text.

Clients must gate on `GetModelInfoResponse.supports_multimodal` before
sending media — an engine that ignored the field would silently generate
from embedding-less placeholder tokens. The gRPC server accepts messages up
to 576 MiB (tonic's default is 4 MiB) so multi-image requests fit.

### Rejection semantics

Every media check is a whole-request failure at the service boundary, before
the request reaches the engine — nothing fails mid-stream and no item is
silently dropped:

| Status                | Cause                                                                                                                                                                                              |
|-----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `FAILED_PRECONDITION` | Media sent to an engine with no vision path                                                                                                                                                        |
| `INVALID_ARGUMENT`    | Missing payload (except an image an [engine that pulls](vision-encoder-offload.md#images-without-their-bytes) can take), or more media items than the [per-request cap](#per-request-media-limits) |
| `INVALID_ARGUMENT`    | Undecodable bytes, a truncated JPEG, or a preprocess failure (`Preprocess`); header dimensions over the 64-megapixel decode cap                                                                    |
| `INVALID_ARGUMENT`    | Wire `content_key` disagrees with the hash of the item's own bytes (`ContentKeyMismatch`)                                                                                                          |
| `INVALID_ARGUMENT`    | A `layout_hint` sent to a family whose profile takes none, gemma4 or qwen3.5 (`LayoutHintNotServed`)                                                                                               |
| `INVALID_ARGUMENT`    | A `layout_hint` out of range, or with an `fps` on an image (`InvalidLayoutHint`); checked before any decode                                                                                        |
| `INVALID_ARGUMENT`    | Declared `token_count` disagrees with the count computed from the decoded pixels (`TokenCountMismatch`)                                                                                            |
| `INVALID_ARGUMENT`    | Placeholder-run count disagrees with the runs the items claim, one per image and `frame_count` per video (`RunCountMismatch`)                                                                      |
| `INVALID_ARGUMENT`    | An item's placeholder run has a different length than its computed soft-token count (`RunLengthMismatch`)                                                                                          |
| `INVALID_ARGUMENT`    | An item's modality disagrees with the placeholder run it would consume, image placeholders for a video payload or vice versa (`RunKindMismatch`)                                                   |
| `INVALID_ARGUMENT`    | A video item declaring `frame_count` 0 (`VideoFrameCountInvalid`), or one the engine lays out to a different run count (`FrameCountMismatch`)                                                      |
| `INVALID_ARGUMENT`    | A MiniMax-M3 clip the [layout refuses](vision-video.md#minimax-m3-clips) from its header (`PreprocessError::Clip`), or one whose data ends early                                                   |
| `INVALID_ARGUMENT`    | A video item for a family that declares no video soft-token id (`VideoNotServed`), or for a served profile with no video preprocessor bound (`VideoUnsupported`)                                   |
| `INVALID_ARGUMENT`    | The preprocessor's merged grid does not factor its own soft-token count (`GridSizeMismatch`); a preprocessor bug, caught because M-RoPE positions derive from that grid                            |
| `RESOURCE_EXHAUSTED`  | Optional media admission limit (`MACH_ENGINE_MEDIA_QUEUE_DEPTH`) reached; shed before decode                                                                                                       |
| `UNIMPLEMENTED`       | `url` payloads                                                                                                                                                                                     |

The named variants are `MediaIngestError` (`engine-core/src/media_ingest.rs`);
each carries the offending item's index so the caller can fix its payload.

Two more checks run at prefill admission (the request was accepted but
fails before dispatch, surfacing as `INVALID_ARGUMENT` on its stream): a
`content_key` whose cached embedding rows disagree with the request's
placeholder run (defense-in-depth behind the ingest byte-hash check —
in-process submits that bypass ingest, hash collisions), and a prefill
chunk whose active image rows alone exceed the engine's inject capacity
(`max_image_embedding_rows`). Both fail only that request. An image
sourced from the unimplemented `EmbeddingSource::Pull` (in-process
submits only) is also rejected at admission, as `UNIMPLEMENTED`.

### Per-request media limits

The orchestrator and the engine each cap how many images and videos one
request carries, per model, before any item is fetched, decoded or
preprocessed. The caps live on the model's multimodal profile
(`Profile::media_count_caps` in the `multimodal` crate, or a pipeline
artifact's `vision_config.json`) and follow MAX's per-model tokenizer:

| Model                      | Images | Videos | Items of either kind     |
|----------------------------|--------|--------|--------------------------|
| MiniMax-M3, M3.1           | 200    | 20     | No further bound (220)   |
| Every other family         | 16     | 16     | 16                       |

MiniMax-M3's are MAX's `max_images_per_request` and `max_videos_per_request`,
the vendor's `IMAGE_MAX_COUNT` and `VIDEO_MAX_COUNT`. MAX declares no count
cap for the other families; 16 is the earlier Mach and orchestrator default.
A refusal names the cap: HTTP 400 `too many images in request` (or `videos`,
or `media items`) from the orchestrator, `INVALID_ARGUMENT` `request carries
N images` from the engine.

A pipeline artifact exported with the caps (`max_images_per_request`,
`max_videos_per_request` in `vision_config.json`) needs an engine and an
orchestrator built with this change: older readers refuse unknown fields.

1. Roll out the new engine and orchestrator images first. An artifact
   exported earlier, without the fields, still loads on them, and serves
   MiniMax-M3 at 16 items, not 200.
2. Then re-export the MiniMax-M3 artifact. This is the step that stops an
   artifact deployment refusing M3.1 requests past 16 images. An older engine
   fails to load the new file, so the pod never becomes ready. An older
   orchestrator logs an error and lays the endpoint's media out by its own
   registry instead.
3. To roll back the images, roll back to the artifact exported before the
   fields too.

A bare vision MEF takes its caps from the compiled-in registry and needs no
re-export.

A declared file may set one kind alone. That kind takes its cap, the other
keeps 16, and the sum stays at 16 unless the declared cap is larger.

The orchestrator's URL-image prefetch runs before an endpoint, and so its
declared caps, are known. It fetches only up to the interim default limit (16
items, or the override), which no registered profile is under. A MiniMax-M3
request of 17 to 200 URL images is therefore not prefetched: it counts
`unsupported` in `kvcache_media_prefetches_total`, routes without its image
keys, and has its images fetched by the media build instead. The limit is not
a minimum over endpoints, so an endpoint whose file declares a smaller cap can
still refuse a request the prefetch fetched. This is an interim ceiling until
every M3 artifact declares its caps.

Each process has an override that replaces the model's caps with one cap of N
items of either kind, as the single cap did before per-model caps:

| Process      | Variable                               |
|--------------|----------------------------------------|
| Orchestrator | `MAMMOTH_ORCHESTRATOR_MAX_MEDIA_ITEMS` |
| Engine       | `MACH_ENGINE_MAX_MEDIA_ITEMS`          |

Set both together. Whichever side is lower refuses the request, so raising
only the orchestrator's moves the refusal into the engine. Both take a
positive integer; any other value logs a warning and keeps the model's caps,
so a typo cannot disable the bound. The engine reads its variable once at
startup and logs the cap in force when the variable is set.

The count caps are not the only bound on a many-image request. These
resources bound it too, and none is sized from the count:

| Process      | Bound                                                         | Default                          | Past it                                                         |
|--------------|---------------------------------------------------------------|----------------------------------|-----------------------------------------------------------------|
| Orchestrator | Media bytes per item, and per request together                | 512 MiB each                     | HTTP 400. 200 images share 512 MiB, about 2.6 MiB each.         |
| Orchestrator | URL fetches                                                   | 8 at once, 30 s each             | A slow origin costs a wave of 30 s per 8 images.                |
| Orchestrator | URL-image prefetch                                            | 16 MiB per item, 64 MiB per body | The request keeps its URLs; the media build fetches them.       |
| Engine       | gRPC message                                                  | 576 MiB                          | `OUT_OF_RANGE`. About 2.9 MiB per image at 200.                 |
| Engine       | Image rows (`--max-length`, `max_image_embedding_rows`)       | Per deployment                   | `INVALID_ARGUMENT`; see below.                                  |
| Engine       | `--encoder-pull-concurrency`                                  | 16 pulls                         | A pull past it encodes locally (`preferred` mode).              |
| Engine       | `--encoder-pull-timeout-ms`                                   | 5000 ms; 0 (off) for an artifact | The missed images encode locally, or fail under `required`.     |
| Engine       | `--encoder-pull-rdma-landing-bytes`                           | 1 GiB                            | A READ with no free run long enough goes over TCP.              |
| Encoder      | `--encode-queue-depth`                                        | 64 images                        | Later images are rejected and encode locally on the engine.     |
| Encoder      | `--store-bytes`                                               | 1 GiB                            | Later images are rejected and encode locally on the engine.     |
| Encoder      | `--max-inflight-ensures`                                      | 16 requests                      | HTTP 503; the orchestrator's breaker sheds encoder offload.     |

`mach-encoder` admits a request's images in order, so a 200-image request
can fill its queue or store and leave the rest to the engine's own tower.
Under `--encoder-pull-mode required` those images fail the request instead.

The Rust orchestrator also checks the model profile's per-image and
per-video byte caps before keying or building media. Zero means no profile
limit; the fetch and request budgets still apply. MiniMax-M3's image cap is
64 MiB. An item above its profile cap gets HTTP 400 `invalid_request_error`
with an `image_too_large` or `video_too_large` message naming the media index,
byte count and cap. The error's `param` names the original URL field, such as
`messages[0].content[1].image_url.url`. Fetch, header, layout and size-hint
errors also carry that field when known; request-wide errors omit it.

Past the count caps, the first bound a many-image request meets is the
engine's inject capacity (`max_image_embedding_rows`, see
[inject-buffer sizing](#inject-buffer-sizing)), then `--max-length`. Both
refuse the whole request with `INVALID_ARGUMENT` and leave the engine
serving. How far a raised cap reaches depends on chunked prefill. Without
`--enable-chunked-prefill` the engine prefills a request in one chunk, so a
request whose image rows exceed the inject capacity is refused whatever the
count caps allow. Measured on 2 x B200 with the production Qwen3.8-27B-NVFP4 TP2
launch (`--max-length 262144`, `--max-batch-input-tokens 2048`, MTP speculation
and graph capture on, inject capacity 51200 rows), one request at a time:

| Images per request | Without chunked prefill (fits 51200 rows) | With chunked prefill (prompt tokens, TTFT) |
|--------------------|-------------------------------------------|--------------------------------------------|
| 1024x1024 JPEG     | 50                                        | 192 served (197,061, 13 s)                 |
| 2048x1536 JPEG     | 16                                        | 80 served (245,988, 16 s)                  |
| Half of each       | 25                                        | 96 served (196,868, 15 s)                  |

With chunked prefill a request is bounded by `--max-length` rather than by its
image count, and eight concurrent 48-image requests of the mixed shape served
at a TTFT near 5 s each. Without `--enable-chunked-prefill` on that launch,
expect a request of more than 16 large images to be refused by the inject
capacity, whatever the count caps allow. A larger image, a smaller
`--max-length`, or a different model moves these numbers, so re-measure before
raising a cap with the override.

When the orchestrator refuses a media item with a message that covers more
than one cause, it logs an `info` event, `refused media item: ...`, beside the
`failed to translate request` warning. The event carries the item's
`media_index` and `source` (`inline` or `url`), plus:

- For an unreadable image header: `decode_kind` (`unreadable` for bytes no
  decoder recognizes, `unsupported` for a recognized format off the
  allow-list such as AVIF, `truncated` for an allowed format whose header
  ends early), the first 12 bytes as `magic` in hex, and `len`.
- For a base64 payload that does not decode: `skipped`, the count of bytes
  outside the alphabet the decoder passed over before it failed.
- For an unsupported URL scheme: the `scheme` as written, and `bare_base64`
  for a payload sent without its `data:` prefix.

No more of a payload than that prefix is logged.

### Media references the orchestrator accepts

The orchestrator reads a media reference the way MAX's serve router
(`max/serve/router/_image_resolution.py`) does, not the way the Go
orchestrator did, so a client sees the same references served on either:

- Schemes match in any case: `DATA:`, `Data:` and `data:` are one scheme, and
  `HTTPS://` fetches as `https://`. A reference with no scheme, such as a bare
  base64 payload without its `data:` prefix, is refused. An `http(s)`
  reference that does not parse, such as one with an empty host, fails at the
  fetch as it did on Go, where MAX refuses it as a malformed URL.
- A `data:` payload decodes as CPython's non-validating `base64.b64decode`
  does: the media type is not read (a payload with no `;base64` marker still
  decodes), whitespace is stripped, missing padding is restored, the URL-safe
  alphabet is accepted, and any other byte outside the alphabet is skipped
  rather than refused. A `=` that completes a quad ends the payload, so the
  second of two concatenated payloads is dropped, as MAX drops it.
  `orchestrator/testdata/max_data_url_decode.json` pins these cases against
  MAX's own decoder.
- Client text that spells a placeholder token (`<|image_pad|>`,
  `<|video_pad|>`, gemma4's `<|image|>`) is broken with a zero-width space
  before rendering, so it tokenizes as ordinary text and cannot collide with
  the placeholders injected for the request's media. MAX's Qwen tokenizer
  refuses such a request instead. A placeholder outside a message's content,
  such as in a turn's reasoning, still fails the request's marker count.

## Engine pipeline

1. **Service** (`engine-server`): converts wire items (at most the served
   model's image and video caps per request; see
   [per-request media limits](#per-request-media-limits)), then decodes and
   preprocesses each image on a bounded rayon pool (`MACH_ENGINE_MEDIA_THREADS`,
   default host parallelism capped at 8, hard cap 16) so image decode never
   blocks the tokio runtime. By default, requests queue asynchronously once the
   pool holds 2x the workers in running or queued jobs. Encoded bytes have
   already been received by tonic, so shedding here cannot bound received
   memory; pixel decoding runs only on workers. The gRPC limit of 4096 streams
   per connection and the router's per-endpoint concurrency policy constrain
   ingress; the router cap is hard only when enforcement is enabled. A cancelled
   waiter submits no job. The `max.media.queue_wait` histogram includes both
   async and rayon queue time. Set `MACH_ENGINE_MEDIA_QUEUE_DEPTH=N` to cap
   waiting-or-running requests at N and return `RESOURCE_EXHAUSTED` (HTTP 429)
   above that limit, allowing a router to retry elsewhere. Any positive `usize`
   is accepted without a 128 cap; unset, zero or invalid values disable
   shedding. The result is one `RequestImage` per image — and for a video one
   per sampled frame (gemma4), one per clip (qwen3_5) or one per encoder segment
   (minimax_m3) — carrying `EmbeddingSource::Patches` (gemma4: preprocessed bf16
   patches), `EmbeddingSource::QwenPatches` (qwen3_5: the packed single-launch
   encoder host tensors), or
   `EmbeddingSource::MiniMaxPatches` (minimax_m3: one
   image's or clip segment's bf16 rows, positions and attention segments)
   plus the placeholder-run indices. The variants share nothing, and the
   executor's encoder family must match the variant ingest produced.
2. **Submit** (`engine-driver`): `Engine::submit` threads a text request's
   `TextSubmit::media` onto the `Request`; it fails with `MediaNotSupported`
   when the media is non-empty and the engine has no vision path.
3. **Scheduler** (`engine-sched`): copies each prefilling row's in-window
   images onto its `SequenceInfo` and populates `ReadyBatch::vision` after
   `prepare_batch_inputs`, computing the embedding scatter indices with
   `compute_multimodal_merge_indices` after selecting only placeholder rows
   in the active window. Images spanning chunk boundaries keep their full
   encoding and cache identity, but each chunk injects only its own rows.
   The scheduler pins each image when a chunk first reaches it and releases
   its request pin after the final occurrence of that content key commits
   into KV. A batch lease protects pending encodes and dispatched work until
   the last batch owner drops it.
4. **Executor** (`engine-rt`): for batches with `vision` set, the prefill
   path serves each image's rows from the embedding cache or encodes on a
   miss via the vision MEF (the family's submodel — `gemma4_vision`,
   `Gemma4VisionModel`, `qwen3_5_vision` or `minimax_m3_vision`, looked up
   by name and driven by the family's
   `VisionEncoder` implementation), then wires the embeddings and scatter
   indices into the language graph's vision input slots and runs the normal
   forward. On single-device batches whose media rows are all fresh encoder
   misses and whose images fit entirely in the active window, the executor
   wires the packed vision output tensor directly into the language forward
   and still reads host bytes only to fill the embedding cache. Cache hits,
   mixed hit/miss batches, duplicate-key misses, partial-image chunks,
   precomputed host rows, TP fanout, and misses split across several encoder
   launches use the host assembly path, copying only active rows. A gemma4
   burst of more than 26 misses splits, so high-concurrency image prefill
   pays the host round trip; at c=128 on one B200 that cost no measurable
   throughput.
   Vision-tower weights load from the same checkpoint as the language
   weights. When the vision MEF has a `<vision-mef>.weight-registry.json`
   sidecar, boot checks every declared weight by name, dtype and shape for
   any family. MiniMax-M3 also refuses undeclared bound tensors; without a
   sidecar the binding is unchecked.

## Embedding cache

`VisionEmbeddingCache` (`engine-core`) is a ref-counted LRU keyed by
`content_key`: a repeated image (same bytes, any request) encodes once.
`--max-vision-cache-bytes` sets the byte budget (default 768 MiB, the old
256-entry default at the worst-case gemma4-31B image entry size; `0`
disables caching so every image re-encodes). A byte budget rather than an
entry count because entries vary ~4x in size (still image vs pooled video
frame). Referenced entries are never evicted. An image larger than the whole
budget is retained across its consuming chunks, then removed on its final
unpin. Other entries become LRU-evictable after their last prefill use;
releasing refs also drains budget overshoot. Long decode phases do not pin
embeddings. Repeated occurrences of the same key keep the pin until the last
occurrence, while future images are not pinned before their first chunk.
Preemption releases request pins; resumed prefill reacquires the keys it
needs and re-encodes any evicted entries. Dispatched batches retain separate
leases, so cancellation or request release cannot race a pending insertion.
Wire keys are not trusted blindly: a hit whose row count disagrees with the
request's placeholder run (key reuse across different images) is re-encoded
from the request's own bytes rather than served.

MiniMax-M3 ingestion checks verified content keys before pixel preprocessing.
A cached image uses header-only layout sizing; a fully cached clip uses the
container's segment plan. Both retain the cached host bytes in the request,
so eviction before scheduler admission cannot force a re-encode or lose the
embedding. Admission still owns cache acquire/release and row-count checks.
If an image or any clip segment misses, normal preprocessing runs.

### GPU vision cache

`--enable-device-vision-cache` keeps encoder output for repeated images on the
GPU, so a hit skips its encode and its rows never pass through host memory. It
is off by default and needs `--vision-mef-path`, or a pipeline artifact that
records a vision graph. The rows are pages of the KV
arena's embedding leaf (see [KV cache](kv-cache.md#leaves)), so they compete
with KV for the same memory and there is no size to set.

- **Scheduling.** After a step's last KV growth, the scheduler claims each
  image with rows in the step. A resident image is held as it is. A missing
  one gets pages when the remaining pool covers them, and otherwise takes the
  host path below. So does an image the host cache already holds, rather than
  being encoded again into new pages. The request holds an image until the
  commit that consumes its last row, or until it is released or preempted.
- **Encoding.** The encoder writes a missing image's launches straight into
  its pages, one launch at a time, and the pages are marked ready for later
  requests. Two requests in one step that share an image encode it once.
- **Copies.** A held image's rows reach the language graph as device copies,
  the same `device_rows` a pulled image's GPU rows take, so the base input map
  and every spec input map serve them.
- **Eviction.** Released images stay cached and compete with KV pages on
  recency. Under KV pressure, an evictable image huge page goes before any
  cached KV block newer than its images. Evicting any page of an image drops the
  whole image, since a request needs every row.
  `max.kv.events{event="images_evicted"}` counts them. A prefix-cache reset
  leaves cached images, as it leaves the host cache.
- **Multi-GPU.** A page's rows are split evenly across the replica's devices,
  so an image costs its rows once. A hit gathers the rows to every rank with
  peer copies. Each data-parallel replica caches its own images. Replicas
  that miss one image in the same step share its encode, written into each
  replica's pages.
- **Host path.** An image with no pages is encoded, read back and kept in the
  host cache above. Rows that came with the request, pulled or inline, never
  take pages.

MiniMax-M3 keeps its misses in the host cache: its ingest skips pixel
preprocessing only on a host-cache hit. Pipeline-parallel engines do not declare
the leaf. With MiniMax-M3, the flag logs a warning at startup and every image
takes the host path. On a pipeline artifact that `engine-executor` serves, the
engine lays the leaf out after the artifact's own leaves, at the decoder's image
row width, and its artifact vision encoder writes misses into it as the legacy
encoders do.

## Video

See [Vision video paths](vision-video.md).

### MiniMax-M3 clips

See [MiniMax-M3 clips](vision-video.md#minimax-m3-clips).

### GLM-5.3-Flash clips

See [GLM-5.3-Flash clips](vision-video.md#glm-53-flash-clips).

## Invariants and restrictions

- **Vision is prefill-only.** Only prefilling rows carry images; decode
  batches always have `vision = None` and never touch the vision executor.
- **The text path is unchanged.** No media means no vision batches, no
  embedding buffers (`max_image_embedding_rows = 0` on text-only engines),
  and byte-identical wire behavior.
- **Vision + spec (gemma4, qwen3_5):** a vision-carrying prefill runs as a
  K = 0 context step of the fused MTP graph, the only executable a Gemma or
  Qwen MTP spec boot loads. The engine encodes the batch's images first, and
  the graph takes their embeddings as the base graph does. Startup refuses a
  vision MEF beside a spec graph that takes no image embeddings, such as a
  qwen3_5 export from before the graph took them.
- **Vision + spec (GLM-5.3-Flash):** an artifact's fused MTP graph takes
  the image rows on its context step, every device taking the same rows,
  as its decoder does; see
  [GLM-5.3-Flash](models/glm-5.3-flash.md#images-and-video).
- **Vision + spec (M-RoPE families):** served, when the fused spec MEF declares
  the M-RoPE position input. On a model whose vision family `requires_mrope`
  (qwen3_5), `--spec` with a non-empty `--vision-mef-path` boots; qwen3_5 spec
  exports from a current tree carry the input (a `[3, *]` int64 entry in the
  sidecar's `inputs`). A spec MEF without it would mis-position every
  post-image token, so the engine refuses to start with it
  (`check_spec_positions_for_vision` in `engine-rt/src/executor.rs`). The
  check keys on the vision path, not the family, so the same model served
  text-only still takes spec.
- **Vision + overlap:** boots. On a plain engine an image prefill launches
  behind the step in flight on the async prefill chain, which fills its
  embedding rows first: a cache hit copies them on the host, and a miss runs the
  vision encoder and waits for it. A mixed step with an image does the same on
  the decode chain. Every image step on a spec engine takes the synchronous
  `execute()` fallback. The rows of an image prefill join the decode behind it,
  as a text prompt's do. Overlap shares the synchronous path's one input set, so
  the `[max_image_embedding_rows, hidden]` bf16 vision inject buffer is
  allocated once, as without overlap.
- **Vision + prefix caching:** boots, and media-bearing requests SHARE the
  prefix cache (`PrefixCachePolicy::Shared`, stamped at submission): each
  media item's content key is folded into the KV page hash at its first
  placeholder slot, so the identical placeholder runs of two DIFFERENT
  images can never alias — same image + same position shares fully
  (multi-turn image conversations stop re-paying prefill), anything else
  misses at the media page. See `kv-cache.md`, "Media-aware page
  hashing".
- **Vision + TP > 1:** boots on models with a verified tensor-parallel ABI
  (`tp_servable` registry entries); other models are refused at startup.
  The encoder stays a device-0 submodel and the inject path replicates the
  same embeddings and scatter indices into every rank's persistent buffers.
  TP does not make vision faster — the encode still runs once, on device 0
  — and each rank pays one inject buffer on its own GPU, so the per-device
  footprint is unchanged vs TP1.
- **TP artifact pairing:** the engine's vision MEF must be the
  single-device export — run the vision `gen_mef` invocation with
  `--device-ids 0`. A `--vision-output` from a multi-device `gen_mef` run
  is a different artifact: at N devices the gemma4 vision graph declares
  `4N + 1` inputs and the qwen3_5 one `9N` (eight packed inputs plus one
  signal buffer per device), which the engine's single-device slot layouts
  cannot drive. Vision
  MEFs are also runtime-shape-variant (the same tree exports different
  bytes at different `--max-length`), so export the vision MEF at the same
  runtime shape as the language MEF.
- MiniMax-M3's vision graph takes the same five inputs at any device count
  but declares one output per device. A bare MEF's boot checks the two CPU
  scalars are four bytes each and requires one bf16 `[_, hidden]` output on
  device 0. An artifact's plan stages each input on every device the export
  placed a copy on, takes one bf16 embeddings output per device in device
  order, and reads device 0's. Boot checks the tree against the MEF's declared
  signature before it initializes the MEF.
- A gemma4, qwen3_5 or minimax_m3 encoder launch stages all of its inputs
  through a single-use graph input stager,
  all in one send from pinned host memory: one copy per input wider than 64
  KiB (patches, pixel values) and one for the small ones (cu_seqlens, position
  ids, grid), on device 0.
- Phase-1 simplifications: the planned encoder packs a batch's misses into
  launches of at most 65,536 rows of its first `vision_rows` field, every
  family; a bare MEF packs one image per launch for qwen3_5 (gemma4 and
  minimax_m3 pack a batch's misses into ragged launches of at most 65,536
  patches: 26 images at gemma4's 2,520-patch ceiling, and minimax_m3's largest
  image or clip segment). The cache bounds each item to one launch when first
  seen, and encoder output takes a D2H→H2D round trip so the cache stays
  host-resident.

## Artifacts and flags

Vision serves in one of two modes, so they can be compared side by side:

- **From a pipeline artifact** (`--model <dir>.m`, see
  [serving a pipeline artifact](serving.md#serving-a-pipeline-artifact)). The
  engine binds the encoder from the `vision` graph's named input and output
  trees (`engine_core::vision_plan`): each input sits in a group whose kind says
  how a batch's items pack into one launch (`vision_rows` concatenate along
  their first symbolic dim, `vision_segments` are `cu_seqlens` offset by the
  rows before them, `vision_row_index` indexes the item's own rows,
  `vision_self_index` indexes the field's own entries, `vision_host_max` is a
  host scalar maximum), so it holds no per-model input layout. A preprocessing
  graph may also return an `item_positions` group, the item's M-RoPE positions
  relative to its first placeholder token and how far it advances the text after
  it; the decoder takes those instead of laying positions out from the item's
  merged grid. An artifact whose vision graph names no inputs, or that has no
  `vision_preprocess` graph, is a startup error.
- **From a bare vision MEF** (`--vision-mef-path`, exported with
  `gen_mef --vision-output`; see the gen-mef README's
  [vision-only export](../tools/gen-mef/README.md#vision-only-export)). The
  model family's encoder binds the MEF's inputs by its own slot layout.

A bare MEF encodes the model family's Rust preprocessor output, for images and
video. An artifact's encoder encodes its preprocessing graphs' output (see
[preprocessing graphs](vision-preprocess.md#preprocessing-graphs-on-the-cpu)).

Serve with:

| Flag                                   | Default     | Notes                                                                                                                                                    |
|----------------------------------------|-------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--vision-mef-path` (alias `--vision`) | *(empty)*   | A bare vision MEF; refused beside an artifact, whose `vision` graph takes its place.                                                                     |
| `--max-vision-cache-bytes`             | `768 MiB`   | Embedding cache byte budget; `0` disables, the default under `--encoder-pull-mode required`. Ignored without `--vision-mef-path`.                        |
| `--enable-device-vision-cache`         | off         | Keep repeated images' encoder output on the GPU in the KV arena's embedding leaf; see [GPU vision cache](#gpu-vision-cache).                             |
| `--max-image-embedding-rows`           | *(derived)* | Inject-buffer row capacity, the hard per-step ceiling on vision rows. Ignored without `--vision-mef-path`.                                               |
| `--vision-encoder-reserve-bytes`       | 0           | Device-0 free memory KV sizing and main capture leave for the encoder on a boot that cannot measure it; see [vision memory](#vision-memory-on-device-0). |
| `--encoder-pull-mode`                  | `preferred` | `required` never runs the tower and refuses images it cannot pull; see [encoder-only engines](vision-encoder-offload.md#encoder-only-engines).           |
| `--no-enable-prefix-caching`           | *(unset)*   | Not required with `--vision-mef-path`: media requests share the prefix cache safely via media-aware page hashes.                                         |

Vision needs the model's media metadata: the layout profile its items are sized
by and each modality's placeholder and optional begin and end token ids. The
engine locates embeddings by placeholder runs, including runs without markers.
An artifact carries them
in its `vision_config.json`, which `max export` writes from the checkpoint and
MAX's processors: the resize rule and its parameters, patch and merge sizes,
span token ids, video layout mode, byte caps, and the prompt text the router
writes around clips. The engine parses it with `multimodal`, as the router does,
and checks every preprocessing run against the layout it declares: its positions
cover the item's placeholder tokens, or, for a graph that returns none, its
patches fill the item's rows. A bare vision MEF takes them from the model's
registry entry and the compiled-in profile of the same name (`gemma4`,
`qwen3_5`, `minimax-m3`). The Rust preprocessors, which a
bare vision MEF uses, also need the family's pixel config beside the weights:
`processor_config.json` for gemma4 (falling back to the HF
`preprocessor_config.json`), and for qwen3_5 the HF `preprocessor_config.json`
plus `config.json` (whose `vision_config.num_position_embeddings` sizes the
position-embedding interpolation). minimax_m3 reads no pixel config; boot checks
`config.json`'s `vision_config` against the tower its preprocessing hardcodes.
GLM-5.3-Flash's artifact carries its layout in `vision_config.json` and its
tower weights in its weight loader, so the engine reads no processor config
for it.
The binary exits with a clear error when a required file is missing.

Two more boot checks sit behind the flag. Vision with
`--max-image-embedding-rows 0` is a config error: every scheduler-side vision
admission gate is sized by that capacity, and a zero would skip the gates and
trip the executor's row-capacity assert on the first media request. And the
model must have vision metadata at all. Gemma 4 has no registry entry: its 31B
and 26B-A4B checkpoints serve their images from their pipeline artifacts, and
the 12B checkpoints serve text only. MiniMax-M3.1 registers vision on
`modular/MiniMax-M3.1-preview-6L` and `modular/MiniMax-M3.1-preview-ep8-dp8`;
its other layouts serve images from their pipeline artifacts. GLM-5.3-Flash
serves images and video from its `max export` artifact, which needs no registry
entry.

### Inject-buffer sizing

The persistent inject buffers (`[rows, hidden]` bf16 embeddings plus
`[rows]` i32 scatter indices, ~10.5 KiB/row on gemma4-31B) are sized by
`--max-image-embedding-rows`. With chunked prefill and a positive token
budget, the default is `max(16384, max_batch_input_tokens)` and the explicit
minimum is `max_batch_input_tokens`. Only active placeholder rows count
toward capacity, including images spanning chunk boundaries and video clips
whose placeholder runs have intervening timestamps or delimiters.

With chunking disabled, or a zero (unlimited) token budget, the scheduler
can admit an entire prompt beyond the token budget. These modes retain the
legacy default `max(16384, max_batch_input_tokens + 2 x max item rows)` and
explicit minimum `max_batch_input_tokens + 2 x max item rows`, preserving
existing request capacity. This is not a bound on every possible prompt:
a request whose active image rows exceed the buffer is rejected. Enable
bounded chunked prefill to process larger media across several chunks.

Sizing never follows `--max-length` (262144 rows would cost 2.63 GiB/device
on gemma4-31B). Values above a 2^24-row hard cap are rejected before byte
sizing can overflow. Resolved rows and bytes/device are logged at boot, and
the KV sizer charges the bytes against the KV budget before the pool is
sized, not against the post-KV transient headroom.

### Vision memory on device 0

The encoder is a device-0 submodel, so device 0 carries what the other ranks
do not. Details and measurements are in
[GPU memory](gpu-memory.md#vision-encoder-memory).

- The vision MEF and its weights load before KV sizing
  (`Executor::load_vision_model`), on every family, so the pool is sized
  around them. The boot logs `vision encoder loaded before KV sizing` with the
  free memory the load took.
- A boot that measures its memory (MLRT reports allocation statistics) runs
  a vision warmup before sizing the KV pool: one prefill step at the widest
  chunk, at the tail of `--max-seq-len`, carrying the largest image the
  served profile lays out, the most rows and of those the most patches
  (a blank PNG through the serving preprocessor; for deepseek-v41, the widest
  strip at its span cap, which a search of square sizes does not reach):
  as many copies as fill `--max-image-embedding-rows`, or, for an image
  longer than the chunk, one copy spanning its end, which the step encodes
  whole as a served chunk does. A per-clip video family (qwen3_5) runs a
  second step with its largest clip (blank frames through the serving clip
  pipeline), whose 24,576 rows pass its largest image's 16,384. The encoder
  and the text forward run in each step, as an image or video prefill does,
  and each peak is an eager shape of the [memory ledger](gpu-memory.md),
  logged as `shape="vision prefill"` and `shape="video prefill"`; the ledger
  claims the largest. gemma4 frames and MiniMax-M3 segments are bounded by
  the image ceiling, so the image step covers them. No fixed encoder reserve
  is claimed, and main graph capture runs without the encoder's floor.
- A boot that cannot measure (MLRT's memory manager off, a pipeline stage)
  holds nothing for the encoder's activations unless
  `--vision-encoder-reserve-bytes` is set (minimax_m3's 16,384-row image
  peaks near 6 GiB). Under TP
  the pool pays for it only when device 0 is the device that bounds the pool.
  Main graph capture stops at that much free memory on device 0, so warmup
  cannot spend the encoder's room. So does a measuring boot whose vision
  warmup did not run (a spec adapter that warms no context step, or no image
  fits the inject capacity).
- After warmup, `vision encoder headroom on device 0 after initialization`
  reports free memory against the reserve, with a warning when it is short.

## Preprocessing graphs on the CPU

See [CPU preprocessing](vision-preprocess.md#preprocessing-graphs-on-the-cpu).

## MiniMax-M3 image preprocessing parity

See [Image parity](vision-video.md#minimax-m3-image-preprocessing-parity).

## Disaggregated vision encoding

See [Encoding offload](vision-encoder-offload.md#disaggregated-vision-encoding).

### Pulled video contract

See [Pulled video contract](vision-encoder-offload.md#pulled-video-contract).

### Encoder-only engines

See [Encoder-only engines](vision-encoder-offload.md#encoder-only-engines).

#### Images without their bytes

See [Pulled images](vision-encoder-offload.md#images-without-their-bytes).

### RDMA reads

See [RDMA reads](vision-encoder-offload.md#rdma-reads).

#### Sizing the landing

See [Sizing the landing](vision-encoder-offload.md#sizing-the-landing).

### Media handles

See [Media handles](vision-encoder-offload.md#media-handles).

### GPU-to-GPU pulls

See [GPU-to-GPU pulls](vision-encoder-offload.md#gpu-to-gpu-pulls).

### Standalone vision encoder

See [Standalone vision encoder](vision-encoder.md#standalone-vision-encoder).

#### Per-image timings

See [Per-image timings](vision-encoder.md#per-image-timings).

### Routing images to the encoder

See [Routing images](vision-encoder.md#routing-images-to-the-encoder).

### Running encoders on Kubernetes

See [Encoders on Kubernetes](vision-encoder.md#running-encoders-on-kubernetes).

## Sampler logit diagnostics

See [Sampler logit diagnostics](diagnostics.md#sampler-logit-diagnostics).

## Related docs

- [Orchestrator serving](orchestrator-serving.md) — fronting the engine with
  the OpenAI-compatible HTTP API.
- [Scheduling](scheduling.md) and [batching model](batching.md) — how vision
  batches fit the row/step model.
- [Troubleshooting](troubleshooting.md) — media rejection and vision-MEF
  load failures.
- [gen-mef README](../tools/gen-mef/README.md) — MEF compile flags.
