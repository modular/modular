# Vision preprocessing as a pipeline artifact role

Status: slices 1 (named vision trees) through 4 (`vision_preprocess` graphs)
done. Slices 5 (images) and 7 (video) run the graphs for an artifact, and their
merge gate is no regression against the Rust path. Slice 6 keeps the Rust
preprocessors for bare vision MEFs. Matching MAX serve's answers is a follow-up,
tracked under [Parity with MAX serve](#parity-with-max-serve). Slice 8 removes
the model keys left on the artifact path, under
[No model keys on the artifact path](#no-model-keys-on-the-artifact-path-slice-8).

## Goal

Express each vision model's preprocessing as a MAX graph written with the
Python graph API and exported by `max export` as a `vision_preprocess` role in
the `.m` artifact. Everything else Mach needs to serve the model's media also
goes in the artifact. Mach then runs any vision model through one generic
path:

```text
bytes -> decode (Rust, generic) -> vision_preprocess (MEF) -> vision (MEF) -> decoder
```

This is one more step toward deleting Mach's model registry. A vision model
served from an artifact reads nothing from the registry's vision rows.

Both modes serve side by side for the migration, for images and video alike:
an artifact binds the planned encoder, its `vision` section and its
`vision_preprocess` graphs, and a bare vision MEF binds the family encoder,
the registry's rows and the Rust preprocessors. The input kind picks the
path, so the new path can be compared with the old and switched off by
passing a MEF. Nothing here deletes the bare-MEF mode or its Rust.

## What exists today

- Mach has three hand-ported preprocessors in `vision-preprocess`:
  gemma4 (`lib.rs`, `config.rs`), qwen3_5 (`qwen.rs`), and minimax_m3
  (`minimax.rs`, `minimax/resize.rs`, `minimax/video.rs`). Each one has its
  own resize, normalize, patchify, aux tensors, alpha policy, and source of
  constants.
- Mach has three hand-written vision encoders with slot enums in
  `engine-rt/src/vision_executor.rs`. `VisionFamily`
  (`engine-core/src/config.rs`) dispatches across about eight files, and
  `EmbeddingSource` has one variant per family.
- Registry vision metadata: the `VisionDescriptor` (soft, begin and end token
  ids, plus a profile key) points at a `multimodal::Profile`. The profile holds
  the resize strategy and its parameters, the video layout mode and the byte
  caps.
- The artifact's `vision` role is only a MEF path today
  (`engine-cli/src/lib.rs`, `fill_from_artifact`). All three Python
  `_vision_spec`s pass `input_types()`, so the role exports with positional
  inputs and Mach ignores its trees.
- MAX Python serve preprocesses with numpy and PIL in its tokenizers, apart
  from MiniMax-M3's resize, which is a Mojo kernel run on the CPU. Inkling
  already normalizes raw pixels in-graph. MAX Python serve is in
  maintenance mode, so this work does not change it.
- About 3,300 non-test lines of Rust are per family. They stay, and serve
  the bare-MEF path. About 7,000 are generic and serve both paths: decode,
  containers, the sizing algorithms in `multimodal`, ingest, and the
  embedding cache.

## Boundary

| Stays in Rust (generic code)                                               | Comes from the artifact                                                                          |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| Decode (image, mozjpeg, OpenH264, HEVC, YUV to RGB), always to RGBA8       | `vision_preprocess` graph: alpha policy, resize, rescale, normalize, cast, patchify, aux tensors |
| The sizing algorithms (`smart_resize`, aspect-ratio-preserving, long side) | Which algorithm to use and its parameters                                                        |
| Frame sampling, MP4 timing, bomb and pixel caps                            | Video layout mode, byte caps, frame-sampling parameters                                          |
| `content_key`, run-count and token-count checks                            | Soft, begin and end token ids per modality                                                       |
| Embedding cache, dedup, packing rules per group kind                       | The `vision` graph and its named input and output trees                                          |

Sizing stays in host code because Mach and MAX Python serve both size on the
host today. The token count must be known before any graph runs: ingest checks
it against the router's count and builds the M-RoPE `MediaGrid` from it. Only
the sizing algorithms stay compiled into Rust. Their parameters come from the
artifact.

Alpha policy moves into the graph, so decode becomes uniform. Rust always
decodes to RGBA8. MiniMax-M3 lets Pillow's mode decide, so decode forces
alpha to 255 when Pillow would not open the file as RGBA. The graph then
composites on white (gemma4, M3) or drops the alpha channel (qwen).

## Design decisions

### 1. What: a separate `vision_preprocess` role

Preprocessing is its own role, not fused into `vision`.

- It works on one item at a time, before items are packed into a launch.
  The encoder works on a packed launch.
- A cached image skips the role entirely, but still goes through packing and
  the encoder's cache path.
- Its output tree is the `vision` role's input tree, path for path. Mach wires
  one role to the other by path and checks the match at load, so each role
  tests on its own.

### 2. Where: placement is independent of the role

Which device and which pool runs a role is a runtime decision, separate from
what the role is. The compiled device is already recorded in each role's
layouts.

- To start, `vision_preprocess` is compiled for the CPU and runs on Mach's
  existing media pool. This keeps today's behavior: preprocessing stays off
  the executor thread, and only patches are uploaded to the GPU.
- `vision` placement is unchanged.
- Mach's runner treats placement as data. Moving a role to the GPU, or the
  encoder onto the CPU pool, should not need new role code.

### 3. Data-dependent output shapes: no worse than today

Today the host computes the target size, resizing happens outside any graph,
and the vision graph receives patches whose symbolic dims bind at execute. The
graph takes the size the host resolved as a small CPU int tensor. It gives its
outputs fresh symbolic dims, the pattern
`ops.broadcast_to(shape_tensor, out_dims=...)` already uses. The resize ops
already lower through a size tensor (`shape_to_tensor(size)`).

This is good enough to ship. How MAX should express value-dependent shapes in
general is a separate, later question.

### 4. Packing items into one vision launch: by group kind

Today gemma4 concatenates and remaps its gather index, M3 packs greedily under
a 65,536-patch budget, and qwen runs one item per launch. To pack generically,
`vision_preprocess` returns kinded groups, and Mach applies one rule per kind.
This is the same one-table pattern `engine-batch` uses:

| Kind (proposal)     | Pack rule across items                                   | Example leaves                               |
|---------------------|----------------------------------------------------------|----------------------------------------------|
| `vision_rows`       | Concat along the first symbolic dim                      | Patches, position ids, qwen bilinear tables  |
| `vision_segments`   | Concat, offset by the running total, drop the leading 0  | `cu_seqlens`                                 |
| `vision_row_index`  | Concat, offset by the row base (the sentinel follows it) | gemma4 `pool_gather_index`                   |
| `vision_self_index` | Concat, offset by the field's own length before it       | Qwen2.5-VL `window_index`                    |
| `vision_host_max`   | Max over items, as a CPU scalar                          | `max_seq_len`, `max_seqlen`, `max_grid_size` |
| `item_positions`    | Not packed: the decoder's, one item at a time            | `position_ids`, `position_advance`           |

Qwen2.5-VL's `window_index` indexes merged tokens, not the anchor's patch
rows, so MAX offsets it by its own length, the patch rows over
`spatial_merge_size**2`. `vision_self_index` packs it the same way.

The patch budget per launch becomes an artifact dim bound, written the way
`batch_processor` bounds are, rather than an M3 constant.

### 5. Parity reference: MAX Python serve's processors

Since MAX Python serve stays as it is, its processors are the reference. The
graph has to match them at least as well as Mach's Rust does today. The graph
is export-only: it is registered under the role but not compiled during
`max serve`.

- M3 is bit-exact by construction, because it uses the same Mojo
  `resize_cubic`.
- gemma4 and qwen use PIL bicubic (a=-0.5, antialiased), which Mach's Rust
  matches only within a tolerance. `ops.resize_bicubic` gained antialiasing,
  in float32, so the gemma4 and qwen graphs match MAX serve within a level
  or two, not bit for bit. See decision 7.

### 6. Everything in the artifact

`max export` writes a `vision` component section beside `model`:

- The layout profile: the image and video sizing strategy and its parameters,
  video layout mode, frame sampling, byte caps, and the layout-hint support
  flag. This is a serialized `multimodal::Profile`.
- Modality tokens: soft, begin and end ids for image and video.
- The encoder memory reserve (M3 reserves 6 GiB today).

Mach builds its `Profile` and `MultimodalTokens` from this section instead of
the registry. The orchestrator keeps its own copy of the profiles for now;
moving the router to the artifact is a separate step.

A snapshot test pins the Python-emitted section for each model. A Mach test
reads that snapshot and requires it to equal today's `REGISTRY` row, so the
handoff from registry to artifact is checked before the row is deleted.

### 7. The resize: Pillow's filter, not Pillow's arithmetic

The gemma4 and qwen graphs resize the decoded uint8 pixels with the
antialiased a=-0.5 bicubic, which accumulates in float32, as
`torch.nn.functional.interpolate` does with `antialias=True`, and rounds half
to even and clamps to uint8 levels once, before they rescale and normalize.

- The filter is what a model was trained on, so the graphs keep Pillow's.
  Pillow's uint8 arithmetic is not: it resamples in 22-bit fixed point,
  rounds and clamps to uint8 between its width and height passes, and since
  Pillow 13 picks the pass order by aspect ratio. Those choices move a
  resized pixel by a level or two, and at most by a few percent of pixels.
- Matching them bit for bit took a second, uint8-only kernel path. On the
  ChartQA gate it changed agreement with MAX serve, not accuracy: the
  float32 graphs scored the same as the Pillow-exact ones. So the kernel
  keeps the float32 path alone.
- Rounding and clamping after the resize keeps what a Hugging Face processor
  hands to its rescale and normalize: whole levels in [0, 255], as both its
  Pillow and its torchvision paths produce. It also removes the float
  resize's overshoot past black and white.
- Against Pillow, the float32 resize is within two levels, 0.2 on average,
  on smooth content. Where a hard edge near black or white overshoots
  between Pillow's passes, Pillow's clamp moves a few pixels further. A
  NumPy model of the resize puts that at up to 21 levels on synthetic
  charts, on 0.1 to 0.3% of pixels, and 8 levels on 0.002% of the
  golden-gate photo upscaled twice. The parity pytests compare against
  Pillow within two levels, 0.3 on average, on smooth images, and so does
  the Mach test on the Qwen goldens' sampled pixels (0.1 on average at
  most).

## Plan (each slice lands green, test first)

1. **Name the vision role's trees (Python).**
   - Pass `input_tree()` in the gemma4 and qwen3_5 `_vision_spec`s, and build
     one for M3.
   - Add the vision group kinds and a named `image_embeddings` output.
   - Extend the `graph_input_trees.json` snapshot to non-decoder roles.
   - Graph input order is unchanged, so MEFs are unaffected.
2. **Bind the vision role from its tree (Mach).**
   - Mirror #104135 for `vision`: plan the inputs, validate them against the
     MEF signature, bind them, and read the output by path.
   - Wire the encoder's output to the decoder's `vision_merge` group by path.
   - The Rust preprocessors still feed it. A parity test holds the planned
     inputs byte-identical to the three slot-enum encoders, as
     `planned_input_parity_tests` does. The slot enums are then deleted.
3. **Vision metadata in the artifact (Python and Mach).** Done as:
   - `max export` writes a `vision` section: the layout profile name, the
     tower's patch and merge sizes, and each modality's token ids, from the
     checkpoint's `config.json` (`PipelineModel.vision_metadata`).
   - Mach builds its `VisionDescriptor` from the section, checked against the
     `multimodal` profile. The registry's vision rows stay for the bare-MEF
     mode.
   - The profile's sizing parameters stay in `multimodal`, which the router
     shares; moving them into the section waits on the router reading the
     artifact.
4. **`vision_preprocess` graphs (Python), one family per PR, M3 first**
   (bit-exact, lowest risk). The gemma4 and qwen PRs also add the
   antialiased bicubic op. Each family needs:
   - A pytest that compares the graph with the MAX Python processor on a
     fixture set, with a module-scoped compile.
   - A Mach test that runs the exported CPU MEF on Mach's existing goldens
     (`testdata/{qwen,minimax_m3}/goldens.json` and the gemma4 parity images)
     and compares it with the Rust preprocessor's output.
5. **Run `vision_preprocess` generically (Mach).**
   - Load the role, place it per its layouts (CPU, on the media pool), and run
     it per item.
   - Collapse `EmbeddingSource::{Patches, QwenPatches, MiniMaxPatches}` into
     one variant of named tensors.
   - Add the kind-driven packing.
   - Fold the preprocess MEF into `vision_compat` for disaggregated encode.
   - Gate: no regression against the Rust path, below.

   Status: the role runs on the media pool for a planned encoder's images,
   behind `--vision-preprocess` (default `graph`), and `vision_compat` folds
   in its MEF. The kind-driven packing already came with slice 2. The
   family `EmbeddingSource` variants stay: the bare-MEF family encoders read
   them, and the artifact path already produces `EmbeddingSource::Inputs`.

   The gate is no regression against the Rust path, which bare MEFs keep.
   On one B200, the first 200 ChartQA test charts, as images and as clips of
   8 still frames at 2 fps, are asked at temperature 0, 8 at a time, of Mach
   serving the artifact with `--vision-preprocess graph` and with `rust`, for
   Gemma 4 31B and Qwen3.8-27B NVFP4. Each model and modality passes when
   the graph's relaxed accuracy is at least the Rust path's less
   `2 * sqrt(d) / n`, the paired (McNemar) margin, where `d` counts the
   charts exactly one of the two arms answers correctly. Agreement and
   preprocessing time are recorded, not gated. MiniMax-M3 needs an 8-GPU
   box; its graphs equal the Rust path bit for bit on the goldens, the
   checked-in clips and 200 ChartQA images.

   Results with the float32 resize of decision 7, on one artifact per model
   (graph against Rust, relaxed accuracy, `d`, bar, answers alike):

   | Model and modality        | Graph |  Rust |    d |   Bar | Alike   |
   |---------------------------|------:|------:|-----:|------:|---------|
   | Qwen3.8-27B NVFP4, images | 0.735 | 0.715 |   10 | 0.032 | 174/200 |
   | Qwen3.8-27B NVFP4, clips  | 0.720 | 0.755 |   19 | 0.044 | 160/200 |
   | Gemma 4 31B, images       | 0.700 | 0.705 |    1 | 0.010 | 190/200 |
   | Gemma 4 31B, clips        | 0.625 | 0.625 |   12 | 0.035 | 171/200 |

   All four pass, with no request errors. Qwen's clips pass by 0.009.

6. **Route by input kind, keep Rust for bare MEFs.** A `.m` artifact
   preprocesses its images and video with its `vision_preprocess` graphs, and
   a bare vision MEF with the family's Rust preprocessor and encoder, as
   today. `--vision-preprocess rust` keeps the Rust preprocessors available
   on an artifact for comparison. Nothing the bare path needs is collapsed or
   deleted: `--vision-mef-path`, `VisionFamily`, the per-family code in
   `vision-preprocess`, `MediaPreprocessor::for_family`, the family arms of
   `media_ingest.rs`, `executor.rs` and `media.rs`, and the family
   `EmbeddingSource` variants all stay.
   - What remains is the artifact path's throughput at eight media
     workers. The graphs do more CPU work per pixel than the Rust path, which
     is a quality item for the artifact path, not a blocker.
7. **Video**, designed [below](#video-slice-7). One `vision_preprocess_video`
   run per encoder attention segment, fed as the frames leave the decoder.
   1. Video graphs (Python): qwen's image graph gains a frame axis, and M3
      gets a video graph. `max export` writes the `vision_preprocess_video`
      role. A pytest per family runs MAX's video processor on decoded
      fixture clips and compares: M3 bit for bit per segment, qwen to its
      image graph's tolerance.
   2. Streaming runner (Mach), behind `--vision-preprocess`, for an
      artifact only: decode, buffer a segment's frames, run the graph,
      assemble items. On this path every family decodes with M3's PyAV-exact
      converter; a bare MEF's video is unchanged. Tests: today's Rust video
      path on the checked-in clips (M3 bit for bit, including the
      B-frame-free 320x240 clip whose packed inputs equal MAX's); a GPU test
      that qwen's packed segments encode bit for bit as the whole clip does.
      Measures the per-run cost, peak memory and
      `max.media.video_prepare_time`.
   3. Gate: slice 5's, on the clips. Recorded, not gated: on a 768-frame 4K
      qwen clip, peak media-pool memory (target under 1 GB; up to 24 GB on
      the Rust path), and p50 `video_prepare_time` against the Rust path at
      eight workers (target within 10%).

   Status: all three are in. The results are under
   [Video results](#video-results).

Out of scope: vision weight binding (`vision_weights.rs`, M3's f32-to-bf16
narrowing), which belongs with the artifact's weight loader work.

## Video (slice 7)

Video runs the graph once per encoder attention segment: the frames whose
embeddings the tower computes together. Rust keeps the container, the clip
layout and the decode, and hands each segment's frames to the graph as they
leave the decoder.

### The segment is the unit

Each tower attends only within a segment, and the host lays every segment
out from the container header before it decodes a frame. qwen's segment is
one temporal patch: its `cu_seqlens` has one entry per patch (MAX's
`get_seqlens`, Mach's `seqlens` in `qwen.rs`). The following table lists
each family's segment and what sizes it.

| Family     | Segment              | Frames per run | Engine item | Resize target from                              |
|------------|----------------------|---------------:|-------------|-------------------------------------------------|
| gemma4     | One frame            |              1 | Segment     | The video token budget and the frame size       |
| qwen3_5    | One temporal patch   |              2 | Clip        | The clip budget and the sampled frame count     |
| minimax_m3 | Four temporal groups |        Up to 8 | Segment     | The hint's long side, then the area budget      |

So a segment's embeddings depend only on its own frames and on the target
the host already computed for the clip.

### Memory and latency

A run holds its frames as RGBA8 and, for the resize, as float32 RGB: about 16
bytes per source pixel. The following table compares one run per segment
with one run per clip at the 768-frame sampling ceiling qwen and M3 share.

| Source | gemma4 segment | qwen segment | M3 segment | Whole clip, 768 frames |
|--------|---------------:|-------------:|-----------:|-----------------------:|
| 720p   |          15 MB |        29 MB |     118 MB |                11.3 GB |
| 1080p  |          33 MB |        66 MB |     265 MB |                25.5 GB |
| 4K     |         133 MB |       265 MB |   1,062 MB |                 102 GB |

- qwen's Rust path holds every sampled frame as RGB, 3 bytes a pixel,
  under `MAX_CLIP_DECODED_PIXELS` (8 Gi pixels, about 24 GB). gemma4 holds
  its up to 32 frames, and M3 streams one. MAX's processors hold the sampled
  frames too; M3's own comment puts a 530-frame 4K clip at 12.7 GB.
- Per segment, qwen's retained set becomes its output, which the clip
  budget bounds: 12,288 tokens are 49,152 patch rows of 1,536 float32, 302
  MB. On the artifact path `MAX_CLIP_DECODED_PIXELS` no longer applies, the
  fix its `TODO(DISTINF-523)` asks for; the bare-MEF path keeps the cap.
- M3 at 4K is the large case: 1.06 GB per in-flight clip, 8.5 GB across
  eight media workers. A resize that reads uint8, as MAX's M3 video path
  does, drops the float32 copy and brings it to 265 MB. The uint8 resize
  drops the same copy for qwen; gemma4 still composites its alpha in float32
  at full resolution.
- Latency: the resize work per pixel is the same either way, and one run per
  segment adds the run's fixed cost per segment, at most 384 runs for qwen,
  96 for M3 and 32 for gemma4. The
  [CPU table](../multimodal.md#preprocessing-graphs-on-the-cpu) puts the
  graph at 10 to 25 ms per source megapixel, PNG decode included, so a 720p
  qwen segment is 18 to 46 ms of work. A fixed cost under 1 ms keeps the
  overhead under about 5% at 720p and 2.5% at 1080p. Slice 7.2 measures it.
- A clip is hundreds of images' worth of resize, so the media-pool
  throughput gap in the risks below matters to the artifact path's video as
  it does to its images.

### Graph contract

- An optional `vision_preprocess_video` role takes one segment:
  `uint8 [frames, height, width, 4]` at source resolution with alpha 255,
  and `int64 [k, 2]`, the resize targets in order. M3 passes two, the
  long-side target and the area-budget size, equal when MAX resizes once.
  The others pass one.
- The host passes whole temporal groups, padding the clip's last group by
  repeating its last frame, so qwen's frame count is static. The graph
  numbers the segment's temporal positions from 0 (M3's `t` restarts per
  segment, as its items do today), and returns the `vision` role's input
  tree, checked at boot by `VisionPlan::preprocess_fields` as the image
  role is.
- gemma4 exports no video role. A frame is a one-frame image, and
  compositing on white is the identity at alpha 255, so ingest runs
  `vision_preprocess` when the video role is absent.
- qwen's video graph is its image graph with a frame axis: an image is the
  one-frame case, padded the same way. M3's video graph is not its image
  graph, because MAX resizes video frames in float without rounding to the
  uint8 grid, and can resize twice.
- Clip structure and timestamps never enter the graph. The host lays the
  clip out from the container header and the profile's video config
  (sampling rule, `VideoLayoutMode`, temporal patch size, groups per
  segment), as the router does. Those also give the frames per run, so the
  artifact's `vision` section adds nothing. Timestamps are prompt text the
  router writes.

### Outputs to the vision input tree

- Each run returns one segment's encoder inputs as `EmbeddingSource::Inputs`.
- gemma4 and M3: the segment is the engine item, keyed as today, gemma4's on
  the frame's source index and M3's on the segment index.
- qwen: the clip stays one item, so ingest packs its segments with
  `VisionPlan::pack`, the same rules that pack items into a launch. The
  result has `grid_t` rows of `(1, h, w)` and `t * h * w` position rows,
  where the Rust pack has one `(t, h, w)` row and `h * w`. The tower computes
  the same thing from both: attention, rotary positions and `spatial_merge`'s
  position replication all work per temporal patch. A GPU test holds the
  embeddings bit for bit.
- The decoder side is unchanged: `MediaGrid` and the run claims come from
  the host's layout.

### What stays in Rust

- Generic, shared by both paths: MP4 demux and sample tables, `mp4_timing`
  frame selection, keyframe-seek planning, H.264 and HEVC decode, the
  PyAV-exact YUV-to-RGB conversion and colour tags, the sampling rules and
  clip layouts in `multimodal`, the byte, pixel and timing refusals, and
  content keys. The artifact path adds the segment frame buffer.
- Converged on the artifact path only: gemma4 and qwen frames convert with
  OpenH264's `write_rgb8` on the Rust path, not the PyAV-exact converter M3
  uses. On the artifact path they use M3's, which the graph needs to match
  MAX's pixels.
- Kept for the bare-MEF path, unchanged: qwen's `new_video`,
  `preprocess_clip`, `preprocess_video_clip`, `patchify_clip` and
  `QwenClipPreprocessor`; M3's `ClipWriter` and `minimax/resize.rs`;
  gemma4's `preprocess_video`; and `MAX_CLIP_DECODED_PIXELS`.

### Alternatives

- **One graph run per clip, under a decoded-pixel cap**: one run, outputs
  that are already the item, and the kernel pool parallelizes over every
  frame. It loses on memory: 768 sampled frames are 25.5 GB at 1080p and 102
  GB at 4K. A cap at the Rust path's 24 GB refuses 4K clips past 194 sampled
  frames, 97 seconds at qwen's 2 fps. That refuses at least the 63 of
  Video-MMMU's 900 clips that are 4K lectures at 768 frames, which MAX
  serves. Reading uint8 still leaves such a clip at 25.5 GB per in-flight
  request.
- **Keep an artifact's video on the Rust path**: no work, and M3's clips
  already match MAX bit for bit. But the artifact path would then depend on
  per-family code and registry rows for video, gemma4 and qwen frames would
  keep OpenH264's conversion, which is not MAX's, and qwen would keep holding
  every sampled frame, up to 24 GB.

### Strongest counter-argument

A 768-frame qwen clip becomes 384 graph runs plus a host pack that a
whole-clip graph does not need, and the memory problem is the float32 copy,
which a uint8-reading resize removes: fix the op, not the shape.

Even reading uint8, a 768-frame 4K clip holds 25.5 GB per in-flight
request, against 66 MB per qwen segment, and the pack is the launch packer
that already runs. Evidence that would change the decision:

- A per-run fixed cost over about 1 ms. Letting a qwen run carry several
  segments would answer that before a whole-clip graph would.
- MAX serve refusing long 4K clips, which would make a cap cost no parity.
- qwen moving to one item per segment, as M3 already is. The pack would
  go away, but content keys fold into KV page hashes, so the router's
  layout would change with it.

### Open questions

- Can M3's video graph resize uint8? The antialiased `ops.resize_bicubic`
  now reads and returns uint8, and the image graphs use it, but M3's video
  graph runs two resizes with no rounding between them, so it still casts
  its frames to float32 first. A uint8-reading op that returns float32 would
  take that copy out. Not done: it decides only M3's 4K peak, 1.06 GB or
  265 MB per in-flight clip, and qwen's measured 4K peak is already 0.5 GB.
- Should a model need Pillow's exact pixels? The Pillow-exact uint8 kernel
  and its tests survive in commit `fabbd4fd`.
  If a model ever fails the accuracy gate, not just agreement, on the one-
  or two-level difference, it can come back as an `ops.custom` op scoped to
  that model's graph.
- Answered: a same-size resize is the identity in the graph, bit for bit.
  M3's video graph always runs both resizes and matches MAX, which skips
  them, on clips at the target size.
- Video-MMMU is the parity follow-up's clip set for all three families. gemma4
  samples 32 frames from the whole clip, so on its 900 lectures, minutes long,
  an answer depends more on which frames were sampled than on how they were
  preprocessed. A set of clips under about 30 seconds, where 32 frames cover the
  clip, gives gemma4 a test that preprocessing can move.

### Video results

- Graph parity with MAX serve's video processors (pytests, synthetic
  clips): M3 equals MAX bit for bit per segment, including two segments
  with an odd frame count, an upscale, and a clip that resizes twice. Two
  things were needed: the graph's float32 division lands an ulp from
  numpy's, so M3's video normalize divides in float64 and rounds; and the
  two resizes' output dims need distinct names, or the compiler takes the
  second to keep the first's size. qwen's video graph, which resizes each
  frame in float32, matches within two levels, as does a gemma4 frame
  through the image graph at the video target.
- The tower: a qwen clip's `(t, h, w)` grid and `t` grids of `(1, h, w)`
  over the same rows encode bit for bit alike on a B200, with and without
  deepstack.
- Mach against the Rust path on the checked-in H.264 clips: M3's segments
  are equal bit for bit at 1 and 5 frames a second. Qwen's packed clip is
  equal in every tensor but the pixels, which differ by at most 3 levels,
  and gemma4's frames by at most 11, the Rust path's OpenH264 conversion
  and resize against MAX's.
- Cost, Qwen3.5 on the pool box's Xeon (a shared node, so a noisy baseline): a
  run's fixed cost is 0.95 ms (a 32x32 segment). A 720p segment resized to
  704x1280 takes 12.5 ms, and to 352x640 9.0 ms, so the fixed cost is 8 to 11%
  at 720p, over the 5% target, and 6% at 1080p. Whole clips, graph against Rust,
  one worker unless noted:

  | Clip                             |  Graph |   Rust | Graph peak | Rust peak |
  |----------------------------------|-------:|-------:|-----------:|----------:|
  | 720p, 64 frames                  |  1.6 s |  1.5 s |     500 MB |    729 MB |
  | 720p, 64 frames, 8 at once (p50) |  2.3 s |  1.8 s |     4.3 GB |    5.0 GB |
  | 1080p, 64 frames                 |  3.7 s |  2.0 s |     532 MB |    721 MB |
  | 1080p, 768 frames                | 21.2 s | 14.1 s |     405 MB |    4.9 GB |
  | 4K, 768 frames                   | 57.4 s | 34.4 s |     497 MB |   18.6 GB |

  Peak memory meets the 1 GB target at 4K. Time misses its target: at eight
  workers the graph's p50 is 33% over the Rust path's, the image path's CPU-work
  gap. Letting a run carry several temporal patches would cut the fixed cost;
  the per-pixel work is the image path's throughput item.

## No model keys on the artifact path (slice 8)

After slice 7, an artifact's pixels need no per-family Rust, but three
things on its path still key on the model: `VisionFamily` picks the media
pipeline and the vision weights, the layout `Profile` is looked up by name
in `multimodal`'s compiled-in registry, and the orchestrator's prompt text
comes from its `VISION_MODELS` table keyed by Hugging Face id. Slice 8
moves each onto data the artifact carries, with no new mechanism. The
bare-MEF path keeps every table as its fallback.

- **After pixels: graphs and the IO tree.** The planned encoder already
  binds from the vision role's tree. The media pipeline becomes the
  artifact's graphs alone, so it needs no family. M-RoPE takes each item's
  positions from its graph (slice 8.4), and a bare MEF's from the merged
  grid ingest lays out.
- **Before pixels: `vision_config.json`.** Token counts, prompt markers and
  the routing span must be known without pixels or a MAX runtime, so they
  cannot come from a graph. `max export` writes them as one plain config
  file with no model keys: per modality, the existing `VisionConfig` (patch
  and merge sizes, resize strategy and its parameters, span tokens, template
  markers, video layout mode), the byte caps, and the prompt strings now in
  the orchestrator's `Family`. `multimodal` parses it into the same
  `Profile` its registry holds, so one parser and one set of layout math
  serve both. `ResizeStrategy` stays the closed set of three rules.
- **The orchestrator** reads the engine's copy: `GetModelInfo` returns the
  raw `vision_config.json` bytes and their sha256, so the router lays out
  with exactly the file the engine loaded. Mammoth's Go orchestrator has
  its own `visionFamilyByModel` and would need its own reader for the file,
  which is out of scope here.
- **Consistency guard.** Ingest checks that each preprocessing run returns
  what the declared layout promised: positions for exactly the item's
  placeholder tokens when the graph returns them, and otherwise the first
  `vision_rows` field's length is the item's tokens times `merge_size`
  squared. A mismatch fails that request with an error naming both counts.

Slices, Qwen3.5 first, then Gemma 4 and MiniMax-M3:

1. The artifact's media pipeline and vision weights without `VisionFamily`.
   Test: each family's artifact path prepares the same encoder inputs and
   positions as before.
2. `vision_config.json`: the Python export, the `multimodal` parser, the
   engine reading it instead of `profile(name)`, and the guard. Test: each
   family's exported file gives the layouts and routing tokens of today's
   compiled-in profile on the existing layout vectors.
3. `GetModelInfo` carries the file to the orchestrator, `VISION_MODELS` the
   fallback. Test: identical prompts and routing tokens from either source.
4. Graph-emitted item positions. A `vision_preprocess` graph may return an
   `item_positions` group: `position_ids`, int64 `[3, n]` for the item's `n`
   placeholder tokens, relative to its first, and `position_advance`, an
   int64 scalar, how far the item moves the running text position. Mach's
   M-RoPE stitcher (`engine-core/src/mrope.rs`) holds no grid math: text
   takes the running position on every axis, a placeholder run takes the
   running position plus its positions, and the run then advances the
   running position. A bare MEF's item feeds the same stitcher through
   `RunPositions::grid`. The length check above replaces the patch-count
   guard for a graph that returns positions. Qwen3.5's image and video
   graphs return them; Gemma 4 has no M-RoPE and returns none. Test: the
   Qwen3.5 pytest holds each image's and temporal patch's positions to
   MAX serve's `get_rope_index`, and the engine-rt test holds them to the
   bare path's grid layout.

Status: all four are in. An image whose rows come from a disaggregated
encoder or the embedding cache runs no graph, so its positions come from
its merged grid. That is right for Qwen3.5; a model whose positions are not
its grid's would need the encoder to send them.

What still keys on the model on the artifact path, and why:

- `VisionFamily` gates MiniMax-M3's `config.json` check before its encoder
  loads, sizes its 6 GiB encoder reserve, and lets its fused MTP graph take
  image rows. The first guards the Rust preprocessor, which
  `--vision-preprocess rust` still runs on an artifact; the other two are
  per-model numbers the artifact does not carry yet.
- The vision weights follow the registry's `WeightAdaptation`, as the
  language weights do, until the artifact carries a weight loader.
- The `ModelParams` row itself is still looked up by model id, as for the
  decoder.
- Mammoth's Go orchestrator keeps its `visionFamilyByModel`.

## Parity with MAX serve

Matching MAX serve's answers gated slice 5 until it moved out of the merge, to
be debugged as a follow-up; MAX's processors stay the pixel reference (decision
5). The runs below are on one B200, the first 200 ChartQA test charts as images
and as clips of 8 still frames at 2 fps, at temperature 0, with the float32
resize of decision 7. The answers, prompts and scripts from that run are not
committed to this repository; the numbers that matter are here. The committed
preprocessing goldens are under
`max/mach/crates/vision-preprocess/testdata/`.

Tested:

- Pixels: MiniMax-M3's graphs equal MAX's processors bit for bit, images
  and video. Gemma 4's and Qwen3.5's graphs, image and video, are within two
  levels of MAX's Pillow resize on the fixtures. A Pillow-exact resize,
  since removed, matched them bit for bit and moved agreement, not accuracy.
- Image prompts tokenize to the same ids on 200 of 200 for both models.
  Asked as text alone, the engines generate the same ids on 200 of 200, and
  asked one request at a time, each engine repeats itself exactly.
- Given the same pixels, charts cut to a size neither engine resizes, the
  engines give the same answer on 197 of 200 images for Qwen and 200 of 200
  for Gemma 4.
- The Qwen clip prompt, fixed: Mach's orchestrator dropped the
  `<|vision_start|>`/`<|vision_end|>` pair the Qwen3.5 template renders
  around a clip, which transformers, MAX serve, vLLM and SGLang keep. With
  the pair, the graph agrees with MAX on 0.845 of the clips, up from 0.800.

The share of answers alike, Mach with the float32-resize graphs against MAX
serve. Qwen clip pairs are before and after the prompt fix:

| Answers alike                   | Qwen images |   Qwen clips | Gemma 4 images | Gemma 4 clips |
|---------------------------------|------------:|-------------:|---------------:|--------------:|
| 8 at a time                     |       0.845 | 0.800, 0.845 |          0.950 |         0.900 |
| One at a time                   |       0.835 | 0.800, 0.830 |          0.950 |         0.890 |
| One at a time, no resize        |       0.985 | 0.810, 0.945 |          1.000 |         0.980 |
| MAX twice, 8 at a time          |             |        0.985 |                |         1.000 |
| MAX, one at a time against 8    |       0.900 |        0.945 |          0.995 |         0.990 |

On the clips, 8 at a time, relaxed accuracy is 0.710 and 0.705 for MAX's
two runs, 0.740 for the graph and 0.720 for Rust on Qwen; 0.615, 0.615,
0.630 and 0.625 on Gemma 4.

Suspected:

- The image gap is the float32 resize, which the answers amplify: its one-
  and two-level differences cost 5 points of agreement on Gemma 4's images
  and 15 on Qwen's, whose answers flip under any perturbation. It costs no
  accuracy, so the graphs keep it (decision 7).
- The video-only residual is the decode of predicted frames, OpenH264 and
  `yuv_rgb` against libavcodec. On clips that need no resize, Qwen differs
  on 11 of 200 and Gemma 4 on 4, against 3 and 0 on the same charts as
  images. Clips of intra frames alone differ on 6, 2 of them real answers;
  clips with predicted frames on 9 to 11, in High or Baseline profile and in
  grey with no chroma. Not confirmed tensor by tensor.
- The old gate's agreement bar, MAX's agreement with a second MAX run, is
  too tight to be a noise floor: two MAX runs that batch alike agree almost
  everywhere, but MAX alone changes 10% of its Qwen image answers between
  one request at a time and 8 at once.

Next to test:

1. Decode the no-resize clips 45, 73, 97, 117 and 143 with PyAV and with
   Mach's decoder, and diff the RGB frames.
2. Check MiniMax-M3's clip prompt layout against MAX's.
3. Make the noise floor batching-aware.
4. Run Video-MMMU, which needs a Hugging Face token, and MiniMax-M3 on an
   8-GPU box.
5. Port the clip-layout fix to the Go orchestrator
   (`TestInjectMarkers_QwenClipUnitsConcatenateWithNoSeparator`).

## Risks

- **Bicubic parity for gemma4 and qwen.** If a=-0.5 with antialias needs
  kernel work, slice 4 for those families waits on it. M3 doesn't.
- **CPU MEF throughput on the media pool.** Today's path uses SIMD
  `fast_image_resize`. A gap means tuning the kernel or changing placement,
  not changing the design. Measured in slice 5 and again after the resize
  moved to uint8: one image takes about as long either way, but eight workers
  get about a third of the Rust path's gemma4 images per second (2.4 to 4.0x
  fewer across runs and sizes). The cause is the graphs' work, not
  contention: on one core a 3000x2000 gemma4 image takes 188 ms through the
  graph against 45 ms in Rust, PNG decode included, which one run hides by
  spreading over MAX's kernel pool. The uint8 resize did not narrow it. No
  media or kernel pool setting closes the gap (see
  [multimodal serving](../multimodal.md#preprocessing-graphs-on-the-cpu)).
  Closing the gap is part of the artifact path's quality, for images and
  video; the bare-MEF path keeps the Rust preprocessors meanwhile.
- **Two copies of the profile until the router moves.** The equality test in
  slice 3 keeps Mach's artifact copy, the `REGISTRY` row and the orchestrator
  in agreement until the router reads the artifact.
