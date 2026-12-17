# Vision video paths

Read this page when you touch how a video request becomes frames, temporal
patches or encoder segments: the clip layout, the sampling rules, the decode
path, the per-family refusals and the parity results. It covers gemma4's
per-frame path, MiniMax-M3's segment path, GLM-5.3-Flash's temporal-patch
path, and MiniMax-M3's image preprocessing parity.

## Video

This section describes gemma4's per-frame path; qwen3.5 lays a clip out as
one item ([Qwen3.5 video contract](qwen35-video-contract.md)), MiniMax-M3
as one item per encoder segment ([below](#minimax-m3-clips)), and GLM-5.3-Flash
as one item per temporal patch ([below](#glm-53-flash-clips)).

A video request carries the raw MP4 bytes; the engine demuxes with `re_mp4`,
samples frame indices by the shared linspace rule (numpy-truncation
semantics, pinned to identical goldens in the shared `multimodal` crate and
the router), decodes with OpenH264, and attaches the sampled frames as
consecutive image-like spans — each frame then flows through the same
resize/encode/inject pipeline as an image.

- **Frame layout is config, not new code**: frames use the image resize path
  with a smaller budget (`max_soft_tokens` 70; 16:9 lands on 66, 4:3 on 63,
  square on 64), carried as the `video` field on the model's `Profile`. A
  32-frame 16:9 clip is ~2112 soft tokens, so serve with `--max-length 4096`
  or larger — a prompt that reaches `max_seq_len` is rejected up front with
  `INVALID_ARGUMENT` (input too long).
- **Keyframe-aware decode**: each sampled frame decodes from its governing
  keyframe (`stss`), so a long clip does not decode every frame to keep 32.
  Sampled frames are byte-identical to a full decode (pinned by test).
- **Per-frame cache keys**: each frame gets its own embedding-cache entry —
  the clip's `content_key` mixed with the frame's SOURCE sample-table index
  (`frame_content_key` in the shared `multimodal` crate, a pure Rust rlib
  with no C ABI export on the mach side; the router pins the same goldens so
  the two cannot diverge). Sharing the clip key would resolve
  every frame to frame 0, and keying on the ordinal within the sampled set
  would alias different frames across requests that sample the same clip at
  different densities. Derived keys never travel on the wire.
- **Reordered (B-frame) H.264 is served.** A container whose
  composition-time offsets actually vary (`ctts`; a constant or all-zero
  `ctts` is not reordering) decodes start-to-end: OpenH264's reorder buffer
  emits frames in display order (pinned byte-exact to PyAV on the B-frame
  fixtures), and the keyframe-seek fast path stays reserved for B-frame-free
  streams, so a long reordered clip pays a full decode. Known caveat:
  OpenH264 has small localized pixel drift vs libavcodec on x264 b-pyramid
  streams (starts at 3-consecutive-B runs, heals at the next I-frame);
  answer-level output is validated.
- **One clip per request** is the validated shape. Video plus image in one
  request is not rejected: ingest reconciles each item against its own
  modality's placeholder runs, and telemetry labels such a request `mixed`
  (`RequestModality::Mixed`), but the combination is untested. Spec + video
  on one boot was validated with a `--use-greedy-acceptance` spec MEF
  (byte-identical greedy output, ~1.9x decode TPOT in a probe) while the base
  graph still ran image prefill; it has not been rerun with the fused graph
  taking the images.

### MiniMax-M3 clips

MAX's `MiniMaxM3VideoProcessor` path, ported
(`vision-preprocess/src/minimax/video.rs` over
`multimodal::minimax_m3::video`):

- **Layout from the header.** Before any decode the engine reads `stsd`,
  `stts`, `ctts`, `elst` and `mdhd` and lays the clip out as MAX does: frame
  0, then a frame every `1/fps` seconds (1 fps by default, `fps` in
  `[0.2, 5]`), then the last frame; each frame resized by the image long-side
  rule at the hint's long side (672 by default, 504 or 1288 by `detail`); two
  frames per temporal group, an odd count padded with the last frame; one
  run per group, labeled `]<]{t:.1f} seconds[>[`. The wire `frame_count` must
  equal the group count (`FrameCountMismatch`) and `token_count` the tokens
  per group (`TokenCountMismatch`).
- **Frame selection.** MAX splits the sampled indices across up to 16
  decode threads; each seeks backward to its first index's time and takes,
  for index `i`, the first frame it decodes presented at or after
  `i / native_fps` minus half a frame interval. When the tables prove the
  frames sit at `k / native_fps` (constant durations, the standard edit
  list) and no keyframe has leading pictures, that frame is index `i`, and
  the engine decodes the index. Otherwise (a variable frame rate, B-frames
  without an edit list, a leading empty edit, or HEVC open GOPs, whose RASL
  pictures a decoder drops after seeking to their keyframe)
  `mp4_timing::TrackTiming::presentation` rebuilds the post-edit
  presentation times and libavformat's seek index from the tables, and
  `Presentation::select` replays MAX's chunks over them, reading which
  samples are RASL from their NAL headers. The labels and layout keep the
  indices, as MAX's do. Checked against MAX's own `_decode_frames_sampled`
  on decodable clips (`vision-preprocess/parity/video_vfr_reference.py`,
  libavcodec on one thread: with frame threads MAX's non-reference skip
  drops host-dependent frames) and against libavformat's seeks on every
  clip header (`multimodal/tests/m3_presentation.rs`).
- **MAX's own nondeterminism.** That is MAX's selection decoded on one
  thread. Production MAX decodes with 16 frame threads and skips
  non-reference frames while its next target is more than `lead`
  (`max(0.35, 10 / fps)` seconds) away; the packets already in flight
  outnumber that margin, so it can drop the B-frame it then wants and shift
  some sampled frames by one or two, by host core count (20 to 30% of them
  at 1 fps on ordinary B-frame clips on a 12-core host). Mach does not model
  it; it predates this path on H.264 B-frame clips. The fix belongs in MAX:
  drop the shortcut, or make `lead` cover the thread count plus the reorder
  depth.
- **Not modelled.** A clip with no sync table whose seek lands on a picture
  that is not a random-access point, after which a later CRA's RASL
  pictures decode differently; RASL pictures after a mid-stream BLA; and a
  constant-rate open-GOP clip with `sync` sample groups or a partial sync
  table, which falls back to index selection.
- **One engine item per segment.** The tower attends within segments of four
  groups, so a clip becomes one `RequestImage` per segment, each claiming its
  groups' runs, carrying `MediaGrid::VideoClip` and its own rows with `t`
  restarting at 0. A segment keys on `frame_content_key(clip_key, segment)`,
  and the request's content keys list the segment keys, so the embedding
  cache and the KV page hashes pin segments, not clips. The clip key's tier
  is the hint's, so one clip at two rates or sizes keys apart. A segment is
  at most 16,384 rows, as the largest image is, so the inject buffer and the
  65,536-patch launch hold any segment, and segments of one clip may land in
  different launches.
- **Decode.** OpenH264 decodes the sampled frames in display order. Each
  converts to RGB exactly as PyAV's `to_ndarray(format="rgb24")` does
  (swscale's SSSE3 converter, `src/yuv_rgb.rs`), with the colour matrix and
  range libavcodec tags the frame with: the SPS's VUI, else the `colr` box,
  else BT.601 limited range (`src/h264_colour.rs`). It is then resized in
  float with the bit-exact bicubic, a second time when a 3584-tier target
  overshoots the area budget. A frame is held at source resolution only
  until its own resize.
- **H.265 decode** (engine built with the `hevc` feature; see
  [HEVC build support](build.md#ffmpeg-build-support-hevc-decode-av-mux)).
  `hvc1` and `hev1` tracks decode through FFmpeg's libavcodec, the decoder
  MAX's PyAV runs, from the same demux and keyframe-seek plan as H.264
  (`src/hevc.rs`). The frame's own tags give the matrix and range, since the
  HEVC decoder sets them from the SPS alone. 8-bit 4:2:0 converts through the
  same port of the x86 swscale converter; any other format (Main 10, 4:2:2,
  4:4:4) through libswscale's `sws_scale_frame`, as PyAV 17 calls it, which
  needs libswscale 9 (FFmpeg 8.0) or newer and is refused on an older one.
  The checked-in clips' frames equal PyAV's x86-64 `rgb24` byte for byte,
  and their packed inputs equal MAX's pipeline run on those frames.
- **Refusals**, all `INVALID_ARGUMENT` with the item index:
  - As MAX refuses: `fps` above the source rate (so a source below 1 fps at
    the default rate), more than 301,056,000 resized pixels over the sampled
    frames, a frame aspect ratio over 200, an out-of-range hint.
  - Mach only: timing whose presentation timeline or seeks the tables
    cannot rebuild (`IrregularTiming`: several non-empty edits, an edit at a
    rate other than 1, an edit that drops frames, `sync` sample groups, a
    sync table libavformat reads differently, H.264 open GOPs at a variable
    frame rate); a segment over 16,384 rows
    (`SegmentTooLarge`, which only an explicit `max_long_side_pixel` above
    1,764 reaches, and which MAX encodes); a codec other than H.264, or
    H.264 and H.265 with the `hevc` feature; a colour
    matrix swscale does not convert (MAX's decode fails too); and a clip whose
    data ends before its sample table does, which MAX fills with an earlier
    frame and Mach refuses at decode.
- **Parity with MAX**, which decodes at `thread_count = 1` for the reference:
  a B-frame-free 320x240 clip's packed encoder inputs equal MAX's bit for
  bit, and so do its segment embeddings on a B200, a segment encoded in a
  launch without its sibling included. On x264 B-frame clips OpenH264's
  planes differ from libavcodec's on some frames: 6 of the 11 sampled frames
  of the reference clip, 30 to 945 of 115,200 samples each, by up to 160
  levels. Only those frames' rows differ (9,191 of 3,048,192 bf16 values),
  and the clip's embeddings keep a global cosine of 0.9991 (lowest row
  0.84).
- MAX's own frame choice depends on its host for B-frame clips: with frame
  threading and `skip_frame="NONREF"` it can return the next frame (index 24
  became 25 on a 384-core host). Mach takes the sampled indices exactly, as
  MAX does with one decode thread.

### GLM-5.3-Flash clips

GLM-5.3-Flash's artifact lays a clip out like MAX's `Glm5NextVideoProcessor`
(`glm5_next/vision/video_processor.py`) and tokenizer: the whole clip resizes
onto one canvas, consecutive frames pair into temporal patches, and each patch
is its own tower pass (the model attends within a patch only), so the engine
encodes one `grid_t = 1` item per patch, the shape of an image's. A patch is
one placeholder run, and the prompt renders `<|begin_of_video|>`, then per
patch `<|begin_of_image|>`, the `<|image|>` run, `<|end_of_image|>` and the
text `{t:.1f} seconds`, then `<|end_of_video|>`. The wire item is one video
with `frame_count` the patch count and `token_count` the run length.

- **Sampling** is `sample_frames` ported step for step
  (`multimodal::glm5_next::video`): 2 fps, at most 2048 frames, a
  second-boundary walk against `int(duration)`, `np.linspace` fallbacks in both
  directions, a dedup after the fallback, and the last index repeated to an even
  count. A clip under half a second yields its first frame as one pair. The
  router and the engine call the same function on the container header (`stts`
  frame count and average rate, as `PyAV` probes them), so neither decodes to
  count runs. Labels are `index / fps` of every second sampled index.
- **Canvas.** `smart_resize` under 240,000 tokens with the clip's frame count
  in the budget, then shrunk until one temporal patch fits 8192 tokens, MAX's
  `max_entry_tokens`, which the tokenizer takes from the serving
  `max_batch_input_tokens` (8192 in every shipped recipe). The profile compiles
  8192 in; a deployment that serves MAX at another batch size lays a very large
  frame out differently.
- **Content size.** Where the frames sit inside the canvas depends on the
  clip's frame count (a clip under the token floor grows its frames to the
  canvas), which a temporal patch does not hold, so the host computes it
  (`multimodal::glm5_next::content_size`) and passes it beside the canvas.
- **Pixels** are MAX's bit for bit when the stream is B-frame-free: frames
  decode with OpenH264 and convert to RGB as `PyAV` does, then the
  artifact's `vision_preprocess_video` graph takes each patch's two frames,
  the content size and the canvas, and does the Pillow bicubic, zero pad,
  normalize and patchify with two distinct frames in the temporal slots
  (`parity/glm5_next_video_goldens_reference.py` pins eight clips and 703
  sampler cases). MAX decodes with `PyAV`/libavcodec; OpenH264 matches it
  exactly on I/P streams and drifts on localized pixels of x264 B-frame
  (b-pyramid) streams, as for the other families above. H.265 decodes through
  libavcodec when built with the `hevc` feature.
- **Ingest** is the per-frame shape: one engine item per run, keyed by the
  clip's key and the patch ordinal (the sampling depends on the clip's bytes
  alone). The run count is checked from the header before any decode
  (`FrameCountMismatch`), the token count and run length per patch as for
  images, and each run's kind by the span-aware scan (`RunKindMismatch`).
- **Refused, as by the other segmented families:** timing the tables cannot
  rebuild, a clip whose data ends before its sample table does (MAX counts the
  frames the stream really holds and plans the sample again with that total,
  and only fills a target still missing after that with a nearby frame), and a
  colour matrix swscale does not convert. The sampler's frame cap and the
  patch-token cap are the profile's, checked against the checkpoint's
  `max_frames` at boot; the cap is MAX's `max_batch_input_tokens` (8192 in the
  shipped recipes), compiled in because the router never sees the engine's
  flag, and the engine warns when its own flag differs.
  The decoded-memory budget that can lower MAX's frame cap
  (`MAX_SERVE_MAX_MEDIA_BYTES`) is not modelled.

## MiniMax-M3 image preprocessing parity

The MiniMax-M3 image preprocessor matches MAX bit for bit on checked-in
images, including resized images. JPEGs decode with libjpeg-turbo at
Pillow's settings (`vision-preprocess/src/jpeg.rs`), and resizing uses a
port of torch's antialiased bicubic (`src/minimax/resize.rs`). See
[image preprocessing parity](models/minimax-m3.md#image-preprocessing-parity)
for the reference fixtures and CPU and corrupt-JPEG limitations.

## Related docs

- [Multimodal serving](multimodal.md) — the wire contract, the engine pipeline
  and the vision cache.
- [Qwen3.5 video contract](qwen35-video-contract.md) — qwen3.5's one-item clip
  layout.
- [MiniMax-M3](models/minimax-m3.md) — the model reference and the image
  preprocessing goldens.
- [GLM-5.3-Flash](models/glm-5.3-flash.md) — the model reference.
