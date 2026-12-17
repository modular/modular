# CPU preprocessing graphs

Read this page when you touch the artifact's `vision_preprocess` role: how a
planned encoder's images and clips are decoded and preprocessed on the CPU
media pool, what the graph returns for the encoder, and what it costs per
image.

## Preprocessing graphs on the CPU

An artifact's `vision_preprocess` role (see the
[design](design/vision-preprocess-role.md)) preprocesses a planned encoder's
images on the media pool, through
`engine_rt::vision_preprocess_graph::GraphImagePreprocessor`, and its
`vision_preprocess_video` role its video, through `GraphVideoPreprocessor`.

- The host checks the byte and pixel caps, lays the image out from its header
  as the router does, and decodes it to RGBA8
  (`vision_preprocess::prepare_graph_image`). The alpha survives only when
  Pillow would open the file as `RGBA`, so a palette, `tRNS` or 8-bit
  gray-alpha PNG arrives opaque, as `convert("RGB")` leaves it. A 16-bit PNG
  decodes as Pillow 12 opens it: gray samples clip to 255, color samples keep
  their high byte, and gray-alpha opens as `RGBA`.
- The graph takes the pixels and the resized `[height, width]`, or
  `[height, width, rows, cols]` for LFM2-VL's tiled layout (see
  [multimodal serving](multimodal.md)), and returns the encoder's inputs for
  the item. At boot,
  `VisionPlan::preprocess_fields` names the encoder input each output fills,
  so the outputs become `EmbeddingSource::Inputs` without per-model code.
- Each `CpuGraphRunner` owns a CPU-only runtime context and one loaded model,
  and runs on one thread at a time. A worker checks a runner out per image
  and loads another when every one is busy, up to 16 per graph (the media
  pool's largest size); past that it waits for one. A gemma4 clip's frames
  share the image path's runners. Boot loads the first runner and checks the
  graph's output tree against the outputs its MEF declares, so a graph that
  does not load or does not match fails startup.
- Every failure is an `Err`, never an exit, so a bad item fails its request.
  Each run's outputs are checked against the encoder's inputs. A graph that
  fails to load or run, or returns what the encoder does not take, fails the
  request as `INTERNAL` (`media_preprocess_failed`), and the MEF path and
  MAX's error go to the log only.
- Every MAX CPU context in the process shares one kernel thread pool, with a
  thread per logical CPU (192 on a two-socket Xeon 8559C). MAX creates it
  before any runtime context reads `runtime.num_threads`, so setting that
  aborts boot on mismatched pool options rather than resizing the pool.
- A clip runs a graph once per encoder attention segment, fed as the
  segment's frames leave the decoder (`vision_preprocess::GraphClip`): a
  gemma4 frame through `vision_preprocess`, a Qwen3.5 temporal patch or up
  to four MiniMax-M3 temporal groups through `vision_preprocess_video`. The
  host lays the clip out as MAX's processor does, decodes frames to RGBA8 with
  `PyAV`'s YUV-to-RGB conversion, and pads the last temporal group with the
  last frame. A Qwen3.5 clip stays one engine item, its patches packed with
  `VisionPlan::pack`. The clip holds one segment's frames at a time, so a
  768-frame 4K clip's decoded frames peak at about 0.5 GB, against 18.6 GB
  for the whole clip decoded at once. That figure
  leaves out the graph's outputs: a Qwen3.5 clip keeps every segment's
  outputs until it packs them, and briefly holds them twice while it does.
- `engine-rt`'s `vision_preprocess_graph_test` runs each family's graph on
  the preprocessing goldens, and `vision_preprocess_graph_m3_test` checks
  MiniMax-M3's against its goldens to the bit. Gemma 4's and Qwen3.5's graphs
  resize as Pillow's uint8 `BICUBIC` does (MAX's uint8 `resize_bicubic`), as
  MAX's processors do. Their clip tests check each segment's layout and that
  its outputs name the encoder's inputs. Its tests set the JIT environment,
  which needs no other thread running, so run them under `cargo nextest` (as
  CI does) or with `--test-threads=1`.

Media-pool cost per image, PNG decode included, on an 8-core (16-thread)
Xeon Platinum 8488C, at `ea101684797` (release build; one caller, then eight
concurrent workers as the media pool runs by default; the median of three
runs of `engine-rt`'s `vision_preprocess_bench`, see
[micro-benchmarks](micro-benchmarks.md)). Every worker shares one
preprocessor, as the media pool's do, so the graph's workers check runners
out of its pool; by the end of each run it had loaded one per worker. The
Rust columns timed the per-family Rust preprocessors Mach had then, since
deleted; the benchmark now times only the graphs. The graph columns vary by a
few percent from run to run; the Rust throughput varied by up to 40%, most
for gemma4 at 1024x768 (525 to 869 images/s).

| Image     | Family     | Graph ms | Rust ms | Graph img/s at 8 | Rust img/s at 8 |
|-----------|------------|---------:|--------:|-----------------:|----------------:|
| 1024x768  | gemma4     |     12.3 |     8.9 |              216 |             609 |
| 1024x768  | qwen3_5    |      9.6 |    22.0 |              238 |             301 |
| 1024x768  | minimax-m3 |     11.9 |    15.5 |              173 |             503 |
| 3000x2000 | gemma4     |     59.8 |    43.0 |               48 |             161 |
| 3000x2000 | qwen3_5    |    147.1 |   183.7 |               23 |              36 |
| 3000x2000 | minimax-m3 |     74.1 |    89.0 |               33 |              77 |

The gemma4 and qwen3_5 figures predate their Pillow-exact resize, which cost
more on both paths: on one Apple M-series core, resizing 3000x2000 to 960x624
took 22 ms in the graph's uint8 kernel against 12 ms in its float32 one, and
25 ms in the Rust port against 9 ms in `fast_image_resize`.

The graph trailed the Rust path under load because it does more work per
image, not because its runs block one another:

- On one core (`taskset -c 0`) a 3000x2000 image took 188 ms through the
  gemma4 graph against 45 ms in Rust, 230 ms against 94 ms for minimax-m3,
  and 328 ms against 194 ms for qwen3_5. All three graphs resize the uint8
  pixels and convert to float32 only at output resolution, but gemma4 and
  minimax-m3 composite the alpha in float32 at full resolution first.
  qwen3_5, which drops the alpha, holds no full-resolution float32 at all and
  is still the slowest. Moving the resize from float32 to uint8 changed no
  figure here by more than 4%, so the cost is not the cast: it is in the
  resize and, for gemma4 and minimax-m3, the composite.
- A lone caller hides that cost by spreading each op over the process's one
  MAX kernel pool, which is why its latency was close to the Rust path's.
  Eight concurrent runs share that pool, so throughput follows the host's
  core count.
- 16 workers (the most `MACH_ENGINE_MEDIA_THREADS` allows) raise 3000x2000
  throughput only to 55 (gemma4), 26 (qwen3_5) and 36 (minimax-m3) images/s
  on this host, against 225, 48 and 100 for the Rust path. A gemma4 or
  minimax-m3 run holds a full-resolution float32 composite, so in-flight
  memory grows with the workers too. Reaching the Rust path's throughput
  takes a cheaper graph.

## Related docs

- [Multimodal serving](multimodal.md) — the wire contract, the engine pipeline
  and the vision cache.
- [Vision preprocess role](design/vision-preprocess-role.md) — the design record
  for the role.
- [MiniMax-M3](models/minimax-m3.md) — the image preprocessing goldens.
- [Micro-benchmarks](micro-benchmarks.md) — the benchmark the graph timings come
  from.
