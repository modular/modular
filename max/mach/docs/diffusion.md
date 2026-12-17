# Image generation (diffusion)

Mach serves FLUX.2-Klein text-to-image through the same engine loop that
serves tokens. A denoise step is one decode iteration, `num_steps` is the
`max_new_tokens` analogue, each streamed token is a completed step index
(the progress signal), and the request retires by the ordinary `Length`
countdown. Where the token spine's units do not map — KV pages — the types
go parallel instead: admission prices a diffusion request at zero pages
through a unified KV cache with zero leaves (see
[scheduling](scheduling.md#kv-less-admission-image-generation)), and a text
boot is byte-identical to before image-generation support.

## Serving model

- One replica serves one bundle: one model, one resolution, one device.
  The stage MEFs themselves carry dynamic image dimensions (they are
  byte-identical across resolutions); what pins a bundle to one resolution
  is its manifest geometry plus the bundled const tensors (rope id tables,
  shape carriers) generated for it, so requests must match the bundle's
  declared geometry exactly. `GetModelInfo` carries no geometry, only the
  three capability bools (`supports_grammar`, `supports_multimodal`,
  `supports_image_generation`); the service enforces width, height, the step
  bounds and the prompt capacity from a `DiffusionInfo` snapshot the binary
  takes from the manifest at boot (`engine-server/src/service.rs`), and the
  engine's admission wall re-checks the same bounds through the shared
  `DiffusionRequestBounds::check_request`, for embedders that skip the
  service.
- The client sends token ids (Mach does not own tokenization) over
  `GenerateImage`; the response streams `ImageProgress` per step and ends
  with raw row-major RGB8.
- v1 is batch-1, sequential FIFO, enforced at boot by two mechanisms.
  `DiffusionParams::validate` (`engine-core/src/diffusion.rs`) refuses a
  config with overlap, graph capture, speculative decoding, prefix caching, a
  vision MEF, a non-zero `device_memory_utilization`, or a batch size above
  1. `Engine::initialize` (`engine-driver`) then asserts that the scheduling
  policy attests no chunked prefill or in-flight batching,
  through the same `spec_compatibility_options` seam spec decode uses.

## Request lifecycle

Prefill = text encode + seeded latents init + denoise step 0. Each decode
row = one denoise step. The row that completes the last step chains the VAE
decode in the same `execute` call, lands the image in the
`DiffusionOutputStore`, and the service collects it via
`take_generated_image` when the stream's countdown completes.

The executor (`engine-rt/src/diffusion_executor.rs`) is a manifest-driven
stage interpreter. Stages partition by what they consume: a stage reading
`token_ids`/`attention_mask` runs at prefill; one reading
`timestep`/`dt`/`prev_output` runs every step, in manifest order, with
`prev_output` chaining the previous stage's output on-device; the rest form
the final tail. The last step-stage's output becomes the next step's
latents. Nothing round-trips the host between steps — flowing tensors stay
device-resident as held output handles — and the one D2H is the finished
image.

## Bundle format

A bundle is one directory, produced by `gen_mef_diffusion` (see
[export tooling](#export-tooling)):

| Entry                                                           | Content                                                                                         |
|-----------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| `bundle.json`                                                   | The manifest (`engine_core::diffusion::BundleManifest`)                                         |
| `<stage>.mef`                                                   | One compiled MEF per stage                                                                      |
| `<stage>.weights.safetensors`                                   | Per-stage weight registry (empty for weight-free stages; int8 W8A8 registries on Apple silicon) |
| `const/<input>.bin`                                             | Raw bytes for each `kind: const` stage input, by naming convention                              |
| `main_weights/empty.safetensors`                                | Boot shim for the runtime bridge's mandatory main model (below)                                 |
| `fixture/`, `fixture.json`                                      | `--tiny` bundles only: pinned latents + golden image for the byte gate                          |
| `reference_image.bin`, `reference_tokens.bin`, `reference.json` | `--reference` exports only: the reference image, its prompt tokens (raw i64), and their record  |

A tensor-program bundle has a different manifest and layout; see
[Tensor-program bundles](#tensor-program-bundles).

`bundle.json` binds every stage MEF by `mef_sha256` — the stage-list
extension of the `gen_mef --input-spec` sidecar convention — and the engine
refuses a bundle whose MEF bytes do not hash to the manifest
(`DiffusionParams::load`). Load also confines every artifact reference to
the bundle directory: a stage path or const input name with a root, drive,
or `..` component is refused before any file is opened, since the hash
binding alone would happily bind whatever host file a hostile manifest
named. Unknown manifest fields are rejected: a newer
tool's bundle fails parse on an older engine instead of being served
half-understood. `validate()` also pins the bundle to the devices it was
exported for: `devices.ordinals` (the full registration list, primary device
first) must equal the engine's resolved registration exactly — same
ordinals, same order — and `devices.api` is `cuda`, `hip` (AMD/ROCm), or
`metal`. Platform validation permits CUDA/HIP on Linux and Metal on macOS;
the CLI then asks MAX for each bound accelerator's actual API and requires an
exact match before loading the stage MEFs
because MEF device bindings are compile-fixed and a mismatch would fail deep
in the runtime. Re-export the bundle rather than remapping the flags.
`devices.ordinals` is non-empty with no repeats. Every stage also carries a
`placement`: `primary` runs it on `devices.ordinals[0]`, and `mesh` runs the
one multi-device MEF across every registered ordinal, so a `mesh` stage
requires two or more of them. There is no compat path: a bundle written
before the `devices`/`placement` spellings fails parse. Manifest dtype
strings are the tool's spellings
(`float32`, `bfloat16`, `int64`, `int32`, `uint32`, `uint8`); the executor
owns the mapping.

A `mesh` stage separates two things the runtime wants at different
granularities: its weights, and its collectives. The device set partitions
most weights across devices, but a graph that *replicates* a weight declares
one per device (`<name>._shard.<i>`, MAX's
`external_shard_names`). N copies of a 62 GB DiT per bundle is not
acceptable, so the bundle stores each replicated weight **once**, under its
base `<name>`, and the loader binds every `<name>._shard.<i>` to that single
host buffer — same pointer, no copy, one page set resident (the 2026-11-12
coordinator ruling). The stage's `external_weights` keeps the names the
graph looks up, recorded from the captured registry before the collapse, and
the loader aliases each per-rank name to its base entry. The exporter
collapses the group only after checking the
shards are byte-identical (`collapse_replicated_shards`); a group that is
not, i.e. a genuinely sharded tensor, is not supported yet and the export
fails. A mesh weight file still carrying only per-device names is a boot
error naming the missing base tensor.

Collectives are the opposite: a mesh MEF takes one signal buffer per device
as extra inputs after its tensor inputs (`input1..inputN`), so the AV
executor allocates them once at boot — one per ordinal, on its own device,
sized by the stage MEF's declared signal slot — and wires them into the
stage's persistent input map. The extent is the graph's, never a constant:
a bridge that cannot report the MEF's shapes fails the boot naming the stage
and the signal input, because the runtime's `Signals.NUM_BYTES` figure
(269,484,032 B) is smaller than what the H3 graphs declare (294,387,728 B).
Per-request data still lands on the primary device: only the collectives
span the mesh.

The schedule block carries mode flags and step bounds only; the sigma
schedule itself — linear sigmas with the FLUX.2 empirical-mu (or linear-mu)
exponential time shift — is precomputed host-side per request
(`engine-core/src/diffusion_schedule.rs`), golden-pinned bit-exact against
the exporting Python scheduler.
Both schema versions require `0 < min_steps <= default_steps <= max_steps`
and `max_steps <= MAX_DIFFUSION_STEPS` (1000). This also bounds v1 bundles;
FLUX.2 exports use at most 50 steps.

### Schema v2: audio-video bundles

`schema_version: 2` describes a MiniMax-H3 audio-video bundle. The engine
accepts versions 1 and 2. A v1 bundle parses, serializes, and serves exactly
as before. Each construct belongs to one version: a v2-only construct under
v1 fails with "`<field>` requires schema_version 2", and a v1-only one under
v2 fails with "`<field>` is not allowed under schema_version 2". The full
rule list is `DiffusionParams::validate` in `engine-core/src/diffusion.rs`.

- Placeholder stages: a stage with none of `mef`, `mef_sha256`, and
  `weights` declares a graph signature that has no export yet (the H3 text
  encoder and audio decoder). `load` skips it, and a stage that carries
  only some of the three fails as a partial artifact.
- `geometry.audio_video` replaces `geometry.latent_shape`. It carries the
  inclusive duration bounds (`min_duration_s`, `max_duration_s`;
  `AudioVideoGeometry::admits_duration`) and two latent streams, `video` and
  `audio`. Each stream declares its `dtype`, its `latent_shape` (seed and
  decoder layout), its `state_shape` (the row layout the step stages read
  and write), and `next_state`, the step output that becomes the stream's
  next state.
- `-1` marks a request-sized dim: the time axis of `latent_shape`, the row
  count of `state_shape`, and the matching stage input dims. Const inputs
  stay fully static.
- Per-stream kinds replace `latents`, `timestep`, and `dt`: `video_latents`
  and `audio_latents` (step or final stages), the step-only
  `video_img_rows` (the `DiT`'s image rows: keyframe condition rows, then
  the video state; the state's dtype and width), the per-step
  `video_timestep`/`audio_timestep`/`*_sigma_ratio`/`timestep_table`/
  `timestep_index`/`adaln_index`, the per-request `row_source`/`rope_*`/
  `cu_seqlens`/`max_seq_len`/`video_target_rows`/`audio_row_index`, the
  decoder window's `vae_rope_*`/`vae_tile_*`/`vae_row_*`/`vae_col_*`/
  `vae_wy`/`vae_wx`/`vae_prev_tail`/`vae_temporal_ramp` (final stages
  only), the text encoder's
  `mrope_position_ids`/`image_embeds`/`image_token_index`/
  `deepstack_embeds` (prefill stages only), the image encoder's
  `pixel_values`/`vision_pos_weights`/`vision_pos_indices`/
  `vision_rot_pos_ids`/`vision_max_grid_size`/`image_grid_thw`/
  `vision_cu_seqlens`/`vision_max_seqlen` (prefill stages only), and
  the keyframe encoder's `keyframe_image`/`keyframe_eps` (prefill stages only).
- A `prev_output` input names its producer with `source: {stage, output}`.
  The producer must be an earlier step stage. `image_embeds` and
  `deepstack_embeds` take a `source` too, naming the earlier image-encode
  prefill: that stage runs only for a request with images, and its outputs
  stay on the device as the text encoder's vision rows.
- `schedule.shift_streams` is required and names exactly `video` and
  `audio`. Each stream gets one shifted rectified-flow sigma grid, and one
  loop steps both. It excludes `use_empirical_mu` and `shift_terminal`.
  `engine-core/src/diffusion_schedule.rs` computes the per-stream sigmas,
  timesteps, and sigma ratios bit-exactly against the SGLang reference.
  Validation checks every admitted step count for exactly N+1 finite,
  strictly descending f32 sigmas starting in `[1 - f32::EPSILON, 1]` and
  ending at 0, without dropping duplicates.
- `host_plan` (required) carries the validated rotary, VAE window and tile
  constants. `token_drop` must be below `ceil(clip_frames / temporal_stride)`
  (5 latent tokens per H3 clip, distinct from its compiled decode window);
  `suffix_tokens` must match the exporter's four register tokens plus cls.
  `imgvid_cond_noise_aug` is checked before and after narrowing to f32.
  `geometry.max_prompt_tokens` is the single prompt cap for admission,
  engine configuration, and CLI reporting; the H3 golden uses 4096.
- `image_presentation` (optional) is how an image-conditioned prompt
  presents each image: image `k` is `labels[k - 1]`, then `block_start_id`,
  `pads_per_image` copies of `pad_id`, then `block_end_id`. The exporter
  reads the ids from the checkpoint tokenizer and writes the section only
  for bundles with both image stages; the H3 values are 151652, 151655,
  151653, two six-token labels and 1008 pads at 1344x768. Ids must be
  below `vocab_size`, no label may hold one of the three block ids, and a
  prompt with every image must leave room under `max_prompt_tokens`. A
  bundle without it refuses keyframes by name.
- `image_preprocess` (required with `image_presentation`, refused without
  it) is how the executor prepares each image for the vision stage.
  `profile` names the preprocessor (`minimax_h3` for H3), which fixes the
  pixel path: resize, rescale and normalize on, bicubic. The numbers come
  from the checkpoint's image processor config (`patch_size`, `merge_size`,
  `min_pixels`/`max_pixels` from `size.shortest_edge`/`longest_edge`,
  `image_mean`, `image_std`, `rescale_factor`) and vision config
  (`temporal_patch_size`, `num_position_embeddings`):

  ```json
  "image_preprocess": {
    "profile": "minimax_h3", "patch_size": 16, "merge_size": 2,
    "temporal_patch_size": 2, "min_pixels": 65536, "max_pixels": 16777216,
    "num_position_embeddings": 2304, "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5], "rescale_factor": 0.00392156862745098
  }
  ```

  The canvas must be a whole number of merged patches
  (`patch_size * merge_size`), and their count must be `pads_per_image`.
  The executor binds the preprocessor at load; an unknown profile or
  numbers it refuses fail the bundle by name.
- `output` names the final-stage outputs that form the result: `video`
  (`f32_unit_bcthw` frames, RGB in `[0, 1]`, at `fps`), `audio`
  (`f32_planar` samples at `sample_rate`, `samples_per_latent` per latent
  step), and `container` (`mp4`: H.264 yuv420p plus AAC). Every final stage
  feeds exactly one of them.

Stages run in the order prefill, then step, then final: exactly one text
prefill stage, at most one image-encode prefill stage listed before it, at
most one keyframe-encode prefill stage listed after the text encoder, at
least one step stage, and at least one final stage. A manifest that
declares the image stage sources every `image_embeds`/`deepstack_embeds`
input from it. Each stream has at least one step consumer whose shape
equals `state_shape`, and exactly one final consumer whose shape, after
leading 1s, matches `latent_shape` with `-1` for tile and window dims.

Stages bind stream outputs explicitly with `output_streams`, a map from
output names to `video` or `audio`. Each stream's `next_state` and its
`output.<stream>.source` must name an output bound to that stream, on a stage
that consumes it. For example, the H3 `denoise_predict` stage binds
`output0` to `video` and `output1` to `audio`; consuming both streams does
not establish which output belongs to either stream. `prev_output` inputs
still chain by output name without a stream tag: equal-width streams could
be silently swapped there. These manifest bindings do not verify compiled
MEF output shapes; execution must cross-check them when loading stages.

These rules fix the per-request stream shapes from the duration `d`;
manifest validation checks their static parts. The H3 executor also refuses
bundles at construction unless video runs at 24 fps and
`sample_rate / samples_per_latent` is exactly 40 audio latents per second.

- `frames = round_half_even(d * fps)`, rounded up to the next 17n+5 count.
  `latent_t` is `2` for up to 5 frames, else
  `5 * ((frames - 5) / 17) + 2` with integer division.
- `audio_t = round_half_even(frames / fps * (sample_rate /
  samples_per_latent))` over the aligned duration (40 latents per second
  for H3).
- `video.latent_shape = [24, latent_t, H/16, W/16]` with state
  `[latent_t * H/32 * W/32, 96]` (2x2 patches). `audio.latent_shape =
  [2, 32, audio_t]` with state `[2 * audio_t, 32]` (channel-major rows).
  For example, 4 s gives 107 frames, `latent_t` 32, and `audio_t` 178.
- Seeding draws one SplitMix64 stream: video elements first in
  `latent_shape` order, then audio, each patchified to the state layout on
  the host.

### Tensor-program bundles

A tensor-program bundle describes one fixed recipe as an exported program
over named MEF graphs instead of a stage list. Its one manifest is
`image_program.json` (`engine_core::image_program::ImageProgramManifest`)
or `video_program.json`
(`engine_core::tensor_program::VideoProgramManifest`). The manifest
declares every graph, weight registry, and constant, so the bundle carries
no `bundle.json`. `TensorProgram::verify_artifacts` refuses a directory
that carries more than one of the three manifests, because two manifests
would declare the same graphs twice and nothing would make them agree.

| Entry                                        | Content                                                               |
|----------------------------------------------|-----------------------------------------------------------------------|
| `image_program.json` or `video_program.json` | The manifest: recipe, request input bindings, and the program         |
| MEF files                                    | Compiled modules, bound by `mef_sha256`; models may share one by name |
| Weight registries                            | Safetensors files the models load, bound by `weights_sha256`          |
| Constant payloads                            | Raw bytes of each request-independent constant, bound by `sha256`     |

Each program model's key equals its `artifact.name`, and its `entrypoint`
names the graph inside the shared MEF. `TensorProgram::validate` runs
before any artifact is opened. It checks phase order (prefill, 1 to
`MAX_DIFFUSION_STEPS` denoise steps, tail), artifact path confinement,
bounded shapes, and that at least one call or view reads every request
input. `verify_artifacts` then hashes each file against its declared
digest. [Boot](#boot) detects a diffusion bundle by `bundle.json` only, so
`engine-cli` does not yet serve a tensor-program bundle.

### Seeded latents

Initial latents come from an engine-owned generator (SplitMix64 over
sum-of-12-uniforms normals, IEEE-exact operations only), specified
cross-language: the Rust engine and the export tool implement the same
algorithm and pin the same golden vectors, so `(seed, bundle)` reproduces
bit-identical latents everywhere. The guarantee is same seed + bundle +
device → same image through Mach; cross-stack seed parity with the Python
pipeline's own RNG is explicitly not claimed. Changing the generator
invalidates every exported fixture — treat it like a serialization format.

## Boot

The CLI keeps Mach's generic artifact flags — no per-family mode flag:
`--model <path>` accepts a bundle directory (or its `bundle.json` directly)
and detects the kind from the artifact itself, so
`engine-cli --model ~/bundles/klein-512` is a diffusion boot while a `.mef`
path boots token serving exactly as before. Detection is fail-loud: a
directory without `bundle.json` is refused by name, a malformed manifest is
refused by the hash-verified load, and token-serving flags (`--model-id`,
`--weights-path`, sampler/spec/vision/overlap/capture/prefix) are rejected
by name alongside a bundle — the manifest is self-contained. The device
flags are no exception, in the other direction: `devices.ordinals` names the
devices the MEFs were compiled for, so `--device`/`--devices` may only
confirm that list (a single-device bundle's one ordinal, or the mesh list in
export order) and a mismatch is a boot error. Omitting both serves on the
bundle's ordinals. Embedders boot
the same way the byte gate does:

1. `DiffusionParams::load(bundle_dir)` — parse + hash-verify the manifest.
2. `Config`: `diffusion: Some(params)`, `max_batch_size: 1`,
   `max_seq_len: max_prompt_tokens + max_steps + 1`,
   `device_memory_utilization: 0.0` (no KV pool), and the main-model shim:
   `model_path` = the bundle's weight-free `denoise_predict` MEF,
   `weights_path` = the bundle's `main_weights/`. The runtime bridge
   requires a main model at initialize; the diffusion executor dispatches
   stages through secondary handles only, so the main model is loaded but
   never run. Making bridge init stage-aware retires the shim.
3. `Engine::new(config, kv-less ModelParams, RuntimeBridge)`, which boots a
   cache with zero leaves (no pool is sized and no arena allocated), then
   `initialize(Some(DiffusionExecutor::new(params)?), Some(policy))` with a
   policy that disables chunked prefill and in-flight batching.
   `DiffusionExecutor::new` returns `Result<Self, String>`
   with an error for a bundle it cannot serve; the CLI
   builds the executor before any other setup and exits 1 on that error.

A host-JIT MEF needs the `compiler_rt`/`mgprt` pair on env
(`MODULAR_MOJO_MAX_COMPILERRT_PATH`, `MODULAR_MOJO_MAX_MGPRT_PATH`); see
[architecture](architecture.md) for `ensure_mojo_jit_lib_paths` resolution
order. In the Bazel dev layout they live at
`bazel-bin/Mojo/libKGENCompilerRTShared.so` and
`bazel-bin/GraphCompiler/libMGPRT.so`. The resolver
(`engine-rt/src/runtime_bridge.rs`) searches for those `.so` file names only,
so on macOS the `.dylib` paths have to be exported in the two env vars by
hand.

## Audio-video serving (schema v2)

`AvDiffusionExecutor` (`engine-rt/src/diffusion_av_executor.rs`) serves
schema v2 bundles; `DiffusionExecutor` stays v1-only and refuses v2 with an
error that names the v2 executor. `new_diffusion_executor` picks one by
`schema_version`.

- Roles come from the manifest: the stage phase is
  `StageManifest::v2_phase`, the decodes are the stages `output.video` and
  `output.audio` name, and each stream's next state is the step output its
  `next_state` names. Shapes are per request, so every dispatch wires every
  slot; host-declared inputs wire as borrowed host cells.
- Prefill runs the text encoder on the unpadded prompt (causal bias, 1-D
  MRoPE positions, empty vision rows), seeds both streams from one
  SplitMix64 draw (video rows first), builds both rectified-flow schedules
  from `shift_streams`, and runs step 0. With keyframe images it builds the
  image-encode stage's eight inputs, runs it first, and binds its on-device
  outputs to the text encoder's vision rows. Without images the image stage
  is not dispatched at all.
- The host plan lives in `engine-core`: `minimax_h3_rope.rs` (packed
  positions and the DiT rotary table), `minimax_h3_packing.rs` (request
  shapes, row layouts, `row_source`, `cu_seqlens`, the per-step timestep
  table) and `minimax_h3_video_vae.rs` (temporal windows and the `vae_decode`
  stitch inputs). The executor imports these shared planners directly.
  Model constants come from the manifest's `host_plan` block. The host does
  no model arithmetic.
- First/last-frame to video (fl2va): the request's keyframes travel in its
  job (`DiffusionJob::conditions`, frame 0 then -1), and its prompt arrives
  with the image blocks the engine built (see the admission rules below).
  The executor finds the blocks with the manifest's `image_presentation`
  ids and prepares the images with the preprocessor `image_preprocess`
  selects; it draws the two keyframe noises itself unless
  `AvHooks::keyframes` injects them. Prefill decodes the images
  before any stage dispatches; bytes that pass admission's header read but
  do not decode (a corrupt body, a 16-bit PNG) end the stream mid-request
  with `INVALID_ARGUMENT` (`StreamError::InvalidRequest`), since admission
  does not run a full decode. The keyframe condition rows follow the text
  in the packed sequence. The `video_img_rows` input gets `[cond;
  state]` rows (the state alone without keyframes), every `video_latents`
  input the state. Condition rows take the timestep
  `max(t_video, host_plan.imgvid_cond_noise_aug)` and never change.
- Audio tail: state rows to `[2, 32, T]` latents, one `audio_vae_decode`
  call, planar f32 PCM.
- Video tail: state rows to latents, padded to whole windows by repeating
  the last latent, then one `vae_decode` call per 7-latent window. Each call
  takes the cached stitch inputs (tile rows and columns, rotary tables,
  canvas gathers, blend weights) and the previous call's `tail` output on
  the device (zeros and a ramp of ones for the first window). It returns 17
  finished `[0, 1]` frames; the last call's `tail_frames` close the video,
  which is trimmed to the request's frame count. Each output is read with
  one D2H copy followed by a device synchronize, as MAX's own result staging
  does. The f32 to RGB8 conversion is the only per-pixel host step; it runs
  straight from the host copy, in bands across threads, and truncates as the
  SGLang reference does (`(x * 255).clamp(0, 255).to(uint8)`, NaN to 0), so
  frames compare pixel for pixel.
- The muxer is injected as an `AvEncoder`, so `engine-rt` does not link
  FFmpeg. The clip lands in the audio-video store as `GeneratedAudioVideo`:
  the mp4 bytes, the planar PCM, and the wall time of each phase.
- A request may set `skip_video`: it decodes the audio only and calls no
  encoder, so a bundle whose `vae_decode` is still a placeholder serves it.
  Any other placeholder stage is refused at boot.
- `Engine::submit` admits a `SubmitKind::AudioVideo` request through
  `DiffusionParams::check_av_request` (duration bounds, steps, prompt length,
  vocabulary), and `Engine::take_generated_audio_video` collects the clip.
  A non-AV replica refuses AV requests with `AudioVideoNotSupported`, mapped to
  `FAILED_PRECONDITION` and the `audio_video_generation_unavailable` metric.
- `engine-cli` serves it: a schema v2 bundle boots through
  `engine_rt::new_diffusion_executor` and answers `GenerateAudioVideo`, with
  `GetModelInfo.supports_audio_video_generation` set. That binary muxes in
  process, so it needs the `av-mux` cargo feature (system FFmpeg; off by
  default), and a v2 bundle refuses to boot without it. The service checks the
  request's width/height, duration, steps and prompt length (image blocks
  included, see below) against `AudioVideoRequestBounds` before it submits,
  streams one `ImageProgress` per denoise step, then one
  `GeneratedAudioVideo` with the mp4.
  Width and height must equal the bundle's compiled geometry. Duration is
  required (zero is rejected), uses the published protobuf `float` precision,
  and is checked again by the engine after ingress validation.
- Keyframes arrive on the wire as `GenerateAudioVideoRequest.conditions`.
  The service admits them with `engine_core::admit_keyframes` before it
  submits, and `Engine::submit` admits them again: kind
  `image`, role `keyframe`, `frame_index` set exactly `{0}`, `{-1}` or
  `{0, -1}` in any order, no duplicates, non-empty `data`, no `params`, and a
  `media_type` the keyframe decode reads (`image/jpeg`, `image/png`,
  `image/webp`) that matches the bytes' header, whose header dimensions
  read and stay within the decoder's pixel limit. At most one keyframe per
  `image_presentation` label. A broken rule is `INVALID_ARGUMENT` naming it
  (metric reason `invalid_condition`). No byte limit applies beyond the gRPC
  message cap.
- `token_ids` is the plain prompt. With keyframes, admission builds the
  prompt the text encoder reads from the manifest's `image_presentation`:
  for each keyframe in keyframe order (first, then last), its label
  (`labels[k - 1]` for image `k`; a lone last keyframe is image 1), then
  `block_start_id`, `pads_per_image` copies of `pad_id` and
  `block_end_id`; then the plain prompt. A plain prompt that already holds
  one of those three ids is `INVALID_ARGUMENT`, and so is an empty plain
  prompt, with or without keyframes. Without keyframes the prompt passes
  unchanged. `max_prompt_tokens` applies to the built prompt, before the
  request is queued; a keyframe request's `PromptTooLong` names the image
  block rows it includes.
- A replica accepts keyframes only when its executor reports an
  `image_presentation` (`AvDiffusionExecutor::keyframe_presentation`, read
  by the engine at `initialize`). That needs the bundle's vision and
  keyframe stages, a step stage that reads `video_img_rows`, the manifest's
  `image_presentation` and `image_preprocess`, and a canvas the vision tower
  takes without a resize at its `pads_per_image`. Otherwise a keyframe
  request is `FAILED_PRECONDITION` (metric reason `keyframes_unsupported`),
  naming a missing `image_presentation` when that is the gap. `engine-cli`
  serves keyframes when the bundle carries both sections; it needs no flag
  and reads no checkpoint file.

### End-to-end run

Schema v2 engines reject image and ordinary token submissions before queueing;
submit `SubmitKind::AudioVideo`. Keyframe requests need the bundle's image
sections.
Bundles whose minimum duration cannot fill one VAE decode window are refused at
startup. A runtime container-encoder failure terminates only that request with
`StreamError::ExecutionFailed`, releases its scheduler resources, and publishes
no clip; subsequent requests can still run.

`h3_av_e2e` (`engine-driver/src/bin/`) is a cargo-only binary behind the
`h3-e2e` feature, which enables `av-mux/ffmpeg` and so needs an LGPL FFmpeg
at `FFMPEG_DIR` (see [Building and running](build.md)). It has no Bazel
target. It boots the engine in process with the main-model shim above,
runs one request, and writes `out.mp4` and `out.wav`:

```text
cd max/mach
FFMPEG_DIR=<ffmpeg> cargo run --release -p engine-driver \
    --features h3-e2e --bin h3_av_e2e -- \
    --bundle <bundle> --prompt "A red fox runs through snow at dawn." \
    --tokenizer <checkpoint>/tokenizer.json \
    --duration-s 8 --steps 50 --seed 0 --out-dir <out> [--skip-video]
```

`--prompt` encodes the raw text with the checkpoint's `tokenizer.json` (no chat
template, no special tokens, as the H3 pipeline does). The prompt is never
truncated: a prompt longer than `geometry.max_prompt_tokens` is rejected with
`PromptTooLong`. This is the single admitted prompt cap (4096 for H3), rather
than the text encoder's 262144-position architectural limit. The cap bounds
device memory: every prompt token joins the DiT sequence, whose largest buffer
is about 168 KB per row, and the text encoder's `[S, S]` f32 attention bias adds
4 * S^2 bytes (4 GiB at 32768 tokens). The default keeps a 15 s request under
90% of the default 160.75 GiB memory budget on one B200. A deployment with a
larger budget or shorter clips can export a larger cap from this table (real
checkpoint, 1344x768, 15 s, 2 steps, default 90% budget):

| Prompt tokens | Reported peak (`freeList`) | Live peak (allocs - frees) | Largest buffer |
|---------------|----------------------------|----------------------------|----------------|
| 537           |                            | 141.37 GiB (50 steps)      | 17.20 GiB      |
| 4096          | 146.25 GiB                 | 143.42 GiB                 | 17.76 GiB      |
| 8192          | 149.25 GiB                 | 145.89 GiB                 | 18.41 GiB      |
| 16384         | 155.00 GiB                 | 151.21 GiB                 | 19.69 GiB      |
| 32768         | out of memory              | 154.10 GiB at the failure  | 22.26 GiB      |

`--prompt-tokens <file>` reads little-endian i64 ids instead. The binary
prints the plan (frames, `latent_t`, audio samples) and the wall time of
each phase. `RUST_LOG=debug` logs every external call's input and output.
An 8 s request gives 192 frames (exactly 8 s at 24 fps) and 256000 audio
samples per channel.

Opt-in environment variables compare a run against an SGLang reference
capture. They cost nothing when unset.

- `H3_E2E_INIT_STATE=<file|dir>` replaces the seeded initial state, which
  does not reproduce torch's `randn`, with the `video_rows` and `audio_rows`
  f32 tensors of a safetensors file. A directory means its
  `inputs_initial_latent.safetensors`. A size that does not match the request
  plan stops the run.
- `H3_E2E_INIT_ENCODER=<file|dir>` replaces the text encoder's output with
  the `hidden_states_tap` tensor of a safetensors file (a directory means its
  `encoder.safetensors`). A shape or dtype that does not match the request
  stops the run.
- `H3_E2E_KEYFRAMES=<dir>` makes the request fl2va at the keyframe
  `frame_index` values of the capture's `inputs_request.json` (0 first, -1
  last): the request carries one keyframe condition per value, in that
  order, with the images of `H3_E2E_KEYFRAME_IMAGES`. Pass the plain prompt
  (`--prompt`, or its ids with `--prompt-tokens`): the engine builds the
  image blocks from the bundle's `image_presentation`, as for a served
  request, and each block's prompt rows take the visual tag, as in the
  reference. The condition rows come from the bundle's keyframe encoder,
  fed by `H3_E2E_KEYFRAME_IMAGES`, not from the capture.
- `H3_E2E_KEYFRAME_IMAGES=<png0>,<png1>` are the keyframe images, one per
  `frame_index` value and in the same order. Mach runs the bundle's vision
  stage over them before the text encoder, instead of injecting the encoder
  output, and then hands the same canvases to the keyframe encoder. It needs
  `H3_E2E_KEYFRAMES` for the `frame_index` values; the preprocessing comes
  from the bundle's `image_preprocess`, as for a served request.
- `H3_E2E_KEYFRAME_NOISE=<file|dir>` replaces the two `torch.randn` draws the
  reference makes around the encoder, so that a capture replays bit for bit:
  the posterior noise every keyframe of a request shares (seed 42 in the
  reference) and the condition-noise frame the host blends the clean rows
  with (drawn from the request seed). Both are f32 `[channels, h, w]`, and a
  directory means its `keyframe_noise.safetensors`. Mach draws with its own
  generator, not torch's, so parity runs need this file.
- `H3_E2E_DUMP_DIR=<dir>` writes the encoder output
  (`encoder.safetensors`: `hidden_states_tap`), the initial and final state
  rows (`denoise_loop.safetensors`), the state rows entering steps 1, 2 and 49
  (`denoise_stepNN.safetensors`: `in.video_rows`, `in.audio_rows`), with
  keyframes the blended condition rows (`keyframe_cond_rows` as uploaded,
  and `in.`/`final_keyframe_cond_rows` as read back from the device), and the
  audio decode's `input_normalized` and `output`
  (`audio_vae_decode.safetensors`; the reference's `input` is the
  denormalized latent, which the graph computes internally). The
  reference stores a step's input state packed in `in.x` and `in.audio_x`;
  gather it by its `img_row_ids` and `audio_row_ids` before diffing.

Separately, `H3_E2E_FRAMES_RAW=<file>`, checks host-side changes for
byte-identical frames: it writes the RGB8 HWC frames the muxer received,
concatenated, and prints their sha256. It copies the frames inside the
`encode` phase (the `video_tail` phase is untouched) and writes the file after
the request.

## Export tooling

`gen_mef_diffusion` stages the same component classes `Flux2KleinExecutor`
serves — the Qwen3 text encoder, `DenoiseCompute`, `DenoisePredict` (the
compiled Euler step), `VaeDecoder` — at native encodings on the target
device, captures each compiled graph at the `session.load` chokepoint, and
writes the bundle:

```text
./bazelw run //max/mach/tools:gen_mef_diffusion -- \
    --output-dir ~/bundles/klein-512 --width 512 --height 512 --reference
```

`gen_mef` exports token-serving graphs only. It refuses a Diffusers pipeline
checkpoint (one with a top-level `model_index.json`) and names this tool. The
CI serving bring-up (`utils/benchmarking/mach/serving_launch.py`) exports a
bundle for text-to-image cells that set `mach_args.diffusion_image_size`.
The bf16 Klein 4B and 9B cells serve their original 1024×1024, four-step
workload through the orchestrator's opt-in `/v1/responses` image route. CI
builds that frontend from the measured commit and checks readiness with a
real generated PNG. Other pixel cells still fail before the engine build:
FLUX.2 dev and Wan need exporters, and image-to-image needs an input-image
contract and executor support.

- `--model` (default `black-forest-labs/FLUX.2-klein-4B`): HuggingFace model
  id or local path.
- `--device-id` (default `0`): accelerator ordinal. The manifest records it
  and the engine refuses to serve the bundle from any other ordinal.
- `--width` / `--height` (default `512`): the output geometry the bundle is
  pinned to.
- `--max-prompt-tokens` (default `512`): padded prompt length the text
  encoder compiles at; longer prompts are rejected at admission.
- `--encoding {native,bf16,int8}`: `native` is bf16 on CUDA and int8 W8A8
  on Apple silicon (klein's default there — the registry is quantized at
  load, so no checkpoint carries int8 tensors); `bf16`/`int8` force the
  Apple toggle. The manifest records the encoding measured from the
  exported registry, not the flag.
- `--seed` (default `42`): seed for `--tiny` fixtures and `--reference`
  images.
- `--reference-prompt` (default `a red bicycle leaning on a white wall`):
  the prompt `--reference` renders.
- `--reference`: runs the denoising loop in-process from the engine's
  seeded latents and writes `reference_image.bin` — the byte-identity
  reference for the runbook below.
- `--tiny`: emits the KB-scale fixture bundle (stub graphs with the
  production stage topology, one weighted stage, pinned latents, golden
  image) the byte gate consumes. `--tiny-device cpu` compiles no
  accelerator graph, but the bazel target carries the same GPU-host gate
  as `gen_mef`; on a CPU-only host, the per-PR test target exports the
  tiny bundle instead. `--tiny` reads none of the model-export flags and
  rejects a non-default `--reference`, `--encoding`, `--model`, `--width`,
  `--height` or `--max-prompt-tokens` rather than silently ignoring it.

### Bundle schema v2 and model dispatch

`bundle.json` has two schema versions. v1 is the FLUX.2 text-to-image
bundle above. v2 describes an audio-video bundle (MiniMax H3): two named
latent streams (`geometry.audio_video`), per-stream `shift_streams`, an
`output` contract (video and audio sources, `mp4` container), `prev_output`
inputs that name their source stage output, and placeholder stages. A
placeholder declares a stage signature with no `mef`, `mef_sha256` or
`weights`; the manifest validates, but the executor does not serve it.

The Python side is split by family, one binary per model, with no lazy
imports:

- `diffusion_manifest.py` (stdlib only): the manifest writer, both schema
  versions, the H3 stage table and `validate_bundle_dir`, which mirrors the
  engine's validation rules (`V2.n` tags are local diagnostic groups).
- `diffusion_capture.py` (stdlib only): `StageCapture`, which exports each
  stage graph by wrapping `InferenceSession.compile_reusing_mefs` and
  `init_all`. Both `session.load(graph)` (graph API) and `Module.compile`
  (ModuleV3) reach those two methods, so a stage may be written either way.
  The exporter drives each component through its own entry point while the
  capture is installed, and the capture records each graph's input and
  output types.
- `diffusion_bundle.py`: the shared export helpers (weights and const
  writers), `check_av_export` and the tiny fixtures.
- `gen_mef_diffusion.py`: the FLUX.2 binary, unchanged in behavior.
- `gen_mef_diffusion_h3.py`: the MiniMax-H3 binary. `--sp-degree N` exports
  `denoise_compute` as a sequence-parallel `mesh` stage over N devices;
  every other stage is placed on the primary device. `--device-ids` names
  the N registration ordinals (default `0..N-1`, ascending, primary first).
  `--only-stage <stage> --base-bundle <dir>` re-compiles one stage over a
  complete base bundle instead of writing a whole one: only that stage's MEF
  and `bundle.json` are written, and every other file is symlinked from the
  base (the weights file too, when its layout is unchanged). The overlay
  keeps the base's primary ordinal and, for a retained `mesh` stage, its
  device list; it needs `--checkpoint`, not `--random-weights`.
  `--random-weights SEED` instead exports a whole bundle from generated
  fixture weights, for CI. Its `image_presentation` comes from the
  fixture's tokenizer, which has no merges, so its labels are byte tokens
  rather than the real six-token labels, and its `image_preprocess` from
  the fixture's processor config, the checkpoint's own. Weight capture is
  placement-independent: a replicated weight always lands in the bundle
  once, under its base name, whichever device list the manifest declares.

  ```bash
  # SP-4 over a complete single-device base bundle, from the real checkpoint
  gen_mef_diffusion_h3 --checkpoint <ckpt> --base-bundle <base> \
      --only-stage denoise_compute --sp-degree 4 --device-ids 0,1,2,3 \
      --output-dir <sp4-bundle>
  # Whole SP-2 bundle from generated weights (seed 0, no checkpoint)
  gen_mef_diffusion_h3 --random-weights 0 --sp-degree 2 \
      --output-dir <sp2-bundle>
  ```

H3 exports use `geometry.max_prompt_tokens` as the sole prompt cap (4096,
limited by the encoder's position capacity) and bind next-state and final
outputs with `output_streams`, including on placeholder stages. The disk
validator checks realised float32 schedules for every admitted step count
(up to 1000), stream output identity, VAE window constants, and
conditioning-weight bounds before and after float32 narrowing.

An audio-video export validates itself twice: `validate_bundle_dir` checks
the bundle on disk, and `check_graph_signatures` checks every compiled
stage's manifest inputs (count, dtype, rank, static dims, host placement)
and output count against the graph its MEF came from. An output that a
`prev_output` input chains, or that a stream takes as its next state, must
also match that consumer's dtype and shape. The bundle carries no graph
types, so only the exporter can run the second check.

`export_tiny_av_bundle` writes a KB-scale v2 bundle with all seven H3 stages
(`h3_vision_encoder`, `h3_text_encoder`, `h3_keyframe_vae_encoder`,
`denoise_compute`, `denoise_predict`, `vae_decode`, `audio_vae_decode`) as
ModuleV3 stub modules on a 64x64 canvas, compiled
inside one `StageCapture`, the path the real exporter uses. The decode
stubs emit the output contract the executor reads (near mid-gray `[0, 1]`
frames at the decoded size, planar PCM), so the bundle serves a whole
clip; it has no golden fixture. The real H3 exporter is a separate binary
that compiles the `max_private/minimax_h3` components:

```bash
./bazelw run //max/mach/tools:gen_mef_diffusion_h3 -- \
  --checkpoint <MiniMax-H3 snapshot> --output-dir ~/bundles/h3-fl2va
```

`--stages` selects components to compile; omitted stages are declared as
explicit placeholders before capture starts. The encoder component requires
both its text and vision graphs to be captured. If a selected component
misses a required graph, export fails and names the missing stage.

## Verification

Three rungs, from every-PR to release:

1. Every PR (CPU): unit tests pin the schedule and latents generator to
   Python-generated golden vectors bit-exactly; the schema v2 tests validate
   the MiniMax-H3 manifest golden that the exporter's tests pin verbatim;
   the executor runs against
   the shared `FakeBridge` (stage loading, wiring order, scalar refreshes,
   chaining, seat reclaim); `test_gen_mef_diffusion` exports a full tiny
   bundle on the CPU device and validates the format end to end, including
   that the validator can fail (a corrupted MEF must be reported).
2. Byte gate (env-gated, needs an accelerator): the real engine over the
   tiny fixture, byte-compared to the golden image, with a built-in
   polarity control — a second request under a different seed must not
   reproduce the golden bytes, so a dead latents path cannot green the
   gate. The fixture's stages are elementwise, so the gate is byte-exact
   even on Apple Metal (verified on M5, 48/48 bytes), dodging the kernel
   nondeterminism that rules out full-model byte gates there (see below).

   ```text
   ./bazelw run //max/mach/tools:gen_mef_diffusion -- \
       --output-dir /tmp/mach-tiny-bundle --tiny
   MACH_DIFFUSION_FIXTURE=/tmp/mach-tiny-bundle \
       cargo test -p engine-driver --test diffusion_byte_gate
   ```

   The fixture contract (tokens `[1001..=1005]`, seed 42, 4 steps,
   guidance 3.5) is pinned identically in the exporter, its CPU test, and
   the gate, so drift fails a gate rather than skewing one.
3. Full-model reference gate (env-gated,
   `MACH_DIFFUSION_REFERENCE_BUNDLE`): serves a real `--reference` bundle
   and compares the generated image against `reference_image.bin` under
   the same tokens (`reference_tokens.bin`) and seed. On CUDA the expected
   result is byte-for-byte equality (786,432/786,432 bytes at 512x512,
   full model depth, bf16). On Apple Metal byte identity is unattainable
   (below), so the gate passes when the cross-side mean absolute
   difference sits inside a device-noise envelope, `mean_abs <= 12.0` in
   `engine-driver/tests/diffusion_byte_gate.rs`. For scale, the same-side
   distance measured for `black-forest-labs/FLUX.2-klein-4B` at 512x512
   and 4 steps is ~2/255 at bf16 and ~5/255 at int8 W8A8, while a wrong
   image sits an order of magnitude out, so the bound separates chassis
   bugs from device noise with margin on both sides.

### Apple silicon: statistical verification, not byte gates

Full-model byte identity is unattainable on Metal because the device is
run-to-run nondeterministic for the FLUX.2 transformer's kernel surface:
the same compiled artifacts, inputs, and process produce images that
differ run-to-run (measured on M5: ~31 dB self-PSNR at bf16, ~23 dB at
int8 W8A8, 38-65% of bytes differing at 512x512, 4 steps). The text
encoder is bit-deterministic; the nondeterminism enters in the denoise
loop and is not attributable to the int8 op (bf16 shows it too). Any
future FLUX-on-Metal CI must therefore gate statistically:

1. Establish the same-side envelope first: run the reference twice and
   Mach twice on the same artifacts; record bytes-differing %, mean
   absolute difference, and PSNR for both same-side pairs.
2. Gate cross-side inside the envelope: Mach-vs-reference must sit within
   the same-side statistics. A chassis that adds drift shows up as
   cross-side distances outside the same-side floor.

This method is design-only here — upstream has no Metal runners — but it
is the measured reason golden-image tests must never be wired for Metal
full-model bundles.

## Known limitations

Before a second audio-video model is added, its execution contract must be
model-agnostic: model math and layout preprocessing belong in exported or
model-owned stages. Reusable artifact-driven tensor/state bindings and
iterative dispatch must replace the H3-specific executor pattern; another
model-named helper set in `engine-rt` is not an acceptable extension.

- Schema v2 (audio-video) serving is batch-1. Keyframe requests need the
  vision and keyframe stages and the manifest's `image_presentation` and
  `image_preprocess`.
- One resolution and one model per replica; multi-resolution needs one
  bundle each.
- Batch-1: cross-request image batching waits on per-row timestep-vector
  MEFs.
- The main-model boot shim (above) exists because bridge init requires a
  main model; a bundle with no weight-free stage cannot use the recipe.
- The final image D2H is guarded by a read-until-two-reads-agree loop
  (`read_stable` in `engine-rt/src/diffusion_executor.rs`): on CUDA,
  `copy_tensor_to_host` can return before every producer of a dispatch
  output lands (reproduced as a stale first cache line; device events do
  not order it). The guard re-copies with a 2 ms gap until two consecutive
  reads agree, and panics after 500 retries rather than serve an image it
  cannot show is complete. It retires when the runtime orders the copy
  behind the producing dispatch.
- Text-to-image only: no img2img conditioning, no denoising caches
  (FBCache/TaylorSeer) — both are export-flag follow-ups that change the
  stage graph.

## Related docs

- [Serving a model](serving.md) — the flags and artifact path a bundle boots
  through.
- [Architecture](architecture.md) — executor ownership and the KV-less
  admission invariant.
- [Scheduling](scheduling.md) — KV-less admission for image requests.
- [Building and running](build.md) — the `av-mux` feature and the FFmpeg prefix
  a v2 bundle needs.
