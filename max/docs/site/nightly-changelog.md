---
title: MAX nightly
---

This version is still a work in progress.

## Highlights

## Documentation

## Models

- DeepSeek-V4.1 now accepts every `reasoning_effort` name, mapped onto its
  three levels the way DeepSeek's API maps them: `minimal` to `low`, `medium`
  and `xhigh` to `high`, and `ultra` to `max`. Before, `medium` and `minimal`
  were refused. A value the model does not accept now gets a 400 that names
  `reasoning_effort` and lists the accepted values.

- GPT-OSS is now served by the ModuleV3 `gpt_oss_modulev3` architecture. It
  supports bfloat16 and float16; the MXFP4 (`float4_e2m1fnx2`) encoding of the
  `openai/gpt-oss-20b` and `openai/gpt-oss-120b` checkpoints is no longer
  served. Use the bfloat16 `unsloth/gpt-oss-20b-BF16` checkpoint instead.

- Removed the legacy implementations of `granite`, `olmo`, `phi3`, `qwen2`
  and the legacy Qwen3.5 MTP draft. The model families are unchanged:
  `granite`, `olmo`, `phi3` and `qwen2` keep serving through their ModuleV3
  implementations, and Qwen3.5 MTP spec decoding keeps serving through its
  ModuleV3 target and draft. No user action is needed.

- Removed the legacy implementations that have no replacement:
  `qwen_image_edit`, and the DeepSeek-V3 MTP and EAGLE3, DeepSeek-V4 DSpark,
  and Kimi K2.5/K2.6 EAGLE3 draft models. The supporting `Qwen/Qwen-Image-Edit*`
  pipelines and the DeepSeek-V3 MTP and EAGLE3, DeepSeek-V4 DSpark, and Kimi
  K2.5/K2.6 EAGLE3 recipes and draft pairings are removed with them; their
  recipe configs no longer exist. Where a target has a DFlash draft, use it
  instead.

- Removed the legacy implementations of `bert`, `hy_v3`, `internvl`, `lfm2`,
  `llama4`, `mistral`, `mistral3`, `mpnet`, `nemotron_h`, `olmo2`, `step3p5`,
  `umt5`, `wan`, `whisper`, and the DeepSeek-V3.2 NextN draft. `mpnet`,
  `nemotron_h`, and `olmo2` keep serving through their ModuleV3
  implementations. The others have no planned replacement, so their serving
  paths, recipes, and docs are removed with them.

- DeepSeek-V3 and Kimi-K2.5 speculative decoding now needs
  `data_parallel_degree=1`. Under data parallelism, the speculative drivers
  verify each replica's drafts on the replica's first device, and these targets
  don't support that. The DeepSeek-V3 `nvfp4_mtp_8x_b200.yaml` recipe and
  both Kimi-K2.5 `nvfp4_dflash_dp_8x_b200.yaml` recipes are removed. Use
  `nvfp4_mtp_tpep_8x_b200.yaml` and `nvfp4_dflash_tp_8x_b200.yaml`, which run
  the same drafts with tensor-parallel attention.

## Inference server

- Safetensors checkpoints are read into the page cache ahead of the copy pass
  that faults them in. On a cold checkpoint on a network volume that reads
  17-18x faster than the fault-driven pass, and the copy pass then reads RAM.

- Removed `MAX_SERVE_API_TYPES` (`Settings.api_types`, `APIType`) and the
  unimplemented KServe `/v2/*` stub routes. `max serve` now automatically mounts
  every API route supported by the served model — including `/v1/responses` for
  image, video, and audio generation models — without requiring an environment
  variable. Deployments that still set `MAX_SERVE_API_TYPES` will continue to
  start, and the variable is ignored; restrict exposed routes in ingress
  configuration if needed.

### Server metrics

## `max` CLI

- `max serve` removes the hidden `--cascade-remote-cpu-workers` and
  `--cascade-remote-gpu-workers` flags. Cascade runs every worker in the
  server process.

- Removed the `--draft-head-parallelism` and `--draft-probs-layout` flags.
  Under data parallelism, a block draft such as DSpark always drafts and
  verifies each replica's requests on that replica's first device.

- Removed the `--enable-spec-decode-mixed-batches` flag. With speculative
  decoding, `--enable-in-flight-batching` now keeps draft verification active
  on batches that mix prefill and decode requests. A speculative model that
  can't verify drafts on mixed batches now fails at startup with in-flight
  batching on, instead of falling back to batches that skip verification.

- Added the `--deterministic/--no-deterministic` model option, on by default.
  It runs the sparse attention indexer's top-k and the fused top-k/top-p token
  sampler on their deterministic kernels, so the same input and seed give the
  same tokens on every run. `--no-deterministic` lets those ops take faster
  kernels without that guarantee.

- `max benchmark` adds `--image-reuse-fraction` and
  `--image-reuse-pool-size`. A share of image-bearing sessions takes its
  images from a shared pool, sent with the same bytes every time, so a
  benchmark can match a production server's image cache hits and encoder
  load. Reuse is off by default.

- `max benchmark` no longer drops per-request latency outliers inside the
  steady-state window, so TTFT, TPOT, ITL and latency percentiles cover every
  request in that window and the tail percentiles include the slowest ones.
  The steady-state window itself is unchanged. The `num_outliers_rejected`
  result field is removed.

## Python API

## C API

- Safetensors loads read a checkpoint's tensors straight into device memory from
  a bounded set of bounce buffers, instead of mapping the file and copying each
  tensor after. On a 64 MiB checkpoint this reads 2.8x faster than the mapping
  path and allocates one device buffer instead of one per tensor.
  (`M_loadSafetensors` with an accelerator device.)

## Kernels and GPU programming

- Removed the trailing coordinate argument from custom `elementwise()`
  methods. These methods now accept only SIMD operands. Use `execute()` with
  `foreach` for custom kernels that need element coordinates.

- MAX now compiles kernels for NVIDIA GPUs with a Mojo compiler plugin,
  `libmojo-compiler-nvptx-plugin`, instead of code built into the compiler.
  The plugin ships in the `mojo-compiler` package, which every `max` install
  includes. The compiler loads it from the install's
  `lib/mojo-compiler-plugins/` directory.

## Tools

## Fixes

## Mojo language

For all the updates to the Mojo language, standard library, and tools,
see the [Mojo release notes](https://mojolang.org/releases/).
