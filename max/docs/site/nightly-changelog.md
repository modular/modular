---
title: MAX nightly
---

This version is still a work in progress.

## Highlights

## Documentation

## Models

- Removed the legacy `MiniMaxM2ForCausalLM` architecture. MiniMax-M2
  checkpoints are no longer served by MAX.

- Removed the legacy `DeepseekV2ForCausalLM` architecture. DeepSeek-V2 keeps
  serving through its `deepseekV2_modulev3` implementation, which runs on one
  GPU. The legacy architecture could serve on several GPUs, so a custom
  multi-GPU DeepSeek-V2 deployment now fails config validation and must move
  to a different implementation. No bundled recipe used more than one GPU.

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
  `qwen_image`, `qwen_image_edit`, and the DeepSeek-V3 MTP and EAGLE3,
  DeepSeek-V4 DSpark, and Kimi K2.5/K2.6 EAGLE3 draft models. The supporting
  `Qwen/Qwen-Image*` pipelines and the DeepSeek-V3 MTP and EAGLE3,
  DeepSeek-V4 DSpark, and Kimi K2.5/K2.6 EAGLE3 recipes and draft pairings are
  removed with them; their recipe configs no longer exist. Where a target has
  a DFlash draft, use it instead.

- Removed the legacy implementations of `bert`, `hy_v3`, `internvl`, `lfm2`,
  `llama4`, `mistral`, `mistral3`, `mpnet`, `nemotron_h`, `olmo2`,
  `qwen2_5vl`, `step3p5`, `umt5`, `wan`, `whisper`, and the DeepSeek-V3.2
  NextN draft. `mpnet`, `nemotron_h`, and `olmo2` keep serving through their
  ModuleV3 implementations. The others have no planned replacement, so their
  serving paths, recipes, and docs are removed with them.

- DeepSeek-V3 and Kimi-K2.5 speculative decoding now needs
  `data_parallel_degree=1`. Under data parallelism, the speculative drivers
  verify each replica's drafts on the replica's first device, and these targets
  don't support that. The DeepSeek-V3 `nvfp4_mtp_8x_b200.yaml` recipe and
  both Kimi-K2.5 `nvfp4_dflash_dp_8x_b200.yaml` recipes are removed. Use
  `nvfp4_mtp_tpep_8x_b200.yaml` and `nvfp4_dflash_tp_8x_b200.yaml`, which run
  the same drafts with tensor-parallel attention.

- Mamba models now refuse `enable_echo` at load. The prefill graph returns
  the last token's logits only, so a server that echoed a prompt's log
  probabilities would report wrong values; the model now fails instead of
  serving them.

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

- **Breaking change.** `max serve --model <artifact>.m` refuses an artifact
  exported by an earlier version, so re-export it with this version. A
  ModuleV3 decoder now returns one `logits` tensor, in place of
  `next_token_logits` and `logit_offsets`. A decoder built on the graph API
  still returns both, and `max serve` serves it.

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

- `max benchmark` now fails when it can't flush the prefix cache of a
  `modular`, `modular-chat` or `mach` server because the reset endpoint isn't
  exposed. Before, it warned and measured a warm cache. Start the orchestrator
  with `--enable-prefix-cache-reset-endpoint`, or pass
  `--no-flush-prefix-cache`.

## Python API

- `PipelineModel` takes `logit_row_kind` and `taps` in place of
  `return_logits` and `return_hidden_states`, and a custom architecture's
  `finalize()` reads the same pair from its `ModelOutputConfig`.
  `ModelOutputs` no longer carries `logit_offsets`, and its `hidden_states`
  is a `Sequence[Buffer]`, one per declared tap.
  `BatchProcessorInputs` no longer carries `logit_offsets`: the batch
  processor hands a custom logits processor the step's rows and contexts
  alone. `FusedSamplingProcessor.allocate_identity_logit_offsets` and
  `FusedSamplingProcessor.logits_for_sampling` are removed; the sampler
  reads one selected row per request.

- `max.nn.outputs` holds `LogitRows`, the rows of a batch's hidden states a
  head projects, and `TapSpec`, the layers, rows and norm of one
  hidden-state tap. `ReturnLogits` and `ReturnHiddenStates` moved to
  `max.nn.legacy.outputs`; custom model code that imports them from
  `max.nn.outputs` must update its import.

- Models hand the sampler logits in the dtype of their LM head, so a bfloat16
  checkpoint returns bfloat16 logits instead of float32. A head that runs
  float32 math after its matmul, such as a softcap or a logits scale, still
  returns float32. The samplers compute in float32 for every logits dtype.
  A custom logits processor can now receive bfloat16 logits.
  `token_sampler()`, `TopKSampler` and `TokenSampler` take a `logits_dtype`
  argument, and `SamplingConfig` no longer has `in_dtype` and `out_dtype`.

## C API

- Safetensors loads read a checkpoint's tensors straight into device memory from
  a bounded set of bounce buffers, instead of mapping the file and copying each
  tensor after. On a 64 MiB checkpoint this reads 2.8x faster than the mapping
  path and allocates one device buffer instead of one per tensor.
  (`M_loadSafetensors` with an accelerator device.)

## Kernels and GPU programming

- **Breaking change.** Removed `DeviceContext.ContextExecutionConfigType`.
  Launch with the configuration you need, such as `GridBlockLaunchConfig` or
  `ClusterLaunchConfig`. A setting the target does not support fails to
  compile.

- Removed the trailing coordinate argument from custom `elementwise()`
  methods. These methods now accept only SIMD operands. Use `execute()` with
  `foreach` for custom kernels that need element coordinates.

- MAX now compiles kernels for NVIDIA GPUs with a Mojo compiler plugin,
  `libmojo-compiler-nvptx-plugin`, instead of code built into the compiler.
  The plugin ships in the `mojo-compiler` package, which every `max` install
  includes. The compiler loads it from the install's
  `lib/mojo-compiler-plugins/` directory.

- The `layout` algebra now accepts nested layouts at any depth, including
  `upcast()`, `zipped_divide()`, `blocked_product()` and `make_dynamic()`.
  `composition()` now matches CuTe: it coalesces the outer layout first and
  keeps the inner layout's nesting, so its result type changes for existing
  callers. `Layout.get[i]()` returns one mode as a layout of its own.

- `dump_kernel()` now takes the path to dump to, and three `-D` defines choose
  what it dumps. `DUMP_ACCEL=TRUE` turns on each `dump_kernel()` call, and
  `DUMP_ACCEL=ALL` also dumps each kernel a `DeviceContext` launches, once per
  process. `DUMP_ACCEL_FORMS` lists the forms to dump: `asm` for the assembly
  (SASS on NVIDIA GPUs, AMDGCN on AMD GPUs), `vendor_ir` for the vendor IR (PTX
  on NVIDIA GPUs, AIR on Apple GPUs) and `llvm` for the optimized LLVM IR. A
  target skips a form it doesn't have. `DUMP_ACCEL_PATH` is where launched
  kernels and `dump_kernel()` calls without a path go. It needs a `%`, which is
  replaced with the kernel's name and a short hash, so each kernel gets its own
  files. A kernel compiled with options other than its target's defaults also
  gets a hash of the options. Without a path, each kernel prints after a line
  that names it. A `dump_kernel()` call dumps every form it can before it raises
  for one that failed. A launch that can't dump reports why on stderr and still
  runs. Without a define the call compiles to nothing, so it can stay in code
  that runs on every target:

  ```mojo
  # Before:
  dump_kernel[kernel, asm=True]()

  # After, built with -D DUMP_ACCEL=TRUE -D DUMP_ACCEL_FORMS=asm:
  dump_kernel[kernel]("./kernel")  # Writes ./kernel.s on an AMD GPU.
  ```

  The `asm`, `llvm`, `_sass` and `_ptxas_info_verbose` parameters of
  `dump_kernel()` are removed, along with the `DUMP_GPU_ASM`, `DUMP_GPU_LLVM`
  and `DUMP_GPU_SASS` defines. `asm` now means the machine assembly on every
  target, so the old forms map to new ones by target:

  | Old                                  | NVIDIA GPUs       | AMD GPUs   | Apple GPUs  |
  |--------------------------------------|-------------------|------------|-------------|
  | `asm` parameter, `DUMP_GPU_ASM`      | `vendor_ir` (PTX) | `asm`      | `vendor_ir` |
  | `llvm` parameter, `DUMP_GPU_LLVM`    | `llvm`            | `llvm`     | `llvm`      |
  | `_sass` parameter, `DUMP_GPU_SASS`   | `asm` (SASS)      | Not needed | Not needed  |
  | `_ptxas_info_verbose` parameter      | `cuda.ptxas_info` | Not needed | Not needed  |

  Apple GPUs have no `asm` form, so they skip it.

- **Breaking change.** Removed `ManagedTensorSlice` from `extensibility`,
  along with its aliases (`InputTensor`, `OutputTensor`, `DynamicTensor` and
  their fused and mutable variants), the `VariadicTensors` types,
  `InputVariadicTensors` and `OutputVariadicTensors`, `IOSpec` and the
  `InputFusion`, `OutputFusion` and `ComputeOutputFusion` traits. Declare a
  custom op's tensor arguments with tensor traits instead, for example
  `Some[Input & Tensor]` or `Some[Output & TileTensorable]`, and use
  `TensorTuple` for variadic operands. Use `TileTensor` for a tensor built by
  hand.

- **Breaking change.** Removed the deprecated `TileTensor.ptr`. Use
  `TileTensor.unsafe_ptr()` instead.

## Tools

## Fixes

## Mojo language

For all the updates to the Mojo language, standard library, and tools,
see the [Mojo release notes](https://mojolang.org/releases/).
