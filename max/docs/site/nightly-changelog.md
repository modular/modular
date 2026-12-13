---
title: MAX nightly
---

This version is still a work in progress.

## Highlights

## Documentation

## Models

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

## Tools

## Fixes

## Mojo language

For all the updates to the Mojo language, standard library, and tools,
see the [Mojo release notes](https://mojolang.org/releases/).
