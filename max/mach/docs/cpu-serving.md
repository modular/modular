# Serving on the CPU

An artifact exported with `max export --devices cpu` serves on the host, with
no GPU. The engine boots it when every device the export lists is the CPU; an
export that lists a CPU beside GPUs is refused.

- It serves on one CPU device and one replica. An export for more devices or
  for `data_parallel_degree` above 1 is refused.
- Device graph capture and overlap are off, whatever the flags say: the CPU
  has no device graph builder, and the host runtime runs one step at a time.
- The KV pool is sized against the container's memory, not the node's. See
  [A CPU boot's KV pool](gpu-memory.md#a-cpu-boots-kv-pool).
- Features that move data to a GPU are refused by name before the weights
  load: a KV tier (`--host-offload-max-gb`, `--dkv-endpoint`), a HiSparse
  mirror (`--hisparse-host-gb`, or an export with `--hisparse-offload`), a P/D
  role (`--disagg-role`), and images (a vision graph).

The nightly serve smoke test serves Llama-3.2-1B-Instruct this way on a CPU
runner (`serveSmokeTest.yaml`, `run_on_cpu`).
