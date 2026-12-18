# Collective regions

Some decoders run collectives that read their group's memory as graph
inputs. A graph blob, for example, can hold a per-device all-reduce only when
the all-reduce reads its group's buffers as inputs. The engine can't allocate
that memory: the collective group allocates its own regions when it is set
up. The artifact records a `collective_init` graph that sets the group up,
and the decoder declares a `collective_regions` input group that reads the
regions it allocated.

## The contract

- **Role.** `collective_init` takes one `int32[1]` input per device, in the
  decoder's device order, and returns one `int64[6]` host tensor per device:
  `[data_addr, data_bytes, signal_addr, signal_bytes, tcm_addr, tcm_bytes]`.
  The inputs only place the setup on each device; the engine allocates them
  and never reads them back. The setup is get-or-create on a process-wide
  group, so the group outlives the graph.
- **Input kind.** `collective_regions` holds three required fields, `data`,
  `signal` and `tcm`. Each field is one rank-1 `uint8` buffer per device, on
  that device, in device order. One symbolic dim per field covers every
  device, so every device's region of one field has the same size.

## What the engine does

1. When the decoder declares a `collective_regions` group, boot runs the
   artifact's `collective_init` graph once, beside the
   [ep-init handshake](expert-parallelism.md), before it sizes the KV pool. A
   decoder that declares the group in an artifact with no `collective_init`
   graph is a startup failure. An artifact that records the graph for a
   decoder that reads no regions runs nothing.
2. It checks each device's output: an int64 tensor of six words, with a
   nonzero address and size for each region, and one size per region across
   devices.
3. It wraps each region with the driver C interface:
   `M_DriverBufferFromPointer` (device memory, not owned), then
   `M_tensorFromDriverBuffer` as a `uint8[bytes]` tensor. Under the HAL the
   driver can report success with an empty buffer, so the engine reads the
   wrapped size back and fails the boot when it is missing or wrong.
4. It wires each tensor once into its slot of the decoder's input map, like a
   persistent signal buffer. No step stages them.

The init module stays loaded for the process's life, as `ep_init`'s does,
until a device run shows that unloading it leaves the group intact. Nothing in
the engine frees the regions; the group owns them.

## Limits

- A pipeline-parallel stage sees one GPU, so a pipeline artifact that records
  a `collective_init` graph, or a stage whose decoder reads collective
  regions, is a startup failure.
- The group allocates its regions outside the engine's memory ledger. Where
  `--device-resident-bytes` sets the resident memory, it must cover them.

Code: `engine-rt/src/collective_init.rs` (the run and the checks),
`engine-driver/src/artifact/boot.rs` (`collective_regions`), and
`PlannedInputSet::with_collective_regions`.
