# Side-stream peer copies on the Driver C interface (design)

Status: implemented, on the Driver half's device-to-device batch (#109545),
now `M_DriverCopyBufferBatch`. The `capi` arm became the only one after an
end-to-end A/B against the shim, and the shim arm is deleted.
Follows: #107512 (MXSERV-854), which added the shim's `copy_stream.inc`.

The cross-replica peer copies of the [KV cache](../kv-cache.md) run on one
side stream per GPU. #107512 built that stream from raw CUDA driver calls in
`max-sys-internal` (`m_ext_copy_stream_*`, `m_ext_copy_fence_*`). The
[hard constraints](../../AGENTS.md#hard-constraints) say every shim addition
also lands in `DriverCAPI.h`. The `capi` arm
(`engine-rt/src/runtime_bridge/capi/side_copies.rs`) uses only entry points
that are in C API 2.0.

Both arms take the copies as `ArenaCopy` (destination offset, source device,
source offset, length), relative to the per-device KV arena tensors the engine
is opened on (`RuntimeBridge::peer_copy_engine(arenas)`). No device address
crosses either C boundary: the shim takes the arenas as driver buffer handles
and resolves their addresses inside `copy_stream.inc`, and the `capi` arm
passes a buffer view per piece.

The sparse host mirror's device-to-host copies go through
`PeerCopyEngine::submit_to_host` as `HostCopy` (host address, source offset in
the submitting device's arena, length). Host memory keeps its address. These
copies wait on no stream: the source page's forward has retired and the page
stays pinned until the fence. The shim enqueues them with
`m_ext_copy_stream_submit_to_host`, and the `capi` arm with
`M_DriverCopyBufferToHostBatch`, so a capture never holds them back.

## What the shim does, and the C interface for each part

| Shim step                                                                         | Driver C interface                                                                                       |
|-----------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| `m_ext_copy_stream_create`: refuse unless every peer pair has access              | `M_DriverAllPeerAccessEnabled`                                                                           |
| ... a non-blocking stream on the compute stream's context                         | `M_DriverAcceleratorDeviceCreate` + `M_DriverStreamCreate` (a pool stream, non-blocking on CUDA and HIP) |
| `m_ext_copy_stream_submit`: the copy stream waits for the destination's compute   | `M_DriverStreamWaitForDevice` on the destination device, after `M_DriverStreamIsCapturing`               |
| ... one `cuMemcpyBatchAsync` of every piece, recording nothing on a source stream | `M_DriverCopyBufferBatch` over the arenas' buffers (C API 2.0), zero-length pieces skipped               |
| ... a fence event recorded after the batch                                        | `M_DriverStreamRecordNewEvent`                                                                           |
| `m_ext_copy_fence_query` (done, pending, failed)                                  | `M_DriverEventIsReady`; a failed query is `FenceState::Failed`                                           |
| `m_ext_copy_fence_free`                                                           | `M_DriverEventDestroy`                                                                                   |
| `m_ext_copy_stream_destroy`: drain, then destroy                                  | `M_DriverStreamSynchronize` + `M_DriverStreamDestroy`                                                    |

The submit keeps the shim's order: the wait, then one batch, then the fence.
The only wait is on the destination device. Like the shim, nothing waits for
a source device: a published source page's writer has retired, and its pin
keeps later writers off it until the fence.

### Waiting by device, not by adopted stream

An earlier draft of this page adopted each compute stream once with
`M_DriverStreamFromNativeHandle` and waited on it with
`M_DriverStreamWaitFor`. That does not work on the HAL build, where adoption
is refused, and a stream adopted from a native handle cannot answer
`M_DriverStreamIsCapturing`. The `capi` arm names the device instead:
`M_DriverStreamWaitForDevice` orders the side stream after everything on that
device's shared queue, which is the queue MAX runs the forward on. Each
`M_DriverStreamWaitForDevice` reports and clears an error MAX left pending on
that device; the submit treats it as a device fault and stops the process, as
a refused shim submit does.

### The device-to-device batch

`M_DriverCopyBufferBatch` is the driver's batched device-to-device copy over
buffer views: each piece names a range of the destination's arena and a range
of the source device's arena, which the `capi` arm holds from
`M_getTensorDriverBuffer`. A source may be on a peer with access enabled, and
nothing is recorded on or awaited on any other stream, which is the shim's
ordering. The C API refuses a zero-length piece,
so the arm drops those first, as the shim does.

Known cost: `DeviceContext::enqueueBatchCopy` takes whole `DeviceBuffer`s, so
the driver wraps each piece's two ranges in borrowed buffers, and it checks each
view's range against its buffer and each buffer against the stream's device. On
B200 at 256 pieces of 64 KiB (a shim-against-`capi` bench, since deleted;
medians of three interleaved runs) the side-stream submit is 252 µs against the
shim's 171 µs, about 315 ns a piece or 1.47x, and the compute-stream batch 277
against 216 µs (1.28x). The shim's side stream called `cuMemcpyBatchAsync` on
raw pointers. Removing the wrappers needs a range or raw-pointer batch in the
driver, a change to the frozen `DeviceContext`, so it is accepted for now.

## Capture

`M_DriverStreamWaitForDevice` records an event on the device's shared queue.
While that queue is capturing a device graph, the record would land in the
graph instead of running now. So the submit first asks
`M_DriverStreamIsCapturing` on each device it waits for, and refuses before it
enqueues anything when one is capturing.

The refusal does not reach `engine-kv`: `PeerCopyEngine::submit` returns a
fence and has no error. Nor can the batch move to the compute stream there,
because that is the capturing queue. Instead the fence holds the batch back:
it polls `Pending`, and each poll asks again and submits once the capture has
ended. Waiting for more of the destination's work than was enqueued at the
submit is still correct, because nothing on any device waits for the copies;
the request stays `Loading` and the pins hold until the fence is done.

A capture can still begin on another thread between the question and the
wait. The shim has no guard at all.

## AMD

The shim's side stream was CUDA-only: `copy_stream.inc` loaded `libcuda.so.1`
itself, so on AMD the KV cache kept its copies on the compute stream. The
`capi` arm runs on HIP too; the gate is peer access, and `peer_gpu_test` runs
the side-stream test on MI355.

## On the HAL build

The HAL device context may hand `M_DriverStreamCreate` the context's base
queue, which can be MAX's compute queue. Copies are then still correct, but
run inline with the forward, and the overlap is lost.

## Tests

- `engine-rt/src/runtime_bridge/capi/side_copies.rs`: the submit order, the
  capture refusal, a held-back batch submitted once the capture ends, and a
  failed query reading as `Failed`, against a fake driver. No test can hold a
  real queue in capture.
- `engine-rt/src/runtime_bridge/peer_gpu_tests.rs`,
  `a_side_stream_copy_lands_the_peer_pages_after_earlier_writes_to_them`, on
  2×B200 and 2×MI355.
- `engine-kv` `tests/peer_copy_side.rs` and `pool/tests_peer_side.rs` over a
  fake engine.
