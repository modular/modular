# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Put allreduces with and without the entry round, interleaved with the pull
allreduce on one qshmem set and one call sequence, with rank skew.

`qshmem_allreduce_put_body` shares the 1-stage DATA header, call counter and
level-0 READY words with `qshmem_allreduce_1stage_body`, and its entry round
adds ENTER words on the same counter. A model that runs the host 1-stage
all-reduce, fused layers that call the put body, and a per-device all-reduce
op on the process-wide set issues all three kinds of call in one stream. This
runs such a stream: every epoch is `CALLS` collectives with no drain between
them, each one a put with the entry round, a put without it, or the host pull,
in an order that varies per epoch but is the same on every rank. Before each
collective every rank runs a spin kernel of a length that varies per rank and
per call, so ranks reach each collective at different times.

Collective `k` reduces slice `k` of the input into slice `k` of the output,
so a stale landing or a contribution from the wrong call shows as a wrong
sum. Each result must match the host's fp32 sum rounded once to fp16, match a
pull-only reference run of the same inputs bit for bit, and be identical
across ranks. The second half of the epochs also runs a device-to-device copy
on every rank before each entry-round call, the case the entry round exists
for. A hang fails the test by timeout.
"""

from std.sys import size_of
from std.testing import assert_equal

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    qaic_get_jit_buffer,
    qaic_launch,
)

from qaic_std.target import npu_core_idx, npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS

from max.gpu.host import DeviceBuffer, DeviceContextArray

from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage,
    qshmem_allreduce_put_body,
)
from builtin_kernels.qaic.utils import (
    DRAGONFLY_NUM_CORES,
    global_barrier,
    read_cycle_counter,
)

from qshmem_test_utils import qshmem_test_has_devices

comptime DTYPE: DType = DType.float16
comptime NELEMS: Int = 4096
"""One decode row of hidden 4096 in fp16, 8 KiB, within half a put slot."""
comptime CALLS: Int = 48
comptime EPOCHS: Int = 8
comptime COPY_EPOCHS_FROM: Int = 4
"""Epochs from this one on copy device to device before each entry round."""
comptime N_PES: Int = 4

comptime KIND_PUT_ENTRY: Int = 0
comptime KIND_PUT: Int = 1
comptime KIND_PULL: Int = 2


def _hash(a: Int, b: Int, c: Int) -> UInt32:
    var h = UInt32(((a * 131 + b) * 977 + c) * 2654435761 + 12345)
    h = h ^ (h >> 15)
    h = h * 2246822519
    h = h ^ (h >> 13)
    return h


def _kind(epoch: Int, k: Int) -> Int:
    """The collective kind of call `k`, the same on every rank."""
    return Int(_hash(epoch, 7, k) % 3)


def _skew_cycles(epoch: Int, rank: Int, k: Int) -> UInt32:
    """Spin before call `k` on `rank`: none, short, about a launch, or long."""
    var table = [UInt32(0), UInt32(20_000), UInt32(300_000), UInt32(2_000_000)]
    return table[Int(_hash(epoch, rank + 11, k) % 4)]


# ===-----------------------------------------------------------------------===#
# Kernels
# ===-----------------------------------------------------------------------===#


@inline(.never)
def skew_kernel(cycles: MutPointer[UInt32, MutUnsafeAnyOrigin]):
    var n = UInt64(cycles[])
    var start = read_cycle_counter()
    while read_cycle_counter() - start < n:
        pass


@inline(.never)
def _put_stage[
    entry_round: Bool
](
    input: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    qshmem_allreduce_put_body[DTYPE, entry_round](
        input,
        output,
        data,
        tcm,
        signals,
        UInt32(NELEMS * size_of[Scalar[DTYPE]]()),
    )


@inline(.never)
def put_kernel[
    entry_round: Bool,
    num_cores: Int,
](
    x: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """One put allreduce on core 0's HVX threads, as the fused layers call it.
    """
    global_barrier[num_cores]()
    if (
        Int(npu_core_idx()) == 0
        and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
    ):
        _put_stage[entry_round](
            x, output, data.as_unsafe_any_origin(), tcm, signals
        )
    global_barrier[num_cores]()


def _launch_skew(
    skew_ptr: MutPointer[NoneType, MutAnyOrigin], ctx: DeviceContext
) raises:
    var sb = qaic_get_jit_buffer(ctx, skew_ptr)
    var descs: List[QAicBufferDescriptor] = [
        _ar_desc(sb[0], sb[1], UInt64(4), QAIC_DEV_BUF_RESIDENT_CMD_BUF)
    ]
    qaic_launch[skew_kernel](ctx, descs.unsafe_ptr(), 1, 1, UInt32(1))


def _launch_put[
    entry_round: Bool,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's put launch on the process-wide set, with every
    region in the dispatch as the fused layers carry them."""
    comptime kernel = put_kernel[entry_round, num_cores]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank[DTYPE](ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]

    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    comptime n_args = 5
    var payload_bytes = UInt64(NELEMS * size_of[Scalar[DTYPE]]())
    var descs = List(
        length=n_args * num_cores,
        fill=_ar_desc(
            data_buf,
            UInt64(0),
            _AR_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
    )
    for c in range(num_cores):
        var b = c * n_args
        descs[b + 0] = _ar_desc(
            xb[0], xb[1], payload_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 1] = _ar_desc(
            ob[0], ob[1], payload_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 3] = _ar_desc(
            tcm_buf,
            UInt64(0),
            _AR_TCM_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 4] = _ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
    qaic_launch[kernel](
        ctx, descs.unsafe_ptr(), n_args, num_cores, UInt32(NPU_ALL_THREADS)
    )


# ===-----------------------------------------------------------------------===#
# Data and host reference
# ===-----------------------------------------------------------------------===#


def _input_value(epoch: Int, rank: Int, k: Int, i: Int) -> Scalar[DTYPE]:
    """Varies with every argument, in 1/128 steps over about [-4, 4], so the
    n-way fp32 sum is exact and its fp16 rounding is the only rounding."""
    var h = UInt32(
        (((epoch * 131 + rank) * 977 + k) * 4099 + i) * 2654435761 + 12345
    )
    h = h ^ (h >> 15)
    h = h * 2246822519
    h = h ^ (h >> 13)
    return Scalar[DTYPE](Float64(Int(h & 0x3FF) - 512) / 128.0)


def _expected_value(epoch: Int, k: Int, i: Int) -> Scalar[DTYPE]:
    var acc = Float32(0)
    for r in range(N_PES):
        acc += _input_value(epoch, r, k, i).cast[DType.float32]()
    return acc.cast[DTYPE]()


def _matches_host(got: Scalar[DTYPE], want: Scalar[DTYPE]) -> Bool:
    """HVX fp32 is not IEEE at the last bit, so the host check has a small
    tolerance; the bit-exact check is against the pull reference."""
    var g = got.cast[DType.float32]()
    var w = want.cast[DType.float32]()
    var diff = g - w if g > w else w - g
    var mag = w if w > 0 else -w
    return diff <= 1e-5 + mag * 0.0011


def _ptr[
    dtype: DType
](buf: DeviceBuffer[dtype], offset_elems: Int) -> MutPointer[
    NoneType, MutAnyOrigin
]:
    return (
        buf.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_offset(offset_elems)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )


struct _Ranks(Movable):
    """The contexts and per-rank buffers."""

    var dev_ctxs: DeviceContextArray[N_PES, default_qaic_accelerator()]
    var x_devs: Array[DeviceBuffer[DTYPE], N_PES]
    var out_devs: Array[DeviceBuffer[DTYPE], N_PES]
    var ref_devs: Array[DeviceBuffer[DTYPE], N_PES]
    var copy_devs: Array[DeviceBuffer[DTYPE], N_PES]
    var skew_devs: Array[DeviceBuffer[DType.uint32], N_PES]

    def __init__(out self) raises:
        var ctx_arr = Array[DeviceContext[default_qaic_accelerator()], N_PES](
            uninitialized=True
        )
        for i in range(N_PES):
            ctx_arr.unsafe_ptr().unsafe_offset(i).unsafe_write(
                DeviceContext.qaic(i)
            )
        self.dev_ctxs = DeviceContextArray[N_PES, default_qaic_accelerator()](
            ctx_arr^
        )
        self.x_devs = Array[DeviceBuffer[DTYPE], N_PES](uninitialized=True)
        self.out_devs = Array[DeviceBuffer[DTYPE], N_PES](uninitialized=True)
        self.ref_devs = Array[DeviceBuffer[DTYPE], N_PES](uninitialized=True)
        self.copy_devs = Array[DeviceBuffer[DTYPE], N_PES](uninitialized=True)
        self.skew_devs = Array[DeviceBuffer[DType.uint32], N_PES](
            uninitialized=True
        )
        for i in range(N_PES):
            var ctx = self.dev_ctxs[i]
            self.x_devs.unsafe_ptr().unsafe_offset(i).unsafe_write(
                ctx.enqueue_create_buffer[DTYPE](CALLS * NELEMS)
            )
            self.out_devs.unsafe_ptr().unsafe_offset(i).unsafe_write(
                ctx.enqueue_create_buffer[DTYPE](CALLS * NELEMS)
            )
            self.ref_devs.unsafe_ptr().unsafe_offset(i).unsafe_write(
                ctx.enqueue_create_buffer[DTYPE](CALLS * NELEMS)
            )
            self.copy_devs.unsafe_ptr().unsafe_offset(i).unsafe_write(
                ctx.enqueue_create_buffer[DTYPE](CALLS * NELEMS)
            )
            self.skew_devs.unsafe_ptr().unsafe_offset(i).unsafe_write(
                ctx.enqueue_create_buffer[DType.uint32](CALLS)
            )

    def drain(self) raises:
        for r in range(N_PES):
            self.dev_ctxs[r].synchronize()

    def upload(self, epoch: Int) raises:
        var host = List(length=CALLS * NELEMS, fill=Scalar[DTYPE](0))
        var skews = List(length=CALLS, fill=UInt32(0))
        for r in range(N_PES):
            for k in range(CALLS):
                skews[k] = _skew_cycles(epoch, r, k)
                for i in range(NELEMS):
                    host[k * NELEMS + i] = _input_value(epoch, r, k, i)
            self.dev_ctxs[r].enqueue_copy(self.x_devs[r], host)
            self.dev_ctxs[r].enqueue_copy(self.skew_devs[r], skews)
            # The copies read `host` and `skews` asynchronously.
            self.dev_ctxs[r].synchronize()

    def pull(self, k: Int, into_ref: Bool) raises:
        var in_ptrs = Array[MutPointer[NoneType, MutAnyOrigin], N_PES](
            uninitialized=True
        )
        var out_ptrs = Array[MutPointer[NoneType, MutAnyOrigin], N_PES](
            uninitialized=True
        )
        var counts = Array[Int, N_PES](uninitialized=True)
        for r in range(N_PES):
            in_ptrs[r] = _ptr(self.x_devs[r], k * NELEMS)
            var dst = self.ref_devs[r] if into_ref else self.out_devs[r]
            out_ptrs[r] = _ptr(dst, k * NELEMS)
            counts[r] = NELEMS
        qshmem_allreduce_1stage[DTYPE](in_ptrs, out_ptrs, counts, self.dev_ctxs)

    def skew(self, k: Int) raises:
        @inline(.always)
        def launch[index: Int]() raises {imm self, imm k}:
            _launch_skew(_ptr(self.skew_devs[index], k), self.dev_ctxs[index])

        _launch_per_device[N_PES](launch, self.dev_ctxs, "qshmem_mixed_skew")

    def put[entry_round: Bool](self, k: Int) raises:
        @inline(.always)
        def launch[index: Int]() raises {imm self, imm k}:
            _launch_put[entry_round](
                _ptr(self.x_devs[index], k * NELEMS),
                _ptr(self.out_devs[index], k * NELEMS),
                UInt32(index),
                UInt32(N_PES),
                self.dev_ctxs[index],
            )

        _launch_per_device[N_PES](launch, self.dev_ctxs, "qshmem_mixed_put")

    def copy_device_to_device(self) raises:
        for r in range(N_PES):
            self.dev_ctxs[r].enqueue_copy(self.copy_devs[r], self.x_devs[r])

    def read(
        self, rank: Int, buf: DeviceBuffer[DTYPE]
    ) raises -> List[Scalar[DTYPE]]:
        var host = List(length=CALLS * NELEMS, fill=Scalar[DTYPE](0))
        self.dev_ctxs[rank].enqueue_copy(host, buf)
        self.dev_ctxs[rank].synchronize()
        return host^


# ===-----------------------------------------------------------------------===#
# Test
# ===-----------------------------------------------------------------------===#


def _check(ranks: _Ranks, epoch: Int) raises -> Int:
    """Counts output elements that differ from the host sum, the pull
    reference or rank 0."""
    var errors = 0
    var rank0 = ranks.read(0, ranks.out_devs[0])
    for r in range(N_PES):
        var got = ranks.read(r, ranks.out_devs[r])
        var pulled = ranks.read(r, ranks.ref_devs[r])
        for k in range(CALLS):
            for i in range(NELEMS):
                var j = k * NELEMS + i
                var g = got[j]
                var want = _expected_value(epoch, k, i)
                if (
                    not _matches_host(g, want)
                    or g != pulled[j]
                    or g != rank0[j]
                ):
                    if errors < 8:
                        print(
                            "  MISMATCH epoch",
                            epoch,
                            "rank",
                            r,
                            "call",
                            k,
                            "kind",
                            _kind(epoch, k),
                            "elem",
                            i,
                            "got",
                            g,
                            "host",
                            want,
                            "pull",
                            pulled[j],
                            "rank0",
                            rank0[j],
                            flush=True,
                        )
                    errors += 1
    return errors


def main() raises:
    if not qshmem_test_has_devices("test_qshmem_put_mixed_entry_round", N_PES):
        return
    var ranks = _Ranks()
    var errors = 0
    for epoch in range(EPOCHS):
        var copies = epoch >= COPY_EPOCHS_FROM
        ranks.upload(epoch)
        for k in range(CALLS):
            ranks.pull(k, into_ref=True)
        ranks.drain()

        var counts = Array[Int, 3](fill=0)
        for k in range(CALLS):
            var kind = _kind(epoch, k)
            counts[kind] += 1
            if copies and kind == KIND_PUT_ENTRY:
                ranks.copy_device_to_device()
            ranks.skew(k)
            if kind == KIND_PUT_ENTRY:
                ranks.put[True](k)
            elif kind == KIND_PUT:
                ranks.put[False](k)
            else:
                ranks.pull(k, into_ref=False)
        ranks.drain()

        var epoch_errors = _check(ranks, epoch)
        errors += epoch_errors
        print(
            "  epoch",
            epoch,
            "copies" if copies else "no copies",
            ": entry puts",
            counts[KIND_PUT_ENTRY],
            "puts",
            counts[KIND_PUT],
            "pulls",
            counts[KIND_PULL],
            "errors",
            epoch_errors,
            flush=True,
        )
    print("mixed entry-round collectives:", "PASS" if errors == 0 else "FAIL")
    assert_equal(errors, 0)
