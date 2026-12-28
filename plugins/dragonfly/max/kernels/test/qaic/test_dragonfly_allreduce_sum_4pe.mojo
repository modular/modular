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
"""The body of `dragonfly.allreduce.sum` on four ranks, launched the way the
op launches: one core, with the input, the output and the rank's DATA, SIGNAL
and TCM regions of the process-wide qshmem group as its buffer operands.

The first region lookup builds the group, and the regions are that group's
own, so the device calls and the host calls advance one call counter. For each
dtype and payload size, three device calls and three host calls run in the
order D D H D H H with no drain between them, so device calls land on both
DATA halves. Host call `k` reduces the same input as device call `k`, which
gives a reference. Each device result must match the host's fp32 sum rounded
once to the dtype, match the host all-reduce bit for bit, and be identical
across ranks. A hang fails the test by timeout.

The payload sizes are one element, a size that is not a multiple of the
vector width, one 2816-wide decode row and the op's limit.
"""

from std.sys import size_of
from std.testing import assert_equal, assert_raises

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    qaic_get_jit_buffer,
    qaic_launch,
)
from qaic_max.target import NPU_ALL_THREADS

from max.gpu.host import DeviceBuffer, DeviceContextArray

from builtin_kernels.qaic.allreduce import (
    DEVICE_ALLREDUCE_MAX_BYTES,
    device_allreduce_check,
    device_allreduce_sum_body,
)
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_SIGNAL_BUF_BYTES,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage,
)

from qshmem_test_utils import qshmem_test_contexts, qshmem_test_has_devices

comptime N_PES: Int = 4
comptime REPS: Int = 3
comptime MAX_ELEMS: Int = DEVICE_ALLREDUCE_MAX_BYTES // 2
"""The op's limit in 2-byte elements."""

comptime Contexts = DeviceContextArray[N_PES, default_qaic_accelerator()]


# ===-----------------------------------------------------------------------===#
# Kernel and launch
# ===-----------------------------------------------------------------------===#


@inline(.never)
def device_allreduce_kernel[
    dtype: DType, count: Int
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    signal: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    device_allreduce_sum_body[dtype](input, output, data, signal, tcm, count)


def _launch_device_allreduce[
    dtype: DType, count: Int
](
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    rank: Int,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's launch, with its operands in the op's order."""
    var set = _qshmem_allreduce_state_for_rank(ctx, UInt32(rank), UInt32(N_PES))
    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    var payload_bytes = UInt64(count * size_of[dtype]())
    comptime resident = QAIC_DEV_BUF_RESIDENT_CMD_BUF
    var descs: List[QAicBufferDescriptor] = [
        _ar_desc(xb[0], xb[1], payload_bytes, resident),
        _ar_desc(ob[0], ob[1], payload_bytes, resident),
        _ar_desc(set[].data_bufs[rank], 0, _AR_DATA_BUF_BYTES, resident),
        _ar_desc(
            set[].signal_bufs[rank],
            0,
            _AR_SIGNAL_BUF_BYTES,
            resident,
        ),
        _ar_desc(set[].tcm_bufs[rank], 0, _AR_TCM_BUF_BYTES, resident),
    ]
    qaic_launch[device_allreduce_kernel[dtype, count]](
        ctx, descs.unsafe_ptr(), len(descs), 1, UInt32(NPU_ALL_THREADS)
    )


# ===-----------------------------------------------------------------------===#
# Data and host reference
# ===-----------------------------------------------------------------------===#


def _input_value[
    dtype: DType
](count: Int, rank: Int, k: Int, i: Int) -> Scalar[dtype]:
    """Varies with every argument, in 1/128 steps over about [-4, 4], so the
    n-way fp32 sum of the dtype-rounded inputs is exact and its rounding to
    the dtype is the only rounding."""
    var h = UInt32(
        (((count * 131 + rank) * 977 + k) * 4099 + i) * 2654435761 + 12345
    )
    h = h ^ (h >> 15)
    h = h * 2246822519
    h = h ^ (h >> 13)
    return Scalar[dtype](Float64(Int(h & 0x3FF) - 512) / 128.0)


def _expected_value[dtype: DType](count: Int, k: Int, i: Int) -> Scalar[dtype]:
    var acc = Float32(0)
    for r in range(N_PES):
        acc += _input_value[dtype](count, r, k, i).cast[DType.float32]()
    return acc.cast[dtype]()


def _matches_host[
    dtype: DType
](got: Scalar[dtype], want: Scalar[dtype]) -> Bool:
    """HVX fp32 is not IEEE at the last bit, so the host check allows one
    rounding step; the bit-exact check is against the host all-reduce."""
    comptime rel: Float32 = 0.0011 if dtype == DType.float16 else 0.0079
    var g = got.cast[DType.float32]()
    var w = want.cast[DType.float32]()
    var diff = g - w if g > w else w - g
    var mag = w if w > 0 else -w
    return diff <= 1e-5 + mag * rel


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


def _read[
    dtype: DType
](ctx: DeviceContext, buf: DeviceBuffer[dtype], n: Int) raises -> List[
    Scalar[dtype]
]:
    var host = List(length=n, fill=Scalar[dtype](0))
    ctx.enqueue_copy(host, buf)
    ctx.synchronize()
    return host^


# ===-----------------------------------------------------------------------===#
# Test
# ===-----------------------------------------------------------------------===#


def _run[dtype: DType, count: Int](ctxs: Contexts) raises -> Int:
    """Runs D D H D H H on `count` elements and returns the number of wrong
    output elements."""
    var n = REPS * count
    var x_devs = List[DeviceBuffer[dtype]]()
    var out_devs = List[DeviceBuffer[dtype]]()
    var ref_devs = List[DeviceBuffer[dtype]]()
    var host = List(length=n, fill=Scalar[dtype](0))
    for r in range(N_PES):
        var ctx = ctxs[r]
        x_devs.append(ctx.enqueue_create_buffer[dtype](n))
        out_devs.append(ctx.enqueue_create_buffer[dtype](n))
        ref_devs.append(ctx.enqueue_create_buffer[dtype](n))
        for k in range(REPS):
            for i in range(count):
                host[k * count + i] = _input_value[dtype](count, r, k, i)
        ctx.enqueue_copy(x_devs[r], host)
        # The copy reads `host` asynchronously.
        ctx.synchronize()

    var next_device = 0
    var next_host = 0
    for is_host in [False, False, True, False, True, True]:
        if is_host:
            var k = next_host
            next_host += 1
            var in_ptrs = Array[MutPointer[NoneType, MutAnyOrigin], N_PES](
                uninitialized=True
            )
            var out_ptrs = Array[MutPointer[NoneType, MutAnyOrigin], N_PES](
                uninitialized=True
            )
            for r in range(N_PES):
                in_ptrs[r] = _ptr(x_devs[r], k * count)
                out_ptrs[r] = _ptr(ref_devs[r], k * count)
            qshmem_allreduce_1stage[dtype](
                in_ptrs, out_ptrs, Array[Int, N_PES](fill=count), ctxs
            )
        else:
            var k = next_device
            next_device += 1

            @inline(.always)
            def launch[
                index: Int
            ]() raises {imm x_devs, imm out_devs, imm ctxs, imm k}:
                _launch_device_allreduce[dtype, count](
                    _ptr(x_devs[index], k * count),
                    _ptr(out_devs[index], k * count),
                    index,
                    ctxs[index],
                )

            _launch_per_device[N_PES](launch, ctxs, "dragonfly_allreduce_sum")
    for r in range(N_PES):
        ctxs[r].synchronize()

    var errors = 0
    var rank0 = _read(ctxs[0], out_devs[0], n)
    for r in range(N_PES):
        var got = _read(ctxs[r], out_devs[r], n)
        var reference = _read(ctxs[r], ref_devs[r], n)
        for k in range(REPS):
            for i in range(count):
                var j = k * count + i
                var g = got[j]
                var want = _expected_value[dtype](count, k, i)
                if (
                    not _matches_host(g, want)
                    or g != reference[j]
                    or g != rank0[j]
                ):
                    if errors < 8:
                        print(
                            "  MISMATCH",
                            dtype,
                            "count",
                            count,
                            "rank",
                            r,
                            "call",
                            k,
                            "elem",
                            i,
                            "got",
                            g,
                            "host",
                            want,
                            "host all-reduce",
                            reference[j],
                            "rank0",
                            rank0[j],
                            flush=True,
                        )
                    errors += 1
    print("  ", dtype, "count", count, "errors", errors, flush=True)
    return errors


def _run_sizes[dtype: DType](ctxs: Contexts) raises -> Int:
    var errors = _run[dtype, 1](ctxs)
    errors += _run[dtype, 4099](ctxs)
    errors += _run[dtype, 2816](ctxs)
    errors += _run[dtype, MAX_ELEMS](ctxs)
    return errors


def _test_check() raises:
    """The launch check takes the limit and the group's regions exactly."""
    comptime data = Int(_AR_DATA_BUF_BYTES)
    comptime signal = Int(_AR_SIGNAL_BUF_BYTES)
    comptime tcm = Int(_AR_TCM_BUF_BYTES)
    device_allreduce_check[DType.float16](MAX_ELEMS, data, signal, tcm)
    device_allreduce_check[DType.bfloat16](MAX_ELEMS, data, signal, tcm)
    with assert_raises(contains="the payload is empty"):
        device_allreduce_check[DType.float16](0, data, signal, tcm)
    with assert_raises(contains="over the one-stage limit"):
        device_allreduce_check[DType.float16](MAX_ELEMS + 1, data, signal, tcm)
    with assert_raises(contains="must be the qshmem group's"):
        device_allreduce_check[DType.float16](1, data - 1, signal, tcm)
    with assert_raises(contains="must be the qshmem group's"):
        device_allreduce_check[DType.float16](1, data, signal - 1, tcm)
    with assert_raises(contains="must be the qshmem group's"):
        device_allreduce_check[DType.float16](1, data, signal, tcm - 1)


def main() raises:
    _test_check()
    if not qshmem_test_has_devices("test_dragonfly_allreduce_sum_4pe", N_PES):
        return
    var ctxs = qshmem_test_contexts[N_PES]()
    var errors = _run_sizes[DType.float16](ctxs)
    errors += _run_sizes[DType.bfloat16](ctxs)
    print("dragonfly.allreduce.sum:", "PASS" if errors == 0 else "FAIL")
    assert_equal(errors, 0)
