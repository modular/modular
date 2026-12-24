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
"""The Gemma 4 layer group's in-launch all-reduce, `_allreduce_chunks`, at 4
ranks and the payloads of the real model's multi-row decode.

One launch per rank runs the collectives back to back the way a layer does,
each between two `global_barrier`s on core 0's HVX threads: the attention
output and the feed-forward output of a 16-row and a 32-row step
(`rows * hidden` and `rows * 2 * hidden` at hidden 2816), so payloads of one,
two and three `QSHMEM_ALLREDUCE_MAX_ELEMS` chunks, each in place on its own
segment of the input. Two launches queue without a drain, so the landing
parity carries across launches.

Every result must match the host's fp32 sum rounded once to fp16 and be
bit-identical across ranks. AIC200 only, as the launches it models are.
"""

from std.sys import size_of
from std.testing import assert_equal

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    qaic_get_jit_buffer,
    qaic_launch,
)
from qaic_max.target import (
    NPU_ALL_THREADS,
    is_aic100,
    npu_core_idx,
    npu_thread_idx,
)

from max.gpu.host import DeviceBuffer, DeviceContextArray

from builtin_kernels.qaic.ffn_mega_moe.gemma4_moe_layer import (
    _allreduce_chunks,
)
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _qshmem_allreduce_state_for_rank,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier

from qshmem_test_utils import qshmem_test_has_devices

comptime N_PES: Int = 4
comptime HIDDEN: Int = 2816
comptime NUM_SEGS: Int = 4
comptime LAUNCHES: Int = 2


def _seg_elems(k: Int) -> Int:
    """B16 attention, B16 feed-forward, B32 feed-forward, B32 attention."""
    if k == 0:
        return 16 * HIDDEN
    if k == 1:
        return 16 * 2 * HIDDEN
    if k == 2:
        return 32 * 2 * HIDDEN
    return 32 * HIDDEN


def _seg_offset(k: Int) -> Int:
    var off = 0
    for j in range(k):
        off += _seg_elems(j)
    return off


comptime TOTAL_ELEMS: Int = _seg_offset(NUM_SEGS)


@inline(.never)
def _reduce_stage(
    values: Pointer[Float16, MutUnsafeAnyOrigin],
    elements: Int,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    _allreduce_chunks(values, elements, data, tcm, signals)


@inline(.never)
def chunks_kernel[
    num_cores: Int
](
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """Reduces each segment of `x` in place, one after the other. The
    dispatch is every thread, as the layer group's is."""
    comptime for k in range(NUM_SEGS):
        global_barrier[num_cores]()
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            _reduce_stage(
                x.unsafe_offset(_seg_offset(k)),
                _seg_elems(k),
                data.as_unsafe_any_origin(),
                tcm,
                signals,
            )
        global_barrier[num_cores]()


def _launch_chunks[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    comptime kernel = chunks_kernel[num_cores]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    comptime n_args = 4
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
            xb[0],
            xb[1],
            UInt64(TOTAL_ELEMS * size_of[Float16]()),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 2] = _ar_desc(
            tcm_buf,
            UInt64(0),
            _AR_TCM_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 3] = _ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
    qaic_launch[kernel](
        ctx, descs.unsafe_ptr(), n_args, num_cores, UInt32(NPU_ALL_THREADS)
    )


def _input_value(rank: Int, i: Int) -> Float16:
    """1/128 steps over about [-4, 4], so the fp32 sum is exact and its fp16
    rounding is the only rounding."""
    var h = UInt32((rank * 1000003 + i) * 2654435761 + 12345)
    h = h ^ (h >> 15)
    h = h * 2246822519
    h = h ^ (h >> 13)
    return Float16(Float64(Int(h & 0x3FF) - 512) / 128.0)


def _matches_host(got: Float16, want: Float16) -> Bool:
    """HVX fp32 adds are not IEEE at the last bit, so a sum can land one
    fp16 step away."""
    var g = got.cast[DType.float32]()
    var w = want.cast[DType.float32]()
    var diff = g - w if g > w else w - g
    var mag = w if w > 0 else -w
    return diff <= 1e-5 + mag * 0.0011


def _raw_ptr(
    buf: DeviceBuffer[DType.float16],
) -> MutPointer[NoneType, MutAnyOrigin]:
    return (
        buf.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )


def main() raises:
    comptime if is_aic100():
        # `_layer_rows_ranks_ok` keeps these launches off AIC100.
        print("Skipping: multi-row launches with collectives are AIC200 only")
        return
    if not qshmem_test_has_devices("test_gemma4_moe_allreduce_chunks", N_PES):
        return
    comptime Ctx = DeviceContext[default_qaic_accelerator()]

    def make_ctx(i: Int) raises -> Ctx:
        return DeviceContext.qaic(i)

    var ctx_arr = Array[Ctx, N_PES](fill_with=make_ctx)
    var ctxs = DeviceContextArray[N_PES, default_qaic_accelerator()](ctx_arr^)

    def make_dev(i: Int) raises {imm ctxs} -> DeviceBuffer[DType.float16]:
        return ctxs[i].enqueue_create_buffer[DType.float16](TOTAL_ELEMS)

    var x_devs = Array[DeviceBuffer[DType.float16], N_PES](fill_with=make_dev)

    var host = List(length=TOTAL_ELEMS, fill=Float16(0))
    var want = List(length=TOTAL_ELEMS, fill=Float32(0))
    for r in range(N_PES):
        for i in range(TOTAL_ELEMS):
            host[i] = _input_value(r, i)
            want[i] += host[i].cast[DType.float32]()
        ctxs[r].enqueue_copy(x_devs[r], host)
        # The copy reads `host` asynchronously.
        ctxs[r].synchronize()

    @inline(.always)
    def launch[index: Int]() raises {imm ctxs, imm x_devs}:
        _launch_chunks(
            _raw_ptr(x_devs[index]),
            UInt32(index),
            UInt32(N_PES),
            ctxs[index],
        )

    # The second launch reduces the first one's sums, so its expected value
    # is N_PES times the first's.
    for _ in range(LAUNCHES):
        _launch_per_device[N_PES](launch, ctxs, "gemma4_allreduce_chunks")
    for r in range(N_PES):
        ctxs[r].synchronize()

    var scale = Float32(1)
    for _ in range(LAUNCHES - 1):
        scale *= Float32(N_PES)
    var rank0 = List(length=TOTAL_ELEMS, fill=Float16(0))
    ctxs[0].enqueue_copy(rank0, x_devs[0])
    ctxs[0].synchronize()
    var errors = 0
    for r in range(N_PES):
        var got = List(length=TOTAL_ELEMS, fill=Float16(0))
        ctxs[r].enqueue_copy(got, x_devs[r])
        ctxs[r].synchronize()
        for k in range(NUM_SEGS):
            var seg_errors = 0
            var base = _seg_offset(k)
            for i in range(base, base + _seg_elems(k)):
                var expected = (want[i] * scale).cast[DType.float16]()
                if not _matches_host(got[i], expected) or got[i] != rank0[i]:
                    if seg_errors < 3:
                        print(
                            "  rank",
                            r,
                            "segment",
                            k,
                            "at",
                            i - base,
                            ": got",
                            got[i],
                            "want",
                            expected,
                            "rank 0",
                            rank0[i],
                        )
                    seg_errors += 1
            print(
                "rank",
                r,
                "segment",
                k,
                "elements",
                _seg_elems(k),
                "errors",
                seg_errors,
            )
            errors += seg_errors
    print("PASS" if errors == 0 else "FAIL")
    assert_equal(errors, 0)
