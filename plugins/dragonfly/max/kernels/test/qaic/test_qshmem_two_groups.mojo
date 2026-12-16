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
"""The qshmem allreduces of a 2-stage pipeline: two groups of 2 ranks in one
process, each stage's result copied device to device to the other.

Group A runs on devices 0-1 and group B on devices 2-3, each with its own
communicator and regions. Every step runs A's collective, copies A's results
to B, runs B's collective, and copies B's results back to A, with nothing
drained in between, as a pipeline decode step does. The collectives are the
put allreduce called from inside a larger kernel the way a layer composite
calls it (first, so it is each group's first collective) and the pull
allreduce. Inputs depend on the device, so a contribution that reaches the
other group shows up as a wrong sum.

A put that reaches a peer's DATA region before a command on that peer has
attached it since the peer's last device-to-device copy faults the device;
the launch's first put allreduce takes the entry round, which rules that out.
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

from qaic_std.target import npu_core_idx, npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS

from max.gpu.host import DeviceBuffer, DeviceContextArray

from builtin_kernels.qaic.qccl_comms import _launch_per_rank
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage,
    qshmem_allreduce_put_body,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier

from qshmem_test_utils import qshmem_test_has_devices

comptime DTYPE: DType = DType.float16
comptime RANKS: Int = 2
comptime NELEMS: Int = 4096
"""One decode row of hidden 4096 in fp16."""
comptime FUSED_REPEATS: Int = 3
comptime STEPS: Int = 3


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
def fused_put_kernel[
    repeats: Int, num_cores: Int
](
    x: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`repeats` collectives in one launch on every core, each between two
    `global_barrier`s on core 0's HVX threads, as a layer composite runs
    them, the first with the entry round as a layer's first collective
    takes it. Every repeat reduces `x` into `output`."""
    comptime for k in range(repeats):
        global_barrier[num_cores]()
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            _put_stage[k == 0](
                x, output, data.as_unsafe_any_origin(), tcm, signals
            )
        global_barrier[num_cores]()


def _launch_fused(
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    rank: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's fused launch with its group's regions, laid out as
    the layer dispatch maps them."""
    comptime num_cores = DRAGONFLY_NUM_CORES
    comptime kernel = fused_put_kernel[FUSED_REPEATS, num_cores]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, UInt32(RANKS))
    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    comptime n_args = 5
    var payload = UInt64(NELEMS * size_of[Scalar[DTYPE]]())
    var descs = List(
        length=n_args * num_cores,
        fill=_ar_desc(xb[0], xb[1], payload, QAIC_DEV_BUF_RESIDENT_CMD_BUF),
    )
    for c in range(num_cores):
        var b = c * n_args
        descs[b + 0] = _ar_desc(
            xb[0], xb[1], payload, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 1] = _ar_desc(
            ob[0], ob[1], payload, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 2] = _ar_desc(
            set[].data_bufs[index],
            UInt64(0),
            _AR_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 3] = _ar_desc(
            set[].tcm_bufs[index],
            UInt64(0),
            _AR_TCM_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        descs[b + 4] = _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            UInt64(4096),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    qaic_launch[kernel](
        ctx, descs.unsafe_ptr(), n_args, num_cores, UInt32(NPU_ALL_THREADS)
    )


def _input_value(step: Int, device: Int, i: Int) -> Scalar[DTYPE]:
    """Varies with the device, in 1/128 steps over about [-4, 4], so the fp32
    sum of a group is exact and its fp16 rounding is the only rounding."""
    var h = UInt32(((step * 131 + device) * 4099 + i) * 2654435761 + 12345)
    h = h ^ (h >> 15)
    h = h * 2246822519
    h = h ^ (h >> 13)
    return Scalar[DTYPE](Float64(Int(h & 0x3FF) - 512) / 128.0)


struct _Group(Movable):
    """One stage: `RANKS` contexts on devices `first..first+RANKS-1`."""

    var name: String
    var first: Int
    var ctxs: DeviceContextArray[RANKS, default_qaic_accelerator()]
    var x: Array[DeviceBuffer[DTYPE], RANKS]
    var out: Array[DeviceBuffer[DTYPE], RANKS]
    var hand: Array[DeviceBuffer[DTYPE], RANKS]
    """Where the other stage's results land."""

    def __init__(out self, name: String, first: Int) raises:
        self.name = name
        self.first = first
        comptime Ctx = DeviceContext[default_qaic_accelerator()]

        def make_ctx(r: Int) raises {imm} -> Ctx:
            return DeviceContext.qaic(first + r)

        var ctxs = DeviceContextArray[RANKS, default_qaic_accelerator()](
            Array[Ctx, RANKS](fill_with=make_ctx)
        )

        def make_buf(r: Int) raises {imm ctxs} -> DeviceBuffer[DTYPE]:
            return ctxs[r].enqueue_create_buffer[DTYPE](NELEMS)

        self.x = Array[DeviceBuffer[DTYPE], RANKS](fill_with=make_buf)
        self.out = Array[DeviceBuffer[DTYPE], RANKS](fill_with=make_buf)
        self.hand = Array[DeviceBuffer[DTYPE], RANKS](fill_with=make_buf)
        self.ctxs = ctxs^

    def drain(self) raises:
        for r in range(RANKS):
            self.ctxs[r].synchronize()

    def _ptr(
        self, buf: DeviceBuffer[DTYPE]
    ) -> MutPointer[NoneType, MutAnyOrigin]:
        return (
            buf.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutAnyOrigin]()
        )

    def upload(self, step: Int) raises:
        var host = List(length=NELEMS, fill=Scalar[DTYPE](0))
        var zero = List(length=NELEMS, fill=Scalar[DTYPE](0))
        for r in range(RANKS):
            for i in range(NELEMS):
                host[i] = _input_value(step, self.first + r, i)
            self.ctxs[r].enqueue_copy(self.x[r], host)
            self.ctxs[r].enqueue_copy(self.out[r], zero)
            # The copies read the host arrays asynchronously.
            self.ctxs[r].synchronize()

    def run(self, kind: String) raises:
        if kind == "fused":

            @inline(.always)
            def launch[index: Int]() raises {imm self}:
                _launch_fused(
                    self._ptr(self.x[index]),
                    self._ptr(self.out[index]),
                    UInt32(index),
                    self.ctxs[index],
                )

            _launch_per_rank[RANKS](launch, self.ctxs, "qshmem_two_groups")
            return
        comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
        var in_ptrs = Array[RawPtr, RANKS](
            fill_with=lambda i: self._ptr(self.x[i])
        )
        var out_ptrs = Array[RawPtr, RANKS](
            fill_with=lambda i: self._ptr(self.out[i])
        )
        var counts = Array[Int, RANKS](fill=NELEMS)
        qshmem_allreduce_1stage[DTYPE](in_ptrs, out_ptrs, counts, self.ctxs)

    def hand_to(self, other: _Group) raises:
        """Copies each rank's result to the same rank of `other`, device to
        device."""
        for r in range(RANKS):
            other.ctxs[r].enqueue_copy(other.hand[r], self.out[r])

    def check(self, step: Int, kind: String, other: _Group) raises -> Int:
        """Counts wrong elements of this group's results and of the copy of
        `other`'s results that landed here."""
        var errors = 0
        var host = List(length=NELEMS, fill=Scalar[DTYPE](0))
        for r in range(RANKS):
            for landed in range(2):
                var first = other.first if landed else self.first
                self.ctxs[r].enqueue_copy(
                    host, self.hand[r] if landed else self.out[r]
                )
                self.ctxs[r].synchronize()
                for i in range(NELEMS):
                    var acc = Float32(0)
                    for p in range(RANKS):
                        acc += _input_value(step, first + p, i).cast[
                            DType.float32
                        ]()
                    var want = acc.cast[DTYPE]()
                    var g = host[i].cast[DType.float32]()
                    var w = want.cast[DType.float32]()
                    var diff = g - w if g > w else w - g
                    var mag = w if w > 0 else -w
                    # HVX fp32 adds are not IEEE at the last bit.
                    if diff > 1e-5 + mag * 0.0011:
                        if errors < 4:
                            print(
                                "  MISMATCH group",
                                self.name,
                                kind,
                                "step",
                                step,
                                "rank",
                                r,
                                "landed" if landed else "result",
                                "elem",
                                i,
                                "got",
                                host[i],
                                "want",
                                want,
                                flush=True,
                            )
                        errors += 1
        return errors


def main() raises:
    if not qshmem_test_has_devices("test_qshmem_two_groups", 2 * RANKS):
        return
    var a = _Group("A", 0)
    var b = _Group("B", RANKS)
    var errors = 0
    for step in range(STEPS):
        for kind in ["fused", "pull"]:
            print("  step", step, kind, flush=True)
            a.upload(step)
            b.upload(step)
            a.run(kind)
            a.hand_to(b)
            b.run(kind)
            b.hand_to(a)
            a.drain()
            b.drain()
            errors += a.check(step, kind, b) + b.check(step, kind, a)
    print("errors", errors, flush=True)
    assert_equal(errors, 0)
    print("ALL CASES PASS")
