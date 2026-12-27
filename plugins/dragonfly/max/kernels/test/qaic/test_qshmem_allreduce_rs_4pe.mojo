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
"""In-kernel qshmem put all-reduces (put; put + slice reduce; reduce-scatter +
gather, also with `entry_round`) vs the host fp32 sum: bit-exact across paths
and ranks, guards left `POISON`. `QSHMEM_TEST_PES` sets the ranks."""

from std.math import align_up
from std.sys import size_of
from std.sys.defines import get_defined_int
from std.testing import assert_equal

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.host.qaic import (
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    qaic_get_jit_buffer,
    qaic_launch,
)
from qaic_max.target import npu_core_idx, npu_thread_idx, NPU_ALL_THREADS

from max.gpu.host import DeviceBuffer, DeviceContextArray

from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    HVX_LANES,
    QSHMEM_ALLREDUCE_MAX_BYTES,
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_put_body,
    qshmem_allreduce_reduce_slice,
    qshmem_allreduce_rs_body,
    qshmem_allreduce_rs_gather,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier

from qshmem_test_utils import (
    qshmem_test_contexts,
    qshmem_test_has_devices,
)

comptime NUM_DEVICES: Int = get_defined_int["QSHMEM_TEST_PES", 4]()
"""Ranks; 4 by default, 8 under `-D QSHMEM_TEST_PES=8` (the `_8pe` target)."""
comptime DTYPE: DType = DType.float16
comptime REPEATS: Int = 3
comptime EPOCHS: Int = 2
comptime GUARD: Int = 128
"""Elements after the last slice that no collective may write."""
comptime POISON: Scalar[DTYPE] = 1000
"""Outside every sum (each is within +-32), exact in fp16."""
comptime MAX_NELEMS: Int = Int(QSHMEM_ALLREDUCE_MAX_BYTES // 2) // size_of[
    Scalar[DTYPE]
]()
"""Half a slot, the most a put all-reduce takes."""

comptime _MODE_PUT: Int = 0
comptime _MODE_SLICE: Int = 1
comptime _MODE_RS: Int = 2


@inline(.never)
def _put_stage[
    nelems: Int, local_reduce: Bool, entry_round: Bool
](
    input: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    qshmem_allreduce_put_body[
        DTYPE, entry_round=entry_round, local_reduce=local_reduce
    ](
        input,
        output,
        data,
        tcm,
        signals,
        UInt32(nelems * size_of[Scalar[DTYPE]]()),
    )


@inline(.never)
def _rs_stage[
    nelems: Int, entry_round: Bool
](
    input: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    qshmem_allreduce_rs_body[DTYPE, entry_round=entry_round](
        input,
        output,
        data,
        tcm,
        signals,
        UInt32(nelems * size_of[Scalar[DTYPE]]()),
    )


@inline(.never)
def rs_allreduce_kernel[
    mode: Int,
    nelems: Int,
    num_cores: Int,
    entry_round: Bool,
](
    x: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`REPEATS` collectives, call `k` on slice `k`, run on every thread with
    `global_barrier`s around the exchange, slice reduce and gather."""
    comptime stride = align_up(nelems, HVX_LANES)
    comptime nbytes = UInt32(nelems * size_of[Scalar[DTYPE]]())
    comptime for k in range(REPEATS):
        var src = x.unsafe_offset(k * stride)
        var dst = output.unsafe_offset(k * stride)
        global_barrier[num_cores]()
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            comptime if mode == _MODE_PUT:
                _put_stage[nelems, True, False](
                    src, dst, data.as_unsafe_any_origin(), tcm, signals
                )
            elif mode == _MODE_SLICE:
                _put_stage[nelems, False, entry_round](
                    src, src, data.as_unsafe_any_origin(), tcm, signals
                )
            else:
                _rs_stage[nelems, entry_round](
                    src, dst, data.as_unsafe_any_origin(), tcm, signals
                )
        global_barrier[num_cores]()
        comptime if mode == _MODE_SLICE:
            qshmem_allreduce_reduce_slice[DTYPE](
                src, data.as_unsafe_any_origin(), tcm, nbytes
            )
            global_barrier[num_cores]()
        elif mode == _MODE_RS:
            qshmem_allreduce_rs_gather[DTYPE](
                dst, data.as_unsafe_any_origin(), nbytes
            )
            global_barrier[num_cores]()


def _launch_rs_allreduce[
    mode: Int,
    nelems: Int,
    entry_round: Bool,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    buf_bytes: UInt64,
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's launch; the ranks must call from separate threads
    (the first call per process builds the shared qshmem set)."""
    comptime kernel = rs_allreduce_kernel[mode, nelems, num_cores, entry_round]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]

    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    comptime n_args = 5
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
            xb[0], xb[1], buf_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 1] = _ar_desc(
            ob[0], ob[1], buf_bytes, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        descs[b + 2] = _ar_desc(
            data_buf,
            UInt64(0),
            _AR_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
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


def _input_value(epoch: Int, rank: Int, rep: Int, i: Int) -> Scalar[DTYPE]:
    """Varies with every argument, in 1/128 steps over about [-4, 4], so the
    n-way fp32 sum is exact and its fp16 rounding is the only rounding."""
    var h = UInt32(
        (((epoch * 131 + rank) * 977 + rep) * 4099 + i) * 2654435761 + 12345
    )
    h = h ^ (h >> 15)
    h = h * 2246822519
    h = h ^ (h >> 13)
    return Scalar[DTYPE](Float64(Int(h & 0x3FF) - 512) / 128.0)


def _expected_value(
    n_ranks: Int, epoch: Int, rep: Int, i: Int
) -> Scalar[DTYPE]:
    """The rank-order fp32 sum rounded once to fp16."""
    var acc = Float32(0)
    for r in range(n_ranks):
        acc += _input_value(epoch, r, rep, i).cast[DType.float32]()
    return acc.cast[DTYPE]()


def _matches_host(got: Scalar[DTYPE], want: Scalar[DTYPE]) -> Bool:
    """Within 1e-5 + 0.11% of the host sum: HVX fp32 adds are not IEEE at the
    last bit, so an exact cancellation can leave ~1e-7 and a sum can land one
    fp16 step away. The strict checks are the bit-exact path comparisons."""
    var g = got.cast[DType.float32]()
    var w = want.cast[DType.float32]()
    var diff = g - w if g > w else w - g
    var mag = w if w > 0 else -w
    return diff <= 1e-5 + mag * 0.0011


struct _Rig[n_pes: Int, nelems: Int](Movable):
    """The contexts and per-rank buffers of one payload size."""

    comptime stride = align_up(Self.nelems, HVX_LANES)
    comptime total = REPEATS * Self.stride + GUARD

    var dev_ctxs: DeviceContextArray[Self.n_pes, default_qaic_accelerator()]
    var x_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var put_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var slice_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var rs_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var slice_entry_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var rs_entry_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]

    def __init__(
        out self,
        dev_ctxs: DeviceContextArray[Self.n_pes, default_qaic_accelerator()],
    ) raises:
        def make_dev(i: Int) raises {imm dev_ctxs} -> DeviceBuffer[DTYPE]:
            return dev_ctxs[i].enqueue_create_buffer[DTYPE](Self.total)

        self.x_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](fill_with=make_dev)
        self.put_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.slice_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.rs_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.slice_entry_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.rs_entry_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.dev_ctxs = dev_ctxs.copy()

    def upload(self, epoch: Int) raises:
        """Fills the inputs (the in-place buffer is a copy of them) and
        poisons the outputs; padding and guard are `POISON` everywhere."""
        var poison = List(length=Self.total, fill=POISON)
        for r in range(Self.n_pes):
            var host = List(length=Self.total, fill=POISON)
            for k in range(REPEATS):
                for i in range(Self.nelems):
                    host[k * Self.stride + i] = _input_value(epoch, r, k, i)
            self.dev_ctxs[r].enqueue_copy(self.x_devs[r], host)
            self.dev_ctxs[r].enqueue_copy(self.slice_devs[r], host)
            self.dev_ctxs[r].enqueue_copy(self.put_devs[r], poison)
            self.dev_ctxs[r].enqueue_copy(self.rs_devs[r], poison)
            self.dev_ctxs[r].enqueue_copy(self.slice_entry_devs[r], host)
            self.dev_ctxs[r].enqueue_copy(self.rs_entry_devs[r], poison)
            # The copies read the host lists asynchronously.
            self.dev_ctxs[r].synchronize()

    def drain(self) raises:
        for r in range(Self.n_pes):
            self.dev_ctxs[r].synchronize()

    def _ptr(
        self, buf: DeviceBuffer[DTYPE]
    ) -> MutPointer[NoneType, MutAnyOrigin]:
        return (
            buf.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutAnyOrigin]()
        )

    def launch[mode: Int, entry_round: Bool = False](self) raises:
        var n = UInt32(Self.n_pes)

        @inline(.always)
        def launch_rank[index: Int]() raises {imm self, imm n}:
            # The in-place mode reduces the buffer it reads.
            var slice_buf = self.slice_entry_devs[
                index
            ] if entry_round else self.slice_devs[index]
            var rs_buf = self.rs_entry_devs[
                index
            ] if entry_round else self.rs_devs[index]
            var input = slice_buf if mode == _MODE_SLICE else self.x_devs[index]
            var output = (
                self.put_devs[index] if mode
                == _MODE_PUT else rs_buf if mode
                == _MODE_RS else slice_buf
            )
            _launch_rs_allreduce[mode, Self.nelems, entry_round](
                self._ptr(input),
                self._ptr(output),
                UInt64(Self.total * size_of[Scalar[DTYPE]]()),
                UInt32(index),
                n,
                self.dev_ctxs[index],
            )

        _launch_per_device[Self.n_pes](
            launch_rank, self.dev_ctxs, "qshmem_rs_allreduce"
        )

    def read(
        self, rank: Int, buf: DeviceBuffer[DTYPE]
    ) raises -> List[Scalar[DTYPE]]:
        var host = List(length=Self.total, fill=Scalar[DTYPE](0))
        self.dev_ctxs[rank].enqueue_copy(host, buf)
        self.dev_ctxs[rank].synchronize()
        return host^


def _check[
    n_pes: Int, nelems: Int
](rig: _Rig[n_pes, nelems], epoch: Int) raises -> Int:
    """Counts elements that differ from the host sum, between the three paths
    or from rank 0, plus padding and guard words that are not `POISON`."""
    comptime stride = _Rig[n_pes, nelems].stride
    comptime total = _Rig[n_pes, nelems].total
    var errors = 0
    var put0 = rig.read(0, rig.put_devs[0])
    var slice0 = rig.read(0, rig.slice_devs[0])
    var rs0 = rig.read(0, rig.rs_devs[0])
    var slice_e0 = rig.read(0, rig.slice_entry_devs[0])
    var rs_e0 = rig.read(0, rig.rs_entry_devs[0])
    for r in range(n_pes):
        var put = rig.read(r, rig.put_devs[r])
        var slice = rig.read(r, rig.slice_devs[r])
        var rs = rig.read(r, rig.rs_devs[r])
        var slice_e = rig.read(r, rig.slice_entry_devs[r])
        var rs_e = rig.read(r, rig.rs_entry_devs[r])
        for k in range(REPEATS):
            for i in range(nelems):
                var j = k * stride + i
                var want = _expected_value(n_pes, epoch, k, i)
                var bad = (
                    not _matches_host(put[j], want)
                    or put[j] != slice[j]
                    or put[j] != rs[j]
                    or put[j] != slice_e[j]
                    or put[j] != rs_e[j]
                    or put[j] != put0[j]
                    or slice[j] != slice0[j]
                    or rs[j] != rs0[j]
                    or slice_e[j] != slice_e0[j]
                    or rs_e[j] != rs_e0[j]
                )
                if bad:
                    if errors < 8:
                        print(
                            "  MISMATCH rank",
                            r,
                            "rep",
                            k,
                            "elem",
                            i,
                            "put",
                            put[j],
                            "slice",
                            slice[j],
                            "rs",
                            rs[j],
                            "slice_entry",
                            slice_e[j],
                            "rs_entry",
                            rs_e[j],
                            "host",
                            want,
                            flush=True,
                        )
                    errors += 1
            for i in range(nelems, stride):
                var j = k * stride + i
                if (
                    put[j] != POISON
                    or slice[j] != POISON
                    or rs[j] != POISON
                    or slice_e[j] != POISON
                    or rs_e[j] != POISON
                ):
                    errors += 1
        for j in range(REPEATS * stride, total):
            if (
                put[j] != POISON
                or slice[j] != POISON
                or rs[j] != POISON
                or slice_e[j] != POISON
                or rs_e[j] != POISON
            ):
                if errors < 8:
                    print("  GUARD hit rank", r, "word", j, flush=True)
                errors += 1
    return errors


def _run_case[
    n_pes: Int, nelems: Int
](
    dev_ctxs: DeviceContextArray[n_pes, default_qaic_accelerator()],
    label: StaticString,
) raises:
    print(
        "\n====",
        label,
        ":",
        n_pes,
        "PEs,",
        nelems,
        "elems ====",
        flush=True,
    )
    var rig = _Rig[n_pes, nelems](dev_ctxs)
    var errors = 0
    for epoch in range(EPOCHS):
        rig.upload(epoch)
        # Queued without a drain, three calls per launch: the half-slot
        # parity carries across launches as well as across the calls in one.
        rig.launch[_MODE_PUT]()
        rig.launch[_MODE_RS]()
        rig.launch[_MODE_SLICE]()
        rig.launch[_MODE_RS]()
        rig.launch[_MODE_PUT]()
        # The same two exchanges again with the ENTER round, into their own
        # buffers, so the bit-exact check covers that path.
        rig.launch[_MODE_RS, True]()
        rig.launch[_MODE_SLICE, True]()
        rig.drain()
        errors += _check(rig, epoch)
        print("  epoch", epoch, "cumulative errors", errors, flush=True)
    print(label, n_pes, "PEs:", "PASS" if errors == 0 else "FAIL", flush=True)
    assert_equal(errors, 0)


def main() raises:
    comptime if NUM_DEVICES > 4:
        var found = DeviceContext.number_of_devices(api="qaic")
        if found < NUM_DEVICES:
            raise Error(
                "test_qshmem_allreduce_rs needs "
                + String(NUM_DEVICES)
                + " devices, found "
                + String(found)
            )
    else:
        var have = qshmem_test_has_devices(
            "test_qshmem_allreduce_rs_4pe", NUM_DEVICES
        )
        if not have:
            return
    # One set of contexts for every case: a second set in one process fails
    # its first launch.
    var ctxs = qshmem_test_contexts[NUM_DEVICES]()
    # Ragged: not a multiple of n_pes * HVX_LANES, ragged last partition.
    _run_case[NUM_DEVICES, 1000](ctxs, "ragged")
    # Small: ranks past the first two own no partition.
    _run_case[NUM_DEVICES, 96](ctxs, "small")
    # The largest payload (half a slot), a multiple of every partition.
    _run_case[NUM_DEVICES, MAX_NELEMS](ctxs, "max")
    # Near the maximum (a vector less two elements): a ragged last partition.
    _run_case[NUM_DEVICES, MAX_NELEMS - HVX_LANES + 2](ctxs, "near max")
    print("\nALL CASES PASS")
