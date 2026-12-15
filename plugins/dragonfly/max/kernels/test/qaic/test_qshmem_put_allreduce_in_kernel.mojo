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
"""The push allreduce called from inside a larger kernel, at 4 and 8 ranks.

`qshmem_allreduce_put_body` has so far run inside a composite kernel only in
Gemma4's decode layer, at 2 and 4 ranks on one card. A GLM-5.3 layer composite
needs it at 8 ranks across two cards. This runs one kernel per rank whose body
calls the put body the way `gemma4_moe_layer` does: a `global_barrier`, the
collective on core 0's HVX threads only, a `global_barrier`, with the DMA/HMX
thread present in the dispatch and idle in the collective. `REPEATS`
collectives run back to back inside the launch (comptime-unrolled, as a
runtime loop around a collective body hangs), each on its own slice of the
input so that a stale landing slot from an earlier call shows up as a wrong
sum rather than a repeat of the right one.

Every result is checked three ways: against the host's sequential fp32 sum
rounded once to fp16 (the reduce order of `_ar_reduce_slots`), bit-exact
against the unfused pull allreduce (`qshmem_allreduce_1stage`) of the same
inputs, and bit-identical across ranks. Cases: one in-place collective per
launch (Gemma4's call), odd and even in-kernel repeat counts, and several
launches queued without a drain so the sequence parity carries across
launches. New data every epoch.

The timing section prices one in-kernel collective as the slope of pipelined
launch time over the in-kernel repeat count, so the launch cost cancels, and
prints the pull allreduce's pipelined per-call time from the same session for
comparison.

Pass `--pes=4` or `--pes=8` to run one configuration (default: both). Needs 8
QAIC devices for the 8-rank configuration; devices 0-3 are one card and 4-7
the other.
"""

from std.sys import argv, size_of
from std.testing import assert_equal
from std.time import perf_counter_ns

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

from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_require_pow2,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage,
    qshmem_allreduce_put_body,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, global_barrier

from qshmem_test_utils import qshmem_test_has_devices

comptime DTYPE: DType = DType.float16
comptime NELEMS: Int = 4096
"""One GLM-5.3 decode row: hidden 4096 in fp16, 8 KiB."""
comptime MAX_REPEATS: Int = 32
comptime QUEUED_LAUNCHES: Int = 3
comptime EPOCHS: Int = 3
comptime TIMING_LAUNCHES: Int = 40
comptime TIMING_ROUNDS: Int = 3
comptime PULL_TIMING_CALLS: Int = 300


@inline(.never)
def _put_allreduce_stage(
    input: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    qshmem_allreduce_put_body[DTYPE](
        input,
        output,
        data,
        tcm,
        signals,
        UInt32(NELEMS * size_of[Scalar[DTYPE]]()),
    )


@inline(.never)
def put_allreduce_kernel[
    repeats: Int,
    in_place: Bool,
    num_cores: Int,
](
    x: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`repeats` collectives, collective `k` reducing slice `k` of `x` into
    slice `k` of `output` (or back into `x` when `in_place`).

    The dispatch is every thread, as the composite's is: the collective's
    `sync_hvx_threads` needs exactly the HVX threads of core 0, and the DMA
    thread only joins the barriers.
    """
    comptime for k in range(repeats):
        global_barrier[num_cores]()
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            var src = x.unsafe_offset(k * NELEMS)
            var dst = src if in_place else output.unsafe_offset(k * NELEMS)
            _put_allreduce_stage(
                src, dst, data.as_unsafe_any_origin(), tcm, signals
            )
        global_barrier[num_cores]()


def _launch_put_allreduce[
    repeats: Int,
    in_place: Bool,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    x_ptr: MutPointer[NoneType, MutAnyOrigin],
    out_ptr: MutPointer[NoneType, MutAnyOrigin],
    rank: UInt32,
    n_ranks: UInt32,
    ctx: DeviceContext,
) raises:
    """Enqueues one rank's launch. The first call per process builds the
    shared qshmem set with a cross-rank rendezvous, so the ranks must call
    from separate threads, as `_launch_per_device` does."""
    _ar_require_pow2["put allreduce test"](Int(n_ranks))

    comptime kernel = put_allreduce_kernel[repeats, in_place, num_cores]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]

    var xb = qaic_get_jit_buffer(ctx, x_ptr)
    var ob = qaic_get_jit_buffer(ctx, out_ptr)
    comptime n_args = 5
    var payload_bytes = UInt64(repeats * NELEMS * size_of[Scalar[DTYPE]]())
    # One full descriptor set per core, the symmetric regions after the
    # tensors, as `gemv_allreduce_rank` and the layer dispatch carry them.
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


# ===-----------------------------------------------------------------------===#
# Data and host reference
# ===-----------------------------------------------------------------------===#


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
    var acc = Float32(0)
    for r in range(n_ranks):
        acc += _input_value(epoch, r, rep, i).cast[DType.float32]()
    return acc.cast[DTYPE]()


def _matches_host(got: Scalar[DTYPE], want: Scalar[DTYPE]) -> Bool:
    """The device sums in HVX fp32, which is not IEEE at the last bit: a sum
    that cancels exactly comes back as a residue near 1e-7, and one that does
    not can land one fp16 step away. The strict check is the bit-exact
    comparison against the pull allreduce, which does the same adds."""
    var g = got.cast[DType.float32]()
    var w = want.cast[DType.float32]()
    var diff = g - w if g > w else w - g
    var mag = w if w > 0 else -w
    return diff <= 1e-5 + mag * 0.0011


struct _Config[n_pes: Int](Movable):
    """The contexts and per-rank buffers of one rank count."""

    var dev_ctxs: DeviceContextArray[Self.n_pes, default_qaic_accelerator()]
    var x_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var put_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var pull_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]
    var inplace_devs: Array[DeviceBuffer[DTYPE], Self.n_pes]

    def __init__(out self) raises:
        comptime Ctx = DeviceContext[default_qaic_accelerator()]

        def make_ctx(i: Int) raises -> Ctx:
            return DeviceContext.qaic(i)

        var ctx_arr = Array[Ctx, Self.n_pes](fill_with=make_ctx)
        var dev_ctxs = DeviceContextArray[
            Self.n_pes, default_qaic_accelerator()
        ](ctx_arr^)

        def make_dev(i: Int) raises {imm dev_ctxs} -> DeviceBuffer[DTYPE]:
            return dev_ctxs[i].enqueue_create_buffer[DTYPE](
                MAX_REPEATS * NELEMS
            )

        self.x_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](fill_with=make_dev)
        self.put_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.pull_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.inplace_devs = Array[DeviceBuffer[DTYPE], Self.n_pes](
            fill_with=make_dev
        )
        self.dev_ctxs = dev_ctxs^

    def upload_inputs(self, epoch: Int) raises:
        var host = List(length=MAX_REPEATS * NELEMS, fill=Scalar[DTYPE](0))
        for r in range(Self.n_pes):
            for k in range(MAX_REPEATS):
                for i in range(NELEMS):
                    host[k * NELEMS + i] = _input_value(epoch, r, k, i)
            self.dev_ctxs[r].enqueue_copy(self.x_devs[r], host)
            # The copy reads `host` asynchronously.
            self.dev_ctxs[r].synchronize()

    def drain(self) raises:
        for r in range(Self.n_pes):
            self.dev_ctxs[r].synchronize()

    def _ptr(
        self, buf: DeviceBuffer[DTYPE], offset_elems: Int
    ) -> MutPointer[NoneType, MutAnyOrigin]:
        return (
            buf.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_offset(offset_elems)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutAnyOrigin]()
        )

    def run_pull(self, rep: Int) raises:
        comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
        var in_ptrs = Array[RawPtr, Self.n_pes](
            fill_with=lambda i: self._ptr(self.x_devs[i], rep * NELEMS)
        )
        var out_ptrs = Array[RawPtr, Self.n_pes](
            fill_with=lambda i: self._ptr(self.pull_devs[i], rep * NELEMS)
        )
        var counts = Array[Int, Self.n_pes](fill=NELEMS)
        qshmem_allreduce_1stage[DTYPE](in_ptrs, out_ptrs, counts, self.dev_ctxs)

    def launch_put[repeats: Int, in_place: Bool](self) raises:
        var n = UInt32(Self.n_pes)

        @inline(.always)
        def launch[index: Int]() raises {imm self, imm n}:
            # In place, the collective reduces the buffer it reads, so that
            # buffer is the scratch copy and never the shared input.
            var input = self.inplace_devs[index] if in_place else self.x_devs[
                index
            ]
            var output = self.inplace_devs[
                index
            ] if in_place else self.put_devs[index]
            _launch_put_allreduce[repeats, in_place](
                self._ptr(input, 0),
                self._ptr(output, 0),
                UInt32(index),
                n,
                self.dev_ctxs[index],
            )

        _launch_per_device[Self.n_pes](
            launch, self.dev_ctxs, "qshmem_put_allreduce"
        )

    def read(
        self, rank: Int, buf: DeviceBuffer[DTYPE]
    ) raises -> List[Scalar[DTYPE]]:
        # The copy moves the whole buffer, whatever the caller checks of it.
        var host = List(length=MAX_REPEATS * NELEMS, fill=Scalar[DTYPE](0))
        self.dev_ctxs[rank].enqueue_copy(host, buf)
        self.dev_ctxs[rank].synchronize()
        return host^


# ===-----------------------------------------------------------------------===#
# Correctness
# ===-----------------------------------------------------------------------===#


def _check_slices[
    n_pes: Int
](
    cfg: _Config[n_pes],
    epoch: Int,
    label: String,
    bufs: Array[DeviceBuffer[DTYPE], n_pes],
    reps: Int,
    check_pull: Bool,
) raises -> Int:
    """Counts elements of the first `reps` slices of every rank's `bufs` that
    differ from the host reference, from the pull result, or from rank 0."""
    var errors = 0
    var rank0 = cfg.read(0, bufs[0])
    for r in range(n_pes):
        var got = cfg.read(r, bufs[r])
        var pulled = cfg.read(r, cfg.pull_devs[r])
        for k in range(reps):
            for i in range(NELEMS):
                var g = got[k * NELEMS + i]
                var want = _expected_value(n_pes, epoch, k, i)
                var bad = (
                    not _matches_host(g, want) or g != rank0[k * NELEMS + i]
                )
                if check_pull:
                    bad = bad or g != pulled[k * NELEMS + i]
                if bad:
                    if errors < 8:
                        print(
                            "  MISMATCH [",
                            label,
                            "] rank",
                            r,
                            "rep",
                            k,
                            "elem",
                            i,
                            "got",
                            g,
                            "host",
                            want,
                            "pull",
                            pulled[k * NELEMS + i],
                            "rank0",
                            rank0[k * NELEMS + i],
                            flush=True,
                        )
                    errors += 1
    return errors


def _check_in_place[n_pes: Int](cfg: _Config[n_pes], epoch: Int) raises -> Int:
    """Gemma4's call: reduce slice 0 in place, from a copy of it."""
    var errors = 0
    for r in range(n_pes):
        cfg.dev_ctxs[r].enqueue_copy(cfg.inplace_devs[r], cfg.x_devs[r])
    cfg.drain()
    cfg.launch_put[1, True]()
    cfg.drain()
    errors += _check_slices(
        cfg, epoch, "in place x1", cfg.inplace_devs, 1, True
    )
    return errors


def _run_correctness[n_pes: Int](cfg: _Config[n_pes]) raises -> Int:
    var errors = 0
    for epoch in range(EPOCHS):
        cfg.upload_inputs(epoch)
        print("  epoch", epoch, "pull reference", flush=True)
        for k in range(MAX_REPEATS):
            cfg.run_pull(k)
        cfg.drain()
        print("  epoch", epoch, "in place x1", flush=True)

        errors += _check_in_place(cfg, epoch)

        print("  epoch", epoch, "x7", flush=True)
        cfg.launch_put[7, False]()
        cfg.drain()
        errors += _check_slices(cfg, epoch, "x7", cfg.put_devs, 7, True)

        print("  epoch", epoch, "x8", flush=True)
        cfg.launch_put[8, False]()
        cfg.drain()
        errors += _check_slices(cfg, epoch, "x8", cfg.put_devs, 8, True)

        print("  epoch", epoch, "x32", flush=True)
        cfg.launch_put[MAX_REPEATS, False]()
        cfg.drain()
        errors += _check_slices(
            cfg, epoch, "x32", cfg.put_devs, MAX_REPEATS, True
        )

        # Queued launches with no drain between them: the sequence parity of
        # the landing slots has to carry across launches, an odd count each.
        print("  epoch", epoch, "queued x7", flush=True)
        for _ in range(QUEUED_LAUNCHES):
            cfg.launch_put[7, False]()
        cfg.drain()
        errors += _check_slices(cfg, epoch, "queued x7", cfg.put_devs, 7, True)
        print(
            "  epoch",
            epoch,
            n_pes,
            "PEs: cumulative errors",
            errors,
            flush=True,
        )
    return errors


# ===-----------------------------------------------------------------------===#
# Timing
# ===-----------------------------------------------------------------------===#


def _pipelined_launch_us[
    n_pes: Int, repeats: Int
](cfg: _Config[n_pes]) raises -> Float64:
    cfg.drain()
    var start = perf_counter_ns()
    for _ in range(TIMING_LAUNCHES):
        cfg.launch_put[repeats, False]()
    cfg.drain()
    var elapsed = perf_counter_ns() - start
    return Float64(elapsed) / Float64(TIMING_LAUNCHES) / 1000.0


def _pull_pipelined_us[n_pes: Int](cfg: _Config[n_pes]) raises -> Float64:
    cfg.drain()
    var start = perf_counter_ns()
    for _ in range(PULL_TIMING_CALLS):
        cfg.run_pull(0)
    cfg.drain()
    var elapsed = perf_counter_ns() - start
    return Float64(elapsed) / Float64(PULL_TIMING_CALLS) / 1000.0


def _run_timing[n_pes: Int](cfg: _Config[n_pes]) raises:
    comptime short = 8
    comptime long = MAX_REPEATS
    # Warm both kernels and the host path.
    _ = _pipelined_launch_us[n_pes, short](cfg)
    _ = _pipelined_launch_us[n_pes, long](cfg)
    for round in range(TIMING_ROUNDS):
        var t_short = _pipelined_launch_us[n_pes, short](cfg)
        var t_long = _pipelined_launch_us[n_pes, long](cfg)
        var slope = (t_long - t_short) / Float64(long - short)
        var t_pull = _pull_pipelined_us(cfg)
        print(
            "PUTAR_TIMING,",
            n_pes,
            ",",
            round,
            ",launch_x",
            short,
            "_us,",
            t_short,
            ",launch_x",
            long,
            "_us,",
            t_long,
            ",in_kernel_put_us_per_allreduce,",
            slope,
            ",pull_pipelined_us_per_call,",
            t_pull,
            sep="",
            flush=True,
        )


def _run_config[n_pes: Int]() raises:
    print("\n==== in-kernel put allreduce:", n_pes, "PEs ====", flush=True)
    var cfg = _Config[n_pes]()
    var errors = _run_correctness(cfg)
    print(n_pes, "PEs correctness:", "PASS" if errors == 0 else "FAIL")
    assert_equal(errors, 0)
    _run_timing(cfg)


def main() raises:
    var run4 = True
    var run8 = True
    for arg in argv():
        if arg == "--pes=4":
            run8 = False
        elif arg == "--pes=8":
            run4 = False
    if run4 and qshmem_test_has_devices(
        "test_qshmem_put_allreduce_in_kernel", 4
    ):
        _run_config[4]()
    if run8 and qshmem_test_has_devices(
        "test_qshmem_put_allreduce_in_kernel", 8
    ):
        _run_config[8]()
    print("\nALL CASES PASS")
