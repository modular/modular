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

# mojo --target-accelerator=qaic:aic100 \
#      -I ~/modular/plugins/dragonfly/max/kernels/src \
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_qshmem_collectives_4pe.mojo
"""Correctness ladders for every qshmem collective, plus the co-queue probe.

One file and one device claim for four cases, because they share their whole
shape -- rendezvous four ranks, fill inputs, call, verify -- and differ only in
the collective under test. They also share process-global comm/SIGNAL state, so
running them together covers something no single ladder does on its own: the
1-stage and 2-stage paths reaching that state in turn, which is how a model
uses them.

Cases, in the order `main` runs them:

1. 1-stage mesh allreduce, over an epoch ladder on a group `qshmem_setup`
   built, with a second setup between the epochs, then alternating bf16 and
   fp16 calls on the same group;
2. 2-stage reduce-scatter + allgather, including a size change, empty
   partitions and an over-capacity payload the launcher has to chunk;
   then the one-launch pipelined kernel, then its two stages as separate
   calls, with work on the output between them, interleaved with full calls;
3. allgather, the same protocol without the reduction;
3b. allgather with alternating payload sizes (the PLE + logits decode pattern),
   synced and co-queued, which must issue no host drain;
4. the async co-queue probe, which reads every rank's progress marker while
   two collectives are in flight.

Inputs vary per element so a partition landed at the wrong offset changes a
checked value rather than cancelling out, and every value is a small integer
that is exact in fp16, so the comparisons are bit-exact.

Skips if fewer than 4 QAIC devices are visible. `manual` + `exclusive`: it
claims all four devices for the duration.
"""

from std.ffi import c_int, external_call
from std.sys.defines import get_defined_int
from std.testing import assert_equal

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.target import is_aic200

from builtin_kernels.qaic.qshmem_allreduce import (
    qshmem_2stage_slice,
    qshmem_allgather,
    qshmem_allgather_2stage,
    qshmem_allreduce_1stage,
    qshmem_allreduce_2stage,
    qshmem_allreduce_read_progress,
    qshmem_drain_count,
    qshmem_reduce_scatter_2stage,
    _qshmem_ready_set,
)
from builtin_kernels.qaic.qshmem_setup import qshmem_setup

from qshmem_test_utils import qshmem_test_contexts, qshmem_test_ptrs

comptime NUM_DEVICES: Int = get_defined_int["QSHMEM_TEST_PES", 4]()
"""Ranks; 4 by default, 8 under `-D QSHMEM_TEST_PES=8` (the `_8pe` target)."""
comptime DTYPE: DType = DType.float16

# ===-----------------------------------------------------------------------===#
# Case: allreduce 1stage
# ===-----------------------------------------------------------------------===#
#
# Device correctness test for the qshmem-based 1-stage allreduce.
#
# Drives `qshmem_allreduce_1stage` (`qaic.qshmem_allreduce`) the same way
# `DistributedAllReduceSum.execute` (`qaic.allreduce`) does below its size
# threshold: one call with a real 4-device `DeviceContextArray`, one
# input/output buffer per device. `qshmem_allreduce_1stage` fans out the
# per-device work itself via `_launch_per_device`'s `StaticForkJoin`, so unlike the
# QCCL/TP tests under `qaic_plugin/test` (which drive one pthread per rank
# because they call `qshmem`/`qccl` rank setup directly), this test stays
# single-threaded -- the 4 `DeviceContext`s are just constructed serially up
# front and handed to the array.
#
# Runs the call twice with distinct per-rank patterns (two epochs) to exercise
# the `read_done` overwrite-safety gating described in `qshmem_allreduce.mojo`:
# epoch 2 can't start pulling a peer's DATA buffer until that peer has heard
# back that every other peer finished reading its epoch-1 contribution.
#
# Skips if fewer than 4 QAIC devices are visible.


comptime _AR1_NUM_ELEMENTS: Int = 64


def _ar1_run_epoch[
    push: Bool = False, dtype: DType = DTYPE
](
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    in_devs: Array[DeviceBuffer[dtype], NUM_DEVICES],
    out_devs: Array[DeviceBuffer[dtype], NUM_DEVICES],
    in_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], NUM_DEVICES],
    out_ptrs: Array[MutPointer[NoneType, MutAnyOrigin], NUM_DEVICES],
    counts: Array[Int, NUM_DEVICES],
    host_buf: MutPointer[Scalar[dtype], _],
    bases: Array[Int, NUM_DEVICES],
) raises -> Int:
    """Uploads `bases[i]` (broadcast across all elements) as rank i's
    contribution, runs the allreduce, and returns the mismatch count across
    every rank's output vs. the elementwise sum of `bases`.
    """
    var expected_sum = 0
    for i in range(NUM_DEVICES):
        expected_sum += bases[i]
    var expected = Scalar[dtype](expected_sum)

    for i in range(NUM_DEVICES):
        for j in range(_AR1_NUM_ELEMENTS):
            host_buf.unsafe_offset(j)[] = Scalar[dtype](bases[i])
        dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    try:
        qshmem_allreduce_1stage[dtype, push=push](
            in_ptrs, out_ptrs, counts, dev_ctxs
        )
    except e:
        # A hang/timeout on real hardware surfaces here as a raised error
        # (see qshmem_allreduce.mojo's `QAICDeviceContext::waitForSubmitNumber`
        # note). Deliberately NOT calling `qshmem_allreduce_read_progress`
        # here: the underlying `qaic_copy_jit_buffer` readback is a blocking
        # SDK call with no timeout, and once a device is wedged from this
        # same error it never returns -- it doesn't raise, so nothing on the
        # Mojo side can catch or bound it. Calling it turned a ~5s fast-fail
        # into a 900s bazel-timeout stall with no progress data to show for
        # it. Re-raise immediately instead; use `qshmem_allreduce_read_progress`
        # manually, standalone, only against a fresh (non-poisoned) device set.
        print("  qshmem_allreduce_1stage raised:", e)
        raise e

    var errors = 0
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()
        dev_ctxs[i].enqueue_copy(host_buf, out_devs[i])
        dev_ctxs[i].synchronize()
        for j in range(_AR1_NUM_ELEMENTS):
            if host_buf.unsafe_offset(j)[] != expected:
                if errors < 5:
                    print(
                        "  MISMATCH device",
                        i,
                        "elem",
                        j,
                        "got",
                        host_buf.unsafe_offset(j)[],
                        "expected",
                        expected,
                    )
                errors += 1
    return errors


def _case_allreduce_1stage() raises:
    print(
        "\n==== qshmem allreduce_1stage: ", NUM_DEVICES, "-PE correctness ===="
    )

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AR1_NUM_ELEMENTS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)

    var in_ptrs = qshmem_test_ptrs(in_devs)
    var out_ptrs = qshmem_test_ptrs(out_devs)
    var counts = Array[Int, NUM_DEVICES](fill=_AR1_NUM_ELEMENTS)

    var host_buf = List(length=_AR1_NUM_ELEMENTS, fill=Scalar[DTYPE](0))

    qshmem_setup(dev_ctxs)
    var bases1 = Array[Int, NUM_DEVICES](fill_with=lambda i: i + 1)
    var errors = _ar1_run_epoch(
        dev_ctxs,
        in_devs,
        out_devs,
        in_ptrs,
        out_ptrs,
        counts,
        host_buf.unsafe_ptr(),
        bases1,
    )

    # Epoch 2 reuses the same DATA buffers with a different pattern -- this
    # exercises `read_done` gating (epoch 2 rank r must wait for every peer
    # to finish reading rank r's epoch-1 contribution before overwriting it).
    # A second setup finds the group built and must not reset its counters.
    var set = _qshmem_ready_set(
        UInt32(NUM_DEVICES), Int(dev_ctxs[0].device().id)
    ).value()
    var data_bufs = Array[Int, NUM_DEVICES](fill=0)
    var signal_bufs = Array[Int, NUM_DEVICES](fill=0)
    for i in range(NUM_DEVICES):
        data_bufs[i] = Int(set[].data_bufs[i])
        signal_bufs[i] = Int(set[].signal_bufs[i])
    qshmem_setup(dev_ctxs)
    var again = _qshmem_ready_set(
        UInt32(NUM_DEVICES), Int(dev_ctxs[0].device().id)
    ).value()
    assert_equal(Int(again), Int(set))
    for i in range(NUM_DEVICES):
        assert_equal(Int(again[].data_bufs[i]), data_bufs[i])
        assert_equal(Int(again[].signal_bufs[i]), signal_bufs[i])
    var bases2 = Array[Int, NUM_DEVICES](
        fill_with=lambda i: NUM_DEVICES + i + 1
    )
    errors += _ar1_run_epoch(
        dev_ctxs,
        in_devs,
        out_devs,
        in_ptrs,
        out_ptrs,
        counts,
        host_buf.unsafe_ptr(),
        bases2,
    )

    var verdict = "PASS" if errors == 0 else "FAIL"
    print(
        "qshmem allreduce_1stage",
        NUM_DEVICES,
        "-PE:",
        verdict,
        "(errors =",
        errors,
        ")",
    )
    assert_equal(errors, 0)
    _check_allreduce_mixed_dtypes(dev_ctxs)


def _ar1_dtype_epoch[
    dtype: DType
](
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    base: Int,
) raises -> Int:
    """Runs one 1-stage epoch in `dtype` on fresh buffers and returns its
    mismatch count."""

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[dtype]:
        return dev_ctxs[i].enqueue_create_buffer[dtype](_AR1_NUM_ELEMENTS)

    var in_devs = Array[DeviceBuffer[dtype], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[dtype], NUM_DEVICES](fill_with=make_dev)
    var in_ptrs = qshmem_test_ptrs(in_devs)
    var out_ptrs = qshmem_test_ptrs(out_devs)
    var counts = Array[Int, NUM_DEVICES](fill=_AR1_NUM_ELEMENTS)
    var host_buf = List(length=_AR1_NUM_ELEMENTS, fill=Scalar[dtype](0))
    var bases = Array[Int, NUM_DEVICES](fill_with=lambda i: base + i)
    return _ar1_run_epoch[dtype=dtype](
        dev_ctxs,
        in_devs,
        out_devs,
        in_ptrs,
        out_ptrs,
        counts,
        host_buf.unsafe_ptr(),
        bases,
    )


def _check_allreduce_mixed_dtypes(
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
) raises:
    """Alternates bf16 and fp16 1-stage allreduces on the group that the fp16
    ladder built: one set serves every dtype, whichever came first."""
    var errors = 0
    for epoch in range(2):
        errors += _ar1_dtype_epoch[DType.bfloat16](dev_ctxs, 3 * epoch + 1)
        errors += _ar1_dtype_epoch[DType.float16](dev_ctxs, 3 * epoch + 2)
    print("qshmem allreduce_1stage bf16/fp16: errors =", errors)
    assert_equal(errors, 0)


# ===-----------------------------------------------------------------------===#
# Case: allreduce 2stage
# ===-----------------------------------------------------------------------===#
#
# Correctness ladder for the 2-stage (reduce-scatter + allgather) allreduce.
#
# Four calls over the same buffers and state:
#
# 1. gemma4's real 16-token prefill-chunk payload (16 x 5376 fp16 elements,
#    ~168 KiB -- past the 1-stage cap, the size this path exists for);
# 2. the same size again (epoch reuse: the device-maintained sequence and the
#    handshake slots must survive a repeat with no re-init);
# 3. 100 elements (a size CHANGE, plus short/empty partitions: at 4 ranks the
#    HVX-aligned partition is 64 elements, so rank 0 holds 64, rank 1 holds 36,
#    and ranks 2-3 hold nothing -- their gets are skipped while the handshake
#    still runs);
# 4. 2,600,000 elements -- PAST the slot capacity
#    (`QSHMEM_ALLREDUCE_2STAGE_MAX_ELEMS`, 2,097,152), so the launcher chunks
#    the call into two chained collectives (full slot + 502,848-element tail).
#    The per-element pattern spans the chunk boundary, so a mis-offset chunk
#    cannot cancel out. Keep this size above the cap if the cap ever moves,
#    or this case silently stops covering the chunked path.
#
# Inputs vary per element (`base + (element % 7)`) so a partition or chunk
# landed at the wrong offset changes the checked value rather than canceling
# out. The period is 7 rather than a power of two on purpose: every chunk and
# partition size here is a multiple of 8, so an 8-periodic pattern shifted by a
# whole chunk or partition lands back on itself and the error reads as correct.
# 7 divides neither, so those offsets are visible. All values are small
# integers, exact in fp16, so comparisons are bit-exact.
#
# Skips if fewer than 4 QAIC devices are visible.


comptime _AR2_MAX_ELEMENTS: Int = 2600000


def _ar2_run_once[
    pipe_pieces: Int = 0, push: Bool = False
](
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    mut in_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    mut out_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    host_buf: MutPointer[Scalar[DTYPE], _],
    nelems: Int,
    in_place: Bool = False,
) raises -> Int:
    var in_ptrs = qshmem_test_ptrs(in_devs)
    var out_ptrs = in_ptrs.copy() if in_place else qshmem_test_ptrs(out_devs)
    var counts = Array[Int, NUM_DEVICES](fill=nelems)
    for i in range(NUM_DEVICES):
        for j in range(nelems):
            host_buf.unsafe_offset(j)[] = Scalar[DTYPE]((i + 1) + (j % 7))
        dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    qshmem_allreduce_2stage[DTYPE, pipe_pieces=pipe_pieces, push=push](
        in_ptrs, out_ptrs, counts, dev_ctxs
    )

    # Sum over ranks of (rank+1) is n(n+1)/2; the element-varying term
    # contributes NUM_DEVICES * (j % 7). Small integers, exact in fp16.
    var errors = 0
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()
        if in_place:
            dev_ctxs[i].enqueue_copy(host_buf, in_devs[i])
        else:
            dev_ctxs[i].enqueue_copy(host_buf, out_devs[i])
        dev_ctxs[i].synchronize()
        for j in range(nelems):
            var expected = Scalar[DTYPE](
                NUM_DEVICES * (NUM_DEVICES + 1) // 2 + NUM_DEVICES * (j % 7)
            )
            if host_buf.unsafe_offset(j)[] != expected:
                errors += 1
    return errors


def _case_allreduce_2stage() raises:
    print("\n==== qshmem allreduce_2stage: ", NUM_DEVICES, "-PE ladder ====")

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AR2_MAX_ELEMENTS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var host_buf = List(length=_AR2_MAX_ELEMENTS, fill=Scalar[DTYPE](0))

    var sizes: Array[Int, 4] = [16 * 5376, 16 * 5376, 100, _AR2_MAX_ELEMENTS]
    for step in range(4):
        var nelems = sizes[step]
        print("  call", step + 1, "of 4:", nelems, "elements...")
        var errors = _ar2_run_once(
            dev_ctxs, in_devs, out_devs, host_buf.unsafe_ptr(), nelems
        )
        print("    errors:", errors)
        assert_equal(errors, 0)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: allreduce 2stage, pipelined
# ===-----------------------------------------------------------------------===#
#
# The one-launch pipelined kernel (`pipe_pieces`) over the same buffers and
# state as the chain:
#
# 1. the slot capacity exactly (one chunk, cut into pieces);
# 2. 17 elements past it (two chunks, the second shorter than one piece);
# 3. 2,400,003 elements (three equal odd chunks no partition divides);
# 4. 6,291,457 elements (four chunks, the last one element, so both slot sets
#    are reused and most partitions of the last chunk are empty);
# 5. chain, then pipelined, at one size, so the two kernels share the header
#    sequence and the signal words in both orders;
# 6. in place, with the input as output.


comptime _AR2P_MAX_ELEMENTS: Int = 6291457


def _case_allreduce_2stage_pipe() raises:
    print("\n==== qshmem allreduce_2stage pipe: ", NUM_DEVICES, "-PE ====")

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AR2P_MAX_ELEMENTS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var host_buf = List(length=_AR2P_MAX_ELEMENTS, fill=Scalar[DTYPE](0))
    var host = host_buf.unsafe_ptr()

    var sizes: Array[Int, 4] = [2097152, 2097169, 2400003, _AR2P_MAX_ELEMENTS]
    for step in range(4):
        print("  pipe:", sizes[step], "elements...")
        var errors = _ar2_run_once[pipe_pieces=2](
            dev_ctxs, in_devs, out_devs, host, sizes[step]
        )
        print("    errors:", errors)
        assert_equal(errors, 0)

    print("  chain then pipe: 2400003 elements...")
    var errors = _ar2_run_once(dev_ctxs, in_devs, out_devs, host, 2400003)
    errors += _ar2_run_once[pipe_pieces=2](
        dev_ctxs, in_devs, out_devs, host, 2400003
    )
    print("    errors:", errors)
    assert_equal(errors, 0)

    print("  pipe in place: 2400003 elements...")
    errors = _ar2_run_once[pipe_pieces=2](
        dev_ctxs, in_devs, out_devs, host, 2400003, in_place=True
    )
    print("    errors:", errors)
    assert_equal(errors, 0)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: allreduce 2stage, put
# ===-----------------------------------------------------------------------===#
#
# The put kernel (`push=True`), aic200 only, over the same buffers and state
# as the get kernel:
#
# 1. a decode-sized payload, a tiny one, and the slot capacity exactly;
# 2. past one slot, so the host chains two put launches;
# 3. get, then put, then get at one size, so the two kernels share the header
#    sequence and the signal words in both orders;
# 4. in place, with the input as output.


def _case_allreduce_2stage_put() raises:
    print("\n==== qshmem allreduce_2stage put: ", NUM_DEVICES, "-PE ====")

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AR2_MAX_ELEMENTS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var host_buf = List(length=_AR2_MAX_ELEMENTS, fill=Scalar[DTYPE](0))
    var host = host_buf.unsafe_ptr()

    var sizes: Array[Int, 4] = [16 * 5376, 100, 2097152, _AR2_MAX_ELEMENTS]
    for step in range(4):
        print("  put:", sizes[step], "elements...")
        var errors = _ar2_run_once[push=True](
            dev_ctxs, in_devs, out_devs, host, sizes[step]
        )
        print("    errors:", errors)
        assert_equal(errors, 0)

    print("  get, put, get: 16 * 5376 elements...")
    var errors = _ar2_run_once(dev_ctxs, in_devs, out_devs, host, 16 * 5376)
    errors += _ar2_run_once[push=True](
        dev_ctxs, in_devs, out_devs, host, 16 * 5376
    )
    errors += _ar2_run_once(dev_ctxs, in_devs, out_devs, host, 16 * 5376)
    print("    errors:", errors)
    assert_equal(errors, 0)

    print("  put in place: 16 * 5376 elements...")
    errors = _ar2_run_once[push=True](
        dev_ctxs, in_devs, out_devs, host, 16 * 5376, in_place=True
    )
    print("    errors:", errors)
    assert_equal(errors, 0)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: allreduce 2stage, put, pipelined
# ===-----------------------------------------------------------------------===#
#
# The double-buffered put kernel (`pipe_pieces` with `push=True`), aic200
# only, at the pipe case's sizes:
#
# 1. one chunk, two chunks with a short second, three odd chunks, and four
#    chunks with a one-element last;
# 2. get pipe, then put pipe, at one size, so the two kernels share the
#    header sequence and the signal words;
# 3. in place, with the input as output.


def _case_allreduce_2stage_put_pipe() raises:
    print("\n==== qshmem allreduce_2stage put pipe: ", NUM_DEVICES, "-PE ====")

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AR2P_MAX_ELEMENTS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var host_buf = List(length=_AR2P_MAX_ELEMENTS, fill=Scalar[DTYPE](0))
    var host = host_buf.unsafe_ptr()

    var sizes: Array[Int, 4] = [2097152, 2097169, 2400003, _AR2P_MAX_ELEMENTS]
    for step in range(4):
        print("  put pipe:", sizes[step], "elements...")
        var errors = _ar2_run_once[pipe_pieces=2, push=True](
            dev_ctxs, in_devs, out_devs, host, sizes[step]
        )
        print("    errors:", errors)
        assert_equal(errors, 0)

    print("  pipe then put pipe: 2400003 elements...")
    var errors = _ar2_run_once[pipe_pieces=2](
        dev_ctxs, in_devs, out_devs, host, 2400003
    )
    errors += _ar2_run_once[pipe_pieces=2, push=True](
        dev_ctxs, in_devs, out_devs, host, 2400003
    )
    print("    errors:", errors)
    assert_equal(errors, 0)

    print("  put pipe in place: 2400003 elements...")
    errors = _ar2_run_once[pipe_pieces=2, push=True](
        dev_ctxs, in_devs, out_devs, host, 2400003, in_place=True
    )
    print("    errors:", errors)
    assert_equal(errors, 0)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: 2-stage reduce-scatter and allgather, run apart
# ===-----------------------------------------------------------------------===#
#
# The hierarchical allreduce runs the 2-stage kernel's two stages as separate
# calls with another collective between them. Each size runs the pair as that
# route does, with the in-between work played by the host:
#
# 1. reduce-scatter: rank `r`'s slice of its output must hold the sum, and
#    nothing else of the output may change (it is pre-filled with a sentinel);
# 2. the host adds one to every rank's slice, in the output, which only an
#    allgather that publishes from the output (not from a copy the
#    reduce-scatter left in the DATA buffer) passes on;
# 3. allgather: every output must hold the sums plus one, everywhere;
# 4. a full 2-stage call, then the pair again at a different size, so the three
#    kinds of call share one sequence and the signal words.
#
# Sizes: gemma4's prefill payload, 100 elements (rank 0 holds 64, rank 1 holds
# 36, the rest nothing), an odd count, the slot capacity exactly, and a prime
# count above 1M, none of which an even partition divides.


comptime _SPLIT_SENTINEL: Int = 99


def _split_run_once(
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    mut in_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    mut out_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    host_buf: MutPointer[Scalar[DTYPE], _],
    nelems: Int,
) raises -> Int:
    var in_ptrs = qshmem_test_ptrs(in_devs)
    var out_ptrs = qshmem_test_ptrs(out_devs)
    var counts = Array[Int, NUM_DEVICES](fill=nelems)
    for i in range(NUM_DEVICES):
        for j in range(nelems):
            host_buf.unsafe_offset(j)[] = Scalar[DTYPE]((i + 1) + (j % 7))
        dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
        for j in range(nelems):
            host_buf.unsafe_offset(j)[] = Scalar[DTYPE](_SPLIT_SENTINEL)
        dev_ctxs[i].enqueue_copy(out_devs[i], host_buf)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    qshmem_reduce_scatter_2stage[DTYPE](in_ptrs, out_ptrs, counts, dev_ctxs)

    var errors = 0
    for i in range(NUM_DEVICES):
        var start, count = qshmem_2stage_slice(nelems, NUM_DEVICES, i)
        dev_ctxs[i].synchronize()
        dev_ctxs[i].enqueue_copy(host_buf, out_devs[i])
        dev_ctxs[i].synchronize()
        for j in range(nelems):
            var expected = Scalar[DTYPE](_SPLIT_SENTINEL)
            if j >= start and j < start + count:
                expected = Scalar[DTYPE](
                    NUM_DEVICES * (NUM_DEVICES + 1) // 2 + NUM_DEVICES * (j % 7)
                )
            if host_buf.unsafe_offset(j)[] != expected:
                errors += 1
            if j >= start and j < start + count:
                host_buf.unsafe_offset(j)[] = expected + 1
        dev_ctxs[i].enqueue_copy(out_devs[i], host_buf)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    qshmem_allgather_2stage[DTYPE](out_ptrs, counts, dev_ctxs)

    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()
        dev_ctxs[i].enqueue_copy(host_buf, out_devs[i])
        dev_ctxs[i].synchronize()
        for j in range(nelems):
            var expected = Scalar[DTYPE](
                NUM_DEVICES * (NUM_DEVICES + 1) // 2 + NUM_DEVICES * (j % 7) + 1
            )
            if host_buf.unsafe_offset(j)[] != expected:
                errors += 1
    return errors


def _case_two_stage_split() raises:
    print("\n==== qshmem 2-stage reduce-scatter + allgather ====")

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()
    comptime max_elems = 2097152

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](max_elems)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var host_buf = List(length=max_elems, fill=Scalar[DTYPE](0))

    var sizes: Array[Int, 6] = [
        16 * 5376,
        100,
        70001,
        max_elems,
        1000003,
        100,
    ]
    for step in range(6):
        var nelems = sizes[step]
        print("  pair", step + 1, "of 6:", nelems, "elements...")
        var errors = _split_run_once(
            dev_ctxs, in_devs, out_devs, host_buf.unsafe_ptr(), nelems
        )
        print("    errors:", errors)
        assert_equal(errors, 0)
        # A full call between pairs, over the same buffers.
        errors = _ar2_run_once(
            dev_ctxs, in_devs, out_devs, host_buf.unsafe_ptr(), nelems
        )
        print("    full call errors:", errors)
        assert_equal(errors, 0)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: allgather
# ===-----------------------------------------------------------------------===#
#
# Correctness ladder for the device-side qshmem allgather.
#
# Four calls over the same buffers and state, mirroring the
# `mo.distributed.allgather` contract (device `i` receives rank `r`'s
# contribution in its own discrete output buffer `i*n + r`):
#
# 1. a vocab/4 logits shard (65,536 fp16 elements, 128 KiB -- the payload the
#    path exists for: host-side sampling's logits gather);
# 2. the same size again (epoch reuse);
# 3. 100 elements (size change);
# 4. 100,000 elements -- past the slot capacity (65,536), so the launcher
#    chunks the gather into two chained calls landing at consecutive offsets
#    of every output buffer.
#
# Each rank's input varies per element and encodes the rank
# (`(rank+1) * 16 + (element % 8)`), so a contribution landed in the wrong
# output buffer or at the wrong offset changes the checked value. All values
# are small integers, exact in fp16.
#
# Skips if fewer than 4 QAIC devices are visible.


comptime _AG_MAX_ELEMENTS: Int = 100000


def _ag_run_once(
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    mut in_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    mut out_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES * NUM_DEVICES],
    host_buf: MutPointer[Scalar[DTYPE], _],
    nelems: Int,
) raises -> Int:
    var in_ptrs = qshmem_test_ptrs(in_devs)
    var counts = Array[Int, NUM_DEVICES](fill=nelems)
    for i in range(NUM_DEVICES):
        for j in range(nelems):
            host_buf.unsafe_offset(j)[] = Scalar[DTYPE]((i + 1) * 16 + (j % 8))
        dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var out_ptrs = Array[RawPtr, NUM_DEVICES * NUM_DEVICES](
        fill_with=lambda i {ref}: out_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    qshmem_allgather[DTYPE](in_ptrs, out_ptrs, counts, dev_ctxs)

    var errors = 0
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()
        for r in range(NUM_DEVICES):
            dev_ctxs[i].enqueue_copy(host_buf, out_devs[i * NUM_DEVICES + r])
            dev_ctxs[i].synchronize()
            for j in range(nelems):
                var expected = Scalar[DTYPE]((r + 1) * 16 + (j % 8))
                if host_buf.unsafe_offset(j)[] != expected:
                    errors += 1
    return errors


def _case_allgather() raises:
    print("\n==== qshmem allgather: ", NUM_DEVICES, "-PE ladder ====")

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_in_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AG_MAX_ELEMENTS)

    # Element `i` of `out_devs` lives on device `i // NUM_DEVICES`.
    def make_out_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i // NUM_DEVICES].enqueue_create_buffer[DTYPE](
            _AG_MAX_ELEMENTS
        )

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_in_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES * NUM_DEVICES](
        fill_with=make_out_dev
    )
    var host_buf = List(length=_AG_MAX_ELEMENTS, fill=Scalar[DTYPE](0))

    var sizes: Array[Int, 4] = [65536, 65536, 100, _AG_MAX_ELEMENTS]
    for step in range(4):
        var nelems = sizes[step]
        print("  call", step + 1, "of 4:", nelems, "elements...")
        var errors = _ag_run_once(
            dev_ctxs, in_devs, out_devs, host_buf.unsafe_ptr(), nelems
        )
        print("    errors:", errors)
        assert_equal(errors, 0)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: allgather, alternating sizes
# ===-----------------------------------------------------------------------===#

# Payload size rides as an inline kernel scalar, so alternating sizes (PLE row,
# logits shard) must not drain the host: synced calls, then back-to-back queued.


comptime _AGA_SMALL: Int = 320
comptime _AGA_LARGE: Int = 63488


def _aga_value(rank: Int, j: Int, salt: Int) -> Scalar[DTYPE]:
    return Scalar[DTYPE]((rank + 1) * 16 + (j % 8) + salt)


def _aga_fill(
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    mut in_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES],
    host_buf: MutPointer[Scalar[DTYPE], _],
    nelems: Int,
    salt: Int,
) raises:
    for i in range(NUM_DEVICES):
        for j in range(nelems):
            host_buf.unsafe_offset(j)[] = _aga_value(i, j, salt)
        dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
        dev_ctxs[i].synchronize()


def _aga_check(
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    mut out_devs: Array[DeviceBuffer[DTYPE], NUM_DEVICES * NUM_DEVICES],
    host_buf: MutPointer[Scalar[DTYPE], _],
    nelems: Int,
    salt: Int,
) raises -> Int:
    var errors = 0
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()
        for r in range(NUM_DEVICES):
            dev_ctxs[i].enqueue_copy(host_buf, out_devs[i * NUM_DEVICES + r])
            dev_ctxs[i].synchronize()
            for j in range(nelems):
                if host_buf.unsafe_offset(j)[] != _aga_value(r, j, salt):
                    errors += 1
    return errors


def _aga_drains() -> Array[Int, NUM_DEVICES]:
    var d = Array[Int, NUM_DEVICES](fill=0)
    for i in range(NUM_DEVICES):
        d[i] = qshmem_drain_count(NUM_DEVICES, 0, i)
    return d^


def _aga_assert_no_drains(before: Array[Int, NUM_DEVICES]) raises:
    for i in range(NUM_DEVICES):
        var delta = qshmem_drain_count(NUM_DEVICES, 0, i) - before[i]
        print("    rank", i, "host drains:", delta)
        assert_equal(delta, 0)


def _case_allgather_alternating() raises:
    print(
        "\n==== qshmem allgather: ",
        NUM_DEVICES,
        "-PE alternating sizes ====",
    )

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_in_s(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AGA_SMALL)

    def make_in_l(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AGA_LARGE)

    # Element `i` of `out_s` and `out_l` lives on device `i // NUM_DEVICES`.
    def make_out_s(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i // NUM_DEVICES].enqueue_create_buffer[DTYPE](
            _AGA_SMALL
        )

    def make_out_l(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i // NUM_DEVICES].enqueue_create_buffer[DTYPE](
            _AGA_LARGE
        )

    var in_s = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_in_s)
    var in_l = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_in_l)
    var out_s = Array[DeviceBuffer[DTYPE], NUM_DEVICES * NUM_DEVICES](
        fill_with=make_out_s
    )
    var out_l = Array[DeviceBuffer[DTYPE], NUM_DEVICES * NUM_DEVICES](
        fill_with=make_out_l
    )
    var host_buf = List(length=_AGA_LARGE, fill=Scalar[DTYPE](0))

    var in_s_ptrs = qshmem_test_ptrs(in_s)
    var in_l_ptrs = qshmem_test_ptrs(in_l)
    var out_s_ptrs = qshmem_test_ptrs(out_s)
    var out_l_ptrs = qshmem_test_ptrs(out_l)
    var counts_s = Array[Int, NUM_DEVICES](fill=_AGA_SMALL)
    var counts_l = Array[Int, NUM_DEVICES](fill=_AGA_LARGE)

    _aga_fill(dev_ctxs, in_s, host_buf.unsafe_ptr(), _AGA_SMALL, 0)
    _aga_fill(dev_ctxs, in_l, host_buf.unsafe_ptr(), _AGA_LARGE, 3)

    # The first call builds the set; drains are counted from there on.
    qshmem_allgather[DTYPE](in_s_ptrs, out_s_ptrs, counts_s, dev_ctxs)
    assert_equal(
        _aga_check(dev_ctxs, out_s, host_buf.unsafe_ptr(), _AGA_SMALL, 0), 0
    )

    print(
        "  phase 1: six synced calls, alternating",
        _AGA_LARGE,
        "/",
        _AGA_SMALL,
    )
    var before = _aga_drains()
    for step in range(6):
        var errors: Int
        if step % 2 == 0:
            qshmem_allgather[DTYPE](in_l_ptrs, out_l_ptrs, counts_l, dev_ctxs)
            errors = _aga_check(
                dev_ctxs, out_l, host_buf.unsafe_ptr(), _AGA_LARGE, 3
            )
        else:
            qshmem_allgather[DTYPE](in_s_ptrs, out_s_ptrs, counts_s, dev_ctxs)
            errors = _aga_check(
                dev_ctxs, out_s, host_buf.unsafe_ptr(), _AGA_SMALL, 0
            )
        print("    call", step + 1, "errors:", errors)
        assert_equal(errors, 0)
    _aga_assert_no_drains(before)

    print("  phase 2: small, large, small, large co-queued")
    _aga_fill(dev_ctxs, in_s, host_buf.unsafe_ptr(), _AGA_SMALL, 1)
    _aga_fill(dev_ctxs, in_l, host_buf.unsafe_ptr(), _AGA_LARGE, 2)
    before = _aga_drains()
    for _ in range(2):
        qshmem_allgather[DTYPE](in_s_ptrs, out_s_ptrs, counts_s, dev_ctxs)
        qshmem_allgather[DTYPE](in_l_ptrs, out_l_ptrs, counts_l, dev_ctxs)
    var errors_s = _aga_check(
        dev_ctxs, out_s, host_buf.unsafe_ptr(), _AGA_SMALL, 1
    )
    var errors_l = _aga_check(
        dev_ctxs, out_l, host_buf.unsafe_ptr(), _AGA_LARGE, 2
    )
    print("    errors small:", errors_s, "large:", errors_l)
    assert_equal(errors_s, 0)
    assert_equal(errors_l, 0)
    _aga_assert_no_drains(before)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: async overlap
# ===-----------------------------------------------------------------------===#
#
# Async-overlap probe for the qshmem allreduce.
#
# With the collective enqueued asynchronously, consecutive collectives can
# overlap across ranks on device (rank A in call N+1 while rank B is still in
# call N) — the regime the old blocking launch never allowed, and where the
# graph-context K=2 chain deadlocks (all four ranks' kernels operator-timeout
# together). This probe reproduces that at kernel level: submit TWO allreduce
# calls back-to-back with no drain in between, sleep 3s (under the ~10s
# operator timeout), then read every rank's DATA header — the device-side
# call counter (word 0) and the kernel progress marker (word 2) — via a
# read-only host copy while the kernels are still live. The four progress
# codes name exactly which handshake phase each rank is stuck in
# (see the `_AR_PROGRESS_*` constants in `qshmem_allreduce.mojo`).
#
# Co-queueing two collectives used to deadlock regardless of buffers or
# gating -- plain co-queue, disjoint DATA lanes, and a semaphore-gated second
# batch all wedged identically, so the poisoning happened at submit time and
# a pre-submit drain was unavoidable. The 2026-08-24 drop makes a queued
# collective inert until it executes, which is what licenses the launcher's
# drain-free default.
#
# Submits call 2 with `pre_drain=False` so each new runtime drop re-tests the
# regime rather than inheriting the assumption.
#
# Skips if fewer than 4 QAIC devices are visible.


comptime _OVL_NUM_ELEMENTS: Int = 5376


def _case_async_overlap() raises:
    print(
        "\n==== qshmem allreduce: async overlap probe (2 calls, no drain) ===="
    )

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_OVL_NUM_ELEMENTS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)

    var in_ptrs = qshmem_test_ptrs(in_devs)
    var out_ptrs = qshmem_test_ptrs(out_devs)
    var counts = Array[Int, NUM_DEVICES](fill=_OVL_NUM_ELEMENTS)
    var host_buf = List(length=_OVL_NUM_ELEMENTS, fill=Scalar[DTYPE](0))
    for i in range(NUM_DEVICES):
        for j in range(_OVL_NUM_ELEMENTS):
            host_buf[j] = Scalar[DTYPE](i + 1)
        dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    print("  submitting call 1 (async)...")
    qshmem_allreduce_1stage[DTYPE](in_ptrs, out_ptrs, counts, dev_ctxs)
    print("  submitting call 2 (async, no pre-submit drain: co-queued)...")
    qshmem_allreduce_1stage[DTYPE, pre_drain=False](
        in_ptrs, out_ptrs, counts, dev_ctxs
    )

    print("  sleeping 3s, then peeking progress markers mid-flight...")
    _ = external_call["sleep", c_int](3)
    var progress = qshmem_allreduce_read_progress[NUM_DEVICES](dev_ctxs)
    for i in range(NUM_DEVICES):
        print("  rank", i, "progress marker:", progress[i])

    print("  draining (expected to raise if deadlocked)...")
    var failed = False
    for i in range(NUM_DEVICES):
        try:
            dev_ctxs[i].synchronize()
        except e:
            failed = True
            print("  rank", i, "drain raised:", e)
    if failed:
        raise Error("async overlap deadlocked; see progress markers above")

    var expected = Scalar[DTYPE](NUM_DEVICES * (NUM_DEVICES + 1) // 2)
    var errors = 0
    for i in range(NUM_DEVICES):
        dev_ctxs[i].enqueue_copy(host_buf, out_devs[i])
        dev_ctxs[i].synchronize()
        for j in range(_OVL_NUM_ELEMENTS):
            if host_buf[j] != expected:
                errors += 1
    print("  overlap run verified: errors =", errors)
    if errors != 0:
        raise Error("async overlap produced wrong results")
    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: mid-buffer offsets, at the model's decode shape
# ===-----------------------------------------------------------------------===#
#
# Every case above hands the collective whole device buffers, so the launcher
# sees descriptor offset 0. The model never does: a decode-step allreduce
# arrives as a slice of a pooled allocation, and the offsets vary run to run.
# gemma4 TP=4 decode is 5376 fp16 elements per rank at a non-zero offset in
# both the input and the output, so that is what this runs -- repeatedly,
# since anything offset-dependent here has shown up intermittently rather
# than every call.

comptime _OFF_NELEMS: Int = 5376
comptime _OFF_SLOTS: Int = 3
comptime _OFF_REPS: Int = 24


def _case_offset_payload() raises:
    print("\n==== qshmem 1-stage: mid-buffer offsets at decode shape ====")

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    # Each rank's buffers hold `_OFF_SLOTS` payloads; the collective is handed
    # the middle one, so its descriptor offset is a whole payload in.
    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](
            _OFF_NELEMS * _OFF_SLOTS
        )

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var host_buf = List(length=_OFF_NELEMS * _OFF_SLOTS, fill=Scalar[DTYPE](0))

    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var in_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: in_devs[i]
        .unsafe_ptr()
        .unsafe_offset(_OFF_NELEMS)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var out_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: out_devs[i]
        .unsafe_ptr()
        .unsafe_offset(_OFF_NELEMS)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var counts = Array[Int, NUM_DEVICES](fill=_OFF_NELEMS)

    var total_errors = 0
    for rep in range(_OFF_REPS):
        # Poison the whole buffer, then write the contribution into the middle
        # slot only: a collective that ignores the offset reads or writes the
        # poison and the check catches it.
        for i in range(NUM_DEVICES):
            for j in range(_OFF_NELEMS * _OFF_SLOTS):
                host_buf[j] = Scalar[DTYPE](-1)
            for j in range(_OFF_NELEMS):
                host_buf[_OFF_NELEMS + j] = Scalar[DTYPE](
                    (i + 1) + ((j + rep) % 8)
                )
            dev_ctxs[i].enqueue_copy(in_devs[i], host_buf)
            for j in range(_OFF_NELEMS * _OFF_SLOTS):
                host_buf[j] = Scalar[DTYPE](-1)
            dev_ctxs[i].enqueue_copy(out_devs[i], host_buf)
        for i in range(NUM_DEVICES):
            dev_ctxs[i].synchronize()

        qshmem_allreduce_1stage[DTYPE](in_ptrs, out_ptrs, counts, dev_ctxs)

        var errors = 0
        for i in range(NUM_DEVICES):
            dev_ctxs[i].synchronize()
            dev_ctxs[i].enqueue_copy(host_buf, out_devs[i])
            dev_ctxs[i].synchronize()
            for j in range(_OFF_NELEMS):
                var expected = Scalar[DTYPE](
                    NUM_DEVICES * (NUM_DEVICES + 1) // 2
                    + NUM_DEVICES * ((j + rep) % 8)
                )
                if host_buf[_OFF_NELEMS + j] != expected:
                    errors += 1
            # The slots either side must still hold the poison.
            for j in range(_OFF_NELEMS):
                if host_buf[j] != Scalar[DTYPE](-1):
                    errors += 1
                if host_buf[2 * _OFF_NELEMS + j] != Scalar[DTYPE](-1):
                    errors += 1
        if errors != 0:
            print("  rep", rep, "errors:", errors)
        total_errors += errors
    print("  total errors over", _OFF_REPS, "reps:", total_errors)
    assert_equal(total_errors, 0)
    print("PASS")


# ===-----------------------------------------------------------------------===#
# Case: allreduce by puts
# ===-----------------------------------------------------------------------===#
#
# `qshmem_allreduce_1stage` with `push`: each rank puts its contribution into
# its peers' DATA buffers. Five epochs land in both halves of the landing
# slots twice, and the fourth runs the get-based kernel in between, so the
# two share the call sequence and READY signals as the layer kernel's
# collectives share them with the other qshmem collectives.


def _case_allreduce_put() raises:
    print(
        "\n==== qshmem allreduce by puts: ", NUM_DEVICES, "-PE correctness ===="
    )

    var dev_ctxs = qshmem_test_contexts[NUM_DEVICES]()

    def make_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](_AR1_NUM_ELEMENTS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_dev)

    var in_ptrs = qshmem_test_ptrs(in_devs)
    var out_ptrs = qshmem_test_ptrs(out_devs)
    var counts = Array[Int, NUM_DEVICES](fill=_AR1_NUM_ELEMENTS)

    var host_buf = List(length=_AR1_NUM_ELEMENTS, fill=Scalar[DTYPE](0))

    var errors = 0
    for epoch in range(5):
        var bases = Array[Int, NUM_DEVICES](
            fill_with=lambda i: NUM_DEVICES * epoch + i + 1
        )
        if epoch == 3:
            errors += _ar1_run_epoch(
                dev_ctxs,
                in_devs,
                out_devs,
                in_ptrs,
                out_ptrs,
                counts,
                host_buf.unsafe_ptr(),
                bases,
            )
        else:
            errors += _ar1_run_epoch[push=True](
                dev_ctxs,
                in_devs,
                out_devs,
                in_ptrs,
                out_ptrs,
                counts,
                host_buf.unsafe_ptr(),
                bases,
            )

    var verdict = "PASS" if errors == 0 else "FAIL"
    print(
        "qshmem allreduce by puts",
        NUM_DEVICES,
        "-PE:",
        verdict,
        "(errors =",
        errors,
        ")",
    )
    assert_equal(errors, 0)

    print("PASS")


# ===-----------------------------------------------------------------------===#
# Runner
# ===-----------------------------------------------------------------------===#


def main() raises:
    var found = DeviceContext.number_of_devices(api="qaic")
    if found < NUM_DEVICES:
        # The multi-card build exists only to cover its rank count, so it must
        # not report a pass without running.
        comptime if NUM_DEVICES > 4:
            raise Error(
                "test_qshmem_collectives needs "
                + String(NUM_DEVICES)
                + " devices, found "
                + String(found)
            )
        print(
            "Skipping test_qshmem_collectives_4pe: needs",
            NUM_DEVICES,
            "QAIC devices, found",
            found,
        )
        return

    _case_allreduce_1stage()
    _case_allreduce_put()
    _case_allreduce_2stage()
    _case_allreduce_2stage_pipe()
    comptime if is_aic200():
        _case_allreduce_2stage_put()
        _case_allreduce_2stage_put_pipe()
    else:
        print("qshmem allreduce_2stage put: aic200 only, skipped")
    _case_two_stage_split()
    _case_allgather()
    _case_allgather_alternating()
    _case_async_overlap()
    _case_offset_payload()
    print("\nALL CASES PASS")
