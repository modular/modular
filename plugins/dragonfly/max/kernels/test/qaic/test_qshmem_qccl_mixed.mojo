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
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_qshmem_qccl_mixed.mojo
"""Mixed qshmem/QCCL repro for the full-model decode wedge.

gemma4 decode at TP=4 runs 120 qshmem allreduces (two per layer across 60
layers, 5376 fp16
elements each) followed by one QCCL allgather (host-side sampling's logits
gather), and deterministically wedges on the first decode step: two ranks
never finish the qshmem chain, and the other two time out in the allgather.
Both stacks pass in isolation — the qshmem bench sustains thousands of
consecutive mesh collectives, and the QCCL tests are green — so the standing
hypothesis is an interaction between the two comm stacks sharing devices in
one process (both live in the same vendor SDK library).

This test replays that sequence with plain buffers and no model, laddering
the qshmem call count per step (0, then 1, then `_LAYERS`): each step runs
that many back-to-back `qshmem_allreduce_1stage` calls at the real decode
payload, then one QCCL allgather driven through the same call sequence
`mo.distributed.allgather` uses (`_qccl_comm_for_rank` +
`qccl_all_gather_discrete` on a JIT stream, fenced by a JIT semaphore,
fanned out via `_launch_per_device`).

Result as of writing: step 0 (QCCL alone) passes; step 1 wedges — a SINGLE
qshmem allreduce breaks the next QCCL collective on the same devices, with
the same rank asymmetry as the serve crash (ranks 1/3 time out, 0/2 stall).
Re-checked against the 2026-08-18 and 2026-08-24 runtime drops: still
wedges at step 1 (qaicJitSemaphoreWaitTimeout: QS_ERROR) — the 08-24
drop's co-queue fix does not extend to qshmem/QCCL coexistence. This test is the minimal repro for
that interaction and is expected to FAIL until it is fixed; it is `manual`,
so it never gates CI.

Skips if fewer than 4 QAIC devices are visible.
"""

from std.memory import alloc
from std.sys.info import size_of
from std.testing import assert_equal

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from qshmem_test_utils import qshmem_test_ptrs, qshmem_test_has_devices

from qaic_max.host.qccl import (
    QAIC_SEM_CHK_GE,
    QAIC_SEM_OP_INC,
    QCCL_DTYPE_FLOAT16,
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWaitList,
    qaic_jit_semaphore_create,
    qaic_jit_semaphore_free,
    qaic_jit_semaphore_wait,
    qccl_all_gather_discrete,
)
from qaic_max.host.qaic import (
    QAicBuf,
    qaic_create_jit_stream,
    qaic_get_jit_buffer,
    qaic_get_jit_device,
    qaic_release_jit_stream,
)

from builtin_kernels.qaic.qccl_comms import (
    _launch_per_device,
    _qccl_comm_for_rank,
)
from builtin_kernels.qaic.qshmem_allreduce import qshmem_allreduce_1stage

comptime NUM_DEVICES: Int = 4
comptime DTYPE: DType = DType.float16
comptime AR_ELEMS: Int = 5376
"""Real per-rank gemma4 decode allreduce payload (hidden_size, fp16)."""
comptime AG_ELEMS: Int = 1344
"""Per-rank allgather contribution (AR_ELEMS / NUM_DEVICES, like a
row-sharded tensor gathered back to full width)."""
comptime _LAYERS: Int = 120
"""qshmem allreduce calls in the last step — gemma4-31b's per-decode-step
collective count (60 layers x 2: post-attention and post-MLP). The steps ladder up: 0 (control: QCCL alone, mirrors prefill), then
1 (minimal mix), then this."""
comptime _STEPS: Int = 3


def _run_allgather(
    dev_ctxs: DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()],
    ag_ptrs: Array[
        MutPointer[NoneType, MutAnyOrigin], NUM_DEVICES * NUM_DEVICES
    ],
) raises:
    """One QCCL allgather across the 4 devices, production call sequence.

    `ag_ptrs` is flattened device-major: device `i`'s destination slot for
    rank `r` is `ag_ptrs[i * NUM_DEVICES + r]`. Each device's own slot
    (`r == i`) must be preloaded with its contribution — the collective is
    in-place and fills only the peer slots.
    """
    comptime elem_bytes = size_of[DTYPE]()

    @inline(.always)
    def launch[index: Int]() raises {imm ag_ptrs, imm dev_ctxs}:
        var ctx = dev_ctxs[index]
        var jit_device = qaic_get_jit_device(ctx)
        var comm = _qccl_comm_for_rank(
            ctx, jit_device, UInt32(index), UInt32(NUM_DEVICES)
        )

        var dst_offs = Array[UInt64, NUM_DEVICES](fill=0)

        def make_dst_buf(r: Int) raises {ref} -> QAicBuf:
            var b, off, _ = qaic_get_jit_buffer(
                ctx, ag_ptrs[index * NUM_DEVICES + r]
            )
            dst_offs[r] = off // UInt64(elem_bytes)
            return b

        var dst_bufs = Array[QAicBuf, NUM_DEVICES](fill_with=make_dst_buf)

        var stream = qaic_create_jit_stream(jit_device)
        var done = qaic_jit_semaphore_create(0)
        var signal = QAicSemaphoreSignal(done, QAIC_SEM_OP_INC, 1)
        var signal_list = QAicSemaphoreSignalList(
            1, Pointer(to=signal).as_unsafe_any_origin()
        )
        var null_wait = Optional[
            ImmPointer[QAicSemaphoreWaitList, ImmUnsafeAnyOrigin]
        ]()

        qccl_all_gather_discrete(
            stream,
            dst_bufs[index],
            dst_offs[index],
            dst_bufs.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            dst_offs.unsafe_ptr().as_imm().as_unsafe_any_origin(),
            QCCL_DTYPE_FLOAT16,
            UInt64(AG_ELEMS),
            comm,
            null_wait,
            Pointer(to=signal_list).as_imm().as_unsafe_any_origin(),
        )
        qaic_jit_semaphore_wait(done, QAIC_SEM_CHK_GE, 1)
        qaic_jit_semaphore_free(done)
        qaic_release_jit_stream(stream)

    _launch_per_device[NUM_DEVICES](launch, dev_ctxs, "qshmem_qccl_mixed")


def main() raises:
    if not qshmem_test_has_devices("test_qshmem_qccl_mixed", NUM_DEVICES):
        return

    print("\n==== mixed qshmem allreduce x", _LAYERS, "+ QCCL allgather ====")

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )

    # Allreduce buffers: one in/out pair per device at the decode payload.
    def make_ar_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](AR_ELEMS)

    var in_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_ar_dev)
    var out_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](
        fill_with=make_ar_dev
    )

    # Allgather buffers: NUM_DEVICES slots of AG_ELEMS per device.
    def make_ag_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](AG_ELEMS * NUM_DEVICES)

    var ag_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_ag_dev)

    var in_ptrs = qshmem_test_ptrs(in_devs)
    var out_ptrs = qshmem_test_ptrs(out_devs)
    var counts = Array[Int, NUM_DEVICES](fill=AR_ELEMS)

    # Element `i` is device `i // NUM_DEVICES`'s slot for rank
    # `i % NUM_DEVICES`.
    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var ag_ptrs = Array[RawPtr, NUM_DEVICES * NUM_DEVICES](
        fill_with=lambda i {ref}: ag_devs[i // NUM_DEVICES]
        .unsafe_ptr()
        .unsafe_offset((i % NUM_DEVICES) * AG_ELEMS)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )

    var ar_host = List(length=AR_ELEMS, fill=Scalar[DTYPE](0))
    var ag_host = List(length=AG_ELEMS * NUM_DEVICES, fill=Scalar[DTYPE](0))
    var errors = 0

    var layers_for_step: Array[Int, _STEPS] = [0, 1, _LAYERS]
    for step in range(_STEPS):
        var num_layers = layers_for_step[step]
        # Fresh per-rank allreduce contributions each step.
        var expected_sum = 0
        for i in range(NUM_DEVICES):
            expected_sum += step + i + 1
        for i in range(NUM_DEVICES):
            for j in range(AR_ELEMS):
                ar_host[j] = Scalar[DTYPE](step + i + 1)
            dev_ctxs[i].enqueue_copy(in_devs[i], ar_host)
        # Stage each device's full allgather buffer: its own slot carries the
        # contribution, peer slots start zeroed so a slot the collective
        # never writes is caught by verification.
        for i in range(NUM_DEVICES):
            for j in range(AG_ELEMS * NUM_DEVICES):
                ag_host[j] = Scalar[DTYPE](0)
            for j in range(AG_ELEMS):
                ag_host[i * AG_ELEMS + j] = Scalar[DTYPE](100 * (i + 1) + step)
            dev_ctxs[i].enqueue_copy(ag_devs[i], ag_host)
        for i in range(NUM_DEVICES):
            dev_ctxs[i].synchronize()

        for layer in range(num_layers):
            try:
                qshmem_allreduce_1stage[DTYPE](
                    in_ptrs, out_ptrs, counts, dev_ctxs
                )
            except e:
                print(
                    "  WEDGE: qshmem_allreduce_1stage raised at step",
                    step,
                    "layer",
                    layer,
                    ":",
                    e,
                )
                raise e

        # Verify the allreduce once per step (skipped for the QCCL-only
        # control step, whose output buffers were never written).
        var expected = Scalar[DTYPE](expected_sum)
        for i in range(NUM_DEVICES if num_layers > 0 else 0):
            dev_ctxs[i].synchronize()
            dev_ctxs[i].enqueue_copy(ar_host, out_devs[i])
            dev_ctxs[i].synchronize()
            for j in range(AR_ELEMS):
                if ar_host[j] != expected:
                    if errors < 5:
                        print(
                            "  AR MISMATCH step",
                            step,
                            "device",
                            i,
                            "elem",
                            j,
                            "got",
                            ar_host[j],
                            "expected",
                            expected,
                        )
                    errors += 1

        try:
            _run_allgather(dev_ctxs, ag_ptrs)
        except e:
            print("  WEDGE: QCCL allgather raised at step", step, ":", e)
            raise e

        # Every device must now hold every rank's contribution in slot r.
        for i in range(NUM_DEVICES):
            dev_ctxs[i].synchronize()
            dev_ctxs[i].enqueue_copy(ag_host, ag_devs[i])
            dev_ctxs[i].synchronize()
            for r in range(NUM_DEVICES):
                var want = Scalar[DTYPE](100 * (r + 1) + step)
                for j in range(AG_ELEMS):
                    if ag_host[r * AG_ELEMS + j] != want:
                        if errors < 5:
                            print(
                                "  AG MISMATCH step",
                                step,
                                "device",
                                i,
                                "slot",
                                r,
                                "elem",
                                j,
                                "got",
                                ag_host[r * AG_ELEMS + j],
                                "expected",
                                want,
                            )
                        errors += 1

        print(
            "  step", step, "complete (allreduce x", num_layers, "+ allgather)"
        )

    var verdict = "PASS" if errors == 0 else "FAIL"
    print("mixed qshmem+QCCL:", verdict, "(errors =", errors, ")")
    assert_equal(errors, 0)
