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
"""All-to-all mesh generalization of `test_qshmem_basic_4pe.mojo`, at the raw
qshmem bindings level -- no header/progress-marker, no explicit
`QAicBufferDescriptor` dispatch, no reduce math, no epoch gating.

`test_qshmem_basic_4pe.mojo` proved the bindings work for a *star* topology:
one source (PE0) is pulled from concurrently by 3 peers, but PE0 itself never
issues a get. `qshmem_allreduce_1stage_kernel` instead drives a *mesh*: every
one of the 4 ranks is simultaneously a get source (for its 3 peers) and a get
issuer (pulling from its 3 peers) -- up to 6 concurrent RDMA transactions
touching one rank's memory at once, versus the star test's 3 (all in the same
direction). This test reproduces exactly that READY/DONE signal protocol
(mirroring `qshmem_allreduce_1stage_kernel`'s single-epoch path, which was
already failing on real hardware at the time) with none of the allreduce
kernel's other machinery, to determine
whether mesh-shaped concurrency is itself the fault line, independent of that
kernel's header/descriptor/reduce code.

Run with:
    mojo plugins/dragonfly/qaic_plugin/test/test_qshmem_basic_4pe_mesh.mojo
"""

from common import print_separator, print_test_header

from std.atomic import Atomic
from std.ffi import c_int, external_call
from std.testing import TestSuite, assert_true

from max._driver.max_license.device_context_dispatch.backend_selection import (
    HAL_DEVICE_CONTEXT,
)

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host.qshmem import (
    qshmem_copy,
    qshmem_free,
    qshmem_available,
    QAicQshmemUniqueId,
    QSHMEM_ALLOC_DATA,
    QSHMEM_ALLOC_SIGNAL,
    qshmem_comm_init_rank,
    qshmem_finalize,
    qshmem_get_unique_id,
    qshmem_malloc,
)
from qaic_max.host.qaic import (
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
    QAIC_DEV_BUF_ADDR_MODE_HSV32,
    QAIC_DEV_BUF_AUTO_MAP,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBuf,
    QAicBufferDescriptor,
    qaic_get_jit_device,
    qaic_launch,
)

from qaic_max.qshmem_device import (
    QSHMEM_CMP_EQ,
    QSHMEM_ERROR_AGAIN,
    QSHMEM_SIGNAL_SET,
    qshmem_my_pe,
    qshmem_n_pes,
    qshmem_signal_op,
    qshmem_uint_get,
    qshmem_wait_until,
)

# ===-----------------------------------------------------------------------===#
# 4-PE all-to-all mesh test: comm init -> malloc -> mesh signal/get -> verify
# ===-----------------------------------------------------------------------===#

comptime N_PES: Int = 4
comptime DATA_BYTES: UInt64 = 4096
comptime SIGNAL_BYTES: UInt64 = 4096
comptime ELEMENT_COUNT: Int = 16
# Layout: [0:ELEMENT_COUNT) own pattern, then one ELEMENT_COUNT-wide output
# slot per peer index p in [0, N_PES) (the p == pe slot is reserved but
# unused), then the status word -- must come after all N_PES output slots
# or it aliases the last peer's slot.
comptime STATUS_OFFSET: Int = (N_PES + 1) * ELEMENT_COUNT
comptime PATTERN_BASE: UInt32 = 0x3C000000
comptime PATTERN_STRIDE: UInt32 = 0x1000
comptime READY_VALUE: UInt32 = 0x4D4F4A01
comptime DONE_VALUE: UInt32 = 0x4D4F4A02
comptime STATUS_DONE: UInt32 = 0x4D4F4A03
comptime SINGLE_THREAD_MASK: UInt32 = 0x01

# Mirrors qshmem_allreduce.mojo's `_AR_SIGNAL_READY_BASE`/`_AR_SIGNAL_DONE_BASE`
# layout exactly: rank r's own copy of slot r is set by rank r on every peer.
comptime READY_BASE: Int = 0
comptime DONE_BASE: Int = N_PES

comptime BARRIER_ABORT: UInt32 = 0x80000000


@inline(.always)
def _signal_retry(
    sig_addr: Pointer[UInt32, MutAnyOrigin],
    value: UInt32,
    op: UInt32,
    pe: Int32,
):
    while qshmem_signal_op(sig_addr, value, op, pe) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _wait_retry(
    sig_addr: Pointer[UInt32, MutAnyOrigin],
    cmp: UInt32,
    value: UInt32,
):
    while qshmem_wait_until(sig_addr, cmp, value) == QSHMEM_ERROR_AGAIN:
        pass


@inline(.always)
def _get_retry(
    dest: Pointer[UInt32, MutAnyOrigin],
    source: Pointer[UInt32, MutAnyOrigin],
    nelems: UInt32,
    pe: Int32,
):
    while qshmem_uint_get(dest, source, nelems, pe) == QSHMEM_ERROR_AGAIN:
        pass


def _probe_unique_id() raises -> QAicQshmemUniqueId:
    """Mints a group ID through a device 0 context that closes before this
    returns. A SoC takes one context at a time, and the PEs open their own."""
    return qshmem_get_unique_id(DeviceContext.qaic(device_id=0))


def _probe_qshmem_available() raises -> Bool:
    """Returns whether qshmem is available, through a device 0 context that
    closes before this returns."""
    return qshmem_available(DeviceContext.qaic(device_id=0))


def qshmem_clear_signals_kernel(
    data: Pointer[UInt32, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    for i in range(2 * N_PES):
        signals.unsafe_offset(i)[] = 0
    data.unsafe_offset(STATUS_OFFSET)[] = 0


def qshmem_mesh_kernel(
    data: Pointer[UInt32, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Every PE publishes its own pattern, then every PE concurrently pulls
    from every other PE (a full mesh, unlike `test_qshmem_basic_4pe.mojo`'s
    single-source star).

    Each rank collects DONE from every peer before returning, which is not
    optional. A returning blocking get confirms only the caller's own
    completion doorbell, so a rank that exits while a peer's inbound get
    against its DATA is still in flight strands that get and the mesh hangs.
    `qshmem_allreduce_1stage_kernel` gets the same guarantee from the mutual
    DONE handshake in each of its recursive-doubling rounds; this test is a
    stress of that protocol at full fan-in, not a reduction of that kernel.
    """
    var pe = Int(qshmem_my_pe())
    var n_pes = Int(qshmem_n_pes())
    var data_any = data.as_unsafe_any_origin()
    var signals_any = signals.as_unsafe_any_origin()

    for i in range(ELEMENT_COUNT):
        data.unsafe_offset(i)[] = (
            PATTERN_BASE + UInt32(pe) * PATTERN_STRIDE + UInt32(i)
        )

    for p in range(n_pes):
        if p == pe:
            continue
        _signal_retry(
            signals_any.unsafe_offset(READY_BASE + pe),
            READY_VALUE,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )

    for p in range(n_pes):
        if p == pe:
            continue
        _wait_retry(
            signals.unsafe_offset(READY_BASE + p).as_unsafe_any_origin(),
            QSHMEM_CMP_EQ,
            READY_VALUE,
        )
        _get_retry(
            data.unsafe_offset(
                ELEMENT_COUNT + p * ELEMENT_COUNT
            ).as_unsafe_any_origin(),
            data_any,
            UInt32(ELEMENT_COUNT),
            Int32(p),
        )
        _signal_retry(
            signals_any.unsafe_offset(DONE_BASE + pe),
            DONE_VALUE,
            QSHMEM_SIGNAL_SET,
            Int32(p),
        )

    # Separate from the sends above so the shared ascending peer order cannot
    # close a cycle.
    for p in range(n_pes):
        if p == pe:
            continue
        _wait_retry(
            signals.unsafe_offset(DONE_BASE + p).as_unsafe_any_origin(),
            QSHMEM_CMP_EQ,
            DONE_VALUE,
        )

    data.unsafe_offset(STATUS_OFFSET)[] = STATUS_DONE


struct _Barrier:
    """Host-side counting barrier over a shared `Atomic[UInt32]`.

    These are static methods rather than module-level functions only to work
    around a compiler crash: `TestSuite.discover_tests[__functions_in_module()]`
    segfaults when any module-level function signature mentions `Atomic`, so
    hiding them inside a struct keeps them out of that reflection. Minimal
    repro -- with the plugin `std` overlay on the include path, this alone is
    enough:

        from std.atomic import Atomic
        from std.testing import TestSuite, assert_true

        def _f(mut a: Atomic[UInt32]):
            _ = a.fetch_add(UInt32(1))

        def test_x() raises:
            assert_true(True)

        def main() raises:
            TestSuite.discover_tests[__functions_in_module()]().run()
    """

    @staticmethod
    def arrive_and_wait(
        barrier: Pointer[Atomic[UInt32], MutUnsafeAnyOrigin],
        n_pes: UInt32,
    ) raises:
        """Increments barrier, spins until all PEs arrive (or someone
        aborts)."""
        _ = barrier[].fetch_add(UInt32(1))
        while True:
            var v = barrier[].load()
            if (v & BARRIER_ABORT) != 0:
                raise Error("barrier aborted by peer PE")
            if (v & ~BARRIER_ABORT) >= n_pes:
                return
            _ = external_call["sched_yield", c_int]()

    @staticmethod
    def abort(
        barrier: Pointer[Atomic[UInt32], MutUnsafeAnyOrigin],
    ):
        """Marks the barrier as aborted so peers exit their wait."""
        _ = barrier[].fetch_add(BARRIER_ABORT)


@fieldwise_init
struct _PeCtx:
    """Per-PE state shared between the main thread and the worker thread."""

    var pe: UInt32
    var n_pes: UInt32
    var unique_id: QAicQshmemUniqueId
    var ok: Bool
    var errors: Int

    @__allow_legacy_any_origin_fields
    var barrier: Pointer[Atomic[UInt32], MutUnsafeAnyOrigin]

    @__allow_legacy_any_origin_fields
    var dev_token: Pointer[Atomic[UInt32], MutUnsafeAnyOrigin]


def _descriptor(buf: QAicBuf, size: UInt64) -> QAicBufferDescriptor:
    return QAicBufferDescriptor(
        buf,
        0,
        size,
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        QAIC_DEV_BUF_AUTO_MAP,
        QAIC_DEV_BUF_ADDR_MODE_HSV32,
    )


# Serializes DeviceContext creation across PEs, brings up a real qshmem
# communicator, allocates the DATA/SIGNAL regions, dispatches the
# clear-signals and mesh kernels, and verifies the result.
def _pe_main(pe_ctx_ptr: Pointer[_PeCtx, MutUnsafeAnyOrigin]) raises:
    var pe = pe_ctx_ptr[].pe
    var n_pes = pe_ctx_ptr[].n_pes
    var unique_id_local = pe_ctx_ptr[].unique_id.copy()

    while True:
        var token = pe_ctx_ptr[].dev_token[].load()
        if (token & BARRIER_ABORT) != 0:
            raise Error("dev_token aborted by peer PE")
        if token == pe:
            break
        _ = external_call["sched_yield", c_int]()

    print("[pe", pe, "] creating DeviceContext")
    var ctx = DeviceContext.qaic(device_id=Int(pe))
    # Creates the legacy DC's JIT device while this PE holds the token. The
    # legacy DC otherwise creates it on first use.
    comptime if not HAL_DEVICE_CONTEXT:
        _ = qaic_get_jit_device(ctx)
        print("[pe", pe, "] JIT device ready, releasing creation token")
    else:
        print("[pe", pe, "] releasing creation token")
    _ = pe_ctx_ptr[].dev_token[].fetch_add(UInt32(1))

    print("[pe", pe, "] reached pre-comm barrier")
    _Barrier.arrive_and_wait(pe_ctx_ptr[].barrier, n_pes)

    print("[pe", pe, "] qshmem_comm_init_rank")
    var comm = qshmem_comm_init_rank(ctx, unique_id_local, pe, n_pes)
    print("[pe", pe, "] comm initialized")

    var data_buf = qshmem_malloc(ctx, comm, pe, DATA_BYTES, QSHMEM_ALLOC_DATA)
    var signal_buf = qshmem_malloc(
        ctx, comm, pe, SIGNAL_BYTES, QSHMEM_ALLOC_SIGNAL
    )

    var zero_host = List(length=Int(DATA_BYTES), fill=UInt8(0))
    qshmem_copy(
        ctx,
        data_buf,
        zero_host.unsafe_ptr(),
        DATA_BYTES,
        QAIC_COPY_TO_DEVICE,
    )

    var descs: List[QAicBufferDescriptor] = [
        _descriptor(data_buf, DATA_BYTES),
        _descriptor(signal_buf, SIGNAL_BYTES),
    ]

    qaic_launch[qshmem_clear_signals_kernel](
        ctx,
        descs.unsafe_ptr(),
        len(descs),
        1,
        SINGLE_THREAD_MASK,
        wait=True,
    )

    print("[pe", pe, "] pre-mesh barrier")
    _Barrier.arrive_and_wait(pe_ctx_ptr[].barrier, 2 * n_pes)

    print("[pe", pe, "] dispatching mesh kernel")
    qaic_launch[qshmem_mesh_kernel](
        ctx,
        descs.unsafe_ptr(),
        len(descs),
        1,
        SINGLE_THREAD_MASK,
        wait=True,
    )
    print("[pe", pe, "] mesh kernel complete")

    var result_host = List(length=Int(DATA_BYTES) // 4, fill=UInt32(0))
    qshmem_copy(
        ctx,
        data_buf,
        result_host.unsafe_ptr().unsafe_bitcast[UInt8](),
        DATA_BYTES,
        QAIC_COPY_FROM_DEVICE,
    )

    var errors = 0
    if result_host[STATUS_OFFSET] != STATUS_DONE:
        print("[pe", pe, "] MISMATCH status: got", result_host[STATUS_OFFSET])
        errors += 1
    for p in range(Int(n_pes)):
        if p == Int(pe):
            continue
        for i in range(ELEMENT_COUNT):
            var expected = PATTERN_BASE + UInt32(p) * PATTERN_STRIDE + UInt32(i)
            var got = result_host[ELEMENT_COUNT + p * ELEMENT_COUNT + i]
            if got != expected:
                if errors < 5:
                    print(
                        "[pe",
                        pe,
                        "] MISMATCH from peer",
                        p,
                        "[",
                        i,
                        "] got",
                        got,
                        "expected",
                        expected,
                    )
                errors += 1

    pe_ctx_ptr[].errors = errors
    pe_ctx_ptr[].ok = errors == 0
    print("[pe", pe, "] verified: errors =", errors)

    qshmem_free(ctx, data_buf)
    qshmem_free(ctx, signal_buf)
    qshmem_finalize(ctx, comm)


def _pe_thread_entry(
    arg: Pointer[NoneType, MutUnsafeAnyOrigin],
) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    """Pthread start routine."""
    var ctx_ptr = arg.unsafe_bitcast[_PeCtx]()
    var pe = ctx_ptr[].pe
    try:
        _pe_main(ctx_ptr)
    except e:
        print("[pe", pe, "] error:", e)
        ctx_ptr[].ok = False
        # Release any peer PEs waiting on barrier or dev_token so the test
        # fails fast instead of hanging.
        _Barrier.abort(ctx_ptr[].barrier)
        _Barrier.abort(ctx_ptr[].dev_token)
    return Pointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()


def run_4_pe_mesh_test() raises -> Bool:
    """Runs the 4-PE qshmem all-to-all mesh handshake using a dedicated
    pthread harness.

    Skips (returns True) if 4 QAIC devices aren't visible. Each PE thread
    creates its own DeviceContext, brings up the shared 4-rank communicator
    at a host barrier, allocates DATA/SIGNAL regions, and dispatches the
    clear-signals and mesh kernels. The PE is OK iff its verification found
    zero errors.

    Returns:
        True on success or skip; False on any PE failure.
    """
    print("Running 4-PE qshmem mesh test")

    try:
        var probe = DeviceContext.qaic(device_id=N_PES - 1)
        _ = probe^
    except e:
        print("  SKIP — need", N_PES, "visible QAIC devices:", e)
        return True

    var unique_id = _probe_unique_id()

    var barrier = Atomic[UInt32](0)
    var dev_token = Atomic[UInt32](0)
    var barrier_ptr = Pointer(to=barrier)
    var dev_token_ptr = Pointer(to=dev_token)

    var pe_ctxs = Array[_PeCtx, N_PES](
        fill_with=lambda (pe: Int) -> _PeCtx: _PeCtx(
            UInt32(pe),
            UInt32(N_PES),
            unique_id.copy(),
            False,
            -1,
            barrier_ptr.as_unsafe_any_origin(),
            dev_token_ptr.as_unsafe_any_origin(),
        )
    )

    var tids = Array[UInt64, N_PES](fill=0)

    var nullattr = Optional[Pointer[NoneType, MutUnsafeAnyOrigin]]()

    for pe in range(N_PES):
        var rc = external_call["pthread_create", c_int](
            Pointer(to=tids[pe]),
            nullattr,
            _pe_thread_entry,
            Pointer(to=pe_ctxs[pe]).unsafe_bitcast[NoneType](),
        )
        if rc != 0:
            print("  FAIL — pthread_create failed for pe", pe, ":", rc)
            return False

    var retval = Pointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()
    for pe in range(N_PES):
        var jrc = external_call["pthread_join", c_int](
            tids[pe], Pointer(to=retval)
        )
        if jrc != 0:
            print("  FAIL — pthread_join failed for pe", pe, ":", jrc)
            return False

    var all_ok = True
    for pe in range(N_PES):
        if not pe_ctxs[pe].ok:
            print("  FAIL — pe", pe, "errors =", pe_ctxs[pe].errors)
            all_ok = False

    if all_ok:
        print("  PASS")
    return all_ok


# ===-----------------------------------------------------------------------===#
# Test entry
# ===-----------------------------------------------------------------------===#


def test_qshmem_basic_4pe_mesh() raises:
    if not _probe_qshmem_available():
        print("SKIP — the loaded runtime library has no qshmem")
        return

    print_test_header("qshmem Mojo Bindings Test (4 PE, all-to-all mesh)")
    print()

    var collective_ok = run_4_pe_mesh_test()
    print()

    print_separator()
    if collective_ok:
        print("TEST PASSED!")
    else:
        print("TEST FAILED!")
    assert_true(collective_ok)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
