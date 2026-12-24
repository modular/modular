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
"""Exercises the qshmem (collective shared-memory) Mojo bindings.

Two checks:

* unique_id binding smoke (always runs): generate a qshmem unique id and
  verify the SDK populated the 128-byte payload. Validates symbol
  resolution and the `QAicQshmemUniqueId` binding layout.

* 2-PE round trip (skipped if fewer than 2 QAIC devices are visible):
  brings up a real qshmem communicator across two PEs, each on its own
  device, then runs a handshake: PE0 publishes a 16-element pattern into
  its DATA region and signals PE1 is ready; PE1 waits for the signal,
  pulls PE0's data with `qshmem_uint_get`, and acks; both PEs mark
  completion in a status word. Verifies PE1 observed PE0's pattern and both PEs reached the
  completion status.

Run with:
    mojo plugins/dragonfly/qaic_plugin/test/test_qshmem_basic.mojo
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
    QSHMEM_UNIQUE_ID_BYTES,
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
    QSHMEM_SIGNAL_SET,
    qshmem_my_pe,
    qshmem_signal_op,
    qshmem_uint_get,
    qshmem_wait_until,
)


def _probe_unique_id() raises -> QAicQshmemUniqueId:
    """Mints a group ID through a device 0 context that closes before this
    returns. A SoC takes one context at a time, and the PEs open their own."""
    return qshmem_get_unique_id(DeviceContext.qaic(device_id=0))


def _probe_qshmem_available() raises -> Bool:
    """Returns whether qshmem is available, through a device 0 context that
    closes before this returns."""
    return qshmem_available(DeviceContext.qaic(device_id=0))


def _hex_digit(d: Int) -> String:
    if d < 10:
        return String(d)
    return String(chr(ord("a") + d - 10))


def hex_byte(b: Int) -> String:
    return _hex_digit(b >> 4) + _hex_digit(b & 0xF)


# ===-----------------------------------------------------------------------===#
# unique_id binding smoke test
# ===-----------------------------------------------------------------------===#


def unique_id_smoke() raises -> Bool:
    """Returns True on success."""
    print("unique_id smoke: qshmem_get_unique_id()")
    var uid = _probe_unique_id()

    # The SDK populates the buffer; expect at least one non-zero byte.
    var any_nonzero = False
    for i in range(QSHMEM_UNIQUE_ID_BYTES):
        if uid.data[i] != UInt8(0):
            any_nonzero = True
            break

    # Print the first 8 bytes hex for diagnostics.
    var prefix = String("  unique_id[0..8] =")
    for i in range(8):
        prefix += " "
        prefix += hex_byte(Int(uid.data[i]))
    print(prefix)

    if any_nonzero:
        print("  unique_id smoke PASS")
        return True
    print("  unique_id smoke FAIL: unique id is all zero")
    return False


# ===-----------------------------------------------------------------------===#
# 2-PE collective test: comm init -> malloc -> get/signal/wait -> verify
# ===-----------------------------------------------------------------------===#

# The signal and status words are distinctive values rather than 1/2/3, so a
# stale or misdelivered word is obvious in a memory dump. SINGLE_THREAD_MASK
# runs one thread on NSP0, the only core allowed to issue qshmem calls.
comptime N_PES: Int = 2
comptime DATA_BYTES: UInt64 = 4096
comptime SIGNAL_BYTES: UInt64 = 4096
comptime ELEMENT_COUNT: Int = 16
comptime OUTPUT_OFFSET: Int = ELEMENT_COUNT
comptime STATUS_OFFSET: Int = 2 * ELEMENT_COUNT
comptime PATTERN_BASE: UInt32 = 0x3C000000
comptime READY_VALUE: UInt32 = 0x4D4F4A01
comptime ACK_VALUE: UInt32 = 0x4D4F4A02
comptime STATUS_DONE: UInt32 = 0x4D4F4A03
comptime SINGLE_THREAD_MASK: UInt32 = 0x01

# Lower 31 bits = arrival count; high bit = abort signalled by some PE.
comptime BARRIER_ABORT: UInt32 = 0x80000000


def qshmem_clear_signals_kernel(
    data: Pointer[UInt32, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    signals[] = 0
    signals.unsafe_offset(1)[] = 0
    data.unsafe_offset(STATUS_OFFSET)[] = 0


def qshmem_example_kernel(
    data: Pointer[UInt32, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    var pe = qshmem_my_pe()
    var data_any = data.as_unsafe_any_origin()
    var signals_any = signals.as_unsafe_any_origin()
    if pe == 0:
        for i in range(ELEMENT_COUNT):
            data.unsafe_offset(i)[] = PATTERN_BASE + UInt32(i)
        _ = qshmem_signal_op(signals_any, READY_VALUE, QSHMEM_SIGNAL_SET, 1)
        _ = qshmem_wait_until(
            signals_any.unsafe_offset(1), QSHMEM_CMP_EQ, ACK_VALUE
        )
    else:
        _ = qshmem_wait_until(signals_any, QSHMEM_CMP_EQ, READY_VALUE)
        _ = qshmem_uint_get(
            data_any.unsafe_offset(OUTPUT_OFFSET),
            data_any,
            UInt32(ELEMENT_COUNT),
            0,
        )
        _ = qshmem_signal_op(
            signals_any.unsafe_offset(1), ACK_VALUE, QSHMEM_SIGNAL_SET, 0
        )
    data.unsafe_offset(STATUS_OFFSET)[] = STATUS_DONE


struct _Barrier:
    """Host-side counting barrier over a shared `Atomic[UInt32]`.

    Static methods rather than module-level functions to dodge a compiler
    crash in `TestSuite.discover_tests[__functions_in_module()]` -- see the
    same struct in `test_qshmem_basic_4pe_mesh.mojo` for the minimal repro.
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


# Serializes DeviceContext creation across PEs (the QAIC SDK's device
# registration table races under concurrent `qaicJitDeviceCreate`, same
# constraint `qccl_runner.mojo`'s `run_2_ranks` works around), brings up a
# real qshmem communicator, allocates the DATA/SIGNAL regions, dispatches
# the clear-signals and handshake kernels, and verifies the result.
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

    print("[pe", pe, "] dispatching handshake kernel")
    qaic_launch[qshmem_example_kernel](
        ctx,
        descs.unsafe_ptr(),
        len(descs),
        1,
        SINGLE_THREAD_MASK,
        wait=True,
    )
    print("[pe", pe, "] handshake kernel complete")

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
    if pe == 1:
        for i in range(ELEMENT_COUNT):
            var expected = PATTERN_BASE + UInt32(i)
            var got = result_host[OUTPUT_OFFSET + i]
            if got != expected:
                if errors < 5:
                    print(
                        "[pe",
                        pe,
                        "] MISMATCH [",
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


def run_2_pe_qshmem_test() raises -> Bool:
    """Runs the 2-PE qshmem handshake test using a dedicated pthread harness.

    Skips (returns True) if a second QAIC device isn't visible. Each PE
    thread creates its own DeviceContext, brings up the shared communicator
    at a host barrier, allocates DATA/SIGNAL regions, and dispatches the
    clear-signals and handshake kernels. The PE is OK iff its verification
    found zero errors.

    Returns:
        True on success or skip; False on any PE failure.
    """
    print("Running 2-PE qshmem test")

    # Probe device 1's existence — if missing, skip.
    try:
        var probe = DeviceContext.qaic(device_id=1)
        _ = probe^
    except e:
        print("  SKIP — need 2 visible QAIC devices:", e)
        return True

    var unique_id = _probe_unique_id()

    var barrier = Atomic[UInt32](0)
    var dev_token = Atomic[UInt32](0)
    var barrier_ptr = Pointer(to=barrier)
    var dev_token_ptr = Pointer(to=dev_token)

    var pe0 = _PeCtx(
        0,
        UInt32(N_PES),
        unique_id.copy(),
        False,
        -1,
        barrier_ptr.as_unsafe_any_origin(),
        dev_token_ptr.as_unsafe_any_origin(),
    )
    var pe1 = _PeCtx(
        1,
        UInt32(N_PES),
        unique_id.copy(),
        False,
        -1,
        barrier_ptr.as_unsafe_any_origin(),
        dev_token_ptr.as_unsafe_any_origin(),
    )

    var tid0: UInt64 = 0
    var tid1: UInt64 = 0
    var nullattr = Optional[Pointer[NoneType, MutUnsafeAnyOrigin]]()

    var rc0 = external_call["pthread_create", c_int](
        Pointer(to=tid0),
        nullattr,
        _pe_thread_entry,
        Pointer(to=pe0).unsafe_bitcast[NoneType](),
    )
    var rc1 = external_call["pthread_create", c_int](
        Pointer(to=tid1),
        nullattr,
        _pe_thread_entry,
        Pointer(to=pe1).unsafe_bitcast[NoneType](),
    )
    if rc0 != 0 or rc1 != 0:
        print("  FAIL — pthread_create failed:", rc0, rc1)
        return False

    var retval = Pointer[NoneType, MutUnsafeAnyOrigin].unsafe_dangling()
    var jrc0 = external_call["pthread_join", c_int](tid0, Pointer(to=retval))
    var jrc1 = external_call["pthread_join", c_int](tid1, Pointer(to=retval))
    if jrc0 != 0 or jrc1 != 0:
        print("  FAIL — pthread_join failed:", jrc0, jrc1)
        return False

    if pe0.ok and pe1.ok:
        print("  PASS")
        return True
    print("  FAIL — pe0.errors =", pe0.errors, "pe1.errors =", pe1.errors)
    return False


# ===-----------------------------------------------------------------------===#
# Test entry
# ===-----------------------------------------------------------------------===#


def test_qshmem_basic() raises:
    if not _probe_qshmem_available():
        print("SKIP — the loaded runtime library has no qshmem")
        return

    print_test_header("qshmem Mojo Bindings Test")
    print()

    var smoke_ok = unique_id_smoke()
    print()
    var collective_ok = run_2_pe_qshmem_test()
    print()

    print_separator()
    if smoke_ok and collective_ok:
        print("TEST PASSED!")
    else:
        print("TEST FAILED!")
    assert_true(smoke_ok and collective_ok)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
