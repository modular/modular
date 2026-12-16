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
"""QCCL (collective communication) bindings for Mojo.

Wraps the JIT-level QCCL API from the QAIC SDK (`QAicApiJit.h`):

* Communicator lifecycle (`qccl_get_unique_id`, `qccl_comm_init_rank`,
  `qccl_comm_destroy`).
* Point-to-point ops (`qccl_send`, `qccl_recv`).
* Collectives (`qccl_all_reduce`, `qccl_broadcast`, `qccl_all_gather`,
  `qccl_all_gather_discrete`).
* JIT semaphore primitives needed to wait on collective completion
  (`qaic_jit_semaphore_create`, `qaic_jit_semaphore_free`,
  `qaic_jit_semaphore_wait`).

The bindings call into the `AsyncRT_DeviceContext_qaic_qccl*` and
`AsyncRT_DeviceContext_qaic_jitSemaphore*` C symbols exported by the Dragonfly
plugin shared library.
"""

from max.gpu.host import DeviceContext
from max.gpu.host import (
    _CString,
    _checked,
    _DeviceContextPtr,
)
from .qaic import QAicBuf, QAicDevice, QAicStream
from qaic_sdk.host.qaic_runtime_types import (
    QAIC_SEM_CHK_EQ,
    QAIC_SEM_CHK_GE,
    QAIC_SEM_CHK_GT,
    QAIC_SEM_CHK_LE,
    QAIC_SEM_CHK_LT,
    QAIC_SEM_OP_DEC,
    QAIC_SEM_OP_INC,
    QAIC_SEM_OP_INIT,
    QCCL_DTYPE_BFLOAT16,
    QCCL_DTYPE_FLOAT,
    QCCL_DTYPE_FLOAT16,
    QCCL_DTYPE_FLOAT64_C,
    QCCL_DTYPE_FLOAT8_E4M3UZ,
    QCCL_DTYPE_INT16_Q,
    QCCL_DTYPE_INT32_I,
    QCCL_DTYPE_INT32_Q,
    QCCL_DTYPE_INT64_I,
    QCCL_DTYPE_INT8,
    QCCL_DTYPE_INT8_Q,
    QCCL_DTYPE_UINT8,
    QCCL_DTYPE_UINT8_Q,
    QCCL_REDUCE_OP_INVALID,
    QCCL_REDUCE_OP_NOP,
    QCCL_REDUCE_OP_SUM,
    QCCL_UNIQUE_ID_BYTES,
    QAicQcclComm,
    QAicQcclUniqueId,
    QAicSemaphore,
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWait,
    QAicSemaphoreWaitList,
)
from qaic_std._qaic_dynload import _get_qaic_function


# ===-----------------------------------------------------------------------===#
# JIT semaphore primitives
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qaic_jit_semaphore_create(init_value: UInt64) raises -> QAicSemaphore:
    """Creates a JIT semaphore with the given initial value.

    Args:
        init_value: Initial semaphore value.

    Returns:
        Handle to the created semaphore.

    Raises:
        If creation fails.
    """
    var result = Optional[QAicSemaphore]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_jitSemaphoreCreate",
            def(
                Pointer[Optional[QAicSemaphore], MutAnyOrigin],
                UInt64,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            init_value,
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_jit_semaphore_free(sem: QAicSemaphore) raises:
    """Releases a JIT semaphore.

    Args:
        sem: Semaphore to release.

    Raises:
        If release fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_jitSemaphoreFree",
            def(QAicSemaphore) thin -> _CString[],
        ]()(
            sem,
        )
    )


@inline(.always)
def qaic_jit_semaphore_wait(
    sem: QAicSemaphore,
    check: UInt32,
    value: UInt64,
) raises:
    """Blocks until a semaphore satisfies the given predicate.

    Equivalent to `qaicJitSemaphoreWaitTimeout(&{sem,check,value}, NULL)` —
    blocks indefinitely.

    Args:
        sem: Semaphore to wait on.
        check: One of `QAIC_SEM_CHK_*`.
        value: Comparison value.

    Raises:
        If the wait fails.
    """
    var wait = QAicSemaphoreWait(sem, check, value)
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_jitSemaphoreWaitTimeout",
            def(
                Pointer[QAicSemaphoreWait, MutAnyOrigin],
                Optional[Pointer[UInt32, ImmAnyOrigin]],
            ) thin -> _CString[],
        ]()(
            Pointer(to=wait).as_unsafe_any_origin(),
            Optional[Pointer[UInt32, ImmAnyOrigin]](),  # no timeout
        )
    )


@inline(.always)
def qaic_main_stream_completion(
    ctx: DeviceContext,
) raises -> Tuple[Optional[QAicSemaphore], UInt64]:
    """Per-submission producer semaphore for device-side producer fencing.

    Returns the newest per-submission producer semaphore, pinned at value 1,
    and that value as the target. Pass `{semaphore, GE, target}` as a
    `qccl_all_reduce` wait_list so the collective waits on the producer
    device-side instead of the host draining via `ctx.synchronize()`. Returns
    no semaphore and target 0 when nothing has been submitted since the last
    full drain, in which case there is nothing to wait on.

    Args:
        ctx: The DeviceContext (must be a QAIC context).

    Returns:
        A tuple of (producer semaphore, target value); the semaphore is empty
        and the target 0 when no submission is pending.

    Raises:
        If the query fails or ctx is not a QAIC context.
    """
    var sem = Optional[QAicSemaphore]()
    var target = UInt64(0)
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_mainStreamCompletion",
            def(
                _DeviceContextPtr[mut=True],
                Pointer[Optional[QAicSemaphore], MutAnyOrigin],
                Pointer[UInt64, MutAnyOrigin],
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            Pointer(to=sem).as_unsafe_any_origin(),
            Pointer(to=target).as_unsafe_any_origin(),
        )
    )
    return (sem, target)


@inline(.always)
def qaic_collective_stream(ctx: DeviceContext) raises -> QAicStream:
    """Persistent per-context QCCL stream for device-side collective fencing.

    Returns the context's persistent collective stream, created lazily on first
    use and cached. It is never released per call, so an asynchronous
    collective's device-side completion wait can outlive the operation that
    issued it.

    Args:
        ctx: The DeviceContext (must be a QAIC context).

    Returns:
        The persistent collective stream handle.

    Raises:
        If the query fails or ctx is not a QAIC context.
    """
    var result = Optional[QAicStream]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_collectiveStream",
            def(
                _DeviceContextPtr[mut=True],
                Pointer[Optional[QAicStream], MutAnyOrigin],
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            Pointer(to=result).as_unsafe_any_origin(),
        )
    )
    return result.unsafe_value()


@inline(.always)
def qaic_register_collective_wait(
    ctx: DeviceContext,
) raises -> Tuple[QAicSemaphore, UInt64]:
    """Arms a device-side consumer wait for a collective's completion.

    Reserves the next collective-completion slot and arms the next main-stream
    submission to wait for the returned semaphore to reach `target`. Pass
    `{semaphore, INC, 1}` as the `qccl_all_reduce` signal_list so the
    collective's completion advances the semaphore to `target`, releasing the
    downstream consumer device-side instead of the host draining via
    `qaic_jit_semaphore_wait`. The returned target is informational (the wait
    is armed on the C++ side).

    Args:
        ctx: The DeviceContext (must be a QAIC context).

    Returns:
        A tuple of (collective completion semaphore, armed target value).

    Raises:
        If the query fails or ctx is not a QAIC context.
    """
    var sem = Optional[QAicSemaphore]()
    var target = UInt64(0)
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_registerCollectiveWait",
            def(
                _DeviceContextPtr[mut=True],
                Pointer[Optional[QAicSemaphore], MutAnyOrigin],
                Pointer[UInt64, MutAnyOrigin],
            ) thin -> _CString[],
        ]()(
            ctx._handle_ptr(),
            Pointer(to=sem).as_unsafe_any_origin(),
            Pointer(to=target).as_unsafe_any_origin(),
        )
    )
    return (sem.unsafe_value(), target)


# ===-----------------------------------------------------------------------===#
# QCCL communicator lifecycle
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qccl_get_unique_id() raises -> QAicQcclUniqueId:
    """Generates a fresh QCCL unique ID for communicator initialization.

    The returned 128-byte ID must be shared (out-of-band) with every rank that
    will participate in the same communicator before they call
    `qccl_comm_init_rank`.

    Returns:
        A populated `QAicQcclUniqueId`.

    Raises:
        If the SDK call fails.
    """
    var result = QAicQcclUniqueId(Array[UInt8, QCCL_UNIQUE_ID_BYTES](fill=0))
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclGetUniqueId",
            def(Pointer[QAicQcclUniqueId, MutAnyOrigin]) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
        )
    )
    return result^


@inline(.always)
def qccl_comm_init_rank(
    jit_device: QAicDevice,
    unique_id: QAicQcclUniqueId,
    rank: UInt32,
    n_ranks: UInt32,
) raises -> QAicQcclComm:
    """Initializes this rank's QCCL communicator.

    Blocking collective: every rank in the communicator must call this with
    matching `unique_id` and `n_ranks` and a distinct `rank` before any of
    them returns. The reference C++ flow (`qccl_nsp_test.cpp`) drives each
    rank from its own host thread.

    Args:
        jit_device: JIT device handle for this rank.
        unique_id: Shared communicator ID (the SDK takes it by value; this
            wrapper passes it via a pointer to the plugin shim, which then
            passes by value to the SDK).
        rank: This rank's index in `[0, n_ranks)`.
        n_ranks: Total number of ranks in the communicator.

    Returns:
        A handle to the initialized communicator.

    Raises:
        If initialization fails.
    """
    var result = Optional[QAicQcclComm]()
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclCommInitRank",
            def(
                Pointer[Optional[QAicQcclComm], MutAnyOrigin],
                Pointer[QAicQcclUniqueId, ImmAnyOrigin],
                QAicDevice,
                UInt32,
                UInt32,
            ) thin -> _CString[],
        ]()(
            Pointer(to=result).as_unsafe_any_origin(),
            Pointer(to=unique_id).as_unsafe_any_origin(),
            jit_device,
            rank,
            n_ranks,
        )
    )
    return result.unsafe_value()


@inline(.always)
def qccl_comm_destroy(comm: QAicQcclComm) raises:
    """Destroys a QCCL communicator.

    Args:
        comm: Communicator handle to destroy.

    Raises:
        If destruction fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclCommDestroy",
            def(QAicQcclComm) thin -> _CString[],
        ]()(
            comm,
        )
    )


# ===-----------------------------------------------------------------------===#
# Point-to-point
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qccl_send(
    stream: QAicStream,
    src_buf: QAicBuf,
    src_buf_offset_elem: UInt64,
    element_data_type: UInt32,
    num_elements: UInt64,
    dst_rank: UInt32,
    comm: QAicQcclComm,
    wait_list: Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
    signal_list: Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
) raises:
    """Sends `num_elements` of `element_data_type` from `src_buf` to `dst_rank`.

    Pass an empty `Optional` for `wait_list` / `signal_list` to skip semaphore
    plumbing.

    Args:
        stream: Stream that owns the operation.
        src_buf: Source buffer.
        src_buf_offset_elem: Element offset into `src_buf`.
        element_data_type: One of `QCCL_DTYPE_*`.
        num_elements: Element count.
        dst_rank: Destination rank.
        comm: Communicator handle.
        wait_list: Optional pointer to a `QAicSemaphoreWaitList`.
        signal_list: Optional pointer to a `QAicSemaphoreSignalList`.

    Raises:
        If the send call fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclSend",
            def(
                QAicStream,
                QAicBuf,
                UInt64,
                UInt32,
                UInt64,
                UInt32,
                QAicQcclComm,
                Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
                Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
            ) thin -> _CString[],
        ]()(
            stream,
            src_buf,
            src_buf_offset_elem,
            element_data_type,
            num_elements,
            dst_rank,
            comm,
            wait_list,
            signal_list,
        )
    )


@inline(.always)
def qccl_recv(
    stream: QAicStream,
    dst_buf: QAicBuf,
    dst_buf_offset_elem: UInt64,
    element_data_type: UInt32,
    num_elements: UInt64,
    src_rank: UInt32,
    comm: QAicQcclComm,
    wait_list: Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
    signal_list: Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
) raises:
    """Receives `num_elements` of `element_data_type` into `dst_buf` from
    `src_rank`. See `qccl_send` for parameter semantics.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclRecv",
            def(
                QAicStream,
                QAicBuf,
                UInt64,
                UInt32,
                UInt64,
                UInt32,
                QAicQcclComm,
                Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
                Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
            ) thin -> _CString[],
        ]()(
            stream,
            dst_buf,
            dst_buf_offset_elem,
            element_data_type,
            num_elements,
            src_rank,
            comm,
            wait_list,
            signal_list,
        )
    )


# ===-----------------------------------------------------------------------===#
# Collectives
# ===-----------------------------------------------------------------------===#


@inline(.always)
def qccl_all_reduce(
    stream: QAicStream,
    src_buf: QAicBuf,
    src_buf_offset_elem: UInt64,
    dst_buf: QAicBuf,
    dst_buf_offset_elem: UInt64,
    element_data_type: UInt32,
    num_elements: UInt64,
    comm: QAicQcclComm,
    reduce_op: UInt32,
    wait_list: Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
    signal_list: Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
) raises:
    """All-reduce `src_buf` into `dst_buf` across the communicator.

    Each rank's `dst_buf` ends up holding the element-wise reduction
    (`reduce_op`) over every rank's `src_buf`.

    Args:
        stream: Stream that owns the operation.
        src_buf: Per-rank source buffer.
        src_buf_offset_elem: Element offset into `src_buf`.
        dst_buf: Per-rank destination buffer.
        dst_buf_offset_elem: Element offset into `dst_buf`.
        element_data_type: One of `QCCL_DTYPE_*`.
        num_elements: Element count.
        comm: Communicator handle.
        reduce_op: One of `QCCL_REDUCE_OP_*`.
        wait_list: Optional `QAicSemaphoreWaitList` pointer.
        signal_list: Optional `QAicSemaphoreSignalList` pointer.

    Raises:
        If the call fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclAllReduce",
            def(
                QAicStream,
                QAicBuf,
                UInt64,
                QAicBuf,
                UInt64,
                UInt32,
                UInt64,
                QAicQcclComm,
                UInt32,
                Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
                Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
            ) thin -> _CString[],
        ]()(
            stream,
            src_buf,
            src_buf_offset_elem,
            dst_buf,
            dst_buf_offset_elem,
            element_data_type,
            num_elements,
            comm,
            reduce_op,
            wait_list,
            signal_list,
        )
    )


@inline(.always)
def qccl_broadcast(
    stream: QAicStream,
    src_buf: QAicBuf,
    src_buf_offset_elem: UInt64,
    dst_buf: QAicBuf,
    dst_buf_offset_elem: UInt64,
    element_data_type: UInt32,
    num_elements: UInt64,
    comm: QAicQcclComm,
    root: UInt32,
    wait_list: Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
    signal_list: Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
) raises:
    """Broadcasts `src_buf` from `root` rank to every rank's `dst_buf`."""
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclBroadcast",
            def(
                QAicStream,
                QAicBuf,
                UInt64,
                QAicBuf,
                UInt64,
                UInt32,
                UInt64,
                QAicQcclComm,
                UInt32,
                Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
                Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
            ) thin -> _CString[],
        ]()(
            stream,
            src_buf,
            src_buf_offset_elem,
            dst_buf,
            dst_buf_offset_elem,
            element_data_type,
            num_elements,
            comm,
            root,
            wait_list,
            signal_list,
        )
    )


@inline(.always)
def qccl_all_gather(
    stream: QAicStream,
    src_buf: QAicBuf,
    src_buf_offset_elem: UInt64,
    dst_buf: QAicBuf,
    dst_buf_offset_elem: UInt64,
    element_data_type: UInt32,
    num_elements: UInt64,
    comm: QAicQcclComm,
    wait_list: Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
    signal_list: Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
) raises:
    """All-gather: every rank's `src_buf` is concatenated into each rank's
    `dst_buf` (rank-major)."""
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclAllGather",
            def(
                QAicStream,
                QAicBuf,
                UInt64,
                QAicBuf,
                UInt64,
                UInt32,
                UInt64,
                QAicQcclComm,
                Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
                Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
            ) thin -> _CString[],
        ]()(
            stream,
            src_buf,
            src_buf_offset_elem,
            dst_buf,
            dst_buf_offset_elem,
            element_data_type,
            num_elements,
            comm,
            wait_list,
            signal_list,
        )
    )


@inline(.always)
def qccl_all_gather_discrete(
    stream: QAicStream,
    src_buf: QAicBuf,
    src_buf_offset_elem: UInt64,
    dst_bufs: Pointer[QAicBuf, ImmAnyOrigin],
    dst_buf_offsets_elem: Pointer[UInt64, ImmAnyOrigin],
    element_data_type: UInt32,
    num_elements: UInt64,
    comm: QAicQcclComm,
    wait_list: Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
    signal_list: Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
) raises:
    """All-gather variant that writes each rank's contribution into its own
    destination buffer (one `QAicBuf *` + element offset per peer rank).

    Args:
        stream: Stream that owns the operation.
        src_buf: This rank's source buffer.
        src_buf_offset_elem: Element offset into `src_buf`.
        dst_bufs: Pointer to an array of `n_ranks` `QAicBuf` handles.
        dst_buf_offsets_elem: Pointer to an array of `n_ranks` element offsets.
        element_data_type: One of `QCCL_DTYPE_*`.
        num_elements: Element count per rank.
        comm: Communicator handle.
        wait_list: Optional pointer to a `QAicSemaphoreWaitList`.
        signal_list: Optional pointer to a `QAicSemaphoreSignalList`.

    Raises:
        If the call fails.
    """
    _checked(
        _get_qaic_function[
            "AsyncRT_DeviceContext_qaic_qcclAllGatherDiscrete",
            def(
                QAicStream,
                QAicBuf,
                UInt64,
                Pointer[QAicBuf, ImmAnyOrigin],
                Pointer[UInt64, ImmAnyOrigin],
                UInt32,
                UInt64,
                QAicQcclComm,
                Optional[Pointer[QAicSemaphoreWaitList, ImmAnyOrigin]],
                Optional[Pointer[QAicSemaphoreSignalList, ImmAnyOrigin]],
            ) thin -> _CString[],
        ]()(
            stream,
            src_buf,
            src_buf_offset_elem,
            dst_bufs,
            dst_buf_offsets_elem,
            element_data_type,
            num_elements,
            comm,
            wait_list,
            signal_list,
        )
    )
