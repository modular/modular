# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# -----------------------------------------------------------------------------
#
# Declarations reproduced from the Qualcomm Cloud AI SDK header jit_qshmem_api.h.
# This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.

from std.ffi import external_call


# QshmemStatus
comptime QSHMEM_SUCCESS: Int32 = 0
comptime QSHMEM_ERROR_INVALID_PARAM: Int32 = 1
comptime QSHMEM_ERROR_AGAIN: Int32 = 2
comptime QSHMEM_ERROR_UNSUPPORTED: Int32 = 3

# QshmemSignalOp
comptime QSHMEM_SIGNAL_SET: UInt32 = 0

# QshmemCmp
comptime QSHMEM_CMP_EQ: UInt32 = 0
comptime QSHMEM_CMP_NE: UInt32 = 1
comptime QSHMEM_CMP_GT: UInt32 = 2
comptime QSHMEM_CMP_GE: UInt32 = 3
comptime QSHMEM_CMP_LT: UInt32 = 4
comptime QSHMEM_CMP_LE: UInt32 = 5

# QshmemTransferOp
comptime QSHMEM_TRANSFER_GET: UInt32 = 0
comptime QSHMEM_TRANSFER_PUT: UInt32 = 1


@fieldwise_init
struct QshmemTimingSample(Copyable, Movable):
    """Mirrors `QshmemTimingSample_t`."""

    var signal_observed: UInt64
    var request_enqueued: UInt64
    var completion_observed: UInt64


@inline(.always)
def qshmem_enqueue(
    op: UInt32,
    dest: Pointer[UInt8, MutAnyOrigin],
    source: Pointer[UInt8, MutAnyOrigin],
    nbytes: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemEnqueue", Int32](op, dest, source, nbytes, pe)


@inline(.always)
def qshmem_enqueue_finish(
    op: UInt32,
    dest: Pointer[UInt8, MutAnyOrigin],
    source: Pointer[UInt8, MutAnyOrigin],
    nbytes: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemEnqueueFinish", Int32](
        op, dest, source, nbytes, pe
    )


@inline(.always)
def qshmem_run() -> Int32:
    return external_call["qshmemRun", Int32]()


@inline(.always)
def qshmem_my_pe() -> Int32:
    return external_call["qshmemMyPe", Int32]()


@inline(.always)
def qshmem_n_pes() -> Int32:
    return external_call["qshmemNPes", Int32]()


@inline(.always)
def qshmem_get_mem(
    dest: Pointer[UInt8, MutAnyOrigin],
    source: Pointer[UInt8, MutAnyOrigin],
    bytes: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemGetMem", Int32](dest, source, bytes, pe)


@inline(.always)
def qshmem_get_mem_nbi(
    dest: Pointer[UInt8, MutAnyOrigin],
    source: Pointer[UInt8, MutAnyOrigin],
    bytes: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemGetMemNbi", Int32](dest, source, bytes, pe)


@inline(.always)
def qshmem_int_get(
    dest: Pointer[Int32, MutAnyOrigin],
    source: Pointer[Int32, MutAnyOrigin],
    nelems: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemIntGet", Int32](dest, source, nelems, pe)


@inline(.always)
def qshmem_float_get(
    dest: Pointer[Float32, MutAnyOrigin],
    source: Pointer[Float32, MutAnyOrigin],
    nelems: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemFloatGet", Int32](dest, source, nelems, pe)


@inline(.always)
def qshmem_uint_get(
    dest: Pointer[UInt32, MutAnyOrigin],
    source: Pointer[UInt32, MutAnyOrigin],
    nelems: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemUintGet", Int32](dest, source, nelems, pe)


@inline(.always)
def qshmem_put_mem(
    dest: Pointer[UInt8, MutAnyOrigin],
    source: Pointer[UInt8, MutAnyOrigin],
    bytes: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemPutMem", Int32](dest, source, bytes, pe)


@inline(.always)
def qshmem_put_mem_nbi(
    dest: Pointer[UInt8, MutAnyOrigin],
    source: Pointer[UInt8, MutAnyOrigin],
    bytes: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemPutMemNbi", Int32](dest, source, bytes, pe)


@inline(.always)
def qshmem_signal_op(
    sig_addr: Pointer[UInt32, MutAnyOrigin],
    value: UInt32,
    op: UInt32,
    pe: Int32,
) -> Int32:
    return external_call["qshmemSignalOp", Int32](sig_addr, value, op, pe)


@inline(.always)
def qshmem_wait_until(
    sig_addr: Pointer[UInt32, MutAnyOrigin],
    cmp: UInt32,
    value: UInt32,
) -> Int32:
    return external_call["qshmemWaitUntil", Int32](sig_addr, cmp, value)


@inline(.always)
def qshmem_fence() -> Int32:
    return external_call["qshmemFence", Int32]()


@inline(.always)
def qshmem_quiet() -> Int32:
    return external_call["qshmemQuiet", Int32]()


@inline(.always)
def qshmem_barrier_all() -> Int32:
    return external_call["qshmemBarrierAll", Int32]()


@inline(.always)
def qshim_qshmem_get_last_timing(
    sample: Pointer[QshmemTimingSample, MutAnyOrigin],
) -> Int32:
    return external_call["qshimQshmemGetLastTiming", Int32](sample)
