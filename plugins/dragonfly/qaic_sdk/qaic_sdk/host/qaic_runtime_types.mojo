# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries. All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc. and/or its subsidiaries.
#
# -----------------------------------------------------------------------------
#
# Declarations reproduced from the Qualcomm Cloud AI SDK headers QAicApiJit.h,
# QAicApi.h, QAicRuntimeTypes.h and QAicTypes.h.
# This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.


struct _QAicContext:
    pass


struct _QAicDevice:
    pass


struct _QAicStream:
    pass


struct _QAicCommandBuffer:
    pass


struct _QAicJitFunction:
    pass


struct _QAicQcclComm:
    pass


struct _QAicSemaphore:
    pass


struct _QAicQshmemComm:
    pass


comptime QAicContext = Pointer[_QAicContext, MutUnsafeUntrackedOrigin]
comptime QAicDevice = Pointer[_QAicDevice, MutUnsafeUntrackedOrigin]
comptime QAicStream = Pointer[_QAicStream, MutUnsafeUntrackedOrigin]
comptime QAicCommandBuffer = Pointer[
    _QAicCommandBuffer, MutUnsafeUntrackedOrigin
]
comptime QAicJitFunction = Pointer[_QAicJitFunction, MutUnsafeUntrackedOrigin]
comptime QAicQcclComm = Pointer[_QAicQcclComm, MutUnsafeUntrackedOrigin]
comptime QAicSemaphore = Pointer[_QAicSemaphore, MutUnsafeUntrackedOrigin]
comptime QAicQshmemComm = Pointer[_QAicQshmemComm, MutUnsafeUntrackedOrigin]
comptime QAicDescriptorIndex = UInt32
comptime QAicComputeUnitBitMap = UInt64
comptime QAicThreadBitmap = UInt32

# Buffer type
comptime QAIC_BUFFER_TYPE_DEV_DDR: UInt32 = 0
comptime QAIC_BUFFER_TYPE_DEV_TCM: UInt32 = 1
comptime QAIC_BUFFER_TYPE_HOST: UInt32 = 2
comptime QAIC_BUFFER_TYPE_MAPPED: UInt32 = 3

# Buffer IO type
comptime QAIC_DEV_BUF_IO_NONE: UInt32 = 0
comptime QAIC_DEV_BUF_IO_READ: UInt32 = 1
comptime QAIC_DEV_BUF_IO_WRITE: UInt32 = 2
comptime QAIC_DEV_BUF_IO_RW: UInt32 = 3

# JIT device attribute
comptime QAIC_DEV_ATTR_TOTAL_DDR_KB: UInt32 = 0
comptime QAIC_DEV_ATTR_FREE_DDR_KB: UInt32 = 1
comptime QAIC_DEV_ATTR_NSP_ARCH: UInt32 = 2
comptime QAIC_DEV_ATTR_NSP_VA_SPACE_KB: UInt32 = 3
comptime QAIC_DEV_ATTR_UDMA_MAX_BW_KBPS: UInt32 = 4
comptime QAIC_DEV_ATTR_DDR_MAX_BW_KBPS: UInt32 = 5
comptime QAIC_DEV_ATTR_NSP_THREADS: UInt32 = 6
comptime QAIC_DEV_ATTR_THREAD_BITMAP: UInt32 = 7
comptime QAIC_DEV_ATTR_HMX_THREAD_ID: UInt32 = 8

# QDirection
comptime QAIC_COPY_BIDIRECTIONAL: UInt32 = 0  # Q_DIR_BI
comptime QAIC_COPY_TO_DEVICE: UInt32 = 1  # Q_DIR_TO_DEV
comptime QAIC_COPY_FROM_DEVICE: UInt32 = 2  # Q_DIR_FROM_DEV

# Profiling type
comptime QAIC_PROFILING_TYPE_RESERVED: UInt32 = 0x00
comptime QAIC_PROFILING_INFERENCE_LATENCY_TYPE: UInt32 = 0x01
comptime QAIC_PROFILING_INFERENCE_TRACE_TYPE: UInt32 = 0x02
comptime QAIC_PROFILING_INFERENCE_RAW_DEVICE_STATS_TYPE: UInt32 = 0x03

comptime QCCL_UNIQUE_ID_BYTES: Int = 128


@fieldwise_init
struct QAicQcclUniqueId(Copyable, Movable):
    """Mirrors `QAicQcclUniqueId`."""

    var data: Array[UInt8, QCCL_UNIQUE_ID_BYTES]


@fieldwise_init
struct QAicSemaphoreWait(TrivialRegisterPassable):
    """Mirrors `QAicSemaphoreWait_t`."""

    var sem: QAicSemaphore
    var check: UInt32  # QAicSemaphoreCheck_t (enum)
    var value: UInt64  # QAicSemaphoreValue_t


@fieldwise_init
struct QAicSemaphoreWaitList(TrivialRegisterPassable):
    """Mirrors `QAicSemaphoreWaitList_t`."""

    var count: UInt32

    @__allow_legacy_any_origin_fields
    var sem_wait_list: Pointer[QAicSemaphoreWait, MutAnyOrigin]


@fieldwise_init
struct QAicSemaphoreSignal(TrivialRegisterPassable):
    """Mirrors `QAicSemaphoreSignal_t`."""

    var sem: QAicSemaphore
    var op: UInt32  # QAicSemaphoreOp_t (enum)
    var operand: UInt64  # QAicSemaphoreValue_t


@fieldwise_init
struct QAicSemaphoreSignalList(TrivialRegisterPassable):
    """Mirrors `QAicSemaphoreSignalList_t`."""

    var count: UInt32

    @__allow_legacy_any_origin_fields
    var sem_signal_list: Pointer[QAicSemaphoreSignal, MutAnyOrigin]


# QAicQcclReduceOp_t
comptime QCCL_REDUCE_OP_NOP: UInt32 = 0
comptime QCCL_REDUCE_OP_SUM: UInt32 = 1
comptime QCCL_REDUCE_OP_INVALID: UInt32 = 2

# QAicSemaphoreOp_t
comptime QAIC_SEM_OP_INIT: UInt32 = 0
comptime QAIC_SEM_OP_INC: UInt32 = 1
comptime QAIC_SEM_OP_DEC: UInt32 = 2

# QAicSemaphoreCheck_t
comptime QAIC_SEM_CHK_EQ: UInt32 = 0
comptime QAIC_SEM_CHK_GE: UInt32 = 1
comptime QAIC_SEM_CHK_GT: UInt32 = 2
comptime QAIC_SEM_CHK_LE: UInt32 = 3
comptime QAIC_SEM_CHK_LT: UInt32 = 4

# QAicIoDataTypeEnum
comptime QCCL_DTYPE_FLOAT: UInt32 = 0
comptime QCCL_DTYPE_FLOAT16: UInt32 = 1
comptime QCCL_DTYPE_INT8_Q: UInt32 = 2
comptime QCCL_DTYPE_UINT8_Q: UInt32 = 3
comptime QCCL_DTYPE_INT16_Q: UInt32 = 4
comptime QCCL_DTYPE_INT32_Q: UInt32 = 5
comptime QCCL_DTYPE_INT32_I: UInt32 = 6
comptime QCCL_DTYPE_INT64_I: UInt32 = 7
comptime QCCL_DTYPE_INT8: UInt32 = 8
comptime QCCL_DTYPE_UINT8: UInt32 = 9
comptime QCCL_DTYPE_FLOAT64_C: UInt32 = 10
comptime QCCL_DTYPE_BFLOAT16: UInt32 = 11
comptime QCCL_DTYPE_FLOAT8_E4M3UZ: UInt32 = 12

comptime QSHMEM_UNIQUE_ID_BYTES: Int = 128


@fieldwise_init
struct QAicQshmemUniqueId(Copyable, Movable):
    """Mirrors `QAicQshmemUniqueId`."""

    var data: Array[UInt8, QSHMEM_UNIQUE_ID_BYTES]


# QAicQshmemMallocKind_t
comptime QSHMEM_ALLOC_DATA: UInt32 = 0
comptime QSHMEM_ALLOC_SIGNAL: UInt32 = 1
comptime QSHMEM_ALLOC_TCM: UInt32 = 2


struct _QAicBuf:
    pass


comptime QAicBuf = Pointer[_QAicBuf, MutUnsafeUntrackedOrigin]

# QAicIoDataTypeEnum
comptime _QAIC_FLOAT16_TYPE: UInt32 = 1
comptime _QAIC_INT32_I_TYPE: UInt32 = 6
comptime _QAIC_INT64_I_TYPE: UInt32 = 7
comptime _QAIC_BFLOAT16_TYPE: UInt32 = 11
