// clang-format off
//-----------------------------------------------------------------------------
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries. All rights reserved.
// Confidential and Proprietary - Qualcomm Technologies, Inc. and/or its subsidiaries.
//
//-----------------------------------------------------------------------------
//
// Declarations reproduced from the Qualcomm Cloud AI SDK headers (QAicApi.h, QAicApiJit.h).
// This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.

// Device enumeration and information
QAIC_FUNC(qaicGetDeviceIds, QStatus, QAicDeviceType, uint32_t, QID *, uint32_t *)
QAIC_FUNC(qaicGetDeviceInfo, QStatus, QID, QDevInfo *)
QAIC_FUNC(qaicGetDeviceInfoV2, QStatus, QID, QDevInfo *)
QAIC_FUNC(qaicGetResourceInfo, QStatus, QID, QResourceInfo *)
QAIC_FUNC(qaicGetPerformanceInfo, QStatus, QID, QPerformanceInfo *)

// Context management
QAIC_FUNC(qaicCreateContext, QStatus, QAicContext **, const QAicContextProperties_t *, uint32_t, const QID *, QAicLogCallback, void *, QAicErrorHandler, void *)
QAIC_FUNC(qaicReleaseContext, QStatus, QAicContext *)
QAIC_FUNC(qaicGetContextId, QStatus, QAicContext *, QAicContextID *)
QAIC_FUNC(qaicSetLogLevel, QStatus, const QAicContext *, QLogLevel)

// Program management
QAIC_FUNC(qaicCreateProgram, QStatus, const QAicContext *, QAicProgram **, const char *, const QAicQpcObj *)
QAIC_FUNC(qaicReleaseProgram, QStatus, QAicProgram *)
QAIC_FUNC(qaicLoadProgram, QStatus, const QAicProgram *)
QAIC_FUNC(qaicProgramGetId, QStatus, QAicProgram *, QObjId *)
QAIC_FUNC(qaicGetProgramInfo, QStatus, const QAicProgram *, QAicProgramInfo_t *)
QAIC_FUNC(qaicProgramGetIoBufferInfo, QStatus, const QAicProgram *, QAicIoBufferInfoV2_t *)
QAIC_FUNC(qaicProgramGetInferenceCompletedCount, QStatus, const QAicProgram *, uint64_t *)

// Queue management
QAIC_FUNC(qaicCreateQueue, QStatus, const QAicContext *, QAicQueue **, const QAicQueueProperties_t *, QID)
QAIC_FUNC(qaicReleaseQueue, QStatus, QAicQueue *)
QAIC_FUNC(qaicQueuePropertiesInitDefault, QStatus, QAicQueueProperties_t *)
QAIC_FUNC(qaicEnqueueBarrier, QStatus, const QAicQueue *, const QAicEvent *)
QAIC_FUNC(qaicFlushQueue, QStatus, const QAicQueue *)

// ExecObj management
QAIC_FUNC(qaicCreateExecObj, QStatus, const QAicQueue *, QAicExecObj **, QAicProgram *, const QData *, QAicExecObjProperties_t)
QAIC_FUNC(qaicReleaseExecObj, QStatus, QAicExecObj *)
QAIC_FUNC(qaicExecObjSetData, QStatus, const QAicExecObj *, const QData *)
QAIC_FUNC(qaicExecObjWaitForCompletion, QStatus, const QAicExecObj *, uint32_t)
QAIC_FUNC(qaicExecObjGetId, QStatus, QAicExecObj *, uint32_t *)
QAIC_FUNC(qaicExecObjSetCompletionCallback, QStatus, const QAicExecObj *, QAicEventCallback, void *)
QAIC_FUNC(qaicExecObjGetIoBuffers, QStatus, const QAicExecObj *, uint32_t *, QBuffer **)
QAIC_FUNC(qaicEnqueueExecObj, QStatus, const QAicQueue *, const QAicExecObj *)

// Buffer management
QAIC_FUNC(qaicAllocateBuffers, QStatus, QAicAllocator *, uint32_t, QBuffer *)
QAIC_FUNC(qaicReleaseBuffers, QStatus, QAicAllocator *, uint32_t, QBuffer *)
QAIC_FUNC(qaicCreateAllocator, QStatus, const QAicContext *, const QAicAllocatorProperties_t *, QAicAllocator **)
QAIC_FUNC(qaicReleaseAllocator, QStatus, QAicAllocator *)
QAIC_FUNC(qaicAllocatorPropertiesInitDefault, QStatus, QAicAllocatorProperties_t *)

// Event management
QAIC_FUNC(qaicCreateEvent, QStatus, const QAicContext *, QAicEvent **, QAicEventCompletionType, QAicEventCallback, void *)
QAIC_FUNC(qaicReleaseEvent, QStatus, QAicEvent *)
QAIC_FUNC(qaicEventAddCallback, QStatus, const QAicEvent *, QAicEventCallback, void *)
QAIC_FUNC(qaicEventRemoveCallback, QStatus, const QAicEvent *, QAicEventCallback)
QAIC_FUNC(qaicEventClear, QStatus, const QAicEvent *)

// QPC management
QAIC_FUNC(qaicOpenQpc, QStatus, QAicQpcObj **, const uint8_t *, size_t, QAicConstantsSource)
QAIC_FUNC(qaicOpenQpcFile, QStatus, QAicQpcObj **, const char *)
QAIC_FUNC(qaicCloseQpc, QStatus, QAicQpcObj *)
QAIC_FUNC(qaicQpcGetInfo, QStatus, const QAicQpcObj *, const QAicQpcInfo_t **)
QAIC_FUNC(qaicQpcGetIoBufferInfoV2, QStatus, const QAicQpcObj *, QAicIoBufferInfoV2_t *)

// Constants management
QAIC_FUNC(qaicCreateConstants, QStatus, const QAicContext *, QAicConstants **, QID, const char *, const QAicConstantsProperties_t *, const QAicQpcObj *)
QAIC_FUNC(qaicReleaseConstants, QStatus, QAicConstants *)
QAIC_FUNC(qaicLoadConstantsSegmentFromBuffer, QStatus, const QAicConstants *, const char *, const uint8_t *, size_t)
QAIC_FUNC(qaicLoadConstantsSegmentFromFile, QStatus, const QAicConstants *, const char *, const char *)
QAIC_FUNC(qaicGetConstantsSegmentsInfo, QStatus, const QAicConstants *, QAicConstantsSegmentsInfo_t **)
QAIC_FUNC(qaicConstantsGetId, QStatus, QAicConstants *, QObjId *)
QAIC_FUNC(qaicConstantsPropertiesInitDefault, QStatus, QAicConstantsProperties_t *)

// Utility functions
QAIC_FUNC(qaicGetAicVersion, QStatus, uint16_t *, uint16_t *, const char **, const char **)

// ===== JIT API Functions =====

// JIT Device & Stream Management
QAIC_FUNC(qaicJitDeviceCreate, QStatus, QAicContext *, const QAicDeviceSpec_t *, QAicDevice **)
QAIC_FUNC(qaicJitDeviceFree, QStatus, QAicDevice *)
QAIC_FUNC(qaicJitDeviceGetAttribute, QStatus, QAicDevice *, QAicJitDeviceAttribute, int64_t *)
QAIC_FUNC(qaicJitStreamCreate, QStatus, QAicDevice *, QAicStream **, QAicJitStreamProperties_t *)
QAIC_FUNC(qaicJitStreamFree, QStatus, QAicStream *)

// JIT Buffer Management
QAIC_FUNC(qaicJitDeviceBufferAlloc, QStatus, QAicDevice *, const QAicBufSpec_t *, QAicBuf **)
QAIC_FUNC(qaicJitBufferFree, QStatus, QAicBuf *)
QAIC_FUNC(qaicJitDeviceBufferMap, QStatus, QAicBuf *, uint64_t, QDirection, uint64_t, QAicBuf **)
QAIC_FUNC(qaicJitBufferGetHostInfo, QStatus, const QAicBuf *, QData *)
QAIC_FUNC(qaicJitDeviceBufferRemap, QStatus, QAicBuf *, QAicBuf *, uint64_t, QDirection, uint64_t)
QAIC_FUNC(qaicJitDeviceBufferSyncMapped, QStatus, QAicBuf *)
QAIC_FUNC(qaicJitDeviceBufferCopy, QStatus, const QAicBuf *, const QData *, QDirection, uint64_t)
QAIC_FUNC(qaicJitD2DBufferCopy, QStatus, QAicStream *, QAicStream *, QAicBuf *, uint64_t, QAicBuf *, uint64_t, QAicIoDataTypeEnum, uint64_t, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)

// JIT Executable Management
QAIC_FUNC(qaicJitDeviceExecutableCreate, QStatus, QAicDevice *, const QAicDeviceExecutableAttributes_t *, QAicDeviceExecutable **)
QAIC_FUNC(qaicJitDeviceExecutableFree, QStatus, QAicDeviceExecutable *)

// JIT Semaphore Management
QAIC_FUNC(qaicJitSemaphoreCreate, QStatus, QAicSemaphoreValue_t, QAicSemaphore **)
QAIC_FUNC(qaicJitSemaphoreWaitTimeout, QStatus, QAicSemaphoreWait_t *, const uint32_t *)
QAIC_FUNC(qaicJitSemaphoreListWaitTimeout, QStatus, QAicSemaphoreWaitList_t *, QAicSemaphoreListWaitMode, const uint32_t *)
QAIC_FUNC(qaicJitSemaphoreSignal, QStatus, QAicSemaphoreSignal_t *)
QAIC_FUNC(qaicJitSemaphoreQuery, QStatus, QAicSemaphore *, QAicJitSemaphoreStatus_t *)
QAIC_FUNC(qaicJitSemaphoreFree, QStatus, QAicSemaphore *)

// JIT Command Buffer Management
QAIC_FUNC(qaicJitCommandBufferCreate, QStatus, QAicDevice *, const QAicComputeUnitBitMap *, QAicCommandBuffer **)
QAIC_FUNC(qaicJitCommandBufferBegin, QStatus, QAicCommandBuffer *)
QAIC_FUNC(qaicJitCommandSemaphoreCreate, QStatus, QAicCommandBuffer *, QAicSemaphoreValue_t, QAicSemaphore **)
QAIC_FUNC(qaicJitCommandBufferDispatch, QStatus, QAicCommandBuffer *, QAicDeviceExecutable *, const QAicDispatchParams_t *)
QAIC_FUNC(qaicJitCommandBufferPushBufferDescriptor, QStatus, QAicCommandBuffer *, const QAicBufferDescriptor_t *, QAicDescriptorIndex_t *)
QAIC_FUNC(qaicJitCommandBufferEnd, QStatus, QAicCommandBuffer *)
QAIC_FUNC(qaicJitCommandBufferFree, QStatus, QAicCommandBuffer *)

// JIT Command Buffer Submission
QAIC_FUNC(qaicJitCommandBuffersSubmit, QStatus, QAicStream *, uint32_t, QAicCommandBuffer *const *, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)
QAIC_FUNC(qaicJitCommandBufferPushLocalStorage, QStatus, QAicCommandBuffer *, const uint8_t *, uint32_t, QAicDescriptorIndex_t *)

// JIT Semaphore List Signal
QAIC_FUNC(qaicJitSemaphoreListSignal, QStatus, QAicSemaphoreSignalList_t *)

// JIT Command Buffer Copy
QAIC_FUNC(qaicJitCommandBufferCopyBuffer, QStatus, QAicCommandBuffer *, const QAicCopyBufferParams_t *)

// JIT Profiling
QAIC_FUNC(qaicJitProfilingStart, QStatus, QAicProfilingHandle **, QAicDevice *, uint32_t, QAicJitProfilingProperties_t)
QAIC_FUNC(qaicJitProfilingStop, QStatus, QAicProfilingHandle *)

// ===== QCCL (Collective Communication) API Functions =====

QAIC_FUNC(qaicQcclGetUniqueId, QStatus, QAicQcclUniqueId *)
QAIC_FUNC(qaicQcclCommInitRank, QStatus, QAicQcclUniqueId, QAicDevice *, uint32_t, uint32_t, QAicQcclComm **)
QAIC_FUNC(qaicQcclCommDestroy, QStatus, QAicQcclComm *)
QAIC_FUNC(qaicQcclSend, QStatus, QAicStream *, QAicBuf *, uint64_t, QAicIoDataTypeEnum, uint64_t, uint32_t, QAicQcclComm *, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)
QAIC_FUNC(qaicQcclRecv, QStatus, QAicStream *, QAicBuf *, uint64_t, QAicIoDataTypeEnum, uint64_t, uint32_t, QAicQcclComm *, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)
QAIC_FUNC(qaicQcclAllReduce, QStatus, QAicStream *, QAicBuf *, uint64_t, QAicBuf *, uint64_t, QAicIoDataTypeEnum, uint64_t, QAicQcclComm *, QAicQcclReduceOp, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)
QAIC_FUNC(qaicQcclBroadcast, QStatus, QAicStream *, QAicBuf *, uint64_t, QAicBuf *, uint64_t, QAicIoDataTypeEnum, uint64_t, QAicQcclComm *, uint32_t, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)
QAIC_FUNC(qaicQcclAllGather, QStatus, QAicStream *, QAicBuf *, uint64_t, QAicBuf *, uint64_t, QAicIoDataTypeEnum, uint64_t, QAicQcclComm *, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)
QAIC_FUNC(qaicQcclAllGatherDiscrete, QStatus, QAicStream *, QAicBuf *, uint64_t, QAicBuf *const *, const uint64_t *, QAicIoDataTypeEnum, uint64_t, QAicQcclComm *, const QAicSemaphoreWaitList_t *, const QAicSemaphoreSignalList_t *)

// ===== qshmem API Functions =====

QAIC_FUNC_OPTIONAL(qaicJitQshmemGetUniqueId, QStatus, QAicQshmemUniqueId *)
QAIC_FUNC_OPTIONAL(qaicJitQshmemCommInitRank, QStatus, QAicQshmemUniqueId, QAicDevice *, uint32_t, uint32_t, uint32_t, QAicQshmemComm **)
QAIC_FUNC_OPTIONAL(qaicJitQshmemMalloc, QStatus, QAicQshmemComm *, QAicDevice *, uint32_t, uint64_t, QAicQshmemMallocKind_t, QAicBuf **)
QAIC_FUNC_OPTIONAL(qaicJitQshmemFinalize, QStatus, QAicQshmemComm *)
