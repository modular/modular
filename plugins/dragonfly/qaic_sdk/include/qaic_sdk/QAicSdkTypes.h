// clang-format off
//-----------------------------------------------------------------------------
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries. All rights reserved.
// Confidential and Proprietary - Qualcomm Technologies, Inc. and/or its subsidiaries.
//
//-----------------------------------------------------------------------------
//
// Declarations reproduced from the Qualcomm Cloud AI SDK headers (QAicApi.h,
// QAicApiJit.h, QAicRuntimeTypes.h, QAicTypes.h).
// This file is not covered by the MAX License. See plugins/dragonfly/packaging/NOTICE.

#ifndef QAICDRIVER_QAIC_SDK_QAICSDKTYPES_H
#define QAICDRIVER_QAIC_SDK_QAICSDKTYPES_H

#define QAIC_POW_2(n) (((uint64_t)1) << (n))
#define QAIC_SZ_16 QAIC_POW_2(4)
#define QAIC_SZ_32 QAIC_POW_2(5)
#define QAIC_SZ_64 QAIC_POW_2(6)

using QID = int32_t;
using MHI_ID = int32_t;
using QObjId = uint32_t;
using QAicContextID = uint32_t;

// Opaque handles of the standard runtime API.
struct QAicContext;
struct QAicProgram;
struct QAicQueue;
struct QAicExecObj;
struct QAicEvent;
struct QAicConstants;
struct QAicProgramGroup;
struct QAicQpcObj;
struct QAicAllocator;

// Opaque types from QAIC JIT API
struct QAicDevice;           // JIT device (different from standard API)
struct QAicStream;           // JIT stream
struct QAicBuf;              // JIT buffer
struct QAicDeviceExecutable; // JIT executable
struct QAicSemaphore;        // JIT semaphore
struct QAicCommandBuffer;    // JIT command buffer
struct QAicProfilingHandle;  // JIT profiling handle

enum QLogLevel { QL_DEBUG = 0, QL_INFO = 1, QL_WARN = 2, QL_ERROR = 3 };

using QAicContextProperties_t = uint32_t;

/// Called by the runtime when an event changes state.
using QAicEventCallback = void (*)(QAicEvent *event, uint32_t eventCompletion,
                                   void *userData);

/// Receives each runtime log message. See QAICLogHandle::callback.
using QAicLogCallback = void (*)(QLogLevel logLevel, const char *logMessage,
                                 void *userData);

/// Called by the runtime when a context reports an error.
using QAicErrorHandler = void (*)(QAicContextID contextId, const char *errInfo,
                                  uint32_t errType, const void *errData,
                                  size_t errDataSize, void *userData);

/// One I/O buffer of a standard-API inference.
struct QBuffer {
  size_t size;
  uint8_t *buf;
  uint64_t handle;
  uint32_t offset;
  uint32_t type;
};

/// Pointer and byte size of a block of data, such as an ELF image.
struct QData {
  size_t size;
  uint8_t *data;
};

/// Bit flags for the event states that QAicEventCallback reports.
enum QAicEventCompletionType {
  QAIC_EVENT_ENQUEUED_TO_QUEUE = 0x01,
  QAIC_EVENT_ENQUEUED_TO_DEVICE = 0x02,
  QAIC_EVENT_DEVICE_COMPLETE = 0x04,
  QAIC_EVENT_ERROR = 0x08,
  QAIC_EVENT_DEVICE_CRC_ERROR = 0x10,
  QAIC_EVENT_ALL = 0xFF
};

using QAicExecObjProperties_t = uint32_t;

enum QAicConstantsSource {
  QAIC_CONSTANTS_SOURCE_BUFFER = 0x01,
  QAIC_CONSTANTS_SOURCE_FILE = 0x02,
  QAIC_CONSTANTS_SOURCE_FILE_ZIP = 0x03
};

struct QAicProgramProperties_t {
  uint32_t selectMask;
  uint32_t submitNumRetries;
  uint32_t dataPathTimeoutMs;
  const char *devMapping;
  uint64_t reserved02;
};

struct QAicQueueProperties_t {
  uint32_t properties;
  uint32_t numThreadsPerQueue;
};

struct QAicProgramInfo_t {
  uint32_t numInputs;
  uint32_t numOutputs;
  uint32_t numSegments;
};

struct QAicBufferMappingsV2_t;

struct QAicIoBufferInfoV2_t {
  uint32_t numBufferMappings;
  QAicBufferMappingsV2_t *bufferMappingsV2;
};

struct QAicQpcInfo_t {
  uint32_t numPrograms;
  uint32_t numConstants;
};

struct QAicConstantsProperties_t {
  uint32_t constantsSource; // QAicConstantsSource
  const char *filePath;
};

struct QAicConstantsSegmentInfo_t;

struct QAicConstantsSegmentsInfo_t {
  uint32_t numSegments;
  QAicConstantsSegmentInfo_t *segments;
};

enum QAicAllocatorType {
  QAIC_ALLOCATOR_TYPE_INVALID = 0x0,
  QAIC_ALLOCATOR_TYPE_HEAP_BUFFER = 0x01,
  QAIC_ALLOCATOR_TYPE_DMA_BUFFER = 0x02
};
typedef enum QAicAllocatorType QAicAllocatorType_t;

/// Callbacks of a custom host or DMA allocator.
typedef int (*QAicHeapAllocateCallback)(uint8_t **, size_t, void *);
typedef int (*QAicHeapFreeCallback)(uint8_t *, void *);
typedef int (*QAicDmaAllocateCallback)(uint64_t *, void **, size_t, void *);
typedef int (*QAicDmaFreeCallback)(uint64_t, void *, void *);

struct QAicHeapAllocatorProperties {
  QAicHeapAllocateCallback heapAllocateCb;
  QAicHeapFreeCallback heapFreeCb;
};
typedef struct QAicHeapAllocatorProperties QAicHeapAllocatorProperties_t;

struct QAicDmaAllocatorProperties {
  QAicDmaAllocateCallback dmaAllocateCb;
  QAicDmaFreeCallback dmaFreeCb;
  uint32_t dmaBufferType;
};
typedef struct QAicDmaAllocatorProperties QAicDmaAllocatorProperties_t;

struct QAicAllocatorProperties {
  QAicAllocatorType_t allocatorType;
  void *userData;
  QAicHeapAllocatorProperties_t heapAllocatorProperties;
  QAicDmaAllocatorProperties_t dmaAllocatorProperties;
};
typedef struct QAicAllocatorProperties QAicAllocatorProperties_t;

/// Result code of a runtime API call.
enum QStatus {
  QS_SUCCESS = 0,
  /// Access was refused.
  QS_PERM = 1,
  /// Temporarily unavailable; the call can be retried.
  QS_AGAIN = 2,
  /// Out of memory.
  QS_NOMEM = 3,
  /// The device or resource is in use.
  QS_BUSY = 4,
  /// The device does not exist.
  QS_NODEV = 5,
  /// An argument is not valid.
  QS_INVAL = 6,
  /// No space is left.
  QS_NOSPC = 7,
  /// A file descriptor is not valid.
  QS_BADFD = 8,
  /// The operation did not finish in time.
  QS_TIMEDOUT = 9,
  /// The host and the firmware disagree on the protocol.
  QS_PROTOCOL = 10,
  /// The operation is not supported.
  QS_UNSUPPORTED = 11,
  /// A data transfer failed its CRC check.
  QS_DATA_CRC_ERROR = 12,
  /// The runtime could not reserve an NSP.
  QS_NSP_ALLOC_ERROR = 13,
  /// Unspecified failure on the device.
  QS_DEV_ERROR = 300,
  /// Unspecified failure.
  QS_ERROR = 500,
};

/// Device type filter for device queries.
enum QAicDeviceType {
  QAIC_DEVICE_TYPE_DEFAULT = 0x01 // All device types
};

/// Device state, as reported in QDevInfo.
enum QDevStatus {
  /// The firmware is loading or booting.
  QDS_INITIALIZING = 0,
  /// The device accepts work.
  QDS_READY = 1,
  /// The device is in its functional-safety state and accepts no work.
  QDS_SAFE = 2,
  /// The device has failed.
  QDS_ERROR = 3
};

/// PCIe link capabilities, link state and BAR addresses of a card.
struct QPciExtInfo {
  /// Link speed and width that the card supports.
  unsigned int maxLinkSpeed;
  unsigned int maxLinkWidth;
  /// Link speed and width in use.
  unsigned int currLinkSpeed;
  unsigned int currLinkWidth;
  uint64_t bar2Addr;
  uint64_t bar4Addr;
};

struct QPciInfo {
  /// PCI address of the card: domain, bus, device and function.
  uint16_t domain;
  uint8_t bus;
  uint8_t device;
  uint8_t function;
  /// NUL-terminated PCI class, vendor and device names.
  char classname[128];
  char vendorname[128];
  char devicename[128];
  QPciExtInfo pcieExtInfo;
};

/// Resource counts of a device, or of one resource reservation.
struct QResourceInfo {
  /// -1 for a whole-device query, else the reservation that was queried.
  int32_t QResourceReservationID;
  /// DDR size in KiB.
  uint64_t dramTotal;
  /// Unused DDR in KiB. Device.cpp reports it as free device memory.
  uint64_t dramFree;
  /// Virtual channels: total and unused.
  uint8_t vcTotal;
  uint8_t vcFree;
  /// NSPs: total and unused.
  uint8_t nspTotal;
  uint8_t nspFree;
  /// MCIDs: total and unused.
  uint32_t mcidTotal;
  uint32_t mcidFree;
  /// Device semaphores: total and unused.
  uint32_t semTotal;
  uint32_t semFree;
  /// Physical channels: total and reserved.
  uint8_t pcTotal;
  uint8_t pcReserved;
  uint8_t skuType;
  /// Pads the struct to a multiple of 8 bytes.
  uint8_t padding[5];
};

/// Clock rates and throughput of a device.
struct QPerformanceInfo {
  /// Clock rates in Hz: NSP, DDR, and the compute, memory and system NoCs.
  uint32_t nspFrequencyHz;
  uint32_t ddrFrequencyHz;
  uint32_t compFrequencyHz;
  uint32_t memFrequencyHz;
  uint32_t sysFrequencyHz;
  /// Peak int8 operations per second.
  float peakCompute;
  /// Recent mean DRAM bandwidth in KB/s.
  float dramBw;
  /// High-order byte of the DDR clock rate.
  uint8_t ddrFrequencyHzMSB;
  uint8_t reserved1[3];
  float reserved2;
};

/// Device record of a device status query. Part of QDevInfo.
struct QHostApiInfoDevData {
  uint8_t formatVersion;
  /// Firmware version: major, minor, patch and build. A change in minor or
  /// patch keeps backward compatibility.
  uint8_t fwVersionMajor;
  uint8_t fwVersionMinor;
  uint8_t fwVersionPatch;
  uint8_t fwVersionBuild;
  /// Bit set of firmware features.
  uint64_t fwFeaturesBitmap;
  /// NUL-terminated version strings: firmware image, OEM image, build
  /// variant (for example debug or release), and feature set.
  char fwQCImageVersionString[QAIC_SZ_64];
  char fwOEMImageVersionString[QAIC_SZ_64];
  char fwImageVariantString[QAIC_SZ_64];
  char fwImageFeaturesString[QAIC_SZ_64];
  /// NUL-terminated version string of the secondary boot loader.
  char sblImageString[QAIC_SZ_32];

  uint32_t pvsImageVersion;

  uint32_t hwVersion;

  /// SoC serial number.
  char serial[QAIC_SZ_16];

  uint32_t reserved;

  /// Not used by this driver.
  uint32_t fragmentationStatus;

  /// Version of the network metadata format that the compiler emits. The
  /// minor number also breaks compatibility.
  uint16_t metaVerMaj;
  uint16_t metaVerMin;

  /// Version of the command protocol between the host runtime and the
  /// firmware.
  uint16_t nncCommandProtocolMajorVersion;
  uint16_t nncCommandProtocolMinorVersion;

  /// Mask of defective NSPs.
  uint64_t nspPgMask;

  /// Constant sets: loaded and in use.
  uint32_t numLoadedConsts;

  uint32_t numConstsInUse;

  /// Networks: loaded and active.
  uint8_t numLoadedNWs;

  uint8_t numActiveNWs;

  /// Same data as a separate resource query.
  QResourceInfo resourceInfo;

  QPerformanceInfo performanceInfo;

  /// 1 if DDR pages were marked bad since boot. A reboot retires them.
  uint8_t needResetToRetirePages;
  /// DDR pages retired over the device lifetime, counted at boot.
  uint32_t numRetiredPages;
};

/// NSP firmware version.
struct QHostApiInfoNspVersion {
  /// Version numbers: major, minor, patch and build.
  uint8_t major;
  uint8_t minor;
  uint8_t patch;
  uint8_t build;
  /// NUL-terminated description strings.
  char qc[QAIC_SZ_64];
  char oem[QAIC_SZ_64];
  char variant[QAIC_SZ_64];
};

/// NSP record of a device status query. Part of QDevInfo.
struct QHostApiInfoNspData {
  QHostApiInfoNspVersion nspFwVersion;
};

/// What a device query returns for one device.
struct QDevInfo {
  QDevStatus devStatus;
  QPciInfo pciInfo;
  /// Runtime device ID.
  QID qid;
  /// MHI bus ID.
  MHI_ID mhiId;
  QHostApiInfoDevData devData;
  QHostApiInfoNspData nspData;
  /// Device node name.
  char name[QAIC_SZ_64];
};

// ===== JIT API Types =====

/// JIT device architecture
enum QAicDevNspArch { NSP_ARCH_V68 = 0, NSP_ARCH_V81 = 1 };

/// JIT device attributes
enum QAicJitDeviceAttribute {
  DEV_ATTR_TOTAL_DDR_KB,
  DEV_ATTR_FREE_DDR_KB,
  DEV_ATTR_NSP_ARCH,
  DEV_ATTR_NSP_VA_SPACE_KB,
  DEV_ATTR_UDMA_MAX_BW_KBPS,
  DEV_ATTR_DDR_MAX_BW_KBPS,
  DEV_ATTR_NSP_THREADS,
  DEV_ATTR_THREAD_BITMAP,
  DEV_ATTR_HMX_THREAD_ID,
  DEV_ATTR_ATTRIBUTE_INVALID
};

/// IO data types (for D2D copy element typing)
enum QAicIoDataTypeEnum {
  QAIC_FLOAT_TYPE = 0,
  QAIC_FLOAT16_TYPE = 1,
  QAIC_INT8_Q_TYPE = 2,
  QAIC_UINT8_Q_TYPE = 3,
  QAIC_INT16_Q_TYPE = 4,
  QAIC_INT32_Q_TYPE = 5,
  QAIC_INT32_I_TYPE = 6,
  QAIC_INT64_I_TYPE = 7,
  QAIC_INT8_TYPE = 8,
  QAIC_UINT8_TYPE = 9,
  QAIC_FLOAT64_C_TYPE = 10,
  QAIC_BFLOAT16_TYPE = 11,
  QAIC_FLOAT8_E4M3UZ_TYPE = 12,
  QAIC_TYPE_INVALID = 0xff
};

/// QCCL reduce operations
enum QAicQcclReduceOp {
  QCCL_REDUCE_OP_NOP,
  QCCL_REDUCE_OP_SUM,
  QCCL_REDUCE_OP_INVALID
};

/// Semaphore list wait mode
enum QAicSemaphoreListWaitMode {
  QAIC_SEM_LIST_WAIT_ANY,
  QAIC_SEM_LIST_WAIT_ALL,
};

/// JIT buffer types
enum QAicBufType {
  QAIC_BUFFER_TYPE_DEV_DDR,
  QAIC_BUFFER_TYPE_DEV_TCM,
  QAIC_BUFFER_TYPE_HOST,
  QAIC_BUFFER_TYPE_MAPPED
};

/// JIT buffer I/O types
enum QAicDeviceBufIOType {
  QAIC_DEV_BUF_IO_NONE,
  QAIC_DEV_BUF_IO_READ,
  QAIC_DEV_BUF_IO_WRITE,
  QAIC_DEV_BUF_IO_RW
};

/// JIT buffer direction (must match SDK QDirection in QAicRuntimeTypes.h)
enum QDirection {
  Q_DIR_BI = 0,
  Q_DIR_TO_DEV = 1,
  Q_DIR_FROM_DEV = 2,
  Q_DIR_NONE = 3
};

/// JIT semaphore check operations
enum QAicSemaphoreCheck {
  QAIC_SEM_CHK_EQ,
  QAIC_SEM_CHK_GE,
  QAIC_SEM_CHK_GT,
  QAIC_SEM_CHK_LE,
  QAIC_SEM_CHK_LT
};

/// JIT semaphore operations
enum QAicSemaphoreOp { QAIC_SEM_OP_INIT, QAIC_SEM_OP_INC, QAIC_SEM_OP_DEC };

using QAicComputeUnitBitMap = uint64_t;
using QAicSemaphoreValue_t = uint64_t;
using QAicTimePointUs_t = uint64_t;
using QAicDescriptorIndex_t = uint32_t;
using QAicThreadBitmap_t = uint32_t;

/// JIT device specification
struct QAicDeviceSpec_t {
  uint32_t numComputeUnits;
  uint64_t ddrMemInMB;
  QID qid;
  uint32_t sysTimeoutMilliSec;
  const char *deviceName;
};

/// JIT buffer specification
struct QAicBufSpec_t {
  QAicBufType type;
  QAicDeviceBufIOType ioType;
  uint64_t size;
  uint32_t align;
  QAicComputeUnitBitMap computeUnitBitMap;
};

/// JIT stream properties
struct QAicJitStreamProperties_t {
  uint64_t reserved;
};

/// JIT semaphore wait
struct QAicSemaphoreWait_t {
  QAicSemaphore *sem;
  QAicSemaphoreCheck check;
  QAicSemaphoreValue_t value;
};

/// JIT semaphore signal
struct QAicSemaphoreSignal_t {
  QAicSemaphore *sem;
  QAicSemaphoreOp op;
  QAicSemaphoreValue_t operand;
};

/// QCCL unique ID for communicator initialization
#define QCCL_UNIQUE_ID_BYTES 128
struct QAicQcclUniqueId {
  char data[QCCL_UNIQUE_ID_BYTES];
};

/// QCCL communicator (opaque)
struct QAicQcclComm;

/// qshmem group ID for communicator initialization
#define QSHMEM_UNIQUE_ID_BYTES 128
struct QAicQshmemUniqueId {
  char data[QSHMEM_UNIQUE_ID_BYTES];
};

/// qshmem communicator (opaque)
struct QAicQshmemComm;

/// Memory kind of a collective qshmem allocation.
enum QAicQshmemMallocKind_t {
  QAIC_QSHMEM_ALLOC_DATA = 0,
  QAIC_QSHMEM_ALLOC_SIGNAL = 1,
  QAIC_QSHMEM_ALLOC_TCM = 2,
};

/// JIT semaphore status (returned by qaicJitSemaphoreQuery)
struct QAicJitSemaphoreStatus_t {
  QAicSemaphoreValue_t semValue;
  QAicTimePointUs_t lastUpdateTpUs;
};

/// JIT profiling type
enum QAicProfilingTypeEnum {
  QAIC_PROFILING_TYPE_RESERVED = 0x00,
  QAIC_PROFILING_INFERENCE_LATENCY_TYPE = 0x1,
  QAIC_PROFILING_INFERENCE_TRACE_TYPE = 0x2,
  QAIC_PROFILING_INFERENCE_RAW_DEVICE_STATS_TYPE = 0x3,
  QAIC_PROFILING_TYPE_MAX = QAIC_PROFILING_INFERENCE_RAW_DEVICE_STATS_TYPE
};

/// JIT profiling properties
struct QAicJitProfilingProperties_t {
  QAicProfilingTypeEnum type;
  const char *fileNamePrefix;
  const char *profilingDir;
  uint32_t reserved[8];
};

/// JIT device executable type
enum QAicDeviceExecutableType {
  QAIC_DEV_EXE_TYPE_SHARED_LIB = 0,
  QAIC_DEV_EXE_TYPE_COMMON_SHARED_LIB = 1,
};

/// JIT device executable attributes (for loading ELF binaries)
struct QAicDeviceExecutableAttributes_t {
  const char *name;
  QAicDeviceExecutableType type;
  QData binary;
};

/// JIT buffer residency options
enum QAicDevBufferResidency {
  QAIC_DEV_BUF_RESIDENT_CMD,
  QAIC_DEV_BUF_RESIDENT_CMD_BUF,
  QAIC_DEV_BUF_RESIDENT_KEEP,
};

/// JIT buffer map rule
enum QAicDevBufferMapRule {
  QAIC_DEV_BUF_AUTO_MAP = 0,
  QAIC_DEV_BUF_DEFERRED_MAP = 1,
};

/// JIT buffer virtual address mode
enum QAicDevBufferAddrMode {
  // 32-bit VA mode (default); the only mode supported on AI 100.
  QAIC_DEV_BUF_ADDR_MODE_HSV32 = 0,
  // Extended 39-bit VA mode (DDR buffers on newer NSP archs only).
  QAIC_DEV_BUF_ADDR_MODE_HSV39 = 1,
};

/// JIT buffer descriptor for command buffer
struct QAicBufferDescriptor_t {
  QAicBuf *buffer;
  uint64_t offset;
  uint64_t length;
  QAicDevBufferResidency residency;
  uint32_t mapRule : 1;
  // Must be QAIC_DEV_BUF_ADDR_MODE_HSV32 on AI 100.
  QAicDevBufferAddrMode addrMode;
};

/// JIT semaphore wait list
struct QAicSemaphoreWaitList_t {
  uint32_t count;
  QAicSemaphoreWait_t *semWaitList;
};

/// JIT semaphore signal list
struct QAicSemaphoreSignalList_t {
  uint32_t count;
  QAicSemaphoreSignal_t *semSignalList;
};

/// JIT command buffer copy parameters
struct QAicCopyBufferParams_t {
  QAicDescriptorIndex_t sourceIndex;
  QAicDescriptorIndex_t targetIndex;
  uint64_t sourceOffset;
  uint64_t targetOffset;
  uint64_t length;
  const QAicSemaphoreWaitList_t *semWaitList;
  const QAicSemaphoreSignalList_t *semSignalList;
};

/// JIT dispatch parameters for kernel execution
struct QAicDispatchParams_t {
  const char *funcName;                 // Function name in the kernel
  QAicThreadBitmap_t threadBitmap;      // Thread mask for execution
  uint32_t argCount;                    // Number of arguments
  const QAicDescriptorIndex_t *argList; // Buffer descriptor indices
  const QAicSemaphoreWaitList_t *semWaitList;
  const QAicSemaphoreSignalList_t *semSignalList;
  const char *printName; // For profiling/debugging
};

#endif // QAICDRIVER_QAIC_SDK_QAICSDKTYPES_H
