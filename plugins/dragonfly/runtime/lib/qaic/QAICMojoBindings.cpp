//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
//
// QAIC Mojo Bindings — exported by the plugin shared library so the mojo
// JIT linker can resolve them at runtime via EPCDynamicLibrarySearchGenerator.
//
// These are the extern "C" functions that the Mojo _qaic module calls
// (e.g. qaic_get_jit_device, qaic_load_jit_function, etc.).  They were
// previously compiled into AsyncRTMojoBindings.so behind
// #ifdef MODULAR_ENABLE_QUALCOMM.  Now they live in the QAIC plugin .so.
//
//===----------------------------------------------------------------------===//

#include "qaic/QAICDeviceContext.h"

#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "Support/ErrorOr.h"
#include "Support/SymbolExport.h"
#include "Support/max_license/Profiling/ProfileRange.h"

#include <cstdlib>
#include <cstring>
#include <string>

using namespace M;
using namespace M::Driver;

// ---------- helpers --------------------------------------------------------

// Make a malloc'd copy of the string, so that the caller (Mojo) can safely
// free the pointer via AsyncRT_DeviceContext_strfree. Matches the contract
// used by MLRT/Driver/DeviceContext/MojoBindings.cpp.
static const char *raiseError(const std::string &msg) {
  return strdup(msg.c_str());
}

static const char *checkSuccess(ErrorOrSuccess result) {
  if (result.isError())
    return raiseError(result.getError());
  return nullptr;
}

// Resolve the global QAIC driver singleton. Returns {driver, nullptr} on
// success, {nullptr, error_string} on failure.
static std::pair<const QAICDriver *, const char *> resolveDriver() {
  auto driverOr = QAICDriver::get();
  if (driverOr.isError())
    return {nullptr, raiseError(driverOr.getError())};
  return {&driverOr.get(), nullptr};
}

// Translate a QStatus to a const char* error string (nullptr on success).
static const char *qaicStatus(QStatus status, const char *context) {
  if (status == QS_SUCCESS)
    return nullptr;
  return raiseError(std::string(context) + ": " + QStatusToString(status));
}

// ---------- context --------------------------------------------------------

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_context(void **result, DeviceContext *ctx) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_context", M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  *result = verifiedCtx->driverContext();
  return nullptr;
}

// ---------- JIT device -----------------------------------------------------

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_getJitDevice(void **result, DeviceContext *ctx) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_getJitDevice",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  auto deviceOrErr = verifiedCtx->getJitDevice();
  if (deviceOrErr.isError())
    return raiseError(deviceOrErr.getError());
  *result = deviceOrErr.get();
  return nullptr;
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_createJitDevice(
    void **result, void *qaicCtx, uint32_t numComputeUnits, uint32_t ddrMemInMB,
    uint32_t qid, uint32_t sysTimeoutMilliSec, const char *deviceName) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_createJitDevice",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;

  QAicDeviceSpec_t spec = {};
  spec.numComputeUnits = numComputeUnits;
  spec.ddrMemInMB = ddrMemInMB;
  spec.qid = qid;
  spec.sysTimeoutMilliSec = sysTimeoutMilliSec;
  spec.deviceName = deviceName;

  QAicDevice *jitDevice = nullptr;
  if (const char *e = qaicStatus(
          driver->qaicJitDeviceCreate(static_cast<QAicContext *>(qaicCtx),
                                      &spec, &jitDevice),
          "qaicJitDeviceCreate"))
    return e;
  *result = jitDevice;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_releaseJitDevice(void *jitDevice) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_releaseJitDevice",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (jitDevice == nullptr)
    return nullptr;
  return qaicStatus(
      driver->qaicJitDeviceFree(static_cast<QAicDevice *>(jitDevice)),
      "qaicJitDeviceFree");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_getJitDeviceAttribute(
    int64_t *result, void *jitDevice, uint32_t attr) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_getJitDeviceAttribute",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicJitDeviceGetAttribute(
                        static_cast<QAicDevice *>(jitDevice),
                        static_cast<QAicJitDeviceAttribute>(attr), result),
                    "qaicJitDeviceGetAttribute");
}

// ---------- JIT stream -----------------------------------------------------

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_createJitStream(void **result, void *jitDevice) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_createJitStream",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QAicJitStreamProperties_t props = {0};
  QAicStream *stream = nullptr;
  if (const char *e =
          qaicStatus(driver->qaicJitStreamCreate(
                         static_cast<QAicDevice *>(jitDevice), &stream, &props),
                     "qaicJitStreamCreate"))
    return e;
  *result = stream;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_releaseJitStream(void *jitStream) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_releaseJitStream",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (jitStream == nullptr)
    return nullptr;
  return qaicStatus(
      driver->qaicJitStreamFree(static_cast<QAicStream *>(jitStream)),
      "qaicJitStreamFree");
}

// ---------- JIT buffers ----------------------------------------------------

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_getJitBuffer(DeviceContext *ctx, void *ptr,
                                        void **result, uint64_t *offset,
                                        uint64_t *size) {
  // No profile span, for the reason QAICDeviceContext::lookupJitBuffer has
  // none: a sub-microsecond lookup on the kernel launch path.
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");

  auto optLookup = verifiedCtx->lookupJitBuffer(ptr);
  if (!optLookup)
    return raiseError("device pointer not found in JIT buffer map");

  *result = optLookup->ddrBuffer;
  *offset = optLookup->offset;
  *size = optLookup->size;
  return nullptr;
}

// Whether host copies are stream-ordered (QAIC_ASYNC_D2H=1).
MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_asyncHostCopies(bool *outEnabled) {
  *outEnabled = QAICDeviceContext::asyncHostCopies();
  return nullptr;
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_allocateJitBuffer(
    void **result, DeviceContext *ctx, void *jitDevice, uint32_t bufType,
    uint32_t ioType, uint64_t size, uint32_t align,
    uint64_t computeUnitBitMap) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_allocateJitBuffer",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");

  QAicBufSpec_t bufSpec = {};
  bufSpec.type = static_cast<QAicBufType>(bufType);
  bufSpec.ioType = static_cast<QAicDeviceBufIOType>(ioType);
  bufSpec.size = size;
  bufSpec.align = align;
  bufSpec.computeUnitBitMap = computeUnitBitMap;

  ErrorOr<QAicBuf *> errOr = verifiedCtx->allocateJitBuffer(
      static_cast<QAicDevice *>(jitDevice), bufSpec);
  if (errOr.isError())
    return raiseError(errOr.getError());
  *result = errOr.get();
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_releaseJitBuffer(DeviceContext *ctx,
                                            void *jitBuffer) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_releaseJitBuffer",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  return checkSuccess(
      verifiedCtx->releaseJitBuffer(static_cast<QAicBuf *>(jitBuffer)));
}

// ---------- JIT command buffers --------------------------------------------

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_createJitCommandBuffer(
    void **result, void *jitDevice, uint64_t computeUnitBitMap) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_createJitCommandBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QAicComputeUnitBitMap cuBitmap = computeUnitBitMap;
  QAicCommandBuffer *cmdBuf = nullptr;
  if (const char *e = qaicStatus(
          driver->qaicJitCommandBufferCreate(
              static_cast<QAicDevice *>(jitDevice), &cuBitmap, &cmdBuf),
          "qaicJitCommandBufferCreate"))
    return e;
  *result = cmdBuf;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_releaseJitCommandBuffer(void *cmdBuffer) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_releaseJitCommandBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (cmdBuffer == nullptr)
    return nullptr;
  return qaicStatus(driver->qaicJitCommandBufferFree(
                        static_cast<QAicCommandBuffer *>(cmdBuffer)),
                    "qaicJitCommandBufferFree");
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_beginJitCommandBuffer(void *cmdBuffer) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_beginJitCommandBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicJitCommandBufferBegin(
                        static_cast<QAicCommandBuffer *>(cmdBuffer)),
                    "qaicJitCommandBufferBegin");
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_endJitCommandBuffer(void *cmdBuffer) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_endJitCommandBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicJitCommandBufferEnd(
                        static_cast<QAicCommandBuffer *>(cmdBuffer)),
                    "qaicJitCommandBufferEnd");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_pushJitBufferDescriptor(
    uint32_t *result, void *cmdBuffer,
    const QAicBufferDescriptor_t *bufferDesc) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_pushJitBufferDescriptor",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QAicDescriptorIndex_t index = 0;
  if (const char *e = qaicStatus(
          driver->qaicJitCommandBufferPushBufferDescriptor(
              static_cast<QAicCommandBuffer *>(cmdBuffer), bufferDesc, &index),
          "qaicJitCommandBufferPushBufferDescriptor"))
    return e;
  *result = index;
  return nullptr;
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_pushJitLocalStorage(
    uint32_t *result, void *cmdBuffer, const uint8_t *data, uint32_t size) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_pushJitLocalStorage",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QAicDescriptorIndex_t index = 0;
  if (const char *e = qaicStatus(
          driver->qaicJitCommandBufferPushLocalStorage(
              static_cast<QAicCommandBuffer *>(cmdBuffer), data, size, &index),
          "qaicJitCommandBufferPushLocalStorage"))
    return e;
  *result = index;
  return nullptr;
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_dispatchJitCommandBuffer(
    void *cmdBuffer, DeviceFunction *func, const uint32_t *argList,
    uint32_t argCount, uint32_t threadMask) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_dispatchJitCommandBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  const QAICJitDeviceFunction *jitFunc =
      QAICJitDeviceFunction::verified_cast(func);
  if (jitFunc == nullptr)
    return raiseError("Not a QAIC JIT function");
  if (argCount != 0 && argList == nullptr)
    return raiseError("argList cannot be null when argCount is non-zero");

  QAicDispatchParams_t dispatchParams = {
      .funcName = jitFunc->name().c_str(),
      .threadBitmap = threadMask == 0 ? 0x1F : threadMask,
      .argCount = argCount,
      .argList = reinterpret_cast<const QAicDescriptorIndex_t *>(argList),
      .semWaitList = nullptr,
      .semSignalList = nullptr,
      .printName = jitFunc->name().c_str(),
  };
  return qaicStatus(driver->qaicJitCommandBufferDispatch(
                        static_cast<QAicCommandBuffer *>(cmdBuffer),
                        jitFunc->executable(), &dispatchParams),
                    "qaicJitCommandBufferDispatch");
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_submitAndWaitJitCommandBuffers(
    void *jitStream, void *const *cmdBuffers, uint32_t numCmdBuffers) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_submitAndWaitJitCommandBuffers",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;

  QAicSemaphore *completionSem = nullptr;
  QStatus status = driver->qaicJitSemaphoreCreate(0, &completionSem);
  if (status != QS_SUCCESS)
    return raiseError("Failed to create completion semaphore: " +
                      std::string(QStatusToString(status)));

  QAicSemaphoreSignal_t signal = {
      .sem = completionSem,
      .op = QAIC_SEM_OP_INC,
      .operand = 1,
  };
  QAicSemaphoreSignalList_t signalList = {
      .count = 1u,
      .semSignalList = &signal,
  };

  status = driver->qaicJitCommandBuffersSubmit(
      static_cast<QAicStream *>(jitStream), numCmdBuffers,
      reinterpret_cast<QAicCommandBuffer *const *>(cmdBuffers), nullptr,
      &signalList);
  if (status != QS_SUCCESS) {
    driver->qaicJitSemaphoreFree(completionSem);
    return raiseError("Failed to submit command buffers: " +
                      std::string(QStatusToString(status)));
  }

  QAicSemaphoreWait_t wait = {
      .sem = completionSem,
      .check = QAIC_SEM_CHK_GE,
      .value = 1,
  };
  status = driver->qaicJitSemaphoreWaitTimeout(&wait, nullptr);
  if (status != QS_SUCCESS) {
    driver->qaicJitSemaphoreFree(completionSem);
    return raiseError("Failed waiting for command buffers: " +
                      std::string(QStatusToString(status)));
  }

  status = driver->qaicJitSemaphoreFree(completionSem);
  if (status != QS_SUCCESS)
    return raiseError("Failed to free completion semaphore: " +
                      std::string(QStatusToString(status)));
  return nullptr;
}

// ---------- JIT functions --------------------------------------------------

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_loadJitFunction(
    void **result, DeviceContext *ctx, const char *functionName,
    const void *elfData, uint64_t elfSize, const char *debugName) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_loadJitFunction",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");

  auto funcOrErr = verifiedCtx->loadJitFunction(functionName, elfData, elfSize,
                                                StringRef(debugName));
  if (funcOrErr.isError())
    return raiseError(funcOrErr.getError());
  // Return the DeviceFunctionRef - caller takes ownership.
  DeviceFunctionRef funcRef = std::move(funcOrErr.get());
  DeviceFunction *funcPtr = funcRef.getPointer();
  DeviceFunctionRef::lowLevelAddRef(funcPtr);
  *result = funcPtr;
  return nullptr;
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_executeJitFunction(
    DeviceContext *ctx, DeviceFunction *func, void *const *buffers,
    uint32_t numBuffers, uint32_t numCores, uint32_t threadMask) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_executeJitFunction",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  return checkSuccess(verifiedCtx->executeJitFunction(
      *func, reinterpret_cast<QAicBuf *const *>(buffers), numBuffers, numCores,
      threadMask));
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_executeJitFunctionPerCore(
    DeviceContext *ctx, DeviceFunction *func,
    const QAicBufferDescriptor_t *perCoreDescs, uint32_t numDescsPerCore,
    uint32_t numCores, uint32_t threadMask) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_executeJitFunctionPerCore",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  return checkSuccess(verifiedCtx->executeJitFunction(
      *func, perCoreDescs, numDescsPerCore, numCores, threadMask));
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_enqueueJitFunctionAsync(
    DeviceContext *ctx, DeviceFunction *func,
    const QAicBufferDescriptor_t *perCoreDescs, uint32_t numDescsPerCore,
    uint32_t numCores, uint32_t threadMask) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_enqueueJitFunctionAsync",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  return checkSuccess(verifiedCtx->enqueueAsyncJitFunction(
      *func, perCoreDescs, numDescsPerCore, numCores, threadMask));
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_enqueueJitFunctionAsyncScalars(
    DeviceContext *ctx, DeviceFunction *func,
    const QAicBufferDescriptor_t *perCoreDescs, const JitScalarArg *scalarArgs,
    uint32_t numDescsPerCore, uint32_t numCores, uint32_t threadMask) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_enqueueJitFunctionAsyncScalars",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  return checkSuccess(verifiedCtx->enqueueAsyncJitFunction(
      *func, perCoreDescs, numDescsPerCore, numCores, threadMask, scalarArgs));
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_releaseJitFunction(DeviceFunction *func) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_releaseJitFunction",
                 M_PROFILE_COLOR_GRAY);
  if (func != nullptr)
    DeviceFunctionRef::lowLevelDropRef(func);
  return nullptr;
}

// ---------- buffer data access ---------------------------------------------

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_mapJitBuffer(void **result, void *buffer,
                                        uint64_t size, uint32_t direction,
                                        uint64_t offset) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_mapJitBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QAicBuf *mappedBuffer = nullptr;
  if (const char *e = qaicStatus(
          driver->qaicJitDeviceBufferMap(static_cast<QAicBuf *>(buffer), size,
                                         static_cast<QDirection>(direction),
                                         offset, &mappedBuffer),
          "qaicJitDeviceBufferMap"))
    return e;
  *result = mappedBuffer;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_getJitBufferHostInfo(void *buffer, void **dataPtr,
                                                uint64_t *dataSize) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_getJitBufferHostInfo",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QData data = {0, nullptr};
  if (const char *e =
          qaicStatus(driver->qaicJitBufferGetHostInfo(
                         static_cast<const QAicBuf *>(buffer), &data),
                     "qaicJitBufferGetHostInfo"))
    return e;
  *dataPtr = data.data;
  *dataSize = data.size;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_syncJitBuffer(void *mappedBuffer) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_syncJitBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicJitDeviceBufferSyncMapped(
                        static_cast<QAicBuf *>(mappedBuffer)),
                    "qaicJitDeviceBufferSyncMapped");
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_copyJitBuffer(void *buffer, const void *data,
                                         uint64_t size, uint32_t direction,
                                         uint64_t offset) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_copyJitBuffer",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QData hostData = {size, (uint8_t *)const_cast<void *>(data)};
  return qaicStatus(driver->qaicJitDeviceBufferCopy(
                        reinterpret_cast<const QAicBuf *>(buffer), &hostData,
                        static_cast<QDirection>(direction), offset),
                    "qaicJitDeviceBufferCopy");
}

// ---------- profiling ------------------------------------------------------

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_startProfiling(
    DeviceContext *ctx, uint32_t profilingLevel, uint32_t type,
    const char *fileNamePrefix, const char *profilingDir) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_startProfiling",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  return checkSuccess(verifiedCtx->startJitProfiling(
      profilingLevel, type, fileNamePrefix, profilingDir));
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_stopProfiling(DeviceContext *ctx) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_stopProfiling",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  return checkSuccess(verifiedCtx->stopJitProfiling());
}

MODULAR_EXPORT bool
AsyncRT_DeviceContext_qaic_isProfilingActive(DeviceContext *ctx) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_isProfilingActive",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return false;
  return verifiedCtx->isProfilingActive();
}

// ---------- counters -------------------------------------------------------

// Takes no context: the counter is process-wide (see
// QAICDeviceContext::kernelLaunchCount), and the callers that want it -- a
// benchmark measuring a model's launches per forward pass -- hold no
// DeviceContext pointer. The plugin is dlopen'd RTLD_GLOBAL, so a caller
// reaches this through the process's own global symbol scope
// (`ctypes.CDLL(None)` from Python) without naming the .so.
MODULAR_EXPORT uint64_t AsyncRT_DeviceContext_qaic_kernelLaunchCount(void) {
  return QAICDeviceContext::kernelLaunchCount();
}

// ---------- JIT semaphores -------------------------------------------------

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_jitSemaphoreCreate(void **result,
                                              uint64_t initValue) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_jitSemaphoreCreate",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  QAicSemaphore *sem = nullptr;
  if (const char *e =
          qaicStatus(driver->qaicJitSemaphoreCreate(
                         static_cast<QAicSemaphoreValue_t>(initValue), &sem),
                     "qaicJitSemaphoreCreate"))
    return e;
  *result = sem;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_jitSemaphoreFree(void *sem) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_jitSemaphoreFree",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (sem == nullptr)
    return nullptr;
  return qaicStatus(
      driver->qaicJitSemaphoreFree(static_cast<QAicSemaphore *>(sem)),
      "qaicJitSemaphoreFree");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_jitSemaphoreWaitTimeout(
    QAicSemaphoreWait_t *semWait, const uint32_t *timeoutMilliSec) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_jitSemaphoreWaitTimeout",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(
      driver->qaicJitSemaphoreWaitTimeout(semWait, timeoutMilliSec),
      "qaicJitSemaphoreWaitTimeout");
}

// Expose the latest per-submission producer semaphore (pinned at value 1), so a
// QCCL collective can wait on the producer device-side (via its wait_list)
// instead of the host draining synchronize(). Null with target 0 when nothing
// is pending.
MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_mainStreamCompletion(
    DeviceContext *ctx, void **outSem, uint64_t *outTarget) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_mainStreamCompletion",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  QAicSemaphore *sem = nullptr;
  uint64_t target = 0;
  if (auto e = verifiedCtx->mainStreamCompletion(&sem, &target); e.isError())
    return raiseError(e.getError());
  *outSem = sem;
  *outTarget = target;
  return nullptr;
}

// Persistent per-context QCCL stream (created lazily at first collective use).
MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_collectiveStream(DeviceContext *ctx,
                                            void **outStream) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_collectiveStream",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  auto streamOrErr = verifiedCtx->collectiveStream();
  if (streamOrErr.isError())
    return raiseError(streamOrErr.getError());
  *outStream = streamOrErr.get();
  return nullptr;
}

// Mint a fresh per-collective completion semaphore and arm the next main-stream
// submission to wait on it: returns (semaphore, 1). The caller signals
// {semaphore, INC, 1} on the collective so its completion advances it from 0 to
// 1, releasing the armed downstream consumer wait device-side.
MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_registerCollectiveWait(
    DeviceContext *ctx, void **outSem, uint64_t *outTarget) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_registerCollectiveWait",
                 M_PROFILE_COLOR_GRAY);
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  QAicSemaphore *sem = nullptr;
  uint64_t target = 0;
  if (auto e = verifiedCtx->registerCollectiveWait(&sem, &target); e.isError())
    return raiseError(e.getError());
  *outSem = sem;
  *outTarget = target;
  return nullptr;
}

// ---------- QCCL -----------------------------------------------------------

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_qcclGetUniqueId(QAicQcclUniqueId *uniqueId) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclGetUniqueId",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicQcclGetUniqueId(uniqueId),
                    "qaicQcclGetUniqueId");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qcclCommInitRank(
    void **result, const QAicQcclUniqueId *uniqueId, void *jitDevice,
    uint32_t rank, uint32_t nRanks) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclCommInitRank",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (uniqueId == nullptr)
    return raiseError("qcclCommInitRank: uniqueId is null");
  QAicQcclComm *comm = nullptr;
  if (const char *e =
          qaicStatus(driver->qaicQcclCommInitRank(
                         *uniqueId, static_cast<QAicDevice *>(jitDevice), rank,
                         nRanks, &comm),
                     "qaicQcclCommInitRank"))
    return e;
  *result = comm;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_qcclCommDestroy(void *comm) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclCommDestroy",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (comm == nullptr)
    return nullptr;
  return qaicStatus(
      driver->qaicQcclCommDestroy(static_cast<QAicQcclComm *>(comm)),
      "qaicQcclCommDestroy");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qcclSend(
    void *stream, void *srcBuf, uint64_t srcBufOffsetElem,
    uint32_t elementDataType, uint64_t numElements, uint32_t dstRank,
    void *comm, const QAicSemaphoreWaitList_t *waitList,
    const QAicSemaphoreSignalList_t *signalList) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclSend", M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicQcclSend(
                        static_cast<QAicStream *>(stream),
                        static_cast<QAicBuf *>(srcBuf), srcBufOffsetElem,
                        static_cast<QAicIoDataTypeEnum>(elementDataType),
                        numElements, dstRank, static_cast<QAicQcclComm *>(comm),
                        waitList, signalList),
                    "qaicQcclSend");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qcclRecv(
    void *stream, void *dstBuf, uint64_t dstBufOffsetElem,
    uint32_t elementDataType, uint64_t numElements, uint32_t srcRank,
    void *comm, const QAicSemaphoreWaitList_t *waitList,
    const QAicSemaphoreSignalList_t *signalList) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclRecv", M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicQcclRecv(
                        static_cast<QAicStream *>(stream),
                        static_cast<QAicBuf *>(dstBuf), dstBufOffsetElem,
                        static_cast<QAicIoDataTypeEnum>(elementDataType),
                        numElements, srcRank, static_cast<QAicQcclComm *>(comm),
                        waitList, signalList),
                    "qaicQcclRecv");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qcclAllReduce(
    void *stream, void *srcBuf, uint64_t srcBufOffsetElem, void *dstBuf,
    uint64_t dstBufOffsetElem, uint32_t elementDataType, uint64_t numElements,
    void *comm, uint32_t reduceOp, const QAicSemaphoreWaitList_t *waitList,
    const QAicSemaphoreSignalList_t *signalList) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclAllReduce",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(
      driver->qaicQcclAllReduce(
          static_cast<QAicStream *>(stream), static_cast<QAicBuf *>(srcBuf),
          srcBufOffsetElem, static_cast<QAicBuf *>(dstBuf), dstBufOffsetElem,
          static_cast<QAicIoDataTypeEnum>(elementDataType), numElements,
          static_cast<QAicQcclComm *>(comm),
          static_cast<QAicQcclReduceOp>(reduceOp), waitList, signalList),
      "qaicQcclAllReduce");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qcclBroadcast(
    void *stream, void *srcBuf, uint64_t srcBufOffsetElem, void *dstBuf,
    uint64_t dstBufOffsetElem, uint32_t elementDataType, uint64_t numElements,
    void *comm, uint32_t root, const QAicSemaphoreWaitList_t *waitList,
    const QAicSemaphoreSignalList_t *signalList) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclBroadcast",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(
      driver->qaicQcclBroadcast(
          static_cast<QAicStream *>(stream), static_cast<QAicBuf *>(srcBuf),
          srcBufOffsetElem, static_cast<QAicBuf *>(dstBuf), dstBufOffsetElem,
          static_cast<QAicIoDataTypeEnum>(elementDataType), numElements,
          static_cast<QAicQcclComm *>(comm), root, waitList, signalList),
      "qaicQcclBroadcast");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qcclAllGather(
    void *stream, void *srcBuf, uint64_t srcBufOffsetElem, void *dstBuf,
    uint64_t dstBufOffsetElem, uint32_t elementDataType, uint64_t numElements,
    void *comm, const QAicSemaphoreWaitList_t *waitList,
    const QAicSemaphoreSignalList_t *signalList) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclAllGather",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(
      driver->qaicQcclAllGather(
          static_cast<QAicStream *>(stream), static_cast<QAicBuf *>(srcBuf),
          srcBufOffsetElem, static_cast<QAicBuf *>(dstBuf), dstBufOffsetElem,
          static_cast<QAicIoDataTypeEnum>(elementDataType), numElements,
          static_cast<QAicQcclComm *>(comm), waitList, signalList),
      "qaicQcclAllGather");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qcclAllGatherDiscrete(
    void *stream, void *srcBuf, uint64_t srcBufOffsetElem, void *const *dstBufs,
    const uint64_t *dstBufOffsetsElem, uint32_t elementDataType,
    uint64_t numElements, void *comm, const QAicSemaphoreWaitList_t *waitList,
    const QAicSemaphoreSignalList_t *signalList) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qcclAllGatherDiscrete",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  return qaicStatus(
      driver->qaicQcclAllGatherDiscrete(
          static_cast<QAicStream *>(stream), static_cast<QAicBuf *>(srcBuf),
          srcBufOffsetElem, reinterpret_cast<QAicBuf *const *>(dstBufs),
          dstBufOffsetsElem, static_cast<QAicIoDataTypeEnum>(elementDataType),
          numElements, static_cast<QAicQcclComm *>(comm), waitList, signalList),
      "qaicQcclAllGatherDiscrete");
}

// ---------- qshmem ----------------------------------------------------------

// Resolve the driver AND require the qshmem overlay entry points. The qshmem
// symbols are optional at driver load (a stock SDK has none), so every qshmem
// shim must fail with a message here rather than reach a null function
// pointer.
static std::pair<const QAICDriver *, const char *> resolveQshmemDriver() {
  auto [driver, err] = resolveDriver();
  if (err)
    return {nullptr, err};
  if (!driver->hasQshmem())
    return {nullptr,
            raiseError("qshmem is not available: the loaded libQAic.so does "
                       "not export the qshmem entry points")};
  return {driver, nullptr};
}

// Whether the loaded runtime library carries the qshmem entry points (the
// stock SDK exports none). Infallible by design: a driver that failed to
// load counts as "no qshmem", since nothing else will run on it either.
MODULAR_EXPORT int32_t AsyncRT_DeviceContext_qaic_qshmemAvailable() {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qshmemAvailable",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveDriver();
  if (err)
    return 0;
  return driver->hasQshmem() ? 1 : 0;
}

// Whether collectives should route through qshmem: whenever the SDK carries
// it, unless QAIC_ENABLE_QSHMEM=0 forces QCCL (for A/B runs and debugging).
//
// Read once: the answer must be fixed for the process lifetime, or ranks could
// disagree about which stack to use and the two do not mix.
MODULAR_EXPORT int32_t AsyncRT_DeviceContext_qaic_qshmemEnabled() {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qshmemEnabled",
                 M_PROFILE_COLOR_GRAY);
  static const bool optedOut = [] {
    const char *env = std::getenv("QAIC_ENABLE_QSHMEM");
    return env != nullptr && env[0] == '0' && env[1] == '\0';
  }();
  if (optedOut)
    return 0;
  auto [driver, err] = resolveDriver();
  if (err)
    return 0;
  return driver->hasQshmem() ? 1 : 0;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_qshmemGetUniqueId(QAicQshmemUniqueId *uniqueId) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qshmemGetUniqueId",
                 M_PROFILE_COLOR_GRAY);
  auto [driver, err] = resolveQshmemDriver();
  if (err)
    return err;
  return qaicStatus(driver->qaicJitQshmemGetUniqueId(uniqueId),
                    "qaicJitQshmemGetUniqueId");
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qshmemCommInitRank(
    void **result, const QAicQshmemUniqueId *uniqueId, void *jitDevice,
    uint32_t pe, uint32_t nPes) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qshmemCommInitRank",
                 M_PROFILE_COLOR_GRAY);
  if (auto [qshmemDriver, qshmemErr] = resolveQshmemDriver(); qshmemErr)
    return qshmemErr;
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (uniqueId == nullptr)
    return raiseError("qshmemCommInitRank: uniqueId is null");
  QAicQshmemComm *comm = nullptr;
  if (const char *e =
          qaicStatus(driver->qaicJitQshmemCommInitRank(
                         *uniqueId, static_cast<QAicDevice *>(jitDevice), pe,
                         nPes, /*flags=*/0, &comm),
                     "qaicJitQshmemCommInitRank"))
    return e;
  *result = comm;
  return nullptr;
}

MODULAR_EXPORT const char *AsyncRT_DeviceContext_qaic_qshmemMalloc(
    void **result, DeviceContext *ctx, void *comm, void *jitDevice, uint32_t pe,
    uint64_t size, uint32_t kind) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qshmemMalloc",
                 M_PROFILE_COLOR_GRAY);
  if (auto [qshmemDriver, qshmemErr] = resolveQshmemDriver(); qshmemErr)
    return qshmemErr;
  QAICDeviceContext *verifiedCtx = QAICDeviceContext::verified_cast(ctx);
  if (verifiedCtx == nullptr)
    return raiseError("Not a QAICContext");
  ErrorOr<QAicBuf *> errOr = verifiedCtx->qshmemMalloc(
      static_cast<QAicQshmemComm *>(comm), static_cast<QAicDevice *>(jitDevice),
      pe, size, static_cast<QAicQshmemMallocKind_t>(kind));
  if (errOr.isError())
    return raiseError(errOr.getError());
  *result = errOr.get();
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_DeviceContext_qaic_qshmemFinalize(void *comm) {
  M_PROFILE_SPAN("AsyncRT_DeviceContext_qaic_qshmemFinalize",
                 M_PROFILE_COLOR_GRAY);
  if (auto [qshmemDriver, qshmemErr] = resolveQshmemDriver(); qshmemErr)
    return qshmemErr;
  auto [driver, err] = resolveDriver();
  if (err)
    return err;
  if (comm == nullptr)
    return nullptr;
  return qaicStatus(
      driver->qaicJitQshmemFinalize(static_cast<QAicQshmemComm *>(comm)),
      "qaicJitQshmemFinalize");
}

// Profiler seam. max/internal/profiler/lib/RangeKinetoQaic.cpp resolves these
// with dlsym(RTLD_DEFAULT) and documents the contract; this plugin is dlopen'd
// RTLD_GLOBAL, so they are in the global scope by the time a trace starts.

MODULAR_EXPORT bool AsyncRT_qaic_impl_hasActiveDevice() {
  return QAICDeviceContext::hasLiveContext();
}

MODULAR_EXPORT bool
AsyncRT_qaic_impl_startProfilingActiveDevices(const char *dir) {
  return QAICDeviceContext::startProfilingOnLiveContexts(dir) > 0;
}

MODULAR_EXPORT void AsyncRT_qaic_impl_stopProfilingActiveDevices() {
  QAICDeviceContext::stopProfilingOnLiveContexts();
}

// Units are asymmetric by design: host is system_clock ns since epoch, the
// clock libkineto stamps spans with (RangeBackend.h); device is µs. The
// backend converts the host half for the sidecar.
MODULAR_EXPORT bool
AsyncRT_qaic_impl_captureClockAnchor(int64_t * /*hostNs*/,
                                     int64_t * /*deviceUs*/) {
  // TODO(MXTOOLS-588): read the device timestamp counter. Until then the
  // transcoder falls back to start-to-start alignment.
  return false;
}
