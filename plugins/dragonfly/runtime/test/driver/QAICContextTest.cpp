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

#include "Support/FileSystemExtras.h"
#include "TestUtils.h"
#include "runtime/lib/qaic/QAICDeviceContext.h"
#include "llvm/Support/Process.h"

#include "gtest/gtest.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace M::Driver {

class QAICDeviceContextTest : public ::testing::Test {
protected:
  static bool warningShown_;

  void SetUp() override {
    // Check if QAIC devices are available
    ErrorOr<int> numDevicesErr = QAICDevice::numberOfGPUs();
    if (numDevicesErr.isError()) {
      std::string errMsg = numDevicesErr.getError();
      // Check if the error indicates the QAIC library couldn't be loaded
      // Only show the warning once per test run
      if (!warningShown_ &&
          (errMsg.find("dlopen") != std::string::npos ||
           errMsg.find("cannot open") != std::string::npos ||
           errMsg.find("Failed to open") != std::string::npos ||
           errMsg.find("not found") != std::string::npos ||
           errMsg.find("No such file") != std::string::npos ||
           errMsg.find("libQAic") != std::string::npos)) {
        warningShown_ = true;
        std::cerr
            << "\n"
            << "========================================================\n"
            << "WARNING: QAIC runtime library not found!\n"
            << "========================================================\n"
            << "This is likely because the test is running in a Bazel\n"
            << "sandbox which doesn't have access to /opt/qti-aic/.\n"
            << "\n"
            << "To run this test with QAIC hardware access, run directly:\n"
            << "  ./bazel-bin/AsyncRT/unittests/QAICContextTest\n"
            << "\n"
            << "Error was: " << errMsg << "\n"
            << "========================================================\n"
            << std::endl;
      }
      GTEST_SKIP() << "QAIC not available: " << errMsg;
    }
    if (numDevicesErr.get() == 0) {
      GTEST_SKIP() << "No QAIC devices available";
    }
  }
};

bool QAICDeviceContextTest::warningShown_ = false;

TEST_F(QAICDeviceContextTest, DeviceQuery) {
  // Test querying number of QAIC devices
  ASSIGN_NO_ERR(int, numDevices, QAICDevice::numberOfGPUs());
  EXPECT_GT(numDevices, 0);
}

TEST_F(QAICDeviceContextTest, DeviceCreation) {
  // Test getting QAIC device with ID 0
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  const QAICDevice &device0 = deviceErr.get();

  EXPECT_EQ(device0.id(), 0);
  EXPECT_EQ(device0.Device::api(), "qaic");
  EXPECT_FALSE(device0.name().empty());
}

// TODO: Separate out multi-device tests so that bazel and CI/CD know how to
// handle it
TEST_F(QAICDeviceContextTest, MultipleDevices) {
  // Test accessing multiple QAIC devices if available
  ASSIGN_NO_ERR(int, numDevices, QAICDevice::numberOfGPUs());

  if (numDevices > 1) {
    auto device0Err = QAICDevice::get(0);
    ASSERT_FALSE(device0Err.isError()) << device0Err.getError();
    const QAICDevice &device0 = device0Err.get();

    auto device1Err = QAICDevice::get(1);
    ASSERT_FALSE(device1Err.isError()) << device1Err.getError();
    const QAICDevice &device1 = device1Err.get();

    EXPECT_EQ(device0.id(), 0);
    EXPECT_EQ(device1.id(), 1);
    EXPECT_NE(device0.name(), device1.name());
  }
}

TEST_F(QAICDeviceContextTest, DeviceCompatibility) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  const QAICDevice &device = deviceErr.get();

  // Check device compatibility
  EXPECT_NO_ERR(device.isCompatible());

  // Check API version
  ASSIGN_NO_ERR(int, apiVersion, device.getApiVersion());
  EXPECT_GE(apiVersion, 0);
}

TEST_F(QAICDeviceContextTest, ArchitectureName) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  const QAICDevice &device = deviceErr.get();

  // Query architecture name
  ASSIGN_NO_ERR(const char *, archName, device.getArchName());
  EXPECT_NE(archName, nullptr);
  EXPECT_GT(strlen(archName), 0);
}

TEST_F(QAICDeviceContextTest, MemoryInfo) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  const QAICDevice &device = deviceErr.get();

  // Query memory information
  ASSIGN_NO_ERR(Device::MemInfo, memInfo, device.getMemoryInfo());
  EXPECT_GT(memInfo.total, 0);
  EXPECT_LE(memInfo.free.value(), memInfo.total);
}

TEST_F(QAICDeviceContextTest, MaxSingleAllocationSize) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  const QAICDevice &device = deviceErr.get();

  // The per-NSP 32-bit VA window caps a single mappable buffer well below total
  // DDR; the advertised size must respect that bound (and never exceed total)
  // so the KV-cache estimator never sizes a buffer past the map limit.
  ASSIGN_NO_ERR(size_t, maxAlloc, device.maxSingleAllocationSize());
  EXPECT_GT(maxAlloc, 0u);
  EXPECT_LE(maxAlloc, static_cast<size_t>(3584ull * 1024 * 1024));

  ASSIGN_NO_ERR(Device::MemInfo, memInfo, device.getMemoryInfo());
  EXPECT_LE(maxAlloc, memInfo.total);
}

TEST_F(QAICDeviceContextTest, ContextCreation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  // Create a context from the device
  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());
  EXPECT_NE(ctx.getPointer(), nullptr);
  EXPECT_EQ(&ctx->device(), &device);
}

TEST_F(QAICDeviceContextTest, ContextSynchronization) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Test synchronization
  EXPECT_NO_ERR(ctx->synchronize());
}

TEST_F(QAICDeviceContextTest, EventCreation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Test enqueue event
  ASSIGN_NO_ERR(DeviceEventRef, event1, ctx->enqueueEvent());
  EXPECT_NE(event1.getPointer(), nullptr);

  // Test event create with flags
  ASSIGN_NO_ERR(DeviceEventRef, event2, ctx->eventCreate(0));
  EXPECT_NE(event2.getPointer(), nullptr);
}

TEST_F(QAICDeviceContextTest, EventOperations) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());
  ASSIGN_NO_ERR(DeviceEventRef, event, ctx->enqueueEvent());

  // Synchronize event
  EXPECT_NO_ERR(event->synchronize());

  // Check if event is ready after synchronization
  ASSIGN_NO_ERR(bool, isReady, event->isReady());
  EXPECT_TRUE(isReady);
}

TEST_F(QAICDeviceContextTest, TimerOperations) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Start a timer
  ASSIGN_NO_ERR(DeviceTimerRef, timer, ctx->startTimer());
  EXPECT_NE(timer.getPointer(), nullptr);

  // Stop the timer
  ASSIGN_NO_ERR(std::chrono::nanoseconds, duration, ctx->stopTimer(*timer));
  EXPECT_GE(duration.count(), 0);
}

// ===== Memory & Buffer Operation Tests ===== //

TEST_F(QAICDeviceContextTest, MemoryAllocation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  // Allocate host memory using Device API
  void *hostPtr = nullptr;
  size_t byteSize = 1024;
  EXPECT_NO_ERR(device.chunkAlloc(&hostPtr, byteSize, true));
  EXPECT_NE(hostPtr, nullptr);

  // Free host memory
  EXPECT_NO_ERR(device.chunkFree(hostPtr, true));
}

TEST_F(QAICDeviceContextTest, DISABLED_BufferCopyOperations) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Allocate device buffers using context (uses JIT buffer API internally)
  size_t byteSize = 256;

  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer1,
                ctx->createHostBuffer(byteSize));
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer2,
                ctx->createHostBuffer(byteSize));

  // Initialize first buffer with a pattern
  uint8_t *data1 = static_cast<uint8_t *>(deviceBuffer1->ptr());
  for (size_t i = 0; i < byteSize; ++i) {
    data1[i] = static_cast<uint8_t>(i & 0xFF);
  }

  // Test copyTo method
  EXPECT_NO_ERR(deviceBuffer1->copyTo(*deviceBuffer2));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify data was copied
  uint8_t *data2 = static_cast<uint8_t *>(deviceBuffer2->ptr());
  for (size_t i = 0; i < byteSize; ++i) {
    EXPECT_EQ(data2[i], static_cast<uint8_t>(i & 0xFF));
  }
}

// All the DISABLED tests below: HAR-114
TEST_F(QAICDeviceContextTest, DISABLED_EnqueueCopyToDevice) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Create a device buffer
  size_t byteSize = 256;
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer, ctx->createHostBuffer(byteSize));

  // Create host data with a pattern
  std::vector<uint8_t> hostData(byteSize);
  for (size_t i = 0; i < byteSize; ++i) {
    hostData[i] = static_cast<uint8_t>((i * 3) & 0xFF);
  }

  // Copy from host to device buffer
  EXPECT_NO_ERR(ctx->enqueueCopyToDevice(*deviceBuffer, hostData.data()));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify data was copied
  uint8_t *deviceData = static_cast<uint8_t *>(deviceBuffer->ptr());
  for (size_t i = 0; i < byteSize; ++i) {
    EXPECT_EQ(deviceData[i], static_cast<uint8_t>((i * 3) & 0xFF));
  }
}

TEST_F(QAICDeviceContextTest, DISABLED_EnqueueCopyFromDevice) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Create a device buffer and initialize it
  size_t byteSize = 256;
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer, ctx->createHostBuffer(byteSize));

  uint8_t *deviceData = static_cast<uint8_t *>(deviceBuffer->ptr());
  for (size_t i = 0; i < byteSize; ++i) {
    deviceData[i] = static_cast<uint8_t>((i * 5) & 0xFF);
  }

  // Create host buffer to receive data
  std::vector<uint8_t> hostData(byteSize, 0);

  // Copy from device to host buffer
  EXPECT_NO_ERR(ctx->enqueueCopyFromDevice(hostData.data(), *deviceBuffer));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify data was copied
  for (size_t i = 0; i < byteSize; ++i) {
    EXPECT_EQ(hostData[i], static_cast<uint8_t>((i * 5) & 0xFF));
  }
}

TEST_F(QAICDeviceContextTest, DISABLED_EnqueueCopyToDeviceSized) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Create buffers
  size_t byteSize = 256;
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer, ctx->createHostBuffer(byteSize));

  // Create host data with a pattern
  std::vector<uint8_t> hostData(byteSize);
  for (size_t i = 0; i < byteSize; ++i) {
    hostData[i] = static_cast<uint8_t>((i * 7) & 0xFF);
  }

  // Copy partial data (first 128 bytes)
  size_t copySize = 128;
  EXPECT_NO_ERR(
      ctx->enqueueCopyToDevice(deviceBuffer->ptr(), hostData.data(), copySize));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify partial data was copied
  uint8_t *deviceData = static_cast<uint8_t *>(deviceBuffer->ptr());
  for (size_t i = 0; i < copySize; ++i) {
    EXPECT_EQ(deviceData[i], static_cast<uint8_t>((i * 7) & 0xFF));
  }
}

TEST_F(QAICDeviceContextTest, DISABLED_EnqueueCopyFromDeviceSized) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Create and initialize device buffer
  size_t byteSize = 256;
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer, ctx->createHostBuffer(byteSize));

  uint8_t *deviceData = static_cast<uint8_t *>(deviceBuffer->ptr());
  for (size_t i = 0; i < byteSize; ++i) {
    deviceData[i] = static_cast<uint8_t>((i * 11) & 0xFF);
  }

  // Copy partial data (first 128 bytes)
  size_t copySize = 128;
  std::vector<uint8_t> hostData(copySize, 0);
  EXPECT_NO_ERR(ctx->enqueueCopyFromDevice(hostData.data(), deviceBuffer->ptr(),
                                           copySize));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify partial data was copied
  for (size_t i = 0; i < copySize; ++i) {
    EXPECT_EQ(hostData[i], static_cast<uint8_t>((i * 11) & 0xFF));
  }
}

TEST_F(QAICDeviceContextTest, DISABLED_EnqueueSetMemory) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Create device buffer
  size_t byteSize = 256;
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer, ctx->createHostBuffer(byteSize));

  // Test 1-byte pattern fill
  uint64_t pattern1 = 0xAB;
  EXPECT_NO_ERR(ctx->enqueueSetMemory(*deviceBuffer, pattern1, 1));
  EXPECT_NO_ERR(ctx->synchronize());

  uint8_t *data = static_cast<uint8_t *>(deviceBuffer->ptr());
  for (size_t i = 0; i < byteSize; ++i) {
    EXPECT_EQ(data[i], 0xAB);
  }

  // Test 4-byte pattern fill
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuffer4, ctx->createHostBuffer(256));
  uint64_t pattern4 = 0xDEADBEEF;
  EXPECT_NO_ERR(ctx->enqueueSetMemory(*deviceBuffer4, pattern4, 4));
  EXPECT_NO_ERR(ctx->synchronize());

  uint32_t *data4 = static_cast<uint32_t *>(deviceBuffer4->ptr());
  for (size_t i = 0; i < 256 / 4; ++i) {
    EXPECT_EQ(data4[i], 0xDEADBEEF);
  }
}

TEST_F(QAICDeviceContextTest, DISABLED_DeviceToDeviceCopy) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Create two device buffers
  size_t byteSize = 256;
  ASSIGN_NO_ERR(DeviceBufferRef, srcBuffer, ctx->createHostBuffer(byteSize));
  ASSIGN_NO_ERR(DeviceBufferRef, dstBuffer, ctx->createHostBuffer(byteSize));

  // Initialize source buffer
  uint8_t *srcData = static_cast<uint8_t *>(srcBuffer->ptr());
  for (size_t i = 0; i < byteSize; ++i) {
    srcData[i] = static_cast<uint8_t>((i * 13) & 0xFF);
  }

  // Clear destination buffer
  uint8_t *dstData = static_cast<uint8_t *>(dstBuffer->ptr());
  std::memset(dstData, 0, byteSize);

  // Copy device-to-device using public API (internally calls memCopyDtoD)
  EXPECT_NO_ERR(srcBuffer->copyTo(*dstBuffer));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify data was copied
  for (size_t i = 0; i < byteSize; ++i) {
    EXPECT_EQ(dstData[i], static_cast<uint8_t>((i * 13) & 0xFF));
  }
}

// Each device owns one native context. Device contexts on the same device
// borrow it, while different devices have different native contexts.
TEST_F(QAICDeviceContextTest, DeviceContextPerDevice) {
  ASSIGN_NO_ERR(int, numDevices, QAICDevice::numberOfGPUs());
  std::vector<void *> contexts;
  for (int id = 0; id < numDevices; ++id) {
    auto deviceErr = QAICDevice::get(id);
    ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
    QAICDevice &device = deviceErr.get();

    ASSIGN_NO_ERR(DeviceContextRef, ctxRef, device.createContext());
    ASSIGN_NO_ERR(DeviceContextRef, otherCtxRef, device.createContext());
    auto *context = QAICDeviceContext::cast(*ctxRef).driverContext();
    EXPECT_EQ(QAICDeviceContext::cast(*otherCtxRef).driverContext(), context)
        << "device " << id;
    contexts.push_back(context);
  }
  for (size_t i = 1; i < contexts.size(); ++i)
    EXPECT_NE(contexts[0], contexts[i]);
}

// ===== JIT API Tests ===== //

TEST_F(QAICDeviceContextTest, JitDeviceCreation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctxRef, device.createContext());
  const QAICDeviceContext &ctx = QAICDeviceContext::cast(*ctxRef);

  // createContext() eagerly initializes the shared JIT device via
  // ensureJitDevice(). Verify it is available; do NOT free it — ctx owns it.
  ASSIGN_NO_ERR(QAicDevice *, jitDevice, ctx.getJitDevice());
  EXPECT_NE(jitDevice, nullptr);
}

TEST_F(QAICDeviceContextTest, JitStreamCreation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctxRef, device.createContext());
  const QAICDeviceContext &ctx = QAICDeviceContext::cast(*ctxRef);
  const QAICDriver &driver = ctx.qaicDriver();

  ASSIGN_NO_ERR(QAicDevice *, jitDevice, ctx.getJitDevice());
  ASSERT_NE(jitDevice, nullptr);

  QAicJitStreamProperties_t props = {0};
  QAicStream *stream = nullptr;
  ASSERT_EQ(QS_SUCCESS, driver.qaicJitStreamCreate(jitDevice, &stream, &props));
  EXPECT_NE(stream, nullptr);

  EXPECT_EQ(QS_SUCCESS, driver.qaicJitStreamFree(stream));
  // jitDevice is shared — do NOT free it here
}

TEST_F(QAICDeviceContextTest, JitBufferAllocation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctxRef, device.createContext());
  const QAICDeviceContext &ctx = QAICDeviceContext::cast(*ctxRef);

  ASSIGN_NO_ERR(QAicDevice *, jitDevice, ctx.getJitDevice());
  ASSERT_NE(jitDevice, nullptr);

  QAicBufSpec_t bufSpec = {};
  bufSpec.type = QAIC_BUFFER_TYPE_DEV_DDR;
  bufSpec.ioType = QAIC_DEV_BUF_IO_RW;
  bufSpec.size = 1024;
  bufSpec.align = 64;
  bufSpec.computeUnitBitMap = 0x1;

  ASSIGN_NO_ERR(QAicBuf *, buffer, ctx.allocateJitBuffer(jitDevice, bufSpec));
  EXPECT_NE(buffer, nullptr);

  EXPECT_NO_ERR(ctx.releaseJitBuffer(buffer));
  // jitDevice is shared — do NOT free it here
}

TEST_F(QAICDeviceContextTest, JitCommandBufferCreation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctxRef, device.createContext());
  const QAICDeviceContext &ctx = QAICDeviceContext::cast(*ctxRef);
  const QAICDriver &driver = ctx.qaicDriver();

  ASSIGN_NO_ERR(QAicDevice *, jitDevice, ctx.getJitDevice());
  ASSERT_NE(jitDevice, nullptr);

  QAicComputeUnitBitMap cuBitmap = 0x1;
  QAicCommandBuffer *cmdBuf = nullptr;
  ASSERT_EQ(QS_SUCCESS,
            driver.qaicJitCommandBufferCreate(jitDevice, &cuBitmap, &cmdBuf));
  EXPECT_NE(cmdBuf, nullptr);

  EXPECT_EQ(QS_SUCCESS, driver.qaicJitCommandBufferBegin(cmdBuf));
  EXPECT_EQ(QS_SUCCESS, driver.qaicJitCommandBufferEnd(cmdBuf));
  EXPECT_EQ(QS_SUCCESS, driver.qaicJitCommandBufferFree(cmdBuf));
  // jitDevice is shared — do NOT free it here
}

// ===== DDR Buffer Tests (CUDA-style DeviceBuffer) ===== //
// These tests verify CUDA-style device memory operations where buffers are
// allocated in device DDR and data is transferred via copy operations.

TEST_F(QAICDeviceContextTest, DDRBufferAllocation) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Allocate device DDR buffer via enqueueCreateBuffer (uses ASYNC mode)
  // This creates a buffer in device DDR memory
  constexpr size_t byteSize = 4096;
  ASSIGN_NO_ERR(DeviceBufferRef, devBuffer, ctx->enqueueCreateBuffer(byteSize));
  EXPECT_NE(devBuffer->ptr(), nullptr);
  EXPECT_EQ(devBuffer->byteSize(), byteSize);
}

TEST_F(QAICDeviceContextTest, DDRBufferCopyToAndFromDevice) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Allocate DDR buffer
  constexpr size_t numFloats = 256;
  constexpr size_t byteSize = numFloats * sizeof(float);
  ASSIGN_NO_ERR(DeviceBufferRef, devBuffer, ctx->enqueueCreateBuffer(byteSize));
  ASSERT_NE(devBuffer->ptr(), nullptr);

  // Create and fill host buffer
  std::vector<float> hostSrc(numFloats);
  for (size_t i = 0; i < numFloats; i++) {
    hostSrc[i] = static_cast<float>(i);
  }

  // Copy host to device
  EXPECT_NO_ERR(ctx->enqueueCopyToDevice(*devBuffer, hostSrc.data()));
  EXPECT_NO_ERR(ctx->synchronize());

  // Copy back from device to host
  std::vector<float> hostDst(numFloats, 0.0f);
  EXPECT_NO_ERR(ctx->enqueueCopyFromDevice(hostDst.data(), *devBuffer));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify data
  for (size_t i = 0; i < numFloats; i++) {
    EXPECT_FLOAT_EQ(hostDst[i], static_cast<float>(i))
        << "Mismatch at index " << i;
  }
}

TEST_F(QAICDeviceContextTest, DDRBufferCopyWithIntPattern) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Allocate DDR buffer
  constexpr size_t numInts = 128;
  constexpr size_t byteSize = numInts * sizeof(int32_t);
  ASSIGN_NO_ERR(DeviceBufferRef, devBuffer, ctx->enqueueCreateBuffer(byteSize));
  ASSERT_NE(devBuffer->ptr(), nullptr);

  // Create host source with pattern
  std::vector<int32_t> hostSrc(numInts);
  for (size_t i = 0; i < numInts; i++) {
    hostSrc[i] = static_cast<int32_t>(i * 17);
  }

  // Copy to device
  EXPECT_NO_ERR(ctx->enqueueCopyToDevice(*devBuffer, hostSrc.data()));
  EXPECT_NO_ERR(ctx->synchronize());

  // Copy from device
  std::vector<int32_t> hostDst(numInts, -1);
  EXPECT_NO_ERR(ctx->enqueueCopyFromDevice(hostDst.data(), *devBuffer));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify
  for (size_t i = 0; i < numInts; i++) {
    EXPECT_EQ(hostDst[i], static_cast<int32_t>(i * 17))
        << "Mismatch at index " << i;
  }
}

TEST_F(QAICDeviceContextTest, DDRBufferDeviceToDeviceCopy) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Allocate two DDR buffers
  constexpr size_t byteSize = 1024;
  ASSIGN_NO_ERR(DeviceBufferRef, srcBuffer, ctx->enqueueCreateBuffer(byteSize));
  ASSIGN_NO_ERR(DeviceBufferRef, dstBuffer, ctx->enqueueCreateBuffer(byteSize));
  ASSERT_NE(srcBuffer->ptr(), nullptr);
  ASSERT_NE(dstBuffer->ptr(), nullptr);

  // Initialize source via copy
  std::vector<uint8_t> hostSrc(byteSize);
  for (size_t i = 0; i < byteSize; i++) {
    hostSrc[i] = static_cast<uint8_t>(i & 0xFF);
  }

  EXPECT_NO_ERR(ctx->enqueueCopyToDevice(*srcBuffer, hostSrc.data()));
  EXPECT_NO_ERR(ctx->synchronize());

  // Copy device-to-device using public copyTo API
  EXPECT_NO_ERR(srcBuffer->copyTo(*dstBuffer));
  EXPECT_NO_ERR(ctx->synchronize());

  // Read back from destination
  std::vector<uint8_t> hostDst(byteSize, 0);
  EXPECT_NO_ERR(ctx->enqueueCopyFromDevice(hostDst.data(), *dstBuffer));
  EXPECT_NO_ERR(ctx->synchronize());

  // Verify
  for (size_t i = 0; i < byteSize; i++) {
    EXPECT_EQ(hostDst[i], static_cast<uint8_t>(i & 0xFF))
        << "Mismatch at index " << i;
  }
}

// Cross-device DDR->DDR copy: source on device 0, destination on device 1.
// Exercises QAICDeviceContext::memCopyDtoD across two physical devices, where
// each buffer must be looked up in its own context. Skipped unless >= 2 QAIC
// devices are present.
TEST_F(QAICDeviceContextTest, CrossDeviceDDRBufferCopy) {
  ASSIGN_NO_ERR(int, numDevices, QAICDevice::numberOfGPUs());
  if (numDevices < 2) {
    GTEST_SKIP() << "Cross-device D2D copy requires >= 2 QAIC devices, found "
                 << numDevices;
  }

  auto device0Err = QAICDevice::get(0);
  ASSERT_FALSE(device0Err.isError()) << device0Err.getError();
  QAICDevice &device0 = device0Err.get();

  auto device1Err = QAICDevice::get(1);
  ASSERT_FALSE(device1Err.isError()) << device1Err.getError();
  QAICDevice &device1 = device1Err.get();

  ASSIGN_NO_ERR(DeviceContextRef, srcCtx, device0.createContext());
  ASSIGN_NO_ERR(DeviceContextRef, dstCtx, device1.createContext());

  // Allocate a DDR buffer on each device.
  constexpr size_t byteSize = 1024;
  ASSIGN_NO_ERR(DeviceBufferRef, srcBuffer,
                srcCtx->enqueueCreateBuffer(byteSize));
  ASSIGN_NO_ERR(DeviceBufferRef, dstBuffer,
                dstCtx->enqueueCreateBuffer(byteSize));
  ASSERT_NE(srcBuffer->ptr(), nullptr);
  ASSERT_NE(dstBuffer->ptr(), nullptr);

  // Seed the source buffer (device 0) via H2D.
  std::vector<uint8_t> hostSrc(byteSize);
  for (size_t i = 0; i < byteSize; i++) {
    hostSrc[i] = static_cast<uint8_t>((i * 7) & 0xFF);
  }
  EXPECT_NO_ERR(srcCtx->enqueueCopyToDevice(*srcBuffer, hostSrc.data()));
  EXPECT_NO_ERR(srcCtx->synchronize());

  // Copy device-0 -> device-1 via the public copyTo API (-> memCopyDtoD).
  EXPECT_NO_ERR(srcBuffer->copyTo(*dstBuffer));
  EXPECT_NO_ERR(dstCtx->synchronize());

  // Read back from the destination (device 1) and verify.
  std::vector<uint8_t> hostDst(byteSize, 0);
  EXPECT_NO_ERR(dstCtx->enqueueCopyFromDevice(hostDst.data(), *dstBuffer));
  EXPECT_NO_ERR(dstCtx->synchronize());

  for (size_t i = 0; i < byteSize; i++) {
    EXPECT_EQ(hostDst[i], static_cast<uint8_t>((i * 7) & 0xFF))
        << "Mismatch at index " << i;
  }
}

TEST_F(QAICDeviceContextTest, DDRBufferMultipleAllocations) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();

  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());

  // Allocate multiple DDR buffers
  constexpr int numBuffers = 5;
  constexpr size_t byteSize = 1024;
  std::vector<DeviceBufferRef> buffers;

  for (int i = 0; i < numBuffers; i++) {
    ASSIGN_NO_ERR(DeviceBufferRef, buffer, ctx->enqueueCreateBuffer(byteSize));
    EXPECT_NE(buffer->ptr(), nullptr);
    buffers.push_back(std::move(buffer));
  }

  // Buffers are automatically released when DeviceBufferRef goes out of scope
}

namespace {

class QAICLogHandleTest : public ::testing::Test {
protected:
  void SetUp() override {
    oldDumpDir_ = llvm::sys::Process::GetEnv("QAIC_DUMP_DIR");
    oldLogLevel_ = llvm::sys::Process::GetEnv("QAIC_LOG_LEVEL");
    ASSERT_EQ(unsetenv("QAIC_DUMP_DIR"), 0);
    ASSERT_EQ(unsetenv("QAIC_LOG_LEVEL"), 0);
    auto dir = TempDir::create("dragonfly-log-%%%%%%%%");
    ASSERT_FALSE(dir.isError()) << dir.getError();
    tempDir_.emplace(dir.takeValue());
  }

  void TearDown() override {
    if (oldDumpDir_)
      EXPECT_EQ(setenv("QAIC_DUMP_DIR", oldDumpDir_->c_str(), 1), 0);
    else
      EXPECT_EQ(unsetenv("QAIC_DUMP_DIR"), 0);
    if (oldLogLevel_)
      EXPECT_EQ(setenv("QAIC_LOG_LEVEL", oldLogLevel_->c_str(), 1), 0);
    else
      EXPECT_EQ(unsetenv("QAIC_LOG_LEVEL"), 0);
  }

  std::filesystem::path dumpDir() const {
    return tempDir_->getPath() / "dump logs";
  }

  std::vector<std::filesystem::path> logFiles() const {
    std::vector<std::filesystem::path> files;
    if (std::filesystem::exists(dumpDir()))
      for (const auto &entry :
           std::filesystem::recursive_directory_iterator(dumpDir()))
        if (entry.is_regular_file())
          files.push_back(entry.path());
    return files;
  }

  static std::string readLog(const std::filesystem::path &path) {
    std::ifstream input(path);
    EXPECT_TRUE(input.is_open());
    return {std::istreambuf_iterator<char>(input), {}};
  }

  std::optional<std::string> oldDumpDir_;
  std::optional<std::string> oldLogLevel_;
  std::optional<TempDir> tempDir_;
};

TEST_F(QAICLogHandleTest, LogsToStderrWithoutDumpDir) {
  ::testing::internal::CaptureStderr();
  {
    QAICLogHandle handle(7, std::nullopt);
    QAICLogHandle::callback(QL_WARN, "device message", &handle);
  }
  EXPECT_EQ(::testing::internal::GetCapturedStderr(),
            "[qaic][QL_WARN] device message\n");
  EXPECT_FALSE(std::filesystem::exists(dumpDir()));
}

TEST_F(QAICLogHandleTest, LogsToFileAndFiltersByLogLevel) {
  ASSERT_EQ(setenv("QAIC_DUMP_DIR", dumpDir().c_str(), 1), 0);
  {
    QAICLogHandle handle(7, QL_INFO);
    QAICLogHandle::callback(QL_INFO, "native message", &handle);
    handle.write(QL_DEBUG, "debug");
    handle.write(QL_INFO, "info");
    handle.write(QL_ERROR, "error");
  }

  auto files = logFiles();
  ASSERT_EQ(files.size(), 1u);
  EXPECT_EQ(files[0].extension(), ".log");
  EXPECT_EQ(files[0].parent_path().filename(), "device_7");
  EXPECT_EQ(readLog(files[0]), "[qaic][QL_INFO] native message\n"
                               "[qaic][QL_INFO] info\n"
                               "[qaic][QL_ERROR] error\n");
}

TEST_F(QAICLogHandleTest, SeparatesDevicesAndHandles) {
  ASSERT_EQ(setenv("QAIC_DUMP_DIR", dumpDir().c_str(), 1), 0);
  {
    QAICLogHandle first(7, QL_INFO);
    QAICLogHandle second(8, QL_INFO);
    QAICLogHandle another(7, QL_INFO);
    first.write(QL_INFO, "first");
    second.write(QL_INFO, "second");
    another.write(QL_INFO, "another");
  }

  auto files = logFiles();
  ASSERT_EQ(files.size(), 3u);
  std::set<std::string> messages;
  unsigned firstDeviceFiles = 0;
  for (const auto &file : files) {
    EXPECT_EQ(file.extension(), ".log");
    auto device = file.parent_path().filename();
    if (device == "device_7")
      ++firstDeviceFiles;
    else
      EXPECT_EQ(device, "device_8");
    messages.insert(readLog(file));
  }
  EXPECT_EQ(firstDeviceFiles, 2u);
  const std::set<std::string> expected = {"[qaic][QL_INFO] first\n",
                                          "[qaic][QL_INFO] second\n",
                                          "[qaic][QL_INFO] another\n"};
  EXPECT_EQ(messages, expected);
}

TEST_F(QAICLogHandleTest, InvalidDumpDirectoryFallsBackToStderr) {
  {
    std::ofstream blocked(dumpDir());
    ASSERT_TRUE(blocked.is_open());
    blocked << "unchanged";
  }
  ASSERT_EQ(setenv("QAIC_DUMP_DIR", dumpDir().c_str(), 1), 0);
  ::testing::internal::CaptureStderr();
  {
    QAICLogHandle handle(7, QL_INFO);
    handle.write(QL_INFO, "fallback");
  }
  auto stderr = ::testing::internal::GetCapturedStderr();
  EXPECT_NE(stderr.find("warning: unable to create QAIC_DUMP_DIR"),
            std::string::npos);
  EXPECT_NE(stderr.find("[qaic][QL_INFO] fallback"), std::string::npos);
  EXPECT_EQ(readLog(dumpDir()), "unchanged");
}

// ===== Sub-buffer views ===== //
//
// A view created by DeviceBuffer::createSubBuffer gets its own virtual
// address, so a lookup of the view reports the view's exact extent rather
// than the tail of the parent allocation.

TEST_F(QAICDeviceContextTest, SubBufferViewExactExtents) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();
  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());
  QAICDeviceContext &qctx = QAICDeviceContext::cast(*ctx);

  constexpr size_t poolSize = 1 << 20; // 1 MiB
  ASSIGN_NO_ERR(DeviceBufferRef, pool, ctx->enqueueCreateBuffer(poolSize));
  auto poolLookup = qctx.lookupJitBuffer(pool->ptr());
  ASSERT_TRUE(poolLookup.has_value());
  EXPECT_EQ(poolLookup->offset, 0u);
  EXPECT_EQ(poolLookup->size, poolSize);

  struct ViewCase {
    size_t offset;
    size_t size;
  };
  for (ViewCase c :
       {ViewCase{0, 4096}, ViewCase{4096, 8192}, ViewCase{65536, 123457}}) {
    ASSIGN_NO_ERR(DeviceBufferRef, view,
                  pool->createSubBuffer(c.offset, c.size));
    auto lk = qctx.lookupJitBuffer(view->ptr());
    ASSERT_TRUE(lk.has_value()) << "view at offset " << c.offset;
    EXPECT_EQ(lk->offset, c.offset);
    EXPECT_EQ(lk->size, c.offset + c.size);
    EXPECT_EQ(lk->ddrBuffer, poolLookup->ddrBuffer);

    // An interior pointer of the view composes to the same absolute extent.
    auto interior =
        qctx.lookupJitBuffer(static_cast<char *>(view->ptr()) + 100);
    ASSERT_TRUE(interior.has_value());
    EXPECT_EQ(interior->offset, c.offset + 100);
    EXPECT_EQ(interior->size, c.offset + c.size);
  }

  // An offset-0 view covers the whole pool extent but sits at its own
  // address, so the pool base keeps its identity.
  ASSIGN_NO_ERR(DeviceBufferRef, view0, pool->createSubBuffer(0, poolSize));
  EXPECT_NE(view0->ptr(), pool->ptr());
  auto lk0 = qctx.lookupJitBuffer(view0->ptr());
  ASSERT_TRUE(lk0.has_value());
  EXPECT_EQ(lk0->offset, 0u);
  EXPECT_EQ(lk0->size, poolSize);

  // The same (offset, size) registered twice returns the same address, and a
  // different size at the same offset gets its own address with its own
  // extent.
  ASSIGN_NO_ERR(DeviceBufferRef, again, pool->createSubBuffer(4096, 8192));
  ASSIGN_NO_ERR(DeviceBufferRef, smaller, pool->createSubBuffer(4096, 4096));
  {
    ASSIGN_NO_ERR(DeviceBufferRef, repeat, pool->createSubBuffer(4096, 8192));
    EXPECT_EQ(repeat->ptr(), again->ptr());
  }
  EXPECT_NE(smaller->ptr(), again->ptr());
  auto lkSmall = qctx.lookupJitBuffer(smaller->ptr());
  ASSERT_TRUE(lkSmall.has_value());
  EXPECT_EQ(lkSmall->offset, 4096u);
  EXPECT_EQ(lkSmall->size, 8192u);

  // A nested view composes through its parent's absolute offset.
  ASSIGN_NO_ERR(DeviceBufferRef, parent, pool->createSubBuffer(1024, 4096));
  ASSIGN_NO_ERR(DeviceBufferRef, nested, parent->createSubBuffer(512, 2048));
  auto lkNested = qctx.lookupJitBuffer(nested->ptr());
  ASSERT_TRUE(lkNested.has_value());
  EXPECT_EQ(lkNested->offset, 1536u);
  EXPECT_EQ(lkNested->size, 3584u);
}

TEST_F(QAICDeviceContextTest, SubBufferViewBoundsAndLookup) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();
  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());
  QAICDeviceContext &qctx = QAICDeviceContext::cast(*ctx);

  constexpr size_t poolSize = 1 << 20; // 1 MiB
  ASSIGN_NO_ERR(DeviceBufferRef, pool, ctx->enqueueCreateBuffer(poolSize));

  // A slice that overruns what remains of an interior parent pointer is
  // rejected even though the pool has room before the parent.
  char *nearEnd = static_cast<char *>(pool->ptr()) + poolSize - 128;
  EXPECT_TRUE(qctx.registerBufferSlice(nearEnd, 0, 256).isError());
  // The same slice that fits is accepted.
  EXPECT_FALSE(qctx.registerBufferSlice(nearEnd, 0, 64).isError());

  // Freed via the DeviceBuffer destructor path; the direct memFree of a view
  // is rejected.
  {
    ASSIGN_NO_ERR(DeviceBufferRef, view, pool->createSubBuffer(4096, 8192));
    auto freeErr = qctx.memFree(view->ptr(), Device::FreeKind::DEVICE);
    EXPECT_TRUE(freeErr.isError());
  }

  // A pointer one byte past the view does not resolve into the view (or its
  // parent's tail). This view is the newest allocation, so its end abuts
  // free address space.
  {
    ASSIGN_NO_ERR(DeviceBufferRef, view, pool->createSubBuffer(32768, 4096));
    char *onePast = static_cast<char *>(view->ptr()) + 4096;
    EXPECT_FALSE(qctx.lookupJitBuffer(onePast).has_value());
  }

  // A zero-size slice keeps the plain-pointer behavior.
  auto zero = qctx.registerBufferSlice(pool->ptr(), 4096, 0);
  ASSERT_FALSE(zero.isError());
  EXPECT_EQ(zero.get(), static_cast<char *>(pool->ptr()) + 4096);
}

// The device-level slice hook has no context, so each context's allocations
// sit in a disjoint address window and a view routes to its owner.
TEST_F(QAICDeviceContextTest, SubBufferViewRoutesToOwningContext) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();
  ASSIGN_NO_ERR(DeviceContextRef, ctxA, device.createContext());
  ASSIGN_NO_ERR(DeviceContextRef, ctxB, device.createContext());
  QAICDeviceContext &qctxA = QAICDeviceContext::cast(*ctxA);
  QAICDeviceContext &qctxB = QAICDeviceContext::cast(*ctxB);

  constexpr size_t poolSize = 1 << 20; // 1 MiB
  ASSIGN_NO_ERR(DeviceBufferRef, poolA, ctxA->enqueueCreateBuffer(poolSize));
  ASSIGN_NO_ERR(DeviceBufferRef, poolB, ctxB->enqueueCreateBuffer(poolSize));
  EXPECT_NE(poolA->ptr(), poolB->ptr());
  EXPECT_FALSE(qctxA.lookupJitBuffer(poolB->ptr()).has_value());
  EXPECT_FALSE(qctxB.lookupJitBuffer(poolA->ptr()).has_value());

  ASSIGN_NO_ERR(DeviceBufferRef, viewA, poolA->createSubBuffer(4096, 8192));
  ASSIGN_NO_ERR(DeviceBufferRef, viewB, poolB->createSubBuffer(4096, 8192));
  for (auto [qctx, view] :
       {std::pair{&qctxA, &*viewA}, std::pair{&qctxB, &*viewB}}) {
    auto lk = qctx->lookupJitBuffer(view->ptr());
    ASSERT_TRUE(lk.has_value());
    EXPECT_EQ(lk->offset, 4096u);
    EXPECT_EQ(lk->size, 4096u + 8192u);
  }
  EXPECT_FALSE(qctxA.lookupJitBuffer(viewB->ptr()).has_value());
}

TEST_F(QAICDeviceContextTest, SubBufferViewDiesWithParent) {
  auto deviceErr = QAICDevice::get(0);
  ASSERT_FALSE(deviceErr.isError()) << deviceErr.getError();
  QAICDevice &device = deviceErr.get();
  ASSIGN_NO_ERR(DeviceContextRef, ctx, device.createContext());
  QAICDeviceContext &qctx = QAICDeviceContext::cast(*ctx);

  constexpr size_t poolSize = 1 << 20; // 1 MiB
  void *poolBase = nullptr;
  {
    ASSIGN_NO_ERR(DeviceBufferRef, pool, ctx->enqueueCreateBuffer(poolSize));
    poolBase = pool->ptr();
    {
      ASSIGN_NO_ERR(DeviceBufferRef, view, pool->createSubBuffer(4096, 8192));
      EXPECT_TRUE(qctx.lookupJitBuffer(view->ptr()).has_value());
    }
  }
  // The pool DeviceBuffer is destroyed; its range (and the view's) are freed.

  // A same-size allocation reuses the freed range and must report the full
  // extent, not a stale view clamp.
  ASSIGN_NO_ERR(DeviceBufferRef, pool2, ctx->enqueueCreateBuffer(poolSize));
  EXPECT_EQ(pool2->ptr(), poolBase);
  auto lk = qctx.lookupJitBuffer(pool2->ptr());
  ASSERT_TRUE(lk.has_value());
  EXPECT_EQ(lk->offset, 0u);
  EXPECT_EQ(lk->size, poolSize);
}

} // namespace

} // namespace M::Driver
