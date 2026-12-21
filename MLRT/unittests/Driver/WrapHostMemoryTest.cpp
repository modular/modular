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
//
// DeviceContext API only, so it runs on both the legacy and HAL drivers.
//
//===----------------------------------------------------------------------===//

#include "HostMapping.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#ifndef MODULAR_HAL_DEVICE_CONTEXT
#define MODULAR_HAL_DEVICE_CONTEXT 0
#endif

namespace M::Driver {

namespace {

// Legacy HIP and Metal accept a range that overlaps a registered one.
bool refusesLiveRange(const DeviceContext &ctx) {
  return MODULAR_HAL_DEVICE_CONTEXT || ctx.device().api() == Device::cudaAPI;
}

} // namespace

TEST(WrapHostMemoryTest, RoundTrip) {
  ASSIGN_NO_ERR(DeviceContextRef, ctx, DeviceContext::create(Device::gpuAPI));

  const size_t byteSize = hostPageSize();
  HostMapping mapping(2 * byteSize);
  ASSERT_NE(mapping.data(), nullptr);

  const size_t count = byteSize / sizeof(uint32_t);
  uint32_t *src = reinterpret_cast<uint32_t *>(mapping.bytes());
  uint32_t *dst = reinterpret_cast<uint32_t *>(mapping.bytes() + byteSize);
  for (size_t i = 0; i < count; ++i)
    src[i] = static_cast<uint32_t>(i * 11 + 5);
  std::memset(dst, 0, byteSize);

  {
    ASSIGN_NO_ERR(DeviceBufferRef, wrappedSrc,
                  ctx->wrapHostMemory(src, byteSize));
    ASSIGN_NO_ERR(DeviceBufferRef, wrappedDst,
                  ctx->wrapHostMemory(dst, byteSize));
    EXPECT_EQ(wrappedSrc->byteSize(), byteSize);
    EXPECT_TRUE(wrappedSrc->isHost());
    // Only CUDA maps a registered range back at the host address.
    if (ctx->device().api() == Device::cudaAPI)
      EXPECT_EQ(wrappedSrc->ptr(), src);
    else
      EXPECT_NE(wrappedSrc->ptr(), src);

    ASSIGN_NO_ERR(DeviceBufferRef, deviceBuf,
                  ctx->enqueueCreateBuffer(byteSize));
    EXPECT_NO_ERR(wrappedSrc->copyTo(*deviceBuf));
    EXPECT_NO_ERR(deviceBuf->copyTo(*wrappedDst));
    EXPECT_NO_ERR(ctx->synchronize());

    for (size_t i = 0; i < count; ++i)
      ASSERT_EQ(dst[i], src[i]) << "mismatch at index " << i;
  }

  // Handlers are polled, so the release needs both calls.
  EXPECT_NO_ERR(ctx->synchronize());
  EXPECT_NO_ERR(ctx->pollPendingEvents());

  // Re-registering a live range fails, so this proves the unregister.
  EXPECT_NO_ERR(ctx->wrapHostMemory(src, byteSize));
  EXPECT_NO_ERR(ctx->synchronize());
  EXPECT_NO_ERR(ctx->pollPendingEvents());

  std::memset(mapping.data(), 0x5A, mapping.byteSize());
  EXPECT_TRUE(std::all_of(mapping.bytes(), mapping.bytes() + mapping.byteSize(),
                          [](uint8_t b) { return b == 0x5A; }));
}

TEST(WrapHostMemoryTest, SubBuffersCopyThroughTheirPages) {
  ASSIGN_NO_ERR(DeviceContextRef, ctx, DeviceContext::create(Device::gpuAPI));

  const size_t pieceBytes = hostPageSize();
  HostMapping mapping(2 * pieceBytes);
  ASSERT_NE(mapping.data(), nullptr);
  std::memset(mapping.bytes(), 0x11, pieceBytes);
  std::memset(mapping.bytes() + pieceBytes, 0, pieceBytes);

  {
    ASSIGN_NO_ERR(DeviceBufferRef, wrapped,
                  ctx->wrapHostMemory(mapping.data(), 2 * pieceBytes));
    ASSIGN_NO_ERR(DeviceBufferRef, first,
                  wrapped->createSubBuffer(0, pieceBytes));
    ASSIGN_NO_ERR(DeviceBufferRef, second,
                  wrapped->createSubBuffer(pieceBytes, pieceBytes));
    EXPECT_TRUE(second->isHost());
    EXPECT_EQ(static_cast<char *>(second->ptr()),
              static_cast<char *>(wrapped->ptr()) + pieceBytes);

    ASSIGN_NO_ERR(DeviceBufferRef, deviceBuf,
                  ctx->enqueueCreateBuffer(pieceBytes));
    EXPECT_NO_ERR(first->copyTo(*deviceBuf));
    EXPECT_NO_ERR(deviceBuf->copyTo(*second));
    EXPECT_NO_ERR(ctx->synchronize());
  }
  EXPECT_NO_ERR(ctx->synchronize());
  EXPECT_NO_ERR(ctx->pollPendingEvents());

  EXPECT_TRUE(std::all_of(mapping.bytes() + pieceBytes,
                          mapping.bytes() + 2 * pieceBytes,
                          [](uint8_t b) { return b == 0x11; }));
}

// MAX's host KV tier shape: one mapping, wrapped in independent chunks.
TEST(WrapHostMemoryTest, ChunksOfOneMapping) {
  ASSIGN_NO_ERR(DeviceContextRef, ctx, DeviceContext::create(Device::gpuAPI));

  constexpr size_t kChunks = 4;
  const size_t chunkBytes = 2 * hostPageSize();
  HostMapping mapping(kChunks * chunkBytes);
  ASSERT_NE(mapping.data(), nullptr);

  std::vector<DeviceBufferRef> handles;
  for (size_t i = 0; i < kChunks; ++i) {
    ASSIGN_NO_ERR(
        DeviceBufferRef, chunk,
        ctx->wrapHostMemory(mapping.bytes() + i * chunkBytes, chunkBytes));
    handles.push_back(std::move(chunk));
  }

  // A copy across two registered chunks fails.
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuf,
                ctx->enqueueCreateBuffer(chunkBytes));
  for (DeviceBufferRef &chunk : handles)
    EXPECT_NO_ERR(chunk->copyTo(*deviceBuf));
  EXPECT_NO_ERR(ctx->synchronize());

  handles.erase(handles.begin() + 1);
  handles.pop_back();
  handles.clear();
  EXPECT_NO_ERR(ctx->synchronize());
  EXPECT_NO_ERR(ctx->pollPendingEvents());
}

TEST(WrapHostMemoryTest, ReleaseNeedsEveryTouchingContext) {
  ASSIGN_NO_ERR(DeviceContextRef, owner, DeviceContext::create(Device::gpuAPI));
  if (!refusesLiveRange(*owner))
    GTEST_SKIP() << "this driver accepts a range that is already registered";
  ASSIGN_NO_ERR(DeviceContextRef, foreign,
                DeviceContext::create(Device::gpuAPI));

  const size_t byteSize = hostPageSize();
  HostMapping mapping(byteSize);
  ASSERT_NE(mapping.data(), nullptr);

  {
    ASSIGN_NO_ERR(DeviceBufferRef, wrapped,
                  owner->wrapHostMemory(mapping.data(), byteSize));
    ASSIGN_NO_ERR(DeviceBufferRef, deviceBuf,
                  foreign->enqueueCreateBuffer(byteSize));
    EXPECT_NO_ERR(wrapped->copyTo(*deviceBuf));
    EXPECT_NO_ERR(foreign->synchronize());
  }

  // `foreign`'s handler still holds a reference, so the range stays registered.
  EXPECT_NO_ERR(owner->synchronize());
  EXPECT_NO_ERR(owner->pollPendingEvents());
  EXPECT_ERR(owner->wrapHostMemory(mapping.data(), byteSize));

  EXPECT_NO_ERR(foreign->synchronize());
  EXPECT_NO_ERR(foreign->pollPendingEvents());
  EXPECT_NO_ERR(owner->wrapHostMemory(mapping.data(), byteSize));

  // Leave the range unregistered before ~HostMapping unmaps it.
  EXPECT_NO_ERR(owner->synchronize());
  EXPECT_NO_ERR(owner->pollPendingEvents());
}

TEST(WrapHostMemoryTest, InFlightWorkDelaysUnregister) {
  ASSIGN_NO_ERR(DeviceContextRef, owner, DeviceContext::create(Device::gpuAPI));
  ASSIGN_NO_ERR(DeviceContextRef, foreign,
                DeviceContext::create(Device::gpuAPI));
  ErrorOr<CompletionFlagRef> gateOr = foreign->allocateCompletionFlag();
  if (gateOr.isError())
    GTEST_SKIP() << "no completion flags: " << gateOr.getError();
  CompletionFlagRef gate = gateOr.takeValue();

  const size_t byteSize = hostPageSize();
  HostMapping mapping(byteSize);
  ASSERT_NE(mapping.data(), nullptr);
  std::memset(mapping.data(), 0x3C, byteSize);
  ASSIGN_NO_ERR(DeviceBufferRef, deviceBuf,
                foreign->enqueueCreateBuffer(byteSize));
  ASSIGN_NO_ERR(DeviceStreamRef, foreignStream, foreign->stream());
  EXPECT_NO_ERR(foreignStream->enqueueWaitOnFlag(*gate, 1));
  {
    ASSIGN_NO_ERR(DeviceBufferRef, wrapped,
                  owner->wrapHostMemory(mapping.data(), byteSize));
    EXPECT_NO_ERR(wrapped->copyTo(*deviceBuf));
  }

  EXPECT_NO_ERR(owner->synchronize());
  EXPECT_NO_ERR(owner->pollPendingEvents());
  // A successful re-wrap means the range was unregistered under the copy.
  if (refusesLiveRange(*owner))
    EXPECT_ERR(owner->wrapHostMemory(mapping.data(), byteSize));

  gate->signal(1);
  EXPECT_NO_ERR(foreign->synchronize());
  EXPECT_NO_ERR(foreign->pollPendingEvents());
  std::vector<uint8_t> back(byteSize, 0);
  EXPECT_NO_ERR(foreign->enqueueCopyFromDevice(back.data(), *deviceBuf));
  EXPECT_NO_ERR(foreign->synchronize());
  EXPECT_TRUE(std::all_of(back.begin(), back.end(),
                          [](uint8_t b) { return b == 0x3C; }));

  EXPECT_NO_ERR(owner->wrapHostMemory(mapping.data(), byteSize));
  EXPECT_NO_ERR(owner->synchronize());
  EXPECT_NO_ERR(owner->pollPendingEvents());
}

TEST(WrapHostMemoryTest, RejectsBadRanges) {
  ASSIGN_NO_ERR(DeviceContextRef, ctx, DeviceContext::create(Device::gpuAPI));
  HostMapping mapping(hostPageSize());
  ASSERT_NE(mapping.data(), nullptr);

  EXPECT_ERR_MSG(ctx->wrapHostMemory(nullptr, hostPageSize()),
                 "pointer is null");
  EXPECT_ERR_MSG(ctx->wrapHostMemory(mapping.data(), 0), "byteSize is zero");
  EXPECT_ERR_MSG(
      ctx->wrapHostMemory(mapping.data(), hostPageSize(),
                          static_cast<HostRegisterFlags>(UINT32_MAX)),
      "registration flags");

  // Metal aliases whole pages.
  if (ctx->device().api() == Device::metalAPI) {
    EXPECT_ERR_MSG(ctx->wrapHostMemory(mapping.bytes() + 64, hostPageSize()),
                   "page-aligned");
    EXPECT_ERR_MSG(ctx->wrapHostMemory(mapping.data(), hostPageSize() / 2),
                   "multiple of the page size");
  }
}

// Real I/O memory needs a peer device's BAR, so this checks that `IoMemory`
// reaches the backend, and that the range stays registrable either way.
TEST(WrapHostMemoryTest, IoMemoryReachesTheBackend) {
  ASSIGN_NO_ERR(DeviceContextRef, ctx, DeviceContext::create(Device::gpuAPI));
  HostMapping mapping(hostPageSize());
  ASSERT_NE(mapping.data(), nullptr);

  {
    ErrorOr<DeviceBufferRef> io = ctx->wrapHostMemory(
        mapping.data(), hostPageSize(), HostRegisterFlags::IoMemory);
    if (io.isError()) {
      if (ctx->device().api() == Device::metalAPI)
        EXPECT_THAT(io.getError(), testing::HasSubstr("not supported"));
    } else {
      // CUDA and Metal refuse ordinary RAM as I/O memory; some HIP drivers
      // accept it.
      EXPECT_EQ(ctx->device().api(), Device::hipAPI);
      EXPECT_NE((*io)->ptr(), nullptr);
    }
  }
  // The first sync runs the queued unregister, the second reports its error.
  EXPECT_NO_ERR(ctx->synchronize());
  EXPECT_NO_ERR(ctx->synchronize());

  {
    ASSIGN_NO_ERR(DeviceBufferRef, again,
                  ctx->wrapHostMemory(mapping.data(), hostPageSize()));
  }
  EXPECT_NO_ERR(ctx->synchronize());
}

TEST(WrapHostMemoryTest, CpuDeviceRefuses) {
  ASSIGN_NO_ERR(DeviceContextRef, ctx, DeviceContext::create(Device::cpuAPI));
  HostMapping mapping(hostPageSize());
  ASSERT_NE(mapping.data(), nullptr);
  EXPECT_ERR_MSG(ctx->wrapHostMemory(mapping.data(), hostPageSize()),
                 "not supported");
}

} // namespace M::Driver
