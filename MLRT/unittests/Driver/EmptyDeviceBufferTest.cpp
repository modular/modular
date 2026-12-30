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
// An empty buffer has no storage, and its pointer is still not null: a kernel
// launch takes the buffer as an argument, and a null device pointer is an
// error there.
//
//===----------------------------------------------------------------------===//

#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "MLRT/unittests/Driver/TestUtils.h"

#include "gtest/gtest.h"

using namespace M;

namespace {

TEST(EmptyDeviceBuffer, DeviceBufferPointerIsNotNull) {
  ASSIGN_NO_ERR(Driver::DeviceContextRef, ctx,
                Driver::DeviceContext::create(Driver::Device::cpuAPI));
  ASSIGN_NO_ERR(Driver::DeviceBufferRef, buffer, ctx->enqueueCreateBuffer(0));
  EXPECT_EQ(buffer->byteSize(), 0u);
  EXPECT_NE(buffer->ptr(), nullptr);
}

// A host buffer is pinned host memory, which a graph on an accelerator does
// not take as an input. An empty one has nothing to pin and is passed as such
// an input, so it is a device buffer.
TEST(EmptyDeviceBuffer, HostBufferPointerIsNotNull) {
  ASSIGN_NO_ERR(Driver::DeviceContextRef, ctx,
                Driver::DeviceContext::create(Driver::Device::cpuAPI));
  ASSIGN_NO_ERR(Driver::DeviceBufferRef, buffer, ctx->createHostBuffer(0));
  EXPECT_EQ(buffer->byteSize(), 0u);
  EXPECT_NE(buffer->ptr(), nullptr);
  EXPECT_FALSE(buffer->isHost());
}

// A wrap of no memory is an empty buffer too, whatever pointer it names.
TEST(EmptyDeviceBuffer, WrappedNullPointerIsNotNull) {
  ASSIGN_NO_ERR(Driver::DeviceContextRef, ctx,
                Driver::DeviceContext::create(Driver::Device::cpuAPI));
  Driver::DeviceBufferRef buffer =
      ctx->createBufferOwning(nullptr, 0, /*owning=*/false);
  ASSERT_TRUE(buffer);
  EXPECT_EQ(buffer->byteSize(), 0u);
  EXPECT_NE(buffer->ptr(), nullptr);
}

} // namespace
