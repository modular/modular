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
// AsyncRT_DeviceGraphBuilder_addOutput must keep a graph output's address
// without holding its block in the graph memory pool.
//
//===----------------------------------------------------------------------===//

#include "AsyncRT/Runtime/AnyAsyncValueRef.h"
#include "AsyncRT/Runtime/CPUDevice.h"
#include "AsyncRT/Runtime/HostSystem.h"
#include "MLRT/Core/Tensor/Tensor.h"
#include "MLRT/Core/Tensor/TensorBufferRef.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "MLRT/Driver/DeviceContext/DeviceGraphBuilder.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include <cstddef>

using namespace M;
using namespace M::Driver;

// Bare extern "C" export with no header.
extern "C" void
AsyncRT_DeviceGraphBuilder_addOutput(DeviceGraphBuilder *builder,
                                     AsyncRT::AsyncValue *output);

namespace {

// Once the recording drops its own handle, the next builder on the shared pool
// gets the output's block back, while the graph still reports its address.
TEST(DeviceGraphOutputTest, OutputBlockReturnsToPoolAtInstantiate) {
  AsyncRT::CPUDeviceRef runtime = AsyncRT::getOrCreateCPUDevice(
      AsyncRT::CPUDeviceSource::Test,
      AsyncRT::CPUDeviceOptions().withMainWillNotDonate());
  ASSIGN_NO_ERR(DeviceContextRef, ctx,
                DeviceContext::create(Device::gpuAPI, /*id=*/0));
  DeviceGraphMemoryPoolRef pool = DeviceGraphMemoryPoolRef::create(ctx.copy());

  const size_t byteSize = 1024;
  ASSIGN_NO_ERR(DeviceGraphBuilderRef, builderA,
                ctx->createGraphBuilder(pool.copy()));
  ASSIGN_NO_ERR(DeviceBufferRef, out,
                builderA->createBuffer(byteSize, /*isHost=*/false));
  void *outPtr = out->ptr();
  EXPECT_NO_ERR(builderA->addSetMemory(*out, /*val=*/0x11u, /*valSize=*/1,
                                       /*dependencies=*/{}));
  AsyncRT::AnyAsyncValueRef storage =
      AsyncRT::AnyAsyncValueRef::createReady<DeviceBufferRef>(*runtime,
                                                              std::move(out));
  AsyncRT::AnyAsyncValueRef output =
      AsyncRT::AnyAsyncValueRef::createReady<MLRT::Tensor>(
          *runtime,
          MLRT::TensorBufferRef::create(outPtr, byteSize, std::move(storage)),
          TensorSpec({byteSize}, DType::ui8));
  AsyncRT_DeviceGraphBuilder_addOutput(builderA.getPointer(),
                                       output.releasePointer());
  ASSIGN_NO_ERR(DeviceGraphRef, graphA, builderA->instantiate());

  ASSERT_EQ(graphA->getOutputs().size(), 1u);
  EXPECT_EQ(graphA->getOutputs()[0].get<MLRT::Tensor>().getBuffer(), outPtr);

  ASSIGN_NO_ERR(DeviceGraphBuilderRef, builderB,
                ctx->createGraphBuilder(pool.copy()));
  ASSIGN_NO_ERR(DeviceBufferRef, bufB,
                builderB->createBuffer(byteSize, /*isHost=*/false));
  EXPECT_EQ(bufB->ptr(), outPtr);
}

} // namespace
