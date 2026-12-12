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

#include "AsyncRT/Runtime/AsyncValueRef.h"
#include "AsyncRT/Runtime/CPUDevice.h"
#include "AsyncRT/Runtime/HostSystem.h"
#include "MLRT/GraphRT/MEFExecutor/MEFFile.h"
#include "MLRT/GraphRT/MEFExecutor/MEFInvokable.h"
#include "MLRT/GraphRT/MEFExecutor/PrimitiveDescriptor.h"
#include "MLRT/GraphRT/MEFExecutor/PrimitiveRegistry.h"
#include "MLRT/GraphRT/Primitives.h"
#include "Support/Buffer.h"
#include "Support/ML/SizeUtils.h"
#include "Support/RCRef.h"
#include "tools/cpp/runfiles/runfiles.h"
#include "llvm/Support/MemoryBuffer.h"

#include "gtest/gtest.h"

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>

using namespace M;
using namespace M::MLRT;
using namespace M::AsyncRT;
using bazel::tools::cpp::runfiles::Runfiles;

namespace {
constexpr auto kTimeout = std::chrono::seconds(10);

/// Reports when the MEF file's buffer is freed, which happens only after
/// every executor that uses the file is gone.
class TrackedBuffer final : public Buffer {
public:
  explicit TrackedBuffer(std::unique_ptr<llvm::MemoryBuffer> storage)
      : Buffer(std::move(storage)) {}
  ~TrackedBuffer() override { destroyed.set_value(); }

  std::promise<void> destroyed;
};

/// Set by `test.started`, the first primitive of @inner. Primitive
/// implementations are plain function pointers, so this is file scope.
std::optional<std::promise<void>> innerStarted;

/// Resolves two values when its AsyncValue is destroyed, then waits until
/// @inner has started. @outer drops this unused argument while it processes
/// its arguments, so @inner starts before @outer is done with them. Waiters
/// run on worker threads, so the destructor waits for @inner.
struct ResolveOnDestroy {
  ResolveOnDestroy(AsyncValueRef<int32_t> a, AsyncValueRef<int32_t> b)
      : a(std::move(a)), b(std::move(b)) {}
  ResolveOnDestroy(ResolveOnDestroy &&) = default;
  ~ResolveOnDestroy() {
    if (!a)
      return;
    auto started = innerStarted->get_future();
    std::move(a).emplace(1);
    std::move(b).emplace(2);
    EXPECT_EQ(started.wait_for(kTimeout), std::future_status::ready);
  }
  AsyncValueRef<int32_t> a, b;
};

// @outer's nonstrict grt.invoke starts once two of its operands are ready.
// Resolving `a` and `b` while @outer drops `trigger` starts it before @outer
// has processed `c`. The invoke must still find `c` in its register, holding
// the references the invoke drops.
TEST(NonstrictArgumentRaceTest, InvokeStartedMidArgumentsSeesLaterArguments) {
  std::string error;
  std::unique_ptr<Runfiles> runfiles(Runfiles::CreateForTest(&error));
  ASSERT_NE(runfiles, nullptr) << error;
  auto input = llvm::MemoryBuffer::getFile(runfiles->Rlocation(
      "_main/MLRT/unittests/GraphRT/nonstrict_argument_race.mef"));
  ASSERT_TRUE(input) << input.getError().message();
  auto trackedBuffer =
      RCRef<TrackedBuffer>::create(createAndCopyToAlignedBuffer(
          (*input)->getBufferStart(), (*input)->getBufferEnd()));
  auto bufferDestroyed = trackedBuffer->destroyed.get_future();
  BufferRef buffer = std::move(trackedBuffer);

  PrimitiveRegistry registry;
  registerGraphRTControlFlowPrimitives(registry);
  registry.add("test.value", [](RunnablePrimitiveDescriptor &) {});
  registry.add("test.started", [](RunnablePrimitiveDescriptor &frame) {
    innerStarted->set_value();
    frame.emplaceResult<int32_t>(0, 0);
  });
  registry.add("test.increment", [](RunnablePrimitiveDescriptor &frame) {
    frame.emplaceResult<int32_t>(0, frame.getArg<int32_t>(0) + 1);
  });
  registry.finalize();

  auto fileOr = MEFFile::open(std::move(buffer), registry);
  ASSERT_FALSE(fileOr.isError());
  RCRef<MEFFile> file = fileOr.takeValue();
  MEFInvokable *outer = nullptr;
  auto walkError = file->getTopLevelInvokable()->walkPrimitives(
      [&](StringRef name, const PrimitiveDescriptor &desc) -> ErrorOrSuccess {
        if (name == "grt.invoke")
          outer = desc.getInvokable(0);
        return success();
      });
  ASSERT_FALSE(walkError.isError());
  ASSERT_NE(outer, nullptr);

  innerStarted.emplace();
  auto cpuDevice = getOrCreateCPUDevice(
      CPUDeviceSource::Test, CPUDeviceOptions().withMainWillNotDonate());
  auto a = AsyncValueRef<int32_t>::allocate(cpuDevice.getPointer());
  auto b = AsyncValueRef<int32_t>::allocate(cpuDevice.getPointer());
  AnyAsyncValueRef arguments[] = {
      a.copy(), b.copy(),
      AsyncValueRef<ResolveOnDestroy>::createReady(cpuDevice.getPointer(),
                                                   a.copy(), b.copy()),
      AsyncValueRef<int32_t>::createReady(cpuDevice.getPointer(), 41)};

  auto results = outer->invoke(arguments, *cpuDevice);
  ASSERT_EQ(results.size(), 1u);

  auto resultReady = std::make_shared<std::promise<void>>();
  auto resultReadyFuture = resultReady->get_future();
  results[0].andThenSync([resultReady] { resultReady->set_value(); });
  ASSERT_EQ(resultReadyFuture.wait_for(kTimeout), std::future_status::ready);
  ASSERT_FALSE(results[0].isError());
  EXPECT_EQ(results[0].get<int32_t>(), 42);

  // Workers can still be running the executors after the result resolves.
  // Wait for them before the registry and the device go away.
  results.clear();
  file.reset();
  EXPECT_EQ(bufferDestroyed.wait_for(kTimeout), std::future_status::ready);
}
} // namespace
