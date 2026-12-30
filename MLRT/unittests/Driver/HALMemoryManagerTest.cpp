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
// Checks the HAL MemoryManager against the legacy DeviceContext's behavior.
//
//===----------------------------------------------------------------------===//

#include "MLRT/lib/Driver/DeviceContext/HAL/HALMemoryManager.h"
#include "MLRT/Driver/DeviceContext/DriverPluginSpec.h"
#include "MLRT/lib/Driver/DeviceContext/HAL/HALMemoryManagerBindings.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace M;
using namespace M::Driver::HAL;

#define ASSERT_NO_ERR(expr)                                                    \
  do {                                                                         \
    auto _result_ = (expr);                                                    \
    ASSERT_FALSE(_result_.isError()) << _result_.getError();                   \
  } while (0)

namespace {

constexpr size_t kMiB = 1024 * 1024;
// The legacy CUDA device's texture alignment.
constexpr size_t kAlignment = 512;

// Keeps work recorded after it pending until released.
class QueueGate {
public:
  void hold(Plugin &plugin, M_driver_queue_t queue) {
    ASSERT_NO_ERR(plugin.check(
        plugin.queue_launch_host_func(queue, &QueueGate::wait, this),
        "M_driver_queue_launch_host_func"));
  }
  void release() { open_.store(true); }

private:
  // Runs on a driver thread, and must not call the driver.
  static void wait(void *self) {
    while (!static_cast<QueueGate *>(self)->open_.load())
      std::this_thread::yield();
  }
  std::atomic<bool> open_ = false;
};

// Stands in for two plugin calls. The synchronous free frees, or keeps the
// memory in `deferred` if `deferFrees` is set, counts the call, then fails if
// `failFrees` is set. Recording an event fails without recording if
// `failRecords` is set.
struct PluginSpy {
  static inline M_driver_memory_free_sync_func_ptr_t realFree = nullptr;
  static inline M_driver_queue_record_event_func_ptr_t realRecord = nullptr;
  static inline std::atomic<int> frees = 0;
  static inline std::atomic<bool> failFrees = false;
  static inline std::atomic<bool> failRecords = false;
  static inline std::atomic<bool> deferFrees = false;
  static inline std::vector<M_driver_memory_t> deferred;

  static M_driver_status_t freeSync(M_driver_context_t context,
                                    M_driver_memory_t memory) {
    M_driver_status_t status = M_DRIVER_STATUS_SUCCESS;
    if (deferFrees.load())
      deferred.push_back(memory);
    else
      status = realFree(context, memory);
    ++frees;
    return failFrees.load() ? M_DRIVER_STATUS_UNKNOWN_ERROR : status;
  }
  static M_driver_status_t recordEvent(M_driver_queue_t queue,
                                       M_driver_event_t event) {
    if (failRecords.load())
      return M_DRIVER_STATUS_UNKNOWN_ERROR;
    return realRecord(queue, event);
  }
};

// Takes ownership of a C binding's error.
std::string takeError(const char *error) {
  if (error == nullptr)
    return "";
  std::string message = error;
  free(const_cast<char *>(error));
  return message;
}

class HALMemoryManagerTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    const char *spec = std::getenv("MODULAR_DRIVER_PLUGINS");
    ASSERT_NE(spec, nullptr);
    for (const M::Driver::DriverPluginEntry &entry :
         M::Driver::parseDriverPluginSpec(spec)) {
      if (entry.name.empty() || entry.name == "CPU")
        continue;
      so_ = dlopen(entry.path.str().c_str(), RTLD_NOW | RTLD_LOCAL);
      break;
    }
    ASSERT_NE(so_, nullptr) << dlerror();
    auto create = reinterpret_cast<M_driver_create_func_ptr_t>(
        dlsym(so_, "M_driver_create"));
    ASSERT_NE(create, nullptr);
    M_driver_version version = {.major = M_DRIVER_INTERFACE_VERSION_MAJOR,
                                .minor = M_DRIVER_INTERFACE_VERSION_MINOR,
                                .patch = M_DRIVER_INTERFACE_VERSION_PATCH};
    M_driver_driver_t driver = nullptr;
    ASSERT_EQ(create(&version, &driver), M_DRIVER_STATUS_SUCCESS);
    ErrorOr<std::shared_ptr<Plugin>> plugin = Plugin::fromHandle(so_, driver);
    ASSERT_FALSE(plugin.isError()) << plugin.getError();
    plugin_ = new std::shared_ptr<Plugin>(plugin.takeValue());
    Plugin &p = **plugin_;
    ASSERT_NO_ERR(p.check(p.device_get(driver, 0, &device_), "device_get"));
    ASSERT_NO_ERR(
        p.check(p.context_create(device_, &context_), "context_create"));
  }

  static void TearDownTestSuite() {
    if (plugin_ == nullptr)
      return;
    Plugin &p = **plugin_;
    p.context_destroy(context_);
    p.destroy(p.driver);
    delete plugin_;
    plugin_ = nullptr;
  }

  void SetUp() override {
    ASSERT_NE(plugin_, nullptr);
    ErrorOr<std::shared_ptr<DeviceMemory>> device = DeviceMemory::create(
        *plugin_, context_, "cuda", /*deviceId=*/0, kAlignment);
    ASSERT_FALSE(device.isError()) << device.getError();
    device_memory_ = device.takeValue();
  }

  void TearDown() override {
    gate_.release();
    for (M_driver_queue_t queue : queues_)
      EXPECT_NO_ERR(plugin().check(plugin().queue_synchronize(queue),
                                   "queue_synchronize"));
    for (std::shared_ptr<StreamMemory> &stream : streams_)
      EXPECT_NO_ERR(stream->synchronize());
    streams_.clear();
    device_memory_.reset();
    for (M_driver_queue_t queue : queues_)
      plugin().queue_destroy(context_, queue);
    queues_.clear();
  }

  Plugin &plugin() { return **plugin_; }

  M_driver_queue_t newQueue() {
    M_driver_queue_t queue = nullptr;
    EXPECT_NO_ERR(plugin().check(plugin().queue_create(context_, &queue),
                                 "queue_create"));
    queues_.push_back(queue);
    return queue;
  }

  StreamMemory &newStream(M_driver_queue_t baseQueue = nullptr) {
    ErrorOr<std::shared_ptr<StreamMemory>> stream =
        StreamMemory::create(device_memory_, newQueue(), baseQueue);
    EXPECT_FALSE(stream.isError());
    streams_.push_back(stream.takeValue());
    return *streams_.back();
  }

  // A DeviceMemory whose plugin frees and records events through `PluginSpy`.
  std::shared_ptr<DeviceMemory> spiedDevice(bool failFrees) {
    auto spied = std::make_shared<Plugin>(plugin());
    PluginSpy::realFree = plugin().memory_free_sync;
    PluginSpy::realRecord = plugin().queue_record_event;
    PluginSpy::frees = 0;
    PluginSpy::failFrees = failFrees;
    PluginSpy::failRecords = false;
    PluginSpy::deferFrees = false;
    PluginSpy::deferred.clear();
    spied->memory_free_sync = &PluginSpy::freeSync;
    spied->queue_record_event = &PluginSpy::recordEvent;
    ErrorOr<std::shared_ptr<DeviceMemory>> device = DeviceMemory::create(
        spied, context_, "cuda", /*deviceId=*/0, kAlignment);
    EXPECT_FALSE(device.isError()) << device.getError();
    return device.isError() ? nullptr : device.takeValue();
  }

  // A size the budget cannot serve, or 0 when the device has no room for it.
  size_t pastTheBudget(DeviceMemory &device) {
    size_t size = device.deviceManager().getMemoryInfo().total + 32 * kMiB;
    uint64_t free = 0, total = 0;
    EXPECT_NO_ERR(plugin().check(
        plugin().context_memory_info(context_, &free, &total), "memory_info"));
    return size + 32 * kMiB > free ? 0 : size;
  }

  void *allocOk(StreamMemory &stream, size_t size) {
    ErrorOr<void *> ptr = stream.allocateDevice(size);
    EXPECT_FALSE(ptr.isError()) << ptr.getError();
    return ptr.isError() ? nullptr : ptr.takeValue();
  }

  static void *so_;
  static std::shared_ptr<Plugin> *plugin_;
  static M_driver_device_t device_;
  static M_driver_context_t context_;

  // Outlives the work it holds: TearDown releases it and waits for every
  // queue.
  QueueGate gate_;
  std::shared_ptr<DeviceMemory> device_memory_;
  std::vector<M_driver_queue_t> queues_;
  std::vector<std::shared_ptr<StreamMemory>> streams_;
};

void *HALMemoryManagerTest::so_ = nullptr;
std::shared_ptr<Plugin> *HALMemoryManagerTest::plugin_ = nullptr;
M_driver_device_t HALMemoryManagerTest::device_ = nullptr;
M_driver_context_t HALMemoryManagerTest::context_ = nullptr;

TEST_F(HALMemoryManagerTest, SameQueueReusesAFreedBlockAtOnce) {
  StreamMemory &stream = newStream();
  void *a = allocOk(stream, 4 * kMiB);
  ASSERT_NO_ERR(stream.freeDevice(a));
  void *b = allocOk(stream, 4 * kMiB);
  EXPECT_EQ(a, b);
  ASSERT_NO_ERR(stream.freeDevice(b));
}

TEST_F(HALMemoryManagerTest, BlocksAreViewsOfAChunk) {
  StreamMemory &stream = newStream();
  void *a = allocOk(stream, kMiB);
  void *b = allocOk(stream, kMiB);
  ErrorOr<M_driver_memory_view> va = device_memory_->view(a, kMiB);
  ErrorOr<M_driver_memory_view> vb = device_memory_->view(b, kMiB);
  ASSERT_FALSE(va.isError()) << va.getError();
  ASSERT_FALSE(vb.isError()) << vb.getError();
  EXPECT_EQ(va->memory, vb->memory);
  EXPECT_NE(va->offset, vb->offset);
  // A size that wraps the address space reaches past the chunk.
  EXPECT_TRUE(device_memory_->view(b, SIZE_MAX).isError());

  std::vector<uint8_t> in(kMiB, 0x5a), out(kMiB, 0);
  M_driver_memory_view span = *vb;
  ASSERT_NO_ERR(plugin().check(
      plugin().queue_copy_to_device(stream.queue(), &span, in.data()),
      "queue_copy_to_device"));
  ASSERT_NO_ERR(plugin().check(
      plugin().queue_copy_from_device(stream.queue(), out.data(), &span),
      "queue_copy_from_device"));
  ASSERT_NO_ERR(stream.synchronize());
  EXPECT_EQ(in, out);
  ASSERT_NO_ERR(stream.freeDevice(a));
  ASSERT_NO_ERR(stream.freeDevice(b));
}

TEST_F(HALMemoryManagerTest, OtherQueuesReuseOnlyAfterTheQueuePassesTheFree) {
  if (plugin().queue_launch_host_func == nullptr)
    GTEST_SKIP() << "the plugin cannot hold a queue";
  StreamMemory &owner = newStream();
  StreamMemory &other = newStream();
  gate_.hold(plugin(), owner.queue());
  void *a = allocOk(owner, 4 * kMiB);
  ASSERT_NO_ERR(owner.freeDevice(a));
  ASSERT_NO_ERR(owner.pollPendingEvents());
  void *b = allocOk(other, 4 * kMiB);
  EXPECT_NE(a, b);

  gate_.release();
  ASSERT_NO_ERR(owner.synchronize());
  void *c = allocOk(other, 4 * kMiB);
  EXPECT_EQ(a, c);
  ASSERT_NO_ERR(other.freeDevice(b));
  ASSERT_NO_ERR(other.freeDevice(c));
}

TEST_F(HALMemoryManagerTest, ASideStreamsFreeWaitsForItsBaseQueue) {
  if (plugin().queue_launch_host_func == nullptr)
    GTEST_SKIP() << "the plugin cannot hold a queue";
  M_driver_queue_t base = newQueue();
  StreamMemory &side = newStream(base);
  StreamMemory &other = newStream();
  gate_.hold(plugin(), base);
  void *a = allocOk(side, 4 * kMiB);
  ASSERT_NO_ERR(side.freeDevice(a));
  // The side queue has passed the free; the base queue has not.
  ASSERT_NO_ERR(side.synchronize());
  void *b = allocOk(other, 4 * kMiB);
  EXPECT_NE(a, b);

  gate_.release();
  ASSERT_NO_ERR(
      plugin().check(plugin().queue_synchronize(base), "queue_synchronize"));
  ASSERT_NO_ERR(side.synchronize());
  void *c = allocOk(other, 4 * kMiB);
  EXPECT_EQ(a, c);
  ASSERT_NO_ERR(other.freeDevice(b));
  ASSERT_NO_ERR(other.freeDevice(c));
}

TEST_F(HALMemoryManagerTest, ASideStreamsDriverFreeWaitsForItsBaseQueue) {
  if (plugin().queue_launch_host_func == nullptr)
    GTEST_SKIP() << "the plugin cannot hold a queue";
  std::shared_ptr<DeviceMemory> device = spiedDevice(/*failFrees=*/false);
  ASSERT_NE(device, nullptr);
  size_t big = pastTheBudget(*device);
  if (big == 0)
    GTEST_SKIP() << "the budget leaves no room past it";
  M_driver_queue_t base = newQueue();
  ErrorOr<std::shared_ptr<StreamMemory>> created =
      StreamMemory::create(device, newQueue(), base);
  ASSERT_FALSE(created.isError()) << created.getError();
  // Kept by the fixture, so a failed assert releases the gate before the
  // stream's destructor waits for its queue.
  streams_.push_back(created.takeValue());
  StreamMemory &side = *streams_.back();
  void *ptr = allocOk(side, big);
  ASSERT_NE(ptr, nullptr);
  // A driver free can wait for the whole device, which waits for this thread
  // while the base queue is held, so the spy keeps the memory until then.
  PluginSpy::deferFrees = true;
  gate_.hold(plugin(), base);
  ASSERT_NO_ERR(side.freeDevice(ptr));
  // The side queue has passed the free; the base queue has not.
  ASSERT_NO_ERR(side.synchronize());
  EXPECT_EQ(PluginSpy::frees, 0);

  gate_.release();
  ASSERT_NO_ERR(
      plugin().check(plugin().queue_synchronize(base), "queue_synchronize"));
  ASSERT_NO_ERR(side.synchronize());
  EXPECT_EQ(PluginSpy::frees, 1);
  PluginSpy::deferFrees = false;
  for (M_driver_memory_t memory : PluginSpy::deferred)
    EXPECT_NO_ERR(plugin().check(plugin().memory_free_sync(context_, memory),
                                 "memory_free_sync"));
  PluginSpy::deferred.clear();
}

TEST_F(HALMemoryManagerTest, EventsComeFromAPool) {
  StreamMemory &stream = newStream();
  auto cycle = [&] {
    void *a = allocOk(stream, kMiB);
    ASSERT_NO_ERR(stream.freeDevice(a));
    ASSERT_NO_ERR(stream.synchronize());
  };
  for (int i = 0; i < 4; ++i)
    cycle();
  size_t created = device_memory_->events()->createdForTesting();
  EXPECT_GT(created, 0u);
  for (int i = 0; i < 64; ++i)
    cycle();
  EXPECT_EQ(device_memory_->events()->createdForTesting(), created);
}

TEST_F(HALMemoryManagerTest, ARequestOverTheBudgetFallsThroughToTheDriver) {
  StreamMemory &stream = newStream();
  size_t size = pastTheBudget(*device_memory_);
  if (size == 0)
    GTEST_SKIP() << "the budget leaves no room past it";
  ErrorOr<void *> big = stream.allocateDevice(size);
  ASSERT_FALSE(big.isError()) << big.getError();
  EXPECT_EQ(
      device_memory_->deviceManager().getAllocationStats().driverFallbacks, 1u);
  ASSERT_FALSE(device_memory_->view(*big, size).isError());
  EXPECT_TRUE(device_memory_->view(*big, size + 1).isError());
  ASSERT_NO_ERR(stream.freeDevice(*big));
  ASSERT_NO_ERR(stream.synchronize());
}

// As on legacy, a request the driver serves first gives the driver back the
// fallthrough frees the queue has passed.
TEST_F(HALMemoryManagerTest, ARequestOverTheBudgetFirstRunsPassedFrees) {
  StreamMemory &stream = newStream();
  size_t big = pastTheBudget(*device_memory_);
  if (big == 0)
    GTEST_SKIP() << "the budget leaves no room past it";
  void *first = allocOk(stream, big);
  ASSERT_NE(first, nullptr);
  ASSERT_NO_ERR(stream.freeDevice(first));
  // The queue passes the free, but nothing polls the stream.
  ASSERT_NO_ERR(plugin().check(plugin().queue_synchronize(stream.queue()),
                               "queue_synchronize"));
  ASSERT_NE(stream.pendingForTesting(), 0u);
  void *second = allocOk(stream, big);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(stream.pendingForTesting(), 0u);
  ASSERT_NO_ERR(stream.freeDevice(second));
}

TEST_F(HALMemoryManagerTest, AZeroSizeRequestIsAnError) {
  EXPECT_TRUE(newStream().allocateDevice(0).isError());
}

TEST_F(HALMemoryManagerTest, AFailedDeferredFreeIsReportedBySynchronize) {
  std::shared_ptr<DeviceMemory> device = spiedDevice(/*failFrees=*/true);
  ASSERT_NE(device, nullptr);
  size_t big = pastTheBudget(*device);
  if (big == 0)
    GTEST_SKIP() << "the budget leaves no room past it";
  ErrorOr<std::shared_ptr<StreamMemory>> stream =
      StreamMemory::create(device, newQueue());
  ASSERT_FALSE(stream.isError()) << stream.getError();
  void *ptr = allocOk(**stream, big);
  ASSERT_NE(ptr, nullptr);
  ASSERT_NO_ERR((*stream)->freeDevice(ptr));
  ErrorOrSuccess synced = (*stream)->synchronize();
  ASSERT_TRUE(synced.isError());
  EXPECT_NE(std::string(synced.getError()).find("M_driver_memory_free_sync"),
            std::string::npos);
  EXPECT_EQ(PluginSpy::frees, 1);
  // Reported once.
  EXPECT_NO_ERR((*stream)->synchronize());
}

TEST_F(HALMemoryManagerTest, AFreeThatCannotBeQueuedCanBeRetried) {
  std::shared_ptr<DeviceMemory> device = spiedDevice(/*failFrees=*/false);
  ASSERT_NE(device, nullptr);
  size_t big = pastTheBudget(*device);
  if (big == 0)
    GTEST_SKIP() << "the budget leaves no room past it";
  ErrorOr<std::shared_ptr<StreamMemory>> stream =
      StreamMemory::create(device, newQueue());
  ASSERT_FALSE(stream.isError()) << stream.getError();
  void *ptr = allocOk(**stream, big);
  ASSERT_NE(ptr, nullptr);
  PluginSpy::failRecords = true;
  EXPECT_TRUE((*stream)->freeDevice(ptr).isError());
  PluginSpy::failRecords = false;
  ASSERT_NO_ERR((*stream)->freeDevice(ptr));
  ASSERT_NO_ERR((*stream)->synchronize());
  EXPECT_EQ(PluginSpy::frees, 1);
}

TEST_F(HALMemoryManagerTest, DestroyingAStreamRunsItsPendingFrees) {
  std::shared_ptr<DeviceMemory> device = spiedDevice(/*failFrees=*/false);
  ASSERT_NE(device, nullptr);
  size_t big = pastTheBudget(*device);
  if (big == 0)
    GTEST_SKIP() << "the budget leaves no room past it";
  ErrorOr<std::shared_ptr<StreamMemory>> stream =
      StreamMemory::create(device, newQueue());
  ASSERT_FALSE(stream.isError()) << stream.getError();
  void *ptr = allocOk(**stream, big);
  ASSERT_NE(ptr, nullptr);
  ASSERT_NO_ERR((*stream)->freeDevice(ptr));
  ASSERT_NE((*stream)->pendingForTesting(), 0u);
  stream->reset();
  EXPECT_EQ(PluginSpy::frees, 1);
}

TEST_F(HALMemoryManagerTest, AFreeThatFailsAtTeardownIsPrinted) {
  std::shared_ptr<DeviceMemory> device = spiedDevice(/*failFrees=*/true);
  ASSERT_NE(device, nullptr);
  size_t big = pastTheBudget(*device);
  if (big == 0)
    GTEST_SKIP() << "the budget leaves no room past it";
  ErrorOr<std::shared_ptr<StreamMemory>> stream =
      StreamMemory::create(device, newQueue());
  ASSERT_FALSE(stream.isError()) << stream.getError();
  void *ptr = allocOk(**stream, big);
  ASSERT_NE(ptr, nullptr);
  ASSERT_NO_ERR((*stream)->freeDevice(ptr));
  testing::internal::CaptureStderr();
  stream->reset();
  std::string printed = testing::internal::GetCapturedStderr();
  EXPECT_EQ(PluginSpy::frees, 1);
  EXPECT_NE(printed.find("M_driver_memory_free_sync"), std::string::npos)
      << printed;
}

TEST_F(HALMemoryManagerTest, TheCBindingsServeAQueue) {
  AsyncRT_HALMemDevice *device = nullptr;
  ASSERT_EQ(takeError(AsyncRT_HALMemDevice_create(&device, so_, plugin().driver,
                                                  context_, "cuda",
                                                  /*device_id=*/0, kAlignment)),
            "");
  AsyncRT_HALMemStream *stream = nullptr;
  ASSERT_EQ(takeError(AsyncRT_HALMemStream_create(&stream, device, newQueue(),
                                                  /*base_queue=*/nullptr)),
            "");

  // The plugin finds each block from its view alone. Two blocks, so one sits
  // past the start of its chunk.
  uint64_t addresses[2] = {};
  M_driver_memory_view views[2] = {};
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(takeError(AsyncRT_HALMemStream_allocDevice(
                  stream, kMiB, &addresses[i], &views[i])),
              "");
    EXPECT_EQ(addresses[i] % kAlignment, 0u);
    EXPECT_EQ(views[i].size, kMiB);
    void *base = nullptr;
    ASSERT_NO_ERR(plugin().check(
        plugin().memory_property(views[i].memory,
                                 M_DRIVER_MEMORY_PROPERTY_ADDRESS, &base),
        "M_driver_memory_property"));
    EXPECT_EQ(reinterpret_cast<uint64_t>(base) + views[i].offset, addresses[i]);
  }
  EXPECT_TRUE(views[0].offset != 0 || views[1].offset != 0);
  for (uint64_t address : addresses)
    ASSERT_EQ(takeError(AsyncRT_HALMemStream_freeDevice(stream, address)), "");

  EXPECT_EQ(takeError(AsyncRT_HALMemStream_poll(stream)), "");
  AsyncRT_HALMemStream_release(stream);

  uint64_t free = 0, total = 0;
  EXPECT_EQ(takeError(AsyncRT_HALMemDevice_memoryInfo(device, &free, &total)),
            "");
  EXPECT_GT(total, 0u);
  EXPECT_LE(free, total);
  AsyncRT_HALMemDevice_release(device);
}

} // namespace
