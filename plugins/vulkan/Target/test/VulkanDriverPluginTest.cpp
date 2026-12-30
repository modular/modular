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
// Contract and execution tests for the Vulkan hardware plugin's HAL driver.
// Device cases require the host's Vulkan loader and a supported device (Mesa
// RADV or Mesa Lavapipe); the test is `manual` and run with
// `--config=vulkan-rdna` or `--config=vulkan-lavapipe`.
//
//===----------------------------------------------------------------------===//

#include "Fixture.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace {

std::string readFile(const char *path) {
  std::ifstream file(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file), {});
}

struct Buffer {
  M_driver_memory_t memory = nullptr;
  uint64_t address = 0;
  uint64_t size = 0;
};

struct Kernel {
  std::string spirv;
  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t function = nullptr;
};

} // namespace

TEST_F(VulkanDriverPluginTest, OptionalGroups) {
  EXPECT_TRUE(memory_async_group.present());
  EXPECT_TRUE(current_context_group.present());
  EXPECT_FALSE(occupancy_group.present());
  EXPECT_FALSE(tensor_map_group.present());
  EXPECT_FALSE(peer_access_group.present());
  EXPECT_FALSE(completion_flag_group.present());
  EXPECT_FALSE(completion_flag_reset_group.present());
  EXPECT_FALSE(completion_flag_address_group.present());
  EXPECT_FALSE(host_func_group.present());
  EXPECT_FALSE(queue_priority_group.present());
}

TEST_F(VulkanDriverPluginTest, CreateOverwritesVersionWithItsOwn) {
  M_driver_version version = {M_DRIVER_INTERFACE_VERSION_MAJOR, 0xBADu,
                              0xBADu};
  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
  EXPECT_SUCCESS(destroy(other));
}

TEST_F(VulkanDriverPluginTest, CreateRejectsNullVersion) {
  M_driver_driver_t other = nullptr;
  EXPECT_EQ(create(nullptr, &other), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(other, nullptr);
}

TEST_F(VulkanDriverPluginTest, CreateRejectsMismatchedMajorVersion) {
  M_driver_version version = interfaceVersion();
  version.major = M_DRIVER_INTERFACE_VERSION_MAJOR + 1;
  M_driver_driver_t other = nullptr;
  EXPECT_EQ(create(&version, &other),
            M_DRIVER_STATUS_INCOMPATIBLE_VERSION);
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
  EXPECT_EQ(other, nullptr);
}

TEST_F(VulkanDriverPluginTest, CreateSucceedsWhenCallerMinorVersionIsGreater) {
  M_driver_version version = interfaceVersion();
  version.minor = M_DRIVER_INTERFACE_VERSION_MINOR + 1;
  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_SUCCESS(destroy(other));
}

TEST_F(VulkanDriverPluginTest, PropertyReportsApiAndVersion) {
  const char *apiName = nullptr;
  ASSERT_SUCCESS(property(driver, M_DRIVER_PROPERTY_API, &apiName));
  ASSERT_NE(apiName, nullptr);
  EXPECT_STREQ(apiName, "vulkan");
  M_driver_version version = {};
  ASSERT_SUCCESS(property(driver, M_DRIVER_PROPERTY_VERSION, &version));
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
  EXPECT_EQ(property(driver, "no_such_property", &version),
            M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
}

TEST_F(VulkanDriverPluginTest, StatusMessageCoversStandardCodes) {
  char message[128];
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_SUCCESS, message,
                                sizeof message));
  EXPECT_STREQ(message, "Success");
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_UNSUPPORTED, message,
                                sizeof message));
  EXPECT_STREQ(message, "Unsupported");
  EXPECT_EQ(status_message(driver, M_DRIVER_STATUS_SUCCESS, nullptr, 128),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
  EXPECT_EQ(status_message(driver, M_DRIVER_STATUS_SUCCESS, message, 0),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
  EXPECT_EQ(status_message(driver, 1, message, sizeof message),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
}

TEST_F(VulkanDriverPluginTest, DeviceEnumeratesWithNameAndArch) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  EXPECT_EQ(count, 1);
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  ASSERT_NE(device, nullptr);
  EXPECT_EQ(device_get(driver, 1, nullptr), M_DRIVER_STATUS_INVALID_ARG);
  M_driver_device_t bad = nullptr;
  EXPECT_EQ(device_get(driver, 1, &bad), M_DRIVER_STATUS_BAD_DEVICE);
  char name[M_DRIVER_DEVICE_PROPERTY_MAX_LEN];
  char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN];
  ASSERT_SUCCESS(device_property(device, M_DRIVER_DEVICE_PROPERTY_NAME, name));
  ASSERT_SUCCESS(device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, arch));
  EXPECT_GT(std::strlen(name), 0u);
  EXPECT_TRUE(std::strcmp(arch, "rdna") == 0 ||
              std::strcmp(arch, "lavapipe") == 0)
      << arch;
  int32_t value = 0;
  EXPECT_EQ(device_attribute(device, 75, &value),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
  EXPECT_EQ(device_attribute(device, 1, &value),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
  EXPECT_EQ(device_property(device, "nope", name),
            M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
}

TEST_F(VulkanDriverPluginTest, ContextAndCurrentContext) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  uint64_t freeBytes = 0, totalBytes = 0;
  ASSERT_SUCCESS(context_memory_info(context, &freeBytes, &totalBytes));
  EXPECT_GT(totalBytes, 0u);
  EXPECT_LE(freeBytes, totalBytes);

  ASSERT_SUCCESS(context_set_current(context));
  M_driver_native_handle_t handle = 0;
  ASSERT_SUCCESS(context_get_current_driver_context(context, &handle));
  EXPECT_EQ(handle, reinterpret_cast<M_driver_native_handle_t>(context));
  ASSERT_SUCCESS(context_set_current_driver_context(context, 0));
  ASSERT_SUCCESS(context_get_current_driver_context(context, &handle));
  EXPECT_EQ(handle, 0);
  EXPECT_EQ(context_memory_info(context, nullptr, &totalBytes),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, MemoryAllocZeroAndPinned) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));

  M_driver_memory_t zero = reinterpret_cast<M_driver_memory_t>(0x1);
  ASSERT_SUCCESS(memory_alloc_sync(context, 0, &zero));
  EXPECT_EQ(zero, nullptr);
  ASSERT_SUCCESS(memory_alloc_pinned(context, 0, &zero));
  EXPECT_EQ(zero, nullptr);
  EXPECT_SUCCESS(memory_free_sync(context, nullptr));
  EXPECT_SUCCESS(memory_free_pinned(context, nullptr));

  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(context, 64, &pinned));
  void *host = nullptr;
  ASSERT_SUCCESS(memory_property(pinned, M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                                 &host));
  ASSERT_NE(host, nullptr);
  std::memset(host, 0x5A, 64);
  void *hostAddress = nullptr;
  ASSERT_SUCCESS(memory_property(
      pinned, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS, &hostAddress));
  EXPECT_EQ(hostAddress, host);
  bool reachable = false;
  ASSERT_SUCCESS(memory_property(
      pinned, M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE, &reachable));
  EXPECT_TRUE(reachable);
  ASSERT_SUCCESS(memory_free_pinned(context, pinned));

  M_driver_memory_t deviceMemory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, 64, &deviceMemory));
  void *deviceAddress = nullptr;
  ASSERT_SUCCESS(memory_property(
      deviceMemory, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &deviceAddress));
  EXPECT_NE(deviceAddress, nullptr);
  EXPECT_EQ(memory_property(deviceMemory,
                            M_DRIVER_MEMORY_PROPERTY_HOST_REACHABLE,
                            &reachable),
            M_DRIVER_STATUS_SUCCESS);
  EXPECT_FALSE(reachable);
  void *notHost = nullptr;
  EXPECT_EQ(memory_property(deviceMemory,
                            M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS, &notHost),
            M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
  ASSERT_SUCCESS(memory_free_sync(context, deviceMemory));
  EXPECT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, MemoryWrapUnwrapRoundTrip) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  constexpr uint64_t size = 256;
  std::array<uint8_t, size> content;
  for (uint64_t i = 0; i < size; ++i)
    content[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
  M_driver_memory_t orig = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, size, &orig));
  M_driver_memory_view view{orig, 0, size};
  ASSERT_SUCCESS(copy_to_device_sync(context, &view, content.data()));
  uint64_t address = 0;
  ASSERT_SUCCESS(
      memory_property(orig, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));

  // Non-owning alias reads the same bytes; freeing it leaves orig alive.
  M_driver_memory_t alias = nullptr;
  ASSERT_SUCCESS(memory_wrap(context, address, size, false, &alias));
  std::array<uint8_t, size> out{};
  M_driver_memory_view aliasView{alias, 0, size};
  ASSERT_SUCCESS(copy_from_device_sync(context, out.data(), &aliasView));
  EXPECT_EQ(out, content);
  ASSERT_SUCCESS(memory_free_sync(context, alias));

  // Unwrap transfers ownership; an owning wrap re-adopts and frees it.
  uint64_t unwrapped = 0;
  ASSERT_SUCCESS(memory_unwrap(context, orig, &unwrapped));
  EXPECT_EQ(unwrapped, address);
  uint64_t again = 0;
  ASSERT_SUCCESS(memory_unwrap(context, orig, &again));
  EXPECT_EQ(again, address);
  M_driver_memory_t owner = nullptr;
  ASSERT_SUCCESS(memory_wrap(context, unwrapped, size, true, &owner));
  out.fill(0);
  M_driver_memory_view ownerView{owner, 0, size};
  ASSERT_SUCCESS(copy_from_device_sync(context, out.data(), &ownerView));
  EXPECT_EQ(out, content);
  ASSERT_SUCCESS(memory_free_sync(context, orig)); // bookkeeping only
  ASSERT_SUCCESS(memory_free_sync(context, owner)); // frees the region

  // Unknown addresses are not representable as wrapped device allocations.
  M_driver_memory_t unknown = nullptr;
  EXPECT_EQ(memory_wrap(context, 0x12345000, 64, false, &unknown),
            M_DRIVER_STATUS_UNIMPLEMENTED);
  EXPECT_EQ(memory_wrap(context, 0, 64, false, &unknown),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, QueueTransfersAndFill) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(context, &queue));
  bool isStream = false;
  ASSERT_SUCCESS(queue_is_stream(queue, &isStream));
  EXPECT_TRUE(isStream);
  uint64_t native = 0;
  ASSERT_SUCCESS(queue_property(queue, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE,
                                &native));
  EXPECT_NE(native, 0u);

  constexpr uint64_t n = 64;
  M_driver_memory_t a = nullptr, b = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, n * 4, &a));
  ASSERT_SUCCESS(memory_alloc_sync(context, n * 4, &b));
  std::vector<uint32_t> input(n), output(n, 0);
  for (uint64_t i = 0; i < n; ++i)
    input[i] = static_cast<uint32_t>(i);
  M_driver_memory_view wholeA{a, 0, n * 4}, wholeB{b, 0, n * 4};
  M_driver_memory_view firstHalfA{a, 0, n * 2}, secondHalfA{a, n * 2, n * 2};
  ASSERT_SUCCESS(queue_copy_to_device(queue, &wholeA, input.data()));
  ASSERT_SUCCESS(queue_copy_intra_device(queue, &wholeB, &wholeA));
  ASSERT_SUCCESS(queue_synchronize(queue));
  ASSERT_SUCCESS(queue_copy_from_device(queue, output.data(), &wholeB));
  ASSERT_SUCCESS(queue_synchronize(queue));
  EXPECT_EQ(output, input);

  ASSERT_SUCCESS(queue_fill(queue, &wholeB, 0xDEADBEEFull, 4));
  ASSERT_SUCCESS(queue_set_memory(queue, &firstHalfA, 0x11));
  ASSERT_SUCCESS(queue_copy_to_device(queue, &secondHalfA,
                                     output.data() + n / 2));
  ASSERT_SUCCESS(queue_synchronize(queue));
  std::vector<uint32_t> readBack(n);
  ASSERT_SUCCESS(queue_copy_from_device(queue, readBack.data(), &wholeA));
  ASSERT_SUCCESS(queue_synchronize(queue));
  for (uint64_t i = 0; i < n; ++i)
    EXPECT_EQ(readBack[i], i < n / 2 ? 0x11111111u : input[i]);

  // Zero-size views with a null handle are no-ops.
  M_driver_memory_view empty{nullptr, 0, 0};
  EXPECT_SUCCESS(queue_copy_to_device(queue, &empty, nullptr));
  EXPECT_SUCCESS(queue_copy_from_device(queue, nullptr, &empty));
  EXPECT_SUCCESS(queue_copy_intra_device(queue, &empty, &empty));
  EXPECT_SUCCESS(queue_set_memory(queue, &empty, 1));
  EXPECT_SUCCESS(queue_fill(queue, &empty, 1, 4));
  M_driver_memory_view noHandle{nullptr, 0, 4};
  EXPECT_EQ(queue_copy_to_device(queue, &noHandle, input.data()),
            M_DRIVER_STATUS_BAD_MEMORY);

  M_driver_memory_view emptyView{nullptr, 0, 0};
  EXPECT_EQ(queue_copy_inter_device(queue, &emptyView, &emptyView, context),
            M_DRIVER_STATUS_UNIMPLEMENTED);
  EXPECT_EQ(queue_copy_inter_device(queue, &emptyView, &emptyView, nullptr),
            M_DRIVER_STATUS_BAD_CONTEXT);

  ASSERT_SUCCESS(memory_free_sync(context, b));
  ASSERT_SUCCESS(memory_free_sync(context, a));
  ASSERT_SUCCESS(queue_destroy(context, queue));
  EXPECT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, EventRecordWaitAndReady) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(context, &queue));
  M_driver_event_t event = nullptr;
  ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE,
                              &event));
  bool ready = false;
  ASSERT_SUCCESS(is_event_ready(context, event, &ready));
  EXPECT_TRUE(ready); // unrecorded events count as complete

  constexpr uint64_t n = 32;
  M_driver_memory_t a = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, n * 4, &a));
  std::vector<uint32_t> input(n, 3), output(n, 0);
  M_driver_memory_view view{a, 0, n * 4};
  ASSERT_SUCCESS(queue_copy_to_device(queue, &view, input.data()));
  ASSERT_SUCCESS(queue_record_event(queue, event));
  ASSERT_SUCCESS(event_synchronize(context, event));
  ASSERT_SUCCESS(is_event_ready(context, event, &ready));
  EXPECT_TRUE(ready);
  ASSERT_SUCCESS(queue_wait_for_events(queue, &event, 1));
  ASSERT_SUCCESS(queue_copy_from_device(queue, output.data(), &view));
  ASSERT_SUCCESS(queue_synchronize(queue));
  EXPECT_EQ(output, input);
  EXPECT_EQ(event_create(context, 0x80u, &event), M_DRIVER_STATUS_INVALID_ARG);
  ASSERT_SUCCESS(event_destroy(context, event));
  ASSERT_SUCCESS(memory_free_sync(context, a));
  ASSERT_SUCCESS(queue_destroy(context, queue));
  ASSERT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, BundleRejectsBadInputs) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  std::string garbage(32, 'x');
  M_driver_static_bundle badBundle{garbage.data(), garbage.size(), "object",
                                   6};
  M_driver_runtime_bundle_t bundle = nullptr;
  EXPECT_EQ(bundle_load(context, &badBundle, nullptr, &bundle),
            M_DRIVER_STATUS_INCOMPATIBLE);
  EXPECT_EQ(bundle, nullptr);
  std::array<uint32_t, 8> noAbi{};
  noAbi[0] = 0x07230203;
  noAbi[1] = 0x00010600;
  noAbi[2] = 1;
  noAbi[4] = 0;
  M_driver_static_bundle abiLess{noAbi.data(), noAbi.size() * 4, "object", 6};
  EXPECT_EQ(bundle_load(context, &abiLess, nullptr, &bundle),
            M_DRIVER_STATUS_BAD_BUNDLE);
  EXPECT_EQ(bundle_load(context, nullptr, nullptr, &bundle),
            M_DRIVER_STATUS_BAD_BUNDLE);
  EXPECT_EQ(bundle_load(context, &badBundle, nullptr, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(bundle_unload(context, nullptr), M_DRIVER_STATUS_BAD_BUNDLE);
  EXPECT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, RepeatedBundleAndFunctionLoad) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  const char *path = std::getenv("VULKAN_SPIRV_VADD");
  ASSERT_NE(path, nullptr);
  std::string spirv = readFile(path);
  ASSERT_GT(spirv.size(), 20u);
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  M_driver_static_bundle staticBundle{spirv.data(), spirv.size(), "object",
                                      6};
  M_driver_runtime_bundle_t first = nullptr, second = nullptr;
  ASSERT_SUCCESS(bundle_load(context, &staticBundle, nullptr, &first));
  ASSERT_SUCCESS(bundle_load(context, &staticBundle, nullptr, &second));
  EXPECT_NE(first, second);
  M_driver_function_t f1 = nullptr, f2 = nullptr;
  ASSERT_SUCCESS(function_load(context, first, "vadd", 4, &f1));
  ASSERT_SUCCESS(function_load(context, second, "vadd", 4, &f2));
  ASSERT_NE(f1, f2);
  uint64_t native = 0;
  ASSERT_SUCCESS(function_property(context, f1,
                                   M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE,
                                   &native));
  EXPECT_NE(native, 0u);
  M_driver_function_t missing =
      reinterpret_cast<M_driver_function_t>(0x1);
  EXPECT_EQ(function_load(context, first, "no_such_kernel", 14, &missing),
            M_DRIVER_STATUS_UNKNOWN_SYMBOL);
  EXPECT_EQ(function_load(context, first, nullptr, 4, &missing),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(function_set_attribute(context, f1, 0, 0),
            M_DRIVER_STATUS_UNIMPLEMENTED);
  ASSERT_SUCCESS(function_unload(context, f1));
  ASSERT_SUCCESS(bundle_unload(context, first));
  M_driver_function_t reloaded = nullptr;
  ASSERT_SUCCESS(function_load(context, second, "vadd", 4, &reloaded));
  ASSERT_SUCCESS(function_unload(context, reloaded));
  ASSERT_SUCCESS(function_unload(context, f2));
  ASSERT_SUCCESS(bundle_unload(context, second));
  ASSERT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, LaunchesVectorAddAndGuardsTail) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  const char *path = std::getenv("VULKAN_SPIRV_VADD");
  ASSERT_NE(path, nullptr);
  std::string spirv = readFile(path);
  ASSERT_GT(spirv.size(), 20u);

  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(context, &queue));
  M_driver_static_bundle staticBundle{spirv.data(), spirv.size(), "object",
                                      6};
  M_driver_runtime_bundle_t bundle = nullptr;
  ASSERT_SUCCESS(bundle_load(context, &staticBundle, nullptr, &bundle));
  M_driver_function_t function = nullptr;
  ASSERT_SUCCESS(function_load(context, bundle, "vadd", 4, &function));

  constexpr uint32_t n = 1000, block = 64;
  constexpr uint32_t grid = (n + block - 1) / block;
  M_driver_memory_t a = nullptr, b = nullptr, c = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, n * 4, &a));
  ASSERT_SUCCESS(memory_alloc_sync(context, n * 4, &b));
  ASSERT_SUCCESS(memory_alloc_sync(context, (n + block) * 4, &c));
  std::vector<float> ha(n), hb(n);
  std::vector<float> hc(n + block, -1.0f);
  for (uint32_t i = 0; i < n; ++i) {
    ha[i] = static_cast<float>(i + 1);
    hb[i] = static_cast<float>(2 * (i + 1));
  }
  M_driver_memory_view va{a, 0, n * 4}, vb{b, 0, n * 4},
      vc{c, 0, (n + block) * 4};
  ASSERT_SUCCESS(queue_copy_to_device(queue, &va, ha.data()));
  ASSERT_SUCCESS(queue_copy_to_device(queue, &vb, hb.data()));
  ASSERT_SUCCESS(queue_fill(queue, &vc, 0xbf800000ull, 4));
  void *pa = nullptr, *pb = nullptr, *pc = nullptr;
  ASSERT_SUCCESS(memory_property(a, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &pa));
  ASSERT_SUCCESS(memory_property(b, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &pb));
  ASSERT_SUCCESS(memory_property(c, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &pc));
  uint64_t arg0 = reinterpret_cast<uint64_t>(pa);
  uint64_t arg1 = reinterpret_cast<uint64_t>(pb);
  uint64_t arg2 = reinterpret_cast<uint64_t>(pc);
  int32_t arg3 = static_cast<int32_t>(n);
  void *args[4] = {&arg0, &arg1, &arg2, &arg3};
  uint64_t sizes[4] = {8, 8, 8, 4};
  M_driver_queue_execute_config_t config{};
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
  config.config.gpu.grid = {grid, 1, 1};
  config.config.gpu.block = {block, 1, 1};
  ASSERT_SUCCESS(queue_execute(queue, function, &config, args, sizes, 4));
  ASSERT_SUCCESS(queue_copy_from_device(queue, hc.data(), &vc));
  ASSERT_SUCCESS(queue_synchronize(queue));
  for (uint32_t i = 0; i < n; ++i)
    ASSERT_EQ(hc[i], 3.0f * static_cast<float>(i + 1)) << "element " << i;
  for (uint32_t i = n; i < n + block; ++i)
    ASSERT_EQ(hc[i], -1.0f) << "guard " << i;

  // Argument checks.
  EXPECT_EQ(queue_execute(queue, function, &config, args, sizes, 3),
            M_DRIVER_STATUS_INVALID_ARG);
  uint64_t badSize[4] = {8, 8, 8, 8};
  EXPECT_EQ(queue_execute(queue, function, &config, args, badSize, 4),
            M_DRIVER_STATUS_INVALID_ARG);
  args[3] = nullptr;
  EXPECT_EQ(queue_execute(queue, function, &config, args, sizes, 4),
            M_DRIVER_STATUS_INVALID_ARG);
  args[3] = &arg3;
  config.config.gpu.shared_mem_bytes = 64;
  EXPECT_EQ(queue_execute(queue, function, &config, args, sizes, 4),
            M_DRIVER_STATUS_UNSUPPORTED);
  config.config.gpu.shared_mem_bytes = 0;
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU;
  EXPECT_EQ(queue_execute(queue, function, &config, args, sizes, 4),
            M_DRIVER_STATUS_EXECUTE_MODE_NOT_SUPPORTED);

  ASSERT_SUCCESS(memory_free_sync(context, a));
  ASSERT_SUCCESS(memory_free_sync(context, b));
  ASSERT_SUCCESS(memory_free_sync(context, c));
  ASSERT_SUCCESS(function_unload(context, function));
  ASSERT_SUCCESS(bundle_unload(context, bundle));
  ASSERT_SUCCESS(queue_destroy(context, queue));
  ASSERT_SUCCESS(context_destroy(context));
}

TEST_F(VulkanDriverPluginTest, LaunchThroughMisalignedView) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  if (count == 0)
    GTEST_SKIP() << "no supported Vulkan device visible";
  const char *path = std::getenv("VULKAN_SPIRV_VADD");
  ASSERT_NE(path, nullptr);
  std::string spirv = readFile(path);
  M_driver_device_t device = nullptr;
  ASSERT_SUCCESS(device_get(driver, 0, &device));
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(context, &queue));
  M_driver_static_bundle staticBundle{spirv.data(), spirv.size(), "object",
                                      6};
  M_driver_runtime_bundle_t bundle = nullptr;
  ASSERT_SUCCESS(bundle_load(context, &staticBundle, nullptr, &bundle));
  M_driver_function_t function = nullptr;
  ASSERT_SUCCESS(function_load(context, bundle, "vadd", 4, &function));

  constexpr uint32_t n = 128;
  // Give a and c one extra float in front and pass the address 4 bytes in.
  M_driver_memory_t a = nullptr, b = nullptr, c = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(context, (n + 1) * 4, &a));
  ASSERT_SUCCESS(memory_alloc_sync(context, n * 4, &b));
  ASSERT_SUCCESS(memory_alloc_sync(context, (n + 1) * 4, &c));
  std::vector<float> ha(n + 1), hb(n), hc(n + 1, -7.0f), zero(n + 1, 0.0f);
  for (uint32_t i = 0; i < n; ++i) {
    ha[i + 1] = static_cast<float>(i + 3);
    hb[i] = static_cast<float>(i + 1);
  }
  M_driver_memory_view va{a, 0, (n + 1) * 4}, vb{b, 0, n * 4},
      vc{c, 0, (n + 1) * 4};
  ASSERT_SUCCESS(queue_copy_to_device(queue, &va, ha.data()));
  ASSERT_SUCCESS(queue_copy_to_device(queue, &vb, hb.data()));
  ASSERT_SUCCESS(queue_copy_to_device(queue, &vc, hc.data()));
  void *pa = nullptr, *pb = nullptr, *pc = nullptr;
  ASSERT_SUCCESS(memory_property(a, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &pa));
  ASSERT_SUCCESS(memory_property(b, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &pb));
  ASSERT_SUCCESS(memory_property(c, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &pc));
  uint64_t arg0 = reinterpret_cast<uint64_t>(pa) + 4;
  uint64_t arg1 = reinterpret_cast<uint64_t>(pb);
  uint64_t arg2 = reinterpret_cast<uint64_t>(pc) + 4;
  int32_t arg3 = static_cast<int32_t>(n);
  void *args[4] = {&arg0, &arg1, &arg2, &arg3};
  uint64_t sizes[4] = {8, 8, 8, 4};
  M_driver_queue_execute_config_t config{};
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
  config.config.gpu.grid = {2, 1, 1};
  config.config.gpu.block = {64, 1, 1};
  ASSERT_SUCCESS(queue_execute(queue, function, &config, args, sizes, 4));
  ASSERT_SUCCESS(queue_copy_from_device(queue, hc.data(), &vc));
  ASSERT_SUCCESS(queue_synchronize(queue));
  EXPECT_EQ(hc[0], -7.0f);
  for (uint32_t i = 0; i < n; ++i)
    ASSERT_EQ(hc[i + 1], (2.0f * i + 4.0f)) << "element " << i;

  ASSERT_SUCCESS(memory_free_sync(context, a));
  ASSERT_SUCCESS(memory_free_sync(context, b));
  ASSERT_SUCCESS(memory_free_sync(context, c));
  ASSERT_SUCCESS(function_unload(context, function));
  ASSERT_SUCCESS(bundle_unload(context, bundle));
  ASSERT_SUCCESS(queue_destroy(context, queue));
  ASSERT_SUCCESS(context_destroy(context));
}
