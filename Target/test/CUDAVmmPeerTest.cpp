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

#include "Fixture.h"

#include "llvm/ADT/ScopeExit.h"

#include <vector>

// Peers get access without enable_peer_access.
TEST_F(DriverPluginVmmTest, PeerKernelReadsMappedRange) {
  if (contexts.size() < 2)
    GTEST_SKIP() << "peer access requires at least two devices";
  bool canAccess = false;
  ASSERT_SUCCESS(device_can_access_peer(devices[1], devices[0], &canAccess));
  if (!canAccess)
    GTEST_SKIP() << "device 1 cannot access device 0";

  M_driver_memory_t range = reserve(granularity);
  ASSERT_NE(range, nullptr);
  M_driver_physical_t physical = create();
  ASSERT_NE(physical, nullptr);
  ASSERT_SUCCESS(mapAndGrant(range, 0, physical));
  size_t length = granularity / sizeof(float);
  std::vector<float> a(length), out(length, 0.0f);
  for (size_t i = 0; i < length; ++i)
    a[i] = static_cast<float>(i % 4096);
  M_driver_memory_view viewA{range, 0, granularity};
  ASSERT_SUCCESS(queue_copy_to_device(queues[0], &viewA, a.data()));
  ASSERT_SUCCESS(queue_synchronize(queues[0]));

  M_driver_memory_t b = nullptr, result = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], granularity, &b));
  auto freeB = llvm::scope_exit([&] { memory_free_sync(contexts[1], b); });
  ASSERT_SUCCESS(memory_alloc_sync(contexts[1], granularity, &result));
  auto freeResult =
      llvm::scope_exit([&] { memory_free_sync(contexts[1], result); });
  M_driver_memory_view viewB{b, 0, granularity};
  ASSERT_SUCCESS(queue_set_memory(queues[1], &viewB, 0));

  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t func = nullptr;
  ASSERT_NO_FATAL_FAILURE(loadTestKernel(contexts[1], &bundle, &func));
  auto unload = llvm::scope_exit([&]() {
    function_unload(contexts[1], func);
    bundle_unload(contexts[1], bundle);
  });

  void *outPtr = nullptr, *aPtr = nullptr, *bPtr = nullptr;
  ASSERT_SUCCESS(
      memory_property(result, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &outPtr));
  ASSERT_SUCCESS(
      memory_property(range, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &aPtr));
  ASSERT_SUCCESS(memory_property(b, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &bPtr));
  void *args[] = {&outPtr, &aPtr, &bPtr, &length};
  uint64_t argSizes[] = {sizeof(outPtr), sizeof(aPtr), sizeof(bPtr),
                         sizeof(length)};
  constexpr uint32_t blockDim = 128;
  M_driver_queue_execute_config_t config{};
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
  config.config.gpu = {.grid = {static_cast<uint32_t>(length / blockDim), 1, 1},
                       .block = {blockDim, 1, 1},
                       .shared_mem_bytes = 0,
                       .attributes = nullptr,
                       .num_attributes = 0};
  ASSERT_SUCCESS(queue_execute(queues[1], func, &config, args, argSizes, 4));
  M_driver_memory_view viewResult{result, 0, granularity};
  ASSERT_SUCCESS(queue_copy_from_device(queues[1], out.data(), &viewResult));
  ASSERT_SUCCESS(queue_synchronize(queues[1]));
  EXPECT_EQ(out, a);
}
