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
// The argument checks from `M_driver_common.h`: each case passes one null (or
// otherwise invalid) argument, with every other argument valid, and expects
// the status the contract names. Cases are named so that a plugin's test
// target can filter out the ones it does not pass yet.
//
//===----------------------------------------------------------------------===//

#include "Fixture.h"

#include <array>
#include <cstdint>
#include <functional>
#include <ostream>
#include <string>

namespace {

struct DriverPluginArgumentTest;

struct ArgumentCase {
  const char *name;
  M_driver_status_t expected;
  std::function<M_driver_status_t(DriverPluginArgumentTest &)> call;
  // The optional symbol group `call` uses; the case skips when the plugin
  // does not export it.
  HALSymbolGroup DriverPluginTest::*group = nullptr;

  friend std::ostream &operator<<(std::ostream &os, const ArgumentCase &c) {
    return os << c.name;
  }
};

struct DriverPluginArgumentTest : DriverPluginQueueTest,
                                  ::testing::WithParamInterface<ArgumentCase> {
  void SetUp() override {
    DriverPluginQueueTest::SetUp();
    if (this->HasFatalFailure() || this->IsSkipped())
      return;
    if (contexts.empty())
      GTEST_SKIP() << "No devices";
    device = devices[0];
    context = contexts[0];
    queue = queues[0];
    ASSERT_SUCCESS(memory_alloc_sync(context, kSize, &memory));
    ASSERT_SUCCESS(event_create(context, M_DRIVER_EVENT_FLAG_NONE, &event));
    view = {memory, /*offset=*/0, kSize};
    nullMemoryView = {nullptr, /*offset=*/0, kSize};
  }

  void TearDown() override {
    if (event != nullptr)
      EXPECT_SUCCESS(event_destroy(context, event));
    if (memory != nullptr)
      EXPECT_SUCCESS(memory_free_sync(context, memory));
    DriverPluginQueueTest::TearDown();
  }

  // A multiple of every fill width the contract allows, and of 3.
  static constexpr uint64_t kSize = 48;

  M_driver_device_t device = nullptr;
  M_driver_context_t context = nullptr;
  M_driver_queue_t queue = nullptr;
  M_driver_memory_t memory = nullptr;
  M_driver_event_t event = nullptr;
  M_driver_memory_view view{};
  M_driver_memory_view nullMemoryView{};
  std::array<uint8_t, kSize> host{};
  // Non-null data and type, so that only the argument under test is invalid.
  M_driver_static_bundle staticBundle{{"\0", 1}, "", 0};
  M_driver_queue_execute_config_t executeConfig{};
};

using Fixture = DriverPluginArgumentTest;

constexpr M_driver_status_t kBadDriver = M_DRIVER_STATUS_BAD_DRIVER;
constexpr M_driver_status_t kBadDevice = M_DRIVER_STATUS_BAD_DEVICE;
constexpr M_driver_status_t kBadContext = M_DRIVER_STATUS_BAD_CONTEXT;
constexpr M_driver_status_t kBadMemory = M_DRIVER_STATUS_BAD_MEMORY;
constexpr M_driver_status_t kBadQueue = M_DRIVER_STATUS_BAD_QUEUE;
constexpr M_driver_status_t kBadEvent = M_DRIVER_STATUS_BAD_EVENT;
constexpr M_driver_status_t kBadFunction = M_DRIVER_STATUS_BAD_FUNCTION;
constexpr M_driver_status_t kBadBundle = M_DRIVER_STATUS_BAD_BUNDLE;
constexpr M_driver_status_t kInvalidArg = M_DRIVER_STATUS_INVALID_ARG;

// Destroys the fixture's event through a null context. A plugin that ignores
// the context destroys it, so the case makes a new one for TearDown.
M_driver_status_t eventDestroyNullContext(Fixture &t) {
  M_driver_status_t status = t.event_destroy(nullptr, t.event);
  if (status == M_DRIVER_STATUS_SUCCESS)
    EXPECT_EQ(t.event_create(t.context, M_DRIVER_EVENT_FLAG_NONE, &t.event),
              M_DRIVER_STATUS_SUCCESS);
  return status;
}

// Destroys the fixture's queue through a null context. Some plugins allow one
// queue per context, so the case reuses it; a plugin that ignores the context
// destroys it, and the case makes a new one for TearDown.
M_driver_status_t queueDestroyNullContext(Fixture &t) {
  M_driver_status_t status = t.queue_destroy(nullptr, t.queue);
  if (status == M_DRIVER_STATUS_SUCCESS)
    EXPECT_EQ(t.queue_create(t.context, &t.queues[0]), M_DRIVER_STATUS_SUCCESS);
  return status;
}

void hostFunc(void *) {}

const ArgumentCase kCases[] = {
    // Driver.
    {"destroy_null_driver", kBadDriver, [](Fixture &t) { return t.destroy(nullptr); }},
    {"property_null_name", kInvalidArg,
     [](Fixture &t) {
       const char *api = nullptr;
       return t.property(t.driver, nullptr, &api);
     }},
    {"property_null_value", kInvalidArg,
     [](Fixture &t) { return t.property(t.driver, M_DRIVER_PROPERTY_API, nullptr); }},
    {"device_count_null_driver", kBadDriver,
     [](Fixture &t) {
       int64_t count = 0;
       return t.device_count(nullptr, &count);
     }},
    {"device_count_null_count", kInvalidArg,
     [](Fixture &t) { return t.device_count(t.driver, nullptr); }},
    {"device_get_null_driver", kBadDriver,
     [](Fixture &t) {
       M_driver_device_t device = nullptr;
       return t.device_get(nullptr, 0, &device);
     }},
    {"device_get_null_device", kInvalidArg,
     [](Fixture &t) { return t.device_get(t.driver, 0, nullptr); }},

    // Device.
    {"device_property_null_device", kBadDevice,
     [](Fixture &t) {
       char name[M_DRIVER_DEVICE_PROPERTY_MAX_LEN];
       return t.device_property(nullptr, M_DRIVER_DEVICE_PROPERTY_NAME, name);
     }},
    {"device_property_null_name", kInvalidArg,
     [](Fixture &t) {
       char name[M_DRIVER_DEVICE_PROPERTY_MAX_LEN];
       return t.device_property(t.device, nullptr, name);
     }},
    {"device_property_null_value", kInvalidArg,
     [](Fixture &t) {
       return t.device_property(t.device, M_DRIVER_DEVICE_PROPERTY_NAME,
                                nullptr);
     }},
    {"device_attribute_null_device", kBadDevice,
     [](Fixture &t) {
       int32_t value = 0;
       return t.device_attribute(nullptr, /*MULTIPROCESSOR_COUNT=*/16, &value);
     }},
    {"device_attribute_null_value", kInvalidArg,
     [](Fixture &t) {
       return t.device_attribute(t.device, /*MULTIPROCESSOR_COUNT=*/16,
                                 nullptr);
     }},

    // Context.
    {"context_create_null_device", kBadDevice,
     [](Fixture &t) {
       M_driver_context_t context = nullptr;
       return t.context_create(nullptr, &context);
     }},
    {"context_create_null_context", kInvalidArg,
     [](Fixture &t) { return t.context_create(t.device, nullptr); }},
    {"context_destroy_null_context", kBadContext,
     [](Fixture &t) { return t.context_destroy(nullptr); }},
    {"context_set_current_null_context", kBadContext,
     [](Fixture &t) { return t.context_set_current(nullptr); },
     &DriverPluginTest::current_context_group},
    {"context_get_current_driver_context_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_native_handle_t handle = 0;
       return t.context_get_current_driver_context(nullptr, &handle);
     },
     &DriverPluginTest::current_context_group},
    {"context_get_current_driver_context_null_out", kInvalidArg,
     [](Fixture &t) {
       return t.context_get_current_driver_context(t.context, nullptr);
     },
     &DriverPluginTest::current_context_group},
    {"context_set_current_driver_context_null_context", kBadContext,
     [](Fixture &t) { return t.context_set_current_driver_context(nullptr, 0); },
     &DriverPluginTest::current_context_group},
    {"context_memory_info_null_context", kBadContext,
     [](Fixture &t) {
       uint64_t free = 0, total = 0;
       return t.context_memory_info(nullptr, &free, &total);
     }},
    {"context_memory_info_null_free", kInvalidArg,
     [](Fixture &t) {
       uint64_t total = 0;
       return t.context_memory_info(t.context, nullptr, &total);
     }},
    {"context_memory_info_null_total", kInvalidArg,
     [](Fixture &t) {
       uint64_t free = 0;
       return t.context_memory_info(t.context, &free, nullptr);
     }},

    // Memory.
    {"memory_alloc_pinned_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_memory_t memory = nullptr;
       return t.memory_alloc_pinned(nullptr, Fixture::kSize, &memory);
     }},
    {"memory_alloc_pinned_null_memory", kInvalidArg,
     [](Fixture &t) { return t.memory_alloc_pinned(t.context, Fixture::kSize, nullptr); }},
    {"memory_alloc_sync_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_memory_t memory = nullptr;
       return t.memory_alloc_sync(nullptr, Fixture::kSize, &memory);
     }},
    {"memory_alloc_sync_null_memory", kInvalidArg,
     [](Fixture &t) { return t.memory_alloc_sync(t.context, Fixture::kSize, nullptr); }},
    {"memory_alloc_async_null_queue", kBadQueue,
     [](Fixture &t) {
       M_driver_memory_t memory = nullptr;
       return t.memory_alloc_async(nullptr, Fixture::kSize, &memory);
     },
     &DriverPluginTest::memory_async_group},
    {"memory_alloc_async_null_memory", kInvalidArg,
     [](Fixture &t) { return t.memory_alloc_async(t.queue, Fixture::kSize, nullptr); },
     &DriverPluginTest::memory_async_group},
    {"memory_free_pinned_null_context", kBadContext,
     [](Fixture &t) { return t.memory_free_pinned(nullptr, nullptr); }},
    {"memory_free_sync_null_context", kBadContext,
     [](Fixture &t) { return t.memory_free_sync(nullptr, nullptr); }},
    {"memory_free_async_null_queue", kBadQueue,
     [](Fixture &t) { return t.memory_free_async(nullptr, nullptr); },
     &DriverPluginTest::memory_async_group},
    {"memory_wrap_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_memory_t memory = nullptr;
       return t.memory_wrap(nullptr, /*address=*/4096, Fixture::kSize,
                            /*owning=*/false, &memory);
     }},
    {"memory_wrap_null_memory", kInvalidArg,
     [](Fixture &t) {
       return t.memory_wrap(t.context, /*address=*/4096, Fixture::kSize,
                            /*owning=*/false, nullptr);
     }},
    {"memory_unwrap_null_context", kBadContext,
     [](Fixture &t) {
       uint64_t address = 0;
       return t.memory_unwrap(nullptr, t.memory, &address);
     }},
    {"memory_unwrap_null_memory", kBadMemory,
     [](Fixture &t) {
       uint64_t address = 0;
       return t.memory_unwrap(t.context, nullptr, &address);
     }},
    {"memory_unwrap_null_address", kInvalidArg,
     [](Fixture &t) { return t.memory_unwrap(t.context, t.memory, nullptr); }},
    {"memory_property_null_memory", kBadMemory,
     [](Fixture &t) {
       uint64_t address = 0;
       return t.memory_property(nullptr, "address", &address);
     }},
    {"memory_property_null_name", kInvalidArg,
     [](Fixture &t) {
       uint64_t address = 0;
       return t.memory_property(t.memory, nullptr, &address);
     }},
    {"memory_property_null_value", kInvalidArg,
     [](Fixture &t) { return t.memory_property(t.memory, "address", nullptr); }},

    // Queue lifetime and state.
    {"queue_create_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_queue_t queue = nullptr;
       return t.queue_create(nullptr, &queue);
     }},
    {"queue_create_null_queue", kInvalidArg,
     [](Fixture &t) { return t.queue_create(t.context, nullptr); }},
    {"queue_create_with_priority_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_queue_t queue = nullptr;
       return t.queue_create_with_priority(nullptr, 0, &queue);
     },
     &DriverPluginTest::queue_priority_group},
    {"queue_create_with_priority_null_queue", kInvalidArg,
     [](Fixture &t) {
       return t.queue_create_with_priority(t.context, 0, nullptr);
     },
     &DriverPluginTest::queue_priority_group},
    {"context_queue_priority_range_null_context", kBadContext,
     [](Fixture &t) {
       int32_t least = 0, greatest = 0;
       return t.context_queue_priority_range(nullptr, &least, &greatest);
     },
     &DriverPluginTest::queue_priority_group},
    {"context_queue_priority_range_null_least", kInvalidArg,
     [](Fixture &t) {
       int32_t greatest = 0;
       return t.context_queue_priority_range(t.context, nullptr, &greatest);
     },
     &DriverPluginTest::queue_priority_group},
    {"context_queue_priority_range_null_greatest", kInvalidArg,
     [](Fixture &t) {
       int32_t least = 0;
       return t.context_queue_priority_range(t.context, &least, nullptr);
     },
     &DriverPluginTest::queue_priority_group},
    {"queue_destroy_null_context", kBadContext, queueDestroyNullContext},
    {"queue_destroy_null_queue", kBadQueue,
     [](Fixture &t) { return t.queue_destroy(t.context, nullptr); }},
    {"queue_synchronize_null_queue", kBadQueue,
     [](Fixture &t) { return t.queue_synchronize(nullptr); }},
    {"queue_is_stream_null_queue", kBadQueue,
     [](Fixture &t) {
       bool isStream = false;
       return t.queue_is_stream(nullptr, &isStream);
     }},
    {"queue_is_stream_null_out", kInvalidArg,
     [](Fixture &t) { return t.queue_is_stream(t.queue, nullptr); }},
    {"queue_property_null_queue", kBadQueue,
     [](Fixture &t) {
       uint64_t handle = 0;
       return t.queue_property(nullptr, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE,
                               &handle);
     }},
    {"queue_property_null_name", kInvalidArg,
     [](Fixture &t) {
       uint64_t handle = 0;
       return t.queue_property(t.queue, nullptr, &handle);
     }},
    {"queue_property_null_value", kInvalidArg,
     [](Fixture &t) {
       return t.queue_property(t.queue, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE,
                               nullptr);
     }},
    {"queue_launch_host_func_null_queue", kBadQueue,
     [](Fixture &t) {
       return t.queue_launch_host_func(nullptr, hostFunc, nullptr);
     },
     &DriverPluginTest::host_func_group},
    {"queue_launch_host_func_null_fn", kInvalidArg,
     [](Fixture &t) { return t.queue_launch_host_func(t.queue, nullptr, nullptr); },
     &DriverPluginTest::host_func_group},
    {"queue_execute_null_function", kBadFunction,
     [](Fixture &t) {
       return t.queue_execute(t.queue, nullptr, &t.executeConfig, nullptr,
                              nullptr, 0);
     }},

    // Queue copies.
    {"queue_copy_to_device_null_queue", kBadQueue,
     [](Fixture &t) {
       return t.queue_copy_to_device(nullptr, &t.view, t.host.data());
     }},
    {"queue_copy_to_device_null_view", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_to_device(t.queue, nullptr, t.host.data());
     }},
    {"queue_copy_to_device_null_view_memory", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_to_device(t.queue, &t.nullMemoryView,
                                     t.host.data());
     }},
    {"queue_copy_to_device_null_src", kInvalidArg,
     [](Fixture &t) { return t.queue_copy_to_device(t.queue, &t.view, nullptr); }},
    {"queue_copy_from_device_null_queue", kBadQueue,
     [](Fixture &t) {
       return t.queue_copy_from_device(nullptr, t.host.data(), &t.view);
     }},
    {"queue_copy_from_device_null_view", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_from_device(t.queue, t.host.data(), nullptr);
     }},
    {"queue_copy_from_device_null_view_memory", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_from_device(t.queue, t.host.data(),
                                       &t.nullMemoryView);
     }},
    {"queue_copy_from_device_null_dst", kInvalidArg,
     [](Fixture &t) {
       return t.queue_copy_from_device(t.queue, nullptr, &t.view);
     }},
    {"queue_copy_intra_device_null_queue", kBadQueue,
     [](Fixture &t) {
       return t.queue_copy_intra_device(nullptr, &t.view, &t.view);
     }},
    {"queue_copy_intra_device_null_dst_view", kBadMemory,
     [](Fixture &t) { return t.queue_copy_intra_device(t.queue, nullptr, &t.view); }},
    {"queue_copy_intra_device_null_dst_view_memory", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_intra_device(t.queue, &t.nullMemoryView, &t.view);
     }},
    {"queue_copy_intra_device_null_src_view", kBadMemory,
     [](Fixture &t) { return t.queue_copy_intra_device(t.queue, &t.view, nullptr); }},
    {"queue_copy_intra_device_null_src_view_memory", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_intra_device(t.queue, &t.view, &t.nullMemoryView);
     }},
    {"queue_copy_inter_device_null_queue", kBadQueue,
     [](Fixture &t) {
       return t.queue_copy_inter_device(nullptr, &t.view, &t.view, t.context);
     }},
    {"queue_copy_inter_device_null_dst_view", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_inter_device(t.queue, nullptr, &t.view, t.context);
     }},
    {"queue_copy_inter_device_null_src_view", kBadMemory,
     [](Fixture &t) {
       return t.queue_copy_inter_device(t.queue, &t.view, nullptr, t.context);
     }},
    {"queue_copy_inter_device_null_src_context", kBadContext,
     [](Fixture &t) {
       return t.queue_copy_inter_device(t.queue, &t.view, &t.view, nullptr);
     }},

    // Queue fills.
    {"queue_set_memory_null_queue", kBadQueue,
     [](Fixture &t) { return t.queue_set_memory(nullptr, &t.view, 0); }},
    {"queue_set_memory_null_view", kBadMemory,
     [](Fixture &t) { return t.queue_set_memory(t.queue, nullptr, 0); }},
    {"queue_set_memory_null_view_memory", kBadMemory,
     [](Fixture &t) { return t.queue_set_memory(t.queue, &t.nullMemoryView, 0); }},
    {"queue_fill_null_queue", kBadQueue,
     [](Fixture &t) { return t.queue_fill(nullptr, &t.view, 0, 4); }},
    {"queue_fill_null_view", kBadMemory,
     [](Fixture &t) { return t.queue_fill(t.queue, nullptr, 0, 4); }},
    {"queue_fill_null_view_memory", kBadMemory,
     [](Fixture &t) { return t.queue_fill(t.queue, &t.nullMemoryView, 0, 4); }},
    {"queue_fill_bad_value_size", kInvalidArg,
     [](Fixture &t) { return t.queue_fill(t.queue, &t.view, 0, 3); }},

    // Synchronous copies and fills.
    {"copy_to_device_sync_null_context", kBadContext,
     [](Fixture &t) {
       return t.copy_to_device_sync(nullptr, &t.view, t.host.data());
     }},
    {"copy_to_device_sync_null_view", kBadMemory,
     [](Fixture &t) {
       return t.copy_to_device_sync(t.context, nullptr, t.host.data());
     }},
    {"copy_to_device_sync_null_src", kInvalidArg,
     [](Fixture &t) { return t.copy_to_device_sync(t.context, &t.view, nullptr); }},
    {"copy_from_device_sync_null_context", kBadContext,
     [](Fixture &t) {
       return t.copy_from_device_sync(nullptr, t.host.data(), &t.view);
     }},
    {"copy_from_device_sync_null_view", kBadMemory,
     [](Fixture &t) {
       return t.copy_from_device_sync(t.context, t.host.data(), nullptr);
     }},
    {"copy_from_device_sync_null_dst", kInvalidArg,
     [](Fixture &t) {
       return t.copy_from_device_sync(t.context, nullptr, &t.view);
     }},
    {"copy_intra_device_sync_null_context", kBadContext,
     [](Fixture &t) {
       return t.copy_intra_device_sync(nullptr, &t.view, &t.view);
     }},
    {"copy_intra_device_sync_null_dst_view", kBadMemory,
     [](Fixture &t) {
       return t.copy_intra_device_sync(t.context, nullptr, &t.view);
     }},
    {"copy_intra_device_sync_null_src_view", kBadMemory,
     [](Fixture &t) {
       return t.copy_intra_device_sync(t.context, &t.view, nullptr);
     }},
    {"copy_inter_device_sync_null_context", kBadContext,
     [](Fixture &t) {
       return t.copy_inter_device_sync(nullptr, &t.view, &t.view, t.context);
     }},
    {"copy_inter_device_sync_null_dst_view", kBadMemory,
     [](Fixture &t) {
       return t.copy_inter_device_sync(t.context, nullptr, &t.view, t.context);
     }},
    {"copy_inter_device_sync_null_src_view", kBadMemory,
     [](Fixture &t) {
       return t.copy_inter_device_sync(t.context, &t.view, nullptr, t.context);
     }},
    {"copy_inter_device_sync_null_src_context", kBadContext,
     [](Fixture &t) {
       return t.copy_inter_device_sync(t.context, &t.view, &t.view, nullptr);
     }},
    {"set_memory_sync_null_context", kBadContext,
     [](Fixture &t) { return t.set_memory_sync(nullptr, &t.view, 0); }},
    {"set_memory_sync_null_view", kBadMemory,
     [](Fixture &t) { return t.set_memory_sync(t.context, nullptr, 0); }},
    {"set_memory_sync_null_view_memory", kBadMemory,
     [](Fixture &t) { return t.set_memory_sync(t.context, &t.nullMemoryView, 0); }},
    {"fill_sync_null_context", kBadContext,
     [](Fixture &t) { return t.fill_sync(nullptr, &t.view, 0, 4); }},
    {"fill_sync_null_view", kBadMemory,
     [](Fixture &t) { return t.fill_sync(t.context, nullptr, 0, 4); }},
    {"fill_sync_null_view_memory", kBadMemory,
     [](Fixture &t) { return t.fill_sync(t.context, &t.nullMemoryView, 0, 4); }},
    {"fill_sync_bad_value_size", kInvalidArg,
     [](Fixture &t) { return t.fill_sync(t.context, &t.view, 0, 3); }},

    // Events.
    {"event_create_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_event_t event = nullptr;
       return t.event_create(nullptr, M_DRIVER_EVENT_FLAG_NONE, &event);
     }},
    {"event_create_null_event", kInvalidArg,
     [](Fixture &t) {
       return t.event_create(t.context, M_DRIVER_EVENT_FLAG_NONE, nullptr);
     }},
    {"event_destroy_null_context", kBadContext, eventDestroyNullContext},
    {"event_destroy_null_event", kBadEvent,
     [](Fixture &t) { return t.event_destroy(t.context, nullptr); }},
    {"event_synchronize_null_context", kBadContext,
     [](Fixture &t) { return t.event_synchronize(nullptr, t.event); }},
    {"event_synchronize_null_event", kBadEvent,
     [](Fixture &t) { return t.event_synchronize(t.context, nullptr); }},
    {"is_event_ready_null_context", kBadContext,
     [](Fixture &t) {
       bool ready = false;
       return t.is_event_ready(nullptr, t.event, &ready);
     }},
    {"is_event_ready_null_event", kBadEvent,
     [](Fixture &t) {
       bool ready = false;
       return t.is_event_ready(t.context, nullptr, &ready);
     }},
    {"is_event_ready_null_out", kInvalidArg,
     [](Fixture &t) { return t.is_event_ready(t.context, t.event, nullptr); }},
    {"queue_record_event_null_queue", kBadQueue,
     [](Fixture &t) { return t.queue_record_event(nullptr, t.event); }},
    {"queue_record_event_null_event", kBadEvent,
     [](Fixture &t) { return t.queue_record_event(t.queue, nullptr); }},
    {"queue_wait_for_events_null_queue", kBadQueue,
     [](Fixture &t) { return t.queue_wait_for_events(nullptr, &t.event, 1); }},
    {"queue_wait_for_events_null_events", kBadEvent,
     [](Fixture &t) { return t.queue_wait_for_events(t.queue, nullptr, 1); }},

    // Bundles and functions.
    {"bundle_load_null_context", kBadContext,
     [](Fixture &t) {
       M_driver_runtime_bundle_t bundle = nullptr;
       return t.bundle_load(nullptr, &t.staticBundle, nullptr, &bundle);
     }},
    {"bundle_load_null_bundle", kBadBundle,
     [](Fixture &t) {
       M_driver_runtime_bundle_t bundle = nullptr;
       return t.bundle_load(t.context, nullptr, nullptr, &bundle);
     }},
    {"bundle_load_null_out", kInvalidArg,
     [](Fixture &t) {
       return t.bundle_load(t.context, &t.staticBundle, nullptr, nullptr);
     }},
    {"bundle_unload_null_bundle", kBadBundle,
     [](Fixture &t) { return t.bundle_unload(t.context, nullptr); }},
    {"function_load_null_bundle", kBadBundle,
     [](Fixture &t) {
       M_driver_function_t function = nullptr;
       return t.function_load(t.context, nullptr, "f", 1, &function);
     }},
    {"function_unload_null_function", kBadFunction,
     [](Fixture &t) { return t.function_unload(t.context, nullptr); }},
    {"function_property_null_function", kBadFunction,
     [](Fixture &t) {
       uint64_t handle = 0;
       return t.function_property(t.context, nullptr,
                                  M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE,
                                  &handle);
     }},
    {"function_set_attribute_null_function", kBadFunction,
     [](Fixture &t) { return t.function_set_attribute(t.context, nullptr, 0, 0); }},
    {"function_occupancy_null_function", kBadFunction,
     [](Fixture &t) {
       int32_t blocks = 0;
       return t.function_occupancy_max_active_blocks(t.context, nullptr, 32, 0,
                                                     &blocks);
     },
     &DriverPluginTest::occupancy_group},
};

TEST_P(DriverPluginArgumentTest, Rejects) {
  const ArgumentCase &c = GetParam();
  if (c.group != nullptr && !(this->*c.group).present())
    GTEST_SKIP() << c.name << ": plugin does not export the '"
                 << (this->*c.group).name << "' group";
  M_driver_status_t status = c.call(*this);
  // An entry point the plugin does not implement may say so before it looks
  // at its arguments.
  if (status == M_DRIVER_STATUS_UNIMPLEMENTED ||
      status == M_DRIVER_STATUS_UNSUPPORTED)
    GTEST_SKIP() << c.name << ": " << getStatusMessage(status);
  EXPECT_EQ(status, c.expected) << c.name << ": " << getStatusMessage(status);
}

INSTANTIATE_TEST_SUITE_P(
    Contract, DriverPluginArgumentTest, ::testing::ValuesIn(kCases),
    [](const ::testing::TestParamInfo<ArgumentCase> &info) {
      return std::string(info.param.name);
    });

} // namespace
