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
// Contract tests for the HAL entry points this template exports: the eight it
// implements, and the stubs that only check their arguments. Most cases pin a
// rule stated in `SDK/include/HAL/M_driver_*.h`; a few pin this template's own
// choices instead and say so. A backend that starts from this template
// inherits the cases along with the sources.
//
//===----------------------------------------------------------------------===//

#include "Fixture.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

/// The fixed device list this template enumerates, from `Driver.cpp`.
///
/// A real backend deletes this: its count is a property of the machine, not of
/// the code. What replaces it is not a looser assertion but a different one --
/// see `DeviceCountIsConsistentWithEveryOtherAnswer` below, which holds for any
/// count including zero.
constexpr int64_t kExpectedDeviceCount = 1;

/// The offset of the null terminator in `buffer`, or `limit` when none of the
/// first `limit` bytes is one. Unlike `strlen` this cannot run off the end of
/// a buffer the plugin failed to terminate.
size_t terminatorOffset(const char *buffer, size_t limit) {
  for (size_t i = 0; i < limit; i++)
    if (buffer[i] == '\0')
      return i;
  return limit;
}

// The legacy loader's private entry points are gone. Exporting them again
// would make the legacy loader accept a plugin it cannot drive.
TEST_F(TemplateDriverPluginTest, SharedObjectExportsNoLegacyLoaderSymbols) {
  for (const char *name :
       {"M_driver_device_get_native", "M_driver_device_arch_name_primary",
        "M_driver_create_compilation_device",
        "M_driver_destroy_compilation_device"})
    EXPECT_EQ(dlsym(soHandle, name), nullptr) << name;
}

// The template stubs the queue-ordered allocator and the occupancy query, and
// has no TMA engine, peer access, completion flags or trace capture. A backend
// that deletes the stubs of a group flips its pin here; the stub cases for
// that group then skip.
TEST_F(TemplateDriverPluginTest, OptionalGroups) {
  EXPECT_TRUE(memory_async_group.present());
  EXPECT_TRUE(occupancy_group.present());
  EXPECT_FALSE(tensor_map_group.present());
  EXPECT_FALSE(peer_access_group.present());
  EXPECT_FALSE(completion_flag_group.present());
  EXPECT_FALSE(completion_flag_reset_group.present());
  EXPECT_FALSE(completion_flag_address_group.present());
  EXPECT_FALSE(trace_capture_group.present());
  EXPECT_TRUE(current_context_group.present());
  EXPECT_TRUE(host_func_group.present());
  EXPECT_FALSE(queue_priority_group.present());
}

//===----------------------------------------------------------------------===//
// M_driver_create / M_driver_destroy
//===----------------------------------------------------------------------===//

// "On exit, the plugin MUST overwrite it with the version it implements."
TEST_F(TemplateDriverPluginTest, CreateOverwritesVersionWithItsOwn) {
  M_driver_version version = {M_DRIVER_INTERFACE_VERSION_MAJOR, 0xBADu, 0xBADu};

  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_NE(other, nullptr);
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
  EXPECT_SUCCESS(destroy(other));
}

TEST_F(TemplateDriverPluginTest, CreateRejectsNullVersion) {
  M_driver_driver_t other = nullptr;
  EXPECT_EQ(create(nullptr, &other), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(other, nullptr);
}

TEST_F(TemplateDriverPluginTest, CreateRejectsNullDriverOut) {
  M_driver_version version = interfaceVersion();
  EXPECT_EQ(create(&version, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

// "MAJOR version: When same, indicates compatibility. When different,
// indicates incompatibility."
TEST_F(TemplateDriverPluginTest, CreateRejectsMismatchedMajorVersion) {
  M_driver_version version = interfaceVersion();
  version.major = M_DRIVER_INTERFACE_VERSION_MAJOR + 1;

  M_driver_driver_t other = nullptr;
  EXPECT_EQ(create(&version, &other), M_DRIVER_STATUS_INCOMPATIBLE_VERSION);
  EXPECT_EQ(other, nullptr);

  // The overwrite is unconditional, so the caller can see which version it
  // failed to match.
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
}

// "In the case where the Modular's major version is the same as the plugin's
// and Modular's minor version is greater than the plugin's, the call must
// succeed and the plugin must return M_DRIVER_STATUS_SUCCESS."
TEST_F(TemplateDriverPluginTest,
       CreateSucceedsWhenCallerMinorVersionIsGreater) {
  M_driver_version version = interfaceVersion();
  version.minor = M_DRIVER_INTERFACE_VERSION_MINOR + 1;

  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_SUCCESS(destroy(other));
}

// The mirror case: "When the plugin's minor version is greater than the
// Modular stack's minor version, it is safe to proceed, since the plugin is
// backward compatible."
TEST_F(TemplateDriverPluginTest, CreateSucceedsWhenCallerMinorVersionIsLesser) {
  if (M_DRIVER_INTERFACE_VERSION_MINOR == 0u)
    GTEST_SKIP() << "no lesser minor version exists to test with";

  M_driver_version version = interfaceVersion();
  version.minor = M_DRIVER_INTERFACE_VERSION_MINOR - 1;

  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_SUCCESS(destroy(other));
}

TEST_F(TemplateDriverPluginTest, DestroyRejectsNullDriver) {
  EXPECT_EQ(destroy(nullptr), M_DRIVER_STATUS_BAD_DRIVER);
}

TEST_F(TemplateDriverPluginTest, DestroySucceedsForACreatedDriver) {
  M_driver_version version = interfaceVersion();
  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_SUCCESS(destroy(other));
}

//===----------------------------------------------------------------------===//
// M_driver_property
//===----------------------------------------------------------------------===//

TEST_F(TemplateDriverPluginTest, ApiPropertyReportsTheDriverApiName) {
  const char *api = nullptr;
  ASSERT_SUCCESS(property(driver, M_DRIVER_PROPERTY_API, &api));
  ASSERT_NE(api, nullptr);
  // By convention the `name@` prefix the HAL matches, and `GPUInfo.api` in
  // `max/mojo/max/_plugin/template_accel/targets.mojo`.
  EXPECT_STREQ(api, "template");
}

// "Plugins must also return their version via the M_driver_property() query
// with the "version" property name."
TEST_F(TemplateDriverPluginTest, VersionPropertyReportsTheImplementedVersion) {
  M_driver_version version = {0xBADu, 0xBADu, 0xBADu};
  ASSERT_SUCCESS(property(driver, M_DRIVER_PROPERTY_VERSION, &version));
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
}

TEST_F(TemplateDriverPluginTest, PropertyRejectsAnUnknownName) {
  int64_t value = 0;
  EXPECT_EQ(property(driver, "no_such_driver_property", &value),
            M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
}

TEST_F(TemplateDriverPluginTest, PropertyRejectsNullArguments) {
  const char *api = nullptr;
  EXPECT_EQ(property(driver, nullptr, &api), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(property(driver, M_DRIVER_PROPERTY_API, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
}

//===----------------------------------------------------------------------===//
// M_driver_status_message
//===----------------------------------------------------------------------===//

TEST_F(TemplateDriverPluginTest, StatusMessageDescribesAStandardStatusCode) {
  char message[64] = {};
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message,
                                sizeof(message)));
  EXPECT_STREQ(message, "Bad device");
}

// Every stub returns this, and "every status code must generate a
// human-readable message".
TEST_F(TemplateDriverPluginTest, StatusMessageDescribesUnimplemented) {
  char message[64] = {};
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_UNIMPLEMENTED, message,
                                sizeof(message)));
  EXPECT_STREQ(message, "Unimplemented");
}

TEST_F(TemplateDriverPluginTest, StatusMessageDescribesEveryStandardCode) {
  for (M_driver_status_t code = 0; code > -M_DRIVER_NUM_STANDARD_STATUS_CODES;
       code--) {
    char message[64] = {};
    EXPECT_SUCCESS(status_message(driver, code, message, sizeof(message)));
    EXPECT_NE(message[0], '\0') << "status " << code;
  }
}

// Standard messages are persistent, not ephemeral: the header allows a custom
// code to expire after one lookup, and these must not.
TEST_F(TemplateDriverPluginTest, UnimplementedMessageSurvivesRepeatedLookups) {
  char first[64] = {};
  char second[64] = {};
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_UNIMPLEMENTED, first,
                                sizeof(first)));
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_UNIMPLEMENTED, second,
                                sizeof(second)));
  EXPECT_STREQ(first, second);
}

// "must use integers ... strictly greater than 0 for warnings and
// information" -- this plugin defines none, so no positive code is known.
TEST_F(TemplateDriverPluginTest, StatusMessageRejectsAPositiveStatus) {
  char message[64] = {};
  EXPECT_EQ(status_message(driver, 1, message, sizeof(message)),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
}

// "M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE if `status` does not match any of the
// above common status codes or other persistent ones that the implementation
// maintains."
TEST_F(TemplateDriverPluginTest, StatusMessageRejectsAStatusInNoKnownRange) {
  char message[64] = {};
  // One past the last standard code.
  EXPECT_EQ(status_message(driver, -M_DRIVER_NUM_STANDARD_STATUS_CODES, message,
                           sizeof(message)),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
  // The custom range, where this plugin defines nothing.
  EXPECT_EQ(status_message(driver, M_DRIVER_STATUS_CUSTOM_CODES_BASE, message,
                           sizeof(message)),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
}

// "M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE if `message_buffer_size` is less than
// or equal to 0."
TEST_F(TemplateDriverPluginTest, StatusMessageRejectsANonPositiveBufferSize) {
  char message[64] = {};
  EXPECT_EQ(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message, 0),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
  EXPECT_EQ(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message, -1),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
}

// The header pins no particular code for a null buffer, only that the call
// cannot claim success, so this asserts no more than that.
TEST_F(TemplateDriverPluginTest, StatusMessageRejectsANullBuffer) {
  EXPECT_NE(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, nullptr, 64),
            M_DRIVER_STATUS_SUCCESS);
}

// "If the status message is longer than the buffer, the message must be
// truncated to fit into the buffer. In any case, the last character must be
// the null terminator."
TEST_F(TemplateDriverPluginTest, StatusMessageTruncatesToFitTheBuffer) {
  // "Bad device" needs 11 bytes; give it 4 and guard the bytes beyond.
  char message[16];
  std::memset(message, 'x', sizeof(message));
  ASSERT_SUCCESS(
      status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message, 4));
  EXPECT_STREQ(message, "Bad");
  EXPECT_EQ(message[3], '\0');
  EXPECT_EQ(message[4], 'x') << "wrote past the end of the buffer";
}

TEST_F(TemplateDriverPluginTest, StatusMessageTerminatesASingleByteBuffer) {
  char message[16];
  std::memset(message, 'x', sizeof(message));
  ASSERT_SUCCESS(
      status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message, 1));
  EXPECT_EQ(message[0], '\0');
  EXPECT_EQ(message[1], 'x') << "wrote past the end of the buffer";
}

//===----------------------------------------------------------------------===//
// M_driver_device_count / M_driver_device_get
//===----------------------------------------------------------------------===//

// "The number of devices supported by the driver. Must be greater than or
// equal to 0."
TEST_F(TemplateDriverPluginTest, DeviceCountReportsTheEnumeratedDevices) {
  int64_t count = -1;
  ASSERT_SUCCESS(device_count(driver, &count));
  EXPECT_GE(count, 0);
  // Exact only because the device is synthetic. A backend with hardware behind
  // it cannot assert this and should not try.
  EXPECT_EQ(count, kExpectedDeviceCount);
}

// The assertion a real backend keeps when it deletes the one above.
//
// Zero devices is a legal answer -- the HAL says the count "must be greater
// than or equal to 0" -- but it has to be the *same* answer everywhere. A
// plugin that claims a device it cannot then produce is broken in a way no
// count check would catch. This pins the answers against each other, in both
// cases, and needs no hardware to run.
TEST_F(TemplateDriverPluginTest, DeviceCountIsConsistentWithEveryOtherAnswer) {
  int64_t count = -1;
  ASSERT_SUCCESS(device_count(driver, &count));
  ASSERT_GE(count, 0);

  M_driver_device_t device = nullptr;

  if (count == 0) {
    EXPECT_EQ(device_get(driver, 0, &device), M_DRIVER_STATUS_BAD_DEVICE);
  } else {
    for (int64_t id = 0; id < count; id++) {
      device = nullptr;
      SCOPED_TRACE(testing::Message() << "device id " << id);
      EXPECT_SUCCESS(device_get(driver, id, &device));
      EXPECT_NE(device, nullptr);
    }
  }

  // True either way: one past the last valid id is always out of range.
  device = nullptr;
  EXPECT_EQ(device_get(driver, count, &device), M_DRIVER_STATUS_BAD_DEVICE);
}

// "In case of error, the pointed-to value must remain unchanged."
TEST_F(TemplateDriverPluginTest, DeviceCountRejectsNullDriverAndLeavesCount) {
  int64_t count = 1234;
  EXPECT_EQ(device_count(nullptr, &count), M_DRIVER_STATUS_BAD_DRIVER);
  EXPECT_EQ(count, 1234);
}

TEST_F(TemplateDriverPluginTest, DeviceCountRejectsNullCount) {
  EXPECT_EQ(device_count(driver, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

// "Must be in the range [0, `count`-1] where `count` is the value previously
// returned by M_driver_device_count()."
TEST_F(TemplateDriverPluginTest, DeviceGetReturnsEveryDeviceInRange) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  for (int64_t id = 0; id < count; id++) {
    M_driver_device_t device = nullptr;
    ASSERT_SUCCESS(device_get(driver, id, &device));
    EXPECT_NE(device, nullptr) << "device id " << id;
  }
}

// "M_DRIVER_STATUS_BAD_DEVICE if device_id is out of range."
TEST_F(TemplateDriverPluginTest, DeviceGetRejectsAnOutOfRangeDeviceId) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));

  M_driver_device_t device = nullptr;
  EXPECT_EQ(device_get(driver, count, &device), M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(device_get(driver, -1, &device), M_DRIVER_STATUS_BAD_DEVICE);
}

TEST_F(TemplateDriverPluginTest, DeviceGetRejectsNullDriver) {
  M_driver_device_t device = nullptr;
  EXPECT_EQ(device_get(nullptr, 0, &device), M_DRIVER_STATUS_BAD_DRIVER);
}

TEST_F(TemplateDriverPluginTest, DeviceGetRejectsNullDeviceOut) {
  EXPECT_EQ(device_get(driver, 0, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

//===----------------------------------------------------------------------===//
// M_driver_device_property / M_driver_device_attribute
//===----------------------------------------------------------------------===//

// Everything below queries a device, so it can only run where one exists.
//
// This template always enumerates one, so the skip below never fires here. It
// is present because this fixture is what a real backend copies, and a real
// backend reports zero devices on any machine without its hardware -- which is
// most developer machines. Inheriting the unguarded version means every device
// test hard-fails there, on a plugin that is behaving correctly.
//
// Skipping is safe rather than lax: a zero count has already been
// cross-checked by `DeviceCountIsConsistentWithEveryOtherAnswer`, which runs
// unconditionally.
struct TemplateDriverDeviceTest : TemplateDriverPluginTest {
  void SetUp() override {
    TemplateDriverPluginTest::SetUp();
    if (HasFatalFailure())
      return;

    int64_t count = 0;
    ASSERT_SUCCESS(device_count(driver, &count));
    if (count == 0)
      GTEST_SKIP() << "this plugin enumerated no devices";

    ASSERT_SUCCESS(device_get(driver, 0, &device));
    ASSERT_NE(device, nullptr);
  }

  M_driver_device_t device = nullptr;
};

// ""name": null-terminated device name string. The value parameter is a
// `char *` buffer; the plugin writes up to 256 bytes including the
// terminator."
TEST_F(TemplateDriverDeviceTest, NamePropertyWritesATerminatedNameInBounds) {
  char name[M_DRIVER_DEVICE_PROPERTY_MAX_LEN + 1];
  std::memset(name, 'x', sizeof(name));
  ASSERT_SUCCESS(device_property(device, M_DRIVER_DEVICE_PROPERTY_NAME, name));
  EXPECT_EQ(name[M_DRIVER_DEVICE_PROPERTY_MAX_LEN], 'x')
      << "wrote past the documented 256-byte bound";
  EXPECT_LT(terminatorOffset(name, M_DRIVER_DEVICE_PROPERTY_MAX_LEN),
            static_cast<size_t>(M_DRIVER_DEVICE_PROPERTY_MAX_LEN))
      << "no terminator inside the documented bound";
  EXPECT_STREQ(name, "template-accel-0");
}

TEST_F(TemplateDriverDeviceTest, ArchPropertyWritesATerminatedArchInBounds) {
  char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN + 1];
  std::memset(arch, 'x', sizeof(arch));
  ASSERT_SUCCESS(device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, arch));
  EXPECT_EQ(arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN], 'x')
      << "wrote past the documented 256-byte bound";
  EXPECT_LT(terminatorOffset(arch, M_DRIVER_DEVICE_PROPERTY_MAX_LEN),
            static_cast<size_t>(M_DRIVER_DEVICE_PROPERTY_MAX_LEN))
      << "no terminator inside the documented bound";
  EXPECT_STREQ(arch, "templateisa");
}

// "M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME if the property name is not valid."
TEST_F(TemplateDriverDeviceTest, DevicePropertyRejectsAnUnknownName) {
  char value[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  EXPECT_EQ(device_property(device, "no_such_device_property", value),
            M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
}

// "M_DRIVER_STATUS_BAD_DEVICE if the device is not valid."
TEST_F(TemplateDriverDeviceTest, DevicePropertyRejectsNullDevice) {
  char value[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  EXPECT_EQ(device_property(nullptr, M_DRIVER_DEVICE_PROPERTY_NAME, value),
            M_DRIVER_STATUS_BAD_DEVICE);
}

TEST_F(TemplateDriverDeviceTest, DevicePropertyRejectsNullArguments) {
  char value[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  EXPECT_EQ(device_property(device, nullptr, value),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(device_property(device, M_DRIVER_DEVICE_PROPERTY_NAME, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
}

// Attribute ids come from a backend-defined enumeration, and a template with
// no hardware behind it maps none of them. The status still has to describe
// itself: "Every status code must generate a human-readable message when
// supplied to M_driver_status_message()."
// An unmapped id is out of range, not "supported, value zero" -- zero would be
// a claim.
TEST_F(TemplateDriverDeviceTest, DeviceAttributeReportsUnmappedIdsOutOfRange) {
  for (int32_t attribute : {0, 1, 16, 42, 95}) {
    int32_t value = 0;
    EXPECT_EQ(device_attribute(device, attribute, &value),
              M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE)
        << "attribute " << attribute;
  }
}

// Ids far outside any enumeration a backend is likely to define. Out of range
// is the answer whether or not a backend maps some attributes.
TEST_F(TemplateDriverDeviceTest, DeviceAttributeUnknownIdIsOutOfRange) {
  for (int32_t attribute : {-1, 100000, INT32_MAX}) {
    int32_t value = -1;
    EXPECT_EQ(device_attribute(device, attribute, &value),
              M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE)
        << "attribute " << attribute;
  }
}

TEST_F(TemplateDriverDeviceTest, DeviceAttributeRejectsNullDevice) {
  int32_t value = 0;
  EXPECT_EQ(device_attribute(nullptr, 0, &value), M_DRIVER_STATUS_BAD_DEVICE);
}

TEST_F(TemplateDriverDeviceTest, DeviceAttributeRejectsNullValue) {
  EXPECT_EQ(device_attribute(device, 0, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

//===----------------------------------------------------------------------===//
// The stubbed entry points
//
// Each checks its handles (`BAD_*`) and out-pointers (`INVALID_ARG`), then
// returns `M_DRIVER_STATUS_UNIMPLEMENTED`. When a backend implements one, the
// matching line below moves from `UNIMPLEMENTED` to a real test.
//===----------------------------------------------------------------------===//

/// A non-null handle of any HAL type. The stubs only compare handles with
/// null, so it never needs to point at a real object.
template <typename Handle>
Handle fakeHandle() {
  static char storage;
  return reinterpret_cast<Handle>(&storage);
}

/// The highest event flag bit; no flag defines it.
constexpr M_driver_event_flags_t kUnknownEventFlag = 1u << 31;

#define EXPECT_STATUS(EXPECTED, CALL) EXPECT_EQ((CALL), (EXPECTED)) << #CALL

struct TemplateDriverStubTest : TemplateDriverPluginTest {
  M_driver_device_t dev = fakeHandle<M_driver_device_t>();
  M_driver_context_t ctx = fakeHandle<M_driver_context_t>();
  M_driver_memory_t mem = fakeHandle<M_driver_memory_t>();
  M_driver_queue_t queue = fakeHandle<M_driver_queue_t>();
  M_driver_event_t event = fakeHandle<M_driver_event_t>();
  M_driver_function_t func = fakeHandle<M_driver_function_t>();
  M_driver_runtime_bundle_t bundle = fakeHandle<M_driver_runtime_bundle_t>();

  M_driver_memory_view view{mem, 0, 64};
  M_driver_memory_view nullMemoryView{nullptr, 0, 64};
  char host[64] = {};

  M_driver_context_t ctxOut = nullptr;
  M_driver_memory_t memOut = nullptr;
  M_driver_queue_t queueOut = nullptr;
  M_driver_event_t eventOut = nullptr;
  M_driver_function_t funcOut = nullptr;
  M_driver_runtime_bundle_t bundleOut = nullptr;
  M_driver_native_handle_t nativeOut = 0;
  uint64_t u64Out = 0;
  uint64_t u64Out2 = 0;
  int32_t i32Out = 0;
  bool boolOut = false;

  M_driver_static_bundle staticBundle{};
  M_driver_queue_execute_config_t config{};
  M_driver_event_t events[1] = {event};
};

void noopHostFunc(void *) {}

TEST_F(TemplateDriverStubTest, EveryStubIsUnimplementedForValidArguments) {
  constexpr M_driver_status_t U = M_DRIVER_STATUS_UNIMPLEMENTED;

  EXPECT_STATUS(U, context_create(dev, &ctxOut));
  EXPECT_STATUS(U, context_destroy(ctx));
  EXPECT_STATUS(U, context_set_current(ctx));
  EXPECT_STATUS(U, context_get_current_driver_context(ctx, &nativeOut));
  EXPECT_STATUS(U, context_set_current_driver_context(ctx, 0));
  EXPECT_STATUS(U, context_memory_info(ctx, &u64Out, &u64Out2));
  EXPECT_STATUS(U, copy_to_device_sync(ctx, &view, host));
  EXPECT_STATUS(U, copy_from_device_sync(ctx, host, &view));
  EXPECT_STATUS(U, copy_intra_device_sync(ctx, &view, &view));
  EXPECT_STATUS(U, copy_inter_device_sync(ctx, &view, &view, ctx));
  EXPECT_STATUS(U, set_memory_sync(ctx, &view, 0));
  EXPECT_STATUS(U, fill_sync(ctx, &view, 0, 4));

  EXPECT_STATUS(U, memory_alloc_pinned(ctx, 64, &memOut));
  EXPECT_STATUS(U, memory_alloc_sync(ctx, 64, &memOut));
  EXPECT_STATUS(U, memory_free_pinned(ctx, mem));
  EXPECT_STATUS(U, memory_free_sync(ctx, mem));
  EXPECT_STATUS(U, memory_wrap(ctx, 0x1000, 64, false, &memOut));
  EXPECT_STATUS(U, memory_unwrap(ctx, mem, &u64Out));
  EXPECT_STATUS(
      U, memory_property(mem, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &u64Out));

  EXPECT_STATUS(U, queue_create(ctx, &queueOut));
  EXPECT_STATUS(U, queue_destroy(ctx, queue));
  EXPECT_STATUS(U, queue_copy_to_device(queue, &view, host));
  EXPECT_STATUS(U, queue_copy_from_device(queue, host, &view));
  EXPECT_STATUS(U, queue_copy_intra_device(queue, &view, &view));
  EXPECT_STATUS(U, queue_copy_inter_device(queue, &view, &view, ctx));
  EXPECT_STATUS(U, queue_set_memory(queue, &view, 0));
  EXPECT_STATUS(U, queue_fill(queue, &view, 0, 8));
  EXPECT_STATUS(U, queue_execute(queue, func, &config, nullptr, nullptr, 0));
  M_driver_queue_execute_config_t npuConfig{};
  npuConfig.mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU;
  EXPECT_STATUS(U, queue_execute(queue, func, &npuConfig, nullptr, nullptr, 0));
  EXPECT_STATUS(U, queue_record_event(queue, event));
  EXPECT_STATUS(U, queue_wait_for_events(queue, events, 1));
  EXPECT_STATUS(U, queue_synchronize(queue));
  EXPECT_STATUS(U, queue_is_stream(queue, &boolOut));
  EXPECT_STATUS(U, queue_launch_host_func(queue, noopHostFunc, nullptr));

  EXPECT_STATUS(U, event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &eventOut));
  EXPECT_STATUS(U,
                event_create(ctx, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &eventOut));
  EXPECT_STATUS(U, event_destroy(ctx, event));
  EXPECT_STATUS(U, event_synchronize(ctx, event));
  EXPECT_STATUS(U, is_event_ready(ctx, event, &boolOut));

  EXPECT_STATUS(U, bundle_load(ctx, &staticBundle, nullptr, &bundleOut));
  EXPECT_STATUS(U, bundle_unload(ctx, bundle));

  EXPECT_STATUS(U, function_load(ctx, bundle, "kernel", 6, &funcOut));
  EXPECT_STATUS(U, function_unload(ctx, func));
  EXPECT_STATUS(U, function_property(ctx, func,
                                     M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE,
                                     &u64Out));
  EXPECT_STATUS(U, function_set_attribute(ctx, func, 0, 0));
}

// The template has no native queue object, so it reports none rather than a
// stub. The shared conformance case accepts that.
TEST_F(TemplateDriverStubTest, QueuePropertyReportsNoNativeHandle) {
  EXPECT_STATUS(
      M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME,
      queue_property(queue, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE, &u64Out));
}

// A handle check fires before an out-pointer check, so a call with both null
// reports the handle.
TEST_F(TemplateDriverStubTest, StubsRejectNullHandles) {
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_DEVICE, context_create(nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, context_destroy(nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                context_memory_info(nullptr, nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                copy_inter_device_sync(ctx, &view, &view, nullptr));

  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                memory_alloc_sync(nullptr, 64, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, memory_free_sync(nullptr, mem));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_MEMORY,
                memory_unwrap(ctx, nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_MEMORY,
                memory_property(nullptr, nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_MEMORY,
                copy_to_device_sync(ctx, &nullMemoryView, host));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_MEMORY,
                copy_to_device_sync(ctx, nullptr, host));

  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE, queue_destroy(ctx, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE, queue_synchronize(nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_FUNCTION,
                queue_execute(queue, nullptr, &config, nullptr, nullptr, 0));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT, queue_record_event(queue, nullptr));
  M_driver_event_t nullEvents[1] = {nullptr};
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT,
                queue_wait_for_events(queue, nullEvents, 1));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT,
                queue_wait_for_events(queue, nullptr, 1));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT,
                queue_wait_for_events(queue, nullptr, 0));

  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                event_create(nullptr, M_DRIVER_EVENT_FLAG_NONE, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                event_create(nullptr, kUnknownEventFlag, &eventOut));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT,
                is_event_ready(ctx, nullptr, nullptr));

  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE,
                bundle_load(ctx, nullptr, nullptr, &bundleOut));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE,
                bundle_load(ctx, nullptr, nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE, bundle_unload(ctx, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE,
                function_load(ctx, nullptr, "kernel", 6, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_FUNCTION,
                function_property(ctx, nullptr, nullptr, nullptr));
}

TEST_F(TemplateDriverStubTest, StubsRejectNullOutPointersAndBadArguments) {
  constexpr M_driver_status_t I = M_DRIVER_STATUS_INVALID_ARG;

  EXPECT_STATUS(I, context_create(dev, nullptr));
  EXPECT_STATUS(I, context_get_current_driver_context(ctx, nullptr));
  EXPECT_STATUS(I, context_memory_info(ctx, &u64Out, nullptr));
  EXPECT_STATUS(I, copy_from_device_sync(ctx, nullptr, &view));
  EXPECT_STATUS(I, fill_sync(ctx, &view, 0, 3));

  EXPECT_STATUS(I, memory_alloc_pinned(ctx, 64, nullptr));
  EXPECT_STATUS(I, memory_wrap(ctx, 0x1000, 64, false, nullptr));
  EXPECT_STATUS(I, memory_wrap(ctx, /*address=*/0, 64, false, &memOut));
  EXPECT_STATUS(I, memory_unwrap(ctx, mem, nullptr));
  EXPECT_STATUS(I, memory_property(mem, nullptr, &u64Out));

  EXPECT_STATUS(I, queue_create(ctx, nullptr));
  EXPECT_STATUS(I, queue_execute(queue, func, nullptr, nullptr, nullptr, 0));
  EXPECT_STATUS(I, queue_execute(queue, func, &config, nullptr, nullptr, 1));
  EXPECT_STATUS(I, queue_is_stream(queue, nullptr));
  EXPECT_STATUS(I, queue_launch_host_func(queue, nullptr, nullptr));
  // 64 bytes is not a multiple of 3, and 3 is not a legal value size anyway.
  EXPECT_STATUS(I, queue_fill(queue, &view, 0, 3));

  EXPECT_STATUS(I, event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, nullptr));
  EXPECT_STATUS(I, event_create(ctx, kUnknownEventFlag, &eventOut));
  EXPECT_STATUS(
      I, event_create(ctx, M_DRIVER_EVENT_FLAG_CPU_VISIBLE | kUnknownEventFlag,
                      &eventOut));
  // An out-of-range enum is UB to form in C++, so write its raw bits.
  M_driver_queue_execute_config_t badModeConfig{};
  int badMode = 7;
  std::memcpy(&badModeConfig.mode, &badMode, sizeof(badMode));
  EXPECT_STATUS(
      I, queue_execute(queue, func, &badModeConfig, nullptr, nullptr, 0));
  EXPECT_STATUS(I, is_event_ready(ctx, event, nullptr));

  EXPECT_STATUS(I, bundle_load(ctx, &staticBundle, nullptr, nullptr));

  EXPECT_STATUS(I, function_load(ctx, bundle, nullptr, 0, &funcOut));
}

// The optional groups are absent once a backend deletes their stubs, and
// calling an unresolved symbol would crash the suite.
TEST_F(TemplateDriverStubTest, MemoryAsyncStubs) {
  if (!memory_async_group.present())
    GTEST_SKIP() << "plugin does not export the 'memory_async' group";

  EXPECT_STATUS(M_DRIVER_STATUS_UNIMPLEMENTED,
                memory_alloc_async(queue, 64, &memOut));
  EXPECT_STATUS(M_DRIVER_STATUS_UNIMPLEMENTED, memory_free_async(queue, mem));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE,
                memory_alloc_async(nullptr, 64, nullptr));
}

TEST_F(TemplateDriverStubTest, OccupancyStub) {
  if (!occupancy_group.present())
    GTEST_SKIP() << "plugin does not export the 'occupancy' group";

  EXPECT_STATUS(
      M_DRIVER_STATUS_UNIMPLEMENTED,
      function_occupancy_max_active_blocks(ctx, func, 128, 0, &i32Out));
  EXPECT_STATUS(
      M_DRIVER_STATUS_INVALID_ARG,
      function_occupancy_max_active_blocks(ctx, func, 128, 0, nullptr));
}

} // namespace
