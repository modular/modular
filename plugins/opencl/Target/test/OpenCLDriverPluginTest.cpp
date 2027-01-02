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
// Contract tests for the HAL entry points the OpenCL driver exports: the
// driver, device, status, context, queue, event, memory, copy, fill, bundle,
// function and launch entry points it implements, and the stubs that only
// check their arguments. Most cases pin a rule stated in
// `SDK/include/HAL/M_driver_*.h`; a few pin this plugin's own choices instead
// and say so. Device cases skip when no OpenCL runtime or no device this
// plugin can name is present; every other case runs on any host.
//
//===----------------------------------------------------------------------===//

#include "Fixture.h"

#include "plugins/opencl/Target/lib/OpenCLDriver/Context.h"
#include "plugins/opencl/Target/lib/OpenCLDriver/Status.h"

#include <CL/cl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {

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
TEST_F(OpenCLDriverPluginTest, SharedObjectExportsNoLegacyLoaderSymbols) {
  for (const char *name :
       {"M_driver_device_get_native", "M_driver_device_arch_name_primary",
        "M_driver_create_compilation_device",
        "M_driver_destroy_compilation_device"})
    EXPECT_EQ(dlsym(soHandle, name), nullptr) << name;
}

// OpenCL has no peer access between contexts, no completion flags, no
// occupancy query and no TMA engine. USM allocates in queue order.
TEST_F(OpenCLDriverPluginTest, OptionalGroups) {
  EXPECT_TRUE(memory_async_group.present());
  EXPECT_FALSE(occupancy_group.present());
  EXPECT_FALSE(tensor_map_group.present());
  EXPECT_FALSE(peer_access_group.present());
  EXPECT_FALSE(completion_flag_group.present());
  EXPECT_FALSE(completion_flag_reset_group.present());
  EXPECT_FALSE(completion_flag_address_group.present());
  EXPECT_TRUE(current_context_group.present());
  EXPECT_FALSE(host_func_group.present());
  EXPECT_FALSE(queue_priority_group.present());
}

TEST(OpenCLDriverPluginSpecTest, StripsTheNamePrefix) {
  EXPECT_EQ(pluginPathFromSpec("opencl@/a/b.so"), "/a/b.so");
  EXPECT_EQ(pluginPathFromSpec("/a/b.so"), "/a/b.so");
  EXPECT_EQ(pluginPathFromSpec("opencl@ /a/b.so "), "/a/b.so");
}

//===----------------------------------------------------------------------===//
// M_driver_create / M_driver_destroy
//===----------------------------------------------------------------------===//

// "On exit, the plugin MUST overwrite it with the version it implements."
TEST_F(OpenCLDriverPluginTest, CreateOverwritesVersionWithItsOwn) {
  M_driver_version version = {M_DRIVER_INTERFACE_VERSION_MAJOR, 0xBADu, 0xBADu};

  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_NE(other, nullptr);
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
  EXPECT_SUCCESS(destroy(other));
}

TEST_F(OpenCLDriverPluginTest, CreateRejectsNullVersion) {
  M_driver_driver_t other = nullptr;
  EXPECT_EQ(create(nullptr, &other), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(other, nullptr);
}

TEST_F(OpenCLDriverPluginTest, CreateRejectsNullDriverOut) {
  M_driver_version version = interfaceVersion();
  EXPECT_EQ(create(&version, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

// "MAJOR version: When same, indicates compatibility. When different,
// indicates incompatibility."
TEST_F(OpenCLDriverPluginTest, CreateRejectsMismatchedMajorVersion) {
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
TEST_F(OpenCLDriverPluginTest, CreateSucceedsWhenCallerMinorVersionIsGreater) {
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
TEST_F(OpenCLDriverPluginTest, CreateSucceedsWhenCallerMinorVersionIsLesser) {
  if (M_DRIVER_INTERFACE_VERSION_MINOR == 0u)
    GTEST_SKIP() << "no lesser minor version exists to test with";

  M_driver_version version = interfaceVersion();
  version.minor = M_DRIVER_INTERFACE_VERSION_MINOR - 1;

  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_SUCCESS(destroy(other));
}

TEST_F(OpenCLDriverPluginTest, DestroyRejectsNullDriver) {
  EXPECT_EQ(destroy(nullptr), M_DRIVER_STATUS_BAD_DRIVER);
}

TEST_F(OpenCLDriverPluginTest, DestroySucceedsForACreatedDriver) {
  M_driver_version version = interfaceVersion();
  M_driver_driver_t other = nullptr;
  ASSERT_SUCCESS(create(&version, &other));
  EXPECT_SUCCESS(destroy(other));
}

//===----------------------------------------------------------------------===//
// M_driver_property
//===----------------------------------------------------------------------===//

TEST_F(OpenCLDriverPluginTest, ApiPropertyReportsTheDriverApiName) {
  const char *api = nullptr;
  ASSERT_SUCCESS(property(driver, M_DRIVER_PROPERTY_API, &api));
  ASSERT_NE(api, nullptr);
  // By convention the `name@` prefix the HAL matches, and `GPUInfo.api` in
  // `max/mojo/max/_plugin/opencl/targets.mojo`.
  EXPECT_STREQ(api, "opencl");
}

// "Plugins must also return their version via the M_driver_property() query
// with the "version" property name."
TEST_F(OpenCLDriverPluginTest, VersionPropertyReportsTheImplementedVersion) {
  M_driver_version version = {0xBADu, 0xBADu, 0xBADu};
  ASSERT_SUCCESS(property(driver, M_DRIVER_PROPERTY_VERSION, &version));
  EXPECT_EQ(version.major, M_DRIVER_INTERFACE_VERSION_MAJOR);
  EXPECT_EQ(version.minor, M_DRIVER_INTERFACE_VERSION_MINOR);
  EXPECT_EQ(version.patch, M_DRIVER_INTERFACE_VERSION_PATCH);
}

TEST_F(OpenCLDriverPluginTest, PropertyRejectsAnUnknownName) {
  int64_t value = 0;
  EXPECT_EQ(property(driver, "no_such_driver_property", &value),
            M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
}

TEST_F(OpenCLDriverPluginTest, PropertyRejectsNullArguments) {
  const char *api = nullptr;
  EXPECT_EQ(property(driver, nullptr, &api), M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(property(driver, M_DRIVER_PROPERTY_API, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
}

//===----------------------------------------------------------------------===//
// M_driver_status_message
//===----------------------------------------------------------------------===//

TEST_F(OpenCLDriverPluginTest, StatusMessageDescribesAStandardStatusCode) {
  char message[64] = {};
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message,
                                sizeof(message)));
  EXPECT_STREQ(message, "Bad device");
}

// Every stub returns this, and "every status code must generate a
// human-readable message".
TEST_F(OpenCLDriverPluginTest, StatusMessageDescribesUnimplemented) {
  char message[64] = {};
  ASSERT_SUCCESS(status_message(driver, M_DRIVER_STATUS_UNIMPLEMENTED, message,
                                sizeof(message)));
  EXPECT_STREQ(message, "Unimplemented");
}

TEST_F(OpenCLDriverPluginTest, StatusMessageDescribesEveryStandardCode) {
  for (M_driver_status_t code = 0; code > -M_DRIVER_NUM_STANDARD_STATUS_CODES;
       code--) {
    char message[64] = {};
    EXPECT_SUCCESS(status_message(driver, code, message, sizeof(message)));
    EXPECT_NE(message[0], '\0') << "status " << code;
  }
}

// Standard messages are persistent, not ephemeral: the header allows a custom
// code to expire after one lookup, and these must not.
TEST_F(OpenCLDriverPluginTest, UnimplementedMessageSurvivesRepeatedLookups) {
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
TEST_F(OpenCLDriverPluginTest, StatusMessageRejectsAPositiveStatus) {
  char message[64] = {};
  EXPECT_EQ(status_message(driver, 1, message, sizeof(message)),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
}

// "M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE if `status` does not match any of the
// above common status codes or other persistent ones that the implementation
// maintains."
TEST_F(OpenCLDriverPluginTest, StatusMessageRejectsAStatusInNoKnownRange) {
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
TEST_F(OpenCLDriverPluginTest, StatusMessageRejectsANonPositiveBufferSize) {
  char message[64] = {};
  EXPECT_EQ(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message, 0),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
  EXPECT_EQ(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message, -1),
            M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE);
}

// The header pins no particular code for a null buffer, only that the call
// cannot claim success, so this asserts no more than that.
TEST_F(OpenCLDriverPluginTest, StatusMessageRejectsANullBuffer) {
  EXPECT_NE(status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, nullptr, 64),
            M_DRIVER_STATUS_SUCCESS);
}

// "If the status message is longer than the buffer, the message must be
// truncated to fit into the buffer. In any case, the last character must be
// the null terminator."
TEST_F(OpenCLDriverPluginTest, StatusMessageTruncatesToFitTheBuffer) {
  // "Bad device" needs 11 bytes; give it 4 and guard the bytes beyond.
  char message[16];
  std::memset(message, 'x', sizeof(message));
  ASSERT_SUCCESS(
      status_message(driver, M_DRIVER_STATUS_BAD_DEVICE, message, 4));
  EXPECT_STREQ(message, "Bad");
  EXPECT_EQ(message[3], '\0');
  EXPECT_EQ(message[4], 'x') << "wrote past the end of the buffer";
}

TEST_F(OpenCLDriverPluginTest, StatusMessageTerminatesASingleByteBuffer) {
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
// Success with 0 when no runtime loaded too: the HAL raises on any other
// status.
TEST_F(OpenCLDriverPluginTest, DeviceCountSucceedsOnAnyHost) {
  int64_t count = -1;
  ASSERT_SUCCESS(device_count(driver, &count));
  EXPECT_GE(count, 0);
}

// The count is a property of the host, so no exact value is asserted.
//
// Zero devices is a legal answer -- the HAL says the count "must be greater
// than or equal to 0" -- but it has to be the *same* answer everywhere. A
// plugin that claims a device it cannot then produce is broken in a way no
// count check would catch. This pins the answers against each other, in both
// cases, and needs no hardware to run.
TEST_F(OpenCLDriverPluginTest, DeviceCountIsConsistentWithEveryOtherAnswer) {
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
TEST_F(OpenCLDriverPluginTest, DeviceCountRejectsNullDriverAndLeavesCount) {
  int64_t count = 1234;
  EXPECT_EQ(device_count(nullptr, &count), M_DRIVER_STATUS_BAD_DRIVER);
  EXPECT_EQ(count, 1234);
}

TEST_F(OpenCLDriverPluginTest, DeviceCountRejectsNullCount) {
  EXPECT_EQ(device_count(driver, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

// "Must be in the range [0, `count`-1] where `count` is the value previously
// returned by M_driver_device_count()."
TEST_F(OpenCLDriverPluginTest, DeviceGetReturnsEveryDeviceInRange) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  for (int64_t id = 0; id < count; id++) {
    M_driver_device_t device = nullptr;
    ASSERT_SUCCESS(device_get(driver, id, &device));
    EXPECT_NE(device, nullptr) << "device id " << id;
  }
}

// "M_DRIVER_STATUS_BAD_DEVICE if device_id is out of range."
TEST_F(OpenCLDriverPluginTest, DeviceGetRejectsAnOutOfRangeDeviceId) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));

  M_driver_device_t device = nullptr;
  EXPECT_EQ(device_get(driver, count, &device), M_DRIVER_STATUS_BAD_DEVICE);
  EXPECT_EQ(device_get(driver, -1, &device), M_DRIVER_STATUS_BAD_DEVICE);
}

TEST_F(OpenCLDriverPluginTest, DeviceGetRejectsNullDriver) {
  M_driver_device_t device = nullptr;
  EXPECT_EQ(device_get(nullptr, 0, &device), M_DRIVER_STATUS_BAD_DRIVER);
}

TEST_F(OpenCLDriverPluginTest, DeviceGetRejectsNullDeviceOut) {
  EXPECT_EQ(device_get(driver, 0, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

//===----------------------------------------------------------------------===//
// M_driver_device_property / M_driver_device_attribute
//===----------------------------------------------------------------------===//

// Everything below queries a device, so it can only run where one exists: an
// OpenCL runtime that loaded and reports a device this plugin can name.
//
// Skipping is safe rather than lax: a zero count has already been
// cross-checked by `DeviceCountIsConsistentWithEveryOtherAnswer`, which runs
// unconditionally.
struct OpenCLDriverDeviceTest : OpenCLDriverPluginTest {
  void SetUp() override {
    OpenCLDriverPluginTest::SetUp();
    if (HasFatalFailure())
      return;

    int64_t count = 0;
    ASSERT_SUCCESS(device_count(driver, &count));
    if (count == 0)
      GTEST_SKIP() << "this plugin enumerated no devices";

    ASSERT_SUCCESS(device_get(driver, 0, &device));
    ASSERT_NE(device, nullptr);
  }

  /// The device's `arch` property, or empty if the query fails.
  std::string deviceArch() {
    char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN + 1] = {};
    if (device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, arch) !=
        M_DRIVER_STATUS_SUCCESS)
      return std::string();
    return std::string(arch);
  }

  M_driver_device_t device = nullptr;
};

// ""name": null-terminated device name string. The value parameter is a
// `char *` buffer; the plugin writes up to 256 bytes including the
// terminator."
TEST_F(OpenCLDriverDeviceTest, NamePropertyWritesATerminatedNameInBounds) {
  char name[M_DRIVER_DEVICE_PROPERTY_MAX_LEN + 1];
  std::memset(name, 'x', sizeof(name));
  ASSERT_SUCCESS(device_property(device, M_DRIVER_DEVICE_PROPERTY_NAME, name));
  EXPECT_EQ(name[M_DRIVER_DEVICE_PROPERTY_MAX_LEN], 'x')
      << "wrote past the documented 256-byte bound";
  EXPECT_LT(terminatorOffset(name, M_DRIVER_DEVICE_PROPERTY_MAX_LEN),
            static_cast<size_t>(M_DRIVER_DEVICE_PROPERTY_MAX_LEN))
      << "no terminator inside the documented bound";
  // CL_DEVICE_NAME, never a placeholder: every device the plugin claims has
  // one.
  EXPECT_NE(name[0], '\0');
}

TEST_F(OpenCLDriverDeviceTest, ArchPropertyWritesATerminatedArchInBounds) {
  char arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN + 1];
  std::memset(arch, 'x', sizeof(arch));
  ASSERT_SUCCESS(device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, arch));
  EXPECT_EQ(arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN], 'x')
      << "wrote past the documented 256-byte bound";
  EXPECT_LT(terminatorOffset(arch, M_DRIVER_DEVICE_PROPERTY_MAX_LEN),
            static_cast<size_t>(M_DRIVER_DEVICE_PROPERTY_MAX_LEN))
      << "no terminator inside the documented bound";
  // The arch names in `max/mojo/max/_plugin/opencl/targets.mojo`.
  std::string archName(arch);
  EXPECT_TRUE(archName == "pocl-cpu" || archName == "bmg-g21" ||
              archName == "intel-cpu")
      << "unexpected arch " << archName;
}

// The count, `device_get` and the properties read one list, so every device in
// range answers both properties.
TEST_F(OpenCLDriverDeviceTest, EveryDeviceInRangeHasANameAndArch) {
  int64_t count = 0;
  ASSERT_SUCCESS(device_count(driver, &count));
  for (int64_t id = 0; id < count; id++) {
    SCOPED_TRACE(testing::Message() << "device id " << id);
    M_driver_device_t other = nullptr;
    ASSERT_SUCCESS(device_get(driver, id, &other));
    char value[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
    EXPECT_SUCCESS(
        device_property(other, M_DRIVER_DEVICE_PROPERTY_NAME, value));
    EXPECT_SUCCESS(
        device_property(other, M_DRIVER_DEVICE_PROPERTY_ARCH, value));
    EXPECT_NE(value[0], '\0');
  }
}

// "M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME if the property name is not valid."
TEST_F(OpenCLDriverDeviceTest, DevicePropertyRejectsAnUnknownName) {
  char value[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  EXPECT_EQ(device_property(device, "no_such_device_property", value),
            M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME);
}

// "M_DRIVER_STATUS_BAD_DEVICE if the device is not valid."
TEST_F(OpenCLDriverDeviceTest, DevicePropertyRejectsNullDevice) {
  char value[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  EXPECT_EQ(device_property(nullptr, M_DRIVER_DEVICE_PROPERTY_NAME, value),
            M_DRIVER_STATUS_BAD_DEVICE);
}

TEST_F(OpenCLDriverDeviceTest, DevicePropertyRejectsNullArguments) {
  char value[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = {};
  EXPECT_EQ(device_property(device, nullptr, value),
            M_DRIVER_STATUS_INVALID_ARG);
  EXPECT_EQ(device_property(device, M_DRIVER_DEVICE_PROPERTY_NAME, nullptr),
            M_DRIVER_STATUS_INVALID_ARG);
}

// This plugin answers no attribute id. 75 and 76 are CUDA's compute
// capability, which an older loader turned into an NVIDIA arch. An unmapped id
// is out of range, not "supported, value zero" -- zero would be a claim.
TEST_F(OpenCLDriverDeviceTest, DeviceAttributeReportsEveryIdOutOfRange) {
  for (int32_t attribute : {0, 1, 16, 42, 75, 76, 95}) {
    int32_t value = 0;
    EXPECT_EQ(device_attribute(device, attribute, &value),
              M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE)
        << "attribute " << attribute;
  }
}

// Ids far outside any enumeration a backend is likely to define. Out of range
// is the answer whether or not a backend maps some attributes.
TEST_F(OpenCLDriverDeviceTest, DeviceAttributeUnknownIdIsOutOfRange) {
  for (int32_t attribute : {-1, 100000, INT32_MAX}) {
    int32_t value = -1;
    EXPECT_EQ(device_attribute(device, attribute, &value),
              M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE)
        << "attribute " << attribute;
  }
}

TEST_F(OpenCLDriverDeviceTest, DeviceAttributeRejectsNullDevice) {
  int32_t value = 0;
  EXPECT_EQ(device_attribute(nullptr, 0, &value), M_DRIVER_STATUS_BAD_DEVICE);
}

TEST_F(OpenCLDriverDeviceTest, DeviceAttributeRejectsNullValue) {
  EXPECT_EQ(device_attribute(device, 0, nullptr), M_DRIVER_STATUS_INVALID_ARG);
}

//===----------------------------------------------------------------------===//
// toDriverStatus
//===----------------------------------------------------------------------===//

TEST(OpenCLStatusTest, MapsSuccess) {
  EXPECT_EQ(toDriverStatus(CL_SUCCESS), M_DRIVER_STATUS_SUCCESS);
}

TEST(OpenCLStatusTest, MapsAllocationFailuresToOutOfMemory) {
  for (cl_int status : {CL_OUT_OF_HOST_MEMORY, CL_OUT_OF_RESOURCES,
                        CL_MEM_OBJECT_ALLOCATION_FAILURE})
    EXPECT_EQ(toDriverStatus(status), M_DRIVER_STATUS_OUT_OF_MEMORY)
        << "cl_int " << status;
}

TEST(OpenCLStatusTest, MapsTheCoreInvalidRangeToInvalidArg) {
  for (cl_int status = CL_INVALID_VALUE; status >= CL_INVALID_SPEC_ID; status--)
    EXPECT_EQ(toDriverStatus(status), M_DRIVER_STATUS_INVALID_ARG)
        << "cl_int " << status;
  for (cl_int status :
       {CL_INVALID_DEVICE, CL_INVALID_KERNEL_ARGS, CL_INVALID_DEVICE_QUEUE})
    EXPECT_EQ(toDriverStatus(status), M_DRIVER_STATUS_INVALID_ARG)
        << "cl_int " << status;
}

// Non-INVALID failures and vendor extension codes have no standard meaning.
TEST(OpenCLStatusTest, MapsEverythingElseToUnknownError) {
  for (cl_int status :
       {CL_DEVICE_NOT_FOUND, CL_DEVICE_NOT_AVAILABLE, CL_BUILD_PROGRAM_FAILURE,
        CL_MAX_SIZE_RESTRICTION_EXCEEDED, -1001, -1100, 1})
    EXPECT_EQ(toDriverStatus(status), M_DRIVER_STATUS_UNKNOWN_ERROR)
        << "cl_int " << status;
}

/// A non-null handle of any HAL type, for checks that fire before the plugin
/// dereferences the handle. It never points at a real object.
template <typename Handle>
Handle fakeHandle() {
  static char storage;
  return reinterpret_cast<Handle>(&storage);
}

/// The highest event flag bit; no flag defines it.
constexpr M_driver_event_flags_t kUnknownEventFlag = 1u << 31;

#define EXPECT_STATUS(EXPECTED, CALL) EXPECT_EQ((CALL), (EXPECTED)) << #CALL

//===----------------------------------------------------------------------===//
// Contexts, queues and events: argument checks
//
// Every check here fires before the plugin touches the handle or the OpenCL
// runtime, so these run on any host.
//===----------------------------------------------------------------------===//

struct OpenCLDriverHandleCheckTest : OpenCLDriverPluginTest {
  M_driver_device_t dev = fakeHandle<M_driver_device_t>();
  M_driver_context_t ctx = fakeHandle<M_driver_context_t>();
  M_driver_queue_t queue = fakeHandle<M_driver_queue_t>();
  M_driver_event_t event = fakeHandle<M_driver_event_t>();
  M_driver_event_t eventOut = nullptr;
  uint64_t u64Out = 0;
};

// "M_DRIVER_STATUS_BAD_DEVICE if the device is not valid", and
// "M_DRIVER_STATUS_BAD_CONTEXT if the context is not valid" for the rest. A
// handle check fires before an out-pointer check.
TEST_F(OpenCLDriverHandleCheckTest,
       ContextQueueAndEventCallsRejectNullHandles) {
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_DEVICE, context_create(nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, context_destroy(nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, context_set_current(nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                context_get_current_driver_context(nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                context_set_current_driver_context(nullptr, 0));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                context_memory_info(nullptr, nullptr, nullptr));

  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, queue_create(nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, queue_destroy(nullptr, queue));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE, queue_destroy(ctx, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE, queue_synchronize(nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE, queue_is_stream(nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE, queue_record_event(nullptr, event));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT, queue_record_event(queue, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE,
                queue_wait_for_events(nullptr, nullptr, 0));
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
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, event_destroy(nullptr, event));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT, event_destroy(ctx, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, event_synchronize(nullptr, event));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT, event_synchronize(ctx, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                is_event_ready(nullptr, event, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_EVENT,
                is_event_ready(ctx, nullptr, nullptr));
}

TEST_F(OpenCLDriverHandleCheckTest,
       ContextQueueAndEventCallsRejectNullOutPointersAndBadFlags) {
  constexpr M_driver_status_t I = M_DRIVER_STATUS_INVALID_ARG;

  EXPECT_STATUS(I, context_create(dev, nullptr));
  EXPECT_STATUS(I, context_get_current_driver_context(ctx, nullptr));
  EXPECT_STATUS(I, context_memory_info(ctx, &u64Out, nullptr));
  EXPECT_STATUS(I, context_memory_info(ctx, nullptr, &u64Out));
  EXPECT_STATUS(I, queue_create(ctx, nullptr));
  EXPECT_STATUS(I, queue_is_stream(queue, nullptr));
  EXPECT_STATUS(I, event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, nullptr));
  EXPECT_STATUS(I, event_create(ctx, kUnknownEventFlag, &eventOut));
  EXPECT_STATUS(
      I, event_create(ctx, M_DRIVER_EVENT_FLAG_CPU_VISIBLE | kUnknownEventFlag,
                      &eventOut));
  EXPECT_EQ(eventOut, nullptr);
  EXPECT_STATUS(I, is_event_ready(ctx, event, nullptr));
}

// OpenCL has no current context, so the plugin keeps the value the HAL last
// installed and hands it back, which is all the HAL's save and restore needs.
// No call here dereferences the context.
TEST_F(OpenCLDriverHandleCheckTest, SetCurrentRoundTripsThroughGetCurrent) {
  M_driver_native_handle_t current = -1;
  ASSERT_SUCCESS(context_set_current(ctx));
  ASSERT_SUCCESS(context_get_current_driver_context(ctx, &current));
  EXPECT_EQ(current, reinterpret_cast<M_driver_native_handle_t>(ctx));

  // A zero handle restores "nothing was current".
  ASSERT_SUCCESS(context_set_current_driver_context(ctx, 0));
  ASSERT_SUCCESS(context_get_current_driver_context(ctx, &current));
  EXPECT_EQ(current, 0);

  ASSERT_SUCCESS(context_set_current_driver_context(ctx, 0x1234));
  ASSERT_SUCCESS(context_get_current_driver_context(ctx, &current));
  EXPECT_EQ(current, 0x1234);
}

// "Set @p context as the calling thread's current context."
TEST_F(OpenCLDriverHandleCheckTest, CurrentDriverContextIsPerThread) {
  ASSERT_SUCCESS(context_set_current(ctx));

  M_driver_native_handle_t seenByOtherThread = -1;
  M_driver_status_t getStatus = M_DRIVER_STATUS_UNKNOWN_ERROR;
  M_driver_status_t setStatus = M_DRIVER_STATUS_UNKNOWN_ERROR;
  std::thread other([&] {
    getStatus = context_get_current_driver_context(ctx, &seenByOtherThread);
    setStatus = context_set_current_driver_context(ctx, 0x5678);
  });
  other.join();
  EXPECT_SUCCESS(getStatus);
  EXPECT_SUCCESS(setStatus);
  EXPECT_EQ(seenByOtherThread, 0) << "a new thread inherited a current context";

  M_driver_native_handle_t current = -1;
  ASSERT_SUCCESS(context_get_current_driver_context(ctx, &current));
  EXPECT_EQ(current, reinterpret_cast<M_driver_native_handle_t>(ctx))
      << "another thread's set changed this thread's current context";
}

//===----------------------------------------------------------------------===//
// Contexts, queues and events on a device
//===----------------------------------------------------------------------===//

/// The OpenCL entry points the event-ownership test calls itself, resolved
/// from the runtime the plugin already opened.
struct TestOpenCLApi {
  decltype(&::clGetEventInfo) clGetEventInfo = nullptr;
  decltype(&::clRetainEvent) clRetainEvent = nullptr;
  decltype(&::clReleaseEvent) clReleaseEvent = nullptr;
  decltype(&::clCreateUserEvent) clCreateUserEvent = nullptr;
  decltype(&::clSetUserEventStatus) clSetUserEventStatus = nullptr;
  decltype(&::clEnqueueBarrierWithWaitList) clEnqueueBarrierWithWaitList =
      nullptr;
};

/// Opens the runtime the way the plugin's loader does, but only if the plugin
/// already loaded it, so the test sees the same runtime instance.
bool loadTestOpenCLApi(TestOpenCLApi &api) {
  const char *path = std::getenv("MODULAR_OPENCL_LIBRARY");
#ifdef __APPLE__
  const char *const defaultNames[] = {"libOpenCL.dylib"};
#else
  const char *const defaultNames[] = {"libOpenCL.so.1", "libOpenCL.so"};
#endif
  void *handle = nullptr;
  if (path != nullptr && path[0] != '\0') {
    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  } else {
    for (const char *name : defaultNames)
      if ((handle = dlopen(name, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD)))
        break;
  }
  if (handle == nullptr)
    return false;
#define RESOLVE(name)                                                          \
  (api.name = reinterpret_cast<decltype(api.name)>(dlsym(handle, #name)))
  bool resolved = RESOLVE(clGetEventInfo) && RESOLVE(clRetainEvent) &&
                  RESOLVE(clReleaseEvent) && RESOLVE(clCreateUserEvent) &&
                  RESOLVE(clSetUserEventStatus) &&
                  RESOLVE(clEnqueueBarrierWithWaitList);
#undef RESOLVE
  return resolved;
}

struct OpenCLDriverContextTest : OpenCLDriverDeviceTest {
  void SetUp() override {
    OpenCLDriverDeviceTest::SetUp();
    if (HasFatalFailure() || IsSkipped())
      return;
    ASSERT_SUCCESS(context_create(device, &ctx));
    ASSERT_NE(ctx, nullptr);
  }

  void TearDown() override {
    if (ctx != nullptr)
      EXPECT_SUCCESS(context_destroy(ctx));
    ctx = nullptr;
    OpenCLDriverDeviceTest::TearDown();
  }

  M_driver_context_t ctx = nullptr;
};

TEST_F(OpenCLDriverDeviceTest, ContextCreateAndDestroySucceed) {
  M_driver_context_t context = nullptr;
  ASSERT_SUCCESS(context_create(device, &context));
  ASSERT_NE(context, nullptr);
  EXPECT_SUCCESS(context_destroy(context));
}

// One cl_context each, so two contexts on one device are independent.
TEST_F(OpenCLDriverDeviceTest, TwoContextsOnOneDeviceAreDistinct) {
  M_driver_context_t first = nullptr;
  M_driver_context_t second = nullptr;
  ASSERT_SUCCESS(context_create(device, &first));
  EXPECT_SUCCESS(context_create(device, &second));
  EXPECT_NE(first, second);
  if (second != nullptr)
    EXPECT_SUCCESS(context_destroy(second));
  EXPECT_SUCCESS(context_destroy(first));
}

// `DeviceContext.get_memory_info()` raises on M_DRIVER_MEMORY_UNKNOWN, and the
// conformance suite requires free <= total.
TEST_F(OpenCLDriverContextTest, MemoryInfoReportsTotalAndAFreeUpperBound) {
  uint64_t free = 0;
  uint64_t total = 0;
  ASSERT_SUCCESS(context_memory_info(ctx, &free, &total));
  EXPECT_GT(total, 0u);
  EXPECT_NE(free, M_DRIVER_MEMORY_UNKNOWN);
  EXPECT_LE(free, total);
  EXPECT_GT(free, 0u);
}

TEST_F(OpenCLDriverContextTest, QueueCreateAndDestroySucceed) {
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &queue));
  ASSERT_NE(queue, nullptr);
  EXPECT_SUCCESS(queue_destroy(ctx, queue));
}

// The queue is in order, so the HAL can skip chaining events between
// operations.
TEST_F(OpenCLDriverContextTest, QueueIsAStream) {
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &queue));
  bool isStream = false;
  EXPECT_SUCCESS(queue_is_stream(queue, &isStream));
  EXPECT_TRUE(isStream);
  EXPECT_SUCCESS(queue_destroy(ctx, queue));
}

// The shared conformance case accepts a plugin with no native queue, and this
// one has a `cl_command_queue`.
TEST_F(OpenCLDriverContextTest, QueueReportsNativeHandle) {
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &queue));
  uint64_t handle = 0;
  EXPECT_SUCCESS(
      queue_property(queue, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE, &handle));
  EXPECT_NE(handle, 0u);
  EXPECT_STATUS(M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME,
                queue_property(queue, "no_such_property", &handle));
  EXPECT_SUCCESS(queue_destroy(ctx, queue));
}

TEST_F(OpenCLDriverContextTest, QueueSynchronizeSucceedsWhenEmpty) {
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &queue));
  EXPECT_SUCCESS(queue_synchronize(queue));
  EXPECT_SUCCESS(queue_synchronize(queue));
  EXPECT_SUCCESS(queue_destroy(ctx, queue));
}

TEST_F(OpenCLDriverContextTest, EventCreateAndDestroySucceedForEveryFlag) {
  for (M_driver_event_flags_t flags :
       {M_DRIVER_EVENT_FLAG_NONE, M_DRIVER_EVENT_FLAG_CPU_VISIBLE}) {
    SCOPED_TRACE(testing::Message() << "flags " << flags);
    M_driver_event_t event = nullptr;
    ASSERT_SUCCESS(event_create(ctx, flags, &event));
    ASSERT_NE(event, nullptr);
    EXPECT_SUCCESS(event_destroy(ctx, event));
  }
}

// An event nothing was recorded on has nothing to wait for.
TEST_F(OpenCLDriverContextTest, UnrecordedEventIsComplete) {
  M_driver_event_t event = nullptr;
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &event));
  EXPECT_SUCCESS(event_synchronize(ctx, event));
  bool ready = false;
  EXPECT_SUCCESS(is_event_ready(ctx, event, &ready));
  EXPECT_TRUE(ready);
  EXPECT_SUCCESS(event_destroy(ctx, event));
}

TEST_F(OpenCLDriverContextTest, RecordedEventSynchronizesAndIsThenReady) {
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &queue));
  M_driver_event_t event = nullptr;
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &event));

  EXPECT_SUCCESS(queue_record_event(queue, event));
  EXPECT_SUCCESS(event_synchronize(ctx, event));
  bool ready = false;
  EXPECT_SUCCESS(is_event_ready(ctx, event, &ready));
  EXPECT_TRUE(ready);

  EXPECT_SUCCESS(event_destroy(ctx, event));
  EXPECT_SUCCESS(queue_destroy(ctx, queue));
}

// Destroying an event whose marker may still be pending must not wait for it
// or leave the queue holding a dangling reference.
TEST_F(OpenCLDriverContextTest, RecordedEventCanBeDestroyedBeforeItCompletes) {
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &queue));
  M_driver_event_t event = nullptr;
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &event));
  EXPECT_SUCCESS(queue_record_event(queue, event));
  EXPECT_SUCCESS(event_destroy(ctx, event));
  EXPECT_SUCCESS(queue_synchronize(queue));
  EXPECT_SUCCESS(queue_destroy(ctx, queue));
}

// OpenCL events are single-shot, so each record makes a new marker. The HAL
// event must own exactly one reference to its current marker: re-recording
// drops the old marker's reference and destroying drops the current one. The
// marker is recorded on a second queue so the first queue's own bookkeeping
// cannot move the old marker's count between the two reads; only the delta
// is asserted, because a runtime may keep references of its own.
TEST_F(OpenCLDriverContextTest, ReRecordAndDestroyReleaseExactlyOneReference) {
  TestOpenCLApi cl;
  ASSERT_TRUE(loadTestOpenCLApi(cl))
      << "the plugin enumerated a device but the test cannot reach its "
         "OpenCL runtime";
  auto referenceCount = [&](cl_event marker) {
    cl_uint count = 0;
    EXPECT_EQ(cl.clGetEventInfo(marker, CL_EVENT_REFERENCE_COUNT, sizeof(count),
                                &count, nullptr),
              CL_SUCCESS);
    return count;
  };

  M_driver_queue_t first = nullptr;
  M_driver_queue_t second = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &first));
  ASSERT_SUCCESS(queue_create(ctx, &second));
  M_driver_event_t event = nullptr;
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &event));

  ASSERT_SUCCESS(queue_record_event(first, event));
  ASSERT_SUCCESS(event_synchronize(ctx, event));
  cl_event oldMarker = event->marker;
  ASSERT_NE(oldMarker, nullptr);
  ASSERT_EQ(cl.clRetainEvent(oldMarker), CL_SUCCESS);
  cl_uint oldBefore = referenceCount(oldMarker);

  ASSERT_SUCCESS(queue_record_event(second, event));
  ASSERT_SUCCESS(event_synchronize(ctx, event));
  cl_event newMarker = event->marker;
  ASSERT_NE(newMarker, nullptr);
  EXPECT_NE(newMarker, oldMarker);
  EXPECT_EQ(referenceCount(oldMarker), oldBefore - 1)
      << "re-recording did not release the replaced marker exactly once";

  ASSERT_EQ(cl.clRetainEvent(newMarker), CL_SUCCESS);
  cl_uint newBefore = referenceCount(newMarker);
  EXPECT_SUCCESS(event_destroy(ctx, event));
  EXPECT_EQ(referenceCount(newMarker), newBefore - 1)
      << "destroying the event did not release its marker exactly once";

  EXPECT_EQ(cl.clReleaseEvent(oldMarker), CL_SUCCESS);
  EXPECT_EQ(cl.clReleaseEvent(newMarker), CL_SUCCESS);
  EXPECT_SUCCESS(queue_destroy(ctx, second));
  EXPECT_SUCCESS(queue_destroy(ctx, first));
}

// Re-recording many times exercises the release path without the test's own
// references in the way.
TEST_F(OpenCLDriverContextTest, EventCanBeReRecordedRepeatedly) {
  M_driver_queue_t queue = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &queue));
  M_driver_event_t event = nullptr;
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &event));
  for (int i = 0; i < 8; i++)
    EXPECT_SUCCESS(queue_record_event(queue, event));
  EXPECT_SUCCESS(event_synchronize(ctx, event));
  EXPECT_SUCCESS(event_destroy(ctx, event));
  EXPECT_SUCCESS(queue_destroy(ctx, queue));
}

// Unrecorded events add nothing to the wait list; a mix must still work. The
// producer is held behind a user event, so a wait that ignored its events
// would let the consumer's marker complete early.
TEST_F(OpenCLDriverContextTest, WaitForEventsAcceptsRecordedAndUnrecorded) {
  TestOpenCLApi cl;
  ASSERT_TRUE(loadTestOpenCLApi(cl))
      << "the plugin enumerated a device but the test cannot reach its "
         "OpenCL runtime";
  auto referenceCount = [&](cl_event marker) {
    cl_uint count = 0;
    EXPECT_EQ(cl.clGetEventInfo(marker, CL_EVENT_REFERENCE_COUNT, sizeof(count),
                                &count, nullptr),
              CL_SUCCESS);
    return count;
  };

  M_driver_queue_t producer = nullptr;
  M_driver_queue_t consumer = nullptr;
  ASSERT_SUCCESS(queue_create(ctx, &producer));
  ASSERT_SUCCESS(queue_create(ctx, &consumer));
  M_driver_event_t recorded = nullptr;
  M_driver_event_t unrecorded = nullptr;
  M_driver_event_t consumerDone = nullptr;
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &recorded));
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &unrecorded));
  ASSERT_SUCCESS(event_create(ctx, M_DRIVER_EVENT_FLAG_NONE, &consumerDone));

  cl_int err = CL_SUCCESS;
  cl_event gate = cl.clCreateUserEvent(ctx->context, &err);
  ASSERT_EQ(err, CL_SUCCESS);
  // Opening the gate on every path keeps teardown from blocking forever.
  bool gateOpen = false;
  auto openGate = [&] {
    if (!gateOpen)
      EXPECT_EQ(cl.clSetUserEventStatus(gate, CL_COMPLETE), CL_SUCCESS);
    gateOpen = true;
  };
  ASSERT_EQ(cl.clEnqueueBarrierWithWaitList(producer->queue, 1, &gate, nullptr),
            CL_SUCCESS);

  EXPECT_SUCCESS(queue_record_event(producer, recorded));
  M_driver_event_t mixed[2] = {recorded, unrecorded};
  EXPECT_SUCCESS(queue_wait_for_events(consumer, mixed, 2));
  M_driver_event_t onlyUnrecorded[1] = {unrecorded};
  EXPECT_SUCCESS(queue_wait_for_events(consumer, onlyUnrecorded, 1));
  EXPECT_EQ(unrecorded->marker, nullptr)
      << "waiting on an unrecorded event gave it a marker";
  EXPECT_SUCCESS(queue_record_event(consumer, consumerDone));

  bool ready = true;
  EXPECT_SUCCESS(is_event_ready(ctx, consumerDone, &ready));
  EXPECT_FALSE(ready) << "the consumer ran past a wait on a producer that "
                         "cannot have finished";

  openGate();
  EXPECT_SUCCESS(queue_synchronize(consumer));
  ready = false;
  EXPECT_SUCCESS(is_event_ready(ctx, recorded, &ready));
  EXPECT_TRUE(ready);
  ready = false;
  EXPECT_SUCCESS(is_event_ready(ctx, consumerDone, &ready));
  EXPECT_TRUE(ready);

  // The event keeps its one reference across a wait. The count is read only
  // once the marker completed, because a runtime holds references of its own
  // while a command is queued.
  cl_uint markerRefsBefore = referenceCount(recorded->marker);
  EXPECT_SUCCESS(queue_wait_for_events(consumer, mixed, 2));
  EXPECT_SUCCESS(queue_synchronize(consumer));
  EXPECT_EQ(referenceCount(recorded->marker), markerRefsBefore)
      << "waiting on an event changed the reference count of its marker";

  openGate();
  EXPECT_EQ(cl.clReleaseEvent(gate), CL_SUCCESS);
  EXPECT_SUCCESS(event_destroy(ctx, consumerDone));
  EXPECT_SUCCESS(event_destroy(ctx, unrecorded));
  EXPECT_SUCCESS(event_destroy(ctx, recorded));
  EXPECT_SUCCESS(queue_destroy(ctx, consumer));
  EXPECT_SUCCESS(queue_destroy(ctx, producer));
}

//===----------------------------------------------------------------------===//
// Memory, copies and fills: argument checks
//
// Every check here fires before the plugin touches a handle or the OpenCL
// runtime, so these run on any host.
//===----------------------------------------------------------------------===//

struct OpenCLDriverMemoryCheckTest : OpenCLDriverPluginTest {
  M_driver_context_t ctx = fakeHandle<M_driver_context_t>();
  M_driver_memory_t mem = fakeHandle<M_driver_memory_t>();
  M_driver_queue_t queue = fakeHandle<M_driver_queue_t>();
  M_driver_memory_view view{mem, 0, 64};
  M_driver_memory_view nullMemoryView{nullptr, 0, 64};
  char host[64] = {};
  M_driver_memory_t memOut = nullptr;
  uint64_t u64Out = 0;
};

TEST_F(OpenCLDriverMemoryCheckTest, NullHandlesAreRejected) {
  constexpr M_driver_status_t C = M_DRIVER_STATUS_BAD_CONTEXT;
  constexpr M_driver_status_t Q = M_DRIVER_STATUS_BAD_QUEUE;
  constexpr M_driver_status_t M = M_DRIVER_STATUS_BAD_MEMORY;

  EXPECT_STATUS(C, memory_alloc_sync(nullptr, 64, nullptr));
  EXPECT_STATUS(C, memory_alloc_pinned(nullptr, 64, nullptr));
  EXPECT_STATUS(C, memory_free_sync(nullptr, mem));
  EXPECT_STATUS(C, memory_free_pinned(nullptr, mem));
  EXPECT_STATUS(C, memory_wrap(nullptr, 0x1000, 64, false, nullptr));
  EXPECT_STATUS(C, memory_unwrap(nullptr, mem, &u64Out));
  EXPECT_STATUS(Q, memory_alloc_async(nullptr, 64, nullptr));
  EXPECT_STATUS(Q, memory_free_async(nullptr, mem));
  EXPECT_STATUS(M, memory_unwrap(ctx, nullptr, nullptr));
  EXPECT_STATUS(M, memory_property(nullptr, nullptr, nullptr));

  EXPECT_STATUS(C, copy_to_device_sync(nullptr, &view, host));
  EXPECT_STATUS(C, copy_from_device_sync(nullptr, host, &view));
  EXPECT_STATUS(C, copy_intra_device_sync(nullptr, &view, &view));
  EXPECT_STATUS(C, set_memory_sync(nullptr, &view, 0));
  EXPECT_STATUS(C, fill_sync(nullptr, &view, 0, 4));
  EXPECT_STATUS(Q, queue_copy_to_device(nullptr, &view, host));
  EXPECT_STATUS(Q, queue_copy_from_device(nullptr, host, &view));
  EXPECT_STATUS(Q, queue_copy_intra_device(nullptr, &view, &view));
  EXPECT_STATUS(Q, queue_set_memory(nullptr, &view, 0));
  EXPECT_STATUS(Q, queue_fill(nullptr, &view, 0, 4));

  // A null view, or one with no allocation behind it, is bad memory, not a
  // bad argument.
  EXPECT_STATUS(M, copy_to_device_sync(ctx, nullptr, host));
  EXPECT_STATUS(M, copy_from_device_sync(ctx, host, nullptr));
  EXPECT_STATUS(M, copy_intra_device_sync(ctx, nullptr, &view));
  EXPECT_STATUS(M, set_memory_sync(ctx, nullptr, 0));
  EXPECT_STATUS(M, queue_copy_to_device(queue, nullptr, host));
  EXPECT_STATUS(M, queue_copy_from_device(queue, host, nullptr));
  EXPECT_STATUS(M, queue_copy_intra_device(queue, &view, nullptr));
  EXPECT_STATUS(M, queue_set_memory(queue, nullptr, 0));
  EXPECT_STATUS(M, copy_to_device_sync(ctx, &nullMemoryView, host));
  EXPECT_STATUS(M, copy_from_device_sync(ctx, host, &nullMemoryView));
  EXPECT_STATUS(M, copy_intra_device_sync(ctx, &view, &nullMemoryView));
  EXPECT_STATUS(M, set_memory_sync(ctx, &nullMemoryView, 0));
  EXPECT_STATUS(M, fill_sync(ctx, &nullMemoryView, 0, 4));
  EXPECT_STATUS(M, queue_copy_to_device(queue, &nullMemoryView, host));
  EXPECT_STATUS(M, queue_copy_from_device(queue, host, &nullMemoryView));
  EXPECT_STATUS(M, queue_copy_intra_device(queue, &nullMemoryView, &view));
  EXPECT_STATUS(M, queue_set_memory(queue, &nullMemoryView, 0));
  EXPECT_STATUS(M, queue_fill(queue, &nullMemoryView, 0, 4));
}

TEST_F(OpenCLDriverMemoryCheckTest, NullOutPointersAndBadArgumentsAreRejected) {
  constexpr M_driver_status_t I = M_DRIVER_STATUS_INVALID_ARG;

  EXPECT_STATUS(I, memory_alloc_sync(ctx, 64, nullptr));
  EXPECT_STATUS(I, memory_alloc_pinned(ctx, 64, nullptr));
  EXPECT_STATUS(I, memory_alloc_async(queue, 64, nullptr));
  EXPECT_STATUS(I, memory_wrap(ctx, 0x1000, 64, false, nullptr));
  EXPECT_STATUS(I, memory_wrap(ctx, /*address=*/0, 64, false, &memOut));
  EXPECT_EQ(memOut, nullptr);
  EXPECT_STATUS(I, memory_unwrap(ctx, mem, nullptr));
  EXPECT_STATUS(I, memory_property(mem, nullptr, &u64Out));
  EXPECT_STATUS(
      I, memory_property(mem, M_DRIVER_MEMORY_PROPERTY_ADDRESS, nullptr));

  EXPECT_STATUS(I, copy_to_device_sync(ctx, &view, nullptr));
  EXPECT_STATUS(I, copy_from_device_sync(ctx, nullptr, &view));
  EXPECT_STATUS(I, queue_copy_to_device(queue, &view, nullptr));
  EXPECT_STATUS(I, queue_copy_from_device(queue, nullptr, &view));

  // "Must be one of 1, 2, 4, or 8", and "`dst->size` must be a multiple".
  for (uint64_t badSize : {0u, 3u, 16u}) {
    SCOPED_TRACE(testing::Message() << "value_size " << badSize);
    EXPECT_STATUS(I, fill_sync(ctx, &view, 0, badSize));
    EXPECT_STATUS(I, queue_fill(queue, &view, 0, badSize));
  }
  M_driver_memory_view oddView{mem, 0, 6};
  EXPECT_STATUS(I, fill_sync(ctx, &oddView, 0, 4));
  EXPECT_STATUS(I, queue_fill(queue, &oddView, 0, 8));
}

//===----------------------------------------------------------------------===//
// Memory, copies and fills on a device
//===----------------------------------------------------------------------===//

struct OpenCLDriverMemoryTest : OpenCLDriverContextTest {
  void SetUp() override {
    OpenCLDriverContextTest::SetUp();
    if (HasFatalFailure() || IsSkipped())
      return;
    ASSERT_SUCCESS(queue_create(ctx, &queue));
  }

  void TearDown() override {
    if (queue != nullptr)
      EXPECT_SUCCESS(queue_destroy(ctx, queue));
    queue = nullptr;
    OpenCLDriverContextTest::TearDown();
  }

  /// Bytes that differ at every position within a 256-byte period, offset
  /// by `seed` so two buffers never match by accident.
  static std::vector<uint8_t> pattern(size_t size, uint8_t seed) {
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; i++)
      bytes[i] = static_cast<uint8_t>(i * 7 + seed);
    return bytes;
  }

  std::vector<uint8_t> readAll(M_driver_memory_t memory, uint64_t size) {
    std::vector<uint8_t> bytes(size, 0);
    M_driver_memory_view all{memory, 0, size};
    EXPECT_SUCCESS(copy_from_device_sync(ctx, bytes.data(), &all));
    return bytes;
  }

  void writeAll(M_driver_memory_t memory, const std::vector<uint8_t> &bytes) {
    M_driver_memory_view all{memory, 0, bytes.size()};
    EXPECT_SUCCESS(copy_to_device_sync(ctx, &all, bytes.data()));
  }

  /// The free bytes `memory_info` reports, and checks it against `total`.
  uint64_t freeBytes() {
    uint64_t free = 0;
    uint64_t total = 0;
    EXPECT_SUCCESS(context_memory_info(ctx, &free, &total));
    EXPECT_LE(free, total);
    return free;
  }

  M_driver_queue_t queue = nullptr;
};

TEST_F(OpenCLDriverMemoryTest, DeviceAndPinnedAllocationsHaveUsmAddresses) {
  M_driver_memory_t device = nullptr;
  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(ctx, 128, &device));
  ASSERT_NE(device, nullptr);
  ASSERT_SUCCESS(memory_alloc_pinned(ctx, 128, &pinned));
  ASSERT_NE(pinned, nullptr);

  // "address" is the USM pointer itself, never a cl_mem handle: the address
  // the plugin recorded must be what a copy writes through.
  void *deviceAddress = nullptr;
  EXPECT_SUCCESS(memory_property(device, M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                                 &deviceAddress));
  EXPECT_NE(deviceAddress, nullptr);
  EXPECT_EQ(deviceAddress, device->ptr);

  // Device USM is not host memory, so it has no host address.
  void *hostAddress = nullptr;
  EXPECT_STATUS(M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME,
                memory_property(device, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS,
                                &hostAddress));
  EXPECT_STATUS(M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME,
                memory_property(device, "no-such-property", &hostAddress));

  // Pinned memory is host USM: the host can write it and a copy reads what
  // the host wrote.
  void *pinnedAddress = nullptr;
  EXPECT_SUCCESS(memory_property(pinned, M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                                 &pinnedAddress));
  EXPECT_SUCCESS(memory_property(pinned, M_DRIVER_MEMORY_PROPERTY_HOST_ADDRESS,
                                 &hostAddress));
  ASSERT_NE(hostAddress, nullptr);
  EXPECT_EQ(hostAddress, pinnedAddress);
  std::vector<uint8_t> expected = pattern(128, 3);
  std::memcpy(hostAddress, expected.data(), expected.size());
  EXPECT_EQ(readAll(pinned, 128), expected);

  EXPECT_SUCCESS(memory_free_pinned(ctx, pinned));
  EXPECT_SUCCESS(memory_free_sync(ctx, device));
}

// A zero-byte allocation succeeds with a null handle, and every free accepts
// the null handle.
TEST_F(OpenCLDriverMemoryTest, ZeroBytesIsANullHandleEveryFreeAccepts) {
  M_driver_memory_t memory = fakeHandle<M_driver_memory_t>();
  ASSERT_SUCCESS(memory_alloc_sync(ctx, 0, &memory));
  EXPECT_EQ(memory, nullptr);
  memory = fakeHandle<M_driver_memory_t>();
  ASSERT_SUCCESS(memory_alloc_pinned(ctx, 0, &memory));
  EXPECT_EQ(memory, nullptr);
  memory = fakeHandle<M_driver_memory_t>();
  ASSERT_SUCCESS(memory_alloc_async(queue, 0, &memory));
  EXPECT_EQ(memory, nullptr);

  EXPECT_SUCCESS(memory_free_sync(ctx, nullptr));
  EXPECT_SUCCESS(memory_free_pinned(ctx, nullptr));
  EXPECT_SUCCESS(memory_free_async(queue, nullptr));
}

// USM has no stream-ordered allocator, so the async pair allocates and frees
// at once; the free still waits for the copies that use the memory.
TEST_F(OpenCLDriverMemoryTest, AsyncAllocationAndFreeWorkOnTheQueue) {
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_async(queue, 256, &memory));
  ASSERT_NE(memory, nullptr);
  std::vector<uint8_t> expected = pattern(256, 11);
  std::vector<uint8_t> result(256, 0);
  M_driver_memory_view all{memory, 0, 256};
  EXPECT_SUCCESS(queue_copy_to_device(queue, &all, expected.data()));
  EXPECT_SUCCESS(queue_copy_from_device(queue, result.data(), &all));
  EXPECT_SUCCESS(memory_free_async(queue, memory));
  EXPECT_SUCCESS(queue_synchronize(queue));
  EXPECT_EQ(result, expected);
}

// A sub-buffer wraps an interior address, which must stay the view's base:
// offset 0 of the wrapped handle is that address, not the allocation start.
TEST_F(OpenCLDriverMemoryTest, WrapKeepsAnInteriorAddressAsTheBase) {
  constexpr uint64_t size = 256;
  constexpr uint64_t interior = 64;
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(ctx, size, &memory));
  std::vector<uint8_t> content = pattern(size, 5);
  writeAll(memory, content);

  uint64_t base = 0;
  ASSERT_SUCCESS(
      memory_property(memory, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &base));
  M_driver_memory_t wrapped = nullptr;
  ASSERT_SUCCESS(memory_wrap(ctx, base + interior, size - interior,
                             /*owning=*/false, &wrapped));
  uint64_t wrappedAddress = 0;
  EXPECT_SUCCESS(memory_property(wrapped, M_DRIVER_MEMORY_PROPERTY_ADDRESS,
                                 &wrappedAddress));
  EXPECT_EQ(wrappedAddress, base + interior);

  std::vector<uint8_t> result(16, 0);
  M_driver_memory_view part{wrapped, /*offset=*/16, 16};
  EXPECT_SUCCESS(copy_from_device_sync(ctx, result.data(), &part));
  EXPECT_EQ(result, std::vector<uint8_t>(content.begin() + interior + 16,
                                         content.begin() + interior + 32));

  // A write through the wrapper lands at the interior address.
  std::vector<uint8_t> patch = pattern(8, 99);
  M_driver_memory_view patchView{wrapped, /*offset=*/0, patch.size()};
  EXPECT_SUCCESS(copy_to_device_sync(ctx, &patchView, patch.data()));
  std::copy(patch.begin(), patch.end(), content.begin() + interior);
  EXPECT_EQ(readAll(memory, size), content);

  // A view past the wrapped size is rejected rather than written.
  M_driver_memory_view tooFar{wrapped, size - interior - 4, 8};
  EXPECT_STATUS(M_DRIVER_STATUS_INVALID_ARG,
                copy_to_device_sync(ctx, &tooFar, patch.data()));

  uint64_t unwrapped = 0;
  EXPECT_SUCCESS(memory_unwrap(ctx, wrapped, &unwrapped));
  EXPECT_EQ(unwrapped, base + interior);
  EXPECT_SUCCESS(memory_free_sync(ctx, wrapped));
  EXPECT_EQ(readAll(memory, size), content)
      << "freeing a non-owning wrapper freed the allocation";
  EXPECT_SUCCESS(memory_free_sync(ctx, memory));
}

// Each direction honors the view offsets, and bytes outside the views keep
// their old values.
TEST_F(OpenCLDriverMemoryTest, QueueCopiesHonorOffsetsInEveryDirection) {
  constexpr uint64_t size = 256;
  M_driver_memory_t first = nullptr;
  M_driver_memory_t second = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(ctx, size, &first));
  ASSERT_SUCCESS(memory_alloc_sync(ctx, size, &second));
  std::vector<uint8_t> firstContent = pattern(size, 1);
  std::vector<uint8_t> secondContent = pattern(size, 2);
  writeAll(first, firstContent);
  writeAll(second, secondContent);

  std::vector<uint8_t> input = pattern(101, 200);
  M_driver_memory_view toView{first, /*offset=*/3, input.size()};
  EXPECT_SUCCESS(queue_copy_to_device(queue, &toView, input.data()));
  std::copy(input.begin(), input.end(), firstContent.begin() + 3);

  M_driver_memory_view intraDst{second, /*offset=*/7, 50};
  M_driver_memory_view intraSrc{first, /*offset=*/5, 60};
  EXPECT_SUCCESS(queue_copy_intra_device(queue, &intraDst, &intraSrc));
  std::copy(firstContent.begin() + 5, firstContent.begin() + 55,
            secondContent.begin() + 7);

  std::vector<uint8_t> output(33, 0);
  M_driver_memory_view fromView{second, /*offset=*/41, output.size()};
  EXPECT_SUCCESS(queue_copy_from_device(queue, output.data(), &fromView));
  EXPECT_SUCCESS(queue_synchronize(queue));

  EXPECT_EQ(output, std::vector<uint8_t>(secondContent.begin() + 41,
                                         secondContent.begin() + 74));
  EXPECT_EQ(readAll(first, size), firstContent);
  EXPECT_EQ(readAll(second, size), secondContent);

  EXPECT_SUCCESS(memory_free_sync(ctx, second));
  EXPECT_SUCCESS(memory_free_sync(ctx, first));
}

TEST_F(OpenCLDriverMemoryTest, SyncCopiesHonorOffsetsInEveryDirection) {
  constexpr uint64_t size = 256;
  M_driver_memory_t first = nullptr;
  M_driver_memory_t second = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(ctx, size, &first));
  ASSERT_SUCCESS(memory_alloc_sync(ctx, size, &second));
  std::vector<uint8_t> firstContent = pattern(size, 9);
  std::vector<uint8_t> secondContent = pattern(size, 10);
  writeAll(first, firstContent);
  writeAll(second, secondContent);

  std::vector<uint8_t> input = pattern(77, 50);
  M_driver_memory_view toView{first, /*offset=*/13, input.size()};
  EXPECT_SUCCESS(copy_to_device_sync(ctx, &toView, input.data()));
  std::copy(input.begin(), input.end(), firstContent.begin() + 13);

  M_driver_memory_view intraDst{second, /*offset=*/1, 99};
  M_driver_memory_view intraSrc{first, /*offset=*/11, 99};
  EXPECT_SUCCESS(copy_intra_device_sync(ctx, &intraDst, &intraSrc));
  std::copy(firstContent.begin() + 11, firstContent.begin() + 110,
            secondContent.begin() + 1);

  std::vector<uint8_t> output(19, 0);
  M_driver_memory_view fromView{second, /*offset=*/97, output.size()};
  EXPECT_SUCCESS(copy_from_device_sync(ctx, output.data(), &fromView));
  EXPECT_EQ(output, std::vector<uint8_t>(secondContent.begin() + 97,
                                         secondContent.begin() + 116));
  EXPECT_EQ(readAll(first, size), firstContent);
  EXPECT_EQ(readAll(second, size), secondContent);

  // "@p src must be at least that large."
  M_driver_memory_view shortSrc{first, 0, 10};
  M_driver_memory_view longDst{second, 0, 20};
  EXPECT_STATUS(M_DRIVER_STATUS_INVALID_ARG,
                copy_intra_device_sync(ctx, &longDst, &shortSrc));

  EXPECT_SUCCESS(memory_free_sync(ctx, second));
  EXPECT_SUCCESS(memory_free_sync(ctx, first));
}

/// The bytes a fill of `valueSize`-byte `value` writes over `size` bytes.
std::vector<uint8_t> filled(uint64_t value, uint64_t valueSize, size_t size) {
  std::vector<uint8_t> bytes(size);
  for (size_t i = 0; i < size; i++)
    bytes[i] = static_cast<uint8_t>(value >> (8 * (i % valueSize)));
  return bytes;
}

struct FillCase {
  uint64_t valueSize;
  uint64_t offset;
  uint64_t size;
};

/// Runs each case through `queue_fill` and `fill_sync`, and checks that the
/// view holds the pattern and every byte outside it is unchanged.
void checkFills(OpenCLDriverMemoryTest &test,
                std::initializer_list<FillCase> cases) {
  constexpr uint64_t bufferSize = 256;
  constexpr uint64_t value = 0x0123456789ABCDEFull;
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(test.memory_alloc_sync(test.ctx, bufferSize, &memory),
            M_DRIVER_STATUS_SUCCESS);
  for (const FillCase &c : cases) {
    for (bool onQueue : {true, false}) {
      SCOPED_TRACE(testing::Message()
                   << "value_size " << c.valueSize << " offset " << c.offset
                   << " size " << c.size << (onQueue ? " queue" : " sync"));
      std::vector<uint8_t> expected = test.pattern(bufferSize, 77);
      test.writeAll(memory, expected);
      M_driver_memory_view view{memory, c.offset, c.size};
      std::vector<uint8_t> result(bufferSize, 0);
      if (onQueue) {
        // The read is enqueued after the fill and only the later synchronize
        // waits, so it sees the fill only if the fill is ordered on the queue.
        M_driver_memory_view all{memory, 0, bufferSize};
        EXPECT_EQ(test.queue_fill(test.queue, &view, value, c.valueSize),
                  M_DRIVER_STATUS_SUCCESS);
        EXPECT_EQ(test.queue_copy_from_device(test.queue, result.data(), &all),
                  M_DRIVER_STATUS_SUCCESS);
        EXPECT_EQ(test.queue_synchronize(test.queue), M_DRIVER_STATUS_SUCCESS);
      } else {
        EXPECT_EQ(test.fill_sync(test.ctx, &view, value, c.valueSize),
                  M_DRIVER_STATUS_SUCCESS);
        result = test.readAll(memory, bufferSize);
      }
      std::vector<uint8_t> pattern = filled(value, c.valueSize, c.size);
      std::copy(pattern.begin(), pattern.end(), expected.begin() + c.offset);
      EXPECT_EQ(result, expected);
    }
  }
  EXPECT_EQ(test.memory_free_sync(test.ctx, memory), M_DRIVER_STATUS_SUCCESS);
}

// A one-byte pattern is aligned at any offset and size, so {1, 3, 13} is
// here and not with the unaligned cases.
TEST_F(OpenCLDriverMemoryTest, AlignedFillsForEveryPatternSize) {
  checkFills(*this,
             {{1, 0, 256}, {1, 3, 13}, {2, 8, 64}, {4, 16, 128}, {8, 24, 200}});
}

// clEnqueueMemFillINTEL needs the destination aligned to the pattern size,
// which the HAL does not promise, so these take the staged-copy path.
TEST_F(OpenCLDriverMemoryTest, UnalignedFillsForEveryPatternSize) {
  checkFills(*this,
             {{2, 3, 10}, {4, 1, 12}, {4, 6, 20}, {8, 5, 24}, {8, 4, 248}});
}

TEST_F(OpenCLDriverMemoryTest, SetMemoryIsAByteFillAtAnyOffset) {
  constexpr uint64_t size = 64;
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(ctx, size, &memory));
  std::vector<uint8_t> expected = pattern(size, 4);
  writeAll(memory, expected);

  M_driver_memory_view queueView{memory, /*offset=*/3, 7};
  EXPECT_SUCCESS(queue_set_memory(queue, &queueView, 0xA5));
  EXPECT_SUCCESS(queue_synchronize(queue));
  std::fill(expected.begin() + 3, expected.begin() + 10, 0xA5);
  M_driver_memory_view syncView{memory, /*offset=*/33, 21};
  EXPECT_SUCCESS(set_memory_sync(ctx, &syncView, 0x3C));
  std::fill(expected.begin() + 33, expected.begin() + 54, 0x3C);
  EXPECT_EQ(readAll(memory, size), expected);

  // A zero-byte view is a no-op, not a runtime error.
  M_driver_memory_view empty{memory, /*offset=*/5, 0};
  EXPECT_SUCCESS(set_memory_sync(ctx, &empty, 0));
  EXPECT_SUCCESS(queue_fill(queue, &empty, 0, 8));
  EXPECT_SUCCESS(copy_to_device_sync(ctx, &empty, expected.data()));
  EXPECT_SUCCESS(queue_synchronize(queue));
  EXPECT_EQ(readAll(memory, size), expected);

  EXPECT_SUCCESS(memory_free_sync(ctx, memory));
}

// Device allocations move the free bytes `memory_info` reports by their
// size; pinned host memory does not, because it is not device memory.
TEST_F(OpenCLDriverMemoryTest, MemoryInfoFreeTracksDeviceAllocations) {
  constexpr uint64_t size = 1 << 20;
  uint64_t before = freeBytes();
  ASSERT_GT(before, size);

  M_driver_memory_t device = nullptr;
  ASSERT_SUCCESS(memory_alloc_sync(ctx, size, &device));
  EXPECT_EQ(freeBytes(), before - size);
  M_driver_memory_t pinned = nullptr;
  ASSERT_SUCCESS(memory_alloc_pinned(ctx, size, &pinned));
  EXPECT_EQ(freeBytes(), before - size);
  M_driver_memory_t async = nullptr;
  ASSERT_SUCCESS(memory_alloc_async(queue, size, &async));
  EXPECT_EQ(freeBytes(), before - 2 * size);

  // Ownership leaves the count with the unwrap and returns with an owning
  // wrap.
  uint64_t address = 0;
  ASSERT_SUCCESS(memory_unwrap(ctx, device, &address));
  EXPECT_EQ(freeBytes(), before - size);
  M_driver_memory_t owner = nullptr;
  ASSERT_SUCCESS(memory_wrap(ctx, address, size, /*owning=*/true, &owner));
  EXPECT_EQ(freeBytes(), before - 2 * size);

  EXPECT_SUCCESS(memory_free_sync(ctx, device));
  EXPECT_EQ(freeBytes(), before - 2 * size);
  EXPECT_SUCCESS(memory_free_sync(ctx, owner));
  EXPECT_SUCCESS(memory_free_pinned(ctx, pinned));
  EXPECT_SUCCESS(memory_free_async(queue, async));
  EXPECT_EQ(freeBytes(), before);
}

// More live bytes than the device has saturates free at 0, without
// underflowing, and free returns once the bytes leave the count.
TEST_F(OpenCLDriverMemoryTest, MemoryInfoFreeSaturatesAtZero) {
  uint64_t free = 0;
  uint64_t total = 0;
  ASSERT_SUCCESS(context_memory_info(ctx, &free, &total));
  // An owning wrap counts its size without allocating, so it can claim more
  // than the device has. The address is never dereferenced.
  static char notUsm;
  M_driver_memory_t huge = nullptr;
  ASSERT_SUCCESS(memory_wrap(ctx, reinterpret_cast<uint64_t>(&notUsm),
                             total + 4096, /*owning=*/true, &huge));
  uint64_t saturatedFree = 1;
  uint64_t saturatedTotal = 0;
  EXPECT_SUCCESS(context_memory_info(ctx, &saturatedFree, &saturatedTotal));
  EXPECT_EQ(saturatedFree, 0u);
  EXPECT_EQ(saturatedTotal, total);

  uint64_t address = 0;
  EXPECT_SUCCESS(memory_unwrap(ctx, huge, &address));
  EXPECT_EQ(freeBytes(), free);
  EXPECT_SUCCESS(memory_free_sync(ctx, huge));
}

// A free the runtime refuses leaves the handle usable and its bytes counted,
// so the caller can retry or recover.
TEST_F(OpenCLDriverMemoryTest, FailedFreeKeepsTheHandleAndItsAccounting) {
  constexpr uint64_t size = 4096;
  uint64_t before = freeBytes();
  // An owning wrap of an address the runtime never allocated makes the free
  // fail inside clMemBlockingFreeINTEL. The extension leaves a non-USM
  // pointer undefined; this relies on PoCL and the Intel runtime returning
  // an error, and another runtime may abort instead.
  static char notUsm;
  uint64_t bogus = reinterpret_cast<uint64_t>(&notUsm);
  M_driver_memory_t memory = nullptr;
  ASSERT_SUCCESS(memory_wrap(ctx, bogus, size, /*owning=*/true, &memory));
  EXPECT_EQ(freeBytes(), before - size);

  for (int attempt = 0; attempt < 2; attempt++) {
    EXPECT_NE(memory_free_sync(ctx, memory), M_DRIVER_STATUS_SUCCESS);
    EXPECT_NE(memory_free_async(queue, memory), M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(freeBytes(), before - size);
    uint64_t address = 0;
    EXPECT_SUCCESS(
        memory_property(memory, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
    EXPECT_EQ(address, bogus);
  }

  uint64_t address = 0;
  EXPECT_SUCCESS(memory_unwrap(ctx, memory, &address));
  EXPECT_EQ(freeBytes(), before);
  EXPECT_SUCCESS(memory_free_sync(ctx, memory));
  EXPECT_EQ(freeBytes(), before);
}

//===----------------------------------------------------------------------===//
// The stubbed entry points
//
// Each checks its handles (`BAD_*`) and out-pointers (`INVALID_ARG`), then
// returns `M_DRIVER_STATUS_UNIMPLEMENTED`. When a later milestone implements
// one, the matching line below moves from `UNIMPLEMENTED` to a real test.
//===----------------------------------------------------------------------===//

struct OpenCLDriverStubTest : OpenCLDriverPluginTest {
  M_driver_context_t ctx = fakeHandle<M_driver_context_t>();
  M_driver_memory_t mem = fakeHandle<M_driver_memory_t>();
  M_driver_queue_t queue = fakeHandle<M_driver_queue_t>();
  M_driver_function_t func = fakeHandle<M_driver_function_t>();
  M_driver_runtime_bundle_t bundle = fakeHandle<M_driver_runtime_bundle_t>();

  M_driver_memory_view view{mem, 0, 64};
  M_driver_memory_view nullMemoryView{nullptr, 0, 64};
  char host[64] = {};

  M_driver_memory_t memOut = nullptr;
  uint64_t u64Out = 0;
};

TEST_F(OpenCLDriverStubTest, EveryStubIsUnimplementedForValidArguments) {
  constexpr M_driver_status_t U = M_DRIVER_STATUS_UNIMPLEMENTED;

  EXPECT_STATUS(U, copy_inter_device_sync(ctx, &view, &view, ctx));
  EXPECT_STATUS(U, queue_copy_inter_device(queue, &view, &view, ctx));

  EXPECT_STATUS(U, function_set_attribute(ctx, func, 0, 0));
}

// A handle check fires before an out-pointer check, so a call with both null
// reports the handle.
TEST_F(OpenCLDriverStubTest, StubsRejectNullHandles) {
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                copy_inter_device_sync(ctx, &view, &view, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                queue_copy_inter_device(queue, &view, &view, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_FUNCTION,
                function_set_attribute(ctx, nullptr, 0, 0));
}

TEST_F(OpenCLDriverStubTest, StubsRejectNullViews) {
  constexpr M_driver_status_t M = M_DRIVER_STATUS_BAD_MEMORY;

  EXPECT_STATUS(M, copy_inter_device_sync(ctx, nullptr, &view, ctx));
  EXPECT_STATUS(M, queue_copy_inter_device(queue, &view, nullptr, ctx));
}

//===----------------------------------------------------------------------===//
// Bundles, functions and launches: argument checks
//
// Every check here fires before the plugin touches a handle, so these run on
// any host with the stub fixture's fake handles.
//===----------------------------------------------------------------------===//

struct OpenCLDriverKernelCheckTest : OpenCLDriverStubTest {
  M_driver_function_t funcOut = nullptr;
  M_driver_runtime_bundle_t bundleOut = nullptr;
  M_driver_static_bundle staticBundle{};
  M_driver_queue_execute_config_t config{};
  uint64_t value = 0;
  void *args[1] = {&value};
  uint64_t argSizes[1] = {sizeof(value)};
};

TEST_F(OpenCLDriverKernelCheckTest, KernelCallsRejectNullHandles) {
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                bundle_load(nullptr, &staticBundle, nullptr, &bundleOut));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE,
                bundle_load(ctx, nullptr, nullptr, &bundleOut));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE,
                bundle_load(ctx, nullptr, nullptr, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, bundle_unload(nullptr, bundle));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE, bundle_unload(ctx, nullptr));

  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT,
                function_load(nullptr, bundle, "kernel", 6, &funcOut));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_BUNDLE,
                function_load(ctx, nullptr, "kernel", 6, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_CONTEXT, function_unload(nullptr, func));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_FUNCTION, function_unload(ctx, nullptr));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_FUNCTION,
                function_property(ctx, nullptr, nullptr, nullptr));

  EXPECT_STATUS(M_DRIVER_STATUS_BAD_QUEUE,
                queue_execute(nullptr, func, &config, nullptr, nullptr, 0));
  EXPECT_STATUS(M_DRIVER_STATUS_BAD_FUNCTION,
                queue_execute(queue, nullptr, &config, nullptr, nullptr, 0));
  EXPECT_EQ(funcOut, nullptr);
  EXPECT_EQ(bundleOut, nullptr);
}

TEST_F(OpenCLDriverKernelCheckTest, KernelCallsRejectNullOutPointers) {
  constexpr M_driver_status_t I = M_DRIVER_STATUS_INVALID_ARG;
  EXPECT_STATUS(I, bundle_load(ctx, &staticBundle, nullptr, nullptr));
  EXPECT_STATUS(I, function_load(ctx, bundle, nullptr, 0, &funcOut));
  EXPECT_STATUS(I, function_load(ctx, bundle, "kernel", 6, nullptr));
  EXPECT_STATUS(I, function_property(ctx, func, nullptr, &u64Out));
  EXPECT_STATUS(I, function_property(ctx, func,
                                     M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE,
                                     nullptr));
}

// The plan's order: the config, then the argument arrays and every
// `args[i]`, then the mode, then the unsupported launch features. Each case
// sets two faults and expects the earlier one.
TEST_F(OpenCLDriverKernelCheckTest, ExecuteChecksArgumentsInOrder) {
  constexpr M_driver_status_t I = M_DRIVER_STATUS_INVALID_ARG;
  EXPECT_STATUS(I, queue_execute(queue, func, nullptr, args, argSizes, 1));
  EXPECT_STATUS(I, queue_execute(queue, func, &config, nullptr, argSizes, 1));
  EXPECT_STATUS(I, queue_execute(queue, func, &config, args, nullptr, 1));
  void *nullStorage[2] = {&value, nullptr};
  uint64_t twoSizes[2] = {8, 8};
  EXPECT_STATUS(I,
                queue_execute(queue, func, &config, nullStorage, twoSizes, 2));

  M_driver_queue_execute_config_t npuConfig{};
  npuConfig.mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU;
  EXPECT_STATUS(
      I, queue_execute(queue, func, &npuConfig, nullStorage, twoSizes, 2));
  npuConfig.config.gpu.shared_mem_bytes = 16;
  EXPECT_STATUS(M_DRIVER_STATUS_EXECUTE_MODE_NOT_SUPPORTED,
                queue_execute(queue, func, &npuConfig, nullptr, nullptr, 0));

  // An out-of-range enum is UB to form in C++, so write its raw bits.
  M_driver_queue_execute_config_t badModeConfig{};
  int badMode = 7;
  std::memcpy(&badModeConfig.mode, &badMode, sizeof(badMode));
  badModeConfig.config.gpu.shared_mem_bytes = 16;
  EXPECT_STATUS(
      I, queue_execute(queue, func, &badModeConfig, nullptr, nullptr, 0));

  M_driver_queue_execute_config_t sharedConfig{};
  sharedConfig.config.gpu.shared_mem_bytes = 16;
  EXPECT_STATUS(M_DRIVER_STATUS_UNSUPPORTED,
                queue_execute(queue, func, &sharedConfig, nullptr, nullptr, 0));
  M_driver_queue_execute_config_t attributeConfig{};
  attributeConfig.config.gpu.num_attributes = 1;
  EXPECT_STATUS(
      M_DRIVER_STATUS_UNSUPPORTED,
      queue_execute(queue, func, &attributeConfig, nullptr, nullptr, 0));
}

//===----------------------------------------------------------------------===//
// Bundles, functions and launches on a device
//===----------------------------------------------------------------------===//

/// The bytes of the SPIR-V file `envVar` names; BUILD.bazel points it at a
/// `spirv_fixture` output in the runfiles.
std::vector<char> readSpirvFixture(const char *envVar) {
  const char *path = std::getenv(envVar);
  if (path == nullptr || path[0] == '\0')
    return {};
  std::ifstream file(path, std::ios::binary);
  return std::vector<char>(std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>());
}

/// The vadd fixture's inputs and result.
float vaddA(size_t i) { return static_cast<float>(i + 1); }
float vaddB(size_t i) { return static_cast<float>(2 * (i + 1)); }
constexpr float kPoison = -1.0f;
constexpr uint64_t kVaddLength = 1000;
constexpr uint32_t kVaddGrid = 32;
constexpr uint32_t kVaddBlock = 32;

struct OpenCLDriverKernelTest : OpenCLDriverMemoryTest {
  struct DeviceBuffer {
    M_driver_memory_t memory = nullptr;
    void *address = nullptr;
  };

  void SetUp() override {
    OpenCLDriverMemoryTest::SetUp();
    if (HasFatalFailure() || IsSkipped())
      return;
    vaddSpirv = readSpirvFixture("OPENCL_SPIRV_VADD");
    ASSERT_FALSE(vaddSpirv.empty())
        << "OPENCL_SPIRV_VADD names no readable SPIR-V file";
  }

  void TearDown() override {
    for (M_driver_memory_t memory : allocations)
      EXPECT_SUCCESS(memory_free_sync(ctx, memory));
    allocations.clear();
    if (function != nullptr)
      EXPECT_SUCCESS(function_unload(ctx, function));
    function = nullptr;
    if (bundle != nullptr)
      EXPECT_SUCCESS(bundle_unload(ctx, bundle));
    bundle = nullptr;
    OpenCLDriverMemoryTest::TearDown();
  }

  /// The HAL sends "object" for every plugin's code.
  M_driver_status_t loadBundle(const char *data, size_t size,
                               M_driver_runtime_bundle_t *out) {
    M_driver_static_bundle staticBundle{{data, size}, "object", 6};
    return bundle_load(ctx, &staticBundle, nullptr, out);
  }

  void loadVadd() {
    ASSERT_SUCCESS(loadBundle(vaddSpirv.data(), vaddSpirv.size(), &bundle));
    ASSERT_SUCCESS(function_load(ctx, bundle, "vadd", 4, &function));
  }

  DeviceBuffer allocFloats(uint64_t count) {
    DeviceBuffer buffer;
    EXPECT_SUCCESS(
        memory_alloc_sync(ctx, count * sizeof(float), &buffer.memory));
    if (buffer.memory == nullptr)
      return buffer;
    allocations.push_back(buffer.memory);
    uint64_t address = 0;
    EXPECT_SUCCESS(memory_property(buffer.memory,
                                   M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
    buffer.address = reinterpret_cast<void *>(address);
    return buffer;
  }

  void upload(const DeviceBuffer &buffer, const std::vector<float> &values) {
    M_driver_memory_view all{buffer.memory, 0, values.size() * sizeof(float)};
    EXPECT_SUCCESS(copy_to_device_sync(ctx, &all, values.data()));
  }

  std::vector<float> download(const DeviceBuffer &buffer, uint64_t count) {
    std::vector<float> values(count, 0.0f);
    M_driver_memory_view all{buffer.memory, 0, count * sizeof(float)};
    EXPECT_SUCCESS(copy_from_device_sync(ctx, values.data(), &all));
    return values;
  }

  static std::vector<float> filled(uint64_t count, float (*value)(size_t)) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; i++)
      values[i] = value(i);
    return values;
  }

  static M_driver_queue_execute_config_t gpuConfig(uint32_t grid,
                                                   uint32_t block) {
    M_driver_queue_execute_config_t config{};
    config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
    config.config.gpu.grid = {grid, 1, 1};
    config.config.gpu.block = {block, 1, 1};
    return config;
  }

  /// One vadd launch's arguments, in the HAL's layout: `args[i]` points at
  /// the value of argument i.
  struct VaddArgs {
    VaddArgs(void *a, void *b, void *c, uint64_t n) : a(a), b(b), c(c), n(n) {}
    void *a;
    void *b;
    void *c;
    uint64_t n;
    void *args[4] = {&a, &b, &c, &n};
    uint64_t sizes[4] = {sizeof(void *), sizeof(void *), sizeof(void *),
                         sizeof(uint64_t)};
  };

  std::vector<char> vaddSpirv;
  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t function = nullptr;
  std::vector<M_driver_memory_t> allocations;
};

TEST_F(OpenCLDriverKernelTest, BundleAndFunctionLoadAndUnload) {
  loadVadd();
  ASSERT_NE(bundle, nullptr);
  ASSERT_NE(function, nullptr);

  // The module the function came from; see M_driver_function.cpp.
  uint64_t handle = 0;
  EXPECT_SUCCESS(function_property(
      ctx, function, M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE, &handle));
  EXPECT_NE(handle, 0u);
  EXPECT_STATUS(M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME,
                function_property(ctx, function, "no_such_property", &handle));

  // A function outlives an explicit unload of a second one from the same
  // bundle, and two loads of one name are distinct.
  M_driver_function_t second = nullptr;
  ASSERT_SUCCESS(function_load(ctx, bundle, "vadd", 4, &second));
  EXPECT_NE(second, function);
  EXPECT_SUCCESS(function_unload(ctx, second));
}

// "native_handle" is "the module the function was loaded from", so two
// functions of one bundle share it, and it is the bundle's `cl_program`.
TEST_F(OpenCLDriverKernelTest, NativeHandleIsTheBundlesProgram) {
  loadVadd();
  M_driver_function_t second = nullptr;
  ASSERT_SUCCESS(function_load(ctx, bundle, "vadd", 4, &second));

  uint64_t first = 0;
  uint64_t other = 0;
  EXPECT_SUCCESS(function_property(
      ctx, function, M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE, &first));
  EXPECT_SUCCESS(function_property(
      ctx, second, M_DRIVER_FUNCTION_PROPERTY_NATIVE_HANDLE, &other));
  EXPECT_EQ(first, other);
  EXPECT_EQ(first, reinterpret_cast<uint64_t>(bundle->program));
  EXPECT_NE(reinterpret_cast<cl_kernel>(first), function->kernel);
  EXPECT_SUCCESS(function_unload(ctx, second));
}

// The name is a byte range, not a C string: bytes past the length are not
// part of it.
TEST_F(OpenCLDriverKernelTest, FunctionNameIsReadByLength) {
  ASSERT_SUCCESS(loadBundle(vaddSpirv.data(), vaddSpirv.size(), &bundle));
  const char padded[] = {'v', 'a', 'd', 'd', 'X', 'Y'};
  ASSERT_SUCCESS(function_load(ctx, bundle, padded, 4, &function));
}

TEST_F(OpenCLDriverKernelTest, UnknownFunctionNameIsRejected) {
  ASSERT_SUCCESS(loadBundle(vaddSpirv.data(), vaddSpirv.size(), &bundle));
  M_driver_function_t out = nullptr;
  EXPECT_STATUS(M_DRIVER_STATUS_UNKNOWN_SYMBOL,
                function_load(ctx, bundle, "vad", 3, &out));
  EXPECT_STATUS(M_DRIVER_STATUS_UNKNOWN_SYMBOL,
                function_load(ctx, bundle, "vaddd", 5, &out));
  EXPECT_STATUS(M_DRIVER_STATUS_UNKNOWN_SYMBOL,
                function_load(ctx, bundle, "", 0, &out));
  EXPECT_EQ(out, nullptr);
}

// "M_DRIVER_STATUS_INCOMPATIBLE if the file_type for this bundle is not
// supported by this plugin". The type string is always "object", so the
// magic decides.
TEST_F(OpenCLDriverKernelTest, BundleWithoutTheSpirvMagicIsIncompatible) {
  std::vector<char> notSpirv = vaddSpirv;
  notSpirv[0] ^= 0x5a;
  M_driver_runtime_bundle_t out = nullptr;
  EXPECT_STATUS(M_DRIVER_STATUS_INCOMPATIBLE,
                loadBundle(notSpirv.data(), notSpirv.size(), &out));
  EXPECT_STATUS(M_DRIVER_STATUS_INCOMPATIBLE, loadBundle(nullptr, 0, &out));
  EXPECT_EQ(out, nullptr);
}

TEST_F(OpenCLDriverKernelTest, TruncatedBundleIsRejected) {
  M_driver_runtime_bundle_t out = nullptr;
  for (size_t size : {size_t{3}, size_t{20}, vaddSpirv.size() / 2,
                      (vaddSpirv.size() / 2) & ~size_t{3}, vaddSpirv.size() - 4,
                      vaddSpirv.size() - 1}) {
    M_driver_status_t status = loadBundle(vaddSpirv.data(), size, &out);
    EXPECT_NE(status, M_DRIVER_STATUS_SUCCESS) << "size " << size;
    if (size >= 4)
      EXPECT_EQ(status, M_DRIVER_STATUS_BAD_BUNDLE) << "size " << size;
  }
  EXPECT_EQ(out, nullptr);
}

// Pointer arguments are 64-bit USM addresses, so a module with 32-bit
// pointers is refused before it reaches the runtime.
TEST_F(OpenCLDriverKernelTest, Physical32BundleIsIncompatible) {
  constexpr uint32_t kOpMemoryModelFirstWord = 3u << 16 | 14;
  constexpr uint32_t kAddressingModelPhysical32 = 1;
  std::vector<char> patched = vaddSpirv;
  bool found = false;
  for (size_t offset = 20; offset + 8 <= patched.size(); offset += 4) {
    uint32_t word;
    std::memcpy(&word, patched.data() + offset, sizeof(word));
    if (word != kOpMemoryModelFirstWord)
      continue;
    std::memcpy(patched.data() + offset + 4, &kAddressingModelPhysical32,
                sizeof(kAddressingModelPhysical32));
    found = true;
    break;
  }
  ASSERT_TRUE(found) << "vadd.spv has no OpMemoryModel";
  M_driver_runtime_bundle_t out = nullptr;
  EXPECT_STATUS(M_DRIVER_STATUS_INCOMPATIBLE,
                loadBundle(patched.data(), patched.size(), &out));
  EXPECT_EQ(out, nullptr);
}

// The CUDA plugin test's VecAdd, on the vadd fixture: every element
// of a poisoned output is written with the sum.
TEST_F(OpenCLDriverKernelTest, VectorAddWritesEveryElement) {
  loadVadd();
  DeviceBuffer a = allocFloats(kVaddLength);
  DeviceBuffer b = allocFloats(kVaddLength);
  DeviceBuffer c = allocFloats(kVaddLength);
  ASSERT_FALSE(HasFailure());
  upload(a, filled(kVaddLength, vaddA));
  upload(b, filled(kVaddLength, vaddB));
  upload(c, std::vector<float>(kVaddLength, kPoison));

  VaddArgs args(a.address, b.address, c.address, kVaddLength);
  M_driver_queue_execute_config_t config = gpuConfig(kVaddGrid, kVaddBlock);
  ASSERT_SUCCESS(
      queue_execute(queue, function, &config, args.args, args.sizes, 4));
  ASSERT_SUCCESS(queue_synchronize(queue));

  std::vector<float> result = download(c, kVaddLength);
  for (size_t i = 0; i < kVaddLength; i++)
    ASSERT_EQ(result[i], vaddA(i) + vaddB(i)) << "element " << i;
}

// A pointer argument may point inside an allocation, and the elements the
// shorter launch does not cover keep their poison.
TEST_F(OpenCLDriverKernelTest, VectorAddTakesAnInteriorPointer) {
  constexpr uint64_t offset = 5;
  loadVadd();
  DeviceBuffer a = allocFloats(kVaddLength);
  DeviceBuffer b = allocFloats(kVaddLength);
  DeviceBuffer c = allocFloats(kVaddLength);
  ASSERT_FALSE(HasFailure());
  upload(a, filled(kVaddLength, vaddA));
  upload(b, filled(kVaddLength, vaddB));
  upload(c, std::vector<float>(kVaddLength, kPoison));

  VaddArgs args(static_cast<float *>(a.address) + offset, b.address, c.address,
                kVaddLength - offset);
  M_driver_queue_execute_config_t config = gpuConfig(kVaddGrid, kVaddBlock);
  ASSERT_SUCCESS(
      queue_execute(queue, function, &config, args.args, args.sizes, 4));
  ASSERT_SUCCESS(queue_synchronize(queue));

  std::vector<float> result = download(c, kVaddLength);
  for (size_t i = 0; i < kVaddLength; i++) {
    float expected =
        i < kVaddLength - offset ? vaddA(i + offset) + vaddB(i) : kPoison;
    ASSERT_EQ(result[i], expected) << "element " << i;
  }
}

// A null pointer value is a legal argument; with n = 0 the kernel never
// dereferences it.
TEST_F(OpenCLDriverKernelTest, NullPointerArgumentsBindForAnUnusedLaunch) {
  loadVadd();
  VaddArgs args(nullptr, nullptr, nullptr, 0);
  M_driver_queue_execute_config_t config = gpuConfig(kVaddGrid, kVaddBlock);
  ASSERT_SUCCESS(
      queue_execute(queue, function, &config, args.args, args.sizes, 4));
  ASSERT_SUCCESS(queue_synchronize(queue));
}

// A struct argument is bound as the bytes the HAL hands over, laid out as
// SpirvReflect sizes it; a size that disagrees is refused before binding.
TEST_F(OpenCLDriverKernelTest, StructArgumentIsPassedByValue) {
  // TODO(opencl): remove once aggregate kernel parameters are passed
  // `byval`. The Intel CPU runtime's compiler crashes on a direct aggregate
  // parameter whose second or later member is read (docs/spirv.md).
  if (deviceArch() == "intel-cpu")
    GTEST_SKIP() << "the Intel CPU runtime cannot compile direct aggregate "
                    "kernel parameters";
  std::vector<char> spirv = readSpirvFixture("OPENCL_SPIRV_STRUCT_ARG");
  ASSERT_FALSE(spirv.empty())
      << "OPENCL_SPIRV_STRUCT_ARG names no readable SPIR-V file";
  ASSERT_SUCCESS(loadBundle(spirv.data(), spirv.size(), &bundle));
  ASSERT_SUCCESS(function_load(ctx, bundle, "struct_pair", 11, &function));
  ASSERT_FALSE(function->params[1].holdsPointer);

  DeviceBuffer out = allocFloats(2);
  ASSERT_FALSE(HasFailure());
  upload(out, {kPoison, kPoison});

  struct Pair {
    float x;
    float y;
  } pair{1.5f, -2.25f};
  void *address = out.address;
  void *args[2] = {&address, &pair};
  uint64_t sizes[2] = {sizeof(address), sizeof(pair)};
  M_driver_queue_execute_config_t config = gpuConfig(1, 1);

  uint64_t shortSizes[2] = {sizeof(address), sizeof(float)};
  EXPECT_STATUS(M_DRIVER_STATUS_INVALID_ARG,
                queue_execute(queue, function, &config, args, shortSizes, 2));

  ASSERT_SUCCESS(queue_execute(queue, function, &config, args, sizes, 2));
  ASSERT_SUCCESS(queue_synchronize(queue));
  std::vector<float> result = download(out, 2);
  EXPECT_EQ(result[0], pair.x);
  EXPECT_EQ(result[1], pair.y);
}

// A struct holding a USM pointer: the kernel stores through the pointer it
// reads out of the struct, which needs the indirect-access exec info the
// driver sets at load.
TEST_F(OpenCLDriverKernelTest, StructHoldingAPointerIsPassedByValue) {
  // TODO(opencl): remove once aggregate kernel parameters are passed
  // `byval`. The Intel CPU runtime's compiler crashes on a direct aggregate
  // parameter whose second or later member is read (docs/spirv.md).
  if (deviceArch() == "intel-cpu")
    GTEST_SKIP() << "the Intel CPU runtime cannot compile direct aggregate "
                    "kernel parameters";
  std::vector<char> spirv = readSpirvFixture("OPENCL_SPIRV_STRUCT_ARG");
  ASSERT_FALSE(spirv.empty())
      << "OPENCL_SPIRV_STRUCT_ARG names no readable SPIR-V file";
  ASSERT_SUCCESS(loadBundle(spirv.data(), spirv.size(), &bundle));
  ASSERT_SUCCESS(function_load(ctx, bundle, "struct_ptr", 10, &function));
  ASSERT_TRUE(function->params[0].holdsPointer);

  DeviceBuffer out = allocFloats(1);
  ASSERT_FALSE(HasFailure());
  upload(out, {kPoison});

  struct Holder {
    int32_t value;
    void *pointer;
  } holder{0x1234567, out.address};
  static_assert(sizeof(Holder) == 16, "natural layout pads the pointer to 8");
  void *args[1] = {&holder};
  uint64_t sizes[1] = {sizeof(holder)};
  M_driver_queue_execute_config_t config = gpuConfig(1, 1);
  ASSERT_SUCCESS(queue_execute(queue, function, &config, args, sizes, 1));
  ASSERT_SUCCESS(queue_synchronize(queue));

  std::vector<float> result = download(out, 1);
  int32_t stored;
  std::memcpy(&stored, result.data(), sizeof(stored));
  EXPECT_EQ(stored, holder.value);
}

// Each malformed launch is refused before anything is bound or enqueued,
// and a correct launch afterwards still runs.
TEST_F(OpenCLDriverKernelTest, MalformedLaunchesAreRejected) {
  constexpr M_driver_status_t I = M_DRIVER_STATUS_INVALID_ARG;
  loadVadd();
  DeviceBuffer a = allocFloats(kVaddLength);
  DeviceBuffer b = allocFloats(kVaddLength);
  DeviceBuffer c = allocFloats(kVaddLength);
  ASSERT_FALSE(HasFailure());
  upload(c, std::vector<float>(kVaddLength, kPoison));
  M_driver_queue_execute_config_t config = gpuConfig(kVaddGrid, kVaddBlock);

  VaddArgs args(a.address, b.address, c.address, kVaddLength);
  EXPECT_STATUS(
      I, queue_execute(queue, function, &config, args.args, args.sizes, 3));
  // Five real entries, so the null scan stays in bounds and only the count
  // check can fire.
  uint64_t extra = 0;
  void *fiveArgs[5] = {args.args[0], args.args[1], args.args[2], args.args[3],
                       &extra};
  uint64_t fiveSizes[5] = {8, 8, 8, 8, 8};
  EXPECT_STATUS(
      I, queue_execute(queue, function, &config, fiveArgs, fiveSizes, 5));
  EXPECT_STATUS(
      I, queue_execute(queue, function, &config, args.args, args.sizes, 0));

  VaddArgs wrongPointerSize(a.address, b.address, c.address, kVaddLength);
  wrongPointerSize.sizes[1] = 4;
  EXPECT_STATUS(I,
                queue_execute(queue, function, &config, wrongPointerSize.args,
                              wrongPointerSize.sizes, 4));

  VaddArgs wrongValueSize(a.address, b.address, c.address, kVaddLength);
  wrongValueSize.sizes[3] = 4;
  EXPECT_STATUS(I, queue_execute(queue, function, &config, wrongValueSize.args,
                                 wrongValueSize.sizes, 4));

  EXPECT_STATUS(
      I, queue_execute(queue, function, &config, nullptr, args.sizes, 4));
  EXPECT_STATUS(I,
                queue_execute(queue, function, &config, args.args, nullptr, 4));

  VaddArgs nullStorage(a.address, b.address, c.address, kVaddLength);
  nullStorage.args[2] = nullptr;
  EXPECT_STATUS(I, queue_execute(queue, function, &config, nullStorage.args,
                                 nullStorage.sizes, 4));

  M_driver_queue_execute_config_t shared = config;
  shared.config.gpu.shared_mem_bytes = 1024;
  EXPECT_STATUS(
      M_DRIVER_STATUS_UNSUPPORTED,
      queue_execute(queue, function, &shared, args.args, args.sizes, 4));

  M_driver_queue_execute_config_t npu = config;
  npu.mode = M_DRIVER_QUEUE_EXECUTE_MODE_NPU;
  EXPECT_STATUS(M_DRIVER_STATUS_EXECUTE_MODE_NOT_SUPPORTED,
                queue_execute(queue, function, &npu, args.args, args.sizes, 4));

  ASSERT_SUCCESS(queue_synchronize(queue));
  std::vector<float> untouched = download(c, kVaddLength);
  for (size_t i = 0; i < kVaddLength; i++)
    ASSERT_EQ(untouched[i], kPoison) << "a rejected launch ran, element " << i;

  upload(a, filled(kVaddLength, vaddA));
  upload(b, filled(kVaddLength, vaddB));
  ASSERT_SUCCESS(
      queue_execute(queue, function, &config, args.args, args.sizes, 4));
  ASSERT_SUCCESS(queue_synchronize(queue));
  std::vector<float> result = download(c, kVaddLength);
  for (size_t i = 0; i < kVaddLength; i++)
    ASSERT_EQ(result[i], vaddA(i) + vaddB(i)) << "element " << i;
}

// Generic pointers, a helper that takes one and a program-scope table: the
// shapes the compiler emits for Mojo device code.
TEST_F(OpenCLDriverKernelTest, GenericPointerKernelLoadsAndRuns) {
  std::vector<char> spirv = readSpirvFixture("OPENCL_SPIRV_GENERIC_TABLE");
  ASSERT_FALSE(spirv.empty())
      << "OPENCL_SPIRV_GENERIC_TABLE names no readable SPIR-V file";
  ASSERT_SUCCESS(loadBundle(spirv.data(), spirv.size(), &bundle));
  ASSERT_SUCCESS(function_load(ctx, bundle, "gentab", 6, &function));

  DeviceBuffer in = allocFloats(kVaddLength);
  DeviceBuffer out = allocFloats(kVaddLength);
  ASSERT_FALSE(HasFailure());
  upload(in, filled(kVaddLength, vaddA));
  upload(out, std::vector<float>(kVaddLength, kPoison));

  void *inAddress = in.address;
  void *outAddress = out.address;
  uint64_t n = kVaddLength;
  void *args[3] = {&inAddress, &outAddress, &n};
  uint64_t sizes[3] = {sizeof(void *), sizeof(void *), sizeof(n)};
  M_driver_queue_execute_config_t config = gpuConfig(kVaddGrid, kVaddBlock);
  ASSERT_SUCCESS(queue_execute(queue, function, &config, args, sizes, 3));
  ASSERT_SUCCESS(queue_synchronize(queue));

  // The table holds k + 1 at index k.
  std::vector<float> result = download(out, kVaddLength);
  for (size_t i = 0; i < kVaddLength; i++)
    ASSERT_EQ(result[i], vaddA(i) * static_cast<float>(i % 8 + 1))
        << "element " << i;
}

// Binding mutates the one `cl_kernel` both queues share. Each thread checks
// its own output on every round, so a launch that ran with the other
// thread's arguments leaves poison or the other thread's sums behind. A
// barrier before each round makes both threads bind at the same time.
TEST_F(OpenCLDriverKernelTest, TwoThreadsLaunchOneFunctionOnTwoQueues) {
  constexpr int kThreads = 2;
  constexpr int kRounds = 200;
  loadVadd();
  M_driver_queue_t queues[kThreads] = {queue, nullptr};
  ASSERT_SUCCESS(queue_create(ctx, &queues[1]));

  DeviceBuffer a[kThreads], b[kThreads], c[kThreads];
  std::vector<float> inA[kThreads], inB[kThreads];
  for (int t = 0; t < kThreads; t++) {
    a[t] = allocFloats(kVaddLength);
    b[t] = allocFloats(kVaddLength);
    c[t] = allocFloats(kVaddLength);
    inA[t].resize(kVaddLength);
    inB[t].resize(kVaddLength);
    for (size_t i = 0; i < kVaddLength; i++) {
      inA[t][i] = vaddA(i) * static_cast<float>(t + 1);
      inB[t][i] = vaddB(i) * static_cast<float>(10 * (t + 1));
    }
    upload(a[t], inA[t]);
    upload(b[t], inB[t]);
  }
  ASSERT_FALSE(HasFailure());

  M_driver_status_t firstError[kThreads] = {};
  size_t mismatches[kThreads] = {};
  // Arrivals only grow, so round r waits for 2 * (r + 1) of them. A thread
  // that fails sets `stop` so the other never waits for it.
  std::atomic<int> arrived{0};
  std::atomic<bool> stop{false};
  auto barrier = [&](int round) {
    arrived.fetch_add(1);
    while (arrived.load() < kThreads * (round + 1) && !stop.load())
      std::this_thread::yield();
  };
  auto worker = [&](int t) {
    M_driver_queue_t q = queues[t];
    std::vector<float> poison(kVaddLength, kPoison);
    std::vector<float> result(kVaddLength);
    M_driver_memory_view cView{c[t].memory, 0, kVaddLength * sizeof(float)};
    VaddArgs args(a[t].address, b[t].address, c[t].address, kVaddLength);
    M_driver_queue_execute_config_t config = gpuConfig(kVaddGrid, kVaddBlock);
    for (int round = 0; round < kRounds; round++) {
      M_driver_status_t status = queue_copy_to_device(q, &cView, poison.data());
      barrier(round);
      if (status == M_DRIVER_STATUS_SUCCESS)
        status = queue_execute(q, function, &config, args.args, args.sizes, 4);
      if (status == M_DRIVER_STATUS_SUCCESS)
        status = queue_copy_from_device(q, result.data(), &cView);
      if (status == M_DRIVER_STATUS_SUCCESS)
        status = queue_synchronize(q);
      if (status != M_DRIVER_STATUS_SUCCESS) {
        firstError[t] = status;
        stop.store(true);
        return;
      }
      for (size_t i = 0; i < kVaddLength; i++)
        if (result[i] != inA[t][i] + inB[t][i])
          mismatches[t]++;
    }
  };
  std::thread other(worker, 1);
  worker(0);
  other.join();

  for (int t = 0; t < kThreads; t++) {
    EXPECT_SUCCESS(firstError[t]);
    EXPECT_EQ(mismatches[t], 0u) << "thread " << t;
  }
  EXPECT_SUCCESS(queue_destroy(ctx, queues[1]));
}

} // namespace
