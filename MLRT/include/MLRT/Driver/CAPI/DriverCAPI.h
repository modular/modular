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
// The MAX driver's C interface, for consumers that cannot include the C++
// headers and reach the driver through a C ABI instead.
//
// This is the C-side mirror of the Python bindings in
// `max/python/max/_core/driver.pyi`: the same devices, streams, events,
// buffers, peer-access queries and pointer-level copies, with the same
// semantics, so a non-Python consumer can drive the same hardware through the
// same objects MAX itself uses.
//
// Design rules:
//
//  * Every entry point that can fail returns `M_DriverStatus`, the destroy
//    calls included. The queries that return a size report failure as 0 with
//    a message, and the version and the accelerator count never fail.
//    `M_DRIVER_OK` is success; anything else is a failure, and
//    `M_DriverLastErrorMessage` returns the message. No exception crosses the
//    boundary, because the library is built without exceptions, and no argument
//    is used before it is checked, so a bad argument is a status, not a crash.
//    That includes two handles from different backends, such as a CPU device
//    waited on from a CUDA stream, which is `M_DRIVER_INVALID_ARGUMENT`
//    wherever a call takes two.
//  * Handles are refcounted and owned by the caller. Every `...Create`,
//    `...From...` or `...Allocate` returns a handle the caller must destroy
//    with the matching `M_Driver...Destroy`, which refuses a null handle with
//    `M_DRIVER_INVALID_ARGUMENT`. A `const` handle argument never transfers
//    ownership and never destroys.
//  * Handles may be used from any thread, and the driver makes its own device
//    context current around each operation. Two threads must not act on the
//    same event at once, because recording an event on one thread while
//    another queries or waits on it races inside the backends. Callers need
//    not bind a context before calling in, but they may bind one with
//    `M_DriverDeviceBindToCurrentThread` for foreign code that expects the
//    device current on the calling thread, such as a transport registering
//    device memory.
//  * Byte sizes are `uint64_t` and always in bytes. Addresses and foreign
//    objects are `void *`, which says that the value is an identity to hand
//    around and not something to read through on the host. The entry points
//    that adopt an existing object by address say so, and an address that did
//    not come from this interface or from MAX is undefined behavior.
//  * Device memory crosses this interface as a buffer view, a buffer handle
//    plus a byte range, and not as an address, because some backends have no
//    device address to give.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_DRIVER_CAPI_DRIVERCAPI_H
#define MLRT_DRIVER_CAPI_DRIVERCAPI_H

#include "Support/SymbolExport.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Every entry point is exported from the driver's C shared library
// (//MLRT:Driver/CAPIShim), which is built with `-fvisibility=hidden`. Nothing
// inside the library references them, so without an export attribute the
// linker drops the definitions and a consumer that loads the library at run
// time sees an empty one. This is the visibility half of
// `MODULAR_DRIVER_EXPORT`; the `extern "C"` half is the block above.
#define M_DRIVER_API DRIVER_VISIBILITY_EXPORT

// In C++, gives an enum that callers pass in an `int` underlying type. A caller
// built against a newer header can pass a value this library does not name,
// and without a fixed type such a value can fall outside the C++ enum's range,
// which is undefined behavior. The C compilers MAX supports give these enums an
// `int`-sized type already, so the size is the same in both languages.
#ifdef __cplusplus
#define M_DRIVER_ENUM_BASE : int
#else
#define M_DRIVER_ENUM_BASE
#endif

//===----------------------------------------------------------------------===//
// Version
//===----------------------------------------------------------------------===//

/// The version of this interface, in three parts. The major number changes
/// when an existing declaration is removed or changes shape or meaning. The
/// minor number grows when anything is added, whether an entry point, a status
/// value or an enum value. The patch number grows for a fix that changes no
/// declaration, so a consumer can tell two libraries with the same surface
/// apart. A consumer built against an older minor keeps working against a newer
/// library with the same major, but it can receive a status or enum value it
/// does not know, so it treats an unknown status as a failure and an unknown
/// enum value as unsupported rather than ignoring it.
#define M_DRIVER_CAPI_VERSION_MAJOR 2
#define M_DRIVER_CAPI_VERSION_MINOR 4
#define M_DRIVER_CAPI_VERSION_PATCH 0

/// Returns the interface version the library implements, packed as
/// `(major << 24) | (minor << 16) | patch`. A consumer that resolves the entry
/// points at run time resolves this one first, and then requires the major it
/// was built against and a minor at least as large as the one it was built
/// against before resolving anything else. Never fails.
M_DRIVER_API uint32_t M_DriverCApiVersion(void);

//===----------------------------------------------------------------------===//
// Status
//===----------------------------------------------------------------------===//

/// Status returned by the entry points in this header. `M_DRIVER_OK` is
/// success and the rest are failures. The codes say what kind of failure it
/// was and not whether a retry can help, because a capability gap this layer
/// cannot tell from a driver failure comes back as `M_DRIVER_RUNTIME_ERROR`
/// and an allocation that failed for any reason as `M_DRIVER_OUT_OF_MEMORY`,
/// so a caller that retries reads the message first.
typedef enum M_DriverStatus {
  /// The operation completed.
  M_DRIVER_OK = 0,
  /// A null handle, a null out-pointer, an out-of-range ordinal, or an
  /// unusable size.
  M_DRIVER_INVALID_ARGUMENT = 1,
  /// The device, driver, or build does not support this operation, or the
  /// handle was created in a mode that forbids it (e.g. a copy on a stream
  /// created from a native handle).
  M_DRIVER_NOT_SUPPORTED = 2,
  /// The driver reported a failure, the operation was rejected by the
  /// driver's own state (busy peer, mismatched device, etc.), or a backend
  /// lacks the operation where this layer cannot tell that apart from a
  /// driver failure, such as the elapsed time between two CPU events.
  M_DRIVER_RUNTIME_ERROR = 3,
  /// An allocation failed. The message says whether the device was out of
  /// memory, because a pending error taken from the shared context (see the
  /// Devices section) and a backend that cannot allocate the kind requested
  /// come back as this code too.
  M_DRIVER_OUT_OF_MEMORY = 4,
} M_DriverStatus;

/// Copies the message describing the most recent failed call on THIS thread
/// into `buffer`, NUL-terminated, and returns the size in bytes the message
/// needs INCLUDING the NUL terminator.
///
/// Copies nothing when `buffer` is null or `capacity` is too small; call with
/// a null buffer to size the allocation. The message is cleared by a
/// successful call, so read it before calling anything else on this thread.
///
/// @param buffer Destination, or null to query the required size.
/// @param capacity Bytes writable at `buffer`.
/// @returns Required size in bytes, including the NUL terminator; 0 when the
///   last call on this thread succeeded.
M_DRIVER_API size_t M_DriverLastErrorMessage(char *buffer, size_t capacity);

//===----------------------------------------------------------------------===//
// Handles
//===----------------------------------------------------------------------===//
//
// Opaque, refcounted handles, declared up front so every signature in this
// header can name them. The section that defines each handle's operations
// documents what it is and how it is created and destroyed.

typedef struct M_DriverDevice M_DriverDevice;
typedef struct M_DriverStream M_DriverStream;
typedef struct M_DriverEvent M_DriverEvent;
typedef struct M_DriverBuffer M_DriverBuffer;
typedef struct M_DriverMapping M_DriverMapping;
typedef struct M_DriverHostRegion M_DriverHostRegion;
typedef struct M_DriverCompletionFlag M_DriverCompletionFlag;

//===----------------------------------------------------------------------===//
// Devices
//===----------------------------------------------------------------------===//

/// A device and the driver context that executes its work. The context is the
/// process-wide one for that (api, id) pair, shared with every other consumer
/// in this process, including MAX itself (see `DeviceContext::getOrCreate`):
/// memory allocated through one handle is addressable through another.
///
/// Sharing the context shares its pending error slot: a call that checks it
/// first, such as `M_DriverDeviceSynchronize`, reports and clears an error
/// MAX recorded there. Events, the unordered peer copy's source and host
/// registration use a context this interface owns and leave that slot alone.
///
/// Create with `M_DriverAcceleratorDeviceCreate` or `M_DriverCPUDeviceCreate`;
/// destroy with `M_DriverDeviceDestroy`.

/// Number of accelerators the driver can see, or 0 when none are available
/// (no driver installed, no device, or an unsupported host). Never fails and
/// never aborts, so it is safe on a machine without a GPU.
///
/// Mirrors `max._core.driver.accelerator_count()`.
M_DRIVER_API int64_t M_DriverAcceleratorCount(void);

/// Retains the accelerator at `ordinal` and its context.
///
/// `ordinal` is in `[0, M_DriverAcceleratorCount())`; the context is
/// process-wide, so a handle obtained here shares memory and ordering with
/// MAX's own use of the same device.
///
/// @param ordinal Device ordinal.
/// @param out Receives the new handle; must be destroyed by the caller.
/// @returns `M_DRIVER_INVALID_ARGUMENT` for a null `out` or an out-of-range
///   ordinal, `M_DRIVER_RUNTIME_ERROR` when the driver cannot create the
///   device or its context.
///
/// Mirrors `max._core.driver.Accelerator(id=ordinal)`.
M_DRIVER_API M_DriverStatus
M_DriverAcceleratorDeviceCreate(int64_t ordinal, M_DriverDevice **out);

/// Retains the one CPU device and its context.
///
/// The CPU context is a host memory space: buffers allocated from it are host
/// memory, and copies through it stage host to host. It is this interface's
/// process-wide CPU context and not the one MAX's Python side builds for its
/// CPU device, so waiting on it or synchronizing it orders nothing against
/// MAX's host work.
///
/// @param id 0 names the one CPU device, and -1 is accepted as the default
///   for it; no other value names a CPU device.
/// @param out Receives the new handle; must be destroyed by the caller.
M_DRIVER_API M_DriverStatus M_DriverCPUDeviceCreate(int64_t id,
                                                    M_DriverDevice **out);

/// Releases a device handle and its context reference. A null handle is
/// `M_DRIVER_INVALID_ARGUMENT`. The driver keeps the underlying device alive
/// as long as any other consumer (MAX, another handle) uses it.
M_DRIVER_API M_DriverStatus M_DriverDeviceDestroy(M_DriverDevice *device);

/// Writes the device's ordinal to `*out`.
M_DRIVER_API M_DriverStatus M_DriverDeviceId(const M_DriverDevice *device,
                                             uint64_t *out);

/// Writes the device's API name to `buffer`: `"cuda"`, `"hip"`, `"metal"`,
/// `"cpu"`, or `"gpu"` for a generic accelerator handle whose concrete API was
/// not yet resolved. This is the portable way for a caller to branch on
/// vendor without linking a vendor library.
///
/// Returns the size the name needs including the NUL terminator; copies only
/// when `capacity` is sufficient.
///
/// Mirrors `max._core.driver.Device.api`.
M_DRIVER_API size_t M_DriverDeviceApi(const M_DriverDevice *device,
                                      char *buffer, size_t capacity);

/// Writes the device's architecture name to `buffer`: the CUDA compute
/// capability (`"sm_90a"`), the AMD target (`"gfx950"`), or the Apple silicon
/// generation with an optional Metal language suffix (`"5-metal4"`). Use it to
/// select precompiled kernels. The CPU device has no architecture name and
/// reports 0 with a message.
///
/// Returns the size the name needs including the NUL terminator; copies only
/// when `capacity` is sufficient.
///
/// Mirrors `max._core.driver.Device.architecture_name`.
M_DRIVER_API size_t M_DriverDeviceArchitectureName(const M_DriverDevice *device,
                                                   char *buffer,
                                                   size_t capacity);

/// Writes the device's architecture version to `*out_major`, `*out_minor` and
/// `*out_stepping`, so a caller compares architectures instead of parsing
/// `M_DriverDeviceArchitectureName`. The numbers follow the vendor's own
/// numbering, so compare them only between devices with the same API:
///
/// - CUDA: the compute capability. `sm_100a` is 10.0.0; the `a` and `f`
///   feature-set suffixes are not part of the version.
/// - HIP: the AMDGPU processor version. `gfx950` is 9.5.0 and `gfx90a` is
///   9.0.10.
/// - Metal: the Apple silicon generation. `5-metal4` (an M5) is 5.0.0.
///
/// The version is derived from the API and the architecture name alone, so a
/// virtual device configured with an architecture name such as `sm_100a` or
/// `gfx950` reports what a real device of that architecture reports. Any
/// out-pointer may be null.
///
/// Returns `M_DRIVER_NOT_SUPPORTED` for the CPU device and for an API or an
/// architecture name this library cannot read, such as a virtual device
/// configured with the target alias `mi355x`, and `M_DRIVER_RUNTIME_ERROR`
/// when the driver cannot report the architecture name.
///
/// Mirrors `max._core.driver.Device.architecture_version`.
M_DRIVER_API M_DriverStatus M_DriverDeviceArchitectureVersion(
    const M_DriverDevice *device, uint32_t *out_major, uint32_t *out_minor,
    uint32_t *out_stepping);

/// Writes the device's marketing name to `buffer` (e.g. `"NVIDIA H100"`).
///
/// Returns the size the name needs including the NUL terminator; copies only
/// when `capacity` is sufficient.
///
/// Mirrors `max._core.driver.Device.model_name`.
M_DRIVER_API size_t M_DriverDeviceModelName(const M_DriverDevice *device,
                                            char *buffer, size_t capacity);

/// Writes the device's PCI bus ID to `buffer` (e.g. `"0000:65:00.0"`), the
/// identity a caller uses to look the device up in the host's topology -- for
/// example to read its NUMA node from sysfs before pinning host memory. The
/// spelling is the vendor's: HIP writes a four digit lowercase domain, NVIDIA
/// an eight digit uppercase one, so normalize before comparing across vendors.
///
/// Returns the size the identity needs including the NUL terminator, or 0 when
/// the device has no PCI address (such as the CPU device) or the legacy NVIDIA
/// build lacks NVML; `M_DriverLastErrorMessage` then says which.
M_DRIVER_API size_t M_DriverDevicePciBusId(const M_DriverDevice *device,
                                           char *buffer, size_t capacity);

/// Writes the device's 16 byte UUID to `out_uuid`, the identity that names
/// the same device across processes and across the ordinal numbering of
/// different APIs. The bytes are the vendor's and are not formatted: CUDA
/// gives a binary UUID, while HIP gives 16 ASCII hex characters, so a caller
/// that renders them as a canonical UUID should not expect it to read as one
/// on every vendor. Compare them as bytes.
///
/// Returns `M_DRIVER_NOT_SUPPORTED` when the backend has no UUID, which
/// includes the CPU device and a vendor driver that predates the query (CUDA
/// 11.4 for `cuDeviceGetUuid_v2`, which gives each MIG instance its own).
M_DRIVER_API M_DriverStatus M_DriverDeviceUuid(const M_DriverDevice *device,
                                               uint8_t out_uuid[16]);

/// Writes whether `device` can access `peer`'s memory directly (NVLink, or
/// xGMI on AMD) to `*out`. Querying never enables anything and never fails for
/// two devices on the same host.
///
/// Mirrors `max._core.driver.Device.can_access`.
M_DRIVER_API M_DriverStatus M_DriverDeviceCanAccess(
    const M_DriverDevice *device, const M_DriverDevice *peer, bool *out);

/// Enables `device`'s access to `peer`'s memory: `device`'s context may then
/// address `peer`'s allocations. Enable each direction the caller needs.
///
/// Idempotent, so enabling an already-enabled pair succeeds. Use this rather
/// than `M_DriverEnableAllPeerAccess` when only some pairs of a multi-device
/// topology can reach each other -- enabling all at once fails as a whole if
/// any pair cannot.
M_DRIVER_API M_DriverStatus M_DriverDeviceEnablePeerAccess(
    const M_DriverDevice *device, const M_DriverDevice *peer);

/// Waits for all work enqueued on the device's context, then runs the
/// unregisters `M_DriverMappingDestroy` queued for this device and reports a
/// refused one as its status.
///
/// Mirrors `max._core.driver.Device.synchronize`.
M_DRIVER_API M_DriverStatus
M_DriverDeviceSynchronize(const M_DriverDevice *device);

/// The free byte count M_DriverDeviceMemoryInfo writes when the driver cannot
/// measure the device's free memory. A free count of 0 always means the device
/// is full.
#define M_DRIVER_MEMORY_UNKNOWN UINT64_MAX

/// Writes the total and free bytes of the device's memory to `*out_total` and
/// `*out_free`. Either out-pointer may be null. `*out_free` is
/// `M_DRIVER_MEMORY_UNKNOWN` when the driver cannot measure free memory.
///
/// These are the physical figures, not the memory manager's. To size a cache,
/// use `M_DriverDeviceAllocatorMemoryInfo`.
M_DRIVER_API M_DriverStatus M_DriverDeviceMemoryInfo(
    const M_DriverDevice *device, uint64_t *out_total, uint64_t *out_free);

/// Writes the budget of the pool MAX allocates this device's memory from to
/// `*out_budget`, and the bytes still allocatable from it to
/// `*out_allocatable`. Either out-pointer may be null.
///
/// Where the device has a caching memory manager these are the manager's
/// numbers, which is what an allocation through MAX or this interface draws
/// on, and they differ from the physical figures `M_DriverDeviceMemoryInfo`
/// reports. A device without one (the CPU device, Metal, or a manager that is
/// disabled) reports the driver's figures instead, the same ones
/// `M_DriverDeviceMemoryInfo` writes. `*out_allocatable` is
/// `M_DRIVER_MEMORY_UNKNOWN` when the driver cannot measure free memory. Size
/// a cache from these figures, not the physical ones, so it fits the pool.
/// Without a memory manager on CUDA or HIP, the driver's figures come from a
/// query that synchronizes the device's shared queue, so do not call it while
/// that queue is being captured.
///
/// Mirrors `max._core.driver.Device.stats`.
M_DRIVER_API M_DriverStatus M_DriverDeviceAllocatorMemoryInfo(
    const M_DriverDevice *device, uint64_t *out_budget,
    uint64_t *out_allocatable);

/// Writes the allocation statistics of the device's memory manager: the bytes
/// it has handed out and not yet had back (`*out_live`), the most of those at
/// once (`*out_peak`), the largest single request (`*out_max_request`), and the
/// requests it could not serve and passed to the driver, past its budget
/// (`*out_driver_fallbacks`, totalling `*out_driver_fallback_bytes`). Any
/// out-pointer may be null.
///
/// A caller that sizes its own pools from what its work really allocates resets
/// the peaks with `M_DriverDeviceResetAllocatorPeaks`, runs the work, and reads
/// `*out_peak`. Live bytes count allocations at their aligned size; a block the
/// manager caches after a free is not live. The peak, the largest request and
/// the fallbacks run from the first allocation or the last reset, and the
/// fallback bytes only add up in between, since the manager never sees those
/// frees. A
/// device without a memory manager (the CPU device, Metal, or a manager that is
/// disabled) reports zeros.
///
/// Returns `M_DRIVER_NOT_SUPPORTED` in a HAL device context build, which has no
/// memory manager statistics; so do the two calls below.
///
/// Mirrors `max._core.driver.Device.memory_manager_stats`.
M_DRIVER_API M_DriverStatus M_DriverDeviceAllocatorStats(
    const M_DriverDevice *device, uint64_t *out_live, uint64_t *out_peak,
    uint64_t *out_max_request, uint64_t *out_driver_fallbacks,
    uint64_t *out_driver_fallback_bytes);

/// Copies the distinct sizes of the memory manager's requests of at least
/// 256 MiB since the last `M_DriverDeviceResetAllocatorPeaks`, ascending, into
/// `sizes`, and writes how many there are to `*out_count`. At most the 64
/// largest are kept. Copies the first `capacity` of them; call with a null
/// `sizes` to size the buffer. `out_count` may be null. A device without a
/// memory manager reports none.
M_DRIVER_API M_DriverStatus M_DriverDeviceAllocatorRequestSizes(
    const M_DriverDevice *device, uint64_t *sizes, size_t capacity,
    size_t *out_count);

/// Restarts the memory manager's peak from its live bytes, and clears the
/// largest request, the request sizes and the fallback counts. Does nothing on
/// a device without a memory manager.
M_DRIVER_API M_DriverStatus
M_DriverDeviceResetAllocatorPeaks(const M_DriverDevice *device);

/// Writes the largest single contiguous allocation the device supports to
/// `*out_max`, in bytes. A null `device` or `out_max` is
/// `M_DRIVER_INVALID_ARGUMENT`; a device with no lower limit reports its
/// total memory.
M_DRIVER_API M_DriverStatus M_DriverDeviceMaxSingleAllocationSize(
    const M_DriverDevice *device, uint64_t *out_max);

/// A device property `M_DriverDeviceGetAttribute` reports. A consumer built
/// against a newer header may pass a value this library does not know, which
/// is `M_DRIVER_NOT_SUPPORTED`.
typedef enum M_DriverDeviceAttribute {
  /// The number of streaming multiprocessors (NVIDIA) or compute units (AMD,
  /// Apple): the width a persistent kernel's grid is sized to.
  M_DRIVER_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 0,
} M_DriverDeviceAttribute;

/// Writes the value of `attribute` for `device` to `*out`.
///
/// Returns `M_DRIVER_NOT_SUPPORTED` for the CPU device and for an attribute
/// this library does not know. An accelerator whose backend cannot report the
/// attribute returns `M_DRIVER_RUNTIME_ERROR`, since this layer cannot tell
/// that from a driver failure.
M_DRIVER_API M_DriverStatus
M_DriverDeviceGetAttribute(const M_DriverDevice *device,
                           M_DriverDeviceAttribute attribute, int64_t *out);

/// Enables bidirectional peer access between every pair of accelerators in the
/// process. Idempotent.
///
/// Mirrors `max._core.driver.enable_all_peer_access`.
M_DRIVER_API M_DriverStatus M_DriverEnableAllPeerAccess(void);

/// Writes whether peer access is enabled for every accelerator pair to `*out`.
M_DRIVER_API M_DriverStatus M_DriverAllPeerAccessEnabled(bool *out);

/// Returns the driver's own context object for `device` as an opaque address,
/// so MAX's Python side (or a handle from another MAX API) and this interface
/// can refer to the same context.
///
/// Opaque: valid only as an identity to hand back to MAX, never to dereference
/// or to pass to a vendor API.
///
/// In a HAL device context build the handle is the one MAX passes to Mojo
/// code, so it is valid for entry points that build a Mojo `DeviceContext`
/// from it, but `M_DriverStreamFromContextHandle` cannot adopt it. A virtual
/// device returns `M_DRIVER_NOT_SUPPORTED`.
M_DRIVER_API M_DriverStatus
M_DriverDeviceContextHandle(const M_DriverDevice *device, void **out);

/// Makes `device`'s context current on the calling thread, and keeps it so
/// until `M_DriverUnbindFromCurrentThread` or a bind of another device.
///
/// Nothing in this interface needs it, because every entry point makes its own
/// context current around the operation. It exists for foreign code called
/// from the same thread that expects the vendor's current device to be set,
/// such as a transport that registers device memory. Binding the device that
/// is already bound is a no-op.
M_DRIVER_API M_DriverStatus
M_DriverDeviceBindToCurrentThread(const M_DriverDevice *device);

/// Clears the binding `M_DriverDeviceBindToCurrentThread` made on the calling
/// thread. Safe to call when nothing is bound.
M_DRIVER_API void M_DriverUnbindFromCurrentThread(void);

//===----------------------------------------------------------------------===//
// Streams, queues and buffers
//===----------------------------------------------------------------------===//

/// An in-order submission queue: a context of its own on the device's shared
/// memory, so copies issued through it are ordered against each other and,
/// via events, against work enqueued through other streams.
///
/// Create with `M_DriverStreamCreate`, retain MAX's own queue for a device
/// with `M_DriverDeviceStream`, or adopt a context with
/// `M_DriverStreamFromContextHandle`; destroy with `M_DriverStreamDestroy`.

/// Creates a stream: a context on `device` plus its submission queue. The
/// stream does not synchronize the device, and it does not record events
/// implicitly.
///
/// The queue does not synchronize with the vendor's legacy default stream, so
/// copies on it only wait for what the caller orders them after, which is what
/// an asynchronous copy engine needs. On CUDA and HIP that is a non blocking
/// queue from the context's pool, and a backend with no legacy default stream
/// has nothing to isolate from and hands out its usual queue. A library built
/// with the HAL device context hands out the context's base queue instead,
/// which may be blocking, because that build keeps no pool.
M_DRIVER_API M_DriverStatus M_DriverStreamCreate(const M_DriverDevice *device,
                                                 M_DriverStream **out);

/// Priority hint for `M_DriverStreamCreateWithPriority`.
typedef enum M_DriverStreamPriority M_DRIVER_ENUM_BASE {
  /// Backend default priority (same as `M_DriverStreamCreate`).
  M_DRIVER_STREAM_PRIORITY_DEFAULT = 0,
  /// Greatest (highest) priority the device supports. On ROCm, a
  /// high-priority stream that waits on lower-priority work is a priority
  /// inversion that can hang the device.
  M_DRIVER_STREAM_PRIORITY_HIGH = 1,
  /// Least (lowest) priority the device supports. On ROCm a least-priority
  /// stream gets hardware queues apart from normal-priority streams, so its
  /// copies do not wait behind compute. On CUDA it is the default priority.
  M_DRIVER_STREAM_PRIORITY_LOW = 2,
} M_DriverStreamPriority;

/// Like `M_DriverStreamCreate`, with an explicit priority hint.
///
/// On CUDA and HIP, `HIGH` and `LOW` map to the greatest and the least stream
/// priority the device reports, and `DEFAULT` creates the stream
/// `M_DriverStreamCreate` would. Backends without stream priorities ignore the
/// hint and create their usual stream. A caller built against a newer header
/// may pass a value this library does not know, which is
/// `M_DRIVER_NOT_SUPPORTED`.
M_DRIVER_API M_DriverStatus M_DriverStreamCreateWithPriority(
    const M_DriverDevice *device, M_DriverStreamPriority priority,
    M_DriverStream **out);

/// Retains the device's shared queue, the one MAX enqueues the device's own
/// work on, as a stream.
///
/// Copies, event records and waits through it are ordered with MAX's work on
/// the device without a host synchronization, so a copy enqueued here after a
/// MAX model wrote a tensor reads the written bytes. Every operation is
/// available on it. It shares the device's pending error slot (see the
/// Devices section), so a call through it can report and clear an error MAX
/// recorded there. Unlike `M_DriverStreamFromContextHandle`, it needs no
/// context address, so it works in every build.
///
/// Each call returns a new handle on the same queue, which the caller
/// destroys; destroying it leaves the queue to MAX.
///
/// Accelerators only: MAX runs CPU work on contexts of its own, so the CPU
/// device returns `M_DRIVER_NOT_SUPPORTED`.
M_DRIVER_API M_DriverStatus M_DriverDeviceStream(const M_DriverDevice *device,
                                                 M_DriverStream **out);

/// Adopts a driver context, previously observed through
/// `M_DriverDeviceContextHandle` or `M_DriverStreamDeviceContextHandle`, as a
/// stream.
///
/// This is how a caller adopts a stream MAX already owns -- MAX's compute
/// stream for a device -- so its copies and event records are ordered against
/// MAX's work. The handle keeps the context alive.
///
/// Every operation is available on the returned stream, including copies into
/// memory that belongs to that context.
///
/// `context_handle` must be an address this interface or MAX produced. There
/// is no registry to validate it against, so any other value is undefined
/// behavior rather than a status, and only null is refused.
M_DRIVER_API M_DriverStatus
M_DriverStreamFromContextHandle(void *context_handle, M_DriverStream **out);

/// Adopts a vendor-native queue handle (a `CUstream` or `hipStream_t`) as a
/// stream.
///
/// The returned stream supports ordering operations only -- synchronization,
/// event record and event waits -- which is what a caller needs to order its
/// own copies against a queue it does not own. Copies through it return
/// `M_DRIVER_NOT_SUPPORTED`: a copy must be enqueued on the context that owns
/// the destination memory, which is why callers that need copies adopt MAX's
/// context with `M_DriverStreamFromContextHandle` instead.
///
/// Adopting creates a driver context of its own, with a vendor stream the
/// ordering operations never use, so it costs a stream creation each time.
/// Adopt a queue once and keep the handle rather than adopting it per call.
M_DRIVER_API M_DriverStatus M_DriverStreamFromNativeHandle(
    const M_DriverDevice *device, void *native_handle, M_DriverStream **out);

/// Releases a stream handle. A null handle is `M_DRIVER_INVALID_ARGUMENT`.
/// Work already enqueued still runs.
M_DRIVER_API M_DriverStatus M_DriverStreamDestroy(M_DriverStream *stream);

/// Writes the stream's native queue handle to `*out`: a `CUstream` or
/// `hipStream_t` value, or null when the backend exposes no such handle. This
/// is the escape hatch for passing the queue to an API that takes a raw
/// handle.
M_DRIVER_API M_DriverStatus
M_DriverStreamNativeHandle(const M_DriverStream *stream, void **out);

/// Writes the opaque handle of the stream's driver context to `*out`, so it
/// can be adopted elsewhere with `M_DriverStreamFromContextHandle`. See
/// `M_DriverDeviceContextHandle`.
///
/// A stream adopted from a native handle has no context to hand out and
/// returns `M_DRIVER_NOT_SUPPORTED`, because the context created beside that
/// queue is not ordered against it, so adopting it would give a stream whose
/// copies run out of order with the queue.
M_DRIVER_API M_DriverStatus
M_DriverStreamDeviceContextHandle(const M_DriverStream *stream, void **out);

/// Retains the device the stream runs on, as a handle on the device's
/// process-wide context, the same handle `M_DriverAcceleratorDeviceCreate`
/// gives for that device and not the stream's own context. The caller owns the
/// returned handle.
///
/// Mirrors `max._core.driver.DeviceQueue.device`.
M_DRIVER_API M_DriverStatus M_DriverStreamDevice(const M_DriverStream *stream,
                                                 M_DriverDevice **out);

/// Waits until all work enqueued on `stream` has completed.
///
/// Mirrors `max._core.driver.DeviceQueue.synchronize`.
M_DRIVER_API M_DriverStatus
M_DriverStreamSynchronize(const M_DriverStream *stream);

/// Writes to `*out` whether `stream` is capturing into a device graph, which
/// means work enqueued on it is recorded and runs only when the graph
/// replays. A caller whose work must run now, such as a host callback with
/// side effects, checks this first and takes another path.
///
/// Backends without capture always report false, and so does a failed driver
/// query. A stream adopted from a native handle returns
/// `M_DRIVER_NOT_SUPPORTED`, because no context of ours runs that queue.
M_DRIVER_API M_DriverStatus
M_DriverStreamIsCapturing(const M_DriverStream *stream, bool *out);

/// Orders all work after this call on `stream` to start only once `other`'s
/// work enqueued so far has completed. This is the vendor-agnostic way to
/// order one unit of work after another; it does not block the host, and it
/// does not synchronize either stream.
///
/// Waiting for the stream itself, through the same handle or another handle
/// for the same context, is harmless, because what is already enqueued there
/// is ordered ahead of it regardless. It is not free on every backend, since
/// the CPU and Metal backends return without enqueuing anything while CUDA
/// and HIP record an event and wait on it.
///
/// When either side is a vendor-native queue, the ordering is realized with an
/// event: the source queue records one and the destination waits on it, since a
/// native queue is not a context this interface can wait on directly. A wait
/// therefore appends work to both queues.
///
/// Mirrors `max._core.driver.DeviceQueue.wait_for`.
M_DRIVER_API M_DriverStatus M_DriverStreamWaitFor(const M_DriverStream *stream,
                                                  const M_DriverStream *other);

/// Like `M_DriverStreamWaitFor`, for all work enqueued on `device`'s context.
///
/// Mirrors `max._core.driver.DeviceQueue.wait_for(device)`.
M_DRIVER_API M_DriverStatus M_DriverStreamWaitForDevice(
    const M_DriverStream *stream, const M_DriverDevice *device);

/// Orders work after this call on `stream` to start only once `event` has been
/// recorded and its preceding work completed.
///
/// `event` may belong to another device: this is how a cross-device broadcast
/// orders its writes after the compute stream that produced their source.
M_DRIVER_API M_DriverStatus M_DriverStreamWaitForEvent(
    const M_DriverStream *stream, const M_DriverEvent *event);

/// Creates an event on `stream`'s device and records it on the stream,
/// returning the recording through `*out`.
///
/// The caller owns the returned event; destroying it after it has fired and
/// been waited on is safe.
///
/// Mirrors `max._core.driver.DeviceQueue.record_event()`.
M_DRIVER_API M_DriverStatus
M_DriverStreamRecordNewEvent(const M_DriverStream *stream, M_DriverEvent **out);

/// Records `event` on `stream`: the event fires once everything enqueued on
/// the stream so far has completed. Does not block the host.
///
/// Mirrors `max._core.driver.DeviceQueue.record_event(event)`.
M_DRIVER_API M_DriverStatus M_DriverStreamRecordEvent(
    const M_DriverStream *stream, const M_DriverEvent *event);

/// Enqueues a call of `fn(user_data)` on `stream`. It runs once, on a thread
/// the driver owns, after all work enqueued on the stream before this call
/// has completed, and work enqueued after it waits until `fn` returns. Does
/// not block the host.
///
/// `fn` must not call into this interface or a vendor API, must not block on
/// the stream's work, and must not unwind; the usual body hands `user_data`
/// to a thread of the caller's and returns. The one exception is
/// `M_DriverCompletionFlagReset`, which `fn` may call to reset a flag in
/// stream order. When this call fails, `fn` never runs, so the caller still
/// owns `user_data`. On a stream that is capturing
/// (`M_DriverStreamIsCapturing`), the call is recorded and runs at each
/// replay instead.
///
/// CUDA and HIP streams support it; other backends return
/// `M_DRIVER_NOT_SUPPORTED`.
M_DRIVER_API M_DriverStatus M_DriverStreamEnqueueHostFunction(
    const M_DriverStream *stream, void (*fn)(void *), void *user_data);

//===----------------------------------------------------------------------===//
// Events
//===----------------------------------------------------------------------===//

/// A point in a stream's timeline that the host, or another stream, can wait
/// on. Create with `M_DriverEventCreate`; destroy with
/// `M_DriverEventDestroy`.

/// Creates an event on `device`.
///
/// `enable_timing` asks the driver to timestamp the event so that
/// `M_DriverEventElapsedTimeMs` can measure between two of them. Timing is
/// fixed at creation: an event created without it cannot be used to measure,
/// and both events of a measurement need it. A backend that cannot timestamp
/// either refuses this call, as Metal does, or accepts it and fails the
/// measurement instead, as the CPU device does, so a caller checks the
/// measurement and not only the creation. Callers that only need ordering
/// pass false.
///
/// The event is created through the context this interface owns on `device`
/// rather than the shared one, so creating it neither reports nor clears an
/// error MAX left pending (see the Devices section). It records and waits on
/// any stream of the device all the same.
///
/// Mirrors `max._core.driver.DeviceEvent(device, enable_timing)`.
M_DRIVER_API M_DriverStatus M_DriverEventCreate(const M_DriverDevice *device,
                                                bool enable_timing,
                                                M_DriverEvent **out);

/// Releases an event handle. A null handle is `M_DRIVER_INVALID_ARGUMENT`.
M_DRIVER_API M_DriverStatus M_DriverEventDestroy(M_DriverEvent *event);

/// Blocks the host until `event` has fired, i.e. until the work recorded
/// before it on its stream has completed.
///
/// Mirrors `max._core.driver.DeviceEvent.synchronize`.
M_DRIVER_API M_DriverStatus
M_DriverEventSynchronize(const M_DriverEvent *event);

/// Writes whether `event` has already fired to `*out`. Never blocks.
///
/// Mirrors `max._core.driver.DeviceEvent.is_ready`.
M_DRIVER_API M_DriverStatus M_DriverEventIsReady(const M_DriverEvent *event,
                                                 bool *out);

/// Writes the milliseconds elapsed between `start` and `end` to `*out_ms`.
///
/// Both events must have been created with `enable_timing` and both must have
/// fired; this is the throughput measurement primitive. The result is the
/// vendor's signed difference of the two timestamps, so an `end` recorded
/// before `start` gives a negative value rather than a duration.
///
/// Mirrors `max._core.driver.DeviceEvent.elapsed_time`.
M_DRIVER_API M_DriverStatus M_DriverEventElapsedTimeMs(
    const M_DriverEvent *start, const M_DriverEvent *end, double *out_ms);

//===----------------------------------------------------------------------===//
// Completion flags
//===----------------------------------------------------------------------===//

/// A 64-bit value the host signals and a stream waits on. CUDA, HIP and Metal
/// only; the CPU device fails with `M_DRIVER_RUNTIME_ERROR`. A HAL device
/// context build supports them on any non-CPU device whose plugin exports the
/// completion-flag extension with reset (CUDA, HIP and Metal), and reports
/// `M_DRIVER_NOT_SUPPORTED` for any other device.

/// Allocates a flag on `device`, holding 0.
M_DRIVER_API M_DriverStatus M_DriverCompletionFlagCreate(
    const M_DriverDevice *device, M_DriverCompletionFlag **out);

/// Releases a flag handle. Destroying a flag while a wait on it is pending is
/// undefined behavior. On CUDA and HIP, destroy frees pinned memory, which
/// synchronizes the device, so destroying any flag while a wait on any flag on
/// that device is pending is undefined behavior. On Metal, a wait the flag did
/// not satisfy before destroy blocks the stream forever.
M_DRIVER_API M_DriverStatus
M_DriverCompletionFlagDestroy(M_DriverCompletionFlag *flag);

/// Stores `value` in the flag with release ordering. The value must not
/// decrease until `M_DriverCompletionFlagReset`: a value lower than the
/// flag's current one is `M_DRIVER_INVALID_ARGUMENT` and leaves the flag
/// unchanged.
///
/// Signal from a thread that does not first block on a stream waiting on the
/// flag (see `M_DriverStreamWaitFlag`); otherwise the signal never comes.
M_DRIVER_API M_DriverStatus
M_DriverCompletionFlagSignal(M_DriverCompletionFlag *flag, uint64_t value);

/// Stores 0 in the flag, so a later signal may start low again and a later
/// wait for a value above 0 holds until the next signal reaches it.
///
/// Don't reset while a wait on the flag is pending: the wait may pass, or on
/// Metal it never passes. To reset in stream order, after the work that waits
/// on the flag, call this from a function enqueued with
/// `M_DriverStreamEnqueueHostFunction`. That is the one call into this
/// interface such a function may make: on CUDA and HIP the reset is a store
/// to host memory, with no vendor call, lock or wait. A null `flag` is
/// `M_DRIVER_INVALID_ARGUMENT`. A reset that leaves the flag nonzero, such as a
/// signal racing the reset or a Metal failure to create a fresh event, is
/// `M_DRIVER_RUNTIME_ERROR`.
M_DRIVER_API M_DriverStatus
M_DriverCompletionFlagReset(M_DriverCompletionFlag *flag);

/// Orders work after this call on `stream` to start only once `flag` holds at
/// least `value`. Keep values below 2^63: HIP compares them as signed. Does
/// not block the host. A flag from another backend than `stream` is
/// `M_DRIVER_INVALID_ARGUMENT`.
///
/// While the wait is pending, the thread that will signal the flag must not
/// make a call that waits for the stream or the device, or neither side makes
/// progress. That rules out `M_DriverStreamSynchronize`, a copy to or from
/// pageable host memory (on CUDA and HIP a host-to-device copy below a small,
/// vendor-dependent size may return), freeing any pinned host or device
/// buffer, even an unrelated one, and destroying a flag. On Metal, memset and
/// fill also wait. Stage copies through a pinned host buffer
/// (`M_DriverBufferAllocate` with `pinned_host`), or signal from another
/// thread.
M_DRIVER_API M_DriverStatus
M_DriverStreamWaitFlag(const M_DriverStream *stream,
                       const M_DriverCompletionFlag *flag, uint64_t value);

/// Writes to `*out` the value a `mo.wait_host_value` graph payload takes for
/// `flag` (payload[0]), so a graph can gate on a flag this interface created.
///
/// The value is the address of the driver's own flag object, not of the
/// `M_DriverCompletionFlag` handle; the graph op rebuilds the flag from it, so
/// passing the handle's address instead corrupts memory. It equals what Mach's
/// transitional shim `m_ext_alloc_completion_flag` returns.
///
/// Opaque: never dereference it. It stays valid while `flag` is alive, so keep
/// the flag alive for as long as any graph that holds this value can run.
/// Every flag this interface can create has a graph handle, including in a HAL
/// device context build.
M_DRIVER_API M_DriverStatus M_DriverCompletionFlagGraphHandle(
    const M_DriverCompletionFlag *flag, uint64_t *out);

//===----------------------------------------------------------------------===//
// Buffers, host memory registration, and copies
//===----------------------------------------------------------------------===//

/// A range of memory that the driver can address: either allocated by the
/// driver, or wrapping memory the caller owns. Create with
/// `M_DriverBufferAllocate` or `M_DriverBufferFromPointer`; destroy with
/// `M_DriverBufferDestroy`.
///
/// Memory comes from the device's memory manager, which MAX and this interface
/// share. The handle does not order the memory against the streams that copy
/// through it, because the copies in this interface, the buffer view copies
/// included, leave no record on the buffer. Two rules follow. Before a stream's
/// first use of a buffer, the caller orders the stream after the device with
/// `M_DriverStreamWaitForDevice`, because the memory manager can hand this
/// interface a block MAX released on its own stream while MAX's last use of
/// it is still in flight. Before destroying a buffer, the caller synchronizes
/// every stream that copied through it. A buffer wrapping caller memory never
/// frees that memory.

/// Allocates `byte_size` bytes on `device`.
///
/// With `pinned_host` false the memory is device memory; with `pinned_host`
/// true it is host memory that the device can DMA to and from directly, which
/// is the destination to use for asynchronous device-to-host copies. The
/// allocation is uninitialized, and comes from the device's memory manager, so
/// it is subject to the same budget and fragmentation behaviour as every other
/// device allocation in the process.
///
/// Mirrors `max._core.driver.Buffer(..., device=..., usage=Usage.STAGING)`
/// for `pinned_host`, and the plain device allocation otherwise.
M_DRIVER_API M_DriverStatus M_DriverBufferAllocate(const M_DriverDevice *device,
                                                   uint64_t byte_size,
                                                   bool pinned_host,
                                                   M_DriverBuffer **out);

/// Wraps memory the caller already owns and keeps alive, for use as a copy
/// source or destination, without copying or freeing it.
///
/// `is_host` selects the memory space: true for CPU-addressable memory (a
/// pinned host slab, or a host pointer the caller pinned separately), false
/// for memory already allocated on `device` -- for example a tensor MAX owns,
/// whose address the caller got from MAX.
///
/// The caller must keep the range valid, and must not free or reuse it, until
/// every copy out of it has been ordered and completed; the returned handle
/// does not extend the memory's lifetime.
///
/// Mirrors the borrowed-buffer path of `max._core.driver.Buffer._from_dlpack`.
M_DRIVER_API M_DriverStatus M_DriverBufferFromPointer(
    const M_DriverDevice *device, void *pointer, uint64_t byte_size,
    bool is_host, M_DriverBuffer **out);

/// Drops this handle's reference to its memory; a null handle is
/// `M_DRIVER_INVALID_ARGUMENT`. Memory from `M_DriverBufferAllocate` is freed
/// when its last reference drops, which is at once unless something else
/// shares it, so synchronize every stream that used it first. A handle MAX
/// hands out for its own memory, such as a tensor's buffer, only drops its
/// reference; memory the caller owns is left untouched.
M_DRIVER_API M_DriverStatus M_DriverBufferDestroy(M_DriverBuffer *buffer);

/// Writes the address to use in copies with this buffer to `*out`. For device
/// memory it is an address on the device, which the host must not read
/// through; for host memory it is the host address.
///
/// For a wrapped range this may differ from the pointer passed to
/// `M_DriverBufferFromPointer`: a backend is free to allocate a device-visible
/// alias for host memory.
M_DRIVER_API M_DriverStatus M_DriverBufferPointer(const M_DriverBuffer *buffer,
                                                  void **out);

/// Writes the buffer's size in bytes to `*out`.
M_DRIVER_API M_DriverStatus M_DriverBufferByteSize(const M_DriverBuffer *buffer,
                                                   uint64_t *out);

/// Writes whether the buffer is host memory (as opposed to device memory) to
/// `*out`.
M_DRIVER_API M_DriverStatus M_DriverBufferIsHost(const M_DriverBuffer *buffer,
                                                 bool *out);

/// Writes to `*out_bytes` the bytes from `offset` in `buffer` to the end of the
/// driver allocation that holds that byte, the extent a transport such as UCX
/// registers as one unit (CUDA: `cuMemGetAddressRange`, HIP:
/// `hipMemGetAddressRange`). The count can pass the end of `buffer`, which can
/// be part of a larger allocation.
///
/// A host buffer, or an `offset` not less than the buffer's size, is
/// `M_DRIVER_INVALID_ARGUMENT`. A device that cannot answer, such as the CPU
/// device or a HAL plugin without the `allocation_range` group, returns
/// `M_DRIVER_NOT_SUPPORTED`. A driver failure returns `M_DRIVER_RUNTIME_ERROR`.
M_DRIVER_API M_DriverStatus M_DriverBufferBytesToAllocationEnd(
    const M_DriverBuffer *buffer, uint64_t offset, uint64_t *out_bytes);

/// Exports the buffer as a dma-buf, which another driver imports to access the
/// memory directly, for example `ibv_reg_dmabuf_mr` with an RDMA NIC. Writes
/// the fd, which the caller owns and closes, to `*fd`. The dma-buf covers
/// exactly the buffer, so keep the memory alive while the importer uses it.
///
/// The buffer must be device memory that starts and ends on host page
/// boundaries; anything else is `M_DRIVER_INVALID_ARGUMENT`. A device or
/// platform that cannot export dma-bufs returns `M_DRIVER_NOT_SUPPORTED`. HIP
/// exports only whole allocations and fails part of one with
/// `M_DRIVER_RUNTIME_ERROR`, since this layer cannot tell that from a driver
/// failure.
M_DRIVER_API M_DriverStatus
M_DriverBufferExportDmaBuf(const M_DriverBuffer *buffer, int *fd);

//===----------------------------------------------------------------------===//
// Reserved buffers and the allocator budget
//===----------------------------------------------------------------------===//
//
// A reserved buffer fixes its address range now and gets memory later, for a
// caller that must bind work, such as a captured device graph, to a buffer
// before it knows how big the buffer can be. Committing to it takes the same
// bytes from the device memory manager's budget, and decommitting or releasing
// it gives them back, so the manager never counts on memory the buffer holds.
//
// A typical boot: reserve the most the buffer could need, commit a little,
// capture against the buffer, measure what capture and warmup used, read
// `M_DriverDeviceAllocatorHeadroom`, then commit the rest. No call takes or
// returns a device address.
//
// Needs VMM on the device and a memory manager with a VMM arena; elsewhere,
// and in a HAL device context build, these return `M_DRIVER_NOT_SUPPORTED`.

/// Reserves `capacity` bytes of address space on `device`, rounded up to
/// `M_DriverDeviceCommitGranularity`, with nothing committed, and writes the
/// buffer to `*out`. Its byte size is the rounded capacity. Touching bytes
/// that are not committed faults. Release it with `M_DriverBufferDestroy`.
/// When its last reference drops, it synchronizes the device's context, then
/// releases the committed memory and the address range and gives the budget
/// back.
M_DRIVER_API M_DriverStatus M_DriverBufferCreateReserved(
    const M_DriverDevice *device, uint64_t capacity, M_DriverBuffer **out);

/// Writes the granularity reserved buffers commit and decommit in, in bytes:
/// the device's mapping granularity, raised to the memory manager's arena
/// page so a large commit stays within the process's mapping limit.
M_DRIVER_API M_DriverStatus
M_DriverDeviceCommitGranularity(const M_DriverDevice *device, uint64_t *out);

/// Commits memory to [`offset`, `offset` + `byte_size`) of a reserved buffer.
/// Both must be multiples of the commit granularity and inside the buffer.
/// Pages already committed are left as they are, so committing a range twice
/// is fine. The bytes this call newly commits come out of the device memory
/// manager's budget first: it returns the memory the device's context and its
/// idle streams cache, waiting for those streams, drains the frees whose work
/// has finished, and releases that much physical memory to the driver. If the
/// manager cannot hand the bytes back, it fails with `M_DRIVER_OUT_OF_MEMORY`.
/// On any failure nothing this call committed or took stays. The new bytes are
/// uninitialized. Not while the device's context captures.
M_DRIVER_API M_DriverStatus M_DriverBufferCommit(const M_DriverBuffer *buffer,
                                                 uint64_t offset,
                                                 uint64_t byte_size);

/// Decommits [`offset`, `offset` + `byte_size`) of a reserved buffer, with the
/// same alignment rules as `M_DriverBufferCommit`, and gives the bytes back to
/// the memory manager's budget. It synchronizes the device's context first, so
/// work queued on its streams finishes before the pages go. Not while the
/// device's context captures. On failure, the pages before the one that failed
/// stay decommitted.
M_DRIVER_API M_DriverStatus M_DriverBufferDecommit(const M_DriverBuffer *buffer,
                                                   uint64_t offset,
                                                   uint64_t byte_size);

/// Writes how many bytes of the buffer are committed. For a buffer that is not
/// reserved, that is its byte size.
M_DRIVER_API M_DriverStatus
M_DriverBufferCommittedSize(const M_DriverBuffer *buffer, uint64_t *out);

/// Writes a lower bound on how many bytes `M_DriverBufferCommit` could take
/// from the device memory manager's budget now: the budget less the memory it
/// holds that it cannot hand back, because something uses it or a stream's
/// free list still owns it. Memory the device's context and its idle streams
/// cache counts as held here, though a commit returns it first.
M_DRIVER_API M_DriverStatus
M_DriverDeviceAllocatorHeadroom(const M_DriverDevice *device, uint64_t *out);

/// A host range the caller owns that has been made device-accessible for DMA,
/// for example a `MAP_SHARED` mapping of a memory file descriptor that a
/// remote peer also maps. Unregister with `M_DriverMappingDestroy`.
///
/// The driver grants access, not ownership: the caller keeps the pages, and
/// unmaps them after the unregister runs. The unregister waits only for this
/// interface's copies; synchronize other work, such as kernels, first.

/// Makes the host range [`pointer`, `pointer` + `byte_size`) DMA-accessible to
/// `device`, without allocating or copying it, and writes the resulting
/// mapping to `*out`.
///
/// This is the registration a transport needs before a peer can read a
/// locally mapped slab (CUDA: `cuMemHostRegister` with
/// `CU_MEMHOSTREGISTER_PORTABLE`, so one registration serves every context in
/// the process). Registration is a driver operation on a page-granular
/// resource: it can fail, it has a per-process budget, and the range
/// constraints are backend specific (Metal, for example, aliases whole VM
/// pages, so both the base and the size must be page multiples).
///
/// For addressability by device code, use `M_DriverMappingPointer`, which may
/// differ from `pointer`.
M_DRIVER_API M_DriverStatus M_DriverMemoryRegister(const M_DriverDevice *device,
                                                   void *pointer,
                                                   uint64_t byte_size,
                                                   M_DriverMapping **out);

/// Properties of a host range that the device must honor. Pass a bitwise OR
/// of these to `M_DriverMemoryRegisterWithFlags`.
typedef enum M_DriverMemoryRegisterFlag {
  /// Ordinary host memory, as `M_DriverMemoryRegister` registers.
  M_DRIVER_MEMORY_REGISTER_NONE = 0,
  /// A peer device's memory-mapped I/O (a PCIe BAR), not RAM. CUDA and HIP
  /// only. Device code may load and store through `M_DriverMappingPointer`;
  /// copies through the mapping are undefined and are not checked.
  M_DRIVER_MEMORY_REGISTER_IO_MEMORY = 1u << 0,
} M_DriverMemoryRegisterFlag;

/// `M_DriverMemoryRegister` with `flags`, a bitwise OR of
/// `M_DriverMemoryRegisterFlag` values. A bit this library does not know is
/// `M_DRIVER_INVALID_ARGUMENT`. A backend that cannot honor a flag fails with
/// `M_DRIVER_RUNTIME_ERROR` and never registers the range without it.
M_DRIVER_API M_DriverStatus M_DriverMemoryRegisterWithFlags(
    const M_DriverDevice *device, void *pointer, uint64_t byte_size,
    uint32_t flags, M_DriverMapping **out);

/// Queues the unregister of a range registered by `M_DriverMemoryRegister`
/// or `M_DriverMemoryRegisterWithFlags` and releases the handle. A null handle
/// is `M_DRIVER_INVALID_ARGUMENT`.
///
/// The unregister is queued behind this interface's copies through the range;
/// `M_DriverDeviceSynchronize` runs it and reports a refused one.
/// To register the same pages again at once, use
/// `M_DriverMappingDestroySync`.
M_DRIVER_API M_DriverStatus M_DriverMappingDestroy(M_DriverMapping *mapping);

/// Unregisters the range on the calling thread and releases the handle,
/// returning the vendor's unregister status, where `M_DriverMappingDestroy`
/// only queues the unregister. This is the call to make before unmapping the
/// pages or registering the same address again. It waits for this
/// interface's copies. The handle is released whether or not the unregister
/// succeeded. Unregisters `M_DriverMappingDestroy` queued earlier on the same
/// device run first and share the status; if one of them fails, this call's
/// own unregister stays queued for the next `M_DriverDeviceSynchronize`. A
/// null handle is `M_DRIVER_INVALID_ARGUMENT`.
M_DRIVER_API M_DriverStatus
M_DriverMappingDestroySync(M_DriverMapping *mapping);

/// Writes the device-accessible address of a registered range to `*out`. Use
/// this, not the pointer passed to `M_DriverMemoryRegister`, as a copy
/// destination or source.
M_DRIVER_API M_DriverStatus
M_DriverMappingPointer(const M_DriverMapping *mapping, void **out);

/// Writes the size in bytes of a registered range to `*out`.
M_DRIVER_API M_DriverStatus
M_DriverMappingByteSize(const M_DriverMapping *mapping, uint64_t *out);

/// A pinned host staging region the driver allocates and owns, laid out in
/// chunks: large enough for hundreds of GiB, which one registration cannot
/// pin quickly or at all past 1 TiB. Create with `M_DriverHostRegionCreate`;
/// destroy with `M_DriverHostRegionDestroy`.
///
/// Each chunk's host address is also its address in copies, as for a
/// registered range. No chunk boundary falls inside a row, and a copy must not
/// cross a chunk boundary, because the chunks are separate registrations (or,
/// with `driver_alloc`, separate allocations that need not be contiguous).
/// Callers address the region chunk by chunk, through
/// `M_DriverHostRegionChunkAddress`.
///
/// The region registers on a context this interface owns, so it neither
/// reports nor clears an error MAX left pending on the device.

/// Allocates `byte_size` bytes of pinned host memory for `device` in chunks
/// of whole rows, and writes the region to `*out`. Blocks until every chunk is
/// pinned.
///
/// `byte_size` is a non-zero multiple of `row_bytes`. `chunk_bytes` is the
/// requested chunk size, 0 for the default of 512 MiB; it is rounded to whole
/// rows and pages, and `M_DriverHostRegionChunkBytes` reports the result.
///
/// With `driver_alloc` false, the region is one anonymous mapping, faulted in
/// by `touch_threads` threads (0 for the default of 16) that this call starts
/// and joins while the calling thread registers each chunk with the device.
/// `mlock_pages` also locks the mapping, keeping it off the kernel's reclaim
/// lists; that needs `RLIMIT_MEMLOCK` or `CAP_IPC_LOCK` to cover `byte_size`.
///
/// With `driver_alloc` true, each chunk is its own pinned allocation from the
/// GPU driver, whose pages memory compaction cannot migrate. `mlock_pages`
/// does not apply and is `M_DRIVER_INVALID_ARGUMENT`, and `touch_threads` is
/// ignored. On HIP the first chunk is checked to be driver-owned memory, which
/// needs `HSA_USERPTR_FOR_PAGED_MEM=0` in the environment before the process
/// starts; without it, creation fails rather than return movable memory.
///
/// A null device or out-pointer, the CPU device, or a size that breaks the
/// rules above is `M_DRIVER_INVALID_ARGUMENT`. A HAL device context build
/// cannot allocate driver chunks or register host memory, so a request that
/// passes validation is `M_DRIVER_NOT_SUPPORTED` there. Any other failure
/// (the mapping, the lock, an allocation or a registration) is
/// `M_DRIVER_OUT_OF_MEMORY`, with the cause in the message, and leaves nothing
/// allocated.
M_DRIVER_API M_DriverStatus M_DriverHostRegionCreate(
    const M_DriverDevice *device, uint64_t byte_size, uint64_t row_bytes,
    uint64_t chunk_bytes, bool driver_alloc, bool mlock_pages,
    uint32_t touch_threads, M_DriverHostRegion **out);

/// Releases the region: unregisters every chunk and unmaps the memory, or
/// frees every driver-allocated chunk, and returns once that is done.
///
/// Nothing orders the release behind the streams that copied through the
/// region, so the caller synchronizes every one of them first, including
/// MAX's own work on the device (`M_DriverDeviceSynchronize`) when it copied
/// there. A failure to unregister or free a chunk is logged rather than
/// returned, and the handle is released either way. A null handle is
/// `M_DRIVER_INVALID_ARGUMENT`.
M_DRIVER_API M_DriverStatus
M_DriverHostRegionDestroy(M_DriverHostRegion *region);

/// Writes the number of chunks to `*out`.
M_DRIVER_API M_DriverStatus
M_DriverHostRegionChunkCount(const M_DriverHostRegion *region, uint64_t *out);

/// Writes the address of chunk `index` to `*out`, valid until the region is
/// destroyed. Chunk `i` holds bytes [`i` * chunk bytes, (`i` + 1) * chunk
/// bytes) of the region. An `index` at or past the chunk count is
/// `M_DRIVER_INVALID_ARGUMENT`.
M_DRIVER_API M_DriverStatus M_DriverHostRegionChunkAddress(
    const M_DriverHostRegion *region, uint64_t index, void **out);

/// Writes the size in bytes of every chunk but the last, which may be shorter,
/// to `*out`.
M_DRIVER_API M_DriverStatus
M_DriverHostRegionChunkBytes(const M_DriverHostRegion *region, uint64_t *out);

//===----------------------------------------------------------------------===//
// Copies through buffer views
//===----------------------------------------------------------------------===//

/// `size` bytes of `buffer`, starting `offset` bytes from its start. This is
/// how the device side of a copy or fill names its memory, so the caller
/// never handles a device address.
///
/// Every entry point below checks each view before it enqueues anything, and
/// refuses with `M_DRIVER_INVALID_ARGUMENT`: a null or empty `buffer`, a
/// `size` of 0, a range past the buffer's end (`offset + size` greater than
/// `M_DriverBufferByteSize`, or overflowing), a host buffer where device
/// memory is wanted, and a buffer on another device than the entry point
/// names, which includes a buffer from another backend than the stream. A
/// stream adopted from a native handle is `M_DRIVER_NOT_SUPPORTED` before any
/// view is checked. A view does not keep its buffer alive past the call, so
/// the caller keeps the buffer until the work that uses it has completed.
///
/// Each copy and fill runs on `stream`'s context, so it is ordered against
/// everything else enqueued there, and it is in place: the destination must
/// already be sized. The source and destination ranges may not overlap, and
/// both, host memory included, must stay valid until the work has completed:
/// synchronize `stream`, or wait on an event recorded after the call, before
/// releasing or reusing either.
typedef struct M_DriverBufferView {
  const M_DriverBuffer *buffer;
  /// Bytes from the buffer's start.
  uint64_t offset;
  /// Bytes in the range.
  uint64_t size;
} M_DriverBufferView;

/// Enqueues a copy of `dst.size` bytes from `src_host` into `dst`, on
/// `stream`, and returns without waiting for it.
///
/// `dst` is device memory on `stream`'s device. `src_host` is host memory the
/// device can DMA from (a pinned buffer's `M_DriverBufferPointer`, a chunk of
/// a host region, or caller memory registered with `M_DriverMemoryRegister`).
///
/// Mirrors `cuMemcpyHtoDAsync`.
M_DRIVER_API M_DriverStatus M_DriverCopyHostToBuffer(
    const M_DriverStream *stream, M_DriverBufferView dst, const void *src_host);

/// Enqueues a copy of `src.size` bytes from `src` to `dst_host`, on `stream`,
/// and returns without waiting for it.
///
/// `src` is device memory on `stream`'s device, and `dst_host` is host memory
/// the device can DMA to (`M_DriverMemoryRegister`, or a pinned buffer); a
/// pageable host pointer either fails or is staged through a bounce buffer,
/// which the caller cannot observe, so pin first.
///
/// Mirrors `cuMemcpyDtoHAsync`.
M_DRIVER_API M_DriverStatus M_DriverCopyBufferToHost(
    const M_DriverStream *stream, void *dst_host, M_DriverBufferView src);

/// Enqueues a copy from `src` to `dst`, both device memory on `stream`'s
/// device, on `stream`, and returns without waiting for it. The two views
/// must have the same size. A copy between devices uses
/// `M_DriverCopyBufferPeer`.
///
/// Mirrors `cuMemcpyDtoDAsync`.
M_DRIVER_API M_DriverStatus
M_DriverCopyBufferToBuffer(const M_DriverStream *stream, M_DriverBufferView dst,
                           M_DriverBufferView src);

/// Enqueues a copy from `src`, on `stream`'s device or a peer of it, to `dst`,
/// on `stream`'s device, on `stream`, and returns without waiting for it. The
/// two views must have the same size.
///
/// Each view's buffer names its device, so the call takes no device handles,
/// and both devices are of one backend. This is the cross-device path, issued
/// as a peer copy (`cuMemcpyPeerAsync` on CUDA, the xGMI equivalent on AMD).
/// It is direct only between devices that can access each other
/// (`M_DriverDeviceCanAccess`) with access enabled by
/// `M_DriverDeviceEnablePeerAccess`; on CUDA a pair without access still goes
/// through the peer copy, which the vendor then stages through host memory.
/// `M_DriverEnableAllPeerAccess` enables every pair at once but fails as a
/// whole on a host where any pair cannot reach each other.
///
/// The driver brackets the copy against the context `src`'s buffer was
/// allocated on, which is the shared context of its device for memory from
/// `M_DriverBufferAllocate` and from MAX's accelerators: `stream` first waits
/// for everything enqueued there, and that context then waits for the copy
/// before it runs anything else.
M_DRIVER_API M_DriverStatus M_DriverCopyBufferPeer(const M_DriverStream *stream,
                                                   M_DriverBufferView dst,
                                                   M_DriverBufferView src);

/// Like `M_DriverCopyBufferPeer`, except that the driver records nothing on
/// and waits for nothing on the source device's shared context, so MAX's
/// compute stream on the source device does not stall behind the copy. The
/// caller records an event on the stream that produced `src` and waits for it
/// on `stream` before this call, and keeps `src` alive until an event recorded
/// on `stream` after this call has fired. Because it touches nothing on the
/// source device's shared context, it also neither reports nor clears an
/// error MAX left pending there, where the ordered variant does (see the
/// Devices section).
M_DRIVER_API M_DriverStatus
M_DriverCopyBufferPeerUnordered(const M_DriverStream *stream,
                                M_DriverBufferView dst, M_DriverBufferView src);

/// Enqueues `count` device-to-device copies, `srcs[i]` to `dsts[i]`, on
/// `stream`, and returns without waiting for them.
///
/// Each `dsts[i]` is on `stream`'s device, each `srcs[i]` is on that device or
/// a peer of it, and `dsts[i].size` equals `srcs[i].size`. The pieces whose
/// source is on that device or on a peer it can access
/// (`M_DriverDeviceCanAccess`) go in one vendor submission where the driver
/// has a batched copy (CUDA 12.8+ and recent HIP), otherwise the equivalent
/// sequence of single copies; a peer source there needs access enabled
/// (`M_DriverDeviceEnablePeerAccess`). A source on a device that `stream`'s
/// device cannot access is copied as `M_DriverCopyBufferPeerUnordered` copies
/// it, after that submission. Unlike `M_DriverCopyBufferPeer`, nothing waits
/// for the source device, so the caller orders `stream` after the sources'
/// producer, for example with `M_DriverStreamWaitForDevice`.
///
/// A `count` of 0 succeeds. A null array with a non zero count, or a bad
/// piece, is `M_DRIVER_INVALID_ARGUMENT`, the message names the piece's
/// index, and nothing is enqueued. A runtime error from the driver can leave
/// earlier pieces enqueued.
M_DRIVER_API M_DriverStatus M_DriverCopyBufferBatch(
    const M_DriverStream *stream, const M_DriverBufferView *dsts,
    const M_DriverBufferView *srcs, size_t count);

/// Enqueues `count` host-to-device copies, `dsts[i].size` bytes from
/// `srcs_host[i]` into `dsts[i]`, on `stream`, and returns without waiting for
/// them.
///
/// One vendor submission where the driver has a batched copy. Each `dsts[i]`
/// is device memory on `stream`'s device, each `srcs_host[i]` is host memory
/// the device can DMA from, and nothing is recorded on or awaited on any other
/// stream.
///
/// A `count` of 0 succeeds. A null array with a non zero count, a null host
/// pointer, or a bad view is `M_DRIVER_INVALID_ARGUMENT`, the message names the
/// piece's index, and nothing is enqueued.
M_DRIVER_API M_DriverStatus M_DriverCopyHostToBufferBatch(
    const M_DriverStream *stream, const M_DriverBufferView *dsts,
    const void *const *srcs_host, size_t count);

/// Enqueues `count` device-to-host copies, `srcs[i].size` bytes from `srcs[i]`
/// to `dsts_host[i]`, on `stream`, and returns without waiting for them. This
/// is `M_DriverCopyHostToBufferBatch` turned around.
M_DRIVER_API M_DriverStatus M_DriverCopyBufferToHostBatch(
    const M_DriverStream *stream, void *const *dsts_host,
    const M_DriverBufferView *srcs, size_t count);

/// Enqueues a fill of the `dst.size` bytes of `dst` with `value`, on `stream`,
/// and returns without waiting for it. `dst` is device memory on `stream`'s
/// device.
///
/// Mirrors `cuMemsetD8Async`.
M_DRIVER_API M_DriverStatus M_DriverFillBuffer(const M_DriverStream *stream,
                                               M_DriverBufferView dst,
                                               uint8_t value);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // MLRT_DRIVER_CAPI_DRIVERCAPI_H
