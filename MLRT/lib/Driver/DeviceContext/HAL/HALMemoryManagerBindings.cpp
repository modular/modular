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

#include "HALMemoryManagerBindings.h"
#include "HALMemoryManager.h"

#include "Support/SymbolExport.h"

#include <cstring>
#include <memory>

using namespace M;
using namespace M::Driver::HAL;

struct AsyncRT_HALMemDevice {
  std::shared_ptr<DeviceMemory> device;
};

struct AsyncRT_HALMemStream {
  std::shared_ptr<StreamMemory> stream;
};

template <typename T>
static const char *toCError(const ErrorOr<T> &result) {
  if (!result.isError())
    return nullptr;
  return strdup(result.getError());
}

MODULAR_EXPORT const char *
AsyncRT_HALMemDevice_create(AsyncRT_HALMemDevice **out, void *so_handle,
                            M_driver_driver_t driver,
                            M_driver_context_t context, const char *api,
                            int64_t device_id, uint64_t alignment) {
  ErrorOr<std::shared_ptr<Plugin>> plugin =
      Plugin::fromHandle(so_handle, driver);
  if (plugin.isError())
    return toCError(plugin);
  ErrorOr<std::shared_ptr<DeviceMemory>> memory = DeviceMemory::create(
      plugin.takeValue(), context, api, static_cast<int>(device_id), alignment);
  if (memory.isError())
    return toCError(memory);
  *out = new AsyncRT_HALMemDevice{memory.takeValue()};
  return nullptr;
}

MODULAR_EXPORT void AsyncRT_HALMemDevice_release(AsyncRT_HALMemDevice *device) {
  delete device;
}

MODULAR_EXPORT const char *
AsyncRT_HALMemDevice_memoryInfo(AsyncRT_HALMemDevice *device,
                                uint64_t *out_free, uint64_t *out_total) {
  Driver::AllocatorMemInfo info = device->device->getMemoryInfo();
  *out_free = *info.free;
  *out_total = info.total;
  return nullptr;
}

MODULAR_EXPORT const char *AsyncRT_HALMemStream_create(
    AsyncRT_HALMemStream **out, AsyncRT_HALMemDevice *device,
    M_driver_queue_t queue, M_driver_queue_t base_queue) {
  ErrorOr<std::shared_ptr<StreamMemory>> stream =
      StreamMemory::create(device->device, queue, base_queue);
  if (stream.isError())
    return toCError(stream);
  *out = new AsyncRT_HALMemStream{stream.takeValue()};
  return nullptr;
}

MODULAR_EXPORT void AsyncRT_HALMemStream_release(AsyncRT_HALMemStream *stream) {
  delete stream;
}

MODULAR_EXPORT const char *
AsyncRT_HALMemStream_allocDevice(AsyncRT_HALMemStream *stream, uint64_t size,
                                 uint64_t *out_address,
                                 M_driver_memory_view_t out_view) {
  ErrorOr<void *> ptr = stream->stream->allocateDevice(size);
  if (ptr.isError())
    return toCError(ptr);
  ErrorOr<M_driver_memory_view> view =
      stream->stream->device().view(*ptr, size);
  if (view.isError()) {
    (void)stream->stream->freeDevice(*ptr);
    return toCError(view);
  }
  *out_address = reinterpret_cast<uint64_t>(*ptr);
  *out_view = *view;
  return nullptr;
}

MODULAR_EXPORT const char *
AsyncRT_HALMemStream_freeDevice(AsyncRT_HALMemStream *stream,
                                uint64_t address) {
  return toCError(
      stream->stream->freeDevice(reinterpret_cast<void *>(address)));
}

MODULAR_EXPORT const char *
AsyncRT_HALMemStream_poll(AsyncRT_HALMemStream *stream) {
  ErrorOrSuccess polled = stream->stream->pollPendingEvents();
  if (polled.isError())
    return toCError(polled);
  return toCError(stream->stream->checkPendingError());
}
