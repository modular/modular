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

#include "GraphCompiler/Support/SafeTensor/SafeTensor.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "Support/PlatformUtils.h"
#include "Support/Preprocessor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

// `madvise(MADV_WILLNEED)` is worth issuing on macOS only. Linux's mmap read
// path already read-aheads aggressively, and its `MADV_WILLNEED` submits the
// I/O synchronously, which serializes the reads a cold load depends on running
// in parallel: on a cold 2 GiB shard of 52 KiB tensors it measured 2.2x slower
// than the faults it replaces, and it was neutral on 64 MiB tensors.
#if MODULAR_MACOS
#include <sys/mman.h>
#define SAFETENSOR_PREFETCH_PAGES 1
#else
#define SAFETENSOR_PREFETCH_PAGES 0
#endif

using namespace M;

static constexpr size_t kHeaderBinarySize = 8;
static constexpr size_t kHeaderMaxSize = 100'000'000;

#define DEBUG_TYPE "safetensor"

//===----------------------------------------------------------------------===//
// Page-cache hints
//===----------------------------------------------------------------------===//

/// Asks the kernel to read `[offset, offset + length)` of `buffer` ahead of the
/// accesses that follow.
///
/// macOS pays a minor fault per page and issues a small readahead window per
/// fault, so a cold 6 GiB shard of 64 MiB tensors loads at 0.7 GB/s;
/// `MADV_WILLNEED` submits the range in one call instead, which takes the same
/// load to 3.6 GB/s, and 3.3 GB/s to 10 GB/s once the pages are cached.
///
/// Best-effort: the advice may be ignored, and a buffer that is not a
/// page-aligned file mapping fails the call harmlessly.
static void prefetchPages(const M::Driver::DeviceBuffer &buffer, size_t offset,
                          size_t length) {
#if SAFETENSOR_PREFETCH_PAGES
  const size_t bufferSize = buffer.byteSize();
  if (offset >= bufferSize || length == 0)
    return;
  length = std::min(length, bufferSize - offset);

  // `madvise` requires a page-aligned address, while tensor sub-buffers are
  // aligned to the tensor only, so widen to the enclosing pages.
  const size_t pageSize = llvm::sys::Process::getPageSizeEstimate();
  const uintptr_t base = reinterpret_cast<uintptr_t>(buffer.ptr());
  const uintptr_t firstPage = base + (offset / pageSize) * pageSize;
  const uintptr_t lastPage =
      base + ((offset + length + pageSize - 1) / pageSize) * pageSize;

  if (::madvise(reinterpret_cast<void *>(firstPage), lastPage - firstPage,
                MADV_WILLNEED) != 0) {
    LLVM_DEBUG(llvm::dbgs() << "madvise(MADV_WILLNEED) failed: "
                            << std::strerror(errno) << "\n");
  }
#else
  (void)buffer;
  (void)offset;
  (void)length;
#endif
}

// f8e4m3 maps to f8e4m3fn intentionally, matching HF's `safetensor`.
#define TYPE_MAPPING(X)                                                        \
  X(kBool, BOOL)                                                               \
  X(ui8, U8)                                                                   \
  X(ui16, U16)                                                                 \
  X(ui32, U32)                                                                 \
  X(ui64, U64)                                                                 \
  X(si8, I8)                                                                   \
  X(si16, I16)                                                                 \
  X(si32, I32)                                                                 \
  X(si64, I64)                                                                 \
  X(f4e2m1fn, F4)                                                              \
  X(f6e2m3fn, F6_E2M3)                                                         \
  X(f6e3m2fn, F6_E3M2)                                                         \
  X(complex_f32, C64)                                                          \
  X(f8e8m0fnu, F8_E8M0)                                                        \
  X(f8e4m3fn, F8_E4M3)                                                         \
  X(f8e5m2, F8_E5M2)                                                           \
  X(f16, F16)                                                                  \
  X(f32, F32)                                                                  \
  X(f64, F64)                                                                  \
  X(bf16, BF16)

//===----------------------------------------------------------------------===//
// Utils
//===----------------------------------------------------------------------===//

static ErrorOr<DType> getDType(std::optional<StringRef> nameOr) {
  if (!nameOr)
    return Error("unknown dtype");

  StringRef name = *nameOr;

#define DISPATCH_DTYPE(DTYPE, NAME)                                            \
  if (name == STRINGIFY(NAME))                                                 \
    return DType::DTYPE;

  TYPE_MAPPING(DISPATCH_DTYPE)
#undef DISPATCH_DTYPE

  return Error(Twine("unknown dtype: ") + name);
}

ErrorOr<std::string> SafeTensor::getDTypeName(DType dtype) {
  switch (dtype.getValue()) {
  default:
    return Error(Twine("cannot convert dtype: ") + dtype.getAsString());

#define DISPATCH_DTYPE(DTYPE, NAME)                                            \
  case DType::DTYPE:                                                           \
    return STRINGIFY(NAME);

    TYPE_MAPPING(DISPATCH_DTYPE)
#undef DISPATCH_DTYPE
  }

  llvm_unreachable("unhandled dtype");
  return "";
}

//===----------------------------------------------------------------------===//
// SafeTensor::TensorInfo
//===----------------------------------------------------------------------===//

ErrorOr<SafeTensor::TensorInfo>
SafeTensor::TensorInfo::get(const llvm::json::Object &tensorInfo) {
  auto dtypeData = tensorInfo.find("dtype");
  if (dtypeData == tensorInfo.end())
    return Error("dtype is not present in the tensor info");
  ErrorOr<DType> dtype = getDType(dtypeData->second.getAsString());
  if (dtype.isError())
    return dtype.takeError();

  auto shapeData = tensorInfo.find("shape");
  if (shapeData == tensorInfo.end())
    return Error("shape is not present in the tensor info");
  auto shapeArray = shapeData->second.getAsArray();
  if (!shapeArray)
    return Error("shape is not an array");

  SmallVector<size_t> shape;
  shape.reserve(shapeArray->size());
  for (const auto &shapeValue : *shapeArray) {
    std::optional<int64_t> shapeValueAsInteger = shapeValue.getAsInteger();
    if (!shapeValueAsInteger || *shapeValueAsInteger < 0)
      return Error("shape value is not a non-negative integer");
    shape.push_back(*shapeValueAsInteger);
  }

  auto dataOffsets = tensorInfo.find("data_offsets");
  if (dataOffsets == tensorInfo.end())
    return Error("data_offsets is not present in the tensor info");
  auto dataOffsetsArrayOr = dataOffsets->second.getAsArray();
  if (!dataOffsetsArrayOr)
    return Error("data_offsets is not an array");

  const llvm::json::Array &dataOffsetsArray = *dataOffsetsArrayOr;
  if (dataOffsetsArray.size() != 2)
    return Error("data_offsets must have exactly two elements");

  std::optional<int64_t> dataOffsets0 = dataOffsetsArray[0].getAsInteger();
  std::optional<int64_t> dataOffsets1 = dataOffsetsArray[1].getAsInteger();
  if (!dataOffsets0 || !dataOffsets1)
    return Error("data_offsets values are not integers");
  if (*dataOffsets0 < 0 || *dataOffsets1 < *dataOffsets0)
    return Error("data_offsets must be non-negative and ordered");

  return SafeTensor::TensorInfo(*dtype, shape, {*dataOffsets0, *dataOffsets1});
}

size_t SafeTensor::TensorInfo::getSizeInBytes() const {
  return offsets.second - offsets.first;
}

llvm::json::Value SafeTensor::TensorInfo::toJSON() const {
  llvm::json::Object json;
  json["dtype"] = *SafeTensor::getDTypeName(dtype);
  json["shape"] = llvm::json::Array(shape);
  json["data_offsets"] = llvm::json::Array({offsets.first, offsets.second});
  return json;
}

//===----------------------------------------------------------------------===//
// SafeTensor
//===----------------------------------------------------------------------===//

ErrorOr<SafeTensor> SafeTensor::get(M::Driver::DeviceContextRef device,
                                    M::Driver::DeviceBufferRef parentBuffer) {
  return get(std::move(device), std::move(parentBuffer),
             /*isFileMapping=*/false);
}

ErrorOr<SafeTensor> SafeTensor::get(M::Driver::DeviceContextRef device,
                                    M::Driver::DeviceBufferRef parentBuffer,
                                    bool isFileMapping,
                                    std::optional<size_t> dataRegionSize) {
  size_t bufferSize = parentBuffer->byteSize();

  if (bufferSize < kHeaderBinarySize)
    return Error("file is too small to be a safetensor");

  // Little-endian, unaligned.
  uint64_t headerLength =
      llvm::support::endian::read<uint64_t, llvm::support::unaligned>(
          parentBuffer->ptr(), llvm::endianness::little);

  LLVM_DEBUG(llvm::outs() << "headerLength = " << headerLength << "\n");

  if (headerLength > kHeaderMaxSize)
    return Error("header length is greater than the max header size");

  if (headerLength + kHeaderBinarySize > bufferSize)
    return Error("header length is greater than the file size");

  // Start the header read while the parser walks it: the header is up to 100 MB
  // of the file and nothing else touches those pages.
  if (isFileMapping)
    prefetchPages(*parentBuffer, kHeaderBinarySize, headerLength);

  StringRef jsonString(reinterpret_cast<const char *>(parentBuffer->ptr()) +
                           kHeaderBinarySize,
                       headerLength);

  if (!jsonString.starts_with("{"))
    return Error("the header is not a valid json object");

  LLVM_DEBUG(llvm::outs() << "headerLength = " << headerLength << "\n");
  LLVM_DEBUG(llvm::outs() << "jsonString = " << jsonString << "\n");

  llvm::Expected<llvm::json::Value> jsonValue = llvm::json::parse(jsonString);
  if (!jsonValue)
    return Error("failed to deserialize safetensor");

  auto *jsonValueAsObject = jsonValue->getAsObject();
  if (!jsonValueAsObject)
    return Error("failed to convert JSON value to object");

  // The data region starts after the header and is what every tensor's
  // `data_offsets` indexes into. A caller that parsed a header on its own
  // passes the region's size, since it does not hold the region itself.
  const size_t dataRegionByteSize =
      dataRegionSize ? *dataRegionSize
                     : bufferSize - kHeaderBinarySize - headerLength;

  llvm::json::Object metadata;
  llvm::DenseMap<std::string, TensorInfo> tensorInfo;
  tensorInfo.reserve(jsonValueAsObject->size());
  for (const auto &[key, value] : *jsonValueAsObject) {
    if (key == "__metadata__") {
      if (!metadata.empty())
        return Error("duplicate metadata while deserializing safetensor");
      auto *metadataObject = value.getAsObject();
      if (!metadataObject)
        return Error("metadata is not a JSON object");
      metadata = *metadataObject;
      continue;
    }

    auto *tensorInfoObject = value.getAsObject();
    if (!tensorInfoObject)
      return Error(Twine("tensor info is not a JSON object: ") + key.str());

    auto tensorInfoOr = TensorInfo::get(*tensorInfoObject);
    if (tensorInfoOr.isError())
      return tensorInfoOr.takeError();
    if (tensorInfoOr->offsets.second > dataRegionByteSize)
      return Error(Twine("tensor '") + key.str() +
                   "' has data_offsets outside the data region");

    auto [_, seen] = tensorInfo.try_emplace(key.str(), *tensorInfoOr);
    if (!seen)
      return Error(Twine("duplicate tensor name: ") + key.str());
  }

  return SafeTensor(headerLength, std::move(device), std::move(parentBuffer),
                    std::move(metadata), std::move(tensorInfo), isFileMapping);
}

ErrorOr<SafeTensor> SafeTensor::get(const std::filesystem::path &path,
                                    M::Driver::DeviceContextRef device) {
  if (device->device().api() != M::Driver::Device::cpuAPI) {
    // An accelerator cannot map a file: read its header, then stream the
    // tensors straight into device memory.
    auto safeTensor = getWithoutMapping(path, std::move(device));
    if (safeTensor.isError())
      return safeTensor.takeError();
    safeTensor->filePath = path;
    auto loaded = safeTensor->loadTensorsOntoDevice();
    if (loaded)
      return loaded.takeError();
    return safeTensor;
  }

  auto result = device->memmapFile(path);
  if (result)
    return result.takeError();

  auto safeTensor =
      get(std::move(device), std::move(*result), /*isFileMapping=*/true);
  if (safeTensor.isError())
    return safeTensor.takeError();
  safeTensor->filePath = path;
  return safeTensor;
}

ErrorOr<SafeTensor>
SafeTensor::getWithoutMapping(const std::filesystem::path &path,
                              M::Driver::DeviceContextRef device) {
  uint64_t fileSize = 0;
  if (std::error_code ec =
          llvm::sys::fs::file_size(Twine(path.string()), fileSize))
    return Error(Twine("cannot size ") + path.string() + ": " + ec.message());
  if (fileSize < kHeaderBinarySize)
    return Error("file is too small to be a safetensor");

  auto fileOr = llvm::sys::fs::openNativeFileForRead(Twine(path.string()));
  if (!fileOr)
    return Error(Twine("cannot open ") + path.string() + ": " +
                 toString(fileOr.takeError()));
  llvm::sys::fs::file_t fileDescriptor = *fileOr;
  auto closeFile = [&]() { llvm::sys::fs::closeFile(fileDescriptor); };

  uint64_t headerLength = 0;
  {
    char lengthBytes[kHeaderBinarySize];
    auto read = llvm::sys::fs::readNativeFileSlice(
        fileDescriptor, llvm::MutableArrayRef<char>(lengthBytes), 0);
    if (!read) {
      closeFile();
      return Error(Twine("cannot read the header length of ") + path.string());
    }
    if (*read != static_cast<size_t>(kHeaderBinarySize)) {
      closeFile();
      return Error(Twine("cannot read the header length of ") + path.string());
    }
    headerLength =
        llvm::support::endian::read<uint64_t, llvm::support::unaligned>(
            lengthBytes, llvm::endianness::little);
  }

  if (headerLength > kHeaderMaxSize) {
    closeFile();
    return Error("header length is greater than the max header size");
  }
  if (headerLength + kHeaderBinarySize > fileSize) {
    closeFile();
    return Error("header length is greater than the file size");
  }

  auto bufferOr = device->createHostBuffer(kHeaderBinarySize + headerLength);
  if (bufferOr.isError()) {
    closeFile();
    return bufferOr.takeError();
  }
  M::Driver::DeviceBufferRef header = bufferOr.takeValue();
  {
    // Read the length prefix with the header, as the mapped path does, so the
    // parser sees the same bytes either way.
    auto read = llvm::sys::fs::readNativeFileSlice(
        fileDescriptor,
        llvm::MutableArrayRef<char>(static_cast<char *>(header->ptr()),
                                    header->byteSize()),
        0);
    if (!read) {
      closeFile();
      return Error(Twine("cannot read the header of ") + path.string());
    }
    if (*read != header->byteSize()) {
      closeFile();
      return Error(Twine("cannot read the header of ") + path.string());
    }
  }
  closeFile();

  return get(std::move(device), std::move(header), /*isFileMapping=*/false,
             /*dataRegionSize=*/fileSize - kHeaderBinarySize - headerLength);
}

ErrorOr<std::pair<const void *, size_t>> SafeTensor::getMapping() const {
  if (!isFileMapping)
    return Error("the tensor data does not come from a file mapping");
  return std::pair<const void *, size_t>{parentBuffer->ptr(),
                                         parentBuffer->byteSize()};
}

ErrorOr<size_t> SafeTensor::getDataRegionSize() const {
  const size_t bufferSize = parentBuffer->byteSize();
  if (bufferSize < kHeaderBinarySize + headerLength)
    return Error("file is shorter than its header");
  return bufferSize - kHeaderBinarySize - headerLength;
}

ErrorOr<SafeTensor::TensorInfo>
SafeTensor::getTensorInfo(StringRef name) const {
  auto it = tensorInfo.find(name.str());
  if (it == tensorInfo.end()) {
    return Error(Twine("the tensor named '") + name +
                 "' was not found in the safetensor");
  }
  return it->second;
}

M::Driver::DeviceBufferRef
SafeTensor::getTensorMemory(const TensorInfo &info) const {
  if (auto it = deviceTensors.find(info.offsets.first);
      it != deviceTensors.end())
    return it->second;

  const size_t byteOffset =
      kHeaderBinarySize + headerLength + info.offsets.first;
  const size_t byteSize = info.getSizeInBytes();

  // Hand the kernel the whole tensor before the caller reads it: the copy that
  // follows then runs on resident pages instead of faulting them in one at a
  // time.
  if (isFileMapping)
    prefetchPages(*parentBuffer, byteOffset, byteSize);

  auto subBuffer = parentBuffer->createSubBuffer(byteOffset, byteSize);
  assert(!subBuffer.isError() &&
         "sub-buffer dimensions should already have been validated");

  if (pageCachePrefetcher)
    pageCachePrefetcher->release(byteSize);

  return std::move(*subBuffer);
}

//===----------------------------------------------------------------------===//
// Device load
//===----------------------------------------------------------------------===//

namespace {

// One bounce buffer and the copy that last read from it. Each reader owns one
// slot: the read fills the slot, the copy drains it, and the next read waits
// for that copy before overwriting the slot.
constexpr size_t kMaxBounceSlots = 4;
constexpr size_t kMaxBounceChunkBytes = 32ULL << 20;
/// Device memory is allocated per contiguous segment of the checkpoint, capped
/// here so a large shard becomes a sequence of ordinary allocations instead of
/// one request no allocator serves. A tensor larger than the cap gets a
/// segment of its own.
constexpr size_t kMaxDeviceSegmentBytes = 128ULL << 20;
/// The block alignment an O_DIRECT read needs for its offset and length.
constexpr size_t kDirectAlign = 4096;

struct BounceSlot {
  M::Driver::DeviceBufferRef buffer;
  M::Driver::DeviceEventRef copy;
  /// The error this slot's reader stopped on, empty when it finished.
  std::string failure;
};

/// One read request: `byteSize` bytes at `fileOffset`, copied into `dst`.
struct DeviceJob {
  size_t fileOffset;
  char *dst;
  size_t byteSize;
};

/// Opens `path` for reading, bypassing the page cache where the platform
/// offers direct reads and the filesystem accepts them. The flag reports
/// which path the handle took: a filesystem with no direct path (tmpfs, for
/// one) refuses O_DIRECT at open, and the read keeps the page-cache path it
/// always had.
ErrorOr<std::pair<llvm::sys::fs::file_t, bool>>
openForRead(const std::string &path) {
#if MODULAR_LINUX
  if (const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT); fd >= 0)
    return std::make_pair(static_cast<llvm::sys::fs::file_t>(fd), true);
#endif
  auto fileOr = llvm::sys::fs::openNativeFileForRead(Twine(path));
  if (!fileOr)
    return Error(Twine("cannot open ") + path + ": " +
                 toString(fileOr.takeError()));
  return std::make_pair(*fileOr, false);
}

} // namespace

ErrorOrSuccess SafeTensor::loadTensorsOntoDevice() {
  if (tensorInfo.empty())
    return success();

  const std::string pathString = filePath.string();
  uint64_t fileSize = 0;
  if (std::error_code ec =
          llvm::sys::fs::file_size(Twine(pathString), fileSize))
    return Error(Twine("cannot size ") + pathString + ": " + ec.message());

  // Tensors in file order, so adjacent ones share a segment and a copy.
  SmallVector<const TensorInfo *> ordered;
  ordered.reserve(tensorInfo.size());
  for (const auto &[_name, info] : tensorInfo)
    ordered.push_back(&info);
  std::sort(ordered.begin(), ordered.end(),
            [](const TensorInfo *lhs, const TensorInfo *rhs) {
              return lhs->offsets.first < rhs->offsets.first;
            });

  const size_t dataRegionStart = kHeaderBinarySize + headerLength;
  struct SegmentPlan {
    size_t fileOffset;
    size_t byteSize;
    size_t firstTensor;
    size_t endTensor;
  };
  SmallVector<SegmentPlan> plans;
  size_t largestSegment = 0;
  for (const auto &[index, info] : llvm::enumerate(ordered)) {
    const size_t tensorBytes = info->getSizeInBytes();
    const size_t absoluteOffset = dataRegionStart + info->offsets.first;
    if (plans.empty() ||
        plans.back().fileOffset + plans.back().byteSize != absoluteOffset ||
        plans.back().byteSize + tensorBytes > kMaxDeviceSegmentBytes)
      plans.push_back({absoluteOffset, 0, index, index});
    plans.back().endTensor = index + 1;
    plans.back().byteSize += tensorBytes;
    largestSegment = std::max(largestSegment, plans.back().byteSize);
  }

  // Each slot holds one request, so a segment is cut into about one request
  // per slot and a checkpoint of small tensors pins small bounce buffers
  // rather than the chunk cap.
  const size_t chunkBytes = std::clamp<size_t>(
      largestSegment / kMaxBounceSlots, kDirectAlign, kMaxBounceChunkBytes);

  SmallVector<DeviceJob> jobs;
  // Jobs hold raw pointers into each segment, and deviceTensors may drop a
  // view whose start offset repeats, so keep the allocations themselves alive
  // until the copies have completed.
  SmallVector<M::Driver::DeviceBufferRef> segments;
  segments.reserve(plans.size());
  for (const SegmentPlan &plan : plans) {
    // A segment of only empty tensors still needs a parent for its views.
    auto bufferOr =
        device->enqueueCreateBuffer(std::max<size_t>(plan.byteSize, 1));
    if (bufferOr.isError())
      return bufferOr.takeError();
    segments.push_back(bufferOr.takeValue());
    M::Driver::DeviceBufferRef &segment = segments.back();
    size_t offset = 0;
    for (size_t i = plan.firstTensor; i < plan.endTensor; ++i) {
      const TensorInfo *info = ordered[i];
      const size_t tensorBytes = info->getSizeInBytes();
      auto viewOr = segment->createSubBuffer(offset, tensorBytes);
      if (viewOr.isError())
        return viewOr.takeError();
      deviceTensors.try_emplace(info->offsets.first, viewOr.takeValue());
      offset += tensorBytes;
    }
    char *base = static_cast<char *>(segment->ptr());
    for (size_t done = 0; done < plan.byteSize; done += chunkBytes)
      jobs.push_back({plan.fileOffset + done, base + done,
                      std::min(chunkBytes, plan.byteSize - done)});
  }
  if (jobs.empty())
    return success();

  const size_t slotCount = std::min(kMaxBounceSlots, jobs.size());
  SmallVector<BounceSlot> slots(slotCount);
  // The slack holds the unaligned head and tail a direct read has to widen to,
  // plus enough to align the base of a host buffer the backend did not.
  const size_t slotBytes = chunkBytes + 3 * kDirectAlign;
  for (BounceSlot &slot : slots) {
    auto bufferOr = device->createHostBuffer(slotBytes);
    if (bufferOr.isError())
      return bufferOr.takeError();
    slot.buffer = bufferOr.takeValue();
  }

  auto openedOr = openForRead(pathString);
  if (openedOr.isError())
    return openedOr.takeError();
  auto [fileDescriptor, direct] = openedOr.takeValue();

  std::atomic<bool> failed{false};

  auto readJobs = [&](size_t worker) {
    BounceSlot &slot = slots[worker];
    char *const base = reinterpret_cast<char *>(llvm::alignTo(
        reinterpret_cast<uintptr_t>(slot.buffer->ptr()), kDirectAlign));
    auto fail = [&](std::string message) {
      slot.failure = std::move(message);
      failed.store(true);
    };
    for (size_t index = worker; index < jobs.size() && !failed.load();
         index += slotCount) {
      const DeviceJob &job = jobs[index];
      if (slot.copy) {
        if (auto synced = slot.copy->synchronize(); synced) {
          fail(synced.takeError().get());
          break;
        }
      }
      size_t readOffset = job.fileOffset;
      size_t readLength = job.byteSize;
      if (direct) {
        // O_DIRECT needs aligned offset and length: widen the request to the
        // enclosing blocks and hand the copy the tensor's slice of the slot.
        readOffset = llvm::alignDown(job.fileOffset, kDirectAlign);
        const size_t alignedEnd =
            llvm::alignTo(job.fileOffset + job.byteSize, kDirectAlign);
        readLength = alignedEnd - readOffset;
      }
      const size_t expectedRead =
          std::min<size_t>(readLength, fileSize - readOffset);
      const char *source = base + (job.fileOffset - readOffset);
      auto read = llvm::sys::fs::readNativeFileSlice(
          fileDescriptor, llvm::MutableArrayRef<char>(base, readLength),
          readOffset);
      if (!read || *read != expectedRead) {
        fail("short read of " + pathString);
        break;
      }
      auto copied = device->enqueueCopyToDevice(job.dst, source, job.byteSize);
      if (copied) {
        fail(copied.takeError().get());
        break;
      }
      auto eventOr = device->enqueueEvent();
      if (eventOr.isError()) {
        fail(eventOr.takeError().get());
        break;
      }
      slot.copy = eventOr.takeValue();
    }
  };

  SmallVector<std::thread> workers;
  workers.reserve(slotCount);
  for (size_t i = 0; i < slotCount; ++i)
    workers.emplace_back(readJobs, i);
  for (auto &worker : workers)
    worker.join();
  llvm::sys::fs::closeFile(fileDescriptor);

  auto synced = device->synchronize();
  for (const BounceSlot &slot : slots)
    if (!slot.failure.empty())
      return Error(slot.failure);
  if (synced)
    return synced.takeError();
  return success();
}

//===----------------------------------------------------------------------===//
// SafeTensorBundle
//===----------------------------------------------------------------------===//

ErrorOr<SafeTensorBundle>
SafeTensorBundle::get(ArrayRef<std::filesystem::path> paths,
                      M::Driver::DeviceContextRef ctx) {
  DenseMap<std::string, size_t> tensorNameToIndex;
  SmallVector<SafeTensor> files;
  files.reserve(paths.size());

  for (const auto &[i, path] : llvm::enumerate(paths)) {
    auto safeTensorOr = SafeTensor::get(path, ctx);
    if (safeTensorOr.isError())
      return safeTensorOr.takeError();
    for (const auto &[name, tensorInfo] : safeTensorOr->getTensorInfo())
      tensorNameToIndex[name] = i;
    files.push_back(std::move(*safeTensorOr));
  }

  return SafeTensorBundle(std::move(tensorNameToIndex), std::move(files));
}

ErrorOr<M::Driver::DeviceBufferRef>
SafeTensorBundle::getTensorMemory(StringRef name) const {
  // Both maps are keyed by `std::string`, so build the key once and reuse it
  // rather than allocating one per lookup.
  const std::string key = name.str();
  auto it = tensorNameToIndex.find(key);
  if (it == tensorNameToIndex.end())
    return Error(Twine("the tensor named '") + name +
                 "' was not found in the safetensor bundle");

  const SafeTensor &file = files[it->second];
  auto it2 = file.getTensorInfo().find(key);

  assert(it2 != file.getTensorInfo().end());

  return file.getTensorMemory(it2->second);
}
