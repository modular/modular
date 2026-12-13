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
#include "AsyncRT/Runtime/CPUDevice.h"
#include "GraphCompiler/lib/Support/SafeTensor/PageCachePrefetcher.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "Support/ContextGlobal.h"
#include "Support/PlatformUtils.h"
#include "Support/Preprocessor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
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

/// The CPU device the reader's read-ahead rides: the caller's context when it
/// has one, else the process's, and null when the process has none. Never
/// creates one, so a load cannot fix the process's device options.
static AsyncRT::CPUDeviceRef prefetchDevice(M::Context *context) {
  M::Context *current =
      context ? context : M::getCurrentMaxContextPointerOrNull();
  AsyncRT::CPUDevice *device =
      current ? current->get<AsyncRT::CPUDevice>() : nullptr;
  // The copy keeps the device alive while the prefetcher can still issue
  // reads, whatever created it.
  return device ? AsyncRT::CPUDeviceRef::copy(device) : AsyncRT::CPUDeviceRef();
}

ErrorOr<SafeTensor> SafeTensor::get(const std::filesystem::path &path,
                                    M::Driver::DeviceContextRef device,
                                    M::Context *context) {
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
  // Start the read-ahead before the header is parsed: the copy pass that
  // faults this mapping begins as soon as the graph is built.
  safeTensor->pageCachePrefetcher = PageCachePrefetcher::create(
      ArrayRef<std::filesystem::path>(path), prefetchDevice(context));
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

// One bounce buffer and the copy that last read from it. The read fills the
// slot, the copy drains it, and the slot is reused once that copy completed.
// Eight slots is enough copy depth for a device queue without pinning a
// large working set.
constexpr size_t kMaxBounceSlots = 8;
constexpr size_t kMaxBounceChunkBytes = 8ULL << 20;

struct BounceSlot {
  M::Driver::DeviceBufferRef buffer;
  M::Driver::DeviceEventRef copy;
  std::mutex mutex;
};

/// One read request: `byteSize` bytes at `fileOffset`, into `slabOffset`.
struct DeviceJob {
  size_t fileOffset;
  size_t slabOffset;
  size_t byteSize;
};

/// A range of the checkpoint whose tensors are adjacent in the file, so one
/// request can span the tensor boundaries inside it.
struct DeviceRun {
  size_t fileOffset;
  size_t slabOffset;
  size_t byteSize;
};

} // namespace

ErrorOrSuccess SafeTensor::loadTensorsOntoDevice() {
  if (tensorInfo.empty())
    return success();

  // One slab holds the checkpoint in file order, so a run of adjacent tensors
  // shares a copy and is one request, not one per tensor.
  SmallVector<std::pair<size_t, const TensorInfo *>> ordered;
  ordered.reserve(tensorInfo.size());
  size_t slabBytes = 0;
  for (const auto &[_name, info] : tensorInfo) {
    ordered.emplace_back(info.offsets.first, &info);
    slabBytes += info.getSizeInBytes();
  }
  std::sort(
      ordered.begin(), ordered.end(),
      [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });

  auto slabOr = device->enqueueCreateBuffer(slabBytes);
  if (slabOr.isError())
    return slabOr.takeError();
  M::Driver::DeviceBufferRef slab = slabOr.takeValue();

  size_t slabCursor = 0;
  SmallVector<DeviceRun> runs;
  const size_t dataRegionStart = kHeaderBinarySize + headerLength;
  for (const auto &[fileOffset, info] : ordered) {
    auto viewOr = slab->createSubBuffer(slabCursor, info->getSizeInBytes());
    if (viewOr.isError())
      return viewOr.takeError();
    deviceTensors.try_emplace(fileOffset, viewOr.takeValue());

    const size_t absoluteOffset = dataRegionStart + fileOffset;
    if (!runs.empty() &&
        runs.back().fileOffset + runs.back().byteSize == absoluteOffset)
      runs.back().byteSize += info->getSizeInBytes();
    else
      runs.push_back({absoluteOffset, slabCursor, info->getSizeInBytes()});
    slabCursor += info->getSizeInBytes();
  }

  // A slot is sized by the largest request, so a checkpoint of small tensors
  // pins small bounce buffers rather than the chunk cap.
  size_t largestRun = 0;
  for (const auto &run : runs)
    largestRun = std::max(largestRun, run.byteSize);
  const size_t chunkBytes = std::min(kMaxBounceChunkBytes, largestRun);

  SmallVector<DeviceJob> jobs;
  for (const auto &run : runs) {
    if (run.byteSize == 0)
      continue;
    for (size_t done = 0; done < run.byteSize; done += chunkBytes)
      jobs.push_back({run.fileOffset + done, run.slabOffset + done,
                      std::min(chunkBytes, run.byteSize - done)});
  }
  // Heap slots: the per-slot mutex makes `BounceSlot` non-copyable.
  const size_t slotCount = std::min(kMaxBounceSlots, jobs.size());
  SmallVector<std::unique_ptr<BounceSlot>> slots;
  slots.reserve(slotCount);
  for (size_t i = 0; i < slotCount; ++i) {
    auto bufferOr = device->createHostBuffer(chunkBytes);
    if (bufferOr.isError())
      return bufferOr.takeError();
    slots.push_back(std::make_unique<BounceSlot>());
    slots.back()->buffer = bufferOr.takeValue();
  }

  std::atomic<size_t> nextJob{0};
  std::string failure;
  std::mutex failureMutex;
  const size_t readers = slotCount;

  auto readJobs = [&]() {
    auto fileOr =
        llvm::sys::fs::openNativeFileForRead(Twine(filePath.string()));
    if (!fileOr) {
      std::lock_guard<std::mutex> guard(failureMutex);
      failure = "cannot open " + filePath.string() + ": " +
                toString(fileOr.takeError());
      return;
    }
    llvm::sys::fs::file_t fileDescriptor = *fileOr;
    while (true) {
      const size_t index = nextJob.fetch_add(1);
      if (index >= jobs.size() || !failure.empty())
        break;
      const DeviceJob &job = jobs[index];
      BounceSlot &slot = *slots[index % slotCount];
      // One reader per slot: the copy that last used it has to complete
      // before its bytes are overwritten.
      std::lock_guard<std::mutex> guard(slot.mutex);
      std::string slotFailure;
      if (slot.copy) {
        auto synced = slot.copy->synchronize();
        if (synced)
          slotFailure = synced.takeError().get();
      }
      if (slotFailure.empty()) {
        auto read = llvm::sys::fs::readNativeFileSlice(
            fileDescriptor,
            llvm::MutableArrayRef<char>(static_cast<char *>(slot.buffer->ptr()),
                                        job.byteSize),
            job.fileOffset);
        if (!read || *read != job.byteSize)
          slotFailure = "short read of " + filePath.string();
      }
      if (slotFailure.empty()) {
        auto dstOr = slab->createSubBuffer(job.slabOffset, job.byteSize);
        if (dstOr.isError())
          slotFailure = dstOr.takeError().get();
        else {
          auto copied = device->enqueueCopyToDevice(*dstOr.takeValue(),
                                                    slot.buffer->ptr());
          if (copied)
            slotFailure = copied.takeError().get();
          else {
            auto eventOr = device->enqueueEvent();
            if (eventOr.isError())
              slotFailure = eventOr.takeError().get();
            else
              slot.copy = eventOr.takeValue();
          }
        }
      }
      if (!slotFailure.empty()) {
        std::lock_guard<std::mutex> failureGuard(failureMutex);
        failure = slotFailure;
      }
    }
    llvm::sys::fs::closeFile(fileDescriptor);
  };

  SmallVector<std::thread> workers;
  workers.reserve(readers);
  for (size_t i = 0; i < readers; ++i)
    workers.emplace_back(readJobs);
  for (auto &worker : workers)
    worker.join();

  auto synced = device->synchronize();
  if (!failure.empty())
    return Error(failure);
  if (synced)
    return synced.takeError();
  return success();
}

//===----------------------------------------------------------------------===//
// SafeTensorBundle
//===----------------------------------------------------------------------===//

ErrorOr<SafeTensorBundle>
SafeTensorBundle::get(ArrayRef<std::filesystem::path> paths,
                      M::Driver::DeviceContextRef ctx, M::Context *context) {
  DenseMap<std::string, size_t> tensorNameToIndex;
  SmallVector<SafeTensor> files;
  files.reserve(paths.size());

  for (const auto &[i, path] : llvm::enumerate(paths)) {
    auto safeTensorOr = SafeTensor::get(path, ctx, context);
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
