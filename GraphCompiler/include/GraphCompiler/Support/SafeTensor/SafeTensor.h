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
// SafeTensor reader which is GPU aware.
//
//===----------------------------------------------------------------------===//

#ifndef RUNTIME_SAFETENSOR_H
#define RUNTIME_SAFETENSOR_H

#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "Support/Context.h"
#include "Support/ErrorOr.h"
#include "Support/LLVMForwardDecls.h"
#include "Support/ML/DType.h"
#include "Support/RCRef.h"
#include "Support/SymbolExport.h"
#include "llvm/Support/JSON.h"
#include <filesystem>
#include <utility>

namespace M {

/// Reads a mapped checkpoint ahead of the copy pass that faults it in. Its
/// definition is private to this reader.
class PageCachePrefetcher;

/// SafeTensor format reader with GPU-aware data loading.
struct MODULAR_CXX_EXPORT SafeTensor {

  /// JSON-serializable tensor information.
  struct TensorInfo {
    TensorInfo(DType dtype, ArrayRef<size_t> shape,
               std::pair<size_t, size_t> offsets)
        : dtype(dtype), shape(shape), offsets(offsets) {}

    static ErrorOr<TensorInfo> get(const llvm::json::Object &tensorInfo);

    size_t getSizeInBytes() const;

    llvm::json::Value toJSON() const;

    DType dtype;
    SmallVector<size_t> shape;
    std::pair<size_t, size_t> offsets;
  };

  /// Loads and parses a SafeTensor file from the given data.
  static ErrorOr<SafeTensor> get(M::Driver::DeviceContextRef device,
                                 M::Driver::DeviceBufferRef data);

  /// Loads and parses a SafeTensor file from the given path.
  ///
  /// `context`, when given, supplies the CPU device whose work queue reads the
  /// file ahead of the copy pass. Without one the reader uses the process's
  /// current context, and reads nothing when the process has none.
  static ErrorOr<SafeTensor> get(const std::filesystem::path &path,
                                 M::Driver::DeviceContextRef device,
                                 M::Context *context = nullptr);

  /// Serialize the SafeTensor to a JSON object.
  llvm::json::Value toJSON() const;

  llvm::json::Object getMetadata() const { return metadata; }

  const llvm::DenseMap<std::string, TensorInfo> &getTensorInfo() const {
    return tensorInfo;
  }

  /// Gets metadata for a specific tensor.
  ErrorOr<SafeTensor::TensorInfo> getTensorInfo(StringRef name) const;

  /// Gets the spelling the safetensors header uses for `dtype`.
  static ErrorOr<std::string> getDTypeName(DType dtype);

  /// Gets the size of the file's raw-tensor-data region, which the header's
  /// `data_offsets` index into.
  ErrorOr<size_t> getDataRegionSize() const;

  /// Gets the file mapping every entry's memory views, for a caller that
  /// registers or releases its pages.
  ErrorOr<std::pair<const void *, size_t>> getMapping() const;

  /// Gets a tensor from given info.
  M::Driver::DeviceBufferRef getTensorMemory(const TensorInfo &info) const;

  /// True when every tensor's bytes were read into device memory on load.
  bool isDeviceResident() const { return !deviceTensors.empty(); }

private:
  /// `get` for a buffer whose contents are already known: `isFileMapping` says
  /// whether `data` is a file mapping, which is what makes it worth asking the
  /// kernel for page-cache readahead while the header is parsed.
  /// `dataRegionSize` overrides the size of the region `data_offsets` index
  /// into, for a caller that parsed a header without holding the file's data
  /// region.
  static ErrorOr<SafeTensor> get(M::Driver::DeviceContextRef device,
                                 M::Driver::DeviceBufferRef data,
                                 bool isFileMapping,
                                 std::optional<size_t> dataRegionSize = {});

  /// Reads the file's header through a host buffer, for a device that cannot
  /// map files.
  static ErrorOr<SafeTensor>
  getWithoutMapping(const std::filesystem::path &path,
                    M::Driver::DeviceContextRef device);

  /// Reads every tensor's bytes into a device buffer of its own, ahead of the
  /// model that will read them, through a bounded set of bounce buffers: the
  /// reads on worker threads fill a bounce buffer, a copy on the device stream
  /// drains it, and the buffer is reused once that copy completed.
  ErrorOrSuccess loadTensorsOntoDevice();

  /// Constructs a SafeTensor from parsed metadata and tensor information.
  SafeTensor(uint64_t headerLength, M::Driver::DeviceContextRef &&device,
             M::Driver::DeviceBufferRef &&parentBuffer,
             llvm::json::Object &&metadata,
             llvm::DenseMap<std::string, TensorInfo> &&tensorInfo,
             bool isFileMapping)
      : headerLength(headerLength), device(std::move(device)),
        parentBuffer(std::move(parentBuffer)), metadata(std::move(metadata)),
        tensorInfo(std::move(tensorInfo)), isFileMapping(isFileMapping) {}

  uint64_t headerLength;
  M::Driver::DeviceContextRef device;
  // Parent buffer for all subbuffers created.
  M::Driver::DeviceBufferRef parentBuffer;
  llvm::json::Object metadata;
  llvm::DenseMap<std::string, TensorInfo> tensorInfo;
  /// True when `parentBuffer` maps a file, so `MADV_WILLNEED` on its pages is
  /// both meaningful and safe. False for buffers that hold data some other
  /// way, where the same advice is at best a no-op.
  bool isFileMapping = false;
  /// The file `parentBuffer` maps, when there is one. Device loads read it.
  std::filesystem::path filePath;
  /// Device memory holding each tensor's bytes, keyed by the tensor's start
  /// offset in the file's data region. Empty for a host-resident load.
  llvm::DenseMap<size_t, M::Driver::DeviceBufferRef> deviceTensors;
  /// Reads a mapped file ahead of `getTensorMemory`'s faults. Null for a
  /// device load, which reads the file itself, or when prefetching is off.
  std::shared_ptr<PageCachePrefetcher> pageCachePrefetcher;
};

struct SafeTensorBundle {
  SafeTensorBundle(DenseMap<std::string, size_t> tensorNameToIndex,
                   SmallVector<SafeTensor> files)
      : tensorNameToIndex(std::move(tensorNameToIndex)),
        files(std::move(files)) {}

  /// Loads and parses a SafeTensorBundle from the given paths.
  ///
  /// `context`, when given, supplies the CPU device whose work queue reads the
  /// files ahead of the copy pass, as `SafeTensor::get` does.
  static ErrorOr<SafeTensorBundle> get(ArrayRef<std::filesystem::path> paths,
                                       M::Driver::DeviceContextRef ctx,
                                       M::Context *context = nullptr);

  /// Gets a tensor from given info.
  ErrorOr<M::Driver::DeviceBufferRef> getTensorMemory(StringRef name) const;

private:
  DenseMap<std::string, size_t> tensorNameToIndex;
  SmallVector<SafeTensor> files;
};

}; // namespace M

#include "Support/ADT/DenseStringMap.h" // IWYU pragma: keep

#endif // RUNTIME_SAFETENSOR_H
