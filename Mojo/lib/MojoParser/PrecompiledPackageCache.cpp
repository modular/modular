//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#include "Mojo/MojoParser/PrecompiledPackageCache.h"

#include "Mojo/Support/MojoPrecompiledFile.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include <mutex>

using namespace M;
using namespace M::KGEN;
using namespace M::KGEN::LIT;

namespace {

/// A view into part of a shared, immutable buffer. It holds a reference to the
/// buffer, so a SourceMgr that owns the view keeps the cached data alive
/// without copying it.
class SharedMemoryBufferView final : public llvm::MemoryBuffer {
public:
  SharedMemoryBufferView(std::shared_ptr<const llvm::MemoryBuffer> backing,
                         StringRef slice, StringRef identifier)
      : backing(std::move(backing)), identifier(identifier) {
    init(slice.begin(), slice.end(), /*RequiresNullTerminator=*/false);
  }

  StringRef getBufferIdentifier() const override { return identifier; }
  BufferKind getBufferKind() const override { return MemoryBuffer_Malloc; }

private:
  std::shared_ptr<const llvm::MemoryBuffer> backing;
  std::string identifier;
};

} // namespace

/// An LRU map from path to the MLIR buffer read from that precompiled file.
struct PrecompiledPackageCache::Impl {
  explicit Impl(size_t maxEntries) : maxEntries(maxEntries) {}

  ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  getOrLoad(StringRef path, bool ignoreIncompatible) {
    // An entry loaded without the compatibility check must not be returned
    // to a caller that needs it.
    bool needsValidation =
        !ignoreIncompatible &&
        !llvm::sys::Process::GetEnv("MOJO_NO_VALIDATE_MOJOPKG");

    // Open the file once and take both its metadata and its bytes from the
    // same descriptor, so a file replaced while we load it cannot be cached
    // under the identity of the file it replaced.
    llvm::Expected<llvm::sys::fs::file_t> fdOrErr =
        llvm::sys::fs::openNativeFileForRead(path);
    if (!fdOrErr) {
      llvm::consumeError(fdOrErr.takeError());
      return Error("unable to open package file '" + path + "'");
    }
    llvm::sys::fs::file_t fd = *fdOrErr;
    llvm::scope_exit closeFd([&] { llvm::sys::fs::closeFile(fd); });

    // Files that cannot be stat'ed are read but never cached.
    llvm::sys::fs::file_status status;
    bool cacheable = !llvm::sys::fs::status(fd, status);
    if (cacheable) {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = entries.find(path);
      if (it != entries.end() && it->second.matches(status) &&
          (it->second.validated || !needsValidation)) {
        it->second.lastUsed = ++clock;
        return makeView(it->second.backing, it->second.slice, path);
      }
    }

    // Read and decompress outside the lock, so threads loading different
    // packages do not wait on each other. Read into heap memory rather than
    // mapping the file: a cached mapping would outlive the parse, and a file
    // overwritten in place would then fault when touched.
    auto fileOrErr = llvm::MemoryBuffer::getOpenFile(
        fd, path, /*FileSize=*/-1, /*RequiresNullTerminator=*/false,
        /*IsVolatile=*/true);
    if (!fileOrErr)
      return Error("unable to open package file '" + path + "'");
    std::unique_ptr<llvm::MemoryBuffer> file = std::move(*fileOrErr);

    // A file written to in place while we read it may have given us a mix of
    // old and new bytes: use them for this load, but don't cache them.
    if (cacheable) {
      llvm::sys::fs::file_status after;
      cacheable =
          !llvm::sys::fs::status(fd, after) &&
          after.getLastModificationTime() == status.getLastModificationTime() &&
          after.getSize() == status.getSize();
    }

    auto mlirOrErr =
        getMLIRBufferFromPrecompiledFile(*file, ignoreIncompatible);
    if (mlirOrErr.isError())
      return mlirOrErr.takeError();
    MojoPrecompiledFileMLIRBuffer mlir = std::move(*mlirOrErr);

    // Compressed files own their decompressed data; uncompressed ones point
    // into the file buffer, which then has to stay alive instead.
    StringRef slice = mlir.buffer.getBuffer();
    std::shared_ptr<const llvm::MemoryBuffer> backing =
        mlir.ownedData
            ? std::shared_ptr<const llvm::MemoryBuffer>(
                  std::move(mlir.ownedData))
            : std::shared_ptr<const llvm::MemoryBuffer>(std::move(file));

    if (cacheable) {
      std::lock_guard<std::mutex> lock(mutex);
      if (entries.size() >= maxEntries && !entries.contains(path)) {
        auto victim = llvm::min_element(entries, [](auto &a, auto &b) {
          return a.second.lastUsed < b.second.lastUsed;
        });
        entries.erase(victim);
      }
      entries[path] = Entry{status.getUniqueID(),
                            status.getLastModificationTime(),
                            status.getSize(),
                            needsValidation,
                            ++clock,
                            backing,
                            slice};
    }

    return makeView(std::move(backing), slice, path);
  }

  size_t maxEntries;

  struct Entry {
    llvm::sys::fs::UniqueID uniqueId;
    llvm::sys::TimePoint<> mtime;
    uint64_t fileSize = 0;
    /// Whether the file passed the compatibility check when it was loaded.
    bool validated = false;
    uint64_t lastUsed = 0;
    std::shared_ptr<const llvm::MemoryBuffer> backing;
    StringRef slice;

    bool matches(const llvm::sys::fs::file_status &status) const {
      return uniqueId == status.getUniqueID() &&
             mtime == status.getLastModificationTime() &&
             fileSize == status.getSize();
    }
  };

  static std::unique_ptr<llvm::MemoryBuffer>
  makeView(std::shared_ptr<const llvm::MemoryBuffer> backing, StringRef slice,
           StringRef path) {
    return std::make_unique<SharedMemoryBufferView>(std::move(backing), slice,
                                                    path);
  }

  std::mutex mutex;
  uint64_t clock = 0;
  llvm::StringMap<Entry> entries;
};

PrecompiledPackageCache::PrecompiledPackageCache(size_t maxEntries)
    : impl(std::make_unique<Impl>(maxEntries)) {}

PrecompiledPackageCache::~PrecompiledPackageCache() = default;

ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
PrecompiledPackageCache::getOrLoad(llvm::StringRef path,
                                   bool ignoreIncompatiblePrecompiledFiles) {
  return impl->getOrLoad(path, ignoreIncompatiblePrecompiledFiles);
}
