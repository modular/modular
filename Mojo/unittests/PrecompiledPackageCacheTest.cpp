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
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace M::KGEN::LIT;

namespace {

/// A unique temporary directory, removed with its contents on destruction.
class TempDir {
public:
  TempDir() {
    std::error_code ec =
        llvm::sys::fs::createUniqueDirectory("precompiled-cache-test", path);
    EXPECT_FALSE(ec) << ec.message();
  }
  ~TempDir() { llvm::sys::fs::remove_directories(path); }

  std::string file(llvm::StringRef name) const {
    llvm::SmallString<128> result(path);
    llvm::sys::path::append(result, name);
    return std::string(result);
  }

private:
  llvm::SmallString<128> path;
};

/// Writes a precompiled file holding an empty module named `moduleName`. The
/// versions and checksum are not those of this compiler, so the file passes
/// only when compatibility errors are ignored.
void writeIncompatiblePackage(llvm::StringRef path,
                              llvm::StringRef moduleName) {
  MLIRContext context;
  OpBuilder builder(&context);
  OwningOpRef<ModuleOp> module(
      ModuleOp::create(builder.getUnknownLoc(), moduleName));
  M::KGEN::MojoPrecompiledFileVersion mojoVer{0, 0, 0};
  M::KGEN::MojoPrecompiledFileVersion modularVer{0, 0, 0};
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  ASSERT_FALSE(ec) << ec.message();
  ASSERT_FALSE(
      M::KGEN::writePrecompiledFile(*module, mojoVer, modularVer, "xxxx", os)
          .failed());
}

std::unique_ptr<llvm::MemoryBuffer> loadCached(PrecompiledPackageCache &cache,
                                               llvm::StringRef path,
                                               bool ignoreIncompatible = true) {
  auto bufOrErr = cache.getOrLoad(path, ignoreIncompatible);
  EXPECT_FALSE(bufOrErr.isError()) << bufOrErr.getError();
  if (bufOrErr.isError())
    return nullptr;
  return std::move(*bufOrErr);
}

} // namespace

// Holding every returned buffer below keeps its memory alive, so a buffer that
// starts at a new address was read again rather than allocated over a freed
// one.

TEST(PrecompiledPackageCacheTest, testReusesBufferUntilFileChanges) {
  PrecompiledPackageCache cache;
  TempDir dir;
  std::string path = dir.file("pkg.mojopkg");
  writeIncompatiblePackage(path, "a");

  auto first = loadCached(cache, path);
  auto second = loadCached(cache, path);
  ASSERT_TRUE(first && second);
  EXPECT_EQ(first->getBuffer().substr(0, 4), "ML\xEFR");
  EXPECT_EQ(first->getBufferIdentifier(), path);
  // A hit shares the cached bytes rather than copying them.
  EXPECT_EQ(first->getBufferStart(), second->getBufferStart());

  // Rebuild the package with a different size, which the cache detects even
  // on file systems with coarse modification times.
  uint64_t oldSize = 0, newSize = 0;
  ASSERT_FALSE(llvm::sys::fs::file_size(path, oldSize));
  writeIncompatiblePackage(path, "a_module_with_a_much_longer_name");
  ASSERT_FALSE(llvm::sys::fs::file_size(path, newSize));
  ASSERT_NE(oldSize, newSize);

  auto rebuilt = loadCached(cache, path);
  ASSERT_TRUE(rebuilt);
  EXPECT_NE(rebuilt->getBufferStart(), first->getBufferStart());
  // Buffers returned before the rebuild stay valid.
  EXPECT_EQ(first->getBuffer().substr(0, 4), "ML\xEFR");
}

TEST(PrecompiledPackageCacheTest, testRevalidatesUnvalidatedEntries) {
  if (llvm::sys::Process::GetEnv("MOJO_NO_VALIDATE_MOJOPKG"))
    GTEST_SKIP() << "MOJO_NO_VALIDATE_MOJOPKG disables validation";

  PrecompiledPackageCache cache;
  TempDir dir;
  std::string path = dir.file("pkg.mojopkg");
  writeIncompatiblePackage(path, "a");

  // Loading with compatibility errors ignored caches the file unvalidated...
  ASSERT_TRUE(loadCached(cache, path, /*ignoreIncompatible=*/true));
  // ...so a caller that needs validation still gets the error.
  auto strict =
      cache.getOrLoad(path, /*ignoreIncompatiblePrecompiledFiles=*/false);
  ASSERT_TRUE(strict.isError());
  EXPECT_NE(llvm::StringRef(strict.getError()).find("incompatible"),
            llvm::StringRef::npos);
}

TEST(PrecompiledPackageCacheTest, testEvictsLeastRecentlyUsed) {
  // One more file than the cache holds.
  constexpr int kNumFiles = 3;
  PrecompiledPackageCache cache(/*maxEntries=*/kNumFiles - 1);
  TempDir dir;
  std::vector<std::string> paths;
  for (int i = 0; i < kNumFiles; ++i) {
    paths.push_back(dir.file("pkg" + std::to_string(i) + ".mojopkg"));
    writeIncompatiblePackage(paths.back(), "m" + std::to_string(i));
  }

  std::vector<std::unique_ptr<llvm::MemoryBuffer>> held;
  for (const std::string &path : paths) {
    held.push_back(loadCached(cache, path));
    ASSERT_TRUE(held.back());
  }

  // The last file is still cached; the first, least recently used, was
  // evicted to make room for it.
  auto last = loadCached(cache, paths.back());
  auto first = loadCached(cache, paths.front());
  ASSERT_TRUE(last && first);
  EXPECT_EQ(last->getBufferStart(), held.back()->getBufferStart());
  EXPECT_NE(first->getBufferStart(), held.front()->getBufferStart());
}

TEST(PrecompiledPackageCacheTest, testBufferOutlivesCache) {
  TempDir dir;
  std::string path = dir.file("pkg.mojopkg");
  writeIncompatiblePackage(path, "a");

  std::unique_ptr<llvm::MemoryBuffer> buffer;
  {
    PrecompiledPackageCache cache;
    buffer = loadCached(cache, path);
  }
  ASSERT_TRUE(buffer);
  EXPECT_EQ(buffer->getBuffer().substr(0, 4), "ML\xEFR");
}
