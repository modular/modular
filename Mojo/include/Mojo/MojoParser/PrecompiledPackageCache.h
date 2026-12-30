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
//
// A cache of the MLIR bytecode read from precompiled packages.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_MOJOPARSER_PRECOMPILEDPACKAGECACHE_H
#define KGEN_MOJOPARSER_PRECOMPILEDPACKAGECACHE_H

#include "Support/ErrorOr.h"
#include "Support/SymbolExport.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cstddef>
#include <memory>

namespace M::KGEN::LIT {

/// Keeps the MLIR bytecode of recently imported precompiled packages, read and
/// decompressed, for reuse across parses. Its owner decides how long it lives
/// and hands it to the parser through FrontendOptions::precompiledPackageCache.
///
/// An entry is reused only while the file's identity, modification time and
/// size are unchanged, so a rebuilt package is read again. It is safe to use
/// from several threads at once.
class MODULAR_CXX_EXPORT PrecompiledPackageCache {
public:
  /// Creates a cache that holds at most `maxEntries` packages, evicting the
  /// least recently used one to make room.
  explicit PrecompiledPackageCache(size_t maxEntries = 32);
  ~PrecompiledPackageCache();

  /// Reads the precompiled file at `path` and returns its MLIR buffer, like
  /// getMLIRBufferFromPrecompiledFile, from the cache when it holds the file.
  /// The returned buffer keeps the cached data alive, and may outlive both
  /// the cache entry and the cache.
  ErrorOr<std::unique_ptr<llvm::MemoryBuffer>>
  getOrLoad(llvm::StringRef path, bool ignoreIncompatiblePrecompiledFiles);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

} // namespace M::KGEN::LIT

#endif // KGEN_MOJOPARSER_PRECOMPILEDPACKAGECACHE_H
