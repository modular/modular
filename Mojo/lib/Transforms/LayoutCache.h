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

#ifndef MOJO_TRANSFORMS_LAYOUTCACHE_H
#define MOJO_TRANSFORMS_LAYOUTCACHE_H

#include "Support/MDialect/MAttrs.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace M::KGEN {

/// The layout queries of `DataLayoutInterface` and `POP`, each answered once.
///
/// A query is pure in its target and its type, so the cache keeps the answer
/// and returns it on a repeat. The cost of a miss is the reason to keep it: a
/// `kgen.struct` resolves its parameter list and lays out every element on
/// each query, and a nested struct repeats that walk at each level.
///
/// Create one in a pass that asks for the layout of the same type many times,
/// such as once per access and again on each iteration of a fixpoint, and
/// hand it to the functions that query.
///
/// TODO: make this an MLIR analysis. The pass manager then keeps it between
/// passes, and a pass reuses the answers that an earlier pass computed. No
/// transform makes an answer stale, so the analysis is never invalidated.
class LayoutCache {
public:
  std::optional<int64_t> getTypeStoreSize(TargetInfoAttr target,
                                          mlir::Type type);
  std::optional<int64_t> getTypeAllocSize(TargetInfoAttr target,
                                          mlir::Type type);
  std::optional<int64_t> getTypeABIAlign(TargetInfoAttr target,
                                         mlir::Type type);
  std::optional<llvm::SmallVector<int64_t>>
  getAggregateElementOffsets(TargetInfoAttr target, mlir::Type aggregate);

private:
  using Key = std::pair<TargetInfoAttr, mlir::Type>;

  llvm::DenseMap<Key, std::optional<int64_t>> sizes;
  llvm::DenseMap<Key, std::optional<int64_t>> aligns;
  llvm::DenseMap<Key, std::optional<llvm::SmallVector<int64_t>>> offsets;
};

} // namespace M::KGEN

#endif // MOJO_TRANSFORMS_LAYOUTCACHE_H
