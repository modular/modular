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

#include "LayoutCache.h"

#include "Mojo/POPDialect/POPUtils.h"
#include "Support/MDialect/MTypeInterfaces.h"
#include "llvm/Support/MathExtras.h"

using namespace M;
using namespace M::KGEN;

std::optional<int64_t> LayoutCache::getTypeStoreSize(TargetInfoAttr target,
                                                     mlir::Type type) {
  Key k(target, type);
  if (auto it = sizes.find(k); it != sizes.end())
    return it->second;
  return sizes[k] = DataLayoutInterface::getTypeStoreSize(target, type);
}

std::optional<int64_t> LayoutCache::getTypeABIAlign(TargetInfoAttr target,
                                                    mlir::Type type) {
  Key k(target, type);
  if (auto it = aligns.find(k); it != aligns.end())
    return it->second;
  return aligns[k] = DataLayoutInterface::getTypeABIAlign(target, type);
}

std::optional<int64_t> LayoutCache::getTypeAllocSize(TargetInfoAttr target,
                                                     mlir::Type type) {
  std::optional<int64_t> size = getTypeStoreSize(target, type);
  std::optional<int64_t> align = getTypeABIAlign(target, type);
  if (!size || !align)
    return {};
  return llvm::alignTo(*size, *align);
}

std::optional<llvm::SmallVector<int64_t>>
LayoutCache::getAggregateElementOffsets(TargetInfoAttr target,
                                        mlir::Type aggregate) {
  Key k(target, aggregate);
  if (auto it = offsets.find(k); it != offsets.end())
    return it->second;
  return offsets[k] = POP::getAggregateElementOffsets(target, aggregate);
}
