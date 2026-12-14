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

#ifndef KGEN_COMPILERCACHES_H
#define KGEN_COMPILERCACHES_H

#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <utility>

namespace M::KGEN {

/// Thread-safe cache from `KeyT` to `ValueT`, by default the opaque pointer of
/// an attribute or type. Entries are pure functions of uniqued values, so they
/// never go stale.
template <typename KeyT, typename ValueT = const void *>
class ShardedCache {
public:
  std::optional<ValueT> lookup(const KeyT &key) {
    Shard &shard = getShard(key);
    std::shared_lock<std::shared_mutex> lock(shard.mutex);
    auto it = shard.map.find(key);
    if (it == shard.map.end())
      return std::nullopt;
    return it->second;
  }

  /// Records `value` for `key` and returns the stored value; the first entry
  /// wins when threads race.
  ValueT insert(const KeyT &key, ValueT value) {
    Shard &shard = getShard(key);
    std::unique_lock<std::shared_mutex> lock(shard.mutex);
    return shard.map.try_emplace(key, value).first->second;
  }

  /// Returns the value for `key`, computing and recording it on a miss.
  /// `compute` runs without a lock held, so it may look up and insert entries
  /// in this cache, including `key`; the entry stored first is returned.
  template <typename ComputeFn>
  ValueT getOrCompute(const KeyT &key, ComputeFn &&compute) {
    if (std::optional<ValueT> hit = lookup(key))
      return *hit;
    return insert(key, std::forward<ComputeFn>(compute)());
  }

private:
  // Sharded to avoid one global lock.
  static constexpr size_t numShards = 64;
  struct Shard {
    std::shared_mutex mutex;
    llvm::DenseMap<KeyT, ValueT> map;
  };

  Shard &getShard(const KeyT &key) {
    return shards[llvm::DenseMapInfo<KeyT>::getHashValue(key) % numShards];
  }

  std::array<Shard, numShards> shards;
};

/// What `ParameterEvaluator` can do to an attribute or type.
struct EvaluatorValueFacts {
  /// The greatest depth of a free index reference, if the value has one.
  std::optional<int32_t> freeIndexDepth;
  /// True if a binding or a fold can change the value at any depth.
  bool isRewritable = false;
  /// True if the value holds an expression that the evaluation context folds.
  /// Such an expression can fold further once more declarations resolve.
  bool hasContextualExpr = false;
};

/// Caches for pure helpers of the parameter machinery. Every parser state on an
/// `MLIRContext` shares one instance, owned through the `shared_ptr` that
/// `getOrCreate` returns; it lives until the last owner releases it. Helpers
/// that only have the context find it with `get`, and compute without caching
/// when no owner is alive.
class CompilerCaches {
public:
  /// Returns the caches of `context`, or null if no owner is alive.
  static CompilerCaches *get(mlir::MLIRContext *context);

  /// Returns the caches shared by all owners on `context`, creating them for
  /// the first one.
  static std::shared_ptr<CompilerCaches>
  getOrCreate(mlir::MLIRContext *context);

  /// Returns `compute()`, memoized in the `cache` member of the caches of
  /// `context`. Computes without caching when no owner is alive.
  template <typename CacheT, typename KeyT, typename ComputeFn>
  static auto getOrCompute(mlir::MLIRContext *context,
                           CacheT CompilerCaches::*cache, const KeyT &key,
                           ComputeFn &&compute) {
    if (CompilerCaches *caches = get(context))
      return (caches->*cache)
          .getOrCompute(key, std::forward<ComputeFn>(compute));
    return std::forward<ComputeFn>(compute)();
  }

  /// Records `value` for `key` in the `cache` member of the caches of
  /// `context`. Does nothing when no owner is alive.
  template <typename CacheT, typename KeyT, typename ValueT>
  static void insert(mlir::MLIRContext *context, CacheT CompilerCaches::*cache,
                     const KeyT &key, const ValueT &value) {
    if (CompilerCaches *caches = get(context))
      (caches->*cache).insert(key, value);
  }

  /// Canonical forms, keyed by the value's opaque pointer.
  ShardedCache<const void *> canonical;
  /// Values with each stdlib `Origin` value spelled `{}`, keyed by the value's
  /// opaque pointer.
  ShardedCache<const void *> originNormalized;
  /// `IndexDepthAdjuster` results, keyed by the value, `adjustDepth` and
  /// `onlyAdjustIndexRef`.
  ShardedCache<std::tuple<const void *, int64_t, unsigned>> depthAdjust;
  /// `KGEN::isParameterizedType` and `KGEN::isParameterizedAttr` results,
  /// keyed by the type's or attribute's opaque pointer.
  ShardedCache<const void *, bool> parameterized;
  /// Facts that `ParameterEvaluator` uses to skip values it cannot change,
  /// keyed by the value's opaque pointer.
  ShardedCache<const void *, EvaluatorValueFacts> evaluatorFacts;

private:
  CompilerCaches() = default;
};

} // namespace M::KGEN

#endif // KGEN_COMPILERCACHES_H
