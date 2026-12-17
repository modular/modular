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
// Where a pointer comes from, and whether two pointers can address the same
// object. `MemoryCopyOptimizer` and `CSE` both move an access past another
// operation, so both rest on this.
//
// TODO: MemorySSA answers which write a read sees. Once KGEN has it, drop the
// escape walk and the ordering helpers here, and ask it instead.
//
//===----------------------------------------------------------------------===//

#ifndef MOJO_LIB_TRANSFORMS_MEMORYLOCATION_H
#define MOJO_LIB_TRANSFORMS_MEMORYLOCATION_H

#include "LayoutCache.h"

#include "Mojo/KGENDialect/KGENOps.h"
#include "Support/MDialect/MAttrs.h"
#include "llvm/ADT/DenseMap.h"

namespace M::KGEN {

/// Where a pointer comes from. Distinctness rests on this alone, never on the
/// offsets.
enum class Base {
  /// Unresolved, most often a pointer a call returned. Distinct from nothing.
  Unknown,
  /// A `pop.stack_allocation` of this function, which `op` holds.
  Stack,
  /// A `pop.global_alloc`, whose symbol is `sym`.
  Global,
  /// A pointer the caller passed in.
  Argument,
};

/// A byte range: its base object, and the offset of its first byte from it.
struct Address {
  Base base = Base::Unknown;
  Operation *op = nullptr;
  Attribute sym;
  /// None when the walk crossed an offset it could not compute, and for an
  /// unresolved base. Only contiguity needs the number.
  std::optional<int64_t> offset = 0;
  /// Which argument the base is. Every argument shares a null `op`, so without
  /// this two of them compare as one object.
  BlockArgument arg;
  /// For an unresolved base, the operation that produced the pointer. An
  /// allocation made after it held no address anywhere, so the two cannot be
  /// one object.
  Operation *unresolvedDef = nullptr;

  explicit operator bool() const { return base != Base::Unknown; }

  /// Whether `other` is the same object, whatever the offset into it.
  bool sameObjectAs(const Address &other) const {
    return base == other.base && op == other.op && sym == other.sym &&
           arg == other.arg;
  }
};

/// The operations that hand an allocation's address out, keyed on the
/// allocation, so it may not outlive the function that owns one.
using EscapeCache = llvm::DenseMap<Operation *, SmallVector<Operation *>>;

/// Resolves `ptr` to the object it addresses and the byte offset into it, back
/// through the address arithmetic. A pointer that is not a stack allocation, a
/// global or an argument of the outermost function resolves to an unknown
/// `Address` that records where the walk stopped.
Address resolveAddress(Value ptr, TargetInfoAttr target, LayoutCache &layout);

/// Whether `a` and `b` address different objects, so a copy between them
/// cannot overlap.
///
/// Two allocations differ when they are different operations and two globals
/// when their symbols differ, and an allocation is distinct from an argument
/// bound before it existed. Two arguments may be one pointer, and an argument
/// may point at a global, so neither pair is distinct.
bool areDistinctObjects(const Address &a, const Address &b, EscapeCache &cache);

/// True if `op` carries an atomic ordering, the relaxed one included. No copy
/// run is built around a relaxed access, so the distinction buys nothing.
bool hasAtomicOrdering(Operation *op);

/// True if an access with this `isNonTemporal` attribute may be non-temporal.
/// A parametric attribute is unresolved and may become true, so it counts.
bool mightBeNonTemporal(Attribute isNonTemporal);

/// Whether `addr` is a stack allocation that `point` reaches only through a
/// pointer this analysis follows.
bool isPrivateStackAt(const Address &addr, Operation *point,
                      EscapeCache &cache);

/// Whether `op`, or anything its regions hold, may write a byte of the object
/// `addr` addresses. A backward walk stops at the first operation this
/// accepts, so one it cannot read counts as a write.
///
/// Each operation the check visits takes one from `budget`, and so does each
/// nested one. An empty budget counts as a write.
bool mayWriteObject(Operation *op, const Address &addr, TargetInfoAttr target,
                    EscapeCache &cache, LayoutCache &layout, unsigned &budget);

} // namespace M::KGEN

#endif // MOJO_LIB_TRANSFORMS_MEMORYLOCATION_H
