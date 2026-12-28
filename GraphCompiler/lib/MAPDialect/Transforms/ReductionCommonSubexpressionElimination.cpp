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
// Common subexpression elimination across the phases of a rowwise kernel. A
// value every phase computes from the reduced input is computed once per
// element in a `map.iter.tile`, the tile the Row loads, and each phase reads it
// back instead of computing it again:
//
//   map.iter.reduce index (%i) {          %c = map.iter.tile index (%k) {
//     %v = mul(%x[%i], %s[%i])              %v = mul(%x[%k], %s[%k])
//     ...                           =>      map.yield %v
//   }                                     }
//   map.iter.map index (%j) {             map.iter.reduce index (%i) {
//     %v = mul(%x[%j], %s[%j])              %v = map.iter.tile.load %c[%i]
//     ...                                   ...
//   }                                     }
//                                         map.iter.map index (%j) {
//                                           %v = map.iter.tile.load %c[%j]
//                                           ...
//
// First, a value the map phase computes at its element and again at another
// element of the row, in a concat select's regions, is computed once per
// element in a shared `map.iter.cache`. The regions read the row the cache
// keeps, `offset` elements away (rotate-half reads each element's partner).
// A value only the regions compute, at several elements, is shared the same
// way (x1 * cos - x2 * sin):
//
//   map.iter.map index (%j) {             %c = map.iter.cache index (%i) {
//     %n = f(%x[%j])                        %n = f(%x[%i])
//     select(%j) {                  =>      map.yield %n
//       (%a) { f(%x[slice(%a)]) }         } {shared = true}
//     } ...                               map.iter.map index (%j) {
//   }                                       %n = map.iter.cache.load %c[%j]
//                                           select(%j) {
//                                             (%a) { map.iter.cache.load
//                                                      %c[%j] offset(64) }
//                                           } ...
//
//===----------------------------------------------------------------------===//

#include "GraphCompiler/MAPDialect/Dialect/MAPOpInterfaces.h"
#include "GraphCompiler/MAPDialect/Dialect/MAPOps.h"
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h"
#include "Support/AssertStream.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

using namespace M;
using namespace mlir;

namespace M::MAP {

#define GEN_PASS_DEF_REDUCTIONCOMMONSUBEXPRESSIONELIMINATION
#include "GraphCompiler/MAPDialect/Transforms/MAPTransforms.h.inc"

namespace {

// Answers two questions about the values a rowwise phase computes for one
// element of the row, and remembers the answers:
//
//   isComputedPerElement(v, %i)   Is `v` computed from the element at `%i`
//                                 alone: loads at `%i`, constants, and
//                                 elementwise calls on those values?
//
//   areEquivalent(a, %i, b, %j)   Do `a` at `%i` and `b` at `%j` compute the
//                                 same value?
//
//   map.iter.reduce index (%i) {       map.iter.map index (%j) {
//     %x = map.load %t[%i]               %y = map.load %t[%j]
//     %a = Exp(%x)            <==>       %b = Exp(%y)
//
// `areEquivalent` compares each pair of operations with `OperationEquivalence`
// and their operands recursively, `%i` matching `%j`.
class PerElementComputationAnalysis {
public:
  bool isComputedPerElement(Value value, Value index) {
    if (auto it = perElement.find(value); it != perElement.end())
      return it->second;
    Operation *definition = value.getDefiningOp();
    bool result = false;
    if (value == index)
      result = true;
    else if (auto transform =
                 dyn_cast_if_present<IndexTransformOpInterface>(definition))
      result = definition->getNumOperands() == 1 &&
               isComputedPerElement(transform.getIndex(), index);
    else if (auto load = dyn_cast_if_present<LoadOp>(definition))
      result = isComputedPerElement(load.getIndex(), index);
    else if (isa_and_present<ConstantScalarOp>(definition))
      result = true;
    else if (auto call = dyn_cast_if_present<CallElementwiseOp>(definition))
      result = llvm::all_of(call.getArgs(), [&](Value argument) {
        return isComputedPerElement(argument, index);
      });
    return perElement[value] = result;
  }

  bool areEquivalent(Value lhs, Value lhsIndex, Value rhs, Value rhsIndex) {
    if (lhs == rhs || (lhs == lhsIndex && rhs == rhsIndex))
      return true;
    if (auto it = equivalent.find({lhs, rhs}); it != equivalent.end())
      return it->second;
    auto lhsResult = dyn_cast<OpResult>(lhs),
         rhsResult = dyn_cast<OpResult>(rhs);
    bool result =
        lhsResult && rhsResult &&
        lhsResult.getResultNumber() == rhsResult.getResultNumber() &&
        OperationEquivalence::isEquivalentTo(
            lhsResult.getOwner(), rhsResult.getOwner(),
            [&](Value lhsOperand, Value rhsOperand) {
              return success(
                  areEquivalent(lhsOperand, lhsIndex, rhsOperand, rhsIndex));
            },
            /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
    return equivalent[{lhs, rhs}] = result;
  }

private:
  llvm::DenseMap<Value, bool> perElement;
  llvm::DenseMap<std::pair<Value, Value>, bool> equivalent;
};

bool isLoadAtIndex(Operation *op, Value tensor, Value index) {
  auto load = dyn_cast<LoadOp>(op);
  return load && load.getTensor() == tensor && load.getIndex() == index;
}

// Whether `phase`, once it reads `copies` from the tile, no longer loads
// `tensor` at its index.
bool readsTensorOnlyThroughCopies(RowwisePhaseOpInterface phase, Value tensor,
                                  ArrayRef<Value> copies) {
  SmallVector<Value> worklist;
  phase->walk([&](Operation *op) {
    if (op != phase && !wouldOpBeTriviallyDead(op))
      llvm::append_range(worklist, op->getOperands());
  });
  llvm::DenseSet<Operation *> live;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    Operation *def = v.getDefiningOp();
    if (llvm::is_contained(copies, v) || !def ||
        !phase->isProperAncestor(def) || !live.insert(def).second)
      continue;
    if (isLoadAtIndex(def, tensor, phase.getIndexArg()))
      return false;
    llvm::append_range(worklist, def->getOperands());
  }
  return true;
}

struct TileValue {
  // An element expression of the first fold.
  Value value;
  // Its copies in every phase, `value` included.
  SmallVector<Value> copies;
};

// The row's tile. Of the first fold's element expressions over
// `tensor` that every phase computes wherever it reads `tensor`, take the one
// with the narrowest type, then the most operations: a wider one would widen
// the tile, a smaller one would recompute work in every phase. The load itself
// always qualifies.
std::optional<TileValue>
chooseTileValue(ArrayRef<RowwisePhaseOpInterface> phases, Value tensor) {
  RowwisePhaseOpInterface first = phases.front();
  PerElementComputationAnalysis analysis;
  std::optional<TileValue> best;
  unsigned bestBits = 0, bestSize = 0;
  for (Operation &op : first->getRegion(0).front().without_terminator()) {
    for (Value value : op.getResults()) {
      if (!value.getType().isIntOrFloat() ||
          !analysis.isComputedPerElement(value, first.getIndexArg()))
        continue;
      llvm::SetVector<Operation *> operations =
          first.collectOperationsComputing(value);
      if (llvm::none_of(operations, [&](Operation *o) {
            return isLoadAtIndex(o, tensor, first.getIndexArg());
          }))
        continue;
      TileValue candidate{value, {}};
      bool everywhere = llvm::all_of(phases, [&](RowwisePhaseOpInterface p) {
        size_t begin = candidate.copies.size();
        p->walk([&](Operation *o) {
          for (Value w : o->getResults())
            if (analysis.areEquivalent(value, first.getIndexArg(), w,
                                       p.getIndexArg()))
              candidate.copies.push_back(w);
        });
        return readsTensorOnlyThroughCopies(
            p, tensor, ArrayRef(candidate.copies).drop_front(begin));
      });
      if (!everywhere)
        continue;
      unsigned bits = value.getType().getIntOrFloatBitWidth();
      unsigned size = operations.size();
      if (!best || bits < bestBits || (bits == bestBits && size > bestSize)) {
        best = std::move(candidate);
        bestBits = bits;
        bestSize = size;
      }
    }
  }
  return best;
}

// Computes `tile.value` in a `map.iter.tile` at the start of `row`, and
// makes each copy read it.
void createTileForValue(RowwiseOpInterface row, RowwisePhaseOpInterface first,
                        const TileValue &tile) {
  Location loc = row->getLoc();
  Type type = tile.value.getType();
  OpBuilder builder = OpBuilder::atBlockBegin(&row->getRegion(0).front());
  auto tileOp = IterTileOp::create(builder, loc, type);
  Block *block = builder.createBlock(&tileOp.getBody(), {},
                                     {first.getIndexArg().getType()}, {loc});
  IRMapping mapping;
  mapping.map(first.getIndexArg(), block->getArgument(0));
  SmallVector<Operation *> operations =
      first.collectOperationsComputing(tile.value).takeVector();
  llvm::sort(operations,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *op : operations) {
    // A constant the phase reads from the row comes after the tile.
    for (Value operand : op->getOperands())
      if (auto constant = operand.getDefiningOp<ConstantScalarOp>();
          constant && !mapping.contains(operand) &&
          !first->isProperAncestor(constant))
        builder.clone(*constant, mapping);
    builder.clone(*op, mapping);
  }
  YieldOp::create(builder, loc, mapping.lookup(tile.value));

  for (Value copy : tile.copies) {
    Operation *def = copy.getDefiningOp();
    builder.setInsertionPoint(def);
    copy.replaceAllUsesWith(
        IterTileLoadOp::create(
            builder, copy.getLoc(), type, tileOp.getResult(),
            def->getParentOfType<RowwisePhaseOpInterface>().getIndexArg())
            .getResult());
  }
}

// Erases the operations of `region` and its nested regions that nothing reads.
void eraseDeadOperations(Region &region) {
  for (Operation &op : llvm::make_early_inc_range(
           llvm::reverse(region.front().getOperations()))) {
    for (Region &inner : op.getRegions())
      eraseDeadOperations(inner);
    if (isOpTriviallyDead(&op))
      op.erase();
  }
}

void createRowTileForReducedInput(RowwiseOpInterface row) {
  Block &body = row->getRegion(0).front();
  if (!body.getOps<IterTileOp>().empty())
    return;
  // A phase that reads a cache gets the cache, not the tile, so it keeps its
  // own loads of the input.
  SmallVector<RowwisePhaseOpInterface> phases;
  for (RowwisePhaseOpInterface phase : body.getOps<RowwisePhaseOpInterface>())
    if (!phase.getReadCache())
      phases.push_back(phase);
  if (phases.empty() || !isa<IterReduceOp>(phases.front()))
    return;

  // The input the first fold loads first at its own index.
  RowwisePhaseOpInterface first = phases.front();
  Value tensor;
  first->walk([&](LoadOp load) {
    if (load.getIndex() != first.getIndexArg())
      return WalkResult::advance();
    tensor = load.getTensor();
    return WalkResult::interrupt();
  });
  if (!tensor)
    return;

  std::optional<TileValue> tile = chooseTileValue(phases, tensor);
  ASSERT_STREAM(tile, << "the load of the reduced input always qualifies");
  createTileForValue(row, first, *tile);
  for (RowwisePhaseOpInterface phase : phases)
    eraseDeadOperations(phase->getRegion(0));
}

// Where an index reads along the row: how far it moves from the phase's
// index, and which of its coordinates is the row's.
struct RowPosition {
  int64_t shift;
  int64_t coordinate;
};

// Where `index` reads along the row from `phaseIndex`, the other coordinates
// kept: through a concat select's region on the row's coordinate, which runs
// at its index minus the extents before it, a slice that moves only that
// coordinate, and any index op that keeps the coordinates in order, as a
// reshape adding unit dims does. A transpose of other dims reads another row.
std::optional<RowPosition> findPositionAlongRow(Value index, Value phaseIndex,
                                                int64_t axis) {
  if (index == phaseIndex)
    return RowPosition{0, axis};
  if (auto arg = dyn_cast<BlockArgument>(index)) {
    auto select = dyn_cast<ConcatSelectOp>(arg.getOwner()->getParentOp());
    if (!select)
      return std::nullopt;
    std::optional<RowPosition> position =
        findPositionAlongRow(select.getIndex(), phaseIndex, axis);
    if (!position || select.getSpec().getAxis() != position->coordinate)
      return std::nullopt;
    unsigned region = arg.getOwner()->getParent()->getRegionNumber();
    for (MOSH::ShapeAttr input :
         select.getSpec().getInputShapes().take_front(region)) {
      std::optional<int64_t> extent =
          MOSH::ShapeAttr::getStaticDim(input[position->coordinate]);
      if (!extent)
        return std::nullopt;
      position->shift -= *extent;
    }
    return position;
  }
  auto transform = index.getDefiningOp<IndexTransformOpInterface>();
  if (!transform)
    return std::nullopt;
  std::optional<RowPosition> position =
      findPositionAlongRow(transform.getIndex(), phaseIndex, axis);
  if (!position)
    return std::nullopt;
  if (auto slice = dyn_cast<SliceIndexOpInterface>(transform.getOperation())) {
    SliceSpecAttr spec = slice.getSpec();
    for (auto [d, start, step] : llvm::enumerate(spec.getStarts().asArrayRef(),
                                                 spec.getSteps().asArrayRef()))
      if (step != 1 || ShapedType::isDynamic(start) ||
          (static_cast<int64_t>(d) != position->coordinate && start != 0))
        return std::nullopt;
    position->shift += spec.getStarts()[position->coordinate];
    return position;
  }
  int64_t rank = cast<IndexType>(transform.getIndex().getType()).getRank();
  std::optional<SmallVector<int64_t>> coordinates = transform.mapLoopDims(
      llvm::to_vector(llvm::seq<int64_t>(0, rank)), std::nullopt);
  if (!coordinates)
    return std::nullopt;
  SmallVector<int64_t> kept =
      llvm::to_vector(llvm::make_filter_range(*coordinates, [](int64_t c) {
        return c != IndexTransformOpInterface::kPinnedCoordinate;
      }));
  if (!llvm::is_sorted(kept) ||
      std::adjacent_find(kept.begin(), kept.end()) != kept.end())
    return std::nullopt;
  auto row = llvm::find(*coordinates, position->coordinate);
  if (row == coordinates->end())
    return std::nullopt;
  position->coordinate = row - coordinates->begin();
  return position;
}

struct ShiftedCopy {
  Value value;
  int64_t offset;
};

// A value a map phase computes from a load at `index`, `offset` elements
// from its own, and its copies at other elements of the row.
struct ValueSharedAlongRow {
  Value value;
  Value index;
  int64_t offset;
  SmallVector<ShiftedCopy> copies;
};

// Values `phase` computes from a load, without nested regions, so a cache
// can compute them instead.
SmallVector<Value> collectValuesComputedFromLoads(IterMapOp phase) {
  auto rowPhase = cast<RowwisePhaseOpInterface>(*phase);
  SmallVector<Value> values;
  for (Operation &op : phase.getBody().front()) {
    if (op.getNumResults() != 1 || !op.getResult(0).getType().isIntOrFloat())
      continue;
    llvm::SetVector<Operation *> operations =
        rowPhase.collectOperationsComputing(op.getResult(0));
    if (llvm::any_of(operations, llvm::IsaPred<LoadOp>) &&
        llvm::none_of(operations,
                      [](Operation *o) { return o->getNumRegions(); }))
      values.push_back(op.getResult(0));
  }
  return values;
}

// The shape `index` addresses: a transform's input shape, or a concat select
// region's input. Null elsewhere.
MOSH::ShapeAttr getShapeAddressedByIndex(Value index) {
  if (auto transform = index.getDefiningOp<IndexTransformOpInterface>())
    return transform.getInShape();
  auto arg = dyn_cast<BlockArgument>(index);
  auto select =
      arg ? dyn_cast<ConcatSelectOp>(arg.getOwner()->getParentOp()) : nullptr;
  if (!select)
    return {};
  return select.getSpec()
      .getInputShapes()[arg.getOwner()->getParent()->getRegionNumber()];
}

// Whether a cache can compute `copy`, which a select's region computes from a
// load at `index`: it reads no other index (no argument of the phase or of a
// region in it) and holds no region.
bool canCacheComputationFromIndex(Value copy, Value index,
                                  RowwisePhaseOpInterface phase) {
  llvm::SetVector<Operation *> operations =
      phase.collectOperationsComputing(copy, index);
  return llvm::any_of(operations, llvm::IsaPred<LoadOp>) &&
         llvm::none_of(operations, [&](Operation *op) {
           return op->getNumRegions() ||
                  llvm::any_of(op->getOperands(), [&](Value operand) {
                    auto arg = dyn_cast<BlockArgument>(operand);
                    return arg && operand != index &&
                           phase->isAncestor(arg.getOwner()->getParentOp());
                  });
         });
}

// A cache derived from a select region must also serve another computation in
// the phase. A consumer unique to one region can stay in that region.
bool hasEquivalentRegionCopy(Value value, Value valueIndex,
                             RowwisePhaseOpInterface phase, IterRowwiseOp row) {
  Operation *original = value.getDefiningOp();
  WalkResult found = phase->walk([&](Operation *op) {
    if (op == original || op->getName() != original->getName() ||
        op->getNumResults() != 1)
      return WalkResult::advance();
    auto select = op->getParentOfType<ConcatSelectOp>();
    if (!select || !phase->isProperAncestor(select))
      return WalkResult::advance();
    Value candidate = op->getResult(0);
    for (Operation *def : phase.collectOperationsComputing(candidate)) {
      for (Value candidateIndex : def->getOperands()) {
        if (candidateIndex.getType() != valueIndex.getType() ||
            getShapeAddressedByIndex(candidateIndex) != row.getShape() ||
            !findPositionAlongRow(candidateIndex, phase.getIndexArg(),
                                  row.getAxis()))
          continue;
        PerElementComputationAnalysis analysis;
        if (analysis.areEquivalent(value, valueIndex, candidate,
                                   candidateIndex) &&
            canCacheComputationFromIndex(candidate, candidateIndex, phase))
          return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return found.wasInterrupted();
}

// The value of `phase` whose copies its concat selects on the row's axis
// compute at other elements of the row, in their regions. The outermost copy
// counts, and all counted copies must be of one value: a row has one cache. The
// value is one the phase computes at its own element, or, when none matches,
// the first copy the regions compute from an index over the row, as when every
// read of it is in a region (x1 * cos - x2 * sin). A region copy that no other
// computation in the phase matches does not count, so the search continues
// into its operands: in -x2 next to x1, the copies of x count.
std::optional<ValueSharedAlongRow> findValueSharedAlongRow(IterRowwiseOp row,
                                                           IterMapOp phase) {
  auto rowPhase = cast<RowwisePhaseOpInterface>(*phase);
  Value index = rowPhase.getIndexArg();
  SmallVector<Value> candidates = collectValuesComputedFromLoads(phase);
  auto searchCopies = [&](bool fromRegions) {
    std::optional<ValueSharedAlongRow> shared;
    bool conflict = false;
    // Records `copy` when it is a copy of the value at an index moved along
    // the row. A copy that reads a value the phase computes at its own
    // element isn't one.
    auto recordShiftedCopy = [&](Value copy, Region &region) {
      llvm::SetVector<Operation *> operations =
          rowPhase.collectOperationsComputing(copy);
      if (llvm::any_of(operations, [&](Operation *def) {
            return llvm::any_of(def->getOperands(), [&](Value operand) {
              return rowPhase->isAncestor(
                         operand.getParentRegion()->getParentOp()) &&
                     !region.isAncestor(operand.getParentRegion());
            });
          }))
        return false;
      for (Operation *def : operations)
        for (Value moved : def->getOperands()) {
          std::optional<RowPosition> position =
              moved.getType() == index.getType()
                  ? findPositionAlongRow(moved, index, row.getAxis())
                  : std::nullopt;
          if (!position || (!fromRegions && position->shift == 0))
            continue;
          int64_t offset = position->shift;
          // `same` memoizes per pair of values, for one pair of indices.
          PerElementComputationAnalysis analysis;
          if (fromRegions) {
            if (getShapeAddressedByIndex(moved) != row.getShape() ||
                !canCacheComputationFromIndex(copy, moved, rowPhase))
              continue;
            if (shared && analysis.areEquivalent(copy, moved, shared->value,
                                                 shared->index)) {
              shared->copies.push_back({copy, offset});
              return true;
            }
            if (!hasEquivalentRegionCopy(copy, moved, rowPhase, row))
              continue;
            if (shared)
              conflict = true;
            else
              shared = ValueSharedAlongRow{copy, moved, offset, {}};
            return true;
          }
          for (Value value : candidates) {
            if (!analysis.areEquivalent(copy, moved, value, index))
              continue;
            conflict |= shared && shared->value != value;
            if (!shared)
              shared = ValueSharedAlongRow{value, index, 0, {}};
            shared->copies.push_back({copy, offset});
            return true;
          }
        }
      return false;
    };
    phase.walk([&](ConcatSelectOp select) {
      std::optional<RowPosition> position =
          findPositionAlongRow(select.getIndex(), index, row.getAxis());
      if (!position || position->shift != 0 ||
          select.getSpec().getAxis() != position->coordinate)
        return;
      for (Region &region : select.getInputs()) {
        SmallVector<Operation *> operations;
        region.walk([&](Operation *op) { operations.push_back(op); });
        llvm::DenseSet<Operation *> covered;
        for (Operation *op : llvm::reverse(operations))
          if (!covered.contains(op) && op->getNumResults() == 1 &&
              recordShiftedCopy(op->getResult(0), region)) {
            llvm::SetVector<Operation *> inner =
                rowPhase.collectOperationsComputing(op->getResult(0));
            covered.insert(inner.begin(), inner.end());
          }
      }
    });
    return std::make_pair(shared, conflict);
  };
  auto [shared, conflict] = searchCopies(/*fromRegions=*/false);
  if (!shared)
    std::tie(shared, conflict) = searchCopies(/*fromRegions=*/true);
  if (conflict || !shared || shared->copies.empty())
    return std::nullopt;
  return shared;
}

// Computes `shared.value` in a shared cache before `phase`, which reads it
// and its copies where they are along the row.
void createSharedCacheForValue(IterMapOp phase,
                               const ValueSharedAlongRow &shared) {
  Location loc = phase.getLoc();
  Value index = cast<RowwisePhaseOpInterface>(*phase).getIndexArg();
  Type type = shared.value.getType();
  OpBuilder builder(phase);
  auto cache = IterCacheOp::create(builder, loc, type, /*shared=*/true);
  Block *block =
      builder.createBlock(&cache.getBody(), {}, {index.getType()}, {loc});
  YieldOp::create(
      builder, loc,
      cast<RowwisePhaseOpInterface>(*phase).cloneComputationAtIndex(
          builder, shared.value, shared.index, block->getArgument(0)));

  auto readAt = [&](Value value, int64_t offset) {
    builder.setInsertionPoint(value.getDefiningOp());
    value.replaceAllUsesWith(IterCacheLoadOp::create(builder, value.getLoc(),
                                                     type, cache.getResult(),
                                                     index, offset)
                                 .getResult());
  };
  readAt(shared.value, shared.offset);
  for (const ShiftedCopy &copy : shared.copies)
    readAt(copy.value, copy.offset);
  eraseDeadOperations(phase.getBody());
}

void cacheValuesSharedAlongRow(RowwiseOpInterface rowOp) {
  auto row = dyn_cast<IterRowwiseOp>(*rowOp);
  Block &body = rowOp->getRegion(0).front();
  // A row has one cache, which follows a fold and comes before the tile.
  if (!row || !body.getOps<IterCacheOp>().empty() ||
      !body.getOps<IterTileOp>().empty() ||
      body.getOps<IterReduceOp>().empty() || body.getOps<IterMapOp>().empty())
    return;
  IterMapOp phase;
  for (IterMapOp map : body.getOps<IterMapOp>())
    phase = map;
  if (std::optional<ValueSharedAlongRow> shared =
          findValueSharedAlongRow(row, phase))
    createSharedCacheForValue(phase, *shared);
}

struct ReductionCommonSubexpressionEliminationPass
    : public impl::ReductionCommonSubexpressionEliminationBase<
          ReductionCommonSubexpressionEliminationPass> {
  using Base::Base;

  void runOnOperation() override {
    getOperation().walk([](RowwiseOpInterface row) {
      cacheValuesSharedAlongRow(row);
      createRowTileForReducedInput(row);
    });
  }
};

} // namespace

} // namespace M::MAP
