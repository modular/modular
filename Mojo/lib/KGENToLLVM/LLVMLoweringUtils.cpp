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

#include "LLVMLoweringUtils.h"
#include "Mojo/CODialect/COOps.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/POPDialect/POPAttrs.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Support/Compiler/MLIRDType.h"
#include "Support/MDialect/MAttrs.h"
#include "Support/MDialect/MTypeInterfaces.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Support/DebugStringHelper.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/xxhash.h"

using namespace M;
using namespace KGEN;
namespace LLVM = mlir::LLVM;

//===----------------------------------------------------------------------===//
// LLVMDataLayout
//===----------------------------------------------------------------------===//

/// Lay out the fields of `type` in order, each at the next offset aligned for
/// it. The fields of a packed struct are not aligned: each starts where the
/// field before it ends. Append the offset of each field to `offsets`, and
/// return the end of the last one.
static int64_t layOutFields(const LLVMDataLayout &dataLayout,
                            LLVM::LLVMStructType type,
                            SmallVectorImpl<int64_t> &offsets) {
  int64_t end = 0;
  for (Type field : type.getBody()) {
    int64_t align = type.isPacked() ? 1 : dataLayout.getTypeABIAlign(field);
    offsets.push_back(llvm::alignTo(end, align));
    end = offsets.back() + dataLayout.getTypeAllocSize(field);
  }
  return end;
}

int64_t LLVMDataLayout::getTypeSizeInBits(Type type) const {
  if (type.isIntOrFloat())
    return type.getIntOrFloatBitWidth();

  // Assert here to let fp8 types passes above.
  assert(LLVM::isCompatibleType(type) && "expected an LLVM type");

  if (auto ptrType = dyn_cast<LLVM::LLVMPointerType>(type)) {
    return target.getDataLayout().getPointerBitWidth(ptrType.getAddressSpace());
  }
  if (auto vecType = dyn_cast<VectorType>(type)) {
    return target.getDataLayout().getVectorBitWidth(
        vecType.getNumElements(), getTypeSizeInBits(vecType.getElementType()));
  }
  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type)) {
    return arrayType.getNumElements() *
           getTypeStoreSize(arrayType.getElementType()) * CHAR_BIT;
  }
  if (auto structType = dyn_cast<LLVM::LLVMStructType>(type)) {
    SmallVector<int64_t> offsets;
    int64_t size = layOutFields(*this, structType, offsets);
    if (structType.isPacked())
      return size * CHAR_BIT;
    int64_t strictest = 1;
    for (Type field : structType.getBody())
      strictest = std::max(strictest, getTypeABIAlign(field));
    return llvm::alignTo(size, strictest) * CHAR_BIT;
  }
  llvm::report_fatal_error("unsupported LLVM dialect type");
}

SmallVector<int64_t>
LLVMDataLayout::getStructFieldOffsets(LLVM::LLVMStructType type) const {
  SmallVector<int64_t> offsets;
  layOutFields(*this, type, offsets);
  return offsets;
}

void LLVMDataLayout::forEachLeaf(
    Type type, int64_t offset, bool openArrays, bool allowPacked,
    llvm::function_ref<void(Type, int64_t)> callback) const {
  // A type without size is not opened: an empty struct, a zero-length array,
  // or an array of either.
  if (getTypeAllocSize(type) == 0) {
    callback(type, offset);
    return;
  }

  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type);
      arrayType && openArrays) {
    Type elementType = arrayType.getElementType();
    int64_t elementSize = getTypeAllocSize(elementType);
    for (int64_t i = 0, e = arrayType.getNumElements(); i < e; ++i) {
      forEachLeaf(elementType, offset + i * elementSize, openArrays,
                  allowPacked, callback);
    }
    return;
  }

  if (auto structType = dyn_cast<LLVM::LLVMStructType>(type)) {
    assert((allowPacked || !structType.isPacked()) &&
           "packed structs are not supported; their fields may be unaligned");
    for (auto [fieldType, fieldOffset] : llvm::zip_equal(
             structType.getBody(), getStructFieldOffsets(structType))) {
      forEachLeaf(fieldType, offset + fieldOffset, openArrays, allowPacked,
                  callback);
    }
    return;
  }

  callback(type, offset);
}

std::pair<int64_t, Type>
LLVMDataLayout::getTypeABIAlignAndType(Type type) const {
  if (auto intType = dyn_cast<IntegerType>(type))
    return {target.getDataLayout().getIntegerABIAlign(intType.getWidth()),
            intType};
  if (auto fpType = dyn_cast<FloatType>(type))
    return {target.getDataLayout().getFloatABIAlign(fpType.getWidth()), fpType};

  // Assert here to let fp8 types passes above.
  assert(LLVM::isCompatibleType(type) && "expected an LLVM type");

  if (auto ptrType = dyn_cast<LLVM::LLVMPointerType>(type))
    return {
        target.getDataLayout().getPointerABIAlign(ptrType.getAddressSpace()),
        ptrType};
  if (auto vecType = dyn_cast<VectorType>(type))
    return {target.getDataLayout().getVectorABIAlign(
                vecType.getNumElements() *
                getTypeSizeInBits(vecType.getElementType())),
            vecType};
  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type))
    return getTypeABIAlignAndType(arrayType.getElementType());
  if (auto structType = dyn_cast<LLVM::LLVMStructType>(type)) {
    // As in LLVM, a packed struct is byte aligned, whatever the data layout
    // gives for aggregates.
    if (structType.isPacked())
      return {1, nullptr};

    std::pair<int64_t, Type> strictestPair(1, nullptr);
    for (Type type : structType.getBody()) {
      auto cur = getTypeABIAlignAndType(type);
      if (cur.first >= strictestPair.first)
        strictestPair = cur;
    }

    // Aggregates/structs can be ABI-aligned as a whole, as per the DL.
    strictestPair.first = std::max(
        strictestPair.first,
        static_cast<int64_t>(target.getDataLayout().getStructABIAlign()));
    return strictestPair;
  }
  llvm::report_fatal_error("unsupported LLVM dialect type");
}

namespace UnionStorage {

namespace {
/// A union member paired with the LLVM type it converts to. The payload size
/// and the storage fields are separate readings of the same set, so they are
/// derived from one conversion rather than accumulated side by side.
struct Member {
  Type kgenType;
  Type llvmType;
};

/// A part of a union member that is not a struct: a scalar, a vector, or an
/// array, at a byte offset in the member. The type is null if no union field
/// can hold the bytes without loss, or if another member has different data in
/// these bytes.
struct Leaf {
  int64_t offset;
  int64_t size;
  Type type;
};
} // namespace

/// Whether a value of `type` writes every byte of its allocation, and every
/// element of it does too. For example, false for `i1` (1 bit in a byte), for
/// an array of `i1`, and for `<3 x float>` (12 bytes in 16).
static bool fillsLeafStorage(const LLVMDataLayout &dl, Type type) {
  if (isa<LLVM::LLVMStructType>(type))
    return false;
  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type))
    return fillsLeafStorage(dl, arrayType.getElementType());
  if (auto vectorType = dyn_cast<VectorType>(type)) {
    if (!fillsLeafStorage(dl, vectorType.getElementType()))
      return false;
  }
  return dl.getTypeSizeInBits(type) == CHAR_BIT * dl.getTypeAllocSize(type);
}

/// Whether a union field can have the type `type` of a member's leaf. A
/// scalar can, because dropConflictingLeafTypes() removes the type of a leaf
/// that another member overlaps, so only values of `type` write its bytes. An
/// array or a vector can if its elements can and fill their storage. LLVM can
/// pack the elements in fewer bytes than KGEN gives them, such as
/// `vector<8 x i1>` in one byte.
static bool isUsableLeafType(const LLVMDataLayout &dl, Type type) {
  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type)) {
    return isUsableLeafType(dl, arrayType.getElementType()) &&
           fillsLeafStorage(dl, type);
  }
  if (auto vectorType = dyn_cast<VectorType>(type)) {
    return isUsableLeafType(dl, vectorType.getElementType()) &&
           fillsLeafStorage(dl, type);
  }
  return type.isIntOrFloat() || isa<LLVM::LLVMPointerType>(type);
}

/// Append the leaves of `type`, the LLVM type of a member. A struct field is
/// not a leaf, so a union field can keep the type of a member's field at that
/// field's offset. An array is one leaf, so a union field can keep the type of
/// the array.
static void appendLeaves(const LLVMDataLayout &dl, Type type,
                         SmallVectorImpl<Leaf> &leaves) {
  dl.forEachLeaf(type, /*offset=*/0, /*openArrays=*/false, /*allowPacked=*/true,
                 [&](Type leafType, int64_t offset) {
                   int64_t size = dl.getTypeAllocSize(leafType);
                   if (size == 0)
                     return;
                   bool usable = isUsableLeafType(dl, leafType) &&
                                 offset % dl.getTypeABIAlign(leafType) == 0;
                   leaves.push_back({offset, size, usable ? leafType : Type()});
                 });
}

/// Bytes the union's payload must span: the widest member, measured in KGEN's
/// data layout where it knows the type and LLVM's otherwise (MOCO-4689). A
/// simd<N, bool> is N bytes to KGEN but converts to vector<N x i1>, which LLVM
/// allocates in ceil(N/8). Types outside KGEN's layout interface, such as f80,
/// are sized by LLVM alone.
static int64_t getPayloadSize(const LLVMDataLayout &dl, TargetInfoAttr target,
                              ArrayRef<Member> members) {
  int64_t payloadSize = 0;
  for (const Member &member : members) {
    int64_t memberSize = dl.getTypeAllocSize(member.llvmType);
    if (std::optional<int64_t> kgenSize =
            DataLayoutInterface::getTypeAllocSize(target, member.kgenType))
      memberSize = std::max(memberSize, *kgenSize);
    payloadSize = std::max(payloadSize, memberSize);
  }
  return payloadSize;
}

/// Append integer fields that cover `length` bytes from `offset`. Each integer
/// is the widest one that fits in the remaining bytes, fills its own storage,
/// and has an ABI alignment that divides its offset and is at most `maxBits` in
/// width and `maxAlign` in alignment.
/// A run of two or more identical integer types is returned as an array. For
/// example:
/// * filling 6 bytes at offset 4 with maxAlign=4: i32, i16
/// * filling 16 bytes at offset 8 with maxAlign=8: [2 x i64]
static void appendIntegerFields(const LLVMDataLayout &dl, MLIRContext *ctx,
                                int64_t offset, int64_t length,
                                int64_t maxAlign, unsigned maxBits,
                                SmallVectorImpl<Type> &fields) {
  assert(llvm::isPowerOf2_32(maxBits) && maxBits >= 8 &&
         "integer width must be a power of two of at least 8 bits");
  assert(llvm::isPowerOf2_64(maxAlign) &&
         "integer alignment must be a power of two");
  Type runType;
  int64_t runLength = 0;
  auto flushRun = [&] {
    if (runLength == 1)
      fields.push_back(runType);
    else if (runLength > 1)
      fields.push_back(LLVM::LLVMArrayType::get(runType, runLength));
    runLength = 0;
  };
  while (length > 0) {
    Type chosen = IntegerType::get(ctx, 8);
    for (unsigned bits = maxBits; bits > 8; bits /= 2) {
      Type candidate = IntegerType::get(ctx, bits);
      int64_t size = dl.getTypeAllocSize(candidate);
      int64_t align = dl.getTypeABIAlign(candidate);
      if (size <= length && dl.getTypeStoreSize(candidate) == size &&
          align <= maxAlign && offset % align == 0) {
        chosen = candidate;
        break;
      }
    }
    if (chosen != runType) {
      flushRun();
      runType = chosen;
    }
    ++runLength;
    int64_t size = dl.getTypeAllocSize(chosen);
    offset += size;
    length -= size;
  }
  flushRun();
}

/// Return the type of the most-aligned leaf at offset 0 whose alignment is at
/// most `align` and that fills its storage, or null if there is none. `leaves`
/// must be sorted by offset. The leaf's type can differ from the types that
/// other members have at offset 0, so call this before
/// dropConflictingLeafTypes(). A type that does not fill its storage, such as
/// `f80`, would lose the data that other members have in its padding.
static Type getMostAlignedFirstLeaf(const LLVMDataLayout &dl,
                                    ArrayRef<Leaf> leaves, int64_t align) {
  Type mostAligned;
  int64_t mostAlignedAlign = 0;
  for (const Leaf &leaf : leaves) {
    if (leaf.offset != 0)
      break;
    if (!leaf.type || !fillsLeafStorage(dl, leaf.type))
      continue;
    int64_t leafAlign = dl.getTypeABIAlign(leaf.type);
    if (leafAlign <= align && leafAlign > mostAlignedAlign) {
      mostAligned = leaf.type;
      mostAlignedAlign = leafAlign;
    }
  }
  return mostAligned;
}

/// Remove the type of each leaf that overlaps a different leaf, or that is
/// more aligned than the union's alignment `align`. `leaves` must be sorted by
/// offset, which puts each overlapping leaf after the leaf that it overlaps.
static void dropConflictingLeafTypes(const LLVMDataLayout &dl, int64_t align,
                                     MutableArrayRef<Leaf> leaves) {
  for (size_t i = 0, e = leaves.size(); i < e; ++i) {
    Leaf &leaf = leaves[i];
    if (leaf.type && dl.getTypeABIAlign(leaf.type) > align)
      leaf.type = {};
    for (size_t j = i + 1; j < e && leaves[j].offset < leaf.offset + leaf.size;
         ++j) {
      if (leaves[j].offset != leaf.offset || leaves[j].type != leaf.type) {
        leaf.type = {};
        leaves[j].type = {};
      }
    }
  }
}

/// Return the maximum alignment of `fields`, the fields of a union struct.
static int64_t getFieldsAlign(const LLVMDataLayout &dl, ArrayRef<Type> fields) {
  int64_t fieldsAlign = 1;
  for (Type field : fields)
    fieldsAlign = std::max(fieldsAlign, dl.getTypeABIAlign(field));
  return fieldsAlign;
}

/// Return a first field that gives the union's alignment `align` to fields that
/// have the alignment `fieldsAlign`. This is an integer of alignment `align`.
/// If the target has no such integer, it is `firstLeaf` from
/// getMostAlignedFirstLeaf() if that is more aligned than the fields. Return
/// null if neither is.
static Type getAlignedHead(const LLVMDataLayout &dl, MLIRContext *ctx,
                           int64_t align, int64_t fieldsAlign, Type firstLeaf) {
  Type head = IntegerType::get(ctx, CHAR_BIT * align);
  if (dl.getTypeABIAlign(head) >= align)
    return head;
  // FIXME(MOCO-4441): Depending on the exact target, the integer may or may
  // not have the desired alignment. If it does not, use the leaf, whose type
  // can differ from the other members' types.
  if (firstLeaf && dl.getTypeABIAlign(firstLeaf) > fieldsAlign)
    return firstLeaf;
  return {};
}

/// Return the typed LLVM struct for a union value of `extent` bytes. Where all
/// the members that have data at some bytes have the same leaf there, a field
/// of that leaf's type holds the bytes. Integer fields from
/// appendIntegerFields() hold all other bytes. They are no wider than a
/// pointer, so a 32-bit target will not get any i64 fields. For example:
/// * None and (UInt32, Float64) give `{ i32, i32, double }`.
/// * (Int32, Int32) and (Float32, Float32) give `{ i32, i32 }`.
/// * SIMD[DType.int64, 4] (32 bytes) and five Int64 (40 bytes) give
///   `{ [4 x i64], i64 }`.
/// Return a null type if `extent` is 0, or if LLVM would pad the struct past
/// `extent`.
static LLVM::LLVMStructType getTypedStruct(const LLVMDataLayout &dl,
                                           TargetInfoAttr target,
                                           POP::UnionType unionType,
                                           ArrayRef<Member> members,
                                           int64_t extent) {
  if (!extent)
    return {};
  MLIRContext *ctx = unionType.getContext();
  int64_t align = 1;
  if (std::optional<int64_t> unionAlign = unionType.getTypeAlign(target)) {
    align = *unionAlign;
  } else {
    for (const Member &member : members)
      align = std::max(align, dl.getTypeABIAlign(member.llvmType));
  }

  SmallVector<Leaf> leaves;
  for (const Member &member : members)
    appendLeaves(dl, member.llvmType, leaves);
  llvm::stable_sort(leaves, [](const Leaf &lhs, const Leaf &rhs) {
    return lhs.offset < rhs.offset;
  });

  Type firstLeaf = getMostAlignedFirstLeaf(dl, leaves, align);
  dropConflictingLeafTypes(dl, align, leaves);

  // Make the fields from `start`, after the field `head` if there is one.
  unsigned maxBits =
      std::min<unsigned>(64, target.getDataLayout().getPointerBitWidth());
  auto makeFields = [&](Type head, int64_t start) {
    SmallVector<Type> fields;
    if (head)
      fields.push_back(head);
    int64_t end = start;
    for (const Leaf &leaf : leaves) {
      // Skip the copies of a leaf from other members.
      if (!leaf.type || leaf.offset < end)
        continue;
      appendIntegerFields(dl, ctx, end, leaf.offset - end, align, maxBits,
                          fields);
      fields.push_back(leaf.type);
      end = leaf.offset + leaf.size;
    }
    appendIntegerFields(dl, ctx, end, extent - end, align, maxBits, fields);
    return fields;
  };

  SmallVector<Type> fields = makeFields({}, 0);
  // The fields are less aligned than the union if no leaf has the union's
  // alignment, such as when members conflict over the most-aligned leaf. Then
  // give the union's alignment to the first field. If no first field can do
  // this, the struct stays less aligned than the union (MOCO-5651).
  int64_t fieldsAlign = getFieldsAlign(dl, fields);
  if (fieldsAlign < align && align <= extent) {
    if (Type head = getAlignedHead(dl, ctx, align, fieldsAlign, firstLeaf)) {
      SmallVector<Type> aligned = makeFields(head, dl.getTypeAllocSize(head));
      if (extent % getFieldsAlign(dl, aligned) == 0)
        fields = std::move(aligned);
    }
  }

  // The LLVM struct must have the union's size, so LLVM must not add tail
  // padding.
  if (extent % getFieldsAlign(dl, fields) != 0)
    return {};
  return LLVM::LLVMStructType::getLiteral(ctx, fields);
}

/// Return the LLVM value type of the untagged union `type`, whose size is
/// `extent` bytes. This is the struct from getTypedStruct() if there is one,
/// and `[extent x i8]` otherwise. For example, a union of one Int64 gives
/// `{ i64 }`. Return a null type if the member list is not known yet, or if a
/// member type does not convert.
static Type getUntaggedType(const POPToLLVMTypeConverter &tc,
                            UntaggedUnionType type, int64_t extent) {
  // Convert each member type to LLVM.
  auto list = dyn_cast<ParamListAttr>(type.getVariadic());
  if (!list)
    return {};
  SmallVector<Type> types;
  SmallVector<Member> members;
  for (TypedAttr member : list.getValues()) {
    Type memberType = ParamType::get(member);
    Type llvmType = tc.convertMemoryType(memberType);
    if (!llvmType)
      return {};
    types.push_back(memberType);
    members.push_back({memberType, llvmType});
  }
  if (auto storage = getTypedStruct(
          tc, tc.getTarget(), POP::UnionType::get(type.getContext(), types),
          members, extent)) {
    return storage;
  }
  return LLVM::LLVMArrayType::get(IntegerType::get(type.getContext(), 8),
                                  extent);
}

/// Append a zero integer storage value for each scalar in `type`, a union
/// storage field. The integer has the scalar's width. If the scalar's
/// allocation is wider, such as for `i1` or `f80`, a second integer holds the
/// padding bits.
static void appendZeroStorageValues(ImplicitLocOpBuilder &b,
                                    const LLVMDataLayout &dl, Type type,
                                    SmallVectorImpl<Value> &values) {
  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type)) {
    for (int64_t i = 0, e = arrayType.getNumElements(); i < e; ++i)
      appendZeroStorageValues(b, dl, arrayType.getElementType(), values);
    return;
  }
  if (auto vectorType = dyn_cast<VectorType>(type)) {
    for (int64_t i = 0, e = vectorType.getNumElements(); i < e; ++i)
      appendZeroStorageValues(b, dl, vectorType.getElementType(), values);
    return;
  }
  assert((type.isIntOrFloat() || isa<LLVM::LLVMPointerType>(type)) &&
         "union storage fields must be scalars, pointers, vectors or arrays");
  int64_t bits = dl.getTypeSizeInBits(type);
  values.push_back(LLVM::ConstantOp::create(b, b.getIntegerType(bits), 0));
  if (int64_t padding = CHAR_BIT * dl.getTypeAllocSize(type) - bits)
    values.push_back(LLVM::ConstantOp::create(b, b.getIntegerType(padding), 0));
}

/// Make a value of `type`, a union storage field, from the storage values at
/// the front of `values`, and remove these storage values from `values`. These
/// are the integers from appendZeroStorageValues().
static Value packStorageValues(ImplicitLocOpBuilder &b,
                               const LLVMDataLayout &dl, Type type,
                               ArrayRef<Value> &values) {
  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(type)) {
    Value array = LLVM::UndefOp::create(b, arrayType);
    for (int64_t i = 0, e = arrayType.getNumElements(); i < e; ++i) {
      array = LLVM::InsertValueOp::create(
          b, array,
          packStorageValues(b, dl, arrayType.getElementType(), values), i);
    }
    return array;
  }
  if (auto vectorType = dyn_cast<VectorType>(type)) {
    Value vector = LLVM::UndefOp::create(b, vectorType);
    for (int64_t i = 0, e = vectorType.getNumElements(); i < e; ++i) {
      vector = LLVM::InsertElementOp::create(
          b, vector,
          packStorageValues(b, dl, vectorType.getElementType(), values),
          LLVM::ConstantOp::create(b, b.getI32Type(), i));
    }
    return vector;
  }
  Value value = values.front();
  values = values.drop_front();
  if (CHAR_BIT * dl.getTypeAllocSize(type) != dl.getTypeSizeInBits(type))
    values = values.drop_front();
  if (isa<LLVM::LLVMPointerType>(type))
    return LLVM::IntToPtrOp::create(b, type, value);
  if (value.getType() == type)
    return value;
  return LLVM::BitcastOp::create(b, type, value);
}

} // namespace UnionStorage

//===----------------------------------------------------------------------===//
// TargetInfoAttr
//===----------------------------------------------------------------------===//

ArrayAttr KGEN::attachTargetPassthroughAttrs(OpBuilder &b,
                                             TargetInfoAttr target,
                                             ArrayAttr passthrough) {
  SmallVector<Attribute> attrs;
  if (passthrough)
    llvm::append_range(attrs, passthrough);
  // Attach the target info attributes.
  attrs.push_back(b.getArrayAttr(
      {b.getStringAttr("target-cpu"), b.getStringAttr(target.getArch())}));
  attrs.push_back(b.getArrayAttr({b.getStringAttr("target-features"),
                                  b.getStringAttr(target.getFeatures())}));
  if (!target.getTuneCpu().empty())
    attrs.push_back(b.getArrayAttr(
        {b.getStringAttr("tune-cpu"), b.getStringAttr(target.getTuneCpu())}));
  // `abi` is recorded as a module flag in LowerKGENToLLVMPass instead.
  return b.getArrayAttr(attrs);
}

//===----------------------------------------------------------------------===//
// POPToLLVMTypeConverter
//===----------------------------------------------------------------------===//

bool KGEN::isFP8(Type fpType) {
  return isa<Float8E5M2Type, Float8E5M2FNUZType, Float8E4M3FNType,
             mlir::Float8E3M4Type, Float8E4M3FNUZType, Float8E8M0FNUType>(
      fpType);
}

bool KGEN::isFP6(Type fpType) {
  return isa<mlir::Float6E2M3FNType, mlir::Float6E3M2FNType>(fpType);
}

bool KGEN::isFP4(Type fpType) { return isa<mlir::Float4E2M1FNType>(fpType); }

// If the type is a floating-point type lowered to an integer, return the
// bitwidth of the integer width. Else return std::nullopt.
std::optional<int> KGEN::isFPTyLoweredAsInt(Type fpType) {
  if (isFP4(fpType))
    return 4;
  if (isFP6(fpType))
    return 6;
  if (isFP8(fpType))
    return 8;
  return std::nullopt;
}

std::optional<Type> M::KGEN::getMLIRTypeForDType(MLIRContext *ctx,
                                                 KGENDType dtype,
                                                 size_t indexBitwidth) {
  if (dtype.isBool())
    return IntegerType::get(ctx, 1);

  if (dtype.isAddress())
    return LLVM::LLVMPointerType::get(ctx);

  if (dtype.isIndex() || dtype.isUIndex())
    return IntegerType::get(ctx, indexBitwidth);

  // This intentionally discards signed-ness because LLVM is signless.
  if (dtype.isInt())
    return IntegerType::get(ctx, dtype.getIntegerWidthInBits());

  if (dtype.isFloat()) {
    if (FloatType fpType = getEquivalentFloatType(ctx, dtype)) {
      if (auto intWidth = isFPTyLoweredAsInt(fpType))
        return IntegerType::get(ctx, *intWidth);
      return fpType;
    }
  }

  return {};
}

/// Build LLVM lowering options for a target.
static mlir::LowerToLLVMOptions buildLLVMLoweringOpts(TargetInfoAttr target) {
  mlir::LowerToLLVMOptions opts(target.getContext());
  opts.overrideIndexBitwidth(target.resolveIndexBitWidth());
  opts.dataLayout = llvm::DataLayout(target.getDataLayout().toString());
  return opts;
}

POPToLLVMTypeConverter::POPToLLVMTypeConverter(TargetInfoAttr target)
    : LLVMTypeConverter(target.getContext(), buildLLVMLoweringOpts(target)),
      LLVMDataLayout(target) {

  //===--------------------------------------------------------------------===//
  // KGEN

  // Convert `!kgen.none` to an empty struct.
  addConversion([this](KGEN::NoneType) {
    return LLVM::LLVMStructType::getLiteral(&getContext(), {});
  });

  addConversion([this](KGEN::NeverType) {
    return LLVM::LLVMStructType::getLiteral(&getContext(), {});
  });

  addConversion([this](FuncType signatureType) -> std::optional<Type> {
    return convertType(signatureType.getValues());
  });

  // TODO(MOCO-1253): GeneratorType should not be allowed during LLVM lowering.
  addConversion(
      [this](FuncTypeGeneratorType sigGenType) -> std::optional<Type> {
        return convertType(sigGenType.getBody());
      });

  // Convert pointer types to LLVM pointer types.
  addConversion([](PointerType pointer) -> std::optional<Type> {
    unsigned addressSpace =
        cast<IntegerAttr>(pointer.getAddressSpace()).getInt();
    return LLVM::LLVMPointerType::get(pointer.getContext(), addressSpace);
  });

  //===--------------------------------------------------------------------===//
  // POP

  // An array element uses the allocation type of its KGEN type, so the element
  // stride is the KGEN allocation size.
  addConversion([this](POP::ArrayType array) -> std::optional<Type> {
    std::optional<int64_t> size = array.getResolvedSize();
    if (!size)
      return {};
    Type elementType = convertAllocationType(array.getElementType());
    if (!elementType)
      return {};
    return LLVM::LLVMArrayType::get(elementType, *size);
  });

  // Convert struct types to LLVM literal structs, adding padding fields as
  // needed to satisfy field alignment requirements from @align decorators.
  //
  // We add explicit padding when the KGEN type's alignment exceeds the LLVM
  // type's alignment. This happens when a field has @align(N) where N is
  // greater than the type's natural alignment.
  //
  // IMPORTANT: We must use KGEN's type size information consistently, not
  // LLVM's, because LLVM struct layout may differ from KGEN's expectations
  // (e.g., for unions that become LLVM structs with different member order).
  addConversion([this](StructType structType) -> std::optional<Type> {
    std::optional<SmallVector<Type>> elementTypes =
        structType.getElementTypes();
    std::optional<SmallVector<int64_t>> kgenOffsets =
        structType.getElementOffsets(getTarget());
    if (!elementTypes || !kgenOffsets)
      return {};

    SmallVector<Type> llvmTypes;
    int64_t offset = 0;
    Type i8Type = IntegerType::get(&getContext(), 8);

    for (auto [logicalIdx, kgenType] : llvm::enumerate(*elementTypes)) {
      Type llvmType = convertMemoryType(kgenType);
      if (!llvmType)
        return {};

      // Get the size from KGEN type (respects @align decorator).
      std::optional<int64_t> kgenFieldSize =
          getStructFieldSize(getTarget(), kgenType);
      if (!kgenFieldSize)
        return {};

      int64_t llvmNaturalAlign = getTypeABIAlign(llvmType);

      // Compute where LLVM would naturally place this field and where KGEN
      // requires it.
      int64_t llvmOffset = llvm::alignTo(offset, llvmNaturalAlign);
      int64_t kgenOffset = (*kgenOffsets)[logicalIdx];

      // Only add explicit padding if KGEN requires stricter alignment than
      // LLVM's natural alignment.
      if (kgenOffset > llvmOffset) {
        int64_t paddingNeeded = kgenOffset - offset;
        llvmTypes.push_back(LLVM::LLVMArrayType::get(i8Type, paddingNeeded));
      }

      // Cache the mapping from logical index to LLVM index.
      auto cacheKey = std::make_pair(Type(structType), (int64_t)logicalIdx);
      auto [it, inserted] =
          structFieldIndexCache.try_emplace(cacheKey, llvmTypes.size());
      // If already cached, verify consistency (type conversion is
      // deterministic).
      assert((inserted || it->second == (int64_t)llvmTypes.size()) &&
             "inconsistent field index mapping for struct type");
      llvmTypes.push_back(llvmType);
      offset = kgenOffset + *kgenFieldSize;
    }

    auto llvmStructType =
        LLVM::LLVMStructType::getLiteral(&getContext(), llvmTypes);

    // Pad the struct up to its required alignment, if LLVM's data layout
    // wouldn't implicitly do it for us.
    std::optional<int64_t> kgenTotalAlign =
        DataLayoutInterface::getTypeABIAlign(getTarget(), structType);
    if (!kgenTotalAlign)
      return {};

    int64_t llvmOffset = llvm::alignTo(offset, getTypeABIAlign(llvmStructType));
    int64_t kgenOffset = llvm::alignTo(offset, *kgenTotalAlign);
    if (kgenOffset > llvmOffset) {
      llvmTypes.push_back(
          LLVM::LLVMArrayType::get(i8Type, kgenOffset - offset));
      llvmStructType =
          LLVM::LLVMStructType::getLiteral(&getContext(), llvmTypes);
    }

    return llvmStructType;
  });

  // The value type of an untagged union has the union's size.
  // convertAllocationType() pads it to the allocation size.
  addConversion([this](UntaggedUnionType type) -> std::optional<Type> {
    auto size = type.getTypeSize(getTarget());
    if (!size)
      return {};
    Type storage = UnionStorage::getUntaggedType(*this, type, *size);
    return storage ? std::optional<Type>(storage) : std::nullopt;
  });

  // Convert SIMD types to vector types.
  addConversion([this](SIMDType simd) -> std::optional<Type> {
    std::optional<KGENDType> dtype = simd.getResolvedDType();
    std::optional<uint64_t> size = simd.getResolvedSize();
    if (!dtype || !size)
      return {};
    std::optional<Type> type = getMLIRTypeForDType(
        simd.getContext(), *dtype, getOptions().getIndexBitwidth());
    if (!type)
      return {};

    // Scalar case, size = 1
    if (*size == 1)
      return *type;

    // Vector case, size != 1
    return VectorType::get(*size, *type);
  });

  // Convert data type types to `i8`.
  addConversion([this](DTypeType dtype) -> std::optional<Type> {
    return Builder(&getContext()).getI8Type();
  });

  // Convert a union to the struct from UnionStorage::getTypedStruct(), sized to
  // its largest member.
  addConversion([this](POP::UnionType unionType) -> std::optional<Type> {
    // Unresolved (parameterized) unions must be specialized before lowering.
    // They are resolved during monomorphization in the KGEN elaboration pass.
    assert(unionType.isResolved() &&
           "cannot lower unresolved union type to LLVM");
    SmallVector<UnionStorage::Member> members;
    members.reserve(unionType.getNumTypes());
    for (Type memberType : unionType.getTypes()) {
      Type llvmType = convertMemoryType(memberType);
      if (!llvmType)
        return {};
      members.push_back({memberType, llvmType});
    }

    int64_t payloadSize =
        UnionStorage::getPayloadSize(*this, getTarget(), members);
    if (payloadSize == 0)
      return LLVM::LLVMStructType::getLiteral(&getContext(), {});

    auto storage = UnionStorage::getTypedStruct(*this, getTarget(), unionType,
                                                members, payloadSize);
    assert(storage && "expect lowered UnionType to have the same size as the "
                      "biggest union variant.");
    return storage;
  });

  // Coroutine handles are always lowered to opaque pointers.
  addConversion([](CO::CoroutineType coro) {
    return LLVM::LLVMPointerType::get(coro.getContext());
  });
}

int64_t
POPToLLVMTypeConverter::getRemappedFieldIndex(StructType structType,
                                              int64_t logicalIndex) const {
  auto it = structFieldIndexCache.find({structType, logicalIndex});
  if (it != structFieldIndexCache.end())
    return it->second;
  // The struct type must be converted by this type converter instance before
  // calling getRemappedFieldIndex. The cache is populated during type
  // conversion, so a cache miss indicates a bug in the calling code.
  llvm_unreachable("struct type was not converted by this type converter");
}

/// Union storage has undefined bits outside the active member, and the padding
/// fields that the struct conversion adds are never written, so a type that
/// contains either one returns false.
bool POPToLLVMTypeConverter::canBeNoUndef(Type type) const {
  if (isa<POP::UnionType, UntaggedUnionType>(type))
    return false;
  if (auto array = dyn_cast<POP::ArrayType>(type))
    return canBeNoUndef(array.getElementType());
  auto structType = dyn_cast<StructType>(type);
  if (!structType)
    return true;
  std::optional<SmallVector<Type>> fields = structType.getElementTypes();
  if (!fields)
    return false;
  // The conversion adds an LLVM field only for padding.
  auto llvmType =
      dyn_cast_or_null<LLVM::LLVMStructType>(convertType(structType));
  if (!llvmType || llvmType.getBody().size() != fields->size())
    return false;
  return llvm::all_of(*fields,
                      [this](Type field) { return canBeNoUndef(field); });
}

/// Return true if `type` is a bool scalar, such as `Bool`.
static bool isScalarBool(Type type) {
  auto simd = dyn_cast<SIMDType>(type);
  if (!simd || !simd.isScalar())
    return false;
  std::optional<KGENDType> dtype = simd.getResolvedDType();
  return dtype && dtype->isBool();
}

Type POPToLLVMTypeConverter::convertMemoryType(Type type) const {
  if (isScalarBool(type))
    return IntegerType::get(&getContext(), 8);
  return convertType(type);
}

Type POPToLLVMTypeConverter::convertAllocationType(Type type) const {
  // Only an untagged union has a memory type that is smaller than its
  // allocation.
  Type compact = convertMemoryType(type);
  if (!compact || !isa<UntaggedUnionType>(type))
    return compact;
  // Return a null type if the allocation size is not known, or if it is
  // smaller than the value type.
  auto allocSize = DataLayoutInterface::getTypeAllocSize(getTarget(), type);
  if (!allocSize)
    return {};
  int64_t compactSize = getTypeAllocSize(compact);
  if (compactSize > *allocSize)
    return {};
  if (compactSize == *allocSize)
    return compact;
  // Field 0 holds the value and field 1 holds the tail padding.
  // convertToAllocationValue() and convertFromAllocationValue() use field 0.
  Type padding = LLVM::LLVMArrayType::get(IntegerType::get(&getContext(), 8),
                                          *allocSize - compactSize);
  return LLVM::LLVMStructType::getLiteral(&getContext(), {compact, padding});
}

LLVM::LLVMStructType
POPToLLVMTypeConverter::convertFieldValuesType(StructType type) const {
  std::optional<SmallVector<Type>> fieldTypes = type.getElementTypes();
  if (!fieldTypes)
    return {};
  SmallVector<Type> llvmTypes;
  for (Type fieldType : *fieldTypes) {
    Type llvmType = convertType(fieldType);
    if (!llvmType)
      return {};
    llvmTypes.push_back(llvmType);
  }
  return LLVM::LLVMStructType::getLiteral(&getContext(), llvmTypes);
}

Value POPToLLVMTypeConverter::convertToMemoryValue(OpBuilder &b, Location loc,
                                                   Value value,
                                                   Type kgenType) const {
  assert(value.getType() == convertType(kgenType) &&
         "value must have the value type of the KGEN type");
  if (!isScalarBool(kgenType))
    return value;
  return LLVM::ZExtOp::create(b, loc, convertMemoryType(kgenType), value);
}

Value POPToLLVMTypeConverter::convertFromMemoryValue(OpBuilder &b, Location loc,
                                                     Value value,
                                                     Type kgenType) const {
  assert(value.getType() == convertMemoryType(kgenType) &&
         "value must have the memory type of the KGEN type");
  if (!isScalarBool(kgenType))
    return value;
  // A valid bool in memory is 0 or 1.
  auto trunc = LLVM::TruncOp::create(b, loc, convertType(kgenType), value);
  trunc.setOverflowFlags(LLVM::IntegerOverflowFlags::nuw);
  return trunc;
}

LLVM::ConstantRangeAttr
POPToLLVMTypeConverter::getMemoryRange(Type type) const {
  if (!isScalarBool(type))
    return {};
  return LLVM::ConstantRangeAttr::get(&getContext(), APInt(8, 0), APInt(8, 2));
}

Value POPToLLVMTypeConverter::convertToAllocationValue(OpBuilder &b,
                                                       Location loc,
                                                       Value value,
                                                       Type kgenType) const {
  Value memoryValue = convertToMemoryValue(b, loc, value, kgenType);
  Type allocationType = convertAllocationType(kgenType);
  if (memoryValue.getType() == allocationType)
    return memoryValue;
  Value storage = LLVM::UndefOp::create(b, loc, allocationType);
  return LLVM::InsertValueOp::create(b, loc, storage, memoryValue, int64_t(0));
}

Value POPToLLVMTypeConverter::convertFromAllocationValue(OpBuilder &b,
                                                         Location loc,
                                                         Value value,
                                                         Type kgenType) const {
  assert(value.getType() == convertAllocationType(kgenType) &&
         "value must have the allocation type of the KGEN type");
  if (value.getType() != convertMemoryType(kgenType))
    value = LLVM::ExtractValueOp::create(b, loc, value, int64_t(0));
  return convertFromMemoryValue(b, loc, value, kgenType);
}

Value POPToLLVMTypeConverter::convertFromFieldValues(OpBuilder &b, Location loc,
                                                     Value value,
                                                     StructType type) const {
  assert(value.getType() == convertFieldValuesType(type) &&
         "value must be a struct of the field values of the KGEN type");
  Type valueType = convertType(type);
  if (value.getType() == valueType)
    return value;
  Value result = LLVM::UndefOp::create(b, loc, valueType);
  for (auto [index, fieldType] : llvm::enumerate(*type.getElementTypes())) {
    Value field = LLVM::ExtractValueOp::create(b, loc, value,
                                               static_cast<int64_t>(index));
    field = convertToMemoryValue(b, loc, field, fieldType);
    result = LLVM::InsertValueOp::create(b, loc, result, field,
                                         getRemappedFieldIndex(type, index));
  }
  return result;
}

/// Return true if `type` is an untagged union, or if a struct field, an array
/// element or a `pop.union` member of `type` contains one. A struct whose field
/// types are not known yet does not count.
static bool containsUntaggedUnionStorage(Type type) {
  if (isa<UntaggedUnionType>(type))
    return true;
  if (auto structure = dyn_cast<StructType>(type)) {
    auto fields = structure.getElementTypes();
    return fields && llvm::any_of(*fields, containsUntaggedUnionStorage);
  }
  if (auto array = dyn_cast<POP::ArrayType>(type))
    return containsUntaggedUnionStorage(array.getElementType());
  if (auto unionType = dyn_cast<POP::UnionType>(type))
    return llvm::any_of(unionType.getTypes(), containsUntaggedUnionStorage);
  return false;
}

unsigned KGEN::getAlignment(const POPToLLVMTypeConverter *tc,
                            PointerType ptrType, TypedAttr alignmentAttr) {
  if (alignmentAttr)
    return cast<IntegerAttr>(alignmentAttr).getInt();
  Type elementType = ptrType.getElementType();
  if (containsUntaggedUnionStorage(elementType)) {
    auto alignment =
        DataLayoutInterface::getTypeABIAlign(tc->getTarget(), elementType);
    assert(alignment &&
           "lowered untagged union storage must have known alignment");
    return alignment.value();
  }
  // TODO(MOCO-5651): For a pop.union, this is the alignment of its LLVM
  // storage struct, which can be less than the union's alignment. Use the KGEN
  // alignment, as for untagged unions.
  return tc->getTypeABIAlign(tc->convertType(elementType));
}

//===----------------------------------------------------------------------===//
// VariantHelper
//===----------------------------------------------------------------------===//

/// Advance the variant storage pointer by a set amount no more than the current
/// amount of remaining space in the current storage element.
template <typename ItType>
static unsigned advanceStoragePtr(ItType &valueIt, unsigned &storageOffset,
                                  unsigned amt) {
  auto curStorageSize = cast<IntegerType>(valueIt->getType()).getWidth();
  unsigned advanceBy = std::min(amt, curStorageSize - storageOffset);
  storageOffset += advanceBy;
  if (storageOffset == curStorageSize) {
    ++valueIt;
    storageOffset = 0;
  }
  return advanceBy;
}

/// Pad the variant storage by a bit amount. This is used to add padding to the
/// variant layout.
template <typename ItType>
static void addStoragePadding(ItType &valueIt, unsigned &storageOffset,
                              unsigned &offset, unsigned alignment) {
  unsigned padding = llvm::alignTo(offset, alignment * CHAR_BIT) - offset;
  for (unsigned added = 0; added != padding;)
    added += advanceStoragePtr(valueIt, storageOffset, padding - added);
  offset += padding;
}

void VariantHelper::walkAndCreateVariant(
    MutableArrayRef<Value>::iterator &valueIt, unsigned &storageOffset,
    unsigned &offset, Value value) {
  // Align the storage pointer to the current value being stored.
  addStoragePadding(valueIt, storageOffset, offset,
                    dl.getTypeABIAlign(value.getType()));

  // Aggregate types like structs and arrays are flattened to their leaf types.
  // Leaf types are integers, floats, and pointers.
  if (isa<IntegerType, FloatType, LLVM::LLVMPointerType>(value.getType())) {
    Value normalizedValue;
    // Normalize the value to store to an integer.
    if (isa<IntegerType>(value.getType()))
      normalizedValue = value;
    else if (auto fpType = dyn_cast<FloatType>(value.getType()))
      normalizedValue = LLVM::BitcastOp::create(
          b, b.getIntegerType(fpType.getWidth()), value);
    else
      normalizedValue = LLVM::PtrToIntOp::create(
          b, b.getIntegerType(dl.getTypeSizeInBits(value.getType())), value);

    unsigned curValueSize =
        cast<IntegerType>(normalizedValue.getType()).getWidth();
    offset += curValueSize;
    unsigned curValueOffset = 0;
    while (curValueOffset != curValueSize) {
      // Compute the remaining space.
      auto curStorageType = cast<IntegerType>(valueIt->getType());

      // Ignore the bits of the value that has already been stored.
      Value valueToStore = LLVM::LShrOp::create(
          b, normalizedValue,
          LLVM::ConstantOp::create(b, normalizedValue.getType(),
                                   curValueOffset));
      // Match the type with the storage type.
      if (curValueSize < curStorageType.getWidth())
        valueToStore = LLVM::ZExtOp::create(b, curStorageType, valueToStore);
      else
        valueToStore = LLVM::TruncOp::create(b, curStorageType, valueToStore);
      // Shift the current value to store to the current storage offset.
      valueToStore = LLVM::ShlOp::create(
          b, valueToStore,
          LLVM::ConstantOp::create(b, curStorageType, storageOffset));
      // Set the bits of the current value to store.
      *valueIt = LLVM::OrOp::create(b, *valueIt, valueToStore);

      curValueOffset += advanceStoragePtr(valueIt, storageOffset,
                                          curValueSize - curValueOffset);
    }

    // The value has been stored.
    return;
  }

  // This is an aggregate type. Extract the next elements and recurse.
  if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(value.getType())) {
    for (unsigned i = 0, e = arrayType.getNumElements(); i < e; ++i) {
      Value nestedValue = LLVM::ExtractValueOp::create(b, value, i);
      walkAndCreateVariant(valueIt, storageOffset, offset, nestedValue);
    }
    return;
  }
  if (auto structType = dyn_cast<LLVM::LLVMStructType>(value.getType())) {
    for (unsigned i = 0, e = structType.getBody().size(); i < e; ++i) {
      Value nestedValue = LLVM::ExtractValueOp::create(b, value, i);
      walkAndCreateVariant(valueIt, storageOffset, offset, nestedValue);
    }
    return;
  }
  auto vectorType = dyn_cast<VectorType>(value.getType());
  assert(vectorType && !vectorType.isScalable() &&
         "Expecting a fixed vector type");
  for (unsigned i = 0, e = vectorType.getNumElements(); i < e; ++i) {
    Value nestedValue = LLVM::ExtractElementOp::create(
        b, value, LLVM::ConstantOp::create(b, b.getI32Type(), i));
    walkAndCreateVariant(valueIt, storageOffset, offset, nestedValue);
  }
}

Value VariantHelper::materializeLLVMUnion(
    mlir::LLVM::LLVMStructType unionStructTp, Value value) {
  if (unionStructTp.getBody().empty())
    return LLVM::UndefOp::create(b, unionStructTp);

  SmallVector<Value> storageValues;
  for (Type field : unionStructTp.getBody())
    UnionStorage::appendZeroStorageValues(b, dl, field, storageValues);

  MutableArrayRef<Value>::iterator valueIt = storageValues.begin();
  unsigned storageOffset = 0;
  unsigned offset = 0;
  walkAndCreateVariant(valueIt, storageOffset, offset, value);

  ArrayRef<Value> toPack = storageValues;
  Value content = LLVM::UndefOp::create(b, unionStructTp);
  for (auto [index, field] : llvm::enumerate(unionStructTp.getBody())) {
    content = LLVM::InsertValueOp::create(
        b, content, UnionStorage::packStorageValues(b, dl, field, toPack),
        static_cast<int64_t>(index));
  }
  return content;
}

//===----------------------------------------------------------------------===//
// Interpreter Memory Conversion
//===----------------------------------------------------------------------===//

ErrorOr<Value> InterpreterMemoryConverter::MaterializationScope::convertMemRef(
    ImplicitLocOpBuilder &b, MemRefAttr ref) {
  ErrorOr<MaterializedBlob &> materialized =
      getOrMaterialize(b, ref.getModel().getMemory(), ref.getIndex());

  if (materialized.isError())
    return materialized.takeError();

  Value ptr = getBlobPointer(b, imc.tc.convertType(ref.getType()),
                             *materialized, ref.getIndex(), ref.getOffset());
  return LLVM::BitcastOp::create(b, imc.tc.convertType(ref.getType()), ptr);
}

Value InterpreterMemoryConverter::MaterializationScope::getBlobPointer(
    ImplicitLocOpBuilder &b, Type ptrType, MaterializedBlob &value,
    int64_t index, int64_t offset) {
  Value ptr = dyn_cast<Value>(value);
  if (!ptr) {
    ptr = LLVM::BitcastOp::create(
        b, ptrType,
        LLVM::AddressOfOp::create(
            b, cast<LLVM::GlobalOp>(cast<Operation *>(value))));
  }
  return LLVM::GEPOp::create(b, ptrType, b.getI8Type(), ptr,
                             LLVM::GEPArg(offset),
                             LLVM::GEPNoWrapFlags::inbounds);
}

Operation *InterpreterMemoryConverter::getOrCreateGlobal(Location loc,
                                                         MemoryBlobAttr blob) {
  // Lookup an existing global for this handle.
  if (Operation *global = globals.lookup(blob))
    return global;

  // If not, create it.
  OpBuilder b(loc.getContext());
  Attribute value;
  MemoryHandleAttr hdl = blob.getHandle();
  if (hdl.isString()) {
    // Create a string attribute for readability.
    value = b.getStringAttr(StringRef(hdl.getData(), hdl.getSize()));
  } else {
    // Store the raw bytes into an elements attribute.
    value = IntArrayElementsAttr::get(b.getContext(), hdl.getMemory().data,
                                      IntegerType::Signless);
  }

  std::string hashKey = llvm::utohexstr(
      llvm::xxh3_64bits({(const uint8_t *)hdl.getData(), hdl.getSize()}),
      /*LowerCase=*/true,
      /*Width=*/16);
  std::string key =
      (hdl.isString() ? "static_string_" : "memory_blob_") + hashKey;

  auto global = LLVM::GlobalOp::create(
      b, loc, LLVM::LLVMArrayType::get(b.getI8Type(), hdl.getSize()),
      blob.getKind() == MemoryKind::ConstGlobal, LLVM::Linkage::Internal, key,
      value, hdl.getAlign(), blob.getAddressSpace());
  symtab.insert(global);

  globals.try_emplace(blob, global);
  return global;
}

Operation *
InterpreterMemoryConverter::MaterializationScope::getOrCreateStaticBlob(
    Location loc, MemorySpaceAttr space, size_t index) {
  const MemoryBlobAttr &blob = space[index];
  if (isGlobalBlob(blob))
    return imc.getOrCreateGlobal(loc, blob);
  if (Operation *global = staticBlobs.lookup({space, index}))
    return global;

  OpBuilder b(loc.getContext());
  auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
  auto bytesType = [&](int64_t size) {
    return LLVM::LLVMArrayType::get(b.getI8Type(), size);
  };
  MemoryHandleAttr hdl = blob.getHandle();
  ArrayRef<char> data = hdl.getMemory().data;
  ArrayRef<PointerRegion> regions = blob.getPointerRegions();
  int64_t pointerSize = imc.tc.getTarget().getDataLayout().getPointerSize();

  // Lay the blob out as a packed struct of byte runs and pointers, so the
  // pointers can be relocations in a constant initializer.
  SmallVector<Type> fields;
  int64_t pos = 0;
  for (const PointerRegion &region : regions) {
    if (region.offset > pos)
      fields.push_back(bytesType(region.offset - pos));
    fields.push_back(ptrType);
    pos = region.offset + pointerSize;
  }
  if (pos < static_cast<int64_t>(data.size()))
    fields.push_back(bytesType(data.size() - pos));
  Type type = regions.empty() ? Type(bytesType(data.size()))
                              : LLVM::LLVMStructType::getLiteral(
                                    b.getContext(), fields, /*isPacked=*/true);

  auto global = LLVM::GlobalOp::create(
      b, loc, type, /*isConstant=*/false, LLVM::Linkage::Internal,
      "materialized_blob", /*value=*/Attribute(), hdl.getAlign(),
      blob.getAddressSpace());
  imc.symtab.insert(global);
  // Register before building the initializer: the blob may reach itself.
  staticBlobs.try_emplace({space, index}, global);

  global.getBodyRegion().push_back(new Block);
  ImplicitLocOpBuilder ib(loc, b.getContext());
  ib.setInsertionPointToStart(global.getBody());
  auto bytes = [&](int64_t start, int64_t size) -> Value {
    return LLVM::ConstantOp::create(
        ib, bytesType(size),
        ib.getStringAttr(StringRef(data.data() + start, size)));
  };

  Value init;
  if (regions.empty()) {
    init = bytes(0, data.size());
  } else {
    init = LLVM::UndefOp::create(ib, type);
    int64_t field = 0;
    pos = 0;
    for (const PointerRegion &region : regions) {
      if (region.offset > pos) {
        init = LLVM::InsertValueOp::create(ib, init,
                                           bytes(pos, region.offset - pos),
                                           ArrayRef<int64_t>{field++});
      }
      MaterializedBlob target =
          getOrCreateStaticBlob(loc, space, region.blobIndex);
      Value ptr = getBlobPointer(ib, ptrType, target, region.blobIndex,
                                 region.blobOffset);
      init = LLVM::InsertValueOp::create(ib, init, ptr,
                                         ArrayRef<int64_t>{field++});
      pos = region.offset + pointerSize;
    }
    if (pos < static_cast<int64_t>(data.size())) {
      init = LLVM::InsertValueOp::create(
          ib, init, bytes(pos, data.size() - pos), ArrayRef<int64_t>{field++});
    }
  }
  LLVM::ReturnOp::create(ib, init);
  return global;
}

/// Store `size` worth of data to offset `idx` into `ptr`, reading from `data`.
/// Use vector stores, and progressively smaller ones if `size` is not a
/// multiple of 2.
static void materializeVectorStores(int64_t idx, int64_t size, Value ptr,
                                    const char *data, ImplicitLocOpBuilder &b,
                                    Type ptrType, size_t align) {
  // Nothing to do.
  if (size == 0)
    return;

  // GEP to the current offset.
  Value gep =
      LLVM::GEPOp::create(b, ptrType, b.getI8Type(), ptr, LLVM::GEPArg(idx),
                          LLVM::GEPNoWrapFlags::inbounds);
  uint64_t storeAlign = llvm::MinAlign(align, idx);
  // Emit a scalar store.
  if (size == 1) {
    LLVM::StoreOp::create(b,
                          LLVM::ConstantOp::create(b, b.getI8Type(), data[idx]),
                          gep, storeAlign);
    return;
  }

  // Round down to the nearest power of 2, inclusive.
  int64_t curSize = llvm::NextPowerOf2(size) / 2;
  int64_t remaining = size - curSize;

  ArrayRef<uint8_t> slice((const uint8_t *)data + idx, curSize);
  auto value =
      ArrayElementsAttr::get(slice, VectorType::get(curSize, b.getI8Type()));
  LLVM::StoreOp::create(b, LLVM::ConstantOp::create(b, value), gep, storeAlign);
  materializeVectorStores(idx + curSize, remaining, ptr, data, b, ptrType,
                          align);
}

ErrorOr<InterpreterMemoryConverter::MaterializedBlob &>
InterpreterMemoryConverter::MaterializationScope::getOrMaterialize(
    ImplicitLocOpBuilder &b, MemorySpaceAttr space, size_t refIndex) {

  auto iter = blobs.find(space);
  if (iter != blobs.end()) {
    // We've already materialized the stack, const_global and persist blobs in
    // this space.
    auto refIter = iter->second.find(refIndex);
    if (refIter != iter->second.end())
      return refIter->second;
  }

  MaterializedBlobs materialized;
  auto ptrType = LLVM::LLVMPointerType::get(b.getContext());

  auto materializeBlob = [&](const MemoryBlobAttr &blob, size_t idx) {
    if (materialized.contains(idx))
      return;
    if (isGlobalBlob(blob)) {
      materialized.insert({idx, imc.getOrCreateGlobal(b.getLoc(), blob)});
      return;
    }

    // Create the relevant allocation.
    Value popAlloc;
    MemoryHandleAttr hdl = blob.getHandle();
    if (blob.getKind() == MemoryKind::Stack ||
        // FIXME(#32052): Persistent memory requires planning, but downcast to a
        // stack allocation for now.
        blob.getKind() == MemoryKind::Persistent) {
      popAlloc = POP::StackAllocationOp::create(
          b, PointerType::get(b.getI8Type()), hdl.getSize(),
          b.getIndexAttr(hdl.getAlign()));

      Value ptr = mlir::UnrealizedConversionCastOp::create(b, ptrType, popAlloc)
                      .getResult(0);
      materialized.insert(
          {idx, Value(LLVM::BitcastOp::create(b, ptrType, ptr))});

    } else {
      auto indexTy = SIMDType::getScalarIndexType(b.getContext());
      popAlloc = POP::AlignedAllocOp::create(
          b, PointerType::get(b.getI8Type()),
          ParamConstantOp::create(
              b, SIMDAttr::get(uint64_t(hdl.getAlign()), indexTy)),
          ParamConstantOp::create(
              b, SIMDAttr::get(uint64_t(hdl.getSize()), indexTy)));

      Value ptr = mlir::UnrealizedConversionCastOp::create(b, ptrType, popAlloc)
                      .getResult(0);
      materialized.insert(
          {idx, Value(LLVM::BitcastOp::create(b, ptrType, ptr))});
    }
  };

  std::function<ErrorOrSuccess(const MemoryBlobAttr &)>
      materializePtrRegionBlobs =
          [&](const MemoryBlobAttr &blob) -> ErrorOrSuccess {
    auto ptrIt = blob.getPointerRegions().begin();
    auto ptrEnd = blob.getPointerRegions().end();
    for (; ptrIt != ptrEnd; ++ptrIt) {
      if (materialized.contains(ptrIt->blobIndex))
        continue;

      const MemoryBlobAttr &ptrBlob = space[ptrIt->blobIndex];
      if (ptrBlob.getKind() == MemoryKind::Stack) {
        return Error("indirect access to interpreter stack memory");
      }
      materializeBlob(ptrBlob, ptrIt->blobIndex);
      ErrorOrSuccess result = materializePtrRegionBlobs(ptrBlob);
      if (result.isError())
        return result.takeError();
    }
    return success();
  };

  // Get the current blob for the memref.
  const MemoryBlobAttr &blob = space[refIndex];

  // A stack blob is an interpreter temporary the value borrows: nothing at
  // runtime owns it and the value can outlive this frame, so it is static.
  if (blob.getKind() == MemoryKind::Stack) {
    MaterializedBlobs &spaceBlobs = blobs[space];
    auto [it, inserted] = spaceBlobs.try_emplace(refIndex);
    if (inserted)
      it->second = getOrCreateStaticBlob(b.getLoc(), space, refIndex);
    return it->second;
  }

  // Materialize the blob
  materializeBlob(blob, refIndex);
  // Materialize pointer region blobs and recurse to
  // materialize each blob's pointer region.
  ErrorOrSuccess mprbResult = materializePtrRegionBlobs(blob);
  if (mprbResult.isError())
    return mprbResult.takeError();

  // Perform memcpy of non-global blobs while remapping pointer regions.
  int64_t pointerSize = imc.tc.getTarget().getDataLayout().getPointerSize();
  int64_t simdWidth = imc.tc.getTarget().getSimdBitWidth() / 8;

  for (auto [idx, blob] : llvm::enumerate(space)) {
    // Globals don't have pointer regions.
    if (isGlobalBlob(blob))
      continue;

    auto iter = materialized.find(idx);
    if (iter == materialized.end())
      continue;

    auto ptr = cast<Value>(iter->second);
    MemoryHandleAttr hdl = blob.getHandle();
    ArrayRef<char> data = hdl.getMemory().data;
    auto materializeStoreImpl = [&, align = hdl.getAlign()](int64_t idx,
                                                            int64_t size) {
      materializeVectorStores(idx, size, ptr, data.data(), b, ptrType, align);
    };

    // For large, contiguous chunks of memory with the same byte value,
    // "compress" the generated IR by emitting a memset instead of a huge number
    // of SIMD stores. This struct tracks the current compression state, which
    // has to be "committed". This will prevent large materialized blobs from
    // destroying compile time. However, if the user fills a large blob with
    // "random" data, not much can be done.
    struct CompressionState {
      int64_t startIdx;
      char value;
      int64_t numReps;
    };
    std::optional<CompressionState> compressionState;
    auto commitCompressedStores = [&] {
      if (!compressionState)
        return;
      auto [startIdx, value, numReps] = std::move(*compressionState);
      compressionState.reset();
      // Simple heuristic: if the compressed size is more than 8 times the
      // preferred SIMD width, then use a memset instead.
      if (numReps <= 8 * simdWidth) {
        for (int64_t i = 0; i < numReps; i += simdWidth)
          materializeStoreImpl(startIdx + i, std::min(simdWidth, numReps - i));
        return;
      }
      // Emit a memset.
      Value gep = LLVM::GEPOp::create(b, ptrType, b.getI8Type(), ptr,
                                      LLVM::GEPArg(startIdx),
                                      LLVM::GEPNoWrapFlags::inbounds);
      LLVM::MemsetOp::create(
          b, gep, LLVM::ConstantOp::create(b, b.getI8Type(), value),
          LLVM::ConstantOp::create(b, b.getI64Type(), numReps),
          /*isVolatile=*/false);
    };

    auto materializeStore = [&](int64_t idx, int64_t size) {
      if (size == 0)
        return;
      if (!llvm::all_equal(data.slice(idx, size))) {
        // No compression possible. Commit the current state and materialize the
        // next chunk.
        commitCompressedStores();
        materializeStoreImpl(idx, size);
      } else if (!compressionState) {
        // Start tracking a new compression state.
        compressionState = CompressionState{idx, data[idx], size};
      } else if (compressionState->value == data[idx]) {
        // Increase the size of the compressed chunk.
        compressionState->numReps += size;
      } else {
        // Commit the previous state.
        commitCompressedStores();
        compressionState = CompressionState{idx, data[idx], size};
      }
    };

    // Store the memory blob in chunks of the preferred SIMD width.
    auto ptrIt = blob.getPointerRegions().begin();
    auto ptrEnd = blob.getPointerRegions().end();
    for (int64_t i = 0, e = data.size(); i < e;) {
      // Check if the current chunk contains a pointer.
      if (ptrIt != ptrEnd && i <= ptrIt->offset &&
          ptrIt->offset < (i + simdWidth)) {
        // Store up to the pointer region.
        int64_t partSize = ptrIt->offset - i;
        materializeStore(i, partSize);
        i += partSize;

        // Store the pointer value to the current offset.
        commitCompressedStores();
        Value gep =
            LLVM::GEPOp::create(b, ptrType, b.getI8Type(), ptr, LLVM::GEPArg(i),
                                LLVM::GEPNoWrapFlags::inbounds);
        auto [_, index, offset] = *ptrIt++;
        LLVM::StoreOp::create(
            b, getBlobPointer(b, ptrType, materialized[index], index, offset),
            gep, llvm::MinAlign(hdl.getAlign(), i));
        i += pointerSize;
        continue;
      }
      materializeStore(i, std::min(simdWidth, e - i));
      i += simdWidth;
    }
    commitCompressedStores();
  }

  // Put materialized blob into a hashmap.
  if (iter == blobs.end()) {
    iter = blobs.try_emplace(space, std::move(materialized)).first;
  } else {
    for (auto &[idx, blob] : materialized)
      iter->second.insert({idx, std::move(blob)});
  }
  return iter->second[refIndex];
}

//===----------------------------------------------------------------------===//
// Attribute Conversion
//===----------------------------------------------------------------------===//

/// Convert a SIMD vector constant.
static Value convertSIMDAttr(ImplicitLocOpBuilder &b,
                             const mlir::LLVMTypeConverter &tc,
                             KGEN::SIMDAttr simd) {
  KGENDType dtype = *simd.getType().getResolvedDType();
  auto asConst = [&](TypedAttr value) {
    return LLVM::ConstantOp::create(b, value);
  };

  // Handle scalar constants.
  if (simd.getValues().size() == 1) {
    const KGEN::DTypeValue &value = simd.getValues().front();
    if (dtype.isBool())
      return asConst(b.getBoolAttr(value.getBoolVal()));
    if (dtype.isInt())
      return asConst(b.getIntegerAttr(
          b.getIntegerType(dtype.getIntegerWidthInBits()), value.getIntVal()));
    if (dtype.isIndex() || dtype.isUIndex() || dtype.isAddress()) {
      Value addr =
          asConst(b.getIntegerAttr(tc.getIndexType(), value.getIndexVal()));
      if (dtype.isIndex() || dtype.isUIndex())
        return addr;
      return LLVM::IntToPtrOp::create(
          b, LLVM::LLVMPointerType::get(b.getContext()), addr);
    }

    FloatType fpType = getEquivalentFloatType(b.getContext(), dtype);
    FloatAttr attrVal = b.getFloatAttr(fpType, value.getFloatVal());
    if (auto intWidth = isFPTyLoweredAsInt(fpType))
      return LLVM::ConstantOp::create(b, b.getIntegerType(*intWidth), attrVal);

    return asConst(attrVal);
  }

  // Handle vector constants.
  if (dtype.isBool()) {
    SmallVector<APInt> values;
    for (const KGEN::DTypeValue &value : simd.getValues())
      values.emplace_back(1, value.getBoolVal());
    return asConst(cast<TypedAttr>(IntArrayElementsAttr::get(
        VectorType::get(values.size(), b.getI1Type()), values)));
  }
  if (dtype.isInt()) {
    SmallVector<APInt> values;
    for (const KGEN::DTypeValue &value : simd.getValues())
      values.push_back(value.getIntVal());
    return asConst(cast<TypedAttr>(IntArrayElementsAttr::get(
        VectorType::get(values.size(),
                        b.getIntegerType(dtype.getIntegerWidthInBits())),
        values)));
  }
  if (dtype.isIndex() || dtype.isUIndex() || dtype.isAddress()) {
    SmallVector<APInt> values;
    auto indexType = cast<IntegerType>(tc.getIndexType());
    for (const KGEN::DTypeValue &value : simd.getValues())
      values.push_back(APInt(indexType.getWidth(), value.getIndexVal()));
    Value addr = asConst(cast<TypedAttr>(IntArrayElementsAttr::get(
        VectorType::get(values.size(), indexType), values)));
    if (dtype.isIndex() || dtype.isUIndex())
      return addr;
    return LLVM::IntToPtrOp::create(
        b,
        VectorType::get(values.size(),
                        LLVM::LLVMPointerType::get(b.getContext())),
        addr);
  }
  SmallVector<APFloat> values;
  for (const KGEN::DTypeValue &value : simd.getValues())
    values.push_back(value.getFloatVal());

  auto fpType = getEquivalentFloatType(b.getContext(), dtype);
  auto attrVal = cast<TypedAttr>(FloatArrayElementsAttr::get(
      VectorType::get(values.size(), fpType), values));

  if (auto intWidth = isFPTyLoweredAsInt(fpType)) {
    return LLVM::ConstantOp::create(
        b, VectorType::get(values.size(), b.getIntegerType(*intWidth)),
        attrVal);
  }

  return asConst(attrVal);
}

Value KGEN::materializeLLVMStruct(ImplicitLocOpBuilder &b, Type structType,
                                  ValueRange elements) {
  Value container = LLVM::UndefOp::create(b, structType);
  for (auto [index, element] : llvm::enumerate(elements))
    container = LLVM::InsertValueOp::create(b, container, element, index);

  return container;
}

void KGEN::replaceCallWithResult(mlir::RewriterBase &b, Operation *op,
                                 Value result) {
  if (!result) {
    b.eraseOp(op);
    return;
  }
  if (op->getNumResults() == 1) {
    b.replaceOp(op, result);
    return;
  }
  SmallVector<Value> results;
  results.reserve(op->getNumResults());
  for (unsigned i = 0, e = op->getNumResults(); i < e; ++i)
    results.push_back(LLVM::ExtractValueOp::create(b, op->getLoc(), result, i));
  b.replaceOp(op, results);
}

/// Lower each fragment at its byte offset. The fragments must fill the union's
/// size exactly.
static ErrorOr<SmallVector<std::pair<int64_t, Value>>>
collectUntaggedUnionFragments(
    ImplicitLocOpBuilder &b, const POPToLLVMTypeConverter &tc,
    InterpreterMemoryConverter *imc,
    InterpreterMemoryConverter::MaterializationScope *scope,
    UntaggedUnionAttr snapshot) {
  auto size = snapshot.getType().getTypeSize(tc.getTarget());
  if (!size)
    return Error("cannot lower unresolved untagged union field");
  SmallVector<std::pair<int64_t, Value>> fragments;
  int64_t offset = 0;
  for (TypedAttr fragment : snapshot.getFragments()) {
    auto fragmentSize = DataLayoutInterface::getTypeStoreSize(
        tc.getTarget(), fragment.getType());
    if (!fragmentSize || *fragmentSize <= 0 || *fragmentSize > *size - offset)
      return Error("untagged union fragments exceed the field extent");
    auto value = convertParameterToLLVM(b, tc, imc, scope, fragment);
    if (value.isError())
      return value.takeError();
    fragments.emplace_back(
        offset,
        tc.convertToMemoryValue(b, b.getLoc(), *value, fragment.getType()));
    offset += *fragmentSize;
  }
  if (offset != *size)
    return Error("untagged union fragments do not fill the field extent");
  return fragments;
}

ErrorOr<Value> KGEN::convertParameterToLLVM(
    ImplicitLocOpBuilder &b, const POPToLLVMTypeConverter &tc,
    InterpreterMemoryConverter *imc,
    InterpreterMemoryConverter::MaterializationScope *scope, TypedAttr attr) {

  //===--------------------------------------------------------------------===//
  // builtin

  // Convert valueless attributes to undef. A singleton's type has a single
  // inhabitant, so it lowers to a zero-sized aggregate and undef is exact.
  if (isa<SingletonAttr, UninitMemAttr>(attr)) {
    Type type = tc.convertType(attr.getType());
    if (!type)
      return Error("unknown type lowering uninitialized memory");
    return LLVM::UndefOp::create(b, type);
  }

  if (auto intCst = dyn_cast<IntegerAttr>(attr)) {
    // Check for index types a truncate index constants if required.
    if (isa<IndexType>(attr.getType())) {
      return LLVM::ConstantOp::create(
          b,
          b.getIntegerAttr(cast<IntegerType>(tc.getIndexType()),
                           intCst.getValue().trunc(tc.getIndexTypeBitwidth())));
    }

    // Drop the sign on integer attributes; LLVM is signless.
    return LLVM::ConstantOp::create(
        b, b.getIntegerAttr(cast<IntegerType>(tc.convertType(intCst.getType())),
                            intCst.getValue()));
  }

  if (auto fltCst = dyn_cast<FloatAttr>(attr)) {
    Type type = fltCst.getType();
    if (isFPTyLoweredAsInt(type)) {
      return LLVM::ConstantOp::create(b, tc.convertType(type),
                                      fltCst.getValue().bitcastToAPInt());
    }

    // Float attributes are fine as-is.
    return LLVM::ConstantOp::create(b, fltCst);
  }

  // Convert DType constants to `i8` constants of the DType's enum value.
  if (auto dtypeCst = dyn_cast<DTypeConstantAttr>(attr))
    return LLVM::ConstantOp::create(
        b, b.getI8IntegerAttr(dtypeCst.getDType().getValue()));

  // Convert `#kgen.none` to an empty struct.
  if (isa<NoneAttr>(attr))
    return LLVM::UndefOp::create(
        b, LLVM::LLVMStructType::getLiteral(b.getContext(), {}));

  // Convert pointer attributes (usually null pointers).
  if (auto ptr = dyn_cast<PointerAttr>(attr)) {
    return LLVM::IntToPtrOp::create(
        b, tc.convertType(ptr.getType()),
        LLVM::ConstantOp::create(
            b, b.getIntegerAttr(tc.getIndexType(), ptr.getAddr())),
        LLVM::DereferenceableAttr{});
  }

  // Store the value in its memory type to a stack allocation of its allocation
  // type.
  if (auto store = dyn_cast<StoreToMemAttr>(attr)) {
    ErrorOr<Value> loweredValue =
        convertParameterToLLVM(b, tc, imc, scope, store.getValue());
    if (loweredValue.isError())
      return loweredValue;
    Type kgenType = store.getValue().getType();
    Type allocationType = tc.convertAllocationType(kgenType);
    if (!allocationType)
      return Error("cannot lower stored constant allocation type");
    Value value =
        tc.convertToMemoryValue(b, b.getLoc(), loweredValue.get(), kgenType);
    unsigned align = getAlignment(&tc, cast<PointerType>(attr.getType()), {});
    Value ptr = LLVM::AllocaOp::create(
        b, tc.convertType(attr.getType()), allocationType,
        LLVM::ConstantOp::create(b, b.getI64IntegerAttr(1)), align);
    LLVM::StoreOp::create(b, value, ptr, align);
    return ptr;
  }

  // Materialize memrefs from the interpreter.
  if (scope)
    if (auto ref = dyn_cast<MemRefAttr>(attr))
      return scope->convertMemRef(b, ref);

  if (auto callable = dyn_cast<CallableSymbolAttrInterface>(attr)) {
    return LLVM::AddressOfOp::create(
        b, tc.convertType(callable.getType()),
        cast<FlatSymbolRefAttr>(callable.getSymbol()));
  }
  // TODO: we won't be needing this function after fully migration (hopefully),
  // the call-like ops should all take FuncType-d callee, and we will see a
  // plain FuncSymbolAttr that implements `CallableSymbolAttrInterface`.
  if (auto generator = FuncSymbolGenerator::dynCast(attr)) {
    return LLVM::AddressOfOp::create(
        b, tc.convertType(generator.getType()),
        cast<FlatSymbolRefAttr>(generator.getSymbol()));
  }

  //===--------------------------------------------------------------------===//
  // POP

  // Convert SIMD constants to an array of integer or float constants.
  if (auto simd = dyn_cast<KGEN::SIMDAttr>(attr))
    return convertSIMDAttr(b, tc, simd);

  // Convert array constants to LLVM array constants. Each element has the
  // allocation type of the element type.
  if (auto arrayAttr = dyn_cast<POP::ArrayAttr>(attr)) {
    Type type = tc.convertType(arrayAttr.getType());
    if (!type)
      return Error("cannot lower array constant with unknown type");
    Type elementType = arrayAttr.getType().getElementType();
    Value aggregate = LLVM::UndefOp::create(b, type);
    for (auto [idx, value] : llvm::enumerate(arrayAttr.getValues())) {
      ErrorOr<Value> loweredValue =
          convertParameterToLLVM(b, tc, imc, scope, value);
      if (loweredValue.isError())
        return loweredValue;
      Value element = tc.convertToAllocationValue(
          b, b.getLoc(), loweredValue.get(), elementType);
      aggregate = LLVM::InsertValueOp::create(b, aggregate, element, idx);
    }
    return aggregate;
  }

  // Convert struct constants to LLVM struct constants.
  if (auto structAttr = dyn_cast<StructAttr>(attr)) {
    auto kgenStructType = cast<StructType>(structAttr.getType());
    Type type = tc.convertType(kgenStructType);
    if (!type)
      return Error("cannot lower struct constant with unknown type");
    Value aggregate = LLVM::UndefOp::create(b, type);
    for (auto [logicalIdx, value] : llvm::enumerate(structAttr.getValues())) {
      ErrorOr<Value> loweredValue =
          convertParameterToLLVM(b, tc, imc, scope, value);
      if (loweredValue.isError())
        return loweredValue;
      // Use remapped field index to account for alignment padding.
      int64_t llvmIdx = tc.getRemappedFieldIndex(kgenStructType, logicalIdx);
      Value field = tc.convertToMemoryValue(b, b.getLoc(), loweredValue.get(),
                                            value.getType());
      aggregate = LLVM::InsertValueOp::create(b, aggregate, field, llvmIdx);
    }
    return aggregate;
  }

  // Lower an untagged union constant. Its fragments hold the union's bytes in
  // memory order. Each fragment is a plain byte, a pointer or a function
  // address. Store the fragments into a stack slot, then load the union's value
  // type from it. LLVM removes the slot when it can.
  if (auto snapshot = dyn_cast<UntaggedUnionAttr>(attr)) {
    // A global initializer has no stack. convertGlobalConstantToLLVM() lowers
    // the unions in it.
    Operation *parent = b.getInsertionBlock()->getParentOp();
    if (isa<LLVM::GlobalOp>(parent) ||
        parent->getParentOfType<LLVM::GlobalOp>())
      return Error("cannot lower untagged union value in a global initializer");
    auto function = dyn_cast<mlir::FunctionOpInterface>(parent);
    if (!function)
      function = parent->getParentOfType<mlir::FunctionOpInterface>();
    if (!function)
      return Error("cannot lower untagged union constant outside a function");

    auto type = snapshot.getType();
    auto align = type.getTypeAlign(tc.getTarget());
    Type llvmType = tc.convertType(type);
    Type allocationType = tc.convertAllocationType(type);
    if (!align || !llvmType || !allocationType)
      return Error("cannot lower unresolved untagged union field");
    auto fragments = collectUntaggedUnionFragments(b, tc, imc, scope, snapshot);
    if (fragments.isError())
      return fragments.takeError();

    // Keep the slot in the entry block so loops reuse it and SROA can promote
    // it.
    Value slot;
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&function.getFunctionBody().front());
      auto ptrType = LLVM::LLVMPointerType::get(
          b.getContext(), tc.getTarget().getDataLayout().getAllocaAddrSpace());
      slot = LLVM::AllocaOp::create(
          b, ptrType, allocationType,
          LLVM::ConstantOp::create(b, b.getI64IntegerAttr(1)), *align);
    }
    for (auto [offset, value] : *fragments) {
      Value index = LLVM::ConstantOp::create(b, b.getI64IntegerAttr(offset));
      Value ptr = LLVM::GEPOp::create(b, slot.getType(), b.getI8Type(), slot,
                                      ValueRange{index});
      LLVM::StoreOp::create(b, value, ptr, llvm::MinAlign(*align, offset));
    }
    return LLVM::LoadOp::create(b, llvmType, slot, *align);
  }

  // Bitpack union constants.
  if (auto unionAttr = dyn_cast<POP::UnionAttr>(attr)) {
    ErrorOr<Value> loweredValue =
        convertParameterToLLVM(b, tc, imc, scope, unionAttr.getValue());
    if (loweredValue.isError())
      return loweredValue;
    auto value = loweredValue.get();

    auto contentType =
        cast_or_null<LLVM::LLVMStructType>(tc.convertType(unionAttr.getType()));
    if (!contentType)
      return Error("cannot lower union constant with unknown type");
    VariantHelper helper(b, b.getLoc(), tc);
    return helper.materializeLLVMUnion(contentType, value);
  }

  // Unknown attribute to convert.
  return Error("cannot lower unknown attribute to LLVM: " +
               getParamAsString(attr));
}

/// Return a packed struct constant of `extent` bytes for a global initializer.
/// Each entry of `fields` is a byte offset and the value to put at it. Zero
/// bytes fill the gaps. The fields must be in offset order and must not
/// overlap. For example, an i64 at offset 4 in 16 bytes gives the packed
/// struct `<{ [4 x i8], i64, [4 x i8] }>`. Loads and stores of the global keep
/// the original type and alignment, because LLVM pointers are opaque.
static Value
materializeGlobalStorage(ImplicitLocOpBuilder &b,
                         const POPToLLVMTypeConverter &tc, int64_t extent,
                         ArrayRef<std::pair<int64_t, Value>> fields) {
  SmallVector<Type> types;
  SmallVector<Value> values;
  int64_t offset = 0;
  // Fill the gap up to `end` with zero bytes.
  auto padTo = [&](int64_t end) {
    assert(end >= offset && "global storage fields must not overlap");
    if (end != offset) {
      Type padding = LLVM::LLVMArrayType::get(b.getI8Type(), end - offset);
      types.push_back(padding);
      values.push_back(LLVM::ZeroOp::create(b, padding));
    }
    offset = end;
  };
  for (auto [fieldOffset, value] : fields) {
    padTo(fieldOffset);
    types.push_back(value.getType());
    values.push_back(value);
    offset += tc.getTypeAllocSize(value.getType());
  }
  padTo(extent);
  // LLVM adds no padding to a packed struct, so each value stays at its offset.
  auto type = LLVM::LLVMStructType::getLiteral(b.getContext(), types,
                                               /*isPacked=*/true);
  return materializeLLVMStruct(b, type, values);
}

/// Return true if `attr` is an untagged union constant or contains one in a
/// struct field or array element.
static bool containsUntaggedUnion(TypedAttr attr) {
  if (isa<UntaggedUnionAttr>(attr))
    return true;
  if (auto structure = dyn_cast<StructAttr>(attr))
    return llvm::any_of(structure.getValues(), containsUntaggedUnion);
  if (auto array = dyn_cast<POP::ArrayAttr>(attr))
    return llvm::any_of(array.getValues(), containsUntaggedUnion);
  return false;
}

/// Append each part of `attr` to `fields`, at its byte offset from `base`. A
/// part is a constant without an untagged union, or one fragment of a union.
/// The walk follows memory order, so `fields` stays in offset order.
static ErrorOrSuccess collectGlobalConstantFields(
    ImplicitLocOpBuilder &b, const POPToLLVMTypeConverter &tc,
    InterpreterMemoryConverter &imc,
    InterpreterMemoryConverter::MaterializationScope &scope, TypedAttr attr,
    int64_t base, SmallVectorImpl<std::pair<int64_t, Value>> &fields) {
  if (!containsUntaggedUnion(attr)) {
    auto value = convertParameterToLLVM(b, tc, &imc, &scope, attr);
    if (value.isError())
      return value.takeError();
    fields.emplace_back(
        base, tc.convertToMemoryValue(b, b.getLoc(), *value, attr.getType()));
    return success();
  }

  if (auto snapshot = dyn_cast<UntaggedUnionAttr>(attr)) {
    auto fragments =
        collectUntaggedUnionFragments(b, tc, &imc, &scope, snapshot);
    if (fragments.isError())
      return fragments.takeError();
    for (auto [offset, value] : *fragments)
      fields.emplace_back(base + offset, value);
    return success();
  }

  if (auto structure = dyn_cast<StructAttr>(attr)) {
    auto type = cast<StructType>(structure.getType());
    auto llvmType =
        dyn_cast_or_null<LLVM::LLVMStructType>(tc.convertType(type));
    if (!llvmType)
      return Error("cannot lower struct constant with unknown type");
    // The struct's LLVM type can have padding fields. They get no value.
    SmallVector<int64_t> offsets = tc.getStructFieldOffsets(llvmType);
    for (auto [logicalIndex, field] : llvm::enumerate(structure.getValues())) {
      int64_t index = tc.getRemappedFieldIndex(type, logicalIndex);
      auto result = collectGlobalConstantFields(b, tc, imc, scope, field,
                                                base + offsets[index], fields);
      if (result.isError())
        return result;
    }
    return success();
  }

  auto array = cast<POP::ArrayAttr>(attr);
  auto type =
      dyn_cast_or_null<LLVM::LLVMArrayType>(tc.convertType(array.getType()));
  if (!type)
    return Error("cannot lower array constant with unknown type");
  int64_t stride = tc.getTypeAllocSize(type.getElementType());
  for (auto [index, field] : llvm::enumerate(array.getValues())) {
    auto result = collectGlobalConstantFields(b, tc, imc, scope, field,
                                              base + index * stride, fields);
    if (result.isError())
      return result;
  }
  return success();
}

ErrorOr<Value> KGEN::convertGlobalConstantToLLVM(
    ImplicitLocOpBuilder &b, const POPToLLVMTypeConverter &tc,
    InterpreterMemoryConverter &imc,
    InterpreterMemoryConverter::MaterializationScope &scope, TypedAttr attr) {
  Type allocationType = tc.convertAllocationType(attr.getType());
  if (!allocationType)
    return Error("cannot lower global constant allocation type");
  int64_t allocationSize = tc.getTypeAllocSize(allocationType);
  SmallVector<std::pair<int64_t, Value>> fields;
  auto result = collectGlobalConstantFields(b, tc, imc, scope, attr, 0, fields);
  if (result.isError())
    return result.takeError();
  // A constant without an untagged union keeps its own LLVM type if that type
  // fills the allocation.
  if (!containsUntaggedUnion(attr) &&
      tc.getTypeAllocSize(fields.front().second.getType()) == allocationSize)
    return fields.front().second;
  return materializeGlobalStorage(b, tc, allocationSize, fields);
}

//===----------------------------------------------------------------------===//
// getWorkGroupSizeRange
//===----------------------------------------------------------------------===//

namespace {
/// Helper to extract the min and max values of a work-group-size attribute.
template <typename AttrT>
ErrorOr<std::pair<int64_t, int64_t>> getWorkGroupSizeRangeHelper(AttrT attr) {
  SmallVector<int64_t> values;
  if constexpr (std::is_same_v<POP::ArrayAttr, AttrT>) {
    if (attr.getValues().size() != 1 && attr.getValues().size() != 2)
      return Error("ArrayAttr must contain exactly one or two values");

    values =
        llvm::map_to_vector(attr.getValues(), [](Attribute attr) -> int64_t {
          if (auto integerAttr = ::dyn_cast<IntegerAttr>(attr))
            return static_cast<int64_t>(integerAttr.getInt());
          return static_cast<int64_t>(::cast<KGEN::SIMDAttr>(attr)
                                          .getValues()
                                          .front()
                                          .getIntVal()
                                          .getSExtValue());
        });
  } else if constexpr (std::is_same_v<IntegerAttr, AttrT>) {
    values.push_back(static_cast<int64_t>(attr.getInt()));
  } else {
    llvm_unreachable(
        "must be either an ArrayAttr of 1 element or an IntegerAttr");
  }
  if (values.size() == 1)
    values.insert(values.begin(), 1);

  return std::make_pair(values[0], values[1]);
}
} // namespace

ErrorOr<std::pair<int64_t, int64_t>>
KGEN::getWorkGroupSizeRange(Attribute value) {
  if (auto array = dyn_cast<POP::ArrayAttr>(value)) {
    return getWorkGroupSizeRangeHelper(array);
  }
  if (auto integer = dyn_cast<IntegerAttr>(value)) {
    return getWorkGroupSizeRangeHelper(integer);
  }
  return Error("attribute type must be either an ArrayAttr of 1 or 2 elements "
               "or an IntegerAttr");
}

//===----------------------------------------------------------------------===//
// squashPointlessCasts
//===----------------------------------------------------------------------===//

mlir::Value KGEN::squashPointlessCasts(mlir::Value v) {
  auto cast1Op = v.getDefiningOp<mlir::UnrealizedConversionCastOp>();
  if (!cast1Op || cast1Op.getNumOperands() != 1 || cast1Op.getNumResults() != 1)
    return v;

  auto cast2Op =
      cast1Op.getOperand(0).getDefiningOp<mlir::UnrealizedConversionCastOp>();
  if (!cast2Op || cast1Op.getNumOperands() != 1 ||
      cast1Op.getNumResults() != 1 ||
      cast2Op.getOperand(0).getType() != v.getType())
    return v;

  return squashPointlessCasts(cast2Op.getOperand(0));
}
