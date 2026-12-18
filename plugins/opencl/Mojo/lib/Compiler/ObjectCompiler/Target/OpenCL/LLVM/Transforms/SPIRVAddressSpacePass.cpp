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
// Implements plugins/opencl/docs/spirv-address-spaces.md. Rule and
// rejection numbers below refer to that document.
//
// The rewrite is a pure function of each type, so every function is rebuilt
// with `CloneFunctionInto` and a `ValueMapTypeRemapper`, which also rebuilds
// constants and call types. Three things are not a function of the type and
// are fixed up after cloning: allocas stay in Function storage (rule 1),
// kernel pointer parameters, including pointers inside by-value aggregate
// parameters, become CrossWorkgroup (rule 3), and constant
// globals move to CrossWorkgroup (rule 4). The pass first checks the whole
// module and rewrites nothing if any construct is unmappable.
//
//===----------------------------------------------------------------------===//

#include "SPIRVAddressSpacePass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <optional>
#include <string>
#include <vector>

using namespace llvm;

namespace {

// Mojo's address spaces (Mojo/stdlib/std/memory/address_space.mojo).
constexpr unsigned kMojoGeneric = 0;
constexpr unsigned kMojoGlobal = 1;
constexpr unsigned kMojoShared = 3;
constexpr unsigned kMojoConstant = 4;
constexpr unsigned kMojoLocal = 5;

// LLVM's SPIR-V address spaces (llvm/Support/SPIRVAddrSpace.h).
constexpr unsigned kFunction = 0;
constexpr unsigned kCrossWorkgroup = 1;
constexpr unsigned kUniformConstant = 2;
constexpr unsigned kWorkgroup = 3;
constexpr unsigned kGeneric = 4;

/// The total map of rule 2, or nullopt for a space it does not cover
/// (rejection 1).
std::optional<unsigned> mapAddressSpace(unsigned mojo) {
  switch (mojo) {
  case kMojoGeneric:
    return kGeneric;
  case kMojoGlobal:
    return kCrossWorkgroup;
  case kMojoShared:
    return kWorkgroup;
  case kMojoConstant:
    return kUniformConstant;
  case kMojoLocal:
    return kFunction;
  default:
    return std::nullopt;
  }
}

bool isSpecificCastableToGeneric(unsigned spirv) {
  return spirv == kFunction || spirv == kCrossWorkgroup || spirv == kWorkgroup;
}

/// Rule 2 as a type remapper. Spaces outside the map are left alone; the
/// checks reject them before any rewrite.
class AddressSpaceTypeMapper final : public ValueMapTypeRemapper {
public:
  Type *remapType(Type *type) override {
    auto it = cache.find(type);
    if (it != cache.end())
      return it->second;
    Type *mapped = compute(type);
    cache[type] = mapped;
    return mapped;
  }

private:
  Type *compute(Type *type) {
    LLVMContext &ctx = type->getContext();
    if (auto *ptr = dyn_cast<PointerType>(type)) {
      std::optional<unsigned> space = mapAddressSpace(ptr->getAddressSpace());
      return space ? PointerType::get(ctx, *space) : type;
    }
    if (auto *array = dyn_cast<ArrayType>(type))
      return ArrayType::get(remapType(array->getElementType()),
                            array->getNumElements());
    if (auto *vector = dyn_cast<VectorType>(type))
      return VectorType::get(remapType(vector->getElementType()),
                             vector->getElementCount());
    if (auto *fn = dyn_cast<FunctionType>(type)) {
      SmallVector<Type *> params;
      for (Type *param : fn->params())
        params.push_back(remapType(param));
      return FunctionType::get(remapType(fn->getReturnType()), params,
                               fn->isVarArg());
    }
    if (auto *st = dyn_cast<StructType>(type)) {
      if (st->isOpaque())
        return st;
      SmallVector<Type *> elements;
      bool changed = false;
      for (Type *element : st->elements()) {
        elements.push_back(remapType(element));
        changed |= elements.back() != element;
      }
      if (!changed)
        return st;
      if (st->isLiteral())
        return StructType::get(ctx, elements, st->isPacked());
      // Opaque pointers make a struct unable to contain itself, so the
      // recursion above terminates without a placeholder. Same layout: every
      // pointer in this data layout is 64 bits.
      return StructType::create(
          ctx, elements, st->hasName() ? (st->getName() + ".spv").str() : "",
          st->isPacked());
    }
    return type;
  }

  DenseMap<Type *, Type *> cache;
};

/// Collects `spirv-addrspace: <function>: <value>: <reason>` lines.
class Diagnostics {
public:
  void report(StringRef where, const Value *value, const Twine &reason) {
    std::string line;
    raw_string_ostream os(line);
    os << "spirv-addrspace: " << where << ": " << describe(value) << ": "
       << reason;
    lines.push_back(std::move(line));
  }
  void report(const Function &fn, const Value *value, const Twine &reason) {
    report(fn.getName(), value, reason);
  }

  bool empty() const { return lines.empty(); }

  [[noreturn]] void fail() const {
    for (const std::string &line : lines)
      errs() << line << "\n";
    errs().flush();
    report_fatal_error(Twine("spirv-addrspace: ") + Twine(lines.size()) +
                           " construct(s) cannot be mapped to SPIR-V address "
                           "spaces",
                       /*gen_crash_diag=*/false);
  }

private:
  static std::string describe(const Value *value) {
    std::string text;
    raw_string_ostream os(text);
    if (!value) {
      os << "<module>";
    } else if (value->hasName()) {
      os << (isa<GlobalValue>(value) ? "@" : "%") << value->getName();
    } else {
      value->print(os);
      // A terminator prints over several lines; keep one line per problem.
      SmallVector<StringRef> pieces;
      StringRef(text).split(pieces, '\n', -1, /*KeepEmpty=*/false);
      std::string line;
      for (StringRef piece : pieces) {
        if (!line.empty())
          line += ' ';
        line += piece.trim().str();
      }
      return line;
    }
    return text;
  }

  std::vector<std::string> lines;
};

bool isKernel(const Function &fn) {
  return fn.getCallingConv() == CallingConv::SPIR_KERNEL;
}

bool isLLVMGlobal(const GlobalValue &global) {
  return global.getName().starts_with("llvm.");
}

enum class HeapCall { None, Allocate, Free };

/// Rule 8: the libc heap functions, matched by name on external declarations.
/// The device has no heap; the stdlib's GPU paths reach these through no hook
/// a plugin can set (for example the `String` messages of checked indexing
/// under `-D ASSERT=all`).
HeapCall classifyHeapCall(const Function &callee) {
  if (!callee.isDeclaration() || callee.isIntrinsic())
    return HeapCall::None;
  StringRef name = callee.getName();
  if (name == "malloc" || name == "aligned_alloc" || name == "calloc" ||
      name == "realloc")
    return HeapCall::Allocate;
  if (name == "free")
    return HeapCall::Free;
  return HeapCall::None;
}

/// The special globals whose element types LLVM checks; the type map would
/// make them arrays of Generic pointers that the verifier rejects.
bool isSpecialArrayGlobal(const GlobalValue &global) {
  StringRef name = global.getName();
  return name == "llvm.global_ctors" || name == "llvm.global_dtors" ||
         name == "llvm.used" || name == "llvm.compiler.used";
}

bool isTrap(const Function &callee) {
  switch (callee.getIntrinsicID()) {
  case Intrinsic::trap:
  case Intrinsic::debugtrap:
  case Intrinsic::ubsantrap:
    return true;
  default:
    return false;
  }
}

bool typeHasPointer(Type *type) {
  if (type->isPointerTy())
    return true;
  if (auto *fn = dyn_cast<FunctionType>(type))
    return typeHasPointer(fn->getReturnType()) ||
           any_of(fn->params(), typeHasPointer);
  return any_of(type->subtypes(), typeHasPointer);
}

/// Calls `fn` on every pointer type inside `type`, through structs, arrays and
/// vectors.
template <typename Fn>
void forEachPointer(Type *type, Fn &&fn) {
  if (auto *ptr = dyn_cast<PointerType>(type))
    return fn(ptr);
  for (Type *sub : type->subtypes())
    forEachPointer(sub, fn);
}

/// Returns a pointer address space in `type` that rejection 1 forbids.
std::optional<unsigned> findUnmappedAddressSpace(Type *type) {
  if (auto *ptr = dyn_cast<PointerType>(type)) {
    if (!mapAddressSpace(ptr->getAddressSpace()))
      return ptr->getAddressSpace();
    return std::nullopt;
  }
  for (Type *sub : type->subtypes())
    if (std::optional<unsigned> space = findUnmappedAddressSpace(sub))
      return space;
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Checks before the rewrite
//===----------------------------------------------------------------------===//

class PreChecker {
public:
  PreChecker(Module &module, Diagnostics &diags)
      : module(module), diags(diags) {}

  void run() {
    for (GlobalVariable &global : module.globals())
      checkGlobal(global);
    for (Function &fn : module) {
      checkFunctionUses(fn);
      if (fn.isDeclaration())
        continue;
      if (std::optional<unsigned> space =
              findUnmappedAddressSpace(fn.getReturnType()))
        reportSpace(fn.getName(), &fn, *space);
      for (Argument &arg : fn.args())
        if (std::optional<unsigned> space =
                findUnmappedAddressSpace(arg.getType()))
          reportSpace(fn.getName(), &arg, *space);
      if (isKernel(fn))
        checkKernelParams(fn);
      for (Instruction &inst : instructions(fn))
        checkInstruction(fn, inst);
    }
  }

private:
  void reportSpace(StringRef where, const Value *value, unsigned space) {
    diags.report(where, value,
                 "pointer in address space " + Twine(space) +
                     " has no SPIR-V mapping");
  }

  // Rule 4 and rejection 8.
  void checkGlobal(GlobalVariable &global) {
    StringRef where = "<module>";
    if (std::optional<unsigned> space =
            findUnmappedAddressSpace(global.getType()))
      return reportSpace(where, &global, *space);
    if (std::optional<unsigned> space =
            findUnmappedAddressSpace(global.getValueType()))
      return reportSpace(where, &global, *space);
    if (isSpecialArrayGlobal(global))
      return diags.report(where, &global,
                          "special global is not supported in SPIR-V device "
                          "code: there are no device constructors or used "
                          "lists");
    if (isLLVMGlobal(global))
      return;
    if (global.isDeclaration())
      return diags.report(where, &global,
                          "external global (extern pointer symbol) is not "
                          "supported");
    switch (global.getAddressSpace()) {
    case kMojoGeneric:
      if (!global.isConstant())
        diags.report(where, &global,
                     "mutable global in address space 0 is not supported");
      break;
    case kMojoConstant:
      diags.report(where, &global,
                   "CONSTANT (4) global is not supported: OpenCL kernels "
                   "cannot write constant memory");
      break;
    case kMojoLocal:
      diags.report(where, &global, "LOCAL (5) global is not supported");
      break;
    default:
      break;
    }
    if (global.hasInitializer())
      checkConstant(where, &global, global.getInitializer());
  }

  // Rejections 6 and 7 on a function's uses.
  void checkFunctionUses(Function &fn) {
    for (const Use &use : fn.uses()) {
      auto *call = dyn_cast<CallBase>(use.getUser());
      if (call && call->isCallee(&use))
        continue;
      if (auto *user = dyn_cast<GlobalVariable>(use.getUser());
          user && isLLVMGlobal(*user))
        continue;
      if (auto *inst = dyn_cast<Instruction>(use.getUser()))
        diags.report(*inst->getFunction(), inst,
                     "address of function @" + fn.getName() +
                         " used as data is not supported");
      else
        diags.report("<module>", &fn,
                     "address of function used as data is not supported");
    }
  }

  // Rejection 5. A pointer inside a by-value aggregate parameter is held to
  // the same spaces as a pointer parameter, since rule 3 retypes both.
  void checkKernelParams(Function &fn) {
    for (Argument &arg : fn.args()) {
      if (arg.hasByValAttr() || arg.hasByRefAttr()) {
        diags.report(fn, &arg,
                     "kernel parameter passed by value in memory (byval or "
                     "byref) is not supported");
        continue;
      }
      const bool aggregate = !arg.getType()->isPointerTy();
      const char *what = aggregate ? "pointer in a by-value kernel parameter"
                                   : "kernel parameter";
      bool reported = false;
      forEachPointer(arg.getType(), [&](PointerType *ptr) {
        if (reported)
          return;
        unsigned space = ptr->getAddressSpace();
        if (space == kMojoShared)
          diags.report(fn, &arg,
                       Twine("SHARED (3) ") + what +
                           " is not supported until dynamic shared memory is "
                           "designed");
        else if (space == kMojoConstant)
          diags.report(fn, &arg,
                       Twine("CONSTANT (4) ") + what + " is not supported");
        else if (space == kMojoLocal)
          diags.report(fn, &arg,
                       Twine("LOCAL (5) ") + what + " is not supported");
        else
          return;
        reported = true;
      });
      if (!reported && aggregate && isa<VectorType>(arg.getType()) &&
          typeHasPointer(arg.getType()))
        diags.report(fn, &arg,
                     "vector of pointers kernel parameter is not supported");
    }
  }

  void checkInstruction(Function &fn, Instruction &inst) {
    if (std::optional<unsigned> space =
            findUnmappedAddressSpace(inst.getType()))
      return reportSpace(fn.getName(), &inst, *space);
    if (auto *alloca = dyn_cast<AllocaInst>(&inst)) {
      if (alloca->getAddressSpace() != 0)
        diags.report(fn, &inst, "alloca outside address space 0");
      if (std::optional<unsigned> space =
              findUnmappedAddressSpace(alloca->getAllocatedType()))
        return reportSpace(fn.getName(), &inst, *space);
    }
    if (auto *gep = dyn_cast<GetElementPtrInst>(&inst))
      if (std::optional<unsigned> space =
              findUnmappedAddressSpace(gep->getSourceElementType()))
        return reportSpace(fn.getName(), &inst, *space);
    for (const Use &operand : inst.operands()) {
      if (std::optional<unsigned> space =
              findUnmappedAddressSpace(operand->getType()))
        return reportSpace(fn.getName(), &inst, *space);
      if (auto *constant = dyn_cast<Constant>(operand.get());
          constant && !isa<GlobalValue>(constant))
        checkConstant(fn.getName(), &inst, constant);
    }

    if (isa<InvokeInst, CallBrInst>(inst))
      return diags.report(fn, &inst,
                          "invoke and callbr are not supported: SPIR-V device "
                          "code has no unwinding or asm goto");
    if (auto *cast = dyn_cast<AddrSpaceCastInst>(&inst))
      checkCast(fn.getName(), &inst, cast->getSrcAddressSpace(),
                cast->getDestAddressSpace());
    else if (auto *intToPtr = dyn_cast<IntToPtrInst>(&inst))
      checkIntToPtr(fn.getName(), &inst, intToPtr->getAddressSpace());
    else if (auto *call = dyn_cast<CallBase>(&inst))
      checkCall(fn, *call);
  }

  void checkCall(Function &fn, CallBase &call) {
    if (std::optional<unsigned> space =
            findUnmappedAddressSpace(call.getFunctionType()))
      return reportSpace(fn.getName(), &call, *space);
    if (call.isInlineAsm()) {
      if (typeHasPointer(call.getFunctionType()))
        diags.report(fn, &call,
                     "inline assembly with pointer operands is not supported");
      return;
    }
    Function *callee = call.getCalledFunction();
    if (!callee)
      return diags.report(fn, &call, "indirect call is not supported");
    if (callee->isDeclaration() && !callee->isIntrinsic() &&
        classifyHeapCall(*callee) == HeapCall::None &&
        typeHasPointer(callee->getFunctionType()))
      diags.report(
          fn, &call,
          "call to external function @" + callee->getName() +
              " with a pointer in its signature is not supported: OpenCL "
              "builtins encode the address space in the mangled "
              "name");
  }

  // Rule 6 and rejections 2 and 3, on the spaces after the map.
  void checkCast(StringRef where, const Value *value, unsigned srcMojo,
                 unsigned dstMojo) {
    std::optional<unsigned> src = mapAddressSpace(srcMojo);
    std::optional<unsigned> dst = mapAddressSpace(dstMojo);
    if (!src || !dst || *src == *dst)
      return;
    if (*src == kUniformConstant || *dst == kUniformConstant)
      return diags.report(where, value,
                          "cast between address spaces " + Twine(srcMojo) +
                              " and " + Twine(dstMojo) +
                              " involves UniformConstant, which casts to no "
                              "other space");
    if ((*src == kGeneric && isSpecificCastableToGeneric(*dst)) ||
        (*dst == kGeneric && isSpecificCastableToGeneric(*src)))
      return;
    diags.report(where, value,
                 "cast between address spaces " + Twine(srcMojo) + " and " +
                     Twine(dstMojo) +
                     " maps to a cast between two specific SPIR-V spaces, "
                     "which is always null");
  }

  // Rejection 4.
  void checkIntToPtr(StringRef where, const Value *value, unsigned dstMojo) {
    std::optional<unsigned> dst = mapAddressSpace(dstMojo);
    if (dst &&
        (*dst == kGeneric || *dst == kCrossWorkgroup || *dst == kWorkgroup))
      return;
    diags.report(where, value,
                 "inttoptr to address space " + Twine(dstMojo) +
                     " is not supported");
  }

  void checkConstant(StringRef where, const Value *value,
                     const Constant *constant) {
    if (!visitedConstants.insert(constant).second)
      return;
    if (std::optional<unsigned> space =
            findUnmappedAddressSpace(constant->getType()))
      return reportSpace(where, value, *space);
    if (isa<BlockAddress>(constant))
      return diags.report(where, value,
                          "blockaddress is not supported: SPIR-V has no "
                          "indirect branch");
    if (auto *expr = dyn_cast<ConstantExpr>(constant)) {
      if (expr->getOpcode() == Instruction::AddrSpaceCast)
        checkCast(where, value,
                  expr->getOperand(0)->getType()->getPointerAddressSpace(),
                  expr->getType()->getPointerAddressSpace());
      else if (expr->getOpcode() == Instruction::IntToPtr)
        checkIntToPtr(where, value, expr->getType()->getPointerAddressSpace());
    }
    for (const Use &operand : constant->operands())
      if (auto *sub = dyn_cast<Constant>(operand.get());
          sub && !isa<GlobalValue>(sub))
        checkConstant(where, value, sub);
  }

  Module &module;
  Diagnostics &diags;
  SmallPtrSet<const Constant *, 32> visitedConstants;
};

//===----------------------------------------------------------------------===//
// The rewrite
//===----------------------------------------------------------------------===//

class Rewriter {
public:
  explicit Rewriter(Module &module)
      : module(module), ctx(module.getContext()) {}

  void run() {
    lowerHeapCalls();
    mapGlobals();
    mapFunctions();
    for (auto &[oldGlobal, newGlobal] : globalPairs)
      if (oldGlobal->hasInitializer())
        newGlobal->setInitializer(
            MapValue(oldGlobal->getInitializer(), vmap, RF_None, &types));
    // A kept global's initializer can still name a replaced one, for example
    // through `ptrtoint`.
    for (GlobalVariable *global : keptGlobals)
      if (global->hasInitializer())
        global->setInitializer(
            MapValue(global->getInitializer(), vmap, RF_None, &types));
    for (auto &[oldFn, newFn] : functionPairs)
      cloneBody(*oldFn, *newFn);
    eraseOld();
    lowerAborts();
  }

private:
  // Rule 8. An allocation traps where it would run, so the kernel aborts
  // there; a `free` can only receive a pointer from a trapped allocation, so
  // it is deleted. Frees go first, because trapping an allocation deletes the
  // rest of its block, which can hold a collected `free`.
  void lowerHeapCalls() {
    SmallVector<CallBase *> allocations, frees;
    for (Function &fn : module)
      for (Instruction &inst : instructions(fn))
        if (auto *call = dyn_cast<CallBase>(&inst))
          if (Function *callee = call->getCalledFunction()) {
            HeapCall kind = classifyHeapCall(*callee);
            if (kind == HeapCall::Allocate)
              allocations.push_back(call);
            else if (kind == HeapCall::Free)
              frees.push_back(call);
          }
    if (allocations.empty() && frees.empty())
      return;

    SmallPtrSet<Function *, 8> touched, callees;
    for (CallBase *call : frees) {
      callees.insert(call->getCalledFunction());
      call->eraseFromParent();
    }
    Function *trap =
        Intrinsic::getOrInsertDeclaration(&module, Intrinsic::trap);
    // Last first: trapping one deletes the rest of its block, including any
    // later allocation there.
    for (CallBase *call : reverse(allocations)) {
      callees.insert(call->getCalledFunction());
      touched.insert(call->getFunction());
      CallInst::Create(trap, "", call->getIterator());
      call->replaceAllUsesWith(PoisonValue::get(call->getType()));
      changeToUnreachable(call);
    }
    for (Function *fn : touched)
      removeUnreachableBlocks(*fn);
    for (Function *callee : callees)
      if (callee->use_empty())
        callee->eraseFromParent();
  }

  // Rule 9. The SPIR-V backend emits nothing for `llvm.trap`, so `trap;
  // unreachable` would become a bare `OpUnreachable`: undefined behaviour,
  // not an abort. A volatile store to the Generic null pointer faults
  // instead, so the runtime observes the abort. Null is a defined address
  // outside address space 0, so the optimizer keeps the store. Runs after
  // the rewrite, so rule 8's traps take the same path.
  void lowerAborts() {
    SmallVector<CallInst *> traps;
    for (Function &fn : module)
      for (Instruction &inst : instructions(fn))
        if (auto *call = dyn_cast<CallInst>(&inst))
          if (Function *callee = call->getCalledFunction();
              callee && isTrap(*callee))
            traps.push_back(call);
    if (traps.empty())
      return;

    Type *i8 = Type::getInt8Ty(ctx);
    Constant *null = ConstantPointerNull::get(PointerType::get(ctx, kGeneric));
    SmallPtrSet<Function *, 8> touched, callees;
    // Last first: making a block unreachable deletes any later trap in it.
    for (CallInst *call : reverse(traps)) {
      touched.insert(call->getFunction());
      callees.insert(call->getCalledFunction());
      new StoreInst(ConstantInt::get(i8, 0), null, /*isVolatile=*/true,
                    Align(1), call->getIterator());
      Instruction *next = call->getNextNode();
      call->eraseFromParent();
      if (!isa<UnreachableInst>(next))
        changeToUnreachable(next);
    }
    for (Function *fn : touched)
      removeUnreachableBlocks(*fn);
    for (Function *callee : callees)
      if (callee->use_empty())
        callee->eraseFromParent();
  }

  // Rule 4: globals by structure, never by name.
  void mapGlobals() {
    // New globals are appended to the list, so walk a snapshot.
    SmallVector<GlobalVariable *> globals;
    for (GlobalVariable &global : module.globals())
      globals.push_back(&global);
    for (GlobalVariable *globalPtr : globals) {
      GlobalVariable &global = *globalPtr;
      Type *valueType = types.remapType(global.getValueType());
      unsigned space = global.getAddressSpace();
      bool moveToCrossWorkgroup =
          !isLLVMGlobal(global) && space == kMojoGeneric;
      unsigned newSpace = moveToCrossWorkgroup ? kCrossWorkgroup : space;
      if (valueType == global.getValueType() && newSpace == space) {
        vmap[&global] = &global;
        keptGlobals.push_back(&global);
        continue;
      }
      auto *replacement = new GlobalVariable(
          module, valueType, global.isConstant(), global.getLinkage(),
          /*Initializer=*/nullptr, "", /*InsertBefore=*/nullptr,
          global.getThreadLocalMode(), newSpace,
          global.isExternallyInitialized());
      replacement->copyAttributesFrom(&global);
      replacement->copyMetadata(&global, /*Offset=*/0);
      replacement->takeName(&global);
      globalPairs.emplace_back(&global, replacement);

      // Uses keep seeing a pointer of the mapped type: a moved constant is
      // reached through a constant cast to Generic, so its address can flow
      // anywhere a Mojo generic pointer flows.
      Constant *mapped = replacement;
      Type *usedType = types.remapType(global.getType());
      if (usedType != replacement->getType())
        mapped = ConstantExpr::getAddrSpaceCast(replacement, usedType);
      vmap[&global] = mapped;
    }
  }

  void mapFunctions() {
    // New functions are appended to the list, so walk a snapshot.
    SmallVector<Function *> functions;
    for (Function &fn : module)
      functions.push_back(&fn);
    // Overloaded intrinsics whose types change are renamed before any is
    // re-declared: a mapped name can be the current name of another one (Mojo
    // GENERIC `.p0` becomes `.p4`, which Mojo CONSTANT uses before the map).
    std::vector<std::pair<Function *, Intrinsic::ID>> changedIntrinsics;
    for (Function *fn : functions) {
      if (!fn->isIntrinsic())
        continue;
      if (types.remapType(fn->getFunctionType()) == fn->getFunctionType()) {
        vmap[fn] = fn;
        continue;
      }
      changedIntrinsics.emplace_back(fn, fn->getIntrinsicID());
      fn->setName("");
    }
    // Rule 5: overloaded intrinsics are re-declared for the mapped types.
    for (auto [fn, id] : changedIntrinsics) {
      auto *type = cast<FunctionType>(types.remapType(fn->getFunctionType()));
      vmap[fn] = Intrinsic::getOrInsertDeclaration(
          &module, id, type->getReturnType(), type->params());
      oldIntrinsics.push_back(fn);
    }

    for (Function *fnPtr : functions) {
      Function &fn = *fnPtr;
      if (vmap.count(&fn))
        continue;
      if (fn.isDeclaration()) {
        // A pointer-typed declaration that is still referenced was rejected
        // (rejection 6); an unreferenced one is dead.
        if (typeHasPointer(fn.getFunctionType()) && fn.use_empty())
          deadDeclarations.push_back(&fn);
        vmap[&fn] = &fn;
        continue;
      }
      FunctionType *type =
          cast<FunctionType>(types.remapType(fn.getFunctionType()));
      if (isKernel(fn))
        type = kernelType(fn);
      Function *replacement = Function::Create(
          type, fn.getLinkage(), fn.getAddressSpace(), "", &module);
      replacement->takeName(&fn);
      functionPairs.emplace_back(&fn, replacement);
      vmap[&fn] = replacement;
    }
  }

  // Rule 3: Mojo generic pointer parameters of a kernel become CrossWorkgroup,
  // and so do Mojo generic pointers inside a by-value aggregate parameter.
  FunctionType *kernelType(Function &fn) {
    auto *mapped = cast<FunctionType>(types.remapType(fn.getFunctionType()));
    SmallVector<Type *> params;
    for (Type *param : fn.getFunctionType()->params())
      params.push_back(kernelParamType(param));
    return FunctionType::get(mapped->getReturnType(), params, false);
  }

  // The kernel ABI type of a parameter: rule 2's map, except that Mojo
  // generic pointers become CrossWorkgroup rather than Generic. An aggregate
  // that changes becomes a literal struct or array: the backend emits
  // `OpTypeStruct` either way, and the body keeps rule 2's type.
  Type *kernelParamType(Type *type) {
    if (auto *ptr = dyn_cast<PointerType>(type))
      return ptr->getAddressSpace() == kMojoGeneric
                 ? PointerType::get(ctx, kCrossWorkgroup)
                 : types.remapType(type);
    if (auto *array = dyn_cast<ArrayType>(type)) {
      Type *element = kernelParamType(array->getElementType());
      if (element == types.remapType(array->getElementType()))
        return types.remapType(type);
      return ArrayType::get(element, array->getNumElements());
    }
    if (auto *st = dyn_cast<StructType>(type); st && !st->isOpaque()) {
      SmallVector<Type *> elements;
      bool differs = false;
      for (Type *element : st->elements()) {
        elements.push_back(kernelParamType(element));
        differs |= elements.back() != types.remapType(element);
      }
      if (!differs)
        return types.remapType(type);
      return StructType::get(ctx, elements, st->isPacked());
    }
    return types.remapType(type);
  }

  // Rebuilds a kernel parameter of ABI type `value` as rule 2's type `to`:
  // a cast to Generic for a pointer, and for an aggregate an extract, a
  // rebuild and an insert per member. The new instructions are appended to
  // `out` in dependency order, to be placed at entry once the body exists.
  static Value *toBodyType(Value *value, Type *to,
                           SmallVectorImpl<Instruction *> &out,
                           const Twine &name) {
    if (value->getType() == to)
      return value;
    if (isa<PointerType>(to)) {
      out.push_back(new AddrSpaceCastInst(value, to, name));
      return out.back();
    }
    Value *rebuilt = PoisonValue::get(to);
    unsigned numMembers = isa<StructType>(to)
                              ? cast<StructType>(to)->getNumElements()
                              : cast<ArrayType>(to)->getNumElements();
    for (unsigned i = 0; i < numMembers; ++i) {
      out.push_back(ExtractValueInst::Create(value, {i}));
      Value *member =
          toBodyType(out.back(), GetElementPtrInst::getTypeAtIndex(to, i), out,
                     name + "." + Twine(i));
      out.push_back(InsertValueInst::Create(rebuilt, member, {i},
                                            i + 1 == numMembers ? name : ""));
      rebuilt = out.back();
    }
    return rebuilt;
  }

  void cloneBody(Function &oldFn, Function &newFn) {
    // A kernel's retyped parameter reaches the body through a Generic cast,
    // created here and placed at entry once the body exists.
    SmallVector<Instruction *> entryCasts;
    for (auto [oldArg, newArg] : zip(oldFn.args(), newFn.args())) {
      newArg.setName(oldArg.getName());
      if (types.remapType(oldArg.getType()) == newArg.getType()) {
        vmap[&oldArg] = &newArg;
        continue;
      }
      if (oldArg.hasName())
        newArg.setName(oldArg.getName() + ".cw");
      vmap[&oldArg] = toBodyType(&newArg, types.remapType(oldArg.getType()),
                                 entryCasts, oldArg.getName());
    }

    SmallVector<ReturnInst *> returns;
    CloneFunctionInto(&newFn, &oldFn, vmap,
                      CloneFunctionChangeType::GlobalChanges, returns, "",
                      nullptr, &types);

    // `CloneFunctionInto` keeps parameter attributes only for parameters that
    // map to an argument.
    for (Argument &oldArg : oldFn.args())
      if (!isa<Argument>(vmap.lookup(&oldArg)))
        newFn.addParamAttrs(
            oldArg.getArgNo(),
            AttrBuilder(
                ctx, oldFn.getAttributes().getParamAttrs(oldArg.getArgNo())));

    BasicBlock &entry = newFn.getEntryBlock();
    for (Instruction *cast : reverse(entryCasts))
      cast->insertBefore(entry.getFirstInsertionPt());

    keepAllocasInFunctionStorage(newFn);
    foldCasts(newFn);
  }

  // Rule 1. The cloned alloca's type was mapped to Generic like every other
  // `ptr`; it is rebuilt in Function storage behind one cast to Generic.
  void keepAllocasInFunctionStorage(Function &fn) {
    SmallVector<AllocaInst *> allocas;
    for (Instruction &inst : instructions(fn))
      if (auto *alloca = dyn_cast<AllocaInst>(&inst))
        allocas.push_back(alloca);

    for (AllocaInst *old : allocas) {
      auto *alloca = new AllocaInst(old->getAllocatedType(), kFunction,
                                    old->getArraySize(), old->getAlign(), "",
                                    old->getIterator());
      alloca->takeName(old);
      alloca->copyMetadata(*old);
      alloca->setUsedWithInAlloca(old->isUsedWithInAlloca());
      auto *toGeneric = new AddrSpaceCastInst(
          alloca, old->getType(), alloca->getName() + ".g", old->getIterator());
      old->replaceAllUsesWith(toGeneric);
      old->eraseFromParent();

      // The verifier requires lifetime markers on the alloca itself, and a
      // declare record should describe the storage, not a cast of it.
      for (User *user : make_early_inc_range(toGeneric->users())) {
        auto *intrinsic = dyn_cast<IntrinsicInst>(user);
        if (!intrinsic || !intrinsic->isLifetimeStartOrEnd())
          continue;
        for (Use &operand : intrinsic->args())
          if (operand.get() == toGeneric)
            operand.set(alloca);
        redeclareForOperands(*intrinsic);
      }
      for (DbgVariableRecord *record : findDVRDeclares(toGeneric))
        record->replaceVariableLocationOp(toGeneric, alloca);
    }
  }

  void redeclareForOperands(IntrinsicInst &call) {
    SmallVector<Type *> params;
    for (Value *arg : call.args())
      params.push_back(arg->getType());
    Function *decl = Intrinsic::getOrInsertDeclaration(
        &module, call.getIntrinsicID(), call.getType(), params);
    call.setCalledFunction(decl);
  }

  // Rule 6: a cast to its own space, or a round trip back to the original
  // type (Mojo's LOCAL pattern: alloca, cast to Generic, cast to Function),
  // disappears.
  static void foldCasts(Function &fn) {
    SmallVector<AddrSpaceCastInst *> casts;
    for (Instruction &inst : instructions(fn))
      if (auto *cast = dyn_cast<AddrSpaceCastInst>(&inst))
        casts.push_back(cast);
    // Layout order is not dominance order, so an inner cast erased below can
    // still be ahead in `casts`.
    SmallPtrSet<AddrSpaceCastInst *, 16> erased;
    for (AddrSpaceCastInst *cast : casts) {
      if (erased.contains(cast))
        continue;
      Value *source = cast->getPointerOperand();
      Value *replacement = nullptr;
      if (source->getType() == cast->getType())
        replacement = source;
      else if (auto *inner = dyn_cast<AddrSpaceCastInst>(source);
               inner &&
               inner->getPointerOperand()->getType() == cast->getType())
        replacement = inner->getPointerOperand();
      if (!replacement)
        continue;
      cast->replaceAllUsesWith(replacement);
      erased.insert(cast);
      cast->eraseFromParent();
      // The inner cast of a folded round trip is often the alloca's Generic
      // cast from rule 1; once unused it is only noise.
      if (auto *inner = dyn_cast<AddrSpaceCastInst>(source);
          inner && inner != replacement && inner->use_empty()) {
        erased.insert(inner);
        inner->eraseFromParent();
      }
    }
  }

  void eraseOld() {
    for (auto &[oldFn, newFn] : functionPairs)
      oldFn->dropAllReferences();
    for (auto &[oldGlobal, newGlobal] : globalPairs)
      oldGlobal->dropAllReferences();
    for (auto &[oldFn, newFn] : functionPairs)
      eraseUnused(*oldFn);
    for (auto &[oldGlobal, newGlobal] : globalPairs)
      eraseUnused(*oldGlobal);
    for (Function *fn : oldIntrinsics)
      eraseUnused(*fn);
    for (Function *fn : deadDeclarations)
      eraseUnused(*fn);
    // Rule 1 leaves the Generic-typed lifetime declarations unused.
    for (Function &fn : make_early_inc_range(module))
      if (fn.isIntrinsic() && fn.use_empty())
        fn.eraseFromParent();
  }

  // Every use of a replaced value was in replaced code, so a remaining use
  // means the rewrite missed one; failing beats silently keeping stale IR.
  static void eraseUnused(GlobalValue &value) {
    // Uniqued constants that named the value outlive the dropped code.
    value.removeDeadConstantUsers();
    if (!value.use_empty())
      report_fatal_error("spirv-addrspace: internal error: @" +
                             value.getName() +
                             " is still used after the "
                             "rewrite",
                         /*gen_crash_diag=*/false);
    value.eraseFromParent();
  }

  Module &module;
  LLVMContext &ctx;
  AddressSpaceTypeMapper types;
  ValueToValueMapTy vmap;
  std::vector<std::pair<GlobalVariable *, GlobalVariable *>> globalPairs;
  std::vector<GlobalVariable *> keptGlobals;
  std::vector<std::pair<Function *, Function *>> functionPairs;
  std::vector<Function *> oldIntrinsics;
  std::vector<Function *> deadDeclarations;
};

//===----------------------------------------------------------------------===//
// Rule 7: the final check
//===----------------------------------------------------------------------===//

/// Whether an address-space-0 value is one the rules produce: an alloca, a
/// Generic-to-Function cast, a value read or derived from a Mojo LOCAL pointer
/// (load, GEP, phi, select, freeze, call result, non-kernel parameter). The
/// total type map produces no other space-0 values, so anything else means a
/// generic pointer escaped the map.
bool isAllowedFunctionStorageValue(const Value &value) {
  if (auto *arg = dyn_cast<Argument>(&value))
    return !isKernel(*arg->getParent());
  if (auto *cast = dyn_cast<AddrSpaceCastInst>(&value))
    return cast->getSrcAddressSpace() == kGeneric;
  return isa<AllocaInst, LoadInst, GetElementPtrInst, PHINode, SelectInst,
             FreezeInst, CallBase, ConstantPointerNull, UndefValue>(value);
}

void finalCheck(Module &module, Diagnostics &diags) {
  std::string verifierOutput;
  raw_string_ostream verifierStream(verifierOutput);
  if (verifyModule(module, &verifierStream))
    diags.report("<module>", nullptr,
                 "the rewritten module fails the LLVM verifier: " +
                     StringRef(verifierOutput).trim());

  auto checkSpace = [&](StringRef where, const Value *value, Type *type) {
    if (auto *ptr = dyn_cast<PointerType>(type->getScalarType());
        ptr && ptr->getAddressSpace() > kGeneric)
      diags.report(where, value,
                   "address space " + Twine(ptr->getAddressSpace()) +
                       " remains after the rewrite");
  };

  for (GlobalVariable &global : module.globals()) {
    if (global.getAddressSpace() == kFunction && !isLLVMGlobal(global))
      diags.report("<module>", &global,
                   "global remains in address space 0 (Function storage), "
                   "which the backend would copy into every function");
    checkSpace("<module>", &global, global.getType());
  }
  for (Function &fn : module) {
    if (fn.isDeclaration())
      continue;
    for (Argument &arg : fn.args()) {
      checkSpace(fn.getName(), &arg, arg.getType());
      if (!isKernel(fn))
        continue;
      // Through aggregates and vectors too; rule 3 retypes every pointer the
      // host passes.
      bool reported = false;
      forEachPointer(arg.getType(), [&](PointerType *ptr) {
        if (reported || ptr->getAddressSpace() == kCrossWorkgroup)
          return;
        diags.report(fn, &arg,
                     "kernel pointer parameter is not CrossWorkgroup");
        reported = true;
      });
    }
    for (Instruction &inst : instructions(fn)) {
      checkSpace(fn.getName(), &inst, inst.getType());
      if (auto *ptr = dyn_cast<PointerType>(inst.getType());
          ptr && ptr->getAddressSpace() == kFunction &&
          !isAllowedFunctionStorageValue(inst))
        diags.report(fn, &inst,
                     "Function-storage pointer that is not an alloca or "
                     "derived from a LOCAL pointer");
    }
  }
}

} // namespace

PreservedAnalyses M::KGEN::SPIRVAddressSpacePass::run(Module &module,
                                                      ModuleAnalysisManager &) {
  Diagnostics diags;
  PreChecker(module, diags).run();
  if (!diags.empty())
    diags.fail();

  Rewriter(module).run();

  finalCheck(module, diags);
  if (!diags.empty())
    diags.fail();
  return PreservedAnalyses::none();
}
