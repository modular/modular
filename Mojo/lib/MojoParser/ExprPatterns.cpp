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
// This file implements match-pattern lowering: a command-list / access-path IR
// (`buildCheckList`) and emission via `PatternEmitState`.
//
//===----------------------------------------------------------------------===//

#include "ExprPatterns.h"

#include "ExprNodes.h"
#include "IREmitter.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/CallOperands.h"
#include "Mojo/MojoParser/DeclResolver.h"
#include "Mojo/POPDialect/POPAttrs.h"
#include "Mojo/Support/TriBool.h"
#include "MojoUtils.h"
#include "OverloadSet.h"
#include "ParserEvaluationContext.h"

#include "mlir/Dialect/Index/IR/IndexAttrs.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace M;
using namespace M::KGEN;
using namespace M::KGEN::LIT;

//===----------------------------------------------------------------------===//
// PatternMatchBuilder
//===----------------------------------------------------------------------===//

PatternMatchBuilder::PatternMatchBuilder(ASTDecl &declScope,
                                         ExprContext paramContext)
    : allocator(declScope.getShared().stmtAllocator), declScope(declScope),
      paramContext(paramContext), shared(declScope.getShared()) {}

IREmitter PatternMatchBuilder::getParamEmitter() {
  return IREmitter(declScope, paramContext);
}

MojoInflightDiag PatternMatchBuilder::emitError(SMLoc loc,
                                                const Twine &message) {
  return shared.emitError(loc, message);
}

MojoInflightDiag PatternMatchBuilder::emitWarning(SMLoc loc,
                                                  const Twine &message) {
  return shared.emitWarning(loc, message);
}

//===----------------------------------------------------------------------===//
// Pattern command-list dumping
//===----------------------------------------------------------------------===//

static StringRef stringifyPatternDeclKind(PatternDeclKind kind) {
  switch (kind) {
  case PatternDeclKind::kNone:
    return "none";
  case PatternDeclKind::kVar:
    return "var";
  case PatternDeclKind::kRef:
    return "ref";
  case PatternDeclKind::kBind:
    return "bind";
  }
  llvm_unreachable("unknown PatternDeclKind");
}

void PatternPath::print(raw_ostream &os) const {
  SmallVector<const PatternPath *, 4> chain;
  for (const PatternPath *p = this; p; p = p->parent)
    chain.push_back(p);

  for (const PatternPath *p : llvm::reverse(chain)) {
    switch (p->kind) {
    case Root:
      os << "$";
      break;
    case TupleElement:
      os << "[" << p->index << "]";
      break;
    case StructField:
      os << "." << p->fieldName.getValue();
      break;
    case EnumPayload:
      os << "#payload(" << p->index << ")";
      break;
    case ListElement:
      os << "[" << p->index << "]";
      break;
    case ListElementFromEnd:
      os << "[-" << p->index << "]";
      break;
    case ListSlice:
      os << "[" << p->index << ":-" << p->endOffset << "]";
      break;
    }
  }
  os << " : " << type;
}

void PatternPath::dump() const {
  print(llvm::errs());
  llvm::errs() << "\n";
}

bool PatternCommand::hasVarBinding() const {
  if (kind == Bind)
    return bindData.declKind == PatternDeclKind::kVar;
  if (kind != Or)
    return false;
  return llvm::any_of(orAlternatives, [](PatternCommandList alternative) {
    return llvm::any_of(alternative, [](const PatternCommand *command) {
      return command->hasVarBinding();
    });
  });
}

void PatternCommand::print(raw_ostream &os, unsigned indent) const {
  os.indent(indent);
  switch (kind) {
  case Equal:
    os << "equal ";
    if (path)
      path->print(os);
    else
      os << "<null-path>";
    break;
  case EnumTag:
    os << "enum_tag ";
    if (path)
      path->print(os);
    else
      os << "<null-path>";
    os << " case=" << enumCaseIndex;
    break;
  case ListLength:
    os << "list_length ";
    if (path)
      path->print(os);
    else
      os << "<null-path>";
    os << " minimum=" << listLengthData.minimumLength
       << " exact=" << listLengthData.exactLength;
    break;
  case Bind:
    os << "bind " << stringifyPatternDeclKind(bindData.declKind) << " "
       << bindData.bindName << " at ";
    if (path)
      path->print(os);
    else
      os << "<null-path>";
    break;
  case Or:
    os << "or ";
    if (path)
      path->print(os);
    else
      os << "<null-path>";
    os << " {\n";
    for (auto [altIdx, alt] : llvm::enumerate(orAlternatives)) {
      os.indent(indent + 2) << "alt #" << altIdx << ":\n";
      unsigned altIndent = indent + 4;
      if (alt.empty()) {
        os.indent(altIndent) << "<empty>\n";
        continue;
      }
      for (const PatternCommand *cmd : alt) {
        if (cmd)
          cmd->print(os, altIndent);
        else
          os.indent(altIndent) << "<null-command>\n";
      }
    }
    os.indent(indent) << "}";
    break;
  }
  os << "\n";
}

void PatternCommand::dump() const { print(llvm::errs()); }

//===----------------------------------------------------------------------===//
// Per-ExprNode Support for Matching.
//===----------------------------------------------------------------------===//

// Return true if this is a negated numeric literal, such as `-1.0`. We don't
// want patterns to support arbitrary expressions, just "literals", so we don't
// accept parenthesis, or unary plus.
static bool isNegatedNumericLiteral(const ExprNode *expr) {
  return expr->kind == ExprNode::kNeg && isa<IntLiteralNode, FloatLiteralNode>(
                                             cast<UnaryOpNode>(expr)->subExpr);
}

LogicalResult
ExprNode::buildCheckList(PatternMatchBuilder &builder, CValue subject,
                         const PatternPath *path,
                         SmallVectorImpl<const PatternCommand *> &out) const {
  auto diag =
      builder.emitError(getLoc(), "expression is not a valid match pattern; "
                                  "use '==' to compare against its value");
  diag << getRange();
  if (isa<BinOpNode, IfElseOpNode, LambdaNode>(this)) {
    diag << FixIt::insertBeforeToken(getRangeStart(), "== (")
         << FixIt::insertAfterToken(getRangeEnd(), ")", builder.shared.diags);
  } else {
    diag << FixIt::insertBeforeToken(getRangeStart(), "== ");
  }
  return failure();
}

StringRef ExprNode::getLiteralSpelling() const { return {}; }

StringRef IntLiteralNode::getLiteralSpelling() const { return spelling; }

StringRef FloatLiteralNode::getLiteralSpelling() const { return spelling; }

StringRef UnaryOpNode::getLiteralSpelling() const {
  if (isNegatedNumericLiteral(this)) {
    const char *startPos = opLoc.getPointer();
    const char *lastPos = subExpr->getLiteralSpelling().end();
    return StringRef(startPos, lastPos - startPos);
  }
  return {};
}

StringRef BoolLiteralNode::getLiteralSpelling() const {
  return value ? "True" : "False";
}

StringRef StringLiteralNode::getLiteralSpelling() const {
  // Only a single source token has a stable spelling StringRef; concatenated
  // literals fall back to pointer equality at the grouping site.
  return spellings.size() == 1 ? spellings.front() : StringRef();
}

LogicalResult SimpleLiteralNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  // `_` is irrefutable: no check, no binding.
  if (kind == kDiscardLiteral)
    return success();
  return ExprNode::buildCheckList(builder, subject, path, out);
}

LogicalResult BoolLiteralNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  out.push_back(builder.createEqual(path, this));
  return success();
}

LogicalResult IntLiteralNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  out.push_back(builder.createEqual(path, this));
  return success();
}

LogicalResult FloatLiteralNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  out.push_back(builder.createEqual(path, this));
  return success();
}

LogicalResult StringLiteralNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  out.push_back(builder.createEqual(path, this));
  return success();
}

LogicalResult SetInitLiteralNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  if (values.empty())
    return ExprNode::buildCheckList(builder, subject, path, out);

  ASTType subjectType = path->type;
  auto structType =
      dyn_cast<StructType>(SugarAttr::strip(subjectType.mlirType));
  auto *structDecl =
      dyn_cast_or_null<StructASTDecl>(subjectType.getDecl(builder.shared));
  if (!structType || !structDecl) {
    builder.emitError(
        getLoc(), "initializer-list patterns require a struct subject, got ")
        << subjectType << getRange();
    return failure();
  }

  SmallVector<StructFieldOp, 8> fields;
  llvm::append_range(fields, structDecl->getOp().getFieldDecls());

  bool hasPositionalElement =
      llvm::any_of(values, [](const auto &element) { return !element.first; });
  if (hasPositionalElement) {
    auto diag = builder.emitError(
        getLoc(), "initializer-list patterns require field names");
    diag << getRange();
    for (auto [index, element] : llvm::enumerate(values)) {
      if (!element.first && index < fields.size())
        diag << FixIt::insertBeforeToken(
            element.second->getRangeStart(),
            fields[index].getNameAttr().getValue() + "=");
    }
    return failure();
  }

  llvm::SmallPtrSet<Attribute, 8> seenFields;
  for (auto [keyExpr, valueExpr] : values) {
    auto *fieldNameExpr = dyn_cast<DeclRefNode>(keyExpr);
    if (!fieldNameExpr) {
      builder.emitError(keyExpr->getLoc(),
                        "expected a field name in initializer-list pattern")
          << keyExpr->getRange();
      return failure();
    }

    StringAttr fieldName =
        StringAttr::get(builder.shared.getContext(), fieldNameExpr->spelling);
    LookupResult lookup = builder.shared.lookupAndResolveDecl(
        fieldName.getValue(), keyExpr->getLoc(), *structDecl,
        /*searchParentScopes=*/false);
    if (lookup.isErroneous())
      return failure();
    if (!lookup.isSuccess() || lookup.getIfSuccess().size() != 1) {
      builder.emitError(keyExpr->getLoc(), "'")
          << fieldName.getValue() << "' is not a field of " << subjectType
          << keyExpr->getRange();
      return failure();
    }

    auto *fieldDecl =
        dyn_cast<StructFieldASTDecl>(lookup.getIfSuccess().front());
    if (!fieldDecl) {
      builder.emitError(keyExpr->getLoc(), "'")
          << fieldName.getValue() << "' is not a stored field of "
          << subjectType << keyExpr->getRange();
      return failure();
    }
    if (!seenFields.insert(fieldName).second) {
      builder.emitError(keyExpr->getLoc(), "duplicate field '")
          << fieldName.getValue() << "' in initializer-list pattern"
          << keyExpr->getRange();
      return failure();
    }

    StructFieldOp fieldOp = fieldDecl->getOp();
    ASTType fieldType = fieldOp.getReboundType(
        structType, &builder.shared.getEvaluationContext());
    const PatternPath *fieldPath =
        builder.getStructField(path, fieldName, fieldType);
    if (failed(valueExpr->buildCheckList(builder, CValue(), fieldPath, out)))
      return failure();
  }
  return success();
}

LogicalResult DeclRefNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  PatternDeclKind patternKind = builder.getPatternKind();
  if (patternKind == PatternDeclKind::kNone) {
    builder.emitError(getLoc(), "bare identifier '")
        << spelling << "' is not a valid match pattern; use 'var " << spelling
        << "' or 'ref " << spelling << "' to bind a name";
    return failure();
  }
  out.push_back(builder.createBind(path, this, spelling, patternKind));
  return success();
}

LogicalResult
ParenNode::buildCheckList(PatternMatchBuilder &builder, CValue subject,
                          const PatternPath *path,
                          SmallVectorImpl<const PatternCommand *> &out) const {
  return subExpr->buildCheckList(builder, subject, path, out);
}

// If this is the root of (1|2)|(3|4), dig out all the alternatives to
// generate a single structure (reducing IR bloat).
static void
addOrPatternAlternatives(SmallVectorImpl<const ExprNode *> &alternatives,
                         const ExprNode *node) {
  if (auto *orNode = dyn_cast<BinOpNode>(node);
      orNode && orNode->kind == ExprNode::kOr) {
    addOrPatternAlternatives(alternatives, orNode->lhs);
    addOrPatternAlternatives(alternatives, orNode->rhs);
  } else if (auto *parenNode = dyn_cast<ParenNode>(node)) {
    addOrPatternAlternatives(alternatives, parenNode->subExpr);
  } else {
    alternatives.push_back(node);
  }
}

LogicalResult
BinOpNode::buildCheckList(PatternMatchBuilder &builder, CValue subject,
                          const PatternPath *path,
                          SmallVectorImpl<const PatternCommand *> &out) const {
  if (kind == kOr)
    return buildOrCheckList(builder, subject, path, out);
  if (kind == kAsPat)
    return buildAsCheckList(builder, subject, path, out);
  return ExprNode::buildCheckList(builder, subject, path, out);
}

LogicalResult BinOpNode::buildOrCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  SmallVector<const ExprNode *, 2> alternatives;
  addOrPatternAlternatives(alternatives, this);

  // Each alternative is its own command list (including Bind steps). Binding
  // agreement across arms is verified when the or is emitted, not here.
  SmallVector<PatternCommandList, 2> altLists;
  altLists.reserve(alternatives.size());
  for (const ExprNode *alternative : alternatives) {
    SmallVector<const PatternCommand *, 8> altCmds;
    if (failed(alternative->buildCheckList(builder, subject, path, altCmds)))
      return failure();
    altLists.push_back(builder.internCommandList(altCmds));
  }

  out.push_back(builder.createOr(path, this, altLists));
  return success();
}

LogicalResult BinOpNode::buildAsCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  auto *name = dyn_cast<DeclRefNode>(rhs);
  if (!name) {
    builder.emitError(rhs->getLoc(), "expected a name after 'as'");
    return failure();
  }

  PatternDeclKind bindKind = PatternDeclKind::kRef;
  if (subject)
    bindKind =
        subject.isMValue() ? PatternDeclKind::kRef : PatternDeclKind::kBind;
  {
    llvm::SaveAndRestore restoreKind(builder.patternKindRef());
    builder.setPatternKind(bindKind);
    if (failed(name->buildCheckList(builder, subject, path, out)))
      return failure();
  }
  return lhs->buildCheckList(builder, subject, path, out);
}

LogicalResult UnaryOpNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  // ==expr compares against the value of "expr" with == operator.
  if (kind == kPrefixEQ) {
    const ExprNode *value = subExpr->getWithoutParens();
    if (isa<BoolLiteralNode, IntLiteralNode, FloatLiteralNode,
            StringLiteralNode>(value) ||
        isNegatedNumericLiteral(value)) {
      builder.emitWarning(getLoc())
          << "'==' is redundant when matching a literal; remove it"
          << FixIt::remove(getLoc());
    }
    out.push_back(builder.createEqual(path, this->subExpr));
    return success();
  }

  if (isNegatedNumericLiteral(this)) {
    out.push_back(builder.createEqual(path, this));
    return success();
  }

  if (kind != kVarPat && kind != kRefPat)
    return ExprNode::buildCheckList(builder, subject, path, out);

  if (builder.getPatternKind() != PatternDeclKind::kNone &&
      builder.getPatternKind() != PatternDeclKind::kBind) {
    builder.emitWarning(getLoc()) << "nested 'var' or 'ref' patterns are "
                                     "redundant, remove the outer pattern";
  }

  llvm::SaveAndRestore restoreKind(builder.patternKindRef());
  builder.setPatternKind(kind == kVarPat ? PatternDeclKind::kVar
                                         : PatternDeclKind::kRef);
  return subExpr->buildCheckList(builder, subject, path, out);
}

LogicalResult
TupleNode::buildCheckList(PatternMatchBuilder &builder, CValue subject,
                          const PatternPath *path,
                          SmallVectorImpl<const PatternCommand *> &out) const {
  ASTType subjectType = path->type;
  ASTDecl *tupleDecl =
      builder.shared.lookupBuiltinType("Tuple", builder.declScope, getLoc())
          .getDecl(builder.shared);

  if (!tupleDecl || tupleDecl != subjectType.getDecl(builder.shared)) {
    builder.emitError(getLoc(), "expected a tuple type to match against, got ")
        << subjectType << getRange();
    return failure();
  }

  assert(subjectType.getParamBindings().size() == 2 &&
         "Tuple has two parameters");
  // Look through an upcast of the element pack. `Tuple[*Ts]` has no element
  // list here: `*Ts` is a parameter pack whose size is known only when the
  // code is instantiated.
  auto vaAttr = sugarDynCast<ParamListAttr>(
      UpcastAttr::strip(subjectType.getParamBindings()[0]));
  if (!vaAttr) {
    builder.emitError(getLoc(), "cannot match value of parametric tuple type ")
        << subjectType << " against a pattern with " << exprs.size()
        << " element" << plural(exprs.size()) << getRange();
    return failure();
  }
  if (vaAttr.getValues().size() != exprs.size()) {
    builder.emitError(getLoc(), "cannot match value of ")
        << subjectType << " of " << vaAttr.getValues().size() << " element"
        << plural(vaAttr.getValues().size()) << " against a pattern with "
        << exprs.size() << " element" << plural(exprs.size()) << getRange();
    return failure();
  }

  if (exprs.empty())
    return success();

  for (unsigned i = 0, e = exprs.size(); i != e; ++i) {
    ASTType eltType = ASTType(vaAttr.getValues()[i]);
    const PatternPath *eltPath = builder.getTupleElement(path, i, eltType);
    // Nested subjects are not projected yet; subpatterns use path types.
    if (failed(exprs[i]->buildCheckList(builder, CValue(), eltPath, out)))
      return failure();
  }
  return success();
}

/// Emits the subobject a list path of `kind` reads from `base`:
///
/// - `ListElement`:        `base[index]`.
/// - `ListElementFromEnd`: `base[base.__len__() - index]`.
/// - `ListSlice`:          `base[index:]` when `endOffset` is 0, otherwise
///                         `base[index:base.__len__() - endOffset]`.
///
/// The subscript is built syntactically so normal subscript resolution
/// determines the element type and access convention, and the collection
/// controls its slice result type. Returns null on failure.
static CValue emitListProjection(IREmitter &emitter, PatternPath::Kind kind,
                                 CValue base, size_t index, size_t endOffset,
                                 const ExprNode *expr) {
  assert((kind == PatternPath::ListElement ||
          kind == PatternPath::ListElementFromEnd ||
          kind == PatternPath::ListSlice) &&
         "expected a list path");

  SMLoc loc = expr->getLoc();
  BumpAllocator &allocator = emitter.shared.stmtAllocator;
  auto *baseNode = allocator.create<SyntheticNode>(loc, base);

  ExprNode *start = nullptr;
  if (kind != PatternPath::ListElementFromEnd) {
    CValue startValue = emitter.emitInt(index, loc, EC_CallParamValue);
    if (!startValue)
      return {};
    start = allocator.create<SyntheticNode>(loc, startValue);
  }

  // An element after a * pattern, and a slice with a suffix after it, end at
  // `base.__len__() - offset`.
  size_t offset = kind == PatternPath::ListElementFromEnd ? index
                  : kind == PatternPath::ListSlice        ? endOffset
                                                          : 0;
  ExprNode *end = nullptr;
  if (offset != 0) {
    CValue offsetValue = emitter.emitInt(offset, loc, EC_CallParamValue);
    if (!offsetValue)
      return {};
    auto *lenAttr =
        allocator.create<AttributeRefNode>(baseNode, loc, "__len__");
    auto *lenCall = allocator.create<CallNode>(
        lenAttr, loc, /*operands=*/ArrayRef<Operand>(), loc);
    end = allocator.create<BinOpNode>(
        ExprNode::kSub, lenCall, loc,
        allocator.create<SyntheticNode>(loc, offsetValue));
  }

  ExprNode *indexExpr;
  if (kind == PatternPath::ListElement) {
    indexExpr = start;
  } else if (kind == PatternPath::ListElementFromEnd) {
    indexExpr = end;
  } else {
    indexExpr =
        allocator.create<SliceLiteralNode>(start, loc, end, loc, nullptr);
  }
  auto *operand =
      allocator.create<Operand>(indexExpr, loc, ArgUnpackStyle::kPositional);
  auto *subscript = allocator.create<SubscriptNode>(
      baseNode, loc, ArrayRef<Operand>(*operand), loc);
  return emitter.emitExprCValue(subscript, EC_MatchSubject);
}

LogicalResult ListLiteralNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  ASTType subjectType = path->type;
  auto sizedConformance =
      subjectType
          .conformsToBuiltinTrait("Sized", getLoc(), builder.shared,
                                  builder.declScope.getScopeAssumptions())
          .first;
  if (!sizedConformance.isTrue()) {
    auto diag = builder.emitError(getLoc());
    if (sizedConformance.isUnknown())
      diag << "cannot prove that value of type " << subjectType
           << " conforms to 'Sized'";
    else
      diag << "value of type " << subjectType << " does not conform to 'Sized'";
    diag << getRange();
    return failure();
  }

  size_t minimumLength = exprs.size() - starIndex.has_value();
  out.push_back(builder.createListLength(path, this, minimumLength,
                                         /*exactLength=*/!starIndex));

  IREmitter emitter = builder.getParamEmitter();
  for (auto [index, element] : llvm::enumerate(exprs)) {
    // `_` and `*_` neither test nor bind the element, skip the evaluation.
    if (element->getWithoutParens()->kind == ExprNode::kDiscardLiteral)
      continue;

    PatternPath::Kind kind = PatternPath::ListElement;
    size_t endOffset = 0;
    if (starIndex && index == *starIndex) {
      kind = PatternPath::ListSlice;
      endOffset = exprs.size() - index - 1;
    } else if (starIndex && index > *starIndex) {
      kind = PatternPath::ListElementFromEnd;
      index = exprs.size() - index;
    }

    LogicalResult eltRet = failure();
    // If the subject is null, just use a fake one for speculatively inspecting
    // the type of `subject[index]` below, the value does not really matter, we
    // just want the type of each expression.
    if (!subject)
      subject = UnknownAttr::get(subjectType);
    // Speculatively evaluating the expression to get the element type,
    // such that recursive pattern is supported.
    SyntheticNode subjectExpr(getLoc(), subject);
    emitter.emitExpressionWithoutEvaluatingIt(
        &subjectExpr, EC_TypeOf,
        [&](CValue base, IREmitter &tmpEmitter, Block &) {
          CValue result = emitListProjection(tmpEmitter, kind, base, index,
                                             endOffset, this);
          if (!result)
            return;
          ASTType eltType = result.getRValueType();
          const PatternPath *elementPath;
          if (kind == PatternPath::ListSlice)
            elementPath = builder.getListSlice(path, index, endOffset, eltType);
          else if (kind == PatternPath::ListElementFromEnd)
            elementPath = builder.getListElementFromEnd(path, index, eltType);
          else
            elementPath = builder.getListElement(path, index, eltType);

          // Recurse in to the sub pattern, with the subject being updated to
          // `base[index]`.
          eltRet = element->buildCheckList(builder, result, elementPath, out);
        });
    if (failed(eltRet))
      return failure();
  }
  return success();
}

/// True when `type` conforms to `EnumLike`.
static bool isEnumLikeType(SharedState &shared, ASTType type, SMLoc loc,
                           TypedAttr assumptions) {
  TraitASTDecl *traitDecl = shared.lookupEnumLikeTrait(loc);
  if (!traitDecl)
    return false;
  return type
      .doesConformTo(
          TraitType::get(getFullyResolvedSymbolRef(traitDecl->getOp())), shared,
          assumptions)
      .isTrue();
}

LogicalResult
CallNode::buildCheckList(PatternMatchBuilder &builder, CValue subject,
                         const PatternPath *path,
                         SmallVectorImpl<const PatternCommand *> &out) const {
  ASTType subjectType = path->type;

  if (isEnumLikeType(builder.shared, subjectType, getLoc(),
                     builder.shared.noAssumptions))
    return buildEnumCheckList(builder, subject, path, out);

  IREmitter emitter = builder.getParamEmitter();
  ASTType patternType = emitter.emitExprType(callee, TypeStrictness::kConcrete);
  if (!patternType)
    return failure();

  if (!patternType.isEqualCanon(subjectType)) {
    builder.emitError(getLoc(), "cannot match value of type ")
        << subjectType << " against pattern type " << patternType << getRange();
    return failure();
  }

  auto structType =
      dyn_cast<StructType>(SugarAttr::strip(subjectType.mlirType));
  if (!structType) {
    builder.emitError(getLoc(), "expected a struct type to match against, got ")
        << subjectType << getRange();
    return failure();
  }

  ASTDecl *typeDecl = subjectType.getDecl(builder.shared);
  if (!typeDecl) {
    builder.emitError(getLoc(), "cannot match fields of ")
        << subjectType << getRange();
    return failure();
  }

  // Empty struct patterns like "case Pair()" are pointless and likely a bug.
  // Warn the developer so they know that this isn't a comparison to a value.
  if (operands.empty()) {
    builder.emitWarning(getLoc()) << "struct pattern without subpatterns does "
                                     "not test anything; replace it with '_'"
                                  << getRange() << FixIt(getRange(), "_");
  }

  struct FieldPattern {
    const Operand *operand;
    StructFieldOp fieldOp;
  };
  SmallVector<FieldPattern, 8> fieldPatterns;
  llvm::SmallPtrSet<Attribute, 8> seenFields;

  for (const Operand &operand : operands) {
    if (!operand.isKeyword()) {
      builder.emitError(
          operand.getLoc(),
          "struct patterns do not support positional or unpacked arguments")
          << operand.expr->getRange();
      return failure();
    }

    StringAttr fieldName = operand.name;
    LookupResult lookup = builder.shared.lookupAndResolveDecl(
        fieldName.getValue(), operand.getLoc(), *typeDecl,
        /*searchParentScopes=*/false);
    if (lookup.isErroneous())
      return failure();
    if (!lookup.isSuccess() || lookup.getIfSuccess().size() != 1) {
      builder.emitError(operand.getLoc(), "'")
          << fieldName.getValue() << "' is not a field of " << subjectType
          << operand.expr->getRange();
      return failure();
    }
    auto *fieldDecl =
        dyn_cast<StructFieldASTDecl>(lookup.getIfSuccess().front());
    if (!fieldDecl) {
      builder.emitError(operand.getLoc(), "'")
          << fieldName.getValue() << "' is not a stored field of "
          << subjectType << operand.expr->getRange();
      return failure();
    }
    StructFieldOp fieldOp = fieldDecl->getOp();

    if (!seenFields.insert(fieldName).second) {
      builder.emitError(operand.getLoc(), "duplicate field '")
          << fieldName.getValue() << "' in struct pattern"
          << operand.expr->getRange();
      return failure();
    }
    fieldPatterns.push_back({&operand, fieldOp});
  }

  for (const FieldPattern &fp : fieldPatterns) {
    StructFieldOp fieldOp = fp.fieldOp;
    ASTType fieldType = fieldOp.getReboundType(
        structType, &builder.shared.getEvaluationContext());
    const PatternPath *fieldPath =
        builder.getStructField(path, fp.operand->name, fieldType);
    if (failed(fp.operand->expr->buildCheckList(builder, CValue(), fieldPath,
                                                out)))
      return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// EnumLike Matching.
//===----------------------------------------------------------------------===//

/// Read `SubjectType._enum_case_names` as a concrete ParamListAttr value list.
/// Returns failure when the emission fails (an error was already reported),
/// success with nullopt when the names are not a concrete list (a parametric
/// enum).
static FailureOr<std::optional<ArrayRef<TypedAttr>>>
getEnumCaseNames(IREmitter &emitter, ASTType subjectType, SMLoc loc) {
  SyntheticNode typeNode(loc, PValue(subjectType));
  AttributeRefNode namesRef(&typeNode, loc, "_enum_case_names");
  TypedAttr namesAttr = emitter.emitExprPValue(&namesRef, EC_AttributeRefBase);
  if (!namesAttr)
    return failure();
  if (auto namesList = dyn_cast<ParamListAttr>(getCanonicalAttr(namesAttr)))
    return std::optional<ArrayRef<TypedAttr>>(namesList.getValues());
  return std::optional<ArrayRef<TypedAttr>>();
}

LogicalResult LIT::checkEnumCaseNamesReadable(PatternMatchBuilder &builder,
                                              const PatternPath *rootPath,
                                              SMLoc loc) {
  ASTType subjectType = rootPath->type;
  if (!isEnumLikeType(builder.shared, subjectType, loc,
                      builder.declScope.getScopeAssumptions()))
    return success();
  IREmitter emitter = builder.getParamEmitter();
  // A failed reading already reported its error.
  return getEnumCaseNames(emitter, subjectType, loc);
}

/// Read `SubjectType._enum_is_exhaustive` when it is statically known.
static TriBool getEnumIsExhaustive(IREmitter &emitter, ASTType subjectType,
                                   SMLoc loc) {
  SyntheticNode typeNode(loc, PValue(subjectType));
  AttributeRefNode exhaustiveRef(&typeNode, loc, "_enum_is_exhaustive");
  PValue exhaustiveValue =
      emitter.emitExprPValue(&exhaustiveRef, EC_AttributeRefBase);
  PValue scalarBool =
      emitter
          .emitScalarBool({CValue(exhaustiveValue), &exhaustiveRef},
                          EC_OperatorOperandValue)
          .getIfPValue();
  if (auto boolAttr = sugarDynCastIfPresent<SIMDAttr>(scalarBool.get()))
    return TriBool::fromBool(boolAttr.getAsBool());
  return TriBool::unknown();
}

/// When processing `Type.Case` patterns, require them to be the subject's
/// nominal type.  Allow unbound types like `Optional` to match `Optional[Int]`.
/// Return failure if we emit an error.
static LogicalResult checkEnumCaseTypeBase(IREmitter &emitter, CValue subject,
                                           const ExprNode *typeBase,
                                           const ExprNode *expr) {
  ASTType baseType =
      emitter.emitExprType(typeBase, TypeStrictness::kIncomplete);
  if (!baseType)
    return failure();
  ASTDecl *baseDecl = baseType.getDecl(emitter.shared);
  if (baseDecl && baseDecl == subject.getRValueType().getDecl(emitter.shared))
    return success();
  emitter.emitError(expr->getLoc(), "cannot match value of type ")
      << subject.getRValueType() << " against enum case of type " << baseType
      << expr->getRange();
  return failure();
}

/// Look up `caseName` in `SubjectType._enum_case_names`. Returns nullopt after
/// emitting an error when the name is not a case or the names are not a
/// concrete list, and nullopt without one when reading the names failed (the
/// failed emission already reported an error). The error for an unknown name
/// suggests a case that differs from it only in letter case.
static std::optional<size_t> lookupEnumCaseIndex(IREmitter &emitter,
                                                 ASTType subjectType,
                                                 const Identifier &caseName,
                                                 const ExprNode *expr) {
  FailureOr<std::optional<ArrayRef<TypedAttr>>> caseNames =
      getEnumCaseNames(emitter, subjectType, expr->getLoc());
  if (failed(caseNames))
    return std::nullopt; // The failed emission already reported an error.
  if (!*caseNames) {
    emitter.emitError(expr->getLoc(), "cannot match on a parametric enum type")
        << expr->getRange();
    return std::nullopt;
  }

  StringRef spelling = caseName.spelling;
  StringAttr caseInsensitiveMatch;
  for (auto [idx, nameAttr] : llvm::enumerate(**caseNames)) {
    auto nameStr = dyn_cast<StringAttr>(nameAttr);
    if (!nameStr)
      continue;
    if (nameStr.getValue() == spelling)
      return idx;
    if (!caseInsensitiveMatch &&
        nameStr.getValue().equals_insensitive(spelling))
      caseInsensitiveMatch = nameStr;
  }
  auto diag = emitter.emitError(expr->getLoc(), "'")
              << spelling << "' is not a case of " << subjectType
              << expr->getRange();
  if (caseInsensitiveMatch)
    diag << "; did you mean '" << caseInsensitiveMatch.getValue() << "'?"
         << FixIt::replaceToken(caseName.getIdentifierLoc(),
                                caseInsensitiveMatch.getValue());
  return std::nullopt;
}

/// Return the payload type of case `caseIndex` of `subjectType`, as
/// `_enum_case_types` lists it. The payload type must be a `Tuple` (`Tuple[]`
/// for a case without a payload). If `_enum_case_types` is missing or lists no
/// type for the case, or the type is not a `Tuple`, an error is emitted and
/// null is returned.
static ASTType getCasePayloadType(IREmitter &emitter, ASTType subjectType,
                                  size_t caseIndex, const ExprNode *expr) {
  SyntheticNode typeNode(expr->getLoc(), PValue(subjectType));
  AttributeRefNode typesRef(&typeNode, expr->getLoc(), "_enum_case_types");
  PValue typesPV = emitter.emitExprPValue(&typesRef, EC_AttributeRefBase);
  if (!typesPV)
    return {};

  auto typesList = dyn_cast<ParamListAttr>(getCanonicalAttr(typesPV.get()));
  if (!typesList || caseIndex >= typesList.getValues().size()) {
    emitter.emitError(expr->getLoc(),
                      "'_enum_case_types' must be a parameter list covering "
                      "every case")
        << expr->getRange();
    return {};
  }

  TypedAttr payloadAttr = typesList.getValues()[caseIndex];
  if (!LIT::isTypeExpr(payloadAttr)) {
    emitter.emitError(expr->getLoc(),
                      "'_enum_case_types' elements must be types")
        << expr->getRange();
    return {};
  }
  ASTType payloadType(payloadAttr);
  ASTType tupleType = emitter.shared.lookupBuiltinType(
      "Tuple", emitter.getDeclScope(), expr->getLoc());
  ArrayRef<TypedAttr> bindings = payloadType.getParamBindings();
  ASTDecl *tupleDecl = tupleType ? tupleType.getDecl(emitter.shared) : nullptr;
  if (tupleDecl && tupleDecl == payloadType.getDecl(emitter.shared) &&
      !bindings.empty() && isa<ParamListType>(bindings.front().getType()))
    return payloadType;
  auto names = getEnumCaseNames(emitter, subjectType, expr->getLoc());
  auto name = succeeded(names) && *names
                  ? dyn_cast<StringAttr>((**names)[caseIndex])
                  : StringAttr();
  emitter.emitError(expr->getLoc(), "payload type for case '")
      << (name ? name.getValue() : StringRef()) << "' must be a 'Tuple', found "
      << payloadType << expr->getRange();
  return {};
}

/// Return the element types of `payloadType`, a `Tuple`, when they are known
/// here, or null for the symbolic element types of a `Tuple[*Ts]`.
static ParamListAttr getKnownEnumPayloadElementTypes(ASTType payloadType) {
  return sugarDynCast<ParamListAttr>(
      UpcastAttr::strip(payloadType.getParamBindings().front()));
}

/// The struct declaration `type` names, or null when `type` is not a struct.
static StructASTDecl *getStructDecl(SharedState &shared, ASTType type) {
  return dyn_cast_if_present<StructASTDecl>(type.getDecl(shared));
}

/// True when `type` declares union cases, whose patterns require parentheses.
static bool isUnionType(SharedState &shared, ASTType type) {
  // TODO(rmorel): Check for a `UnionLike` conformance once that trait exists,
  // so every union-like type takes parentheses.
  auto *structDecl = getStructDecl(shared, type);
  return structDecl && structDecl->getOp().isUnion();
}

/// Spell the subpatterns that match any value of `payloadType`, the payload of
/// a union case: `()`, `(_)`, `(_, _)`, ... Nothing when the payload's element
/// count is a compile-time parameter.
static std::optional<std::string>
spellUnionCaseSubpatterns(ASTType payloadType) {
  // A `Tuple[*Ts]` payload, whose element count is a compile-time parameter,
  // is rejected at the declaration, so a declared case's count is known.
  ParamListAttr elements = getKnownEnumPayloadElementTypes(payloadType);
  if (!elements)
    return std::nullopt;
  std::string spelling = "(";
  for (size_t i = 0, e = elements.getValues().size(); i < e; ++i)
    spelling += i == 0 ? "_" : ", _";
  return spelling + ")";
}

/// Diagnose `.eof`, a union case written in a pattern without its parentheses,
/// with a fix-it that adds them and a `_` per payload element.
static void diagnoseUnionCaseWithoutParens(PatternMatchBuilder &builder,
                                           IREmitter &emitter,
                                           ASTType subjectType,
                                           size_t caseIndex, StringRef caseName,
                                           const ExprNode *expr) {
  ASTType payloadType =
      getCasePayloadType(emitter, subjectType, caseIndex, expr);
  if (!payloadType)
    return;
  std::optional<std::string> subpatterns =
      spellUnionCaseSubpatterns(payloadType);
  if (!subpatterns) {
    builder.emitError(expr->getLoc(), "cannot match the payload of case '")
        << caseName << "': its element count is a compile-time parameter"
        << expr->getRange();
    return;
  }
  auto diag = builder.emitError(expr->getLoc(), "pattern for union case '")
              << caseName << "' must have parentheses; add '" << *subpatterns
              << "'";
  if (*subpatterns != "()")
    diag << " to match any payload";
  diag << expr->getRange()
       << FixIt::insertAfterToken(expr->getRangeEnd(), *subpatterns,
                                  builder.shared.diags);
}

/// Given a value of EnumLike type, extract the discriminant from it.
static CValue emitGetEnumDiscriminant(IREmitter &emitter, CValue subject,
                                      const ExprNode *expr) {
  // Parametric subjects stay as PValues; dynamic ones borrow as BValues.
  AnyValue selfArg = subject;
  if (!subject.getIfPValue()) {
    BValue subjectBVal = emitter.emitBValue({subject, expr}, EC_MatchSubject);
    if (!subjectBVal)
      return {};
    selfArg = subjectBVal;
  }
  return emitter.emitNamedMethodCall("_get_enum_discriminant",
                                     CallOperands(CallSyntax::kMethodCall, expr,
                                                  ExprDest(EC_MatchSubject),
                                                  {{selfArg, expr}}));
}

LogicalResult CallNode::buildEnumCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  IREmitter emitter = builder.getParamEmitter();
  const Identifier *caseIdentifier;
  if (auto *attr = dyn_cast<AttributeRefNode>(callee)) {
    caseIdentifier = attr;
    if (subject &&
        failed(checkEnumCaseTypeBase(emitter, subject, attr->base, this)))
      return failure();
  } else if (auto *inferred = dyn_cast<InferredAttributeRefNode>(callee)) {
    caseIdentifier = inferred;
  } else {
    builder.emitError(getLoc(),
                      "enum case pattern must be written as 'Type.Case(...)' "
                      "or '.Case(...)'")
        << callee->getRange();
    return failure();
  }

  StringRef caseName = caseIdentifier->spelling;
  ASTType subjectType = path->type;
  auto caseIndex =
      lookupEnumCaseIndex(emitter, subjectType, *caseIdentifier, this);
  if (!caseIndex)
    return failure();
  ASTType payloadType =
      getCasePayloadType(emitter, subjectType, *caseIndex, this);
  if (!payloadType)
    return failure();
  ParamListAttr elementTypes = getKnownEnumPayloadElementTypes(payloadType);

  bool isUnion = isUnionType(builder.shared, subjectType);
  if (!isUnion && elementTypes && elementTypes.getValues().empty()) {
    builder.emitError(getLoc(), "enum case '")
        << caseName << "' has no associated value" << getParenRange();
    return failure();
  }

  if (!isUnion && operands.empty()) {
    builder.emitError(getLoc(), "enum case '")
        << caseName << "' requires a payload pattern inside the parentheses"
        << getParenRange();
    return failure();
  }

  for (const Operand &operand : operands) {
    if (operand.unpackStyle == ArgUnpackStyle::kKeyword) {
      builder.emitError(
          operand.getLoc(),
          isUnion ? "union case patterns do not support keyword arguments"
                  : "enum case patterns do not support keyword arguments")
          << operand.expr->getRange();
      return failure();
    }
    if (operand.unpackStyle != ArgUnpackStyle::kPositional) {
      builder.emitError(
          operand.getLoc(),
          isUnion ? "union case patterns do not support unpacked arguments"
                  : "enum case patterns do not support unpacked arguments")
          << operand.expr->getRange();
      return failure();
    }
  }

  // TODO(rmorel): Support payload subpatterns on a `Tuple[*Ts]` payload, whose
  // element count is known only when the code is instantiated.
  if (!elementTypes) {
    // A pattern with no subpatterns has no operand to point at.
    SMLoc loc = operands.empty() ? getLoc() : operands[0].getLoc();
    SourceRange range =
        operands.empty() ? getParenRange() : operands[0].expr->getRange();
    builder.emitError(loc, "cannot match the payload of case '")
        << caseName << "': its element count is a compile-time parameter"
        << range;
    return failure();
  }

  // A case's subpatterns match the elements of its `Tuple` payload, as a
  // constructor's arguments do.
  ArrayRef<TypedAttr> elements = elementTypes.getValues();
  if (operands.size() != elements.size()) {
    builder.emitError(getLoc(), "expected ")
        << elements.size() << " subpattern" << plural(elements.size())
        << " for " << (isUnion ? "union" : "enum") << " case '" << caseName
        << "', found " << operands.size() << getParenRange();
    return failure();
  }
  out.push_back(builder.createEnumTag(path, this, *caseIndex));
  const PatternPath *payloadPath =
      builder.getEnumPayload(path, *caseIndex, payloadType);
  for (auto [index, operand] : llvm::enumerate(operands)) {
    const PatternPath *eltPath =
        builder.getTupleElement(payloadPath, index, ASTType(elements[index]));
    if (failed(operand.expr->buildCheckList(builder, CValue(), eltPath, out)))
      return failure();
  }
  return success();
}

LogicalResult AttributeRefNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  ASTType subjectType = path->type;
  if (isEnumLikeType(builder.shared, subjectType, getLoc(),
                     builder.shared.noAssumptions)) {
    IREmitter emitter = builder.getParamEmitter();
    if (subject && failed(checkEnumCaseTypeBase(emitter, subject, base, this)))
      return failure();
    auto caseIndex = lookupEnumCaseIndex(emitter, subjectType, *this, this);
    if (!caseIndex)
      return failure();
    // The pattern still tests the case, as the fix-it's spelling does.
    if (isUnionType(builder.shared, subjectType))
      diagnoseUnionCaseWithoutParens(builder, emitter, subjectType, *caseIndex,
                                     spelling, this);
    out.push_back(builder.createEnumTag(path, this, *caseIndex));
    return success();
  }
  out.push_back(builder.createEqual(path, this));
  return success();
}

LogicalResult InferredAttributeRefNode::buildCheckList(
    PatternMatchBuilder &builder, CValue subject, const PatternPath *path,
    SmallVectorImpl<const PatternCommand *> &out) const {
  ASTType subjectType = path->type;
  if (isEnumLikeType(builder.shared, subjectType, getLoc(),
                     builder.shared.noAssumptions)) {
    IREmitter emitter = builder.getParamEmitter();
    auto caseIndex = lookupEnumCaseIndex(emitter, subjectType, *this, this);
    if (!caseIndex)
      return failure();
    // The pattern still tests the case, as the fix-it's spelling does.
    if (isUnionType(builder.shared, subjectType))
      diagnoseUnionCaseWithoutParens(builder, emitter, subjectType, *caseIndex,
                                     spelling, this);
    out.push_back(builder.createEnumTag(path, this, *caseIndex));
    return success();
  }
  out.push_back(builder.createEqual(path, this));
  return success();
}

//===----------------------------------------------------------------------===//
// PatternCommandList emission
//===----------------------------------------------------------------------===//

/// Project an element of a memory-backed enum payload, preserving the
/// payload's origin.
static Value emitEnumPayloadElementRef(IREmitter &emitter, CValue payload,
                                       size_t index, ASTType elementType,
                                       const ExprNode *expr) {
  SyntheticNode payloadNode(expr->getLoc(), payload);
  AttributeRefNode storageRef(&payloadNode, expr->getLoc(), "_mlir_value");
  CValue storage = emitter.emitExprCValue(&storageRef, EC_AttributeRefBase);
  if (!storage)
    return {};
  auto indexAttr =
      IntegerAttr::get(IndexType::get(emitter.getContext()), index);
  auto eltRefType = cast<RefType>(payload.getMValueReference().getType())
                        .getWithElement(elementType.mlirType);
  return RefStructGEROp::create(*emitter.builder, expr->getLocation(emitter),
                                eltRefType, indexAttr,
                                storage.getMValueReference());
}

static CValue emitEnumPayloadElement(IREmitter &emitter, CValue payload,
                                     size_t index, ASTType elementType,
                                     const ExprNode *expr) {
  Value eltRef =
      emitEnumPayloadElementRef(emitter, payload, index, elementType, expr);
  if (!eltRef)
    return {};
  if (payload.getIfMLValue())
    return MLValue(eltRef);
  if (payload.getIfMBPValue())
    return MBPValue(eltRef);
  return MBValue(eltRef);
}

/// Project a pattern field from the given base without taking ownership.
/// Use normal attribute emission so tests and moves agree on the field's
/// type, mutability, and origin.
static CValue emitPatternField(IREmitter &emitter, CValue parent,
                               const PatternPath *path, const ExprNode *expr) {
  SyntheticNode baseNode(expr->getLoc(), parent);
  AttributeRefNode fieldRef(&baseNode, expr->getLoc(),
                            path->fieldName.getValue());
  return emitter.emitExprCValue(&fieldRef, EC_AttributeRefBase);
}

CValue PatternEmitState::getPathValue(IREmitter &emitter,
                                      const PatternPath *path,
                                      const ExprNode *expr) {
  assert(path && "null pattern path");
  if (auto it = pathValues.find(path); it != pathValues.end())
    return it->second;

  if (path->kind == PatternPath::Root) {
    assert(path == rootPath && "unexpected root path");
    return pathValues[path] = rootSubject;
  }

  CValue parent = getPathValue(emitter, path->parent, expr);
  if (!parent)
    return {};

  switch (path->kind) {
  case PatternPath::Root:
    llvm_unreachable("handled above");
  case PatternPath::TupleElement: {
    // No call for an element of an enum payload: in a consuming match, the
    // lifetime checker takes a call on the payload as a use of the
    // uninitialized owners that `getConsumedBindingValues` creates later at
    // the elements' addresses.
    // TODO(MOCO-5269): Call `Tuple.__getitem_param__` here once a consumed
    // payload's bindings are projections of the subject, not owners of their
    // own.
    if (path->parent->kind == PatternPath::EnumPayload &&
        (parent.getIfMLValue() || parent.getIfMBValue() ||
         parent.getIfMBPValue()))
      return pathValues[path] = emitEnumPayloadElement(
                 emitter, parent, path->index, path->type, expr);
    // Emit `parent[idx]` as a subscript expression.
    CValue intIndex =
        emitter.emitInt(path->index, expr->getLoc(), EC_CallParamValue);
    if (!intIndex)
      return {};
    SyntheticNode baseNode(expr->getLoc(), parent);
    SyntheticNode indexNode(expr->getLoc(), intIndex);
    Operand indexOperand(&indexNode, expr->getLoc(),
                         ArgUnpackStyle::kPositional);
    SubscriptNode subscript(&baseNode, expr->getLoc(), indexOperand,
                            expr->getLoc());
    CValue elt = emitter.emitExprCValue(&subscript, EC_TupleElement);
    return pathValues[path] = elt;
  }
  case PatternPath::StructField: {
    CValue fieldVal = emitPatternField(emitter, parent, path, expr);
    if (!fieldVal)
      return {};
    return pathValues[path] = fieldVal;
  }
  case PatternPath::EnumPayload: {
    // Project out the payload.
    CValue caseIdxInt =
        emitter.emitInt(path->index, expr->getLoc(), EC_CallParamValue);
    if (!caseIdxInt)
      return {};
    SyntheticNode subjectNode(expr->getLoc(), parent);
    AttributeRefNode payloadMethod(&subjectNode, expr->getLoc(),
                                   "_unsafe_get_enum_payload");
    SyntheticNode indexNode(expr->getLoc(), caseIdxInt);
    Operand indexOperand(&indexNode, expr->getLoc(),
                         ArgUnpackStyle::kPositional);
    SubscriptNode subscript(&payloadMethod, expr->getLoc(), indexOperand,
                            expr->getLoc());
    CallNode payloadCall(&subscript, expr->getLoc(), /*operands=*/{},
                         expr->getLoc());
    CValue payload = emitter.emitExprCValue(&payloadCall, EC_MatchSubject);
    if (!payload)
      return {};

    return pathValues[path] = payload;
  }
  case PatternPath::ListElement:
  case PatternPath::ListElementFromEnd:
  case PatternPath::ListSlice: {
    CValue element = emitListProjection(
        emitter, path->kind, parent, path->index,
        path->kind == PatternPath::ListSlice ? path->endOffset : 0, expr);
    if (!element)
      return {};
    return pathValues[path] = element;
  }
  }
  llvm_unreachable("unknown PatternPath kind");
}

/// Compare `value` against the value or enum tag in `command` and return a
/// scalar bool. Explicit value patterns use normal `==` expression emission;
/// literals and enum tags call `__eq__` directly.
RValue PatternEmitState::emitTestForValue(IREmitter &emitter,
                                          const PatternCommand *command,
                                          CValue value) {
  assert(command->kind == PatternCommand::Equal ||
         command->kind == PatternCommand::EnumTag);
  const ExprNode *expr = command->expr;

  AnyValue rhs;
  if (command->kind == PatternCommand::EnumTag) {
    CValue caseIdxInt = emitter.emitInt(command->enumCaseIndex, expr->getLoc(),
                                        EC_CallParamValue);
    if (!caseIdxInt)
      return {};
    rhs = caseIdxInt;
  } else {
    if (isa<SetInitLiteralNode>(expr))
      rhs = emitter.emitExpr(expr, EC_MatchSubject, value.getRValueType());
    else
      rhs = emitter.emitExpr(expr, EC_MatchSubject);
  }
  if (!rhs)
    return {};

  // Emit the comparison as an == node.
  SyntheticNode subjectNode(expr->getLoc(), value);
  SyntheticNode rhsValueNode(expr->getLoc(), rhs);
  BinOpNode equality(ExprNode::kCmpEQ, &subjectNode, expr->getLoc(),
                     &rhsValueNode);
  CValue result = emitter.emitExprCValue(&equality, EC_BoolCondition);
  return emitter.emitScalarBool({result, expr}, EC_BoolCondition);
}

RValue PatternEmitState::emitListLengthTest(IREmitter &emitter,
                                            const PatternCommand *command) {
  assert(command->kind == PatternCommand::ListLength);
  const ExprNode *expr = command->expr;
  CValue subject = getPathValue(emitter, command->path, expr);
  CValue minimum = emitter.emitInt(command->listLengthData.minimumLength,
                                   expr->getLoc(), EC_CallParamValue);
  CValue exact = emitter.emitBool(
      {SIMDAttr::getScalarBool(emitter.getContext(),
                               command->listLengthData.exactLength),
       expr},
      EC_CallParamValue);
  if (!subject || !minimum || !exact)
    return {};

  ArrayRef<ASTDecl *> functions = emitter.shared.getBuiltinFunction(
      emitter.getDeclScope(), {"std", "builtin", "_stubs"},
      "list_length_matches", expr->getLoc());
  if (functions.empty())
    return {};

  CallOperands operands(CallSyntax::kDirectCall, expr, EC_MatchSubject);
  operands.add({subject, expr});
  operands.add({minimum, expr});
  operands.add({exact, expr});

  ParamBindings bindings(emitter.getDeclScope(), expr);
  OverloadSet call("list_length_matches", functions, std::move(bindings),
                   CallSyntax::kDirectCall);
  CValue result = call.emitCall(std::move(operands), emitter);
  if (!result)
    return {};
  return emitter.emitScalarBool({result, expr}, EC_BoolCondition);
}

LogicalResult
PatternEmitState::getConsumedBindingValues(IREmitter &emitter,
                                           ArrayRef<PatternBoundName> bindings,
                                           SmallVectorImpl<CValue> &values) {
  // Pattern tests must borrow the subject: a failed case can still fall
  // through.  Once an unguarded arm commits, however, its var bindings may
  // transfer ownership out of an rvalue aggregate.
  values.clear();
  for (const PatternBoundName &binding : bindings)
    values.push_back(binding.value);
  if (!rootSubject.getIfMRValue() || bindings.empty())
    return success();

  const ExprNode *expr = bindings.front().expr;
  if (!expr)
    return success();

  // Group a binding under the first projection from the current aggregate.
  auto getDirectChild = [](const PatternPath *parent, const PatternPath *path) {
    while (path && path->parent != parent)
      path = path->parent;
    return path;
  };
  // Splitting can retire storage which a reference binding still needs.
  bool hasBorrow = llvm::any_of(bindings, [](const PatternBoundName &binding) {
    return binding.bindingKind == PatternDeclKind::kRef ||
           binding.bindingKind == PatternDeclKind::kBind;
  });
  Location loc = expr->getLocation(emitter);

  auto canRetireAggregate = [&](StructASTDecl &decl, ASTType type) {
    auto dtors = decl.lookupInCurrentScope("__deinit__");
    // A user-defined deinitializer may need the intact aggregate.
    return !hasBorrow && !dtors.empty() &&
           llvm::all_of(dtors,
                        [](ASTDecl *member) {
                          auto *def = dyn_cast<DefASTDecl>(member);
                          return def && def->getOp().isSynthetic();
                        }) &&
           type.conformsToBuiltinTrait(
                   "Deinitable", expr->getLoc(), emitter.shared,
                   emitter.getDeclScope().getScopeAssumptions())
               .first.isTrue();
  };
  auto canMove = [&](ASTType type) {
    return type.isRegisterPassable(expr->getLoc(), emitter.shared) ||
           type.isMovable(expr->getLoc(), emitter.shared,
                          emitter.getDeclScope());
  };
  auto ownPayloadRef = [&](Value ref) {
    // Keep earlier borrows on the aggregate's origin. The temporary owner
    // exists only to transfer the payload out of its storage.
    Value pointer = RefToPointerOp::create(*emitter.builder, loc, ref);
    auto originName = emitter.getDeclScope().mangleParamName("pattern_child");
    return MRValue(RefFromPointerOp::create(
        *emitter.builder, loc, pointer, originName,
        StringAttr::get(emitter.getContext(), "(pattern child)"),
        /*startsUninit=*/false, /*endsUninit=*/true));
  };

  auto getBoundChildren = [&](const PatternPath *parent) {
    SmallVector<const PatternPath *, 4> paths;
    for (const PatternBoundName &binding : bindings) {
      if (binding.bindingKind != PatternDeclKind::kVar)
        continue;
      const PatternPath *path = getDirectChild(parent, binding.path);
      if (path && !llvm::is_contained(paths, path))
        paths.push_back(path);
    }
    return paths;
  };
  // Produce independent owners before binding any names. A struct produces
  // only the selected fields, in path order; a tuple or union payload produces
  // every element, including wildcards, in storage order. Return false when
  // the bindings must instead borrow from the whole value.
  auto splitAggregate =
      [&](CValue aggregate, const PatternPath *&parent,
          SmallVectorImpl<const PatternPath *> &paths,
          SmallVectorImpl<CValue> &children) -> FailureOr<bool> {
    auto kind = paths.front()->kind;
    if (kind == PatternPath::TupleElement) {
      if (hasBorrow)
        return false;
      MRValue tuple = emitter.emitMRValue({aggregate, expr}, EC_MatchSubject);
      if (!tuple || failed(TupleNode::getConsumedElements(tuple, expr, emitter,
                                                          children)))
        return failure();
    } else if (kind == PatternPath::StructField) {
      auto *decl = getStructDecl(emitter.shared, parent->type);
      if (!decl || decl->getOp().isUnion() ||
          !canRetireAggregate(*decl, parent->type) ||
          !llvm::all_of(paths, [&](const PatternPath *path) {
            return canMove(path->type);
          }))
        return false;
      MRValue storage = emitter.emitMRValue({aggregate, expr}, EC_MatchSubject);
      if (!storage)
        return failure();
      for (const PatternPath *path : paths) {
        CValue field = emitPatternField(emitter, storage, path, expr);
        if (!field)
          return failure();
        RValue owned = emitter.emitIndependentRValue(
            {MRValue(field.getMValueReference()), expr}, EC_MatchSubject);
        if (!owned)
          return failure();
        children.push_back(owned);
      }
      // The synthesized deinitializer only destroys fields. Let lifetime
      // lowering destroy the remaining fields without touching moved ones.
      OwnershipMarkDestroyedOp::create(*emitter.builder, loc, storage);
    } else if (kind == PatternPath::EnumPayload && paths.size() == 1) {
      const PatternPath *payloadPath = paths.front();
      auto *decl = getStructDecl(emitter.shared, parent->type);
      bool isUnion = decl && decl->getOp().isUnion();
      ParamListAttr elements =
          getKnownEnumPayloadElementTypes(payloadPath->type);
      assert(elements && "payload subpatterns require a known element count");
      if (isUnion) {
        if (!canRetireAggregate(*decl, parent->type) ||
            !llvm::all_of(elements.getValues(), [&](TypedAttr type) {
              return canMove(ASTType(type));
            }))
          return false;
      } else {
        // A hand-written EnumLike does not promise that its whole payload
        // can be detached. Keep the existing single-element case.
        if (elements.getValues().size() != 1 ||
            !llvm::any_of(bindings, [&](const PatternBoundName &binding) {
              return binding.bindingKind == PatternDeclKind::kVar &&
                     binding.path && binding.path->parent == payloadPath;
            }))
          return false;
      }

      MRValue storage = emitter.emitMRValue({aggregate, expr}, EC_MatchSubject);
      if (!storage)
        return failure();
      if (parent != rootPath) {
        // A nested union may already have moved out of its original parent.
        // Project its payload from the new storage, not the cached borrow.
        pathValues[parent] = storage;
        pathValues.erase(payloadPath);
      }
      CValue payload = getPathValue(emitter, payloadPath, expr);
      if (!payload)
        return failure();
      if (isUnion) {
        // The active payload is one interior reference into tagged storage.
        // Give the tuple its own origin so splitting can consume its elements
        // separately without treating each move as a consume of the union.
        if (failed(TupleNode::getConsumedElements(
                ownPayloadRef(payload.getMValueReference()), expr, emitter,
                children)))
          return failure();
      } else {
        Value ref = emitEnumPayloadElementRef(
            emitter, payload, 0, ASTType(elements.getValues().front()), expr);
        if (!ref)
          return failure();
        RValue owned = emitter.emitIndependentRValue({ownPayloadRef(ref), expr},
                                                     EC_MatchSubject);
        if (!owned)
          return failure();
        children.push_back(owned);
      }
      // The payload elements now have their own owners. Retire the aggregate
      // without running the destructor that would revisit the active payload.
      OwnershipMarkConsumedOp::create(*emitter.builder, loc, storage);
      parent = payloadPath;
      paths = getBoundChildren(parent);
    } else {
      return false;
    }
    return true;
  };

  // Use the same binding walk for each aggregate. A direct binding can take
  // its child whole; a nested binding tries to split that child in turn.
  auto bindAggregate = [&](auto &&self, const PatternPath *parent,
                           CValue aggregate) -> FailureOr<bool> {
    auto paths = getBoundChildren(parent);
    if (paths.empty() || !llvm::all_of(paths, [&](const PatternPath *path) {
          return path->kind == paths.front()->kind;
        }))
      return false;
    bool namedFields = paths.front()->kind == PatternPath::StructField;
    SmallVector<CValue, 4> children;
    FailureOr<bool> split = splitAggregate(aggregate, parent, paths, children);
    if (failed(split) || !*split)
      return split;
    for (auto [index, child] : llvm::enumerate(children)) {
      const PatternPath *childPath = nullptr;
      if (namedFields) {
        childPath = paths[index];
      } else {
        auto it = llvm::find_if(paths, [&](const PatternPath *path) {
          return path->kind == PatternPath::TupleElement &&
                 path->index == index;
        });
        if (it != paths.end())
          childPath = *it;
      }
      std::optional<size_t> directBinding;
      SmallVector<size_t, 2> nestedBindings;
      if (childPath) {
        for (auto [bindingIndex, binding] : llvm::enumerate(bindings)) {
          if (binding.bindingKind != PatternDeclKind::kVar ||
              getDirectChild(parent, binding.path) != childPath)
            continue;
          if (binding.path == childPath) {
            directBinding = bindingIndex;
            break;
          }
          nestedBindings.push_back(bindingIndex);
        }
      }

      if (directBinding) {
        values[*directBinding] = child;
        continue;
      }
      if (!nestedBindings.empty()) {
        FailureOr<bool> split = self(self, childPath, child);
        if (failed(split))
          return failure();
        if (*split)
          continue;
      }

      // Keep wildcards alive for destruction. Unsupported nested paths must
      // borrow from this new owner, not the disarmed aggregate.
      VarDeclOp cleanup = emitter.emitVarDecl(
          "anonymous*", child.getRValueType(), loc, VarDeclKind::Synthesized);
      if (!cleanup)
        return failure();
      ExprDest cleanupDest(MLValue(cleanup), EC_MatchSubject);
      if (!emitter.emitCResult(child, expr, cleanupDest))
        return failure();

      for (size_t bindingIndex : nestedBindings) {
        const PatternBoundName &binding = bindings[bindingIndex];
        // Rebuild any projections cached while testing the original value.
        pathValues[childPath] = MLValue(cleanup);
        for (const PatternPath *path = binding.path; path != childPath;
             path = path->parent)
          pathValues.erase(path);
        CValue rebound = getPathValue(emitter, binding.path, binding.expr);
        if (!rebound)
          return failure();
        values[bindingIndex] = rebound;
      }
    }
    return true;
  };
  return success(
      succeeded(bindAggregate(bindAggregate, rootPath, rootSubject)));
}

/// Given an Equal/EnumTag command, emit the subject and (if an enum) extract
/// the discriminant.
CValue PatternEmitState::emitTestableValue(IREmitter &emitter,
                                           const PatternCommand *command) {
  assert(command->kind == PatternCommand::Equal ||
         command->kind == PatternCommand::EnumTag);
  // Emit the subject for equals and enum tests both.
  CValue subject = getPathValue(emitter, command->path, command->expr);
  if (!subject || command->kind == PatternCommand::Equal)
    return subject;

  // Enum tests need the discriminant of the enum, not the whole value.
  return emitGetEnumDiscriminant(emitter, subject, command->expr);
}

/// Emit a comptime `Or` pattern: OR alternative conditions and Cond-select
/// each binding value with the same condition shape as the or:
///   or(c0, c1) = cond(c0, c0, c1)
///   val        = cond(c0, v0, v1)
/// Appends the merged bindings to `bindings`.
static FailureOr<TypedAttr>
emitComptimeOrCondition(PatternEmitState &state, const PatternCommand &cmd,
                        SmallVectorImpl<PatternBoundName> &bindings) {
  assert(cmd.kind == PatternCommand::Or && "expected Or command");
  assert(!cmd.orAlternatives.empty() && "or-pattern needs alternatives");

  struct AltResult {
    TypedAttr cond;
    SmallVector<PatternBoundName, 4> bindings;
  };
  SmallVector<AltResult, 2> alts;
  alts.reserve(cmd.orAlternatives.size());
  for (PatternCommandList alt : cmd.orAlternatives) {
    SmallVector<PatternBoundName, 4> altBindings;
    FailureOr<TypedAttr> altCond =
        state.emitComptimeCondition(alt, altBindings);
    if (failed(altCond))
      return failure();
    alts.push_back({*altCond, std::move(altBindings)});
  }

  // Agree on names/kinds/types across alternatives (same rules as runtime).
  SharedState &shared = state.curDeclScope.getShared();
  SMLoc orLoc = cmd.expr->getLoc();
  ArrayRef<PatternBoundName> firstBindings = alts.front().bindings;
  for (const AltResult &alt : llvm::drop_begin(alts)) {
    llvm::StringMap<const PatternBoundName *> byName;
    for (const PatternBoundName &bn : alt.bindings)
      byName[bn.name] = &bn;
    for (const PatternBoundName &bn : firstBindings) {
      auto it = byName.find(bn.name);
      if (it == byName.end()) {
        shared.emitError(orLoc,
                         "or-pattern alternatives must bind the same names")
            << "; '" << bn.name
            << "' is bound in one alternative but not the other";
        return failure();
      }
      const PatternBoundName &other = *it->second;
      if (bn.bindingKind != other.bindingKind) {
        shared.emitError(orLoc, "or-pattern binding '")
            << bn.name
            << "' must use the same 'var'/'ref' kind in each alternative";
        return failure();
      }
      if (!bn.value.getRValueType().isEqualCanon(other.value.getRValueType())) {
        auto diag = shared.emitError(orLoc, "or-pattern binding '")
                    << bn.name
                    << "' has incompatible types across alternatives";
        diag.attachNote(orLoc)
            << "first alternative has type " << bn.value.getRValueType()
            << ", this alternative has type " << other.value.getRValueType();
        return failure();
      }
      byName.erase(it);
    }
    if (!byName.empty()) {
      shared.emitError(orLoc,
                       "or-pattern alternatives must bind the same names")
          << "; '" << byName.begin()->first()
          << "' is bound in one alternative but not the other";
      return failure();
    }
  }

  // Left-fold: Cond-select values with the pre-Or condition, then Or.
  TypedAttr combinedCond = alts.front().cond;
  SmallVector<PatternBoundName, 4> merged = alts.front().bindings;
  for (const AltResult &alt : llvm::drop_begin(alts)) {
    for (PatternBoundName &bn : merged) {
      const PatternBoundName *other = nullptr;
      for (const PatternBoundName &obn : alt.bindings) {
        if (obn.name == bn.name) {
          other = &obn;
          break;
        }
      }
      assert(other && "binding agreement checked above");
      PValue prevPV = bn.value.getIfPValue();
      PValue nextPV = other->value.getIfPValue();
      if (!prevPV || !nextPV) {
        IREmitter emitter(state.curDeclScope, EC_MatchSubject);
        emitter.emitError(orLoc)
            << "variable binding '" << bn.name
            << "' in 'comptime match' must be a compile-time value"
            << cmd.expr->getRange();
        return failure();
      }
      bn.value =
          ParamOperatorAttr::get(POC::Cond, {combinedCond, prevPV, nextPV});
    }
    combinedCond = ParamOperatorAttr::getLogicalOr(combinedCond, alt.cond);
  }
  bindings.append(merged.begin(), merged.end());
  return combinedCond;
}

/// AND together Equal/EnumTag tests in `commands` into one compile-time
/// bool attribute. Or alternatives are OR'd with `getLogicalOr` (same as
/// comptime `or`). Bind commands append to `bindings` (like `emitCommands`)
/// without contributing to the condition.
FailureOr<TypedAttr> PatternEmitState::emitComptimeCondition(
    ArrayRef<const PatternCommand *> commands,
    SmallVectorImpl<PatternBoundName> &bindings) {
  // Use a parameter emitter so everything is comptime.
  IREmitter emitter(curDeclScope, EC_MatchSubject);

  // Empty command list is irrefutable (`_`).
  if (commands.empty())
    return TypedAttr(SIMDAttr::getScalarBool(emitter.getContext(), true));

  TypedAttr combined;
  for (const PatternCommand *cmd : commands) {
    assert(cmd && "null pattern command");
    TypedAttr newTest; // The new test to merge in
    switch (cmd->kind) {
    case PatternCommand::Bind: {
      // Comptime match only supports bare (imm) name bindings as PValues.
      if (cmd->bindData.declKind == PatternDeclKind::kVar ||
          cmd->bindData.declKind == PatternDeclKind::kRef) {
        emitter.emitError(cmd->expr->getLoc())
            << (cmd->bindData.declKind == PatternDeclKind::kVar ? "'var'"
                                                                : "'ref'")
            << " bindings are not supported in 'comptime match'"
            << cmd->expr->getRange();
        return failure();
      }
      CValue subject = getPathValue(emitter, cmd->path, cmd->expr);
      if (!subject)
        return failure();
      bindings.push_back({cmd->bindData.bindName, subject,
                          cmd->bindData.declKind, cmd->path, cmd->expr});
      continue;
    }
    case PatternCommand::Or: {
      FailureOr<TypedAttr> orCond =
          emitComptimeOrCondition(*this, *cmd, bindings);
      if (failed(orCond))
        return failure();
      newTest = *orCond;
      break;
    }
    case PatternCommand::ListLength: {
      RValue matches = emitListLengthTest(emitter, cmd);
      if (!matches)
        return failure();
      newTest = matches.getIfPValue();
      if (!newTest) {
        emitter.emitError(cmd->expr->getLoc())
            << "'comptime match' list pattern must be evaluable at "
               "compile-time"
            << cmd->expr->getRange();
        return failure();
      }
      break;
    }
    case PatternCommand::Equal:
    case PatternCommand::EnumTag: {
      CValue value = emitTestableValue(emitter, cmd);
      if (!value)
        return failure();
      RValue matches = emitTestForValue(emitter, cmd, value);
      if (!matches)
        return failure();
      newTest = matches.getIfPValue();
      if (!newTest) {
        emitter.emitError(cmd->expr->getLoc())
            << "'comptime match' case condition must be evaluable at "
               "compile-time"
            << cmd->expr->getRange();
        return failure();
      }
      break;
    }
    }

    assert(newTest && "Should have produced a new test to merge in");
    if (combined)
      combined = ParamOperatorAttr::getLogicalAnd(combined, newTest);
    else
      combined = newTest;
  }
  // Bind-only patterns are irrefutable: no tests, just names to materialize.
  if (!combined)
    return TypedAttr(SIMDAttr::getScalarBool(emitter.getContext(), true));
  return combined;
}

LogicalResult
PatternEmitState::emitCommands(OpBuilder &builder,
                               ArrayRef<const PatternCommand *> commands,
                               SmallVectorImpl<PatternBoundName> &bindings) {
  IREmitter emitter(curDeclScope, builder, raiseContext);
  for (const PatternCommand *cmd : commands) {
    assert(cmd && "null pattern command");
    switch (cmd->kind) {
    case PatternCommand::ListLength: {
      RValue matchesR = emitListLengthTest(emitter, cmd);
      SRValue matches = emitter.emitSRValue({AnyValue(matchesR), cmd->expr},
                                            EC_BoolCondition);
      if (!matches)
        return failure();

      Location loc =
          curDeclScope.getShared().translateLocation(cmd->expr->getLoc());
      HLCF::IfOp::create(
          *emitter.builder, loc, TypeRange(), matches,
          [&]() -> LogicalResult {
            HLCF::YieldOp::create(*emitter.builder, loc);
            return success();
          },
          [&]() -> LogicalResult {
            HLCF::MatchNextOp::create(*emitter.builder, loc);
            return success();
          });
      break;
    }
    case PatternCommand::Equal:
    case PatternCommand::EnumTag: {
      CValue value = emitTestableValue(emitter, cmd);
      if (!value)
        return failure();
      RValue matchesR = emitTestForValue(emitter, cmd, value);
      SRValue matches = emitter.emitSRValue({AnyValue(matchesR), cmd->expr},
                                            EC_BoolCondition);
      if (!matches)
        return failure();

      /// Emit a dynamic test:
      ///   hlcf.if matches {
      ///     hlcf.yield
      ///   } else {
      ///     hlcf.match.next
      ///   }
      Location loc =
          curDeclScope.getShared().translateLocation(cmd->expr->getLoc());
      HLCF::IfOp::create(
          *emitter.builder, loc, TypeRange(), matches,
          [&]() -> LogicalResult {
            HLCF::YieldOp::create(*emitter.builder, loc);
            return success();
          },
          [&]() -> LogicalResult {
            HLCF::MatchNextOp::create(*emitter.builder, loc);
            return success();
          });
      break;
    }
    case PatternCommand::Bind: {
      CValue subject = getPathValue(emitter, cmd->path, cmd->expr);
      if (!subject)
        return failure();
      bindings.push_back({cmd->bindData.bindName, subject,
                          cmd->bindData.declKind, cmd->path, cmd->expr});
      break;
    }
    case PatternCommand::Or:
      if (emitter.builder)
        builder = *emitter.builder;
      if (failed(emitOr(builder, *cmd, bindings)))
        return failure();
      emitter.builder = builder;
      break;
    }
  }
  if (emitter.builder)
    builder = *emitter.builder;
  return success();
}

/// Consider an "or" pattern like (1, x)|(x, 2). This emits one VarDecl for
/// each bound name before the nested match, then initializes it in every arm.
using OrCaseBindings = SmallVector<PatternBoundName, 4>;

/// Verify that each alternative binds the same names, kinds, and value types.
static LogicalResult
validateOrBindings(SMLoc loc, ArrayRef<PatternBoundName> firstBindings,
                   ArrayRef<PatternBoundName> caseBindings,
                   ASTDecl &curDeclScope) {
  llvm::StringMap<const PatternBoundName *> caseByName;
  for (const PatternBoundName &bn : caseBindings)
    caseByName[bn.name] = &bn;

  SharedState &shared = curDeclScope.getShared();
  for (const PatternBoundName &bn : firstBindings) {
    auto it = caseByName.find(bn.name);
    if (it == caseByName.end()) {
      shared.emitError(loc, "or-pattern alternatives must bind the same names")
          << "; '" << bn.name << "' is bound in one alternative but not "
          << "the other";
      return failure();
    }
    const PatternBoundName &caseBN = *it->second;
    if (bn.bindingKind != caseBN.bindingKind) {
      shared.emitError(loc, "or-pattern binding '")
          << bn.name
          << "' must use the same 'var'/'ref' kind in each alternative";
      return failure();
    }
    if (!bn.value.getRValueType().isEqualCanon(caseBN.value.getRValueType())) {
      auto diag = shared.emitError(loc, "or-pattern binding '")
                  << bn.name << "' has incompatible types across alternatives";
      diag.attachNote(loc) << "first alternative has type "
                           << bn.value.getRValueType()
                           << ", this alternative has type "
                           << caseBN.value.getRValueType();
      return failure();
    }
    caseByName.erase(it);
  }

  if (!caseByName.empty()) {
    shared.emitError(loc, "or-pattern alternatives must bind the same names")
        << "; '" << caseByName.begin()->first()
        << "' is bound in one alternative but not the other";
    return failure();
  }
  return success();
}

static LogicalResult
initOrBindings(const OpBuilder &builder, HLCF::MatchOp matchOp, SMLoc loc,
               SmallVectorImpl<PatternBoundName> &aggregateBindings,
               ArrayRef<OrCaseBindings> alternativeBindings,
               ASTDecl &curDeclScope, RaiseContext *raiseContext) {
  if (alternativeBindings.empty() || alternativeBindings.front().empty())
    return success();

  // Create one VarDecl per binding before the nested or-match so each
  // alternative can store into the same slots and the result dominates the
  // enclosing case.
  IREmitter emitter(curDeclScope, builder, raiseContext);
  emitter.builder->setInsertionPoint(matchOp);
  Location mlirLoc = emitter.shared.translateLocation(loc);

  for (const PatternBoundName &bn : alternativeBindings.front()) {
    ASTType varType = bn.value.getRValueType();
    bool isRefOrBind = bn.bindingKind == PatternDeclKind::kRef ||
                       bn.bindingKind == PatternDeclKind::kBind;
    VarDeclKind declKind;
    switch (bn.bindingKind) {
    default:
      assert(false && "unhandled pattern decl kind");
      return failure();
    case PatternDeclKind::kRef:
      declKind = VarDeclKind::Ref;
      break;
    case PatternDeclKind::kVar:
      declKind = VarDeclKind::Var;
      break;
    case PatternDeclKind::kBind:
      declKind = VarDeclKind::Bind;
      break;
    }

    if (isRefOrBind) {
      bool allMValues = llvm::all_of(
          alternativeBindings, [&](const OrCaseBindings &caseBindings) {
            auto it = llvm::find_if(caseBindings,
                                    [&](const PatternBoundName &caseBN) {
                                      return caseBN.name == bn.name;
                                    });
            assert(it != caseBindings.end() && "bindings were validated");
            return it->value.isMValue();
          });
      if (allMValues) {
        RefType commonRefType = bn.value.getMValueType();
        for (const OrCaseBindings &caseBindings :
             llvm::drop_begin(alternativeBindings)) {
          auto it =
              llvm::find_if(caseBindings, [&](const PatternBoundName &caseBN) {
                return caseBN.name == bn.name;
              });
          assert(it != caseBindings.end() && "bindings were validated");
          commonRefType = IREmitter::getCommonRefType(
              commonRefType, it->value.getMValueType());
          if (!commonRefType) {
            emitter.emitError(loc, "or-pattern binding '")
                << bn.name
                << "' has incompatible reference types across alternatives";
            return failure();
          }
        }
        varType = commonRefType;
      } else {
        varType = RefType::getAnyOrigin(varType, /*isMut=*/true);
      }
    }

    // The caller installs this declaration after opening the case scope.
    VarDeclOp varDecl =
        emitter.emitVarDecl(bn.name, varType, mlirLoc, declKind);
    if (!varDecl)
      return failure();

    CValue slot =
        isRefOrBind ? CValue(RLValue(varDecl)) : CValue(MLValue(varDecl));
    aggregateBindings.push_back(
        {bn.name, slot, bn.bindingKind, nullptr, nullptr, varDecl});
  }
  return success();
}

/// Verify each alternative binds the same names/kinds/types as the aggregate
/// slots, and copy each case binding into its aggregate VarDecl.
static LogicalResult
checkOrBindings(OpBuilder &builder, SMLoc loc,
                ArrayRef<PatternBoundName> aggregateBindings,
                ArrayRef<PatternBoundName> caseBindings, ASTDecl &curDeclScope,
                RaiseContext *raiseContext) {
  if (aggregateBindings.empty() && caseBindings.empty())
    return success();

  llvm::StringMap<const PatternBoundName *> caseByName;
  for (const PatternBoundName &bn : caseBindings)
    caseByName[bn.name] = &bn;

  SharedState &shared = curDeclScope.getShared();
  for (const PatternBoundName &bn : aggregateBindings) {
    auto it = caseByName.find(bn.name);
    if (it == caseByName.end()) {
      shared.emitError(loc, "or-pattern alternatives must bind the same names")
          << "; '" << bn.name << "' is bound in one alternative but not "
          << "the other";
      return failure();
    }
    const PatternBoundName &caseBN = *it->second;
    if (bn.bindingKind != caseBN.bindingKind) {
      shared.emitError(loc, "or-pattern binding '")
          << bn.name
          << "' must use the same 'var'/'ref' kind in each alternative";
      return failure();
    }

    ASTType lhsType = bn.value.getRValueType();
    ASTType rhsType = caseBN.value.getRValueType();
    // Aggregate ref/bind slots are `!lit.ref[any] T`; compare `T` to the case
    // subject's type.
    if ((bn.bindingKind == PatternDeclKind::kRef ||
         bn.bindingKind == PatternDeclKind::kBind) &&
        sugarIsa<RefType>(lhsType))
      lhsType = ASTType(sugarCast<RefType>(lhsType).getElementType());
    if (!lhsType.isEqualCanon(rhsType)) {
      auto diag = shared.emitError(loc, "or-pattern binding '")
                  << bn.name << "' has incompatible types across alternatives";
      diag.attachNote(loc) << "first alternative has type " << lhsType
                           << ", this alternative has type " << rhsType;
      return failure();
    }

    // Copy/borrow the case binding into the shared aggregate slot.
    LValue destLV;
    if (MLValue ml = bn.value.getIfMLValue()) {
      destLV = LValue(ml);
    } else {
      RLValue rl = bn.value.getIfRLValue();
      assert(rl && "aggregate or-pattern bindings are ML/RLValues");
      destLV = LValue(rl);
    }
    ExprDest storeDest(destLV, EC_VarInitMatchBinding);
    SyntheticNode locExpr(loc);
    IREmitter emitter(curDeclScope, builder, raiseContext);
    CValue caseValue = caseBN.value;
    ASTType aggregateValueType = bn.value.getRValueType();
    if (caseValue.isMValue() && sugarIsa<RefType>(aggregateValueType)) {
      Value reference = emitter.emitRebindOpIfNeeded(
          caseValue.getMValueReference(), aggregateValueType, loc);
      caseValue = CValue::getMValueForRef(reference);
    }
    if (!emitter.emitCResult(caseValue, &locExpr, storeDest))
      return failure();
    builder = *emitter.builder; // Keep builder in sync.
    caseByName.erase(it);
  }

  if (!caseByName.empty()) {
    shared.emitError(loc, "or-pattern alternatives must bind the same names")
        << "; '" << caseByName.begin()->first()
        << "' is bound in one alternative but not the other";
    return failure();
  }
  return success();
}

LogicalResult
PatternEmitState::emitOr(OpBuilder &builder, const PatternCommand &cmd,
                         SmallVectorImpl<PatternBoundName> &bindings) {

  SharedState &shared = curDeclScope.getShared();

  auto createBindingScope = [&](SMLoc scopeLoc) -> ASTDecl & {
    return shared.getDeclResolver().addFullyResolvedDecl(
        /*declVal=*/nullptr, StringAttr(), scopeLoc, &curDeclScope);
  };

  Location loc = shared.translateLocation(cmd.expr->getLoc());
  auto hasBorrowBinding = [](auto &self,
                             const PatternCommand &command) -> bool {
    if (command.kind == PatternCommand::Bind)
      return command.bindData.declKind != PatternDeclKind::kVar;
    if (command.kind != PatternCommand::Or)
      return false;
    return llvm::any_of(command.orAlternatives, [&](PatternCommandList alt) {
      return llvm::any_of(
          alt, [&](const PatternCommand *child) { return self(self, *child); });
    });
  };
  if (hasBorrowBinding(hasBorrowBinding, cmd)) {
    IREmitter emitter(curDeclScope, builder, raiseContext);
    CValue subject = getPathValue(emitter, cmd.path, cmd.expr);
    if (!subject)
      return failure();
    if (subject.getIfSBValue()) {
      // Borrowed projections from different arms can meet after the match.
      // Share a spill that dominates every arm so none of those origins can
      // refer to storage initialized only on another path.
      MBValue spill = emitter.emitMBValue({subject, cmd.expr}, EC_MatchSubject);
      if (!spill)
        return failure();
      // The merged binding derives its mutability from the projected refs.
      pathValues[cmd.path] =
          MBValue(RefImmutOp::create(*emitter.builder, loc, spill));
    }
    builder = *emitter.builder;
  }

  auto matchOp =
      HLCF::MatchOp::create(builder, loc, TypeRange(),
                            /*caseRegionsCount=*/cmd.orAlternatives.size());

  SmallVector<Block *, 2> alternativeBlocks;
  SmallVector<OrCaseBindings, 2> alternativeBindings;
  for (auto [idx, alt] : llvm::enumerate(cmd.orAlternatives)) {
    Block &block = matchOp.getCaseRegions()[idx].emplaceBlock();
    builder.setInsertionPointToStart(&block);
    alternativeBlocks.push_back(&block);

    ASTDecl &scope = createBindingScope(cmd.expr->getLoc());
    PatternEmitState altState{scope,    raiseContext,  rootSubject,
                              rootPath, matchLocation, pathValues};
    OrCaseBindings caseBindings;
    if (failed(altState.emitCommands(builder, alt, caseBindings)))
      return failure();
    alternativeBindings.push_back(std::move(caseBindings));
  }

  ArrayRef<PatternBoundName> firstBindings = alternativeBindings.front();
  for (const OrCaseBindings &caseBindings :
       llvm::drop_begin(alternativeBindings)) {
    if (failed(validateOrBindings(cmd.expr->getLoc(), firstBindings,
                                  caseBindings, curDeclScope)))
      return failure();
  }

  SmallVector<PatternBoundName, 4> aggregateBindings;
  if (failed(initOrBindings(builder, matchOp, cmd.expr->getLoc(),
                            aggregateBindings, alternativeBindings,
                            curDeclScope, raiseContext)))
    return failure();

  for (auto [block, caseBindings] :
       llvm::zip_equal(alternativeBlocks, alternativeBindings)) {
    builder.setInsertionPointToEnd(block);
    if (failed(checkOrBindings(builder, cmd.expr->getLoc(), aggregateBindings,
                               caseBindings, curDeclScope, raiseContext)))
      return failure();
    HLCF::MatchCompleteOp::create(builder, loc);
  }

  Block &elseBlock = matchOp.getElseRegion().emplaceBlock();
  builder.setInsertionPointToStart(&elseBlock);
  HLCF::MatchNextOp::create(builder, loc);
  builder.setInsertionPointAfter(matchOp);

  for (const PatternBoundName &bn : aggregateBindings) {
    CValue resultBinding;
    if (MLValue ml = bn.value.getIfMLValue()) {
      resultBinding = MRValue(ml);
    } else {
      RLValue rl = bn.value.getIfRLValue();
      Value refVal = RefLoadOp::create(builder, loc, rl);
      resultBinding = CValue::getMValueForRef(refVal);
    }
    bindings.push_back({bn.name, resultBinding, bn.bindingKind, nullptr,
                        nullptr, bn.declaration});
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Match exhaustivity / unreachability
//===----------------------------------------------------------------------===//

namespace {

/// Cap on flattened product cells. Larger products become TooComplex.
constexpr size_t kMaxProductCells = 1024;

/// One finite constructor set or opaque value space in a product.
struct MatchCoveringDim {
  const PatternPath *path = nullptr;
  size_t numCtors = 0;
  ArrayRef<TypedAttr> caseNames;

  bool isOpaque() const { return caseNames.empty(); }
};

/// One covered Equal-literal spelling in a LiteralSet space (bump-linked).
struct CoveredLiteralNode {
  StringRef spelling;
  CoveredLiteralNode *next = nullptr;
};

/// Lazy covering model for one `match`.
/// Bump-allocated so nested / product spaces can share the builder's arena.
///
/// Product of finite and opaque leaves is flattened into a cell bitset so
/// correlated patterns (`True, True` / `_, False`) cover the right combinations
/// — independent per-field bitsets would wrongly treat `True,True` +
/// `False,False` as total. An opaque leaf has one cell for all its values.
///
/// LiteralSet tracks root Equal spellings (`4`, `"foo"`) for duplicate /
/// unreachability. The domain is open, so covering literals never proves
/// exhaustivity; only a catch-all closes the space.
struct MatchCoveringSpace {
  enum class Kind : uint8_t {
    Opaque,
    FiniteCtors,
    /// EnumLike root with known constructors but an open value universe.
    OpenCtors,
    Product,
    /// Tuple/struct whose flattened cell count exceeds
    /// `kMaxProductCells`. Not tracked cell-by-cell; requires a catch-all.
    TooComplex,
    /// Open universe of root Equal literals (Int, String, …).
    LiteralSet,
    Closed
  };
  Kind kind = Kind::Opaque;

  // FiniteCtors / OpenCtors (EnumLike root):
  size_t numCtors = 0;
  bool *remaining = nullptr;
  ArrayRef<TypedAttr> caseNames;
  bool openUniverseCovered = false;

  // Product (tuple/struct of finite and opaque leaves, flattened):
  size_t numDims = 0;
  MatchCoveringDim *dims = nullptr;
  size_t numCells = 0;
  bool *cells = nullptr; ///< `true` = that combination is still open.

  // LiteralSet (open Equal-literal universe):
  CoveredLiteralNode *coveredLiterals = nullptr;

  bool hasOpenCtor() const {
    if ((kind != Kind::FiniteCtors && kind != Kind::OpenCtors) || !remaining)
      return false;
    for (size_t i = 0; i < numCtors; ++i)
      if (remaining[i])
        return true;
    return false;
  }

  bool hasOpenCell() const {
    if (kind != Kind::Product || !cells)
      return false;
    for (size_t i = 0; i < numCells; ++i)
      if (cells[i])
        return true;
    return false;
  }

  bool isFullyCovered() const {
    return kind == Kind::Closed ||
           (kind == Kind::FiniteCtors && !hasOpenCtor()) ||
           (kind == Kind::OpenCtors && openUniverseCovered) ||
           (kind == Kind::Product && !hasOpenCell());
  }

  void closeAll() { kind = Kind::Closed; }

  void coverCtor(size_t index) {
    assert((kind == Kind::FiniteCtors || kind == Kind::OpenCtors) &&
           remaining && index < numCtors);
    remaining[index] = false;
  }

  bool isCtorOpen(size_t index) const {
    return (kind == Kind::FiniteCtors || kind == Kind::OpenCtors) &&
           remaining && index < numCtors && remaining[index];
  }

  bool isLiteralCovered(StringRef spelling) const {
    for (auto *node = coveredLiterals; node; node = node->next)
      if (node->spelling == spelling)
        return true;
    return false;
  }

  void coverLiteral(StringRef spelling, BumpAllocator &allocator) {
    assert(kind == Kind::LiteralSet);
    coveredLiterals =
        allocator.create<CoveredLiteralNode>(spelling, coveredLiterals);
  }
};

/// Look up `spelling` in an EnumLike `_enum_case_names` list (e.g. `"True"` →
/// index of that ctor). Used for Bool-style `Equal` patterns and witnesses.
static std::optional<size_t> findCaseNameIndex(ArrayRef<TypedAttr> names,
                                               StringRef spelling) {
  if (spelling.empty())
    return std::nullopt;
  for (auto [idx, nameAttr] : llvm::enumerate(names)) {
    auto nameStr = dyn_cast<StringAttr>(nameAttr);
    if (nameStr && nameStr.getValue() == spelling)
      return idx;
  }
  return std::nullopt;
}

/// Spelling for ctor `index` in diagnostics (`"False"`, `"Some"`, ...).
static StringRef caseNameSpelling(ArrayRef<TypedAttr> names, size_t index) {
  if (index < names.size())
    if (auto str = dyn_cast<StringAttr>(names[index]))
      return str.getValue();
  return "?";
}

/// True when `type` is the builtin `Tuple` (ignoring element parameters).
static bool isTupleType(PatternMatchBuilder &builder, ASTType type, SMLoc loc) {
  ASTType tupleType =
      builder.shared.lookupBuiltinType("Tuple", builder.declScope, loc);
  ASTDecl *tupleDecl = tupleType ? tupleType.getDecl(builder.shared) : nullptr;
  return tupleDecl && tupleDecl == type.getDecl(builder.shared);
}

/// Collect finite constructor dimensions and opaque subtrees under `path`.
static bool collectProductDims(PatternMatchBuilder &builder,
                               const PatternPath *path, SMLoc loc,
                               SmallVectorImpl<MatchCoveringDim> &dims,
                               SmallVectorImpl<Type> &activeTypes) {
  auto appendOpaque = [&] {
    dims.push_back({path, 1, {}});
    return true;
  };
  ASTType type = path->type;
  if (isEnumLikeType(builder.shared, type, loc,
                     builder.declScope.getScopeAssumptions())) {
    IREmitter emitter = builder.getParamEmitter();
    auto names = getEnumCaseNames(emitter, type, loc);
    auto isExhaustive = getEnumIsExhaustive(emitter, type, loc);
    if (isExhaustive.isUnknown()) {
      builder.emitError(
          loc,
          "'_enum_is_exhaustive' must be statically known when matching an "
          "EnumLike type");
      return false;
    }
    if (failed(names) || !*names || (*names)->empty() || isExhaustive.isFalse())
      return appendOpaque();
    dims.push_back({path, (*names)->size(), **names});
    return true;
  }

  // Recursive or very deep value types must not make coverage unbounded.
  if (activeTypes.size() >= 32 ||
      llvm::is_contained(activeTypes, type.mlirType))
    return appendOpaque();

  size_t firstDim = dims.size();
  activeTypes.push_back(type.mlirType);
  if (isTupleType(builder, type, loc)) {
    assert(type.getParamBindings().size() == 2 && "Tuple has two parameters");
    // An unresolved parameter pack has no known arity: treat it as opaque.
    auto vaAttr = sugarDynCast<ParamListAttr>(
        UpcastAttr::strip(type.getParamBindings()[0]));
    if (vaAttr) {
      for (unsigned i = 0, e = vaAttr.getValues().size(); i != e; ++i) {
        ASTType eltType = ASTType(vaAttr.getValues()[i]);
        const PatternPath *eltPath = builder.getTupleElement(path, i, eltType);
        if (!collectProductDims(builder, eltPath, loc, dims, activeTypes))
          return false;
      }
    }
  } else {
    auto structType =
        dyn_cast<LIT::StructType>(SugarAttr::strip(type.mlirType));
    auto *structDecl =
        dyn_cast_if_present<LIT::StructASTDecl>(type.getDecl(builder.shared));
    if (structType && structDecl) {
      for (LIT::StructFieldOp fieldOp : structDecl->getOp().getFieldDecls()) {
        ASTType fieldType = fieldOp.getReboundType(
            structType, &builder.shared.getEvaluationContext());
        const PatternPath *fieldPath =
            builder.getStructField(path, fieldOp.getNameAttr(), fieldType);
        if (!collectProductDims(builder, fieldPath, loc, dims, activeTypes))
          return false;
      }
    }
  }
  activeTypes.pop_back();

  // Keep opaque subtrees as one dimension, including empty aggregates.
  if (llvm::none_of(
          ArrayRef(dims).drop_front(firstDim),
          [](const MatchCoveringDim &dim) { return !dim.isOpaque(); })) {
    dims.truncate(firstDim);
    return appendOpaque();
  }
  return true;
}

/// Build the initial covering space for `rootPath->type`.
static MatchCoveringSpace *createRootCoveringSpace(PatternMatchBuilder &builder,
                                                   const PatternPath *rootPath,
                                                   SMLoc matchLoc) {
  auto *space = builder.allocator.create<MatchCoveringSpace>();
  ASTType subjectType = rootPath->type;

  // EnumLike root → closed or open constructor space.
  if (isEnumLikeType(builder.shared, subjectType, matchLoc,
                     builder.declScope.getScopeAssumptions())) {
    IREmitter emitter = builder.getParamEmitter();
    auto names = getEnumCaseNames(emitter, subjectType, matchLoc);
    auto isExhaustive = getEnumIsExhaustive(emitter, subjectType, matchLoc);
    if (failed(names) || !*names || (*names)->empty())
      return space; // Opaque — incomplete reflection metadata
    if (isExhaustive.isUnknown()) {
      builder.emitError(
          matchLoc,
          "'_enum_is_exhaustive' must be statically known when matching an "
          "EnumLike type");
      return space;
    }

    space->kind = isExhaustive.isTrue() ? MatchCoveringSpace::Kind::FiniteCtors
                                        : MatchCoveringSpace::Kind::OpenCtors;
    space->numCtors = (*names)->size();
    space->caseNames = **names;
    space->remaining = builder.allocator.allocate<bool>(space->numCtors);
    std::fill(space->remaining, space->remaining + space->numCtors, true);
    return space;
  }

  // Preserve the root LiteralSet model when there are no finite dimensions.
  SmallVector<MatchCoveringDim, 4> dims;
  SmallVector<Type, 8> activeTypes;
  if (collectProductDims(builder, rootPath, matchLoc, dims, activeTypes) &&
      llvm::any_of(
          dims, [](const MatchCoveringDim &dim) { return !dim.isOpaque(); })) {
    size_t numCells = 1;
    bool tooLarge = false;
    for (const MatchCoveringDim &dim : dims) {
      if (dim.numCtors == 0 || numCells > kMaxProductCells / dim.numCtors) {
        tooLarge = true;
        break;
      }
      numCells *= dim.numCtors;
    }
    if (tooLarge || numCells > kMaxProductCells) {
      space->kind = MatchCoveringSpace::Kind::TooComplex;
      return space;
    }

    space->kind = MatchCoveringSpace::Kind::Product;
    space->numDims = dims.size();
    space->dims = builder.allocator.allocate<MatchCoveringDim>(dims.size());
    for (size_t i = 0; i < dims.size(); ++i)
      space->dims[i] = dims[i];
    space->numCells = numCells;
    space->cells = builder.allocator.allocate<bool>(numCells);
    std::fill(space->cells, space->cells + numCells, true);
    return space;
  }

  // Everything else: open Equal-literal universe (Int, String, …). Track
  // covered spellings for duplicate / unreachability; only a catch-all can
  // prove exhaustivity.
  space->kind = MatchCoveringSpace::Kind::LiteralSet;
  return space;
}

/// True if `ancestor` is `path` or any parent of `path` in the PatternPath
/// tree. Used when classifying a command relative to product dimensions:
///   - Bind on an ancestor of several dims → those dims stay wildcards
///   - Commands under a dim / root ctor (payload refine) are ignored for
///     tag-level FiniteCtors / product covering
static bool isAncestorOrEqual(const PatternPath *ancestor,
                              const PatternPath *path) {
  for (const PatternPath *p = path; p; p = p->parent)
    if (p == ancestor)
      return true;
  return false;
}

/// If these Or-free commands match within exactly one root constructor
/// (EnumTag / Bool-style Equal), return that index. Nested payload tests narrow
/// the match but do not change its root constructor.
static std::optional<size_t> getRootCtorMatch(PatternCommandList commands,
                                              const PatternPath *rootPath,
                                              ArrayRef<TypedAttr> caseNames) {
  std::optional<size_t> ctor;
  for (const PatternCommand *cmd : commands) {
    assert(cmd->kind != PatternCommand::Or && "expand Or before covering");
    if (cmd->kind == PatternCommand::Bind)
      continue;
    if (cmd->path != rootPath) {
      if (isAncestorOrEqual(rootPath, cmd->path))
        continue;
      return std::nullopt;
    }

    if (cmd->kind == PatternCommand::EnumTag) {
      if (ctor)
        return std::nullopt;
      ctor = cmd->enumCaseIndex;
      continue;
    }
    if (cmd->kind == PatternCommand::Equal) {
      assert(cmd->expr);
      auto idx = findCaseNameIndex(caseNames, cmd->expr->getLiteralSpelling());
      if (!idx || ctor)
        return std::nullopt;
      ctor = *idx;
      continue;
    }
    return std::nullopt;
  }
  return ctor;
}

/// If these Or-free commands cover every value of exactly one root constructor,
/// return that index. Irrefutable payload binds preserve coverage, but payload
/// tests do not: `Some(_)` covers `Some`, while `Some(0)` does not.
static std::optional<size_t>
getSimpleRootCtorCoverage(PatternCommandList commands,
                          const PatternPath *rootPath,
                          ArrayRef<TypedAttr> caseNames) {
  std::optional<size_t> ctor = getRootCtorMatch(commands, rootPath, caseNames);
  if (!ctor)
    return std::nullopt;
  for (const PatternCommand *cmd : commands)
    if (cmd->kind != PatternCommand::Bind && cmd->path != rootPath)
      return std::nullopt;
  return ctor;
}

/// Expand `Or` commands into a disjunction of Or-free command lists. Each
/// alternative is covered independently (union). Nested / multiple Ors are
/// flattened by substituting one Or at a time.
static void
expandOrCommands(PatternCommandList commands,
                 SmallVectorImpl<SmallVector<const PatternCommand *, 8>> &out) {
  for (size_t i = 0, e = commands.size(); i != e; ++i) {
    if (commands[i]->kind != PatternCommand::Or)
      continue;

    for (PatternCommandList alt : commands[i]->orAlternatives) {
      SmallVector<const PatternCommand *, 8> combined;
      combined.reserve(i + alt.size() + (e - i - 1));
      combined.append(commands.begin(), commands.begin() + i);
      combined.append(alt.begin(), alt.end());
      combined.append(commands.begin() + i + 1, commands.end());
      expandOrCommands(combined, out);
    }
    return;
  }
  out.emplace_back(commands.begin(), commands.end());
}

/// If `path` is exactly one flattened product dimension, return its index.
/// `Equal`/`EnumTag`/`Bind` commands on that leaf constrain or wildcard it.
static std::optional<size_t> findDimIndex(const MatchCoveringSpace &space,
                                          const PatternPath *path) {
  for (size_t i = 0; i < space.numDims; ++i)
    if (space.dims[i].path == path)
      return i;
  return std::nullopt;
}

/// Map an Equal / EnumTag command to a ctor index on `dim` (via enum case
/// index or literal spelling like `"True"`).
static std::optional<size_t> ctorIndexForCommand(const PatternCommand *cmd,
                                                 const MatchCoveringDim &dim) {
  if (cmd->kind == PatternCommand::EnumTag)
    return cmd->enumCaseIndex;
  if (cmd->kind == PatternCommand::Equal) {
    assert(cmd->expr);
    return findCaseNameIndex(dim.caseNames, cmd->expr->getLiteralSpelling());
  }
  return std::nullopt;
}

/// Unpack a flat cell id into per-dimension ctor indices. Layout is row-major
/// with the last dimension varying fastest: for Bool×Bool (False=0, True=1),
/// cell 2 → `(True, False)`.
static void decodeCell(const MatchCoveringSpace &space, size_t cell,
                       SmallVectorImpl<size_t> &out) {
  out.resize(space.numDims);
  size_t rest = cell;
  for (size_t i = space.numDims; i > 0; --i) {
    size_t dim = i - 1;
    size_t n = space.dims[dim].numCtors;
    out[dim] = rest % n;
    rest /= n;
  }
}

/// Inverse of `decodeCell`: pack per-dimension ctor indices into a cell id.
static size_t encodeCell(const MatchCoveringSpace &space,
                         ArrayRef<size_t> indices) {
  size_t cell = 0;
  for (size_t i = 0; i < space.numDims; ++i)
    cell = cell * space.dims[i].numCtors + indices[i];
  return cell;
}

/// Render an open cell as a user-facing witness pattern, e.g. `"True, False"`.
static std::string formatProductWitness(const MatchCoveringSpace &space,
                                        size_t cell) {
  SmallVector<size_t, 4> indices;
  decodeCell(space, cell, indices);
  std::string result;
  llvm::raw_string_ostream os(result);
  for (size_t i = 0; i < space.numDims; ++i) {
    if (i)
      os << ", ";
    os << (space.dims[i].isOpaque()
               ? StringRef("_")
               : caseNameSpelling(space.dims[i].caseNames, indices[i]));
  }
  return result;
}

/// If these Or-free commands are exactly one root Equal with a known literal
/// spelling (plus optional Binds), return that spelling. Used for LiteralSet
/// covering (`case 4:`, `case "foo":`).
static std::optional<StringRef>
getSimpleRootLiteralCoverage(PatternCommandList commands,
                             const PatternPath *rootPath) {
  std::optional<StringRef> literal;
  for (const PatternCommand *cmd : commands) {
    assert(cmd->kind != PatternCommand::Or && "expand Or before covering");
    if (cmd->kind == PatternCommand::Bind)
      continue;
    if (cmd->path != rootPath || cmd->kind != PatternCommand::Equal ||
        !cmd->expr)
      return std::nullopt;
    StringRef spelling = cmd->expr->getLiteralSpelling();
    if (spelling.empty() || literal)
      return std::nullopt;
    literal = spelling;
  }
  return literal;
}

/// Cover LiteralSet with an Or-free command list. Returns false if the pattern
/// cannot be credited; `hitOpen` if a new spelling was recorded or the space
/// was closed by a bind-only alternative.
static bool coverLiteralCommands(MatchCoveringSpace &space,
                                 PatternCommandList commands,
                                 const PatternPath *rootPath,
                                 BumpAllocator &allocator, bool &hitOpen) {
  hitOpen = false;
  assert(space.kind == MatchCoveringSpace::Kind::LiteralSet);

  // Irrefutable alternative (`_` / bind-only): closes the open universe.
  if (llvm::all_of(commands, [](const PatternCommand *cmd) {
        return cmd->kind == PatternCommand::Bind;
      })) {
    space.closeAll();
    hitOpen = true;
    return true;
  }

  std::optional<StringRef> literal =
      getSimpleRootLiteralCoverage(commands, rootPath);
  if (!literal)
    return false;
  if (space.isLiteralCovered(*literal))
    return true;
  space.coverLiteral(*literal, allocator);
  hitOpen = true;
  return true;
}

/// Cover FiniteCtors or OpenCtors with an Or-free command list. Returns false
/// if the pattern cannot be credited; `hitOpen` if new values were covered.
static bool coverFiniteCtorsCommands(MatchCoveringSpace &space,
                                     PatternCommandList commands,
                                     const PatternPath *rootPath,
                                     bool &hitOpen) {
  hitOpen = false;
  assert(space.kind == MatchCoveringSpace::Kind::FiniteCtors ||
         space.kind == MatchCoveringSpace::Kind::OpenCtors);

  // Irrefutable alternative (`_` / bind-only, including empty): closes every
  // remaining ctor. Needed for `case True | _:` where `_` is an Or arm.
  if (llvm::all_of(commands, [](const PatternCommand *cmd) {
        return cmd->kind == PatternCommand::Bind;
      })) {
    if (space.kind == MatchCoveringSpace::Kind::OpenCtors &&
        !space.openUniverseCovered) {
      space.openUniverseCovered = true;
      hitOpen = true;
    }
    for (size_t i = 0; i < space.numCtors; ++i) {
      if (space.remaining[i]) {
        space.remaining[i] = false;
        hitOpen = true;
      }
    }
    return true;
  }

  std::optional<size_t> matchedCtor =
      getRootCtorMatch(commands, rootPath, space.caseNames);
  if (!matchedCtor)
    return false;
  if (!space.isCtorOpen(*matchedCtor))
    return true;

  hitOpen = true;
  if (getSimpleRootCtorCoverage(commands, rootPath, space.caseNames))
    space.coverCtor(*matchedCtor);
  return true;
}

/// Cover product cells matched by an Or-free command list. Returns:
///   true  — pattern was interpretable; `hitOpen` says whether any open cell
///           was cleared (false ⇒ already covered for this alternative).
///   false — cannot credit this alternative (unknown path / bad literal).
static bool coverProductCommands(MatchCoveringSpace &space,
                                 PatternCommandList commands, bool &hitOpen) {
  hitOpen = false;
  assert(space.kind == MatchCoveringSpace::Kind::Product);

  // Per-dimension constraint: nullopt = wildcard, else required ctor index.
  SmallVector<std::optional<size_t>, 4> constraints(space.numDims,
                                                    std::nullopt);
  bool hasRefinement = false;

  for (const PatternCommand *cmd : commands) {
    assert(cmd->kind != PatternCommand::Or && "expand Or before covering");

    if (cmd->kind == PatternCommand::Bind) {
      // Bind on a dim path (or ancestor of dims) is a wildcard — already
      // represented by nullopt. Bind on a payload under a dim is ignored.
      if (auto dim = findDimIndex(space, cmd->path))
        continue;
      bool underSomeDim = false;
      for (size_t i = 0; i < space.numDims; ++i) {
        if (isAncestorOrEqual(space.dims[i].path, cmd->path) &&
            cmd->path != space.dims[i].path) {
          underSomeDim = true;
          break;
        }
      }
      if (underSomeDim)
        continue;
      // Bind on an intermediate tuple path that owns several dims: those dims
      // stay wildcards (nullopt). Any dim whose path is under cmd->path is OK.
      bool coversDims = false;
      for (size_t i = 0; i < space.numDims; ++i) {
        if (isAncestorOrEqual(cmd->path, space.dims[i].path)) {
          coversDims = true;
          break;
        }
      }
      if (coversDims)
        continue;
      return false;
    }

    if (auto dim = findDimIndex(space, cmd->path)) {
      if (space.dims[*dim].isOpaque()) {
        hasRefinement = true;
        continue;
      }
      auto ctor = ctorIndexForCommand(cmd, space.dims[*dim]);
      if (!ctor || constraints[*dim])
        return false;
      constraints[*dim] = *ctor;
      continue;
    }

    // A payload test such as `Some(0)` narrows the matching cells but cannot
    // clear them in this tag-level product model.
    bool underSomeDim =
        llvm::any_of(ArrayRef<MatchCoveringDim>(space.dims, space.numDims),
                     [&](const MatchCoveringDim &dim) {
                       return isAncestorOrEqual(dim.path, cmd->path) &&
                              cmd->path != dim.path;
                     });
    if (underSomeDim) {
      hasRefinement = true;
      continue;
    }
    return false;
  }

  // Walk matching cells. For small products a full scan is fine.
  SmallVector<size_t, 4> indices(space.numDims, 0);
  // Initialize wildcards to 0; fixed constraints to their value.
  for (size_t d = 0; d < space.numDims; ++d)
    if (constraints[d])
      indices[d] = *constraints[d];

  while (true) {
    size_t cell = encodeCell(space, indices);
    if (space.cells[cell]) {
      hitOpen = true;
      if (!hasRefinement)
        space.cells[cell] = false;
    }

    // Increment the first wildcard dimension (odometer over free dims).
    size_t d = 0;
    for (; d < space.numDims; ++d) {
      if (constraints[d])
        continue;
      ++indices[d];
      if (indices[d] < space.dims[d].numCtors)
        break;
      indices[d] = 0;
    }
    if (d == space.numDims)
      break;
  }
  return true;
}

/// Cover `commands` against `space`, expanding Or into a union of alternatives.
/// Sets `hitOpen` if any alternative cleared still-open coverage. Returns false
/// only when every alternative is uninterpretable (no credit at all).
///
/// Unreachability: when every alternative is interpretable and none hit open
/// space, the whole Or (or Or-free pattern) is redundant. If any alternative
/// cannot be credited, we still cover the ones we can but do not treat the
/// case as unreachable — a complex alt might still match at runtime.
static bool coverCommands(MatchCoveringSpace &space,
                          PatternCommandList commands,
                          const PatternPath *rootPath, BumpAllocator &allocator,
                          bool &hitOpen, bool &allAltsInterpreted) {
  hitOpen = false;
  allAltsInterpreted = true;

  SmallVector<SmallVector<const PatternCommand *, 8>, 4> alts;
  expandOrCommands(commands, alts);

  bool anyInterpreted = false;
  for (ArrayRef<const PatternCommand *> alt : alts) {
    if (space.isFullyCovered())
      break;
    bool altHit = false;
    bool ok = false;
    if (space.kind == MatchCoveringSpace::Kind::FiniteCtors ||
        space.kind == MatchCoveringSpace::Kind::OpenCtors)
      ok = coverFiniteCtorsCommands(space, alt, rootPath, altHit);
    else if (space.kind == MatchCoveringSpace::Kind::Product)
      ok = coverProductCommands(space, alt, altHit);
    else if (space.kind == MatchCoveringSpace::Kind::LiteralSet)
      ok = coverLiteralCommands(space, alt, rootPath, allocator, altHit);
    else
      return false;

    if (!ok) {
      allAltsInterpreted = false;
      continue;
    }
    anyInterpreted = true;
    hitOpen |= altHit;
  }
  return anyInterpreted;
}

/// Whether `type` is the builtin `Bool`, whose cases are spelled as the bare
/// literals `True` / `False` rather than as inferred members.
static bool isBuiltinBool(PatternMatchBuilder &builder, ASTType type,
                          SMLoc loc) {
  ASTType boolType =
      builder.shared.lookupBuiltinType("Bool", builder.declScope, loc);
  ASTDecl *boolDecl = boolType ? boolType.getDecl(builder.shared) : nullptr;
  return boolDecl && boolDecl == type.getDecl(builder.shared);
}

/// Spell case `ctor` of the enum at `path` as a pattern: `False` for a `Bool`,
/// otherwise an inferred member such as `.some`, which only tests the tag and
/// so is valid whether or not the case carries a payload. A union's case takes
/// its parentheses, with a `_` per payload element: `.eof()`, `.span(_, _)`.
static std::string spellCasePattern(PatternMatchBuilder &builder,
                                    const PatternPath *path,
                                    ArrayRef<TypedAttr> caseNames, size_t ctor,
                                    SMLoc loc) {
  StringRef name = caseNameSpelling(caseNames, ctor);
  if (isBuiltinBool(builder, path->type, loc))
    return name.str();
  if (isUnionType(builder.shared, path->type)) {
    IREmitter emitter = builder.getParamEmitter();
    SyntheticNode node(loc);
    if (ASTType payloadType =
            getCasePayloadType(emitter, path->type, ctor, &node))
      if (auto subpatterns = spellUnionCaseSubpatterns(payloadType))
        return ("." + name + *subpatterns).str();
  }
  return ("." + name).str();
}

/// Spell the part of a product-cell pattern at `path` and below, where
/// `indices` holds the cell's case per dimension: a leaf is its case pattern,
/// a tuple `(a, b)`, and a struct `Type(f=a, g=b)`. The root tuple is spelled
/// bare, since `case a, b:` needs no parentheses.
static void spellProductCell(PatternMatchBuilder &builder,
                             const MatchCoveringSpace &space,
                             ArrayRef<size_t> indices, const PatternPath *path,
                             SMLoc loc, bool parenthesize, raw_ostream &os) {
  for (size_t d = 0; d < space.numDims; ++d) {
    if (space.dims[d].path == path) {
      if (space.dims[d].isOpaque())
        os << "_";
      else
        os << spellCasePattern(builder, path, space.dims[d].caseNames,
                               indices[d], loc);
      return;
    }
  }

  // The children of `path` in dimension order, which is declaration order
  // for both tuple elements and struct fields.
  SmallVector<const PatternPath *, 4> children;
  for (size_t d = 0; d < space.numDims; ++d) {
    const PatternPath *child = space.dims[d].path;
    while (child && child->parent != path)
      child = child->parent;
    if (child && !llvm::is_contained(children, child))
      children.push_back(child);
  }

  bool isStruct =
      !children.empty() && children.front()->kind == PatternPath::StructField;
  if (isStruct)
    os << path->type.getAsString(ASTTypePrinterContext(&builder.shared)) << "(";
  else if (parenthesize)
    os << "(";
  llvm::interleaveComma(children, os, [&](const PatternPath *child) {
    if (child->kind == PatternPath::StructField)
      os << child->fieldName.getValue() << "=";
    spellProductCell(builder, space, indices, child, loc,
                     /*parenthesize=*/true, os);
  });
  if (isStruct || parenthesize)
    os << ")";
}

static std::string spellProductCell(PatternMatchBuilder &builder,
                                    const MatchCoveringSpace &space,
                                    size_t cell, const PatternPath *rootPath,
                                    SMLoc loc) {
  SmallVector<size_t, 4> indices;
  decodeCell(space, cell, indices);
  std::string result;
  llvm::raw_string_ostream os(result);
  spellProductCell(builder, space, indices, rootPath, loc,
                   /*parenthesize=*/false, os);
  return result;
}

} // namespace

void PatternMatchBuilder::spellSubjectPatterns(
    const PatternPath *rootPath, SMLoc loc, SmallVectorImpl<std::string> &out) {
  MatchCoveringSpace *space = createRootCoveringSpace(*this, rootPath, loc);
  if (space->kind == MatchCoveringSpace::Kind::FiniteCtors) {
    for (size_t ctor = 0;
         ctor < space->numCtors && out.size() < kMaxSuggestedCases; ++ctor)
      out.push_back(
          spellCasePattern(*this, rootPath, space->caseNames, ctor, loc));
  } else if (space->kind == MatchCoveringSpace::Kind::Product) {
    for (size_t cell = 0;
         cell < space->numCells && out.size() < kMaxSuggestedCases; ++cell)
      out.push_back(spellProductCell(*this, *space, cell, rootPath, loc));
  }
}

std::string PatternMatchBuilder::formatCaseArms(ArrayRef<std::string> patterns,
                                                size_t caseIndent,
                                                size_t bodyIndent) {
  std::string arms;
  llvm::raw_string_ostream os(arms);
  for (const std::string &pattern : patterns)
    os << "\n"
       << std::string(caseIndent, ' ') << "case " << pattern << ":\n"
       << std::string(bodyIndent, ' ') << "pass";
  return arms;
}

/// Recompute coverage after emission removes a shared leading test. For
/// `(.some, .some)` followed by `(.some, .none)`, clustering the first
/// `.some` leaves `.some` / `.none` residuals that conclude the second value.
void PatternMatchBuilder::markResidualConcludingCase(
    MutableArrayRef<MatchCaseEntry> caseEntries, const PatternPath *rootPath,
    SMLoc matchLoc) {
  MatchCoveringSpace *space =
      createRootCoveringSpace(*this, rootPath, matchLoc);

  for (MatchCaseEntry &entry : caseEntries) {
    entry.isConcluding = false;
    if (entry.alwaysMatches()) {
      entry.isConcluding = true;
      return;
    }
    if (entry.guardExpr)
      continue;
    if (space->kind != MatchCoveringSpace::Kind::FiniteCtors &&
        space->kind != MatchCoveringSpace::Kind::OpenCtors &&
        space->kind != MatchCoveringSpace::Kind::Product &&
        space->kind != MatchCoveringSpace::Kind::LiteralSet)
      continue;

    bool hitOpen = false;
    bool allAltsInterpreted = false;
    if (!coverCommands(*space, entry.commandList, rootPath, allocator, hitOpen,
                       allAltsInterpreted))
      continue;
    if (hitOpen && space->isFullyCovered()) {
      entry.isConcluding = true;
      return;
    }
  }
}

std::string PatternMatchBuilder::checkCaseExhaustivityAndUnreachability(
    MutableArrayRef<MatchCaseEntry> caseEntries, const PatternPath *rootPath,
    SMLoc matchLoc, bool offerMissingCases) {
  // Covering model (see MatchCoveringSpace):
  //   - Closed EnumLike root → FiniteCtors bitset.
  //   - Open EnumLike root → OpenCtors bitset for duplicate detection and
  //     require a catch-all because additional constructors may exist.
  //   - Tuple/struct with finite leaves → flattened Product cell bitset;
  //     non-finite leaves are opaque dimensions.
  //   - Product larger than kMaxProductCells → TooComplex (needs `_`).
  //   - Else LiteralSet: track root Equal spellings for duplicates and require
  //     a catch-all because Int/String/… are open universes.
  //   - Irrefutable unguarded cases close the space.
  //   - Or patterns expand to a union of alternatives; each is covered
  //     independently (guards never shrink the remaining space).
  MatchCoveringSpace *space =
      createRootCoveringSpace(*this, rootPath, matchLoc);

  for (MatchCaseEntry &entry : caseEntries) {
    // Already fully covered → every subsequent case is unreachable.
    if (space->isFullyCovered()) {
      entry.isUnreachable = true;
      emitWarning(entry.patternExpr->getLoc(),
                  "case is unreachable; previous cases cover every "
                  "value of the match subject")
          << entry.patternExpr->getRange();
      continue;
    }

    // Irrefutable unguarded pattern (`_`, bare bind): closes everything.
    if (entry.alwaysMatches()) {
      space->closeAll();
      entry.isConcluding = true;
      continue;
    }

    if (space->kind != MatchCoveringSpace::Kind::FiniteCtors &&
        space->kind != MatchCoveringSpace::Kind::OpenCtors &&
        space->kind != MatchCoveringSpace::Kind::Product &&
        space->kind != MatchCoveringSpace::Kind::LiteralSet)
      continue;

    // A guarded pattern can be unreachable, but cannot cover later cases.
    MatchCoveringSpace guardedSpace = *space;
    SmallVector<bool, 8> guardedCtors;
    SmallVector<bool, 8> guardedCells;
    MatchCoveringSpace *caseSpace = space;
    if (entry.guardExpr) {
      if (space->remaining) {
        guardedCtors.assign(space->remaining,
                            space->remaining + space->numCtors);
        guardedSpace.remaining = guardedCtors.data();
      }
      if (space->cells) {
        guardedCells.assign(space->cells, space->cells + space->numCells);
        guardedSpace.cells = guardedCells.data();
      }
      caseSpace = &guardedSpace;
    }

    bool hitOpen = false;
    bool allAltsInterpreted = false;
    if (!coverCommands(*caseSpace, entry.commandList, rootPath, allocator,
                       hitOpen, allAltsInterpreted))
      continue;

    if (!hitOpen && allAltsInterpreted) {
      entry.isUnreachable = true;
      // Prefer a ctor/literal-specific message for simple root patterns
      // (with optional Bind residuals), but not for Or.
      bool hasOr =
          llvm::any_of(entry.commandList, [](const PatternCommand *cmd) {
            return cmd->kind == PatternCommand::Or;
          });
      if (!hasOr && (space->kind == MatchCoveringSpace::Kind::FiniteCtors ||
                     space->kind == MatchCoveringSpace::Kind::OpenCtors)) {
        if (auto ctor = getRootCtorMatch(entry.commandList, rootPath,
                                         space->caseNames)) {
          emitWarning(entry.patternExpr->getLoc(), "case is unreachable; ")
              << "'" << caseNameSpelling(space->caseNames, *ctor)
              << "' is already covered by a previous case"
              << entry.patternExpr->getRange();
          continue;
        }
      }
      if (!hasOr && space->kind == MatchCoveringSpace::Kind::LiteralSet) {
        if (auto literal =
                getSimpleRootLiteralCoverage(entry.commandList, rootPath)) {
          emitWarning(entry.patternExpr->getLoc(), "case is unreachable; ")
              << "'" << *literal << "' is already covered by a previous case"
              << entry.patternExpr->getRange();
          continue;
        }
      }
      emitWarning(entry.patternExpr->getLoc(),
                  "case is unreachable; previous cases cover all "
                  "values matched by this case")
          << entry.patternExpr->getRange();
    } else if (!entry.guardExpr && hitOpen && space->isFullyCovered()) {
      entry.isConcluding = true;
    }
  }

  if (space->kind == MatchCoveringSpace::Kind::TooComplex) {
    // A catch-all would have closed the space via alwaysMatches().
    emitWarning(matchLoc, "'match' is too complex to check for exhaustivity; "
                          "add a '_' case");
    return {};
  }

  if (space->kind == MatchCoveringSpace::Kind::OpenCtors ||
      space->kind == MatchCoveringSpace::Kind::LiteralSet) {
    emitWarning(matchLoc, "'match' is not exhaustive; add a '_' case");
    if (offerMissingCases)
      return formatCaseArms({"_"}, caseEntries.back().caseIndent,
                            caseEntries.back().bodyIndent);
    return {};
  }

  // Keep warnings readable when a finite subject has many uncovered values.
  SmallVector<std::string, 4> missingNames;
  size_t missingCount = 0;
  if (space->kind == MatchCoveringSpace::Kind::FiniteCtors) {
    for (size_t ctor = 0; ctor < space->numCtors; ++ctor) {
      if (!space->remaining[ctor])
        continue;
      ++missingCount;
      if (missingNames.size() < kMaxSuggestedCases)
        missingNames.push_back(caseNameSpelling(space->caseNames, ctor).str());
    }
  } else if (space->kind == MatchCoveringSpace::Kind::Product) {
    for (size_t cell = 0; cell < space->numCells; ++cell) {
      if (!space->cells[cell])
        continue;
      ++missingCount;
      if (missingNames.size() < kMaxSuggestedCases)
        missingNames.push_back(formatProductWitness(*space, cell));
    }
  }
  if (missingCount == 0)
    return {};

  MojoInflightDiag diag =
      emitWarning(matchLoc, "'match' is not exhaustive; missing case");
  diag << (missingNames.size() == 1 ? " for " : "s for ");
  for (auto [idx, name] : llvm::enumerate(missingNames)) {
    if (idx != 0)
      diag << (idx + 1 != missingNames.size() ||
                       missingCount > missingNames.size()
                   ? ", "
               : missingNames.size() == 2 ? " and "
                                          : ", and ");
    diag << "'" << name << "'";
  }
  if (missingCount > missingNames.size())
    diag << ", and " << missingCount - missingNames.size() << " more";

  if (!offerMissingCases)
    return {};

  // One arm per still-open value, laid out like the arm before it; the
  // parser offers them through its listener as a code action.
  SmallVector<std::string, 4> missingPatterns;
  if (space->kind == MatchCoveringSpace::Kind::FiniteCtors) {
    for (size_t ctor = 0;
         ctor < space->numCtors && missingPatterns.size() < kMaxSuggestedCases;
         ++ctor)
      if (space->remaining[ctor])
        missingPatterns.push_back(spellCasePattern(
            *this, rootPath, space->caseNames, ctor, matchLoc));
  } else if (space->kind == MatchCoveringSpace::Kind::Product) {
    for (size_t cell = 0;
         cell < space->numCells && missingPatterns.size() < kMaxSuggestedCases;
         ++cell)
      if (space->cells[cell])
        missingPatterns.push_back(
            spellProductCell(*this, *space, cell, rootPath, matchLoc));
  }
  const MatchCaseEntry &last = caseEntries.back();
  return formatCaseArms(missingPatterns, last.caseIndent, last.bodyIndent);
}
