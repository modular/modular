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

#ifndef KGEN_MOJOPARSER_TRAITS_H
#define KGEN_MOJOPARSER_TRAITS_H

#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/MojoParser/ASTType.h"
#include "Support/Compiler/Diags.h"
#include "Support/LLVMCompilerForwardDecls.h"

namespace M::KGEN {
class GetWitnessAttr;
} // namespace M::KGEN

namespace M::KGEN::LIT {
class ConformanceASTDecl;
class DeclResolver;
class StructASTDecl;
class SharedState;
class FnTypeGeneratorType;
class ConformanceWitnessASTDecl;

/// Check the trait requirement `member` stands for and install its witness.
/// The first member found unsatisfied checks the rest and reports them all in
/// one error. After that, or after a signature error, the conformance is
/// erroneous and later members fail silently.
LogicalResult verifyConformanceMember(ConformanceWitnessASTDecl &member);

/// Resolve only the witness named `witnessName`. Tables without member decls
/// (closure wrappers, bytecode) are complete once the conformance itself is
/// body resolved.
LogicalResult resolveConformanceMember(ConformanceASTDecl &conformanceDecl,
                                       StringAttr witnessName);

/// Synthesize in `structDecl` the wrapper `wrapperName` that forwards to the
/// default body of the method `name` in `traitSymbol`, for a conformance table
/// built without conformance member resolution. Returns the requirement's
/// witness name and the wrapper, or a null wrapper on failure.
std::pair<StringAttr, FnOp>
synthesizeDefaultTraitMethod(StructASTDecl &structDecl,
                             TraitSymbolAttr traitSymbol, StringAttr name,
                             StringRef wrapperName);

/// Canonicalize the list of symbols that form a trait composition.
void canonicalizeTraitCompositionSymbols(
    SharedState &shared, SmallVectorImpl<TraitSymbolAttr> &symbols);

/// Canonicalize the list of symbols that form a trait composition, but also
/// take constraints into account, `symbolConstraints` maps each symbol in the
/// provided `symbols` vector to its constraints.
SmallVector<ConstraintAttr> canonicalizeTraitSymbolsAndConstraints(
    SharedState &shared, SmallVectorImpl<TraitSymbolAttr> &symbols,
    const DenseMap<TraitSymbolAttr, ConstraintAttr> &symbolConstraints);

/// Reduce the list of trait composition symbols to the minimal set of symbols
/// that still implies the original trait composition.
SmallVector<TraitSymbolAttr>
reduceTraitCompositionSymbols(SharedState &shared,
                              ArrayRef<TraitSymbolAttr> symbols);

/// Return the universal parametric closure trait symbol of a trait composition,
/// or null if `trait` is null or contains no such symbol.
///
/// FIXME: what if there are multiple closure traits? We need to be more clever
/// to line them up.
TraitSymbolAttr extractClosureSymbol(SharedState &shared, TraitType trait);

// TODO: we need a proper design to support this correctly.
LogicalResult checkAtMostOneClosureTrait(SharedState &shared,
                                         ArrayRef<TraitSymbolAttr> symbols,
                                         SMLoc loc, SourceRange range = {});

/// Given a type expression and a scope-level assumption set, compute the
/// effective trait bound implied by any `conforms_to(type, Trait)` clauses.
TraitType getTraitBoundFromAssumptions(TypedAttr typeAttr, SharedState &shared,
                                       TypedAttr assumptions);

/// Fuse one or more constraints on the same symbol into a single constraint. A
/// single constraint is returned unchanged; multiple constraints are conjoined
/// -- their propositions are combined with `and` and their locations are fused
/// into a `FusedLoc`. The user message is dropped when fusing more than one,
/// since no single message describes a conjunction (see the definition for why
/// that drop is unobservable today).
ConstraintAttr fuseConstraints(SharedState &shared,
                               ArrayRef<ConstraintAttr> constraints);

/// Merge two meta-type values `typeA` and `typeB` into a single meta-type whose
/// trait bound is the common (intersection) bound of the two inputs.
/// Assumption: TypeA and TypeB must be the first level meta type, i.e., either
/// a trait type or a struct meta type.
Type mergeTwoMetaTypeBounds(SharedState &shared, ASTType typeA, ASTType typeB);

FnTypeGeneratorType specializeSignature(FnTypeGeneratorType traitFnSignature,
                                        ASTType newSelfType,
                                        DeclResolver &declResolver);

/// Emit a GetWitnessAttr that fetches a unique trait requirement if a type
/// conforms to it. The entry must be unique (non-overloaded) within the trait.
/// The GetWitnessAttr may be immediately evaluated if the type-value was
/// already resolved. If the type does not conform to the trait, returns an
/// empty TypedAttr.
FailureOr<TypedAttr>
getUniqueWitnessForTypeIfConforms(SharedState &shared, ASTType type,
                                  TraitType trait, StringRef entryName,
                                  TypedAttr callerAssumptions, SMLoc errorLoc);

/// Populate a ParameterEvaluator with the bindings from a trait symbol. Returns
/// std::nullopt if the trait symbol has no param values (the common case before
/// we expose parametric trait support to users).
std::optional<ParameterEvaluator>
populateTraitBindingEvaluator(TraitSymbolAttr traitSymbol, SharedState &shared);

/// Populate a ParameterEvaluator with the parameters `structType` binds on
/// `structDecl`. Parameters left unbound by `structType` get no binding.
ParameterEvaluator populateStructBindingEvaluator(StructDeclOp structDecl,
                                                  ASTType structType,
                                                  SharedState &shared);
} // namespace M::KGEN::LIT

#endif // KGEN_MOJOPARSER_TRAITS_H
