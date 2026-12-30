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
// This contains the KGENDialect definition to be included in other files.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_KGENDIALECT_KGENDIALECT_TD
#define KGEN_KGENDIALECT_KGENDIALECT_TD

include "mlir/IR/OpBase.td"

def KGENDialect : Dialect {
  let name = "kgen";

  let summary = "The 'kgen' dialect";
  let description = [{
    This dialect defines the `kgen` dialect, which defines the top level
    and other support operations for kernel generation framework.
  }];

  let cppNamespace = "::M::KGEN";
  let useDefaultAttributePrinterParser = 1;
  let hasConstantMaterializer = 1;

  let dependentDialects = ["MDialect", "InterpreterDialect"];

  let extraClassDeclaration = [{
    /// Parse a type registered to this dialect.
    Type parseType(DialectAsmParser &parser) const override;

    /// Print a type registered to this dialect.
    void printType(Type type, DialectAsmPrinter &os) const override;

    /// Register all KGEN attributes.
    void registerAttributes();
    /// Register all KGEN types.
    void registerTypes();
    /// Inject any external attribute models.
    void injectAttrInterfaces();

    using TypeParseFn = Type (*)(AsmParser &);
    using TypePrintFn = void (*)(AsmPrinter &, Type);
    /// Prints a type whose parameters are parameter expressions.
    using ParamTypePrintFn = void (*)(AsmPrinter &, Type,
                                      M::KGEN::KGENParamPrinter &);

    /// Register a keyword parser. A keyword can only be registered once.
    /// Conflicts are up to dialect users to manage. The only restriction on
    /// which keywords can be registered is that they cannot collide with
    /// builtin MLIR types: `i32`, `index`, etc, which are also identified with
    /// keywords.
    void registerKeywordParser(StringRef keyword, TypeParseFn parse);

    /// Register a keyword parser and printer. The dialect will try to parse
    /// a pretty type indicated by a keyword when parsing a parameter type.
    ///
    /// `paramPrint` is the printer a `KGENParamPrinter` calls.
    void registerPrettyType(StringRef keyword, TypeParseFn parse, mlir::TypeID id,
                            TypePrintFn print,
                            ParamTypePrintFn paramPrint = {});

    /// Register a parameter-aware printer for a type that keeps its dialect
    /// prefix and does not have a pretty keyword.
    void registerParamTypePrinter(mlir::TypeID id, ParamTypePrintFn print);

    /// Register a custom type parser, printer, and parameter-aware printer
    /// using the type's mnemonic.
    template <typename TypeT>
    void registerMnemonicType();

    /// Get the "name" of the type, if it has registered one.
    std::optional<StringRef> getTypeName(mlir::TypeID id);

    /// Register attribute classes whose values are compound parameter
    /// expressions.
    template <typename... AttrTs>
    void registerNonTrivialParamAttrs() {
      (nonTrivialParamAttrs.insert(mlir::TypeID::get<AttrTs>()), ...);
    }

    /// Returns true if `attr` belongs to a registered non-trivial class.
    bool isNonTrivialParamAttr(Attribute attr) const {
      return nonTrivialParamAttrs.contains(attr.getTypeID());
    }

    /// Set the special parser for symbol references.
    void setSymbolTypeParser(
        std::function<FailureOr<Type>(AsmParser &, SymbolRefAttr)> parser) {
      symbolTypeParser = std::move(parser);
    }

    /// Whether a parameter use-def graph built in this context also runs the
    /// checks of the parameter verifier. The compiler driver sets it from
    /// `--run-parameter-verifier` before it parses or compiles.
    bool getRunParameterVerifier() const {
      return runParameterVerifier.load(std::memory_order_relaxed);
    }
    void setRunParameterVerifier(bool run) {
      runParameterVerifier.store(run, std::memory_order_relaxed);
    }

  private:
    /// The map of keyword parsers.
    llvm::StringMap<TypeParseFn> typeParseFns;
    /// A map of pretty type printers.
    DenseMap<mlir::TypeID, TypePrintFn> typePrintFns;
    /// Printers for types whose parameters need the active printer.
    DenseMap<mlir::TypeID, ParamTypePrintFn> paramTypePrintFns;
    /// A map containing the "names" of types.
    DenseMap<mlir::TypeID, StringRef> typeNames;
    DenseSet<mlir::TypeID> nonTrivialParamAttrs;

    /// Function that parses symbol references as types.
    std::function<FailureOr<Type>(AsmParser &, SymbolRefAttr)> symbolTypeParser;

    /// Atomic because compilations on threads that share the context read it.
    std::atomic<bool> runParameterVerifier{
        ::M::KGEN::kVerifyParametersByDefault};

    /// Allow the type pretty printer and parser utilities to access the
    /// pretty functions.
    friend OptionalParseResult parseOptionalKGENType(AsmParser &, Type &);
    friend class KGENParamPrinter;
    friend void printParamName(AsmPrinter &p, StringAttr, bool);
  }];
}

#endif // KGEN_KGENDIALECT_KGENDIALECT_TD
