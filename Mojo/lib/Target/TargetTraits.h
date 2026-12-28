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
// Dependency-light per-target metadata, dispatched by triple via
// `TargetTraitsRegistry`. It lives in the low `Mojo/lib/Target` layer so any
// KGEN component can query a target's metadata without linking the codegen
// layer (`TargetBackend`). A supported target registers a full implementation
// from its own source file; a triple with no registered traits is an error at
// the use site (targets are dropped from a build by omitting their source).
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_TARGET_TARGETTRAITS_H
#define KGEN_TARGET_TARGETTRAITS_H

#include "Mojo/KGENDialect/KGENEnums.h"
#include "Support/ErrorOr.h"
#include "Support/SymbolExport.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace llvm {
class Triple;
class raw_ostream;
template <class C>
struct object_creator;
} // namespace llvm

namespace mlir {
class DialectRegistry;
class MLIRContext;
} // namespace mlir

namespace M::KGEN {

/// Per-target metadata dispatched by triple. Carries only cheap, broadly-useful
/// facts about a target (output-file extensions, accelerator arch tables); the
/// heavy codegen behavior stays on `TargetBackend` and the MLIR-lowering hooks
/// on `TargetLowering`.
class TargetTraits {
public:
  virtual ~TargetTraits() = default;

  /// Short name of the target, e.g. "host".
  virtual llvm::StringRef name() const = 0;
  /// Whether these traits describe `triple`.
  virtual bool matches(const llvm::Triple &triple) const = 0;

  /// Adds any dialects the target's lowering needs to `registry`. Targets
  /// whose IR is entirely upstream KGEN contribute nothing.
  virtual void registerDialects(mlir::DialectRegistry &registry) const {}
  /// Loads those dialects into `ctx` (the preload variant).
  virtual void loadDialects(mlir::MLIRContext *ctx) const {}
  /// Applies the target's settings to a newly created `ctx`, before anything
  /// runs on it. Some settings (allowing unregistered dialects, say) cannot
  /// change once the context is in use, so this is for context creation only,
  /// not for `loadDialects`.
  ///
  /// Every tool that creates its own context applies this hook. `kgen-opt`
  /// drives `MlirOptMain`, whose config carries only
  /// `allowUnregisteredDialects`; that is the one setting a target can rely
  /// on there.
  virtual void configureContext(mlir::MLIRContext *ctx) const {}
  /// Registers the target's passes so tools can run them by name.
  virtual void registerPasses() const {}
  /// Whether the target owns dialect `dialectNamespace`, whose syntax the
  /// compiler cannot parse itself.
  virtual bool implementsDialect(llvm::StringRef dialectNamespace) const {
    return false;
  }
  /// Converts an `__mlir_op` f-string op of an implemented dialect to generic
  /// form. `wrapped` is a `kgen.func` holding the one op in the dialect's own
  /// syntax. Returns false with `error` set on failure.
  virtual bool inlineOpToGeneric(llvm::StringRef wrapped, std::string &out,
                                 std::string &error) const {
    return false;
  }
  /// Appends the linker arguments a host executable built for `accelerator`
  /// needs, e.g. the accelerator's runtime library and its search path. The
  /// same arguments feed `mojo build`'s system link and `mojo run`'s JIT
  /// library resolver, which expands `-Wl,` passthroughs and treats an rpath
  /// directory as a search directory.
  virtual void
  appendHostLinkArgs(llvm::StringRef accelerator,
                     llvm::SmallVectorImpl<std::string> &args) const {}

  /// Resolves `triple` to the concrete traits that describe it, or null if
  /// these do not. The default returns `this` when `matches`; a dispatcher that
  /// owns nested traits overrides this to return one of them.
  /// The registry prefers a resolution that differs from
  /// the traits it queried, so a nested traits object takes precedence over a
  /// direct match.
  virtual const TargetTraits *resolve(const llvm::Triple &triple) const {
    return matches(triple) ? this : nullptr;
  }

  /// Whether this target is a GPU.
  virtual bool isGPU() const { return false; }

  /// Whether this target forces all sliced symbols to be exported, beyond the
  /// GPU-driven `overrideExported` default. Folded into `overrideExported` so
  /// generic driver code need not special-case the target.
  virtual bool forcesExportedSymbols() const { return false; }

  /// Whether the target's emitter accepts only one entry function per
  /// artifact. When true, the offload compiler compiles each offload kernel of
  /// this target on its own instead of bundling them into one module.
  virtual bool requiresPerKernelOffload() const { return false; }

  /// Default target CPU for `triple` when none is given, or empty to use the
  /// generic host/cross-compile fallback.
  virtual llvm::StringRef defaultCPU(const llvm::Triple &triple) const {
    return {};
  }

  /// Whether this target emits a standalone object file for offload kernels.
  /// Targets returning false have their emitted asm/IR file aliased under the
  /// object key instead (e.g. when the object toolchain is host-only).
  virtual bool emitsOffloadObjectFile() const { return true; }

  /// Required address space for a stack allocation on this target, or nullopt
  /// if the target does not constrain it.
  virtual std::optional<unsigned> requiredStackAllocationAddressSpace() const {
    return std::nullopt;
  }

  /// LLVM triple to use for this target's codegen, given `triple`. Defaults to
  /// `triple` unchanged; a target that compiles through a different LLVM triple
  /// normalizes it here.
  virtual std::string codegenTriple(llvm::StringRef triple) const {
    return triple.str();
  }

  /// Bitcode format version this target requires (an LLVM major version), or 0
  /// to use the caller's default. Overrides the caller-selected version.
  virtual unsigned forcedBitcodeVersion() const { return 0; }

  /// File extension for this target's assembly output (e.g. ".s").
  virtual llvm::StringRef getAsmExtension() const = 0;
  /// File extension for this target's LLVM IR output. Each target uses a
  /// distinct spelling so offload kernels from different targets do not
  /// collide in one output directory.
  virtual llvm::StringRef getLLVMExtension() const = 0;
  /// File extension for this target's object output (e.g. ".o").
  virtual llvm::StringRef getObjectExtension() const = 0;

  /// File extension for this target's LLVM bitcode output.
  virtual llvm::StringRef getBitcodeExtension() const = 0;

  /// One emission kind accepted by `--emit` for this target.
  struct EmissionKind {
    llvm::StringRef kind;
    /// What the compiler emits for this kind; link products (exe,
    /// shared-lib) compile to OBJECT, the linking is on the tool.
    EmitAs emitAs;
    llvm::StringRef description;
  };

  /// The emission kinds this target accepts, in display order; `-emit`
  /// validation rejects anything else. Dispatchers return an empty list and
  /// are omitted from the `--help` emission-kind table.
  virtual llvm::ArrayRef<EmissionKind> supportedEmissionKinds() const = 0;

  /// The emission kinds every code-generating target shares. Targets return
  /// this directly or append their own kinds; identical descriptions merge
  /// into one row in the `--help` table.
  MODULAR_CXX_EXPORT static llvm::ArrayRef<EmissionKind> commonEmissionKinds();

  /// Whether this target accepts `kind` as an emission kind. Non-virtual:
  /// derived from `supportedEmissionKinds` so acceptance cannot diverge
  /// from the declared table.
  MODULAR_CXX_EXPORT bool supportsEmissionKind(llvm::StringRef kind) const;

  /// Errors if this target does not accept `kind` as an emission kind,
  /// naming the kinds it does accept. Non-virtual, as above.
  MODULAR_CXX_EXPORT ErrorOrSuccess
  validateEmissionKind(llvm::StringRef kind) const;

  /// The EmitAs this target's `kind` compiles to; errors like
  /// `validateEmissionKind` if the target does not accept `kind`.
  MODULAR_CXX_EXPORT ErrorOr<EmitAs> emitAsForKind(llvm::StringRef kind) const;

  /// The file extension an artifact of `kind` carries. Non-virtual, so a
  /// file's name cannot disagree with its content across the places that
  /// name one.
  MODULAR_CXX_EXPORT llvm::StringRef extensionFor(EmitAs kind) const;

  /// One accelerator architecture accepted by `--target-accelerator`.
  struct AcceleratorArch {
    llvm::StringRef arch;
    llvm::StringRef description;
  };

  /// Title of this target's section in the `--print-supported-accelerators`
  /// table. Targets with no accelerator archs return an empty title and are
  /// omitted from the table.
  virtual llvm::StringRef acceleratorSectionTitle() const { return {}; }
  /// The accelerator archs this target accepts, in display order.
  virtual llvm::ArrayRef<AcceleratorArch> supportedAcceleratorArchs() const {
    return {};
  }

protected:
  /// Check if the specific Target is a base target.
  /// This is needed to gate max only targets for now.
  virtual bool isBaseTarget() const = 0;

private:
  // The registry reads `isBastTarget()` to gate max only targets.
  friend class TargetTraitsRegistry;
};

/// Registry of `TargetTraits`, dispatched by triple. Mirrors
/// `TargetLoweringRegistry` and `TargetBackendRegistry`.
class TargetTraitsRegistry {
public:
  MODULAR_CXX_EXPORT static TargetTraitsRegistry &get();

  /// Registers a traits object, taking ownership.
  MODULAR_CXX_EXPORT void add(std::unique_ptr<TargetTraits> traits);

  /// Registers a traits object a loaded compiler plugin owns. That plugin
  /// stays loaded for as long as the registry lives.
  void addPlugins(const TargetTraits *traits);

  /// Loads the compiler plugins and returns the traits they hand back.
  using PluginLoader = llvm::ArrayRef<const TargetTraits *> (*)();

  /// The registry calls `loader` on its first query and registers each result
  /// as `addPlugins` does. It waits until then because a host such as the
  /// `max._core` Python module sets the plugin search path after its libraries
  /// load.
  void setPluginLoader(PluginLoader loader);

  /// Returns the traits describing `triple`.
  MODULAR_CXX_EXPORT ErrorOr<const TargetTraits *>
  lookup(const llvm::Triple &triple) const;

  /// The registered targets, in registration order. A plugin's target is among
  /// them, so a query that walks them answers the same either way.
  MODULAR_CXX_EXPORT llvm::ArrayRef<const TargetTraits *> targets() const;

  /// The registered targets, one per name. A plugin's target shadows a target
  /// from `add` with the same name. `lookup` gives a plugin's target the same
  /// precedence.
  MODULAR_CXX_EXPORT llvm::SmallVector<const TargetTraits *>
  resolvedTargets() const;

  /// The registered target that implements `dialectNamespace`, or null.
  MODULAR_CXX_EXPORT const TargetTraits *
  traitsForDialect(llvm::StringRef dialectNamespace) const;

  /// Whether `dialectNamespace` is registered in `ctx` or owned by a target.
  MODULAR_CXX_EXPORT bool
  isKnownDialect(mlir::MLIRContext *ctx,
                 llvm::StringRef dialectNamespace) const;

  /// Runs the corresponding hook on every registered target.
  MODULAR_CXX_EXPORT void
  registerAllDialects(mlir::DialectRegistry &registry) const;
  MODULAR_CXX_EXPORT void loadAllDialects(mlir::MLIRContext *ctx) const;
  MODULAR_CXX_EXPORT void configureContext(mlir::MLIRContext *ctx) const;
  MODULAR_CXX_EXPORT void registerAllPasses() const;
  MODULAR_CXX_EXPORT void
  appendHostLinkArgs(llvm::StringRef accelerator,
                     llvm::SmallVectorImpl<std::string> &args) const;

private:
  TargetTraitsRegistry() = default;
  friend struct llvm::object_creator<TargetTraitsRegistry>;

  /// Registers the traits `pluginLoader` returns, on the first call only.
  void loadPlugins() const;

  // `loadPlugins` adds to these from const queries.
  mutable std::vector<const TargetTraits *> allTargets;
  /// The plugins' targets. `allTargets` holds them too.
  mutable std::vector<const TargetTraits *> pluginTargets;
  /// Keeps the owned ones alive. `allTargets` also points into loaded
  /// libraries, which the registry must not delete.
  std::vector<std::unique_ptr<TargetTraits>> ownedTargets;
  PluginLoader pluginLoader = nullptr;
  mutable std::once_flag pluginsLoaded;
};

/// Print one kind-sorted `kind (target, ...) - description` row per distinct
/// (kind, description) pair, for the tools' `--emit` help output.
MODULAR_CXX_EXPORT void printSupportedEmissionKinds(llvm::raw_ostream &os,
                                                    unsigned indent = 2);

/// Whether any registered target accepts `kind` as an emission kind.
MODULAR_CXX_EXPORT bool isKnownEmissionKind(llvm::StringRef kind);

/// The traits listing `arch` among their accelerator archs, or null.
MODULAR_CXX_EXPORT const TargetTraits *
traitsForAcceleratorArch(llvm::StringRef arch);

/// Errors if not `isBastTarget` and MAX is not installed.
MODULAR_CXX_EXPORT ErrorOrSuccess requireMaxForAccelerator(bool isMaxOnly);

/// Same gate for a non-empty `--target-accelerator`.
/// Aborts rather than returns an error.
MODULAR_CXX_EXPORT void
requireMaxForAcceleratorRequest(llvm::StringRef targetAccelerator);

/// Registers `TraitsT` at static-init, e.g.:
///   static RegisterTargetTraits<HostTraits> X;
template <typename TraitsT>
struct RegisterTargetTraits {
  RegisterTargetTraits() {
    TargetTraitsRegistry::get().add(std::make_unique<TraitsT>());
  }
};

} // namespace M::KGEN

#endif // KGEN_TARGET_TARGETTRAITS_H
