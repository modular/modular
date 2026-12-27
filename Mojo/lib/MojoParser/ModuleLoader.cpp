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

#include "Mojo/MojoParser/ModuleLoader.h"

#include "ClosureEmitter.h"
#include "ModuleStore.h"

#include "Mojo/DepGraphDialect/DepGraphAnalysis.h"
#include "Mojo/DepGraphDialect/DepGraphDialect.h"
#include "Mojo/DepGraphDialect/DepGraphOps.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/DeclResolver.h"
#include "Mojo/MojoParser/Lexer.h"
#include "Mojo/MojoParser/PrecompiledPackageCache.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Mojo/Support/Configuration.h"
#include "Mojo/Support/MojoPrecompiledFile.h"
#include "Mojo/ToolCommon/CompilationOptions.h"
#include "Support/Filesystem/Paths.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"

#define DEBUG_TYPE "mojo-module-loader"

using namespace M;
using namespace M::KGEN;
using namespace M::KGEN::LIT;

//===----------------------------------------------------------------------===//
// ModuleSpec
//===----------------------------------------------------------------------===//

std::optional<ModuleSpec>
ModuleSpec::classify(const std::filesystem::path &path,
                     llvm::StringRef moduleName) {
  // For directory-based module filtering, we must have an exact match.
  if (auto name = path.filename().string();
      moduleName.empty() || name == moduleName) {
    if (Filesystem::isMojoSourcePackagePath(path))
      return ModuleSpec{name, path, ModuleSpec::Kind::SourcePackage};

    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec)
      return ModuleSpec{name, path, ModuleSpec::Kind::SourceDir};
  }

  // For file-based module filtering, the name must match the filename's stem
  // (i.e., without the final extension).
  if (auto stem = path.filename().stem().string();
      moduleName.empty() || stem == moduleName) {
    if (Filesystem::isMojoBinaryPackagePath(path))
      return ModuleSpec{stem, path, ModuleSpec::Kind::Precompiled};

    if (Filesystem::isMojoSourceFile(path))
      return ModuleSpec{stem, path, ModuleSpec::Kind::SourceModule};
  }

  return std::nullopt;
}

std::string ModuleSpec::canonicalPath() const {
  std::error_code ec;
  std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
  return (ec ? path.lexically_normal() : canonical).string();
}

//===----------------------------------------------------------------------===//
// ImportPath
//===----------------------------------------------------------------------===//

ImportPathAttr ImportPath::toAttr(MLIRContext *ctx) const {
  return ImportPathAttr::get(ctx, relativeLevel, components);
}

ImportPath ImportPath::fromAttr(ImportPathAttr attr) {
  ImportPath path;
  path.relativeLevel = attr.getRelativeLevel();
  for (StringAttr component : attr.getComponents())
    path.components.push_back(component.getValue());
  return path;
}

//===----------------------------------------------------------------------===//
// ModuleLoader
//===----------------------------------------------------------------------===//

/// Collect the import paths configured in the Mojo config, used when no search
/// paths were given explicitly.
static void collectDefaultImportPaths(SmallVector<std::string> &paths) {
  ErrorOr<MojoConfig> cfg = MojoConfig::open();
  if (failed(cfg)) {
    LLVM_DEBUG(llvm::dbgs()
               << "failed to open config: " << cfg.getError() << "\n");
    return;
  }

  // Add any paths specified in the config.
  SmallVector<StringRef> importPaths;
  cfg->getParserImportPaths(importPaths);
  LLVM_DEBUG(llvm::dbgs() << "Using import paths: "
                          << llvm::join(importPaths, ",") << "\n");

  for (StringRef path : importPaths)
    paths.push_back(path.str());
}

ModuleLoader::ModuleLoader(SharedState &shared)
    : SharedStateUser(shared), store(std::make_unique<ModuleStore>()) {
  const FrontendOptions &options = shared.frontendOptions;
  if (!options.searchPaths.empty()) {
    SmallVector<StringRef> paths;
    StringRef(options.searchPaths)
        .split(paths, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
    llvm::append_range(autoImportDirs, paths);
  } else {
    collectDefaultImportPaths(autoImportDirs);
  }
  llvm::append_range(autoImportDirs, options.extraSearchPaths);
}

ModuleLoader::~ModuleLoader() = default;

std::optional<ModuleSpec>
ModuleLoader::resolveModulePath(StringRef moduleName, StringRef includeDir,
                                bool ignorePrebuilt,
                                bool isInsideSourcePackage) {
  // Find a path in `includeDir` that is an importable mojo construct matching
  // `moduleName`
  std::error_code ec;
  auto iter = std::filesystem::directory_iterator(includeDir.str(), ec);
  if (ec)
    return std::nullopt;

  // Gets the name of the file or directory in a case sensitive way. On non-case
  // sensitive systems we cannot just do `path / moduleName` since the
  // constructed path will not adhere to case sensitivity.
  std::optional<ModuleSpec> bestMatch;
  for (const auto &entry : iter) {
    if (auto moduleSpec = ModuleSpec::classify(entry.path(), moduleName)) {
      // A package can't legitimately nest a precompiled copy of itself or its
      // own submodules, so this ignores every `.mojoc` candidate when
      // resolving from within a package's own directory, unlike the
      // top-level `-I` search where `.mojoc`-before-`.mojo` precedence still
      // applies to genuine collisions.
      if (moduleSpec->isPrecompiled() &&
          (ignorePrebuilt || isInsideSourcePackage))
        continue;
      if (!bestMatch || moduleSpec->takesImportPrecedence(*bestMatch))
        bestMatch = moduleSpec;
    }
  }

  return bestMatch;
}

std::optional<ModuleSpec>
ModuleLoader::resolveModulePath(StringRef moduleName,
                                const std::filesystem::path &workingDir) {
  // A closed (non-directory) candidate in the earliest directory wins
  // outright. Plain directories are namespace portions: they only name the
  // namespace when no closed candidate exists anywhere on the path, and the
  // returned spec records just the first portion; submodule resolution
  // re-derives the full portion set from the spec's namespace components.
  std::optional<ModuleSpec> result;
  std::optional<ModuleSpec> firstPortion;
  traverseImportDirectories(workingDir, [&](StringRef dir) {
    // Don't try to resolve modules that reside within a package.
    if (Filesystem::isMojoSourcePackagePath(dir.str())) {
      // TODO: It'd be nice to emit a list of potential modules that the
      // name might correspond with if it did resolve to one inside of this
      // package.
      return WalkResult::advance();
    }
    std::optional<ModuleSpec> candidate =
        resolveModulePath(moduleName, dir, shared.arePrebuiltPackagesDisabled(),
                          /*isInsideSourcePackage=*/false);
    if (!candidate)
      return WalkResult::advance();
    if (candidate->kind != ModuleSpec::Kind::SourceDir) {
      result = candidate;
      return WalkResult::interrupt();
    }
    if (!firstPortion) {
      firstPortion = std::move(candidate);
      firstPortion->namespaceComponents.push_back(moduleName.str());
    }
    return WalkResult::advance();
  });

  return result ? result : firstPortion;
}

SmallVector<std::string> ModuleLoader::collectNamespacePortions(
    const ModuleSpec &parentSpec, const std::filesystem::path &workingDir) {
  assert(parentSpec.isNamespace() && "expected a namespace spec");
  SmallVector<std::string> portions;
  llvm::StringSet<> seenPortions;
  traverseImportDirectories(workingDir, [&](StringRef dir) {
    if (Filesystem::isMojoSourcePackagePath(dir.str()))
      return WalkResult::advance();
    std::filesystem::path portion(dir.str());
    for (const std::string &component : parentSpec.namespaceComponents) {
      std::error_code ec;
      auto iter = std::filesystem::directory_iterator(portion, ec);
      if (ec)
        return WalkResult::advance();
      // Only a plain directory contributes a portion; a source package (or
      // any other kind) owning this name is closed and resolves by itself.
      std::optional<std::filesystem::path> child;
      for (const auto &entry : iter) {
        if (auto spec = ModuleSpec::classify(entry.path(), component);
            spec && spec->kind == ModuleSpec::Kind::SourceDir) {
          child = entry.path();
          break;
        }
      }
      if (!child)
        return WalkResult::advance();
      portion = std::move(*child);
    }
    // Deduplicate: the working directory may coincide with an include
    // directory, and a duplicate portion must not fake an ambiguity.
    std::error_code ec;
    std::filesystem::path canonical =
        std::filesystem::weakly_canonical(portion, ec);
    std::string key = (ec ? portion.lexically_normal() : canonical).string();
    if (seenPortions.insert(key).second)
      portions.push_back(portion.string());
    return WalkResult::advance();
  });
  return portions;
}

SmallVector<ModuleSpec> ModuleLoader::resolveNamespaceSubModule(
    StringRef moduleName, const ModuleSpec &parentSpec,
    const std::filesystem::path &workingDir) {
  // Per portion, in-directory precedence picks one candidate. Across
  // portions, closed candidates win over directory candidates (plain
  // directories carry no marker, so a stray non-Mojo directory must not
  // shadow a real module), and directory candidates merge into a single
  // nested namespace. Every closed candidate is returned: more than one is
  // an ambiguity for the caller to report.
  SmallVector<ModuleSpec> closed;
  std::optional<ModuleSpec> firstDir;
  for (const std::string &portion :
       collectNamespacePortions(parentSpec, workingDir)) {
    std::optional<ModuleSpec> candidate = resolveModulePath(
        moduleName, portion, shared.arePrebuiltPackagesDisabled(),
        /*isInsideSourcePackage=*/false);
    if (!candidate)
      continue;
    if (candidate->kind == ModuleSpec::Kind::SourceDir) {
      if (!firstDir)
        firstDir = std::move(candidate);
      continue;
    }
    closed.push_back(std::move(*candidate));
  }
  if (!closed.empty())
    return closed;

  if (!firstDir)
    return {};
  firstDir->namespaceComponents = parentSpec.namespaceComponents;
  firstDir->namespaceComponents.push_back(moduleName.str());
  return {std::move(*firstDir)};
}

/// Walks `dir` up to the top-most directory that is not a source package.
static std::filesystem::path outsideSourcePackages(std::filesystem::path dir) {
  while (Filesystem::isMojoSourcePackagePath(dir))
    dir = dir.parent_path();
  return dir;
}

/// Return the directory to use as the "working directory" for relative-ish
/// module lookup. This is the directory containing the given buffer's file,
/// walked up past any enclosing packages, falling back to the process's
/// working directory when the buffer identifier has no existing parent
/// directory. Returns an empty path if no absolute directory could be
/// derived.
static std::filesystem::path
deriveWorkingDirectory(const llvm::SourceMgr &sourceMgr,
                       unsigned importBufferFileId) {
  if (!importBufferFileId)
    return {};

  // The buffer identifier usually names a real file, but REPL and LSP
  // docstring code-block wrapper buffers have synthetic names formed by
  // suffixing the real path (e.g. "foo.mojo wrapper_at(42)"). The identifier
  // itself need not exist - only its parent directory does, which for wrapper
  // buffers is the real file's directory. Identifiers with no usable parent
  // (relative compile inputs, "<stdin>", REPL cells) fall back to the
  // process's working directory.
  std::optional<std::filesystem::path> path;
  if (auto *importBuffer = sourceMgr.getMemoryBuffer(importBufferFileId)) {
    std::filesystem::path identifier(importBuffer->getBufferIdentifier().str());
    if (identifier.has_parent_path() &&
        llvm::sys::fs::exists(identifier.parent_path().string()))
      path = std::move(identifier);
  }

  bool pathFromBuffer = path.has_value();

  // An empty relative path absolutizes to the process's working directory.
  SmallString<256> absolute(path.value_or("").string());
  if (llvm::sys::fs::make_absolute(absolute))
    return {};
  path = absolute.str().str();

  // The buffer's identifier names a file path - real, or a synthetic wrapper
  // name in an existing directory - so step up to its containing directory.
  // The process-CWD fallback is already the directory to search.
  if (pathFromBuffer)
    path = path->parent_path();
  return outsideSourcePackages(std::move(*path));
}

std::filesystem::path
ModuleLoader::workingDirectoryFor(unsigned importBufferFileId) const {
  if (!importBufferFileId)
    return {};
  const llvm::SourceMgr &sourceMgr = shared.getSourceMgr();
  return deriveWorkingDirectory(sourceMgr, sourceMgr.getMainFileID());
}

void ModuleLoader::traverseImportDirectories(
    const std::filesystem::path &workingDir,
    function_ref<WalkResult(StringRef)> callback) const {
  // Python has lots of magic rules surrounding how modules get resolved. For
  // now, we search the auto-import directories, the working directory, and the
  // source manager's include directories, in that order.
  // Check the auto import directories.
  for (auto &rawPath : autoImportDirs) {
    if (callback(rawPath).wasInterrupted())
      return;
  }

  // Check the working directory: the entry point's directory, the same for
  // every import site. No import site sees its own file's directory, meaning
  // that resolution is stable and cannot depend on which file triggered it.
  if (!workingDir.empty() && callback(workingDir.string()).wasInterrupted())
    return;

  // Check the include directories.
  for (StringRef includeDir : shared.getSourceMgr().getIncludeDirs()) {
    if (callback(includeDir).wasInterrupted())
      return;
  }
}

//===----------------------------------------------------------------------===//
// Origins
//===----------------------------------------------------------------------===//

static std::string mountPathFor(StringRef boundName, ASTDecl &parentDecl) {
  std::string mount;
  if (SymbolRefAttr parent = parentDecl.getSymbolRef()) {
    mount = parent.getRootReference().str();
    for (FlatSymbolRefAttr nested : parent.getNestedReferences())
      mount += ("." + nested.getValue()).str();
    mount += ".";
  }
  mount += boundName;
  return mount;
}

/// Warn that the import bound as 'mount' at 'loc' names an entity already bound
/// under another name. Reported lazily from the lookup.
static void warnAliasedBinding(const ModuleLoader &loader, SMLoc loc,
                               StringRef mount, const ModuleOrigin &origin,
                               bool isModule) {
  StringRef noun = isModule ? "module" : "package";
  MojoInflightDiag diag = loader.emitWarning(
      loc, "'" + mount + "' and '" + origin.canonicalMount +
               "' name the same " + noun +
               "; remove the duplicate import root or file that "
               "reaches it twice");
  // Whichever name has already been bound is the canonical one and decides how
  // the contents are reported to users; point to that.
  SMLoc canonicalLoc = origin.canonicalBinding->importLoc;
  if (canonicalLoc.isValid()) {
    diag.attachNote(canonicalLoc)
        << "'" << origin.canonicalMount
        << "' is the name used in error messages and debug info";
  }
}

bool ModuleLoader::wouldAliasExistingBinding(const ModuleSpec &spec,
                                             StringRef name,
                                             ASTDecl &parentDecl) const {
  if (!spec.isSourceModule() && !spec.isSourcePackage() &&
      !spec.isPrecompiled())
    return false;

  auto it = store->originsByCanonicalPath.find(spec.canonicalPath());
  return it != store->originsByCanonicalPath.end() &&
         it->second->canonicalBinding &&
         it->second->canonicalMount != mountPathFor(name, parentDecl);
}

BindingSpec ModuleLoader::resolveModuleBinding(const ModuleSpec &spec,
                                               StringAttr name,
                                               ModuleState &parentState,
                                               SMLoc importLoc) {
  BindingSpec binding;
  binding.name = name;
  // A namespace is several directories under different import roots, so there
  // is no single entity for it to own, and so never aliases.
  if (!spec.isSourceModule() && !spec.isSourcePackage() &&
      !spec.isPrecompiled())
    return binding;

  binding.mount = mountPathFor(name.getValue(), *parentState.decl);

  std::string canonicalPath = spec.canonicalPath();
  auto it = store->originsByCanonicalPath.find(canonicalPath);
  if (it == store->originsByCanonicalPath.end()) {
    store->originAllocations.push_back(
        std::make_unique<ModuleOrigin>(std::move(canonicalPath)));
    binding.origin = store->originAllocations.back().get();
    store->originsByCanonicalPath[binding.origin->canonicalPath] =
        binding.origin;
    return binding;
  }

  binding.origin = it->second;
  // A second name for the one entity aliases the binding that already names it.
  if (binding.origin->canonicalMount != binding.mount &&
      binding.origin->canonicalBinding) {
    binding.aliasOf = binding.origin->canonicalBinding;
    parentState.nestedModules.insert({name, binding.aliasOf});
    // Only when actually resolving an import to this binding do we warn.
    if (importLoc.isValid()) {
      warnAliasedBinding(*this, importLoc, binding.mount, *binding.origin,
                         spec.isSourceModule());
    }
  }
  return binding;
}

ArrayRef<std::unique_ptr<ModuleOrigin>> ModuleLoader::getOrigins() const {
  return store->originAllocations;
}

//===----------------------------------------------------------------------===//
// Module states
//===----------------------------------------------------------------------===//

void ModuleLoader::initializeTopLevel(TopLevelModuleASTDecl &topLevelDecl) {
  store->topLevelModuleState = std::make_unique<ModuleState>(&topLevelDecl);
  ModuleState &state = *store->topLevelModuleState;
  store->moduleStates[&topLevelDecl] = &state;
  store->packageStates[nullptr] = &state;
}

ModuleState &ModuleLoader::getTopLevelState() const {
  assert(store->topLevelModuleState && "loader has not been initialized");
  return *store->topLevelModuleState;
}

LogicalResult
ModuleLoader::bindPrecompiledPackage(ModuleState &packageState,
                                     ArrayRef<StringRef> importPath) {
  assert(!importPath.empty() && "expected the package's output name");
  ArrayRef<StringRef> namespacePath = importPath.drop_back();
  cast<PackageASTDecl>(packageState.decl)
      ->setNamespaceComponents(namespacePath);
  // Search what the package's own imports will, but no buffer is loaded yet to
  // derive the working directory from; derive it from the package instead,
  // as from any of its files.
  SmallString<256> packageDir(packageState.spec->path.string());
  std::filesystem::path workingDir;
  if (!llvm::sys::fs::make_absolute(packageDir))
    workingDir = outsideSourcePackages(packageDir.str().str());
  ModuleState *scope = &getTopLevelState();
  std::vector<std::string> components;
  for (StringRef component : namespacePath) {
    components.push_back(component.str());
    auto name = StringAttr::get(getContext(), component);
    ModuleState *child = scope->nestedModules.lookup(name);
    // A namespace sharing the package's source directory name is shadowed by
    // the package while parsing, so the path can't be spelled until then.
    if (child == &packageState)
      return success();
    std::optional<ModuleSpec> spec;
    if (child) {
      spec = child->spec;
    } else if (scope == &getTopLevelState()) {
      spec = resolveModulePath(component, workingDir);
    } else {
      // Several candidates are closed ones, none of them a namespace.
      SmallVector<ModuleSpec> candidates =
          resolveNamespaceSubModule(component, *scope->spec, workingDir);
      if (!candidates.empty())
        spec = std::move(candidates.front());
    }
    // The namespace may be getting its first package, so no import root need
    // have a directory for it yet. With none, it has no portion to record as
    // its path.
    if (!child && !spec) {
      spec = ModuleSpec{component.str(), /*path=*/{},
                        ModuleSpec::Kind::SourceDir, components};
    }
    if (!spec || !spec->isNamespace()) {
      std::string found = spec && !spec->path.empty()
                              ? " names '" + spec->path.string() + "'"
                              : std::string(" is");
      return emitError(
          cast<PackageASTDecl>(packageState.decl)->getOp().getLoc(),
          "cannot precompile into namespace '" +
              llvm::join(namespacePath, ".") + "': '" +
              llvm::join(components, ".") + "'" + found + ", not a namespace");
    }
    if (!child)
      child = &createPackageState(*spec, *scope, /*importLoc=*/{});
    scope = child;
  }

  // An invalid import location: nothing asked for this second name, so the
  // alias it makes goes unreported.
  (void)resolveModuleBinding(*packageState.spec,
                             StringAttr::get(getContext(), importPath.back()),
                             *scope, /*importLoc=*/{});
  return success();
}

ModuleState *ModuleLoader::lookupState(ASTDecl *decl) const {
  return store->moduleStates.lookup(decl);
}

ModuleState *ModuleLoader::lookupPackageState(PackageOp packageOp) const {
  return store->packageStates.lookup(packageOp);
}

void ModuleLoader::setState(ModuleASTDecl &decl, ModuleState &state,
                            const BindingSpec *binding) {
  store->moduleStates[&decl] = &state;
  if (!binding)
    return;

  state.origin = binding->origin;
  // First binding wins, so a state created for an origin something else
  // already names - a rebinding under the same name - shares it without
  // claiming it.
  if (binding->origin && !binding->origin->canonicalBinding) {
    binding->origin->canonicalBinding = &state;
    binding->origin->canonicalMount = binding->mount;
  }
}

void ModuleLoader::setPackageState(PackageOp packageOp, ModuleState &state) {
  store->packageStates[packageOp] = &state;
}

void ModuleLoader::eraseState(ASTDecl *decl) {
  store->moduleStates.erase(decl);
}

//===----------------------------------------------------------------------===//
// Importing
//===----------------------------------------------------------------------===//

ModuleASTDecl &ModuleLoader::importModule(const SharedState::ImportPath &path,
                                          PackageOp currentPackage,
                                          llvm::SMLoc loc, ASTDecl *importer) {
  ModuleState *moduleState = lookupPackageState(currentPackage);
  assert(moduleState && "unexpected package without a module state");
  ModuleASTDecl &module = *importModuleState(path, moduleState->decl, loc).decl;
  recordModuleImportDepEdges(importer, module);
  return module;
}

ModuleState &
ModuleLoader::importModuleState(const SharedState::ImportPath &path,
                                ASTDecl *context, llvm::SMLoc loc,
                                bool isImplicit) {
  CompilerTimeTraceScope fullTimeScope("importModule",
                                       [&] { return path.toDottedString(); });

  // TODO: The terms "relative" and "submodule" are being stretched quite far
  // here. We're invoking "sub" on any trivial path ("std") and "relative" on
  // anything else.
  ModuleState &state =
      (path.components.size() > 1 || path.relativeLevel)
          ? importRelativeModuleState(path, context, loc)
          : importSubModuleState(path.components.front(),
                                 &shared.getTopLevelDecl(), loc, loc);

  // An implicit import gets no import location, so its diagnostics aren't
  // threaded through to the user file that triggered the implicit import. Clear
  // any location a nested resolution may already have set.
  if (isImplicit) {
    state.isImplicitImport = true;
    state.importLoc = SMLoc();
  }

  return state;
}

ModuleState &ModuleLoader::importSubModuleState(StringRef name,
                                                ASTDecl *parentDecl,
                                                llvm::SMLoc loc,
                                                llvm::SMLoc identifierLoc) {
  // emitErrors=true never returns null: on any failure it produces (and
  // returns) an error module state.
  return *importSubModuleStateImpl(name, parentDecl, loc, identifierLoc,
                                   /*emitErrors=*/true);
}

ModuleState *
ModuleLoader::lookupModuleCache(StringRef name, ASTDecl *parentDecl,
                                ModuleState *parentState, llvm::SMLoc loc,
                                llvm::SMLoc identifierLoc, bool emitErrors) {
  auto declNameAttr = StringAttr::get(getContext(), name);
  auto it = parentState->nestedModules.find(declNameAttr);
  if (it == parentState->nestedModules.end())
    return nullptr;

  ModuleState *state = it->second;

  // A standalone module importing its own bare name can only ever cache-hit
  // itself: the module is registered under its name at creation, so nothing
  // else can be found. Reject it conservatively so the choice of meaning stays
  // open.
  // A self-import inside a package names the enclosing package (a PackageOp)
  // and is unaffected, as are package-qualified imports of the module through
  // its own package.
  auto isSelfImport = [&](ModuleState *state) {
    if (parentDecl != &shared.getTopLevelDecl())
      return false;
    if (!isa<FileModuleASTDecl>(state->decl))
      return false;
    unsigned importerBufferId = getSourceMgr().FindBufferContainingLoc(loc);
    if (!importerBufferId)
      return false;
    // The importer's module is necessarily materialized, so a deferred target
    // (invalid decl loc) cannot be the importer itself.
    unsigned targetBufferId =
        getSourceMgr().FindBufferContainingLoc(state->decl->getLoc());
    if (targetBufferId && importerBufferId == targetBufferId)
      return true;
    // Imports written in a REPL/LSP docstring wrapper buffer are still
    // self-imports of the module they wrap.
    std::optional<StringRef> wrapped =
        shared.getWrappedSourcePath(importerBufferId);
    std::optional<std::string> sourcePath = state->sourcePath();
    return wrapped && sourcePath && *wrapped == *sourcePath;
  };

  if (isSelfImport(state)) {
    if (!emitErrors)
      return state;
    return &createErrorModuleState(
        identifierLoc, declNameAttr, *parentState->decl,
        "module '" + name + "' cannot import itself");
  }

  // Memoize the "imported from" location; the first resolution wins.
  if (!state->importLoc.isValid() && !state->isImplicitImport)
    state->importLoc = loc;

  return state;
}

/// Stdlib subpackages relocated to the `max` package. Entries are added or
/// removed as the stdlib restructuring for the compiler OSS release shapes up
/// in MSTDL-2788.
static constexpr StringLiteral kMovedStdlibSubpackages[] = {"runtime", "gpu",
                                                            "algorithm"};

/// Attached to import failures under those subpackages.
static constexpr StringLiteral kMovedStdlibNote =
    "many stdlib items recently moved to the `max` package, try `from "
    "max.<module>`";

ModuleState *ModuleLoader::importSubModuleStateImpl(StringRef name,
                                                    ASTDecl *parentDecl,
                                                    llvm::SMLoc loc,
                                                    llvm::SMLoc identifierLoc,
                                                    bool emitErrors) {
  // Grab the parent module state.
  ModuleState *parentState = lookupState(parentDecl);
  assert(parentState && "parent decl must have a module state");
  auto declNameAttr = StringAttr::get(getContext(), name);

  // Don't cascade diagnostics through an already-erroneous parent; propagate
  // its state silently.
  if (parentState->decl && parentState->decl->isErroneous())
    return parentState;

  // Check to see if we've already imported this module.
  if (ModuleState *state = lookupModuleCache(name, parentDecl, parentState, loc,
                                             identifierLoc, emitErrors)) {
    return state;
  }

  // On a genuine "no such submodule": null when probing (emitErrors=false), or
  // an error module state with the given message when importing (true).
  auto notFound = [&](const Twine &message) -> ModuleState * {
    if (!emitErrors)
      return nullptr;
    return &createErrorModuleState(identifierLoc, declNameAttr,
                                   *parentState->decl, message);
  };

  // As `notFound`, for a module missing under `std`: a subpackage that moved to
  // the `max` package also gets a migration note.
  auto notFoundModule = [&]() -> ModuleState * {
    if (!emitErrors)
      return nullptr;
    bool movedToMax =
        parentState->decl->getParentDecl() == &shared.getTopLevelDecl() &&
        parentState->spec && parentState->spec->name == "std" &&
        llvm::is_contained(kMovedStdlibSubpackages, name);
    return &createErrorModuleState(
        identifierLoc, declNameAttr, *parentState->decl,
        "unable to locate module '" + name + "'",
        movedToMax ? Twine(kMovedStdlibNote) : Twine());
  };

  // Resolve the parent's body so that any lazily-materialized children (e.g.
  // from binary packages, or deferred source siblings) are registered in
  // nestedModules before we fall through to filesystem resolution.
  if (failed(getDeclResolver().resolveBody(*parentDecl, loc)))
    return notFound("failed to resolve parent package body");

  // Check the cache again after body resolution
  if (ModuleState *state = lookupModuleCache(name, parentDecl, parentState, loc,
                                             identifierLoc, emitErrors)) {
    return state;
  }

  // Resolve the path for this module.
  std::optional<ModuleSpec> modulePath;
  if (parentState->decl != &shared.getTopLevelDecl()) {
    if (parentState->spec && parentState->spec->isNamespace()) {
      // A plain directory from the import path is a namespace: one dotted
      // name may span several roots, so search every portion visible from
      // this import site rather than the single directory the name first
      // resolved through.
      SmallVector<ModuleSpec> candidates = resolveNamespaceSubModule(
          name, *parentState->spec,
          workingDirectoryFor(getSourceMgr().FindBufferContainingLoc(loc)));
      if (candidates.size() > 1) {
        std::string paths;
        for (const ModuleSpec &candidate : candidates) {
          if (!paths.empty())
            paths += ", ";
          paths += "'" + candidate.path.string() + "'";
        }
        return notFound("ambiguous import '" + name + "': found " + paths);
      }
      if (!candidates.empty())
        modulePath = std::move(candidates.front());
    } else if (parentState->sourcePath()) {
      modulePath = resolveModulePath(name, *parentState->sourcePath(),
                                     shared.arePrebuiltPackagesDisabled(),
                                     parentState->spec->isSourcePackage());
    } else {
      return notFoundModule();
    }
  } else {
    // Otherwise, go through the normal import path.
    modulePath = resolveModulePath(
        name, workingDirectoryFor(getSourceMgr().FindBufferContainingLoc(loc)));
  }

  if (!modulePath)
    return notFoundModule();

  // A name that previously failed to resolve through this scope now resolves
  // successfully, so remove the stale error declaration before adding the
  // fresh binding.
  if (parentState->failedImports) {
    auto failedIt = parentState->failedImports->find(declNameAttr);
    if (failedIt != parentState->failedImports->end()) {
      shared.declResolver->eraseDecl(*failedIt->second->decl);
      parentState->failedImports->erase(failedIt);
    }
  }

  // If the path was a source package, record the import location so the
  // package's __init__ is opened "included from" here.
  if (modulePath->isSourcePackageLike()) {
    return &createPackageState(*modulePath, *parentState, /*importLoc=*/loc);
  }

  const auto &pathRef = modulePath->path;

  // Check if the path is a precompiled file or binary package.
  if (modulePath->isPrecompiled())
    return &createBinaryPackageState(loc, *modulePath, *parentState);

  // Open + lex the module source file.
  assert(modulePath->isSourceModule() && "Unexpected import kind");
  SMLoc openLoc =
      parentState->importLoc.isValid() ? parentState->importLoc : loc;
  const llvm::MemoryBuffer *moduleBuffer =
      shared.openModuleFile(pathRef.string(), openLoc);
  if (!moduleBuffer)
    return notFound("unable to resolve imported module '" + pathRef.string() +
                    "'");
  auto fileLoc = shared.createLocation(moduleBuffer->getBufferIdentifier(),
                                       /*line=*/1, /*column=*/1);
  return &createModuleState(declNameAttr, moduleBuffer, *parentState, fileLoc,
                            *modulePath, /*importLoc=*/loc);
}

ModuleState &
ModuleLoader::importRelativeModuleState(const SharedState::ImportPath &path,
                                        ASTDecl *parentDecl, llvm::SMLoc loc) {
  ModuleState *contextState = lookupState(parentDecl);
  assert(contextState && "parent decl must have a module state");
  ModuleASTDecl &importContext = *contextState->decl;
  llvm::SMLoc identifierLoc = loc.isValid() ? loc : parentDecl->getLoc();
  // These are structural path failures, not name-binding failures: the record
  // exists for per-site diagnostic dedup and to hand back an erroneous state.
  auto emitError = [&](const Twine &message = "") -> ModuleState & {
    return createErrorModuleState(
        identifierLoc, StringAttr::get(getContext(), path.toDottedString()),
        importContext, message);
  };

  auto adjustIdentifierLoc = [&](unsigned offset) {
    if (!identifierLoc.isValid())
      return identifierLoc;
    return llvm::SMLoc::getFromPointer(identifierLoc.getPointer() + offset);
  };

  bool isRelative = path.relativeLevel > 0;
  if (!isRelative) {
    // We're resolving relative to a top-level package.
    assert(!path.components.empty() && "Importing empty path?");
    StringRef parentName = path.components.front();
    identifierLoc = adjustIdentifierLoc(parentName.size() + 1);
    parentDecl =
        importModuleState({parentName}, &shared.getTopLevelDecl(), loc).decl;
  } else {
    auto relativeLevel = path.relativeLevel;
    // Find the current package.
    identifierLoc = adjustIdentifierLoc(1);
    while (!isa<PackageASTDecl>(parentDecl) && parentDecl->getParentDecl())
      parentDecl = parentDecl->getParentDecl();
    if (!isa<PackageASTDecl>(parentDecl))
      return emitError("cannot import relative to a top-level package");

    // Otherwise, this is a package relative to the current parent.
    while (--relativeLevel) {
      identifierLoc = adjustIdentifierLoc(1);
      if (!parentDecl->getParentDecl() ||
          !isa<PackageASTDecl>(parentDecl->getParentDecl())) {
        return emitError(
            "attempted relative import with no known parent package");
      }
      parentDecl = parentDecl->getParentDecl();
    }

    // If the path itself is empty, we're grabbing the parent package.
    if (path.components.empty())
      return *lookupState(parentDecl);
  }

  // The rest of the path resolves a nested module or package from the current
  // parent. Use importSubModuleState for each segment, which checks
  // nestedModules first. The non-relative branch above has already consumed
  // the leading component as the top-level package.
  unsigned consumedComponents = isRelative ? 0 : 1;
  SmallVector<StringRef> remainingNames{
      path.components.begin() + consumedComponents, path.components.end()};
  StringRef leafModule = remainingNames.pop_back_val();
  for (auto [i, parentName] : enumerate(remainingNames)) {
    ModuleState &nextState =
        importSubModuleState(parentName, parentDecl, loc, identifierLoc);
    parentDecl = nextState.decl;

    // If we've recursed through a package, all is well; continue.
    if (isa<PackageASTDecl>(parentDecl)) {
      identifierLoc = adjustIdentifierLoc(parentName.size() + 1);
      continue;
    }

    // Otherwise we've hit an error case.

    // We've found a *module* - not a package. We can't recurse any further. The
    // user has probably written one of the following:
    //   - import package.(module)+(.symbol)?
    //   - from package.(module)+(.symbol)? import other_symbol
    if (isa<FileModuleASTDecl>(parentDecl)) {
      auto child =
          i + 1 < remainingNames.size() ? remainingNames[i + 1] : leafModule;
      return emitError(
          "'" + parentName +
          "' is a module, not a package; it has no nested module or package '" +
          child + "'");
    }

    // Otherwise the user has done something we can't recognise.
    return emitError("'" + parentName + "' does not refer to a nested package");
  }

  return importSubModuleState(leafModule, parentDecl, loc, identifierLoc);
}

bool ModuleLoader::hasNestedModule(PackageOp packageOp, StringRef name) const {
  ModuleState *packageState = lookupPackageState(packageOp);
  if (!packageState)
    return false;
  return packageState->nestedModules.count(
             StringAttr::get(getContext(), name)) > 0;
}

SmallVector<ModuleASTDecl *>
ModuleLoader::getNestedModuleDecls(PackageOp packageOp) const {
  ModuleState *state = lookupPackageState(packageOp);
  if (!state)
    return {};
  SmallVector<std::pair<StringRef, ModuleASTDecl *>> named;
  named.reserve(state->nestedModules.size());
  for (auto &[name, sub] : state->nestedModules)
    named.emplace_back(name.getValue(), sub->decl);
  llvm::sort(named,
             [](const auto &a, const auto &b) { return a.first < b.first; });
  SmallVector<ModuleASTDecl *> result;
  result.reserve(named.size());
  for (auto &[name, decl] : named)
    result.push_back(decl);
  return result;
}

ModuleASTDecl *ModuleLoader::tryImportSubModule(ModuleASTDecl &parent,
                                                StringRef name,
                                                llvm::SMLoc loc) {
  // A submodule lives under a real package/module (never the synthetic
  // top-level scope) that has a module state.
  if (&parent == &shared.getTopLevelDecl() || !lookupState(&parent))
    return nullptr;
  // emitErrors=false: returns null (no diagnostic) when `name` is not a
  // submodule - that is the "this is a plain symbol, not a submodule" case the
  // caller falls back from. A genuine error (e.g. a parse failure in a
  // submodule that does exist) is still reported.
  ModuleState *state = importSubModuleStateImpl(name, &parent, loc, loc,
                                                /*emitErrors=*/false);
  return state ? state->decl : nullptr;
}

void ModuleLoader::registerSourcePackageChildren(PackageASTDecl &packageDecl) {
  ModuleState *parentState = lookupState(&packageDecl);
  if (!parentState || !parentState->sourcePath())
    return;
  // A namespace parent enumerates the union of all its portions; other
  // parents enumerate their single directory.
  SmallVector<std::string> directories;
  if (!parentState->spec->isNamespace()) {
    directories.push_back(*parentState->sourcePath());
  } else {
    unsigned bufferId =
        getSourceMgr().FindBufferContainingLoc(parentState->importLoc);
    directories = collectNamespacePortions(*parentState->spec,
                                           workingDirectoryFor(bufferId));
  }

  // Collect the directory entries and sort them, so children are registered in
  // a deterministic order across platforms. In-directory precedence applies
  // first, so cross-portion merging sees one candidate per name per portion:
  // portions merge, a closed candidate beats portions, and two closed
  // candidates from different portions are ambiguous; such a name is not
  // registered, and a direct import of it reports the ambiguity.
  std::map<std::string, ModuleSpec> packageChildren;
  llvm::StringSet<> ambiguousChildren;
  for (const std::string &directory : directories) {
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec) || ec)
      continue;
    std::map<std::string, ModuleSpec> portionChildren;
    for (const auto &entry :
         std::filesystem::directory_iterator(directory, ec)) {
      auto moduleSpec = ModuleSpec::classify(entry.path());
      if (!moduleSpec)
        continue;
      // Precompiled children aren't supported in source packages.
      if ((shared.arePrebuiltPackagesDisabled() ||
           parentState->spec->isSourcePackage()) &&
          moduleSpec->isPrecompiled())
        continue;
      if (auto it = portionChildren.find(moduleSpec->name);
          it == portionChildren.end() ||
          moduleSpec->takesImportPrecedence(it->second)) {
        portionChildren[moduleSpec->name] = *moduleSpec;
      }
    }
    for (auto &[childName, childSpec] : portionChildren) {
      auto it = packageChildren.find(childName);
      if (it == packageChildren.end()) {
        packageChildren[childName] = childSpec;
        continue;
      }
      bool haveDir = it->second.kind == ModuleSpec::Kind::SourceDir;
      bool newDir = childSpec.kind == ModuleSpec::Kind::SourceDir;
      // Portions merge; the first portion remains the (advisory) home.
      if (haveDir && newDir)
        continue;
      // A closed candidate beats portion directories in either order.
      if (haveDir != newDir) {
        if (haveDir)
          it->second = childSpec;
        continue;
      }
      ambiguousChildren.insert(childName);
    }
  }
  for (const auto &ambiguous : ambiguousChildren)
    packageChildren.erase(ambiguous.getKey().str());

  // A directory child of a namespace is itself a namespace: tag it with its
  // component chain so its own submodules resolve across portions.
  if (parentState->spec->isNamespace()) {
    for (auto &[childName, childSpec] : packageChildren) {
      if (childSpec.kind != ModuleSpec::Kind::SourceDir)
        continue;
      childSpec.namespaceComponents = parentState->spec->namespaceComponents;
      childSpec.namespaceComponents.push_back(childName);
    }
  }

  for (const auto &[name, value] : packageChildren) {
    // The package's own __init__ is resolved separately by resolveBody.
    if (name == "__init__")
      continue;
    // Skip names already registered (e.g. a sibling imported while resolving
    // __init__, or __init__ itself).
    auto declNameAttr = StringAttr::get(getContext(), value.name);
    if (parentState->nestedModules.count(declNameAttr))
      continue;
    // A child some other name already binds would be bound here as an alias. We
    // don't want to pre-emptively warn when we haven't yet explicitly been
    // asked to import this child. Skip it for now, we'll create the state if
    // and when we're required.
    if (wouldAliasExistingBinding(value, value.name, *parentState->decl))
      continue;
    if (value.isSourcePackageLike()) {
      // Registered by the directory scan so it gets no import location here.
      // We'll resolve that location if/when it's actually resolved.
      createPackageState(value, *parentState, /*importLoc=*/{});
    } else if (value.isPrecompiled()) {
      // NB: We don't call createBinaryPackageState here because it will eagerly
      // load the bytecode (and potentially even throw errors to our unknown
      // import location!). We instead skip registration and wait for the user
      // to actually import it, at which point we'll hit the file system and
      // load the bytecode module.
      // The tradeoff is that nothing will enumerate these precompiled children
      // (e.g., the LSP) until it's actually imported.
    } else {
      createDeferredModuleState(value, *parentState);
    }
  }
}

//===----------------------------------------------------------------------===//
// Loading
//===----------------------------------------------------------------------===//

ModuleState &ModuleLoader::createFileModuleState(
    ModuleState &parentState, FileLineColLoc loc, llvm::SMLoc declLoc,
    LexerCursor cursor, LexerCursor endCursor, const ModuleSpec &spec,
    const BindingSpec &binding) {
  assert(!binding.aliasOf && "an aliased binding creates no module");
  StringAttr declName = binding.name;

  auto moduleBuilder = parentState.decl->getDeclEndBuilder();
  FileModuleOp fileOp = FileModuleOp::create(moduleBuilder, loc, declName);
  // An empty binding name keeps the module out of
  // parentState.decl->declsInScope. This prevents "leaky imports"; the module
  // stays navigable via ModuleState::nestedModules.
  auto &moduleDecl = cast<FileModuleASTDecl>(shared.declResolver->addDecl(
      fileOp.getOperation(), declLoc, StringAttr(), parentState.decl, cursor,
      endCursor, /*indentation=*/-1));
  shared.declResolver->registerDeclSymbol(&moduleDecl);

  ModuleState &moduleState = parentState.insertNestedModule(
      declName, std::make_unique<ModuleState>(&moduleDecl, spec));
  setState(moduleDecl, moduleState, &binding);
  return moduleState;
}

ModuleState &
ModuleLoader::createModuleState(StringAttr declName,
                                const llvm::MemoryBuffer *moduleBuffer,
                                ModuleState &parentState, FileLineColLoc loc,
                                const ModuleSpec &spec, SMLoc importLoc) {
  // An eagerly-opened module: its cursor points at the freshly-lexed buffer.
  Lexer lexer(shared.diags, moduleBuffer);
  SMLoc declLoc = lexer.getToken().getLoc();
  BindingSpec binding =
      resolveModuleBinding(spec, declName, parentState, importLoc);
  if (binding.aliasOf)
    return *binding.aliasOf;

  ModuleState &moduleState =
      createFileModuleState(parentState, loc, declLoc, lexer.getCursor(),
                            LexerCursor::getEOF(moduleBuffer), spec, binding);
  // An erroneous state carries no module body, so nothing below applies to it.
  if (moduleState.decl->isErroneous())
    return moduleState;

  // The source buffer is available now, so record its content hash up front.
  if (shared.isIncrParsingEnabled()) {
    moduleState.contentHash =
        DepGraph::hashModuleBuffer(moduleBuffer->getBuffer());
  }

  // Auto-import the core language modules.
  if (LLVM_LIKELY(shared.hasBuiltinModule()))
    shared.importBuiltinModules(cast<FileModuleASTDecl>(*moduleState.decl));
  shared.notifyListenerOnModuleDecl(*moduleState.decl,
                                    moduleState.decl->getLoc());
  return moduleState;
}

ModuleState &ModuleLoader::createDeferredModuleState(ModuleSpec moduleSpec,
                                                     ModuleState &parentState) {
  // A deferred module: the FileModuleOp + decl exist but its file is NOT
  // opened. The decl carries an invalid cursor; it is opened + lexed on first
  // body resolution, at which point materializeDeferredModule sets its real
  // location.
  assert(moduleSpec.isSourceModule() && "Invalid module state");
  auto declNameAttr = StringAttr::get(shared.getContext(), moduleSpec.name);
  FileLineColLoc loc =
      shared.createLocation(moduleSpec.path.string(), /*line=*/1, /*column=*/1);
  // Scan-created: nothing imported this, so an alias would go unreported. The
  // scan skips children that would alias, so this never has one to make.
  BindingSpec binding = resolveModuleBinding(moduleSpec, declNameAttr,
                                             parentState, /*importLoc=*/{});
  if (binding.aliasOf)
    return *binding.aliasOf;

  return createFileModuleState(parentState, loc, /*declLoc=*/SMLoc(),
                               /*cursor=*/LexerCursor(),
                               /*endCursor=*/LexerCursor(), moduleSpec,
                               binding);
}

ModuleState &ModuleLoader::createPackageState(ModuleSpec moduleSpec,
                                              ModuleState &parentState,
                                              SMLoc importLoc) {
  StringAttr declName = StringAttr::get(shared.getContext(), moduleSpec.name);
  // Use an empty binding name so the package is not added to
  // parentState.decl->declsInScope. This prevents "leaky imports" where
  // importing a sub-module makes the parent package globally accessible. The
  // package is still navigable via ModuleState::nestedModules (populated by
  // insertNestedModule below).
  assert(moduleSpec.isSourcePackageLike() && "Invalid package kind");

  // The same directory bound under a second name is one package under two
  // names. A namespace gets no origin, so it is exempt without a kind check
  // here and never aliases.
  BindingSpec binding =
      resolveModuleBinding(moduleSpec, declName, parentState, importLoc);
  if (binding.aliasOf)
    return *binding.aliasOf;

  auto loc = shared.createLocation((moduleSpec.isSourcePackage()
                                        ? moduleSpec.path / "__init__.mojo"
                                        : moduleSpec.path)
                                       .string(),
                                   /*line=*/1, /*column=*/1);
  auto moduleBuilder = parentState.decl->getDeclEndBuilder();
  auto packageOp = PackageOp::create(moduleBuilder, loc, declName);
  packageOp.setIsNamespace(moduleSpec.isNamespace());
  // Note we intentionally don't set a valid 'loc' here. The real loc is set
  // if/when the module is actually opened on demand.
  auto &decl = cast<PackageASTDecl>(shared.declResolver->addDecl(
      packageOp.getOperation(), /*loc=*/SMLoc(), StringAttr(), parentState.decl,
      parentState.decl->getCursor(), parentState.decl->getCursor(),
      /*indentation=*/-1));
  // Register the symbol so ModuleType::getDecl() works.
  shared.declResolver->registerDeclSymbol(&decl);

  // Insert the newly created module state.
  ModuleState &moduleState = parentState.insertNestedModule(
      declName, std::make_unique<ModuleState>(&decl, moduleSpec));
  moduleState.importLoc = importLoc;
  // The binding carries no origin for a namespace, which owns no single entity.
  setState(decl, moduleState, &binding);
  setPackageState(packageOp, moduleState);

  return moduleState;
}

ModuleState &ModuleLoader::createBinaryPackageState(SMLoc loc,
                                                    const ModuleSpec &spec,
                                                    ModuleState &parentState) {
  std::string pathStr = spec.path.string();
  auto declNameAttr = StringAttr::get(shared.getContext(), spec.name);
  auto makeError = [&](const Twine &msg) -> ModuleState & {
    return createErrorModuleState(loc, declNameAttr, *parentState.decl, msg);
  };

  // Symbol references recorded in the artifact are rooted at its import path:
  // an import root, or the output namespace it was precompiled under (checked
  // once it is read). A directory inside a source package is neither.
  std::string mountPath = mountPathFor(spec.name, *parentState.decl);
  bool isTopLevel = parentState.decl == &shared.getTopLevelDecl();
  if (!isTopLevel && !(parentState.spec && parentState.spec->isNamespace())) {
    return makeError("precompiled package '" + pathStr +
                     "' must be imported directly from an import root, not "
                     "as '" +
                     mountPath + "'");
  }

  // One artifact bound under two names is one package under two names. Aliasing
  // before the load also means the second name costs no second read.
  BindingSpec binding =
      resolveModuleBinding(spec, declNameAttr, parentState, /*importLoc=*/loc);
  if (binding.aliasOf)
    return *binding.aliasOf;

  // Read the cached package. The temporary module lives at the top level
  // whatever the mount, since a package's body admits no module.
  OpBuilder builder = parentState.decl->getDeclEndBuilder();
  Block *block = shared.getTopLevelDecl().getOp().getBody();
  // bytecodeReader refers to sourceMgr by reference,
  // so sourceMgr lifetime must be same or longer.
  auto sourceMgr = std::make_shared<llvm::SourceMgr>();
  std::unique_ptr<mlir::BytecodeReader> bytecodeReader;
  {
    CompilerTimeTraceScope timeScope("readBytecodeFile");
    bool ignoreIncompatible =
        shared.frontendOptions.ignoreIncompatiblePrecompiledFileErrors;
    // The source manager keeps the buffers alive for lazy materialization.
    llvm::MemoryBufferRef mlirBuf;
    if (PrecompiledPackageCache *cache =
            shared.frontendOptions.precompiledPackageCache) {
      auto mlirBufOrErr = cache->getOrLoad(pathStr, ignoreIncompatible);
      if (mlirBufOrErr.isError())
        return makeError(mlirBufOrErr.takeError().get());
      sourceMgr->AddNewSourceBuffer(std::move(*mlirBufOrErr), SMLoc());
      mlirBuf = *sourceMgr->getMemoryBuffer(sourceMgr->getMainFileID());
    } else {
      llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> packageBuffer =
          llvm::MemoryBuffer::getFile(pathStr);
      if (!packageBuffer)
        return makeError("unable to open package file '" + pathStr + "'");
      sourceMgr->AddNewSourceBuffer(std::move(*packageBuffer), SMLoc());
      auto mlirBufOrErr = getMLIRBufferFromPrecompiledFile(
          *sourceMgr->getMemoryBuffer(sourceMgr->getMainFileID()),
          ignoreIncompatible);
      if (mlirBufOrErr.isError())
        return makeError(mlirBufOrErr.takeError().get());
      auto mlirResult = std::move(*mlirBufOrErr);
      // A compressed package owns its decompressed bytes.
      if (mlirResult.ownedData)
        sourceMgr->AddNewSourceBuffer(std::move(mlirResult.ownedData), SMLoc());
      mlirBuf = mlirResult.buffer;
    }

    // TODO(MOCO-522): Arcana docs on this lazy loading.
    bytecodeReader = std::make_unique<mlir::BytecodeReader>(
        mlirBuf, shared.getBytecodeParserConfig(),
        /*lazyLoad=*/true, sourceMgr);

    // Read in the cached bytecode.
    if (failed(bytecodeReader->readTopLevel(block)))
      return makeError("unable to load package '" + pathStr + "'");

    // Add the package path to the set of included files.
    shared.addIncludedFile(pathStr);
  }

  // The bytecode module includes the package module and any function stubs.
  auto tmpModule = cast<ModuleOp>(block->back());
  if (failed(bytecodeReader->materialize(tmpModule)))
    return makeError("failed to materialize top-level module");

  // A package precompiled under an output namespace arrives nested in one
  // namespace per component, and binds only where those components match the
  // mount path: its recorded references are rooted there.
  auto artifactPackage = cast<PackageOp>(tmpModule.getBody()->front());
  auto unwrap = [&](PackageOp wrapper) -> PackageOp {
    if (!wrapper.getIsNamespace())
      return {};
    if (bytecodeReader->isMaterializable(wrapper) &&
        failed(bytecodeReader->materialize(wrapper)))
      return {};
    Block *body = wrapper.getBody();
    if (!llvm::hasSingleElement(*body))
      return {};
    return dyn_cast<PackageOp>(body->front());
  };
  ArrayRef<std::string> mountNamespace;
  if (!isTopLevel)
    mountNamespace = parentState.spec->namespaceComponents;
  PackageOp packageOp = artifactPackage;
  for (const std::string &component : mountNamespace) {
    packageOp =
        packageOp.getSymName() == component ? unwrap(packageOp) : PackageOp();
    if (!packageOp)
      break;
  }
  if (!packageOp || packageOp.getIsNamespace() ||
      (!isTopLevel && packageOp.getSymName() != spec.name)) {
    // Recover the path the artifact was built for to report it.
    std::string builtPath;
    for (PackageOp op = artifactPackage; op; op = unwrap(op)) {
      if (!builtPath.empty())
        builtPath += ".";
      builtPath += op.getSymName();
    }
    std::string message =
        builtPath == spec.name
            ? "precompiled package '" + pathStr +
                  "' must be imported directly from an import root, not as '" +
                  mountPath + "'"
            : "precompiled package '" + pathStr +
                  "' was built to be imported as '" + builtPath +
                  "', not as '" + mountPath + "'";
    // Nothing of the artifact is bound, so drop it whole, lazy ops included:
    // a reader destroyed with ops still lazy asserts.
    (void)bytecodeReader->finalize([](Operation *) { return false; });
    tmpModule.erase();
    return makeError(message);
  }

  // Move the package into the current decl.
  packageOp->remove();
  builder.insert(packageOp);

  // Process each of the stubs, deduplicating each of them into the shared
  // state. For any added thunks, we have to register a decl for them.
  ModuleOp theModule = shared.getTopLevelDecl().getOp();
  for (auto thunk : llvm::make_early_inc_range(tmpModule.getOps<FnOp>())) {
    Attribute key = thunk.getThunkKeyAttr();
    assert(key && "thunk is missing its key");
    if (!shared.tryRegisterConversionThunk(key, thunk))
      continue; // thunk already exists

    // The thunk is registered as fully resolved, so no later body resolution
    // will load nested regions, such as the branch after a non-returning call.
    if (failed(bytecodeReader->materialize(thunk,
                                           [](Operation *) { return true; })))
      return makeError("failed to materialize function thunk");
    thunk->remove();
    theModule.push_back(thunk);
    auto &thunkDecl = cast<DefASTDecl>(shared.declResolver->addBytecodeDecl(
        &*thunk, thunk.getSourceNameAttr(), &shared.getTopLevelDecl(),
        DeclResolvedness::body));
    shared.declResolver->finalizeFuncSignature(thunk, thunkDecl);
  }
  for (auto structOp :
       llvm::make_early_inc_range(tmpModule.getOps<StructDeclOp>())) {
    auto creation = [&]() -> StructDeclOp {
      if (failed(bytecodeReader->materialize(structOp, [](Operation *) {
            // eagerly materialize every thing
            return true;
          })))
        return {};

      structOp->remove();
      theModule.push_back(structOp);
      auto &structDecl =
          cast<StructASTDecl>(shared.declResolver->addBytecodeDecl(
              &*structOp, structOp.getSymNameAttr(), &shared.getTopLevelDecl(),
              DeclResolvedness::body));
      structDecl.setSelfType(structDecl.computeSelfType());
      for (auto fn : structOp.getOps<FnOp>()) {
        auto &fnDecl = cast<DefASTDecl>(shared.declResolver->addBytecodeDecl(
            fn, fn.getSourceNameAttr(), &structDecl, DeclResolvedness::body));
        shared.declResolver->finalizeFuncSignature(fn, fnDecl);
      }
      for (auto conformance : structOp.getOps<ConformanceOp>()) {
        shared.declResolver->addBytecodeDecl(
            conformance, conformance.getTraitSymbol().getFlattenedName(),
            &structDecl, DeclResolvedness::body);
      }
      return structOp;
    };
    Attribute key = structOp.getClosureThunkKeyAttr();
    assert(key && "expected closure-support struct to carry a thunk key");
    if (structOp.getSymName().ends_with(kClosureDeviceTypeSuffix))
      shared.getOrCreateClosureDeviceType(key, creation);
    else if (structOp.getSymName().starts_with(kClosureExtensionPrefix))
      shared.getOrCreateParamClosureExtension(key, creation);
    else
      shared.getOrCreateInflatedClosure(key, creation);
  }
  // Insert a new module decl without binding it into
  // parentState.decl->declsInScope.
  auto &decl = cast<PackageASTDecl>(shared.declResolver->addDecl(
      packageOp.getOperation(),
      shared.diags.convertLocToSMLoc(packageOp->getLoc()), StringAttr(),
      parentState.decl, LexerCursor(), LexerCursor(), /*indentation=*/-1));
  decl.loadedFromBytecode = true;
  decl.resolvedness = DeclResolvedness::signature;
  shared.declResolver->registerDeclSymbol(&decl);

  // Initialize the module state.
  ModuleState &moduleState = parentState.insertNestedModule(
      declNameAttr, std::make_unique<ModuleState>(&decl, spec));
  // Remember where this package was imported. The package's source files are
  // only opened at diagnostic time (they aren't parsed here), so when a decl
  // from this package is lazily materialized we use this to set its location
  // at the import site.
  moduleState.importLoc = loc;
  setState(decl, moduleState, &binding);
  setPackageState(decl.getOp(), moduleState);

  // The reader and the buffers under it belong to the file, so every module
  // bound out of this artifact reaches them through the shared origin. The
  // module cache means an artifact is only ever read once.
  assert(moduleState.origin && "precompiled artifact without an origin");
  ModuleOrigin &origin = *moduleState.origin;
  assert(!origin.bytecodeReader && "artifact read twice");
  origin.bytecodeReader = std::move(bytecodeReader);
  // keep buffer alive for deferred materialize
  origin.sourceMgr = sourceMgr;
  origin.tmpModule = tmpModule;
  origin.bytecodeImportLoc = loc;

  // The package's references to the universal closure traits resolve against
  // the top-level module, but each compilation synthesizes those traits lazily.
  // Create them here, after the package state is registered, because creation
  // imports `std.prelude` and may re-enter this package.
  SmallVector<StringRef> closureTraits;
  for (TraitDeclOp trait : tmpModule.getOps<TraitDeclOp>())
    if (isClosureTraitName(trait.getSymName()))
      closureTraits.push_back(trait.getSymName());
  for (StringRef traitName : closureTraits)
    for (ArgConvention convention : closureSelfConventions)
      if (getClosureTraitName(convention) == traitName)
        shared.getClosureTrait(convention);

  return moduleState;
}

ModuleState &ModuleLoader::createArtifactChildState(Operation *op,
                                                    ModuleState &parentState,
                                                    SMLoc importLoc) {
  assert((isa<FileModuleOp, PackageOp>(op)) && "expected a module or package");
  StringAttr name = SymbolTable::getSymbolName(op);
  // Record the import location *before* creating the decl: translating the
  // op's location to an SMLoc registers its buffer, after which no import
  // location can be stamped on it.
  shared.diags.recordImportedFileIncludeLoc(op->getLoc(), importLoc);
  // An empty binding name keeps the child unlisted, as for source children.
  auto &decl = cast<ModuleASTDecl>(shared.declResolver->addBytecodeDecl(
      op, StringAttr(), parentState.decl, DeclResolvedness::unparsed));
  shared.declResolver->registerDeclSymbol(&decl);

  auto childState = std::make_unique<ModuleState>(&decl);
  childState->origin = parentState.origin;
  ModuleState &state =
      parentState.insertNestedModule(name, std::move(childState));
  setState(decl, state);
  if (auto packageOp = dyn_cast<PackageOp>(op))
    setPackageState(packageOp, state);
  return state;
}

ModuleState &ModuleLoader::createErrorModuleState(SMLoc loc, StringAttr name,
                                                  ModuleASTDecl &errorContext,
                                                  const Twine &errorMsg,
                                                  const Twine &note) {
  // Track the failure in the scope whose lookup failed.
  ModuleState *contextState = lookupState(&errorContext);
  if (!contextState)
    contextState = &getTopLevelState();

  if (!contextState->failedImports) {
    contextState->failedImports.reset(
        new DenseMap<StringAttr, std::unique_ptr<ModuleState>>());
  }
  std::unique_ptr<ModuleState> &state = (*contextState->failedImports)[name];
  if (!state) {
    auto &parentDecl = errorContext;
    OpBuilder builder = parentDecl.getDeclEndBuilder();
    // This synthesized module must not claim the source spelling's symbol: a
    // later import can still create the real module with the same name. Like
    // every module decl, it is unlisted.
    StringAttr symbolName = StringAttr::get(
        parentDecl.getContext(), Twine(name.getValue()) + ".__error_module");
    FileModuleOp moduleOp = FileModuleOp::create(
        builder, shared.translateLocation(loc), symbolName);
    auto &moduleDecl = cast<FileModuleASTDecl>(shared.declResolver->addDecl(
        moduleOp.getOperation(), loc, StringAttr(), &parentDecl, LexerCursor(),
        LexerCursor(), /*indentation=*/-1));
    moduleDecl.resolvedness = DeclResolvedness::body;
    moduleDecl.setErroneous();
    state = std::make_unique<ModuleState>(&moduleDecl);
    setState(moduleDecl, *state);
  }

  // Report errors once per import site. This data is lazily allocated.
  if (!state->reportedFailureLocs)
    state->reportedFailureLocs.reset(new SmallVector<SMLoc>());
  if (!llvm::is_contained(*state->reportedFailureLocs, loc)) {
    state->reportedFailureLocs->push_back(loc);
    MojoInflightDiag diag = shared.emitError(loc, errorMsg);
    if (!note.isTriviallyEmpty())
      diag.attachNote(loc) << note;
  }
  return *state;
}

void ModuleLoader::recordDepEdge(ASTDecl *importer, ASTDecl *imported) {
  if (!shared.isIncrParsingEnabled() || !importer || !imported)
    return;

  auto getEnclosingFileOrPackage = [](ASTDecl *decl) {
    for (; decl; decl = decl->getParentDecl()) {
      if (auto *fileModule = dyn_cast<FileModuleASTDecl>(decl))
        return static_cast<ASTDecl *>(fileModule);
      if (auto *package = dyn_cast<PackageASTDecl>(decl))
        return static_cast<ASTDecl *>(package);
    }
    return static_cast<ASTDecl *>(nullptr);
  };

  // Attribute both ends to their enclosing file module (or package).
  importer = getEnclosingFileOrPackage(importer);
  imported = getEnclosingFileOrPackage(imported);
  if (!importer || !imported)
    return;
  // A failed import's placeholder state must not become a graph node or edge.
  if (!store->moduleStates.lookup(importer) ||
      !store->moduleStates.lookup(imported) || importer->isErroneous() ||
      imported->isErroneous())
    return;
  store->depEdges[importer].insert(imported);
}

void ModuleLoader::recordModuleImportDepEdges(ASTDecl *importer,
                                              ASTDecl &module) {
  if (!shared.isIncrParsingEnabled() || !importer)
    return;
  recordDepEdge(importer, &module);
  // A dotted `import a.b.c` also resolves through each ancestor package's
  // `__init__.mojo`, which can re-export or shadow the next path component -
  // so an edit to any ancestor can change what the import means, not just an
  // edit to the leaf module.
  for (ASTDecl *ancestor = module.getParentDecl(); ancestor;
       ancestor = ancestor->getParentDecl())
    if (isa<PackageASTDecl>(ancestor))
      recordDepEdge(importer, ancestor);
}

mlir::OwningOpRef<DepGraph::GraphOp>
ModuleLoader::buildDepGraph(const ASTDecl *rootDecl) {
  auto *ctx = getContext();
  // Loaded here rather than with the other parser dialects: the parser also
  // runs inside graph compiler passes, which cannot load a dialect they do not
  // declare, and only the incremental parsing cache needs this one.
  ctx->getOrLoadDialect<DepGraph::DepGraphDialect>();
  auto unknownLoc = mlir::UnknownLoc::get(ctx);
  // Build the graph op detached; ownership passes to the returned OwningOpRef.
  mlir::OpBuilder b(ctx);
  auto graph = DepGraph::GraphOp::create(b, unknownLoc,
                                         /*root=*/mlir::FlatSymbolRefAttr{});
  mlir::OpBuilder gb =
      mlir::OpBuilder::atBlockBegin(&graph.getBody().emplaceBlock());

  // Create a node per materialized .mojo file module; a never-materialized
  // module has no content hash and is dropped rather than emitted hashless.
  // moduleStates is a MapVector, so node emission order is deterministic.
  llvm::DenseMap<const ASTDecl *, DepGraph::ModuleNodeOp> nodeMap;
  nodeMap.reserve(store->moduleStates.size());
  for (auto &[decl, state] : store->moduleStates) {
    if (!state->contentHash)
      continue;
    auto node = DepGraph::ModuleNodeOp::create(
        gb, unknownLoc, state->qualifiedName, *state->sourcePath(),
        mlir::ValueRange{});
    node.setContentHashAttr(mlir::StringAttr::get(ctx, *state->contentHash));
    nodeMap[decl] = node;
  }

  // Map a dep-edge target to its module node.
  StringAttr initName = StringAttr::get(ctx, "__init__");
  auto resolveToNode = [&](ASTDecl *dep) -> DepGraph::ModuleNodeOp {
    if (auto node = nodeMap.lookup(dep))
      return node;
    auto *modState = store->moduleStates.lookup(dep);
    if (modState && modState->origin && !modState->origin->bytecodeReader) {
      if (auto *initState = modState->nestedModules.lookup(initName))
        return nodeMap.lookup(initState->decl);
    }
    return {};
  };

  // Wire dep edges for file-module importers only; package and root entries
  // are already covered by the per-file edges.
  for (auto &[importer, importees] : store->depEdges) {
    auto importerNode = nodeMap.lookup(importer);
    if (!importerNode)
      continue;

    // The package folding is many-to-one (a package and its __init__ share a
    // node), so two distinct edge targets can resolve to the same node; the
    // SetVector drops such duplicates while keeping insertion order.
    llvm::SmallSetVector<mlir::Value, 8> depVals;
    for (ASTDecl *dep : importees) {
      DepGraph::ModuleNodeOp node = resolveToNode(dep);
      // Drop targets without a node (prebuilt packages, packages with no
      // __init__.mojo).
      if (!node)
        continue;
      // Drop self-edges: an __init__.mojo's edge to its own package folds
      // back onto itself.
      if (node == importerNode)
        continue;
      depVals.insert(node.getHandle());
    }
    if (!depVals.empty())
      importerNode.getDepsMutable().assign(depVals.getArrayRef());
  }

  // Set the root only if it resolves to an emitted node, so `root` always
  // names a real `depgraph.module` (as the verifier requires).
  if (auto rootNode = nodeMap.lookup(rootDecl))
    graph.setRootAttr(mlir::FlatSymbolRefAttr::get(ctx, rootNode.getSymName()));

  return mlir::OwningOpRef<DepGraph::GraphOp>(graph);
}
