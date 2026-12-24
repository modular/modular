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

#include "ObjectCompiler/Target/Hexagon/HexagonBackend.h"

#include "Mojo/Compiler/Compiler.h"
#include "Mojo/Support/Configuration.h"
#include "Mojo/Support/FileUtils.h"
#include "Mojo/ToolCommon/CompilationOptions.h"
#include "Mojo/ToolCommon/HexagonTarget.h"
#include "Support/Buffer.h"
#include "Support/FileSystemExtras.h"
#include "Support/RCRef.h"

#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace M::KGEN;

namespace M::KGEN {

// Return the linker under a toolchain root, accepting either the root itself
// or its `bin/` directory.
static std::optional<std::string>
findHexagonLinkInToolsPath(const std::filesystem::path &path) {
  std::error_code ec;
  auto candidate = path / "bin" / "hexagon-link";
  if (std::filesystem::exists(candidate, ec))
    return candidate.string();

  if (path.filename() == "bin") {
    candidate = path / "hexagon-link";
    ec.clear();
    if (std::filesystem::exists(candidate, ec))
      return candidate.string();
  }
  return std::nullopt;
}

// Return the first Hexagon toolchain shipped below an SDK root.
static std::optional<std::string>
findHexagonLinkInSdk(const std::filesystem::path &sdkPath) {
  std::error_code ec;
  auto devPath = sdkPath / "dev";
  if (!std::filesystem::exists(devPath, ec))
    return std::nullopt;
  for (auto &entry : std::filesystem::directory_iterator(devPath, ec)) {
    if (ec)
      break;
    auto dirName = entry.path().filename().string();
    if (dirName.find("hexagon_tools") == 0) {
      if (auto linker = findHexagonLinkInToolsPath(entry.path()))
        return linker;
    }
  }
  return std::nullopt;
}

// Find the Hexagon runtime libraries for linking division helpers and math
// functions. Returns a pair of {libgcc.a, libc.a} paths. Empty strings if not
// found (linking will proceed without them).
static std::pair<std::string, std::string>
findHexagonLibs(StringRef hexagonLinkPath, StringRef targetCpu) {
  using namespace std::filesystem;
  // Derive SDK path from hexagon-link location:
  // hexagon-link is at: .../hexagon_tools-XX.X.XX/bin/hexagon-link
  // libs are at: .../hexagon_tools-XX.X.XX/target/hexagon/lib/<arch>/G0/pic/
  path linkPath(hexagonLinkPath.str());
  path toolsDir = linkPath
                      .parent_path()  // bin/
                      .parent_path(); // hexagon_tools-XX.X.XX/

  // Runtime libs are per-arch; match the Hexagon target CPU (v81 for aic200,
  // v68 otherwise).
  const char *version = targetCpu.contains("v81") ? "v81" : "v68";
  path libDir =
      toolsDir / "target" / "hexagon" / "lib" / version / "G0" / "pic";

  std::string libgcc, libc;
  path libgccPath = libDir / "libgcc.a";
  if (std::filesystem::exists(libgccPath))
    libgcc = libgccPath.string();
  path libcPath = libDir / "libc.a";
  if (std::filesystem::exists(libcPath))
    libc = libcPath.string();

  return {libgcc, libc};
}

// Locate the SDK through its linker to discover target runtime archives.
// Device shared objects are linked with the monorepo's configured LLD.
static std::string findHexagonLinker() {
  // An explicit toolchain selection is useful for SDK installations outside
  // the standard /opt location. An invalid value falls through so PATH and the
  // standard SDK remain useful defaults.
  if (auto toolsPath = llvm::sys::Process::GetEnv("HEXAGON_TOOLS_PATH");
      toolsPath && !toolsPath->empty()) {
    if (auto linker = findHexagonLinkInToolsPath(*toolsPath))
      return *linker;
  }

  // 2. Check if hexagon-link is on PATH.
  if (auto pathResult = llvm::sys::findProgramByName("hexagon-link"))
    return *pathResult;

  // 3. Look below the standard SDK location, independent of the driver the
  // process happens to load.
  if (auto linker = findHexagonLinkInSdk("/opt/qti-aic"))
    return *linker;

  return {};
}

M::ErrorOr<M::BufferRef> createHexagonSharedObject(M::BufferRef buf,
                                                   CompilationOptions options,
                                                   StringRef moduleName,
                                                   const std::string &linker) {
  std::string hexagonLinker = findHexagonLinker();
  if (hexagonLinker.empty()) {
    return Error("could not find hexagon-link; set HEXAGON_TOOLS_PATH, add it "
                 "to PATH, or install the QAIC SDK under /opt/qti-aic");
  }

  std::string hexagonLibgcc;
  std::string hexagonLibc;

  llvm::StringRef libInExt = ".o";
  llvm::StringRef libOutExt = ".so";
  std::string objName = moduleName.str() + "-%%%%%%%" + libInExt.str();

  // Write .o to a file.
  auto objFileOr = writeTempFile(objName, buf->getBuffer());

  if (objFileOr.isError())
    return Error("failed to write object binary into a file");

  std::string objFilePath = objFileOr->getPath().string();
  std::string sharedObjName =
      objFileOr->getPath().stem().string() + libOutExt.str();
  std::error_code ec;
  std::filesystem::path sharedObjPath =
      std::filesystem::temp_directory_path(ec);
  sharedObjPath = sharedObjPath / sharedObjName;

  auto triple = llvm::Triple(options.targetTriple);
  if (triple.getArch() != llvm::Triple::ArchType::hexagon)
    return Error("target triple is not for hexagon architecture");

  if (triple.getObjectFormat() != llvm::Triple::ELF)
    return Error("Dragonfly device linking requires ELF");

  SmallVector<StringRef> lldArgs = {
      linker,
      "-flavor",
      "gnu",
      "-shared",
      "--unresolved-symbols=ignore-in-object-files",
      "-nostdlib",
      objFilePath};

  // Preserve the existing qshim symbol policy.
  SmallVector<StringRef> qshim = {"--defsym=qshimGetBaseVtcmAddr=0",
                                  "--defsym=qshimQuery=0",
                                  "--defsym=qshimLinearUdmaSubmit=0",
                                  "--defsym=qshim2DUdmaSubmit=0",
                                  "--defsym=qshimUDmaWait=0",
                                  "--defsym=qshimSyncThreads=0",
                                  "--defsym=qshimLog=0",
                                  "--defsym=qshimMmap=0",
                                  "--defsym=qshimUnmap=0",
                                  "--defsym=qshimProfilingEntryStart=0",
                                  "--defsym=qshimProfilingEntryEnd=0",
                                  "--defsym=qshimGetEccErrorCount=0",
                                  "--defsym=qshimMulticastXfer=0",
                                  "--defsym=qshimWaitOnMulticast=0",
                                  "--defsym=qshimSyncNSPs=0",
                                  "--defsym=div_vector_hf=0"};
  lldArgs.append(qshim.begin(), qshim.end());

  SmallVector<StringRef> extraArgs;
  StringRef(options.emissionLinkOptions)
      .split(extraArgs, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  lldArgs.append(extraArgs.begin(), extraArgs.end());

  // The runtime narrows LOAD alignment to 16 bits and accepts one writable
  // LOAD in a contiguous file image. Disable RELRO to avoid a second writable
  // LOAD, and enforce the 4 KiB layout after caller options.
  lldArgs.append({"-z", "max-page-size=4096", "--no-rosegment", "-z",
                  "separate-loadable-segments", "-z", "norelro"});

  // TODO(HWB-1304): the runtime does not zero a writable LOAD past its
  // file size, so a zero-initialized global there, such as a barrier counter,
  // can start non-zero. Store .bss as zeros in the file until the runtime
  // zero-fills it, then remove this script. lld makes an output section NOBITS
  // only if all its inputs are, so the always-present `.got` input, empty in
  // most kernels, keeps this one PROGBITS.
  auto bssScriptOr = writeTempFile(
      moduleName.str() + "-%%%%%%%.ld",
      "SECTIONS { .data : { *(.data .data.*) *(.bss .bss.* COMMON) *(.got) } "
      "} INSERT AFTER .got.plt;\n");
  if (bssScriptOr.isError())
    return Error("failed to write the linker script into a file");
  std::string bssScriptPath = bssScriptOr->getPath().string();
  lldArgs.append({"-T", bssScriptPath});

  std::tie(hexagonLibgcc, hexagonLibc) =
      findHexagonLibs(hexagonLinker, options.targetCpu);
  if (!hexagonLibgcc.empty())
    lldArgs.push_back(hexagonLibgcc);
  if (!hexagonLibc.empty())
    lldArgs.push_back(hexagonLibc);
  lldArgs.append({"-o", sharedObjPath.c_str()});

  std::string errorMsg;
  ErrorOr<TempFile> linkerErrorFileOr =
      TempFile::create("linker-error-%%%%%%.log");
  std::optional<TempFile> linkerErrorFile;
  if (!linkerErrorFileOr.isError()) {
    linkerErrorFile.emplace(std::move(*linkerErrorFileOr));
  }
  // If we couldn't create the error file, continue anyway - it's not critical.

  int linkExitCode = llvm::sys::ExecuteAndWait(
      lldArgs[0], lldArgs, /*Env=*/std::nullopt,
      /*Redirects=*/
      {/*stdin=*/std::nullopt, /*stdout=*/std::nullopt,
       /*stderr=*/
       linkerErrorFile ? std::make_optional(linkerErrorFile->getPath().string())
                       : std::nullopt},
      /*SecondsToWait=*/0, /*MemoryLimit=*/0, /*ErrMsg=*/&errorMsg);

  if (linkExitCode) {
    if (!errorMsg.empty())
      errorMsg.insert(0, ": ");
    StringRef errorPrefix = "failed to generate shared object binary";
    if (linkerErrorFile) {
      std::string linkerOutput =
          llvm::MemoryBuffer::getFile(linkerErrorFile->getPath().string())
              .get()
              ->getBuffer()
              .str();
      if (!linkerOutput.empty())
        return Error(Twine(errorPrefix) + errorMsg + ":\n" + linkerOutput);
    }
    return Error(Twine(errorPrefix) + errorMsg);
  }

  // Read linked dynamic library in to memory.
  ErrorOr<BufferRef> sharedObjBufOr =
      M::Buffer::getFile(sharedObjPath, std::nullopt, 0);
  if (sharedObjBufOr.isError())
    return Error("failed to open shared object binary");

  // Save to temp file if needed.
  if (failed(writeBytesToTempWithHash(options.saveTempsPrefix,
                                      std::string(".") +
                                          sharedObjPath.stem().c_str() + ".so",
                                      (*sharedObjBufOr)->getBuffer())))
    return Error("failed to write shared object binary to saveTemps");

  return sharedObjBufOr;
}

} // namespace M::KGEN
