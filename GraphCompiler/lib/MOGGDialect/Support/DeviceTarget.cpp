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

#include "GraphCompiler/MOGGDialect/Support/DeviceTarget.h"
#include "GraphCompiler/MOGGDialect/MOGGPasses.h"
#include "MLRT/Driver/DeviceContext/DeviceAPINames.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/TargetParser/AArch64TargetParser.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/TargetParser/X86TargetParser.h"

#include <mutex>
#include <optional>
#include <vector>

using namespace M::MOGG;

namespace {

/// Position in the generic x86-64 ladder, or -1 for a specific CPU.
int getX86Level(llvm::StringRef cpu) {
  return llvm::StringSwitch<int>(cpu)
      .Case("x86-64", 0)
      .Case("x86-64-v2", 1)
      .Case("x86-64-v3", 2)
      .Case("x86-64-v4", 3)
      .Default(-1);
}

/// Whether code built for CPU \p artifact runs on CPU \p hardware, before the
/// feature check. Equal names always do. A generic CPU runs on any CPU at or
/// above it: x86-64 levels form a ladder below every specific x86 CPU, and
/// aarch64's `generic` is below every aarch64 CPU. Two specific CPUs are
/// unordered, since neither's feature list says what the other schedules for.
bool cpuCanRun(const llvm::Triple &triple, llvm::StringRef hardware,
               llvm::StringRef artifact) {
  if (hardware == artifact)
    return true;
  if (triple.isX86()) {
    int artifactLevel = getX86Level(artifact);
    int hardwareLevel = getX86Level(hardware);
    return artifactLevel >= 0 &&
           (hardwareLevel < 0 || artifactLevel <= hardwareLevel);
  }
  if (triple.isAArch64())
    return artifact == "generic";
  return false;
}

/// The features x86 CPU \p cpu enables, closed under implication.
llvm::StringMap<bool> getX86CpuFeatures(llvm::StringRef cpu) {
  llvm::SmallVector<llvm::StringRef> names;
  // Specific CPUs omit baseline features such as `cmov` from their lists.
  llvm::X86::getFeaturesForCPU("x86-64", names, /*NeedPlus=*/false);
  // getFeaturesForCPU asserts on names missing from LLVM's table, and the CPU
  // name can come from a file written by a different LLVM.
  if (llvm::X86::parseArchX86(cpu, /*Only64Bit=*/true) != llvm::X86::CK_None)
    llvm::X86::getFeaturesForCPU(cpu, names, /*NeedPlus=*/false);
  llvm::StringMap<bool> out;
  // The CPU's list is not closed under implication (`x86-64-v3` lists `avx2`
  // but not `avx`).
  for (llvm::StringRef name : names) {
    llvm::X86::updateImpliedFeatures(name, /*Enabled=*/true, out);
    out[name] = true;
  }
  return out;
}

/// The extensions aarch64 CPU \p cpu enables by default, as LLVM feature
/// names (`neon`, `sve2`).
llvm::StringMap<bool> getAArch64CpuFeatures(llvm::StringRef cpu) {
  llvm::StringMap<bool> out;
  std::optional<llvm::AArch64::CpuInfo> info = llvm::AArch64::parseCpu(cpu);
  if (!info)
    return out;
  llvm::AArch64::ExtensionSet extensions;
  extensions.addCPUDefaults(*info);
  std::vector<llvm::StringRef> names;
  extensions.toLLVMFeatureList(names);
  // The list starts with the base architecture (`+v9a`), which LLVM does not
  // expand into the versions it implies; the extensions carry what it adds.
  // Trace, profiling and PMU extensions only add system registers, so they
  // change no generated code, and LLVM's `generic` enables trace extensions
  // that real hosts do not report.
  for (llvm::StringRef name : llvm::drop_begin(names)) {
    llvm::StringRef feature = name.drop_front();
    if (!llvm::is_contained({"ete", "trbe", "spe", "perfmon"}, feature))
      out[feature] = name.front() == '+';
  }
  return out;
}

/// The features \p cpu enables by itself. Empty for triples without CPU
/// feature tables, where only the spelled `+name` entries count.
llvm::StringMap<bool> getCpuFeatures(const llvm::Triple &triple,
                                     llvm::StringRef cpu) {
  if (triple.isX86())
    return getX86CpuFeatures(cpu);
  if (triple.isAArch64())
    return getAArch64CpuFeatures(cpu);
  return {};
}

/// Applies one `+name` / `-name` entry to \p features, following the
/// implications LLVM's tables define for the triple.
void applyFeature(const llvm::Triple &triple, llvm::StringRef name, bool enable,
                  llvm::StringMap<bool> &features) {
  if (triple.isX86()) {
    features[name] = enable;
    llvm::X86::updateImpliedFeatures(name, enable, features);
    return;
  }
  features[name] = enable;
}

} // namespace

DeviceTarget DeviceTarget::create(llvm::StringRef triple, llvm::StringRef cpu,
                                  llvm::StringRef featureList,
                                  llvm::StringRef accelerator) {
  DeviceTarget target;
  target.triple = llvm::Triple(triple);
  target.cpu = cpu.str();
  target.accelerator = accelerator.str();
  // The feature list is a delta against the CPU's own features, so `+cmov`
  // spelled out and omitted give the same target.
  llvm::StringMap<bool> defaults = getCpuFeatures(target.triple, cpu);
  target.features = defaults;
  llvm::SmallVector<llvm::StringRef> entries;
  featureList.split(entries, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (llvm::StringRef entry : entries) {
    bool enable = entry.consume_front("+");
    if (enable || entry.consume_front("-"))
      applyFeature(target.triple, entry, enable, target.features);
  }
  // A disabled feature the CPU does not enable says nothing.
  llvm::SmallVector<llvm::StringRef> noise = llvm::map_to_vector(
      llvm::make_filter_range(target.features,
                              [&](const auto &entry) {
                                return !entry.second &&
                                       !defaults.lookup(entry.getKey());
                              }),
      [](const auto &entry) { return entry.getKey(); });
  for (llvm::StringRef name : noise)
    target.features.erase(name);
  return target;
}

M::ErrorOr<DeviceTarget> DeviceTarget::parse(llvm::StringRef serialized) {
  llvm::SmallVector<llvm::StringRef, 4> fields;
  serialized.split(fields, ';');
  if (fields.size() < 3 || fields.size() > 4)
    return M::Error("a device target needs 3 or 4 ';'-separated fields, got " +
                    llvm::Twine(fields.size()) + ": '" + serialized + "'");
  return create(fields[0], fields[1], fields[2],
                fields.size() == 4 ? fields[3] : llvm::StringRef());
}

/// The names of \p features whose state is \p enabled, sorted.
static llvm::SmallVector<llvm::StringRef>
getSortedFeatures(const llvm::StringMap<bool> &features, bool enabled) {
  llvm::SmallVector<llvm::StringRef> names = llvm::map_to_vector(
      llvm::make_filter_range(
          features, [&](const auto &entry) { return entry.second == enabled; }),
      [](const auto &entry) { return entry.getKey(); });
  llvm::sort(names);
  return names;
}

llvm::SmallVector<llvm::StringRef> DeviceTarget::getEnabledFeatures() const {
  return getSortedFeatures(features, /*enabled=*/true);
}

std::string DeviceTarget::print() const {
  llvm::SmallVector<std::string> entries = llvm::map_to_vector(
      getSortedFeatures(features, /*enabled=*/true),
      [](llvm::StringRef name) { return ("+" + name).str(); });
  llvm::append_range(
      entries,
      llvm::map_range(getSortedFeatures(features, /*enabled=*/false),
                      [](llvm::StringRef name) { return ("-" + name).str(); }));
  std::string out =
      llvm::formatv("{0};{1};{2}", triple.str(), cpu, llvm::join(entries, ","))
          .str();
  if (!accelerator.empty())
    out += ";" + accelerator;
  return out;
}

bool M::MOGG::targetCanRun(const DeviceTarget &hardware,
                           const DeviceTarget &artifact) {
  return hardware.triple == artifact.triple &&
         hardware.accelerator == artifact.accelerator &&
         cpuCanRun(hardware.triple, hardware.cpu, artifact.cpu) &&
         llvm::all_of(artifact.getEnabledFeatures(), [&](llvm::StringRef name) {
           return hardware.features.lookup(name);
         });
}

/// The LLVM triple of a GPU API whose devices name their own arch. Without an
/// override the compiler resolves the first visible accelerator, which is
/// wrong for every other device on a node with mixed GPUs. Metal hosts have
/// one GPU, and other APIs have no accelerator triple.
static llvm::StringRef gpuTriple(llvm::StringRef api) {
  return llvm::StringSwitch<llvm::StringRef>(api)
      .Case("cuda", "nvptx64-nvidia-cuda")
      .Case("hip", "amdgcn-amd-amdhsa")
      .Default("");
}

M::ErrorOr<DeviceTarget>
M::MOGG::resolveDeviceTarget(llvm::StringRef api, llvm::StringRef archName) {
  bool isHost = api == "cpu";
  llvm::StringRef triple = isHost ? "" : gpuTriple(api);
  std::string acceleratorArch;
  if (!triple.empty())
    acceleratorArch = (Driver::apiToVendorPrefix(api) + ":" + archName).str();

  // The context only builds the attribute; the target comes from the host and
  // the driver. Loading a dialect into a shared context is not thread-safe.
  static mlir::MLIRContext mlirContext(mlir::MLIRContext::Threading::DISABLED);
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  auto target = getHostTargetInfoAttr(&mlirContext, acceleratorArch, triple);
  if (target.isError())
    return target.takeError();

  llvm::StringRef acceleratorOut;
  if (!isHost) {
    if (target->getAcceleratorArch().empty())
      return Error("no accelerator is visible to the compiler");
    acceleratorOut = target->getAcceleratorArch();
  }
  return DeviceTarget::create(target->getTripleStr(), target->getArch(),
                              target->getFeatures(), acceleratorOut);
}
