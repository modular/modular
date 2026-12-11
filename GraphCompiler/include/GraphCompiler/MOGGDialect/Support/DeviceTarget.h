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

#ifndef GENERICML_GRAPHCOMPILER_MOGGSUPPORT_DEVICETARGET_H
#define GENERICML_GRAPHCOMPILER_MOGGSUPPORT_DEVICETARGET_H

#include "Support/ErrorOr.h"
#include "Support/SymbolExport.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/TargetParser/Triple.h"

#include <string>

namespace M::MOGG {

/// A compilation target in its serialized form
/// `triple;cpu;features[;accelerator]`, where `features` is a comma-separated
/// list of `+name` / `-name` entries.
struct MODULAR_CXX_EXPORT DeviceTarget {
  llvm::Triple triple;
  /// The CPU, as LLVM's `-mcpu` names it. A name this LLVM does not know is
  /// kept as written, since another LLVM may have written it.
  std::string cpu;
  /// The resolved state of every feature the CPU implies or the target names.
  /// On triples with CPU feature tables (x86, aarch64) a CPU default the
  /// target turns off stays as a false entry; other false entries are dropped,
  /// so equal targets have equal maps.
  llvm::StringMap<bool> features;
  /// `vendor:arch` of the accelerator (`nvidia:sm_90a`), or empty.
  std::string accelerator;

  /// Builds a target from its fields, resolving \p features (the
  /// comma-separated `+name` / `-name` list) against \p cpu's defaults.
  static DeviceTarget create(llvm::StringRef triple, llvm::StringRef cpu,
                             llvm::StringRef features,
                             llvm::StringRef accelerator = "");

  /// Parses the serialized form. Fails, with the reason, if it has fewer than
  /// three or more than four `;`-separated fields.
  static ErrorOr<DeviceTarget> parse(llvm::StringRef serialized);

  /// The enabled features, sorted.
  llvm::SmallVector<llvm::StringRef> getEnabledFeatures() const;

  /// Prints the canonical form: the enabled features sorted as `+name`, then
  /// the CPU defaults that are off as `-name`. `parse(print())` returns an
  /// equal target. The expansion comes from LLVM's processor tables, so the
  /// text is stable only for a given LLVM: never use it as durable identity.
  std::string print() const;

  bool operator==(const DeviceTarget &other) const = default;
};

/// Returns true if an artifact compiled for `artifact` can run on `hardware`.
///
/// Requires equal triples, the artifact's enabled features to be a subset of
/// the hardware's, equal accelerators (both absent counts as equal), and a CPU
/// that the hardware's CPU covers:
/// - x86-64: the generic levels `x86-64 < x86-64-v2 < x86-64-v3 < x86-64-v4`
///   sit below every specific CPU; a level runs on any CPU at or above it.
/// - aarch64 (Linux and macOS): `generic` sits below every CPU. LLVM has no
///   generic levels between it and specific CPUs.
/// - Two different specific CPUs are unordered on every triple, since one's
///   feature list does not say what the other schedules for.
/// Accelerators compare by exact `vendor:arch`, because each MEF holds code for
/// one arch: a CUDA cubin assembled for one `sm_*` (an `a` variant runs only
/// on that arch), an AMD code object for one `gfx*` (no generic targets are
/// built), and a metallib for one Apple GPU family and Metal language level.
MODULAR_CXX_EXPORT bool targetCanRun(const DeviceTarget &hardware,
                                     const DeviceTarget &artifact);

/// Returns the target the compiler generates code for on one device, resolved
/// the way codegen resolves it (`getHostTargetInfoAttr`): the host's triple,
/// CPU and features, after any virtual CPU target. A CUDA or HIP device adds
/// its own `vendor:arch` from \p archName, so each GPU on a node with mixed
/// GPUs gets its own architecture. Another non-CPU API adds the accelerator
/// the compiler finds. \p api is a driver API name (`cpu`, `cuda`, `hip`,
/// ...); \p archName is ignored unless the API is CUDA or HIP.
///
/// Fails if the compiler cannot resolve the target, or if a non-CPU device
/// gets no accelerator.
MODULAR_CXX_EXPORT ErrorOr<DeviceTarget>
resolveDeviceTarget(llvm::StringRef api, llvm::StringRef archName);

} // namespace M::MOGG

#endif // GENERICML_GRAPHCOMPILER_MOGGSUPPORT_DEVICETARGET_H
