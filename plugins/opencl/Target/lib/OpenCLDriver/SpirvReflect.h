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
// Reads the kernel signatures out of a SPIR-V module. `M_driver_queue_execute`
// needs to know which parameters are pointers and how many bytes a value
// takes, and the runtime cannot tell it: PoCL answers `clGetKernelArgInfo`
// with CL_KERNEL_ARG_INFO_NOT_AVAILABLE for a program built from IL.
//
// A struct, array or vector value is sized with the natural layout: each
// member at the next multiple of its own alignment, and the size rounded up to
// the largest member alignment. That is the layout OpenCL C gives such a type
// (OpenCL C 3.0, "Alignment of Types"), and the layout the HAL's host-side
// encoder copies a Mojo struct with, since `size_of` under the device data
// layout gives every scalar and pointer its own size as its alignment.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_SPIRVREFLECT_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_SPIRVREFLECT_H

#include "HAL/M_driver_common.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

constexpr uint32_t kSpirvMagic = 0x07230203;
constexpr uint32_t kSpirvStorageClassCrossWorkgroup = 5;
constexpr uint32_t kSpirvStorageClassGeneric = 8;
constexpr uint32_t kSpirvAddressingModelPhysical64 = 2;

enum class SpirvParamKind {
  /// An `OpTypePointer`; `storageClass` says which.
  Pointer,
  /// An `OpTypeInt` or `OpTypeFloat`, or an `OpTypeStruct`, `OpTypeArray` or
  /// `OpTypeVector` built from them and from pointers, passed by value;
  /// `byteSize` is its size in bytes.
  Value,
  /// Anything else, such as a runtime array. Recorded rather than rejected so
  /// that a module with such a kernel still loads; launching that kernel fails
  /// instead.
  Other,
};

struct SpirvParam {
  SpirvParamKind kind = SpirvParamKind::Other;
  uint32_t storageClass = 0;
  /// For a Pointer, the pointer width of the addressing model.
  uint32_t byteSize = 0;
  /// Natural alignment in bytes, used to lay out the aggregates that contain
  /// this type.
  uint32_t alignment = 0;
  /// A Value aggregate with a pointer member at any depth. The runtime cannot
  /// see that pointer, so the driver tells it that the kernel may reach
  /// device memory indirectly.
  bool holdsPointer = false;
};

struct SpirvEntryPoint {
  std::string name;
  std::vector<SpirvParam> params;
};

struct SpirvModule {
  /// `Kernel` entry points only, in module order.
  std::vector<SpirvEntryPoint> entryPoints;
  uint32_t addressingModel = 0;
  bool usesGenericPointer = false;

  const SpirvEntryPoint *findEntryPoint(const std::string &name) const;
};

/// Parses `size` bytes at `data`, which need not be aligned. Returns
/// M_DRIVER_STATUS_INCOMPATIBLE when the bytes do not start with the SPIR-V
/// magic number in host byte order, and M_DRIVER_STATUS_BAD_BUNDLE when the
/// module is truncated or malformed. Never reads outside `[data, data+size)`.
M_driver_status_t parseSpirv(const void *data, size_t size, SpirvModule &out);

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_SPIRVREFLECT_H
