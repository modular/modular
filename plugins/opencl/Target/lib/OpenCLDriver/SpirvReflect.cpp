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
// Opcodes and operand positions follow the SPIR-V specification (unified,
// section 2.3 "Physical Layout of a SPIR-V Module and Instruction" and
// section 3.52 "Instructions").
//
//===----------------------------------------------------------------------===//

#include "SpirvReflect.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace {

constexpr size_t kHeaderWords = 5;

constexpr uint32_t kOpLine = 8;
constexpr uint32_t kOpMemoryModel = 14;
constexpr uint32_t kOpEntryPoint = 15;
constexpr uint32_t kOpCapability = 17;
constexpr uint32_t kOpTypeInt = 21;
constexpr uint32_t kOpTypeFloat = 22;
constexpr uint32_t kOpTypeVector = 23;
constexpr uint32_t kOpTypeArray = 28;
constexpr uint32_t kOpTypeStruct = 30;
constexpr uint32_t kOpTypePointer = 32;
constexpr uint32_t kOpConstant = 43;
constexpr uint32_t kOpFunction = 54;
constexpr uint32_t kOpFunctionParameter = 55;
constexpr uint32_t kOpFunctionEnd = 56;
constexpr uint32_t kOpNoLine = 317;
constexpr uint32_t kOpTypeUntypedPointerKHR = 4417;

constexpr uint32_t kExecutionModelKernel = 6;
constexpr uint32_t kAddressingModelPhysical32 = 1;

/// Bounds every computed size, so that the sums and products below cannot
/// overflow 32 bits; no kernel argument comes near it.
constexpr uint64_t kMaxValueBytes = 1u << 20;
constexpr uint32_t kCapabilityGenericPointer = 38;

uint64_t alignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

/// A Value of `bytes` bytes with natural alignment `alignment`, or Other when
/// the size is out of range.
SpirvParam valueOf(uint64_t bytes, uint64_t alignment, bool holdsPointer) {
  SpirvParam param;
  if (bytes == 0 || bytes > kMaxValueBytes)
    return param;
  param.kind = SpirvParamKind::Value;
  param.byteSize = static_cast<uint32_t>(bytes);
  param.alignment = static_cast<uint32_t>(alignment);
  param.holdsPointer = holdsPointer;
  return param;
}

/// A member of an aggregate: a Value or a Pointer with a known size.
bool isSizedMember(const SpirvParam &param) {
  return param.kind != SpirvParamKind::Other && param.byteSize != 0 &&
         param.alignment != 0;
}

struct RawEntryPoint {
  std::string name;
  uint32_t function;
};

/// The module as raw words. Every accessor is given an index the caller has
/// already checked against `numWords`.
class Words {
public:
  Words(const void *data, size_t size)
      : bytes(static_cast<const unsigned char *>(data)), numWords(size / 4) {}

  uint32_t operator[](size_t index) const {
    uint32_t word;
    std::memcpy(&word, bytes + index * 4, sizeof(word));
    return word;
  }

  const unsigned char *bytes;
  size_t numWords;
};

} // namespace

const SpirvEntryPoint *
SpirvModule::findEntryPoint(const std::string &name) const {
  for (const SpirvEntryPoint &entryPoint : entryPoints)
    if (entryPoint.name == name)
      return &entryPoint;
  return nullptr;
}

M_driver_status_t parseSpirv(const void *data, size_t size, SpirvModule &out) {
  out = SpirvModule{};
  if (data == nullptr || size < sizeof(uint32_t))
    return M_DRIVER_STATUS_INCOMPATIBLE;
  Words words(data, size);
  if (words[0] != kSpirvMagic)
    return M_DRIVER_STATUS_INCOMPATIBLE;
  if (size % 4 != 0 || words.numWords < kHeaderWords)
    return M_DRIVER_STATUS_BAD_BUNDLE;

  // Every id is in [1, bound).
  const uint32_t bound = words[3];
  auto validId = [bound](uint32_t id) { return id != 0 && id < bound; };

  std::unordered_map<uint32_t, SpirvParam> types;
  // Integer constants of up to 64 bits, for array lengths.
  std::unordered_map<uint32_t, uint64_t> constants;
  std::unordered_map<uint32_t, uint32_t> intWidths;
  std::unordered_set<uint32_t> scalars;
  std::unordered_map<uint32_t, std::vector<uint32_t>> functionParamTypes;
  std::vector<RawEntryPoint> kernels;
  bool sawMemoryModel = false;
  // A module cut at an instruction boundary inside a function body would
  // otherwise parse, so every OpFunction must reach its OpFunctionEnd.
  bool inFunction = false;
  // The function whose OpFunctionParameter list is still open, or null once
  // any other instruction has closed it.
  std::vector<uint32_t> *openParams = nullptr;

  for (size_t pos = kHeaderWords; pos < words.numWords;) {
    const uint32_t first = words[pos];
    const size_t wordCount = first >> 16;
    const uint32_t opcode = first & 0xffffu;
    if (wordCount == 0 || wordCount > words.numWords - pos)
      return M_DRIVER_STATUS_BAD_BUNDLE;
    // Operand i of this instruction is words[pos + i], valid for i in
    // [1, wordCount).
    auto operand = [&](size_t i) { return words[pos + i]; };

    if (opcode != kOpFunctionParameter && opcode != kOpLine &&
        opcode != kOpNoLine)
      openParams = nullptr;

    switch (opcode) {
    case kOpCapability:
      if (wordCount < 2)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      if (operand(1) == kCapabilityGenericPointer)
        out.usesGenericPointer = true;
      break;

    case kOpMemoryModel:
      if (wordCount < 3 || sawMemoryModel)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      sawMemoryModel = true;
      out.addressingModel = operand(1);
      break;

    case kOpEntryPoint: {
      // Execution model, function id, then a NUL-terminated literal string
      // padded to a word boundary, then interface ids.
      if (wordCount < 4)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t function = operand(2);
      if (!validId(function))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const char *name =
          reinterpret_cast<const char *>(words.bytes + (pos + 3) * 4);
      const size_t maxLength = (wordCount - 3) * 4;
      const void *terminator = std::memchr(name, '\0', maxLength);
      if (terminator == nullptr)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      if (operand(1) == kExecutionModelKernel)
        kernels.push_back(
            {std::string(name, static_cast<const char *>(terminator) - name),
             function});
      break;
    }

    case kOpTypeInt:
    case kOpTypeFloat: {
      if (wordCount < 3 || (opcode == kOpTypeInt && wordCount < 4))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t id = operand(1);
      const uint32_t width = operand(2);
      if (!validId(id))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      SpirvParam param;
      if (width != 0 && width % 8 == 0 && width <= 64)
        param = valueOf(width / 8, width / 8, false);
      if (!types.emplace(id, param).second)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      if (opcode == kOpTypeInt)
        intWidths[id] = width;
      scalars.insert(id);
      break;
    }

    case kOpTypeVector: {
      // Result id, component type, component count. OpenCL C gives a
      // 3-component vector the size and alignment of a 4-component one. The
      // Kernel environment allows only OpenCL's vector sizes.
      if (wordCount < 4)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t id = operand(1);
      const uint32_t count = operand(3);
      if (!validId(id) ||
          (count != 2 && count != 3 && count != 4 && count != 8 && count != 16))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      SpirvParam param;
      auto component = types.find(operand(2));
      if (component != types.end() && scalars.count(operand(2)) != 0 &&
          component->second.kind == SpirvParamKind::Value) {
        const uint64_t bytes =
            uint64_t{component->second.byteSize} * (count == 3 ? 4 : count);
        param = valueOf(bytes, bytes, false);
      }
      if (!types.emplace(id, param).second)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      break;
    }

    case kOpTypeArray: {
      // Result id, element type, length (the id of a constant).
      if (wordCount < 4)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t id = operand(1);
      if (!validId(id))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      SpirvParam param;
      auto element = types.find(operand(2));
      auto length = constants.find(operand(3));
      if (element != types.end() && isSizedMember(element->second) &&
          length != constants.end() && length->second != 0 &&
          length->second <= kMaxValueBytes) {
        // An element's size is a multiple of its alignment, so the stride is
        // the size.
        const SpirvParam &e = element->second;
        param = valueOf(uint64_t{e.byteSize} * length->second, e.alignment,
                        e.holdsPointer || e.kind == SpirvParamKind::Pointer);
      }
      if (!types.emplace(id, param).second)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      break;
    }

    case kOpTypeStruct: {
      // Result id, then member types in order.
      if (wordCount < 2)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t id = operand(1);
      if (!validId(id))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      uint64_t offset = 0;
      uint64_t alignment = 1;
      bool holdsPointer = false;
      bool sized = wordCount > 2;
      for (size_t i = 2; i < wordCount && sized; ++i) {
        auto member = types.find(operand(i));
        if (member == types.end() || !isSizedMember(member->second)) {
          sized = false;
          break;
        }
        const SpirvParam &m = member->second;
        offset = alignUp(offset, m.alignment) + m.byteSize;
        alignment = std::max<uint64_t>(alignment, m.alignment);
        holdsPointer |= m.holdsPointer || m.kind == SpirvParamKind::Pointer;
        sized = offset <= kMaxValueBytes;
      }
      SpirvParam param;
      if (sized)
        param = valueOf(alignUp(offset, alignment), alignment, holdsPointer);
      if (!types.emplace(id, param).second)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      break;
    }

    case kOpConstant: {
      // Result type, result id, value words (low word first).
      if (wordCount < 4)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t id = operand(2);
      if (!validId(id))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      auto width = intWidths.find(operand(1));
      if (width == intWidths.end())
        break;
      uint64_t value = operand(3);
      if (width->second > 32) {
        if (wordCount < 5)
          return M_DRIVER_STATUS_BAD_BUNDLE;
        value |= uint64_t{operand(4)} << 32;
      }
      constants[id] = value;
      break;
    }

    case kOpTypePointer:
    case kOpTypeUntypedPointerKHR: {
      if (wordCount < 3 || (opcode == kOpTypePointer && wordCount < 4))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t id = operand(1);
      if (!validId(id))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      SpirvParam param;
      param.kind = SpirvParamKind::Pointer;
      param.storageClass = operand(2);
      // OpMemoryModel precedes every type, so the width is known here.
      param.byteSize = param.alignment =
          out.addressingModel == kAddressingModelPhysical32 ? 4 : 8;
      if (!types.emplace(id, param).second)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      break;
    }

    case kOpFunction: {
      // Result type, result id, function control, function type.
      if (wordCount < 5 || inFunction)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      inFunction = true;
      const uint32_t id = operand(2);
      if (!validId(id))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      auto [it, inserted] = functionParamTypes.try_emplace(id);
      if (!inserted)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      openParams = &it->second;
      break;
    }

    case kOpFunctionParameter: {
      // Result type, result id.
      if (wordCount < 3 || openParams == nullptr)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      const uint32_t type = operand(1);
      if (!validId(type) || !validId(operand(2)))
        return M_DRIVER_STATUS_BAD_BUNDLE;
      openParams->push_back(type);
      break;
    }

    case kOpFunctionEnd:
      if (!inFunction)
        return M_DRIVER_STATUS_BAD_BUNDLE;
      inFunction = false;
      break;

    default:
      break;
    }
    pos += wordCount;
  }

  if (!sawMemoryModel || inFunction)
    return M_DRIVER_STATUS_BAD_BUNDLE;

  out.entryPoints.reserve(kernels.size());
  for (RawEntryPoint &kernel : kernels) {
    auto function = functionParamTypes.find(kernel.function);
    if (function == functionParamTypes.end())
      return M_DRIVER_STATUS_BAD_BUNDLE;
    SpirvEntryPoint entryPoint;
    entryPoint.name = std::move(kernel.name);
    for (uint32_t type : function->second) {
      auto found = types.find(type);
      entryPoint.params.push_back(found == types.end() ? SpirvParam{}
                                                       : found->second);
    }
    out.entryPoints.push_back(std::move(entryPoint));
  }
  return M_DRIVER_STATUS_SUCCESS;
}
