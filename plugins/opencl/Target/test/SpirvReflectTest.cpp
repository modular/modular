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
// Unit cases for the SPIR-V parser behind `M_driver_bundle_load`. The fixture
// modules come from this repository's LLVM; the malformed ones are built here
// word by word. Each input is copied into a buffer of exactly its size, so a
// read past the end lands outside the allocation.
//
//===----------------------------------------------------------------------===//

#include "plugins/opencl/Target/lib/OpenCLDriver/SpirvReflect.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kOpCapability = 17;
constexpr uint32_t kOpMemoryModel = 14;
constexpr uint32_t kOpEntryPoint = 15;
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

constexpr uint32_t kCapabilityKernel = 6;
constexpr uint32_t kCapabilityGenericPointer = 38;
constexpr uint32_t kExecutionModelKernel = 6;
constexpr uint32_t kMemoryModelOpenCL = 2;
constexpr uint32_t kStorageClassWorkgroup = 4;
constexpr uint32_t kAddressingModelPhysical32 = 1;

std::vector<char> readFixture(const char *envVar) {
  const char *path = std::getenv(envVar);
  if (path == nullptr || path[0] == '\0')
    return {};
  std::ifstream file(path, std::ios::binary);
  return std::vector<char>(std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>());
}

/// Parses `size` bytes of `data` from a heap copy of exactly that size.
M_driver_status_t parseCopy(const void *data, size_t size, SpirvModule &out) {
  std::unique_ptr<char[]> copy(new char[size == 0 ? 1 : size]);
  if (size != 0)
    std::memcpy(copy.get(), data, size);
  return parseSpirv(copy.get(), size, out);
}

M_driver_status_t parseCopy(const std::vector<char> &bytes, SpirvModule &out) {
  return parseCopy(bytes.data(), bytes.size(), out);
}

/// Assembles a module one instruction at a time.
struct ModuleBuilder {
  explicit ModuleBuilder(uint32_t bound)
      : words{kSpirvMagic, 0x00010400, 0, bound, 0} {}

  void op(uint32_t opcode, std::initializer_list<uint32_t> operands) {
    words.push_back(static_cast<uint32_t>(operands.size() + 1) << 16 | opcode);
    words.insert(words.end(), operands);
  }

  /// OpEntryPoint with a literal name, NUL-terminated and padded to a word.
  void entryPoint(uint32_t function, const std::string &name) {
    size_t nameWords = name.size() / 4 + 1;
    std::vector<uint32_t> packed(nameWords, 0);
    std::memcpy(packed.data(), name.data(), name.size());
    words.push_back(static_cast<uint32_t>(3 + nameWords) << 16 | kOpEntryPoint);
    words.push_back(kExecutionModelKernel);
    words.push_back(function);
    words.insert(words.end(), packed.begin(), packed.end());
  }

  void memoryModelPhysical64() {
    op(kOpMemoryModel, {kSpirvAddressingModelPhysical64, kMemoryModelOpenCL});
  }

  M_driver_status_t parse(SpirvModule &out) const {
    return parseCopy(words.data(), words.size() * 4, out);
  }

  std::vector<uint32_t> words;
};

void expectPointer(const SpirvParam &param, uint32_t storageClass) {
  EXPECT_EQ(param.kind, SpirvParamKind::Pointer);
  EXPECT_EQ(param.storageClass, storageClass);
}

void expectValue(const SpirvParam &param, uint32_t byteSize,
                 bool holdsPointer = false) {
  EXPECT_EQ(param.kind, SpirvParamKind::Value);
  EXPECT_EQ(param.byteSize, byteSize);
  EXPECT_EQ(param.holdsPointer, holdsPointer);
}

/// A kernel `k` (function id 90) whose parameters have the given type ids,
/// after the types `declare` adds. Ids from 100 up are the parameters.
SpirvModule parseKernel(uint32_t addressingModel,
                        void (*declare)(ModuleBuilder &),
                        std::initializer_list<uint32_t> paramTypes) {
  ModuleBuilder builder(200);
  builder.op(kOpCapability, {kCapabilityKernel});
  builder.op(kOpMemoryModel, {addressingModel, kMemoryModelOpenCL});
  builder.entryPoint(90, "k");
  declare(builder);
  builder.op(kOpFunction, {1, 90, 0, 89});
  uint32_t id = 100;
  for (uint32_t type : paramTypes)
    builder.op(kOpFunctionParameter, {type, id++});
  builder.op(kOpFunctionEnd, {});
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_SUCCESS);
  return module;
}

TEST(SpirvReflectTest, VaddHasOneKernelWithThreeBuffersAndALength) {
  std::vector<char> spirv = readFixture("OPENCL_SPIRV_VADD");
  ASSERT_FALSE(spirv.empty()) << "OPENCL_SPIRV_VADD names no readable file";

  SpirvModule module;
  ASSERT_EQ(parseCopy(spirv, module), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(module.addressingModel, kSpirvAddressingModelPhysical64);
  EXPECT_FALSE(module.usesGenericPointer);
  ASSERT_EQ(module.entryPoints.size(), 1u);
  const SpirvEntryPoint &vadd = module.entryPoints[0];
  EXPECT_EQ(vadd.name, "vadd");
  ASSERT_EQ(vadd.params.size(), 4u);
  for (int i = 0; i < 3; i++)
    expectPointer(vadd.params[i], kSpirvStorageClassCrossWorkgroup);
  expectValue(vadd.params[3], 8);
  EXPECT_EQ(module.findEntryPoint("vadd"), &module.entryPoints[0]);
  EXPECT_EQ(module.findEntryPoint("vad"), nullptr);
}

// The helper taking a Generic pointer is not an entry point, so only the
// kernel is listed; the capability is still reported.
TEST(SpirvReflectTest, GenericTableReportsTheGenericPointerCapability) {
  std::vector<char> spirv = readFixture("OPENCL_SPIRV_GENERIC_TABLE");
  ASSERT_FALSE(spirv.empty())
      << "OPENCL_SPIRV_GENERIC_TABLE names no readable file";

  SpirvModule module;
  ASSERT_EQ(parseCopy(spirv, module), M_DRIVER_STATUS_SUCCESS);
  EXPECT_TRUE(module.usesGenericPointer);
  ASSERT_EQ(module.entryPoints.size(), 1u);
  const SpirvEntryPoint &gentab = module.entryPoints[0];
  EXPECT_EQ(gentab.name, "gentab");
  ASSERT_EQ(gentab.params.size(), 3u);
  expectPointer(gentab.params[0], kSpirvStorageClassCrossWorkgroup);
  expectPointer(gentab.params[1], kSpirvStorageClassCrossWorkgroup);
  expectValue(gentab.params[2], 8);
}

// Every prefix is either rejected or, when it stops at an instruction
// boundary before the entry point, a module with no kernel in it. None may
// report the kernel, whose function body the prefix cuts.
TEST(SpirvReflectTest, EveryTruncationOfVaddFailsCleanly) {
  std::vector<char> spirv = readFixture("OPENCL_SPIRV_VADD");
  ASSERT_FALSE(spirv.empty());
  int rejected = 0;
  for (size_t length = 0; length < spirv.size(); length++) {
    SpirvModule module;
    M_driver_status_t status = parseCopy(spirv.data(), length, module);
    if (status == M_DRIVER_STATUS_SUCCESS) {
      EXPECT_EQ(length % 4, 0u) << "length " << length;
      EXPECT_TRUE(module.entryPoints.empty()) << "length " << length;
      continue;
    }
    rejected++;
    if (length < 4)
      EXPECT_EQ(status, M_DRIVER_STATUS_INCOMPATIBLE) << "length " << length;
    else
      EXPECT_EQ(status, M_DRIVER_STATUS_BAD_BUNDLE) << "length " << length;
  }
  EXPECT_GT(rejected, static_cast<int>(spirv.size()) - 16);
}

TEST(SpirvReflectTest, ABadMagicIsIncompatible) {
  std::vector<char> spirv = readFixture("OPENCL_SPIRV_VADD");
  ASSERT_GE(spirv.size(), 4u);
  SpirvModule module;

  uint32_t bad = 0x12345678;
  std::memcpy(spirv.data(), &bad, sizeof(bad));
  EXPECT_EQ(parseCopy(spirv, module), M_DRIVER_STATUS_INCOMPATIBLE);

  // A module written in the other byte order.
  uint32_t swapped = 0x03022307;
  std::memcpy(spirv.data(), &swapped, sizeof(swapped));
  EXPECT_EQ(parseCopy(spirv, module), M_DRIVER_STATUS_INCOMPATIBLE);

  EXPECT_EQ(parseSpirv(nullptr, 0, module), M_DRIVER_STATUS_INCOMPATIBLE);
}

TEST(SpirvReflectTest, AWordCountOfZeroIsMalformed) {
  ModuleBuilder builder(16);
  builder.op(kOpCapability, {kCapabilityKernel});
  builder.words.push_back(kOpCapability);
  builder.words.push_back(kCapabilityKernel);
  builder.memoryModelPhysical64();
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

TEST(SpirvReflectTest, AWordCountPastTheEndIsMalformed) {
  ModuleBuilder builder(16);
  builder.memoryModelPhysical64();
  builder.words.push_back(9u << 16 | kOpCapability);
  builder.words.push_back(kCapabilityKernel);
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

// A function carrying an out-of-bound id fails its own check, so the entry
// point's check cannot be isolated from the later lookup; the valid kernel
// beside it makes sure the lookup is the only other way to fail.
TEST(SpirvReflectTest, AnEntryPointFunctionIdOutOfBoundIsMalformed) {
  for (uint32_t function : {0u, 16u, 0xffffffffu}) {
    ModuleBuilder builder(16);
    builder.memoryModelPhysical64();
    builder.entryPoint(5, "ok");
    builder.entryPoint(function, "k");
    builder.op(kOpFunction, {1, 5, 0, 9});
    builder.op(kOpFunctionEnd, {});
    SpirvModule module;
    EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE)
        << "function id " << function;
  }
}

// No entry point refers to the function, so only its id check can fail.
TEST(SpirvReflectTest, AFunctionIdOutOfBoundIsMalformed) {
  for (uint32_t function : {0u, 16u, 0xffffffffu}) {
    ModuleBuilder builder(16);
    builder.memoryModelPhysical64();
    builder.op(kOpFunction, {1, function, 0, 9});
    builder.op(kOpFunctionEnd, {});
    SpirvModule module;
    EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE)
        << "function id " << function;
  }
}

TEST(SpirvReflectTest, AnEntryPointWithNoFunctionIsMalformed) {
  ModuleBuilder builder(16);
  builder.memoryModelPhysical64();
  builder.entryPoint(5, "k");
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

TEST(SpirvReflectTest, AnUnterminatedEntryPointNameIsMalformed) {
  ModuleBuilder builder(16);
  builder.memoryModelPhysical64();
  builder.words.push_back(4u << 16 | kOpEntryPoint);
  builder.words.push_back(kExecutionModelKernel);
  builder.words.push_back(5);
  builder.words.push_back(0x64636261); // "abcd", no terminator
  // The function exists, so the missing terminator is the only fault.
  builder.op(kOpFunction, {1, 5, 0, 9});
  builder.op(kOpFunctionEnd, {});
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

// A name of 3 bytes ends in its first word; 4 bytes need a whole word of
// padding; 5 bytes cross into a second word.
TEST(SpirvReflectTest, EntryPointNamesKeepTheirExactLength) {
  for (const char *name : {"abc", "abcd", "abcde"}) {
    ModuleBuilder builder(16);
    builder.memoryModelPhysical64();
    builder.entryPoint(5, name);
    builder.op(kOpFunction, {1, 5, 0, 9});
    builder.op(kOpFunctionEnd, {});
    SpirvModule module;
    ASSERT_EQ(builder.parse(module), M_DRIVER_STATUS_SUCCESS) << name;
    ASSERT_EQ(module.entryPoints.size(), 1u) << name;
    EXPECT_EQ(module.entryPoints[0].name, name);
  }
}

TEST(SpirvReflectTest, ADuplicateTypeIdIsMalformed) {
  ModuleBuilder builder(16);
  builder.memoryModelPhysical64();
  builder.op(kOpTypeInt, {2, 32, 0});
  builder.op(kOpTypeFloat, {2, 32});
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

// Only Kernel entry points can be launched through OpenCL.
TEST(SpirvReflectTest, ANonKernelEntryPointIsNotListed) {
  constexpr uint32_t kExecutionModelGLCompute = 5;
  ModuleBuilder builder(16);
  builder.memoryModelPhysical64();
  builder.op(kOpEntryPoint, {kExecutionModelGLCompute, 5, 0x00636261});
  builder.op(kOpFunction, {1, 5, 0, 9});
  builder.op(kOpFunctionEnd, {});
  SpirvModule module;
  ASSERT_EQ(builder.parse(module), M_DRIVER_STATUS_SUCCESS);
  EXPECT_TRUE(module.entryPoints.empty());
}

// The parser reports the addressing model; bundle_load decides what to
// accept.
TEST(SpirvReflectTest, APhysical32ModuleReportsItsAddressingModel) {
  ModuleBuilder builder(16);
  builder.op(kOpMemoryModel, {kAddressingModelPhysical32, kMemoryModelOpenCL});
  SpirvModule module;
  ASSERT_EQ(builder.parse(module), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(module.addressingModel, kAddressingModelPhysical32);
}

TEST(SpirvReflectTest, AModuleWithoutAMemoryModelIsMalformed) {
  ModuleBuilder builder(16);
  builder.op(kOpCapability, {kCapabilityKernel});
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

TEST(SpirvReflectTest, AGenericPointerCapabilityIsReported) {
  ModuleBuilder builder(16);
  builder.op(kOpCapability, {kCapabilityKernel});
  builder.op(kOpCapability, {kCapabilityGenericPointer});
  builder.memoryModelPhysical64();
  SpirvModule module;
  ASSERT_EQ(builder.parse(module), M_DRIVER_STATUS_SUCCESS);
  EXPECT_TRUE(module.usesGenericPointer);
  EXPECT_TRUE(module.entryPoints.empty());
}

// Parameters resolve through their type ids, whatever order the types come
// in; a type the parser does not model is recorded as Other.
TEST(SpirvReflectTest, ParametersFollowTheirTypeIds) {
  ModuleBuilder builder(20);
  builder.op(kOpCapability, {kCapabilityKernel});
  builder.memoryModelPhysical64();
  builder.entryPoint(10, "k");
  builder.op(kOpTypeFloat, {3, 64});
  builder.op(kOpTypePointer, {4, kStorageClassWorkgroup, 3});
  builder.op(kOpTypeInt, {2, 16, 0});
  builder.op(kOpTypePointer, {5, kSpirvStorageClassGeneric, 2});
  builder.op(kOpFunction, {1, 10, 0, 9});
  builder.op(kOpFunctionParameter, {5, 11});
  builder.op(kOpFunctionParameter, {2, 12});
  builder.op(kOpFunctionParameter, {3, 13});
  builder.op(kOpFunctionParameter, {4, 14});
  builder.op(kOpFunctionParameter, {7, 15});
  builder.op(kOpFunctionEnd, {});

  SpirvModule module;
  ASSERT_EQ(builder.parse(module), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(module.entryPoints.size(), 1u);
  const std::vector<SpirvParam> &params = module.entryPoints[0].params;
  ASSERT_EQ(params.size(), 5u);
  expectPointer(params[0], kSpirvStorageClassGeneric);
  expectValue(params[1], 2);
  expectValue(params[2], 8);
  expectPointer(params[3], kStorageClassWorkgroup);
  EXPECT_EQ(params[4].kind, SpirvParamKind::Other);
}

TEST(SpirvReflectTest, AParameterTypeIdOutOfBoundIsMalformed) {
  ModuleBuilder builder(20);
  builder.memoryModelPhysical64();
  builder.entryPoint(10, "k");
  builder.op(kOpFunction, {1, 10, 0, 9});
  builder.op(kOpFunctionParameter, {20, 11});
  builder.op(kOpFunctionEnd, {});
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

TEST(SpirvReflectTest, AFunctionWithoutItsEndIsMalformed) {
  ModuleBuilder builder(20);
  builder.memoryModelPhysical64();
  builder.entryPoint(10, "k");
  builder.op(kOpFunction, {1, 10, 0, 9});
  SpirvModule module;
  EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE);
}

// Struct members sit at multiples of their own alignment and the size rounds
// up to the largest one, as the HAL lays out the Mojo struct it copies.
TEST(SpirvReflectTest, StructsAreSizedWithNaturalLayout) {
  SpirvModule module = parseKernel(
      kSpirvAddressingModelPhysical64,
      [](ModuleBuilder &b) {
        b.op(kOpTypeFloat, {2, 32});
        b.op(kOpTypeInt, {3, 32, 0});
        b.op(kOpTypeInt, {4, 8, 0});
        b.op(kOpTypeInt, {5, 16, 0});
        b.op(kOpTypeFloat, {6, 64});
        b.op(kOpTypePointer, {7, kSpirvStorageClassCrossWorkgroup, 4});
        b.op(kOpTypeStruct, {10, 2, 2});    // {f32, f32}
        b.op(kOpTypeStruct, {11, 3, 7});    // {i32, ptr}
        b.op(kOpTypeStruct, {12, 4, 6, 5}); // {i8, f64, i16}
        b.op(kOpTypeStruct, {13, 3, 4});    // {i32, i8}
        b.op(kOpTypeStruct, {14, 4, 13});   // {i8, {i32, i8}}
        b.op(kOpTypeStruct, {15, 4, 11});   // {i8, {i32, ptr}}
      },
      {10, 11, 12, 14, 15});
  ASSERT_EQ(module.entryPoints.size(), 1u);
  const std::vector<SpirvParam> &params = module.entryPoints[0].params;
  ASSERT_EQ(params.size(), 5u);
  expectValue(params[0], 8);
  expectValue(params[1], 16, /*holdsPointer=*/true);
  expectValue(params[2], 24);
  expectValue(params[3], 12);
  expectValue(params[4], 24, /*holdsPointer=*/true);
}

// An array is its element's size times a constant length; a vector of three
// takes the room of four, as in OpenCL C.
TEST(SpirvReflectTest, ArraysAndVectorsAreSized) {
  SpirvModule module = parseKernel(
      kSpirvAddressingModelPhysical64,
      [](ModuleBuilder &b) {
        b.op(kOpTypeInt, {2, 32, 0});
        b.op(kOpTypeInt, {3, 64, 0});
        b.op(kOpTypeFloat, {4, 32});
        b.op(kOpTypeInt, {5, 8, 0});
        b.op(kOpTypePointer, {6, kSpirvStorageClassCrossWorkgroup, 5});
        b.op(kOpConstant, {2, 20, 3});     // i32 3
        b.op(kOpConstant, {3, 21, 2, 0});  // i64 2
        b.op(kOpTypeArray, {10, 2, 20});   // [3 x i32]
        b.op(kOpTypeArray, {11, 6, 21});   // [2 x ptr]
        b.op(kOpTypeVector, {12, 4, 4});   // <4 x f32>
        b.op(kOpTypeVector, {13, 4, 3});   // <3 x f32>
        b.op(kOpTypeStruct, {14, 5, 12});  // {i8, <4 x f32>}
        b.op(kOpTypeStruct, {15, 10, 11}); // {[3 x i32], [2 x ptr]}
      },
      {10, 11, 12, 13, 14, 15});
  ASSERT_EQ(module.entryPoints.size(), 1u);
  const std::vector<SpirvParam> &params = module.entryPoints[0].params;
  ASSERT_EQ(params.size(), 6u);
  expectValue(params[0], 12);
  expectValue(params[1], 16, /*holdsPointer=*/true);
  expectValue(params[2], 16);
  expectValue(params[3], 16);
  expectValue(params[4], 32);
  expectValue(params[5], 32, /*holdsPointer=*/true);
}

TEST(SpirvReflectTest, APointerMemberTakesTheAddressingModelWidth) {
  SpirvModule module = parseKernel(
      kAddressingModelPhysical32,
      [](ModuleBuilder &b) {
        b.op(kOpTypeInt, {2, 32, 0});
        b.op(kOpTypePointer, {3, kSpirvStorageClassCrossWorkgroup, 2});
        b.op(kOpTypeStruct, {10, 2, 3});
      },
      {10});
  ASSERT_EQ(module.entryPoints.size(), 1u);
  ASSERT_EQ(module.entryPoints[0].params.size(), 1u);
  expectValue(module.entryPoints[0].params[0], 8, /*holdsPointer=*/true);
}

// What cannot be sized is Other, so only a launch of that kernel fails.
TEST(SpirvReflectTest, AggregatesThatCannotBeSizedAreOther) {
  SpirvModule module = parseKernel(
      kSpirvAddressingModelPhysical64,
      [](ModuleBuilder &b) {
        b.op(kOpTypeInt, {2, 32, 0});
        b.op(kOpTypeFloat, {3, 32});
        b.op(kOpTypeStruct, {4, 3, 3});
        b.op(kOpTypeStruct, {10, 2, 50}); // a member id with no type
        b.op(kOpTypeArray, {11, 2, 51});  // a length that is no constant
        b.op(kOpTypeStruct, {12});        // empty
        b.op(kOpTypeVector, {13, 4, 2});  // a vector of structs
        b.op(kOpConstant, {2, 20, 0});
        b.op(kOpTypeArray, {14, 2, 20}); // zero length
      },
      {10, 11, 12, 13, 14});
  ASSERT_EQ(module.entryPoints.size(), 1u);
  const std::vector<SpirvParam> &params = module.entryPoints[0].params;
  ASSERT_EQ(params.size(), 5u);
  for (const SpirvParam &param : params)
    EXPECT_EQ(param.kind, SpirvParamKind::Other);
}

TEST(SpirvReflectTest, StructArgFixtureHasTwoStructKernels) {
  std::vector<char> spirv = readFixture("OPENCL_SPIRV_STRUCT_ARG");
  ASSERT_FALSE(spirv.empty())
      << "OPENCL_SPIRV_STRUCT_ARG names no readable file";

  SpirvModule module;
  ASSERT_EQ(parseCopy(spirv, module), M_DRIVER_STATUS_SUCCESS);
  const SpirvEntryPoint *pair = module.findEntryPoint("struct_pair");
  ASSERT_NE(pair, nullptr);
  ASSERT_EQ(pair->params.size(), 2u);
  expectPointer(pair->params[0], kSpirvStorageClassCrossWorkgroup);
  expectValue(pair->params[1], 8);
  const SpirvEntryPoint *holder = module.findEntryPoint("struct_ptr");
  ASSERT_NE(holder, nullptr);
  ASSERT_EQ(holder->params.size(), 1u);
  expectValue(holder->params[0], 16, /*holdsPointer=*/true);
}

// The Kernel environment has vectors of 2, 3, 4, 8 and 16 components only;
// any other count is a malformed module, not a kernel to refuse at launch.
TEST(SpirvReflectTest, AVectorOfSixComponentsIsMalformed) {
  for (uint32_t count : {6u, 5u, 32u, 1u}) {
    ModuleBuilder builder(20);
    builder.memoryModelPhysical64();
    builder.op(kOpTypeInt, {2, 16, 0});
    builder.op(kOpTypeVector, {3, 2, count});
    SpirvModule module;
    EXPECT_EQ(builder.parse(module), M_DRIVER_STATUS_BAD_BUNDLE)
        << count << " components";
  }
}

TEST(SpirvReflectTest, OpenCLVectorSizesAreValues) {
  SpirvModule module = parseKernel(kSpirvAddressingModelPhysical64,
                                   [](ModuleBuilder &b) {
                                     b.op(kOpTypeInt, {2, 16, 0});
                                     b.op(kOpTypeVector, {10, 2, 2});
                                     b.op(kOpTypeVector, {11, 2, 8});
                                     b.op(kOpTypeVector, {12, 2, 16});
                                   },
                                   {10, 11, 12});
  ASSERT_EQ(module.entryPoints.size(), 1u);
  const std::vector<SpirvParam> &params = module.entryPoints[0].params;
  ASSERT_EQ(params.size(), 3u);
  expectValue(params[0], 4);
  expectValue(params[1], 16);
  expectValue(params[2], 32);
}

} // namespace
