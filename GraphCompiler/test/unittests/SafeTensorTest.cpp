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

#include "GraphCompiler/Support/SafeTensor/SafeTensor.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"

#include "gtest/gtest.h"
#include <string>

using namespace M;

template <size_t N>
M::Driver::DeviceBufferRef
getDeserializedBuffer(const char (&data)[N],
                      const M::Driver::DeviceContextRef &ctx) {
  // There's got to be an easier way to do this
  auto buffer = ctx->enqueueCreateBuffer(N);
  assert(!buffer.isError());
  auto copyResult = (*buffer)->copyFrom(data);
  assert(!copyResult.isError());
  auto syncResult = ctx->synchronize();
  assert(!syncResult.isError());
  return *buffer;
}

static std::string toString(const llvm::json::Value &value) {
  std::string str;
  llvm::raw_string_ostream os(str);
  value.print(os);
  return str;
}

static std::string toString(const SafeTensor::TensorInfo &info) {
  return toString(info.toJSON());
}

static M::Driver::DeviceContextRef makeCPU() {
  auto ctx = M::Driver::DeviceContext::create(M::Driver::Device::cpuAPI);
  assert(!ctx.isError());
  return *ctx;
}

TEST(SafeTensor, CanReadMetadata) {
  auto device = makeCPU();
  auto buffer = getDeserializedBuffer(
      "\x59\x00\x00\x00\x00\x00\x00\x00{\"test\":{\"dtype\":\"I32\",\"shape\":["
      "2,2],\"data_offsets\":[0,16]},\"__metadata__\":{\"foo\":\"bar\"}}"
      "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
      device);

  auto safeTensorOr = SafeTensor::get(device, buffer);
  ASSERT_FALSE(safeTensorOr.isError()) << safeTensorOr.getError();

  ASSERT_EQ(toString(safeTensorOr->getMetadata()), "{\"foo\":\"bar\"}");
}

TEST(SafeTensor, CanReadTensorInfo) {
  auto device = makeCPU();
  auto buffer = getDeserializedBuffer(
      "<\x00\x00\x00\x00\x00\x00\x00{\"test\":{\"dtype\":\"I32\",\"shape\":[2,"
      "2],\"data_offsets\":[0,16]}}"
      "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
      device);

  auto safeTensorOr = SafeTensor::get(device, buffer);
  ASSERT_FALSE(safeTensorOr.isError()) << safeTensorOr.getError();

  // llvm::outs() << "metadata = " << safeTensor.getMetadata() << "\n";
  auto tensorInfo = safeTensorOr->getTensorInfo("test");
  ASSERT_FALSE(tensorInfo.isError()) << tensorInfo.getError();
  ASSERT_EQ(toString(std::move(*tensorInfo)),
            "{\"data_offsets\":[0,16],\"dtype\":\"I32\",\"shape\":[2,2]}");

  ASSERT_EQ(tensorInfo->dtype, DType::si32);
  ASSERT_EQ(tensorInfo->shape, SmallVector<size_t>({2, 2}));
  ASSERT_EQ(tensorInfo->offsets.first, 0);
  ASSERT_EQ(tensorInfo->offsets.second, 16);

  ASSERT_EQ(tensorInfo->getSizeInBytes(), 16);
}

TEST(SafeTensor, HeaderTooSmall) {
  auto device = makeCPU();
  auto buffer = getDeserializedBuffer("", device);

  auto safeTensorOr = SafeTensor::get(device, buffer);
  ASSERT_TRUE(safeTensorOr.isError()) << safeTensorOr.getError();
  ASSERT_STREQ(safeTensorOr.getError(), "file is too small to be a safetensor");
}

TEST(SafeTensor, HeaderTooLarge) {
  auto device = makeCPU();
  auto buffer = getDeserializedBuffer(
      "<\x00\x00\x00\x00\xff\xff\xff{\"test\":{\"dtype\":\"I32\",\"shape\":[2,"
      "2],\"data_offsets\":[0,16]}}"
      "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
      device);

  auto safeTensorOr = SafeTensor::get(device, buffer);
  ASSERT_TRUE(safeTensorOr.isError()) << safeTensorOr.getError();
  ASSERT_STREQ(safeTensorOr.getError(),
               "header length is greater than the max header size");
}

TEST(SafeTensor, TensorInfoNotAnObject) {
  auto device = makeCPU();
  auto buffer = getDeserializedBuffer("\x10\x00\x00\x00\x00\x00\x00\x00"
                                      "{\"test\":5}      ",
                                      device);

  auto safeTensorOr = SafeTensor::get(device, buffer);
  ASSERT_TRUE(safeTensorOr.isError()) << safeTensorOr.getError();
  ASSERT_STREQ(safeTensorOr.getError(),
               "tensor info is not a JSON object: test");
}

TEST(SafeTensor, TensorOffsetsOutsideDataRegion) {
  auto device = makeCPU();
  auto buffer = getDeserializedBuffer(
      "<\x00\x00\x00\x00\x00\x00\x00"
      "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,18]}}"
      "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
      device);

  auto safeTensorOr = SafeTensor::get(device, buffer);
  ASSERT_TRUE(safeTensorOr.isError()) << safeTensorOr.getError();
  ASSERT_STREQ(safeTensorOr.getError(),
               "tensor 'test' has data_offsets outside the data region");
}

TEST(SafeTensor, ReadsF6AndC64Headers) {
  // Neither is a type MAX executes yet, but a checkpoint that declares one
  // must load: a loader compares header spellings against a contract.
  auto device = makeCPU();
  const std::string header =
      "{\"f6\":{\"dtype\":\"F6_E2M3\",\"shape\":[8],"
      "\"data_offsets\":[0,6]},\"c64\":{\"dtype\":\"C64\","
      "\"shape\":[1],\"data_offsets\":[6,14]}}";
  std::string blob(8, '\0');
  for (size_t i = 0; i < 8; ++i)
    blob[i] = static_cast<char>((header.size() >> (8 * i)) & 0xff);
  blob += header;
  blob.append(14, '\0');

  auto bufferOr = device->enqueueCreateBuffer(blob.size());
  ASSERT_FALSE(bufferOr.isError());
  ASSERT_FALSE((*bufferOr)->copyFrom(blob.data()));
  ASSERT_FALSE(device->synchronize());

  auto safeTensorOr = SafeTensor::get(device, *bufferOr);
  ASSERT_FALSE(safeTensorOr.isError());

  auto f6 = safeTensorOr->getTensorInfo("f6");
  ASSERT_FALSE(f6.isError());
  EXPECT_EQ(f6->dtype, DType::f6e2m3fn);
  EXPECT_EQ(f6->getSizeInBytes(), 6u);

  auto c64 = safeTensorOr->getTensorInfo("c64");
  ASSERT_FALSE(c64.isError());
  EXPECT_EQ(c64->dtype, DType::complex_f32);
  EXPECT_EQ(c64->getSizeInBytes(), 8u);
}
