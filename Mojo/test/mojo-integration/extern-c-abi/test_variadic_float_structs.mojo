# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
# C reference: c_abi_variadic_floats.c
# RUN: mkdir -p %t.dir
# RUN: mojo build -Xlinker $(dirname %s)/libc_abi_reference.lo %s -o %t.dir/test_variadic_float_structs
# RUN: %t.dir/test_variadic_float_structs | FileCheck %s

# Note: Variadic C functions require the numFixedArgs attribute on
# pop.external_call to generate correct LLVM IR with isVarArg=true.


# Test 1: 4-byte float struct
@fieldwise_init
struct FloatStruct4(TrivialRegisterPassable):
    var a: Float32


# CHECK: variadic_float_4byte: 11.5
def test_variadic_float_4byte():
    var s = FloatStruct4(10.5)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_float_4byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=FloatStruct4,
    ](Int(999), s)
    print("variadic_float_4byte:", result.a)


# Test 2: 8-byte float struct (two floats)
@fieldwise_init
struct FloatStruct8(TrivialRegisterPassable):
    var a: Float32
    var b: Float32


# CHECK: variadic_float_8byte: 11.5 21.5
def test_variadic_float_8byte():
    var s = FloatStruct8(10.5, 20.5)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_float_8byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=FloatStruct8,
    ](Int(999), s)
    print("variadic_float_8byte:", result.a, result.b)


# Test 3: 8-byte double struct
@fieldwise_init
struct DoubleStruct8(TrivialRegisterPassable):
    var a: Float64


# CHECK: variadic_double_8byte: 101.5
def test_variadic_double_8byte():
    var s = DoubleStruct8(100.5)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_double_8byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=DoubleStruct8,
    ](Int(999), s)
    print("variadic_double_8byte:", result.a)


# Test 4: 16-byte float struct (four floats)
@fieldwise_init
struct FloatStruct16(TrivialRegisterPassable):
    var a: Float32
    var b: Float32
    var c: Float32
    var d: Float32


# CHECK: variadic_float_16byte: 11.5 21.5 31.5 41.5
def test_variadic_float_16byte():
    var s = FloatStruct16(10.5, 20.5, 30.5, 40.5)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_float_16byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=FloatStruct16,
    ](Int(999), s)
    print("variadic_float_16byte:", result.a, result.b, result.c, result.d)


# Test 5: 16-byte double struct (two doubles)
@fieldwise_init
struct DoubleStruct16(TrivialRegisterPassable):
    var a: Float64
    var b: Float64


# CHECK: variadic_double_16byte: 101.5 201.5
def test_variadic_double_16byte():
    var s = DoubleStruct16(100.5, 200.5)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_double_16byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=DoubleStruct16,
    ](Int(999), s)
    print("variadic_double_16byte:", result.a, result.b)


# Test 6: 17-byte float struct (large, passed by pointer)
@fieldwise_init
struct FloatStruct17(TrivialRegisterPassable):
    var a: Float32
    var b: Float32
    var c: Float32
    var d: Float32
    var e: UInt8


# CHECK: variadic_float_17byte: 11.5 21.5 31.5 41.5 6
def test_variadic_float_17byte():
    var s = FloatStruct17(10.5, 20.5, 30.5, 40.5, 5)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_float_17byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=FloatStruct17,
    ](Int(999), s)
    print(
        "variadic_float_17byte:",
        result.a,
        result.b,
        result.c,
        result.d,
        Int(result.e),
    )


# Test 7: 24-byte double struct (an HFA over 16 bytes), then a double
@fieldwise_init
struct DoubleStruct24(TrivialRegisterPassable):
    var a: Float64
    var b: Float64
    var c: Float64


# CHECK: variadic_double_24byte: 1001.0 2001.0 3001.0
def test_variadic_double_24byte():
    var s = DoubleStruct24(1000.0, 2000.0, 3000.0)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_double_24byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=DoubleStruct24,
    ](Int32(999), s, Float64(1.0))
    print("variadic_double_24byte:", result.a, result.b, result.c)


# Test 8: 32-byte double struct (an HFA over 16 bytes), then a double
@fieldwise_init
struct DoubleStruct32(TrivialRegisterPassable):
    var a: Float64
    var b: Float64
    var c: Float64
    var d: Float64


# CHECK: variadic_double_32byte: 1001.0 2001.0 3001.0 4001.0
def test_variadic_double_32byte():
    var s = DoubleStruct32(1000.0, 2000.0, 3000.0, 4000.0)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_double_32byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=DoubleStruct32,
    ](Int32(999), s, Float64(1.0))
    print("variadic_double_32byte:", result.a, result.b, result.c, result.d)


# Test 9: a double, two 128-bit vectors (a 16-byte-aligned HVA over 16
# bytes), then a double
@fieldwise_init
struct VectorStruct32(TrivialRegisterPassable):
    var a: SIMD[DType.float32, 4]
    var b: SIMD[DType.float32, 4]


# CHECK: variadic_vector_32byte: [4.0, 5.0, 6.0, 7.0] [8.0, 9.0, 10.0, 11.0]
def test_variadic_vector_32byte():
    var s = VectorStruct32(
        SIMD[DType.float32, 4](1.0, 2.0, 3.0, 4.0),
        SIMD[DType.float32, 4](5.0, 6.0, 7.0, 8.0),
    )
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_vector_32byte".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=VectorStruct32,
    ](Int32(999), Float64(1.0), s, Float64(2.0))
    print("variadic_vector_32byte:", result.a, result.b)


# Test 10: a double, a 16-byte-aligned pair of doubles (an HFA), then a double
@align(16)
@fieldwise_init
struct AlignedDoublePair(TrivialRegisterPassable):
    var a: Float64
    var b: Float64


# CHECK: variadic_aligned_double_pair: 13.0 23.0
def test_variadic_aligned_double_pair():
    var s = AlignedDoublePair(10.0, 20.0)
    var result = __mlir_op.`pop.external_call`[
        func="c_func_variadic_aligned_double_pair".value,
        numFixedArgs=__mlir_attr[`1 : index`],
        _type=AlignedDoublePair,
    ](Int32(999), Float64(1.0), s, Float64(2.0))
    print("variadic_aligned_double_pair:", result.a, result.b)


def main():
    test_variadic_float_4byte()
    test_variadic_float_8byte()
    test_variadic_double_8byte()
    test_variadic_float_16byte()
    test_variadic_double_16byte()
    test_variadic_float_17byte()
    test_variadic_double_24byte()
    test_variadic_double_32byte()
    test_variadic_vector_32byte()
    test_variadic_aligned_double_pair()
