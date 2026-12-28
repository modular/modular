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

from std.testing import *
from std.testing import TestSuite

from std.compile import EmissionKind, compile_info
from std.sys import get_defined_string


def test_compile_llvm() raises:
    def my_add_function[
        dtype: DType, size: Int
    ](x: SIMD[dtype, size], y: SIMD[dtype, size]) -> SIMD[dtype, size]:
        return x + y

    comptime func = my_add_function[.float32, 4]
    assert_true("fadd" in compile_info[func, emission_kind=.llvm]())


def test_emission_kind_from_string_literal() raises:
    assert_equal(EmissionKind("asm"), EmissionKind.asm)
    assert_equal(EmissionKind("llvm"), EmissionKind.llvm)
    assert_equal(EmissionKind("llvm-bitcode"), EmissionKind.llvm_bitcode)
    assert_equal(EmissionKind("llvm-opt"), EmissionKind.llvm_opt)
    assert_equal(
        EmissionKind("llvm-opt-bitcode"), EmissionKind.llvm_opt_bitcode
    )
    assert_equal(EmissionKind("object"), EmissionKind.object)
    assert_not_equal(EmissionKind("llvm"), EmissionKind.llvm_opt)


def test_emission_kind_from_string() raises:
    assert_equal(EmissionKind.from_string["llvm-opt"](), EmissionKind.llvm_opt)

    # A `-D` define gives a `StaticString` that is not a literal. This one is
    # never set, so it takes its default.
    comptime emit = get_defined_string[
        "TEST_COMPILE_UNSET_EMISSION_KIND", "llvm-bitcode"
    ]()
    assert_equal(EmissionKind.from_string[emit](), EmissionKind.llvm_bitcode)

    def identity(x: Int) -> Int:
        return x

    var info = compile_info[
        identity, emission_kind=EmissionKind.from_string[emit]()
    ]()
    assert_equal(info.emission_kind, EmissionKind.llvm_bitcode)


def test_emission_kind_write_to() raises:
    assert_equal(String(EmissionKind.asm), "asm")
    assert_equal(String(EmissionKind.llvm), "llvm")
    assert_equal(String(EmissionKind.llvm_bitcode), "llvm-bitcode")
    assert_equal(String(EmissionKind.llvm_opt), "llvm-opt")
    assert_equal(String(EmissionKind.llvm_opt_bitcode), "llvm-opt-bitcode")
    assert_equal(String(EmissionKind.object), "object")


def test_emission_kind_kgen_id() raises:
    assert_equal(EmissionKind.asm._kgen_id(), 0)
    assert_equal(EmissionKind.llvm._kgen_id(), 1)
    assert_equal(EmissionKind.llvm_opt._kgen_id(), 2)
    assert_equal(EmissionKind.object._kgen_id(), 3)
    assert_equal(EmissionKind.llvm_bitcode._kgen_id(), 4)
    assert_equal(EmissionKind.llvm_opt_bitcode._kgen_id(), 5)


def test_compile_info_emission_kind() raises:
    def identity(x: Int) -> Int:
        return x

    var default_info = compile_info[identity]()
    assert_equal(default_info.emission_kind, EmissionKind.asm)

    var opt_info = compile_info[identity, emission_kind=.llvm_opt]()
    assert_equal(opt_info.emission_kind, EmissionKind.llvm_opt)

    # A string literal still converts to the matching case.
    var llvm_info = compile_info[identity, emission_kind=.llvm]()
    assert_true(llvm_info.emission_kind == "llvm")
    assert_true(llvm_info.emission_kind != "object")


def test_compile_bitcode() raises:
    def identity(value: Int) -> Int:
        return value

    var info = compile_info[identity, emission_kind="llvm-bitcode"]()
    var artifact = info.asm.as_bytes()
    assert_true(len(artifact) > 4)
    # Mach-O bitcode has a 20-byte wrapper before the bitstream.
    var offset = 20 if artifact[0] == Byte(0xDE) else 0
    assert_true(len(artifact) > offset + 4)
    assert_equal(artifact[offset], Byte(0x42))
    assert_equal(artifact[offset + 1], Byte(0x43))
    assert_equal(artifact[offset + 2], Byte(0xC0))
    assert_equal(artifact[offset + 3], Byte(0xDE))
    assert_true(Byte(0) in artifact)
    assert_equal(info.asm.unsafe_ptr().unsafe_offset(len(artifact))[], Byte(0))

    var name_size = info.module_name.byte_length()
    assert_true(name_size > 0)
    assert_equal(
        info.module_name.unsafe_ptr().unsafe_offset(name_size)[], Byte(0)
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
