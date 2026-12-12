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

from std.compile import compile_info


def test_compile_llvm() raises:
    def my_add_function[
        dtype: DType, size: Int
    ](x: SIMD[dtype, size], y: SIMD[dtype, size]) -> SIMD[dtype, size]:
        return x + y

    comptime func = my_add_function[.float32, 4]
    assert_true("fadd" in compile_info[func, emission_kind="llvm"]())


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
