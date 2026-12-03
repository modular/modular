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
# C reference: c_abi_variadic_ints.c
# RUN: mkdir -p %t.dir
# RUN: mojo build -Xlinker $(dirname %s)/libc_abi_reference.lo %s -o %t.dir/test_variadic_promoted_ints
# RUN: %t.dir/test_variadic_promoted_ints | FileCheck %s

# A variadic integer narrower than C `int` is promoted to `int`, as in C. The
# sign of the value comes from its Mojo type, so the callee reads -1 for an
# `Int8` and 65535 for a `UInt16` with all bits set.


# CHECK: promoted_ints: -1 255 -32768 65535 1 0
def main():
    var out = Array[Int32, 6](fill=42)
    __mlir_op.`pop.external_call`[
        func="c_func_variadic_promoted_ints".value,
        numFixedArgs=__mlir_attr[`2 : index`],
        _type=None,
    ](
        out.unsafe_ptr(),
        Int32(6),
        Int8(-1),
        UInt8(255),
        Int16(-32768),
        UInt16(65535),
        True,
        False,
    )
    print("promoted_ints:", out[0], out[1], out[2], out[3], out[4], out[5])
