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
# NOTE: simd-packed-formatter.lldb sets a breakpoint on a hardcoded line number
# in this file. Update it when you change the lines in this file.

from std.memory import bitcast


def keep_alive[*Ts: AnyType](*args: *Ts):
    pass


def main():
    var b4 = SIMD[DType.bool, 4](True, False, True, True)
    var b16 = bitcast[DType.bool, 16](UInt16(0b1010_0000_0000_0101))
    var u4 = SIMD[DType._uint4, 4](1, 2, 3, 15)
    var u2 = SIMD[DType._uint2, 4](0, 1, 2, 3)
    var u1 = SIMD[DType._uint1, 4](1, 0, 1, 1)
    keep_alive(b4, b16, u4, u2, u1)  # breakpoint
