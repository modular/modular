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
#
# Verifies that `chr()` aborts on values that are not Unicode code points,
# instead of wrapping them into a valid one. Negative values used to take the
# ASCII fast path (`UInt8(-161)` is 95, "_"), and values outside the 32-bit
# range used to be truncated by `UInt32(c)` (`Int.MIN` became 0).
#
# ===----------------------------------------------------------------------=== #

# RUN: not %mojo -D test=1 %s 2>&1 | FileCheck --check-prefix CHECK_1 %s
# RUN: not %mojo -D test=2 %s 2>&1 | FileCheck --check-prefix CHECK_2 %s
# RUN: not %mojo -D test=3 %s 2>&1 | FileCheck --check-prefix CHECK_3 %s
# RUN: not %mojo -D test=4 %s 2>&1 | FileCheck --check-prefix CHECK_4 %s
# RUN: not %mojo -D test=5 %s 2>&1 | FileCheck --check-prefix CHECK_5 %s
# RUN: not %mojo -D test=6 %s 2>&1 | FileCheck --check-prefix CHECK_6 %s

from std.sys import get_defined_int


def main() raises:
    comptime if get_defined_int["test"]() == 1:
        # Wrapped to 95 ("_") by the ASCII fast path.
        # CHECK_1: chr(-161) is not a valid Unicode codepoint
        _ = chr(-161)
    elif get_defined_int["test"]() == 2:
        # Wrapped to 255, which is not ASCII.
        # CHECK_2: chr(-1) is not a valid Unicode codepoint
        _ = chr(-1)
    elif get_defined_int["test"]() == 3:
        # The low 32 bits are 0, so it was truncated to "\0".
        # CHECK_3: chr(-9223372036854775808) is not a valid Unicode codepoint
        _ = chr(Int.MIN)
    elif get_defined_int["test"]() == 4:
        # 2**32 + 97: truncated to 97 ("a").
        # CHECK_4: chr(4294967393) is not a valid Unicode codepoint
        _ = chr(4294967393)
    elif get_defined_int["test"]() == 5:
        # One past the largest code point.
        # CHECK_5: chr(1114112) is not a valid Unicode codepoint
        _ = chr(0x110000)
    elif get_defined_int["test"]() == 6:
        # A surrogate is in range but is not a valid code point.
        # CHECK_6: chr(55296) is not a valid Unicode codepoint
        _ = chr(0xD800)
    else:
        comptime assert False, "unreachable!"
