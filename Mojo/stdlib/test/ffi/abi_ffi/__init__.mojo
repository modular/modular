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
"""C ABI manifest: the `std.ffi` C type aliases and `dlopen` flags."""

from test_utils.cabi_check import AbiConstant, AbiTypedef, AbiTypedefLike

from std.ffi import (
    RTLD,
    c_char,
    c_double,
    c_float,
    c_int,
    c_long,
    c_long_long,
    c_pid_t,
    c_short,
    c_size_t,
    c_ssize_t,
    c_uchar,
    c_uint,
    c_ulong,
    c_ulong_long,
    c_ushort,
)

comptime CABI_INCLUDES: List[StaticString] = [
    "<dlfcn.h>",
    "<stddef.h>",
    "<sys/types.h>",
]
"""The headers that declare the C side."""

comptime CABI_STRUCTS = TypeList.Of[Trait=AnyType]()
"""The struct mirrors to check."""

comptime CABI_TYPEDEFS = TypeList.Of[
    Trait=AbiTypedefLike,
    AbiTypedef["char", c_char],
    AbiTypedef["unsigned char", c_uchar],
    AbiTypedef["short", c_short],
    AbiTypedef["unsigned short", c_ushort],
    AbiTypedef["int", c_int],
    AbiTypedef["unsigned int", c_uint],
    AbiTypedef["long", c_long],
    AbiTypedef["unsigned long", c_ulong],
    AbiTypedef["long long", c_long_long],
    AbiTypedef["unsigned long long", c_ulong_long],
    AbiTypedef["float", c_float],
    AbiTypedef["double", c_double],
    AbiTypedef["size_t", c_size_t],
    AbiTypedef["ssize_t", c_ssize_t],
    AbiTypedef["pid_t", c_pid_t],
]()
"""The type aliases to check."""

# `dlopen` takes its flags as an `int`.
comptime CABI_CONSTANTS = [
    AbiConstant("RTLD_LAZY", c_int(RTLD.LAZY)),
    AbiConstant("RTLD_NOW", c_int(RTLD.NOW)),
    AbiConstant("RTLD_LOCAL", c_int(RTLD.LOCAL)),
    AbiConstant("RTLD_GLOBAL", c_int(RTLD.GLOBAL)),
    AbiConstant("RTLD_NODELETE", c_int(RTLD.NODELETE)),
]
"""The constants to check."""
