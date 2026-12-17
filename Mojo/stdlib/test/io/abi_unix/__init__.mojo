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
"""C ABI manifest: the `std.io` `open` flags."""

from test_utils.cabi_check import AbiConstant, AbiTypedefLike

from std.ffi import c_int
from std.io.file import (
    O_APPEND,
    O_CLOEXEC,
    O_CREAT,
    O_RDONLY,
    O_RDWR,
    O_TRUNC,
    O_WRONLY,
)

comptime CABI_INCLUDES: List[StaticString] = ["<fcntl.h>"]
"""The headers that declare the C side."""

comptime CABI_STRUCTS = TypeList.Of[Trait=AnyType]()
"""The struct mirrors to check."""

comptime CABI_TYPEDEFS = TypeList.Of[Trait=AbiTypedefLike]()
"""The type aliases to check."""

# `open` takes its flags as an `int`.
comptime CABI_CONSTANTS = [
    AbiConstant("O_RDONLY", c_int(O_RDONLY)),
    AbiConstant("O_WRONLY", c_int(O_WRONLY)),
    AbiConstant("O_RDWR", c_int(O_RDWR)),
    AbiConstant("O_CREAT", c_int(O_CREAT)),
    AbiConstant("O_TRUNC", c_int(O_TRUNC)),
    AbiConstant("O_APPEND", c_int(O_APPEND)),
    AbiConstant("O_CLOEXEC", c_int(O_CLOEXEC)),
]
"""The constants to check."""
