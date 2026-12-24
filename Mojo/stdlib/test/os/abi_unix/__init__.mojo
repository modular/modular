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
"""C ABI manifest: the `std.os` and `std.stat` mirrors.

`std.os` reads `struct stat` and `struct dirent` through one mirror per
target, so the manifest selects the target's. Each OS's generator runs on that
OS, and Linux's runs on the target's architecture (CI builds natively, and the
`remote-intel` and `remote-graviton` configs execute on their target's
architecture), so the x86_64 or aarch64 `stat` mirror resolves to the target's.
"""

from test_utils.cabi_check import AbiConstant, AbiTypedefLike

from std.builtin.rebind import downcast
from std.os import SEEK_CUR, SEEK_END, SEEK_SET
from std.os._linux_aarch64 import _CStat as _LinuxAarch64Stat
from std.os._linux_x86 import _CStat as _LinuxX86Stat
from std.os._macos import _CStat as _MacOSStat
from std.os.os import _DirentLinux, _DirentMacOS
from std.stat import (
    S_IFBLK,
    S_IFCHR,
    S_IFDIR,
    S_IFIFO,
    S_IFLNK,
    S_IFMT,
    S_IFREG,
    S_IFSOCK,
)
from std.sys import CompilationTarget
from std.sys.info import platform_type_map

comptime _CStat = platform_type_map[
    linux=downcast[
        _LinuxX86Stat if CompilationTarget.is_x86() else _LinuxAarch64Stat,
        AnyType,
    ],
    macos=_MacOSStat,
]
"""The target's `struct stat` mirror."""

comptime _Dirent = platform_type_map[linux=_DirentLinux, macos=_DirentMacOS]
"""The target's `struct dirent` mirror."""

comptime CABI_INCLUDES: List[StaticString] = [
    "<dirent.h>",
    "<stdio.h>",
    "<sys/stat.h>",
]
"""The headers that declare the C side."""

comptime CABI_STRUCTS = TypeList.Of[Trait=AnyType, _CStat, _Dirent]()
"""The struct mirrors to check."""

comptime CABI_TYPEDEFS = TypeList.Of[Trait=AbiTypedefLike]()
"""The type aliases to check."""

# `std.stat` compares the mode bits as `Int`s.
comptime CABI_CONSTANTS = [
    AbiConstant("SEEK_SET", SEEK_SET),
    AbiConstant("SEEK_CUR", SEEK_CUR),
    AbiConstant("SEEK_END", SEEK_END),
    AbiConstant("S_IFMT", Int64(S_IFMT)),
    AbiConstant("S_IFDIR", Int64(S_IFDIR)),
    AbiConstant("S_IFCHR", Int64(S_IFCHR)),
    AbiConstant("S_IFBLK", Int64(S_IFBLK)),
    AbiConstant("S_IFREG", Int64(S_IFREG)),
    AbiConstant("S_IFIFO", Int64(S_IFIFO)),
    AbiConstant("S_IFLNK", Int64(S_IFLNK)),
    AbiConstant("S_IFSOCK", Int64(S_IFSOCK)),
]
"""The constants to check."""
