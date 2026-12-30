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
"""C ABI manifest: the `std.pwd` mirrors."""

from test_utils.cabi_check import AbiConstant, AbiTypedefLike

from std.pwd._linux import _CPasswd as _LinuxPasswd
from std.pwd._macos import _CPasswd as _MacOSPasswd
from std.sys.info import platform_type_map

comptime _CPasswd = platform_type_map[linux=_LinuxPasswd, macos=_MacOSPasswd]
"""The target's `struct passwd` mirror."""

comptime CABI_INCLUDES: List[StaticString] = ["<pwd.h>"]
"""The headers that declare the C side."""

comptime CABI_STRUCTS = TypeList.Of[Trait=AnyType, _CPasswd]()
"""The struct mirrors to check."""

comptime CABI_TYPEDEFS = TypeList.Of[Trait=AbiTypedefLike]()
"""The type aliases to check."""

comptime CABI_CONSTANTS: List[AbiConstant] = []
"""The constants to check."""
