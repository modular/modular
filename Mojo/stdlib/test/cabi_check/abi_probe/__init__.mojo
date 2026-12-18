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
"""C ABI manifest: `<stdint.h>` declarations, for testing the checker."""

from test_utils.cabi_check import AbiConstant, AbiTypedef, AbiTypedefLike

comptime CABI_INCLUDES: List[StaticString] = ["<stdint.h>"]
"""The headers that declare the C side."""

comptime CABI_STRUCTS = TypeList.Of[Trait=AnyType]()
"""The struct mirrors to check."""

comptime CABI_TYPEDEFS = TypeList.Of[
    Trait=AbiTypedefLike,
    AbiTypedef["unsigned long long", UInt64],
    AbiTypedef["int8_t", Int8],
]()
"""The type aliases to check."""

# C gives `INT8_MIN` and `UINT16_MAX` the type `int`, so their mirrors are
# narrower, like a constant stored in a struct field. `UINT64_MAX` is
# negative as an `Int64`.
comptime CABI_CONSTANTS = [
    AbiConstant("INT8_MIN", Int8.min),
    AbiConstant("UINT16_MAX", UInt16.max),
    AbiConstant("UINT32_MAX", UInt32.max),
    AbiConstant("INT64_MIN", Int64.min),
    AbiConstant("UINT64_MAX", UInt64.max),
]
"""The constants to check."""
