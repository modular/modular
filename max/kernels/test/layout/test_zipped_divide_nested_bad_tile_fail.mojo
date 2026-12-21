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

# A tile that doesn't split a nested mode `(4, 8)` on leaf boundaries:
# 3 cuts leaf 4 unevenly, 6 spans leaf 4 and part of leaf 8 but isn't a
# multiple of 4, and 64 is larger than the 32-element mode.

# RUN: not %mojo-no-debug -D tile=3 %s 2>&1 | FileCheck --check-prefix=CHECK3 %s
# RUN: not %mojo-no-debug -D tile=6 %s 2>&1 | FileCheck --check-prefix=CHECK6 %s
# RUN: not %mojo-no-debug -D tile=64 %s 2>&1 | FileCheck --check-prefix=CHECK64 %s

# CHECK3: zipped_divide: size 3 doesn't split nested mode 0 on leaf boundaries
# CHECK6: zipped_divide: size 6 doesn't split nested mode 0 on leaf boundaries
# CHECK64: zipped_divide: size 64 doesn't split nested mode 0 on leaf boundaries

from layout import Coord, Idx
from layout.layout import row_major_nested, zipped_divide
from std.sys.defines import get_defined_int


def main():
    comptime tile = get_defined_int["tile"]()
    var layout = row_major_nested(Coord(Coord(Idx[4], Idx[8]), Idx[6]))
    _ = zipped_divide[Coord(Idx[tile], Idx[6])](layout)
