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

# RUN: not %mojo-no-debug %s 2>&1 | FileCheck %s
#
# A tile whose rank differs from the layout's is rejected at compile time.

from layout import ComptimeInt, Coord, row_major, two_level_layout_from_swizzle
from layout.swizzle import make_swizzle
from std.testing import assert_true


def main() raises:
    comptime swizzle = make_swizzle[num_rows=8, row_size=64, access_size=8]()
    comptime plain = row_major[64, 64]()
    comptime layout = two_level_layout_from_swizzle[type_of(plain), swizzle](
        plain
    )
    comptime box = Coord[ComptimeInt[8]].Ts
    # CHECK: TwoLevelLayout cannot tile a rank-2 layout with a rank-1 tile
    assert_true(type_of(layout).require_tile_shape[box]())
