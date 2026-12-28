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

from layout import Coord, Idx, row_major
from layout.layout import blocked_product


def main():
    var block = row_major(Coord(Idx[2], 3))
    var tiler = row_major[2, 2]()

    # CHECK: blocked_product: coalesce_output needs a fully static block and tiler
    _ = blocked_product[coalesce_output=True](block, tiler)
