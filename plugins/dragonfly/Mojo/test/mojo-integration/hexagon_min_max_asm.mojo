# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

# Float `max`/`min` on a full HVX vector must lower to the Hexagon `vmax`/`vmin`

# RUN: %mojo-build --emit=asm --target-triple=hexagon-unknown-elf --target-cpu=hexagonv68 --target-features="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-small-data,-long-calls" %s -o - | FileCheck %s --check-prefix=CHECK-ASM

from std.math import max, min
from std.sys import align_of
from layout import TileTensor, row_major


@export
def max_simd_1d(
    input1: TileTensor[.float32, type_of(row_major[256]()), MutAnyOrigin],
    input2: TileTensor[.float32, type_of(row_major[256]()), MutAnyOrigin],
    output: TileTensor[.float32, type_of(row_major[256]()), MutAnyOrigin],
) abi(.mojo):
    for i in range(0, 256, 32):
        var x = input1.load[
            width=32, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        var y = input2.load[
            width=32, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        output.store[width=32, alignment=align_of[type_of(output).dtype]()](
            (i,), max(x, y)
        )


@export
def min_simd_1d(
    input1: TileTensor[.float32, type_of(row_major[256]()), MutAnyOrigin],
    input2: TileTensor[.float32, type_of(row_major[256]()), MutAnyOrigin],
    output: TileTensor[.float32, type_of(row_major[256]()), MutAnyOrigin],
) abi(.mojo):
    for i in range(0, 256, 32):
        var x = input1.load[
            width=32, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        var y = input2.load[
            width=32, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        output.store[width=32, alignment=align_of[type_of(output).dtype]()](
            (i,), min(x, y)
        )


@export
def max_simd_1d_f16(
    input1: TileTensor[.float16, type_of(row_major[256]()), MutAnyOrigin],
    input2: TileTensor[.float16, type_of(row_major[256]()), MutAnyOrigin],
    output: TileTensor[.float16, type_of(row_major[256]()), MutAnyOrigin],
) abi(.mojo):
    for i in range(0, 256, 64):
        var x = input1.load[
            width=64, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        var y = input2.load[
            width=64, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        output.store[width=64, alignment=align_of[type_of(output).dtype]()](
            (i,), max(x, y)
        )


@export
def min_simd_1d_f16(
    input1: TileTensor[.float16, type_of(row_major[256]()), MutAnyOrigin],
    input2: TileTensor[.float16, type_of(row_major[256]()), MutAnyOrigin],
    output: TileTensor[.float16, type_of(row_major[256]()), MutAnyOrigin],
) abi(.mojo):
    for i in range(0, 256, 64):
        var x = input1.load[
            width=64, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        var y = input2.load[
            width=64, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        output.store[width=64, alignment=align_of[type_of(output).dtype]()](
            (i,), min(x, y)
        )


# CHECK-ASM-DAG: = vmax({{.*}}.sf)
# CHECK-ASM-DAG: = vmin({{.*}}.sf)
# CHECK-ASM-DAG: = vmax({{.*}}.hf)
# CHECK-ASM-DAG: = vmin({{.*}}.hf)
