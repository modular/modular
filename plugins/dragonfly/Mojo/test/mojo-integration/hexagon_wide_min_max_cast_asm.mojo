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

# Float `max`/`min` with a constant operand on a pair of HVX vectors, then a
# cast to an 8-bit type, must compile. A fused kernel builds this when its
# output is 8 bits wide: it runs at the output's vector width, which is twice
# the width of a float16 vector.

# RUN: %mojo-build --emit=asm --target-triple=hexagon-unknown-elf --target-cpu=hexagonv68 --target-features="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-small-data,-long-calls" %s -o - | FileCheck %s --check-prefix=CHECK-ASM

from std.math import max, min


@export
def max_const_cast_f16(
    input: ImmPointer[Float16, _],
    output: MutPointer[Int8, _],
) abi("Mojo"):
    var x = input.unsafe_load[width=128]()
    var clamped = max(x, SIMD[.float16, 128](0))
    output.unsafe_store(clamped.cast[.int8]())


@export
def min_const_cast_f16(
    input: ImmPointer[Float16, _],
    output: MutPointer[UInt8, _],
) abi("Mojo"):
    var x = input.unsafe_load[width=128]()
    var clamped = min(x, SIMD[.float16, 128](1))
    output.unsafe_store(clamped.cast[.uint8]())


# CHECK-ASM-DAG: = vmax({{.*}}.hf)
# CHECK-ASM-DAG: = vmin({{.*}}.hf)
