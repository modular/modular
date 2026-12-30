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

# RUN: %mojo-build --emit=asm --target-triple=hexagon-unknown-elf --target-cpu=hexagonv68 --target-features="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-long-calls" %s -o - | FileCheck %s --check-prefix=CHECK-ASM
# RUN: %mojo-build --emit=llvm --target-triple=hexagon-unknown-elf --target-features="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-long-calls" %s -o - | FileCheck %s --check-prefix=CHECK-LL
# RUN: kgen --emit=llvm --target-triple=hexagon-unknown-elf --target-features="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-long-calls" %s -o - | FileCheck %s --check-prefix=CHECK-LL

from std.sys import align_of
from layout import TileTensor, row_major


@export
def add_simd_1d(
    input1: TileTensor[.float32, type_of(row_major[256]()), MutUnsafeAnyOrigin],
    input2: TileTensor[.float32, type_of(row_major[256]()), MutUnsafeAnyOrigin],
    output: TileTensor[.float32, type_of(row_major[256]()), MutUnsafeAnyOrigin],
) abi(.mojo):
    # Process chunks of SIMD width
    for i in range(0, 256, 32):
        var x_vec = input1.load[
            width=32, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        var y_vec = input2.load[
            width=32, alignment=align_of[type_of(input1).dtype]()
        ]((i,))
        var res_vec = x_vec + y_vec
        output.store[width=32, alignment=align_of[type_of(output).dtype]()](
            (i,),
            res_vec,
        )


# CHECK-ASM: vadd
# CHECK-ASM: .section	".note.GNU-stack","",@progbits

# COM: test default cpu for hexagon which should be "hexagonv68"
# CHECK-LL: attributes #0 = { {{.*}}"target-cpu"="hexagonv68" "target-features"="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-long-calls" }
