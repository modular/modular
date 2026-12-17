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

# RUN: %mojo %s | FileCheck %s

from std.compile import compile_info
from std.sys import CompilationTarget, align_of
from layout import TileTensor, row_major


# hexagon target for aic100
comptime hexagon_target_v68 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "hexagon-unknown-unknown-elf", `,
        `arch = "hexagonv68", `,
        `features = "+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-long-calls", `,
        `data_layout =    "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048",`,
        `simd_bit_width = 1024,`,  # HVX length128b is 128 bytes = 1024 bits
        `index_bit_width = 32`,
        `> : !kgen.target`,
    ]
]()

# hexagon target for aic200
comptime hexagon_target_v81 = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "hexagon-unknown-unknown-elf", `,
        `arch = "hexagonv81", `,
        `features = "+hvx,+hvx-length128b,+hvx-qfloat,+hvxv81,+v81,-long-calls", `,
        `data_layout =    "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048",`,
        `simd_bit_width = 1024,`,  # HVX length128b is 128 bytes = 1024 bits
        `index_bit_width = 32`,
        `> : !kgen.target`,
    ]
]()


def add_simd_1d(
    input1: TileTensor[.float32, type_of(row_major[256]()), MutUnsafeAnyOrigin],
    input2: TileTensor[.float32, type_of(row_major[256]()), MutUnsafeAnyOrigin],
    output: TileTensor[.float32, type_of(row_major[256]()), MutUnsafeAnyOrigin],
):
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


def main() raises:
    # CHECK: target datalayout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048"
    # CHECK: target triple = "hexagon-unknown-unknown-elf"
    # CHECK: attributes #0 = { {{.*}} "target-features"="+hvx,+hvx-ieee-fp,+hvx-length128b,+hvxv68,+v68,-long-calls" }
    print(
        compile_info[
            add_simd_1d,
            compile_options="hexagon-autohvx=true",
            emission_kind="llvm",
            target=hexagon_target_v68,
        ]()
    )

    # CHECK: vadd
    # CHECK: .section	".note.GNU-stack","",@progbits
    print(
        compile_info[
            add_simd_1d,
            compile_options="hexagon-autohvx=true",
            emission_kind="asm",
            target=hexagon_target_v68,
        ]()
    )

    # CHECK: target datalayout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048"
    # CHECK: target triple = "hexagon-unknown-unknown-elf"
    # CHECK: attributes #0 = { {{.*}} "target-features"="+hvx,+hvx-length128b,+hvx-qfloat,+hvxv81,+v81,-long-calls" }
    print(
        compile_info[
            add_simd_1d,
            compile_options="hexagon-autohvx=true",
            emission_kind="llvm",
            target=hexagon_target_v81,
        ]()
    )

    # CHECK: vadd
    # CHECK: .section	".note.GNU-stack","",@progbits
    print(
        compile_info[
            add_simd_1d,
            compile_options="hexagon-autohvx=true",
            emission_kind="asm",
            target=hexagon_target_v81,
        ]()
    )
