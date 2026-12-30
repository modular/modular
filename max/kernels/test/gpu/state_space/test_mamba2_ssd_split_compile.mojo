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
"""Compiles the split Mamba-2 SSD scan for CUDA and HIP targets.

The wrapper dispatches the split kernel on every CUDA and HIP GPU, but CI
only runs it on some of them. This cross-compiles it for the others so a
codegen failure shows up here.
"""

from max.gpu.host import get_gpu_target
from max.gpu.host.compile import _compile_code
from layout import TileTensor, row_major
from state_space.mamba2_ssd_scan import (
    mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_dstate_split,
)
from std.sys import size_of
from std.testing import TestSuite, assert_true


def compile_split[
    target_name: StaticString,
    entry_marker: StaticString,
    DSTATE_SPLIT: Int = 8,
    CH_PER_THREAD: Int = 1,
]() raises:
    # The shapes only fix the layout types; nothing is launched, so host
    # memory stands in for device buffers.
    var x_h = List[BFloat16](length=1, fill=0)
    var i32_h = List[Int32](length=1, fill=0)
    var bool_h = List[Scalar[.bool]](length=1, fill=False)
    var u32_h = List[UInt32](length=1, fill=0)
    var pool_h = List[Float32](length=1, fill=0)
    var x_d = Span(x_h)
    var i32_d = Span(i32_h)
    var bool_d = Span(bool_h)
    var u32_d = Span(u32_h)
    var pool_d = Span(pool_h)
    comptime T3 = type_of(TileTensor(x_d, row_major(1, 1, 1)))
    comptime T1 = type_of(TileTensor(x_d, row_major(1)))
    comptime Pool = type_of(TileTensor(pool_d, row_major(1, 1, 1, 1)))
    _ = pool_d
    comptime Qsl = type_of(TileTensor(i32_d, row_major(1)))
    _ = i32_d
    comptime His = type_of(TileTensor(bool_d, row_major(1)))
    _ = bool_d
    var x_t = TileTensor(x_d, row_major(1, 1, 1))
    var dt_t = TileTensor(x_d, row_major(1, 1))
    var slots_t = TileTensor(u32_d, row_major(1))
    comptime elt = size_of[DType.bfloat16]()

    # B and C share x's shape, so x_fn stands in for both.
    def x_fn[
        width: Int, alignment: Int
    ](i: Int, j: Int, k: Int) {var x_t} -> SIMD[.bfloat16, width]:
        return x_t.load[width=width, alignment=alignment * elt]((i, j, k))

    def dt_fn[
        width: Int, alignment: Int
    ](i: Int, j: Int) {var dt_t} -> SIMD[.bfloat16, width]:
        return dt_t.load[width=width, alignment=alignment * elt]((i, j))

    def slot_fn[
        width: Int, alignment: Int
    ](b: Int) {var slots_t} -> SIMD[.uint32, width]:
        return slots_t.load[width=width]((b,))

    var asm = _compile_code[
        mamba2_ssd_chunk_scan_varlen_fwd_inplace_gpu_dstate_split[
            .bfloat16,
            .float32,
            128,
            DSTATE_SPLIT,
            T1.LayoutType,
            T1.LayoutType,
            T1.LayoutType,
            T3.LayoutType,
            Pool.LayoutType,
            Qsl.LayoutType,
            His.LayoutType,
            His.LayoutType,
            T3.Engine,
            type_of(x_fn),
            type_of(dt_fn),
            type_of(x_fn),
            type_of(x_fn),
            type_of(slot_fn),
            CH_PER_THREAD=CH_PER_THREAD,
        ],
        target=get_gpu_target[target_name](),
    ]()
    assert_true(entry_marker in asm, "no kernel entry for " + target_name)
    _ = x_fn
    _ = dt_fn
    _ = slot_fn


def test_compile_split_nvidia() raises:
    compile_split["sm_90a", ".entry"]()
    compile_split["sm_100a", ".entry"]()
    compile_split["sm_103a", ".entry"]()
    # The production dstate-128 tile on NVIDIA.
    compile_split["sm_90a", ".entry", 16, 4]()
    compile_split["sm_100a", ".entry", 16, 4]()


def test_compile_split_amd() raises:
    compile_split["mi300x", ".amdhsa_kernel"]()
    compile_split["mi355x", ".amdhsa_kernel"]()
    compile_split["mi455x", ".amdhsa_kernel"]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
