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

# The SM100 config heuristics are host code, so these checks run without a GPU.

from linalg.matmul.gpu.sm100_structured.fused_swiglu.config import (
    choose_swiglu_config,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.config import (
    choose_config,
)
from std.testing import TestSuite, assert_equal

comptime dtype = DType.bfloat16


def test_64_row_block_k_grouping() raises:
    # M=96 picks a 128x144 MMA on two CTAs, a 64x144 block per CTA. With
    # M < 128 `choose_config` prefetches weights and keeps the narrow
    # grouping; the SwiGLU kernel's shallower prefetch keeps the wide one.
    var swiglu = choose_swiglu_config[dtype, dtype, dtype](96, 10240, 4096)
    assert_equal(swiglu.mma_shape[0], 128)
    assert_equal(swiglu.mma_shape[1], 144)
    assert_equal(swiglu.cta_group, 2)
    assert_equal(swiglu.k_group_size, 2)

    var gemm = choose_config[dtype, dtype, dtype, True](96, 10240, 4096, 1)
    assert_equal(gemm.mma_shape[1], 144)
    assert_equal(gemm.cta_group, 2)
    assert_equal(gemm.k_group_size, 1)


def test_64_row_block_k_grouping_limit() raises:
    # A 64x176 block is past the 64x160 limit of the wide grouping.
    var swiglu = choose_swiglu_config[dtype, dtype, dtype](96, 12288, 4096)
    assert_equal(swiglu.mma_shape[1], 176)
    assert_equal(swiglu.cta_group, 2)
    assert_equal(swiglu.k_group_size, 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
