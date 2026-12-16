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
"""QAIC vectorize test: proves vectorize works on NPU with HVX SIMD width.

Tests two scenarios:
1. Aligned buffer (128 elements = 4x HVX float32 width of 32)
2. Unaligned buffer (100 elements, exercises remainder handling)

Both tests compile a kernel that doubles each element using stdlib
``vectorize`` with SIMD-width closures, then verify results via
``assert_almost_equal``.

To run (requires QAIC hardware):
    mojo test_qaic_vectorize.mojo
"""

from std.testing import TestSuite
from std.algorithm.functional import vectorize

from qaic_max import DeviceContext  # extend DeviceContext


from qaic_test_utils import (
    alloc_sequential,
    compile_and_run_unary,
    verify_buffer_almost_equal,
)


# ===-----------------------------------------------------------------------===#
# Kernels
# ===-----------------------------------------------------------------------===#


def vectorize_mul2_128(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Doubles each element using stdlib vectorize with HVX SIMD width (128 elements, aligned).
    """

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def work[width: Int](i: Int) {var input, var output}:
        output.unsafe_store[width=width](
            i, input.unsafe_load[width=width](i) * 2.0
        )

    vectorize[32](128, work)


def vectorize_mul2_100(
    input: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Doubles each element using stdlib vectorize with HVX SIMD width (100 elements, unaligned).
    """

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def work[width: Int](i: Int) {var input, var output}:
        output.unsafe_store[width=width](
            i, input.unsafe_load[width=width](i) * 2.0
        )

    vectorize[32](100, work)


# ===-----------------------------------------------------------------------===#
# Test Runners
# ===-----------------------------------------------------------------------===#


def run_test_aligned() raises:
    """Tests vectorize with aligned buffer (128 elements = 4x HVX float32 width).
    """
    var n = 128
    var ctx = DeviceContext.qaic(device_id=0)

    var input_host = alloc_sequential[.float32](n, start=1)
    var output_host = compile_and_run_unary[vectorize_mul2_128](
        ctx, input_host.unsafe_ptr(), n
    )

    # Build expected: (i + 1) * 2.0
    var expected = alloc_sequential[.float32](n, start=1)
    for i in range(n):
        expected[i] = Float32((i + 1) * 2)

    verify_buffer_almost_equal(
        output_host.unsafe_ptr(), expected.unsafe_ptr(), n
    )


def run_test_unaligned() raises:
    """Tests vectorize with unaligned buffer (100 elements, not multiple of 32).
    """
    var n = 100
    var ctx = DeviceContext.qaic(device_id=0)

    var input_host = alloc_sequential[.float32](n, start=1)
    var output_host = compile_and_run_unary[vectorize_mul2_100](
        ctx, input_host.unsafe_ptr(), n
    )

    # Build expected: (i + 1) * 2.0
    var expected = alloc_sequential[.float32](n, start=1)
    for i in range(n):
        expected[i] = Float32((i + 1) * 2)

    verify_buffer_almost_equal(
        output_host.unsafe_ptr(), expected.unsafe_ptr(), n
    )


# ===-----------------------------------------------------------------------===#
# Main
# ===-----------------------------------------------------------------------===#


def test_qaic_vectorize() raises:
    print(
        "Test 1: Aligned buffer (128 elements, multiple of HVX float32"
        " width)..."
    )
    run_test_aligned()
    print("  PASSED")

    print("Test 2: Unaligned buffer (100 elements, remainder handling)...")
    run_test_unaligned()
    print("  PASSED")

    print()
    print("VECTORIZE TEST PASSED: all tests correct")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
