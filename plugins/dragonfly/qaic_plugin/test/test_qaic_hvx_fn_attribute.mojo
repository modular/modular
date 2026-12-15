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
"""Test the `hexagon_hvx` LLVM function attribute on a QAIC kernel.

Compile-only, no device. `@__llvm_metadata(`llvm.hexagon_hvx`)` lowers to a
`"hexagon_hvx"` LLVM function attribute, which Hexagon's `areInlineCompatible`
reads to refuse inlining such a function into a caller that carries no
annotation. The hardware provides a fixed number of HVX contexts, held by the
threads dedicated to HVX, so hand-written HVX reaching a thread that holds none
stalls there, and deadlocks if the two later meet at a barrier.

The rule is one-directional: an unmarked body merged into a marked caller is
harmless, so that direction still inlines.

To run:
    mojo test_qaic_hvx_fn_attribute.mojo
"""

from std.testing import TestSuite, assert_false, assert_true

from qaic_std.target import npu_work_range
from qaic_max.target import compile_info_npu

comptime N: Int = 256

# A call the optimizer left standing references the callee symbol, spelled
# `@"<module>::<callee>(`. Inlining removes that reference but names the merged
# basic blocks after the callee, so the bare name survives either way and only
# the `@"` sigil separates a real reference from a block label.
comptime HVX_HELPER_REF: StaticString = (
    '@"test_qaic_hvx_fn_attribute::scale_hvx('
)
comptime PLAIN_HELPER_REF: StaticString = (
    '@"test_qaic_hvx_fn_attribute::scale_plain('
)
comptime HVX_FN_ATTR: StaticString = '"hexagon_hvx"'


# ===-----------------------------------------------------------------------===#
# Kernels
# ===-----------------------------------------------------------------------===#


@__llvm_metadata(`llvm.hexagon_hvx`)
def scale_hvx(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Hand-vectorized helper: must not be merged into an unmarked caller."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        output.unsafe_offset(i)[] = a.unsafe_offset(i)[] * Float32(2)


def scale_plain(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Identical helper without the attribute, as the negative control."""
    var (start, end) = npu_work_range(N)
    for i in range(start, end):
        output.unsafe_offset(i)[] = a.unsafe_offset(i)[] * Float32(2)


def entry_unmarked_calls_hvx(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    scale_hvx(a, output)


@__llvm_metadata(`llvm.hexagon_hvx`)
def entry_hvx_calls_hvx(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    scale_hvx(a, output)


@__llvm_metadata(`llvm.hexagon_hvx`)
def entry_hvx_calls_plain(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    scale_plain(a, output)


def entry_unmarked_calls_plain(
    a: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
):
    scale_plain(a, output)


# ===-----------------------------------------------------------------------===#
# Tests
# ===-----------------------------------------------------------------------===#


def test_hvx_callee_is_not_inlined_into_unmarked_caller() raises:
    var ir = String(
        compile_info_npu[
            entry_unmarked_calls_hvx, emission_kind="llvm-opt"
        ]().asm
    )
    assert_true(HVX_FN_ATTR in ir)
    assert_true(HVX_HELPER_REF in ir)


def test_unmarked_callee_is_inlined_into_unmarked_caller() raises:
    # Negative control. The same shape without the attribute inlines, so the
    # surviving call above is attributable to the attribute and not to
    # something else blocking every inline at this optimization level.
    var ir = String(
        compile_info_npu[
            entry_unmarked_calls_plain, emission_kind="llvm-opt"
        ]().asm
    )
    assert_false(HVX_FN_ATTR in ir)
    assert_false(PLAIN_HELPER_REF in ir)


def test_hvx_callee_is_inlined_into_hvx_caller() raises:
    # Both sides hold a context, so merging them moves no HVX across a boundary.
    var ir = String(
        compile_info_npu[entry_hvx_calls_hvx, emission_kind="llvm-opt"]().asm
    )
    assert_true(HVX_FN_ATTR in ir)
    assert_false(HVX_HELPER_REF in ir)


def test_unmarked_callee_is_inlined_into_hvx_caller() raises:
    # The other direction of the same pair, which stays legal.
    var ir = String(
        compile_info_npu[entry_hvx_calls_plain, emission_kind="llvm-opt"]().asm
    )
    assert_true(HVX_FN_ATTR in ir)
    assert_false(PLAIN_HELPER_REF in ir)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
