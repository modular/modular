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

"""Compiles the portable matmul kernel for GPU targets from the host.

The NVIDIA backend splits a global access into scalar ones unless the access
claims the alignment of the whole vector, so the assembly shows whether the
`aligned` instantiation makes that claim. No GPU is needed.
"""

from std.sys import size_of
from std.sys.info import CompilationTarget
from std.testing import TestSuite, assert_false, assert_true

from layout import row_major
from layout.tensor_engine import DefaultEngine
from linalg.matmul.gpu.portable import portable_gemm_kernel
from max.gpu.host.info import A100, B200, H100, MI300X, MI355X
from max.gpu.host.compile import _compile_code

comptime _Layout = type_of(row_major(0, 0))
comptime _Engine = DefaultEngine[element_width=1]


def _asm[
    target: CompilationTarget,
    c_type: DType,
    a_type: DType,
    b_type: DType,
    *,
    transpose_b: Bool,
    aligned: Bool,
]() -> String:
    comptime kernel = portable_gemm_kernel[
        c_type,
        a_type,
        b_type,
        _Layout,
        _Layout,
        _Layout,
        _Engine,
        _Engine,
        _Engine,
        64,
        64,
        16,
        4,
        4,
        4,
        transpose_b,
        aligned,
    ]
    return _compile_code[kernel, target=target]().asm


def _vector_accesses(asm: String, op: StaticString, bytes: Int) -> Int:
    """Returns how many `op` accesses of `bytes` bytes `asm` has, as NVPTX
    spells one as either two or four lanes."""
    return asm.count(String(op, ".v2.b", bytes * 4)) + asm.count(
        String(op, ".v4.b", bytes * 2)
    )


def _check_nvidia_accesses[a_type: DType, *, transpose_b: Bool]() raises:
    var aligned = _asm[
        B200, .float32, a_type, a_type, transpose_b=transpose_b, aligned=True
    ]()
    var unaligned = _asm[
        B200, .float32, a_type, a_type, transpose_b=transpose_b, aligned=False
    ]()
    # A load of four elements of A and one of B, and a store of four
    # `float32` accumulators.
    assert_true(
        _vector_accesses(aligned, "ld.global.nc", 4 * size_of[a_type]()) >= 2,
        "a vector load of A and of B in aligned",
    )
    assert_true(
        _vector_accesses(aligned, "st.global", 16) >= 1,
        "a vector store in aligned",
    )
    assert_false("ld.global.nc.v" in unaligned, "vector load in unaligned")
    assert_false("st.global.v" in unaligned, "vector store in unaligned")
    # The inputs are read-only, so every global load stays non-coherent.
    for asm in [aligned, unaligned]:
        assert_true(asm.count("ld.global") > 0)
        assert_true(asm.count("ld.global") == asm.count("ld.global.nc"))


def test_nvidia_vector_accesses() raises:
    _check_nvidia_accesses[.float32, transpose_b=False]()
    _check_nvidia_accesses[.bfloat16, transpose_b=True]()


def _compile_both[target: CompilationTarget]():
    comptime for aligned in [False, True]:
        _ = _asm[
            target,
            .float32,
            .float32,
            .float32,
            transpose_b=False,
            aligned=aligned,
        ]()
        _ = _asm[
            target,
            .float32,
            .bfloat16,
            .bfloat16,
            transpose_b=True,
            aligned=aligned,
        ]()


def test_cross_compile() raises:
    _compile_both[A100]()
    _compile_both[H100]()
    _compile_both[MI300X]()
    _compile_both[MI355X]()
    # The dispatch also sends integer inputs to this kernel. The GPU test runs
    # them on AMD and Apple, but on NVIDIA only a GPU older than SM100 reaches
    # the kernel, and CI has none.
    comptime for aligned in [False, True]:
        _ = _asm[
            H100,
            .int32,
            .int8,
            .int8,
            transpose_b=False,
            aligned=aligned,
        ]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
