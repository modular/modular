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
"""Checks that each GPU vendor's MAX plugin lowers the warp shuffles."""

from std.compile import compile_info
from std.sys.info import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from max.gpu.host.info import A100, MI300X, MetalM4, MetalM6
from max.gpu.primitives.warp import (
    shuffle_down,
    shuffle_idx,
    shuffle_up,
    shuffle_xor,
)


def _compile_shuffle_kernel[target: CompilationTarget]() raises -> String:
    # Nested so `__functions_in_module()` doesn't compile it for the host,
    # where the shuffles are rejected.
    def kernel(data: Pointer[Float32, MutAnyOrigin]):
        var val = data[]
        data.unsafe_offset(0)[] = shuffle_idx(val, 1)
        data.unsafe_offset(1)[] = shuffle_up(val, 1)
        data.unsafe_offset(2)[] = shuffle_down(val, 1)
        data.unsafe_offset(3)[] = shuffle_xor(val, 1)

    return String(compile_info[kernel, emission_kind=.llvm, target=target]())


def _assert_nvidia_shuffle(
    llvm: String, mnemonic: StaticString, width_mask: Int
) raises:
    var call = String(
        "call i32 @llvm.nvvm.shfl.sync.", mnemonic, ".i32(i32 -1, i32 "
    )
    var args_tail = String(", i32 1, i32 ", width_mask, ")")
    for line in llvm.splitlines():
        if call in line:
            assert_true(line.endswith(args_tail), String(line))
            return
    raise Error("no `shfl.sync.", mnemonic, "` call in:\n", llvm)


def _assert_nvidia_shuffles(llvm: String) raises:
    _assert_nvidia_shuffle(llvm, "idx", 31)
    # `shfl.sync.up` takes a zero width mask where the others take 31.
    _assert_nvidia_shuffle(llvm, "up", 0)
    _assert_nvidia_shuffle(llvm, "down", 31)
    _assert_nvidia_shuffle(llvm, "bfly", 31)


def test_nvidia() raises:
    _assert_nvidia_shuffles(_compile_shuffle_kernel[A100]())


def test_nvidia_bare_triple() raises:
    # Named only by its triple, as `--target-triple` builds it: no
    # `stdlib_plugin` field and no plugin payload.
    comptime target = CompilationTarget[
        _mlir_value=__mlir_attr[
            `#kgen.target<triple = "nvptx64-nvidia-cuda", `,
            `arch = "sm_80", `,
            `features = "+ptx81", `,
            `data_layout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64",`,
            `simd_bit_width = 128,`,
            `index_bit_width = 64`,
            `> : !kgen.target`,
        ]
    ]()
    _assert_nvidia_shuffles(_compile_shuffle_kernel[target]())


def test_amd() raises:
    var llvm = _compile_shuffle_kernel[MI300X]()
    assert_equal(llvm.count("call i32 @llvm.amdgcn.ds.bpermute("), 4)


def _count_word_shuffles[
    dtype: DType, width: SIMDLength, target: CompilationTarget
](call: StaticString) raises -> Int:
    def kernel(data: Pointer[SIMD[dtype, width], MutAnyOrigin]):
        data[] = shuffle_idx(data[], 1)

    var llvm = String(
        compile_info[kernel, emission_kind=.llvm, target=target]()
    )
    return llvm.count(call)


def _count_nvidia_word_shuffles[
    dtype: DType, width: SIMDLength
]() raises -> Int:
    return _count_word_shuffles[dtype, width, A100](
        "call i32 @llvm.nvvm.shfl.sync.idx.i32("
    )


def _count_amd_word_shuffles[dtype: DType, width: SIMDLength]() raises -> Int:
    return _count_word_shuffles[dtype, width, MI300X](
        "call i32 @llvm.amdgcn.ds.bpermute("
    )


def test_nvidia_legalizes_every_width() raises:
    # `shfl.sync` moves one 32-bit word, so narrower values are widened or
    # packed into one and wider ones are split into several.
    assert_equal(_count_nvidia_word_shuffles[.bool, 1](), 1)
    assert_equal(_count_nvidia_word_shuffles[.int8, 1](), 1)
    assert_equal(_count_nvidia_word_shuffles[.int16, 1](), 1)
    assert_equal(_count_nvidia_word_shuffles[.float16, 4](), 2)
    assert_equal(_count_nvidia_word_shuffles[.bfloat16, 4](), 2)
    assert_equal(_count_nvidia_word_shuffles[.float32, 2](), 2)
    assert_equal(_count_nvidia_word_shuffles[.float64, 2](), 4)


def test_amd_legalizes_every_width() raises:
    # `ds.bpermute` moves one 32-bit word, the same way.
    assert_equal(_count_amd_word_shuffles[.bool, 1](), 1)
    assert_equal(_count_amd_word_shuffles[.int8, 1](), 1)
    assert_equal(_count_amd_word_shuffles[.int8, 2](), 1)
    assert_equal(_count_amd_word_shuffles[.float16, 1](), 1)
    assert_equal(_count_amd_word_shuffles[.float16, 4](), 2)
    assert_equal(_count_amd_word_shuffles[.float64, 1](), 2)
    assert_equal(_count_amd_word_shuffles[.float64, 2](), 4)


def _count_apple_shuffle_op[
    dtype: DType,
    width: SIMDLength,
    op: StaticString,
    target: CompilationTarget,
](call: StringSpan) raises -> Int:
    def kernel(data: Pointer[SIMD[dtype, width], MutAnyOrigin]):
        var val = data[]
        comptime if op == "idx":
            data[] = shuffle_idx(val, 1)
        elif op == "up":
            data[] = shuffle_up(val, 1)
        elif op == "down":
            data[] = shuffle_down(val, 1)
        elif op == "xor":
            data[] = shuffle_xor(val, 1)
        else:
            comptime assert False, "Unsupported shuffle op"

    var llvm = String(
        compile_info[kernel, emission_kind=.llvm, target=target]()
    )
    return llvm.count(call)


def test_apple() raises:
    var llvm = _compile_shuffle_kernel[MetalM4]()
    assert_true("call float @air.simd_shuffle.f32.i16(float" in llvm)
    assert_true("call float @air.simd_shuffle_up.f32.i16(float" in llvm)
    assert_true("call float @air.simd_shuffle_down.f32.i16(float" in llvm)
    assert_true("call float @air.simd_shuffle_xor.f32.i16(float" in llvm)


def _assert_apple_legalized_op[
    op: StaticString, target: CompilationTarget
]() raises:
    comptime call_i32 = (
        "call i32 @air.simd_shuffle.i32.i16(" if op
        == "idx" else "call i32 @air.simd_shuffle_" + op + ".i32.i16("
    )
    assert_equal(_count_apple_shuffle_op[.float32, 2, op, target](call_i32), 2)
    assert_equal(_count_apple_shuffle_op[.float32, 4, op, target](call_i32), 4)
    assert_equal(_count_apple_shuffle_op[.float32, 8, op, target](call_i32), 8)
    assert_equal(_count_apple_shuffle_op[.bfloat16, 1, op, target](call_i32), 1)
    assert_equal(_count_apple_shuffle_op[.bfloat16, 2, op, target](call_i32), 1)
    assert_equal(_count_apple_shuffle_op[.bfloat16, 4, op, target](call_i32), 2)
    assert_equal(_count_apple_shuffle_op[.bfloat16, 8, op, target](call_i32), 4)


def test_apple_legalizes_float32_and_bfloat16() raises:
    # Scalar float32 stays native; vector float32 and all bfloat16 widths
    # lower through `shuffle_words` onto scalar i32 AIR shuffles.
    _assert_apple_legalized_op["idx", MetalM4]()
    _assert_apple_legalized_op["up", MetalM4]()
    _assert_apple_legalized_op["down", MetalM4]()
    _assert_apple_legalized_op["xor", MetalM4]()
    assert_equal(
        _count_apple_shuffle_op[.float32, 4, "xor", MetalM6](
            "call i32 @air.simd_shuffle_xor.i32.i16("
        ),
        4,
    )
    assert_equal(
        _count_apple_shuffle_op[.bfloat16, 4, "xor", MetalM6](
            "call i32 @air.simd_shuffle_xor.i32.i16("
        ),
        2,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
