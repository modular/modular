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
"""Steps the phases of the portable matmul kernel on the host.

The phases take their thread index as an argument, so the host can run them
for every thread of every block, one phase at a time, in the order the
barriers of the kernel impose. No GPU is needed.
"""

from std.math import ceildiv
from std.memory import Layout, alloc
from std.testing import TestSuite, assert_equal, assert_true

from layout import Coord, TileTensor, col_major, row_major, stack_allocation
from linalg.matmul.gpu.portable import (
    _vector_aligned,
    accumulate,
    stage_tile,
    store_tile,
    supports_portable_gemm,
)
from linalg.utils import no_compute_fn, no_epilogue_fn


def _a_value(i: Int, j: Int) -> Int:
    return (3 * i + j) % 7 - 3


def _b_value(i: Int, j: Int) -> Int:
    return (i + 3 * j) % 5 - 2


# Larger than any result of these shapes, so an element that the kernel does
# not write fails the check.
comptime _unwritten = 4096


@always_inline
def _plus_one[
    dtype: DType, width: SIMDLength, *, alignment: Int
](idx: Coord, val: SIMD[dtype, width]) -> SIMD[dtype, width]:
    return val + 1


def _check[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    *,
    BM: Int,
    BN: Int,
    BK: Int,
    TM: Int,
    TN: Int,
    VW: Int,
    transpose_b: Bool = False,
    plus_one: Bool = False,
    aligned: Bool = False,
](m: Int, n: Int, k: Int) raises:
    comptime threads = (BM // TM) * (BN // TN)
    comptime threads_n = BN // TN

    # A host that enforces vector alignment, such as x86, faults on an access
    # that claims more alignment than it has, so the `aligned` cases check
    # that the kernel's claim is true.
    var a_buf = alloc(
        Layout[Scalar[a_type], alignment=.of_bytes[64]()](length=m * k)
    ).into_managed()
    var b_buf = alloc(
        Layout[Scalar[b_type], alignment=.of_bytes[64]()](length=k * n)
    ).into_managed()
    var c_buf = alloc(
        Layout[Scalar[c_type], alignment=.of_bytes[64]()](length=m * n)
    ).into_managed()
    var a = TileTensor(a_buf.unsafe_ptr(), row_major(m, k))
    var b = TileTensor(
        b_buf.unsafe_ptr(),
        row_major(n, k) if transpose_b else row_major(k, n),
    )
    var c = TileTensor(c_buf.unsafe_ptr(), row_major(m, n))
    for i in range(m):
        for j in range(k):
            a[i, j] = Scalar[a_type](_a_value(i, j))
    for i in range(k):
        for j in range(n):
            comptime if transpose_b:
                b[j, i] = Scalar[b_type](_b_value(i, j))
            else:
                b[i, j] = Scalar[b_type](_b_value(i, j))
    _ = c.fill(_unwritten)
    var is_aligned = _vector_aligned[has_epilogue_fn=False, TN=TN, VW=VW](
        c, a, b
    )

    # Unaligned shared tiles would fault a vector access on the host.
    var a_smem = stack_allocation[dtype=a_type, alignment=64](
        col_major[BM, BK]()
    )
    var b_smem = stack_allocation[dtype=b_type, alignment=64](
        row_major[BK, BN]()
    )
    var accs = stack_allocation[dtype=c_type, alignment=64](
        row_major[threads * TM, TN]()
    )

    for block_m in range(ceildiv(m, BM)):
        for block_n in range(ceildiv(n, BN)):
            var row0 = block_m * BM
            var col0 = block_n * BN
            _ = accs.fill(0)
            for k0 in range(0, k, BK):
                for t in range(threads):
                    stage_tile[VW=VW, threads=threads, aligned=aligned](
                        a_smem, a, row0, k0, m, k, t
                    )
                    comptime if transpose_b:
                        stage_tile[
                            VW=VW, threads=threads, swap=True, aligned=aligned
                        ](b_smem, b, col0, k0, n, k, t)
                    else:
                        stage_tile[VW=VW, threads=threads, aligned=aligned](
                            b_smem, b, k0, col0, k, n, t
                        )
                for t in range(threads):
                    var thread_m, thread_n = divmod(t, threads_n)
                    accumulate(
                        accs.tile[TM, TN](t, 0),
                        a_smem,
                        b_smem,
                        thread_m,
                        thread_n,
                    )
            for t in range(threads):
                var thread_m, thread_n = divmod(t, threads_n)
                comptime if plus_one:
                    store_tile[
                        has_epilogue_fn=False,
                        has_compute_fn=True,
                        aligned=aligned,
                    ](
                        c,
                        accs.tile[TM, TN](t, 0),
                        row0 + thread_m * TM,
                        col0 + thread_n * TN,
                        m,
                        n,
                        no_epilogue_fn,
                        _plus_one,
                    )
                else:
                    store_tile[
                        has_epilogue_fn=False,
                        has_compute_fn=False,
                        aligned=aligned,
                    ](
                        c,
                        accs.tile[TM, TN](t, 0),
                        row0 + thread_m * TM,
                        col0 + thread_n * TN,
                        m,
                        n,
                        no_epilogue_fn,
                        no_compute_fn,
                    )

    var mismatch = String("")
    for i in range(m):
        for j in range(n):
            var expected = 1 if plus_one else 0
            for kk in range(k):
                expected += _a_value(i, kk) * _b_value(kk, j)
            var actual = c[i, j][0]
            if actual != Scalar[c_type](expected) and not mismatch:
                mismatch = String(
                    t"C[{i}, {j}] = {actual}, expected {expected},"
                    t" for {m}x{n}x{k}"
                )

    assert_equal(mismatch, "")
    comptime if aligned:
        assert_true(is_aligned, "the aligned case must have aligned rows")


def test_exact_tiles() raises:
    _check[.float32, .float32, .float32, BM=8, BN=8, BK=4, TM=2, TN=2, VW=2](
        16, 24, 8
    )


def test_ragged_shapes() raises:
    comptime for shape in [(1, 1, 1), (5, 7, 3), (9, 8, 4), (17, 19, 23)]:
        _check[
            .float32, .float32, .float32, BM=8, BN=8, BK=4, TM=2, TN=2, VW=2
        ](shape[0], shape[1], shape[2])


def test_transposed_b() raises:
    _check[
        .float32,
        .float32,
        .float32,
        BM=8,
        BN=8,
        BK=4,
        TM=2,
        TN=2,
        VW=2,
        transpose_b=True,
    ](17, 19, 23)


def test_rectangular_thread_tile() raises:
    # More strips than threads, and a thread tile that is not square.
    _check[.float32, .float32, .float32, BM=8, BN=16, BK=8, TM=4, TN=2, VW=4](
        13, 37, 21
    )
    _check[
        .float32,
        .float32,
        .float32,
        BM=8,
        BN=16,
        BK=8,
        TM=4,
        TN=2,
        VW=4,
        transpose_b=True,
    ](13, 37, 21)


def test_more_threads_than_strips() raises:
    # 64 threads stage 8 strips, so most threads move nothing.
    _check[.float32, .float32, .float32, BM=8, BN=8, BK=2, TM=1, TN=1, VW=2](
        9, 10, 5
    )


def test_default_tile_sizes() raises:
    _check[.float32, .float32, .float32, BM=64, BN=64, BK=16, TM=4, TN=4, VW=4](
        70, 90, 33
    )


def test_narrow_inputs_wide_accumulators() raises:
    _check[.float32, .bfloat16, .bfloat16, BM=8, BN=8, BK=4, TM=2, TN=2, VW=2](
        17, 19, 23
    )
    _check[.int32, .int8, .int8, BM=8, BN=8, BK=4, TM=2, TN=2, VW=2](17, 19, 23)


def test_compute_fn() raises:
    _check[
        .float32,
        .float32,
        .float32,
        BM=8,
        BN=8,
        BK=4,
        TM=2,
        TN=2,
        VW=2,
        plus_one=True,
    ](17, 19, 23)


def test_aligned_accesses() raises:
    # K and N are multiples of VW and TN, but not of the block tile, so
    # the whole vectors and the ragged tails both run.
    comptime for shape in [(17, 20, 24), (70, 92, 36), (5, 4, 4)]:
        _check[
            .float32,
            .float32,
            .float32,
            BM=8,
            BN=16,
            BK=8,
            TM=4,
            TN=2,
            VW=4,
            aligned=True,
        ](shape[0], shape[1], shape[2])
        _check[
            .float32,
            .float32,
            .float32,
            BM=8,
            BN=16,
            BK=8,
            TM=4,
            TN=2,
            VW=4,
            transpose_b=True,
            aligned=True,
        ](shape[0], shape[1], shape[2])
    _check[
        .float32,
        .bfloat16,
        .bfloat16,
        BM=64,
        BN=64,
        BK=16,
        TM=4,
        TN=4,
        VW=4,
        transpose_b=True,
        aligned=True,
    ](70, 92, 36)
    _check[
        .float32,
        .float32,
        .float32,
        BM=8,
        BN=8,
        BK=4,
        TM=2,
        TN=2,
        VW=2,
        plus_one=True,
        aligned=True,
    ](17, 20, 24)


def test_vector_aligned() raises:
    var storage = alloc(
        Layout[Float32, alignment=.of_bytes[64]()](length=256)
    ).into_managed()
    var ptr = storage.unsafe_ptr()
    var aligned = TileTensor(ptr, row_major(8, 16)).as_imm()
    var odd_stride = TileTensor(ptr, row_major(8, 17)).as_imm()
    var odd_base = TileTensor(ptr.unsafe_offset(1), row_major(8, 16)).as_imm()

    comptime check = _vector_aligned[has_epilogue_fn=False, TN=4, VW=4]
    var results: List[Bool] = [
        check(aligned, aligned, aligned),
        check(aligned, odd_stride, aligned),
        check(aligned, aligned, odd_base),
        check(odd_base, aligned, aligned),
        # An epilogue stores the output itself, so `c` does not matter.
        _vector_aligned[has_epilogue_fn=True, TN=4, VW=4](
            odd_base, aligned, aligned
        ),
        # A stride of 17 floats is a multiple of one float.
        _vector_aligned[has_epilogue_fn=False, TN=1, VW=1](
            aligned, odd_stride, aligned
        ),
    ]
    assert_equal(results, [True, False, False, False, True, True])


def test_supports_portable_gemm() raises:
    var storage = alloc(
        Layout[Float32, alignment=.of_bytes[64]()](length=256)
    ).into_managed()
    var ptr = storage.unsafe_ptr()
    var rows = TileTensor(ptr, row_major(8, 16)).as_imm()
    var cols = TileTensor(ptr, col_major(8, 16)).as_imm()

    comptime check = supports_portable_gemm[has_epilogue_fn=False]
    var results: List[Bool] = [
        check(rows, rows, rows),
        check(rows, cols, rows),
        check(rows, rows, cols),
        check(cols, rows, rows),
        # An epilogue stores the output itself, so `c` does not matter.
        supports_portable_gemm[has_epilogue_fn=True](cols, rows, rows),
    ]
    assert_equal(results, [True, False, False, False, True])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
