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
#
# Checks x86 int8 matmul C = A*B with prepacked B
#
# ===----------------------------------------------------------------------=== #

from std.memory.alloc import Layout, alloc
from std.sys.info import CompilationTarget

from layout import Coord, TileTensor
from layout.layout import row_major
from linalg.matmul import matmul
from linalg.matmul.cpu import matmul as _matmul_cpu
from linalg.packing import (
    pack_b_ndbuffer,
    pack_matmul_b_shape_func,
    pack_transposed_b_ndbuffer,
)
from std.testing import assert_almost_equal, assert_equal


comptime alignment = 64


def gemm_naive[
    a_type: DType, b_type: DType, c_type: DType
](
    a: TileTensor[mut=False, a_type, ...],
    b: TileTensor[mut=False, b_type, ...],
    c: TileTensor[mut=True, c_type, ...],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert a.rank == 2 and a.flat_rank == 2
    comptime assert b.rank == 2 and b.flat_rank == 2
    comptime assert c.rank == 2 and c.flat_rank == 2
    for i in range(m):
        for p in range(k):
            for j in range(n):
                var cur = c.load[width=1]((i, j))
                var av = a.load[width=1]((i, p)).cast[c_type]()
                var bv = b.load[width=1]((p, j)).cast[c_type]()
                c[i, j] = cur + av * bv


def test_matmul[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    transpose_b: Bool,
    b_packed: Bool,
    saturated: Bool,
    with_compute_fn: Bool = False,
](m: Int, n: Int, k: Int, kernel_type_m: Int) raises:
    # SAFETY: The elements are scalars, which need no destructor, and each list
    # is non-empty, so it hands over real storage.
    var a_list = List(length=m * k, fill=Scalar[a_type](0))
    var a_buf = a_list.unsafe_take_allocation().into_managed()
    var b_list = List(length=k * n, fill=Scalar[b_type](0))
    var b_buf = b_list.unsafe_take_allocation().into_managed()
    var b = TileTensor(b_buf.unsafe_ptr(), row_major(k, n))

    var padded_n_k = pack_matmul_b_shape_func[
        a_type,
        c_type,
        transpose_b,
    ](b, kernel_type_m)

    var padded_n = padded_n_k[1] if b_packed else n
    var padded_k = padded_n_k[0] if b_packed else k

    # Some inner kernels load packed B with SIMD alignment, which a `List`
    # doesn't guarantee.
    var bp_alloc = alloc(
        Layout[Scalar[b_type], alignment=.of_bytes[alignment]()](
            length=padded_k * padded_n
        )
    )
    # SAFETY: The storage is fresh from `alloc`, so no element holds a value to
    # leak.
    _ = bp_alloc.storage().unsafe_init_with(lambda _i: 0)
    var bp_buf = bp_alloc^.into_managed()
    # SAFETY: The elements are scalars, which need no destructor, and each list
    # is non-empty, so it hands over real storage.
    var c0_list = List(length=m * n, fill=Scalar[c_type](0))
    var c0_buf = c0_list.unsafe_take_allocation().into_managed()
    var c1_list = List(length=m * n, fill=Scalar[c_type](0))
    var c1_buf = c1_list.unsafe_take_allocation().into_managed()

    var a = TileTensor(a_buf.unsafe_ptr(), row_major(m, k))
    var bp = TileTensor(bp_buf.unsafe_ptr(), row_major(padded_k, padded_n))
    var c = TileTensor(c0_buf.unsafe_ptr(), row_major(m, n))
    var golden = TileTensor(c1_buf.unsafe_ptr(), row_major(m, n))

    # saturated VNNI only has a range [0,127] for the input a
    var vnni_range: Int = 128 if saturated else 256
    var cnt: Int = 0
    for i in range(m):
        for p in range(k):
            # uint8 but limited to [0,127]
            a[i, p] = Scalar[a_type](cnt % vnni_range)
            cnt += 1

    cnt = 0
    for p in range(k):
        for j in range(n):
            # int8 [-128, 127]
            b[p, j] = Scalar[b_type](cnt % 256 - 128)
            bp[p, j] = b[p, j]
            cnt += 1

    comptime if b_packed:
        pack_b_ndbuffer[a_type, c_type](b, bp, kernel_type_m)

    @inline(.always)
    def add_one_compute_fn[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) -> SIMD[dtype, width]:
        return val + 1

    comptime if with_compute_fn:
        _matmul_cpu[
            transpose_b=transpose_b,
            b_packed=b_packed,
            saturated_vnni=saturated,
        ](c, a, bp, add_one_compute_fn, kernel_type_m)
    else:
        if kernel_type_m != 0:
            _matmul_cpu[
                transpose_b=transpose_b,
                b_packed=b_packed,
                saturated_vnni=saturated,
            ](c, a, bp, kernel_type_m)
        else:
            matmul[
                transpose_b=transpose_b,
                b_packed=b_packed,
                saturated_vnni=saturated,
            ](c, a, bp)

    gemm_naive(a, b, golden, m, n, k)

    comptime if with_compute_fn:
        for i in range(m):
            for j in range(n):
                golden[i, j] = golden[i, j] + 1

    for i in range(m):
        for j in range(n):
            var msg = String(
                "values do not agree for ",
                m,
                "x",
                n,
                "x",
                k,
                " using the dtype=",
                a_type,
                ",",
                b_type,
                ",",
                c_type,
            )

            comptime if c_type.is_floating_point():
                assert_almost_equal(c[i, j], golden[i, j], msg)
            else:
                assert_equal(c[i, j], golden[i, j], msg)


def test_matmul[
    *,
    a_type: DType,
    b_type: DType,
    c_type: DType,
    b_packed: Bool,
    saturated: Bool,
    mixed_kernels: Bool,
    with_compute_fn: Bool = False,
](m: Int, n: Int, k: Int) raises:
    test_matmul[
        a_type,
        b_type,
        c_type,
        False,  # transpose_b
        b_packed,
        saturated=saturated,
        with_compute_fn=with_compute_fn,
    ](m, n, k, m if mixed_kernels else 0)


def test_shapes[
    a_type: DType,
    b_type: DType,
    c_type: DType,
    b_packed: Bool,
    saturated: Bool,
    mixed_kernels: Bool,
    with_compute_fn: Bool = False,
]() raises:
    def test_shapes_helper(m: Int, n: Int, k: Int) raises:
        test_matmul[
            a_type=a_type,
            b_type=b_type,
            c_type=c_type,
            b_packed=b_packed,
            saturated=saturated,
            mixed_kernels=mixed_kernels,
            with_compute_fn=with_compute_fn,
        ](m, n, k)

    test_shapes_helper(256, 1024, 4096)
    test_shapes_helper(4, 5, 6)
    test_shapes_helper(15, 16, 17)
    test_shapes_helper(24, 32, 64)
    test_shapes_helper(61, 73, 79)
    test_shapes_helper(123, 456, 321)
    test_shapes_helper(256, 256, 256)
    test_shapes_helper(2, 65, 1200)
    test_shapes_helper(1, 5, 10)
    test_shapes_helper(1, 768, 384)
    test_shapes_helper(1, 1, 1)
    test_shapes_helper(768, 1, 384)
    test_shapes_helper(1, 384, 1)
    test_shapes_helper(384, 768, 1)


def test_types[b_packed: Bool, saturated: Bool, mixed_kernels: Bool]() raises:
    comptime if b_packed and CompilationTarget.is_macos():
        return

    test_shapes[
        DType.uint8,
        DType.uint8,
        DType.int32,
        b_packed,
        saturated,
        mixed_kernels,
    ]()
    test_shapes[
        DType.uint8, DType.int8, DType.int32, b_packed, saturated, mixed_kernels
    ]()
    test_shapes[
        DType.int8, DType.int8, DType.int32, b_packed, saturated, mixed_kernels
    ]()
    if not saturated:
        test_shapes[
            DType.float32,
            DType.float32,
            DType.float32,
            b_packed,
            saturated,
            mixed_kernels,
        ]()


def test_packed_b_for_bf16_output() raises:
    """Packs a transposed B for a bf16 C, which the kernel accumulates in fp32.
    """
    comptime dtype = DType.bfloat16
    comptime m = 9
    comptime n = 64
    comptime k = 128
    # SAFETY: The elements are scalars, which need no destructor, and each list
    # is non-empty, so it hands over real storage.
    var a_list = List(length=m * k, fill=Scalar[dtype](0))
    var a_buf = a_list.unsafe_take_allocation().into_managed()
    var b_list = List(length=n * k, fill=Scalar[dtype](0))
    var b_buf = b_list.unsafe_take_allocation().into_managed()
    var c_list = List(length=m * n, fill=Scalar[dtype](0))
    var c_buf = c_list.unsafe_take_allocation().into_managed()
    var a = TileTensor(a_buf.unsafe_ptr(), row_major(m, k))
    var b = TileTensor(b_buf.unsafe_ptr(), row_major(n, k))
    var c = TileTensor(c_buf.unsafe_ptr(), row_major(m, n))
    # A[i, p] is p + 1 and B is the [N, K] identity, so C[i, j] is exactly
    # j + 1 in bf16.
    for i in range(m):
        for p in range(k):
            a[i, p] = Scalar[dtype](p + 1)
    for j in range(n):
        b[j, j] = 1

    var padded_k_n = pack_matmul_b_shape_func[dtype, dtype, True](b.as_imm())
    var padded_k = Int(padded_k_n[0])
    var padded_n = Int(padded_k_n[1])
    var bp_alloc = alloc(
        Layout[Scalar[dtype], alignment=.of_bytes[alignment]()](
            length=padded_k * padded_n
        )
    )
    # SAFETY: The storage is fresh from `alloc`, so no element holds a value to
    # leak.
    _ = bp_alloc.storage().unsafe_init_with(lambda _i: 0)
    var bp_buf = bp_alloc^.into_managed()
    var bp = TileTensor(bp_buf.unsafe_ptr(), row_major(padded_k, padded_n))
    pack_transposed_b_ndbuffer[dtype, dtype](b.as_imm(), bp)

    matmul[transpose_b=False, b_packed=True, saturated_vnni=False](
        c, a.as_imm(), bp.as_imm()
    )

    for i in range(m):
        for j in range(n):
            assert_equal(c[i, j], Scalar[dtype](j + 1))


def main() raises:
    test_types[b_packed=False, saturated=False, mixed_kernels=False]()
    test_types[b_packed=True, saturated=False, mixed_kernels=False]()
    test_types[b_packed=False, saturated=True, mixed_kernels=False]()
    test_types[b_packed=True, saturated=True, mixed_kernels=False]()
    test_types[b_packed=False, saturated=False, mixed_kernels=True]()
    test_types[b_packed=True, saturated=False, mixed_kernels=True]()
    test_types[b_packed=False, saturated=True, mixed_kernels=True]()
    test_types[b_packed=True, saturated=True, mixed_kernels=True]()

    test_shapes[
        DType.uint8,
        DType.int8,
        DType.int32,
        b_packed=False,
        saturated=False,
        mixed_kernels=True,
        with_compute_fn=True,
    ]()
    test_shapes[
        DType.float32,
        DType.float32,
        DType.float32,
        b_packed=False,
        saturated=False,
        mixed_kernels=True,
        with_compute_fn=True,
    ]()

    test_packed_b_for_bf16_output()
