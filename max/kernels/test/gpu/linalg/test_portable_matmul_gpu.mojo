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
"""Runs the portable matmul kernel on the GPU of the machine.

The values are small integers, so every result is exact and the test has no
tolerance. The host test `test_portable_matmul`
covers the tile sizes and the ragged shapes; this one checks that the same
source launches and synchronizes on a real device. Its BUILD rule sets
`MODULAR_ENABLE_PORTABLE_MATMUL`, so the dispatch cases can reach the portable
kernel.
"""

from std.sys import size_of
from std.sys.info import CompilationTarget
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from layout import Coord, TileTensor, col_major, row_major
from linalg.matmul.gpu import (
    _matmul_gpu,
    _portable_gemm_enabled,
    _prefer_portable_gemm,
)
from linalg.matmul.gpu.portable import (
    _vector_aligned,
    enqueue_portable_gemm,
    portable_matmul,
)
from linalg.utils import no_compute_fn, no_epilogue_fn
from max.gpu.host import DeviceContext, default_accelerator
from max.gpu.host.info import H100, MI355X, MetalM4


enum _Mode:
    case plain
    case compute_fn
    case epilogue_fn
    case dispatch


def _a_value(i: Int, j: Int) -> Int:
    return (3 * i + j) % 7 - 3


def _b_value(i: Int, j: Int) -> Int:
    return (i + 3 * j) % 5 - 2


# Larger than any result of these shapes, so an element that the kernel does
# not write fails the check.
comptime _unwritten = 4096


def _check[
    c_type: DType,
    a_type: DType,
    b_type: DType,
    *,
    transpose_b: Bool = False,
    mode: _Mode = .plain,
](
    ctx: DeviceContext,
    m: Int,
    n: Int,
    k: Int,
    *,
    aligned: Bool = False,
    a_offset: Int = 0,
    b_offset: Int = 0,
    c_offset: Int = 0,
) raises:
    var a_host = ctx.enqueue_create_host_buffer[a_type](m * k)
    var b_host = ctx.enqueue_create_host_buffer[b_type](k * n)
    var c_host = ctx.enqueue_create_host_buffer[c_type](m * n)
    for i in range(m):
        for j in range(k):
            a_host[i * k + j] = Scalar[a_type](_a_value(i, j))
    for i in range(k):
        for j in range(n):
            var at = j * k + i if transpose_b else i * n + j
            b_host[at] = Scalar[b_type](_b_value(i, j))

    # Each operand is a view that starts `offset` elements into its buffer.
    var a_buf = ctx.enqueue_create_buffer[a_type](a_offset + m * k)
    var b_buf = ctx.enqueue_create_buffer[b_type](b_offset + k * n)
    var c_buf = ctx.enqueue_create_buffer[c_type](c_offset + m * n)
    var a_dev = a_buf.create_sub_buffer[a_type](a_offset, m * k)
    var b_dev = b_buf.create_sub_buffer[b_type](b_offset, k * n)
    var c_dev = c_buf.create_sub_buffer[c_type](c_offset, m * n)
    # An epilogue stores the output itself, into a buffer of its own.
    var out_dev = ctx.enqueue_create_buffer[c_type](m * n)
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    c_dev.enqueue_fill(Scalar[c_type](_unwritten))
    out_dev.enqueue_fill(Scalar[c_type](_unwritten))

    var a = TileTensor(a_dev, row_major(m, k)).as_imm()
    var b = TileTensor(
        b_dev, row_major(n, k) if transpose_b else row_major(k, n)
    ).as_imm()
    var c = TileTensor(c_dev, row_major(m, n))
    # The tile sizes are the defaults of `enqueue_portable_gemm`.
    assert_equal(
        _vector_aligned[has_epilogue_fn=mode == .epilogue_fn, TN=4, VW=4](
            c, a, b
        ),
        aligned,
        "the case takes the expected kernel",
    )

    var bias = Scalar[c_type](1 if mode == .compute_fn else 0)
    var scale = Scalar[c_type](2 if mode == .epilogue_fn else 1)
    comptime match mode:
        case .compute_fn:

            @always_inline
            def add_bias[
                dtype: DType, width: SIMDLength, *, alignment: Int
            ](idx: Coord, val: SIMD[dtype, width]) {var bias} -> SIMD[
                dtype, width
            ]:
                return val + SIMD[dtype, width](bias.cast[dtype]())

            enqueue_portable_gemm[
                transpose_b=transpose_b,
                has_epilogue_fn=False,
                has_compute_fn=True,
            ](c, a, b, no_epilogue_fn, add_bias, ctx)
        case .epilogue_fn:
            var out = TileTensor(out_dev, row_major(m, n))

            @always_inline
            def store_scaled[
                dtype: DType, width: SIMDLength, *, alignment: Int
            ](idx: Coord, val: SIMD[dtype, width]) {var out, var scale}:
                # `alignment` counts elements, while `store` takes bytes.
                out.store[alignment=alignment * size_of[c_type]()](
                    idx,
                    (val * SIMD[dtype, width](scale.cast[dtype]())).cast[
                        c_type
                    ](),
                )

            enqueue_portable_gemm[
                transpose_b=transpose_b,
                has_epilogue_fn=True,
                has_compute_fn=False,
            ](c, a, b, store_scaled, no_compute_fn, ctx)
        case .dispatch:
            _matmul_gpu[use_tensor_core=True, transpose_b=transpose_b](
                c, a, b, ctx
            )
        case .plain:
            portable_matmul[transpose_b=transpose_b](c, a, b, ctx)

    comptime if mode == .epilogue_fn:
        ctx.enqueue_copy(c_host, out_dev)
    else:
        ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()

    var mismatch = String()
    for i in range(m):
        for j in range(n):
            var expected = 0
            for kk in range(k):
                expected += _a_value(i, kk) * _b_value(kk, j)
            var want = Scalar[c_type](expected) * scale + bias
            var got = c_host[i * n + j]
            if got != want and not mismatch:
                mismatch = String(
                    t"C[{i}, {j}] = {got}, expected {want}, for {m}x{n}x{k}"
                )
    assert_equal(mismatch, "")


def test_ragged_shape() raises:
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32](ctx, 70, 90, 33)


def test_one_element() raises:
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32](ctx, 1, 1, 1)


def test_more_tiles_than_blocks() raises:
    # The 131,071 tiles of C outnumber the 65,535 blocks of the grid, so each
    # block computes two or three tiles in turn.
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32](ctx, 1, 2 * 64 * 65535 + 1, 1)


def test_transposed_b() raises:
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32, transpose_b=True](ctx, 70, 90, 33)


def test_bfloat16_inputs() raises:
    with DeviceContext() as ctx:
        _check[.float32, .bfloat16, .bfloat16, transpose_b=True](
            ctx, 70, 90, 33
        )


def test_compute_fn() raises:
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32, mode=.compute_fn](ctx, 70, 90, 33)


def test_epilogue_fn() raises:
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32, mode=.epilogue_fn](ctx, 70, 90, 33)


def _prefers_portable[
    target: CompilationTarget, *, strided_b: Bool = False
](m: Int, n: Int) -> Bool:
    """Returns whether the dispatch on `target` uses the portable kernel for an
    `m` x `n` output, with every operand row-major or, when `strided_b` is
    set, a column-major B."""
    comptime k = 33
    var a_mem = List(length=m * k, fill=Float32(0))
    var b_mem = List(length=k * n, fill=Float32(0))
    var c_mem = List(length=m * n, fill=Float32(0))
    var a = TileTensor(a_mem.unsafe_ptr(), row_major(m, k)).as_imm()
    var c = TileTensor(c_mem.unsafe_ptr(), row_major(m, n))
    comptime if strided_b:
        var b = TileTensor(b_mem.unsafe_ptr(), col_major(k, n)).as_imm()
        return _prefer_portable_gemm[target, has_epilogue_fn=False](c, a, b)
    else:
        var b = TileTensor(b_mem.unsafe_ptr(), row_major(k, n)).as_imm()
        return _prefer_portable_gemm[target, has_epilogue_fn=False](c, a, b)


def test_dispatch_policy() raises:
    # The BUILD rule of this test sets the define, so this fails if the
    # dispatch stops reading it, for example after a rename.
    assert_true(_portable_gemm_enabled[default_accelerator()]())
    # The host is not a GPU, so it keeps the naive kernel.
    assert_false(_portable_gemm_enabled[CompilationTarget.current()]())

    # The dispatch cases below cannot tell which kernel ran, and on a GPU with
    # SM100 they return before the fallback, so check each vendor's
    # threshold here.
    comptime nvidia = H100
    comptime amd = MI355X
    comptime apple = MetalM4
    var results: List[Bool] = [
        _prefers_portable[nvidia](15, 91),
        _prefers_portable[nvidia](16, 91),
        _prefers_portable[nvidia](70, 15),
        _prefers_portable[nvidia](70, 16),
        _prefers_portable[amd](4, 7),
        _prefers_portable[amd](4, 8),
        _prefers_portable[apple](4, 7),
        _prefers_portable[apple](4, 8),
        # The naive kernel takes any stride.
        _prefers_portable[nvidia, strided_b=True](70, 91),
    ]
    assert_equal(
        results, [False, True, False, True, False, True, False, True, False]
    )


def test_dispatch_ragged_shape() raises:
    # No dimension is a multiple of a tensor-core tile. Which kernel the
    # dispatch picks for this shape depends on the target.
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32, mode=.dispatch](ctx, 70, 91, 33)
        _check[.float32, .float32, .float32, transpose_b=True, mode=.dispatch](
            ctx, 70, 91, 33
        )


def test_dispatch_thin_shapes() raises:
    # Each shape sits on one side of the AMD or the Apple threshold between
    # the naive and the portable kernel, so both kernels run. Vendor BLAS
    # takes float32 on AMD, so only the integer case reaches the threshold
    # there. The SM100 dispatch, which runs before the fallback, does not
    # compile for integer inputs, as it always instantiates vendor BLAS.
    with DeviceContext() as ctx:
        comptime for shape in [
            (4, 91, 33),
            (15, 91, 33),
            (70, 7, 33),
            (70, 8, 33),
        ]:
            _check[.float32, .float32, .float32, mode=.dispatch](
                ctx, shape[0], shape[1], shape[2]
            )
            comptime if not default_accelerator().is_nvidia_gpu():
                _check[.int32, .int8, .int8, mode=.dispatch](
                    ctx, shape[0], shape[1], shape[2]
                )


def test_aligned_rows() raises:
    # K and N are multiples of the vector width, so the aligned kernel runs.
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32](ctx, 70, 92, 36, aligned=True)
        _check[.float32, .bfloat16, .bfloat16, transpose_b=True](
            ctx, 70, 92, 36, aligned=True
        )
        _check[.float32, .float32, .float32, mode=.compute_fn](
            ctx, 70, 92, 36, aligned=True
        )
        _check[.float32, .float32, .float32, mode=.epilogue_fn](
            ctx, 70, 92, 36, aligned=True
        )
        # A view that starts one vector into its buffer stays aligned.
        _check[.float32, .float32, .float32](
            ctx, 70, 92, 36, aligned=True, a_offset=4, b_offset=4, c_offset=4
        )


def test_unaligned_stride() raises:
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32](ctx, 70, 92, 17)
        _check[.float32, .float32, .float32, transpose_b=True](ctx, 70, 92, 17)


def test_unaligned_base() raises:
    # Every row stride is aligned, but one operand starts one element into
    # its buffer, so the unaligned kernel must run.
    with DeviceContext() as ctx:
        _check[.float32, .float32, .float32](ctx, 70, 92, 36, a_offset=1)
        _check[.float32, .float32, .float32](ctx, 70, 92, 36, b_offset=1)
        _check[.float32, .float32, .float32](ctx, 70, 92, 36, c_offset=1)


def test_strided_row_refused() raises:
    # A vector access would read across a strided row, so the kernel refuses
    # the operand rather than compute a wrong product.
    with DeviceContext() as ctx:
        var in_buf = ctx.enqueue_create_buffer[.float32](32 * 32)
        var out_buf = ctx.enqueue_create_buffer[.float32](32 * 32)
        var c = TileTensor(out_buf, row_major(32, 32))
        var rows = TileTensor(in_buf, row_major(32, 32)).as_imm()
        var cols = TileTensor(in_buf, col_major(32, 32)).as_imm()
        with assert_raises(contains="not contiguous"):
            portable_matmul(c, cols, rows, ctx)
        ctx.synchronize()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
