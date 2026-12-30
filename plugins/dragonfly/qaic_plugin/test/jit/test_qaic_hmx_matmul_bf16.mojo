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
"""Tests BF16 matmul through the HMX entry points, DDR to DDR.

The shared single-NSP kernel runs DMA, the crouton converters,
`hmx_matmul_bias_init_16b` and `hmx_crouton_matmul_16b`, all in BF16. Each
shape uses a fixed seed and prints a checksum of the output bytes, so two
builds can be compared bit for bit.

BF16 HMX requires V81, so the test bodies compile out on other targets.
"""

from common import print_separator, print_test_header
from qaic_test_utils import (
    alloc_dev_16b,
    compile_and_load_hmx_matmul,
    print_verify_result,
    run_hmx_matmul,
    verify_matmul,
)
from qaic_test_utils.rng import Xorshift32

from std.testing import TestSuite, assert_true

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host.qaic import (
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
    QAicBuf,
    qaic_copy_jit_buffer,
    qaic_get_jit_device,
    qaic_release_jit_buffer,
    qaic_release_jit_function,
)
from qaic_max.target import is_aic200

# One BF16 rounding is at most 2^-8 relative; the rest covers the
# accumulation order, which differs between HMX and the CPU reference.
comptime rel_tol = Float32(0.02)


def fill_bf16(mut rng: Xorshift32, ptr: MutPointer[BFloat16, _], count: Int):
    """Fills `ptr` with signed values in [-1, 1), so sums can cancel."""
    for i in range(count):
        ptr.unsafe_offset(i)[] = BFloat16(rng.next_float() * 2.0 - 1.0)


def cpu_matmul_bf16(
    a: ImmPointer[BFloat16, _],
    b: ImmPointer[BFloat16, _],
    c: MutPointer[BFloat16, _],
    m: Int,
    k: Int,
    n: Int,
):
    """Computes `C = A * B` with FP32 accumulation and a BF16 result."""
    for i in range(m):
        for j in range(n):
            var acc = Float32(0)
            for l in range(k):
                acc += Float32(a.unsafe_offset(i * k + l)[]) * Float32(
                    b.unsafe_offset(l * n + j)[]
                )
            c.unsafe_offset(i * n + j)[] = BFloat16(acc)


def checksum(ptr: ImmPointer[BFloat16, _], count: Int) -> UInt64:
    """Returns the 64-bit FNV-1a hash of the bytes of `count` values."""
    # SAFETY: `ptr` points to `count` contiguous `BFloat16` elements
    # (`count * 2` bytes), which can be read as raw `UInt8` bytes for hashing.
    var bytes = ptr.unsafe_bitcast[UInt8]()
    var h = UInt64(0xCBF29CE484222325)
    for i in range(count * 2):
        h = (h ^ UInt64(bytes.unsafe_offset(i)[])) * 0x100000001B3
    return h


def copy_to_device(
    dst: QAicBuf, src: MutPointer[BFloat16, _], count: Int
) raises:
    # SAFETY: `src` points to `count` contiguous `BFloat16` elements
    # (`count * 2` bytes) and stays live for the synchronous
    # `qaic_copy_jit_buffer` FFI call.
    qaic_copy_jit_buffer(
        dst,
        src.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(count * 2),
        QAIC_COPY_TO_DEVICE,
    )


def copy_from_device(
    dst: MutPointer[BFloat16, _], src: QAicBuf, count: Int
) raises:
    # SAFETY: `dst` points to `count` contiguous writable `BFloat16` elements
    # (`count * 2` bytes) and remains live for the synchronous FFI call.
    qaic_copy_jit_buffer(
        src,
        dst.unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(count * 2),
        QAIC_COPY_FROM_DEVICE,
    )


def run_bf16(m: Int, k: Int, n: Int, ctx: DeviceContext) raises:
    print("  bf16", m, "x", k, "x", n, flush=True)
    var jit_device = qaic_get_jit_device(ctx)
    var jit_func = compile_and_load_hmx_matmul[is_bf16=True](ctx)

    var a_buf = alloc_dev_16b(ctx, jit_device, m * k)
    var b_buf = alloc_dev_16b(ctx, jit_device, k * n)
    var c_buf = alloc_dev_16b(ctx, jit_device, m * n)

    var a = List[BFloat16](length=m * k, fill=BFloat16(0))
    var b = List[BFloat16](length=k * n, fill=BFloat16(0))
    var c = List[BFloat16](length=m * n, fill=BFloat16(0))
    var expected = List[BFloat16](length=m * n, fill=BFloat16(0))

    # A distinct fixed seed per shape keeps the checksums reproducible.
    var rng = Xorshift32(state=UInt32((m << 20) | (k << 10) | n))
    fill_bf16(rng, a.unsafe_ptr(), m * k)
    fill_bf16(rng, b.unsafe_ptr(), k * n)

    copy_to_device(a_buf, a.unsafe_ptr(), m * k)
    copy_to_device(b_buf, b.unsafe_ptr(), k * n)
    run_hmx_matmul(ctx, jit_device, jit_func, c_buf, a_buf, b_buf, m, k, n)
    copy_from_device(c.unsafe_ptr(), c_buf, m * n)

    cpu_matmul_bf16(
        a.unsafe_ptr(), b.unsafe_ptr(), expected.unsafe_ptr(), m, k, n
    )
    var result = verify_matmul[DType.bfloat16](
        c.unsafe_ptr(), expected.unsafe_ptr(), m * n, rel_tol=rel_tol
    )
    print_verify_result(result, m * n)
    print(
        "  Output checksum:", hex(checksum(c.unsafe_ptr(), m * n)), flush=True
    )

    qaic_release_jit_buffer(ctx, a_buf)
    qaic_release_jit_buffer(ctx, b_buf)
    qaic_release_jit_buffer(ctx, c_buf)
    qaic_release_jit_function(jit_func)

    assert_true(result.passed())


def test_hmx_bf16_square() raises:
    comptime if is_aic200():
        print_test_header("HMX BF16 matmul: square shapes")
        var ctx = DeviceContext.qaic(device_id=0)
        run_bf16(32, 32, 32, ctx)
        run_bf16(64, 64, 64, ctx)
        run_bf16(128, 128, 128, ctx)


def test_hmx_bf16_rectangular() raises:
    comptime if is_aic200():
        print_test_header("HMX BF16 matmul: rectangular shapes")
        var ctx = DeviceContext.qaic(device_id=0)
        run_bf16(32, 64, 128, ctx)
        run_bf16(128, 32, 64, ctx)
        run_bf16(64, 128, 32, ctx)
        run_bf16(256, 128, 64, ctx)


def test_hmx_bf16_k_scaling() raises:
    # K below 64 takes the single-crouton MAC; 64 and above take `:deep`.
    comptime if is_aic200():
        print_test_header("HMX BF16 matmul: K sweep")
        var ctx = DeviceContext.qaic(device_id=0)
        run_bf16(64, 32, 64, ctx)
        run_bf16(64, 128, 64, ctx)
        run_bf16(64, 512, 64, ctx)
        print_separator()
        print("TEST PASSED!")
        print_separator()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
