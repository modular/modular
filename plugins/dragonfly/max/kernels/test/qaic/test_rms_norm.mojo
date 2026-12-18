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
from builtin_kernels.qaic.rms_norm import RMSNorm2Pass, _rms_norm
from qaic_max.target import num_hvx_threads
from std.math import sqrt
from std.sys import exit


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def test_rms_norm_all_ones() -> Bool:
    print("== test_rms_norm_all_ones ==")
    comptime N = 64
    # eps is Float32 (kept full-precision through the kernel); weight_offset is
    # Scalar[dtype] (fp16) since it mixes with the fp16 gamma.
    var eps = Float32(1e-5)
    # Non-zero offset exercises the `weight_offset` path: effective gamma is
    # (gamma + weight_offset) = (1.0 + 0.5) = 1.5.
    var weight_offset = Float16(0.5)
    var input = List(length=N, fill=Float16(1.0))
    var gamma = List(length=N, fill=Float16(1.0))
    var output = List(length=N, fill=Float16(0))

    var kernel = RMSNorm2Pass[.float16](N, eps, weight_offset)
    kernel(
        output.unsafe_ptr(),
        input.unsafe_ptr(),
        gamma.unsafe_ptr(),
    )

    # ms = 1.0, inv_rms = 1/sqrt(1.0 + eps) ≈ 1.0
    var inv_rms = Float32(1.0) / sqrt(Float32(1.0) + eps)
    # (gamma + weight_offset) * x * inv_rms
    var expected = (
        (Float32(1.0) + weight_offset.cast[.float32]()) * Float32(1.0) * inv_rms
    )

    var max_err = Float32(0.0)
    for i in range(N):
        var err = abs(output[i].cast[.float32]() - expected)
        if err > max_err:
            max_err = err

    var passed = max_err < Float32(1e-2)
    print("  max_err=", max_err, " ->", "PASS" if passed else "FAIL")

    return passed


def test_rms_norm_multi_row() -> Bool:
    print("== test_rms_norm_multi_row ==")
    # The compute-thread count is arch-dependent, so scale the row count with
    # it rather than hardcoding: 3 rows per thread, every row owned by a thread.
    comptime NUM_COMPUTE_THREADS = num_hvx_threads()
    comptime NUM_ROWS = 3 * NUM_COMPUTE_THREADS
    comptime N = 64
    var eps = Float32(1e-5)
    var weight_offset = Float16(0.5)
    var rng = Rng(s=UInt32(0xDEADBEEF))

    var input = List(length=NUM_ROWS * N, fill=Float16(0))
    var gamma = List(length=N, fill=Float16(0))
    var output = List(length=NUM_ROWS * N, fill=Float16(0))

    for i in range(NUM_ROWS * N):
        input[i] = Float16((rng.next_unit() - Float32(0.5)) * Float32(4.0))
    for i in range(N):
        gamma[i] = Float16(rng.next_unit() * Float32(2.0))

    # _rms_norm shards rows across compute threads; drive every thread id so
    # all rows get written (mirrors how _layer_norm tests work).
    # multiply_before_cast=True is the Gemma-style (fp32 multiply) path.
    for thread_id in range(NUM_COMPUTE_THREADS):
        _rms_norm[dtype=.float16, multiply_before_cast=True](
            output.unsafe_ptr(),
            input.unsafe_ptr(),
            gamma.unsafe_ptr(),
            NUM_ROWS,
            N,
            UInt32(thread_id),
            eps,
            weight_offset,
        )

    # Reference: compute per-row in fp32, applying (gamma + weight_offset).
    var max_err = Float32(0.0)
    for row in range(NUM_ROWS):
        var ms = Float32(0.0)
        for i in range(N):
            var x = input[row * N + i].cast[.float32]()
            ms += x * x
        ms /= Float32(N)
        var inv_rms = Float32(1.0) / sqrt(ms + eps)

        for i in range(N):
            var x = input[row * N + i].cast[.float32]()
            var g = gamma[i].cast[.float32]()
            var expected = (g + weight_offset.cast[.float32]()) * x * inv_rms
            var err = abs(output[row * N + i].cast[.float32]() - expected)
            if err > max_err:
                max_err = err

    var passed = max_err < Float32(1e-2)
    print("  max_err=", max_err, " ->", "PASS" if passed else "FAIL")

    return passed


def test_rms_norm_tail() -> Bool:
    print("== test_rms_norm_tail ==")
    # 65 = 64 (one full HVX vector) + 1 tail element
    # 100 = 64 + 36 tail elements
    # Uses multiply_before_cast=False (Llama-style: cast-then-multiply) so the
    # tail-handling path is exercised under the other branch too.
    var eps = Float32(1e-5)
    var weight_offset = Float16(0.5)
    var passed = True
    for length in [65, 100]:
        var input = List(length=length, fill=Float16(0))
        var gamma = List(length=length, fill=Float16(0))
        var output = List(length=length, fill=Float16(0))

        var rng = Rng(s=UInt32(0xC0FFEE))
        for i in range(length):
            input[i] = Float16((rng.next_unit() - Float32(0.5)) * Float32(4.0))
            gamma[i] = Float16(rng.next_unit() + Float32(0.5))

        var kernel = RMSNorm2Pass[.float16, multiply_before_cast=False](
            length, eps, weight_offset
        )
        kernel(
            output.unsafe_ptr(),
            input.unsafe_ptr(),
            gamma.unsafe_ptr(),
        )

        var ms = Float32(0.0)
        for i in range(length):
            var x = input[i].cast[.float32]()
            ms += x * x
        ms /= Float32(length)
        var inv_rms = Float32(1.0) / sqrt(ms + eps)

        var max_err = Float32(0.0)
        for i in range(length):
            # multiply_before_cast=False: cast the normalized value to dtype
            # first, then multiply by (gamma + weight_offset) in dtype — mirror
            # that exactly so this validates the cast-after branch, not the
            # fp32 (multiply-before-cast) formula.
            var normed = (input[i].cast[.float32]() * inv_rms).cast[
                DType.float16
            ]()
            var expected = (normed * (gamma[i] + weight_offset)).cast[
                DType.float32
            ]()
            var err = abs(output[i].cast[.float32]() - expected)
            if err > max_err:
                max_err = err

        var ok = max_err < Float32(1e-2)
        print(
            "  length=",
            length,
            " max_err=",
            max_err,
            " ->",
            "PASS" if ok else "FAIL",
        )
        if not ok:
            passed = False

    return passed


def main():
    var t1 = test_rms_norm_all_ones()
    var t2 = test_rms_norm_multi_row()
    var t3 = test_rms_norm_tail()

    var all_ok = t1 and t2 and t3
    print("")
    print("==== summary ====")
    print("  rms_norm_all_ones   : ", "PASS" if t1 else "FAIL")
    print("  rms_norm_multi_row    : ", "PASS" if t2 else "FAIL")
    print("  rms_norm_tail     : ", "PASS" if t3 else "FAIL")

    if not all_ok:
        exit(1)
