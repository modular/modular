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
# Device tests of the layer_norm kernel, over the last axis of fp16 rows,
# against a float64 reference on the host.
from std.math import abs, cos, log, sqrt
from std.sys import exit
from std.utils.numerics import nan

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.layer_norm import (
    layer_norm,
    layer_norm_gated_residual,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float64:
        return Float64(Int(self.next_u32() & 0xFFFF)) / 65536.0

    def next_normal(mut self) -> Float64:
        """Returns a standard normal sample, by Box-Muller."""
        # 1 - u keeps the log's argument in (0, 1].
        var u1 = 1.0 - self.next_unit()
        var u2 = self.next_unit()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.141592653589793 * u2)


def check(
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    x: ImmPointer[Float16, _],
    gamma: ImmPointer[Float16, _],
    beta: ImmPointer[Float16, _],
    rtol: Float64,
    atol: Float64,
) raises -> Bool:
    """Runs layer_norm on the device and compares each element with the
    reference, as `numpy.testing.assert_allclose` does."""
    var n = num_rows * length
    # A NaN in an element no core wrote fails the comparison.
    var output = List(length=n, fill=nan[.float16]())

    with DeviceContext.qaic() as ctx:
        var x_dev = ctx.enqueue_create_buffer[.float16](n)
        var output_dev = ctx.enqueue_create_buffer[.float16](n)
        var gamma_dev = ctx.enqueue_create_buffer[.float16](length)
        var beta_dev = ctx.enqueue_create_buffer[.float16](length)
        ctx.enqueue_copy(x_dev, x)
        ctx.enqueue_copy(output_dev, output)
        ctx.enqueue_copy(gamma_dev, gamma)
        ctx.enqueue_copy(beta_dev, beta)
        ctx.synchronize()

        layer_norm[num_cores=DRAGONFLY_NUM_CORES](
            x_dev.unsafe_ptr().as_unsafe_any_origin(),
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma_dev.unsafe_ptr().as_unsafe_any_origin(),
            beta_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            epsilon,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output, output_dev)
        ctx.synchronize()

    var max_err = Float64(0)
    var mismatches = 0
    for row in range(num_rows):
        var base = row * length
        var mean = Float64(0)
        for i in range(length):
            mean += x.unsafe_offset(base + i)[].cast[.float64]()
        mean /= Float64(length)
        var variance = Float64(0)
        for i in range(length):
            var d = x.unsafe_offset(base + i)[].cast[.float64]() - mean
            variance += d * d
        variance /= Float64(length)
        var inv_std = 1.0 / sqrt(variance + Float64(epsilon))
        for i in range(length):
            var centered = x.unsafe_offset(base + i)[].cast[.float64]() - mean
            var expected = (
                centered * inv_std * gamma.unsafe_offset(i)[].cast[.float64]()
                + beta.unsafe_offset(i)[].cast[.float64]()
            )
            var got = output[base + i].cast[.float64]()
            var err = abs(got - expected)
            if not (err <= atol + rtol * abs(expected)):
                mismatches += 1
            if err > max_err:
                max_err = err

    print("  max_err=", max_err, " mismatches=", mismatches)
    return mismatches == 0


def test_random(
    num_rows: Int, length: Int, epsilon: Float32, seed: UInt32
) raises -> Bool:
    print(
        "== test_random: [", num_rows, ",", length, "] epsilon=", epsilon, "=="
    )
    var rng = Rng(s=seed)
    var x = List(length=num_rows * length, fill=Float16(0))
    var gamma = List(length=length, fill=Float16(0))
    var beta = List(length=length, fill=Float16(0))
    for i in range(num_rows * length):
        x[i] = Float16(rng.next_normal())
    for i in range(length):
        gamma[i] = Float16(rng.next_normal())
        beta[i] = Float16(rng.next_normal())
    var ok = check(
        num_rows,
        length,
        epsilon,
        x.unsafe_ptr(),
        gamma.unsafe_ptr(),
        beta.unsafe_ptr(),
        2e-2,
        2e-2,
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_tiny_epsilon() raises -> Bool:
    """A constant row normalizes to zero, also with an epsilon so small that
    `1 / sqrt(epsilon)` is past the fp16 maximum."""
    print("== test_tiny_epsilon: [4, 768] epsilon=1e-12 ==")
    comptime num_rows = 4
    comptime length = 768
    var x = List(length=num_rows * length, fill=Float16(0.5))
    var gamma = List(length=length, fill=Float16(1.0))
    var beta = List(length=length, fill=Float16(0.0))
    var ok = check(
        num_rows,
        length,
        1e-12,
        x.unsafe_ptr(),
        gamma.unsafe_ptr(),
        beta.unsafe_ptr(),
        0.0,
        0.0,
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_low_variance() raises -> Bool:
    """Rows whose variance is in fp16's subnormal range, below FLUX.2's 1e-6
    epsilon, keep that variance's precision through the epsilon add."""
    print("== test_low_variance: [16, 768] std=2e-4 epsilon=1e-6 ==")
    comptime num_rows = 16
    comptime length = 768
    var rng = Rng(s=UInt32(0x51A7E003))
    var x = List(length=num_rows * length, fill=Float16(0))
    var gamma = List(length=length, fill=Float16(1.0))
    var beta = List(length=length, fill=Float16(0.0))
    for i in range(num_rows * length):
        x[i] = Float16(2e-4 * rng.next_normal())
    var ok = check(
        num_rows,
        length,
        1e-6,
        x.unsafe_ptr(),
        gamma.unsafe_ptr(),
        beta.unsafe_ptr(),
        3e-3,
        1e-4,
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_large_gamma() raises -> Bool:
    """A gamma above 1 on rows whose spread passes 65504 / gamma stays finite:
    FLUX.2 folds its `1 + scale` modulation into gamma, and its residual
    stream reaches values in the thousands."""
    print("== test_large_gamma: [16, 6144] std=5000 gamma=8 epsilon=1e-6 ==")
    comptime num_rows = 16
    comptime length = 6144
    var rng = Rng(s=UInt32(0x51A7E004))
    var x = List(length=num_rows * length, fill=Float16(0))
    var gamma = List(length=length, fill=Float16(8.0))
    var beta = List(length=length, fill=Float16(0))
    for i in range(num_rows * length):
        x[i] = Float16(5000.0 * rng.next_normal())
    for i in range(length):
        beta[i] = Float16(rng.next_normal())
    var ok = check(
        num_rows,
        length,
        1e-6,
        x.unsafe_ptr(),
        gamma.unsafe_ptr(),
        beta.unsafe_ptr(),
        2e-2,
        2e-2,
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def check_gated[
    clamp: Bool
](
    num_rows: Int,
    length: Int,
    epsilon: Float32,
    residual: ImmPointer[Float16, _],
    update: ImmPointer[Float16, _],
    gate: ImmPointer[Float16, _],
    gamma: ImmPointer[Float16, _],
    beta: ImmPointer[Float16, _],
    rtol: Float64,
    atol: Float64,
) raises -> Bool:
    """Runs layer_norm_gated_residual on the device and compares both outputs
    with the reference, as `numpy.testing.assert_allclose` does.

    The reference rounds `gate * update` and the sum to fp16 as the kernel
    does. HVX fp16 arithmetic need not round as the host does, so the
    residual output is compared within two fp16 ulps.
    """
    var n = num_rows * length
    # A NaN in an element no core wrote fails the comparison.
    var output = List(length=n, fill=nan[.float16]())
    var residual_out = List(length=n, fill=nan[.float16]())

    with DeviceContext.qaic() as ctx:
        var residual_dev = ctx.enqueue_create_buffer[.float16](n)
        var update_dev = ctx.enqueue_create_buffer[.float16](n)
        var output_dev = ctx.enqueue_create_buffer[.float16](n)
        var residual_out_dev = ctx.enqueue_create_buffer[.float16](n)
        var gate_dev = ctx.enqueue_create_buffer[.float16](length)
        var gamma_dev = ctx.enqueue_create_buffer[.float16](length)
        var beta_dev = ctx.enqueue_create_buffer[.float16](length)
        ctx.enqueue_copy(residual_dev, residual)
        ctx.enqueue_copy(update_dev, update)
        ctx.enqueue_copy(output_dev, output)
        ctx.enqueue_copy(residual_out_dev, residual_out)
        ctx.enqueue_copy(gate_dev, gate)
        ctx.enqueue_copy(gamma_dev, gamma)
        ctx.enqueue_copy(beta_dev, beta)
        ctx.synchronize()

        layer_norm_gated_residual[num_cores=DRAGONFLY_NUM_CORES, clamp=clamp](
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            residual_out_dev.unsafe_ptr().as_unsafe_any_origin(),
            residual_dev.unsafe_ptr().as_unsafe_any_origin(),
            update_dev.unsafe_ptr().as_unsafe_any_origin(),
            gate_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma_dev.unsafe_ptr().as_unsafe_any_origin(),
            beta_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            epsilon,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output, output_dev)
        ctx.enqueue_copy(residual_out, residual_out_dev)
        ctx.synchronize()

    var max_err = Float64(0)
    var mismatches = 0
    var residual_mismatches = 0
    var r = List(length=length, fill=Float64(0))
    for row in range(num_rows):
        var base = row * length
        var mean = Float64(0)
        for i in range(length):
            var gated = (
                gate.unsafe_offset(i)[] * update.unsafe_offset(base + i)[]
            )
            var sum = residual.unsafe_offset(base + i)[] + gated
            comptime if clamp:
                sum = sum.clamp(Float16(-65504), Float16(65504))
            r[i] = sum.cast[.float64]()
            var residual_err = abs(
                residual_out[base + i].cast[.float64]() - r[i]
            )
            if not (residual_err <= 2e-3 * abs(r[i]) + 1e-3):
                residual_mismatches += 1
            mean += r[i]
        mean /= Float64(length)
        var variance = Float64(0)
        for i in range(length):
            variance += (r[i] - mean) * (r[i] - mean)
        variance /= Float64(length)
        var inv_std = 1.0 / sqrt(variance + Float64(epsilon))
        for i in range(length):
            var expected = (r[i] - mean) * inv_std * gamma.unsafe_offset(
                i
            )[].cast[.float64]() + beta.unsafe_offset(i)[].cast[.float64]()
            var got = output[base + i].cast[.float64]()
            var err = abs(got - expected)
            if not (err <= atol + rtol * abs(expected)):
                mismatches += 1
            if err > max_err:
                max_err = err

    print(
        "  max_err=",
        max_err,
        " mismatches=",
        mismatches,
        " residual_mismatches=",
        residual_mismatches,
    )
    return mismatches == 0 and residual_mismatches == 0


def test_gated_random(num_rows: Int, length: Int, seed: UInt32) raises -> Bool:
    print("== test_gated_random: [", num_rows, ",", length, "] ==")
    var rng = Rng(s=seed)
    var n = num_rows * length
    var residual = List(length=n, fill=Float16(0))
    var update = List(length=n, fill=Float16(0))
    var gate = List(length=length, fill=Float16(0))
    var gamma = List(length=length, fill=Float16(0))
    var beta = List(length=length, fill=Float16(0))
    for i in range(n):
        residual[i] = Float16(10.0 * rng.next_normal())
        update[i] = Float16(rng.next_normal())
    for i in range(length):
        gate[i] = Float16(rng.next_normal())
        gamma[i] = Float16(1.0 + 0.5 * rng.next_normal())
        beta[i] = Float16(rng.next_normal())
    var ok = check_gated[clamp=False](
        num_rows,
        length,
        1e-6,
        residual.unsafe_ptr(),
        update.unsafe_ptr(),
        gate.unsafe_ptr(),
        gamma.unsafe_ptr(),
        beta.unsafe_ptr(),
        2e-2,
        2e-2,
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_gated_clamp() raises -> Bool:
    """A gated sum past the fp16 maximum is stored as 65504, as FLUX.2's
    fp16 clamp after each block does, and the row still normalizes."""
    print("== test_gated_clamp: [16, 768] ==")
    comptime num_rows = 16
    comptime length = 768
    var rng = Rng(s=UInt32(0x51A7E005))
    var residual = List(length=num_rows * length, fill=Float16(0))
    var update = List(length=num_rows * length, fill=Float16(0))
    var gate = List(length=length, fill=Float16(2.0))
    var gamma = List(length=length, fill=Float16(1.0))
    var beta = List(length=length, fill=Float16(0))
    for i in range(num_rows * length):
        residual[i] = Float16(100.0 * rng.next_normal())
        update[i] = Float16(rng.next_normal())
    # Four elements of each row overflow before the clamp, two to +inf and two
    # to -inf, so the row mean stays small: `x - mean` is computed in fp16
    # and would itself overflow next to +-65504 for a mean past about 15.
    for row in range(num_rows):
        for col in [0, 1, 384, 385]:
            var i = row * length + col
            var sign = Float16(1) if col % 2 == 0 else Float16(-1)
            residual[i] = sign * Float16(60000.0)
            update[i] = sign * Float16(30000.0)
    var ok = check_gated[clamp=True](
        num_rows,
        length,
        1e-6,
        residual.unsafe_ptr(),
        update.unsafe_ptr(),
        gate.unsafe_ptr(),
        gamma.unsafe_ptr(),
        beta.unsafe_ptr(),
        2e-2,
        2e-2,
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def main() raises:
    # 1e-5 is GPT-2's epsilon. 0.1 is large enough that a kernel that ignores
    # its epsilon fails. [40, 768] has more rows than cores, at GPT-2's hidden
    # size; [3, 64] has fewer. At FLUX.2's hidden size, [6000, 6144] gives each
    # AI100 core three VTCM tiles, so the pipeline prefetches a full tile and
    # reuses a buffer after its writeback.
    var t_small_gpt2 = test_random(3, 64, 1e-5, UInt32(0x1A7E0001))
    var t_small_large_eps = test_random(3, 64, 0.1, UInt32(0x1A7E0002))
    var t_gpt2 = test_random(40, 768, 1e-5, UInt32(0x1A7E0003))
    var t_large_eps = test_random(40, 768, 0.1, UInt32(0x1A7E0004))
    var t_tiles = test_random(6000, 6144, 1e-6, UInt32(0x1A7E0005))
    var t_tiny = test_tiny_epsilon()
    var t_low = test_low_variance()
    var t_large_gamma = test_large_gamma()
    # [3, 100] has fewer rows than cores and a row tail past the last full
    # vector.
    var t_gated_small = test_gated_random(3, 100, UInt32(0x6A7E0001))
    var t_gated = test_gated_random(40, 768, UInt32(0x6A7E0002))
    # The gated kernel holds half the rows per tile, so [3200, 6144] gives each
    # AI100 core three tiles.
    var t_gated_tiles = test_gated_random(3200, 6144, UInt32(0x6A7E0003))
    var t_gated_clamp = test_gated_clamp()

    var all_ok = (
        t_small_gpt2
        and t_small_large_eps
        and t_gpt2
        and t_large_eps
        and t_tiles
        and t_tiny
        and t_low
        and t_large_gamma
        and t_gated_small
        and t_gated
        and t_gated_tiles
        and t_gated_clamp
    )

    print("")
    print("==== summary ====")
    print("  [3, 64] 1e-5    :", "PASS" if t_small_gpt2 else "FAIL")
    print("  [3, 64] 0.1     :", "PASS" if t_small_large_eps else "FAIL")
    print("  [40, 768] 1e-5  :", "PASS" if t_gpt2 else "FAIL")
    print("  [40, 768] 0.1   :", "PASS" if t_large_eps else "FAIL")
    print("  [6000, 6144]    :", "PASS" if t_tiles else "FAIL")
    print("  tiny_epsilon    :", "PASS" if t_tiny else "FAIL")
    print("  low_variance    :", "PASS" if t_low else "FAIL")
    print("  large_gamma     :", "PASS" if t_large_gamma else "FAIL")
    print("  gated [3, 100]  :", "PASS" if t_gated_small else "FAIL")
    print("  gated [40, 768] :", "PASS" if t_gated else "FAIL")
    print("  gated [3200, ..]:", "PASS" if t_gated_tiles else "FAIL")
    print("  gated clamp     :", "PASS" if t_gated_clamp else "FAIL")

    if not all_ok:
        exit(1)
