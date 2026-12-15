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
#
# Device-enqueue test for the residual-add + RMSNorm kernel behind the dragonfly
# `mo.composite.distributed.allreduce_add_rms_norm_quant_fp8` registration:
#     residual_output = input + residual_input
#     output          = rms_norm(residual_output, gamma, eps, wo)
#
# The registration runs it in place (`input` aliases `residual_output`, both
# being the allreduce destination), so every case runs that way.
from std.math import max, sqrt
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.rms_norm import residual_add_rms_norm
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_signed(mut self) -> Float32:
        # Roughly [-2, 2).
        return (
            Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0) - 0.5
        ) * 4.0


def run_case[
    multiply_before_cast: Bool
](
    num_rows: Int, length: Int, eps: Float32, wo: Float16, seed: UInt32
) raises -> Bool:
    print(
        "== residual_add_rms_norm  rows=",
        num_rows,
        " len=",
        length,
        " mbc=",
        multiply_before_cast,
        " wo=",
        wo,
        " ==",
    )
    var n = num_rows * length

    var input = List(length=n, fill=Float16(0))
    var residual_input = List(length=n, fill=Float16(0))
    var gamma = List(length=length, fill=Float16(0))
    var output = List(length=n, fill=Float16(0))
    var residual_output = List(length=n, fill=Float16(0))

    var rng = Rng(s=seed)
    for i in range(n):
        input[i] = Float16(rng.next_signed())
        residual_input[i] = Float16(rng.next_signed())
    for i in range(length):
        gamma[i] = Float16(rng.next_signed() * Float32(0.5))

    with DeviceContext.qaic() as ctx:
        var inout_dev = ctx.enqueue_create_buffer[.float16](n)
        var resid_in_dev = ctx.enqueue_create_buffer[.float16](n)
        var gamma_dev = ctx.enqueue_create_buffer[.float16](length)
        var output_dev = ctx.enqueue_create_buffer[.float16](n)

        ctx.enqueue_copy(inout_dev, input)
        ctx.enqueue_copy(resid_in_dev, residual_input)
        ctx.enqueue_copy(gamma_dev, gamma)
        ctx.synchronize()

        residual_add_rms_norm[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            inout_dev.unsafe_ptr().as_unsafe_any_origin(),
            inout_dev.unsafe_ptr().as_unsafe_any_origin(),
            resid_in_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps,
            wo,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output, output_dev)
        ctx.enqueue_copy(residual_output, inout_dev)
        ctx.synchronize()

    var max_err_resid = Float32(0.0)
    var max_err_out = Float32(0.0)
    for r in range(num_rows):
        var off = r * length
        var ms = Float32(0.0)
        for i in range(length):
            # fp16 add, like the unfused `mo.add`.
            var radd = input[off + i] + residual_input[off + i]
            var er = abs(
                residual_output[off + i].cast[.float32]()
                - radd.cast[.float32]()
            )
            max_err_resid = max(max_err_resid, er)
            ms += radd.cast[.float32]() * radd.cast[.float32]()
        var inv_rms = Float32(1.0) / sqrt(ms / Float32(length) + eps)

        for i in range(length):
            var x = (input[off + i] + residual_input[off + i]).cast[.float32]()
            var ref_val: Float16
            comptime if multiply_before_cast:
                var g = gamma[i].cast[.float32]() + wo.cast[.float32]()
                ref_val = (x * inv_rms * g).cast[.float16]()
            else:
                ref_val = (x * inv_rms).cast[.float16]() * (gamma[i] + wo)
            var eo = abs(
                output[off + i].cast[.float32]() - ref_val.cast[.float32]()
            )
            max_err_out = max(max_err_out, eo)

    var tol = Float32(2e-2)
    var passed = max_err_resid == 0.0 and max_err_out < tol
    print(
        "  max_err residual_output=",
        max_err_resid,
        " output=",
        max_err_out,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


def main() raises:
    # gpt-oss hidden width, enough rows to span every core.
    var t1 = run_case[multiply_before_cast=True](
        32, 2880, Float32(1e-5), Float16(0.0), UInt32(0x1234)
    )
    # Decode: a single row leaves all but one core idle.
    var t2 = run_case[multiply_before_cast=True](
        1, 2880, Float32(1e-5), Float16(1.0), UInt32(0x5678)
    )
    # Llama-style cast order plus a masked tail (130 = 2*64 + 2).
    var t3 = run_case[multiply_before_cast=False](
        20, 130, Float32(1e-6), Float16(0.0), UInt32(0x9ABC)
    )

    print("")
    print("==== summary ====")
    print("  wide    : ", "PASS" if t1 else "FAIL")
    print("  decode  : ", "PASS" if t2 else "FAIL")
    print("  tail    : ", "PASS" if t3 else "FAIL")

    if not (t1 and t2 and t3):
        exit(1)
