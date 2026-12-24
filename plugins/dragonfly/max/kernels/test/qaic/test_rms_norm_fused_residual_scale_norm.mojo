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
# Device-enqueue kernel-level test for the fused RMSNorm + residual-add +
# broadcast-scale + RMSNorm composition, the op every Gemma4 TP=4 layer boundary
# lowers to (`norm.rms_norm_fused_residual_scale_norm`). Sibling of
# `test_rms_norm_fused_residual_add.mojo`; the only semantic difference is the
# broadcast `layer_scalar` multiply between the residual add and norm2.
#
# The kernel computes, in one launch:
#     residual_output = layer_scalar * (rms_norm(input, gamma1, eps1, wo1)
#                                       + residual_input)
#     output          = rms_norm(residual_output, gamma2, eps2, wo2)
#
# The scale is applied BEFORE norm2 and does not cancel: `rms(c*x) != rms(x)` at
# finite eps, and `residual_output` is itself an op output (the next layer's
# residual stream).
#
# Both device outputs are checked two ways:
#   1. Against an fp32 host reference mirroring the kernel's dtype handling
#      (fp32 inverse-RMS accumulation, fp16 residual add, fp16 scale
#      multiply, and both `multiply_before_cast` cast orders) -- `run_case`,
#      which covers the decode shape `num_rows=1, length=2816`.
#   2. `layer_scalar == 1.0` pinned bit-identical against
#      `rms_norm_fused_residual_add`
#      (`test_unit_scale_matches_fused_residual_add`), proving the scale step
#      is the only difference between the two kernels.
from std.math import sqrt
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.rms_norm import (
    rms_norm_fused_residual_add,
    rms_norm_fused_residual_scale_norm,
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

    def next_signed(mut self) -> Float32:
        # Roughly [-2, 2).
        return (
            Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0) - 0.5
        ) * 4.0


def _norm_row_ref[
    multiply_before_cast: Bool
](
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    length: Int,
    eps: Float32,
    weight_offset: Float16,
):
    """fp32-reference RMSNorm of one row, matching the kernel's dtype handling.
    """
    var ms = Float32(0.0)
    for i in range(length):
        var x = src.unsafe_offset(i)[].cast[.float32]()
        ms += x * x
    ms /= Float32(length)
    var inv_rms = Float32(1.0) / sqrt(ms + eps)

    for i in range(length):
        var x = src.unsafe_offset(i)[].cast[.float32]()

        comptime if multiply_before_cast:
            # Keep x * inv_rms * (gamma + wo) in fp32, down-cast once.
            var gamma_accum = (
                gamma.unsafe_offset(i)[].cast[.float32]()
                + weight_offset.cast[.float32]()
            )
            dst.unsafe_offset(i)[] = (x * inv_rms * gamma_accum).cast[
                .float16
            ]()
        else:
            # Down-cast the normalized value first, then multiply in fp16.
            var normed = (x * inv_rms).cast[.float16]()
            dst.unsafe_offset(i)[] = normed * (
                gamma.unsafe_offset(i)[] + weight_offset
            )


def run_case[
    multiply_before_cast: Bool
](
    num_rows: Int,
    length: Int,
    eps1: Float32,
    eps2: Float32,
    wo1: Float16,
    wo2: Float16,
    layer_scalar: Float16,
    seed: UInt32,
) raises -> Bool:
    print(
        "== fused_residual_scale_norm  rows=",
        num_rows,
        " len=",
        length,
        " mbc=",
        multiply_before_cast,
        " scale=",
        layer_scalar,
        " wo1=",
        wo1,
        " wo2=",
        wo2,
        " ==",
    )
    var n = num_rows * length

    var input = List(length=n, fill=Float16(0))
    var residual_input = List(length=n, fill=Float16(0))
    var gamma1 = List(length=length, fill=Float16(0))
    var gamma2 = List(length=length, fill=Float16(0))
    var scalar_host: List[Float16] = [layer_scalar]
    var output = List(length=n, fill=Float16(0))
    var residual_output = List(length=n, fill=Float16(0))

    var rng = Rng(s=seed)
    for i in range(n):
        input[i] = Float16(rng.next_signed())
        residual_input[i] = Float16(rng.next_signed())
    # Non-unit gammas so the weight (and weight_offset) actually affect output.
    for i in range(length):
        gamma1[i] = Float16(rng.next_signed() * Float32(0.5))
        gamma2[i] = Float16(rng.next_signed() * Float32(0.5))

    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[.float16](n)
        var resid_in_dev = ctx.enqueue_create_buffer[.float16](n)
        var gamma1_dev = ctx.enqueue_create_buffer[.float16](length)
        var gamma2_dev = ctx.enqueue_create_buffer[.float16](length)
        var scalar_dev = ctx.enqueue_create_buffer[.float16](1)
        var output_dev = ctx.enqueue_create_buffer[.float16](n)
        var resid_out_dev = ctx.enqueue_create_buffer[.float16](n)

        ctx.enqueue_copy(input_dev, input)
        ctx.enqueue_copy(resid_in_dev, residual_input)
        ctx.enqueue_copy(gamma1_dev, gamma1)
        ctx.enqueue_copy(gamma2_dev, gamma2)
        ctx.enqueue_copy(scalar_dev, scalar_host)
        ctx.synchronize()

        rms_norm_fused_residual_scale_norm[
            num_cores=DRAGONFLY_NUM_CORES,
            multiply_before_cast=multiply_before_cast,
        ](
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            resid_out_dev.unsafe_ptr().as_unsafe_any_origin(),
            input_dev.unsafe_ptr().as_unsafe_any_origin(),
            resid_in_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma1_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma2_dev.unsafe_ptr().as_unsafe_any_origin(),
            scalar_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps1,
            eps2,
            wo1,
            wo2,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output, output_dev)
        ctx.enqueue_copy(residual_output, resid_out_dev)
        ctx.synchronize()

    # ---- fp32 host reference (mirrors the kernel's dtype handling) ----
    var tmp = List(length=n, fill=Float16(0))  # rms_norm(input, gamma1)
    var scaled_ref = List(
        length=n, fill=Float16(0)
    )  # residual_output reference
    var out_ref = List(length=n, fill=Float16(0))  # output reference

    for r in range(num_rows):
        var off = r * length
        _norm_row_ref[multiply_before_cast](
            input.unsafe_ptr().unsafe_offset(off),
            gamma1.unsafe_ptr(),
            tmp.unsafe_ptr().unsafe_offset(off),
            length,
            eps1,
            wo1,
        )
        # fp16 residual add then fp16 broadcast scale, exactly like
        # elemwise_multi_nsp_impl followed by scale_by_scalar_ptr_impl.
        for i in range(length):
            scaled_ref[off + i] = (
                tmp[off + i] + residual_input[off + i]
            ) * layer_scalar
        _norm_row_ref[multiply_before_cast](
            scaled_ref.unsafe_ptr().unsafe_offset(off),
            gamma2.unsafe_ptr(),
            out_ref.unsafe_ptr().unsafe_offset(off),
            length,
            eps2,
            wo2,
        )

    var max_err_resid = Float32(0.0)
    var max_err_out = Float32(0.0)
    for i in range(n):
        var er = abs(
            residual_output[i].cast[.float32]() - scaled_ref[i].cast[.float32]()
        )
        if er > max_err_resid:
            max_err_resid = er
        var eo = abs(output[i].cast[.float32]() - out_ref[i].cast[.float32]())
        if eo > max_err_out:
            max_err_out = eo

    # `residual_output` carries the scale, so its absolute error scales with it;
    # `output` is renormalized and stays on the sibling test's 2e-2 footing.
    var tol_resid = Float32(2e-2) * max(
        Float32(1.0), abs(layer_scalar.cast[.float32]())
    )
    var passed = max_err_resid < tol_resid and max_err_out < Float32(2e-2)
    print(
        "  max_err residual_output=",
        max_err_resid,
        " output=",
        max_err_out,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # This list's last use is an async copy; keep it alive past the sync.
    _ = scalar_host^
    return passed


def test_unit_scale_matches_fused_residual_add() raises -> Bool:
    """`layer_scalar == 1.0` must reproduce `rms_norm_fused_residual_add` bit
    for bit, pinning the scale multiply as the sole difference between the two
    kernels."""
    comptime num_rows = 16
    comptime length = 1024
    var n = num_rows * length
    var eps = Float32(1e-6)
    var wo = Float16(0.0)

    print(
        "== unit_scale vs fused_residual_add  rows=",
        num_rows,
        " len=",
        length,
        " ==",
    )

    var input = List(length=n, fill=Float16(0))
    var residual_input = List(length=n, fill=Float16(0))
    var gamma1 = List(length=length, fill=Float16(0))
    var gamma2 = List(length=length, fill=Float16(0))
    var scalar_host: List[Float16] = [Float16(1.0)]
    var out_scale = List(length=n, fill=Float16(0))
    var resid_scale = List(length=n, fill=Float16(0))
    var out_add = List(length=n, fill=Float16(0))
    var resid_add = List(length=n, fill=Float16(0))

    var rng = Rng(s=UInt32(0xC0FFEE))
    for i in range(n):
        input[i] = Float16(rng.next_signed())
        residual_input[i] = Float16(rng.next_signed())
    for i in range(length):
        gamma1[i] = Float16(rng.next_signed() * Float32(0.5))
        gamma2[i] = Float16(rng.next_signed() * Float32(0.5))

    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[.float16](n)
        var resid_in_dev = ctx.enqueue_create_buffer[.float16](n)
        var gamma1_dev = ctx.enqueue_create_buffer[.float16](length)
        var gamma2_dev = ctx.enqueue_create_buffer[.float16](length)
        var scalar_dev = ctx.enqueue_create_buffer[.float16](1)
        var out_scale_dev = ctx.enqueue_create_buffer[.float16](n)
        var resid_scale_dev = ctx.enqueue_create_buffer[.float16](n)
        var out_add_dev = ctx.enqueue_create_buffer[.float16](n)
        var resid_add_dev = ctx.enqueue_create_buffer[.float16](n)

        ctx.enqueue_copy(input_dev, input)
        ctx.enqueue_copy(resid_in_dev, residual_input)
        ctx.enqueue_copy(gamma1_dev, gamma1)
        ctx.enqueue_copy(gamma2_dev, gamma2)
        ctx.enqueue_copy(scalar_dev, scalar_host)
        ctx.synchronize()

        rms_norm_fused_residual_scale_norm[
            num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=True
        ](
            out_scale_dev.unsafe_ptr().as_unsafe_any_origin(),
            resid_scale_dev.unsafe_ptr().as_unsafe_any_origin(),
            input_dev.unsafe_ptr().as_unsafe_any_origin(),
            resid_in_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma1_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma2_dev.unsafe_ptr().as_unsafe_any_origin(),
            scalar_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps,
            eps,
            wo,
            wo,
            ctx,
        )
        rms_norm_fused_residual_add[
            num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=True
        ](
            out_add_dev.unsafe_ptr().as_unsafe_any_origin(),
            resid_add_dev.unsafe_ptr().as_unsafe_any_origin(),
            input_dev.unsafe_ptr().as_unsafe_any_origin(),
            resid_in_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma1_dev.unsafe_ptr().as_unsafe_any_origin(),
            gamma2_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_rows,
            length,
            eps,
            eps,
            wo,
            wo,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_scale, out_scale_dev)
        ctx.enqueue_copy(resid_scale, resid_scale_dev)
        ctx.enqueue_copy(out_add, out_add_dev)
        ctx.enqueue_copy(resid_add, resid_add_dev)
        ctx.synchronize()

    var mismatches = 0
    for i in range(n):
        if out_scale[i] != out_add[i] or resid_scale[i] != resid_add[i]:
            mismatches += 1
    var passed = mismatches == 0
    print("  mismatches=", mismatches, " ->", "PASS" if passed else "FAIL")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = input^
    _ = residual_input^
    _ = gamma1^
    _ = gamma2^
    _ = scalar_host^
    return passed


def main() raises:
    # Gemma4-31B layer boundary as the model actually emits it: real hidden
    # width (5376), `multiply_before_cast=True` and `weight_offset=0` (what
    # `_fused_residual_scale_norm` in the pipeline passes), non-unit scale.
    var t1 = run_case[multiply_before_cast=True](
        32,
        5376,
        Float32(1e-6),
        Float32(1e-6),
        Float16(0.0),
        Float16(0.0),
        Float16(1.4453125),
        UInt32(0x1234),
    )
    # Fewer rows than cores: exercises the idle-core path in the norm steps
    # while the add and the scale still partition all elements across cores.
    var t2 = run_case[multiply_before_cast=True](
        DRAGONFLY_NUM_CORES // 2,
        2048,
        Float32(1e-6),
        Float32(1e-6),
        Float16(0.0),
        Float16(0.0),
        Float16(0.5),
        UInt32(0x5678),
    )
    # Llama-style: multiply_before_cast=False, plus a tail (130 = 2*64 + 2) to
    # exercise the masked tail path under both norms and the scale.
    var t3 = run_case[multiply_before_cast=False](
        20,
        130,
        Float32(1e-5),
        Float32(1e-5),
        Float16(0.0),
        Float16(0.0),
        Float16(2.0),
        UInt32(0x9ABC),
    )
    # Non-zero weight_offset with a scale that shrinks the residual stream,
    # so a dropped or misordered scale step cannot hide behind norm2.
    var t4 = run_case[multiply_before_cast=True](
        8,
        5376,
        Float32(1e-6),
        Float32(1e-6),
        Float16(1.0),
        Float16(1.0),
        Float16(0.0625),
        UInt32(0xDEF0),
    )
    var t5 = test_unit_scale_matches_fused_residual_add()

    var all_ok = t1 and t2 and t3 and t4 and t5
    print("")
    print("==== summary ====")
    print("  gemma4_31b_boundary : ", "PASS" if t1 else "FAIL")
    print("  fewrows_halfscale   : ", "PASS" if t2 else "FAIL")
    print("  tail_mbc_false      : ", "PASS" if t3 else "FAIL")
    print("  weight_offset_shrink: ", "PASS" if t4 else "FAIL")
    print("  unit_scale_bitident : ", "PASS" if t5 else "FAIL")

    if not all_ok:
        exit(1)
