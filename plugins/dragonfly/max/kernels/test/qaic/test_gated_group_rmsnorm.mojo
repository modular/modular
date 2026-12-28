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
"""Differential test for the gated group RMSNorm.

The reference is the Mamba-2-style `norm_before_gate=False` fusion the GPU
kernel documents (`max/kernels/src/state_space/gated_group_rmsnorm.mojo`),
shared by Qwen 3.5's DeltaNet output path: `gated = f32(y) * silu(f32(gate))`,
reduced for the RMSNorm *before* the fp32 weight multiply, round to `dtype`
between the normalisation and the weight scale. The SiLU uses
`exp_approx_fp32`, the same approximation as the kernel. Unlike the
sigmoid-gate variant, `weight` has length `num_groups * group_size` and is
indexed by the full intermediate column. A head dim of 128 is the Qwen 3.5
and Qwen 3.8 GDN shape; 100 leaves a scalar tail past the fp32 vector width.
"""

from std.math import rsqrt, sin
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.softmax.exp import exp_approx_fp32
from builtin_kernels.qaic.state_space import gated_group_rmsnorm_npu


def _silu(x: Float32) -> Float32:
    var e = exp_approx_fp32(SIMD[DType.float32, 1](-x))[0]
    return x / (Float32(1) + e)


def _value(i: Int, scale: Float64) -> Float32:
    return Float32(sin(Float64(i + 1) * scale) * 1.7)


def _run_case[
    dtype: DType, gate_dtype: DType
](
    ctx: DeviceContext,
    name: String,
    n_rows: Int,
    num_groups: Int,
    group_size: Int,
) raises -> Bool:
    var cols = num_groups * group_size
    var n = n_rows * cols
    var eps = Float32(1e-6)

    var y = List(
        length=n,
        fill_with=lambda (i: Int) -> Scalar[dtype]: Scalar[dtype](
            _value(i, 0.0371)
        ),
    )
    var gate = List(
        length=n,
        fill_with=lambda (i: Int) -> Scalar[gate_dtype]: Scalar[gate_dtype](
            _value(i + 3, 0.113)
        ),
    )
    var weight = List(
        length=cols,
        fill_with=lambda (j: Int) -> Float32: Float32(1)
        + _value(j, 0.0593) * Float32(0.25),
    )
    var out = List(length=n, fill=Scalar[dtype](-99.0))

    var y_d = ctx.enqueue_create_buffer[dtype](n)
    var gate_d = ctx.enqueue_create_buffer[gate_dtype](n)
    var w_d = ctx.enqueue_create_buffer[DType.float32](cols)
    var out_d = ctx.enqueue_create_buffer[dtype](n)
    ctx.enqueue_copy(y_d, y)
    ctx.enqueue_copy(gate_d, gate)
    ctx.enqueue_copy(w_d, weight)
    ctx.enqueue_copy(out_d, out)

    gated_group_rmsnorm_npu(
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        y_d.unsafe_ptr().as_unsafe_any_origin(),
        gate_d.unsafe_ptr().as_unsafe_any_origin(),
        w_d.unsafe_ptr().as_unsafe_any_origin(),
        n_rows,
        num_groups,
        group_size,
        eps,
        ctx,
    )
    ctx.synchronize()
    ctx.enqueue_copy(out, out_d)
    ctx.synchronize()

    var errors = 0
    var worst = Float64(0)
    for row in range(n_rows):
        for group in range(num_groups):
            var base = (row * num_groups + group) * group_size
            var wbase = group * group_size
            var gated = List(length=group_size, fill=Float32(0))
            var m2 = Float32(0)
            for j in range(group_size):
                var yv = Float32(y[base + j])
                var gv = Float32(gate[base + j])
                var gv_gated = yv * _silu(gv)
                gated[j] = gv_gated
                m2 += gv_gated * gv_gated
            var nf = rsqrt(m2 / Float32(group_size) + eps)
            for j in range(group_size):
                var idx = base + j
                var t_in = Scalar[dtype](gated[j] * nf)
                var want_f = Float32(weight[wbase + j]) * Float32(t_in)
                var got = out[idx]
                var rel = abs(Float64(got) - Float64(want_f)) / (
                    1.0 + abs(Float64(want_f))
                )
                if rel > worst:
                    worst = rel
                # fp32 has no rounding step to hide a difference in the
                # vector reduction. The 16-bit results are the dtype rounding
                # of that same chain, so a value that lands on a tie can move
                # one ulp.
                var limit = 1e-4 if dtype == DType.float32 else 2e-2
                if rel > limit:
                    if errors < 8:
                        print(
                            "  mismatch row=",
                            row,
                            "group=",
                            group,
                            "j=",
                            j,
                            "got=",
                            got,
                            "want=",
                            want_f,
                            "rel=",
                            rel,
                        )
                    errors += 1

    print(
        "  ",
        name,
        "PASS" if errors == 0 else "FAIL",
        "errors=",
        errors,
        "worst_rel=",
        worst,
    )
    return errors == 0


def main() raises:
    print("== test_gated_group_rmsnorm ==")
    var ok = True
    with DeviceContext.qaic() as ctx:
        ok &= _run_case[DType.float32, DType.float32](
            ctx, "f32 head 128", 3, 4, 128
        )
        ok &= _run_case[DType.float16, DType.float16](
            ctx, "f16 head 128", 3, 4, 128
        )
        ok &= _run_case[DType.bfloat16, DType.bfloat16](
            ctx, "bf16 head 128", 3, 4, 128
        )
        ok &= _run_case[DType.float16, DType.float32](
            ctx, "f16/f32 gate head 128", 3, 4, 128
        )
        ok &= _run_case[DType.float32, DType.float32](
            ctx, "f32 tail 100", 2, 3, 100
        )
        ok &= _run_case[DType.float16, DType.float16](
            ctx, "f16 tail 100", 2, 3, 100
        )
        ok &= _run_case[DType.bfloat16, DType.bfloat16](
            ctx, "bf16 tail 100", 2, 3, 100
        )
    if not ok:
        print("FAIL")
        exit(1)
    print("PASS")
