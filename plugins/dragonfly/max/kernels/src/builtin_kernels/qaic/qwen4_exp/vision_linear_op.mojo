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
"""The vision tower's MXFP8 linear with a fused epilogue,
`qwen4_exp.vision_linear_mx8`: `out = [res +] act(x @ dequant(W).T + bias)`."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.math import ceildiv

from max.gpu.host import DeviceContext

from .._device import DRAGONFLY
from ..matmul.adapter import matmul
from ..mxfp8 import (
    MXFP8_BLOCK_SIZE,
    MXFP8_NUM_BYTES_PER_CHUNK,
    MXFP8_NUM_ELEMENTS_PER_CHUNK,
)
from ..softmax.exp import exp_approx_fp32_accurate, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES

comptime ACT_NONE: Int = 0
comptime ACT_GELU_TANH: Int = 1
comptime ACT_GELU_ERF: Int = 2


@inline(.always)
def gelu_tanh_f32[w: SIMDLength](z: SIMD[.float32, w]) -> SIMD[.float32, w]:
    """`0.5 z (1 + tanh(u))` as `z * sigmoid(2u)`, `u = sqrt(2/pi)(z +
    0.044715 z^3)`: vector exp and reciprocal, no per-lane library calls."""
    comptime F = SIMD[.float32, w]
    var t = F(1.5957691216057308) * (z + F(0.044715) * (z * z * z))
    var e = exp_approx_fp32_accurate(-abs(t))
    var r = rcp_approx_fp32(F(1.0) + e)
    return z * t.ge(0).select(r, e * r)


@inline(.always)
def gelu_erf_f32[w: SIMDLength](z: SIMD[.float32, w]) -> SIMD[.float32, w]:
    """`0.5 z (1 + erf(z / sqrt(2)))`, erf by Abramowitz-Stegun 7.1.26
    (absolute error 1.5e-7) on the same vector exp and reciprocal."""
    comptime F = SIMD[.float32, w]
    var x = z * F(0.7071067811865476)
    var a = abs(x)
    var t = rcp_approx_fp32(F(1.0) + F(0.3275911) * a)
    var p = F(1.061405429) * t - F(1.453152027)
    p = p * t + F(1.421413741)
    p = p * t - F(0.284496736)
    p = p * t + F(0.254829592)
    p = p * t
    var erf_a = F(1.0) - p * exp_approx_fp32_accurate(-(a * a))
    return F(0.5) * z * (F(1.0) + x.ge(0).select(erf_a, -erf_a))


@extensibility.register("qwen4_exp.vision_linear_mx8", DRAGONFLY)
struct Qwen4ExpVisionLinearMx8:
    """Operands: `a` (M, K) fp16, `b` the (ceildiv(N, 32) * ceildiv(K, 128)
    * 4224,) MXFP8 grid as a uint8 matrix, `bias` (N,) fp16, `res` (M, N)
    fp16 when `residual = 1`; output `c` (M, N) fp16."""

    @staticmethod
    def execute[
        act: Int,
        residual: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        res: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.vision_linear_mx8"
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert conforms_to(type_of(res), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(b).rank == 2
        comptime assert type_of(b).dtype == DType.uint8
        comptime assert type_of(bias).rank == 1
        comptime assert type_of(bias).dtype == DType.float16
        comptime assert type_of(res).rank == 2
        comptime assert type_of(res).dtype == DType.float16
        comptime assert act >= ACT_NONE and act <= ACT_GELU_ERF, "bad act"
        comptime assert residual == 0 or residual == 1, "bad residual"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )

        var m = Int(a.shape()[0].value())
        var k = Int(a.shape()[1].value())
        var n = Int(c.shape()[1].value())
        if Int(bias.shape()[0].value()) != n:
            raise Error(name, ": bias must be [N]")
        comptime if residual == 1:
            if (
                Int(res.shape()[0].value()) != m
                or Int(res.shape()[1].value()) != n
            ):
                raise Error(name, ": res must be shaped like the output")
        var expected_bytes = (
            ceildiv(n, MXFP8_BLOCK_SIZE)
            * ceildiv(k, MXFP8_NUM_ELEMENTS_PER_CHUNK // MXFP8_BLOCK_SIZE)
            * MXFP8_NUM_BYTES_PER_CHUNK
        )
        var b_bytes = Int(b.shape()[0].value()) * Int(b.shape()[1].value())
        if b_bytes != expected_bytes:
            raise Error(
                name,
                (
                    ": b byte size must be ceildiv(N, 32) * ceildiv(K, 128) *"
                    " 4224, got "
                ),
                b_bytes,
                " expected ",
                expected_bytes,
            )

        var bias_ptr = (
            bias.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var res_ptr = (
            res.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )

        @__allow_legacy_any_origin_fields
        def epilogue[
            w: SIMDLength, ot: DType
        ](row: Int, col: Int, val: SIMD[ot, w]) {
            var bias_ptr, var res_ptr, var n
        } -> SIMD[ot, w]:
            var v = rebind[SIMD[.float16, w]](val) + bias_ptr.unsafe_load[
                width=w
            ](col)
            comptime if act == ACT_GELU_TANH:
                v = gelu_tanh_f32(v.cast[.float32]()).cast[.float16]()
            elif act == ACT_GELU_ERF:
                v = gelu_erf_f32(v.cast[.float32]()).cast[.float16]()
            comptime if residual == 1:
                v = v + res_ptr.unsafe_load[width=w](row * n + col)
            return rebind[SIMD[ot, w]](v)

        matmul[
            num_cores=DRAGONFLY_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp8=True,
            # The few-row MXFP8 GEMV with this epilogue faults (merger at <= 8
            # tokens per SoC, images <= 256x256 at SP=8); the tiled path pads to 32 rows.
            few_row_gemv=False,
        ](
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            b.to_tile_tensor[DType.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.float16]](),
            Int32(m),
            Int32(k),
            Int32(n),
            epilogue,
            ctx,
        )
