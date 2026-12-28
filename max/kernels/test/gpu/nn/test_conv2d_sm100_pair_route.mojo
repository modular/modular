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
"""The 2-SM route of the SM100 bf16 conv2d dispatch.

`dispatch_sm100_conv2d` sends a 3x3 bf16 convolution with a multiple of 256
output channels and at least one wave of 256 x 256 pair tiles to the 2-SM
config. Both configs reduce the same K order into an fp32 accumulator, so the
production `conv_gpu` output must equal the 1-SM kernel's bit for bit, with
and without the fused residual. The shapes reach the 2-SM route with a ragged
last M tile, and one shape stays below the wave bound as a control.
"""

from std.random import rand
from std.testing import assert_equal

from layout import Coord, Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.conv.conv import conv_gpu
from nn.conv.gpu.nvidia.sm100.conv2d import (
    conv2d_fprop,
    conv2d_fprop_with_residual,
)
from nn.conv.gpu.nvidia.sm100.dispatch import use_sm100_conv2d_pair_config
from nn.conv.gpu.nvidia.sm100.conv_config import (
    Conv2dConfig,
    Conv2dProblemShape,
)


def check_route[
    H: Int, W: Int, C_in: Int, C_out: Int, residual: Bool, pair: Bool
](ctx: DeviceContext) raises:
    comptime dtype = DType.bfloat16
    comptime in_size = H * W * C_in
    comptime filter_size = C_out * C_in * 9
    comptime out_size = H * W * C_out

    print(t"  {H}x{W} {C_in}->{C_out} residual={residual} pair={pair}")
    var problem = Conv2dProblemShape(
        batch=1,
        in_height=H,
        in_width=W,
        in_channels=C_in,
        out_channels=C_out,
        filter_h=3,
        filter_w=3,
        pad_h=1,
        pad_w=1,
    )
    assert_equal(use_sm100_conv2d_pair_config[dtype](problem, ctx), pair)

    var in_h = ctx.enqueue_create_host_buffer[dtype](in_size)
    var fcrs_h = ctx.enqueue_create_host_buffer[dtype](filter_size)
    var krsc_h = ctx.enqueue_create_host_buffer[dtype](filter_size)
    var src_h = ctx.enqueue_create_host_buffer[dtype](out_size)
    var got_h = ctx.enqueue_create_host_buffer[dtype](out_size)
    var want_h = ctx.enqueue_create_host_buffer[dtype](out_size)
    rand(in_h.as_span())
    rand(fcrs_h.as_span())
    rand(src_h.as_span())
    for f in range(C_out):
        for c in range(C_in):
            for rs in range(9):
                krsc_h[(f * 9 + rs) * C_in + c] = fcrs_h[
                    (f * C_in + c) * 9 + rs
                ]

    var in_d = ctx.enqueue_create_buffer[dtype](in_size)
    var fcrs_d = ctx.enqueue_create_buffer[dtype](filter_size)
    var krsc_d = ctx.enqueue_create_buffer[dtype](filter_size)
    var src_d = ctx.enqueue_create_buffer[dtype](out_size)
    var got_d = ctx.enqueue_create_buffer[dtype](out_size)
    var want_d = ctx.enqueue_create_buffer[dtype](out_size)
    ctx.enqueue_copy(in_d, in_h)
    ctx.enqueue_copy(fcrs_d, fcrs_h)
    ctx.enqueue_copy(krsc_d, krsc_h)
    ctx.enqueue_copy(src_d, src_h)

    comptime act_layout = row_major((Idx[1], Idx[H], Idx[W], Idx[C_in]))
    comptime out_layout = row_major((Idx[1], Idx[H], Idx[W], Idx[C_out]))
    var act = TileTensor(in_d, act_layout)
    var fcrs = TileTensor(
        fcrs_d, row_major((Idx[C_out], Idx[C_in], Idx[3], Idx[3]))
    )
    var krsc = TileTensor(
        krsc_d, row_major((Idx[C_out], Idx[3], Idx[3], Idx[C_in]))
    )
    var src = TileTensor(src_d, out_layout)
    var got = TileTensor(got_d, out_layout)
    var want = TileTensor(want_d, out_layout)

    comptime if residual:
        conv_gpu[dtype, dtype, dtype, filter_is_fcrs=True, has_residual=True](
            act,
            fcrs,
            got,
            Coord(1, 1),
            Coord(1, 1),
            Coord(1, 1, 1, 1),
            1,
            ctx,
            src_d.unsafe_ptr().as_unsafe_any_origin(),
            Float32(1.0),
        )
    else:
        conv_gpu[dtype, dtype, dtype, filter_is_fcrs=True](
            act,
            fcrs,
            got,
            Coord(1, 1),
            Coord(1, 1),
            Coord(1, 1, 1, 1),
            1,
            ctx,
        )

    comptime config_1sm = Conv2dConfig[dtype, dtype, dtype].default_bf16_1sm()
    comptime if residual:
        conv2d_fprop_with_residual[config=config_1sm, has_residual=True](
            want, act, krsc, src, Float32(1.0), problem, ctx
        )
    else:
        conv2d_fprop[config=config_1sm](want, act, krsc, problem, ctx)

    ctx.enqueue_copy(got_h, got_d)
    ctx.enqueue_copy(want_h, want_d)
    ctx.synchronize()

    var mismatches = 0
    for i in range(out_size):
        if got_h[i] != want_h[i]:
            mismatches += 1
    assert_equal(mismatches, 0, "2-SM route differs from the 1-SM kernel")

    _ = in_d^
    _ = fcrs_d^
    _ = krsc_d^
    _ = src_d^
    _ = got_d^
    _ = want_d^


def main() raises:
    with DeviceContext() as ctx:
        # 2-SM route: 81 to 145 pair tiles, ragged last M tile.
        check_route[144, 144, 256, 256, False, True](ctx)
        check_route[144, 144, 256, 256, True, True](ctx)
        check_route[129, 131, 256, 512, False, True](ctx)
        check_route[129, 131, 512, 512, True, True](ctx)
        # Below one wave of pair tiles: stays on the 1-SM config.
        check_route[64, 64, 512, 512, True, False](ctx)
