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

from std.random import random_float64
from std.sys import align_of, get_defined_dtype

from max.benchmark import bencher_iter_custom
from std.benchmark import Bench, BenchConfig, Bencher, BenchId
from max.gpu.host import DeviceContext
from internal_utils import get_defined_shape, int_list_to_tuple
from layout import Coord, TileTensor, row_major
from nn.normalization import rms_norm_gpu


def bench_rms_norm_gpu[
    dtype: DType, shape: Coord
](ctx: DeviceContext[], mut b: Bench, fn_name: String) raises:
    comptime rank = shape.rank
    comptime cols = Int(shape[rank - 1])
    comptime rows = Int(shape.product()) // cols

    var data_h = List(length=rows * cols, fill=Scalar[dtype](0))
    var gamma_h = List(length=cols, fill=Scalar[dtype](0))

    for i in range(rows * cols):
        var val = Scalar[dtype](random_float64(0, 100).cast[dtype]())
        data_h[i] = val

    for i in range(cols):
        gamma_h[i] = (Float64(i + cols) / Float64(cols)).cast[dtype]()

    var data_d = ctx.enqueue_create_buffer[dtype](rows * cols)
    var gamma_d = ctx.enqueue_create_buffer[dtype](cols)

    var data_buf = TileTensor(data_d, row_major(shape))
    var gamma = TileTensor(gamma_d, row_major(Coord(cols)))
    comptime epsilon = Float32(0.001)
    comptime weight_offset = Float32(0.0)

    ctx.enqueue_copy(data_d, data_h)
    ctx.enqueue_copy(gamma_d, gamma_h)

    # FIXME: RMS normalization reads and writes this buffer in phases that
    # origin tracking cannot express, so hide the input closure's alias.
    var data_buf_untracked = data_buf.unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    # `rms_norm_gpu` migrated to a `Coord` shape boundary (softmax PR #88203).
    @inline(.always)
    def input_fn[
        width: Int
    ](coords: Coord) {var data_buf_untracked} -> SIMD[dtype, width]:
        # Match the MOGG lambda contract (reductions.mojo passes
        # `element_alignment=width` to `_lambda_load`): vector loads are
        # aligned to the full SIMD width.
        return data_buf_untracked.load[
            width=width, alignment=align_of[SIMD[dtype, width]]()
        ](coords)

    @inline(.always)
    def identity_output_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {var data_buf} -> None:
        data_buf.store[alignment=alignment](coords, val)

    @inline(.always)
    def kernel_launch(ctx: DeviceContext[]) raises {imm}:
        rms_norm_gpu[
            rank,
            epsilon=epsilon,
            weight_offset=weight_offset,
            multiply_before_cast=True,
        ](input_fn, identity_output_fn, shape, gamma, ctx)

    @inline(.always)
    def bench_fn(mut b: Bencher) raises {imm}:
        bencher_iter_custom(b, kernel_launch, ctx)

    b.bench_function(
        bench_fn,
        BenchId("rms_norm", input_id=String(fn_name, "/", dtype, "/", shape)),
    )

    ctx.synchronize()

    _ = data_d
    _ = gamma_d
    _ = data_h^
    _ = gamma_h^


def main() raises:
    comptime dtype = get_defined_dtype["dtype", .bfloat16]()
    comptime shape = int_list_to_tuple[
        get_defined_shape["shape", "256x256"]()
    ]()

    var m = Bench(BenchConfig(num_repetitions=1))
    with DeviceContext() as ctx:
        bench_rms_norm_gpu[dtype, shape](ctx, m, "rms_norm_gpu")

    m.dump_report()
