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
# Timing of `rope.tail` (`rope_tail.mojo`) and `matmul.mxfp8.grouped`
# (`matmul/mxfp8_grouped.mojo`) on one SoC at the TP8 shapes: the rope on 8
# heads x 512 and the one-group `wo_a` (1024 x 4096), decode (1 row) and
# prefill (2048 rows). Mean time of `OUTER` launches after `WARMUP`, launch
# included; correctness is `test_rope_tail.mojo` and
# `test_matmul_mxfp8_grouped.mojo`.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_attn_proj.mojo.test

from std.time import perf_counter_ns


from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.matmul.mxfp8_grouped import matmul_mxfp8_grouped
from builtin_kernels.qaic.mxfp8 import get_compressed_tensor_size
from builtin_kernels.qaic.rope_tail import rope_tail
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime HEADS = 8
comptime DIM = 512
comptime K = 4096
comptime R = 1024
comptime WARMUP = 3
comptime OUTER = 20


def _bench(ctx: DeviceContext, rows: Int, cache_len: Int) raises:
    comptime grid_bytes = get_compressed_tensor_size(1, R, K)
    var end = cache_len + rows
    var x_h = List(
        length=rows * HEADS * DIM,
        fill_with=lambda (i: Int) -> Float16: (
            Float16(0.01) * Float16(1 + i % 7)
        ),
    )
    var f_h = List(length=end * 64, fill=Float32(0.5))

    def grid_byte(i: Int) -> UInt8:
        # Scale bytes near 2**-6, codes spread over the E4M3 range.
        return UInt8(120 + i % 5) if i % 4224 < 128 else UInt8(i % 113)

    var g_h = List(length=grid_bytes, fill_with=grid_byte)
    var offsets: List[UInt32] = [0, UInt32(rows)]
    var lengths: List[UInt32] = [UInt32(cache_len)]

    var x_d = ctx.enqueue_create_buffer[.float16](rows * HEADS * DIM)
    var f_d = ctx.enqueue_create_buffer[.float32](end * 64)
    var g_d = ctx.enqueue_create_buffer[.uint8](grid_bytes)
    var c_d = ctx.enqueue_create_buffer[.float16](rows * R)
    var o_d = ctx.enqueue_create_buffer[.uint32](2)
    var l_d = ctx.enqueue_create_buffer[.uint32](1)
    ctx.enqueue_copy(x_d, x_h)
    ctx.enqueue_copy(f_d, f_h)
    ctx.enqueue_copy(g_d, g_h)
    ctx.enqueue_copy(o_d, offsets)
    ctx.enqueue_copy(l_d, lengths)
    ctx.synchronize()
    var x_p = x_d.unsafe_ptr().as_unsafe_any_origin()
    var f_p = f_d.unsafe_ptr().as_unsafe_any_origin()
    var g_p = g_d.unsafe_ptr().as_unsafe_any_origin()
    var c_p = c_d.unsafe_ptr().as_unsafe_any_origin()
    var o_p = o_d.unsafe_ptr().as_unsafe_any_origin()
    var l_p = l_d.unsafe_ptr().as_unsafe_any_origin()

    for _ in range(WARMUP):
        rope_tail[True](ctx, x_p, f_p, o_p, l_p, 1, rows, HEADS, DIM)
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        rope_tail[True](ctx, x_p, f_p, o_p, l_p, 1, rows, HEADS, DIM)
    ctx.synchronize()
    print(
        "rope_tail inverse rows=",
        rows,
        " heads=",
        HEADS,
        " us=",
        Float64(perf_counter_ns() - t0) / OUTER / 1e3,
    )

    for _ in range(WARMUP):
        matmul_mxfp8_grouped[DRAGONFLY_NUM_CORES](
            c_p, x_p, g_p, rows, K, R, 1, ctx
        )
    ctx.synchronize()
    t0 = perf_counter_ns()
    for _ in range(OUTER):
        matmul_mxfp8_grouped[DRAGONFLY_NUM_CORES](
            c_p, x_p, g_p, rows, K, R, 1, ctx
        )
    ctx.synchronize()
    print(
        "wo_a grouped G=1 rows=",
        rows,
        " K=",
        K,
        " R=",
        R,
        " us=",
        Float64(perf_counter_ns() - t0) / OUTER / 1e3,
    )

    # The launches hold raw pointers: keep the buffers alive past them.
    _ = x_d^
    _ = f_d^
    _ = g_d^
    _ = c_d^
    _ = o_d^
    _ = l_d^
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = x_h^
    _ = f_h^
    _ = g_h^
    _ = offsets^
    _ = lengths^


def main() raises:
    with DeviceContext.qaic() as ctx:
        _bench(ctx, 1, 16383)
        _bench(ctx, 2048, 0)
