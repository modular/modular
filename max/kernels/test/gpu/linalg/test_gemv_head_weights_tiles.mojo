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
"""The mixed GEMV's `tile_m` and `tile_n` do not change its bits.

Each output's K reduction depends on the thread count, the SIMD width and the
K-to-lane map, not on how many rows or weight rows a block holds, so every
tile choice must write the same bytes as every other. Checked at the indexer
head-weights shape (`N=32, K=6144`, bf16 activation, fp32 weight) for the
decode row counts the store-epilogue launch serves. `-D STEPS=n` repeats each
launch for a profiler to time.
"""

from std.math import ceildiv
from std.memory import bitcast
from std.sys.defines import get_defined_int
from std.testing import assert_equal
from layout import Idx, TileTensor, row_major
from linalg.gemv import gemv_split_k
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_attributes

comptime N = get_defined_int["N", 32]()
comptime K = 6144
comptime STEPS = get_defined_int["STEPS", 1]()


def _run[
    tile_m: Int, tile_n: Int, unroll: Int
](ctx: DeviceContext, m: Int) raises -> List[UInt32]:
    var a_host = ctx.enqueue_create_host_buffer[.bfloat16](m * K)
    var b_host = ctx.enqueue_create_host_buffer[.float32](N * K)
    for i in range(m * K):
        a_host[i] = (Float32((i * 37 + 11) % 101 - 50) / 29).cast[.bfloat16]()
    for i in range(N * K):
        b_host[i] = Float32((i * 53 + 7) % 89 - 44) / 113
    var a_dev = ctx.enqueue_create_buffer[.bfloat16](m * K)
    var b_dev = ctx.enqueue_create_buffer[.float32](N * K)
    var c_dev = ctx.enqueue_create_buffer[.float32](m * N)
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    c_dev.enqueue_fill(Float32(-1))
    var a = TileTensor[mut=False](a_dev, row_major(m, Idx[K]))
    var b = TileTensor[mut=False](b_dev, row_major(Idx[N], Idx[K]))
    var c = TileTensor(c_dev, row_major(m, Idx[N]))
    comptime kernel = gemv_split_k[
        DType.float32,
        DType.bfloat16,
        DType.float32,
        type_of(c).LayoutType,
        type_of(a).LayoutType,
        type_of(b).LayoutType,
        type_of(c).Engine,
        type_of(a).Engine,
        type_of(b).Engine,
        simd_width=4,
        tile_m=tile_m,
        tile_n=tile_n,
        num_threads=256,
        unroll_factor=unroll,
        weight_non_temporal=False,
        check_bounds_m=tile_m > 1,
        check_bounds_n=N % tile_n != 0,
        pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
    ]
    for _ in range(STEPS):
        ctx.enqueue_function[kernel](
            c,
            a,
            b,
            Int32(m),
            Int32(N),
            Int32(K),
            grid_dim=(ceildiv(m, tile_m), ceildiv(N, tile_n)),
            block_dim=256,
            attributes=pdl_launch_attributes(PDLLevel.OVERLAP_AT_BEGINNING),
        )
    var c_host = ctx.enqueue_create_host_buffer[.float32](m * N)
    ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()
    var out = List[UInt32]()
    for i in range(m * N):
        out.append(bitcast[DType.uint32](c_host[i]))
    _ = a_dev^
    _ = b_dev^
    _ = c_dev^
    return out^


def _same(a: List[UInt32], b: List[UInt32]) raises:
    assert_equal(len(a), len(b))
    var bad = 0
    for i in range(len(a)):
        if a[i] != b[i]:
            bad += 1
    assert_equal(bad, 0)


def _case(ctx: DeviceContext, m: Int) raises:
    # (4, 2) and (8, 2) are the wide-weight bands, (1, 4) the narrow one.
    var want = _run[4, 2, 2](ctx, m)
    _same(want, _run[8, 2, 2](ctx, m))
    _same(want, _run[1, 1, 1](ctx, m))
    _same(want, _run[2, 1, 1](ctx, m))
    _same(want, _run[4, 1, 1](ctx, m))
    _same(want, _run[1, 2, 1](ctx, m))
    _same(want, _run[2, 2, 1](ctx, m))
    _same(want, _run[1, 4, 1](ctx, m))
    _same(want, _run[1, 8, 1](ctx, m))
    _same(want, _run[2, 4, 1](ctx, m))


def main() raises:
    with DeviceContext() as ctx:
        _ = _run[4, 2, 2](ctx, 32)
        _case(ctx, 32)
        _case(ctx, 64)
        _case(ctx, 13)
    print("PASS the mixed GEMV's tiles do not change its bits")
