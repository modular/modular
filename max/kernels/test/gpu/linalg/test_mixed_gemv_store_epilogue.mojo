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
"""`mixed_gemv_store_epilogue` writes the plain mixed GEMV's bits at every band.

The launcher picks `tile_m` and `tile_n` from the row count and the weight's
width. A store-through epilogue must reproduce the plain one-row-per-block
`gemv_split_k` launch bit for bit on both sides of each band edge: rows 8 and
9 and rows 64 and 65 for a narrow (32-row) weight, which takes one row per
block up to 64 rows, and the same rows for a 48-row weight, which does not.
"""

from std.math import ceildiv
from std.memory import bitcast
from std.testing import assert_equal
from layout import Coord, Idx, TileTensor, row_major
from linalg.gemv import gemv_split_k, mixed_gemv_store_epilogue
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_attributes

comptime K = 6144


def _inputs[
    n: Int
](ctx: DeviceContext, m: Int) raises -> Tuple[
    DeviceBuffer[.bfloat16], DeviceBuffer[.float32]
]:
    var a_host = ctx.enqueue_create_host_buffer[.bfloat16](m * K)
    var b_host = ctx.enqueue_create_host_buffer[.float32](n * K)
    for i in range(m * K):
        a_host[i] = (Float32((i * 37 + 11) % 101 - 50) / 29).cast[.bfloat16]()
    for i in range(n * K):
        b_host[i] = Float32((i * 53 + 7) % 89 - 44) / 113
    var a_dev = ctx.enqueue_create_buffer[.bfloat16](m * K)
    var b_dev = ctx.enqueue_create_buffer[.float32](n * K)
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    return (a_dev, b_dev)


def _bits(
    ctx: DeviceContext, c_dev: DeviceBuffer[.float32], count: Int
) raises -> List[UInt32]:
    var c_host = ctx.enqueue_create_host_buffer[.float32](count)
    ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()
    var out = List[UInt32]()
    for i in range(count):
        out.append(bitcast[DType.uint32](c_host[i]))
    return out^


def _reference[n: Int](ctx: DeviceContext, m: Int) raises -> List[UInt32]:
    """The plain launch, one row and one weight row per block."""
    var a_dev, b_dev = _inputs[n](ctx, m)
    var c_dev = ctx.enqueue_create_buffer[.float32](m * n)
    c_dev.enqueue_fill(Float32(-1))
    var a = TileTensor[mut=False](a_dev, row_major(m, Idx[K]))
    var b = TileTensor[mut=False](b_dev, row_major(Idx[n], Idx[K]))
    var c = TileTensor(c_dev, row_major(m, Idx[n]))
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
        tile_m=1,
        tile_n=1,
        num_threads=256,
        unroll_factor=1,
        weight_non_temporal=False,
        check_bounds_m=False,
        check_bounds_n=False,
        pdl_level=PDLLevel.OVERLAP_AT_BEGINNING,
    ]
    ctx.enqueue_function[kernel](
        c,
        a,
        b,
        Int32(m),
        Int32(n),
        Int32(K),
        grid_dim=(m, n),
        block_dim=256,
        attributes=pdl_launch_attributes(PDLLevel.OVERLAP_AT_BEGINNING),
    )
    var out = _bits(ctx, c_dev, m * n)
    _ = a_dev^
    _ = b_dev^
    return out^


def _launcher[n: Int](ctx: DeviceContext, m: Int) raises -> List[UInt32]:
    """The launcher's band for `m`, storing through an epilogue."""
    var a_dev, b_dev = _inputs[n](ctx, m)
    var c_dev = ctx.enqueue_create_buffer[.float32](m * n)
    c_dev.enqueue_fill(Float32(-1))
    var a = TileTensor[mut=False](a_dev, row_major(m, Idx[K]))
    var b = TileTensor[mut=False](b_dev, row_major(Idx[n], Idx[K]))
    var c = TileTensor(c_dev, row_major(m, Idx[n]))
    # The epilogue writes the buffer `c` describes. An untracked view keeps the
    # by-value capture from counting as a second mutable borrow of `c_dev`.
    var out_t = TileTensor(c_dev, row_major(m, Idx[n])).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    @inline(.always)
    def store[
        val_dtype: DType, width: SIMDLength, *, alignment: Int
    ](coords: Coord, val: SIMD[val_dtype, width]) {var out_t}:
        comptime assert coords.rank == 2, "the epilogue contract is rank 2"
        out_t.store(coords, rebind[SIMD[.float32, width]](val))

    mixed_gemv_store_epilogue[n](c, a, b, m, n, K, store, ctx)
    var out = _bits(ctx, c_dev, m * n)
    _ = a_dev^
    _ = b_dev^
    return out^


def _case[n: Int](ctx: DeviceContext, m: Int) raises:
    var want = _reference[n](ctx, m)
    var got = _launcher[n](ctx, m)
    assert_equal(len(got), len(want))
    var bad = 0
    for i in range(len(want)):
        if got[i] != want[i]:
            bad += 1
    print("N", n, "m", m, "differ", bad)
    assert_equal(bad, 0)


def _cases[n: Int](ctx: DeviceContext) raises:
    for m in [1, 8, 9, 24, 25, 32, 33, 64, 65]:
        _case[n](ctx, m)


def main() raises:
    with DeviceContext() as ctx:
        _cases[32](ctx)
        _cases[48](ctx)
    print("PASS the store-epilogue mixed GEMV equals the plain launch")
