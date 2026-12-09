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
# SM100 (B200) bf16 outlier row for GLM-5.3-Flash's KDA gate up-projections at
# prefill rows (TP4: N 2048, K 128). The row trades the heuristic's two-CTA
# swap-AB tile for a one-CTA tile with a two-stage ring. K is eight 16-wide
# MMA steps that every tile adds in the same order, so the two tiles must give
# the same bits; this test checks that under both epilogues the graph fuses
# into these matmuls (the gate's float32 cast, and the cast and sigmoid), and
# that the row covers exactly its band.

from std.math import exp
from std.memory import bitcast

from internal_utils import Table
from layout import Idx, TileTensor, row_major
from linalg.matmul.gpu import _matmul_gpu
from linalg.matmul.gpu.sm100_structured.default.matmul import (
    blackwell_matmul_tma_umma_warp_specialized,
)
from linalg.matmul.gpu.sm100_structured.default.tuning_configs import (
    TuningConfigSM100,
    _get_tuning_list_sm100_bf16,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.config import (
    MatmulConfig,
)
from linalg.matmul.gpu.tile_scheduler import RasterOrder
from max.gpu import block_dim, global_idx, grid_dim
from max.gpu.host import DeviceContext
from std.testing import assert_equal
from std.utils.coord import Coord

comptime N = 2048
comptime K = 128
comptime ROW_M = 3072
comptime ROW_M_END = 131072


def _rows() -> List[TuningConfigSM100]:
    return Table(_get_tuning_list_sm100_bf16(), "bf16_heuristic_outliers").find(
        rule=lambda (x: TuningConfigSM100) -> Bool: x.K == K and x.N == N
    )


def _row_start(m: Int) -> Int:
    """The M start of the first row whose `[M, M_end)` holds `m`, or -1."""
    comptime for config in _rows():
        if m >= config.M and m < config.M_end:
            return config.M
    return -1


def _fill_kernel(
    ptr: MutPointer[BFloat16, MutUntrackedOrigin], n: Int64, stream: UInt32
):
    var i = global_idx.x
    while i < Int(n):
        var x = UInt32(i & 0xFFFFFFFF) * 0x9E3779B9 + stream * 0x85EBCA6B
        x ^= x >> 16
        x *= 0x7FEB352D
        x ^= x >> 15
        ptr[unsafe_offset=i] = (
            Float32(Int32(x >> 8) - Int32(1 << 23)) / Float32(1 << 23)
        ).cast[DType.bfloat16]()
        i += grid_dim.x * block_dim.x


def _check[sigmoid: Bool](ctx: DeviceContext, m: Int) raises:
    """Dispatch against the heuristic's two-CTA swap-AB tile at `m` rows."""
    var a_buf = ctx.enqueue_create_buffer[DType.bfloat16](m * K)
    var w_buf = ctx.enqueue_create_buffer[DType.bfloat16](N * K)
    var c_buf = ctx.enqueue_create_buffer[DType.bfloat16](m * N)
    var o_ref = ctx.enqueue_create_buffer[DType.float32](m * N)
    var o_got = ctx.enqueue_create_buffer[DType.float32](m * N)
    ctx.enqueue_function[_fill_kernel](
        a_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        Int64(m * K),
        UInt32(1),
        grid_dim=512,
        block_dim=256,
    )
    ctx.enqueue_function[_fill_kernel](
        w_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        Int64(N * K),
        UInt32(2),
        grid_dim=512,
        block_dim=256,
    )
    o_ref.enqueue_fill(Float32(-1.0))
    o_got.enqueue_fill(Float32(-2.0))
    var a = TileTensor(a_buf, row_major(m, Idx[K])).as_imm()
    var b = TileTensor(w_buf, row_major(Idx[N], Idx[K])).as_imm()
    var c = TileTensor(c_buf, row_major(m, Idx[N]))
    var ref_t = TileTensor(o_ref, row_major(m, Idx[N]))
    var got_t = TileTensor(o_got, row_major(m, Idx[N]))

    @inline(.always)
    def epi_ref[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) {var ref_t}:
        comptime assert idx.rank == 2, "rank-2 epilogue"
        var x = val.cast[DType.float32]()
        comptime if sigmoid:
            ref_t.store[width=width](idx, 1.0 / (1.0 + exp(-x)))
        else:
            ref_t.store[width=width](idx, x)

    @inline(.always)
    def epi_got[
        dtype: DType, width: SIMDLength, *, alignment: Int
    ](idx: Coord, val: SIMD[dtype, width]) {var got_t}:
        comptime assert idx.rank == 2, "rank-2 epilogue"
        var x = val.cast[DType.float32]()
        comptime if sigmoid:
            got_t.store[width=width](idx, 1.0 / (1.0 + exp(-x)))
        else:
            got_t.store[width=width](idx, x)

    comptime heuristic = MatmulConfig[
        DType.bfloat16, DType.bfloat16, DType.bfloat16, True
    ](
        mma_shape=(256, 112, 16),
        cta_group=2,
        cluster_shape=(2, 1, 1),
        block_swizzle_size=8,
        raster_order=RasterOrder(Int32(0)),
        AB_swapped=True,
        k_group_size=1,
        num_accum_pipeline_stages=2,
        num_clc_pipeline_stages=2,
        num_pipeline_stages=Optional[Int](7),
    )
    blackwell_matmul_tma_umma_warp_specialized[
        transpose_b=True, config=heuristic
    ](c, a, b, epi_ref, ctx)
    _matmul_gpu[use_tensor_core=True, transpose_b=True](c, a, b, epi_got, ctx)
    var differ = 0
    with o_ref.map_to_host() as hr, o_got.map_to_host() as hg:
        for i in range(m * N):
            if bitcast[DType.uint32](hr[i]) != bitcast[DType.uint32](hg[i]):
                differ += 1
    print(
        "  M=",
        m,
        " sigmoid=",
        sigmoid,
        " row=",
        _row_start(m) == ROW_M,
        ": ",
        differ,
        " differing outputs",
        sep="",
    )
    assert_equal(differ, 0, String("M=", m, ": dispatch differs from the tile"))
    _ = a_buf^
    _ = w_buf^
    _ = c_buf^
    _ = o_ref^
    _ = o_got^


def main() raises:
    # The band: one row, covering [ROW_M, ROW_M_END) and no M on either side
    # of it. Decode M may have rows of its own, so it isn't checked here.
    for m in [ROW_M, ROW_M + 1, ROW_M_END - 1]:
        assert_equal(_row_start(m), ROW_M, String("M=", m, " takes the row"))
    for m in [ROW_M - 1, ROW_M_END]:
        assert_equal(_row_start(m), -1, String("M=", m, " takes no row"))
    with DeviceContext() as ctx:
        # The heuristic side of the edge, the edge, a ragged last M tile, and
        # an 8K prefill chunk.
        for m in [ROW_M - 1, ROW_M, 4099, 8192]:
            _check[True](ctx, m)
            _check[False](ctx, m)
