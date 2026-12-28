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
# SM100 (B200) bf16 outlier rows for GLM-5.3-Flash's DP8 decoder: the KDA
# q/k/v/f_a/g_a/b projection (N 24896, K 4096), MLA q_b + indexer wq_b
# (N 20480, K 1536), the vocabulary-sharded LM head (N 19360, K 4096) and the
# KDA gate up-projections (N 8192, K 128, with the float32 cast or the cast
# and sigmoid the graph fuses into them). A row only changes the tile, and
# every tile adds the K blocks in the same order, so the dispatch must give
# the same bits as the default SM100 config on both sides of each band edge.
# The test also checks that each row covers exactly its band.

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
    default_matmul_config_bf16_fp8,
)
from max.gpu import block_dim, global_idx, grid_dim
from max.gpu.host import DeviceContext
from std.testing import assert_equal
from std.utils.coord import Coord


def _row_start[N: Int, K: Int](m: Int) -> Int:
    """The M start of the first row for (N, K) whose `[M, M_end)` holds `m`,
    or -1: `_sm100_outlier_configs` takes the first match."""
    comptime rows = Table(
        _get_tuning_list_sm100_bf16(), "bf16_heuristic_outliers"
    ).find(rule=lambda x: x.K == K and x.N == N)
    comptime for config in rows:
        if m >= config.M and m < config.M_end:
            return config.M
    return -1


def assert_rows[N: Int, K: Int](edges: List[Int]) raises:
    """Each `[edges[i], edges[i + 1])` takes the row starting at `edges[i]`;
    the M on either side of the run takes no row."""
    for i in range(len(edges) - 1):
        for m in [edges[i], edges[i + 1] - 1]:
            assert_equal(
                _row_start[N, K](m),
                edges[i],
                String(N, "x", K, " M=", m, ": row"),
            )
    for m in [edges[0] - 1, edges[len(edges) - 1]]:
        assert_equal(
            _row_start[N, K](m), -1, String(N, "x", K, " M=", m, ": no row")
        )


def _fill_kernel(
    ptr: MutPointer[BFloat16, MutUnsafeUntrackedOrigin],
    n: Int64,
    stream: UInt32,
):
    var i = global_idx.x
    while i < Int(n):
        var x = UInt32(i & 0xFFFFFFFF) * 0x9E3779B9 + stream * 0x85EBCA6B
        x ^= x >> 16
        x *= 0x7FEB352D
        x ^= x >> 15
        ptr.unsafe_offset(i)[] = (
            Float32(Int32(x >> 8) - Int32(1 << 23)) / Float32(1 << 23)
        ).cast[DType.bfloat16]()
        i += grid_dim.x * block_dim.x


def _check[N: Int, K: Int](ctx: DeviceContext, m: Int) raises:
    """The dispatch against the default SM100 config at `m` rows."""
    var a_buf = ctx.enqueue_create_buffer[DType.bfloat16](m * K)
    var w_buf = ctx.enqueue_create_buffer[DType.bfloat16](N * K)
    var c_ref = ctx.enqueue_create_buffer[DType.bfloat16](m * N)
    var c_got = ctx.enqueue_create_buffer[DType.bfloat16](m * N)
    ctx.enqueue_function[_fill_kernel](
        a_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int64(m * K),
        UInt32(1),
        grid_dim=512,
        block_dim=256,
    )
    ctx.enqueue_function[_fill_kernel](
        w_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int64(N * K),
        UInt32(2),
        grid_dim=512,
        block_dim=256,
    )
    c_ref.enqueue_fill(BFloat16(-1.0))
    c_got.enqueue_fill(BFloat16(-2.0))
    var a = TileTensor(a_buf, row_major(m, Idx[K])).as_imm()
    var b = TileTensor(w_buf, row_major(Idx[N], Idx[K])).as_imm()
    blackwell_matmul_tma_umma_warp_specialized[
        transpose_b=True,
        config=default_matmul_config_bf16_fp8[
            DType.bfloat16, DType.bfloat16, DType.bfloat16, True
        ](),
    ](TileTensor(c_ref, row_major(m, Idx[N])), a, b, ctx)
    _matmul_gpu[use_tensor_core=True, transpose_b=True](
        TileTensor(c_got, row_major(m, Idx[N])), a, b, ctx
    )
    var differ = 0
    with c_ref.map_to_host() as hr, c_got.map_to_host() as hg:
        for i in range(m * N):
            if bitcast[DType.uint16](hr[i]) != bitcast[DType.uint16](hg[i]):
                differ += 1
    print(N, "x", K, " M=", m, " row=", _row_start[N, K](m) != -1, sep="")
    assert_equal(differ, 0, String(N, "x", K, " M=", m, ": dispatch differs"))
    _ = a_buf^
    _ = w_buf^
    _ = c_ref^
    _ = c_got^


def _check_gate[sigmoid: Bool](ctx: DeviceContext, m: Int) raises:
    """The KDA gate up-projection (N 8192, K 128) with the epilogue the graph
    fuses into it, dispatch against the default SM100 config."""
    comptime N = 8192
    comptime K = 128
    var a_buf = ctx.enqueue_create_buffer[DType.bfloat16](m * K)
    var w_buf = ctx.enqueue_create_buffer[DType.bfloat16](N * K)
    var c_buf = ctx.enqueue_create_buffer[DType.bfloat16](m * N)
    var o_ref = ctx.enqueue_create_buffer[DType.float32](m * N)
    var o_got = ctx.enqueue_create_buffer[DType.float32](m * N)
    ctx.enqueue_function[_fill_kernel](
        a_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int64(m * K),
        UInt32(3),
        grid_dim=512,
        block_dim=256,
    )
    ctx.enqueue_function[_fill_kernel](
        w_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int64(N * K),
        UInt32(4),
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

    blackwell_matmul_tma_umma_warp_specialized[
        transpose_b=True,
        config=default_matmul_config_bf16_fp8[
            DType.bfloat16, DType.bfloat16, DType.bfloat16, True
        ](),
    ](c, a, b, epi_ref, ctx)
    _matmul_gpu[use_tensor_core=True, transpose_b=True](c, a, b, epi_got, ctx)
    var differ = 0
    with o_ref.map_to_host() as hr, o_got.map_to_host() as hg:
        for i in range(m * N):
            if bitcast[DType.uint32](hr[i]) != bitcast[DType.uint32](hg[i]):
                differ += 1
    print(
        "8192x128 M=",
        m,
        " sigmoid=",
        sigmoid,
        " row=",
        _row_start[N, K](m) != -1,
        sep="",
    )
    assert_equal(differ, 0, String("gate M=", m, ": dispatch differs"))
    _ = a_buf^
    _ = w_buf^
    _ = c_buf^
    _ = o_ref^
    _ = o_got^


def main() raises:
    assert_rows[24896, 4096]([49, 81, 97, 113, 129, 145])
    assert_rows[20480, 1536]([48, 129])
    assert_rows[19360, 4096]([32, 72])
    assert_rows[8192, 128]([79, 89])
    with DeviceContext() as ctx:
        # Each band's edges or first M, a ragged M, and the heuristic's M on
        # either side of each run.
        for m in [48, 49, 67, 80, 81, 97, 113, 129, 144, 145]:
            _check[24896, 4096](ctx, m)
        for m in [47, 48, 85, 128, 129]:
            _check[20480, 1536](ctx, m)
        for m in [31, 32, 67, 71, 72]:
            _check[19360, 4096](ctx, m)
        for m in [78, 79, 83, 88, 89]:
            _check_gate[True](ctx, m)
            _check_gate[False](ctx, m)
