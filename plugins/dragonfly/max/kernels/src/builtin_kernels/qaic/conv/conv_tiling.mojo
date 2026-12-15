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
"""Tile and VTCM configuration for FP16 implicit-GEMM Conv2D."""

from std.math import ceildiv

from ..matmul.matmul_hmx import get_matmul_params_generic
from ..matmul.matmul_smem_alloc import generic_max_mc
from .conv_problem import Conv2DProblemShape
from .conv_vtcm import conv_vtcm_fits


comptime MAX_FILTER_AREA_PER_K_TILE: Int = 2048


@fieldwise_init
struct Conv2DTileConfig(RegisterPassable):
    """Describes one FP16 Conv2D implicit-GEMM tile configuration."""

    var M_pad: Int
    var K_pad: Int
    var N_pad: Int
    var MC: Int
    var KC: Int
    var NC: Int


@inline(.always)
def select_conv2d_tiles(
    problem: Conv2DProblemShape, num_nsps: Int
) -> Conv2DTileConfig:
    """Selects matmul-compatible tiles for the single-B VTCM layout."""
    comptime HMX_TILE: Int = 32
    debug_assert(num_nsps > 0, "Conv2D requires at least one NSP")
    debug_assert(problem.gemm_m() > 0, "Conv2D M dimension must be positive")
    debug_assert(problem.gemm_k() > 0, "Conv2D K dimension must be positive")
    debug_assert(problem.gemm_n() > 0, "Conv2D N dimension must be positive")

    var M_pad = ceildiv(problem.gemm_m(), HMX_TILE) * HMX_TILE
    var K_pad = ceildiv(problem.gemm_k(), HMX_TILE) * HMX_TILE
    var N_pad = ceildiv(problem.gemm_n(), HMX_TILE) * HMX_TILE
    var params = get_matmul_params_generic[.float16](M_pad, N_pad, K_pad)
    var filter_area = problem.filter_height * problem.filter_width
    debug_assert(
        filter_area <= MAX_FILTER_AREA_PER_K_TILE,
        "filter spatial extent exceeds the channel-block tiling limit",
    )
    if params.KC < filter_area:
        params.KC = ceildiv(filter_area, HMX_TILE) * HMX_TILE
        var mc_cap = min(params.MC, (1024 * 1024) // (params.KC * 2))
        params.MC = generic_max_mc(params.KC, params.NC, mc_cap)

    var num_n_tiles = ceildiv(N_pad, params.NC)
    if num_n_tiles == 1 and params.KC < K_pad:
        var target_m_tiles = ceildiv(num_nsps, problem.num_groups)
        var full_k_mc = (
            ceildiv(ceildiv(M_pad, target_m_tiles), HMX_TILE) * HMX_TILE
        )
        full_k_mc = min(full_k_mc, params.MC)
        if conv_vtcm_fits(full_k_mc, K_pad, params.NC):
            params.MC = full_k_mc
            params.KC = K_pad

    return Conv2DTileConfig(
        M_pad,
        K_pad,
        N_pad,
        params.MC,
        params.KC,
        params.NC,
    )
