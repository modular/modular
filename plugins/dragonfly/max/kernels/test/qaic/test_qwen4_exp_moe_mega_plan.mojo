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
# Host-only: the Qwen MoE prefill plan's tiles divide the leg, fit the arena,
# and take no more gate|up passes than the `ffn_select_tile` point.

from std.math import ceildiv
from std.testing import assert_equal, assert_true

from builtin_kernels.qaic.ffn_mega_moe.ffn_tile_config import ffn_select_tile
from builtin_kernels.qaic.ffn_mega_moe.ffn_vtcm import FFNArena, FFNTileShape
from builtin_kernels.qaic.qwen4_exp.moe_prefill import (
    MOE_PREFILL_MEGA_ROWS,
    _MEGA_SHARED_MC,
    _unpack_tile,
    qwen_mega_plan,
)

# Qwen3.8-Flash-Next at TP8: moe_dim and shared_dim 640 / 8, top_k 10.
comptime HIDDEN = 2560
comptime MOE_DIM = 80
comptime TOP_K = 10


def _check(plan: FFNTileShape, base: FFNTileShape, moe_dim: Int) raises -> Int:
    var leg = (moe_dim + 31) // 32 * 32
    assert_equal(leg % plan.nc1, 0)
    assert_true(FFNArena(plan, HIDDEN).fits())
    assert_true(ceildiv(leg, plan.nc1) <= ceildiv(leg, base.nc1))
    assert_equal(plan.mc, base.mc)
    assert_equal(plan.kc1, base.kc1)
    return plan.nc1


def main() raises:
    for rows in [1, 128, 1024, 4096, 8192]:
        var n = min(rows, MOE_PREFILL_MEGA_ROWS)
        var w = qwen_mega_plan(HIDDEN, MOE_DIM, MOE_DIM, TOP_K, rows, True)
        var routed = _unpack_tile(w[0], w[1], MOE_DIM, True, False)
        var shared = _unpack_tile(w[2], w[3], MOE_DIM, False, True)
        var r_base = ffn_select_tile(
            HIDDEN, MOE_DIM, n * TOP_K, True, mxfp4=True
        )
        var s_base = ffn_select_tile(
            HIDDEN, MOE_DIM, n, True, mc_cap=_MEGA_SHARED_MC, mxfp8=True
        )
        # Leg 96: the selector's padded-width cost picks nc1 32 (three
        # passes); the plan takes one 96-wide pass and the kernel skips the
        # pad-only one.
        assert_equal(_check(routed, r_base, MOE_DIM), 96)
        assert_equal(_check(shared, s_base, MOE_DIM), 96)
        assert_true(r_base.nc1 < 96 or s_base.nc1 < 96)
