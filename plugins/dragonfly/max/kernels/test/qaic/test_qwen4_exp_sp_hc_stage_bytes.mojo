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
# Host-only: the SP-HC staging region of the Qwen3.8 prefill arenas is sized by
# the power-of-two row class, so every length of a class shares one arena size,
# and an SP graph's arena is that size for the launches that skip SP too (a...

from std.testing import assert_equal, assert_true

from builtin_kernels.qaic.qwen4_exp.moe_prefill import PREFILL_ROWS
from builtin_kernels.qaic.qwen4_exp.sp_hc import (
    SP_HC_MIN_ROWS,
    sp_hc_arena_bytes,
    sp_hc_stage_bytes,
)

comptime _HC: Int = 4
comptime _HIDDEN: Int = 2560
comptime _RANKS: Int = 8
comptime _SP_MAX_ROWS: Int = 4608


def _row_class(tokens: Int) -> Int:
    var rows_cap = PREFILL_ROWS
    while rows_cap < tokens:
        rows_cap *= 2
    return rows_cap


def main() raises:
    var prev_class = 0
    var prev_bytes = 0
    for t in range(SP_HC_MIN_ROWS, _SP_MAX_ROWS + 1):
        var rows_cap = _row_class(t)
        var b = sp_hc_stage_bytes(rows_cap, _RANKS, _HC, _HIDDEN)
        # Every consumer's slice (ceil(t / n) rows of hc * hidden) fits.
        assert_true(b >= ((t + _RANKS - 1) // _RANKS) * _HC * _HIDDEN * 2)
        if rows_cap == prev_class:
            assert_equal(b, prev_bytes)
        prev_class = rows_cap
        prev_bytes = b
    assert_equal(sp_hc_stage_bytes(1024, _RANKS, _HC, _HIDDEN), 2621440)
    assert_equal(sp_hc_stage_bytes(2048, _RANKS, _HC, _HIDDEN), 5242880)
    assert_equal(sp_hc_stage_bytes(4096, _RANKS, _HC, _HIDDEN), 10485760)
    assert_equal(sp_hc_stage_bytes(8192, _RANKS, _HC, _HIDDEN), 20971520)
    # One arena size per class for every length 1..8192, SP launch or not.
    var seen_class = 0
    var class_bytes = 0
    for t in range(1, 8193):
        var rows_cap = _row_class(t)
        var layout = rows_cap * 177000
        var b = sp_hc_arena_bytes(layout, True, rows_cap, _RANKS, _HC, _HIDDEN)
        assert_equal(
            b, layout + sp_hc_stage_bytes(rows_cap, _RANKS, _HC, _HIDDEN)
        )
        if rows_cap == seen_class:
            assert_equal(b, class_bytes)
        seen_class = rows_cap
        class_bytes = b
        # A graph without SP keeps the bare layout.
        assert_equal(
            sp_hc_arena_bytes(layout, False, rows_cap, _RANKS, _HC, _HIDDEN),
            layout,
        )
