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
# Host-only: the prefill row class is a power-of-two multiple of PREFILL_ROWS
# that holds the tokens, so the arenas of a chunked prompt share a few sizes.

from std.testing import assert_equal, assert_true

from builtin_kernels.qaic.qwen4_exp.layer_arena import prefill_row_class
from builtin_kernels.qaic.qwen4_exp.moe_prefill import PREFILL_ROWS


def main() raises:
    var distinct = 0
    var prev = 0
    for t in range(1, 8193):
        var c = prefill_row_class(t)
        assert_true(c >= t and c >= PREFILL_ROWS)
        assert_true(c < 2 * t or c == PREFILL_ROWS)
        if c != prev:
            distinct += 1
        prev = c
    assert_equal(distinct, 4)
    # A 4096-token prompt in 1024-token chunks, at batch 1, 2 and 6.
    assert_equal(prefill_row_class(1 * 1024), 1024)
    assert_equal(prefill_row_class(2 * 1024), 2048)
    assert_equal(prefill_row_class(6 * 1024), 8192)
