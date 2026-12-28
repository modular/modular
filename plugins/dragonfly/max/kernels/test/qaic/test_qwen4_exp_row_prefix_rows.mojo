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
# Host-only: the bounds check on the rotary rows [0, need), and which table
# sizes get a prefix window (past 8192 rows, never for an empty launch).

from std.testing import assert_equal, assert_raises

from builtin_kernels.qaic.qwen4_exp.launch_slice import (
    PREFIX_WINDOW_MIN_ROWS,
    prefix_windowed,
    row_prefix_rows,
)


def main() raises:
    assert_equal(PREFIX_WINDOW_MIN_ROWS, 8192)
    assert_equal(prefix_windowed(100, 8192), False)
    assert_equal(prefix_windowed(100, 8193), True)
    assert_equal(prefix_windowed(8193, 8193), True)
    assert_equal(prefix_windowed(0, 16384), False)
    assert_equal(row_prefix_rows("t", 100, 8192), 100)
    assert_equal(row_prefix_rows("t", 8192, 8192), 8192)
    assert_equal(row_prefix_rows("t", 8193, 8193), 8193)
    assert_equal(row_prefix_rows("t", 9000, 16384), 9000)
    with assert_raises(contains="past the table"):
        _ = row_prefix_rows("t", 8193, 8192)
    with assert_raises(contains="past the table"):
        _ = row_prefix_rows("t", 20000, 16384)
