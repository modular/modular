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

"""Tests the `DragonflyLaunch` that `DragonflyThreadMasks` builds from an
`AI100ExecutionConfiguration`."""

from std.collections import BitSet
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)

from qaic_max.hal.launch import DragonflyThreadMasks
from qaic_max.hal.execution_config.ai100 import (
    AI100ExecutionConfiguration,
)

comptime Config = AI100ExecutionConfiguration
comptime TPC = Config.MAX_THREADS_PER_CORE
comptime ALL_THREADS = UInt32((1 << TPC) - 1)


def _config(*threads: Int) -> Config:
    var mask = BitSet[Config.MAX_THREAD_COUNT]()
    for thread in threads:
        mask.set(thread)
    return Config(thread_mask=mask)


def test_whole_cores_share_one_thread_mask() raises:
    var masks = DragonflyThreadMasks(Config(num_cores=3))
    assert_equal(masks.num_cores, 3)
    assert_true(masks.is_uniform())

    var launch = masks.launch()
    assert_equal(launch.core_mask, 0b111)
    assert_equal(launch.thread_mask, ALL_THREADS)
    assert_false(Bool(launch.core_thread_masks))


def _is_rejected(config: Config) -> Bool:
    try:
        _ = DragonflyThreadMasks(config)
    except:
        return True
    return False


def test_cores_with_gaps_are_rejected() raises:
    # Core 1 is skipped.
    assert_true(_is_rejected(_config(0, 2 * TPC)))
    # Core 0 is skipped.
    assert_true(_is_rejected(_config(TPC)))
    # Core 1 is empty but cores 2 and 3 are populated.
    assert_true(_is_rejected(_config(0, 2 * TPC, 3 * TPC)))
    assert_false(_is_rejected(_config(0, TPC)))


def test_different_threads_per_core() raises:
    var masks = DragonflyThreadMasks(_config(0, 1, TPC + TPC - 1))
    assert_false(masks.is_uniform())

    var launch = masks.launch()
    assert_equal(launch.core_mask, 0b11)
    guard case .some(per_core) = launch.core_thread_masks else:
        raise Error("expected per-core thread masks")
    assert_equal(per_core.unsafe_offset(0)[], 0b11)
    assert_equal(per_core.unsafe_offset(1)[], UInt32(1) << UInt32(TPC - 1))


def test_every_core() raises:
    var config = Config(num_cores=1)
    config.request_all_threads()
    var launch = DragonflyThreadMasks(config).launch()
    assert_equal(
        launch.core_mask, (UInt64(1) << UInt64(Config.MAX_CORE_COUNT)) - 1
    )
    assert_equal(launch.thread_mask, ALL_THREADS)


def test_no_threads_enables_no_cores() raises:
    var launch = DragonflyThreadMasks(Config(num_threads=0)).launch()
    assert_equal(launch.core_mask, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
