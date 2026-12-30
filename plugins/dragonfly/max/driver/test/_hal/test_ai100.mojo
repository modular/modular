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

"""Tests for `AI100ExecutionConfiguration`.

The type is tracked as a per-thread bitmask with cores modeled as contiguous
groups of `MAX_THREADS_PER_CORE` threads. The interesting (and off-by-one-prone)
logic is the thread<->core derivation, so these tests focus there rather than
on the trivial passthrough getters/setters.
"""

from std.collections import BitSet
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from max.gpu.host import Dim
from qaic_max.hal.execution_config.ai100 import (
    AI100ExecutionConfiguration,
)

comptime TPC = AI100ExecutionConfiguration.MAX_THREADS_PER_CORE
comptime MAX_CORES = AI100ExecutionConfiguration.MAX_CORE_COUNT
comptime MAX_THREADS = AI100ExecutionConfiguration.MAX_THREAD_COUNT


def test_num_cores_ctor_enables_whole_cores() raises:
    """`num_cores=N` enables every thread of the first N cores."""
    var config = AI100ExecutionConfiguration(num_cores=3)
    assert_equal(config.get_num_cores(), 3)
    assert_equal(config.get_num_threads(), 3 * TPC)

    # The first three cores' threads are set; the fourth core's are not.
    for thread in range(3 * TPC):
        assert_true(config.thread_mask.test(thread))
    assert_false(config.thread_mask.test(3 * TPC))

    var core_mask = config.get_core_mask()
    assert_true(core_mask.test(0))
    assert_true(core_mask.test(2))
    assert_false(core_mask.test(3))


def test_threads_per_core_ctor_is_sparse_within_cores() raises:
    """`num_cores`/`num_threads_per_core` leaves gaps inside each core."""
    var config = AI100ExecutionConfiguration(
        num_cores=2, num_threads_per_core=4
    )
    assert_equal(config.get_num_threads(), 2 * 4)
    assert_equal(config.get_num_cores(), 2)

    # Core 0: threads 0..3 set, 4..(TPC-1) clear.
    for thread in range(4):
        assert_true(config.thread_mask.test(thread))
    for thread in range(4, TPC):
        assert_false(config.thread_mask.test(thread))

    # Core 1: threads TPC..TPC+3 set, the rest of the core clear.
    for thread in range(TPC, TPC + 4):
        assert_true(config.thread_mask.test(thread))
    assert_false(config.thread_mask.test(TPC + 4))


def test_threads_per_core_is_clamped() raises:
    """`num_threads_per_core` above `MAX_THREADS_PER_CORE` never bleeds into the
    next core."""
    var config = AI100ExecutionConfiguration(
        num_cores=1, num_threads_per_core=TPC + 100
    )
    assert_equal(config.get_num_threads(), TPC)
    assert_equal(config.get_num_cores(), 1)
    # The next core stays empty despite the oversized request.
    assert_false(config.thread_mask.test(TPC))


def test_core_thread_mask_ctor_is_uniform() raises:
    """`num_cores`/`core_thread_mask` enables the same threads on each core."""
    var threads = UInt32(0b10101)
    var config = AI100ExecutionConfiguration(
        num_cores=3, core_thread_mask=threads
    )

    assert_equal(config.get_num_cores(), 3)
    assert_equal(config.get_num_threads(), 3 * 3)
    for core in range(3):
        assert_equal(config.get_core_thread_mask(core), threads)
    assert_equal(config.get_core_thread_mask(3), 0)


def test_core_mask_ctor_maps_bit_to_thread_window() raises:
    """A single set core bit maps to that core's contiguous thread window."""
    var core_mask = BitSet[MAX_CORES]()
    core_mask.set(5)
    var config = AI100ExecutionConfiguration(core_mask=core_mask)

    assert_equal(config.get_num_cores(), 1)
    assert_equal(config.get_num_threads(), TPC)
    for thread in range(5 * TPC, 6 * TPC):
        assert_true(config.thread_mask.test(thread))
    assert_false(config.thread_mask.test(5 * TPC - 1))
    assert_false(config.thread_mask.test(6 * TPC))

    var derived = config.get_core_mask()
    assert_true(derived.test(5))
    assert_equal(len(derived), 1)


def test_partial_core_still_counts_as_enabled() raises:
    """A core with even one active thread is reported as an enabled core."""
    # num_threads spanning 1.x cores: core 0 full, core 1 partially filled.
    var config = AI100ExecutionConfiguration(num_threads=TPC + 1)
    assert_equal(config.get_num_threads(), TPC + 1)
    assert_equal(config.get_num_cores(), 2)

    var core_mask = config.get_core_mask()
    assert_true(core_mask.test(0))
    assert_true(core_mask.test(1))
    assert_false(core_mask.test(2))


def test_set_num_threads_per_core_rederives_active_cores() raises:
    """`set_num_threads_per_core` reshapes each currently-active core."""
    var config = AI100ExecutionConfiguration(num_cores=3)
    config.set_num_threads_per_core(2)

    # Still three active cores, now two threads each.
    assert_equal(config.get_num_cores(), 3)
    assert_equal(config.get_num_threads(), 3 * 2)
    for core in range(3):
        var base = core * TPC
        assert_true(config.thread_mask.test(base))
        assert_true(config.thread_mask.test(base + 1))
        assert_false(config.thread_mask.test(base + 2))


def test_set_num_cores_and_threads() raises:
    """`set_num_cores` / `set_num_threads` overwrite the mask by prefix."""
    var config = AI100ExecutionConfiguration(num_cores=1)

    config.set_num_cores(5)
    assert_equal(config.get_num_cores(), 5)
    assert_equal(config.get_num_threads(), 5 * TPC)

    config.set_num_threads(7)
    assert_equal(config.get_num_threads(), 7)
    for thread in range(7):
        assert_true(config.thread_mask.test(thread))
    assert_false(config.thread_mask.test(7))


def test_request_all() raises:
    """`request_all_threads` / `request_all_cores` fill the whole mask."""
    var config = AI100ExecutionConfiguration(num_cores=1)

    config.request_all_threads()
    assert_equal(config.get_num_threads(), MAX_THREADS)
    assert_equal(config.get_num_cores(), MAX_CORES)

    config.set_num_threads(0)
    assert_equal(config.get_num_threads(), 0)
    assert_equal(config.get_num_cores(), 0)

    config.request_all_cores()
    assert_equal(config.get_num_threads(), MAX_THREADS)
    assert_equal(config.get_num_cores(), MAX_CORES)


def test_core_thread_mask_reads_one_core() raises:
    """`get_core_thread_mask` reads one core's window of the thread mask."""
    var mask = BitSet[MAX_THREADS]()
    mask.set(0)
    mask.set(1)
    mask.set(2 * TPC + TPC - 1)
    var config = AI100ExecutionConfiguration(thread_mask=mask)

    assert_equal(config.get_core_thread_mask(0), 0b11)
    assert_equal(config.get_core_thread_mask(1), 0)
    assert_equal(config.get_core_thread_mask(2), UInt32(1) << UInt32(TPC - 1))

    var full = AI100ExecutionConfiguration(num_cores=MAX_CORES)
    for core in range(MAX_CORES):
        assert_equal(
            full.get_core_thread_mask(core), (UInt32(1) << UInt32(TPC)) - 1
        )


def test_thread_mask_roundtrip_and_options() raises:
    """`get`/`set_thread_mask` round-trip."""
    var mask = BitSet[MAX_THREADS]()
    mask.set(0)
    mask.set(MAX_THREADS // 2)
    mask.set(MAX_THREADS - 1)
    var config = AI100ExecutionConfiguration(thread_mask=mask)

    var got = config.get_thread_mask()
    assert_equal(len(got), 3)
    assert_true(got.test(0))
    assert_true(got.test(MAX_THREADS // 2))
    assert_true(got.test(MAX_THREADS - 1))


def test_grid_and_block_set_cores_and_a_thread_mask() raises:
    """A grid is a core count and a block is the threads each core runs."""
    var config = AI100ExecutionConfiguration()
    assert_equal(config.get_num_threads(), 0)

    config.set_grid_dim(Dim(2))
    config.set_block_dim(Dim(0b11))
    assert_equal(config.get_num_cores(), 2)
    assert_equal(config.get_num_threads(), 4)
    assert_equal(config.get_core_thread_mask(1), UInt32(0b11))
    assert_equal(config.get_grid_dim().x(), 2)
    assert_equal(config.get_block_dim().x(), 0b11)


def test_an_empty_grid_or_block_enables_nothing() raises:
    """No cores, or no threads on each core, launches nothing."""
    var no_cores = AI100ExecutionConfiguration()
    no_cores.set_grid_dim(Dim(0))
    no_cores.set_block_dim(Dim(0b11))
    assert_equal(no_cores.get_num_threads(), 0)

    var no_threads = AI100ExecutionConfiguration()
    no_threads.set_grid_dim(Dim(3))
    no_threads.set_block_dim(Dim(0))
    assert_equal(no_threads.get_num_threads(), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
