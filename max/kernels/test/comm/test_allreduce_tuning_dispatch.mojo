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
"""Host (CPU) checks of the all-reduce tuning tables.

The 8xB200 graph-op path must keep resolving to 384 blocks and to the
algorithms of `plain_allreduce_tuning_table`, while the fused collectives keep
`allreduce_tuning_table`. `allreduce` applies a table entry's
`allreduce_num_blocks` to every caller on non-CDNA4 targets, so the 4xMI355
override must cover only the measured 4 MB to 64 MB.
"""

from comm.allreduce import (
    AllReduceAlgorithm,
    _plain_allreduce_config,
    allreduce_tuning_table,
)
from comm.device_query import KB, MB, dispatch_select_comm_config
from std.testing import assert_equal, assert_true


def _override[ngpus: Int, sm_version: StaticString](num_bytes: Int) -> Int:
    var config = dispatch_select_comm_config[
        ngpus, sm_version, allreduce_tuning_table
    ](num_bytes)
    if case .some(blocks) = config.allreduce_num_blocks:
        return blocks
    return -1


def test_b200_8gpu_two_stage_resolves_to_384() raises:
    comptime plain = _plain_allreduce_config[8, "sm_100a", False]
    assert_equal(plain(16 * MB).num_blocks, 384)
    assert_equal(plain(128 * MB).num_blocks, 384)


def test_b200_8gpu_plain_allreduce_algorithm() raises:
    comptime plain = _plain_allreduce_config[8, "sm_100a", False]
    assert_true(plain(1 * KB).algorithm == AllReduceAlgorithm.ONE_STAGE)
    assert_true(plain(896 * KB).algorithm == AllReduceAlgorithm.ONE_STAGE)
    assert_true(plain(896 * KB + 1).algorithm == AllReduceAlgorithm.TWO_STAGE)
    assert_true(plain(2 * MB).algorithm == AllReduceAlgorithm.TWO_STAGE)
    assert_equal(plain(2 * MB).num_blocks, 512)
    assert_equal(plain(2 * MB + 1).num_blocks, 384)


def test_plain_allreduce_config_leaves_other_cases_on_main_table() raises:
    # The fused collectives and multimem keep the Lamport buckets.
    comptime fused = dispatch_select_comm_config[
        8, "sm_100a", allreduce_tuning_table
    ]
    comptime multimem = _plain_allreduce_config[8, "sm_100a", True]
    assert_true(fused(512 * KB).algorithm == AllReduceAlgorithm.LAMPORT)
    assert_true(multimem(512 * KB).algorithm == AllReduceAlgorithm.LAMPORT)
    assert_true(multimem(1536 * KB).algorithm == AllReduceAlgorithm.ONE_STAGE)
    # Multimem above 2 MiB keeps the measured 384-block override.
    assert_equal(_override[8, "sm_100a"](16 * MB), 384)
    assert_equal(_override[8, "sm_100a"](128 * MB), 384)
    if case .some(blocks) = multimem(16 * MB).allreduce_num_blocks:
        assert_equal(blocks, 384)
    else:
        assert_true(False, "multimem lost the 384-block override")

    comptime plain_4 = _plain_allreduce_config[4, "sm_100a", False]
    comptime main_4 = dispatch_select_comm_config[
        4, "sm_100a", allreduce_tuning_table
    ]
    comptime plain_mi = _plain_allreduce_config[8, "CDNA4", False]
    comptime main_mi = dispatch_select_comm_config[
        8, "CDNA4", allreduce_tuning_table
    ]
    for size in [64 * KB, 1536 * KB, 8 * MB]:
        assert_true(plain_4(size).algorithm == main_4(size).algorithm)
        assert_equal(plain_4(size).num_blocks, main_4(size).num_blocks)
        assert_true(plain_mi(size).algorithm == main_mi(size).algorithm)
        assert_equal(plain_mi(size).num_blocks, main_mi(size).num_blocks)


def test_mi355_override_covers_only_the_measured_range() raises:
    assert_equal(_override[4, "CDNA4"](4 * MB), 32)
    assert_equal(_override[4, "CDNA4"](16 * MB), 32)
    assert_equal(_override[4, "CDNA4"](64 * MB), 32)
    assert_equal(_override[4, "CDNA4"](4 * MB - 1), -1)
    assert_equal(_override[4, "CDNA4"](2 * MB), -1)
    assert_equal(_override[4, "CDNA4"](128 * MB), -1)


def main() raises:
    test_b200_8gpu_two_stage_resolves_to_384()
    test_b200_8gpu_plain_allreduce_algorithm()
    test_plain_allreduce_config_leaves_other_cases_on_main_table()
    test_mi355_override_covers_only_the_measured_range()
    print("All-reduce tuning dispatch checks passed.")
