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
"""Host (CPU) checks of the all-reduce tuning table's block-count overrides.

`allreduce` applies a table entry's `allreduce_num_blocks` to every caller on
non-CDNA4 targets, so the 8xB200 graph-op path must keep resolving to 384
blocks, and the 4xMI355 override must cover only the measured 4 MB to 64 MB.
"""

from comm.allreduce import allreduce_tuning_table
from comm.device_query import MB, dispatch_select_comm_config
from std.testing import assert_equal


def _override[ngpus: Int, sm_version: StaticString](num_bytes: Int) -> Int:
    var config = dispatch_select_comm_config[
        ngpus, sm_version, allreduce_tuning_table
    ](num_bytes)
    if case .some(blocks) = config.allreduce_num_blocks:
        return blocks
    return -1


def test_b200_8gpu_two_stage_resolves_to_384() raises:
    assert_equal(_override[8, "sm_100a"](16 * MB), 384)
    assert_equal(_override[8, "sm_100a"](128 * MB), 384)


def test_mi355_override_covers_only_the_measured_range() raises:
    assert_equal(_override[4, "CDNA4"](4 * MB), 32)
    assert_equal(_override[4, "CDNA4"](16 * MB), 32)
    assert_equal(_override[4, "CDNA4"](64 * MB), 32)
    assert_equal(_override[4, "CDNA4"](4 * MB - 1), -1)
    assert_equal(_override[4, "CDNA4"](2 * MB), -1)
    assert_equal(_override[4, "CDNA4"](128 * MB), -1)


def main() raises:
    test_b200_8gpu_two_stage_resolves_to_384()
    test_mi355_override_covers_only_the_measured_range()
    print("All-reduce tuning dispatch checks passed.")
