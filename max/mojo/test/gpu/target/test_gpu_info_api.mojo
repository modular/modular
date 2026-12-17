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

from max.gpu.host.info import get_gpu_target
from std.testing import TestSuite, assert_equal


comptime _MI250X_SPELLINGS = (
    StaticString("gfx90a"),
    StaticString("mi250x"),
    StaticString("amdgpu:gfx90a"),
    StaticString("amd:gfx90a"),
    StaticString("amdgpu:mi250x"),
    StaticString("amd:mi250x"),
)


def test_amd_spellings_resolve() raises:
    """Each accepted spelling of an AMD target must reach the same record.

    Model names are declared as alternative target-accelerator values on their
    corresponding table entries. Vendor prefixes are normalized before that
    lookup, so prefixed model aliases must remain equivalent to their bare
    forms.
    """
    comptime for i in range(len(_MI250X_SPELLINGS)):
        assert_equal(
            get_gpu_target[_MI250X_SPELLINGS[i]]().gpu_info().name,
            "MI250X",
            String("wrong record for ", _MI250X_SPELLINGS[i]),
        )

    assert_equal(get_gpu_target["mi300x"]().gpu_info().name, "MI300X")
    assert_equal(get_gpu_target["amdgpu:mi300x"]().gpu_info().name, "MI300X")
    assert_equal(get_gpu_target["amd:mi300x"]().gpu_info().name, "MI300X")
    assert_equal(get_gpu_target["amdgpu:gfx942"]().gpu_info().name, "MI300X")
    assert_equal(get_gpu_target["amd:gfx942"]().gpu_info().name, "MI300X")
    assert_equal(get_gpu_target["mi355x"]().gpu_info().name, "MI355X")
    assert_equal(get_gpu_target["amdgpu:mi355x"]().gpu_info().name, "MI355X")
    assert_equal(get_gpu_target["amd:mi355x"]().gpu_info().name, "MI355X")

    # MI300A shares the gfx942 ISA with MI300X, so this alias is the only way to
    # reach its distinct record.
    assert_equal(get_gpu_target["amdgpu:mi300a"]().gpu_info().name, "MI300A")


def test_target_gpu_info_reads_the_targets_info() raises:
    assert_equal(get_gpu_target["sm_80"]().gpu_info().name, "A100")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
