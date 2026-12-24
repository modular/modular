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

from std.testing import assert_true, TestSuite

from max.runtime.asyncrt import task_id_for_device


def test_task_id_for_device_returns_int() raises:
    """Verify task_id_for_device returns a non-negative or -1 integer.

    The function delegates to MLRT_TaskIdForDevice.  Without a
    configured affinity map, the runtime may return -1 (no hint) or a valid
    worker index.  Either way, the return type must be Int and be >= -1.
    """
    print("== test_task_id_for_device_returns_int")
    var result = task_id_for_device(0)
    assert_true(result >= -1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
