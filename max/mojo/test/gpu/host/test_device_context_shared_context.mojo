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
"""Tests that `DeviceContext`s on one device share one HAL context."""

from max.gpu.host import DeviceBuffer, DeviceContext
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max._driver.max_license.hal.stream import _is_same_stream
from std.testing import assert_equal, assert_false, TestSuite


def test_one_hal_context_per_device() raises:
    comptime if not use_legacy_backend():
        var a = DeviceContext()
        var b = DeviceContext()
        assert_equal(
            Int(Pointer(to=a._impl._context._core[])),
            Int(Pointer(to=b._impl._context._core[])),
        )
        assert_false(_is_same_stream(a._impl._stream, b._impl._stream))


def test_wrapped_buffer_copies_on_another_contexts_stream() raises:
    comptime n = 16
    var a = DeviceContext()
    var b = DeviceContext()
    var src = a.enqueue_create_buffer[DType.int32](n)
    src.enqueue_fill(7)
    a.synchronize()
    var wrapped = DeviceBuffer[DType.int32](
        b, src.unsafe_ptr(), n, owning=False
    )
    var host = b.enqueue_create_host_buffer[DType.int32](n)
    b.enqueue_copy(host, wrapped)
    b.synchronize()
    for i in range(n):
        assert_equal(host[i], 7)
    # `wrapped` does not own the allocation, so keep its owner alive.
    _ = src^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
