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

from asyncrt_test_utils import create_test_device_context
from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max.gpu.host import DeviceBuffer, export_dma_buf
from std.ffi import c_int, external_call
from std.math import align_up
from std.os import SEEK_END
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

comptime _BYTES = 2 << 20


def _assert_exports(buffer: DeviceBuffer[.uint8]) raises:
    guard case .some(fd) = export_dma_buf(buffer) else:
        raise Error("the device did not export the buffer")
    var dma_buf_size = external_call["lseek", Int64](
        fd, Int64(0), c_int(SEEK_END)
    )
    var closed = external_call["close", c_int](fd)
    assert_equal(dma_buf_size, Int64(len(buffer)))
    assert_equal(closed, 0)


def test_export_dma_buf() raises:
    var ctx = create_test_device_context()
    var page = Int(external_call["getpagesize", c_int]())
    var allocation = ctx.enqueue_create_buffer[.uint8](_BYTES)
    var base = Int(allocation.unsafe_ptr())
    var start = align_up(base, page) - base
    var pages = allocation.create_sub_buffer[.uint8](start, page)
    var misaligned = allocation.create_sub_buffer[.uint8](start + 256, page)

    var is_cuda = ctx.api() == "cuda"
    var is_hal_hip = ctx.api() == "hip" and not use_legacy_backend()

    if not (is_cuda or is_hal_hip):
        assert_true(export_dma_buf(allocation) is None)
        return

    assert_equal(start, 0)
    _assert_exports(allocation)

    if is_hal_hip:
        with assert_raises():
            _ = export_dma_buf(pages)
    else:
        _assert_exports(pages)

    with assert_raises(contains="export"):
        _ = export_dma_buf(misaligned)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
