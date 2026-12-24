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
"""Tests a kernel launch that takes an empty device buffer as an argument.

A graph passes an empty tensor to a kernel as it passes any other, so a launch
must accept the buffer of one. The kernel reads none of it.

To run (requires QAIC hardware):
    mojo test_qaic_empty_buffer_arg.mojo
"""

from std.testing import TestSuite, assert_equal

from max._driver.max_license.device_context_dispatch.device_context import (
    use_legacy_backend,
)
from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext

comptime written_value: Float32 = 7.0


def write_kernel(
    unused: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    """Writes `written_value` to `output` and never reads `unused`."""
    _ = unused
    output[] = written_value


def test_qaic_empty_buffer_arg() raises:
    # The legacy backend gives an empty buffer an address outside the range
    # that a launch takes as dangling.
    comptime if not use_legacy_backend():
        var ctx = DeviceContext.qaic(device_id=0)
        var empty_dev = ctx.enqueue_create_buffer[.float32](0)
        var output_dev = ctx.enqueue_create_buffer[.float32](1)
        ctx.enqueue_memset(output_dev, 0)

        var kernel = ctx.compile_function[write_kernel]()
        ctx.enqueue_function(
            kernel,
            empty_dev,
            output_dev,
            grid_dim=Dim(1),
            block_dim=Dim(0x01),
        )

        var written = ctx.enqueue_create_host_buffer[.float32](1)
        ctx.enqueue_copy(written, output_dev)
        ctx.synchronize()
        assert_equal(written[0], written_value)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
