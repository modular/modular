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

from std.memory import OpaquePointer
from std.os import getenv
from std.sys.info import CompilationTarget
from std.testing import assert_raises
from max._driver import Driver
from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
)
from max._driver.max_license.hal.queue import Queue
from max.gpu.host import ConstantMemoryMapping


def scale(x: Float32, result: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    result[] = 2 * x


def test_constant_memory_mappings_raise[
    target: CompilationTarget
](queue: Queue[target]) raises:
    var config = GPUExecutionConfiguration[has_constant_memory=True](
        grid_dim=1, block_dim=1
    )
    var unused = MutPointer[Float32, MutUnsafeUntrackedOrigin](
        unsafe_from_address=8
    )
    config.set_constant_memory_mappings(
        [
            ConstantMemoryMapping(
                "table",
                OpaquePointer[MutUnsafeUntrackedOrigin](unsafe_from_address=8),
                4,
            )
        ]
    )
    with assert_raises(contains="does not support constant memory mappings"):
        queue.compile_and_execute[scale](
            Float32(1), unused, execution_config=config
        )


def main() raises:
    var driver = Driver.create(getenv("MODULAR_DRIVER_PLUGINS"))
    var device = driver[].get_device[0]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()
    test_constant_memory_mappings_raise(queue)
