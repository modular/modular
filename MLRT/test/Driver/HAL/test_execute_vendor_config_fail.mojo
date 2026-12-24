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
# RUN: not %mojo-no-debug --target-accelerator=nvidia:sm80 %s 2>&1 | FileCheck %s

from std.sys.info import CompilationTarget
from max._driver import Driver
from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
)
from max._driver.max_license.hal.queue import Queue


def scale(x: Float32, result: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    result[] = 2 * x


def launch[target: CompilationTarget](queue: Queue[target]) raises:
    # A vendor config can hold constant memory mappings, which the launch
    # would drop.
    # CHECK: HAL `Queue.execute` does not support `constant_memory` mappings.
    queue.compile_and_execute[scale](
        Float32(1),
        MutPointer[Float32, MutUnsafeUntrackedOrigin](unsafe_from_address=8),
        execution_config=GPUExecutionConfiguration[has_constant_memory=True](
            grid_dim=1, block_dim=1
        ),
    )


def main() raises:
    var driver = Driver.create("")
    var device = driver[].get_device[0]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()
    launch(queue)
