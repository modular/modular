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
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max.gpu.host import GridBlockLaunchConfig


def sum_pair(x: Float32, y: Float32):
    _ = x + y


def launch[
    target: CompilationTarget
](queue: Queue[target], func: FunctionHandle) raises:
    # CHECK: argument #0 of type {{.*}}String{{.*}} is neither a `DeviceMemoryHandle` nor `DevicePassable`
    queue.execute[sum_pair](
        String("1"),
        Float32(0),
        function=func,
        execution_config=GridBlockLaunchConfig(grid_dim=1, block_dim=1),
    )


def main() raises:
    var driver = Driver.create("")
    var device = driver[].get_device[0]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()
    launch(queue[], ctx[].compile_function_inline[sum_pair]())
