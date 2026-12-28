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
from max._driver.max_license.hal.device import Device
from max._driver.max_license.hal.extensions.occupancy import RawPluginOccupancy
from max._driver.max_license.hal.extensions.traits import (
    extension,
    try_extension,
)


# The CUDA set lists the occupancy group, so these would compile for CUDA if
# the check waited for instantiation. It must fail for every target.
def max_blocks[target: CompilationTarget](device: Device[target]) raises:
    # CHECK: invalid call to 'extension': lacking evidence to prove correctness
    # CHECK: needs evidence for {{.*}}has{{.*}}RawPluginOccupancy
    _ = extension[RawPluginOccupancy](device.extensions())


def try_max_blocks[target: CompilationTarget](device: Device[target]):
    # CHECK: invalid call to 'try_extension': lacking evidence to prove
    _ = try_extension[RawPluginOccupancy](device.extensions())


def main() raises:
    var driver = Driver.create("")
    var device = driver[].get_device[0]()
    max_blocks(device[])
    try_max_blocks(device[])
