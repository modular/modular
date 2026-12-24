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
# RUN: not %mojo-no-debug --target-accelerator=amdgpu:gfx950 %s 2>&1 | FileCheck %s

from std.sys.info import CompilationTarget
from max._driver import Driver
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import HALError, STATUS_UNSUPPORTED
from max.gpu.host import Dim, GridBlockExecutionConfig, LaunchAttribute
from max.gpu.host.nvidia import LaunchAttributeHolderExecutionConfig


struct AttributeConfig(
    GridBlockExecutionConfig, LaunchAttributeHolderExecutionConfig
):
    var attributes: List[LaunchAttribute]

    def __init__(out self):
        self.attributes = []

    def normalize_to[
        U: Defaultable & Deinitable & Movable
    ](self) raises HALError -> U:
        comptime assert conforms_to(
            U, GridBlockExecutionConfig
        ), "the destination of `normalize_to` must take a grid and block"
        var canonical = U()
        canonical.set_grid_dim(Dim(1))
        canonical.set_block_dim(Dim(1))
        comptime if conforms_to(U, LaunchAttributeHolderExecutionConfig):
            canonical.set_launch_attributes(self.attributes.copy())
        else:
            if self.attributes:
                raise HALError(
                    STATUS_UNSUPPORTED,
                    message="this target doesn't take launch attributes",
                )

        return canonical^

    def get_grid_dim(self) -> Dim:
        return Dim(1)

    def get_block_dim(self) -> Dim:
        return Dim(1)

    def get_launch_attributes[
        o: ImmOrigin
    ](ref[o] self) -> Span[LaunchAttribute, o]:
        return rebind[Span[LaunchAttribute, o]](Span(self.attributes))

    def set_launch_attributes(
        mut self, var attributes: List[LaunchAttribute]
    ) raises HALError:
        self.attributes = attributes^

    def prepend_launch_attributes[
        o: ImmOrigin
    ](mut self, attributes: Span[LaunchAttribute, o]):
        var all_attributes = List[LaunchAttribute]()
        all_attributes.extend(attributes)
        all_attributes.extend(Span(self.attributes))
        self.attributes = all_attributes^


def scale(x: Float32, result: MutPointer[Float32, MutUnsafeUntrackedOrigin]):
    result[] = 2 * x


def launch[target: CompilationTarget](queue: Queue[target]) raises:
    # The AMD launcher reads only grid/block fields, so it would drop the
    # attributes.
    # CHECK: this target does not support launch attributes
    queue.compile_and_execute[scale](
        Float32(1),
        MutPointer[Float32, MutUnsafeUntrackedOrigin](unsafe_from_address=8),
        execution_config=AttributeConfig(),
    )


def main() raises:
    var driver = Driver.create("")
    var device = driver[].get_device[0]()
    var ctx = device[].get_context()
    var queue = ctx[].create_queue()
    launch(queue)
