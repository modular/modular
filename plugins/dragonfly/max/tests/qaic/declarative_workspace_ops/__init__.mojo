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
"""A declarative kernel with a workspace buffer, for `test_declarative_ops`.

One thread does the whole copy: this tests how the workspace buffer reaches the
device, not how fast the kernel runs.
"""

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
    Workspace,
    workspace_to_tile_tensor,
)
from builtin_kernels.qaic.declarative import LaunchConfig
from qaic_std.target import npu_core_idx, npu_thread_idx


@extensibility.register("declarative_copy_through_workspace")
struct CopyThroughWorkspace:
    """Copies `input` to `output` through the workspace buffer.

    Adds the size of the buffer to each element, so the result shows both the
    size and the contents of the buffer.
    """

    @staticmethod
    def workspace_size(input: Some[Tensor]) -> Int:
        return 2 * Int(input.shape().product())

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor]
    ) -> LaunchConfig:
        return LaunchConfig(num_cores=1)

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        input: Some[Input & TileTensorable],
        workspace: Some[Workspace],
    ):
        comptime assert type_of(input).rank == 2, "the copy takes 2D tensors"
        if npu_core_idx() != 0 or npu_thread_idx() != 0:
            return
        var src = input.to_tile_tensor[.float16]()
        var dst = output.to_tile_tensor[.float16]()
        var shape = input.shape()
        var rows = Int(shape.tuple()[0].value())
        var cols = Int(shape.tuple()[1].value())
        var bytes = workspace_to_tile_tensor[DType.uint8](
            workspace, rows * cols
        )
        var size = Float16(workspace.size())
        for r in range(rows):
            for c in range(cols):
                bytes.store(
                    (r * cols + c,), src.load((r, c)).cast[DType.uint8]()
                )
        for r in range(rows):
            for c in range(cols):
                dst.store(
                    (r, c),
                    bytes.load((r * cols + c,)).cast[DType.float16]() + size,
                )
