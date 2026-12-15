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
"""Declarative kernels with fused operands, for `test_declarative_fusion`.

Each one copies its input to its output an element at a time, so the
elementwise ops the graph compiler fuses into either operand decide the
result. One thread does the whole copy: these test how a fused operand reaches
the device, not how fast it runs.
"""

import extensibility
from extensibility import (
    Fused,
    Input,
    Loadable,
    Output,
    Storable,
    Tensor,
    TileTensorable,
)
from layout import Coord
from builtin_kernels.qaic.declarative import LaunchConfig
from qaic_std.target import npu_core_idx, npu_thread_idx


def _config() -> LaunchConfig:
    return LaunchConfig(num_cores=1)


def _is_copying_thread() -> Bool:
    return npu_core_idx() == 0 and npu_thread_idx() == 0


def _rows_and_cols(t: Some[Tensor]) -> Tuple[Int, Int]:
    comptime assert type_of(t).rank == 2, "the copies take 2D tensors"
    var shape = t.shape()
    return (Int(shape.tuple()[0].value()), Int(shape.tuple()[1].value()))


@extensibility.register("declarative_copy_fused_store")
struct CopyFusedStore:
    """Copies `input` to `output`, whose store runs the fused epilogue."""

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor]
    ) -> LaunchConfig:
        return _config()

    @staticmethod
    def execute_device(
        output: Some[Output & Fused & Storable],
        input: Some[Input & TileTensorable],
    ):
        if not _is_copying_thread():
            return
        var tile = input.to_tile_tensor()
        var rows, cols = _rows_and_cols(input)
        for r in range(rows):
            for c in range(cols):
                var v = rebind[SIMD[type_of(output).dtype, 1]](
                    tile.load[width=1]((r, c))
                )
                output.store[1](Coord(r, c), v)


@extensibility.register("declarative_copy_fused_load")
struct CopyFusedLoad:
    """Copies `input`, whose load runs the fused prologue, to `output`."""

    @staticmethod
    def execute_configuration(
        output: Some[Tensor], input: Some[Tensor]
    ) -> LaunchConfig:
        return _config()

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        input: Some[Input & Fused & Loadable],
    ):
        if not _is_copying_thread():
            return
        var out = output.to_tile_tensor()
        var rows, cols = _rows_and_cols(output)
        for r in range(rows):
            for c in range(cols):
                var v = input.load[1](Coord(r, c))
                out.store((r, c), rebind[SIMD[type_of(out).dtype, 1]](v))
