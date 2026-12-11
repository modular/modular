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
"""The Engram tables as pinned host buffers, filled once at startup.

The tables are about 31.7 GB each in bfloat16 and the Engram kernel reads
them straight from pinned host memory, so no GPU holds them and every device
of a deployment shares one copy. A static initializer graph copies each
table from the checkpoint into its buffer before the first step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from max import functional as F
from max import tree
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.graph.weights import WeightData
from max.nn import Module
from max.nn.legacy.graph_groups import StaticBuffers
from max.pipelines.lib.graph_specs import GraphSpec
from max.pipelines.lib.registration_runtime import (
    ConstantInputs,
    allocate_static_buffers,
)
from max.tensor import Tensor, default_device

__all__ = ["build_engram_static_inputs", "table_name"]


def table_name(ordinal: int) -> str:
    """Returns the static buffer name of the ``ordinal``-th Engram table."""
    return f"engram_table_{ordinal}"


class _Container(Module[[], None]):
    """A path component, so a table's parameter has its checkpoint name."""

    def forward(self) -> None:
        raise NotImplementedError("tables are written by their initializer")


class _Table(_Container):
    def __init__(self, rows: int, dim: int) -> None:
        super().__init__()
        self.weight = Tensor.zeros([rows, dim], dtype=DType.bfloat16)


class _Head(_Container):
    def __init__(self, rows: int, dim: int) -> None:
        super().__init__()
        self.embedding = _Table(rows, dim)


class _Engram(_Container):
    def __init__(self, rows: int, dim: int) -> None:
        super().__init__()
        self.multi_head_embedding = _Head(rows, dim)


class _Layer(_Container):
    def __init__(self, rows: int, dim: int) -> None:
        super().__init__()
        self.engram_layer = _Engram(rows, dim)


class _Model(_Container):
    def __init__(
        self, layers: Sequence[int], rows: Sequence[int], dim: int
    ) -> None:
        super().__init__()
        self.layers = _Container()
        with default_device(CPU()):
            for layer, count in zip(layers, rows, strict=True):
                setattr(self.layers, str(layer), _Layer(count, dim))


class _Initializer(Module[[Mapping[str, object]], tuple[()]]):
    """Declares each checkpoint table and stores it into its buffer."""

    def __init__(
        self, layers: Sequence[int], rows: Sequence[int], dim: int
    ) -> None:
        super().__init__()
        self.layer_ids = tuple(layers)
        self.language_model = _Model(layers, rows, dim)

    def forward(self, inputs: Mapping[str, object]) -> tuple[()]:
        """Fills every table once, during deployment startup."""
        constants = inputs["constants"]
        assert isinstance(constants, Mapping)
        for ordinal, layer in enumerate(self.layer_ids):
            holder = getattr(self.language_model.layers, str(layer))
            table = holder.engram_layer.multi_head_embedding.embedding
            F.buffer_store(constants[table_name(ordinal)], table.weight)
        return ()


def build_engram_static_inputs(
    layers: Sequence[int],
    rows: Sequence[int],
    dim: int,
    devices: Sequence[DeviceRef],
    state_dict: Mapping[str, WeightData],
) -> ConstantInputs:
    """Builds the pinned table buffers and the initializer that fills them.

    A virtual export records the same initializer without allocating the
    buffers.

    Args:
        layers: The zero-based Engram layers.
        rows: Each layer's table rows.
        dim: The width of one table row.
        devices: The deployment's devices, which the buffers are pinned to.
        state_dict: The checkpoint's weights, under the decoder's names.
    """
    specs = StaticBuffers(
        **{
            table_name(ordinal): TensorType(
                DType.bfloat16, [count, dim], device=DeviceRef.CPU()
            )
            for ordinal, count in enumerate(rows)
        }
    )
    with F.lazy():
        module = _Initializer(layers, rows, dim)
    names = {name for name, _ in module.parameters}
    missing = names - state_dict.keys()
    if missing:
        raise ValueError(
            f"Engram initializer is missing weights: {sorted(missing)}"
        )
    initializer = GraphSpec(
        module,
        "engram_static_init",
        (
            {
                "constants": tree.map(
                    lambda spec: BufferType(
                        spec.dtype, spec.shape, device=spec.device
                    ),
                    specs,
                )
            },
        ),
        weights={name: state_dict[name] for name in names},
    )
    device_handles = tuple(ref.to_device() for ref in devices)
    buffers = allocate_static_buffers(specs, device_handles)
    return ConstantInputs(specs, buffers, initializer, device_handles)
