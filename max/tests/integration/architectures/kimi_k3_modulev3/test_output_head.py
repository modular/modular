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
"""Surface checks for the Kimi K3 head projection.

The checks trace the head into a graph and read its types: nothing compiles
or runs. test_tp_output_head.py checks the sharded logits against TP=1 on
two GPUs, and the shared tail's own tests cover the rows it gathers.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import NonCallableMock

from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.nn.common_layers.mesh_axis import TP
from max.pipelines.architectures.kimi_k3_modulev3.layers.output_head import (
    tensor_parallel_lm_head_weight,
)
from max.pipelines.architectures.kimi_k3_modulev3.model import KimiK3Model
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_HIDDEN = TensorType(DType.bfloat16, ["rows", 16], _CPU)
_WEIGHT = TensorType(DType.bfloat16, [32, 16], _CPU)


@contextmanager
def _trace(*types: TensorType) -> Iterator[list[Tensor]]:
    """Traces into a graph that takes ``types``; nothing compiles or runs."""
    graph = Graph("kimi_head", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def _project(weight: Tensor, hidden: Tensor) -> Tensor:
    model = NonCallableMock(spec=KimiK3Model)
    model.lm_head_weight = weight
    return KimiK3Model._logits(model, hidden)


def test_projection_returns_logits_per_row_in_the_weight_dtype() -> None:
    with _trace(_HIDDEN, _WEIGHT) as (hidden, weight):
        assert (
            tensor_parallel_lm_head_weight(
                weight, DeviceMesh((CPU(),), (1,), (TP,))
            )
            is weight
        )
        logits = _project(weight, hidden)

    assert logits.dtype == DType.bfloat16
    assert [str(dim) for dim in logits.shape] == ["rows", "32"]


def test_vocabulary_sharded_weight_leaves_replicated_logits() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), (TP,))
    with _trace(_HIDDEN, _WEIGHT) as (hidden, weight):
        sharded = tensor_parallel_lm_head_weight(weight, mesh)
        logits = _project(sharded, hidden.to(DeviceMapping.replicated(mesh)))

    assert sharded.placements == (Sharded(0),)
    assert logits.placements == (Replicated(),)
    assert logits.dtype == DType.bfloat16
    assert [str(dim) for dim in logits.shape] == ["rows", "32"]
