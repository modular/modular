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
"""The ModuleV3 Llama 3 verify hands each draft type its hidden state."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, NonCallableMock

from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, TensorValue
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.llama3_modulev3 import spec_adapters
from max.pipelines.architectures.llama3_modulev3.llama3 import Llama3Decoder
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.driver import SequentialBatch
from max.tensor import Tensor
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.tensor import realization_context


def _verified_hidden(
    batch_type: type, tap: TapSpec
) -> tuple[object, TensorValue]:
    offs = TensorType(DType.uint32, ["batch"], device=DeviceRef.CPU())
    count = TensorType(DType.int64, [1], device=DeviceRef.CPU())
    hidden_rows = TensorType(
        DType.float32, ["hidden_rows", 8], device=DeviceRef.CPU()
    )
    logits_cols = TensorType(
        DType.float32, ["logits_rows", 4], device=DeviceRef.CPU()
    )
    graph = Graph("verify", input_types=[offs, count, hidden_rows, logits_cols])
    with GraphRealizationContext(graph) as ctx, realization_context(ctx):
        offsets = graph.inputs[0].tensor
        n = graph.inputs[1].tensor
        hidden_value = graph.inputs[2].tensor
        model = Mock(
            return_value=SimpleNamespace(
                # The logits' four columns must not pass for the hidden width.
                logits=Tensor.from_graph_value(graph.inputs[3].tensor),
                hidden_states=(Tensor.from_graph_value(hidden_value),),
            )
        )
        model.taps = (tap,)
        target = NonCallableMock(spec=Llama3Decoder)
        target.language_model = model
        batch = NonCallableMock(
            spec=batch_type,
            merged_tokens=hidden_value,
            merged_offsets=offsets,
            return_n_logits=n,
            kv_collections=[None],
        )
        verify = spec_adapters.verify(target, None, tap, None)
        return verify(batch).hidden, hidden_value


def test_each_draft_kind_gets_its_hidden_state() -> None:
    all_rows = TapSpec((1,), rows=LogitRows.ALL, per_device=True)
    # A block draft takes a list of one tensor.
    hidden, hidden_value = _verified_hidden(BlockBatch, all_rows)
    assert isinstance(hidden, list)
    assert len(hidden) == 1
    assert isinstance(hidden[0], TensorValue)
    assert int(hidden[0].shape[1]) == int(hidden_value.shape[1])

    # A sequential draft takes the tensor itself, normalized or not.
    for tap in (
        all_rows,
        TapSpec((-1,), final_norm=True, rows=LogitRows.ALL, per_device=True),
    ):
        hidden, hidden_value = _verified_hidden(SequentialBatch, tap)
        assert isinstance(hidden, TensorValue)
        assert int(hidden.shape[1]) == int(hidden_value.shape[1])
