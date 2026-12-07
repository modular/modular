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
"""The ModuleV3 Llama 3 language model's call, which Granite's targets take too.

It verifies on one device: :class:`~.llama3.Llama3Decoder` refuses the
variable logits and hidden states a target returns over data-parallel
replicas.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from max.graph import TensorValue
from max.nn.outputs import ReturnHiddenStates
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import TargetAdapter
from max.pipelines.speculative.spec_target import Verified
from max.tensor import Tensor

from .llama3 import Llama3Decoder, Llama3TextModel

if TYPE_CHECKING:
    from max.pipelines.speculative.spec_adapters import VerifyFn


def verify(
    target: Any,
    target_config: Any,
    hidden_states: ReturnHiddenStates,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a single-device ModuleV3 Llama 3 decoder."""
    del target_config, draft_config
    assert isinstance(target, Llama3Decoder)
    return partial(_verify, target.language_model, hidden_states)


def _verify(
    model: Llama3TextModel,
    hidden_states: ReturnHiddenStates,
    batch: SequentialBatch | BlockBatch,
) -> Verified[TensorValue | list[TensorValue]]:
    # The cache stays a record of graph values, as the traced decoder
    # hands its text model one.
    outputs = model(
        Tensor.from_graph_value(batch.merged_tokens),
        batch.kv_collections[0],
        Tensor.from_graph_value(batch.return_n_logits),
        Tensor.from_graph_value(batch.merged_offsets),
    )
    assert outputs.logits is not None
    assert outputs.hidden_states is not None
    logits = TensorValue(outputs.logits)
    hidden = TensorValue(outputs.hidden_states)
    # A block draft reads its captures per device, an EAGLE3 head one tensor.
    if hidden_states == ReturnHiddenStates.SELECTED_LAYERS and isinstance(
        batch, BlockBatch
    ):
        return Verified(logits=logits, hidden=[hidden])
    return Verified(logits=logits, hidden=hidden)


ADAPTER = TargetAdapter(verify=verify)
