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
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from max.graph import TensorValue
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.dflash import (
    DFlashModuleV3Target,
    dflash_block_proposer,
)
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import TargetAdapter
from max.pipelines.speculative.spec_target import Verified, require_tap
from max.tensor import Tensor

from .llama3 import Llama3Decoder, Llama3TextModel

if TYPE_CHECKING:
    from max.pipelines.speculative.spec_adapters import VerifyFn


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a single-device ModuleV3 Llama 3 decoder."""
    del target_config, draft_config
    assert isinstance(target, Llama3Decoder)
    model = target.language_model
    message = (
        "A ModuleV3 Llama 3 target verifies only drafts that read selected"
        " layers or its last normalized layer, every row on every device."
    )
    if len(model.taps) != 1:
        raise ValueError(
            "A ModuleV3 Llama 3 target verifies one hidden-state tap, not"
            f" {len(model.taps)}."
        )
    built = model.taps[0]
    if built.layers == (-1,):
        require_tap(
            built,
            layers=(-1,),
            final_norm=True,
            per_device=True,
            message=message,
        )
    elif (
        built.layers
        and -1 not in built.layers
        and all(a < b for a, b in pairwise(built.layers))
    ):
        if (
            built.final_norm
            or built.rows is not LogitRows.ALL
            or not built.per_device
        ):
            raise ValueError(f"{message} Got {built}.")
    else:
        raise ValueError(f"{message} Got {built}.")
    if tap != built:
        raise ValueError(
            f"{message} The target built {built}, but the draft asked for"
            f" {tap}."
        )
    return DFlashModuleV3Target(
        partial(_verify, model), model.embed, model.project_logits
    )


def _verify(
    model: Llama3TextModel,
    batch: SequentialBatch | BlockBatch,
) -> Verified[TensorValue | list[TensorValue]]:
    # The cache stays a record of graph values, as the traced decoder
    # hands its text model one.
    outputs = model(
        Tensor.from_graph_value(batch.merged_tokens),
        batch.kv_collections[0],
        verify_rows(
            Tensor.from_graph_value(batch.merged_offsets),
            Tensor.from_graph_value(batch.return_n_logits),
        ),
        Tensor.from_graph_value(batch.merged_offsets),
    )
    assert outputs.logits is not None
    assert outputs.hidden_states
    logits = TensorValue(outputs.logits)
    # A block draft reads its captures per device, an EAGLE3 head one tensor.
    if isinstance(batch, BlockBatch):
        return Verified(
            logits=logits,
            hidden=[TensorValue(t) for t in outputs.hidden_states],
        )
    (hidden,) = outputs.hidden_states
    return Verified(logits=logits, hidden=TensorValue(hidden))


ADAPTER = TargetAdapter(verify=verify, block_proposer=dflash_block_proposer)
