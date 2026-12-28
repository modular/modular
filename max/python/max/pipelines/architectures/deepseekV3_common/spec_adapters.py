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
"""DeepseekV3's call, tensor- or data-parallel with expert-parallel MoE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from max.graph import TensorValue
from max.nn.legacy.layer import Module
from max.nn.legacy.outputs import ReturnHiddenStates, legacy_modes
from max.nn.legacy.transformer.transformer import captures_by_device
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import DistributedVerify, Verified

if TYPE_CHECKING:
    from max.pipelines.speculative.spec_adapters import VerifyFn

PRIMARY_KV = ""


def ep_input_tree(target: Any) -> object | None:
    """Returns the group that names the target's EP inputs, if EP is on."""
    if target.ep_manager is None:
        return None
    return target.ep_manager.input_tree()


def verify(
    target: Module,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a DeepseekV3 target, on every device.

    Raises:
        ValueError: If the target wasn't built to return its normalized
            hidden states or the layers an EAGLE3 draft names, which only
            the one-token-per-step drafts read, or it serves data-parallel
            replicas.
    """
    del draft_config
    if target_config.data_parallel_degree > 1:
        raise ValueError(
            "A DeepseekV3 target speculates only with data_parallel_degree=1:"
            " under data parallelism the speculative driver judges each"
            " replica's drafts on its own device, from logits this target"
            " joins onto device 0."
        )
    _, hidden_states = legacy_modes(LogitRows.VERIFY, (tap,))
    if hidden_states not in (
        ReturnHiddenStates.ALL_NORMALIZED,
        ReturnHiddenStates.SELECTED_LAYERS,
    ):
        raise ValueError(
            "A DeepseekV3 target verifies only for drafts that read its"
            " normalized hidden states or selected layers. Got"
            f" {hidden_states.value}."
        )
    return DistributedVerify(_verify, target, hidden_states)


def _verify(
    target: Module,
    hidden_states: ReturnHiddenStates,
    batch: SequentialBatch | BlockBatch,
) -> Verified[list[TensorValue] | list[list[TensorValue]]]:
    assert isinstance(batch, SequentialBatch)
    outputs = target(
        batch.merged_tokens,
        batch.signal_buffers,
        batch.kv_collections,
        batch.return_n_logits,
        batch.merged_offsets_per_dev,
        batch.dist.host_merged_offsets,
        batch.dist.data_parallel_splits,
        batch.batch_context_lengths,
        batch.ep_inputs,
    )
    if hidden_states == ReturnHiddenStates.SELECTED_LAYERS:
        return Verified(
            logits=outputs.logits["logits"],
            hidden=captures_by_device(
                list(outputs.hidden_states.tensors()), batch.n_devs
            ),
        )
    return Verified(
        logits=outputs.logits["logits"],
        hidden=list(outputs.hidden_states.tensors())[: batch.n_devs],
    )


ADAPTER = TargetAdapter(
    primary_kv=PRIMARY_KV,
    verify=verify,
    ep_input_tree=ep_input_tree,
    verify_takes_prefill_rows=always_takes_prefill_rows,
)
