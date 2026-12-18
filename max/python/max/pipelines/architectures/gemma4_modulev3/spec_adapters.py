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
"""The ModuleV3 Gemma 4 language model's call.

Only the MTP assistant drafts for it. The assistant cross-attends into the
target's sliding-window cache on every device the target spans.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.outputs import TapSpec
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.draft_prefix import (
    merged_offsets_on_mesh,
    verify_rows,
)
from max.pipelines.speculative.driver import (
    SequentialBatch,
    tensor_compat_verify,
)
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import (
    NORMALIZED_FINAL_TAP,
    Verified,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping

from .gemma4 import Gemma4TextModel
from .modules import Gemma4Decoder

if TYPE_CHECKING:
    from max.pipelines.speculative.spec_adapters import VerifyFn

_SLIDING_KV = "sliding_attention"

_FULL_KV = "full_attention"

_METHODS = frozenset({"mtp"})


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a ModuleV3 Gemma 4 language model.

    Raises:
        ValueError: If the target wasn't built to return the last normalized
            layer the MTP assistant reads.
    """
    del target_config, draft_config
    if tap != NORMALIZED_FINAL_TAP:
        raise ValueError(
            "A ModuleV3 Gemma 4 target verifies only for a draft that reads"
            f" its last normalized layer. Got {tap}."
        )
    # The registered decoder wraps the language model this calls.
    if isinstance(target, Gemma4Decoder):
        target = target.model.language_model
    assert isinstance(target, Gemma4TextModel)
    on_tensors = tensor_compat_verify(partial(_verify, target))

    def on_batch(batch: SequentialBatch | BlockBatch) -> Verified[Any]:
        # Only the MTP assistant drafts for this target, a token a step.
        assert isinstance(batch, SequentialBatch)
        return on_tensors(batch)

    return on_batch


def _verify(
    target: Gemma4TextModel, batch: SequentialBatch[Tensor, Tensor, Tensor]
) -> Verified[list[Tensor], Tensor]:
    replicated = DeviceMapping.replicated(target.mesh)
    # The scatter indices address the merged window: on a fixed-width verify
    # step Mach moves them past the drafts of the rows ahead, it keeps images off
    # a per-row verify step, and the Python engine verifies no drafts on a step
    # with images.
    # A graph without image inputs merges none.
    offsets = merged_offsets_on_mesh(batch.merged_offsets_per_dev, target.mesh)
    outputs = target(
        batch.merged_tokens,
        PagedCacheValues.from_upstream(batch.kv_collections, replicated),
        PagedCacheValues.from_upstream(
            batch.passthrough_kv[_FULL_KV], replicated
        ),
        verify_rows(
            offsets,
            batch.return_n_logits,
            lengths=(
                as_tensors(batch.verify_lengths)
                if batch.verify_lengths is not None
                else None
            ),
            mesh=target.mesh,
            broadcast_range=True,
        ),
        offsets,
        batch.vision_embeddings[0] if batch.vision_embeddings else None,
        (
            batch.vision_scatter_indices[0]
            if batch.vision_scatter_indices
            else None
        ),
    )
    # The draft reads the last normalized layer per device.
    (hidden,) = outputs.hidden_states
    return Verified(logits=outputs.logits, hidden=list(hidden.local_shards))


def _takes_vision_inputs(target_config: Any) -> bool:
    """Returns whether the target takes image inputs.

    It takes them only with a vision tower, as the registered decoder does.
    """
    return target_config.vision_config is not None


def _check(speculative: SpeculativeConfig, structured_output: bool) -> None:
    """Refuses every method but MTP."""
    del structured_output
    if speculative.speculative_method not in _METHODS:
        raise ValueError(
            "A ModuleV3 Gemma 4 target speculates only with its MTP"
            f" assistant, got --speculative-method"
            f" {speculative.speculative_method!r}."
        )


def _per_row_layout_error(
    data_parallel_degree: int,
    hisparse: bool,
    decode_context_parallel_degree: int,
    n_devices: int,
) -> str | None:
    """Returns why a layout cannot serve the per-row MTP verify.

    The prefix gather reads span ends, which DP>1 would part from live
    ends, so only a TP-only layout serves it.
    """
    del n_devices
    if (
        data_parallel_degree == 1
        and not hisparse
        and decode_context_parallel_degree <= 1
    ):
        return None
    return (
        "per-row verify is checked on the TP-only layout alone: "
        "--data-parallel-degree 1, no --hisparse, "
        "--decode-context-parallel-degree 1"
    )


ADAPTER = TargetAdapter(
    primary_kv=_SLIDING_KV,
    verify=verify,
    check=_check,
    takes_vision_inputs=_takes_vision_inputs,
    # Prompt chunks run as ragged rows through the target verify forward
    # alongside decode rows' draft tokens; the shared tail gathers each
    # row's verify rows.
    verify_takes_prefill_rows=always_takes_prefill_rows,
    per_row_verify_methods=_METHODS,
    per_row_verify_layout_error=_per_row_layout_error,
    served_spec_methods=_METHODS,
)
