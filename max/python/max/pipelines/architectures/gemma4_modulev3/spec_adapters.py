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

The MTP assistant reads the last normalized layer. DFlash reads selected
layer outputs on one device.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.speculative._tensor_compat import as_graph_values, as_tensors
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.dflash import (
    DFlashModuleV3Target,
    dflash_block_proposer,
)
from max.pipelines.speculative.draft_prefix import (
    merged_offsets_on_mesh,
    verify_rows,
)
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import (
    STAGE_BOUNDARY,
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import (
    NORMALIZED_FINAL_TAP,
    Verified,
    require_tap,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping

from .gemma4 import Gemma4TextModel
from .modules import Gemma4Decoder

if TYPE_CHECKING:
    from max.pipelines.speculative.spec_adapters import VerifyFn

_SLIDING_KV = "sliding_attention"

_FULL_KV = "full_attention"

_METHODS = frozenset({"mtp", "dflash"})


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify of a ModuleV3 Gemma 4 language model.

    Raises:
        ValueError: If the target wasn't built to return draft features.
    """
    del target_config, draft_config
    # The registered decoder wraps the language model this calls.
    if isinstance(target, Gemma4Decoder):
        target = target.model.language_model
    assert isinstance(target, Gemma4TextModel)
    message = (
        "A ModuleV3 Gemma 4 target verifies only drafts that read selected"
        " layers or its last normalized layer, every row on every device."
    )
    if len(target.taps) != 1:
        raise ValueError(
            "A ModuleV3 Gemma 4 target verifies one hidden-state tap, not"
            f" {len(target.taps)}."
        )
    built = target.taps[0]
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

    def on_batch(batch: SequentialBatch | BlockBatch) -> Verified[Any]:
        return as_graph_values(_verify(target, as_tensors(batch)))

    # DFlash scores through the target's embedding and projection, including
    # when the checkpoint ties them and has no lm_head module to share.
    if tap != NORMALIZED_FINAL_TAP:
        return DFlashModuleV3Target(
            on_batch, target.embed_tokens, target._compute_logits
        )
    return on_batch


def _verify(
    target: Gemma4TextModel,
    batch: SequentialBatch[Tensor, Tensor, Tensor]
    | BlockBatch[Tensor, Tensor, Tensor],
) -> Verified[list[Tensor], Tensor]:
    replicated = DeviceMapping.replicated(target.mesh)
    if isinstance(batch, BlockBatch):
        # BlockBatch.passthrough_kv also admits recurrent leaves; Gemma's
        # hybrid caches are paged KV only.
        sliding = cast(
            Sequence[KVCacheInputsPerDevice[Tensor, Tensor]],
            batch.passthrough_kv[_SLIDING_KV],
        )
        full = batch.kv_collections
    else:
        sliding = batch.kv_collections
        full = batch.passthrough_kv[_FULL_KV]
    # The scatter indices address the merged window: on a fixed-width verify
    # step Mach moves them past the drafts of the rows ahead, it keeps images off
    # a per-row verify step, and the Python engine verifies no drafts on a step
    # with images.
    # A graph without image inputs merges none.
    offsets = merged_offsets_on_mesh(batch.merged_offsets_per_dev, target.mesh)
    outputs = target(
        batch.merged_tokens,
        PagedCacheValues.from_upstream(sliding, replicated),
        PagedCacheValues.from_upstream(full, replicated),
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
        # A later pipeline stage starts from the previous stage's hidden
        # states over the merged window instead of embedding its tokens.
        boundary=batch.extra.get(STAGE_BOUNDARY),
    )
    assert isinstance(outputs, TailOutputs)
    assert outputs.logits is not None
    assert outputs.hidden_states
    if isinstance(batch, BlockBatch):
        return Verified(
            logits=outputs.logits,
            hidden=list(outputs.hidden_states),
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
    """Checks that the target can return the draft's features."""
    del structured_output
    if speculative.speculative_method not in _METHODS:
        raise ValueError(
            "A ModuleV3 Gemma 4 target supports MTP and DFlash,"
            " got --speculative-method"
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


# DFlash writes context at the full cache's pre-verify length.
_BASE = TargetAdapter(
    primary_kv=_FULL_KV,
    verify=verify,
    check=_check,
    takes_vision_inputs=_takes_vision_inputs,
    served_spec_methods=_METHODS,
    # The assistant reads the final hidden states, the embedding, and the last
    # sliding and full layers' caches, all of which the last stage holds.
    speculates_on_last_stage=True,
)

ADAPTER = replace(
    _BASE,
    by_method={
        "dflash": replace(_BASE, block_proposer=dflash_block_proposer),
        "mtp": replace(
            _BASE,
            primary_kv=_SLIDING_KV,
            verify_takes_prefill_rows=always_takes_prefill_rows,
            per_row_verify_methods=frozenset({"mtp"}),
            per_row_verify_layout_error=_per_row_layout_error,
        ),
    },
)
