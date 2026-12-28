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
"""How spec decoding calls Hy4, and how its MTP layer proposes.

The driver speaks graph values and graph-API caches; the Hy4 target and draft
are ModuleV3. Each adapter wraps its inputs as ``Tensor``s, runs the module,
and hands graph values back.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from max import functional as F
from max.graph import DimLike, TensorValue
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import PagedCacheValues as GraphPagedCacheValues
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.lib.output_tail import TapRecorder, unified_tail
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.driver import (
    CarryDimNames,
    DecodeKVSwap,
    DraftCache,
    DraftStepInput,
    Proposed,
    ReuseSpec,
    SequentialBatch,
)
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
)
from max.pipelines.speculative.spec_target import (
    NORMALIZED_FINAL_TAP,
    Verified,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated

from .decoder import HYV4Decoder
from .hy_v4 import HYV4, HYV4TextModel
from .mtp import HYV4MultiTokenPredictor

__all__ = [
    "ADAPTER",
    "INDEXER_DRAFT_KV",
    "INDEXER_TARGET_KV",
    "HYV4MTPProposer",
    "HYV4Target",
]

PRIMARY_KV = "mla"
"""The target's KV leaf the driver dispatches over."""

INDEXER_TARGET_KV = "indexer"
"""Names the target's indexer K cache leaf in ``passthrough_kv``."""

INDEXER_DRAFT_KV = "draft_indexer"
"""Names the draft's indexer K cache leaf in ``passthrough_kv``."""


def _caches(
    mla: Sequence[GraphPagedCacheValues],
    indexer: Sequence[GraphPagedCacheValues],
    mapping: DeviceMapping,
) -> tuple[PagedCacheValues, PagedCacheValues]:
    return (
        PagedCacheValues.from_upstream(mla, mapping),
        PagedCacheValues.from_upstream(indexer, mapping),
    )


def _replicated(values: Sequence[TensorValue], mesh: DeviceMesh) -> Tensor:
    """Wraps the driver's per-device copies of one tensor."""
    return Tensor.from_shard_values(
        values, DeviceMapping(mesh, (Replicated(),))
    )


def _on_mesh(value: TensorValue, mesh: DeviceMesh) -> Tensor:
    """Copies a device-0 value to every device, as ``HYV4.forward`` does."""
    t = Tensor.from_graph_value(value)
    return F.distributed_broadcast(t, mesh) if mesh.num_devices > 1 else t


def _per_device(t: Tensor) -> list[TensorValue]:
    return [TensorValue(shard) for shard in t.local_shards]


def _first_device(t: Tensor) -> TensorValue:
    """Device 0's copy of a replicated tensor, where the driver samples."""
    return _per_device(t)[0]


def _batch_context_length(batch: SequentialBatch | BlockBatch) -> Tensor:
    """The host length the attention blocks take, a named input of the graph.

    The sparse MLA kernels, the only ones Hy4 builds, never read it.
    """
    return Tensor.from_graph_value(batch.batch_context_lengths[0])


class HYV4Target:
    """Runs the Hy4 target over the merged window.

    Returns the logits of the last ``return_n_logits`` positions per request,
    on the first device, and each device's copy of the final normalized
    hidden state of every position.
    """

    # The attention blocks take the batch's context length.
    takes_distributed_inputs = True

    def __init__(self, target: HYV4TextModel) -> None:
        self.target = target

    def verify(self, batch: SequentialBatch) -> Verified[list[TensorValue]]:
        """Runs the target over the batch to score the drafts."""
        mesh = self.target.embed_tokens.weight.mesh
        tokens = _on_mesh(batch.merged_tokens, mesh)
        offsets = _replicated(batch.merged_offsets_per_dev, mesh)
        mla, indexer = _caches(
            batch.kv_collections,
            batch.passthrough_kv[INDEXER_TARGET_KV],
            tokens.mapping,
        )
        hidden = self.target.head(
            self.target.streams(
                tokens, mla, indexer, offsets, _batch_context_length(batch)
            )
        )
        tail = unified_tail(
            hidden,
            verify_rows(
                offsets,
                Tensor.from_graph_value(batch.return_n_logits),
                broadcast_range=True,
            ),
            TapRecorder(()),
            self.target.logits_head(collapsed=True),
        )
        return Verified(
            logits=TensorValue(tail.logits), hidden=_per_device(hidden)
        )

    def __call__(
        self, batch: SequentialBatch | BlockBatch
    ) -> Verified[list[TensorValue]]:
        """Runs the target over the batch."""
        assert isinstance(batch, SequentialBatch)
        return self.verify(batch)


class HYV4MTPProposer:
    """The single Hy4 MTP layer, run once per draft step.

    Step 0 runs the draft's own indexer over the corrected window; steps
    1..K-1 reuse its top-k at each request's accepted position.
    """

    decode_swaps: tuple[DecodeKVSwap, ...] = (
        DecodeKVSwap.MAX_PROMPT_LENGTH_ONE,
        DecodeKVSwap.DRAFT_ATTENTION_DISPATCH_METADATA,
        DecodeKVSwap.DRAFT_MLA_NUM_PARTITIONS,
    )
    passthrough_decode_swaps: tuple[str, ...] = ()
    draft_cache = DraftCache.OWN
    split_prefix = "mtp"
    carry_dim_names = CarryDimNames()
    step_hidden_tap = TapSpec((-1,), rows=LogitRows.ALL, per_device=True)
    uses_thinking_phase = False
    supports_zero_draft_rows = False
    takes_distributed_inputs = True

    def __init__(
        self, draft: HYV4MultiTokenPredictor, target: HYV4TextModel
    ) -> None:
        self.draft = draft
        self.target = target
        self.hidden_dim: DimLike = int(draft.enorm.dim)
        self.reuse: ReuseSpec | None = ReuseSpec(
            dim=draft.self_attn.index_topk, split_prefix="mtp_topk"
        )

    def _predict(
        self,
        batch: SequentialBatch,
        tokens: TensorValue,
        hidden: Sequence[TensorValue],
        prev_topk_indices: Sequence[TensorValue] | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns the draft's hidden state, its top-k and its row offsets.

        ``hidden`` and ``prev_topk_indices`` hold one copy per device.
        """
        mesh = self.target.embed_tokens.weight.mesh
        token_ids = _on_mesh(tokens, mesh)
        offsets = _replicated(batch.query_offsets_per_dev, mesh)
        mla, indexer = _caches(
            batch.draft_kv_collections,
            batch.passthrough_kv[INDEXER_DRAFT_KV],
            token_ids.mapping,
        )
        out, topk = self.draft.predict(
            self.target.embed_tokens,
            token_ids,
            _replicated(hidden, mesh),
            mla,
            indexer,
            self.target.rope.freqs_cis.to(mesh),
            offsets,
            None
            if prev_topk_indices is None
            else _replicated(prev_topk_indices, mesh),
            _batch_context_length(batch),
        )
        return out, topk, offsets

    def prefill(
        self,
        batch: SequentialBatch,
        tokens: TensorValue,
        target_hidden: list[TensorValue],
    ) -> Proposed:
        """Runs the draft over the prompt's target hidden states."""
        out, topk, offsets = self._predict(batch, tokens, target_hidden, None)
        n = Tensor.from_graph_value(batch.return_n_logits)
        tail = unified_tail(
            out,
            verify_rows(
                offsets, n, name="draft_rows_flat", broadcast_range=True
            ),
            TapRecorder(()),
            self.target.logits_head(collapsed=True),
        )
        return Proposed(
            logits=TensorValue(tail.logits),
            hidden=_per_device(out),
            reuse=_per_device(topk),
        )

    def step(
        self, batch: SequentialBatch, draft_input: DraftStepInput, index: int
    ) -> Proposed:
        """Runs one draft step from the previous step's tokens."""
        del index
        out, _, _ = self._predict(
            batch, draft_input.tokens, draft_input.hidden, draft_input.reuse
        )
        return Proposed(
            logits=_first_device(self.target.logits(out)),
            hidden=_per_device(out),
        )


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> HYV4Target:
    """Returns the verify of a Hy4 module, on every device it spans.

    Raises:
        ValueError: If the target wasn't built to return the last normalized
            layer, one shard per device, which the MTP layer reads.
    """
    del target_config, draft_config
    if tap != NORMALIZED_FINAL_TAP:
        raise ValueError(
            "A Hy4 target verifies only for a draft that reads its last"
            f" normalized layer on every device. Got {tap}."
        )
    assert isinstance(target, (HYV4, HYV4Decoder))
    return HYV4Target(target.language_model)


def sequential_proposer(
    verify: Any,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> HYV4MTPProposer:
    """Returns the proposer of the MTP layer, on the verify's target."""
    del draft_config, speculative
    assert isinstance(verify, HYV4Target)
    assert isinstance(draft, HYV4MultiTokenPredictor)
    return HYV4MTPProposer(draft, verify.target)


ADAPTER = TargetAdapter(
    primary_kv=PRIMARY_KV,
    verify=verify,
    # Accepts strictly in thinking too, as its fused MTP graph did.
    relaxed_thinking_acceptance=False,
    sequential_proposer=sequential_proposer,
)
