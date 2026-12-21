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
"""Block spec-decode adapters for a Muse Spark target and its DSpark draft.

The DSpark draft (``dspark_muse_spark``) embeds its block through the
target's table, so its proposer lives here, beside the target it reads. The
draft builds on this package's layers and so is not imported here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from max.graph import TensorValue, ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.ep import EPBuffers
from max.nn.ep import init as ep_init
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.lib.output_tail import LogitsHead, TapRecorder, unified_tail
from max.pipelines.lib.vlm_utils import F_merge_multimodal_embeddings
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    DraftSampler,
    block_kv_with_dispatch,
)
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
)
from max.pipelines.speculative.spec_target import Verified, require_tap
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .layers.residual_gate import MuseSparkResidualBoundary
from .model_config import MuseSparkConfig
from .modules import MuseSparkDecoder
from .muse_spark import MuseSparkTextModel, replicate

if TYPE_CHECKING:
    from max.pipelines.speculative.block_driver import BlockProposer
    from max.pipelines.speculative.config import SpeculativeConfig
    from max.pipelines.speculative.driver import SequentialBatch
    from max.pipelines.speculative.spec_adapters import VerifyFn

FULL_KV = "full_attention"
SLIDING_KV = "sliding_attention"


def _from_shards(values: Sequence[TensorValue], mesh: DeviceMesh) -> Tensor:
    """One replicated tensor from each device's copy."""
    return Tensor.from_shard_values(
        list(values), DeviceMapping.replicated(mesh)
    )


def _shards(value: Tensor) -> list[TensorValue]:
    return [TensorValue(shard) for shard in value.local_shards]


def _kv(values: Sequence[Any], mesh: DeviceMesh) -> PagedCacheValues:
    return PagedCacheValues.from_upstream(
        list(values), DeviceMapping.replicated(mesh)
    )


def _verify_and_tap(
    model: MuseSparkTextModel,
    target_layer_ids: Sequence[int],
    tokens: Tensor,
    kv_by_type: dict[str, PagedCacheValues],
    return_n_logits: Tensor,
    input_row_offsets: Tensor,
    image_embeddings: Tensor,
    image_token_indices: Tensor,
    ep: EPBuffers | None,
) -> tuple[Tensor, Tensor]:
    """Returns each request's last logits and every row's taps.

    The logits are the last ``return_n_logits`` rows' of each request; the
    taps are the outputs of ``target_layer_ids``, concatenated along the
    hidden axis. ``ep`` holds the exchange's buffers under expert
    parallelism.
    """
    tokens = replicate(tokens, model.mesh)
    input_row_offsets = replicate(input_row_offsets, model.mesh)
    h = model.embed_norm(model.embed_tokens(tokens))
    # The scatter indices address the merged window: on a fixed-width verify
    # step Mach moves them past the drafts of the rows ahead, it keeps images off
    # a per-row verify step, and the Python engine verifies no drafts on a step
    # with images.
    # A step without images scatters nothing.
    h = F_merge_multimodal_embeddings(
        h, image_embeddings.cast(h.dtype), image_token_indices
    )
    model.prepare_freq_cis(model.mesh)
    rec = TapRecorder(
        [
            TapSpec(
                tuple(target_layer_ids),
                rows=LogitRows.ALL,
                per_device=True,
            )
        ]
    )
    for idx, layer in enumerate(model.layers):
        h = layer(
            h,
            kv_by_type[model._layer_kv_key[idx]],
            input_row_offsets=input_row_offsets,
            ep=ep,
        )
        if idx in target_layer_ids and isinstance(h, MuseSparkResidualBoundary):
            h = h.join()
        h = rec(idx, h)

    tail = unified_tail(
        h,
        verify_rows(input_row_offsets, return_n_logits),
        rec,
        LogitsHead(norm=model.norm, project=model._head_logits),
    )
    (taps,) = tail.hidden_states
    return tail.logits, taps


class MuseSparkBlockTarget:
    """Verifies the merged anchor and drafts on both target caches."""

    def __init__(
        self,
        target: MuseSparkTextModel,
        target_layer_ids: Sequence[int],
    ) -> None:
        self.target = target
        self.target_layer_ids = tuple(target_layer_ids)
        self.mesh = target.mesh

    def __call__(
        self, batch: SequentialBatch | BlockBatch
    ) -> Verified[list[TensorValue]]:
        """Runs the target over ``batch``'s merged rows: logits and taps."""
        assert isinstance(batch, BlockBatch)
        ep = ep_init.flat_buffers(
            self.target.ep_config,
            [Tensor.from_graph_value(v) for v in batch.ep_inputs or ()],
            self.mesh,
        )
        logits, taps = _verify_and_tap(
            self.target,
            self.target_layer_ids,
            Tensor.from_graph_value(batch.merged_tokens),
            {
                FULL_KV: _kv(batch.kv_collections, self.mesh),
                SLIDING_KV: _kv(batch.passthrough_kv[SLIDING_KV], self.mesh),
            },
            Tensor.from_graph_value(batch.return_n_logits),
            _from_shards(batch.merged_offsets_per_dev, self.mesh),
            _from_shards(batch.vision_embeddings, self.mesh),
            _from_shards(batch.vision_scatter_indices, self.mesh),
            ep,
        )
        return Verified(logits=TensorValue(logits), hidden=_shards(taps))


class MuseSparkDSparkProposer:
    """The drafter's block: the target's embedding, the drafter's head.

    Every slot drafts, the anchor's included (``sample_from_anchor``).
    """

    samples_from_anchor = True
    supports_zero_draft_rows = False

    def __init__(
        self,
        draft: Any,
        target: MuseSparkTextModel,
        *,
        num_drafts: int,
    ) -> None:
        self.draft = draft
        self.target = target
        self.mesh = target.mesh
        self.block_size = draft.config.spec.block_size
        self.mask_token_id = draft.config.spec.mask_token_id
        self.num_drafts = num_drafts

    def materialize(
        self,
        batch: BlockBatch,
        target_hidden: list[TensorValue],
        ctx_kv: list[Any],
    ) -> None:
        """Writes the drafter's context KV from the target's taps."""
        # Every merged row is written, rejected drafts' included: the cache
        # advances by the committed rows only, so the next step's context
        # overwrites the rest.
        self.draft.prepare_freq_cis(self.mesh)
        self.draft.materialize(
            _from_shards(target_hidden, self.mesh),
            _kv(ctx_kv, self.mesh),
            _from_shards(batch.merged_offsets_per_dev, self.mesh),
        )

    def embed_block(
        self, batch: BlockBatch, block_ids: TensorValue
    ) -> list[TensorValue]:
        """Embeds ``block_ids`` with the target's embedding, per device."""
        ids = replicate(Tensor.from_graph_value(block_ids), self.mesh)
        return _shards(self.target.embed_tokens(ids))

    def forward_block(
        self,
        batch: BlockBatch,
        embeds: list[TensorValue],
        offsets: list[TensorValue],
        block_kv: list[Any],
    ) -> list[TensorValue]:
        """Runs the drafter over the embedded block, per device."""
        hidden = self.draft(
            _from_shards(embeds, self.mesh),
            _kv(block_kv_with_dispatch(block_kv, self.block_size), self.mesh),
            _from_shards(offsets, self.mesh),
        )
        return _shards(hidden)

    def head(
        self,
        batch: BlockBatch,
        block_hs: list[TensorValue],
        accepted: Accepted,
        sampler: DraftSampler,
    ) -> TensorValue:
        """Samples the block's drafts from the drafter's logits."""
        hidden = _from_shards(block_hs, self.mesh)
        base = self.draft.lm_head(hidden)
        base = base.reshape([-1, self.block_size, int(base.shape[-1])])
        # Sequential: each slot's bias reads the token drawn before it, the
        # anchor's for the first.
        previous = accepted.next_tokens
        sampled = []
        for step in range(self.num_drafts):
            logits = self.draft.slot_logits(
                base[:, step, :],
                self.draft.markov_embed(
                    replicate(Tensor.from_graph_value(previous), self.mesh)
                ),
            )
            previous = sampler.sample_next(_shards(logits)[0], step)
            sampled.append(ops.unsqueeze(previous, axis=1))
        return ops.concat(sampled, axis=1)


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> VerifyFn:
    """Returns the verify on both target caches, tapping the draft's layers."""
    del draft_config
    assert isinstance(target, MuseSparkDecoder)
    assert isinstance(target_config, MuseSparkConfig)
    require_tap(
        tap,
        layers=tuple(target_config.target_layer_ids),
        final_norm=False,
        per_device=True,
        message=(
            "A Muse Spark target verifies only for a block drafter, which"
            " reads selected layers."
        ),
    )
    return MuseSparkBlockTarget(
        target.model.language_model,
        target_config.target_layer_ids,
    )


def ep_input_tree(target: Any) -> object | None:
    """Returns the group that names the EP buffers past the graph's tail."""
    assert isinstance(target, MuseSparkDecoder)
    config = target.model.ep_config
    return None if config is None else ep_init.payload_types(config)


def block_proposer(
    verify: VerifyFn,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> BlockProposer[list[TensorValue], list[TensorValue]]:
    """Returns the DSpark proposer, which embeds through the target."""
    del draft_config
    assert isinstance(verify, MuseSparkBlockTarget)
    return MuseSparkDSparkProposer(
        draft, verify.target, num_drafts=speculative.draft_width
    )


ADAPTER = TargetAdapter(
    primary_kv=FULL_KV,
    verify=verify,
    ep_input_tree=ep_input_tree,
    # Mach's Muse Spark DSpark graph takes no ``in_thinking_phase``.
    relaxed_thinking_acceptance=False,
    block_proposer=block_proposer,
)
