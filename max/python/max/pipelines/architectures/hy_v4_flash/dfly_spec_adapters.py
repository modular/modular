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
"""How spec decoding calls Hy4-flash, and how its DFly drafter proposes.

DFly is the target's one speculative method, and the adapter lives in the
target's package, beside the drafter whose graph it builds.

The verify runs the target over the merged window and returns every merged
row's final normalized hidden state and the selections of the target layers
the drafter reads. After the accept, the block picks each request's last
committed row, which is the state the drafter conditions on. The block then
runs at the committed length, in the target's DSA latent leaf, and a
sequential head draws each draft through the target's head.

The driver runs on graph values; the target and the drafter are ModuleV3, on
one mesh. Each method wraps what it reads as ``Tensor`` values and returns
graph values on the first device.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from max import functional as F
from max import tree
from max.driver import Buffer, Device
from max.graph import BufferType, BufferValue, TensorType, TensorValue, Value
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    RecurrentStateInputsPerDevice,
)
from max.nn.kv_cache import PagedCacheValues as GraphPagedCacheValues
from max.nn.legacy.graph_groups import BatchContext
from max.nn.outputs import TapSpec
from max.pipelines.context import TextContext
from max.pipelines.lib.registration_runtime import ConstantInputs
from max.pipelines.speculative._tensor_compat import (
    as_graph_values,
    as_tensors,
)
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    DraftSampler,
    block_kv_with_dispatch,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.pipelines.speculative.dfly import (
    DFlyProposer,
    serial_corrected_head,
    source_rows,
)
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.driver import SequentialBatch
from max.pipelines.speculative.spec_adapters.target_adapter import (
    TargetAdapter,
    always_takes_prefill_rows,
)
from max.pipelines.speculative.spec_target import (
    TapBlockTarget,
    TrunkRun,
    Verified,
    require_tap,
)
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh

from .decoder import HYV4FlashDecoder
from .dfly import DSA_LATENT, HYV4FlashDFly, HYV4FlashDFlyConfig
from .engram_inputs import HYV4FlashEngramLookback, lookback_type
from .hy_v4_flash import HYV4FlashTextModel
from .layers.indexer import IndexCaches
from .model_config import HYV4FlashConfig

__all__ = ["ADAPTER", "HYV4FlashBlockTarget", "HYV4FlashDFlyProposer"]

_SWA_LATENT = "swa_latent"
_INDEX_TOKEN_KEY = "index_token_key"
_INDEX_POOL = "index_pool"

_BLOCK_ROWS = "dfly_block_rows"

_LOOKBACK = "engram_lookback"
_TABLES = "engram_tables"
"""Keys of a driver batch's ``extra``: the trailing Engram inputs."""


@dataclass(frozen=True)
class FlashTaps:
    """What the drafter reads off the verify, for every merged row."""

    hidden: Tensor
    """``[rows, hidden]`` final normalized hidden states."""
    selections: list[Tensor]
    """Per draft layer, its target layer's ``[rows, index_topk]``
    selection."""


def _on_mesh(value: Tensor, mesh: DeviceMesh) -> Tensor:
    """Copies a first-device tensor to every device of ``mesh``."""
    if mesh.num_devices > 1:
        return F.distributed_broadcast(value, mesh)
    return value.to(mesh)


def _replicated(values: Sequence[Any], mesh: DeviceMesh) -> Tensor:
    """Wraps the driver's per-device copies of one tensor."""
    return Tensor.from_shard_values(
        as_tensors(list(values)), DeviceMapping.replicated(mesh)
    )


def _cache(
    records: Sequence[
        GraphPagedCacheValues
        | RecurrentStateInputsPerDevice[TensorValue, BufferValue]
    ],
    mesh: DeviceMesh,
) -> PagedCacheValues:
    # The passthrough field's union is wider than the paged leaves this
    # adapter stores; each leaf it reads must be a paged-cache record.
    paged: list[GraphPagedCacheValues] = []
    for record in records:
        assert isinstance(record, KVCacheInputsPerDevice)
        paged.append(record)
    return PagedCacheValues.from_upstream(paged, DeviceMapping.replicated(mesh))


def _first_device(t: Tensor) -> TensorValue:
    """The graph value of a tensor's first-device copy.

    The head allgathers the logits, so a tensor-parallel model hands back one
    copy per device, which ``as_graph_values`` refuses.
    """
    value: TensorValue = as_graph_values(
        t.local_shards[0] if t.is_distributed else t
    )
    return value


class HYV4FlashBlockTarget(
    TapBlockTarget[
        FlashTaps,
        SequentialBatch | BlockBatch,
        Tensor,
        TrunkRun[Tensor, Tensor, list[Tensor]],
    ]
):
    """Verifies the drafts with the Hy4-flash text model.

    Args:
        model: The target's text model.
        index_layers: The target layers whose selections the drafter reads,
            in draft layer order.
    """

    # The attention blocks take the batch's context length.
    takes_distributed_inputs = True

    def __init__(
        self, model: HYV4FlashTextModel, index_layers: Sequence[int]
    ) -> None:
        self.model = model
        self.index_layers = tuple(index_layers)

    def __call__(
        self, batch: SequentialBatch | BlockBatch
    ) -> Verified[FlashTaps]:
        """Runs the target over the merged window."""
        assert isinstance(batch, BlockBatch)
        run = self.run_trunk(batch)
        model = self.model
        hidden = model.head(run.stream)
        n = as_tensors(batch.return_n_logits)
        indices = verify_rows(run.pre, n, broadcast_range=True)
        rows = F.gather(hidden, indices, axis=0)
        return Verified(
            logits=_first_device(model.logits(rows)),
            hidden=self.hidden_payload(hidden, run),
        )

    def run_trunk(
        self, batch: SequentialBatch | BlockBatch
    ) -> TrunkRun[Tensor, Tensor, list[Tensor]]:
        """Runs the target once; returns its stream and its selections."""
        assert isinstance(batch, BlockBatch)
        model = self.model
        mesh = model.embed_tokens.weight.mesh
        tokens = _on_mesh(as_tensors(batch.merged_tokens), mesh)
        offsets = _replicated(batch.merged_offsets_per_dev, mesh)
        streams, selections = model.streams(
            tokens,
            offsets,
            as_tensors(batch.batch_context_lengths[0]),
            _cache(batch.kv_collections, mesh),
            _cache(batch.passthrough_kv[_SWA_LATENT], mesh),
            IndexCaches(
                token_key=_cache(batch.passthrough_kv[_INDEX_TOKEN_KEY], mesh),
                pool=_cache(batch.passthrough_kv[_INDEX_POOL], mesh),
            ),
            _on_mesh(as_tensors(batch.extra[_LOOKBACK]), mesh),
            as_tensors(list(batch.extra[_TABLES])),
        )
        return TrunkRun(
            stream=streams,
            pre=offsets,
            taps=[selections[layer] for layer in self.index_layers],
        )

    def hidden_payload(
        self,
        hidden: Tensor,
        run: TrunkRun[Tensor, Tensor, list[Tensor]],
    ) -> FlashTaps:
        """Names the taps the block reads: the hidden states and selections."""
        assert run.taps is not None
        return FlashTaps(hidden=hidden, selections=run.taps)


class HYV4FlashDFlyProposer(DFlyProposer[HYV4FlashDFly, HYV4FlashTextModel]):
    """Drafts a block with DFly, on the target's state and caches.

    The block is the committed token then mask tokens. Slot 0 drafts
    nothing: the head draws slot ``s + 1``'s token from its hidden state,
    corrected by the token drawn before it.

    The base owns the taps-as-state contract; the drafter call and the
    correction stay this model's.
    """

    def __init__(
        self, draft: HYV4FlashDFly, target: HYV4FlashTextModel
    ) -> None:
        super().__init__(draft, target)
        self.mesh = target.embed_tokens.weight.mesh

    def embed_block(
        self, batch: BlockBatch, block_ids: TensorValue
    ) -> list[TensorValue]:
        """Hands the ids through; :meth:`forward_block` embeds them."""
        del batch
        return [block_ids]

    def forward_block(
        self,
        batch: BlockBatch,
        embeds: list[TensorValue],
        offsets: list[TensorValue],
        block_kv: list[GraphPagedCacheValues],
        state: object = None,
    ) -> Tensor:
        """Runs the drafter over the block, at the committed length.

        ``block_kv``'s cache length is each request's anchor, past the
        tokens this step commits. ``state`` is the verify's taps, as the
        base's ``materialize`` returned them.
        """
        assert isinstance(state, FlashTaps)
        source = _on_mesh(
            source_rows(
                as_tensors(batch.merged_offsets),
                as_tensors(block_kv[0].cache_lengths),
                as_tensors(batch.kv_collections[0].cache_lengths),
            ),
            self.mesh,
        )
        hidden = F.gather(state.hidden, source, axis=0)
        history = [F.gather(s, source, axis=0) for s in state.selections]
        ids = _on_mesh(as_tensors(embeds[0]), self.mesh)
        # A named row count, since the drafter's layers run as a subgraph,
        # whose signature takes no dim expression.
        block_embeds = F.rebind(
            self.target.embed_tokens(ids),
            [_BLOCK_ROWS, self.draft.config.hidden_size],
        )
        return self.draft(
            block_embeds,
            hidden,
            history,
            _cache(
                block_kv_with_dispatch(block_kv, self.block_size), self.mesh
            ),
            self.target.dsa_freqs_cis(),
            _replicated(offsets, self.mesh),
            as_tensors(batch.batch_context_lengths[0]),
        )

    def head(
        self,
        batch: BlockBatch,
        block_hs: Tensor,
        accepted: Accepted,
        sampler: DraftSampler,
        state: object = None,
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        """Draws each draft from the slot after it, one slot at a time."""
        del batch, state
        return serial_corrected_head(
            block_hs=block_hs,
            accepted=accepted,
            sampler=sampler,
            correct=self.draft.hidden_correction.correct,
            embed=lambda ids: self.target.embed_tokens(
                _on_mesh(as_tensors(ids), self.mesh)
            ),
            logits=lambda h: _first_device(self.target.logits(h)),
            block_size=self.block_size,
        )


def verify(
    target: Any,
    target_config: Any,
    tap: TapSpec,
    draft_config: Any,
) -> HYV4FlashBlockTarget:
    """Returns the verify of a Hy4-flash target for its DFly drafter."""
    del target_config
    assert isinstance(target, HYV4FlashDecoder)
    assert isinstance(draft_config, HYV4FlashDFlyConfig)
    require_tap(
        tap,
        layers=tuple(draft_config.target_index_layers),
        final_norm=False,
        per_device=True,
        message=(
            "A Hy4-flash target verifies only for a block drafter, which"
            " reads its index layers."
        ),
    )
    return HYV4FlashBlockTarget(
        target.language_model, draft_config.target_index_layers
    )


def block_proposer(
    verify: Any,
    draft: Any,
    draft_config: Any,
    speculative: SpeculativeConfig,
) -> HYV4FlashDFlyProposer:
    """Returns the DFly proposer, on the verify's target."""
    del draft_config, speculative
    assert isinstance(verify, HYV4FlashBlockTarget)
    assert isinstance(draft, HYV4FlashDFly)
    return HYV4FlashDFlyProposer(draft, verify.model)


def _tables(config: HYV4FlashConfig) -> ConstantInputs:
    """The Engram tables, as the target's decoder declares them."""
    assert config.static_constants is not None
    return config.static_constants


def trailing_input_types(
    target_config: Any,
) -> list[TensorType | BufferType]:
    """Returns the Engram lookback, then the Engram tables."""
    assert isinstance(target_config, HYV4FlashConfig)
    return tree.leaves(trailing_input_tree(target_config))


def trailing_input_tree(target_config: Any) -> Mapping[str, object]:
    """Names the trailing inputs as the decoder's state and constants.

    Ordered, since a plain dict flattens in key order and would name the
    lookback as a table.
    """
    assert isinstance(target_config, HYV4FlashConfig)
    return OrderedDict(
        [
            (
                "state",
                BatchContext(lookback_tokens=lookback_type(target_config)),
            ),
            ("constants", _tables(target_config).input_types),
        ]
    )


def trailing_buffers(
    target_config: Any,
    contexts: Sequence[TextContext],
    devices: Sequence[Device],
) -> list[Buffer]:
    """Returns a batch's Engram lookback, then the pinned Engram tables."""
    assert isinstance(target_config, HYV4FlashConfig)
    store = HYV4FlashEngramLookback(
        target_config, max_batch_size=len(contexts), devices=devices
    )
    return [
        *tree.leaves(store.prepare(contexts)),
        *tree.leaves(_tables(target_config).buffers),
    ]


def extra(target_config: Any, trailing: Sequence[Value[Any]]) -> dict[str, Any]:
    """Returns the Engram lookback and tables, as the verify reads them."""
    del target_config
    lookback, *tables = trailing
    return {
        _LOOKBACK: lookback.tensor,
        _TABLES: [table.tensor for table in tables],
    }


ADAPTER = TargetAdapter(
    primary_kv=DSA_LATENT,
    verify=verify,
    block_proposer=block_proposer,
    # Accepts strictly in thinking too, as vLLM's DFly does.
    relaxed_thinking_acceptance=False,
    trailing_input_types=trailing_input_types,
    trailing_input_tree=trailing_input_tree,
    trailing_buffers=trailing_buffers,
    extra=extra,
    verify_takes_prefill_rows=always_takes_prefill_rows,
)
