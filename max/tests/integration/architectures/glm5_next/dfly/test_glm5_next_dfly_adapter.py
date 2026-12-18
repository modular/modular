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
"""The GLM-5.3-Flash DFly2 wiring's units, on synthetic fixtures.

The entry narrows the target's config to the drafter ``dfly.py``
defines; the adapter's proposer gathers the tap's captured selections
at each request's last committed row, builds the drafter's rows and
binds the correction's context. The source-row gather itself is the
shared suite's case (``test_dfly_shared.py``). The fixtures hand-build
the pool geometry and the config; no checkpoint is loaded.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from dfly_fixtures import (
    HEADS,
    HID,
    KV_LORA,
    NOPE,
    V_DIM,
    WIDTH,
    correction_config,
    correction_weights,
    target_config,
)
from dfly_test_helpers import run_graph
from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Dim, Graph, TensorType, ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import KVCacheParams
from max.nn.norm import RMSNorm
from max.nn.outputs import LogitRows, TapSpec
from max.nn.sequential import ModuleList
from max.pipelines.architectures.glm5_next import dfly, dfly_spec_adapters
from max.pipelines.architectures.glm5_next.dfly import (
    Glm5NextDFlyCorrection,
    Glm5NextDFlyDrafter,
    draft_config,
)
from max.pipelines.architectures.glm5_next.dfly_arch import (
    Glm5NextDFlyDraftArchConfig,
    glm5_next_dfly_draft_arch,
)
from max.pipelines.architectures.glm5_next.dfly_spec_adapters import (
    Glm5NextDFlyProposer,
)
from max.pipelines.architectures.glm5_next.glm5_next import Glm5NextTextModel
from max.pipelines.architectures.glm5_next.layers.decoder import (
    Glm5NextDecoderLayer,
)
from max.pipelines.architectures.glm5_next.spec_adapters import (
    Glm5NextDFlyTaps,
)
from max.pipelines.lib.output_tail import no_norm
from max.pipelines.lib.registration_dfly import NoOwnKvDraftConfig
from max.pipelines.speculative import SpeculativeConfig, spec_adapters
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
)
from max.tensor import Tensor, default_device
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated
from max.tensor.tensor import realization_context

_CPU = DeviceRef.CPU()

_DRAFT_TOKENS = 5


def test_the_dfly_entry_pairs_with_the_targets_cache_and_states() -> None:
    """The drafter reads the target's MLA cache, so it grows no cache of
    its own, and it takes the target's normalized states."""
    arch = glm5_next_dfly_draft_arch
    assert issubclass(Glm5NextDFlyDraftArchConfig, NoOwnKvDraftConfig)
    assert arch.draft is not None
    speculative = SpeculativeConfig(
        speculative_method="dfly", num_speculative_tokens=_DRAFT_TOKENS
    )
    assert arch.draft.target_hidden_states(speculative, None).tap == TapSpec(
        (-1,), final_norm=True, rows=LogitRows.ALL, per_device=True
    )


def test_the_dfly_method_refuses_synthetic_acceptance() -> None:
    """The dfly adapter keeps the trunk's check: synthetic acceptance
    would bypass the KDA state rollback's accepted-length plan."""
    speculative = SpeculativeConfig(
        speculative_method="dfly",
        num_speculative_tokens=_DRAFT_TOKENS,
        synthetic_acceptance_rate=0.5,
    )
    with pytest.raises(ValueError, match="KDA state rollback"):
        spec_adapters.check(
            "Glm5NextForConditionalGeneration_ModuleV3", speculative, False
        )


def test_the_fused_read_pads_the_latent_off_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off SM100 the sparse decode takes zero-padded operands, so the
    drafter's read pads its query and dummy latent and leaves
    ``nope_inputs`` off; every row passes its top-k length."""
    seen: dict[str, Any] = {}

    def record(**kwargs: Any) -> Tensor:
        seen.update(kwargs)
        q = kwargs["q"]
        return F.zeros(
            [q.shape[0], HEADS, V_DIM], dtype=q.dtype, device=q.mapping
        )

    monkeypatch.setattr(dfly, "mla_decode_graph", record)
    pad = 8
    with Graph(
        "dfly_fused_read_arm",
        input_types=[
            TensorType(DType.float32, [2, HEADS, NOPE], _CPU),
            TensorType(DType.int32, [2, 4], _CPU),
            TensorType(DType.uint32, [3], _CPU),
            TensorType(DType.uint32, [], _CPU),
            TensorType(DType.float32, [1, 1], _CPU),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx, default_device(_CPU.to_device()):
            ops.random.set_seed(0)
            config = correction_config(mla_latent_pad_to=KV_LORA + pad)
            correction = Glm5NextDFlyCorrection(config)
            for name, drawn in correction_weights(
                np.random.default_rng(0), config
            ).items():
                getattr(correction, name).weight = Tensor(
                    drawn, dtype=DType.float32
                )
            query, rows, offsets, layer_idx, freqs = (
                Tensor.from_graph_value(value.tensor) for value in graph.inputs
            )
            correction.read_context_fused(
                query,
                cast(
                    "PagedCacheValues",
                    SimpleNamespace(
                        attention_dispatch_metadata=object(),
                        mla_num_partitions=object(),
                    ),
                ),
                cast("KVCacheParams", None),
                layer_idx,
                freqs,
                offsets,
                rows,
            )
    assert seen["nope_inputs"] is False
    assert [int(d) for d in seen["q"].shape] == [2, HEADS, NOPE + pad]
    assert [int(d) for d in seen["kv"].shape] == [2, KV_LORA + pad]
    assert [int(d) for d in seen["sparse_topk_lengths"].shape] == [2]


class _RecordingDrafter:
    """Records what forward_block hands it and returns one argument."""

    def __init__(
        self, kv_layers: tuple[int, ...], out_index: int, source_layer: int
    ) -> None:
        self.kv_layers = kv_layers
        self.source_layer = source_layer
        self.context_layer = kv_layers[source_layer]
        self.width = WIDTH
        self.mask_token_id = 511
        self.index_topk = 8
        self.page_size = 4
        self.hidden_correction = SimpleNamespace()
        self._out_index = out_index

    def mtp_fusion(self, first: Tensor, source: Tensor) -> Tensor:
        del source
        return first

    def __call__(self, *args: Any) -> Any:
        return args[self._out_index]


def _stub_proposer(
    kv_layers: tuple[int, ...],
    out_index: int,
    freqs_cis: Tensor,
    source_layer: int = -1,
) -> Glm5NextDFlyProposer:
    """A proposer over a recording drafter, on a one-device CPU mesh."""
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    target = SimpleNamespace(
        mesh=mesh,
        config=SimpleNamespace(hidden_size=HID),
        rope=SimpleNamespace(freqs_cis=freqs_cis),
        embed_tokens=lambda ids: ids,
    )
    return Glm5NextDFlyProposer(
        cast(
            "Glm5NextDFlyDrafter",
            _RecordingDrafter(kv_layers, out_index, source_layer),
        ),
        cast("Glm5NextTextModel", target),
    )


@pytest.fixture(scope="module")
def forward_block_step() -> SimpleNamespace:
    """One traced forward_block step, with what it asked of the graph ops.

    The step is staged and never compiled, so the checks read the calls
    forward_block made and the shapes it produced.
    """
    batch = 2
    rows = batch * (1 + _DRAFT_TOKENS)
    calls = SimpleNamespace(source_rows=[], gathers=[], fulls=[])
    real_source_rows = dfly_spec_adapters.source_rows
    real_gather = F.gather
    real_full = F.full

    def spy_source_rows(*args: Any, **kwargs: Any) -> Tensor:
        result = real_source_rows(*args, **kwargs)
        calls.source_rows.append(result)
        return result

    def spy_gather(data: Tensor, indices: Tensor, **kwargs: Any) -> Tensor:
        calls.gathers.append(indices)
        return real_gather(data, indices, **kwargs)

    def spy_full(shape: list[Any], value: Any, **kwargs: Any) -> Tensor:
        calls.fulls.append((list(shape), value))
        return real_full(shape, value, **kwargs)

    with (
        pytest.MonkeyPatch.context() as patch,
        Graph(
            "dfly_forward_block",
            input_types=[
                TensorType(DType.float32, [batch * WIDTH, HID], _CPU),
                TensorType(DType.float32, [rows, HID], _CPU),
                TensorType(DType.uint32, [3], _CPU),
                TensorType(DType.uint32, [3], _CPU),
                TensorType(DType.uint32, [2], _CPU),
                TensorType(DType.uint32, [2], _CPU),
                TensorType(DType.int64, [2, 3], _CPU),
                TensorType(DType.int64, [1], _CPU),
                TensorType(DType.int64, [1], _CPU),
                TensorType(DType.int64, [1], _CPU),
                TensorType(DType.int64, [3], _CPU),
                BufferType(DType.float32, [4, 1, 4, 4, 1, KV_LORA], _CPU),
                TensorType(DType.float32, [1], _CPU),
                TensorType(DType.int32, [rows, 2], _CPU),
                TensorType(DType.int32, [rows, 2], _CPU),
                TensorType(DType.int32, [rows, 2], _CPU),
            ],
        ) as graph,
    ):
        patch.setattr(dfly_spec_adapters, "source_rows", spy_source_rows)
        patch.setattr(F, "gather", spy_gather)
        patch.setattr(F, "full", spy_full)
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx:
            block_kv = [
                PagedCacheValues(
                    kv_blocks=Tensor.from_graph_value(graph.inputs[11]),
                    cache_lengths=Tensor.from_graph_value(
                        graph.inputs[5].tensor
                    ),
                    lookup_table=Tensor.from_graph_value(
                        graph.inputs[6].tensor
                    ),
                    max_prompt_length=Tensor.from_graph_value(
                        graph.inputs[7].tensor
                    ),
                    max_cache_length=Tensor.from_graph_value(
                        graph.inputs[8].tensor
                    ),
                    page_stride=Tensor.from_graph_value(graph.inputs[9].tensor),
                    attention_dispatch_metadata=Tensor.from_graph_value(
                        graph.inputs[10].tensor
                    ),
                )
            ]
            proposer = _stub_proposer(
                (1, 2, 3),
                1,
                Tensor.from_graph_value(graph.inputs[12].tensor),
            )
            taps = Glm5NextDFlyTaps(
                hidden=[graph.inputs[1].tensor],
                selections=[[graph.inputs[i].tensor] for i in (13, 14, 15)],
            )
            state = proposer.materialize(
                cast("BlockBatch", SimpleNamespace()), taps, []
            )
            out = proposer.forward_block(
                cast(
                    "BlockBatch",
                    SimpleNamespace(
                        merged_offsets=graph.inputs[2].tensor,
                        kv_collections=[
                            SimpleNamespace(
                                cache_lengths=graph.inputs[4].tensor
                            )
                        ],
                    ),
                ),
                [graph.inputs[0].tensor],
                [graph.inputs[3].tensor],
                [kv.to_graph_values() for kv in block_kv],
                state,
            )
            assert state.rows is not None
            calls.selections = out
            calls.rows_shape = [int(d) for d in state.rows.shape]
    return calls


def test_forward_block_gathers_each_selection_at_the_committed_rows(
    forward_block_step: SimpleNamespace,
) -> None:
    """forward_block gathers every drafter layer's selection at the one
    set of committed rows ``source_rows`` names, one tensor per layer.

    Each selection reading its own indices, or the rows built twice,
    would put a request's selection at another request's last
    committed row. A stack of the layers would hand the drafter slices
    that can start off the 32-byte alignment its row math loads at.
    """
    (source,) = forward_block_step.source_rows
    # One gather per target selection, all at the same source rows.
    assert sum(index is source for index in forward_block_step.gathers) >= 3
    selections = forward_block_step.selections
    assert isinstance(selections, list)
    # Three layers' selections, one row per request, two entries wide.
    assert [[int(d) for d in t.shape] for t in selections] == [[2, 2]] * 3


def test_forward_block_context_rows_hold_no_block_slots(
    forward_block_step: SimpleNamespace,
) -> None:
    """The correction's context rows are the selection alone, padded.

    vLLM's attentive correction reads context rows only; the block
    prefix runs through the gated block read. Block rows appended past
    the selection would widen the rows beyond the sparse width and
    shrink the ``-1`` pad.
    """
    # Two selected rows a request, padded with -1 to the sparse width 8.
    assert forward_block_step.rows_shape == [2, 8]
    assert ([2, 6], -1) in [
        (shape, value) for shape, value in forward_block_step.fulls
    ]


def test_context_keys_gather_the_declared_source_layer() -> None:
    """``_context_keys`` gathers the latent rows of the layer the
    checkpoint's ``attentive.source_layer`` names -- the last layer for
    ``-1``, a middle one for ``1`` -- at the rows the selection names,
    per device, with no whole-pool copy: a whole-pool reshape faults on
    the boot warmup's partially backed arena.
    """
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    replicated = DeviceMapping(mesh, (Replicated(),))
    layers: list[int] = []
    real_full_like = F.full_like

    def spy_full_like(x: Tensor, value: Any, **kwargs: Any) -> Tensor:
        layers.append(int(value))
        return real_full_like(x, value, **kwargs)

    with (
        pytest.MonkeyPatch.context() as patch,
        Graph(
            "dfly_context_multi_shard",
            input_types=[
                TensorType(DType.float32, [4, 1, 4, 4, 1, KV_LORA], _CPU),
                TensorType(DType.float32, [4, 1, 4, 4, 1, KV_LORA], _CPU),
                TensorType(DType.int32, [2, 4], _CPU),
            ],
        ) as graph,
    ):
        patch.setattr(F, "full_like", spy_full_like)
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx:
            zero = Tensor.from_graph_value(
                ops.constant(0, DType.int64, device=_CPU).reshape((1,))
            )
            freqs = Tensor.from_graph_value(
                ops.constant(0, DType.float32, device=_CPU).reshape((1,))
            )
            proposers = [
                _stub_proposer((1, 2, 3), 1, freqs, source_layer)
                for source_layer in (-1, 1)
            ]
            per_device = [
                PagedCacheValues(
                    kv_blocks=Tensor.from_graph_value(v.tensor),
                    cache_lengths=zero,
                    lookup_table=zero,
                    max_prompt_length=zero,
                    max_cache_length=zero,
                    page_stride=zero,
                )
                for v in graph.inputs[:2]
            ]
            kv = PagedCacheValues.from_upstream(per_device, replicated)
            rows = Tensor.from_shard_values(
                [graph.inputs[2].tensor, graph.inputs[2].tensor], replicated
            )
            last, middle = (
                proposer._context_keys(kv, rows) for proposer in proposers
            )
    # The layer slot each probe gathers: the last layer for -1, the
    # second declared layer for 1; never slot 0.
    assert layers == [3, 2]
    # Every device gathers its own rows: one latent per selected entry.
    for keys in (last, middle):
        assert len(keys.local_shards) == 2
        for shard in keys.local_shards:
            assert [int(d) for d in shard.shape] == [2, 4, KV_LORA]


def test_head_drafts_each_request_independently() -> None:
    """``head`` runs its per-slot loop over the growing latents stack, so
    identical requests draft identically at any batch size."""
    vocab = 32

    weights_rng = np.random.default_rng(23)
    # Drawn once, so both batch sizes run the same correction.
    weights = correction_weights(weights_rng, correction_config())

    # One graph, one compile: the batch is symbolic, so both sizes run
    # the same binary. The rows dim is its own symbol; head's rebind
    # asserts it equals batch * width at runtime. The context rows and
    # keys are per request, shared by every slot.
    batch_dim = Dim("batch")
    rows_dim = Dim("rows")
    with Graph(
        "dfly_head",
        input_types=[
            TensorType(DType.float32, [rows_dim, HID], _CPU),
            TensorType(DType.int64, [batch_dim], _CPU),
            TensorType(DType.float32, [batch_dim, 4, KV_LORA], _CPU),
            TensorType(DType.int32, [batch_dim, 4], _CPU),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx, default_device(_CPU.to_device()):
            ops.random.set_seed(0)
            correction = Glm5NextDFlyCorrection(correction_config())
            for name, drawn in weights.items():
                getattr(correction, name).weight = Tensor(
                    drawn, dtype=DType.float32
                )
            head_weight = ops.constant(
                np.eye(vocab, HID).tolist(),
                DType.float32,
                device=_CPU,
            )
            embed_table = ops.constant(
                np.eye(HID).tolist(), DType.float32, device=_CPU
            )

            def lm_head(h: Tensor) -> Tensor:
                return h @ ops.transpose(head_weight, 0, 1)

            target = SimpleNamespace(
                mesh=DeviceMesh((CPU(),), (1,), ("tp",)),
                config=SimpleNamespace(hidden_size=HID, vocab_size=vocab),
                norm=no_norm,
                lm_head=lm_head,
                embed_tokens=lambda ids: Tensor.from_graph_value(
                    ops.gather(embed_table, ops.cast(ids, DType.int64), axis=0)
                ),
            )
            drafter = SimpleNamespace(
                width=WIDTH,
                mask_token_id=511,
                index_topk=4,
                page_size=4,
                hidden_correction=correction,
            )
            proposer = Glm5NextDFlyProposer(
                cast("Glm5NextDFlyDrafter", drafter),
                cast("Glm5NextTextModel", target),
            )
            # The state forward_block would have built: its taps, the
            # context keys and the per-request context rows.
            state = proposer.materialize(
                SimpleNamespace(),
                Glm5NextDFlyTaps(hidden=[], selections=[]),
                [],
            )
            state.context = Tensor.from_graph_value(graph.inputs[2].tensor)
            state.rows = Tensor.from_graph_value(graph.inputs[3].tensor)
            accepted = Accepted(
                num_accepted=graph.inputs[1].tensor,
                next_tokens=graph.inputs[1].tensor,
                commit_lengths=graph.inputs[1].tensor,
                is_prefill=graph.inputs[1].tensor,
            )
            out = proposer.head(
                cast("BlockBatch", SimpleNamespace()),
                Tensor.from_graph_value(graph.inputs[0].tensor),
                accepted,
                ArgmaxDraftSampler(),
                state,
            )
            graph.output(out)
    compiled = InferenceSession(devices=[CPU()]).load(graph)

    def _head(batch: int) -> np.ndarray:
        """Runs the compiled head over ``batch`` identical requests."""
        # A fresh stream per call, so both batch sizes see the same
        # per-request inputs; the weights are shared.
        rng = np.random.default_rng(17)
        # One request's block rows and keys, tiled: every request of
        # the batch is the same request.
        request_hs = rng.standard_normal((WIDTH, HID)).astype(np.float32)
        block_hs_np = np.tile(request_hs, (batch, 1))
        keys_np = np.tile(
            rng.standard_normal((4, KV_LORA)).astype(np.float32),
            (batch, 1, 1),
        )
        next_tokens_np = np.zeros(batch, np.int64)
        rows_np = np.zeros((batch, 4), np.int32)
        (out,) = compiled.execute(
            *(
                Buffer.from_numpy(value)
                for value in (
                    block_hs_np,
                    next_tokens_np,
                    keys_np,
                    rows_np,
                )
            )
        )
        assert isinstance(out, Buffer)
        return out.to_numpy()

    one = _head(1)
    two = _head(2)
    # The drafts are WIDTH - 1 per request.
    assert one.shape == (1, WIDTH - 1)
    assert two.shape == (2, WIDTH - 1)
    # Identical requests draft identically, whatever the batch size:
    # the rebind at slot 1 reads each request's own latents.
    np.testing.assert_array_equal(two[0], one[0])
    np.testing.assert_array_equal(two[1], one[0])


def test_logits_skip_the_target_norm() -> None:
    """``_logits`` runs the head on the drafter's normalized rows alone.

    The drafter's forward already applied its final norm, so a second
    norm here would skew every draft; the target's own logits path
    keeps its norm.
    """
    vocab = 16
    norm_calls: list[Tensor] = []
    head_calls: list[Tensor] = []

    def norm(h: Tensor) -> Tensor:
        norm_calls.append(h)
        return h * 2.0

    with Graph(
        "dfly_logits",
        input_types=[
            TensorType(DType.float32, [3, HID], _CPU),
            TensorType(DType.float32, [vocab, HID], _CPU),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx:
            head_weight = ops.transpose(graph.inputs[1].tensor, 0, 1)

            def lm_head(h: Tensor) -> Tensor:
                head_calls.append(h)
                return h @ head_weight

            target = SimpleNamespace(
                mesh=DeviceMesh((CPU(),), (1,), ("tp",)),
                config=SimpleNamespace(hidden_size=HID, vocab_size=vocab),
                norm=norm,
                lm_head=lm_head,
            )
            proposer = Glm5NextDFlyProposer(
                cast(
                    "Glm5NextDFlyDrafter",
                    SimpleNamespace(
                        width=WIDTH,
                        mask_token_id=511,
                        index_topk=8,
                        page_size=4,
                    ),
                ),
                cast("Glm5NextTextModel", target),
            )
            out = proposer._logits(
                Tensor.from_graph_value(graph.inputs[0].tensor)
            )
    assert not norm_calls
    assert len(head_calls) == 1
    assert [int(d) for d in out.shape] == [3, vocab]


class _RecordingDelayedLayer:
    """A drafter layer stub for the delayed schedule: records the carried
    ``pre_mix``, returns fixed gates and its own ``pre``."""

    def __init__(self, pre_np: np.ndarray, hc_mult: int) -> None:
        self.pre_np = pre_np
        self.hc_attn = SimpleNamespace(hc_mult=hc_mult)
        self.received: list[Tensor] = []

    def forward_delayed(
        self,
        streams: Tensor,
        attn_args: tuple[object, ...],
        ep: object,
        pending: object,
        pre_mix: Tensor,
    ) -> tuple[Tensor, object, Tensor]:
        del attn_args, ep, pending
        self.received.append(pre_mix)
        pre = Tensor.from_dlpack(self.pre_np)
        # An identity write-back: the streams reach the final collapse
        # unchanged, so the oracle is the collapse weights alone.
        rows = streams.shape[0]
        zeros = F.zeros(
            [rows, streams.shape[2]],
            dtype=streams.dtype,
            device=streams.mapping,
        )
        post = F.zeros(
            [rows, streams.shape[1]],
            dtype=DType.float32,
            device=streams.mapping,
        )
        comb = Tensor.from_dlpack(np.eye(int(streams.shape[1]))).cast(
            DType.float32
        )
        comb = comb.broadcast_to([rows, streams.shape[1], streams.shape[1]]).to(
            streams.mapping
        )
        return streams, (zeros, post, comb), pre


def test_drafter_collapses_with_the_last_ffn_pre() -> None:
    """The drafter's final states weight the streams by the last
    feed-forward site's ``pre``, on the delayed schedule.

    vLLM: each site collapses with the previous site's ``pre``, the
    first with the identity mix, and the final sum uses the last
    feed-forward ``pre`` -- never an unweighted mean.
    """
    batch = 2
    hc = 4
    # The narrowed block: the bonus token plus the five drafts.
    width = _DRAFT_TOKENS + 1
    rng = np.random.default_rng(31)
    embeds_np = rng.standard_normal((batch * width, HID)).astype(np.float32)
    # Each stub layer's returned pre, distinct and non-uniform.
    pres_np = [
        rng.standard_normal((batch * width, hc)).astype(np.float32)
        for _ in range(3)
    ]
    norm_weight_np = rng.standard_normal(HID).astype(np.float32)
    selections_np = [np.zeros((batch, 2), np.int32) for _ in range(3)]
    lookup_np = np.zeros((batch, 3), np.int64)
    scalar_np = np.zeros(1, np.int64)
    meta_np = np.zeros(3, np.int64)
    blocks_np = np.zeros((4, 1, 4, 4, 1, KV_LORA), np.float32)
    freqs_np = np.zeros(1, np.float32)
    lengths_np = np.zeros(batch, np.uint32)
    offsets_np = np.array([0, 3, 6], np.uint32)
    with Graph(
        "dfly_delayed_collapse",
        input_types=[
            TensorType(DType.float32, [batch * width, HID], _CPU),
            TensorType(DType.uint32, [batch], _CPU),
            TensorType(DType.uint32, [3], _CPU),
            TensorType(DType.int64, [batch, 3], _CPU),
            TensorType(DType.int64, [1], _CPU),
            TensorType(DType.int64, [1], _CPU),
            TensorType(DType.int64, [1], _CPU),
            TensorType(DType.int64, [3], _CPU),
            BufferType(DType.float32, [4, 1, 4, 4, 1, KV_LORA], _CPU),
            TensorType(DType.float32, [1], _CPU),
            TensorType(DType.int32, [batch, 2], _CPU),
            TensorType(DType.int32, [batch, 2], _CPU),
            TensorType(DType.int32, [batch, 2], _CPU),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx, default_device(_CPU.to_device()):
            kv = PagedCacheValues(
                kv_blocks=Tensor.from_graph_value(graph.inputs[8]),
                cache_lengths=Tensor.from_graph_value(graph.inputs[1].tensor),
                lookup_table=Tensor.from_graph_value(graph.inputs[3].tensor),
                max_prompt_length=Tensor.from_graph_value(
                    graph.inputs[4].tensor
                ),
                max_cache_length=Tensor.from_graph_value(
                    graph.inputs[5].tensor
                ),
                page_stride=Tensor.from_graph_value(graph.inputs[6].tensor),
                attention_dispatch_metadata=Tensor.from_graph_value(
                    graph.inputs[7].tensor
                ),
            )
            with F.lazy(), default_device(_CPU.to_device()):
                # The fixture pairs one sparse layer; the stubs never
                # read the slots, so every drafter layer pairs layer 3.
                cfg = target_config()
                assert cfg.dfly is not None
                cfg = replace(
                    cfg,
                    dfly=replace(
                        cfg.dfly,
                        target_kv_layers=[3, 3, 3],
                    ),
                )
                drafter = Glm5NextDFlyDrafter(draft_config(cfg, _DRAFT_TOKENS))
            stubs = [_RecordingDelayedLayer(pre, hc) for pre in pres_np]
            drafter.layers = cast(
                "ModuleList[Glm5NextDecoderLayer[Any]]", stubs
            )
            drafter.final_norm = RMSNorm(HID, eps=1e-6)
            drafter.final_norm.weight = Tensor(norm_weight_np)
            out = drafter(
                Tensor.from_graph_value(graph.inputs[0].tensor),
                [
                    Tensor.from_graph_value(graph.inputs[i].tensor)
                    for i in (10, 11, 12)
                ],
                kv,
                Tensor.from_graph_value(graph.inputs[9].tensor),
                Tensor.from_graph_value(graph.inputs[2].tensor),
            )
            graph.output(out, *[p for stub in stubs for p in stub.received])
    outputs = run_graph(
        graph,
        embeds_np,
        lengths_np,
        offsets_np,
        lookup_np,
        scalar_np,
        scalar_np,
        scalar_np,
        meta_np,
        blocks_np,
        freqs_np,
        *selections_np,
    )
    got = outputs[0]
    received = outputs[1:]
    rows = batch * width
    # The first site's mix is the identity: stream 0 alone.
    identity = np.zeros((rows, hc), np.float32)
    identity[:, 0] = 1.0
    np.testing.assert_allclose(received[0], identity, rtol=1e-6, atol=1e-6)
    # Each layer receives the previous layer's returned pre: layer 1
    # gets layer 0's, layer 2 gets layer 1's.
    np.testing.assert_allclose(received[1], pres_np[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(received[2], pres_np[1], rtol=1e-6, atol=1e-6)
    # The final collapse: the last feed-forward pre weights the streams,
    # then the final norm; the stubs left the streams as the embeds.
    streams = np.repeat(embeds_np[:, None, :], hc, axis=1)
    collapsed = np.sum(
        pres_np[-1].astype(np.float32)[:, :, None] * streams, axis=1
    )
    expected = (
        collapsed
        / np.sqrt(np.mean(collapsed * collapsed, axis=-1, keepdims=True) + 1e-6)
        * norm_weight_np
    )
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
