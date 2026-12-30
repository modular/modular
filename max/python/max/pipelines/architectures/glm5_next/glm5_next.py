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
"""The GLM-5.3-Flash decoder on ModuleV3.

The period-4 hybrid schedule -- three KDA layers, then one sparse-MLA layer --
over a residual widened to ``hc_mult`` streams. The streams are created once
after the embedding and collapsed by an unweighted mean before the final norm;
GLM's collapse is not learned, unlike DeepSeek-V4's.

Cut into pipeline stages, a stage builds only its own layers under their
global names, and hands the next stage its residual streams as one
``[tokens, hc_mult * hidden]`` tensor, with the last layer's feed-forward
output already written back. Only the first stage embeds and only the last
scores.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TypeVar

from max import functional as F
from max import tree
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferValue, TensorValue
from max.nn import Module, ModuleDict, as_subgraph
from max.nn.common_layers.embedding import VocabParallelEmbedding
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.common_layers.linear import ColumnParallelLinear
from max.nn.common_layers.mesh_axis import DP, TP
from max.nn.common_layers.moe_exchange import SupportsInputMapping
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.ep import EPBuffers
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    KVCacheParamInterface,
    RecurrentStateInputsPerDevice,
)
from max.pipelines.lib.data_parallel import (
    DataParallelBatch,
    is_data_parallel,
    replica_mapping,
    split_replicas,
)
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TapRecorder,
    unified_tail,
)
from max.pipelines.lib.role_contracts import VisionInputs
from max.pipelines.lib.vlm_utils import F_merge_multimodal_embeddings
from max.tensor import Tensor
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    NamedMapping,
)

from .hybrid_layout import SPARSE_ATTENTION
from .layers.decoder import Glm5NextDecoderLayer, Pending, write_back
from .layers.indexer import KPoolTail
from .layers.kda import KdaStateAccess, KimiDeltaAttention
from .layers.mlp import build_mlp
from .layers.norm import MultiplyBeforeCastRMSNorm
from .layers.sparse_mla import Glm5NextSparseMLA
from .layers.verify_capture import (
    KdaVerifyOperands,
    VerifyOperands,
    append_captures,
    bound_verify,
    verify_operands,
)
from .logits import glm_logits_head
from .model_config import Glm5NextConfig
from .state_cache import (
    CONV_LEAF_ID,
    INDEXER_CACHE_KEY,
    MLA_CACHE_KEY,
    RECURRENT_LEAF_ID,
    SPEC_STATE_LEAF_ORDER,
    STATE_CACHE_KEY,
    TAIL_RING_LEAF_ID,
)

__all__ = [
    "Glm5Next",
    "Glm5NextTextModel",
    "is_data_parallel",
    "replica_mapping",
    "replicate",
    "state_leaf",
]


def cast_per_device(value: Tensor, dtype: DType) -> Tensor:
    """Casts each device's shard of ``value``, keeping its placement.

    A replica placement (:func:`replica_mapping`) says nothing about how the
    shards relate, so the elementwise rule refuses it; each device casts its
    own instead.
    """
    return F.call_on_mesh(
        lambda shard: shard.cast(dtype), value.mesh, out_specs=value.mapping
    )(value)


def replicate(value: Tensor, mesh: DeviceMesh) -> Tensor:
    """Places a single-device tensor on every device of ``mesh``.

    The broadcast collective needs signal buffers, which only a multi-device
    graph has. Onto one device, replicating is a placement.
    """
    if mesh.num_devices > 1:
        return F.distributed_broadcast(value, mesh)
    return value.to(mesh)


def state_leaf(
    per_device: list[RecurrentStateInputsPerDevice[TensorValue, BufferValue]],
    leaf_id: str,
    mapping: DeviceMapping,
    *,
    head_sharded: bool,
) -> tuple[Tensor, Tensor]:
    """Builds one state leaf's pool and rows as distributed tensors.

    A KDA pool holds the state of its own device's heads; the k-pool tail ring
    is the same on every device, since the indexer is replicated. The rows of
    a request are the same on every device. A speculative cache appends the
    verify ring, head-split like the KDA state, after the live leaves.

    Under data parallelism each device holds every head of its own replica's
    requests, so ``mapping`` is the replicas' (:func:`replica_mapping`) and
    no pool is head-split.
    """
    index = SPEC_STATE_LEAF_ORDER.index(leaf_id)
    pools = [device.leaves[index].pool for device in per_device]
    pool_mapping: DeviceMapping = mapping
    if head_sharded and not is_data_parallel(mapping.mesh):
        spec = (None, TP) + (None,) * (pools[0].rank - 2)
        pool_mapping = NamedMapping(mapping.mesh, spec)
    pool = Tensor.from_shard_values(pools, pool_mapping)
    rows = Tensor.from_shard_values(
        [device.leaves[index].live_row_ids for device in per_device], mapping
    )
    return pool, rows


def checkpoint_rows(
    per_device: list[RecurrentStateInputsPerDevice[TensorValue, BufferValue]],
    leaf_id: str,
    mapping: DeviceMapping,
) -> Tensor | None:
    """Builds one state leaf's in-forward checkpoint rows, if it has any.

    Rows, like the live rows, are the same on every device.
    """
    index = SPEC_STATE_LEAF_ORDER.index(leaf_id)
    rows = [device.leaves[index].checkpoint_row_ids for device in per_device]
    present = [r for r in rows if r is not None]
    if not present:
        return None
    assert len(present) == len(rows)
    return Tensor.from_shard_values(present, mapping)


def checkpoint_tokens(
    per_device: list[RecurrentStateInputsPerDevice[TensorValue, BufferValue]],
    mapping: DeviceMapping,
) -> Tensor | None:
    """Builds the step's in-forward checkpoint offsets, if it has any."""
    tokens = [device.checkpoint_tokens for device in per_device]
    present = [t for t in tokens if t is not None]
    if not present:
        return None
    assert len(present) == len(tokens)
    return Tensor.from_shard_values(present, mapping)


def _check_data_parallel_experts(
    config: Glm5NextConfig, ep_config: EPConfig | None
) -> None:
    """Raises unless the MoE layers can run on per-replica rows.

    Replicas hold different rows, so the tensor-parallel MoE's all-reduce
    and the all-reduce expert exchange, which both sum every device's
    partials of the same rows, would add replicas' rows together. The P2P
    exchange dispatches each device's own rows.
    """
    has_moe = config.num_hidden_layers > config.first_k_dense_replace
    if not has_moe:
        return
    if ep_config is None:
        raise ValueError(
            "GLM-5.3-Flash under data parallelism runs its experts "
            "expert-parallel: set --ep-size to the device count."
        )
    if ep_config.use_allreduce:
        raise ValueError(
            "GLM-5.3-Flash under data parallelism needs the P2P expert "
            "exchange: drop --ep-use-allreduce."
        )


class Glm5NextTextModel(Module[..., TailOutputs | tuple[Tensor, ...]]):
    """Embedding, the hybrid layer stack and the head."""

    def __init__(
        self,
        config: Glm5NextConfig,
        ep_config: EPConfig | None,
    ) -> None:
        if not config.layer_types:
            raise ValueError("Glm5NextConfig.layer_types is empty.")
        self.config = config
        self.mesh = config.mesh
        self.ep_config = ep_config
        self.data_parallel = config.data_parallel_degree > 1
        self.taps = tuple(config.taps)
        if self.data_parallel:
            _check_data_parallel_experts(config, ep_config)
        # A pipeline stage builds only its layers, under their global names;
        # only the first embeds and only the last scores. A last stage whose
        # MTP layer drafts also embeds, for the draft.
        ids = config.built_layers
        self.first = ids.start == 0
        self.last = ids.stop == config.num_hidden_layers
        if not (self.first and self.last) and ep_config is not None:
            raise ValueError(
                "A GLM-5.3-Flash pipeline stage runs its experts on its own"
                " device, not expert-parallel."
            )
        # Under data parallelism the attention weights hold whole heads on
        # every device (their ``tp`` specs resolve to replicated on a ``dp``
        # mesh); the vocabulary shards over the ``dp`` axis instead, as
        # DeepSeek-V3.2's does, so the embedding and head are not copied
        # eight times.
        vocab_axis = DP if self.data_parallel else None
        if self.first or (self.last and config.last_stage_embeds):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, dim=config.hidden_size, tp_axis=vocab_axis
            )
        if self.last:
            self.norm = MultiplyBeforeCastRMSNorm(
                dim=config.hidden_size, eps=config.rms_norm_eps
            )
            self.lm_head = ColumnParallelLinear(
                in_dim=config.hidden_size,
                out_dim=config.vocab_size,
                bias=False,
                tp_axis=vocab_axis,
            )
        # The padded MLA kernels read the rotary width off this table's shape.
        # Its values are never used -- every column it rotates is zero -- so
        # one table serves every sparse layer.
        rope_width = config.mla_latent_pad_to - config.kv_lora_rank
        self.rope = RotaryEmbedding(
            dim=rope_width,
            n_heads=config.num_attention_heads,
            theta=10000.0,
            max_seq_len=config.max_seq_len,
            device=config.devices[0].to_device(),
            head_dim=rope_width,
            interleaved=False,
        )

        quant_scheme = config.quant_scheme
        if quant_scheme is None:
            raise ValueError(
                "GLM-5.3-Flash needs a resolved quant scheme: its precision "
                "map is read off the checkpoint's weight scales."
            )
        # Keyed by global layer id, so a stage's weights keep their names.
        self.layers = ModuleDict(
            {
                str(layer_idx): Glm5NextDecoderLayer(
                    config,
                    self_attn=(
                        Glm5NextSparseMLA(
                            config,
                            layer_idx,
                            quant_scheme.attn_config(layer_idx),
                        )
                        if config.layer_types[layer_idx] == SPARSE_ATTENTION
                        else KimiDeltaAttention(config)
                    ),
                    mlp=build_mlp(config, layer_idx, ep_config),
                )
                for layer_idx in ids
            }
        )

    def forward(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        logit_rows: LogitRowsArg,
        mla: PagedCacheValues,
        indexer: PagedCacheValues,
        state: list[RecurrentStateInputsPerDevice[TensorValue, BufferValue]],
        ep: EPBuffers | None,
        vision: VisionInputs[Tensor] | None = None,
        data_parallel: DataParallelBatch | None = None,
        boundary: Sequence[Tensor] | None = None,
    ) -> TailOutputs | tuple[Tensor, ...]:
        """Returns the logits at each request's last token.

        Under data parallelism the logits come back in batch order: the
        replicas' rows in replica order, as the batch lists them.

        A pipeline stage after the first starts from ``boundary``, the
        residual streams the previous stage hands it, instead of embedding
        its tokens. A stage before the last returns its own streams in the
        same form, in place of the logits.
        """
        h: Tensor | None = None
        if boundary is None:
            h, input_row_offsets = self.embed(
                tokens, input_row_offsets, vision, data_parallel
            )
        streams = self.run_stack(
            h, input_row_offsets, mla, indexer, state, ep, boundary=boundary
        )
        if not self.last:
            return self.boundary_output(streams)
        h = self.collapse(streams)
        if self.data_parallel and self.taps:
            raise ValueError(
                "data parallelism serves logits only; the joined rows"
                f" carry no tap, got {self.taps}"
            )
        return unified_tail(
            h,
            logit_rows,
            TapRecorder(self.taps),
            self.logits_head(),
            rows=self.config,
            input_row_offsets=input_row_offsets,
        )

    def logits_head(
        self,
        *,
        replica: Callable[[Tensor], list[Tensor]] | None = None,
    ) -> LogitsHead:
        """Returns the head that norms rows and projects them to logits.

        ``replica`` scores a data-parallel verify's normed rows.
        """
        return glm_logits_head(
            self.norm,
            self.lm_head,
            self.config.vocab_size,
            None,
            replica=replica,
        )

    def embed(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        vision: VisionInputs[Tensor] | None,
        data_parallel: DataParallelBatch | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Returns the embedded rows each device runs, and their offsets.

        Image rows replace the embeddings at their placeholder positions,
        which is the whole vision-to-language interface: the decoder is NoPE,
        so no position ids change. The merge runs on the whole batch, whose
        scatter indices are batch-global, before a data-parallel split cuts
        out each replica's rows and rebases their offsets to zero.
        """
        h = self.embed_tokens(tokens)
        if vision is not None:
            h = F_merge_multimodal_embeddings(
                h, vision.embeddings, vision.scatter_indices
            )
        if not self.data_parallel:
            return h, input_row_offsets
        if data_parallel is None:
            raise ValueError(
                "A data-parallel GLM-5.3-Flash graph needs the batch's "
                "data_parallel_splits and host row offsets."
            )
        return split_replicas(h, input_row_offsets, data_parallel)

    def widen(self, h: Tensor) -> Tensor:
        """Returns the embedded rows ``h`` as ``hc_mult`` identical streams."""
        return h.unsqueeze(1).broadcast_to(
            [h.shape[0], self.config.hc_mult, h.shape[1]]
        )

    def collapse(self, streams: Tensor) -> Tensor:
        """Returns the streams' unweighted mean, the residual the head reads."""
        return F.mean(streams, axis=1).squeeze(1)

    def boundary_streams(self, boundary: Sequence[Tensor]) -> Tensor:
        """Returns the streams a previous stage handed this one.

        Each device's ``[tokens, hc_mult * hidden]`` tensor, flattened by
        :meth:`boundary_output`.
        """
        assert self.mesh is not None
        flat = Tensor.from_shard_values(
            list(boundary), DeviceMapping.replicated(self.mesh)
        )
        config = self.config
        return flat.reshape([flat.shape[0], config.hc_mult, config.hidden_size])

    def boundary_output(self, streams: Tensor) -> tuple[Tensor, ...]:
        """Returns the streams a stage hands the next, one tensor per device.

        The streams are flattened to ``[tokens, hc_mult * hidden]``, since a
        cut carries two-dimensional tensors.
        """
        config = self.config
        flat = streams.reshape(
            [streams.shape[0], config.hc_mult * config.hidden_size]
        )
        return tuple(flat.local_shards)

    def run_layers(
        self,
        h: Tensor,
        input_row_offsets: Tensor,
        mla: PagedCacheValues,
        indexer: PagedCacheValues,
        state: list[RecurrentStateInputsPerDevice[TensorValue, BufferValue]],
        ep: EPBuffers | None,
        *,
        subgraphs: bool = True,
        boundary: Sequence[Tensor] | None = None,
    ) -> Tensor:
        """Runs the layer stack over the embedded rows ``h``.

        Returns every row's collapsed residual, before the final norm. A
        pipeline stage after the first starts from ``boundary``, the streams
        the previous stage handed it, in place of ``h``.
        """
        return self.collapse(
            self.run_stack(
                h,
                input_row_offsets,
                mla,
                indexer,
                state,
                ep,
                subgraphs=subgraphs,
                boundary=boundary,
            )
        )

    def run_stack(
        self,
        h: Tensor | None,
        input_row_offsets: Tensor,
        mla: PagedCacheValues,
        indexer: PagedCacheValues,
        state: list[RecurrentStateInputsPerDevice[TensorValue, BufferValue]],
        ep: EPBuffers | None,
        *,
        subgraphs: bool = True,
        boundary: Sequence[Tensor] | None = None,
    ) -> Tensor:
        """Runs this config's layers over the embedded rows ``h``.

        A pipeline stage after the first runs them over ``boundary``, the
        streams the previous stage handed it, in place of ``h``.
        Returns the streams with the last layer's feed-forward output written
        back. Cache and state slots count from this config's first layer of
        each kind: a stage's caches hold only its own layers.
        """
        config = self.config
        assert self.mesh is not None
        mapping = (
            replica_mapping(self.mesh)
            if self.data_parallel
            else DeviceMapping.replicated(self.mesh)
        )
        conv_pool, conv_rows = state_leaf(
            state, CONV_LEAF_ID, mapping, head_sharded=True
        )
        recurrent_pool, recurrent_rows = state_leaf(
            state, RECURRENT_LEAF_ID, mapping, head_sharded=True
        )
        # The recurrence reads int32 rows, so cast the table once here. A
        # static slice of the cast table costs no kernel. A cast in each
        # layer costs one kernel per layer.
        recurrent_rows = cast_per_device(recurrent_rows, DType.int32)
        if subgraphs:
            # Each layer gets its own row of this table, so cast it once too.
            conv_rows = cast_per_device(conv_rows, DType.uint32)
        tail_pool, tail_rows = state_leaf(
            state, TAIL_RING_LEAF_ID, mapping, head_sharded=False
        )
        ckpt_tokens = checkpoint_tokens(state, mapping)
        conv_ckpt_rows = checkpoint_rows(state, CONV_LEAF_ID, mapping)
        recurrent_ckpt_rows = checkpoint_rows(state, RECURRENT_LEAF_ID, mapping)
        dtype = h.dtype if h is not None else self.config.dtype
        freqs_cis = self.rope.freqs_cis.cast(dtype).to(
            DeviceMapping.replicated(self.mesh)
        )
        # The streams take shape after the pools and tables, as they did
        # before the stage boundary existed: the graph's op order is compared
        # against a rank-local build of this model.
        if boundary is None:
            assert h is not None
            streams = self.widen(h)
        else:
            streams = self.boundary_streams(boundary)

        kda_position = 0
        sparse_position = 0
        pending: Pending | None = None
        for key, layer in self.layers.items():
            layer_idx = int(key)
            layer_type = config.layer_types[layer_idx]
            attn_args: tuple[object, ...]
            if layer_type == SPARSE_ATTENTION:
                # The cache index, not the model index: only the sparse
                # layers hold a KV cache, so model layer 3 is cache layer 0.
                position = sparse_position
                sparse_position += 1
                attn_args = (
                    mla,
                    indexer,
                    F.constant(position, DType.uint32, device=CPU()),
                    input_row_offsets,
                    freqs_cis,
                    KPoolTail(
                        pool=tail_pool,
                        rows=tail_rows,
                        layer=F.constant(position, DType.int64, device=CPU()),
                    ),
                )
            else:
                position = kda_position
                kda_position += 1
                access = KdaStateAccess(
                    conv_pool=conv_pool,
                    conv_rows=conv_rows,
                    recurrent_pool=recurrent_pool,
                    recurrent_rows=recurrent_rows,
                    layer=F.constant(position, DType.int64, device=CPU()),
                    position=position,
                    checkpoint_tokens=ckpt_tokens,
                    conv_checkpoint_rows=conv_ckpt_rows,
                    recurrent_checkpoint_rows=recurrent_ckpt_rows,
                )
                attn_args = (
                    _own_rows(access, position) if subgraphs else access,
                    input_row_offsets,
                )
            # Layers of one kind share a subgraph: the schedule fixes both the
            # attention family and dense-vs-MoE, and each call resolves its
            # own weights and passes its own cache and state positions.
            moe = (
                "moe" if layer_idx >= config.first_k_dense_replace else "dense"
            )
            # The first layer has no pending write back, so it gets a
            # subgraph of its own.
            first = "_first" if pending is None else ""
            call = (
                _layer_call(
                    layer,
                    f"glm5_next_{layer_type}_{moe}{first}",
                    None if layer_type == SPARSE_ATTENTION else position,
                )
                if subgraphs
                else layer
            )
            streams, pending = call(streams, attn_args, ep, pending)

        assert pending is not None
        return write_back(streams, *pending)


_MLP = TypeVar("_MLP", bound=SupportsInputMapping)


def _layer_slice(table: Tensor, position: int) -> Tensor:
    """Returns row ``position`` of each device's table, as a one-row table."""
    return F.call_on_mesh(
        lambda shard: shard[position : position + 1],
        table.mesh,
        out_specs=table.mapping,
    )(table)


def _own_rows(access: KdaStateAccess, position: int) -> KdaStateAccess:
    """Returns ``access`` with only the rows of the layer at ``position``.

    A shared layer body would gather and cast its rows of each table on
    every call. A static slice in the caller costs no kernel, and the body
    reads row 0.

    Raises:
        ValueError: If a ``*_rows`` table still holds more than one row.
    """

    def own(table: Tensor | None) -> Tensor | None:
        return None if table is None else _layer_slice(table, position)

    sliced = dataclasses.replace(
        access,
        conv_rows=_layer_slice(access.conv_rows, position),
        recurrent_rows=_layer_slice(access.recurrent_rows, position),
        layer=F.constant(0, DType.int64, device=CPU()),
        position=0,
        conv_checkpoint_rows=own(access.conv_checkpoint_rows),
        recurrent_checkpoint_rows=own(access.recurrent_checkpoint_rows),
    )
    # Every layer would read layer 0's row of a table left whole.
    for field in dataclasses.fields(sliced):
        table = getattr(sliced, field.name)
        if (
            field.name.endswith("_rows")
            and table is not None
            and table.shape[0] != 1
        ):
            raise ValueError(
                f"KdaStateAccess.{field.name} needs one row in a shared "
                f"layer body, got shape {table.shape}"
            )
    return sliced


def _layer_call(
    layer: Glm5NextDecoderLayer[_MLP], name: str, kda_position: int | None
) -> Callable[
    [Tensor, tuple[object, ...], EPBuffers | None, Pending | None],
    tuple[Tensor, Pending],
]:
    """Returns ``layer`` as a call of the subgraph ``name``.

    A KDA layer at ``kda_position`` gets its own rows of the verify ring
    table, as it does for the state pools. Under a verify, the call passes
    the binding's tensors into the body. The body returns its captures, and
    the call appends them to the binding's lists. A value that the body
    appends itself cannot leave the body.
    """
    attention = layer.self_attn
    assert isinstance(attention, KimiDeltaAttention | Glm5NextSparseMLA)
    binding = bound_verify(attention)
    if binding is None:
        return as_subgraph(layer, name=name)
    operands = verify_operands(binding)
    if isinstance(operands, KdaVerifyOperands):
        assert kda_position is not None
        operands = operands._replace(
            ring_rows=_layer_slice(operands.ring_rows, kda_position)
        )
    # The layer's own type gives the two-value return. With ``verify`` it
    # also returns its captures, so the result is narrowed below.
    call: Callable[
        [
            Tensor,
            tuple[object, ...],
            EPBuffers | None,
            Pending | None,
            VerifyOperands,
        ],
        object,
    ] = as_subgraph(layer, name=name)

    def verified(
        streams: Tensor,
        attn_args: tuple[object, ...],
        ep: EPBuffers | None,
        pending: Pending | None,
    ) -> tuple[Tensor, Pending]:
        out, out_pending, captures = _verified_result(
            call(streams, attn_args, ep, pending, operands)
        )
        append_captures(binding, captures)
        return out, out_pending

    return verified


def _verified_result(result: object) -> tuple[Tensor, Pending, object]:
    """Narrows a verified layer call's result to its declared types.

    The captures stay untyped: ``append_captures`` narrows them.
    """
    assert isinstance(result, tuple) and len(result) == 3
    out, (y, post, comb), captures = result
    assert isinstance(out, Tensor)
    assert isinstance(y, Tensor)
    assert isinstance(post, Tensor)
    assert isinstance(comb, Tensor)
    return out, (y, post, comb), captures


class Glm5Next(Module[..., TailOutputs | tuple[Tensor, ...]]):
    """GLM-5.3-Flash with the flattened cache inputs unpacked."""

    def __init__(
        self,
        config: Glm5NextConfig,
        kv_params: KVCacheParamInterface,
        ep_config: EPConfig | None = None,
    ) -> None:
        super().__init__()
        self.language_model = Glm5NextTextModel(config, ep_config)
        self.config = config
        self.kv_params = kv_params
        self.ep_config = ep_config

    def forward(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        *variadic_args: Tensor,
        vision: VisionInputs[Tensor] | None = None,
        ep: EPBuffers | None = None,
        host_input_row_offsets: Tensor | None = None,
        data_parallel_splits: Tensor | None = None,
        boundary: Sequence[Tensor] | None = None,
    ) -> TailOutputs | tuple[Tensor, ...]:
        """Runs the language graph over the batch's tokens and images.

        Under data parallelism it also takes the batch's host row offsets
        and the first request of each replica (``data_parallel_splits``).
        A pipeline stage after the first starts from ``boundary``; a stage
        before the last returns its own streams in place of the outputs.
        """
        mesh = self.config.mesh
        assert mesh is not None
        tokens = replicate(tokens, mesh)
        input_row_offsets = replicate(input_row_offsets, mesh)
        data_parallel: DataParallelBatch | None = None
        if self.config.data_parallel_degree > 1:
            assert host_input_row_offsets is not None
            assert data_parallel_splits is not None
            data_parallel = DataParallelBatch(
                host_input_row_offsets=host_input_row_offsets.cast(DType.int64),
                splits=data_parallel_splits,
            )

        # The batch context length comes first; this graph does not read it.
        kv_inputs = iter(kv_input_values(variadic_args[1:]))
        kv_tree = self.kv_params.unflatten_kv_inputs(kv_inputs)
        assert isinstance(kv_tree, dict)
        if STATE_CACHE_KEY not in kv_tree:
            raise ValueError(
                "The GLM-5.3-Flash graph needs KDA layers; the cache declared "
                "no recurrent state child."
            )

        cache_mapping = (
            replica_mapping(mesh)
            if data_parallel is not None
            else tokens.mapping
        )

        def collection(name: str) -> PagedCacheValues:
            leaves = tree.leaves(kv_tree[name], leaf=KVCacheInputsPerDevice)
            return PagedCacheValues.from_upstream(leaves, cache_mapping)

        state = tree.leaves(
            kv_tree[STATE_CACHE_KEY], leaf=RecurrentStateInputsPerDevice
        )
        outputs = self.language_model(
            tokens,
            input_row_offsets,
            logit_rows,
            collection(MLA_CACHE_KEY),
            collection(INDEXER_CACHE_KEY),
            state,
            ep,
            vision,
            data_parallel,
            boundary=boundary,
        )
        if not self.language_model.last:
            assert isinstance(outputs, tuple)
            return outputs
        assert isinstance(outputs, TailOutputs)
        return outputs
