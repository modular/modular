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
"""The MiMo-V2.6-Flash text model on ModuleV3."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import ClassVar

from max import functional as F
from max import tree
from max.dtype import DType
from max.graph import TensorValue, ops
from max.nn import (
    Embedding,
    Module,
    ModuleList,
    RMSNorm,
    as_subgraph,
)
from max.nn.common_layers.kv_cache import kv_input_values
from max.nn.common_layers.linear import ColumnParallelLinear
from max.nn.common_layers.lm_head import gather_replica_rows, replica_logits
from max.nn.common_layers.mesh_axis import DP
from max.nn.common_layers.moe_exchange import moe_forward
from max.nn.common_layers.rotary_embedding import (
    RotaryEmbedding,
)
from max.nn.ep import EPBuffers
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams, PagedCacheValues
from max.nn.norm import rms_norm
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.nn.parallelism import ParallelismMode
from max.pipelines.lib import ModuleV3Outputs
from max.pipelines.lib.data_parallel import (
    DataParallelBatch,
    gather_last_tokens,
    split_replicas,
)
from max.pipelines.lib.role_contracts import (
    DecoderInputs,
    DecoderOutputs,
    VisionInputs,
)
from max.pipelines.lib.utils import _replica_live_ends
from max.pipelines.lib.vlm_utils import F_merge_multimodal_embeddings
from max.pipelines.speculative.driver import (
    gather_verify_prefix,
    replica_verify_prefix,
)
from max.tensor import Tensor

from .layers.attention import MiMoV2Attention
from .layers.moe import (
    MiMoV2ExpertParallelMoE,
    MiMoV2MLP,
    MiMoV2MoE,
)
from .model_config import FULL, SLIDING, MiMoV2Config


def select_parallelism_mode(
    num_devices: int,
    data_parallel_degree: int,
    ep_config: EPConfig | None,
) -> ParallelismMode:
    """Select the block-level parallelism from the device/DP/EP settings.

    Shared by the model and its decoder blocks so the two views of the mode
    cannot drift:

    - single device, or no EP        -> ``TP_TP``
    - ``data_parallel_degree == 1`` and EP -> ``TP_EP``
    - ``data_parallel_degree > 1``   -> ``DP_EP``
    """
    if num_devices <= 1 or (ep_config is None and data_parallel_degree <= 1):
        return ParallelismMode.TP_TP
    if data_parallel_degree > 1:
        return ParallelismMode.DP_EP
    assert ep_config is not None
    return ParallelismMode.TP_EP


class MiMoV2RMSNorm(RMSNorm):
    """RMSNorm that scales in float32 before the cast, as the reference does.

    The reference casts to BF16 before it scales; scaling in float32 and
    casting once is the order the fused norm-and-quantize kernel takes, so the
    unfused norm and that kernel multiply and cast at the same point. They
    still reduce the sum of squares in their own order, so the two agree to
    that reduction rather than bit for bit.
    """

    multiply_before_cast: bool = True
    """Whether the scale multiplies in float32 before the cast to the input
    dtype.

    MiMo scales before the cast, and the attention's fused norm-and-quantize
    path passes the same order to its own kernel, so ``forward`` and that
    kernel agree.
    """

    def forward(self, x: Tensor) -> Tensor:
        """Normalizes ``x`` by its RMS, scaling by the weight."""
        return rms_norm(
            x,
            self.weight,
            self.eps,
            multiply_before_cast=self.multiply_before_cast,
        )


class MiMoV2DecoderLayer(Module[..., Tensor]):
    """Pre-norm attention followed by a dense MLP or MoE.

    The feed-forward layer declares its accepted input mappings.
    ``moe_forward`` restores the input mapping so each rank can add its
    feed-forward output to the corresponding residual.
    """

    def __init__(
        self,
        attention: MiMoV2Attention,
        mlp: MiMoV2MLP | MiMoV2MoE,
        input_layernorm: MiMoV2RMSNorm,
        post_attention_layernorm: MiMoV2RMSNorm,
    ) -> None:
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm

    def forward(
        self,
        h: Tensor,
        kv_collections: Sequence[PagedCacheValues],
        freqs_cis: Tensor,
        input_row_offsets: Tensor,
        ep: EPBuffers | None = None,
    ) -> Tensor:
        """Runs the layer.

        Args:
            h: The residual stream, ``[tokens, hidden]``, replicated for TP
                attention or sharded by token for DP attention.
            kv_collections: The layer's KV group, one per device.
            freqs_cis: The group's RoPE table, replicated.
            input_row_offsets: Ragged sequence boundaries for this rank's requests.
            ep: The exchange's buffers, when the MoE runs expert-parallel.

        Returns:
            The layer's output on the input mapping.
        """
        h = h + self.self_attn(
            h,
            kv_collections,
            freqs_cis,
            input_row_offsets,
            norm=self.input_layernorm,
        ).to(h.mapping)
        # Every MoE layer shares one compiled body; each call resolves its
        # own layer's weights. The one dense layer runs inline.
        block: Callable[..., Tensor] = (
            as_subgraph(self.mlp, name="mimo_v2_moe")
            if isinstance(self.mlp, MiMoV2MoE)
            else self.mlp
        )
        norm_h = self.post_attention_layernorm(h)
        # The EP MoE's shared body takes its exchange buffers per call.
        args: tuple[object, ...] = (
            (ep,) if isinstance(self.mlp, MiMoV2ExpertParallelMoE) else ()
        )
        mlp_out = moe_forward(self.mlp, norm_h, *args, call=block)
        return h + mlp_out


class _MiMoV2(Module[..., ModuleV3Outputs]):
    """MiMo-V2.6-Flash: 48 hybrid SWA/full decoder layers and an untied head.

    Weight names are the checkpoint's without ``model.``, as the weight
    adapter emits them. Attention runs inline in the root graph: each layer
    bakes its KV-group index in as a constant, so attention layers cannot
    share a compiled subgraph. The MoE layers share one.

    Under expert parallelism every MoE call threads the exchange's buffers
    through its shared subgraph.

    With ``data_parallel_degree > 1`` the graph also declares the DP
    batch-split inputs between the batch inputs and the KV leaves, and the
    forward splits the replicated batch over the replicas: each one-device
    replica attends its own rows while the MoE stays expert-parallel over
    every device (DISTINF-787).

    Hidden states are not returned: the ModuleV3 outputs hold one copy, and
    the graph-API model's per-device taps are a speculative-decode concern.
    """

    def __init__(
        self,
        config: MiMoV2Config,
        ep_config: EPConfig | None = None,
    ) -> None:
        if config.return_hidden_states != ReturnHiddenStates.NONE:
            raise NotImplementedError(
                "MiMo-V2 on ModuleV3 returns no hidden states; the "
                "speculative lane owns them"
            )
        self.mode = select_parallelism_mode(
            len(config.devices),
            config.data_parallel_degree,
            config.ep_config,
        )
        # Local routing is sound only while every reduction feeding the router
        # input is bit-identical across ranks. The allreduce kernels add peers
        # in global rank order (`comm/allreduce.mojo`), which
        # `test_allreduce_determinism` checks at 4 ranks on a 4-GPU host and at
        # 8 on an 8-GPU host; a new allreduce path, NVLS multimem included,
        # must keep that order or route through device 0. The collective
        # backend does not enter into it: vendor CCL reduces each element once
        # and forwards it, so the ranks receive the same bits. Nor does the
        # width: a two-way sum is order-independent.
        self.route_on_every_device = self.mode in (
            ParallelismMode.TP_TP,
            ParallelismMode.TP_EP,
        )
        # DP attention serves one-device replicas: the batch splits over
        # the mesh (one axis, named "dp") and each replica runs the full
        # attention on its own rows, as the DeepSeek ModuleV3 port's DP_EP
        # mode does. Wider replicas (dp x tp meshes) are not built.
        self.dp_attention = self.mode is ParallelismMode.DP_EP
        if self.dp_attention and config.data_parallel_degree != len(
            config.devices
        ):
            raise NotImplementedError(
                f"MiMo-V2 data_parallel_degree "
                f"({config.data_parallel_degree}) must equal the device "
                f"count ({len(config.devices)}); dp x tp meshes are not "
                "supported yet."
            )
        # Each DP replica holds every QKV chunk, a layout the fusion has no
        # parity check for.
        if self.dp_attention and (
            config.fused_sliding_qkv or config.fused_full_qkv
        ):
            raise NotImplementedError(
                "MiMo-V2 fused chunked QKV preparation is not supported "
                "with data-parallel attention."
            )
        # Both directions of the wiring: an EP mode without its EP config
        # would silently build the tensor-parallel MoE, and an EP config
        # without an EP mode is a wiring error too. DP
        # attention implies the EP mode, so the DP-without-EP case is
        # covered by the first arm (the tensor-parallel MoE's stacks have
        # no placement on a dp mesh).
        if (
            self.mode
            in (
                ParallelismMode.TP_EP,
                ParallelismMode.DP_EP,
            )
            and ep_config is None
        ):
            raise ValueError(
                "EP parallelism is selected but no EP config was "
                f"given: mode={self.mode}, ep_config={config.ep_config}"
            )
        if ep_config is not None and self.mode not in (
            ParallelismMode.TP_EP,
            ParallelismMode.DP_EP,
        ):
            raise ValueError(
                "An EP config arrives without an EP parallelism "
                f"mode: mode={self.mode}, ep_config={config.ep_config}"
            )
        # The allreduce backend sums contributions for the same tokens on
        # every rank. The P2P backend takes each token from its DP replica.
        if ep_config is not None and (
            ep_config.use_allreduce == self.dp_attention
        ):
            raise NotImplementedError(
                "MiMo-V2 expert parallelism runs the allreduce backend under"
                " tensor-parallel attention and the P2P backend under"
                f" data-parallel attention: mode={self.mode},"
                f" use_allreduce={ep_config.use_allreduce}"
            )
        self.ep_config = ep_config
        self.devices = config.devices
        # Annotated, not inferred: the NONE guard above narrows the right
        # side to the literal, and an inferred-literal attribute would make
        # the spec target's SELECTED_LAYERS widening an error.
        self.return_logits: ReturnLogits = config.return_logits
        self.return_hidden_states: ReturnHiddenStates = (
            config.return_hidden_states
        )

        assert isinstance(config.kv_params, MultiKVCacheParams)
        self.kv_params = config.kv_params
        kv_params: dict[str, KVCacheParams] = {}
        for group, params in config.kv_params.children.items():
            assert isinstance(params, KVCacheParams)
            kv_params[group] = params
        self.ropes = {
            group: RotaryEmbedding(
                dim=config.hidden_size,
                n_heads=config.num_attention_heads,
                theta=theta,
                max_seq_len=config.max_seq_len,
                device=config.devices[0].to_device(),
                head_dim=config.rotary_dim,
                interleaved=False,
            )
            for group, theta in config.rope_thetas.items()
        }

        self.embed_tokens = Embedding(config.vocab_size, dim=config.hidden_size)
        self.norm = MiMoV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Under DP attention each replica projects its own rows in full, so
        # the head must not shard over the dp axis (as DeepSeek's ModuleV3
        # port switches it too).
        self.lm_head = ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            tp_axis=DP if self.dp_attention else None,
        )

        group_layer_counts = {SLIDING: 0, FULL: 0}
        layers = []
        for i, group in enumerate(config.layer_types):
            attention = MiMoV2Attention(
                layout=config.qkv_layouts[group],
                head_dim=config.head_dim,
                v_head_dim=config.v_head_dim,
                hidden_size=config.hidden_size,
                kv_params=kv_params[group],
                layer_idx=group_layer_counts[group],
                scale=config.attention_scale,
                value_scale=config.attention_value_scale,
                sliding_window=(
                    config.sliding_window if group == SLIDING else None
                ),
                has_sinks=config.sinks[group],
                quant_config=config.quant.dense,
                data_parallel=self.dp_attention,
                fused_qkv=(
                    config.fused_sliding_qkv
                    if group == SLIDING
                    else config.fused_full_qkv
                ),
            )
            group_layer_counts[group] += 1
            mlp: MiMoV2MLP | MiMoV2MoE
            if i in config.moe_layers:
                if ep_config is not None:
                    # Whole experts per device; the dispatch/combine move
                    # the tokens (see MiMoV2ExpertParallelMoE).
                    mlp = MiMoV2ExpertParallelMoE(
                        hidden_dim=config.hidden_size,
                        num_experts=config.n_routed_experts,
                        num_experts_per_tok=config.num_experts_per_tok,
                        moe_dim=config.moe_intermediate_size,
                        norm_topk_prob=config.norm_topk_prob,
                        quant_config=config.quant.experts,
                        ep_config=ep_config,
                        route_on_every_device=self.route_on_every_device,
                    )
                else:
                    mlp = MiMoV2MoE(
                        hidden_dim=config.hidden_size,
                        num_experts=config.n_routed_experts,
                        num_experts_per_tok=config.num_experts_per_tok,
                        moe_dim=config.moe_intermediate_size,
                        norm_topk_prob=config.norm_topk_prob,
                        quant_config=config.quant.experts,
                        route_on_every_device=self.route_on_every_device,
                    )
            else:
                mlp = MiMoV2MLP(
                    hidden_dim=config.hidden_size,
                    intermediate_dim=config.intermediate_size,
                    data_parallel=self.dp_attention,
                )
            layers.append(
                MiMoV2DecoderLayer(
                    attention=attention,
                    mlp=mlp,
                    input_layernorm=MiMoV2RMSNorm(
                        config.hidden_size, eps=config.rms_norm_eps
                    ),
                    post_attention_layernorm=MiMoV2RMSNorm(
                        config.hidden_size, eps=config.rms_norm_eps
                    ),
                )
            )
        self.layers = ModuleList(layers)
        self._layer_groups = list(config.layer_types)

    def _logits(self, h: Tensor) -> Tensor:
        logits = self.lm_head(self.norm(h))
        # Gather the vocabulary before selecting the sampler's device.
        logits = F.allgather(logits, tensor_axis=-1)
        return logits.cast(DType.float32)

    def _replica_logits(self, rows: Tensor) -> list[Tensor]:
        return replica_logits(self.norm(rows), self.lm_head.weight)

    def _place(
        self, tokens: Tensor, input_row_offsets: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Replicates the single-device tokens and offsets across the mesh."""
        mesh = self.norm.weight.mesh
        if mesh.num_devices > 1:
            # Device graph capture records each device's stream on its own,
            # and a peer copy makes one stream wait on another, which
            # invalidates the capture. The collective syncs on the devices.
            return (
                F.distributed_broadcast(tokens, mesh),
                F.distributed_broadcast(input_row_offsets, mesh),
            )
        return tokens.to(mesh), input_row_offsets.to(mesh)

    def _split_replica_batch(
        self,
        h: Tensor,
        input_row_offsets: Tensor,
        host_row_offsets: Tensor | None,
        data_parallel_splits: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Splits the merged batch over the one-device replicas.

        One replica per device: the batch axis is the only sharded axis,
        as the DeepSeek ModuleV3 port's DP forward does -- each replica
        gets its own rows, with the offsets rebased into its local frame.

        Args:
            h: The replicated residual stream over the merged batch.
            input_row_offsets: The merged batch's ragged offsets.
            host_row_offsets: The merged offsets on the host, whose bounds
                the split slices in int64.
            data_parallel_splits: Per-replica request boundaries.
        """
        assert host_row_offsets is not None
        assert data_parallel_splits is not None
        batch = DataParallelBatch(
            # The split slices bounds in int64, so the host offsets cross
            # as int64, as MiniMax-M2's graph passes them.
            host_input_row_offsets=host_row_offsets.cast(DType.int64),
            splits=data_parallel_splits,
        )
        return split_replicas(h, input_row_offsets, batch)

    def _gather_last_rows(self, h: Tensor, input_row_offsets: Tensor) -> Tensor:
        """Gathers each request's last row from the ragged batch.

        Under data parallelism each replica's offsets address only its own
        rows, so the gather runs per replica. With replicated (TP) rows the
        offsets are replicated on the mesh, so the plain gather places
        itself.
        """
        if self.dp_attention:
            return gather_last_tokens(h, input_row_offsets)
        return F.gather(h, input_row_offsets[1:] - 1, axis=0)

    def _gather_trailing_rows(
        self, h: Tensor, input_row_offsets: Tensor, distance: Tensor
    ) -> Tensor:
        """Gathers each request's trailing rows from the ragged batch.

        ``distance`` counts back from each request's last row, so a
        ``[count]`` range gathers the trailing ``count`` rows. Under data
        parallelism ``input_row_offsets`` is rebased into each replica's
        local frame, so its values address only that replica's own rows;
        the gather runs per shard, never through the auto-sharded
        ``F.gather``, which would reshard the offsets across replicas.

        Args:
            h: The rows to gather from.
            input_row_offsets: Ragged offsets of ``h``'s batch.
            distance: How far back each gathered row sits from its
                request's last row, as a ``[count]`` range.
        """
        if not self.dp_attention:
            indices = (input_row_offsets[1:].unsqueeze(-1) - distance).reshape(
                (-1,)
            )
            return F.gather(h, indices, axis=0)

        def _trailing(
            h: TensorValue, offsets: TensorValue, dist: TensorValue
        ) -> TensorValue:
            indices = (ops.unsqueeze(offsets[1:], -1) - dist).reshape((-1,))
            return ops.gather(h, indices, axis=0)

        # The rule-less body runs on each device's own rows; the result
        # keeps h's placements, so the head can gather it onto the mesh.
        return F.functional(_trailing)(
            h, input_row_offsets, distance
        ).rebind_mapping(h.mapping)

    def _embed(
        self, tokens: Tensor, vision: VisionInputs[Tensor] | None
    ) -> Tensor:
        """Embeds the tokens, with the media rows at their placeholders.

        It runs before the replica split, because the scatter indices
        address the whole batch.
        """
        h = self.embed_tokens(tokens)
        if vision is None:
            return h
        return F_merge_multimodal_embeddings(
            h, vision.embeddings, vision.scatter_indices
        )

    def _forward(
        self,
        tokens: Tensor,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
        *kv_inputs: Tensor,
        ep: EPBuffers | None = None,
        vision: VisionInputs[Tensor] | None = None,
    ) -> ModuleV3Outputs:
        """Runs the language graph over tokens and its KV inputs."""
        if self.return_logits == ReturnLogits.VARIABLE:
            # Only `verify` builds the variable-logits range, from a host
            # count. This graph's count would land on the device, which
            # `F.range` rejects.
            raise NotImplementedError(
                "MiMo-V2 returns a variable number of logits only from its"
                " speculative verify pass"
            )
        del return_n_logits
        row_offsets = input_row_offsets
        # Under DP attention the two batch-split tensors sit between the
        # batch inputs and the KV leaves, as the symbolic inputs declare
        # them: peel them before the KV tree.
        data_parallel_splits: Tensor | None = None
        host_row_offsets: Tensor | None = None
        if self.dp_attention:
            data_parallel_splits = kv_inputs[0]
            host_row_offsets = kv_inputs[1]
            kv_inputs = kv_inputs[2:]
        kv_iter = iter(kv_input_values(kv_inputs))
        # One entry per device, in declaration order: sliding, then full.
        sliding_kv, full_kv = self.kv_params.unflatten_basic_kv_tree(kv_iter)
        tokens, input_row_offsets = self._place(tokens, input_row_offsets)
        kv_by_group = {SLIDING: list(sliding_kv), FULL: list(full_kv)}

        h = self._embed(tokens, vision)
        if self.dp_attention:
            # The forward and the spec target's verify split through the
            # same helper, so the two cannot drift.
            h, input_row_offsets = self._split_replica_batch(
                h, input_row_offsets, host_row_offsets, data_parallel_splits
            )
        freqs_cis = {
            group: rope.freqs_cis.cast(h.dtype).to(h.mesh)
            for group, rope in self.ropes.items()
        }
        for i, layer in enumerate(self.layers):
            group = self._layer_groups[i]
            h = layer(
                h,
                kv_by_group[group],
                freqs_cis[group],
                input_row_offsets,
                ep,
            )

        # One projection and one gather serve both outputs when ALL logits
        # are requested: the head runs once on the full hidden states and
        # the last rows are gathered for the sampler. For LAST_TOKEN the
        # head runs once on just the rows the sampler needs. The gather
        # runs per shard: under data parallelism each replica's row
        # offsets are rebased into its own rows, so the auto-sharded
        # F.gather would reshard the offsets across replicas.
        logits: Tensor | None = None
        offsets: Tensor | None = None
        last: Tensor
        if self.return_logits == ReturnLogits.ALL:
            if self.dp_attention:
                # The rows are sharded along the same axis the head's
                # weight shards on, and `logits` covers every replica while
                # `local_shards[0]` holds only replica 0's -- the echo path
                # would read truncated rows against whole-batch offsets.
                raise NotImplementedError(
                    "MiMo-V2 returns ALL logits from one sharded batch only"
                    " on a tensor-parallel build; request last-token logits"
                    " under data parallelism"
                )
            all_logits = self._logits(h)
            last = self._gather_last_rows(
                all_logits, input_row_offsets
            ).local_shards[0]
            logits = all_logits.local_shards[0]
            offsets = row_offsets
        else:
            last_rows = self._gather_last_rows(h, input_row_offsets)
            if self.dp_attention:
                # The head runs on the mesh, so the per-replica rows gather
                # onto it first; the sampler reads one shard's logits.
                last_rows = gather_replica_rows(last_rows)
            last = self._logits(last_rows).local_shards[0]
        return ModuleV3Outputs(
            next_token_logits=last, logits=logits, logit_offsets=offsets
        )


class _MiMoV2SpecTarget(_MiMoV2):
    """MiMo-V2 as a speculative target: a verify pass, not a forward.

    The base module returns neither variable logits nor hidden states: its
    ``F.range`` count would land on the device, and its per-device taps are a
    speculative-decode concern. Both are built here instead, where the verify
    hands the count in from the host and the taps reach the drafter's ``fc``
    without leaving the graph.

    Under data-parallel attention the verify splits the merged batch over
    the one-device replicas with the base forward's split helper, and the
    routed experts' EP buffers thread through every MoE layer, as the base
    forward does.
    """

    def __init__(
        self,
        config: MiMoV2Config,
        ep_config: EPConfig | None = None,
    ) -> None:
        if not config.target_layer_ids:
            raise ValueError(
                "MiMo-V2 DFlash: the spec target captures its taps at the"
                " drafter's target_layer_ids, which are unset."
            )
        if config.target_layer_ids != sorted(config.target_layer_ids):
            raise ValueError(
                "MiMo-V2 DFlash: the target captures its taps in layer order;"
                f" got target_layer_ids {config.target_layer_ids}."
            )
        # Build with the base's narrow ABI and widen after: the base module
        # refuses hidden states at build, and the verify pass is the only
        # consumer of the wide ones. The base's NONE guard narrows the
        # attributes to the literal, so the widening needs the cast comments.
        super().__init__(
            replace(
                config,
                return_logits=ReturnLogits.LAST_TOKEN,
                return_hidden_states=ReturnHiddenStates.NONE,
            ),
            ep_config,
        )
        self.return_logits = ReturnLogits.VARIABLE
        self.return_hidden_states = ReturnHiddenStates.SELECTED_LAYERS
        self.target_layer_ids = list(config.target_layer_ids)
        self._target_layers = set(self.target_layer_ids)

    def verify(
        self,
        tokens: Tensor,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
        kv_by_group: Mapping[str, Sequence[PagedCacheValues]],
        ep: EPBuffers | None = None,
        verify_lengths: Tensor | None = None,
        merged_live_ends: Tensor | None = None,
        vision: VisionInputs[Tensor] | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        """Runs the target over the merged rows, at verify width.

        Without data parallelism; :meth:`replica_verify` serves it.

        Args:
            tokens: The single-device merged tokens, ``[merged_seq_len]``.
            return_n_logits: How many trailing rows of each request score
                logits; a host tensor, as the logit range needs.
            input_row_offsets: The single-device ragged offsets.
            kv_by_group: The target's caches, one per device per KV group,
                keyed ``sliding_attention`` and ``full_attention``.
            ep: The exchange's buffers, when the routed experts serve
                expert parallelism.
            verify_lengths: Each row's own draft count, when the step
                verifies a different number of drafts per row.
            merged_live_ends: Each row's live end in the merged frame,
                when the merge can park filler behind it.
            vision: The media rows and their positions in the merged rows.
                Only a step that verifies no drafts carries them, so the
                positions the scheduler gave for the prompt rows hold.

        Returns:
            The ``[batch * count, vocab]`` float32 logits and the residual
            stream after each tapped layer, in layer order, both replicated
            over tensor parallelism.
        """
        h, offsets, global_offsets, taps = self._verify_stream(
            tokens, input_row_offsets, kv_by_group, ep, None, None, vision
        )
        if verify_lengths is not None:
            rows, _ = gather_verify_prefix(
                h,
                offsets,
                verify_lengths,
                return_n_logits,
                h.mesh,
                live_ends=self._live_ends(
                    merged_live_ends, global_offsets, None, 1
                ),
            )
        else:
            rows = self._trailing_rows(h, offsets, return_n_logits)
        return self._logits(rows), taps

    def replica_verify(
        self,
        tokens: Tensor,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
        kv_by_group: Mapping[str, Sequence[PagedCacheValues]],
        ep: EPBuffers | None,
        host_merged_offsets: Tensor,
        data_parallel_splits: Tensor,
        verify_lengths: Tensor | None,
        merged_live_ends: Tensor | None,
        data_parallel_degree: int,
        vision: VisionInputs[Tensor] | None = None,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Runs the target over the merged rows under data parallelism.

        Each replica verifies its own rows against its own cache, and the
        head split over every device hands each replica only its own rows'
        logits
        (:func:`~max.nn.common_layers.lm_head.vocab_parallel_logits`).

        Args:
            tokens: As :meth:`verify` takes them.
            return_n_logits: As :meth:`verify` takes them.
            input_row_offsets: As :meth:`verify` takes them.
            kv_by_group: As :meth:`verify` takes them.
            ep: As :meth:`verify` takes them.
            host_merged_offsets: The merged offsets on the host; the split
                helper slices its bounds in int64.
            data_parallel_splits: Per-replica batch boundaries.
            verify_lengths: As :meth:`verify` takes them.
            merged_live_ends: As :meth:`verify` takes them.
            data_parallel_degree: The replicas the batch splits across.
            vision: As :meth:`verify` takes them.

        Returns:
            One ``[replica rows * count, vocab]`` float32 logits tensor per
            replica, on its device, and the residual stream after each
            tapped layer, sharded per replica.
        """
        h, offsets, global_offsets, taps = self._verify_stream(
            tokens,
            input_row_offsets,
            kv_by_group,
            ep,
            host_merged_offsets,
            data_parallel_splits,
            vision,
        )
        if verify_lengths is not None:
            rows = replica_verify_prefix(
                h,
                offsets,
                verify_lengths,
                data_parallel_splits,
                return_n_logits,
                h.mesh,
                data_parallel_degree,
                live_ends=self._live_ends(
                    merged_live_ends,
                    global_offsets,
                    data_parallel_splits,
                    data_parallel_degree,
                ),
            )
        else:
            rows = self._trailing_rows(h, offsets, return_n_logits)
        return self._replica_logits(rows), taps

    def _verify_stream(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        kv_by_group: Mapping[str, Sequence[PagedCacheValues]],
        ep: EPBuffers | None,
        host_merged_offsets: Tensor | None,
        data_parallel_splits: Tensor | None,
        vision: VisionInputs[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        """Returns the last layer's rows at verify width.

        Under data parallelism each replica keeps its own rows. Also returns
        their offsets, the merged batch's offsets, and the residual stream
        after each tapped layer.
        """
        tokens, input_row_offsets = self._place(tokens, input_row_offsets)
        h = self._embed(tokens, vision)
        global_offsets = input_row_offsets
        if self.dp_attention:
            assert host_merged_offsets is not None
            assert data_parallel_splits is not None
            # The base forward's own split, so the two cannot drift: each
            # replica verifies its own rows against its own cache.
            h, input_row_offsets = self._split_replica_batch(
                h, input_row_offsets, host_merged_offsets, data_parallel_splits
            )
        freqs_cis = {
            group: rope.freqs_cis.cast(h.dtype).to(h.mesh)
            for group, rope in self.ropes.items()
        }
        taps: list[Tensor] = []
        for i, layer in enumerate(self.layers):
            group = self._layer_groups[i]
            h = layer(
                h,
                kv_by_group[group],
                freqs_cis[group],
                input_row_offsets,
                ep,
            )
            if i in self._target_layers:
                taps.append(h)
        return h, input_row_offsets, global_offsets, taps

    def _live_ends(
        self,
        merged_live_ends: Tensor | None,
        global_offsets: Tensor,
        data_parallel_splits: Tensor | None,
        data_parallel_degree: int,
    ) -> Tensor | None:
        """Returns the rows' live ends, placed like their offsets.

        The anchored merge parks filler behind each row's live end, so the
        prefix gather reads the live ends.
        """
        if merged_live_ends is None:
            return None
        return _replica_live_ends(
            merged_live_ends,
            global_offsets,
            data_parallel_splits,
            global_offsets.mesh,
            data_parallel_degree,
        )

    def _trailing_rows(
        self, h: Tensor, offsets: Tensor, return_n_logits: Tensor
    ) -> Tensor:
        """Each request's trailing ``return_n_logits`` rows of ``h``."""
        # The count is a host tensor, so `F.range` takes it; a device count it
        # would reject.
        distance = F.range(
            return_n_logits[0],
            0,
            -1,
            out_dim="return_n_logits_range",
            dtype=DType.int64,
            device=h.mesh,
        )
        return self._gather_trailing_rows(h, offsets, distance)

    def draft_logits(self, h: Tensor) -> Tensor:
        """The target's head over the drafter's own final-norm output.

        The drafter normalizes its block before this head reads it, so the
        target's final norm must not run again.
        """
        logits = self.lm_head(h)
        return F.allgather(logits, tensor_axis=-1).cast(DType.float32)


class MiMoV2Decoder(_MiMoV2SpecTarget):
    """MiMo-V2 registered through the shared decoder role.

    The registered graph keeps the name the precompiled MEFs and Mach's
    registry use, and the input order the existing graph declares: the
    DP batch-split tensors between the batch inputs and the KV leaves,
    with the EP tree last.
    """

    graph_name: ClassVar[str] = "MiMoV2"
    supports_data_parallel: ClassVar[bool] = True
    consumes_vision: ClassVar[bool] = True
    # A config with no ``vision_config`` builds no tower, so its graph takes
    # no ``vision`` input and keeps its layout.
    input_layout: ClassVar[tuple[str, ...]] = (
        "tokens",
        "return_n_logits",
        "input_row_offsets",
        "data_parallel_splits",
        "host_input_row_offsets",
        "kv",
        "vision",
        "ep",
    )

    def __init__(self, config: MiMoV2Config) -> None:
        if config.return_hidden_states == ReturnHiddenStates.SELECTED_LAYERS:
            super().__init__(config, config.ep_config)
        else:
            _MiMoV2.__init__(self, config, config.ep_config)

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        """Runs the shared semantic batch in the existing physical order."""
        split_inputs: tuple[Tensor, ...] = ()
        if self.dp_attention:
            assert inputs.data_parallel_splits is not None
            assert inputs.host_input_row_offsets is not None
            split_inputs = (
                inputs.data_parallel_splits,
                inputs.host_input_row_offsets,
            )
        return self._forward(
            inputs.tokens,
            inputs.return_n_logits,
            inputs.input_row_offsets,
            *split_inputs,
            *tree.leaves(inputs.kv),
            ep=inputs.ep,
            vision=inputs.vision,
        )
