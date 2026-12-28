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

"""Implements the Llama3 model using the ModuleV3 API."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import ClassVar

from max import functional as F
from max import tree
from max.dtype import DType
from max.graph import DeviceRef
from max.nn import Module
from max.nn.common_layers.attention import AttentionWithRope
from max.nn.common_layers.kv_cache import per_device_caches
from max.nn.common_layers.mlp import MLP
from max.nn.embedding import Embedding
from max.nn.kv_cache import (
    KVCacheParamInterface,
    PagedCacheValues,
)
from max.nn.linear import Linear
from max.nn.norm import LayerNorm, RMSNorm
from max.nn.outputs import LogitRows
from max.nn.sequential import ModuleList
from max.pipelines.lib.output_tail import (
    AllRows,
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TailRows,
    TapRecorder,
    finish_logits,
    replica_last_rows,
    unified_tail,
)
from max.pipelines.lib.role_contracts import RowDecoderInputs
from max.pipelines.lib.utils import split_replicated_batch
from max.pipelines.lora import LoRATargetModule
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded

from .layers.mlp import LlamaStackedMLP
from .layers.rotary_embedding import (
    Llama3RotaryEmbedding,
    LongRoPERotaryEmbedding,
)
from .layers.transformer_block import LlamaTransformerBlock
from .lora import LLAMA3_LORA_TARGETS
from .model_config import Llama3Config


class Llama3TextModel(
    Module[[Tensor, PagedCacheValues, LogitRowsArg, Tensor], TailOutputs]
):
    """The Llama3 language model.

    Decoder-only Transformer with SwiGLU MLP, rotary embeddings,
    and grouped-query attention.
    """

    def __init__(self, config: Llama3Config) -> None:
        super().__init__()
        self.devices = config.devices

        # Create RoPE embedding.
        rope: Llama3RotaryEmbedding | LongRoPERotaryEmbedding
        if config.longrope_scaling_params is not None:
            rope = LongRoPERotaryEmbedding(
                dim=config.hidden_size,
                n_heads=config.num_attention_heads,
                theta=config.rope_theta,
                max_seq_len=config.max_seq_len,
                device=config.devices[0].to_device(),
                head_dim=Llama3Config.get_head_dim_from_config(config),
                interleaved=config.interleaved_rope_weights,
                scaling_params=config.longrope_scaling_params,
            )
        else:
            rope = Llama3RotaryEmbedding(
                dim=config.hidden_size,
                n_heads=config.num_attention_heads,
                theta=config.rope_theta,
                max_seq_len=config.max_seq_len,
                device=config.devices[0].to_device(),
                head_dim=Llama3Config.get_head_dim_from_config(config),
                interleaved=config.interleaved_rope_weights,
                scaling_params=config.rope_scaling_params,
            )

        # Select norm type.
        create_norm: Callable[..., Module[[Tensor], Tensor]]
        if config.norm_method == "rms_norm":
            if config.rms_norm_eps is None:
                raise ValueError(
                    "rms_norm_eps cannot be None for model that uses RMSNorm."
                )
            create_norm = functools.partial(
                RMSNorm, config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            create_norm = functools.partial(
                LayerNorm,
                config.hidden_size,
                elementwise_affine=config.norm_elementwise_affine,
            )

        self.embed_tokens = Embedding(
            config.vocab_size,
            dim=config.hidden_size,
        )

        self.norm = create_norm()

        self.tie_word_embeddings = config.tie_word_embeddings
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = Linear(
                in_dim=config.hidden_size,
                out_dim=config.vocab_size,
                bias=False,
            )

        # Build transformer layers.
        layers = []
        for i in range(config.num_hidden_layers):
            mlp: MLP | LlamaStackedMLP
            if config.stacked_mlp:
                mlp = LlamaStackedMLP(
                    hidden_dim=config.hidden_size,
                    feed_forward_length=config.intermediate_size,
                )
            else:
                mlp = MLP(
                    hidden_dim=config.hidden_size,
                    feed_forward_length=config.intermediate_size,
                )

            layers.append(
                LlamaTransformerBlock(
                    attention=AttentionWithRope(
                        rope=rope,
                        num_attention_heads=config.num_attention_heads,
                        num_key_value_heads=config.num_key_value_heads,
                        hidden_size=config.hidden_size,
                        kv_params=config.kv_params,
                        layer_idx=i,
                        scale=config.attention_multiplier,
                        has_bias=config.attention_bias,
                        stacked_qkv=config.stacked_qkv,
                        clip_qkv=config.clip_qkv,
                    ),
                    mlp=mlp,
                    input_layernorm=create_norm(),
                    post_attention_layernorm=create_norm(),
                    residual_multiplier=config.residual_multiplier,
                )
            )

        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.layers = ModuleList(layers)
        self.kv_params = config.kv_params
        self.taps = tuple(config.taps)
        self.logit_row_kind = config.logit_row_kind
        self.embedding_multiplier = config.embedding_multiplier
        self.logits_scaling = config.logits_scaling

    def _compute_logits(self, h: Tensor) -> Tensor:
        """Compute logits from hidden states, handling weight tying."""
        if self.tie_word_embeddings:
            return h @ self.embed_tokens.weight.T
        assert self.lm_head is not None
        return self.lm_head(h)

    def embed(self, tokens: Tensor) -> Tensor:
        """Embeds tokens with the checkpoint's input scale."""
        h = self.embed_tokens(tokens)
        if self.embedding_multiplier != 1.0:
            h = h * float(self.embedding_multiplier)
        return h

    def project_logits(self, h: Tensor) -> Tensor:
        """Projects normalized rows to logits.

        A logits scale, when the checkpoint sets one, divides in float32.
        """
        logits = self._compute_logits(h)
        if self.logits_scaling != 1.0:
            logits = logits.cast(DType.float32) / self.logits_scaling
        return logits

    def _head(self) -> LogitsHead:
        return LogitsHead(
            norm=self.norm,
            project=self._compute_logits,
            scaling=self.logits_scaling,
        )

    def forward(
        self,
        tokens: Tensor,
        kv_collection: PagedCacheValues,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
    ) -> TailOutputs:
        """Runs the text model over the graph inputs."""
        h = self.embed(tokens)

        rec = TapRecorder(self.taps)

        # Run through transformer layers.
        for idx, layer in enumerate(self.layers):
            layer_idx_tensor = F.constant(idx, DType.uint32, device=h.device)
            h = layer(
                layer_idx_tensor,
                h,
                kv_collection,
                input_row_offsets=input_row_offsets,
            )
            h = rec(idx, h)

        return unified_tail(
            h,
            logit_rows,
            rec,
            self._head(),
            # Each replica is one replica to the tail, so DP stays degree 1.
            rows=TailRows(self.logit_row_kind),
            input_row_offsets=input_row_offsets,
        )


class Llama3(Module[..., TailOutputs]):
    """The Llama3 model.

    Top-level wrapper that unflattens the variadic KV cache arguments
    and delegates to :class:`Llama3TextModel`.
    """

    def __init__(
        self,
        config: Llama3Config,
        kv_params: KVCacheParamInterface,
    ) -> None:
        super().__init__()
        self.language_model = Llama3TextModel(config)
        self.config = config
        self.kv_params = kv_params

    def forward(
        self,
        tokens: Tensor,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
        *variadic_args: Tensor,
    ) -> TailOutputs:
        """Unflattens the KV inputs, then runs the text model."""
        kv_collections = per_device_caches(self.kv_params, variadic_args)
        return self.language_model(
            tokens, kv_collections[0], logit_rows, input_row_offsets
        )


def _replica(module: Llama3TextModel, index: int) -> Llama3TextModel:
    """Returns ``module`` with each tensor replaced by its shard on one device.

    The module's weights are replicated over the data-parallel mesh, so the
    shard is a whole copy, and the replica runs on that device alone.
    """
    return tree.map(
        lambda tensor: tensor.local_shards[index],
        module,
        leaf=Tensor,
        shared=True,
    )


def _dp_mesh(devices: list[DeviceRef]) -> DeviceMesh:
    """Returns the data-parallel mesh, one replica per device."""
    return DeviceMesh(
        tuple(device.to_device() for device in devices),
        (len(devices),),
        ("dp",),
    )


def _split_batch(
    devices: list[DeviceRef], inputs: RowDecoderInputs
) -> tuple[list[tuple[Tensor, Tensor]], Tensor]:
    """Returns each replica's tokens and row offsets, and the offsets whole.

    Each pair is on its replica's device; the offsets tensor keeps their
    placement across the replicas.

    The batch arrives on the first device, and a broadcast collective copies
    it to the others. A transfer would make each device's stream wait on the
    first's, which device graph capture refuses: it captures every device's
    stream as its own graph.
    """
    assert inputs.host_input_row_offsets is not None
    assert inputs.data_parallel_splits is not None
    mesh = _dp_mesh(devices)
    tokens, row_offsets = split_replicated_batch(
        F.distributed_broadcast(inputs.tokens, mesh),
        F.distributed_broadcast(inputs.input_row_offsets, mesh),
        inputs.host_input_row_offsets.cast(DType.int64),
        inputs.data_parallel_splits,
        DeviceMapping(mesh, (Sharded(0),)),
    )
    pairs = list(
        zip(tokens.local_shards, row_offsets.local_shards, strict=True)
    )
    return pairs, row_offsets


@F.functional
def _join_logits(devices: list[DeviceRef], logits: list[Tensor]) -> Tensor:
    """Returns the replicas' logits joined on the first device.

    An allgather, not a transfer, joins them, for the same reason as the
    broadcast in :func:`_split_batch`. A decoder called eagerly joins real
    logits, so the join opens its own realization context for that.
    """
    per_replica = Tensor.from_shard_values(
        logits, DeviceMapping(_dp_mesh(devices), (Sharded(0),))
    )
    return finish_logits(F.allgather(per_replica, mesh_axis="dp"))


class Llama3Decoder(Module[[RowDecoderInputs], TailOutputs]):
    """The Llama 3 decoder, registered for the ``DECODER`` role.

    On several devices each device runs a whole replica of
    :class:`Llama3TextModel` over its own slice of the batch.

    Raises:
        ValueError: If it runs on several devices without one data-parallel
            replica per device, a data-parallel deployment stages verify
            rows, or a data-parallel step declares a per-device tap.
    """

    graph_name: ClassVar[str] = "Llama3"
    lora_targets: ClassVar[tuple[LoRATargetModule, ...]] = LLAMA3_LORA_TARGETS
    supports_data_parallel: ClassVar[bool] = True

    def __init__(self, config: Llama3Config) -> None:
        super().__init__()
        num_replicas = config.kv_params.data_parallel_degree
        if num_replicas != len(config.devices):
            raise ValueError(
                "Llama 3 on ModuleV3 has no tensor parallelism: run one "
                f"data-parallel replica per device, not {num_replicas} over "
                f"{len(config.devices)} devices"
            )
        if num_replicas > 1 and config.logit_row_kind is LogitRows.VERIFY:
            raise ValueError(
                "Llama 3 data parallelism cuts each replica's frame as last "
                "or all rows, so it serves no verify rows"
            )
        self.language_model = Llama3TextModel(config)
        self.kv_params = config.kv_params
        self.logit_row_kind = config.logit_row_kind
        self.devices = config.devices

    def forward(self, inputs: RowDecoderInputs) -> TailOutputs:
        """Runs each replica over its sequences, then joins their logits."""
        kv_collections = per_device_caches(self.kv_params, inputs.kv)
        if inputs.data_parallel_splits is None:
            return self.language_model(
                inputs.tokens,
                kv_collections[0],
                inputs.logit_rows,
                inputs.input_row_offsets,
            )
        if any(tap.per_device for tap in self.language_model.taps):
            # The join below gathers one copy, so a per-device tap would
            # serve device 0's shard as every device's.
            raise ValueError(
                "data parallelism serves no per-device tap; each replica's"
                f" rows are gathered into one copy, got {self.language_model.taps}"
            )
        batches, split_offsets = _split_batch(self.devices, inputs)
        rows: Sequence[LogitRowsArg]
        if self.logit_row_kind is LogitRows.ALL:
            rows = [AllRows() for _ in batches]
        else:
            rows = replica_last_rows(
                split_offsets, _dp_mesh(self.devices), len(self.devices)
            ).local_shards
        outputs_per_replica: list[TailOutputs] = []
        for index, (tokens, input_row_offsets) in enumerate(batches):
            outputs_per_replica.append(
                _replica(self.language_model, index)(
                    tokens,
                    kv_collections[index],
                    rows[index],
                    input_row_offsets,
                )
            )
        # A DP tap request returns each replica's taps joined in replica
        # order, like the logits.
        hidden_states = tuple(
            _join_logits(self.devices, list(taps))
            for taps in zip(
                *(outputs.hidden_states for outputs in outputs_per_replica),
                strict=True,
            )
        )
        return TailOutputs(
            logits=_join_logits(
                self.devices,
                [outputs.logits for outputs in outputs_per_replica],
            ),
            hidden_states=hidden_states,
        )
