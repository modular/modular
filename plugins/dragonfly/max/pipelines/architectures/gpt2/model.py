# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""GPT-2 text-generation model for the Dragonfly serving path, on ModuleV3.

Every op is a stock op the QAIC kernel overlays implement (``mo.matmul``,
``mo.composite.reduce.layer_norm``, ``mo.gather``, ``attention.mha.ragged.paged``,
``kv_cache.rope_split_store.ragged.paged``). GPT-2 has no rotary embedding, so
``rope_split_store_ragged`` is fed an identity ``freqs_cis`` (cos=1, sin=0)
and absolute positions are added as learned ``wpe`` embeddings at the input.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from max import functional as F
from max import tree
from max.driver import CPU, Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, TensorType, TensorValue, ops
from max.graph.weights import Weights, WeightsAdapter
from max.nn import Embedding, LayerNorm, Linear, Module, ModuleList
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kernels import flash_attention_ragged, rope_split_store_ragged
from max.nn.kv_cache import (
    KVCacheInputs,
    KVCacheInputsPerDevice,
    KVCacheParamInterface,
    PagedCacheValues,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.context import TextContext
from max.pipelines.lib import (
    KVCacheConfig,
    ModelInputs,
    ModuleV3Outputs,
    ModuleV3PipelineModelWithKVCache,
    PipelineConfig,
)
from max.pipelines.lib.graph_specs import GraphSpec
from max.pipelines.lib.interfaces.batch_processor import (
    ModuleV3SingleReplicaBatchProcessor,
    single_replica_context_batch,
)
from max.pipelines.lib.memory_plan import MemoryPlan
from max.tensor import Tensor

from .model_config import GPT2Config

# QAIC kernel overlays, resolved relative to this file (this submodule mirrors
# the monorepo layout, so `max/kernels/src/qaic` sits four levels up). Embedded
# directly in the graph rather than threaded through a monorepo config field, so
# the serve path stays self-contained in the plugin.


def _identity_freqs_cis(
    max_pos: int, head_dim: int, dtype: DType
) -> np.ndarray:
    """RoPE table that applies no rotation: cos=1, sin=0 at every position.

    Built in the ``[max_pos, head_dim]`` interleaved ``(cos, sin)`` layout that
    ``rope_split_store_ragged`` reads with ``interleaved=False``.
    """
    table = np.zeros((max_pos, head_dim), dtype=dtype.to_numpy())
    table[:, 0::2] = 1.0  # cos lanes = 1; sin lanes (odd) stay 0.
    return table


def _rope_split_store_declarative_value(
    qkv: TensorValue,
    input_row_offsets: TensorValue,
    freqs_cis: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    n_heads: int,
    head_dim: int,
) -> TensorValue:
    """``rope_split_store_ragged`` through the Dragonfly-only declarative op, which
    takes only the operands its body reads.

    The built-in op also takes ``page_stride`` and the max lengths, which live
    on the host, and a declarative kernel's launch can't take a host pointer.
    """
    return ops.inplace_custom(
        "kv_cache.rope_split_store.ragged.paged.declarative",
        device=qkv.device,
        values=[
            qkv,
            input_row_offsets,
            freqs_cis,
            kv_collection.kv_blocks,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            layer_idx,
        ],
        out_types=[
            TensorType(
                dtype=qkv.dtype,
                shape=qkv.shape[:-1] + [n_heads * head_dim],
                device=qkv.device,
            )
        ],
        parameters={"interleaved": False},
    )[0].tensor


def _causal_attention_declarative_value(
    input: TensorValue,
    input_row_offsets: TensorValue,
    kv_collection: PagedCacheValues,
    layer_idx: TensorValue,
    scale: float,
) -> TensorValue:
    """Causal ``flash_attention_ragged`` through the Dragonfly-only declarative op,
    which takes only the operands its bodies read.

    The op is causal by default. The built-in op also takes ``page_stride``,
    the max lengths, the dispatch metadata and the mixed-step split record,
    which live on the host, and a declarative kernel's launch can't take a
    host pointer.
    """
    return ops.inplace_custom(
        "attention.mha.ragged.paged.declarative",
        device=input.device,
        values=[
            input,
            input_row_offsets,
            kv_collection.kv_blocks,
            kv_collection.cache_lengths,
            kv_collection.lookup_table,
            layer_idx,
            ops.constant(scale, dtype=DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[
            TensorType(
                dtype=input.dtype, shape=input.shape, device=input.device
            )
        ],
    )[0].tensor


_rope_split_store_declarative = F.functional(
    _rope_split_store_declarative_value
)
_causal_attention_declarative = F.functional(
    _causal_attention_declarative_value
)


class GPT2Attention(Module[..., Tensor]):
    """Multi-head causal attention over a paged KV cache (no RoPE)."""

    def __init__(self, config: GPT2Config, layer_idx: int) -> None:
        super().__init__()
        e = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.kv_params = config.kv_params
        self.layer_idx = layer_idx
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.declarative_kv_ops = config.declarative_kv_ops
        self.c_attn = Linear(e, 3 * e)
        self.c_proj = Linear(e, e)

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
    ) -> Tensor:
        layer_idx = F.constant(self.layer_idx, DType.uint32, device=CPU())
        qkv = self.c_attn(x)
        if self.declarative_kv_ops:
            xq = _rope_split_store_declarative(
                qkv,
                input_row_offsets,
                freqs_cis,
                kv_collection,
                layer_idx,
                self.n_heads,
                self.head_dim,
            ).rebind_mapping(qkv.mapping)
        else:
            xq = rope_split_store_ragged(
                kv_params=self.kv_params,
                qkv=qkv,
                input_row_offsets=input_row_offsets,
                freqs_cis=freqs_cis,
                kv_collection=kv_collection,
                layer_idx=layer_idx,
                n_heads=self.n_heads,
                interleaved=False,
            ).rebind_mapping(qkv.mapping)
        xq = xq.reshape((-1, self.n_heads, self.head_dim))
        if self.declarative_kv_ops:
            attn = _causal_attention_declarative(
                xq, input_row_offsets, kv_collection, layer_idx, self.scale
            ).rebind_mapping(xq.mapping)
        else:
            attn = flash_attention_ragged(
                self.kv_params,
                input=xq,
                kv_collection=kv_collection,
                layer_idx=layer_idx,
                input_row_offsets=input_row_offsets,
                mask_variant=MHAMaskVariant.CAUSAL_MASK,
                scale=self.scale,
            ).rebind_mapping(xq.mapping)
        return self.c_proj(attn.reshape((-1, self.n_heads * self.head_dim)))


class GPT2MLP(Module[[Tensor], Tensor]):
    """GPT-2 feed-forward: c_fc -> gelu(tanh) -> c_proj, both biased."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.c_fc = Linear(config.hidden_size, config.intermediate_size)
        self.c_proj = Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class GPT2Block(Module[..., Tensor]):
    """Pre-norm transformer block: x + attn(ln_1(x)); x + mlp(ln_2(x))."""

    def __init__(self, config: GPT2Config, layer_idx: int) -> None:
        super().__init__()
        e = config.hidden_size
        self.ln_1 = LayerNorm(e, eps=config.layer_norm_eps)
        self.attn = GPT2Attention(config, layer_idx)
        self.ln_2 = LayerNorm(e, eps=config.layer_norm_eps)
        self.mlp = GPT2MLP(config)

    def forward(
        self,
        x: Tensor,
        kv_collection: PagedCacheValues,
        input_row_offsets: Tensor,
        freqs_cis: Tensor,
    ) -> Tensor:
        x = x + self.attn(
            self.ln_1(x), kv_collection, input_row_offsets, freqs_cis
        )
        return x + self.mlp(self.ln_2(x))


class GPT2(Module[..., ModuleV3Outputs]):
    """The GPT-2 language model (single device, ragged paged KV).

    Returns only the last token's logits.
    """

    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        e = config.hidden_size
        self.wte = Embedding(config.vocab_size, dim=e)
        self.wpe = Embedding(config.max_position_embeddings, dim=e)
        self.layers = ModuleList(
            [GPT2Block(config, i) for i in range(config.num_hidden_layers)]
        )
        self.ln_f = LayerNorm(e, eps=config.layer_norm_eps)
        self.lm_head = Linear(e, config.vocab_size, bias=False)
        self.kv_params: KVCacheParamInterface = config.kv_params
        self.max_position_embeddings = config.max_position_embeddings
        self.head_dim = config.head_dim
        self.dtype = config.dtype

    def forward(
        self,
        tokens: Tensor,
        return_n_logits: Tensor,
        input_row_offsets: Tensor,
        position_ids: Tensor,
        *kv_args: Tensor,
    ) -> ModuleV3Outputs:
        kv_inputs = iter(x._graph_value for x in kv_args)
        kv_collection = tree.leaves(
            self.kv_params.unflatten_kv_inputs(kv_inputs),
            leaf=KVCacheInputsPerDevice,
        )[0]
        device = tokens.device
        freqs_cis = F.constant(
            _identity_freqs_cis(
                self.max_position_embeddings, self.head_dim, self.dtype
            ),
            device=CPU(),
        ).to(device)

        h = self.wte(tokens) + self.wpe(position_ids)
        for layer in self.layers:
            h = layer(h, kv_collection, input_row_offsets, freqs_cis)

        last_idx = (input_row_offsets[1:] - 1).to(CPU())
        last_h = F.gather(h.to(CPU()), last_idx, axis=0).to(device)
        last_logits = F.cast(self.lm_head(self.ln_f(last_h)), DType.float32)
        return ModuleV3Outputs(next_token_logits=last_logits)


@dataclasses.dataclass
class GPT2Inputs(ModelInputs):
    """Ragged graph inputs for GPT-2."""

    tokens: Buffer
    input_row_offsets: Buffer
    return_n_logits: Buffer
    # Set by GPT2BatchProcessor after the stock ragged batching.
    position_ids: Buffer | None = None

    @property
    def buffers(self) -> tuple[Buffer, ...]:
        """The step's buffers, in the graph's input order."""
        assert self.position_ids is not None
        return (
            self.tokens,
            self.return_n_logits,
            self.input_row_offsets,
            self.position_ids,
            *(
                tree.leaves(self.kv_cache_inputs)
                if self.kv_cache_inputs is not None
                else ()
            ),
        )


class GPT2BatchProcessor(
    ModuleV3SingleReplicaBatchProcessor[TextContext, GPT2Inputs]
):
    """Stock ragged batching plus each token's absolute position."""

    def get_symbolic_inputs(
        self,
        *,
        kv_params: KVCacheParamInterface,
        device_refs: list[DeviceRef],
    ) -> list[TensorType | BufferType]:
        """Returns the stock inputs with ``position_ids`` before the KV."""
        tokens, return_n_logits, row_offsets, *kv = super().get_symbolic_inputs(
            kv_params=kv_params, device_refs=device_refs
        )
        assert isinstance(tokens, TensorType)
        position_ids = TensorType(
            DType.uint32, tokens.shape, device=tokens.device
        )
        return [tokens, return_n_logits, row_offsets, position_ids, *kv]

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> GPT2Inputs:
        """Prepares the stock ragged inputs and the tokens' positions."""
        inputs = super().prepare_initial_token_inputs(
            replica_batches, kv_cache_inputs, return_n_logits
        )
        context_batch = single_replica_context_batch(
            replica_batches, processor_name=type(self).__qualname__
        )
        position_ids = np.concatenate(
            [
                np.arange(
                    ctx.tokens.processed_length,
                    ctx.tokens.processed_length + ctx.tokens.active_length,
                    dtype=np.uint32,
                )
                for ctx in context_batch
            ]
        )
        inputs.position_ids = Buffer.from_numpy(position_ids).to(
            self.runtime.devices[0]
        )
        return inputs

    def _make_inputs(
        self,
        *,
        tokens: Buffer,
        input_row_offsets: Buffer,
        return_n_logits: Buffer,
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer],
    ) -> GPT2Inputs:
        return GPT2Inputs(
            tokens=tokens,
            input_row_offsets=input_row_offsets,
            return_n_logits=return_n_logits,
            kv_cache_inputs=kv_cache_inputs,
        )


class GPT2PipelineModel(ModuleV3PipelineModelWithKVCache[TextContext]):
    """Servable GPT-2 on ModuleV3."""

    model_config_cls = GPT2Config
    batch_processor_cls = GPT2BatchProcessor

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        session: InferenceSession,
        devices: list[Device],
        kv_cache_config: KVCacheConfig,
        weights: Weights,
        *,
        memory_plan: MemoryPlan,
        adapter: WeightsAdapter | None = None,
        logit_row_kind: LogitRows = LogitRows.LAST,
        taps: tuple[TapSpec, ...] = (),
        max_batch_size: int = 1,
    ) -> None:
        # A bad config must fail before the base class compiles the graph.
        if taps or logit_row_kind is not LogitRows.LAST:
            raise ValueError("gpt2 returns last-token logits and no taps")
        super().__init__(
            pipeline_config,
            session,
            devices,
            kv_cache_config,
            weights,
            memory_plan=memory_plan,
            adapter=adapter,
            logit_row_kind=logit_row_kind,
            taps=taps,
            max_batch_size=max_batch_size,
        )

    def _create_model_config(self, state_dict: dict[str, Any]) -> GPT2Config:
        config = GPT2Config.initialize(
            self.pipeline_config, max_seq_len=self.max_seq_len
        )
        return config

    def _instantiate_module(self, model_config: GPT2Config) -> GPT2:
        module = GPT2(model_config)
        module.to(self.devices[0])
        return module

    def graph_specs(self, model_config: GPT2Config) -> dict[str, GraphSpec]:
        """Returns the stock decoder spec, compiled with the QAIC overlays."""
        return {
            role: dataclasses.replace(spec)
            for role, spec in super().graph_specs(model_config).items()
        }
