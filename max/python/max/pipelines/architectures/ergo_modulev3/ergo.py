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
"""Implements the Ergo model on ModuleV3.

Layers that agree on attention type and MLP type share one traced subgraph.
Everything else that differs between the layers of a group reaches the
subgraph as an operand.
"""

from __future__ import annotations

from collections.abc import Callable

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Module, as_subgraph
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.common_layers.linear import ColumnParallelLinear
from max.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.nn.embedding import Embedding
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.nn.outputs import ReturnLogits
from max.nn.sequential import ModuleList
from max.pipelines.lib.role_contracts import DecoderInputs, DecoderOutputs
from max.tensor import Tensor, default_dtype
from max.tensor.sharding import DeviceMapping

from .layers.norm import ErgoRMSNorm
from .layers.transformer_block import ErgoTransformerBlock
from .model_config import ErgoConfig


class Ergo(Module[[DecoderInputs], DecoderOutputs]):
    """The Ergo decoder stack, embeddings and LM head.

    Attention heads, the dense MLP, the shared experts and the LM head are
    tensor parallel over the mesh; each device holds whole routed experts.
    The routed experts are MXFP4, the embeddings and every norm and residual
    gate float32, and every other layer bfloat16.

    Args:
        config: The Ergo config, with the runtime applied.
    """

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__()
        if config.mesh is None:
            raise ValueError("Ergo needs a mesh: apply the runtime first")
        if config.return_logits not in (
            ReturnLogits.LAST_TOKEN,
            ReturnLogits.ALL,
        ):
            raise NotImplementedError(
                f"Ergo does not return {config.return_logits} logits."
            )
        kv_params = config.kv_params
        assert isinstance(kv_params, MultiKVCacheParams)
        self.return_logits = config.return_logits
        self.kv_params = kv_params
        self.mesh = config.mesh
        self.use_subgraphs = config.use_subgraphs

        # On an MXFP4 checkpoint the default dtype is the packed storage
        # dtype, so build in bfloat16; float32 parameters set their own dtype.
        with default_dtype(DType.bfloat16):
            # TODO(alycm): The reference computes the angles in float64.
            # Float32 angles lose phase as the position grows, about 0.06 rad
            # at position 1M. Fix it before the long-context accuracy gate.
            self.rope = RotaryEmbedding(
                dim=config.hidden_size,
                n_heads=config.num_attention_heads,
                theta=config.rope_theta,
                max_seq_len=config.max_seq_len,
                device=CPU(),
                head_dim=config.head_dim,
                interleaved=True,
            )
            with default_dtype(DType.float32):
                self.tok_embeddings = Embedding(
                    config.vocab_size, dim=config.hidden_size
                )
            self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
            self.output = ColumnParallelLinear(
                config.hidden_size, config.vocab_size, bias=False
            )

            counts = dict.fromkeys(kv_params.children, 0)
            self._layer_idx_in_cache: list[int] = []
            self._subgraph_names: list[str] = []
            layers = []
            for i, layer_type in enumerate(config.layer_types):
                self._layer_idx_in_cache.append(counts[layer_type])
                counts[layer_type] += 1
                self._subgraph_names.append(
                    f"ergo_{layer_type}_{config.mlp_layer_types[i]}_block"
                )
                leaf = kv_params.children[layer_type]
                assert isinstance(leaf, KVCacheParams)
                layers.append(ErgoTransformerBlock(config, i, leaf))
            self.layers = ModuleList(layers)
        self._layer_types = list(config.layer_types)

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        """Runs the model and returns float32 logits."""
        # Each device owns a whole cache, so the cache inputs are replicated
        # over the mesh.
        kv_mapping = DeviceMapping.replicated(self.mesh)
        kv_leaves = self.kv_params.unflatten_basic_kv_tree(
            iter(kv_input_values(inputs.kv))
        )
        kv_by_type = {
            layer_type: PagedCacheValues.from_upstream(leaf, kv_mapping)
            for layer_type, leaf in zip(
                self.kv_params.children, kv_leaves, strict=True
            )
        }
        tokens = F.distributed_broadcast(inputs.tokens, self.mesh)
        input_row_offsets = F.distributed_broadcast(
            inputs.input_row_offsets, self.mesh
        )

        h = self.tok_embeddings(tokens)
        freqs_cis = self.rope.freqs_cis.to(kv_mapping)
        for idx, layer in enumerate(self.layers):
            call: Callable[..., Tensor] = layer
            if self.use_subgraphs:
                call = as_subgraph(layer, name=self._subgraph_names[idx])
            h = call(
                F.constant(
                    self._layer_idx_in_cache[idx], DType.uint32, device=CPU()
                ),
                h,
                # The regroup moves rows between devices, so it reads the
                # whole weight from the host. At this level it is weight-only
                # work that init runs once per layer.
                layer.attention.wqkv.sharded(self.mesh),
                kv_by_type[self._layer_types[idx]],
                freqs_cis,
                input_row_offsets,
            )

        # The logits are replicated after the vocabulary gather, and the
        # sampler reads device 0's copy.
        last_logits = self._logits(
            F.gather(h, input_row_offsets[1:] - 1, axis=0)
        ).local_shards[0]
        if self.return_logits == ReturnLogits.ALL:
            return DecoderOutputs(
                next_token_logits=last_logits,
                logits=self._logits(h).local_shards[0],
                logit_offsets=input_row_offsets.local_shards[0],
            )
        return DecoderOutputs(next_token_logits=last_logits)

    def _logits(self, h: Tensor) -> Tensor:
        # TODO(alycm): Return float32 logits, as the reference does, once a
        # tuned SM100 row covers this bfloat16-input, float32-output shape.
        # Until then a float32 output runs vendor BLAS, not the Mojo matmul.
        normed = self.norm(h).cast(DType.bfloat16)
        logits = F.allgather(self.output(normed), tensor_axis=-1)
        return logits.cast(DType.float32)
