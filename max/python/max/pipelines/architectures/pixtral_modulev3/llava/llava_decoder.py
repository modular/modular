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
"""The LLaVA decoder stack."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn.embedding import Embedding
from max.nn.kv_cache import KVCacheParams, PagedCacheValues
from max.nn.linear import Linear
from max.nn.norm import RMSNorm
from max.nn.sequential import ModuleList
from max.pipelines.lib.output_tail import (
    LogitRowsArg,
    LogitsHead,
    TailOutputs,
    TapRecorder,
    unified_tail,
)
from max.tensor import Tensor

from ...llama3_modulev3.layers.transformer_block import LlamaTransformerBlock


class Transformer(
    Module[
        [Tensor, PagedCacheValues, LogitRowsArg, Tensor],
        TailOutputs,
    ]
):
    """The LLaVA decoder stack."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        layers: list[LlamaTransformerBlock],
        norm: RMSNorm,
        output: Linear,
        embedding: Embedding,
        kv_params: KVCacheParams,
        embedding_multiplier: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.layers = ModuleList(layers)
        self.norm = norm
        self.lm_head = output
        self.embed_tokens = embedding
        self.kv_params = kv_params
        self.embedding_multiplier = embedding_multiplier

    def forward(
        self,
        embeds: Tensor,
        kv_collection: PagedCacheValues,
        logit_rows: LogitRowsArg,
        input_row_offsets: Tensor,
    ) -> TailOutputs:
        """Transformer model consisting of TransformerBlock layers.

        Args:
            embeds: embeddings of the sequence of text tokens and possibly images.
                shape = [batch_size, n_patches, hidden_dim]
            kv_collection: Paged KV cache values.
            logit_rows: The rows to project, in this replica's local row space.
            input_row_offsets: Row offsets for ragged batching.
        """
        h = embeds

        for idx, layer in enumerate(self.layers):
            h = layer(
                F.constant(idx, DType.uint32, device=h.device),
                h,
                kv_collection,
                input_row_offsets=input_row_offsets,
            )

        return unified_tail(
            h,
            logit_rows,
            TapRecorder(()),
            LogitsHead(
                norm=self.norm,
                project=self.lm_head,
            ),
            input_row_offsets=input_row_offsets,
        )
