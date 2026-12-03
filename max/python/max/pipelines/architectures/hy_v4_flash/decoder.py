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
"""The registered Hy4-flash decoder role."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import ClassVar

from max import functional as F
from max import tree
from max.driver import Device
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.kv_cache import KVCacheParams, MultiKVCacheParams
from max.pipelines.lib.registration_runtime import ConstantInputs
from max.pipelines.lib.role_contracts import DecoderInputs, DecoderOutputs
from max.tensor import default_dtype

from .engram_init import table_name
from .engram_inputs import HYV4FlashEngramLookback
from .hy_v4_flash import HYV4FlashTextModel
from .layers.indexer import IndexCaches
from .model_config import HYV4FlashConfig


class HYV4FlashDecoder(Module[[DecoderInputs], DecoderOutputs]):
    """Runs Hy4-flash with the shared decoder input and output trees."""

    graph_name: ClassVar[str] = "HYV4Flash"
    # A fused speculative graph passes the Engram lookback past its own tail.
    composes_request_state: ClassVar[bool] = True

    def __init__(self, config: HYV4FlashConfig) -> None:
        super().__init__()
        assert isinstance(config.kv_params, MultiKVCacheParams)
        # The leaves are consumed in this order, as the config declares them.
        self.cache_params: list[KVCacheParams] = []
        for params in config.kv_params.children.values():
            assert isinstance(params, KVCacheParams)
            self.cache_params.append(params)
        # Unquantized parameters are bfloat16, with float32 weights declared
        # explicitly by their layers.
        self.num_tables = len(config.engram_layers)
        with default_dtype(DType.bfloat16):
            self.language_model = HYV4FlashTextModel(config)
        if self.language_model.embed_tokens.weight.mesh.num_devices > 1:
            self.language_model.shard()

    @classmethod
    def constant_inputs(
        cls, config: HYV4FlashConfig, *, devices: Sequence[Device]
    ) -> ConstantInputs:
        """Declares the Engram tables as pinned host buffers."""
        del cls, devices
        assert config.static_constants is not None
        return config.static_constants

    @classmethod
    def state_store(
        cls,
        config: HYV4FlashConfig,
        *,
        max_batch_size: int,
        devices: Sequence[Device],
    ) -> HYV4FlashEngramLookback:
        """Declares the tokens before each chunk as the step's one input."""
        del cls
        return HYV4FlashEngramLookback(
            config, max_batch_size=max_batch_size, devices=devices
        )

    def forward(self, inputs: DecoderInputs) -> DecoderOutputs:
        """Runs the decoder over the batch."""
        assert inputs.batch_context_lengths is not None
        assert inputs.state is not None
        (batch_context_length,) = inputs.batch_context_lengths
        (engram_lookback,) = tree.leaves(inputs.state)
        mesh = self.language_model.embed_tokens.weight.mesh
        tokens = inputs.tokens
        row_offsets = inputs.input_row_offsets
        if mesh.num_devices > 1:
            tokens, row_offsets, engram_lookback = (
                F.distributed_broadcast(t, mesh)
                for t in (tokens, row_offsets, engram_lookback)
            )
        values = iter(kv_input_values(inputs.kv))
        dsa, swa, token_key, pool = (
            PagedCacheValues.from_upstream(
                params.unflatten_kv_inputs(values), tokens.mapping
            )
            for params in self.cache_params
        )
        assert isinstance(inputs.constants, Mapping)
        engram_tables = [
            inputs.constants[table_name(ordinal)]
            for ordinal in range(self.num_tables)
        ]
        outputs = self.language_model(
            tokens,
            row_offsets,
            batch_context_length,
            dsa,
            swa,
            IndexCaches(token_key=token_key, pool=pool),
            engram_lookback,
            engram_tables,
        )
        device = mesh.devices[0]
        logits = outputs.logits
        # The input offsets are already on the first device, unlike their
        # broadcast copies.
        offsets = (
            inputs.input_row_offsets
            if outputs.logit_offsets is not None
            else None
        )
        return DecoderOutputs(
            next_token_logits=outputs.next_token_logits.to(device),
            logits=logits.to(device) if logits is not None else None,
            logit_offsets=offsets.to(device) if offsets is not None else None,
        )
