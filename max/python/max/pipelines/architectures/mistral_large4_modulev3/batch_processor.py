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
"""Input batching for the Mistral Large 4 ModuleV3 pipeline model."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.nn.kv_cache import KVCacheInputs
from max.nn.kv_cache.cache_params import KVCacheParamInterface
from max.pipelines.context import TextContext
from max.pipelines.lib.ep_initializer import EPInitializerLike
from max.pipelines.lib.interfaces.arch_config import ArchConfig
from max.pipelines.lib.interfaces.batch_processor import (
    BatchProcessorRuntime,
    ModuleV3SingleReplicaBatchProcessor,
    build_single_replica_ragged_token_arrays,
    modulev3_ragged_kv_symbolic_inputs,
    single_replica_context_batch,
)

from .inputs import MistralLarge4Inputs


class MistralLarge4BatchProcessor(
    ModuleV3SingleReplicaBatchProcessor[TextContext, MistralLarge4Inputs]
):
    """Ragged batching with the host context length and the EP buffers."""

    def __init__(
        self, config: ArchConfig, runtime: BatchProcessorRuntime
    ) -> None:
        super().__init__(config, runtime)
        self._ep_comm_initializer: EPInitializerLike | None = None
        self._batch_context_lengths = [
            Buffer.zeros(shape=[1], dtype=DType.int32)
        ]
        self._kv_cache_page_size = (
            runtime.pipeline_config.model.kv_cache.kv_cache_page_size
        )

    def bind_ep_comm_initializer(
        self, initializer: EPInitializerLike | None
    ) -> None:
        """Wires EP buffers created during model ``load_model``."""
        self._ep_comm_initializer = initializer

    def _ep_inputs(self) -> tuple[Buffer, ...]:
        if self._ep_comm_initializer is None:
            return ()
        return tuple(self._ep_comm_initializer.model_inputs())

    def _update_batch_context_lengths(
        self, context_batch: Sequence[TextContext]
    ) -> list[Buffer]:
        """Writes the batch's page-aligned KV context length in place."""
        page_size = self._kv_cache_page_size

        def align_length(length: int) -> int:
            return (length + page_size - 1) // page_size * page_size

        self._batch_context_lengths[0].to_numpy()[0] = sum(
            align_length(ctx.tokens.current_position) for ctx in context_batch
        )
        return self._batch_context_lengths

    def get_symbolic_inputs(
        self,
        *,
        kv_params: KVCacheParamInterface,
        device_refs: list[DeviceRef],
    ) -> list[TensorType | BufferType]:
        """Returns ModuleV3 symbolic inputs plus the host context length."""
        inputs: list[TensorType | BufferType] = list(
            modulev3_ragged_kv_symbolic_inputs(
                kv_params=kv_params,
                device_refs=device_refs,
            )
        )
        # Inserted right after input_row_offsets, where MistralLarge4.forward
        # reads it.
        inputs.insert(
            3, TensorType(DType.int32, shape=[1], device=DeviceRef.CPU())
        )
        return inputs

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> MistralLarge4Inputs:
        """Packs the ragged batch."""
        assert kv_cache_inputs is not None
        device0 = self.runtime.devices[0]
        context_batch = single_replica_context_batch(
            replica_batches, processor_name=type(self).__qualname__
        )
        if context_batch:
            tokens_np, offsets_np = build_single_replica_ragged_token_arrays(
                context_batch
            )
        else:
            tokens_np = np.empty(0, dtype=np.int64)
            offsets_np = np.zeros(1, dtype=np.uint32)

        return MistralLarge4Inputs(
            tokens=Buffer.from_numpy(tokens_np.astype(np.int64)).to(device0),
            input_row_offsets=Buffer.from_numpy(
                offsets_np.astype(np.uint32)
            ).to(device0),
            kv_cache_inputs=kv_cache_inputs,
            return_n_logits=Buffer.from_numpy(
                np.array([return_n_logits], dtype=np.int64)
            ),
            batch_context_lengths=self._update_batch_context_lengths(
                context_batch
            ),
            ep_inputs=self._ep_inputs(),
        )
