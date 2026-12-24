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
"""Input batching for DeepseekV3 pipeline models."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from max.driver import (
    Buffer,
    Usage,
)
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.nn.kv_cache import KVCacheInputs
from max.nn.kv_cache.cache_params import KVCacheParamInterface
from max.nn.legacy.comm.ep import EPCommInitializer
from max.pipelines.context import TextContext
from max.pipelines.lib.interfaces.arch_config import ArchConfig
from max.pipelines.lib.interfaces.batch_processor import (
    BatchProcessorRuntime,
    InputsT,
    RaggedBatchProcessor,
    process_ragged_kv_outputs,
    ragged_kv_symbolic_inputs,
)
from max.pipelines.lib.interfaces.pipeline_model import ModelOutputs
from max.pipelines.lib.utils import compute_data_parallel_splits
from max.support.algorithm import flatten2d

if TYPE_CHECKING:
    from .model import DeepseekV3Inputs


class DeepseekV3BatchProcessorBase(RaggedBatchProcessor[TextContext, InputsT]):
    """Ragged batching for DeepseekV3 with MLA context lengths and EP MoE.

    Self-contained ragged batching: per-device preallocated
    ``batch_context_lengths`` buffers that track page-aligned KV context
    length for MLA prefill, unconditional ``host_input_row_offsets``
    emission (required for MLA latent decode regardless of data-parallel
    degree), unconditional ``data_parallel_splits`` emission (always
    present in the DeepseekV3 graph ABI, even when DP == 1), and the EP
    MoE communication buffers.
    """

    def __init__(
        self,
        config: ArchConfig,
        runtime: BatchProcessorRuntime,
    ) -> None:
        super().__init__(config, runtime)
        self._batch_context_lengths = [
            Buffer.zeros(shape=[1], dtype=DType.int32)
            for _ in range(len(runtime.devices))
        ]
        self._kv_cache_page_size = (
            runtime.pipeline_config.model.kv_cache.kv_cache_page_size
        )
        self._ep_comm_initializer: EPCommInitializer | None = None

    def bind_ep_comm_initializer(
        self, initializer: EPCommInitializer | None
    ) -> None:
        """Wires EP buffers created during model ``load_model``."""
        self._ep_comm_initializer = initializer

    def _ep_inputs(self) -> tuple[Buffer, ...]:
        if self._ep_comm_initializer is None:
            return ()
        return tuple(self._ep_comm_initializer.model_inputs())

    def get_symbolic_inputs(
        self,
        *,
        kv_params: KVCacheParamInterface,
        device_refs: list[DeviceRef],
    ) -> list[TensorType | BufferType]:
        """The symbolic inputs one ragged step declares."""
        return ragged_kv_symbolic_inputs(
            kv_params=kv_params,
            device_refs=device_refs,
            include_signal_buffers=len(device_refs) > 1,
        )

    def _update_batch_context_lengths(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
    ) -> None:
        """Update per-device batch context lengths for MLA prefill.

        Computes the page-aligned sum of ``current_position`` for each DP
        replica and writes it into the preallocated CPU buffers in-place.
        When DP < num_devices (that is, TP only), broadcasts replica 0's value
        to all remaining device slots.

        Args:
            replica_batches: Batches of text contexts per DP replica.
        """
        dp = self.runtime.pipeline_config.model.data_parallel_degree
        page_size = self._kv_cache_page_size

        def align_length(length: int) -> int:
            return (length + page_size - 1) // page_size * page_size

        for i, batch in enumerate(replica_batches):
            curr_length = sum(
                align_length(ctx.tokens.current_position) for ctx in batch
            )
            self._batch_context_lengths[i][0] = curr_length

        if dp != len(self.runtime.devices):
            assert dp == 1
            for dev_idx in range(1, len(self.runtime.devices)):
                self._batch_context_lengths[dev_idx][0] = (
                    self._batch_context_lengths[0][0].item()
                )

    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> InputsT:
        """Prepare batch inputs for a DeepseekV3 forward pass.

        Args:
            replica_batches: One inner list per DP replica containing the
                :class:`TextContext` objects for that shard.
            kv_cache_inputs: Optional KV cache inputs (may be ``None`` during
                compilation warm-up).
            return_n_logits: Number of per-token logit rows to return.

        Returns:
            :class:`DeepseekV3Inputs` with tokens, row offsets, host offsets,
            batch context lengths, DP splits, signal buffers, and EP buffers.
        """
        dp = self.runtime.pipeline_config.model.data_parallel_degree
        if len(replica_batches) != dp:
            raise ValueError(
                "Number of replica batches must match data parallel degree"
            )

        device0 = self.runtime.devices[0]
        pinned = not device0.is_host

        self._update_batch_context_lengths(replica_batches)

        context_batch = flatten2d(replica_batches)

        tokens: Buffer
        device_input_row_offsets: Buffer
        host_input_row_offsets: Buffer

        if len(context_batch) == 0:
            if pinned:
                tokens = Buffer(
                    shape=[0],
                    dtype=DType.int64,
                    device=device0,
                    usage=Usage.STAGING | Usage.UNTRACKED,
                )
            else:
                tokens = Buffer(shape=[0], dtype=DType.int64, device=device0)
            host_input_row_offsets = Buffer.zeros(shape=[1], dtype=DType.uint32)
            if pinned:
                pinned_offsets: Buffer = Buffer.zeros(
                    shape=[1],
                    dtype=DType.uint32,
                    device=device0,
                    usage=Usage.STAGING | Usage.UNTRACKED,
                )
            else:
                pinned_offsets = Buffer.zeros(
                    shape=[1], dtype=DType.uint32, device=device0
                )
            device_input_row_offsets = pinned_offsets.to(device0)
        else:
            num_tokens = sum(ctx.tokens.active_length for ctx in context_batch)
            if pinned:
                tokens_host: Buffer = Buffer(
                    shape=(num_tokens,),
                    dtype=DType.int64,
                    device=device0,
                    usage=Usage.STAGING | Usage.UNTRACKED,
                )
            else:
                tokens_host = Buffer(
                    shape=(num_tokens,), dtype=DType.int64, device=device0
                )
            np.concatenate(
                [ctx.tokens.active for ctx in context_batch],
                out=tokens_host.to_numpy(),
            )
            tokens = tokens_host.to(device0)

            input_row_offsets_np = np.cumsum(
                [0] + [ctx.tokens.active_length for ctx in context_batch],
                dtype=np.uint32,
            )

            # FIXME GEX-3121: Using a pinned buffer as a graph CPU input
            # triggers a device-mismatch error.  Use a separate non-pinned
            # CPU buffer for the graph input slot.
            host_input_row_offsets = Buffer(
                shape=(len(context_batch) + 1,), dtype=DType.uint32
            )
            host_input_row_offsets.to_numpy()[:] = input_row_offsets_np[:]

            if pinned:
                pinned_offsets = Buffer(
                    shape=(len(context_batch) + 1,),
                    dtype=DType.uint32,
                    device=device0,
                    usage=Usage.STAGING | Usage.UNTRACKED,
                )
            else:
                pinned_offsets = Buffer(
                    shape=(len(context_batch) + 1,),
                    dtype=DType.uint32,
                    device=device0,
                )
            pinned_offsets.to_numpy()[:] = input_row_offsets_np[:]
            device_input_row_offsets = pinned_offsets.to(device0)

        data_parallel_splits = Buffer.from_numpy(
            compute_data_parallel_splits(replica_batches)
        )

        return self._make_mla_inputs(
            tokens=tokens,
            input_row_offsets=device_input_row_offsets,
            host_input_row_offsets=host_input_row_offsets,
            batch_context_lengths=self._batch_context_lengths,
            signal_buffers=list(self.runtime.signal_buffers),
            kv_cache_inputs=kv_cache_inputs,
            return_n_logits=Buffer.from_numpy(
                np.array([return_n_logits], dtype=np.int64)
            ),
            data_parallel_splits=data_parallel_splits,
            ep_inputs=self._ep_inputs(),
        )

    def process_outputs(
        self, outputs: Sequence[Buffer | object]
    ) -> ModelOutputs:
        """Turns the graph outputs into the batch's results."""
        return process_ragged_kv_outputs(
            outputs,
            logit_row_kind=self.runtime.logit_row_kind,
            taps=self.runtime.taps,
        )

    @abstractmethod
    def _make_mla_inputs(
        self,
        *,
        tokens: Buffer,
        input_row_offsets: Buffer,
        host_input_row_offsets: Buffer,
        batch_context_lengths: list[Buffer],
        signal_buffers: list[Buffer],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None,
        return_n_logits: Buffer,
        data_parallel_splits: Buffer,
        ep_inputs: tuple[Buffer, ...],
    ) -> InputsT:
        """Constructs this processor's ``*Inputs`` from the batched fields."""


class DeepseekV3BatchProcessor(
    DeepseekV3BatchProcessorBase["DeepseekV3Inputs"]
):
    """DeepseekV3 batching that builds :class:`DeepseekV3Inputs`."""

    def _make_mla_inputs(
        self,
        *,
        tokens: Buffer,
        input_row_offsets: Buffer,
        host_input_row_offsets: Buffer,
        batch_context_lengths: list[Buffer],
        signal_buffers: list[Buffer],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None,
        return_n_logits: Buffer,
        data_parallel_splits: Buffer,
        ep_inputs: tuple[Buffer, ...],
    ) -> DeepseekV3Inputs:
        from .model import DeepseekV3Inputs

        return DeepseekV3Inputs(
            tokens=tokens,
            input_row_offsets=input_row_offsets,
            host_input_row_offsets=host_input_row_offsets,
            batch_context_lengths=batch_context_lengths,
            signal_buffers=signal_buffers,
            kv_cache_inputs=kv_cache_inputs,
            return_n_logits=return_n_logits,
            data_parallel_splits=data_parallel_splits,
            ep_inputs=ep_inputs,
        )
