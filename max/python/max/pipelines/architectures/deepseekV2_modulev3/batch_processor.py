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
"""Input batching for DeepseekV2 ModuleV3 pipeline models."""

from __future__ import annotations

from max.driver import Buffer
from max.graph import BufferType, DeviceRef, TensorType
from max.nn.kv_cache import KVCacheInputs
from max.nn.kv_cache.cache_params import KVCacheParamInterface
from max.pipelines.context import TextContext
from max.pipelines.lib.interfaces.batch_processor import (
    ModuleV3SingleReplicaBatchProcessor,
    modulev3_ragged_kv_symbolic_inputs,
)

from .inputs import DeepseekV2Inputs


class DeepseekV2ModuleV3BatchProcessor(
    ModuleV3SingleReplicaBatchProcessor[TextContext, DeepseekV2Inputs]
):
    """Ragged batching for DeepseekV2 ModuleV3 models (single GPU, no signals)."""

    def get_symbolic_inputs(
        self,
        *,
        kv_params: KVCacheParamInterface,
        device_refs: list[DeviceRef],
    ) -> list[TensorType | BufferType]:
        """Returns the graph inputs, with the head's rows in the second slot."""
        return modulev3_ragged_kv_symbolic_inputs(
            kv_params=kv_params, device_refs=device_refs, logit_rows=True
        )

    def _make_inputs(
        self,
        *,
        tokens: Buffer,
        input_row_offsets: Buffer,
        return_n_logits: Buffer,
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer],
    ) -> DeepseekV2Inputs:
        return DeepseekV2Inputs(
            tokens=tokens,
            input_row_offsets=input_row_offsets,
            kv_cache_inputs=kv_cache_inputs,
            logit_rows=None,
        )
