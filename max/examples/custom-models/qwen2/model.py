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

# DOC: develop/serve-custom-model-architectures.mdx

from __future__ import annotations

from max.driver import Device
from max.engine import InferenceSession
from max.graph.weights import Weights, WeightsAdapter
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.llama3_modulev3.model import Llama3Model
from max.pipelines.lib import KVCacheConfig, MemoryPlan, PipelineConfig

from .model_config import Qwen2Config


class Qwen2Model(Llama3Model):
    """Qwen2 pipeline model implementation."""

    attention_bias: bool = True
    """Whether to use attention bias."""

    config_class: type[Qwen2Config] = Qwen2Config
    model_config_cls: type[Qwen2Config] = Qwen2Config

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
