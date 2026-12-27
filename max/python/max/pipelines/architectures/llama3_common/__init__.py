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
"""Building blocks shared by the graph-API Llama3-family models.

The graph-API Llama3 family (the legacy ``llama3`` package, MiniMax-M2 and
other subclass models) all subclass the Llama3 config and batch processors
and derive their model base. The shared config, inputs, model base and batch
processors live here so a family member can be imported without pulling in
the ``llama3`` package's own model.
"""

from .batch_processor import (
    Llama3BatchProcessor,
    Llama3BatchProcessorBase,
    Llama3EpBatchProcessor,
    Llama3EpBatchProcessorBase,
)
from .model import Llama3CommonInputs, LlamaModelBase
from .model_config import Llama3CommonConfig, create_rope_embedding

__all__ = [
    "Llama3BatchProcessor",
    "Llama3BatchProcessorBase",
    "Llama3CommonConfig",
    "Llama3CommonInputs",
    "Llama3EpBatchProcessor",
    "Llama3EpBatchProcessorBase",
    "LlamaModelBase",
    "create_rope_embedding",
]
