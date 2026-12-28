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
"""The DeepSeek-V3 shared building blocks.

The graph-API DeepSeek-V3 model, its config, its batch processors and its
tool-call parsers, shared by the architectures that still build graph-API
DeepSeek-V3 targets: Kimi K2.5, the DeepSeek-V3 NextN head, the DeepSeek-V3.2
and the MTP / Eagle3 spec-decode drafts.
"""

from .model import DeepseekV3Inputs, DeepseekV3Model
from .model_config import DeepseekV3Config
from .tool_parser import DeepseekV3_1ToolParser, DeepseekV3ToolParser

__all__ = [
    "DeepseekV3Config",
    "DeepseekV3Inputs",
    "DeepseekV3Model",
    "DeepseekV3ToolParser",
    "DeepseekV3_1ToolParser",
]
