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
"""DeepSeek-V4 on ModuleV3 (eager ``max.nn``), with tensor parallelism."""

from .arch import deepseekV4_modulev3_arch
from .model_config import DeepseekV4Config, KVLeafSpec

__all__ = [
    "DeepseekV4Config",
    "KVLeafSpec",
    "deepseekV4_modulev3_arch",
]
