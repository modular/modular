# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""GPT-2 architecture for the Dragonfly serving path.

Exposes ``ARCHITECTURES`` so the pipeline registry can pick it up via
``--custom-architectures``.
"""

from .arch import ARCHITECTURES, gpt2_arch
from .model import GPT2PipelineModel
from .model_config import GPT2Config

__all__ = [
    "ARCHITECTURES",
    "GPT2Config",
    "GPT2PipelineModel",
    "gpt2_arch",
]
