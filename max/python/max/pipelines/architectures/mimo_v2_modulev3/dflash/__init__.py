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
"""The MiMo-V2.6-Flash DFlash drafter on ModuleV3.

The checkpoint names it ``dflash/``.
"""

from .arch import mimo_v2_dflash_draft_arch
from .context_writer import DFlashContextWriter
from .model import DFlashMiMoV2ModuleV3DraftArchConfig
from .model_config import DFlashMiMoV2Config
from .module import DFlashMiMoV2
from .proposer import DFlashMiMoV2Proposer
from .weight_adapters import (
    convert_safetensor_state_dict,
    load_mask_embedding,
)

__all__ = [
    "DFlashContextWriter",
    "DFlashMiMoV2",
    "DFlashMiMoV2Config",
    "DFlashMiMoV2ModuleV3DraftArchConfig",
    "DFlashMiMoV2Proposer",
    "convert_safetensor_state_dict",
    "load_mask_embedding",
    "mimo_v2_dflash_draft_arch",
]
