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
"""The EAGLE3 draft as a ModuleV3 model.

A target pairs with it when its adapter proposes with it.
"""

from .arch import EAGLE3_DRAFT_ARCHITECTURE, eagle3_draft_arch
from .draft import Eagle3Draft, Eagle3DraftConfig
from .model_config import (
    Eagle3DraftArchConfig,
    configure_eagle3_draft,
    eagle3_draft_registration,
)

__all__ = [
    "EAGLE3_DRAFT_ARCHITECTURE",
    "Eagle3Draft",
    "Eagle3DraftArchConfig",
    "Eagle3DraftConfig",
    "configure_eagle3_draft",
    "eagle3_draft_arch",
    "eagle3_draft_registration",
]
