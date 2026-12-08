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
"""The DFlash drafter of a Laguna target, on ModuleV3.

The drafter runs only inside the fused speculative graph beside its target,
whose package holds the drafter's module and config. This architecture
registers the draft checkpoint and builds the module for the pairing.
"""

from .arch import dflash_laguna_modulev3_draft_arch
from .model import DFlashLagunaDraftArchConfig

__all__ = [
    "DFlashLagunaDraftArchConfig",
    "dflash_laguna_modulev3_draft_arch",
]
