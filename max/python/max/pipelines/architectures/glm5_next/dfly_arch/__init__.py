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
"""Registers the GLM-5.3-Flash DFly2 drafter."""

from .arch import (
    Glm5NextDFlyDraftArchConfig,
    configure_dfly_draft,
    glm5_next_dfly_draft_arch,
)

__all__ = [
    "Glm5NextDFlyDraftArchConfig",
    "configure_dfly_draft",
    "glm5_next_dfly_draft_arch",
]
